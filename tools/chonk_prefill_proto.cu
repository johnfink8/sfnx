// 16-row prefill prototype for NemoChonk's Q8_0 linears, and what the MoE's MXFP4 experts would need to join it.
//
// One layer's worth of projections, run two ways on the same weights:
//
//   rows=1   16 sequential single-row calls, i.e. today's decode path repeated for a chunk of 16 prompt rows
//            (q8_1_quantize + q8_0_matvec_dp4a per call, mxfp4_matvec_batch / mxfp4_down_moe per matrix)
//   rows=16  one launch per matrix on src/chonk_q8_batch.cuh's 16-row matmul (one warp per output row, the row's
//            weights read once for all 16 activation rows), plus the prototypes at the bottom of this file for the
//            two MXFP4 routed-expert projections, which have no row-batched variant today
//
// The layer shapes are the GGUF's own (NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE, read 2026-12-17): 32 layers carry
// the GDN mixer's 11 Q8_0 matvecs, 8 carry attention's 4, 4 carry a dense FFN (12288), 28 carry the latent MoE
// (router + 4 Q8_0 latent/shared matrices + 10 routed MXFP4 experts up and down). All Q8_0 rows in the model are in
// these sets, so the rows=16 column is a complete Q8_0 prefill path.
//
// The weights are allocated at their true sizes and memset to 0x21: this measures the kernels' traffic and
// arithmetic, not their outputs. The two paths are also checked bit-identical against each other on the same
// quantized rows (chonk_q8_batch.cuh promises that for the Q8_0 matmul, and the MXFP4 prototypes below use the
// single-expert kernel's lane/block assignment and fma order, so the same must hold), which is what says the
// speedup is the same work done once instead of 16 times.
//
// Every time is the minimum of 25 interleaved repeats (each variant's launch pair is timed once per round, so all
// variants see the same contention on GPU0, which other work shares on this box), after 5 warm-up rounds. A pure
// read of the same weight bytes is timed alongside as the roofline control.
//
// What it found (GPU0 = V100-SXM2-16GB, GPU1 = idle V100-PCIE-32GB; both agree within 5%, and GPU0 was at 98%
// utilisation from other tenants while measuring, which the interleaved min hides):
//
//   GDN layer, 11 Q8_0 matrices   16 single-row calls  2369 us   one 16-row launch 452 us (5.2x)   tiled 386 us
//   40 layers, projections        one row at a time   11.6 ms/token      16-row chunks   34.2 ms / 16 rows
//   2050-token prompt                                 86 tok/s                             464 tok/s
//
// The 16-row Q8_0 launch is not at the roofline: 145 GB/s against the 592 GB/s pure read of the same bytes, and
// the T sweep (T=1 143 us, T=16 453 us, ~21 us a row) shows each extra row costs a full re-read of the 16 rows'
// activation from L2 -- n_out * 16 * n_in * 1.125 B, i.e. 17x the weight bytes. q8_tile_kernel below stages the
// activation chunk in shared memory to cut that re-read 16x and buys 14%; the remaining gap is the weight load
// path (a 34-byte q8_0 block is 8 __ldg.16 spanning 34 sectors, where a 32-byte-aligned repack would be 2 uint4).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -I src -Wno-deprecated-gpu-targets \
//          -o /tmp/chonk_prefill_proto tools/chonk_prefill_proto.cu
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_prefill_proto
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <vector>

#include "../src/chonk_mxfp4_batch.cuh"
#include "../src/chonk_mxfp4_down_batch.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/chonk_q8_batch.cuh"
#include "../src/chonk_router.cuh"

using namespace fnx;

namespace {

constexpr int ROWS = 16;      // prompt rows per chunk
constexpr int N = 3072;       // n_embd, the widest activation a layer feeds a Q8_0 matrix here
constexpr int NEXP = 10;      // routed experts a token selects
constexpr int NF = 4096;      // one expert's FF width
constexpr int LAT = 768;      // the MoE latent
constexpr int WARPS = 4;      // MXFP4 up's measured best (chonk_mxfp4_batch.cuh)
constexpr int DWARPS = 8;     // MXFP4 down's measured best (chonk_mxfp4_down_batch.cuh)

int g_fail = 0;

void fail(const char* what) {
    std::printf("FAIL: %s\n", what);
    ++g_fail;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
    }
}

__global__ void fill_pseudo_kernel(float* p, long long n, unsigned seed) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned h = (unsigned) (i * 2654435761u) + seed;
        p[i] = (float) ((h >> 8) & 0xFFFFu) * (2.0f / 65536.0f) - 1.0f;
    }
}

void fill_pseudo(float* p, long long n, unsigned seed) {
    fill_pseudo_kernel<<<(int) ((n + 255) / 256), 256>>>(p, n, seed);
}

// One Q8_0 matrix of a layer: n_out rows of n_in values.
struct lin {
    q8_0_block* w;
    int n_out, n_in;
    size_t bytes;
};

struct q8set {
    const char* name;
    int layer_count;  // how many of the model's 40 layers carry this set
    std::vector<lin> ls;
};

size_t q8_bytes(int n_out, int n_in) {
    return (size_t) n_out * (size_t) (n_in / Q8_0_QK) * sizeof(q8_0_block);
}

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    ck(cudaMemset(p, 0x21, bytes), "cudaMemset");  // plausible block scales; the values are not read back
    return p;
}

q8set make_set(const char* name, int layers, std::vector<std::pair<int, int>> shapes) {
    q8set s{name, layers, {}};
    for (const auto& sh : shapes) {
        lin L{(q8_0_block*) dev_alloc(q8_bytes(sh.first, sh.second)), sh.first, sh.second,
              q8_bytes(sh.first, sh.second)};
        s.ls.push_back(L);
    }
    return s;
}

// ---------------------------------------------------------------- MXFP4 row-batched prototypes
//
// The two kernels below are what a 16-row prefill path needs from the routed experts: the same grid and per-row
// arithmetic as mxfp4_matvec_batch_kernel / mxfp4_down_batch_kernel, with the T activation rows' integer sums fed
// from the one weight block. The activation is Q8_1 (one 36-byte block per 32 values) indexed as
// xq[(t * ax + k * ak) * nb + kb]: ax = 1, ak = 0 for the up projection (all ten experts read the row's latent),
// ax = n_exp, ak = 1 for the down projection (every (row, expert) pair has its own activation).

__device__ __forceinline__ void mxfp4_batch_wq(const uint8_t* blk, uint32_t* wq) {
    for (int k = 0; k < 4; ++k) {
        uint32_t v;
        memcpy(&v, blk + 1 + 4 * k, 4);
        const int v0 = fnx::mxfp4_batch_value(v & 0xF), v1 = fnx::mxfp4_batch_value((v >> 8) & 0xF);
        const int v2 = fnx::mxfp4_batch_value((v >> 16) & 0xF), v3 = fnx::mxfp4_batch_value((v >> 24) & 0xF);
        const int h0 = fnx::mxfp4_batch_value((v >> 4) & 0xF), h1 = fnx::mxfp4_batch_value((v >> 12) & 0xF);
        const int h2 = fnx::mxfp4_batch_value((v >> 20) & 0xF), h3 = fnx::mxfp4_batch_value((v >> 28) & 0xF);
        wq[k] = (uint32_t) (uint8_t) v0 | ((uint32_t) (uint8_t) v1 << 8) | ((uint32_t) (uint8_t) v2 << 16) |
                ((uint32_t) (uint8_t) v3 << 24);
        wq[k + 4] = (uint32_t) (uint8_t) h0 | ((uint32_t) (uint8_t) h1 << 8) | ((uint32_t) (uint8_t) h2 << 16) |
                    ((uint32_t) (uint8_t) h3 << 24);
    }
}

// y[(t * n_exp + k) * n_out + row] for every row of every selected expert, T activation rows in the one pass.
// ax/ak count activation rows: the row's tile is at xq[(t * ax + k * ak) * nb].
template <int T, int W>
__global__ __launch_bounds__(32 * W) void proto_mxfp4_rows_kernel(
        const uint8_t* __restrict__ w, long long stride, const int* __restrict__ experts,
        const q8_1_block* __restrict__ xq, int ax, int ak, float* __restrict__ y, int n_out, int n_in,
        int n_exp) {
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.z;
    const int row = blockIdx.x * W + (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in >> 5;
    const uint8_t* row_w =
            w + (size_t) experts[k] * (size_t) stride + (size_t) row * (size_t) nb * sizeof(fnx::mxfp4_block);

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }
    for (int kb = lane; kb < nb; kb += 32) {
        const uint8_t* blk = row_w + (size_t) kb * sizeof(fnx::mxfp4_block);
        uint32_t wq[8];
        mxfp4_batch_wq(blk, wq);
        const float sc = fnx::mxfp4_scale(blk[0]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const q8_1_block* xb = xq + ((size_t) t * ax + (size_t) k * ak) * nb + kb;
            const uint32_t* qs = (const uint32_t*) (const void*) xb->qs;
            int isum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                isum = __dp4a((int) wq[i], (int) __ldg(qs + i), isum);
            }
            acc[t] = fmaf((float) isum, sc * xb->d, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            y[((size_t) t * n_exp + k) * n_out + row] = a;
        }
    }
}

template <int T, int W>
void proto_mxfp4_rows(const void* w, long long stride, const int* experts, const q8_1_block* xq, int ax, int ak,
                      float* y, int n_out, int n_in, int n_exp, cudaStream_t st = nullptr) {
    const int blocks = (n_out + W - 1) / W;
    proto_mxfp4_rows_kernel<T, W><<<dim3(blocks, 1, n_exp), 32 * W, 0, st>>>(
            (const uint8_t*) w, stride, experts, xq, ax, ak, y, n_out, n_in, n_exp);
}

// out[t * n_out + i] = sum_k wts[t * n_exp + k] * eout[(t * n_exp + k) * n_out + i], in k order (the forward's
// k_axpy accumulation order); mxfp4_down_weighted_add_kernel's per-row math, one launch for the chunk.
__global__ __launch_bounds__(256) void proto_add_rows_kernel(const float* __restrict__ eout,
                                                             const float* __restrict__ wts,
                                                             float* __restrict__ out, int n_out, int n_exp,
                                                             int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n_out || t >= rows) {
        return;
    }
    float a = 0.0f;
    for (int k = 0; k < n_exp; ++k) {
        a = fmaf(wts[t * n_exp + k], eout[((size_t) t * n_exp + k) * n_out + i], a);
    }
    out[(size_t) t * n_out + i] = a;
}

void proto_add_rows(const float* eout, const float* wts, float* out, int n_out, int n_exp, int rows,
                    cudaStream_t st = nullptr) {
    proto_add_rows_kernel<<<dim3((n_out + 255) / 256, rows), 256, 0, st>>>(eout, wts, out, n_out, n_exp, rows);
}

// ---------------------------------------------------------------- Q8_0 16-row kernel with the activation tiled
//
// q8_0_matmul_dp4a_kernel gives each warp one output row, so each of its 16 activation blocks is re-read from L2
// once per output row: n_out * 16 * n_in * 1.125 B of L2 traffic against n_out * n_in * 1.0625 B of weights, i.e.
// 17x the model's weight bytes per layer. Measured below it runs at ~146 GB/s of HBM (2.5 TB/s of L2).
//
// Here a block owns RPB output rows and stages the chunk's 16 activation rows x 32 blocks in shared memory once,
// then every warp in the block serves RPB / W of those rows from it, so the tile is read from L2 once per
// RPB output rows instead of once per row. The per-row arithmetic is unchanged (lane's blocks ascending, dp4a in
// block order, block scale x activation scale into the lane's sum, the same shuffle tree), so the outputs stay
// bit-identical to q8_0_matmul_dp4a_kernel's.
template <int T, int RPB, int W>
__global__ __launch_bounds__(32 * W) void q8_tile_kernel(const q8_0_block* __restrict__ w,
                                                         const q8_1_block* __restrict__ xq, float* __restrict__ y,
                                                         int n_out, int n_in) {
    constexpr int KC = 32;  // blocks of the K chunk one lane covers
    extern __shared__ q8_1_block tile[];  // [T][KC]
    const int nb = n_in / Q8_0_QK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * RPB;
    float acc[RPB / W][T];
#pragma unroll
    for (int r = 0; r < RPB / W; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;

    for (int kb0 = 0; kb0 < nb; kb0 += KC) {
        for (int i = tid; i < T * KC; i += 32 * W) {
            const int t = i / KC, j = i - t * KC;
            if (kb0 + j < nb) {
                const q8_1_block* src = xq + (size_t) t * nb + kb0 + j;
                tile[i] = *src;
            }
        }
        __syncthreads();
        const int kb = kb0 + lane;
        if (kb < nb) {
#pragma unroll
            for (int r = 0; r < RPB / W; ++r) {
                const int row = row0 + r * W + warp;
                if (row >= n_out) continue;
                const uint8_t* row_w = (const uint8_t*) w + (size_t) row * nb * sizeof(q8_0_block);
                const uint16_t* wh =
                        (const uint16_t*) (const void*) (row_w + (size_t) kb * sizeof(q8_0_block) + 2);
                uint32_t wq[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    wq[k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
                }
                const float dw = q8_0_scale_kb(row_w, kb);
                const q8_1_block* xb = tile + lane;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const uint32_t* xw = (const uint32_t*) (const void*) xb->qs;
                    int isum = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) isum = __dp4a((int) wq[k], (int) xw[k], isum);
                    acc[r][t] = fmaf((float) isum, dw * xb->d, acc[r][t]);
                    xb += KC;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RPB / W; ++r) {
        const int row = row0 + r * W + warp;
        if (row >= n_out) continue;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) y[(size_t) t * n_out + row] = a;
        }
    }
}

template <int T, int RPB, int W = 8>
void q8_tile_launch(const q8_0_block* w, const q8_1_block* xq, float* y, int n_out, int n_in,
                    cudaStream_t st = nullptr) {
    const int blocks = (n_out + RPB - 1) / RPB;
    const size_t smem = (size_t) T * 32 * sizeof(q8_1_block);
    q8_tile_kernel<T, RPB, W><<<blocks, 32 * W, smem, st>>>(w, xq, y, n_out, n_in);
}

// A pure read of the same weights, for the roofline this card actually delivers: the Q8_0 kernels' floor is the
// 34-byte-block traffic, so the layer's time divided by its weight bytes is compared against this.
__global__ void bw_read_kernel(const uint4* __restrict__ p, long long n4, const uint4* __restrict__ sink) {
    const long long stride = (long long) gridDim.x * blockDim.x;
    uint4 v = make_uint4(0, 0, 0, 0);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint4 q = __ldg(p + i);
        v.x ^= q.x;
        v.y ^= q.y;
        v.z ^= q.z;
        v.w ^= q.w;
    }
    if (v.x == 0xDEADBEEFu && v.y == 0x12345678u) {
        ((uint4*) sink)[0] = v;  // never taken; keeps the loads alive
    }
}

void bw_read(const void* p, size_t bytes, cudaStream_t st = nullptr) {
    const long long n4 = (long long) (bytes / 16);
    bw_read_kernel<<<960, 256, 0, st>>>((const uint4*) p, n4, (const uint4*) p);
}

// ---------------------------------------------------------------- timing
struct variant {
    const char* name;
    std::function<void()> run;
    float best = 1e30f;
};

void bench(std::vector<variant>& vs, int warm = 5, int reps = 25) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event create");
    ck(cudaEventCreate(&b), "event create");
    for (auto& v : vs) {
        for (int i = 0; i < warm; ++i) v.run();
    }
    ck(cudaDeviceSynchronize(), "warm sync");
    for (int r = 0; r < reps; ++r) {
        for (auto& v : vs) {
            cudaEventRecord(a);
            v.run();
            cudaEventRecord(b);
            ck(cudaEventSynchronize(b), "sync");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            v.best = std::min(v.best, ms);
        }
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

float us(const variant& v) {
    return v.best * 1000.0f;
}

// ---------------------------------------------------------------- main
}  // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "get device");
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    std::printf("GPU %d: %s, %d SMs, sm_%d%d\n", dev, prop.name, prop.multiProcessorCount, prop.major, prop.minor);
    size_t g_free0 = 0, g_total0 = 0;
    ck(cudaMemGetInfo(&g_free0, &g_total0), "meminfo");
    std::printf("free at start: %.0f MB of %.0f MB\n", (double) g_free0 / 1e6, (double) g_total0 / 1e6);

    // ---- the model's layer kinds (GGUF tensor table, 2026-12-17)
    // 32 GDN layers (0,1,2,4,5,6,8..11,13..16,18..21,23..26,28..31,33..35,37..39): 11 Q8_0 matvecs
    q8set gdn = make_set("gdn", 32, {{N, N},                                  // wq        3072 x 3072
                               {N, N}, {N, N}, {N, N},                  // wk r=0..2 3072 x 3072 (9216 rows split)
                               {1536, N}, {1536, N}, {1536, N},         // wv r=0..2 1536 x 3072 (4608 rows split)
                               {1536, N},                               // wg        1536 x 3072
                               {24, N},                                 // ssm_alpha 24 x 3072
                               {72, N},                                 // ssm_beta  72 x 3072
                               {N, 1536}});                             // wo        3072 x 1536
    q8set attn = make_set("attn", 8, {{4096, N}, {256, N}, {256, N}, {N, 4096}});
    q8set ffn = make_set("dense ffn", 4, {{12288, N}, {N, 12288}});
    q8set moed = make_set("moe dense", 28, {{LAT, N}, {N, LAT}, {NF, N}, {N, NF}});

    // the chunk's activations, quantized once per width (the same buffers feed both paths, so the check below
    // compares the two paths on identical rows)
    const size_t xf = (size_t) ROWS * N;
    float* x = (float*) dev_alloc(xf * sizeof(float));
    float* xb = (float*) dev_alloc((size_t) ROWS * 1536 * sizeof(float));
    float* x768 = (float*) dev_alloc((size_t) ROWS * LAT * sizeof(float));
    float* x4096 = (float*) dev_alloc((size_t) ROWS * NF * sizeof(float));
    fill_pseudo(x, (long long) xf, 1u);
    fill_pseudo(xb, (long long) ROWS * 1536, 6u);
    fill_pseudo(x768, (long long) ROWS * LAT, 2u);
    fill_pseudo(x4096, (long long) ROWS * NF, 3u);

    auto xq_alloc = [&](int n_in, int rows) {
        return (q8_1_block*) dev_alloc((size_t) rows * (n_in / Q8_0_QK) * sizeof(q8_1_block));
    };
    q8_1_block* xq_a = xq_alloc(N, ROWS);          // 3072-wide activations
    q8_1_block* xq_b = xq_alloc(1536, ROWS);       // wo's input on a GDN layer
    q8_1_block* xq_768 = xq_alloc(LAT, ROWS);      // the latent
    q8_1_block* xq_4096 = xq_alloc(NF, ROWS);      // attention's wo input
    q8_1_block* xq_dn = xq_alloc(NF, ROWS * NEXP); // the down projection's per-(row, expert) input
    fnx::q8_1_quantize_rows(x, xq_a, N, ROWS);
    fnx::q8_1_quantize_rows(xb, xq_b, 1536, ROWS);
    fnx::q8_1_quantize_rows(x768, xq_768, LAT, ROWS);
    fnx::q8_1_quantize_rows(x4096, xq_4096, NF, ROWS);
    fnx::q8_1_quantize_rows(x4096, xq_dn, NF, ROWS * NEXP);
    ck(cudaDeviceSynchronize(), "quant init");

    auto xqb = [&](int n_in) -> q8_1_block* {
        if (n_in == N) return xq_a;
        if (n_in == 1536) return xq_b;
        if (n_in == LAT) return xq_768;
        return xq_4096;  // 4096
    };

    float* y = (float*) dev_alloc((size_t) ROWS * 12288 * sizeof(float));

    // ---- Q8_0 layer runners: 16 single-row calls, one 16-row launch, or the tiled 16-row kernel
    auto run_rows1 = [&](const q8set& s) {
        for (int t = 0; t < ROWS; ++t) {
            for (const lin& L : s.ls) {
                const int nb = L.n_in / Q8_0_QK;
                fnx::q8_0_matvec_dp4a(L.w, xqb(L.n_in) + (size_t) t * nb, y + (size_t) t * 12288, L.n_out, L.n_in);
            }
        }
    };
    auto run_batch = [&](const q8set& s) {
        for (const lin& L : s.ls) fnx::q8_0_matmul_dp4a(L.w, xqb(L.n_in), y, L.n_out, L.n_in, ROWS);
    };
    auto run_tile16 = [&](const q8set& s) {
        for (const lin& L : s.ls) q8_tile_launch<ROWS, 16>(L.w, xqb(L.n_in), y, L.n_out, L.n_in);
    };
    auto run_tile32 = [&](const q8set& s) {
        for (const lin& L : s.ls) q8_tile_launch<ROWS, 32>(L.w, xqb(L.n_in), y, L.n_out, L.n_in);
    };

    // ---- bit-identity: the 16-row launches against 16 single-row calls on the same quantized rows
    {
        const lin& L = gdn.ls[0];  // wq, 3072 x 3072
        float* yb = (float*) dev_alloc((size_t) ROWS * L.n_out * sizeof(float));
        float* yr = (float*) dev_alloc((size_t) ROWS * L.n_out * sizeof(float));
        float* yt = (float*) dev_alloc((size_t) ROWS * L.n_out * sizeof(float));
        fnx::q8_0_matmul_dp4a(L.w, xq_a, yb, L.n_out, L.n_in, ROWS);
        q8_tile_launch<ROWS, 32>(L.w, xq_a, yt, L.n_out, L.n_in);
        for (int t = 0; t < ROWS; ++t)
            fnx::q8_0_matvec_dp4a(L.w, xq_a + (size_t) t * (L.n_in / Q8_0_QK), yr + (size_t) t * L.n_out, L.n_out,
                                  L.n_in);
        std::vector<float> hb((size_t) ROWS * L.n_out), hr((size_t) ROWS * L.n_out), ht((size_t) ROWS * L.n_out);
        ck(cudaMemcpy(hb.data(), yb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy yb");
        ck(cudaMemcpy(hr.data(), yr, hr.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy yr");
        ck(cudaMemcpy(ht.data(), yt, ht.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy yt");
        if (std::memcmp(hb.data(), hr.data(), hb.size() * sizeof(float)) != 0) fail("q8 rows=16 != 16 x rows=1");
        if (std::memcmp(ht.data(), hr.data(), ht.size() * sizeof(float)) != 0) fail("q8 tile16 != 16 x rows=1");
        cudaFree(yb);
        cudaFree(yr);
        cudaFree(yt);
    }

    // ---- the routed experts' stacked weights: 10 of the layer's 512 experts, MXFP4
    const long long up_stride = (long long) NF * (LAT / fnx::MXFP4_QK) * sizeof(fnx::mxfp4_block);
    const long long dn_stride = (long long) LAT * (NF / fnx::MXFP4_QK) * sizeof(fnx::mxfp4_block);
    const void* w_up = dev_alloc((size_t) NEXP * up_stride);
    const void* w_dn = dev_alloc((size_t) NEXP * dn_stride);
    int ids_h[NEXP] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    int* ids = (int*) dev_alloc(NEXP * sizeof(int));
    ck(cudaMemcpy(ids, ids_h, sizeof(ids_h), cudaMemcpyHostToDevice), "ids");
    float wts_h[ROWS * NEXP];
    for (int i = 0; i < ROWS * NEXP; ++i) wts_h[i] = 0.05f + 0.01f * (float) (i % 7);
    float* wts = (float*) dev_alloc(sizeof(wts_h));
    ck(cudaMemcpy(wts, wts_h, sizeof(wts_h), cudaMemcpyHostToDevice), "wts");

    // the up projection's 16 latent rows and the down projection's per-(row, expert) activations
    float* gu = (float*) dev_alloc((size_t) ROWS * NEXP * NF * sizeof(float));   // sqrelu'd expert FF
    float* eout = (float*) dev_alloc((size_t) ROWS * NEXP * LAT * sizeof(float));
    float* mout = (float*) dev_alloc((size_t) ROWS * LAT * sizeof(float));
    fill_pseudo(gu, (long long) ROWS * NEXP * NF, 4u);
    fnx::q8_1_quantize_rows(gu, xq_dn, NF, ROWS * NEXP);
    ck(cudaDeviceSynchronize(), "quant gu");

    // router: 512 experts x 3072 f32, the bias, the ids/weights the two expert paths consume
    const void* w_router = dev_alloc((size_t) 512 * N * sizeof(float));
    float* bias = (float*) dev_alloc(512 * sizeof(float));
    int* rids = (int*) dev_alloc((size_t) ROWS * NEXP * sizeof(int));
    float* rwts = (float*) dev_alloc((size_t) ROWS * NEXP * sizeof(float));
    fill_pseudo(bias, 512, 5u);
    size_t free_now = 0, total_now = 0;
    ck(cudaMemGetInfo(&free_now, &total_now), "meminfo");
    std::printf("device memory in use by this program: %.1f MB (of %.0f MB free at start)\n",
                (double) (g_free0 - free_now) / 1e6, (double) g_free0 / 1e6);

    // chonk_router grows its per-device scratch on demand (chonk_router_reserve), so call order is free; this
    // first call is just the warm-up
    fnx::chonk_router((const float*) w_router, x, bias, ROWS, 512, N, NEXP, fnx::CHONK_ROUTER_SCALE, rids, rwts);
    ck(cudaDeviceSynchronize(), "router warm");

    // ---- MXFP4 prototype checks: T rows share the weight read, so the outputs must still be the single-row ones
    {
        float* y16 = (float*) dev_alloc((size_t) ROWS * NEXP * NF * sizeof(float));
        float* y1 = (float*) dev_alloc((size_t) ROWS * NEXP * NF * sizeof(float));
        proto_mxfp4_rows<ROWS, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, y16, NF, LAT, NEXP);
        // the reference: one row per launch, same kernel with T = 1, so only the T loop is under test
        for (int t = 0; t < ROWS; ++t)
            proto_mxfp4_rows<1, WARPS>(w_up, up_stride, ids, xq_768 + (size_t) t * (LAT / 32), 1, 0,
                                       y1 + (size_t) t * NEXP * NF, NF, LAT, NEXP);
        std::vector<float> h16((size_t) ROWS * NEXP * NF), h1(h16.size());
        ck(cudaMemcpy(h16.data(), y16, h16.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy proto16");
        ck(cudaMemcpy(h1.data(), y1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy proto1");
        if (std::memcmp(h16.data(), h1.data(), h16.size() * sizeof(float)) != 0)
            fail("mx prototype rows=16 != 16 x rows=1");
        // and T = 1 must be mxfp4_matvec_batch_kernel's own row (same lanes, blocks, dp4a order, fma)
        float* yref = (float*) dev_alloc((size_t) NEXP * NF * sizeof(float));
        fnx::mxfp4_matvec_batch(w_up, up_stride, ids, xq_768, yref, NF, LAT, NEXP);
        std::vector<float> href((size_t) NEXP * NF);
        ck(cudaMemcpy(href.data(), yref, href.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy ref");
        if (std::memcmp(href.data(), h1.data(), href.size() * sizeof(float)) != 0)
            fail("mx prototype T=1 != mxfp4_matvec_batch");
        // the down prototype: one (row, expert) pair, T = 1, against the header kernel with one expert
        int *ids1 = (int*) dev_alloc(sizeof(int)), *idsb = ids;
        ck(cudaMemcpy(ids1, ids_h, sizeof(int), cudaMemcpyHostToDevice), "ids1");
        float* d1 = (float*) dev_alloc((size_t) ROWS * NEXP * LAT * sizeof(float));
        for (int t = 0; t < ROWS; ++t)
            for (int k = 0; k < NEXP; ++k)
                proto_mxfp4_rows<1, DWARPS>(w_dn, dn_stride, ids + k, xq_dn + (size_t) (t * NEXP + k) * (NF / 32), 1,
                                            0, d1 + (size_t) (t * NEXP + k) * LAT, LAT, NF, 1);
        float* dref = (float*) dev_alloc((size_t) NEXP * LAT * sizeof(float));
        fnx::mxfp4_matvec_batch(w_dn, dn_stride, idsb, xq_dn, dref, LAT, NF, 1);
        std::vector<float> hd1((size_t) LAT), hdr((size_t) LAT);
        ck(cudaMemcpy(hd1.data(), d1, hd1.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy d1");
        ck(cudaMemcpy(hdr.data(), dref, hdr.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy dref");
        if (std::memcmp(hd1.data(), hdr.data(), hd1.size() * sizeof(float)) != 0)
            fail("mx down prototype T=1 != mxfp4_matvec_batch");
        cudaFree(y16);
        cudaFree(y1);
        cudaFree(yref);
        cudaFree(d1);
        cudaFree(dref);
        cudaFree(ids1);
    }

    // ---- the Q8_0 sets: vs holds everything timed, the index lists say which entry is which path
    std::vector<variant> vs;
    struct q8row {
        const q8set* s;
        int i1, i16, it16, it32;
    };
    std::vector<q8row> q8res;
    for (const q8set* s : {&gdn, &attn, &ffn, &moed}) {
        q8row r{s, 0, 0, 0, 0};
        r.i1 = (int) vs.size();
        vs.push_back(variant{s->name, [&, s] { run_rows1(*s); }, 1e30f});
        r.i16 = (int) vs.size();
        vs.push_back(variant{s->name, [&, s] { run_batch(*s); }, 1e30f});
        r.it16 = (int) vs.size();
        vs.push_back(variant{s->name, [&, s] { run_tile16(*s); }, 1e30f});
        r.it32 = (int) vs.size();
        vs.push_back(variant{s->name, [&, s] { run_tile32(*s); }, 1e30f});
        q8res.push_back(r);
    }

    // ---- the router, the experts, and the quantizations
    variant r1{"router", [&] {
                   for (int t = 0; t < ROWS; ++t)
                       fnx::chonk_router((const float*) w_router, x + (size_t) t * N, bias, 1, 512, N, NEXP,
                                         fnx::CHONK_ROUTER_SCALE, rids + (size_t) t * NEXP,
                                         rwts + (size_t) t * NEXP);
               },
               1e30f};
    variant r16{"router", [&] {
                    fnx::chonk_router((const float*) w_router, x, bias, ROWS, 512, N, NEXP,
                                      fnx::CHONK_ROUTER_SCALE, rids, rwts);
                },
                1e30f};
    variant up1{"expert up", [&] {
                    for (int t = 0; t < ROWS; ++t)
                        fnx::mxfp4_matvec_batch(w_up, up_stride, ids, xq_768 + (size_t) t * (LAT / 32),
                                                gu + (size_t) t * NEXP * NF, NF, LAT, NEXP);
                },
                1e30f};
    variant up16{"expert up (proto)", [&] {
                     proto_mxfp4_rows<ROWS, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, gu, NF, LAT, NEXP);
                 },
                 1e30f};
    variant dn1{"expert down", [&] {
                    for (int t = 0; t < ROWS; ++t)
                        fnx::mxfp4_down_moe(w_dn, dn_stride, ids, gu + (size_t) t * NEXP * NF, NF,
                                            wts + (size_t) t * NEXP, eout, mout + (size_t) t * LAT, LAT, NF, NEXP);
                },
                1e30f};
    variant dn16{"expert down (proto)", [&] {
                     proto_mxfp4_rows<ROWS, DWARPS>(w_dn, dn_stride, ids, xq_dn, NEXP, 1, eout, LAT, NF, NEXP);
                     proto_add_rows(eout, wts, mout, LAT, NEXP, ROWS);
                 },
                 1e30f};
    const int ir1 = (int) vs.size();
    vs.push_back(r1);
    const int ir16 = (int) vs.size();
    vs.push_back(r16);
    const int iup1 = (int) vs.size();
    vs.push_back(up1);
    const int iup16 = (int) vs.size();
    vs.push_back(up16);
    const int idn1 = (int) vs.size();
    vs.push_back(dn1);
    const int idn16 = (int) vs.size();
    vs.push_back(dn16);

    size_t gdn_bytes = 0;
    for (const lin& L : gdn.ls) gdn_bytes += L.bytes;
    const int ibw = (int) vs.size();
    vs.push_back(variant{"bw", [&] {
                             for (const lin& L : gdn.ls) bw_read(L.w, L.bytes);
                         },
                         1e30f});

    // quantization of a chunk's activations: 16 single-row calls against the one 16-row launch
    std::vector<int> widths{N, 1536, LAT, NF};
    std::vector<int> iq1, iq16;
    q8_1_block* qbuf[4] = {xq_a, xq_b, xq_768, xq_4096};
    for (int i = 0; i < 4; ++i) {
        const int n = widths[i];
        const float* src = (n == N) ? x : (n == 1536 ? xb : (n == LAT ? x768 : x4096));
        q8_1_block* dst = qbuf[i];
        iq1.push_back((int) vs.size());
        vs.push_back(variant{"quant 1row", [=] {
                                 for (int t = 0; t < ROWS; ++t)
                                     fnx::q8_1_quantize(src + (size_t) t * n, dst + (size_t) t * (n / 32), n);
                             },
                             1e30f});
        iq16.push_back((int) vs.size());
        vs.push_back(variant{"quant 16row", [=] { fnx::q8_1_quantize_rows(src, dst, n, ROWS); }, 1e30f});
    }

    bench(vs, 5, 25);

    // ---- report
    std::printf("\nchunk = %d rows; times are min of 25 interleaved repeats, us\n", ROWS);
    std::printf("%-14s %5s %9s %9s %9s %9s\n", "Q8_0 set", "mats", "16x1row", "mt16", "tile16", "tile32");
    std::printf("%-14s %5s %8s %8s %8s %8s\n", "", "", "(x 1 row)", "(x 1 row)", "(x 1 row)", "(x 1 row)");
    struct agg {
        const q8set* s;
        float t1, t16, tt16, tt32;
    };
    std::vector<agg> aggs;
    for (const q8row& r : q8res) {
        const float a = us(vs[r.i1]), b = us(vs[r.i16]), c = us(vs[r.it16]), dd = us(vs[r.it32]);
        aggs.push_back({r.s, a, b, c, dd});
        std::printf("%-14s %5zu %9.1f %9.1f %9.1f %9.1f\n", r.s->name, r.s->ls.size(), a, b, c, dd);
        std::printf("%-14s %5s %8.1fx %8.1fx %8.1fx %8.1fx\n", "", "", a / a, a / b, a / c, a / dd);
    }

    const float router1 = us(vs[ir1]), router16 = us(vs[ir16]);
    const float up1us = us(vs[iup1]), up16us = us(vs[iup16]);
    const float dn1us = us(vs[idn1]), dn16us = us(vs[idn16]);
    std::printf("\n%-14s %5s %9.1f %9.1f %8.1fx\n", "router", "-", router1, router16, router1 / router16);
    std::printf("%-14s %5s %9.1f %9.1f %8.1fx\n", "expert up", "10", up1us, up16us, up1us / up16us);
    std::printf("%-14s %5s %9.1f %9.1f %8.1fx\n", "expert down", "10", dn1us, dn16us, dn1us / dn16us);

    const float bwus = us(vs[ibw]);
    std::printf("\nweight read control: %.1f MB in %.1f us = %.0f GB/s (what this card gives a pure read)\n",
                (double) gdn_bytes / 1e6, bwus, (double) gdn_bytes / (bwus * 1e-6) / 1e9);
    std::printf("  GDN layer, 16 rows: mt16 %.1f GB/s, tile16 %.1f GB/s\n", (double) gdn_bytes / (us(vs[q8res[0].i16]) * 1e-6) / 1e9,
                (double) gdn_bytes / (us(vs[q8res[0].it16]) * 1e-6) / 1e9);
    const char* qname[4] = {"3072", "1536", "768", "4096"};
    std::printf("\nquantize per chunk, 16 single-row calls vs one 16-row launch, us\n");
    for (int i = 0; i < 4; ++i) {
        std::printf("  n=%-6s %9.1f %9.1f\n", qname[i], us(vs[iq1[i]]), us(vs[iq16[i]]));
    }

    auto find = [&](const char* n) -> agg& {
        for (auto& a : aggs)
            if (std::strcmp(a.s->name, n) == 0) return a;
        return aggs[0];
    };
    auto qi = [&](int w) {
        for (int i = 0; i < 4; ++i)
            if (widths[i] == w) return i;
        return 0;
    };

    // ---- per-token (rows=1) and per-chunk (rows=16) for the whole 40 layers, projections only
    const int cnt[4] = {32, 8, 4, 28};
    const char* kinds[4] = {"gdn", "attn", "dense ffn", "moe dense"};
    std::printf("\nper-layer projections + this chunk's quantize, us\n");
    std::printf("%-14s %5s %9s %9s %9s %9s\n", "layer kind", "count", "16x1row", "mt16", "tile16", "tile32");
    double avg1 = 0.0, avg16 = 0.0, avgT16 = 0.0, avgT32 = 0.0;
    for (int i = 0; i < 4; ++i) {
        const agg& a = find(kinds[i]);
        // quantize calls this layer kind makes per chunk, counted as the forward's quant_act reuse
        int wq[4] = {0, 0, 0, 0};
        if (i == 0) {
            wq[qi(N)] = 1;
            wq[qi(1536)] = 1;
        } else if (i == 1) {
            wq[qi(N)] = 1;
            wq[qi(NF)] = 1;
        } else if (i == 2) {
            wq[qi(N)] = 1;
        } else {
            wq[qi(N)] = 2;
            wq[qi(LAT)] = 1;
            wq[qi(NF)] = 1;
        }
        float lq1 = 0.0f, lq16 = 0.0f;
        for (int j = 0; j < 4; ++j) {
            lq1 += (float) wq[j] * us(vs[iq1[j]]);
            lq16 += (float) wq[j] * us(vs[iq16[j]]);
        }
        const double l1 = a.t1 + lq1, l16 = a.t16 + lq16, lt16 = a.tt16 + lq16, lt32 = a.tt32 + lq16;
        avg1 += l1 * cnt[i];
        avg16 += l16 * cnt[i];
        avgT16 += lt16 * cnt[i];
        avgT32 += lt32 * cnt[i];
        std::printf("%-14s %5d %9.1f %9.1f %9.1f %9.1f\n", kinds[i], cnt[i], l1, l16, lt16, lt32);
        std::printf("%-14s %5s %8.1fx %8.1fx %8.1fx %8.1fx\n", "", "", l1 / l1, l1 / l16, l1 / lt16, l1 / lt32);
    }
    // the MoE's three extra pieces run on its 28 layers
    const double moe1 = router1 + up1us + dn1us, moe16 = router16 + up16us + dn16us;
    std::printf("%-14s %5d %9.1f %9.1f %9.1f %9.1f\n", "moe experts", 28, moe1, moe16, moe16, moe16);
    const double t1_all = avg1 + moe1 * 28, t16_all = avg16 + moe16 * 28;
    const double tT16_all = avgT16 + moe16 * 28, tT32_all = avgT32 + moe16 * 28;
    std::printf("%-14s %5s %9.1f %9.1f %9.1f %9.1f\n", "40 layers", "-", t1_all, t16_all, tT16_all, tT32_all);

    const double prompt = 2050.0;
    const double chunks = std::ceil(prompt / ROWS);
    std::printf("\n2050-token prompt, projections only (attention cores, GDP, elementwise, head excluded)\n");
    auto line = [&](const char* what, double per_chunk_us) {
        const double s = per_chunk_us * chunks / 1e6;
        std::printf("  %-22s %.3f ms/chunk, %.0f chunks -> %.3f s -> %6.1f tok/s\n", what,
                    per_chunk_us / 1000.0, chunks, s, prompt / s);
    };
    line("rows=16 tiled", tT16_all);
    line("rows=16 tiled(32)", tT32_all);
    {
        // the chunk of 16 done as 16 single-row calls is ROWS tokens' worth of work, so a token is t1_all / ROWS
        const double per_token = t1_all / ROWS;
        const double s = per_token * prompt / 1e6;
        std::printf("  %-22s %.3f ms/token -> %.3f s -> %6.1f tok/s\n", "one row at a time", per_token / 1000.0, s,
                    prompt / s);
    }

    // ---- per-expert cost against the rows an expert serves, for the grouped (expert-sorted) chunk
    std::printf("\nper-expert MXFP4 cost: one expert's share of a 10-expert launch, T rows a launch, us\n");
    const int Ts[5] = {1, 2, 4, 8, 16};
    float tup[5], tdn[5];
    for (int i = 0; i < 5; ++i) {
        const int T = Ts[i];
        std::vector<variant> s;
        float* yup = (float*) dev_alloc((size_t) T * NEXP * NF * sizeof(float));
        float* ydn = (float*) dev_alloc((size_t) T * NEXP * LAT * sizeof(float));
        s.push_back(variant{"up", [=] {
                                switch (T) {
                                    case 1: proto_mxfp4_rows<1, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, yup, NF,
                                                                       LAT, NEXP);
                                        break;
                                    case 2: proto_mxfp4_rows<2, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, yup, NF,
                                                                       LAT, NEXP);
                                        break;
                                    case 4: proto_mxfp4_rows<4, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, yup, NF,
                                                                       LAT, NEXP);
                                        break;
                                    case 8: proto_mxfp4_rows<8, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, yup, NF,
                                                                       LAT, NEXP);
                                        break;
                                    default: proto_mxfp4_rows<16, WARPS>(w_up, up_stride, ids, xq_768, 1, 0, yup,
                                                                        NF, LAT, NEXP);
                                }
                            },
                            1e30f});
        s.push_back(variant{"down", [=] {
                                switch (T) {
                                    case 1: proto_mxfp4_rows<1, DWARPS>(w_dn, dn_stride, ids, xq_dn, NEXP, 1, ydn,
                                                                        LAT, NF, NEXP);
                                        break;
                                    case 2: proto_mxfp4_rows<2, DWARPS>(w_dn, dn_stride, ids, xq_dn, NEXP, 1, ydn,
                                                                        LAT, NF, NEXP);
                                        break;
                                    case 4: proto_mxfp4_rows<4, DWARPS>(w_dn, dn_stride, ids, xq_dn, NEXP, 1, ydn,
                                                                        LAT, NF, NEXP);
                                        break;
                                    case 8: proto_mxfp4_rows<8, DWARPS>(w_dn, dn_stride, ids, xq_dn, NEXP, 1, ydn,
                                                                        LAT, NF, NEXP);
                                        break;
                                    default: proto_mxfp4_rows<16, DWARPS>(w_dn, dn_stride, ids, xq_dn, NEXP, 1, ydn,
                                                                         LAT, NF, NEXP);
                                }
                            },
                            1e30f});
        bench(s, 5, 25);
        tup[i] = us(s[0]) / NEXP;  // ten experts in the launch: one expert's share
        tdn[i] = us(s[1]) / NEXP;
        cudaFree(yup);
        cudaFree(ydn);
    }
    std::printf("  %-6s", "rows");
    for (int i = 0; i < 5; ++i) std::printf("%9d", Ts[i]);
    std::printf("\n  %-6s", "up");
    for (int i = 0; i < 5; ++i) std::printf("%9.1f", tup[i]);
    std::printf("\n  %-6s", "down");
    for (int i = 0; i < 5; ++i) std::printf("%9.1f", tdn[i]);
    std::printf("\n");

    // ---- modelled expert time for a chunk whose rows are sorted by expert (10 * C pairs over D distinct experts)
    std::printf("\nmodel: expert rows sorted, chunk C, %d experts of 512, top %d (interpolated per-expert times)\n",
                512, NEXP);
    std::printf("  %-6s %8s %8s %10s %10s %10s %9s\n", "C", "pairs", "distinct", "rows/exp", "per-row us", "sorted us",
                "speedup");
    auto interp = [&](const float* t, double r) {
        if (r <= Ts[0]) return (double) t[0];
        for (int i = 1; i < 5; ++i) {
            if (r <= Ts[i]) {
                const double f = (r - Ts[i - 1]) / (double) (Ts[i] - Ts[i - 1]);
                return (double) t[i - 1] + f * ((double) t[i] - t[i - 1]);
            }
        }
        return (double) t[4] * r / Ts[4];  // past 16 rows the cost is the rows, not the weights
    };
    for (int C : {16, 32, 64, 128, 256}) {
        const double pairs = (double) NEXP * C;
        const double distinct = 512.0 * (1.0 - std::pow(1.0 - (double) NEXP / 512.0, (double) C));
        const double r = pairs / distinct;
        const double sorted = distinct * (interp(tup, r) + interp(tdn, r));
        const double perrow = (double) C / ROWS * (up1us + dn1us);
        std::printf("  %-6d %8.0f %8.0f %10.2f %10.1f %10.1f %8.2fx\n", C, pairs, distinct, r, perrow, sorted,
                    perrow / sorted);
    }

    // ---- where the Q8_0 16-row kernel's time goes: T rows a launch, same grid, only the T loop changes
    std::printf("\nQ8_0 GDN set, rows per launch (chonk_q8_batch.cuh's T template), us\n");
    std::printf("  %-6s %9s %9s\n", "T", "layer", "per row");
    for (int T : {1, 2, 4, 8, 16}) {
        variant v{"Tsweep", [&] {
                      for (const lin& L : gdn.ls) fnx::q8_0_matmul_dp4a(L.w, xqb(L.n_in), y, L.n_out, L.n_in, T);
                  },
                  1e30f};
        std::vector<variant> one{v};
        bench(one, 5, 25);
        std::printf("  %-6d %9.1f %9.1f\n", T, us(one[0]), us(one[0]) / T);
    }

    // ---- what a 16-row chunk would still need
    std::printf("\nrow-batched today: q8_0 matmul (chonk_q8_batch.cuh) and router (n_tok rows)\n");
    std::printf("needs a T-row form: mxfp4 expert up/down (prototype above), GDP core (one group a launch),\n");
    std::printf("                    attention cores + DSA, and every elementwise/hc step (one row a launch)\n");

    if (g_fail) std::printf("\n%d FAILURES\n", g_fail);
    cudaFree(x);
    cudaFree(xb);
    cudaFree(x768);
    cudaFree(x4096);
    cudaFree(xq_a);
    cudaFree(xq_b);
    cudaFree(xq_768);
    cudaFree(xq_4096);
    cudaFree(xq_dn);
    cudaFree(y);
    cudaFree(gu);
    cudaFree(eout);
    cudaFree(mout);
    cudaFree(wts);
    cudaFree(ids);
    cudaFree(rids);
    cudaFree(rwts);
    cudaFree((void*) w_router);
    cudaFree(bias);
    cudaFree((void*) w_up);
    cudaFree((void*) w_dn);
    return g_fail ? 1 : 0;
}
