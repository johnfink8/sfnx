// Bit-exactness and speed of the chunk-wide Q8_1 activation quantization (src/chonk_rows.cuh, rows_q8_quant)
// against the one-warp-per-block kernel it replaced.
//
//   bin/chonk_rows_q8_test [reps]
//
// Every shape the prefill pass quantizes (N = 3072, 768, 6144, 12288, 2048, 4096, ... at T = 1, 64, 1024, 2418,
// and the strided rows the GDN/attention buffers use) is run through both kernels on the same activation and the
// output memcmp'd byte for byte. Then both are timed on the model's prep.qt mix: the 36-layer pass calls
// rows_q8_quant twice per layer with N = 3072 (72 launches per card), at T = 2418 for one chunk of 4096 and at
// T = 1024, 1024, 370 for the three chunks of 1024. GB/s is (T * N * 4 in + T * N / 32 * 36 out) / time.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_rows.cuh"

namespace fnx {
namespace chonk {
long rows_launches = 0;
}
}  // namespace fnx

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- the kernel this replaces, verbatim from 6870673 ------------------------------------------

namespace ref {

using fnx::Q8_0_QK;
using fnx::q8_1_block;

__global__ __launch_bounds__(32) void rows_q8_quant_kernel(const float * __restrict__ x, q8_1_block * __restrict__ xq,
                                                           int n, int xstride) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const int t = blockIdx.y;
    const float v = x[(size_t) t * xstride + b * Q8_0_QK + lane];
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    }
    const float d = m / 127.0f;
    q8_1_block & o = xq[(size_t) t * (n / Q8_0_QK) + b];
    if (lane == 0) {
        o.d = d == 0.0f ? 1.0f : d;
    }
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q = (int) rintf(v * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    o.qs[lane] = (int8_t) q;
}

inline void rows_q8_quant(const float * x, int xstride, q8_1_block * xq, int n, int n_rows, cudaStream_t stream) {
    const int nb = n / Q8_0_QK;
    if (nb <= 0 || n_rows <= 0) return;
    rows_q8_quant_kernel<<<dim3(nb, n_rows), 32, 0, stream>>>(x, xq, n, xstride);
}

}  // namespace ref

struct buf {
    void * p = nullptr;
    size_t bytes = 0;
    explicit buf(size_t b) : bytes(b) {
        ck(cudaMalloc(&p, b > 0 ? b : 1), "cudaMalloc");
    }
    ~buf() {
        if (p) cudaFree(p);
    }
    buf(const buf &) = delete;
    buf & operator=(const buf &) = delete;
};

size_t q8_bytes(int n, int T) { return (size_t) T * (size_t) (n / fnx::Q8_0_QK) * sizeof(fnx::q8_1_block); }

// Deterministic activation: mixed scales per block, plus edge blocks (all zero, tiny, huge, exact-zero rows so the
// d == 0 path is exercised).
std::vector<float> make_input(int n, int T, int xstride, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * xstride, 0.0f);
    for (int t = 0; t < T; ++t) {
        float * row = x.data() + (size_t) t * xstride;
        const int kind = t % 17;
        if (kind == 0) {
            continue;  // all zero row (d -> 1.0, q -> 0)
        }
        for (int b = 0; b < n / 32; ++b) {
            const float scale = kind == 1 ? 1e-30f : kind == 2 ? 1e30f : kind == 3 ? 1e-8f : (0.25f + (b % 7) * 0.5f);
            for (int j = 0; j < 32; ++j) row[b * 32 + j] = (float) nd(rng) * scale;
        }
        const int nb = n / 32;
        if (nb > 1) {
            if (kind == 4) {
                // one large element per block: rest tiny, so inv/rint edge values
                for (int b = 0; b < nb; ++b) {
                    for (int j = 0; j < 32; ++j) row[b * 32 + j] = 1e-6f * (float) nd(rng);
                    row[b * 32 + (b % 32)] = ((b & 1) ? -1.0f : 1.0f) * 1.0f;
                }
            } else if (kind == 5) {
                // values near the clamp boundary
                for (int b = 0; b < nb; ++b) {
                    const float top = ((b & 1) ? -1.0f : 1.0f) * 127.0f;
                    for (int j = 0; j < 32; ++j) row[b * 32 + j] = (j == 0 ? top : (top * (j - 16) / 16.0f));
                }
            }
        }
        for (int i = n; i < xstride; ++i) row[i] = 1234.5f;  // padding must not be read
    }
    return x;
}

void check_shape(int n, int xstride, int T, uint32_t seed) {
    std::vector<float> hx = make_input(n, T, xstride, seed);
    buf dx((size_t) T * xstride * sizeof(float));
    buf out_ref(q8_bytes(n, T)), out_new(q8_bytes(n, T));
    ck(cudaMemcpy(dx.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D");
    ck(cudaMemset(out_ref.p, 0xa5, out_ref.bytes), "memset ref");
    ck(cudaMemset(out_new.p, 0xa5, out_new.bytes), "memset new");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    ref::rows_q8_quant((const float *) dx.p, xstride, (fnx::q8_1_block *) out_ref.p, n, T, st);
    fnx::chonk::rows_q8_quant((const float *) dx.p, xstride, (fnx::q8_1_block *) out_new.p, n, T, st);
    ck(cudaGetLastError(), "launch");
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<unsigned char> a(out_ref.bytes), b(out_new.bytes);
    ck(cudaMemcpy(a.data(), out_ref.p, a.size(), cudaMemcpyDeviceToHost), "D2H ref");
    ck(cudaMemcpy(b.data(), out_new.p, b.size(), cudaMemcpyDeviceToHost), "D2H new");
    if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
        size_t at = 0;
        while (a[at] == b[at]) ++at;
        std::printf("FAIL bit mismatch N=%d xstride=%d T=%d at byte %zu (block %zu, off %zu): ref %02x new %02x\n", n,
                    xstride, T, at, at / sizeof(fnx::q8_1_block), at % sizeof(fnx::q8_1_block), a[at], b[at]);
        ++g_fail;
    }
    // the launch must not have written past the buffer
    ck(cudaStreamDestroy(st), "stream destroy");
}

// Time a batch of `calls` identical launches; returns ms of the whole batch (min over reps).
double time_batch(bool use_ref, int n, int xstride, int T, int calls, int reps) {
    buf dx((size_t) T * xstride * sizeof(float));
    buf out(q8_bytes(n, T));
    ck(cudaMemset(dx.p, 0, dx.bytes), "memset");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    auto run = [&]() {
        for (int i = 0; i < calls; ++i) {
            if (use_ref)
                ref::rows_q8_quant((const float *) dx.p, xstride, (fnx::q8_1_block *) out.p, n, T, st);
            else
                fnx::chonk::rows_q8_quant((const float *) dx.p, xstride, (fnx::q8_1_block *) out.p, n, T, st);
        }
    };
    for (int i = 0; i < 3; ++i) run();
    ck(cudaStreamSynchronize(st), "warmup");
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "ev");
        ck(cudaEventCreate(&b), "ev");
        ck(cudaEventRecord(a, st), "rec");
        run();
        ck(cudaEventRecord(b, st), "rec");
        ck(cudaEventSynchronize(b), "ev sync");
        float m = 0;
        ck(cudaEventElapsedTime(&m, a, b), "elapsed");
        ms.push_back(m);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    ck(cudaStreamDestroy(st), "stream destroy");
    std::sort(ms.begin(), ms.end());
    return ms[0];
}

double q8_gb(int n, int T) {
    return ((double) T * n * 4.0 + (double) T * (n / 32) * 36.0) / 1e9;
}

}  // namespace

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    int sms = 0;
    size_t freem = 0, totalm = 0;
    ck(cudaSetDevice(0), "set device");
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
    ck(cudaMemGetInfo(&freem, &totalm), "mem info");
    std::printf("%d SMs, %.1f GiB total\n", sms, totalm / (1024.0 * 1024.0 * 1024.0));

    const int Ns[] = {32, 64, 768, 1024, 2048, 3072, 4096, 6144, 12288};
    const int Ts[] = {1, 64, 1024, 2418};
    for (int n : Ns) {
        for (int T : Ts) {
            check_shape(n, n, T, 100u + (uint32_t) n * 7u + (uint32_t) T);
        }
    }
    // the strided row layouts the pass uses (GDN / attention buffers)
    const int strided[][3] = {{3072, 4096, 1024}, {3072, 12288, 1024}, {2048, 12288, 1024}, {4096, 4096, 1024},
                              {768, 3072, 1024},  {2048, 3072, 2418},  {12288, 12288, 64}, {3072, 3072, 2418},
                              {3072, 3072, 370},  {768, 768, 2418},   {6144, 6144, 2418}, {12288, 12288, 2418}};
    for (const auto & s : strided) check_shape(s[0], s[1], s[2], 900u + (uint32_t) s[0] + (uint32_t) s[1]);
    if (g_fail == 0) {
        std::printf("bit-exact: %zu shapes, memcmp clean\n", sizeof(Ns) / sizeof(Ns[0]) * 4ul + 12ul);
    } else {
        std::printf("BIT MISMATCHES: %d\n", g_fail);
        return 1;
    }

    // Single-call bandwidth on the shapes the pass quantizes.
    struct shape {
        int n, T;
    };
    const shape shapes[] = {{3072, 2418}, {3072, 1024}, {3072, 370}, {768, 2418}, {6144, 2418}, {12288, 2418},
                            {2048, 2418}};
    std::printf("\nper-call (min of %d, 20 launches/rep):\n", reps);
    std::printf("%6s %5s | %10s %9s | %10s %9s | %8s\n", "N", "T", "ref us", "ref GB/s", "new us", "new GB/s",
                "speedup");
    for (const auto & s : shapes) {
        const double r = time_batch(true, s.n, s.n, s.T, 20, reps) * 1e3 / 20.0;
        const double nw = time_batch(false, s.n, s.n, s.T, 20, reps) * 1e3 / 20.0;
        const double gb = q8_gb(s.n, s.T);
        std::printf("%6d %5d | %10.2f %9.1f | %10.2f %9.1f | %7.2fx\n", s.n, s.T, r, gb / (r * 1e-6),
                    nw, gb / (nw * 1e-6), r / nw);
    }

    // The pass's prep.qt mix: 72 calls per card (2 per layer) of N = 3072 at the chunk's rows.
    std::printf("\nprep.qt mix (72 calls of N=3072 per card, min of %d):\n", reps);
    for (int chunk : {4096, 1024}) {
        const int Ts_mix[3] = {1024, 1024, 370};
        const int nchunks = chunk == 4096 ? 1 : 3;
        double ref_ms = 0, new_ms = 0, gb = 0;
        for (int c = 0; c < nchunks; ++c) {
            const int T = chunk == 4096 ? 2418 : Ts_mix[c];
            ref_ms += time_batch(true, 3072, 3072, T, 72, reps);
            new_ms += time_batch(false, 3072, 3072, T, 72, reps);
            gb += 72.0 * q8_gb(3072, T);
        }
        std::printf("chunk %4d: ref %6.1f ms (%5.1f GB/s)  new %6.1f ms (%5.1f GB/s)  speedup %.2fx  [%.2f GB]\n", chunk,
                    ref_ms, gb / (ref_ms * 1e-3), new_ms, gb / (new_ms * 1e-3), ref_ms / new_ms, gb);
    }
    if (g_fail) {
        std::printf("FAILURES: %d\n", g_fail);
        return 1;
    }
    return 0;
}
