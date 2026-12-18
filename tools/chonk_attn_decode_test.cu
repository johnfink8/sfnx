// The one-token cost of src/chonk_attn_mma.cuh, split by phase, with the exactness golden either side of a change.
//
// Build (release header):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_decode_test.cu -o /tmp/attn_dec
// Build (phase clocks):
//   ... -DCHONK_ATTN_MMA_PROF ... -o /tmp/attn_dec_prof
//
//   /tmp/attn_dec [--dump DIR | --check DIR] [--pos N] [--reps N]
//
// --dump writes the kernel's output for each checked position as raw f32 (pos_<N>.bin); --check memcmps it, which
// is how a change is proved bit-identical rather than merely inside the 5e-4 exactness bar.  (The bar is checked
// against the double-precision CPU reference either way.)
//
// The timings are events around a repeated launch at one position, so they are the launch's own cost and nothing
// else: the full call (kernel + fold), the kernel alone (launched here at a chosen split count), and the fold
// alone.  With CHONK_ATTN_MMA_PROF the kernel also stamps clock64() at each phase boundary (q staging, score
// pass, score scatter, softmax, PV pass, output staging, global write) per block, which is printed as cycles and
// microseconds per phase.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_mma.cuh"

// A release header carries no phase stamps; the probe kernels here are the only users, so they compile to
// nothing without the profile build.
#ifndef ATTN_MMA_PROF_MARK
#define ATTN_MMA_PROF_MARK(i) do {} while (0)
#endif

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;
constexpr int SPLITS = fnx::ATTN_MMA_MAXSPLIT;
constexpr int FOLD_TB = 64;  // the fold's block: one head's 256 dims at four a thread
constexpr double TOL = 5e-4;

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

uint16_t to_h(float x) {
    return __half_raw(__float2half_rn(x)).x;
}

// Double-precision causal reference over the f16 cache laid out [dim][max_pos]; one query token at pos0.
void ref_attn(const std::vector<float> & q, const std::vector<uint16_t> & kc, const std::vector<uint16_t> & vc,
              int max_pos, int pos0, std::vector<double> & out) {
    out.assign((size_t) HEADS * HD, 0.0);
    const int nvalid = std::min(pos0 + 1, max_pos);
    std::vector<double> score(MAXPOS), prob(MAXPOS);
    for (int h = 0; h < HEADS; ++h) {
        const float * qh = q.data() + (size_t) h * HD;
        double mx = -INFINITY;
        for (int p = 0; p < nvalid; ++p) {
            double s = 0.0;
            for (int d = 0; d < HD; ++d) {
                s += (double) qh[d] * (double) __half2float(__ushort_as_half(kc[(size_t) d * max_pos + p]));
            }
            score[p] = s * (double) fnx::CHONK_ATTN_SCALE;
            if (score[p] > mx) mx = score[p];
        }
        double sum = 0.0;
        for (int p = 0; p < nvalid; ++p) {
            prob[p] = std::exp(score[p] - mx);
            sum += prob[p];
        }
        for (int d = 0; d < HD; ++d) {
            double a = 0.0;
            for (int p = 0; p < nvalid; ++p) a += prob[p] * (double) __half2float(__ushort_as_half(vc[(size_t) d * max_pos + p]));
            out[(size_t) h * HD + d] = a / sum;
        }
    }
}

// --- measurement-only kernels: what is the floor, what do the tile loads alone cost, and is the fold's
// latency the fold's shape rather than its arithmetic ------------------------------------------------
__global__ void noop_kernel() {}

// The score pass's and PV pass's global reads and shared-memory stores, with no mma and no softmax: both
// stages of K then both stages of V, the same functions chonk_attn_mma_body calls.
__global__ __launch_bounds__(fnx::ATTN_MMA_THREADS) void stage_only_kernel(const __half * __restrict__ kc,
                                                                          const __half * __restrict__ vc, int np,
                                                                          int max_pos, float * __restrict__ sink) {
    extern __shared__ __align__(16) char smem_raw[];
    fnx::AttnMmaSmem & s = *reinterpret_cast<fnx::AttnMmaSmem *>(smem_raw);
    const int tid = threadIdx.x;
    const int p0 = blockIdx.x * fnx::ATTN_MMA_CH;
    constexpr int NST = fnx::CHONK_ATTN_HDIM / fnx::ATTN_MMA_DK;
    fnx::AttnTile tl;
    fnx::attn_tile_load(tl, kc, 0, p0, np, max_pos, false, tid);
    fnx::attn_tile_store(s, tl, kc, 0, p0, np, max_pos, false, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * fnx::ATTN_MMA_DK;
        if (i + 1 < NST) fnx::attn_tile_load(tl, kc, dchunk + fnx::ATTN_MMA_DK, p0, np, max_pos, false, tid);
        __syncthreads();
        if (i + 1 < NST) {
            fnx::attn_tile_store(s, tl, kc, dchunk + fnx::ATTN_MMA_DK, p0, np, max_pos, false, tid);
            __syncthreads();
        }
    }
    fnx::attn_tile_load(tl, vc, 0, p0, np, max_pos, true, tid);
    fnx::attn_tile_store(s, tl, vc, 0, p0, np, max_pos, true, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * fnx::ATTN_MMA_DK;
        if (i + 1 < NST) fnx::attn_tile_load(tl, vc, dchunk + fnx::ATTN_MMA_DK, p0, np, max_pos, true, tid);
        __syncthreads();
        if (i + 1 < NST) {
            fnx::attn_tile_store(s, tl, vc, dchunk + fnx::ATTN_MMA_DK, p0, np, max_pos, true, tid);
            __syncthreads();
        }
    }
    if (tid == 0) sink[blockIdx.x] = __half2float(s.kv[0]) + __half2float(s.qh[0]);
}

// The tile staging with every global load of the split's K and V range issued before any of them is stored,
// against stage_only_kernel's stage-by-stage form: if the exposed global latency (not the bytes) is what the
// staging costs, this is several times faster.
__global__ __launch_bounds__(fnx::ATTN_MMA_THREADS) void stage_batch_kernel(const __half * __restrict__ kc,
                                                                          const __half * __restrict__ vc, int np,
                                                                          int max_pos, float * __restrict__ sink) {
    extern __shared__ __align__(16) char smem_raw[];
    fnx::AttnMmaSmem & s = *reinterpret_cast<fnx::AttnMmaSmem *>(smem_raw);
    const int tid = threadIdx.x;
    const int p0 = blockIdx.x * fnx::ATTN_MMA_CH;
    constexpr int NPT = fnx::ATTN_MMA_NPT;
    constexpr int OCT = fnx::ATTN_MMA_OCT;
    uint4 kv[4][NPT];
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const __half * src = st < 2 ? kc : vc;
        const int dchunk = (st & 1) * fnx::ATTN_MMA_DK;
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int e = tid + i * fnx::ATTN_MMA_THREADS;
            const int d = e / OCT, po = (e % OCT) * 8;
            kv[st][i] = *reinterpret_cast<const uint4 *>(src + (size_t) (dchunk + d) * max_pos + p0 + po);
        }
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
            const int e = tid + i * fnx::ATTN_MMA_THREADS;
            const int d = e / OCT, po = (e % OCT) * 8;
            *reinterpret_cast<uint4 *>(s.kv + d * fnx::ATTN_MMA_SV_LD + po) = kv[st][i];
        }
        if (st == 0) __syncthreads();
    }
    __syncthreads();
    if (tid == 0) sink[blockIdx.x] = __half2float(s.kv[0]);
}

// The score pass's inner loop, copied exactly out of chonk_attn_mma_body and varied one thing at a time, so the
// phase clock's ~6 us can be attributed: MODE 0 is the body's own loop (q hi+lo, dependent accumulation),
// MODE 1 drops the lo HMMA and its fragment load (what the exactness split costs), MODE 2 keeps both HMMAs but
// accumulates the lo pass into a second register set (is the dependent chain the cost?), MODE 3 keeps both
// HMMAs and the q loads but reads one b fragment for every k4 (what the cache gathers cost).
// np is fixed at ATTN_MMA_CH, the one-token split width, and the tile staging is the body's own functions.
template <int MODE>
__global__ __launch_bounds__(fnx::ATTN_MMA_THREADS) void score_probe_kernel(const __half * __restrict__ kc,
                                                                           const float * __restrict__ q,
                                                                           int max_pos, float * __restrict__ sink) {
    extern __shared__ __align__(16) char smem_raw[];
    fnx::AttnMmaSmem & s = *reinterpret_cast<fnx::AttnMmaSmem *>(smem_raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p0 = blockIdx.x * fnx::ATTN_MMA_CH, np = fnx::ATTN_MMA_CH;
    const int quad = (lane >> 2) & 3;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int hd_a = (quad >> 1) * 8 + rl;
    const int bc = (quad & 1) * 8 + rl;
    const int wpos = warp * 16;
    ATTN_MMA_PROF_MARK(0);
    // q as the body stages it
    for (int e = tid * 4; e < HEADS * HD; e += fnx::ATTN_MMA_THREADS * 4) {
        const float4 x = *reinterpret_cast<const float4 *>(q + e);
        const int h = e / HD, d = e % HD;
        const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half hi = __float2half_rn(xv[j]);
            s.qh[h * fnx::ATTN_MMA_SQ_LD + d + j] = hi;
            s.ql[h * fnx::ATTN_MMA_SQ_LD + d + j] = __float2half_rn(xv[j] - __half2float(hi));
        }
    }
    ATTN_MMA_PROF_MARK(1);
    float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int NST = HD / fnx::ATTN_MMA_DK;
    fnx::AttnTile tl;
    fnx::attn_tile_load(tl, kc, 0, p0, np, max_pos, false, tid);
    fnx::attn_tile_store(s, tl, kc, 0, p0, np, max_pos, false, tid);
    __syncthreads();
    for (int i = 0; i < NST; ++i) {
        const int dchunk = i * fnx::ATTN_MMA_DK;
        if (i + 1 < NST) fnx::attn_tile_load(tl, kc, dchunk + fnx::ATTN_MMA_DK, p0, np, max_pos, false, tid);
        const __half * bp = s.kv + (wpos + bc);
        if (wpos < np) {
            for (int k4 = 0; k4 < fnx::ATTN_MMA_DK / 4; ++k4) {
                const int kl = 4 * k4;
                unsigned a0, a1, a0l, a1l, b0, b1;
                fnx::attn_ld4(s.qh + hd_a * fnx::ATTN_MMA_SQ_LD + dchunk + kl, a0, a1);
                fnx::attn_ld4(s.ql + hd_a * fnx::ATTN_MMA_SQ_LD + dchunk + kl, a0l, a1l);
                if (MODE == 3) {
                    b0 = a0;
                    b1 = a1;
                } else {
                    b0 = fnx::attn_pack2(bp[kl * fnx::ATTN_MMA_SV_LD], bp[(kl + 1) * fnx::ATTN_MMA_SV_LD]);
                    b1 = fnx::attn_pack2(bp[(kl + 2) * fnx::ATTN_MMA_SV_LD], bp[(kl + 3) * fnx::ATTN_MMA_SV_LD]);
                }
                fnx::attn_mma884(sc, a0, a1, b0, b1);
                if (MODE == 1) continue;
                if (MODE == 2)
                    fnx::attn_mma884(sc2, a0l, a1l, b0, b1);
                else
                    fnx::attn_mma884(sc, a0l, a1l, b0, b1);
            }
        }
        __syncthreads();
        if (i + 1 < NST) {
            fnx::attn_tile_store(s, tl, kc, dchunk + fnx::ATTN_MMA_DK, p0, np, max_pos, false, tid);
            __syncthreads();
        }
    }
    ATTN_MMA_PROF_MARK(2);
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) t += sc[j] + sc2[j];
        sink[blockIdx.x] = t;
    }
}

// The probe kernels take ATTN_MMA_SMEM of dynamic shared memory, like the real one, so they need the same
// opt-in; without it the launch fails silently and the timing measures a failed launch.
template <class K>
void opt_in_big_smem(K kernel) {
    check_cuda(cudaFuncSetAttribute((const void *) kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int) fnx::ATTN_MMA_SMEM),
               "probe smem");
}

// --- the phases the profile build stamps -------------------------------------------------------------
#ifdef CHONK_ATTN_MMA_PROF
static const char * const PHASE[fnx::ATTN_MMA_PROF_N] = {"enter", "q stage", "score", "scatter", "softmax",
                                                         "pv", "out stage", "write"};
#endif

// Event-timed repeated launch of something, in microseconds per call; the lambda does the launches.
template <class F>
double time_it(F && f, int reps) {
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event");
    check_cuda(cudaEventCreate(&b), "event");
    f();  // warm
    check_cuda(cudaDeviceSynchronize(), "sync");
    check_cuda(cudaEventRecord(a), "record");
    for (int i = 0; i < reps; ++i) f();
    check_cuda(cudaEventRecord(b), "record");
    check_cuda(cudaEventSynchronize(b), "sync");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms * 1000.0 / (double) reps;
}

void dump_or_check(const char * dir, const char * mode, int pos, const std::vector<float> & out) {
    if (dir == nullptr) return;
    char path[1024];
    std::snprintf(path, sizeof path, "%s/pos_%d.bin", dir, pos);
    if (std::strcmp(mode, "dump") == 0) {
        std::FILE * f = std::fopen(path, "wb");
        if (f == nullptr) {
            fail("cannot open dump file");
            return;
        }
        const size_t n = out.size() * sizeof(float);
        if (std::fwrite(out.data(), 1, n, f) != n) fail("short dump write");
        std::fclose(f);
        return;
    }
    std::FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        fail("cannot open golden file (dump one first)");
        return;
    }
    std::vector<float> gold(out.size());
    const size_t n = std::fread(gold.data(), 1, gold.size() * sizeof(float), f);
    std::fclose(f);
    if (n != gold.size() * sizeof(float)) {
        fail("short golden read");
        return;
    }
    if (std::memcmp(gold.data(), out.data(), gold.size() * sizeof(float)) != 0) {
        size_t bad = 0;
        for (size_t i = 0; i < gold.size(); ++i) bad += std::memcmp(&gold[i], &out[i], sizeof(float)) != 0;
        std::printf("  pos %4d: NOT bit-identical (%zu of %zu floats differ)\n", pos, bad, gold.size());
        fail("bit-identity");
    } else {
        std::printf("  pos %4d: bit-identical (%zu floats)\n", pos, gold.size());
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const char * dir = nullptr;
    const char * mode = nullptr;
    int pos_arg = -1, reps = 300;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dir = argv[++i];
            mode = "dump";
        } else if (std::strcmp(argv[i], "--check") == 0 && i + 1 < argc) {
            dir = argv[++i];
            mode = "check";
        } else if (std::strcmp(argv[i], "--pos") == 0 && i + 1 < argc) {
            pos_arg = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else {
            std::printf("usage: %s [--dump DIR | --check DIR] [--pos N] [--reps N]\n", argv[0]);
            return 2;
        }
    }

    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "device");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "props");
    std::printf("device %d: %s, %d SMs, clock %d kHz\n", dev, prop.name, prop.multiProcessorCount,
                prop.clockRate);

    const size_t cache_n = (size_t) HD * MAXPOS;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q((size_t) HEADS * HD);
    for (float & x : q) x = nd(rng);
    std::vector<uint16_t> kh(cache_n), vh(cache_n);
    {
        std::normal_distribution<float> kd(0.0f, 0.3f);
        for (size_t i = 0; i < cache_n; ++i) {
            kh[i] = to_h(kd(rng));
            vh[i] = to_h(kd(rng));
        }
    }

    device_buffer q_d(q.size() * sizeof(float));
    device_buffer k_d(cache_n * sizeof(uint16_t));
    device_buffer v_d(cache_n * sizeof(uint16_t));
    device_buffer out_d((size_t) HEADS * HD * sizeof(float));
    const int wsplits = fnx::chonk_attn_mma_splits(MAXPOS - 1, MAXPOS, 1);
    const size_t ws_bytes = fnx::chonk_attn_mma_workspace(1, wsplits);
    device_buffer ws_d(ws_bytes);
    check_cuda(cudaMemcpy(q_d.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "q");
    check_cuda(cudaMemcpy(k_d.p, kh.data(), kh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "k");
    check_cuda(cudaMemcpy(v_d.p, vh.data(), vh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "v");

#ifdef CHONK_ATTN_MMA_PROF
    device_buffer prof_d((size_t) SPLITS * fnx::ATTN_MMA_PROF_N * sizeof(unsigned long long));
    unsigned long long * prof = static_cast<unsigned long long *>(prof_d.p);
    check_cuda(cudaMemset(prof_d.p, 0, (size_t) SPLITS * fnx::ATTN_MMA_PROF_N * sizeof(unsigned long long)),
               "prof");
    check_cuda(cudaMemcpyToSymbol(fnx::g_attn_mma_prof, &prof, sizeof prof), "symbol");
#endif

    const float * qp = static_cast<const float *>(q_d.p);
    const __half * kp = static_cast<const __half *>(k_d.p);
    const __half * vp = static_cast<const __half *>(v_d.p);
    float * outp = static_cast<float *>(out_d.p);
    float * wsp = static_cast<float *>(ws_d.p);

    // --- exactness: the double reference at the positions a decode actually visits -------------
    std::printf("split count at the last position: %d (ATTN_MMA_CH %d)\n", wsplits, fnx::ATTN_MMA_CH);
    const int positions[] = {0, 1, 127, 128, 129, 2047};
    const int npos = (int) (sizeof positions / sizeof positions[0]);
    std::vector<float> out_host((size_t) HEADS * HD);
    for (int i = 0; i < npos; ++i) {
        const int pos = positions[i];
        check_cuda(cudaMemset(ws_d.p, 0, ws_bytes), "ws");
        fnx::chonk_attn_mma(qp, kp, vp, pos, pos + 1, MAXPOS, 1, outp, wsp);
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaMemcpy(out_host.data(), outp, out_host.size() * sizeof(float), cudaMemcpyDeviceToHost), "out");
        std::vector<double> ref;
        ref_attn(q, kh, vh, MAXPOS, pos, ref);
        double worst = 0.0;
        for (size_t e = 0; e < ref.size(); ++e) worst = std::max(worst, std::fabs((double) out_host[e] - ref[e]));
        std::printf("  pos %4d: max |kernel - double ref| = %.3e %s\n", pos, worst, worst <= TOL ? "ok" : "OVER");
        if (worst > TOL) fail("exactness bar");
        dump_or_check(dir, mode, pos, out_host);
    }

    if (pos_arg < 0) pos_arg = MAXPOS - 1;
    const int nsplit = fnx::chonk_attn_mma_splits(pos_arg, pos_arg + 1, 1);
    std::printf("\ntiming at pos %d, nsplit %d, %d reps\n", pos_arg, nsplit, reps);

    // --- the call as the decode loop issues it ------------------------------------------------
    const double us_call = time_it([&] { fnx::chonk_attn_mma(qp, kp, vp, pos_arg, pos_arg + 1, MAXPOS, 1, outp, wsp); },
                                   reps);
    // --- the two launches separately ------------------------------------------------------------
    float * part = wsp;
    float * pm = wsp + (size_t) nsplit * HEADS * HD;
    float * pl = pm + (size_t) nsplit * HEADS;
    const double us_kern = time_it(
            [&] {
                fnx::chonk_attn_mma_kernel<<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                        qp, kp, vp, pos_arg, pos_arg + 1, MAXPOS, nsplit, part, pm, pl, outp);
            },
            reps);
    const double us_fold = time_it([&] { fnx::chonk_attn_mma_fold_kernel<<<dim3(HEADS, 1), FOLD_TB>>>(part, pm, pl, nsplit, outp); },
                                   reps);
    std::printf("  full call      %8.2f us\n", us_call);
    std::printf("  mma kernel     %8.2f us  (%.2f us/block in the grid's critical path)\n", us_kern, us_kern);
    std::printf("  fold kernel    %8.2f us\n", us_fold);
    std::printf("  kernel + fold  %8.2f us  (call - that = %.2f us of launch gap)\n", us_kern + us_fold,
                us_call - us_kern - us_fold);

    // --- how the kernel scales with the split count: flat means the per-block work is the cost ---
    std::printf("\n  mma kernel vs split count (same pos, empty splits past the range):\n");
    for (int sp = 1; sp <= SPLITS; sp *= 2) {
        const double us = time_it(
                [&] {
                    fnx::chonk_attn_mma_kernel<<<dim3(sp, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                            qp, kp, vp, pos_arg, pos_arg + 1, MAXPOS, sp, part, pm, pl, outp);
                },
                reps);
        std::printf("    nsplit %2d: %7.2f us\n", sp, us);
    }

    // --- the floor: what an empty launch costs, so the fold's 16-block grid can be read against it ---
    {
        const double us16 = time_it([&] { noop_kernel<<<dim3(16, 1), 64>>>(); }, reps);
        const double us64 = time_it([&] { noop_kernel<<<dim3(64, 1), 64>>>(); }, reps);
        const double us16b = time_it([&] { noop_kernel<<<dim3(16, 1), 256>>>(); }, reps);
        std::printf("\n  empty launch floor: 16x64 %.2f us, 16x256 %.2f us, 64x64 %.2f us\n", us16, us16b, us64);
    }

    // --- the tile loads and stores alone (both K stages, both V stages) ------------------------------
    {
        opt_in_big_smem(&stage_only_kernel);
        opt_in_big_smem(&stage_batch_kernel);
        device_buffer sink((size_t) SPLITS * sizeof(float));
        const double us_stage = time_it(
                [&] {
                    stage_only_kernel<<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                            kp, vp, fnx::ATTN_MMA_CH, MAXPOS, static_cast<float *>(sink.p));
                },
                reps);
        std::printf("  tile stage only (K+V)              %8.2f us\n", us_stage);
        const double us_batch = time_it(
                [&] {
                    stage_batch_kernel<<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                            kp, vp, fnx::ATTN_MMA_CH, MAXPOS, static_cast<float *>(sink.p));
                },
                reps);
        std::printf("  tile stage, all loads then stores  %8.2f us\n", us_batch);
    }

    // --- the score pass's inner loop, varied one thing at a time --------------------------------------
    {
        opt_in_big_smem(&score_probe_kernel<0>);
        opt_in_big_smem(&score_probe_kernel<1>);
        opt_in_big_smem(&score_probe_kernel<2>);
        opt_in_big_smem(&score_probe_kernel<3>);
        device_buffer sink((size_t) SPLITS * sizeof(float));
        float * sp = static_cast<float *>(sink.p);
        const double m0 = time_it([&] {
            score_probe_kernel<0><<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(kp, qp, MAXPOS, sp);
        }, reps);
        const double m1 = time_it([&] {
            score_probe_kernel<1><<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(kp, qp, MAXPOS, sp);
        }, reps);
        const double m2 = time_it([&] {
            score_probe_kernel<2><<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(kp, qp, MAXPOS, sp);
        }, reps);
        const double m3 = time_it([&] {
            score_probe_kernel<3><<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(kp, qp, MAXPOS, sp);
        }, reps);
        std::printf("\n  score pass probes (same loop, one thing changed):\n");
        std::printf("    as shipped (hi+lo, dependent)     %7.2f us\n", m0);
        std::printf("    hi only (no exactness split)     %7.2f us  (lo pass costs %.2f us)\n", m1, m0 - m1);
        std::printf("    hi+lo, separate accumulators     %7.2f us\n", m2);
        std::printf("    hi+lo, no cache gathers (b = a)  %7.2f us  (gathers cost %.2f us)\n", m3, m0 - m3);
    }

    // --- the fold's own output, memcmp against the unsplit call (bit-identity, not the 5e-4 bar) ------
    {
        std::vector<float> ref(out_host.size());
        check_cuda(cudaMemset(ws_d.p, 0, ws_bytes), "ws");
        fnx::chonk_attn_mma(qp, kp, vp, pos_arg, pos_arg + 1, MAXPOS, 1, outp, wsp);
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaMemcpy(ref.data(), outp, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "ref");
        check_cuda(cudaMemset(outp, 0, ref.size() * sizeof(float)), "out");
        fnx::chonk_attn_mma_kernel<<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                qp, kp, vp, pos_arg, pos_arg + 1, MAXPOS, nsplit, part, pm, pl, outp);
        fnx::chonk_attn_mma_fold_kernel<<<dim3(HEADS, 1), FOLD_TB>>>(part, pm, pl, nsplit, outp);
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaMemcpy(out_host.data(), outp, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "out");
        const bool same = std::memcmp(ref.data(), out_host.data(), ref.size() * sizeof(float)) == 0;
        std::printf("\n  splits + fold vs the unsplit call: %s\n", same ? "bit-identical" : "DIFFERS");
        if (!same) fail("fold changed the answer");
    }

#ifdef CHONK_ATTN_MMA_PROF
    // --- the phase stamps: one row per block, averaged over the grid ------------------------------
    {
        const double ghz = (double) prop.clockRate / 1e6;  // kHz -> GHz
        std::vector<unsigned long long> host((size_t) SPLITS * fnx::ATTN_MMA_PROF_N);
        auto print_phases = [&](const char * label, int blocks, auto launch) {
            check_cuda(cudaMemset(prof_d.p, 0,
                                  (size_t) SPLITS * fnx::ATTN_MMA_PROF_N * sizeof(unsigned long long)),
                       "prof");
            launch();
            check_cuda(cudaDeviceSynchronize(), "sync");
            check_cuda(cudaMemcpy(host.data(), prof_d.p, host.size() * sizeof(unsigned long long),
                                  cudaMemcpyDeviceToHost),
                       "prof");
            std::printf("\n  %s: phase clocks, pos %d, %d blocks (mean per block):\n", label, pos_arg, blocks);
            unsigned long long prev = 0;
            bool first = true;
            double total = 0.0;
            for (int ph = 0; ph < fnx::ATTN_MMA_PROF_N; ++ph) {
                unsigned long long mean = 0;
                int n = 0;
                for (int b = 0; b < blocks; ++b) {
                    const unsigned long long v = host[(size_t) b * fnx::ATTN_MMA_PROF_N + ph];
                    if (v != 0) {
                        mean += v;
                        ++n;
                    }
                }
                if (n == 0) continue;
                mean /= (unsigned long long) n;
                if (first) {
                    prev = mean;
                    first = false;
                }
                const double du = (double) (mean - prev) / (ghz * 1e3);
                total += du;
                std::printf("    %-9s %10llu cycles %8.2f us\n", PHASE[ph], mean - prev, du);
                prev = mean;
            }
            std::printf("    %-9s %21s %8.2f us\n", "sum", "", total);
        };
        device_buffer sink((size_t) SPLITS * sizeof(float));
        print_phases("chonk_attn_mma_kernel", nsplit, [&] {
            fnx::chonk_attn_mma_kernel<<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                    qp, kp, vp, pos_arg, pos_arg + 1, MAXPOS, nsplit, part, pm, pl, outp);
        });
        print_phases("score_probe<0>", nsplit, [&] {
            score_probe_kernel<0><<<dim3(nsplit, 1), fnx::ATTN_MMA_THREADS, fnx::ATTN_MMA_SMEM>>>(
                    kp, qp, MAXPOS, static_cast<float *>(sink.p));
        });

    }
#endif

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
