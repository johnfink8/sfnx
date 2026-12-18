// Test + benchmark for src/chonk_dsa_f16.cuh: the DSA lightning indexer with an f16 key cache.
//
// Checked, against a double-precision CPU reference computed from the half-rounded keys:
//   - chonk_dsa_f16_key appends __float2half_rn(LayerNorm_128(Wk*x)), the f32 key rounded;
//   - chonk_dsa_f16_scores scores every cached position (f32 accumulation);
//   - chonk_dsa_f16_step's mask / compacted ids / n_kept are the reference top-2048.
// Then, at 32k and 262k cached positions, the f16 score kernel vs the f32 one (src/chonk_dsa.cuh)
// vs an f32 kernel with the same 32-lane x 16-byte row fetch as the f16 kernel (so the bandwidth
// half of the change can be separated from the load shape): min-of-N interleaved timing on the
// visible GPU, the score error, and the top-2048 id overlap between the f16 and f32 paths.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_dsa_f16_test.cu -o /tmp/chonk_dsa_f16_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_dsa_f16_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "../src/chonk_dsa.cuh"
#include "../src/chonk_dsa_f16.cuh"

namespace {

constexpr int N = fnx::CHONK_DSA_NEMBD;
constexpr int KD = fnx::CHONK_DSA_KEYDIM;
constexpr int QH = fnx::CHONK_DSA_QHEADS;
constexpr int QD = fnx::CHONK_DSA_QDIM;
constexpr int TOPK = fnx::CHONK_DSA_TOPK;
constexpr double EPS = (double) fnx::CHONK_DSA_EPS;

int g_fail = 0;

void fail(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::printf("FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
    ++g_fail;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    template <typename T>
    T * get() const { return (T *) p; }
};

struct host_set {
    std::vector<float> x;      // [3072]
    std::vector<float> wk;     // [128][3072]
    std::vector<float> wqb;    // [512][3072]
    std::vector<float> wproj;  // [4][3072]
    std::vector<float> gk, bk, gq, bq;
};

struct ref_layer {
    std::vector<double> k_idx;  // [128]
    std::vector<double> q;      // [512]
    std::vector<double> w;      // [4]
};

std::vector<double> to_double(const std::vector<float> & v) {
    return std::vector<double>(v.begin(), v.end());
}

std::vector<double> matvec_ref(const std::vector<float> & w, const std::vector<double> & x, int n_out) {
    const int n_in = (int) x.size();
    std::vector<double> y((size_t) n_out);
    for (int o = 0; o < n_out; ++o) {
        double s = 0.0;
        const float * row = w.data() + (size_t) o * n_in;
        for (int i = 0; i < n_in; ++i) {
            s += (double) row[i] * x[(size_t) i];
        }
        y[(size_t) o] = s;
    }
    return y;
}

std::vector<double> ln_ref(const std::vector<double> & x, const std::vector<float> & g,
                           const std::vector<float> & b) {
    const int n = (int) x.size();
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += x[(size_t) i];
    }
    const double mean = sum / n;
    double vs = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = x[(size_t) i] - mean;
        vs += d * d;
    }
    const double inv = 1.0 / std::sqrt(vs / n + EPS);
    std::vector<double> y((size_t) n);
    for (int i = 0; i < n; ++i) {
        y[(size_t) i] = (x[(size_t) i] - mean) * inv * (double) g[(size_t) i] + (double) b[(size_t) i];
    }
    return y;
}

double score_one(const std::vector<double> & q, const std::vector<double> & w, const float * key) {
    double s = 0.0;
    for (int h = 0; h < QH; ++h) {
        double d = 0.0;
        for (int k = 0; k < KD; ++k) {
            d += q[(size_t) h * KD + k] * (double) key[k];
        }
        s += std::max(d, 0.0) * w[(size_t) h];
    }
    return s;
}

std::vector<double> scores_ref(const std::vector<float> & cache, int n, const ref_layer & r) {
    std::vector<double> s((size_t) n);
    for (int j = 0; j < n; ++j) {
        s[(size_t) j] = score_one(r.q, r.w, cache.data() + (size_t) j * KD);
    }
    return s;
}

float half_round(float v) {
    return __half2float(__float2half_rn(v));
}

host_set make_host(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    host_set hs;
    auto fill = [&](std::vector<float> & v, size_t n, float scale) {
        v.resize(n);
        for (auto & e : v) {
            e = scale * nd(rng);
        }
    };
    fill(hs.x, N, 1.0f);
    fill(hs.wk, (size_t) KD * N, 1.0f / std::sqrt((float) N));
    fill(hs.wqb, (size_t) QD * N, 1.0f / std::sqrt((float) N));
    fill(hs.wproj, (size_t) QH * N, 1.0f / std::sqrt((float) N));
    auto fill_affine = [&](std::vector<float> & g, std::vector<float> & b, size_t n) {
        g.resize(n);
        b.resize(n);
        for (size_t i = 0; i < n; ++i) {
            g[i] = 1.0f + 0.05f * nd(rng);
            b[i] = 0.05f * nd(rng);
        }
    };
    fill_affine(hs.gk, hs.bk, KD);
    fill_affine(hs.gq, hs.bq, N);
    return hs;
}

ref_layer make_ref(const host_set & hs) {
    ref_layer r;
    const std::vector<double> x = to_double(hs.x);
    r.k_idx = ln_ref(matvec_ref(hs.wk, x, KD), hs.gk, hs.bk);
    r.q = matvec_ref(hs.wqb, ln_ref(x, hs.gq, hs.bq), QD);
    r.w.resize(QH);
    for (int h = 0; h < QH; ++h) {
        std::vector<float> row(hs.wproj.begin() + (size_t) h * N, hs.wproj.begin() + (size_t) (h + 1) * N);
        r.w[(size_t) h] = matvec_ref(row, x, 1)[0] * (double) fnx::CHONK_DSA_SCALE;
    }
    return r;
}

// The f16 score kernel's decomposition (8 positions per warp, 4 lanes per position, 2-step
// reduction) on an f32 cache: the control that separates "rows are 2x narrower" from the change
// in work decomposition.
__global__ __launch_bounds__(256) void score_kernel_f32_same_shape(
        const float * __restrict__ q, const float * __restrict__ w, const float * __restrict__ kc,
        int n_pos, float * __restrict__ score) {
    __shared__ __align__(16) float sq[QD];
    __shared__ float sw[QH];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < QD; i += 256) {
        sq[i] = q[i];
    }
    if (tid < QH) {
        sw[tid] = w[tid];
    }
    __syncthreads();
    const int row = lane >> 2, sub = lane & 3;
    const int pos = blockIdx.x * 64 + warp * 8 + row;
    const bool active = pos < n_pos;
    const unsigned amask = __ballot_sync(0xffffffffu, active);
    if (!active) {
        return;
    }
    const float * krow = kc + (size_t) pos * KD;
    float dot[QH] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = sub * 8 + k * 32;
        const float4 ka = *reinterpret_cast<const float4 *>(krow + d);
        const float4 kb = *reinterpret_cast<const float4 *>(krow + d + 4);
#pragma unroll
        for (int h = 0; h < QH; ++h) {
            const float4 qa = *reinterpret_cast<const float4 *>(sq + h * KD + d);
            const float4 qb = *reinterpret_cast<const float4 *>(sq + h * KD + d + 4);
            float acc = fmaf(qa.x, ka.x, dot[h]);
            acc = fmaf(qa.y, ka.y, acc);
            acc = fmaf(qa.z, ka.z, acc);
            acc = fmaf(qa.w, ka.w, acc);
            acc = fmaf(qb.x, kb.x, acc);
            acc = fmaf(qb.y, kb.y, acc);
            acc = fmaf(qb.z, kb.z, acc);
            dot[h] = fmaf(qb.w, kb.w, acc);
        }
    }
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
#pragma unroll
        for (int h = 0; h < QH; ++h) {
            dot[h] += __shfl_down_sync(amask, dot[h], off);
        }
    }
    if (sub == 0) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < QH; ++h) {
            s = fmaf(fmaxf(dot[h], 0.0f), sw[h], s);
        }
        score[pos] = s;
    }
}

// Plain streaming read of the same bytes: the practical HBM ceiling this (shared) GPU gives the
// score kernel's working set.
__global__ __launch_bounds__(256) void stream_read_kernel(const uint4 * __restrict__ p, size_t n4,
                                                          unsigned * __restrict__ sink) {
    unsigned acc = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) {
        sink[0] = acc;
    }
}

template <typename F>
float time_ms(F && launch) {
    static cudaEvent_t a = nullptr, b = nullptr;
    if (!a) {
        check_cuda(cudaEventCreate(&a), "event a");
        check_cuda(cudaEventCreate(&b), "event b");
    }
    check_cuda(cudaEventRecord(a), "record a");
    launch();
    check_cuda(cudaEventRecord(b), "record b");
    check_cuda(cudaEventSynchronize(b), "event sync");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
    return ms;
}

struct weights_dev {
    device_buffer wk{(size_t) KD * N * sizeof(float)};
    device_buffer wqb{(size_t) QD * N * sizeof(float)};
    device_buffer wproj{(size_t) QH * N * sizeof(float)};
    device_buffer gk{KD * sizeof(float)}, bk{KD * sizeof(float)};
    device_buffer gq{N * sizeof(float)}, bq{N * sizeof(float)};
    device_buffer dx{N * sizeof(float)};
    fnx::chonk_dsa_weights wt;

    explicit weights_dev(const host_set & hs) {
        check_cuda(cudaMemcpy(wk.p, hs.wk.data(), (size_t) KD * N * sizeof(float), cudaMemcpyHostToDevice), "wk");
        check_cuda(cudaMemcpy(wqb.p, hs.wqb.data(), (size_t) QD * N * sizeof(float), cudaMemcpyHostToDevice), "wqb");
        check_cuda(cudaMemcpy(wproj.p, hs.wproj.data(), (size_t) QH * N * sizeof(float), cudaMemcpyHostToDevice),
                   "wproj");
        check_cuda(cudaMemcpy(gk.p, hs.gk.data(), KD * sizeof(float), cudaMemcpyHostToDevice), "gk");
        check_cuda(cudaMemcpy(bk.p, hs.bk.data(), KD * sizeof(float), cudaMemcpyHostToDevice), "bk");
        check_cuda(cudaMemcpy(gq.p, hs.gq.data(), N * sizeof(float), cudaMemcpyHostToDevice), "gq");
        check_cuda(cudaMemcpy(bq.p, hs.bq.data(), N * sizeof(float), cudaMemcpyHostToDevice), "bq");
        check_cuda(cudaMemcpy(dx.p, hs.x.data(), N * sizeof(float), cudaMemcpyHostToDevice), "x");
        wt.wk = (const float *) wk.p;
        wt.gk = (const float *) gk.p;
        wt.bk = (const float *) bk.p;
        wt.wq_b = (const float *) wqb.p;
        wt.gq = (const float *) gq.p;
        wt.bq = (const float *) bq.p;
        wt.wproj = (const float *) wproj.p;
    }
};

// n = 4097: 4096 cached keys + the appended one, over the f16 step API.
void run_correctness(const host_set & hs, const ref_layer & rl) {
    const int n = 4097;
    const int cached = n - 1;
    std::mt19937 rng(0xc0ffeeu);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cache((size_t) cached * KD);
    for (auto & e : cache) {
        e = nd(rng);
    }
    std::vector<float> rounded(cache.size());
    std::vector<__half> rounded_half(cache.size());
    for (size_t i = 0; i < cache.size(); ++i) {
        rounded_half[i] = __float2half_rn(cache[i]);
        rounded[i] = __half2float(rounded_half[i]);
    }
    std::vector<float> full(rounded);
    for (int d = 0; d < KD; ++d) {
        full.push_back(half_round((float) rl.k_idx[(size_t) d]));
    }
    const std::vector<double> ref_score = scores_ref(full, n, rl);

    std::vector<int> order((size_t) n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return ref_score[(size_t) a] > ref_score[(size_t) b]; });
    std::vector<int> want(order.begin(), order.begin() + TOPK);
    std::sort(want.begin(), want.end());

    const weights_dev wd(hs);
    device_buffer dkc_h((size_t) n * KD * sizeof(__half));
    device_buffer dwork(fnx::chonk_dsa_f16_workspace_floats(n) * sizeof(float));
    device_buffer dmask((size_t) n * sizeof(float));
    device_buffer dids((size_t) TOPK * sizeof(int));
    device_buffer dnkept(sizeof(int));
    device_buffer dscore((size_t) n * sizeof(float));
    device_buffer dqn(N * sizeof(float));
    device_buffer dq(QD * sizeof(float));
    device_buffer dw(QH * sizeof(float));

    check_cuda(cudaMemcpy(dkc_h.p, rounded_half.data(), rounded_half.size() * sizeof(__half),
                          cudaMemcpyHostToDevice), "H2D cache half");

    // Appended key: half row == the reference key rounded to half (one half ULP of |k|).
    fnx::chonk_dsa_f16_step((const float *) wd.dx.p, dkc_h.get<__half>(), n, n - 1, wd.wt,
                            dmask.get<float>(), dids.get<int>(), dnkept.get<int>(), dwork.get<float>());
    check_cuda(cudaGetLastError(), "f16 step launch");
    check_cuda(cudaDeviceSynchronize(), "f16 step sync");

    __half got_row[KD];
    check_cuda(cudaMemcpy(got_row, (const __half *) dkc_h.p + (size_t) (n - 1) * KD, KD * sizeof(__half),
                          cudaMemcpyDeviceToHost), "D2H key row");
    double kw = 0.0;
    for (int i = 0; i < KD; ++i) {
        kw = std::max(kw, std::fabs((double) __half2float(got_row[i]) - rl.k_idx[(size_t) i]));
    }
    if (kw > 1e-3) {
        fail("appended f16 key max abs err %.3e", kw);
    } else {
        std::printf("appended f16 key: max abs err vs f64 reference %.2e\n", kw);
    }

    int got_kept = -1;
    check_cuda(cudaMemcpy(&got_kept, dnkept.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n_kept");
    std::vector<int> got_ids((size_t) TOPK);
    check_cuda(cudaMemcpy(got_ids.data(), dids.p, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost),
               "D2H ids");
    std::vector<float> got_mask((size_t) n);
    check_cuda(cudaMemcpy(got_mask.data(), dmask.p, got_mask.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H mask");
    std::sort(got_ids.begin(), got_ids.end());

    if (got_kept != TOPK) {
        fail("n_kept %d, want %d", got_kept, TOPK);
    }
    if (got_ids != want) {
        int miss = 0;
        for (int i = 0; i < TOPK; ++i) {
            miss += got_ids[(size_t) i] != want[(size_t) i] ? 1 : 0;
        }
        fail("top-%d ids differ from the f64 reference at %d slots", TOPK, miss);
    }
    std::vector<char> kept((size_t) n, 0);
    for (int id : want) {
        kept[(size_t) id] = 1;
    }
    int mask_bad = 0;
    for (int j = 0; j < n; ++j) {
        const float want_mask = kept[(size_t) j] ? 0.0f : -__builtin_huge_valf();
        if (std::memcmp(&got_mask[(size_t) j], &want_mask, sizeof(float)) != 0) {
            ++mask_bad;
        }
    }
    if (mask_bad) {
        fail("%d mask entries differ", mask_bad);
    }

    // Scores over the whole cache, including the appended row.
    fnx::chonk_dsa_query((const float *) wd.dx.p, wd.wt, dq.get<float>(), dw.get<float>(), dqn.get<float>());
    fnx::chonk_dsa_f16_scores(dq.get<float>(), dw.get<float>(), dkc_h.get<const __half>(), n,
                              dscore.get<float>());
    check_cuda(cudaGetLastError(), "f16 scores launch");
    check_cuda(cudaDeviceSynchronize(), "f16 scores sync");
    std::vector<float> got_s((size_t) n);
    check_cuda(cudaMemcpy(got_s.data(), dscore.p, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "D2H score");
    double err = 0.0, rel = 0.0;
    for (int j = 0; j < n; ++j) {
        const double d = std::fabs((double) got_s[(size_t) j] - ref_score[(size_t) j]);
        err = std::max(err, d);
        rel = std::max(rel, d / (1.0 + std::fabs(ref_score[(size_t) j])));
    }
    if (err > 1e-3) {
        fail("f16 score max abs err %.3e", err);
    } else {
        std::printf("f16 scores, n=%d: max abs err vs f64 %.2e, max scaled %.2e\n", n, err, rel);
    }
}

void bench_size(const host_set & hs, const std::vector<float> & cache_f32, int n, int reps) {
    const int k = std::min(n, TOPK);
    const weights_dev wd(hs);

    std::vector<__half> cache_h((size_t) n * KD);
    for (size_t i = 0; i < cache_h.size(); ++i) {
        cache_h[i] = __float2half_rn(cache_f32[i]);
    }
    device_buffer dkf((size_t) n * KD * sizeof(float));
    device_buffer dkh((size_t) n * KD * sizeof(__half));
    check_cuda(cudaMemcpy(dkf.p, cache_f32.data(), (size_t) n * KD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D cache f32");
    check_cuda(cudaMemcpy(dkh.p, cache_h.data(), cache_h.size() * sizeof(__half), cudaMemcpyHostToDevice),
               "H2D cache half");

    device_buffer dqn(N * sizeof(float));
    device_buffer dq(QD * sizeof(float));
    device_buffer dw(QH * sizeof(float));
    fnx::chonk_dsa_query((const float *) wd.dx.p, wd.wt, dq.get<float>(), dw.get<float>(), dqn.get<float>());
    check_cuda(cudaDeviceSynchronize(), "query sync");

    device_buffer ds32((size_t) n * sizeof(float));
    device_buffer ds16((size_t) n * sizeof(float));
    device_buffer ds32v((size_t) n * sizeof(float));
    device_buffer dmask32((size_t) n * sizeof(float));
    device_buffer dmask16((size_t) n * sizeof(float));
    device_buffer dids32((size_t) k * sizeof(int));
    device_buffer dids16((size_t) k * sizeof(int));
    device_buffer dn32(sizeof(int)), dn16(sizeof(int));

    const float * q = dq.get<float>();
    const float * w = dw.get<float>();
    const int blocks = (n + 63) / 64;

    fnx::chonk_dsa_scores(q, w, dkf.get<float>(), n, ds32.get<float>());
    fnx::chonk_dsa_f16_scores(q, w, dkh.get<const __half>(), n, ds16.get<float>());
    score_kernel_f32_same_shape<<<blocks, 256>>>(q, w, dkf.get<float>(), n, ds32v.get<float>());
    check_cuda(cudaGetLastError(), "score launches");
    check_cuda(cudaDeviceSynchronize(), "score sync");

    std::vector<float> s32((size_t) n), s16((size_t) n), s32v((size_t) n);
    check_cuda(cudaMemcpy(s32.data(), ds32.p, s32.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f32");
    check_cuda(cudaMemcpy(s16.data(), ds16.p, s16.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f16");
    check_cuda(cudaMemcpy(s32v.data(), ds32v.p, s32v.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f32v");

    double sq16 = 0.0, mx16 = 0.0, sqv = 0.0;
    for (int j = 0; j < n; ++j) {
        const double d16 = (double) s16[(size_t) j] - (double) s32[(size_t) j];
        sq16 += d16 * d16;
        mx16 = std::max(mx16, std::fabs(d16));
        const double dv = (double) s32v[(size_t) j] - (double) s32[(size_t) j];
        sqv += dv * dv;
    }
    const double rms16 = std::sqrt(sq16 / n), rmsv = std::sqrt(sqv / n);

    fnx::chonk_dsa_topk(ds32.get<float>(), n, k, dmask32.get<float>(), dids32.get<int>(), dn32.get<int>());
    fnx::chonk_dsa_topk(ds16.get<float>(), n, k, dmask16.get<float>(), dids16.get<int>(), dn16.get<int>());
    check_cuda(cudaGetLastError(), "topk launches");
    check_cuda(cudaDeviceSynchronize(), "topk sync");
    int n32 = 0, n16 = 0;
    check_cuda(cudaMemcpy(&n32, dn32.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n32");
    check_cuda(cudaMemcpy(&n16, dn16.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n16");
    std::vector<int> i32((size_t) k), i16((size_t) k);
    check_cuda(cudaMemcpy(i32.data(), dids32.p, i32.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H ids32");
    check_cuda(cudaMemcpy(i16.data(), dids16.p, i16.size() * sizeof(int), cudaMemcpyDeviceToHost), "D2H ids16");
    std::sort(i32.begin(), i32.end());
    std::sort(i16.begin(), i16.end());
    std::vector<int> inter;
    std::set_intersection(i32.begin(), i32.end(), i16.begin(), i16.end(), std::back_inserter(inter));
    const int overlap = (int) inter.size();

    // How close the selection boundary sits relative to the f16 rounding: min kept vs max dropped
    // score, and how many positions lie within one score error of that band.
    double thr_kept = 0.0, thr_drop = 0.0;
    int at_risk = 0;
    if (k < n) {
        std::vector<char> kept((size_t) n, 0);
        for (int id : i32) {
            kept[(size_t) id] = 1;
        }
        thr_kept = 1e30;
        thr_drop = -1e30;
        for (int j = 0; j < n; ++j) {
            if (kept[(size_t) j]) {
                thr_kept = std::min(thr_kept, (double) s32[(size_t) j]);
            } else {
                thr_drop = std::max(thr_drop, (double) s32[(size_t) j]);
            }
        }
        for (int j = 0; j < n; ++j) {
            const double v = (double) s32[(size_t) j];
            at_risk += v >= thr_drop - mx16 && v <= thr_kept + mx16 ? 1 : 0;
        }
    }

    // Independent check of the overlap: a host stable sort of the same two score arrays must give
    // the same sets as the GPU top-k (ties by smaller index, as on the device).
    auto topk_host = [&](const std::vector<float> & v) {
        std::vector<int> idx((size_t) n);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(),
                         [&](int a, int b) { return v[(size_t) a] > v[(size_t) b]; });
        idx.resize((size_t) k);
        std::sort(idx.begin(), idx.end());
        return idx;
    };
    const std::vector<int> h32 = topk_host(s32);
    const std::vector<int> h16 = topk_host(s16);
    std::vector<int> hinter;
    std::set_intersection(h32.begin(), h32.end(), h16.begin(), h16.end(), std::back_inserter(hinter));
    if (h32 != i32 || h16 != i16) {
        fail("n=%d: GPU top-k disagrees with the host sort of the same scores", n);
    }
    if ((int) hinter.size() != overlap) {
        fail("n=%d: host overlap %d != GPU overlap %d", n, (int) hinter.size(), overlap);
    }

    // Interleaved min-of-N: every repeat times all four kernels back to back, so a clock change
    // or another tenant on this GPU (GPU0 is shared) hits them equally.
    device_buffer dsink(sizeof(unsigned));
    const size_t h4 = (size_t) n * KD * sizeof(__half) / sizeof(uint4);
    float best_stream = 1e30f;
    float best32 = 1e30f, best16 = 1e30f, best32v = 1e30f;
    for (int r = 0; r < reps; ++r) {
        best_stream = std::min(best_stream, time_ms([&] {
                                   stream_read_kernel<<<1024, 256>>>((const uint4 *) dkh.p, h4,
                                                                     dsink.get<unsigned>());
                               }));
        best32 = std::min(best32,
                          time_ms([&] { fnx::chonk_dsa_scores(q, w, dkf.get<float>(), n, ds32.get<float>()); }));
        best16 = std::min(best16, time_ms([&] {
                              fnx::chonk_dsa_f16_scores(q, w, dkh.get<const __half>(), n, ds16.get<float>());
                          }));
        best32v = std::min(best32v, time_ms([&] {
                               score_kernel_f32_same_shape<<<blocks, 256>>>(q, w, dkf.get<float>(), n,
                                                                            ds32v.get<float>());
                           }));
    }
    check_cuda(cudaGetLastError(), "bench launches");

    const double mb32 = (double) n * KD * sizeof(float) / (1u << 20);
    const double mb16 = (double) n * KD * sizeof(__half) / (1u << 20);
    auto gbs = [](double mb, float ms) { return mb / 1024.0 / (ms * 1e-3); };
    std::printf("n=%d cached positions (f32 cache %.1f MB, f16 cache %.1f MB), top-%d, reps %d\n", n, mb32,
                mb16, k, reps);
    std::printf("  scores f16 vs f32:   RMS %.2e  max %.2e\n", rms16, mx16);
    std::printf("  scores f32 same-shape vs f32: RMS %.2e (control)\n", rmsv);
    std::printf("  n_kept f32 %d / f16 %d; top-%d id overlap %d/%d (%d ids differ)\n", n32, n16, k, overlap,
                k, k - overlap);
    if (k < n) {
        std::printf("  boundary: min kept %.6f, max dropped %.6f, gap %.2e, f16 max score err %.2e, "
                    "%d positions within one error of the band\n", thr_kept, thr_drop, thr_kept - thr_drop,
                    mx16, at_risk);
        double max_shift = 0.0;
        for (int j = 0; j < n; ++j) {
            const double v = (double) s32[(size_t) j];
            if (v >= thr_drop - mx16 && v <= thr_kept + mx16) {
                max_shift = std::max(max_shift, std::fabs((double) s16[(size_t) j] - v));
            }
        }
        std::printf("  largest f16 shift inside that band %.2e; host-sort overlap %d/%d\n", max_shift,
                    (int) hinter.size(), k);
    }
    std::printf("  f32 scalar kernel  %8.2f us  %6.1f GB/s\n", best32 * 1e3, gbs(mb32, best32));
    std::printf("  f32 same shape     %8.2f us  %6.1f GB/s\n", best32v * 1e3, gbs(mb32, best32v));
    std::printf("  f16 kernel         %8.2f us  %6.1f GB/s\n", best16 * 1e3, gbs(mb16, best16));
    std::printf("  f16 vs f32 scalar: %+.1f%% ; f16 vs f32 same shape: %+.1f%%\n",
                100.0 * (best16 / best32 - 1.0), 100.0 * (best16 / best32v - 1.0));
    std::printf("  stream read of the same %.1f MB: %6.2f us  %6.1f GB/s\n", mb16, best_stream * 1e3,
                gbs(mb16, best_stream));

    if (k >= n && overlap != k) {
        fail("n=%d: every position is kept, overlap must be %d", n, k);
    }
    if (overlap < k * 9 / 10) {
        fail("n=%d: top-%d overlap %d is below 90%%", n, k, overlap);
    }
    if (rmsv > 1e-3) {
        fail("n=%d: f32 same-shape control kernel RMS %.2e vs the scalar kernel", n, rmsv);
    }
}

// top-(min(n, 2048)) overlap of the f16 and f32 paths over independent key draws: the boundary
// spacing at these context lengths is far below the f16 score error, so the count is the answer to
// "does the rounding move the kept set", not a tolerance question.
void overlap_sweep(const host_set & hs, int n, int draws) {
    const int k = std::min(n, TOPK);
    const weights_dev wd(hs);
    device_buffer dqn(N * sizeof(float)), dq(QD * sizeof(float)), dw(QH * sizeof(float));
    fnx::chonk_dsa_query((const float *) wd.dx.p, wd.wt, dq.get<float>(), dw.get<float>(), dqn.get<float>());
    device_buffer dkf((size_t) n * KD * sizeof(float));
    device_buffer dkh((size_t) n * KD * sizeof(__half));
    device_buffer ds32((size_t) n * sizeof(float)), ds16((size_t) n * sizeof(float));
    device_buffer dm32((size_t) n * sizeof(float)), dm16((size_t) n * sizeof(float));
    device_buffer di32((size_t) k * sizeof(int)), di16((size_t) k * sizeof(int));
    device_buffer dn32(sizeof(int)), dn16(sizeof(int));

    std::mt19937 rng(0xa5a5c0deu);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cache((size_t) n * KD);
    std::vector<__half> halfc(cache.size());
    std::printf("top-%d id overlap, %d independent key draws, n=%d:\n", k, draws, n);
    int total_differ = 0;
    for (int d = 0; d < draws; ++d) {
        for (auto & e : cache) {
            e = nd(rng);
        }
        for (size_t i = 0; i < cache.size(); ++i) {
            halfc[i] = __float2half_rn(cache[i]);
        }
        check_cuda(cudaMemcpy(dkf.p, cache.data(), cache.size() * sizeof(float), cudaMemcpyHostToDevice),
                   "H2D sweep f32");
        check_cuda(cudaMemcpy(dkh.p, halfc.data(), halfc.size() * sizeof(__half), cudaMemcpyHostToDevice),
                   "H2D sweep half");
        fnx::chonk_dsa_scores(dq.get<float>(), dw.get<float>(), dkf.get<float>(), n, ds32.get<float>());
        fnx::chonk_dsa_f16_scores(dq.get<float>(), dw.get<float>(), dkh.get<const __half>(), n,
                                  ds16.get<float>());
        fnx::chonk_dsa_topk(ds32.get<float>(), n, k, dm32.get<float>(), di32.get<int>(), dn32.get<int>());
        fnx::chonk_dsa_topk(ds16.get<float>(), n, k, dm16.get<float>(), di16.get<int>(), dn16.get<int>());
        check_cuda(cudaGetLastError(), "sweep launches");
        check_cuda(cudaDeviceSynchronize(), "sweep sync");
        int n32 = 0, n16 = 0;
        check_cuda(cudaMemcpy(&n32, dn32.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n32");
        check_cuda(cudaMemcpy(&n16, dn16.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n16");
        std::vector<int> i32((size_t) k), i16((size_t) k);
        check_cuda(cudaMemcpy(i32.data(), di32.p, i32.size() * sizeof(int), cudaMemcpyDeviceToHost), "ids32");
        check_cuda(cudaMemcpy(i16.data(), di16.p, i16.size() * sizeof(int), cudaMemcpyDeviceToHost), "ids16");
        std::sort(i32.begin(), i32.end());
        std::sort(i16.begin(), i16.end());
        std::vector<int> inter;
        std::set_intersection(i32.begin(), i32.end(), i16.begin(), i16.end(), std::back_inserter(inter));
        const int differ = k - (int) inter.size();
        total_differ += differ;
        std::printf("  draw %d: overlap %d/%d (%d ids differ), n_kept %d/%d\n", d, (int) inter.size(), k, differ,
                    n32, n16);
    }
    std::printf("  mean %.2f ids differ per draw\n", (double) total_differ / draws);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("device %d: %s, %.1f GB/s HBM, L2 %.1f MB\n", 0, prop.name,
                2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8) / 1e9,
                prop.l2CacheSize / (1024.0 * 1024.0));

    const host_set hs = make_host(0x5eed1234u);
    const ref_layer rl = make_ref(hs);

    run_correctness(hs, rl);

    const int big = 262144;
    std::mt19937 rng(0x1234abcdu);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cache((size_t) big * KD);
    for (auto & e : cache) {
        e = nd(rng);
    }
    overlap_sweep(hs, 32768, 6);
    overlap_sweep(hs, big, 4);
    bench_size(hs, cache, 32768, 64);
    bench_size(hs, cache, big, 24);

    if (g_fail) {
        std::printf("%d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("all f16 key-cache checks pass\n");
    return 0;
}
