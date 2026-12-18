// chonk_elem_fused_test: elem_hc_read_norm and qkv_matvec against the launches they replace, bit for bit.
//
//   elem_hc_read_norm  vs  elem_hc_read + elem_rms_norm          (bitwise; several n, weight and input ranges)
//   qkv_matvec         vs  q8_0_matvec_dp4a on q, k, v           (bitwise; the dense-attention rows 2048/256/256)
//   elem_hc_read_f4 / elem_hc_write_f4 / elem_hc_read_norm_f4 vs the scalar kernels above, in place too
//
// then the same pair interleaved on GPU0 for launch+work time, 3072-wide.
//
//   $(CUDA)/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -o /tmp/chonk_elem_fused_test \
//       tools/chonk_elem_fused_test.cu
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_elem_fused_test            (GPU0: micro-bench, interleaved min-of-rounds)
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_elem_fused.cuh"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "chonk_elem_fused_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int g_fail = 0;

// ---- CPU references (the ones in chonk_elem_test) -------------------------------------------------

void rms_norm_ref(const float * x, const float * w, float * y, int n, float eps = ELEM_EPS) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double) x[i] * (double) x[i];
    const float mean  = (float) (s / (double) n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] * scale) * w[i];
}

void hc_read_ref(const float * x, const float * r, float * m, int n) {
    for (int i = 0; i < n; ++i) {
        const double acc = (double) r[0] * x[i] + (double) r[1] * x[n + i] + (double) r[2] * x[2 * (size_t) n + i];
        m[i] = (float) acc;
    }
}

// Exact dot of one Q8_0 row against the dequantized Q8_1 activation, in double.
double dot_ref(const q8_0_block * w, const q8_1_block * xq, int row, int n_in) {
    const int nb = n_in / Q8_0_QK;
    const uint8_t * row_w = (const uint8_t *) w + (size_t) row * nb * sizeof(q8_0_block);
    double acc = 0.0;
    for (int kb = 0; kb < nb; ++kb) {
        q8_0_block b;
        memcpy(&b, row_w + (size_t) kb * sizeof(q8_0_block), sizeof b);
        const double d = (double) q8_0_scale(b) * (double) xq[kb].d;
        int64_t isum = 0;
        for (int j = 0; j < Q8_0_QK; ++j) isum += (int) b.qs[j] * (int) xq[kb].qs[j];
        acc += (double) isum * d;
    }
    return acc;
}

double max_abs_err(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > e) e = d;
    }
    return e;
}

size_t count_bits_differ(const std::vector<float> & a, const std::vector<float> & b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) ++n;
    }
    return n;
}

void report_bits(const char * name, size_t ndiff, size_t n, double maxerr) {
    const bool ok = ndiff == 0;
    std::printf("%-56s bit-exact %-4s  diff %zu/%zu  max|d| %.3e\n", name, ok ? "ok" : "FAIL", ndiff, n,
                maxerr);
    if (!ok) ++g_fail;
}

// ---- host-side Q8_0 random tensor -----------------------------------------------------------------

std::vector<float> make_random(size_t n, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto & e : v) e = nd(rng);
    return v;
}

// Blocks with a plausible f16 scale and random int8 payloads: the row dot only needs the byte layout.
std::vector<q8_0_block> make_q8_0(int n_out, int n_in, std::mt19937 & rng) {
    const int nb = n_in / Q8_0_QK;
    std::vector<q8_0_block> w((size_t) n_out * nb);
    std::uniform_int_distribution<int> ib(-127, 127);
    std::uniform_real_distribution<float> db(0.002f, 0.02f);
    for (auto & b : w) {
        const __half h = __float2half_rn(db(rng));
        memcpy(&b.d, &h, 2);
        for (int j = 0; j < Q8_0_QK; ++j) b.qs[j] = (int8_t) ib(rng);
    }
    return w;
}

// ---- bitwise tests --------------------------------------------------------------------------------

void test_read_norm(const char * name, const std::vector<float> & x, const float r[3],
                    const std::vector<float> & w, int n) {
    std::vector<float> m((size_t) n), y_pair((size_t) n), y_fused((size_t) n);
    float *dx, *dr, *dw, *dm, *dy1, *dy2;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc");
    ck(cudaMalloc(&dr, 3 * 4), "malloc");
    ck(cudaMalloc(&dw, w.size() * 4), "malloc");
    ck(cudaMalloc(&dm, (size_t) n * 4), "malloc");
    ck(cudaMalloc(&dy1, (size_t) n * 4), "malloc");
    ck(cudaMalloc(&dy2, (size_t) n * 4), "malloc");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dr, r, 3 * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "copy");

    elem_hc_read(dx, dr, dm, n);
    elem_rms_norm(dm, dw, dy1, 1, n);
    elem_hc_read_norm(dx, dr, dw, dy2, n);
    float * dy4 = nullptr;
    ck(cudaMalloc(&dy4, (size_t) n * 4), "malloc");
    elem_hc_read_norm_f4(dx, dr, dw, dy4, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(y_pair.data(), dy1, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(y_fused.data(), dy2, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    std::vector<float> ref((size_t) n);
    hc_read_ref(x.data(), r, m.data(), n);
    rms_norm_ref(m.data(), w.data(), ref.data(), n);
    report_bits(name, count_bits_differ(y_pair, y_fused), (size_t) n, max_abs_err(y_fused, ref));
    std::vector<float> y_f4((size_t) n);
    ck(cudaMemcpy(y_f4.data(), dy4, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    char fname[128];
    std::snprintf(fname, sizeof fname, "%s, float4 read", name);
    report_bits(fname, count_bits_differ(y_pair, y_f4), (size_t) n, max_abs_err(y_f4, ref));
    if (max_abs_err(y_fused, ref) > 1e-6) {
        std::printf("  (vs double reference: %.3e)\n", max_abs_err(y_fused, ref));
        ++g_fail;
    }

    // y == x: m never leaves the kernel (it lives in shared memory), so the read can overwrite the stream it read
    float * dy3 = nullptr;
    ck(cudaMalloc(&dy3, x.size() * 4), "malloc");
    ck(cudaMemcpy(dy3, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    elem_hc_read_norm(dy3, dr, dw, dy3, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> y_ip((size_t) n);
    ck(cudaMemcpy(y_ip.data(), dy3, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    char iname[128];
    std::snprintf(iname, sizeof iname, "%s, in place (y == x)", name);
    report_bits(iname, count_bits_differ(y_ip, y_fused), (size_t) n, max_abs_err(y_ip, ref));

    float * dy5 = nullptr;
    ck(cudaMalloc(&dy5, x.size() * 4), "malloc");
    ck(cudaMemcpy(dy5, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    elem_hc_read_norm_f4(dy5, dr, dw, dy5, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> y_ip4((size_t) n);
    ck(cudaMemcpy(y_ip4.data(), dy5, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    std::snprintf(iname, sizeof iname, "%s, float4, in place (y == x)", name);
    report_bits(iname, count_bits_differ(y_ip4, y_fused), (size_t) n, max_abs_err(y_ip4, ref));

    cudaFree(dx);
    cudaFree(dr);
    cudaFree(dw);
    cudaFree(dm);
    cudaFree(dy1);
    cudaFree(dy2);
    cudaFree(dy3);
    cudaFree(dy4);
    cudaFree(dy5);
}

template <int T>
void test_qkv(const char * name, const int (&rows)[T], int n_in, const std::vector<float> & x,
              std::mt19937 & rng) {
    std::vector<std::vector<q8_0_block>> w((size_t) T);
    std::vector<std::vector<float>> y_pair((size_t) T), y_fused((size_t) T);
    std::vector<q8_0_block *> dw((size_t) T);
    std::vector<float *> dy((size_t) T), dy2((size_t) T);
    for (int i = 0; i < T; ++i) {
        if (rows[i] > 0) {
            w[(size_t) i] = make_q8_0(rows[i], n_in, rng);
            y_pair[(size_t) i].assign((size_t) rows[i], 0.0f);
            y_fused[(size_t) i].assign((size_t) rows[i], 0.0f);
        }
        ck(rows[i] > 0 ? cudaMalloc(&dw[(size_t) i], w[(size_t) i].size() * sizeof(q8_0_block)) : cudaSuccess,
           "malloc");
        ck(rows[i] > 0 ? cudaMalloc(&dy[(size_t) i], (size_t) rows[i] * 4) : cudaSuccess, "malloc");
        ck(rows[i] > 0 ? cudaMalloc(&dy2[(size_t) i], (size_t) rows[i] * 4) : cudaSuccess, "malloc");
    }
    float *dx = nullptr;
    q8_1_block *dxq = nullptr;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc");
    ck(cudaMalloc(&dxq, (size_t) (n_in / Q8_0_QK) * sizeof(q8_1_block)), "malloc");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    qkv_desc d[T];
    for (int i = 0; i < T; ++i) {
        if (rows[i] > 0) {
            ck(cudaMemcpy(dw[(size_t) i], w[(size_t) i].data(), w[(size_t) i].size() * sizeof(q8_0_block),
                          cudaMemcpyHostToDevice), "copy");
        }
        d[i].w = dw[(size_t) i];
        d[i].y = dy[(size_t) i];
        d[i].n_out = rows[i];
    }
    q8_1_quantize(dx, dxq, n_in);

    for (int i = 0; i < T; ++i) {
        if (rows[i] > 0) {
            q8_0_matvec_dp4a(dw[(size_t) i], dxq, dy[(size_t) i], rows[i], n_in);
        }
    }
    // the fused kernel writes through fresh buffers so the pair's outputs stay for comparison
    qkv_desc d2[T];
    for (int i = 0; i < T; ++i) {
        d2[i] = d[i];
        d2[i].y = dy2[(size_t) i];
    }
    qkv_matvec(dxq, d2, n_in);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<q8_1_block> hxq((size_t) (n_in / Q8_0_QK));
    ck(cudaMemcpy(hxq.data(), dxq, hxq.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost), "copy");
    size_t ndiff = 0, total = 0;
    double maxerr = 0.0;
    for (int i = 0; i < T; ++i) {
        if (rows[i] <= 0) continue;
        ck(cudaMemcpy(y_pair[(size_t) i].data(), dy[(size_t) i], (size_t) rows[i] * 4,
                      cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(y_fused[(size_t) i].data(), dy2[(size_t) i], (size_t) rows[i] * 4,
                      cudaMemcpyDeviceToHost), "copy");
        ndiff += count_bits_differ(y_pair[(size_t) i], y_fused[(size_t) i]);
        total += (size_t) rows[i];
        std::vector<float> ref((size_t) rows[i]);
        for (int r = 0; r < rows[i]; ++r) ref[(size_t) r] = (float) dot_ref(w[(size_t) i].data(), hxq.data(), r, n_in);
        maxerr = std::max(maxerr, max_abs_err(y_fused[(size_t) i], ref));
    }
    report_bits(name, ndiff, total, maxerr);
    if (maxerr > 1e-3 * std::sqrt((double) n_in)) {
        ++g_fail;
    }
    cudaFree(dx);
    cudaFree(dxq);
    for (int i = 0; i < T; ++i) {
        if (rows[i] > 0) {
            cudaFree(dw[(size_t) i]);
            cudaFree(dy[(size_t) i]);
            cudaFree(dy2[(size_t) i]);
        }
    }
}

// ---- bench ----------------------------------------------------------------------------------------

struct gpu_alloc {
    void * p = nullptr;
    explicit gpu_alloc(size_t bytes) { ck(cudaMalloc(&p, bytes), "malloc"); }
    ~gpu_alloc() { cudaFree(p); }
};

// min over `rounds` of `iters` back-to-back calls, interleaved outside by the caller.
template <typename F>
double time_us(F && f, int iters, int rounds) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        ck(cudaEventRecord(a), "record");
        for (int i = 0; i < iters; ++i) f();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms * 1000.0 / iters);
    }
    ck(cudaEventDestroy(a), "destroy");
    ck(cudaEventDestroy(b), "destroy");
    return best;
}

// ---- the float4 read/write variants against the scalar kernels, bit for bit -----------------------

void test_hc_f4(int n, std::mt19937 & rng) {
    const float r[3] = {0.4f, -0.7f, 1.1f};
    std::vector<float> hx = make_random((size_t) 3 * n, rng, 1.0f);
    std::vector<float> hu = make_random((size_t) n, rng, 1.0f);
    std::vector<float> hmix = make_random(9, rng, 0.5f);
    std::vector<float> hwr = make_random(3, rng, 0.5f);

    gpu_alloc dx((size_t) 3 * n * 4), du((size_t) n * 4), dmix(9 * 4), dwr(3 * 4), dr(3 * 4);
    gpu_alloc dm((size_t) n * 4), dm2((size_t) n * 4), dy((size_t) 3 * n * 4), dy2((size_t) 3 * n * 4);
    gpu_alloc dxs((size_t) 3 * n * 4), dxf((size_t) 3 * n * 4);
    ck(cudaMemcpy(dx.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(du.p, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dmix.p, hmix.data(), hmix.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dwr.p, hwr.data(), hwr.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dr.p, r, 3 * 4, cudaMemcpyHostToDevice), "copy");

    char name[96];
    std::vector<float> m1((size_t) n), m2((size_t) n);
    elem_hc_read((const float *) dx.p, (const float *) dr.p, (float *) dm.p, n);
    elem_hc_read_f4((const float *) dx.p, (const float *) dr.p, (float *) dm2.p, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(m1.data(), dm.p, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(m2.data(), dm2.p, (size_t) n * 4, cudaMemcpyDeviceToHost), "copy");
    std::snprintf(name, sizeof name, "hc_read n=%d", n);
    report_bits(name, count_bits_differ(m1, m2), (size_t) n, max_abs_err(m1, m2));

    std::vector<float> y1((size_t) 3 * n), y2((size_t) 3 * n);
    elem_hc_write((const float *) dx.p, (const float *) dmix.p, (const float *) dwr.p, (const float *) du.p,
                  (float *) dy.p, n);
    elem_hc_write_f4((const float *) dx.p, (const float *) dmix.p, (const float *) dwr.p,
                     (const float *) du.p, (float *) dy2.p, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(y1.data(), dy.p, (size_t) 3 * n * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(y2.data(), dy2.p, (size_t) 3 * n * 4, cudaMemcpyDeviceToHost), "copy");
    std::snprintf(name, sizeof name, "hc_write n=%d", n);
    report_bits(name, count_bits_differ(y1, y2), (size_t) 3 * n, max_abs_err(y1, y2));

    // the in-place form the call sites use: y == x, both kernels
    std::vector<float> ip1((size_t) 3 * n), ip2((size_t) 3 * n);
    ck(cudaMemcpy(dxs.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dxf.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    elem_hc_write((const float *) dxs.p, (const float *) dmix.p, (const float *) dwr.p, (const float *) du.p,
                  (float *) dxs.p, n);
    elem_hc_write_f4((const float *) dxf.p, (const float *) dmix.p, (const float *) dwr.p,
                     (const float *) du.p, (float *) dxf.p, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(ip1.data(), dxs.p, (size_t) 3 * n * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(ip2.data(), dxf.p, (size_t) 3 * n * 4, cudaMemcpyDeviceToHost), "copy");
    std::snprintf(name, sizeof name, "hc_write n=%d, in place (y == x)", n);
    report_bits(name, count_bits_differ(ip1, ip2), (size_t) 3 * n, max_abs_err(ip1, ip2));
    std::snprintf(name, sizeof name, "hc_write n=%d, float4 in place vs out of place", n);
    report_bits(name, count_bits_differ(ip2, y2), (size_t) 3 * n, max_abs_err(ip2, y2));
}

// ---- launch+work time of the two variants, interleaved ---------------------------------------------

void bench_hc(int n, std::mt19937 & rng) {
    const float r[3] = {0.4f, -0.7f, 1.1f};
    std::vector<float> hx = make_random((size_t) 3 * n, rng, 1.0f);
    std::vector<float> hu = make_random((size_t) n, rng, 1.0f);
    std::vector<float> hmix = make_random(9, rng, 0.5f), hwr = make_random(3, rng, 0.5f);
    std::vector<float> hw = make_random((size_t) n, rng, 0.5f);
    gpu_alloc dx((size_t) 3 * n * 4), du((size_t) n * 4), dmix(9 * 4), dwr(3 * 4), dr(3 * 4);
    gpu_alloc dw((size_t) n * 4), dm((size_t) n * 4), dy((size_t) n * 4);
    ck(cudaMemcpy(dx.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(du.p, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dmix.p, hmix.data(), hmix.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dwr.p, hwr.data(), hwr.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dr.p, r, 3 * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dw.p, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "copy");

    const float * X = (const float *) dx.p, *U = (const float *) du.p, *MIX = (const float *) dmix.p,
                *WR = (const float *) dwr.p, *R = (const float *) dr.p, *W = (const float *) dw.p;
    float * MM = (float *) dm.p, *Y = (float *) dy.p;
    const int iters = 300, rounds = 10, alts = 20;
    double tr = 1e30, tr4 = 1e30, tw = 1e30, tw4 = 1e30, tn = 1e30, tn4 = 1e30;
    for (int k = 0; k < alts; ++k) {
        tr = std::min(tr, time_us([&] { elem_hc_read(X, R, MM, n); }, iters, rounds));
        tr4 = std::min(tr4, time_us([&] { elem_hc_read_f4(X, R, MM, n); }, iters, rounds));
        tw = std::min(tw, time_us([&] { elem_hc_write(X, MIX, WR, U, Y, n); }, iters, rounds));
        tw4 = std::min(tw4, time_us([&] { elem_hc_write_f4(X, MIX, WR, U, Y, n); }, iters, rounds));
        tn = std::min(tn, time_us([&] { elem_hc_read_norm(X, R, W, Y, n); }, iters, rounds));
        tn4 = std::min(tn4, time_us([&] { elem_hc_read_norm_f4(X, R, W, Y, n); }, iters, rounds));
    }

    std::printf("\nhyper-connection kernels, %d-wide (GPU%d, min of %d interleaved rounds of %d iters x %d rounds)\n",
                n, 0, alts, iters, rounds);
    std::printf("  hc_read   1 block/256 thr %6.3f us  |  float4 %6.3f us   (%+.3f)\n", tr, tr4, tr4 - tr);
    std::printf("  hc_write  1 block/256 thr %6.3f us  |  float4 %6.3f us   (%+.3f)\n", tw, tw4, tw4 - tw);
    std::printf("  hc_read_norm (fused)      %6.3f us  |  float4 %6.3f us   (%+.3f)\n", tn, tn4, tn4 - tn);
    const double tok = 101.0 * tr + 100.0 * tw, tok4 = 101.0 * tr4 + 100.0 * tw4;
    std::printf("  a token a card, 101 reads + 100 writes: %.1f us -> %.1f us  (%.1f us)\n", tok, tok4, tok4 - tok);
}

void bench(int n, std::mt19937 & rng, const int rows[3]) {
    // preamble: one layer's two reads (attn, ffn) before and after the fusion
    const float r0[3] = {0.4f, -0.7f, 1.1f}, r1[3] = {-0.3f, 0.9f, 0.2f};
    std::vector<float> hx = make_random((size_t) 3 * n, rng, 1.0f);
    std::vector<float> hw = make_random((size_t) n, rng, 0.5f);
    gpu_alloc dx((size_t) 3 * n * 4), dr(3 * 4), dr2(3 * 4), dw((size_t) n * 4), dm((size_t) n * 4),
        dy((size_t) n * 4);
    ck(cudaMemcpy(dx.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dr.p, r0, sizeof r0, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dr2.p, r1, sizeof r1, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dw.p, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "copy");

    const int iters = 200, rounds = 8, alts = 12;
    const float * rp[2] = {(const float *) dr.p, (const float *) dr2.p};
    double t_pair = 1e30, t_fused = 1e30, t_launch = 1e30;
    for (int k = 0; k < alts; ++k) {  // interleaved: each side keeps its best round
        t_pair = std::min(t_pair, time_us([&] {
            for (int s = 0; s < 2; ++s) {
                elem_hc_read((const float *) dx.p, rp[s], (float *) dm.p, n);
                elem_rms_norm((const float *) dm.p, (const float *) dw.p, (float *) dy.p, 1, n);
            }
        }, iters, rounds));
        t_fused = std::min(t_fused, time_us([&] {
            for (int s = 0; s < 2; ++s) {
                elem_hc_read_norm((const float *) dx.p, rp[s], (const float *) dw.p, (float *) dy.p, n);
            }
        }, iters, rounds));
        // one launch of a kernel that does nothing worth timing: the dispatch cost both sides pay per launch
        t_launch = std::min(t_launch, time_us([&] { elem_sqrelu_clamp((const float *) dx.p, (float *) dy.p, 1); },
                                             iters, rounds));
    }

    // q/k/v: the dense-attention rows of a card, same quantized activation in both
    std::vector<std::vector<q8_0_block>> w(3);
    std::vector<float> hxq = make_random((size_t) n, rng, 1.0f);
    std::vector<gpu_alloc *> dwv(3), dyv(3);
    for (int i = 0; i < 3; ++i) {
        w[(size_t) i] = make_q8_0(rows[i], n, rng);
        dwv[(size_t) i] = new gpu_alloc(w[(size_t) i].size() * sizeof(q8_0_block));
        dyv[(size_t) i] = new gpu_alloc((size_t) rows[i] * 4);
        ck(cudaMemcpy(dwv[(size_t) i]->p, w[(size_t) i].data(), w[(size_t) i].size() * sizeof(q8_0_block),
                      cudaMemcpyHostToDevice), "copy");
    }
    gpu_alloc dxq((size_t) (n / Q8_0_QK) * sizeof(q8_1_block));
    {
        gpu_alloc dxf((size_t) n * 4);
        ck(cudaMemcpy(dxf.p, hxq.data(), hxq.size() * 4, cudaMemcpyHostToDevice), "copy");
        q8_1_quantize((const float *) dxf.p, (q8_1_block *) dxq.p, n);
        ck(cudaDeviceSynchronize(), "sync");
    }
    qkv_desc d[3];
    for (int i = 0; i < 3; ++i) {
        d[i].w = (const q8_0_block *) dwv[(size_t) i]->p;
        d[i].y = (float *) dyv[(size_t) i]->p;
        d[i].n_out = rows[i];
    }
    // Three baselines, so the report separates the fusion from the load narrowing inside it: the shipping
    // q8_0_matvec_dp4a (byte loads), the same kernel with the fused one's 2-byte loads, then the fused launch.
    double t_three = 1e30, t_wide = 1e30, t_one = 1e30;
    for (int k = 0; k < alts; ++k) {
        t_three = std::min(t_three, time_us([&] {
            for (int i = 0; i < 3; ++i) {
                q8_0_matvec_dp4a(d[i].w, (q8_1_block *) dxq.p, d[i].y, d[i].n_out, n);
            }
        }, iters, rounds));
        t_wide = std::min(t_wide, time_us([&] {
            for (int i = 0; i < 3; ++i) {
                q8_0_matvec_dp4a_wide(d[i].w, (q8_1_block *) dxq.p, d[i].y, d[i].n_out, n);
            }
        }, iters, rounds));
        t_one = std::min(t_one, time_us([&] {
            qkv_matvec((const q8_1_block *) dxq.p, d, n);
        }, iters, rounds));
    }

    std::printf("\n3072-wide bench (GPU0, min of %d interleaved rounds of %d iters x %d rounds)\n", alts, iters,
                rounds);
    std::printf("  one trivial launch: %.2f us\n", t_launch);
    std::printf("  preamble, 2 streams read+norm: 2 launches %.2f us  |  fused %.2f us  (%.2f us saved)\n",
                t_pair, t_fused, t_pair - t_fused);
    std::printf("  qkv matvec rows %d/%d/%d: 3 dp4a %.2f us | 3 wide %.2f us | fused %.2f us "
                "(%.2f vs dp4a, %.2f vs wide)\n",
                rows[0], rows[1], rows[2], t_three, t_wide, t_one, t_three - t_one, t_wide - t_one);
    std::printf("  per layer: 4 launches saved -- 2 preamble pairs -> 2 launches, 3 qkv matvecs -> 1\n");
    for (int i = 0; i < 3; ++i) {
        delete dwv[(size_t) i];
        delete dyv[(size_t) i];
    }
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    const int N = ELEM_N;

    // ---- read+norm: bit-exact against the pair, and against a double reference -------------------
    {
        std::vector<float> w_rand(N), w_ones(N, 1.0f), w_mixed(N);
        std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
        for (auto & e : w_rand) e = ud(rng);
        for (int i = 0; i < N; ++i) w_mixed[i] = (i % 7 == 0) ? 4.0f : 0.5f;

        std::vector<float> x = make_random((size_t) 3 * N, rng, 1.0f);
        const float r[3] = {0.4f, -0.7f, 1.1f};
        test_read_norm("read+norm gaussian x, unit weight", x, r, w_ones, N);
        test_read_norm("read+norm gaussian x, random weight", x, r, w_rand, N);
        test_read_norm("read+norm gaussian x, mixed weight", x, r, w_mixed, N);

        const float r_big[3] = {3.5f, -2.25f, 1e3f};
        test_read_norm("read+norm wide r (1e3), random weight", x, r_big, w_rand, N);

        std::uniform_real_distribution<float> big(-1e4f, 1e4f);
        std::vector<float> xw((size_t) 3 * N);
        for (auto & e : xw) e = big(rng);
        test_read_norm("read+norm wide x (1e4), random weight", xw, r, w_rand, N);

        std::uniform_real_distribution<float> tiny(-1e-20f, 1e-20f);
        std::vector<float> xt((size_t) 3 * N);
        for (auto & e : xt) e = tiny(rng);
        test_read_norm("read+norm tiny x (1e-20), random weight", xt, r, w_rand, N);

        std::vector<float> xa((size_t) 3 * N);
        for (int i = 0; i < N; ++i) {
            for (int s = 0; s < 3; ++s) xa[(size_t) s * N + i] = ((i + s) & 1) ? -1e3f : 1e3f;
        }
        test_read_norm("read+norm alternating x, random weight", xa, r, w_rand, N);

        std::vector<float> xz((size_t) 3 * N, 0.0f);
        test_read_norm("read+norm zero x, random weight", xz, r, w_rand, N);

        // n not a multiple of the 256-thread block, and n below one warp
        for (int nn : {1, 33, 255, 257, 320, 768, 1000, 1024, 4096}) {
            std::vector<float> xl = make_random((size_t) 3 * nn, rng, 1.0f);
            std::vector<float> wl = make_random((size_t) nn, rng, 0.5f);
            char name[96];
            std::snprintf(name, sizeof name, "read+norm n=%d, random weight", nn);
            test_read_norm(name, xl, r, wl, nn);
        }
    }

    // ---- qkv: bit-exact against the three dp4a launches -----------------------------------------
    {
        const int n_in = N;
        std::vector<float> x = make_random((size_t) n_in, rng, 1.0f);
        const int dense[3] = {2048, 256, 256};  // 8 query heads + the single KV head, one card
        test_qkv("qkv dense rows 2048/256/256", dense, n_in, x, rng);
        const int even[3] = {1024, 1024, 1024};
        test_qkv("qkv rows 1024/1024/1024", even, n_in, x, rng);
        const int zero_mid[3] = {2048, 0, 256};
        test_qkv("qkv rows 2048/0/256", zero_mid, n_in, x, rng);
        const int zero_end[3] = {2048, 256, 0};
        test_qkv("qkv rows 2048/256/0", zero_end, n_in, x, rng);
        // the GDP mixer's seven tensors: q, three k segments, three v segments of different heights
        const int gdp[7] = {1536, 512, 512, 512, 384, 384, 384};
        test_qkv("qkv seven tensors (GDP q, k x3, v x3)", gdp, n_in, x, rng);
    }

    // ---- the float4 read/write variants: the two widths the model uses, plus tail and fallback cases
    for (int nn : {3072, 768, 1024, 1000, 3073, 1}) {
        test_hc_f4(nn, rng);
    }

    // ---- bench -----------------------------------------------------------------------------------
    {
        const int rows[3] = {2048, 256, 256};
        bench(N, rng, rows);
    }
    bench_hc(N, rng);

    if (g_fail != 0) {
        std::printf("\n%d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("\nall bit-exact\n");
    return 0;
}
