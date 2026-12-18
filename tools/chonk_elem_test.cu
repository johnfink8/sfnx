// chonk_elem_test: fnx::elem_rms_norm, elem_sqrelu_clamp and the 3-stream hyper-connection read/write
// against CPU references for the same formulas. Random, wide-range and edge vectors; max abs error must
// be <= 1e-6 (RMSNorm / activation). Needs one GPU.
//
//   nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -o /tmp/chonk_elem_test tools/chonk_elem_test.cu
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_elem_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../src/chonk_elem.cuh"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "chonk_elem_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr double TOL = 1e-6;

int g_fail = 0;

void report(const char * name, double maxerr, double tol = TOL) {
    const bool ok = maxerr <= tol;
    std::printf("%-48s max abs err %.3e  %s\n", name, maxerr, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// ---- CPU references -------------------------------------------------------------------------------

// ggml_compute_forward_rms_norm_f32: double square sum, float mean, 1/sqrtf(mean+eps), then * w.
void rms_norm_ref(const float * x, const float * w, float * y, int n, float eps = ELEM_EPS) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double) x[i] * (double) x[i];
    const float mean  = (float) (s / (double) n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] * scale) * w[i];
}

// build_relu_clamp(16) then square, the same double tanh.
float act_ref(float x) {
    if (!(x > 0.0f)) return 0.0f;
    const double t = 16.0 * std::tanh((double) x * (1.0 / 16.0));
    const float y = (float) t;
    return y * y;
}

void hc_read_ref(const float * x, const float * r, float * m, int n) {
    for (int i = 0; i < n; ++i) {
        const double acc = (double) r[0] * x[i] + (double) r[1] * x[n + i] + (double) r[2] * x[2 * (size_t) n + i];
        m[i] = (float) acc;
    }
}

void hc_write_ref(const float * x, const float * mix, const float * wr, const float * u, float * y, int n) {
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < n; ++i) {
            const double acc = (double) mix[s * 3 + 0] * x[i] + (double) mix[s * 3 + 1] * x[n + i] +
                               (double) mix[s * 3 + 2] * x[2 * (size_t) n + i] + (double) wr[s] * u[i];
            y[(size_t) s * n + i] = (float) acc;
        }
    }
}

// ---- test bodies ----------------------------------------------------------------------------------

double max_abs_err(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > e) e = d;
    }
    return e;
}


double test_rms_norm(const char * name, const std::vector<std::vector<float>> & rows,
                     const std::vector<float> & w) {
    const int n = (int) w.size();
    const int R = (int) rows.size();
    std::vector<float> hx((size_t) R * n), hy((size_t) R * n), ref((size_t) R * n);
    for (int r = 0; r < R; ++r) {
        std::copy(rows[(size_t) r].begin(), rows[(size_t) r].end(), hx.begin() + (size_t) r * n);
        rms_norm_ref(hx.data() + (size_t) r * n, w.data(), ref.data() + (size_t) r * n, n);
    }
    float *dx, *dw, *dy;
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc");
    ck(cudaMalloc(&dw, w.size() * 4), "malloc");
    ck(cudaMalloc(&dy, hy.size() * 4), "malloc");
    ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "copy");
    elem_rms_norm(dx, dw, dy, R, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost), "copy");
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    const double e = max_abs_err(hy, ref);
    report(name, e);
    return e;
}

double test_activation(const char * name, const std::vector<float> & x) {
    std::vector<float> ref(x.size());
    for (size_t i = 0; i < x.size(); ++i) ref[i] = act_ref(x[i]);
    float *dx, *dy;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc");
    ck(cudaMalloc(&dy, x.size() * 4), "malloc");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    elem_sqrelu_clamp(dx, dy, (int64_t) x.size());
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> y(x.size());
    ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "copy");
    cudaFree(dx);
    cudaFree(dy);
    const double e = max_abs_err(y, ref);
    report(name, e);
    return e;
}

double test_hc_read(const char * name, const std::vector<float> & x, const float r[3], int n) {
    std::vector<float> ref((size_t) n);
    hc_read_ref(x.data(), r, ref.data(), n);
    float *dx, *dr, *dm;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc");
    ck(cudaMalloc(&dr, 3 * 4), "malloc");
    ck(cudaMalloc(&dm, (size_t) n * 4), "malloc");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dr, r, 3 * 4, cudaMemcpyHostToDevice), "copy");
    elem_hc_read(dx, dr, dm, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> m((size_t) n);
    ck(cudaMemcpy(m.data(), dm, m.size() * 4, cudaMemcpyDeviceToHost), "copy");
    cudaFree(dx);
    cudaFree(dr);
    cudaFree(dm);
    const double e = max_abs_err(m, ref);
    report(name, e);
    return e;
}

double test_hc_write(const char * name, const std::vector<float> & x, const float mix[9],
                     const float wr[3], const std::vector<float> & u, int n) {
    std::vector<float> ref((size_t) 3 * n);
    hc_write_ref(x.data(), mix, wr, u.data(), ref.data(), n);
    float *dx, *dmix, *dwr, *du, *dy;
    ck(cudaMalloc(&dx, x.size() * 4), "malloc");
    ck(cudaMalloc(&dmix, 9 * 4), "malloc");
    ck(cudaMalloc(&dwr, 3 * 4), "malloc");
    ck(cudaMalloc(&du, u.size() * 4), "malloc");
    ck(cudaMalloc(&dy, ref.size() * 4), "malloc");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dmix, mix, 9 * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dwr, wr, 3 * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice), "copy");
    elem_hc_write(dx, dmix, dwr, du, dy, n);
    ck(cudaGetLastError(), "launch");
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> y(ref.size());
    ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "copy");
    cudaFree(dx);
    cudaFree(dmix);
    cudaFree(dwr);
    cudaFree(du);
    cudaFree(dy);
    const double e = max_abs_err(y, ref);
    report(name, e);
    return e;
}

std::vector<float> make_random(size_t n, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto & e : v) e = nd(rng);
    return v;
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    const int N = ELEM_N;

    // ---- RMSNorm ---------------------------------------------------------------------------------
    std::vector<float> w_rand(N), w_ones(N, 1.0f), w_scaled(N);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    for (auto & e : w_rand) e = ud(rng);
    for (int i = 0; i < N; ++i) w_scaled[i] = (i % 7 == 0) ? 4.0f : 0.5f;

    {   // 32 random rows
        std::vector<std::vector<float>> rows;
        for (int r = 0; r < 32; ++r) rows.push_back(make_random(N, rng, 1.0f));
        test_rms_norm("rmsnorm random rows, unit weight", rows, w_ones);
        test_rms_norm("rmsnorm random rows, random weight", rows, w_rand);
        test_rms_norm("rmsnorm random rows, mixed weight", rows, w_scaled);
    }
    {   // rows whose scale stresses the square sum
        std::vector<std::vector<float>> rows;
        std::vector<float> wide(N), tiny(N), alt(N), allone(N, 1.0f), neg(N, -3.0f);
        std::uniform_real_distribution<float> big(-1e4f, 1e4f);
        for (auto & e : wide) e = big(rng);
        std::uniform_real_distribution<float> small(-1e-20f, 1e-20f);
        for (auto & e : tiny) e = small(rng);
        for (int i = 0; i < N; ++i) alt[i] = (i & 1) ? -1e3f : 1e3f;
        rows.push_back(wide);
        rows.push_back(tiny);
        rows.push_back(alt);
        rows.push_back(allone);
        rows.push_back(neg);
        rows.push_back(std::vector<float>(N, 0.0f));   // scale = 1/sqrt(eps)
        test_rms_norm("rmsnorm edge rows, unit weight", rows, w_ones);
        test_rms_norm("rmsnorm edge rows, random weight", rows, w_rand);
    }

    // ---- activation ------------------------------------------------------------------------------
    {
        std::vector<float> x = make_random(120000, rng, 1.0f);
        test_activation("sqrelu(relu clamp 16) gaussian", x);
    }
    {
        std::uniform_real_distribution<float> udist(-100.0f, 100.0f);
        std::vector<float> x(120000);
        for (auto & e : x) e = udist(rng);
        test_activation("sqrelu(relu clamp 16) uniform -100..100", x);
    }
    {
        std::uniform_real_distribution<float> udist(-1e6f, 1e6f);
        std::vector<float> x(120000);
        for (auto & e : x) e = udist(rng);
        test_activation("sqrelu(relu clamp 16) uniform -1e6..1e6", x);
    }
    {
        const std::vector<float> edge = {
            -1e30f, -1e6f, -1000.0f, -32.0f, -16.0001f, -16.0f, -1.0f, -1e-8f, 0.0f, 1e-8f,
            1e-30f, 0.5f, 1.0f, 15.9f, 16.0f, 16.0001f, 20.0f, 32.0f, 100.0f, 1000.0f, 1e6f, 1e30f,
            -1e-30f, 7.5f, 31.25f,
        };
        test_activation("sqrelu(relu clamp 16) edge values", edge);
    }

    // ---- hyper-connection ------------------------------------------------------------------------
    {
        const float r[3] = {0.75f, -0.5f, 1.25f};
        std::vector<float> x(3 * (size_t) N);
        for (int s = 0; s < 3; ++s) {
            auto v = make_random(N, rng, 1.0f + s);
            std::copy(v.begin(), v.end(), x.begin() + (size_t) s * N);
        }
        test_hc_read("hc read random", x, r, N);
        const float r0[3] = {0.0f, 0.0f, 0.0f};
        test_hc_read("hc read zero weights", x, r0, N);
        test_hc_read("hc read units", std::vector<float>(3 * (size_t) N, 1.0f), r, N);
    }
    {
        std::vector<float> x(3 * (size_t) N), u = make_random(N, rng, 1.0f);
        for (int s = 0; s < 3; ++s) {
            auto v = make_random(N, rng, 1.0f);
            std::copy(v.begin(), v.end(), x.begin() + (size_t) s * N);
        }
        const float mix[9] = {0.5f, -1.5f, 0.25f, 1.0f, 0.0f, -0.75f, -0.3f, 0.9f, 1.1f};
        const float wr[3] = {1.5f, -0.25f, 0.5f};
        test_hc_write("hc write random", x, mix, wr, u, N);
        const float mix_id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const float wr0[3] = {0, 0, 0};
        test_hc_write("hc write identity mix, zero write", x, mix_id, wr0, u, N);
        const float mix_big[9] = {-1e3f, 1e3f, -1e3f, 1e3f, -1e3f, 1e3f, 1e3f, -1e3f, 1e3f};
        test_hc_write("hc write large mix", x, mix_big, wr, u, N);
        test_hc_write("hc write zero x", std::vector<float>(3 * (size_t) N, 0.0f), mix, wr, u, N);
    }

    if (g_fail == 0) {
        std::printf("\nchonk_elem_test: PASS\n");
        return 0;
    }
    std::printf("\nchonk_elem_test: %d FAILED\n", g_fail);
    return 1;
}
