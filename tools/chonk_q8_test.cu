// Exactness test for src/chonk_q8.cuh against a CPU reference that follows ggml's
// dequantize_row_q8_0 (ggml-quants.c) and ggml's fp16 -> fp32 conversion.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_q8_test.cu -o /tmp/chonk_q8_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_q8_test
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_q8.cuh"

namespace {

namespace ref {
constexpr int QK = 32;
struct block {
    uint16_t d;
    int8_t qs[QK];
};
static_assert(sizeof(block) == 34, "reference block must be 34 bytes");
static_assert(sizeof(ref::block) == sizeof(fnx::q8_0_block), "layout mismatch with the kernel header");

// Independent fp16 -> fp32: exact scaling by powers of two for subnormals/normals, ggml/F16C
// NaN handling (sign + payload preserved, quiet bit set).
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1F;
    const int man = h & 0x3FF;
    if (exp == 0x1F) {
        const uint32_t bits = sign | (man ? (0x7FC00000u | ((uint32_t) man << 13)) : 0x7F800000u);
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
    // exp 0: man * 2^-24 (subnormal or zero); else (1 + man/1024) * 2^(exp-15).
    const float mag = exp == 0 ? std::ldexp((float) man, -24)
                               : std::ldexp((float) (0x400 | man), exp - 25);
    return sign ? -mag : mag;
}

inline bool is_nan_bits(uint16_t h) { return ((h >> 10) & 0x1F) == 0x1F && (h & 0x3FF) != 0; }
inline bool is_inf_bits(uint16_t h) { return ((h >> 10) & 0x1F) == 0x1F && (h & 0x3FF) == 0; }

// ggml-quants.c: dequantize_row_q8_0.
void dequant(const block * x, float * y, int64_t k) {
    const int64_t nb = k / QK;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = f16_to_f32(x[i].d);
        for (int j = 0; j < QK; ++j) {
            y[i * QK + j] = (float) x[i].qs[j] * d;
        }
    }
}

// Reference matvec: double accumulation of qs[j] * fp16(d) * x.
void matvec(const block * w, const float * x, double * y, double * sum_abs, int n_out, int n_in) {
    const int nb = n_in / QK;
    for (int r = 0; r < n_out; ++r) {
        double acc = 0.0;
        double abs_sum = 0.0;
        for (int kb = 0; kb < nb; ++kb) {
            const block & b = w[(size_t) r * nb + kb];
            const double d = (double) f16_to_f32(b.d);
            const float * xb = x + (size_t) kb * QK;
            for (int j = 0; j < QK; ++j) {
                const double p = (double) b.qs[j] * d * (double) xb[j];
                acc += p;
                abs_sum += std::fabs(p);
            }
        }
        y[r] = acc;
        sum_abs[r] = abs_sum;
    }
}
}  // namespace ref

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
    }
}

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Bitwise comparison: distinguishes +0 from -0 and treats identically-signed inf as equal.
int64_t first_bit_mismatch(const std::vector<float> & a, const std::vector<float> & b, int64_t * index) {
    for (int64_t i = 0; i < (int64_t) a.size(); ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            *index = i;
            return i;
        }
    }
    return -1;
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

// Exercises q8_0_dequant_row from device code (embedding / norm rows).
__global__ void row_dequant_kernel(const fnx::q8_0_block * __restrict__ w, float * __restrict__ y,
                                   int n_in) {
    fnx::q8_0_dequant_row(w, y, n_in);
}

// Dequantize blocks on the device and compare bit-exactly with the CPU reference.
void test_dequant_exact(const std::vector<ref::block> & blocks, const char * name) {
    const int64_t nb = (int64_t) blocks.size();
    std::vector<float> cpu((size_t) nb * ref::QK), gpu((size_t) nb * ref::QK);
    ref::dequant(blocks.data(), cpu.data(), nb * ref::QK);

    device_buffer dw(blocks.size() * sizeof(ref::block)), dy(gpu.size() * sizeof(float));
    check_cuda(cudaMemcpy(dw.p, blocks.data(), blocks.size() * sizeof(ref::block), cudaMemcpyHostToDevice), "H2D weights");
    fnx::q8_0_dequant((const fnx::q8_0_block *) dw.p, (float *) dy.p, nb);
    check_cuda(cudaGetLastError(), "q8_0_dequant launch");
    check_cuda(cudaDeviceSynchronize(), "q8_0_dequant sync");
    check_cuda(cudaMemcpy(gpu.data(), dy.p, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H dequant");

    int64_t idx = -1;
    if (first_bit_mismatch(cpu, gpu, &idx) >= 0) {
        char msg[256];
        const ref::block & b = blocks[(size_t) (idx / ref::QK)];
        std::snprintf(msg, sizeof(msg),
                      "%s: bit mismatch at element %lld (block %lld d=0x%04x qs[%d]=%d): cpu 0x%08x gpu 0x%08x",
                      name, (long long) idx, (long long) (idx / ref::QK), (unsigned) b.d,
                      (int) (idx % ref::QK), (int) b.qs[idx % ref::QK], fbits(cpu[(size_t) idx]),
                      fbits(gpu[(size_t) idx]));
        fail(msg);
    } else {
        std::printf("PASS: %s (%lld blocks, %lld values bit-exact)\n", name, (long long) nb,
                    (long long) (nb * ref::QK));
    }
}

// Run the device row dequantizer on the first row and compare bit-exactly.
void test_row_dequant(const std::vector<ref::block> & w, int n_in, const char * name) {
    const int64_t nb = (int64_t) w.size();
    std::vector<float> cpu((size_t) nb * ref::QK), gpu((size_t) nb * ref::QK);
    ref::dequant(w.data(), cpu.data(), nb * ref::QK);

    device_buffer dw(w.size() * sizeof(ref::block)), dy(gpu.size() * sizeof(float));
    check_cuda(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(ref::block), cudaMemcpyHostToDevice), "H2D row weights");
    row_dequant_kernel<<<1, 1>>>((const fnx::q8_0_block *) dw.p, (float *) dy.p, n_in);
    check_cuda(cudaGetLastError(), "row_dequant launch");
    check_cuda(cudaDeviceSynchronize(), "row_dequant sync");
    check_cuda(cudaMemcpy(gpu.data(), dy.p, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H row dequant");

    int64_t idx = -1;
    if (first_bit_mismatch(cpu, gpu, &idx) >= 0) {
        char msg[192];
        std::snprintf(msg, sizeof(msg), "%s: row bit mismatch at %lld: cpu 0x%08x gpu 0x%08x", name,
                      (long long) idx, fbits(cpu[(size_t) idx]), fbits(gpu[(size_t) idx]));
        fail(msg);
    } else {
        std::printf("PASS: %s (%d values bit-exact)\n", name, n_in);
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // 1. fp16 -> fp32: every finite pattern matches the independent ldexp reference bit-for-bit,
    //    and also host __half2float (subnormals, +-0 and normals); inf/NaN match the ggml/F16C
    //    quiet-NaN rule (sign + payload preserved).
    {
        int64_t bad = 0;
        uint16_t first_bad = 0;
        for (uint32_t h = 0; h < 65536; ++h) {
            const uint16_t v = (uint16_t) h;
            const float gpu = fnx::q8_0_f16_to_f32(v);
            bool ok = fbits(gpu) == fbits(ref::f16_to_f32(v));
            if (ref::is_nan_bits(v)) {
                ok = ok && std::isnan(gpu) && (fbits(gpu) & 0x7FFFFFFFu) == (0x7FC00000u | ((uint32_t) (v & 0x3FF) << 13));
            } else if (!ref::is_inf_bits(v)) {
                __half_raw raw;
                raw.x = v;
                ok = ok && fbits(gpu) == fbits(__half2float(__half(raw)));
            }
            if (!ok) {
                if (bad == 0) first_bad = v;
                ++bad;
            }
        }
        if (bad) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "f16 conversion: %lld/65536 mismatches, first 0x%04x",
                          (long long) bad, (unsigned) first_bad);
            fail(msg);
        } else {
            std::printf("PASS: fp16 -> fp32 matches reference for 65536/65536 patterns\n");
        }
    }

    // 2. Exhaustive finite scales x edge int8 patterns: scale 0, both zeros, smallest subnormal,
    //    largest subnormal, smallest normal, +-1, and the largest finite halves; patterns include
    //    all-zero, all -1, all -128, all 127, and the full int8 ramp.
    {
        std::vector<ref::block> blocks;
        const uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x0401,
                                   0x3C00, 0xBC00, 0x7BFF, 0xFBFF};
        for (uint16_t d : scales) {
            const uint8_t patterns[] = {0x00, 0xFF, 0x80, 0x7F};
            for (uint8_t p : patterns) {
                ref::block b{};
                b.d = d;
                std::memset(b.qs, p, sizeof(b.qs));
                blocks.push_back(b);
            }
            ref::block ramp{};
            ramp.d = d;
            for (int j = 0; j < ref::QK; ++j) ramp.qs[j] = (int8_t) (j * 8 - 124);
            blocks.push_back(ramp);
        }
        test_dequant_exact(blocks, "finite edge scales x edge int8 patterns");
    }

    // 3. Random blocks, half with edge/zero scales, random int8 values over the full range.
    {
        std::mt19937_64 rng(0xC0FFEEu);
        const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03FF, 0x7BFF, 0xFBFF};
        std::vector<ref::block> blocks(8192);
        for (size_t i = 0; i < blocks.size(); ++i) {
            blocks[i].d = (i % 2) ? edge[rng() % 6] : (uint16_t) (rng() & 0xFFFF);
            // Keep arbitrary scales finite; NaNs/infs are covered by the conversion test.
            if (((blocks[i].d >> 10) & 0x1F) == 0x1F) blocks[i].d &= 0xFBFFu;
            for (int j = 0; j < ref::QK; ++j) blocks[i].qs[j] = (int8_t) (rng() & 0xFF);
        }
        for (size_t i = 0; i < blocks.size(); i += 1024) {
            std::memset(blocks[i].qs, 0x80, sizeof(blocks[i].qs));  // all -128
        }
        test_dequant_exact(blocks, "random blocks with edge scales");
    }

    // 4. Row dequantizer on a single row (the embedding/norm path).
    {
        constexpr int n_in = 1024;
        const int nb = n_in / ref::QK;
        std::mt19937_64 rng(999u);
        std::vector<ref::block> row(nb);
        for (int i = 0; i < nb; ++i) {
            row[i].d = (uint16_t) (0x2000 + (rng() % 0x2000));  // small finite scales
            for (int j = 0; j < ref::QK; ++j) row[i].qs[j] = (int8_t) (rng() & 0xFF);
        }
        test_row_dequant(row, n_in, "single-row dequant");
    }

    // 5. Matvec: n_in = 2048 (64 blocks/row), n_out = 137 (odd, exercises the row guard).
    //    Scales mix 0, negative halves and large finite halves (up to 65504); weights include
    //    all-negative blocks. Double-precision CPU reference; bound is 1e-5 * sum|terms| + 1e-6.
    {
        constexpr int n_in = 2048, n_out = 137;
        const int nb_row = n_in / ref::QK;
        std::mt19937_64 rng(1234567u);
        std::vector<ref::block> w((size_t) n_out * nb_row);
        for (size_t i = 0; i < w.size(); ++i) {
            const uint64_t r = rng();
            switch (r % 8) {
                case 0: w[i].d = 0x0000; break;                        // zero scale
                case 1: w[i].d = 0x8000; break;                        // negative zero scale
                case 2: w[i].d = (uint16_t) (0x8200 + ((r >> 8) % 0x2000)); break;  // negative
                case 3: w[i].d = (uint16_t) (0x6800 + ((r >> 8) % 0x1000)); break;  // large
                default: w[i].d = (uint16_t) (0x3000 + ((r >> 8) % 0x4000)); break;
            }
            if ((r % 16) == 7) {
                std::memset(w[i].qs, 0x80, sizeof(w[i].qs));  // all -128
            } else {
                for (int j = 0; j < ref::QK; ++j) w[i].qs[j] = (int8_t) (rng() & 0xFF);
            }
        }
        std::vector<float> x(n_in);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (float & v : x) v = u(rng);

        std::vector<double> y_ref(n_out), abs_sum(n_out);
        ref::matvec(w.data(), x.data(), y_ref.data(), abs_sum.data(), n_out, n_in);

        device_buffer dw(w.size() * sizeof(ref::block)), dx(x.size() * sizeof(float)),
                dy((size_t) n_out * sizeof(float));
        std::vector<float> y_gpu(n_out);
        check_cuda(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(ref::block), cudaMemcpyHostToDevice), "H2D matvec w");
        check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D matvec x");
        fnx::q8_0_matvec((const fnx::q8_0_block *) dw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
        check_cuda(cudaGetLastError(), "q8_0_matvec launch");
        check_cuda(cudaDeviceSynchronize(), "q8_0_matvec sync");
        check_cuda(cudaMemcpy(y_gpu.data(), dy.p, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H matvec");

        double max_abs = 0.0, max_norm = 0.0, max_rel = 0.0;
        int worst = -1;
        for (int r = 0; r < n_out; ++r) {
            const double err = std::fabs((double) y_gpu[r] - y_ref[r]);
            const double tol = 1e-5 * abs_sum[r] + 1e-6;
            max_abs = std::max(max_abs, err);
            if (std::fabs(y_ref[r]) > 0.0) max_rel = std::max(max_rel, err / std::fabs(y_ref[r]));
            if (err / tol > max_norm) {
                max_norm = err / tol;
                worst = r;
            }
        }
        std::printf("matvec n_out=%d n_in=%d: max abs err %.3e, max rel err %.3e, worst row %d err/tol %.4f"
                    " (tol = 1e-5*sum|terms| + 1e-6)\n",
                    n_out, n_in, max_abs, max_rel, worst, max_norm);
        if (max_norm > 1.0) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "matvec error bound exceeded: row %d gpu %.9g ref %.17g abs_sum %.9g",
                          worst, (double) y_gpu[worst], y_ref[worst], abs_sum[worst]);
            fail(msg);
        } else {
            std::printf("PASS: matvec within dot-error bound\n");
        }
    }

    // 5b. Unit-scale weights and small activations, where the bound demands max abs error <= 1e-5
    //     outright (not just relative to sum|terms|).
    {
        constexpr int n_in = 4096, n_out = 64;
        const int nb_row = n_in / ref::QK;
        std::mt19937_64 rng(4242u);
        std::vector<ref::block> w((size_t) n_out * nb_row);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].d = 0x3800;  // 2^-7
            for (int j = 0; j < ref::QK; ++j) w[i].qs[j] = (int8_t) ((int) (rng() % 7) - 3);
        }
        std::vector<float> x(n_in);
        std::uniform_real_distribution<float> u(-0.1f, 0.1f);
        for (float & v : x) v = u(rng);
        std::vector<double> y_ref(n_out), abs_sum(n_out);
        ref::matvec(w.data(), x.data(), y_ref.data(), abs_sum.data(), n_out, n_in);

        device_buffer dw(w.size() * sizeof(ref::block)), dx(x.size() * sizeof(float)),
                dy((size_t) n_out * sizeof(float));
        std::vector<float> y_gpu(n_out);
        check_cuda(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(ref::block), cudaMemcpyHostToDevice), "H2D unit w");
        check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D unit x");
        fnx::q8_0_matvec((const fnx::q8_0_block *) dw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
        check_cuda(cudaGetLastError(), "unit matvec launch");
        check_cuda(cudaDeviceSynchronize(), "unit matvec sync");
        check_cuda(cudaMemcpy(y_gpu.data(), dy.p, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H unit matvec");

        double max_abs = 0.0;
        for (int r = 0; r < n_out; ++r) max_abs = std::max(max_abs, std::fabs((double) y_gpu[r] - y_ref[r]));
        std::printf("matvec unit-scale n_out=%d n_in=%d: max abs err %.3e\n", n_out, n_in, max_abs);
        if (max_abs > 1e-5) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "unit-scale matvec max abs err %.3e > 1e-5", max_abs);
            fail(msg);
        } else {
            std::printf("PASS: unit-scale matvec max abs err <= 1e-5\n");
        }
    }

    // 6. Smallest matvec geometry: one block per row, n_out = 1.
    {
        ref::block b{};
        b.d = 0x3C00;  // 1.0
        for (int j = 0; j < ref::QK; ++j) b.qs[j] = (int8_t) (j - 16);
        float x[32];
        for (int j = 0; j < 32; ++j) x[j] = (float) (j + 1);
        double y_ref = 0.0, abs_sum = 0.0;
        ref::matvec(&b, x, &y_ref, &abs_sum, 1, 32);
        device_buffer dw(sizeof(b)), dx(sizeof(x)), dy(sizeof(float));
        float y_gpu = 0.0f;
        check_cuda(cudaMemcpy(dw.p, &b, sizeof(b), cudaMemcpyHostToDevice), "H2D small w");
        check_cuda(cudaMemcpy(dx.p, x, sizeof(x), cudaMemcpyHostToDevice), "H2D small x");
        fnx::q8_0_matvec((const fnx::q8_0_block *) dw.p, (const float *) dx.p, (float *) dy.p, 1, 32);
        check_cuda(cudaGetLastError(), "small matvec launch");
        check_cuda(cudaDeviceSynchronize(), "small matvec sync");
        check_cuda(cudaMemcpy(&y_gpu, dy.p, sizeof(float), cudaMemcpyDeviceToHost), "D2H small matvec");
        const double tol = 1e-5 * abs_sum + 1e-6;
        if (std::fabs((double) y_gpu - y_ref) > tol) {
            char msg[192];
            std::snprintf(msg, sizeof(msg), "single-block matvec: gpu %.9g ref %.17g tol %.3e", (double) y_gpu, y_ref, tol);
            fail(msg);
        } else {
            std::printf("PASS: single-block matvec (gpu %.9g, ref %.9g)\n", (double) y_gpu, y_ref);
        }
    }

    // 7. Geometries: full warp of rows, multi-lane rows, and a partial final warp.
    {
        struct geom {
            int n_out, n_in;
            const char * name;
        };
        const geom geoms[] = {{64, 32, "n_out=64 n_in=32"}, {8, 96, "n_out=8 n_in=96"},
                              {70, 320, "n_out=70 n_in=320"}};
        for (const geom & g : geoms) {
            const int nb_row = g.n_in / ref::QK;
            std::mt19937_64 rng((uint64_t) g.n_out * 131u + (uint64_t) g.n_in);
            std::vector<ref::block> w((size_t) g.n_out * nb_row);
            for (size_t i = 0; i < w.size(); ++i) {
                w[i].d = (uint16_t) (0x8000u | (0x3400u + (rng() % 0x0800)));  // negative scales
                for (int j = 0; j < ref::QK; ++j) w[i].qs[j] = (int8_t) (rng() & 0xFF);
            }
            std::vector<float> x(g.n_in);
            std::uniform_real_distribution<float> u(-3.0f, 3.0f);
            for (float & v : x) v = u(rng);
            std::vector<double> y_ref(g.n_out), abs_sum(g.n_out);
            ref::matvec(w.data(), x.data(), y_ref.data(), abs_sum.data(), g.n_out, g.n_in);

            device_buffer dw(w.size() * sizeof(ref::block)), dx(x.size() * sizeof(float)),
                    dy((size_t) g.n_out * sizeof(float));
            std::vector<float> y_gpu(g.n_out);
            check_cuda(cudaMemcpy(dw.p, w.data(), w.size() * sizeof(ref::block), cudaMemcpyHostToDevice), "H2D geom w");
            check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D geom x");
            fnx::q8_0_matvec((const fnx::q8_0_block *) dw.p, (const float *) dx.p, (float *) dy.p, g.n_out, g.n_in);
            check_cuda(cudaGetLastError(), "geom matvec launch");
            check_cuda(cudaDeviceSynchronize(), "geom matvec sync");
            check_cuda(cudaMemcpy(y_gpu.data(), dy.p, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H geom matvec");

            double max_norm = 0.0;
            int worst = -1;
            for (int r = 0; r < g.n_out; ++r) {
                const double err = std::fabs((double) y_gpu[r] - y_ref[r]);
                const double tol = 1e-5 * abs_sum[r] + 1e-6;
                if (err / tol > max_norm) {
                    max_norm = err / tol;
                    worst = r;
                }
            }
            if (max_norm > 1.0) {
                char msg[192];
                std::snprintf(msg, sizeof(msg), "%s: row %d err/tol %.4f", g.name, worst, max_norm);
                fail(msg);
            } else {
                std::printf("PASS: %s (row %d err/tol %.4f)\n", g.name, worst, max_norm);
            }
        }
    }

    // 8. Invalid n_in (not a multiple of 32) must not launch or write.
    {
        device_buffer dw(sizeof(ref::block)), dx(31 * sizeof(float)), dy(sizeof(float));
        float sentinel = 4.25f;
        check_cuda(cudaMemcpy(dy.p, &sentinel, sizeof(float), cudaMemcpyHostToDevice), "H2D sentinel");
        fnx::q8_0_matvec((const fnx::q8_0_block *) dw.p, (const float *) dx.p, (float *) dy.p, 1, 31);
        check_cuda(cudaGetLastError(), "invalid matvec launch");
        float out = 0.0f;
        check_cuda(cudaMemcpy(&out, dy.p, sizeof(float), cudaMemcpyDeviceToHost), "D2H sentinel");
        if (fbits(out) != fbits(sentinel)) {
            fail("invalid n_in should be a no-op");
        } else {
            std::printf("PASS: invalid n_in is a no-op\n");
        }
    }

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
