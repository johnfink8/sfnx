// Exactness test for src/chonk_mxfp4.cuh against a CPU reference that copies ggml's
// dequantize_row_mxfp4 (ggml-quants.c) and its kvalues_mxfp4 table (ggml-common.h).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 tools/chonk_mxfp4_test.cu -o /tmp/chonk_mxfp4_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_mxfp4_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_mxfp4.cuh"

#if defined(CHONK_MXFP4_GGUF)
#include "../src/gguf.hpp"
#endif

namespace {

namespace ref {
constexpr int QK = 32;
struct block {
    uint8_t e;
    uint8_t qs[QK / 2];
};
static_assert(sizeof(block) == 17, "reference block must be 17 bytes");
static_assert(sizeof(ref::block) == sizeof(fnx::mxfp4_block), "layout mismatch with the kernel header");

// ggml-common.h: kvalues_fp4, aliased as kvalues_mxfp4 (doubled E2M1 magnitudes with sign).
const int8_t kvalues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ggml-impl.h: ggml_e8m0_to_fp32_half.
inline float e8m0_half(uint8_t x) {
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ggml-quants.c: dequantize_row_mxfp4, unchanged.
void dequant(const block * x, float * y, int64_t k) {
    const int qk = QK;
    const int64_t nb = k / qk;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = e8m0_half(x[i].e);
        for (int j = 0; j < qk / 2; ++j) {
            const int8_t x0 = kvalues[x[i].qs[j] & 0x0F];
            const int8_t x1 = kvalues[x[i].qs[j] >> 4];
            y[i * qk + j + 0] = x0 * d;
            y[i * qk + j + qk / 2] = x1 * d;
        }
    }
}

// Reference matvec: double accumulation of kvalues[nibble] * 2^(e-128) * x.
void matvec(const block * w, const float * x, double * y, double * sum_abs, int n_out, int n_in) {
    const int nb = n_in / QK;
    for (int r = 0; r < n_out; ++r) {
        double acc = 0.0;
        double abs_sum = 0.0;
        for (int kb = 0; kb < nb; ++kb) {
            const block & b = w[(size_t) r * nb + kb];
            const double d = (double) e8m0_half(b.e);
            const float * xb = x + (size_t) kb * QK;
            for (int j = 0; j < QK / 2; ++j) {
                const double p0 = (double) kvalues[b.qs[j] & 0x0F] * d * (double) xb[j];
                const double p1 = (double) kvalues[b.qs[j] >> 4] * d * (double) xb[j + QK / 2];
                acc += p0;
                acc += p1;
                abs_sum += std::fabs(p0) + std::fabs(p1);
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

// Dequantize blocks on the device and compare bit-exactly with the CPU reference.
void test_dequant_exact(const std::vector<ref::block> & blocks, const char * name) {
    const int64_t nb = (int64_t) blocks.size();
    std::vector<float> cpu((size_t) nb * ref::QK), gpu((size_t) nb * ref::QK);
    ref::dequant(blocks.data(), cpu.data(), nb * ref::QK);

    device_buffer dw(blocks.size() * sizeof(ref::block)), dy(gpu.size() * sizeof(float));
    check_cuda(cudaMemcpy(dw.p, blocks.data(), blocks.size() * sizeof(ref::block), cudaMemcpyHostToDevice), "H2D weights");
    fnx::mxfp4_dequant((const fnx::mxfp4_block *) dw.p, (float *) dy.p, nb);
    check_cuda(cudaGetLastError(), "mxfp4_dequant launch");
    check_cuda(cudaDeviceSynchronize(), "mxfp4_dequant sync");
    check_cuda(cudaMemcpy(gpu.data(), dy.p, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H dequant");

    int64_t idx = -1;
    if (first_bit_mismatch(cpu, gpu, &idx) >= 0) {
        char msg[256];
        const ref::block & b = blocks[(size_t) (idx / ref::QK)];
        std::snprintf(msg, sizeof(msg),
                      "%s: bit mismatch at element %lld (block %lld e=%u qs[%d]=0x%02x): cpu 0x%08x gpu 0x%08x",
                      name, (long long) idx, (long long) (idx / ref::QK), (unsigned) b.e, (int) (idx % 16),
                      (unsigned) b.qs[idx % 16], fbits(cpu[(size_t) idx]), fbits(gpu[(size_t) idx]));
        fail(msg);
    } else {
        std::printf("PASS: %s (%lld blocks, %lld values bit-exact)\n", name, (long long) nb,
                    (long long) (nb * ref::QK));
    }
}

#if defined(CHONK_MXFP4_GGUF)
// Real MXFP4 bytes from the Nemotron-Nano GGUF: a routed expert's weight tensor, one expert's first row
// bitwise against ggml's dequantize_row_mxfp4, then the whole expert matrix against the double-precision
// CPU dot product. Expert stride is ne[1] rows of ne[0] values.
void test_gguf_tensor(const fnx::Gguf & g, const char * name, int expert) {
    const fnx::Tensor & t = g.t(name);
    std::printf("gguf %s: type %s (%u), ne=[%lld,%lld,%lld,%lld], nbytes %zu, row_bytes %zu, expert %d\n", name,
                fnx::type_name(t.type).c_str(), t.type, (long long) t.ne[0], (long long) t.ne[1],
                (long long) t.ne[2], (long long) t.ne[3], t.nbytes, t.row_bytes(), expert);
    if (t.type != fnx::T_MXFP4 || t.ne[0] % ref::QK != 0 || t.row_bytes() % sizeof(ref::block) != 0) {
        fail("gguf tensor is not an MXFP4 matrix with 32-value blocks");
        return;
    }
    const size_t row_bytes = t.row_bytes();
    std::printf("  tensor first block: e=0x%02x qs=", (unsigned) t.data[0]);
    for (int j = 0; j < 16; ++j) std::printf("%02x", (unsigned) t.data[1 + j]);
    std::printf("\n");

    const size_t expert_off = (size_t) expert * (size_t) t.ne[1] * row_bytes;
    const uint8_t * row = t.data + expert_off;
    if (expert_off + row_bytes > t.nbytes) {
        fail("gguf expert row outside the tensor");
        return;
    }
    const size_t nb_row = row_bytes / sizeof(ref::block);
    std::printf("  expert %d row 0 first block: e=0x%02x qs=", expert, (unsigned) row[0]);
    for (int j = 0; j < 16; ++j) std::printf("%02x", (unsigned) row[1 + j]);
    std::printf("\n");

    {
        std::vector<ref::block> blocks(nb_row);
        std::memcpy(blocks.data(), row, row_bytes);
        char label[192];
        std::snprintf(label, sizeof(label), "%s expert %d row 0 (real GGUF, %lld values)", name, expert,
                      (long long) t.ne[0]);
        test_dequant_exact(blocks, label);
    }

    // Whole expert matrix, deterministic activation vector.
    const int n_in = (int) t.ne[0];
    const int n_out = (int) t.ne[1];
    std::vector<float> x((size_t) n_in);
    for (int j = 0; j < n_in; ++j) {
        const uint32_t v = (uint32_t) j * 2654435761u + 12345u;
        x[(size_t) j] = (float) ((v >> 8) % 2001) / 1000.0f - 1.0f;
    }
    std::vector<double> y_ref((size_t) n_out), abs_sum((size_t) n_out);
    ref::matvec((const ref::block *) (t.data + expert_off), x.data(), y_ref.data(), abs_sum.data(), n_out, n_in);

    const size_t mat_bytes = (size_t) n_out * row_bytes;
    device_buffer dw(mat_bytes), dx(x.size() * sizeof(float)), dy((size_t) n_out * sizeof(float));
    std::vector<float> y_gpu((size_t) n_out);
    check_cuda(cudaMemcpy(dw.p, t.data + expert_off, mat_bytes, cudaMemcpyHostToDevice), "H2D gguf expert");
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D gguf x");
    fnx::mxfp4_matvec((const fnx::mxfp4_block *) dw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
    check_cuda(cudaGetLastError(), "gguf matvec launch");
    check_cuda(cudaDeviceSynchronize(), "gguf matvec sync");
    check_cuda(cudaMemcpy(y_gpu.data(), dy.p, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H gguf matvec");

    double max_abs = 0.0, max_norm = 0.0;
    int worst = -1;
    for (int r = 0; r < n_out; ++r) {
        const double err = std::fabs((double) y_gpu[(size_t) r] - y_ref[(size_t) r]);
        const double tol = 1e-5 * abs_sum[(size_t) r] + 1e-6;
        max_abs = std::max(max_abs, err);
        if (err / tol > max_norm) {
            max_norm = err / tol;
            worst = r;
        }
    }
    std::printf("  matvec expert %d: %dx%d, max abs err %.3e, worst row %d err/tol %.4f\n", expert, n_out, n_in,
                max_abs, worst, max_norm);
    if (max_norm > 1.0) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "gguf matvec error bound exceeded: %s row %d gpu %.9g ref %.17g", name,
                      worst, (double) y_gpu[(size_t) worst], y_ref[(size_t) worst]);
        fail(msg);
    } else {
        std::printf("PASS: %s expert %d matvec within dot-error bound\n", name, expert);
    }
}

void test_gguf(const char * path) {
    fnx::Gguf g(path);
    // Layer 0 has dense ffn_up/down only; blk.10 is the first MoE layer with routed expert tensors.
    test_gguf_tensor(g, "blk.10.ffn_up_exps.weight", 7);
    test_gguf_tensor(g, "blk.10.ffn_down_exps.weight", 3);
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    // 1. The E2M1 bit decode used by the kernel equals ggml's doubled table for all 16 nibbles,
    //    including nibble 8 (negative zero) which both collapse to 0.
    for (unsigned n = 0; n < 16; ++n) {
        if (fnx::mxfp4_e2m1_doubled(n) != ref::kvalues[n]) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "e2m1 nibble %u: kernel %d, ggml table %d", n,
                          fnx::mxfp4_e2m1_doubled(n), (int) ref::kvalues[n]);
            fail(msg);
        }
    }
    std::printf("PASS: e2m1 doubled table matches ggml kvalues_mxfp4 for 16/16 nibbles\n");

    // 2. Scale matches ggml_e8m0_to_fp32_half bit-exactly for every E8M0 byte, including 0, 1, 2,
    //    254 and 255 (2^127, a finite power of two).
    for (unsigned e = 0; e < 256; ++e) {
        if (fbits(fnx::mxfp4_scale((uint8_t) e)) != fbits(ref::e8m0_half((uint8_t) e))) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "scale e=%u: kernel 0x%08x, ggml 0x%08x", e,
                          fbits(fnx::mxfp4_scale((uint8_t) e)), fbits(ref::e8m0_half((uint8_t) e)));
            fail(msg);
        }
    }
    std::printf("PASS: e8m0 halved scale matches ggml for 256/256 values\n");

    // 3. Exhaustive scales x edge nibble patterns, including all-zero (scale 0), all-0xFF,
    //    all-0x88 (negative zero in both nibbles) and all-0x77.
    {
        std::vector<ref::block> blocks;
        const uint8_t patterns[] = {0x00, 0xFF, 0x88, 0x77, 0x08, 0x80};
        for (unsigned e = 0; e < 256; ++e) {
            for (uint8_t p : patterns) {
                ref::block b{};
                b.e = (uint8_t) e;
                std::memset(b.qs, p, sizeof(b.qs));
                blocks.push_back(b);
            }
            // low nibble j, high nibble 15 - j: pins the interleaved nibble order.
            ref::block b{};
            b.e = (uint8_t) e;
            for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) ((j << 4) | ((15 - j) & 0xF));
            blocks.push_back(b);
        }
        test_dequant_exact(blocks, "exhaustive e8m0 x edge nibbles");
    }

    // 4. Random blocks, half of them with edge scales (0, 1, 2, 127, 254, 255).
    {
        std::mt19937_64 rng(0xC0FFEEu);
        const uint8_t edge[] = {0, 1, 2, 127, 254, 255};
        std::vector<ref::block> blocks(8192);
        for (size_t i = 0; i < blocks.size(); ++i) {
            blocks[i].e = (i % 2) ? edge[rng() % 6] : (uint8_t) (rng() & 0xFF);
            for (int j = 0; j < 16; ++j) blocks[i].qs[j] = (uint8_t) (rng() & 0xFF);
        }
        // Force a few negative-zero-only blocks inside the random set.
        for (size_t i = 0; i < blocks.size(); i += 1024) {
            std::memset(blocks[i].qs, 0x88, sizeof(blocks[i].qs));
        }
        test_dequant_exact(blocks, "random blocks with edge scales");
    }

    // 5. Matvec: n_in = 2048 (64 blocks/row), n_out = 137 (odd, exercises the row guard).
    //    Scales are 0..2 or 120..140 so every product is finite; scale 255 is covered by the
    //    exact dequant tests above, where it overflows to +-inf identically on both sides.
    {
        constexpr int n_in = 2048, n_out = 137;
        const int nb_row = n_in / ref::QK;
        std::mt19937_64 rng(1234567u);
        std::vector<ref::block> w((size_t) n_out * nb_row);
        for (size_t i = 0; i < w.size(); ++i) {
            const uint64_t r = rng();
            w[i].e = (r % 8 == 0) ? (uint8_t) ((r >> 8) % 3) : (uint8_t) (120 + ((r >> 8) % 21));
            for (int j = 0; j < 16; ++j) w[i].qs[j] = (uint8_t) (rng() & 0xFF);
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
        fnx::mxfp4_matvec((const fnx::mxfp4_block *) dw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
        check_cuda(cudaGetLastError(), "mxfp4_matvec launch");
        check_cuda(cudaDeviceSynchronize(), "mxfp4_matvec sync");
        check_cuda(cudaMemcpy(y_gpu.data(), dy.p, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H matvec");

        double max_abs = 0.0, max_norm = 0.0;
        int worst = -1;
        for (int r = 0; r < n_out; ++r) {
            const double err = std::fabs((double) y_gpu[r] - y_ref[r]);
            const double tol = 1e-5 * abs_sum[r] + 1e-6;
            max_abs = std::max(max_abs, err);
            if (err / tol > max_norm) {
                max_norm = err / tol;
                worst = r;
            }
        }
        std::printf("matvec n_out=%d n_in=%d: max abs err %.3e, worst row %d err/tol %.4f (tol = 1e-5*sum|terms| + 1e-6)\n",
                    n_out, n_in, max_abs, worst, max_norm);
        if (max_norm > 1.0) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "matvec error bound exceeded: row %d gpu %.9g ref %.17g abs_sum %.9g",
                          worst, (double) y_gpu[worst], y_ref[worst], abs_sum[worst]);
            fail(msg);
        } else {
            std::printf("PASS: matvec within dot-error bound\n");
        }
    }

    // 6. Smallest matvec geometry: one block per row, n_out = 1.
    {
        ref::block b{};
        b.e = 128;  // scale 1.0
        for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (0xF0 | (15 - j));
        float x[32];
        for (int j = 0; j < 32; ++j) x[j] = (float) (j + 1);
        double y_ref = 0.0, abs_sum = 0.0;
        ref::matvec(&b, x, &y_ref, &abs_sum, 1, 32);
        device_buffer dw(sizeof(b)), dx(sizeof(x)), dy(sizeof(float));
        float y_gpu = 0.0f;
        check_cuda(cudaMemcpy(dw.p, &b, sizeof(b), cudaMemcpyHostToDevice), "H2D small w");
        check_cuda(cudaMemcpy(dx.p, x, sizeof(x), cudaMemcpyHostToDevice), "H2D small x");
        fnx::mxfp4_matvec((const fnx::mxfp4_block *) dw.p, (const float *) dx.p, (float *) dy.p, 1, 32);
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

#if defined(CHONK_MXFP4_GGUF)
    if (argc > 1) {
        std::printf("--- real GGUF bytes: %s ---\n", argv[1]);
        try {
            test_gguf(argv[1]);
        } catch (const std::exception & e) {
            char msg[512];
            std::snprintf(msg, sizeof(msg), "gguf validation: %s", e.what());
            fail(msg);
        }
    } else {
        std::printf("NOTE: built with CHONK_MXFP4_GGUF; pass a GGUF path to test real bytes\n");
    }
#endif

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
