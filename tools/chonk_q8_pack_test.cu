// Tests for src/chonk_q8_pack.cuh: the 32+4 packed Q8_0 layout (32 int8 + fp32 scale per block).
//
// 1. Repack exactness: all 65536 f16 scale bit patterns, host and device pack against a CPU
//    reference; odd block count exercises the tail path.
// 2. Planar Q8_1 quantize is bit-identical to fnx::q8_1_quantize (same int8, same fp32 scale).
// 3. Matvec exactness vs the 34-byte dp4a kernel on 3072x3072 / 3072x12288: max diff must be 0.
// 4. Timing on GPU0, interleaved min-of-N: 34-byte vs packed (q8_1_block activations) vs packed
//    with planar activations, plus the one-pass repack cost.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            tools/chonk_q8_pack_test.cu -o /tmp/chonk_q8_pack_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_q8_pack_test
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "../src/chonk_q8_pack.cuh"

namespace {

int g_failures = 0;

void fail(const char * what, double detail = 0.0) {
    std::printf("FAIL: %s (%.6g)\n", what, detail);
    ++g_failures;
}

#define CK(err, what)                                                     \
    do {                                                                  \
        cudaError_t e_ = (err);                                           \
        if (e_ != cudaSuccess) {                                          \
            std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e_));   \
            ++g_failures;                                                 \
        }                                                                 \
    } while (0)

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { CK(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
    ~device_buffer() { if (p) cudaFree(p); }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// CPU reference pack: scale through fnx's exact f16->f32, qs bytes copied verbatim.
void ref_pack(const std::vector<uint8_t> & src, std::vector<int8_t> & qs, std::vector<float> & d) {
    const int64_t nblocks = (int64_t) src.size() / sizeof(fnx::q8_0_block);
    qs.resize((size_t) nblocks * 32);
    d.resize((size_t) nblocks);
    for (int64_t i = 0; i < nblocks; ++i) {
        const uint8_t * p = src.data() + (size_t) i * sizeof(fnx::q8_0_block);
        uint16_t h;
        std::memcpy(&h, p, 2);
        d[(size_t) i] = fnx::q8_0_f16_to_f32(h);
        for (int j = 0; j < 32; ++j) qs[(size_t) i * 32 + j] = (int8_t) p[2 + j];
    }
}

// ---------------------------------------------------------------- 1. repack exactness
void test_repack_all_scales() {
    // Two blocks per f16 bit pattern: 131072 blocks (even -> pair path), then one extra block
    // repacked separately to exercise the odd tail.
    const int64_t nblocks = 2 * 65536 + 1;
    std::vector<uint8_t> src((size_t) nblocks * sizeof(fnx::q8_0_block));
    std::mt19937 rng(1234);
    for (int64_t i = 0; i < nblocks; ++i) {
        const uint16_t h = (uint16_t) (i % 65536);
        std::memcpy(src.data() + (size_t) i * 34, &h, 2);
        for (int j = 0; j < 32; ++j) {
            src[(size_t) i * 34 + 2 + j] = (uint8_t) (rng() & 0xFFu);
        }
    }

    std::vector<int8_t> ref_qs;
    std::vector<float> ref_d;
    ref_pack(src, ref_qs, ref_d);

    // Host pack.
    std::vector<int8_t> h_qs((size_t) nblocks * 32);
    std::vector<float> h_d((size_t) nblocks);
    fnx::q8_pack_view hv{h_qs.data(), h_d.data()};
    fnx::q8_pack_host((const fnx::q8_0_block *) src.data(), hv, nblocks);

    for (int64_t i = 0; i < nblocks; ++i) {
        if (std::memcmp(h_qs.data() + (size_t) i * 32, ref_qs.data() + (size_t) i * 32, 32) != 0) {
            fail("host pack qs mismatch block", (double) i);
            break;
        }
        if (fbits(h_d[(size_t) i]) != fbits(ref_d[(size_t) i])) {
            fail("host pack scale mismatch block", (double) i);
            break;
        }
    }

    // Device pack, full (even+odd) count in one call.
    device_buffer dsrc((size_t) nblocks * 34);
    CK(cudaMemcpy(dsrc.p, src.data(), (size_t) nblocks * 34, cudaMemcpyHostToDevice), "H2D src");
    device_buffer dpk(fnx::q8_pack_bytes(nblocks));
    const fnx::q8_pack_view v = fnx::q8_pack_carve(dpk.p, nblocks);
    if ((uintptr_t) v.qs % 32 != 0 || (uintptr_t) v.d % 4 != 0) fail("carve alignment");
    fnx::q8_pack((const fnx::q8_0_block *) dsrc.p, v, nblocks);
    CK(cudaGetLastError(), "q8_pack launch");

    std::vector<int8_t> g_qs((size_t) nblocks * 32);
    std::vector<float> g_d((size_t) nblocks);
    CK(cudaMemcpy(g_qs.data(), v.qs, (size_t) nblocks * 32, cudaMemcpyDeviceToHost), "D2H qs");
    CK(cudaMemcpy(g_d.data(), v.d, (size_t) nblocks * 4, cudaMemcpyDeviceToHost), "D2H d");

    if (std::memcmp(g_qs.data(), ref_qs.data(), (size_t) nblocks * 32) != 0) fail("device pack qs");
    for (int64_t i = 0; i < nblocks; ++i) {
        if (fbits(g_d[(size_t) i]) != fbits(ref_d[(size_t) i])) {
            fail("device pack scale mismatch block", (double) i);
            break;
        }
    }
    std::printf("repack: %lld blocks (all 65536 f16 scale patterns + odd tail) exact on host and device\n",
                (long long) nblocks);
}

// ---------------------------------------------------------------- 2. quantize equality
void test_quantize_matches() {
    const int n = 3072;
    std::vector<float> x((size_t) n);
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < n; ++i) x[(size_t) i] = nd(rng);
    x[0] = 0.0f;                                  // all-zero block: d must be 1, qs all 0
    for (int j = 0; j < 32; ++j) x[(size_t) 32 + j] = 0.0f;
    for (int j = 0; j < 32; ++j) x[(size_t) 64 + j] = (float) (j - 16) * 1e-8f;  // tiny scales

    const int nb = n / 32;
    device_buffer dx((size_t) n * sizeof(float));
    CK(cudaMemcpy(dx.p, x.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    device_buffer dold((size_t) nb * sizeof(fnx::q8_1_block));
    fnx::q8_1_quantize((const float *) dx.p, (fnx::q8_1_block *) dold.p, n);
    CK(cudaGetLastError(), "q8_1_quantize");

    device_buffer dpk((size_t) nb * 36);
    fnx::q8_pack_1_view pv{(int8_t *) dpk.p, (float *) ((uint8_t *) dpk.p + (size_t) nb * 32)};
    fnx::q8_pack_1_quantize((const float *) dx.p, pv, n);
    CK(cudaGetLastError(), "q8_pack_1_quantize");

    std::vector<fnx::q8_1_block> old_((size_t) nb);
    CK(cudaMemcpy(old_.data(), dold.p, (size_t) nb * sizeof(fnx::q8_1_block), cudaMemcpyDeviceToHost), "D2H old");
    std::vector<int8_t> nqs((size_t) nb * 32);
    std::vector<float> nd_((size_t) nb);
    CK(cudaMemcpy(nqs.data(), pv.qs, (size_t) nb * 32, cudaMemcpyDeviceToHost), "D2H pqs");
    CK(cudaMemcpy(nd_.data(), pv.d, (size_t) nb * 4, cudaMemcpyDeviceToHost), "D2H pd");

    for (int b = 0; b < nb; ++b) {
        if (std::memcmp(nqs.data() + (size_t) b * 32, old_[(size_t) b].qs, 32) != 0) {
            fail("planar quantize int8 differs at block", b);
            break;
        }
        if (fbits(nd_[(size_t) b]) != fbits(old_[(size_t) b].d)) {
            fail("planar quantize scale differs at block", b);
            break;
        }
    }
    std::printf("quantize: planar layout bit-identical to q8_1_quantize (%d blocks)\n", nb);
}

// ---------------------------------------------------------------- shared test matrix
struct test_matrix {
    int n_out = 0, n_in = 0;
    int nb = 0;
    device_buffer wq8;
    device_buffer wpack;
    fnx::q8_pack_view pv{nullptr, nullptr};
    device_buffer dx;
    device_buffer dxq;
    device_buffer dxp;
    fnx::q8_pack_1_view xpv{nullptr, nullptr};
    device_buffer y_base, y_pack, y_pack_p1;
    std::vector<fnx::q8_0_block> host_blocks;

    test_matrix(int no, int ni, uint32_t seed) : n_out(no), n_in(ni), nb(ni / 32),
        wq8((size_t) no * nb * 34), wpack(fnx::q8_pack_bytes((int64_t) no * nb)),
        dx((size_t) ni * 4), dxq((size_t) nb * sizeof(fnx::q8_1_block)), dxp((size_t) nb * 36),
        y_base((size_t) no * 4), y_pack((size_t) no * 4), y_pack_p1((size_t) no * 4) {
        pv = fnx::q8_pack_carve(wpack.p, (int64_t) no * nb);
        xpv.qs = (int8_t *) dxp.p;
        xpv.d = (float *) ((uint8_t *) dxp.p + (size_t) nb * 32);

        // Weight blocks: f16 scales in a realistic range, random int8 payload.
        std::mt19937 rng(seed);
        std::normal_distribution<float> sc(0.0f, 0.02f);
        host_blocks.resize((size_t) no * nb);
        for (size_t i = 0; i < host_blocks.size(); ++i) {
            float s = sc(rng);
            if (std::fabs(s) < 1e-7f) s = 1e-7f;
            uint16_t h;
            __half hh = __float2half(s);
            std::memcpy(&h, &hh, 2);
            host_blocks[i].d = h;
            for (int j = 0; j < 32; ++j) host_blocks[i].qs[j] = (int8_t) (int) (rng() % 255) - 127;
        }
        CK(cudaMemcpy(wq8.p, host_blocks.data(), host_blocks.size() * 34, cudaMemcpyHostToDevice), "H2D w");
        fnx::q8_pack((const fnx::q8_0_block *) wq8.p, pv, (int64_t) no * nb);
        CK(cudaGetLastError(), "q8_pack");

        // Activations: quantize once, both layouts.
        std::vector<float> x((size_t) ni);
        std::normal_distribution<float> xd_(0.0f, 1.0f);
        for (int i = 0; i < ni; ++i) x[(size_t) i] = xd_(rng);
        CK(cudaMemcpy(dx.p, x.data(), (size_t) ni * 4, cudaMemcpyHostToDevice), "H2D x");
        fnx::q8_1_quantize((const float *) dx.p, (fnx::q8_1_block *) dxq.p, ni);
        fnx::q8_pack_1_quantize((const float *) dx.p, xpv, ni);
        CK(cudaGetLastError(), "quantize");
    }
};

// ---------------------------------------------------------------- 3. matvec exactness
void test_matvec_exact(int n_out, int n_in) {
    test_matrix m(n_out, n_in, 7u + (uint32_t) n_in);
    fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) m.wq8.p, (fnx::q8_1_block *) m.dxq.p,
                          (float *) m.y_base.p, n_out, n_in);
    fnx::q8_pack_matvec_dp4a(m.pv, (const fnx::q8_1_block *) m.dxq.p, (float *) m.y_pack.p, n_out,
                            n_in);
    fnx::q8_pack_matvec_dp4a_p1(m.pv, m.xpv, (float *) m.y_pack_p1.p, n_out, n_in);
    CK(cudaGetLastError(), "matvec launches");

    std::vector<float> a((size_t) n_out), b((size_t) n_out), c((size_t) n_out);
    CK(cudaMemcpy(a.data(), m.y_base.p, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "D2H base");
    CK(cudaMemcpy(b.data(), m.y_pack.p, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "D2H pack");
    CK(cudaMemcpy(c.data(), m.y_pack_p1.p, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "D2H p1");

    double max_b = 0.0, max_c = 0.0;
    int64_t nz_b = 0, nz_c = 0;
    for (int r = 0; r < n_out; ++r) {
        const double db = std::fabs((double) b[(size_t) r] - (double) a[(size_t) r]);
        const double dc = std::fabs((double) c[(size_t) r] - (double) a[(size_t) r]);
        if (fbits(b[(size_t) r]) != fbits(a[(size_t) r])) ++nz_b;
        if (fbits(c[(size_t) r]) != fbits(a[(size_t) r])) ++nz_c;
        max_b = std::fmax(max_b, db);
        max_c = std::fmax(max_c, dc);
    }
    std::printf("exactness %dx%d: max |packed - 34B| = %.17g (%lld/%d rows differ), "
                "max |packed_p1 - 34B| = %.17g (%lld/%d)\n",
                n_out, n_in, max_b, (long long) nz_b, n_out, max_c, (long long) nz_c, n_out);
    if (nz_b != 0) fail("packed matvec not bit-identical to 34-byte kernel", (double) nz_b);
    if (nz_c != 0) fail("packed p1 matvec not bit-identical to 34-byte kernel", (double) nz_c);
}

// ---------------------------------------------------------------- 4. timing
float time_kernel(const std::function<void()> & fn, int reps) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / (float) reps;
}

void test_timing(int n_out, int n_in) {
    test_matrix m(n_out, n_in, 21u);
    const int64_t wbytes = (int64_t) n_out * (n_in / 32) * 34;
    const int64_t wbytes_p = (int64_t) fnx::q8_pack_bytes((int64_t) n_out * (n_in / 32));

    struct variant {
        const char * name;
        std::function<void()> run;
        int64_t bytes;
    };
    std::vector<variant> vs{
        {"q8_0 34B dp4a", [&] {
             fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) m.wq8.p, (fnx::q8_1_block *) m.dxq.p,
                                   (float *) m.y_base.p, n_out, n_in);
         }, wbytes},
        {"packed 32+4   ", [&] {
             fnx::q8_pack_matvec_dp4a(m.pv, (const fnx::q8_1_block *) m.dxq.p,
                                      (float *) m.y_pack.p, n_out, n_in);
         }, wbytes_p},
        {"packed 32+4 p1", [&] {
             fnx::q8_pack_matvec_dp4a_p1(m.pv, m.xpv, (float *) m.y_pack_p1.p, n_out, n_in);
         }, wbytes_p},
    };

    const int reps = n_in >= 8192 ? 20 : 100;
    const int rounds = 9;
    std::vector<float> best(vs.size(), 1e30f);
    for (auto & v : vs) time_kernel(v.run, 3);  // warm up
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < vs.size(); ++i) {
            best[i] = std::fmin(best[i], time_kernel(vs[i].run, reps));
        }
    }
    CK(cudaGetLastError(), "timing launch");
    std::printf("timing %dx%d (min of %d, %d reps/round, GPU0):\n", n_out, n_in, rounds, reps);
    for (size_t i = 0; i < vs.size(); ++i) {
        const double us = best[i] * 1000.0;
        const double gbs = (double) vs[i].bytes / (best[i] * 1e-3) / 1e9;
        std::printf("  %s  %8.2f us  %7.1f GB/s  (%.2fx vs 34B)\n", vs[i].name, us, gbs,
                    best[0] / best[i]);
    }
}

// One-pass repack cost: read the 34-byte weights, write the 32+4 planes. A plain D2D copy of the
// same source is timed alongside as the bandwidth reference for this GPU.
void test_pack_cost(int n_out, int n_in) {
    const int64_t nblocks = (int64_t) n_out * (n_in / 32);
    device_buffer src((size_t) nblocks * 34), dst(fnx::q8_pack_bytes(nblocks));
    device_buffer cp((size_t) nblocks * 34);
    const fnx::q8_pack_view v = fnx::q8_pack_carve(dst.p, nblocks);
    auto run = [&] { fnx::q8_pack((const fnx::q8_0_block *) src.p, v, nblocks); };
    auto copy = [&] {
        CK(cudaMemcpyAsync(cp.p, src.p, (size_t) nblocks * 34, cudaMemcpyDeviceToDevice), "D2D");
    };
    run();
    copy();
    CK(cudaGetLastError(), "pack warmup");
    const int reps = 30, rounds = 9;
    float best = 1e30f, best_cp = 1e30f;
    for (int r = 0; r < rounds; ++r) {
        best = std::fmin(best, time_kernel(run, reps));
        best_cp = std::fmin(best_cp, time_kernel(copy, reps));
    }
    const double cp_gbs = 2.0 * (double) (nblocks * 34) / (best_cp * 1e-3) / 1e9;
    std::printf("D2D copy same src: %.2f ms, %.1f GB/s (r+w) reference\n", best_cp, cp_gbs);
    const double traffic = (double) (nblocks * 34 + fnx::q8_pack_bytes(nblocks));
    const double gbs = traffic / (best * 1e-3) / 1e9;
    std::printf("repack %dx%d: %lld blocks in %.2f ms, %.1f GB/s (%lld read + %zu written)\n",
                n_out, n_in, (long long) nblocks, best, gbs, (long long) (nblocks * 34),
                fnx::q8_pack_bytes(nblocks));
    // Per-card loader cost: one pass over 1.06 GB of q8_0 weights.
    const double gb = 1.06;
    const double ms = gb / gbs * 1000.0;
    std::printf("  -> one pass over 1.06 GB/card: %.1f ms/card at that throughput\n", ms);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0), "device props");
    std::printf("device 0: %s, %.1f GB, %.0f GB/s peak\n", prop.name,
                prop.totalGlobalMem / 1e9, 2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8) / 1e9);

    test_repack_all_scales();
    test_quantize_matches();
    test_matvec_exact(64, 96);
    test_matvec_exact(3072, 3072);
    test_matvec_exact(3072, 12288);

    test_timing(3072, 3072);
    test_timing(3072, 12288);
    test_pack_cost(3072, 12288);
    test_pack_cost(3072, 49152);

    if (g_failures == 0) {
        std::printf("ALL PASS\n");
    } else {
        std::printf("%d FAILURES\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
