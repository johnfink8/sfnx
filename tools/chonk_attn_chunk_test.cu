// Bit identity and speed of src/chonk_attn_chunk.cuh against the per-row launches it replaces.
//
// The contract: for a chunk of T rows, one chonk_attn_chunk call must produce, float for float, the same
// outputs as T single-row calls -- chonk_attn_mma for a row below CHONK_ATTN_MAXPOS (dense causal) and
// chonk_attn_gather_mma for a row at or above it (the indexer's kept columns by id).  Every output float of
// every width T = 1..64 is compared, over the dense positions 1900..1980 and the boundary positions
// 2045..2051 (where a chunk's first rows are still dense and the rest are gather rows).
//
// Speed is the same pair of calls at T = 16 and 64 with cache strides of 512, 2048 and 4096 positions, the
// per-row loop (2 T launches) against the chunk call (2 launches).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_chunk_test.cu -o /tmp/chonk_attn_chunk_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_attn_chunk_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_chunk.cuh"
#include "../src/chonk_dsa.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;
constexpr int ROW = HEADS * HD;
constexpr int MAXT = 64;
constexpr int TOPK = fnx::CHONK_DSA_TOPK;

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
    size_t bytes = 0;
    explicit device_buffer(size_t n) : bytes(n) { check_cuda(cudaMalloc(&p, n), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

uint16_t to_h(float x) {
    return __half_raw(__float2half_rn(x)).x;
}

// The cache and the queries a case reads, on the device at a given stride.  The cache is filled for every
// position (a production cache holds each appended position and leaves the tail of the allocation alone; the
// rows a case reads are all below its own end, so filling the whole stride changes nothing the kernels see).
struct fixture {
    int max_pos;
    std::vector<uint16_t> kc, vc;   // [HD][max_pos]
    std::vector<float> q;           // [MAXT][ROW]
    device_buffer dq, dk, dv, dids, dout;
    device_buffer dws_chunk, dws_row;   // chunk splits vs the per-row calls' splits

    explicit fixture(int mp)
            : max_pos(mp),
              kc((size_t) HD * mp),
              vc((size_t) HD * mp),
              q((size_t) MAXT * ROW),
              dq((size_t) MAXT * ROW * sizeof(float)),
              dk((size_t) HD * mp * sizeof(uint16_t)),
              dv((size_t) HD * mp * sizeof(uint16_t)),
              dids((size_t) MAXT * TOPK * sizeof(int)),
              dout((size_t) MAXT * ROW * sizeof(float)),
              dws_chunk(fnx::chonk_attn_chunk_workspace(MAXT, fnx::ATTN_MMA_MAXSPLIT) * sizeof(float)),
              dws_row(fnx::chonk_attn_mma_workspace(1, fnx::ATTN_MMA_MAXSPLIT) * sizeof(float)) {
        std::mt19937 rng(1234u + (unsigned) mp);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = to_h(nd(rng) * 0.5f);
            vc[i] = to_h(nd(rng) * 0.5f);
        }
        for (float & x : q) x = nd(rng) * 0.5f;
        check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
        check_cuda(cudaMemcpy(dk.p, kc.data(), kc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D kc");
        check_cuda(cudaMemcpy(dv.p, vc.data(), vc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D vc");
        check_cuda(cudaMemset(dids.p, 0, dids.bytes), "ids zero");
    }
};

// One row's kept columns in ascending order: n_ids equally spaced positions of [0, pos], so the ids reach
// across the whole cache (the gather staging is what the ordering and the spread exercise).  offset keeps
// the rows of a chunk from all reading the same sectors.
void make_ids(int * dst, int n_ids, int pos, int offset) {
    const int span = pos + 1;
    const int base = span > n_ids ? (offset * 37) % (span / n_ids) : 0;
    for (int j = 0; j < n_ids; ++j) {
        dst[j] = (int) (((long long) base + (long long) j * span) / n_ids);
        if (dst[j] > pos) dst[j] = pos;
    }
}

// Every output float compared bit for bit; returns the number of differing floats, and their worst |d|.
int compare_bits(const std::vector<float> & a, const std::vector<float> & b, float & max_abs) {
    int ndiff = 0;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], sizeof ua);
        std::memcpy(&ub, &b[i], sizeof ub);
        if (ua != ub) {
            ++ndiff;
            max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        }
    }
    return ndiff;
}

// Runs a case both ways: T single-row calls (the reference) and one chunk call, then compares every float.
// n_dense rows are dense causal; rows [n_dense, T) are gather rows with n_ids kept columns each.
void check_case(fixture & f, int T, int pos0, int n_dense, int n_ids) {
    const size_t rowf = (size_t) ROW;
    std::vector<int> ids((size_t) T * TOPK, 0);
    for (int tok = n_dense; tok < T; ++tok) make_ids(ids.data() + (size_t) tok * TOPK, n_ids, pos0 + tok, tok);
    if (n_dense < T) {
        check_cuda(cudaMemcpy(f.dids.p, ids.data(), (size_t) T * TOPK * sizeof(int), cudaMemcpyHostToDevice),
                   "H2D ids");
    }
    const int * d_ids = n_dense < T ? reinterpret_cast<const int *>(f.dids.p) : nullptr;

    std::vector<float> ref((size_t) T * ROW), got((size_t) T * ROW);
    for (int tok = 0; tok < T; ++tok) {
        float * out = reinterpret_cast<float *>(f.dout.p) + (size_t) tok * ROW;
        if (tok < n_dense) {
            fnx::chonk_attn_mma(reinterpret_cast<const float *>(f.dq.p) + (size_t) tok * rowf,
                                reinterpret_cast<const __half *>(f.dk.p), reinterpret_cast<const __half *>(f.dv.p),
                                pos0 + tok, pos0 + tok + 1, f.max_pos, 1, out,
                                reinterpret_cast<float *>(f.dws_row.p));
        } else {
            fnx::chonk_attn_gather_mma(reinterpret_cast<const float *>(f.dq.p) + (size_t) tok * rowf,
                                       reinterpret_cast<const __half *>(f.dk.p),
                                       reinterpret_cast<const __half *>(f.dv.p), f.max_pos,
                                       reinterpret_cast<const int *>(f.dids.p) + (size_t) tok * TOPK, n_ids, out,
                                       reinterpret_cast<float *>(f.dws_row.p));
        }
    }
    check_cuda(cudaGetLastError(), "reference launches");
    check_cuda(cudaDeviceSynchronize(), "reference sync");
    check_cuda(cudaMemcpy(ref.data(), f.dout.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref");

    fnx::chonk_attn_chunk(reinterpret_cast<const float *>(f.dq.p), reinterpret_cast<const __half *>(f.dk.p),
                          reinterpret_cast<const __half *>(f.dv.p), pos0, n_dense > 0 ? pos0 + n_dense : 0,
                          f.max_pos, T, n_dense, d_ids, n_ids, reinterpret_cast<float *>(f.dout.p),
                          reinterpret_cast<float *>(f.dws_chunk.p));
    check_cuda(cudaGetLastError(), "chunk launch");
    check_cuda(cudaDeviceSynchronize(), "chunk sync");
    check_cuda(cudaMemcpy(got.data(), f.dout.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H chunk");

    float max_abs = 0.0f;
    const int ndiff = compare_bits(ref, got, max_abs);
    if (ndiff != 0) {
        fail(("bit identity T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " n_dense=" +
              std::to_string(n_dense) + " n_ids=" + std::to_string(n_ids) + ": " + std::to_string(ndiff) +
              " of " + std::to_string(ref.size()) + " floats differ, max |d| " + std::to_string(max_abs))
                     .c_str());
    }
}

double bench_ms(fixture & f, int T, int pos0, int n_dense, int n_ids, int iters, bool chunk) {
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event a");
    check_cuda(cudaEventCreate(&b), "event b");
    const int * d_ids = n_dense < T ? reinterpret_cast<const int *>(f.dids.p) : nullptr;
    auto run = [&]() {
        if (chunk) {
            fnx::chonk_attn_chunk(reinterpret_cast<const float *>(f.dq.p), reinterpret_cast<const __half *>(f.dk.p),
                                  reinterpret_cast<const __half *>(f.dv.p), pos0, n_dense > 0 ? pos0 + n_dense : 0,
                                  f.max_pos, T, n_dense, d_ids, n_ids, reinterpret_cast<float *>(f.dout.p),
                                  reinterpret_cast<float *>(f.dws_chunk.p));
        } else {
            for (int tok = 0; tok < T; ++tok) {
                float * out = reinterpret_cast<float *>(f.dout.p) + (size_t) tok * ROW;
                if (tok < n_dense) {
                    fnx::chonk_attn_mma(reinterpret_cast<const float *>(f.dq.p) + (size_t) tok * ROW,
                                        reinterpret_cast<const __half *>(f.dk.p),
                                        reinterpret_cast<const __half *>(f.dv.p), pos0 + tok, pos0 + tok + 1,
                                        f.max_pos, 1, out, reinterpret_cast<float *>(f.dws_row.p));
                } else {
                    fnx::chonk_attn_gather_mma(reinterpret_cast<const float *>(f.dq.p) + (size_t) tok * ROW,
                                               reinterpret_cast<const __half *>(f.dk.p),
                                               reinterpret_cast<const __half *>(f.dv.p), f.max_pos,
                                               reinterpret_cast<const int *>(f.dids.p) + (size_t) tok * TOPK,
                                               n_ids, out, reinterpret_cast<float *>(f.dws_row.p));
                }
            }
        }
    };
    for (int i = 0; i < 5; ++i) run();
    check_cuda(cudaDeviceSynchronize(), "warmup");
    check_cuda(cudaEventRecord(a), "record a");
    for (int i = 0; i < iters; ++i) run();
    check_cuda(cudaEventRecord(b), "record b");
    check_cuda(cudaEventSynchronize(b), "event sync");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
    check_cuda(cudaGetLastError(), "bench launches");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double) ms / iters;
}

// Sets the gather rows' ids for a timing case (all rows' kept columns inside the chunk's last position).
void prime_timing_ids(fixture & f, int T, int pos0, int n_dense, int n_ids) {
    if (n_dense == T) return;
    std::vector<int> ids((size_t) T * TOPK, 0);
    for (int tok = n_dense; tok < T; ++tok) make_ids(ids.data() + (size_t) tok * TOPK, n_ids, pos0 + tok, tok);
    check_cuda(cudaMemcpy(f.dids.p, ids.data(), (size_t) T * TOPK * sizeof(int), cudaMemcpyHostToDevice),
               "H2D ids timing");
}

void time_case(fixture & f, const char * label, int T, int pos0, int n_dense, int n_ids, int iters) {
    prime_timing_ids(f, T, pos0, n_dense, n_ids);
    const double old_us = bench_ms(f, T, pos0, n_dense, n_ids, iters, false) * 1e3;
    const double new_us = bench_ms(f, T, pos0, n_dense, n_ids, iters, true) * 1e3;
    std::printf("  %-28s T=%2d: per-row %8.2f us | chunk %8.2f us | %5.2fx\n", label, T, old_us, new_us,
                new_us > 0.0 ? old_us / new_us : 0.0);
}


// The fast per-card head-slice kernel against the 16-head chunk kernel on production-width calls: T = 64/1024/2418
// dense, gather and the mixed prompt chunk.  Exact mode (hp=false) must match every float of the owned head slice;
// the hi/lo-packed gather mode (hp=true) is the CHONK_ATTN_MMA_FAST gate and is reported by max |d|.
void check_big_case(int max_pos, int T, int pos0, int n_dense, int n_ids, int head0, int nhead, bool hp,
                    bool exact, const char * label) {
    const size_t rowf = (size_t) ROW;
    std::mt19937 rng(4321u + (unsigned) (T * 31 + pos0));
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> kc((size_t) HD * max_pos), vc((size_t) HD * max_pos);
    std::vector<float> q((size_t) T * rowf);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = to_h(nd(rng) * 0.5f);
        vc[i] = to_h(nd(rng) * 0.5f);
    }
    for (float & x : q) x = nd(rng) * 0.5f;
    std::vector<int> ids((size_t) T * TOPK, 0);
    for (int t = n_dense; t < T; ++t) make_ids(ids.data() + (size_t) t * TOPK, n_ids, pos0 + t, t);
    device_buffer dq(q.size() * sizeof(float)), dk(kc.size() * sizeof(uint16_t)), dv(vc.size() * sizeof(uint16_t));
    device_buffer dids(ids.size() * sizeof(int)), dref((size_t) T * rowf * sizeof(float)), dout((size_t) T * rowf * sizeof(float));
    device_buffer dws(std::max(fnx::chonk_attn_mma_workspace(T, fnx::ATTN_MMA_MAXSPLIT),
                               fnx::chonk_attn_chunk_heads_workspace(T, fnx::ATTN_MMA_MAXSPLIT, 16)) * sizeof(float));
    check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "big q");
    check_cuda(cudaMemcpy(dk.p, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "big kc");
    check_cuda(cudaMemcpy(dv.p, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "big vc");
    check_cuda(cudaMemcpy(dids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "big ids");
    check_cuda(cudaMemset(dref.p, 0, dref.bytes), "big ref zero");
    check_cuda(cudaMemset(dout.p, 0, dout.bytes), "big out zero");
    fnx::chonk_attn_chunk(reinterpret_cast<const float *>(dq.p), reinterpret_cast<const __half *>(dk.p),
                          reinterpret_cast<const __half *>(dv.p), pos0, n_dense > 0 ? pos0 + n_dense : 0, max_pos, T,
                          n_dense, n_dense < T ? reinterpret_cast<const int *>(dids.p) : nullptr, n_ids,
                          reinterpret_cast<float *>(dref.p), reinterpret_cast<float *>(dws.p));
    check_cuda(cudaDeviceSynchronize(), "big ref sync");
    check_cuda(cudaGetLastError(), "big ref err");
    fnx::chonk_attn_chunk_heads_mode(reinterpret_cast<const float *>(dq.p), ROW, head0,
                                     reinterpret_cast<const __half *>(dk.p), reinterpret_cast<const __half *>(dv.p),
                                     pos0, n_dense > 0 ? pos0 + n_dense : 0, max_pos, T, n_dense,
                                     n_dense < T ? reinterpret_cast<const int *>(dids.p) : nullptr, n_ids, nhead,
                                     reinterpret_cast<float *>(dout.p), ROW, reinterpret_cast<float *>(dws.p), hp);
    check_cuda(cudaDeviceSynchronize(), "big new sync");
    check_cuda(cudaGetLastError(), "big new err");
    std::vector<float> ref((size_t) T * rowf), out((size_t) T * rowf);
    check_cuda(cudaMemcpy(ref.data(), dref.p, ref.size() * 4, cudaMemcpyDeviceToHost), "big ref d2h");
    check_cuda(cudaMemcpy(out.data(), dout.p, out.size() * 4, cudaMemcpyDeviceToHost), "big out d2h");
    std::vector<float> a((size_t) T * nhead * HD), b((size_t) T * nhead * HD);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < nhead; ++h)
            for (int d = 0; d < HD; ++d) {
                a[(size_t) (t * nhead + h) * HD + d] = ref[(size_t) t * rowf + (size_t) (head0 + h) * HD + d];
                b[(size_t) (t * nhead + h) * HD + d] = out[(size_t) t * rowf + (size_t) (head0 + h) * HD + d];
            }
    float max_abs = 0.0f;
    const int ndiff = compare_bits(a, b, max_abs);
    std::printf("  big %-24s T=%4d pos0=%4d nd=%4d ni=%4d h0=%d nh=%d hp=%d: %d diffs max |d| %g\n", label, T, pos0,
                n_dense, n_ids, head0, nhead, (int) hp, ndiff, max_abs);
    if (exact && ndiff != 0) {
        char msg[256];
        std::snprintf(msg, sizeof msg, "big bit identity %s T=%d: %d diffs max %g", label, T, ndiff, max_abs);
        fail(msg);
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    check_cuda(fnx::chonk_attn_chunk_init(), "chunk smem opt-in");
    check_cuda(fnx::chonk_attn_mma_init(), "dense smem opt-in");

    std::printf("chonk_attn_chunk: one grid against T single-row launches\n");

    // Bit identity, every width: dense positions inside the dense cap, then the boundary positions where the
    // chunk's first rows are dense and the rest are gather rows.
    {
        fixture f(4096);
        int checked = 0;
        for (int pos0 : {1900, 1920, 1936, 1980}) {
            for (int T = 1; T <= MAXT; ++T) {
                check_case(f, T, pos0, T, 0);
                ++checked;
            }
        }
        for (int pos0 : {2032, 2045, 2046, 2047, 2048, 2049, 2050, 2051}) {
            for (int T = 1; T <= MAXT; ++T) {
                const int n_dense = std::max(0, std::min(T, MAXPOS - pos0));
                check_case(f, T, pos0, n_dense, n_dense < T ? TOPK : 0);
                ++checked;
            }
        }
        std::printf("bit identity: %d cases, %s\n", checked,
                    g_failures == 0 ? "every output float equal" : "FAILURES above");
    }


    // Real-shape contract: T = 64/1024/2418, dense / kept-column / the prompt's mixed chunk, both cards' head
    // slices.  Exact mode must match the 16-head kernel bit for bit; the packed gather mode reports max |d|.
    std::printf("real shapes: fast 8-head kernel vs the 16-head chunk kernel\n");
    {
        check_big_case(4096, 64, 1900, 64, 0, 0, 8, false, true, "dense64");
        check_big_case(4096, 64, 1900, 64, 0, 8, 8, true, true, "dense64-h8");   // dense ignores hp
        check_big_case(4096, 64, 2048, 0, TOPK, 0, 8, false, true, "gather64");
        check_big_case(4096, 64, 2048, 0, TOPK, 8, 8, false, true, "gather64-h8");
        check_big_case(4096, 64, 2048, 0, TOPK, 8, 8, true, false, "gather64-hp");
        check_big_case(4096, 1024, 0, 1024, 0, 0, 8, false, true, "dense1024-a");
        check_big_case(4096, 1024, 1024, 1024, 0, 8, 8, false, true, "dense1024-b");
        check_big_case(4096, 1024, 2048, 0, TOPK, 0, 8, false, true, "gather1024");
        check_big_case(4096, 1024, 2048, 0, TOPK, 8, 8, true, false, "gather1024-hp");
        check_big_case(4096, 2418, 0, 2048, TOPK, 0, 8, false, true, "mixed2418-a");
        check_big_case(4096, 2418, 0, 2048, TOPK, 8, 8, false, true, "mixed2418-b");
        check_big_case(4096, 2418, 0, 2048, TOPK, 8, 8, true, false, "mixed2418-hp");
        check_big_case(4096, 2418, 0, 2048, TOPK, 0, 16, false, true, "mixed2418-16h");
    }

    // Speed: the per-row loop against the chunk call, at the three cache strides.
    {
        fixture f512(512), f2048(2048), f4096(4096);
        std::printf("speed (us per call, %s):\n", "per-row = T chonk_attn_mma/gather + folds");
        for (int T : {16, 64}) {
            time_case(f512, "dense 512", T, 512 - T, T, 0, 200);
            time_case(f2048, "dense 2048", T, 2048 - T, T, 0, 60);
            time_case(f4096, "gather 4096/2048 kept", T, 2048, 0, TOPK, 40);
            time_case(f4096, "mixed 4096 @2048-T/2", T, 2048 - T / 2, T / 2, TOPK, 40);
        }
    }

    if (g_failures != 0) {
        std::printf("FAILED: %d case(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
