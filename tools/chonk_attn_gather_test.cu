// Exactness and speed of src/chonk_attn_gather_fused.cuh -- the DSA attention that reads the kept K/V
// rows out of the paged cache by id -- against the two-kernel path it replaces: chonk_attn_gather into a
// compact [dim][2048] cache, then chonk_attn_mma_compact over it.  The bar is bit identity (the fused
// kernel must print max abs 0), because it runs chonk_attn_mma.cuh's own staging, softmax, PV and fold
// math on the same values.
//
// The inputs are production-shaped: a full [dim][max_pos] f16 cache written at every position the way
// chonk_attn_append writes it, and the ids the library's own indexer path selects -- keys derived from
// the cache's K rows through a projection plus LayerNorm, scores through chonk_dsa_scores, kept columns
// through chonk_dsa_topk_fast -- so the kept set is 2048 ascending positions, dense at 2050 and a
// quarter of the cache at 8192, which is exactly where chonk_attn_gather's 32-byte sectors hurt.
//
// Bytes are the sector model: a dim row costs one 32-byte sector per distinct 16-position group holding a
// kept id, and the compact path additionally writes its compact cache and reads it back.  Reported per
// attention layer (the K and V cache together).
//
// Build: /usr/local/cuda/bin/nvcc -O3 --use_fast_math -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_gather_test.cu -o /tmp/chonk_attn_gather_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_attn_gather_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_gather_fused.cuh"
#include "../src/chonk_attn_mma.cuh"
#include "../src/chonk_dsa.cuh"
#include "../src/chonk_dsa_topk_fast.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;
constexpr int KEYD = fnx::CHONK_DSA_KEYDIM;
constexpr int QH = fnx::CHONK_DSA_QHEADS;
constexpr int NVEC = 8192;   // the cache the DSA branch runs over, and the widest case below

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

float from_h(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

// The affine LayerNorm of the indexer key path, as src/chonk_dsa.cuh's ln_kernel rounds it.
void ln128(const std::vector<float> & x, const std::vector<float> & gamma, const std::vector<float> & beta,
           std::vector<float> & y) {
    double s = 0.0;
    for (int i = 0; i < KEYD; ++i) s += (double) x[(size_t) i];
    const float mean = (float) (s / (double) KEYD);
    double v2 = 0.0;
    for (int i = 0; i < KEYD; ++i) {
        const double d = (double) x[(size_t) i] - (double) mean;
        v2 += d * d;
    }
    const float var = (float) (v2 / (double) KEYD);
    const float scale = 1.0f / std::sqrt(var + fnx::CHONK_DSA_EPS);
    y.resize((size_t) KEYD);
    for (int i = 0; i < KEYD; ++i) {
        const float t = (x[(size_t) i] - mean) * scale;
        y[(size_t) i] = t * gamma[(size_t) i] + beta[(size_t) i];
    }
}

// One production-shaped case: an f16 K/V cache of max_pos rows written at nvalid positions, the indexer
// keys and query over it, and the ids chonk_dsa_topk_fast keeps.
struct case_data {
    int max_pos = 0, nvalid = 0, n_kept = 0;
    std::vector<uint16_t> kc, vc;      // [dim][max_pos]
    std::vector<float> idx_kc;         // [nvalid][128]
    std::vector<float> q_idx, w_idx;   // [4][128], [4]
    std::vector<int> ids;
};

void build_case(case_data & c, int max_pos, int nvalid, unsigned seed) {
    c.max_pos = max_pos;
    c.nvalid = nvalid;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    c.kc.assign(fnx::chonk_attn_cache_elems(max_pos), 0);
    c.vc.assign(fnx::chonk_attn_cache_elems(max_pos), 0);
    for (int p = 0; p < nvalid; ++p) {
        for (int d = 0; d < HD; ++d) {
            c.kc[(size_t) d * max_pos + p] = to_h(nd(rng));
            c.vc[(size_t) d * max_pos + p] = to_h(nd(rng));
        }
    }

    // indexer key cache: LN_128(Wk * k_row) for the cache's own K row, the shape of chonk_dsa_key
    std::vector<float> wk((size_t) KEYD * HD);
    for (auto & x : wk) x = nd(rng) * (1.0f / std::sqrt((float) HD));
    std::vector<float> gamma((size_t) KEYD, 1.0f), beta((size_t) KEYD, 0.0f);
    for (auto & x : gamma) x = 1.0f + 0.05f * nd(rng);
    c.idx_kc.assign((size_t) nvalid * KEYD, 0.0f);
    std::vector<float> row((size_t) HD), proj((size_t) KEYD);
    for (int p = 0; p < nvalid; ++p) {
        for (int d = 0; d < HD; ++d) row[(size_t) d] = from_h(c.kc[(size_t) d * max_pos + p]);
        for (int j = 0; j < KEYD; ++j) {
            const float * w = wk.data() + (size_t) j * HD;
            float acc = 0.0f;
            for (int d = 0; d < HD; ++d) acc = std::fma(w[d], row[(size_t) d], acc);
            proj[(size_t) j] = acc;
        }
        std::vector<float> y;
        ln128(proj, gamma, beta, y);
        std::memcpy(c.idx_kc.data() + (size_t) p * KEYD, y.data(), (size_t) KEYD * sizeof(float));
    }

    c.q_idx.resize((size_t) QH * KEYD);
    for (auto & x : c.q_idx) x = nd(rng);
    c.w_idx.resize(QH);
    for (auto & x : c.w_idx) x = nd(rng);
}

void run_case(const char * name, int max_pos, int nvalid, unsigned seed) {
    case_data c;
    build_case(c, max_pos, nvalid, seed);

    const size_t cache_bytes = c.kc.size() * sizeof(uint16_t);
    const size_t id_bytes = (size_t) std::max(nvalid, MAXPOS) * sizeof(int);
    device_buffer dk(cache_bytes), dv(cache_bytes), dq((size_t) HEADS * HD * sizeof(float)),
            dgk(cache_bytes), dgv(cache_bytes), didx(c.idx_kc.size() * sizeof(float)),
            dqidx(c.q_idx.size() * sizeof(float)), dwidx(c.w_idx.size() * sizeof(float)),
            dscore((size_t) nvalid * sizeof(float)), dmask((size_t) nvalid * sizeof(float)),
            dids((size_t) std::max(nvalid, MAXPOS) * sizeof(int)), dnkept(sizeof(int)),
            dtk((size_t) fnx::chonk_dsa_topk_fast_workspace_ints(nvalid) * sizeof(int)),
            dout_a((size_t) HEADS * HD * sizeof(float)), dout_b((size_t) HEADS * HD * sizeof(float)),
            dout_ref((size_t) HEADS * HD * sizeof(float));
    const int nsplit = fnx::chonk_attn_gather_mma_splits(MAXPOS);
    device_buffer dws_a(fnx::chonk_attn_mma_workspace(1, nsplit) + 1),
            dws_b(fnx::chonk_attn_gather_mma_workspace(1, nsplit) + 1);

    std::mt19937 rng(seed ^ 0x9e3779b9u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) HEADS * HD);
    for (auto & x : q) x = nd(rng);

    check_cuda(cudaMemcpy(dk.p, c.kc.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D kc");
    check_cuda(cudaMemcpy(dv.p, c.vc.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D vc");
    check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(didx.p, c.idx_kc.data(), c.idx_kc.size() * sizeof(float), cudaMemcpyHostToDevice),
               "H2D idx_kc");
    check_cuda(cudaMemcpy(dqidx.p, c.q_idx.data(), c.q_idx.size() * sizeof(float), cudaMemcpyHostToDevice),
               "H2D q_idx");
    check_cuda(cudaMemcpy(dwidx.p, c.w_idx.data(), c.w_idx.size() * sizeof(float), cudaMemcpyHostToDevice),
               "H2D w_idx");

    // The kept columns, exactly as the DSA branch gets them.
    fnx::chonk_dsa_scores((const float *) dqidx.p, (const float *) dwidx.p, (const float *) didx.p, nvalid,
                          (float *) dscore.p);
    fnx::chonk_dsa_topk_fast((const float *) dscore.p, nvalid, MAXPOS, (int *) dtk.p, (float *) dmask.p,
                             (int *) dids.p, (int *) dnkept.p);
    check_cuda(cudaGetLastError(), "indexer launches");
    check_cuda(cudaDeviceSynchronize(), "indexer sync");
    int n_kept = 0;
    check_cuda(cudaMemcpy(&n_kept, dnkept.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H n_kept");
    c.ids.assign((size_t) MAXPOS, 0);
    check_cuda(cudaMemcpy(c.ids.data(), dids.p, (size_t) n_kept * sizeof(int), cudaMemcpyDeviceToHost),
               "D2H ids");
    c.n_kept = n_kept;
    if (n_kept != MAXPOS) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: top-k kept %d of %d, expected %d", name, n_kept, nvalid, MAXPOS);
        fail(msg);
        return;
    }
    for (int i = 1; i < n_kept; ++i) {
        if (c.ids[(size_t) i] <= c.ids[(size_t) i - 1]) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: ids are not ascending at %d", name, i);
            fail(msg);
            return;
        }
    }

    // The two-kernel path: gather the kept columns, then the dense attention over the compact cache.
    fnx::chonk_attn_gather((const __half *) dk.p, (const __half *) dv.p, max_pos, (const int *) dids.p, n_kept,
                           (__half *) dgk.p, (__half *) dgv.p);
    fnx::chonk_attn_mma_compact((const float *) dq.p, (const __half *) dgk.p, (const __half *) dgv.p, n_kept,
                                (float *) dout_a.p, (float *) dws_a.p);
    check_cuda(cudaGetLastError(), "gather + mma launches");
    check_cuda(cudaDeviceSynchronize(), "gather + mma sync");

    // The fused path: the same attention, staging the cache's columns by id.
    fnx::chonk_attn_gather_mma((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, max_pos,
                               (const int *) dids.p, n_kept, (float *) dout_b.p, (float *) dws_b.p);
    check_cuda(cudaGetLastError(), "fused launch");
    check_cuda(cudaDeviceSynchronize(), "fused sync");

    // An independent implementation over the same compact cache, as a sanity check on both.
    fnx::chonk_attn((const float *) dq.p, (const __half *) dgk.p, (const __half *) dgv.p, n_kept - 1, n_kept,
                    n_kept, 1, (float *) dout_ref.p);
    check_cuda(cudaGetLastError(), "half2 launch");
    check_cuda(cudaDeviceSynchronize(), "half2 sync");

    std::vector<float> a((size_t) HEADS * HD), b((size_t) HEADS * HD), r((size_t) HEADS * HD);
    check_cuda(cudaMemcpy(a.data(), dout_a.p, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H A");
    check_cuda(cudaMemcpy(b.data(), dout_b.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H B");
    check_cuda(cudaMemcpy(r.data(), dout_ref.p, r.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref");

    double max_vs_two = 0.0, max_vs_half2 = 0.0, max_mag = 0.0;
    int64_t differing = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (a[i] != b[i]) ++differing;
        max_vs_two = std::max(max_vs_two, d);
        max_vs_half2 = std::max(max_vs_half2, std::fabs((double) b[i] - (double) r[i]));
        max_mag = std::max(max_mag, std::fabs((double) b[i]));
    }
    char label[256];
    std::snprintf(label, sizeof(label), "%s (cache %d of max_pos %d, %d kept ids, %d split%s)", name, nvalid, max_pos,
                  n_kept, nsplit, nsplit == 1 ? "" : "s");
    if (max_vs_two != 0.0) {
        char msg[448];
        std::snprintf(msg, sizeof(msg), "%s: NOT bit-identical to gather + mma: max abs %.3e, %lld of %zu differ",
                      label, max_vs_two, (long long) differing, a.size());
        fail(msg);
    } else {
        std::printf("PASS: %s: bit-identical to gather + mma (max abs 0, %zu elements; max |out| %.4f, vs the "
                    "half2 kernel %.1e)\n",
                    label, a.size(), max_mag, max_vs_half2);
    }

    // The owned-head range API: exact path bit-identical to the 16-head fused kernel for the owned heads, leaving
    // the other card's heads untouched.
    {
        device_buffer dout_h((size_t) HEADS * HD * sizeof(float)),
                dws_h(fnx::chonk_attn_gather_mma_workspace(1, nsplit) + 1);
        std::vector<float> h((size_t) HEADS * HD);
        for (int h0 : {0, 8}) {
            check_cuda(cudaMemset(dout_h.p, 0, h.size() * sizeof(float)), "zero range out");
            fnx::chonk_attn_gather_mma_heads((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p,
                                             max_pos, (const int *) dids.p, n_kept, h0, 8, (float *) dout_h.p,
                                             (float *) dws_h.p);
            check_cuda(cudaDeviceSynchronize(), "range exact sync");
            check_cuda(cudaMemcpy(h.data(), dout_h.p, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H range");
            bool same = true, untouched = true;
            for (int hh = 0; hh < 16; ++hh)
                for (int d = 0; d < HD; ++d) {
                    const size_t i = (size_t) hh * HD + d;
                    if (hh >= h0 && hh < h0 + 8) {
                        if (std::memcmp(&h[i], &b[i], sizeof(float)) != 0) same = false;
                    } else if (h[i] != 0.0f) {
                        untouched = false;
                    }
                }
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s: exact gather range heads %d..%d bit-identical to the 16-head fused",
                          label, h0, h0 + 7);
            if (!same || !untouched) fail(msg); else std::printf("PASS: %s\n", msg);
        }
    }

    // Speed: the two paths interleaved, best of many, so neither is measured against a cold cache the
    // other one warmed.
    const int reps = 60;
    cudaEvent_t ea, eb;
    cudaEventCreate(&ea);
    cudaEventCreate(&eb);
    auto timed = [&](auto &&fn) {
        cudaEventRecord(ea);
        fn();
        cudaEventRecord(eb);
        cudaEventSynchronize(eb);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ea, eb);
        return ms;
    };
    auto two_kernel = [&]() {
        fnx::chonk_attn_gather((const __half *) dk.p, (const __half *) dv.p, max_pos, (const int *) dids.p, n_kept,
                               (__half *) dgk.p, (__half *) dgv.p);
        fnx::chonk_attn_mma_compact((const float *) dq.p, (const __half *) dgk.p, (const __half *) dgv.p, n_kept,
                                    (float *) dout_a.p, (float *) dws_a.p);
    };
    auto gather_only = [&]() {
        fnx::chonk_attn_gather((const __half *) dk.p, (const __half *) dv.p, max_pos, (const int *) dids.p, n_kept,
                               (__half *) dgk.p, (__half *) dgv.p);
    };
    auto compact_only = [&]() {
        fnx::chonk_attn_mma_compact((const float *) dq.p, (const __half *) dgk.p, (const __half *) dgv.p, n_kept,
                                    (float *) dout_a.p, (float *) dws_a.p);
    };
    auto fused = [&]() {
        fnx::chonk_attn_gather_mma((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, max_pos,
                                   (const int *) dids.p, n_kept, (float *) dout_b.p, (float *) dws_b.p);
    };
    for (int w = 0; w < 8; ++w) {
        two_kernel();
        fused();
    }
    check_cuda(cudaDeviceSynchronize(), "warmup");
    float best_two = 1e9f, best_fused = 1e9f, best_gather = 1e9f, best_compact = 1e9f;
    for (int rp = 0; rp < reps; ++rp) {
        best_two = std::min(best_two, timed(two_kernel));
        best_fused = std::min(best_fused, timed(fused));
        best_gather = std::min(best_gather, timed(gather_only));
        best_compact = std::min(best_compact, timed(compact_only));
    }
    check_cuda(cudaGetLastError(), "timing launches");
    cudaEventDestroy(ea);
    cudaEventDestroy(eb);

    // The bytes: a dim row's kept columns cost one 32-byte sector per distinct 16-position group, so the
    // fused kernel's first touch is that count times the 256 rows of both caches.  chonk_attn_gather, with
    // one block per kept id and 256 threads on 256 rows, has no such sharing: every kept element costs a
    // sector of its own (its 16 halves are the compact columns of 16 different blocks, and the cache does
    // not fit in L2), so it reads n_kept * 256 sectors per cache whatever the density -- 16x the useful
    // bytes.  Then the compact copy is written and read back.
    const int nrow = HD;   // one KV head, 256 dims
    int groups = 0;
    {
        int prev = -1;
        for (int j = 0; j < n_kept; ++j) {
            const int g = c.ids[(size_t) j] >> 4;
            if (g != prev) {
                ++groups;
                prev = g;
            }
        }
    }
    const double useful = 2.0 * (double) n_kept * HD * 2.0;              // K and V, bytes
    const double compact = useful;                                      // [dim][n_kept] per cache
    const double gather_read = 2.0 * (double) n_kept * nrow * 32.0;     // one sector per element
    const double fused_read = 2.0 * (double) nrow * groups * 32.0;      // one sector per kept group
    const double two_kernel_bytes = gather_read + compact + compact;

    std::printf("      two-kernel %8.2f us (gather %7.2f + compact attn %7.2f) | fused %8.2f us | %.2fx\n",
                best_two * 1000.0, best_gather * 1000.0, best_compact * 1000.0, best_fused * 1000.0,
                (double) best_two / (double) best_fused);
    std::printf("      bytes/layer: useful %.2f MB | gather reads %.2f MB (one 32 B sector per 2 B element), "
                "fused reads %.2f MB\n",
                useful / 1048576.0, gather_read / 1048576.0, fused_read / 1048576.0);
    std::printf("                   compact cache written + read back %.2f + %.2f MB -> gather+compact %.2f MB "
                "vs fused %.2f MB (%.2fx less; %d of %d 16-position groups kept)\n",
                compact / 1048576.0, compact / 1048576.0, two_kernel_bytes / 1048576.0, fused_read / 1048576.0,
                two_kernel_bytes / fused_read, groups, (nvalid + 15) / 16);
}

}  // namespace

int main() {
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, 0), "device properties");
    std::printf("GPU: %s, %d SMs, sm_%d%d\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);
    check_cuda(fnx::chonk_attn_gather_mma_init(), "fused smem opt-in");
    check_cuda(fnx::chonk_attn_mma_init(), "dense smem opt-in");

    // The two positions the DSA branch lives at, plus the dense edge of the kept list.
    run_case("2050 positions", NVEC, 2050, 0x51u);
    run_case("8192 positions", NVEC, 8192, 0x52u);
    run_case("2048 positions (ids 0..2047)", MAXPOS, MAXPOS, 0x53u);

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
