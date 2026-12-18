// Bit-identity and cost of the chunk-width attention pre-work (src/chonk_attn_pre.cuh) against the per-row kernels
// it replaces: the K/V cache appends (chonk_attn_append), the DSA row scores (chonk_dsa_scores) and the DSA row
// top-k (chonk_dsa_topk_fast).
//
//   bin/chonk_attn_pre_test [--iters N]
//
// No model needed: the inputs are synthetic f32 rows and indexer keys with fixed seeds. Every comparison is a raw
// byte compare of the outputs the per-row path produces:
//
//   appends  the full [dim][max_pos] K and V caches after a chunk's rows, including positions either side of the
//            written range (sentinel-filled), across tile edges and a chunk that runs past max_pos
//   scores   every row's score[0..n) and the untouched bytes after n
//   top-k    every row's compacted ids, count and mask, including tie-heavy and NaN scores, in whole and in groups
//
// then the two paths' wall time for the shapes the pass runs (a 1024-row chunk's append, a 370-row DSA chunk's
// scores and top-k).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_pre.cuh"
#include "../src/chonk_dsa.cuh"
#include "../src/chonk_dsa_topk_fast.cuh"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ck_sync(const char * what) {
    cudaDeviceSynchronize();
    ck(cudaGetLastError(), what);
}

template <typename T>
T * dev(const std::vector<T> & h) {
    T * d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy in");
    return d;
}
template <typename T>
std::vector<T> host(const T * d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy out");
    return h;
}

int fails = 0;
void report(const char * what, bool ok, const char * detail = "") {
    std::printf("  %-58s %s%s%s\n", what, ok ? "ok" : "MISMATCH", ok ? "" : "  ", ok ? "" : detail);
    if (!ok) ++fails;
}

// ---- appends -------------------------------------------------------------------------------------------

__global__ void fill_half_kernel(__half * p, size_t n, unsigned short v) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned short x = v;
        memcpy(&p[i], &x, 2);
    }
}

void append_case(int pos0, int n, int max_pos, std::mt19937 & rng) {
    const int kHd = CHONK_ATTN_HDIM;
    const size_t cache = chonk_attn_cache_elems(max_pos);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> k((size_t) n * kHd), v((size_t) n * kHd);
    for (float & x : k) x = dist(rng);
    for (float & x : v) x = dist(rng);
    // a few edge values: signed zeros, tiny, large finite
    if (k.size() >= 8) {
        k[0] = -0.0f;
        k[1] = 0.0f;
        k[2] = 1e-8f;
        k[3] = -1e-8f;
        k[4] = 65504.0f;
        k[5] = -65504.0f;
        k[6] = 3.0e-5f;
        k[7] = 6.0e-8f;
    }
    float * dk = dev(k), * dv = dev(v);
    __half * kc_old = nullptr, * vc_old = nullptr, * kc_new = nullptr, * vc_new = nullptr;
    ck(cudaMalloc(&kc_old, cache * sizeof(__half)), "malloc");
    ck(cudaMalloc(&vc_old, cache * sizeof(__half)), "malloc");
    ck(cudaMalloc(&kc_new, cache * sizeof(__half)), "malloc");
    ck(cudaMalloc(&vc_new, cache * sizeof(__half)), "malloc");
    fill_half_kernel<<<64, 256>>>(kc_old, cache, 0x7e01u);
    fill_half_kernel<<<64, 256>>>(vc_old, cache, 0x7e02u);
    fill_half_kernel<<<64, 256>>>(kc_new, cache, 0x7e01u);
    fill_half_kernel<<<64, 256>>>(vc_new, cache, 0x7e02u);

    for (int t = 0; t < n; ++t) {
        chonk_attn_append(kc_old, vc_old, dk + (size_t) t * kHd, dv + (size_t) t * kHd, pos0 + t, max_pos);
    }
    chonk_attn_append_rows(kc_new, vc_new, dk, dv, pos0, n, max_pos);
    ck_sync("append case");

    std::vector<__half> ho = host(kc_old, cache), hn = host(kc_new, cache);
    std::vector<__half> vo = host(vc_old, cache), vn = host(vc_new, cache);
    const bool ok = std::memcmp(ho.data(), hn.data(), cache * sizeof(__half)) == 0 &&
                    std::memcmp(vo.data(), vn.data(), cache * sizeof(__half)) == 0;
    char label[128];
    std::snprintf(label, sizeof(label), "append pos0=%d n=%d max_pos=%d (full cache)", pos0, n, max_pos);
    report(label, ok);
    ck(cudaFree(dk), "free");
    ck(cudaFree(dv), "free");
    ck(cudaFree(kc_old), "free");
    ck(cudaFree(vc_old), "free");
    ck(cudaFree(kc_new), "free");
    ck(cudaFree(vc_new), "free");
}

// ---- scores and top-k ----------------------------------------------------------------------------------

std::vector<float> make_scores(int nrows, int n_base, int max_pos, std::mt19937 & rng, int mode) {
    std::vector<float> s((size_t) nrows * max_pos, 0.0f);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (int e = 0; e < nrows; ++e) {
        const int n = n_base + e;
        for (int j = 0; j < n; ++j) {
            float x = dist(rng);
            if (mode == 1) x = (float) ((int) (x * 2.0f + 8.0f) % 3) - 1.0f;   // three levels: many ties
            if (mode == 2) x = 0.5f;                                          // all equal: the tie quota decides all
            if (mode == 3 && (j % 97) == 0) x = std::numeric_limits<float>::quiet_NaN();  // NaNs
            if (mode == 3 && (j % 89) == 0) x = -0.0f;
            if (mode == 3 && (j % 83) == 0) x = 0.0f;
            s[(size_t) e * max_pos + j] = x;
        }
    }
    return s;
}

void scores_and_topk_case(int nrows, int n_base, int max_pos, std::mt19937 & rng, int mode, const char * name) {
    const int stride = (max_pos + 3) & ~3;
    const int kHd = CHONK_DSA_KEYDIM;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> kc_h((size_t) max_pos * kHd);
    for (float & x : kc_h) x = dist(rng);
    std::vector<float> q_h((size_t) nrows * CHONK_DSA_QDIM), w_h((size_t) nrows * CHONK_DSA_QHEADS);
    for (float & x : q_h) x = dist(rng);
    for (float & x : w_h) x = dist(rng);
    const float * dkc = dev(kc_h), * dq = dev(q_h), * dw = dev(w_h);

    // scores: sentinel-filled row slices [nrows][stride]; per-row into A, batched into B
    std::vector<float> sent((size_t) nrows * stride, 7.25f);
    float * dsa = dev(sent), * dsb = dev(sent);
    for (int e = 0; e < nrows; ++e) {
        const int n = n_base + e;
        chonk_dsa_scores(dq + (size_t) e * CHONK_DSA_QDIM, dw + (size_t) e * CHONK_DSA_QHEADS, dkc, n,
                         dsa + (size_t) e * stride);
    }
    chonk_dsa_scores_rows(dq, CHONK_DSA_QDIM, dw, CHONK_DSA_QHEADS, dkc, n_base, nrows, dsb, stride);
    ck_sync("scores case");
    std::vector<float> sa = host(dsa, sent.size()), sb = host(dsb, sent.size());
    {
        std::string lbl = std::string("scores ") + name;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "nrows=%d n_base=%d (row + tail bytes)", nrows, n_base);
        report((lbl + " " + buf).c_str(), std::memcmp(sa.data(), sb.data(), sa.size() * sizeof(float)) == 0);
    }

    // top-k over generated scores: per-row vs batched into separate score copies (the batched one's mask aliases
    // its score slice, the per-row path's mask is its own buffer; both masks are compared, as are the ids and counts).
    const size_t ws_ints = chonk_dsa_topk_fast_workspace_ints(max_pos);
    const size_t ws_stride = ((ws_ints + 3) / 4) * 4;
    std::vector<int> wsent((size_t) nrows * ws_stride, 0), ksent((size_t) nrows * CHONK_DSA_TOPK, -7);
    std::vector<float> msent((size_t) nrows * stride, -3.5f);
    int * dws = dev(wsent);
    float * dmask = dev(msent);
    int * dids = dev(ksent);
    int * dnkept = nullptr;
    ck(cudaMalloc(&dnkept, (size_t) nrows * sizeof(int)), "malloc");

    std::vector<float> srow = make_scores(nrows, n_base, max_pos, rng, mode);
    std::vector<float> sc((size_t) nrows * stride, 7.25f);
    for (int e = 0; e < nrows; ++e)
        std::memcpy(&sc[(size_t) e * stride], &srow[(size_t) e * max_pos], (size_t) (n_base + e) * sizeof(float));
    ck(cudaMemcpy(dsa, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice), "copy scores");
    ck(cudaMemcpy(dsb, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice), "copy scores");
    for (int e = 0; e < nrows; ++e) {
        const int n = n_base + e;
        const int k = n < CHONK_DSA_TOPK ? n : CHONK_DSA_TOPK;
        chonk_dsa_topk_fast(dsa + (size_t) e * stride, n, k, dws + (size_t) e * ws_stride, dmask + (size_t) e * stride,
                            dids + (size_t) e * CHONK_DSA_TOPK, dnkept + e);
    }
    int * dws2 = dev(wsent);
    int * dids2 = dev(ksent);
    // grouped calls, as rows_attn issues them (one group per chonk_dsa_sel_rows)
    const int group = chonk_dsa_sel_rows(max_pos, stride);
    for (int e0 = 0; e0 < nrows; e0 += group) {
        const int gn = nrows - e0 < group ? nrows - e0 : group;
        chonk_dsa_topk_rows(dsb + (size_t) e0 * stride, stride, n_base + e0, gn, dws2 + (size_t) e0 * ws_stride,
                            (int) ws_stride, dids2 + (size_t) e0 * CHONK_DSA_TOPK, CHONK_DSA_TOPK);
    }
    ck_sync("topk case");
    {
        std::vector<float> ma = host(dmask, (size_t) nrows * stride), mb = host(dsb, (size_t) nrows * stride);
        bool mok = true;
        for (int e = 0; e < nrows && mok; ++e) {
            const int n = n_base + e;
            mok = std::memcmp(&ma[(size_t) e * stride], &mb[(size_t) e * stride], (size_t) n * sizeof(float)) == 0;
        }
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "topk mask %s nrows=%d mode=%d", name, nrows, mode);
        report(lbl, mok);
    }
    {
        std::vector<int> ia = host(dids, ksent.size()), ib = host(dids2, ksent.size());
        std::vector<int> ka = host(dnkept, nrows);
        bool ok = std::memcmp(ia.data(), ib.data(), ia.size() * sizeof(int)) == 0;
        for (int e = 0; e < nrows; ++e) {
            int kept = 0;
            ck(cudaMemcpy(&kept, dws2 + (size_t) e * ws_stride + (tf_detail::TF_S_BASE - 1), sizeof(int),
                          cudaMemcpyDeviceToHost), "copy count");
            if (kept != ka[e]) ok = false;
        }
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "topk ids/count %s nrows=%d mode=%d group=%d", name, nrows, mode, group);
        report(lbl, ok);
    }
    ck(cudaFree(dws), "free");
    ck(cudaFree(dws2), "free");
    ck(cudaFree(dmask), "free");
    ck(cudaFree(dids), "free");
    ck(cudaFree(dids2), "free");
    ck(cudaFree(dnkept), "free");
    ck(cudaFree(dsa), "free");
    ck(cudaFree(dsb), "free");
    ck(cudaFree((void *) dkc), "free");
    ck(cudaFree((void *) dq), "free");
    ck(cudaFree((void *) dw), "free");
}

// ---- timing ------------------------------------------------------------------------------------------

float time_ms(int iters, std::function<void()> fn) {
    cudaEvent_t a = nullptr, b = nullptr;
    ck(cudaEventCreate(&a), "ev");
    ck(cudaEventCreate(&b), "ev");
    fn();
    ck_sync("warm");
    ck(cudaEventRecord(a), "ev");
    for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(b), "ev");
    ck(cudaEventSynchronize(b), "ev");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "ev");
    ck(cudaEventDestroy(a), "ev");
    ck(cudaEventDestroy(b), "ev");
    return ms / (float) iters;
}

void timings(int iters, std::mt19937 & rng) {
    const int max_pos = 2434;
    const int T = 1024, kHd = CHONK_ATTN_HDIM;
    const size_t cache = chonk_attn_cache_elems(max_pos);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> k((size_t) T * kHd), v((size_t) T * kHd);
    for (float & x : k) x = dist(rng);
    for (float & x : v) x = dist(rng);
    float * dk = dev(k), * dv = dev(v);
    __half * kc = nullptr, * vc = nullptr;
    ck(cudaMalloc(&kc, cache * sizeof(__half)), "malloc");
    ck(cudaMalloc(&vc, cache * sizeof(__half)), "malloc");
    float old_ms = time_ms(iters, [&] {
        for (int t = 0; t < T; ++t)
            chonk_attn_append(kc, vc, dk + (size_t) t * kHd, dv + (size_t) t * kHd, t, max_pos);
    });
    float new_ms = time_ms(iters, [&] { chonk_attn_append_rows(kc, vc, dk, dv, 0, T, max_pos); });
    std::printf("  append T=%d rows:   per-row %.4f ms  batched %.4f ms  (%.1fx, %d -> 1 launch)\n", T, old_ms,
                new_ms, old_ms / new_ms, T);
    ck(cudaFree(kc), "free");
    ck(cudaFree(vc), "free");
    ck(cudaFree(dk), "free");
    ck(cudaFree(dv), "free");

    // DSA selection: 370 rows at position 2048..2417 (the last chunk of a 2418-token prompt)
    const int nrows = 370, n_base = 2049, stride = (max_pos + 3) & ~3;
    std::vector<float> kc_h((size_t) max_pos * CHONK_DSA_KEYDIM);
    for (float & x : kc_h) x = dist(rng);
    std::vector<float> q_h((size_t) nrows * CHONK_DSA_QDIM), w_h((size_t) nrows * CHONK_DSA_QHEADS);
    for (float & x : q_h) x = dist(rng);
    for (float & x : w_h) x = dist(rng);
    std::vector<float> sc((size_t) nrows * stride, 0.0f);
    std::vector<float> srow = make_scores(nrows, n_base, max_pos, rng, 0);
    for (int e = 0; e < nrows; ++e)
        std::memcpy(&sc[(size_t) e * stride], &srow[(size_t) e * max_pos], (size_t) (n_base + e) * sizeof(float));
    const float * dkc = dev(kc_h), * dq = dev(q_h), * dw = dev(w_h);
    float * dsc = dev(sc), * dsc2 = dev(sc);
    const size_t ws_ints = chonk_dsa_topk_fast_workspace_ints(max_pos);
    const size_t ws_stride = ((ws_ints + 3) / 4) * 4;
    int * dws = dev(std::vector<int>((size_t) nrows * ws_stride, 0));
    int * dids = dev(std::vector<int>((size_t) nrows * CHONK_DSA_TOPK, 0));
    float * dmask = dev(std::vector<float>((size_t) nrows * stride, 0.0f));
    int * dnk = nullptr;
    ck(cudaMalloc(&dnk, (size_t) nrows * sizeof(int)), "malloc");

    const float * dsc_ro = dsc;
    float old_scores = time_ms(iters, [&] {
        for (int e = 0; e < nrows; ++e)
            chonk_dsa_scores(dq + (size_t) e * CHONK_DSA_QDIM, dw + (size_t) e * CHONK_DSA_QHEADS, dkc, n_base + e,
                             (float *) dsc_ro + (size_t) e * stride);
    });
    float new_scores = time_ms(iters, [&] {
        chonk_dsa_scores_rows(dq, CHONK_DSA_QDIM, dw, CHONK_DSA_QHEADS, dkc, n_base, nrows, (float *) dsc_ro, stride);
    });
    std::printf("  dsa scores %d rows: per-row %.4f ms  batched %.4f ms  (%.1fx, %d -> 1 launch)\n", nrows, old_scores,
                new_scores, old_scores / new_scores, nrows);

    // top-k needs the score copy restored after the mask-aliased batched call
    std::vector<float> sc_fresh = sc;
    const float old_tok = time_ms(iters, [&] {
        for (int e = 0; e < nrows; ++e) {
            const int n = n_base + e;
            chonk_dsa_topk_fast(dsc, n, CHONK_DSA_TOPK, dws + (size_t) e * ws_stride, dmask,
                                dids + (size_t) e * CHONK_DSA_TOPK, dnk + e);
        }
    });
    const int group = chonk_dsa_sel_rows(max_pos, stride);
    const float new_tok = time_ms(iters, [&] {
        for (int e0 = 0; e0 < nrows; e0 += group) {
            const int gn = nrows - e0 < group ? nrows - e0 : group;
            chonk_dsa_topk_rows(dsc2 + (size_t) e0 * stride, stride, n_base + e0, gn, dws + (size_t) e0 * ws_stride,
                                (int) ws_stride, dids + (size_t) e0 * CHONK_DSA_TOPK, CHONK_DSA_TOPK);
        }
    });
    std::printf("  dsa topk   %d rows: per-row %.4f ms  batched %.4f ms  (%.1fx, %d*4 -> %d*4 launches)\n", nrows,
                old_tok, new_tok, old_tok / new_tok, nrows, (nrows + group - 1) / group);
    (void) sc_fresh;
    ck(cudaFree((void *) dkc), "free");
    ck(cudaFree((void *) dq), "free");
    ck(cudaFree((void *) dw), "free");
    ck(cudaFree(dsc), "free");
    ck(cudaFree(dsc2), "free");
    ck(cudaFree(dws), "free");
    ck(cudaFree(dids), "free");
    ck(cudaFree(dmask), "free");
    ck(cudaFree(dnk), "free");
}

}  // namespace

int main(int argc, char ** argv) {
    int iters = 50;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "chonk_attn_pre_test: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    try {
        std::mt19937 rng(12345);
        std::printf("appends (per-row chonk_attn_append vs chonk_attn_append_rows)\n");
        append_case(0, 1024, 2434, rng);
        append_case(1024, 1024, 2434, rng);
        append_case(2048, 370, 2434, rng);
        append_case(2390, 50, 2434, rng);
        append_case(2434, 10, 2434, rng);
        append_case(0, 33, 2434, rng);
        append_case(0, 1, 2434, rng);
        append_case(5, 64, 64, rng);
        append_case(0, 4096, 8192, rng);

        std::printf("dsa scores and top-k (per-row chonk_dsa_scores/chonk_dsa_topk_fast vs the row-batched passes)\n");
        scores_and_topk_case(370, 2049, 2434, rng, 0, "random");
        scores_and_topk_case(1, 2049, 2434, rng, 0, "random");
        scores_and_topk_case(7, 2049, 2434, rng, 0, "random");
        scores_and_topk_case(64, 2049, 2434, rng, 0, "random");
        scores_and_topk_case(130, 2049, 2434, rng, 0, "random");
        scores_and_topk_case(64, 2049, 2434, rng, 1, "ties");
        scores_and_topk_case(5, 2049, 2434, rng, 2, "all-equal");
        scores_and_topk_case(64, 2049, 2434, rng, 3, "nan/zeros");
        scores_and_topk_case(16, 4097, 4200, rng, 0, "wide");

        std::printf("timings\n");
        timings(iters, rng);

        if (fails == 0) {
            std::printf("all comparisons bit-identical\n");
            return 0;
        }
        std::printf("%d comparison(s) mismatched\n", fails);
        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "chonk_attn_pre_test: %s\n", e.what());
        return 1;
    }
}
