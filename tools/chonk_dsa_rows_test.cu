// Bit-identity and cost of the row-batched indexer projections (src/chonk_rows_dsa.cuh) against the one-token path
// (src/chonk_dsa.cuh) -- on the model's own indexer weights and its own embedding rows.
//
//   bin/chonk_dsa_rows_test MODEL.gguf [--layer 3] [--iters 200]
//
// What is compared, for T = 1, 2, 16, 64 real activation rows (T token_embd rows dequantized off the file):
//
//   keys   chonk_dsa_key per row vs one rows_dsa_key                       -- the f32 key cache rows, bit for bit
//   index  chonk_dsa_key + chonk_dsa_query per row vs one rows_dsa_index   -- the key rows, q and w, bit for bit
//   step   chonk_dsa_step_fused per row vs rows_dsa_index then the row's own chonk_dsa_scores + chonk_dsa_topk_fast
//          -- the key rows, q, w, every score, the mask, the compacted ids and n_kept, bit for bit
//
// and what it costs: each of those two ways at each width, in microseconds for T rows of one attention layer, and the
// per-chunk figure that follows for the model's eight attention layers.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_dsa.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/chonk_rows_dsa.cuh"
#include "../src/gguf.hpp"

namespace {

using fnx::Gguf;
using fnx::Tensor;
using fnx::chonk_dsa_weights;
using fnx::chonk::rows_dsa_index;
using fnx::chonk::rows_dsa_key;

constexpr int N = fnx::CHONK_DSA_NEMBD;
constexpr int KD = fnx::CHONK_DSA_KEYDIM;
constexpr int QH = fnx::CHONK_DSA_QHEADS;
constexpr int QD = fnx::CHONK_DSA_QDIM;
constexpr int TOPK = fnx::CHONK_DSA_TOPK;
constexpr int MAXP = 4096;           // the indexer cache this test fills (positions 0..MAXP-1)
constexpr int POS0 = 2100;           // the first scored position: at or above CHONK_ATTN_MAXPOS, +64 still inside MAXP
constexpr int WIDTH = 64;            // the widest chunk this test holds activation rows for
constexpr int QNSTRIDE = 4096;       // the production qn scratch row stride (rb.att's kAttRow)

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void failf(const char* what, int T, size_t at) {
    std::printf("  FAIL %-6s T=%-2d differs at element %zu\n", what, T, at);
    ++g_fail;
}

// Bit-for-bit: same bytes, so the same value (and the same NaN payload, should one appear).
bool same(const void* a, const void* b, size_t bytes, size_t elem, size_t* at) {
    const uint8_t* x = (const uint8_t*) a;
    const uint8_t* y = (const uint8_t*) b;
    if (std::memcmp(x, y, bytes) == 0) return true;
    for (size_t i = 0; i < elem; ++i) {
        size_t o = i * (bytes / (elem ? elem : 1));
        if (std::memcmp(x + o, y + o, bytes / (elem ? elem : 1)) != 0) {
            *at = i;
            return false;
        }
    }
    *at = 0;
    return false;
}

template <typename T>
struct Dev {
    T* p = nullptr;
    Dev() = default;
    explicit Dev(size_t n) { ck(cudaMalloc((void**) &p, (n ? n : 1) * sizeof(T)), "cudaMalloc"); }
    ~Dev() {
        if (p) cudaFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void to(const std::vector<T>& h, cudaStream_t s = nullptr) {
        ck(cudaMemcpyAsync(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, s), "H2D");
    }
};

double us_of(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "event elapsed");
    return 1e3 * (double) ms;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s MODEL.gguf [--layer L] [--iters N]\n", argv[0]);
        return 2;
    }
    int layer = 3, iters = 200;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--layer") && i + 1 < argc) layer = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    Gguf g(argv[1]);
    const std::string pre = "blk." + std::to_string(layer) + ".indexer.";
    auto q8 = [&](const std::string& name, int n_out, int n_in) {
        const Tensor& t = g.t(name);
        if (t.type != fnx::T_Q8_0) throw std::runtime_error(name + ": not Q8_0");
        if ((int) t.ne[0] != n_in || (int) t.ne[1] != n_out) throw std::runtime_error(name + ": shape");
        std::vector<float> v((size_t) n_out * n_in);
        for (int r = 0; r < n_out; ++r) {
            fnx::q8_0_dequant_row((const fnx::q8_0_block*) (t.data + (size_t) r * t.row_bytes()),
                                  v.data() + (size_t) r * n_in, n_in);
        }
        return v;
    };
    auto f32v = [&](const std::string& name, int n) {
        const Tensor& t = g.t(name);
        if (t.type != fnx::T_F32) throw std::runtime_error(name + ": not F32");
        std::vector<float> v((size_t) n);
        std::memcpy(v.data(), t.data, v.size() * sizeof(float));
        return v;
    };

    const std::vector<float> h_wk = q8(pre + "attn_k.weight", KD, N);
    const std::vector<float> h_wqb = q8(pre + "attn_q_b.weight", QD, N);
    const std::vector<float> h_wproj = q8(pre + "proj.weight", QH, N);
    const std::vector<float> h_gk = f32v(pre + "k_norm.weight", KD);
    const std::vector<float> h_bk = f32v(pre + "k_norm.bias", KD);
    const std::vector<float> h_gq = f32v(pre + "q_norm.weight", N);
    const std::vector<float> h_bq = f32v(pre + "q_norm.bias", N);

    // the activation rows: real token embeddings, one chunk's worth
    std::vector<float> h_x((size_t) WIDTH * N);
    {
        const Tensor& te = g.t("token_embd.weight");
        if (te.type != fnx::T_Q8_0) throw std::runtime_error("token_embd.weight: not Q8_0");
        for (int t = 0; t < WIDTH; ++t) {
            const int id = 1000 + 7 * t;   // distinct rows, the same ones whatever the run
            fnx::q8_0_dequant_row((const fnx::q8_0_block*) (te.data + (size_t) id * te.row_bytes()),
                                  h_x.data() + (size_t) t * N, N);
        }
    }

    std::printf("chonk_dsa_rows_test: layer %d of %s\n", layer, argv[1]);
    std::printf("  Wk %dx%d, Wq_b %dx%d, Wproj %dx%d, %d activation rows of token_embd\n", KD, N, QD, N, QH, N, WIDTH);

    Dev<float> d_wk(h_wk.size()), d_wqb(h_wqb.size()), d_wproj(h_wproj.size());
    Dev<float> d_gk(KD), d_bk(KD), d_gq(N), d_bq(N), d_x(h_x.size());
    d_wk.to(h_wk); d_wqb.to(h_wqb); d_wproj.to(h_wproj);
    d_gk.to(h_gk); d_bk.to(h_bk); d_gq.to(h_gq); d_bq.to(h_bq); d_x.to(h_x);

    chonk_dsa_weights wt{};
    wt.wk = d_wk.p; wt.gk = d_gk.p; wt.bk = d_bk.p; wt.wq_b = d_wqb.p;
    wt.gq = d_gq.p; wt.bq = d_bq.p; wt.wproj = d_wproj.p;

    Dev<float> d_kc_b((size_t) MAXP * KD), d_kc_m((size_t) MAXP * KD);
    Dev<float> d_q_b((size_t) WIDTH * QD), d_q_m((size_t) WIDTH * QD);
    Dev<float> d_w_b((size_t) WIDTH * QH), d_w_m((size_t) WIDTH * QH);
    Dev<float> d_kraw((size_t) WIDTH * KD);
    Dev<float> d_qn((size_t) WIDTH * QNSTRIDE);
    // the fast top-k's int scratch rides after the score array, as it does in the forward's workspace
    const size_t tws_ints = fnx::chonk_dsa_topk_fast_workspace_ints(MAXP);
    Dev<float> d_score_b((size_t) MAXP), d_score_m((size_t) MAXP + (tws_ints * sizeof(int) + sizeof(float) - 1) / sizeof(float));
    Dev<float> d_mask_b(MAXP), d_mask_m(MAXP);
    Dev<int> d_ids_b(TOPK), d_ids_m(TOPK);
    Dev<int> d_nk_b(1), d_nk_m(1);
    const size_t wf = fnx::chonk_dsa_workspace_floats(MAXP);
    Dev<float> d_work(wf);   // the one-token path's workspace (its int scratch rides at the end)

    // Fill the indexer's cache with real keys so a selected step has positions to score.
    {
        std::vector<int> zeros(1, 0);
        for (int p = 0; p < POS0; p += WIDTH) {
            const int n = p + WIDTH <= POS0 ? WIDTH : POS0 - p;
            rows_dsa_key(d_x.p, N, wt, d_kc_b.p + (size_t) p * KD, KD, n, d_kraw.p);
            rows_dsa_key(d_x.p, N, wt, d_kc_m.p + (size_t) p * KD, KD, n, d_kraw.p);
        }
        ck(cudaDeviceSynchronize(), "cache fill");
    }

    std::vector<float> h_kb((size_t) WIDTH * KD), h_km((size_t) WIDTH * KD);
    std::vector<float> h_qb((size_t) WIDTH * QD), h_qm((size_t) WIDTH * QD);
    std::vector<float> h_wb((size_t) WIDTH * QH), h_wm((size_t) WIDTH * QH);
    std::vector<float> h_sb((size_t) MAXP), h_sm((size_t) MAXP);
    std::vector<float> h_mb((size_t) MAXP), h_mm((size_t) MAXP);
    std::vector<int> h_ib(TOPK), h_im(TOPK), h_nb(1), h_nm(1);

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");

    const int widths[4] = {1, 2, 16, 64};
    double us_key_per_row[4] = {}, us_key_batch_per_row[4] = {};
    double us_idx_per_row[4] = {}, us_idx_batch_per_row[4] = {};
    double us_step_per_row[4] = {}, us_step_batch_per_row[4] = {};

    for (int wi = 0; wi < 4; ++wi) {
        const int T = widths[wi];
        const size_t kbytes = (size_t) T * KD * sizeof(float);
        std::printf("\nT=%d\n", T);

        // ---- keys: chonk_dsa_key per row against one rows_dsa_key
        for (int t = 0; t < T; ++t) {
            fnx::chonk_dsa_key(d_x.p + (size_t) t * N, wt, d_kc_b.p + (size_t) (POS0 + t) * KD,
                               d_work.p + (size_t) t * KD, nullptr);
        }
        rows_dsa_key(d_x.p, N, wt, d_kc_m.p + (size_t) POS0 * KD, KD, T, d_kraw.p);
        ck(cudaDeviceSynchronize(), "key check");
        ck(cudaMemcpy(h_kb.data(), d_kc_b.p + (size_t) POS0 * KD, kbytes, cudaMemcpyDeviceToHost), "D2H");
        ck(cudaMemcpy(h_km.data(), d_kc_m.p + (size_t) POS0 * KD, kbytes, cudaMemcpyDeviceToHost), "D2H");
        size_t at = 0;
        if (!same(h_kb.data(), h_km.data(), kbytes, (size_t) T * KD, &at)) failf("keys", T, at);
        else std::printf("  keys   bit-identical (%d x %d floats)\n", T, KD);

        // ---- index: chonk_dsa_key + chonk_dsa_query per row against one rows_dsa_index
        for (int t = 0; t < T; ++t) {
            fnx::chonk_dsa_key(d_x.p + (size_t) t * N, wt, d_kc_b.p + (size_t) (POS0 + t) * KD,
                               d_work.p + (size_t) t * KD, nullptr);
            fnx::chonk_dsa_query(d_x.p + (size_t) t * N, wt, d_q_b.p + (size_t) t * QD,
                                 d_w_b.p + (size_t) t * QH, d_work.p + KD, nullptr);
        }
        rows_dsa_index(d_x.p, N, wt, d_kc_m.p + (size_t) POS0 * KD, KD, d_q_m.p, d_w_m.p, T, d_kraw.p, d_qn.p,
                       QNSTRIDE);
        ck(cudaDeviceSynchronize(), "index check");
        ck(cudaMemcpy(h_qb.data(), d_q_b.p, (size_t) T * QD * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
        ck(cudaMemcpy(h_qm.data(), d_q_m.p, (size_t) T * QD * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
        ck(cudaMemcpy(h_wb.data(), d_w_b.p, (size_t) T * QH * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
        ck(cudaMemcpy(h_wm.data(), d_w_m.p, (size_t) T * QH * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
        ck(cudaMemcpy(h_km.data(), d_kc_m.p + (size_t) POS0 * KD, kbytes, cudaMemcpyDeviceToHost), "D2H");
        bool ok = same(h_kb.data(), h_km.data(), kbytes, (size_t) T * KD, &at);
        if (!ok) failf("idx key", T, at);
        ok = same(h_qb.data(), h_qm.data(), (size_t) T * QD * sizeof(float), (size_t) T * QD, &at) && ok;
        if (!ok) failf("idx q", T, at);
        ok = same(h_wb.data(), h_wm.data(), (size_t) T * QH * sizeof(float), (size_t) T * QH, &at) && ok;
        if (!ok) failf("idx w", T, at);
        if (ok) std::printf("  index  bit-identical (key rows, q %d x %d, w %d x %d)\n", T, QD, T, QH);

        // ---- step: chonk_dsa_step_fused per row against rows_dsa_index + the row's scores and top-k
        {
            float* score_b = d_work.p + KD + N + QD + QH;
            for (int t = 0; t < T; ++t) {
                fnx::chonk_dsa_step_fused(d_x.p + (size_t) t * N, d_kc_b.p, MAXP, POS0 + t, wt, d_mask_b.p,
                                          d_ids_b.p, d_nk_b.p, d_work.p, nullptr);
            }
            rows_dsa_index(d_x.p, N, wt, d_kc_m.p + (size_t) POS0 * KD, KD, d_q_m.p, d_w_m.p, T, d_kraw.p, d_qn.p,
                           QNSTRIDE);
            int* tws_m = (int*) (d_score_m.p + MAXP);
            for (int t = 0; t < T; ++t) {
                const int pos = POS0 + t;
                fnx::chonk_dsa_scores(d_q_m.p + (size_t) t * QD, d_w_m.p + (size_t) t * QH, d_kc_m.p, pos + 1,
                                      d_score_m.p, nullptr);
                fnx::chonk_dsa_topk_fast(d_score_m.p, pos + 1, pos + 1 < TOPK ? pos + 1 : TOPK, tws_m, d_mask_m.p,
                                         d_ids_m.p, d_nk_m.p, nullptr);
            }
            ck(cudaDeviceSynchronize(), "step check");
            ck(cudaMemcpy(h_sb.data(), score_b, (size_t) MAXP * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_sm.data(), d_score_m.p, (size_t) MAXP * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_mb.data(), d_mask_b.p, (size_t) MAXP * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_mm.data(), d_mask_m.p, (size_t) MAXP * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_ib.data(), d_ids_b.p, (size_t) TOPK * sizeof(int), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_im.data(), d_ids_m.p, (size_t) TOPK * sizeof(int), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_nb.data(), d_nk_b.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H");
            ck(cudaMemcpy(h_nm.data(), d_nk_m.p, sizeof(int), cudaMemcpyDeviceToHost), "D2H");
            // the last row's own ranges: the scores and the mask end at its pos + 1, the ids at its kept count
            const size_t nlast = (size_t) (POS0 + T - 1 + 1);
            ok = true;
            if (!same(h_sb.data(), h_sm.data(), nlast * sizeof(float), nlast, &at)) {
                failf("step score", T, at);
                ok = false;
            }
            if (!same(h_mb.data(), h_mm.data(), nlast * sizeof(float), nlast, &at)) {
                failf("step mask", T, at);
                ok = false;
            }
            if (h_nb[0] != h_nm[0]) {
                std::printf("  FAIL step n_kept T=%d: %d against %d\n", T, h_nb[0], h_nm[0]);
                ok = false;
            }
            if (!same(h_ib.data(), h_im.data(), (size_t) h_nb[0] * sizeof(int), (size_t) h_nb[0], &at)) {
                failf("step ids", T, at);
                ok = false;
            }
            if (ok) std::printf("  step   bit-identical (%d rows, scores/mask/ids/n_kept)\n", T);
        }

        // ---- cost: each way, `iters` repeats, events around the whole batch of T rows
        auto bench = [&](int which) {
            ck(cudaEventRecord(e0), "event");
            for (int it = 0; it < iters; ++it) {
                if (which == 0) {   // key, per row
                    for (int t = 0; t < T; ++t)
                        fnx::chonk_dsa_key(d_x.p + (size_t) t * N, wt, d_kc_b.p + (size_t) (POS0 + t) * KD,
                                           d_work.p + (size_t) t * KD, nullptr);
                } else if (which == 1) {   // key, one call
                    rows_dsa_key(d_x.p, N, wt, d_kc_m.p + (size_t) POS0 * KD, KD, T, d_kraw.p);
                } else if (which == 2) {   // index, per row
                    for (int t = 0; t < T; ++t) {
                        fnx::chonk_dsa_key(d_x.p + (size_t) t * N, wt, d_kc_b.p + (size_t) (POS0 + t) * KD,
                                           d_work.p + (size_t) t * KD, nullptr);
                        fnx::chonk_dsa_query(d_x.p + (size_t) t * N, wt, d_q_b.p + (size_t) t * QD,
                                             d_w_b.p + (size_t) t * QH, d_work.p + KD, nullptr);
                    }
                } else if (which == 3) {   // index, one call
                    rows_dsa_index(d_x.p, N, wt, d_kc_m.p + (size_t) POS0 * KD, KD, d_q_m.p, d_w_m.p, T, d_kraw.p,
                                   d_qn.p, QNSTRIDE);
                } else if (which == 4) {   // step, per row
                    for (int t = 0; t < T; ++t)
                        fnx::chonk_dsa_step_fused(d_x.p + (size_t) t * N, d_kc_b.p, MAXP, POS0 + t, wt, d_mask_b.p,
                                                  d_ids_b.p, d_nk_b.p, d_work.p, nullptr);
                } else {   // step, batched index + per-row scores/topk
                    rows_dsa_index(d_x.p, N, wt, d_kc_m.p + (size_t) POS0 * KD, KD, d_q_m.p, d_w_m.p, T, d_kraw.p,
                                   d_qn.p, QNSTRIDE);
                    int* tws = (int*) (d_score_m.p + MAXP);
                    for (int t = 0; t < T; ++t) {
                        const int pos = POS0 + t;
                        fnx::chonk_dsa_scores(d_q_m.p + (size_t) t * QD, d_w_m.p + (size_t) t * QH, d_kc_m.p, pos + 1,
                                              d_score_m.p, nullptr);
                        fnx::chonk_dsa_topk_fast(d_score_m.p, pos + 1, pos + 1 < TOPK ? pos + 1 : TOPK, tws,
                                                 d_mask_m.p, d_ids_m.p, d_nk_m.p, nullptr);
                    }
                }
            }
            ck(cudaEventRecord(e1), "event");
            ck(cudaEventSynchronize(e1), "event sync");
            return us_of(e0, e1) / (double) iters;
        };
        for (int k = 0; k < 3; ++k) bench(0);   // warm
        us_key_per_row[wi] = bench(0);
        us_key_batch_per_row[wi] = bench(1);
        us_idx_per_row[wi] = bench(2);
        us_idx_batch_per_row[wi] = bench(3);
        us_step_per_row[wi] = bench(4);
        us_step_batch_per_row[wi] = bench(5);
        std::printf("  cost   keys  %7.1f us -> %6.1f us   index %7.1f us -> %6.1f us   step %7.1f us -> %6.1f us\n",
                    us_key_per_row[wi], us_key_batch_per_row[wi], us_idx_per_row[wi], us_idx_batch_per_row[wi],
                    us_step_per_row[wi], us_step_batch_per_row[wi]);
    }

    std::printf("\nper chunk of one attention layer, and the model's eight (T rows a chunk):\n");
    std::printf("  T   keys/row  keys/1call   index/row  index/1call  step/row  step/1call   launches key idx step"
                "  per-chunk keys saved\n");
    for (int wi = 0; wi < 4; ++wi) {
        const int T = widths[wi];
        std::printf("  %-3d %8.1f %11.1f %11.1f %12.1f %9.1f %11.1f   %8d %3d %4d  %8.2f ms\n", T,
                    us_key_per_row[wi], us_key_batch_per_row[wi], us_idx_per_row[wi], us_idx_batch_per_row[wi],
                    us_step_per_row[wi], us_step_batch_per_row[wi], 2 * T, 2, 4 * T,
                    8.0 * (us_key_per_row[wi] - us_key_batch_per_row[wi]) / 1e3);
    }

    std::printf("\n%s\n", g_fail == 0 ? "PASS: every row of every batched call is the one-token call's row, bit for bit"
                                      : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
