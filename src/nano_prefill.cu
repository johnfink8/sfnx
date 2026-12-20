// Mistral 5 Nano's prompt path: the prompt in passes of up to two chunks of NANO_PFR rows, each chunk through the
// window's layers at once (nano_layers without the head: past MAXT rows its matrices are GEMMs, its experts on the
// tensor cores, its indexer and attention a window's rows at a time). A pass's second chunk runs on each card's twin
// buffers (cbh_) and stream, its mixer of each layer after the first chunk's, so one chunk's sums cross the cards while
// the other computes. A pass is committed as a window of its rows is; with the draft block attached, each row seeds
// the draft cache from its hidden state and the next token. The passes run uncaptured: a chunk's cards take far longer than its
// launches.
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {

namespace {
constexpr int PF_GROUPS = NANO_PFR / MAXT;

// Keep the draft window's integer products and row grouping. The main prompt path's mv would switch to f16 GEMMs.
void draft_project(CardBuf& b, const DW& w, const void* q, float* out, int C) {
    for (int i = 0; i < C; i += MAXT)
        q8s_gemv(w.s, w.n_out, w.n_in, (const uint8_t*) q + i * q8_1_bytes(w.n_in), out + (size_t) i * w.n_out, w.n_out,
                 std::min(MAXT, C - i), b.st);
}

// Only the keys, values and indexer keys survive a prompt. The chunk's stream has finished with its residuals and
// expert input: use Rs for [enorm(e) | hnorm(h)], sx first for the shifted embeddings and then for those pairs in q8_1.
void draft_cache(CardBuf& b, const MtpCard& mc, const float* next, int C, float eps, float eps_ln) {
    static_assert(NANO_ROW >= 2 * N && N * sizeof(float) >= q8_1_bytes(2 * N));
    const LayerW& L = mc.L;
    ck(cudaMemcpyAsync(b.sx, next, (size_t) C * N * sizeof(float), cudaMemcpyHostToDevice, b.st), "draft prompt embeddings");
    nano_rms(b.sx, N, mc.enorm, b.Rs, 2 * N, N, C, eps, b.st);
    nano_rms(b.hfin, N, mc.hnorm, b.Rs + N, 2 * N, N, C, eps, b.st);
    quantize_q8_1(b.Rs, b.sx, 2 * N, C, b.st);
    draft_project(b, mc.eh, b.sx, b.R, C);
    nano_rms(b.R, N, L.attn_norm, b.x, N, N, C, eps, b.st);
    quantize_q8_1(b.x, b.xq, N, C, b.st);
    draft_project(b, L.a_kv, b.xq, b.akv, C);
    nano_kv_store(b.akv, NANO_KV_ROWS, (uint16_t*) b.pool, NANO_SLOTS - 1, b.ctl, b.pt, LaneRows{}, L.idx_kn_w, L.idx_kn_b,
                  eps_ln, C, b.st);
}
}

// per chunk of a pass: its embeddings (pf_emb_[k], plus the next row for drafts) and its groups' (position, tag) pairs, then the
// cards' error words (pf_ctl_[k]: 2 * PF_GROUPS, then NCARD)
void Engine::prefill_alloc() {
    for (int k = 0; k < 2; ++k) {
        pf_emb_[k] = halloc<float>((size_t) (NANO_PFR + 1) * N);
        pf_ctl_[k] = halloc<int>((size_t) 2 * PF_GROUPS + NCARD);
    }
}

void Engine::nano_prompt_pass(const std::vector<int>& a, const std::vector<int>& b, int draft_after) {
    const std::vector<int>* chunk[2] = {&a, &b};
    const int nk = b.empty() ? 1 : 2, CA = (int) a.size(), CB = (int) b.size();
    if (CA < 1 || CA > NANO_PFR || CB > NANO_PFR) throw std::runtime_error("prefill: chunks of 1.." + std::to_string(NANO_PFR) + " rows");
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    if (pos_ + CA + CB > max_ctx_) throw Refused("prefill: context full");
    arena_churn();
    ensure_pages(pos_ + CA + CB);
    const auto t0 = std::chrono::steady_clock::now();
    // the second chunk's tag follows the first's: it reads the GDP histories the first leaves
    const unsigned tag = take_tags(nk);
    for (int k = 0; k < nk; ++k) {
        const std::vector<int>& toks = *chunk[k];
        const int p0 = pos_ + (k ? CA : 0), C = (int) toks.size();
        embed_rows(p0, C, [&](int p) { return toks[(size_t) (p - p0)]; }, pf_emb_[k], nullptr);
        if (draft_after >= 0) embed_token(k == 0 && nk == 2 ? b.front() : draft_after, p0 + C, pf_emb_[k] + (size_t) C * N);
        int* hc = pf_ctl_[k];
        for (int g = 0; g < (C + MAXT - 1) / MAXT; ++g) {
            hc[2 * g] = p0 + g * MAXT;
            hc[2 * g + 1] = (int) (tag + (unsigned) k);
        }
        unsigned* herr = reinterpret_cast<unsigned*>(hc + 2 * PF_GROUPS);
        std::fill(herr, herr + NCARD, 0u);
    }
    for (int c = 0; c < NCARD; ++c) {   // the twin reads the current lane's pages, states and histories
        CardBuf& o = *cb_[c];
        CardBuf& t = *cbh_[c];
        t.pool = o.pool;
        t.n_pages = o.n_pages;
        t.pt = o.pt;
        t.S = o.S;
        t.chist = o.chist;
    }
    for (int k = 0; k < nk; ++k)
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& bb = k ? *cbh_[c] : *cb_[c];
            const int C = (int) chunk[k]->size();
            ck(cudaSetDevice(bb.dev), "set");
            ck(cudaMemcpyAsync(bb.R, pf_emb_[k], (size_t) C * N * 4, cudaMemcpyHostToDevice, bb.st), "prompt rows");
            ck(cudaMemcpyAsync(bb.ctl, pf_ctl_[k], 2 * sizeof(int), cudaMemcpyHostToDevice, bb.st), "prompt ctl");
            ck(cudaMemcpyAsync(bb.pf_ctl, pf_ctl_[k], (size_t) 2 * ((C + MAXT - 1) / MAXT) * sizeof(int), cudaMemcpyHostToDevice, bb.st),
               "prompt groups");
        }
    const auto t1 = std::chrono::steady_clock::now();
    for (int c = 0; c < NCARD; ++c) {
        cb_[c]->rows = CA;
        cbh_[c]->rows = CB;
    }
    nano_layers(
        CA, CB, false,
        [&](CardBuf& bb, const CardW& w, const LayerW& L, int l) {
            gdp_core_pf(bb.gin, bb.chist[(size_t) l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, bb.S[(size_t) l], bb.xq, bb.xtq, bb.xtd, bb.ctl,
                        bb.gdp_prep, bb.gdp_o, w.ngh, bb.rows, m_.eps, bb.st);
        },
        false, false);
    for (int k = 0; k < nk; ++k) {
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& bb = k ? *cbh_[c] : *cb_[c];
            ck(cudaSetDevice(bb.dev), "set");
            if (draft_after >= 0) draft_cache(bb, mtp_->cards[c], pf_emb_[k] + N, bb.rows, m_.eps, m_.eps_ln);
            ck(cudaMemcpyAsync(reinterpret_cast<unsigned*>(pf_ctl_[k] + 2 * PF_GROUPS) + c, err_word(bb), 4, cudaMemcpyDeviceToHost, bb.st),
               "prompt err");
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    unsigned err = 0;
    for (int k = 0; k < nk; ++k)
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& bb = k ? *cbh_[c] : *cb_[c];
            ck(cudaSetDevice(bb.dev), "set");
            ck(cudaStreamSynchronize(bb.st), "prompt sync");
            err |= reinterpret_cast<const unsigned*>(pf_ctl_[k] + 2 * PF_GROUPS)[c];
        }
    const auto t3 = std::chrono::steady_clock::now();
    if (env_int("FNX_NANO_STAGES", 0) == 1) {
        auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(stderr, "prompt pass of %d + %d rows: embeddings %.2f ms, enqueue %.2f ms, then the cards %.2f ms\n", CA, CB, ms(t0, t1),
                     ms(t1, t2), ms(t2, t3));
        nano_stage_report();
    }
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("prefill: ") + e);
    pending_ = a;
    pending_.insert(pending_.end(), b.begin(), b.end());
    commit(CA + CB);
}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    nano_prefill(tokens, after, false);
}

void Engine::nano_prefill(const std::vector<int>& tokens, int after, bool reference) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    const size_t nt = tokens.size();
    if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft block needs the token after the last row");
    const int base = pos_;
    // passes of two NANO_PFR-row chunks; the last pass's rows split evenly (a lone chunk under two windows' rows). With
    // FNX_NANO_STAGES=1, lone chunks: the stage marks time one chunk's stages without the other's beside them
    const bool lone = env_int("FNX_NANO_STAGES", 0) == 1;
    for (size_t i = 0, e = 0; i < nt; i = e) {
        const size_t left = nt - i;
        size_t ca, cb;
        if (lone) ca = std::min(left, (size_t) NANO_PFR), cb = 0;
        else if (left >= (size_t) 2 * NANO_PFR) ca = cb = NANO_PFR;
        else if (left < (size_t) 2 * MAXT) ca = left, cb = 0;
        else ca = (left + 1) / 2, cb = left - ca;
        e = i + ca + cb;
        const auto at = tokens.begin() + (long) i;
        nano_prompt_pass(std::vector<int>(at, at + (long) ca), std::vector<int>(at + (long) ca, at + (long) (ca + cb)),
                         mtp_ && !reference ? (e < nt ? tokens[e] : after) : -1);
        if (mtp_ && reference)   // pair each hfin with the next token, one decode window at a time
            for (int k = 0; k < (cb ? 2 : 1); ++k) {
                const size_t c0 = i + (k ? ca : 0), c1 = k ? e : i + ca;
                for (size_t g = c0; g < c1; g += MAXT) {
                    const size_t ge = std::min(c1, g + MAXT);
                    std::vector<int> next(tokens.begin() + (long) g + 1, tokens.begin() + (long) std::min(nt, ge + 1));
                    if (ge == nt) next.push_back(after);
                    std::vector<const float*> src;
                    for (int c = 0; c < NCARD; ++c) src.push_back((k ? cbh_ : cb_)[c]->hfin + (g - c0) * N);
                    draft_rows(src, (int) next.size(), next, (int) g + base);
                }
            }
        if (on_prefill_chunk) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
