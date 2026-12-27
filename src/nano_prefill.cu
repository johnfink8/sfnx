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
    int i = 0;
#ifdef FNX_SEED_ROWS
    i = C / MAXT * MAXT;
    if (i) q8s_seed(w.s, w.n_out, w.n_in, q, out, i, b.st);
#endif
    for (; i < C; i += MAXT)
        q8s_gemv(w.s, w.n_out, w.n_in, (const uint8_t*) q + i * q8_1_bytes(w.n_in), out + (size_t) i * w.n_out, w.n_out,
                 std::min(MAXT, C - i), b.st);
}

// Only the keys, values and indexer keys survive a prompt. The chunk's stream has finished with its residuals and
// expert input: use Rs for [enorm(e) | hnorm(h)], sx first for the shifted embeddings and then for those pairs in q8_1.
void draft_cache_rows(CardBuf& b, const MtpCard& mc, const float* next, int begin, int C, float eps) {
    static_assert(NANO_ROW >= 2 * N && N * sizeof(float) >= q8_1_bytes(2 * N));
    const LayerW& L = mc.L;
    ck(cudaMemcpyAsync(b.sx, next, (size_t) C * N * sizeof(float), cudaMemcpyHostToDevice, b.st), "draft prompt embeddings");
    nano_rms(b.sx, N, mc.enorm, b.Rs, 2 * N, N, C, eps, b.st);
    nano_rms(b.hfin + begin * N, N, mc.hnorm, b.Rs + N, 2 * N, N, C, eps, b.st);
    quantize_q8_1(b.Rs, b.sx, 2 * N, C, b.st);
    draft_project(b, mc.eh, b.sx, b.R, C);
    nano_rms(b.R, N, L.attn_norm, b.x, N, N, C, eps, b.st);
    quantize_q8_1(b.x, b.xq, N, C, b.st);
    draft_project(b, L.a_kv, b.xq, b.akv + begin * NANO_KV_ROWS, C);
}

void draft_store(CardBuf& b, const LayerW& L, float eps_ln) {
    const int C = b.rows;
    nano_kv_store(b.akv, NANO_KV_ROWS, (uint16_t*) b.pool, nano_storage_slot(NANO_SLOTS - 1), b.ctl, b.pt, LaneRows{}, L.idx_kn_w, L.idx_kn_b,
                  eps_ln, C, b.st);
}

#ifdef FNX_SEED_SPLIT
// Give each card whole verification windows. Only the last owner can have a short tail.
// All layer waits have been submitted, so the pass events are free for the exchange.
int draft_start(int rows, int c) { return c == NCARD ? rows : rows / MAXT * c / NCARD * MAXT; }

void draft_exchange(const std::vector<CardBuf*>& buf) {
    static_assert(NCARD >= 2 && NL >= NCARD);
    const int rows = buf[0]->rows;
    for (int hop = 1; hop < NCARD; ++hop)
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& src = *buf[c];
            CardBuf& dst = *buf[(c + hop) % NCARD];
            const int begin = draft_start(rows, c), end = draft_start(rows, c + 1);
            ck(cudaSetDevice(src.dev), "draft sender");
            ck(cudaStreamWaitEvent(src.st, dst.pass_ev[0], 0), "draft scratch free");
            ck(cudaMemcpyPeerAsync(dst.akv + begin * NANO_KV_ROWS, dst.dev, src.akv + begin * NANO_KV_ROWS, src.dev,
                                   (end - begin) * NANO_KV_ROWS * sizeof(float), src.st), "draft rows");
            ck(cudaEventRecord(src.pass_ev[hop], src.st), "draft sent");
        }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *buf[c];
        ck(cudaSetDevice(b.dev), "draft receiver");
        for (int hop = 1; hop < NCARD; ++hop)
            ck(cudaStreamWaitEvent(b.st, buf[(c + NCARD - hop) % NCARD]->pass_ev[hop], 0), "draft received");
    }
}
#endif

}

// per chunk of a pass: its embeddings (pf_emb_[k], plus the next row for drafts) and its groups' (position, tag) pairs, then the
// cards' error words (pf_ctl_[k]: 2 * PF_GROUPS, then NCARD)
void Engine::prefill_alloc() {
    for (int k = 0; k < 2; ++k) {
        pf_emb_[k] = halloc<float>((size_t) (NANO_PFR + 1) * N);
        pf_ctl_[k] = halloc<int>((size_t) 2 * PF_GROUPS + NCARD);
    }
}

void Engine::nano_prompt_pass(const std::vector<int>& a, const std::vector<int>& b, int draft_after, int prompt, int budget) {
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
    auto& primary = cbp_.empty() ? cb_ : cbp_;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& o = *cb_[c];
        if (!cbp_.empty()) {
            ck(cudaSetDevice(o.dev), "set");
            ck(cudaStreamSynchronize(o.st), "prompt state ready");
        }
        for (auto* set : {&primary, &cbh_}) {
            CardBuf& t = *(*set)[c];
            if (&t == &o) continue;
            t.pool = o.pool;
            t.n_pages = o.n_pages;
            t.pt = o.pt;
            t.S = o.S;
            t.chist = o.chist;
        }
    }
    for (int k = 0; k < nk; ++k)
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& bb = k ? *cbh_[c] : *primary[c];
            const int C = (int) chunk[k]->size();
            ck(cudaSetDevice(bb.dev), "set");
            ck(cudaMemcpyAsync(bb.R, pf_emb_[k], (size_t) C * N * 4, cudaMemcpyHostToDevice, bb.st), "prompt rows");
            ck(cudaMemcpyAsync(bb.ctl, pf_ctl_[k], 2 * sizeof(int), cudaMemcpyHostToDevice, bb.st), "prompt ctl");
            ck(cudaMemcpyAsync(bb.pf_ctl, pf_ctl_[k], (size_t) 2 * ((C + MAXT - 1) / MAXT) * sizeof(int), cudaMemcpyHostToDevice, bb.st),
               "prompt groups");
        }
    const auto t1 = std::chrono::steady_clock::now();
    for (int c = 0; c < NCARD; ++c) {
        primary[c]->rows = CA;
        cbh_[c]->rows = CB;
    }
    mixed_windows = 0;
    nano_layers(
        CA, CB, false,
        [&](CardBuf& bb, const CardW& w, const LayerW& L, int l) {
            GdpPass pass;
#ifdef FNX_GDP_GRAPH
            if (CB) {
                const auto c = &w - m_.cards.data();
                pass = {primary[c]->pass_ev[l], cbh_[c]->pass_ev[l], &bb == cbh_[c]};
            }
#endif
            gdp_core_pf(bb.gin, bb.chist[(size_t) l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, bb.S[(size_t) l], bb.xq, bb.xtq, bb.xtd, bb.ctl,
                        bb.gdp_prep, bb.gdp_o, w.ngh, bb.rows, m_.eps, bb.st, pass);
        },
        false, false);
    for (int k = 0; k < nk; ++k) {
        const auto& buf = k ? cbh_ : primary;
        if (draft_after >= 0) {
            const int rows = buf[0]->rows;
            for (int c = 0; c < NCARD; ++c) {
                CardBuf& bb = *buf[c];
                ck(cudaSetDevice(bb.dev), "draft projection");
#ifdef FNX_SEED_SPLIT
                if (rows >= NCARD * MAXT) {
                    const int begin = draft_start(rows, c);
                    draft_cache_rows(bb, mtp_->cards[c], pf_emb_[k] + (begin + 1) * N, begin, draft_start(rows, c + 1) - begin, m_.eps);
                    ck(cudaEventRecord(bb.pass_ev[0], bb.st), "draft ready");
                    continue;
                }
#endif
                draft_cache_rows(bb, mtp_->cards[c], pf_emb_[k] + N, 0, rows, m_.eps);
            }
#ifdef FNX_SEED_SPLIT
            if (rows >= NCARD * MAXT) draft_exchange(buf);
#endif
        }
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& bb = k ? *cbh_[c] : *primary[c];
            ck(cudaSetDevice(bb.dev), "set");
            if (draft_after >= 0 && nano_owns(NANO_SLOTS - 1, c)) draft_store(bb, mtp_->cards[c].L, m_.eps_ln);
            ck(cudaMemcpyAsync(reinterpret_cast<unsigned*>(pf_ctl_[k] + 2 * PF_GROUPS) + c, err_word(bb), 4, cudaMemcpyDeviceToHost, bb.st),
               "prompt err");
        }
    }
    // All mixed windows have returned. The decode streams are free
    // while both prompt streams finish this pass. Never read its pages.
    const int copied = cbp_.empty() ? 0 : prefill_replica(prompt, budget, CA + CB);
    const auto t2 = std::chrono::steady_clock::now();
    unsigned err = 0;
    for (int k = 0; k < nk; ++k)
        for (int c = 0; c < NCARD; ++c) {
            CardBuf& bb = k ? *cbh_[c] : *primary[c];
            ck(cudaSetDevice(bb.dev), "set");
            ck(cudaStreamSynchronize(bb.st), "prompt sync");
            err |= reinterpret_cast<const unsigned*>(pf_ctl_[k] + 2 * PF_GROUPS)[c];
        }
    if (copied) finish_replica(cur_, copied);
    const auto t3 = std::chrono::steady_clock::now();
    if (env_int("FNX_NANO_STAGES", 0) == 1) {
        auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(stderr, "prompt pass of %d + %d rows: embeddings %.2f ms, enqueue %.2f ms, then the cards %.2f ms\n", CA, CB, ms(t0, t1),
                     ms(t1, t2), ms(t2, t3));
        nano_stage_report();
    }
    if (!cbp_.empty() && env_flag("FNX_MIX_TRACE"))
        std::fprintf(stderr, "mix pass %d %d %.3f %.3f\n", CA + CB, mixed_windows,
                     std::chrono::duration<double, std::milli>(t2 - t0).count(),
                     std::chrono::duration<double, std::milli>(t3 - t0).count());
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("prefill: ") + e);
    pending_ = a;
    pending_.insert(pending_.end(), b.begin(), b.end());
    commit(CA + CB);
}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    nano_prefill(tokens, after, false);
}

void Engine::nano_prefill(const std::vector<int>& tokens, int after, bool reference, int prompt, int budget) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    const size_t nt = tokens.size();
    if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft block needs the token after the last row");
    const int base = pos_;
    // passes of two NANO_PFR-row chunks; the last pass's rows split evenly (a lone chunk under two windows' rows). With
    // FNX_NANO_STAGES=1, lone chunks: the stage marks time one chunk's stages without the other's beside them. On two
    // cards with experts in RAM (an ExpertCache), a lone remainder of at most 2,048 rows (the old chunk size, where a
    // pass's two chunks would double the cold experts read from host memory without hiding a full chunk's sum
    // exchange) stays one chunk; longer remainders split into two chunks that overlap the sums with compute
    const bool lone = env_int("FNX_NANO_STAGES", 0) == 1;
    const bool ram_experts = NCARD == 2 && m_.cards[0].ec.n_slots > 0;
    for (size_t i = 0, e = 0; i < nt; i = e) {
        const size_t left = nt - i;
        size_t ca, cb;
        if (lone) ca = std::min(left, (size_t) NANO_PFR), cb = 0;
        else if (left >= (size_t) 2 * NANO_PFR) ca = cb = NANO_PFR;
        else if (ram_experts && left <= (size_t) 2048) ca = left, cb = 0;
        else if (left < (size_t) 2 * MAXT) ca = left, cb = 0;
        else ca = (left + 1) / 2, cb = left - ca;
        e = i + ca + cb;
        const auto at = tokens.begin() + (long) i;
        nano_prompt_pass(std::vector<int>(at, at + (long) ca), std::vector<int>(at + (long) ca, at + (long) (ca + cb)),
                         mtp_ && !reference ? (e < nt ? tokens[e] : after) : -1, prompt, budget);
        if (mtp_ && reference)   // pair each hfin with the next token, one decode window at a time
            for (int k = 0; k < (cb ? 2 : 1); ++k) {
                const size_t c0 = i + (k ? ca : 0), c1 = k ? e : i + ca;
                for (size_t g = c0; g < c1; g += MAXT) {
                    const size_t ge = std::min(c1, g + MAXT);
                    std::vector<int> next(tokens.begin() + (long) g + 1, tokens.begin() + (long) std::min(nt, ge + 1));
                    if (ge == nt) next.push_back(after);
                    std::vector<const float*> src;
                    for (int c = 0; c < NCARD; ++c) src.push_back((k ? cbh_ : (cbp_.empty() ? cb_ : cbp_))[c]->hfin + (g - c0) * N);
                    draft_rows(src, (int) next.size(), next, (int) g + base);
                }
            }
        if (mtp_) lanes_[cur_].draft_after = e < nt ? tokens[e] : after;
        if (on_prefill_chunk) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
