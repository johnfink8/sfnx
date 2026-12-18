// Mistral 5 Nano's prompt path: the prompt in chunks of up to NANO_PFR rows, each through the window's layers at once
// (nano_layers without the head: past MAXT rows its matrices are GEMMs, its experts grouped by expert, its indexer and
// attention a window's rows at a time) and committed as a window of that many rows is; with the draft block attached,
// each chunk's rows through it too, a window's rows at a time.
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
}

// the chunk's embeddings (pf_emb_[0], NANO_PFR rows of N), its groups' (position, tag) pairs and the cards' error words
// (pf_ctl_[0]: 2 * PF_GROUPS, then NCARD)
void Engine::prefill_alloc() {
    pf_emb_[0] = halloc<float>((size_t) NANO_PFR * N);
    pf_ctl_[0] = halloc<int>((size_t) 2 * PF_GROUPS + NCARD);
}

void Engine::nano_prompt_chunk(const std::vector<int>& tokens) {
    const int C = (int) tokens.size();
    if (C < 1 || C > NANO_PFR) throw std::runtime_error("prefill: a chunk of 1.." + std::to_string(NANO_PFR) + " rows");
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    if (pos_ + C > max_ctx_) throw Refused("prefill: context full");
    for (int t : tokens)
        if (t >= IMAGE_TOK) throw std::runtime_error("prefill: an image cell (pictures are not wired)");
    arena_churn();
    ensure_pages(pos_ + C);
    const int p0 = pos_;
    const auto t0 = std::chrono::steady_clock::now();
    embed_rows(p0, C, [&](int p) { return tokens[(size_t) (p - p0)]; }, pf_emb_[0], nullptr);
    const unsigned tag = take_tags(1);
    int* hc = pf_ctl_[0];
    const int ng = (C + MAXT - 1) / MAXT;
    for (int g = 0; g < ng; ++g) {
        hc[2 * g] = p0 + g * MAXT;
        hc[2 * g + 1] = (int) tag;
    }
    unsigned* herr = reinterpret_cast<unsigned*>(hc + 2 * PF_GROUPS);
    std::fill(herr, herr + NCARD, 0u);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaMemcpyAsync(b.R, pf_emb_[0], (size_t) C * N * 4, cudaMemcpyHostToDevice, b.st), "prompt rows");
        ck(cudaMemcpyAsync(b.ctl, hc, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "prompt ctl");
        ck(cudaMemcpyAsync(b.pf_ctl, hc, (size_t) 2 * ng * sizeof(int), cudaMemcpyHostToDevice, b.st), "prompt groups");
    }
    const auto t1 = std::chrono::steady_clock::now();
    // the chunk's layers as a graph a chunk size and lane (captured the first time; the uploads above stay outside it)
    const std::vector<int> key = graph_key({cur_});
    if (cb_[0]->pf_graphs[(size_t) C].key != key || !cb_[0]->pf_graphs[(size_t) C].exec) {
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            ck(cudaStreamBeginCapture(b->st, cudaStreamCaptureModeRelaxed), "begin capture");
        }
        nano_layers(
            C, false,
            [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
                gdp_core_pf(b.gin, b.chist[(size_t) l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[(size_t) l], b.xq, b.xtq, b.xtd, b.ctl,
                            b.gdp_prep, b.gdp_o, w.ngh, C, m_.eps, b.st);
            },
            false, false);
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            cudaGraph_t g;
            ck(cudaStreamEndCapture(b->st, &g), "end capture");
            install_graph(b->pf_graphs[(size_t) C], g, key);
        }
    }
    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        ck(cudaGraphLaunch(b.pf_graphs[(size_t) C].exec, b.st), "prompt graph launch");
        ck(cudaMemcpyAsync(&herr[c], err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "prompt err");
    });
    const auto t2 = std::chrono::steady_clock::now();
    unsigned err = 0;
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "set");
        ck(cudaStreamSynchronize(cb_[c]->st), "prompt sync");
        err |= herr[c];
    }
    const auto t3 = std::chrono::steady_clock::now();
    if (env_int("FNX_NANO_STAGES", 0) == 1) {
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::fprintf(stderr, "prompt chunk of %d rows: embeddings %.2f ms, enqueue %.2f ms, then the cards %.2f ms\n", C, ms(t0, t1), ms(t1, t2),
                     ms(t2, t3));
        nano_stage_report();
    }
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("prefill: ") + e);
    pending_ = tokens;
    commit(C);
}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    const size_t nt = tokens.size();
    if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft block needs the token after the last row");
    const int base = pos_;
    // chunks of NANO_PFR rows, the tail in whole 128-row runs, then whole windows' rows, then what is left: at most
    // NANO_PFR / 128 + 128 / MAXT + MAXT - 3 chunk sizes, a graph each
    for (size_t i = 0, e = 0; i < nt; i = e) {
        const size_t left = nt - i;
        e = i + (left >= (size_t) NANO_PFR ? NANO_PFR : left >= 128 ? left / 128 * 128 : left >= (size_t) MAXT ? left / MAXT * MAXT : left);
        nano_prompt_chunk(std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e));
        if (mtp_)   // the draft block reads the chunk's rows (b.hfin), each with the token after it, a window's rows at a time
            for (size_t g = i; g < e; g += MAXT) {
                const size_t ge = std::min(e, g + MAXT);
                std::vector<int> next(tokens.begin() + (long) g + 1, tokens.begin() + (long) std::min(nt, ge + 1));
                if (ge == nt) next.push_back(after);
                std::vector<const float*> src;
                for (CardBuf* b : cb_) src.push_back(b->hfin + (g - i) * N);
                draft_rows(src, (int) next.size(), next, (int) g + base);
            }
        if (on_prefill_chunk) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
