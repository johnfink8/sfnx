// tools/chonk_mtp_draft_test: the MTP draft layer's forward, checked against a host reference, and (with MTP_REAL) the
// draft driven the way the speculative server drives it, on a real prompt through the trunk.
//
//   bin/chonk_mtp_draft_test --synthetic [--dev D]
//       Builds a draft layer with synthetic weights (the shard's shapes), runs two chained steps on the cards, and
//       compares each step's output hidden with a host reference that does the same arithmetic in double from the same
//       weights: the block's graph, the two RMS norms at the input, the attention over the layer's own f16 KV, the
//       router's sigmoid/top-10/normalise/scale, the MXFP4 experts, the shared expert and the last norm.
//
//   bin/chonk_mtp_draft_test --real MODEL.gguf MTP.gguf --prompt FILE [--max-new N] [--k K] [--gpus 1,2] [--mtp-dev D]
//                          [--check]
//       Reads the prompt through the trunk (Forward) and primes the draft's KV from the trunk's own reads, then decodes
//       greedily the way tools/chonk_serve.cpp does -- a verify window whose first row is the pending token and whose
//       rest are the draft's chain -- and reports drafts/round, the share that stood (overall and by position), and
//       tokens/round; with --check it repeats the whole prompt sequentially and compares the two token streams.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../src/chonk_mtp_draft.cuh"
#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include "ref_tokens.hpp"

#ifdef MTP_REAL
#include "../src/chonk_mtp.cuh"

namespace {

using namespace fnx;
using namespace fnx::chonk;
using fnx::chonk::Forward;
using fnx::chonk::Mtp;
using fnx::chonk::MtpCards;

double ms_since(const std::chrono::steady_clock::time_point& t0);

int mtp_head_cb(void* ctx, const float* h) { return ((Forward*) ctx)->head_argmax(h); }
void mtp_embed_cb(void* ctx, int tok) { ((Mtp*) ctx)->embed(tok); }

std::vector<int> parse_devs(const std::string& s) {
    std::vector<int> d;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t c = s.find(',', p);
        const std::string one = s.substr(p, c == std::string::npos ? std::string::npos : c - p);
        if (!one.empty()) d.push_back(std::stoi(one));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return d;
}

struct Stats {
    long rounds = 0, chains = 0, offered = 0, stood = 0;
    long pos_off[16] = {}, pos_ok[16] = {};
    double verify_ms = 0, draft_ms = 0, prime_ms = 0;
};

// The draft's KV for [pos0, pos0 + n) from the pass that just ran: slot pos0 + t pairs the token fed there with the read
// one position below it (mtp_prime's pairing), so x[t] is prev (the read at pos0 - 1) for the first row and the pass's
// rows for the rest; prev comes back as the read at pos0 + n - 1.
void prime_chunk(Forward& fwd, MtpCards& mc, const fnx::Gguf* trunk, const int* toks, int n, int pos0, Stats& st,
                 std::vector<float>& prev) {
    const auto t0 = std::chrono::steady_clock::now();
    const int t0row = pos0 > 0 && prev.empty() ? 1 : 0;   // a reused prefix: the read below pos0 is not ours, skip the slot
    std::vector<float> x((size_t) n * MTP_N, 0.f);
    std::vector<float> one;
    if (t0row == 0 && !prev.empty()) std::memcpy(x.data(), prev.data(), (size_t) MTP_N * sizeof(float));
    for (int t = 1; t < n; ++t) {
        fwd.hidden(t - 1, one);
        std::memcpy(x.data() + (size_t) t * MTP_N, one.data(), (size_t) MTP_N * sizeof(float));
    }
    for (int t = t0row; t < n; t += MTP_PRIME) {
        const int m2 = std::min(MTP_PRIME, n - t);
        mtp_prime(mc, trunk, toks + t, x.data() + (size_t) t * MTP_N, m2, pos0 + t);
    }
    fwd.hidden(n - 1, prev);
    st.prime_ms += ms_since(t0);
}

// Sequential greedy decode: the baseline stream and its rate, on the same Forward (reset by the caller).
std::vector<int> arm_sequential(Forward& fwd, const std::vector<int>& prompt, int max_new, double& ms_out) {
    fwd.reset();
    for (size_t i = 0; i < prompt.size();) {
        const int n = (int) std::min<size_t>(64, prompt.size() - i);
        fwd.rows(prompt.data() + i, n);
        i += (size_t) n;
    }
    int pos = (int) prompt.size();
    std::vector<int> out;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < max_new; ++i) {
        const int id = fwd.argmax();
        out.push_back(id);
        fwd.token(id, pos++);
    }
    ms_out = ms_since(t0);
    return out;
}

// The draft's own candidates: the head pass, then the trunk head's k best over it (chonk_forward.cu's head_topk).
struct HeadCtx {
    Forward* fwd = nullptr;
    std::vector<int> ids;
    std::vector<float> vals;
    std::vector<int> first_ids;   // the chain's first step: its own top-k
    int nhead = 0;                // head passes since the caller reset it
    int k = 3;
};

int head_topk_cb(void* ctx, const float* h) {
    HeadCtx* c = (HeadCtx*) ctx;
    c->fwd->head_argmax(h);
    c->fwd->head_topk(c->k, c->ids, c->vals);
    if (c->nhead++ == 0) c->first_ids = c->ids;
    return c->ids.empty() ? -1 : c->ids[0];
}

// Acceptance: the draft's argmax at a real position against the trunk's own next token there, over natural text, with
// no verify window in the loop -- the question the chain's economics turn on (a linear chain needs the exact token).
int accept_mode(const std::string& model, const std::string& mtp_path, const std::string& prompt_path,
                const std::vector<int>& devs, int mtp_dev, int n_pos, int max_pos, bool trace, int chain_k) {
    fnx::Gguf g(model);
    fnx::Gguf shard(mtp_path);
    const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
    fnx::chonk::check_tensors(g, geo);
    const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
    std::vector<int> prompt = ref_tokens(prompt_path.c_str());
    n_pos = std::min(n_pos, (int) prompt.size() - fnx::chonk::MTP_PRIME - 2);
    if (n_pos < 32) throw std::runtime_error("--npos too small for the prompt");
    n_pos -= n_pos % fnx::chonk::MTP_PRIME;
    Forward fwd(g, geo, plan, devs, max_pos);
    fnx::chonk::MtpPlan mp = fnx::chonk::plan_mtp(shard, g, {mtp_dev}, std::min(max_pos, fnx::chonk::MTP_MAXCTX));
    std::unique_ptr<Mtp> m = Mtp::load(shard, mp);
    MtpCards mc = mtp_cards(*m);
    std::printf("%s", m->report().c_str());

    fwd.reset();
    m->reset();
    HeadCtx hc;
    hc.fwd = &fwd;
    hc.k = 3;
    long n = 0, top1 = 0, top3 = 0, t3_in[3] = {0, 0, 0}, self_ok = 0;
    long pos_off[8] = {}, pos_ok[8] = {};
    double draft_ms = 0, prime_ms = 0, verify_ms = 0;
    const int P = fnx::chonk::MTP_PRIME;
    std::vector<float> hv((size_t) (P + 1) * fnx::chonk::MTP_N, 0.f);   // hv[0]: the read at i - 1
    std::vector<float> x((size_t) P * fnx::chonk::MTP_N);
    for (int i = 0; i + P <= n_pos; i += P) {
        std::vector<int> rows(prompt.begin() + i, prompt.begin() + i + P);
        auto t0 = std::chrono::steady_clock::now();
        const std::vector<int> o = fwd.verify(rows);
        verify_ms += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        // the reads, in order: hv[t + 1] is the read at i + t
        for (int t = 0; t < P; ++t) {
            std::vector<float> one;
            fwd.hidden(t, one);
            std::memcpy(hv.data() + (size_t) (t + 1) * fnx::chonk::MTP_N, one.data(),
                        (size_t) fnx::chonk::MTP_N * sizeof(float));
        }
        // the draft's KV: slot i + t from the token at i + t and the read one position below it
        for (int t = 0; t < P; ++t)
            std::memcpy(x.data() + (size_t) t * fnx::chonk::MTP_N, hv.data() + (size_t) t * fnx::chonk::MTP_N,
                        (size_t) fnx::chonk::MTP_N * sizeof(float));
        fnx::chonk::mtp_prime(mc, &g, rows.data(), x.data(), P, i);
        prime_ms += ms_since(t0);
        for (int t = 0; t < P; ++t) {
            // the trunk's own head over the trunk's own read at this row: if that is not the row's token, the read (or
            // the head) is wrong, not the draft
            {
                const int want = fwd.head_argmax(hv.data() + (size_t) (t + 1) * fnx::chonk::MTP_N);
                if (want == o[(size_t) t]) ++self_ok;
            }
            // the MTP's input at a position is [ h one below ; e(the token there) ]: from the read at i + t and the
            // trunk's token at i + t + 1 it drafts the token after that, i.e. o[t + 1]
            const int kk = std::min(chain_k, P - 1 - t);
            int out[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            hc.nhead = 0;
            t0 = std::chrono::steady_clock::now();
            mtp_chain(mc, mtp_embed_cb, m.get(), head_topk_cb, &hc, o[(size_t) t],
                      hv.data() + (size_t) (t + 1) * fnx::chonk::MTP_N, i + t + 1, kk, out);
            draft_ms += ms_since(t0);
            ++n;
            for (int j = 0; j < kk; ++j) {
                ++pos_off[j];
                if (out[j] == o[(size_t) (t + 1 + j)]) ++pos_ok[j];
            }
            if (out[0] == o[(size_t) (t + 1)]) ++top1;
            for (int j = 0; j < (int) hc.first_ids.size(); ++j)
                if (hc.first_ids[(size_t) j] == o[(size_t) (t + 1)]) {
                    ++top3;
                    ++t3_in[j];
                    break;
                }
            if (trace && n <= 12)
                std::fprintf(stderr,
                             "pos %4d: trunk %6d / next %6d, draft %6d (%s), draft top3 %d %d %d (logits %.2f %.2f "
                             "%.2f)\n",
                             i + t, o[(size_t) t], o[(size_t) (t + 1)], out[0],
                             out[0] == o[(size_t) (t + 1)] ? "stand" : "no", hc.first_ids[0], hc.first_ids[1],
                             hc.first_ids[2], hc.vals[0], hc.vals[1], hc.vals[2]);
        }
        fwd.commit(P);
        std::memcpy(hv.data(), hv.data() + (size_t) P * fnx::chonk::MTP_N, (size_t) fnx::chonk::MTP_N * sizeof(float));
    }
    std::printf("accept: %ld positions of natural text (prompt %s), the draft for the token after the pending one: "
                "top-1 %.1f%% (%ld), top-3 %.1f%% (%ld: at 1st/2nd/3rd %ld/%ld/%ld)\n",
                n, prompt_path.c_str(), 100.0 * (double) top1 / (double) n, top1, 100.0 * (double) top3 / (double) n,
                top3, t3_in[0], t3_in[1], t3_in[2]);
    std::printf("accept: the trunk's own head over the trunk's own read at the same rows: %.1f%% (%ld of %ld)\n",
                100.0 * (double) self_ok / (double) n, self_ok, n);
    std::printf("chain: by step:");
    double prod = 1.0, survival = 1.0;
    for (int j = 0; j < chain_k; ++j) {
        const double p = pos_off[j] > 0 ? (double) pos_ok[j] / (double) pos_off[j] : 0.0;
        std::printf(" %d:%.1f%% (%ld/%ld)", j + 1, 100.0 * p, pos_ok[j], pos_off[j]);
        survival *= p;
        prod += survival;
    }
    std::printf("\nchain: expected tokens a round from these rates (1 + the sum of the products): %.2f\n", prod);
    std::printf("accept: %.2f ms a draft step (its own weights, %ld steps), %.1f ms a %d-row verify, %.2f ms a %d-row "
                "prime\n",
                draft_ms / (double) n, n, verify_ms / (double) (n / P), P, prime_ms / (double) (n / P), P);
    return 0;
}

int real_mode(const std::string& model, const std::string& mtp_path, const std::string& prompt_path,
              const std::vector<int>& devs, int mtp_dev, int max_new, int k, int max_pos, bool check) {
    fnx::Gguf g(model);
    fnx::Gguf shard(mtp_path);
    const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
    fnx::chonk::check_tensors(g, geo);
    const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
    std::vector<int> prompt = ref_tokens(prompt_path.c_str());
    std::printf("chonk_mtp_draft_test: %zu prompt tokens, %d cards, max_new %d, k %d (max_pos %d)\n", prompt.size(),
                (int) devs.size(), max_new, k, max_pos);

    Forward fwd(g, geo, plan, devs, max_pos);
    fnx::chonk::MtpPlan mp = fnx::chonk::plan_mtp(shard, g, {mtp_dev}, std::min(max_pos, fnx::chonk::MTP_MAXCTX));
    std::unique_ptr<Mtp> m = Mtp::load(shard, mp);
    MtpCards mc = mtp_cards(*m);
    std::printf("%s", m->report().c_str());

    double seq_ms = 0;
    std::vector<int> seq = check ? arm_sequential(fwd, prompt, max_new + 1, seq_ms) : std::vector<int>();

    // ---- the speculative arm ---------------------------------------------------------------------------------------
    fwd.reset();
    m->reset();
    Stats st;
    std::vector<float> prev_h;
    for (size_t i = 0; i < prompt.size();) {
        const int n = (int) std::min<size_t>(64, prompt.size() - i);
        fwd.rows(prompt.data() + i, n);
        prime_chunk(fwd, mc, &g, prompt.data() + i, n, (int) i, st, prev_h);
        i += (size_t) n;
    }
    int pos = (int) prompt.size();          // fed positions
    int pending = fwd.argmax();             // the first reply token, the head's over the prompt's last read
    std::vector<int> em;                    // the emitted stream
    em.push_back(pending);
    std::vector<float> h = prev_h;          // the trunk's read at pos - 1 (the prompt pass's last row)

    const auto t_dec = std::chrono::steady_clock::now();
    while ((int) em.size() < max_new) {
        const int room = std::min(max_pos - pos, max_new - (int) em.size());
        if (room < 1) break;
        const int want = std::min(k, room - 1);
        std::vector<int> out((size_t) std::max(1, want));
        std::vector<int> drafts;
        if (want >= 1) {
            const auto t0 = std::chrono::steady_clock::now();
            mtp_chain(mc, mtp_embed_cb, m.get(), mtp_head_cb, &fwd, pending, h.data(), pos, want, out.data());
            st.draft_ms += ms_since(t0);
            ++st.chains;
            drafts.assign(out.begin(), out.begin() + want);
        }
        std::vector<int> rows;
        rows.push_back(pending);
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        const auto t1 = std::chrono::steady_clock::now();
        const std::vector<int> o = fwd.verify(rows);
        st.verify_ms += ms_since(t1);
        int n = 1;
        while (n < (int) rows.size() && rows[(size_t) n] == o[(size_t) n - 1]) ++n;
        ++st.rounds;
        for (int j = 1; j < (int) rows.size() && j < 16; ++j) {
            ++st.pos_off[j];
            if (j < n) ++st.pos_ok[j];
        }
        st.offered += (long) rows.size() - 1;
        st.stood += n - 1;
        if (check && (int) (em.size() + (size_t) n) <= (int) seq.size()) {
            for (int j = 0; j < n; ++j)
                if (seq[em.size() - 1 + (size_t) j] != o[(size_t) j])
                    std::fprintf(stderr, "stream mismatch at %zu: seq %d, spec %d\n", em.size() - 1 + (size_t) j,
                                 seq[em.size() - 1 + (size_t) j], o[(size_t) j]);
        }
        for (int j = 0; j < n; ++j) em.push_back(o[(size_t) j]);
        if ((int) em.size() > max_new) em.resize((size_t) max_new);
        fwd.commit(n);
        const int pos0 = pos;
        // the committed rows: their K/V for the draft, and the last one's read for the next chain
        prime_chunk(fwd, mc, &g, rows.data(), n, pos0, st, h);
        pos += n;
        pending = o[(size_t) n - 1];
        if (n < (int) rows.size()) {
            // the window ran past what stood: the state is at pos - 1 and the draft's cache holds rows above it, which
            // the next chain's appends overwrite
        }
    }
    const double dec_ms = ms_since(t_dec);
    const int produced = (int) em.size();
    std::printf("spec: %ld rounds, %d tokens, %.2f tok/round, %.2f drafts/round, %ld chains, %.1f%% of drafts stood\n",
                st.rounds, produced, (double) produced / (double) std::max(1L, st.rounds),
                (double) st.offered / (double) std::max(1L, st.rounds), st.chains,
                100.0 * (double) st.stood / (double) std::max(1L, st.offered));
    std::printf("spec: by draft position:");
    for (int j = 1; j < 16; ++j)
        if (st.pos_off[j] > 0)
            std::printf(" %d:%.0f%%", j, 100.0 * (double) st.pos_ok[j] / (double) st.pos_off[j]);
    std::printf("\n");
    std::printf("spec: %.1f ms (decode), %.2f tok/s; verify %.1f ms, draft chain %.1f ms, prime %.1f ms\n", dec_ms,
                produced * 1000.0 / dec_ms, st.verify_ms, st.draft_ms, st.prime_ms);
    if (check) {
        std::printf("sequential: %zu tokens, %.1f ms, %.2f tok/s\n", seq.size(), seq_ms, seq.size() * 1000.0 / seq_ms);
        const size_t n = std::min(seq.size(), em.size());
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i)
            if (seq[i] != em[i]) ++bad;
        std::printf("stream: %zu of %zu compared, %zu differ -> %s\n", n, seq.size(), bad, bad == 0 ? "IDENTICAL" : "DIFFERS");
        if (bad != 0) return 1;
    }
    return 0;
}

}  // namespace
#endif

namespace {

using namespace fnx;
using namespace fnx::chonk;

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

float h2f(uint16_t h) {
    __half v;
    std::memcpy(&v, &h, sizeof v);
    return __half2float(v);
}

uint16_t f2h(float f) {
    const __half v = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// ---- the host reference of one step --------------------------------------------------------------------------------
// The same graph as mtp_step, in double, from the same weights (f16-rounded where the cards' are f16, the same MXFP4
// bytes where they are MXFP4), with its own copy of the layer's KV cache.
struct Ref {
    int max_pos = 64;
    std::vector<float> enorm, hnorm, attn_norm, ffn_norm, pre_exp, routed_norm, sh_norm;
    std::vector<float> router, router_bias;
    std::vector<uint16_t> eh, wq, wk, wv, wo, lat_down, lat_up, up_sh, down_sh;
    std::vector<uint8_t> up_ex, down_ex;   // 16 experts, MXFP4
    std::vector<__half> kc, vc;            // [256][max_pos]

    void gemv(const std::vector<uint16_t>& w, int n_out, int n_in, const std::vector<double>& x,
              std::vector<double>& y) const {
        y.assign((size_t) n_out, 0.0);
        for (int r = 0; r < n_out; ++r) {
            double s = 0.0;
            const uint16_t* wr = w.data() + (size_t) r * n_in;
            for (int i = 0; i < n_in; ++i) s += (double) h2f(wr[i]) * x[(size_t) i];
            y[(size_t) r] = s;
        }
    }

    static void rms(const std::vector<double>& x, const std::vector<float>& w, double eps, std::vector<double>& y) {
        double s = 0.0;
        for (double v : x) s += v * v;
        const double scale = 1.0 / std::sqrt(s / (double) x.size() + eps);
        y.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = (x[i] * scale) * (double) w[i];
    }

    // squared relu, clamped: elemsqrelu_clamp's 16 * tanh(x/16), relu, square
    static double sqrelu(double x) {
        if (!(x > 0.0)) return 0.0;
        const double t = 16.0 * std::tanh(x / 16.0);
        return t * t;
    }

    void step(int tok, const std::vector<float>& xh, int pos, std::vector<float>& out, int ids[10], float wts[10],
              const std::vector<std::vector<float>>& emb) {
        // the embedding is the caller's (synthetic: a random row a token; real: the trunk's row)
        std::vector<double> e(emb[(size_t) tok].begin(), emb[(size_t) tok].end());
        std::vector<double> h(xh.begin(), xh.end());
        std::vector<double> en, hn;
        rms(e, enorm, MTP_EPS, en);
        rms(h, hnorm, MTP_EPS, hn);
        std::vector<double> cat(2 * (size_t) MTP_N);
        for (int i = 0; i < MTP_N; ++i) {
            cat[(size_t) i] = en[(size_t) i];
            cat[(size_t) MTP_N + i] = hn[(size_t) i];
        }
        std::vector<double> x, cur, q, k, v, att, wor, res, rt, latent, ln, upd, sh;
        gemv(eh, MTP_N, 2 * MTP_N, cat, x);
        rms(x, attn_norm, MTP_EPS, cur);
        gemv(wq, MTP_HEADS * MTP_HDIM, MTP_N, cur, q);
        gemv(wk, MTP_HDIM, MTP_N, cur, k);
        gemv(wv, MTP_HDIM, MTP_N, cur, v);
        for (int d = 0; d < MTP_HDIM; ++d) {
            kc[(size_t) d * max_pos + pos] = __float2half_rn((float) k[(size_t) d]);
            vc[(size_t) d * max_pos + pos] = __float2half_rn((float) v[(size_t) d]);
        }
        // attention: 16 heads of 256, one KV head, causal
        att.assign((size_t) MTP_HEADS * MTP_HDIM, 0.0);
        std::vector<double> pr((size_t) pos + 1);
        for (int hh = 0; hh < MTP_HEADS; ++hh) {
            double mx = -INFINITY;
            for (int p = 0; p <= pos; ++p) {
                double s = 0.0;
                for (int d = 0; d < MTP_HDIM; ++d)
                    s += q[(size_t) hh * MTP_HDIM + d] * (double) __half2float(kc[(size_t) d * max_pos + p]);
                s *= 1.0 / 16.0;
                pr[(size_t) p] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int p = 0; p <= pos; ++p) {
                pr[(size_t) p] = std::exp(pr[(size_t) p] - mx);
                sum += pr[(size_t) p];
            }
            for (int p = 0; p <= pos; ++p) pr[(size_t) p] /= sum;
            for (int d = 0; d < MTP_HDIM; ++d) {
                double a = 0.0;
                for (int p = 0; p <= pos; ++p) a += pr[(size_t) p] * (double) __half2float(vc[(size_t) d * max_pos + p]);
                att[(size_t) hh * MTP_HDIM + d] = a;
            }
        }
        gemv(wo, MTP_N, MTP_HEADS * MTP_HDIM, att, wor);
        res.resize((size_t) MTP_N);
        for (int i = 0; i < MTP_N; ++i) res[(size_t) i] = x[(size_t) i] + wor[(size_t) i];
        rms(res, ffn_norm, MTP_EPS, cur);
        rms(x, pre_exp, MTP_EPS, rt);
        // router: sigmoid(dot) + bias, top-10 by (score desc, id asc), normalised over the selected, scaled
        std::vector<double> prob(MTP_EXPERTS), sel(MTP_EXPERTS);
        for (int e2 = 0; e2 < MTP_EXPERTS; ++e2) {
            double s = 0.0;
            for (int i = 0; i < MTP_N; ++i) s += (double) router[(size_t) e2 * MTP_N + i] * rt[(size_t) i];
            const double p = 1.0 / (1.0 + std::exp(-s));
            prob[(size_t) e2] = p;
            sel[(size_t) e2] = p + (double) router_bias[(size_t) e2];
        }
        for (int r = 0; r < MTP_TOPK; ++r) {
            int best = -1;
            for (int e2 = 0; e2 < MTP_EXPERTS; ++e2) {
                if (sel[(size_t) e2] == -INFINITY) continue;
                if (best < 0 || sel[(size_t) e2] > sel[(size_t) best]) best = e2;
            }
            ids[r] = best;
            sel[(size_t) best] = -INFINITY;
        }
        {
            double sum = 0.0;
            for (int r = 0; r < MTP_TOPK; ++r) sum += prob[(size_t) ids[r]];
            const double den = std::max(sum, 6.103515625e-5);
            for (int r = 0; r < MTP_TOPK; ++r) wts[r] = (float) (prob[(size_t) ids[r]] / den * (double) MTP_SCALE);
        }
        gemv(lat_down, MTP_LAT, MTP_N, rt, latent);
        // the routed pair, on the same MXFP4 bytes
        std::vector<double> accum((size_t) MTP_LAT, 0.0);
        for (int r = 0; r < MTP_TOPK; ++r) {
            const uint8_t* bu = up_ex.data() + (size_t) ids[r] * (size_t) exp_stride(4096, 768);
            std::vector<double> gu((size_t) 4096, 0.0);
            for (int row = 0; row < 4096; ++row) {
                const uint8_t* rp = bu + (size_t) row * 24 * sizeof(mxfp4_block);
                double s = 0.0;
                for (int kb = 0; kb < 768 / 32; ++kb) {
                    mxfp4_block blk;
                    std::memcpy(&blk, rp + (size_t) kb * sizeof blk, sizeof blk);
                    float dq[32];
                    mxfp4_dequant_block(blk, dq);
                    for (int j = 0; j < 32; ++j) s += (double) dq[j] * latent[(size_t) kb * 32 + j];
                }
                gu[(size_t) row] = sqrelu(s);
            }
            const uint8_t* bd = down_ex.data() + (size_t) ids[r] * (size_t) exp_stride(768, 4096);
            for (int row = 0; row < MTP_LAT; ++row) {
                const uint8_t* rp = bd + (size_t) row * 128 * sizeof(mxfp4_block);
                double s = 0.0;
                for (int kb = 0; kb < 4096 / 32; ++kb) {
                    mxfp4_block blk;
                    std::memcpy(&blk, rp + (size_t) kb * sizeof blk, sizeof blk);
                    float dq[32];
                    mxfp4_dequant_block(blk, dq);
                    for (int j = 0; j < 32; ++j) s += (double) dq[j] * gu[(size_t) kb * 32 + j];
                }
                accum[(size_t) row] += (double) wts[r] * s;
            }
        }
        rms(accum, routed_norm, MTP_EPS, ln);
        gemv(lat_up, MTP_N, MTP_LAT, ln, upd);
        std::vector<double> shu, shd;
        gemv(up_sh, 4096, MTP_N, cur, shu);
        for (double& v2 : shu) v2 = sqrelu(v2);
        gemv(down_sh, MTP_N, 4096, shu, shd);
        std::vector<double> o((size_t) MTP_N);
        for (int i = 0; i < MTP_N; ++i) o[(size_t) i] = res[(size_t) i] + upd[(size_t) i] + shd[(size_t) i];
        std::vector<double> fin;
        rms(o, sh_norm, MTP_EPS, fin);
        out.assign((size_t) MTP_N, 0.f);
        for (int i = 0; i < MTP_N; ++i) out[(size_t) i] = (float) fin[(size_t) i];
    }

    static size_t exp_stride(int rows, int cols) { return (size_t) rows * (size_t) (cols / 32) * sizeof(mxfp4_block); }
};

// ---- the synthetic layer -------------------------------------------------------------------------------------------
struct Synth {
    MtpCards mc;
    Ref ref;
    std::vector<std::vector<float>> emb;   // [n_tok][N] the synthetic embedding rows
    std::vector<void*> dev;                // everything to free

    void* dalloc(size_t bytes) {
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), "synthetic cudaMalloc");
        dev.push_back(p);
        return p;
    }
    float* dfloat(size_t n) { return (float*) dalloc(n * sizeof(float)); }

    template <class T>
    void dupload(T* dst, const std::vector<T>& src) {
        ck(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), "synthetic upload");
    }

    void f16_to_dev(MtpLin& lin, std::vector<uint16_t>& host, int n_out, int n_in, uint32_t type = T_F16) {
        lin.w = dalloc(host.size() * sizeof(uint16_t));
        lin.n_out = n_out;
        lin.n_in = n_in;
        lin.type = type;
        lin.stride = 0;
        dupload((uint16_t*) lin.w, host);
    }
};

int synthetic(int dev_id, unsigned seed) {
    std::mt19937 rng(seed);
    auto u = [&](double half) {
        std::uniform_real_distribution<double> d(-half, half);
        return d(rng);
    };
    Synth s;
    Ref& r = s.ref;
    r.max_pos = 64;
    // the weights: f16-rounded on both sides, so the reference's f32 arithmetic sees the cards' values
    auto f16_vec = [&](size_t n, double half) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            const float f = h2f(f2h((float) u(half)));
            v[i] = f2h(f);
        }
        return v;
    };
    auto norm_vec = [&](int n) {
        std::vector<float> v((size_t) n);
        for (int i = 0; i < n; ++i) v[(size_t) i] = 1.0f + 0.1f * (float) u(1.0);
        return v;
    };
    r.enorm = norm_vec(MTP_N);
    r.hnorm = norm_vec(MTP_N);
    r.attn_norm = norm_vec(MTP_N);
    r.ffn_norm = norm_vec(MTP_N);
    r.pre_exp = norm_vec(MTP_N);
    r.routed_norm = norm_vec(MTP_LAT);
    r.sh_norm = norm_vec(MTP_N);
    const double q = 0.02;
    r.eh = f16_vec((size_t) MTP_N * 2 * MTP_N, q);
    r.wq = f16_vec((size_t) MTP_HEADS * MTP_HDIM * MTP_N, q);
    r.wk = f16_vec((size_t) MTP_HDIM * MTP_N, q);
    r.wv = f16_vec((size_t) MTP_HDIM * MTP_N, q);
    r.wo = f16_vec((size_t) MTP_N * MTP_HEADS * MTP_HDIM, q);
    r.lat_down = f16_vec((size_t) MTP_LAT * MTP_N, 0.05);
    r.lat_up = f16_vec((size_t) MTP_N * MTP_LAT, 0.05);
    r.up_sh = f16_vec((size_t) MTP_FF * MTP_N, q);
    r.down_sh = f16_vec((size_t) MTP_N * MTP_FF, q);
    // 16 experts (the bias below pins the router's top-10 inside them), the routed pair's MXFP4 bytes
    const size_t up_e = Ref::exp_stride(4096, 768), dn_e = Ref::exp_stride(768, 4096);
    r.up_ex.assign(16 * up_e, 0);
    r.down_ex.assign(16 * dn_e, 0);
    for (size_t i = 0; i < r.up_ex.size(); ++i) r.up_ex[i] = (uint8_t) (rng() & 0xFF);
    for (size_t i = 0; i < r.down_ex.size(); ++i) r.down_ex[i] = (uint8_t) (rng() & 0xFF);
    // every block's scale: E8M0 127 is 2^-1, so a random nibble byte is a finite value (255 would be 2^127)
    for (size_t e = 0; e < 16; ++e) {
        for (size_t kb = 0; kb < up_e / sizeof(mxfp4_block); ++kb) r.up_ex[e * up_e + kb * sizeof(mxfp4_block)] = 127;
        for (size_t kb = 0; kb < dn_e / sizeof(mxfp4_block); ++kb) r.down_ex[e * dn_e + kb * sizeof(mxfp4_block)] = 127;
    }
    r.router.assign((size_t) MTP_EXPERTS * MTP_N, 0.f);
    for (auto& v : r.router) v = (float) u(0.02);
    r.router_bias.assign((size_t) MTP_EXPERTS, -8.f);
    for (int e = 0; e < 10; ++e) r.router_bias[(size_t) e] = 8.f;
    r.kc.assign((size_t) 256 * r.max_pos, __float2half_rn(0.f));
    r.vc.assign((size_t) 256 * r.max_pos, __float2half_rn(0.f));

    ck(cudaSetDevice(dev_id), "cudaSetDevice");
    MtpCard b;
    b.card = 0;
    b.dev = dev_id;
    ck(cudaStreamCreate(&b.stream), "stream");
    MtpWeights& w = b.w;
    w.enorm = s.dfloat(MTP_N);
    w.hnorm = s.dfloat(MTP_N);
    w.attn_norm = s.dfloat(MTP_N);
    w.ffn_norm = s.dfloat(MTP_N);
    w.ffn_pre_exp_norm = s.dfloat(MTP_N);
    w.routed_norm = s.dfloat(MTP_LAT);
    w.shared_head_norm = s.dfloat(MTP_N);
    s.dupload((float*) w.enorm, r.enorm);
    s.dupload((float*) w.hnorm, r.hnorm);
    s.dupload((float*) w.attn_norm, r.attn_norm);
    s.dupload((float*) w.ffn_norm, r.ffn_norm);
    s.dupload((float*) w.ffn_pre_exp_norm, r.pre_exp);
    s.dupload((float*) w.routed_norm, r.routed_norm);
    s.dupload((float*) w.shared_head_norm, r.sh_norm);
    s.f16_to_dev(w.eh_proj, r.eh, MTP_N, 2 * MTP_N);
    s.f16_to_dev(w.wq, r.wq, MTP_HEADS * MTP_HDIM, MTP_N);
    s.f16_to_dev(w.wk, r.wk, MTP_HDIM, MTP_N);
    s.f16_to_dev(w.wv, r.wv, MTP_HDIM, MTP_N);
    s.f16_to_dev(w.wo, r.wo, MTP_N, MTP_HEADS * MTP_HDIM);
    s.f16_to_dev(w.latent_down, r.lat_down, MTP_LAT, MTP_N);
    s.f16_to_dev(w.latent_up, r.lat_up, MTP_N, MTP_LAT);
    s.f16_to_dev(w.up_shexp, r.up_sh, MTP_FF, MTP_N);
    s.f16_to_dev(w.down_shexp, r.down_sh, MTP_N, MTP_FF);
    w.router.w = s.dalloc(r.router.size() * sizeof(float));
    w.router.n_out = MTP_EXPERTS;
    w.router.n_in = MTP_N;
    w.router.type = T_F32;
    w.router.stride = 0;
    s.dupload((float*) w.router.w, r.router);
    w.router_bias = s.dfloat(MTP_EXPERTS);
    s.dupload((float*) w.router_bias, r.router_bias);
    w.up_exps.w = s.dalloc(r.up_ex.size());
    w.up_exps.n_out = 4096;
    w.up_exps.n_in = MTP_LAT;
    w.up_exps.type = T_MXFP4;
    w.up_exps.stride = (int64_t) up_e;
    ck(cudaMemcpy((void*) w.up_exps.w, r.up_ex.data(), r.up_ex.size(), cudaMemcpyHostToDevice), "up_ex");
    w.down_exps.w = s.dalloc(r.down_ex.size());
    w.down_exps.n_out = MTP_LAT;
    w.down_exps.n_in = 4096;
    w.down_exps.type = T_MXFP4;
    w.down_exps.stride = (int64_t) dn_e;
    ck(cudaMemcpy((void*) w.down_exps.w, r.down_ex.data(), r.down_ex.size(), cudaMemcpyHostToDevice), "down_ex");
    w.n_ff = 4096;
    w.ff0 = 0;
    b.e = s.dfloat(MTP_N);
    b.en = s.dfloat(MTP_N);
    b.hn = s.dfloat(MTP_N);
    b.x = s.dfloat(MTP_N);
    b.cur = s.dfloat(MTP_N);
    b.q = s.dfloat(MTP_HEADS * MTP_HDIM);
    b.k = s.dfloat(MTP_HDIM);
    b.v = s.dfloat(MTP_HDIM);
    b.att = s.dfloat(MTP_HEADS * MTP_HDIM);
    b.kc = (__half*) s.dalloc((size_t) 256 * r.max_pos * sizeof(__half));
    b.vc = (__half*) s.dalloc((size_t) 256 * r.max_pos * sizeof(__half));
    b.wo = s.dfloat(MTP_N);
    b.res = s.dfloat(MTP_N);
    b.rt = s.dfloat(MTP_N);
    b.rlog = s.dfloat(MTP_EXPERTS);
    b.ids = (int*) s.dalloc(MTP_TOPK * sizeof(int));
    b.wts = s.dfloat(MTP_TOPK);
    b.latent = s.dfloat(MTP_LAT);
    b.ln = s.dfloat(MTP_LAT);
    b.gu = s.dfloat(MTP_FF);
    b.accum = s.dfloat(MTP_LAT);
    b.upd = s.dfloat(MTP_N);
    b.out = s.dfloat(MTP_N);
    ck(cudaMemset(b.kc, 0, (size_t) 256 * r.max_pos * sizeof(__half)), "kc");
    ck(cudaMemset(b.vc, 0, (size_t) 256 * r.max_pos * sizeof(__half)), "vc");
    s.mc.max_pos = r.max_pos;
    s.mc.c.push_back(b);

    // two embedding rows, and two chained steps at positions 0 and 1 (the second sees the first's KV)
    s.emb.assign(2, std::vector<float>((size_t) MTP_N));
    for (auto& row : s.emb)
        for (auto& v : row) v = (float) u(1.0);
    const float* emb0 = s.emb[0].data();
    const float* emb1 = s.emb[1].data();
    const int toks[2] = {0, 1};
    ck(cudaMemcpyAsync(s.mc.c[0].e, emb0, MTP_N * sizeof(float), cudaMemcpyHostToDevice, s.mc.c[0].stream), "emb");
    ck(cudaStreamSynchronize(s.mc.c[0].stream), "emb sync");

    std::vector<float> x0((size_t) MTP_N), gh((size_t) MTP_N);
    for (int i = 0; i < MTP_N; ++i) x0[(size_t) i] = 0.3f * std::sin(0.01f * (float) i);
    std::vector<int> ids(10);
    int ref_ids[10];
    float ref_wts[10];
    double worst = 0;
    for (int step = 0; step < 2; ++step) {
        int tok = -1;
        mtp_step(s.mc, x0.data(), step, &tok);
        ck(cudaMemcpyAsync(gh.data(), s.mc.c[0].out, MTP_N * sizeof(float), cudaMemcpyDeviceToHost, s.mc.c[0].stream), "out");
        ck(cudaStreamSynchronize(s.mc.c[0].stream), "out sync");
        std::vector<float> ro;
        std::vector<std::vector<float>> emb2(2, std::vector<float>((size_t) MTP_N));
        emb2[0] = s.emb[0];
        emb2[1] = s.emb[1];
        r.step(toks[step], x0, step, ro, ref_ids, ref_wts, emb2);
        double dmax = 0, rmax = 0;
        int bad = 0;
        for (int i = 0; i < MTP_N; ++i) {
            if (!std::isfinite(gh[(size_t) i]) || !std::isfinite(ro[(size_t) i])) ++bad;
            dmax = std::max(dmax, std::fabs((double) gh[(size_t) i] - (double) ro[(size_t) i]));
            rmax = std::max(rmax, std::fabs((double) ro[(size_t) i]));
        }
        if (bad != 0) std::printf("step %d: %d non-finite values\n", step, bad);
        std::printf("step %d (pos %d): max|gpu - ref| = %.3e, max|ref| = %.3f, step %d router ids 0..9 pinned\n", step, step,
                    dmax, rmax, step);
        worst = std::max(worst, dmax);
        // the chain's next input is this step's output; the next step's embedding is row 1
        std::memcpy(x0.data(), gh.data(), MTP_N * sizeof(float));
        ck(cudaMemcpyAsync(s.mc.c[0].e, emb1, MTP_N * sizeof(float), cudaMemcpyHostToDevice, s.mc.c[0].stream), "emb");
        ck(cudaStreamSynchronize(s.mc.c[0].stream), "emb sync");
    }
    std::printf("synthetic: worst max|gpu - ref| over 2 steps = %.3e %s\n", worst, worst < 2e-3 ? "PASS" : "FAIL");
    for (void* p : s.dev) cudaFree(p);
    cudaStreamDestroy(s.mc.c[0].stream);
    return worst < 2e-3 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int dev_id = 0;
        unsigned seed = 1234;
        bool synth = false;
#ifdef MTP_REAL
        std::string model, mtp_path, prompt_path;
        std::vector<int> devs = {1, 2};
        int mtp_dev = 0, max_new = 64, k = 6, max_pos = 0;
        bool check = false, real = false, accept = false, trace = false;
        int n_pos = 256, chain_k = 4;
#endif
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--synthetic") synth = true;
            else if (a == "--dev" && i + 1 < argc) dev_id = std::atoi(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) seed = (unsigned) std::atoi(argv[++i]);
#ifdef MTP_REAL
            else if (a == "--real") real = true;
            else if (a == "--gpus" && i + 1 < argc) devs = parse_devs(argv[++i]);
            else if (a == "--mtp-dev" && i + 1 < argc) mtp_dev = std::atoi(argv[++i]);
            else if (a == "--prompt" && i + 1 < argc) prompt_path = argv[++i];
            else if (a == "--max-new" && i + 1 < argc) max_new = std::atoi(argv[++i]);
            else if (a == "--k" && i + 1 < argc) k = std::atoi(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::atoi(argv[++i]);
            else if (a == "--check") check = true;
            else if (a == "--accept") accept = true;
            else if (a == "--trace") trace = true;
            else if (a == "--npos" && i + 1 < argc) n_pos = std::atoi(argv[++i]);
            else if (a == "--chain" && i + 1 < argc) chain_k = std::max(1, std::min(std::atoi(argv[++i]), 8));
#endif
            else if (!a.empty() && a[0] != '-') {
#ifdef MTP_REAL
                if ((real || accept) && model.empty()) { model = a; continue; }
                if ((real || accept) && mtp_path.empty()) { mtp_path = a; continue; }
#endif
                std::fprintf(stderr, "chonk_mtp_draft_test: unexpected argument %s\n", a.c_str());
                return 2;
            } else {
                std::fprintf(stderr, "chonk_mtp_draft_test: %s\n", a.c_str());
                std::fprintf(stderr, "usage: --synthetic [--dev D] [--seed S]\n");
#ifdef MTP_REAL
                std::fprintf(stderr, "       --real MODEL.gguf MTP.gguf --prompt FILE [--max-new N] [--k K] [--gpus D,D]\n"
                                     "              [--mtp-dev D] [--max-pos M] [--check]\n");
#endif
                return 2;
            }
        }
#ifdef MTP_REAL
        if (accept) {
            if (model.empty() || mtp_path.empty() || prompt_path.empty()) {
                std::fprintf(stderr, "chonk_mtp_draft_test: --accept MODEL.gguf MTP.gguf --prompt FILE [--npos N]\n");
                return 2;
            }
            if (max_pos <= 0) max_pos = std::max(n_pos + 4096, 8192);
            return accept_mode(model, mtp_path, prompt_path, devs, mtp_dev, n_pos, max_pos, trace, chain_k);
        }
        if (real) {
            if (model.empty() || mtp_path.empty() || prompt_path.empty()) {
                std::fprintf(stderr, "chonk_mtp_draft_test: --real MODEL.gguf MTP.gguf --prompt FILE\n");
                return 2;
            }
            if (max_pos <= 0) max_pos = std::max(max_new + 4096, 8192);
            return real_mode(model, mtp_path, prompt_path, devs, mtp_dev, max_new, k, max_pos, check);
        }
#endif
        if (!synth) {
            std::fprintf(stderr, "chonk_mtp_draft_test: --synthetic or --real\n");
            return 2;
        }
        return synthetic(dev_id, seed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_mtp_draft_test: %s\n", e.what());
        return 1;
    }
}
