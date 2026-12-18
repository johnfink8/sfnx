// The speculative window's check: Forward::verify() and Forward::commit() against the one-token path, on the real
// model. Four measurements, one flag each (they can be combined; each gets the forward state it needs).
//
//   bin/chonk_spec_test MODEL.gguf --gpus 0,1 [--tokens FILE] [--prompt N] [--max-pos M]
//        [--check] [--commit] [--rate] [--decode N] [--ref FILE.lgr] [--lk K] [--out FILE]
//
// --check   (a) a window's rows, logit for logit, against feeding each row as its own token: the row path's per-row
//               contract (chonk_rows.cuh), now for the rows a window holds. Windows of real text at 2/4/6/8/16 rows,
//               at the prompt's start; the comparison is bit equality per logit, not a tolerance.
// --commit  (b) commit(n) for every n in 1..T: the state a commit leaves must be the state n tokens leave, so the
//               next token's logits must be sequential decode's after the same n tokens -- again bit for bit.
// --rate    (c) a window's cost at 2/4/6/8/16 rows against one row of the one-token path, both on the same prompt
//               prefix, and what each implies at 50/70/90% draft acceptance.
// --decode  (d) speculative greedy decoding over N tokens with src/chonk_lookup.hpp's drafts (real text: the
//               continuation a repeated passage suggests), with the token stream compared to sequential decoding's and,
//               with --ref, to the stream bin/chonk_run wrote.
//
// The prompt is --tokens' ids repeated up to --prompt (default: the file's, up to 512), as chonk_rows64 does; --ref
// takes the .lgr's own prompt instead, so a chonk_run comparison decodes from the prefix chonk_run used.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../src/chonk_forward.hpp"
#include "../src/chonk_lookup.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include "ref_tokens.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::vector<int> parse_gpus(const char* s) {
    std::vector<int> devs;
    const std::string str(s);
    size_t p = 0;
    while (p <= str.size()) {
        const size_t comma = str.find(',', p);
        const std::string one = str.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        if (!one.empty()) devs.push_back(std::stoi(one));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (devs.empty()) throw std::runtime_error("--gpus: no devices");
    return devs;
}

// fnx_logref's .lgr: "LGR1", k, the prompt's ids, the step count, then per step the token, its log-sum-exp and the top
// k ids and logits. Only the prompt and the tokens are read here (the stream is what a decode comparison needs).
struct Lgr {
    std::vector<int> prompt, toks;
};

Lgr read_lgr(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) throw std::runtime_error(std::string(path) + ": cannot open");
    Lgr g;
    char magic[4] = {};
    int32_t k = 0, np = 0, ns = 0;
    auto rd = [&](void* p, size_t n) {
        if (std::fread(p, n, 1, f) != 1) throw std::runtime_error(std::string(path) + ": truncated");
    };
    rd(magic, 4);
    if (std::memcmp(magic, "LGR1", 4) != 0) throw std::runtime_error(std::string(path) + ": not an .lgr file");
    rd(&k, 4);
    rd(&np, 4);
    if (np < 0 || k <= 0 || k > 4096) throw std::runtime_error(std::string(path) + ": bad header");
    g.prompt.resize((size_t) np);
    if (np > 0) rd(g.prompt.data(), (size_t) np * 4);
    rd(&ns, 4);
    if (ns < 0) throw std::runtime_error(std::string(path) + ": bad step count");
    g.toks.resize((size_t) ns);
    std::vector<int32_t> id((size_t) k);
    std::vector<float> v((size_t) k);
    for (int s = 0; s < ns; ++s) {
        int32_t tok = 0;
        float lse = 0;
        rd(&tok, 4);
        rd(&lse, 4);
        rd(id.data(), (size_t) k * 4);
        rd(v.data(), (size_t) k * 4);
        g.toks[(size_t) s] = tok;
    }
    std::fclose(f);
    return g;
}

int argmax_of(const std::vector<float>& v) {
    int b = 0;
    for (int i = 1; i < (int) v.size(); ++i)
        if (v[(size_t) i] > v[(size_t) b]) b = i;
    return b;
}

// the bits two logit vectors differ in, and the largest difference: both are reported, the check is on the first
int diff_bits(const std::vector<float>& a, const std::vector<float>& b, float& worst) {
    int bad = 0;
    worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++bad;
            worst = std::max(worst, std::fabs(a[i] - b[i]));
        }
    }
    return bad;
}

// where two logit vectors differ: the count in each card's half, and the first and last differing index (a difference
// confined to one card's slice is the gather's, or that card's head)
void diff_where(const std::vector<float>& a, const std::vector<float>& b, long& n0, long& n1, int& first, int& last) {
    n0 = n1 = 0;
    first = last = -1;
    const size_t half = a.size() / 2;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
        if (first < 0) first = (int) i;
        last = (int) i;
        (i < half ? n0 : n1)++;
    }
}

// feed a prompt in rows (the prefill) so every check starts from the same state
void feed(fnx::chonk::Forward& f, const std::vector<int>& ids, int n) {
    for (int i = 0; i < n;) {
        const int k = std::min(64, n - i);
        f.rows(ids.data() + i, k);
        i += k;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin", ref_path, out_path;
    std::vector<int> devs{1, 2};
    int n_prompt = 0, max_pos = 2048, n_decode = 0, lk = 15, n_reuse = 0;
    bool check = false, commit_check = false, rate = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--prompt" && i + 1 < argc) n_prompt = std::stoi(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--decode" && i + 1 < argc) n_decode = std::stoi(argv[++i]);
            else if (a == "--reuse" && i + 1 < argc) n_reuse = std::stoi(argv[++i]);
            else if (a == "--lk" && i + 1 < argc) lk = std::stoi(argv[++i]);
            else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
            else if (a == "--check") check = true;
            else if (a == "--commit") commit_check = true;
            else if (a == "--rate") rate = true;
            else if (a == "--help" || a == "-h") {
                std::printf("usage: %s MODEL.gguf --gpus 0,1 [--tokens FILE] [--prompt N] [--max-pos M]\n"
                            "       [--check] [--commit] [--rate] [--decode N] [--ref FILE.lgr] [--lk K] [--out FILE]\n",
                            argv[0]);
                return 0;
            } else if (model.empty()) {
                model = a;
            } else {
                throw std::runtime_error("unexpected argument " + a);
            }
        }
        if (model.empty()) throw std::runtime_error("no model given");
        if (!check && !commit_check && !rate && n_decode <= 0 && n_reuse <= 0)
            throw std::runtime_error("nothing to do: --check, --commit, --rate or --decode N");

        Lgr ref;
        const bool have_ref = !ref_path.empty();
        if (have_ref) ref = read_lgr(ref_path.c_str());

        std::vector<int> file_ids = ref_tokens(tokens.c_str());
        if (have_ref && !ref.prompt.empty()) file_ids = ref.prompt;
        const int want = n_prompt > 0 ? n_prompt : (have_ref ? (int) ref.prompt.size() : 512);
        std::vector<int> prompt;
        prompt.reserve((size_t) want);
        for (int i = 0; i < want; ++i) prompt.push_back(file_ids[(size_t) i % file_ids.size()]);
        if ((int) prompt.size() > max_pos - 64) throw std::runtime_error("--prompt too long for --max-pos");

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
        const int nv = (int) geo.n_vocab;
        std::printf("chonk_spec_test: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %zu card(s), prompt %zu ids, max_pos %d, window <= %d\n", devs.size(), prompt.size(), max_pos,
                    fnx::chonk::kSpecWinMax);
        int failures = 0;

        // ---- (a) a window's rows against the same rows fed one token at a time ---------------------------------
        // The reference is one token() a row over the widest window's rows; a narrower window's rows are its prefix,
        // so one run a start answers every width. The window side verifies each width and abandons it (commit(0)),
        // which leaves the state where it was, so the widths share one prefix feed too.
        if (check) {
            const std::vector<int> widths{2, 4, 6, 8, 16};
            const int maxW = 16;
            std::vector<int> starts{0, 2};
            if ((int) prompt.size() >= maxW + 8) starts.push_back((int) prompt.size() - maxW - 8);
            std::fprintf(stderr, "a: reference\n");
            std::vector<std::vector<float>> ref_lg;   // [start]: maxW rows of nv logits
            std::vector<std::vector<int>> ref_tok;    // [start]: maxW top-1 ids
            {
                fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
                std::vector<float> lg;
                for (size_t s = 0; s < starts.size(); ++s) {
                    std::fprintf(stderr, "a: ref start %d\n", starts[s]);
                    f.reset();
                    feed(f, prompt, starts[s]);
                    std::vector<float> rows((size_t) maxW * (size_t) nv);
                    std::vector<int> toks((size_t) maxW);
                    for (int i = 0; i < maxW; ++i) {
                        f.token(prompt[(size_t) (starts[s] + i)], starts[s] + i);
                        f.logits(lg);
                        if ((int) lg.size() != nv) throw std::runtime_error("logits have the wrong size");
                        std::memcpy(rows.data() + (size_t) i * (size_t) nv, lg.data(), (size_t) nv * sizeof(float));
                        toks[(size_t) i] = argmax_of(lg);
                    }
                    ref_lg.push_back(std::move(rows));
                    ref_tok.push_back(std::move(toks));
                }
            }
            {
                std::fprintf(stderr, "a: window\n");
                fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
                for (size_t s = 0; s < starts.size(); ++s) {
                    f.reset();
                    feed(f, prompt, starts[s]);
                    for (int T : widths) {
                        std::fprintf(stderr, "a: start %d width %d\n", starts[s], T);
                        if (T > maxW) continue;
                        std::vector<int> win(prompt.begin() + starts[s], prompt.begin() + starts[s] + T);
                        const std::vector<int> o = f.verify(win, true);
                        int row_bad = 0, tok_bad = 0;
                        float worst = 0.0f;
                        for (int i = 0; i < T; ++i) {
                            std::vector<float> lg;
                            f.row_logits(i, lg);
                            const size_t off = (size_t) i * (size_t) nv;
                            const std::vector<float> ref(ref_lg[s].begin() + (int64_t) off,
                                                         ref_lg[s].begin() + (int64_t) off + nv);
                            const int bad = diff_bits(ref, lg, worst);
                            if (bad != 0) {
                                long n0 = 0, n1 = 0;
                                int fst = -1, lst = -1;
                                diff_where(ref, lg, n0, n1, fst, lst);
                                std::fprintf(stderr, "    row %d: %d logits differ (card0 %ld, card1 %ld) %d..%d"
                                             " ref[%d] %.6g got %.6g\n", i, bad, n0, n1, fst, lst, fst,
                                             ref[(size_t) fst], lg[(size_t) fst]);
                            }
                            row_bad += bad != 0 ? 1 : 0;
                            if (o[(size_t) i] != ref_tok[s][(size_t) i] || o[(size_t) i] != argmax_of(ref)) ++tok_bad;
                            if (o[(size_t) i] != argmax_of(lg))
                                std::fprintf(stderr, "    row %d: device %d vs gathered %d (the gather, not the pass)\n",
                                             i, o[(size_t) i], argmax_of(lg));
                        }
                        std::printf("  (a) start %3d width %2d: %s (%d of %d rows differ, max|d| %.3e, %d top-1 "
                                    "mismatch)\n",
                                    starts[s], T, row_bad == 0 && tok_bad == 0 ? "bit-identical" : "DIFF", row_bad, T,
                                    worst, tok_bad);
                        failures += (row_bad == 0 && tok_bad == 0) ? 0 : 1;
                        f.commit(0);
                    }
                }
            }
        }

        // ---- (b) commit(n) leaves the state n tokens leave ------------------------------------------------
        if (commit_check) {
            const std::vector<int> widths{2, 4, 6, 8};
            const int start = std::max(0, (int) prompt.size() - 32);
            fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
            f.reset();
            feed(f, prompt, start);
            f.ckpt_reserve(1);
            f.ckpt_save(0);   // the state after `start` tokens (cur_pos_ = start - 1)
            for (size_t wi = 0; wi < widths.size(); ++wi) {
                const int T = widths[wi];
                std::vector<int> win(prompt.begin() + start, prompt.begin() + start + T);
                const int probe = prompt[(size_t) (start + T)];   // the token both paths feed after the check
                for (int n = 1; n <= T; ++n) {
                    // sequential: n tokens one at a time, then the probe token's logits
                    f.ckpt_load(0, start + 1);
                    for (int i = 0; i < n; ++i) f.token(win[(size_t) i], start + i);
                    f.token(probe, start + n);
                    std::vector<float> lg_seq;
                    f.logits(lg_seq);
                    // the chunk path itself over the same n rows: what rows() leaves, no window involved
                    f.ckpt_load(0, start + 1);
                    f.rows(win.data(), n);
                    f.token(probe, start + n);
                    std::vector<float> lg_chunk;
                    f.logits(lg_chunk);
                    // the window: verify all T rows, keep n, then the same probe token
                    f.ckpt_load(0, start + 1);
                    f.verify(win);
                    f.commit(n);
                    f.token(probe, start + n);
                    std::vector<float> lg_win;
                    f.logits(lg_win);
                    float w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                    const int b_sw = diff_bits(lg_seq, lg_win, w1);   // the window against one-token decoding
                    const int b_cw = diff_bits(lg_chunk, lg_win, w2);  // the window against the chunk it ran
                    const int b_sc = diff_bits(lg_seq, lg_chunk, w3);  // one-token decoding against the chunk
                    std::printf("  (b) width %2d commit(%d): window-vs-token %s (%d, %.3e) | window-vs-chunk %s (%d, "
                                "%.3e) | token-vs-chunk %s (%d, %.3e) | next %d\n",
                                T, n, b_sw == 0 ? "=" : "DIFF", b_sw, w1, b_cw == 0 ? "=" : "DIFF", b_cw, w2,
                                b_sc == 0 ? "=" : "DIFF", b_sc, w3, argmax_of(lg_win));
                    failures += (b_sw == 0 && b_cw == 0 && b_sc == 0) ? 0 : 1;
                }
            }
        }

        // ---- (c) the window's cost against one row of the one-token path ----------------------------------
        if (rate) {
            const std::vector<int> widths{2, 4, 6, 8};
            const int start = (int) prompt.size();
            const int steps = 12;
            fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
            f.reset();
            feed(f, prompt, start);
            // one row of the one-token path, at the prompt's end
            {
                double seq_ms = 0;
                int pos = start;
                for (int i = 0; i < steps; ++i) {
                    const auto t0 = Clock::now();
                    f.token(prompt[(size_t) (pos % (int) prompt.size())], pos);
                    const int nt = f.argmax();
                    seq_ms += ms_since(t0);
                    (void) nt;
                    ++pos;
                }
                const double per = seq_ms / steps;
                std::printf("  (c) one token at a time: %.2f ms/token (%d steps after %d prompt ids)\n", per, steps,
                            start);
                for (size_t wi = 0; wi < widths.size(); ++wi) {
                    const int T = widths[wi];
                    int pos = start;
                    double win_ms = 0, ver_ms = 0, com_ms = 0;
                    for (int i = 0; i < steps; ++i) {
                        std::vector<int> win((size_t) T);
                        for (int j = 0; j < T; ++j) win[(size_t) j] = prompt[(size_t) ((pos + j) % (int) prompt.size())];
                        const auto t0 = Clock::now();
                        f.verify(win);
                        const double v = ms_since(t0);
                        const auto t1 = Clock::now();
                        f.commit(T);
                        const double c = ms_since(t1);
                        win_ms += v + c;
                        ver_ms += v;
                        com_ms += c;
                        pos += T;
                    }
                    const double w = win_ms / steps;
                    std::printf("  (c) window %2d rows: %.2f ms a window (verify %.2f + commit %.2f), %.2f ms a row\n", T,
                                w, ver_ms / steps, com_ms / steps, w / T);
                    for (double acc : {0.5, 0.7, 0.9}) {
                        double e = 0, p = 1;
                        for (int i = 0; i < T; ++i) {   // E[n] = 1 + a + a^2 + ... + a^(T-1), n = rows kept
                            e += p;
                            p *= acc;
                        }
                        const double per_tok = w / e;
                        std::printf("       at %.0f%% acceptance: %.2f tokens a window, %.2f ms/token, %.2fx\n",
                                    100 * acc, e, per_tok, per / per_tok);
                    }
                }
            }
        }

        // ---- prefix reuse: a checkpoint restore + the rest of the read against the whole read ------------------
        // Two reads of the same ids in one Forward, as chonk_serve's plan_reuse makes them: the first saves a
        // checkpoint 256 ids in, the second restores it and reads the rest (the caches keep the first read's data, as
        // they do in a reused request), then both decode greedily and the streams must be identical.
        if (n_reuse > 0) {
            const int at = (int) prompt.size() >= 320 ? 256 : ((int) prompt.size() / 2 / 64) * 64;
            const int total = (int) prompt.size();
            auto decode = [&](fnx::chonk::Forward& f, int pos) {
                std::vector<int> ids;
                int id = f.argmax();
                for (int i = 0; i < n_reuse; ++i) {
                    ids.push_back(id);
                    if (i + 1 >= n_reuse) break;
                    f.token(id, pos++);
                    id = f.argmax();
                }
                return ids;
            };
            std::vector<int> cold, reused;
            {
                fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
                f.reset();
                f.ckpt_reserve(4);
                int pos = 0;
                bool saved = false;
                while (pos < total) {
                    const int k = std::min(64, total - pos);
                    f.rows(prompt.data() + pos, k);
                    pos += k;
                    if (!saved && pos == at) {
                        f.ckpt_save(0);
                        saved = true;
                    }
                }
                cold = decode(f, pos);
                if (!saved) throw std::runtime_error("--reuse: the checkpoint position is not a chunk boundary");
                // the reuse: restore and read the rest, no reset (the caches hold this read's data already)
                f.ckpt_load(0, at + 1);
                for (int p = at; p < total;) {
                    const int k = std::min(64, total - p);
                    f.rows(prompt.data() + p, k);
                    p += k;
                }
                reused = decode(f, total);
            }
            int same = 0, first = -1;
            for (int i = 0; i < std::min((int) cold.size(), (int) reused.size()); ++i) {
                if (cold[(size_t) i] == reused[(size_t) i]) ++same;
                else if (first < 0) first = i;
            }
            std::printf("  reuse: %d/%d decoded ids equal (checkpoint at %d of %d)%s\n", same,
                        (int) std::min(cold.size(), reused.size()), at, total,
                        first < 0 ? "" : (" (first difference at " + std::to_string(first) + ")").c_str());
            if (same != (int) std::min(cold.size(), reused.size())) ++failures;
        }

        // ---- (d) speculative greedy decoding: the stream must be sequential decode's ----------------------
        if (n_decode > 0) {
            std::vector<int> seq_ids, spec_ids;
            double seq_ms = 0, spec_ms = 0;
            size_t rounds = 0, drafts_total = 0, stood_total = 0;
            {
                fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
                f.reset();
                feed(f, prompt, (int) prompt.size());
                // the first pending token is the one after the prompt, which the prefill's head already answers
                int pending = f.argmax();
                int pos = (int) prompt.size();
                std::vector<int> hist = prompt;
                hist.push_back(pending);
                std::vector<int> fed = prompt;   // the tokens the state has fed
                const auto t0 = Clock::now();
                while ((int) spec_ids.size() < n_decode) {
                    const int room = std::min(max_pos - pos, n_decode - (int) spec_ids.size());
                    if (room < 1) break;
                    std::vector<int> drafts = fnx::chonk::lookup_drafts(hist, std::min(lk, room - 1));
                    if ((int) drafts.size() > room - 1) drafts.resize((size_t) std::max(0, room - 1));
                    std::vector<int> rows;
                    rows.reserve(drafts.size() + 1);
                    rows.push_back(pending);
                    rows.insert(rows.end(), drafts.begin(), drafts.end());
                    const std::vector<int> o = f.verify(rows);
                    int used = 1;
                    while (used < (int) rows.size() && rows[(size_t) used] == o[(size_t) used - 1]) ++used;
                    f.commit(used);
                    for (int i = 0; i < used; ++i) {
                        fed.push_back(rows[(size_t) i]);
                        spec_ids.push_back(rows[(size_t) i]);
                    }
                    pending = o[(size_t) used - 1];
                    pos += used;
                    hist = fed;
                    hist.push_back(pending);
                    ++rounds;
                    drafts_total += drafts.size();
                    stood_total += (size_t) (used - 1);
                    if ((int) spec_ids.size() > n_decode) spec_ids.resize((size_t) n_decode);
                }
                spec_ms = ms_since(t0);
            }
            {
                fnx::chonk::Forward f(g, geo, plan, devs, max_pos);
                f.reset();
                feed(f, prompt, (int) prompt.size());
                int pos = (int) prompt.size();
                std::vector<int> next{prompt.back()};
                (void) next;
                // sequential greedy from the same place: the prefill's head answers the token after the prompt
                int id = f.argmax();
                const auto t0 = Clock::now();
                while ((int) seq_ids.size() < n_decode) {
                    seq_ids.push_back(id);
                    if ((int) seq_ids.size() >= n_decode) break;
                    f.token(id, pos++);
                    id = f.argmax();
                }
                seq_ms = ms_since(t0);
            }
            const int n = std::min((int) seq_ids.size(), (int) spec_ids.size());
            int same = 0;
            int first_bad = -1;
            for (int i = 0; i < n; ++i) {
                if (seq_ids[(size_t) i] == spec_ids[(size_t) i]) ++same;
                else if (first_bad < 0) first_bad = i;
            }
            std::printf("  (d) speculative greedy %d tokens: %.3f s (%.2f ms/token, %.2f tok/round, %.1f drafts a "
                        "round, %.1f%% stood)\n",
                        n, spec_ms / 1e3, spec_ms / std::max(1, n), rounds ? (double) n / (double) rounds : 0.0,
                        rounds ? (double) drafts_total / (double) rounds : 0.0,
                        drafts_total ? 100.0 * (double) stood_total / (double) drafts_total : 0.0);
            std::printf("  (d) one at a time %d tokens: %.3f s (%.2f ms/token)\n", (int) seq_ids.size(), seq_ms / 1e3,
                        seq_ms / std::max(1, (int) seq_ids.size()));
            std::printf("  (d) the token stream: %d/%d equal%s\n", same, n,
                        first_bad < 0 ? "" : (" (first difference at " + std::to_string(first_bad) + ")").c_str());
            if (same != n) ++failures;
            if (have_ref) {
                const int m = std::min((int) ref.toks.size(), (int) spec_ids.size());
                int r = 0;
                int first = -1;
                for (int i = 0; i < m; ++i) {
                    if (ref.toks[(size_t) i] == spec_ids[(size_t) i]) ++r;
                    else if (first < 0) first = i;
                }
                std::printf("  (d) against %s: %d/%d tokens equal%s\n", ref_path.c_str(), r, m,
                            first < 0 ? "" : (" (first difference at " + std::to_string(first) + ")").c_str());
                if (r != m) ++failures;
                // and sequential decode against the same file, so a difference is the file's or the forward's
                const int q = std::min((int) ref.toks.size(), (int) seq_ids.size());
                int rs = 0;
                for (int i = 0; i < q; ++i) rs += ref.toks[(size_t) i] == seq_ids[(size_t) i] ? 1 : 0;
                std::printf("  (d) one at a time against it: %d/%d tokens equal\n", rs, q);
                if (rs != q) ++failures;
            }
            if (!out_path.empty()) {
                std::FILE* fo = std::fopen(out_path.c_str(), "wb");
                if (fo == nullptr) throw std::runtime_error(out_path + ": cannot write");
                const int cnt = (int) spec_ids.size();
                std::fwrite(spec_ids.data(), sizeof(int), (size_t) cnt, fo);
                std::fclose(fo);
                std::printf("  (d) wrote %d ids (int32) to %s\n", cnt, out_path.c_str());
            }
        }

        std::printf("chonk_spec_test: %s\n", failures == 0 ? "all checks passed" : "FAILURES");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_spec_test: %s\n", e.what());
        return 1;
    }
}
