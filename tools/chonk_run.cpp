// One NemoChonk forward on the cards, compared with llama.cpp 80ca635's greedy logits.
//
//   bin/chonk_run MODEL.gguf --tokens data/chonk-ref/prompt-instr.bin --steps 8 --gpus 1,2
//                 [--max-pos 2048] [--ref data/chonk-ref/mxfp4-greedy.lgr] [--out chonk-run.lgr] [--trace]
//
// Loads the GGUF's per-card width split (chonk_plan.hpp) with the loader, runs the prompt one token at a time (the
// last prompt token's logits are step 0), then each reference continuation token, and prints per step the top-1
// match, the top-64 overlap and the logits' numbers. With --ref the continuation is the reference's (so every step
// compares the same prefix); without it the run is greedy on its own choices. The .lgr it writes is fnx_logref's
// format, byte for byte what data/chonk-ref/mxfp4-greedy.lgr holds: "LGR1", k=64, the prompt ids, the step count,
// then per step the token, the log-sum-exp and the top 64 (id, logit).
#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "ref_tokens.hpp"

namespace {

struct LgrStep {
    int32_t tok = 0;
    float lse = 0;
    std::vector<int32_t> id;
    std::vector<float> v;
};

struct Lgr {
    uint32_t k = 0;
    std::vector<int32_t> prompt;
    std::vector<LgrStep> steps;
};

Lgr read_lgr(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string(path) + ": cannot open");
    Lgr g;
    char magic[4] = {};
    int32_t np = 0, ns = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "LGR1", 4) != 0 || std::fread(&g.k, 4, 1, f) != 1 ||
        std::fread(&np, 4, 1, f) != 1 || np < 0 || g.k == 0 || g.k > 4096) {
        std::fclose(f);
        throw std::runtime_error(std::string(path) + ": not an .lgr file");
    }
    g.prompt.resize((size_t) np);
    if (std::fread(g.prompt.data(), 4, g.prompt.size(), f) != g.prompt.size() || std::fread(&ns, 4, 1, f) != 1 ||
        ns < 0) {
        std::fclose(f);
        throw std::runtime_error(std::string(path) + ": truncated header");
    }
    for (int i = 0; i < ns; ++i) {
        LgrStep s;
        if (std::fread(&s.tok, 4, 1, f) != 1 || std::fread(&s.lse, 4, 1, f) != 1) {
            std::fclose(f);
            throw std::runtime_error(std::string(path) + ": truncated step " + std::to_string(i));
        }
        s.id.resize(g.k);
        s.v.resize(g.k);
        for (uint32_t j = 0; j < g.k; ++j) {
            if (std::fread(&s.id[j], 4, 1, f) != 1 || std::fread(&s.v[j], 4, 1, f) != 1) {
                std::fclose(f);
                throw std::runtime_error(std::string(path) + ": truncated step " + std::to_string(i));
            }
        }
        g.steps.push_back(std::move(s));
    }
    std::fclose(f);
    return g;
}

struct Top {
    std::vector<int32_t> id;
    std::vector<float> v;
    float lse = 0;
};

Top top_of(const std::vector<float>& lg, int k) {
    Top t;
    t.id.resize((size_t) k);
    t.v.resize((size_t) k);
    std::vector<int32_t> idx(lg.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b); });
    float mx = -INFINITY;
    for (float x : lg) mx = std::max(mx, x);
    double s = 0;
    for (float x : lg) s += std::exp((double) x - mx);
    t.lse = (float) (mx + std::log(s));
    for (int i = 0; i < k; ++i) {
        t.id[(size_t) i] = idx[(size_t) i];
        t.v[(size_t) i] = lg[(size_t) idx[(size_t) i]];
    }
    return t;
}

void write_lgr(const char* path, const std::vector<int>& prompt, const std::vector<Top>& steps) {
    const uint32_t k = 64;
    std::FILE* f = std::fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string(path) + ": cannot write");
    const int32_t np = (int32_t) prompt.size(), ns = (int32_t) steps.size();
    std::fwrite("LGR1", 1, 4, f);
    std::fwrite(&k, 4, 1, f);
    std::fwrite(&np, 4, 1, f);
    for (int t : prompt) {
        const int32_t v = t;
        std::fwrite(&v, 4, 1, f);
    }
    std::fwrite(&ns, 4, 1, f);
    for (const Top& s : steps) {
        int32_t tok = s.id.empty() ? 0 : s.id[0];
        std::fwrite(&tok, 4, 1, f);
        std::fwrite(&s.lse, 4, 1, f);
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t id = i < s.id.size() ? s.id[i] : 0;
            const float v = i < s.v.size() ? s.v[i] : 0.f;
            std::fwrite(&id, 4, 1, f);
            std::fwrite(&v, 4, 1, f);
        }
    }
    if (std::fclose(f) != 0) throw std::runtime_error(std::string(path) + ": a buffered write did not reach the disk");
}

std::vector<int> parse_gpus(const char* s) {
    std::vector<int> devs;
    const std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        const size_t comma = str.find(',', p);
        const std::string one = str.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        if (!one.empty()) devs.push_back(std::stoi(one));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (devs.empty()) throw std::runtime_error("--gpus: no devices");
    return devs;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // progress survives a crash
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin", ref, out = "chonk-run.lgr";
    std::vector<int> devs = {1, 2};
    int steps = 8, max_pos = 2048;
    bool trace = false;
    std::string dump;
    int dump_at = -1;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
            else if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
            else if (a == "--out" && i + 1 < argc) out = argv[++i];
            else if (a == "--trace") trace = true;
            else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
            else if (a == "--dump-at" && i + 1 < argc) dump_at = std::stoi(argv[++i]);
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf [--tokens FILE] [--steps N] [--gpus 1,2] [--max-pos N]\n"
                         "                  [--ref REF.lgr] [--out OUT.lgr] [--trace] [--dump DIR]\n",
                         argv[0]);
            return 2;
        }
        const std::vector<int> prompt = ref_tokens(tokens.c_str());
        if (steps < 1) throw std::runtime_error("--steps must be at least 1");
        const int cards = (int) devs.size();

        Lgr ref_lgr;
        if (!ref.empty()) {
            ref_lgr = read_lgr(ref.c_str());
            if (std::vector<int>(ref_lgr.prompt.begin(), ref_lgr.prompt.end()) != prompt)
                throw std::runtime_error(ref + ": its prompt is not " + tokens);
            if ((int) ref_lgr.steps.size() > steps)
                std::fprintf(stderr, "chonk_run: %s holds %zu steps, running %d\n", ref.c_str(), ref_lgr.steps.size(),
                             steps);
            if ((int) ref_lgr.steps.size() < steps) {
                std::fprintf(stderr, "chonk_run: %s holds %zu steps, running %zu\n", ref.c_str(), ref_lgr.steps.size(),
                             ref_lgr.steps.size());
                steps = (int) ref_lgr.steps.size();
            }
        }

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, cards);
        std::printf("chonk_run: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %d card(s) on gpu", cards);
        for (int d : devs) std::printf(" %d", d);
        std::printf("; max_pos %d; %zu prompt tokens; %d step(s)\n", max_pos, prompt.size(), steps);

        const auto t0 = std::chrono::steady_clock::now();
        fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
        fwd.trace(trace);
        if (!dump.empty()) fwd.dump(dump, dump_at >= 0 ? dump_at : (dump_at == -2 ? -2 : (int) prompt.size() - 1));
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  weights and buffers ready in %.1f s\n", load_s);
        std::fflush(stdout);

        std::vector<Top> ours;
        std::vector<float> lg;
        int matched = 0;
        int compared = 0;
        const auto t1 = std::chrono::steady_clock::now();
        size_t fed = 0;
        for (int step = 0; step < steps; ++step) {
            // feed whatever comes before this step's logits: the prompt, then each previous continuation token
            const size_t upto = (size_t) prompt.size() + (size_t) step;
            while (fed < upto) {
                int chunk[16];
                int n = 0;
                const size_t start = fed;
                for (; fed < upto && n < 16; ++fed, ++n) {
                    if (fed < prompt.size()) {
                        chunk[n] = prompt[fed];
                    } else if (!ref.empty()) {
                        chunk[n] = ref_lgr.steps[fed - prompt.size()].tok;
                    } else {
                        chunk[n] = ours.back().id.empty() ? 0 : ours.back().id[0];
                    }
                }
                // A continuation token is decoded the way the server decodes it: Forward::token, not a one-row chunk.
                // The two agree on every token but not on speed -- rows(T=1) measures 1.84x token() on this tree
                // (17.5 vs 9.45 ms/token at 92f0d79), so a rate taken through rows() is not the decode rate.
                if (n == 1) {
                    fwd.token(chunk[0], (int) start);
                } else {
                    fwd.rows(chunk, n);
                }
            }
            fwd.logits(lg);
            Top t = top_of(lg, 64);
            ours.push_back(t);
            const int top1 = (int) t.id[0];
            if (!ref.empty() && step < (int) ref_lgr.steps.size()) {
                const LgrStep& r = ref_lgr.steps[(size_t) step];
                ++compared;
                const bool hit = r.tok == top1;
                matched += hit ? 1 : 0;
                size_t overlap = 0;
                for (int i = 0; i < (int) ref_lgr.k; ++i)
                    if (std::find(t.id.begin(), t.id.end(), r.id[(size_t) i]) != t.id.end()) ++overlap;
                float dv = 0;
                for (int i = 0; i < (int) ref_lgr.k && i < (int) t.v.size(); ++i)
                    dv = std::max(dv, std::fabs(t.v[(size_t) i] - r.v[(size_t) i]));
                std::printf("step %d: top1 %d (ref %d) %s | top%d overlap %zu/%u | lse %.6f vs %.6f | top1 logit "
                            "%.6f vs %.6f | max|d| over top64 %.6f\n",
                            step, top1, r.tok, hit ? "match" : "DIFF", (int) ref_lgr.k, overlap, ref_lgr.k, t.lse,
                            r.lse, t.v[0], r.v[0], dv);
            } else {
                std::printf("step %d: top1 %d (logit %.6f)\n", step, top1, t.v[0]);
            }
            std::fflush(stdout);
        }
        const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("generated:");
        for (const Top& t : ours) std::printf(" %d", t.id.empty() ? -1 : (int) t.id[0]);
        std::printf("\n%d positions in %.2f s (%.1f ms/token)\n", (int) fed, run_s, run_s * 1e3 / (double) fed);
        if (compared > 0) std::printf("top-1 match: %d/%d\n", matched, compared);

        write_lgr(out.c_str(), prompt, ours);
        std::printf("logits: %zu steps written to %s\n", ours.size(), out.c_str());
        if (compared > 0 && matched != compared) {
            std::printf("chonk_run: the top-1 differs at %d of %d steps (see the per-step numbers above)\n",
                        compared - matched, compared);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_run: %s\n", e.what());
        return 1;
    }
}
