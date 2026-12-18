// Does the batched prompt pass (src/chonk_rows.cu: Forward::rows) reproduce the one-token path (Forward::token), and
// how much does it cut the prompt's time?
//
//   bin/chonk_rows_test MODEL.gguf --tokens data/chonk-ref/prompt-instr.bin --steps 8 --gpus 1,2
//                    [--chunk 16] [--prompt-len N] [--ref data/chonk-ref/mxfp4-greedy.lgr] [--max-pos 2048]
//
// The two passes cannot hold the model at once (one Forward is ~26.8 GB of the cards), so the test runs them one after
// the other: first the one-token path feeds the prompt and then greedy-samples --steps continuations, then the same
// Forward (rebuilt, from the same file) feeds the same prompt in --chunk-token batches and follows the first run's
// chosen tokens, so both runs see the same prefix at every step. The per-step top-1 tokens must agree, and the test
// reports the largest logit difference over the top 64; with --chunk 1 every value must be identical, which is what
// makes the comparison an exactness check rather than a similarity one.
//
// --prompt-len N repeats the token file's prompt up to N ids (a long prompt for the time-to-first-token numbers, which
// both passes print).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include "ref_tokens.hpp"

namespace {

struct Step {
    int tok = 0;
    float lse = 0;
    std::vector<int32_t> id;
    std::vector<float> v;
};

// only the per-step tokens and the prompt are needed of the reference file
struct Ref {
    bool loaded = false;
    std::vector<int> prompt;
    std::vector<int> tok;
};

Ref read_ref(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string(path) + ": cannot open");
    Ref r;
    char magic[4] = {};
    uint32_t k = 0;
    int32_t np = 0, ns = 0;
    if (std::fread(magic, 4, 1, f) != 1 || std::memcmp(magic, "LGR1", 4) != 0 || std::fread(&k, 4, 1, f) != 1 ||
        std::fread(&np, 4, 1, f) != 1 || np < 0 || k == 0 || k > 4096) {
        std::fclose(f);
        throw std::runtime_error(std::string(path) + ": not an .lgr file");
    }
    r.prompt.resize((size_t) np);
    if (std::fread(r.prompt.data(), 4, r.prompt.size(), f) != r.prompt.size() || std::fread(&ns, 4, 1, f) != 1 ||
        ns < 0) {
        std::fclose(f);
        throw std::runtime_error(std::string(path) + ": truncated header");
    }
    for (int i = 0; i < ns; ++i) {
        int32_t tok = 0;
        float lse = 0;
        if (std::fread(&tok, 4, 1, f) != 1 || std::fread(&lse, 4, 1, f) != 1) {
            std::fclose(f);
            throw std::runtime_error(std::string(path) + ": truncated step");
        }
        std::vector<int32_t> id(k);
        std::vector<float> v(k);
        for (uint32_t j = 0; j < k; ++j) {
            if (std::fread(&id[j], 4, 1, f) != 1 || std::fread(&v[j], 4, 1, f) != 1) {
                std::fclose(f);
                throw std::runtime_error(std::string(path) + ": truncated step");
            }
        }
        r.tok.push_back((int) tok);
    }
    std::fclose(f);
    r.loaded = true;
    return r;
}

Step top_of(const std::vector<float>& lg, int k) {
    Step t;
    t.id.resize((size_t) k);
    t.v.resize((size_t) k);
    std::vector<int32_t> idx(lg.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b);
    });
    float mx = -INFINITY;
    for (float x : lg) mx = std::max(mx, x);
    double s = 0;
    for (float x : lg) s += std::exp((double) x - mx);
    t.lse = (float) (mx + std::log(s));
    for (int i = 0; i < k; ++i) {
        t.id[(size_t) i] = idx[(size_t) i];
        t.v[(size_t) i] = lg[(size_t) idx[(size_t) i]];
    }
    t.tok = t.id.empty() ? -1 : (int) t.id[0];
    return t;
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

double secs(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin", ref_path;
    std::vector<int> devs = {1, 2};
    int steps = 8, max_pos = 2048, chunk = 16, prompt_len = 0;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
            else if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--chunk" && i + 1 < argc) chunk = std::stoi(argv[++i]);
            else if (a == "--prompt-len" && i + 1 < argc) prompt_len = std::stoi(argv[++i]);
            else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf [--tokens FILE] [--steps N] [--gpus 1,2] [--chunk N]\n"
                         "                  [--prompt-len N] [--ref REF.lgr] [--max-pos N]\n",
                         argv[0]);
            return 2;
        }
        if (chunk < 1 || chunk > 16) throw std::runtime_error("--chunk must be 1..16");
        if (steps < 1) throw std::runtime_error("--steps must be at least 1");

        std::vector<int> file_prompt = ref_tokens(tokens.c_str());
        std::vector<int> prompt = file_prompt;
        if (prompt_len > 0) {
            prompt.clear();
            for (int i = 0; i < prompt_len; ++i) prompt.push_back(file_prompt[(size_t) i % file_prompt.size()]);
        }
        if ((int) prompt.size() + steps > max_pos)
            throw std::runtime_error("prompt + steps does not fit --max-pos");

        Ref ref;
        if (!ref_path.empty()) {
            ref = read_ref(ref_path.c_str());
            if (ref.prompt != file_prompt)
                throw std::runtime_error(ref_path + ": its prompt is not " + tokens);
            if ((int) ref.tok.size() < steps) {
                std::fprintf(stderr, "chonk_rows_test: %s holds %zu steps, running %zu\n", ref_path.c_str(),
                             ref.tok.size(), ref.tok.size());
                steps = (int) ref.tok.size();
            }
        }

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
        std::printf("chonk_rows_test: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %zu prompt token(s)%s, %d step(s), chunk %d\n", prompt.size(),
                    prompt_len > 0 ? " (repeated to --prompt-len)" : "", steps, chunk);

        std::vector<Step> base, rows;
        std::vector<int> fed;   // the tokens both runs feed after the prompt
        double base_prompt_s = 0, rows_prompt_s = 0;

        {
            const auto t0 = std::chrono::steady_clock::now();
            fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
            std::printf("  weights loaded in %.1f s\n", secs(t0));
            fwd.reset();
            std::vector<float> lg;
            const auto t1 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < prompt.size(); ++i) fwd.token(prompt[i], (int) i);
            base_prompt_s = secs(t1);
            std::printf("one-token path: %zu prompt tokens in %.2f s (%.2f ms/token)\n", prompt.size(),
                        base_prompt_s, base_prompt_s * 1e3 / (double) prompt.size());
            int pos = (int) prompt.size();
            for (int s = 0; s < steps; ++s) {
                fwd.logits(lg);
                base.push_back(top_of(lg, 64));
                const int tok = ref.loaded ? ref.tok[(size_t) s] : base.back().tok;
                fed.push_back(tok);
                if (s + 1 < steps) fwd.token(tok, pos++);
            }
        }

        {
            const auto t0 = std::chrono::steady_clock::now();
            fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
            std::printf("  weights loaded in %.1f s\n", secs(t0));
            fwd.reset();
            std::vector<float> lg;
            const auto t1 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < prompt.size();) {
                const int n = std::min<size_t>((size_t) chunk, prompt.size() - i);
                fwd.rows(prompt.data() + i, n);
                i += (size_t) n;
            }
            // the head runs for the last row of the last chunk: the prompt's last token's logits
            rows_prompt_s = secs(t1);
            std::printf("batched path:    %zu prompt tokens in %.2f s (%.2f ms/token, chunk %d)\n", prompt.size(),
                        rows_prompt_s, rows_prompt_s * 1e3 / (double) prompt.size(), chunk);
            int pos = (int) prompt.size();
            for (int s = 0; s < steps; ++s) {
                fwd.logits(lg);
                rows.push_back(top_of(lg, 64));
                if (s + 1 < steps) fwd.token(fed[(size_t) s], pos++);
            }
        }

        int same = 0;
        float worst = 0;
        for (int s = 0; s < steps; ++s) {
            const bool hit = rows[(size_t) s].tok == base[(size_t) s].tok;
            same += hit ? 1 : 0;
            float dv = 0;
            for (int i = 0; i < 64 && i < (int) rows[(size_t) s].v.size(); ++i) {
                dv = std::max(dv, std::fabs(rows[(size_t) s].v[(size_t) i] - base[(size_t) s].v[(size_t) i]));
            }
            worst = std::max(worst, dv);
            std::printf("step %d: one-token %d, batched %d %s | lse %.6f vs %.6f | max|d| over top64 %.8f%s\n", s,
                        base[(size_t) s].tok, rows[(size_t) s].tok, hit ? "match" : "DIFF",
                        base[(size_t) s].lse, rows[(size_t) s].lse, dv, dv == 0.0f ? " (identical)" : "");
        }
        int ref_hits = -1;
        if (ref.loaded) {
            ref_hits = 0;
            for (int s = 0; s < steps; ++s) ref_hits += rows[(size_t) s].tok == ref.tok[(size_t) s] ? 1 : 0;
        }
        std::printf("batched vs one-token: %d/%d steps agree, max|dlogit| %.8f\n", same, steps, worst);
        if (ref_hits >= 0) std::printf("batched vs %s: %d/%d top-1\n", ref_path.c_str(), ref_hits, steps);
        std::printf("prompt: one-token %.2f s, batched %.2f s (%.2fx)\n", base_prompt_s, rows_prompt_s,
                    rows_prompt_s > 0 ? base_prompt_s / rows_prompt_s : 0.0);
        if (same != steps) {
            std::printf("chonk_rows_test: the batched path chose a different token at %d of %d steps\n", steps - same,
                        steps);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_rows_test: %s\n", e.what());
        return 1;
    }
}
