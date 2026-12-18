// chonk_bench: the port's regression numbers in one command -- load, prefill rate, TTFT, decode rate, each card's
// video memory, and the top-1 match against a reference's greedy logits.
//
//   bin/chonk_bench MODEL.gguf --gpus 1,2 --prompt 10 --gen 8 --ref data/chonk-ref/mxfp4-greedy.lgr
//                    [--tokens FILE] [--max-pos N] [--rows]
//
// The prompt is the reference's own prompt (with --ref) or --tokens' (default data/chonk-ref/prompt-instr.bin),
// truncated to --prompt ids. It is fed the way the server feeds one: --rows in 16-token chunks through Forward::rows,
// without it one token at a time through Forward::token. TTFT is the prompt's forwards plus the first logits fetch;
// each --gen decode step is one forward and one fetch, so the decode rate is --gen tokens over that window. Video
// memory is each card's used total and this run's own footprint: every buffer the forward makes is in its
// constructor, so one sample once the card's context exists (the baseline) and one when the load ends (the peak)
// separate ours from CUDA's own memory and other
// processes'. With --ref the continuation tokens are the reference's (every step compares the same prefix) and the
// match counts the steps whose top-1 agrees; the last line starts with "JSON " for scripts.
#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "ref_tokens.hpp"

namespace {

// the parts of an .lgr this bench needs: its prompt ids and each step's greedy choice (the first id)
struct Lgr {
    std::vector<int32_t> prompt;
    std::vector<int32_t> tok;
};

Lgr read_lgr(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string(path) + ": cannot open");
    auto bad = [&](const char* why) {
        std::fclose(f);
        return std::runtime_error(std::string(path) + ": " + why);
    };
    char magic[4] = {};
    uint32_t k = 0;
    int32_t np = 0, ns = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "LGR1", 4) != 0 ||
        std::fread(&k, 4, 1, f) != 1 || std::fread(&np, 4, 1, f) != 1 || np < 1 || np > (1 << 24) || k < 1 ||
        k > 4096)
        throw bad("not an .lgr file");
    Lgr g;
    g.prompt.resize((size_t) np);
    if (std::fread(g.prompt.data(), 4, g.prompt.size(), f) != g.prompt.size() || std::fread(&ns, 4, 1, f) != 1 ||
        ns < 0 || ns > (1 << 24))
        throw bad("truncated header");
    for (int32_t i = 0; i < ns; ++i) {
        int32_t tok = 0;
        // past the log-sum-exp and the top-k (id, logit) pairs: the step is 8 + k*8 bytes
        if (std::fread(&tok, 4, 1, f) != 1 || std::fseek(f, 4L + (long) k * 8, SEEK_CUR) != 0)
            throw bad("truncated step");
        g.tok.push_back(tok);
    }
    std::fclose(f);
    return g;
}

// used video memory of one card, in MiB (total minus free)
double used_mb(int dev) {
    size_t fr = 0, tot = 0;
    if (cudaSetDevice(dev) != cudaSuccess) throw std::runtime_error("cudaSetDevice " + std::to_string(dev));
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess)
        throw std::runtime_error("cudaMemGetInfo " + std::to_string(dev) + ": " + cudaGetErrorString(cudaGetLastError()));
    return (double) (tot - fr) / (1024.0 * 1024.0);
}

int argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < (int) v.size(); ++i)
        if (v[(size_t) i] > v[(size_t) best]) best = i;
    return best;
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

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    using clock = std::chrono::steady_clock;
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin", ref;
    std::vector<int> devs = {1, 2};
    int n_prompt = -1, gen = 8, max_pos = 2048;
    bool use_rows = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--prompt" && i + 1 < argc) n_prompt = std::stoi(argv[++i]);
            else if (a == "--gen" && i + 1 < argc) gen = std::stoi(argv[++i]);
            else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
            else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--rows") use_rows = true;
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf --gpus 1,2 --prompt N --gen M [--ref REF.lgr] [--tokens FILE]\n"
                         "                  [--max-pos N] [--rows]\n",
                         argv[0]);
            return 2;
        }
        if (gen < 0) throw std::runtime_error("--gen: at least 0");

        Lgr ref_lgr;
        std::vector<int32_t> prompt;
        if (!ref.empty()) {
            ref_lgr = read_lgr(ref.c_str());
            prompt = ref_lgr.prompt;
        } else {
            const std::vector<int> ids = ref_tokens(tokens.c_str());
            prompt.assign(ids.begin(), ids.end());
        }
        if (n_prompt < 0) n_prompt = (int) prompt.size();
        if (n_prompt < 1 || n_prompt > (int) prompt.size())
            throw std::runtime_error("--prompt " + std::to_string(n_prompt) + " outside 1.." +
                                     std::to_string(prompt.size()));
        // the reference's steps follow its whole prompt: only a whole-prompt run compares against them
        const bool aligned = !ref.empty() && n_prompt == (int) prompt.size();
        if (!ref.empty() && !aligned)
            std::fprintf(stderr, "chonk_bench: %s: its steps follow %zu prompt tokens, running %d: no exactness check\n",
                         ref.c_str(), ref_lgr.prompt.size(), n_prompt);
        if (max_pos < n_prompt + gen)
            throw std::runtime_error("--max-pos " + std::to_string(max_pos) + " below prompt+gen (" +
                                     std::to_string(n_prompt + gen) + ")");

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
        int cards = (int) devs.size();
        std::printf("chonk_bench: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %d card(s) on gpu", cards);
        for (int d : devs) std::printf(" %d", d);
        std::printf("; %d prompt tokens; %d decode steps; max_pos %d; prompt by %s\n", n_prompt, gen, max_pos,
                    use_rows ? "rows (16 a chunk)" : "token");

        // contexts exist before the baseline, so the footprint is this run's allocations, not CUDA's own
        std::vector<double> base((size_t) cards);
        for (int c = 0; c < cards; ++c) {
            cudaSetDevice(devs[(size_t) c]);
            cudaFree(nullptr);
            base[(size_t) c] = used_mb(devs[(size_t) c]);
        }
        const clock::time_point t0 = clock::now();
        fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
        const double load_s = since(t0);
        std::vector<double> used((size_t) cards);
        for (int c = 0; c < cards; ++c) used[(size_t) c] = used_mb(devs[(size_t) c]);
        std::printf("  load %.2f s\n", load_s);

        std::vector<float> lg;
        const clock::time_point tp0 = clock::now();
        if (use_rows) {
            for (int i = 0; i < n_prompt;) {
                const int k = std::min(16, n_prompt - i);
                fwd.rows(prompt.data() + i, k);
                i += k;
            }
        } else {
            for (int i = 0; i < n_prompt; ++i) fwd.token(prompt[(size_t) i], i);
        }
        const double prefill_s = since(tp0);
        fwd.logits(lg);
        std::vector<int> out(1, argmax(lg));
        const double ttft_s = since(tp0);

        const clock::time_point td0 = clock::now();
        for (int k = 0; k < gen; ++k) {
            const int in = (aligned && (size_t) k < ref_lgr.tok.size()) ? ref_lgr.tok[(size_t) k] : out.back();
            fwd.token(in, n_prompt + k);
            fwd.logits(lg);
            out.push_back(argmax(lg));
        }
        const double decode_s = since(td0);

        const double prefill_rate = prefill_s > 0 ? n_prompt / prefill_s : 0.0;
        const double decode_rate = decode_s > 0 ? gen / decode_s : 0.0;
        const double ms_tok = gen > 0 ? decode_s * 1e3 / gen : 0.0;
        std::printf("  prefill %d tok in %.3f s (%.2f tok/s)\n", n_prompt, prefill_s, prefill_rate);
        std::printf("  ttft %.3f s\n", ttft_s);
        std::printf("  decode %d tok in %.3f s (%.2f tok/s, %.2f ms/tok)\n", gen, decode_s, decode_rate, ms_tok);
        for (int c = 0; c < cards; ++c) {
            std::printf("  vram gpu %d: %.0f MiB used, %.0f MiB this run\n", devs[(size_t) c],
                        used[(size_t) c], used[(size_t) c] - base[(size_t) c]);
        }
        std::printf("  generated:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");

        int compared = 0, matched = 0;
        if (aligned) {
            compared = (int) std::min(out.size(), ref_lgr.tok.size());
            for (int i = 0; i < compared; ++i) matched += out[(size_t) i] == ref_lgr.tok[(size_t) i] ? 1 : 0;
            std::printf("  top-1 match %d/%d (ref %s)\n", matched, compared, ref.c_str());
        } else if (ref.empty()) {
            std::printf("  top-1 match: no reference\n");
        }

        std::printf("JSON {\"model\":\"%s\",\"gpus\":[", model.c_str());
        for (int c = 0; c < cards; ++c) std::printf("%s%d", c ? "," : "", devs[(size_t) c]);
        std::printf("],\"prompt_tokens\":%d,\"gen\":%d,\"load_s\":%.3f,\"prefill_tok_s\":%.2f,\"ttft_s\":%.4f,"
                    "\"decode_tok_s\":%.2f,\"decode_ms_per_tok\":%.2f,\"vram_used_mb\":[",
                    n_prompt, gen, load_s, prefill_rate, ttft_s, decode_rate, ms_tok);
        for (int c = 0; c < cards; ++c) std::printf("%s%.0f", c ? "," : "", used[(size_t) c]);
        std::printf("],\"vram_ours_mb\":[");
        for (int c = 0; c < cards; ++c)
            std::printf("%s%.0f", c ? "," : "", used[(size_t) c] - base[(size_t) c]);
        std::printf("],\"top1_match\":%d,\"top1_compared\":%d,\"tokens\":[", matched, compared);
        for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
        std::printf("]}\n");

        if (compared > 0 && matched != compared) {
            std::printf("chonk_bench: the top-1 differs at %d of %d steps\n", compared - matched, compared);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_bench: %s\n", e.what());
        return 1;
    }
}
