// Greedy continuation of a long prompt through Forward::rows() at a chosen chunk width, so the routed experts'
// tensor-core tiled path (CHONK_MOE_TILED=1, n_tok >= 1024) is exercised during prefill and the ordinary one-token
// path during decode. Writes one token id per line.
//
//   bin/chonk_tiled_gen MODEL.gguf --tokens FILE --chunk N --gen M --gpus 1,2 [--out ids.txt] [--max-pos P]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include "ref_tokens.hpp"

namespace {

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

double secs(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, tokens = "data/chonk-ref/prompt-2418.bin", out;
    std::vector<int> devs = {1, 2};
    int chunk = 1024, gen = 64, max_pos = 0;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--chunk" && i + 1 < argc) chunk = std::stoi(argv[++i]);
            else if (a == "--gen" && i + 1 < argc) gen = std::stoi(argv[++i]);
            else if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--out" && i + 1 < argc) out = argv[++i];
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr, "usage: %s MODEL.gguf --tokens FILE --chunk N --gen M [--gpus 1,2] [--out ids.txt]\n",
                         argv[0]);
            return 2;
        }
        if (chunk < 1 || chunk > 4096) throw std::runtime_error("--chunk: 1..4096");
        if (gen < 1) throw std::runtime_error("--gen: at least 1");
        const std::vector<int> prompt = ref_tokens(tokens.c_str());
        if (max_pos <= 0) max_pos = std::max((int) prompt.size() + gen + 16, 2048);
        if (max_pos < (int) prompt.size() + gen)
            throw std::runtime_error("--max-pos " + std::to_string(max_pos) + " below prompt+gen");

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
        const char* tiled = std::getenv("CHONK_MOE_TILED");
        std::printf("chonk_tiled_gen: %s\n  %zu prompt tokens, chunk %d, gen %d, tiled env %s\n", model.c_str(),
                    prompt.size(), chunk, gen, tiled != nullptr ? tiled : "(unset)");

        const auto t_load = std::chrono::steady_clock::now();
        fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
        fwd.reset();
        const double load_s = secs(t_load);

        char cb[32] = {};
        std::snprintf(cb, sizeof cb, "%d", chunk);
        setenv("CHONK_ROWS_T", cb, 1);
        std::vector<float> lg;
        const auto t0 = std::chrono::steady_clock::now();
        fwd.rows(prompt.data(), (int) prompt.size());
        fwd.logits(lg);
        const double pre_s = secs(t0);
        unsetenv("CHONK_ROWS_T");
        std::printf("  load %.2f s; prefill %zu tok in %.3f s (%.1f tok/s)\n", load_s, prompt.size(), pre_s,
                    prompt.size() / pre_s);

        std::vector<int> ids;
        ids.reserve((size_t) gen);
        ids.push_back(fwd.argmax());
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 1; i < gen; ++i) {
            fwd.token(ids.back(), (int) prompt.size() + i - 1);
            ids.push_back(fwd.argmax());
        }
        const double dec_s = secs(t1);
        std::printf("  decode %d tok in %.3f s (%.2f tok/s)\n", gen - 1, dec_s, (gen - 1) / dec_s);
        std::printf("generated:");
        for (int t : ids) std::printf(" %d", t);
        std::printf("\n");
        if (!out.empty()) {
            std::FILE* f = std::fopen(out.c_str(), "w");
            if (f == nullptr) throw std::runtime_error(out + ": cannot write");
            for (int t : ids) std::fprintf(f, "%d\n", t);
            std::fclose(f);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_tiled_gen: %s\n", e.what());
        return 1;
    }
}
