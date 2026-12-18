// bin/chonk_serve: a NemoChonk process that speaks the front end's engine protocol on stdin/stdout, so
// front/server.py (--engine sfnx) can serve it. One request at a time; the forward is the standalone two-card
// pass (chonk_forward.hpp), reset between requests.
//
//   bin/chonk_serve MODEL.gguf --gpus 1,2 [--max-context 262144]
//
// The protocol (front/server.py): INFO key=value ...; READY <max_context> stop; per request
// `GEN <max_new>[ key=value ...] <ids>` (tokens, comma separated), `T <id>` per generated token, and
// `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> 0 0 0`. `STOP` cancels; `QUIT` exits.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

namespace {

constexpr int EOS = 2;

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        const std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (!t.empty()) v.push_back(std::stoi(t));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return v;
}

int sample(const std::vector<float>& lg, float temp, float top_p, int top_k, std::mt19937& rng) {
    if (temp <= 0.0f) {
        return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
    top_k = std::min<int>(top_k <= 0 ? 50 : top_k, 200);
    std::vector<int> idx((size_t) lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
    idx.resize((size_t) top_k);
    float mx = lg[(size_t) idx[0]];
    std::vector<float> pr(idx.size());
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        pr[i] = std::exp((lg[(size_t) idx[i]] - mx) / temp);
        sum += pr[i];
    }
    for (float& p : pr) p = (float) (p / sum);
    // nucleus: keep the shortest prefix whose mass reaches top_p
    float acc = 0;
    size_t n = pr.size();
    for (size_t i = 0; i < pr.size(); ++i) {
        acc += pr[i];
        if (acc >= top_p) {
            n = i + 1;
            break;
        }
    }
    std::discrete_distribution<size_t> d(pr.begin(), pr.begin() + (long) n);
    return idx[d(rng)];
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    std::vector<int> gpus{1, 2};
    int max_ctx = 262144;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpus" && i + 1 < argc) {
            gpus.clear();
            for (int t : parse_ids(argv[++i])) gpus.push_back(t);
        } else if (a == "--serve") {
            // the front's marker for a resident engine; this binary is always one
        } else if (a == "--max-context" && i + 1 < argc) {
            max_ctx = std::stoi(argv[++i]);
        } else if (a[0] != '-' && model.empty()) {
            model = a;
        } else {
            std::fprintf(stderr, "chonk_serve: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: chonk_serve MODEL.gguf --gpus 1,2 [--max-context 262144]\n");
        return 2;
    }

    try {
        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) gpus.size());
        fnx::chonk::Forward fwd(g, geo, plan, gpus, max_ctx);
        std::printf("INFO engine=chonk cards=%zu model=nemochonk-95b\n", gpus.size());
        std::printf("READY %d stop\n", max_ctx);
        std::fflush(stdout);

        std::mt19937 rng(1234);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.rfind("QUIT", 0) == 0) break;
            if (line.rfind("STOP", 0) == 0) continue;
            if (line.rfind("GEN ", 0) != 0) continue;
            if (std::getenv("CHONK_DEBUG")) std::fprintf(stderr, "stdin: %s\n", line.c_str());
            // GEN <max_new>[ key=value ...] <ids>
            std::vector<std::string> f;
            size_t p = 0;
            while (p < line.size()) {
                size_t q = line.find(' ', p);
                f.push_back(line.substr(p, q == std::string::npos ? std::string::npos : q - p));
                if (q == std::string::npos) break;
                p = q + 1;
            }
            if (f.size() < 3) {
                std::printf("ERR malformed GEN\n");
                std::fflush(stdout);
                continue;
            }
            const int max_new = std::stoi(f[1]);
            float temp = 0.0f, top_p = 1.0f;
            int top_k = 0;
            for (size_t i = 2; i + 1 < f.size(); ++i) {
                const std::string& kv = f[i];
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if (k == "temperature") temp = std::stof(v);
                else if (k == "top_p") top_p = std::stof(v);
                else if (k == "top_k") top_k = std::stoi(v);
            }
            const std::vector<int> prompt = parse_ids(f.back());
            if (prompt.empty()) {
                std::printf("DONE 0 0 0 0 stop 0 0 0\n");
                std::fflush(stdout);
                continue;
            }
            fwd.reset();
            auto t0 = std::chrono::steady_clock::now();
            int pos = 0;
            for (size_t i = 0; i < prompt.size(); ++i) {
                fwd.token(prompt[(size_t) i], pos++);
                if ((i & 255) == 255) std::printf("PP %zu %zu\n", i + 1, prompt.size());
            }
            const double prompt_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            auto t1 = std::chrono::steady_clock::now();
            int produced = 0;
            std::string finish = "length";
            std::vector<float> lg;
            for (int s = 0; s < max_new; ++s) {
                fwd.logits(lg);
                const int id = sample(lg, temp, top_p, top_k, rng);
                std::printf("T %d\n", id);
                if (std::getenv("CHONK_DEBUG")) std::fprintf(stderr, "T %d\n", id);
                std::fflush(stdout);
                ++produced;
                if (id == EOS) {
                    finish = "stop";
                    break;
                }
                if (pos >= max_ctx) break;
                fwd.token(id, pos++);
            }
            const double decode_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            std::printf("DONE %d %zu %.3f %.3f %s 0 0 0\n", produced, prompt.size(), prompt_ms, decode_ms,
                        finish.c_str());
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_serve: %s\n", e.what());
        return 1;
    }
    return 0;
}
