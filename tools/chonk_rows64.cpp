// Measures Forward::rows() at a chunk width of the caller's choosing, and checks a chunk's every row against
// Forward::token().
//
//   bin/chonk_rows64 MODEL.gguf --gpus 0,1 --tokens FILE --prompt N --chunk C [--max-pos M] [--check]
//
// --prompt N repeats the token file's ids up to N (a long prompt for the rate), --chunk C feeds them in C-token
// batches through Forward::rows (32 and 64 are the widths chonk_rows.cu's kRowsMax widened the scratch for), and
// --check runs the per-row contract: one Forward feeds the first C ids one token at a time and keeps every position's
// logits, a second feeds the same ids as one C-row chunk with CHONK_ROWS_LOGITS set, and the two are compared row by
// rown (max |d| over the whole vocabulary and the top-1 id). Two Forwards are needed because one holds the model.
//
// The load is the bulk of the run time; the numbers are the prompt's prefill rate, its per-token cost and each card's
// video memory after the first chunk.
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

double used_mb(int dev) {
    size_t fr = 0, tot = 0;
    if (cudaSetDevice(dev) != cudaSuccess) throw std::runtime_error("cudaSetDevice " + std::to_string(dev));
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) throw std::runtime_error("cudaMemGetInfo");
    return (double) (tot - fr) / (1024.0 * 1024.0);
}

double secs(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

int argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < (int) v.size(); ++i)
        if (v[(size_t) i] > v[(size_t) best]) best = i;
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin", logits_path = "/tmp/chonk_rows64-logits.bin";
    std::vector<int> devs = {0, 1};
    int n_prompt = 2048, chunk = 64, max_pos = 0;
    bool check = false;
    int skip = 0;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--prompt" && i + 1 < argc) n_prompt = std::stoi(argv[++i]);
            else if (a == "--chunk" && i + 1 < argc) chunk = std::stoi(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--skip" && i + 1 < argc) skip = std::stoi(argv[++i]);
            else if (a == "--logits" && i + 1 < argc) logits_path = argv[++i];
            else if (a == "--check") check = true;
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf --gpus 0,1 --tokens FILE --prompt N --chunk C [--max-pos M] [--check]\n"
                         "                  [--skip K] [--logits PATH]\n",
                         argv[0]);
            return 2;
        }
        if (chunk < 1 || chunk > 256) throw std::runtime_error("--chunk must be 1..256");
        if (n_prompt < 1) throw std::runtime_error("--prompt must be at least 1");
        if (max_pos <= 0) max_pos = std::max(n_prompt + 16, 2048);

        std::vector<int> file_prompt = ref_tokens(tokens.c_str());
        std::vector<int> prompt;
        prompt.reserve((size_t) n_prompt);
        for (int i = 0; i < n_prompt; ++i) prompt.push_back(file_prompt[(size_t) i % file_prompt.size()]);

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());
        const int cards = (int) devs.size();
        const int nv = (int) geo.n_vocab;
        std::printf("chonk_rows64: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %d card(s), %d prompt tokens, chunk %d, max_pos %d\n", cards, n_prompt, chunk, max_pos);

        if (check) {
            // The rows compared are [skip, skip + n): both runs reach the prefix the same way (rows, in chunks), so
            // the state the measured rows start from is identical and only their own arithmetic differs.
            const int n = std::min(chunk, n_prompt - skip);
            auto feed_prefix = [&](fnx::chonk::Forward& fwd) {
                for (int i = 0; i < skip;) {
                    const int k = std::min(64, skip - i);
                    fwd.rows(prompt.data() + i, k);
                    i += k;
                }
            };
            std::vector<float> base((size_t) n * nv);
            {
                fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
                fwd.reset();
                feed_prefix(fwd);
                std::vector<float> lg;
                for (int i = 0; i < n; ++i) {
                    fwd.token(prompt[(size_t) (skip + i)], skip + i);
                    fwd.logits(lg);
                    if ((int) lg.size() != nv) throw std::runtime_error("logits have the wrong size");
                    std::memcpy(base.data() + (size_t) i * nv, lg.data(), (size_t) nv * sizeof(float));
                }
            }
            std::vector<float> bat;
            {
                fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
                fwd.reset();
                feed_prefix(fwd);
                // the variable is read at each rows() call, so only the measured chunk writes to the file
                setenv("CHONK_ROWS_LOGITS", logits_path.c_str(), 1);
                fwd.rows(prompt.data() + skip, n);
                unsetenv("CHONK_ROWS_LOGITS");
                std::vector<float> bc((size_t) n * nv);
                std::FILE* f = std::fopen(logits_path.c_str(), "rb");
                if (f == nullptr) throw std::runtime_error(logits_path + ": cannot open");
                const size_t got = std::fread(bc.data(), sizeof(float), bc.size(), f);
                std::fclose(f);
                if (got != bc.size())
                    throw std::runtime_error(logits_path + ": " + std::to_string(got) + " floats, expected " +
                                             std::to_string(bc.size()));
                bat.swap(bc);
            }
            float worst = 0.0f;
            int same = 0, worst_row = 0;
            for (int i = 0; i < n; ++i) {
                const float* a = base.data() + (size_t) i * nv;
                const float* b = bat.data() + (size_t) i * nv;
                float dv = 0.0f;
                for (int j = 0; j < nv; ++j) dv = std::max(dv, std::fabs(a[j] - b[j]));
                const std::vector<float> va(a, a + nv), vb(b, b + nv);
                const int ta = argmax(va), tb = argmax(vb);
                same += ta == tb ? 1 : 0;
                if (dv > worst) {
                    worst = dv;
                    worst_row = i;
                }
                if (dv > 0.0f || ta != tb)
                    std::printf("  row %3d (pos %d): token %d vs %d %s, max|dlogit| %.3e\n", i, skip + i, ta, tb,
                                ta == tb ? "match" : "DIFF", dv);
            }
            std::printf("per-row vs token(): %d/%d rows agree, max|dlogit| %.3e (row %d)\n", same, n, worst,
                        worst_row);
            return same == n ? 0 : 1;
        }

        std::vector<double> base((size_t) cards);
        for (int c = 0; c < cards; ++c) {
            cudaSetDevice(devs[(size_t) c]);
            cudaFree(nullptr);
            base[(size_t) c] = used_mb(devs[(size_t) c]);
        }
        const auto t_load = std::chrono::steady_clock::now();
        fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
        const double load_s = secs(t_load);
        fwd.reset();
        std::vector<float> lg;
        // one call over the whole prompt, as the server's read_prompt makes it: rows() chunks it at the scratch's width,
        // which CHONK_ROWS_T caps to the width under test
        char want[16] = {};
        std::snprintf(want, sizeof want, "%d", chunk);
        setenv("CHONK_ROWS_T", want, 1);
        const auto t0 = std::chrono::steady_clock::now();
        fwd.rows(prompt.data(), n_prompt);
        fwd.logits(lg);
        const double prefill_s = secs(t0);
        unsetenv("CHONK_ROWS_T");
        std::printf("  load %.2f s\n", load_s);
        std::printf("  prefill %d tok, chunk %d: %.3f s (%.2f tok/s, %.3f ms/token)\n", n_prompt, chunk, prefill_s,
                    prefill_s > 0 ? n_prompt / prefill_s : 0.0, prefill_s * 1e3 / n_prompt);
        for (int c = 0; c < cards; ++c) {
            const double u = used_mb(devs[(size_t) c]);
            std::printf("  vram gpu %d: %.0f MiB used, %.0f MiB this run\n", devs[(size_t) c], u,
                        u - base[(size_t) c]);
        }
        std::printf("JSON {\"chunk\":%d,\"prompt_tokens\":%d,\"prefill_s\":%.3f,\"prefill_tok_s\":%.2f,"
                    "\"ms_per_token\":%.3f}\n",
                    chunk, n_prompt, prefill_s, prefill_s > 0 ? n_prompt / prefill_s : 0.0,
                    prefill_s * 1e3 / n_prompt);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_rows64: %s\n", e.what());
        return 1;
    }
}
