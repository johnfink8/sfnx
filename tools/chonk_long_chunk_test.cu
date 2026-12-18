// Forward::rows() at the wide chunk widths, and every row of a call held to the one-token path.
//
//   bin/chonk_long_chunk_test MODEL.gguf --gpus 1,2 --tokens FILE --prompt N --chunks 64,1024,2048,4096
//                               [--pass N] [--max-pos M] [--check [--rows N] [--skip K]] [--logits PATH]
//
// --chunks runs the prompt once at each width (CHONK_ROWS_T, the chunk's cap) on one loaded model, printing the
// prefill rate and each card's video memory after the run. --pass sets CHONK_ROWS_PASS, the pass's width -- the rows
// whose residual streams are resident at once -- so the layer-outer loop can be A/B'd at one chunk width: with
// pass == chunk the pass has one chunk and the loop is the chunk-outer one it replaced, with a wider pass a layer's
// weights are read once for that many rows.
//
// --check is the per-row contract: a first Forward feeds the ids one token at a time and keeps every position's
// logits, a second feeds the same ids as one Forward::rows call with CHONK_ROWS_LOGITS set (so the head runs for every
// row), and the two are compared row by row. --rows is the call's row count (default: the chunk width), so a check
// can cover a call of several chunks of one pass; --skip is the prefix both runs reach through rows() before the
// compared rows, which is how a chunk that starts below CHONK_ATTN_MAXPOS (2048) and runs past it is exercised.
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

std::vector<int> parse_ints(const char* s) {
    std::vector<int> v;
    std::string str(s);
    size_t p = 0;
    while (p <= str.size()) {
        const size_t comma = str.find(',', p);
        const std::string one = str.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        if (!one.empty()) v.push_back(std::stoi(one));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (v.empty()) throw std::runtime_error("--chunks: no widths");
    return v;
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

void set_env_int(const char* k, int v) {
    char b[32] = {};
    std::snprintf(b, sizeof b, "%d", v);
    setenv(k, b, 1);
}

int argmax(const std::vector<float>& v) {
    int best = 0;
    for (int i = 1; i < (int) v.size(); ++i)
        if (v[(size_t) i] > v[(size_t) best]) best = i;
    return best;
}

// One width's per-row contract. Returns the rows that disagree.
int check_width(fnx::Gguf& g, const fnx::chonk::Geometry& geo, const fnx::chonk::CardPlan& plan,
                const std::vector<int>& devs, int max_pos, const std::vector<int>& prompt, int chunk, int n_rows,
                int skip, const std::string& logits_path) {
    const int nv = (int) geo.n_vocab;
    const int n = std::min(n_rows, (int) prompt.size() - skip);
    if (n <= 0) throw std::runtime_error("--check: no rows after the skip");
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
        set_env_int("CHONK_ROWS_T", chunk);
        // the row path appends a chunk's rows to the file once its first chunk has written it ("wb" then "ab"), so a
        // second checked width in the same process would read the previous width's rows: start it empty
        std::remove(logits_path.c_str());
        setenv("CHONK_ROWS_LOGITS", logits_path.c_str(), 1);
        fwd.rows(prompt.data() + skip, n);
        unsetenv("CHONK_ROWS_LOGITS");
        unsetenv("CHONK_ROWS_T");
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
    int same = 0, worst_row = 0, top1 = 0, bad = 0;
    for (int i = 0; i < n; ++i) {
        const float* a = base.data() + (size_t) i * nv;
        const float* b = bat.data() + (size_t) i * nv;
        // a NaN must not read as a zero difference (fmaxf would drop it): a NaN or an infinity in either row is a
        // difference, and any difference is what this reports
        float dv = 0.0f;
        for (int j = 0; j < nv; ++j) {
            const float d = std::fabs(a[j] - b[j]);
            if (!std::isfinite(d) || d > dv) dv = d;
        }
        const std::vector<float> va(a, a + nv), vb(b, b + nv);
        const int ta = argmax(va), tb = argmax(vb);
        same += ta == tb ? 1 : 0;
        top1 += dv == 0.0f ? 1 : 0;
        bad += (dv != dv) ? 1 : 0;   // a NaN difference means one of the two rows is not a number
        if (dv > worst) {
            worst = dv;
            worst_row = i;
        }
        if (!(dv == 0.0f) || ta != tb)
            std::printf("  chunk %d row %4d (pos %d): token %d vs %d %s, max|dlogit| %.3e\n", chunk, i, skip + i, ta,
                        tb, ta == tb ? "match" : "DIFF", dv);
    }
    std::printf("  chunk %d rows: %d/%d bit-identical logits, %d/%d top-1 agree, %d row(s) with a NaN, "
                "max|dlogit| %.3e (row %d)\n", chunk, top1, n, same, n, bad, worst, worst_row);
    return n - same;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin", logits_path = "/tmp/chonk_long_chunk-logits.bin";
    std::vector<int> devs = {0, 1}, chunks = {64, 1024, 2048, 4096};
    int n_prompt = 2418, max_pos = 0, pass = 0, n_rows = 0, skip = 0;
    bool check = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--prompt" && i + 1 < argc) n_prompt = std::stoi(argv[++i]);
            else if (a == "--chunks" && i + 1 < argc) chunks = parse_ints(argv[++i]);
            else if (a == "--pass" && i + 1 < argc) pass = std::stoi(argv[++i]);
            else if (a == "--rows" && i + 1 < argc) n_rows = std::stoi(argv[++i]);
            else if (a == "--skip" && i + 1 < argc) skip = std::stoi(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--logits" && i + 1 < argc) logits_path = argv[++i];
            else if (a == "--check") check = true;
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf --gpus 1,2 --tokens FILE --prompt N --chunks 64,1024,2048,4096\n"
                         "                  [--pass N] [--max-pos M] [--check [--rows N] [--skip K]] [--logits PATH]\n",
                         argv[0]);
            return 2;
        }
        if (n_prompt < 1) throw std::runtime_error("--prompt must be at least 1");
        for (int c : chunks)
            if (c < 1 || c > 4096) throw std::runtime_error("--chunks: a width of 1..4096");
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
        std::printf("chonk_long_chunk_test: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %d card(s), %d prompt tokens, max_pos %d, chunks", cards, n_prompt, max_pos);
        for (int c : chunks) std::printf(" %d", c);
        std::printf("%s%s\n", pass > 0 ? ", pass " : "", pass > 0 ? std::to_string(pass).c_str() : "");
        if (pass > 0) set_env_int("CHONK_ROWS_PASS", pass);

        if (check) {
            int bad = 0;
            for (int c : chunks)
                bad += check_width(g, geo, plan, devs, max_pos, prompt, c, n_rows > 0 ? n_rows : c, skip, logits_path);
            std::printf("chonk_long_chunk_test: %s\n", bad == 0 ? "every row bit-identical" : "ROWS DIFFER");
            return bad == 0 ? 0 : 1;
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
        std::printf("  load %.2f s\n", load_s);
        std::printf("JSON {\"pass\":%d,\"runs\":[", pass);
        bool first = true;
        for (int c : chunks) {
            fwd.reset();
            set_env_int("CHONK_ROWS_T", c);
            std::vector<float> lg;
            const auto t0 = std::chrono::steady_clock::now();
            fwd.rows(prompt.data(), n_prompt);
            fwd.logits(lg);
            const double s = secs(t0);
            unsetenv("CHONK_ROWS_T");
            std::printf("  prefill %d tok, chunk %d: %.3f s (%.2f tok/s, %.3f ms/token)\n", n_prompt, c, s,
                        s > 0 ? n_prompt / s : 0.0, s * 1e3 / n_prompt);
            for (int k = 0; k < cards; ++k) {
                const double u = used_mb(devs[(size_t) k]);
                std::printf("    vram gpu %d: %.0f MiB used, %.0f MiB this run\n", devs[(size_t) k], u,
                            u - base[(size_t) k]);
            }
            std::printf("%s{\"chunk\":%d,\"prefill_s\":%.3f,\"prefill_tok_s\":%.2f,\"ms_per_token\":%.3f}", first ? "" : ",",
                        c, s, s > 0 ? n_prompt / s : 0.0, s * 1e3 / n_prompt);
            first = false;
        }
        std::printf("]}\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_long_chunk_test: %s\n", e.what());
        return 1;
    }
}
