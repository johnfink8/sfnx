// Where a decode token's time goes: Forward::token's stage budget, in ms/token, against the same box's wall clock.
//
//   bin/chonk_decode_profile MODEL.gguf [--gpus 1,2] [--tokens FILE] [--prompt 512] [--dec 256] [--prof 96]
//                            [--max-pos 2048]
//
// Loads the width split, decodes a prompt of --prompt tokens through the row path (so the KV cache, the GDN state and
// the conv windows are live and the positions are the ones a decode runs at), then measures the one-token path twice:
// --dec tokens with nothing instrumented (the baseline this tool's own `chonk_run --steps` comparison is against), and
// --prof tokens with CHONK_DECODE_PROF's event pairs around every stage (src/chonk_time.cuh) -- the prefill
// profiler's method at the decode path's grain. Both runs feed the same greedy token, so the weights each step reads
// are the served path's.
//
// The budget is printed per stage, per card: ms/token on the slower card, its share of the profiled token, its stream
// launches a token, the bytes that card read for it, and what those bytes would take at the card's measured streaming
// peak (900 GB/s). The difference between the profiled wall and the stages' sum is host time between launches. The
// five largest stages are then named with the line in src/chonk_forward.cu that issues them (HEAD 92f0d79; the profile
// patch of the same commit shifts them by the rows it inserts).
//
// Only what this program prints is measured: the stage sums are cudaEvent pairs, the bytes are counted from the shape
// of the slice each launch reads, and the 900 GB/s column is arithmetic on those bytes. The pairs cost the host ~2.5 us
// each and there are ~780 stream ops a card a token, so the profiled token reads 33-36% above the uninstrumented one on
// this box; the shares are the numbers to read, and the uninstrumented line is the rate to compare. The stage sites are
// a patch rather than the forward itself: FNX_MODEL=chonk make-style build, with the patch applied:
//
//   patch -p1 -i tools/chonk_decode_profile.patch
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets \
//       -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -Xcompiler -pthread -Xlinker --allow-multiple-definition \
//       -o bin/chonk_decode_profile tools/chonk_decode_profile.cu src/chonk_forward.cu src/chonk_rows.cu \
//       src/chonk_load.cu src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
#include "../src/chonk_forward.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"
#include "../src/chonk_time.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "ref_tokens.hpp"

namespace {

using fnx::chonk::dprof::COUNT;
using fnx::chonk::dprof::stage_name;
using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count() * 1e3;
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

// the box's load, so a number taken beside a compiler is not read as a quiet-box number
void print_load() {
    std::FILE* f = std::fopen("/proc/loadavg", "r");
    if (f == nullptr) return;
    char buf[128] = {};
    if (std::fgets(buf, sizeof buf, f) != nullptr) {
        // "0.52 0.58 0.59 1/1234 5678": the three averages are what a shared box shows
        std::printf("  box load (1/5/15 min): %s", buf);
        const size_t nl = std::strlen(buf);
        if (nl == 0 || buf[nl - 1] != '\n') std::printf("\n");
    }
    std::fclose(f);
}

// The line in src/chonk_forward.cu (HEAD 92f0d79) whose launch a stage is. Kept beside the profiler's stage enum:
// the report's ranking is only useful with the site that issues the work.
const char* issue_site(int s) {
    static const char* const k[COUNT] = {
        "src/chonk_forward.cu:1188",  // emb          the embedding row's three H2D copies
        "src/chonk_forward.cu:1202",  // hc_moe_pre
        "src/chonk_forward.cu:1204",  // hc_attn
        "src/chonk_forward.cu:908",   // attn_qkv     quant_act, then wq/wk/wv
        "src/chonk_forward.cu:923",   // attn_append
        "src/chonk_forward.cu:924",   // attn_mma
        "src/chonk_forward.cu:926",   // attn_dsa
        "src/chonk_forward.cu:938",   // attn_wo
        "src/chonk_forward.cu:1021",  // gdp_proj     10 descriptors, one launch
        "src/chonk_forward.cu:1056",  // gdp_step
        "src/chonk_forward.cu:1057",  // gdp_hist
        "src/chonk_forward.cu:1059",  // gdp_wo
        "src/chonk_forward.cu:1218",  // hc_w_attn
        "src/chonk_forward.cu:1212",  // sum_mix      sum_across(N)
        "src/chonk_forward.cu:1230",  // hc_r_ffn
        "src/chonk_forward.cu:1070",  // dense_up
        "src/chonk_forward.cu:1071",  // dense_act
        "src/chonk_forward.cu:1074",  // dense_down
        "src/chonk_forward.cu:1095",  // moe_router
        "src/chonk_forward.cu:1097",  // moe_ldown
        "src/chonk_forward.cu:1106",  // moe_fused    10 routed experts' pair + shared up, one launch
        "src/chonk_forward.cu:1239",  // sum_lat      sum_across(768)
        "src/chonk_forward.cu:1119",  // moe_rnorm
        "src/chonk_forward.cu:1122",  // moe_tail
        "src/chonk_forward.cu:1245",  // sum_ffn      sum_across(N)
        "src/chonk_forward.cu:1250",  // hc_w_ffn
        "src/chonk_forward.cu:1262",  // head_read
        "src/chonk_forward.cu:1264",  // head_quant
        "src/chonk_forward.cu:1265",  // head_mma
    };
    return s >= 0 && s < COUNT ? k[s] : "?";
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, tokens = "data/chonk-ref/prompt-instr.bin";
    std::vector<int> devs = {1, 2};
    int prompt = 512, dec = 256, prof_tok = 96, max_pos = 2048, warm = 8;
    bool do_prof = true;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--prompt" && i + 1 < argc) prompt = std::stoi(argv[++i]);
            else if (a == "--dec" && i + 1 < argc) dec = std::stoi(argv[++i]);
            else if (a == "--prof" && i + 1 < argc) prof_tok = std::stoi(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--warm" && i + 1 < argc) warm = std::stoi(argv[++i]);
            else if (a == "--no-prof") do_prof = false;
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf [--gpus 1,2] [--tokens FILE] [--prompt N] [--dec N] [--prof N]\n"
                         "                  [--max-pos N] [--warm N] [--no-prof]\n",
                         argv[0]);
            return 2;
        }
        if (prompt < 1 || dec < 1 || prof_tok < 1) throw std::runtime_error("--prompt/--dec/--prof must be >= 1");

        const std::vector<int> ids = ref_tokens(tokens.c_str());
        const int cards = (int) devs.size();
        if (prompt + warm + dec + prof_tok + 4 > max_pos)
            throw std::runtime_error("the token stream (" + std::to_string(prompt + warm + dec + prof_tok + 4) +
                                     " positions) does not fit --max-pos " + std::to_string(max_pos));

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, cards);
        std::printf("decode profile: %s\n%s", model.c_str(), fnx::chonk::describe(geo).c_str());
        std::printf("  %d card(s) on gpu", cards);
        for (int d : devs) std::printf(" %d", d);
        std::printf("; max_pos %d; %d prompt, %d decode, %d profiled token(s)\n", max_pos, prompt, dec, prof_tok);
        print_load();

        const auto t0 = Clock::now();
        fnx::chonk::Forward fwd(g, geo, plan, devs, max_pos);
        std::printf("  weights and buffers ready in %.1f s\n", since_ms(t0) * 1e-3);
        std::fflush(stdout);

        // the prompt: through the row path, 16 tokens a chunk (the prompt's cost is not what this program measures)
        const auto tp = Clock::now();
        int pos = 0;
        {
            std::vector<int> chunk;
            chunk.reserve(16);
            for (int fed = 0; fed < prompt;) {
                chunk.clear();
                for (int n = 0; n < 16 && fed < prompt; ++n, ++fed) chunk.push_back(ids[(size_t) (fed % (int) ids.size())]);
                fwd.rows(chunk);
                pos += (int) chunk.size();
            }
        }
        const double prompt_ms = since_ms(tp);
        std::printf("  prompt: %d positions in %.2f s (%.1f tok/s), cur_pos %d\n", prompt, prompt_ms * 1e-3,
                    prompt * 1e3 / prompt_ms, pos - 1);

        // the decode: greedy, one token at a time, exactly the served path's token(). The picker is timed apart so
        // the budget below is the trunk's alone (the served path's sampler is not part of token()).
        double pick_ms = 0.0;
        auto decode = [&](int n) {
            double tok_ms = 0.0;
            for (int i = 0; i < n; ++i) {
                const auto t0 = Clock::now();
                const int id = fwd.argmax();
                pick_ms += since_ms(t0);
                const auto t1 = Clock::now();
                fwd.token(id, pos);
                tok_ms += since_ms(t1);
                ++pos;
            }
            return tok_ms;
        };

        const double warm_ms = decode(warm);
        std::printf("  warmup: %d tokens in %.1f ms\n", warm, warm_ms);

        pick_ms = 0.0;
        const double base_ms = decode(dec);
        const double base_per = base_ms / dec;
        std::printf("  decode, uninstrumented: %d tokens in %.2f s -> %.3f ms/token (%.1f tok/s)\n", dec,
                    base_ms * 1e-3, base_per, 1e3 / base_per);
        std::printf("  greedy pick (argmax, outside the token): %.3f ms/token\n", pick_ms / dec);
        std::fflush(stdout);

        if (do_prof) {
            fnx::chonk::dprof::Prof& p = fnx::chonk::dprof::prof();
            p.set_on(true);
            // fill the event pool, then start the sums from zero: no create() inside the measured tokens
            for (int i = 0; i < 2; ++i) {
                p.begin_token();
                const int id = fwd.argmax();
                fwd.token(id, pos);
                ++pos;
                p.collect();
            }
            p.reset();
            for (int i = 0; i < prof_tok && pos < max_pos; ++i) {
                p.begin_token();
                const int id = fwd.argmax();
                fwd.token(id, pos);
                ++pos;
                p.collect();
            }
            p.set_on(false);
            int seen = 0;
            for (int s = 0; s < COUNT; ++s)
                for (int d = 0; d < 16; ++d) seen += p.ms[d][s] > 0.0 ? 1 : 0;
            if (seen == 0)
                std::printf("  decode prof: this build has no stage sites (apply tools/chonk_decode_profile.patch to\n"
                            "               src/chonk_forward.cu); only the wall clock above is measured\n");
            const double prof_per = p.token_wall_ms / (double) std::max(1L, p.tokens);
            std::printf("  decode, profiled: %ld tokens at %.3f ms/token (+%.1f%% over the uninstrumented run)\n",
                        p.tokens, prof_per, base_per > 0 ? 100.0 * (prof_per - base_per) / base_per : 0.0);
            p.report();

            // the five largest, with the site each is issued from
            struct Row {
                int stage;
                double ms;
            };
            std::vector<Row> rows;
            for (int s = 0; s < COUNT; ++s) {
                double m = 0.0;
                for (int d = 0; d < 16; ++d) m = std::max(m, p.ms[d][s]);
                const double mt = (m + p.hms[s]) / (double) std::max(1L, p.tokens);
                if (mt > 0.0) rows.push_back(Row{s, mt});
            }
            std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ms > b.ms; });
            const double wall = p.token_wall_ms / (double) std::max(1L, p.tokens);
            std::printf("\n  the five largest stages (of %.3f ms/token profiled):\n", wall);
            for (size_t i = 0; i < rows.size() && i < 5; ++i)
                std::printf("  %zu. %-11s %7.3f ms  %5.1f%%  %s\n", i + 1, stage_name(rows[i].stage), rows[i].ms,
                            wall > 0 ? 100.0 * rows[i].ms / wall : 0.0, issue_site(rows[i].stage));
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_decode_profile: %s\n", e.what());
        return 1;
    }
}
