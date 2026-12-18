// The decode path under graph capture, on the real model: does one captured token body per card replay bit-identically
// to the eager token, and what does the replay cost?
//
// Two parts, because they fail differently and the first one needs no weights:
//
//   (1) kernel level, no model.  The two places capture changes the call rather than the math, checked bit for bit:
//       chonk_attn_append_dev against chonk_attn_append (the same column written through a device position) and
//       chonk_attn_mma_dev with nsplit = ATTN_MMA_MAXSPLIT against chonk_attn_mma with its dynamic split count (the
//       grid is a launch-time constant, so the graph form always pays 16 splits; empty ones must drop out of the fold
//       exactly).
//
//   (2) whole model.  Loads the GGUF's two-card width split, runs STEPS tokens through Forward::token() eagerly, then
//       resets every cache and recurrent state and runs the same STEPS tokens with the token body captured (one graph
//       per card, launched per token), and compares each step's full 262144-wide logits vector with memcmp.  Also
//       reports, per mode, the host submit time and the token's device span (both measured inside token()).
//
// Build (the files this owns are src/chonk_graph.cuh and this one; the forward is linked, not modified):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 \
//       -Xcompiler -pthread -Xlinker --allow-multiple-definition -o bin/chonk_graph_test \
//       tools/chonk_graph_test.cu src/chonk_forward.cu src/chonk_rows.cu src/chonk_load.cu src/chonk_model.cpp \
//       src/chonk_plan.cpp src/gguf.cpp
//
// Run (GPU1,2 are the free cards; 2 x ~25 GB of weights, so both are needed):
//   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_graph_test MODEL.gguf --steps 32 --kernels
//
// --kernels runs part (1) and exits; --steps N sets the replay length (default 32); --max-pos N the KV cache's length
// (default CHONK_ATTN_MAXPOS, the largest the graph covers).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_mma.cuh"
#include "../src/chonk_elem.cuh"
#include "../src/chonk_forward.hpp"
#include "../src/chonk_graph.cuh"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include "ref_tokens.hpp"

namespace {

using namespace fnx;
using namespace fnx::chonk;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <typename T>
T* dev_new(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    return (T*) p;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

void stats(const char* name, const std::vector<double>& v) {
    if (v.empty()) return;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    double sum = 0;
    for (double x : s) sum += x;
    std::printf("  %-10s min %6.2f  median %6.2f  mean %6.2f ms  (n = %zu)\n", name, s.front(), s[s.size() / 2],
                sum / (double) s.size(), s.size());
}

// ---------------------------------------------------------------- (1) kernel level

// Deterministic non-degenerate payloads: a matvec's output has to depend on every element, so a fill of one value
// would hide a wrong index.
__global__ void k_fill(float* p, int n, unsigned seed) {
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int) (gridDim.x * blockDim.x)) {
        const unsigned h = (unsigned) i * 2654435761u + seed * 2246822519u;
        p[i] = ((float) ((h >> 9) & 0xff) / 255.0f) - 0.5f;
    }
}

bool same_bits(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

// The three kernels whose call a capture changes.  Returns the number of failures.
int kernel_checks() {
    std::printf("(1) kernel level: the graph form of each call against the eager form, bit for bit\n");
    int fails = 0;
    constexpr int NPV = 8;
    const int pos_cases[NPV] = {0, 1, 127, 128, 129, 200, 1000, CHONK_ATTN_MAXPOS - 1};
    const int MP = CHONK_ATTN_MAXPOS;
    const size_t ce = (size_t) CHONK_ATTN_HDIM * MP;  // one attention layer's cache

    float* q = dev_new<float>((size_t) CHONK_ATTN_HEADS * CHONK_ATTN_HDIM);
    float* k = dev_new<float>(CHONK_ATTN_HDIM);
    float* v = dev_new<float>(CHONK_ATTN_HDIM);
    __half* kc[2] = {dev_new<__half>(ce), dev_new<__half>(ce)};
    __half* vc[2] = {dev_new<__half>(ce), dev_new<__half>(ce)};
    float* att[2] = {dev_new<float>((size_t) CHONK_ATTN_HEADS * CHONK_ATTN_HDIM),
                     dev_new<float>((size_t) CHONK_ATTN_HEADS * CHONK_ATTN_HDIM)};
    float* ws[2] = {dev_new<float>(chonk_attn_mma_workspace(1, ATTN_MMA_MAXSPLIT) / sizeof(float)),
                    dev_new<float>(chonk_attn_mma_workspace(1, ATTN_MMA_MAXSPLIT) / sizeof(float))};
    int* dpos = dev_new<int>(4);
    int2 dpos_v{0, CHONK_ATTN_MAXPOS};
    cudaStream_t st = nullptr;
    k_fill<<<8, 256, 0, st>>>(q, CHONK_ATTN_HEADS * CHONK_ATTN_HDIM, 1);
    k_fill<<<1, 256, 0, st>>>(k, CHONK_ATTN_HDIM, 2);
    k_fill<<<1, 256, 0, st>>>(v, CHONK_ATTN_HDIM, 3);
    ck(cudaDeviceSynchronize(), "fill");
    ck(chonk_attn_mma_dev_init(), "attn mma dev smem");

    std::vector<__half> hc[2], hv[2];
    std::vector<float> ha[2];
    for (int i = 0; i < 2; ++i) {
        hc[i].resize(ce);
        hv[i].resize(ce);
        ha[i].resize((size_t) CHONK_ATTN_HEADS * CHONK_ATTN_HDIM);
    }
    for (int c = 0; c < NPV; ++c) {
        const int pos = pos_cases[c];
        dpos_v.x = pos;
        ck(cudaMemcpy(dpos, &dpos_v, sizeof dpos_v, cudaMemcpyHostToDevice), "pos");
        chonk_attn_append(kc[0], vc[0], k, v, pos, MP, st);
        chonk_attn_mma(q, kc[0], vc[0], pos, pos + 1, MP, 1, att[0], ws[0], st);
        chonk_attn_append_dev(kc[1], vc[1], k, v, dpos, MP, st);
        chonk_attn_mma_dev(q, kc[1], vc[1], (const int2*) dpos, MP, 1, ATTN_MMA_MAXSPLIT, att[1], ws[1], st);
        ck(cudaDeviceSynchronize(), "attention");
        for (int i = 0; i < 2; ++i) {
            ck(cudaMemcpy(hc[i].data(), kc[i], ce * sizeof(__half), cudaMemcpyDeviceToHost), "kc");
            ck(cudaMemcpy(hv[i].data(), vc[i], ce * sizeof(__half), cudaMemcpyDeviceToHost), "vc");
            ck(cudaMemcpy(ha[i].data(), att[i], ha[i].size() * sizeof(float), cudaMemcpyDeviceToHost), "att");
        }
        const bool cache = same_bits(hc[0].data(), hc[1].data(), ce * sizeof(__half)) &&
                           same_bits(hv[0].data(), hv[1].data(), ce * sizeof(__half));
        const bool out = same_bits(ha[0].data(), ha[1].data(), ha[0].size() * sizeof(float));
        if (!cache || !out) {
            ++fails;
            float dmax = 0.0f;
            for (size_t i = 0; i < ha[0].size(); ++i) dmax = std::fmax(dmax, std::fabs(ha[0][i] - ha[1][i]));
            std::printf("  pos %4d: append %s, attention %s (max|d| %.3g)\n", pos, cache ? "same" : "DIFF",
                        out ? "same" : "DIFF", dmax);
        }
    }
    std::printf("  append_dev / mma_dev (nsplit %d) vs eager at %d positions: %s\n", ATTN_MMA_MAXSPLIT, NPV,
                fails == 0 ? "bit-identical" : "FAILED");

    // What pinning the split count to ATTN_MMA_MAXSPLIT costs: a capture cannot change a grid, so the graph always
    // pays 16 splits and a fold, where the eager call pays ceil((pos + 1) / 128).  One call's worth of the difference,
    // per attention layer per token.
    {
        const int reps = 300;
        cudaEvent_t t0, t1;
        ck(cudaEventCreate(&t0), "timer");
        ck(cudaEventCreate(&t1), "timer");
        std::printf("  one attention call, us: eager (dynamic splits) vs mma_dev (nsplit %d)\n", ATTN_MMA_MAXSPLIT);
        for (int c = 0; c < NPV; c += 2) {
            const int pos = pos_cases[c];
            dpos_v.x = pos;
            ck(cudaMemcpy(dpos, &dpos_v, sizeof dpos_v, cudaMemcpyHostToDevice), "pos");
            double us[2] = {0, 0};
            for (int mode = 0; mode < 2; ++mode) {
                auto one = [&] {
                    if (mode == 0) {
                        chonk_attn_mma(q, kc[0], vc[0], pos, pos + 1, MP, 1, att[0], ws[0], st);
                    } else {
                        chonk_attn_mma_dev(q, kc[1], vc[1], (const int2*) dpos, MP, 1, ATTN_MMA_MAXSPLIT, att[1],
                                           ws[1], st);
                    }
                };
                one();
                ck(cudaDeviceSynchronize(), "warm");
                ck(cudaEventRecord(t0), "timer");
                for (int i = 0; i < reps; ++i) one();
                ck(cudaEventRecord(t1), "timer");
                ck(cudaDeviceSynchronize(), "timer");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
                us[mode] = (double) ms * 1e3 / reps;
            }
            std::printf("    pos %4d: %6.2f vs %6.2f us  (%+.2f us)\n", pos, us[0], us[1], us[1] - us[0]);
        }
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    for (int i = 0; i < 2; ++i) {
        cudaFree(kc[i]);
        cudaFree(vc[i]);
        cudaFree(att[i]);
        cudaFree(ws[i]);
    }
    cudaFree(q);
    cudaFree(k);
    cudaFree(v);
    cudaFree(dpos);
    return fails;
}

// ---------------------------------------------------------------- (2) whole model

struct Step {
    int id = 0;                    // the token fed at this step
    std::vector<float> logits;      // the whole vocabulary, in id order
    int best = 0;
    double submit_ms = 0, device_ms = 0, wall_ms = 0;
};

// Runs `ids` through Forward::token at positions 0.., collecting the logits, the greedy answer and the timings.  The
// two passes replay the same ids at the same positions, so any difference in the logits is a difference in the issued
// work, not in the input.
std::vector<Step> run(Forward& fwd, const std::vector<int>& ids, bool graph) {
    fwd.graph(graph);
    std::vector<Step> out;
    out.reserve(ids.size());
    std::vector<float> lg;
    for (size_t i = 0; i < ids.size(); ++i) {
        Step s;
        s.id = ids[i];
        fwd.token(s.id, (int) i);
        fwd.logits(lg);
        s.logits = lg;
        s.best = fwd.argmax();
        const Forward::Timing t = fwd.timing();
        s.submit_ms = t.submit_ms;
        s.device_ms = t.device_ms;
        s.wall_ms = t.wall_ms;
        out.push_back(std::move(s));
    }
    return out;
}

int model_checks(const char* model, const std::vector<int>& devs, int steps, int max_pos, const char* tokens) {
    Gguf g(model);
    const Geometry geo = read_geometry(g);
    check_tensors(g, geo);
    const CardPlan plan = plan_cards(g, geo, (int) devs.size());
    std::printf("(2) whole model: %s\n%s  %d card(s) on gpu", model, describe(geo).c_str(), (int) devs.size());
    for (int d : devs) std::printf(" %d", d);
    std::printf("; max_pos %d; %d step(s)\n", max_pos, steps);

    // The token stream: the reference prompt's ids when the file is there, else a fixed walk over the vocabulary.  Both
    // passes feed exactly these ids at exactly these positions, so the two differ only in how the body was issued.
    std::vector<int> ids;
    try {
        if (tokens != nullptr) ids = ref_tokens(tokens);
    } catch (const std::exception&) {
        ids.clear();
    }
    if (ids.empty()) {
        std::printf("  no prompt file: a fixed walk over the vocabulary\n");
        for (int i = 0; i < steps; ++i) ids.push_back(1234 + i * 7919);
    }
    for (int& id : ids) id %= geo.n_vocab;
    while ((int) ids.size() < steps) ids.push_back((ids.back() + 7919) % geo.n_vocab);
    ids.resize((size_t) steps);

    const auto t0 = std::chrono::steady_clock::now();
    Forward fwd(g, geo, plan, devs, max_pos);
    std::printf("  weights and buffers ready in %.1f s; graph %s\n", ms_since(t0) / 1e3,
                fwd.graph_on() ? "on" : "off (refused or CHONK_GRAPH=0)");
    std::fflush(stdout);

    // A/B/A/B: e, g, g, e.  The replay is the mode under test, the eager pass either side of it is the control, so a
    // drift of the box's clocks or of another job's load shows up as one pass disagreeing with its twin.  Every pass
    // starts from reset() (a new sequence at position 0) and feeds the same ids at the same positions; the graph is
    // captured during the first replay pass and reused by the second.
    const bool mode[4] = {false, true, true, false};
    const char* label[4] = {"eager", "replay", "replay", "eager"};
    std::vector<std::vector<Step>> passes;
    for (int p = 0; p < 4; ++p) {
        if (p != 0) fwd.reset();
        passes.push_back(run(fwd, ids, mode[p]));
        std::printf("  pass %d (%s): %zu tokens, graph %s\n", p, label[p], passes.back().size(),
                    fwd.graph_ready() ? "captured" : "not captured");
        std::fflush(stdout);
    }

    // bit for bit, over the whole vocabulary, every step, every pass against the first eager pass
    int bad_steps = 0;
    size_t compared = 0;
    for (int p = 1; p < 4; ++p) {
        for (size_t i = 0; i < passes[0].size() && i < passes[(size_t) p].size(); ++i) {
            ++compared;
            if (same_bits(passes[0][i].logits.data(), passes[(size_t) p][i].logits.data(),
                          passes[0][i].logits.size() * sizeof(float))) {
                continue;
            }
            ++bad_steps;
            float dmax = 0.0f;
            size_t at = 0;
            for (size_t j = 0; j < passes[0][i].logits.size(); ++j) {
                const float d = std::fabs(passes[0][i].logits[j] - passes[(size_t) p][i].logits[j]);
                if (d > dmax) { dmax = d; at = j; }
            }
            std::printf("  pass %d step %zu: logits DIFFER (max|d| %.3g at %zu)\n", p, i, dmax, at);
        }
    }
    std::printf("  logits: %zu of %zu step comparisons byte-identical (%d differing, over %zu values each)\n",
                compared - (size_t) bad_steps, compared, bad_steps, passes[0][0].logits.size());

    // cost: a pass's first step includes the capture, so each pass's stats start at step 1
    for (int p = 0; p < 4; ++p) {
        std::vector<double> sub, dev, wall;
        for (size_t i = 1; i < passes[(size_t) p].size(); ++i) {
            sub.push_back(passes[(size_t) p][i].submit_ms);
            dev.push_back(passes[(size_t) p][i].device_ms);
            wall.push_back(passes[(size_t) p][i].wall_ms);
        }
        std::printf("  pass %d (%s), %zu tokens after the first:\n", p, label[p], sub.size());
        stats("host submit", sub);
        stats("device span", dev);
        stats("token wall", wall);
    }
    const bool ok = bad_steps == 0 && fwd.graph_ready();
    std::printf("%s\n", ok ? "PASS: the captured token replays bit-identically to the eager one" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const char* model = nullptr;
        const char* tokens = "data/chonk-ref/prompt-instr.bin";
        std::vector<int> devs = {0, 1};
        int steps = 32, max_pos = CHONK_ATTN_MAXPOS;
        bool kernels_only = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) {
                devs.clear();
                std::string s = argv[++i];
                size_t p = 0;
                while (p <= s.size()) {
                    const size_t q = s.find(',', p);
                    devs.push_back(std::atoi(s.substr(p, q - p).c_str()));
                    if (q == std::string::npos) break;
                    p = q + 1;
                }
            } else if (a == "--steps" && i + 1 < argc) {
                steps = std::atoi(argv[++i]);
            } else if (a == "--max-pos" && i + 1 < argc) {
                max_pos = std::atoi(argv[++i]);
            } else if (a == "--tokens" && i + 1 < argc) {
                tokens = argv[++i];
            } else if (a == "--kernels") {
                kernels_only = true;
            } else if (!a.empty() && a[0] == '-') {
                throw std::runtime_error("unknown option " + a);
            } else if (model == nullptr) {
                model = argv[i];
            } else {
                throw std::runtime_error("unexpected argument " + a);
            }
        }
        int fails = kernel_checks();
        if (kernels_only) return fails == 0 ? 0 : 1;
        if (model == nullptr) {
            std::fprintf(stderr,
                         "usage: %s MODEL.gguf [--gpus 1,2] [--steps 32] [--max-pos 2048] [--tokens FILE] "
                         "[--kernels]\n",
                         argv[0]);
            return 2;
        }
        if (fails != 0) return 1;
        return model_checks(model, devs, steps, max_pos, tokens);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_graph_test: %s\n", e.what());
        return 1;
    }
}
