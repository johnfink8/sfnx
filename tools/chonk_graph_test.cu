// The decode path under graph capture, on the real model: does one captured token body per card replay bit-identically
// to the eager token, and what does the replay cost?
//
// Two parts, because they fail differently and the first one needs no weights:
//
//   (1) kernel level, no model.  The three places capture changes the call rather than the math, checked bit for bit:
//       chonk_attn_append_dev against chonk_attn_append (the same column written through a device position),
//       chonk_attn_mma_dev with nsplit = ATTN_MMA_MAXSPLIT against chonk_attn_mma with its dynamic split count (the
//       grid is a launch-time constant, so the graph form always pays 16 splits; empty ones must drop out of the fold
//       exactly), and chonk_embed_row against the host's q8_0_dequant_row (the embedding row index comes from device
//       memory in the graph, so its dequant moved off the host).
//
//   (2) whole model.  Loads the GGUF's two-card width split, runs STEPS tokens through Forward::token() eagerly, then
//       resets every cache and recurrent state and runs the same STEPS tokens with the token body captured (one graph
//       per card, launched per token), and compares each step's full 262144-wide logits vector with memcmp.  Also
//       reports, per mode, the host submit time and the token's device span (both measured inside token()).
//
// Build (the files this owns are src/chonk_graph.cuh and this one; the forward is linked, not modified):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_MODEL_DEFS... -Xcompiler -pthread \
//       -Xlinker --allow-multiple-definition -o bin/chonk_graph_test tools/chonk_graph_test.cu \
//       src/chonk_forward.cu src/chonk_rows.cu src/chonk_load.cu src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
//   (the Makefile target bin/chonk_graph_test does exactly this)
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

// The dequant check runs on random block bytes, so some f16 scales are NaN and two NaNs need not share a payload;
// "the same value" is therefore bit equality or both NaN (which is what the host reader would also produce).
bool same_floats(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        return false;
    }
    return true;
}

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

    // the embedding row: the graph reads its index from device memory, so the dequant runs on the device now
    {
        const int n = ELEM_N, rows = 4, nb = n / Q8_0_QK;
        const int64_t row_bytes = (int64_t) nb * (int64_t) sizeof(q8_0_block);
        std::vector<uint8_t> h((size_t) rows * row_bytes);
        for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t) ((i * 97 + (i >> 5) * 13) & 0xff);
        std::vector<int> hctl(4, 0);
        uint8_t* demb = nullptr;
        ck(cudaMalloc((void**) &demb, h.size()), "emb");
        ck(cudaMemcpy(demb, h.data(), h.size(), cudaMemcpyHostToDevice), "emb");
        float* dx = dev_new<float>((size_t) 3 * n);
        int* dctl = dev_new<int>(4);
        std::vector<float> got((size_t) 3 * n), want((size_t) n);
        int emb_fails = 0;
        for (int id = 0; id < rows; ++id) {
            hctl[2] = id;
            ck(cudaMemcpy(dctl, hctl.data(), 4 * sizeof(int), cudaMemcpyHostToDevice), "ctl");
            chonk_embed_row(demb, dctl, dx, n, row_bytes, st);
            ck(cudaMemcpy(got.data(), dx, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "x");
            q8_0_dequant_row((const q8_0_block*) (h.data() + (size_t) id * row_bytes), want.data(), n);
            for (int s = 0; s < 3; ++s)
                if (!same_floats(want.data(), got.data() + (size_t) s * n, (size_t) n)) ++emb_fails;
        }
        std::printf("  chonk_embed_row vs q8_0_dequant_row, %d rows x 3 streams: %s\n", rows,
                    emb_fails == 0 ? "bit-identical" : "FAILED");
        fails += emb_fails;
        cudaFree(demb);
        cudaFree(dx);
        cudaFree(dctl);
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

    const std::vector<Step> eager = run(fwd, ids, false);
    std::printf("  eager: %d tokens\n", (int) eager.size());

    fwd.reset();
    const std::vector<Step> replay = run(fwd, ids, true);
    std::printf("  replay: %d tokens, graph %s\n", (int) replay.size(), fwd.graph_ready() ? "captured" : "NOT captured");

    // bit for bit, over the whole vocabulary, every step
    size_t words = 0;
    int bad_steps = 0;
    for (size_t i = 0; i < eager.size() && i < replay.size(); ++i) {
        if (eager[i].logits.size() != replay[i].logits.size() ||
                !same_bits(eager[i].logits.data(), replay[i].logits.data(),
                           eager[i].logits.size() * sizeof(float))) {
            ++bad_steps;
            float dmax = 0.0f;
            size_t at = 0;
            for (size_t j = 0; j < std::min(eager[i].logits.size(), replay[i].logits.size()); ++j) {
                const float d = std::fabs(eager[i].logits[j] - replay[i].logits[j]);
                if (d > dmax) { dmax = d; at = j; }
            }
            std::printf("  step %zu: logits DIFFER (max|d| %.3g at %zu; best %d vs %d)\n", i, dmax, at, eager[i].best,
                        replay[i].best);
        } else {
            ++words;
        }
    }
    int same_best = 0;
    for (size_t i = 0; i < eager.size() && i < replay.size(); ++i) same_best += eager[i].best == replay[i].best;
    const bool ok = bad_steps == 0 && replay.size() == eager.size() && fwd.graph_ready();
    std::printf("  logits: %zu step(s) byte-identical, %d differing; greedy id equal at %d/%zu steps\n", words,
                bad_steps, same_best, eager.size());

    // cost: the first step of the replay includes the capture, so it is reported but left out of the stats
    std::vector<double> es, ed, ew, rs, rd, rw;
    for (size_t i = 1; i < eager.size(); ++i) {
        es.push_back(eager[i].submit_ms);
        ed.push_back(eager[i].device_ms);
        ew.push_back(eager[i].wall_ms);
    }
    for (size_t i = 1; i < replay.size(); ++i) {
        rs.push_back(replay[i].submit_ms);
        rd.push_back(replay[i].device_ms);
        rw.push_back(replay[i].wall_ms);
    }
    std::printf("  eager  (host submit / device span / wall, %zu tokens after the first):\n", es.size());
    stats("submit", es);
    stats("device", ed);
    stats("wall", ew);
    std::printf("  replay (host submit / device span / wall, %zu tokens after the first):\n", rs.size());
    stats("submit", rs);
    stats("device", rd);
    stats("wall", rw);
    if (!ew.empty() && !rw.empty()) {
        std::vector<double> a = ew, b = rw;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::printf("  token wall min %.2f -> %.2f ms (%+.2f ms), median %.2f -> %.2f ms\n", a.front(), b.front(),
                    b.front() - a.front(), a[a.size() / 2], b[b.size() / 2]);
    }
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
