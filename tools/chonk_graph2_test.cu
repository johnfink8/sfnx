// The decode body as a captured graph: what chonk_graph2.cuh's device-resident position and candidate count change,
// and what a replay costs against an eager issue of the same kernels.
//
//   (1) kernel level, no weights.  The DSA indexer's graph form against its host form, bit for bit: chonk_dsa_step_dev
//       (position on the device, candidate count a capture-time constant, the candidates past the position padded with
//       -inf) against chonk_dsa_step_fused (host position, pos + 1 candidates).  Same key appended at the same
//       position, same kept ids, same count, same mask.
//
//   (2) whole model.  Loads the GGUF's two-card width split, runs STEPS tokens eagerly, resets every cache and
//       recurrent state, and runs the same tokens with the body captured (one graph a card, launched per token).  Each
//       step's whole 262144-value logits vector is compared with memcmp, and both modes report the host submit time,
//       the token's device span and the wall time -- at --max-pos 2048 (the dense range) and at --max-pos 4096, whose
//       positions below 2048 also write the indexer's key through the device position, and --start 2048, which puts the
//       comparison inside the DSA branch's own graphs.
//
// Build (this file owns nothing the forward links; it needs the two-card forward and the graph headers):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 \
//       -Xcompiler -pthread -Xlinker --allow-multiple-definition -o bin/chonk_graph2_test tools/chonk_graph2_test.cu \
//       src/chonk_forward.cu src/chonk_rows.cu src/chonk_load.cu src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
//
// Run (GPUs 1,2 are the free cards; 2 x ~27 GB of weights, so both are needed):
//   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_graph2_test MODEL.gguf --steps 300
//   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_graph2_test MODEL.gguf --steps 8 --max-pos 4096
//   CUDA_VISIBLE_DEVICES=1,2 bin/chonk_graph2_test MODEL.gguf --steps 8 --max-pos 4096 --start 2048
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

#include "../src/chonk_dsa.cuh"
#include "../src/chonk_forward.hpp"
#include "../src/chonk_graph2.cuh"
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

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

bool same_bits(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

// A deterministic fill that depends on every index, so a wrong address cannot pass by luck.
__global__ void k_fill(float* p, int n, unsigned seed) {
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int) (gridDim.x * blockDim.x)) {
        const unsigned h = (unsigned) i * 2654435761u + seed * 2246822519u;
        p[i] = ((float) ((h >> 9) & 0xff) / 255.0f) - 0.5f;
    }
}

// ---------------------------------------------------------------- (1) the indexer's graph form

// One layer's indexer weights, at the sizes chonk_dsa.cuh states.
struct DsaBuffers {
    float *wk, *gk, *bk, *wq_b, *gq, *bq, *wproj, *x, *kc[2], *work[2], *mask[2];
    int *ids[2], *n_kept[2];
};

int dsa_checks() {
    std::printf("(1) kernel level: the indexer's graph form (device position, bucket candidates) against its host form\n");
    const int MP = 4096;   // the cache is longer than the dense cap, so the DSA branch is the decode's own
    DsaBuffers d{};
    d.wk = dev_new<float>((size_t) CHONK_DSA_KEYDIM * CHONK_DSA_NEMBD);
    d.gk = dev_new<float>(CHONK_DSA_KEYDIM);
    d.bk = dev_new<float>(CHONK_DSA_KEYDIM);
    d.wq_b = dev_new<float>((size_t) CHONK_DSA_QDIM * CHONK_DSA_NEMBD);
    d.gq = dev_new<float>(CHONK_DSA_NEMBD);
    d.bq = dev_new<float>(CHONK_DSA_NEMBD);
    d.wproj = dev_new<float>((size_t) CHONK_DSA_QHEADS * CHONK_DSA_NEMBD);
    d.x = dev_new<float>(CHONK_DSA_NEMBD);
    const int64_t key_floats = (int64_t) MP * CHONK_DSA_KEYDIM;
    for (int i = 0; i < 2; ++i) {
        d.kc[i] = dev_new<float>(key_floats);
        d.work[i] = dev_new<float>((int64_t) chonk_dsa_workspace_floats(MP));
        d.mask[i] = dev_new<float>(MP);
        d.ids[i] = dev_new<int>(CHONK_DSA_TOPK);
        d.n_kept[i] = dev_new<int>(1);
    }
    k_fill<<<32, 256>>>(d.wk, CHONK_DSA_KEYDIM * CHONK_DSA_NEMBD, 1);
    k_fill<<<4, 256>>>(d.gk, CHONK_DSA_KEYDIM, 2);
    k_fill<<<4, 256>>>(d.bk, CHONK_DSA_KEYDIM, 3);
    k_fill<<<64, 256>>>(d.wq_b, CHONK_DSA_QDIM * CHONK_DSA_NEMBD, 4);
    k_fill<<<8, 256>>>(d.gq, CHONK_DSA_NEMBD, 5);
    k_fill<<<8, 256>>>(d.bq, CHONK_DSA_NEMBD, 6);
    k_fill<<<4, 256>>>(d.wproj, CHONK_DSA_QHEADS * CHONK_DSA_NEMBD, 7);
    k_fill<<<8, 256>>>(d.x, CHONK_DSA_NEMBD, 8);
    // the same key cache on both sides: the host form writes the position's key into it, the graph form into its copy
    k_fill<<<64, 256>>>(d.kc[0], (int) key_floats, 9);
    ck(cudaMemcpy(d.kc[1], d.kc[0], (size_t) key_floats * sizeof(float), cudaMemcpyDeviceToDevice), "kc copy");
    chonk_dsa_weights wt{};
    wt.wk = d.wk;
    wt.gk = d.gk;
    wt.bk = d.bk;
    wt.wq_b = d.wq_b;
    wt.gq = d.gq;
    wt.bq = d.bq;
    wt.wproj = d.wproj;
    ck(cudaDeviceSynchronize(), "fill");

    std::vector<int> hi[2], hn[2];
    std::vector<float> hm[2], hk[2];
    hi[0].resize(CHONK_DSA_TOPK);
    hi[1].resize(CHONK_DSA_TOPK);
    hn[0].resize(1);
    hn[1].resize(1);
    hm[0].resize(MP);
    hm[1].resize(MP);
    hk[0].resize((size_t) CHONK_DSA_KEYDIM);
    hk[1].resize((size_t) CHONK_DSA_KEYDIM);

    int fails = 0;
    // 4095 is the one position whose bucket is exactly pos + 1 (no padding); the others pad by up to 2x.
    const int pos_cases[] = {2048, 2049, 3000, 4095};
    std::printf("  pos  bucket  ids  count  mask  key\n");
    for (int pos : pos_cases) {
        const int cand = dsa_bucket(pos, MP);
        int2 h_ctl = ctl_make(pos, MP);
        int* d_ctl = dev_new<int>(2);
        ck(cudaMemcpy(d_ctl, &h_ctl, sizeof h_ctl, cudaMemcpyHostToDevice), "ctl");
        chonk_dsa_step_fused(d.x, d.kc[0], MP, pos, wt, d.mask[0], d.ids[0], d.n_kept[0], d.work[0]);
        chonk_dsa_step_dev(d.x, d.kc[1], MP, cand, d_ctl, wt, d.mask[1], d.ids[1], d.n_kept[1], d.work[1]);
        ck(cudaDeviceSynchronize(), "dsa step");
        for (int i = 0; i < 2; ++i) {
            ck(cudaMemcpy(hi[i].data(), d.ids[i], CHONK_DSA_TOPK * sizeof(int), cudaMemcpyDeviceToHost), "ids");
            ck(cudaMemcpy(hn[i].data(), d.n_kept[i], sizeof(int), cudaMemcpyDeviceToHost), "n");
            ck(cudaMemcpy(hm[i].data(), d.mask[i], (size_t) (pos + 1) * sizeof(float), cudaMemcpyDeviceToHost), "mask");
            ck(cudaMemcpy(hk[i].data(), d.kc[i] + (size_t) pos * CHONK_DSA_KEYDIM, CHONK_DSA_KEYDIM * sizeof(float),
                          cudaMemcpyDeviceToHost), "key");
        }
        const bool ids = hn[0] == hn[1] && hi[0] == hi[1];
        const bool count = hn[0] == hn[1];
        const bool mask = same_bits(hm[0].data(), hm[1].data(), (size_t) (pos + 1) * sizeof(float));
        const bool key = same_bits(hk[0].data(), hk[1].data(), hk[0].size() * sizeof(float));
        if (!(ids && count && mask && key)) ++fails;
        std::printf("  %4d  %6d  %3s  %5s  %4s  %3s\n", pos, cand, ids ? "ok" : "DIFF", count ? "ok" : "DIFF",
                    mask ? "ok" : "DIFF", key ? "ok" : "DIFF");
        cudaFree(d_ctl);
    }
    std::printf("  chonk_dsa_step_dev vs chonk_dsa_step_fused at %zu positions: %s\n", sizeof pos_cases / sizeof *pos_cases,
                fails == 0 ? "bit-identical" : "FAILED");

    for (int i = 0; i < 2; ++i) {
        cudaFree(d.kc[i]);
        cudaFree(d.work[i]);
        cudaFree(d.mask[i]);
        cudaFree(d.ids[i]);
        cudaFree(d.n_kept[i]);
    }
    for (float* p : {d.wk, d.gk, d.bk, d.wq_b, d.gq, d.bq, d.wproj, d.x}) cudaFree(p);
    return fails;
}

// ---------------------------------------------------------------- (2) whole model

struct Step {
    std::vector<float> logits;   // the whole vocabulary, in id order
    int best = 0;
    double submit_ms = 0, device_ms = 0, wall_ms = 0;
};

struct Pass {
    std::vector<Step> steps;
    double submit_ms = 0, device_ms = 0, wall_ms = 0;   // medians
    size_t nodes = 0;
};

// `ids[i]` is fed at position start + i; the state is walked to `start` with decode tokens first (rows() is the
// batched prompt path and not part of what this measures), so positions inside the DSA branch are reachable.
void reach(Forward& fwd, int start, int vocab, bool graph) {
    fwd.graph(graph);
    for (int at = fwd.cur_pos() + 1; at < start; ++at) fwd.token((1234 + at * 7919) % vocab, at);
}

Pass run(Forward& fwd, const std::vector<int>& ids, int start, int vocab, bool graph) {
    fwd.reset();
    reach(fwd, start, vocab, graph);
    Pass p;
    std::vector<float> lg;
    for (size_t i = 0; i < ids.size(); ++i) {
        Step s;
        fwd.token(ids[i], start + (int) i);
        fwd.logits(lg);
        s.logits = lg;
        s.best = fwd.argmax();
        const Forward::Timing t = fwd.timing();
        s.submit_ms = t.submit_ms;
        s.device_ms = t.device_ms;
        s.wall_ms = t.wall_ms;
        p.steps.push_back(std::move(s));
    }
    std::vector<double> sub, dev, wall;
    for (const Step& s : p.steps) {
        sub.push_back(s.submit_ms);
        dev.push_back(s.device_ms);
        wall.push_back(s.wall_ms);
    }
    p.submit_ms = median(sub);
    p.device_ms = median(dev);
    p.wall_ms = median(wall);
    p.nodes = fwd.graph_nodes();
    return p;
}

int model_checks(const char* model, const std::vector<int>& devs, int steps, int max_pos, int start,
                 const char* tokens) {
    Gguf g(model);
    const Geometry geo = read_geometry(g);
    check_tensors(g, geo);
    const CardPlan plan = plan_cards(g, geo, (int) devs.size());
    std::printf("(2) whole model: %s\n%s  %d card(s) on gpu", model, describe(geo).c_str(), (int) devs.size());
    for (int d : devs) std::printf(" %d", d);
    std::printf("; max_pos %d; start %d; %d step(s)\n", max_pos, start, steps);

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
    std::printf("  weights and buffers ready in %.1f s; graph wanted %s\n", ms_since(t0) / 1e3,
                fwd.graph_on() ? "yes" : "no (refused or CHONK_GRAPH=0)");
    std::fflush(stdout);

    // A/B/A/B: e, g, g, e -- the replay is the mode under test and the eager pass either side of it is the control, so
    // a drift of the box's clocks or of another job's load shows up as one pass disagreeing with its twin.
    const bool mode[4] = {false, true, true, false};
    const char* label[4] = {"eager", "replay", "replay", "eager"};
    Pass pass[4];
    for (int p = 0; p < 4; ++p) {
        const auto tp = std::chrono::steady_clock::now();
        pass[p] = run(fwd, ids, start, geo.n_vocab, mode[p]);
        std::printf("  pass %d (%s): %.2f s, submit %.2f ms, device %.2f ms, wall %.2f ms, graph %s\n", p, label[p],
                    ms_since(tp) / 1e3, pass[p].submit_ms, pass[p].device_ms, pass[p].wall_ms,
                    fwd.graph_ready() ? "captured" : "not captured");
        if (p == 1) std::printf("  %zu nodes a card\n", pass[p].nodes);
        std::fflush(stdout);
    }

    int bad = 0;
    size_t compared = 0;
    for (int p = 1; p < 4; ++p) {
        for (size_t i = 0; i < pass[0].steps.size() && i < pass[p].steps.size(); ++i) {
            ++compared;
            if (same_bits(pass[0].steps[i].logits.data(), pass[p].steps[i].logits.data(),
                          pass[0].steps[i].logits.size() * sizeof(float))) {
                continue;
            }
            ++bad;
            float dmax = 0.0f;
            for (size_t k = 0; k < pass[0].steps[i].logits.size(); ++k) {
                dmax = std::fmax(dmax, std::fabs(pass[0].steps[i].logits[k] - pass[p].steps[i].logits[k]));
            }
            if (bad <= 3) std::printf("  step %zu (pass %d): DIFF, max|d| %.3g\n", i, p, dmax);
        }
    }
    std::printf("  %zu step comparisons over the whole vocabulary: %d differing\n", compared, bad);
    std::printf("  host submit %.2f -> %.2f ms (median), device span %.2f -> %.2f ms, wall %.2f -> %.2f ms\n",
                pass[0].submit_ms, pass[1].submit_ms, pass[0].device_ms, pass[1].device_ms, pass[0].wall_ms,
                pass[1].wall_ms);
    return bad == 0 ? 0 : 1;
}

void usage() {
    std::fprintf(stderr,
                 "usage: chonk_graph2_test MODEL.gguf [--steps N] [--max-pos N] [--start N] [--gpus 1,2] [--kernels]\n");
}

}  // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* tokens = nullptr;
    std::vector<int> devs = {1, 2};
    int steps = 300, max_pos = CHONK_ATTN_MAXPOS, start = 0;
    bool kernels_only = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
            else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
            else if (a == "--start" && i + 1 < argc) start = std::stoi(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
            else if (a == "--kernels") kernels_only = true;
            else if (a == "--gpus" && i + 1 < argc) {
                devs.clear();
                std::string s = argv[++i];
                size_t at = 0;
                while (at < s.size()) {
                    const size_t comma = s.find(',', at);
                    devs.push_back(std::stoi(s.substr(at, comma == std::string::npos ? std::string::npos : comma - at)));
                    if (comma == std::string::npos) break;
                    at = comma + 1;
                }
            } else if (a == "-h" || a == "--help") {
                usage();
                return 0;
            } else if (model == nullptr && !a.empty() && a[0] != '-') model = argv[i];
            else {
                usage();
                return 2;
            }
        }
        if (model == nullptr && !kernels_only) {
            usage();
            return 2;
        }
        const int fails = dsa_checks();
        if (kernels_only || model == nullptr) return fails == 0 ? 0 : 1;
        return model_checks(model, devs, steps, max_pos, start, tokens) + (fails == 0 ? 0 : 1);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_graph2_test: %s\n", e.what());
        return 1;
    }
}
