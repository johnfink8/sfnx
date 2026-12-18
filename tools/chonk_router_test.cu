// chonk_router_test: fnx::chonk_router against a CPU transcription of llama.cpp 80ca635's
// NemoChonk MoE gating (build_moe_ffn with sigmoid gating, router bias in score space,
// expert_weights_norm, expert_weights_scale = 3.16):
//
//   prob = sigmoid(W x); sel = prob + bias; top-10 by sel (ties: lower id first);
//   weights = prob[id] / max(sum, 2^-14) * 3.16.
//
// The reference accumulates the dot in the same fixed order as the kernel (four fmaf accumulators,
// k stride 4, (s0+s1)+(s2+s3)) so scores agree bit for bit; the remaining tolerance is sigmoid's
// last ulp. Cases: random f32 router matrices, the bias applied in score space (a case that only
// selects correctly if the bias is added after the sigmoid), ties equal over more than topk experts,
// a tie exactly at the top-10 boundary, a bias that reverses the order, and probabilities small
// enough that the 2^-14 sum clamp and a sum just above it both fire. Exit 0 when every id matches
// and every weight is within 1e-6.
//
//   bin/chonk_router_test        (needs one GPU)

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_router.cuh"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "chonk_router_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// the kernel's accumulation order, transcribed
float dot_ref(const float * w, const float * x, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    if ((((unsigned long long) w | (unsigned long long) x) & 15ULL) == 0ULL) {
        for (; k + 4 <= n; k += 4) {
            const float4 a = *reinterpret_cast<const float4 *>(w + k);
            const float4 b = *reinterpret_cast<const float4 *>(x + k);
            s0 = fmaf(a.x, b.x, s0);
            s1 = fmaf(a.y, b.y, s1);
            s2 = fmaf(a.z, b.z, s2);
            s3 = fmaf(a.w, b.w, s3);
        }
    } else {
        for (; k + 4 <= n; k += 4) {
            s0 = fmaf(w[k + 0], x[k + 0], s0);
            s1 = fmaf(w[k + 1], x[k + 1], s1);
            s2 = fmaf(w[k + 2], x[k + 2], s2);
            s3 = fmaf(w[k + 3], x[k + 3], s3);
        }
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; k < n; ++k) {
        s = fmaf(w[k], x[k], s);
    }
    return s;
}

struct Route {
    std::vector<int>   id;
    std::vector<float> w;
};

Route reference(const float * W, const float * x, const float * b, int n_exp, int n_embd, int topk,
                float scale) {
    std::vector<float> prob((size_t) n_exp), sel((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        const float l = dot_ref(W + (size_t) e * n_embd, x, n_embd);
        prob[(size_t) e] = 1.0f / (1.0f + expf(-l));
        sel[(size_t) e]  = prob[(size_t) e] + b[e];
    }
    std::vector<int> order((size_t) n_exp);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int c) {
        return sel[(size_t) a] > sel[(size_t) c] ||
               (sel[(size_t) a] == sel[(size_t) c] && a < c);
    });
    Route r;
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        sum += prob[(size_t) order[(size_t) k]];
    }
    const float den = fmaxf(sum, CHONK_ROUTER_SUM_MIN);
    for (int k = 0; k < topk; ++k) {
        const int id = order[(size_t) k];
        r.id.push_back(id);
        r.w.push_back(prob[(size_t) id] / den * scale);
    }
    return r;
}

struct Case {
    std::string        name;
    std::vector<float> W;  // [n_exp][n_embd]
    std::vector<float> X;  // [n_tok][n_embd]
    std::vector<float> B;  // [n_exp]
};

// A router matrix that hands each expert a chosen logit: W[e][e] = 1, the token's dim e is the logit.
Case make_logit_case(const std::string & name, const std::vector<float> & logits,
                     const std::vector<float> & bias) {
    Case c;
    c.name = name;
    c.W.assign((size_t) CHONK_ROUTER_EXPERTS * CHONK_ROUTER_EMBD, 0.0f);
    for (int e = 0; e < CHONK_ROUTER_EXPERTS; ++e) {
        c.W[(size_t) e * CHONK_ROUTER_EMBD + (size_t) e] = 1.0f;
    }
    c.X.assign(CHONK_ROUTER_EMBD, 0.0f);
    for (int e = 0; e < CHONK_ROUTER_EXPERTS; ++e) {
        c.X[(size_t) e] = logits[(size_t) e];
    }
    c.B = bias;
    return c;
}

bool run_case(const Case & c, float scale) {
    const int n_tok = (int) (c.X.size() / CHONK_ROUTER_EMBD);

    float * d_w = nullptr, * d_x = nullptr, * d_b = nullptr, * d_wt = nullptr;
    int *   d_id = nullptr;
    ck(cudaMalloc(&d_w, c.W.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&d_x, c.X.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&d_b, c.B.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&d_id, (size_t) n_tok * CHONK_ROUTER_TOPK * sizeof(int)), "malloc");
    ck(cudaMalloc(&d_wt, (size_t) n_tok * CHONK_ROUTER_TOPK * sizeof(float)), "malloc");
    ck(cudaMemcpy(d_w, c.W.data(), c.W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_x, c.X.data(), c.X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_b, c.B.data(), c.B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");

    chonk_router(d_w, d_x, d_b, n_tok, CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD, CHONK_ROUTER_TOPK,
                 scale, d_id, d_wt);
    ck(cudaDeviceSynchronize(), "chonk_router");

    std::vector<int>   got_id((size_t) n_tok * CHONK_ROUTER_TOPK);
    std::vector<float> got_w((size_t) n_tok * CHONK_ROUTER_TOPK);
    ck(cudaMemcpy(got_id.data(), d_id, got_id.size() * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(got_w.data(), d_wt, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_b);
    cudaFree(d_id);
    cudaFree(d_wt);

    bool ok = true;
    for (int t = 0; t < n_tok && ok; ++t) {
        const Route want = reference(c.W.data(), c.X.data() + (size_t) t * CHONK_ROUTER_EMBD,
                                     c.B.data(), CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD,
                                     CHONK_ROUTER_TOPK, scale);
        for (int k = 0; k < CHONK_ROUTER_TOPK; ++k) {
            const size_t at = (size_t) t * CHONK_ROUTER_TOPK + (size_t) k;
            if (got_id[at] != want.id[(size_t) k]) {
                std::printf("%s: token %d, slot %d: id %d, want %d\n", c.name.c_str(), t, k,
                            got_id[at], want.id[(size_t) k]);
                ok = false;
                break;
            }
            if (std::fabs(got_w[at] - want.w[(size_t) k]) > 1e-6f) {
                std::printf("%s: token %d, slot %d: weight %.9g, want %.9g\n", c.name.c_str(), t, k,
                            got_w[at], want.w[(size_t) k]);
                ok = false;
                break;
            }
        }
    }

    std::printf("%-16s %s  ids:", c.name.c_str(), ok ? "ok  " : "FAIL");
    for (int k = 0; k < CHONK_ROUTER_TOPK; ++k) {
        std::printf(" %d", got_id[(size_t) k]);
    }
    double wsum = 0.0;
    for (int k = 0; k < CHONK_ROUTER_TOPK; ++k) {
        wsum += got_w[(size_t) k];
    }
    std::printf("  weight sum %.6g\n", wsum);
    return ok;
}

}  // namespace

int main() {
    using namespace fnx;
    bool ok = true;
    const float scale = CHONK_ROUTER_SCALE;

    // random f32 router: 4 tokens, then 1, so per-token independence and a single-block launch
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f), bd(0.0f, 0.2f);
        Case c;
        c.name = "random_t4";
        c.W.resize((size_t) CHONK_ROUTER_EXPERTS * CHONK_ROUTER_EMBD);
        for (float & v : c.W) v = nd(rng);
        c.X.resize((size_t) 4 * CHONK_ROUTER_EMBD);
        for (float & v : c.X) v = nd(rng);
        c.B.resize(CHONK_ROUTER_EXPERTS);
        for (float & v : c.B) v = bd(rng);
        ok = run_case(c, scale) && ok;
    }
    {
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 1.0f), bd(0.0f, 0.2f);
        Case c;
        c.name = "random_t1";
        c.W.resize((size_t) CHONK_ROUTER_EXPERTS * CHONK_ROUTER_EMBD);
        for (float & v : c.W) v = nd(rng);
        c.X.resize(CHONK_ROUTER_EMBD);
        for (float & v : c.X) v = nd(rng);
        c.B.resize(CHONK_ROUTER_EXPERTS);
        for (float & v : c.B) v = bd(rng);
        ok = run_case(c, scale) && ok;
    }

    // The bias is in score space: expert 0 has a far lower prob than every other expert (p ~ 4.5e-5
    // vs 0.5) but its bias lifts it above them. Adding the bias before the sigmoid would lose.
    {
        std::vector<float> logits(CHONK_ROUTER_EXPERTS, 0.0f);
        std::vector<float> bias(CHONK_ROUTER_EXPERTS, 0.0f);
        logits[0] = -10.0f;
        bias[0]   = 0.6f;
        ok = run_case(make_logit_case("score_bias", logits, bias), scale) && ok;
    }

    // ties: all 512 equal (ids 0..9), 12 tied above the rest, and 11 tied exactly at rank 9
    {
        std::vector<float> bias(CHONK_ROUTER_EXPERTS, 0.0f);
        ok = run_case(make_logit_case("ties_all", std::vector<float>(CHONK_ROUTER_EXPERTS, 40.0f), bias), scale) && ok;

        std::vector<float> logits(CHONK_ROUTER_EXPERTS, 0.5f);
        for (int e = 0; e < 12; ++e) logits[(size_t) e] = 40.0f;
        ok = run_case(make_logit_case("ties_above", logits, bias), scale) && ok;

        logits.assign(CHONK_ROUTER_EXPERTS, -1.0f);
        for (int e = 0; e < 9; ++e) logits[(size_t) e] = 2.0f - 0.1f * (float) e;
        for (int e = 9; e < 20; ++e) logits[(size_t) e] = 0.5f;
        ok = run_case(make_logit_case("ties_at_10", logits, bias), scale) && ok;

        // ties away from the start: ranks 8 and 9 are experts 37, 219 and 400 (ids 37 then 219)
        logits.assign(CHONK_ROUTER_EXPERTS, -1.0f);
        for (int e = 0; e < 8; ++e) logits[(size_t) e] = 2.0f - 0.1f * (float) e;
        for (int e : {400, 37, 219}) logits[(size_t) e] = 0.5f;
        ok = run_case(make_logit_case("tie_ids", logits, bias), scale) && ok;
    }

    // a bias that reverses an all-tied field
    {
        std::vector<float> bias(CHONK_ROUTER_EXPERTS);
        for (int e = 0; e < CHONK_ROUTER_EXPERTS; ++e) bias[(size_t) e] = 0.001f * (float) e;
        ok = run_case(make_logit_case("bias_reverse", std::vector<float>(CHONK_ROUTER_EXPERTS, 0.0f), bias), scale) && ok;
    }

    // norm clamp: ten p ~ 2.06e-9 sum to 2e-8 < 2^-14, so the weights stay ~1e-4, not 0.316;
    // at logit -9 the sum (~1.2e-3) is above the clamp and the weights normalize to ~3.16
    {
        std::vector<float> bias(CHONK_ROUTER_EXPERTS, 0.0f);
        ok = run_case(make_logit_case("clamp_low", std::vector<float>(CHONK_ROUTER_EXPERTS, -20.0f), bias), scale) && ok;
        ok = run_case(make_logit_case("above_clamp", std::vector<float>(CHONK_ROUTER_EXPERTS, -9.0f), bias), scale) && ok;
    }

    std::printf("chonk_router_test: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
