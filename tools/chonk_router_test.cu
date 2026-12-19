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
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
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

// The O(n_exp^2) rank select that chonk_router_select_kernel replaced, verbatim: the identity oracle. Not a
// CPU reference -- it is the exact kernel that defined the shipped ids and weights, so agreement is the
// claim, not a tolerance.
__global__ __launch_bounds__(CHONK_ROUTER_MAX) void select_rank_oracle_kernel(
        const float * __restrict__ prob, const float * __restrict__ sel, int n_exp, int topk, float scale,
        int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ int s_id[CHONK_ROUTER_MAX];
    const int e = threadIdx.x;
    const int tok = blockIdx.x;
    const float * pr = prob + (size_t) tok * n_exp;
    const float * se = sel + (size_t) tok * n_exp;
    for (int i = e; i < n_exp; i += blockDim.x) {
        const float v = se[i];
        int rank = 0;
        for (int j = 0; j < n_exp; ++j) {
            const float u = se[j];
            if (u > v || (u == v && j < i)) {
                ++rank;
            }
        }
        if (rank < topk) {
            s_id[rank] = i;
        }
    }
    __syncthreads();
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sum += pr[s_id[k]];
        }
        const float den = fmaxf(sum, CHONK_ROUTER_SUM_MIN);
        int * out_id = ids + (size_t) tok * topk;
        float * out_w = wts + (size_t) tok * topk;
        for (int k = 0; k < topk; ++k) {
            out_id[k] = s_id[k];
            out_w[k] = pr[s_id[k]] / den * scale;
        }
    }
}

// Both selects on the same arrays, then a bitwise comparison of ids and weights (memcmp, so a -0.0/+0.0 or a
// last-ulp weight difference is a failure, not a tolerance miss).
bool select_identical(int n_tok, int n_exp, int topk, const std::vector<float> & prob,
                      const std::vector<float> & sel, const char * name, bool quiet = false) {
    float * dp = nullptr, * ds = nullptr;
    int *   ia = nullptr, * ib = nullptr, * ic = nullptr;
    float * wa = nullptr, * wb = nullptr, * wc = nullptr;
    const size_t nw = (size_t) n_tok * (size_t) topk;
    ck(cudaMalloc(&dp, prob.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&ds, sel.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&ia, nw * sizeof(int)), "malloc");
    ck(cudaMalloc(&ib, nw * sizeof(int)), "malloc");
    ck(cudaMalloc(&ic, nw * sizeof(int)), "malloc");
    ck(cudaMalloc(&wa, nw * sizeof(float)), "malloc");
    ck(cudaMalloc(&wb, nw * sizeof(float)), "malloc");
    ck(cudaMalloc(&wc, nw * sizeof(float)), "malloc");
    ck(cudaMemcpy(dp, prob.data(), prob.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ds, sel.data(), sel.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemset(ia, 0xff, nw * sizeof(int)), "memset");
    ck(cudaMemset(ib, 0xff, nw * sizeof(int)), "memset");
    ck(cudaMemset(ic, 0xff, nw * sizeof(int)), "memset");
    ck(cudaMemset(wa, 0xff, nw * sizeof(float)), "memset");
    ck(cudaMemset(wb, 0xff, nw * sizeof(float)), "memset");
    ck(cudaMemset(wc, 0xff, nw * sizeof(float)), "memset");
    select_rank_oracle_kernel<<<n_tok, CHONK_ROUTER_MAX>>>(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ia, wa);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX>>>(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ib, wb);
    chonk_router_select(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ic, wc, n_tok);
    ck(cudaDeviceSynchronize(), "select");
    std::vector<int>   ha(nw), hb(nw), hc(nw);
    std::vector<float> fa(nw), fb(nw), fc(nw);
    ck(cudaMemcpy(ha.data(), ia, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hb.data(), ib, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hc.data(), ic, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fa.data(), wa, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fb.data(), wb, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fc.data(), wc, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    const bool ok_masked = std::memcmp(ha.data(), hb.data(), nw * sizeof(int)) == 0 &&
                           std::memcmp(fa.data(), fb.data(), nw * sizeof(float)) == 0;
    const bool ok_fast = std::memcmp(ha.data(), hc.data(), nw * sizeof(int)) == 0 &&
                         std::memcmp(fa.data(), fc.data(), nw * sizeof(float)) == 0;
    const bool ok = ok_masked && ok_fast;
    if (!ok) {
        for (size_t i = 0; i < nw; ++i) {
            if (ha[i] != hb[i] || std::memcmp(&fa[i], &fb[i], sizeof(float)) != 0) {
                std::printf("%s: row %zu slot %zu: rank id %d w %.9g (0x%08x) | masked id %d w %.9g "
                            "(0x%08x)\n", name, i / (size_t) topk, i % (size_t) topk, ha[i], fa[i],
                            *(const unsigned *) &fa[i], hb[i], fb[i], *(const unsigned *) &fb[i]);
                break;
            }
            if (ha[i] != hc[i] || std::memcmp(&fa[i], &fc[i], sizeof(float)) != 0) {
                std::printf("%s: row %zu slot %zu: rank id %d w %.9g (0x%08x) | fast id %d w %.9g "
                            "(0x%08x)\n", name, i / (size_t) topk, i % (size_t) topk, ha[i], fa[i],
                            *(const unsigned *) &fa[i], hc[i], fc[i], *(const unsigned *) &fc[i]);
                break;
            }
        }
    }
    if (!quiet) {
        std::printf("select %-20s n_exp %3d topk %2d tok %d  %s\n", name, n_exp, topk, n_tok,
                    ok ? "identical" : "DIFF");
    }
    cudaFree(dp);
    cudaFree(ds);
    cudaFree(ia);
    cudaFree(ib);
    cudaFree(ic);
    cudaFree(wa);
    cudaFree(wb);
    cudaFree(wc);
    return ok;
}

// A field of `n_exp` scores for `n_tok` rows: random probabilities (so a reordered sum changes the weight
// bits) plus biased scores taken from a caller-chosen set of values (so ties are exact, not approximate).
bool select_case(int n_tok, int n_exp, int topk, const std::vector<float> & sel_row,
                 const std::vector<float> & prob_row, const char * name) {
    std::vector<float> sel((size_t) n_tok * n_exp), prob((size_t) n_tok * n_exp);
    for (int t = 0; t < n_tok; ++t) {
        for (int e = 0; e < n_exp; ++e) {
            const size_t at = (size_t) t * n_exp + (size_t) e;
            sel[at]  = sel_row[(size_t) e % sel_row.size()];
            prob[at] = prob_row[(size_t) e % prob_row.size()];
        }
    }
    return select_identical(n_tok, n_exp, topk, prob, sel, name);
}

// The masked-max passes must reproduce the rank select on every order, in every tie, at every n_exp/topk.
bool select_identity(std::mt19937 & rng) {
    bool ok = true;
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> prob512((size_t) CHONK_ROUTER_EXPERTS);
    for (float & v : prob512) v = ud(rng);

    // all 512 equal: ranks 0..9 are ids 0..9, and a reordered sum shows up in the weight bits
    ok = select_case(1, CHONK_ROUTER_EXPERTS, 10, std::vector<float>(CHONK_ROUTER_EXPERTS, 40.0f), prob512,
                     "ties_all") && ok;

    // 11 experts tied exactly at rank 9: the top-10 needs ids 9 and 10, in that order
    std::vector<float> boundary(CHONK_ROUTER_EXPERTS, -1.0f);
    for (int e = 0; e < 9; ++e) boundary[(size_t) e] = 2.0f - 0.1f * (float) e;
    for (int e = 9; e < 20; ++e) boundary[(size_t) e] = 0.5f;
    ok = select_case(1, CHONK_ROUTER_EXPERTS, 10, boundary, prob512, "ties_at_10") && ok;

    // the rank-9 slot is a tie between +0.0 (id 100) and -0.0 (id 200): equal under ==, different bits
    std::vector<float> zeros(CHONK_ROUTER_EXPERTS, -1.0f);
    for (int e = 0; e < 9; ++e) zeros[(size_t) e] = 2.0f - 0.1f * (float) e;
    zeros[100] = 0.0f;
    zeros[200] = -0.0f;
    ok = select_case(1, CHONK_ROUTER_EXPERTS, 10, zeros, prob512, "tie_signed_zero") && ok;

    // ties away from the start: ranks 8..10 are ids 37, 219, 400
    std::vector<float> sparse(CHONK_ROUTER_EXPERTS, -1.0f);
    for (int e = 0; e < 8; ++e) sparse[(size_t) e] = 2.0f - 0.1f * (float) e;
    for (int e : {400, 37, 219}) sparse[(size_t) e] = 0.5f;
    ok = select_case(1, CHONK_ROUTER_EXPERTS, 10, sparse, prob512, "tie_ids") && ok;

    // a dense alphabet: many scores above topk share one value, 4 tokens in one launch
    std::vector<float> alphabet(CHONK_ROUTER_EXPERTS);
    for (float & v : alphabet) v = (float) ((int) (rng() % 5) - 2);
    ok = select_case(4, CHONK_ROUTER_EXPERTS, 10, alphabet, prob512, "alphabet_t4") && ok;

    // n_exp below the block size (dead threads must never win) and topk at both contracts
    ok = select_case(1, 128, 10, alphabet, prob512, "n_exp_128") && ok;
    ok = select_case(1, 100, 10, alphabet, prob512, "n_exp_100") && ok;
    ok = select_case(1, 32, 3, alphabet, prob512, "n_exp_32_topk3") && ok;
    ok = select_case(1, 32, 32, alphabet, prob512, "topk_eq_n_exp") && ok;
    ok = select_case(1, CHONK_ROUTER_EXPERTS, 1, boundary, prob512, "topk_1") && ok;

    // every score in the 2^-14 clamp region: the denominator is the clamped constant, weights stay tiny
    ok = select_case(1, CHONK_ROUTER_EXPERTS, 10, std::vector<float>(CHONK_ROUTER_EXPERTS, -20.0f), prob512,
                     "clamp_low") && ok;

    // many random fields, values drawn from a small pool so ties land everywhere including the boundary
    int n_sweep = 0;
    bool sweep_ok = true;
    for (int it = 0; it < 300 && sweep_ok; ++it) {
        static const int exps[] = {512, 512, 512, 256, 128, 100, 64, 32, 17};
        static const int ks[]   = {1, 3, 10};
        const int n_exp = exps[rng() % (sizeof(exps) / sizeof(exps[0]))];
        int topk = ks[rng() % 3];
        if (topk > n_exp) topk = n_exp;
        const int n_tok = 1 + (int) (rng() % 3);
        const int nval = 1 + (int) (rng() % 12);
        std::vector<float> pool((size_t) nval);
        for (float & v : pool) v = ud(rng) - 0.5f;
        std::vector<float> sel((size_t) n_tok * n_exp), prob((size_t) n_tok * n_exp);
        for (size_t i = 0; i < sel.size(); ++i) {
            sel[i]  = pool[(size_t) (rng() % (unsigned) nval)];
            prob[i] = ud(rng);
        }
        char name[48];
        std::snprintf(name, sizeof name, "rnd%03d_e%d_k%d", it, n_exp, topk);
        sweep_ok = select_identical(n_tok, n_exp, topk, prob, sel, name, true) && sweep_ok;
        ++n_sweep;
    }
    std::printf("select %-20s %4d random fields           %s\n", "random_sweep", n_sweep,
                sweep_ok ? "identical" : "DIFF");
    ok = ok && sweep_ok;
    std::printf("chonk_router_select identity: %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// Back-to-back per-launch cost of the two selects, one block, same data, same stream: the fair comparison of
// the two bodies. Ends with a correctness re-check of what the timed launches actually wrote.
void select_timing(int n_exp, int topk, int reps) {
    std::vector<float> prob((size_t) n_exp), sel((size_t) n_exp);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (int e = 0; e < n_exp; ++e) {
        prob[(size_t) e] = ud(rng);
        sel[(size_t) e]  = prob[(size_t) e] + 0.25f * ud(rng);
    }
    float * dp = nullptr, * ds = nullptr, * wa = nullptr, * wb = nullptr;
    int *   ia = nullptr, * ib = nullptr;
    const size_t nw = (size_t) topk;
    ck(cudaMalloc(&dp, prob.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&ds, sel.size() * sizeof(float)), "malloc");
    ck(cudaMalloc(&ia, nw * sizeof(int)), "malloc");
    ck(cudaMalloc(&ib, nw * sizeof(int)), "malloc");
    ck(cudaMalloc(&wa, nw * sizeof(float)), "malloc");
    ck(cudaMalloc(&wb, nw * sizeof(float)), "malloc");
    ck(cudaMemcpy(dp, prob.data(), prob.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ds, sel.data(), sel.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    float us[2] = {0.0f, 0.0f};
    for (int which = 0; which < 2; ++which) {
        for (int i = 0; i < 200; ++i) {  // warm up: the first launches pay the module load
            if (which == 0) {
                chonk_router_select_kernel<<<1, CHONK_ROUTER_MAX>>>(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ia, wa);
            } else {
                select_rank_oracle_kernel<<<1, CHONK_ROUTER_MAX>>>(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ib, wb);
            }
        }
        ck(cudaStreamSynchronize(nullptr), "warm");
        ck(cudaEventRecord(t0), "event");
        for (int i = 0; i < reps; ++i) {
            if (which == 0) {
                chonk_router_select_kernel<<<1, CHONK_ROUTER_MAX>>>(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ia, wa);
            } else {
                select_rank_oracle_kernel<<<1, CHONK_ROUTER_MAX>>>(dp, ds, n_exp, topk, CHONK_ROUTER_SCALE, ib, wb);
            }
        }
        ck(cudaEventRecord(t1), "event");
        ck(cudaEventSynchronize(t1), "event");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "event");
        us[which] = ms * 1000.0f / (float) reps;
    }
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    std::vector<int>   ha(nw), hb(nw);
    std::vector<float> fa(nw), fb(nw);
    ck(cudaMemcpy(ha.data(), ia, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hb.data(), ib, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fa.data(), wa, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fb.data(), wb, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    const bool ok = std::memcmp(ha.data(), hb.data(), nw * sizeof(int)) == 0 &&
                    std::memcmp(fa.data(), fb.data(), nw * sizeof(float)) == 0;
    std::printf("select time/launch  masked %.3f us   rank %.3f us   (%d launches each, 1 block, "
                "%d experts, topk %d)  %s\n", us[0], us[1], reps, n_exp, topk, ok ? "identical" : "DIFF");
    cudaFree(dp);
    cudaFree(ds);
    cudaFree(ia);
    cudaFree(ib);
    cudaFree(wa);
    cudaFree(wb);
}

}  // namespace

int main() {
    using namespace fnx;
    bool ok = true;
    const float scale = CHONK_ROUTER_SCALE;

    // the selection rewrite first: the masked-max passes against the rank rule that shipped, bit for bit
    {
        std::mt19937 rng(23);
        ok = select_identity(rng) && ok;
        select_timing(CHONK_ROUTER_EXPERTS, CHONK_ROUTER_TOPK, 20000);
    }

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
