// chonk_router_rate_test: the decode router's rate, and the identity of the ids and weights the shipped path
// writes against the kernel it replaced.
//
// The oracle is not a CPU model: it is today's scores kernel, copied verbatim below (router_scores_old_kernel)
// and driven through the shipped select, so agreement is a bitwise claim (memcmp on ids and on wts), not a
// tolerance. Fields: the real router matrix of every MoE layer of build's model (blk.*.ffn_gate_inp.weight,
// f32, with blk.*.exp_probs_b.bias), each crossed with
//   * real model vectors: token_embd rows, dequantized (the tensor is MXFP4), raw and rms-normed to the router
//     input's unit rms,
//   * random vectors at the same scale,
// plus 10 random matrices at the real gate matrices' scale x 30 random vectors, plus the tie fields the
// semantic test (tools/chonk_router_test.cu) pins: all-equal, a tie at the top-10 boundary, a tie away from the
// start, a signed-zero tie, and a bias that reverses an all-tied field.
//
// Timing is the decode shape: one token, n_exp 512, n_embd 3072. us a call, GB/s over the 6.29 MB of router
// weights a layer must read (the stage's only irreducible traffic), and the launches a call issues. The launch
// floor (an empty kernel, back to back) is measured in the same run so the fixed cost is visible.
//
//   bin/chonk_router_rate_test [gguf .../NemoChonk-...-00001-of-00002.gguf]

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "../src/chonk_mxfp4.cuh"
#include "../src/chonk_router.cuh"
#include "../src/gguf.hpp"

using namespace fnx;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "chonk_router_rate_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- the oracle: the scores kernel as it shipped, verbatim -------------------------------------

__global__ __launch_bounds__(256) void router_scores_old_kernel(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ bias,
        int n_exp, int n_embd, float * __restrict__ prob, float * __restrict__ sel) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.y;
    const int e = warp;
    if (e >= n_exp) {
        return;
    }
    const float * xt = x + (size_t) tok * n_embd;
    const float * wr = w + (size_t) e * n_embd;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = lane * 4;
    for (; k + 3 < n_embd; k += 128) {
        s0 = fmaf(wr[k + 0], xt[k + 0], s0);
        s1 = fmaf(wr[k + 1], xt[k + 1], s1);
        s2 = fmaf(wr[k + 2], xt[k + 2], s2);
        s3 = fmaf(wr[k + 3], xt[k + 3], s3);
    }
    float s = (s0 + s1) + (s2 + s3);
    for (k = lane + (n_embd / 128) * 128; k < n_embd; k += 32) {
        s = fmaf(wr[k], xt[k], s);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) {
        const float p = chonk_router_sigmoid(s);
        prob[(size_t) tok * n_exp + e] = p;
        sel[(size_t) tok * n_exp + e] = p + bias[e];
    }
}

// The select kernel as it shipped, verbatim (the block-wide masked max, two __syncthreads a pass).
__global__ __launch_bounds__(CHONK_ROUTER_MAX) void router_select_old_kernel(
        const float * __restrict__ prob, const float * __restrict__ sel, int n_exp, int topk, float scale,
        int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ float    s_sel[CHONK_ROUTER_MAX];
    __shared__ unsigned s_taken[CHONK_ROUTER_MAX / 32];
    __shared__ float    s_bv[CHONK_ROUTER_MAX / 32];
    __shared__ int      s_bi[CHONK_ROUTER_MAX / 32];
    __shared__ int      s_id[CHONK_ROUTER_MAX];
    const int e = threadIdx.x;
    const int tok = blockIdx.x;
    const float * pr = prob + (size_t) tok * n_exp;
    const float * se = sel + (size_t) tok * n_exp;
    const int nwarp = (int) (blockDim.x >> 5);
    for (int i = e; i < n_exp; i += blockDim.x) {
        s_sel[i] = se[i];
    }
    if (e < CHONK_ROUTER_MAX / 32) {
        s_taken[e] = 0u;
    }
    __syncthreads();
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);
    for (int k = 0; k < topk; ++k) {
        const bool alive = e < n_exp && ((s_taken[e >> 5] >> (e & 31)) & 1u) == 0u;
        float v = alive ? s_sel[e] : -INFINITY;
        int i_at = alive ? e : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int oi = __shfl_down_sync(0xffffffffu, i_at, off);
            if (ov > v || (ov == v && oi < i_at)) { v = ov; i_at = oi; }
        }
        if (lane == 0) { s_bv[warp] = v; s_bi[warp] = i_at; }
        __syncthreads();
        if (warp == 0) {
            v = lane < nwarp ? s_bv[lane] : -INFINITY;
            i_at = lane < nwarp ? s_bi[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int oi = __shfl_down_sync(0xffffffffu, i_at, off);
                if (ov > v || (ov == v && oi < i_at)) { v = ov; i_at = oi; }
            }
            if (lane == 0) {
                s_id[k] = i_at;
                s_taken[i_at >> 5] |= 1u << (i_at & 31);
            }
        }
        __syncthreads();
    }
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

constexpr int kWarpsOld = 8;

void router_old(const float * w, const float * x, const float * bias, int n_tok, int n_exp, int n_embd,
                int topk, float scale, int * ids, float * wts, float * prob, float * sel,
                cudaStream_t stream = nullptr) {
    const dim3 grid((unsigned) ((n_exp + kWarpsOld - 1) / kWarpsOld), (unsigned) n_tok);
    router_scores_old_kernel<<<grid, 256, 0, stream>>>(w, x, bias, n_exp, n_embd, prob, sel);
    router_select_old_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, stream>>>(prob, sel, n_exp, topk, scale, ids, wts);
}

__global__ void router_empty_kernel(int * out) {
    if (blockIdx.x == 0xffffffffu) {
        out[0] = 1;
    }
}

// ---- comparison --------------------------------------------------------------------------------

// Both paths on one field, bitwise: ids and wts (memcmp, so a -0.0 or a last-ulp weight is a failure). The
// matrices' device copies and the scratch are the caller's, so a matrix is uploaded once for all its fields.
struct Result {
    bool ok = true;
    int  bad = 0;
};

Result compare(const float * d_w, const float * d_b, const std::vector<float> & X, const char * name, float scale,
               int * d_ia, float * d_wa, int * d_ib, float * d_wb, float * dp, float * ds, float * d_x) {
    const int n_tok = (int) (X.size() / CHONK_ROUTER_EMBD);
    const size_t nw = (size_t) n_tok * CHONK_ROUTER_TOPK;
    ck(cudaMemcpy(d_x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemset(d_ia, 0xff, nw * sizeof(int)), "memset");
    ck(cudaMemset(d_ib, 0xff, nw * sizeof(int)), "memset");
    ck(cudaMemset(d_wa, 0xff, nw * sizeof(float)), "memset");
    ck(cudaMemset(d_wb, 0xff, nw * sizeof(float)), "memset");
    router_old(d_w, d_x, d_b, n_tok, CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD, CHONK_ROUTER_TOPK, scale, d_ia, d_wa,
               dp, ds);
    chonk_router(d_w, d_x, d_b, n_tok, CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD, CHONK_ROUTER_TOPK, scale, d_ib,
                 d_wb);
    ck(cudaDeviceSynchronize(), "run");
    std::vector<int>   ha(nw), hb(nw);
    std::vector<float> fa(nw), fb(nw);
    ck(cudaMemcpy(ha.data(), d_ia, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hb.data(), d_ib, nw * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fa.data(), d_wa, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(fb.data(), d_wb, nw * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    Result r;
    for (size_t i = 0; i < nw; ++i) {
        if (ha[i] != hb[i] || std::memcmp(&fa[i], &fb[i], sizeof(float)) != 0) {
            if (r.bad == 0) {
                std::printf("  %s: row %zu slot %zu: old id %d w %.9g (0x%08x) | new id %d w %.9g (0x%08x)\n",
                            name, i / (size_t) CHONK_ROUTER_TOPK, i % (size_t) CHONK_ROUTER_TOPK, ha[i], fa[i],
                            *(const unsigned *) &fa[i], hb[i], fb[i], *(const unsigned *) &fb[i]);
            }
            r.ok = false;
            ++r.bad;
        }
    }
    return r;
}

// ---- timing ------------------------------------------------------------------------------------

// back-to-back cost of one call, in us, for `which`: 0 old scores, 1 old select, 2 old pair, 3 shipped
// chonk_router, 4 new scores alone, 5 empty kernel
float time_one(int which, const float * d_w, const float * d_x, const float * d_b, int * ids, float * wts,
               float * prob, float * sel, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] {
        switch (which) {
            case 0:
                router_scores_old_kernel<<<dim3((CHONK_ROUTER_EXPERTS + kWarpsOld - 1) / kWarpsOld, 1), 256>>>(
                        d_w, d_x, d_b, CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD, prob, sel);
                break;
            case 1:
                router_select_old_kernel<<<1, CHONK_ROUTER_MAX>>>(prob, sel, CHONK_ROUTER_EXPERTS,
                                                                  CHONK_ROUTER_TOPK, CHONK_ROUTER_SCALE, ids, wts);
                break;
            case 2:
                router_old(d_w, d_x, d_b, 1, CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD, CHONK_ROUTER_TOPK,
                           CHONK_ROUTER_SCALE, ids, wts, prob, sel);
                break;
            case 3:
                chonk_router(d_w, d_x, d_b, 1, CHONK_ROUTER_EXPERTS, CHONK_ROUTER_EMBD, CHONK_ROUTER_TOPK,
                             CHONK_ROUTER_SCALE, ids, wts);
                break;
            case 4:
                chonk_router_scores_kernel<<<dim3((CHONK_ROUTER_EXPERTS + chonk_router_warps - 1) /
                                                      chonk_router_warps, 1),
                                             32 * chonk_router_warps>>>(d_w, d_x, d_b, CHONK_ROUTER_EXPERTS,
                                                                        CHONK_ROUTER_EMBD, prob, sel);
                break;
            case 6:
                chonk_router_select_kernel<<<1, CHONK_ROUTER_MAX>>>(prob, sel, CHONK_ROUTER_EXPERTS,
                                                                   CHONK_ROUTER_TOPK, CHONK_ROUTER_SCALE, ids, wts);
                break;
            default:
                router_empty_kernel<<<1, 32>>>(ids);
                break;
        }
    };
    for (int i = 0; i < 300; ++i) {   // warm up: the first launches load the module
        one();
    }
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) {
        one();
    }
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return ms * 1000.0f / (float) reps;
}

// ---- fields ------------------------------------------------------------------------------------

float rms_scale(const float * v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double) v[i] * (double) v[i];
    return (float) (1.0 / std::sqrt(s / (double) n));
}

std::vector<float> read_tensor_f32(const Gguf & g, const std::string & name, int n) {
    const Tensor & t = g.t(name);
    if (t.type != T_F32) {
        std::fprintf(stderr, "chonk_router_rate_test: %s is not f32\n", name.c_str());
        std::exit(1);
    }
    if ((int) (t.nbytes / sizeof(float)) != n) {
        std::fprintf(stderr, "chonk_router_rate_test: %s holds %zu floats, want %d\n", name.c_str(),
                     t.nbytes / sizeof(float), n);
        std::exit(1);
    }
    std::vector<float> v((size_t) n);
    std::memcpy(v.data(), t.data, t.nbytes);
    return v;
}

// Row `row` of an embedding-like tensor as f32; MXFP4 dequantized (the model stores token_embd that way).
std::vector<float> read_row_f32(const Tensor & t, int row, int n) {
    std::vector<float> v((size_t) n);
    if (t.type == T_F32) {
        std::memcpy(v.data(), (const float *) t.data + (size_t) row * n, (size_t) n * sizeof(float));
    } else if (t.type == T_MXFP4) {
        const mxfp4_block * b = (const mxfp4_block *) (t.data + (size_t) row * t.row_bytes());
        for (int i = 0; i < n / MXFP4_QK; ++i) {
            mxfp4_dequant_block(b[i], v.data() + (size_t) i * MXFP4_QK);
        }
    } else if (t.type == T_Q8_0) {   // ggml's q8_0: half d, then 32 int8 values
        const uint8_t * row = t.data + (size_t) row * t.row_bytes();
        for (int i = 0; i < n / 32; ++i) {
            const uint8_t * blk = row + (size_t) i * 34;
            __half d;
            std::memcpy(&d, blk, sizeof d);
            const float fd = __half2float(d);
            const int8_t * q = (const int8_t *) (blk + 2);
            for (int j = 0; j < 32; ++j) v[(size_t) i * 32 + (size_t) j] = (float) q[j] * fd;
        }
    } else {
        std::fprintf(stderr, "chonk_router_rate_test: token_embd type %s, want f32, MXFP4 or Q8_0\n",
                     type_name(t.type).c_str());
        std::exit(1);
    }
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    const float scale = CHONK_ROUTER_SCALE;
    const int N = CHONK_ROUTER_EMBD, NE = CHONK_ROUTER_EXPERTS, TOPK = CHONK_ROUTER_TOPK;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f), bd(0.0f, 0.2f);

    // device memory: one matrix and one activation at a time, so the run stays small whatever the field count
    float * d_w = nullptr, * d_b = nullptr, * d_x = nullptr, * dp = nullptr, * ds = nullptr, * wts = nullptr;
    int *   ids = nullptr, * ia = nullptr, * ib = nullptr;
    float * wa = nullptr, * wb = nullptr;
    ck(cudaMalloc(&d_w, (size_t) NE * N * sizeof(float)), "malloc");
    ck(cudaMalloc(&d_b, (size_t) NE * sizeof(float)), "malloc");
    ck(cudaMalloc(&d_x, (size_t) N * sizeof(float)), "malloc");
    ck(cudaMalloc(&dp, (size_t) NE * sizeof(float)), "malloc");
    ck(cudaMalloc(&ds, (size_t) NE * sizeof(float)), "malloc");
    ck(cudaMalloc(&ids, (size_t) TOPK * sizeof(int)), "malloc");
    ck(cudaMalloc(&wts, (size_t) TOPK * sizeof(float)), "malloc");
    ck(cudaMalloc(&ia, (size_t) TOPK * sizeof(int)), "malloc");
    ck(cudaMalloc(&ib, (size_t) TOPK * sizeof(int)), "malloc");
    ck(cudaMalloc(&wa, (size_t) TOPK * sizeof(float)), "malloc");
    ck(cudaMalloc(&wb, (size_t) TOPK * sizeof(float)), "malloc");

    bool   ok = true;
    size_t n_fields = 0, n_real = 0;
    const std::string gguf = argc > 1 ? argv[1]
                                      : std::string("/home/joe/models/nemochonk/"
                                                    "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf");
    Gguf * gp = nullptr;
    try {
        gp = new Gguf(gguf);
    } catch (const std::exception & e) {
        std::printf("fields: no gguf (%s)\n", e.what());
    }

    // ---- phase one: every MoE layer's real router matrix x real model vectors --------------------------
    if (gp != nullptr) {
        std::vector<std::string> layers;
        for (const auto & kv : gp->tensors()) {
            const std::string & n = kv.first;
            static const char kSuffix[] = "ffn_gate_inp.weight";
            const size_t sl = sizeof kSuffix - 1;
            if (n.size() > sl && n.compare(n.size() - sl, sl, kSuffix) == 0) {
                layers.push_back(n.substr(0, n.size() - sl));
            }
        }
        std::sort(layers.begin(), layers.end());

        // real model vectors: 6 token_embd rows raw (the residual stream's own scale) and the same 6 rms-normed
        // to unit rms, which is the scale a router input has after ffn_pre_exp_norm
        const Tensor & te = gp->t("token_embd.weight");
        const int n_rows = (int) te.nrows();
        std::vector<int> rows;
        for (int i = 0; i < 6; ++i) rows.push_back((int) (rng() % (unsigned) n_rows));
        std::vector<std::vector<float>> vecs;
        for (int r : rows) vecs.push_back(read_row_f32(te, r, N));
        for (int r : rows) {
            std::vector<float> v = read_row_f32(te, r, N);
            const float s = rms_scale(v.data(), N);
            for (float & z : v) z *= s;
            vecs.push_back(std::move(v));
        }
        for (const auto & v : vecs) {   // the fields must be finite: a NaN would only test the select's contract
            for (float z : v) {
                if (!std::isfinite(z)) {
                    std::fprintf(stderr, "chonk_router_rate_test: non-finite model vector\n");
                    std::exit(1);
                }
            }
        }

        std::vector<float> W, B;
        for (const std::string & p : layers) {
            W = read_tensor_f32(*gp, p + "ffn_gate_inp.weight", NE * N);
            B = read_tensor_f32(*gp, p + "exp_probs_b.bias", NE);
            ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            for (const auto & v : vecs) {
                const Result r = compare(d_w, d_b, v, p.c_str(), scale, ia, wa, ib, wb, dp, ds, d_x);
                if (!r.ok) {
                    std::printf("  %s: %d of %d slots differ\n", p.c_str(), r.bad, TOPK);
                    ok = false;
                }
                ++n_fields;
                ++n_real;
            }
        }
        std::printf("fields: %zu real (the router matrix of each of %zu MoE layers x %zu real model vectors: "
                    "token_embd rows raw and rms-normed)\n", n_real, layers.size(), vecs.size());
    }

    // ---- phase two: 10 random matrices at the real gate matrices' scale x 30 activations ----------------
    {
        std::vector<float> X((size_t) N);
        for (int it = 0; it < 10; ++it) {
            std::vector<float> W((size_t) NE * N), B((size_t) NE);
            for (float & v : W) v = nd(rng) * 0.02f;
            for (float & v : B) v = bd(rng);
            ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            for (int k = 0; k < 30; ++k) {
                for (float & v : X) v = nd(rng);
                char name[48];
                std::snprintf(name, sizeof name, "random_m%02d_x%02d", it, k);
                const Result r = compare(d_w, d_b, X, name, scale, ia, wa, ib, wb, dp, ds, d_x);
                if (!r.ok) {
                    std::printf("  %s: %d of %d slots differ\n", name, r.bad, TOPK);
                    ok = false;
                }
                ++n_fields;
            }
        }
        std::printf("fields: 300 random (10 matrices at the real scale x 30 activations)\n");
    }

    // ---- phase three: the tie fields the semantic test pins ---------------------------------------------
    {
        auto logit_case = [&](const std::vector<float> & logits, const std::vector<float> & bias,
                              const char * name) {
            std::vector<float> W((size_t) NE * N, 0.0f);
            for (int e = 0; e < NE; ++e) W[(size_t) e * N + (size_t) e] = 1.0f;
            ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            std::vector<float> X((size_t) N, 0.0f);
            for (int e = 0; e < NE; ++e) X[(size_t) e] = logits[(size_t) e];
            const Result r = compare(d_w, d_b, X, name, scale, ia, wa, ib, wb, dp, ds, d_x);
            if (!r.ok) {
                std::printf("  %s: %d of %d slots differ\n", name, r.bad, TOPK);
                ok = false;
            }
            ++n_fields;
        };
        std::vector<float> zero_bias((size_t) NE, 0.0f);
        logit_case(std::vector<float>((size_t) NE, 40.0f), zero_bias, "ties_all");
        std::vector<float> boundary((size_t) NE, -1.0f);
        for (int e = 0; e < 9; ++e) boundary[(size_t) e] = 2.0f - 0.1f * (float) e;
        for (int e = 9; e < 20; ++e) boundary[(size_t) e] = 0.5f;
        logit_case(boundary, zero_bias, "ties_at_10");
        std::vector<float> sparse((size_t) NE, -1.0f);
        for (int e = 0; e < 8; ++e) sparse[(size_t) e] = 2.0f - 0.1f * (float) e;
        for (int e : {400, 37, 219}) sparse[(size_t) e] = 0.5f;
        logit_case(sparse, zero_bias, "tie_ids");
        std::vector<float> zeros((size_t) NE, -1.0f);
        for (int e = 0; e < 9; ++e) zeros[(size_t) e] = 2.0f - 0.1f * (float) e;
        zeros[100] = 0.0f;
        zeros[200] = -0.0f;
        logit_case(zeros, zero_bias, "tie_signed_zero");
        std::vector<float> bias_rev((size_t) NE);
        for (int e = 0; e < NE; ++e) bias_rev[(size_t) e] = 0.001f * (float) e;
        logit_case(std::vector<float>((size_t) NE, 0.0f), bias_rev, "bias_reverse");
        std::printf("fields: 5 tie cases\n");
    }

    std::printf("identity: %zu fields, today's scores kernel + shipped select vs shipped chonk_router: %s\n",
                n_fields, ok ? "bit-identical ids and wts" : "DIFF");
    if (!ok) {
        std::printf("chonk_router_rate_test: FAIL\n");
        return 1;
    }

    // ---- timing: the decode shape, one token --------------------------------------------------------------
    std::vector<float> Wr((size_t) NE * N), Xr((size_t) N), Br((size_t) NE);
    for (float & v : Wr) v = nd(rng) * 0.02f;
    for (float & v : Xr) v = nd(rng);
    for (float & v : Br) v = bd(rng);
    ck(cudaMemcpy(d_w, Wr.data(), Wr.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_x, Xr.data(), Xr.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_b, Br.data(), Br.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");

    const int   reps = 3000;
    const float us_empty = time_one(5, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const float us_scores_old = time_one(0, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const float us_select_old = time_one(1, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const float us_pair_old = time_one(2, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const float us_scores_new = time_one(4, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const float us_select_new = time_one(6, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const long  l0 = chonk_router_launches;
    const float us_shipped = time_one(3, d_w, d_x, d_b, ids, wts, dp, ds, reps);
    const long  launches = (chonk_router_launches - l0) / (reps + 300);
    const float mb = (float) NE * (float) N * 4.0f / 1e6f;
    auto gbs = [&](float us) { return (double) mb / (double) us * 1000.0; };

    std::printf("weights per layer %.2f MB, decode shape 1 token x %d experts x %d embd, %d calls a timing\n", mb,
                NE, N, reps);
    std::printf("launch floor (empty kernel, 1 block)  %8.3f us\n", us_empty);
    std::printf("old    scores kernel      %8.3f us  %7.1f GB/s   (1 launch, weights only)\n", us_scores_old,
                gbs(us_scores_old));
    std::printf("old    select kernel      %8.3f us\n", us_select_old);
    std::printf("old    pair (2 launches)  %8.3f us  %7.1f GB/s\n", us_pair_old, gbs(us_pair_old));
    std::printf("new    scores kernel      %8.3f us  %7.1f GB/s\n", us_scores_new, gbs(us_scores_new));
    std::printf("new    prefill select      %8.3f us   (the one block a token kernel, unchanged; the decode\n"
                "                                      path's wide select is inside the chonk_router figure)\n",
                us_select_new);
    std::printf("new    chonk_router       %8.3f us  %7.1f GB/s  (%ld launch(es) a call)\n", us_shipped,
                gbs(us_shipped), launches);
    std::printf("per layer: %.3f -> %.3f us   (%.2fx)   per token (28 MoE layers): %.3f -> %.3f ms\n",
                us_pair_old, us_shipped, us_pair_old / us_shipped, us_pair_old * 28.0f / 1000.0f,
                us_shipped * 28.0f / 1000.0f);
    std::printf("of the new figure: scores %.3f us (%.1f GB/s counting its whole duration, %.1f GB/s of body), "
                "the rest the wide select\n", us_scores_new, gbs(us_scores_new),
                mb / (us_scores_new - us_empty) * 1000.0);
    std::printf("chonk_router_rate_test: ok\n");
    return 0;
}
