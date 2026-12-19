// chonk_router_chunk_test: the chunk-width router's arithmetic and its rate.
//
// The router's prefill shape is a chunk: T activation rows against the layer's 512 x 3072 f32 matrix. The row
// kernel chonk_router_scores_kernel (unchanged, and the oracle here) launched a grid of (64 expert blocks x T
// rows), so the same 6.29 MB matrix was streamed once per row -- 426 GB of L2 traffic for 0.21 GB of HBM over a
// 2418-token pass, 228.8 ms of the pass. chonk_router_scores_chunk (src/chonk_router.cuh) is the T-row GEMM: a
// warp still owns one expert's 32-lane dot, but the row lives in its registers and the CTA sweeps the chunk's
// rows, so the matrix is read once per chunk.
//
// Identity is the point, so the oracle is not a CPU model but today's kernel: the shipped row scores kernel plus
// the shipped select kernel, exactly the pair chonk_rows.cu launched at chunk width before this change. Both
// paths' prob, sel, ids and wts are memcmp'd (all T x 512 scores, and every slot of ids/wts), so a last-ulp
// difference in a logit -- which a reordered fma would produce -- is a failure. Fields: the real router matrix of
// every MoE layer of build's model (blk.*.ffn_gate_inp.weight with blk.*.exp_probs_b.bias) against 256-row chunks
// of real model vectors (token_embd rows, dequantized, raw and rms-normed to the router input's scale), the same
// matrices at odd and narrow widths (the tail of a chunk), the semantic test's tie fields as a chunk, and random
// matrices at the real gate matrices' scale.
//
// Then the rate, at the shapes the engine calls with (T = 64 ... 4096, and 2418 = a whole 2418-token prompt in one
// chunk), of the old pair, the new pair and its two halves, and of the (warps, rows staged, CTAs aimed for) knobs
// the launcher exposes, each checked bitwise before it is timed.
//
//   bin/chonk_router_chunk_test [gguf .../NemoChonk-...-00001-of-00002.gguf]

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
        std::fprintf(stderr, "chonk_router_chunk_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int N  = CHONK_ROUTER_EMBD;
constexpr int NE = CHONK_ROUTER_EXPERTS;
constexpr int KT = CHONK_ROUTER_TOPK;

// One (warps, experts a lane, CTAs aimed for) setting of the chunk kernel's launcher.
struct Cfg {
    int warps, m, ctas;
    const char * name;
};

// The pair the chunk path launched before this change: the row kernel's (expert block, row) grid and one select
// block a row. Both kernels are the shipped ones, untouched by this change.
void router_rows(const float * w, const float * x, const float * b, int n_tok, float * prob, float * sel,
                 int * ids, float * wts, cudaStream_t st = nullptr) {
    const dim3 grid((NE + chonk_router_warps - 1) / chonk_router_warps, n_tok);
    chonk_router_scores_kernel<<<grid, 32 * chonk_router_warps, 0, st>>>(w, x, b, NE, N, prob, sel);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, st>>>(prob, sel, NE, KT, CHONK_ROUTER_SCALE, ids, wts);
}

void router_chunk(const float * w, const float * x, const float * b, int n_tok, const Cfg & c, float * prob,
                  float * sel, int * ids, float * wts, cudaStream_t st = nullptr) {
    chonk_router_scores_chunk(w, x, b, n_tok, NE, N, c.warps, c.m, c.ctas, prob, sel, st);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, st>>>(prob, sel, NE, KT, CHONK_ROUTER_SCALE, ids, wts);
}

void router_chunk_exact(const float * w, const float * x, const float * b, int n_tok, const Cfg & c, float * prob,
                        float * sel, int * ids, float * wts, cudaStream_t st = nullptr) {
    chonk_router_scores_chunk_exact(w, x, b, n_tok, NE, N, c.warps, c.m, c.ctas, prob, sel, st);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, st>>>(prob, sel, NE, KT, CHONK_ROUTER_SCALE, ids, wts);
}

void router_chunk_mma(const float * w, const float * x, const float * b, int n_tok, const Cfg & c, float * prob,
                      float * sel, int * ids, float * wts, cudaStream_t st = nullptr) {
    (void) c;
    chonk_router_scores_chunk_mma_launch(w, x, b, n_tok, NE, prob, sel, st);
    chonk_router_select_kernel<<<n_tok, CHONK_ROUTER_MAX, 0, st>>>(prob, sel, NE, KT, CHONK_ROUTER_SCALE, ids, wts);
}

// ---- comparison ---------------------------------------------------------------------------------

struct Buffers {
    float * x = nullptr;      // [T][N]
    float * prob = nullptr;   // [T][NE]
    float * sel = nullptr;    // [T][NE]
    int *   ids = nullptr;    // [T][KT]
    float * wts = nullptr;    // [T][KT]
};

struct Result {
    bool ok = true;
    long bad = 0;
};

// Both paths on one chunk, bitwise over every score, both selected-id slots and both weight slots.
Result compare(const float * d_w, const float * d_b, const std::vector<float> & X, int T, const char * name,
               const Cfg & c, Buffers & a, Buffers & g) {
    const size_t ns = (size_t) T * NE, nk = (size_t) T * KT;
    ck(cudaMemcpy(a.x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(g.x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    for (Buffers * p : {&a, &g}) {
        ck(cudaMemset(p->prob, 0x7f, ns * sizeof(float)), "memset");
        ck(cudaMemset(p->sel, 0x7f, ns * sizeof(float)), "memset");
        ck(cudaMemset(p->ids, 0xff, nk * sizeof(int)), "memset");
        ck(cudaMemset(p->wts, 0xff, nk * sizeof(float)), "memset");
    }
    router_rows(d_w, a.x, d_b, T, a.prob, a.sel, a.ids, a.wts);
    router_chunk_exact(d_w, g.x, d_b, T, c, g.prob, g.sel, g.ids, g.wts);
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> pa(ns), pb(ns), sa(ns), sb(ns), wa(nk), wb(nk);
    std::vector<int>   ia(nk), ib(nk);
    ck(cudaMemcpy(pa.data(), a.prob, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(pb.data(), g.prob, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(sa.data(), a.sel, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(sb.data(), g.sel, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(ia.data(), a.ids, nk * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(ib.data(), g.ids, nk * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(wa.data(), a.wts, nk * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(wb.data(), g.wts, nk * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    Result r;
    auto note = [&](const char * what, size_t i, double va, double vb) {
        if (r.bad == 0) {
            std::printf("  %s [%s]: %s at row %zu: old %.9g (0x%08x) | new %.9g (0x%08x)\n", name, c.name, what,
                        i / (size_t) (what[1] == 's' ? NE : KT), va, *(const unsigned *) &va, vb,
                        *(const unsigned *) &vb);
        }
        r.ok = false;
        ++r.bad;
    };
    for (size_t i = 0; i < ns; ++i) {
        if (std::memcmp(&pa[i], &pb[i], sizeof(float)) != 0) note("prob", i, pa[i], pb[i]);
        if (std::memcmp(&sa[i], &sb[i], sizeof(float)) != 0) note("sel", i, sa[i], sb[i]);
    }
    for (size_t i = 0; i < nk; ++i) {
        if (ia[i] != ib[i]) {
            if (r.bad == 0) {
                std::printf("  %s [%s]: id slot %zu: old %d | new %d\n", name, c.name, i, ia[i], ib[i]);
            }
            r.ok = false;
            ++r.bad;
        }
        if (std::memcmp(&wa[i], &wb[i], sizeof(float)) != 0) note("wts", i, wa[i], wb[i]);
    }
    return r;
}

// MMA variant: not bitwise (f16 hi+lo operands, f32 HMMA accumulation), so report the rounding class and the
// selected-id/wt differences instead of memcmp'ing. The token-identity gate (chonk_tiled_gen --gen 32) is what
// ships an arithmetic change; these fields show how far any score moves.
struct MmaResult {
    double max_prob = 0.0, max_sel = 0.0, max_wt = 0.0;
    long id_diff = 0, wt_diff = 0, total_ids = 0;
    bool finite = true;
};

MmaResult compare_mma(const float * d_w, const float * d_b, const std::vector<float> & X, int T, const char * name,
                      const Cfg & c, Buffers & a, Buffers & g) {
    const size_t ns = (size_t) T * NE, nk = (size_t) T * KT;
    ck(cudaMemcpy(a.x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(g.x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    for (Buffers * p : {&a, &g}) {
        ck(cudaMemset(p->prob, 0x7f, ns * sizeof(float)), "memset");
        ck(cudaMemset(p->sel, 0x7f, ns * sizeof(float)), "memset");
        ck(cudaMemset(p->ids, 0xff, nk * sizeof(int)), "memset");
        ck(cudaMemset(p->wts, 0xff, nk * sizeof(float)), "memset");
    }
    router_rows(d_w, a.x, d_b, T, a.prob, a.sel, a.ids, a.wts);
    router_chunk_mma(d_w, g.x, d_b, T, c, g.prob, g.sel, g.ids, g.wts);
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> pa(ns), pb(ns), sa(ns), sb(ns), wa(nk), wb(nk);
    std::vector<int> ia(nk), ib(nk);
    ck(cudaMemcpy(pa.data(), a.prob, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(pb.data(), g.prob, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(sa.data(), a.sel, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(sb.data(), g.sel, ns * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(ia.data(), a.ids, nk * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(ib.data(), g.ids, nk * sizeof(int), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(wa.data(), a.wts, nk * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(wb.data(), g.wts, nk * sizeof(float), cudaMemcpyDeviceToHost), "copy");
    MmaResult r;
    for (size_t i = 0; i < ns; ++i) {
        if (!std::isfinite(pa[i]) || !std::isfinite(sa[i]) || !std::isfinite(pb[i]) || !std::isfinite(sb[i])) {
            r.finite = false;
        }
        r.max_prob = std::max(r.max_prob, (double) std::fabs(pa[i] - pb[i]));
        r.max_sel = std::max(r.max_sel, (double) std::fabs(sa[i] - sb[i]));
    }
    for (size_t i = 0; i < nk; ++i) {
        if (ia[i] != ib[i]) {
            if (r.id_diff == 0) {
                std::printf("  %s [mma]: first id slot %zu: row kernel %d | mma %d\n", name, i, ia[i], ib[i]);
            }
            ++r.id_diff;
        }
        if (std::memcmp(&wa[i], &wb[i], sizeof(float)) != 0) ++r.wt_diff;
        r.max_wt = std::max(r.max_wt, (double) std::fabs(wa[i] - wb[i]));
        ++r.total_ids;
    }
    return r;
}

// ---- timing -------------------------------------------------------------------------------------

double time_pair(bool new_path, const Cfg & c, const float * w, const float * x, const float * b, int T,
                 Buffers & p, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] {
        if (new_path) {
            router_chunk(w, x, b, T, c, p.prob, p.sel, p.ids, p.wts);
        } else {
            router_rows(w, x, b, T, p.prob, p.sel, p.ids, p.wts);
        }
    };
    for (int i = 0; i < 5; ++i) one();
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) one();
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return (double) ms / (double) reps;
}

double time_scores(bool new_path, const Cfg & c, const float * w, const float * x, const float * b, int T,
                   Buffers & p, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] {
        if (new_path) {
            chonk_router_scores_chunk_exact(w, x, b, T, NE, N, c.warps, c.m, c.ctas, p.prob, p.sel);
        } else {
            const dim3 grid((NE + chonk_router_warps - 1) / chonk_router_warps, T);
            chonk_router_scores_kernel<<<grid, 32 * chonk_router_warps>>>(w, x, b, NE, N, p.prob, p.sel);
        }
    };
    for (int i = 0; i < 5; ++i) one();
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) one();
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return (double) ms / (double) reps;
}

double time_mma_scores(const float * w, const float * x, const float * b, int T, Buffers & p, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] { chonk_router_scores_chunk_mma_launch(w, x, b, T, NE, p.prob, p.sel, nullptr); };
    for (int i = 0; i < 5; ++i) one();
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) one();
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return (double) ms / (double) reps;
}

template <int RW, int TW>
double time_mma_shape(const float * w, const float * x, const float * b, int T, Buffers & p, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] {
        chonk_router_scores_chunk_mma_launch_t<RW, TW>(w, x, b, T, NE, p.prob, p.sel, nullptr);
    };
    for (int i = 0; i < 5; ++i) one();
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) one();
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return (double) ms / (double) reps;
}

double time_select(const float * prob, const float * sel, int T, Buffers & p, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] {
        chonk_router_select_kernel<<<T, CHONK_ROUTER_MAX>>>(prob, sel, NE, KT, CHONK_ROUTER_SCALE, p.ids, p.wts);
    };
    for (int i = 0; i < 5; ++i) one();
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) one();
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return (double) ms / (double) reps;
}

double time_select_fast(const float * prob, const float * sel, int T, Buffers & p, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    auto one = [&] {
        chonk_router_select(prob, sel, NE, KT, CHONK_ROUTER_SCALE, p.ids, p.wts, T);
    };
    for (int i = 0; i < 5; ++i) one();
    ck(cudaStreamSynchronize(nullptr), "warm");
    ck(cudaEventRecord(t0), "event");
    for (int i = 0; i < reps; ++i) one();
    ck(cudaEventRecord(t1), "event");
    ck(cudaEventSynchronize(t1), "event");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "event");
    ck(cudaEventDestroy(t0), "event");
    ck(cudaEventDestroy(t1), "event");
    return (double) ms / (double) reps;
}

int reps_for(double ms_one, double target) {   // enough calls to time, not enough to wait
    const int r = (int) (target / (ms_one > 0.0 ? ms_one : 1.0));
    return std::max(2, std::min(400, r));
}

// ---- fields -------------------------------------------------------------------------------------

float rms_scale(const float * v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double) v[i] * (double) v[i];
    return (float) (1.0 / std::sqrt(s / (double) n));
}

std::vector<float> read_tensor_f32(const Gguf & g, const std::string & name, int n) {
    const Tensor & t = g.t(name);
    if (t.type != T_F32) {
        std::fprintf(stderr, "chonk_router_chunk_test: %s is not f32\n", name.c_str());
        std::exit(1);
    }
    if ((int) (t.nbytes / sizeof(float)) != n) {
        std::fprintf(stderr, "chonk_router_chunk_test: %s holds %zu floats, want %d\n", name.c_str(),
                     t.nbytes / sizeof(float), n);
        std::exit(1);
    }
    std::vector<float> v((size_t) n);
    std::memcpy(v.data(), t.data, t.nbytes);
    return v;
}

// Row `row` of an embedding-like tensor as f32; MXFP4 or Q8_0 dequantized (the model stores token_embd that way).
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
        const uint8_t * r = t.data + (size_t) row * t.row_bytes();
        for (int i = 0; i < n / 32; ++i) {
            const uint8_t * blk = r + (size_t) i * 34;
            __half d;
            std::memcpy(&d, blk, sizeof d);
            const float fd = __half2float(d);
            const int8_t * q = (const int8_t *) (blk + 2);
            for (int j = 0; j < 32; ++j) v[(size_t) i * 32 + (size_t) j] = (float) q[j] * fd;
        }
    } else {
        std::fprintf(stderr, "chonk_router_chunk_test: token_embd type %s, want f32, MXFP4 or Q8_0\n",
                     type_name(t.type).c_str());
        std::exit(1);
    }
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    std::mt19937 rng(20261218);
    std::normal_distribution<float> nd(0.0f, 1.0f), bd(0.0f, 0.2f);

    float * d_w = nullptr, * d_b = nullptr;
    ck(cudaMalloc(&d_w, (size_t) NE * N * sizeof(float)), "malloc");
    ck(cudaMalloc(&d_b, (size_t) NE * sizeof(float)), "malloc");

    // the widest chunk this test drives: 4096 rows, the engine's kRowsMax
    const int TMAX = 4096;
    Buffers a, g;
    for (Buffers * p : {&a, &g}) {
        ck(cudaMalloc(&p->x, (size_t) TMAX * N * sizeof(float)), "malloc");
        ck(cudaMalloc(&p->prob, (size_t) TMAX * NE * sizeof(float)), "malloc");
        ck(cudaMalloc(&p->sel, (size_t) TMAX * NE * sizeof(float)), "malloc");
        ck(cudaMalloc(&p->ids, (size_t) TMAX * KT * sizeof(int)), "malloc");
        ck(cudaMalloc(&p->wts, (size_t) TMAX * KT * sizeof(float)), "malloc");
    }

    // the shipped configuration, and the knobs the launcher exposes (warps a block, experts a lane, CTAs the row
    // split aims for). 0 warps is the row kernel, i.e. the old path through the same launcher.
    const Cfg ship{CHONK_ROUTER_CHUNK_WARPS, CHONK_ROUTER_CHUNK_M, CHONK_ROUTER_CHUNK_CTAS, "ship"};
    std::vector<Cfg> cfgs;
    cfgs.push_back(ship);
    for (int w : {8, 16}) {
        for (int m : {1, 2}) {
            if (w == 16 && m == 2) continue;   // 512 threads x 2 experts a lane spills the register file
            for (int ctas : {160, 320, 640, 1280}) {
                char * name = new char[32];
                std::snprintf(name, 32, "w%d m%d c%d", w, m, ctas);
                cfgs.push_back(Cfg{w, m, ctas, name});
            }
        }
    }

    bool ok = true;
    long n_fields = 0, n_real = 0;
    const std::string gguf = argc > 1 ? argv[1]
                                      : std::string("/home/joe/models/nemochonk/"
                                                    "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf");
    Gguf * gp = nullptr;
    try {
        gp = new Gguf(gguf);
    } catch (const std::exception & e) {
        std::printf("fields: no gguf (%s)\n", e.what());
    }

    std::vector<float> W, B;
    std::vector<std::string> layers;
    std::vector<std::vector<float>> vecs;   // real model vectors, 256 rows' worth
    if (gp != nullptr) {
        for (const auto & kv : gp->tensors()) {
            const std::string & n = kv.first;
            static const char kSuffix[] = "ffn_gate_inp.weight";
            const size_t sl = sizeof kSuffix - 1;
            if (n.size() > sl && n.compare(n.size() - sl, sl, kSuffix) == 0) {
                layers.push_back(n.substr(0, n.size() - sl));
            }
        }
        std::sort(layers.begin(), layers.end());
        const Tensor & te = gp->t("token_embd.weight");
        const int n_rows = (int) te.nrows();
        const int want = 256;
        for (int i = 0; i < want; ++i) {
            const int r = (int) (rng() % (unsigned) n_rows);
            vecs.push_back(read_row_f32(te, r, N));
        }
        for (int i = 0; i < want; ++i) {   // the same rows rms-normed to unit rms: the router input's scale
            const std::vector<float> & src = vecs[(size_t) i];
            std::vector<float> v(src);
            const float s = rms_scale(v.data(), N);
            for (float & z : v) z *= s;
            for (float z : v) {
                if (!std::isfinite(z)) {
                    std::fprintf(stderr, "chonk_router_chunk_test: non-finite model vector\n");
                    std::exit(1);
                }
            }
            vecs.push_back(std::move(v));
        }
    }

    // ---- identity: every MoE layer's real matrix against 256-row chunks of real model vectors ----------
    if (gp != nullptr && !layers.empty()) {
        for (const std::string & p : layers) {
            W = read_tensor_f32(*gp, p + "ffn_gate_inp.weight", NE * N);
            B = read_tensor_f32(*gp, p + "exp_probs_b.bias", NE);
            ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            for (int set = 0; set < 2; ++set) {   // raw rows, then rms-normed rows
                std::vector<float> X((size_t) 256 * N);
                for (int r = 0; r < 256; ++r) {
                    std::memcpy(X.data() + (size_t) r * N, vecs[(size_t) (set * 256 + r)].data(),
                                (size_t) N * sizeof(float));
                }
                const Result res = compare(d_w, d_b, X, 256, p.c_str(), ship, a, g);
                if (!res.ok) {
                    std::printf("  %s: %ld values differ\n", p.c_str(), res.bad);
                    ok = false;
                }
                n_fields += 256;
                n_real += 256;
            }
        }
        std::printf("identity: %ld real fields at chunk width 256 (%zu MoE layers x 256 rows, raw and rms-normed "
                    "token_embd rows): %s\n", n_real, layers.size(), ok ? "bit-identical" : "DIFF");
    }

    // ---- identity: chunk tails and other widths, every layer, one row set -------------------------------
    if (gp != nullptr && !layers.empty()) {
        bool tail_ok = true;
        long n_tail = 0;
        for (int T : {1, 3, 7, 37, 64, 1024}) {
            for (const std::string & p : layers) {
                W = read_tensor_f32(*gp, p + "ffn_gate_inp.weight", NE * N);
                B = read_tensor_f32(*gp, p + "exp_probs_b.bias", NE);
                ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
                ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
                std::vector<float> X((size_t) T * N);
                for (int r = 0; r < T; ++r) {
                    std::memcpy(X.data() + (size_t) r * N, vecs[(size_t) (r % 256)].data(), (size_t) N * sizeof(float));
                }
                char name[64];
                std::snprintf(name, sizeof name, "%s/T%d", p.c_str(), T);
                const Result res = compare(d_w, d_b, X, T, name, ship, a, g);
                if (!res.ok) {
                    std::printf("  %s: %ld values differ\n", name, res.bad);
                    tail_ok = false;
                }
                n_tail += T;
            }
        }
        std::printf("identity: %ld real fields over widths 1, 3, 7, 37, 64, 1024: %s\n", n_tail,
                    tail_ok ? "bit-identical" : "DIFF");
        ok = ok && tail_ok;
    }

    // ---- identity: the semantic test's tie fields, as a chunk of 8 rows each -----------------------------
    {
        bool tie_ok = true;
        auto tie_chunk = [&](const std::vector<float> & logits, const std::vector<float> & bias,
                             const char * name) {
            std::vector<float> I((size_t) NE * N, 0.0f);
            for (int e = 0; e < NE; ++e) I[(size_t) e * N + (size_t) e] = 1.0f;
            ck(cudaMemcpy(d_w, I.data(), I.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            std::vector<float> X((size_t) 8 * N, 0.0f);
            for (int r = 0; r < 8; ++r) {
                for (int e = 0; e < NE; ++e) X[(size_t) r * N + (size_t) e] = logits[(size_t) e];
            }
            const Result res = compare(d_w, d_b, X, 8, name, ship, a, g);
            if (!res.ok) {
                std::printf("  %s: %ld values differ\n", name, res.bad);
                tie_ok = false;
            }
        };
        const std::vector<float> zero_bias((size_t) NE, 0.0f);
        tie_chunk(std::vector<float>((size_t) NE, 40.0f), zero_bias, "ties_all");
        std::vector<float> boundary((size_t) NE, -1.0f);
        for (int e = 0; e < 9; ++e) boundary[(size_t) e] = 2.0f - 0.1f * (float) e;
        for (int e = 9; e < 20; ++e) boundary[(size_t) e] = 0.5f;
        tie_chunk(boundary, zero_bias, "ties_at_10");
        std::vector<float> sparse((size_t) NE, -1.0f);
        for (int e = 0; e < 8; ++e) sparse[(size_t) e] = 2.0f - 0.1f * (float) e;
        for (int e : {400, 37, 219}) sparse[(size_t) e] = 0.5f;
        tie_chunk(sparse, zero_bias, "tie_ids");
        std::vector<float> zeros((size_t) NE, -1.0f);
        for (int e = 0; e < 9; ++e) zeros[(size_t) e] = 2.0f - 0.1f * (float) e;
        zeros[100] = 0.0f;
        zeros[200] = -0.0f;
        tie_chunk(zeros, zero_bias, "tie_signed_zero");
        std::vector<float> bias_rev((size_t) NE);
        for (int e = 0; e < NE; ++e) bias_rev[(size_t) e] = 0.001f * (float) e;
        tie_chunk(std::vector<float>((size_t) NE, 0.0f), bias_rev, "bias_reverse");
        std::printf("identity: tie fields as 8-row chunks: %s\n", tie_ok ? "bit-identical" : "DIFF");
        ok = ok && tie_ok;
    }

    // ---- identity: random matrices at the real gate matrices' scale -------------------------------------
    {
        bool rnd_ok = true;
        long n_rnd = 0;
        for (int it = 0; it < 4; ++it) {
            W.assign((size_t) NE * N, 0.0f);
            B.assign((size_t) NE, 0.0f);
            for (float & v : W) v = nd(rng) * 0.02f;
            for (float & v : B) v = bd(rng);
            ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            const int T = 256;
            std::vector<float> X((size_t) T * N);
            for (float & v : X) v = nd(rng);
            char name[48];
            std::snprintf(name, sizeof name, "random_m%02d", it);
            const Result res = compare(d_w, d_b, X, T, name, ship, a, g);
            if (!res.ok) {
                std::printf("  %s: %ld values differ\n", name, res.bad);
                rnd_ok = false;
            }
            n_rnd += T;
        }
        std::printf("identity: %ld random fields (4 matrices at the real scale x 256-row chunks): %s\n", n_rnd,
                    rnd_ok ? "bit-identical" : "DIFF");
        ok = ok && rnd_ok;
    }

    // ---- MMA rounding class on the same real fields at chunk widths 256 and 1024 ------------------------
    if (gp != nullptr && !layers.empty()) {
        MmaResult s256, s1024;
        bool mma_ok = true;
        for (const std::string & p : layers) {
            W = read_tensor_f32(*gp, p + "ffn_gate_inp.weight", NE * N);
            B = read_tensor_f32(*gp, p + "exp_probs_b.bias", NE);
            ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
            for (int set = 0; set < 2; ++set) {
                std::vector<float> X((size_t) 256 * N);
                for (int r = 0; r < 256; ++r)
                    std::memcpy(X.data() + (size_t) r * N, vecs[(size_t) (set * 256 + r)].data(),
                                (size_t) N * sizeof(float));
                const MmaResult r0 = compare_mma(d_w, d_b, X, 256, p.c_str(), ship, a, g);
                s256.id_diff += r0.id_diff;
                s256.wt_diff += r0.wt_diff;
                s256.total_ids += r0.total_ids;
                s256.max_prob = std::max(s256.max_prob, r0.max_prob);
                s256.max_sel = std::max(s256.max_sel, r0.max_sel);
                s256.max_wt = std::max(s256.max_wt, r0.max_wt);
                mma_ok = mma_ok && r0.finite;
            }
            std::vector<float> X((size_t) 1024 * N);
            for (int r = 0; r < 1024; ++r)
                std::memcpy(X.data() + (size_t) r * N, vecs[(size_t) (256 + r % 256)].data(),
                            (size_t) N * sizeof(float));
            const MmaResult r1 = compare_mma(d_w, d_b, X, 1024, p.c_str(), ship, a, g);
            s1024.id_diff += r1.id_diff;
            s1024.wt_diff += r1.wt_diff;
            s1024.total_ids += r1.total_ids;
            s1024.max_prob = std::max(s1024.max_prob, r1.max_prob);
            s1024.max_sel = std::max(s1024.max_sel, r1.max_sel);
            s1024.max_wt = std::max(s1024.max_wt, r1.max_wt);
            mma_ok = mma_ok && r1.finite;
        }
        auto report = [&](const char * what, const MmaResult & s) {
            std::printf("mma rounding: %s (%ld id slots): prob maxdiff %.3g, sel maxdiff %.3g, wt maxdiff %.3g, "
                        "id slots differ %ld (%.3f%%), wt slots differ %ld\n", what, s.total_ids, s.max_prob,
                        s.max_sel, s.max_wt, s.id_diff, 100.0 * s.id_diff / (double) s.total_ids, s.wt_diff);
        };
        report("real fields width 256", s256);
        report("real fields width 1024", s1024);
        if (!mma_ok || s256.max_sel > 1e-4 || s1024.max_sel > 1e-4) {
            std::printf("identity: MMA rounding outside the f16 hi+lo class: FAIL\n");
            ok = false;
        }
    }

    if (!ok) {
        std::printf("chonk_router_chunk_test: FAIL (arithmetic)\n");
        return 1;
    }

    // ---- the launcher's other shapes, and every config, on one real matrix and a random chunk ------------
    std::vector<float> Xr((size_t) TMAX * N);
    {
        W.assign((size_t) NE * N, 0.0f);
        B.assign((size_t) NE, 0.0f);
        for (float & v : W) v = nd(rng) * 0.02f;
        for (float & v : B) v = bd(rng);
        for (float & v : Xr) v = nd(rng);
        ck(cudaMemcpy(d_w, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_b, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    }
    {
        bool sweep_ok = true;
        for (const Cfg & c : cfgs) {
            const std::vector<float> X(Xr.begin(), Xr.begin() + (size_t) 256 * N);
            const Result res = compare(d_w, d_b, X, 256, "random_m00", c, a, g);
            if (!res.ok) {
                std::printf("  config %s: %ld values differ\n", c.name, res.bad);
                sweep_ok = false;
            }
        }
        std::printf("identity: %zu launcher configs at width 256: %s\n", cfgs.size(),
                    sweep_ok ? "bit-identical" : "DIFF");
        ok = ok && sweep_ok;
    }

    // ---- the rate ---------------------------------------------------------------------------------------
    ck(cudaMemcpy(a.x, Xr.data(), Xr.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    const double mb_w = (double) NE * (double) N * 4.0 / 1e6;
    std::printf("\nscores: %.2f MB of router matrix a layer; the row kernel reads it once a row, the chunk kernel "
                "once a chunk (x the row splits)\n", mb_w);
    std::printf("%6s %10s %10s %10s %10s %10s %10s %10s %7s %9s %7s %7s %6s\n", "T", "old pair", "new pair",
                "old sc", "exact sc", "mma sc", "select", "fast sel", "speedup", "new GB/s", "Wread", "Xread",
                "CTAs");
    for (int T : {64, 256, 1024, 2418, 4096}) {
        const double ms_old0 = time_scores(false, ship, d_w, a.x, d_b, T, a, 2);
        const int reps = reps_for(ms_old0 * 2.5, 400.0);   // pair: row scores + select vs chunk scores + select
        const double ms_oldp = time_pair(false, ship, d_w, a.x, d_b, T, a, reps);
        const double ms_newp = time_pair(true, ship, d_w, a.x, d_b, T, g, reps);
        const double ms_olds = time_scores(false, ship, d_w, a.x, d_b, T, a, reps);
        const double ms_news = time_scores(true, ship, d_w, a.x, d_b, T, g, reps);
        const double ms_mma = time_mma_scores(d_w, a.x, d_b, T, g, reps);
        const double ms_sel = time_select(g.prob, g.sel, T, g, reps);
        const double ms_selfast = time_select_fast(g.prob, g.sel, T, g, reps);
        const int exb = (NE + ship.warps * ship.m - 1) / (ship.warps * ship.m);
        const int splits = std::max(1, (ship.ctas + exb - 1) / exb);
        const int rpc = std::max(1, (T + splits - 1) / splits);
        const int ncta = exb * (int) ((T + rpc - 1) / rpc);
        const double r_w = (double) ((T + rpc - 1) / rpc);
        const double gb_x = (double) exb * (double) T * (double) N * 4.0 / 1e9;
        std::printf("%6d %9.3fms %9.3fms %9.3fms %9.3fms %9.3fms %9.3fms %9.3fms %6.2fx %8.1f %6.2fGB %6.3fGB "
                    "%6d\n",
                    T, ms_oldp, ms_newp, ms_olds, ms_news, ms_mma, ms_sel, ms_selfast, ms_oldp / ms_newp,
                    mb_w * r_w / ms_news, mb_w * r_w, gb_x, ncta);
    }

    // the MMA tile shapes: wider tiles trade CTAs for fewer repeated weight/activation reads; the per-output
    // arithmetic is the same kb0 / i / kh / product order, so every shape is bit-identical to the 64 x 64 tile.
    {
        std::printf("\nmma shapes (scores kernel only, ms): bitwise identity against 64x64\n");
        for (int T : {512, 1024, 1536, 2418, 4096}) {
            const double base = time_mma_shape<2, 2>(d_w, a.x, d_b, T, g, 2);
            const int reps = reps_for(base, 300.0);
            std::vector<float> rp((size_t) T * NE), rs((size_t) T * NE);
            chonk_router_scores_chunk_mma_launch_t<2, 2>(d_w, a.x, d_b, T, NE, g.prob, g.sel, nullptr);
            ck(cudaDeviceSynchronize(), "shape ref");
            ck(cudaMemcpy(rp.data(), g.prob, rp.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(rs.data(), g.sel, rs.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
            auto check = [&](bool & same) {
                std::vector<float> hp((size_t) T * NE), hs((size_t) T * NE);
                ck(cudaDeviceSynchronize(), "shape run");
                ck(cudaMemcpy(hp.data(), g.prob, hp.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
                ck(cudaMemcpy(hs.data(), g.sel, hs.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
                same = std::memcmp(hp.data(), rp.data(), hp.size() * sizeof(float)) == 0 &&
                       std::memcmp(hs.data(), rs.data(), hs.size() * sizeof(float)) == 0;
                if (!same) ok = false;
            };
            bool s24 = true, s42 = true, s44 = true;
            chonk_router_scores_chunk_mma_launch_t<2, 4>(d_w, a.x, d_b, T, NE, g.prob, g.sel, nullptr);
            check(s24);
            chonk_router_scores_chunk_mma_launch_t<4, 2>(d_w, a.x, d_b, T, NE, g.prob, g.sel, nullptr);
            check(s42);
            chonk_router_scores_chunk_mma_launch_t<4, 4>(d_w, a.x, d_b, T, NE, g.prob, g.sel, nullptr);
            check(s44);
            std::printf("%6d  64x64 %7.3f  64x128 %7.3f (%s)  128x64 %7.3f (%s)  128x128 %7.3f (%s)\n", T, base,
                        time_mma_shape<2, 4>(d_w, a.x, d_b, T, g, reps), s24 ? "same" : "DIFF",
                        time_mma_shape<4, 2>(d_w, a.x, d_b, T, g, reps), s42 ? "same" : "DIFF",
                        time_mma_shape<4, 4>(d_w, a.x, d_b, T, g, reps), s44 ? "same" : "DIFF");
            bool s16 = true;
            auto time16 = [&](auto launch) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int i = 0; i < 5; ++i) launch();
                cudaStreamSynchronize(nullptr);
                cudaEventRecord(e0);
                for (int i = 0; i < reps; ++i) launch();
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                return (double) ms / (double) reps;
            };
            auto l3 = [&]() {
                chonk_router_scores_chunk_mma16_launch<3>(d_w, a.x, d_b, T, NE, g.prob, g.sel, nullptr);
            };
            auto l4 = [&]() {
                chonk_router_scores_chunk_mma16_launch<4>(d_w, a.x, d_b, T, NE, g.prob, g.sel, nullptr);
            };
            l4();
            check(s16);
            std::printf("%6d  mma16 minb4 %7.3f minb3 %7.3f (%s)\n", T, time16(l4), time16(l3), s16 ? "same" : "DIFF");
        }
    }

    // the knobs, at the two widths the engine runs (2418 = a whole prompt, 1024 = its chunk)
    std::printf("\nconfigs at 2418 and 1024 rows (scores kernel only, ms; ctas = the CTAs the row split aims for,\n"
                "i.e. how many row groups the chunk is cut into):\n%6s", "T");
    for (const Cfg & c : cfgs) std::printf(" %9s", c.name);
    std::printf("\n");
    for (int T : {2418, 1024}) {
        const double ms_old = time_scores(false, ship, d_w, a.x, d_b, T, a, 2);
        const int reps = reps_for(ms_old, 300.0);
        std::printf("%6d", T);
        for (const Cfg & c : cfgs) {
            std::printf(" %9.3f", time_scores(true, c, d_w, a.x, d_b, T, g, reps));
        }
        std::printf("\n");
    }

    std::printf("\nchonk_router_chunk_test: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
