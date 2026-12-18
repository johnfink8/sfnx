// Whole-token CUDA graph capture for NemoChonk's dense path (pos < 2048): is it legal, does a replay reproduce the
// eager token bit for bit, and what does it cost?
//
// The harness stands up one card's worth of the forward's buffers on each of two cards (the 2-card width split's
// shapes: 12 GDN groups, 8 query heads, 2048 MoE rows, 768 latent), with stand-in weights of the same type and shape
// (Q8_0 for the projections, MXFP4 for the experts and the dense FFN, the real 512x3072 router, the real 40-layer
// kind mix: 4 dense, 28 MoE of which 8 are attention, 8 mixer-only). It then runs the same kernel sequence
// Forward::token issues -- quantize + dp4a matvec, batch GDP (gdp_groups_step_batch, 12 groups, one launch), fused MoE
// (router -> latent down -> moe_fused -> routed norm -> latent up -> shared expert), the device-side peer ring, the
// elementwise reads/norms/writes -- once eagerly and then inside one capture per card, and replays it.
//
// Reported:
//   (a) capture legality: per-card capture, node/edge count, and each host call the real token() makes that a capture
//       refuses, with the error it gets (plus two-devices-in-one-graph, second-capture and frozen-tag hazards)
//   (b) numerics: replay vs eager on x / upd / att / logits, at pos 0 and again at pos 1 (the position and the ring
//       tag are device-side, so the same graph replays at a new position with no graph update)
//   (c) cost: eager launches vs one graph launch per card, device wall time, interleaved, min/median of REPS, plus
//       host submit time
//
// Measured here (2x V100-PCIE-32GB, CUDA 12.9): 1384 nodes / 1383 edges per card; capture 28.7 ms host for both,
// instantiate 10.7 + 10.5 ms; a replay is bit-identical to the eager token on x / upd / att / logits for both cards
// at pos 0, pos 1 and a second token row; device wall time is the token's GPU work either way (eager 14.48 ms min vs
// replay 13.74 ms min on a quiet card, medians 14.86 vs 14.93), while host submit drops from 6.5 ms to 0.97 ms.
//
// Build (no Makefile target; the files this owns are src/chonk_graph.cuh and this one):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 \
//       -Xcompiler -pthread -o /tmp/chonk_graph_test tools/chonk_graph_test.cu
// Run (GPU1,2 are the free cards; the harness wants both):
//   CUDA_VISIBLE_DEVICES=1,2 /tmp/chonk_graph_test
//
// ~900 MiB of device weights per card (the expert arenas are the real 512-expert ones at a card's 2048x768 shape),
// ~40 MiB of activations and state per card.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_elem.cuh"
#include "../src/chonk_gdp.cuh"
#include "../src/chonk_gdp_batch.cuh"
#include "../src/chonk_graph.cuh"
#include "../src/chonk_moe_fused.cuh"
#include "../src/chonk_model.hpp"
#include "../src/chonk_mxfp4.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/chonk_router.cuh"

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "%s:%d  %s -> %s\n", __FILE__, __LINE__, #x,                        \
                         cudaGetErrorString(e_));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

namespace {

using namespace fnx;
using namespace fnx::chonk;

constexpr int N_EMB = ELEM_N;              // 3072: the embedding, the streams, every residual width
constexpr int LAT = 768;                   // the MoE latent
constexpr int SG = kGdpS;                  // 128: a GDN group's key/state dim
constexpr int GS = kGdpS * kGdpS;          // one group's state
constexpr int GCH = kGdpCh;                // 704: one group's conv channels
constexpr int NG = 12;                     // this card's GDN groups (24 split over two cards)
constexpr int LD = NG * GCH;               // 8448: the compact conv row
constexpr int KBASE = NG * SG;             // 1536
constexpr int VBASE = KBASE + 3 * NG * SG; // 6144
constexpr int HEADS = CHONK_ATTN_HEADS;    // 16
constexpr int HDIM = CHONK_ATTN_HDIM;      // 256
constexpr int NHEAD = 8;                   // this card's query heads
constexpr int N_ATTN = 8;                  // this model's attention layers
constexpr int MAXPOS = 64;                 // the KV cache's length; the kernel is the real 2048-capable one
constexpr int NEXP = CHONK_ROUTER_EXPERTS; // 512
constexpr int TOPK = 10;
constexpr int NFF = 2048;                  // this card's expert rows (of 4096)
constexpr int NVOCAB = 512;                // this card's vocabulary stand-in rows
constexpr int NLAYER = 40;
constexpr int RSLOT = N_EMB;               // ring slot stride, as chonk_forward's k_ring_sum uses it
constexpr float EPS = 1e-5f;
constexpr int REPS = 16;

constexpr int64_t EXP_UP_STRIDE = (int64_t) NFF * (LAT / MXFP4_QK) * sizeof(mxfp4_block);
constexpr int64_t EXP_DOWN_STRIDE = (int64_t) LAT * (NFF / MXFP4_QK) * sizeof(mxfp4_block);

// ---------------------------------------------------------------- kernels

// Q8_0 / MXFP4 stand-in weights: a fixed, non-degenerate pattern, so a matvec's output depends on every block.
__global__ void k_fill_q8(q8_0_block* w, int64_t nblocks) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nblocks;
         i += (int64_t) gridDim.x * blockDim.x) {
        q8_0_block b;
        b.d = __half_as_ushort(__float2half_rn(0.001953125f));  // 2^-9, exact
        for (int j = 0; j < Q8_0_QK; ++j) b.qs[j] = (int8_t) (((i * 37 + j * 13 + (i >> 5)) & 0x1f) - 16);
        w[i] = b;
    }
}

__global__ void k_fill_mxfp4(mxfp4_block* w, int64_t nblocks) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nblocks;
         i += (int64_t) gridDim.x * blockDim.x) {
        mxfp4_block b;
        b.e = 127;  // scale 2^-1
        for (int j = 0; j < MXFP4_QK / 2; ++j) b.qs[j] = (uint8_t) ((i * 29 + j * 7 + (i >> 3)) & 0xff);
        w[i] = b;
    }
}

__global__ void k_fill_uniform(float* p, int64_t n, unsigned seed) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const unsigned h = (unsigned) (i * 2654435761u + seed * 2246822519u);
        p[i] = ((float) ((h >> 9) & 0xff) / 255.0f) - 0.5f;
    }
}

__global__ void k_add(float* a, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// chonk_forward's k_ring_sum with the one change capture needs: the tag is bumped in device memory by the kernel
// itself, and the slot comes from that tag, so a replay publishes a new tag instead of the host's frozen one. The
// spin is bounded so a missing peer fails (err = 1) instead of hanging the card.
__global__ __launch_bounds__(1024) void k_ring_sum_dev(float* __restrict__ upd, float* __restrict__ send,
                                                      const float* __restrict__ recv,
                                                      unsigned* __restrict__ my_flag,
                                                      const volatile unsigned* peer_flag,
                                                      unsigned* __restrict__ tag_ctr, int n,
                                                      unsigned* __restrict__ err) {
    __shared__ unsigned s_tag;
    if (threadIdx.x == 0) s_tag = atomicAdd(tag_ctr, 1u) + 1u;
    __syncthreads();
    const unsigned tag = s_tag;
    const size_t slot = (size_t) (tag & 1u);
    float* s = send + slot * RSLOT;
    const float* r = recv + slot * RSLOT;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = upd[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        my_flag[slot] = tag;
        __threadfence_system();
        const long long t0 = clock64();
        while (peer_flag[slot] != tag) {
            if (clock64() - t0 > 20000000000LL) {  // ~15 s at 1.3 GHz: a lost peer, never an in-stream wait
                *err = 1u;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) upd[i] += r[i];
}

// ---------------------------------------------------------------- buffers

struct LayerCtx {
    float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
    float *routed_norm = nullptr, *conv_w = nullptr, *ssm_norm = nullptr;
    float *hc_ar = nullptr, *hc_aw = nullptr, *hc_fr = nullptr, *hc_fw = nullptr;
    float *hc_am = nullptr, *hc_fm = nullptr, *hc_mr = nullptr;
};

struct Ctx {
    int card = 0, dev = -1;
    cudaStream_t st = nullptr;
    bool ring = false;

    // activations, one card's worth (Forward::CardState)
    float *x = nullptr, *m = nullptr, *cur = nullptr, *sc = nullptr, *upd = nullptr, *sh = nullptr;
    float *ln = nullptr, *latent = nullptr, *gu = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr;
    __half *kc = nullptr, *vc = nullptr;
    float *win = nullptr, *hist = nullptr, *state = nullptr;
    float *alph = nullptr, *bet = nullptr, *zg = nullptr, *gdp_y = nullptr;
    float *gdp_gates = nullptr, *head_read = nullptr, *out_norm = nullptr;
    int *ids = nullptr;
    float *wts = nullptr;
    float *logits = nullptr;
    float *moe_gu = nullptr, *moe_y = nullptr;
    int *moe_tickets = nullptr;
    float *ring_send = nullptr;
    unsigned *ring_flag = nullptr, *tag_ctr = nullptr, *ring_err = nullptr;
    int *pos_dev = nullptr;
    q8_1_block *xq = nullptr;
    float *small = nullptr;  // the per-layer norms' and hc mixes' arena
    LayerCtx lc[NLAYER];

    // weights (one copy per card; every layer reuses them -- the shapes are what the kernels see)
    q8_0_block *wq_a = nullptr, *wk_a = nullptr, *wv_a = nullptr, *wo_a = nullptr;
    q8_0_block *wq_g = nullptr, *wk_g = nullptr, *wv_g = nullptr, *wg_g = nullptr;
    q8_0_block *walpha = nullptr, *wbeta = nullptr, *wo_g = nullptr;
    q8_0_block *w_lat_down = nullptr, *w_lat_up = nullptr, *w_sh_up = nullptr, *w_sh_down = nullptr;
    q8_0_block *w_head = nullptr;
    mxfp4_block *w_dense_up = nullptr, *w_dense_down = nullptr;
    void *exp_up = nullptr, *exp_down = nullptr;
    float *router_w = nullptr, *router_bias = nullptr;

    float* peer_send = nullptr;
    unsigned* peer_flag = nullptr;
};

// the token's inputs: a pinned embedding row and position, so the captured H2D copies keep their addresses and read
// whatever the host wrote before the launch
float* h_emb = nullptr;
int* h_pos = nullptr;

size_t cache_elems() { return chonk_attn_cache_elems(MAXPOS); }  // one attention layer's f16 cache

// the model's 40 layers: 4 dense, 28 MoE (8 of them with attention), 8 mixer-only
uint8_t layer_kind(int l) {
    if (l % 5 == 3) return (uint8_t) (MOE | ATTN);  // 3,8,13,18,23,28,33,38
    if (l == 0 || l == 10 || l == 20 || l == 30) return (uint8_t) DENSE;
    if (l == 5 || l == 11 || l == 17 || l == 25 || l == 31 || l == 35 || l == 37 || l == 39) return 0;
    return (uint8_t) MOE;
}

int attn_slot(int l) {
    int s = 0;
    for (int i = 0; i < l; ++i) s += (layer_kind(i) & ATTN) != 0;
    return s;
}

void wire_ring(Ctx& a, Ctx& b) {
    a.peer_send = b.ring_send;
    a.peer_flag = b.ring_flag;
    b.peer_send = a.ring_send;
    b.peer_flag = a.ring_flag;
    a.ring = b.ring = true;
}

void alloc_ctx(Ctx& c, int card, int dev, const std::vector<float>& arena,
               const std::vector<float>& gates) {
    c.card = card;
    c.dev = dev;
    CK(cudaSetDevice(dev));
    CK(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
    auto f = [&](int64_t n) {
        void* p = nullptr;
        CK(cudaMalloc(&p, (size_t) n * sizeof(float)));
        CK(cudaMemset(p, 0, (size_t) n * sizeof(float)));
        return (float*) p;
    };
    c.x = f(3 * N_EMB);
    c.m = f(N_EMB);
    c.cur = f(N_EMB);
    c.sc = f(N_EMB);
    c.upd = f(N_EMB);
    c.sh = f(N_EMB);
    c.ln = f(LAT);
    c.latent = f(LAT);
    c.gu = f(6144);
    c.q = f(HEADS * HDIM);
    c.k = f(HDIM);
    c.v = f(HDIM);
    c.att = f(HEADS * HDIM);
    c.win = f((int64_t) NLAYER * 4 * LD);
    c.hist = f((int64_t) NLAYER * 3 * LD);
    c.state = f((int64_t) NLAYER * NG * GS);
    c.alph = f(NG);
    c.bet = f(3 * NG);
    c.zg = f(NG * kGdpV);
    c.gdp_y = f(NG * kGdpV);
    c.gdp_gates = f((int64_t) NLAYER * 2 * 24);
    c.head_read = f(3);
    c.out_norm = f(N_EMB);
    c.logits = f(NVOCAB);
    c.moe_gu = f((int64_t) TOPK * NFF);
    c.moe_y = f((int64_t) TOPK * LAT);
    c.ring_send = f(2 * (int64_t) N_EMB);
    c.small = f((int64_t) NLAYER * (3 * N_EMB + 3 * LAT + 3 * NG * kGdpV + 4 * LD + 9 * 4));
    CK(cudaMalloc((void**) &c.kc, N_ATTN * cache_elems() * sizeof(__half)));
    CK(cudaMalloc((void**) &c.vc, N_ATTN * cache_elems() * sizeof(__half)));
    CK(cudaMemset(c.kc, 0, N_ATTN * cache_elems() * sizeof(__half)));
    CK(cudaMemset(c.vc, 0, N_ATTN * cache_elems() * sizeof(__half)));
    CK(cudaMalloc((void**) &c.ids, TOPK * sizeof(int)));
    CK(cudaMalloc((void**) &c.wts, TOPK * sizeof(float)));
    CK(cudaMalloc((void**) &c.moe_tickets, fnx::moe_down_blocks(LAT) * sizeof(int)));
    CK(cudaMalloc((void**) &c.ring_flag, 2 * sizeof(unsigned)));
    CK(cudaMalloc((void**) &c.tag_ctr, sizeof(unsigned)));
    CK(cudaMalloc((void**) &c.ring_err, sizeof(unsigned)));
    CK(cudaMalloc((void**) &c.pos_dev, sizeof(int)));
    CK(cudaMalloc((void**) &c.xq, (N_EMB / Q8_0_QK) * sizeof(q8_1_block)));
    CK(cudaMemset(c.ring_flag, 0, 2 * sizeof(unsigned)));
    CK(cudaMemset(c.tag_ctr, 0, sizeof(unsigned)));
    CK(cudaMemset(c.ring_err, 0, sizeof(unsigned)));
    // the GDN step's 66 KB of dynamic shared memory needs the opt-in on every device (the batch header's one-shot
    // setup covers only the device current at its first call; the forward's ctor does this per device too)
    CK(cudaFuncSetAttribute(gdp_groups_step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) ((std::size_t) kGdpS * (kGdpS + 1) * sizeof(float))));

    // the per-layer small arena: three norms, the routed norm, the ssm norm, six 3-float hc vectors, two 9-float
    // mixes, the conv weights
    float* p = c.small;
    for (int l = 0; l < NLAYER; ++l) {
        LayerCtx& w = c.lc[l];
        w.attn_norm = p; p += N_EMB;
        w.ffn_norm = p; p += N_EMB;
        w.pre_exp_norm = p; p += N_EMB;
        w.routed_norm = p; p += LAT;
        w.ssm_norm = p; p += NG * kGdpV;
        w.hc_ar = p; p += 3;
        w.hc_aw = p; p += 3;
        w.hc_fr = p; p += 3;
        w.hc_fw = p; p += 3;
        w.hc_mr = p; p += 3;
        w.hc_am = p; p += 9;
        w.hc_fm = p; p += 9;
        w.conv_w = p; p += 4 * LD;
    }
    CK(cudaMemcpy(c.small, arena.data(), arena.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.gdp_gates, gates.data(), gates.size() * sizeof(float), cudaMemcpyHostToDevice));
    {
        const float hr[3] = {0.5f, 0.3f, 0.2f};
        CK(cudaMemcpy(c.head_read, hr, sizeof(hr), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(c.out_norm, arena.data(), (size_t) N_EMB * sizeof(float), cudaMemcpyHostToDevice));
    }

    auto rows_q8 = [&](int n_out, int n_in) {
        void* w = nullptr;
        const int64_t nb = (int64_t) n_out * (n_in / Q8_0_QK);
        CK(cudaMalloc(&w, (size_t) nb * sizeof(q8_0_block)));
        k_fill_q8<<<(unsigned) 4096, 256>>>((q8_0_block*) w, nb);
        return (q8_0_block*) w;
    };
    auto rows_mxfp4 = [&](int n_out, int n_in) {
        void* w = nullptr;
        const int64_t nb = (int64_t) n_out * (n_in / MXFP4_QK);
        CK(cudaMalloc(&w, (size_t) nb * sizeof(mxfp4_block)));
        k_fill_mxfp4<<<(unsigned) 4096, 256>>>((mxfp4_block*) w, nb);
        return (mxfp4_block*) w;
    };
    c.wq_a = rows_q8(NHEAD * HDIM, N_EMB);
    c.wk_a = rows_q8(HDIM, N_EMB);
    c.wv_a = rows_q8(HDIM, N_EMB);
    c.wo_a = rows_q8(N_EMB, NHEAD * HDIM);
    c.wq_g = rows_q8(NG * SG, N_EMB);
    c.wk_g = rows_q8(NG * SG, N_EMB);
    c.wv_g = rows_q8(NG * kGdpV, N_EMB);
    c.wg_g = rows_q8(NG * kGdpV, N_EMB);
    c.walpha = rows_q8(NG, N_EMB);
    c.wbeta = rows_q8(3 * NG, N_EMB);
    c.wo_g = rows_q8(N_EMB, NG * kGdpV);
    c.w_lat_down = rows_q8(LAT, N_EMB);
    c.w_lat_up = rows_q8(NG * SG, LAT);
    c.w_sh_up = rows_q8(N_EMB, N_EMB);
    c.w_sh_down = rows_q8(N_EMB, N_EMB);
    c.w_head = rows_q8(NVOCAB, N_EMB);
    c.w_dense_up = rows_mxfp4(6144, N_EMB);
    c.w_dense_down = rows_mxfp4(N_EMB, 6144);
    {
        void* eu = nullptr;
        void* ed = nullptr;
        CK(cudaMalloc(&eu, (size_t) NEXP * EXP_UP_STRIDE));
        CK(cudaMalloc(&ed, (size_t) NEXP * EXP_DOWN_STRIDE));
        k_fill_mxfp4<<<(unsigned) 8192, 256>>>((mxfp4_block*) eu, (int64_t) NEXP * EXP_UP_STRIDE / 17);
        k_fill_mxfp4<<<(unsigned) 8192, 256>>>((mxfp4_block*) ed, (int64_t) NEXP * EXP_DOWN_STRIDE / 17);
        c.exp_up = eu;
        c.exp_down = ed;
    }
    CK(cudaMalloc((void**) &c.router_w, (size_t) NEXP * N_EMB * sizeof(float)));
    CK(cudaMalloc((void**) &c.router_bias, (size_t) NEXP * sizeof(float)));
    k_fill_uniform<<<(unsigned) 4096, 256>>>(c.router_w, (int64_t) NEXP * N_EMB, 11u);
    k_fill_uniform<<<(unsigned) 64, 256>>>(c.router_bias, NEXP, 23u);
    CK(cudaStreamSynchronize(c.st));
}

// ---------------------------------------------------------------- the token, one card's part

void qmv(const q8_0_block* w, q8_1_block* xq, float* y, int n_out, int n_in, cudaStream_t st) {
    q8_0_matvec_dp4a(w, xq, y, n_out, n_in, st);
}

void ring_sum(Ctx& c, int n) {
    if (!c.ring) return;  // one card: sum_across has nothing to add
    k_ring_sum_dev<<<1, 1024, 0, c.st>>>(c.upd, c.ring_send, c.peer_send, c.ring_flag, c.peer_flag, c.tag_ctr, n,
                                         c.ring_err);
}

void st_embed(Ctx& c) {
    CK(cudaMemcpyAsync(c.pos_dev, h_pos, sizeof(int), cudaMemcpyHostToDevice, c.st));
    for (int s = 0; s < 3; ++s)
        CK(cudaMemcpyAsync(c.x + (int64_t) s * N_EMB, h_emb, N_EMB * sizeof(float), cudaMemcpyHostToDevice, c.st));
}

// the MoE shortcut's pre-attention read, then the mixer's input read/norm (Forward::token's two reads)
void st_mixer_input(Ctx& c, int l) {
    const LayerCtx& w = c.lc[l];
    if (layer_kind(l) & MOE) {
        elem_hc_read(c.x, w.hc_mr, c.m, N_EMB, c.st);
        elem_rms_norm(c.m, w.pre_exp_norm, c.sc, 1, N_EMB, EPS, c.st);
    }
    elem_hc_read(c.x, w.hc_ar, c.m, N_EMB, c.st);
    elem_rms_norm(c.m, w.attn_norm, c.cur, 1, N_EMB, EPS, c.st);
}

void st_mixer(Ctx& c, int l) {
    if (layer_kind(l) & ATTN) {
        // attention: the device-position step, then W_o over this card's head slice
        const int64_t hd = (int64_t) c.card * NHEAD * HDIM;
        const int slot = attn_slot(l);
        __half* kc = c.kc + (size_t) slot * cache_elems();
        __half* vc = c.vc + (size_t) slot * cache_elems();
        q8_1_quantize(c.cur, c.xq, N_EMB, c.st);
        qmv(c.wq_a, c.xq, c.q + hd, NHEAD * HDIM, N_EMB, c.st);
        qmv(c.wk_a, c.xq, c.k, HDIM, N_EMB, c.st);
        qmv(c.wv_a, c.xq, c.v, HDIM, N_EMB, c.st);
        chonk_attn_step_dev(c.q, c.k, c.v, kc, vc, c.pos_dev, MAXPOS, c.att, c.st);
        q8_1_quantize(c.att + hd, c.xq, NHEAD * HDIM, c.st);
        qmv(c.wo_a, c.xq, c.upd, N_EMB, NHEAD * HDIM, c.st);
        return;
    }
    // GDN mixer: the projections into the compact conv row, then one batch launch for the 12 groups
    const LayerCtx& w = c.lc[l];
    float* win = c.win + (int64_t) l * 4 * LD;
    float* hist = c.hist + (int64_t) l * 3 * LD;
    float* row = win + 3 * LD;
    q8_1_quantize(c.cur, c.xq, N_EMB, c.st);
    qmv(c.wq_g, c.xq, row, NG * SG, N_EMB, c.st);
    for (int r = 0; r < kGdpR; ++r) qmv(c.wk_g, c.xq, row + KBASE + (int64_t) r * NG * SG, NG * SG, N_EMB, c.st);
    for (int r = 0; r < kGdpR; ++r)
        qmv(c.wv_g, c.xq, row + VBASE + (int64_t) r * NG * kGdpV, NG * kGdpV, N_EMB, c.st);
    qmv(c.wg_g, c.xq, c.zg, NG * kGdpV, N_EMB, c.st);
    qmv(c.walpha, c.xq, c.alph, NG, N_EMB, c.st);
    qmv(c.wbeta, c.xq, c.bet, 3 * NG, N_EMB, c.st);
    GdpGroupsArgs a{};
    a.conv_win = win;
    a.conv_w = w.conv_w;
    a.ldw = a.ld = LD;
    a.q = 0;
    a.q_stride = SG;
    a.k = KBASE;
    a.k_stride = SG;
    a.k_step = NG * SG;
    a.v = VBASE;
    a.v_stride = kGdpV;
    a.v_step = NG * kGdpV;
    a.alpha = c.alph;
    a.alpha_stride = 1;
    a.dt = c.gdp_gates + (int64_t) l * 2 * 24 + c.card * NG;
    a.dt_stride = 1;
    a.a = a.dt + 24;
    a.a_stride = 1;
    a.beta = c.bet;
    a.beta_stride = 1;
    a.beta_step = NG;
    a.state = c.state + (int64_t) l * NG * GS;
    a.state_out = const_cast<float*>(a.state);
    a.z = c.zg;
    a.nw = w.ssm_norm;
    a.eps_norm = EPS;
    a.y = c.gdp_y;
    a.hist_out = hist;
    a.mixed = nullptr;
    CK(gdp_groups_step_batch(a, NG, c.st));
    CK(cudaMemcpyAsync(win, hist, (size_t) 3 * LD * sizeof(float), cudaMemcpyDeviceToDevice, c.st));
    q8_1_quantize(c.gdp_y, c.xq, NG * kGdpV, c.st);
    qmv(c.wo_g, c.xq, c.upd, N_EMB, NG * kGdpV, c.st);
}

void st_hc_attn_write(Ctx& c, int l) {
    const LayerCtx& w = c.lc[l];
    elem_hc_write(c.x, w.hc_am, w.hc_aw, c.upd, c.x, N_EMB, c.st);
}

void st_ffn_input(Ctx& c, int l) {
    const LayerCtx& w = c.lc[l];
    elem_hc_read(c.x, w.hc_fr, c.m, N_EMB, c.st);
    elem_rms_norm(c.m, w.ffn_norm, c.cur, 1, N_EMB, EPS, c.st);
}

void st_ffn_part1(Ctx& c, int l) {
    if (layer_kind(l) & DENSE) {
        mxfp4_matvec_half2(c.w_dense_up, c.cur, c.gu, 6144, N_EMB, c.st);
        elem_sqrelu_clamp(c.gu, c.gu, 6144, c.st);
        mxfp4_matvec_half2(c.w_dense_down, c.gu, c.upd, N_EMB, 6144, c.st);
        return;
    }
    // MoE: router and experts, both reading their ids/weights on the device
    chonk_router(c.router_w, c.sc, c.router_bias, 1, NEXP, N_EMB, TOPK, CHONK_ROUTER_SCALE, c.ids, c.wts, c.st);
    q8_1_quantize(c.sc, c.xq, N_EMB, c.st);
    qmv(c.w_lat_down, c.xq, c.latent, LAT, N_EMB, c.st);
    MoeFusedScratch ms;
    ms.gu = c.moe_gu;
    ms.y = c.moe_y;
    ms.tickets = c.moe_tickets;
    moe_fused(c.exp_up, EXP_UP_STRIDE, c.exp_down, EXP_DOWN_STRIDE, NFF, LAT, c.ids, c.wts, TOPK, c.latent, c.upd,
              ms, c.st);
}

void st_ffn_part2(Ctx& c, int l) {
    const LayerCtx& w = c.lc[l];
    elem_rms_norm(c.upd, w.routed_norm, c.ln, 1, LAT, EPS, c.st);
    CK(cudaMemsetAsync(c.upd, 0, (size_t) N_EMB * sizeof(float), c.st));
    q8_1_quantize(c.ln, c.xq, LAT, c.st);
    qmv(c.w_lat_up, c.xq, c.upd + (int64_t) c.card * (NG * SG), NG * SG, LAT, c.st);
    q8_1_quantize(c.cur, c.xq, N_EMB, c.st);
    qmv(c.w_sh_up, c.xq, c.gu, N_EMB, N_EMB, c.st);
    elem_sqrelu_clamp(c.gu, c.gu, N_EMB, c.st);
    q8_1_quantize(c.gu, c.xq, N_EMB, c.st);
    qmv(c.w_sh_down, c.xq, c.sh, N_EMB, N_EMB, c.st);
    k_add<<<(N_EMB + 255) / 256, 256, 0, c.st>>>(c.upd, c.sh, N_EMB);
}

void st_hc_ffn_write(Ctx& c, int l) {
    const LayerCtx& w = c.lc[l];
    elem_hc_write(c.x, w.hc_fm, w.hc_fw, c.upd, c.x, N_EMB, c.st);
}

void st_head(Ctx& c) {
    elem_hc_read(c.x, c.head_read, c.m, N_EMB, c.st);
    elem_rms_norm(c.m, c.out_norm, c.cur, 1, N_EMB, EPS, c.st);
    q8_1_quantize(c.cur, c.xq, N_EMB, c.st);
    qmv(c.w_head, c.xq, c.logits, NVOCAB, N_EMB, c.st);
}

// one card's whole token: what the capture body is
void issue_body(Ctx& c) {
    st_embed(c);
    for (int l = 0; l < NLAYER; ++l) {
        st_mixer_input(c, l);
        st_mixer(c, l);
        ring_sum(c, N_EMB);
        st_hc_attn_write(c, l);
        if ((layer_kind(l) & (DENSE | MOE)) == 0) continue;
        st_ffn_input(c, l);
        st_ffn_part1(c, l);
        if (layer_kind(l) & MOE) {
            ring_sum(c, LAT);
            st_ffn_part2(c, l);
        }
        ring_sum(c, N_EMB);
        st_hc_ffn_write(c, l);
    }
    st_head(c);
}

// both cards, stage by stage, as Forward::token issues them. The eager baseline is embed -> the token's mid-token
// sync -> stages; the capture body is the same minus the sync.
void st_embed_pair(Ctx& a, Ctx& b) {
    CK(cudaSetDevice(a.dev));
    st_embed(a);
    CK(cudaSetDevice(b.dev));
    st_embed(b);
}

void issue_pair_stages(Ctx& a, Ctx& b) {
    auto both = [&](const std::function<void(Ctx&)>& f) {
        CK(cudaSetDevice(a.dev));
        f(a);
        CK(cudaSetDevice(b.dev));
        f(b);
    };
    for (int l = 0; l < NLAYER; ++l) {
        both([&](Ctx& c) { st_mixer_input(c, l); });
        both([&](Ctx& c) { st_mixer(c, l); });
        both([&](Ctx& c) { ring_sum(c, N_EMB); });
        both([&](Ctx& c) { st_hc_attn_write(c, l); });
        if ((layer_kind(l) & (DENSE | MOE)) == 0) continue;
        both([&](Ctx& c) { st_ffn_input(c, l); });
        both([&](Ctx& c) { st_ffn_part1(c, l); });
        if (layer_kind(l) & MOE) {
            both([&](Ctx& c) { ring_sum(c, LAT); });
            both([&](Ctx& c) { st_ffn_part2(c, l); });
        }
        both([&](Ctx& c) { ring_sum(c, N_EMB); });
        both([&](Ctx& c) { st_hc_ffn_write(c, l); });
    }
    both([](Ctx& c) { st_head(c); });
}

void issue_pair(Ctx& a, Ctx& b) {
    st_embed_pair(a, b);
    CK(cudaStreamSynchronize(a.st));  // Forward::token's sync() after the embedding copies
    CK(cudaStreamSynchronize(b.st));
    issue_pair_stages(a, b);
}

// ---------------------------------------------------------------- state, readback, timing

void reset(Ctx& c) {
    CK(cudaSetDevice(c.dev));
    CK(cudaMemsetAsync(c.kc, 0, N_ATTN * cache_elems() * sizeof(__half), c.st));
    CK(cudaMemsetAsync(c.vc, 0, N_ATTN * cache_elems() * sizeof(__half), c.st));
    CK(cudaMemsetAsync(c.state, 0, (size_t) NLAYER * NG * GS * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.win, 0, (size_t) NLAYER * 4 * LD * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.hist, 0, (size_t) NLAYER * 3 * LD * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.upd, 0, (size_t) N_EMB * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.gu, 0, (size_t) 6144 * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.q, 0, (size_t) HEADS * HDIM * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.att, 0, (size_t) HEADS * HDIM * sizeof(float), c.st));
    CK(cudaMemsetAsync(c.ring_flag, 0, 2 * sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.tag_ctr, 0, sizeof(unsigned), c.st));
    CK(cudaMemsetAsync(c.ring_err, 0, sizeof(unsigned), c.st));
    CK(cudaStreamSynchronize(c.st));
}

std::vector<float> readback(const Ctx& c, const float* p, int64_t n) {
    std::vector<float> h((size_t) n, 0.f);
    CK(cudaSetDevice(c.dev));
    CK(cudaMemcpy(h.data(), p, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

struct Diff {
    double maxabs = 0;
    int64_t n_diff = 0;
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++d.n_diff;
            const double e = std::fabs((double) a[i] - (double) b[i]);
            if (!(e <= d.maxabs)) d.maxabs = e;  // NaN-safe: a NaN is reported as the max
        }
    }
    return d;
}

std::array<double, 3> stat(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    return {v.front(), v[v.size() / 2], sum / (double) v.size()};
}

int ring_calls_per_token() {
    int n = 0;
    for (int l = 0; l < NLAYER; ++l) {
        n += 1;                                            // the mixer's cross-card sum
        if ((layer_kind(l) & (DENSE | MOE)) == 0) continue;
        if (layer_kind(l) & MOE) n += 1;                    // the MoE latent's 768-wide sum
        n += 1;                                             // the FFN's sum
    }
    return n;
}

// One capture per card, both streams capturing at the same time from this thread, the interleaved loop unchanged --
// what the real forward would do. Two graphs, because a graph belongs to one device; the ring is the only edge
// between them, and it is device-side.
bool capture_pair(Ctx& a, Ctx& b, fnx::chonk::TokenGraph out[2], std::string& how) {
    cudaGraph_t g[2] = {nullptr, nullptr};
    cudaGraphExec_t e[2] = {nullptr, nullptr};
    CK(cudaSetDevice(a.dev));
    const cudaError_t b0 = cudaStreamBeginCapture(a.st, cudaStreamCaptureModeThreadLocal);
    cudaError_t b1 = b0;
    if (b0 == cudaSuccess) {
        CK(cudaSetDevice(b.dev));
        b1 = cudaStreamBeginCapture(b.st, cudaStreamCaptureModeThreadLocal);
        (void) cudaGetLastError();
    }
    cudaError_t body = b1;
    if (b0 == cudaSuccess && b1 == cudaSuccess) {
        st_embed_pair(a, b);
        issue_pair_stages(a, b);
        body = cudaGetLastError();
    }
    cudaError_t end0 = b0;
    cudaError_t end1 = b1;
    if (b0 == cudaSuccess) {
        CK(cudaSetDevice(a.dev));
        end0 = cudaStreamEndCapture(a.st, &g[0]);
    }
    if (b1 == cudaSuccess) {
        CK(cudaSetDevice(b.dev));
        end1 = cudaStreamEndCapture(b.st, &g[1]);
    }
    (void) cudaGetLastError();
    if (b0 != cudaSuccess || b1 != cudaSuccess || body != cudaSuccess || end0 != cudaSuccess ||
        end1 != cudaSuccess) {
        std::printf("  both streams capturing at once: begin %s / %s, body %s, end %s / %s\n",
                    cudaGetErrorString(b0), cudaGetErrorString(b1), cudaGetErrorString(body),
                    cudaGetErrorString(end0), cudaGetErrorString(end1));
        if (g[0]) CK(cudaGraphDestroy(g[0]));
        if (g[1]) CK(cudaGraphDestroy(g[1]));
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        CK(cudaSetDevice(i == 0 ? a.dev : b.dev));
        const auto i0 = std::chrono::steady_clock::now();
        const cudaError_t ie = cudaGraphInstantiate(&e[i], g[i], 0ull);
        out[i].instantiate_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - i0).count();
        if (ie != cudaSuccess) {
            std::printf("  instantiate card %d: %s\n", i, cudaGetErrorString(ie));
            CK(cudaGraphDestroy(g[0]));
            CK(cudaGraphDestroy(g[1]));
            if (e[0]) CK(cudaGraphExecDestroy(e[0]));
            return false;
        }
        out[i].graph = g[i];
        out[i].exec = e[i];
        out[i].nodes = out[i].edges = 0;
        CK(cudaGraphGetNodes(g[i], nullptr, &out[i].nodes));
        CK(cudaGraphGetEdges(g[i], nullptr, nullptr, &out[i].edges));
    }
    how = "one capture per card, both streams capturing at once (the forward's interleaved loop unchanged)";
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::fprintf(stderr, "needs two cards (the ring and the 2-card split); %d visible\n", ndev);
        return 2;
    }
    std::printf("chonk whole-token CUDA graph test\n");
    {
        cudaDeviceProp p0{};
        cudaDeviceProp p1{};
        CK(cudaGetDeviceProperties(&p0, 0));
        CK(cudaGetDeviceProperties(&p1, 1));
        int rt = 0, drv = 0;
        CK(cudaRuntimeGetVersion(&rt));
        CK(cudaDriverGetVersion(&drv));
        std::printf("devices: %s (SMs %d, L2 %d KiB), %s (SMs %d, L2 %d KiB); runtime %d.%d, driver %d.%d\n", p0.name,
                    p0.multiProcessorCount, (int) (p0.l2CacheSize >> 10), p1.name, p1.multiProcessorCount,
                    (int) (p1.l2CacheSize >> 10), rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
    }

    int can01 = 0, can10 = 0;
    CK(cudaSetDevice(0));
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaSetDevice(1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    bool peer = false;
    if (can01 && can10) {
        CK(cudaSetDevice(0));
        const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
        CK(cudaGetLastError());
        CK(cudaSetDevice(1));
        const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
        CK(cudaGetLastError());
        peer = (e0 == cudaSuccess) && (e1 == cudaSuccess);
    }
    std::printf("peer access: canAccess %d/%d, enabled %s\n", can01, can10, peer ? "yes" : "no");
    if (!peer) std::printf("  (the ring is skipped: its capture behaviour is not exercised)\n");

    // the per-layer arena: norms near one, hc mixes at 1/3, conv weights small
    std::vector<float> arena((size_t) NLAYER * (3 * N_EMB + 3 * LAT + 3 * NG * kGdpV + 4 * LD + 9 * 4), 0.f);
    {
        float* hp = arena.data();
        for (int l = 0; l < NLAYER; ++l) {
            for (int i = 0; i < N_EMB; ++i, ++hp) *hp = 0.9f + 0.2f * (float) ((i * 7 + l) % 13) / 13.0f;
            for (int i = 0; i < N_EMB; ++i, ++hp) *hp = 0.9f + 0.2f * (float) ((i * 11 + l) % 17) / 17.0f;
            for (int i = 0; i < N_EMB; ++i, ++hp) *hp = 0.9f + 0.2f * (float) ((i * 13 + l) % 19) / 19.0f;
            for (int i = 0; i < LAT; ++i, ++hp) *hp = 0.9f + 0.2f * (float) ((i * 3 + l) % 7) / 7.0f;
            for (int i = 0; i < NG * kGdpV; ++i, ++hp) *hp = 0.8f + 0.4f * (float) ((i * 5 + l) % 11) / 11.0f;
            *hp++ = 0.5f; *hp++ = 0.3f; *hp++ = 0.2f;    // hc attention read
            *hp++ = 0.6f; *hp++ = 0.4f; *hp++ = -0.2f;   // hc attention write
            *hp++ = 0.5f; *hp++ = 0.3f; *hp++ = 0.2f;    // hc ffn read
            *hp++ = 0.5f; *hp++ = -0.3f; *hp++ = 0.7f;   // hc ffn write
            *hp++ = 0.5f; *hp++ = 0.3f; *hp++ = 0.2f;    // hc moe read
            for (int i = 0; i < 9; ++i) *hp++ = (i % 4 == 0) ? 1.0f : 0.05f * (float) i;  // attn mix
            for (int i = 0; i < 9; ++i) *hp++ = (i % 4 == 0) ? 1.0f : 0.05f * (float) i;  // ffn mix
            for (int i = 0; i < 4 * LD; ++i, ++hp) *hp = 0.1f * (float) ((i * 7 + l) % 9) / 9.0f;
        }
    }
    // the per-layer dt/a rows gdp_mix hands the kernel: [layer][2][24]
    std::vector<float> gates((size_t) NLAYER * 2 * 24);
    for (int l = 0; l < NLAYER; ++l)
        for (int g = 0; g < 24; ++g) {
            gates[(size_t) (l * 2 + 0) * 24 + g] = 0.3f * (float) ((g + l) % 5) / 5.0f;
            gates[(size_t) (l * 2 + 1) * 24 + g] = -0.2f - 0.1f * (float) ((g * 3 + l) % 4);
        }

    Ctx cs[2];
    alloc_ctx(cs[0], 0, 0, arena, gates);
    alloc_ctx(cs[1], 1, 1, arena, gates);
    if (peer) wire_ring(cs[0], cs[1]);

    CK(cudaHostAlloc((void**) &h_emb, N_EMB * sizeof(float), cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &h_pos, sizeof(int), cudaHostAllocDefault));
    auto set_emb = [&](int variant) {
        for (int i = 0; i < N_EMB; ++i)
            h_emb[i] = variant == 0 ? 0.15f * std::sin(0.01f * (float) i) + 0.05f * std::cos(0.003f * i)
                                    : 0.2f * std::cos(0.007f * (float) i) - 0.1f * std::sin(0.02f * (float) i);
    };
    set_emb(0);
    *h_pos = 0;

    std::printf("layers: 4 dense, 28 MoE (8 with attention), 8 mixer-only; ring calls per token: %d\n",
                ring_calls_per_token());

    auto sync_both = [&] {
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaStreamSynchronize(cs[0].st));
        CK(cudaSetDevice(cs[1].dev));
        CK(cudaStreamSynchronize(cs[1].st));
    };
    auto tag_of = [&](int i) {
        const std::vector<float> t = readback(cs[i], (const float*) cs[i].tag_ctr, 1);
        return *(const unsigned*) &t[0];
    };

    // ---------------------------------------------------------------- warm up the lazy allocations
    // quant_act's static q8_1 buffer and chonk_router's static scratch allocate on first use, which is illegal inside
    // a capture; one eager token before the capture is the fix the real forward needs too
    reset(cs[0]);
    reset(cs[1]);
    issue_pair(cs[0], cs[1]);
    sync_both();
    reset(cs[0]);
    reset(cs[1]);

    // ---------------------------------------------------------------- (a) capture
    fnx::chonk::TokenGraph g[2];
    std::string how;
    const auto cap_t0 = std::chrono::steady_clock::now();
    bool captured = capture_pair(cs[0], cs[1], g, how);
    const double cap_pair_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
    if (!captured) {
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaStreamSynchronize(cs[0].st));
        CK(cudaSetDevice(cs[1].dev));
        CK(cudaStreamSynchronize(cs[1].st));
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(cs[i].dev));
            const cudaError_t e = g[i].capture(cs[i].st, [&] { issue_body(cs[i]); });
            if (e != cudaSuccess) {
                std::printf("  per-card capture, card %d: %s\n", i, cudaGetErrorString(e));
                ok = false;
            }
            (void) cudaGetLastError();
        }
        captured = ok;
        how = "one capture per card, sequentially (the per-card body)";
    }
    std::printf("\n(a) capture legality\n");
    if (!captured) {
        std::printf("  capture FAILED on this build/driver; nothing to replay\n");
        return 1;
    }
    std::printf("  %s\n", how.c_str());
    for (int i = 0; i < 2; ++i)
        std::printf("  card %d: %zu nodes / %zu edges\n", i, g[i].nodes, g[i].edges);
    std::printf("  capture host time %.2f ms (both cards), instantiate %.2f + %.2f ms\n", cap_pair_ms,
                g[0].instantiate_ms, g[1].instantiate_ms);
    std::printf("  ring tag after capture (a captured kernel must not run): %u\n", tag_of(0));

    for (int i = 0; i < 2; ++i) {
        CK(cudaSetDevice(cs[i].dev));
        CK(g[i].upload(cs[i].st));
    }
    // cold: the first replay pays the upload and the deferred module loads
    {
        cudaEvent_t e0, e1;
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, cs[0].st));
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(cs[i].dev));
            CK(g[i].launch(cs[i].st));
        }
        sync_both();
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventRecord(e1, cs[0].st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  first replay (upload + module loads included): %.3f ms\n", ms);
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    // the ring's tag must advance per replay, or the peer's flag check would pass on stale slots
    {
        const unsigned t1 = tag_of(0);
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(cs[i].dev));
            CK(g[i].launch(cs[i].st));
        }
        sync_both();
        const unsigned t2 = tag_of(0);
        std::printf("  ring tag across two replays with no reset: %u -> %u (device counter, one bump per ring call)\n",
                    t1, t2);
    }

    // ---------------------------------------------------------------- (b) replay vs eager
    auto run_eager = [&](int pos) {
        *h_pos = pos;
        reset(cs[0]);
        reset(cs[1]);
        issue_pair(cs[0], cs[1]);
        sync_both();
    };
    auto run_graph = [&](int pos) {
        *h_pos = pos;
        reset(cs[0]);
        reset(cs[1]);
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(cs[i].dev));
            CK(g[i].launch(cs[i].st));
        }
        sync_both();
    };
    auto check = [&](int pos, int variant) {
        set_emb(variant);
        const int64_t n_x = 3 * N_EMB;
        std::vector<std::vector<float>> e, r;
        run_eager(pos);
        for (int i = 0; i < 2; ++i) {
            e.push_back(readback(cs[i], cs[i].x, n_x));
            e.push_back(readback(cs[i], cs[i].upd, N_EMB));
            e.push_back(readback(cs[i], cs[i].att, HEADS * HDIM));
            e.push_back(readback(cs[i], cs[i].logits, NVOCAB));
        }
        run_graph(pos);
        for (int i = 0; i < 2; ++i) {
            r.push_back(readback(cs[i], cs[i].x, n_x));
            r.push_back(readback(cs[i], cs[i].upd, N_EMB));
            r.push_back(readback(cs[i], cs[i].att, HEADS * HDIM));
            r.push_back(readback(cs[i], cs[i].logits, NVOCAB));
        }
        const char* names[4] = {"x[3N]", "upd[N]", "att", "logits"};
        std::printf("  pos %d, token row %d:", pos, variant);
        for (int i = 0; i < 2; ++i)
            for (int k = 0; k < 4; ++k) {
                const Diff d = compare(e[(size_t) (i * 4 + k)], r[(size_t) (i * 4 + k)]);
                std::printf(" c%d.%s %s(%.3g|%lld)", i, names[k], d.n_diff == 0 ? "exact" : "DIFF", d.maxabs,
                            (long long) d.n_diff);
            }
        {
            unsigned err0 = 0, err1 = 0;
            CK(cudaSetDevice(cs[0].dev));
            CK(cudaMemcpy(&err0, cs[0].ring_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(cs[1].dev));
            CK(cudaMemcpy(&err1, cs[1].ring_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
            std::printf("  ring spin timeouts c0/c1: %u/%u\n", err0, err1);
        }
    };

    std::printf("\n(b) replay vs eager (same kernels, same state reset before each run)\n");
    check(0, 0);
    check(1, 0);
    check(2, 1);  // a different token row and position: neither is baked into the graph

    // ---------------------------------------------------------------- (c) cost
    std::printf("\n(c) cost per token, %d interleaved shots, both cards\n", REPS);
    std::vector<double> e_ms, gs_ms, gt_ms, e_host, gs_host, gt_host;
    auto launch_seq = [&] {
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(cs[i].dev));
            CK(g[i].launch(cs[i].st));
        }
    };
    auto launch_threaded = [&] {
        std::thread t([&] {
            CK(cudaSetDevice(cs[1].dev));
            CK(g[1].launch(cs[1].st));
        });
        CK(cudaSetDevice(cs[0].dev));
        CK(g[0].launch(cs[0].st));
        t.join();
    };
    for (int r = 0; r < REPS; ++r) {
        cudaEvent_t e0, e1;
        float ms = 0;
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));

        // eager: the forward's own issue order, then wait
        CK(cudaEventRecord(e0, cs[0].st));
        auto t0 = std::chrono::steady_clock::now();
        issue_pair(cs[0], cs[1]);
        auto t1 = std::chrono::steady_clock::now();
        sync_both();
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventRecord(e1, cs[0].st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        e_ms.push_back(ms);
        e_host.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        // graph: two launches from this thread, then wait
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventRecord(e0, cs[0].st));
        t0 = std::chrono::steady_clock::now();
        launch_seq();
        t1 = std::chrono::steady_clock::now();
        sync_both();
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventRecord(e1, cs[0].st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        gs_ms.push_back(ms);
        gs_host.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        // graph: one launch per host thread, so the second card's submit does not delay the first
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventRecord(e0, cs[0].st));
        t0 = std::chrono::steady_clock::now();
        launch_threaded();
        t1 = std::chrono::steady_clock::now();
        sync_both();
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventRecord(e1, cs[0].st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
        gt_ms.push_back(ms);
        gt_host.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    const auto se = stat(e_ms), sgs = stat(gs_ms), sgt = stat(gt_ms);
    const auto seh = stat(e_host), sgsh = stat(gs_host), sgth = stat(gt_host);
    std::printf("  eager (%zu launches/card): min %8.3f  median %8.3f  mean %8.3f ms   host enqueue %7.1f us\n",
                g[0].nodes, se[0], se[1], se[2], seh[1]);
    std::printf("  graph, 2 launches/thread : min %8.3f  median %8.3f  mean %8.3f ms   host submit  %7.1f us\n",
                sgs[0], sgs[1], sgs[2], sgsh[1]);
    std::printf("  graph, 1 launch/thread   : min %8.3f  median %8.3f  mean %8.3f ms   host submit  %7.1f us\n",
                sgt[0], sgt[1], sgt[2], sgth[1]);
    std::printf("  median saving vs eager: per-thread launches %+.3f ms (%.1f%%), one thread %+.3f ms (%.1f%%)\n",
                sgs[1] - se[1], 100.0 * (sgs[1] - se[1]) / (se[1] > 0 ? se[1] : 1), sgt[1] - se[1],
                100.0 * (sgt[1] - se[1]) / (se[1] > 0 ? se[1] : 1));
    std::printf("  host time saved: %.1f us/token (enqueue) -> %.1f us/token (graph submit)\n", seh[1], sgsh[1]);
    std::printf("  %zu nodes/card = %.1f us of launch-covered work per node at the median\n", g[0].nodes,
                (sgs[1] * 1000.0) / (double) g[0].nodes);

    // ---------------------------------------------------------------- (a) what a capture accepts
    std::printf("\n(a) the host calls in Forward::token, inside a capture on card 0's stream:\n");
    cudaStream_t s = cs[0].st;
    cudaGraph_t g_trivial = nullptr;
    cudaGraphExec_t ge_trivial = nullptr;
    {
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        k_fill_uniform<<<1, 32, 0, s>>>(cs[0].m, 1, 0u);
        CK(cudaStreamEndCapture(s, &g_trivial));
        CK(cudaGraphInstantiate(&ge_trivial, g_trivial, 0ull));
    }
    auto recovery = [&] {
        (void) cudaSetDevice(cs[0].dev);
        cudaGraph_t gt = nullptr;
        cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        k_fill_uniform<<<1, 32, 0, s>>>(cs[0].m, 1, 1u);
        e = cudaStreamEndCapture(s, &gt);
        if (e == cudaSuccess) {
            cudaGraphExec_t ne = nullptr;
            e = cudaGraphInstantiate(&ne, gt, 0ull);
            if (e == cudaSuccess) {
                if (ge_trivial) CK(cudaGraphExecDestroy(ge_trivial));
                ge_trivial = ne;
            }
            CK(cudaGraphDestroy(gt));
        }
        return e;
    };
    auto inside = [&](const char* label, const std::function<cudaError_t()>& body, const char* note) {
        (void) cudaGetLastError();
        const cudaError_t be = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (be != cudaSuccess) {
            std::printf("  %-38s begin=%s\n", label, cudaGetErrorString(be));
            return;
        }
        const cudaError_t in = body();
        (void) cudaGetLastError();
        cudaGraph_t gg = nullptr;
        const cudaError_t en = cudaStreamEndCapture(s, &gg);
        size_t nodes = 0;
        if (gg) {
            CK(cudaGraphGetNodes(gg, nullptr, &nodes));
            CK(cudaGraphDestroy(gg));
        }
        const cudaError_t rec = recovery();
        const bool refused = (in != cudaSuccess) || (en != cudaSuccess);
        std::printf("  %-38s inside=%-26s end=%-26s nodes=%zu rec=%s  %s\n", label, cudaGetErrorString(in),
                    cudaGetErrorString(en), nodes, cudaGetErrorString(rec),
                    refused ? "REFUSED: remove it" : note);
    };
    {
        cudaEvent_t outer = nullptr;
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaEventCreateWithFlags(&outer, cudaEventDisableTiming));
        CK(cudaEventRecord(outer, s));
        CK(cudaStreamSynchronize(s));
        inside("sync(): cudaStreamSynchronize", [&] { return cudaStreamSynchronize(s); }, "");
        inside("sum_across: cudaEventSynchronize",
               [&] {
                   CK(cudaEventRecord(outer, s));
                   return cudaEventSynchronize(outer);
               },
               "");
        inside("DSA: cudaMemcpyAsync D2H + stream sync",
               [&] {
                   const cudaError_t e = cudaMemcpyAsync(&cs[0].ids[0], cs[0].pos_dev, sizeof(int),
                                                         cudaMemcpyDeviceToHost, s);
                   return e != cudaSuccess ? e : cudaStreamSynchronize(s);
               },
               "");
        inside("quant_act/router: cudaMalloc", [&] {
            void* p = nullptr;
            return cudaMalloc(&p, 64);
        }, "");
        inside("reset: cudaMemset (sync)", [&] { return cudaMemset(cs[0].m, 0, 64); },
               "accepted: runs once at capture time, no node, never replayed");
        inside("logits/put: cudaMemcpy (sync D2H)", [&] {
            float h = 0;
            return cudaMemcpy(&h, cs[0].m, sizeof(float), cudaMemcpyDeviceToHost);
        }, "accepted: runs at capture time, no node; a dump would be stale");
        inside("embedding from pageable host memory", [&] {
            static float h = 1.0f;
            return cudaMemcpyAsync(cs[0].m, &h, sizeof(float), cudaMemcpyHostToDevice, s);
        }, "one node; the replay value is checked below");
        inside("embedding from pinned memory (ours)", [&] {
            return cudaMemcpyAsync(cs[0].m, h_emb, sizeof(float), cudaMemcpyHostToDevice, s);
        }, "one node; the per-token input path");
        CK(cudaEventDestroy(outer));
    }
    CK(cudaGetLastError());
    {
        const cudaError_t be = cudaStreamBeginCapture(0, cudaStreamCaptureModeThreadLocal);
        std::printf("  %-38s begin=%s\n", "legacy default stream", cudaGetErrorString(be));
        (void) cudaGetLastError();
    }
    {
        // a kernel on card 1's stream while only card 0's stream is capturing
        CK(cudaSetDevice(cs[0].dev));
        (void) cudaGetLastError();
        const cudaError_t be = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        cudaError_t in = be;
        if (be == cudaSuccess) {
            const cudaError_t sd = cudaSetDevice(cs[1].dev);
            if (sd == cudaSuccess) {
                k_fill_uniform<<<1, 32, 0, cs[1].st>>>(cs[1].m, 1, 2u);
                in = cudaGetLastError();
            } else {
                in = sd;
            }
            (void) cudaSetDevice(cs[0].dev);
        }
        cudaGraph_t gg = nullptr;
        const cudaError_t en = cudaStreamEndCapture(s, &gg);
        size_t nodes = 0;
        if (gg) {
            CK(cudaGraphGetNodes(gg, nullptr, &nodes));
            CK(cudaGraphDestroy(gg));
        }
        const cudaError_t rec = recovery();
        std::printf("  %-38s inside=%-26s end=%-26s nodes=%zu rec=%s  %s\n", "kernel on the other card", 
                    cudaGetErrorString(in), cudaGetErrorString(en), nodes, cudaGetErrorString(rec),
                    "NOT refused: it runs eagerly, outside the graph (both streams must capture)");
    }
    {
        // a second BeginCapture on the same stream while it is capturing
        CK(cudaSetDevice(cs[0].dev));
        (void) cudaGetLastError();
        const cudaError_t b0 = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        const cudaError_t b1 = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        (void) cudaGetLastError();
        cudaGraph_t gg = nullptr;
        const cudaError_t en = cudaStreamEndCapture(s, &gg);
        if (gg) CK(cudaGraphDestroy(gg));
        const cudaError_t rec = recovery();
        std::printf("  %-38s begin2=%-26s end=%-26s nodes=0 rec=%s  %s\n", "begin again on the same stream",
                    cudaGetErrorString(b1), cudaGetErrorString(en), cudaGetErrorString(rec),
                    b1 == cudaSuccess ? "" : "REFUSED: one capture per stream");
        (void) b0;
    }

    // what the two silently-captured copies do on a replay
    {
        std::printf("\n  replay values of the copies that a capture accepts:\n");
        float* pageable = (float*) std::malloc(sizeof(float));
        int* dev_i = cs[0].pos_dev;
        // pageable H2D
        *pageable = 1.0f;
        cudaGraph_t gg = nullptr;
        cudaGraphExec_t ge = nullptr;
        CK(cudaSetDevice(cs[0].dev));
        CK(cudaMemsetAsync(dev_i, 0, sizeof(int), s));
        CK(cudaStreamSynchronize(s));
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(dev_i, pageable, sizeof(float), cudaMemcpyHostToDevice, s));
        CK(cudaStreamEndCapture(s, &gg));
        CK(cudaGraphInstantiate(&ge, gg, 0ull));
        *pageable = 2.0f;
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        int got = 0;
        CK(cudaMemcpy(&got, dev_i, sizeof(int), cudaMemcpyDeviceToHost));
        std::printf("    pageable H2D: captured with host 1.0, host then set 2.0, replay -> 0x%08x (%g)\n",
                    (unsigned) got, *(const float*) &got);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gg));
        // pinned H2D
        float* pin = nullptr;
        CK(cudaHostAlloc((void**) &pin, sizeof(float), cudaHostAllocDefault));
        *pin = 1.0f;
        CK(cudaMemsetAsync(dev_i, 0, sizeof(int), s));
        CK(cudaStreamSynchronize(s));
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(dev_i, pin, sizeof(float), cudaMemcpyHostToDevice, s));
        CK(cudaStreamEndCapture(s, &gg));
        CK(cudaGraphInstantiate(&ge, gg, 0ull));
        *pin = 2.0f;
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(&got, dev_i, sizeof(int), cudaMemcpyDeviceToHost));
        std::printf("    pinned H2D  : captured with host 1.0, host then set 2.0, replay -> 0x%08x (%g)\n",
                    (unsigned) got, *(const float*) &got);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gg));
        CK(cudaFreeHost(pin));
        // sync D2H inside a capture: refused, or captured as a node the host does not see until a replay?
        CK(cudaMemsetAsync(dev_i, 7, sizeof(int), s));
        CK(cudaStreamSynchronize(s));
        int hv = -1;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        const cudaError_t d2h = cudaMemcpy(&hv, dev_i, sizeof(int), cudaMemcpyDeviceToHost);
        (void) cudaGetLastError();
        size_t dnodes = 0;
        const cudaError_t d2h_end = cudaStreamEndCapture(s, &gg);
        if (gg) {
            CK(cudaGraphGetNodes(gg, nullptr, &dnodes));
            CK(cudaGraphDestroy(gg));
        }
        (void) recovery();
        std::printf("    sync D2H: inside=%s end=%s nodes=%zu host value 0x%08x (the device held 0x07070707)\n",
                    cudaGetErrorString(d2h), cudaGetErrorString(d2h_end), dnodes, (unsigned) hv);
        std::free(pageable);
    }

    // ---------------------------------------------------------------- teardown
    for (int i = 0; i < 2; ++i) g[i].destroy();
    if (ge_trivial) CK(cudaGraphExecDestroy(ge_trivial));
    if (g_trivial) CK(cudaGraphDestroy(g_trivial));
    std::printf("\ndone\n");
    return 0;
}
