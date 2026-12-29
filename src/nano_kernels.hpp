// Mistral 5 Nano's own kernels (nano_kernels.cu): the three-stream residual, the GDP core, the MQA's K/V and attention,
// the router, the MXFP4 experts, the clamped squared ReLU. The rest (Q8_0 matrices, q8_1 rows, the head's argmax) are
// kernels.cu's. The math they follow is llama.cpp's (src/models/nemochonk.cpp at 3ea58b12).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

#include "env.hpp"
#include "kernels.hpp"
#include "model.hpp"

namespace fnx {

constexpr int NANO_NS = nano::NSTREAM;   // residual streams
constexpr int NANO_ROW = NANO_NS * N;     // a window row: the streams side by side
constexpr int NANO_BO = N + LAT;          // the mixer's sum row: its partial, then the routed latent's
// rows of a prompt chunk: the layers' row buffers hold this many (windows: MAXT). Two cards keep two
// full chunks a pass (their twin buffers): 2,560 rows a chunk makes a pass 5,120 rows, so a 13.4k
// prompt reads in three passes instead of four and the experts' 64-row jobs are fuller; three cards
// keep 2,048 (their compiled experts and shared-row kernels are laid out for it).
constexpr int NANO_PFR = NCARD == 2 ? 2560 : 2048;
static_assert(NANO_PFR % 128 == 0 && 128 % MAXT == 0, "a prompt chunk is whole 128-row runs, each whole windows' rows");

// the GDP input projection of a card's g heads: q [g][128] | k [3][g][128] | v [3][g][64] | gate [g][64] | alpha [g] | beta [3][g]
constexpr int gdp_k_off(int g) { return g * GK_; }
constexpr int gdp_v_off(int g) { return g * GK_ * (1 + GR); }
constexpr int gdp_gate_off(int g) { return gdp_v_off(g) + g * GR * GV; }
constexpr int gdp_alpha_off(int g) { return gdp_gate_off(g) + g * GV; }
constexpr int gdp_beta_off(int g) { return gdp_alpha_off(g) + g; }
constexpr int gdp_gin(int g) { return gdp_beta_off(g) + g * GR; }
constexpr int gdp_ch(int g) { return gdp_gate_off(g); }   // the conv's channels: q | k | v

// MQA's K/V: a page holds NANO_PP positions of every MQA block and the draft block (a slot each), a slot's K | V (1 KiB
// a position) and then the same positions' indexer keys (128 halves each) contiguously: the indexer's scan reads them
// as one stream
constexpr int NANO_PP = 256;
static_assert(NANO_PP == KVP_POS, "the shared page arithmetic (batch.cpp, sfnx, engine_common) counts KVP_POS positions a page");
constexpr int NANO_MQA = 8;
constexpr int NANO_SLOTS = NANO_MQA + 1;
constexpr int NANO_KVW = 2 * HD + nano::IDX_D;
constexpr size_t NANO_KEYS = (size_t) NANO_PP * (2 * HD);   // where a slot's indexer keys start, in halves
constexpr size_t NANO_SLOT = (size_t) NANO_PP * NANO_KVW;   // halves
// Split pages keep whole attention blocks local. A slot past the replicated range
// tells the device both its offset and the page stride, including in captured graphs.
// Two cards give one owner five blocks (four MQA and the draft), the other four.
constexpr int NANO_LOCAL = (NANO_SLOTS + NCARD - 1) / NCARD;
static_assert(NANO_LOCAL >= 1 && NANO_LOCAL * NCARD >= NANO_SLOTS);
inline bool nano_split() {
    static const bool split = [] {
        const auto v = env_int("FNX_NANO_KV_SPLIT", 0);
        if (v && (v != 1 || (NCARD != 2 && NCARD != 3)))
            throw std::runtime_error("FNX_NANO_KV_SPLIT: 0 or 1 (1 requires two or three cards)");
        return v == 1;
    }();
    return split;
}
bool nano_hybrid();  // loader and engine share the same decision
inline bool nano_owns(int slot, int card) { return !nano_split() || slot % NCARD == card; }
inline int nano_storage_slot(int slot) { return nano_split() ? NANO_SLOTS + slot / NCARD : slot; }
inline bool nano_valid_slot(int slot) {
    return nano_split() ? slot >= NANO_SLOTS && slot < NANO_SLOTS + NANO_LOCAL : slot >= 0 && slot < NANO_SLOTS;
}
inline size_t nano_page() { return (nano_split() ? NANO_LOCAL : NANO_SLOTS) * NANO_SLOT; }
constexpr int NANO_ASPLIT = 32;    // position splits of a row's attention
constexpr int NANO_NQ_MAX = 8;     // query heads a card at most (two cards)
inline int nano_slot(int l) {
    int s = 0;
    for (int k = 0; k < l; ++k) s += nano_mqa(k);
    return s;
}

// a read of the streams: y = rms(Σ_s w[s] stream_s) * norm, as f32 rows (y, may be null) and q8_1 rows (q) with the
// split twin (tq, td; null when q has none)
struct NanoRead {
    const float* w = nullptr;
    const float* norm = nullptr;
    float* y = nullptr;
    void* q = nullptr;
    int8_t* tq = nullptr;
    float* td = nullptr;
};
// the window's start: each row's three streams the token's embedding (emb rows of N)
void nano_streams_init(const float* emb, float* R, int T, cudaStream_t st);
// R [T][3][N]: with mix, the pending write first (stream_m = Σ_k mix[3 m + k] stream_k + wr[m] u, u = u1 (row stride
// u1s) + u2 when given); then up to two reads of the streams that leaves
// For prompt GEMMs, half_output stores the reconstructed q8_1 values directly into q (2 bytes per value).
void nano_act_qhalf(const float* x, void* out, int n, int rows, cudaStream_t st);
void nano_hc(float* R, const float* mix, const float* wr, const float* u1, int u1s, const float* u2, const NanoRead& r0,
             const NanoRead& r1, int nreads, int T, float eps, cudaStream_t st, bool half_output = false, const __half* gathered = nullptr);

// gdp_core's arithmetic over a prompt chunk (no snapshots), its rows' conv and norms in parallel and each value
// column's delta steps apart: prep [NANO_PFR][g][GDP_PREP] and o [NANO_PFR][g * 64] scratch
constexpr int GDP_PREP = 712;   // a row and head's q, three k, three v, exp(g), three betas (708), in float4s
struct GdpPass {
    cudaEvent_t history = nullptr, state = nullptr;
    bool second = false;
};
// with half_output (a prompt GEMM's half input) the output is written as the q8_1 rows reconstructed to half
void gdp_core_pf(const float* gin, float* hist, const float* convw, const float* dt, const float* a, const float* nw, float* S, void* yq,
                 int8_t* tq, float* td, const int* ctl, float* prep, float* o, int g, int T, float eps, cudaStream_t st, GdpPass pass = {},
                 bool half_output = false);
// the GDP core of a card's g heads over T rows of gin (gdp_gin(g) wide): conv (history [2][3][ch], ch = gdp_ch(g): the
// parity ctl[1] & 1 read, the other written), SiLU, L2 norms, three delta steps a row on S [g][128][64], the output gated
// by silu(gate), normed per head (nw: the card's g * 64), quantized into yq (q8_1 rows of g * 64, its split twin tq/td
// when given). A speculative window (snap non-null): snap [T - 1][g][128][64] the state after each row but the last,
// hsnap [T - 1][3][ch] the history left when only the first n rows are kept (at n - 1)
void gdp_core(const float* gin, float* hist, const float* convw, const float* dt, const float* a, const float* nw, float* S, void* yq,
              int8_t* tq, float* td, const int* ctl, float* snap, float* hsnap, int g, int T, float eps, cudaStream_t st);
// the same over a batched window's T rows, a row a lane (gl: device arrays of each row's lane's state, history and ctl;
// no snapshots)
void gdp_core_lanes(const float* gin, const float* convw, const float* dt, const float* a, const float* nw, void* yq, int8_t* tq, float* td,
                    const GdnLanes& gl, int g, int T, float eps, cudaStream_t st);
// over nseg segments of n rows (gl with row0, snap and hsnap: segment s's rows from window row row0[s], chained through
// its lane's state as a window of n rows on that lane, its snapshots at its window rows for a cut-back)
void gdp_core_segs(const float* gin, const float* convw, const float* dt, const float* a, const float* nw, void* yq, int8_t* tq, float* td,
                   const GdnLanes& gl, int nseg, int n, int g, float eps, cudaStream_t st);

// MQA: each row's K, V and indexer key (LayerNorm with kn_w, kn_b) into the pool at its position (the slot's K | V region
// and its key region). kv rows (stride kvs): K 256 | V 256 | the indexer's raw key 128. A row's position and page table:
// LaneRows' when given, else *pos0 + t on pt0
constexpr int NANO_KV_ROWS = 2 * HD + nano::IDX_D;
void nano_kv_store(const float* kv, int kvs, uint16_t* pool, int slot, const int* pos0, const int* pt0, LaneRows lr, const float* kn_w,
                   const float* kn_b, float eps_ln, int T, cudaStream_t st);
// attention of nq query heads (q rows at stride qs, nq * 256 a row) over each row's positions 0 .. its own, into
// att [T][nq * 256] (split K/V: T contiguous rows per output group), or quantized straight into its q8_1 rows when
// attq is given (att then unused). Past IDX_TOP positions a row attends
// only to the indexer's picks, sel [T][IDX_TOP] (nano_idx_select; null when no row can see that many)
inline size_t nano_attn_part_floats() { return (size_t) MAXT * (nano_split() ? nano::NQH : NANO_NQ_MAX) * NANO_ASPLIT * (HD + 2); }
void nano_mqa_out(const LayerW& L, const void* q, float* bo, int T, int width, int card, unsigned* err, cudaStream_t st);
void nano_attn(const float* q, int qs, int nq, const uint16_t* pool, int slot, const int* pos0, const int* pt0, LaneRows lr, const int* sel,
               float* part, float* att, int T, cudaStream_t st, void* attq = nullptr);
// the same for a prompt chunk of one sequence (rows at *pos0 + t, on page table pt; 8 or 16 heads) on the tensor cores:
// Q, K, V and the softmax's weights as f16, the sums f32
void nano_attn_rows(const float* q, const uint16_t* pool, int slot, const int* pos0, const int* pt, const int* sel,
                    __half* packed, int rows, cudaStream_t st);
void nano_attn_pf(const float* q, int qs, int nq, const uint16_t* pool, int slot, const int* pos0, const int* pt, const int* sel, float* att,
                  int T, cudaStream_t st);

// LayerNorm as llama.cpp's (the mean and variance, then * w + b) over n values a row, rows contiguous, quantized
// directly into its q8_1 rows: a block a row, a warp a 32-value block
void nano_ln_q8(const float* x, const float* w, const float* b, void* q, int n, int T, float eps, cudaStream_t st);
// the indexer, for the rows that see more than IDX_TOP positions (others are left alone): scores of every position a row
// sees, Σ_h relu(iq_h · key) iw_h / sqrt(512) (iq [T][IDX_H][IDX_D], iw [T][IDX_H] as the projection gives them; the
// keys the pool holds at slot), into scores [T][smax], then the IDX_TOP highest into sel [T][IDX_TOP] in position order
// (ties: the lowest positions). For windows, scratch can borrow
// nano_attn_part_floats() floats until attention runs. Null selects directly. The stripe top-k compacts the scores
// once a row sees this many positions.
constexpr int NANO_IDX_STRIPE_MIN = 24576;
// what a one-lane window's graph captures of the indexer, for rows from pos on: nothing while they all end at or before
// IDX_TOP (attention reads every key), the stripe top-k only from NANO_IDX_STRIPE_MIN. Part of that graph's key, so a
// lane crossing either captures again
constexpr int nano_idx_stage(int pos) {
    return (pos + MAXT > nano::IDX_TOP ? 1 : 0) | (pos + MAXT >= NANO_IDX_STRIPE_MIN ? 2 : 0);
}
void nano_idx_select(const float* iq, const float* iw, const uint16_t* pool, int slot, const int* pos0, const int* pt0, LaneRows lr,
                     float* scores, int smax, int* sel, int T, cudaStream_t st, const std::function<void()>& mark = {}, float* scratch = nullptr);
// the same for rows of a prompt chunk (at *pos0 + t, page table pt; scores [T][smax]): the scores on the tensor cores
// (the query heads as f16), so a pick near the threshold can differ from the f32 scores'
// the selection alone, for rows at *pos0 + t (tools/nano_top_test checks it against a sort)
void nano_idx_top(const float* scores, int smax, const int* pos0, int* sel, int T, cudaStream_t st, float* scratch = nullptr);
void nano_idx_select_pf(const float* iq, const float* iw, const uint16_t* pool, int slot, const int* pos0, const int* pt, float* scores, int smax,
                        int* sel, int T, cudaStream_t st, const std::function<void()>& mark = {});

// the router: lg rows (stride ls) hold the 512 logits; sigmoid scores, the bias for the selection, the top 10, their
// scores normalized and scaled: topi, topw [T][TOPK]
void nano_route(const float* lg, int ls, const float* bias, float scale, int* topi, float* topw, int T, cudaStream_t st);
// the routed experts of this card's FF slice (ffs wide), MXFP4 blocks as the file has them: up [NEXP][ffs][LAT / 32]
// blocks (expert e at e * up_stride bytes, or at ep[e] when ep: a card's ExpertCache table), down [NEXP][LAT][ffs / 32]. h = act(up_e · latent) for each row's experts
// ([T][TOPK][ffs]; latq: q8_1 rows of LAT), then out[t][o] = Σ_k topw · down_e(h) for the latent's 768 (hq: q8_1 rows of
// ffs, out rows at stride os)
void nano_experts_up(const void* up, size_t up_stride, const char* const* ep, int ffs, const int* topi, const void* latq, float* h, int T, cudaStream_t st,
                     const int* e_blocks = nullptr);
void nano_experts_down(const void* dn, size_t dn_stride, const char* const* ep, int ffs, const int* topi, const float* topw, const void* hq, float* out, int os,
                       int T, cudaStream_t st, const int* e_blocks = nullptr);

// a prompt chunk's experts grouped by expert (rows past MAXT): nano_group lists each expert's picks (off [NEXP + 1],
// list [NANO_PFR * TOPK]), down's rows go through part [NANO_PFR * TOPK][LAT]
struct NanoGroup {
    int *off = nullptr, *list = nullptr;
    float* part = nullptr;
    // the tensor-core pass (nano_moe_mma): each expert's picks as jobs of up to PF_JOB rows, up's reading the latent
    // rows (x16, f16) and down's the activated rows (h16, [NANO_PFR * TOPK][ffs] f16); njobs [2]: their counts (equal)
    BigJob *jup = nullptr, *jdn = nullptr;
    int* njobs = nullptr;
    __half *x16 = nullptr, *h16 = nullptr;
};
constexpr int NANO_JOBS = NANO_PFR * TOPK / PF_JOB + NEXP;   // jobs a chunk at most: an expert's last one partial
void nano_group(const int* topi, int T, NanoGroup g, cudaStream_t st);
// a chunk's routed experts on the tensor cores (moe_mma.cu's kernel, MXFP4 tiles): the picks grouped and made jobs,
// h = act(up_e · latent) into h [T][TOPK][ffs] (lat: f32 rows of LAT), down's rows into g.part, out[t][o] = Σ_k topw ·
// part in k order (rows at stride os)
void nano_moe_mma(const DW& up, size_t up_stride, const DW& dn, size_t dn_stride, int ffs, const int* topi, const float* topw, const float* lat,
                  float* h, NanoGroup g, float* out, int os, int T, cudaStream_t st,
                  const char* const* ep_up = nullptr, const char* const* ep_dn = nullptr,
                  cudaEvent_t wait_up = nullptr, cudaEvent_t wait_dn = nullptr, const int* e_blocks = nullptr);
// q8_1 rows of n (n / 32 blocks a row) to f16, d * q: a prompt chunk's rows for its GEMMs
void nano_q81_f16(const void* q, int n, int T, __half* y, cudaStream_t st);

#ifdef FNX_NANO_PACK
// Window consumers take Q8 directly. Only the shared and dense FFN activations have a split twin.
void nano_act_q8(const float* x, void* q, int8_t* tq, float* td, int n, int T, cudaStream_t st);
void nano_latent_q8(const float* x, int xs, const float* w, void* q, int T, float eps, cudaStream_t st);
void nano_experts_up_q8(const void* up, size_t stride, const char* const* ep, int ffs, const int* topi, const void* latq, void* hq, int T, cudaStream_t st,
                        const int* e_blocks = nullptr);
#endif
// x = relu(16 tanh(x / 16))^2 in place, rows of n (stride n)
void nano_act(float* x, int n, int rows, cudaStream_t st);
// y = rms(x) * w over n values a row (x at stride xs, y at ys)
void nano_rms(const float* x, int xs, const float* w, float* y, int ys, int n, int T, float eps, cudaStream_t st);
// out += a (rows of n, both at their strides)
void nano_add(float* out, int os, const float* a, int as, int n, int T, cudaStream_t st);

}  // namespace fnx
