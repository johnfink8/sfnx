// The Engine (engine.hpp) for Mistral 5 Nano (make FNX_MODEL=nano): every block on every card, split as nano::plan says
// (the GDP heads, the MQA's query heads or whole blocks, the FF widths, the vocabulary); the three
// streams and their mixes copied. A block's sums: its mixer's partial with the routed latent's beside it, then its FFN's
// (nano_ring.cuh). Its layers, embeddings, pages and prompt path are here and in nano_prefill.cu; lanes, windows,
// commits, states, the draft window, the sampler's candidates and the window graphs are engine_common.cu's.
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "peer_probe.hpp"
#include "pf_common.cuh"
#include "moe_schedule.hpp"
#include "nano_staging.hpp"
#include "nano_index.hpp"
#ifdef FNX_GRAPH
#include "generated_graph.hpp"
#endif

#include <cuda_runtime.h>
#ifdef FNX_SHARED_LT
#include <cublasLt.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace fnx {
#ifdef FNX_SHARED_LT
struct SharedProjection {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulAlgo_t algo{};
    ~SharedProjection() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};
#endif

namespace {

// Keep the original Q8_0 for decode. Allocate before sizing the KV pool, once per card.
void cache_dense(CardBuf& b, const CardW& w) {
    std::vector<const DW*> matrices;
    size_t count = 0;
    auto add = [&](const DW& m) {
        if (!m.s.q) return;
        if (!m.s.d || m.n_in <= 0 || m.n_in % 32 || m.n_out <= 0) throw std::runtime_error("nano: bad dense cache matrix");
        matrices.push_back(&m);
        count += (size_t) m.n_in * m.n_out;
    };
    for (size_t i = 0; i < w.L.size(); ++i) {
        const auto& l = w.L[i];
        for (const auto* m : {&l.g_in, &l.g_out, &l.a_kv, &l.idx_qb, &l.lat_dn, &l.lat_up, &l.sh_up, &l.sh_dn, &l.d_up, &l.d_dn})
            add(*m);
        // Extra verification projections are never used in the prompt GEMMs.
        if (l.a_q.s.q && nano_owns(nano_slot((int) i), w.dev)) {
            add(l.a_q);
            for (const auto& out : l.a_out) add(out);
        }
    }
    if (!count) throw std::runtime_error("nano: no dense matrices to cache");
    auto* dest = dalloc<__half>(count);
    // dalloc zeroes on the default stream. A nonblocking prompt stream can race that memset.
    for (const DW* m : matrices) {
        const size_t n = (size_t) m->n_in * m->n_out;
        k_q8s_f16<<<grid_for(n), 256>>>(m->s.q, m->s.d, n, dest);
        ck(cudaGetLastError(), "dense cache conversion");
        b.dense.emplace(m, dest);
        dest += n;
    }
    ck(cudaStreamSynchronize(nullptr), "dense cache ready");
    std::fprintf(stderr, "nano: card %d: %zu MiB cached dense weights\n", w.dev, count * sizeof(__half) >> 20);
}

// out[t][r] = w[r] . y[t] for a Q8_0 matrix (the loader checked every window matrix is), rows at out_stride
void mv(CardBuf& b, const DW& w, const void* y, float* out, int out_stride, int T, bool half_input = false,
        int first = 0, int rows = -1) {
    if (rows == -1) rows = w.n_out;
    if (first < 0 || rows <= 0 || first > w.n_out - rows || (T <= MAXT && rows != w.n_out))
        throw std::runtime_error("mv: invalid prompt projection slice");
    if (T <= MAXT) {
        q8s_gemv(w.s, w.n_out, w.n_in, y, out, out_stride, T, b.st);
        return;
    }
    // a prompt chunk: the q8_1 rows to f16, the matrix to f16 in slices of whole 128-row tiles the staging holds, a GEMM
    // each (f32 accumulation and output)
    const int cols = w.n_in;
    if (!w.s.q || cols % 32 || (size_t) cols * 128 > b.wh_n || (size_t) cols * T > b.xh_n || T > NANO_PFR)
        throw std::runtime_error("mv: a prompt chunk of " + std::to_string(T) + " rows by a matrix of " + std::to_string(rows) + " x " +
                                 std::to_string(cols) + " (split Q8_0) does not fit the staging");
    if (!half_input) nano_q81_f16(y, cols, T, b.xh, b.st);
    const auto* input = half_input ? static_cast<const __half*>(y) : b.xh;
    ckb(cublasSetStream(b.blas, b.st), "stream");
    const int slice = (int) std::min<size_t>(rows, b.wh_n / cols / 128 * 128);
    const float one = 1.0f, zero = 0.0f;
    const auto cached = b.dense.find(&w);
#if FNX_NCARD == 2 && defined(FNX_NANO_PACK)   // the compiled experts fuse up/activation/down, leaving b.eh dead; PACK decode uses ehq
    // Two cards: the compiled experts fuse up, activation and down, so the experts' hidden scratch (b.eh) is never
    // touched; the packed decode path uses ehq instead. Stage the whole matrix there: one q8s->f16 kernel and one
    // cuBLAS GEMM per product, not 128-row tiles through the 16 MiB wh (g_in: four products to one, d_up and d_dn:
    // three to one). The activations are read once instead of once per tile and M is the whole matrix, so no partial
    // tile waves. A cached matrix already holds the whole f16 matrix and takes the same single shape.
    if (b.eh && (size_t) rows * cols <= b.eh_n * 2) {
        const size_t offset = (size_t) first * cols;
        const __half* weights;
        if (cached != b.dense.end()) {
            weights = cached->second + offset;
        } else {
            auto* stage = reinterpret_cast<__half*>(b.eh);
            k_q8s_f16<<<grid_for((size_t) rows * cols), 256, 0, b.st>>>(w.s.q + offset, w.s.d + offset / 32, (size_t) rows * cols, stage);
            weights = stage;
        }
        ckb(cublasGemmEx(b.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &one, weights, CUDA_R_16F, cols, input, CUDA_R_16F, cols, &zero,
                         out, CUDA_R_32F, out_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "gemm");
        return;
    }
#endif
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
        const size_t offset = (size_t) (first + r0) * cols;
        const __half* weights = b.wh;
        if (cached != b.dense.end()) weights = cached->second + offset;
        else
            k_q8s_f16<<<grid_for((size_t) nr * cols), 256, 0, b.st>>>(w.s.q + offset, w.s.d + offset / 32, (size_t) nr * cols, b.wh);
        auto algorithm = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#ifdef FNX_SHARED_LT
        if (T == 2048 && rows == 3072 && cols == 768) algorithm = CUBLAS_GEMM_ALGO3_TENSOR_OP;
#endif
        ckb(cublasGemmEx(b.blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, cols, &one, weights, CUDA_R_16F, cols, input, CUDA_R_16F, cols, &zero, out + r0,
                         CUDA_R_32F, out_stride, CUBLAS_COMPUTE_32F, algorithm),
            "gemm");
    }
}

// y[t][r] = W[r] . x[t], f32 weights [rows][N] and rows (a cuBLAS SGEMM for a prompt chunk)
void mv32(CardBuf& b, const float* W, const float* x, float* y, int rows, int T) {
    if (T <= MAXT) {
        gemv_f32(W, x, y, rows, N, T, b.st);
        return;
    }
    ckb(cublasSetStream(b.blas, b.st), "stream");
    const float one = 1.0f, zero = 0.0f;
    ckb(cublasSgemm(b.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, N, &one, W, N, x, N, &zero, y, rows), "sgemm");
}

// T rows of width values of b.bo summed across the cards (every card ends with the sum)
void sum_cards(CardBuf& b, int width, int T, const int* ctl, int call) {
    if (width < 1 || width > NANO_RW || width > NANO_BO || T < 1 || T > NANO_PFR)
        throw std::runtime_error("sum_cards: width " + std::to_string(width) + " or rows " + std::to_string(T) + " out of range");
#if defined(FNX_WINDOW_RING) || FNX_NCARD == 2
    if (T > MAXT || (width != N && width != NANO_RW)) throw std::runtime_error("compiled ring: unexpected window shape");
#endif
    ring_call_check(call, "sum_cards");
#ifdef FNX_WINDOW_RING
    k_nano_ring<<<NR_BLOCKS, 256, 0, b.st>>>(b.r3, b.bo, width, NANO_BO, T, (const unsigned*) (ctl + 1), call);
#elif FNX_NCARD == 2
    // one exchange a ring: a thread a triple, a block 256 triples
    const int nt = (width + 2) / 3;
    k_nano_ring<<<(T * nt + 255) / 256, 256, 0, b.st>>>(b.r3, b.bo, width, NANO_BO, T, (const unsigned*) (ctl + 1), call);
#else
    k_nano_ring<<<NR_BLOCKS, 256, 0, b.st>>>(b.r3, b.bo, width, NANO_BO, T, (const unsigned*) (ctl + 1), call);
#endif
    ck(cudaGetLastError(), "nano ring");
}

// an FFN's slice: up rows of the read (b.xq), the clamped squared ReLU, down's columns into b.bo's partial
void ffn_up(CardBuf& b, const DW& up, int T) {
    const int n = up.n_out;
    mv(b, up, b.xq, b.h, n, T, stage_enabled(HC_HALF, T));
    if (stage_enabled(FF_HALF, T)) {
        nano_act_qhalf(b.h, b.hq, n, T, b.st);
        return;
    }
#ifdef FNX_NANO_PACK
    if (T <= MAXT) {
        nano_act_q8(b.h, b.hq, b.htq, b.htd, n, T, b.st);
        return;
    }
#endif
    nano_act(b.h, n, T, b.st);
    quantize_q8_1(b.h, b.hq, n, T, b.st);
}

void ffn_slice(CardBuf& b, const DW& up, const DW& dn, int T) {
    ffn_up(b, up, T);
    mv(b, dn, b.hq, b.bo, NANO_BO, T, stage_enabled(FF_HALF, T));
}

// Match the ring's starting card and fp16 rounding at every hop. The window
// ring partitions triples across a row, the prompt ring partitions whole rows.
// Only the owner contributes to the actual ring, which also sums the MoE latent.
// Two cards exchange every partial in one hop, so a card's own output slice is
// added last; their prompt ring still partitions whole rows.
static __global__ void k_mqa_sum(const float* parts, float* bo, int T, int width, bool prompt, int card, unsigned* err) {
    const int nt = (width + 2) / 3;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * N; i += blockDim.x * gridDim.x) {
        const int r = i / N, j = i % N;
        const int pos = prompt ? r : j / 3, len = prompt ? T : nt;
        const int first = NCARD == 2 && !prompt ? 1 - card : (pos >= len / NCARD) + (pos >= 2 * len / NCARD);
        float v = 0;
        if (parts)
            for (int k = 0; k < NCARD; ++k) {
                v += parts[((first + k) % NCARD) * T * N + i];
                if (!(fabsf(v) <= RING_MAX)) atomicOr(err, 2u);
                v = __half2float(__float2half_rn(v));
            }
        bo[r * NANO_BO + j] = v;
    }
}

// The position stage a decode window's graph is captured for: a window's rows end at or before IDX_TOP (no indexer
// reads isel), and the stripe top-k only pays past NANO_IDX_STRIPE_MIN. Engine::graph_key carries the stage so a
// lane crossing either threshold recaptures its graph.
int nano_idx_stage(int pos) {
    return (pos + MAXT > nano::IDX_TOP ? 1 : 0) | (pos + MAXT >= NANO_IDX_STRIPE_MIN ? 2 : 0);
}

// the MQA mixer's partial into b.bo from its read (b.x, b.xq): q, the K | V | indexer key of
// each row stored at its position (slot: the block's in each page), past IDX_TOP positions the indexer's picks, the
// attention, the output projection's columns
#ifdef FNX_INDEX_PEER
#include "nano_index_peer.cuh"
#endif

// c can suppress stage marks. card always identifies the owner of a prompt slice.
// kv_signal/kv_wait order a pass's two chunks: the first signals once its rows' K/V are stored, and the second waits
// only before its indexer/attention reads them, so its query and K/V projections run beside the first chunk's remaining
// mixer.
void mqa_partial(CardBuf& b, const CardW& w, const LayerW& L, int slot, const int* pos0, const LaneRows& lr, float eps_ln, int T, int width, bool prompt, int c = -1, int end = 0,
                 const std::vector<CardBuf*>* cards = nullptr, int card = -1, const Model* model = nullptr, int layer = -1,
                 cudaEvent_t kv_signal = nullptr, cudaEvent_t kv_wait = nullptr) {
    const bool split = nano_split();
    if (!nano_owns(slot, w.dev)) {
        k_mqa_sum<<<grid_for(T * N), 256, 0, b.st>>>(nullptr, b.bo, T, width, prompt, w.dev, b.err);
        return;
    }
    slot = nano_storage_slot(slot);
    const int cols = L.a_q.n_out, nq = cols / HD;
#ifdef FNX_ATTENTION_ROWS
    const bool owned = !split && T == NANO_PFR && model && cards && card >= 0 && layer >= 0 &&
                       b.dense.count(&model->cards[(card + 1) % NCARD].L[layer].a_q);
    if (owned) {
        // Query projection is part of attention_rows.
    } else
#endif
    if (split && T > MAXT) {
        // Changing the query GEMM's row count changes cuBLAS rounding. Keep
        // the original three shapes, writing directly into one query row.
        // Keep the matrix identity for the dense cache. Only the input weights
        // advance by start rows, whether cached or converted on this pass.
        int start = 0;
        for (const auto& out : L.a_out) {
            mv(b, L.a_q, b.xq, b.aq + start, cols, T, stage_enabled(HC_HALF, T), start, out.n_in);
            start += out.n_in;
        }
    } else mv(b, L.a_q, b.xq, b.aq, cols, T, stage_enabled(HC_HALF, T));
    mv(b, L.a_kv, b.xq, b.akv, NANO_KV_ROWS, T, stage_enabled(HC_HALF, T));
    nano_kv_store(b.akv, NANO_KV_ROWS, (uint16_t*) b.pool, slot, pos0, b.pt, lr, L.idx_kn_w, L.idx_kn_b, eps_ln, T, b.st);
    if (kv_signal) ck(cudaEventRecord(kv_signal, b.st), "mqa kv stored");
    stage_mark(c, b, "mqa qkv");
    bool kv_waited = false;
    auto wait_kv = [&] {
        if (!kv_wait || kv_waited) return;
        ck(cudaStreamWaitEvent(b.st, kv_wait, 0), "mqa kv ready");
        stage_mark(c, b, "pass wait");
        kv_waited = true;
    };
    // past MAXT rows: a prompt chunk, one lane's, its rows from *pos0 on; its picks and attention by the prompt kernels
    if (T > MAXT && lr.pt) throw std::runtime_error("mqa_partial: a prompt chunk is one lane's");
    ScoreBatch scores{b.iscore_w, b.iscore_rows};
    // Single-lane T <= MAXT rows: end bounds the rows' positions (a decode graph stage's position + MAXT, a draft
    // block's pos0 + MAXT, or a prompt chunk's last position). At or before IDX_TOP no row reads isel, so the indexer
    // is dead work; the stripe top-k likewise only pays past its minimum.
    const bool single_lane = T <= MAXT && !lr.pt && end > 0;
    const bool index_off = single_lane && end <= nano::IDX_TOP;
    const bool stripe_off = single_lane && end < NANO_IDX_STRIPE_MIN;
#if FNX_NANO_INDEX
    // Until the first discarded position, attention consumes every key and never reads isel.
    if (b.iscore && T > MAXT && end > 0)
        scores = end <= nano::IDX_TOP ? ScoreBatch{} : score_batch(end, b.iscore_w, b.iscore_rows, NANO_PFR, MAXT);
#endif
    int begin = 0, stop = T;
#ifdef FNX_INDEX_PEER
    const bool share = !split && cards && scores.rows && index_peer(T, end);
#ifdef FNX_ATTENTION_ROWS
    if (owned || share) {
#else
    if (share) {
#endif
        begin = index_begin(card);
        stop = index_begin(card + 1);
        scores.rows = std::min(scores.rows, 256);
        exchange_ready(*cards, card);
    }
#endif
    if (b.iscore && scores.rows && !index_off) {
        nano_ln_q8(b.x, L.idx_qn_w, L.idx_qn_b, b.ilq, N, T, eps_ln, b.st);
        mv(b, L.idx_qb, b.ilq, b.iq, nano::IDX_H * nano::IDX_D, T);
        mv32(b, L.idx_proj, b.x, b.iw, nano::IDX_H, T);
        stage_mark(c, b, "mqa idx proj");
        wait_kv();
        if (T <= MAXT)
            nano_idx_select(b.iq, b.iw, (const uint16_t*) b.pool, slot, pos0, b.pt, lr, b.iscore, b.iscore_w, b.isel, T, b.st, {},
                            stripe_off ? nullptr : b.apart);
        else   // groups of iscore_rows rows (whole windows' rows), each at its first window's position
            for (int g0 = begin; g0 < stop; g0 += scores.rows) {
                nano_idx_select_pf(b.iq + (size_t) g0 * nano::IDX_H * nano::IDX_D, b.iw + (size_t) g0 * nano::IDX_H, (const uint16_t*) b.pool, slot,
                                   b.pf_ctl + 2 * (g0 / MAXT), b.pt, b.iscore, scores.width, b.isel + (size_t) g0 * nano::IDX_TOP,
                                   std::min(scores.rows, stop - g0), b.st, [&] { stage_mark(c, b, "mqa idx score"); });
                stage_mark(c, b, "mqa idx top");
            }
    }
    wait_kv();
    auto* q = static_cast<uint8_t*>(split ? b.attq : b.xq);
#ifdef FNX_INDEX_PEER
#ifdef FNX_ATTENTION_ROWS
    if (owned) {
        attention_rows(*cards, *model, layer, card, slot);
        return;
    }
#endif
    if (share) index_exchange(*cards, card, w.nq, slot, index_narrow(end));
    else
#endif
    if (T > MAXT)
        nano_attn_pf(b.aq, cols, nq, (const uint16_t*) b.pool, slot, b.pf_ctl, b.pt, b.isel, b.att, T, b.st);
    else
        nano_attn(b.aq, cols, nq, (const uint16_t*) b.pool, slot, pos0, b.pt, lr, index_off ? nullptr : b.isel, b.apart, b.att, T, b.st,
                  split ? b.attq : nullptr);
    stage_mark(c, b, "mqa attn");
    if (T > MAXT || !split) quantize_q8_1(b.att, q, cols, T, b.st);
    if (split && !prompt && T <= 4 && (NCARD == 2 || NCARD == 3)) return nano_mqa_out(L, q, b.bo, T, width, w.dev, b.err, b.st);
    for (int i = 0; i < (split ? NCARD : 1); ++i) {
        mv(b, L.a_out[i], q, split ? b.parts + i * T * N : b.bo, split ? N : NANO_BO, T);
        q += T * q8_1_bytes(L.a_out[i].n_in);
    }
    if (split) k_mqa_sum<<<grid_for(T * N), 256, 0, b.st>>>(b.parts, b.bo, T, width, prompt, w.dev, b.err);
}

// the routed experts' partial of the latent into b.bo + N from the routed read (b.sx, b.sq): the router, the latent's
// down projection, this card's FF slice of each row's ten experts
// (c: the card, for stage_mark; -1 marks nothing)
// (l: the trunk block, whose experts a card's ExpertCache may hold; -1: the draft block's, all in VRAM. prompt: a
// prompt pass's chunk, which reads experts out of a slot in place: its two chunks run side by side, and only a window,
// one at a time on a card, plans the cache)
// selective staging splits the router (needed before a layer's expert copies can be chosen) from the experts
void router_part(CardBuf& b, const CardW& w, const LayerW& L, int l, bool prompt, float expert_scale, int T, int c,
                 unsigned* pick_mask = nullptr) {
    (void) w;
    mv32(b, L.router, b.sx, b.lg, NEXP, T);
    stage_mark(c, b, "router gemv");
    nano_route(b.lg, NEXP, L.probs_b, expert_scale, b.topi, b.topw, T, b.st);
    stage_mark(c, b, "router");
    if (pick_mask) nano_pick_mask(b.topi, T * TOPK, pick_mask, b.st);
    if (b.route_cnt && l >= 0) route_count(b.topi, T * TOPK, b.route_cnt + (size_t) ((prompt ? NL : 0) + l) * NEXP, b.st);
}

// the latent's down projection and, for a window, its experts' ExpertCache copies
void expert_latent(CardBuf& b, const CardW& w, const LayerW& L, int l, bool prompt, int T, int c) {
    // a window's experts missing from VRAM copied into slots; a prompt chunk's (most of the 512) read in place from RAM
    if (!prompt && l >= 0 && w.ec.n_slots) {
        if (T > MAXT) throw std::runtime_error("routed_partial: a window of " + std::to_string(T) + " rows");
        cache_plan_topi(b.topi, T * TOPK, l, w.ec, b.cache_list, b.st);
        moe_cache(l, L.e_up_stride, L.e_dn_stride, w.ec, b.cache_list, b.st);
        stage_mark(c, b, "expert copies");
    }
    mv(b, L.lat_dn, b.sq, b.lat, LAT, T, stage_enabled(HC_HALF, T));
}

// this card's FF slice of each row's picks from the latent (b.lat)
void expert_compute(CardBuf& b, const CardW& w, const LayerW& L, int T, int c, const char* const* ep_gu = nullptr,
                    const char* const* ep_dn = nullptr, cudaEvent_t wait_up = nullptr, cudaEvent_t wait_dn = nullptr) {
    const int ffs = w.ff1 - w.ff0;
    if (T > MAXT) {   // a prompt chunk: the experts on the tensor cores
        stage_mark(c, b, "latent down");
        nano_moe_mma(L.e_up, L.e_up_stride, L.e_dn, L.e_dn_stride, ffs, b.topi, b.topw, b.lat, b.eh, b.grp, b.bo + N, NANO_BO, T, b.st,
                     ep_gu, ep_dn, wait_up, wait_dn);
        stage_mark(c, b, "experts");
        return;
    }
    quantize_q8_1(b.lat, b.latq, LAT, T, b.st);
    stage_mark(c, b, "latent down");
#ifdef FNX_NANO_PACK
    nano_experts_up_q8(L.e_up.p, L.e_up_stride, L.e_up.ep, ffs, b.topi, b.latq, b.ehq, T, b.st);
#else
    nano_experts_up(L.e_up.p, L.e_up_stride, L.e_up.ep, ffs, b.topi, b.latq, b.eh, T, b.st);
    quantize_q8_1(b.eh, b.ehq, ffs, T * TOPK, b.st);
#endif
    stage_mark(c, b, "experts up");
    nano_experts_down(L.e_dn.p, L.e_dn_stride, L.e_dn.ep, ffs, b.topi, b.topw, b.ehq, b.bo + N, NANO_BO, T, b.st);
}

#ifdef FNX_GRAPH
void prepare_experts(CardBuf& b, const CardW& w, const LayerW& L, int l, bool prompt, float expert_scale, int T, int c) {
    router_part(b, w, L, l, prompt, expert_scale, T, c);
    expert_latent(b, w, L, l, prompt, T, c);
}
#endif

void experts_part(CardBuf& b, const CardW& w, const LayerW& L, int l, bool prompt, int T, int c,
                   const char* const* ep_gu = nullptr, const char* const* ep_dn = nullptr,
                   cudaEvent_t wait_up = nullptr, cudaEvent_t wait_dn = nullptr) {
    expert_latent(b, w, L, l, prompt, T, c);
    expert_compute(b, w, L, T, c, ep_gu, ep_dn, wait_up, wait_dn);
}

void routed_partial(CardBuf& b, const CardW& w, const LayerW& L, int l, bool prompt, float expert_scale, int T, int c = -1,
                    const char* const* ep_gu = nullptr, const char* const* ep_dn = nullptr,
                    cudaEvent_t wait_up = nullptr, cudaEvent_t wait_dn = nullptr) {
    router_part(b, w, L, l, prompt, expert_scale, T, c);
    experts_part(b, w, L, l, prompt, T, c, ep_gu, ep_dn, wait_up, wait_dn);
}

}  // namespace

// FNX_NANO_STAGES=1: card 0 records an event after each stage of a window (in its graph too), and nano_stage_report()
// sums the time between them by stage over the last window run (the ring's time includes waiting for the other cards)
struct StageMarks {
    bool on = false;
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> name;
    size_t k = 0;
    int dev = -1;
};
StageMarks& stage_marks() {
    static StageMarks s = [] {
        StageMarks m;
        const long long v = env_int("FNX_NANO_STAGES", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_NANO_STAGES: 0 or 1, got " + std::to_string(v));
        m.on = v == 1;
        return m;
    }();
    return s;
}
void stage_mark(int c, CardBuf& b, const char* name) {
    if (c != 0) return;
    StageMarks& s = stage_marks();
    if (!s.on) return;
    if (s.k == s.ev.size()) {
        cudaEvent_t e;
        ck(cudaEventCreate(&e), "stage event");
        s.ev.push_back(e);
        s.name.push_back(name);
    }
    s.name[s.k] = name;
    s.dev = b.dev;
    cudaStreamCaptureStatus cs;
    ck(cudaStreamIsCapturing(b.st, &cs), "stage capture");
    // in a graph an external record (a node of it); a prompt chunk runs uncaptured
    ck(cudaEventRecordWithFlags(s.ev[s.k++], b.st, cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault), "stage mark");
}

namespace {

// work on the card's second stream beside its main one: side_begin(b) forks it (b.st is then the second stream),
// side_end(b) returns to the main stream, side_join(b) makes the main stream wait for it. With FNX_NANO_STAGES=1 all of
// it stays on the main stream, so the stage marks time each stage alone; so does a prompt chunk
// (rows past MAXT), whose GEMMs share one staging and cuBLAS handle a card
void side_begin(CardBuf& b, int T) {
    if (stage_marks().on || T > MAXT) return;
    ck(cudaEventRecord(b.fork, b.st), "fork");
    ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork");
    std::swap(b.st, b.st2);
}
void side_end(CardBuf& b, int T) {
    if (stage_marks().on || T > MAXT) return;
    ck(cudaEventRecord(b.join, b.st), "join");
    std::swap(b.st, b.st2);
}
void side_join(CardBuf& b, int T) {
    if (stage_marks().on || T > MAXT) return;
    ck(cudaStreamWaitEvent(b.st, b.join, 0), "join");
}

#include "nano_shared.cuh"

// the summed latent (b.bo + N) normed and through latent_up into b.lato (every card the whole width)
void latent_up(CardBuf& b, const LayerW& L, int T, float eps) {
#ifdef FNX_NANO_PACK
    if (T <= MAXT) {
        nano_latent_q8(b.bo + N, NANO_BO, L.routed_norm, b.latq, T, eps, b.st);
    } else
#endif
    {
        nano_rms(b.bo + N, NANO_BO, L.routed_norm, b.lat, LAT, LAT, T, eps, b.st);
        quantize_q8_1(b.lat, b.latq, LAT, T, b.st);
    }
    mv(b, L.lat_up, b.latq, b.lato, N, T);
}

// a card's row buffers (NANO_PFR rows: a window's or a prompt chunk's), its streams, scratch and ring buffers: the
// engine's own set and, for a prompt pass's second chunk, its twin (cbh_)
void alloc_rows(CardBuf* b, const CardW& w, int max_ctx, int c, bool decode = false) {
        const int capacity = decode ? MAXT : NANO_PFR;
        const int priority = decode && env_flag("FNX_NANO_MIX_PRIORITY") ? -1 : 0;
        ck(cudaStreamCreateWithPriority(&b->st, cudaStreamNonBlocking, priority), "stream");
        own_stream(b->st);
        ck(cudaStreamCreateWithPriority(&b->st2, cudaStreamNonBlocking, priority), "stream");
        own_stream(b->st2);
        for (cudaEvent_t* e : {&b->fork, &b->join}) {
            ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
            own_event(*e);
        }
        ck(cudaEventCreate(&b->ev0), "event");
        own_event(b->ev0);
        ck(cudaEventCreate(&b->ev1), "event");
        own_event(b->ev1);
        const int ffs = w.ff1 - w.ff0, fds = w.fd1 - w.fd0, hw = std::max(ffs, fds);
        b->R = dalloc<float>((size_t) (capacity + 1) * N);   // rows 0 .. capacity: a prompt pass's next-token row too (draft seeds)
        b->Rs = dalloc<float>((size_t) capacity * NANO_ROW);
        b->x = dalloc<float>((size_t) capacity * N);
        b->sx = dalloc<float>((size_t) capacity * N);
        b->xq = dalloc<uint8_t>((size_t) capacity * (needs_half(HC_HALF) ? sizeof(__half) * NANO_XQ_COLS : q8_1_bytes(NANO_XQ_COLS)));
        b->xtq = dalloc<int8_t>((size_t) capacity * NANO_XQ_COLS);
        b->xtd = dalloc<float>((size_t) capacity * NANO_XQ_COLS / 32);
        q8_twin(b->xq, (size_t) capacity * q8_1_bytes(NANO_XQ_COLS), b->xtq, b->xtd);
        b->sq = dalloc<uint8_t>((size_t) capacity * (needs_half(HC_HALF) ? sizeof(__half) * N : q8_1_bytes(N)));
        b->stq = dalloc<int8_t>((size_t) capacity * N);
        b->std_ = dalloc<float>((size_t) capacity * N / 32);
        q8_twin(b->sq, (size_t) capacity * q8_1_bytes(N), b->stq, b->std_);
        b->hq = dalloc<uint8_t>((size_t) capacity * (needs_half(FF_HALF) ? sizeof(__half) * hw : q8_1_bytes(hw)));
        b->htq = dalloc<int8_t>((size_t) capacity * hw);
        b->htd = dalloc<float>((size_t) capacity * hw / 32);
        q8_twin(b->hq, (size_t) capacity * q8_1_bytes(hw), b->htq, b->htd);
        for (const void* q : {(const void*) b->xq, (const void*) b->sq, (const void*) b->hq}) own([q] { q8_untwin(q); });
        b->gin = dalloc<float>((size_t) capacity * gdp_gin(w.ngh));
        const int nq = nano_split() ? nano::NQH : w.nq;
        if (nano_split()) {
            b->parts = dalloc<float>((size_t) NCARD * capacity * N);
            // GDP and attention use disjoint layers. Queries are dead by the time we quantize the result.
            if (gdp_gin(w.ngh) < nq * HD) throw std::runtime_error("nano: queries exceed GDP staging");
            b->attq = b->gin;
        }
        b->aq = nano_split() ? b->gin : dalloc<float>((size_t) capacity * nq * HD);
        b->akv = dalloc<float>((size_t) capacity * NANO_KV_ROWS);
        b->att = dalloc<float>((size_t) capacity * nq * HD);
        b->apart = dalloc<float>(nano_attn_part_floats());
        if (max_ctx > nano::IDX_TOP) {   // a row can see more positions than the MQA keeps: the indexer picks them
            b->ilq = dalloc<uint8_t>((size_t) capacity * q8_1_bytes(N));
            b->iq = dalloc<float>((size_t) capacity * nano::IDX_H * nano::IDX_D);
            b->iw = dalloc<float>((size_t) capacity * nano::IDX_H);
            // a prompt chunk's rows score in groups: as many windows' rows as 64 MiB holds at this context, up to a chunk
            b->iscore_w = max_ctx;
            b->iscore_rows = (int) std::clamp<size_t>(((size_t) 64 << 20) / sizeof(float) / (size_t) max_ctx / MAXT * MAXT, MAXT, capacity);
            b->iscore = dalloc<float>((size_t) b->iscore_rows * max_ctx);
            b->isel = dalloc<int>((size_t) capacity * nano::IDX_TOP);
        }
        b->lg = dalloc<float>((size_t) capacity * NEXP);
        b->topi = dalloc<int>((size_t) capacity * TOPK);
        if (w.ec.n_slots) b->cache_list = dalloc<int>(1 + (size_t) MAXT * TOPK);
        b->topw = dalloc<float>((size_t) capacity * TOPK);
        b->lat = dalloc<float>((size_t) capacity * LAT);
        b->latq = dalloc<uint8_t>((size_t) capacity * q8_1_bytes(LAT));
        b->eh_n = (size_t) capacity * TOPK * ffs;
        b->eh = dalloc<float>(b->eh_n);
        b->ehq = dalloc<uint8_t>((size_t) capacity * TOPK * q8_1_bytes(ffs));
        b->h = dalloc<float>((size_t) capacity * hw);
        b->lato = dalloc<float>((size_t) capacity * N);
        b->bo = dalloc<float>((size_t) capacity * NANO_BO);
        b->hfin = dalloc<float>((size_t) capacity * N);
        b->err = dalloc<unsigned>(1);
        b->pass_ev.resize(NL);
        for (cudaEvent_t& e : b->pass_ev) {
            ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        {   // zeroed flags: a wait passes on any flag at or past its number
            CardBuf::PfRing& r = b->pfr;
#ifdef FNX_RING_PRIORITY
            int low, high;
            ck(cudaDeviceGetStreamPriorityRange(&low, &high), "prompt priority range");
            if (high >= 0) throw std::runtime_error("compiled prompt ring requires a higher priority than the compute stream");
            ck(cudaStreamCreateWithPriority(&r.stream, cudaStreamNonBlocking, high), "priority prompt ring");
            own_stream(r.stream);
#else
            r.stream = b->st2;
#endif
            const size_t share = (size_t) (capacity + NCARD - 1) / NCARD * NANO_BO;
            r.send = dalloc<__half>(share);
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = dalloc<__half>(share);
                r.ag[k] = dalloc<__half>((size_t) capacity * NANO_BO);
            }
#ifdef FNX_INDEX_PEER
            r.flags = dalloc<unsigned>(2 * PF_RING_STEPS + EXCHANGE_FLAGS);
            index_peer_init(*b, ffs);
#else
            r.flags = dalloc<unsigned>(2 * PF_RING_STEPS);
#endif
        }
        b->ctl = dalloc<int>(2);
        b->pf_ctl = dalloc<int>(2 * (capacity / MAXT));
        b->gdp_prep = dalloc<float>((size_t) capacity * w.ngh * GDP_PREP);
        b->gdp_o = dalloc<float>((size_t) capacity * w.ngh * GV);
        b->grp.off = dalloc<int>(NEXP + 1);
        b->grp.list = dalloc<int>((size_t) capacity * TOPK);
        b->grp.part = dalloc<float>((size_t) capacity * TOPK * LAT);
        b->grp.jup = dalloc<BigJob>(NANO_JOBS);
        b->grp.jdn = dalloc<BigJob>(NANO_JOBS);
        b->grp.njobs = dalloc<int>(2);
        b->grp.x16 = dalloc<__half>((size_t) capacity * LAT);
        b->grp.h16 = dalloc<__half>((size_t) capacity * TOPK * ffs);
        b->xh_n = (size_t) capacity * std::max(N, hw);
        b->xh = dalloc<__half>(b->xh_n);
        b->wh_n = (size_t) 8 << 20;   // 16 MiB of f16: a slice of a matrix at a time
        b->wh = dalloc<__half>(b->wh_n);
        ckb(cublasCreate(&b->blas), "create");
        {
            cublasHandle_t hb = b->blas;
            own([hb] { cublasDestroy(hb); });
        }
        ckb(cublasSetMathMode(b->blas, CUBLAS_TENSOR_OP_MATH), "math mode");
        {   // its own workspace: the GEMMs allocate nothing as they run
            const size_t ws = (size_t) 8 << 20;
            ckb(cublasSetWorkspace(b->blas, dalloc<uint8_t>(ws), ws), "workspace");
        }
        b->r3.card = c;
        b->r3.in = dalloc<unsigned long long>(nr_in_words());
        b->r3.ag = dalloc<unsigned long long>(nr_ag_words());
        b->r3.err = b->err;
}

}  // namespace

#include "nano_replica.cuh"

Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) {
    if (max_ctx > m.ctx_train)
        throw std::runtime_error("nano: context " + std::to_string(max_ctx) + " is past the model's trained " + std::to_string(m.ctx_train));
    // settings of Qwen's engines that Nano's has nothing for: one given is a mistake, not a run of the default
    for (const char* k : {"FNX_RING_F32", "FNX_KV8", "FNX_ROPE_SCALE", "FNX_YARN_ORIG_CTX",
                          "FNX_ARENA", "FNX_ARENA_RESERVE_MIB", "FNX_ARENA_BASE_PAGES", "FNX_ARENA_CHURN", "FNX_HC1", "FNX_HC_BAR_WRAP",
                          "FNX_NO_TWIN", "FNX_RING_TAG_START", "FNX_PF_OVERLAP", "FNX_PF_PASS", "FNX_PF_STAGE_ROWS", "FNX_PF_STAGE_MIB",
                          "FNX_PF_RING_SM", "FNX_PF_ATT_PIECES", "FNX_PF_QSA_ROWS", "FNX_PF_ATTN_DEC", "FNX_PF_F16ACC", "FNX_PF_MOE_Q8",
                          "FNX_PF_DRAFT8", "FNX_ROUTE_TRACE", "FNX_PREFETCH_PROBE", "FNX_PF_SEQ_START", "FNX_QSA_DENSE",
                          "FNX_MTP_EXPERTS", "FNX_PF_GEMM_LOG", "FNX_PF_HC_CHECK", "FNX_PF_ROWS", "FNX_PF_GDN_CHECK",
                          "FNX_PF_GDN_CHUNK", "FNX_PF_SCORES", "FNX_PF_SCORE_MIB", "FNX_PF_SKIP", "FNX_PF_SKIP_CONFIRM", "FNX_PF_TIMING",
                          "FNX_PF_WINDOWS"})
        if (std::getenv(k)) throw std::runtime_error(std::string(k) + " is set, and Nano's engine has nothing it sets");
    hybrid_ = nano_hybrid();
    const bool mixed = env_flag("FNX_NANO_MIX");
    if (mixed) {
#ifdef FNX_FLIGHT_LAYERS
        static_assert(NL == FNX_FLIGHT_LAYERS);
        const auto windows = env_int("FNX_NANO_MIX_WINDOWS", 12);
        if (windows < 1 || windows >= (long) std::size(flight_masks))
            throw std::runtime_error("FNX_NANO_MIX_WINDOWS outside the compiled range");
        mix_windows_ = (int) windows;
#else
        throw std::runtime_error("FNX_NANO_MIX requires a three-card sm_70 Nano build");
#endif
    }
    if (mixed && (env_flag("FNX_ROUTE_COUNT") || env_flag("FNX_NANO_STAGES") || m.cards[0].ec.n_slots))
        throw std::runtime_error("concurrent Nano requires resident experts and no stage or route profiling");
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
    extra_pages_ = extra_pages;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[(size_t) c];
        CardBuf* b = new CardBuf();
        b->dev = w.dev;
        ck(cudaSetDevice(w.dev), "cudaSetDevice");
        for (int p = 0; p < NCARD; ++p)
            if (p != c) {
                const cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ck(e, "peer access");
                cudaGetLastError();
            }
        // With fewer prompt rows than cards a card can skip PACK and wait for its peer before its first kernel.
        // Lazy module loading there can wait for the stream whose peer we have yet to enqueue.
        cudaFuncAttributes attr;
        ck(cudaFuncGetAttributes(&attr, k_pfr_pack), "load prompt ring pack");
        ck(cudaFuncGetAttributes(&attr, k_pfr_add), "load prompt ring add");
        ck(cudaFuncGetAttributes(&attr, k_pfr_out), "load prompt ring output");
        alloc_rows(b, w, max_ctx, c, mixed);
        if (env_flag("FNX_NANO_DENSE_CACHE")) cache_dense(*b, w);
        b->head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
        b->best_v = dalloc<float>(MAXT);
        b->best_i = dalloc<int>(MAXT);
        b->am_keys = dalloc<unsigned long long>(MAXT);
        b->S.assign(NL, nullptr);
        b->chist.assign(NL, nullptr);
        b->snap.assign(NL, nullptr);
        b->hsnap.assign(NL, nullptr);
        const size_t snap_floats = (size_t) (MAXT - 1) * state_floats(w);
        int n_rec = 0;
        for (int l = 0; l < NL; ++l) n_rec += is_attn(l) ? 0 : 1;
        b->snap_block = dalloc<float>(snap_floats * n_rec);
        b->snap_block_bytes = snap_floats * n_rec * sizeof(float);
        for (int l = 0, k = 0; l < NL; ++l)
            if (!is_attn(l)) {
                b->S[l] = dalloc<float>(state_floats(w));
                b->chist[l] = dalloc<float>((size_t) 2 * 3 * w.conv_ch());
                b->snap[l] = b->snap_block + snap_floats * k++;
                b->hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            }
        cb_.push_back(b);
    }
    {   // every link carries a probe's stores before the ring's (src/peer_probe.hpp)
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[(size_t) c].dev);
        for (const std::string& line : peer_report(probe_peer_stores(devs), NCARD)) std::fprintf(stderr, "%s\n", line.c_str());
    }
#ifdef FNX_SHARED_ROWS
    if (env_flag("FNX_NANO_SHARED_ROWS")) {
        if (!env_flag("FNX_NANO_DENSE_CACHE") || !needs_half(HC_HALF) || !needs_half(FF_HALF) || !needs_half(RING_HALF))
            throw std::runtime_error("shared rows need dense cache and half staging");
        for (const CardW& w : m.cards)
            if (TOPK * (w.ff1 - w.ff0) < NCARD * NANO_BO || TOPK * LAT < N)
                throw std::runtime_error("shared rows: insufficient expert scratch");
        copy_shared_weights(m, cb_);
    }
#else
    if (env_flag("FNX_NANO_SHARED_ROWS")) throw std::runtime_error("shared rows need a compiled row graph");
#endif
    // A mixed pass uses two prompt sets. Otherwise its first half borrows the window buffers.
    for (int k = mixed ? 0 : 1; k < 2; ++k) for (int c = 0; c < NCARD; ++c) {
        CardBuf* t = new CardBuf();
        own([t] { delete t; });   // after alloc_rows' own releases (they run in reverse)
        t->dev = m.cards[(size_t) c].dev;
        ck(cudaSetDevice(t->dev), "cudaSetDevice");
        alloc_rows(t, m.cards[(size_t) c], max_ctx, c);
        t->dense = cb_[c]->dense;
        for (int j = 0; j < 2; ++j) t->shared_up[j] = cb_[c]->shared_up[j];
        (k ? cbh_ : cbp_).push_back(t);
    }
    if (env_flag("FNX_ROUTE_COUNT")) {   // card 0's picks, both sets' (a pass's second chunk counts on its twin)
        ck(cudaSetDevice(cb_[0]->dev), "cudaSetDevice");
        unsigned* rc = dalloc<unsigned>((size_t) 2 * NL * NEXP);
        ck(cudaMemset(rc, 0, (size_t) 2 * NL * NEXP * sizeof(unsigned)), "route counts");
        cb_[0]->route_cnt = cbh_[0]->route_cnt = rc;
    }
    for (int c = 0; c < NCARD; ++c)
        for (auto* set : {&cb_, &cbh_, &cbp_}) {
            if (set->empty()) continue;
            CardBuf& b = *(*set)[c];
            const CardBuf& n = *(*set)[(c + 1) % NCARD];
            b.r3.next_in = n.r3.in;
            b.r3.next_ag = n.r3.ag;
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) b.pfr.nin[h][k] = n.pfr.in[h][k];
                b.pfr.nag[k] = n.pfr.ag[k];
            }
            b.pfr.nflags = n.pfr.flags;
            b.pfr.next_dev = n.dev;
            b.pfr.plan = pf_ring_plan(NCARD, c);
        }
    prefill_alloc();
    nano_stages_alloc();
    // the K/V pool: as many pages as every card's free VRAM holds beside FNX_KV_RESERVE_MIB (default 1024), at least the
    // whole context and the extra lanes' blocks. A page: NANO_PP positions of the eight MQA blocks and the draft block,
    // K, V and the indexer's key, f16 (11520 bytes per position per card; 6400 on two and 3840 on three with split pages)
    const long long reserve_mib = env_int("FNX_KV_RESERVE_MIB", 1024);
    if (reserve_mib < 0) throw std::runtime_error("FNX_KV_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
    const size_t page_bytes = nano_page() * sizeof(__half);
    const int ctx_pages = max_ctx / NANO_PP + 2;
    int n_pages = INT32_MAX;
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(m.cards[(size_t) c].dev), "cudaSetDevice");
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        const size_t reserve = (size_t) reserve_mib << 20;
        const int fit = fr > reserve ? (int) std::min<size_t>((fr - reserve) / page_bytes, INT32_MAX) : 0;
        if (fit < ctx_pages + extra_pages)
            throw std::runtime_error("nano: card " + std::to_string(c) + " has " + std::to_string(fr >> 20) + " MiB free: " +
                                     std::to_string(ctx_pages + extra_pages) + " K/V pages (" + std::to_string(max_ctx) + " positions and " +
                                     std::to_string(std::max(lanes, 1) - 1) + " more lanes' states) and " + std::to_string(reserve_mib) +
                                     " MiB in reserve (FNX_KV_RESERVE_MIB) do not fit");
        n_pages = std::min(n_pages, fit);
    }
    if (std::getenv("FNX_KV_PAGES")) {
        const long long want = env_int("FNX_KV_PAGES", 0);
        if (want < ctx_pages + extra_pages || want > n_pages)
            throw std::runtime_error("FNX_KV_PAGES: want " + std::to_string(ctx_pages + extra_pages) + " to " + std::to_string(n_pages));
        n_pages = (int) want;
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        b->n_pages = n_pages;
        b->pool = dalloc<__half>((size_t) n_pages * nano_page());
        b->pt = dalloc<int>((size_t) n_pages);
        LaneDev L;
        L.pt = b->pt;
        if (hybrid_) for (auto& pt : L.replica) pt = dalloc<int>(n_pages);
        L.S = b->S;
        L.chist = b->chist;
        L.ctl = dalloc<int>(2);
        b->lanes.push_back(L);
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        std::fprintf(stderr, "nano: card %d: %d K/V pages (%d positions), %zu MiB free after them\n", c, n_pages, n_pages * NANO_PP, fr >> 20);
    }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaDeviceSynchronize(), "init sync");
    }
    lanes_.emplace_back();
    for (int i = n_pages; i-- > 0;) free_pages_.push_back(i);   // taken from the back: low pages first
}

// the ring words' 16-bit tags (s27_ring3.cuh) wrap every 256 tags: every card idle, every buffer zeroed each time the
// tags cross a multiple of 128, so no word left in a slot is 256 tags old
void Engine::clear_rings() {
    // Each window joins st2 into st. Fence every peer before clearing any
    // receive slot, then every clear before reuse. The prompt owns a separate ring.
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cbp_.empty() ? cudaDeviceSynchronize() : cudaStreamSynchronize(b->st), "ring clear sync");
    }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemsetAsync(b->r3.in, 0, nr_in_words() * 8, b->st), "ring clear");
        ck(cudaMemsetAsync(b->r3.ag, 0, nr_ag_words() * 8, b->st), "ring clear");
    }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cbp_.empty() ? cudaDeviceSynchronize() : cudaStreamSynchronize(b->st), "ring clear sync");
    }
}

void Engine::tags_room(unsigned n) {
    if (tag_max_ + n + 1u >= TAG_END) {
        clear_rings();
        std::fprintf(stderr, "nano: ring tags reached %u: tags start again\n", tag_max_);
        tag_max_ = 1;
        return;
    }
    if ((tag_max_ + n) / 128u != tag_max_ / 128u) clear_rings();
}

// no expert arena: the pool's pages are its own
void Engine::arena_reclaim(double) {}
void Engine::arena_churn() {}
std::vector<int> Engine::arena_lent() const { return {}; }

void Engine::ensure_pages(int n_pos) { ensure_pages_of(cur_, n_pos); }

void Engine::ensure_pages_of(int lane, int n_pos) {
    LaneHost& L = lanes_[(size_t) lane];
    const int need = n_pos / NANO_PP + 1;
    if (need > cb_[0]->n_pages) throw Refused("context full: " + std::to_string(n_pos) + " positions");
    const size_t had = L.pages.size();
    if (need > (int) (had + free_pages_.size())) drop_replica();
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_pool_short && !in_pool_short_ && pending_.empty()) {
        const int was = cur_;
        in_pool_short_ = true;
        try {
            on_pool_short(lane, short_by);
        } catch (...) {
            in_pool_short_ = false;
            throw;
        }
        in_pool_short_ = false;
        if (cur_ != was) throw std::runtime_error("on_pool_short left lane " + std::to_string(cur_) + " current, not " + std::to_string(was));
    }
    if (need - (int) had > (int) free_pages_.size())
        throw Refused("the K/V pool is full (" + std::to_string(n_pos) + " positions on this lane, " + std::to_string(need - (int) had) +
                      " more pages wanted, " + std::to_string(free_pages_.size()) + " free)");
    while ((int) L.pages.size() < need) {
        L.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    if (L.pages.size() == had) return;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemcpy(b->lanes[(size_t) lane].pt + had, L.pages.data() + had, (L.pages.size() - had) * sizeof(int), cudaMemcpyHostToDevice),
           "page table");
    }
}

// no routed-expert tallies yet
std::vector<unsigned long long> Engine::probe_counts() const { return {}; }
std::vector<unsigned> Engine::route_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.route_cnt) return {};
    std::vector<unsigned> v((size_t) 2 * NL * NEXP);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.route_cnt, v.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "route counts");
    return v;
}
std::vector<unsigned> Engine::route_trace(size_t) const { return {}; }

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const {
    std::vector<int> k = lanes;
    k.push_back(nano_idx_stage(pos_));
    return k;
}

// a lane's states on each card, carved from a run of pool pages: GDP states, conv histories (two halves)
int Engine::lane_block_pages() const {
    int n = 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[(size_t) c];
        size_t bytes = 256 * 64;   // alignment
        for (int l = 0; l < NL; ++l)
            if (!is_attn(l)) bytes += state_floats(w) * 4 + (size_t) 2 * 3 * w.conv_ch() * 4 + 512;
        const size_t page = nano_page() * sizeof(__half);
        n = std::max(n, (int) ((bytes + page - 1) / page));
    }
    return n;
}

int Engine::add_lane() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
    drop_replica();
    const int n = lane_block_pages();
    std::vector<int> fr(free_pages_);
    std::sort(fr.begin(), fr.end());
    int start = -1;
    for (int i = (int) fr.size() - n; i >= 0; --i)
        if (fr[(size_t) i + n - 1] - fr[(size_t) i] == n - 1) {
            start = fr[(size_t) i];
            break;
        }
    if (start < 0) throw std::runtime_error("add_lane: no run of " + std::to_string(n) + " free pages in the K/V pool");
    free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int p) { return p >= start && p < start + n; }),
                      free_pages_.end());
    LaneHost h;
    h.block0 = start;
    h.block_n = n;
    lanes_.push_back(h);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[(size_t) c];
        ck(cudaSetDevice(b.dev), "set");
        char* at = (char*) (b.pool + (size_t) start * nano_page());
        ck(cudaMemset(at, 0, (size_t) n * nano_page() * sizeof(__half)), "lane block");
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
        if (hybrid_) for (auto& pt : L.replica) pt = dalloc<int>(b.n_pages);
        L.S.assign(NL, nullptr);
        L.chist.assign(NL, nullptr);
        for (int l = 0; l < NL; ++l)
            if (!is_attn(l)) {
                L.S[l] = (float*) take(state_floats(w) * 4);
                L.chist[l] = (float*) take((size_t) 2 * 3 * w.conv_ch() * 4);
            }
        L.ctl = dalloc<int>(2);
        b.lanes.push_back(L);
    }
    return (int) lanes_.size() - 1;
}

// no n-gram table to read ahead
void Engine::ngram_prefetch(const std::vector<int>&) const {}

// no PLE rows: ple must be null
void Engine::embed_rows(int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) const {
    if (ple) throw std::runtime_error("nano: embed_rows takes no PLE rows");
    for (int t = 0; t < T; ++t) embed_token(tok_at_cell(p0 + t), p0 + t, emb + (size_t) t * N);
}

void Engine::embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char*) {
    embed_rows(p0, k, tok_at, h_.R0 + (size_t) r * N, nullptr);
}

void Engine::rows_upload(CardBuf& b, int T) { ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "R0"); }

// no n-gram table: verify never takes the late path
bool Engine::ngram_late() const { return false; }
bool Engine::ngram_reads_ahead() const { return false; }
void Engine::embed_tokens_into(int, int, int, const std::function<int(int)>&) { throw std::runtime_error("nano: embed_tokens_into (no n-gram table)"); }
void Engine::rows_upload_tokens(CardBuf&, int) { throw std::runtime_error("nano: rows_upload_tokens (no n-gram table)"); }
void Engine::ngram_rows_late(int, int, const std::function<int(int)>&, unsigned) { throw std::runtime_error("nano: ngram_rows_late (no n-gram table)"); }

// a sequence's device state on one card, in a fixed order: (pointer, bytes) pieces
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages) {
    std::vector<std::pair<char*, size_t>> v;
    for (int l = 0; l < NL; ++l)
        if (!is_attn(l)) {
            v.emplace_back((char*) b.S[l], state_floats(w) * sizeof(float));
            v.emplace_back((char*) (b.chist[l] + (size_t) hist_half * 3 * w.conv_ch()), (size_t) 3 * w.conv_ch() * sizeof(float));
        }
    if (kv)   // the pages holding positions 0 .. pos (every MQA block's K/V and indexer keys, the draft block's too)
        for (int i = 0; i <= pos / NANO_PP && i < (int) pages.size(); ++i)
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * nano_page()), nano_page() * sizeof(__half));
    return v;
}

// the blocks of a window of T rows (one sequence's, or a batched window's from lanes: b.lane_rows[T], with the GDP core
// in gdn), then the head: the streams' last write and the head's read (into hfin, the draft block's source), this card's
// vocabulary, its argmax. Each block: the write its last part left pending, then its reads, its mixer's partial and
// (MoE) its routed latent's, one sum; then (with an FFN) the mixer's write, the FFN's read, the latent through
// latent_up, the shared expert's or the dense FFN's partial, a second sum
void Engine::enqueue_layers(int T, bool lanes, const GdnFn& gdn, bool dumps) { nano_layers(T, 0, lanes, gdn, dumps, true); }

// FNX_NANO_STAGE_MIB (unset: the widest layer's non-resident experts; 0 off; N: at most N MiB) and FNX_NANO_STAGE_BUFS
// (2 to 4: 3 with the auto size, else 2): D VRAM stages a card for each prompt pass's non-resident experts, copied on a
// stream of their own D-1 layers ahead while the layer before computes. The pointer tables map resident experts to
// their ExpertCache slot and the rest to the stage (or their mapped host copy past the cap); decode's ExpertCache stays
// untouched. Layer l stages into buffer l % D, so the auto size gives each buffer its residue's widest layer (their sum
// is well under D times the global widest, which only one residue's buffers ever need). The auto size and any
// FNX_NANO_STAGE_BUFS are clamped to the VRAM beside the K/V pool's floor using their actual per-card total.
void Engine::nano_stages_alloc() {
    stage_dirty_ = true;
    stage_sel_ = false;
    stage_prep_sel_ = false;
    stage_.resize(NCARD);
#if defined(FNX_GRAPH)
    // the compiled row graph keeps its own expert path; stages stay off there
    return;
#else
    if (!m_.cards[0].ec.n_slots || m_.resident.empty()) return;
    const char* mib_s = std::getenv("FNX_NANO_STAGE_MIB");
    const long long stage_mib = mib_s ? env_int("FNX_NANO_STAGE_MIB", 0) : -1;
    if (mib_s && stage_mib < 0) throw std::runtime_error("FNX_NANO_STAGE_MIB: want MiB >= 0, got " + std::to_string(stage_mib));
    const char* bufs_s = std::getenv("FNX_NANO_STAGE_BUFS");
    const long long bufs_env = bufs_s ? env_int("FNX_NANO_STAGE_BUFS", 0) : 0;
    if (bufs_s && (bufs_env < 2 || bufs_env > 4))
        throw std::runtime_error("FNX_NANO_STAGE_BUFS: want 2 to 4, got " + std::to_string(bufs_env));
    // FNX_NANO_STAGE_SELECTIVE (default 0): a prompt layer stages only the non-resident experts its chunks' picks
    // name instead of every cold expert; the two-card prompt path, three cards fall back to the bulk staging
    const long long sel_env = env_int("FNX_NANO_STAGE_SELECTIVE", 0);
    if (sel_env != 0 && sel_env != 1)
        throw std::runtime_error("FNX_NANO_STAGE_SELECTIVE: want 0 or 1, got " + std::to_string(sel_env));
    stage_sel_ = sel_env == 1 && NCARD == 2;
    const long long reserve_mib = env_int("FNX_KV_RESERVE_MIB", 1024);
    const size_t page_bytes = nano_page() * sizeof(__half);
    const size_t kv_floor_pages = (size_t) (max_ctx_ / NANO_PP + 2 + extra_pages_);
    size_t most[NCARD]{}, spare[NCARD]{};
    size_t lbytes[NCARD][NL]{};
    size_t widest = 0, spare_min = ~(size_t) 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[(size_t) c];
        for (int l = 0; l < NL; ++l) {
            if (!nano_moe(l) || !w.L[(size_t) l].e_up_stride) continue;
            size_t n = 0;
            for (int e = 0; e < NEXP; ++e) n += m_.resident[(size_t) l][(size_t) e] ? 0 : 1;
            lbytes[c][l] = n * (w.L[(size_t) l].e_up_stride + w.L[(size_t) l].e_dn_stride);
            most[c] = std::max(most[c], lbytes[c][l]);
        }
        ck(cudaSetDevice(w.dev), "set");
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        const size_t floor_bytes = (reserve_mib > 0 ? (size_t) reserve_mib << 20 : 0) + kv_floor_pages * page_bytes;
        spare[c] = fr > floor_bytes ? fr - floor_bytes : 0;
        widest = std::max(widest, most[c]);
        spare_min = std::min(spare_min, spare[c]);
    }
    if (!widest) return;
    size_t cap = mib_s ? std::min(widest, (size_t) stage_mib << 20) : widest;
    if (!cap) return;
    int nbuf = (int) (bufs_s ? bufs_env : (mib_s ? 2 : 3));
    size_t slot[NCARD][4]{};
    // the buffers' bytes for nbuf buffers capped at cap each, and the worst card's total of them
    auto lay = [&](int nb, size_t cb) {
        size_t worst = 0;
        for (int c = 0; c < NCARD; ++c) {
            size_t total = 0;
            for (int k = 0; k < nb; ++k) {
                size_t m = 0;
                for (int l = k; l < NL; l += nb) m = std::max(m, lbytes[c][l]);
                slot[c][k] = std::min(m, cb);
                total += slot[c][k];
            }
            for (int k = nb; k < 4; ++k) slot[c][k] = 0;
            worst = std::max(worst, total);
        }
        return worst;
    };
    size_t need = 0;
    if (bufs_s || !mib_s) {   // never push the K/V pool under its floor: drop buffers first, then shrink the auto stage
        for (;;) {
            need = lay(nbuf, cap);
            if (nbuf <= 2 || need <= spare_min) break;
            --nbuf;
        }
        if (!mib_s && need > spare_min) {   // the largest uniform cap beside the floor, at the buffers kept above
            size_t lo = 0, hi = cap;
            while (lo < hi) {
                const size_t mid = lo + (hi - lo + 1) / 2;
                if (lay(nbuf, mid) <= spare_min) lo = mid;
                else hi = mid - 1;
            }
            cap = lo;
            need = lay(nbuf, cap);
        }
        if (cap < ((size_t) 8 << 20)) return;
    } else {
        need = lay(nbuf, cap);
    }
    (void) need;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[(size_t) c];
        size_t total = 0;
        for (int k = 0; k < nbuf; ++k) total += slot[c][k];
        if (!total) continue;
        ck(cudaSetDevice(w.dev), "set");
        NanoStage& st = stage_[c];
        st.nbuf = nbuf;
        for (int k = 0; k < nbuf; ++k) {
            st.buf_bytes[k] = slot[c][k];
            if (slot[c][k]) st.buf[k] = dalloc<char>(slot[c][k]);
        }
        ck(cudaStreamCreateWithFlags(&st.cs, cudaStreamNonBlocking), "stage stream");
        own_stream(st.cs);
        for (int k = 0; k < nbuf; ++k)
            for (cudaEvent_t* e : {&st.ev_ready[k], &st.ev_ready_dn[k], &st.ev_done[k]}) {
                ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "stage event");
                own_event(*e);
            }
        for (int l = 0; l < NL; ++l)
            for (int k = 0; k < 2; ++k) {
                ck(cudaEventCreateWithFlags(&st.ev_use[l][k], cudaEventDisableTiming), "stage event");
                own_event(st.ev_use[l][k]);
            }
        if (stage_sel_ && c == 0)
            for (int k = 0; k < 2; ++k) {
                ck(cudaEventCreateWithFlags(&st.ev_route[k], cudaEventDisableTiming), "stage event");
                own_event(st.ev_route[k]);
                st.pick_mask[k] = dalloc<unsigned>((size_t) (NEXP + 31) / 32);
            }
        st.ep_gu = dalloc<const char*>((size_t) NL * NEXP);
        st.ep_dn = dalloc<const char*>((size_t) NL * NEXP);
        st.ep_hgu = halloc<const char*>((size_t) NL * NEXP);
        st.ep_hdn = halloc<const char*>((size_t) NL * NEXP);
        st.slot_h = halloc<int>((size_t) NL * NEXP);
        st.copies.resize(NL);
        st.copies_dn.resize(NL);
        std::fprintf(stderr, "nano: card %d: expert stages %zu MiB in %d (", w.dev, total >> 20, nbuf);
        for (int k = 0; k < nbuf; ++k)
            std::fprintf(stderr, "%s%zu", k ? ", " : "", slot[c][k] >> 20);
        std::fprintf(stderr, " MiB; widest layer %zu MiB of non-resident experts)%s\n", most[c] >> 20,
                     stage_sel_ ? ", selective by the layer's picks" : "");
    }
#endif
}

// The stages' tables and copy lists follow ExpertCache's slots: a window (prepare_experts with a layer) is the only
// thing that plans them, and it marks stage_dirty_, so a prompt's later passes skip the snapshot (a stream sync), the
// host rebuild and the table's copy entirely. Each layer's copies are listed per matrix (all gate|up runs in copies,
// all down runs in copies_dn): consecutive staged experts merge into one DMA instead of alternating between the two
// matrices, and the two matrices get separate ready events so gate|up can be consumed before down has arrived.
// Selective staging leaves each layer's copy lists and table to nano_stage_filter (once the layer's router has run);
// switching between the selective and bulk plans rebuilds the lists even when the slots have not changed.
void Engine::nano_stage_prepare(bool sel) {
    if (!stage_dirty_ && stage_prep_sel_ == sel) return;
    for (int c = 0; c < NCARD; ++c) {
        NanoStage& st = stage_[c];
        if (!st.active()) continue;
        const CardW& w = m_.cards[(size_t) c];
        const ExpertCache& ec = w.ec;
        ck(cudaSetDevice(w.dev), "set");
        ck(cudaMemcpyAsync(st.slot_h, ec.slot_of, (size_t) NL * NEXP * sizeof(int), cudaMemcpyDeviceToHost, cb_[c]->st), "stage slots");
        ck(cudaStreamSynchronize(cb_[c]->st), "stage slots");
        for (int l = 0; l < NL; ++l) {
            std::vector<NanoStageCopy>& cp = st.copies[l];
            std::vector<NanoStageCopy>& cpd = st.copies_dn[l];
            cp.clear();
            cpd.clear();
            if (!nano_moe(l)) continue;
            const LayerW& L = w.L[(size_t) l];
            const size_t gs = L.e_up_stride, ds = L.e_dn_stride;
            int n_ram = 0;
            for (int e = 0; e < NEXP; ++e) n_ram += st.slot_h[(size_t) l * NEXP + e] < 0 ? 1 : 0;
            const size_t sb = st.buf_bytes[l % st.nbuf];
            // selective staging fills a layer's copies and table as its picks are known (nano_stage_filter)
            const int fit = sel ? 0 : std::min(n_ram, sb >= gs + ds ? (int) (sb / (gs + ds)) : 0);
            char* gu_at = st.buf[l % st.nbuf];
            char* dn_at = fit ? gu_at + (size_t) fit * gs : nullptr;
            auto add = [&](std::vector<NanoStageCopy>& v, const char* src, char* dst, size_t n) {
                if (!v.empty() && v.back().src + v.back().n == src && v.back().dst + v.back().n == dst) v.back().n += n;
                else v.push_back({src, dst, n});
            };
            const int* ord = (int) m_.host_order.size() == NL && (int) m_.host_order[(size_t) l].size() == NEXP
                                 ? m_.host_order[(size_t) l].data() : nullptr;
            const auto e_at = [&](int p) { return ord ? ord[p] : p; };
            int k = 0;
            for (int p = 0; p < NEXP; ++p) {
                const size_t i = (size_t) l * NEXP + (size_t) e_at(p);
                const int s = st.slot_h[i];
                if (s >= 0) {
                    const int q = ec.pool_of[l];
                    const char* at = ec.pool[q] + (size_t) (s - ec.s0[q]) * ec.slot_bytes[q];
                    st.ep_hgu[i] = at;
                    st.ep_hdn[i] = at + ec.dn_off[q];
                } else if (k < fit) {
                    st.ep_hgu[i] = gu_at + (size_t) k * gs;
                    st.ep_hdn[i] = dn_at + (size_t) k * ds;
                    ++k;
                } else {
                    st.ep_hgu[i] = w.ec_host_gu[i];
                    st.ep_hdn[i] = w.ec_host_dn[i];
                }
            }
            k = 0;
            for (int p = 0; p < NEXP; ++p) {
                const size_t i = (size_t) l * NEXP + (size_t) e_at(p);
                if (st.slot_h[i] < 0 && k < fit) add(cp, w.ec_host_gu[i], gu_at + (size_t) k++ * gs, gs);
            }
            k = 0;
            for (int p = 0; p < NEXP; ++p) {
                const size_t i = (size_t) l * NEXP + (size_t) e_at(p);
                if (st.slot_h[i] < 0 && k < fit) add(cpd, w.ec_host_dn[i], dn_at + (size_t) k++ * ds, ds);
            }
        }
        if (!sel) {   // selective uploads each layer's table with that layer's copies
            ck(cudaMemcpyAsync(st.ep_gu, st.ep_hgu, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, st.cs), "stage tables");
            ck(cudaMemcpyAsync(st.ep_dn, st.ep_hdn, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice, st.cs), "stage tables");
        }
    }
    stage_dirty_ = false;
    stage_prep_sel_ = sel;
}

void Engine::nano_stage_in(int l) {
    if (l < 0 || l >= NL) return;
    for (int c = 0; c < NCARD; ++c) {
        NanoStage& st = stage_[c];
        if (!st.active()) continue;
        ck(cudaSetDevice(m_.cards[(size_t) c].dev), "set");
        ck(cudaStreamWaitEvent(st.cs, st.ev_done[l % st.nbuf], 0), "stage wait");
        if (nano_moe(l))
            for (const NanoStageCopy& cp : st.copies[l])
                ck(cudaMemcpyAsync(cp.dst, cp.src, cp.n, cudaMemcpyDefault, st.cs), "stage up copy");
        ck(cudaEventRecord(st.ev_ready[l % st.nbuf], st.cs), "stage up ready");
        if (nano_moe(l))
            for (const NanoStageCopy& cp : st.copies_dn[l])
                ck(cudaMemcpyAsync(cp.dst, cp.src, cp.n, cudaMemcpyDefault, st.cs), "stage down copy");
        ck(cudaEventRecord(st.ev_ready_dn[l % st.nbuf], st.cs), "stage down ready");
    }
}

// selective staging: once layer l's router has named the experts its chunks pick (card 0's pick masks), copy only
// this card's non-resident experts among them into the layer's stage buffer, point the layer's device table at those
// copies and leave the rest on their mapped host copies; the pass's two chunks share the copies of their picks' union,
// as the bulk path shares copies of every cold expert. The host blocks for the router events here, so the mixers
// already enqueued after them run while the copies are issued and served; gate|up and down each ready the layer's
// device table slice before their ready event.
void Engine::nano_stage_filter(int l, int TA, int TB) {
    constexpr int W = (NEXP + 31) / 32;
    NanoStage& s0 = stage_[0];
    ck(cudaSetDevice(m_.cards[0].dev), "set");
    unsigned mask[2][W] = {};
    if (TA > MAXT) {
        ck(cudaEventSynchronize(s0.ev_route[0]), "route wait");
        ck(cudaMemcpy(mask[0], s0.pick_mask[0], (size_t) W * sizeof(unsigned), cudaMemcpyDeviceToHost), "pick mask");
    }
    if (TB > MAXT) {
        ck(cudaEventSynchronize(s0.ev_route[1]), "route wait");
        ck(cudaMemcpy(mask[1], s0.pick_mask[1], (size_t) W * sizeof(unsigned), cudaMemcpyDeviceToHost), "pick mask");
    }
    bool picked[NEXP];
    for (int e = 0; e < NEXP; ++e) {
        const unsigned bit = 1u << (e & 31);
        picked[e] = ((TA > MAXT && (mask[0][e >> 5] & bit)) || (TB > MAXT && (mask[1][e >> 5] & bit))) != 0;
    }
    for (int c = 0; c < NCARD; ++c) {
        NanoStage& st = stage_[(size_t) c];
        if (!st.active()) continue;
        const CardW& w = m_.cards[(size_t) c];
        const LayerW& L = w.L[(size_t) l];
        const size_t gs = L.e_up_stride, ds = L.e_dn_stride;
        int n_ram = 0;
        for (int e = 0; e < NEXP; ++e) n_ram += st.slot_h[(size_t) l * NEXP + (size_t) e] < 0 ? 1 : 0;
        const size_t sb = st.buf_bytes[l % st.nbuf];
        const int fit = std::min(n_ram, sb >= gs + ds ? (int) (sb / (gs + ds)) : 0);
        char* gu_at = st.buf[l % st.nbuf];
        char* dn_at = fit ? gu_at + (size_t) fit * gs : nullptr;
        const int* ord = (int) m_.host_order.size() == NL && (int) m_.host_order[(size_t) l].size() == NEXP
                             ? m_.host_order[(size_t) l].data() : nullptr;
        int chosen[NEXP];
        int nc = 0;
        for (int p = 0; p < NEXP; ++p) {
            const int e = ord ? ord[p] : p;
            const size_t i = (size_t) l * NEXP + (size_t) e;
            if (st.slot_h[i] >= 0) continue;   // in an ExpertCache slot: its prepared pointer stays
            if (picked[e] && nc < fit) {
                st.ep_hgu[i] = gu_at + (size_t) nc * gs;
                st.ep_hdn[i] = dn_at + (size_t) nc * ds;
                chosen[nc++] = e;
            } else {
                st.ep_hgu[i] = w.ec_host_gu[i];
                st.ep_hdn[i] = w.ec_host_dn[i];
            }
        }
        std::vector<NanoStageCopy>& cp = st.copies[(size_t) l];
        std::vector<NanoStageCopy>& cpd = st.copies_dn[(size_t) l];
        cp.clear();
        cpd.clear();
        auto runs = [&](std::vector<NanoStageCopy>& v, const std::vector<const char*>& host, char* base, size_t stride) {
            const char* src = nullptr;
            char* dst = nullptr;
            size_t n = 0;
            for (int j = 0; j < nc; ++j) {
                const size_t i = (size_t) l * NEXP + (size_t) chosen[j];
                const char* hs = host[i];
                char* hd = base + (size_t) j * stride;
                if (src && src + n == hs && dst + n == hd) {
                    n += stride;
                } else {
                    if (n) v.push_back({src, dst, n});
                    src = hs;
                    dst = hd;
                    n = stride;
                }
            }
            if (n) v.push_back({src, dst, n});
        };
        runs(cp, w.ec_host_gu, gu_at, gs);
        runs(cpd, w.ec_host_dn, dn_at, ds);
        ck(cudaSetDevice(w.dev), "set");
        ck(cudaStreamWaitEvent(st.cs, st.ev_done[l % st.nbuf], 0), "stage wait");
        for (const NanoStageCopy& e : cp) ck(cudaMemcpyAsync(e.dst, e.src, e.n, cudaMemcpyDefault, st.cs), "stage up copy");
        ck(cudaMemcpyAsync(st.ep_gu + (size_t) l * NEXP, st.ep_hgu + (size_t) l * NEXP, (size_t) NEXP * sizeof(const char*),
                           cudaMemcpyHostToDevice, st.cs), "stage up table");
        ck(cudaEventRecord(st.ev_ready[l % st.nbuf], st.cs), "stage up ready");
        for (const NanoStageCopy& e : cpd) ck(cudaMemcpyAsync(e.dst, e.src, e.n, cudaMemcpyDefault, st.cs), "stage down copy");
        ck(cudaMemcpyAsync(st.ep_dn + (size_t) l * NEXP, st.ep_hdn + (size_t) l * NEXP, (size_t) NEXP * sizeof(const char*),
                           cudaMemcpyHostToDevice, st.cs), "stage down table");
        ck(cudaEventRecord(st.ev_ready_dn[l % st.nbuf], st.cs), "stage down ready");
    }
}

// the layers over T rows (up to NANO_PFR: a prompt chunk, one lane), and with head the head's argmax; without, only its
// read (b.hfin, the draft block's source)
// Without the head: a prompt chunk, its sums on the copy engines. TB > 0: a prompt pass of two chunks, TA rows on cb_
// and TB on the twins (cbh_), enqueued step by step in turn, each set summing over its own ring: one chunk's sum
// crosses the cards while the other computes. On each card the second chunk's mixer of a layer follows the first's
// (pass_ev: it reads the state, history and K/V that one leaves).
void Engine::nano_layers(int TA, int TB, bool lanes, const GdnFn& gdn, bool dumps, bool head) {
    if (TA < 1 || TA > (lanes ? MAXT : NANO_PFR) || (head && TA > MAXT) || TB < 0 || TB > NANO_PFR || (TB && (lanes || head || dumps)))
        throw std::runtime_error("nano_layers: " + std::to_string(TA) + (TB ? " + " + std::to_string(TB) : std::string()) + " rows" +
                                 (head ? " with the head" : ""));
    const float eps = m_.eps;
    auto& primary = !head && !cbp_.empty() ? cbp_ : cb_;
    const int nk = TB ? 2 : 1;
    int call = 0, T = TA, half = -1;
    // stage marks: the pass's last chunk's (one chunk's marks a stage list)
    auto mk = [&](int c) { return half == 0 ? -1 : c; };
    auto each = [&](auto&& f) {
        for (int k = 0; k < nk; ++k) {
            T = k ? TB : TA;
            half = nk == 1 ? -1 : k;
            std::vector<CardBuf*>& set = k ? cbh_ : primary;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(set[c]->dev), "set");
                f(c, *set[c], m_.cards[(size_t) c]);
            }
        }
        T = TA;
        half = -1;
    };
    // a window's sums: the kernel ring (no host, within a graph); a prompt chunk's: the copy engines', which leaves the
    // SMs to the other chunk's compute
    // A remote PASS into set s requires this card's contribution to that very sum.
    // Consume a gathered N before reusing its set. A LAT sum may run beside the read.
    const __half* gathered[2][NCARD]{};
    auto take = [&](int c) {
        auto& slot = gathered[half == 1][c];
        const auto* value = slot;
        slot = nullptr;
        return value;
    };
    auto ring = [&](int c, CardBuf& b, int width, int offset = 0, bool overlap = false) {
        if (head) {
            sum_cards(b, width, T, b.ctl, call);
            return;
        }
        if (b.pfr.seq == UINT32_MAX) throw std::runtime_error("nano_layers: the prompt ring's sequence numbers ran out");
        // Even a synchronous sum can otherwise leave its add queued behind
        // unrelated work from the other prompt chunk.
#if FNX_RING_PRIORITY == 2
        constexpr bool separate = true;
#else
        const bool separate = overlap;
#endif
        const auto stream = separate ? b.pfr.stream : b.st;
        if (separate) {
            ck(cudaEventRecord(b.fork, b.st), "ring producer");
            ck(cudaStreamWaitEvent(stream, b.fork, 0), "ring start");
        }
        auto& slot = gathered[half == 1][c];
        const auto* next = b.pfr.ag[(b.pfr.seq + 1u) & 1u];
        if (slot && (slot == next || offset == 0)) throw std::logic_error("prompt ring: unread residual");
        const bool keep = !dumps && offset == 0 && width == N && stage_enabled(RING_HALF, T);
        if (keep) slot = next;
        pf_ring_run(b.pfr, b.dev, c, b.bo + offset, T, ++b.pfr.seq, b.err, stream, width, NANO_BO, keep);
        if (separate) {
            ck(cudaEventRecord(b.join, stream), "ring done");
            if (!overlap) ck(cudaStreamWaitEvent(b.st, b.join, 0), "synchronous ring");
        }
        ck(cudaGetLastError(), "prompt ring");
    };
    auto finish_ring = [](CardBuf& b) { ck(cudaStreamWaitEvent(b.st, b.join, 0), "ring consumer"); };
    auto dd = [&](const std::string& name, int layer, const float* p, int n) {
        if (dumps) dump_dev(name, layer, p, T, n);
    };
    auto rows_of = [&](CardBuf& b) {
        if (!lanes) return LaneRows{};   // a prompt chunk can exceed the lane table's MAXT rows
        const int* const* lr = b.lane_rows[(size_t) T];
        return LaneRows{lr, lr + MAXT};
    };
    int pl = -1;        // the block whose write is pending
    bool pffn = false;  // its FFN's (else its mixer's)
    struct Write {
        const float *mix = nullptr, *wr = nullptr, *u2 = nullptr;
    };
    auto pending = [&](CardBuf& b, const CardW& w) {
        Write p;
        if (pl < 0) return p;
        const LayerW& P = w.L[(size_t) pl];
        p.mix = P.hc + (pffn ? HCW_FFN_MIX : HCW_ATTN_MIX);
        p.wr = P.hc + (pffn ? HCW_FFN_WRITE : HCW_ATTN_WRITE);
        p.u2 = pffn && nano_moe(pl) ? b.lato : nullptr;
        return p;
    };
#ifndef FNX_GRAPH
    // a pass of at most 256 rows reads any cold expert it routes straight from its mapped host copy through the model's
    // ExpertCache tables: staging every cold expert of every layer (4.3 GiB a card, ~390 ms) exceeds the tiny pass's
    // compute; longer passes stage a layer's experts once ahead and overlap the copies with the compute
    const bool staging = !head && !lanes && m_.cards[0].ec.n_slots && stage_[0].active() && (TA > MAXT || TB > MAXT) &&
                         TA + TB > 256;
    // Two cards: a prompt MoE chunk's mixer sum splits into an N-wide ring (its result read by the FFN read while the
    // routed experts compute) and a LAT-wide ring (read by latent_up while the shared expert computes), each on the
    // prompt ring beside the chunk's compute: the three-card compiled row graph's schedule
    // (src/nano_v100/generated_graph.hpp). On by default on two cards; FNX_NANO_SPLIT_RING=0 keeps the one-ring path.
    // The first MoE layer runs the one-ring path (split_layer below): CUDA may synchronize a card to load the route
    // and expert modules on first use, and a mixer-only ring wait issued before experts() (whose peer ring is not yet
    // submitted on the other card) would then never be satisfied; the three-card schedule's expert_ready guards this.
    const bool split_env = NCARD == 2 && env_int("FNX_NANO_SPLIT_RING", 1) != 0 && !head && !lanes && !dumps &&
                           !stage_marks().on;
    bool moe_loaded = false;   // the split schedule starts after one MoE layer loaded the route and expert modules
#else
    const bool staging = false;
    const bool split_env = false;
#endif
    // selective staging: this pass's MoE layers stage only the non-resident experts their picks name (two cards;
    // every chunk of the pass is a prompt chunk, else the bulk path stages the layer)
    bool sel = false;
#ifndef FNX_GRAPH
    if (staging && stage_sel_ && !dumps && !split_env && TA > MAXT && (nk == 1 || TB > MAXT)) {
        sel = true;
        for (int c = 0; c < NCARD; ++c) sel = sel && stage_[c].active();
    }
#endif
    const int stage_depth = staging ? stage_[0].nbuf : 0;
    if (staging) {
        nano_stage_prepare(sel);
        if (!sel)
            for (int p = 0; p + 1 < stage_depth && p < NL; ++p) nano_stage_in(p);
    }
    stage_marks().k = 0;
    each([&](int c, CardBuf& b, const CardW&) {
        stage_mark(mk(c), b, "start");
        nano_streams_init(b.R, b.Rs, T, b.st);
    });
    unsigned long long cuts = 0;
#ifdef FNX_FLIGHT_LAYERS
    if (!head && mix_windows_ && on_prompt_flight && TA + TB >= 256) {
        const int count = ((TA + TB) * mix_windows_ + NANO_PFR) / (2 * NANO_PFR);
        cuts = flight_masks[count];
    }
#endif
#ifdef FNX_GRAPH
    bool expert_ready = false;
#endif
    bool split_layer = false;   // per layer: the split schedule once a MoE layer has run
    auto split_chunk = [&](int rows) { return split_env && split_layer && rows > MAXT; };
    for (int l = 0; l < NL; ++l) {
        if (staging && !sel && l + stage_depth - 1 < NL) nano_stage_in(l + stage_depth - 1);
        if (cuts && (cuts & (1ULL << l))) {
            const int reader = cur_, base = pos_;
            if (on_prompt_flight()) {
                ++mixed_windows;
                // A small pass fits almost entirely in the driver queue. Let
                // its trailing chunk catch up before issuing the next group.
                if (TA + TB < 2 * NANO_PFR) {
                    CardBuf& tail = *(TB ? cbh_ : primary)[0];
                    ck(cudaSetDevice(tail.dev), "prompt pace");
                    ck(cudaStreamSynchronize(tail.st), "prompt pace");
                }
            }
            if (cur_ != reader || pos_ != base || !rows_pending_.lanes.empty() || !pending_.empty())
                throw std::logic_error("mixed decode changed the prompt lane or left an open window");
        }
        const bool moe = nano_moe(l), ffn = !nano_noffn(l);
#ifndef FNX_GRAPH
        // The first MoE layer runs the one-ring path: its experts() launch loads the route and expert modules before
        // the mixer-only ring wait below (CUDA may synchronize a card to load a module on first use, and that wait's
        // peer ring is not submitted until this card's layer is enqueued).
        split_layer = split_env && moe_loaded && moe;
        moe_loaded |= moe;
#endif
        // a block's mixer from its read (b.xq): attention or the GDP core, into the mixer's partial (b.bo's first N)
        auto mix_part = [&](int c, CardBuf& b, const CardW& w, const LayerW& L, int Tk, int hk, int mkc) {
            // a prompt pass's second chunk: its mixer once the first chunk's has run (that wrote the state and history it
            // reads, the K/V before its rows); the first chunk marks it
            cudaEvent_t pass_ev = hk >= 0 ? primary[c]->pass_ev[(size_t) l] : nullptr;
            if (nano_mqa(l)) {
                if (head && lanes && row_attention_) row_mqa(b, L, nano_slot(l), c, Tk, m_.eps_ln);
                else mqa_partial(b, w, L, nano_slot(l), b.ctl, rows_of(b), m_.eps_ln, Tk, moe ? NANO_BO : N, !head, mkc,
                                 pos_ + (head ? MAXT : (hk == 1 ? TA : 0) + Tk), hk == 1 ? &cbh_ : &primary, c, &m_, l,
                                 hk == 0 ? pass_ev : nullptr, hk == 1 ? pass_ev : nullptr);
                stage_mark(mkc, b, "mqa");
            } else {
                mv(b, L.g_in, b.xq, b.gin, L.g_in.n_out, Tk, stage_enabled(HC_HALF, Tk));
                stage_mark(mkc, b, "gdp in");
#ifdef FNX_GDP_GRAPH
                // The generated prompt pass fences history and state separately.
                gdn(b, w, L, l);
#else
                if (hk == 1) ck(cudaStreamWaitEvent(b.st, pass_ev, 0), "pass wait");
                if (hk == 1) stage_mark(mkc, b, "pass wait");
                gdn(b, w, L, l);
                if (hk == 0) ck(cudaEventRecord(pass_ev, b.st), "pass mark");
#endif
                stage_mark(mkc, b, "gdp core");
#ifdef FNX_MIXER_EXCHANGE
                if (!moe && hk >= 0 && !dumps && Tk == NANO_PFR && stage_enabled(RING_HALF, Tk) &&
                    b.dense.count(&m_.cards[(c + 1) % NCARD].L[l].g_out)) {
                    gathered[hk == 1][c] = mixer_exchange(hk == 1 ? cbh_ : primary, m_, l, c);
                    return;
                }
#endif
                mv(b, L.g_out, b.xq, b.bo, NANO_BO, Tk, NCARD == 2 && stage_enabled(HC_HALF, Tk));
                stage_mark(mkc, b, "gdp out");
            }
        };
#ifdef FNX_GRAPH
        // The first MoE must launch on every card before any mixer-only peer wait.
        // CUDA may synchronize a card to load the route module on first use.
        const bool schedule = moe && expert_ready && !head && !dumps && !lanes && !stage_marks().on &&
                              overlap_moe(TA, TB, MAXT);
        expert_ready |= moe;
#endif
#ifndef FNX_GRAPH
        if (sel && moe) {
            // selective staging: run the chunks' routers first, start each mixer, and while the mixers compute let the
            // host choose this layer's non-resident experts from the picks (their union over the chunks) and copy only
            // those; the chunks' experts follow once the copies and the layer's table are ready
            for (int k = 0; k < nk; ++k) {
                const int Tk = k ? TB : TA;
                const int hk = nk == 1 ? -1 : k;
                for (int c = 0; c < NCARD; ++c) {
                    const CardW& w = m_.cards[(size_t) c];
                    CardBuf& b = *(k ? cbh_ : primary)[(size_t) c];
                    const LayerW& L = w.L[(size_t) l];
                    ck(cudaSetDevice(w.dev), "set");
                    const Write p = pending(b, w);
                    const NanoRead r0{L.hc + HCW_ATTN_READ, L.attn_norm, stage_enabled(OMIT_UNUSED, Tk) && !nano_mqa(l) ? nullptr : b.x,
                                      b.xq, b.xtq, b.xtd};
                    const NanoRead r1{L.hc + HCW_MOE_READ, L.pre_exp_norm, b.sx, b.sq, b.stq, b.std_};
                    auto& slot = gathered[hk == 1][c];
                    const __half* gh = slot;
                    slot = nullptr;
                    const int mkc = hk == 0 ? -1 : c;
                    nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, r1, 2, Tk, eps, b.st, stage_enabled(HC_HALF, Tk), gh);
                    stage_mark(mkc, b, "streams");
                    router_part(b, w, L, l, !head, m_.expert_scale, Tk, mkc, c == 0 ? stage_[0].pick_mask[k] : nullptr);
                    if (c == 0) ck(cudaEventRecord(stage_[0].ev_route[k], b.st), "route event");
                    mix_part(c, b, w, L, Tk, hk, mkc);
                }
            }
            nano_stage_filter(l, TA, TB);
            for (int k = 0; k < nk; ++k) {
                T = k ? TB : TA;
                half = nk == 1 ? -1 : k;
                for (int c = 0; c < NCARD; ++c) {
                    const CardW& w = m_.cards[(size_t) c];
                    CardBuf& b = *(k ? cbh_ : primary)[(size_t) c];
                    const LayerW& L = w.L[(size_t) l];
                    ck(cudaSetDevice(w.dev), "set");
                    NanoStage& st = stage_[(size_t) c];
                    stage_mark(mk(c), b, "routed experts (wait)");
                    experts_part(b, w, L, l, !head, T, mk(c),
                                 (const char* const*) (st.ep_gu + (size_t) l * NEXP),
                                 (const char* const*) (st.ep_dn + (size_t) l * NEXP),
                                 st.ev_ready[l % st.nbuf], st.ev_ready_dn[l % st.nbuf]);
                    ck(cudaEventRecord(st.ev_use[l][half == 1 ? 1 : 0], b.st), "stage use");
                    if (!gathered[half == 1][c]) ring(c, b, NANO_BO);
                    stage_mark(mk(c), b, "ring");
                }
            }
            T = TA;
            half = -1;
        } else
#endif
        {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[(size_t) l];
            const Write p = pending(b, w);
            const NanoRead r0{L.hc + HCW_ATTN_READ, L.attn_norm, stage_enabled(OMIT_UNUSED, T) && !nano_mqa(l) ? nullptr : b.x, b.xq, b.xtq, b.xtd};
            const NanoRead r1 = moe ? NanoRead{L.hc + HCW_MOE_READ, L.pre_exp_norm, b.sx, b.sq, b.stq, b.std_} : NanoRead{};
            nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, r1, moe ? 2 : 1, T, eps, b.st, stage_enabled(HC_HALF, T), take(c));
            stage_mark(mk(c), b, "streams");
            auto mix = [&] { mix_part(c, b, w, L, T, half, mk(c)); };
#ifdef FNX_GRAPH
            if (schedule) {
                auto prepare = [&] { prepare_experts(b, w, L, l, true, m_.expert_scale, T, mk(c)); };
                auto experts = [&] {
                    nano_moe_mma(L.e_up, L.e_up_stride, L.e_dn, L.e_dn_stride, w.ff1 - w.ff0, b.topi, b.topw, b.lat,
                                 b.eh, b.grp, b.bo + N, NANO_BO, T, b.st);
                };
                auto read = [&] {
                    const NanoRead r{L.hc + HCW_FFN_READ, L.ffn_norm, stage_enabled(OMIT_UNUSED, T) ? nullptr : b.x, b.xq, b.xtq, b.xtd};
                    nano_hc(b.Rs, L.hc + HCW_ATTN_MIX, L.hc + HCW_ATTN_WRITE, b.bo, NANO_BO, nullptr, r, NanoRead{}, 1, T, eps, b.st, stage_enabled(HC_HALF, T), take(c));
                };
                auto up = [&] { ffn_up(b, L.sh_up, T); };
                auto down = [&] { mv(b, L.sh_dn, b.hq, b.bo, NANO_BO, T, stage_enabled(FF_HALF, T)); };
                auto latent = [&] { latent_up(b, L, T, eps); };
                auto sum = [&](int width, int offset, bool overlap) { ring(c, b, width, offset, overlap); };
#ifdef FNX_SHARED_ROWS
                if (T == NANO_PFR && b.dense.count(&m_.cards[(c + 1) % NCARD].L[l].sh_up)) {
                    auto project = [&] { shared_project(b, m_, l, c); };
                    auto reduce = [&] {
                        auto* dest = (__half*) b.grp.part;
                        k_shared_sum<<<(shared_count(c) * N + 255) / 256, 256, 0, b.st>>>(
                            b.eh, c, shared_count(c), dest + shared_begin(c) * N, b.err);
                        ck(cudaGetLastError(), "local shared sum");
                        gathered[half == 1][c] = dest;
                    };
                    auto gather = [&] { shared_gather(b, *(half == 1 ? cbh_ : primary)[(c + 1) % NCARD], c); };
                    run_shared(mix, prepare, experts, read, project, reduce, latent, sum, [&] { finish_ring(b); }, gather);
                    return;
                }
#endif
                run_graph(mix, prepare, experts, read, up, down, latent, sum, [&] { finish_ring(b); });
                return;
            }
#endif
            auto experts = [&] {
                NanoStage* sp = staging && T > MAXT && stage_[c].active() ? &stage_[c] : nullptr;
                if (sp) stage_mark(mk(c), b, "stage wait");
                side_begin(b, T);
                routed_partial(b, w, L, l, !head, m_.expert_scale, T, mk(c),
                               sp ? (const char* const*) (sp->ep_gu + (size_t) l * NEXP) : nullptr,
                               sp ? (const char* const*) (sp->ep_dn + (size_t) l * NEXP) : nullptr,
                               sp ? sp->ev_ready[l % sp->nbuf] : nullptr,
                               sp ? sp->ev_ready_dn[l % sp->nbuf] : nullptr);
                if (head && l >= 0 && w.ec.n_slots) stage_dirty_ = true;   // prepare_experts planned this layer's slots
                side_end(b, T);
                if (sp) ck(cudaEventRecord(sp->ev_use[l][half == 1 ? 1 : 0], b.st), "stage use");
            };
            if (split_chunk(T)) {
                // the mixer's N sum crosses the cards beside the routed experts (they write bo + N, disjoint from the
                // summed columns); the latent sum crosses beside the shared expert; the shared expert's sum crosses
                // beside latent_up. All three joins are waited in stream order below, and the FFN write stays pending
                // for the next layer's read exactly as the one-ring path leaves it.
                mix();
                ring(c, b, N, 0, true);
                experts();
                finish_ring(b);
                ring(c, b, LAT, N, true);
                const NanoRead rf{L.hc + HCW_FFN_READ, L.ffn_norm, stage_enabled(OMIT_UNUSED, T) ? nullptr : b.x, b.xq, b.xtq, b.xtd};
                nano_hc(b.Rs, L.hc + HCW_ATTN_MIX, L.hc + HCW_ATTN_WRITE, b.bo, NANO_BO, nullptr, rf, NanoRead{}, 1, T, eps, b.st,
                        stage_enabled(HC_HALF, T), take(c));
                ffn_slice(b, L.sh_up, L.sh_dn, T);
                finish_ring(b);
                ring(c, b, N, 0, true);
                latent_up(b, L, T, eps);
                finish_ring(b);
                return;
            }
            if (moe) experts();
            mix();
            if (moe) {
                side_join(b, T);
                stage_mark(mk(c), b, "routed experts (wait)");
            }
            if (!gathered[half == 1][c]) ring(c, b, moe ? NANO_BO : N);
            stage_mark(mk(c), b, "ring");
        });
        }
        if (staging) {
            for (int c = 0; c < NCARD; ++c) {
                NanoStage& st = stage_[c];
                if (!st.active()) continue;
                ck(cudaSetDevice(m_.cards[(size_t) c].dev), "set");
                const bool u0 = moe && TA > MAXT, u1 = moe && nk == 2 && TB > MAXT;
                if (u0) ck(cudaStreamWaitEvent(st.cs, st.ev_use[l][0], 0), "stage done wait");
                if (u1) ck(cudaStreamWaitEvent(st.cs, st.ev_use[l][1], 0), "stage done wait");
                if (u0 || u1) ck(cudaEventRecord(st.ev_done[l % st.nbuf], st.cs), "stage done");
            }
        }
        ++call;
#ifdef FNX_GRAPH
        if (schedule) {
            ++call;
            pl = l;
            pffn = true;
            continue;
        }
#endif
        dd("attn_out", l, primary[0]->bo, NANO_BO);
        pl = l, pffn = false;
        if (!ffn) continue;
        each([&](int c, CardBuf& b, const CardW& w) {
            if (split_chunk(T)) return;
            const LayerW& L = w.L[(size_t) l];
            const Write p = pending(b, w);
            const NanoRead r0{L.hc + HCW_FFN_READ, L.ffn_norm, stage_enabled(OMIT_UNUSED, T) ? nullptr : b.x, b.xq, b.xtq, b.xtd};
            nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, NanoRead{}, 1, T, eps, b.st, stage_enabled(HC_HALF, T), take(c));
            stage_mark(mk(c), b, "streams");
#if FNX_NCARD == 2
            // A prompt chunk's MoE FFN sum is N rows wide in b.bo's first N columns, while latent_up reads the
            // already-summed routed latent beside it (b.bo + N) and writes lato. The ring only packs, sums and
            // (without keep_half) writes those N columns, so on the chunk's separate ring stream it can cross the
            // cards beside latent_up: the FFN read's pending write is not needed until the next layer.
            const bool ring_beside_latent = moe && !head && !lanes && T > MAXT;
#else
            constexpr bool ring_beside_latent = false;
#endif
            if (moe) {
                if (ring_beside_latent) {
                    ffn_slice(b, L.sh_up, L.sh_dn, T);
                    stage_mark(mk(c), b, "shared expert");
                    ring(c, b, N, 0, true);
                    latent_up(b, L, T, eps);
                    finish_ring(b);
                } else {   // latent_up on st2 beside the shared expert: it reads the summed latent, writes lato
                    side_begin(b, T);
                    latent_up(b, L, T, eps);
                    side_end(b, T);
                    ffn_slice(b, L.sh_up, L.sh_dn, T);
                    stage_mark(mk(c), b, "shared expert");
                    side_join(b, T);
                    stage_mark(mk(c), b, "latent up (wait)");
                }
            } else {
                ffn_slice(b, L.d_up, L.d_dn, T);
                stage_mark(mk(c), b, "dense ffn");
            }
            if (!ring_beside_latent) ring(c, b, N);
            stage_mark(mk(c), b, "ring");
        });
        ++call;
        dd("ffn_out", l, primary[0]->bo, NANO_BO);
        pl = l, pffn = true;
    }
    each([&](int c, CardBuf& b, const CardW& w) {
        const Write p = pending(b, w);
        const NanoRead r0{w.hc_head, w.out_norm, b.hfin, !head && stage_enabled(OMIT_UNUSED, T) ? nullptr : b.xq, b.xtq, b.xtd};
        nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, NanoRead{}, 1, T, eps, b.st, false, take(c));
        if (!head) {
            stage_mark(mk(c), b, "head read");
            return;
        }
        mv(b, w.out, b.xq, b.head_logits, w.v1 - w.v0, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.err, b.st);
        stage_mark(mk(c), b, "head");
    });
    dd("result_norm", -1, primary[0]->hfin, N);
}

// every card's work for one window of T rows of the current lane, in stream order (captured into a graph unless dumping)
void Engine::enqueue(int T, bool dumps) {
    enqueue_layers(
        T, false,
        [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
            gdp_core(b.gin, b.chist[(size_t) l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[(size_t) l], b.xq, b.xtq, b.xtd, b.ctl,
                     b.snap[(size_t) l], b.hsnap[(size_t) l], w.ngh, T, m_.eps, b.st);
        },
        dumps);
}

// enqueue()'s blocks for a window of one row a lane (row r: lanes[r]): each row's GDP core on its lane's state, its
// attention at its lane's position on its lane's pages (b.lane_rows[T])
void Engine::enqueue_batch(const std::vector<int>& lanes) {
    const int T = (int) lanes.size();
    enqueue_layers(
        T, true,
        [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
            float** rec = b.lane_gdn[(size_t) T];
            const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.lane_rows[(size_t) T]};
            gdp_core_lanes(b.gin, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.xtq, b.xtd, gl, w.ngh, T, m_.eps, b.st);
        },
        false);
}

// enqueue_batch()'s blocks for a window of several rows a lane (verify_rows): each lane's GDP rows chained through its
// state as a window of their own (snapshots kept for commit_rows), every row's attention at its own position (b.row_pos)
// on its lane's pages
void Engine::enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts) {
    const RowSegs sg = row_segs(counts);
    (void) lanes;
    enqueue_layers(
        sg.T, true,
        [&](CardBuf& b, const CardW& w, const LayerW& L, int l) {
            float** rec = b.lane_gdn[(size_t) sg.T];
            if (env_flag("FNX_NANO_SEGMENTS")) {
                const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.seg_ctl[sg.T],
                                  b.seg_row0[sg.T], b.snap[l], b.hsnap[l]};
                gdp_core_segs(b.gin, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.xtq, b.xtd, gl, sg.T, 0, w.ngh, m_.eps, b.st);
                return;
            }
            for (const RowGroup& g : sg.groups) {
                const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[(size_t) sg.T] + g.s0,
                                  b.seg_row0[(size_t) sg.T] + g.s0, b.snap[(size_t) l], b.hsnap[(size_t) l]};
                gdp_core_segs(b.gin, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.xtq, b.xtd, gl, g.n, g.count, w.ngh, m_.eps, b.st);
            }
        },
        false);
}

#include "nano_draft_batch.cuh"

void Engine::mtp_attach(const Mtp& mtp) {
    if (mtp.cards.size() != (size_t) NCARD) throw std::runtime_error("mtp_attach: the draft block is not on every card");
    mtp_ = &mtp;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        b.mtp_emb = dalloc<float>((size_t) MAXT * N);
        b.mtp_src = dalloc<float>((size_t) MAXT * N);
        b.mtp_cat = dalloc<float>((size_t) MAXT * 2 * N);
        b.mtp_catq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(2 * N));
        b.mtp_x = dalloc<float>((size_t) MAXT * N);
        b.mtp_res = dalloc<float>((size_t) MAXT * N);
        b.mtp_out = dalloc<float>((size_t) MAXT * N);
        const int heads = env_flag("FNX_NANO_DRAFT_BATCH") ? MAXT : 1;
        if (heads > 1) {
            b.mtp_rows = dalloc<const int*>(2 * MAXT);
            b.host_mtp_rows = halloc<const int*>(2 * MAXT);
            std::fill_n(b.host_mtp_rows, 2 * MAXT, nullptr);
            b.mtp_graphs.resize(2 * MAXT + 1);
        }
        b.mtp_logits = dalloc<float>((size_t) heads * std::max(1, mc.dv1 - mc.dv0));
        b.mtp_bv = dalloc<float>(heads);
        b.mtp_bi = dalloc<int>(heads);
        b.mtp_ctl = dalloc<int>(2 + MAXT);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3 * heads);
        b.mtp_tk_v = dalloc<float>(heads * TOPK_N);
        b.mtp_tk_i = dalloc<int>(heads * TOPK_N);
        b.mtp_part_v = dalloc<float>((size_t) heads * TOPK_BLOCKS * TOPK_N);
        b.mtp_part_i = dalloc<int>((size_t) heads * TOPK_BLOCKS * TOPK_N);
        b.mtp_tk_err = dalloc<unsigned>(1);
        b.mtp_zero = dalloc<int>(heads);
        ck(cudaMemset(b.mtp_zero, 0, heads * sizeof(int)), "draft zero counts");
        ck(cudaMemset(b.mtp_pen_par, 0, 3 * heads * sizeof(float)), "draft zero penalties");
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2 + MAXT);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * MAXT * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * MAXT * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    draft_index_.assign((size_t) m_.vocab, -1);
    for (size_t i = 0; i < mtp.vocab.size(); ++i) draft_index_[(size_t) mtp.vocab[i]] = (int) i;
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
}

// one draft-block window of T rows of (token embedding mtp_emb, source mtp_src) at cells mtp_ctl[0]..: x = eh_proj
// [enorm(e) | hnorm(h)]; the MQA (the draft's slot of the pages, the indexer past IDX_TOP) beside the routed experts
// read from x, both summed in one ring call; res = x + the attention; the shared expert read from res, a second ring call;
// out = head_norm(res + latent_up + shared) for every row (a chained draft reads its own row there), then the last row
// through this card's rows of the draft head, its penalties, its argmax
void Engine::mtp_enqueue(int T, bool batch) {
    const float eps = m_.eps;
    // the draft block's rows end at pos0 + T <= the control position plus MAXT, the stage its graph is keyed by
    const int draft_end = batch || !h_.mtp_ctl ? 0 : h_.mtp_ctl[0] + MAXT;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[(size_t) c], mtp_->cards[(size_t) c]);
        }
    };
    each([&](int, CardBuf& b, const CardW& w, const MtpCard& mc) {
        const LayerW& L = mc.L;
        nano_rms(b.mtp_emb, N, mc.enorm, b.mtp_cat, 2 * N, N, T, eps, b.st);
        nano_rms(b.mtp_src, N, mc.hnorm, b.mtp_cat + N, 2 * N, N, T, eps, b.st);
        quantize_q8_1(b.mtp_cat, b.mtp_catq, 2 * N, T, b.st);
        mv(b, mc.eh, b.mtp_catq, b.mtp_x, N, T);
        nano_rms(b.mtp_x, N, L.attn_norm, b.x, N, N, T, eps, b.st);
        quantize_q8_1(b.x, b.xq, N, T, b.st);
        nano_rms(b.mtp_x, N, L.pre_exp_norm, b.sx, N, N, T, eps, b.st);
        quantize_q8_1(b.sx, b.sq, N, T, b.st);
        const auto lr = batch ? LaneRows{b.mtp_rows, b.mtp_rows + MAXT} : LaneRows{};
        side_begin(b, T);
        routed_partial(b, w, L, -1, false, m_.expert_scale, T);
        side_end(b, T);
        mqa_partial(b, w, L, NANO_SLOTS - 1, b.mtp_ctl, lr, m_.eps_ln, T, NANO_BO, false, -1, draft_end);
        side_join(b, T);
        sum_cards(b, NANO_BO, T, b.mtp_ctl, 0);
    });
    each([&](int, CardBuf& b, const CardW&, const MtpCard& mc) {
        const LayerW& L = mc.L;
        ck(cudaMemcpyAsync(b.mtp_res, b.mtp_x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, b.st), "draft res");
        nano_add(b.mtp_res, N, b.bo, NANO_BO, N, T, b.st);
        side_begin(b, T);
        latent_up(b, L, T, eps);
        side_end(b, T);
        nano_rms(b.mtp_res, N, L.ffn_norm, b.x, N, N, T, eps, b.st);
        quantize_q8_1(b.x, b.xq, N, T, b.st);
        ffn_slice(b, L.sh_up, L.sh_dn, T);
        side_join(b, T);
        sum_cards(b, N, T, b.mtp_ctl, 1);
    });
    each([&](int, CardBuf& b, const CardW&, const MtpCard& mc) {
        const int nv = mc.dv1 - mc.dv0;
        nano_add(b.mtp_res, N, b.bo, NANO_BO, N, T, b.st);
        nano_add(b.mtp_res, N, b.lato, N, N, T, b.st);
        nano_rms(b.mtp_res, N, mc.head_norm, b.mtp_out, N, N, T, eps, b.st);
        const int heads = batch ? T : 1;
        quantize_q8_1(b.mtp_out + (size_t) (T - heads) * N, b.xq, N, heads, b.st);
        mv(b, mc.head, b.xq, b.mtp_logits, nv, heads);
        if (!batch) penalize_row(b.mtp_logits, nv, b.mtp_pen, b.mtp_pen_par, b.st);
        argmax(b.mtp_logits, nv, heads, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.err, b.st);
    });
}

// only the draft layer's K/V cells for T rows of the last verify window's final residuals, from src_row on, paired
// with the tokens after them, at cells pos0 .. pos0 + T - 1: its attention, experts and head are skipped
void Engine::draft_seed(int T, int src_row, const std::vector<int>& tokens, int pos0) {
    if (!mtp_) throw std::runtime_error("draft_seed: no draft layer attached");
    if (!h_.R0) throw std::runtime_error("draft_seed: no window has run (it seeds from a window's rows)");
    if (src_row < 0 || src_row + T > MAXT) throw std::runtime_error("draft_seed: source rows out of range");
    if (T < 1 || T > MAXT || (int) tokens.size() != T) throw std::runtime_error("draft_seed: 1..MAXT rows, one token each");
    if (pos0 < 0 || pos0 + T > max_ctx_) throw std::runtime_error("draft_seed: cells out of the context");
    ensure_pages(pos0 + T);
    if (!h_.mtp_emb) throw std::runtime_error("draft_seed: mtp_attach first");
    for (int t = 0; t < T; ++t) embed_token(tokens[t], pos0 + t + 1, h_.mtp_emb + (size_t) t * N);
    h_.mtp_ctl[0] = pos0;
    const int slot_raw = NANO_SLOTS - 1;
    on_cards([&](int c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(w.dev), "set");
        if (!nano_owns(slot_raw, w.dev)) return;
        const int slot = nano_storage_slot(slot_raw);
        ck(cudaMemcpyAsync(b.mtp_emb, h_.mtp_emb, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "draft seed embeddings");
        ck(cudaMemcpyAsync(b.mtp_ctl, h_.mtp_ctl, 4, cudaMemcpyHostToDevice, b.st), "draft seed ctl");
        nano_rms(b.mtp_emb, N, mc.enorm, b.mtp_cat, 2 * N, N, T, m_.eps, b.st);
        nano_rms(draft_src(b, true) + (size_t) src_row * ROW_W, N, mc.hnorm, b.mtp_cat + N, 2 * N, N, T, m_.eps, b.st);
        quantize_q8_1(b.mtp_cat, b.mtp_catq, 2 * N, T, b.st);
        mv(b, mc.eh, b.mtp_catq, b.mtp_x, N, T);
        nano_rms(b.mtp_x, N, mc.L.attn_norm, b.x, N, N, T, m_.eps, b.st);
        quantize_q8_1(b.x, b.xq, N, T, b.st);
        mv(b, mc.L.a_kv, b.xq, b.akv, NANO_KV_ROWS, T);
        nano_kv_store(b.akv, NANO_KV_ROWS, (uint16_t*) b.pool, slot, b.mtp_ctl, b.pt, LaneRows{}, mc.L.idx_kn_w, mc.L.idx_kn_b,
                      m_.eps_ln, T, b.st);
        ck(cudaGetLastError(), "draft seed");
    });
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "set");
        ck(cudaStreamSynchronize(cb_[c]->st), "draft seed sync");
    }
    if (pos0 + T == pos_) lanes_[(size_t) cur_].draft_after = tokens.back();
}

}  // namespace fnx

namespace fnx {

// FNX_NANO_STAGES=1: the last window's time by stage on card 0 (stage_mark), to stderr
void nano_stage_report() {
    StageMarks& s = stage_marks();
    if (!s.on) throw std::runtime_error("nano_stage_report: FNX_NANO_STAGES=1 is not set");
    if (s.k < 2) throw std::runtime_error("nano_stage_report: no window has run");
    ck(cudaSetDevice(s.dev), "set");
    ck(cudaDeviceSynchronize(), "stage sync");
    struct Row {
        std::string name;
        double ms = 0;
        int count = 0;
    };
    std::vector<Row> by;
    double total = 0;
    for (size_t i = 1; i < s.k; ++i) {
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, s.ev[i - 1], s.ev[i]), "stage time");
        total += ms;
        auto it = std::find_if(by.begin(), by.end(), [&](const Row& p) { return p.name == s.name[i]; });
        if (it == by.end()) by.push_back({s.name[i], ms, 1});
        else it->ms += ms, ++it->count;
    }
    std::sort(by.begin(), by.end(), [](const Row& a, const Row& b) { return a.ms > b.ms; });
    std::fprintf(stderr, "stages of the last window (card 0, %.3f ms):", total);
    for (const Row& r : by) std::fprintf(stderr, " %s %.3f (%.1f%%, x%d);", r.name.c_str(), r.ms, total > 0 ? 100.0 * r.ms / total : 0.0, r.count);
    std::fprintf(stderr, "\n");
}

}  // namespace fnx
