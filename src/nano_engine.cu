// The Engine (engine.hpp) for Mistral 5 Nano (make FNX_MODEL=nano): every block on every card, split as nano::plan says
// (the GDP heads, the MQA's query heads with its K/V and indexer copied, the FF widths, the vocabulary); the three
// streams and their mixes copied. A block's sums: its mixer's partial with the routed latent's beside it, then its FFN's
// (nano_ring.cuh). Its layers, embeddings, pages and prompt path are here and in nano_prefill.cu; lanes, windows,
// commits, states, the draft window, the sampler's candidates and the window graphs are engine_common.cu's.
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "peer_probe.hpp"
#include "pf_common.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace fnx {

namespace {

// out[t][r] = w[r] . y[t] for a Q8_0 matrix (the loader checked every window matrix is), rows at out_stride
void mv(CardBuf& b, const DW& w, const void* y, float* out, int out_stride, int T) {
    if (T <= MAXT) {
        q8s_gemv(w.s, w.n_out, w.n_in, y, out, out_stride, T, b.st);
        return;
    }
    // a prompt chunk: the q8_1 rows to f16, the matrix to f16 in slices of whole 128-row tiles the staging holds, a GEMM
    // each (f32 accumulation and output)
    const int rows = w.n_out, cols = w.n_in;
    if (!w.s.q || cols % 32 || (size_t) cols * 128 > b.wh_n || (size_t) cols * T > b.xh_n || T > NANO_PFR)
        throw std::runtime_error("mv: a prompt chunk of " + std::to_string(T) + " rows by a matrix of " + std::to_string(rows) + " x " +
                                 std::to_string(cols) + " (split Q8_0) does not fit the staging");
    nano_q81_f16(y, cols, T, b.xh, b.st);
    ckb(cublasSetStream(b.blas, b.st), "stream");
    const int slice = (int) std::min<size_t>(rows, b.wh_n / cols / 128 * 128);
    const float one = 1.0f, zero = 0.0f;
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int nr = std::min(slice, rows - r0);
        k_q8s_f16<<<grid_for((size_t) nr * cols), 256, 0, b.st>>>(w.s.q + (size_t) r0 * cols, w.s.d + (size_t) r0 * cols / 32,
                                                                   (size_t) nr * cols, b.wh);
        ckb(cublasGemmEx(b.blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, cols, &one, b.wh, CUDA_R_16F, cols, b.xh, CUDA_R_16F, cols, &zero, out + r0,
                         CUDA_R_32F, out_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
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
    ring_call_check(call, "sum_cards");
    k_nano_ring<<<NR_BLOCKS, 256, 0, b.st>>>(b.r3, b.bo, width, NANO_BO, T, (const unsigned*) (ctl + 1), call);
    ck(cudaGetLastError(), "nano ring");
}

// an FFN's slice: up rows of the read (b.xq), the clamped squared ReLU, down's columns into b.bo's partial
void ffn_slice(CardBuf& b, const DW& up, const DW& dn, int T) {
    const int n = up.n_out;
    mv(b, up, b.xq, b.h, n, T);
    nano_act(b.h, n, T, b.st);
    quantize_q8_1(b.h, b.hq, n, T, b.st);
    mv(b, dn, b.hq, b.bo, NANO_BO, T);
}

// the MQA mixer's partial into b.bo (this card's query heads) from its read (b.x, b.xq): q, the K | V | indexer key of
// each row stored at its position (slot: the block's in each page), past IDX_TOP positions the indexer's picks, the
// attention, the output projection's columns
void stage_mark(int c, CardBuf& b, const char* name);
// (c: the card, for stage_mark; -1 marks nothing)
void mqa_partial(CardBuf& b, const CardW& w, const LayerW& L, int slot, const int* pos0, const LaneRows& lr, float eps_ln, int T, int c = -1) {
    mv(b, L.a_q, b.xq, b.aq, w.nq * HD, T);
    mv(b, L.a_kv, b.xq, b.akv, NANO_KV_ROWS, T);
    nano_kv_store(b.akv, NANO_KV_ROWS, (uint16_t*) b.pool, slot, pos0, b.pt, lr, L.idx_kn_w, L.idx_kn_b, eps_ln, T, b.st);
    stage_mark(c, b, "mqa qkv");
    // past MAXT rows: a prompt chunk, one lane's, its rows from *pos0 on; its picks and attention by the prompt kernels
    if (T > MAXT && lr.pt) throw std::runtime_error("mqa_partial: a prompt chunk is one lane's");
    if (b.iscore) {
        nano_ln(b.x, L.idx_qn_w, L.idx_qn_b, b.iln, N, T, eps_ln, b.st);
        quantize_q8_1(b.iln, b.ilq, N, T, b.st);
        mv(b, L.idx_qb, b.ilq, b.iq, nano::IDX_H * nano::IDX_D, T);
        mv32(b, L.idx_proj, b.x, b.iw, nano::IDX_H, T);
        stage_mark(c, b, "mqa idx proj");
        if (T <= MAXT)
            nano_idx_select(b.iq, b.iw, (const uint16_t*) b.pool, slot, pos0, b.pt, lr, b.iscore, b.iscore_w, b.isel, T, b.st);
        else   // groups of iscore_rows rows (whole windows' rows), each at its first window's position
            for (int g0 = 0; g0 < T; g0 += b.iscore_rows) {
                nano_idx_select_pf(b.iq + (size_t) g0 * nano::IDX_H * nano::IDX_D, b.iw + (size_t) g0 * nano::IDX_H, (const uint16_t*) b.pool, slot,
                                   b.pf_ctl + 2 * (g0 / MAXT), b.pt, b.iscore, b.iscore_w, b.isel + (size_t) g0 * nano::IDX_TOP,
                                   std::min(b.iscore_rows, T - g0), b.st, [&] { stage_mark(c, b, "mqa idx score"); });
                stage_mark(c, b, "mqa idx top");
            }
    }
    if (T > MAXT)
        nano_attn_pf(b.aq, w.nq * HD, w.nq, (const uint16_t*) b.pool, slot, b.pf_ctl, b.pt, b.isel, b.att, T, b.st);
    else
        nano_attn(b.aq, w.nq * HD, w.nq, (const uint16_t*) b.pool, slot, pos0, b.pt, lr, b.isel, b.apart, b.att, T, b.st);
    stage_mark(c, b, "mqa attn");
    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
    mv(b, L.a_out, b.xq, b.bo, NANO_BO, T);
}

// the routed experts' partial of the latent into b.bo + N from the routed read (b.sx, b.sq): the router, the latent's
// down projection, this card's FF slice of each row's ten experts
void stage_mark(int c, CardBuf& b, const char* name);
// (c: the card, for stage_mark; -1 marks nothing)
// (l: the trunk block, whose experts a card's ExpertCache may hold; -1: the draft block's, all in VRAM. prompt: a
// prompt pass's chunk, which reads experts out of a slot in place: its two chunks run side by side, and only a window,
// one at a time on a card, plans the cache)
void routed_partial(CardBuf& b, const CardW& w, const LayerW& L, int l, bool prompt, float expert_scale, int T, int c = -1) {
    const int ffs = w.ff1 - w.ff0;
    mv32(b, L.router, b.sx, b.lg, NEXP, T);
    stage_mark(c, b, "router gemv");
    nano_route(b.lg, NEXP, L.probs_b, expert_scale, b.topi, b.topw, T, b.st);
    stage_mark(c, b, "router");
    if (b.route_cnt && l >= 0) route_count(b.topi, T * TOPK, b.route_cnt + (size_t) ((prompt ? NL : 0) + l) * NEXP, b.st);
    // a window's experts missing from VRAM copied into slots; a prompt chunk's (most of the 512) read in place from RAM
    if (!prompt && l >= 0 && w.ec.n_slots) {
        if (T > MAXT) throw std::runtime_error("routed_partial: a window of " + std::to_string(T) + " rows");
        cache_plan_topi(b.topi, T * TOPK, l, w.ec, b.cache_list, b.st);
        moe_cache(l, L.e_up_stride, L.e_dn_stride, w.ec, b.cache_list, b.st);
        stage_mark(c, b, "expert copies");
    }
    mv(b, L.lat_dn, b.sq, b.lat, LAT, T);
    if (T > MAXT) {   // a prompt chunk: the experts on the tensor cores
        stage_mark(c, b, "latent down");
        nano_moe_mma(L.e_up, L.e_up_stride, L.e_dn, L.e_dn_stride, ffs, b.topi, b.topw, b.lat, b.eh, b.grp, b.bo + N, NANO_BO, T, b.st);
        stage_mark(c, b, "experts");
        return;
    }
    quantize_q8_1(b.lat, b.latq, LAT, T, b.st);
    stage_mark(c, b, "latent down");
    nano_experts_up(L.e_up.p, L.e_up_stride, L.e_up.ep, ffs, b.topi, b.latq, b.eh, T, b.st);
    quantize_q8_1(b.eh, b.ehq, ffs, T * TOPK, b.st);
    stage_mark(c, b, "experts up");
    nano_experts_down(L.e_dn.p, L.e_dn_stride, L.e_dn.ep, ffs, b.topi, b.topw, b.ehq, b.bo + N, NANO_BO, T, b.st);
}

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

// the summed latent (b.bo + N) normed and through latent_up into b.lato (every card the whole width)
void latent_up(CardBuf& b, const LayerW& L, int T, float eps) {
    nano_rms(b.bo + N, NANO_BO, L.routed_norm, b.lat, LAT, LAT, T, eps, b.st);
    quantize_q8_1(b.lat, b.latq, LAT, T, b.st);
    mv(b, L.lat_up, b.latq, b.lato, N, T);
}

// a card's row buffers (NANO_PFR rows: a window's or a prompt chunk's), its streams, scratch and ring buffers: the
// engine's own set and, for a prompt pass's second chunk, its twin (cbh_)
void alloc_rows(CardBuf* b, const CardW& w, int max_ctx, int c) {
        ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
        own_stream(b->st);
        ck(cudaStreamCreateWithFlags(&b->st2, cudaStreamNonBlocking), "stream");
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
        b->R = dalloc<float>((size_t) NANO_PFR * N);
        b->Rs = dalloc<float>((size_t) NANO_PFR * NANO_ROW);
        b->x = dalloc<float>((size_t) NANO_PFR * N);
        b->sx = dalloc<float>((size_t) NANO_PFR * N);
        b->xq = dalloc<uint8_t>((size_t) NANO_PFR * q8_1_bytes(NANO_XQ_COLS));
        b->xtq = dalloc<int8_t>((size_t) NANO_PFR * NANO_XQ_COLS);
        b->xtd = dalloc<float>((size_t) NANO_PFR * NANO_XQ_COLS / 32);
        q8_twin(b->xq, (size_t) NANO_PFR * q8_1_bytes(NANO_XQ_COLS), b->xtq, b->xtd);
        b->sq = dalloc<uint8_t>((size_t) NANO_PFR * q8_1_bytes(N));
        b->stq = dalloc<int8_t>((size_t) NANO_PFR * N);
        b->std_ = dalloc<float>((size_t) NANO_PFR * N / 32);
        q8_twin(b->sq, (size_t) NANO_PFR * q8_1_bytes(N), b->stq, b->std_);
        b->hq = dalloc<uint8_t>((size_t) NANO_PFR * q8_1_bytes(hw));
        q8_twin(b->hq, (size_t) NANO_PFR * q8_1_bytes(hw), dalloc<int8_t>((size_t) NANO_PFR * hw), dalloc<float>((size_t) NANO_PFR * hw / 32));
        for (const void* q : {(const void*) b->xq, (const void*) b->sq, (const void*) b->hq}) own([q] { q8_untwin(q); });
        b->gin = dalloc<float>((size_t) NANO_PFR * gdp_gin(w.ngh));
        b->aq = dalloc<float>((size_t) NANO_PFR * w.nq * HD);
        b->akv = dalloc<float>((size_t) NANO_PFR * NANO_KV_ROWS);
        b->att = dalloc<float>((size_t) NANO_PFR * w.nq * HD);
        b->apart = dalloc<float>(nano_attn_part_floats());
        if (max_ctx > nano::IDX_TOP) {   // a row can see more positions than the MQA keeps: the indexer picks them
            b->iln = dalloc<float>((size_t) NANO_PFR * N);
            b->ilq = dalloc<uint8_t>((size_t) NANO_PFR * q8_1_bytes(N));
            b->iq = dalloc<float>((size_t) NANO_PFR * nano::IDX_H * nano::IDX_D);
            b->iw = dalloc<float>((size_t) NANO_PFR * nano::IDX_H);
            // a prompt chunk's rows score in groups: as many windows' rows as 64 MiB holds at this context, up to a chunk
            b->iscore_w = max_ctx;
            b->iscore_rows = (int) std::clamp<size_t>(((size_t) 64 << 20) / sizeof(float) / (size_t) max_ctx / MAXT * MAXT, MAXT, NANO_PFR);
            b->iscore = dalloc<float>((size_t) b->iscore_rows * max_ctx);
            b->isel = dalloc<int>((size_t) NANO_PFR * nano::IDX_TOP);
        }
        b->lg = dalloc<float>((size_t) NANO_PFR * NEXP);
        b->topi = dalloc<int>((size_t) NANO_PFR * TOPK);
        if (w.ec.n_slots) b->cache_list = dalloc<int>(1 + (size_t) MAXT * TOPK);
        b->topw = dalloc<float>((size_t) NANO_PFR * TOPK);
        b->lat = dalloc<float>((size_t) NANO_PFR * LAT);
        b->latq = dalloc<uint8_t>((size_t) NANO_PFR * q8_1_bytes(LAT));
        b->eh = dalloc<float>((size_t) NANO_PFR * TOPK * ffs);
        b->ehq = dalloc<uint8_t>((size_t) NANO_PFR * TOPK * q8_1_bytes(ffs));
        b->h = dalloc<float>((size_t) NANO_PFR * hw);
        b->lato = dalloc<float>((size_t) NANO_PFR * N);
        b->bo = dalloc<float>((size_t) NANO_PFR * NANO_BO);
        b->hfin = dalloc<float>((size_t) NANO_PFR * N);
        b->err = dalloc<unsigned>(1);
        b->pass_ev.resize(NL);
        for (cudaEvent_t& e : b->pass_ev) {
            ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
            own_event(e);
        }
        {   // zeroed flags: a wait passes on any flag at or past its number
            CardBuf::PfRing& r = b->pfr;
            const size_t share = (size_t) (NANO_PFR + NCARD - 1) / NCARD * NANO_BO;
            r.send = dalloc<__half>(share);
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = dalloc<__half>(share);
                r.ag[k] = dalloc<__half>((size_t) NANO_PFR * NANO_BO);
            }
            r.flags = dalloc<unsigned>(2 * PF_RING_STEPS);
        }
        b->ctl = dalloc<int>(2);
        b->pf_ctl = dalloc<int>(2 * (NANO_PFR / MAXT));
        b->gdp_prep = dalloc<float>((size_t) NANO_PFR * w.ngh * GDP_PREP);
        b->gdp_o = dalloc<float>((size_t) NANO_PFR * w.ngh * GV);
        b->grp.off = dalloc<int>(NEXP + 1);
        b->grp.list = dalloc<int>((size_t) NANO_PFR * TOPK);
        b->grp.part = dalloc<float>((size_t) NANO_PFR * TOPK * LAT);
        b->grp.jup = dalloc<BigJob>(NANO_JOBS);
        b->grp.jdn = dalloc<BigJob>(NANO_JOBS);
        b->grp.njobs = dalloc<int>(2);
        b->grp.x16 = dalloc<__half>((size_t) NANO_PFR * LAT);
        b->grp.h16 = dalloc<__half>((size_t) NANO_PFR * TOPK * ffs);
        b->xh_n = (size_t) NANO_PFR * std::max(N, hw);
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
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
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
        alloc_rows(b, w, max_ctx, c);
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
    for (int c = 0; c < NCARD; ++c) {   // a prompt pass's second chunk: its own rows, scratch, stream and ring
        CardBuf* t = new CardBuf();
        own([t] { delete t; });   // after alloc_rows' own releases (they run in reverse)
        t->dev = m.cards[(size_t) c].dev;
        ck(cudaSetDevice(t->dev), "cudaSetDevice");
        alloc_rows(t, m.cards[(size_t) c], max_ctx, c);
        cbh_.push_back(t);
    }
    if (env_flag("FNX_ROUTE_COUNT")) {   // card 0's picks, both sets' (a pass's second chunk counts on its twin)
        ck(cudaSetDevice(cb_[0]->dev), "cudaSetDevice");
        unsigned* rc = dalloc<unsigned>((size_t) 2 * NL * NEXP);
        ck(cudaMemset(rc, 0, (size_t) 2 * NL * NEXP * sizeof(unsigned)), "route counts");
        cb_[0]->route_cnt = cbh_[0]->route_cnt = rc;
    }
    for (int c = 0; c < NCARD; ++c)
        for (auto* set : {&cb_, &cbh_}) {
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
    // the K/V pool: as many pages as every card's free VRAM holds beside FNX_KV_RESERVE_MIB (default 1024), at least the
    // whole context and the extra lanes' blocks. A page: NANO_PP positions of the eight MQA blocks and the draft block,
    // K, V and the indexer's key, f16 (every card holds all of it: 11.5 KB a position)
    const long long reserve_mib = env_int("FNX_KV_RESERVE_MIB", 1024);
    if (reserve_mib < 0) throw std::runtime_error("FNX_KV_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
    const size_t page_bytes = NANO_PAGE * sizeof(__half);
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
        b->pool = dalloc<__half>((size_t) n_pages * NANO_PAGE);
        b->pt = dalloc<int>((size_t) n_pages);
        LaneDev L;
        L.pt = b->pt;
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
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaDeviceSynchronize(), "ring clear sync");
    }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemset(b->r3.in, 0, nr_in_words() * 8), "ring clear");
        ck(cudaMemset(b->r3.ag, 0, nr_ag_words() * 8), "ring clear");
    }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaDeviceSynchronize(), "ring clear sync");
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

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const { return lanes; }

// a lane's states on each card, carved from a run of pool pages: GDP states, conv histories (two halves)
int Engine::lane_block_pages() const {
    int n = 0;
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[(size_t) c];
        size_t bytes = 256 * 64;   // alignment
        for (int l = 0; l < NL; ++l)
            if (!is_attn(l)) bytes += state_floats(w) * 4 + (size_t) 2 * 3 * w.conv_ch() * 4 + 512;
        const size_t page = NANO_PAGE * sizeof(__half);
        n = std::max(n, (int) ((bytes + page - 1) / page));
    }
    return n;
}

int Engine::add_lane() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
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
        char* at = (char*) (b.pool + (size_t) start * NANO_PAGE);
        ck(cudaMemset(at, 0, (size_t) n * NANO_PAGE * sizeof(__half)), "lane block");
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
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
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * NANO_PAGE), NANO_PAGE * sizeof(__half));
    return v;
}

// the blocks of a window of T rows (one sequence's, or a batched window's from lanes: b.lane_rows[T], with the GDP core
// in gdn), then the head: the streams' last write and the head's read (into hfin, the draft block's source), this card's
// vocabulary, its argmax. Each block: the write its last part left pending, then its reads, its mixer's partial and
// (MoE) its routed latent's, one sum; then (with an FFN) the mixer's write, the FFN's read, the latent through
// latent_up, the shared expert's or the dense FFN's partial, a second sum
void Engine::enqueue_layers(int T, bool lanes, const GdnFn& gdn, bool dumps) { nano_layers(T, 0, lanes, gdn, dumps, true); }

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
    const int nk = TB ? 2 : 1;
    int call = 0, T = TA, half = -1;
    // stage marks: the pass's last chunk's (one chunk's marks a stage list)
    auto mk = [&](int c) { return half == 0 ? -1 : c; };
    auto each = [&](auto&& f) {
        for (int k = 0; k < nk; ++k) {
            T = k ? TB : TA;
            half = nk == 1 ? -1 : k;
            std::vector<CardBuf*>& set = k ? cbh_ : cb_;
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
    auto ring = [&](int c, CardBuf& b, int width) {
        if (head) {
            sum_cards(b, width, T, b.ctl, call);
            return;
        }
        if (b.pfr.seq == UINT32_MAX) throw std::runtime_error("nano_layers: the prompt ring's sequence numbers ran out");
        pf_ring_run(b.pfr, b.dev, c, b.bo, T, ++b.pfr.seq, b.err, b.st, width, NANO_BO);
        ck(cudaGetLastError(), "prompt ring");
    };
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
    stage_marks().k = 0;
    each([&](int c, CardBuf& b, const CardW&) {
        stage_mark(mk(c), b, "start");
        nano_streams_init(b.R, b.Rs, T, b.st);
    });
    for (int l = 0; l < NL; ++l) {
        const bool moe = nano_moe(l), ffn = !nano_noffn(l);
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[(size_t) l];
            const Write p = pending(b, w);
            const NanoRead r0{L.hc + HCW_ATTN_READ, L.attn_norm, b.x, b.xq, b.xtq, b.xtd};
            const NanoRead r1 = moe ? NanoRead{L.hc + HCW_MOE_READ, L.pre_exp_norm, b.sx, b.sq, b.stq, b.std_} : NanoRead{};
            nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, r1, moe ? 2 : 1, T, eps, b.st);
            stage_mark(mk(c), b, "streams");
            if (moe) {   // the routed experts on st2 beside the mixer: they read the MoE read, write bo's latent part
                side_begin(b, T);
                routed_partial(b, w, L, l, !head, m_.expert_scale, T, mk(c));
                side_end(b, T);
            }
            // a prompt pass's second chunk: its mixer once the first chunk's has run (that wrote the state and history it
            // reads, the K/V before its rows); the first chunk marks it
            cudaEvent_t pass_ev = half >= 0 ? cb_[c]->pass_ev[(size_t) l] : nullptr;
            if (nano_mqa(l)) {
                if (half == 1) ck(cudaStreamWaitEvent(b.st, pass_ev, 0), "pass wait");
                if (half == 1) stage_mark(mk(c), b, "pass wait");
                mqa_partial(b, w, L, nano_slot(l), b.ctl, rows_of(b), m_.eps_ln, T, mk(c));
                if (half == 0) ck(cudaEventRecord(pass_ev, b.st), "pass mark");
                stage_mark(mk(c), b, "mqa");
            } else {
                mv(b, L.g_in, b.xq, b.gin, L.g_in.n_out, T);
                stage_mark(mk(c), b, "gdp in");
                if (half == 1) ck(cudaStreamWaitEvent(b.st, pass_ev, 0), "pass wait");
                if (half == 1) stage_mark(mk(c), b, "pass wait");
                gdn(b, w, L, l);
                if (half == 0) ck(cudaEventRecord(pass_ev, b.st), "pass mark");
                stage_mark(mk(c), b, "gdp core");
                mv(b, L.g_out, b.xq, b.bo, NANO_BO, T);
                stage_mark(mk(c), b, "gdp out");
            }
            if (moe) {
                side_join(b, T);
                stage_mark(mk(c), b, "routed experts (wait)");
            }
            ring(c, b, moe ? NANO_BO : N);
            stage_mark(mk(c), b, "ring");
        });
        ++call;
        dd("attn_out", l, cb_[0]->bo, NANO_BO);
        pl = l, pffn = false;
        if (!ffn) continue;
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[(size_t) l];
            const Write p = pending(b, w);
            const NanoRead r0{L.hc + HCW_FFN_READ, L.ffn_norm, b.x, b.xq, b.xtq, b.xtd};
            nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, NanoRead{}, 1, T, eps, b.st);
            stage_mark(mk(c), b, "streams");
            if (moe) {   // latent_up on st2 beside the shared expert: it reads the summed latent, writes lato
                side_begin(b, T);
                latent_up(b, L, T, eps);
                side_end(b, T);
                ffn_slice(b, L.sh_up, L.sh_dn, T);
                stage_mark(mk(c), b, "shared expert");
                side_join(b, T);
                stage_mark(mk(c), b, "latent up (wait)");
            } else {
                ffn_slice(b, L.d_up, L.d_dn, T);
                stage_mark(mk(c), b, "dense ffn");
            }
            ring(c, b, N);
            stage_mark(mk(c), b, "ring");
        });
        ++call;
        dd("ffn_out", l, cb_[0]->bo, NANO_BO);
        pl = l, pffn = true;
    }
    each([&](int c, CardBuf& b, const CardW& w) {
        const Write p = pending(b, w);
        const NanoRead r0{w.hc_head, w.out_norm, b.hfin, b.xq, b.xtq, b.xtd};
        nano_hc(b.Rs, p.mix, p.wr, b.bo, NANO_BO, p.u2, r0, NanoRead{}, 1, T, eps, b.st);
        if (!head) return;
        mv(b, w.out, b.xq, b.head_logits, w.v1 - w.v0, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.err, b.st);
        stage_mark(mk(c), b, "head");
    });
    dd("result_norm", -1, cb_[0]->hfin, N);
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
            for (const RowGroup& g : sg.groups) {
                const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[(size_t) sg.T] + g.s0,
                                  b.seg_row0[(size_t) sg.T] + g.s0, b.snap[(size_t) l], b.hsnap[(size_t) l]};
                gdp_core_segs(b.gin, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.xtq, b.xtd, gl, g.n, g.count, w.ngh, m_.eps, b.st);
            }
        },
        false);
}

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
        b.mtp_logits = dalloc<float>((size_t) std::max(1, mc.dv1 - mc.dv0));
        b.mtp_bv = dalloc<float>(1);
        b.mtp_bi = dalloc<int>(1);
        b.mtp_ctl = dalloc<int>(2);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3);
        b.mtp_tk_v = dalloc<float>(TOPK_N);
        b.mtp_tk_i = dalloc<int>(TOPK_N);
        b.mtp_tk_err = dalloc<unsigned>(1);
        b.mtp_zero = dalloc<int>(1);
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * TOPK_N);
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
void Engine::mtp_enqueue(int T) {
    const float eps = m_.eps;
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
        mqa_partial(b, w, L, NANO_SLOTS - 1, b.mtp_ctl, LaneRows{}, m_.eps_ln, T);
        routed_partial(b, w, L, -1, false, m_.expert_scale, T);
        sum_cards(b, NANO_BO, T, b.mtp_ctl, 0);
    });
    each([&](int, CardBuf& b, const CardW&, const MtpCard& mc) {
        const LayerW& L = mc.L;
        ck(cudaMemcpyAsync(b.mtp_res, b.mtp_x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, b.st), "draft res");
        nano_add(b.mtp_res, N, b.bo, NANO_BO, N, T, b.st);
        latent_up(b, L, T, eps);
        nano_rms(b.mtp_res, N, L.ffn_norm, b.x, N, N, T, eps, b.st);
        quantize_q8_1(b.x, b.xq, N, T, b.st);
        ffn_slice(b, L.sh_up, L.sh_dn, T);
        sum_cards(b, N, T, b.mtp_ctl, 1);
    });
    each([&](int, CardBuf& b, const CardW&, const MtpCard& mc) {
        const int nv = mc.dv1 - mc.dv0;
        nano_add(b.mtp_res, N, b.bo, NANO_BO, N, T, b.st);
        nano_add(b.mtp_res, N, b.lato, N, N, T, b.st);
        nano_rms(b.mtp_res, N, mc.head_norm, b.mtp_out, N, N, T, eps, b.st);
        quantize_q8_1(b.mtp_out + (size_t) (T - 1) * N, b.xq, N, 1, b.st);
        mv(b, mc.head, b.xq, b.mtp_logits, nv, 1);
        penalize_row(b.mtp_logits, nv, b.mtp_pen, b.mtp_pen_par, b.st);
        argmax(b.mtp_logits, nv, 1, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.err, b.st);
    });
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
    std::vector<std::pair<std::string, double>> by;
    double total = 0;
    for (size_t i = 1; i < s.k; ++i) {
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, s.ev[i - 1], s.ev[i]), "stage time");
        total += ms;
        auto it = std::find_if(by.begin(), by.end(), [&](const auto& p) { return p.first == s.name[i]; });
        if (it == by.end()) by.emplace_back(s.name[i], ms);
        else it->second += ms;
    }
    std::fprintf(stderr, "stages of the last window (card 0, %.3f ms):", total);
    for (const auto& [n, ms] : by) std::fprintf(stderr, " %s %.3f;", n.c_str(), ms);
    std::fprintf(stderr, "\n");
}

}  // namespace fnx
