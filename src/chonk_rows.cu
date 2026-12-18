// The batched prompt pass: Forward::rows() runs the trunk for a chunk of T = 1..64 tokens per weight read, where
// Forward::token() runs it one token at a time. It lives in its own translation unit so the decode path
// (chonk_forward.cu) is untouched. Being a member function it reaches the forward's loaded slices, its buffers and
// its cross-card sum directly -- no loader, no second set of weights -- and only the row kernels are new
// (chonk_rows.cuh).
//
// The order is chonk_forward.cu's token(), stage for stage, and every kernel is the decode path's own or a row twin
// whose per-row arithmetic was copied exactly (chonk_rows.cuh says why that matters). So for a chunk [pos0, pos0+T)
// the values are the ones T token() calls would have produced: the batched Q8 matmuls are bit identical to the
// per-token ones, the GDN step runs once per row in row order (the state after row t is the state before row t + 1),
// attention appends and attends per row with n_tok = 1 (so a row's split count, and therefore its rounding, is the
// one-token path's), the router and the MXFP4 experts run per row, and the cross-card sums add the same two floats
// per element. Only the head runs for the last row alone: a chunk's earlier logits are never read by a caller, and
// the head is a third of a token's weight traffic.
//
// What a chunk buys: each weight is read once for T activation rows instead of once per row. The Q8 tensors (the
// mixer's ten GDN projections, the attention projections, the FF down/up, the latent and shared-expert projections,
// the dense FF) are the bulk of a token's bytes and drop by up to 64x. The routed MXFP4 experts cannot be read once:
// each row selects 10 of 512 experts, so a chunk of T rows touches 512 * (1 - (1 - 1/512)^(10 T)) distinct experts
// -- 138 of 160 selections at T = 16 (no saving), 322 of 640 at T = 64, 505 of 2560 at T = 256 (5x fewer bytes per
// row than the per-row path). So a wide chunk is what makes the expert traffic amortize at all. The sorted
// per-expert GEMM over the chunk lives in chonk_moe_chunk.cuh: one CTA per distinct expert stages that expert's whole
// activation tile and walks its rows once, so the expert bytes fall from 10 T experts' worth to the union's, and its
// per-row arithmetic is moe_fused's bit for bit. It is what the chunk runs by default (CHONK_MOE_CHUNK=0 keeps the
// fused loop, and so does a shape outside the union's path).
//
// The chunk width is kRowsMax (64) rows, or the widest this device's scratch could hold (16 when the 64-row set does
// not fit), and CHONK_ROWS_T caps it for an A/B. CHONK_ROWS_PROF=1 times the stages of a chunk on each card's stream
// and prints them; CHONK_ROWS_LOGITS=path writes every row's logits for the per-row exactness check.

#include "chonk_forward.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "chonk_attn.cuh"
#include "chonk_attn_gather_fused.cuh"
#include "chonk_attn_mma.cuh"
#include "chonk_dsa.cuh"
#include "chonk_elem.cuh"
#include "chonk_elem_fused.cuh"
#include "chonk_gdp_batch.cuh"
#include "chonk_gdp_chunk.cuh"
#include "chonk_gdp_fast.cuh"
#include "chonk_head.cuh"
#include "chonk_moe_chunk.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_q8.cuh"
#include "chonk_ring.cuh"
#include "chonk_rows.cuh"
#include "chonk_router.cuh"

namespace fnx::chonk {

long rows_launches = 0;

namespace {

constexpr int N = ELEM_N;
constexpr int LAT = 768;
constexpr int kRowsMax = 64;      // rows per chunk: the batch kernels' widest template
constexpr int kRowsLite = 16;     // what a device gets when the 64-row scratch does not fit
constexpr int kGuMax = 12288;  // the widest FF up slice a row can need (a dense layer's full ff_dense)
constexpr int kHd = CHONK_ATTN_HDIM;
constexpr int kAttRow = CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
constexpr int S = kGdpS;
constexpr int GS = kGdpState;   // [kGdpS][kGdpV]: columns 64..127 of the state are dead

[[noreturn]] void rbad(const std::string& s) { throw std::runtime_error("chonk rows: " + s); }

void rck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) rbad(std::string(what) + ": " + cudaGetErrorString(e));
}

// Where a chunk's time goes, under CHONK_ROWS_PROF=1: a cudaEvent pair around each stage on its card's stream, summed
// over the chunk's layers and chunks, then set against the wall clock the chunk took. What the phases do not account
// for is host time between launches, which is the launch overhead a wider chunk exists to cut. Nothing here runs
// unless the variable is set.
enum RPhase { P_EMB, P_PREP, P_ATTN, P_GDN, P_RING, P_MOE, P_SH, P_DENSE, P_WRITE, P_HEAD, P_COUNT };
const char* const kPhaseName[P_COUNT] = {"embed", "prep", "attn",  "gdn",   "ring", "moe",
                                         "shared", "dense", "write", "head"};

struct RProf {
    bool on = false;
    struct Pair {
        int dev, phase;
        cudaEvent_t a, b;
    };
    std::vector<Pair> ev;
    int pend[16][P_COUNT];
    long l0[16][P_COUNT];
    double ms[16][P_COUNT];
    long launches[16][P_COUNT];
    std::chrono::steady_clock::time_point t0;
    int chunks = 0, tokens = 0;

    RProf() {
        const char* e = std::getenv("CHONK_ROWS_PROF");
        on = e != nullptr && e[0] != '\0' && e[0] != '0';
        for (int d = 0; d < 16; ++d) {
            for (int p = 0; p < P_COUNT; ++p) {
                pend[d][p] = -1;
                l0[d][p] = 0;
                ms[d][p] = 0.0;
                launches[d][p] = 0;
            }
        }
    }

    void begin(int dev, int phase, cudaStream_t st) {
        if (!on) return;
        cudaSetDevice(dev);
        cudaEvent_t a = nullptr;
        if (cudaEventCreateWithFlags(&a, cudaEventDefault) != cudaSuccess || cudaEventRecord(a, st) != cudaSuccess) {
            cudaGetLastError();
            if (a != nullptr) cudaEventDestroy(a);
            return;
        }
        pend[dev][phase] = (int) ev.size();
        l0[dev][phase] = rows_launches;
        ev.push_back(Pair{dev, phase, a, nullptr});
    }

    void end(int dev, int phase, cudaStream_t st) {
        if (!on) return;
        cudaSetDevice(dev);
        const int i = pend[dev][phase];
        if (i < 0) return;
        pend[dev][phase] = -1;
        Pair& p = ev[(size_t) i];
        launches[dev][phase] += rows_launches - l0[dev][phase];
        if (cudaEventCreateWithFlags(&p.b, cudaEventDefault) != cudaSuccess || cudaEventRecord(p.b, st) != cudaSuccess) {
            cudaGetLastError();
            p.b = nullptr;
        }
    }

    // Sums the pairs into per-device per-phase totals and prints them against the wall clock rows() spent.
    void report() {
        if (!on) return;
        for (const Pair& p : ev) {
            cudaSetDevice(p.dev);
            float m = 0.0f;
            if (p.b != nullptr && cudaEventSynchronize(p.b) == cudaSuccess &&
                cudaEventElapsedTime(&m, p.a, p.b) == cudaSuccess)
                ms[p.dev][p.phase] += (double) m;
            cudaEventDestroy(p.a);
            if (p.b != nullptr) cudaEventDestroy(p.b);
        }
        ev.clear();
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
        double dev[P_COUNT] = {}, busy = 0;
        long nl[P_COUNT] = {};
        for (int p = 0; p < P_COUNT; ++p) {
            for (int d = 0; d < 16; ++d) dev[p] = std::max(dev[p], ms[d][p]);   // the cards run side by side
            busy += dev[p];
        }
        for (int p = 0; p < P_COUNT; ++p)
            for (int d = 0; d < 16; ++d) nl[p] += launches[d][p];
        std::printf("rows prof: %d chunk(s), %d tok, wall %.1f ms (%.2f ms/tok)\n", chunks, tokens, wall,
                    tokens > 0 ? wall / tokens : 0.0);
        for (int p = 0; p < P_COUNT; ++p)
            if (dev[p] > 0.0)
                std::printf("  %-7s %8.1f ms %5.1f%%  %5ld launch(es)  %.1f us each\n", kPhaseName[p], dev[p],
                            wall > 0 ? 100.0 * dev[p] / wall : 0.0, nl[p],
                            nl[p] > 0 ? 1e3 * dev[p] / (double) nl[p] : 0.0);
        std::printf("  %-7s %8.1f ms %5.1f%%  (wall - device busy: host time between launches)\n", "host",
                    wall - busy, wall > 0 ? 100.0 * (wall - busy) / wall : 0.0);
        std::fflush(stdout);
        for (int d = 0; d < 16; ++d)
            for (int p = 0; p < P_COUNT; ++p) {
                ms[d][p] = 0.0;
                launches[d][p] = 0;
            }
        chunks = 0;
        tokens = 0;
    }
};

RProf& rows_prof() {
    static RProf p;
    return p;
}

// One device's row scratch: the T-row twins of CardState's per-token buffers. Allocated on first use and kept, as the
// forward's own quantized-activation scratch is kept (quant_act in chonk_forward.cu): one Forward drives a device at
// a time, which is what a serve process and the test's two sequential runs are. cap is the row count this device gave
// us -- kRowsMax, or kRowsLite when the wide set did not fit -- and no chunk is ever wider.
struct RowsBuf {
    int ld = 0;                    // the GDN conv row's width this device's card holds
    int cap = 0;                   // rows of scratch this device holds
    float* x = nullptr;            // [T][3N] the residual streams, stream-major inside a row
    float* m = nullptr;            // [T][N] a read's weighted stream sum
    float* cur = nullptr;          // [T][N] a read after its RMS norm
    float* sc = nullptr;           // [T][N] the MoE shortcut (the pre-attention read, normed)
    float* upd = nullptr;          // [T][N] a stage's partial, then the cards' sum
    float* sh = nullptr;           // [T][N] the shared expert's local partial
    float* gu = nullptr;           // [T][kGuMax] an FF up projection's local rows, then the activation
    float* ln = nullptr;           // [T][768] the routed latent after ffn_routed_norm
    float* latent = nullptr;       // [T][768] the latent down projection
    float* q = nullptr;            // [T][4096] the attention query, this card's heads filled, the rest zero
    float* k = nullptr;            // [T][256]
    float* v = nullptr;            // [T][256]
    float* att = nullptr;          // [T][4096] the attention output, head-major
    float* alph = nullptr;         // [T][24] ssm_alpha x
    float* bet = nullptr;          // [T][72] ssm_beta x
    float* zg = nullptr;           // [T][768] attn_gate x
    float* gdp_y = nullptr;        // [T][768] the mixer's output
    float* gwin = nullptr;         // [T + 6][ld]: rows 0..2 the history, 3..T+2 the chunk's rows, T+3.. scratch
    q8_1_block* xq_n = nullptr;    // [T][N / 32]
    q8_1_block* xq_s = nullptr;    // [T][N / 32]
    q8_1_block* xq_lat = nullptr;  // [T][768 / 32]
    q8_1_block* xq_gu = nullptr;   // [T][kGuMax / 32]
    q8_1_block* xq_att = nullptr;  // [T][4096 / 32]
    float* ring_send = nullptr;    // [2][T][N] the cross-card sum's slots
    unsigned* ring_flag = nullptr; // [2] the exchange's tag words
    unsigned* ring_tag = nullptr;  // [1] the tag the last exchange left (the kernel advances it)
    unsigned* ring_cnt = nullptr;  // [2] the arrival counters a multi-block exchange uses
    int* ids = nullptr;            // [T][10] the router's selection
    float* wts = nullptr;          // [T][10] the router's weights
    float* prob = nullptr;         // [T][512] the router's scores
    float* sel = nullptr;          // [T][512]
    float* att_ws = nullptr;       // [T][ATTN_MMA_MAXSPLIT] chonk_attn_mma's split buffers for a chunk-wide call
    int nff = 0;                   // the width of the union's per-pair buffers (a card's widest expert up slice)
    float* moe_u_gu = nullptr;     // [kRowsMax * 10][nff] chonk_moe_chunk's per-pair up activations
    float* moe_u_y = nullptr;      // [kRowsMax * 10][LAT] chonk_moe_chunk's per-pair down rows
    int* moe_u_hist = nullptr;     // chonk_moe_chunk's job table (moe_chunk::hist_ints(kRowsMax * 10) ints)
};

void rows_free(RowsBuf& b) {
    void** all[] = {(void**) &b.x,        (void**) &b.m,     (void**) &b.cur,     (void**) &b.sc,
                    (void**) &b.upd,      (void**) &b.sh,    (void**) &b.gu,      (void**) &b.ln,
                    (void**) &b.latent,   (void**) &b.q,     (void**) &b.att,     (void**) &b.k,
                    (void**) &b.v,        (void**) &b.alph,  (void**) &b.bet,     (void**) &b.zg,
                    (void**) &b.gdp_y,    (void**) &b.gwin,  (void**) &b.xq_n,    (void**) &b.xq_s,
                    (void**) &b.xq_lat,   (void**) &b.xq_gu, (void**) &b.xq_att,  (void**) &b.ring_send,
                    (void**) &b.ring_flag,(void**) &b.ids,   (void**) &b.wts,     (void**) &b.prob,
                    (void**) &b.sel,      (void**) &b.att_ws, (void**) &b.ring_tag, (void**) &b.ring_cnt,
                    (void**) &b.moe_u_gu, (void**) &b.moe_u_y, (void**) &b.moe_u_hist};
    for (void** p : all) {
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
    }
    b.cap = 0;
    b.ld = 0;
    b.nff = 0;
}

// T rows of every buffer; false (after as much of it as the device gave) if one allocation was refused.
bool rows_try_alloc(RowsBuf& b, int T) {
    const int64_t t = T;
    bool ok = true;
    auto a = [&](void** p, size_t bytes) {
        if (!ok) return;
        if (cudaMalloc(p, bytes) != cudaSuccess) {
            *p = nullptr;
            cudaGetLastError();
            ok = false;
        }
    };
    a((void**) &b.x, t * 3 * N * sizeof(float));
    for (float** p : {&b.m, &b.cur, &b.sc, &b.upd, &b.sh}) a((void**) p, t * N * sizeof(float));
    a((void**) &b.gu, t * kGuMax * sizeof(float));
    for (float** p : {&b.ln, &b.latent, &b.zg, &b.gdp_y}) a((void**) p, t * LAT * sizeof(float));
    a((void**) &b.q, t * kAttRow * sizeof(float));
    a((void**) &b.att, t * kAttRow * sizeof(float));
    for (float** p : {&b.k, &b.v}) a((void**) p, t * kHd * sizeof(float));
    a((void**) &b.alph, t * 24 * sizeof(float));
    a((void**) &b.bet, t * 72 * sizeof(float));
    a((void**) &b.xq_n, t * (N / Q8_0_QK) * sizeof(q8_1_block));
    a((void**) &b.xq_s, t * (N / Q8_0_QK) * sizeof(q8_1_block));
    a((void**) &b.xq_lat, t * (LAT / Q8_0_QK) * sizeof(q8_1_block));
    a((void**) &b.xq_gu, t * (kGuMax / Q8_0_QK) * sizeof(q8_1_block));
    a((void**) &b.xq_att, t * (kAttRow / Q8_0_QK) * sizeof(q8_1_block));
    a((void**) &b.ring_send, 2 * t * N * sizeof(float));
    a((void**) &b.ring_flag, 2 * sizeof(unsigned));
    a((void**) &b.ring_tag, sizeof(unsigned));
    a((void**) &b.ring_cnt, 2 * sizeof(unsigned));
    a((void**) &b.ids, t * 10 * sizeof(int));
    a((void**) &b.wts, t * 10 * sizeof(float));
    a((void**) &b.prob, t * CHONK_ROUTER_MAX * sizeof(float));
    a((void**) &b.sel, t * CHONK_ROUTER_MAX * sizeof(float));
    a((void**) &b.att_ws, chonk_attn_mma_workspace(T, ATTN_MMA_MAXSPLIT));
    return ok;
}

RowsBuf* rows_buf(int dev, int ld) {
    static RowsBuf all[16];
    if (dev < 0 || dev >= 16) rbad("device " + std::to_string(dev));
    RowsBuf& b = all[dev];
    if (b.x != nullptr && b.ld >= ld) return &b;
    int saved = 0;
    rck(cudaGetDevice(&saved), "cudaGetDevice");
    rck(cudaSetDevice(dev), "cudaSetDevice");
    if (b.x == nullptr) {
        // the wide set first: a card that refuses it (a 16 GB card already holding its share of the weights) gets the
        // 16-row scratch the chunk was capped at before, which is what "the existing path as the fallback" means.
        // CHONK_ROWS_ALLOC overrides the first attempt's row count -- a smaller one to check the wide path against the
        // narrow one, a bigger one to make the refusal happen on a card with room to spare.
        int cap = kRowsMax;
        if (const char* e = std::getenv("CHONK_ROWS_ALLOC")) {
            const int v = std::atoi(e);
            if (v > 0) cap = v;
        }
        if (!rows_try_alloc(b, cap)) {
            rows_free(b);
            cap = kRowsLite;
            if (!rows_try_alloc(b, cap)) {
                rows_free(b);
                rck(cudaSetDevice(saved), "cudaSetDevice");
                rbad("rows scratch: even " + std::to_string(kRowsLite) + " rows do not fit on device " +
                     std::to_string(dev));
            }
        }
        b.cap = cap;
        // the query rows outside this card's heads are never written and are read (as zeros) by the attention kernel,
        // exactly as the decode path's memset-zero CardState::q is
        rck(cudaMemset(b.q, 0, (size_t) cap * kAttRow * sizeof(float)), "rows q zero");
        rck(cudaMemset(b.ring_flag, 0, 2 * sizeof(unsigned)), "rows flags");
        rck(cudaMemset(b.ring_tag, 0, sizeof(unsigned)), "rows tag");
        rck(cudaMemset(b.ring_cnt, 0, 2 * sizeof(unsigned)), "rows counts");
    }
    if (b.gwin == nullptr || b.ld < ld) {
        if (b.gwin != nullptr) cudaFree(b.gwin);
        rck(cudaMalloc((void**) &b.gwin, (size_t) (b.cap + 6) * ld * sizeof(float)), "rows gwin");
        b.ld = ld;
    }
    rck(cudaSetDevice(saved), "cudaSetDevice");
    return &b;
}

// A packed slice's two planes (chonk_q8_pack.cuh), the same carve the forward's pack_view does.
q8_pack_view pack_view(const Lin& L) {
    return q8_pack_carve(const_cast<void*>(L.w), L.n_out * (L.n_in / Q8P_QK));
}

// One Q8 slice times n_rows quantized activation rows, written at the pointer's offset inside each output row
// (`ystride` apart): the decode path's matvec_q/matvec, for a whole chunk. Both weight layouts are dispatched as
// matvec_q does -- 34-byte blocks (the GDN projections, which gdp_mix's descriptor launch reads) and the packed arena
// everything else moved to.
void rows_mm(const Lin& L, const q8_1_block* xq, float* y, int n_rows, int ystride, cudaStream_t st) {
    if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0) rbad("rows matmul on an empty slice");
    if (L.type == T_Q8_0) {
        rows_q8_mm((const q8_0_block*) L.w, xq, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
    } else if (L.type == T_Q8_PACK) {
        // no width limit here: the activation rows are the caller's (N wide for the trunk's, kGuMax for a dense layer's
        // ff), and a 6144-wide down projection is the same packed layout as a 3072-wide one
        rows_q8p_mm(pack_view(L), xq, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
    } else {
        rbad("rows matmul of a " + type_name(L.type) + " tensor: the batched path reads Q8");
    }
}

// The same with the activation still f32, for the slices wider than a q8_1 scratch: matvec's T_Q8_PACK fallback (the
// dense FFN's and the shared expert's down projections), q8_pack_matvec_f32's arithmetic per row.
//
// This is exact -- token() takes it for the same slices -- and it is also the slowest stage of the batched pass: the
// f32 path is instruction bound (one fmaf per weight byte), so 16 rows cost what one did and the chunk never helps it
// (807 us a call at T=16, ~5.8% of the chunk). Quantising the activation instead (rows_q8p_mm over the same 6144-wide
// slice, which rows_mm above allows) measures +9.9% end to end at T=64 -- 283.1 -> 311.1 tok/s on 1024 tokens -- but
// it is a different sum from token()'s: int8 activations are ~0.4% each and 32 layers of that compound, measured at up
// to 3.3 in the logits with one top-1 flip in a 64-row chunk (tools/chonk_rows64 --check --skip 100). Over the 5e-4
// bar, so the down projections stay f32 and the q8 form stays a documented lever for a caller who accepts it.
void rows_mm_f32(const Lin& L, const float* x, int xstride, float* y, int n_rows, int ystride, cudaStream_t st) {
    if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0) rbad("rows f32 matmul on an empty slice");
    if (L.type != T_Q8_PACK)
        rbad("rows f32 matmul of a " + type_name(L.type) + " tensor: only the packed arena takes f32 activations");
    rows_q8p_f32_mm(pack_view(L), x, xstride, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
}

// One GDN layer's ten projections over T rows and then its state stepped once per row, in row order: gdp_mix's
// descriptor set as T-row matmuls into the chunk's conv rows, then gdp_groups_step_fast with each row's window and
// gates (the same kernel and arguments gdp_mix builds), and the history the chunk leaves in win[0..2].
void rows_gdp(CardState& b, const LayerW& w, RowsBuf& rb, int l, int T, float eps, cudaStream_t st) {
    const int ld = (int) b.ld, ng = b.ngroup;
    const int64_t ldo = (int64_t) ld;
    const int64_t win = (int64_t) l * 4 * ldo;
    const float* gates = b.gdp_gates + (int64_t) l * 2 * 24;   // [layer][2][24]: dt, then a
    rck(cudaMemcpyAsync(rb.gwin, b.win + win, (size_t) 3 * ldo * sizeof(float), cudaMemcpyDeviceToDevice, st),
        "rows gdp history");
    float* row3 = rb.gwin + 3 * ldo;
    rows_mm(w.wq, rb.xq_n, row3, T, ld, st);
    for (int r = 0; r < 3; ++r)
        rows_mm(w.wk_seg[r], rb.xq_n, row3 + b.kbase + (int64_t) r * ng * S, T, ld, st);
    for (int r = 0; r < 3; ++r)
        rows_mm(w.wv_seg[r], rb.xq_n, row3 + b.vbase + (int64_t) r * ng * kGdpV, T, ld, st);
    rows_mm(w.wg, rb.xq_n, rb.zg, T, LAT, st);
    rows_mm(w.alpha_w, rb.xq_n, rb.alph, T, 24, st);
    rows_mm(w.beta_w, rb.xq_n, rb.bet, T, 72, st);
    GdpGroupsArgs a{};
    a.conv_win = rb.gwin;
    a.conv_w = w.conv_w;
    a.ldw = a.ld = ld;
    a.q = 0;
    a.q_stride = S;
    a.k = (int) b.kbase;
    a.k_stride = S;
    a.k_step = ng * S;
    a.v = (int) b.vbase;
    a.v_stride = kGdpV;
    a.v_step = ng * kGdpV;
    a.alpha = rb.alph + b.group0;
    a.alpha_stride = 1;
    a.dt = gates;
    a.dt_stride = 1;
    a.a = gates + 24;
    a.a_stride = 1;
    a.beta = rb.bet + b.group0;
    a.beta_stride = 1;
    a.beta_step = 24;
    float* state = b.state + (int64_t) l * ng * GS;
    a.state = state;
    a.state_out = state;
    a.z = rb.zg;
    a.nw = w.ssm_norm;
    a.eps_norm = eps;
    a.y = rb.gdp_y;
    a.hist_out = rb.gwin + (int64_t) (T + 3) * ldo;   // scratch: the row's window already holds these rows
    a.mixed = nullptr;
    // One launch for the chunk (chonk_gdp_chunk.cuh's gdp_groups_rows): a group's state columns are independent, so a
    // CTA per group steps the T rows itself with the per-row code's own arithmetic -- bit-identical to the T calls
    // below, which measured 64 dependent 12-CTA launches a layer (2446.7 ms of 8929.2 ms at T=64, 13.2 us a launch).
    // CHONK_GDP_ROWS=0 keeps the loop for an A/B.
    if (gdpchunk::gdp_rows_on()) {
        gdpchunk::GdpRowsArgs ra{};
        ra.row = a;
        ra.T = T;
        ra.conv_row = ld;
        ra.alpha_row = 24;
        ra.beta_row = 72;
        ra.z_row = LAT;
        ra.y_row = LAT;
        ++rows_launches;
        rck(gdpchunk::gdp_groups_rows(ra, ng, st), "gdp_groups_rows");
    } else {
        for (int t = 0; t < T; ++t) {
            GdpGroupsArgs r = a;
            r.conv_win = a.conv_win + (int64_t) t * ld;
            r.alpha = a.alpha + (int64_t) t * 24;
            r.beta = a.beta + (int64_t) t * 72;
            r.z = a.z + (int64_t) t * LAT;
            r.y = a.y + (int64_t) t * LAT;
            ++rows_launches;
            rck(gdpfast::gdp_groups_step_fast(r, ng, st), "gdp_groups_step_fast");
        }
    }
    rck(cudaMemcpyAsync(b.win + win, rb.gwin + (int64_t) T * ldo, (size_t) 3 * ldo * sizeof(float),
                        cudaMemcpyDeviceToDevice, st), "rows gdp history out");
    rows_q8_quant(rb.gdp_y, LAT, rb.xq_lat, (int) w.wo.n_in, T, st);
    rows_mm(w.wo, rb.xq_lat, rb.upd, T, N, st);
}

// One attention layer's q/k/v projections over T rows, one append and one attend per row, then attn_output. The
// attend is a one-token call per row (n_tok = 1), so a row's split count -- and therefore its rounding -- is the
// decode path's; the Q/K/V projection matmuls are the ones a chunk shares. Each row attends as token()'s attn_mix
// does at its position: dense, and the indexer's key for the row written (chonk_dsa_key on the normed activation),
// below CHONK_ATTN_MAXPOS; from there up the indexer's selected attention -- chonk_dsa_step_fused (which also writes
// the row's key) into the card's ids, then chonk_attn_gather_mma over the kept K/V columns, the decode path's own two
// calls. A chunk that straddles CHONK_ATTN_MAXPOS takes the dense path for its rows below it and the selected path
// for the rest, which is the split at the boundary and needs no second pass: the rows are append-then-attend in row
// order either way, and no row reads a position after its own.
void rows_attn(CardState& b, const LayerW& w, RowsBuf& rb, int slot, int pos0, int T, int max_pos, bool dsa,
               cudaStream_t st) {
    rows_mm(w.wq, rb.xq_n, rb.q + (int64_t) b.head0 * kHd, T, kAttRow, st);
    rows_mm(w.wk, rb.xq_n, rb.k, T, kHd, st);
    rows_mm(w.wv, rb.xq_n, rb.v, T, kHd, st);
    const size_t ce = chonk_attn_cache_elems(max_pos);
    __half* kc = b.kc + (size_t) slot * ce;
    __half* vc = b.vc + (size_t) slot * ce;
    chonk_dsa_weights iw{};
    if (dsa) {
        iw.wk = w.idx.wk;
        iw.gk = w.idx.gk;
        iw.bk = w.idx.bk;
        iw.wq_b = w.idx.wq_b;
        iw.gq = w.idx.gq;
        iw.bq = w.idx.bq;
        iw.wproj = w.idx.wproj;
    }
    // The kept count is the constant the top-k returns once a position reaches CHONK_ATTN_MAXPOS, exactly as
    // attn_mix's selected branch states it; a chunk that takes this path has pos >= CHONK_ATTN_MAXPOS, so
    // min(pos + 1, TOPK) is TOPK and the ids list is full.
    static_assert(CHONK_DSA_TOPK == CHONK_ATTN_MAXPOS, "the kept count is the compact cache's row stride");
    // The rows' K/V first: a row's attention reads only positions up to its own, so the appends have no order that
    // matters and the cache is complete before anything reads it.
    for (int t = 0; t < T; ++t) {
        ++rows_launches;
        chonk_attn_append(kc, vc, rb.k + (int64_t) t * kHd, rb.v + (int64_t) t * kHd, pos0 + t, max_pos, st);
    }
    // The rows below CHONK_ATTN_MAXPOS are one batched call: the kernel is gridded (split, token) and gives token tt the
    // causal range 0..pos0+tt, so a chunk of them is the same blocks as T one-token calls in a sixty-fourth of the
    // launches. The split count is the chunk's (ceil((pos0 + nd) / ATTN_MMA_CH)) rather than a row's own, and splits
    // are absolute windows of ATTN_MMA_CH positions, so a row the chunk gives more splits than token() would still
    // sum the same non-empty windows in the same ascending order -- the extra ones are empty, contribute exp(-inf-mx)
    // = 0 to the normaliser and are skipped by the fold's add. Measured: 64 of 64 rows bit-identical (tools/
    // chonk_rows64 --check), including a chunk that straddles a 128-position boundary.
    int nd = 0;
    while (nd < T && !(dsa && pos0 + nd >= CHONK_ATTN_MAXPOS)) ++nd;
    if (nd > 0) {
        ++rows_launches;
        chonk_attn_mma(rb.q, kc, vc, pos0, pos0 + nd, max_pos, nd, rb.att, rb.att_ws, st);
    }
    // the indexer's keys for those rows: token() writes them after its own attend, and no row reads a position past
    // its own, so writing the whole dense stretch before the selected rows is the same order the cache sees
    if (dsa) {
        for (int t = 0; t < nd; ++t) {
            ++rows_launches;
            chonk_dsa_key(rb.cur + (int64_t) t * N, iw, w.idx_kc + (size_t) (pos0 + t) * CHONK_DSA_KEYDIM, b.dsa_work,
                          st);
        }
    }
    // ...and the rows at or above it take the indexer's selected attention, one row at a time as token() does: its
    // query, its scores over the keys so far and its top-k into the card's ids, then the kept cache columns read by id
    // -- dependent launches, so those rows run one after another while every stage around them stays batched
    for (int t = nd; t < T; ++t) {
        const int pos = pos0 + t;
        ++rows_launches;
        chonk_dsa_step_fused(rb.cur + (int64_t) t * N, w.idx_kc, max_pos, pos, iw, b.dsa_mask, b.dsa_ids, b.dsa_n,
                             b.dsa_work, st);
        ++rows_launches;
        chonk_attn_gather_mma(rb.q + (int64_t) t * kAttRow, kc, vc, max_pos, b.dsa_ids, CHONK_DSA_TOPK,
                              rb.att + (int64_t) t * kAttRow, b.att_ws, st);
    }
    rows_q8_quant(rb.att + (int64_t) b.head0 * kHd, kAttRow, rb.xq_att, (int) w.wo.n_in, T, st);
    rows_mm(w.wo, rb.xq_att, rb.upd, T, N, st);
}

// The cross-card sum for a chunk, in chonk_ring.cuh's measured shape: publish the chunk's rows into the PEER's slot,
// release-store the tag into the PEER's flag word, poll our OWN flag (a local L2 read rather than a read across the
// link), then add the peer's slot back out of local memory. A row sits `stride` floats from the next in upd (the MoE's
// 768-wide latent partials live in the first 768 floats of N-wide rows) and n floats from the next in the packed slot.
//
// What the one-block pull kernel it replaces cost: 46.7 us an exchange at T=16 (196 KB), twice a layer for 32 layers,
// 8.4% of a 2048-token chunk's time, and near the link's two-trip floor rather than its bandwidth -- in the decode
// path's 12 KB exchange 15.3 us of it was the round trip for the tag, and this shape takes the tag off the link (that
// exchange went 15.3 -> 9.3 us on it). One float add per element in the pull kernel's order, so the sum is
// bit-identical to it.
template <int BLOCKS, int THREADS>
__global__ __launch_bounds__(THREADS) void rows_ring_push_kernel(float * __restrict__ upd,
                                                                 float * __restrict__ send_base,
                                                                 float * __restrict__ recv_base,
                                                                 unsigned * __restrict__ sig_out,
                                                                 const volatile unsigned * sig_in,
                                                                 unsigned * __restrict__ cnt_base,
                                                                 unsigned * __restrict__ tagw, int n_rows, int n,
                                                                 int stride) {
    // The tag lives on the device and the kernel advances it (chonk_ring.cuh's dev_seq): an exchange is a barrier, so
    // the two cards' words stay in step and slot = tag & 1 alternates between the chunk's two slots.
    const unsigned tag = tagw[0] + 1u;
    const unsigned slot = tag & 1u;
    float * send = send_base + (size_t) slot * n_rows * n;
    float * recv = recv_base + (size_t) slot * n_rows * n;
    unsigned * cnt = cnt_base + slot;
    unsigned * sig_o = sig_out + slot;
    const volatile unsigned * sig_i = sig_in + slot;
    const int gid = (int) blockIdx.x * THREADS + (int) threadIdx.x;
    constexpr int STR = BLOCKS * THREADS;
    const int n4 = n / 4;
    for (int r = 0; r < n_rows; ++r) {
        const float4 * u4 = reinterpret_cast<const float4 *>(upd + (size_t) r * stride);
        float4 * s4 = reinterpret_cast<float4 *>(send + (size_t) r * n);
        for (int v = gid; v < n4; v += STR) s4[v] = u4[v];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (BLOCKS == 1) {
            ring_st_release(sig_o, tag);   // covers every store the block made before the barrier
            *tagw = tag;
        } else {
            // Every block has published: the one that completes the count signals for the whole launch. The fence is
            // per block and before its arrival bump, because a bump orders nothing on its own -- without it the
            // signaller's release would cover only its own block's stores and the peer could read the other blocks'
            // rows before they landed (chonk_ring.cuh's "Thread0" form; chonk_ring.cuh's BLOCKS == 1 path skips both
            // the counter and this, since its signaller's own release does cover the one block's stores).
            __threadfence_system();
            const unsigned arrived = atomicAdd(cnt, 1u);
            if (arrived == (unsigned) (BLOCKS - 1)) {
                __threadfence_system();
                *cnt = 0u;
                ring_st_release(sig_o, tag);
                *tagw = tag;
            }
        }
        ring_wait_tag_acquire(sig_i, tag);   // the acquire orders the recv reads below after the peer's tag
    }
    __syncthreads();
    for (int r = 0; r < n_rows; ++r) {
        float4 * u4 = reinterpret_cast<float4 *>(upd + (size_t) r * stride);
        const float4 * r4 = reinterpret_cast<const float4 *>(recv + (size_t) r * n);
        for (int v = gid; v < n4; v += STR) {
            const float4 b = __ldcg(r4 + v);
            float4 a = u4[v];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            u4[v] = a;
        }
    }
}

// The launch shape: "<blocks>x<threads>" from CHONK_ROWS_RING. One block is the decode path's pick; a wide chunk has
// up to 786 KB to move each way, where more blocks put more bytes in flight for a fence and a poll each.
inline void rows_ring_push(float * upd, float * send, float * recv, unsigned * sig_out,
                           const volatile unsigned * sig_in, unsigned * cnt, unsigned * tagw, int n_rows, int n,
                           int stride, int blocks, int threads, cudaStream_t st) {
#define ROWS_RING_BT(B, T)                                                                                         \
    if (blocks == (B) && threads == (T)) {                                                                         \
        rows_ring_push_kernel<B, T><<<B, T, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n,        \
                                                     stride);                                                      \
        return;                                                                                                    \
    }
    ROWS_RING_BT(1, 512)
    ROWS_RING_BT(2, 512)
    ROWS_RING_BT(4, 512)
    ROWS_RING_BT(8, 512)
    ROWS_RING_BT(12, 256)
#undef ROWS_RING_BT
    rows_ring_push_kernel<1, 512><<<1, 512, 0, st>>>(upd, send, recv, sig_out, sig_in, cnt, tagw, n_rows, n, stride);
}

// The block count the exchange uses, CHONK_ROWS_RING="<blocks>x<threads>". Four blocks is the pick: one block of 512
// moves the wide chunk's 786 KB a byte at a time out of one SM and pays 275 us an exchange (24.5% of a T=64 chunk);
// four cut it to 116 us and the chunk to 292.8 tok/s from 283.1. Eight blocks is within noise of four (307.5 against
// 306.9, same run conditions), so the smaller grid wins.
inline void rows_ring_shape(int & blocks, int & threads) {
    blocks = 4;
    threads = 512;
    const char * e = std::getenv("CHONK_ROWS_RING");
    if (e == nullptr || e[0] == '\0') return;
    const int b = std::atoi(e);
    const char * x = std::strchr(e, 'x');
    const int t = x != nullptr ? std::atoi(x + 1) : 512;
    if (b <= 0 || t <= 0 || t > 1024) return;
    blocks = b;
    threads = t;
}

}  // namespace

void Forward::rows(const int* toks, int n) {
    if (n <= 0) return;
    // A diagnostic trace/dump is a one-token stage: run it as token() does, so this pass never changes what it shows.
    if (trace_ || dump_pos_ != -1) {
        for (int i = 0; i < n; ++i) token(toks[i], cur_pos_ + 1);
        return;
    }
    // A long-context model's indexer: every position's key is written -- below CHONK_ATTN_MAXPOS by chonk_dsa_key,
    // from there up by chonk_dsa_step_fused -- and a position at or above it attends by the indexer's selected ids
    // (see rows_attn).
    const bool dsa = n_attn_ > 0 && max_pos_ > CHONK_ATTN_MAXPOS;

    const Tensor& te = g_.t("token_embd.weight");
    const int nc = (int) cards_.size();
    static float* hemb = nullptr;   // [kRowsMax][3N] the chunk's embeddings, pinned
    if (hemb == nullptr)
        rck(cudaHostAlloc((void**) &hemb, (size_t) kRowsMax * 3 * N * sizeof(float), cudaHostAllocDefault),
            "rows embedding staging");

    // The chunk is as wide as the scratch allows: kRowsMax rows unless the cards gave us the 16-row set, and
    // CHONK_ROWS_T caps it for an A/B of the widths.
    int cap = kRowsMax;
    {
        const char* e = std::getenv("CHONK_ROWS_T");
        const int want = e != nullptr ? std::atoi(e) : 0;
        if (want > 0 && want < cap) cap = want;
        for (CardState& b : cards_) cap = std::min(cap, rows_buf(b.dev, (int) b.ld)->cap);
    }
    RProf& prof = rows_prof();
    if (prof.on) prof.t0 = std::chrono::steady_clock::now();
    const char* dump_path = std::getenv("CHONK_ROWS_LOGITS");

    // the cards' partials in upd[t * stride .. + width): the ring for two peers, the pinned host otherwise (as
    // sum_across)
    int ring_blocks = 1, ring_threads = 512;
    rows_ring_shape(ring_blocks, ring_threads);
    auto sum_rows = [&](int width, int T) {
        if (nc <= 1 || std::getenv("CHONK_NOSUM")) return;
        if ((width % 4) != 0) rbad("cross-card sum of " + std::to_string(width) + " values is not a float4 width");
        const int stride = N;
        const int64_t total = (int64_t) T * width;
        if (peer_ && nc == 2) {
            for (int c = 0; c < nc; ++c) {
                CardState& b = cards_[(size_t) c];
                CardState& p = cards_[(size_t) (1 - c)];
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                RowsBuf& pb = *rows_buf(p.dev, (int) p.ld);
                cudaSetDevice(b.dev);
                ++rows_launches;
                // push: my rows into the peer's slot and my tag into the peer's flag, the add out of my own slot
                rows_ring_push(rb.upd, pb.ring_send, rb.ring_send, pb.ring_flag, rb.ring_flag, rb.ring_cnt,
                               rb.ring_tag, T, width, stride, ring_blocks, ring_threads, b.stream);
            }
            return;
        }
        static float* hpart = nullptr;
        static float* hsum = nullptr;
        static size_t hcap = 0;
        static cudaEvent_t ev[16] = {};
        const size_t need = (size_t) nc * total;
        if (need > hcap) {
            if (hpart != nullptr) cudaFreeHost(hpart);
            if (hsum != nullptr) cudaFreeHost(hsum);
            hcap = need;
            rck(cudaHostAlloc((void**) &hpart, hcap * sizeof(float), cudaHostAllocDefault), "rows sum staging");
            rck(cudaHostAlloc((void**) &hsum, hcap * sizeof(float), cudaHostAllocDefault), "rows sum staging");
        }
        for (int c = 0; c < nc; ++c) {
            CardState& b = cards_[(size_t) c];
            RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
            cudaSetDevice(b.dev);
            if (ev[b.dev] == nullptr) rck(cudaEventCreateWithFlags(&ev[b.dev], cudaEventDisableTiming), "sum event");
            rck(cudaMemcpy2DAsync(hpart + (int64_t) c * total, (size_t) width * sizeof(float), rb.upd,
                                  (size_t) stride * sizeof(float), (size_t) width * sizeof(float), (size_t) T,
                                  cudaMemcpyDeviceToHost, b.stream), "rows sum D2H");
            rck(cudaEventRecord(ev[b.dev], b.stream), "rows sum event");
        }
        for (int c = 0; c < nc; ++c) {
            cudaSetDevice(cards_[(size_t) c].dev);
            rck(cudaEventSynchronize(ev[cards_[(size_t) c].dev]), "rows sum event sync");
        }
        for (int64_t i = 0; i < total; ++i) {
            float s = 0.0f;
            for (int c = 0; c < nc; ++c) s += hpart[(int64_t) c * total + i];
            hsum[i] = s;
        }
        for (int c = 0; c < nc; ++c) {
            CardState& b = cards_[(size_t) c];
            RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
            cudaSetDevice(b.dev);
            rck(cudaMemcpy2DAsync(rb.upd, (size_t) stride * sizeof(float), hsum, (size_t) width * sizeof(float),
                                  (size_t) width * sizeof(float), (size_t) T, cudaMemcpyHostToDevice, b.stream),
                "rows sum H2D");
        }
    };

    int off = 0;
    while (off < n) {
        int T = std::min(cap, n - off);
        const int pos0 = cur_pos_ + 1;
        if (pos0 + T > max_pos_) {
            T = max_pos_ - pos0;
            if (T <= 0)
                rbad("position " + std::to_string(pos0) + " beyond the cache (" + std::to_string(max_pos_) + ")");
        }
        ++prof.chunks;
        prof.tokens += T;

        // the chunk's embeddings: every card's three streams start from the dequantized token row
        for (int t = 0; t < T; ++t) {
            const int id = toks[off + t];
            if (id < 0 || id >= geo_.n_vocab) rbad("token id " + std::to_string(id));
            float* row = hemb + (size_t) t * 3 * N;
            q8_0_dequant_row((const q8_0_block*) (te.data + (size_t) id * te.row_bytes()), row, N);
            std::memcpy(row + N, row, (size_t) N * sizeof(float));
            std::memcpy(row + 2 * N, row, (size_t) N * sizeof(float));
        }
        for (CardState& b : cards_) {
            RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
            cudaSetDevice(b.dev);
            prof.begin(b.dev, P_EMB, b.stream);
            rck(cudaMemcpyAsync(rb.x, hemb, (size_t) T * 3 * N * sizeof(float), cudaMemcpyHostToDevice, b.stream),
                "rows embedding");
            prof.end(b.dev, P_EMB, b.stream);
        }

        int attn_slot = 0;
        for (int l = 0; l < geo_.n_layer; ++l) {
            const uint8_t kind = geo_.kinds[(size_t) l];
            const bool attn = (kind & ATTN) != 0;
            const bool moe = (kind & MOE) != 0;
            // the MoE shortcut is the pre-attention read; the mixer's input is the attention read
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                prof.begin(b.dev, P_PREP, b.stream);
                if (moe) {
                    rows_hc_read(rb.x, w.moe_read, rb.m, T, N, b.stream);
                    rows_rms_norm(rb.m, N, w.pre_exp_norm, rb.sc, N, T, N, geo_.eps, b.stream);
                }
                rows_hc_read(rb.x, w.hc_attn_read, rb.m, T, N, b.stream);
                rows_rms_norm(rb.m, N, w.attn_norm, rb.cur, N, T, N, geo_.eps, b.stream);
                rows_q8_quant(rb.cur, N, rb.xq_n, N, T, b.stream);
                prof.end(b.dev, P_PREP, b.stream);
                if (attn) {
                    prof.begin(b.dev, P_ATTN, b.stream);
                    rows_attn(b, w, rb, attn_slot, pos0, T, max_pos_, dsa, b.stream);
                    prof.end(b.dev, P_ATTN, b.stream);
                } else {
                    prof.begin(b.dev, P_GDN, b.stream);
                    rows_gdp(b, w, rb, l, T, geo_.eps, b.stream);
                    prof.end(b.dev, P_GDN, b.stream);
                }
            }
            prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
            sum_rows(N, T);
            prof.end(cards_[0].dev, P_RING, cards_[0].stream);
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                prof.begin(b.dev, P_WRITE, b.stream);
                rows_hc_write(rb.x, w.hc_attn_mix, w.hc_attn_write, rb.upd, rb.x, T, N, b.stream);
                prof.end(b.dev, P_WRITE, b.stream);
            }
            if (attn) ++attn_slot;
            if ((kind & (DENSE | MOE)) == 0) continue;

            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                prof.begin(b.dev, P_PREP, b.stream);
                rows_hc_read(rb.x, w.hc_ffn_read, rb.m, T, N, b.stream);
                rows_rms_norm(rb.m, N, w.ffn_norm, rb.cur, N, T, N, geo_.eps, b.stream);
                rows_q8_quant(rb.cur, N, rb.xq_n, N, T, b.stream);
                prof.end(b.dev, P_PREP, b.stream);
                prof.begin(b.dev, (kind & DENSE) != 0 ? P_DENSE : P_MOE, b.stream);
                if ((kind & DENSE) != 0) {
                    rows_mm(w.ffn_up, rb.xq_n, rb.gu, T, kGuMax, b.stream);
                    rows_sqrelu(rb.gu, kGuMax, (int) w.ffn_up.n_out, T, b.stream);
                    // a down projection wider than the q8_1 scratch takes matvec's f32 fallback, as token() does
                    // (rows_mm_f32 says why the chunk cannot afford to widen that one to q8)
                    if (w.ffn_down.n_in > N) {
                        rows_mm_f32(w.ffn_down, rb.gu, kGuMax, rb.upd, T, N, b.stream);
                    } else {
                        rows_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.ffn_down.n_in, T, b.stream);
                        rows_mm(w.ffn_down, rb.xq_gu, rb.upd, T, N, b.stream);
                    }
                } else {
                    // the router over the chunk, then the latent down projection and the ten experts per row
                    const int warps = 8;
                    ++rows_launches;
                    chonk_router_scores_kernel<<<dim3((geo_.n_exp + warps - 1) / warps, T), 256, 0, b.stream>>>(
                        (const float*) w.router.w, rb.sc, w.router_bias, geo_.n_exp, N, rb.prob, rb.sel);
                    ++rows_launches;
                    chonk_router_select_kernel<<<T, CHONK_ROUTER_MAX, 0, b.stream>>>(
                        rb.prob, rb.sel, geo_.n_exp, geo_.n_topk, CHONK_ROUTER_SCALE, rb.ids, rb.wts);
                    rows_q8_quant(rb.sc, N, rb.xq_s, N, T, b.stream);
                    rows_mm(w.latent_down, rb.xq_s, rb.latent, T, LAT, b.stream);
                    // The chunk's pairs on the union of their experts (chonk_moe_chunk.cuh): one histogram CTA over
                    // the router's device ids, then one up and one down launch over the T * 10 selections' distinct
                    // experts instead of the T rows' per-row fused launches, whose 10 T weight reads the union
                    // replaces with 512 * (1 - (1 - 1/512)^(10 T)). Bit identical to the loop below (measured: 64 of
                    // 64 rows' logits equal to the last bit, tools/chonk_rows64 --check).
                    //
                    // It is the default at a chunk width -- in situ at T=64, 1024 tokens: 283.1 -> 298.9 tok/s --
                    // because its per-pair arithmetic is moe_fused's; CHONK_MOE_CHUNK=0 keeps the fused loop, and so
                    // does any shape the union declines.
                    const char* mc = std::getenv("CHONK_MOE_CHUNK");
                    const bool want_union = mc == nullptr || (mc[0] != '\0' && mc[0] != '0');
                    const int nff = (int) w.up_exps.n_out;
                    bool moe_done = false;
                    if (want_union) {
                        const int64_t npair = (int64_t) kRowsMax * geo_.n_topk;
                        if (rb.nff < nff) {
                            if (rb.moe_u_gu != nullptr) cudaFree(rb.moe_u_gu);
                            if (rb.moe_u_y != nullptr) cudaFree(rb.moe_u_y);
                            if (rb.moe_u_hist != nullptr) cudaFree(rb.moe_u_hist);
                            rck(cudaMalloc((void**) &rb.moe_u_gu, (size_t) npair * (size_t) nff * sizeof(float)),
                                "rows moe union gu");
                            rck(cudaMalloc((void**) &rb.moe_u_y, (size_t) npair * (size_t) LAT * sizeof(float)),
                                "rows moe union y");
                            rck(cudaMalloc((void**) &rb.moe_u_hist, moe_chunk::hist_ints((int) npair) * sizeof(int)),
                                "rows moe union hist");
                            rb.nff = nff;
                        }
                        moe_done = moe_chunk::moe_chunk_union(
                                geo_.n_exp, w.up_exps.w, w.up_exps_stride, w.down_exps.w, w.down_exps_stride, nff,
                                LAT, rb.ids, rb.wts, geo_.n_topk, T, rb.latent, rb.moe_u_gu, rb.moe_u_y,
                                rb.moe_u_hist, b.moe_tickets, rb.upd, N, b.stream);
                        if (moe_done) rows_launches += 3;  // the histogram, the up pass, the down pass
                    }
                    if (!moe_done) {
                        MoeFusedScratch sc;
                        sc.gu = b.moe_gu;
                        sc.y = b.moe_y;
                        sc.tickets = b.moe_tickets;
                        for (int t = 0; t < T; ++t) {
                            ++rows_launches;
                            moe_fused(w.up_exps.w, w.up_exps_stride, w.down_exps.w, w.down_exps_stride,
                                      (int) w.up_exps.n_out, LAT, rb.ids + (int64_t) t * geo_.n_topk,
                                      rb.wts + (int64_t) t * geo_.n_topk, geo_.n_topk, rb.latent + (int64_t) t * LAT,
                                      rb.upd + (int64_t) t * N, sc, b.stream);
                        }
                    }
                }
                prof.end(b.dev, (kind & DENSE) != 0 ? P_DENSE : P_MOE, b.stream);
            }
            if (moe) {
                prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
                sum_rows(LAT, T);
                prof.end(cards_[0].dev, P_RING, cards_[0].stream);
                for (CardState& b : cards_) {
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    cudaSetDevice(b.dev);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    prof.begin(b.dev, P_SH, b.stream);
                    rows_rms_norm(rb.upd, N, w.routed_norm, rb.ln, LAT, T, LAT, geo_.eps, b.stream);
                    ++rows_launches;
                    rck(cudaMemsetAsync(rb.upd, 0, (size_t) T * N * sizeof(float), b.stream), "rows upd zero");
                    rows_q8_quant(rb.ln, LAT, rb.xq_lat, LAT, T, b.stream);
                    rows_mm(w.latent_up, rb.xq_lat, rb.upd + w.latent_up_row0, T, N, b.stream);
                    rows_mm(w.up_sh, rb.xq_n, rb.gu, T, kGuMax, b.stream);
                    rows_sqrelu(rb.gu, kGuMax, (int) w.up_sh.n_out, T, b.stream);
                    // the shared expert's down projection is the same 6144-wide shape and the same f32 fallback
                    if (w.down_sh.n_in > N) {
                        rows_mm_f32(w.down_sh, rb.gu, kGuMax, rb.sh, T, N, b.stream);
                    } else {
                        rows_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.down_sh.n_in, T, b.stream);
                        rows_mm(w.down_sh, rb.xq_gu, rb.sh, T, N, b.stream);
                    }
                    rows_add(rb.upd, rb.sh, (int64_t) T * N, b.stream);
                    prof.end(b.dev, P_SH, b.stream);
                }
            }
            prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
            sum_rows(N, T);
            prof.end(cards_[0].dev, P_RING, cards_[0].stream);
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                prof.begin(b.dev, P_WRITE, b.stream);
                rows_hc_write(rb.x, w.hc_ffn_mix, w.hc_ffn_write, rb.upd, rb.x, T, N, b.stream);
                prof.end(b.dev, P_WRITE, b.stream);
            }
        }

        // The head for the chunk's last row: the three streams' weighted read, its norm, this card's vocabulary rows.
        // With CHONK_ROWS_LOGITS set it runs for every row of the chunk and each row's logits are gathered to the host,
        // so the per-row contract against token() can be measured (the tool compares them).
        const bool dump_all = dump_path != nullptr;
        static std::vector<float> hlog;   // one row's logits, the cards' shards spliced together
        static bool wrote_any = false;
        if (dump_all && hlog.size() < (size_t) geo_.n_vocab) hlog.resize((size_t) geo_.n_vocab);
        for (int t = dump_all ? 0 : T - 1; t < T; ++t) {
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const size_t c = (size_t) b.card;
                prof.begin(b.dev, P_HEAD, b.stream);
                elem_hc_read_norm_f4(rb.x + (int64_t) t * 3 * N, head_read_[c], out_norm_[c], b.cur, N, geo_.eps,
                                     b.stream);
                rows_q8_quant(b.cur, N, rb.xq_n, N, 1, b.stream);
                ++rows_launches;
                head_matvec(output_[c].w, rb.xq_n, b.logits, (int) vn_[c], N, b.stream);
                prof.end(b.dev, P_HEAD, b.stream);
            }
            if (!dump_all) break;
            sync();
            for (int c = 0; c < nc; ++c) {
                CardState& b = cards_[(size_t) c];
                cudaSetDevice(b.dev);
                rck(cudaMemcpy(hlog.data() + v0_[(size_t) c], b.logits, (size_t) vn_[(size_t) c] * sizeof(float),
                               cudaMemcpyDeviceToHost), "rows logits dump");
            }
            std::FILE* f = std::fopen(dump_path, wrote_any ? "ab" : "wb");
            if (f == nullptr) rbad(std::string("cannot write ") + dump_path);
            const size_t put = std::fwrite(hlog.data(), sizeof(float), (size_t) geo_.n_vocab, f);
            std::fclose(f);
            if (put != (size_t) geo_.n_vocab) rbad(std::string("short write to ") + dump_path);
            wrote_any = true;
        }
        sync();
        cur_pos_ = pos0 + T - 1;
        off += T;
    }
    if (prof.on) prof.report();
}

}  // namespace fnx::chonk
