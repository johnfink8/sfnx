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
// The chunk width is kRowsChunk (1024) rows by default and up to kRowsMax (4096) with CHONK_ROWS_T (64 is the old
// width, kept for an A/B and for short prompts), never wider than the scratch a card holds: the rows scratch is
// sized for kRowsMax rows and falls back by halves (4096, 2048, ..., 16) to the widest set a card accepts, and
// CHONK_ROWS_ALLOC overrides the first attempt. A pass holds kRowsChunk rows' residual streams and runs a layer on
// every chunk of the pass before the next layer (layer-outer, chunk-inner; CHONK_ROWS_PASS sets the pass's width,
// pass == chunk being the chunk-outer order this pass had at 64 rows). CHONK_ROWS_PROF=1 times the stages of a
// chunk on each card's stream and prints them; CHONK_ROWS_LOGITS=path writes every row's logits for the per-row
// exactness check; CHONK_ROWS_VERBOSE=1 reports the scratch width each device took.
//
// Raising the chunk from 64 to 1024 and 4096 is bit-identical by construction (every row's kernels, summation order
// and cross-card sum are unchanged; only how many rows share a weight read is), and tools/chonk_long_chunk_test --
// check holds every row to the one-token path at each width, including a chunk that straddles CHONK_ATTN_MAXPOS and
// a 2418-row call that runs three chunks of one pass. What the width does to the rate is measured in that tool's
// --chunks runs.

#include "chonk_forward.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "chonk_attn.cuh"
#include "chonk_attn_chunk.cuh"
#include "chonk_attn_gather_fused.cuh"
#include "chonk_attn_mma.cuh"
#include "chonk_attn_pre.cuh"
#include "chonk_dsa.cuh"
#include "chonk_elem.cuh"
#include "chonk_elem_fused.cuh"
#include "chonk_gdp_batch.cuh"
#include "chonk_gdp_chunk.cuh"
#include "chonk_gdp_fast.cuh"
#include "chonk_gdp_proj_mma.cuh"
#include "chonk_head.cuh"
#include "chonk_moe_chunk.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_q8.cuh"
#include "chonk_dense_down_mma.cuh"
#include "chonk_q8_proj_mma.cuh"
#include "chonk_ring.cuh"
#include "chonk_ring_chunk.cuh"
#include "chonk_rows.cuh"
#include "chonk_rows_dsa.cuh"
#include "chonk_router.cuh"
#include "chonk_spec.cuh"
#include "chonk_topk.cuh"

namespace fnx::chonk {

long rows_launches = 0;

namespace {

constexpr int N = ELEM_N;
constexpr int LAT = 768;
constexpr int kRowsMax = 4096;    // rows per chunk the scratch is sized for
constexpr int kRowsChunk = 1024;  // the chunk width a pass asks for by default (see the note in rows_run)
constexpr int kRowsLite = 16;     // what a device gets when the wide scratch does not fit
constexpr int kEmbRows = 64;      // rows of embedding staging in one pinned bucket
constexpr int kEmbSlots = 2;      // buckets the embedding staging cycles through (a slot is reused after its copy)
constexpr int kAttnGroup = 256;   // rows one chonk_attn_chunk call covers (its split buffers are per call)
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
enum RPhase {
    P_EMB, P_PREP, P_APROJ, P_AAPP, P_AKEY, P_AIDX, P_ASEL, P_ACORE, P_GDN, P_RING, P_MOE, P_SH, P_DENSE, P_WRITE,
    P_HEAD, P_CONV, P_COUNT
};
const char* const kPhaseName[P_COUNT] = {"embed",  "prep",   "at.prj", "at.app", "at.key", "at.idx",
                                         "at.sel", "at.core", "gdn",   "ring",   "moe",    "shared",
                                         "dense",  "write",  "head",   "conv"};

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
    int pass = 0;                  // rows of residual streams this device holds (the pass's width)
    float* x = nullptr;            // [P][3N] the pass's residual streams (P = the pass's rows, <= cap)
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
    int* dsa_ids_chunk = nullptr;  // [T][CHONK_DSA_TOPK] the kept columns each DSA row attends (chonk_attn_chunk)
    int nff = 0;                   // the width of the union's per-pair buffers (a card's widest expert up slice)
    int npair = 0;                 // and their pair count (the widest chunk this device has run)
    float* moe_u_gu = nullptr;     // [cap * 10][nff] chonk_moe_chunk's per-pair up activations
    float* moe_u_y = nullptr;      // [cap * 10][LAT] chonk_moe_chunk's per-pair down rows
    int* moe_u_hist = nullptr;     // chonk_moe_chunk's job table (moe_chunk::hist_ints(kRowsMax * 10) ints)
    float* dsa_kraw = nullptr;     // [T][128] the indexer's key projections, before their norm
    float* dsa_q = nullptr;        // [T][512] the selected rows' indexer queries
    float* dsa_w = nullptr;        // [T][4] the selected rows' Wproj weights
    float* dsa_score = nullptr;    // [dsa_sel_rows][dsa_sel_stride] the DSA rows' indexer scores (chonk_attn_pre.cuh)
    int* dsa_tws = nullptr;        // [dsa_sel_rows][dsa_sel_tws] the batched fast top-k's workspace rows
    int dsa_sel_rows = 0;          // rows the two hold (one selection group)
    int dsa_sel_maxpos = 0;        // the max_pos they were sized for
    int dsa_sel_stride = 0;        // a score row's stride in floats (a multiple of four, for float4 reads)
    int dsa_sel_tws = 0;           // a workspace row's stride in ints
    __half* p16v = nullptr;        // the current layer's pre-converted f16 weight planes (chonk_proj_f16_stage.cuh)
    float* p16d = nullptr;         // and the 34-byte slices' f32 block scale planes
    size_t p16v_cap = 0, p16d_cap = 0;
};

void rows_free(RowsBuf& b) {
    void** all[] = {(void**) &b.x,        (void**) &b.cur,   (void**) &b.sc,
                    (void**) &b.upd,      (void**) &b.sh,    (void**) &b.gu,      (void**) &b.ln,
                    (void**) &b.latent,   (void**) &b.q,     (void**) &b.att,     (void**) &b.k,
                    (void**) &b.v,        (void**) &b.alph,  (void**) &b.bet,     (void**) &b.zg,
                    (void**) &b.gdp_y,    (void**) &b.gwin,  (void**) &b.xq_n,    (void**) &b.xq_s,
                    (void**) &b.xq_lat,   (void**) &b.xq_gu, (void**) &b.xq_att,  (void**) &b.ring_send,
                    (void**) &b.ring_flag,(void**) &b.ids,   (void**) &b.wts,     (void**) &b.prob,
                    (void**) &b.sel,      (void**) &b.att_ws, (void**) &b.ring_tag, (void**) &b.ring_cnt,
                    (void**) &b.moe_u_gu, (void**) &b.moe_u_y, (void**) &b.moe_u_hist,
                    (void**) &b.dsa_ids_chunk, (void**) &b.dsa_kraw, (void**) &b.dsa_q,
                    (void**) &b.dsa_w, (void**) &b.dsa_score, (void**) &b.dsa_tws,
                    (void**) &b.p16v, (void**) &b.p16d};
    for (void** p : all) {
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
    }
    b.p16v_cap = 0;
    b.p16d_cap = 0;
    b.cap = 0;
    b.pass = 0;
    b.ld = 0;
    b.nff = 0;
    b.npair = 0;
    b.dsa_sel_rows = 0;
    b.dsa_sel_maxpos = 0;
    b.dsa_sel_stride = 0;
    b.dsa_sel_tws = 0;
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
    a((void**) &b.x, (int64_t) T * 3 * N * sizeof(float));
    for (float** p : {&b.cur, &b.sc, &b.upd, &b.sh}) a((void**) p, t * N * sizeof(float));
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
    a((void**) &b.att_ws, chonk_attn_mma_workspace(std::min(T, kAttnGroup), ATTN_MMA_MAXSPLIT));
    a((void**) &b.dsa_ids_chunk, t * CHONK_DSA_TOPK * sizeof(int));
    a((void**) &b.dsa_kraw, t * CHONK_DSA_KEYDIM * sizeof(float));
    a((void**) &b.dsa_q, t * CHONK_DSA_QDIM * sizeof(float));
    a((void**) &b.dsa_w, t * CHONK_DSA_QHEADS * sizeof(float));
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
        // the chunk attention's shared-memory opt-in, per device as the forward's own two are (chonk_attn_chunk.cuh's
        // static init covers whichever device runs first, which for a chunk is not necessarily this one)
        rck((cudaError_t) chonk_attn_chunk_init(), "attn chunk smem");
        rck((cudaError_t) chonk_attn_chunk_heads_init(), "attn chunk heads smem");
        // The wide set first: a card that refuses it (one already holding its share of a 95B model's weights) gets
        // the widest half of that which fits, and the 16-row scratch the chunk was capped at before as the last
        // resort. CHONK_ROWS_ALLOC overrides the first attempt's row count.
        const int want_cap = [&] {
            const char* e = std::getenv("CHONK_ROWS_ALLOC");
            const int v = e != nullptr ? std::atoi(e) : 0;
            return v > 0 ? v : kRowsMax;
        }();
        int cap = want_cap;
        while (cap > kRowsLite && !rows_try_alloc(b, cap)) {
            rows_free(b);
            cap /= 2;
        }
        // CHONK_ROWS_VERBOSE=1 reports the width this device actually holds (and the bytes it took): the ladder
        // halves the request on a card that refuses it, so the chunk is as wide as this number, not the request.
        if (const char* v = std::getenv("CHONK_ROWS_VERBOSE"); v != nullptr && v[0] != '\0' && v[0] != '0') {
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            std::fprintf(stderr, "rows scratch: device %d holds %d rows (asked %d, free %.0f MiB)\n", dev, cap,
                         want_cap, (double) fr / (1024.0 * 1024.0));
            std::fflush(stderr);
        }
        if (b.x == nullptr) {
            cap = std::min(cap, kRowsLite);
            if (!rows_try_alloc(b, cap)) {
                rows_free(b);
                rck(cudaSetDevice(saved), "cudaSetDevice");
                rbad("rows scratch: even " + std::to_string(cap) + " rows do not fit on device " +
                     std::to_string(dev));
            }
        }
        b.cap = cap;
        b.pass = cap;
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

// CHONK_PROJ_F16=0 keeps the tiles staging from the source Q8 rows (the A/B switch).
bool proj_f16_on() {
    static const bool on = [] {
        const char* v = std::getenv("CHONK_PROJ_F16");
        return v == nullptr || *v == '\0' || *v != '0';
    }();
    return on;
}

// Pre-convert this layer's Q8 slices the chunk tiles read into the card's f16 arena and register them with the
// projection launchers (chonk_proj_f16_stage.cuh). One pass over the layer, reused by every chunk of the pass; the
// arena is kept across layers and freed with the row scratch. The scales stay the exact f32 values the source
// staging reads, so the tile's arithmetic is unchanged.
void proj_f16_prepare(RowsBuf& rb, const LayerW& w, cudaStream_t st) {
    if (!proj_f16_on()) return;
    const bool gdp_on = gdpproj::gdp_proj_mma_on(), q8_on = q8proj::q8_proj_mma_on();
    if (!gdp_on && !q8_on) return;
    struct Sl {
        const Lin* L;
        int n_out, n_in;
        bool packed;
    };
    Sl sl[24];
    int ns = 0;
    auto add = [&](const Lin& L) {
        if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0 || ns >= (int) (sizeof(sl) / sizeof(sl[0]))) return;
        if (L.type != T_Q8_0 && L.type != T_Q8_PACK) return;
        if ((L.n_in % (2 * Q8_0_QK)) != 0) return;   // the tiles stage two-block k-steps
        for (int i = 0; i < ns; ++i)
            if (sl[i].L->w == L.w) return;
        sl[ns++] = {&L, (int) L.n_out, (int) L.n_in, L.type == T_Q8_PACK};
    };
    if (w.is_attn) {
        if (q8_on) add(w.wq);
    } else if (gdp_on) {
        add(w.wq);
        for (int r = 0; r < 3; ++r) {
            add(w.wk_seg[r]);
            add(w.wv_seg[r]);
        }
        add(w.wg);
        add(w.alpha_w);
        add(w.beta_w);
    }
    if (q8_on) {
        add(w.wk);
        add(w.wv);
        add(w.wo);
        // The dense FF's up/down take the double-scale packed tile, where f16 staging measured 0.98-1.01x (the
        // weight bytes double and the double flush dominates): keep those on the source layout.
        if ((w.kind & DENSE) == 0) {
            add(w.ffn_up);
            if ((int) w.ffn_down.n_in <= N) add(w.ffn_down);
        }
        add(w.latent_down);
        add(w.latent_up);
        add(w.up_sh);
        add(w.down_sh);
    }
    if (ns == 0) return;
    size_t vtot = 0, dtot = 0;
    for (int i = 0; i < ns; ++i) {
        vtot += projf16::value_bytes(sl[i].n_out, sl[i].n_in);
        if (!sl[i].packed) dtot += projf16::scale_bytes(sl[i].n_out, sl[i].n_in);
    }
    auto alloc = [&](void** p, size_t& cap, size_t need) -> bool {
        if (need == 0 || (*p != nullptr && cap >= need)) return true;
        if (*p != nullptr) {
            cudaFree(*p);
            *p = nullptr;
            cap = 0;
        }
        if (cudaMalloc(p, need) != cudaSuccess) {
            *p = nullptr;
            cudaGetLastError();
            return false;
        }
        cap = need;
        return true;
    };
    if (!alloc((void**) &rb.p16v, rb.p16v_cap, vtot) || !alloc((void**) &rb.p16d, rb.p16d_cap, dtot)) {
        projf16::clear();
        return;
    }
    if (const char* v = std::getenv("CHONK_ROWS_VERBOSE"); v != nullptr && v[0] != '\0' && v[0] != '0') {
        int n4 = 0, n2 = 0;
        for (int i = 0; i < ns; ++i)
            if (!sl[i].packed) {
                if ((((uintptr_t) sl[i].L->w) & 3u) == 0) ++n4;
                else ++n2;
            }
        std::fprintf(stderr, "proj f16 arena: %.1f MiB values + %.1f MiB scales, %d slices (34B aligned4 %d, aligned2 %d)\n",
                     (double) vtot / (1024.0 * 1024.0), (double) dtot / (1024.0 * 1024.0), ns, n4, n2);
        std::fflush(stderr);
    }
    __half* const vp = rb.p16v;
    float* const dp = rb.p16d;
    projf16::SliceJob jobs[24];
    int nj = 0;
    size_t voff = 0, doff = 0;
    for (int i = 0; i < ns; ++i) {
        const Lin& L = *sl[i].L;
        __half* const dst = (__half*) ((uint8_t*) vp + voff);
        voff += projf16::value_bytes(sl[i].n_out, sl[i].n_in);
        float* d;
        if (sl[i].packed) {
            d = pack_view(L).d;   // the packed plane is already the tile's exact f32 scale plane
        } else {
            d = (float*) ((uint8_t*) dp + doff);
            doff += projf16::scale_bytes(sl[i].n_out, sl[i].n_in);
        }
        jobs[nj++] = {L.w, dst, d, sl[i].n_out, sl[i].n_in, sl[i].packed};
        projf16::add(L.w, dst, d, sl[i].n_out, sl[i].n_in);
    }
    projf16::convert_slices(jobs, nj, st);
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

// The same at chunk width on the tensor-core tile (chonk_q8_proj_mma.cuh): the tile is gdp_proj_mma's arithmetic for
// both Q8 layouts, exact integer block sums through HMMA.884 and the same per-block fmaf in ascending k; the dense
// FFN's packed pair takes the double-scale form (fp64_scale), which is the rounding class the router-sensitive row
// path preserves. Shapes the tile does not cover -- below its chunk-width gate, an odd Q8 block count, or a non-Q8
// slice -- fall through to rows_mm's dp4a tile; CHONK_Q8_PROJ_MMA=0 forces dp4a at every width. Decode (T = 1) never
// enters the tile.
void rows_mm_q8_mma(const Lin& L, const q8_1_block* xq, float* y, int n_rows, int ystride, cudaStream_t st,
                    bool fp64_scale) {
    if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0) rbad("rows matmul on an empty slice");
    if (q8proj::q8_proj_mma_on()) {
        if (L.type == T_Q8_0 && q8proj::q8_proj_mma_shape((int) L.n_in, n_rows)) {
            q8proj::q8_proj_mma((const q8_0_block*) L.w, xq, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
            return;
        }
        if (L.type == T_Q8_PACK && q8proj::q8p_proj_mma_shape((int) L.n_in, n_rows)) {
            if (fp64_scale)
                q8proj::q8p_proj_mma_d(pack_view(L), xq, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
            else
                q8proj::q8p_proj_mma(pack_view(L), xq, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
            return;
        }
    }
    rows_mm(L, xq, y, n_rows, ystride, st);
}

// The same with the activation still f32, for the slices wider than a q8_1 scratch: matvec's T_Q8_PACK fallback (the
// dense FFN's and the shared expert's down projections), q8_pack_matvec_f32's arithmetic per row.
//
// This is exact -- token() takes it for the same slices -- and it used to be the slowest stage of the batched pass:
// until the tile rewrite it re-read the f32 activation once per output row, 6.42 ms a call for the 3072x12288 dense
// down at T=64 (8.75x slower than the tiled form). chonk_rows_mm.cuh stages the activation in shared memory, and
// chonk_dense_down_mma.cuh tiles the f32 activation over output-row super-tiles and (for chunks >= 256 tokens) an
// f16 hi+lo tensor-core GEMM. That tile stays in the f32 accuracy class -- the dense down's token() path is
// q8_pack_matvec_f32 when n_in > N (6144 > 3072), not the Q8-proj double-scale q8_1 path that n_in <= N takes; the
// hi+lo split is f32 to ~2^-22 a value and its dot is ~2e-8 of L1 vs fp64, vs ~5-8e-9 for the f32 chain (the Q8-proj
// tile's f16 class), while single-f16 would be ~6e-6 of L1. Quantising the activation to int8 instead (rows_q8p_mm
// over the same 6144-wide slice, which rows_mm above allows) measures +9.9% end to end at T=64 -- 283.1 -> 311.1
// tok/s on 1024 tokens -- but it is a different sum from token()'s: int8 activations are ~0.4% each and 32 layers of
// that compound, measured at up to 3.3 in the logits with one top-1 flip in a 64-row chunk (tools/chonk_rows64
// --check --skip 100). Over the 5e-4 bar, so the down projections stay in the f32 accuracy class. Shapes below 256
// rows, n_in <= N and CHONK_DENSE_DOWN_MMA=0 take the exact f32 tile (CHONK_DENSE_DOWN_BLOCKED=0 the previous
// schedule).
void rows_mm_f32(const Lin& L, const float* x, int xstride, float* y, int n_rows, int ystride, cudaStream_t st) {
    if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0) rbad("rows f32 matmul on an empty slice");
    if (L.type != T_Q8_PACK)
        rbad("rows f32 matmul of a " + type_name(L.type) + " tensor: only the packed arena takes f32 activations");
    const q8_pack_view wv = pack_view(L);
    const int n_out = (int) L.n_out, n_in = (int) L.n_in;
    // The dense down's n_in > N (6144 > 3072) puts token() on q8_pack_matvec_f32 (the f32 arithmetic class, not the
    // Q8-proj double-scale q8_1 path that n_in <= N takes). The tensor-core tile's hi+lo f16 activation keeps that
    // class (chonk_dense_down_mma.cuh); shapes it does not cover, n_in <= N, and CHONK_DENSE_DOWN_MMA=0 take the
    // exact f32 tile (with CHONK_DENSE_DOWN_BLOCKED=1 the super-tiled f32 schedule, bit-identical to today's).
    if (n_in > N && densedown::mma_on() && densedown::mma_shape(n_out, n_in, n_rows, xstride, x)) {
        densedown::rows_q8p_f32_mm_mma(wv, x, xstride, y, n_out, n_in, n_rows, ystride, st);
        return;
    }
    if (n_in > N && densedown::blocked_on()) {
        densedown::rows_q8p_f32_mm_blocked(wv, x, xstride, y, n_out, n_in, n_rows, ystride, st);
        return;
    }
    rows_q8p_f32_mm(wv, x, xstride, y, n_out, n_in, n_rows, ystride, st);
}

// ---- a window's device buffers, one set a device (lazy, kept for the process, as RowsBuf is) -------------------
// What a rollback needs beyond the state the pass started from: the rows' step inputs (jour), the end state the pass
// writes aside (state), and every row's logits and best token (slogits, sbestv/sbesti).
struct SpecBuf {
    float* state = nullptr;   // [n_layer][ngroup][GS]: the window's end state; b.state keeps the start state
    float* jour = nullptr;    // [n_layer][spec_jour_layer]: each layer's conv rows and its rows' alpha, beta, z
    float* yscr = nullptr;    // [LAT]: the replay's y, then [3*ld]: its discarded history rows
    float* slogits = nullptr; // [kSpecWinMax][vn]: every row's logits, this card's slice
    float* sbestv = nullptr;  // [kSpecWinMax]: each row's best logit
    int* sbesti = nullptr;    // [kSpecWinMax]: and its row inside the slice
    int64_t nstate = 0, jl = 0, nlog = 0, nysc = 0;
    int vn = 0;               // the logits slice these buffers were sized for
};

SpecBuf* spec_buf(int dev) {
    static SpecBuf all[16];
    if (dev < 0 || dev >= 16) rbad("device " + std::to_string(dev));
    return &all[dev];
}

// A layer's journal: its T+3 conv rows (a step reads 4 rows and starts one row later, so T rows touch T+3 of them),
// then each row's alpha (24 of the model's groups), beta (72) and z (768). Nothing else a step reads changes with the
// row -- nw, dt and a are the layer's -- and the update reads only q, k, v, alpha, beta, dt and a; z and nw feed y
// alone, which a rollback throws away but keeps journaled so a replayed row's arguments are the pass's exactly.
constexpr int64_t spec_jour_layer(int T, int ld) {
    return (int64_t) (T + 3) * ld + (int64_t) T * (24 + 72 + LAT);
}

struct SpecJour {
    float* gw = nullptr;
    float* alph = nullptr;
    float* bet = nullptr;
    float* zg = nullptr;
};

SpecJour spec_jour(SpecBuf* s, int l, int T, int ld) {
    float* p = s->jour + (int64_t) l * spec_jour_layer(T, ld);
    SpecJour j;
    j.gw = p;
    j.alph = p + (int64_t) (T + 3) * ld;
    j.bet = j.alph + (int64_t) T * 24;
    j.zg = j.bet + (int64_t) T * 72;
    return j;
}

// grow this device's window buffers for a T-row window and this card's vocabulary slice
void spec_reserve(CardState& b, int n_layer, int T, int vn) {
    SpecBuf* s = spec_buf(b.dev);
    const int64_t nstate = (int64_t) n_layer * b.ngroup * GS;
    const int64_t jl = (int64_t) n_layer * spec_jour_layer(T, (int) b.ld);
    const int64_t nlog = (int64_t) kSpecWinMax * vn;
    const int64_t nysc = LAT + 3 * (int64_t) b.ld;
    int saved = 0;
    rck(cudaGetDevice(&saved), "cudaGetDevice");
    rck(cudaSetDevice(b.dev), "cudaSetDevice");
    auto buf = [](void** p, int64_t& have, int64_t want, size_t width, const char* what) {
        if (*p != nullptr && have >= want) return;
        if (*p != nullptr) cudaFree(*p);
        *p = nullptr;
        have = 0;
        rck(cudaMalloc(p, (size_t) want * width), what);
        have = want;
    };
    buf((void**) &s->state, s->nstate, nstate, sizeof(float), "spec state");
    buf((void**) &s->jour, s->jl, jl, sizeof(float), "spec journal");
    buf((void**) &s->slogits, s->nlog, nlog, sizeof(float), "spec logits");
    buf((void**) &s->yscr, s->nysc, nysc, sizeof(float), "spec y");
    if (s->sbestv == nullptr) rck(cudaMalloc((void**) &s->sbestv, (size_t) kSpecWinMax * sizeof(float)), "spec best v");
    if (s->sbesti == nullptr) rck(cudaMalloc((void**) &s->sbesti, (size_t) kSpecWinMax * sizeof(int)), "spec best i");
    s->vn = vn;
    rck(cudaSetDevice(saved), "cudaSetDevice");
}

// the rows' step inputs, copied out of the chunk's own buffers while they still hold them
void spec_journal(CardState& b, int l, int T, const RowsBuf& rb, cudaStream_t st) {
    const int ld = (int) b.ld;
    const SpecJour j = spec_jour(spec_buf(b.dev), l, T, ld);
    rck(cudaMemcpyAsync(j.gw, rb.gwin, (size_t) (T + 3) * ld * sizeof(float), cudaMemcpyDeviceToDevice, st),
        "spec journal win");
    rck(cudaMemcpyAsync(j.alph, rb.alph, (size_t) T * 24 * sizeof(float), cudaMemcpyDeviceToDevice, st),
        "spec journal alpha");
    rck(cudaMemcpyAsync(j.bet, rb.bet, (size_t) T * 72 * sizeof(float), cudaMemcpyDeviceToDevice, st),
        "spec journal beta");
    rck(cudaMemcpyAsync(j.zg, rb.zg, (size_t) T * LAT * sizeof(float), cudaMemcpyDeviceToDevice, st),
        "spec journal z");
}

// One GDN layer's step over T rows: the arguments gdp_mix builds for one token, for rows. One place builds them for
// both the chunk pass (rows_gdp, from the chunk's own buffers) and a rollback's replay (commit, from the journal), so
// a replayed row reads exactly what the pass's row read.
void rows_gdp_args(const CardState& b, const LayerW& w, int l, int n_groups, float eps, int T, const float* gwin,
                   const float* alph, const float* bet, const float* zg, const float* state_in, float* state_out,
                   float* y, float* hist, gdpchunk::GdpRowsArgs& ra) {
    const int ld = (int) b.ld, ng = b.ngroup;
    const float* gates = b.gdp_gates + (int64_t) l * 2 * n_groups;   // [layer][2][n_groups]: dt, then a
    GdpGroupsArgs a{};
    a.conv_win = gwin;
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
    a.alpha = alph + b.group0;
    a.alpha_stride = 1;
    a.dt = gates;
    a.dt_stride = 1;
    a.a = gates + n_groups;
    a.a_stride = 1;
    a.beta = bet + b.group0;
    a.beta_stride = 1;
    a.beta_step = n_groups;
    a.state = state_in;
    a.state_out = state_out;
    a.z = zg;
    a.nw = w.ssm_norm;
    a.eps_norm = eps;
    a.y = y;
    a.hist_out = hist;
    a.mixed = nullptr;
    ra = gdpchunk::GdpRowsArgs{};
    ra.row = a;
    ra.T = T;
    ra.conv_row = ld;
    ra.alpha_row = 24;
    ra.beta_row = 72;
    ra.z_row = LAT;
    ra.y_row = LAT;
}

// One launch for the chunk, three forms in chonk_gdp_chunk.cuh (see rows_gdp's note): the per-group CTA that steps
// the rows itself with the per-row code's own arithmetic, the T-launch loop, and the WY solve (default at T >= kWyMinT).
void rows_gdp_step(CardState& b, gdpchunk::GdpRowsArgs& ra, int T, cudaStream_t st) {
    if (gdpchunk::gdp_wy_for(T)) {
        ++rows_launches;
        rck(gdpchunk::gdp_groups_rows_wy(ra, b.ngroup, st), "gdp_groups_rows_wy");
    } else if (gdpchunk::gdp_pipe_on()) {
        // the pipelined form (src/chonk_gdp_pipe.cuh): the chunk's whole prologue in one wide launch, then the row
        // chain alone -- two launches a layer instead of T. Bit-identical to the loop below (the prep kernel runs
        // prologue_par itself and the chain the same updates/epilogue expressions; tools/chonk_gdp_chunk_test.cu
        // memcmps state/y/hist/mixed over 32 layers x 4 positions, 0 differing bits), 4.6x on the gdn stage and
        // +21% prefill at 2418 tokens, and the default since the wide chunk (CHONK_GDP_PIPE=0 keeps the loop).
        ++rows_launches;
        rck(gdpchunk::gdp_groups_rows_pipe(ra, b.ngroup, st), "gdp_groups_rows_pipe");
    } else if (gdpchunk::gdp_rows_on()) {
        ++rows_launches;
        rck(gdpchunk::gdp_groups_rows(ra, b.ngroup, st), "gdp_groups_rows");
    } else {
        for (int t = 0; t < T; ++t) {
            GdpGroupsArgs r = ra.row;
            r.conv_win = ra.row.conv_win + (int64_t) t * ra.conv_row;
            r.alpha = ra.row.alpha + (int64_t) t * ra.alpha_row;
            r.beta = ra.row.beta + (int64_t) t * ra.beta_row;
            r.z = ra.row.z + (int64_t) t * ra.z_row;
            r.y = ra.row.y + (int64_t) t * ra.y_row;
            ++rows_launches;
            rck(gdpfast::gdp_groups_step_fast(r, b.ngroup, st), "gdp_groups_step_fast");
        }
    }
}

// One GDN layer's ten projections over T rows and then its state stepped once per row, in row order: gdp_mix's
// descriptor set as T-row matmuls into the chunk's conv rows, then the step with each row's window and gates (the
// same kernel and arguments gdp_mix builds), and the history the chunk leaves in win[0..2].
//
// A window (`spec`) changes two things and nothing else: the step's end state goes to the window's own buffer, so the
// state the window started from stays in place for a rollback, and the conv rows go to the journal instead of win,
// for the same reason. The arithmetic is the pass's in both cases.
void rows_gdp(CardState& b, const LayerW& w, RowsBuf& rb, int l, int T, float eps, SpecCtx* spec, int n_groups,
              cudaStream_t st) {
    const int ld = (int) b.ld, ng = b.ngroup;
    const int64_t ldo = (int64_t) ld;
    const int64_t win = (int64_t) l * 4 * ldo;
    rck(cudaMemcpyAsync(rb.gwin, b.win + win, (size_t) 3 * ldo * sizeof(float), cudaMemcpyDeviceToDevice, st),
        "rows gdp history");
    float* row3 = rb.gwin + 3 * ldo;
    // The ten projections as one descriptor set: at chunk width the tensor-core tile (chonk_gdp_proj_mma.cuh, the
    // dp4a chain's own block sums through HMMA.884) runs all ten in one launch; below the width, or for a slice that
    // is not Q8_0, the dp4a tile (rows_mm) does each. The y pointers carry the column each writes inside a chunk row.
    const Lin* gl[10] = {&w.wq, &w.wk_seg[0], &w.wk_seg[1], &w.wk_seg[2], &w.wv_seg[0], &w.wv_seg[1], &w.wv_seg[2],
                         &w.wg, &w.alpha_w, &w.beta_w};
    float* gy[10] = {row3, row3 + b.kbase, row3 + b.kbase + ng * S, row3 + b.kbase + 2 * ng * S,
                     row3 + b.vbase, row3 + b.vbase + ng * kGdpV, row3 + b.vbase + 2 * ng * kGdpV,
                     rb.zg, rb.alph, rb.bet};
    const int gs[10] = {ld, ld, ld, ld, ld, ld, ld, LAT, 24, 72};
    gdpproj::GdpProjDesc gd[10];
    bool q8 = true;
    for (int i = 0; i < 10; ++i) {
        q8 = q8 && gl[i]->type == T_Q8_0;
        gd[i] = {(const q8_0_block*) gl[i]->w, gy[i], (int) gl[i]->n_out, gs[i]};
    }
    if (q8) {
        gdpproj::gdp_proj_mm(gd, 10, rb.xq_n, (int) w.wq.n_in, T, st);
    } else {
        for (int i = 0; i < 10; ++i) rows_mm(*gl[i], rb.xq_n, gy[i], T, gs[i], st);
    }
    float* state = b.state + (int64_t) l * ng * GS;
    gdpchunk::GdpRowsArgs ra;
    rows_gdp_args(b, w, l, n_groups, eps, T, rb.gwin, rb.alph, rb.bet, rb.zg, state, state, rb.gdp_y,
                  rb.gwin + (int64_t) (T + 3) * ldo, ra);   // that buffer is scratch: the row's window already
                                                            // holds those rows
    rows_gdp_step(b, ra, T, st);
    if (spec != nullptr) {
        spec_journal(b, l, T, rb, st);
    } else {
        rck(cudaMemcpyAsync(b.win + win, rb.gwin + (int64_t) T * ldo, (size_t) 3 * ldo * sizeof(float),
                            cudaMemcpyDeviceToDevice, st), "rows gdp history out");
    }
    rows_q8_quant(rb.gdp_y, LAT, rb.xq_lat, (int) w.wo.n_in, T, st);
    rows_mm_q8_mma(w.wo, rb.xq_lat, rb.upd, T, N, st, false);
}

// One GDN layer's step replayed over the first n rows of a T-row window, from the state the window started at: the
// journal's inputs for those rows, y discarded (a rollback needs the state and the conv window, not the layer's
// output). Bit-identical to the pass's own rows n-1 down: same kernel, same argument set, same start state.
void spec_replay(CardState& b, const LayerW& w, int l, int n, int T, int n_groups, float eps, cudaStream_t st) {
    SpecBuf* s = spec_buf(b.dev);
    const int ld = (int) b.ld;
    const SpecJour j = spec_jour(s, l, T, ld);
    float* state = b.state + (int64_t) l * b.ngroup * GS;
    gdpchunk::GdpRowsArgs ra;
    rows_gdp_args(b, w, l, n_groups, eps, n, j.gw, j.alph, j.bet, j.zg, state, state, s->yscr, s->yscr + LAT, ra);
    rows_gdp_step(b, ra, n, st);
}

// The DSA rows' batched selection scratch (chonk_attn_pre.cuh): one score slice and one fast-top-k workspace per
// row of a group, allocated for the widest context a call has needed and kept with the rest of the row scratch. A
// device that refuses it leaves dsa_score null and rows_attn runs the per-row loop instead.
void rows_dsa_sel(RowsBuf& b, int max_pos) {
    if (b.dsa_score != nullptr && b.dsa_sel_maxpos >= max_pos) return;
    if (b.dsa_score != nullptr) cudaFree(b.dsa_score);
    if (b.dsa_tws != nullptr) cudaFree(b.dsa_tws);
    b.dsa_score = nullptr;
    b.dsa_tws = nullptr;
    b.dsa_sel_rows = 0;
    b.dsa_sel_maxpos = 0;
    const int stride = (max_pos + 3) & ~3;
    const int rows = chonk_dsa_sel_rows(max_pos, stride);
    const size_t ws = chonk_dsa_topk_fast_workspace_ints(max_pos);
    float* sc = nullptr;
    int* tw = nullptr;
    if (cudaMalloc(&sc, (size_t) rows * stride * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        sc = nullptr;
    } else if (cudaMalloc(&tw, (size_t) rows * ws * sizeof(int)) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(sc);
        sc = nullptr;
        tw = nullptr;
    }
    if (sc == nullptr) return;
    b.dsa_score = sc;
    b.dsa_tws = tw;
    b.dsa_sel_rows = rows;
    b.dsa_sel_stride = stride;
    b.dsa_sel_tws = (int) ws;
    b.dsa_sel_maxpos = max_pos;
}

// One attention layer's q/k/v projections over T rows, one append per row, one batched attend, then attn_output. The
// attend is a single chonk_attn_chunk over the whole chunk (n_tok = T): the kernel is gridded (split, token) and
// gives token tt the causal range 0..pos0+tt, and its splits are absolute 128-position windows, so a chunk that hands a
// row more splits than token() would only add empty ones (weight 0, dropped by the fold's add) -- measured
// bit-identical, 64 of 64 rows. The Q/K/V projection matmuls are the ones a chunk shares. Each row attends as
// token()'s attn_mix does at its position: dense, and the indexer's key for the row written (chonk_dsa_key on the
// normed activation) below CHONK_ATTN_MAXPOS; from there up the indexer's selected attention -- chonk_dsa_step_fused
// (which also writes the row's key) into that row's kept-column list, which the same chunk kernel reads by id (one
// grid, blockIdx.y over tokens, so a chunk that straddles the boundary needs no second launch). The indexer stays one
// row at a time: a row's scores read every key before it. No row reads a position after its own either way.
void rows_attn(CardState& b, const LayerW& w, RowsBuf& rb, int slot, int pos0, int T, int max_pos, bool dsa,
               cudaStream_t st) {
    RProf& prof = rows_prof();
    prof.begin(b.dev, P_APROJ, st);
    rows_mm_q8_mma(w.wq, rb.xq_n, rb.q + (int64_t) b.head0 * kHd, T, kAttRow, st, false);
    rows_mm_q8_mma(w.wk, rb.xq_n, rb.k, T, kHd, st, false);
    rows_mm_q8_mma(w.wv, rb.xq_n, rb.v, T, kHd, st, false);
    prof.end(b.dev, P_APROJ, st);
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
    // matters and the cache is complete before anything reads it. One launch for the chunk's T rows (chonk_attn_pre.cuh
    // transposes a 32-position tile through shared memory so both the read and the write are coalesced).
    prof.begin(b.dev, P_AAPP, st);
    ++rows_launches;
    chonk_attn_append_rows(kc, vc, rb.k, rb.v, pos0, T, max_pos, st);
    prof.end(b.dev, P_AAPP, st);
    // Where the chunk's attention boundary is: rows [0, nd) attend the dense causal cache, rows [nd, T) the
    // indexer's kept columns. A row's range ends at its own position, so every append above precedes anything that
    // reads it and the order of the stages below is free.
    int nd = 0;
    while (nd < T && !(dsa && pos0 + nd >= CHONK_ATTN_MAXPOS)) ++nd;
    // the indexer's keys for the dense rows: token() writes them after its own attend, and no row reads a position
    // past its own, so writing the whole dense stretch before the DSA rows' scores is the same order the cache sees.
    // One rows_dsa_key for the stretch (2 launches) in place of chonk_dsa_key a row (2 a row): the projection is one
    // weight read for the chunk's rows instead of one a row, and each row's key is that row's own matvec and norm bit
    // for bit (src/chonk_rows_dsa.cuh, tools/chonk_dsa_rows_test.cu).
    if (dsa && nd > 0) {
        prof.begin(b.dev, P_AKEY, st);
        rows_launches += 2;
        rows_dsa_key(rb.cur, N, iw, w.idx_kc + (size_t) pos0 * CHONK_DSA_KEYDIM, CHONK_DSA_KEYDIM, nd, rb.dsa_kraw,
                     st);
        prof.end(b.dev, P_AKEY, st);
    }
    // ...and the DSA rows' kept sets: their key rows, queries and four Wproj weights are one rows_dsa_index for the
    // stretch (3 launches: the tiled Wk matvec, the per-token prep -- key norm, query norm into qn and Wproj -- and
    // the tiled Wq_b matvec) -- after it every indexer key before a row is in the cache whatever row is asked, so
    // every row's scores and top-k read only what is in the cache. The ids land in the row's slice of the chunk
    // buffer; the attention downstream is batched. qn is the attention output scratch (rb.att), dead until at.core.
    if (nd < T) {
        const int nsel = T - nd;
        prof.begin(b.dev, P_AIDX, st);
        rows_launches += 3;
        rows_dsa_index(rb.cur + (int64_t) nd * N, N, iw, w.idx_kc + (size_t) (pos0 + nd) * CHONK_DSA_KEYDIM,
                       CHONK_DSA_KEYDIM, rb.dsa_q, rb.dsa_w, nsel, rb.dsa_kraw, rb.att, kAttRow, st);
        prof.end(b.dev, P_AIDX, st);
        // the one-token workspace's layout (chonk_dsa_step_fused): kraw, qn, q, w4, then score[max_pos] with the fast
        // top-k's words after it
        float* score = b.dsa_work + CHONK_DSA_KEYDIM + CHONK_DSA_NEMBD + CHONK_DSA_QDIM + CHONK_DSA_QHEADS;
        int* tws = (int*) (score + max_pos);
        // The scores and the top-k over a group of rows at a time (chonk_attn_pre.cuh): no row's scores read another
        // row's, and every key the stretch writes is already in the cache, so each row's ranking and kept ids are its
        // per-row call's bit for bit. One launch for the scores (a block two rows at a time, each key read once for
        // the two) and one for the top-k (a block a row, the four passes in shared memory), in place of five
        // launches a row.
        rows_dsa_sel(rb, max_pos);
        const int nbase = pos0 + nd + 1;   // row e scores positions 0..nbase+e-1
        prof.begin(b.dev, P_ASEL, st);
        if (rb.dsa_score != nullptr) {
            for (int e0 = 0; e0 < nsel; e0 += rb.dsa_sel_rows) {
                const int gn = std::min(rb.dsa_sel_rows, nsel - e0);
                rows_launches += 2;
                chonk_dsa_scores_rows(rb.dsa_q + (int64_t) e0 * CHONK_DSA_QDIM, CHONK_DSA_QDIM,
                                      rb.dsa_w + (int64_t) e0 * CHONK_DSA_QHEADS, CHONK_DSA_QHEADS, w.idx_kc,
                                      nbase + e0, gn, rb.dsa_score, rb.dsa_sel_stride, st);
                chonk_dsa_topk_rows(rb.dsa_score, rb.dsa_sel_stride, nbase + e0, gn, rb.dsa_tws, rb.dsa_sel_tws,
                                    rb.dsa_ids_chunk + (size_t) (nd + e0) * CHONK_DSA_TOPK, CHONK_DSA_TOPK, st);
            }
        } else {
            for (int t = nd; t < T; ++t) {
                const int pos = pos0 + t, e = t - nd;
                rows_launches += 5;
                chonk_dsa_scores(rb.dsa_q + (int64_t) e * CHONK_DSA_QDIM, rb.dsa_w + (int64_t) e * CHONK_DSA_QHEADS,
                                 w.idx_kc, pos + 1, score, st);
                chonk_dsa_topk_fast(score, pos + 1, pos + 1 < CHONK_DSA_TOPK ? pos + 1 : CHONK_DSA_TOPK, tws,
                                    b.dsa_mask, rb.dsa_ids_chunk + (size_t) t * CHONK_DSA_TOPK, b.dsa_n, st);
            }
        }
        prof.end(b.dev, P_ASEL, st);
    }
    // One batched attention for the chunk: the dense rows' causal ranges and the DSA rows' kept columns in one grid
    // (blockIdx.y over tokens, splits as the widest row needs), then one split fold -- two launches where the
    // per-row path took two per DSA row (and one for the dense ones). chonk_attn_chunk.cuh argues bit identity: a
    // row's extra splits are empty and the fold skips them, so each row's arithmetic is its own one-token call's.
    //
    // The chunk's rows go kAttnGroup at a time: the split buffers are per call (n_tok * nsplit * 4128 floats, and a
    // 4096-row chunk of a 2048-position context wants 1.1 GB of them). A group's split count is its widest row's, and
    // the rows of a group are the same rows, in the same order, as one call would give them, so the values are too.
    const bool dsa_rows = dsa && nd < T;
    prof.begin(b.dev, P_ACORE, st);
    for (int g0 = 0; g0 < T; g0 += kAttnGroup) {
        const int gT = std::min(kAttnGroup, T - g0);
        const int gd = std::min(std::max(nd - g0, 0), gT);
        const bool gdsa = dsa_rows && gd < gT;
        ++rows_launches;
        chonk_attn_chunk_heads(rb.q + (int64_t) g0 * kAttRow, kAttRow, b.head0, kc, vc, pos0 + g0,
                               g0 < nd ? pos0 + nd : 0, max_pos, gT, gd,
                               gdsa ? rb.dsa_ids_chunk + (size_t) g0 * CHONK_DSA_TOPK : nullptr,
                               gdsa ? CHONK_DSA_TOPK : 0, b.nhead, rb.att + (int64_t) g0 * kAttRow, kAttRow,
                               rb.att_ws, st);
    }
    prof.end(b.dev, P_ACORE, st);
    prof.begin(b.dev, P_APROJ, st);
    rows_q8_quant(rb.att + (int64_t) b.head0 * kHd, kAttRow, rb.xq_att, (int) w.wo.n_in, T, st);
    rows_mm_q8_mma(w.wo, rb.xq_att, rb.upd, T, N, st, false);
    prof.end(b.dev, P_APROJ, st);
}

}  // namespace

void Forward::rows(const int* toks, int n) {
    spec_rows_ = 0;   // a plain pass consumes the window: its state is the pre-window state
    rows_run(toks, n, nullptr);
}

// The chunk pass itself: rows(), or a speculative window when `spec` is set (verify()). A window is one chunk (so one
// weight read for all its rows) and keeps the state it started from, the rows' step inputs and every row's logits.
void Forward::rows_run(const int* toks, int n, SpecCtx* spec) {
    if (n <= 0) return;
    if (spec != nullptr && n > kSpecWinMax)
        rbad("a window of " + std::to_string(n) + " rows: the row path takes " + std::to_string(kSpecWinMax));
    // A diagnostic trace/dump is a one-token stage: run it as token() does, so this pass never changes what it shows.
    if (trace_ || dump_pos_ != -1) {
        if (spec != nullptr) rbad("a window with a trace or a dump: it is a one-token pass");
        for (int i = 0; i < n; ++i) token(toks[i], cur_pos_ + 1);
        return;
    }
    // A long-context model's indexer: every position's key is written -- below CHONK_ATTN_MAXPOS by chonk_dsa_key,
    // from there up by chonk_dsa_step_fused -- and a position at or above it attends by the indexer's selected ids
    // (see rows_attn).
    const bool dsa = n_attn_ > 0 && max_pos_ > CHONK_ATTN_MAXPOS;

    const Tensor& te = g_.t("token_embd.weight");
    const int nc = (int) cards_.size();
    // The pass's embeddings: each row's dequantized N floats (the GGUF mapping is host-readable only) staged in a
    // pinned bucket, copied into the row's first stream and broadcast to the other two on the card. A bucket's slot is
    // not rewritten until every card's copy of its last use has completed.
    static float* hemb = nullptr;   // [kEmbSlots][kEmbRows][N], pinned
    static cudaEvent_t hev[16][kEmbSlots] = {};
    static int hslot = 0;
    if (hemb == nullptr)
        rck(cudaHostAlloc((void**) &hemb, (size_t) kEmbSlots * kEmbRows * N * sizeof(float), cudaHostAllocDefault),
            "rows embedding staging");

    // The chunk width: kRowsChunk (1024) rows by default, up to kRowsMax (4096) with CHONK_ROWS_T, and no wider than
    // the scratch each card gave us (kRowsLite = 16 on a card that could not hold the wide set). 1024 is where the
    // measured rate peaks at both configurations of the GDN step: 2418 tokens, GPUs 1,2, chunk 64 / 1024 / 2048 / 4096
    // is 587 / 624 / 561 / 532 tok/s with the per-row recurrence, and 711 / 848 / 839 / 834 with the pipelined one
    // (CHONK_GDP_PIPE=1). The width stops paying past 1024 because the routed experts' union re-reads each expert's
    // weights once per tile of MOE_CHUNK_MT (4) pairs and its tail mix grows with the pairs per expert
    // (chonk_moe_chunk.cuh's job_n), so the expert stage's cost per token rises with the width while the projection
    // weights it was meant to amortize are already paid once per 16 rows by the tiled matmuls (kTileT).
    int cap = kRowsChunk;
    {
        const char* e = std::getenv("CHONK_ROWS_T");
        const int want = e != nullptr ? std::atoi(e) : 0;
        if (want > 0) cap = std::min(kRowsMax, want);
        for (CardState& b : cards_) cap = std::min(cap, rows_buf(b.dev, (int) b.ld)->cap);
    }
    // The pass is as wide as the residual streams that are resident: the scratch's own width, or CHONK_ROWS_PASS for
    // an A/B of the loop order (pass == chunk is the chunk-outer order this pass had before).
    int pass_rows = cap;
    if (const char* e = std::getenv("CHONK_ROWS_PASS")) {
        const int v = std::atoi(e);
        if (v > 0 && v < pass_rows) pass_rows = v;
    }
    if (spec != nullptr && n > cap)
        rbad("a window of " + std::to_string(n) + " rows: the scratch holds " + std::to_string(cap));
    RProf& prof = rows_prof();
    if (prof.on) prof.t0 = std::chrono::steady_clock::now();
    const char* dump_path = std::getenv("CHONK_ROWS_LOGITS");

    // the cards' partials in upd[t * stride .. + width): the ring for two peers, the pinned host otherwise (as
    // sum_across)
    // The exchange is chonk_ring_chunk.cuh's kernel in the PULL direction: this card's partial goes into its OWN slot
    // (a local store) and the peer's slot is read over the link, because a peer read runs at the link's rate (82.4 us
    // for 786 KB, 9.5 GB/s -- the DMA engine's 79.5) and a peer write from an SM does not (585.7 us for the same bytes
    // at 4x512, and worse with more blocks).  In situ a T=64 chunk's exchange went 517 -> 118 us (CHONK_ROWS_PROF,
    // 640 tokens: 300.2 -> 369.9 tok/s; 2418 tokens: 284.0 -> 344.2), and both cards' sums stay bit-identical
    // (--check: 16/16 and 64/64 rows, max|dlogit| 0).
    int ring_blocks = 8, ring_threads = 512;
    ring_chunk::shape(ring_blocks, ring_threads);
    // CHONK_RING_CHUNK_PROF=1 times the exchanges' phases (chonk_ring_chunk.cuh's Prof) and prints them with the
    // stage profile's report below.
    ring_chunk::Prof ring_prof;
    {
        const char* e = std::getenv("CHONK_RING_CHUNK_PROF");
        ring_prof.on = e != nullptr && e[0] != '\0' && e[0] != '0';
    }
    // CHONK_RING_PUSH=1 makes the exchange push-direction (the publisher stores into the peer's slot and the
    // receiver reads its own slot); default is the pull direction.
    bool ring_push_dir = false;
    if (const char* e = std::getenv("CHONK_RING_PUSH")) ring_push_dir = e[0] != '\0' && e[0] != '0';
    // CHONK_RING_F16_ERR accumulates the compressed partials' rounding error on the real activations.
    bool ring_diag = false;
    {
        const char* e = std::getenv("CHONK_RING_F16_ERR");
        ring_diag = e != nullptr && e[0] != '\0' && e[0] != '0';
    }
    static ring_chunk::RingDiag* ring_diag_buf[16] = {};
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
                // pull: my rows into my own slot and my tag into the peer's flag, then the peer's slot read over the
                // link and added out of my own memory
                if (ring_prof.on && ring_prof.d[b.dev] == nullptr) ring_prof.init(b.dev, ring_blocks, 8192);
                unsigned long long* rp = ring_prof.rec(b.dev);
                const int rx = rp != nullptr ? ring_prof.next(b.dev) : 0;
                ring_chunk::RingDiag* dg = nullptr;
                if (ring_diag) {
                    if (ring_diag_buf[b.dev] == nullptr) {
                        rck(cudaMalloc((void**) &ring_diag_buf[b.dev], sizeof(ring_chunk::RingDiag)),
                            "rows ring diag");
                        rck(cudaMemset(ring_diag_buf[b.dev], 0, sizeof(ring_chunk::RingDiag)), "rows ring diag");
                    }
                    dg = ring_diag_buf[b.dev];
                }
                float* rsend = ring_push_dir ? pb.ring_send : rb.ring_send;
                float* rrecv = ring_push_dir ? rb.ring_send : pb.ring_send;
                ring_chunk::push(rb.upd, rsend, rrecv, pb.ring_flag, rb.ring_flag, rb.ring_cnt,
                                 rb.ring_tag, T, width, stride, ring_blocks, ring_threads, b.stream, rp, rx, dg,
                                 cap * N);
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
        // A pass: the rows whose residual streams are resident at once. Within it the loop is layer-outer,
        // chunk-inner -- every chunk of the pass runs a layer before the next layer starts -- so a layer's weights
        // stream once for the whole pass (chunk-outer, the order this loop had at 64 rows, reads them once per chunk).
        const int pos0 = cur_pos_ + 1;
        int P = std::min(pass_rows, n - off);
        if (pos0 + P > max_pos_) {
            P = max_pos_ - pos0;
            if (P <= 0)
                rbad("position " + std::to_string(pos0) + " beyond the cache (" + std::to_string(max_pos_) + ")");
        }
        // the pass's embeddings, a pinned bucket at a time
        for (int e0 = 0; e0 < P; e0 += kEmbRows) {
            const int Eb = std::min(kEmbRows, P - e0);
            float* hp = hemb + (size_t) hslot * kEmbRows * N;
            for (CardState& b : cards_) {
                if (hev[b.dev][hslot] == nullptr) continue;
                cudaSetDevice(b.dev);
                rck(cudaEventSynchronize(hev[b.dev][hslot]), "rows emb slot");
            }
            for (int t = 0; t < Eb; ++t) {
                const int id = toks[off + e0 + t];
                if (id < 0 || id >= geo_.n_vocab) rbad("token id " + std::to_string(id));
                q8_0_dequant_row((const q8_0_block*) (te.data + (size_t) id * te.row_bytes()), hp + (size_t) t * N, N);
            }
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                prof.begin(b.dev, P_EMB, b.stream);
                rck(cudaMemcpy2DAsync(rb.x + (int64_t) e0 * 3 * N, (size_t) 3 * N * sizeof(float), hp,
                                      (size_t) N * sizeof(float), (size_t) N * sizeof(float), (size_t) Eb,
                                      cudaMemcpyHostToDevice, b.stream), "rows embedding");
                rows_emb_streams(rb.x + (int64_t) e0 * 3 * N, 3 * N, N, Eb, b.stream);
                if (hev[b.dev][hslot] == nullptr)
                    rck(cudaEventCreateWithFlags(&hev[b.dev][hslot], cudaEventDisableTiming), "rows emb event");
                rck(cudaEventRecord(hev[b.dev][hslot], b.stream), "rows emb event");
                prof.end(b.dev, P_EMB, b.stream);
            }
            hslot = (hslot + 1) % kEmbSlots;
        }

        int attn_slot = 0;
        // The wide exchange's fused form (chonk_ring_chunk.cuh's k_fuse): the ring sum, the residual write and the
        // next read/norm/quant run as one kernel.  Only the default f32 pull exchange on two cards with the default
        // ring shape uses it; CHONK_RING_FUSE=0 keeps the separate launches for the A/B.
        auto ring_fuse_usable = [&]() -> bool {
            if (!peer_ || nc != 2) return false;
            if (std::getenv("CHONK_NOSUM")) return false;
            if (const char* e = std::getenv("CHONK_RING_FUSE"); e != nullptr && e[0] == '0') return false;
            if (ring_push_dir || ring_diag) return false;
            if (ring_chunk::mode_from_env() != ring_chunk::RING_F32 &&
                ring_chunk::mode_from_env() != ring_chunk::RING_B24)
                return false;
            if (ring_blocks != 8 && ring_blocks != 16 && ring_blocks != 32) return false;
            return true;
        };
        // A fused exchange left the next layer's prep in rb.xq_n / xq_s / sc / cur: skip its separate prep launch.
        bool prep_fused = false;
        // One layer's work on one chunk of the pass. Every stage is the chunk pass's own; `c0` is the chunk's first
        // row of the pass, so its residual streams are the pass buffer's rows [c0, c0 + T) and its first position is
        // pos0 + c0.
        auto layer_chunk = [&](int l, int c0, int T) {
            const uint8_t kind = geo_.kinds[(size_t) l];
            const bool attn = (kind & ATTN) != 0;
            const bool moe = (kind & MOE) != 0;
            const bool skip_prep = prep_fused;
            prep_fused = false;
            ++prof.chunks;
            prof.tokens += T;
            // the MoE shortcut is the pre-attention read; the mixer's input is the attention read
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                const float* xc = rb.x + (int64_t) c0 * 3 * N;   // this chunk's rows of the pass
                // Only the attention layers' DSA indexer still reads the normed floats (rows_dsa_key/index);
                // the mixer/FFN stages quantize them and never read rb.cur.
                const bool need_cur = attn && dsa;
                if (!skip_prep) {
                    prof.begin(b.dev, P_PREP, b.stream);
                    if (moe) {
                        // the shortcut and the attention read see the same three streams: one read builds both
                        rows_hc_norm2_q8(xc, 3 * N, w.moe_read, w.pre_exp_norm, rb.sc, N, rb.xq_s,
                                         w.hc_attn_read, w.attn_norm, need_cur ? rb.cur : nullptr, N, rb.xq_n,
                                         T, N, geo_.eps, b.stream);
                    } else {
                        rows_hc_norm_q8(xc, 3 * N, w.hc_attn_read, w.attn_norm, need_cur ? rb.cur : nullptr, N,
                                        rb.xq_n, T, N, geo_.eps, b.stream);
                    }
                    prof.end(b.dev, P_PREP, b.stream);
                }
                if (attn) {
                    rows_attn(b, w, rb, attn_slot, pos0 + c0, T, max_pos_, dsa, b.stream);
                } else {
                    prof.begin(b.dev, P_GDN, b.stream);
                    rows_gdp(b, w, rb, l, T, geo_.eps, spec, geo_.n_ssm_groups, b.stream);
                    prof.end(b.dev, P_GDN, b.stream);
                }
            }
            // ring sum + residual write (+ the FFN prep read for a DENSE/MOE layer) in one launch
            bool ffn_prep_fused = false;
            bool fused_c = false;
            if (ring_fuse_usable()) {
                const bool has_ffn = (kind & (DENSE | MOE)) != 0;
                const bool next_prep = !has_ffn && l + 1 < geo_.n_layer && P <= cap;
                const uint8_t nk = next_prep ? geo_.kinds[(size_t) (l + 1)] : 0;
                const bool ncur = (nk & ATTN) != 0 && dsa;
                const int sites = has_ffn ? 1 : (next_prep ? ((nk & MOE) != 0 ? 2 : 1) : 0);
                ring_chunk::FuseSite fs0[2], fs1[2];
                bool ok = cards_.size() == 2;
                for (int c = 0; ok && c < 2; ++c) {
                    CardState& b = cards_[(size_t) c];
                    CardState& p = cards_[(size_t) (1 - c)];
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    RowsBuf& pb = *rows_buf(p.dev, (int) p.ld);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    if (has_ffn) {
                        fs0[c] = ring_chunk::FuseSite{w.hc_ffn_read, w.ffn_norm, nullptr, N, rb.xq_n};
                    } else if (sites > 0) {
                        const LayerW& nw = lw_[(size_t) b.card][(size_t) (l + 1)];
                        if (sites == 2) {
                            fs0[c] = ring_chunk::FuseSite{nw.moe_read, nw.pre_exp_norm, rb.sc, N, rb.xq_s};
                            fs1[c] = ring_chunk::FuseSite{nw.hc_attn_read, nw.attn_norm,
                                                          ncur ? rb.cur : nullptr, N, rb.xq_n};
                        } else {
                            fs0[c] = ring_chunk::FuseSite{nw.hc_attn_read, nw.attn_norm,
                                                          ncur ? rb.cur : nullptr, N, rb.xq_n};
                        }
                    }
                    if (!ring_chunk::fuse_check(rb.x + (int64_t) c0 * 3 * N, w.hc_attn_mix, w.hc_attn_write,
                                                rb.upd, rb.ring_send, pb.ring_send, T, N, N, cap * N, ring_blocks,
                                                sites, fs0[c], fs1[c]))
                        ok = false;
                }
                if (ok) {
                    prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
                    for (int c = 0; c < 2; ++c) {
                        CardState& b = cards_[(size_t) c];
                        CardState& p = cards_[(size_t) (1 - c)];
                        RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                        RowsBuf& pb = *rows_buf(p.dev, (int) p.ld);
                        const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                        cudaSetDevice(b.dev);
                        ++rows_launches;
                        if (ring_prof.on && ring_prof.d[b.dev] == nullptr)
                            ring_prof.init(b.dev, ring_blocks, 8192);
                        unsigned long long* rp = ring_prof.rec(b.dev);
                        const int rx = rp != nullptr ? ring_prof.next(b.dev) : 0;
                        ring_chunk::push_fuse(rb.x + (int64_t) c0 * 3 * N, w.hc_attn_mix, w.hc_attn_write,
                                              rb.upd, rb.ring_send, pb.ring_send, pb.ring_flag, rb.ring_flag,
                                              rb.ring_cnt, rb.ring_tag, T, N, N, cap * N, ring_blocks, sites,
                                              fs0[c], fs1[c], geo_.eps, b.stream, rp, rx);
                    }
                    prof.end(cards_[0].dev, P_RING, cards_[0].stream);
                    fused_c = true;
                    ffn_prep_fused = has_ffn;
                    if (next_prep && sites > 0) prep_fused = true;
                }
            }
            if (!fused_c) {
                prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
                sum_rows(N, T);
                prof.end(cards_[0].dev, P_RING, cards_[0].stream);
                for (CardState& b : cards_) {
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    cudaSetDevice(b.dev);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    prof.begin(b.dev, P_WRITE, b.stream);
                    rows_hc_write(rb.x + (int64_t) c0 * 3 * N, w.hc_attn_mix, w.hc_attn_write, rb.upd,
                                  rb.x + (int64_t) c0 * 3 * N, T, N, b.stream);
                    prof.end(b.dev, P_WRITE, b.stream);
                }
            }
            if ((kind & (DENSE | MOE)) == 0) return;

            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                if (!ffn_prep_fused) {
                    prof.begin(b.dev, P_PREP, b.stream);
                    rows_hc_norm_q8(rb.x + (int64_t) c0 * 3 * N, 3 * N, w.hc_ffn_read, w.ffn_norm, nullptr, N,
                                    rb.xq_n, T, N, geo_.eps, b.stream);
                    prof.end(b.dev, P_PREP, b.stream);
                }
                prof.begin(b.dev, (kind & DENSE) != 0 ? P_DENSE : P_MOE, b.stream);
                if ((kind & DENSE) != 0) {
                    rows_mm_q8_mma(w.ffn_up, rb.xq_n, rb.gu, T, kGuMax, b.stream, true);
                    rows_sqrelu(rb.gu, kGuMax, (int) w.ffn_up.n_out, T, b.stream);
                    // a down projection wider than the q8_1 scratch takes matvec's f32 fallback, as token() does
                    // (rows_mm_f32 says why the chunk cannot afford to widen that one to q8)
                    if (w.ffn_down.n_in > N) {
                        rows_mm_f32(w.ffn_down, rb.gu, kGuMax, rb.upd, T, N, b.stream);
                    } else {
                        rows_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.ffn_down.n_in, T, b.stream);
                        rows_mm_q8_mma(w.ffn_down, rb.xq_gu, rb.upd, T, N, b.stream, true);
                    }
                } else {
                    // the router over the chunk, then the latent down projection and the ten experts per row.
                    // The scores are one launch over all T rows (chonk_router_scores_chunk, src/chonk_router.cuh):
                    // a T-row GEMM over the 512 x 3072 f32 matrix which loads it once a chunk into the warps'
                    // registers instead of once a row (229 -> 94 ms of the 2418-token pass, bit-identical).
                    ++rows_launches;
                    chonk_router_scores_chunk((const float*) w.router.w, rb.sc, w.router_bias, T, geo_.n_exp, N,
                                              rb.prob, rb.sel, b.stream);
                    ++rows_launches;
                    chonk_router_select(rb.prob, rb.sel, geo_.n_exp, geo_.n_topk, CHONK_ROUTER_SCALE, rb.ids,
                                        rb.wts, T, b.stream);
                    rows_mm_q8_mma(w.latent_down, rb.xq_s, rb.latent, T, LAT, b.stream, false);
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
                        // the union's per-pair scratch is sized for the widest chunk this device has run: a chunk
                        // width is the caller's (CHONK_ROWS_T), so a narrower first call must not pin the buffers
                        const int64_t npair = (int64_t) cap * geo_.n_topk;
                        if (rb.nff < nff || rb.npair < npair) {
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
                            rb.npair = (int) npair;
                        }
                        moe_done = moe_chunk::moe_chunk_union(
                                geo_.n_exp, w.up_exps.w, w.up_exps_stride, w.down_exps.w, w.down_exps_stride, nff,
                                LAT, rb.ids, rb.wts, geo_.n_topk, T, rb.latent, rb.moe_u_gu, rb.moe_u_y,
                                rb.moe_u_hist, b.moe_tickets, rb.upd, N, moe_chunk::moe_chunk_cfg(T), MoeLayout{},
                                b.stream);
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
                    // Fused paths (CHONK_Q8_PROJ_FUSE=0 keeps the separate kernels): norm+quant one pass over the
                    // latent rows, sqrelu+quant one pass over gu, and the down projection's owner-add epilogue
                    // (the owning card's latent slice is added, the other card's overwritten -- the memset and
                    // rows_add are then gone). All three are bit-identical to the kernels they replace.
                    const bool fu = q8proj::q8p_proj_fuse_on();
                    const bool down_q8 = w.down_sh.n_in <= N;
                    const bool dfuse = fu && down_q8 && q8proj::q8_proj_mma_on() &&
                                       ((w.down_sh.type == T_Q8_0 &&
                                         q8proj::q8_proj_mma_shape((int) w.down_sh.n_in, T)) ||
                                        (w.down_sh.type == T_Q8_PACK &&
                                         q8proj::q8p_proj_mma_shape((int) w.down_sh.n_in, T)));
                    const bool upq = fu && down_q8 && (int) w.up_sh.n_out == (int) w.down_sh.n_in &&
                                     ((int) w.up_sh.n_out % 32) == 0 && ((int) w.down_sh.n_in % 32) == 0;
                    if (fu && q8proj::rows_rmsnorm_quant_shape(LAT)) {
                        q8proj::rows_rmsnorm_quant(rb.upd, N, w.routed_norm, rb.xq_lat, LAT, T, geo_.eps, b.stream);
                        ++rows_launches;
                    } else {
                        rows_rms_norm(rb.upd, N, w.routed_norm, rb.ln, LAT, T, LAT, geo_.eps, b.stream);
                        rows_q8_quant(rb.ln, LAT, rb.xq_lat, LAT, T, b.stream);
                    }
                    if (!dfuse) {
                        ++rows_launches;
                        rck(cudaMemsetAsync(rb.upd, 0, (size_t) T * N * sizeof(float), b.stream), "rows upd zero");
                    }
                    rows_mm_q8_mma(w.latent_up, rb.xq_lat, rb.upd + w.latent_up_row0, T, N, b.stream, false);
                    rows_mm_q8_mma(w.up_sh, rb.xq_n, rb.gu, T, kGuMax, b.stream, false);
                    // the shared expert's down projection is the same 6144-wide shape and the same f32 fallback
                    if (down_q8) {
                        if (upq) {
                            q8proj::rows_sqrelu_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.down_sh.n_in, T, b.stream);
                            ++rows_launches;
                        } else {
                            rows_sqrelu(rb.gu, kGuMax, (int) w.up_sh.n_out, T, b.stream);
                            rows_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.down_sh.n_in, T, b.stream);
                        }
                        if (dfuse) {
                            if (w.down_sh.type == T_Q8_0)
                                q8proj::q8_proj_mma_add_owner(
                                        (const q8_0_block *) w.down_sh.w, rb.xq_gu, rb.upd, (int) w.down_sh.n_out,
                                        (int) w.down_sh.n_in, T, N, (int) w.latent_up_row0,
                                        (int) (w.latent_up_row0 + w.latent_up.n_out), b.stream);
                            else
                                q8proj::q8p_proj_mma_add_owner(
                                        pack_view(w.down_sh), rb.xq_gu, rb.upd, (int) w.down_sh.n_out,
                                        (int) w.down_sh.n_in, T, N, (int) w.latent_up_row0,
                                        (int) (w.latent_up_row0 + w.latent_up.n_out), b.stream);
                            ++rows_launches;
                        } else {
                            rows_mm_q8_mma(w.down_sh, rb.xq_gu, rb.sh, T, N, b.stream, false);
                            rows_add(rb.upd, rb.sh, (int64_t) T * N, b.stream);
                        }
                    } else {
                        rows_sqrelu(rb.gu, kGuMax, (int) w.up_sh.n_out, T, b.stream);
                        rows_mm_f32(w.down_sh, rb.gu, kGuMax, rb.sh, T, N, b.stream);
                        rows_add(rb.upd, rb.sh, (int64_t) T * N, b.stream);
                    }
                    prof.end(b.dev, P_SH, b.stream);
                }
            }
            // FFN ring sum + residual write, and on a one-chunk pass the next layer's prep read of those streams
            bool fused_h = false;
            if (ring_fuse_usable()) {
                const bool next_prep = l + 1 < geo_.n_layer && P <= cap;
                int sites = 0;
                const uint8_t nk = next_prep ? geo_.kinds[(size_t) (l + 1)] : 0;
                const bool ncur = (nk & ATTN) != 0 && dsa;
                if (next_prep) sites = (nk & MOE) != 0 ? 2 : 1;
                ring_chunk::FuseSite fs0[2], fs1[2];
                bool ok = cards_.size() == 2;
                for (int c = 0; ok && c < 2; ++c) {
                    CardState& b = cards_[(size_t) c];
                    CardState& p = cards_[(size_t) (1 - c)];
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    RowsBuf& pb = *rows_buf(p.dev, (int) p.ld);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    if (sites > 0) {
                        const LayerW& nw = lw_[(size_t) b.card][(size_t) (l + 1)];
                        if (sites == 2) {
                            fs0[c] = ring_chunk::FuseSite{nw.moe_read, nw.pre_exp_norm, rb.sc, N, rb.xq_s};
                            fs1[c] = ring_chunk::FuseSite{nw.hc_attn_read, nw.attn_norm,
                                                          ncur ? rb.cur : nullptr, N, rb.xq_n};
                        } else {
                            fs0[c] = ring_chunk::FuseSite{nw.hc_attn_read, nw.attn_norm,
                                                          ncur ? rb.cur : nullptr, N, rb.xq_n};
                        }
                    }
                    if (!ring_chunk::fuse_check(rb.x + (int64_t) c0 * 3 * N, w.hc_ffn_mix, w.hc_ffn_write,
                                                rb.upd, rb.ring_send, pb.ring_send, T, N, N, cap * N, ring_blocks,
                                                sites, fs0[c], fs1[c]))
                        ok = false;
                }
                if (ok) {
                    prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
                    for (int c = 0; c < 2; ++c) {
                        CardState& b = cards_[(size_t) c];
                        CardState& p = cards_[(size_t) (1 - c)];
                        RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                        RowsBuf& pb = *rows_buf(p.dev, (int) p.ld);
                        const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                        cudaSetDevice(b.dev);
                        ++rows_launches;
                        if (ring_prof.on && ring_prof.d[b.dev] == nullptr)
                            ring_prof.init(b.dev, ring_blocks, 8192);
                        unsigned long long* rp = ring_prof.rec(b.dev);
                        const int rx = rp != nullptr ? ring_prof.next(b.dev) : 0;
                        ring_chunk::push_fuse(rb.x + (int64_t) c0 * 3 * N, w.hc_ffn_mix, w.hc_ffn_write,
                                              rb.upd, rb.ring_send, pb.ring_send, pb.ring_flag, rb.ring_flag,
                                              rb.ring_cnt, rb.ring_tag, T, N, N, cap * N, ring_blocks, sites,
                                              fs0[c], fs1[c], geo_.eps, b.stream, rp, rx);
                    }
                    prof.end(cards_[0].dev, P_RING, cards_[0].stream);
                    fused_h = true;
                    if (sites > 0) prep_fused = true;
                }
            }
            if (!fused_h) {
                prof.begin(cards_[0].dev, P_RING, cards_[0].stream);
                sum_rows(N, T);
                prof.end(cards_[0].dev, P_RING, cards_[0].stream);
                for (CardState& b : cards_) {
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    cudaSetDevice(b.dev);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    prof.begin(b.dev, P_WRITE, b.stream);
                    rows_hc_write(rb.x + (int64_t) c0 * 3 * N, w.hc_ffn_mix, w.hc_ffn_write, rb.upd,
                                  rb.x + (int64_t) c0 * 3 * N, T, N, b.stream);
                    prof.end(b.dev, P_WRITE, b.stream);
                }
            }
        };

        // Layer-outer, chunk-inner: a layer's weights stream once for the whole pass, its chunks one after another on
        // the same card streams (a chunk's exchange and the next chunk's compute overlap is a separate change). The
        // chunks run in row order, so the GDN state chain, the attention cache and the indexer's keys see rows in the
        // order token() would.
        for (int l = 0; l < geo_.n_layer; ++l) {
            // Pre-convert this layer's Q8 weights to f16 once for the pass's chunks; the tiles stage them directly.
            projf16::clear();
            if (proj_f16_on() && std::min(cap, P) >= q8proj::kProjMinT) {
                for (CardState& b : cards_) {
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    cudaSetDevice(b.dev);
                    prof.begin(b.dev, P_CONV, b.stream);
                    proj_f16_prepare(rb, w, b.stream);
                    prof.end(b.dev, P_CONV, b.stream);
                }
            }
            for (int c0 = 0; c0 < P; c0 += cap) layer_chunk(l, c0, std::min(cap, P - c0));
            if ((geo_.kinds[(size_t) l] & ATTN) != 0) ++attn_slot;
        }

        // The head for the pass's last row: the three streams' weighted read, its norm, this card's vocabulary rows.
        // With CHONK_ROWS_LOGITS set it runs for every row of the pass and each row's logits are gathered to the host,
        // so the per-row contract against token() can be measured (the tool compares them).
        //
        // A window takes every row, through the row path: one weight read of the head for the window's rows instead
        // of a head_matvec a row (427.8 MB a card for each row, the token's largest single weight read). Its per-row
        // arithmetic is q8_0_matvec_dp4a's, which head_matvec_kernel's is too, and tools/chonk_spec_test.cu holds a
        // window's rows to token()'s logits bit for bit.
        const bool dump_all = dump_path != nullptr;
        static std::vector<float> hlog;   // one row's logits, the cards' shards spliced together
        static bool wrote_any = false;
        if (dump_all && hlog.size() < (size_t) geo_.n_vocab) hlog.resize((size_t) geo_.n_vocab);
        if (spec != nullptr) {
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const size_t c = (size_t) b.card;
                prof.begin(b.dev, P_HEAD, b.stream);
                for (int t = 0; t < P; ++t)
                    elem_hc_read_norm_f4(rb.x + (int64_t) t * 3 * N, head_read_[c], out_norm_[c],
                                         rb.cur + (int64_t) t * N, N, geo_.eps, b.stream);
                rows_q8_quant(rb.cur, N, rb.xq_n, N, P, b.stream);
                rows_mm(output_[c], rb.xq_n, spec_buf(b.dev)->slogits, P, (int) vn_[c], b.stream);
                prof.end(b.dev, P_HEAD, b.stream);
            }
        }
        for (int t = dump_all ? 0 : P - 1; spec == nullptr && t < P; ++t) {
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
        cur_pos_ = spec != nullptr ? pos0 - 1 : pos0 + P - 1;
        off += P;
    }
    projf16::clear();
    if (prof.on) prof.report();
    if (ring_prof.on) ring_prof.finish("chunk");
    if (ring_diag) {
        for (int c = 0; c < nc; ++c) {
            CardState& b = cards_[(size_t) c];
            if (ring_diag_buf[b.dev] == nullptr) continue;
            cudaSetDevice(b.dev);
            rck(cudaStreamSynchronize(b.stream), "rows ring diag sync");
            ring_chunk::RingDiag h;
            rck(cudaMemcpy(&h, ring_diag_buf[b.dev], sizeof(h), cudaMemcpyDeviceToHost), "rows ring diag");
            const double rmsrel = h.sqval > 0.0 ? std::sqrt(h.sqdiff / h.sqval) : 0.0;
            std::printf("ring diag dev %d: %llu values, max|partial| %.4g, max|err| %.4g, max rel %.4g, "
                        "rms rel %.4g\n",
                        b.dev, h.count, (double) h.maxval, (double) h.maxdiff, (double) h.maxrel, rmsrel);
            std::fflush(stdout);
            rck(cudaMemset(ring_diag_buf[b.dev], 0, sizeof(ring_chunk::RingDiag)), "rows ring diag reset");
        }
    }
}

// ---- the speculative window ---------------------------------------------------------------------------------
// verify() runs the window through the row path (rows_run above) and answers each row's greedy token; commit() keeps
// the window's first n rows and drops the rest. What the sequence keeps between two tokens -- the GDN state and the
// conv windows, and why nothing else -- is chonk_spec.cuh's note; the state is kept once, where the window started (one
// copy a card), and a rollback of a partial window restores it and replays the rows that stood (spec_replay) rather
// than copying the state at every row boundary. A step's rows are a chain -- row t+1's state is row t's output -- so
// the pass must write it in place and the copy is the only way back.
//
// A pass's rows are one chunk, so a row's arithmetic is what token() would do at that position (rows_run's contract:
// every kernel is the one-token path's own or a bit-identical row twin), and one row's state step does not depend on
// how many rows the chunk holds: the replay of rows 0..n-1 from the window's start state is the state the pass itself
// would be at had it stopped there. That is what makes a commit's next token the sequential decode's next token.

std::vector<int> Forward::verify(const std::vector<int>& rows, bool want_logits) {
    const int T = (int) rows.size();
    if (T < 1) rbad("verify: an empty window");
    if (T > kSpecWinMax)
        rbad("verify: a window of " + std::to_string(T) + " rows (the row path takes " + std::to_string(kSpecWinMax) +
             ")");
    if (spec_rows_ > 0)
        rbad("verify: the previous " + std::to_string(spec_rows_) + "-row window is still open (commit it)");
    if (cur_pos_ + T >= max_pos_)
        rbad("verify: a window at " + std::to_string(cur_pos_ + 1) + ".." + std::to_string(cur_pos_ + T) +
             " beyond the cache (" + std::to_string(max_pos_) + ")");
    // The WY solve reassociates the deltas a sub-chunk applies together, so its rows are not the one-token path's and
    // a rollback could not be bit-exact; a window needs the bit-identical form.
    if (gdpchunk::gdp_wy_on())
        rbad("verify: CHONK_GDN_WY=1 reassociates the GDN step and a window needs the bit-identical form");
    for (CardState& b : cards_) {
        spec_reserve(b, geo_.n_layer, T, (int) vn_[(size_t) b.card]);
        // the state the window starts from: the pass advances b.state as usual (a step's rows are a chain), so the
        // rollback needs this copy -- one per card, 15.7 MB, and it is what commit(n < T) replays from
        cudaSetDevice(b.dev);
        rck(cudaMemcpyAsync(spec_buf(b.dev)->state, b.state,
                            (size_t) ((int64_t) geo_.n_layer * b.ngroup * GS * sizeof(float)),
                            cudaMemcpyDeviceToDevice, b.stream), "spec state save");
    }
    sync();

    SpecCtx spec;
    spec.T = T;
    spec.pos0 = cur_pos_ + 1;
    spec_pos0_ = spec.pos0;
    spec_logits_.clear();
    rows_run(rows.data(), T, &spec);

    // every row's greedy token, merged here: 8 bytes a card a row across the bus
    std::vector<float> bv((size_t) T), bbest((size_t) T, -INFINITY);
    std::vector<int> bi((size_t) T), best((size_t) T, 0);
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        SpecBuf* s = spec_buf(b.dev);
        const int vn = (int) vn_[(size_t) b.card];
        spec_row_argmax(s->slogits, vn, vn, T, s->sbestv, s->sbesti, b.stream);
        rck(cudaMemcpyAsync(bv.data(), s->sbestv, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, b.stream),
            "spec best v");
        rck(cudaMemcpyAsync(bi.data(), s->sbesti, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, b.stream),
            "spec best i");
        rck(cudaStreamSynchronize(b.stream), "spec best sync");
        for (int t = 0; t < T; ++t) {   // the merge argmax() makes: the greater logit, and a tie keeps the lower id
            if (bv[(size_t) t] > bbest[(size_t) t]) {
                bbest[(size_t) t] = bv[(size_t) t];
                best[(size_t) t] = (int) v0_[(size_t) b.card] + bi[(size_t) t];
            }
        }
    }
    spec_best_.swap(best);

    if (want_logits) {
        spec_logits_.assign((size_t) T * (size_t) geo_.n_vocab, 0.0f);
        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const size_t c = (size_t) b.card;
            rck(cudaMemcpy2DAsync(spec_logits_.data() + (size_t) v0_[c], (size_t) geo_.n_vocab * sizeof(float),
                                  spec_buf(b.dev)->slogits, (size_t) vn_[c] * sizeof(float),
                                  (size_t) vn_[c] * sizeof(float), (size_t) T, cudaMemcpyDeviceToHost, b.stream),
                "spec logits");
        }
        sync();
    }
    spec_rows_ = T;
    cur_pos_ = spec.pos0 - 1;   // an open window leaves the sequence where it was
    return spec_best_;
}

int Forward::row_best(int row) const {
    if (row < 0 || row >= spec_rows_)
        rbad("row_best: row " + std::to_string(row) + " of a " + std::to_string(spec_rows_) + "-row window");
    return spec_best_[(size_t) row];
}

// The trunk's read at one of the last pass's positions, through the head's own read and output norm: the hidden the head
// turns into logits, and the input the MTP draft layer takes. The pass keeps the chunk's (or the window's) residual
// streams row by row in RowsBuf::x, so this is one read of 3N floats, one norm, and N floats across the bus -- no
// second pass over the model.
void Forward::hidden(int row, std::vector<float>& out) const {
    const CardState& b = cards_[0];
    cudaSetDevice(b.dev);
    const float* src = nullptr;
    if (row < 0) {
        if (cur_pos_ < 0) rbad("hidden: no position in flight");
        src = b.x;                                        // the one-token path's last token
    } else {
        RowsBuf* rb = rows_buf(b.dev, (int) b.ld);
        if (row >= rb->cap) rbad("hidden: row " + std::to_string(row) + " beyond the row scratch");
        src = rb->x + (int64_t) row * 3 * N;
    }
    static float* stage[16] = {};
    if (stage[b.dev] == nullptr)
        rck(cudaMalloc((void**) &stage[b.dev], (size_t) N * sizeof(float)), "hidden staging");
    elem_hc_read_norm_f4(src, head_read_[0], out_norm_[0], stage[b.dev], N, geo_.eps, b.stream);
    out.assign((size_t) N, 0.f);
    rck(cudaMemcpyAsync(out.data(), stage[b.dev], (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, b.stream),
        "hidden D2H");
    rck(cudaStreamSynchronize(b.stream), "hidden sync");
}

void Forward::row_logits(int row, std::vector<float>& out) const {
    if (row < 0 || row >= spec_rows_)
        rbad("row_logits: row " + std::to_string(row) + " of a " + std::to_string(spec_rows_) + "-row window");
    const size_t nv = (size_t) geo_.n_vocab;
    if (spec_logits_.size() != nv * (size_t) spec_rows_)
        rbad("row_logits: the window was verified without logits (verify(rows, true))");
    out.assign(spec_logits_.begin() + (int64_t) row * (int64_t) nv, spec_logits_.begin() + (int64_t) (row + 1) * (int64_t) nv);
}

int Forward::row_topk(int row, int k, std::vector<int>& ids, std::vector<float>& vals) {
    if (row < 0 || row >= spec_rows_)
        rbad("row_topk: row " + std::to_string(row) + " of a " + std::to_string(spec_rows_) + "-row window");
    float* lg[16] = {};   // one pointer a card: the sampler's machinery over a window's row
    for (CardState& b : cards_)
        lg[b.card] = spec_buf(b.dev)->slogits + (int64_t) row * vn_[(size_t) b.card];
    merged_topk(lg);
    const int n = k > 0 && k < CHONK_TOPK_N ? k : CHONK_TOPK_N;
    ids.assign(h_top_i_, h_top_i_ + n);
    vals.assign(h_top_v_, h_top_v_ + n);
    return n;
}

int Forward::row_sample(int row, float temp, float top_p, int top_k, float min_p, double u) {
    if (row < 0 || row >= spec_rows_)
        rbad("row_sample: row " + std::to_string(row) + " of a " + std::to_string(spec_rows_) + "-row window");
    float* lg[16] = {};
    for (CardState& b : cards_)
        lg[b.card] = spec_buf(b.dev)->slogits + (int64_t) row * vn_[(size_t) b.card];
    return sample_lists(lg, temp, top_p, top_k, min_p, u);
}

void Forward::commit(int n) {
    if (n < 0) rbad("commit: " + std::to_string(n) + " rows");
    if (spec_rows_ <= 0) {
        if (n != 0) rbad("commit: " + std::to_string(n) + " rows with no window open");
        return;
    }
    const int T = spec_rows_;
    if (n > T) rbad("commit: " + std::to_string(n) + " rows of a " + std::to_string(T) + "-row window");
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        SpecBuf* s = spec_buf(b.dev);
        if (n < T) {
            // the window ran past what stood: back to the state it started from, then the accepted prefix's own rows
            rck(cudaMemcpyAsync(b.state, s->state,
                                (size_t) ((int64_t) geo_.n_layer * b.ngroup * GS * sizeof(float)),
                                cudaMemcpyDeviceToDevice, b.stream), "spec state restore");
            for (int l = 0; l < geo_.n_layer; ++l) {
                if (n == 0 || (geo_.kinds[(size_t) l] & ATTN) != 0) continue;
                spec_replay(b, lw_[(size_t) b.card][(size_t) l], l, n, T, geo_.n_ssm_groups, geo_.eps, b.stream);
            }
        }
        // the conv windows: per layer, the three rows the prefix's last token leaves (rows 0..2 of the journal are
        // the window's own start, so n == 0 restores them as they were)
        for (int l = 0; l < geo_.n_layer; ++l) {
            const SpecJour j = spec_jour(s, l, T, (int) b.ld);
            rck(cudaMemcpyAsync(b.win + (int64_t) l * 4 * b.ld, j.gw + (int64_t) n * b.ld,
                                (size_t) 3 * b.ld * sizeof(float), cudaMemcpyDeviceToDevice, b.stream),
                "spec win keep");
        }
    }
    cur_pos_ = spec_pos0_ + n - 1;
    sync();
    spec_rows_ = 0;
}

}  // namespace fnx::chonk
