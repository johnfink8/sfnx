// Mistral 5 Nano's per-card buffers (nano_engine.cu, nano_prefill.cu): the Engine of engine.hpp built for FNX_MODEL=nano.
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <functional>
#include <unordered_map>
#include <vector>

#include "kernels.hpp"
#include "model.hpp"
#include "nano_kernels.hpp"
#include "nano_ring.cuh"
#include "pf_ring_plan.hpp"
#include "owned.hpp"

namespace fnx {
struct SharedProjection;

// a lane's state on one card: its page table, the GDP states and conv histories; the engine's current-lane pointers in
// CardBuf are a copy of the lane's (Engine::use_lane)
struct LaneDev {
    int* replica[2]{};
    int* pt = nullptr;
    std::vector<float*> S, chist;
    int* ctl = nullptr;               // [2]: the lane's position and tag in a batched window
    int* mrope = nullptr;             // never set: Nano has no rotary (engine_common.cu reads it for images)
    int* mrope_buf = nullptr;
};

// the widest q8_1 row the window quantizes besides the FFN's: a stream read (N), the attention's heads, the GDP output,
// the latent
constexpr int NANO_XQ_COLS = N;
static_assert(NANO_XQ_COLS >= NANO_NQ_MAX * HD && NANO_XQ_COLS >= nano::GH * GV && NANO_XQ_COLS >= LAT, "xq holds every row it quantizes");

struct CardBuf {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;                          // the routed experts, beside the mixer (fork / join)
    cudaEvent_t fork = nullptr, join = nullptr;
    // a prompt chunk (rows past MAXT): its groups' (position, tag) pairs, the experts' grouping, the f16 staging of a
    // GEMM's rows (xh) and of a matrix slice (wh)
    int* pf_ctl = nullptr;
    float *gdp_prep = nullptr, *gdp_o = nullptr;   // gdp_core_pf's scratch
    NanoGroup grp;
    cublasHandle_t blas = nullptr;
    __half *xh = nullptr, *wh = nullptr;
    SharedProjection* shared_up[2]{};
    size_t xh_n = 0, wh_n = 0;
    std::unordered_map<const DW*, const __half*> dense;   // optional trunk weights shared by the two prompt chunks
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    float* R = nullptr;       // [MAXT][N]: the window's token embeddings as uploaded (ROW_W)
    float* Rs = nullptr;      // [MAXT][3][N]: the three streams
    float* x = nullptr;       // [MAXT][N]: the mixer's or the FFN's read, f32
    float* sx = nullptr;      // [MAXT][N]: the routed path's read (MoE blocks), f32
    void* xq = nullptr;       // q8_1 rows of up to NANO_XQ_COLS, with its split twin (xtq, xtd)
    int8_t* xtq = nullptr;
    float* xtd = nullptr;
    void* sq = nullptr;       // the routed path's read as q8_1 rows of N, with its twin
    int8_t* stq = nullptr;
    float* std_ = nullptr;
    float* gin = nullptr;     // [MAXT][gdp_gin(ngh)]
    float* parts = nullptr;
    void* attq = nullptr;
    float *aq = nullptr, *akv = nullptr, *att = nullptr, *apart = nullptr;   // MQA: q, K | V | indexer key, output, splits
    // the indexer (contexts past IDX_TOP): its q8_1 rows after the LayerNorm, the query heads, the head weights,
    // every position's score a row (iscore_w wide, iscore_rows rows), the picks [NANO_PFR][IDX_TOP]
    float *iq = nullptr, *iw = nullptr, *iscore = nullptr;
    void* ilq = nullptr;
    int* isel = nullptr;
    int iscore_w = 0, iscore_rows = 0;   // the scores' width (the context) and rows (a window's, or more for prompt chunks)
    float* lg = nullptr;      // [MAXT][NEXP] router logits
    int* topi = nullptr;      // [MAXT][TOPK]
    int* cache_list = nullptr;   // with an ExpertCache: a window's planned copies (cache_plan_topi, moe_cache)
    unsigned* route_cnt = nullptr;   // FNX_ROUTE_COUNT, card 0: [decode | prompt][NL][NEXP] picks (both sets share it)
    float* topw = nullptr;
    float* lat = nullptr;     // [MAXT][LAT]
    void* latq = nullptr;     // q8_1 rows of LAT
    float* eh = nullptr;      // [MAXT][TOPK][ffs]: the experts' up, activated
    size_t eh_n = 0;          // eh's floats; the two-card prompt products read it as f16 halves (b.eh_n * 2)
    void* ehq = nullptr;      // its q8_1 rows
    float* h = nullptr;       // [MAXT][max(ffs, fds)]: the shared expert's or the dense FFN's up, activated
    void* hq = nullptr;       // its q8_1 rows, with a twin
    int8_t* htq = nullptr;
    float* htd = nullptr;
    float* lato = nullptr;    // [MAXT][N]: the latent through latent_up (the same on every card)
    float* bo = nullptr;      // [MAXT][NANO_BO]: the mixer's partial | the routed latent's, summed across the cards
    float* hfin = nullptr;    // [MAXT][N]: the head's read (result_norm): the draft layer's source
    float* head_logits = nullptr;
    int *tk_pen_tok = nullptr, *tk_pen_cnt = nullptr, *tk_pen_n = nullptr, *tk_i = nullptr;   // top_tokens()
    float* tk_v = nullptr;
    float *tk_part_v = nullptr;       // top_tokens()'s per-slice candidates
    int* tk_part_i = nullptr;
    unsigned* tk_err = nullptr;
    float* tk_par = nullptr;
    float* best_v = nullptr;
    int* best_i = nullptr;
    unsigned long long* am_keys = nullptr;
    unsigned* err = nullptr;          // the window's error bits (ring timeouts and range, NaN logits)
    std::vector<float*> S, chist;     // the current lane's
    __half* pool = nullptr;           // the paged K/V pool: n_pages pages of nano_page() halves
    int n_pages = 0;
    int* pt = nullptr;                // the current lane's page table
    std::vector<float*> snap, hsnap;  // what commit() cuts a window back to
    float* snap_block = nullptr;
    size_t snap_block_bytes = 0;
    R3 r3;
#if FNX_NCARD == 2
    bool ring_pull = false;   // sums cross by peer reads, not stores into the peer's BAR1 (Engine::ring_pull_)
#endif
    int* ctl = nullptr;               // [0] window position, [1] ring tag (as unsigned)
    int* mrope = nullptr;             // never set (no rotary)
    char* stage[2] = {nullptr, nullptr};
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};
    std::vector<LaneDev> lanes;
    struct GraphSlot {
        cudaGraphExec_t exec = nullptr;
        std::vector<int> key;
        // layout_graphs: the last window's lane order and its counts per lane, mapped back to a requesting lane order
        std::vector<int> lanes_used, counts_used;
    };
    std::vector<GraphSlot> win_graphs = std::vector<GraphSlot>(MAXT + 1), mtp_graphs = std::vector<GraphSlot>(MAXT + 1),
                           batch_graphs = std::vector<GraphSlot>(2 * MAXT + 1);
    // verify_rows()'s static natural-layout graphs (not dynamic, not replica): one slot per held layout key, bounded;
    // more than one layout of a row total is held so a plan or active-lane change does not re-capture
    std::vector<GraphSlot> layout_graphs;
    std::vector<std::vector<int>> layout_loaded = std::vector<std::vector<int>>(MAXT + 1);   // key whose tables T holds
    std::vector<unsigned long long> layout_used;   // last use tick of each layout slot (least recently used goes first)
    unsigned long long layout_tick = 0;
    // a prompt pass of two chunks (Engine::nano_layers): this set's mixer of layer l done
    std::vector<cudaEvent_t> pass_ev;
    // a prompt chunk's sums on the copy engines (pf_common.cuh's pf_ring_run): f16 rows of NANO_BO (a card's share of
    // NANO_PFR rows), two sets by the sum's parity, a receive slot per reduce hop, flags [2][PF_RING_STEPS] set by the
    // previous card; n*: the next card's (this set's ring: the twins sum among themselves); seq: the last sum's number
    struct PfRing {
        cudaStream_t stream = nullptr;  // prompt transfers only, separate from decode scheduling
        __half *send = nullptr, *in[NCARD - 1][2] = {}, *ag[2] = {};
        __half *nin[NCARD - 1][2] = {}, *nag[2] = {};
        unsigned *flags = nullptr, *nflags = nullptr;
        int next_dev = 0;
        std::vector<PfRingOp> plan;
        unsigned seq = 0;
    } pfr;
    int rows = 0;   // a prompt pass's chunk on this set: its rows
    std::vector<const int**> lane_rows = std::vector<const int**>(MAXT + 1, nullptr);
    std::vector<float**> lane_gdn = std::vector<float**>(MAXT + 1, nullptr);
    int* row_pos = nullptr;
    std::vector<const int**> seg_ctl = std::vector<const int**>(MAXT + 1, nullptr);
    std::vector<int*> seg_row0 = std::vector<int*>(MAXT + 1, nullptr);
    CopyJob* rows_commit_jobs = nullptr;
    CopyJob* commit_jobs = nullptr;
    cudaEvent_t commit_ev = nullptr, rows_commit_ev = nullptr;
    // the draft block's (engine_common.cu's draft window)
    float *mtp_emb = nullptr, *mtp_src = nullptr, *mtp_logits = nullptr, *mtp_bv = nullptr;
    int *mtp_bi = nullptr, *mtp_ctl = nullptr;
    const int **mtp_rows = nullptr, **host_mtp_rows = nullptr;   // per-row position and page table
    int* mtp_pen = nullptr;
    float* mtp_pen_par = nullptr;
    float* mtp_tk_v = nullptr;
    int *mtp_tk_i = nullptr, *mtp_zero = nullptr;
    float *mtp_part_v = nullptr;   // top_tokens()'s per-slice candidates
    int* mtp_part_i = nullptr;
    unsigned* mtp_tk_err = nullptr;
    // the draft block's rows: [rms(e) | rms(h)] and its q8_1, the projection x, x + the attention, its output (the next
    // step's h)
    float *mtp_cat = nullptr, *mtp_x = nullptr, *mtp_res = nullptr, *mtp_out = nullptr;
    void* mtp_catq = nullptr;
};

// what engine_common.cu reads of this model (engine_parts.hpp says what each is)
constexpr int ROW_W = N;
constexpr int LANE_ROW_COLS = 4;
inline void lane_row_extra(const int** rows, int r, const LaneDev& lane) {
    for (int i = 0; i < 2; ++i) rows[(2 + i) * MAXT + r] = lane.replica[i];
}
inline void card_lane(CardBuf& b, const LaneDev& L) {
    b.pt = L.pt;
    b.S = L.S;
    b.chist = L.chist;
}
inline cudaError_t reset_hists(CardBuf&) { return cudaSuccess; }   // the GDP layers' are all it has
constexpr int HIST_JOBS = 0;
inline int hist_jobs(CopyJob*, const CardBuf&, const LaneDev*, size_t) { return 0; }
inline const float* draft_src(const CardBuf& b, bool from_main) { return from_main ? b.hfin : b.mtp_out; }
constexpr bool MTP_HEAD_EVERY_ROW = false;
inline unsigned* err_word(CardBuf& b) { return b.err; }
inline size_t state_floats(const CardW& w) { return (size_t) w.ngh * GK_ * GV; }
inline const char* window_error(unsigned err, bool draft) {
    if (err & 1u) return "a ring sum timed out";
    if (err & 2u) return "a ring sum met a NaN or inf (or a value past fp16's range)";
    if (err & 16u) return draft ? "the draft layer's logits hold a NaN or inf" : "the head's logits hold a NaN or inf";
    if (err) return "an error bit no message names";
    return nullptr;
}
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool mtp, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages);

}  // namespace fnx
