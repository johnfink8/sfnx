// The batched prompt pass: Forward::rows() runs the trunk for a chunk of T = 1..16 tokens per weight read, where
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
// the dense FF) are the bulk of a token's bytes and drop by up to 16x. The routed MXFP4 experts cannot: each row
// selects 10 of 512 experts, so a chunk touches ~137 distinct experts out of its 160 selections, and a sorted union
// would save 14% of the expert bytes for a host round trip, a row list and a second kernel family -- not worth it,
// so the experts keep the decode path's per-row fused launches (moe_fused).

#include "chonk_forward.hpp"

#include <algorithm>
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
#include "chonk_gdp_fast.cuh"
#include "chonk_head.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_q8.cuh"
#include "chonk_rows.cuh"
#include "chonk_router.cuh"

namespace fnx::chonk {
namespace {

constexpr int N = ELEM_N;
constexpr int LAT = 768;
constexpr int kRowsMax = 16;   // rows per chunk: the batch kernels' widest template
constexpr int kGuMax = 12288;  // the widest FF up slice a row can need (a dense layer's full ff_dense)
constexpr int kHd = CHONK_ATTN_HDIM;
constexpr int kAttRow = CHONK_ATTN_HEADS * CHONK_ATTN_HDIM;
constexpr int S = kGdpS;
constexpr int GS = kGdpState;   // [kGdpS][kGdpV]: columns 64..127 of the state are dead

[[noreturn]] void rbad(const std::string& s) { throw std::runtime_error("chonk rows: " + s); }

void rck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) rbad(std::string(what) + ": " + cudaGetErrorString(e));
}

// One device's row scratch: the T-row twins of CardState's per-token buffers. Allocated on first use and kept, as the
// forward's own quantized-activation scratch is kept (quant_act in chonk_forward.cu): one Forward drives a device at
// a time, which is what a serve process and the test's two sequential runs are.
struct RowsBuf {
    int ld = 0;                    // the GDN conv row's width this device's card holds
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
    unsigned* ring_flag = nullptr; // [2]
    int* ids = nullptr;            // [T][10] the router's selection
    float* wts = nullptr;          // [T][10] the router's weights
    float* prob = nullptr;         // [T][512] the router's scores
    float* sel = nullptr;          // [T][512]
};

RowsBuf* rows_buf(int dev, int ld) {
    static RowsBuf all[16];
    if (dev < 0 || dev >= 16) rbad("device " + std::to_string(dev));
    RowsBuf& b = all[dev];
    if (b.x != nullptr && b.ld >= ld) return &b;
    int saved = 0;
    rck(cudaGetDevice(&saved), "cudaGetDevice");
    rck(cudaSetDevice(dev), "cudaSetDevice");
    if (b.x == nullptr) {
        const int64_t T = kRowsMax;
        rck(cudaMalloc((void**) &b.x, T * 3 * N * sizeof(float)), "rows scratch");
        for (float** p : {&b.m, &b.cur, &b.sc, &b.upd, &b.sh})
            rck(cudaMalloc((void**) p, T * N * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.gu, T * kGuMax * sizeof(float)), "rows scratch");
        for (float** p : {&b.ln, &b.latent, &b.zg, &b.gdp_y})
            rck(cudaMalloc((void**) p, T * LAT * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.q, T * kAttRow * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.att, T * kAttRow * sizeof(float)), "rows scratch");
        for (float** p : {&b.k, &b.v}) rck(cudaMalloc((void**) p, T * kHd * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.alph, T * 24 * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.bet, T * 72 * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.xq_n, T * (N / Q8_0_QK) * sizeof(q8_1_block)), "rows scratch");
        rck(cudaMalloc((void**) &b.xq_s, T * (N / Q8_0_QK) * sizeof(q8_1_block)), "rows scratch");
        rck(cudaMalloc((void**) &b.xq_lat, T * (LAT / Q8_0_QK) * sizeof(q8_1_block)), "rows scratch");
        rck(cudaMalloc((void**) &b.xq_gu, T * (kGuMax / Q8_0_QK) * sizeof(q8_1_block)), "rows scratch");
        rck(cudaMalloc((void**) &b.xq_att, T * (kAttRow / Q8_0_QK) * sizeof(q8_1_block)), "rows scratch");
        rck(cudaMalloc((void**) &b.ring_send, 2 * T * N * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.ring_flag, 2 * sizeof(unsigned)), "rows scratch");
        rck(cudaMalloc((void**) &b.ids, T * 10 * sizeof(int)), "rows scratch");
        rck(cudaMalloc((void**) &b.wts, T * 10 * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.prob, T * CHONK_ROUTER_MAX * sizeof(float)), "rows scratch");
        rck(cudaMalloc((void**) &b.sel, T * CHONK_ROUTER_MAX * sizeof(float)), "rows scratch");
        // the query rows outside this card's heads are never written and are read (as zeros) by the attention kernel,
        // exactly as the decode path's memset-zero CardState::q is
        rck(cudaMemset(b.q, 0, T * kAttRow * sizeof(float)), "rows q zero");
        rck(cudaMemset(b.ring_flag, 0, 2 * sizeof(unsigned)), "rows flags");
    }
    if (b.gwin == nullptr || b.ld < ld) {
        if (b.gwin != nullptr) cudaFree(b.gwin);
        rck(cudaMalloc((void**) &b.gwin, (size_t) (kRowsMax + 6) * ld * sizeof(float)), "rows gwin");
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
        if (L.n_in > N) rbad("rows matmul of a packed slice " + std::to_string((long long) L.n_in) + " wide");
        rows_q8p_mm(pack_view(L), xq, y, (int) L.n_out, (int) L.n_in, n_rows, ystride, st);
    } else {
        rbad("rows matmul of a " + type_name(L.type) + " tensor: the batched path reads Q8");
    }
}

// The same with the activation still f32, for the slices wider than a q8_1 scratch: matvec's T_Q8_PACK fallback
// (the dense FFN's down projection), q8_pack_matvec_f32's arithmetic per row.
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
    for (int t = 0; t < T; ++t) {
        GdpGroupsArgs a{};
        a.conv_win = rb.gwin + (int64_t) t * ldo;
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
        a.alpha = rb.alph + (int64_t) t * 24 + b.group0;
        a.alpha_stride = 1;
        a.dt = gates;
        a.dt_stride = 1;
        a.a = gates + 24;
        a.a_stride = 1;
        a.beta = rb.bet + (int64_t) t * 72 + b.group0;
        a.beta_stride = 1;
        a.beta_step = 24;
        float* state = b.state + (int64_t) l * ng * GS;
        a.state = state;
        a.state_out = state;
        a.z = rb.zg + (int64_t) t * LAT;
        a.nw = w.ssm_norm;
        a.eps_norm = eps;
        a.y = rb.gdp_y + (int64_t) t * LAT;
        a.hist_out = rb.gwin + (int64_t) (T + 3) * ldo;   // scratch: the row's window already holds these rows
        a.mixed = nullptr;
        rck(gdpfast::gdp_groups_step_fast(a, ng, st), "gdp_groups_step_fast");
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
    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        chonk_attn_append(kc, vc, rb.k + (int64_t) t * kHd, rb.v + (int64_t) t * kHd, pos, max_pos, st);
        if (dsa && pos >= CHONK_ATTN_MAXPOS) {
            // the row's indexer query, its scores over the keys so far and its top-k into the card's ids, then the
            // kept cache columns read by id: dependent launches, so the rows of a chunk run one after another while
            // every stage around them stays batched
            chonk_dsa_step_fused(rb.cur + (int64_t) t * N, w.idx_kc, max_pos, pos, iw, b.dsa_mask, b.dsa_ids, b.dsa_n,
                                 b.dsa_work, st);
            chonk_attn_gather_mma(rb.q + (int64_t) t * kAttRow, kc, vc, max_pos, b.dsa_ids, CHONK_DSA_TOPK,
                                  rb.att + (int64_t) t * kAttRow, b.att_ws, st);
        } else {
            chonk_attn_mma(rb.q + (int64_t) t * kAttRow, kc, vc, pos, pos + 1, max_pos, 1,
                           rb.att + (int64_t) t * kAttRow, b.att_ws, st);
            if (dsa)
                chonk_dsa_key(rb.cur + (int64_t) t * N, iw, w.idx_kc + (size_t) pos * CHONK_DSA_KEYDIM, b.dsa_work,
                              st);
        }
    }
    rows_q8_quant(rb.att + (int64_t) b.head0 * kHd, kAttRow, rb.xq_att, (int) w.wo.n_in, T, st);
    rows_mm(w.wo, rb.xq_att, rb.upd, T, N, st);
}

}  // namespace

void Forward::rows(const int* toks, int n) {
    if (n <= 0) return;
    // A diagnostic trace/dump is a one-token stage: run it as token() does, so this pass never changes what it shows.
    if (trace_ || dump_pos_ != -1) {
        for (int i = 0; i < n; ++i) token(toks[i], cur_pos_ + 1);
        return;
    }
    // A long-context model's indexer: the batched pass writes the keys of positions below CHONK_ATTN_MAXPOS and hands
    // the selected attention above them to token() (see rows_attn).
    const bool dsa = n_attn_ > 0 && max_pos_ > CHONK_ATTN_MAXPOS;

    const Tensor& te = g_.t("token_embd.weight");
    const int nc = (int) cards_.size();
    static float* hemb = nullptr;   // [kRowsMax][3N] the chunk's embeddings, pinned
    if (hemb == nullptr)
        rck(cudaHostAlloc((void**) &hemb, (size_t) kRowsMax * 3 * N * sizeof(float), cudaHostAllocDefault),
            "rows embedding staging");

    // the cards' partials in upd[t * stride .. + width): the ring for two peers, the pinned host otherwise (as
    // sum_across)
    static unsigned tag_seed = 0;
    auto sum_rows = [&](int width, int T) {
        if (nc <= 1 || std::getenv("CHONK_NOSUM")) return;
        if ((width % 4) != 0) rbad("cross-card sum of " + std::to_string(width) + " values is not a float4 width");
        const int stride = N;
        const int64_t total = (int64_t) T * width;
        if (peer_ && nc == 2) {
            const unsigned tag = ++tag_seed;
            const size_t slot = (size_t) (tag & 1u);
            for (int c = 0; c < nc; ++c) {
                CardState& b = cards_[(size_t) c];
                CardState& p = cards_[(size_t) (1 - c)];
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                RowsBuf& pb = *rows_buf(p.dev, (int) p.ld);
                cudaSetDevice(b.dev);
                rows_ring_sum_kernel<<<1, 1024, 0, b.stream>>>(rb.upd, rb.ring_send + slot * total,
                                                               pb.ring_send + slot * total, rb.ring_flag + slot,
                                                               pb.ring_flag + slot, T, width, stride, tag);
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
        int T = std::min(kRowsMax, n - off);
        const int pos0 = cur_pos_ + 1;
        if (pos0 + T > max_pos_) {
            T = max_pos_ - pos0;
            if (T <= 0)
                rbad("position " + std::to_string(pos0) + " beyond the cache (" + std::to_string(max_pos_) + ")");
        }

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
            rck(cudaMemcpyAsync(rb.x, hemb, (size_t) T * 3 * N * sizeof(float), cudaMemcpyHostToDevice, b.stream),
                "rows embedding");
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
                if (moe) {
                    rows_hc_read(rb.x, w.moe_read, rb.m, T, N, b.stream);
                    rows_rms_norm(rb.m, N, w.pre_exp_norm, rb.sc, N, T, N, geo_.eps, b.stream);
                }
                rows_hc_read(rb.x, w.hc_attn_read, rb.m, T, N, b.stream);
                rows_rms_norm(rb.m, N, w.attn_norm, rb.cur, N, T, N, geo_.eps, b.stream);
                rows_q8_quant(rb.cur, N, rb.xq_n, N, T, b.stream);
                if (attn) {
                    rows_attn(b, w, rb, attn_slot, pos0, T, max_pos_, dsa, b.stream);
                } else {
                    rows_gdp(b, w, rb, l, T, geo_.eps, b.stream);
                }
            }
            sum_rows(N, T);
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                rows_hc_write(rb.x, w.hc_attn_mix, w.hc_attn_write, rb.upd, rb.x, T, N, b.stream);
            }
            if (attn) ++attn_slot;
            if ((kind & (DENSE | MOE)) == 0) continue;

            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                rows_hc_read(rb.x, w.hc_ffn_read, rb.m, T, N, b.stream);
                rows_rms_norm(rb.m, N, w.ffn_norm, rb.cur, N, T, N, geo_.eps, b.stream);
                rows_q8_quant(rb.cur, N, rb.xq_n, N, T, b.stream);
                if ((kind & DENSE) != 0) {
                    rows_mm(w.ffn_up, rb.xq_n, rb.gu, T, kGuMax, b.stream);
                    rows_sqrelu(rb.gu, kGuMax, (int) w.ffn_up.n_out, T, b.stream);
                    // a down projection wider than the q8_1 scratch takes matvec's f32 fallback, as token() does
                    if (w.ffn_down.n_in > N) {
                        rows_mm_f32(w.ffn_down, rb.gu, kGuMax, rb.upd, T, N, b.stream);
                    } else {
                        rows_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.ffn_down.n_in, T, b.stream);
                        rows_mm(w.ffn_down, rb.xq_gu, rb.upd, T, N, b.stream);
                    }
                } else {
                    // the router over the chunk, then the latent down projection and the ten experts per row
                    const int warps = 8;
                    chonk_router_scores_kernel<<<dim3((geo_.n_exp + warps - 1) / warps, T), 256, 0, b.stream>>>(
                        (const float*) w.router.w, rb.sc, w.router_bias, geo_.n_exp, N, rb.prob, rb.sel);
                    chonk_router_select_kernel<<<T, CHONK_ROUTER_MAX, 0, b.stream>>>(
                        rb.prob, rb.sel, geo_.n_exp, geo_.n_topk, CHONK_ROUTER_SCALE, rb.ids, rb.wts);
                    rows_q8_quant(rb.sc, N, rb.xq_s, N, T, b.stream);
                    rows_mm(w.latent_down, rb.xq_s, rb.latent, T, LAT, b.stream);
                    MoeFusedScratch sc;
                    sc.gu = b.moe_gu;
                    sc.y = b.moe_y;
                    sc.tickets = b.moe_tickets;
                    for (int t = 0; t < T; ++t)
                        moe_fused(w.up_exps.w, w.up_exps_stride, w.down_exps.w, w.down_exps_stride,
                                  (int) w.up_exps.n_out, LAT, rb.ids + (int64_t) t * geo_.n_topk,
                                  rb.wts + (int64_t) t * geo_.n_topk, geo_.n_topk, rb.latent + (int64_t) t * LAT,
                                  rb.upd + (int64_t) t * N, sc, b.stream);
                }
            }
            if (moe) {
                sum_rows(LAT, T);
                for (CardState& b : cards_) {
                    RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                    cudaSetDevice(b.dev);
                    const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                    rows_rms_norm(rb.upd, N, w.routed_norm, rb.ln, LAT, T, LAT, geo_.eps, b.stream);
                    rck(cudaMemsetAsync(rb.upd, 0, (size_t) T * N * sizeof(float), b.stream), "rows upd zero");
                    rows_q8_quant(rb.ln, LAT, rb.xq_lat, LAT, T, b.stream);
                    rows_mm(w.latent_up, rb.xq_lat, rb.upd + w.latent_up_row0, T, N, b.stream);
                    rows_mm(w.up_sh, rb.xq_n, rb.gu, T, kGuMax, b.stream);
                    rows_sqrelu(rb.gu, kGuMax, (int) w.up_sh.n_out, T, b.stream);
                    if (w.down_sh.n_in > N) {
                        rows_mm_f32(w.down_sh, rb.gu, kGuMax, rb.sh, T, N, b.stream);
                    } else {
                        rows_q8_quant(rb.gu, kGuMax, rb.xq_gu, (int) w.down_sh.n_in, T, b.stream);
                        rows_mm(w.down_sh, rb.xq_gu, rb.sh, T, N, b.stream);
                    }
                    rows_add(rb.upd, rb.sh, (int64_t) T * N, b.stream);
                }
            }
            sum_rows(N, T);
            for (CardState& b : cards_) {
                RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                rows_hc_write(rb.x, w.hc_ffn_mix, w.hc_ffn_write, rb.upd, rb.x, T, N, b.stream);
            }
        }

        // the head for the chunk's last row: the three streams' weighted read, its norm, this card's vocabulary rows
        for (CardState& b : cards_) {
            RowsBuf& rb = *rows_buf(b.dev, (int) b.ld);
            cudaSetDevice(b.dev);
            const size_t c = (size_t) b.card;
            elem_hc_read_norm_f4(rb.x + (int64_t) (T - 1) * 3 * N, head_read_[c], out_norm_[c], b.cur, N, geo_.eps, b.stream);
            rows_q8_quant(b.cur, N, rb.xq_n, N, 1, b.stream);
            head_matvec(output_[c].w, rb.xq_n, b.logits, (int) vn_[c], N, b.stream);
        }
        sync();
        cur_pos_ = pos0 + T - 1;
        off += T;
    }
}

}  // namespace fnx::chonk
