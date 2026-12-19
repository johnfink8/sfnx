// NemoChonk's forward for one sequence, synchronously: the weights are the loader's per-card slices
// (chonk_load.hpp), the kernels are chonk_q8/chonk_mxfp4/chonk_elem/chonk_attn/chonk_gdp/chonk_router, and this file
// is the order llama.cpp 80ca635's graph (src/models/nemochonk.cpp build_trunk) puts them in, including the three
// cross-card sums a layer needs (the mixer's N-wide one, the MoE latent's 768-wide one, and the FFN's N-wide one).
//
// The split is chonk_plan.hpp's: ROWS slices compute output rows, COLS slices input columns, COPY tensors are whole on
// every card. A stage whose output those slices cut in pieces writes its *partial* into CardState::upd, and
// sum_across() adds the cards' partials through a pinned host buffer and hands each card the total (correctness
// first: no ring kernels on this path). One token at a time: the KV cache is f16 and replicated, the GDN state and
// conv history live per card, and positions above 2048 would need the DSA indexer, which this path does not run.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_load.hpp"
#include "chonk_model.hpp"

namespace fnx {
struct q8_1_block;   // chonk_q8.cuh's quantized activation block (the fused read's optional output)
}  // namespace fnx

namespace fnx::chonk {

struct SpecCtx;   // chonk_spec.cuh's window context (only Forward::rows_run's signature needs the name)

// The widest window verify() takes: one chunk of the row path (chonk_rows.cu's kRowsMax is 64, and the scratch these
// cards give back holds 16), and the width of the per-row logits a card keeps.
constexpr int kSpecWinMax = 16;

// The indexer's weights as chonk_dsa.cuh's chonk_dsa_weights lays them out; named here so this header stays
// compilable by a host compiler (the kernel header is CUDA code).
struct DsaW {
    const float *wk = nullptr, *gk = nullptr, *bk = nullptr, *wq_b = nullptr, *gq = nullptr, *bq = nullptr,
                *wproj = nullptr;
};

// A linear tensor as one card holds it: the slice's address, and the shape q8_0_matvec/mxfp4_matvec take -- n_out
// rows of n_in values. For a ROWS (or COPY) slice rows are the tensor's rows [row0, row0 + n_out); for a COLS slice
// the rows are all of the tensor's rows and the values are columns [col0, col0 + n_in).
struct Lin {
    const void *w = nullptr;
    int64_t n_out = 0, n_in = 0;
    uint32_t type = 0;
    int64_t row0 = 0, col0 = 0;
};

// One card's buffers and stream. The weights are the loader's arena; everything else is allocated here.
struct CardState {
    int card = 0, dev = -1;
    cudaStream_t stream = nullptr;
    float *x = nullptr;        // [3*N] the residual streams, stream-major (stream s at s*N)
    float *xalt = nullptr;     // [3*N] the out-of-place half of the ring-fused write+read's stream buffers
    q8_1_block *xq0 = nullptr; // [N / 32] the pre-attention (or dense-FFN / head) read's quantized output
    q8_1_block *xq1 = nullptr; // [N / 32] the MoE shortcut read's quantized output (this card's latent down)
    float *m = nullptr;        // [N] a read's weighted stream sum
    float *cur = nullptr;      // [N] a read after its RMS norm
    float *sc = nullptr;       // [N] the MoE shortcut (the pre-attention read)
    float *upd = nullptr;      // [N] a stage's partial, then the cards' sum
    float *ln = nullptr;       // [768] the routed latent after ffn_routed_norm
    float *latent = nullptr;   // [768] the latent down projection (whole on every card)
    float *accum = nullptr;    // [768] the selected experts' weighted sum
    float *eout = nullptr;     // [768] one expert's down projection
    float *gu = nullptr;       // [6144] an FF up projection's local rows, then the activation
    float *q = nullptr;        // [16*256] the attention query: this card's heads filled, the rest zero
    float *k = nullptr;        // [256]
    float *v = nullptr;        // [256]
    float *att = nullptr;      // [16*256] the attention output, head-major
    __half *kc = nullptr;      // [256][max_pos] the f16 KV cache, replicated
    __half *vc = nullptr;
    float *win = nullptr;      // [4][GDP_LD] the conv window: 3 history rows and this token's row
    float *hist = nullptr;     // [3][GDP_LD] the window the token leaves behind
    float *state = nullptr;    // [12][128][128] the GDN state, this card's groups, transposed per group
    float *alph = nullptr;     // [24] ssm_alpha x
    float *bet = nullptr;      // [72] ssm_beta x (pre-sigmoid)
    float *zg = nullptr;       // [768] attn_gate x, this card's groups
    float *gdp_y = nullptr;    // [768] the mixer's output, this card's groups
    q8_1_block *gdp_yq = nullptr; // [768 / 32] gdp_y quantized in the step's epilogue (the wo matvec's input)
    float *gdp_mixed = nullptr;// [8448] the conv+silu a GDN step reads (diagnostics only)
    int *ids = nullptr;        // [10] the router's selection
    float *wts = nullptr;      // [10] the router's weights
    float *logits = nullptr;   // this card's vocabulary rows
    float *best_v = nullptr;   // the greedy sampler's answer: this card's best logit and its row
    int *best_i = nullptr;
    // the sampler's candidate lists (src/chonk_topk.cuh): this card's chunks, and on card 0 the merged list it hands
    // back, plus every card's lists side by side as the merge's input
    float *tkv = nullptr;
    int *tki = nullptr;
    unsigned *tkerr = nullptr; // [1] bit 16: a non-finite logit in this card's slice
    float *mgv = nullptr;
    int *mgi = nullptr;
    float *small = nullptr;    // the gathered conv weights, ssm_norm rows and hc mixes (see Forward's ctor)
    void *q8p = nullptr;       // the packed 32+4 Q8 arena: every T_Q8_PACK Lin's w points into it
    float *routers = nullptr;  // the F32 router weights, copied to 4-byte alignment (one block a MoE layer)
    // the ring: this card's partial (two slots by tag parity) and the tag flags, both reachable by the peer
    float *ring_send = nullptr;
    float *gdp_gates = nullptr;
    void *gdp_desc = nullptr;
    float *att_ws = nullptr;       // chonk_attn_mma scratch (264 KB for a 2048-position decode)      // [n_layer][10] GdpMixDesc: the GDN layer's projection matvecs in one launch
    float *moe_gu = nullptr, *moe_y = nullptr;   // fused MoE scratch: 10 activations + 10 outputs
    int *moe_tickets = nullptr;   // [n_layer][2][ngroup]: dt and a as the batch kernel reads them
    unsigned *ring_flag = nullptr;
    // DSA: every attention layer's indexer key cache (f32 [max_pos][128]), its weights, one scratch set
    float *idx_kc = nullptr;
    float *idx_w = nullptr;    // the gathered f32 indexer weights of every attention layer
    float *dsa_work = nullptr, *dsa_mask = nullptr;
    int *dsa_ids = nullptr, *dsa_n = nullptr;
    // the plan's split of this card: GDN groups and query heads, and the conv row's compact layout
    int ngroup = 0, group0 = 0, nhead = 0, head0 = 0;
    int64_t ld = 0, kbase = 0, vbase = 0;
};

// One layer's tensors as one card holds them.
struct LayerW {
    uint8_t kind = 0;                     // DENSE | MOE | ATTN (chonk_model.hpp)
    bool is_attn = false;                 // the layer's mixer is attention, not GDN
    const float *attn_norm = nullptr;
    const float *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
    Lin wq, wk, wv, wo, wg;               // attention: wq/wk/wv/wo; mixer: q/k/v/gate
    Lin wk_seg[3], wv_seg[3];             // mixer: the k and v projections' three update steps
    Lin alpha_w, beta_w;
    float dt[12] = {}, a[12] = {};        // this card's ssm_dt bias and ssm_a (host copies, per group)
    const float *conv_w = nullptr;        // [4][GDP_LD] ssm_conv1d at this card's groups' channels
    const float *ssm_norm = nullptr;      // [768] ssm_norm at this card's groups
    const float *ffn_norm = nullptr;
    const float *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr;
    const float *moe_read = nullptr, *pre_exp_norm = nullptr;
    Lin router, latent_down, latent_up, up_exps, down_exps, up_sh, down_sh;
    const float *router_bias = nullptr;
    const float *routed_norm = nullptr;
    int64_t up_exps_stride = 0, down_exps_stride = 0, latent_up_row0 = 0;
    // the shared expert and the latent up on the 34-byte Q8_0 blocks the slices were loaded on: the fallback for
    // moe_shared_slice when the Lins above are not in the packed 32+4 arena (chonk_moe_fused2.cuh reads both layouts)
    const void *up_sh_q8 = nullptr, *down_sh_q8 = nullptr, *lat_up_q8 = nullptr;
    Lin ffn_up, ffn_down;
    DsaW idx{};                           // attention layers only
    float *idx_kc = nullptr;              // this layer's [max_pos][128] f32 key cache
};

class Forward {
public:
    // loads the plan onto devs and prepares every buffer; max_pos is the KV cache's length (<= 2048)
    Forward(const Gguf& g, const Geometry& geo, const CardPlan& plan, const std::vector<int>& devs, int max_pos);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    int ncard() const { return (int) cards_.size(); }
    int n_vocab() const { return geo_.n_vocab; }
    int max_pos() const { return max_pos_; }

    // one token at position pos (0 for the first); the head's logits are on the cards when it returns
    void token(int id, int pos);
    // The same trunk for a chunk of n = 1..16 tokens fed at consecutive positions from cur_pos_ + 1, batched so each
    // weight is read once for the chunk (src/chonk_rows.cu). Per row the values are token()'s; the head is computed
    // for the chunk's last row, whose logits are on the cards when it returns.
    void rows(const int* toks, int n);
    void rows(const std::vector<int>& toks) { rows(toks.data(), (int) toks.size()); }
    // the vocabulary's logits on the host, in id order [n_vocab]
    void logits(std::vector<float>& out) const;
    // greedy: the vocabulary's argmax, merged across cards; 8 bytes of D2H instead of the whole vocabulary
    int argmax() const;
    // The head over a hidden the *caller* holds: h is [n_embd] on the host, already through the output norm (i.e. the
    // value this forward hands head_matvec), and the answer is the token the head would pick from it -- the same rows,
    // the same merge and the same tie rule as argmax(). For the MTP draft layer (src/chonk_mtp_draft.cuh), whose own
    // last norm is the trunk's head input and whose weights have no head of their own.
    int head_argmax(const float* h) const;
    // The same head pass's k best (k <= CHONK_TOPK_N), best first: the trunk's candidates from a hidden the caller
    // holds, which is what the MTP draft's own top-k is. h must be the argument of the head_argmax() call this follows,
    // i.e. the same hidden, already read (this runs over the logits that call left in place).
    int head_topk(int k, std::vector<int>& ids, std::vector<float>& vals);
    // The trunk's read at a position the last pass ran: row < 0 is the one-token path's last token, else a row of the
    // last rows() chunk or the open window (0..window()-1), through the head's read and its output norm -- i.e. the
    // hidden both the head and the MTP draft take as their input. The caller must ask before the next pass.
    void hidden(int row, std::vector<float>& out) const;
    // The sampler, with the candidates chosen on the devices (src/chonk_topk.cuh): each card's top 64 of its slice by
    // its radix select, those lists merged into the global top 64 on card 0, and 512 B of D2H. Then the engine's draw
    // (src/session.cpp's make_dist/draw) over them: the nucleus over untempered probabilities, min_p, top_k (0: no
    // cut), temperature, and u in [0, 1) from the caller's seeded stream. temp <= 0 is greedy: the argmax, the lowest
    // id among equals.
    int sample(float temp, float top_p, int top_k, float min_p, double u);

    // The speculative window (src/chonk_spec.cuh, src/chonk_rows.cu). verify() feeds `rows` -- the pending token and
    // the draft run after it, 1..kSpecWinMax of them -- through the row path at its own width in one pass, keeps what
    // a rollback needs row by row, and returns each row's greedy next token: o[i] is the token the model emits having
    // fed rows[0..i], so draft rows[i + 1] stands exactly where it equals o[i]. The sequence state stays at the
    // window's start until commit(), so an open window changes nothing by itself.
    std::vector<int> verify(const std::vector<int>& rows, bool want_logits = false);
    int window() const { return spec_rows_; }                   // rows the open window holds; 0: none
    int row_best(int row) const;                                // the row's greedy token (verify()'s answer for it)
    void row_logits(int row, std::vector<float>& out) const;    // the row's [n_vocab], want_logits windows only
    // the row's best `k` candidates, best first, as a sampler needs them
    int row_topk(int row, int k, std::vector<int>& ids, std::vector<float>& vals);
    int row_sample(int row, float temp, float top_p, int top_k, float min_p, double u);   // sample() over one row
    // Keep the window's first n rows (0: abandon it): the GDN state and the conv windows become the ones those rows
    // left, cur_pos_ their last position, and the KV/indexer caches are left alone (every reader of them is bounded
    // by the position in flight, so a rejected row's entry is overwritten before it can be read).
    void commit(int n);

    // clear every cache and recurrent state: a new sequence can start at position 0
    void reset();

    // Prefix checkpoints: the recurrent state a position's continuation needs beyond the caches -- the GDN states and
    // the conv windows.  The K/V and indexer key caches need no copy: every reader of them is bounded by the position
    // in flight, so a prefix under it stays valid as it is.  A slot is one checkpoint's space per card; reserve is
    // lazy (a run that never resumes allocates nothing) and every copy stays on the cards' own streams.
    void ckpt_reserve(int slots);
    int ckpt_slots() const { return (int) ckpt_.size(); }
    int64_t ckpt_bytes() const;          // one checkpoint on one card
    void ckpt_save(int slot);            // the state at cur_pos_ (the streams are at rest when this is called)
    void ckpt_load(int slot, int pos);   // restore it and set cur_pos_ = pos - 1, so rows() starts at pos
    int cur_pos() const { return cur_pos_; }
    void set_cur_pos(int pos) { cur_pos_ = pos; }

    // per-layer max|streams| and max|update| to stderr (the divergence trail); off by default
    void trace(bool on) { trace_ = on; }
    // write one token's per-layer tensors (f32, raw) to dir: the streams after each layer's write, the mixer's and
    // the FFN's normed inputs, and the head's read; pos is the position to dump at
    void dump(const std::string& dir, int pos);

private:
    void rows_run(const int* toks, int n, SpecCtx* spec);
    void use(int c);
    // The sampler's tail over one card set's logits: lg[c] is card c's slice, nullptr the sequence's own. The merged
    // list lands in h_top_v_/h_top_i_ (CHONK_TOPK_N best, the engine's rule applied by chonk_sample).
    int merged_topk(float* const* lg);
    int sample_lists(float* const* lg, float temp, float top_p, int top_k, float min_p, double u);
    void sync();
    void sum_across(int n);
    // The fused ring exchange (src/chonk_elem_ring.cuh): the cross-card sum inside its consumer, one launch a card.
    // An exchange's tag is tag_ + its index within the token (ring_off_), so the index is a capture-time constant and
    // only the token's base tag crosses from the host, once, through pinned memory.
    struct RingTag {
        bool on = false;       // false: run sum_across + the plain consumer
        unsigned off = 0;      // this exchange's index within the token
        unsigned slot = 0;     // the ring slot its tag parity picks
    };
    bool ring_fused() const;
    RingTag ring_tag();
    void hc_write_ring(CardState& b, int n, const float* mix, const float* wr, const RingTag& t);
    // The fused ring write + its consumer's read (src/hc_nobarrier.cuh's write_read_ring): the exchange and the
    // 3-stream write, then the next read's norm and optional q8_1 quantize into y0/xq0 (and y1/xq1), one launch a
    // card.  False when the shape is not the fused kernel's, so the caller runs the two launches instead.
    bool hc_write_read_ring(CardState& b, int n, const float* mix, const float* wr, const RingTag& t, float* x,
                            float* ystreams, const float* r0, const float* w0, float* y0, q8_1_block* xq0,
                            const float* r1, const float* w1, float* y1, q8_1_block* xq1);
    void attn_mix(CardState& b, const LayerW& w, int pos, int l, const q8_1_block* xq);
    void gdp_mix(CardState& b, const LayerW& w, int pos, int l, const q8_1_block* xq);
    void dense_ffn(CardState& b, const LayerW& w, int l, const q8_1_block* xq);
    void moe_part1(CardState& b, const LayerW& w, int l, const q8_1_block* xq_sc);   // router, latent down, experts -> upd[768]
    void moe_part2(CardState& b, const LayerW& w, int l, const RingTag& t);   // routed norm, latent up, shared expert -> upd[3072]
    void where(const char* stage, int l, int pos);
    void put(int card, const char* name, int l, const float* dev, int64_t n);
    void putf(int card, const std::string& stem, const float* dev, int64_t n);

    const Gguf& g_;
    Geometry geo_;
    Loaded ld_;
    int n_attn_ = 0;   // layers whose mixer is attention, in order: they own the indexer caches
    bool peer_ = false; // the cards reach each other: the cross-card sums run on the devices
    unsigned tag_ = 0;     // the fused ring's tag base: the next token's exchanges start at tag_ + 1
    unsigned ring_off_ = 1; // the next exchange's index within the token
    std::vector<int> gdp_blocks_;  // per layer, the CTA count its descriptor set needs
    std::vector<CardState> cards_;
    std::vector<std::vector<LayerW>> lw_;      // lw_[card][layer]
    std::vector<int64_t> v0_, vn_;             // each card's vocabulary rows [v0, v0 + vn)
    std::vector<const float*> head_read_, out_norm_;
    std::vector<Lin> output_;
    int max_pos_ = 0;
    bool trace_ = false;
    std::string dump_dir_;
    int dump_pos_ = -1;   // the position to dump; -2 dumps every position
    int cur_pos_ = -1;    // the token in flight
    int spec_rows_ = 0;   // the open window's rows (0: none), and the position its first row takes
    int spec_pos0_ = 0;
    std::vector<int> spec_best_;      // [spec_rows_]: each row's greedy token
    std::vector<float> spec_logits_;  // [spec_rows_][n_vocab] when verify() was asked for them
    std::vector<std::vector<char*>> ckpt_;   // [slot][card]: that card's state array, then its win array
    bool dump_now_ = false;

    float *h_emb_ = nullptr;                   // [N] pinned embedding row (the three H2D copies per card)
    float *h_logits_ = nullptr;                // [n_vocab] pinned staging for logits()'s two card copies
    float *h_bv_ = nullptr;                    // [ncard] the greedy sampler's per-card best logit (pinned)
    int *h_bi_ = nullptr;                      // [ncard] its row
    float *h_top_v_ = nullptr;                 // [CHONK_TOPK_N] the sampler's merged candidates (pinned)
    int *h_top_i_ = nullptr;
    unsigned *h_top_err_ = nullptr;            // [ncard] their topk kernels' error bits
    float *h_stg_v_ = nullptr;                 // [CHONK_TOPK_MAX_CHUNKS][CHONK_TOPK_N] a card's lists, without peers
    int *h_stg_i_ = nullptr;
    float *hpart_ = nullptr;                   // [ncard][3072]
    float *hsum_ = nullptr;                    // [3072]
    unsigned *h_tag_ = nullptr;                // [1] the ring's tag base for the token in flight (pinned)
    int64_t hbytes_ = 0;
    std::vector<float> huge_a;                 // trace staging
    std::vector<float> huge_b;
};

}  // namespace fnx::chonk
