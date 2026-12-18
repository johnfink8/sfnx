// NemoChonk's MTP draft layer: the shard's one block on the cards, its own state, and one draft step.
//
// The trunk (chonk_forward.hpp) ends at layer 39 and the head. The draft is a forty-first block the shard carries on
// its own (blk.40.*, nemochonk.nextn_predict_layers = 1): a layer whose input is the trunk's last read and the next
// token's embedding, joined by nextn.eh_proj, and whose output is a normed hidden that the *trunk's* head turns into
// logits. llama.cpp 80ca635's src/models/nemochonk.cpp:258-330 (build_mtp) is the graph; this file is the placement
// and the state, not that graph.
//
// What the shard holds and what it does not:
//
//   blk.40.*            1.74 GiB  the draft layer proper: loaded here.
//   token_embd.weight   1.5 GiB   the trunk's own, byte for byte, read from the trunk's mapping (embed()).
//   output.weight       1.5 GiB   the trunk's own: the head's rows are the trunk loader's, and the integration patch
//                                hands them in. Neither is copied here (MtpPlan::skipped_bytes says how much that is).
//
// Placement is chonk_plan.hpp's scheme, as the trunk's own layers: the projections are replicated on every card (a
// draft step is one token, so its weights are read once and splitting them would only add a cross-card sum), and the
// routed expert pair is split the way the trunk splits its own -- ffn_up_exps ROWS and ffn_down_exps COLS over the
// same 32-value units of the FF index, so each card's up rows and down columns name the same FF range and the
// partials sum to the 768-value latent (Mtp::sum). The shared expert and ffn_latent_up are whole on every card
// (COPY), so the only split value a step sums is the 768 there.
//
// The draft's own state (one layer, not forty): the f16 KV cache of its single KV head (chonk_attn.cuh's [dim][pos]
// layout), and its own DSA indexer key cache (chonk_dsa_f16.cuh's f16 rows), both max_pos long. Everything else is
// scratch for one step.
//
// Types: the shard is an f16 quant (the projections are F16, the norms F32, the routed pair MXFP4), so the matvecs
// here are f16 -- there is no Q8_0 tensor in this file. MtpLin::type names it: T_F16, T_MXFP4 (ggml's 17-byte
// blocks), T_MXFP4_PACK (the code/scale planes chonk_moe_pack.hpp describes, when CHONK_MOE_PACK is set -- the same
// switch and the same layout the trunk's expert readers take).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_dsa.cuh"        // chonk_dsa_weights: the indexer's f32 matrices
#include "chonk_load.hpp"       // CardPlan, Loaded, TensorRef
#include "chonk_model.hpp"      // Geometry, Gguf
#include "chonk_moe_pack.hpp"   // T_MXFP4_PACK
#include "chonk_plan.hpp"       // Slice, TensorPlan

namespace fnx::chonk {

// The draft layer's geometry, as the shard's hparams carry it (each is checked when the plan is built).
constexpr int MTP_N = 3072;            // embedding width: the layer's residual
constexpr int MTP_LAT = 768;           // the MoE latent
constexpr int MTP_FF = 4096;           // the experts' FF width
constexpr int MTP_EXPERTS = 512;
constexpr int MTP_TOPK = 10;
constexpr int MTP_HEADS = 16;          // query heads ...
constexpr int MTP_HDIM = 256;          // ... of 256 values; one KV head, the same width
constexpr int MTP_IDX_HEADS = 4;       // the DSA indexer
constexpr int MTP_IDX_KEY = 128;
constexpr int MTP_BLOCK = 40;          // the block index the shard holds
constexpr float MTP_SCALE = 3.16f;     // expert_weights_scale
constexpr float MTP_EPS = 1e-5f;       // attention.layer_norm_rms_epsilon: every RMSNorm here
constexpr float MTP_EPS_MOE = 1e-6f;   // attention.layer_norm_epsilon: the indexer's LayerNorm
constexpr int MTP_WINDOW = 2048;       // chonk_attn.cuh's range: the sliding window a step above it attends
constexpr int MTP_MAXCTX = 32768;      // the longest draft context the caches are allocated for

// A linear tensor as one card holds it: chonk_forward.hpp's Lin, plus the expert stride (0 for a plain matrix).
struct MtpLin {
    const void *w = nullptr;
    int64_t n_out = 0, n_in = 0;
    uint32_t type = 0;   // T_F16, T_MXFP4, T_MXFP4_PACK
    int64_t stride = 0;  // expert stacks: bytes between expert e and e + 1 (17 * n_in / 32 * n_out); 0 otherwise
};

// One card's share of the draft layer's weights. The f32 norms and the indexer are gathered (4-byte aligned) because
// an F32 tensor's arena address is only as aligned as the slice before it; the matvecs read the arena.
struct MtpWeights {
    const float *enorm = nullptr;    // [N] nextn.enorm: the embedding's RMSNorm
    const float *hnorm = nullptr;    // [N] nextn.hnorm: the trunk read's
    MtpLin eh_proj;                  // [N] x (2N): the joined input's projection
    const float *attn_norm = nullptr;
    MtpLin wq, wk, wv;               // [16*256] x N, [256] x N, [256] x N
    MtpLin wo;                       // N x [16*256]
    const float *ffn_norm = nullptr;
    const float *ffn_pre_exp_norm = nullptr;   // the routed input is normed from the layer's start, not its attention output
    MtpLin router;                   // [512] x N, F32 (ffn_gate_inp)
    const float *router_bias = nullptr;        // [512] exp_probs_b: added to the sigmoid, in score space
    MtpLin latent_down;              // [768] x N
    MtpLin latent_up;                // N x 768
    const float *routed_norm = nullptr;        // [768]
    MtpLin up_exps, down_exps;       // the routed pair, this card's rows of the FF index and the same columns of it
    MtpLin up_shexp, down_shexp;     // the shared expert, replicated
    const float *shared_head_norm = nullptr;   // [N] nextn.shared_head_norm
    chonk_dsa_weights idx{};         // the indexer's f32 matrices (chonk_dsa_f16.cuh's step reads them)
    int n_ff = 0;                    // this card's expert rows: MTP_FF / ncard (up_exps.n_out)
    int ff0 = 0;                     // the first one, in the FF index (up rows and down columns alike)
};

// One card's buffers and stream. The weights live in the card's arena (Loaded); these are allocated here. A name
// ending in _p is a stage's partial that Mtp::sum adds across the cards; every other buffer holds the whole value on
// every card.
struct MtpCard {
    int card = 0, dev = -1;
    cudaStream_t stream = nullptr;
    MtpWeights w;

    float *e = nullptr;        // [N] the token's embedding row (Mtp::embed dequantizes the trunk's row into it)
    float *en = nullptr;       // [N] enorm(e)
    float *hn = nullptr;       // [N] hnorm(h)
    float *x = nullptr;        // [N] eh_proj's output: the layer's residual
    float *cur = nullptr;      // [N] attn_norm(x), then the running hidden

    float *q = nullptr;        // [16][256] the query, head-major
    float *k = nullptr;        // [256]
    float *v = nullptr;        // [256]
    float *att = nullptr;      // [16][256] the attention's output, head-major
    __half *kc = nullptr;      // [256][max_pos] the f16 KV cache (chonk_attn.cuh's layout)
    __half *vc = nullptr;
    float *wo = nullptr;       // [N] the output projection's result
    float *res = nullptr;      // [N] x + wo

    float *rt = nullptr;       // [N] ffn_pre_exp_norm(x): the router's and the latent's input
    float *rlog = nullptr;     // [512] the router's scores (chonk_router's scratch is shared per device)
    int *ids = nullptr;        // [10]
    float *wts = nullptr;      // [10] normalised and scaled
    float *latent = nullptr;   // [768] latent_down(rt)
    float *ln = nullptr;       // [768] routed_norm(latent), then the summed latent
    float *gu = nullptr;       // [n_ff] this card's rows of one expert's up activation
    float *edn = nullptr;      // [768] one expert's down projection, before its weight is applied
    float *shu = nullptr;      // [4096] the shared expert's up activation (replicated)
    float *accum = nullptr;    // [768] the selected experts' weighted partial (down columns of this card)
    float *upd = nullptr;      // [N] latent_up + the shared expert's down: the FFN's result
    float *out = nullptr;      // [N] shared_head_norm(res + upd): the layer's output, ready for the trunk's head

    __half *idx_kc = nullptr;   // [max_pos][128] the indexer's f16 key cache
    float *dsa_work = nullptr;  // chonk_dsa_f16_workspace_floats(max_pos)
    float *dsa_mask = nullptr;  // [max_pos]
    int *dsa_ids = nullptr;     // [CHONK_DSA_TOPK]
    int *dsa_n = nullptr;       // [1]
    float *small = nullptr;     // the F32 weights: every norm, the router, the indexer's f32 matrices
};

// The shard's placement, built once and handed to Mtp::load. cards is the loader's plan (chonk_plan.hpp): this
// shard's *weights only* -- the duplicated token_embd and output are not in it.
struct MtpPlan {
    int ncard = 0;
    int max_pos = 0;
    std::vector<int> devs;
    const Gguf *trunk = nullptr;   // the trunk's GGUF: embed() reads its token_embd rows
    CardPlan cards;
    size_t weights_bytes = 0;       // the shard's layer proper, every tensor once
    size_t gathered_bytes = 0;      // of those, the F32 (and the two indexer F16) tensors that go to the cards' `small`
    size_t skipped_bytes = 0;       // token_embd + output as the shard carries them, never copied
};

// The shard's hparams are checked against the constants above (throws, naming the key), every blk.40.* tensor against
// the contract, and the plan laid out for `devs` (its size is the card count). max_pos is the draft's context.
MtpPlan plan_mtp(const Gguf& shard, const Gguf& trunk, const std::vector<int>& devs, int max_pos);

// The loaded draft: one arena a card (the plan's bytes), the f32 weights, the caches, one stream a card.
class Mtp {
public:
    static std::unique_ptr<Mtp> load(const Gguf& shard, const MtpPlan& plan);
    ~Mtp();
    Mtp(const Mtp&) = delete;
    Mtp& operator=(const Mtp&) = delete;

    int ncard() const { return (int) cards_.size(); }
    int max_pos() const { return plan_.max_pos; }
    const MtpPlan& plan() const { return plan_; }
    const CardLoad& card_load(int c) const { return ld_.cards[(size_t) c]; }
    const MtpCard& card(int c) const { return cards_[(size_t) c]; }
    MtpCard& card(int c) { return cards_[(size_t) c]; }
    const MtpWeights& weights(int c) const { return cards_[(size_t) c].w; }

    // The token's embedding row from the *trunk's* token_embd, dequantized on the host and copied to every card's
    // e[] (the trunk's forward does the same: one row, N floats). Throws on an id outside the vocabulary.
    void embed(int token);
    // The host's copy of the last embed()'s row (N floats), for a reference.
    const std::vector<float>& host_embed() const { return host_emb_; }

    // A copy of one card's buffer to the host: n values (y.resize(n)). For the checks and the dumps, not the engine's
    // path.
    void read(int c, const float* dev, std::vector<float>& y, int64_t n) const;
    void read(int c, const __half* dev, std::vector<__half>& y, int64_t n) const;

    // The draft step: chonk_mtp_draft.cuh's mtp_step (MtpDraft's), defined there against these buffers. x holds one
    // pointer a card: the trunk's final read, i.e. the graph's returned x, POST output_norm (llama.cpp's
    // `read(hc_head_read, output_norm)`, nemochonk.cpp:202), so hnorm applies to it. pos is the position the step's KV
    // entries take. *out_draft_token is the trunk's head's greedy token for the layer's output.
    void step(const float* const* x, int pos, int* out_draft_token);

    // The loader's own measurement path: the whole layer as one launch a projection, ten a routed matrix, with the
    // router's ids read back to the host. Not the engine's; step() is.
    void step_skeleton(const float* const* x, int pos, int* out_draft_token);

    // Add the cards' partials of `n` values in card(c)->accum -- only the routed latent is split, so the draft's one
    // exchange is the 768 there. The result is on every card. A no-op with one card.
    void sum(int64_t n);

    // Load's own accounting, one line a card (plan == allocated == copied asserted on the way in).
    std::string report() const;

    // Mark every card's state empty (the caches are not cleared: a reader is bounded by the position in flight).
    void reset();

private:
    Mtp(const Gguf& shard, const MtpPlan& plan);
    void build(int c);
    void free_cards();

    MtpPlan plan_;
    const Gguf* shard_ = nullptr;
    Loaded ld_;
    std::vector<MtpCard> cards_;
    std::vector<float> host_emb_;
    // the cross-card sum's staging: one page-locked block a card, 768 floats (the widest split value)
    float* h_part_ = nullptr;
    float* h_sum_ = nullptr;
    int64_t h_bytes_ = 0;
    int last_pos_ = -1;
    size_t small_floats_ = 0;   // one card's f32 weight block
    double load_s_ = 0;         // the constructor, plan to drained streams
};

}  // namespace fnx::chonk
