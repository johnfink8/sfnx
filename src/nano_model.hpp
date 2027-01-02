// Mistral 5 Nano (NemoChonk-Nano-95B-A7B, GGUF architecture "nemochonk"; make FNX_MODEL=nano): its shapes, the
// layout of its blocks as the GGUF gives it, the tensors the engine is written for, and how they divide over the
// cards. The model as llama.cpp computes it (src/models/nemochonk.cpp at 3ea58b12):
//
//   40 blocks, each a mixer (GDP or MQA) and then, in most, an FFN (dense or MoE); a draft (MTP) block after them.
//   The residual is 3 streams of N; a part reads rms_norm(sum_s read_s * stream_s) and writes
//   streams = mix(3x3) * streams + write (x) update, with fixed weights (hc_*_read, hc_*_write, hc_*_mix).
//   A MoE block's routed path reads the streams before the mixer (hc_moe_read, ffn_pre_exp_norm): the router and
//   latent_down take that; the shared expert takes the read after the mixer. Experts run in a 768-wide latent:
//   latent_down N -> 768, experts 768 -> 4096 -> 768 with relu(16 tanh(x / 16))^2, rms_norm over the 768, latent_up.
//   GDP: a gated delta rule over 3 updates a token (24 heads, keys 128, values 64), a causal conv of 4 before it.
//   MQA: 16 query heads over one K/V head of 256, no rope; a lightning indexer keeps 2048 positions past 2048.
//
// Nothing here runs on a card: it is the contract the loader holds a file to, checked on the CPU
// (bin/nano_probe on a real file, bin/nano_contract_test on the layouts in data/nano-layout).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace fnx::nano {

constexpr int N = 3072, NSTREAM = 3, VOCAB = 262144;
constexpr int NEXP = 512, TOPK = 10, LAT = 768, FFE = 4096, FFD = 12288;   // experts; the dense FFN's width
constexpr int GH = 24, GK = 128, GV = 64, GR = 3, GCONV = 4;              // GDP: heads, q/k width, v width, updates a token, conv taps
constexpr int GCH = GH * (GK + GR * (GK + GV));                           // the conv's channels: q, then 3 x (k, v)
constexpr int NQH = 16, HD = 256;                                         // MQA: query heads over one K/V head
constexpr int IDX_H = 4, IDX_D = 128, IDX_TOP = 2048;                     // the indexer's heads, key width, positions kept
static_assert(GCH == 16896, "the conv's channel count, as the GGUF's ssm_conv1d has it");

enum class Mixer : uint8_t { GDP, MQA };
enum class Ffn : uint8_t { NONE, DENSE, MOE };
struct Block {
    Mixer mixer;
    Ffn ffn;
    bool ragged = false;              // routed experts have per-expert widths in expert_ff
    std::vector<int> expert_ff;       // [NEXP] padded total FF width per expert (when ragged)
};

// What the contract reads of a file: its metadata and its tensors' types and shapes (never their data). From a GGUF
// (layout_of), or from tools/gguf_layout.py's text (src/nano_layout.hpp)
struct TensorDesc {
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
};
struct Layout {
    std::set<std::string> keys;   // every metadata key, those whose values are not kept here too
    std::map<std::string, int64_t> ints;
    std::map<std::string, double> floats;
    std::map<std::string, std::string> strs;
    std::map<std::string, std::vector<int64_t>> arrays;
    std::map<std::string, TensorDesc> tensors;
};
Layout layout_of(const Gguf& g);

// One card's share, by card_split.hpp's rule (runs of whole units, the first cards one more when they do not divide):
// The split cache owner needs the same query groups as the default head split.
constexpr int run_lo(int total, int n, int c) { return c * (total / n) + (c < total % n ? c : total % n); }

// GDP heads [gh0, gh1); query heads [q0, q1) and their output projection;
// the experts' and the shared expert's FF width [fe0, fe1) and the dense FFN's [fd0, fd1), in 32-value blocks; the
// vocabulary [v0, v1). bytes: the weights it holds, its slices and the copied parts (the token embeddings stay in host
// memory)
struct CardSplit {
    int gh0 = 0, gh1 = 0, q0 = 0, q1 = 0, fe0 = 0, fe1 = 0, fd0 = 0, fd1 = 0, v0 = 0, v1 = 0;
    size_t bytes = 0;
};

enum class Draft : uint8_t { NONE, MAIN, FILE };   // no draft block; the main GGUF's; its own GGUF's

struct Plan {
    std::vector<Block> blocks;         // the trunk
    bool ragged = false;               // at least one MoE block has per-expert FF widths
    Draft draft = Draft::NONE;
    int draft_block = -1;              // the draft block's number (the trunk's count)
    float eps_rms = 0, eps_ln = 0;     // RMS norms; the indexer's layer norms
    float expert_scale = 0;            // the routed experts' weights after normalizing
    int ctx_train = 0;
    std::vector<CardSplit> cards;
    size_t copied_bytes = 0;           // what every card holds whole (included in each card's bytes)
    size_t draft_bytes = 0;            // the draft block on one card (not in the cards' bytes)
    std::string pattern() const;       // the blocks as llama.cpp's hybrid pattern spells them: G/A then -/E
};

// The plan for a main GGUF and, when its draft block is a file of its own, that file's layout; throws one
// std::runtime_error listing every way they differ from what the Nano engine is written for (a shape, a type, a key,
// a tensor missing or one it does not know) and a card count it cannot split over
Plan plan(const Layout& main, const Layout* draft, int ncard);

// card_split.hpp's count rule for this model: 2, 3, 4, 6 or 8, and every card at least a GDP head, a query head and a
// 32-value block of each FF width
constexpr bool ncard_ok(int n) {
    return (n == 2 || n == 3 || n == 4 || n == 6 || n == 8) && GH >= n && NQH >= n && FFE / 32 >= n && FFD / 32 >= n;
}

}  // namespace fnx::nano
