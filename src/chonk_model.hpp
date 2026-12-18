// NemoChonk (Mistral 5 Nano): the trunk's geometry as its GGUF carries it, and the tensor contract. Host only: the
// engine's loader and kernels will take their shapes from Geometry, not from Flash-Next's constants (model.hpp).
//
// One geometry is implemented (the 95B-A7B Preview); read_geometry refuses another by name rather than letting a
// kernel read a shape it was not written for. The per-layer arrays are the GGUF's: NemoChonk's layers are four kinds
// in one block list (dense, MoE, attention, and the mixer that replaces attention every so often), where Flash-Next's
// is_attn() is "every fourth".
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gguf.hpp"

namespace fnx::chonk {

enum Kind : uint8_t { DENSE = 1, MOE = 2, ATTN = 4 };

struct Geometry {
    int n_layer = 0, n_embd = 0, n_head = 0, n_key = 0, n_value = 0;
    int n_exp = 0, n_topk = 0, n_shared = 0, n_ff_exp = 0, n_latent = 0;
    int n_idx_heads = 0, n_idx_key = 0, n_idx_topk = 0;
    int n_ssm_groups = 0, n_ssm_state = 0, n_ssm_inner = 0, n_ssm_conv = 0;
    int n_hc = 0, n_vocab = 0, ctx_train = 0;
    float eps = 0, eps_moe = 0, rope_base = 0, exp_scale = 0;
    bool exp_norm = false;
    int gating = 0;
    std::string gating_space;
    std::vector<int> kv_heads, ff_dense, ff_exp;   // per layer: 0 or 1; 0 or 12288; 0 or 4096
    std::vector<uint8_t> kinds;                    // DENSE | MOE | ATTN
    int n_dense = 0, n_moe = 0, n_attn = 0, n_mixer = 0;
};

// the GGUF's keys, checked against the one geometry the engine implements (throws, naming the key or tensor)
Geometry read_geometry(const Gguf& g);
// every tensor of the trunk, its type and shape; returns the tensor bytes, and each layer's if layer_bytes is given.
// Throws on the first one that differs, and on a blk.* tensor the contract does not name.
size_t check_tensors(const Gguf& g, const Geometry& geo, std::vector<size_t>* layer_bytes = nullptr);
// a contiguous, byte-balanced layer range per card: boundaries at the model's byte prefix total * cumulative weight /
// total weight. Empty weights: equal cards. The box's 16 + 32 + 32 GB is 16,32,32.
std::vector<std::pair<int, int>> layer_ranges(const Geometry& geo, const std::vector<size_t>& layer_bytes, int ncard,
                                              const std::vector<int>& weights = {});
std::string describe(const Geometry& geo);

}  // namespace fnx::chonk
