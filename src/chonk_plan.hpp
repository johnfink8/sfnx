// NemoChonk's per-card placement: sfnx's split, not llama.cpp's layer pipeline. Every card holds a slice of every
// layer; the partial outputs meet in a ring sum. The differences from Flash-Next are the tensor names and the layer
// kinds, not the scheme.
//
//   ROWS  the tensor's output rows: attention query heads, GDN groups, FF width, vocabulary
//   COLS  its input columns: the attention output projection by query head, the GDN output projection by group, the
//         FF down matrices by 32-value blocks
//   COPY  small tensors and the 1-KV-head attention's K/V (the K/V cache, not the weights, splits by position)
//
// A tensor is split in units that keep the kernels' layouts valid: 256 values for a query head, 128 for a GDN group's
// q/k, 64 for its v, 32 for FF blocks, 1 for a vocabulary row.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chonk_model.hpp"

namespace fnx::chonk {

enum class Split { COPY, ROWS, COLS };

// one card's piece of a tensor. ROWS: rows [row0, row0 + nrows) of every expert (ne2), all columns. COLS: columns
// [col0, col0 + ncols) of every expert, all rows. COPY: the whole tensor, one slice a card.
struct Slice {
    int card = 0;
    int64_t row0 = 0, nrows = 0, col0 = 0, ncols = 0;
};

// The packed Q8_0 layout's bytes per 32-value block (chonk_q8_pack.cuh's 32+4: the 32 int8 values, then the block's
// fp32 scale in a separate plane). The plan accounts a packed slice's arena bytes at this size, so the loader needs no
// per-card carve to make room for the repack.
constexpr int64_t kQ8PackBlockBytes = 36;

struct TensorPlan {
    std::string name;
    const Tensor* t = nullptr;
    Split split = Split::COPY;
    // the slices are loaded in a packed layout rather than ggml's block: 32+4 for the Q8_0 tensors a matvec reads with
    // uint4 loads (a slice's arena bytes are 36 per block), and the MXFP4 experts' code/scale planes for the routed
    // pair when CHONK_MOE_PACK is set (17 per block, the same bytes as ggml's, repacked in place). The loader writes
    // them packed and a packed slice's start is 32-byte aligned; CHONK_NOPACK clears it, leaving the ggml blocks the
    // forward's Q8 repack and the 17-byte expert reads work on.
    bool pack = false;
    int segments = 1;      // GDN k/v: three update matrices in one tensor
    int64_t unit = 0;      // values per head/group/block
    int64_t units = 0;     // units per segment
    std::vector<Slice> slices;
};

struct CardPlan {
    int ncard = 0;
    std::vector<TensorPlan> tensors;
    std::vector<size_t> bytes;   // per card, the slices' bytes (COLS/ROWS) or the whole tensor (COPY)
};

CardPlan plan_cards(const Gguf& g, const Geometry& geo, int ncard);

}  // namespace fnx::chonk
