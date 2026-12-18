// NemoChonk's loader: every card's arena, and the per-card slices of chonk_plan.hpp copied into it from the GGUF
// mapping. Host and device only, no kernels: a card's weights are placed where its kernels will read them, and the
// caller frees the arenas.
#pragma once

#include <cstddef>
#include <vector>

#include "chonk_model.hpp"
#include "chonk_plan.hpp"

namespace fnx::chonk {

struct CardLoad {
    int card = 0;
    int dev = -1;
    size_t planned = 0;     // plan.bytes[c]
    size_t allocated = 0;   // what cudaMalloc gave
    size_t copied = 0;      // the slices' bytes, in plan order
    size_t free_before = 0; // cudaMemGetInfo, before the arena
    size_t free_after = 0;  // cudaMemGetInfo, after the copies (arena still live)
    void* base = nullptr;
};

struct Loaded {
    std::vector<CardLoad> cards;
};

// One arena of plan.bytes[c] on devs[c], every slice copied into it at the plan's cursor. Throws (freeing what it
// allocated) when a slice falls outside its tensor, its type cannot be split by column, or the copies do not fill the
// card's planned bytes. devs.size() must be plan.ncard; the caller calls release() when done with the arenas.
Loaded load_cards(const CardPlan& plan, const std::vector<int>& devs);
void release(Loaded& l);

}  // namespace fnx::chonk
