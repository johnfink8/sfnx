// NemoChonk's loader: every card's arena, and the per-card slices of chonk_plan.hpp copied into it from the GGUF
// mapping. Host and device only, no kernels: a card's weights are placed where its kernels will read them, and the
// caller frees the arenas.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "chonk_model.hpp"
#include "chonk_plan.hpp"

namespace fnx::chonk {

// one slice's placement on the card: what a kernel is handed, rather than the arena totals. ROWS/COPY: rows
// [row0, row0 + nrows) of every expert; COLS: columns [col0, col0 + ncols) of every row. ptr is the arena address the
// slice was copied to.
struct TensorRef {
    std::string name;
    Split split = Split::COPY;
    int card = 0;
    void* ptr = nullptr;
    int64_t row0 = 0, nrows = 0, col0 = 0, ncols = 0;
    bool packed = false;   // the slice holds the 32+4 packed Q8 layout (chonk_q8_pack.cuh), not ggml's 34-byte block
};

struct CardLoad {
    int card = 0;
    int dev = -1;
    size_t planned = 0;     // plan.bytes[c]
    size_t allocated = 0;   // what cudaMalloc gave
    size_t copied = 0;      // the slices' bytes, in plan order
    size_t free_before = 0; // cudaMemGetInfo, before the arena
    size_t free_after = 0;  // cudaMemGetInfo, after the copies (arena still live)
    void* base = nullptr;
    std::vector<TensorRef> refs;   // one per slice of this card, in plan order

    // the card thread's own seconds, split so the host fill and the link's stalls are told apart. fill + malloc +
    // submit + wait is wall_s: the thread is in exactly one of them.
    double wall_s = 0;      // the whole load, from the thread's start to its stream drained
    double malloc_s = 0;    // cudaMalloc and the cudaMemGetInfo around it
    double fill_s = 0;      // memcpy into the staging blocks, gather workers included (= gather_s + put_s + team overhead)
    double gather_s = 0;    // the COLS gather (its memcpys, the fill threads' wait included)
    double put_s = 0;       // put()'s contiguous copies: ROWS/COPY slices
    double submit_s = 0;    // cudaMemcpyAsync + event record
    double wait_s = 0;      // blocked on a slot's event or the stream
    int dmas = 0;           // staging blocks handed to the copy engine
};

struct Loaded {
    std::vector<CardLoad> cards;
};

// the card's slice of a tensor; nullptr when the card holds no slice of that name. A tensor split into segments (the
// GDN k/v, three update matrices in one tensor) has several refs: find_all returns them in plan order.
const TensorRef* find(const Loaded& l, int card, const std::string& name);
std::vector<const TensorRef*> find_all(const Loaded& l, int card, const std::string& name);

// One arena of plan.bytes[c] on devs[c], every slice copied into it at the plan's cursor. Throws (freeing what it
// allocated) when a slice falls outside its tensor, its type cannot be split by column, or the copies do not fill the
// card's planned bytes. devs.size() must be plan.ncard; refs name every slice on the card; the caller calls release()
// when done with the arenas.
Loaded load_cards(const CardPlan& plan, const std::vector<int>& devs);
void release(Loaded& l);

}  // namespace fnx::chonk
