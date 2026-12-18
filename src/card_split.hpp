// How one layer divides over n cards (included by model.hpp, after the model's shapes): the recurrent key and value
// heads, the attention's query heads, the experts' FF width, and which counts the build takes. Functions of the count,
// so the static_asserts below check every supported count in every build, not only the one compiled.
#pragma once

namespace fnx {

// the counts: every card a CUDA peer of every other (the prompt path's attention exchange writes into every card; CUDA
// allows eight peer connections a card on PCIe, so nine cards at most), and every card at least one query head, value
// head and 32-value FF block. 5 and 7 would split as well; nothing has built them, so the build takes 2, 3, 4, 6 and 8
constexpr int NCARD_MAX = 8;
constexpr bool ncard_ok(int n) {
    return (n == 2 || n == 3 || n == 4 || n == 6 || n == 8) && NQH >= n && NVH >= n && FF / 32 >= n;
}

// total items dealt to n cards in runs, the first cards one more when they do not divide evenly: card c's run starts
// at run_lo(total, n, c) and ends where card c + 1's starts
constexpr int run_lo(int total, int n, int c) { return c * (total / n) + (c < total % n ? c : total % n); }

// Value heads in key-head order (index i = k * (NVH / NKH) + s for value head s * NKH + k: a key head's value heads
// side by side), dealt in runs: card c takes i in [run_lo(NVH, n, c), run_lo(NVH, n, c + 1)). Its key heads are the
// ones those value heads belong to, so a run that starts or ends inside a key head's value heads puts that key head
// (its q and k) on both cards. Flash-Next on three cards: 16 value heads each, key heads 0-5, 5-10, 10-15. The 35B on
// three: 11, 11 and 10, key heads 0-5, 5-10, 11-15
constexpr int VPK = NVH / NKH;   // value heads per key head
static_assert(NVH % NKH == 0, "every key head has as many value heads");
constexpr int vrun_card(int n, int i) {
    int c = 0;
    while (c + 1 < n && run_lo(NVH, n, c + 1) <= i) ++c;
    return c;
}
constexpr int vhead_card(int n, int v) { return vrun_card(n, (v % NKH) * VPK + v / NKH); }
constexpr int khead_first(int n, int c) { return run_lo(NVH, n, c) / VPK; }
constexpr int khead_count(int n, int c) { return (run_lo(NVH, n, c + 1) - 1) / VPK - khead_first(n, c) + 1; }
// The attention's query heads: card c owns heads [qhead_lo, qhead_hi) of the merge and the output projection (every
// card computes every head's partial over its own positions). The 35B on three cards: 6, 5, 5
constexpr int qhead_lo(int n, int c) { return run_lo(NQH, n, c); }
constexpr int qhead_hi(int n, int c) { return run_lo(NQH, n, c + 1); }
// the most query heads a card owns: what the merge's buffers and grids are sized for
constexpr int QH_CARD_MAX = (NQH + NCARD - 1) / NCARD;
// The FF width in whole 32-value blocks, dealt as the heads are: card c's slice [ff_lo, ff_hi). Flash-Next on three
// cards: 224, 224, 192; the 35B: 192, 160, 160
constexpr int ff_lo(int n, int c) { return 32 * run_lo(FF / 32, n, c); }
constexpr int ff_hi(int n, int c) { return ff_lo(n, c + 1); }

namespace split_check {
// the two- and three-card splits the lab's bases (and prod's logits) are made with, written out: the rule above must
// give exactly these, value heads in this order. Q: query heads
#if FNX_NANO
// Nano: 24 GDP heads, one value head a key head (8 a card on three); FF the experts' 4096 (43 / 43 / 42 blocks)
constexpr int K3[3][2] = {{0, 8}, {8, 8}, {16, 8}};
constexpr int V3[3][8] = {{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}, {16, 17, 18, 19, 20, 21, 22, 23}};
constexpr int F3[3][2] = {{0, 1376}, {1376, 2752}, {2752, 4096}};
constexpr int Q3[3][2] = {{0, 6}, {6, 11}, {11, 16}};
constexpr int K2[2][2] = {{0, 12}, {12, 12}};
constexpr int V2[2][12] = {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}};
constexpr int F2[2][2] = {{0, 2048}, {2048, 4096}};
constexpr int Q2[2][2] = {{0, 8}, {8, 16}};
#elif FNX_35B
constexpr int K3[3][2] = {{0, 6}, {5, 6}, {11, 5}};
constexpr int V3[3][11] = {{0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20},
                           {6, 7, 8, 9, 10, 21, 22, 23, 24, 25, 26},
                           {11, 12, 13, 14, 15, 27, 28, 29, 30, 31, -1}};
constexpr int F3[3][2] = {{0, 192}, {192, 352}, {352, 512}};
constexpr int Q3[3][2] = {{0, 6}, {6, 11}, {11, 16}};
constexpr int K2[2][2] = {{0, 8}, {8, 8}};
constexpr int V2[2][16] = {{0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23},
                           {8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31}};
constexpr int F2[2][2] = {{0, 256}, {256, 512}};
constexpr int Q2[2][2] = {{0, 8}, {8, 16}};
#else
constexpr int K3[3][2] = {{0, 6}, {5, 6}, {10, 6}};
constexpr int V3[3][16] = {{0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20, 32, 33, 34, 35, 36},
                           {6, 7, 8, 9, 10, 21, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41},
                           {11, 12, 13, 14, 15, 27, 28, 29, 30, 31, 42, 43, 44, 45, 46, 47}};
constexpr int F3[3][2] = {{0, 224}, {224, 448}, {448, 640}};
constexpr int Q3[3][2] = {{0, 8}, {8, 16}, {16, 24}};
constexpr int K2[2][2] = {{0, 8}, {8, 8}};
constexpr int V2[2][24] = {{0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35, 36, 37, 38, 39},
                           {8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 42, 43, 44, 45, 46, 47}};
constexpr int F2[2][2] = {{0, 320}, {320, 640}};
constexpr int Q2[2][2] = {{0, 12}, {12, 24}};
#endif

// card c's value heads as the loader lists them (ascending) against a written-out list; -1 ends a shorter one
template <int M>
constexpr bool vheads_are(int n, int c, const int (&want)[M]) {
    int j = 0;
    for (int v = 0; v < NVH; ++v)
        if (vhead_card(n, v) == c) {
            if (j >= M || want[j] != v) return false;
            ++j;
        }
    return j == M || want[j] == -1;
}
template <int NC, int M>
constexpr bool matches(const int (&k)[NC][2], const int (&vh)[NC][M], const int (&f)[NC][2], const int (&q)[NC][2]) {
    for (int c = 0; c < NC; ++c)
        if (khead_first(NC, c) != k[c][0] || khead_count(NC, c) != k[c][1] || !vheads_are(NC, c, vh[c]) ||
            ff_lo(NC, c) != f[c][0] || ff_hi(NC, c) != f[c][1] || qhead_lo(NC, c) != q[c][0] || qhead_hi(NC, c) != q[c][1])
            return false;
    return true;
}
// any count: every value head on one card beside its key head, each card's value heads its run's length and at least
// one, key heads contiguous and covering all, query heads and FF slices non-empty runs covering in order, FF slices
// whole blocks
constexpr bool sound(int n) {
    for (int v = 0; v < NVH; ++v) {
        const int c = vhead_card(n, v), k = v % NKH;
        if (c < 0 || c >= n || k < khead_first(n, c) || k >= khead_first(n, c) + khead_count(n, c)) return false;
    }
    for (int c = 0; c < n; ++c) {
        int nv = 0;
        for (int v = 0; v < NVH; ++v) nv += vhead_card(n, v) == c;
        if (nv != run_lo(NVH, n, c + 1) - run_lo(NVH, n, c) || nv < 1 || khead_count(n, c) < 1) return false;
        const int prev_end = c ? khead_first(n, c - 1) + khead_count(n, c - 1) : 0;   // past the last card's key heads
        if (c && (khead_first(n, c) < prev_end - 1 || khead_first(n, c) > prev_end)) return false;
        if (ff_lo(n, c) % 32 || ff_hi(n, c) <= ff_lo(n, c)) return false;
        if (qhead_hi(n, c) <= qhead_lo(n, c) || qhead_lo(n, c) != (c ? qhead_hi(n, c - 1) : 0)) return false;
        if (qhead_hi(n, c) - qhead_lo(n, c) > (NQH + n - 1) / n) return false;
    }
    return khead_first(n, 0) == 0 && khead_first(n, n - 1) + khead_count(n, n - 1) == NKH && ff_lo(n, 0) == 0 &&
           ff_hi(n, n - 1) == FF && qhead_hi(n, n - 1) == NQH;
}
constexpr bool all_sound() {
    for (int n = 2; n <= NCARD_MAX; ++n)
        if (ncard_ok(n) && !sound(n)) return false;
    return true;
}
}  // namespace split_check
static_assert(split_check::matches(split_check::K3, split_check::V3, split_check::F3, split_check::Q3), "the split rule moves three cards' split");
static_assert(split_check::matches(split_check::K2, split_check::V2, split_check::F2, split_check::Q2), "the split rule moves two cards' split");
static_assert(split_check::all_sound(), "the split rule breaks for a supported count");
static_assert(ncard_ok(2) && ncard_ok(3) && ncard_ok(4) && ncard_ok(6) && ncard_ok(8) && !ncard_ok(5) && !ncard_ok(7) && !ncard_ok(9),
              "the supported counts are 2, 3, 4, 6 and 8 (the Makefile's list)");

}  // namespace fnx
