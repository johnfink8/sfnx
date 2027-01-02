// sFNX n-gram lookup drafts: the occurrences of a context's tail 3-gram, scanned backwards until the context is
// long enough to index, then found through the index (Session::generate and BatchDecoder's lanes share it).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine.hpp"

namespace fnx {

constexpr int LOOKUP_N = 3;   // n-gram length of the lookup drafts
constexpr int LOOKUP_MIN = 3; // the fewest lookup drafts a round offers (Session::generate and BatchDecoder)

// The occurrences of a 3-gram in a growing token sequence (ctx in Session::generate and BatchLane::ctx): for every
// 3-gram the latest start it occurs at, each start chained to the occurrence before it. A draft lookup of a window's
// context finds the occurrences of its tail 3-gram latest first without scanning the context (a backwards scan is
// O(context) a round: 0.3 ms at 100k tokens, a few percent of a long context's round); it is exact: the same
// occurrences, same order. Built over the context once the rounds it saves outweigh the build (a few scans of it),
// then extended as ctx grows.
class TrigramIndex {
public:
    bool active() const { return !tab_.empty(); }
    void build(const std::vector<int>& ctx) { rebuild(ctx, ctx.size() - LOOKUP_N); }
    // cover the occurrence starts ctx has grown past (the tokens emitted a round: a few)
    void extend(const std::vector<int>& ctx) {
        const size_t upto = ctx.size() - LOOKUP_N;
        if (upto <= n_) return;
        if (upto * 2 > tab_.size()) {   // keep the load under a half
            rebuild(ctx, upto);
            return;
        }
        next_.resize(upto, -1);
        for (size_t i = n_; i < upto; ++i) insert(ctx, i);
        n_ = upto;
    }
    // the latest occurrence start of ctx's tail 3-gram, -1 when it does not occur
    int latest(const std::vector<int>& ctx) const {
        const size_t n0 = ctx.size() - LOOKUP_N, mask = tab_.size() - 1;
        for (size_t h = hash(ctx, n0) & mask;; h = (h + 1) & mask) {
            const int p = tab_[h];
            if (p < 0) return -1;
            if (same(ctx, (size_t) p, n0)) return p;
        }
    }
    int prev(int p) const { return next_[(size_t) p]; }   // the occurrence before p of its 3-gram, -1 none
    void clear() { tab_.clear(), next_.clear(); n_ = 0; }
private:
    std::vector<int> tab_;   // open addressing, -1 empty: a 3-gram's latest occurrence start
    std::vector<int> next_;  // per occurrence start: the previous start of the same 3-gram, -1 none
    size_t n_ = 0;           // the starts covered: 0 .. n_ - 1
    static uint64_t hash(const std::vector<int>& ctx, size_t i) {
        uint64_t h = (uint64_t) (uint32_t) ctx[i] * 0x9e3779b97f4a7c15ull;
        h ^= (uint64_t) (uint32_t) ctx[i + 1] * 0xc2b2ae3d27d4eb4full;
        h ^= (uint64_t) (uint32_t) ctx[i + 2] * 0x165667b19e3779f9ull;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        return h ^ (h >> 33);
    }
    static bool same(const std::vector<int>& ctx, size_t a, size_t b) {
        return ctx[a] == ctx[b] && ctx[a + 1] == ctx[b + 1] && ctx[a + 2] == ctx[b + 2];
    }
    void insert(const std::vector<int>& ctx, size_t i) {
        const size_t mask = tab_.size() - 1;
        for (size_t h = hash(ctx, i) & mask;; h = (h + 1) & mask) {
            if (tab_[h] < 0) {
                tab_[h] = (int) i;
                next_[i] = -1;
                return;
            }
            if (same(ctx, (size_t) tab_[h], i)) {
                next_[i] = tab_[h];
                tab_[h] = (int) i;
                return;
            }
        }
    }
    void rebuild(const std::vector<int>& ctx, size_t upto) {
        size_t cap = 8;
        while (cap < upto * 2) cap <<= 1;
        tab_.assign(cap, -1);
        next_.assign(upto, -1);
        for (size_t i = 0; i < upto; ++i) insert(ctx, i);
        n_ = upto;
    }
};

// the occurrence starts lookup_drafts walks, latest first: backwards from ctx's end (a scan) or the index's chain
struct ScanStarts {
    size_t p;
    explicit ScanStarts(size_t n0) : p(n0) {}
    bool next(size_t& s) {
        if (p == 0) return false;
        s = --p;
        return true;
    }
};
struct IndexStarts {
    const TrigramIndex& ix;
    int p;
    IndexStarts(const TrigramIndex& i, const std::vector<int>& ctx) : ix(i), p(i.latest(ctx)) {}
    bool next(size_t& s) {
        if (p < 0) return false;
        s = (size_t) p;
        p = ix.prev(p);
        return true;
    }
};

// lookup_drafts over the places `starts` yields, latest first. A window's cost grows with its rows (Q4: 8 rows ~20 ms,
// 16 ~34): in a run being copied (a code edit) the match is long and the drafts are kept, a short match (new code) is
// mostly a coincidence
template <class Starts>
std::vector<int> lookup_over(const std::vector<int>& ctx, int lk, int d1, Starts starts) {
    std::vector<int> r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    auto make_r = [&](size_t s) {
        int m = LOOKUP_N;
        while (m < lk && (size_t) (m - LOOKUP_N) < s && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
        const int k = std::min(lk, std::max(LOOKUP_MIN, m));
        r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
    };
    auto erase_image = [&]() {   // an image cell is never a draft (nor anything after it)
        r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= Engine::IMAGE_TOK; }), r.end());
    };
    for (size_t s; starts.next(s);)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (d1 >= 0) {
                // d1 rejects this continuation: keep looking back for an occurrence that agrees with it
                if (s + LOOKUP_N >= ctx.size() || ctx[s + LOOKUP_N] != d1) continue;
                make_r(s);
                erase_image();
                if (!r.empty()) return r;   // truncated to nothing past an image: try older occurrences
                continue;
            }
            if (s + LOOKUP_N < ctx.size()) make_r(s);
            break;
        }
    erase_image();
    return r;
}

// a sequence's lookup state: scans backwards until the index pays, then builds it and extends it with ctx
class DraftLookup {
public:
    std::vector<int> find(const std::vector<int>& ctx, int lk, int d1) {
        if (lk == 0 || ctx.size() <= (size_t) LOOKUP_N) return {};
        const size_t n0 = ctx.size() - LOOKUP_N;
        if (!ix_.active() && scanned_ > 8 * n0) ix_.build(ctx);
        if (!ix_.active()) {
            scanned_ += n0;
            return lookup_over(ctx, lk, d1, ScanStarts(n0));
        }
        ix_.extend(ctx);
        return lookup_over(ctx, lk, d1, IndexStarts(ix_, ctx));
    }
    void clear() { ix_.clear(), scanned_ = 0; }
private:
    TrigramIndex ix_;
    size_t scanned_ = 0;   // context tokens looked up without the index
};

}  // namespace fnx
