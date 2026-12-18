// The n-gram draft lookup of a continuation loop, host only (no CUDA, no model): the speculative server's drafts.
//
// It is the Flash-Next engine's lookup (src/session.cpp's lookup_drafts), which returned the tokens a verify window
// should offer after the context's last token: find the latest earlier occurrence of the context's last LOOKUP_N
// tokens, and extend it while the two places still agree, counting back from the occurrence (a coincidence right at
// the context's end is not worth a window; one whose *history* also matches reads as a run being copied, a code edit
// or a repeated passage, and its continuation is likely to be long too).  With no draft head behind it (chonk_serve
// has none: its drafts are this lookup alone) d1 -- the head's first draft, which the occurrence's successor must
// agree with -- is absent, so the check it drives is skipped.
//
//   ctx: every token of the sequence so far, its last one the token whose successor is being drafted
//   lk:  the longest extension offered; 0: never draft
//
// The returned drafts are the tokens that followed that occurrence, at most lk of them, and at least LOOKUP_MIN when
// the extension allows it.
#pragma once

#include <algorithm>
#include <climits>
#include <vector>

namespace fnx::chonk {

inline constexpr int LOOKUP_N = 3;     // n-gram length of the lookup
inline constexpr int LOOKUP_MIN = 3;   // the fewest drafts a match offers

// `first_special`: tokens at or above it are never drafted, nor anything after one (an image cell and what follows it
// are not text).  INT_MAX: nothing is special.
inline std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1 = -1,
                                      int first_special = INT_MAX) {
    std::vector<int> r;
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return r;
    const size_t n0 = ctx.size() - LOOKUP_N;   // the last LOOKUP_N tokens' first index
    for (size_t s = n0; s-- > 0;)              // the latest occurrence first
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (s + LOOKUP_N < ctx.size() && (d1 < 0 || ctx[s + LOOKUP_N] == d1)) {
                int m = LOOKUP_N;
                while (m < lk && (size_t) (m - LOOKUP_N) < s &&
                       ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)])
                    ++m;
                const int k = std::min(lk, std::max(LOOKUP_MIN, m));
                r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
            }
            break;
        }
    r.erase(std::find_if(r.begin(), r.end(), [first_special](int t) { return t >= first_special; }), r.end());
    return r;
}

}  // namespace fnx::chonk
