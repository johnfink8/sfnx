// The lookup's own test, no GPU: the fixed cases below are worked out by hand from the reference (src/session.cpp's
// lookup_drafts, whose behaviour a speculative window depends on token for token), and the random contexts check the
// same rule stated differently: find the latest occurrence of the last LOOKUP_N tokens, count how far the history
// before it agrees with the history before the end, and offer that many tokens of its continuation.
#include <climits>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_lookup.hpp"

using fnx::chonk::LOOKUP_MIN;
using fnx::chonk::LOOKUP_N;
using fnx::chonk::lookup_drafts;

namespace {

int failures = 0;

std::string show(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

void expect(const char* what, const std::vector<int>& got, const std::vector<int>& want) {
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: got %s want %s\n", what, show(got).c_str(), show(want).c_str());
}

// The rule as stated, computed independently of the header's loop: the latest gated occurrence of the last LOOKUP_N
// tokens, an unbounded backward agreement count clamped to the offered length, and the continuation from there.
std::vector<int> spec(const std::vector<int>& ctx, int lk, int d1, int first_special) {
    const int n = (int) ctx.size();
    if (lk == 0 || n <= LOOKUP_N) return {};
    const int n0 = n - LOOKUP_N;
    // the latest occurrence decides, and only it is gated by the draft head's first draft
    int s = -1;
    for (int i = n0 - 1; i >= 0; --i)
        if (std::equal(ctx.begin() + i, ctx.begin() + i + LOOKUP_N, ctx.begin() + n0)) {
            s = i;
            break;
        }
    if (s < 0) return {};
    if (d1 >= 0 && ctx[(size_t) s + LOOKUP_N] != d1) return {};
    int back = 0;   // how far the history before the occurrence equals the history before the end
    while (s - 1 - back >= 0 && ctx[(size_t) (s - 1 - back)] == ctx[(size_t) (n0 - 1 - back)] && LOOKUP_N + back < lk)
        ++back;
    const int k = std::min(lk, std::max(LOOKUP_MIN, LOOKUP_N + back));
    std::vector<int> r;
    for (int i = s + LOOKUP_N; i < n && (int) r.size() < k && ctx[(size_t) i] < first_special; ++i)
        r.push_back(ctx[(size_t) i]);
    return r;
}

}  // namespace

int main() {
    // too short, or drafting off
    expect("empty ctx", lookup_drafts({}, 15), {});
    expect("shorter than the n-gram", lookup_drafts({1, 2}, 15), {});
    expect("exactly the n-gram", lookup_drafts({1, 2, 3}, 15), {});
    expect("lk 0", lookup_drafts({1, 2, 3, 1, 2, 3}, 0), {});

    // the latest occurrence, its continuation (not the matched n-gram itself): the drafts are the tokens after s
    expect("single occurrence", lookup_drafts({1, 2, 3, 4, 5, 6, 1, 2, 3}, 15), {4, 5, 6});
    expect("overlapping tail", lookup_drafts({1, 2, 3, 4, 1, 2, 3}, 15), {4, 1, 2});
    expect("latest wins", lookup_drafts({1, 2, 3, 7, 1, 2, 3, 8, 9, 1, 2, 3}, 15), {8, 9, 1});

    // the backward agreement sets the offer: the period-6 run agrees 6 deep, so 6 drafts (and lk caps them)
    const std::vector<int> run{7, 8, 9, 1, 2, 3, 7, 8, 9, 1, 2, 3};
    expect("agreement 6", lookup_drafts(run, 15), {7, 8, 9, 1, 2, 3});
    expect("agreement, lk 4", lookup_drafts(run, 4), {7, 8, 9, 1});
    expect("agreement, lk 1", lookup_drafts(run, 1), {7});
    expect("agreement, lk 2", lookup_drafts(run, 2), {7, 8});

    // LOOKUP_MIN: a bare 3-token match still offers 3 (lk allowing), not 1
    expect("floor 3", lookup_drafts({4, 5, 1, 2, 3, 1, 2, 3}, 15), {1, 2, 3});
    expect("floor 3, lk 2", lookup_drafts({4, 5, 1, 2, 3, 1, 2, 3}, 2), {1, 2});

    // the draft head's first draft gates the occurrence (and the search stops at the latest n-gram match either way)
    const std::vector<int> gated{1, 2, 3, 4, 5, 6, 1, 2, 3};
    expect("d1 agrees", lookup_drafts(gated, 15, 4), {4, 5, 6});
    expect("d1 disagrees", lookup_drafts(gated, 15, 5), {});

    // nothing at or after a special token is text
    expect("special first", lookup_drafts({1, 2, 3, 700, 800, 900, 1, 2, 3}, 15, -1, 256), {});
    expect("special later", lookup_drafts({1, 2, 3, 10, 700, 20, 1, 2, 3}, 15, -1, 256), {10});

    // random contexts: the same rule the independent formulation states, over all lengths and lk/d1
    std::mt19937 rng(20261218);
    for (int it = 0; it < 4000; ++it) {
        const int n = (int) (rng() % 64);
        const int alpha = 1 + (int) (rng() % 4);
        std::vector<int> ctx((size_t) n);
        for (int& t : ctx) t = (int) (rng() % (unsigned) alpha);
        const int lk = (int) (rng() % 9);
        const int d1 = (rng() % 3) == 0 ? (int) (rng() % (unsigned) alpha) : -1;
        const std::vector<int> got = lookup_drafts(ctx, lk, d1);
        const std::vector<int> want = spec(ctx, lk, d1, INT_MAX);
        if (got != want) {
            ++failures;
            std::fprintf(stderr, "FAIL random it=%d lk=%d d1=%d ctx=%s: got %s want %s\n", it, lk, d1,
                         show(ctx).c_str(), show(got).c_str(), show(want).c_str());
            if (failures > 10) break;
        }
        // invariants on top of equality: every draft within lk, and only a suffix-continuation of a real occurrence
        if ((int) got.size() > lk) {
            ++failures;
            std::fprintf(stderr, "FAIL random it=%d: %zu drafts for lk %d\n", it, got.size(), lk);
        }
    }

    // a draft is only ever what followed an occurrence: every returned run must appear just after the last LOOKUP_N
    // tokens somewhere earlier in the context
    for (int it = 0; it < 400; ++it) {
        std::vector<int> ctx((size_t) (3 + it));
        for (size_t i = 0; i < ctx.size(); ++i) ctx[i] = (int) (rng() % 3);
        const std::vector<int> d = lookup_drafts(ctx, 8);
        if (d.empty()) continue;
        const size_t n0 = ctx.size() - (size_t) LOOKUP_N;
        bool found = false;
        for (size_t s = 0; s + (size_t) LOOKUP_N <= ctx.size() && s < n0; ++s)
            if (std::equal(ctx.begin() + (long) s, ctx.begin() + (long) s + LOOKUP_N, ctx.begin() + (long) n0) &&
                ctx.size() - (s + (size_t) LOOKUP_N) >= d.size() &&
                std::equal(d.begin(), d.end(), ctx.begin() + (long) (s + (size_t) LOOKUP_N)))
                found = true;
        if (!found) {
            ++failures;
            std::fprintf(stderr, "FAIL continuation it=%d ctx=%s drafts=%s\n", it, show(ctx).c_str(), show(d).c_str());
        }
    }

    if (failures != 0) {
        std::fprintf(stderr, "chonk_lookup_test: %d failures\n", failures);
        return 1;
    }
    std::printf("chonk_lookup_test: ok\n");
    return 0;
}
