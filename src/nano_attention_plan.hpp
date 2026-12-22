#pragma once

// Inputs are measured verification savings in microseconds, including
// concurrent expert work, and conversion nanoseconds per position.
// A joint window pays for every missing history and one graph. Budget
// only the shortest remaining reply and the shortest history. Cap the
// projected saving at the widest calibrated window for larger batches.
inline bool nano_joint_replica(int lanes, int shortest, int rows, int remaining, int missing, bool captured) {
    if (lanes < 1 || rows < lanes || rows < 3 || rows > MAXT || (lanes == 1 && rows > 12)) return false;
    if (shortest < nano_cost::history[0] || remaining <= 0 || missing < 0) return false;
    int bin = 0;
    while (bin + 1 < (int) std::size(nano_cost::history) && nano_cost::history[bin + 1] <= shortest) ++bin;
    const auto& savings = nano_cost::savings[bin];
    const int typical = std::min(savings[std::min(rows, 12) - 3], lanes * std::min(savings[0], savings[1]));
    const long long cost_ns = (long long) missing * nano_cost::copy_ns + (captured ? 0 : 16000000);
    return (long long) remaining * typical * 1000 > 3 * cost_ns;
}

inline bool nano_use_replica(int pos, int rows, int remaining, int valid, bool captured) {
    return nano_joint_replica(1, pos, rows, remaining, pos - valid, captured);
}

// Never copy the partial page the new pass can write. A restored prefix
// can be arbitrarily long, so limit catch-up to one pass of bandwidth.
inline int nano_stage_pages(int pos, int rows, int valid, int prompt, int budget, bool captured, int available) {
    if (budget <= 1 || rows < NANO_PP || pos < NANO_PP || prompt < pos + rows) return 0;
    if (!nano_use_replica(prompt, 3, budget - 1, valid, captured)) return 0;
    // Reserve the full prompt and a verification window on all three cards.
    const int pages = (prompt + MAXT) / NANO_PP + 1;
    if (3 * pages + 3 > available) return 0;
    const int end = std::min(pos / NANO_PP, valid / NANO_PP + rows / NANO_PP);
    return end * NANO_PP > valid ? end : 0;
}
