// Mistral 5 Nano's prompt path: the prompt through decode windows of MAXT rows, each as window() reads it (the same
// kernels and sums, so a prompt read leaves the state a run of windows leaves); with the draft block attached, each
// window's rows through it too.
#include "engine.hpp"
#include "engine_parts.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace fnx {

void Engine::prefill_alloc() {}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    const size_t nt = tokens.size();
    if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
    if (mtp_ && after < 0) throw std::runtime_error("prefill: the draft block needs the token after the last row");
    const int base = pos_;
    for (size_t i = 0; i < nt; i += MAXT) {
        const size_t e = std::min(nt, i + MAXT);
        verify(std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e));
        commit((int) (e - i));
        if (mtp_) {   // the draft block reads the chunk's rows, each with the token after it
            std::vector<int> next(tokens.begin() + (long) i + 1, tokens.begin() + (long) std::min(nt, e + 1));
            if (e == nt) next.push_back(after);
            draft((int) next.size(), true, 0, next, (int) i + base);
        }
        if (on_prefill_chunk) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
