// Mistral 5 Nano's prompt path: the prompt through decode windows of MAXT rows, each as window() reads it (the same
// kernels and sums, so a prompt read leaves the state a run of windows leaves).
#include "engine.hpp"
#include "engine_parts.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace fnx {

void Engine::prefill_alloc() {}

void Engine::prefill(const std::vector<int>& tokens, int after) {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("prefill: a window is not committed");
    if (mtp_) throw std::runtime_error("nano: the draft block is not wired yet");
    (void) after;
    const size_t nt = tokens.size();
    if (pos_ + (int) nt > max_ctx_) throw Refused("prefill: context full");
    for (size_t i = 0; i < nt; i += MAXT) {
        const size_t e = std::min(nt, i + MAXT);
        verify(std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e));
        commit((int) (e - i));
        if (on_prefill_chunk) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
