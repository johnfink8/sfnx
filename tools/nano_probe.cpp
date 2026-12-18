// Nano's loader contract on a real file, on the CPU (no card is touched): the GGUF's blocks, every tensor against what
// the engine is written for (src/nano_model.hpp), the split over the build's cards and the weights each card would
// hold. With a draft GGUF of its own (Unsloth ships the draft block apart), its output head and embeddings must be
// the main GGUF's byte for byte, as the draft runs with the trunk's.
//   make FNX_MODEL=nano bin/nano_probe && bin/nano_probe MODEL.gguf [DRAFT.gguf]
#include "../src/gguf.hpp"
#include "../src/nano_model.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

using namespace fnx;
using namespace fnx::nano;

namespace {

double gib(size_t b) { return (double) b / (1ull << 30); }

void same_bytes(const Gguf& m, const Gguf& d, const char* name) {
    const Tensor& a = m.t(name);
    const Tensor& b = d.t(name);
    if (a.nbytes != b.nbytes || std::memcmp(a.data, b.data, a.nbytes) != 0)
        throw std::runtime_error(std::string("nano: the draft GGUF's ") + name + " is not the main GGUF's (" +
                                 std::to_string(a.nbytes) + " bytes against " + std::to_string(b.nbytes) +
                                 "): the draft block runs with the trunk's head and embeddings");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [DRAFT.gguf]\n", argv[0]);
        return 2;
    }
    try {
        const Gguf g(argv[1]);
        const Layout main = layout_of(g);
        std::unique_ptr<Gguf> dg;
        Layout draft;
        if (argc == 3) {
            dg = std::make_unique<Gguf>(argv[2]);
            draft = layout_of(*dg);
        }
        const Plan p = plan(main, dg ? &draft : nullptr, FNX_NCARD);
        if (dg) {
            same_bytes(g, *dg, "output.weight");
            same_bytes(g, *dg, "token_embd.weight");
        }
        int gdp = 0, mqa = 0, moe = 0, dense = 0;
        for (const Block& b : p.blocks) {
            (b.mixer == Mixer::GDP ? gdp : mqa) += 1;
            if (b.ffn == Ffn::MOE) ++moe;
            if (b.ffn == Ffn::DENSE) ++dense;
        }
        std::printf("nano: %s (%d shard%s)\n", argv[1], g.shards(), g.shards() == 1 ? "" : "s");
        std::printf("  %zu blocks: %d GDP, %d MQA; %d MoE, %d dense FFN, %zu without\n", p.blocks.size(), gdp, mqa, moe,
                    dense, p.blocks.size() - (size_t) (moe + dense));
        std::printf("  pattern %s  (G GDP, A MQA; E experts, - dense FFN, . none)\n", p.pattern().c_str());
        std::printf("  draft block %d: %s\n", p.draft_block,
                    p.draft == Draft::NONE ? "none" : p.draft == Draft::MAIN ? "in the main GGUF" : argv[2]);
        std::printf("  context %d, rms eps %g, indexer eps %g, expert scale %g\n", p.ctx_train, p.eps_rms, p.eps_ln,
                    p.expert_scale);
        std::printf("  %d cards: %.2f GiB copied on each", FNX_NCARD, gib(p.copied_bytes));
        if (p.draft != Draft::NONE) std::printf(", draft block %.2f GiB a card", gib(p.draft_bytes));
        std::printf("\n");
        for (size_t s = 0; s < p.cards.size(); ++s) {
            const CardSplit& c = p.cards[s];
            std::printf("  card %zu: GDP heads %d-%d, query heads %d-%d, experts' FF %d-%d, dense FF %d-%d, vocab %d-%d: "
                        "%.2f GiB\n", s, c.gh0, c.gh1 - 1, c.q0, c.q1 - 1, c.fe0, c.fe1 - 1, c.fd0, c.fd1 - 1, c.v0,
                        c.v1 - 1, gib(c.bytes));
        }
        std::printf("nano: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
