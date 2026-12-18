// Host-only check of a NemoChonk GGUF against the geometry the engine will be written for: metadata, every trunk
// tensor's type and shape, and the per-card width split. No CUDA, no weights copied.
//
//   make FNX_MODEL=chonk bin/chonk_probe
//   bin/chonk_probe MODEL.gguf [--cards N]
//
// --cards defaults to the build's FNX_NCARD. A tensor or key outside the contract is an error, not a warning: a
// kernel reading a shape it was not written for is the failure this exists to catch.
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model;
    int cards = FNX_NCARD;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cards") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "chonk_probe: --cards needs a count\n");
                return 2;
            }
            cards = std::stoi(argv[++i]);
        } else if (argv[i][0] == '-') {
            std::fprintf(stderr, "chonk_probe: unknown option %s\n", argv[i]);
            return 2;
        } else if (!model.empty()) {
            std::fprintf(stderr, "chonk_probe: one model, not %s and %s\n", model.c_str(), argv[i]);
            return 2;
        } else {
            model = argv[i];
        }
    }
    if (model.empty()) {
        std::fprintf(stderr, "usage: chonk_probe MODEL.gguf [--cards N]\n");
        return 2;
    }

    try {
        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        const size_t bytes = fnx::chonk::check_tensors(g, geo);
        int mx = 0;
        for (const auto& [name, t] : g.tensors()) {
            (void) name;
            mx += t.type == fnx::T_MXFP4;
        }
        std::printf("nemochonk: %s\n", model.c_str());
        std::fputs(fnx::chonk::describe(geo).c_str(), stdout);
        std::printf("  tensors: %d checked, %.2f GB, %d MXFP4\n", (int) g.tensors().size(), (double) bytes / 1e9, mx);

        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, cards);
        std::printf("  width split, %d cards (weights only):\n", cards);
        for (int c = 0; c < cards; ++c) std::printf("  card %d: %.2f GB\n", c, (double) plan.bytes[(size_t) c] / 1e9);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_probe: %s\n", e.what());
        return 1;
    }
    return 0;
}
