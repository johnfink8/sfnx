// Host-only check of a NemoChonk GGUF against the geometry the engine will be written for: metadata, every trunk
// tensor's type and shape, and a contiguous layer range per card. No CUDA, no weights copied.
//
//   make FNX_MODEL=chonk bin/chonk_probe
//   bin/chonk_probe MODEL.gguf [--cards N]
//
// --cards defaults to the build's FNX_NCARD. A tensor or key outside the contract is an error, not a warning: a
// kernel reading a shape it was not written for is the failure this exists to catch.
#include "../src/chonk_model.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model;
    int cards = FNX_NCARD;
    std::vector<int> split;   // card weights (the box: 16,32,32); empty: equal
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cards") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "chonk_probe: --cards needs a count\n");
                return 2;
            }
            cards = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--split") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "chonk_probe: --split needs weights, e.g. 16,32,32\n");
                return 2;
            }
            const std::string v = argv[++i];
            for (size_t p = 0; p <= v.size();) {
                const size_t q = v.find(',', p);
                split.push_back(std::stoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p)));
                if (q == std::string::npos) break;
                p = q + 1;
            }
            cards = (int) split.size();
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
        std::vector<size_t> layer_bytes((size_t) geo.n_layer, 0);
        const size_t bytes = fnx::chonk::check_tensors(g, geo, &layer_bytes);
        int mx = 0;
        for (const auto& [name, t] : g.tensors()) {
            (void) name;
            mx += t.type == fnx::T_MXFP4;
        }
        std::printf("nemochonk: %s\n", model.c_str());
        std::fputs(fnx::chonk::describe(geo).c_str(), stdout);
        std::printf("  tensors: %d checked, %.2f GB, %d MXFP4\n", (int) g.tensors().size(), (double) bytes / 1e9, mx);

        const auto ranges = fnx::chonk::layer_ranges(geo, layer_bytes, cards, split);
        for (int c = 0; c < cards; ++c) {
            size_t card_bytes = 0;
            for (int l = ranges[(size_t) c].first; l < ranges[(size_t) c].second; ++l) card_bytes += layer_bytes[(size_t) l];
            std::printf("  card %d: layers [%d,%d), %.2f GB\n", c, ranges[(size_t) c].first, ranges[(size_t) c].second,
                        (double) card_bytes / 1e9);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_probe: %s\n", e.what());
        return 1;
    }
    return 0;
}
