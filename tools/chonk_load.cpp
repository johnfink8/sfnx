// Loads a NemoChonk GGUF's weights onto the cards, width-split: one arena per card, every tensor's slice copied into
// it. No kernels, no engine: this is the loader's placement check, and it frees the arenas before it exits.
//
//   nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -Xcompiler -pthread
//     -o bin/chonk_load tools/chonk_load.cpp src/chonk_load.cu src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
//   bin/chonk_load MODEL.gguf [--cards 2] [--gpus 1,2]
//
// --cards defaults to the number of --gpus, or 2 without --gpus (then gpus 0..cards-1).
#include "../src/chonk_load.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string gb(size_t b) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f GB", (double) b / 1e9);
    return buf;
}

std::vector<int> parse_gpus(const char* s) {
    std::vector<int> devs;
    const std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        const size_t comma = str.find(',', p);
        const std::string one = str.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        if (one.empty()) throw std::runtime_error("--gpus: empty device index");
        devs.push_back(std::stoi(one));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (devs.empty()) throw std::runtime_error("--gpus: no devices");
    return devs;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    int cards = 0;
    std::vector<int> devs;
    try {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--cards") == 0) {
                if (i + 1 >= argc) throw std::runtime_error("--cards needs a count");
                cards = std::stoi(argv[++i]);
            } else if (std::strcmp(argv[i], "--gpus") == 0) {
                if (i + 1 >= argc) throw std::runtime_error("--gpus needs a list");
                devs = parse_gpus(argv[++i]);
            } else if (argv[i][0] == '-') {
                throw std::runtime_error(std::string("unknown option ") + argv[i]);
            } else if (!model.empty()) {
                throw std::runtime_error("one model, not " + model + " and " + argv[i]);
            } else {
                model = argv[i];
            }
        }
        if (model.empty()) {
            std::fprintf(stderr, "usage: chonk_load MODEL.gguf [--cards N] [--gpus 1,2]\n");
            return 2;
        }
        if (devs.empty()) {
            if (cards == 0) cards = 2;
            for (int c = 0; c < cards; ++c) devs.push_back(c);
        } else if (cards == 0) {
            cards = (int) devs.size();
        }
        if (cards != (int) devs.size())
            throw std::runtime_error("--cards " + std::to_string(cards) + " for " + std::to_string(devs.size()) + " gpus");
        if (cards < 1) throw std::runtime_error("--cards must be at least 1");

        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        const size_t tensors_bytes = fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, cards);

        std::printf("chonk_load: %s\n", model.c_str());
        std::printf("  weights %.2f GB in %d tensors, %d cards\n", (double) tensors_bytes / 1e9,
                    (int) g.tensors().size(), cards);
        for (int c = 0; c < cards; ++c)
            std::printf("  card %d: gpu %d planned %s\n", c, devs[(size_t) c], gb(plan.bytes[(size_t) c]).c_str());

        fnx::chonk::Loaded l = fnx::chonk::load_cards(plan, devs);
        size_t total = 0, planned = 0;
        bool ok = true;
        for (const fnx::chonk::CardLoad& cl : l.cards) {
            total += cl.copied;
            planned += cl.planned;
            ok = ok && cl.copied == cl.planned && cl.allocated == cl.planned && cl.base != nullptr;
            std::printf("  card %d: gpu %d planned %s allocated %s copied %s | free %.2f GB -> %.2f GB\n", cl.card,
                        cl.dev, gb(cl.planned).c_str(), gb(cl.allocated).c_str(), gb(cl.copied).c_str(),
                        (double) cl.free_before / 1e9, (double) cl.free_after / 1e9);
            // every tensor is on every card at least once (COPY ones whole): a slice missing from the index is a
            // placement the engine could not find.
            std::set<std::string> names;
            for (const fnx::chonk::TensorRef& r : cl.refs) names.insert(r.name);
            std::printf("  card %d: indexed %d slices, %d tensors\n", cl.card, (int) cl.refs.size(),
                        (int) names.size());
            ok = ok && (int) names.size() == (int) g.tensors().size();
        }
        // COPY tensors (small weights, the 1-KV-head K/V) sit whole on every card, so the cards' total exceeds the
        // model's unique bytes by those tensors.
        std::printf("  copied %.2f GB across %d cards (planned %.2f GB; model %.2f GB, COPY tensors duplicated)\n",
                    (double) total / 1e9, (int) l.cards.size(), (double) planned / 1e9, (double) tensors_bytes / 1e9);
        ok = ok && total == planned;
        fnx::chonk::release(l);
        if (!ok) {
            std::fprintf(stderr, "chonk_load: per-card bytes or slice index differ from the plan\n");
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_load: %s\n", e.what());
        return 1;
    }
}
