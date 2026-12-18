#include "chonk_plan.hpp"

#include <cctype>
#include <cmath>
#include <stdexcept>

namespace fnx::chonk {
namespace {

[[noreturn]] void bad(const std::string& s) { throw std::runtime_error("nemochonk plan: " + s); }

int64_t run_lo(int64_t total, int n, int c) {
    const int64_t q = total / n, r = total % n;
    return c * q + (c < r ? c : r);
}

struct Spec {
    Split split = Split::COPY;
    int segments = 1;
    int64_t unit = 0, units = 0;
};

int layer_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t p = 4;
    int l = 0;
    while (p < name.size() && std::isdigit((unsigned char) name[p])) l = l * 10 + (name[p++] - '0');
    return p < name.size() && name[p] == '.' ? l : -1;
}

Spec spec_for(const std::string& name, const Geometry& geo) {
    if (name == "token_embd.weight" || name == "output.weight") return {Split::ROWS, 1, 1, geo.n_vocab};
    const int l = layer_of(name);
    if (l < 0) return {};
    const uint8_t k = geo.kinds[(size_t) l];
    const std::string s = name.substr(name.find('.', 4) + 1);
    if (s == "attn_q.weight") return (k & ATTN) ? Spec{Split::ROWS, 1, 256, 16} : Spec{Split::ROWS, 1, 128, 24};
    if (s == "attn_k.weight") return (k & ATTN) ? Spec{} : Spec{Split::ROWS, 3, 128, 24};
    if (s == "attn_v.weight") return (k & ATTN) ? Spec{} : Spec{Split::ROWS, 3, 64, 24};
    if (s == "attn_output.weight") return (k & ATTN) ? Spec{Split::COLS, 1, 256, 16} : Spec{Split::COLS, 1, 64, 24};
    if (s == "attn_gate.weight") return {Split::ROWS, 1, 64, 24};
    if (s == "ffn_up.weight") return {Split::ROWS, 1, 32, geo.ff_dense[(size_t) l] / 32};
    if (s == "ffn_down.weight") return {Split::COLS, 1, 32, geo.ff_dense[(size_t) l] / 32};
    if (s == "ffn_up_exps.weight" || s == "ffn_up_shexp.weight") return {Split::ROWS, 1, 32, geo.n_ff_exp / 32};
    if (s == "ffn_down_exps.weight" || s == "ffn_down_shexp.weight") return {Split::COLS, 1, 32, geo.n_ff_exp / 32};
    // the latent up projection's output rows (N): each card computes its half, the layer's N-wide sum carries both
    if (s == "ffn_latent_up.weight") return {Split::ROWS, 1, 32, geo.n_embd / 32};
    return {};
}

}  // namespace

CardPlan plan_cards(const Gguf& g, const Geometry& geo, int ncard) {
    if (ncard < 1 || ncard > 8) bad("cards: " + std::to_string(ncard));
    CardPlan p;
    p.ncard = ncard;
    p.bytes.assign((size_t) ncard, 0);
    for (const auto& [name, t] : g.tensors()) {
        TensorPlan tp;
        tp.name = name;
        tp.t = &t;
        const Spec sp = spec_for(name, geo);
        tp.split = sp.split;
        tp.segments = sp.segments;
        tp.unit = sp.unit;
        tp.units = sp.units;
        if (sp.split == Split::COPY) {
            for (int c = 0; c < ncard; ++c) {
                tp.slices.push_back({c, 0, t.ne[1], 0, t.ne[0]});
                p.bytes[(size_t) c] += t.nbytes;
            }
            p.tensors.push_back(std::move(tp));
            continue;
        }
        const int64_t dim = sp.split == Split::ROWS ? t.ne[1] : t.ne[0];
        if (sp.segments * sp.units * sp.unit != dim)
            bad(name + ": split " + (sp.split == Split::ROWS ? "rows " : "cols ") + std::to_string(sp.segments * sp.units * sp.unit) +
                ", tensor dimension " + std::to_string(dim));
        if (ncard > sp.units) bad(name + ": " + std::to_string(ncard) + " cards for " + std::to_string(sp.units) + " units");
        for (int c = 0; c < ncard; ++c) {
            const int64_t lo = run_lo(sp.units, ncard, c), hi = run_lo(sp.units, ncard, c + 1);
            const size_t bytes = (size_t) std::llround((double) t.nbytes * (double) (hi - lo) / (double) sp.units);
            p.bytes[(size_t) c] += bytes;
            if (sp.split == Split::ROWS) {
                for (int seg = 0; seg < sp.segments; ++seg)
                    tp.slices.push_back({c, (int64_t) seg * sp.units * sp.unit + lo * sp.unit, (hi - lo) * sp.unit, 0, t.ne[0]});
            } else {
                tp.slices.push_back({c, 0, t.ne[1], lo * sp.unit, (hi - lo) * sp.unit});
            }
        }
        p.tensors.push_back(std::move(tp));
    }
    return p;
}

}  // namespace fnx::chonk
