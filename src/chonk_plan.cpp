#include "chonk_plan.hpp"

#include "chonk_moe_pack.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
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

// The Q8_0 slices loaded in the packed 32+4 layout: the tensors the forward's matvec reads with uint4 weight loads.
// Everything else keeps ggml's 34-byte block: the GDN projections (wq / the three wk and wv / the gate), which
// chonk_gdp_mixer.cuh's descriptor launch reads, and the head's output rows (chonk_head.cuh streams them at 861 GB/s,
// so +5.9% bytes would not pay). The shared expert's up/down and the latent up are here because chonk_moe_fused2.cuh's
// kernels take the packed rows (moe2_q8p_row) in the 32+4 layout while it is what the forward reads, and 34-byte rows
// otherwise.
bool packs_q8(const std::string& name, uint32_t type, const Geometry& geo) {
    if (type != T_Q8_0) return false;
    const int l = layer_of(name);
    if (l < 0) return false;   // token_embd, output: the embedding read and the head stay 34-byte rows
    const uint8_t k = geo.kinds[(size_t) l];
    const std::string s = name.substr(name.find('.', 4) + 1);
    if (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight") return (k & ATTN) != 0;
    // The shared expert's up/down and the latent up are deliberately NOT here: chonk_moe_fused2.cuh can read a packed
    // row (moe2_q8p_row) and does when the slice is packed, but measured in situ the packed tail is 17.95 -> 17.42 us
    // and the down/shared-up launch 27.91 -> 28.65 (it is bandwidth-bound either way, and packing adds 5.9% bytes), so
    // a token does not move: +-0.02 ms across three interleaved pairs. Packing them also costs 24 MB VRAM a card and
    // 0.1 s of load, so they stay 34-byte rows. The reader is kept for a caller that wants it.
    return s == "attn_output.weight" || s == "ffn_up.weight" || s == "ffn_down.weight" ||
           s == "ffn_latent_down.weight";
}

// The routed experts loaded in the prepacked MXFP4 layout (chonk_moe_pack.hpp: a row's 16 code bytes a block then its
// block scales, 17 bytes a block still, so the slice's bytes are the same as ggml's). The readers that know the layout
// are chonk_moe_fused.cuh's kernels (moe_fused_packed) and chonk_moe_fused2.cuh's routed half once it is converted;
// until then this is the A/B switch CHONK_MOE_PACK sets, and CHONK_NOPACK clears it with the Q8 pack. The shared
// expert's up/down are Q8_0 and keep the 34-byte rows chonk_moe_fused2.cuh reads.
bool packs_mxfp4(const std::string& name, uint32_t type, const Geometry& geo) {
    if (type != T_MXFP4) return false;
    const char* env = std::getenv("CHONK_MOE_PACK");
    if (env == nullptr || env[0] == '0' || env[0] == '\0') return false;
    const int l = layer_of(name);
    if (l < 0 || (geo.kinds[(size_t) l] & MOE) == 0) return false;
    const std::string s = name.substr(name.find('.', 4) + 1);
    return s == "ffn_up_exps.weight" || s == "ffn_down_exps.weight";
}

// Whether every card's slice of a tensor can hold the packed MXFP4 layout: a whole number of 32-value blocks a row,
// and an expert stride (rows * nb * 17 bytes) that keeps the next expert's code plane 16-byte aligned (moe_pack_ok).
// A card's rows and columns are whole 32-value units, so every routed expert shape passes.
bool mxfp4_split_ok(const Tensor& t, const Spec& sp, int ncard) {
    if (t.ne[0] % 32 != 0) return false;
    if (sp.split == Split::COPY) return moe_pack_ok((int) (t.ne[0] / 32), (int) t.ne[1]);
    if (sp.split != Split::ROWS && sp.split != Split::COLS) return false;
    for (int c = 0; c < ncard; ++c) {
        const int64_t units = run_lo(sp.units, ncard, c + 1) - run_lo(sp.units, ncard, c);
        if (units <= 0) return false;
        const int nb = sp.split == Split::ROWS ? (int) (t.ne[0] / 32) : (int) (units * sp.unit / 32);
        const int rows = sp.split == Split::ROWS ? (int) (units * sp.unit) : (int) t.ne[1];
        if (!moe_pack_ok(nb, rows)) return false;
    }
    return true;
}

// One packed slice's arena bytes: 36 per 32 values for the Q8 qs+scale planes, 17 per 32 for the MXFP4 code+scale ones
// (the same bytes the ggml blocks take).
size_t packed_bytes(const Tensor& t, const Slice& s, Split split) {
    const int64_t values =
            split == Split::ROWS ? s.nrows * t.ne[2] * t.ne[0] : t.ne[1] * t.ne[2] * s.ncols;
    if (t.type == T_MXFP4) return (size_t) (values / 32) * (size_t) MOE_PACK_BLOCK_BYTES;
    return (size_t) (values / 32) * (size_t) kQ8PackBlockBytes;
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
        const bool nopack = std::getenv("CHONK_NOPACK") != nullptr;
        tp.pack = !nopack && (packs_q8(name, t.type, geo) ||
                              (packs_mxfp4(name, t.type, geo) && mxfp4_split_ok(t, sp, ncard)));
        if (sp.split == Split::COPY) {
            // the whole tensor, one slice a card; a packed one is the 36-byte-per-block image of it, 32-byte aligned
            for (int c = 0; c < ncard; ++c) {
                const Slice s{c, 0, t.ne[1], 0, t.ne[0]};
                tp.slices.push_back(s);
                if (tp.pack) {
                    p.bytes[(size_t) c] = (p.bytes[(size_t) c] + 31) & ~(size_t) 31;
                    p.bytes[(size_t) c] += packed_bytes(t, s, Split::ROWS);
                } else {
                    p.bytes[(size_t) c] += t.nbytes;
                }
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
            size_t& bytes = p.bytes[(size_t) c];
            // a packed slice starts on a 32-byte boundary (its qs plane's uint4 loads); the loader pads the same way
            const size_t share = (size_t) std::llround((double) t.nbytes * (double) (hi - lo) / (double) sp.units);
            if (sp.split == Split::ROWS) {
                for (int seg = 0; seg < sp.segments; ++seg) {
                    const Slice s{c, (int64_t) seg * sp.units * sp.unit + lo * sp.unit, (hi - lo) * sp.unit, 0, t.ne[0]};
                    tp.slices.push_back(s);
                    if (tp.pack) {
                        bytes = (bytes + 31) & ~(size_t) 31;
                        bytes += packed_bytes(t, s, sp.split);
                    }
                }
                if (!tp.pack) bytes += share;
            } else {
                const Slice s{c, 0, t.ne[1], lo * sp.unit, (hi - lo) * sp.unit};
                tp.slices.push_back(s);
                if (tp.pack) {
                    bytes = (bytes + 31) & ~(size_t) 31;
                    bytes += packed_bytes(t, s, sp.split);
                } else {
                    bytes += share;
                }
            }
        }
        p.tensors.push_back(std::move(tp));
    }
    return p;
}

}  // namespace fnx::chonk
