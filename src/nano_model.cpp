#include "nano_model.hpp"

#include <cstring>
#include <stdexcept>

namespace fnx::nano {

namespace {

const std::string P = "nemochonk.";

// the types a role takes: the routed experts as Mistral shipped them; norms, biases and the stream weights in f32;
// the matrices in Q8_0 or a 16-bit or f32 copy of the checkpoint (Unsloth's UD-Q4_K_XL: Q8_0; ggml-org's MXFP4:
// BF16; both keep the indexer's head weights f32)
enum class Ty : uint8_t { F32, SMALL, DENSE, MXFP4 };
bool type_ok(Ty want, uint32_t t) {
    switch (want) {
        case Ty::F32: return t == T_F32;
        case Ty::SMALL: return t == T_F32 || t == T_F16;
        case Ty::DENSE: return t == T_Q8_0 || t == T_F16 || t == T_BF16 || t == T_F32;
        case Ty::MXFP4: return t == T_MXFP4;
    }
    return false;
}
const char* ty_name(Ty t) {
    switch (t) {
        case Ty::F32: return "F32";
        case Ty::SMALL: return "F32 or F16";
        case Ty::DENSE: return "Q8_0, F16, BF16 or F32";
        case Ty::MXFP4: return "MXFP4";
    }
    return "?";
}

// how a tensor divides over the cards, for the bytes each holds
enum class Share : uint8_t { COPY, HOST, GDP, QHEAD, FFE_W, FFD_W, VOCAB };

struct Want {
    Ty ty;
    int64_t ne[4];
    Share share;
    bool draft;   // the draft block's (counted apart from the trunk's bytes)
    bool ragged = false;   // routed experts with per-expert widths (card_bytes counted separately)
};

struct Contract {
    std::map<std::string, Want> w;
    void add(const std::string& name, Ty ty, std::initializer_list<int64_t> ne, Share sh, bool draft = false) {
        Want x{ty, {1, 1, 1, 1}, sh, draft};
        int d = 0;
        for (int64_t v : ne) x.ne[d++] = v;
        w[name] = x;
    }
};

std::string shape(const int64_t (&ne)[4]) {
    int n = 4;
    while (n > 1 && ne[n - 1] == 1) --n;
    std::string s = "[";
    for (int d = 0; d < n; ++d) s += (d ? ", " : "") + std::to_string(ne[d]);
    return s + "]";
}

struct Errs {
    std::vector<std::string> v;
    void add(std::string s) { v.push_back(std::move(s)); }
};

// an integer key that must equal want
void key_is(const Layout& L, const std::string& key, int64_t want, const char* what, Errs& e) {
    auto it = L.ints.find(key);
    if (it == L.ints.end())
        e.add(key + ": missing (want the integer " + std::to_string(want) + ", " + what + ")");
    else if (it->second != want)
        e.add(key + " = " + std::to_string(it->second) + ", want " + std::to_string(want) + " (" + what + ")");
}

double positive_float(const Layout& L, const std::string& key, Errs& e) {
    auto it = L.floats.find(key);
    if (it == L.floats.end()) {
        e.add(key + ": missing (a positive float)");
        return 0;
    }
    if (!(it->second > 0)) e.add(key + " = " + std::to_string(it->second) + ", want a positive float");
    return it->second;
}

// a per-block integer: an array of n, or one integer for every block (llama.cpp's get_key_or_arr)
std::vector<int64_t> per_block(const Layout& L, const std::string& key, int n, Errs& e) {
    if (auto a = L.arrays.find(key); a != L.arrays.end()) {
        if ((int) a->second.size() != n) {
            e.add(key + ": " + std::to_string(a->second.size()) + " values, want one a block (" + std::to_string(n) + ")");
            return std::vector<int64_t>((size_t) n, -1);
        }
        return a->second;
    }
    if (auto i = L.ints.find(key); i != L.ints.end()) return std::vector<int64_t>((size_t) n, i->second);
    e.add(key + ": missing (one integer a block)");
    return std::vector<int64_t>((size_t) n, -1);
}

// every nemochonk.* key the files carry and the engine reads (or, rope.freq_base, knows it may ignore: the model has no
// rope, and llama.cpp's graph applies none). Any other is refused by name: llama.cpp's graph branches on its keys
// (ssm.decay_min clamps the decay, router_bias_space moves the bias), so a key the engine does not read may be a
// change to the model's math it would not make
const char* const KNOWN_KEYS[] = {
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.layer_norm_epsilon", "attention.layer_norm_rms_epsilon", "attention.indexer.head_count",
    "attention.indexer.key_length", "attention.indexer.top_k", "block_count", "context_length", "embedding_length",
    "expert_count", "expert_feed_forward_length", "expert_gating_func", "expert_shared_count", "expert_used_count",
    "expert_weights_norm", "expert_weights_scale", "feed_forward_length", "hyper_connection.count", "moe_latent_size",
    "nextn_predict_layers", "rope.freq_base", "router_bias_space", "ssm.conv_kernel", "ssm.group_count",
    "ssm.inner_size", "ssm.state_size", "ssm.time_step_rank", "vocab_size",
};

    // the keys every file of the model carries alike, with the engine's values
    void model_keys(const Layout& L, Errs& e) {
        for (const std::string& k : L.keys) {
            if (k.compare(0, P.size(), P) != 0) continue;
            bool known = false;
            for (const char* n : KNOWN_KEYS) known = known || k == P + n;
            // per-expert ragged widths for a pruned model: nemochonk.ragged_ff.<layer>
            if (!known && k.rfind(P + "ragged_ff.", 0) == 0) known = true;
            if (!known) e.add(k + ": a key the engine does not read (it may change the model's math)");
        }
    auto a = L.strs.find("general.architecture");
    if (a == L.strs.end() || a->second != "nemochonk")
        e.add("general.architecture is " + (a == L.strs.end() ? std::string("missing") : "'" + a->second + "'") +
              ", want 'nemochonk'");
    key_is(L, P + "embedding_length", N, "the residual's width", e);
    key_is(L, P + "attention.head_count", NQH, "query heads", e);
    key_is(L, P + "attention.key_length", HD, "the attention head's width", e);
    key_is(L, P + "attention.value_length", HD, "the attention head's width", e);
    key_is(L, P + "expert_count", NEXP, "routed experts", e);
    key_is(L, P + "expert_used_count", TOPK, "experts a token", e);
    key_is(L, P + "expert_shared_count", 1, "shared experts", e);
    key_is(L, P + "moe_latent_size", LAT, "the experts' latent width", e);
    key_is(L, P + "expert_gating_func", 2, "sigmoid scores", e);
    key_is(L, P + "expert_weights_norm", 1, "the chosen experts' weights normalized", e);
    key_is(L, P + "attention.indexer.head_count", IDX_H, "indexer heads", e);
    key_is(L, P + "attention.indexer.key_length", IDX_D, "the indexer's key width", e);
    key_is(L, P + "attention.indexer.top_k", IDX_TOP, "positions the indexer keeps", e);
    key_is(L, P + "ssm.conv_kernel", GCONV, "the GDP conv's taps", e);
    key_is(L, P + "ssm.group_count", GH, "GDP heads", e);
    key_is(L, P + "ssm.state_size", GK, "the GDP key width", e);
    key_is(L, P + "ssm.time_step_rank", GH, "a decay a GDP head", e);
    key_is(L, P + "ssm.inner_size", GH * GV, "the GDP value width over its heads", e);
    key_is(L, P + "hyper_connection.count", NSTREAM, "residual streams", e);
    if (L.ints.count(P + "vocab_size")) key_is(L, P + "vocab_size", VOCAB, "the vocabulary", e);
    auto b = L.strs.find(P + "router_bias_space");
    if (b == L.strs.end() || b->second != "score")
        e.add(P + "router_bias_space is " + (b == L.strs.end() ? std::string("missing") : "'" + b->second + "'") +
              ", want 'score' (the bias added to the sigmoid scores; the engine has no logit-space router)");
    // llama.cpp clamps the GDP decay when the file names a lower bound; Mistral's config has none, nor the engine
    if (L.floats.count(P + "ssm.decay_min") || L.ints.count(P + "ssm.decay_min"))
        e.add(P + "ssm.decay_min is set: the engine has no clamp on the GDP decay");
}

void mixer_tensors(Contract& c, const std::string& b, Mixer m, bool draft) {
    if (m == Mixer::GDP) {
        c.add(b + "attn_q.weight", Ty::DENSE, {N, GH * GK}, Share::GDP);
        c.add(b + "attn_k.weight", Ty::DENSE, {N, GR * GH * GK}, Share::GDP);
        c.add(b + "attn_v.weight", Ty::DENSE, {N, GR * GH * GV}, Share::GDP);
        c.add(b + "attn_gate.weight", Ty::DENSE, {N, GH * GV}, Share::GDP);
        c.add(b + "attn_output.weight", Ty::DENSE, {GH * GV, N}, Share::GDP);
        c.add(b + "ssm_conv1d.weight", Ty::F32, {GCONV, GCH}, Share::GDP);
        c.add(b + "ssm_alpha.weight", Ty::DENSE, {N, GH}, Share::GDP);
        c.add(b + "ssm_beta.weight", Ty::DENSE, {N, GH * GR}, Share::GDP);
        c.add(b + "ssm_a.weight", Ty::F32, {GH}, Share::GDP);
        c.add(b + "ssm_dt.bias", Ty::F32, {GH}, Share::GDP);
        c.add(b + "ssm_norm.weight", Ty::F32, {GH * GV}, Share::COPY);
        return;
    }
    c.add(b + "attn_q.weight", Ty::DENSE, {N, NQH * HD}, Share::COPY, draft);
    c.add(b + "attn_k.weight", Ty::DENSE, {N, HD}, Share::COPY, draft);
    c.add(b + "attn_v.weight", Ty::DENSE, {N, HD}, Share::COPY, draft);
    c.add(b + "attn_output.weight", Ty::DENSE, {NQH * HD, N}, Share::QHEAD, draft);
    c.add(b + "indexer.attn_k.weight", Ty::DENSE, {N, IDX_D}, Share::COPY, draft);
    c.add(b + "indexer.attn_q_b.weight", Ty::DENSE, {N, IDX_H * IDX_D}, Share::COPY, draft);
    c.add(b + "indexer.proj.weight", Ty::DENSE, {N, IDX_H}, Share::COPY, draft);
    c.add(b + "indexer.k_norm.weight", Ty::F32, {IDX_D}, Share::COPY, draft);
    c.add(b + "indexer.k_norm.bias", Ty::F32, {IDX_D}, Share::COPY, draft);
    c.add(b + "indexer.q_norm.weight", Ty::F32, {N}, Share::COPY, draft);
    c.add(b + "indexer.q_norm.bias", Ty::F32, {N}, Share::COPY, draft);
}

void moe_tensors(Contract& c, const std::string& b, bool draft) {
    // required in the draft block too: llama.cpp falls back to the ffn_norm read when a draft GGUF lacks it, which the
    // engine does not (both files people download carry it)
    c.add(b + "ffn_pre_exp_norm.weight", Ty::F32, {N}, Share::COPY, draft);
    c.add(b + "ffn_gate_inp.weight", Ty::DENSE, {N, NEXP}, Share::COPY, draft);
    c.add(b + "exp_probs_b.bias", Ty::F32, {NEXP}, Share::COPY, draft);
    c.add(b + "ffn_latent_down.weight", Ty::DENSE, {N, LAT}, Share::COPY, draft);
    c.add(b + "ffn_latent_up.weight", Ty::DENSE, {LAT, N}, Share::COPY, draft);
    c.add(b + "ffn_routed_norm.weight", Ty::F32, {LAT}, Share::COPY, draft);
    c.add(b + "ffn_up_exps.weight", Ty::MXFP4, {LAT, FFE, NEXP}, Share::FFE_W, draft);
    c.add(b + "ffn_down_exps.weight", Ty::MXFP4, {FFE, LAT, NEXP}, Share::FFE_W, draft);
    c.add(b + "ffn_up_shexp.weight", Ty::DENSE, {N, FFE}, Share::FFE_W, draft);
    c.add(b + "ffn_down_shexp.weight", Ty::DENSE, {FFE, N}, Share::FFE_W, draft);
}

void stream_tensors(Contract& c, const std::string& b, const char* part) {
    const std::string p = b + "hc_" + part + "_";
    c.add(p + "read.weight", Ty::F32, {NSTREAM}, Share::COPY);
    c.add(p + "write.weight", Ty::F32, {NSTREAM}, Share::COPY);
    c.add(p + "mix.weight", Ty::SMALL, {NSTREAM, NSTREAM}, Share::COPY);
}

void trunk_contract(Contract& c, const std::vector<Block>& blocks) {
    c.add("token_embd.weight", Ty::DENSE, {N, VOCAB}, Share::HOST);
    c.add("output.weight", Ty::DENSE, {N, VOCAB}, Share::VOCAB);
    c.add("output_norm.weight", Ty::F32, {N}, Share::COPY);
    c.add("hc_head_read.weight", Ty::F32, {NSTREAM}, Share::COPY);
    for (size_t i = 0; i < blocks.size(); ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        c.add(b + "attn_norm.weight", Ty::F32, {N}, Share::COPY);
        stream_tensors(c, b, "attn");
        mixer_tensors(c, b, blocks[i].mixer, false);
        if (blocks[i].ffn == Ffn::NONE) continue;
        c.add(b + "ffn_norm.weight", Ty::F32, {N}, Share::COPY);
        stream_tensors(c, b, "ffn");
        if (blocks[i].ffn == Ffn::DENSE) {
            c.add(b + "ffn_up.weight", Ty::DENSE, {N, FFD}, Share::FFD_W);
            c.add(b + "ffn_down.weight", Ty::DENSE, {FFD, N}, Share::FFD_W);
        } else {
            c.add(b + "hc_moe_read.weight", Ty::F32, {NSTREAM}, Share::COPY);
            moe_tensors(c, b, false);
        }
    }
}

// the draft block: MQA and MoE on one plain residual (no streams), fed [rms(embedding) | rms(trunk's last hidden)]
void draft_contract(Contract& c, int blk) {
    const std::string b = "blk." + std::to_string(blk) + ".";
    c.add(b + "attn_norm.weight", Ty::F32, {N}, Share::COPY, true);
    c.add(b + "ffn_norm.weight", Ty::F32, {N}, Share::COPY, true);
    c.add(b + "nextn.eh_proj.weight", Ty::DENSE, {2 * N, N}, Share::COPY, true);
    c.add(b + "nextn.enorm.weight", Ty::F32, {N}, Share::COPY, true);
    c.add(b + "nextn.hnorm.weight", Ty::F32, {N}, Share::COPY, true);
    c.add(b + "nextn.shared_head_norm.weight", Ty::F32, {N}, Share::COPY, true);
    mixer_tensors(c, b, Mixer::MQA, true);
    moe_tensors(c, b, true);
}

void hold_to(const Layout& L, const Contract& c, const std::string& file, Errs& e) {
    for (const auto& [name, want] : c.w) {
        auto it = L.tensors.find(name);
        if (it == L.tensors.end()) {
            e.add(file + ": no tensor " + name + " (" + ty_name(want.ty) + " " + shape(want.ne) + ")");
            continue;
        }
        const TensorDesc& t = it->second;
        if (!type_ok(want.ty, t.type))
            e.add(file + ": " + name + " is " + type_name(t.type) + ", want " + ty_name(want.ty));
        bool same = true;
        for (int d = 0; d < 4; ++d) same = same && t.ne[d] == want.ne[d];
        if (!same) e.add(file + ": " + name + " is " + shape(t.ne) + ", want " + shape(want.ne));
    }
    for (const auto& [name, t] : L.tensors)
        if (!c.w.count(name)) e.add(file + ": tensor " + name + " (" + type_name(t.type) + " " + shape(t.ne) + ") is not one the engine knows");
}

size_t nbytes(const TensorDesc& t) {
    const TypeInfo ti = type_info(t.type);
    return (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] / ti.block) * (size_t) ti.bytes;
}

// a tensor's bytes on card s: its whole for a copy, its fraction of the split otherwise (the split dimension's units
// are whole rows or 32-value blocks, so a fraction of the bytes is the card's bytes to within a row)
size_t card_bytes(const TensorDesc& t, Share sh, const CardSplit& s) {
    const size_t b = nbytes(t);
    switch (sh) {
        case Share::COPY: return b;
        case Share::HOST: return 0;
        case Share::GDP: return b / GH * (size_t) (s.gh1 - s.gh0);
        case Share::QHEAD: return b / NQH * (size_t) (s.q1 - s.q0);
        case Share::FFE_W: return b / (FFE / 32) * (size_t) ((s.fe1 - s.fe0) / 32);
        case Share::FFD_W: return b / (FFD / 32) * (size_t) ((s.fd1 - s.fd0) / 32);
        case Share::VOCAB: return b / VOCAB * (size_t) (s.v1 - s.v0);
    }
    return b;
}

[[noreturn]] void fail(const Errs& e) {
    std::string m = "nano: the GGUF is not the Nano the engine is written for (" + std::to_string(e.v.size()) + " problem" +
                    (e.v.size() == 1 ? "" : "s") + "):";
    const size_t shown = e.v.size() < 40 ? e.v.size() : 40;
    for (size_t i = 0; i < shown; ++i) m += "\n  " + e.v[i];
    if (shown < e.v.size()) m += "\n  ... and " + std::to_string(e.v.size() - shown) + " more";
    throw std::runtime_error(m);
}

}  // namespace

Layout layout_of(const Gguf& g) {
    Layout L;
    L.keys = g.all_keys();
    L.ints = g.int_keys();
    L.floats = g.float_keys();
    L.strs = g.str_keys();
    L.arrays = g.int_array_keys();
    for (const auto& [name, t] : g.tensors()) {
        TensorDesc d;
        d.type = t.type;
        for (int k = 0; k < 4; ++k) d.ne[k] = t.ne[k];
        L.tensors[name] = d;
    }
    return L;
}

std::string Plan::pattern() const {
    std::string s;
    for (const Block& b : blocks) {
        s += b.mixer == Mixer::GDP ? 'G' : 'A';
        s += b.ffn == Ffn::NONE ? '.' : b.ffn == Ffn::DENSE ? '-' : 'E';
    }
    return s;
}

Plan plan(const Layout& main, const Layout* draft_file, int ncard) {
    Errs e;
    Plan p;
    if (!ncard_ok(ncard))
        e.add("FNX_NCARD=" + std::to_string(ncard) + ": Nano splits over 2, 3, 4, 6 or 8 cards");
    model_keys(main, e);
    p.eps_rms = (float) positive_float(main, P + "attention.layer_norm_rms_epsilon", e);
    p.eps_ln = (float) positive_float(main, P + "attention.layer_norm_epsilon", e);
    p.expert_scale = (float) positive_float(main, P + "expert_weights_scale", e);
    if (auto c = main.ints.find(P + "context_length"); c == main.ints.end() || c->second < 1 || c->second > (1 << 30))
        e.add(P + "context_length: missing, or not in 1 to 2^30");
    else
        p.ctx_train = (int) c->second;

    // the counts range-checked as the file's int64 before any narrowing; a missing nextn_predict_layers is no draft
    // block, as llama.cpp reads it (Unsloth's main GGUF has none: its draft block is a file of its own)
    int nextn = 0;
    if (auto it = main.ints.find(P + "nextn_predict_layers"); it != main.ints.end()) {
        if (it->second != 0 && it->second != 1)
            e.add(P + "nextn_predict_layers = " + std::to_string(it->second) + ", want 0 or 1");
        else
            nextn = (int) it->second;
    }
    int nb = -1, trunk = -1;
    if (auto it = main.ints.find(P + "block_count"); it == main.ints.end()) {
        e.add(P + "block_count: missing");
    } else if (it->second - nextn < 1 || it->second - nextn > 64) {
        e.add(P + "block_count = " + std::to_string(it->second) + ": the engine takes 1 to 64 trunk blocks");
    } else {
        nb = (int) it->second;
        trunk = nb - nextn;
    }
    if (!e.v.empty()) fail(e);

    const auto kv = per_block(main, P + "attention.head_count_kv", nb, e);
    const auto ff = per_block(main, P + "feed_forward_length", nb, e);
    const auto ffe = per_block(main, P + "expert_feed_forward_length", nb, e);
    std::vector<Block> all((size_t) nb);
    for (int i = 0; i < nb; ++i) {
        const std::string at = "block " + std::to_string(i) + ": ";
        if (kv[i] != 0 && kv[i] != 1) e.add(at + "head_count_kv " + std::to_string(kv[i]) + ", want 0 (GDP) or 1 (MQA)");
        if (ff[i] != 0 && ff[i] != FFD) e.add(at + "feed_forward_length " + std::to_string(ff[i]) + ", want 0 or " + std::to_string(FFD));
        if (ffe[i] != 0 && ffe[i] != FFE)
            e.add(at + "expert_feed_forward_length " + std::to_string(ffe[i]) + ", want 0 or " + std::to_string(FFE));
        if (ff[i] && ffe[i]) e.add(at + "both a dense FFN and experts");
        all[(size_t) i] = {kv[i] == 1 ? Mixer::MQA : Mixer::GDP, ffe[i] ? Ffn::MOE : ff[i] ? Ffn::DENSE : Ffn::NONE};
        const std::string rk = P + "ragged_ff." + std::to_string(i);
        if (auto ra = main.arrays.find(rk); ra != main.arrays.end()) {
            if (ffe[i] != FFE) {
                e.add(at + rk + " given, but the block has no routed experts");
            } else if ((int) ra->second.size() != NEXP) {
                e.add(at + rk + " has " + std::to_string(ra->second.size()) + " values, want " + std::to_string(NEXP));
            } else {
                std::vector<int> widths;
                widths.reserve((size_t) NEXP);
                bool any = false;
                for (int64_t v : ra->second) {
                    if (v <= 0 || v > FFE || v % (32 * ncard) != 0) {
                        e.add(at + rk + ": width " + std::to_string(v) + " is not a positive multiple of " +
                              std::to_string(32 * ncard) + " up to " + std::to_string(FFE));
                        continue;
                    }
                    widths.push_back((int) v);
                    any = any || v != FFE;
                }
                if ((int) widths.size() == NEXP && any) {
                    all[(size_t) i].ragged = true;
                    all[(size_t) i].expert_ff = std::move(widths);
                }
            }
        }
    }
    if (nextn == 1 && (all[(size_t) trunk].mixer != Mixer::MQA || all[(size_t) trunk].ffn != Ffn::MOE))
        e.add("block " + std::to_string(trunk) + " (the draft block): want MQA and experts");
    p.blocks.assign(all.begin(), all.begin() + trunk);
    p.draft_block = trunk;

    Contract c;
    trunk_contract(c, p.blocks);
    for (size_t i = 0; i < p.blocks.size(); ++i) {
        const Block& blk = p.blocks[i];
        if (!blk.ragged) continue;
        p.ragged = true;
        long long sum_ff = 0;
        for (int v : blk.expert_ff) sum_ff += v;
        const std::string b = "blk." + std::to_string(i) + ".";
        Want& up = c.w.at(b + "ffn_up_exps.weight");
        up.ragged = true;
        up.ne[0] = LAT; up.ne[1] = sum_ff; up.ne[2] = 1; up.ne[3] = 1;
        Want& dn = c.w.at(b + "ffn_down_exps.weight");
        dn.ragged = true;
        dn.ne[0] = 32; dn.ne[1] = (int64_t) (LAT / 32) * sum_ff; dn.ne[2] = 1; dn.ne[3] = 1;
    }
    if (nextn == 1) {
        if (draft_file) e.add("the main GGUF carries a draft block (nextn_predict_layers 1) and a draft GGUF was given too");
        draft_contract(c, trunk);
        p.draft = Draft::MAIN;
    }
    hold_to(main, c, "main GGUF", e);

    if (draft_file) {
        // the draft file: the same model's keys, its blocks the main's and one more, and that block's tensors with
        // the output head and embeddings it runs with (checked alike here; bin/nano_probe checks their bytes match
        // the main GGUF's)
        p.draft = Draft::FILE;
        const Layout& D = *draft_file;
        Errs de;
        model_keys(D, de);
        key_is(D, P + "nextn_predict_layers", 1, "one draft block", de);
        key_is(D, P + "block_count", trunk + 1, "the main GGUF's blocks and the draft block", de);
        if (de.v.empty()) {
            for (const char* k : {"attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"}) {
                const auto d = per_block(D, P + k, trunk + 1, de);
                const auto m = per_block(main, P + k, nb, de);
                for (int i = 0; i < trunk && i < (int) d.size() && i < (int) m.size(); ++i)
                    if (d[(size_t) i] != m[(size_t) i]) {
                        de.add(P + k + ": block " + std::to_string(i) + " differs from the main GGUF's");
                        break;
                    }
                if ((int) d.size() == trunk + 1 && std::string(k) == "attention.head_count_kv" && d[(size_t) trunk] != 1)
                    de.add("the draft block: want MQA");
                if ((int) d.size() == trunk + 1 && std::string(k) == "expert_feed_forward_length" && d[(size_t) trunk] != FFE)
                    de.add("the draft block: want experts");
            }
            for (const char* k : {"attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon", "expert_weights_scale"}) {
                auto a = main.floats.find(P + k), b = D.floats.find(P + k);
                if (a != main.floats.end() && (b == D.floats.end() || b->second != a->second))
                    de.add(P + k + ": differs from the main GGUF's");
            }
        }
        Contract dc;
        draft_contract(dc, trunk);
        for (const char* t : {"output.weight", "token_embd.weight"}) {
            auto m = main.tensors.find(t);
            if (m == main.tensors.end()) continue;
            dc.w[t] = {Ty::DENSE, {N, VOCAB, 1, 1}, Share::HOST, true};
            auto d = D.tensors.find(t);
            if (d != D.tensors.end() && d->second.type != m->second.type)
                de.add(std::string(t) + " is " + type_name(d->second.type) + ", the main GGUF's " + type_name(m->second.type));
        }
        hold_to(D, dc, "draft GGUF", de);
        for (auto& s : de.v) e.add("draft GGUF: " + s);
        for (const auto& [name, want] : dc.w)
            if (want.share != Share::HOST) c.w[name] = want;
    }
    if (!e.v.empty()) fail(e);

    // the split and what each card holds
    for (int s = 0; s < ncard; ++s) {
        CardSplit cs;
        cs.gh0 = run_lo(GH, ncard, s), cs.gh1 = run_lo(GH, ncard, s + 1);
        cs.q0 = run_lo(NQH, ncard, s), cs.q1 = run_lo(NQH, ncard, s + 1);
        cs.fe0 = 32 * run_lo(FFE / 32, ncard, s), cs.fe1 = 32 * run_lo(FFE / 32, ncard, s + 1);
        cs.fd0 = 32 * run_lo(FFD / 32, ncard, s), cs.fd1 = 32 * run_lo(FFD / 32, ncard, s + 1);
        const int vs = (VOCAB + ncard - 1) / ncard;
        cs.v0 = vs * s, cs.v1 = vs * (s + 1) < VOCAB ? vs * (s + 1) : VOCAB;
        p.cards.push_back(cs);
    }
    for (const auto& [name, want] : c.w) {
        const Layout& from = (p.draft == Draft::FILE && want.draft) ? *draft_file : main;
        auto it = from.tensors.find(name);
        if (it == from.tensors.end()) continue;
        if (want.share == Share::COPY && !want.draft) p.copied_bytes += nbytes(it->second);
        if (want.draft) {
            p.draft_bytes += card_bytes(it->second, want.share, p.cards[0]);
            continue;
        }
        if (want.ragged) continue;
        for (CardSplit& cs : p.cards) cs.bytes += card_bytes(it->second, want.share, cs);
    }
    // ragged expert tensors are flattened concatenations; each card holds an equal slice of every expert
    for (size_t i = 0; i < p.blocks.size(); ++i) {
        const Block& blk = p.blocks[i];
        if (!blk.ragged) continue;
        long long sum_ff = 0;
        for (int v : blk.expert_ff) sum_ff += v;
        const size_t total = (size_t) sum_ff * (size_t) (LAT / 32) * 17 * 2;
        const size_t per = total / (size_t) ncard;
        for (CardSplit& cs : p.cards) cs.bytes += per;
    }
    return p;
}

}  // namespace fnx::nano
