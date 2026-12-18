#include "chonk_model.hpp"

#include <cmath>
#include <cctype>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fnx::chonk {
namespace {

[[noreturn]] void bad(const std::string& s) { throw std::runtime_error("nemochonk: " + s); }

std::vector<int> ints(const Gguf& g, const char* key) {
    const std::vector<int64_t> v = g.ia(key);
    std::vector<int> r;
    r.reserve(v.size());
    for (int64_t x : v) r.push_back((int) x);
    return r;
}

void expect(int have, int want, const char* what) {
    if (have != want) bad(std::string(what) + " is " + std::to_string(have) + ", this engine implements " + std::to_string(want));
}

void expect_close(double have, double want, const char* what) {
    if (std::fabs(have - want) > 1e-4) bad(std::string(what) + " is " + std::to_string(have) + ", this engine implements " + std::to_string(want));
}

bool one_of(uint32_t t, std::initializer_list<uint32_t> set) {
    for (uint32_t x : set)
        if (t == x) return true;
    return false;
}

std::string type_list(std::initializer_list<uint32_t> set) {
    std::string s;
    for (uint32_t t : set) s += (s.empty() ? "" : " or ") + type_name(t);
    return s;
}

struct Checker {
    const Gguf& g;
    const Geometry& geo;
    std::vector<size_t>* layer_bytes;
    std::set<std::string> seen;
    size_t bytes = 0;
    int n = 0, mx = 0;

    const Tensor& get(const std::string& name, std::initializer_list<uint32_t> types, int64_t a, int64_t b = -1, int64_t c = -1) {
        const Tensor* t = g.find(name);
        if (!t) bad("missing tensor " + name);
        if (!one_of(t->type, types))
            bad("tensor " + name + " is " + type_name(t->type) + ", expected " + type_list(types));
        // writers store trailing singleton dimensions as real ones (this GGUF's embeddings are 4-D); compare all four
        const int64_t want[4] = {a, b >= 0 ? b : 1, c >= 0 ? c : 1, 1};
        for (int i = 0; i < 4; ++i)
            if (t->ne[i] != want[i])
                bad("tensor " + name + " dimension " + std::to_string(i) + " is " + std::to_string((long long) t->ne[i]) +
                    ", expected " + std::to_string((long long) want[i]));
        bytes += t->nbytes;
        ++n;
        mx += t->type == T_MXFP4;
        if (layer_bytes && name.rfind("blk.", 0) == 0) {
            size_t p = 4;
            int l = 0;
            while (p < name.size() && std::isdigit((unsigned char) name[p])) l = l * 10 + (name[p++] - '0');
            if (p < name.size() && name[p] == '.' && l >= 0 && l < geo.n_layer) (*layer_bytes)[(size_t) l] += t->nbytes;
        }
        seen.insert(name);
        return *t;
    }
    const Tensor& linear(const std::string& name, int64_t a, int64_t b = -1, int64_t c = -1) {
        return get(name, {T_Q8_0, T_Q4_K, T_Q6_K}, a, b, c);
    }
    const Tensor& expert(const std::string& name, int64_t a, int64_t b, int64_t c) {
        return get(name, {T_MXFP4, T_Q4_K, T_Q6_K}, a, b, c);
    }
    const Tensor& norm(const std::string& name, int64_t a) { return get(name, {T_F32}, a); }
};

}  // namespace

Geometry read_geometry(const Gguf& g) {
    Geometry x;
    const std::string arch = g.s("general.architecture");
    if (arch != "nemochonk") bad("general.architecture is '" + arch + "', not nemochonk");

    x.n_layer = (int) g.i("nemochonk.block_count");
    x.n_embd = (int) g.i("nemochonk.embedding_length");
    x.n_head = (int) g.i("nemochonk.attention.head_count");
    x.n_key = (int) g.i("nemochonk.attention.key_length");
    x.n_value = (int) g.i("nemochonk.attention.value_length");
    x.n_exp = (int) g.i("nemochonk.expert_count");
    x.n_topk = (int) g.i("nemochonk.expert_used_count");
    x.n_shared = (int) g.i("nemochonk.expert_shared_count");
    x.n_ff_exp = 4096;   // the per-layer array is checked below
    x.n_latent = (int) g.i("nemochonk.moe_latent_size");
    x.n_idx_heads = (int) g.i("nemochonk.attention.indexer.head_count");
    x.n_idx_key = (int) g.i("nemochonk.attention.indexer.key_length");
    x.n_idx_topk = (int) g.i("nemochonk.attention.indexer.top_k");
    x.n_ssm_groups = (int) g.i("nemochonk.ssm.group_count");
    x.n_ssm_state = (int) g.i("nemochonk.ssm.state_size");
    x.n_ssm_inner = (int) g.i("nemochonk.ssm.inner_size");
    x.n_ssm_conv = (int) g.i("nemochonk.ssm.conv_kernel");
    x.n_hc = (int) g.i("nemochonk.hyper_connection.count");
    x.n_vocab = (int) g.i("nemochonk.vocab_size");
    x.ctx_train = (int) g.i("nemochonk.context_length");
    x.eps = (float) g.f("nemochonk.attention.layer_norm_rms_epsilon");
    x.eps_moe = (float) g.f("nemochonk.attention.layer_norm_epsilon");
    x.rope_base = (float) g.f("nemochonk.rope.freq_base");
    x.exp_scale = (float) g.f("nemochonk.expert_weights_scale");
    x.exp_norm = g.i("nemochonk.expert_weights_norm") != 0;
    x.gating = (int) g.i("nemochonk.expert_gating_func");
    x.gating_space = g.s("nemochonk.router_bias_space");

    x.kv_heads = ints(g, "nemochonk.attention.head_count_kv");
    x.ff_dense = ints(g, "nemochonk.feed_forward_length");
    x.ff_exp = ints(g, "nemochonk.expert_feed_forward_length");
    if ((int) x.kv_heads.size() != x.n_layer) bad("attention.head_count_kv has " + std::to_string(x.kv_heads.size()) + " entries, block_count is " + std::to_string(x.n_layer));
    if ((int) x.ff_dense.size() != x.n_layer) bad("feed_forward_length has " + std::to_string(x.ff_dense.size()) + " entries, block_count is " + std::to_string(x.n_layer));
    if ((int) x.ff_exp.size() != x.n_layer) bad("expert_feed_forward_length has " + std::to_string(x.ff_exp.size()) + " entries, block_count is " + std::to_string(x.n_layer));

    // the one geometry the kernels are written for: a different variant is refused here, by name
    expect(x.n_layer, 40, "block_count");
    expect(x.n_embd, 3072, "embedding_length");
    expect(x.n_head, 16, "attention.head_count");
    expect(x.n_key, 256, "attention.key_length");
    expect(x.n_value, 256, "attention.value_length");
    expect(x.n_exp, 512, "expert_count");
    expect(x.n_topk, 10, "expert_used_count");
    expect(x.n_shared, 1, "expert_shared_count");
    expect(x.n_latent, 768, "moe_latent_size");
    expect(x.n_idx_heads, 4, "attention.indexer.head_count");
    expect(x.n_idx_key, 128, "attention.indexer.key_length");
    expect(x.n_idx_topk, 2048, "attention.indexer.top_k");
    expect(x.n_ssm_groups, 24, "ssm.group_count");
    expect(x.n_ssm_state, 128, "ssm.state_size");
    expect(x.n_ssm_inner, 1536, "ssm.inner_size");
    expect(x.n_ssm_conv, 4, "ssm.conv_kernel");
    expect(x.n_hc, 3, "hyper_connection.count");
    expect(x.n_vocab, 262144, "vocab_size");
    expect(x.ctx_train, 1048576, "context_length");
    expect(x.gating, 2, "expert_gating_func");
    if (x.gating_space != "score") bad("router_bias_space is '" + x.gating_space + "', not score");
    if (!x.exp_norm) bad("expert_weights_norm is false, this engine implements normalized routed weights");
    expect_close(x.eps, 1e-5, "attention.layer_norm_rms_epsilon");
    expect_close(x.eps_moe, 1e-6, "attention.layer_norm_epsilon");
    expect_close(x.rope_base, 10000.0, "rope.freq_base");
    expect_close(x.exp_scale, 3.16, "expert_weights_scale");

    x.kinds.assign((size_t) x.n_layer, 0);
    for (int l = 0; l < x.n_layer; ++l) {
        const int kv = x.kv_heads[(size_t) l], fd = x.ff_dense[(size_t) l], fe = x.ff_exp[(size_t) l];
        if (kv != 0 && kv != 1) bad("layer " + std::to_string(l) + ": head_count_kv is " + std::to_string(kv) + ", this engine implements 0 or 1");
        if (fd != 0 && fd != 12288) bad("layer " + std::to_string(l) + ": feed_forward_length is " + std::to_string(fd) + ", this engine implements 0 or 12288");
        if (fe != 0 && fe != 4096) bad("layer " + std::to_string(l) + ": expert_feed_forward_length is " + std::to_string(fe) + ", this engine implements 0 or 4096");
        uint8_t k = 0;
        if (fd) k |= DENSE;
        if (fe) k |= MOE;
        if (kv) k |= ATTN;
        if ((k & DENSE) && (k & (MOE | ATTN))) bad("layer " + std::to_string(l) + ": dense FF with experts or attention");
        if ((k & ATTN) && !(k & MOE)) bad("layer " + std::to_string(l) + ": attention without experts");
        x.kinds[(size_t) l] = k;
        x.n_dense += !!(k & DENSE);
        x.n_moe += !!(k & MOE);
        x.n_attn += !!(k & ATTN);
        x.n_mixer += k == 0;
    }
    expect(x.n_dense, 4, "dense layers");
    expect(x.n_moe, 28, "MoE layers");
    expect(x.n_attn, 8, "attention layers");
    expect(x.n_mixer, 8, "mixer-only layers");
    return x;
}

size_t check_tensors(const Gguf& g, const Geometry& geo, std::vector<size_t>* layer_bytes) {
    Checker c{g, geo, layer_bytes};
    const int N = geo.n_embd, NH = geo.n_head, HD = geo.n_key, NVH = geo.n_ssm_inner;
    const int NF = geo.n_ff_exp, NLAT = geo.n_latent, NE = geo.n_exp;

    c.linear("token_embd.weight", N, geo.n_vocab);
    c.linear("output.weight", N, geo.n_vocab);
    c.norm("output_norm.weight", N);
    c.get("hc_head_read.weight", {T_F32}, 3);

    for (int l = 0; l < geo.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint8_t k = geo.kinds[(size_t) l];
        c.norm(p + "attn_norm.weight", N);
        c.get(p + "hc_attn_read.weight", {T_F32}, 3);
        c.get(p + "hc_attn_write.weight", {T_F32}, 3);
        c.get(p + "hc_attn_mix.weight", {T_F16}, 3, 3);
        if (k & ATTN) {
            c.linear(p + "attn_q.weight", N, NH * HD);
            c.linear(p + "attn_k.weight", N, HD);
            c.linear(p + "attn_v.weight", N, HD);
            c.linear(p + "attn_output.weight", NH * HD, N);
            c.linear(p + "indexer.attn_q_b.weight", N, geo.n_idx_heads * geo.n_idx_key);
            c.linear(p + "indexer.attn_k.weight", N, geo.n_idx_key);
            c.linear(p + "indexer.proj.weight", N, geo.n_idx_heads);
            c.norm(p + "indexer.q_norm.weight", N);
            c.norm(p + "indexer.q_norm.bias", N);
            c.norm(p + "indexer.k_norm.weight", geo.n_idx_key);
            c.norm(p + "indexer.k_norm.bias", geo.n_idx_key);
        } else {
            c.linear(p + "attn_q.weight", N, N);
            c.linear(p + "attn_k.weight", N, 3LL * N);
            c.linear(p + "attn_v.weight", N, 3LL * NVH);
            c.linear(p + "attn_output.weight", NVH, N);
            c.linear(p + "attn_gate.weight", N, NVH);
            c.get(p + "ssm_conv1d.weight", {T_F32}, geo.n_ssm_conv, N + 3LL * (N + NVH));
            c.linear(p + "ssm_alpha.weight", N, geo.n_ssm_groups);
            c.linear(p + "ssm_beta.weight", N, 3LL * geo.n_ssm_groups);
            c.get(p + "ssm_a.weight", {T_F32}, geo.n_ssm_groups);
            c.get(p + "ssm_dt.bias", {T_F32}, geo.n_ssm_groups);
            c.get(p + "ssm_norm.weight", {T_F32}, NVH);
        }
        if (k & (DENSE | MOE)) {
            c.norm(p + "ffn_norm.weight", N);
            c.get(p + "hc_ffn_read.weight", {T_F32}, 3);
            c.get(p + "hc_ffn_write.weight", {T_F32}, 3);
            c.get(p + "hc_ffn_mix.weight", {T_F16}, 3, 3);
        }
        if (k & DENSE) {
            c.linear(p + "ffn_up.weight", N, geo.ff_dense[(size_t) l]);
            c.linear(p + "ffn_down.weight", geo.ff_dense[(size_t) l], N);
        }
        if (k & MOE) {
            c.get(p + "hc_moe_read.weight", {T_F32}, 3);
            c.norm(p + "ffn_pre_exp_norm.weight", N);
            c.get(p + "ffn_gate_inp.weight", {T_F32}, N, NE);
            c.get(p + "exp_probs_b.bias", {T_F32}, NE);
            c.linear(p + "ffn_latent_down.weight", N, NLAT);
            c.linear(p + "ffn_latent_up.weight", NLAT, N);
            c.norm(p + "ffn_routed_norm.weight", NLAT);
            c.expert(p + "ffn_up_exps.weight", NLAT, NF, NE);
            c.expert(p + "ffn_down_exps.weight", NF, NLAT, NE);
            c.linear(p + "ffn_up_shexp.weight", N, NF);
            c.linear(p + "ffn_down_shexp.weight", NF, N);
        }
    }

    for (const auto& [name, t] : g.tensors()) {
        (void) t;
        if (name.rfind("blk.", 0) == 0 && !c.seen.count(name)) bad("tensor " + name + " is not in the NemoChonk contract");
    }
    if (c.n != (int) g.tensors().size())
        bad("checked " + std::to_string(c.n) + " tensors, the file holds " + std::to_string(g.tensors().size()));
    return c.bytes;
}

std::vector<std::pair<int, int>> layer_ranges(const Geometry& geo, const std::vector<size_t>& layer_bytes, int ncard,
                                              const std::vector<int>& weights) {
    if (ncard < 1 || ncard > geo.n_layer) bad("cards: " + std::to_string(ncard) + ", the model has " + std::to_string(geo.n_layer) + " layers");
    if ((int) layer_bytes.size() != geo.n_layer) bad("layer_ranges: " + std::to_string(layer_bytes.size()) + " layer sizes for " + std::to_string(geo.n_layer) + " layers");
    if (!weights.empty() && (int) weights.size() != ncard) bad("layer_ranges: " + std::to_string(weights.size()) + " weights for " + std::to_string(ncard) + " cards");
    std::vector<size_t> cum((size_t) ncard + 1, 0);
    for (int c = 0; c < ncard; ++c) {
        const int w = weights.empty() ? 1 : weights[(size_t) c];
        if (w <= 0) bad("layer_ranges: card " + std::to_string(c) + " has weight " + std::to_string(w));
        cum[(size_t) c + 1] = cum[(size_t) c] + (size_t) w;
    }
    std::vector<size_t> pre((size_t) geo.n_layer + 1, 0);
    for (int l = 0; l < geo.n_layer; ++l) pre[(size_t) l + 1] = pre[(size_t) l] + layer_bytes[(size_t) l];
    std::vector<std::pair<int, int>> r;
    r.reserve((size_t) ncard);
    int s = 0;
    for (int c = 0; c < ncard; ++c) {
        int e = c + 1 == ncard ? geo.n_layer : s + 1;
        const size_t target = pre.back() * cum[(size_t) c + 1] / cum.back();
        // the boundary nearest the byte target: a layer is the granularity, so the first one past it is not the
        // closest split
        for (int j = s + 1; j <= geo.n_layer; ++j) {
            const size_t a = pre[(size_t) e] > target ? pre[(size_t) e] - target : target - pre[(size_t) e];
            const size_t b = pre[(size_t) j] > target ? pre[(size_t) j] - target : target - pre[(size_t) j];
            if (b < a) e = j;
        }
        if (e > geo.n_layer) e = geo.n_layer;
        if (e <= s) e = s + 1;
        r.emplace_back(s, e);
        s = e;
    }
    return r;
}

std::string describe(const Geometry& x) {
    std::ostringstream s;
    s << x.n_layer << " blocks, " << x.n_embd << " embd, " << x.n_vocab << " vocab, ctx " << x.ctx_train << "\n";
    s << "  layers: " << x.n_dense << " dense, " << x.n_moe << " MoE (" << x.n_attn << " with attention), " << x.n_mixer
      << " mixer-only\n";
    s << "  experts: " << x.n_exp << " top " << x.n_topk << " + " << x.n_shared << ", ff " << x.n_ff_exp << ", latent "
      << x.n_latent << ", scale " << x.exp_scale << ", " << (x.exp_norm ? "normalized" : "raw") << "\n";
    s << "  attention: " << x.n_head << " q heads x " << x.n_key << ", 1 KV head; indexer " << x.n_idx_heads << " x "
      << x.n_idx_key << " top " << x.n_idx_topk << "\n";
    s << "  recurrent: " << x.n_ssm_groups << " groups x state " << x.n_ssm_state << ", inner " << x.n_ssm_inner
      << ", conv " << x.n_ssm_conv << "; residual streams " << x.n_hc << "\n";
    return s.str();
}

}  // namespace fnx::chonk
