// NemoChonk's MTP draft layer: the shard's contract, its placement, and the state one draft step needs
// (chonk_mtp.cuh has the why).
//
// The shard is an f16 quant: every projection is F16, the norms and the router are F32, and the routed expert pair is
// MXFP4. There is no Q8_0 tensor in it, so nothing here goes through chonk_q8.cuh's matvecs; the f16 matvec below is
// the loader's own reference (one warp an output row, four 4-byte weight loads a lane -- an arena slice's start is only
// guaranteed 4-byte aligned, so a 16-byte load is not safe on every card count).
//
// step() is the draft forward's (chonk_mtp_draft.cuh, MtpDraft's mtp_step). step_skeleton() here is a
// launch-per-projection run of the same buffers, one draft step, so the placement is measurable end to end before
// that lands; it is the measurement path, not the engine's.
#include "chonk_mtp.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "chonk_attn.cuh"
#include "chonk_dsa_f16.cuh"
#include "chonk_elem.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_q8.cuh"
#include "chonk_router.cuh"

namespace fnx::chonk {
namespace {

[[noreturn]] void bad(const std::string& s) { throw std::runtime_error("nemochonk mtp: " + s); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) bad(std::string(what) + ": " + cudaGetErrorString(e));
}

std::string mib(size_t b) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f MiB", (double) b / (1024.0 * 1024.0));
    return buf;
}

std::string gib(size_t b) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.3f GiB", (double) b / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

void use(int dev) { ck(cudaSetDevice(dev), "cudaSetDevice"); }

// -- the shard's contract -----------------------------------------------------------------------------------------

// fetches a tensor and checks its type and its first three dimensions; counts what it checked
struct Want {
    const Gguf& g;
    std::set<std::string>* seen = nullptr;
    size_t bytes = 0;

    const Tensor& get(const std::string& name, uint32_t type, int64_t a, int64_t b = 1, int64_t c = 1) {
        const Tensor* t = g.find(name);
        if (t == nullptr) bad("missing tensor " + name);
        if (t->type != type)
            bad("tensor " + name + " is " + type_name(t->type) + ", expected " + type_name(type));
        const int64_t ne[4] = {a, b, c, 1};
        for (int i = 0; i < 4; ++i)
            if (t->ne[i] != ne[i])
                bad("tensor " + name + " dimension " + std::to_string(i) + " is " +
                    std::to_string((long long) t->ne[i]) + ", expected " + std::to_string((long long) ne[i]));
        bytes += t->nbytes;
        seen->insert(name);
        return *t;
    }
};

void expect(double have, double want, const char* what) {
    if (std::fabs(have - want) > 1e-4)
        bad(std::string(what) + " is " + std::to_string(have) + ", this draft layer is written for " +
            std::to_string(want));
}

// The shard's hparams: one layer beyond the trunk's forty, at the geometry the kernels below take. A different shard
// is refused here by key rather than stepped with the wrong shapes.
void check_shard(const Gguf& g) {
    const std::string arch = g.has_key("general.architecture") ? g.s("general.architecture") : "";
    if (arch != "nemochonk") bad("general.architecture is '" + arch + "', not nemochonk");
    expect((double) g.i("nemochonk.block_count"), MTP_BLOCK + 1, "nemochonk.block_count");
    expect((double) g.i("nemochonk.nextn_predict_layers"), 1, "nemochonk.nextn_predict_layers");
    expect((double) g.i("nemochonk.embedding_length"), MTP_N, "nemochonk.embedding_length");
    expect((double) g.i("nemochonk.expert_count"), MTP_EXPERTS, "nemochonk.expert_count");
    expect((double) g.i("nemochonk.expert_used_count"), MTP_TOPK, "nemochonk.expert_used_count");
    expect((double) g.i("nemochonk.expert_shared_count"), 1, "nemochonk.expert_shared_count");
    expect((double) g.i("nemochonk.moe_latent_size"), MTP_LAT, "nemochonk.moe_latent_size");
    expect((double) g.i("nemochonk.attention.head_count"), MTP_HEADS, "nemochonk.attention.head_count");
    expect((double) g.i("nemochonk.attention.key_length"), MTP_HDIM, "nemochonk.attention.key_length");
    expect((double) g.i("nemochonk.attention.value_length"), MTP_HDIM, "nemochonk.attention.value_length");
    expect((double) g.i("nemochonk.attention.indexer.head_count"), MTP_IDX_HEADS, "nemochonk.attention.indexer.head_count");
    expect((double) g.i("nemochonk.attention.indexer.key_length"), MTP_IDX_KEY, "nemochonk.attention.indexer.key_length");
    expect((double) g.i("nemochonk.vocab_size"), 262144, "nemochonk.vocab_size");
    expect(g.f("nemochonk.attention.layer_norm_rms_epsilon"), MTP_EPS, "nemochonk.attention.layer_norm_rms_epsilon");
    expect(g.f("nemochonk.attention.layer_norm_epsilon"), MTP_EPS_MOE, "nemochonk.attention.layer_norm_epsilon");
    expect(g.f("nemochonk.expert_weights_scale"), MTP_SCALE, "nemochonk.expert_weights_scale");
    expect((double) g.i("nemochonk.expert_weights_norm"), 1, "nemochonk.expert_weights_norm");
    expect((double) g.i("nemochonk.expert_gating_func"), 2, "nemochonk.expert_gating_func");
    if (g.s("nemochonk.router_bias_space") != "score") bad("nemochonk.router_bias_space is not score");
    const std::vector<int64_t> kv = g.ia("nemochonk.attention.head_count_kv");
    const std::vector<int64_t> fe = g.ia("nemochonk.expert_feed_forward_length");
    if ((int) kv.size() != MTP_BLOCK + 1) bad("attention.head_count_kv has " + std::to_string(kv.size()) + " entries");
    if ((int) fe.size() != MTP_BLOCK + 1)
        bad("expert_feed_forward_length has " + std::to_string(fe.size()) + " entries");
    expect((double) kv[(size_t) MTP_BLOCK], 1, "attention.head_count_kv[40]");
    expect((double) fe[(size_t) MTP_BLOCK], MTP_FF, "expert_feed_forward_length[40]");
    if (g.i("nemochonk.attention.indexer.top_k") != 2048)
        bad("attention.indexer.top_k is not 2048");
}

// Checks every tensor of the shard and returns the bytes it holds: the layer proper, and the two the trunk already
// has (the shard repeats token_embd and output because it is a standalone GGUF; neither is copied).
void check_tensors(const Gguf& g, size_t& layer_bytes, size_t& duplicated_bytes) {
    const std::string p = std::string("blk.") + std::to_string(MTP_BLOCK) + ".";
    std::set<std::string> seen;
    Want w{g, &seen, 0};
    duplicated_bytes = g.t("token_embd.weight").nbytes + g.t("output.weight").nbytes;
    w.get("token_embd.weight", T_F16, MTP_N, 262144);
    w.get("output.weight", T_F16, MTP_N, 262144);

    // nextn's two norms, the joined projection, and the head's norm
    w.get(p + "nextn.enorm.weight", T_F32, MTP_N);
    w.get(p + "nextn.hnorm.weight", T_F32, MTP_N);
    w.get(p + "nextn.eh_proj.weight", T_F16, 2 * MTP_N, MTP_N);
    w.get(p + "nextn.shared_head_norm.weight", T_F32, MTP_N);
    // one attention block: 16 query heads of 256, one KV head
    w.get(p + "attn_norm.weight", T_F32, MTP_N);
    w.get(p + "attn_q.weight", T_F16, MTP_N, MTP_HEADS * MTP_HDIM);
    w.get(p + "attn_k.weight", T_F16, MTP_N, MTP_HDIM);
    w.get(p + "attn_v.weight", T_F16, MTP_N, MTP_HDIM);
    w.get(p + "attn_output.weight", T_F16, MTP_HEADS * MTP_HDIM, MTP_N);
    // the indexer, its two LayerNorms included (unused by the sliding-window step; chonk_mtp_draft.cuh's)
    w.get(p + "indexer.attn_k.weight", T_F16, MTP_N, MTP_IDX_KEY);
    w.get(p + "indexer.attn_q_b.weight", T_F16, MTP_N, MTP_IDX_HEADS * MTP_IDX_KEY);
    w.get(p + "indexer.proj.weight", T_F32, MTP_N, MTP_IDX_HEADS);
    w.get(p + "indexer.q_norm.weight", T_F32, MTP_N);
    w.get(p + "indexer.q_norm.bias", T_F32, MTP_N);
    w.get(p + "indexer.k_norm.weight", T_F32, MTP_IDX_KEY);
    w.get(p + "indexer.k_norm.bias", T_F32, MTP_IDX_KEY);
    // one latent MoE: the router, the latent pair, the routed pair, the shared expert
    w.get(p + "ffn_norm.weight", T_F32, MTP_N);
    w.get(p + "ffn_pre_exp_norm.weight", T_F32, MTP_N);
    w.get(p + "ffn_gate_inp.weight", T_F32, MTP_N, MTP_EXPERTS);
    w.get(p + "exp_probs_b.bias", T_F32, MTP_EXPERTS);
    w.get(p + "ffn_latent_down.weight", T_F16, MTP_N, MTP_LAT);
    w.get(p + "ffn_latent_up.weight", T_F16, MTP_LAT, MTP_N);
    w.get(p + "ffn_routed_norm.weight", T_F32, MTP_LAT);
    w.get(p + "ffn_up_exps.weight", T_MXFP4, MTP_LAT, MTP_FF, MTP_EXPERTS);
    w.get(p + "ffn_down_exps.weight", T_MXFP4, MTP_FF, MTP_LAT, MTP_EXPERTS);
    w.get(p + "ffn_up_shexp.weight", T_F16, MTP_N, MTP_FF);
    w.get(p + "ffn_down_shexp.weight", T_F16, MTP_FF, MTP_N);

    if (seen.size() != g.tensors().size() || seen.size() != 29)
        bad("checked " + std::to_string(seen.size()) + " tensors, the shard holds " +
            std::to_string(g.tensors().size()));
    layer_bytes = w.bytes - duplicated_bytes;
}

// The tensors the arena holds: the projections, replicated (COPY), and the routed pair split the way the trunk splits
// its own (ROWS the experts' FF rows, COLS the same FF range's columns).
struct ArenaSpec {
    const char* name;
    Split split;
    int64_t unit, units;
};

const ArenaSpec kArena[] = {
        {"blk.40.nextn.eh_proj.weight", Split::COPY, 0, 0},
        {"blk.40.attn_q.weight", Split::COPY, 0, 0},
        {"blk.40.attn_k.weight", Split::COPY, 0, 0},
        {"blk.40.attn_v.weight", Split::COPY, 0, 0},
        {"blk.40.attn_output.weight", Split::COPY, 0, 0},
        {"blk.40.ffn_latent_down.weight", Split::COPY, 0, 0},
        {"blk.40.ffn_latent_up.weight", Split::COPY, 0, 0},
        {"blk.40.ffn_up_shexp.weight", Split::COPY, 0, 0},
        {"blk.40.ffn_down_shexp.weight", Split::COPY, 0, 0},
        {"blk.40.ffn_up_exps.weight", Split::ROWS, 32, MTP_FF / 32},
        {"blk.40.ffn_down_exps.weight", Split::COLS, 32, MTP_FF / 32},
};

// bytes of one slice, in either MXFP4 layout (17 a block, so the repack does not move the accounting)
size_t slice_bytes(const Tensor& t, const Slice& s, Split split) {
    if (split == Split::COPY) return t.nbytes;
    if (split == Split::ROWS) return (size_t) s.nrows * t.ne[2] * (size_t) (t.ne[0] / 32) * MOE_PACK_BLOCK_BYTES;
    return (size_t) t.ne[1] * t.ne[2] * (size_t) (s.ncols / 32) * MOE_PACK_BLOCK_BYTES;
}

// The tensors the cards read as f32 (4-byte aligned, so gathered out of the arena): every norm, the router, the
// indexer's small matrices -- and the two indexer F16 matrices, which chonk_dsa.cuh wants widened to f32.
const char* const kGathered[] = {
        "blk.40.nextn.enorm.weight",      "blk.40.nextn.hnorm.weight",     "blk.40.attn_norm.weight",
        "blk.40.ffn_norm.weight",         "blk.40.ffn_pre_exp_norm.weight", "blk.40.nextn.shared_head_norm.weight",
        "blk.40.ffn_routed_norm.weight",  "blk.40.exp_probs_b.bias",       "blk.40.ffn_gate_inp.weight",
        "blk.40.indexer.proj.weight",     "blk.40.indexer.q_norm.weight",  "blk.40.indexer.q_norm.bias",
        "blk.40.indexer.k_norm.weight",   "blk.40.indexer.k_norm.bias",    "blk.40.indexer.attn_k.weight",
        "blk.40.indexer.attn_q_b.weight",
};

// The indexer's f32 matrices, widened from the shard's F16 ([128][3072] then [512][3072]): chonk_dsa_weights' layout
// is exactly the tensor's own rows.
std::vector<float> host_indexer(const Gguf& g) {
    const std::string p = std::string("blk.") + std::to_string(MTP_BLOCK) + ".";
    std::vector<float> out;
    auto widen = [&](const char* name, int64_t rows, int64_t cols) {
        const Tensor& t = g.t(p + name);
        const size_t at = out.size();
        out.resize(at + (size_t) rows * (size_t) cols);
        const __half* src = reinterpret_cast<const __half*>(t.data);
        for (size_t i = 0; i < (size_t) rows * (size_t) cols; ++i) out[at + i] = __half2float(src[i]);
    };
    widen("indexer.attn_k.weight", MTP_IDX_KEY, MTP_N);
    widen("indexer.attn_q_b.weight", MTP_IDX_HEADS * MTP_IDX_KEY, MTP_N);
    return out;
}

// the pointer a slice was copied to
MtpLin lin_of(const Loaded& ld, int c, const Gguf& g, const char* name) {
    const TensorRef* r = find(ld, c, name);
    if (r == nullptr) bad(std::string("card ") + std::to_string(c) + " holds no slice of " + name);
    const Tensor& t = g.t(name);
    MtpLin l;
    l.w = r->ptr;
    if (r->split == Split::ROWS) {
        l.n_out = r->nrows;
        l.n_in = t.ne[0];
    } else if (r->split == Split::COLS) {
        l.n_out = t.ne[1];
        l.n_in = r->ncols;
    } else {
        l.n_out = t.ne[1];
        l.n_in = t.ne[0];
    }
    l.type = t.type == T_MXFP4 ? (r->packed ? T_MXFP4_PACK : T_MXFP4) : t.type;
    l.stride = t.type == T_MXFP4 ? l.n_out * (l.n_in / 32) * (int64_t) MOE_PACK_BLOCK_BYTES : 0;
    return l;
}

// -- the f16 matvec the draft's projections take ----------------------------------------------------------------

__device__ __forceinline__ float mtp_wsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// One warp an output row: y[row] = W[row] . x, W's row n halves (n = n0 + n1), x = x0 then x1. The weights are read
// as four 4-byte words a lane (8 halves).
__global__ void __launch_bounds__(256) mtp_gemv_f16_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x0,
                                                          const float* __restrict__ x1, float* __restrict__ y,
                                                          int rows, int n0, int n1) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int n = n0 + n1;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(W + (size_t) row * (size_t) n * 2u);
    float s = 0.0f;
    for (int c = lane; c < n / 8; c += 32) {
        const uint32_t u0 = __ldg(w + 4 * c + 0), u1 = __ldg(w + 4 * c + 1);
        const uint32_t u2 = __ldg(w + 4 * c + 2), u3 = __ldg(w + 4 * c + 3);
        const float2 a = __half22float2(__halves2half2(__ushort_as_half((unsigned short) (u0 & 0xffffu)),
                                                       __ushort_as_half((unsigned short) (u0 >> 16))));
        const float2 b = __half22float2(__halves2half2(__ushort_as_half((unsigned short) (u1 & 0xffffu)),
                                                       __ushort_as_half((unsigned short) (u1 >> 16))));
        const float2 d = __half22float2(__halves2half2(__ushort_as_half((unsigned short) (u2 & 0xffffu)),
                                                       __ushort_as_half((unsigned short) (u2 >> 16))));
        const float2 e = __half22float2(__halves2half2(__ushort_as_half((unsigned short) (u3 & 0xffffu)),
                                                       __ushort_as_half((unsigned short) (u3 >> 16))));
        const int at = 8 * c;
        const float* xp = at < n0 ? x0 + at : x1 + (at - n0);
        const float4 p = *reinterpret_cast<const float4*>(xp);
        const float4 q = *reinterpret_cast<const float4*>(xp + 4);
        s += a.x * p.x + a.y * p.y + b.x * p.z + b.y * p.w + d.x * q.x + d.y * q.y + e.x * q.z + e.y * q.w;
    }
    s = mtp_wsum(s);
    if (lane == 0) y[row] = s;
}

void gemv_f16(const void* W, const float* x, float* y, int rows, int n, cudaStream_t stream) {
    if (W == nullptr || rows <= 0 || n <= 0 || (n % 8) != 0) bad("mtp matvec shape");
    mtp_gemv_f16_kernel<<<(rows + 7) / 8, 256, 0, stream>>>((const uint8_t*) W, x, nullptr, y, rows, n, 0);
}

void gemv_f16_cat(const void* W, const float* x0, const float* x1, float* y, int rows, int n0, int n1,
                  cudaStream_t stream) {
    if (W == nullptr || rows <= 0 || n0 <= 0 || n1 <= 0 || ((n0 + n1) % 8) != 0) bad("mtp joined matvec shape");
    mtp_gemv_f16_kernel<<<(rows + 7) / 8, 256, 0, stream>>>((const uint8_t*) W, x0, x1, y, rows, n0, n1);
}

__global__ void mtp_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
                               int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

void add(const float* a, const float* b, float* y, int n, cudaStream_t stream) {
    mtp_add_kernel<<<(n + 255) / 256, 256, 0, stream>>>(a, b, y, n);
}

__global__ void mtp_axpy_kernel(const float* __restrict__ x, float a, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

void axpy(const float* x, float a, float* y, int n, cudaStream_t stream) {
    mtp_axpy_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, a, y, n);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

MtpPlan plan_mtp(const Gguf& shard, const Gguf& trunk, const std::vector<int>& devs, int max_pos) {
    check_shard(shard);
    size_t layer_bytes = 0, duplicated = 0;
    check_tensors(shard, layer_bytes, duplicated);
    if (devs.empty() || devs.size() > 8) bad("cards: " + std::to_string(devs.size()));
    if (max_pos < 1 || max_pos > MTP_MAXCTX)
        bad("max_pos " + std::to_string(max_pos) + " outside 1.." + std::to_string(MTP_MAXCTX));

    const Tensor& te = trunk.t("token_embd.weight");
    if (te.ne[0] != MTP_N || te.ne[1] != 262144) bad("the trunk's token_embd is not 3072 x 262144");
    const Tensor& out = trunk.t("output.weight");
    if (out.ne[0] != MTP_N || out.ne[1] != 262144) bad("the trunk's output.weight is not 3072 x 262144");

    MtpPlan p;
    p.ncard = (int) devs.size();
    p.max_pos = max_pos;
    p.devs = devs;
    p.trunk = &trunk;
    p.cards.ncard = p.ncard;
    p.cards.bytes.assign((size_t) p.ncard, 0);
    p.skipped_bytes = duplicated;
    for (const char* name : kGathered) p.gathered_bytes += shard.t(name).nbytes;
    if (sizeof(kGathered) / sizeof(kGathered[0]) + sizeof(kArena) / sizeof(kArena[0]) + 2 != shard.tensors().size())
        bad("the plan does not account for every tensor: " + std::to_string(sizeof(kGathered) / sizeof(kGathered[0])) +
            " gathered + " + std::to_string(sizeof(kArena) / sizeof(kArena[0])) + " arena + 2 duplicated, the shard holds " +
            std::to_string(shard.tensors().size()));

    const bool pack = [] {
        const char* e = std::getenv("CHONK_MOE_PACK");
        return e != nullptr && e[0] != '0' && e[0] != '\0';
    }();

    for (const ArenaSpec& a : kArena) {
        const Tensor& t = shard.t(a.name);
        TensorPlan tp;
        tp.name = a.name;
        tp.t = &t;
        tp.split = a.split;
        tp.unit = a.unit;
        tp.units = a.units;
        if (t.type == T_MXFP4 && pack) {
            // the layout needs every expert's stacked planes 16-byte aligned at this card count
            bool ok = true;
            for (int c = 0; c < p.ncard && ok; ++c) {
                const int64_t q = a.units / p.ncard, r = a.units % p.ncard;
                const int64_t units = q + (c < r ? 1 : 0);
                const int nb = a.split == Split::ROWS ? (int) (t.ne[0] / 32) : (int) (units * a.unit / 32);
                const int rows = a.split == Split::ROWS ? (int) (units * a.unit) : (int) t.ne[1];
                ok = moe_pack_ok(nb, rows);
            }
            tp.pack = ok;
        }
        if (a.split == Split::COPY) {
            for (int c = 0; c < p.ncard; ++c) {
                const Slice s{c, 0, t.ne[1], 0, t.ne[0]};
                tp.slices.push_back(s);
                size_t& bytes = p.cards.bytes[(size_t) c];
                if (tp.pack) bytes = (bytes + 31) & ~(size_t) 31;
                bytes += slice_bytes(t, s, Split::COPY);
            }
            p.cards.tensors.push_back(std::move(tp));
            continue;
        }
        const int64_t dim = a.split == Split::ROWS ? t.ne[1] : t.ne[0];
        if (a.units * a.unit != dim)
            bad(std::string(a.name) + ": split " + std::to_string(a.units * a.unit) + ", tensor dimension " +
                std::to_string(dim));
        if (p.ncard > a.units) bad(std::string(a.name) + ": more cards than units");
        for (int c = 0; c < p.ncard; ++c) {
            const int64_t q = a.units / p.ncard, r = a.units % p.ncard;
            const int64_t lo = c * q + (c < r ? c : r), hi = (c + 1) * q + (c + 1 < r ? c + 1 : r);
            const Slice s = a.split == Split::ROWS ? Slice{c, lo * a.unit, (hi - lo) * a.unit, 0, t.ne[0]}
                                                   : Slice{c, 0, t.ne[1], lo * a.unit, (hi - lo) * a.unit};
            tp.slices.push_back(s);
            size_t& bytes = p.cards.bytes[(size_t) c];
            if (tp.pack) bytes = (bytes + 31) & ~(size_t) 31;
            bytes += slice_bytes(t, s, a.split);
            if (tp.pack) {
                const int nb = a.split == Split::ROWS ? (int) (t.ne[0] / 32) : (int) (s.ncols / 32);
                const int rows = a.split == Split::ROWS ? (int) s.nrows : (int) t.ne[1];
                if (!moe_pack_ok(nb, rows)) bad(std::string(a.name) + ": this split is not the packed layout's");
            }
        }
        p.cards.tensors.push_back(std::move(tp));
    }
    size_t total = 0;
    for (size_t b : p.cards.bytes) total += b;
    if (total == 0) bad("empty plan");
    p.weights_bytes = layer_bytes;
    return p;
}

std::unique_ptr<Mtp> Mtp::load(const Gguf& shard, const MtpPlan& plan) {
    return std::unique_ptr<Mtp>(new Mtp(shard, plan));
}

Mtp::Mtp(const Gguf& shard, const MtpPlan& plan) : plan_(plan), shard_(&shard) {
    const auto t0 = std::chrono::steady_clock::now();
    if (plan_.ncard != (int) plan_.devs.size() || plan_.ncard != plan_.cards.ncard)
        bad("the plan is for another card count");
    ld_ = load_cards(plan_.cards, plan_.devs);
    cards_.resize((size_t) plan_.ncard);
    host_emb_.assign((size_t) MTP_N, 0.f);
    h_bytes_ = (int64_t) plan_.ncard * MTP_LAT * (int64_t) sizeof(float);
    ck(cudaHostAlloc((void**) &h_part_, (size_t) h_bytes_, cudaHostAllocPortable), "cudaHostAlloc sum");
    ck(cudaHostAlloc((void**) &h_sum_, (size_t) MTP_LAT * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc sum");
    try {
        for (int c = 0; c < plan_.ncard; ++c) build(c);
    } catch (...) {
        free_cards();
        release(ld_);
        throw;
    }
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Mtp::~Mtp() {
    free_cards();
    release(ld_);
    if (h_part_ != nullptr) cudaFreeHost(h_part_);
    if (h_sum_ != nullptr) cudaFreeHost(h_sum_);
    h_part_ = h_sum_ = nullptr;
}

void Mtp::free_cards() {
    for (MtpCard& b : cards_) {
        if (b.dev < 0) continue;
        use(b.dev);
        auto f = [](auto*& p) {
            if (p != nullptr) cudaFree(p);
            p = nullptr;
        };
        f(b.e);
        f(b.en);
        f(b.hn);
        f(b.x);
        f(b.cur);
        f(b.q);
        f(b.k);
        f(b.v);
        f(b.att);
        f(b.kc);
        f(b.vc);
        f(b.wo);
        f(b.res);
        f(b.rt);
        f(b.rlog);
        f(b.ids);
        f(b.wts);
        f(b.latent);
        f(b.ln);
        f(b.gu);
        f(b.edn);
        f(b.shu);
        f(b.accum);
        f(b.upd);
        f(b.out);
        f(b.idx_kc);
        f(b.dsa_work);
        f(b.dsa_mask);
        f(b.dsa_ids);
        f(b.dsa_n);
        f(b.small);
        if (b.stream != nullptr) cudaStreamDestroy(b.stream);
        b.stream = nullptr;
    }
}

// One card: the arena's slices as MtpLin, the F32 tensors into `small`, the caches and the scratch.
void Mtp::build(int c) {
    MtpCard& b = cards_[(size_t) c];
    b.card = c;
    b.dev = ld_.cards[(size_t) c].dev;
    use(b.dev);
    ck(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking), "cudaStreamCreate");

    MtpWeights& w = b.w;
    w.eh_proj = lin_of(ld_, c, *shard_, "blk.40.nextn.eh_proj.weight");
    w.wq = lin_of(ld_, c, *shard_, "blk.40.attn_q.weight");
    w.wk = lin_of(ld_, c, *shard_, "blk.40.attn_k.weight");
    w.wv = lin_of(ld_, c, *shard_, "blk.40.attn_v.weight");
    w.wo = lin_of(ld_, c, *shard_, "blk.40.attn_output.weight");
    w.latent_down = lin_of(ld_, c, *shard_, "blk.40.ffn_latent_down.weight");
    w.latent_up = lin_of(ld_, c, *shard_, "blk.40.ffn_latent_up.weight");
    w.up_shexp = lin_of(ld_, c, *shard_, "blk.40.ffn_up_shexp.weight");
    w.down_shexp = lin_of(ld_, c, *shard_, "blk.40.ffn_down_shexp.weight");
    w.up_exps = lin_of(ld_, c, *shard_, "blk.40.ffn_up_exps.weight");
    w.down_exps = lin_of(ld_, c, *shard_, "blk.40.ffn_down_exps.weight");
    w.n_ff = (int) w.up_exps.n_out;
    {
        const TensorRef* r = find(ld_, c, "blk.40.ffn_up_exps.weight");
        if (r == nullptr) bad("no up_exps slice on card " + std::to_string(c));
        w.ff0 = (int) r->row0;
    }

    // the F32 tensors, gathered into one 4-byte aligned block
    size_t at = 0;
    auto room = [&at](size_t n) {
        const size_t here = at;
        at += n;
        return here;
    };
    const size_t at_enorm = room(MTP_N), at_hnorm = room(MTP_N), at_anorm = room(MTP_N);
    const size_t at_fnorm = room(MTP_N), at_prenorm = room(MTP_N), at_head = room(MTP_N);
    const size_t at_rnorm = room(MTP_LAT), at_rbias = room(MTP_EXPERTS);
    const size_t at_router = room((size_t) MTP_EXPERTS * MTP_N);
    const size_t at_wk = room((size_t) MTP_IDX_KEY * MTP_N);
    const size_t at_wqb = room((size_t) MTP_IDX_HEADS * MTP_IDX_KEY * MTP_N);
    const size_t at_wproj = room((size_t) MTP_IDX_HEADS * MTP_N);
    const size_t at_gq = room(MTP_N), at_bq = room(MTP_N), at_gk = room(MTP_IDX_KEY), at_bk = room(MTP_IDX_KEY);
    small_floats_ = at;
    ck(cudaMalloc((void**) &b.small, at * sizeof(float)), "cudaMalloc small");

    float* small = b.small;
    auto copy32 = [&](const std::string& name, size_t to) {
        const Tensor& t = shard_->t(name);
        if (t.type != T_F32) bad(name + " is not F32");
        ck(cudaMemcpyAsync(small + to, t.data, t.nbytes, cudaMemcpyHostToDevice, b.stream), "small copy");
    };
    const std::string p = std::string("blk.") + std::to_string(MTP_BLOCK) + ".";
    copy32(p + "nextn.enorm.weight", at_enorm);
    copy32(p + "nextn.hnorm.weight", at_hnorm);
    copy32(p + "attn_norm.weight", at_anorm);
    copy32(p + "ffn_norm.weight", at_fnorm);
    copy32(p + "ffn_pre_exp_norm.weight", at_prenorm);
    copy32(p + "nextn.shared_head_norm.weight", at_head);
    copy32(p + "ffn_routed_norm.weight", at_rnorm);
    copy32(p + "exp_probs_b.bias", at_rbias);
    copy32(p + "ffn_gate_inp.weight", at_router);
    copy32(p + "indexer.proj.weight", at_wproj);
    copy32(p + "indexer.q_norm.weight", at_gq);
    copy32(p + "indexer.q_norm.bias", at_bq);
    copy32(p + "indexer.k_norm.weight", at_gk);
    copy32(p + "indexer.k_norm.bias", at_bk);
    {
        const std::vector<float> idx = host_indexer(*shard_);
        const size_t n1 = (size_t) MTP_IDX_KEY * MTP_N, n2 = (size_t) MTP_IDX_HEADS * MTP_IDX_KEY * MTP_N;
        ck(cudaMemcpyAsync(small + at_wk, idx.data(), n1 * sizeof(float), cudaMemcpyHostToDevice, b.stream), "idx wk");
        ck(cudaMemcpyAsync(small + at_wqb, idx.data() + n1, n2 * sizeof(float), cudaMemcpyHostToDevice, b.stream),
           "idx wq_b");
    }
    w.enorm = small + at_enorm;
    w.hnorm = small + at_hnorm;
    w.attn_norm = small + at_anorm;
    w.ffn_norm = small + at_fnorm;
    w.ffn_pre_exp_norm = small + at_prenorm;
    w.shared_head_norm = small + at_head;
    w.routed_norm = small + at_rnorm;
    w.router_bias = small + at_rbias;
    w.router = MtpLin{small + at_router, MTP_EXPERTS, MTP_N, T_F32, 0};
    w.idx.wk = small + at_wk;
    w.idx.wq_b = small + at_wqb;
    w.idx.wproj = small + at_wproj;
    w.idx.gq = small + at_gq;
    w.idx.bq = small + at_bq;
    w.idx.gk = small + at_gk;
    w.idx.bk = small + at_bk;

    auto alloc = [&](float** dst, int64_t n) {
        ck(cudaMalloc((void**) dst, (size_t) n * sizeof(float)), "cudaMalloc state");
    };
    alloc(&b.e, MTP_N);
    alloc(&b.en, MTP_N);
    alloc(&b.hn, MTP_N);
    alloc(&b.x, MTP_N);
    alloc(&b.cur, MTP_N);
    alloc(&b.q, MTP_HEADS * MTP_HDIM);
    alloc(&b.k, MTP_HDIM);
    alloc(&b.v, MTP_HDIM);
    alloc(&b.att, MTP_HEADS * MTP_HDIM);
    alloc(&b.wo, MTP_N);
    alloc(&b.res, MTP_N);
    alloc(&b.rt, MTP_N);
    alloc(&b.rlog, MTP_EXPERTS);
    alloc(&b.wts, MTP_TOPK);
    alloc(&b.latent, MTP_LAT);
    alloc(&b.ln, MTP_LAT);
    alloc(&b.gu, w.n_ff);
    alloc(&b.edn, MTP_LAT);
    alloc(&b.shu, MTP_FF);
    alloc(&b.accum, MTP_LAT);
    alloc(&b.upd, MTP_N);
    alloc(&b.out, MTP_N);
    ck(cudaMalloc((void**) &b.ids, MTP_TOPK * sizeof(int)), "cudaMalloc ids");
    ck(cudaMalloc((void**) &b.kc, chonk_attn_cache_elems(plan_.max_pos) * sizeof(__half)), "cudaMalloc kc");
    ck(cudaMalloc((void**) &b.vc, chonk_attn_cache_elems(plan_.max_pos) * sizeof(__half)), "cudaMalloc vc");
    ck(cudaMalloc((void**) &b.idx_kc, (size_t) plan_.max_pos * MTP_IDX_KEY * sizeof(__half)), "cudaMalloc idx_kc");
    alloc(&b.dsa_work, (int64_t) chonk_dsa_f16_workspace_floats(plan_.max_pos));
    alloc(&b.dsa_mask, plan_.max_pos);
    ck(cudaMalloc((void**) &b.dsa_ids, CHONK_DSA_TOPK * sizeof(int)), "cudaMalloc dsa ids");
    ck(cudaMalloc((void**) &b.dsa_n, sizeof(int)), "cudaMalloc dsa n");
    chonk_router_reserve(1, MTP_EXPERTS);
    ck(cudaStreamSynchronize(b.stream), "the card's small copies");
}

void Mtp::embed(int token) {
    const Tensor& te = plan_.trunk->t("token_embd.weight");
    if (te.type != T_Q8_0) bad("the trunk's token_embd is " + type_name(te.type) + ", the embedding read is Q8_0");
    if (token < 0 || (int64_t) token >= te.ne[1]) bad("token " + std::to_string(token) + " outside the vocabulary");
    // the trunk's own read: one row of Q8_0, dequantized on the host (chonk_forward.cu does exactly this)
    std::vector<float>& e = host_emb_;
    q8_0_dequant_row(reinterpret_cast<const q8_0_block*>(te.data + (size_t) token * te.row_bytes()), e.data(), MTP_N);
    for (int c = 0; c < ncard(); ++c) {
        MtpCard& b = cards_[(size_t) c];
        use(b.dev);
        ck(cudaMemcpyAsync(b.e, e.data(), (size_t) MTP_N * sizeof(float), cudaMemcpyHostToDevice, b.stream), "embed");
        ck(cudaStreamSynchronize(b.stream), "embed");
    }
}

void Mtp::read(int c, const float* dev, std::vector<float>& y, int64_t n) const {
    if (c < 0 || c >= ncard() || dev == nullptr || n <= 0) bad("read: bad arguments");
    y.resize((size_t) n);
    use(cards_[(size_t) c].dev);
    ck(cudaMemcpy(y.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "read floats");
}

void Mtp::read(int c, const __half* dev, std::vector<__half>& y, int64_t n) const {
    if (c < 0 || c >= ncard() || dev == nullptr || n <= 0) bad("read: bad arguments");
    y.resize((size_t) n);
    use(cards_[(size_t) c].dev);
    ck(cudaMemcpy(y.data(), dev, (size_t) n * sizeof(__half), cudaMemcpyDeviceToHost), "read halves");
}

void Mtp::sum(int64_t n) {
    if (n <= 0 || n > MTP_LAT) bad("sum: " + std::to_string(n) + " values");
    if (ncard() == 1) return;   // one card holds the whole split already
    for (int c = 0; c < ncard(); ++c) {
        MtpCard& b = cards_[(size_t) c];
        use(b.dev);
        ck(cudaMemcpyAsync(h_part_ + (size_t) c * (size_t) n, b.accum, (size_t) n * sizeof(float),
                           cudaMemcpyDeviceToHost, b.stream), "sum partial");
        ck(cudaStreamSynchronize(b.stream), "sum partial");
    }
    for (int64_t i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int c = 0; c < ncard(); ++c) s += h_part_[(size_t) c * (size_t) n + (size_t) i];
        h_sum_[i] = s;
    }
    for (int c = 0; c < ncard(); ++c) {
        MtpCard& b = cards_[(size_t) c];
        use(b.dev);
        ck(cudaMemcpyAsync(b.accum, h_sum_, (size_t) n * sizeof(float), cudaMemcpyHostToDevice, b.stream), "sum total");
        ck(cudaStreamSynchronize(b.stream), "sum total");
    }
}

void Mtp::reset() { last_pos_ = -1; }

std::string Mtp::report() const {
    std::string s;
    char buf[512];
    for (int c = 0; c < ncard(); ++c) {
        const CardLoad& cl = ld_.cards[(size_t) c];
        const MtpCard& b = cards_[(size_t) c];
        const size_t cache = (size_t) plan_.max_pos * (2 * MTP_HDIM + MTP_IDX_KEY) * sizeof(__half) +
                             (size_t) chonk_dsa_f16_workspace_floats(plan_.max_pos) * sizeof(float) +
                             (size_t) plan_.max_pos * sizeof(float);
        std::snprintf(buf, sizeof buf,
                      "card %d (gpu %d): %d slices, arena planned %s allocated %s copied %s of %s; free before %s "
                      "after %s; weights %s + f32 %s + caches/scratch %s\n",
                      c, b.dev, (int) cl.refs.size(), mib(cl.planned).c_str(), mib(cl.allocated).c_str(),
                      mib(cl.copied).c_str(), gib(plan_.cards.bytes[(size_t) c]).c_str(), gib(cl.free_before).c_str(),
                      gib(cl.free_after).c_str(), gib(cl.copied).c_str(), mib(small_floats_ * sizeof(float)).c_str(),
                      mib(cache).c_str());
        s += buf;
    }
    std::snprintf(buf, sizeof buf,
                  "shard: %d tensors, layer %s (duplicated token_embd+output %s, not copied), %d card(s), max_pos "
                  "%d, load %.2f s\n",
                  29, gib(plan_.weights_bytes).c_str(), gib(plan_.skipped_bytes).c_str(), ncard(), plan_.max_pos,
                  load_s_);
    s += buf;
    return s;
}

// The measurement path: the whole layer, one launch a projection, ten a routed matrix. The router's ids and weights
// take a 40-byte round trip a step (the fused forward keeps them on the device), and the indexer -- which the
// sliding-window step does not read -- is left alone.
void Mtp::step_skeleton(const float* const* x, int pos, int* out_draft_token) {
    if (out_draft_token != nullptr) *out_draft_token = -1;   // no head: the trunk's output rows are the integration's
    if (pos < 0 || pos >= plan_.max_pos) bad("step at position " + std::to_string(pos));
    const bool raw_experts = cards_[0].w.up_exps.type == T_MXFP4;
    int ids[MTP_TOPK];
    float wts[MTP_TOPK];
    for (int c = 0; c < ncard(); ++c) {
        MtpCard& b = cards_[(size_t) c];
        MtpWeights& w = b.w;
        use(b.dev);
        if (x == nullptr || x[c] == nullptr) bad("step: no input for card " + std::to_string(c));

        elem_rms_norm(b.e, w.enorm, b.en, 1, MTP_N, MTP_EPS, b.stream);
        elem_rms_norm(x[c], w.hnorm, b.hn, 1, MTP_N, MTP_EPS, b.stream);
        gemv_f16_cat(w.eh_proj.w, b.en, b.hn, b.x, MTP_N, MTP_N, MTP_N, b.stream);
        elem_rms_norm(b.x, w.attn_norm, b.cur, 1, MTP_N, MTP_EPS, b.stream);
        gemv_f16(w.wq.w, b.cur, b.q, MTP_HEADS * MTP_HDIM, MTP_N, b.stream);
        gemv_f16(w.wk.w, b.cur, b.k, MTP_HDIM, MTP_N, b.stream);
        gemv_f16(w.wv.w, b.cur, b.v, MTP_HDIM, MTP_N, b.stream);
        chonk_attn_step(b.q, b.k, b.v, b.kc, b.vc, pos, plan_.max_pos, b.att, b.stream);
        gemv_f16(w.wo.w, b.att, b.wo, MTP_N, MTP_HEADS * MTP_HDIM, b.stream);
        add(b.x, b.wo, b.res, MTP_N, b.stream);
        elem_rms_norm(b.res, w.ffn_norm, b.cur, 1, MTP_N, MTP_EPS, b.stream);
        elem_rms_norm(b.x, w.ffn_pre_exp_norm, b.rt, 1, MTP_N, MTP_EPS, b.stream);
        chonk_router((const float*) w.router.w, b.rt, w.router_bias, 1, MTP_EXPERTS, MTP_N, MTP_TOPK, MTP_SCALE, b.ids, b.wts,
                     b.stream);
        gemv_f16(w.latent_down.w, b.rt, b.latent, MTP_LAT, MTP_N, b.stream);
        ck(cudaStreamSynchronize(b.stream), "step: the router's ids");
        ck(cudaMemcpy(ids, b.ids, sizeof ids, cudaMemcpyDeviceToHost), "step: ids");
        ck(cudaMemcpy(wts, b.wts, sizeof wts, cudaMemcpyDeviceToHost), "step: wts");
        ck(cudaMemsetAsync(b.accum, 0, (size_t) MTP_LAT * sizeof(float), b.stream), "step: accum");
        for (int e = 0; e < MTP_TOPK && raw_experts; ++e) {
            const void* up = (const uint8_t*) w.up_exps.w + (size_t) ids[e] * (size_t) w.up_exps.stride;
            const void* down = (const uint8_t*) w.down_exps.w + (size_t) ids[e] * (size_t) w.down_exps.stride;
            mxfp4_matvec((const mxfp4_block*) up, b.latent, b.gu, w.n_ff, MTP_LAT, b.stream);
            elem_sqrelu_clamp(b.gu, b.gu, w.n_ff, b.stream);
            mxfp4_matvec((const mxfp4_block*) down, b.gu, b.edn, MTP_LAT, w.n_ff, b.stream);
            axpy(b.edn, wts[e], b.accum, MTP_LAT, b.stream);
        }
        ck(cudaStreamSynchronize(b.stream), "step: the card's stream");
    }
    sum(MTP_LAT);
    for (int c = 0; c < ncard(); ++c) {
        MtpCard& b = cards_[(size_t) c];
        use(b.dev);
        elem_rms_norm(b.accum, b.w.routed_norm, b.ln, 1, MTP_LAT, MTP_EPS, b.stream);
        gemv_f16(b.w.latent_up.w, b.ln, b.wo, MTP_N, MTP_LAT, b.stream);          // wo is free now
        gemv_f16(b.w.up_shexp.w, b.cur, b.shu, MTP_FF, MTP_N, b.stream);
        elem_sqrelu_clamp(b.shu, b.shu, MTP_FF, b.stream);
        gemv_f16(b.w.down_shexp.w, b.shu, b.upd, MTP_N, MTP_FF, b.stream);
        add(b.wo, b.upd, b.x, MTP_N, b.stream);
        add(b.res, b.x, b.out, MTP_N, b.stream);
        elem_rms_norm(b.out, b.w.shared_head_norm, b.out, 1, MTP_N, MTP_EPS, b.stream);
        ck(cudaStreamSynchronize(b.stream), "step: the card's stream");
    }
    last_pos_ = pos;
}

}  // namespace fnx::chonk
