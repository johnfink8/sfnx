// NemoChonk's forward: see chonk_forward.hpp. The order is llama.cpp 80ca635's nemochonk.cpp build_trunk, one token
// at a time, with the cross-card sums through the host. Every stage type runs for real: attention, the GDN mixer (three
// Householder updates), the dense FFN, the latent MoE (router, 10 MXFP4 experts, routed norm, latent up, shared
// expert), the three-stream wide residual, and the head.
#include "chonk_forward.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "chonk_attn.cuh"
#include "chonk_dsa.cuh"
#include "chonk_elem.cuh"
#include "chonk_elem_fused.cuh"
#include "chonk_elem_ring.cuh"
#include "chonk_moe_fused.cuh"
#include "chonk_moe_fused2.cuh"
#include "chonk_gdp.cuh"
#include "chonk_gdp_batch.cuh"
#include "chonk_gdp_fast.cuh"
#include "chonk_gdp_mixer.cuh"
#include "chonk_attn_gather_fused.cuh"
#include "chonk_attn_mma.cuh"
#include "chonk_attn_pre.cuh"
#include "chonk_head.cuh"
#include "chonk_mxfp4.cuh"
#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"
#include "chonk_ring.cuh"
#include "chonk_router.cuh"
#include "chonk_topk.cuh"
#include "hc_nobarrier.cuh"

namespace fnx::chonk {
namespace {

constexpr int N = ELEM_N;
constexpr int MAX_DEVS = 16;   // the quantized-activation scratch, one per device ordinal             // 3072: the embedding, the streams, every residual width
constexpr int LAT = 768;              // the MoE latent
constexpr int S = kGdpS;              // 128: the GDN state's dim
constexpr int GS = kGdpState;         // one group's state, [kGdpS][kGdpV]: columns 64..127 are dead
constexpr int GCH = kGdpCh;           // 704: one group's conv channels
// The hyper-connection mix's read side (hc_nobarrier.cuh): elem_hc_read_norm_f4's one block a row leaves a row's read
// latency-bound, so the barrier-free form takes 12 blocks a row -- 4.87 us a read against 5.77 at N, and a MoE
// layer's pre-attention read rides the attention read's launch as blockIdx.y's other half (tools/chc_nobarrier_test.cu).
constexpr int HC_STREAMS = 3;         // the wide residual's three streams
constexpr int HC_BPR = 12;            // blocks a row, the measured shape for one row

[[noreturn]] void bad(const std::string& s) { throw std::runtime_error("nemochonk forward: " + s); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) bad(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void k_axpy_scalar_kernel(float* __restrict__ a, const float* __restrict__ y,
                                     const float* __restrict__ s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = fmaf(y[i], *s, a[i]);
    }
}

// One block: the vocabulary half's best logit, in a single pass.  The caller merges the cards' two answers, so the
// whole sampler tail is 8 bytes of D2H instead of the vocabulary.
__global__ __launch_bounds__(1024) void k_argmax(const float* __restrict__ x, int n, float* __restrict__ bv,
                                                 int* __restrict__ bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float v = -INFINITY;
    int id = 0;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const float t = x[i];
        if (t > v) { v = t; id = i; }
    }
    for (int w = 16; w > 0; w >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, v, w);
        const int oi = __shfl_down_sync(0xffffffffu, id, w);
        if (o > v || (o == v && oi < id)) { v = o; id = oi; }  // the host's max_element rule: the lowest id wins
    }
    const int lane = (int) (threadIdx.x & 31), warp = (int) (threadIdx.x >> 5);
    if (lane == 0) { sv[warp] = v; si[warp] = id; }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int) (blockDim.x >> 5) ? sv[lane] : -INFINITY;
        id = si[lane];
        for (int w = 16; w > 0; w >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, v, w);
            const int oi = __shfl_down_sync(0xffffffffu, id, w);
            // the same rule across warps: a tie between two warps keeps the lower id, not the lower lane
            if (o > v || (o == v && oi < id)) { v = o; id = oi; }
        }
        if (lane == 0) { *bv = v; *bi = id; }
    }
}

void k_axpy(float* a, const float* y, const float* s, int n, cudaStream_t st) {
    if (n <= 0) return;
    const int threads = 256, blocks = (n + threads - 1) / threads;
    k_axpy_scalar_kernel<<<blocks, threads, 0, st>>>(a, y, s, n);
}

// y = W x for the slice the card holds; refuses a type no kernel here reads
// one quantized copy of the activation per card (8-bit dots for both weight formats)
q8_1_block* quant_act(const float* x, int n_in, cudaStream_t st, int slot = 0) {
    static q8_1_block* xq[2][MAX_DEVS];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= MAX_DEVS || n_in > N || slot < 0 || slot > 1) return nullptr;
    if (xq[slot][dev] == nullptr &&
            cudaMalloc((void**) &xq[slot][dev], (size_t) (N / Q8_0_QK) * sizeof(q8_1_block)) != cudaSuccess) {
        std::fprintf(stderr, "quant_act: cudaMalloc on dev %d: %s\n", dev, cudaGetErrorString(cudaGetLastError()));
        cudaGetLastError();
        return nullptr;
    }
    q8_1_quantize(x, xq[slot][dev], n_in, st);
    return xq[slot][dev];
}

// a T_Q8_PACK slice as chonk_q8_pack.cuh's view: the int8 plane then the block-scale plane (q8_pack_carve splits
// one allocation at nblocks * 32 bytes, which is how Forward's ctor lays the per-card arena out)
q8_pack_view pack_view(const Lin& L) {
    return q8_pack_carve(const_cast<void*>(L.w), L.n_out * (L.n_in / Q8P_QK));
}

// matvec with the activation already quantized (one q8_1_quantize per activation instead of one per tensor)
void matvec_q(const Lin& L, const q8_1_block* xq, float* y, cudaStream_t st) {
    if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0) bad("matvec_q on an empty slice");
    if (L.type == T_Q8_0) {
        q8_0_matvec_dp4a((const q8_0_block*) L.w, const_cast<q8_1_block*>(xq), y, (int) L.n_out, (int) L.n_in, st);
    } else if (L.type == T_Q8_PACK) {
        q8_pack_matvec_dp4a(pack_view(L), xq, y, (int) L.n_out, (int) L.n_in, st);
    } else {
        bad("matvec_q of a " + type_name(L.type) + " tensor");
    }
}

void matvec(const Lin& L, const float* x, float* y, cudaStream_t st) {
    if (L.w == nullptr || L.n_out <= 0 || L.n_in <= 0) bad("matvec on an empty slice");
    if (L.type == T_MXFP4) {
        // the half2 kernel stages the activation in shared memory: 6x the f32/dp4a paths on this shape
        mxfp4_matvec_half2((const mxfp4_block*) L.w, x, y, (int) L.n_out, (int) L.n_in, st);
        return;
    }
    if (L.type == T_Q8_PACK && L.n_in <= N &&
        q8_pack_matvec_quant(pack_view(L), x, y, (int) L.n_out, (int) L.n_in, st)) {
        return;
    }
    q8_1_block* xq = quant_act(x, (int) L.n_in, st);
    if (xq != nullptr && L.type == T_Q8_0) {
        q8_0_matvec_dp4a((const q8_0_block*) L.w, xq, y, (int) L.n_out, (int) L.n_in, st);
        return;
    }
    if (L.type == T_Q8_PACK) {
        if (xq != nullptr) {
            q8_pack_matvec_dp4a(pack_view(L), xq, y, (int) L.n_out, (int) L.n_in, st);
        } else {
            // n_in past the q8_1 scratch (the dense FFN's down projection): packed weights, f32 activation, the
            // same fmaf order q8_0_matvec would have run
            q8_pack_matvec_f32(pack_view(L), x, y, (int) L.n_out, (int) L.n_in, st);
        }
        return;
    }
    if (L.type == T_Q8_0) {
        q8_0_matvec((const q8_0_block*) L.w, x, y, (int) L.n_out, (int) L.n_in, st);
    } else if (L.type == T_MXFP4) {
        mxfp4_matvec((const mxfp4_block*) L.w, x, y, (int) L.n_out, (int) L.n_in, st);
    } else {
        bad("matvec of a " + type_name(L.type) + " tensor (" + std::to_string((long long) L.n_out) + " x " +
            std::to_string((long long) L.n_in) + "): this path reads Q8_0 and MXFP4");
    }
}

// expert matvec with the activation already quantized (the 10 experts share one latent)
void expert_matvec_q(const Lin& L, int64_t stride, int expert, const q8_1_block* xq, float* y, cudaStream_t st) {
    const uint8_t* base = (const uint8_t*) L.w + (size_t) expert * (size_t) stride;
    if (L.type == T_Q8_0) {
        q8_0_matvec_dp4a((const q8_0_block*) base, const_cast<q8_1_block*>(xq), y, (int) L.n_out, (int) L.n_in, st);
    } else {
        bad("expert_matvec_q of a " + type_name(L.type) + " tensor");
    }
}

// one expert's block of a stacked-expert tensor: `stride` bytes between experts
void expert_matvec(const Lin& L, int64_t stride, int expert, const float* x, float* y, cudaStream_t st) {
    const uint8_t* base = (const uint8_t*) L.w + (size_t) expert * (size_t) stride;
    if (L.type == T_MXFP4) {
        mxfp4_matvec_half2((const mxfp4_block*) base, x, y, (int) L.n_out, (int) L.n_in, st);
        return;
    }
    q8_1_block* xq = quant_act(x, (int) L.n_in, st);
    if (L.type == T_MXFP4) {
        mxfp4_matvec((const mxfp4_block*) base, x, y, (int) L.n_out, (int) L.n_in, st);
    } else if (L.type == T_Q8_0) {
        q8_0_matvec((const q8_0_block*) base, x, y, (int) L.n_out, (int) L.n_in, st);
    } else {
        bad("expert matvec of a " + type_name(L.type) + " tensor: this path reads MXFP4 and Q8_0");
    }
}

// ---- the packed Q8_0 arena: CHONK_NOPACK's second arena ----------------------------------------------------------
// A 34-byte block's qs starts at 4k+2, which is never 128-bit aligned, so the packed 32+4 copy (chonk_q8_pack.cuh)
// is what lets a matvec read the weights with uint4 loads. The loader packs those slices on the host as it stages
// them (chonk_plan.hpp's TensorPlan::pack), so this arena and pass are the 34-byte A/B path: with CHONK_NOPACK the
// plan holds ggml blocks and every Q8_0 slice a matvec reads is copied into one arena per card here, once. The
// loader compacts each slice (a COLS slice row by row into ncols/32 blocks, a ROWS slice block by block), so a slice
// is always n_out rows of n_in/32 contiguous 34-byte blocks and one contiguous q8_pack pass covers it: there is no
// strided source to walk here.
//
// Two Q8_0 readers stay on the 34-byte layout, both because their kernel is written for that row: the GDN layers'
// wq / three wk / three wv / wg / ssm_alpha / ssm_beta, which the single descriptor launch of chonk_gdp_mixer.cuh
// reads (the descriptors hold the arena pointers), and the head's output.weight slice (chonk_head.cuh streams the
// 34-byte row at 861 GB/s, so a +5.9%-byte packed copy would cost bytes for no gain there).
void card_q8_lins(std::vector<LayerW>& ws, std::vector<Lin*>& v) {
    v.clear();
    auto add = [&](Lin& L) {
        if (L.w != nullptr && L.n_out > 0 && L.type == T_Q8_0) v.push_back(&L);
    };
    for (LayerW& w : ws) {
        add(w.wo);           // the mixer's output projection: matvec on both layer kinds
        if (w.is_attn) {
            add(w.wq);
            add(w.wk);
            add(w.wv);
        }
        add(w.ffn_up);       // the dense FFN
        add(w.ffn_down);
        add(w.latent_down);  // the MoE latent, its up projection and the shared expert
        add(w.latent_up);
        add(w.up_sh);
        add(w.down_sh);
    }
}

// Pack them into one arena: a slice starts 32 bytes after the previous one's end (the qs plane's uint4 loads need
// 16), and its scale plane sits nblocks * 32 bytes past its start. base is the allocation, the return its bytes.
int64_t pack_card_q8(std::vector<Lin*>& v, void*& base, cudaStream_t st) {
    std::vector<int64_t> nb(v.size()), off(v.size());
    int64_t total = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        nb[i] = v[i]->n_out * (v[i]->n_in / Q8P_QK);
        total = (total + 31) & ~(int64_t) 31;
        off[i] = total;
        total += (int64_t) q8_pack_bytes(nb[i]);
    }
    if (total == 0) return 0;
    ck(cudaMalloc(&base, (size_t) total), "cudaMalloc packed q8");
    uint8_t* arena = (uint8_t*) base;
    for (size_t i = 0; i < v.size(); ++i) {
        void* dst = arena + off[i];
        q8_pack((const q8_0_block*) v[i]->w, q8_pack_carve(dst, nb[i]), nb[i], st);
        v[i]->w = dst;
        v[i]->type = T_Q8_PACK;
    }
    return total;
}

float* dev_alloc(int dev, int64_t n) {
    ck(cudaSetDevice(dev), "cudaSetDevice");
    void* p = nullptr;
    ck(cudaMalloc(&p, (size_t) n * sizeof(float)), "cudaMalloc");
    ck(cudaMemset(p, 0, (size_t) n * sizeof(float)), "cudaMemset");
    return (float*) p;
}

// a small F32 vector's bytes in the GGUF mapping: the loader packs tensors back to back, so a vector that follows
// an 18-byte F16 hc mix sits on a 2-byte boundary and cannot be read as floats where the loader put it
const float* f32_src(const Gguf& g, const std::string& name, int64_t n) {
    const Tensor& t = g.t(name);
    if (t.type != T_F32 || t.ne[0] != n || t.nrows() != 1)
        bad(name + " is not F32 [" + std::to_string((long long) n) + "]");
    return (const float*) t.data;
}

Lin rows_lin(const Loaded& l, int c, const Gguf& g, const std::string& name) {
    const TensorRef* r = find(l, c, name);
    if (!r) bad("card " + std::to_string(c) + " holds no " + name);
    const Tensor& t = g.t(name);
    Lin L;
    L.w = r->ptr;
    L.n_out = r->nrows;
    L.n_in = t.ne[0];
    L.type = r->packed ? T_Q8_PACK : t.type;   // the loader holds a packed slice in the 32+4 layout
    L.row0 = r->row0;
    return L;
}

Lin cols_lin(const Loaded& l, int c, const Gguf& g, const std::string& name) {
    const TensorRef* r = find(l, c, name);
    if (!r) bad("card " + std::to_string(c) + " holds no " + name);
    const Tensor& t = g.t(name);
    Lin L;
    L.w = r->ptr;
    L.n_out = t.ne[1];
    L.n_in = r->ncols;
    L.type = r->packed ? T_Q8_PACK : t.type;   // the loader holds a packed slice in the 32+4 layout
    L.col0 = r->col0;
    return L;
}

void need(const Lin& L, int64_t n_out, int64_t n_in, const std::string& what) {
    if (L.n_out != n_out || L.n_in != n_in)
        bad(what + ": the card holds " + std::to_string((long long) L.n_out) + " x " +
            std::to_string((long long) L.n_in) + ", expected " + std::to_string((long long) n_out) + " x " +
            std::to_string((long long) n_in));
}

// The ring's device-resident state (chonk_ring.cuh): the tag word every exchange advances, and the per-slot arrival
// counters a multi-block exchange uses. Allocated with the cards' buffers, so a capture never meets a cudaMalloc, and
// never freed: 12 bytes a device for the process.
struct RingDev {
    unsigned* tagw = nullptr;   // [1] the last exchange's tag; the next exchange takes it + 1
    unsigned* cnt = nullptr;    // [2] per-slot arrival counters (reached only with more than one block)
};
RingDev g_ring[MAX_DEVS];

void ring_dev_init(int dev) {
    if (g_ring[dev].tagw != nullptr) return;
    cudaSetDevice(dev);
    ck(cudaMalloc((void**) &g_ring[dev].tagw, sizeof(unsigned)), "ring tagw");
    ck(cudaMalloc((void**) &g_ring[dev].cnt, 2 * sizeof(unsigned)), "ring cnt");
    ck(cudaMemset(g_ring[dev].tagw, 0, sizeof(unsigned)), "ring tagw init");
    ck(cudaMemset(g_ring[dev].cnt, 0, 2 * sizeof(unsigned)), "ring cnt init");
}

// The fused consumers of chonk_elem_ring.cuh keep their flags and their tag base in the same per-card allocation as the
// dev_seq exchange's two tag words, so nothing new is allocated or freed: [0..1] the latter's, [2..3] the fused path's
// flag slots (one per tag parity), [4] the token's base tag.
constexpr int RING_FLAG_WORDS = 5;
constexpr int RING_FUSED_FLAG = 2;
constexpr int RING_FUSED_TAGW = 4;

}  // namespace

Forward::Forward(const Gguf& g, const Geometry& geo, const CardPlan& plan, const std::vector<int>& devs, int max_pos)
    : g_(g), geo_(geo), max_pos_(max_pos) {
    if ((int) devs.size() != plan.ncard) bad("the plan is for another card count");
    if (geo_.n_embd != N) bad("embedding " + std::to_string(geo_.n_embd) + ", this forward is written for " + std::to_string(N));
    if (geo_.n_exp != CHONK_ROUTER_EXPERTS || geo_.n_topk != CHONK_ROUTER_TOPK)
        bad("this forward's router kernel is written for 512 experts, top 10");
    if (geo_.n_ssm_groups != 24 || geo_.n_latent != LAT) bad("this forward is written for 24 groups and a 768 latent");
    if (max_pos < 1 || max_pos > geo.ctx_train)
        bad("max_pos " + std::to_string(max_pos) + " outside 1.." + std::to_string(geo.ctx_train));
    for (int l = 0; l < geo.n_layer; ++l) n_attn_ += (geo.kinds[(size_t) l] & ATTN) != 0;

    const Tensor& te = g_.t("token_embd.weight");
    if (te.type != T_Q8_0) bad("token_embd.weight is " + type_name(te.type) + ", the embedding read is Q8_0");

    ld_ = load_cards(plan, devs);
    const int nc = (int) ld_.cards.size();
    cards_.resize((size_t) nc);
    lw_.resize((size_t) nc);
    v0_.assign((size_t) nc, 0);
    gdp_blocks_.assign((size_t) nc * geo_.n_layer, 0);
    vn_.assign((size_t) nc, 0);
    head_read_.assign((size_t) nc, nullptr);
    out_norm_.assign((size_t) nc, nullptr);
    output_.resize((size_t) nc);

    ck(cudaHostAlloc((void**) &h_emb_, (size_t) N * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc emb");
    peer_ = nc == 2;
    // the loader already packed the matvec slices (the plan's TensorPlan::pack): no second arena, no repack pass
    bool q8_prepacked = false;
    for (const TensorPlan& tp : plan.tensors) q8_prepacked = q8_prepacked || tp.pack;

    for (int c = 0; c < nc; ++c) {
        CardState& b = cards_[(size_t) c];
        b.card = c;
        b.dev = ld_.cards[(size_t) c].dev;
        // the rows (or columns) of a 32-value-unit split this card holds
        auto split_n = [&](int64_t total, int64_t unit) -> int64_t {
            const int64_t units = total / unit, q = units / nc, r = units % nc;
            return (q + (c < r ? 1 : 0)) * unit;
        };
        // this card's groups and query heads come from the plan's row slices: the first GDN layer and the first
        // attention layer name them (the split is the same unit range in every layer of that kind)
        for (int l = 0; l < geo_.n_layer; ++l) {
            const std::string qn = "blk." + std::to_string(l) + ".attn_q.weight";
            if ((geo_.kinds[(size_t) l] & ATTN) != 0) {
                if (b.nhead == 0) {
                    const Lin wq = rows_lin(ld_, c, g_, qn);
                    b.nhead = (int) (wq.n_out / CHONK_ATTN_HDIM);
                    b.head0 = (int) (wq.row0 / CHONK_ATTN_HDIM);
                }
            } else if (b.ngroup == 0) {
                const Lin wq = rows_lin(ld_, c, g_, qn);
                b.ngroup = (int) (wq.n_out / S);
                b.group0 = (int) (wq.row0 / S);
            }
        }
        if (b.ngroup <= 0 || b.nhead <= 0) bad("card " + std::to_string(c) + ": the plan holds no groups or heads");
        b.ld = (int64_t) b.ngroup * GCH;
        b.kbase = (int64_t) b.ngroup * S;
        b.vbase = (int64_t) b.ngroup * S + 3 * (int64_t) b.ngroup * S;
        // Every small F32 vector (the norms, the hc read/write vectors and mixes, the router's bias) and the gathered
        // conv/norm weights live in this card's own 16-byte-aligned arena: `Lay` is one layer's slots in it, `stride`
        // their size, and everything is built on the host in `sh` and copied to the card once.
        struct Lay {
            int64_t mix_a, mix_f, hc_ar, hc_aw, hc_fr, hc_fw, hc_mr, an, fn, pen, rn, rb, cw, sn;
        };
        int64_t cur = 0;
        auto take = [&](int64_t n) {
            cur = (cur + 3) & ~(int64_t) 3;
            const int64_t off = cur;
            cur += n;
            return off;
        };
        Lay L{};
        L.mix_a = take(9);
        L.mix_f = take(9);
        L.hc_ar = take(3);
        L.hc_aw = take(3);
        L.hc_fr = take(3);
        L.hc_fw = take(3);
        L.hc_mr = take(3);
        L.an = take(N);
        L.fn = take(N);
        L.pen = take(N);
        L.rn = take(LAT);
        L.rb = take(geo_.n_exp);
        L.cw = take(4 * b.ld);
        L.sn = take(LAT);
        const int64_t stride = take(0);                 // one layer's block, in floats
        cur = (int64_t) geo_.n_layer * stride;          // every layer's block, then the head's two vectors
        const int64_t head_off = take(3), on_off = take(N);
        const int64_t small_n = cur;
        std::vector<float> sh((size_t) small_n, 0.0f);   // the arena, before it goes to the card
        ck(cudaSetDevice(b.dev), "cudaSetDevice");
        ck(cudaStreamCreate(&b.stream), "cudaStreamCreate");
        // the router's score scratch, allocated here and never inside the token: that call runs under graph
        // capture, which refuses a cudaMalloc (chonk_graph.cuh:20-32)
        chonk_router_reserve(1, geo_.n_exp);   // token() always passes n_tok 1; rows() owns its own prob/sel
        // the GDN step's shared memory needs the opt-in on every device it runs on: cudaFuncSetAttribute records a
        // per-(function, device) limit, so a one-shot setup covers only the device current at its first call
        for (const void* fn : {(const void*) gdp_groups_step_kernel}) {
            ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int) ((std::size_t) kGdpS * (kGdpS + 1) * sizeof(float))),
               "gdp shared memory");
        }
        ck(cudaFuncSetAttribute((const void*) gdpfast::gdp_groups_fast_st_kernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gdpfast::kStagedSmem),
           "gdp staged shared memory");

        b.x = dev_alloc(b.dev, 3 * N);
        b.xalt = dev_alloc(b.dev, 3 * N);
        ck(cudaMalloc((void**) &b.xq0, (size_t) (N / Q8_0_QK) * sizeof(q8_1_block)), "xq0");
        ck(cudaMalloc((void**) &b.xq1, (size_t) (N / Q8_0_QK) * sizeof(q8_1_block)), "xq1");
        b.m = dev_alloc(b.dev, N);
        b.cur = dev_alloc(b.dev, N);
        b.sc = dev_alloc(b.dev, N);
        b.upd = dev_alloc(b.dev, N);
        b.ln = dev_alloc(b.dev, LAT);
        b.latent = dev_alloc(b.dev, LAT);
        b.accum = dev_alloc(b.dev, LAT);
        b.eout = dev_alloc(b.dev, LAT);
        b.gu = dev_alloc(b.dev, 6144);
        b.q = dev_alloc(b.dev, CHONK_ATTN_HEADS * CHONK_ATTN_HDIM);
        b.k = dev_alloc(b.dev, CHONK_ATTN_HDIM);
        b.v = dev_alloc(b.dev, CHONK_ATTN_HDIM);
        b.att = dev_alloc(b.dev, CHONK_ATTN_HEADS * CHONK_ATTN_HDIM);
        b.alph = dev_alloc(b.dev, 24);
        b.bet = dev_alloc(b.dev, 72);
        b.zg = dev_alloc(b.dev, LAT);
        b.gdp_y = dev_alloc(b.dev, LAT);
        ck(cudaMalloc((void**) &b.gdp_yq, (size_t) (LAT / Q8_0_QK) * sizeof(q8_1_block)), "gdp_yq");
        b.gdp_mixed = dev_alloc(b.dev, 4 * b.ld);
        ck(cudaMalloc((void**) &b.ring_send, 2 * (size_t) N * sizeof(float)), "ring_send");
        ck(cudaMalloc((void**) &b.ring_flag, RING_FLAG_WORDS * sizeof(unsigned)), "ring_flag");
        ring_dev_init(b.dev);   // the ring's tag word and arrival counters, before any capture could want them
        ck(cudaMalloc((void**) &b.gdp_gates, (size_t) geo_.n_layer * 2 * geo_.n_ssm_groups * sizeof(float)),
           "gdp_gates");
        ck(cudaMalloc(&b.gdp_desc, (size_t) geo_.n_layer * 10 * sizeof(gdpmix::GdpMixDesc)), "gdp_desc");
        ck(cudaMalloc((void**) &b.att_ws, chonk_attn_mma_workspace(1, CHONK_DSA_TOPK / ATTN_MMA_CH)), "att_ws");
        ck((cudaError_t) chonk_attn_mma_init(), "attn mma smem");   // per device: the header's static init covers only one
        ck((cudaError_t) chonk_attn_gather_mma_init(), "attn gather smem");
        ck(cudaMalloc((void**) &b.moe_gu, moe_fused_gu_floats(geo_.n_ff_exp, geo_.n_topk) * sizeof(float)), "moe_gu");
        ck(cudaMalloc((void**) &b.moe_y, moe_fused_y_floats(LAT, geo_.n_topk) * sizeof(float)), "moe_y");
        ck(cudaMalloc((void**) &b.moe_tickets, moe_down_blocks(LAT) * sizeof(int)), "moe_tickets");
        ck(cudaMemset(b.ring_flag, 0, RING_FLAG_WORDS * sizeof(unsigned)), "ring_flag init");
        ck(cudaMemset(b.ring_send, 0, 2 * (size_t) N * sizeof(float)), "ring_send init");
        for (int d = 0; d < nc; ++d) {
            if (d == c) continue;
            const cudaError_t e = cudaDeviceEnablePeerAccess(ld_.cards[(size_t) d].dev, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) peer_ = false;
            cudaGetLastError();
        }
        b.small = dev_alloc(b.dev, small_n);
        b.routers = dev_alloc(b.dev, (int64_t) geo_.n_moe * geo_.n_exp * N);
        int moe_slot = 0;
        // each attention layer has its own KV cache, kept across tokens
        const size_t cache_elems = (size_t) n_attn_ * chonk_attn_cache_elems(max_pos_);
        ck(cudaMalloc((void**) &b.kc, cache_elems * sizeof(__half)), "cudaMalloc kc");
        ck(cudaMalloc((void**) &b.vc, cache_elems * sizeof(__half)), "cudaMalloc vc");
        ck(cudaMemset(b.kc, 0, cache_elems * sizeof(__half)), "cudaMemset kc");
        ck(cudaMemset(b.vc, 0, cache_elems * sizeof(__half)), "cudaMemset vc");
        ck(cudaMalloc((void**) &b.ids, 10 * sizeof(int)), "cudaMalloc ids");
        ck(cudaMalloc((void**) &b.wts, 10 * sizeof(float)), "cudaMalloc wts");

        // DSA: one f32 key cache per attention layer; the indexer's weights dequantized once; one scratch set
        b.idx_kc = dev_alloc(b.dev, (int64_t) n_attn_ * max_pos_ * CHONK_DSA_KEYDIM);
        ck(cudaMemset(b.idx_kc, 0, (size_t) n_attn_ * max_pos_ * CHONK_DSA_KEYDIM * sizeof(float)), "memset idx_kc");
        constexpr int64_t IDX_FLOATS = (int64_t) CHONK_DSA_KEYDIM * N + (int64_t) CHONK_DSA_QDIM * N +
                                       (int64_t) CHONK_DSA_QHEADS * N + 2 * (int64_t) N + 2 * (int64_t) CHONK_DSA_KEYDIM;
        b.idx_w = dev_alloc(b.dev, (int64_t) n_attn_ * IDX_FLOATS);
        b.dsa_work = dev_alloc(b.dev, (int64_t) chonk_dsa_workspace_floats(max_pos_));
        b.dsa_mask = dev_alloc(b.dev, max_pos_);
        ck(cudaMalloc((void**) &b.dsa_ids, CHONK_DSA_TOPK * sizeof(int)), "cudaMalloc dsa_ids");
        ck(cudaMalloc((void**) &b.dsa_n, sizeof(int)), "cudaMalloc dsa_n");

        // each GDN layer has its own conv window and recurrent state, kept across tokens
        b.win = dev_alloc(b.dev, (int64_t) geo_.n_layer * 4 * b.ld);
        b.hist = dev_alloc(b.dev, (int64_t) geo_.n_layer * 3 * b.ld);
        b.state = dev_alloc(b.dev, (int64_t) geo_.n_layer * b.ngroup * GS);

        // the local vocabulary rows (the head split follows the same run_lo the plan uses)
        const Tensor& out = g_.t("output.weight");
        {
            int64_t lo = 0, hi = 0;
            const int64_t q = out.ne[1] / nc, r = out.ne[1] % nc;
            lo = c * q + (c < r ? c : r);
            hi = (c + 1) * q + (c + 1 < r ? (c + 1) : r);
            v0_[(size_t) c] = lo;
            vn_[(size_t) c] = hi - lo;
            b.logits = dev_alloc(b.dev, hi - lo);
            b.best_v = dev_alloc(b.dev, 1);
            b.best_i = (int*) dev_alloc(b.dev, 1);
            // the sampler's lists (src/chonk_topk.cuh): this card's chunks, and on card 0 every card's for the merge
            b.tkv = dev_alloc(b.dev, (int64_t) CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N);
            b.tki = (int*) dev_alloc(b.dev, (int64_t) CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N);
            ck(cudaMalloc((void**) &b.tkerr, sizeof(unsigned)), "cudaMalloc tkerr");
            if (c == 0) {
                b.mgv = dev_alloc(b.dev, (int64_t) nc * CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N);
                b.mgi = (int*) dev_alloc(b.dev, (int64_t) nc * CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N);
            }
        }

        // every layer's tensors, and the gathered small weights
        lw_[(size_t) c].resize((size_t) geo_.n_layer);
        for (int l = 0; l < geo_.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerW& w = lw_[(size_t) c][(size_t) l];
            const int64_t base = (int64_t) l * stride;
            auto at = [&](int64_t off) { return sh.data() + base + off; };
            auto dptr = [&](int64_t off) { return b.small + base + off; };
            w.kind = geo_.kinds[(size_t) l];
            w.is_attn = (w.kind & ATTN) != 0;
            w.attn_norm = dptr(L.an);
            std::memcpy(at(L.an), f32_src(g_, p + "attn_norm.weight", N), (size_t) N * sizeof(float));
            w.hc_attn_read = dptr(L.hc_ar);
            std::memcpy(at(L.hc_ar), f32_src(g_, p + "hc_attn_read.weight", 3), 3 * sizeof(float));
            w.hc_attn_write = dptr(L.hc_aw);
            std::memcpy(at(L.hc_aw), f32_src(g_, p + "hc_attn_write.weight", 3), 3 * sizeof(float));
            w.hc_attn_mix = dptr(L.mix_a);
            {
                const Tensor& t = g_.t(p + "hc_attn_mix.weight");
                if (t.type != T_F16 || t.nbytes != 18) bad(p + "hc_attn_mix.weight is not F16 3x3");
                const uint16_t* src = (const uint16_t*) t.data;
                float* dst = at(L.mix_a);
                for (int i = 0; i < 9; ++i) dst[i] = q8_0_f16_to_f32(src[i]);
            }
            if (w.is_attn) {
                // the indexer's Q8_0 weights and F32 norms, f32 on the card: every attention layer in order
                int idx_slot = 0;
                for (int ll = 0; ll < l; ++ll) idx_slot += (geo_.kinds[(size_t) ll] & ATTN) != 0;
                float* iw = b.idx_w + (int64_t) idx_slot * IDX_FLOATS;
                w.idx_kc = b.idx_kc + (int64_t) idx_slot * max_pos_ * CHONK_DSA_KEYDIM;
                std::vector<float> hiw((size_t) IDX_FLOATS, 0.f);   // built on the host, then copied once
                auto deq = [&](const std::string& tn, int64_t rows, int64_t cols, float* dst) {
                    const Tensor& t = g_.t(tn);
                    if (t.type != T_Q8_0) bad(tn + " is " + type_name(t.type) + ", the indexer read is Q8_0");
                    for (int64_t r = 0; r < rows; ++r)
                        q8_0_dequant_row((const q8_0_block*) (t.data + (size_t) r * t.row_bytes()), dst + r * cols,
                                         (int) cols);
                };
                float* h_qb = hiw.data() + CHONK_DSA_KEYDIM * N;
                float* h_pr = h_qb + CHONK_DSA_QDIM * N;
                float* h_gq = h_pr + CHONK_DSA_QHEADS * N;
                float* h_bq = h_gq + N;
                float* h_gk = h_bq + N;
                float* h_bk = h_gk + CHONK_DSA_KEYDIM;
                deq(p + "indexer.attn_k.weight", CHONK_DSA_KEYDIM, N, hiw.data());
                deq(p + "indexer.attn_q_b.weight", CHONK_DSA_QDIM, N, h_qb);
                deq(p + "indexer.proj.weight", CHONK_DSA_QHEADS, N, h_pr);
                std::memcpy(h_gq, f32_src(g_, p + "indexer.q_norm.weight", N), (size_t) N * sizeof(float));
                std::memcpy(h_bq, f32_src(g_, p + "indexer.q_norm.bias", N), (size_t) N * sizeof(float));
                std::memcpy(h_gk, f32_src(g_, p + "indexer.k_norm.weight", CHONK_DSA_KEYDIM),
                            (size_t) CHONK_DSA_KEYDIM * sizeof(float));
                std::memcpy(h_bk, f32_src(g_, p + "indexer.k_norm.bias", CHONK_DSA_KEYDIM),
                            (size_t) CHONK_DSA_KEYDIM * sizeof(float));
                ck(cudaMemcpy(iw, hiw.data(), (size_t) IDX_FLOATS * sizeof(float), cudaMemcpyHostToDevice),
                   "idx weights");
                w.idx.wk = iw;
                w.idx.wq_b = iw + CHONK_DSA_KEYDIM * N;
                w.idx.wproj = w.idx.wq_b + CHONK_DSA_QDIM * N;
                w.idx.gq = w.idx.wproj + CHONK_DSA_QHEADS * N;
                w.idx.bq = w.idx.gq + N;
                w.idx.gk = w.idx.bq + N;
                w.idx.bk = w.idx.gk + CHONK_DSA_KEYDIM;
                w.wq = rows_lin(ld_, c, g_, p + "attn_q.weight");
                w.wk = rows_lin(ld_, c, g_, p + "attn_k.weight");
                w.wv = rows_lin(ld_, c, g_, p + "attn_v.weight");
                w.wo = cols_lin(ld_, c, g_, p + "attn_output.weight");
                need(w.wq, (int64_t) b.nhead * CHONK_ATTN_HDIM, N, p + "attn_q.weight");
                need(w.wk, CHONK_ATTN_HDIM, N, p + "attn_k.weight");
                need(w.wv, CHONK_ATTN_HDIM, N, p + "attn_v.weight");
                need(w.wo, N, (int64_t) b.nhead * CHONK_ATTN_HDIM, p + "attn_output.weight");
            } else {
                w.wq = rows_lin(ld_, c, g_, p + "attn_q.weight");
                need(w.wq, (int64_t) b.ngroup * S, N, p + "attn_q.weight");
                const std::vector<const TensorRef*> ks = find_all(ld_, c, p + "attn_k.weight");
                const std::vector<const TensorRef*> vs = find_all(ld_, c, p + "attn_v.weight");
                if (ks.size() != 3 || vs.size() != 3) bad(p + "attn_k/v.weight: expected three segments a card");
                for (int r = 0; r < 3; ++r) {
                    w.wk_seg[r] = Lin{ks[(size_t) r]->ptr, ks[(size_t) r]->nrows, N, g_.t(p + "attn_k.weight").type};
                    w.wv_seg[r] = Lin{vs[(size_t) r]->ptr, vs[(size_t) r]->nrows, N, g_.t(p + "attn_v.weight").type};
                    need(w.wk_seg[r], (int64_t) b.ngroup * S, N, p + "attn_k.weight");
                    need(w.wv_seg[r], (int64_t) b.ngroup * kGdpV, N, p + "attn_v.weight");
                }
                w.wg = rows_lin(ld_, c, g_, p + "attn_gate.weight");
                need(w.wg, (int64_t) b.ngroup * kGdpV, N, p + "attn_gate.weight");
                w.wo = cols_lin(ld_, c, g_, p + "attn_output.weight");
                need(w.wo, N, (int64_t) b.ngroup * kGdpV, p + "attn_output.weight");
                w.alpha_w = rows_lin(ld_, c, g_, p + "ssm_alpha.weight");
                w.beta_w = rows_lin(ld_, c, g_, p + "ssm_beta.weight");
                need(w.alpha_w, geo_.n_ssm_groups, N, p + "ssm_alpha.weight");
                need(w.beta_w, 3LL * geo_.n_ssm_groups, N, p + "ssm_beta.weight");

                const float* a_src = f32_src(g_, p + "ssm_a.weight", geo_.n_ssm_groups);
                const float* dt_src = f32_src(g_, p + "ssm_dt.bias", geo_.n_ssm_groups);
                for (int gl = 0; gl < b.ngroup; ++gl) {
                    const int gg = b.group0 + gl;
                    w.a[gl] = a_src[gg];
                    w.dt[gl] = dt_src[gg];
                }
                // the batch GDN step reads dt and a from the card, not the host: [layer][2][24], dt then a
                {
                    std::vector<float> gdt((size_t) 2 * geo_.n_ssm_groups, 0.f);
                    for (int gl = 0; gl < b.ngroup; ++gl) {
                        gdt[(size_t) gl] = w.dt[gl];
                        gdt[(size_t) geo_.n_ssm_groups + gl] = w.a[gl];
                    }
                    ck(cudaMemcpy(b.gdp_gates + (int64_t) l * 2 * geo_.n_ssm_groups, gdt.data(),
                                  (size_t) 2 * geo_.n_ssm_groups * sizeof(float), cudaMemcpyHostToDevice),
                       "gdp gates");
                }
                // ssm_conv1d and ssm_norm at this card's groups, in the compact [q | k x3 | v x3] row layout
                const Tensor& cw = g_.t(p + "ssm_conv1d.weight");
                if (cw.type != T_F32 || cw.ne[0] != kGdpConv) bad(p + "ssm_conv1d.weight is not F32 [4][channels]");
                const float* cws = (const float*) cw.data;
                float* cwd = at(L.cw);
                for (int gl = 0; gl < b.ngroup; ++gl) {
                    const int gg = b.group0 + gl;
                    for (int i = 0; i < S; ++i) {
                        for (int t = 0; t < kGdpConv; ++t)
                            cwd[t * b.ld + gl * S + i] = cws[(size_t) (gg * S + i) * kGdpConv + t];
                    }
                    for (int r = 0; r < kGdpR; ++r) {
                        for (int i = 0; i < S; ++i) {
                            const int ch = geo_.n_ssm_groups * S + r * (geo_.n_ssm_groups * S) + gg * S + i;
                            for (int t = 0; t < kGdpConv; ++t)
                                cwd[t * b.ld + b.kbase + r * ((int64_t) b.ngroup * S) + gl * S + i] =
                                    cws[(size_t) ch * kGdpConv + t];
                        }
                    }
                    for (int r = 0; r < kGdpR; ++r) {
                        for (int j = 0; j < kGdpV; ++j) {
                            const int base = geo_.n_ssm_groups * S + kGdpR * (geo_.n_ssm_groups * S);
                            const int ch = base + r * (geo_.n_ssm_groups * kGdpV) + gg * kGdpV + j;
                            for (int t = 0; t < kGdpConv; ++t)
                                cwd[t * b.ld + b.vbase + r * ((int64_t) b.ngroup * kGdpV) + gl * kGdpV + j] =
                                    cws[(size_t) ch * kGdpConv + t];
                        }
                    }
                }
                const Tensor& sn = g_.t(p + "ssm_norm.weight");
                const float* sns = (const float*) sn.data;
                float* snd = at(L.sn);
                for (int gl = 0; gl < b.ngroup; ++gl)
                    for (int j = 0; j < kGdpV; ++j) snd[gl * kGdpV + j] = sns[(size_t) (b.group0 + gl) * kGdpV + j];
                w.conv_w = dptr(L.cw);
                w.ssm_norm = dptr(L.sn);
            }
            if ((w.kind & (DENSE | MOE)) != 0) {
                w.ffn_norm = dptr(L.fn);
                std::memcpy(at(L.fn), f32_src(g_, p + "ffn_norm.weight", N), (size_t) N * sizeof(float));
                w.hc_ffn_read = dptr(L.hc_fr);
                std::memcpy(at(L.hc_fr), f32_src(g_, p + "hc_ffn_read.weight", 3), 3 * sizeof(float));
                w.hc_ffn_write = dptr(L.hc_fw);
                std::memcpy(at(L.hc_fw), f32_src(g_, p + "hc_ffn_write.weight", 3), 3 * sizeof(float));
                w.hc_ffn_mix = dptr(L.mix_f);
                {
                    const Tensor& t = g_.t(p + "hc_ffn_mix.weight");
                    if (t.type != T_F16 || t.nbytes != 18) bad(p + "hc_ffn_mix.weight is not F16 3x3");
                    const uint16_t* src = (const uint16_t*) t.data;
                    float* dst = at(L.mix_f);
                    for (int i = 0; i < 9; ++i) dst[i] = q8_0_f16_to_f32(src[i]);
                }
            }
            if ((w.kind & DENSE) != 0) {
                const int64_t ff = split_n(geo_.ff_dense[(size_t) l], 32);
                w.ffn_up = rows_lin(ld_, c, g_, p + "ffn_up.weight");
                w.ffn_down = cols_lin(ld_, c, g_, p + "ffn_down.weight");
                need(w.ffn_up, ff, N, p + "ffn_up.weight");
                need(w.ffn_down, N, ff, p + "ffn_down.weight");
            }
            if ((w.kind & MOE) != 0) {
                w.moe_read = dptr(L.hc_mr);
                std::memcpy(at(L.hc_mr), f32_src(g_, p + "hc_moe_read.weight", 3), 3 * sizeof(float));
                w.pre_exp_norm = dptr(L.pen);
                std::memcpy(at(L.pen), f32_src(g_, p + "ffn_pre_exp_norm.weight", N), (size_t) N * sizeof(float));
                w.router = rows_lin(ld_, c, g_, p + "ffn_gate_inp.weight");
                need(w.router, geo_.n_exp, N, p + "ffn_gate_inp.weight");
                if (w.router.type != T_F32) bad(p + "ffn_gate_inp.weight is not F32");
                {
                    // the F32 router rows must be 4-byte aligned for a float load: the loader may leave them on a
                    // 2-byte boundary (an 18-byte F16 hc mix in front), so they are copied here
                    float* rw = b.routers + (int64_t) moe_slot * geo_.n_exp * N;
                    ck(cudaMemcpy(rw, g_.t(p + "ffn_gate_inp.weight").data,
                                  (size_t) geo_.n_exp * N * sizeof(float), cudaMemcpyHostToDevice), "router weights");
                    w.router.w = rw;
                    ++moe_slot;
                }
                std::memcpy(at(L.rb), f32_src(g_, p + "exp_probs_b.bias", geo_.n_exp), (size_t) geo_.n_exp * sizeof(float));
                w.router_bias = dptr(L.rb);
                w.latent_down = rows_lin(ld_, c, g_, p + "ffn_latent_down.weight");
                w.latent_up = rows_lin(ld_, c, g_, p + "ffn_latent_up.weight");
                need(w.latent_down, LAT, N, p + "ffn_latent_down.weight");
                {
                    // the latent up projection is split by output rows, in 32-value units
                    const int64_t units = N / 32, q = units / nc, r = units % nc;
                    const int64_t lo = c * q + (c < r ? c : r), hi = (c + 1) * q + ((c + 1) < r ? (c + 1) : r);
                    need(w.latent_up, (hi - lo) * 32, LAT, p + "ffn_latent_up.weight");
                    if (w.latent_up.row0 != lo * 32) bad(p + "ffn_latent_up.weight: the slice starts at the wrong row");
                }
                w.latent_up_row0 = w.latent_up.row0;
                w.routed_norm = dptr(L.rn);
                std::memcpy(at(L.rn), f32_src(g_, p + "ffn_routed_norm.weight", LAT), (size_t) LAT * sizeof(float));
                w.up_exps = rows_lin(ld_, c, g_, p + "ffn_up_exps.weight");
                w.down_exps = cols_lin(ld_, c, g_, p + "ffn_down_exps.weight");
                const Tensor& ue = g_.t(p + "ffn_up_exps.weight");
                const Tensor& de = g_.t(p + "ffn_down_exps.weight");
                const int64_t ff = split_n(geo_.n_ff_exp, 32);
                w.up_exps_stride = w.up_exps.n_out * (ue.ne[0] / 32) * 17;
                w.down_exps_stride = (int64_t) de.ne[1] * (w.down_exps.n_in / 32) * 17;
                if (ue.type != T_MXFP4 || de.type != T_MXFP4)
                    bad(p + "ffn_up/down_exps.weight are MXFP4 in this build");
                need(w.up_exps, ff, LAT, p + "ffn_up_exps.weight");
                need(w.down_exps, LAT, ff, p + "ffn_down_exps.weight");
                w.up_sh = rows_lin(ld_, c, g_, p + "ffn_up_shexp.weight");
                w.down_sh = cols_lin(ld_, c, g_, p + "ffn_down_shexp.weight");
                need(w.up_sh, ff, N, p + "ffn_up_shexp.weight");
                need(w.down_sh, N, ff, p + "ffn_down_shexp.weight");
                // keep the pre-pack pointers: the pack pass below rewrites the three Lins' w into the card's arena,
                // and these stay the 34-byte fallback moe_shared_slice uses when a slice is not packed
                w.up_sh_q8 = w.up_sh.w;
                w.down_sh_q8 = w.down_sh.w;
                w.lat_up_q8 = w.latent_up.w;
                {
                    MoeSharedSlice s{};   // shapes only; moe2_shapes_ok reads no pointer
                    s.up_rows = (int) w.up_sh.n_out;      s.up_in = (int) w.up_sh.n_in;
                    s.down_in = (int) w.down_sh.n_in;     s.down_out = (int) w.down_sh.n_out;
                    s.lat_rows = (int) w.latent_up.n_out; s.lat_in = (int) w.latent_up.n_in;
                    if (!moe2_shapes_ok((int) w.up_exps.n_out, LAT, s))
                        bad(p + "the shared expert's split does not fit the fused part 2");
                }
            }
        }
        for (int l = 0; l < geo_.n_layer; ++l) {
            const LayerW& w = lw_[(size_t) c][(size_t) l];
            if (w.is_attn || w.wq.w == nullptr) continue;
            float* row = b.win + (int64_t) l * 4 * b.ld + 3 * b.ld;
            gdpmix::GdpMixDesc d[10] = {};
            const uint32_t ty = T_Q8_0;
            d[0] = {(const q8_0_block*) w.wq.w, row, (int) w.wq.n_out, ty};
            for (int r = 0; r < 3; ++r)
                d[1 + r] = {(const q8_0_block*) w.wk_seg[r].w,
                            row + b.kbase + (int64_t) r * b.ngroup * S, (int) w.wk_seg[r].n_out, ty};
            for (int r = 0; r < 3; ++r)
                d[4 + r] = {(const q8_0_block*) w.wv_seg[r].w,
                            row + b.vbase + (int64_t) r * b.ngroup * kGdpV, (int) w.wv_seg[r].n_out, ty};
            d[7] = {(const q8_0_block*) w.wg.w, b.zg, (int) w.wg.n_out, ty};
            d[8] = {(const q8_0_block*) w.alpha_w.w, b.alph, (int) w.alpha_w.n_out, ty};
            d[9] = {(const q8_0_block*) w.beta_w.w, b.bet, (int) w.beta_w.n_out, ty};
            int blocks = 0;
            for (const auto& e : d) blocks += (e.n_out + gdpmix::kGdpMixWarps - 1) / gdpmix::kGdpMixWarps;
            gdp_blocks_[(size_t) c * geo_.n_layer + (size_t) l] = blocks;
            ck(cudaMemcpy((char*) b.gdp_desc + (size_t) l * 10 * sizeof(gdpmix::GdpMixDesc), d, sizeof d,
                          cudaMemcpyHostToDevice), "gdp desc");
        }
        std::memcpy(sh.data() + head_off, f32_src(g_, "hc_head_read.weight", 3), 3 * sizeof(float));
        std::memcpy(sh.data() + on_off, f32_src(g_, "output_norm.weight", N), (size_t) N * sizeof(float));
        head_read_[(size_t) c] = b.small + head_off;
        out_norm_[(size_t) c] = b.small + on_off;
        output_[(size_t) c] = rows_lin(ld_, c, g_, "output.weight");
        need(output_[(size_t) c], vn_[(size_t) c], N, "output.weight");
        ck(cudaMemcpy(b.small, sh.data(), (size_t) small_n * sizeof(float), cudaMemcpyHostToDevice), "small weights");

        // the 34-byte A/B: the loader left ggml blocks in the arena, so copy the matvec slices into a packed one (the
        // plan packs them itself otherwise, which leaves nothing here). Runs after the GDN descriptors are built, which
        // keep the 34-byte arena's pointers.
        if (!q8_prepacked) {
            std::vector<Lin*> q8l;
            card_q8_lins(lw_[(size_t) c], q8l);
            const int64_t q8bytes = pack_card_q8(q8l, b.q8p, b.stream);
            std::fprintf(stderr, "card %d: %zu q8 slices packed, %.1f MB\n", c, q8l.size(), (double) q8bytes / 1e6);
        }
    }

    (void) cudaGetLastError();   // clear any probe-style error (e.g. an optional smem opt-in) before the first token
    // the pinned host staging the cross-card sums go through
    hbytes_ = (int64_t) nc * 3072;
    ck(cudaHostAlloc((void**) &hpart_, (size_t) hbytes_ * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &hsum_, (size_t) 3072 * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
    // the fused exchanges' base tag for the token in flight: one 4-byte copy a card a token stages it on the device
    ck(cudaHostAlloc((void**) &h_tag_, sizeof(unsigned), cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &h_logits_, (size_t) geo_.n_vocab * sizeof(float), cudaHostAllocDefault),
       "cudaHostAlloc logits");
    ck(cudaHostAlloc((void**) &h_bv_, (size_t) nc * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &h_bi_, (size_t) nc * sizeof(int), cudaHostAllocDefault), "cudaHostAlloc");
    // the sampler's 512 B, the cards' topk error bits, and (without peer access) one card's lists on their way over
    ck(cudaHostAlloc((void**) &h_top_v_, CHONK_TOPK_N * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &h_top_i_, CHONK_TOPK_N * sizeof(int), cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &h_top_err_, (size_t) nc * sizeof(unsigned), cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &h_stg_v_, (size_t) CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N * sizeof(float),
                     cudaHostAllocDefault), "cudaHostAlloc");
    ck(cudaHostAlloc((void**) &h_stg_i_, (size_t) CHONK_TOPK_MAX_CHUNKS * CHONK_TOPK_N * sizeof(int),
                     cudaHostAllocDefault), "cudaHostAlloc");
}

Forward::~Forward() {
    if (hpart_ != nullptr) cudaFreeHost(hpart_);
    if (hsum_ != nullptr) cudaFreeHost(hsum_);
    if (h_tag_ != nullptr) cudaFreeHost(h_tag_);
    if (h_emb_ != nullptr) cudaFreeHost(h_emb_);
    if (h_logits_ != nullptr) cudaFreeHost(h_logits_);
    if (h_bv_ != nullptr) cudaFreeHost(h_bv_);
    if (h_bi_ != nullptr) cudaFreeHost(h_bi_);
    if (h_top_v_ != nullptr) cudaFreeHost(h_top_v_);
    if (h_top_i_ != nullptr) cudaFreeHost(h_top_i_);
    if (h_top_err_ != nullptr) cudaFreeHost(h_top_err_);
    if (h_stg_v_ != nullptr) cudaFreeHost(h_stg_v_);
    if (h_stg_i_ != nullptr) cudaFreeHost(h_stg_i_);
    for (const std::vector<char*>& ring : ckpt_)
        for (size_t c = 0; c < ring.size() && c < cards_.size(); ++c) {
            if (ring[c] == nullptr) continue;
            cudaSetDevice(cards_[c].dev);
            cudaFree(ring[c]);
        }
    for (CardState& b : cards_) {
        if (b.dev < 0) continue;
        cudaSetDevice(b.dev);
        float* bufs[] = {b.x, b.xalt, b.m, b.cur, b.sc, b.upd, b.ln, b.latent, b.accum, b.eout, b.gu, b.q, b.k, b.v,
                         b.att, b.alph, b.bet, b.zg, b.gdp_y, b.gdp_mixed, b.win, b.hist, b.state, b.logits,
                         b.small, b.routers, b.tkv, b.mgv};
        for (float* p : bufs)
            if (p != nullptr) cudaFree(p);
        for (void* p : {(void*) b.tki, (void*) b.mgi, (void*) b.tkerr, (void*) b.xq0, (void*) b.xq1})
            if (p != nullptr) cudaFree(p);
        if (b.q8p != nullptr) cudaFree(b.q8p);
        if (b.kc != nullptr) cudaFree(b.kc);
        if (b.vc != nullptr) cudaFree(b.vc);
        if (b.ids != nullptr) cudaFree(b.ids);
        if (b.wts != nullptr) cudaFree(b.wts);
        for (float* p : {b.idx_kc, b.idx_w, b.dsa_work, b.dsa_mask})
            if (p != nullptr) cudaFree(p);
        if (b.dsa_ids != nullptr) cudaFree(b.dsa_ids);
        if (b.dsa_n != nullptr) cudaFree(b.dsa_n);
        if (b.stream != nullptr) cudaStreamDestroy(b.stream);
    }
    release(ld_);
}

void Forward::use(int c) { ck(cudaSetDevice(cards_[(size_t) c].dev), "cudaSetDevice"); }

void Forward::sync() {
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaStreamSynchronize(b.stream), "cudaStreamSynchronize");
    }
}

// the cards' partials in upd[0..n): out goes back to every card's upd
void Forward::sum_across(int n) {
    const int nc = (int) cards_.size();
    if (n <= 0 || n > 3072) bad("sum_across: " + std::to_string(n));
    if (std::getenv("CHONK_NOSUM")) return;   // timing probe only
    if (peer_ && nc == 2) {
        // Device-side ring (chonk_ring.cuh): publish this card's partial into the slot for the exchange's tag, release
        // the tag into the peer's flag word, poll our own flag (a local read, not a poll across the link), then add
        // the peer's slot. One launch a card, no host blocking, and no host-side tag: the tag word lives on the device
        // and the kernel advances it, so both the shape and the tag are replayable. Measured on 2x V100-PCIE-32GB:
        // 9.3 us an exchange against 15.7 for the one-block kernel, and the forward's decode goes 91.5 -> 97.1 tok/s
        // (+6.2%) at bit-identical output (chonk_ring.cuh's header, tools/chonk_ring_test.cu).
        for (int c = 0; c < nc; ++c) {
            CardState& b = cards_[(size_t) c];
            CardState& p = cards_[(size_t) (1 - c)];
            cudaSetDevice(b.dev);
            ring_exchange(RING_SUM_CFG, b.upd, b.ring_send, p.ring_send, b.ring_flag, p.ring_flag, g_ring[b.dev].cnt,
                          g_ring[b.dev].tagw, 0, n, N, b.stream);
        }
        return;
    }
    // async D2H on each card's own stream, one event to wait for the copies: no full stream drain
    static cudaEvent_t ev[16] = {};
    for (int c = 0; c < nc; ++c) {
        CardState& b = cards_[(size_t) c];
        cudaSetDevice(b.dev);
        if (ev[b.dev] == nullptr) ck(cudaEventCreateWithFlags(&ev[b.dev], cudaEventDisableTiming), "sum event");
        ck(cudaMemcpyAsync(hpart_ + (int64_t) c * 3072, b.upd, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost,
                           b.stream), "sum_across D2H");
        ck(cudaEventRecord(ev[b.dev], b.stream), "sum event record");
    }
    for (int c = 0; c < nc; ++c) {
        cudaSetDevice(cards_[(size_t) c].dev);
        ck(cudaEventSynchronize(ev[cards_[(size_t) c].dev]), "sum event sync");
    }
    for (int i = 0; i < n; ++i) {
        float s = 0.0f;
        for (int c = 0; c < nc; ++c) s += hpart_[(int64_t) c * 3072 + i];
        hsum_[i] = s;
    }
    for (int c = 0; c < nc; ++c) {
        CardState& b = cards_[(size_t) c];
        cudaSetDevice(b.dev);
        ck(cudaMemcpyAsync(b.upd, hsum_, (size_t) n * sizeof(float), cudaMemcpyHostToDevice, b.stream),
           "sum_across H2D");
    }
}

// The fused exchange (chonk_elem_ring.cuh): publish this card's partial into the peer's slot, release the tag, wait
// for the peer's tag, then run the consumer on upd + peer, so the add never leaves the consumer's registers and one
// launch a card does what sum_across + the consumer did in two. Bit-identical to that pair (the tool asserts it with
// memcmp, in-place included).
//
// The tag is the token's base plus the exchange's index within the token: the base is the 4-byte pinned copy the
// token stages into ring_flag[RING_FUSED_TAGW] once, and the index is a capture-time constant of each call site, so a
// captured replay publishes fresh tags without the host in the kernel argument (chonk_ring.cuh's tag note, and
// chonk_graph2.cuh's constraint on what a replay cannot see). Both cards take the same index in the same order.
//
// ring_fused() is false when there is no peer to exchange with (the host fallback), when a dump or a trace wants the
// summed upd between the sum and the consumer, under CHONK_NOSUM -- the exchange's timing probe, which makes
// sum_across() return at once so the consumer sees this card's own partial -- or under CHONK_NORING, which is the
// fused form's A/B: the pair exactly as it was, tags and all. All of them keep the pair.
bool Forward::ring_fused() const {
    static const bool nosum = std::getenv("CHONK_NOSUM") != nullptr;
    static const bool noring = std::getenv("CHONK_NORING") != nullptr;
    return peer_ && cards_.size() == 2 && !nosum && !noring && !trace_ && !dump_now_;
}

Forward::RingTag Forward::ring_tag() {
    RingTag t;
    if (!ring_fused()) return t;
    t.on = true;
    t.off = ring_off_++;
    t.slot = (tag_ + t.off) & 1u;
    return t;
}

void Forward::hc_write_ring(CardState& b, int n, const float* mix, const float* wr, const RingTag& t) {
    CardState& p = cards_[(size_t) (1 - b.card)];
    // Every exchange sharing ring_send indexes its parity slots on the fixed N stride: the N-wide hc write/read and
    // the LAT-wide routed norm (moe_part2) must not use their own widths, or LAT slot 1 [LAT, 2*LAT) falls inside
    // N slot 0 [0, N) and an adjacent exchange can overwrite rows its peer is still reading.
    const size_t off = (size_t) t.slot * (size_t) N;
    // data push and flag push, RING_SUM_CFG's directions: this card writes the peer's slot and the peer's flag word,
    // and reads (and polls) its own -- what has to be local is the read after the wake.
    elem_hc_write_ring(b.x, mix, wr, b.upd, p.ring_send + off, b.ring_send + off,
                       p.ring_flag + RING_FUSED_FLAG + t.slot, b.ring_flag + RING_FUSED_FLAG + t.slot,
                       b.ring_flag + RING_FUSED_TAGW, t.off, b.x, n, b.stream);
}

bool Forward::hc_write_read_ring(CardState& b, int n, const float* mix, const float* wr, const RingTag& t, float* x,
                                 float* ystreams, const float* r0, const float* w0, float* y0, q8_1_block* xq0,
                                 const float* r1, const float* w1, float* y1, q8_1_block* xq1) {
    CardState& p = cards_[(size_t) (1 - b.card)];
    const size_t off = (size_t) t.slot * (size_t) N;
    bool ok = r1 != nullptr
                  ? hcn::write_read_ring<HC_STREAMS, true>(x, mix, wr, b.upd, p.ring_send + off, b.ring_send + off,
                                                           p.ring_flag + RING_FUSED_FLAG + t.slot,
                                                           b.ring_flag + RING_FUSED_FLAG + t.slot,
                                                           b.ring_flag + RING_FUSED_TAGW, t.off, ystreams, n, r0, w0,
                                                           y0, xq0, r1, w1, y1, xq1, geo_.eps, b.stream)
                  : hcn::write_read_ring<HC_STREAMS, false>(
                        x, mix, wr, b.upd, p.ring_send + off, b.ring_send + off,
                        p.ring_flag + RING_FUSED_FLAG + t.slot, b.ring_flag + RING_FUSED_FLAG + t.slot,
                        b.ring_flag + RING_FUSED_TAGW, t.off, ystreams, n, r0, w0, y0, xq0, nullptr, nullptr, nullptr,
                        nullptr, geo_.eps, b.stream);
    if (ok) {
        return true;
    }
    // a shape the fused kernel refuses (n not a multiple of 256): the two-launch pair, in place on x
    elem_hc_write_ring(x, mix, wr, b.upd, p.ring_send + off, b.ring_send + off,
                       p.ring_flag + RING_FUSED_FLAG + t.slot, b.ring_flag + RING_FUSED_FLAG + t.slot,
                       b.ring_flag + RING_FUSED_TAGW, t.off, x, n, b.stream);
    if (r1 != nullptr) {
        hcn::read_norm2_q<HC_STREAMS>(x, HC_STREAMS * n, r0, w0, y0, r1, w1, y1, 1, n, geo_.eps, HC_BPR, xq0, xq1,
                                      b.stream);
    } else {
        hcn::read_norm_q<HC_STREAMS>(x, HC_STREAMS * n, r0, w0, y0, 1, n, geo_.eps, HC_BPR, xq0, b.stream);
    }
    return false;
}

void Forward::attn_mix(CardState& b, const LayerW& w, int pos, int l, const q8_1_block* xq_in) {
    const int64_t hd = (int64_t) b.head0 * CHONK_ATTN_HDIM;
    const size_t ce = chonk_attn_cache_elems(max_pos_);
    int slot = 0;
    for (int ll = 0; ll < l; ++ll) slot += (geo_.kinds[(size_t) ll] & ATTN) != 0;
    __half* kc = b.kc + (size_t) slot * ce;
    __half* vc = b.vc + (size_t) slot * ce;
    const q8_1_block* xq = xq_in != nullptr ? xq_in : quant_act(b.cur, N, b.stream);
    bool qkv_fused = false;
    if (w.wq.type == T_Q8_PACK && w.wk.type == T_Q8_PACK && w.wv.type == T_Q8_PACK &&
        w.wq.n_in == N && w.wk.n_in == N && w.wv.n_in == N) {
        qkv_fused = q8_pack_matvec_dp4a_qkv(pack_view(w.wq), b.q + hd, (int) w.wq.n_out,
                                           pack_view(w.wk), b.k, (int) w.wk.n_out,
                                           pack_view(w.wv), b.v, (int) w.wv.n_out, N, xq, b.stream);
    }
    if (!qkv_fused) {
        matvec_q(w.wq, xq, b.q + hd, b.stream);
        matvec_q(w.wk, xq, b.k, b.stream);
        matvec_q(w.wv, xq, b.v, b.stream);
    }
    const bool dsa = n_attn_ > 0 && max_pos_ > CHONK_ATTN_MAXPOS;
    chonk_dsa_weights iw{};
    iw.wk = w.idx.wk;
    iw.gk = w.idx.gk;
    iw.bk = w.idx.bk;
    iw.wq_b = w.idx.wq_b;
    iw.gq = w.idx.gq;
    iw.bq = w.idx.bq;
    iw.wproj = w.idx.wproj;
    if (pos < CHONK_ATTN_MAXPOS) {
        // tensor-core attention (31-35x the half2 kernel at 2048, max abs 2e-5), same cache and outputs; the
        // decode fast path writes this position's KV cache entry inside the same launch
        chonk_attn_mma_heads_append(b.q, kc, vc, b.k, b.v, pos, max_pos_, b.head0, b.nhead, b.att, b.att_ws,
                                    b.stream, chonk_attn_mma_fast_on());
        // the indexer's key for this position, for the queries that will follow it past 2048
        if (dsa) chonk_dsa_key(b.cur, iw, w.idx_kc + (size_t) pos * CHONK_DSA_KEYDIM, b.dsa_work, b.stream);
    } else {
        chonk_dsa_decode_step_fused(b.cur, w.idx_kc, max_pos_, pos, iw, b.dsa_mask, b.dsa_ids, b.dsa_n,
                                    b.dsa_work, b.stream);
        // n is a host-side constant: this branch runs only at pos >= CHONK_ATTN_MAXPOS, and the top-k keeps
        // exactly min(pos + 1, CHONK_DSA_TOPK), so with both constants at 2048 nothing on the device can change it
        static_assert(CHONK_DSA_TOPK == CHONK_ATTN_MAXPOS, "the kept count is the compact cache's row stride");
        const int n = CHONK_DSA_TOPK;
        // the kept columns are read out of the cache by id inside the attention kernel: no compact copy, and
        // only this card's 8 heads are computed (bit-identical to the 16-head gather for the owned heads); the
        // fast path writes this position's KV cache entry inside the same launch
        chonk_attn_gather_mma_heads_append(b.q, kc, vc, b.k, b.v, pos, max_pos_, b.dsa_ids, n, b.head0, b.nhead,
                                           b.att, b.att_ws, b.stream, chonk_attn_mma_fast_on());
    }
    matvec(w.wo, b.att + hd, b.upd, b.stream);
}

void Forward::reset() {
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        const size_t kv = (size_t) n_attn_ * chonk_attn_cache_elems(max_pos_);
        ck(cudaMemset(b.kc, 0, kv * sizeof(__half)), "reset kc");
        ck(cudaMemset(b.vc, 0, kv * sizeof(__half)), "reset vc");
        ck(cudaMemset(b.idx_kc, 0, (size_t) n_attn_ * max_pos_ * CHONK_DSA_KEYDIM * sizeof(float)), "reset idx_kc");
        ck(cudaMemset(b.win, 0, (size_t) geo_.n_layer * 4 * b.ld * sizeof(float)), "reset win");
        ck(cudaMemset(b.hist, 0, (size_t) geo_.n_layer * 3 * b.ld * sizeof(float)), "reset hist");
        ck(cudaMemset(b.state, 0, (size_t) geo_.n_layer * b.ngroup * GS * sizeof(float)), "reset state");
    }
    cur_pos_ = -1;
    spec_rows_ = 0;
}

// One checkpoint is the two buffers a position's continuation needs and nothing else: the GDN states (`state`) and the
// conv windows (`win`).  K/V and the indexer keys are kept in place: chonk_attn_append/chonk_dsa_key write one position,
// and every reader of the caches is bounded by the position in flight, so a prefix under it is exactly what the tokens
// below it produced.  `hist` is the GDP prologue's output, overwritten before it is read.
int64_t Forward::ckpt_bytes() const {
    int64_t n = 0;
    for (const CardState& b : cards_)
        n = std::max(n, (int64_t) geo_.n_layer * b.ngroup * GS + (int64_t) geo_.n_layer * 4 * b.ld);
    return n * (int64_t) sizeof(float);
}

void Forward::ckpt_reserve(int slots) {
    if (slots <= (int) ckpt_.size()) return;
    const int64_t bytes = ckpt_bytes();
    if (bytes <= 0) bad("ckpt_reserve: no card to checkpoint");
    const size_t had = ckpt_.size();
    ckpt_.resize((size_t) slots);
    for (size_t s = had; s < ckpt_.size(); ++s) {
        ckpt_[s].assign(cards_.size(), nullptr);
        for (CardState& b : cards_) {
            use(b.card);
            void* p = nullptr;
            ck(cudaMalloc(&p, (size_t) bytes), "cudaMalloc ckpt");
            ckpt_[s][(size_t) b.card] = (char*) p;
        }
    }
}

void Forward::ckpt_save(int slot) {
    if (slot < 0 || slot >= (int) ckpt_.size()) bad("ckpt_save: no such slot " + std::to_string(slot));
    for (CardState& b : cards_) {
        use(b.card);
        char* p = ckpt_[(size_t) slot][(size_t) b.card];
        const size_t st = (size_t) geo_.n_layer * (size_t) b.ngroup * GS * sizeof(float);
        const size_t win = (size_t) geo_.n_layer * 4 * (size_t) b.ld * sizeof(float);
        ck(cudaMemcpyAsync(p, b.state, st, cudaMemcpyDeviceToDevice, b.stream), "ckpt state");
        ck(cudaMemcpyAsync(p + st, b.win, win, cudaMemcpyDeviceToDevice, b.stream), "ckpt win");
    }
}

void Forward::ckpt_load(int slot, int pos) {
    if (slot < 0 || slot >= (int) ckpt_.size()) bad("ckpt_load: no such slot " + std::to_string(slot));
    if (pos <= 0 || pos > max_pos_)
        bad("ckpt_load: position " + std::to_string(pos) + " outside 1.." + std::to_string(max_pos_));
    for (CardState& b : cards_) {
        use(b.card);
        const char* p = ckpt_[(size_t) slot][(size_t) b.card];
        const size_t st = (size_t) geo_.n_layer * (size_t) b.ngroup * GS * sizeof(float);
        const size_t win = (size_t) geo_.n_layer * 4 * (size_t) b.ld * sizeof(float);
        ck(cudaMemcpyAsync(b.state, p, st, cudaMemcpyDeviceToDevice, b.stream), "ckpt state");
        ck(cudaMemcpyAsync(b.win, p + st, win, cudaMemcpyDeviceToDevice, b.stream), "ckpt win");
    }
    cur_pos_ = pos - 1;
    spec_rows_ = 0;
    sync();
}

void Forward::gdp_mix(CardState& b, const LayerW& w, int pos, int l, const q8_1_block* xq_in) {
    const int64_t L = l;
    float* win = b.win + L * 4 * b.ld;
    float* state = b.state + L * (int64_t) b.ngroup * GS;
    float* row = win + 3 * b.ld;
    const int ng = b.ngroup;
    const q8_1_block* xq = xq_in != nullptr ? xq_in : quant_act(b.cur, N, b.stream);
    gdpmix::gdp_mix((const gdpmix::GdpMixDesc*) ((const char*) b.gdp_desc + (size_t) l * 10 * sizeof(gdpmix::GdpMixDesc)),
                    10, gdp_blocks_[(size_t) b.card * geo_.n_layer + (size_t) l], xq, N, b.stream);

    // one launch for the layer: every group's arguments are the base pointer plus the group strides. The gate
    // scalars are already device-resident: alph/bet hold every group of the model, so the card's groups start at
    // group0, and the per-card dt/a rows are [layer][2][24] in gdp_gates (dt, then a), written by the ctor.
    GdpGroupsArgs a{};
    a.conv_win = win;
    a.conv_w = w.conv_w;
    a.ldw = a.ld = (int) b.ld;
    a.q = 0;
    a.q_stride = S;
    a.k = (int) b.kbase;
    a.k_stride = S;
    a.k_step = ng * S;
    a.v = (int) b.vbase;
    a.v_stride = kGdpV;
    a.v_step = ng * kGdpV;
    a.alpha = b.alph + b.group0;
    a.alpha_stride = 1;
    a.dt = b.gdp_gates + (int64_t) L * 2 * geo_.n_ssm_groups;
    a.dt_stride = 1;
    a.a = a.dt + geo_.n_ssm_groups;
    a.a_stride = 1;
    a.beta = b.bet + b.group0;
    a.beta_stride = 1;
    a.beta_step = geo_.n_ssm_groups;
    a.state = state;
    a.state_out = state;
    a.z = b.zg;
    a.nw = w.ssm_norm;
    a.eps_norm = geo_.eps;
    a.y = b.gdp_y;
    // the step's history rows 0..2 are rows 1..3 of the window it just read: written in place into `win`, the same
    // 3 rows the copy into b.hist used to carry, so the 99 KB D2D copy per layer disappears (the step's conv holds
    // its four rows in registers before it writes the three; every channel is one thread's).
    a.hist_out = win;
    a.mixed = (dump_now_) ? b.gdp_mixed : nullptr;
    // the subwarp step quantizes its y output as it stores it (q8_1_quantize's math, bit for bit), so the wo
    // matvec reads the blocks directly instead of paying a quantize launch; other dispatches and weight types
    // fall back to the f32 activation
    const bool yq_on = b.gdp_yq != nullptr && gdpfast::gdp_fast_use_subwarp &&
                       gdpfast::gdp_fast_subwarp_on() && (w.wo.type == T_Q8_PACK || w.wo.type == T_Q8_0) &&
                       w.wo.w != nullptr && w.wo.n_in > 0 && (w.wo.n_in % Q8_0_QK) == 0 &&
                       (int64_t) b.ngroup * kGdpV == (int64_t) w.wo.n_in && w.wo.n_in <= LAT;
    a.y_q8 = yq_on ? b.gdp_yq : nullptr;
    ck(gdpfast::gdp_groups_step_fast(a, ng, b.stream), "gdp_groups_step_fast_st");
    if (yq_on) {
        matvec_q(w.wo, b.gdp_yq, b.upd, b.stream);
    } else {
        matvec(w.wo, b.gdp_y, b.upd, b.stream);
    }
    if (dump_now_) {
        const std::string tag = "-" + std::to_string(l) + "-c" + std::to_string(b.card);
        putf(b.card, "gdp_in" + tag, row, b.ld);
        putf(b.card, "gdp_win" + tag, win, 4 * b.ld);
        putf(b.card, "gdp_mixed" + tag, b.gdp_mixed, (int64_t) b.ngroup * kGdpCh);
        putf(b.card, "gdp_y" + tag, b.gdp_y, (int64_t) b.ngroup * kGdpV);
    }
}

void Forward::dense_ffn(CardState& b, const LayerW& w, int l, const q8_1_block* xq) {
    if (xq != nullptr && (w.ffn_up.type == T_Q8_PACK || w.ffn_up.type == T_Q8_0)) {
        matvec_q(w.ffn_up, xq, b.gu, b.stream);
    } else {
        matvec(w.ffn_up, b.cur, b.gu, b.stream);
    }
    elem_sqrelu_clamp(b.gu, b.gu, (int) w.ffn_up.n_out, b.stream);
    if (dump_now_)
        putf(b.card, "gu-" + std::to_string(l) + "-c" + std::to_string(b.card), b.gu, w.ffn_up.n_out);
    matvec(w.ffn_down, b.gu, b.upd, b.stream);
}

// one card's slice of the shared expert and of the latent up for chonk_moe_fused2.cuh: the three Lins' Q8_0 rows in the
// layout the forward holds them in (the packed 32+4 arena when the loader or the constructor's pack pass put them
// there, else the 34-byte arena the slice was loaded into), this card's FF norm as the shared up's activation, and
// b.gu for its rows
void moe_shared_slice(const CardState& b, const LayerW& w, MoeSharedSlice& s) {
    s.up_packed = w.up_sh.type == T_Q8_PACK;
    s.down_packed = w.down_sh.type == T_Q8_PACK;
    s.lat_packed = w.latent_up.type == T_Q8_PACK;
    s.up = s.up_packed ? w.up_sh.w : w.up_sh_q8;
    s.up_rows = (int) w.up_sh.n_out;
    s.up_in = (int) w.up_sh.n_in;
    s.up_x = b.cur;
    s.down = s.down_packed ? w.down_sh.w : w.down_sh_q8;
    s.down_in = (int) w.down_sh.n_in;
    s.down_out = (int) w.down_sh.n_out;
    s.lat_up = s.lat_packed ? w.latent_up.w : w.lat_up_q8;
    s.lat_rows = (int) w.latent_up.n_out;
    s.lat_in = (int) w.latent_up.n_in;
    s.lat_row0 = (int) w.latent_up_row0;
    s.gu = b.gu;
}

void Forward::moe_part1(CardState& b, const LayerW& w, int l, const q8_1_block* xq_sc) {
    chonk_router((const float*) w.router.w, b.sc, w.router_bias, 1, geo_.n_exp, N, geo_.n_topk, CHONK_ROUTER_SCALE,
                 b.ids, b.wts, b.stream);
    if (xq_sc != nullptr && (w.latent_down.type == T_Q8_PACK || w.latent_down.type == T_Q8_0)) {
        matvec_q(w.latent_down, xq_sc, b.latent, b.stream);
    } else {
        matvec(w.latent_down, b.sc, b.latent, b.stream);
    }
    MoeFusedScratch sc;
    sc.gu = b.moe_gu;
    sc.y = b.moe_y;
    sc.tickets = b.moe_tickets;
    MoeSharedSlice s;
    moe_shared_slice(b, w, s);
    // the routed pair with the shared up appended to the down/mix launch: same grid, its blocks after
    // n_routed_blocks * n_topk. gu (this card's up_sh rows) is written here; moe_part2's tail reads it
    moe_fused2(w.up_exps.w, w.up_exps_stride, w.down_exps.w, w.down_exps_stride, (int) w.up_exps.n_out, LAT,
               b.ids, b.wts, geo_.n_topk, b.latent, b.upd, sc, s, b.stream);
    if (dump_now_) {
        const std::string tag = "-" + std::to_string(l) + "-c" + std::to_string(b.card);
        putf(b.card, "moe_accum" + tag, b.upd, LAT);
        putf(b.card, "moe_latent" + tag, b.latent, LAT);
        putf(b.card, "moe_wts" + tag, b.wts, geo_.n_topk);
    }
}

void Forward::moe_part2(CardState& b, const LayerW& w, int l, const RingTag& t) {
    // the cards' 768-wide sum, fused into the routed norm when there is a peer: publish this card's partial into the
    // peer's slot, tag, wait, then norm upd + peer (one launch, the same push directions as hc_write_ring). With t.on
    // false the sum_across(LAT) above put the total in upd and the plain norm runs. Then one launch for the latent up
    // rows, the shared expert's down rows and their sum into upd (the memset, the three quantizes, the sqrelu and the
    // add are inside it)
    if (t.on) {
        CardState& p = cards_[(size_t) (1 - b.card)];
        // ring_send's parity slots use the fixed N stride of hc_write_read_ring (slot * N); slot * LAT would overlap
        // N slot 0 [0, N) whenever t.slot is 1.
        const size_t off = (size_t) t.slot * (size_t) N;
        elem_rms_norm_ring(b.upd, p.ring_send + off, b.ring_send + off, w.routed_norm, b.ln,
                           p.ring_flag + RING_FUSED_FLAG + t.slot, b.ring_flag + RING_FUSED_FLAG + t.slot,
                           b.ring_flag + RING_FUSED_TAGW, t.off, LAT, geo_.eps, b.stream);
    } else {
        elem_rms_norm(b.upd, w.routed_norm, b.ln, 1, LAT, geo_.eps, b.stream);
    }
    MoeSharedSlice s;
    moe_shared_slice(b, w, s);
    moe_shared_tail(s, b.ln, b.upd, N, b.stream);
}

void Forward::dump(const std::string& dir, int pos) {
    dump_dir_ = dir;
    dump_pos_ = pos;
}

// one card's device buffer to dir/<stem>.bin, f32, raw; the caller's current device is left as it was
void Forward::putf(int card, const std::string& stem, const float* dev, int64_t n) {
    if (n <= 0) return;
    int saved = 0;
    ck(cudaGetDevice(&saved), "cudaGetDevice");
    ck(cudaSetDevice(cards_[(size_t) card].dev), "cudaSetDevice");
    std::vector<float> h((size_t) n, 0.f);
    ck(cudaMemcpy(h.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "dump");
    ck(cudaSetDevice(saved), "cudaSetDevice");
    const std::string path = dump_dir_ + "/" + stem + (dump_pos_ == -2 ? "-p" + std::to_string(cur_pos_) : "") + ".bin";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) bad("cannot write " + path);
    const size_t wrote = std::fwrite(h.data(), sizeof(float), h.size(), f);
    std::fclose(f);
    if (wrote != h.size()) bad("short write " + path);
}

// dir/<name>-<l>.bin of that card's copy
void Forward::put(int card, const char* name, int l, const float* dev, int64_t n) {
    putf(card, std::string(name) + "-" + std::to_string(l), dev, n);
}

void Forward::where(const char* stage, int l, int pos) {
    huge_a.resize((size_t) N);
    huge_b.resize((size_t) 3 * N);
    std::fprintf(stderr, "  l%02d %-12s pos %2d", l, stage, pos);
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaMemcpy(huge_a.data(), b.upd, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost), "trace upd");
        ck(cudaMemcpy(huge_b.data(), b.x, (size_t) 3 * N * sizeof(float), cudaMemcpyDeviceToHost), "trace x");
        float umax = 0, umin = 0;
        for (int i = 0; i < N; ++i) {
            umax = std::max(umax, huge_a[(size_t) i]);
            umin = std::min(umin, huge_a[(size_t) i]);
        }
        float xmax[3] = {}, xmin[3] = {};
        for (int s = 0; s < 3; ++s)
            for (int i = 0; i < N; ++i) {
                xmax[s] = std::max(xmax[s], huge_b[(size_t) s * N + i]);
                xmin[s] = std::min(xmin[s], huge_b[(size_t) s * N + i]);
            }
        std::fprintf(stderr, " | c%d upd[%.3g,%.3g] x[%.3g..%.3g / %.3g..%.3g / %.3g..%.3g]", b.card, umin, umax,
                     xmin[0], xmax[0], xmin[1], xmax[1], xmin[2], xmax[2]);
    }
    std::fprintf(stderr, "\n");
}

void Forward::token(int id, int pos) {
    spec_rows_ = 0;   // a one-token pass consumes the window (its state is the pre-window state)
    cur_pos_ = pos;
    dump_now_ = (dump_pos_ == pos || dump_pos_ == -2) && !dump_dir_.empty();
    const Tensor& te = g_.t("token_embd.weight");
    if (id < 0 || id >= geo_.n_vocab) bad("token id " + std::to_string(id));
    q8_0_dequant_row((const q8_0_block*) (te.data + (size_t) id * te.row_bytes()), h_emb_, N);

    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        for (int s = 0; s < 3; ++s)
            ck(cudaMemcpyAsync(b.x + (int64_t) s * N, h_emb_, (size_t) N * sizeof(float),
                               cudaMemcpyHostToDevice, b.stream), "embedding");
    }
    // the fused exchanges' tags for this token: last token's are behind us, so this one's start above them, and the
    // base goes to each card's device word once (the exchange's index is the constant each call site passes)
    tag_ += ring_off_ - 1;
    ring_off_ = 1;
    *h_tag_ = tag_;
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaMemcpyAsync(b.ring_flag + RING_FUSED_TAGW, h_tag_, sizeof(unsigned), cudaMemcpyHostToDevice, b.stream),
           "ring tag base");
    }
    // the embedding and tag copies are on each card's stream ahead of every kernel; the ring-fused path needs no
    // stream drain here (the fallbacks keep the sync their host-side work assumes)
    const bool fused_ring = ring_fused();
    if (!fused_ring) sync();

    // Ring-fused path: each ring write folds the read that consumes the streams it has just written into the same
    // launch (src/hc_nobarrier.cuh's k_write_read_ring), so the pre-attention / FFN / head read and norm never
    // round-trips the 3-stream buffer through a second kernel, and the read's q8_1 quantize is published in the
    // same launch for the mixers, the MoE latent down, the dense FFN up and the head. The old two-launch sequence
    // stays for the fallbacks (no peer, dump, trace, CHONK_NORING, CHONK_NOSUM) and for a shape the fused kernel
    // refuses. `xc` is the buffer the next read reads; the writes alternate xc/xn so the fused write+read is out of
    // place (a block reads the whole row while another writes its own chunk).
    if (fused_ring) {
        struct ReadSpec {
            const float* r0 = nullptr;
            const float* w0 = nullptr;
            float* y0 = nullptr;
            q8_1_block* xq0 = nullptr;
            const float* r1 = nullptr;
            const float* w1 = nullptr;
            float* y1 = nullptr;
            q8_1_block* xq1 = nullptr;
        };
        auto q8_slice = [](const Lin& L) { return L.type == T_Q8_PACK || L.type == T_Q8_0; };
        // pre-attention read of layer l: site 0 is the MoE shortcut norm (b.sc) when the layer has one, else the
        // attention norm (b.cur); site 1 is the attention norm (b.cur) of a MoE layer.  The mixer's q8_1 is b.xq0;
        // the shortcut's, for the latent down, is b.xq1 (site 0).
        auto pre_attn_spec = [&](CardState& b, const LayerW& w) {
            ReadSpec s;
            if ((w.kind & MOE) != 0) {
                s.r0 = w.moe_read;
                s.w0 = w.pre_exp_norm;
                s.y0 = b.sc;
                s.xq0 = q8_slice(w.latent_down) ? b.xq1 : nullptr;
                s.r1 = w.hc_attn_read;
                s.w1 = w.attn_norm;
                s.y1 = b.cur;
                s.xq1 = b.xq0;
            } else {
                s.r0 = w.hc_attn_read;
                s.w0 = w.attn_norm;
                s.y0 = b.cur;
                s.xq0 = b.xq0;
            }
            return s;
        };
        auto ffn_spec = [&](CardState& b, const LayerW& w) {
            ReadSpec s;
            s.r0 = w.hc_ffn_read;
            s.w0 = w.ffn_norm;
            s.y0 = b.cur;
            if ((w.kind & DENSE) != 0 && q8_slice(w.ffn_up)) {
                s.xq0 = b.xq0;
            }
            return s;
        };
        auto head_spec = [&](CardState& b) {
            ReadSpec s;
            s.r0 = head_read_[(size_t) b.card];
            s.w0 = out_norm_[(size_t) b.card];
            s.y0 = b.cur;
            s.xq0 = b.xq0;
            return s;
        };
        auto next_spec = [&](CardState& b, int l) {
            if ((size_t) (l + 1) < geo_.n_layer) {
                return pre_attn_spec(b, lw_[(size_t) b.card][(size_t) l + 1]);
            }
            return head_spec(b);
        };
        auto launch_read = [&](CardState& b, const float* x, const ReadSpec& s) {
            if (s.r1 != nullptr) {
                hcn::read_norm2_q<HC_STREAMS>(x, HC_STREAMS * N, s.r0, s.w0, s.y0, s.r1, s.w1, s.y1, 1, N,
                                              geo_.eps, HC_BPR, s.xq0, s.xq1, b.stream);
            } else {
                hcn::read_norm_q<HC_STREAMS>(x, HC_STREAMS * N, s.r0, s.w0, s.y0, 1, N, geo_.eps, HC_BPR, s.xq0,
                                             b.stream);
            }
        };

        float* xc[MAX_DEVS] = {};
        float* xn[MAX_DEVS] = {};
        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const LayerW& w = lw_[(size_t) b.card][0];
            launch_read(b, b.x, pre_attn_spec(b, w));
            xc[b.card] = b.x;
            xn[b.card] = b.xalt;
        }
        for (int l = 0; l < geo_.n_layer; ++l) {
            const bool attn = (geo_.kinds[(size_t) l] & ATTN) != 0;
            const bool ffn_layer = (geo_.kinds[(size_t) l] & (DENSE | MOE)) != 0;
            if (pos >= max_pos_)
                bad("position " + std::to_string(pos) + " beyond the cache (" + std::to_string(max_pos_) + ")");
            for (CardState& b : cards_) {
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                if (attn) {
                    attn_mix(b, w, pos, l, b.xq0);
                } else {
                    gdp_mix(b, w, pos, l, b.xq0);
                }
            }
            const RingTag tm = ring_tag();
            // the mixer's update write + the read that consumes the streams it leaves
            for (CardState& b : cards_) {
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                const ReadSpec rs = ffn_layer ? ffn_spec(b, w) : next_spec(b, l);
                if (hc_write_read_ring(b, N, w.hc_attn_mix, w.hc_attn_write, tm, xc[b.card], xn[b.card], rs.r0,
                                       rs.w0, rs.y0, rs.xq0, rs.r1, rs.w1, rs.y1, rs.xq1)) {
                    std::swap(xc[b.card], xn[b.card]);
                }
            }
            if (!ffn_layer) {
                continue;
            }
            for (CardState& b : cards_) {
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                if ((w.kind & DENSE) != 0) {
                    dense_ffn(b, w, l, b.xq0);
                } else {
                    moe_part1(b, w, l, b.xq1);
                }
            }
            if ((geo_.kinds[(size_t) l] & MOE) != 0) {
                const RingTag tl = ring_tag();
                for (CardState& b : cards_) {
                    cudaSetDevice(b.dev);
                    moe_part2(b, lw_[(size_t) b.card][(size_t) l], l, tl);
                }
            }
            const RingTag tf = ring_tag();
            for (CardState& b : cards_) {
                cudaSetDevice(b.dev);
                const LayerW& w = lw_[(size_t) b.card][(size_t) l];
                const ReadSpec rs = next_spec(b, l);
                if (hc_write_read_ring(b, N, w.hc_ffn_mix, w.hc_ffn_write, tf, xc[b.card], xn[b.card], rs.r0, rs.w0,
                                       rs.y0, rs.xq0, rs.r1, rs.w1, rs.y1, rs.xq1)) {
                    std::swap(xc[b.card], xn[b.card]);
                }
            }
        }
        // the head read was fused into the last write: its q8_1 blocks are in b.xq0
        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const size_t c = (size_t) b.card;
            head_matvec(output_[c].w, b.xq0, b.logits, (int) vn_[c], N, b.stream);
        }
        // the alternating writes leave the last streams in whichever buffer they ended in; hand that back as b.x
        for (CardState& b : cards_) {
            if (xc[b.card] != b.x) {
                b.xalt = b.x;
                b.x = xc[b.card];
            }
        }
        sync();
        return;
    }

    for (int l = 0; l < geo_.n_layer; ++l) {
        const bool attn = (geo_.kinds[(size_t) l] & ATTN) != 0;
        if (pos >= max_pos_)
            bad("position " + std::to_string(pos) + " beyond the cache (" + std::to_string(max_pos_) + ")");
        // the MoE shortcut is the pre-attention read; the mixer's input is the attention read
        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const LayerW& w = lw_[(size_t) b.card][(size_t) l];
            if ((w.kind & MOE) != 0) {
                hcn::read_norm2<HC_STREAMS>(b.x, HC_STREAMS * N, w.moe_read, w.pre_exp_norm, b.sc, w.hc_attn_read,
                                            w.attn_norm, b.cur, 1, N, geo_.eps, HC_BPR, b.stream);
            } else {
                hcn::read_norm<HC_STREAMS>(b.x, HC_STREAMS * N, w.hc_attn_read, w.attn_norm, b.cur, 1, N, geo_.eps,
                                           HC_BPR, b.stream);
            }
            if (dump_now_ && b.card == 0) put(b.card, "attn_norm", l, b.cur, N);
            if (attn) {
                attn_mix(b, w, pos, l, nullptr);
            } else {
                gdp_mix(b, w, pos, l, nullptr);
            }
        }
        const RingTag tm = ring_tag();
        if (!tm.on) sum_across(N);
        if (trace_) where("mixer", l, pos);
        if (dump_now_) put(0, "mixer", l, cards_[0].upd, N);
        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const LayerW& w = lw_[(size_t) b.card][(size_t) l];
            if (tm.on) {
                hc_write_ring(b, N, w.hc_attn_mix, w.hc_attn_write, tm);
            } else {
                elem_hc_write(b.x, w.hc_attn_mix, w.hc_attn_write, b.upd, b.x, N, b.stream);
            }
        }
        if (dump_now_) put(0, "x_attn", l, cards_[0].x, 3 * N);
        if ((geo_.kinds[(size_t) l] & (DENSE | MOE)) == 0) {
            if (trace_) where("attn_write", l, pos);
            if (dump_now_) put(0, "l_out", l, cards_[0].x, 3 * N);
            continue;
        }

        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const LayerW& w = lw_[(size_t) b.card][(size_t) l];
            hcn::read_norm<HC_STREAMS>(b.x, HC_STREAMS * N, w.hc_ffn_read, w.ffn_norm, b.cur, 1, N, geo_.eps, HC_BPR,
                                       b.stream);
            if (dump_now_ && b.card == 0) put(b.card, "ffn_norm", l, b.cur, N);
            if ((w.kind & DENSE) != 0) {
                dense_ffn(b, w, l, nullptr);
            } else {
                moe_part1(b, w, l, nullptr);
            }
        }
        if ((geo_.kinds[(size_t) l] & MOE) != 0) {
            const RingTag tl = ring_tag();
            if (!tl.on) sum_across(LAT);
            for (CardState& b : cards_) {
                cudaSetDevice(b.dev);
                moe_part2(b, lw_[(size_t) b.card][(size_t) l], l, tl);
            }
        }
        const RingTag tf = ring_tag();
        if (!tf.on) sum_across(N);
        if (trace_) where("ffn", l, pos);
        for (CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const LayerW& w = lw_[(size_t) b.card][(size_t) l];
            if (tf.on) {
                hc_write_ring(b, N, w.hc_ffn_mix, w.hc_ffn_write, tf);
            } else {
                elem_hc_write(b.x, w.hc_ffn_mix, w.hc_ffn_write, b.upd, b.x, N, b.stream);
            }
        }
        if (dump_now_) {
            put(0, "l_out", l, cards_[0].x, 3 * N);
            put(0, "ffn_upd", l, cards_[0].upd, N);
        }
    }

    // the head: the three streams' weighted read, its norm, and this card's vocabulary rows
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        const int c = b.card;
        hcn::read_norm<HC_STREAMS>(b.x, HC_STREAMS * N, head_read_[(size_t) c], out_norm_[(size_t) c], b.cur, 1, N,
                                   geo_.eps, HC_BPR, b.stream);
        {
                q8_1_block* xq = quant_act(b.cur, N, b.stream);
                head_matvec(output_[(size_t) c].w, xq, b.logits, (int) vn_[(size_t) c], N, b.stream);
            }
    }
    sync();
    if (dump_now_) put(0, "result_norm", -1, cards_[0].cur, N);
}

int Forward::argmax() const {
    // greedy: each card's best over its vocabulary rows, merged here; no logits buffer crosses the bus
    for (const CardState& b : cards_) {
        cudaSetDevice(b.dev);
        const size_t c = (size_t) b.card;
        k_argmax<<<1, 1024, 0, b.stream>>>(b.logits, (int) vn_[c], b.best_v, b.best_i);
        ck(cudaMemcpyAsync(h_bv_ + c, b.best_v, sizeof(float), cudaMemcpyDeviceToHost, b.stream), "argmax v");
        ck(cudaMemcpyAsync(h_bi_ + c, b.best_i, sizeof(int), cudaMemcpyDeviceToHost, b.stream), "argmax i");
    }
    for (const CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaStreamSynchronize(b.stream), "argmax sync");
    }
    int best = 0;
    for (size_t c = 1; c < cards_.size(); ++c) {
        if (h_bv_[c] > h_bv_[best]) best = (int) c;
    }
    return (int) v0_[best] + h_bi_[best];
}

// The same head, over a hidden the caller already put through the output norm: the sampler's sibling for a draft whose
// weights carry no head (the MTP layer's last norm *is* this head's input). The merge and the tie rule are argmax()'s.
int Forward::head_argmax(const float* h) const {
    for (const CardState& b : cards_) {
        cudaSetDevice(b.dev);
        const size_t c = (size_t) b.card;
        ck(cudaMemcpyAsync(b.cur, h, (size_t) N * sizeof(float), cudaMemcpyHostToDevice, b.stream), "head h2d");
        q8_1_block* xq = quant_act(b.cur, N, b.stream);
        head_matvec(output_[c].w, xq, b.logits, (int) vn_[c], N, b.stream);
        k_argmax<<<1, 1024, 0, b.stream>>>(b.logits, (int) vn_[c], b.best_v, b.best_i);
        ck(cudaMemcpyAsync(h_bv_ + c, b.best_v, sizeof(float), cudaMemcpyDeviceToHost, b.stream), "head best v");
        ck(cudaMemcpyAsync(h_bi_ + c, b.best_i, sizeof(int), cudaMemcpyDeviceToHost, b.stream), "head best i");
    }
    for (const CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaStreamSynchronize(b.stream), "head sync");
    }
    int best = 0;
    for (size_t c = 1; c < cards_.size(); ++c) {
        if (h_bv_[c] > h_bv_[best]) best = (int) c;
    }
    return (int) v0_[best] + h_bi_[best];
}

// The candidates of the hidden the last head_argmax() took: the head's logits are still in the cards' buffers, so this
// is the sampler's own merge over them (no second head pass).
int Forward::head_topk(int k, std::vector<int>& ids, std::vector<float>& vals) {
    float* lg[16] = {};
    for (CardState& b : cards_) lg[b.card] = b.logits;
    merged_topk(lg);
    const int n = k > 0 && k < CHONK_TOPK_N ? k : CHONK_TOPK_N;
    ids.assign(h_top_i_, h_top_i_ + n);
    vals.assign(h_top_v_, h_top_v_ + n);
    return n;
}

int Forward::sample(float temp, float top_p, int top_k, float min_p, double u) {
    return sample_lists(nullptr, temp, top_p, top_k, min_p, u);
}

// The candidates of one card set's logits: each card's slice selects its own lists (blocks of 16 KB of logits, so every
// candidate the global top 64 can hold is in one of them); card 0's go straight into the merge's input, the other
// cards' follow it there. `lg[c]` null means card c's sequence logits, so a window's row is the same machinery.
int Forward::merged_topk(float* const* lg) {
    const int nc = (int) cards_.size();
    CardState& b0 = cards_[0];
    int nlists = 0;
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        const size_t c = (size_t) b.card;
        float* base = lg != nullptr ? lg[c] : b.logits;
        const int chunks = chonk_topk_chunks((int) vn_[c], nc);
        ck(chonk_topk_card(base, (int) vn_[c], (int) v0_[c], chunks, c == 0 ? b0.mgv : b.tkv,
                           c == 0 ? b0.mgi : b.tki, b.tkerr, b.stream),
           "sample topk");
        if (c > 0) {   // this card's lists beside card 0's; the merge is on card 0, so one of the two must wait
            const size_t n = (size_t) chunks * CHONK_TOPK_N;
            if (peer_) {
                ck(cudaMemcpyPeerAsync(b0.mgv + nlists * CHONK_TOPK_N, b0.dev, b.tkv, b.dev, n * sizeof(float),
                                       b.stream), "sample lists peer");
                ck(cudaMemcpyPeerAsync(b0.mgi + nlists * CHONK_TOPK_N, b0.dev, b.tki, b.dev, n * sizeof(int),
                                       b.stream), "sample lists peer");
            } else {
                ck(cudaMemcpyAsync(h_stg_v_, b.tkv, n * sizeof(float), cudaMemcpyDeviceToHost, b.stream),
                   "sample lists D2H");
                ck(cudaMemcpyAsync(h_stg_i_, b.tki, n * sizeof(int), cudaMemcpyDeviceToHost, b.stream),
                   "sample lists D2H");
                ck(cudaStreamSynchronize(b.stream), "sample lists sync");
                cudaSetDevice(b0.dev);
                ck(cudaMemcpyAsync(b0.mgv + nlists * CHONK_TOPK_N, h_stg_v_, n * sizeof(float),
                                   cudaMemcpyHostToDevice, b0.stream), "sample lists H2D");
                ck(cudaMemcpyAsync(b0.mgi + nlists * CHONK_TOPK_N, h_stg_i_, n * sizeof(int),
                                   cudaMemcpyHostToDevice, b0.stream), "sample lists H2D");
            }
            if (peer_) ck(cudaStreamSynchronize(b.stream), "sample lists sync");   // the copy is done before the merge
        }
        nlists += chunks;
    }
    // the merge, the cards' error bits and the merged 512 B: one sync
    cudaSetDevice(b0.dev);
    ck(chonk_topk_merge(b0.mgv, b0.mgi, nlists, b0.tkv, b0.tki, b0.stream), "sample merge");
    ck(cudaMemcpyAsync(h_top_v_, b0.tkv, CHONK_TOPK_N * sizeof(float), cudaMemcpyDeviceToHost, b0.stream),
       "sample top v");
    ck(cudaMemcpyAsync(h_top_i_, b0.tki, CHONK_TOPK_N * sizeof(int), cudaMemcpyDeviceToHost, b0.stream), "sample top i");
    for (CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaMemcpyAsync(h_top_err_ + b.card, b.tkerr, sizeof(unsigned), cudaMemcpyDeviceToHost, b.stream),
           "sample err");
    }
    sync();
    if (lg != nullptr) {
        for (CardState& b : cards_) {
            if (b.card < 0 || b.card >= MAX_DEVS || lg[(size_t) b.card] == nullptr)
                bad("sample: no logits for card " + std::to_string(b.card));
        }
    }
    for (CardState& b : cards_) {
        if (h_top_err_[b.card] & CHONK_TOPK_ERR_NONFINITE)
            bad("sample: card " + std::to_string(b.card) + " has a non-finite logit");
    }
    return CHONK_TOPK_N;
}

int Forward::sample_lists(float* const* lg, float temp, float top_p, int top_k, float min_p, double u) {
    merged_topk(lg);
    return chonk_sample(h_top_v_, h_top_i_, CHONK_TOPK_N, temp, top_p, top_k, min_p, u);
}

void Forward::logits(std::vector<float>& out) const {
    out.resize((size_t) geo_.n_vocab);
    if (h_logits_ == nullptr) {
        for (const CardState& b : cards_) {
            cudaSetDevice(b.dev);
            const size_t c = (size_t) b.card;
            ck(cudaMemcpy(out.data() + v0_[c], b.logits, (size_t) vn_[c] * sizeof(float), cudaMemcpyDeviceToHost),
               "logits");
        }
        return;
    }
    // stage both cards' slices into pinned memory on their own streams, then one host copy into the vector
    for (const CardState& b : cards_) {
        cudaSetDevice(b.dev);
        const size_t c = (size_t) b.card;
        ck(cudaMemcpyAsync(h_logits_ + v0_[c], b.logits, (size_t) vn_[c] * sizeof(float), cudaMemcpyDeviceToHost,
                           b.stream), "logits");
    }
    for (const CardState& b : cards_) {
        cudaSetDevice(b.dev);
        ck(cudaStreamSynchronize(b.stream), "logits sync");
    }
    std::memcpy(out.data(), h_logits_, (size_t) geo_.n_vocab * sizeof(float));
}

}  // namespace fnx::chonk
