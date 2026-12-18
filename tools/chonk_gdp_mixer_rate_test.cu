// gdp_proj's rate: the GDN layer's ten projections as one launch (src/chonk_gdp_mixer.cuh) against the kernel as it
// first shipped, on the real descriptors of every GDN layer of the model -- bit for bit, and in microseconds and GB/s
// a layer.
//
//   build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//            -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src \
//            tools/chonk_gdp_mixer_rate_test.cu src/gguf.cpp -o /tmp/chonk_gdp_mixer_rate_test
//   run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_gdp_mixer_rate_test [model.gguf] [--verify N] [--layers N] [--windows N]
//
// What is compared: card 0's slice of every GDN layer (12 of the 24 groups: wq 1536 rows, the three wk segments 1536
// each, the three wv segments 768 each, wg 768, ssm_alpha 24, ssm_beta 72 = 9312 rows of 34-byte Q8_0 = 30.4 MB),
// the shapes chonk_forward.cu's gdp_mix builds. The header's launch is memcmp'd float by float, on every row, against
// v0 -- the kernel as it first shipped, frozen here as the oracle -- so a difference can only be a load bug: the row's
// dp4a chain, its scale product and the shuffle tree are the same in both, and this file's only changes are
// __byte_perm in place of `lo | hi << 16`, __half2float in place of q8_0_f16_to_f32, three blocks a lane issued
// before their dots, and one warp a CTA.
//
// What is timed, interleaved inside every window so a shared card's drift hits all of them:
//   v0 today      the kernel as first shipped: one block a lane, four warps a CTA
//   header        src/chonk_gdp_mixer.cuh's gdp_mix as it is now
//   no-act probe  the header's row loop with the activation's loads removed (the rate's attribution, never compared)
//   stream probe  a plain uint4 stream over the same 30.4 MB: the card's read ceiling for the same bytes
//
// What is compared: card 0's slice of every GDN layer (12 of the 24 groups: wq 1536 rows, the three wk segments 1536
// each, the three wv segments 768 each, wg 768, ssm_alpha 24, ssm_beta 72 = 9312 rows of 34-byte Q8_0 = 30.4 MB),
// the shapes chonk_forward.cu's gdp_mix builds. The header's launch is memcmp'd float by float, on every row, against
// v0 -- the kernel as it first shipped, frozen here as the oracle -- so a difference can only be a load bug: the row's
// dp4a chain, its scale product and the shuffle tree are the same in both, and this file's only changes are
// __byte_perm in place of `lo | hi << 16`, __half2float in place of q8_0_f16_to_f32, three blocks a lane issued
// before their dots, and one warp a CTA.
//
// What is timed, interleaved inside every window so a shared card's drift hits all of them:
//   v0 today      the kernel as first shipped: one block a lane, four warps a CTA
//   header        src/chonk_gdp_mixer.cuh's gdp_mix as it is now
//   no-act probe  the header's row loop with the activation's loads removed (the rate's attribution, never compared)
//   stream probe  a plain uint4 stream over the same 30.4 MB: the card's read ceiling for the same bytes
//
// GPU1, a decode card (V100-PCIe-32GB), loadavg 3.4, 4 layers x 10 windows x 20 iters: 41.93 / 41.11 / 40.50 / 37.53 us
// a layer, i.e. 725 / 739 / 751 / 810 GB/s. GPU0 (V100-SXM2-16GB), loadavg 4.5, 3 x 6 x 20: 40.65 / 39.94 / 39.63 /
// 37.02 us, 748 / 761 / 767 / 821 GB/s. So the header's shape is 2% ahead of the one it replaced on both, the
// activation's loads cost 1.5%, and a plain stream of the same 30.4 MB is 7-9% faster than the row loop: that residue
// is the 17 two-byte loads a 34-byte block costs, which a 16-byte read would need a different lane -> block map for.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "chonk_gdp_mixer.cuh"
#include "gguf.hpp"

namespace {

int g_fail = 0;

#define CUDA_TRY(x)                                                                              \
    do {                                                                                         \
        const cudaError_t err_ = (x);                                                            \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorName(err_));       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

const char* kDefaultGguf =
    "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

using fnx::Gguf;
using fnx::gdpmix::GdpMixDesc;
using fnx::gdpmix::kTypeQ8_0;

constexpr int kRowBytes = 96 * 34;   // 3072 values a row: 96 Q8_0 blocks
constexpr int kQK = fnx::Q8_0_QK;
constexpr int kBlkBytes = (int) sizeof(fnx::q8_0_block);   // 34

// ---------------------------------------------------------------------------------------------------------------
// v0: the kernel as it first shipped, frozen here as the oracle. One block a lane, four rows a CTA, the descriptor
// found by walking its prefix, `lo | hi << 16` for a word and q8_0_f16_to_f32 for a scale.
constexpr int kV0Warps = 4;

__device__ __forceinline__ void v0_row(const GdpMixDesc& e, int row, const fnx::q8_1_block* __restrict__ xq,
                                       int n_in) {
    const int lane = threadIdx.x & 31;
    const int nb = n_in / kQK;
    const uint16_t* row_w = (const uint16_t*) e.w + (size_t) row * nb * (kBlkBytes / 2);
    const uint32_t* xq32 = (const uint32_t*) xq;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t* wp = row_w + (size_t) kb * (kBlkBytes / 2) + 1;
        uint32_t wq[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = __ldg(wp + 2 * k), hi = __ldg(wp + 2 * k + 1);
            wq[k] = lo | (hi << 16);
        }
        int isum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            isum = __dp4a((int) wq[k], (int) __ldg(xq32 + (size_t) kb * 9 + 1 + k), isum);
        }
        const float d = fnx::q8_0_f16_to_f32(__ldg(row_w + (size_t) kb * (kBlkBytes / 2))) * __ldg(&xq[kb].d);
        acc = fmaf((float) isum, d, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) e.y[row] = acc;
}

__global__ __launch_bounds__(32 * kV0Warps) void v0_kernel(const GdpMixDesc* __restrict__ desc, int n_desc,
                                                           const fnx::q8_1_block* __restrict__ xq, int n_in) {
    const int b = blockIdx.x;
    int di = 0, base = 0;
    for (; di < n_desc; ++di) {
        const int nb = (desc[di].n_out + kV0Warps - 1) / kV0Warps;
        if (b < base + nb) break;
        base += nb;
    }
    if (di == n_desc) return;
    const GdpMixDesc e = desc[di];
    const int row = (b - base) * kV0Warps + (int) (threadIdx.x >> 5);
    if (row >= e.n_out) return;
    v0_row(e, row, xq, n_in);
}

// ---------------------------------------------------------------------------------------------------------------
// the two probes: the header's row loop with one piece removed, and a plain stream over the same bytes. Neither is
// ever compared -- they say where the time is, not what the answer is.
__global__ __launch_bounds__(32) void no_act_kernel(const GdpMixDesc* __restrict__ desc, int n_desc,
                                                    const fnx::q8_1_block* __restrict__ xq, int n_in) {
    const int b = blockIdx.x;
    int di = 0, base = 0;
    for (; di < n_desc; ++di) {
        const int nb = desc[di].n_out;
        if (b < base + nb) break;
        base += nb;
    }
    if (di == n_desc) return;
    const GdpMixDesc e = desc[di];
    const int row = b - base;
    const int lane = threadIdx.x & 31;
    const int nb = n_in / kQK;
    const uint8_t* rp = (const uint8_t*) e.w + (size_t) row * nb * kBlkBytes;
    float acc = 0.0f;
    // the header's three-block trip with the activation's eight words a block replaced by the block's own: the same
    // 17 loads a block, minus the ones that come out of the launch's q8_1 row
    for (int t = 0; t + 96 <= nb; t += 96) {
        uint32_t wq[3][8];
        uint16_t sc[3];
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kb = t + lane + 32 * u;
            const uint8_t* bp = rp + (size_t) kb * kBlkBytes;
            const uint16_t* wh = (const uint16_t*) (const void*) (bp + 2);
#pragma unroll
            for (int k = 0; k < 8; ++k) wq[u][k] = __byte_perm(__ldg(wh + 2 * k), __ldg(wh + 2 * k + 1), 0x5410);
            sc[u] = __ldg((const uint16_t*) (const void*) bp);
        }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            int isum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) isum = __dp4a((int) wq[u][k], (int) wq[u][k], isum);
            acc = fmaf((float) isum, __half2float(__ushort_as_half(sc[u])), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) e.y[row] = acc;
}

__global__ __launch_bounds__(128) void stream_kernel(const uint4* __restrict__ p, int n4, float* __restrict__ out) {
    uint4 s = make_uint4(0, 0, 0, 0);
    const int stride = gridDim.x * 128;
    for (int i = (int) (blockIdx.x * 128 + threadIdx.x); i < n4; i += stride) {
        const uint4 v = __ldg(p + i);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    if ((s.x ^ s.y ^ s.z ^ s.w) == 0xdeadbeefu) out[0] = 1.0f;   // keeps the loads
}

// ---------------------------------------------------------------------------------------------------------------
// the model's GDN projections, card 0's slice, read straight out of the GGUF
struct Src {
    const uint8_t* q = nullptr;
    const uint8_t* k = nullptr;
    const uint8_t* v = nullptr;
    const uint8_t* g = nullptr;
    const uint8_t* al = nullptr;
    const uint8_t* be = nullptr;
    int seg_k = 0, seg_v = 0;
};

void need_q8(const Gguf& gg, const std::string& name, int n_in, int64_t rows) {
    const fnx::Tensor& t = gg.t(name);
    if (t.type != fnx::T_Q8_0) {
        std::fprintf(stderr, "%s: type %s, not Q8_0\n", name.c_str(), fnx::type_name(t.type).c_str());
        std::exit(1);
    }
    if ((int) t.ne[0] != n_in || t.nrows() != rows) {
        std::fprintf(stderr, "%s: %dx%lld, expected %dx%lld\n", name.c_str(), (int) t.ne[0], (long long) t.nrows(),
                     n_in, (long long) rows);
        std::exit(1);
    }
}

Src load_src(const Gguf& gg, int layer, int n_in) {
    Src s;
    const std::string p = "blk." + std::to_string(layer) + ".";
    need_q8(gg, p + "attn_q.weight", n_in, 3072);
    need_q8(gg, p + "attn_k.weight", n_in, 9216);
    need_q8(gg, p + "attn_v.weight", n_in, 4608);
    need_q8(gg, p + "attn_gate.weight", n_in, 1536);
    need_q8(gg, p + "ssm_alpha.weight", n_in, 24);
    need_q8(gg, p + "ssm_beta.weight", n_in, 72);
    s.q = gg.t(p + "attn_q.weight").data;
    s.k = gg.t(p + "attn_k.weight").data;
    s.v = gg.t(p + "attn_v.weight").data;
    s.g = gg.t(p + "attn_gate.weight").data;
    s.al = gg.t(p + "ssm_alpha.weight").data;
    s.be = gg.t(p + "ssm_beta.weight").data;
    s.seg_k = (int) gg.t(p + "attn_k.weight").nrows() / 3;
    s.seg_v = (int) gg.t(p + "attn_v.weight").nrows() / 3;
    return s;
}

// one layer's ten descriptors, their weights on the device back to back, and a buffer for every measured launch
enum { kStreams = 4 };   // v0, header, the no-activation probe and the stream probe
const char* kName[kStreams] = {"v0 today  ", "header    ", "no-act prb", "stream prb"};

struct Layer {
    int rows = 0;
    uint8_t* w = nullptr;
    GdpMixDesc d[10] = {};
    GdpMixDesc* ddev = nullptr;
    float* out[kStreams] = {};
    int n_out[10] = {};
    int blocks_v0 = 0, blocks_now = 0;
    int n_desc = 10;
    int widest = 0;   // not used by the launch, kept for the report
};

void build_layer(Layer& L, const Src& s, int n_in) {
    const int rows_q = 12 * 128, rows_k = 12 * 128, rows_v = 12 * 64, rows_g = 12 * 64;
    const int rows_al = 24, rows_be = 72;
    const int total = rows_q + 3 * rows_k + 3 * rows_v + rows_g + rows_al + rows_be;
    L.rows = total;
    CUDA_TRY(cudaMalloc((void**) &L.w, (size_t) total * kRowBytes));
    CUDA_TRY(cudaMalloc((void**) &L.ddev, 10 * sizeof(GdpMixDesc)));
    for (int v = 0; v < kStreams; ++v) CUDA_TRY(cudaMalloc((void**) &L.out[v], (size_t) total * sizeof(float)));
    int di = 0;
    size_t wbyte = 0, yrow = 0;
    const auto add = [&](const uint8_t* src, int rows) {
        CUDA_TRY(cudaMemcpy(L.w + wbyte, src, (size_t) rows * kRowBytes, cudaMemcpyHostToDevice));
        L.n_out[di] = rows;
        L.d[di].w = (const fnx::q8_0_block*) (L.w + wbyte);
        L.d[di].y = L.out[1] + yrow;   // the header writes into the second buffer; the others get their own below
        L.d[di].n_out = rows;
        L.d[di].type = kTypeQ8_0;
        wbyte += (size_t) rows * kRowBytes;
        yrow += (size_t) rows;
        ++di;
    };
    add(s.q, rows_q);
    for (int r = 0; r < 3; ++r) add(s.k + (size_t) r * s.seg_k * kRowBytes, rows_k);
    for (int r = 0; r < 3; ++r) add(s.v + (size_t) r * s.seg_v * kRowBytes, rows_v);
    add(s.g, rows_g);
    add(s.al, rows_al);
    add(s.be, rows_be);
    if (di != 10) {
        std::fprintf(stderr, "built %d descriptors\n", di);
        std::exit(1);
    }
    CUDA_TRY(cudaMemcpy(L.ddev, L.d, 10 * sizeof(GdpMixDesc), cudaMemcpyHostToDevice));
    for (int j = 0; j < 10; ++j) {
        L.blocks_v0 += (L.n_out[j] + kV0Warps - 1) / kV0Warps;
        L.blocks_now += (L.n_out[j] + fnx::gdpmix::kGdpMixWarps - 1) / fnx::gdpmix::kGdpMixWarps;
        L.widest = std::max(L.widest, L.n_out[j]);
    }
}

// a descriptor array whose y is another of the layer's buffers
void redir(const Layer& L, float* y0, float* dst, GdpMixDesc* host) {
    for (int j = 0; j < 10; ++j) {
        host[j] = L.d[j];
        host[j].y = dst + (L.d[j].y - y0);
    }
}

struct Timer {
    cudaEvent_t a, b;
    Timer() {
        CUDA_TRY(cudaEventCreate(&a));
        CUDA_TRY(cudaEventCreate(&b));
    }
    double us(const std::function<void()>& f, int iters) {
        CUDA_TRY(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) f();
        CUDA_TRY(cudaEventRecord(b));
        CUDA_TRY(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_TRY(cudaEventElapsedTime(&ms, a, b));
        return (double) ms * 1000.0 / (double) iters;
    }
};

// one launch of stream v; xq, desc and the grids are the layer's
void launch(const Layer& L, int v, const fnx::q8_1_block* xq, int n_in, int n4) {
    switch (v) {
        case 0: v0_kernel<<<L.blocks_v0, 32 * kV0Warps>>>(L.ddev, 10, xq, n_in); break;
        case 1: fnx::gdpmix::gdp_mix(L.ddev, 10, L.blocks_now, xq, n_in, nullptr); break;
        case 2: no_act_kernel<<<L.blocks_now, 32>>>(L.ddev, 10, xq, n_in); break;
        case 3: stream_kernel<<<L.blocks_v0, 128>>>((const uint4*) L.w, n4, L.out[3]); break;
        default: break;
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "launch %d: %s\n", v, cudaGetErrorName(err));
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string path = kDefaultGguf;
    int timed_layers = 4, windows = 8, verify_layers = 1 << 30;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layers" && i + 1 < argc) timed_layers = std::atoi(argv[++i]);
        else if (a == "--windows" && i + 1 < argc) windows = std::atoi(argv[++i]);
        else if (a == "--verify" && i + 1 < argc) verify_layers = std::atoi(argv[++i]);
        else path = a;
    }
    Gguf gg(path);
    const int n_in = 3072;

    std::vector<int> gdn;
    for (int l = 0; l < 128; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".ssm_alpha.weight";
        if (gg.find(p) != nullptr) gdn.push_back(l);
    }
    if (gdn.empty()) {
        std::fprintf(stderr, "no GDN layers in %s\n", path.c_str());
        std::exit(1);
    }
    std::printf("%s: %zu GDN layers, card 0's slice of each (9312 rows x %d values)\n", path.c_str(), gdn.size(),
                n_in);

    std::vector<float> x((size_t) n_in);
    for (int i = 0; i < n_in; ++i) {
        const float s = std::sin((double) i * 0.7213) + 0.5f * std::sin((double) i * 0.1131);
        x[(size_t) i] = s;
    }
    float* x_d = nullptr;
    CUDA_TRY(cudaMalloc((void**) &x_d, (size_t) n_in * sizeof(float)));
    CUDA_TRY(cudaMemcpy(x_d, x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice));
    fnx::q8_1_block* xq = nullptr;
    CUDA_TRY(cudaMalloc((void**) &xq, (size_t) (n_in / kQK) * sizeof(fnx::q8_1_block)));
    fnx::q8_1_quantize(x_d, xq, n_in, nullptr);
    CUDA_TRY(cudaStreamSynchronize(nullptr));

    // 1) bit-identity on every GDN layer's real descriptors: v0's output buffer against the header's
    std::vector<float> a, b;
    size_t verified = 0;
    for (size_t li = 0; li < gdn.size() && (int) li < verify_layers; ++li, ++verified) {
        Layer L;
        const Src s = load_src(gg, gdn[li], n_in);
        build_layer(L, s, n_in);
        // v0 writes into out[0], the header into out[1] (what build_layer gave the descriptors)
        GdpMixDesc alt[10];
        GdpMixDesc* alt_dev = nullptr;
        CUDA_TRY(cudaMalloc((void**) &alt_dev, 10 * sizeof(GdpMixDesc)));
        redir(L, L.out[1], L.out[0], alt);
        CUDA_TRY(cudaMemcpy(alt_dev, alt, 10 * sizeof(GdpMixDesc), cudaMemcpyHostToDevice));
        v0_kernel<<<L.blocks_v0, 32 * kV0Warps>>>(alt_dev, 10, xq, n_in);
        fnx::gdpmix::gdp_mix(L.ddev, 10, L.blocks_now, xq, n_in, nullptr);
        CUDA_TRY(cudaStreamSynchronize(nullptr));
        a.resize((size_t) L.rows);
        b.resize((size_t) L.rows);
        CUDA_TRY(cudaMemcpy(a.data(), L.out[0], a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int v = 1; v <= 1; ++v) {
            CUDA_TRY(cudaMemcpy(b.data(), L.out[v], b.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                    std::printf("FAIL blk.%d %s: row %zu, %.9g vs v0 %.9g\n", gdn[li], kName[v], i, b[i], a[i]);
                    ++g_fail;
                    break;
                }
            }
        }
        CUDA_TRY(cudaFree(alt_dev));
        for (int v = 0; v < kStreams; ++v) CUDA_TRY(cudaFree(L.out[v]));
        CUDA_TRY(cudaFree(L.ddev));
        CUDA_TRY(cudaFree(L.w));
    }
    std::printf("bit-identity: %zu layers x 9312 rows %s\n", verified,
                g_fail == 0 ? "identical to v0" : "DIFFER");

    // 2) the rate: per layer, min of interleaved windows
    const int iters = 20;
    std::vector<double> best((size_t) kStreams, 1e30), sum((size_t) kStreams, 0.0);
    int ntimed = 0;
    for (size_t li = 0; li < gdn.size() && ntimed < timed_layers; ++li, ++ntimed) {
        Layer L;
        const Src s = load_src(gg, gdn[li], n_in);
        build_layer(L, s, n_in);
        const int n4 = (int) ((size_t) L.rows * kRowBytes / 16);
        GdpMixDesc alt[10];
        GdpMixDesc* alt_dev = nullptr;
        CUDA_TRY(cudaMalloc((void**) &alt_dev, 10 * sizeof(GdpMixDesc)));
        redir(L, L.out[1], L.out[0], alt);   // v0 into out[0], the header into out[1]
        CUDA_TRY(cudaMemcpy(alt_dev, alt, 10 * sizeof(GdpMixDesc), cudaMemcpyHostToDevice));
        // v0 and the header read different descriptor arrays (each keeps the y the layer was built with for its own
        // stream); that is one pointer in the descriptor, so it does not move either rate
        for (int v = 0; v < kStreams; ++v) launch(L, v, xq, n_in, n4);
        CUDA_TRY(cudaStreamSynchronize(nullptr));
        Timer t;
        std::vector<double> lay((size_t) kStreams, 1e30);
        for (int w = 0; w < windows; ++w)
            for (int v = 0; v < kStreams; ++v)
                lay[(size_t) v] = std::min(lay[(size_t) v],
                                           t.us([&] { launch(L, v, xq, n_in, n4); }, iters));
        for (int v = 0; v < kStreams; ++v) {
            best[(size_t) v] = std::min(best[(size_t) v], lay[(size_t) v]);
            sum[(size_t) v] += lay[(size_t) v];
        }
        std::printf("blk.%d: ", gdn[li]);
        for (int v = 0; v < kStreams; ++v) std::printf("%s %6.2f us  ", kName[v], lay[(size_t) v]);
        std::printf("\n");
        CUDA_TRY(cudaFree(alt_dev));
        for (int v = 0; v < kStreams; ++v) CUDA_TRY(cudaFree(L.out[v]));
        CUDA_TRY(cudaFree(L.ddev));
        CUDA_TRY(cudaFree(L.w));
    }

    const double bytes = (double) 9312 * kRowBytes;
    std::printf("\nper layer (min of %d layers x %d windows x %d iters), %.1f MB a layer:\n", ntimed, windows, iters,
                bytes / 1e6);
    for (int v = 0; v < kStreams; ++v) {
        const double us = best[(size_t) v];
        std::printf("  %s %6.2f us  %6.1f GB/s  %5.3f ms/token (32 layers)  mean-of-layers %6.2f us\n", kName[v], us,
                    bytes / (us * 1e3), us * 32.0 / 1000.0, sum[(size_t) v] / (double) ntimed);
    }
    const double gain = 100.0 * (best[0] - best[1]) / best[0];
    std::printf("\nheader vs v0: %+.2f%% (%.2f us a layer, %.3f ms a token over 32 layers)\n", -gain,
                best[0] - best[1], (best[0] - best[1]) * 32.0 / 1000.0);
    std::printf("\n%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
