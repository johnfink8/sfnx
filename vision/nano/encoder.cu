// Nano's Pixtral encoder with every layer split across the cards. A card keeps the residual rows of its own share of the
// patches, 1/n of the attention heads and 1/n of the FFN's units. In a layer:
//   - each card norms its rows and sends them to the others (f16), so every card has every row;
//   - it projects its heads' Q, K and V from all rows and attends over them; a head's output rows go to the card that
//     keeps those rows, which applies the output projection (whole on every card);
//   - the rows go round again for the FFN: each card's units give a partial sum of every row, sent to the row's card.
// 16 heads over three cards are 5 each and one more that every card computes for its own rows only.
// Products are f16 x f16 on the tensor cores with f32 sums; residuals stay f32 on the card that owns them.
#include "encoder.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "picture.hpp"

namespace pixtral {
namespace {

constexpr int D = 2048, H = 16, HD = D / H, F = 6144, L = 30, E = WIDTH;
constexpr int PLD = 592;       // a patch's values padded to 16 bytes
// the least a card's scratch holds: the lines one row of merged patches is resized from, 65,536 pixels wide
constexpr size_t LINES = (size_t) 4 * 2 * PATCH * 3 * 65536;
constexpr int MAXC = 8;
// the FFN's products and their sums travel at 1/16: the last layer's reach 2e5, past f16's 65,504
constexpr float FFN_UNIT = 16.f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw CardFault(std::string("vision: ") + what + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw CardFault(std::string("vision: ") + what + ": " + cublasGetStatusString(s));
}
void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("vision: " + what);
}

__device__ __forceinline__ float sum256(float v, float* sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sh[i];
    return s;
}

struct Parts {
    const __half* p[MAXC - 1];
    int n;
};

// a row a block: x += unit * (y + the other cards' partials) (y null: x as it is), then its RMS norm times w to outh
// (f16) or back to x (outh null)
__global__ void __launch_bounds__(256) k_norm(float* __restrict__ x, const float* __restrict__ y, float unit, Parts in,
                                              const float* __restrict__ w, float eps, __half* __restrict__ outh) {
    __shared__ float sh[8];
    const size_t row = (size_t) blockIdx.x * D;
    float v[D / 256], s = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        const int j = threadIdx.x + 256 * i;
        v[i] = x[row + j];
        if (y) {
            float a = y[row + j];
            for (int k = 0; k < in.n; ++k) a += __half2float(in.p[k][row + j]);
            v[i] += unit * a;
            x[row + j] = v[i];
        }
        s += v[i] * v[i];
    }
    const float inv = rsqrtf(sum256(s, sh) / (float) D + eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        const int j = threadIdx.x + 256 * i;
        const float o = v[i] * inv * w[j];
        if (outh) outh[row + j] = __float2half_rn(o);
        else x[row + j] = o;
    }
}

// a row a block (row0 the first, own0 this card's first): the projections' heads (own q, own + shared k, the same v, and
// for this card's own rows the shared heads' q) to [head][row][HD], q and k rotated: the head's first half by the patch's
// row, the second by its column
struct HeadsOut {
    __half *q, *k, *v, *qs;
    int nq, ns, nmax, nsmax;   // own heads, shared heads, rows a head has room for (q, k, v; qs)
};
__global__ void __launch_bounds__(256) k_heads(const float* __restrict__ x, int width, int row0, int own0, const int2* __restrict__ pos,
                                               const float2* __restrict__ rot, HeadsOut o) {
    const int r = blockIdx.x, row = row0 + r;
    const int2 at = pos[row];
    for (int e = threadIdx.x; e < width / 2; e += 256) {
        const int slot = e / (HD / 2), i = e % (HD / 2);   // pair i of the head
        float a = x[(size_t) r * width + 2 * e], b = x[(size_t) r * width + 2 * e + 1];
        const int nk = o.nq + o.ns;
        __half* dst;
        bool turn = true;
        if (slot < o.nq) dst = o.q + ((size_t) slot * o.nmax + row) * HD;
        else if (slot < o.nq + nk) dst = o.k + ((size_t) (slot - o.nq) * o.nmax + row) * HD;
        else if (slot < o.nq + 2 * nk) dst = o.v + ((size_t) (slot - o.nq - nk) * o.nmax + row) * HD, turn = false;
        else dst = o.qs + ((size_t) (slot - o.nq - 2 * nk) * o.nsmax + row - own0) * HD;
        if (turn) {
            const float2 cs = rot[i < HD / 4 ? at.x * (HD / 2) + i : at.y * (HD / 2) + i];
            const float u = a * cs.x - b * cs.y;
            b = a * cs.y + b * cs.x;
            a = u;
        }
        *reinterpret_cast<__half2*>(dst + 2 * i) = __floats2half2_rn(a, b);
    }
}

// a block a tile of AQ query rows of one head: this card's own heads over every row, then the shared heads over its own
// rows. Every key, AK at a time: S = q k^T and O += p v on the tensor cores, sums f32.
// p = exp(s - c) for a level c a row keeps: raised to the row's running maximum when that passes c + 10, the row's O and
// sum scaled down with it, so p stays within f16's range and O is seldom touched.
struct Attend {
    HeadsOut h;
    int n, mine;         // the rows, and this card's
    __half *out, *outs;  // [row][own heads][HD], [own row][shared heads][HD]
};
constexpr int A_LD = HD + 8, A_OLD = HD + 4;
constexpr float A_SLACK = 10.f;
template <int AQ, int AK> struct AttendTiles {
    __half q[AQ * A_LD];
    union {
        __half k[AK * A_LD], p[AQ * (AK + 8)];   // a step's keys, then its probabilities
    };
    __half v[AK * A_LD];
    float s[AQ * (AK + 4)], level[AQ], down[AQ], total[AQ];
};
template <int AQ, int AK>
__global__ void __launch_bounds__(4 * AQ, 1) k_attend(Attend a) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char smem[];
    using Tiles = AttendTiles<AQ, AK>;
    Tiles& tiles = *reinterpret_cast<Tiles*>(smem);
    __half *sq = tiles.q, *sk = tiles.k, *sv = tiles.v, *sp = tiles.p;
    float *ss = tiles.s, *level = tiles.level, *total = tiles.total, *down = tiles.down;
    // threads; key tiles a warp; 16-byte pieces of the keys' tile, and a thread's loads for it
    constexpr int T = 4 * AQ, KT = AK / 32, KP = AK * HD / 8, G = (KP + T - 1) / T, A_PLD = AK + 8, A_SLD = AK + 4;
    static_assert(AK % 32 == 0 && AQ % 16 == 0 && AQ * HD / 8 == 4 * T, "tiles");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int all = (a.n + AQ - 1) / AQ, few = (a.mine + AQ - 1) / AQ, t0 = blockIdx.x;
    const bool own = t0 < a.h.nq * all;
    const int h = own ? t0 / all : (t0 - a.h.nq * all) / few, row0 = AQ * (own ? t0 % all : (t0 - a.h.nq * all) % few);
    const int n = a.n, nq = own ? n : a.mine;
    const __half* qh = own ? a.h.q + (size_t) h * a.h.nmax * HD : a.h.qs + (size_t) h * a.h.nsmax * HD;
    const size_t kv = (size_t) (own ? h : a.h.nq + h) * a.h.nmax * HD;
    const __half *kh = a.h.k + kv, *vh = a.h.v + kv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + T * i, r = e / (HD / 8), d = e % (HD / 8) * 8;
        *reinterpret_cast<uint4*>(sq + r * A_LD + d) =
            row0 + r < nq ? *reinterpret_cast<const uint4*>(qh + (size_t) (row0 + r) * HD + d) : make_uint4(0, 0, 0, 0);
    }
    if (tid < AQ) level[tid] = -INFINITY, total[tid] = 0.f;
    uint4 kr[G], vr[G];
    auto fetch = [&](int c0) {
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int e = tid + T * i, r = c0 + e / (HD / 8), d = e % (HD / 8) * 8;
            kr[i] = vr[i] = make_uint4(0, 0, 0, 0);
            if (e < KP && r < n) {
                kr[i] = *reinterpret_cast<const uint4*>(kh + (size_t) r * HD + d);
                vr[i] = *reinterpret_cast<const uint4*>(vh + (size_t) r * HD + d);
            }
        }
    };
    // warp w: query rows 16 (w / 2) .. + 16; of S the KT key tiles from KT (w % 2), of O the columns 64 (w % 2) .. + 64
    const int qt = warp >> 1, half = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) wmma::fill_fragment(fo[c], 0.f);
    const float scale = rsqrtf((float) HD);
    fetch(0);
    for (int c0 = 0; c0 < n; c0 += AK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int e = tid + T * i, r = e / (HD / 8), d = e % (HD / 8) * 8;
            if (e < KP) {
                *reinterpret_cast<uint4*>(sk + r * A_LD + d) = kr[i];
                *reinterpret_cast<uint4*>(sv + r * A_LD + d) = vr[i];
            }
        }
        if (c0 + AK < n) fetch(c0 + AK);
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[KT];
#pragma unroll
            for (int t = 0; t < KT; ++t) wmma::fill_fragment(fs[t], 0.f);
#pragma unroll
            for (int d = 0; d < HD; d += 16) {
                wmma::load_matrix_sync(fa, sq + qt * 16 * A_LD + d, A_LD);
#pragma unroll
                for (int t = 0; t < KT; ++t) {
                    wmma::load_matrix_sync(fb, sk + (half * KT + t) * 16 * A_LD + d, A_LD);
                    wmma::mma_sync(fs[t], fa, fb, fs[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < KT; ++t)
                wmma::store_matrix_sync(ss + qt * 16 * A_SLD + (half * KT + t) * 16, fs[t], A_SLD, wmma::mem_row_major);
        }
        __syncthreads();
        // four threads a row
        const int r = tid >> 2, c = tid & 3;
        float s[AK / 4], mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < AK / 4; ++i) {
            const int col = c + 4 * i;
            s[i] = c0 + col < n ? ss[r * A_SLD + col] * scale : -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float was = level[r];
        const bool raise = mx > was + A_SLACK || c0 == 0;
        const float now = raise ? mx : was;
        float ps = 0.f;
#pragma unroll
        for (int i = 0; i < AK / 4; ++i) {
            const float p = __expf(s[i] - now);
            ps += p;
            sp[r * A_PLD + c + 4 * i] = __float2half_rn(p);
        }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        __syncwarp();
        if (c == 0) {
            const float f = raise ? (c0 == 0 ? 0.f : __expf(was - now)) : 1.f;
            down[r] = f;
            level[r] = now;
            total[r] = total[r] * f + ps;
        }
        if (__syncthreads_or(raise) && c0 > 0) {
            float* tile = ss + warp * 256;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                wmma::store_matrix_sync(tile, fo[t], 16, wmma::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 8; ++i) tile[lane + 32 * i] *= down[qt * 16 + (lane + 32 * i) / 16];
                __syncwarp();
                wmma::load_matrix_sync(fo[t], tile, 16, wmma::mem_row_major);
                __syncwarp();
            }
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
#pragma unroll
            for (int ks = 0; ks < AK / 16; ++ks) {
                wmma::load_matrix_sync(fp, sp + qt * 16 * A_PLD + ks * 16, A_PLD);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    wmma::load_matrix_sync(fv, sv + ks * 16 * A_LD + half * 64 + t * 16, A_LD);
                    wmma::mma_sync(fo[t], fp, fv, fo[t]);
                }
            }
        }
    }
    __syncthreads();
    float* so = reinterpret_cast<float*>(smem);   // over all but the totals, done with
    static_assert(sizeof(float) * AQ * A_OLD <= offsetof(Tiles, total), "the output tile");
#pragma unroll
    for (int t = 0; t < 4; ++t) wmma::store_matrix_sync(so + qt * 16 * A_OLD + half * 64 + t * 16, fo[t], A_OLD, wmma::mem_row_major);
    __syncthreads();
    __half* out = own ? a.out : a.outs;
    const int out_ld = (own ? a.h.nq : a.h.ns) * HD;
    for (int e = tid; e < AQ * HD; e += T) {
        const int r = e / HD, d = e % HD;
        if (row0 + r < nq) out[(size_t) (row0 + r) * out_ld + h * HD + d] = __float2half_rn(so[r * A_OLD + d] / total[r]);
    }
}
// 96 rows a block: 64 left a card's last round of blocks mostly empty, and 128 queries do not fit beside 64 keys
constexpr int AQ = 96, AK = 64;
using Tiles = AttendTiles<AQ, AK>;

// rows of [gate | up], fc each: silu(gate) * up, in FFN_UNITs
__global__ void k_swiglu(const float* __restrict__ gu, int fc, size_t n, __half* __restrict__ out) {
    for (size_t e = blockIdx.x * (size_t) 256 + threadIdx.x; e < n; e += (size_t) gridDim.x * 256) {
        const size_t r = e / fc, j = e % fc;
        const float g = gu[r * 2 * fc + j], u = gu[r * 2 * fc + fc + j];
        out[e] = __float2half_rn(g / (1.f + expf(-g)) * u / FFN_UNIT);
    }
}

// the projector's input, laid as unfold does: value j of a merged patch's four patches side by side
__global__ void __launch_bounds__(256) k_merge(const __half* __restrict__ rows, __half* __restrict__ out) {
    const size_t r = blockIdx.x;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        const int j = threadIdx.x + 256 * i;
        out[r / 4 * 4 * D + 4 * j + r % 4] = rows[r * D + j];
    }
}

// f32 to f16, through GELU (ggml's tanh form) when asked
__global__ void k_half(const float* __restrict__ x, size_t n, bool gelu, __half* __restrict__ out) {
    for (size_t e = blockIdx.x * (size_t) 256 + threadIdx.x; e < n; e += (size_t) gridDim.x * 256) {
        float v = x[e];
        if (gelu) v = 0.5f * v * (1.f + tanhf(0.79788456080286535587989211986876f * v * (1.f + 0.044715f * v * v)));
        out[e] = __float2half_rn(v);
    }
}

// n patches' values from row `first` of pos: OpenCV's bicubic resize of the picture's lines (rows[y].at counts the lines
// in rgb), then the normalization. Rounded operation by operation as the CPU does it, so no fused multiply-adds.
struct Normal {
    float mean[3], dev[3];
};
__global__ void k_patches(const uint8_t* __restrict__ rgb, int width, const Taps* __restrict__ cols, const Taps* __restrict__ rows,
                          const int2* __restrict__ pos, int first, int n, Normal to, __half* __restrict__ out) {
    for (int e = blockIdx.x * 256 + threadIdx.x; e < n * PLD; e += gridDim.x * 256) {
        const int j = e % PLD, ch = j / (PATCH * PATCH), y = j / PATCH % PATCH, x = j % PATCH;
        float v = 0.f;
        if (j < PATCH_DIM) {
            const int2 at = pos[first + e / PLD];
            const Taps ty = rows[at.x * PATCH + y], tx = cols[at.y * PATCH + x];
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float p = rgb[((size_t) ty.at[a] * width + tx.at[b]) * 3 + ch];
                    v = __fadd_rn(v, __fmul_rn(p, __fmul_rn(tx.w[b], ty.w[a])));
                }
            v = __fdiv_rn(__fsub_rn(__fdiv_rn(v, 255.f), to.mean[ch]), to.dev[ch]);
        }
        out[e] = __float2half_rn(v);
    }
}
unsigned grid(size_t n) { return (unsigned) std::min<size_t>(4096, (n + 255) / 256); }

struct Layer {
    float *ln1, *ln2;
    __half *heads, *o, *gu, *down;
};

// what goes between the cards in a layer. A card's rows go in CHUNKS, so that one chunk travels while another is computed
enum Trip { ROWS_ATT, HEADS, ROWS_FFN, SUMS, TRIPS };
constexpr int CHUNKS = 2;

struct Card {
    int dev = 0, c = 0;
    int nq = 0, ns = 0, fc = 0;   // own heads, shared heads, FFN units
    int rmax = 0, nmax = 0;       // own rows and all rows, at most
    cudaStream_t st = nullptr, tx = nullptr;   // the work, the copies to other cards
    cudaEvent_t ready = nullptr, sent[TRIPS][CHUNKS][MAXC] = {};   // sent[..][k]: what goes to the k-th card after this one
    cudaEvent_t inbound = nullptr;                                 // the last copy to this card
    cublasHandle_t blas = nullptr;
    std::vector<void*> mem;
    size_t bytes = 0;

    __half* patch = nullptr;
    float *pre = nullptr, *mnorm = nullptr;
    __half* mm[3] = {};
    Layer layer[L] = {};
    float2* rot = nullptr;

    int2* pos = nullptr;
    Taps *cols = nullptr, *lines = nullptr;
    float *x = nullptr, *y = nullptr, *wide = nullptr;
    size_t wide_bytes = 0;
    __half *hin = nullptr, *rows[2] = {}, *aout = nullptr, *aown = nullptr, *act = nullptr;
    __half *ain[MAXC - 1] = {}, *psend[MAXC - 1] = {}, *precv[MAXC - 1] = {};
    HeadsOut ho{};

    ~Card() {
        cudaSetDevice(dev);
        for (auto s : {st, tx})
            if (s) cudaStreamSynchronize(s);
        if (blas) cublasDestroy(blas);
        if (ready) cudaEventDestroy(ready);
        for (auto& t : sent)
            for (auto& q : t)
                for (auto e : q)
                    if (e) cudaEventDestroy(e);
        for (auto s : {st, tx})
            if (s) cudaStreamDestroy(s);
        for (void* p : mem) cudaFree(p);
    }
    template <typename T> T* alloc(size_t count) {
        void* p = nullptr;
        ck(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
        mem.push_back(p);
        bytes += count * sizeof(T);
        return (T*) p;
    }
    template <typename T> T* upload(const T* src, size_t count) {
        T* p = alloc<T>(count);
        ck(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return p;
    }
    int heads_width(bool own) const { return (nq + 2 * (nq + ns) + (own ? ns : 0)) * HD; }
    // y = w x + beta y: rows of x (ldx apart) through w's m rows of k (ldw apart), f16 products, f32 sums
    void gemm(const __half* w, int ldw, const __half* in, int ldx, int k, int m, int count, void* out, cudaDataType_t type, float beta = 0.f) {
        const float one = 1.f;
        ck(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, count, k, &one, w, CUDA_R_16F, ldw, in, CUDA_R_16F, ldx, &beta, out, type, m,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
           "gemm");
    }
    void wait(cudaEvent_t e) { ck(cudaStreamWaitEvent(st, e, 0), "wait"); }
};

constexpr const char* KEYS[] = {
    "clip.has_vision_encoder", "clip.projector_type", "clip.use_silu", "clip.rope.freq_base",
    "clip.vision.projection_dim", "clip.vision.image_size", "clip.vision.preproc_image_size", "clip.vision.image_resize_algo",
    "clip.vision.image_mean", "clip.vision.image_std", "clip.vision.patch_size", "clip.vision.spatial_merge_size",
    "clip.vision.embedding_length", "clip.vision.feed_forward_length", "clip.vision.block_count",
    "clip.vision.attention.head_count", "clip.vision.attention.layer_norm_epsilon"};

}  // namespace

struct Encoder::Impl {
    int n = 0, max_tokens = 0;
    int edge = 0;   // patches along a picture's longest edge, at most: all its merged patches in one line
    float eps = 0.f;
    Normal normal{};
    std::vector<std::unique_ptr<Card>> card;
    float* out = nullptr;     // page-locked
    int2* pos = nullptr;      // page-locked
    std::vector<float> brk;   // [IMG_BREAK]'s embedding

    ~Impl() {
        card.clear();
        for (void* p : {(void*) out, (void*) pos})
            if (p) cudaFreeHost(p);
    }

    Impl(const char* path, int max_tokens_) : max_tokens(max_tokens_), edge(2 * max_tokens_) {
        ck(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
        need(n >= 1 && n <= MAXC && F % n == 0, std::to_string(n) + " cards do not split the FFN evenly");
        fnx::Gguf g(path);
        need(g.s("clip.projector_type") == "pixtral", "the projector is not Pixtral's");
        auto is = [&](const char* key, int64_t want) {
            need(g.i(key) == want, std::string(key) + " is " + std::to_string(g.i(key)) + ", this encoder is built for " + std::to_string(want));
        };
        is("clip.vision.embedding_length", D);
        is("clip.vision.attention.head_count", H);
        is("clip.vision.feed_forward_length", F);
        is("clip.vision.block_count", L);
        is("clip.vision.patch_size", PATCH);
        is("clip.vision.spatial_merge_size", 2);
        is("clip.vision.projection_dim", E);
        is("clip.vision.image_size", EDGE);
        is("clip.vision.preproc_image_size", EDGE);
        is("clip.use_silu", 1);
        need(g.f("clip.rope.freq_base") == 10000.0, "clip.rope.freq_base is not 10000");
        need(g.s("clip.vision.image_resize_algo") == "bicubic_opencv", "the pictures' resize is not bicubic_opencv");
        // a setting or a tensor this encoder does not know would change the result unseen
        for (const std::string& key : g.all_keys())
            if (key.rfind("clip.", 0) == 0)
                need(std::find(std::begin(KEYS), std::end(KEYS), key) != std::end(KEYS), "this encoder does not know the file's " + key);
        need(g.tensors().size() == 7 + 9 * L, "the file has " + std::to_string(g.tensors().size()) + " tensors, this encoder reads " + std::to_string(7 + 9 * L));
        eps = (float) g.f("clip.vision.attention.layer_norm_epsilon");
        const std::vector<float> mean = g.fa("clip.vision.image_mean"), dev = g.fa("clip.vision.image_std");
        need(mean.size() == 3 && dev.size() == 3, "clip.vision.image_mean and image_std are not three values each");
        std::copy_n(mean.data(), 3, normal.mean);
        std::copy_n(dev.data(), 3, normal.dev);
        const fnx::Tensor& t = g.t("v.token_embd.img_break");
        need(t.ne[0] == E && t.nrows() == 1 && (t.type == fnx::T_F32 || t.type == fnx::T_F16), "v.token_embd.img_break's shape");
        for (int i = 0; i < E; ++i)
            brk.push_back(t.type == fnx::T_F32 ? reinterpret_cast<const float*>(t.data)[i] : __half2float(reinterpret_cast<const __half*>(t.data)[i]));
        ck(cudaHostAlloc(&out, (size_t) max_tokens * E * sizeof(float), cudaHostAllocPortable), "page-locked embeddings");
        ck(cudaHostAlloc(&pos, (size_t) 4 * max_tokens * sizeof(int2), cudaHostAllocPortable), "page-locked positions");
        for (int c = 0; c < n; ++c) {
            card.push_back(std::make_unique<Card>());
            init(*card.back(), g, c);
        }
        for (int c = 0; c < n; ++c) {
            ck(cudaSetDevice(c), "cudaSetDevice");
            for (int o = 0; o < n; ++o)
                if (o != c) {
                    const cudaError_t e = cudaDeviceEnablePeerAccess(o, 0);
                    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                    else ck(e, "peer access between the cards");
                }
        }
    }

    void init(Card& b, const fnx::Gguf& g, int c) {
        b.dev = b.c = c;
        b.nq = H / n;
        b.ns = H - n * b.nq;
        b.fc = F / n;
        b.rmax = 4 * ((max_tokens + n - 1) / n);
        b.nmax = 4 * max_tokens;
        ck(cudaSetDevice(c), "cudaSetDevice");
        ck(cudaStreamCreateWithFlags(&b.st, cudaStreamNonBlocking), "stream");
        ck(cudaStreamCreateWithFlags(&b.tx, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&b.ready, cudaEventDisableTiming), "event");
        for (auto& t : b.sent)
            for (auto& q : t)
                for (int k = 1; k < n; ++k) ck(cudaEventCreateWithFlags(&q[k], cudaEventDisableTiming), "event");
        ck(cudaFuncSetAttribute(k_attend<AQ, AK>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Tiles)), "the attention's shared memory");
        ck(cublasCreate(&b.blas), "cublasCreate");
        ck(cublasSetStream(b.blas, b.st), "cublasSetStream");
        ck(cublasSetMathMode(b.blas, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode");

        auto matrix = [&](const std::string& name, int64_t cols, int64_t nrows) {
            const fnx::Tensor& t = g.t(name);
            need(t.type == fnx::T_F16 && t.ne[0] == cols && t.nrows() == nrows, name + " is not the f16 matrix this encoder is built for");
            return reinterpret_cast<const __half*>(t.data);
        };
        auto vec = [&](const std::string& name) {
            const fnx::Tensor& t = g.t(name);
            need(t.type == fnx::T_F32 && t.ne[0] == D && t.nrows() == 1, name + " is not an f32 vector of the encoder's width");
            return b.upload(reinterpret_cast<const float*>(t.data), D);
        };
        {
            const fnx::Tensor& t = g.t("v.patch_embd.weight");
            need(t.type == fnx::T_F16 && t.ne[0] == PATCH && t.ne[1] == PATCH && t.ne[2] == 3 && t.ne[3] == D, "v.patch_embd.weight's shape");
            const __half* src = reinterpret_cast<const __half*>(t.data);
            std::vector<__half> w((size_t) D * PLD);
            std::fill((uint16_t*) w.data(), (uint16_t*) (w.data() + w.size()), (uint16_t) 0);
            for (int r = 0; r < D; ++r) std::copy_n(src + (size_t) r * PATCH_DIM, PATCH_DIM, w.data() + (size_t) r * PLD);
            b.patch = b.upload(w.data(), w.size());
        }
        b.pre = vec("v.pre_ln.weight");
        b.mnorm = vec("mm.input_norm.weight");
        b.mm[0] = b.upload(matrix("mm.patch_merger.weight", 4 * D, D), (size_t) 4 * D * D);
        b.mm[1] = b.upload(matrix("mm.1.weight", D, E), (size_t) D * E);
        b.mm[2] = b.upload(matrix("mm.2.weight", E, E), (size_t) E * E);
        const int own = b.nq * HD, shared = b.ns * HD, first = c * own, last = n * own;   // a head's rows in the projections
        std::vector<__half> buf;
        for (int l = 0; l < L; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Layer& w = b.layer[l];
            w.ln1 = vec(p + "ln1.weight");
            w.ln2 = vec(p + "ln2.weight");
            buf.clear();
            auto take = [&](const __half* m, int row, int rows, int cols) { buf.insert(buf.end(), m + (size_t) row * cols, m + (size_t) (row + rows) * cols); };
            const __half *q = matrix(p + "attn_q.weight", D, D), *k = matrix(p + "attn_k.weight", D, D), *v = matrix(p + "attn_v.weight", D, D);
            take(q, first, own, D);
            for (const __half* m : {k, v}) take(m, first, own, D), take(m, last, shared, D);
            take(q, last, shared, D);
            w.heads = b.upload(buf.data(), buf.size());
            w.o = b.upload(matrix(p + "attn_out.weight", D, D), (size_t) D * D);
            buf.clear();
            take(matrix(p + "ffn_gate.weight", D, F), c * b.fc, b.fc, D);
            take(matrix(p + "ffn_up.weight", D, F), c * b.fc, b.fc, D);
            w.gu = b.upload(buf.data(), buf.size());
            buf.clear();
            const __half* d = matrix(p + "ffn_down.weight", F, D);
            for (int r = 0; r < D; ++r) buf.insert(buf.end(), d + (size_t) r * F + c * b.fc, d + (size_t) r * F + (c + 1) * b.fc);
            w.down = b.upload(buf.data(), buf.size());
        }
        // rot[p][i]: pair i of a head at position p; the pairs of the first half turn by the even frequencies, the second
        // half's by the odd ones (mtmd's build_rope_2d)
        std::vector<float2> rot((size_t) edge * HD / 2);
        for (int p = 0; p < edge; ++p)
            for (int i = 0; i < HD / 2; ++i) {
                const int j = i % (HD / 4);
                const double freq = std::pow(10000.0, -(4.0 * j + (i < HD / 4 ? 0 : 2)) / HD);
                rot[(size_t) p * HD / 2 + i] = make_float2((float) std::cos(p * freq), (float) std::sin(p * freq));
            }
        b.rot = b.upload(rot.data(), rot.size());

        const size_t R = (size_t) b.rmax, N = (size_t) b.nmax;
        b.pos = b.alloc<int2>(N);
        b.cols = b.alloc<Taps>((size_t) edge * PATCH);
        b.lines = b.alloc<Taps>((size_t) edge * PATCH);
        b.hin = b.alloc<__half>(R * D);   // the patches, and the projector's layers
        b.x = b.alloc<float>(R * D);
        b.y = b.alloc<float>(R * D);
        b.wide_bytes = std::max(R * std::max(b.heads_width(true), 2 * b.fc) * sizeof(float), LINES);   // before the layers, the picture's lines
        b.wide = b.alloc<float>(b.wide_bytes / sizeof(float));
        for (auto& p : b.rows) p = b.alloc<__half>(N * D);
        b.ho = {b.alloc<__half>(b.nq * N * HD), b.alloc<__half>((b.nq + b.ns) * N * HD), b.alloc<__half>((b.nq + b.ns) * N * HD),
                b.ns ? b.alloc<__half>(b.ns * R * HD) : nullptr, b.nq, b.ns, b.nmax, b.rmax};
        b.aout = b.alloc<__half>(N * own);
        if (b.ns) b.aown = b.alloc<__half>(R * shared);
        b.act = b.alloc<__half>(R * b.fc);
        for (int k = 0; k + 1 < n; ++k) {
            b.ain[k] = b.alloc<__half>(R * own);
            b.psend[k] = b.alloc<__half>(R * D);
            b.precv[k] = b.alloc<__half>(R * D);
        }
        if (std::getenv("SFNX_VISION_TRACE")) std::fprintf(stderr, "vision card %d: %zu MiB\n", c, b.bytes >> 20);
    }

    int M = 0, N = 0;   // the picture's merged patches and patches
    // card c's rows are [at(c), at(c + 1)); its chunk q of them [at(c, q), at(c, q + 1)), which is [off(c, q), ..) of its own
    int at(int c, int q = 0) const { return 4 * (int) ((int64_t) M * (c * CHUNKS + q) / (n * CHUNKS)); }
    int nrows(int c) const { return at(c + 1) - at(c); }
    int nrows(int c, int q) const { return at(c, q + 1) - at(c, q); }
    size_t off(int c, int q) const { return (size_t) (at(c, q) - at(c)); }
    int after(int c, int k) const { return (c + k) % n; }
    int before(int c, int k) const { return (c + n - k) % n; }

    template <typename Fn> void each(Fn fn) {
        for (auto& p : card) {
            ck(cudaSetDevice(p->dev), "cudaSetDevice");
            fn(*p);
        }
    }

    // to the k-th card after b, on b's copy stream, once b's work so far is done and the copy before it to that card: two at
    // a time into one card run at half speed while another card's link is idle. So every card sends its k-th before any
    // card its (k + 1)-th
    void send(Card& b, Trip t, int q, int k, __half* dst, const __half* src, size_t count) {
        ck(cudaEventRecord(b.ready, b.st), "event");
        ck(cudaStreamWaitEvent(b.tx, b.ready, 0), "wait");
        Card& to = *card[after(b.c, k)];
        if (to.inbound) ck(cudaStreamWaitEvent(b.tx, to.inbound, 0), "wait");
        if (count) ck(cudaMemcpyPeerAsync(dst, to.dev, src, b.dev, count * sizeof(__half), b.tx), "copy between the cards");
        ck(cudaEventRecord(b.sent[t][q][k], b.tx), "event");
        to.inbound = b.sent[t][q][k];
    }
    // waits for what the k-th card before b sent it
    void receive(Card& b, Trip t, int q, int k) { b.wait(card[before(b.c, k)]->sent[t][q][k]); }

    // x += unit * (y + the partials), then x's norm to b's rows[phase]
    void settle(Card& b, int q, float unit, bool partials, const float* w, int phase) {
        const int rows = nrows(b.c, q);
        const size_t from = off(b.c, q) * D;
        Parts in{};
        for (int k = 1; k < n && partials; ++k) in.p[in.n++] = b.precv[k - 1] + from;
        if (rows) k_norm<<<rows, 256, 0, b.st>>>(b.x + from, b.y + from, unit, in, w, eps, b.rows[phase] + (size_t) at(b.c, q) * D);
    }
    // chunk q of every card's rows[phase] to every other card
    void spread(int q, int phase, Trip t) {
        for (int k = 1; k < n; ++k)
            each([&](Card& b) {
                const size_t to = (size_t) at(b.c, q) * D;
                send(b, t, q, k, card[after(b.c, k)]->rows[phase] + to, b.rows[phase] + to, (size_t) nrows(b.c, q) * D);
            });
    }
    // chunk q of card o's rows to b's heads
    void project(Card& b, int l, int o, int q) {
        const int rows = nrows(o, q), row0 = at(o, q), width = b.heads_width(o == b.c);
        if (!rows) return;
        b.gemm(b.layer[l].heads, D, b.rows[0] + (size_t) row0 * D, D, D, width, rows, b.wide, CUDA_R_32F);
        k_heads<<<rows, 256, 0, b.st>>>(b.wide, width, row0, at(b.c), b.pos, b.rot, b.ho);
    }
    // b's FFN units' part of the sums of chunk q of card o's rows
    void units(Card& b, int l, int o, int q, void* out, cudaDataType_t type) {
        const int rows = nrows(o, q);
        const size_t count = (size_t) rows * b.fc;
        if (!rows) return;
        b.gemm(b.layer[l].gu, D, b.rows[1] + (size_t) at(o, q) * D, D, D, 2 * b.fc, rows, b.wide, CUDA_R_32F);
        k_swiglu<<<grid(count), 256, 0, b.st>>>(b.wide, b.fc, count, b.act);
        b.gemm(b.layer[l].down, b.fc, b.act, b.fc, b.fc, D, rows, out, type);
    }

    void attention(int l) {
        const int own = H / n * HD;   // a card's own heads' columns
        each([&](Card& b) {
            for (int q = 0; q < CHUNKS; ++q)
                for (int k = 1; k < n; ++k) {
                    receive(b, ROWS_ATT, q, k);
                    project(b, l, before(b.c, k), q);
                }
            const int mine = nrows(b.c);
            const Attend a{b.ho, N, mine, b.aout, b.aown};
            k_attend<AQ, AK><<<b.nq * ((N + AQ - 1) / AQ) + b.ns * ((mine + AQ - 1) / AQ), 4 * AQ, sizeof(Tiles), b.st>>>(a);
        });
        for (int q = 0; q < CHUNKS; ++q)
            for (int k = 1; k < n; ++k)
                each([&](Card& b) {
                    const int to = after(b.c, k);
                    send(b, HEADS, q, k, card[to]->ain[k - 1] + off(to, q) * own, b.aout + (size_t) at(to, q) * own, (size_t) nrows(to, q) * own);
                });
        for (int q = 0; q < CHUNKS; ++q) {
            each([&](Card& b) {
                const int mine = nrows(b.c), rows = nrows(b.c, q);
                const size_t from = off(b.c, q);
                const __half* o = b.layer[l].o;
                if (q == 0 && mine) {
                    b.gemm(o + b.c * own, D, b.aout + (size_t) at(b.c) * own, own, own, D, mine, b.y, CUDA_R_32F);
                    if (b.ns) b.gemm(o + n * own, D, b.aown, b.ns * HD, b.ns * HD, D, mine, b.y, CUDA_R_32F, 1.f);
                }
                for (int k = 1; k < n; ++k) {
                    receive(b, HEADS, q, k);
                    if (rows) b.gemm(o + before(b.c, k) * own, D, b.ain[k - 1] + from * own, own, own, D, rows, b.y + from * D, CUDA_R_32F, 1.f);
                }
                settle(b, q, 1.f, false, b.layer[l].ln2, 1);
            });
            spread(q, 1, ROWS_FFN);
            if (q == 0) each([&](Card& b) { units(b, l, b.c, q, b.y + off(b.c, q) * D, CUDA_R_32F); });
        }
    }

    void ffn(int l) {
        for (int q = 0; q < CHUNKS; ++q)
            for (int k = 1; k < n; ++k)
                each([&](Card& b) {
                    // the sums go back to the card the rows came from: the (n - k)-th after this one
                    const int o = before(b.c, k);
                    const size_t from = off(o, q) * D;
                    receive(b, ROWS_FFN, q, k);
                    units(b, l, o, q, b.psend[k - 1] + from, CUDA_R_16F);
                    send(b, SUMS, q, n - k, card[o]->precv[k - 1] + from, b.psend[k - 1] + from, (size_t) nrows(o, q) * D);
                });
        // a card's own rows wait for no copy: the first chunk filled the time until the others' came, the rest go last
        each([&](Card& b) {
            for (int q = 1; q < CHUNKS; ++q) units(b, l, b.c, q, b.y + off(b.c, q) * D, CUDA_R_32F);
        });
        const bool last = l + 1 == L;   // the projector's rows stay on their card
        for (int q = 0; q < CHUNKS; ++q) {
            each([&](Card& b) {
                for (int k = 1; k < n; ++k) receive(b, SUMS, q, k);
                settle(b, q, FFN_UNIT, true, last ? b.mnorm : b.layer[l + 1].ln1, 0);
            });
            if (last) continue;
            spread(q, 0, ROWS_ATT);
            each([&](Card& b) { project(b, l + 1, b.c, q); });
        }
    }

    // each card's patches to its hin. The lines its rows are made of go to the card in strips that fit `wide`
    void load(const uint8_t* rgb, Size from, Size to) {
        const int pw = to.w / PATCH, ph = to.h / PATCH, across = pw / 2;
        need(pw > 0 && ph > 0 && to.w % (2 * PATCH) == 0 && to.h % (2 * PATCH) == 0,
             "a picture of " + std::to_string(to.w) + " x " + std::to_string(to.h));
        M = across * (ph / 2), N = 4 * M;
        need(M <= max_tokens, "a picture of " + std::to_string(M) + " merged patches, over the limit of " + std::to_string(max_tokens));
        for (int i = 0; i < N; ++i) {
            const int m = i / 4;
            pos[i] = make_int2(m / across * 2 + i % 4 / 2, m % across * 2 + i % 2);   // row, column
        }
        const std::vector<Taps> cols = taps(from.w, to.w), rows = taps(from.h, to.h);
        const size_t line = (size_t) from.w * 3;
        each([&](Card& b) {
            ck(cudaMemcpyAsync(b.pos, pos, (size_t) N * sizeof(int2), cudaMemcpyHostToDevice, b.st), "positions");
            if (!nrows(b.c)) return;
            ck(cudaMemcpyAsync(b.cols, cols.data(), cols.size() * sizeof(Taps), cudaMemcpyHostToDevice, b.st), "the resize's columns");
            const size_t fit = b.wide_bytes / line;
            const int first = at(b.c), last = at(b.c + 1), end = (last / 4 + across - 1) / across;   // merged rows up to `end`
            for (int a = first / 4 / across, z = a; a < end; a = z) {
                std::vector<int> need_lines;   // ascending
                std::vector<Taps> strip;
                for (; z < end; ++z) {
                    std::vector<int> more = need_lines;
                    for (int y = z * 2 * PATCH; y < (z + 1) * 2 * PATCH; ++y)
                        for (int s : rows[y].at)
                            if (more.empty() || s > more.back()) more.push_back(s);
                    if (more.size() > fit) break;
                    need_lines.swap(more);
                }
                need(z > a, "a picture " + std::to_string(from.w) + " pixels wide, too wide to resize on the card");
                for (int y = a * 2 * PATCH; y < z * 2 * PATCH; ++y) {
                    strip.push_back(rows[y]);
                    for (int& s : strip.back().at) s = (int) (std::lower_bound(need_lines.begin(), need_lines.end(), s) - need_lines.begin());
                }
                for (size_t i = 0, j; i < need_lines.size(); i = j) {
                    for (j = i + 1; j < need_lines.size() && need_lines[j] == need_lines[j - 1] + 1;) ++j;
                    ck(cudaMemcpyAsync((uint8_t*) b.wide + i * line, rgb + need_lines[i] * line, (j - i) * line, cudaMemcpyHostToDevice, b.st), "the picture");
                }
                ck(cudaMemcpyAsync(b.lines + a * 2 * PATCH, strip.data(), strip.size() * sizeof(Taps), cudaMemcpyHostToDevice, b.st), "the resize's rows");
                const int r0 = std::max(first, 4 * a * across), r1 = std::min(last, 4 * z * across);
                k_patches<<<grid((size_t) (r1 - r0) * PLD), 256, 0, b.st>>>((const uint8_t*) b.wide, from.w, b.cols, b.lines, b.pos, r0, r1 - r0, normal,
                                                                             b.hin + (size_t) (r0 - first) * PLD);
            }
        });
    }
    void finish() {
        each([&](Card& b) {
            ck(cudaStreamSynchronize(b.st), "a card's work");
            ck(cudaStreamSynchronize(b.tx), "a card's copies");
        });
        ck(cudaGetLastError(), "a kernel launch");
    }

    const float* encode(const uint8_t* rgb, Size from, Size to) {
        load(rgb, from, to);
        each([&](Card& b) {
            const int rows = nrows(b.c);
            if (rows) {
                b.gemm(b.patch, PLD, b.hin, PLD, PLD, D, rows, b.x, CUDA_R_32F);
                k_norm<<<rows, 256, 0, b.st>>>(b.x, nullptr, 0.f, Parts{}, b.pre, eps, nullptr);
                ck(cudaMemsetAsync(b.y, 0, (size_t) rows * D * sizeof(float), b.st), "zero");
            }
            for (int q = 0; q < CHUNKS; ++q) settle(b, q, 1.f, false, b.layer[0].ln1, 0);
        });
        for (int q = 0; q < CHUNKS; ++q) {
            spread(q, 0, ROWS_ATT);
            each([&](Card& b) { project(b, 0, b.c, q); });
        }
        for (int l = 0; l < L; ++l) {
            attention(l);
            ffn(l);
        }
        each([&](Card& b) {
            const int rows = nrows(b.c), m = rows / 4;
            if (!m) return;
            k_merge<<<rows, 256, 0, b.st>>>(b.rows[0] + (size_t) at(b.c) * D, b.rows[1]);
            b.gemm(b.mm[0], 4 * D, b.rows[1], 4 * D, 4 * D, D, m, b.y, CUDA_R_32F);
            k_half<<<grid((size_t) m * D), 256, 0, b.st>>>(b.y, (size_t) m * D, false, b.hin);
            b.gemm(b.mm[1], D, b.hin, D, D, E, m, b.y, CUDA_R_32F);
            k_half<<<grid((size_t) m * E), 256, 0, b.st>>>(b.y, (size_t) m * E, true, b.hin);
            b.gemm(b.mm[2], E, b.hin, E, E, E, m, b.y, CUDA_R_32F);
            ck(cudaMemcpyAsync(out + (size_t) at(b.c) / 4 * E, b.y, (size_t) m * E * sizeof(float), cudaMemcpyDeviceToHost, b.st), "embeddings");
        });
        finish();
        const uint32_t* bits = reinterpret_cast<const uint32_t*>(out);
        bool bad = false;
        for (size_t i = 0; i < (size_t) M * E; ++i) bad |= (bits[i] & 0x7f800000u) == 0x7f800000u;
        need(!bad, "a value left f16's range in the encoder");
        return out;
    }

    void patches(const uint8_t* rgb, Size from, Size to, uint16_t* dst) {
        load(rgb, from, to);
        each([&](Card& b) {
            if (const int rows = nrows(b.c))
                ck(cudaMemcpy2DAsync(dst + (size_t) at(b.c) * PATCH_DIM, PATCH_DIM * 2, b.hin, PLD * 2, PATCH_DIM * 2, rows, cudaMemcpyDeviceToHost, b.st), "patches");
        });
        finish();
    }
};

Encoder::Encoder(const char* mmproj, int max_tokens) : impl_(std::make_unique<Impl>(mmproj, max_tokens)) {}
Encoder::~Encoder() = default;
const float* Encoder::encode(const uint8_t* rgb, Size from, Size to) { return impl_->encode(rgb, from, to); }
const float* Encoder::row_break() const { return impl_->brk.data(); }
void Encoder::patches(const uint8_t* rgb, Size from, Size to, uint16_t* out) { impl_->patches(rgb, from, to, out); }

}  // namespace pixtral
