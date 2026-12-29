// Mistral 5 Nano's kernels (nano_kernels.hpp). Functions as llama.cpp's CUDA backend evaluates them (expf, tanhf,
// rsqrtf; q8_1 rows as its quantize_q8_1 writes them), the reference the engine is held to.
#include "nano_kernels.hpp"
#ifdef FNX_COMPILED_ROUTE
#include "compiled_route.hpp"
#ifdef FNX_COMPILED_EXPERTS
#include "compiled_experts.hpp"
#endif
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "common.cuh"
#include "vecdotq.cuh"

#ifdef FNX_MX_BAND
#if !defined(FNX_COMPILED_EXPERTS) || !defined(FNX_NANO_MX_WORDS)
#error "FNX_MX_BAND packs the experts in bands for the kernels of FNX_COMPILED_EXPERTS and FNX_NANO_MX_WORDS: build with all three or none"
#endif
#include "mx_layout.cuh"
#endif

namespace fnx {

namespace {

constexpr float NANO_CLAMP = 16.0f;   // llama.cpp's relu_clamp for nemochonk (fixed there, not a file key)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
// a kernel's dynamic shared memory past 48 KiB, allowed on the current device (a function attribute of each device, set
// once there; the first call on a device runs on the host before any launch, not inside a capture)
void smem_past_48k(const void* fn, size_t bytes, const char* who) {
    constexpr int MAX_DEV = 64;
    static const void* done[MAX_DEV][4] = {};
    int dev = -1;
    need(cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < MAX_DEV, std::string(who) + ": the current device");
    for (const void* d : done[dev])
        if (d == fn) return;
    const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
    need(e == cudaSuccess, std::string(who) + ": " + std::to_string(bytes) + " bytes of shared memory: " + cudaGetErrorString(e));
    for (const void*& d : done[dev])
        if (!d) {
            d = fn;
            return;
        }
    throw std::runtime_error(std::string(who) + ": more kernels past 48 KiB than smem_past_48k keeps");
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a sum over the block's NT threads, every thread gets it (sh: NT / 32 floats)
template <int NT>
__device__ __forceinline__ float bsum(float v, float* sh) {
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) s += sh[i];
    return s;
}
__device__ __forceinline__ float sigmoid_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu__(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float act_(float x) {
    const float r = fmaxf(tanhf(x * (1.0f / NANO_CLAMP)) * NANO_CLAMP, 0.0f);
    return r * r;
}
// a warp's 32 values (one a lane) as a q8_1 block, and its split twin when given (tq: the block's 32 values, td: its scale)
__device__ __forceinline__ void q8_put(float xi, block_q8_1* q, int8_t* tq, float* td) {
    const int lane = threadIdx.x & 31;
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    q->qs[lane] = qv;
    if (lane == 0) q->ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[lane] = qv;
        if (lane == 0) *td = __half2float(__float2half(d));
    }
}

// ---------------------------------------------------------------- the three streams
// Reproduce q8_put followed by k_nano_q81_f16, including the rounded scale.
__device__ __forceinline__ __half qhalf(float x) {
    const float amax = wmax(fabsf(x)), d = amax / 127.f;
    const int8_t q = amax == 0.f ? 0 : (int8_t) roundf(x / d);
    return __float2half(__half2float(__float2half(d)) * (float) q);
}

__global__ void k_act_qhalf(const float* x, __half* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = qhalf(act_(x[i]));
}

struct NanoReads {
    NanoRead r[2];
};
constexpr int HC_THREADS = 1024, HC_PER = N / HC_THREADS;
static_assert(N % HC_THREADS == 0 && HC_THREADS % 32 == 0, "a row's values split evenly over the threads, a warp a q8_1 block");

template<bool Half, int Reads>
__global__ void __launch_bounds__(HC_THREADS) k_nano_hc(float* R, const float* mix, const float* wr, const float* u1, int u1s, const float* u2,
                                                        NanoReads rd, float eps, const __half* gathered) {
    __shared__ float sh[HC_THREADS / 32];
    const int t = blockIdx.x, tid = threadIdx.x;
    float* row = R + (size_t) t * NANO_ROW;
    float s[HC_PER][NANO_NS];
#pragma unroll
    for (int k = 0; k < HC_PER; ++k)
#pragma unroll
        for (int j = 0; j < NANO_NS; ++j) s[k][j] = row[j * N + tid + k * HC_THREADS];
    if (mix) {
#pragma unroll
        for (int k = 0; k < HC_PER; ++k) {
            const int i = tid + k * HC_THREADS;
            const float base = gathered ? __half2float(gathered[(size_t) t * N + i]) : u1[(size_t) t * u1s + i];
            const float u = u2 ? base + u2[(size_t) t * N + i] : base;
            float ns[NANO_NS];
#pragma unroll
            for (int m = 0; m < NANO_NS; ++m) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < NANO_NS; ++j) a += mix[m * NANO_NS + j] * s[k][j];
                ns[m] = a + wr[m] * u;
            }
#pragma unroll
            for (int m = 0; m < NANO_NS; ++m) {
                s[k][m] = ns[m];
                row[m * N + i] = ns[m];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        const NanoRead& rr = rd.r[r];
        float x[HC_PER], ss = 0.f;
#pragma unroll
        for (int k = 0; k < HC_PER; ++k) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < NANO_NS; ++j) a += rr.w[j] * s[k][j];
            x[k] = a;
            ss += a * a;
        }
        const float sc = rsqrtf(bsum<HC_THREADS>(ss, sh) / (float) N + eps);
#pragma unroll
        for (int k = 0; k < HC_PER; ++k) {
            const int i = tid + k * HC_THREADS;
            const float y = x[k] * sc * rr.norm[i];
            if (rr.y) rr.y[(size_t) t * N + i] = y;
            if constexpr (Half) {
                static_cast<__half*>(rr.q)[(size_t) t * N + i] = qhalf(y);
            } else if (rr.q) {
                const size_t b = (size_t) t * (N / 32) + i / 32;
                q8_put(y, (block_q8_1*) rr.q + b, rr.tq ? rr.tq + b * 32 : nullptr, rr.td ? rr.td + b : nullptr);
            }
        }
    }
}

// Prompt gathers use half input and output. Windows use float updates and Q8 output.
// Publish both norms with one barrier. The 32
// warp sums must still be added in index order to match bsum<1024>.
template<int Reads, class Input>
__global__ void __launch_bounds__(HC_THREADS) k_nano_joint(float* __restrict__ R, const float* __restrict__ mix,
                                                          const float* __restrict__ wr, const float* __restrict__ u2,
                                                          NanoReads rd, float eps, const Input* __restrict__ input, int stride) {
    constexpr int warps = HC_THREADS / 32;
    __shared__ float partial[Reads][warps];
    const int t = blockIdx.x, tid = threadIdx.x;
    float x[Reads][HC_PER], ss[Reads] = {};
#pragma unroll
    for (int k = 0; k < HC_PER; ++k) {
        const int i = tid + k * HC_THREADS;
        float* row = R + (size_t) t * NANO_ROW + i;
        float s[NANO_NS], a[NANO_NS];
#pragma unroll
        for (int j = 0; j < NANO_NS; ++j) s[j] = row[j * N];
        const float base = input[(size_t) t * stride + i];
        const float u = u2 ? base + u2[(size_t) t * N + i] : base;
#pragma unroll
        for (int m = 0; m < NANO_NS; ++m) {
            float y = 0.f;
#pragma unroll
            for (int j = 0; j < NANO_NS; ++j) y += mix[m * NANO_NS + j] * s[j];
            a[m] = y + wr[m] * u;
            row[m * N] = a[m];
        }
#pragma unroll
        for (int r = 0; r < Reads; ++r) {
            float y = 0.f;
#pragma unroll
            for (int j = 0; j < NANO_NS; ++j) y += rd.r[r].w[j] * a[j];
            x[r][k] = y;
            ss[r] += y * y;
        }
    }
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        const float v = wsum(ss[r]);
        if ((tid & 31) == 0) partial[r][tid >> 5] = v;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < warps; ++j) sum += partial[r][j];
        const float sc = rsqrtf(sum / (float) N + eps);
        const NanoRead& rr = rd.r[r];
#pragma unroll
        for (int k = 0; k < HC_PER; ++k) {
            const int i = tid + k * HC_THREADS;
            const float y = x[r][k] * sc * rr.norm[i];
            if (rr.y) rr.y[(size_t) t * N + i] = y;
            if constexpr (std::is_same_v<Input, __half>) {
                static_cast<__half*>(rr.q)[(size_t) t * N + i] = qhalf(y);
            } else if (rr.q) {
                const size_t b = (size_t) t * (N / 32) + i / 32;
                q8_put(y, (block_q8_1*) rr.q + b, rr.tq ? rr.tq + b * 32 : nullptr, rr.td ? rr.td + b : nullptr);
            }
        }
    }
}

// ---------------------------------------------------------------- GDP
// One block a head: thread (column j of the head's 64 values, part p of 4) holds rows [32 p, 32 p + 32) of column j of
// the state. A row's q and k vectors in shared memory as [i % 32][i / 32] (the four parts of a column read four banks).
constexpr int GDP_THREADS = GV * 4;
constexpr int GDP_HCH = GK_ + GR * (GK_ + GV);   // a head's conv channels: q 128, k 3 x 128, v 3 x 64
static_assert(GK_ == 128 && GDP_THREADS == 256, "the GDP core's thread layout: four parts of 32 key rows, a thread a value column and part");

// the head's channel c (of GDP_HCH) as a card channel
__device__ __forceinline__ int gdp_card_ch(int c, int h, int g) {
    if (c < GK_) return h * GK_ + c;
    if (c < GK_ * (1 + GR)) {
        const int s = (c - GK_) / GK_, i = (c - GK_) % GK_;
        return g * GK_ + (s * g + h) * GK_ + i;
    }
    const int s = (c - GK_ * (1 + GR)) / GV, j = (c - GK_ * (1 + GR)) % GV;
    return g * GK_ * (1 + GR) + (s * g + h) * GV + j;
}

__global__ void __launch_bounds__(GDP_THREADS) k_gdp(const float* __restrict__ gin, float* __restrict__ hist0, const float* __restrict__ convw,
                                                    const float* __restrict__ dt, const float* __restrict__ ssm_a, const float* __restrict__ nw,
                                                    float* __restrict__ S0, block_q8_1* __restrict__ yq, int8_t* __restrict__ tq,
                                                    float* __restrict__ td, const int* __restrict__ ctl0, GdnLanes gl, float* __restrict__ snap,
                                                    float* __restrict__ hsnap, int g, int T, float eps) {
    const int h = blockIdx.x, seg = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // A zero launch length selects one block per possible segment. Unused entries have length zero.
    if (!T) {
        T = gl.row0[MAXT + seg];
        if (!T) return;
    }
    // the segment's state, history, position word and first window row (gl's arrays; a lone window's own when null)
    float* const S = gl.S ? gl.S[seg] : S0;
    float* const hist = gl.hist ? gl.hist[seg] : hist0;
    const int* const ctl = gl.ctl ? gl.ctl[seg] : ctl0;
    const int r0 = gl.row0 ? gl.row0[seg] : gl.S ? seg : 0;
    const int ch = gdp_ch(g), gs = gdp_gin(g);
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    // the conv's input at the segment's row t (-3 .. T - 1: before it, the history)
    auto xin = [&](int t, int c) { return t < 0 ? hin[(size_t) (3 + t) * ch + c] : gin[(size_t) (r0 + t) * gs + c]; };

    __shared__ float qs[32][4], ks[GR][32][4], vs[GR][GV], red[GDP_THREADS / 32], ys[GV];
    __shared__ float gate_s[1 + GR];   // exp(g), then the three betas

    const int j = tid >> 2, part = tid & 3;
    float* st = S + (size_t) h * GK_ * GV + (size_t) part * 32 * GV + j;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[(size_t) r * GV];
    const float oscale = 1.0f / sqrtf((float) GK_);
    const float l2scale = 1.0f / sqrtf((float) GK_);

    for (int t = 0; t < T; ++t) {
        // conv over the last four inputs, then SiLU
        for (int c = tid; c < GDP_HCH; c += GDP_THREADS) {
            const int cc = gdp_card_ch(c, h, g);
            const float* w = convw + (size_t) cc * 4;
            const float y = silu__(w[0] * xin(t - 3, cc) + w[1] * xin(t - 2, cc) + w[2] * xin(t - 1, cc) + w[3] * xin(t, cc));
            if (c < GK_) qs[c % 32][c / 32] = y;
            else if (c < GK_ * (1 + GR)) {
                const int s3 = (c - GK_) / GK_, i = (c - GK_) % GK_;
                ks[s3][i % 32][i / 32] = y;
            } else {
                const int s3 = (c - GK_ * (1 + GR)) / GV;
                vs[s3][(c - GK_ * (1 + GR)) % GV] = y;
            }
        }
        if (tid == 0) {
            const float x = gin[(size_t) (r0 + t) * gs + gdp_alpha_off(g) + h] + dt[h];
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            gate_s[0] = expf(sp * ssm_a[h]);
        } else if (tid <= GR) {
            gate_s[tid] = sigmoid_(gin[(size_t) (r0 + t) * gs + gdp_beta_off(g) + (tid - 1) * g + h]);
        }
        __syncthreads();
        // L2 norms of q and the three k: x * rsqrt(Σx² / 128 + 1e-6 / 128) / sqrt(128); a vector two warps
        {
            const int v = warp >> 1, half = warp & 1;
            float* x = v == 0 ? &qs[0][0] : &ks[v - 1][0][0];
            const float a = x[(half * 64 + lane) % 32 * 4 + (half * 64 + lane) / 32];
            const float b = x[(half * 64 + 32 + lane) % 32 * 4 + (half * 64 + 32 + lane) / 32];
            const float ss = wsum(a * a + b * b);
            if (lane == 0) red[warp] = ss;
            __syncthreads();
            const float sc = rsqrtf((red[2 * v] + red[2 * v + 1]) / (float) GK_ + 1e-6f / (float) GK_) * l2scale;
            x[(half * 64 + lane) % 32 * 4 + (half * 64 + lane) / 32] = a * sc;
            x[(half * 64 + 32 + lane) % 32 * 4 + (half * 64 + 32 + lane) / 32] = b * sc;
        }
        __syncthreads();
        // three delta steps: the decay before the first, the read after the last
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] *= gate_s[0];
        float o = 0.f;
#pragma unroll
        for (int s3 = 0; s3 < GR; ++s3) {
            float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
            for (int r = 0; r < 32; r += 4) {
                kv0 += s[r] * ks[s3][r][part];
                kv1 += s[r + 1] * ks[s3][r + 1][part];
                kv2 += s[r + 2] * ks[s3][r + 2][part];
                kv3 += s[r + 3] * ks[s3][r + 3][part];
            }
            float kv = (kv0 + kv1) + (kv2 + kv3);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            const float delta = (vs[s3][j] - kv) * gate_s[1 + s3];
#pragma unroll
            for (int r = 0; r < 32; ++r) s[r] += ks[s3][r][part] * delta;
        }
        {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int r = 0; r < 32; r += 4) {
                a0 += s[r] * qs[r][part];
                a1 += s[r + 1] * qs[r + 1][part];
                a2 += s[r + 2] * qs[r + 2][part];
                a3 += s[r + 3] * qs[r + 3][part];
            }
            o = (a0 + a1) + (a2 + a3);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o *= oscale;
        }
        if (snap && t < T - 1) {
            float* sp = snap + (size_t) (r0 + t) * g * GK_ * GV + (st - S);
#pragma unroll
            for (int r = 0; r < 32; ++r) sp[(size_t) r * GV] = s[r];
        }
        // gated by silu(gate), RMS-normed over the head's 64, times the norm, as two q8_1 blocks
        if (part == 0) ys[j] = o * silu__(gin[(size_t) (r0 + t) * gs + gdp_gate_off(g) + h * GV + j]);
        __syncthreads();
        if (warp == 0) {
            const float y0 = ys[lane], y1 = ys[32 + lane];
            const float sc = rsqrtf(wsum(y0 * y0 + y1 * y1) / (float) GV + eps);
            const size_t b = (size_t) (r0 + t) * (g * GV / 32) + h * 2;
            q8_put(y0 * sc * nw[h * GV + lane], yq + b, tq ? tq + b * 32 : nullptr, td ? td + b : nullptr);
            q8_put(y1 * sc * nw[h * GV + 32 + lane], yq + b + 1, tq ? tq + (b + 1) * 32 : nullptr, td ? td + b + 1 : nullptr);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[(size_t) r * GV] = s[r];
    // the history the window leaves (and, speculative, the one each shorter keep leaves): this head's channels
    for (int c = tid; c < GDP_HCH; c += GDP_THREADS) {
        const int cc = gdp_card_ch(c, h, g);
#pragma unroll
        for (int k = 0; k < 3; ++k) hout[(size_t) k * ch + cc] = xin(T - 3 + k, cc);
        if (hsnap)
            for (int n = 1; n < T; ++n)
#pragma unroll
                for (int k = 0; k < 3; ++k) hsnap[((size_t) (r0 + n - 1) * 3 + k) * ch + cc] = xin(n - 3 + k, cc);
    }
}

// ---------------------------------------------------------------- GDP over a prompt chunk
// k_gdp's arithmetic in three passes: every row and head's conv, SiLU, L2 norms and gates at once (prep: q [128],
// k [3][128], v [3][64], exp(g), the three betas); the delta steps, a warp per head and GDP_PF_CG of its value columns
// walking the rows (a column's state is its own: the k . S sums and updates touch only it); the gate, norm and q8_1 rows
// at once. The history left: the chunk's last three conv inputs (and before it, the history read), written by prep from
// the gin rows it already reads: a block of the chunk's last three rows owns them, and shorter chunks their last blocks
constexpr int GDP_PF_CG = 4, GDP_PF_P = 8, GDP_PF_R = GK_ / GDP_PF_P;   // a warp: 4 value columns x 8 parts of 16 key rows
constexpr int GDP_PF_ROWS = 4, GDP_PF_TAPS = nano::GCONV;   // prep rows a block; the conv's taps
static_assert(GDP_PF_CG * GDP_PF_P == 32 && GV % GDP_PF_CG == 0, "a warp's columns and parts");
// where key row i of q or a k sits in its prep vector: part-interleaved (row r of part p at r * 8 + p), so a warp's
// eight parts read eight banks
__device__ __forceinline__ int gdp_pf_at(int i) { return (i % GDP_PF_R) * GDP_PF_P + i / GDP_PF_R; }

__global__ void __launch_bounds__(GDP_THREADS) k_gdp_pf_prep(const float* __restrict__ gin, float* __restrict__ hist0,
                                                            const float* __restrict__ convw, const float* __restrict__ dt,
                                                            const float* __restrict__ ssm_a, const int* __restrict__ ctl, float* __restrict__ prep,
                                                            int g, int T) {
    const int t0 = blockIdx.x * GDP_PF_ROWS, h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nr = T - t0 < GDP_PF_ROWS ? T - t0 : GDP_PF_ROWS;
    const int ch = gdp_ch(g), gs = gdp_gin(g);
    const unsigned par = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist0 + (size_t) par * 3 * ch;
    float* hout = hist0 + (size_t) (par ^ 1u) * 3 * ch;
    auto xin = [&](int r, int c) { return r < 0 ? hin[(size_t) (3 + r) * ch + c] : gin[(size_t) r * gs + c]; };
    __shared__ float y[GDP_PF_ROWS][GDP_HCH], red[GDP_PF_ROWS][GDP_THREADS / 32];
    const int nt = nr + GDP_PF_TAPS - 1;   // the conv taps the block's rows read: t0 - 3 .. t0 + nr - 1
    for (int c = tid; c < GDP_HCH; c += GDP_THREADS) {
        const int cc = gdp_card_ch(c, h, g);
        const float* w = convw + (size_t) cc * GDP_PF_TAPS;
        float x[GDP_PF_ROWS + GDP_PF_TAPS - 1];
#pragma unroll
        for (int k = 0; k < GDP_PF_ROWS + GDP_PF_TAPS - 1; ++k) x[k] = k < nt ? xin(t0 - 3 + k, cc) : 0.0f;
#pragma unroll
        for (int r = 0; r < GDP_PF_ROWS; ++r)
            if (r < nr) y[r][c] = silu__(w[0] * x[r] + w[1] * x[r + 1] + w[2] * x[r + 2] + w[3] * x[r + 3]);
        // the history the chunk leaves: its last three conv inputs, each owned by the block that holds it
#pragma unroll
        for (int k = 0; k < GR; ++k) {
            const int rp = T - 3 + k, own = rp < 0 ? 0 : rp - rp % GDP_PF_ROWS;
            if (t0 == own) hout[(size_t) k * ch + cc] = xin(rp, cc);
        }
    }
    __syncthreads();
    // q and the three k: x * rsqrt(Σx² / 128 + 1e-6 / 128) / sqrt(128), a vector two warps (as k_gdp), a row at a time
    const int v = warp >> 1, half = warp & 1;
    float a[GDP_PF_ROWS], b[GDP_PF_ROWS];
#pragma unroll
    for (int r = 0; r < GDP_PF_ROWS; ++r) {
        a[r] = r < nr ? y[r][v * GK_ + half * 64 + lane] : 0.0f;
        b[r] = r < nr ? y[r][v * GK_ + half * 64 + 32 + lane] : 0.0f;
        const float ss = wsum(a[r] * a[r] + b[r] * b[r]);
        if (lane == 0) red[r][warp] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < GDP_PF_ROWS; ++r) {
        if (r >= nr) continue;
        const int t = t0 + r;
        const float sc = rsqrtf((red[r][2 * v] + red[r][2 * v + 1]) / (float) GK_ + 1e-6f / (float) GK_) * (1.0f / sqrtf((float) GK_));
        float* out = prep + ((size_t) t * g + h) * GDP_PREP;
        out[v * GK_ + gdp_pf_at(half * 64 + lane)] = a[r] * sc;
        out[v * GK_ + gdp_pf_at(half * 64 + 32 + lane)] = b[r] * sc;
        for (int c = GK_ * (1 + GR) + tid; c < GDP_HCH; c += GDP_THREADS) out[c] = y[r][c];
        if (tid == 0) {
            const float x = gin[(size_t) t * gs + gdp_alpha_off(g) + h] + dt[h];
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            out[GDP_HCH] = expf(sp * ssm_a[h]);
        } else if (tid <= GR) {
            out[GDP_HCH + tid] = sigmoid_(gin[(size_t) t * gs + gdp_beta_off(g) + (tid - 1) * g + h]);
        }
    }
}

// grid (g, GV / GDP_PF_CG), a warp: lane = 8 j + part, column cg * GDP_PF_CG + j, key rows [16 part, 16 part + 16). A
// row's prep goes global -> registers two rows ahead -> shared memory one row ahead. The row's decay is applied at the
// end of the row before, and its output (q . S) dot is evaluated at the start of the next row's iteration, so the
// output's warp reduction runs beside that row's delta steps instead of waiting at the end of the chain: the warp's
// per-row latency is the three delta reductions alone (the block's shared-row staging also fills their stalls)
__global__ void __launch_bounds__(32) k_gdp_pf_rec(const float* __restrict__ prep, float* __restrict__ S, float* __restrict__ o, int g, int T) {
    constexpr int R = GDP_PF_R, NV = (GDP_PREP / 4 + 31) / 32;   // key rows a lane; float4s a lane carries of a row
    const int h = blockIdx.x, lane = threadIdx.x, j = lane >> 3, part = lane & 7, col = blockIdx.y * GDP_PF_CG + j;
    float* st = S + (size_t) h * GK_ * GV + (size_t) part * R * GV + col;
    float s[R], q[R];
#pragma unroll
    for (int r = 0; r < R; ++r) s[r] = st[(size_t) r * GV];
    const float oscale = 1.0f / sqrtf((float) GK_);
    __shared__ float4 buf[2][NV * 32];
    float4 nx[NV];
    auto fetch = [&](int t) {
        const float4* src = reinterpret_cast<const float4*>(prep + ((size_t) t * g + h) * GDP_PREP);
#pragma unroll
        for (int m = 0; m < NV; ++m)
            if (lane + 32 * m < GDP_PREP / 4) nx[m] = src[lane + 32 * m];
    };
    auto put = [&](int k) {
#pragma unroll
        for (int m = 0; m < NV; ++m) buf[k][lane + 32 * m] = nx[m];
    };
    // a row's three delta steps on the decayed state s
    auto steps = [&](const float* p) {
#pragma unroll
        for (int s3 = 0; s3 < GR; ++s3) {
            const float* k = p + GK_ + s3 * GK_ + part;
            float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
            for (int r = 0; r < R; r += 4) {
                kv0 += s[r] * k[r * GDP_PF_P];
                kv1 += s[r + 1] * k[(r + 1) * GDP_PF_P];
                kv2 += s[r + 2] * k[(r + 2) * GDP_PF_P];
                kv3 += s[r + 3] * k[(r + 3) * GDP_PF_P];
            }
            float kv = (kv0 + kv1) + (kv2 + kv3);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            const float delta = (p[GK_ * (1 + GR) + s3 * GV + col] - kv) * p[GDP_HCH + 1 + s3];
#pragma unroll
            for (int r = 0; r < R; ++r) s[r] += k[r * GDP_PF_P] * delta;
        }
    };
    // the row just stepped's output: the q held from that row against the state it left
    auto project = [&](float* dst) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int r = 0; r < R; r += 4) {
            a0 += s[r] * q[r];
            a1 += s[r + 1] * q[r + 1];
            a2 += s[r + 2] * q[r + 2];
            a3 += s[r + 3] * q[r + 3];
        }
        float ov = (a0 + a1) + (a2 + a3);
        ov += __shfl_xor_sync(0xffffffffu, ov, 1);
        ov += __shfl_xor_sync(0xffffffffu, ov, 2);
        ov += __shfl_xor_sync(0xffffffffu, ov, 4);
        if (part == 0) *dst = ov * oscale;
    };
    fetch(0);
    put(0);
    if (T > 1) fetch(1);
    __syncwarp();
    {   // row 0: its decay, its q (for the next iteration's output), its delta steps
        const float* p = reinterpret_cast<const float*>(buf[0]);
        const float gate = p[GDP_HCH];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] *= gate;
#pragma unroll
        for (int r = 0; r < R; ++r) q[r] = p[part + r * GDP_PF_P];
        steps(p);
    }
    float* od = o + h * GV + col;   // the next output row's column, the first at row 0
    if (T > 1) put(1);
    if (T > 2) fetch(2);
    __syncwarp();
#if FNX_GDP_UNROLL == 2
#pragma unroll 2
#endif
    for (int t = 1; t < T; ++t) {
        const int cur = t & 1;
        if (t + 1 < T) put(cur ^ 1);       // row t + 1, fetched an iteration ago
        if (t + 2 < T) fetch(t + 2);
        const float* p = reinterpret_cast<const float*>(buf[cur]);
        project(od);
        od += (size_t) g * GV;
        const float gate = p[GDP_HCH];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] *= gate;
#pragma unroll
        for (int r = 0; r < R; ++r) q[r] = p[part + r * GDP_PF_P];
        steps(p);
        __syncwarp();
    }
    project(od);   // the last row's output
#pragma unroll
    for (int r = 0; r < R; ++r) st[(size_t) r * GV] = s[r];
}

// grid T, g * 64 threads: a head two warps; o * silu(gate), RMS-normed over the head's 64, times the norm, as q8_1
// rows, or (Half, a prompt GEMM's input) as the q8_1 values reconstructed to half (qhalf, as k_nano_joint's reads)
template<bool Half = false>
__global__ void k_gdp_pf_out(const float* __restrict__ o, const float* __restrict__ gin, const float* __restrict__ nw, void* __restrict__ yq,
                             int8_t* __restrict__ tq, float* __restrict__ td, int g, float eps) {
    __shared__ float red[2 * nano::GH];
    const int t = blockIdx.x, i = threadIdx.x, h = i / GV, w = (i >> 5) & 1, lane = i & 31;
    const float y = o[(size_t) t * g * GV + i] * silu__(gin[(size_t) t * gdp_gin(g) + gdp_gate_off(g) + i]);
    const float ss = wsum(y * y);
    if (lane == 0) red[2 * h + w] = ss;
    __syncthreads();
    const float sc = rsqrtf((red[2 * h] + red[2 * h + 1]) / (float) GV + eps);
    if constexpr (Half) {
        static_cast<__half*>(yq)[(size_t) t * g * GV + i] = qhalf(y * sc * nw[i]);
    } else {
        const size_t b = (size_t) t * (g * GV / 32) + h * 2 + w;
        q8_put(y * sc * nw[i], (block_q8_1*) yq + b, tq ? tq + b * 32 : nullptr, td ? td + b : nullptr);
    }
}

// ---------------------------------------------------------------- MQA
// a slot's K | V region: NANO_PP positions of 2 * HD halves (K, then V, 1 KiB a position)
__device__ __forceinline__ size_t nano_kv_at(const int* pt, int slot, int p) {
    const size_t page = pt[p / NANO_PP];
    const size_t cell = slot < NANO_SLOTS ? page * NANO_SLOTS + slot : page * NANO_LOCAL + (slot - NANO_SLOTS);
    return cell * NANO_SLOT + (size_t) (p % NANO_PP) * (2 * HD);
}
// the slot's indexer keys: the same positions' 128 halves each, contiguous after the K | V region
__device__ __forceinline__ size_t nano_kv_key_at(const int* pt, int slot, int p) {
    const size_t page = pt[p / NANO_PP];
    const size_t cell = slot < NANO_SLOTS ? page * NANO_SLOTS + slot : page * NANO_LOCAL + (slot - NANO_SLOTS);
    return cell * NANO_SLOT + NANO_KEYS + (size_t) (p % NANO_PP) * nano::IDX_D;
}

// grid (T, 3): K, V, the indexer key (LayerNorm as llama.cpp's CUDA norm: mean and the mean square in one pass)
__global__ void __launch_bounds__(HD) k_nano_kv(const float* kv, int kvs, __half* pool, int slot, const int* pos0, const int* pt0, LaneRows lr,
                                                const float* kn_w, const float* kn_b, float eps_ln) {
    __shared__ float sh[2][HD / 32];
    const int t = blockIdx.x, which = blockIdx.y, i = threadIdx.x;
    const int p = row_pos(lr, pos0, t);
    const int* pt = lr.pt ? lr.pt[t] : pt0;
    __half* dst = pool + nano_kv_at(pt, slot, p);
    const float* row = kv + (size_t) t * kvs;
    if (which < 2) {
        dst[which * HD + i] = __float2half_rn(row[which * HD + i]);
        return;
    }
    constexpr int D = nano::IDX_D;
    const float x = i < D ? row[2 * HD + i] : 0.f;
    float a = wsum(x), b = wsum(x * x);
    if ((i & 31) == 0) sh[0][i >> 5] = a, sh[1][i >> 5] = b;
    __syncthreads();
    a = 0.f, b = 0.f;
#pragma unroll
    for (int w = 0; w < D / 32; ++w) a += sh[0][w], b += sh[1][w];
    const float mean = a / D, var = b / D - mean * mean, inv = rsqrtf(var + eps_ln);
    if (i < D) (pool + nano_kv_key_at(pt, slot, p))[i] = __float2half_rn((x - mean) * inv * kn_w[i] + kn_b[i]);
}

// Decode attention's query heads share one K/V head (MQA). A block covers a (position split, row) pair with one warp
// per query head, so the split's keys and values pass through shared memory once instead of once per head: the tile
// is fetched from global in 16-byte words by the whole block, then every head reads it from shared memory. Chunks of
// a split are at most 64 positions, so two 32-key tiles cover them, and a warp handles its whole share without a
// cross-warp combine (HEADS: a card's heads, 8 split or 16 with split K/V).
constexpr int NANO_ATTN_TILE = 32;   // positions of a shared K/V tile: the chunk (at most 64) is read in two of them
template <int HEADS>
__global__ void __launch_bounds__(HEADS * 32) k_nano_attn_heads(const float* q, int qs, int nq, const __half* pool, int slot,
                                                                const int* pos0, const int* pt0, LaneRows lr, const int* sel,
                                                                float* part) {
    constexpr int U4 = 2 * HD / 8;   // 16-byte words of one position's K and V
    static_assert(NANO_ATTN_TILE == (nano::IDX_TOP + NANO_ASPLIT - 1) / NANO_ASPLIT / 2, "two tiles cover a split's chunk");
    __shared__ __align__(16) __half kv[NANO_ATTN_TILE][2 * HD];
    const int sp = blockIdx.x, t = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int len = row_pos(lr, pos0, t) + 1;
    const int* ps = sel && len > nano::IDX_TOP ? sel + (size_t) t * nano::IDX_TOP : nullptr;   // the indexer's picks
    const int n = ps ? nano::IDX_TOP : len, chunk = (n + NANO_ASPLIT - 1) / NANO_ASPLIT;
    const int* pt = lr.pt ? lr.pt[t] : pt0;
    const int p0 = sp * chunk, p1 = min(n, p0 + chunk);
    const float* qr = q + (size_t) t * qs + h * HD + lane * 8;
    float qv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qr[j] * 0.0625f;   // 1 / sqrt(HD)
    float m = -INFINITY, l = 0.f, acc[8] = {};
    for (int j0 = p0; j0 < p1; j0 += NANO_ATTN_TILE) {
        const int nk = min(NANO_ATTN_TILE, p1 - j0);
        for (int i = threadIdx.x; i < nk * U4; i += blockDim.x) {
            const int k = i / U4, c = i % U4;
            const size_t at = nano_kv_at(pt, slot, ps ? ps[j0 + k] : j0 + k);
            *reinterpret_cast<uint4*>(&kv[k][c * 8]) = *reinterpret_cast<const uint4*>(pool + at + c * 8);
        }
        __syncthreads();
        for (int k = 0; k < nk; ++k) {
            const uint4 kr = *reinterpret_cast<const uint4*>(&kv[k][lane * 8]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kr);
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(k2[j]);
                d = fmaf(qv[2 * j], f.x, fmaf(qv[2 * j + 1], f.y, d));
            }
            d = wsum(d);
            const float mn = fmaxf(m, d), c = expf(m - mn), e = expf(d - mn);
            const uint4 vr = *reinterpret_cast<const uint4*>(&kv[k][HD + lane * 8]);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vr);
            l = l * c + e;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(v2[j]);
                acc[2 * j] = fmaf(acc[2 * j], c, e * f.x);
                acc[2 * j + 1] = fmaf(acc[2 * j + 1], c, e * f.y);
            }
            m = mn;
        }
        __syncthreads();
    }
    float* out = part + (((size_t) t * nq + h) * NANO_ASPLIT + sp) * (HD + 2);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[lane * 8 + j] = acc[j];
    if (lane == 0) {
        out[HD] = m;
        out[HD + 1] = l;
    }
}

// For short windows a warp computes one output from all three groups. Each
// group follows q8s_gemv's lane assignment and XOR tree, then the ring rounds
// its partial before adding the next one.
template <int C, int T>
__device__ __forceinline__ void mqa_dot(Q8S w, const block_q8_1* x, int row, float (&acc)[T]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = lane * 16; i < C; i += 512) {
        const int4 a = __ldg(reinterpret_cast<const int4*>(w.q + row * C + i));
        const float d = __half2float(__ushort_as_half(__ldg(w.d + (row * C + i) / 32)));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto& b = x[(t * C + i) / 32];
            const int* q = reinterpret_cast<const int*>(b.qs + (i & 16));
            int v = __dp4a(a.x, q[0], 0);
            v = __dp4a(a.y, q[1], v);
            v = __dp4a(a.z, q[2], v);
            v = __dp4a(a.w, q[3], v);
            acc[t] = fmaf(d * __low2float(b.ds), (float) v, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = wsum(acc[t]);
}

template <int T>
__global__ void k_mqa_out(Q8S a, Q8S b, Q8S c, const block_q8_1* x, float* bo, int width, unsigned* err) {
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    constexpr int A = nano::run_lo(nano::NQH, 3, 1) * HD, B = (nano::NQH * HD - A) / 2;
    static_assert(A == 6 * HD && B == 5 * HD);
    float v[3][T] = {};
    mqa_dot<A>(a, x, j, v[0]);
    mqa_dot<B>(b, x + A / 32 * T, j, v[1]);
    mqa_dot<B>(c, x + (A + B) / 32 * T, j, v[2]);
    if ((threadIdx.x & 31) == 0) {
        const int nt = (width + 2) / 3;
        const int first = (j / 3 >= nt / 3) + (j / 3 >= 2 * nt / 3);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sum = 0;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i = (first + k) % 3;
                sum += i == 0 ? v[0][t] : i == 1 ? v[1][t] : v[2][t];
                if (!(fabsf(sum) <= RING_MAX)) atomicOr(err, 2u);
                sum = __half2float(__float2half_rn(sum));
            }
            bo[t * NANO_BO + j] = sum;
        }
    }
}

// Two cards exchange every partial in one hop, so each column's sum starts
// with the other card's output slice and ends with the owner's.
template <int T>
__global__ void k_mqa_out2(Q8S a, Q8S b, const block_q8_1* x, float* bo, int card, unsigned* err) {
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    constexpr int A = nano::run_lo(nano::NQH, 2, 1) * HD;
    static_assert(nano::run_lo(nano::NQH, 2, 1) == nano::NQH / 2 && nano::run_lo(nano::NQH, 2, 2) == nano::NQH);
    float v[2][T] = {};
    mqa_dot<A>(a, x, j, v[0]);
    mqa_dot<A>(b, x + A / 32 * T, j, v[1]);
    if ((threadIdx.x & 31) == 0) {
        const int first = 1 - card;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sum = 0;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                sum += v[(first + k) % 2][t];
                if (!(fabsf(sum) <= RING_MAX)) atomicOr(err, 2u);
                sum = __half2float(__float2half_rn(sum));
            }
            bo[t * NANO_BO + j] = sum;
        }
    }
}

// Pack each output projection's rows together. The GEMMs keep their
// original column ranges even when the attention tiles cut across them.
__device__ __forceinline__ int att_head(int t, int h, int T, int nq) {
    if (nq != nano::NQH) return t * nq + h;
    constexpr int a = nano::run_lo(nano::NQH, NCARD, 1), b = nano::run_lo(nano::NQH, NCARD, 2);
    const int start = h < a ? 0 : h < b ? a : b;
    const int end = h < a ? a : h < b ? b : nano::NQH;
    return start * T + t * (end - start) + h - start;
}

// Q8: each warp of HD = 256 threads is one 32-value q8_1 block of its head, written straight from the merge.
template<bool Q8>
__global__ void __launch_bounds__(HD) k_nano_merge(const float* part, int nq, float* att, block_q8_1* attq) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* ps = part + ((size_t) t * nq + h) * NANO_ASPLIT * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < NANO_ASPLIT; ++s) M = fmaxf(M, ps[(size_t) s * (HD + 2) + HD]);
    float a = 0.f, L = 0.f;
    for (int s = 0; s < NANO_ASPLIT; ++s) {
        const float* p = ps + (size_t) s * (HD + 2);
        if (p[HD] == -INFINITY) continue;
        const float e = expf(p[HD] - M);
        a = fmaf(p[d], e, a);
        L = fmaf(p[HD + 1], e, L);
    }
    const float y = a / L;
    if constexpr (Q8) {
        const int lane = d & 31;
        const float amax = wmax(fabsf(y)), sum = wsum(y);
        const float scale = amax / 127.0f;
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(y / scale);
        block_q8_1& o = attq[(size_t) att_head(t, h, gridDim.x, nq) * (HD / 32) + (d >> 5)];
        o.qs[lane] = qv;
        if (lane == 0) o.ds = make_half2(__float2half(scale), __float2half(sum));
    } else {
        att[att_head(t, h, gridDim.x, nq) * HD + d] = y;
    }
}

#ifndef FNX_COMPACT_ATTN
#define FNX_COMPACT_ATTN 0
#endif
constexpr bool APF_COMPACT = FNX_COMPACT_ATTN != 0;
constexpr int APF_KEYS = 64;   // a prompt row's positions a tile
constexpr int APF_HEADS = 8;   // the tensor cores' rows: a card's query heads, padded
// shared memory's rows padded past a multiple of 128 bytes (fragment loads without bank conflicts): Q, the K/V tile and
// O (APF_LD), S (APF_SLD), P (APF_PLD); regions in that order
constexpr int APF_LD = HD + 8, APF_SLD = APF_KEYS + 4, APF_PLD = APF_COMPACT ? 2 * APF_SLD : APF_KEYS + 8;
template<int Heads> struct AttentionTile {
    static_assert(Heads == 8 || Heads == 16);
    static constexpr int threads = Heads * 32;
    static constexpr size_t kv = Heads * APF_LD * 2, scores = kv + APF_KEYS * APF_LD * 2,
                            end = scores + Heads * APF_SLD * 4, prob = APF_COMPACT ? scores : end,
                            output = APF_COMPACT ? end : prob + Heads * APF_PLD * 2,
                            bytes = output + Heads * APF_LD * 4;
    static_assert(kv % 32 == 0 && scores % 32 == 0 && prob % 32 == 0 && output % 32 == 0);
};

// Each group of eight heads uses the original m8n32k16 fragments and softmax order.
// With two groups the same K and V loads feed both. V is fetched before the score
// products so its global reads overlap the QK^T block, not only the softmax.
template<int Heads>
__global__ void __launch_bounds__(Heads * 32, APF_COMPACT && Heads == 8 ? 2 : 1)
k_nano_attn_pf(const float* q, int qs, int nq, const __half* pool, int slot, const int* pos0,
               const int* pt, const int* sel, float* att, int ats, __half* packed) {
    using namespace nvcuda;
    using Tile = AttentionTile<Heads>;
    constexpr int APF_THREADS = Tile::threads, APF_V = APF_KEYS * HD / 8 / APF_THREADS;
    static_assert(HD == 256 && APF_KEYS == 64);
    extern __shared__ __align__(32) unsigned char apf_smem[];
    __half* qh = reinterpret_cast<__half*>(apf_smem);
    __half* kv = reinterpret_cast<__half*>(apf_smem + Tile::kv);   // a tile's K, then its V
    float* s = reinterpret_cast<float*>(apf_smem + Tile::scores);
    __half* ph = reinterpret_cast<__half*>(apf_smem + Tile::prob);
    float* o = reinterpret_cast<float*>(apf_smem + Tile::output);
    __shared__ float mh[Heads], lh[Heads];
    // Sharing S with P and keeping one position tile brings two blocks under 96 KiB on V100.
    __shared__ int kpos[APF_COMPACT ? 1 : 2][APF_KEYS];
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int len = *pos0 + t + 1;
    const int* ps = sel && len > nano::IDX_TOP ? sel + (size_t) t * nano::IDX_TOP : nullptr;
    const int n = ps ? nano::IDX_TOP : len;
    for (int i = tid; i < Heads * HD; i += APF_THREADS) {
        const int h = i / HD, d = i % HD;
        qh[h * APF_LD + d] = __float2half_rn(h < nq ? q[(size_t) t * qs + i] * 0.0625f : 0.f);   // 1 / sqrt(HD)
        o[h * APF_LD + d] = 0.f;
    }
    if (tid < Heads) mh[tid] = -INFINITY, lh[tid] = 0.f;
    auto positions = [&](int k0, int* kp) {   // a tile's positions; past the row's, -1
        if (tid < APF_KEYS) kp[tid] = k0 + tid < n ? (ps ? ps[k0 + tid] : k0 + tid) : -1;
    };
    auto fetch = [&](const int* kp, int off, uint4* r) {   // K (off 0) or V (off HD) of the tile into registers; -1: zeros
#pragma unroll
        for (int u = 0; u < APF_V; ++u) {
            const int i = tid + u * APF_THREADS, k = i / (HD / 8), c = i % (HD / 8);
            r[u] = kp[k] >= 0 ? *reinterpret_cast<const uint4*>(pool + nano_kv_at(pt, slot, kp[k]) + off + c * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto put = [&](const uint4* r) {
#pragma unroll
        for (int u = 0; u < APF_V; ++u) {
            const int i = tid + u * APF_THREADS, k = i / (HD / 8), c = i % (HD / 8);
            *reinterpret_cast<uint4*>(kv + k * APF_LD + c * 8) = r[u];
        }
    };
    uint4 kr[APF_V], vr[APF_V];
    positions(0, kpos[0]);
    __syncthreads();
    fetch(kpos[0], 0, kr);
    for (int k0 = 0, cur = 0; k0 < n; k0 += APF_KEYS, cur ^= 1) {
        const int nk = min(APF_KEYS, n - k0);
        put(kr);
        if (!APF_COMPACT && k0 + APF_KEYS < n) positions(k0 + APF_KEYS, kpos[cur ^ 1]);
        __syncthreads();
        fetch(kpos[APF_COMPACT ? 0 : cur], HD, vr);
        if (warp < Heads / 4) {
            const int head = (warp / 2) * 8, key = (warp % 2) * 32;
            wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> b;
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> c;
            wmma::fill_fragment(c, 0.f);
#pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
                wmma::load_matrix_sync(a, qh + head * APF_LD + kk, APF_LD);
                wmma::load_matrix_sync(b, kv + key * APF_LD + kk, APF_LD);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(s + head * APF_SLD + key, c, APF_SLD, wmma::mem_row_major);
        }
        __syncthreads();
        // Every warp's V fetch read kpos before the barrier, so the next tile's positions can be staged now; the
        // compact path reuses its single kpos row and needs no extra barrier for it.
        if (APF_COMPACT && k0 + APF_KEYS < n) positions(k0 + APF_KEYS, kpos[0]);
        {   // warp h the head h, a lane 2 keys
            const int h = warp;
            const float v0 = 2 * lane < nk ? s[h * APF_SLD + 2 * lane] : -INFINITY;
            const float v1 = 2 * lane + 1 < nk ? s[h * APF_SLD + 2 * lane + 1] : -INFINITY;
            float mx = fmaxf(v0, v1);
#pragma unroll
            for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mo = mh[h], mn = fmaxf(mo, mx);
            const float e0 = 2 * lane < nk ? expf(v0 - mn) : 0.f, e1 = 2 * lane + 1 < nk ? expf(v1 - mn) : 0.f;
            if constexpr (APF_COMPACT) __syncwarp();   // all lanes done reading this head's scores
            reinterpret_cast<__half2*>(ph + h * APF_PLD)[lane] = __floats2half2_rn(e0, e1);
            float sum = e0 + e1;
#pragma unroll
            for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            const float c = expf(mo - mn);
            for (int d = lane; d < HD; d += 32) o[h * APF_LD + d] *= c;   // this warp's head's row of O
            if (lane == 0) {
                lh[h] = lh[h] * c + sum;
                mh[h] = mn;
            }
        }
        put(vr);
        __syncthreads();
        if (k0 + APF_KEYS < n) fetch(kpos[APF_COMPACT ? 0 : cur ^ 1], 0, kr);
        {   // O += P V, one warp per 32 columns of each head group
            wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::row_major> b;
            wmma::fragment<wmma::accumulator, 8, 32, 16, float> c;
            const int head = (warp / 8) * 8, col = (warp % 8) * 32;
            wmma::load_matrix_sync(c, o + head * APF_LD + col, APF_LD, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < APF_KEYS; kk += 16) {
                wmma::load_matrix_sync(a, ph + head * APF_PLD + kk, APF_PLD);
                wmma::load_matrix_sync(b, kv + kk * APF_LD + col, APF_LD);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(o + head * APF_LD + col, c, APF_LD, wmma::mem_row_major);
        }
        __syncthreads();
    }
    for (int i = tid; i < nq * HD; i += APF_THREADS) {
        const float y = o[i / HD * APF_LD + i % HD] / lh[i / HD];
        if constexpr (Heads == 16) {
            // Each warp quantizes one aligned block for its output projection.
            constexpr int g0 = nano::run_lo(nano::NQH, NCARD, 1) * HD, g1 = nano::run_lo(nano::NQH, NCARD, 2) * HD;
            const int lo = i < g0 ? 0 : i < g1 ? g0 : g1;
            const int width = i < g0 ? g0 : i < g1 ? g1 - g0 : nano::NQH * HD - g1;
            if (packed) packed[lo * gridDim.x + t * width + i - lo] = qhalf(y);
            else att[att_head(t, i / HD, gridDim.x, nq) * HD + i % HD] = y;
        } else {
            att[(size_t) t * ats + i] = y;
        }
    }
}

// ---------------------------------------------------------------- the indexer
// LayerNorm as llama.cpp's CUDA norm_f32 (the sum and the sum of squares in one pass), then * w + b, quantized into
// q8_1 rows as quantize_q8_1 writes them: a block a row, a warp a 32-value block
__global__ void __launch_bounds__(1024) k_nano_ln_q8(const float* x, const float* w, const float* b, block_q8_1* q, int n, float eps) {
    __shared__ float sh[2][32];
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) t * n;
    float a = 0.f, s = 0.f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = xr[i];
        a += v;
        s += v * v;
    }
    a = wsum(a), s = wsum(s);
    if (lane == 0) sh[0][warp] = a, sh[1][warp] = s;
    __syncthreads();
    a = lane < (int) (blockDim.x >> 5) ? sh[0][lane] : 0.f;
    s = lane < (int) (blockDim.x >> 5) ? sh[1][lane] : 0.f;
    a = wsum(a), s = wsum(s);
    const float mean = a / n, var = s / n - mean * mean, inv = rsqrtf(var + eps);
    const int nb = n / 32, nw = blockDim.x >> 5;
    for (int blk = warp; blk < nb; blk += nw) {
        const int i = blk * 32 + lane;
        const float yi = (xr[i] - mean) * inv * w[i] + b[i];
        const float amax = wmax(fabsf(yi)), sum = wsum(yi);
        const float d = amax / 127.0f;
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(yi / d);
        block_q8_1& o = q[(size_t) t * nb + blk];
        o.qs[lane] = qv;
        if (lane == 0) o.ds = make_half2(__float2half(d), __float2half(sum));
    }
}

constexpr int IDX_SCORE_BLOCKS = 160;   // blocks over a row's positions, a thread a position

// One position's key against the block's N rows. The key is converted from f16 once for every row and head (the dot's
// arithmetic order is the same as scoring each row on its own). QB key vectors are fetched together to keep the loads
// in flight.
template <int N>
__device__ __forceinline__ void idx_score_at(const uint4* kp, const float2* q2, const float* ws, const int* lens, int nt, int p, int t0, float* scores,
                                             int smax) {
    constexpr int H = nano::IDX_H, D = nano::IDX_D;
    constexpr int QB = N <= 4 ? 4 : 1, NQ = D / 8 / QB;
    float d[N][H] = {};
    for (int qb = 0; qb < NQ; ++qb) {
        uint4 kv[QB];
#pragma unroll
        for (int u = 0; u < QB; ++u) kv[u] = kp[qb * QB + u];
#pragma unroll
        for (int u = 0; u < QB; ++u) {
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv[u]);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float2 f = __half22float2(k2[jj]);
                const int j = (qb * QB + u) * 4 + jj;
#pragma unroll
                for (int r = 0; r < N; ++r) {
                    if constexpr (N > 2)
                        if (r >= nt) continue;
#pragma unroll
                    for (int h = 0; h < H; ++h) {
                        const float2 qv = q2[(r * H + h) * (D / 2) + j];
                        d[r][h] = fmaf(qv.x, f.x, fmaf(qv.y, f.y, d[r][h]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < N; ++r) {
        if constexpr (N > 2)
            if (r >= nt) continue;
        if (lens[r] <= nano::IDX_TOP || p >= lens[r]) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < H; ++h) sc += fmaxf(d[r][h], 0.f) * ws[r * H + h];
        scores[(size_t) (t0 + r) * smax + p] = sc;
    }
}

// score[t][p] = Σ_h relu(iq_h · key_p) iw_h / sqrt(512) for the positions p of the rows that see more than IDX_TOP
// (others skip). A thread a position, its key read once for up to R rows of one page table: all T when they share one
// page table (one sequence's window), else groups of up to R adjacent rows of the same lane.
template <bool Lane, int R>
__global__ void __launch_bounds__(256) k_nano_idx_score(const float* iq, const float* iw, const __half* pool, int slot, const int* pos0,
                                                        const int* pt0, LaneRows lr, float* scores, int smax, int T) {
    constexpr int H = nano::IDX_H, D = nano::IDX_D;
    __shared__ __align__(16) float qs[R][H * D];
    __shared__ float ws[R][H];
    __shared__ int lens[R];
    const int t0 = Lane ? blockIdx.y : blockIdx.y * R;
    int nt;
    if constexpr (Lane) {
        // Draft lengths vary inside a captured graph. Group adjacent rows by their live page table pointers, starting
        // groups at the run's first row and then every R rows.
        int begin = t0;
        while (begin && lr.pt[begin - 1] == lr.pt[t0]) --begin;
        if ((t0 - begin) % R) return;
        nt = 0;
        while (t0 + nt < T && nt < R && lr.pt[t0 + nt] == lr.pt[t0]) ++nt;
    } else
        nt = min(R, T - t0);
    int lmax = 0;
    for (int r = 0; r < nt; ++r) {
        const int len = row_pos(lr, pos0, t0 + r) + 1;
        if (len > nano::IDX_TOP) lmax = max(lmax, len);
    }
    if (lmax == 0 || blockIdx.x * blockDim.x >= lmax) return;
    for (int i = threadIdx.x; i < nt * H * D; i += blockDim.x) qs[i / (H * D)][i % (H * D)] = iq[(size_t) t0 * H * D + i];
    for (int i = threadIdx.x; i < nt * H; i += blockDim.x)
        ws[i / H][i % H] = iw[(size_t) t0 * H + i] * (1.0f / sqrtf((float) (H * D)));   // as llama.cpp scales them
    if (threadIdx.x < nt) lens[threadIdx.x] = row_pos(lr, pos0, t0 + threadIdx.x) + 1;
    __syncthreads();
    const int* pt = Lane ? lr.pt[t0] : pt0;
    const float2* q2 = reinterpret_cast<const float2*>(qs);
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < lmax; p += gridDim.x * blockDim.x) {
        const uint4* kp = reinterpret_cast<const uint4*>(pool + nano_kv_key_at(pt, slot, p));
        if (nt == 1) idx_score_at<1>(kp, q2, &ws[0][0], lens, nt, p, t0, scores, smax);
        else if (nt == 2) idx_score_at<2>(kp, q2, &ws[0][0], lens, nt, p, t0, scores, smax);
        else if constexpr (R > 2) idx_score_at<R>(kp, q2, &ws[0][0], lens, nt, p, t0, scores, smax);
    }
}

constexpr int ISC_POS = 64, ISC_WARPS = 16, ISC_ROWS = ISC_WARPS * 16 / nano::IDX_H;   // a prompt score block
constexpr int ISC_KLD = nano::IDX_D + 8;   // the key tile's rows padded: fragment loads without bank conflicts
constexpr size_t ISC_SMEM = (size_t) ISC_POS * ISC_KLD * sizeof(__half) + (size_t) ISC_WARPS * 16 * ISC_POS * sizeof(float);

// the scores of a prompt chunk's rows (at *pos0 + t, one page table) on the tensor cores (wmma m16n16k16, f16 in, f32
// sums): a block ISC_ROWS rows, a warp 4 of them, their IDX_H heads as 16 query columns held in registers, against
// tiles of ISC_POS positions' keys in shared memory; then Σ_h relu(·) iw_h / sqrt(512) as k_nano_idx_score. Dynamic
// shared memory: the key tile, then each warp's sums [16 columns][ISC_POS] (the query heads staged there first)
__global__ void __launch_bounds__(ISC_WARPS * 32, 1) k_nano_idx_score_pf(const float* iq, const float* iw, const __half* pool, int slot,
                                                                         const int* pos0, const int* pt, float* scores, int smax, int T) {
    using namespace nvcuda;
    constexpr int H = nano::IDX_H, D = nano::IDX_D, RW = 16 / H;   // rows a warp
    extern __shared__ __align__(32) unsigned char isc_smem[];
    __half* kh = reinterpret_cast<__half*>(isc_smem);
    float* cs = reinterpret_cast<float*>(isc_smem + (size_t) ISC_POS * ISC_KLD * sizeof(__half));
    __shared__ float ws[ISC_ROWS * H];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r0 = blockIdx.y * ISC_ROWS, nr = min(ISC_ROWS, T - r0);
    const int first = *pos0 + r0, lmax = first + nr;
    if (lmax <= nano::IDX_TOP) return;
    {   // the query heads as f16 [column][D], staged over the sums' space, then each warp's into its fragments
        __half* qs = reinterpret_cast<__half*>(cs);
        static_assert((size_t) ISC_ROWS * H * D * sizeof(__half) <= (size_t) ISC_WARPS * 16 * ISC_POS * sizeof(float), "the staging fits");
        for (int i = tid; i < ISC_ROWS * H * D; i += blockDim.x) qs[i] = __float2half_rn(i / (H * D) < nr ? iq[(size_t) r0 * H * D + i] : 0.f);
        for (int i = tid; i < ISC_ROWS * H; i += blockDim.x) ws[i] = i / H < nr ? iw[(size_t) r0 * H + i] * (1.0f / sqrtf((float) (H * D))) : 0.f;
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[D / 16];
#pragma unroll
    for (int k = 0; k < D / 16; ++k) wmma::load_matrix_sync(b[k], reinterpret_cast<const __half*>(cs) + warp * 16 * D + k * 16, D);
    float* cw = cs + (size_t) warp * 16 * ISC_POS;   // this warp's sums, [column][position]
    for (int p0 = blockIdx.x * ISC_POS; p0 < lmax; p0 += gridDim.x * ISC_POS) {
        __syncthreads();   // every warp past the last tile's keys (and the staging)
        for (int i = tid; i < ISC_POS * D / 8; i += blockDim.x) {
            const int k = i / (D / 8), c = i % (D / 8), p = p0 + k;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (p < lmax) v = *reinterpret_cast<const uint4*>(pool + nano_kv_key_at(pt, slot, p) + c * 8);
            *reinterpret_cast<uint4*>(kh + k * ISC_KLD + c * 8) = v;
        }
        __syncthreads();
        if (warp * RW < nr) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
#pragma unroll
            for (int m = 0; m < ISC_POS / 16; ++m) {
                wmma::fill_fragment(acc, 0.f);
#pragma unroll
                for (int k = 0; k < D / 16; ++k) {
                    wmma::load_matrix_sync(a, kh + m * 16 * ISC_KLD + k * 16, ISC_KLD);
                    wmma::mma_sync(acc, a, b[k], acc);
                }
                wmma::store_matrix_sync(cw + m * 16, acc, ISC_POS, wmma::mem_col_major);
            }
            __syncwarp();
            for (int i = lane; i < RW * ISC_POS; i += 32) {
                const int k = i % ISC_POS, rl = i / ISC_POS, r = warp * RW + rl, p = p0 + k, len = first + r + 1;
                if (r >= nr || len <= nano::IDX_TOP || p >= len) continue;
                float sc = 0.f;
#pragma unroll
                for (int h = 0; h < H; ++h) sc += fmaxf(cw[(rl * H + h) * ISC_POS + k], 0.f) * ws[r * H + h];
                scores[(size_t) (r0 + r) * smax + p] = sc;
            }
            __syncwarp();
        }
    }
}

// a float's bits as an unsigned that orders as the float does
__device__ __forceinline__ unsigned idx_key(float f) {
    const unsigned u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// a block-wide exclusive scan of one flag a thread (1024 threads): the thread's rank among the set flags, and their count
__device__ __forceinline__ int idx_rank(bool f, int* wsum_sh, int& total) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned bal = __ballot_sync(0xffffffffu, f);
    if (lane == 0) wsum_sh[warp] = __popc(bal);
    __syncthreads();
    if (warp == 0) {
        const int v = wsum_sh[lane];
        int inc = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += u;
        }
        wsum_sh[32 + lane] = inc - v;
        if (lane == 31) wsum_sh[64] = inc;
    }
    __syncthreads();
    const int r = wsum_sh[32 + warp] + __popc(bal & ((1u << lane) - 1u));
    total = wsum_sh[64];
    __syncthreads();
    return r;
}

// Each stripe covers a contiguous interval. Count high digits independently,
// then keep the complete bin containing the last winner, including every tie.
// The compacted row is in position order, so the normal radix selector can
// resolve its low bits and ties exactly. A crowded bin takes the full path.
// cdf[id][bin] counts all positions in stripe id with a digit at
// least as high as bin. Bin zero is the highest (complemented key).
struct IndexStripe {
    static constexpr int Parts = 16, Bins = 2048, Limit = 8192, Min = NANO_IDX_STRIPE_MIN;
    int cdf[Parts][Bins], count;
    float score[Limit];
    int pos[Limit];
};
// The split attention partials are dead until selection finishes.
static_assert(sizeof(IndexStripe) <= nano::NQH * NANO_ASPLIT * (HD + 2) * sizeof(float));
static_assert((size_t) MAXT * sizeof(IndexStripe) <= (size_t) MAXT * NANO_NQ_MAX * NANO_ASPLIT * (HD + 2) * sizeof(float));

__global__ void k_index_hist(const float* scores, int stride, const int* pos0, LaneRows lr, IndexStripe* work) {
    constexpr int B = IndexStripe::Bins;
    const int t = blockIdx.y, id = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int len = row_pos(lr, pos0, t) + 1;
    if (len < IndexStripe::Min) return;
    const int chunk = (len + IndexStripe::Parts - 1) / IndexStripe::Parts;
    __shared__ int hist[B], sums[16];
    for (int i = tid; i < B; i += 512) hist[i] = 0;
    __syncthreads();
    const float* s = scores + (size_t) t * stride;
    const int end = min(len, (id + 1) * chunk);
    for (int i = id * chunk + tid; i < end; i += 512) {
        const int bin = (int) (~idx_key(s[i]) >> 21);
        const unsigned peers = __match_any_sync(__activemask(), bin);
        if (lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
    }
    __syncthreads();
    int subtotal = 0, prefix[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) prefix[j] = subtotal += hist[4 * tid + j];
    int inc = subtotal;
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
        int v = __shfl_up_sync(0xffffffffu, inc, k);
        if (lane >= k) inc += v;
    }
    if (lane == 31) sums[warp] = inc;
    __syncthreads();
    if (!warp) {
        int x = lane < 16 ? sums[lane] : 0;
#pragma unroll
        for (int k = 1; k < 16; k *= 2) {
            int v = __shfl_up_sync(0xffffffffu, x, k);
            if (lane >= k) x += v;
        }
        if (lane < 16) sums[lane] = x;
    }
    __syncthreads();
    const int before = inc - subtotal + (warp ? sums[warp - 1] : 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) work[t].cdf[id][4 * tid + j] = before + prefix[j];
}

// Every block finds the threshold bin from the stripe histograms (the histogram kernel ran before): its warp's
// lanes 0..15 hold the stripes (both half-warps, so the shuffles stay in step). Then it compacts its stripe.
__global__ void k_index_pack(const float* scores, int stride, const int* pos0, LaneRows lr, IndexStripe* work) {
    constexpr int B = IndexStripe::Bins, P = IndexStripe::Parts;
    const int t = blockIdx.y, id = blockIdx.x, tid = threadIdx.x;
    const int len = row_pos(lr, pos0, t) + 1;
    if (len < IndexStripe::Min) return;
    auto& r = work[t];
    __shared__ int s_cnt, s_off;
    __shared__ unsigned s_thr;
    if (tid < 32) {
        const int lane = tid & 15;
        int lo = 0, hi = B - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            int n = r.cdf[lane][mid];
#pragma unroll
            for (int k = 8; k; k >>= 1) n += __shfl_xor_sync(0xffffffffu, n, k, 16);
            if (n < nano::IDX_TOP) lo = mid + 1;
            else hi = mid;
        }
        const int v = r.cdf[lane][lo];
        int inc = v;
#pragma unroll
        for (int k = 1; k < 16; k *= 2) {
            const int x = __shfl_up_sync(0xffffffffu, inc, k, 16);
            if (lane >= k) inc += x;
        }
        if (tid == 15) s_cnt = inc, s_thr = (unsigned) (B - 1 - lo) << 21;
        if (tid == id) s_off = inc - v;
    }
    __syncthreads();
    if (tid == 0 && id == 0) r.count = s_cnt;
    if (s_cnt > IndexStripe::Limit) return;
    const int chunk = (len + P - 1) / P;
    const int end = min(len, (id + 1) * chunk);
    const float* s = scores + (size_t) t * stride;
    int out = s_off;
    __shared__ int ws[65];
    for (int i = id * chunk; i < end; i += 1024) {
        int p = i + threadIdx.x, total;
        float x = p < end ? s[p] : 0.f;
        bool keep = p < end && idx_key(x) >= s_thr;
        int k = out + idx_rank(keep, ws, total);
        if (keep) r.score[k] = x, r.pos[k] = p;
        out += total;
    }
}

// a row's IDX_TOP highest scores (a radix select on the keys: digits of 12, 12 and 8 bits, the first already past the
// sign and exponent; each histogram's adds aggregated over a warp's equal digits), their positions into sel in position
// order; ties at the threshold go to the lowest positions
template <bool Cut, bool Wide = false, bool Pack = false>
__global__ void __launch_bounds__(1024) k_nano_idx_top(const float* scores, int smax, const int* pos0, LaneRows lr, int* sel, const IndexStripe* work = nullptr) {
    constexpr int NB = 4096;   // bins of the widest digit
    __shared__ int hist[NB];
    __shared__ int ws[65];
    __shared__ unsigned s_prefix;
    __shared__ int s_want;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int len = row_pos(lr, pos0, t) + 1;
    if (len <= nano::IDX_TOP) return;
    const float* s = scores + (size_t) t * smax;
    const int* positions = nullptr;
    if constexpr (Pack) {
        if (len >= IndexStripe::Min && work[t].count <= IndexStripe::Limit) {
            len = work[t].count;
            positions = work[t].pos;
            s = work[t].score;
        }
    }
    unsigned prefix = 0, mask = 0;
    int want = nano::IDX_TOP;   // how many of the keys under the prefix are still to take
    for (int d = 0; d < 3; ++d) {
        const int bits = d < 2 ? 12 : 8, shift = d == 0 ? 20 : d == 1 ? 8 : 0, nb = 1 << bits;
        for (int i = tid; i < nb; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int base = 0; base < len; base += blockDim.x) {   // every lane of a warp in each round
            const int p = base + tid;
            const unsigned k = p < len ? idx_key(s[p]) : 0u;
            const bool in = p < len && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & (unsigned) (nb - 1) : 0xffffffffu;
            if constexpr (Wide)
                if (d && !__any_sync(0xffffffffu, in)) continue;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
        }
        __syncthreads();
        // the bin where the count from the top reaches want: a thread c bins (highest first), a block scan of their sums
        const int c = nb >= (int) blockDim.x ? nb / (int) blockDim.x : 1, act = nb / c;
        int mine = 0;
        if (tid < act)
            for (int j = 0; j < c; ++j) mine += hist[nb - 1 - (tid * c + j)];
        int inc = mine;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += u;
        }
        if (lane == 31) ws[warp] = inc;
        __syncthreads();
        if (warp == 0) {
            const int v = ws[lane];
            int wi = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, wi, o);
                if (lane >= o) wi += u;
            }
            ws[32 + lane] = wi - v;
        }
        __syncthreads();
        const int before = ws[32 + warp] + inc - mine;   // the counts of the higher threads' bins
        if (tid < act && before < want && before + mine >= want) {
            int acc = before;
            for (int j = 0; j < c; ++j) {
                const int bin = nb - 1 - (tid * c + j);
                if (acc + hist[bin] >= want) {
                    s_prefix = prefix | (unsigned) bin << shift;
                    // A complete bin fixes the selected set. Its prefix with zero
                    // low bits is an inclusive lower bound, even before digit three.
                    s_want = Cut && acc + hist[bin] == want ? -1 : want - acc;
                    break;
                }
                acc += hist[bin];
            }
        }
        __syncthreads();
        prefix = s_prefix, want = s_want;
        if (Cut && want < 0) break;
        mask |= (unsigned) (nb - 1) << shift;
        __syncthreads();
    }
    // A partial bin needs the first want ties in position order.
    int out = 0, ties = 0;
    int* dst = sel + (size_t) t * nano::IDX_TOP;
    if constexpr (Wide) {
        // Count strict winners and ties in one scan. The low 16 bits cannot
        // carry within an 8192-position tile. Keep both running totals as ints.
        constexpr int N = 8;
        for (int base = 0; base < len; base += 1024 * N) {
            const int first = base + warp * (32 * N) + lane;
            unsigned winners[N], equal[N], sum = 0;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int p = first + j * 32;
                const unsigned k = p < len ? idx_key(s[p]) : 0u;
                winners[j] = __ballot_sync(0xffffffffu, p < len && (want < 0 ? k >= prefix : k > prefix));
                equal[j] = __ballot_sync(0xffffffffu, p < len && want >= 0 && k == prefix);
                sum += __popc(winners[j]) + (__popc(equal[j]) << 16);
            }
            if (!lane) ws[warp] = sum;
            __syncthreads();
            if (!warp) {
                unsigned inc = ws[lane];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const unsigned u = __shfl_up_sync(0xffffffffu, inc, o);
                    if (lane >= o) inc += u;
                }
                ws[32 + lane] = inc - ws[lane];
                if (lane == 31) ws[64] = inc;
            }
            __syncthreads();
            unsigned before = ws[32 + warp];
            const unsigned total = ws[64], bit = 1u << lane;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const int gt = out + (before & 65535) + __popc(winners[j] & (bit - 1));
                const int eq = ties + (before >> 16) + __popc(equal[j] & (bit - 1));
                if ((winners[j] & bit) || ((equal[j] & bit) && eq < want))
                    dst[gt + min(eq, max(want, 0))] = positions ? positions[first + j * 32] : first + j * 32;
                before += __popc(winners[j]) + (__popc(equal[j]) << 16);
            }
            out += total & 65535;
            ties += total >> 16;
            __syncthreads();
        }
    } else for (int base = 0; base < len; base += blockDim.x) {
        const int p = base + tid;
        const unsigned k = p < len ? idx_key(s[p]) : 0u;
        int n_eq = 0, n_take = 0;
        bool take;
        if (Cut && want < 0) {
            take = p < len && k >= prefix;
        } else {
            const bool eq = p < len && k == prefix;
            const int er = idx_rank(eq, ws, n_eq);
            take = p < len && (k > prefix || (eq && ties + er < want));
        }
        const int tr = idx_rank(take, ws, n_take);
        if (take) dst[out + tr] = p;
        out += n_take, ties += n_eq;
    }
}

// ---------------------------------------------------------------- the router
// a block a row, a thread an expert: the top TOPK by score + bias, the lower index first on a tie
__global__ void __launch_bounds__(NEXP) k_nano_route(const float* lg, int ls, const float* bias, float scale, int* topi, float* topw) {
    __shared__ float bv[NEXP / 32];
    __shared__ int bi[NEXP / 32];
    __shared__ int win[TOPK];
    __shared__ float pw[TOPK];
    const int t = blockIdx.x, e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const float p = sigmoid_(lg[(size_t) t * ls + e]);
    float sel = p + bias[e];
    for (int k = 0; k < TOPK; ++k) {
        float v = sel;
        int i = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
        }
        if (lane == 0) bv[warp] = v, bi[warp] = i;
        __syncthreads();
        if (e == 0) {
            float V = bv[0];
            int I = bi[0];
            for (int w = 1; w < NEXP / 32; ++w)
                if (bv[w] > V || (bv[w] == V && bi[w] < I)) V = bv[w], I = bi[w];
            win[k] = I;
        }
        __syncthreads();
        if (e == win[k]) {
            pw[k] = p;
            sel = -INFINITY;
        }
        __syncthreads();
    }
    if (e == 0) {
        float sum = 0.f;
        for (int k = 0; k < TOPK; ++k) sum += pw[k];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < TOPK; ++k) {
            topi[t * TOPK + k] = win[k];
            topw[t * TOPK + k] = pw[k] / sum * scale;
        }
    }
}

// ---------------------------------------------------------------- MXFP4 experts
#ifdef FNX_NANO_MX_WORDS
// the integer dot of a block's four payload words (the band layout's aligned 16 bytes) and its
// e8m0 exponent against one q8_1 block, scaled as llama.cpp's vec_dot_mxfp4_q8_1 scales it
__device__ __forceinline__ float mx_words_dot(const uint4& v, unsigned e, const block_q8_1* y) {
    const int* q8 = (const int*) y->qs;
    int sumi = 0;
    const unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned q = words[l];
        const unsigned select = 0x32103210 | ((q & 0x88888888u) >> 1);
        // Select signed e2m1 magnitudes in nibble order. Interleave the activation halves
        // to match. Only the order of terms inside the exact integer dot product changes.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned z = q >> (16 * i);
            const unsigned pos = __byte_perm(0x03020100, 0x0c080604, z);
            const unsigned neg = __byte_perm(0xfdfeff00, 0xf4f8fafc, z);
            const int vi = (int) __byte_perm(pos, neg, select >> (16 * i));
            const int a = (int) __byte_perm(q8[l], q8[l + 4], i ? 0x7362 : 0x5140);
            sumi = ggml_cuda_dp4a(vi, a, sumi);
        }
    }
    return ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(y->ds) * (float) sumi;
}
#endif
// one MXFP4 block against one q8_1 block: the integer sum, scaled as llama.cpp's vec_dot_mxfp4_q8_1 scales it
__device__ __forceinline__ float mx_dot(const uint8_t* base, int row, int block, int nb, const block_q8_1* y) {
#ifndef FNX_MX_BAND
    const auto* w = reinterpret_cast<const block_mxfp4*>(base) + (size_t) row * nb + block;
#endif
#ifdef FNX_NANO_MX_WORDS
#ifdef FNX_MX_BAND
    unsigned e;
    const uint4 v = mx::fetch(base, row, block, nb, e);
    return mx_words_dot(v, e, y);
#else
    // MXFP4 stores an exponent and sixteen packed bytes. The expert starts and ends on word
    // boundaries. Five aligned words cover this block even when its exponent is at byte three.
    const int* q8 = (const int*) y->qs;
    int sumi = 0;
    const unsigned offset = (uintptr_t) w & 3;
    const auto* words = (const unsigned*) ((const char*) w - offset);
    const unsigned e = (words[0] >> (8 * offset)) & 255;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned q = __byte_perm(words[l], words[l + 1], 0x4321 + offset * 0x1111);
        const unsigned select = 0x32103210 | ((q & 0x88888888u) >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned z = q >> (16 * i);
            const unsigned pos = __byte_perm(0x03020100, 0x0c080604, z);
            const unsigned neg = __byte_perm(0xfdfeff00, 0xf4f8fafc, z);
            const int vi = (int) __byte_perm(pos, neg, select >> (16 * i));
            const int a = (int) __byte_perm(q8[l], q8[l + 4], i ? 0x7362 : 0x5140);
            sumi = ggml_cuda_dp4a(vi, a, sumi);
        }
    }
    return ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(y->ds) * (float) sumi;
#endif
#else
    const int* q8 = (const int*) y->qs;
    int sumi = 0;
    const unsigned e = w->e;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int2 v = get_int_from_table_16(get_int_b1(w->qs, l), kvalues_mxfp4);
        sumi = ggml_cuda_dp4a(v.x, q8[l], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    return ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(y->ds) * (float) sumi;
#endif
}

constexpr int MX_WARPS = 8;
constexpr int UP_ROWS = 4;   // rows a warp of k_nano_up: their UP_ROWS * 24 blocks, three a lane
// grid (T * TOPK, ffs / 32): a warp UP_ROWS rows of the card's slice (contiguous blocks), each lane
// three of them; each row's 24 blocks summed in block order. Every band holds MX_WARPS * UP_ROWS = 32
// full rows (ffs is a whole number of blocks), so a block is one band of the packed expert whose
// payload words and exponents are affine in the lane: no bounds checks or branches.
template<class Output>
__global__ void __launch_bounds__(MX_WARPS * 32) k_nano_up(const uint8_t* up, size_t stride, const char* const* ep, int ffs, const int* e_blocks,
                                                           const int* topi, const block_q8_1* latq, Output* h) {
    constexpr int NB = LAT / 32, NW = UP_ROWS * NB;
    static_assert(NW % 32 == 0, "a warp's blocks split evenly over its lanes");
    static_assert(MX_WARPS * UP_ROWS == 32, "a block covers one 32-row band");
    __shared__ float part[MX_WARPS][NW];
#ifdef FNX_MX_BAND
    __shared__ __align__(16) block_q8_1 ys[NB];
#endif
    const int tk = blockIdx.x, wi = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = tk / TOPK, e = topi[tk];
    const int eb = e_blocks ? e_blocks[e] : ffs / 32;
    if (blockIdx.y >= eb) return;
    const uint8_t* w = ep ? (const uint8_t*) ep[e] : up + (size_t) e * stride;
    const block_q8_1* y = latq + (size_t) t * NB;
#ifdef FNX_MX_BAND
    // The band's payload loads are coalesced across lanes, but the row's q8_1 blocks are 36
    // bytes apart: a lane's per-block reads would each touch 24 to 32 cache sectors. Stage the
    // small activation row once per block and read it from shared memory instead.
    static_assert((NB * (int) sizeof(block_q8_1)) % 16 == 0, "the activation row is whole 16-byte words");
    constexpr int YV = NB * (int) sizeof(block_q8_1) / 16;
    for (int i = threadIdx.x; i < YV; i += blockDim.x)
        reinterpret_cast<uint4*>(ys)[i] = reinterpret_cast<const uint4*>(y)[i];
    __syncthreads();
    static_assert(NB % 2 == 0 && mx::group == 32, "the band's exponents pair an even block count, over 32 rows");
    constexpr int n = 32 * NB;   // blocks in a band
    const uint8_t* band = w + (size_t) blockIdx.y * 17 * n;
    const auto* pay = reinterpret_cast<const uint4*>(band);
    const uint8_t* exp = band + 16 * n;
#pragma unroll
    for (int m = 0; m < NW / 32; ++m) {
        const int j = lane + 32 * m, rb = j / NB, blk = j % NB;
        const unsigned ex = exp[32 * (blk & ~1) + 2 * (wi * UP_ROWS + rb) + (blk & 1)];
        part[wi][j] = mx_words_dot(pay[wi * NW + j], ex, ys + blk);
    }
#else
    const int r0 = (blockIdx.y * MX_WARPS + wi) * UP_ROWS;
#pragma unroll
    for (int m = 0; m < NW / 32; ++m) {
        const int j = lane + 32 * m;
        part[wi][j] = mx_dot(w, r0 + j / NB, j % NB, NB, y + j % NB);
    }
#endif
    if constexpr (std::is_same_v<Output, block_q8_1>) {
        // A whole CTA produces one Q8 block. Warp zero sums all 32 rows
        // in the original block order and quantizes without a float store.
        __syncthreads();
        if (wi == 0) {
            float x = 0.f;
#pragma unroll
            for (int b = 0; b < NB; ++b) x += part[lane / UP_ROWS][(lane % UP_ROWS) * NB + b];
            q8_put(act_(x), h + (size_t) tk * (ffs / 32) + blockIdx.y, nullptr, nullptr);
        }
    } else {
        const int r0 = (blockIdx.y * MX_WARPS + wi) * UP_ROWS;
        __syncwarp();
        if (lane < UP_ROWS) {
            float x = 0.f;
#pragma unroll
            for (int b = 0; b < NB; ++b) x += part[wi][lane * NB + b];
            h[(size_t) tk * ffs + r0 + lane] = act_(x);
        }
    }
}

constexpr int DN_ROWS = 4;   // output rows a block of k_nano_down
// grid (T, LAT / DN_ROWS), a warp an expert: its DN_ROWS rows of the card's down slice, lanes over each row's blocks;
// the experts' weighted rows summed in expert order. The token runs in the innermost dimension, so the T blocks for
// one output-row tile are adjacent and resident together: an expert two tokens of the window pick has its 4-row tile
// read from L2 by the later block instead of DRAM (the up kernel's grid (T * TOPK, ffs / 32) already orders the same
// expert's band next to itself).
template<int Blocks>
__global__ void __launch_bounds__(TOPK * 32) k_nano_down(const uint8_t* dn, size_t stride, const char* const* ep, int ffs, const int* e_blocks, const int* topi,
                                                         const float* topw, const block_q8_1* hq, float* out, int os) {
    __shared__ float part[TOPK][DN_ROWS];
#if defined(FNX_MX_BAND) && defined(FNX_NANO_MX_WORDS)
    constexpr int HQ_CHUNK = 32 * (int) sizeof(block_q8_1);
    static_assert(HQ_CHUNK % 16 == 0, "a chunk of q8_1 blocks is whole 16-byte vectors");
    __shared__ __align__(16) uint8_t hq_stage[TOPK][Blocks && Blocks % 32 == 0 ? HQ_CHUNK : 1];
#endif
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.x, o0 = blockIdx.y * DN_ROWS;
    const int tk = t * TOPK + k;
    const int e = topi[tk];
    const int nb = e_blocks ? e_blocks[e] : ffs / 32;
    const uint8_t* w = ep ? (const uint8_t*) ep[e] : dn + (size_t) e * stride;
    const block_q8_1* y = hq + (size_t) tk * (ffs / 32);
    float a[DN_ROWS] = {};
    if constexpr (Blocks == -1) {
        // Ragged experts use the row-major payload+scale down layout: coalesced payloads and
        // scales across lanes, with each expert's own block count.
        const uint4* pay = reinterpret_cast<const uint4*>(w);
        const uint8_t* sc = w + (size_t) 16 * LAT * nb;
        for (int b = lane; b < nb; b += 32) {
            const block_q8_1* yb = y + b;
#pragma unroll
            for (int r = 0; r < DN_ROWS; ++r) {
                const size_t idx = (size_t) (o0 + r) * nb + b;
#ifdef FNX_NANO_MX_WORDS
                a[r] += mx_words_dot(pay[idx], sc[idx], yb);
#else
                // Portable build: scalar decode of the payload uint4 (low nibbles 0..15,
                // high nibbles 16..31) against the q8_1 block.
                const uint8_t* by = reinterpret_cast<const uint8_t*>(&pay[idx]);
                const int8_t* qs = reinterpret_cast<const int8_t*>(yb->qs);
                constexpr int KV[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const int nib = i < 16 ? (by[i] & 15) : (by[i - 16] >> 4);
                    sumi += KV[nib] * (int) qs[i];
                }
                a[r] += ggml_cuda_e8m0_to_fp32(sc[idx]) * 0.5f * __low2float(yb->ds) * (float) sumi;
#endif
            }
        }
    } else if constexpr (Blocks && Blocks % 32 == 0) {
        // Whole blocks: a fixed number of lane passes, so the loop has no trip count and every block
        // is a constant offset in the band. Stage each 32-block chunk of the activation row once per
        // warp: the q8_1 blocks are 36 bytes apart, so direct per-lane loads touch a separate cache
        // sector for every lane, while the cooperative copy is coalesced and the shared reads are
        // bank-conflict free.
        static_assert(Blocks >= 32, "whole blocks");
#if defined(FNX_MX_BAND) && defined(FNX_NANO_MX_WORDS)
        uint8_t* wy = hq_stage[k];
#pragma unroll 1
        for (int m = 0; m < Blocks / 32; ++m) {
            const uint4* src = reinterpret_cast<const uint4*>(y + 32 * m);
            uint4* dst = reinterpret_cast<uint4*>(wy);
#pragma unroll
            for (int i = lane; i < HQ_CHUNK / 16; i += 32) dst[i] = src[i];
            __syncwarp();
            const block_q8_1* yb = reinterpret_cast<const block_q8_1*>(wy) + lane;
            const int b = lane + 32 * m;
#pragma unroll
            for (int r = 0; r < DN_ROWS; ++r) {
                unsigned e;
                const uint4 v = mx::fetch(w, o0 + r, b, nb, e);
                a[r] += mx_words_dot(v, e, yb);
            }
            __syncwarp();
        }
#else
#pragma unroll
        for (int m = 0; m < Blocks / 32; ++m) {
            const int b = lane + 32 * m;
#pragma unroll
            for (int r = 0; r < DN_ROWS; ++r) a[r] += mx_dot(w, o0 + r, b, nb, y + b);
        }
#endif
    } else if constexpr (Blocks) {
        // Pair two short tails in a warp. Return each product to its original lane
        // before wsum so that neither the additions nor the expert order changes.
        constexpr int tail = Blocks - 32;
        static_assert(tail > 0 && 2 * tail <= 32 && DN_ROWS % 2 == 0);
#pragma unroll
        for (int r = 0; r < DN_ROWS; ++r) a[r] += mx_dot(w, o0 + r, lane, nb, y + lane);
#pragma unroll
        for (int r = 0; r < DN_ROWS; r += 2) {
            const int second = lane >= tail;
            const int b = 32 + lane - second * tail;
            const float x = lane < 2 * tail ? mx_dot(w, o0 + r + second, b, nb, y + b) : 0.f;
            const float hi = __shfl_down_sync(0xffffffffu, x, tail);
            if (lane < tail) {
                a[r] += x;
                a[r + 1] += hi;
            }
        }
    } else {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int r = 0; r < DN_ROWS; ++r) a[r] += mx_dot(w, o0 + r, b, nb, y + b);
        }
    }
    const float wk = topw[tk];
#pragma unroll
    for (int r = 0; r < DN_ROWS; ++r) {
        const float s = wsum(a[r]);
        if (lane == 0) part[k][r] = wk * s;
    }
    __syncthreads();
    if (threadIdx.x < DN_ROWS) {
        float acc = 0.f;
        for (int j = 0; j < TOPK; ++j) acc += part[j][threadIdx.x];
        out[(size_t) t * os + o0 + threadIdx.x] = acc;
    }
}

// ---------------------------------------------------------------- the experts of a prompt chunk, grouped by expert
// one block: each expert's picks (tk = t * TOPK + k) in tk order, list[off[e] .. off[e + 1])
__global__ void __launch_bounds__(NEXP) k_nano_group(const int* topi, int n, int* off, int* list) {
    __shared__ int cnt[NEXP];
    const int e = threadIdx.x;
    int c = 0;
    for (int i = 0; i < n; ++i) c += topi[i] == e;
    cnt[e] = c;
    __syncthreads();
    if (e == 0) {
        int s = 0;
        for (int k = 0; k < NEXP; ++k) {
            const int v = cnt[k];
            cnt[k] = s;
            s += v;
        }
        off[NEXP] = s;
    }
    __syncthreads();
    int o = cnt[e];
    off[e] = o;
    for (int i = 0; i < n; ++i)
        if (topi[i] == e) list[o++] = i;
}

// out[t][o] = Σ_k topw[t][k] part[t][k][o], k in order (as k_nano_down sums them)
__global__ void k_nano_down_sum(const float* part, const float* topw, float* out, int os) {
    const int t = blockIdx.y;
    for (int o = blockIdx.x * blockDim.x + threadIdx.x; o < LAT; o += gridDim.x * blockDim.x) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) acc += topw[t * TOPK + k] * part[((size_t) t * TOPK + k) * LAT + o];
        out[(size_t) t * os + o] = acc;
    }
}

// one block: the experts' picks (k_nano_group's lists) as jobs of up to PF_JOB rows, in expert order; up's rows read
// latent row t, down's the pick's own row; both write the pick's row
__global__ void __launch_bounds__(NEXP) k_nano_jobs(const int* off, const int* list, BigJob* jup, BigJob* jdn, int* njobs) {
    __shared__ int base[NEXP + 1];
    const int e = threadIdx.x, n = off[e + 1] - off[e], nj = (n + PF_JOB - 1) / PF_JOB;
    base[e + 1] = nj;
    __syncthreads();
    if (e == 0) {
        base[0] = 0;
        for (int k = 1; k <= NEXP; ++k) base[k] += base[k - 1];
        njobs[0] = njobs[1] = base[NEXP];
    }
    __syncthreads();
    for (int j = 0; j < nj; ++j) {
        BigJob& u = jup[base[e] + j];
        BigJob& d = jdn[base[e] + j];
        const int i0 = off[e] + j * PF_JOB, m = min(PF_JOB, off[e + 1] - i0);
        u.w = d.w = e;
        u.n = d.n = m;
        for (int i = 0; i < m; ++i) {
            const int tk = list[i0 + i];
            u.y[i] = tk / TOPK;
            d.y[i] = tk;
            u.out[i] = d.out[i] = tk;
        }
    }
}

// h16 = act(x) as f16, x kept
__global__ void k_nano_act_h16(const float* x, size_t n, __half* h) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) h[i] = __float2half(act_(x[i]));
}
__global__ void k_nano_f32_f16(const float* x, size_t n, __half* y) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = __float2half(x[i]);
}

// q8_1 rows of n to f16 (d * q)
__global__ void k_nano_q81_f16(const block_q8_1* q, int nb, __half* y) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb * 32; i += gridDim.x * blockDim.x) {
        const block_q8_1& b = q[(size_t) t * nb + i / 32];
        y[(size_t) t * nb * 32 + i] = __float2half(__low2float(b.ds) * (float) b.qs[i % 32]);
    }
}

// ---------------------------------------------------------------- small row kernels
#ifdef FNX_NANO_PACK
__global__ void k_act_q8(const float* x, block_q8_1* q, int8_t* tq, float* td, int size) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= size) return;
    const int b = i / 32;
    q8_put(act_(x[i]), q + b, tq + b * 32, td + b);
}

// Preserve the 256-thread reduction order of k_nano_rms.
__global__ void k_latent_q8(const float* x, int xs, const float* w, block_q8_1* q, float eps) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const float* r = x + (size_t) t * xs;
    float ss = 0.f;
#pragma unroll
    for (int i = threadIdx.x; i < LAT; i += 256) ss += r[i] * r[i];
    const float sc = rsqrtf(bsum<256>(ss, sh) / (float) LAT + eps);
#pragma unroll
    for (int i = threadIdx.x; i < LAT; i += 256)
        q8_put(r[i] * sc * w[i], q + (t * LAT + i) / 32, nullptr, nullptr);
}
#endif
__global__ void k_nano_act(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] = act_(x[i]);
}
__global__ void __launch_bounds__(256) k_nano_rms(const float* x, int xs, const float* w, float* y, int ys, int n, float eps) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const float* r = x + (size_t) t * xs;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += r[i] * r[i];
    const float sc = rsqrtf(bsum<256>(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) y[(size_t) t * ys + i] = r[i] * sc * w[i];
}
__global__ void k_nano_add(float* out, int os, const float* a, int as, int n) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[(size_t) t * os + i] += a[(size_t) t * as + i];
}

}  // namespace

static __global__ void k_nano_streams_init(const float* emb, float* R) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        const float v = emb[(size_t) t * N + i];
#pragma unroll
        for (int s = 0; s < NANO_NS; ++s) R[(size_t) t * NANO_ROW + s * N + i] = v;
    }
}

void nano_streams_init(const float* emb, float* R, int T, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR, "nano_streams_init: 1.." + std::to_string(NANO_PFR) + " rows");
    k_nano_streams_init<<<dim3(N / 256, T), 256, 0, st>>>(emb, R);
    ck("nano_streams_init");
}

void nano_hc(float* R, const float* mix, const float* wr, const float* u1, int u1s, const float* u2, const NanoRead& r0, const NanoRead& r1,
             int nreads, int T, float eps, cudaStream_t st, bool half_output, const __half* gathered) {
    need(T >= 1 && T <= NANO_PFR && nreads >= 0 && nreads <= 2, "nano_hc: 1.." + std::to_string(NANO_PFR) + " rows, 0..2 reads");
    need(mix || nreads > 0, "nano_hc: neither a write nor a read");
    need(!mix || (wr && u1), "nano_hc: a write without its weights or update");
    need(!mix || u1s >= N, "nano_hc: update rows under the model width");
    NanoReads rd{{r0, r1}};
    for (int r = 0; r < nreads; ++r) need(rd.r[r].w && rd.r[r].norm && (rd.r[r].y || rd.r[r].q), "nano_hc: a read without weights, norm or output");
    if (half_output) {
        need(T > MAXT && r0.q && (nreads < 2 || r1.q), "nano_hc: missing prompt half buffer");
        if (gathered && mix && nreads == 2)
            k_nano_joint<2><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u2, rd, eps, gathered, N);
        else {
            if (nreads == 1) k_nano_hc<true, 1><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u1, u1s, u2, rd, eps, gathered);
            else if (nreads == 2) k_nano_hc<true, 2><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u1, u1s, u2, rd, eps, gathered);
            else k_nano_hc<true, 0><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u1, u1s, u2, rd, eps, gathered);
        }
#ifdef FNX_NANO_JOINT
    } else if (T <= MAXT && mix && !gathered && nreads == 2) {
        k_nano_joint<2><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u2, rd, eps, u1, u1s);
    } else if (T <= MAXT && mix && !gathered && nreads == 1) {
        k_nano_joint<1><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u2, rd, eps, u1, u1s);
#endif
    } else {
        if (nreads == 1) k_nano_hc<false, 1><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u1, u1s, u2, rd, eps, gathered);
        else if (nreads == 2) k_nano_hc<false, 2><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u1, u1s, u2, rd, eps, gathered);
        else k_nano_hc<false, 0><<<T, HC_THREADS, 0, st>>>(R, mix, wr, u1, u1s, u2, rd, eps, gathered);
    }
    ck("nano_hc");
}

void gdp_core(const float* gin, float* hist, const float* convw, const float* dt, const float* a, const float* nw, float* S, void* yq, int8_t* tq,
              float* td, const int* ctl, float* snap, float* hsnap, int g, int T, float eps, cudaStream_t st) {
    need(g >= 1 && g <= nano::GH && T >= 1 && T <= NANO_PFR, "gdp_core: heads or rows out of range");
    need(!snap == !hsnap, "gdp_core: a speculative window takes both the states and the histories");
    need(!snap || T <= MAXT, "gdp_core: snapshots for a window of at most " + std::to_string(MAXT) + " rows");
    k_gdp<<<g, GDP_THREADS, 0, st>>>(gin, hist, convw, dt, a, nw, S, (block_q8_1*) yq, tq, td, ctl, GdnLanes{}, snap, hsnap, g, T, eps);
    ck("gdp_core");
}

void gdp_core_pf(const float* gin, float* hist, const float* convw, const float* dt, const float* a, const float* nw, float* S, void* yq,
                 int8_t* tq, float* td, const int* ctl, float* prep, float* o, int g, int T, float eps, cudaStream_t st, GdpPass pass,
                 bool half_output) {
    need(g >= 1 && g <= nano::GH && T >= 1 && T <= NANO_PFR && prep && o, "gdp_core_pf: heads or rows out of range, or no scratch");
    need(!half_output || T > MAXT, "gdp_core_pf: half output for a prompt chunk only");
    auto prepare = [&] {
        k_gdp_pf_prep<<<dim3((T + GDP_PF_ROWS - 1) / GDP_PF_ROWS, g), GDP_THREADS, 0, st>>>(gin, hist, convw, dt, a, ctl, prep, g, T);
        ck("gdp_pf_prep");
    };
    auto recur = [&] {
        k_gdp_pf_rec<<<dim3(g, GV / GDP_PF_CG), 32, 0, st>>>(prep, S, o, g, T);
        ck("gdp_pf_rec");
    };
    auto project = [&] {
        if (half_output)
            k_gdp_pf_out<true><<<T, g * GV, 0, st>>>(o, gin, nw, yq, tq, td, g, eps);
        else
            k_gdp_pf_out<false><<<T, g * GV, 0, st>>>(o, gin, nw, yq, tq, td, g, eps);
        ck("gdp_pf_out");
    };
    if (pass.history || pass.state || pass.second) {
#ifdef FNX_GDP_GRAPH
        need(pass.history && pass.state && pass.history != pass.state, "gdp_core_pf: expected two distinct events");
        auto wait = [&](cudaEvent_t e) { need(cudaStreamWaitEvent(st, e, 0) == cudaSuccess, "gdp_core_pf: wait"); };
        auto signal = [&](cudaEvent_t e) { need(cudaEventRecord(e, st) == cudaSuccess, "gdp_core_pf: signal"); };
#include "generated_gdp.inc"
#else
        throw std::runtime_error("gdp_core_pf: no compiled pipeline");
#endif
    } else {
        prepare();
        recur();
        project();
    }
}

void gdp_core_lanes(const float* gin, const float* convw, const float* dt, const float* a, const float* nw, void* yq, int8_t* tq, float* td,
                    const GdnLanes& gl, int g, int T, float eps, cudaStream_t st) {
    need(g >= 1 && g <= nano::GH && T >= 1 && T <= MAXT, "gdp_core_lanes: heads or rows out of range");
    need(gl.S && gl.hist && gl.ctl && !gl.row0 && !gl.snap && !gl.hsnap, "gdp_core_lanes: a row a lane, its state, history and ctl");
    k_gdp<<<dim3(g, T), GDP_THREADS, 0, st>>>(gin, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq, tq, td, nullptr, gl, nullptr, nullptr,
                                             g, 1, eps);
    ck("gdp_core_lanes");
}

void gdp_core_segs(const float* gin, const float* convw, const float* dt, const float* a, const float* nw, void* yq, int8_t* tq, float* td,
                   const GdnLanes& gl, int nseg, int n, int g, float eps, cudaStream_t st) {
    need(g >= 1 && g <= nano::GH && nseg >= 1 && nseg <= MAXT && n >= 0 && nseg * n <= MAXT, "gdp_core_segs: heads, segments or rows out of range");
    need(gl.S && gl.hist && gl.ctl && gl.row0 && gl.snap && gl.hsnap, "gdp_core_segs: each segment's state, history, ctl, first row and snapshots");
    k_gdp<<<dim3(g, nseg), GDP_THREADS, 0, st>>>(gin, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq, tq, td, nullptr, gl, gl.snap, gl.hsnap,
                                                g, n, eps);
    ck("gdp_core_segs");
}

void nano_kv_store(const float* kv, int kvs, uint16_t* pool, int slot, const int* pos0, const int* pt0, LaneRows lr, const float* kn_w,
                   const float* kn_b, float eps_ln, int T, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && nano_valid_slot(slot) && kvs >= NANO_KV_ROWS, "nano_kv_store: rows, slot or row stride out of range");
    k_nano_kv<<<dim3(T, 3), HD, 0, st>>>(kv, kvs, (__half*) pool, slot, pos0, pt0, lr, kn_w, kn_b, eps_ln);
    ck("nano_kv_store");
}

void nano_mqa_out(const LayerW& L, const void* q, float* bo, int T, int width, int card, unsigned* err, cudaStream_t st) {
    static_assert(N % 8 == 0 && nano::NQH == 16);
    need(nano_split() && T >= 1 && T <= 6 && (width == N || width == NANO_BO), "nano_mqa_out: need split cache, mixer width and 1..6 rows");
    const auto* x = static_cast<const block_q8_1*>(q);
    if constexpr (NCARD == 3) {
        const Q8S a = L.a_out[0].s, b = L.a_out[1].s, c = L.a_out[2].s;
        switch (T) {
            case 1: k_mqa_out<1><<<N / 8, 256, 0, st>>>(a, b, c, x, bo, width, err); break;
            case 2: k_mqa_out<2><<<N / 8, 256, 0, st>>>(a, b, c, x, bo, width, err); break;
            case 3: k_mqa_out<3><<<N / 8, 256, 0, st>>>(a, b, c, x, bo, width, err); break;
            case 4: k_mqa_out<4><<<N / 8, 256, 0, st>>>(a, b, c, x, bo, width, err); break;
            case 5: k_mqa_out<5><<<N / 8, 256, 0, st>>>(a, b, c, x, bo, width, err); break;
            case 6: k_mqa_out<6><<<N / 8, 256, 0, st>>>(a, b, c, x, bo, width, err); break;
        }
    } else if constexpr (NCARD == 2) {
        need(T <= 4 && card >= 0 && card < NCARD, "nano_mqa_out: two cards take 1..4 rows and the owner card");
        const Q8S a = L.a_out[0].s, b = L.a_out[1].s;
        switch (T) {
            case 1: k_mqa_out2<1><<<N / 8, 256, 0, st>>>(a, b, x, bo, card, err); break;
            case 2: k_mqa_out2<2><<<N / 8, 256, 0, st>>>(a, b, x, bo, card, err); break;
            case 3: k_mqa_out2<3><<<N / 8, 256, 0, st>>>(a, b, x, bo, card, err); break;
            case 4: k_mqa_out2<4><<<N / 8, 256, 0, st>>>(a, b, x, bo, card, err); break;
        }
    } else {
        throw std::runtime_error("nano_mqa_out requires two or three cards");
    }
    ck("nano_mqa_out");
}

void nano_attn(const float* q, int qs, int nq, const uint16_t* pool, int slot, const int* pos0, const int* pt0, LaneRows lr, const int* sel,
               float* part, float* att, int T, cudaStream_t st, void* attq) {
    need(T >= 1 && T <= MAXT && (nano_split() ? nq == nano::NQH : nq >= 1 && nq <= NANO_NQ_MAX) && nano_valid_slot(slot) && qs >= nq * HD &&
             (attq ? nq == nano::NQH : att != nullptr),
         "nano_attn: rows, heads, slot or query stride out of range");
    if (nq <= NANO_NQ_MAX)
        k_nano_attn_heads<NANO_NQ_MAX><<<dim3(NANO_ASPLIT, T), nq * 32, 0, st>>>(q, qs, nq, (const __half*) pool, slot, pos0, pt0, lr, sel, part);
    else
        k_nano_attn_heads<nano::NQH><<<dim3(NANO_ASPLIT, T), nq * 32, 0, st>>>(q, qs, nq, (const __half*) pool, slot, pos0, pt0, lr, sel, part);
    ck("nano_attn");
    if (attq)
        k_nano_merge<true><<<dim3(T, nq), HD, 0, st>>>(part, nq, nullptr, (block_q8_1*) attq);
    else
        k_nano_merge<false><<<dim3(T, nq), HD, 0, st>>>(part, nq, att, nullptr);
    ck("nano_attn merge");
}

#if FNX_NCARD == 3 && FNX_ARCH == 70 && FNX_COMPACT_ATTN
void nano_attn_rows(const float* q, const uint16_t* pool, int slot, const int* pos0, const int* pt, const int* sel,
                    __half* packed, int rows, cudaStream_t st) {
    using Tile = AttentionTile<16>;
    need((rows == 672 || rows == 688) && slot >= 0 && slot < NANO_SLOTS && packed, "attention row partition");
    smem_past_48k(reinterpret_cast<const void*>(k_nano_attn_pf<16>), Tile::bytes, "nano_attn_rows");
    k_nano_attn_pf<16><<<rows, Tile::threads, Tile::bytes, st>>>(q, 16 * HD, 16, (const __half*) pool, slot, pos0, pt, sel,
                                                                nullptr, 0, packed);
    ck("nano_attn_rows");
}
#endif

void nano_attn_pf(const float* q, int qs, int nq, const uint16_t* pool, int slot, const int* pos0, const int* pt, const int* sel, float* att,
                  int T, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && (nano_split() ? nq == nano::NQH : nq >= 1 && nq <= 8) && nano_valid_slot(slot) && qs >= nq * HD,
         "nano_attn_pf: rows, heads, slot or query stride out of range");
    if (nq == 16) {
        smem_past_48k(reinterpret_cast<const void*>(k_nano_attn_pf<16>), AttentionTile<16>::bytes, "nano_attn_pf");
        k_nano_attn_pf<16><<<T, AttentionTile<16>::threads, AttentionTile<16>::bytes, st>>>(q, qs, nq, (const __half*) pool, slot, pos0, pt, sel, att, nq * HD, nullptr);
    } else {
        smem_past_48k(reinterpret_cast<const void*>(k_nano_attn_pf<8>), AttentionTile<8>::bytes, "nano_attn_pf");
        k_nano_attn_pf<8><<<T, AttentionTile<8>::threads, AttentionTile<8>::bytes, st>>>(q, qs, nq, (const __half*) pool, slot, pos0, pt, sel, att, nq * HD, nullptr);
    }
    ck("nano_attn_pf");
}

void nano_ln_q8(const float* x, const float* w, const float* b, void* q, int n, int T, float eps, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && n > 0 && n % 32 == 0, "nano_ln_q8: rows or width out of range");
    k_nano_ln_q8<<<T, 1024, 0, st>>>(x, w, b, (block_q8_1*) q, n, eps);
    ck("nano_ln_q8");
}

static void window_top(const float* scores, int stride, const int* pos0, LaneRows lr, int* sel, int T, cudaStream_t st, float* scratch) {
    if (scratch && stride >= IndexStripe::Min) {
        auto* rows = reinterpret_cast<IndexStripe*>(scratch);
        const dim3 grid(IndexStripe::Parts, T);
        k_index_hist<<<grid, 512, 0, st>>>(scores, stride, pos0, lr, rows);
        ck("index histogram");
        k_index_pack<<<grid, 1024, 0, st>>>(scores, stride, pos0, lr, rows);
        ck("index pack");
        k_nano_idx_top<true, true, true><<<T, 1024, 0, st>>>(scores, stride, pos0, lr, sel, rows);
    } else {
        k_nano_idx_top<true, true><<<T, 1024, 0, st>>>(scores, stride, pos0, lr, sel);
    }
    ck("nano_idx_top");
}

// Rows a score block's shared staging holds: the smallest bucket at or above T (8 rows at most; more rows run as
// further blocks of the same page table).
static int idx_score_bucket(int T) { return T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8; }

void nano_idx_select(const float* iq, const float* iw, const uint16_t* pool, int slot, const int* pos0, const int* pt0, LaneRows lr,
                     float* scores, int smax, int* sel, int T, cudaStream_t st, const std::function<void()>& mark, float* scratch) {
    need(T >= 1 && T <= MAXT && nano_valid_slot(slot) && smax > nano::IDX_TOP, "nano_idx_select: rows, slot or width out of range");
    const int b = idx_score_bucket(T);
    if (lr.pt) {
        const dim3 grid(IDX_SCORE_BLOCKS, T);
        switch (b) {
            case 1: k_nano_idx_score<true, 1><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
            case 2: k_nano_idx_score<true, 2><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
            case 4: k_nano_idx_score<true, 4><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
            default: k_nano_idx_score<true, 8><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
        }
    } else {
        const dim3 grid(IDX_SCORE_BLOCKS, (T + b - 1) / b);
        switch (b) {
            case 1: k_nano_idx_score<false, 1><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
            case 2: k_nano_idx_score<false, 2><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
            case 4: k_nano_idx_score<false, 4><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
            default: k_nano_idx_score<false, 8><<<grid, 256, 0, st>>>(iq, iw, (const __half*) pool, slot, pos0, pt0, lr, scores, smax, T); break;
        }
    }
    ck("nano_idx_score");
    if (mark) mark();
    window_top(scores, smax, pos0, lr, sel, T, st, scratch);
}

void nano_idx_select_pf(const float* iq, const float* iw, const uint16_t* pool, int slot, const int* pos0, const int* pt, float* scores, int smax,
                        int* sel, int T, cudaStream_t st, const std::function<void()>& mark) {
    need(T >= 1 && T <= NANO_PFR && nano_valid_slot(slot) && smax > nano::IDX_TOP, "nano_idx_select_pf: rows, slot or width out of range");
    smem_past_48k(reinterpret_cast<const void*>(k_nano_idx_score_pf), ISC_SMEM, "nano_idx_select_pf");
    const int gy = (T + ISC_ROWS - 1) / ISC_ROWS, tiles = (smax + ISC_POS - 1) / ISC_POS;
    k_nano_idx_score_pf<<<dim3(std::min(tiles, std::max(2, 160 / gy)), gy), ISC_WARPS * 32, ISC_SMEM, st>>>(iq, iw, (const __half*) pool, slot, pos0,
                                                                                                      pt, scores, smax, T);
    ck("nano_idx_score_pf");
    if (mark) mark();
    nano_idx_top(scores, smax, pos0, sel, T, st);
}

void nano_idx_top(const float* scores, int smax, const int* pos0, int* sel, int T, cudaStream_t st, float* scratch) {
    need(T >= 1 && T <= NANO_PFR && smax > nano::IDX_TOP, "nano_idx_top: rows or width out of range");
#ifdef FNX_INDEX_CUT
    constexpr bool cut = true;
#else
    constexpr bool cut = false;
#endif
    if (T <= MAXT)
        window_top(scores, smax, pos0, LaneRows{}, sel, T, st, scratch);
    else
        k_nano_idx_top<cut><<<T, 1024, 0, st>>>(scores, smax, pos0, LaneRows{}, sel);
    ck("nano_idx_top");
}

void nano_route(const float* lg, int ls, const float* bias, float scale, int* topi, float* topw, int T, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && ls >= NEXP, "nano_route: rows out of range, or logit rows under 512");
    k_nano_route<<<T, NEXP, 0, st>>>(lg, ls, bias, scale, topi, topw);
    ck("nano_route");
}

void nano_experts_up(const void* up, size_t up_stride, const char* const* ep, int ffs, const int* topi, const void* latq, float* h, int T, cudaStream_t st,
                     const int* e_blocks) {
    need(ffs > 0 && ffs % 32 == 0 && T >= 1 && T <= NANO_PFR, "nano_experts_up: a slice of whole blocks, 1.." + std::to_string(NANO_PFR) + " rows");
    k_nano_up<<<dim3(T * TOPK, ffs / 32), MX_WARPS * 32, 0, st>>>((const uint8_t*) up, up_stride, ep, ffs, e_blocks, topi,
                                                                  (const block_q8_1*) latq, h);
    ck("nano_experts_up");
}

void nano_experts_down(const void* dn, size_t dn_stride, const char* const* ep, int ffs, const int* topi, const float* topw, const void* hq, float* out, int os, int T,
                       cudaStream_t st, const int* e_blocks) {
    need(ffs > 0 && ffs % 32 == 0 && T >= 1 && T <= NANO_PFR && os >= LAT, "nano_experts_down: a slice of whole blocks, 1.." + std::to_string(NANO_PFR) + " rows, output rows of the latent");
    static_assert(LAT % DN_ROWS == 0, "the latent's rows split over the blocks");
    auto launch = [&](auto blocks) {
        k_nano_down<decltype(blocks)::value><<<dim3(T, LAT / DN_ROWS), TOPK * 32, 0, st>>>(
            (const uint8_t*) dn, dn_stride, ep, ffs, e_blocks, topi, topw, (const block_q8_1*) hq, out, os);
    };
#ifdef FNX_PACKED_DOWN
    if (e_blocks) launch(std::integral_constant<int, -1>{});
    else switch (ffs) {
#include "generated_down.inc"
        default: throw std::runtime_error("nano_experts_down: slice outside the compiled plan");
    }
#else
    if (e_blocks) launch(std::integral_constant<int, -1>{});
    else switch (ffs) {
        case 2048: launch(std::integral_constant<int, 64>{}); break;
        default: launch(std::integral_constant<int, 0>{}); break;
    }
#endif
    ck("nano_experts_down");
}

#ifdef FNX_NANO_PACK
void nano_experts_up_q8(const void* up, size_t stride, const char* const* ep, int ffs, const int* topi, const void* latq, void* hq, int T, cudaStream_t st,
                        const int* e_blocks) {
    need(ffs > 0 && ffs % 32 == 0 && T >= 1 && T <= NANO_PFR && latq && hq, "nano_experts_up_q8: invalid window or expert width");
    k_nano_up<<<dim3(T * TOPK, ffs / 32), MX_WARPS * 32, 0, st>>>((const uint8_t*) up, stride, ep, ffs, e_blocks, topi,
                                                                  (const block_q8_1*) latq, (block_q8_1*) hq);
    ck("nano_experts_up_q8");
}

void nano_act_q8(const float* x, void* q, int8_t* tq, float* td, int n, int T, cudaStream_t st) {
    need(T >= 1 && T <= MAXT && n > 0 && n <= nano::FFD && n % 32 == 0 && q && tq && td, "nano_act_q8: invalid window or twin");
    k_act_q8<<<(n * T + 255) / 256, 256, 0, st>>>(x, (block_q8_1*) q, tq, td, n * T);
    ck("nano_act_q8");
}

void nano_latent_q8(const float* x, int xs, const float* w, void* q, int T, float eps, cudaStream_t st) {
    static_assert(LAT % 32 == 0);
    need(T >= 1 && T <= MAXT && xs >= LAT && w && q, "nano_latent_q8: invalid latent rows");
    k_latent_q8<<<T, 256, 0, st>>>(x, xs, w, (block_q8_1*) q, eps);
    ck("nano_latent_q8");
}
#endif

void nano_act(float* x, int n, int rows, cudaStream_t st) {
    need(n > 0 && rows >= 1, "nano_act: no values");
    const size_t all = (size_t) n * rows;
    k_nano_act<<<(unsigned) std::min<size_t>((all + 255) / 256, 1024), 256, 0, st>>>(x, all);
    ck("nano_act");
}

void nano_rms(const float* x, int xs, const float* w, float* y, int ys, int n, int T, float eps, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && n > 0 && xs >= n && ys >= n, "nano_rms: rows out of range, or a stride under the width");
    k_nano_rms<<<T, 256, 0, st>>>(x, xs, w, y, ys, n, eps);
    ck("nano_rms");
}

void nano_add(float* out, int os, const float* a, int as, int n, int T, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && n > 0 && os >= n && as >= n, "nano_add: rows out of range, or a stride under the width");
    k_nano_add<<<dim3((n + 255) / 256, T), 256, 0, st>>>(out, os, a, as, n);
    ck("nano_add");
}

}  // namespace fnx

namespace fnx {

void nano_group(const int* topi, int T, NanoGroup g, cudaStream_t st) {
    need(T >= 1 && T <= NANO_PFR && g.off && g.list && g.part, "nano_group: rows out of range, or no scratch");
    k_nano_group<<<1, NEXP, 0, st>>>(topi, T * TOPK, g.off, g.list);
    ck("nano_group");
}

void nano_moe_mma(const DW& up, size_t up_stride, const DW& dn, size_t dn_stride, int ffs, const int* topi, const float* topw, const float* lat,
                  float* h, NanoGroup g, float* out, int os, int T, cudaStream_t st,
                  const char* const* ep_up, const char* const* ep_dn, cudaEvent_t wait_up, cudaEvent_t wait_dn, const int* e_blocks) {
    need(T >= 1 && T <= NANO_PFR && os >= LAT && g.jup && g.jdn && g.njobs && g.x16 && g.h16, "nano_moe_mma: rows out of range, or no scratch");
    need(up.type == T_MXFP4 && dn.type == T_MXFP4 && up.n_in == LAT && up.n_out == ffs && dn.n_in == ffs && dn.n_out == LAT &&
             up.row_bytes == (size_t) LAT / 32 * 17 && dn.row_bytes == (size_t) ffs / 32 * 17,
         "nano_moe_mma: the experts as MXFP4 rows of the card's slice");
    // prompt chunks with an ExpertCache pass staged per-expert tables (resident slots + non-resident VRAM stages);
    // decode keeps its ExpertCache tables in the DW
    DW u = up, d = dn;
    if (ep_up) u.ep = ep_up;
    if (ep_dn) d.ep = ep_dn;
#ifdef FNX_COMPILED_ROUTE
    static_assert(compiled::experts == NEXP && compiled::picks == TOPK);
    need(g.part != nullptr, "compiled route: missing output scratch");
    const auto err = compiled::route(topi, T, g.off, g.list, g.jup, g.jdn, g.njobs, st);
    if (err != cudaSuccess) throw std::runtime_error(std::string("compiled route: ") + cudaGetErrorString(err));
#else
    nano_group(topi, T, g, st);
    k_nano_jobs<<<1, NEXP, 0, st>>>(g.off, g.list, g.jup, g.jdn, g.njobs);
    ck("nano_jobs");
#endif
    const size_t nl = (size_t) T * LAT, nh = (size_t) T * TOPK * ffs;
    auto wait_stage = [&](cudaEvent_t e, const char* what) {
        if (!e) return;
        const cudaError_t ce = cudaStreamWaitEvent(st, e, 0);
        if (ce != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(ce));
    };
    if (e_blocks) {
        // Ragged MXFP4 experts: the tensor-core kernel takes each expert's width and pointers,
        // and fuses the activation into the half store.
        k_nano_f32_f16<<<(unsigned) std::min<size_t>((nl + 255) / 256, 1024), 256, 0, st>>>(lat, nl, g.x16);
        ck("nano_f32_f16");
        wait_stage(wait_up, "expert up stage");
        moe_up_act_h16_mxfp4(u, up_stride, g.jup, g.njobs, NANO_JOBS, reinterpret_cast<const uint16_t*>(g.x16),
                             reinterpret_cast<uint16_t*>(g.h16), st, e_blocks, ffs);
        wait_stage(wait_dn, "expert down stage");
        moe_down_mma(d, dn_stride, g.jdn, g.njobs + 1, NANO_JOBS, reinterpret_cast<const uint16_t*>(g.h16), g.part, st, e_blocks, ffs);
        k_nano_down_sum<<<dim3(LAT / 256, T), 256, 0, st>>>(g.part, topw, out, os);
        ck("nano_moe_mma");
        return;
    }
#ifdef FNX_COMPILED_EXPERTS
    static_assert(region_rows == NANO_PFR);
    const ExpertRegion region{u, d, up_stride, dn_stride, g.jup, g.jdn, g.njobs, lat, topw,
                              reinterpret_cast<uint16_t*>(g.x16), reinterpret_cast<uint16_t*>(g.h16), h, g.part, out, T, os, st,
                              wait_up, wait_dn};
    return compiled_experts(region);
#endif
#ifndef FNX_COMPILED_EXPERTS
    k_nano_f32_f16<<<(unsigned) std::min<size_t>((nl + 255) / 256, 1024), 256, 0, st>>>(lat, nl, g.x16);
    ck("nano_f32_f16");
    wait_stage(wait_up, "expert up stage");
    moe_gate_up_mma(u, up_stride, g.jup, g.njobs, NANO_JOBS, reinterpret_cast<const uint16_t*>(g.x16), h, st);
    k_nano_act_h16<<<(unsigned) std::min<size_t>((nh + 255) / 256, 4096), 256, 0, st>>>(h, nh, g.h16);
    ck("nano_act_h16");
    wait_stage(wait_dn, "expert down stage");
    moe_down_mma(d, dn_stride, g.jdn, g.njobs + 1, NANO_JOBS, reinterpret_cast<const uint16_t*>(g.h16), g.part, st);
    k_nano_down_sum<<<dim3(LAT / 256, T), 256, 0, st>>>(g.part, topw, out, os);
    ck("nano_moe_mma");
#endif
}

void nano_act_qhalf(const float* x, void* out, int n, int rows, cudaStream_t st) {
    need(rows > MAXT && rows <= NANO_PFR && n > 0 && n % 32 == 0 && n <= nano::FFD && out, "nano_act_qhalf: prompt shape");
    k_act_qhalf<<<(n * rows + 255) / 256, 256, 0, st>>>(x, static_cast<__half*>(out), n * rows);
    ck("nano_act_qhalf");
}

void nano_q81_f16(const void* q, int n, int T, __half* y, cudaStream_t st) {
    need(n > 0 && n % 32 == 0 && T >= 1 && T <= NANO_PFR, "nano_q81_f16: rows of whole blocks, 1.." + std::to_string(NANO_PFR) + " rows");
    k_nano_q81_f16<<<dim3((n + 255) / 256, T), 256, 0, st>>>((const block_q8_1*) q, n / 32, y);
    ck("nano_q81_f16");
}

}  // namespace fnx
