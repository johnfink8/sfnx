// Included by an offline-generated translation unit for one schedule.
#include "expert_region.hpp"
#include "ggml.h"
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <stdexcept>
#include <type_traits>

#ifdef FNX_MX_BAND
#include "mx_layout.cuh"
#endif

namespace fnx {
namespace {

__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
#include "moe_w.cuh"
#include "moe_mma.cuh"

// Two e2m1 magnitudes index the high bytes of half(0,1,2,3,4,6,8,12).
// The low bytes are zero. Preserve both sign bits, including negative zero.
// A table result already holds both halves in place; reinterpreting it as __half2 saves the pack.
__device__ __forceinline__ __half2 h2_bits(unsigned u) {
    union { unsigned u; __half2 h; } v;
    v.u = u;
    return v.h;
}
struct PackedMX : MmTile<T_MXFP4> {
    static __device__ __forceinline__ __half2 pair(unsigned x, __half2 scale) {
        const unsigned sel = (x & 7) | ((x >> 4) & 0x70);
        const unsigned mag = __byte_perm(0x42403c00, 0x4a484644, sel);
        const unsigned bits = __byte_perm(mag, 0, 0x1404) | ((x & 8u) << 12) | ((x & 0x800u) << 20);
        return __hmul2(h2_bits(bits), scale);
    }

    __device__ __forceinline__ void put(int k0, int kc, __half* sw) const {
        // Normal half powers of two are exact. Outside that range use the original single rounding.
        if (!live || e < 114 || e > 143) {
            MmTile<T_MXFP4>::put(k0, kc, sw);
            return;
        }
        const __half2 scale = __half2half2(__ushort_as_half((e - 113) << 10));
        __half2 lo[8], hi[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            unsigned x = q[p / 2] >> (16 * (p % 2));
            lo[p] = pair(x, scale);
            hi[p] = pair(x >> 4, scale);
        }
        __half* dst = sw + threadIdx.x / MM_TPR * MM_LD + threadIdx.x % MM_TPR * 32;
        mm_store8(dst, lo);
        mm_store8(dst + 16, hi);
    }
};

// Five aligned words cover one 17-byte MXFP4 block at any byte offset.
// Whole expert matrices start and end on word boundaries, even for 1376 columns.
struct WordMX : PackedMX {
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
#ifdef FNX_MX_BAND
        const int row = row0 + threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (!live) return;
        const uint4 v = mx::fetch(we, row, k0 / 32 + u, row_a / 17, e);
        q[0] = v.x;
        q[1] = v.y;
        q[2] = v.z;
        q[3] = v.w;
#else
        if (reinterpret_cast<uintptr_t>(we) & 3u) {
            PackedMX::fetch(we, row_a, nrows, row0, k0, kc);
            return;
        }
        const int row = row0 + threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (!live) return;
        const char* b = we + row * row_a + (k0 / 32 + u) * 17;
        const unsigned off = reinterpret_cast<uintptr_t>(b) & 3u;
        const auto* v = reinterpret_cast<const uint32_t*>(b - off);
        e = (v[0] >> (8 * off)) & 255;
#pragma unroll
        for (int w = 0; w < 4; ++w) q[w] = __byte_perm(v[w], v[w + 1], 0x4321 + 0x1111 * off);
#endif
    }

    static __device__ __forceinline__ void four(unsigned x, __half2 scale, __half2& lo, __half2& hi) {
        const unsigned mag = __byte_perm(0x0a080400, 0x12100e0c, x & 0x7777);
        // Interleave shifted and original bytes to put bits 3, 7, 11, 15 in the sign positions.
        const unsigned y = mag | (__byte_perm(x << 4, x, 0x5140) & 0x80808080u);
        const unsigned l = __byte_perm(y, 0, 0x2404), h = __byte_perm(y, 0, 0x3414);
        lo = __hmul2(h2_bits(l), scale);
        hi = __hmul2(h2_bits(h), scale);
    }

    __device__ __forceinline__ void put(int k0, int kc, __half* sw) const {
        // Divide the lookup values by 2^14 and multiply the scale by 2^14.
        // Both operands are normal halves for nonzero codes and e in [100,129].
        // At e <= 99 even 12 * 2^(e-128) rounds to signed zero.
        if (!live || e > 129) {
            PackedMX::put(k0, kc, sw);
            return;
        }
        const __half2 scale = __half2half2(__ushort_as_half((e < 100 ? 0u : e - 99) << 10));
        __half2 lo[8], hi[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) four(q[p / 2] >> (16 * (p % 2)), scale, lo[p], hi[p]);
        __half* dst = sw + threadIdx.x / MM_TPR * MM_LD + threadIdx.x % MM_TPR * 32;
        mm_store8(dst, lo);
        mm_store8(dst + 16, hi);
    }
};

struct ClampedReluSquared {
    __half* dest;
    static __device__ __forceinline__ float activate(float v) {
        float r = fmaxf(tanhf(v * (1.f / 16.f)) * 16.f, 0.f);
        return r * r;
    }
    __device__ __forceinline__ void operator()(size_t i, float v) const { dest[i] = __float2half(activate(v)); }
    __device__ __forceinline__ void operator()(size_t i, float2 v) const {
        *reinterpret_cast<__half2*>(dest + i) = __floats2half2_rn(activate(v.x), activate(v.y));
    }
};

__global__ void convert(const float* x, int n, __half* y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        y[i] = __float2half(x[i]);
}
__global__ void activate(const float* x, int n, ClampedReluSquared store) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        store(i, x[i]);
}

template<int Latent, int K, int Threads>
__global__ void combine(const float* part, const float* weights, float* output, int stride) {
    const int t = blockIdx.y, col = blockIdx.x * Threads + threadIdx.x;
    if (col >= Latent) return;
    float value = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) value += weights[t * K + k] * part[(t * K + k) * Latent + col];
    output[t * stride + col] = value;
}

void check_region(const char* stage) {
    auto err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string(stage) + ": " + cudaGetErrorString(err));
}

// Larger row tiles need their block's shared memory carved out of the unified L1/shared pool so two blocks stay resident.
void smem_carveout(const void* fn) {
    constexpr int MAX_DEV = 64;
    static const void* done[MAX_DEV][8] = {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEV) return;
    for (const void* d : done[dev]) if (d == fn) return;
    const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                               (int) cudaSharedmemCarveoutMaxShared);
    if (e != cudaSuccess) throw std::runtime_error(std::string("expert projection carveout: ") + cudaGetErrorString(e));
    for (const void*& d : done[dev])
        if (!d) { d = fn; return; }
}

template<int R, int C, class Tile, bool ShortJobs, class Store, int BM = MM_BM, int MMAThreads = MM_THREADS>
void project(const DW& a, size_t stride, const BigJob* jobs, const int* count, int cap,
             const __half* x, Store store, cudaStream_t stream) {
    const MoeW w{static_cast<const char*>(a.p), stride, a.row_bytes, R, C, a.ep};
    const dim3 grid((R + BM - 1) / BM, cap);
    constexpr bool pairs = std::is_same_v<Tile, WordMX> && R % 2 == 0;
    auto launch = [&](auto group) {
        constexpr auto size = decltype(group)::value;
        static_assert(mm_smem<BM, size>() <= 48 * 1024, "expert projection: shared memory past the default limit");
        if constexpr (BM > MM_BM) smem_carveout((const void*) k_moe_mma<T_MXFP4, BM, Tile, Store, R, C, pairs, size, MMAThreads>);
        k_moe_mma<T_MXFP4, BM, Tile, Store, R, C, pairs, size, MMAThreads>
            <<<grid, MMAThreads, mm_smem<BM, size>(), stream>>>(w, jobs, count, x, C, store);
        check_region("expert projection");
    };
    if constexpr (ShortJobs) {
        launch(std::integral_constant<JobSize, JobSize::UpTo16>{});
        launch(std::integral_constant<JobSize, JobSize::Over16>{});
    } else {
        launch(std::integral_constant<JobSize, JobSize::All>{});
    }
}

template<int E, int K, int MaxRows, int L, int F, bool Packed, bool Fuse, int Threads, bool Words = false, bool ShortJobs = false,
         int BM = MM_BM, int MMAThreads = MM_THREADS>
void execute_region(const ExpertRegion& a) {
#ifdef FNX_MX_BAND
    static_assert(Words, "aligned MXFP4 storage requires the word reader");
#endif
    static_assert(!Words || (Packed && F % 32 == 0 && L % 32 == 0));
    using Decoder = std::conditional_t<Words, WordMX, PackedMX>;
    using Tile = std::conditional_t<Packed, Decoder, MmTile<T_MXFP4>>;
    constexpr int cap = E + MaxRows * K / PF_JOB;
    if (a.rows < 1 || a.rows > MaxRows || a.stride < L || a.up.n_in != L || a.down.n_out != L ||
        a.up.n_out != F || a.down.n_in != F || a.up.type != T_MXFP4 || a.down.type != T_MXFP4 ||
        !a.partial || (!Fuse && !a.hidden)) throw std::runtime_error("expert region: incompatible shape or scratch");
    auto x = reinterpret_cast<__half*>(a.input16);
    ClampedReluSquared act{reinterpret_cast<__half*>(a.hidden16)};
    auto s = a.stream;
    auto wait_stage = [&](cudaEvent_t e, const char* what) {
        if (!e) return;
        const cudaError_t ce = cudaStreamWaitEvent(s, e, 0);
        if (ce != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(ce));
    };
    convert<<<std::min(1024, (a.rows * L + 255) / 256), 256, 0, s>>>(a.input, a.rows * L, x);
    check_region("expert input");
    if constexpr (Fuse) {
        wait_stage(a.wait_up, "expert up stage");
        project<F, L, Tile, ShortJobs, ClampedReluSquared, BM, MMAThreads>(a.up, a.up_stride, a.up_jobs, a.counts, cap, x, act, s);
    } else {
        wait_stage(a.wait_up, "expert up stage");
        project<F, L, Tile, ShortJobs, float*, BM, MMAThreads>(a.up, a.up_stride, a.up_jobs, a.counts, cap, x, a.hidden, s);
        const int n = a.rows * K * F;
        activate<<<std::min(4096, (n + 255) / 256), 256, 0, s>>>(a.hidden, n, act);
        check_region("expert activation");
    }
    wait_stage(a.wait_dn, "expert down stage");
    project<L, F, Tile, ShortJobs, float*, BM, MMAThreads>(a.down, a.down_stride, a.down_jobs, a.counts + 1, cap, act.dest, a.partial, s);
    combine<L, K, Threads><<<dim3((L + Threads - 1) / Threads, a.rows), Threads, 0, s>>>(a.partial, a.weights, a.output, a.stride);
    check_region("expert sum");
}

}  // namespace
}  // namespace fnx
