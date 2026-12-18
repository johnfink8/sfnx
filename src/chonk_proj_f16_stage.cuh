// Pre-converted f16 weight planes for the chunk-width Q8 projection tiles (chonk_gdp_proj_mma.cuh,
// chonk_q8_proj_mma.cuh).
//
// The tiles stage a k-step's weights (two Q8_0 blocks, 64 values) in shared memory as f16 before their HMMA.884 block
// sums. From the packed arena that is a byte-to-f16 conversion every CTA, every k-step, for every token tile; from
// the 34-byte blocks it is also a 2-byte word map. A Q8_0 weight's qs values are int8 in [-128, 127], exact in f16:
// converting them once into a scratch arena keeps the tile's integer block sums and block-scale fmaf bit for bit,
// and turns the weight staging into four 16-byte loads and stores a thread. The scale stays the exact f32 value the
// tile already reads (the packed slice's own d plane, or __half2float of the 34-byte block's f16 scale), so the
// arithmetic downstream of staging is unchanged.
//
// Layout of one Slice's arena:
//   w: [n_out][n_in] __half, row-major, 16-byte aligned (n_in a multiple of 64 values: a whole number of k-steps)
//   d: [n_out][nb]  float, row-major, the block scales in the same order as the source (34-byte slices only; packed
//      slices point at the arena's own d plane)
//
// The registry maps a source weight pointer (Lin::w) to its pre-converted Slice for the current layer: the
// projection launchers look a weight up at launch time, so callers keep their existing weight arguments. The host
// row pass fills the arena and registry once per layer before its chunks and clears it at the next layer.
//
// Measured (tools/chonk_gdp_proj_test.cu, tools/chonk_q8_proj_test.cu, GPUs 1,2; f16 stage against the source stage,
// every shape 0 of its output floats differing bitwise; the 2418-token pass's conversion takes 8.1 ms a card at
// chunk 4096, 17.4 ms at chunk 1024 where its two full passes repeat it):
// GDN ten 33.3 -> 40.2 TFLOPS at T=4096 (31.3 -> 37.7 at T=1024); shared expert 34-byte up/down/lat_up
// 27.1/28.5/22.5 -> 34.6/34.7/28.1 at T=1024; packed attention/wo/latent_down 1.01-1.10x; the dense FF's
// double-scale packed tile 23.3 -> 23.0 (0.98x, so the row pass leaves it on the source layout).
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "chonk_q8.cuh"
#include "chonk_q8_pack.cuh"

namespace fnx {
namespace projf16 {

struct Slice {
    const __half * w;   // [n_out][n_in] row-major f16
    const float * d;    // [n_out][nb] f32 block scales
    int n_out = 0;
    int n_in = 0;
};

constexpr int kMaxSlices = 32;
struct Entry {
    const void * src = nullptr;
    Slice s{};
};

inline Entry * entries() {
    static Entry e[kMaxSlices];
    return e;
}
inline int & n_entries() {
    static int n = 0;
    return n;
}
inline void clear() { n_entries() = 0; }

inline void add(const void * src, const __half * w, const float * d, int n_out, int n_in) {
    if (src == nullptr || n_out <= 0 || n_in <= 0 || n_entries() >= kMaxSlices) return;
    Entry & e = entries()[n_entries()++];
    e.src = src;
    e.s = Slice{w, d, n_out, n_in};
}

inline const Slice * find(const void * src) {
    if (src == nullptr) return nullptr;
    const int n = n_entries();
    for (int i = 0; i < n; ++i)
        if (entries()[i].src == src) return &entries()[i].s;
    return nullptr;
}

// Arena plane sizes, each padded to 256 bytes so every plane and every row starts 16-byte aligned.
inline size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }
inline size_t value_bytes(int n_out, int n_in) {
    return align256((size_t) n_out * (size_t) n_in * sizeof(__half));
}
inline size_t scale_bytes(int n_out, int n_in) {
    return align256((size_t) n_out * (size_t) (n_in / Q8_0_QK) * sizeof(float));
}

// ---------------------------------------------------------------- the conversion

// The same exact int8 -> f16 conversion the tiles' pj_h2 does: the bytes' sign bits flipped (q + 128) placed under
// the low byte of 0x6480 = 1152.0h, then one half2 subtract. Two int8 in the low 16 bits become one half2 word.
__device__ __forceinline__ uint32_t conv_h2(uint32_t v) {
    const uint32_t a = v ^ 0x80808080u;
    const uint32_t p = __byte_perm(a, 0x64646464u, 0x4140);
    const uint32_t k = 0x64806480u;
    const __half2 r = __hsub2(*reinterpret_cast<const __half2 *>(&p), *reinterpret_cast<const __half2 *>(&k));
    return *reinterpret_cast<const uint32_t *>(&r);
}

struct Job {
    const void * src = nullptr;   // 34-byte: const q8_0_block*; packed: const int8_t* qs plane
    __half * dst = nullptr;       // [n_out][n_in] f16
    float * d = nullptr;          // [n_out][nb] f32 (written for 34-byte; packed reuses its source d)
    int64_t work = 0;             // 34-byte: 16-byte output groups (4 a block); packed: the same
    int64_t nblocks = 0;          // 34-byte block count (the scale plane's extent)
    int kind = 0;                 // 0: 34-byte, 1: packed
};

constexpr int kMaxJobs = 24;
struct Jobs {
    Job j[kMaxJobs];
};

// One launch converts every slice of the layer: each job walks its own extent with the grid's stride.
__global__ __launch_bounds__(256) void k_proj_f16_convert(Jobs jobs, int n_jobs) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int jj = 0; jj < n_jobs; ++jj) {
        const Job & o = jobs.j[jj];
        if (o.kind == 1) {
            const uint32_t * q32 = reinterpret_cast<const uint32_t *>(o.src);
            for (int64_t i = tid; i < o.work; i += stride) {
                uint4 out;
                const uint32_t a = __ldg(q32 + 2 * i);
                const uint32_t b = __ldg(q32 + 2 * i + 1);
                out.x = conv_h2(a & 0xffffu);
                out.y = conv_h2(a >> 16);
                out.z = conv_h2(b & 0xffffu);
                out.w = conv_h2(b >> 16);
                reinterpret_cast<uint4 *>(o.dst)[i] = out;
            }
        } else {
            // A 34-byte block is 17 two-byte words (17 is odd, so a row is only 2-byte aligned): word 0 is the scale,
            // words 1..16 the 32 int8 values. The scales are one coalesced f32 write a block; the values are a
            // 16-byte output group for every 8 input bytes -- 4 groups a block, consecutive threads writing
            // consecutive 16-byte chunks of the f16 plane, so both sides stream.
            const uint16_t * s16 = reinterpret_cast<const uint16_t *>(o.src);
            for (int64_t p = tid; p < o.nblocks; p += stride)
                o.d[p] = __half2float(__ushort_as_half(__ldg(s16 + (size_t) p * 17)));
            for (int64_t c = tid; c < o.work; c += stride) {
                const int64_t p = c >> 2;
                const int q = (int) (c & 3);
                const uint16_t * s = s16 + (size_t) p * 17 + 1 + 4 * q;
                const uint32_t s0 = __ldg(s), s1 = __ldg(s + 1), s2 = __ldg(s + 2), s3 = __ldg(s + 3);
                const uint32_t a = s0 | (s1 << 16);
                const uint32_t b = s2 | (s3 << 16);
                uint4 out;
                out.x = conv_h2(a & 0xffffu);
                out.y = conv_h2(a >> 16);
                out.z = conv_h2(b & 0xffffu);
                out.w = conv_h2(b >> 16);
                reinterpret_cast<uint4 *>(o.dst)[c] = out;
            }
        }
    }
}

// A caller's slice to convert and register: src is the original Lin::w (the key the launchers look up).
struct SliceJob {
    const void * src = nullptr;
    __half * dst = nullptr;
    float * d = nullptr;
    int n_out = 0;
    int n_in = 0;
    bool packed = false;
};

inline void convert_slices(const SliceJob * slices, int n, cudaStream_t st = nullptr) {
    Jobs jobs;
    int nj = 0;
    int64_t maxw = 0;
    for (int i = 0; i < n && nj < kMaxJobs; ++i) {
        const SliceJob & s = slices[i];
        if (s.src == nullptr || s.n_out <= 0 || s.n_in <= 0 || (s.n_in % (2 * Q8_0_QK)) != 0) continue;
        Job & j = jobs.j[nj];
        j.src = s.src;
        j.dst = s.dst;
        j.d = s.d;
        const int64_t nblocks = (int64_t) s.n_out * (s.n_in / Q8_0_QK);
        if (s.packed) {
            j.kind = 1;
            j.work = ((int64_t) s.n_out * s.n_in) / 8;   // 8 int8 -> 16-byte f16 output
            j.nblocks = 0;
            j.d = nullptr;                               // the packed d plane is already the tile's scale plane
        } else {
            j.kind = 0;
            j.nblocks = nblocks;
            j.work = nblocks * 4;                        // 8 int8 -> 16-byte f16 output, four a block
        }
        if (j.work <= 0) continue;
        if (j.work > maxw) maxw = j.work;
        ++nj;
    }
    if (nj == 0 || maxw <= 0) return;
    int64_t grid = (maxw + 255) / 256;
    if (grid > 65535) grid = 65535;
    k_proj_f16_convert<<<(unsigned) grid, 256, 0, st>>>(jobs, nj);
}

}  // namespace projf16
}  // namespace fnx
