// One quantize, many matvecs: a cached q8_1 block set for an activation, keyed by
// (device, buffer pointer, value count, generation).
//
// Why: an activation ten matvecs read -- the GDN mixer's ten projections off b.cur, the attention mixer's
// q/k/v off the same b.cur, the MoE's ten up-experts off b.latent -- needs one q8_1_quantize, not ten.
// The set keeps the blocks and the key they were produced from, so the second consumer that names the same
// buffer at the same generation gets those blocks and issues no launch. The generation is the caller's
// promise that nothing wrote the buffer since it stamped it: bump it at each stage boundary (Forward::token
// does, once for the mixer and once for the FF) and a buffer the next stage rewrites -- b.cur, b.upd, b.gu,
// b.latent, b.sc are the same addresses every layer -- can never hit the previous stage's entry.
//
// Bit-exactness: a hit returns the bytes an identical miss produces, and a miss launches exactly
// q8_1_quantize(x, y, n) from chonk_q8.cuh (one warp to a 32-value block, d = max|x|/127, rintf). There is
// no arithmetic in this file and no other kernel: the shared block is q8_1_quantize_kernel's, unchanged.
//
// The pool is per device (the engine owns one stream per card and quantizes on it), kSlots entries each,
// rotating: a stage's activations on one card are at most two distinct buffers, so every one of them finds
// its own slot and none evicts a set still being read in that stage.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx {

// Process-wide counters over every set: an ask is a quant() call, a hit is one that issued no launch.
struct Q8SharedStats {
    long long asks = 0, launches = 0, hits = 0;
};

class Q8Shared {
public:
    static constexpr int kSlots = 4;    // sets held per device
    static constexpr int kDevs = 16;    // devices the engine will index (kDevs matches gdp_groups_step_fast_st)

    // `max_values` is the longest activation the set may be asked for; a longer one returns nullptr, as a
    // direct q8_1_quantize caller without that much scratch would (the dense FFN's down projection is past
    // the N-wide scratch and keeps its f32 path).
    explicit Q8Shared(int max_values) : max_values_(max_values) {}

    Q8Shared(const Q8Shared&) = delete;
    Q8Shared& operator=(const Q8Shared&) = delete;

    // The q8_1 blocks of x[0..n) on the current device at generation `gen`: the cached set when the same
    // (pointer, n, generation) was already quantized, otherwise one q8_1_quantize launch into a free slot.
    // nullptr when x is null, n is not a multiple of 32, n <= 0 or n > max_values.
    q8_1_block * quant(const float * x, int n, uint64_t gen, cudaStream_t stream = nullptr) {
        if (x == nullptr || n <= 0 || (n % Q8_0_QK) != 0 || n > max_values_) {
            return nullptr;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevs) {
            cudaGetLastError();
            return nullptr;
        }
        Dev & d = devs_[dev];
        for (int s = 0; s < kSlots; ++s) {
            const Entry & e = d.slot[s];
            if (e.buf != nullptr && e.gen == gen && e.n == n && e.x == (const void *) x) {
                ++asks_;
                ++hits_;
                return e.buf;
            }
        }
        Entry & e = d.slot[d.next];
        d.next = (d.next + 1) % kSlots;
        if (e.buf == nullptr) {
            const size_t bytes = (size_t) (max_values_ / Q8_0_QK) * sizeof(q8_1_block);
            if (cudaMalloc((void **) &e.buf, bytes) != cudaSuccess) {
                std::fprintf(stderr, "Q8Shared: cudaMalloc(%zu B) on dev %d: %s\n", bytes, dev,
                             cudaGetErrorString(cudaGetLastError()));
                cudaGetLastError();
                e.buf = nullptr;
                return nullptr;
            }
            d.used = 1;
        }
        q8_1_quantize(x, e.buf, n, stream);
        e.x = (const void *) x;
        e.n = n;
        e.gen = gen;
        ++asks_;
        ++launches_;
        return e.buf;
    }

    // frees every slot; call before the process tears CUDA down (the engine's sets outlive its Forward)
    void release() {
        for (int dv = 0; dv < kDevs; ++dv) {
            Dev & d = devs_[dv];
            if (d.used == 0) continue;
            cudaSetDevice(dv);
            for (Entry & e : d.slot) {
                if (e.buf != nullptr) cudaFree(e.buf);
                e = Entry{};
            }
            d = Dev{};
        }
    }

    // the process-wide counters, for a launch audit
    static Q8SharedStats stats() { return Q8SharedStats{asks_, launches_, hits_}; }

    // one line on stderr at exit when FNX_Q8_STATS is set; call once, after the first set exists
    static void arm_stats() {
        static bool armed = false;
        if (armed) return;
        armed = true;
        if (std::getenv("FNX_Q8_STATS") == nullptr) return;
        std::atexit([] {
            const Q8SharedStats s = stats();
            std::fprintf(stderr, "q8_shared: %lld asks, %lld launches, %lld hits (%.1f%% of the asks issued no launch)\n",
                         s.asks, s.launches, s.hits,
                         s.asks > 0 ? 100.0 * (double) s.hits / (double) s.asks : 0.0);
        });
    }

private:
    struct Entry {
        q8_1_block * buf = nullptr;  // this slot's blocks, max_values/32 of them, or null before first use
        const void * x = nullptr;    // the activation they hold
        int n = 0;                   // its value count
        uint64_t gen = 0;            // the generation the caller stamped it with
    };
    struct Dev {
        Entry slot[kSlots];
        int next = 0;       // round-robin victim
        int used = 0;       // non-zero once this device has a set (so release only touches live devices)
    };

    Dev devs_[kDevs];
    int max_values_ = 0;

    static inline long long asks_ = 0, launches_ = 0, hits_ = 0;
};

}  // namespace fnx
