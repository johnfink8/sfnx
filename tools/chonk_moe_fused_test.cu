// Exactness and speed test for chonk_moe_fused.cuh against the loop chonk_forward.cu's moe_part1 runs today.
//
// The reference is that loop: the ten ids copied to the host (blocking D2H), one memset, then per expert an up matvec
// (mxfp4_matvec_half2), a squared-relu, a down matvec and an axpy with the expert's weight. The candidate is
// moe_fused: two launches, the ids and weights read on the device. Both run on ten real blk.10 routed experts, in the
// two layouts the plan makes: a card's slice (2048 up rows, 2048 of 4096 down columns gathered per row, as
// chonk_load's COLS gather does) and the whole expert (4096/4096).
//
// Checks: the fused output against the loop's per layer -- L2 relative error, max absolute error and how many values
// are bit-identical (the two should be bit for bit: same row arithmetic, same axpy order) -- for two different id
// sets. Then the time of both, CUDA events, interleaved and min of several blocks (this box's GPU0 is shared), with a
// phase breakdown of the loop so what the fusion removes is visible.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 \
//            tools/chonk_moe_fused_test.cu src/gguf.cpp -o bin/chonk_moe_fused_test
// Run:   CUDA_VISIBLE_DEVICES=0 bin/chonk_moe_fused_test [first GGUF shard] [-sweep]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_moe_fused.cuh"

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif
#include "../src/gguf.hpp"

namespace {

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void ck(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
    }
}

struct dev_buf {
    void * p = nullptr;
    size_t bytes = 0;
    explicit dev_buf(size_t n) : bytes(n ? n : 1) {
        ck(cudaMalloc(&p, bytes), "cudaMalloc");
    }
    ~dev_buf() {
        if (p) cudaFree(p);
    }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

__global__ void axpy_kernel(float * __restrict__ a, const float * __restrict__ y, const float * __restrict__ s,
                            int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = fmaf(y[i], *s, a[i]);
}

// min of `blocks` blocks of `reps` timed calls, in microseconds: GPU0 here is shared, so a mean over one block is
// only as good as the neighbours' load.
template <typename F>
double min_us(F && call, int reps, int blocks) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) call();
    double best = 1e30;
    for (int bl = 0; bl < blocks; ++bl) {
        ck(cudaEventRecord(a), "record");
        for (int r = 0; r < reps; ++r) call();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms * 1000.0 / (double) reps);
    }
    ck(cudaEventDestroy(a), "event");
    ck(cudaEventDestroy(b), "event");
    return best;
}

// The loop moe_part1 runs, phase by phase. PH_ALL with the ids copy and the memset is exactly it.
enum : unsigned { PH_IDS = 1u, PH_UP = 2u, PH_ACT = 4u, PH_DOWN = 8u, PH_AXPY = 16u, PH_ALL = 31u };

struct loop_bufs {
    const uint8_t * up_w;
    const uint8_t * down_w;
    int64_t up_stride, down_stride;
    int n_ff, lat, n_exp;
    const int * ids_dev;
    const float * wts_dev;
    const float * x;
    float * gu, * eout, * accum;
};

void moe_loop(const loop_bufs & b, unsigned phase) {
    int ids_h[64] = {};
    if (phase & PH_IDS) {
        ck(cudaMemcpy(ids_h, b.ids_dev, (size_t) b.n_exp * sizeof(int), cudaMemcpyDeviceToHost), "ids D2H");
    }
    ck(cudaMemsetAsync(b.accum, 0, (size_t) b.lat * sizeof(float)), "memset accum");
    for (int k = 0; k < b.n_exp; ++k) {
        if (phase & PH_UP)
            fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) (b.up_w + (size_t) ids_h[k] * (size_t) b.up_stride),
                                    b.x, b.gu, b.n_ff, b.lat);
        if (phase & PH_ACT) fnx::elem_sqrelu_clamp(b.gu, b.gu, b.n_ff);
        if (phase & PH_DOWN)
            fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) (b.down_w + (size_t) ids_h[k] * (size_t) b.down_stride),
                                    b.gu, b.eout, b.lat, b.n_ff);
        if (phase & PH_AXPY) axpy_kernel<<<(b.lat + 255) / 256, 256>>>(b.accum, b.eout, b.wts_dev + k, b.lat);
    }
}

struct diff_stats {
    double l2_rel = 0.0, max_abs = 0.0;
    int bits_equal = 0, n = 0;
};

diff_stats compare(const std::vector<float> & ref, const std::vector<float> & test) {
    diff_stats s;
    double num = 0.0, den = 0.0;
    s.n = (int) ref.size();
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) test[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        if (std::memcmp(&ref[i], &test[i], sizeof(float)) == 0) ++s.bits_equal;
    }
    s.l2_rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

// One shape's device buffers, built from a stack of real blk.10 experts.
struct layer_fixture {
    int n_ff = 0, lat = 0, n_exp = 0;
    int64_t up_stride = 0, down_stride = 0;
    dev_buf up, down, ids, wts, x, accum, gu_ref, eout_ref, gu, y, tickets;
    std::vector<int> ids_h;
    layer_fixture(int ff, int l, int ne, const std::vector<uint8_t> & up_bytes, const std::vector<uint8_t> & down_bytes,
                  const std::vector<int> & ids_in, const std::vector<float> & wts_in, const std::vector<float> & x_in)
        : n_ff(ff),
          lat(l),
          n_exp(ne),
          up_stride((int64_t) ff * (l / 32) * 17),
          down_stride((int64_t) l * (ff / 32) * 17),
          up(up_bytes.size()),
          down(down_bytes.size()),
          ids((size_t) ne * sizeof(int)),
          wts((size_t) ne * sizeof(float)),
          x(x_in.size() * sizeof(float)),
          accum((size_t) l * sizeof(float)),
          gu_ref((size_t) ff * sizeof(float)),
          eout_ref((size_t) l * sizeof(float)),
          gu((size_t) ff * (size_t) ne * sizeof(float)),
          y((size_t) l * (size_t) ne * sizeof(float)),
          tickets((size_t) fnx::moe_down_blocks(l) * sizeof(int)),
          ids_h(ids_in) {
        ck(cudaMemcpy(up.p, up_bytes.data(), up_bytes.size(), cudaMemcpyHostToDevice), "up H2D");
        ck(cudaMemcpy(down.p, down_bytes.data(), down_bytes.size(), cudaMemcpyHostToDevice), "down H2D");
        ck(cudaMemcpy(ids.p, ids_in.data(), ids_in.size() * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), wts_in.size() * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
        ck(cudaMemset(accum.p, 0, (size_t) l * sizeof(float)), "accum zero");
    }
    loop_bufs bufs() const {
        return {up.as<const uint8_t>(), down.as<const uint8_t>(), up_stride, down_stride, n_ff, lat, n_exp,
                ids.as<const int>(), wts.as<const float>(), x.as<const float>(),
                const_cast<float *>(gu_ref.as<const float>()), const_cast<float *>(eout_ref.as<const float>()),
                const_cast<float *>(accum.as<const float>())};
    }
    fnx::MoeFusedScratch scratch() const { return {gu.as<float>(), y.as<float>(), tickets.as<int>()}; }
    void fused() const {
        const float * xr = x.as<const float>();
        float * acc = accum.as<float>();
        fnx::moe_fused(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>(), wts.as<const float>(),
                       n_exp, xr, acc, scratch());
    }
};

// Exactness against the loop, then the two timings interleaved.
void check_and_time(layer_fixture & f, const char * label, int reps) {
    ck(cudaMemset(f.accum.p, 0, (size_t) f.lat * sizeof(float)), "accum zero");
    moe_loop(f.bufs(), PH_ALL);
    ck(cudaDeviceSynchronize(), "loop sync");
    std::vector<float> ref((size_t) f.lat);
    ck(cudaMemcpy(ref.data(), f.accum.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "read loop");

    ck(cudaMemset(f.accum.p, 0, (size_t) f.lat * sizeof(float)), "accum zero");
    f.fused();
    ck(cudaDeviceSynchronize(), "fused sync");
    std::vector<float> got(ref.size());
    ck(cudaMemcpy(got.data(), f.accum.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "read fused");

    const diff_stats d = compare(ref, got);
    const double weight_mb = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0 * (double) f.n_exp / 1e6;
    std::printf("%s: n_ff %d, lat %d, %d experts (%zu KB up + %zu KB down per expert, %.1f MB read per call)\n",
                label, f.n_ff, f.lat, f.n_exp, (size_t) f.n_ff * (f.lat / 32) * 17 / 1024,
                (size_t) f.lat * (f.n_ff / 32) * 17 / 1024, weight_mb);
    std::printf("  exactness: L2 rel %.3e (limit 1e-3), max abs %.3e, bit-identical %d/%d\n", d.l2_rel, d.max_abs,
                d.bits_equal, d.n);
    if (!(d.l2_rel <= 1e-3)) fail("fused MoE is not within 1e-3 L2 relative of the loop");
    if (d.bits_equal != d.n) std::printf("  NOTE: not bit-identical to the loop (still within the limit)\n");

    const loop_bufs b = f.bufs();
    const struct {
        const char * label;
        unsigned phase;
    } phases[] = {{"ids D2H + memset", PH_IDS},
                  {"10 up", PH_UP},
                  {"up + act", PH_UP | PH_ACT},
                  {"up + act + down", PH_UP | PH_ACT | PH_DOWN},
                  {"kernels, ids pre-read", PH_ALL & ~PH_IDS},
                  {"the whole loop", PH_ALL}};
    double t_kern = 0.0, t_copy = 0.0;
    for (const auto & p : phases) {
        const double us = min_us([&] { moe_loop(b, p.phase); }, reps, 5);
        std::printf("  loop %-22s %8.1f us\n", p.label, us);
        if (p.phase == (PH_ALL & ~PH_IDS)) t_kern = us;
        if (p.phase == PH_IDS) t_copy = us;
    }
    const double t_fused = min_us([&] { f.fused(); }, reps, 5);
    std::printf("  fused 2 kernels                %8.1f us (%4.0f GB/s)   %.2fx the loop's kernels\n", t_fused,
                weight_mb / t_fused * 1e3, t_kern / t_fused);
    std::printf("  per layer and card: loop 1 blocking D2H (%.1f us) + 1 memset + %d kernels (%.1f us) -> fused 2\n",
                t_copy, 4 * f.n_exp, t_kern);
}

// One launch of the up kernel at a given block width.
template <int W>
void launch_up(layer_fixture & f) {
    fnx::moe_up_act_kernel<W><<<dim3((f.n_ff + W - 1) / W, 1, f.n_exp), 32 * W, fnx::mxfp4_half2_smem(f.lat)>>>(
            f.up.as<const uint8_t>(), f.up_stride, f.ids.as<const int>(), f.x.as<const float>(), f.gu.as<float>(),
            f.n_ff, f.lat, f.tickets.as<int>(), fnx::moe_down_blocks(f.lat));
}

template <int W>
void launch_down(layer_fixture & f) {
    fnx::moe_down_mix_kernel<W>
            <<<dim3((f.lat + W - 1) / W, 1, f.n_exp), 32 * W, fnx::mxfp4_half2_smem(f.n_ff)>>>(
                    f.down.as<const uint8_t>(), f.down_stride, f.ids.as<const int>(), f.gu.as<const float>(), f.n_ff,
                    f.wts.as<const float>(), f.y.as<float>(), f.accum.as<float>(), f.lat, f.n_ff, f.n_exp,
                    f.tickets.as<int>());
}

// Each kernel's block width, on a fixture whose output the call before it checked.
void sweep(layer_fixture & f, int reps) {
    std::printf("sweep on n_ff %d, lat %d, %d experts:\n", f.n_ff, f.lat, f.n_exp);
    const int widths[4] = {4, 8, 16, 32};
    void (*ups[4])(layer_fixture &) = {launch_up<4>, launch_up<8>, launch_up<16>, launch_up<32>};
    void (*downs[4])(layer_fixture &) = {launch_down<4>, launch_down<8>, launch_down<16>, launch_down<32>};
    for (int i = 0; i < 4; ++i) {
        const double up = min_us([&] { ups[i](f); }, reps, 5);
        const double down = min_us([&] { downs[i](f); }, reps, 5);
        std::printf("  %2d warps/block: up %6.1f us   down %6.1f us\n", widths[i], up, down);
    }
}

// A card's slice of the stacked experts: the up matrix's first `keep` rows, and the down matrix's first `keep`
// columns gathered compactly per row, which is what chonk_load's COLS split writes to the card. The stack holds the
// first n_pool experts of blk.10 in order, so a router id in [0, n_pool) indexes it as the model's stack would.
void pool_stack(const fnx::Tensor & t, int n_pool, bool rows_split, int keep, std::vector<uint8_t> & out,
                int64_t * stride_out) {
    const int64_t rowb = (int64_t) t.row_bytes();
    const int64_t rowb_keep = rows_split ? rowb : (int64_t) keep / 32 * 17;
    const int64_t nrows_per_expert = rows_split ? (int64_t) keep : t.ne[1];
    const int64_t stride = nrows_per_expert * rowb_keep;
    out.assign((size_t) (stride * (int64_t) n_pool), 0);
    for (int e = 0; e < n_pool; ++e) {
        const uint8_t * src = t.data + (size_t) e * (size_t) t.ne[1] * (size_t) rowb;
        for (int64_t r = 0; r < nrows_per_expert; ++r) {
            std::memcpy(out.data() + (size_t) (e * stride + r * rowb_keep), src + (size_t) r * rowb,
                        (size_t) rowb_keep);
        }
    }
    if (stride_out) *stride_out = stride;
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    bool do_sweep = false;
    int reps = 100;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-sweep") {
            do_sweep = true;
        } else if (a == "-reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);  // small, for a compute-sanitizer run
        } else {
            gguf = argv[i];
        }
    }

    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    try {
        fnx::Gguf g(gguf);
        const fnx::Tensor & up_t = g.t("blk.10.ffn_up_exps.weight");
        const fnx::Tensor & dn_t = g.t("blk.10.ffn_down_exps.weight");
        if (up_t.type != fnx::T_MXFP4 || dn_t.type != fnx::T_MXFP4) {
            fail("blk.10's routed experts are not MXFP4");
            return 1;
        }
        const int lat = (int) up_t.ne[0];
        const int n_ff_full = (int) up_t.ne[1];
        const int n_exp_t = (int) up_t.ne[2];
        std::printf("blk.10 experts: up %d x %d, down %d x %d, %d experts\n", lat, n_ff_full, (int) dn_t.ne[0],
                    (int) dn_t.ne[1], n_exp_t);

        // Ten ids out of a pool of real experts, in the pool's order, as the router's are into the model's stack.
        const int n_exp = 10;
        const int n_pool = 64;
        if (n_exp_t < n_pool) fail("the tensor has fewer experts than the pool");
        std::mt19937 rng(20251217u);
        auto pick_ids = [&]() {
            std::vector<int> all((size_t) n_pool);
            for (int i = 0; i < n_pool; ++i) all[(size_t) i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            return std::vector<int>(all.begin(), all.begin() + n_exp);
        };
        std::vector<int> ids = pick_ids();
        std::vector<float> wts((size_t) n_exp);
        {
            float sum = 0.0f;
            for (int i = 0; i < n_exp; ++i) {
                wts[(size_t) i] = 0.1f + (float) (rng() % 1000u) / 1000.0f;
                sum += wts[(size_t) i];
            }
            for (float & w : wts) w /= sum;
        }
        std::vector<float> x((size_t) lat);
        for (float & v : x) v = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;

        auto print_ids = [&](const char * what) {
            std::printf("%s:", what);
            for (int i = 0; i < n_exp; ++i) std::printf(" %d", ids[(size_t) i]);
            std::printf("\n");
        };
        print_ids("ids");

        // A card's slice: 2048 up rows, 2048 of the down matrix's 4096 columns.
        const int n_ff_card = n_ff_full / 2;
        std::vector<uint8_t> up_card, down_card;
        int64_t up_stride_card = 0, down_stride_card = 0;
        pool_stack(up_t, n_pool, true, n_ff_card, up_card, &up_stride_card);
        pool_stack(dn_t, n_pool, false, n_ff_card, down_card, &down_stride_card);

        {
            layer_fixture f(n_ff_card, lat, n_exp, up_card, down_card, ids, wts, x);
            check_and_time(f, "card slice (2048 / 2048)", reps);
            if (do_sweep) sweep(f, reps / 2);
        }

        // The whole expert's matrices, the shape the target names (768 -> 4096 -> 768).
        std::vector<uint8_t> up_full, down_full;
        int64_t up_stride_full = 0, down_stride_full = 0;
        pool_stack(up_t, n_pool, true, n_ff_full, up_full, &up_stride_full);
        pool_stack(dn_t, n_pool, false, n_ff_full, down_full, &down_stride_full);
        {
            layer_fixture f(n_ff_full, lat, n_exp, up_full, down_full, ids, wts, x);
            check_and_time(f, "whole expert (4096 / 4096)", reps);
            if (do_sweep) sweep(f, reps / 2);
        }

        // Another ten ids out of the same pool and another weight set, through the same stacks: the result follows the
        // device ids, and nothing in the call has seen the host's copy of them.
        {
            ids = pick_ids();
            for (float & w : wts) w = 0.05f + (float) (rng() % 100u) / 200.0f;
            print_ids("second id set");
            layer_fixture f(n_ff_card, lat, n_exp, up_card, down_card, ids, wts, x);
            check_and_time(f, "card slice, second ids", std::max(1, reps / 5));
        }
    } catch (const std::exception & e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_failures;
    }

    if (g_failures == 0) {
        std::printf("PASS: all checks\n");
    } else {
        std::printf("FAIL: %d checks\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
