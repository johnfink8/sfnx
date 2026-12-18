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
// The prepacked MXFP4 layout (chonk_moe_pack.hpp, CHONK_MOE_PACK's arena) is checked the same way: the card's ten
// experts are packed by moe_pack_row_host -- the loader's own function -- and moe_fused_packed's output must be bit for
// bit the unpacked call's, on gu, y and accum. All 512 of blk.10's experts are compared that way, through both
// moe_fused and the decode path's moe_fused2_up/down in both layouts, and one layer's two cards are timed together on
// two devices, both layouts, interleaved.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0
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
#include "../src/chonk_moe_fused2.cuh"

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
    bool packed = false;             // the stacks are in chonk_moe_pack.hpp's layout
    cudaStream_t stream = nullptr;   // the launches' stream (nullptr is the default stream)
    dev_buf up, down, ids, wts, x, accum, gu_ref, eout_ref, gu, y, tickets;
    std::vector<int> ids_h;
    layer_fixture(int ff, int l, int ne, const std::vector<uint8_t> & up_bytes, const std::vector<uint8_t> & down_bytes,
                  const std::vector<int> & ids_in, const std::vector<float> & wts_in, const std::vector<float> & x_in,
                  bool packed_in = false)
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
          ids_h(ids_in),
          packed(packed_in) {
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
        if (packed)
            fnx::moe_fused_packed(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>(),
                                  wts.as<const float>(), n_exp, xr, acc, scratch(), stream);
        else
            fnx::moe_fused(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>(), wts.as<const float>(),
                           n_exp, xr, acc, scratch(), stream);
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

// One launch of the up kernel at a given block width, rows a warp to a block, on either layout.
template <int W, bool PACKED = false, int ROWS = 1>
void launch_up(layer_fixture & f) {
    fnx::moe_up_act_kernel<W, ROWS, PACKED>
            <<<dim3((f.n_ff + W * ROWS - 1) / (W * ROWS), 1, f.n_exp), 32 * W, fnx::mxfp4_half2_smem(f.lat)>>>(
                    f.up.as<const uint8_t>(), f.up_stride, f.ids.as<const int>(), f.x.as<const float>(),
                    f.gu.as<float>(), f.n_ff, f.lat, f.tickets.as<int>(), fnx::moe_down_blocks(f.lat));
}

template <int W, bool PACKED = false, int ROWS = 1>
void launch_down(layer_fixture & f) {
    fnx::moe_down_mix_kernel<W, ROWS, PACKED>
            <<<dim3((f.lat + W * ROWS - 1) / (W * ROWS), 1, f.n_exp), 32 * W, fnx::mxfp4_half2_smem(f.n_ff)>>>(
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

// The same card slice in the prepacked layout (chonk_moe_pack.hpp), through the loader's own moe_pack_expert_host: an
// expert's block codes ascending (16 bytes a block) and then its block scales. The bytes are the raw stack's byte
// count, so this is exactly what chonk_load.cu stages for a slice the plan marks packed.
void pool_stack_packed(const fnx::Tensor & t, int n_pool, bool rows_split, int begin, int keep,
                       std::vector<uint8_t> & out, int64_t * stride_out) {
    const int64_t rowb = (int64_t) t.row_bytes();
    const int nb = rows_split ? (int) (t.ne[0] / 32) : keep / 32;
    const int64_t cbyte = rows_split ? 0 : (int64_t) (begin / 32) * 17;
    const int64_t rows = rows_split ? (int64_t) keep : t.ne[1];
    const int64_t stride = rows * (int64_t) nb * fnx::MOE_PACK_BLOCK_BYTES;
    out.assign((size_t) (stride * (int64_t) n_pool), 0);
    for (int e = 0; e < n_pool; ++e) {
        const int64_t row0 = rows_split ? (int64_t) begin : 0;
        const uint8_t * src =
                t.data + (size_t) (e * t.ne[1] + row0) * (size_t) rowb + (size_t) cbyte;
        fnx::moe_pack_expert_host(out.data() + (size_t) e * (size_t) stride, src, (size_t) rowb, nb, (int) rows);
    }
    if (stride_out) *stride_out = stride;
}

// A card's slice of the stacked experts: the up matrix's rows [begin, begin + keep), and the down matrix's columns
// [begin, begin + keep) gathered compactly per row, which is what chonk_load's ROWS and COLS splits write to the card.
// The stack holds the first n_pool experts of blk.10 in order, so a router id in [0, n_pool) indexes it as the model's
// stack would.
void pool_stack(const fnx::Tensor & t, int n_pool, bool rows_split, int begin, int keep, std::vector<uint8_t> & out,
                int64_t * stride_out) {
    const int64_t rowb = (int64_t) t.row_bytes();
    const int64_t rowb_keep = rows_split ? rowb : (int64_t) keep / 32 * 17;
    const int64_t cbyte = rows_split ? 0 : (int64_t) (begin / 32) * 17;
    const int64_t nrows_per_expert = rows_split ? (int64_t) keep : t.ne[1];
    const int64_t stride = nrows_per_expert * rowb_keep;
    out.assign((size_t) (stride * (int64_t) n_pool), 0);
    for (int e = 0; e < n_pool; ++e) {
        const uint8_t * src = t.data + (size_t) e * (size_t) t.ne[1] * (size_t) rowb + (size_t) cbyte;
        const int64_t row0 = rows_split ? (int64_t) begin : 0;
        for (int64_t r = 0; r < nrows_per_expert; ++r) {
            std::memcpy(out.data() + (size_t) (e * stride + r * rowb_keep), src + (size_t) (row0 + r) * rowb,
                        (size_t) rowb_keep);
        }
    }
    if (stride_out) *stride_out = stride;
}

// One row range of a Q8_0 tensor, the loader's ROWS slice (rows compacted, row_bytes = n_in / 32 * 34).
std::vector<uint8_t> q8_rows(const fnx::Tensor & t, int64_t row0, int64_t nrows) {
    const int64_t rb = (int64_t) t.row_bytes();
    std::vector<uint8_t> v((size_t) (rb * nrows));
    for (int64_t r = 0; r < nrows; ++r) std::memcpy(v.data() + (size_t) (r * rb), t.data + (size_t) ((row0 + r) * rb), (size_t) rb);
    return v;
}

// Every row's columns [col0, col0 + ncols), compacted, the loader's COLS slice.
std::vector<uint8_t> q8_cols(const fnx::Tensor & t, int64_t col0, int64_t ncols) {
    const int64_t rb = (int64_t) t.row_bytes();
    const int64_t cbyte = col0 / fnx::Q8_0_QK * (int64_t) sizeof(fnx::q8_0_block);
    const int64_t w = ncols / fnx::Q8_0_QK * (int64_t) sizeof(fnx::q8_0_block);
    std::vector<uint8_t> v((size_t) (w * t.nrows()));
    for (int64_t r = 0; r < t.nrows(); ++r)
        std::memcpy(v.data() + (size_t) (r * w), t.data + (size_t) (r * rb + cbyte), (size_t) w);
    return v;
}

// The two layouts' arrays must be the same floats, byte for byte.
bool same_float_array(const dev_buf & a, const dev_buf & b, size_t n, const char * what) {
    std::vector<float> ha(n), hb(n);
    ck(cudaMemcpy(ha.data(), a.p, n * sizeof(float), cudaMemcpyDeviceToHost), what);
    ck(cudaMemcpy(hb.data(), b.p, n * sizeof(float), cudaMemcpyDeviceToHost), what);
    if (std::memcmp(ha.data(), hb.data(), n * sizeof(float)) != 0) {
        fail(what);
        return false;
    }
    return true;
}

// moe_fused_packed against moe_fused on the same experts and activation: gu and y pin every expert's every row, accum
// the ten-expert mix. A difference in one block's decode or one row's chain order shows up here and nowhere else.
void check_packed(layer_fixture & raw, layer_fixture & pk, const char * label) {
    ck(cudaMemset(raw.accum.p, 0, (size_t) raw.lat * sizeof(float)), "accum zero");
    ck(cudaMemset(pk.accum.p, 0, (size_t) pk.lat * sizeof(float)), "accum zero");
    raw.fused();
    pk.fused();
    ck(cudaDeviceSynchronize(), "fused sync");
    const size_t ngu = (size_t) raw.n_ff * (size_t) raw.n_exp;
    const size_t ny = (size_t) raw.lat * (size_t) raw.n_exp;
    bool ok = same_float_array(raw.gu, pk.gu, ngu, "packed gu differs from the 17-byte read");
    ok = same_float_array(raw.y, pk.y, ny, "packed y differs from the 17-byte read") && ok;
    ok = same_float_array(raw.accum, pk.accum, (size_t) raw.lat, "packed accum differs from the 17-byte read") && ok;
    std::printf("%s: %d experts, gu %zu + y %zu + accum %d floats, byte for byte\n", label, raw.n_exp, ngu, ny,
                raw.lat);
    if (ok) std::printf("  packed == unpacked: bit-identical on every expert's rows\n");
}

// One MoE layer on two cards: both cards' two launches outstanding at once, as the forward's are, and the result is the
// slower card's time over `blocks` blocks of `reps` calls. The caller alternates the layouts, so a neighbour's load on
// the shared cards moves both alike.
double time_two_cards(layer_fixture & c0, layer_fixture & c1, int dev0, int dev1, int reps, int blocks) {
    double best = 1e30;
    for (int bl = 0; bl < blocks; ++bl) {
        cudaEvent_t a0, b0, a1, b1;
        ck(cudaSetDevice(dev0), "cudaSetDevice");
        ck(cudaEventCreate(&a0), "event");
        ck(cudaEventCreate(&b0), "event");
        ck(cudaEventRecord(a0, c0.stream), "record");
        ck(cudaSetDevice(dev1), "cudaSetDevice");
        ck(cudaEventCreate(&a1), "event");
        ck(cudaEventCreate(&b1), "event");
        ck(cudaEventRecord(a1, c1.stream), "record");
        for (int r = 0; r < reps; ++r) {
            ck(cudaSetDevice(dev0), "cudaSetDevice");
            c0.fused();
            ck(cudaSetDevice(dev1), "cudaSetDevice");
            c1.fused();
        }
        ck(cudaSetDevice(dev0), "cudaSetDevice");
        ck(cudaEventRecord(b0, c0.stream), "record");
        ck(cudaEventSynchronize(b0), "sync");
        ck(cudaSetDevice(dev1), "cudaSetDevice");
        ck(cudaEventRecord(b1, c1.stream), "record");
        ck(cudaEventSynchronize(b1), "sync");
        float m0 = 0.0f, m1 = 0.0f;
        ck(cudaSetDevice(dev0), "cudaSetDevice");
        ck(cudaEventElapsedTime(&m0, a0, b0), "elapsed");
        ck(cudaEventDestroy(a0), "event");
        ck(cudaEventDestroy(b0), "event");
        ck(cudaSetDevice(dev1), "cudaSetDevice");
        ck(cudaEventElapsedTime(&m1, a1, b1), "elapsed");
        ck(cudaEventDestroy(a1), "event");
        ck(cudaEventDestroy(b1), "event");
        best = std::min(best, (double) std::max(m0, m1) * 1000.0 / (double) reps);
    }
    return best;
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
        pool_stack(up_t, n_pool, true, 0, n_ff_card, up_card, &up_stride_card);
        pool_stack(dn_t, n_pool, false, 0, n_ff_card, down_card, &down_stride_card);

        // The same slice packed (CHONK_MOE_PACK's arena): the ten experts' output, byte for byte against the 17-byte
        // read, then both calls' time.
        std::vector<uint8_t> up_card_p, down_card_p;
        int64_t up_stride_cp = 0, down_stride_cp = 0;
        pool_stack_packed(up_t, n_pool, true, 0, n_ff_card, up_card_p, &up_stride_cp);
        pool_stack_packed(dn_t, n_pool, false, 0, n_ff_card, down_card_p, &down_stride_cp);
        if (up_card_p.size() != up_card.size() || down_card_p.size() != down_card.size() ||
            up_stride_cp != up_stride_card || down_stride_cp != down_stride_card) {
            fail("the packed slice is not the raw slice's size");
        }

        {
            layer_fixture f(n_ff_card, lat, n_exp, up_card, down_card, ids, wts, x);
            check_and_time(f, "card slice (2048 / 2048)", reps);
            if (do_sweep) sweep(f, reps / 2);
            layer_fixture pk(n_ff_card, lat, n_exp, up_card_p, down_card_p, ids, wts, x, true);
            check_packed(f, pk, "card slice, packed");
            const double t17 = min_us([&] { f.fused(); }, reps, 5);
            const double tp = min_us([&] { pk.fused(); }, reps, 5);
            const double mb = 2.0 * (double) n_ff_card * (double) lat * 17.0 / 32.0 * (double) n_exp / 1e6;
            std::printf("  one card, 10 experts, %.1f MB: 17-byte rows %.1f us (%.0f GB/s), packed %.1f us "
                        "(%.0f GB/s), %.2fx\n",
                        mb, t17, mb / t17 * 1e3, tp, mb / tp * 1e3, t17 / tp);
            // Which launch the layout moves: the up matrix's rows are 24 blocks (two LDG.E.64 a block packed, its code
            // planes only 8-byte aligned) and the down's are 64 (one LDG.E.128), so each is timed apart.
            const double u17 = min_us([&] { launch_up<fnx::MOE_FUSED_UP_WARPS, false, fnx::MOE_FUSED_UP_ROWS>(f); },
                                      reps, 5);
            const double up_ = min_us([&] { launch_up<fnx::MOE_FUSED_UP_WARPS, true, fnx::MOE_FUSED_UP_ROWS>(pk); },
                                      reps, 5);
            const double d17 = min_us([&] { launch_down<fnx::MOE_FUSED_DOWN_WARPS, false, fnx::MOE_FUSED_DOWN_ROWS>(f); },
                                      reps, 5);
            const double dp_ = min_us([&] { launch_down<fnx::MOE_FUSED_DOWN_WARPS, true, fnx::MOE_FUSED_DOWN_ROWS>(pk); },
                                      reps, 5);
            const double half = mb / 2.0;
            std::printf("  up    %6.1f / %6.1f us (%3.0f / %3.0f GB/s)   down %6.1f / %6.1f us (%3.0f / %3.0f GB/s)\n",
                        u17, up_, half / u17 * 1e3, half / up_ * 1e3, d17, dp_, half / d17 * 1e3, half / dp_ * 1e3);
        }

        // The whole expert's matrices, the shape the target names (768 -> 4096 -> 768).
        std::vector<uint8_t> up_full, down_full;
        int64_t up_stride_full = 0, down_stride_full = 0;
        pool_stack(up_t, n_pool, true, 0, n_ff_full, up_full, &up_stride_full);
        pool_stack(dn_t, n_pool, false, 0, n_ff_full, down_full, &down_stride_full);
        {
            layer_fixture f(n_ff_full, lat, n_exp, up_full, down_full, ids, wts, x);
            check_and_time(f, "whole expert (4096 / 4096)", reps);
            if (do_sweep) sweep(f, reps / 2);
        }

        // Every routed expert of the layer, this card's slice: all 512, both layouts, gu/y/accum byte for byte. The
        // ids are the whole stack (the router never picks 512 experts, but the check is then over every block of the
        // layer's expert tensors, not ten of them).
        {
            const int n_all = n_exp_t;
            std::vector<int> all_ids((size_t) n_all);
            for (int i = 0; i < n_all; ++i) all_ids[(size_t) i] = i;
            std::vector<float> all_wts((size_t) n_all, 1.0f / (float) n_all);
            std::vector<uint8_t> up_all, down_all, up_all_p, down_all_p;
            int64_t us_a = 0, ds_a = 0, us_b = 0, ds_b = 0;
            pool_stack(up_t, n_all, true, 0, n_ff_card, up_all, &us_a);
            pool_stack(dn_t, n_all, false, 0, n_ff_card, down_all, &ds_a);
            pool_stack_packed(up_t, n_all, true, 0, n_ff_card, up_all_p, &us_b);
            pool_stack_packed(dn_t, n_all, false, 0, n_ff_card, down_all_p, &ds_b);
            if (up_all_p.size() != up_all.size() || down_all_p.size() != down_all.size() || us_a != us_b || ds_a != ds_b)
                fail("the packed 512-expert stack is not the raw stack's size");
            layer_fixture a(n_ff_card, lat, n_all, up_all, down_all, all_ids, all_wts, x);
            layer_fixture b(n_ff_card, lat, n_all, up_all_p, down_all_p, all_ids, all_wts, x, true);
            check_packed(a, b, "all 512 experts, packed");

            // The decode path's pair (chonk_moe_fused2.cuh's up and down launches) on the same 512 experts: the routed
            // up rows, the per-expert down rows and the mix, byte for byte against the call above -- which is
            // moe_up_act_kernel's and moe_down_mix_kernel's arithmetic -- so this is every expert's every block
            // through both paths, not ten of them. The second launch wants the shared expert's Q8 slices as well; they
            // are this card's, and their own output (sh_gu) is checked in tools/chonk_moe_fused2_test.cu.
            {
                const size_t ngu = (size_t) n_ff_card * (size_t) n_all;
                const size_t ny = (size_t) lat * (size_t) n_all;
                dev_buf gu2((size_t) n_ff_card * (size_t) n_all * sizeof(float));
                dev_buf y2((size_t) lat * (size_t) n_all * sizeof(float));
                dev_buf acc2((size_t) lat * sizeof(float));
                dev_buf tic2((size_t) fnx::moe_down_blocks(lat) * sizeof(int));
                const std::vector<uint8_t> up_sh_b = q8_rows(g.t("blk.10.ffn_up_shexp.weight"), 0, n_ff_card);
                const std::vector<uint8_t> dn_sh_b = q8_cols(g.t("blk.10.ffn_down_shexp.weight"), 0, n_ff_card);
                const std::vector<uint8_t> lat_b = q8_rows(g.t("blk.10.ffn_latent_up.weight"), 0, fnx::ELEM_N / 2);
                dev_buf sh_up(up_sh_b.size()), sh_down(dn_sh_b.size()), sh_lat(lat_b.size());
                dev_buf sh_cur((size_t) fnx::ELEM_N * sizeof(float)), sh_gu((size_t) n_ff_card * sizeof(float));
                ck(cudaMemcpy(sh_up.p, up_sh_b.data(), up_sh_b.size(), cudaMemcpyHostToDevice), "sh up H2D");
                ck(cudaMemcpy(sh_down.p, dn_sh_b.data(), dn_sh_b.size(), cudaMemcpyHostToDevice), "sh down H2D");
                ck(cudaMemcpy(sh_lat.p, lat_b.data(), lat_b.size(), cudaMemcpyHostToDevice), "lat up H2D");
                ck(cudaMemset(sh_cur.p, 0, (size_t) fnx::ELEM_N * sizeof(float)), "cur zero");
                ck(cudaMemcpy(sh_cur.p, x.data(), (size_t) lat * sizeof(float), cudaMemcpyHostToDevice), "cur H2D");
                fnx::MoeSharedSlice s;
                s.up = sh_up.p;
                s.up_rows = n_ff_card;
                s.up_in = fnx::ELEM_N;
                s.up_x = sh_cur.as<const float>();
                s.down = sh_down.p;
                s.down_in = n_ff_card;
                s.down_out = fnx::ELEM_N;
                s.lat_up = sh_lat.p;
                s.lat_rows = fnx::ELEM_N / 2;
                s.lat_in = lat;
                s.lat_row0 = 0;
                s.gu = sh_gu.as<float>();
                fnx::moe_fused2_up(a.up.p, a.up_stride, a.ids.as<const int>(), a.x.as<const float>(),
                                   gu2.as<float>(), n_ff_card, lat, n_all, tic2.as<int>());
                fnx::moe_fused2_down(a.down.p, a.down_stride, a.ids.as<const int>(), gu2.as<const float>(),
                                     n_ff_card, a.wts.as<const float>(), y2.as<float>(), acc2.as<float>(), lat,
                                     n_all, tic2.as<int>(), s);
                ck(cudaDeviceSynchronize(), "decode pair sync");
                bool ok = same_float_array(a.gu, gu2, ngu, "decode up differs from moe_fused's gu");
                ok = same_float_array(a.y, y2, ny, "decode down differs from moe_fused's y") && ok;
                ok = same_float_array(a.accum, acc2, (size_t) lat, "decode mix differs from moe_fused's accum") && ok;
                std::printf("all %d experts, decode pair: gu %zu + y %zu + accum %d floats, byte for byte\n", n_all,
                            ngu, ny, lat);
                if (ok) std::printf("  moe_fused2's launches == moe_fused's: bit-identical on every expert's rows\n");

                // The same pair on the packed arena: every expert's up and down blocks through
                // moe_up_act_kernel's and moe_down_shared_kernel's packed readers.
                ck(cudaMemset(tic2.p, 0, tic2.bytes), "tickets zero");
                fnx::moe_fused2_up(b.up.p, b.up_stride, b.ids.as<const int>(), b.x.as<const float>(),
                                   gu2.as<float>(), n_ff_card, lat, n_all, tic2.as<int>(), nullptr, true);
                fnx::moe_fused2_down(b.down.p, b.down_stride, b.ids.as<const int>(), gu2.as<const float>(),
                                     n_ff_card, b.wts.as<const float>(), y2.as<float>(), acc2.as<float>(), lat,
                                     n_all, tic2.as<int>(), s, nullptr, true);
                ck(cudaDeviceSynchronize(), "decode pair packed sync");
                ok = same_float_array(a.gu, gu2, ngu, "decode up (packed) differs from moe_fused's gu");
                ok = same_float_array(a.y, y2, ny, "decode down (packed) differs from moe_fused's y") && ok;
                ok = same_float_array(a.accum, acc2, (size_t) lat, "decode mix (packed) differs from moe_fused's accum") &&
                     ok;
                std::printf("all %d experts, decode pair packed: gu %zu + y %zu + accum %d floats, byte for byte\n",
                            n_all, ngu, ny, lat);
                if (ok) std::printf("  moe_fused2's packed launches == moe_fused's: bit-identical on every expert's rows\n");
            }
        }

        // One MoE layer on two cards, the plan's split: card 0's rows/columns [0, 2048) and card 1's [2048, 4096), both
        // layouts, interleaved, the slower card's time.
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        if (ndev >= 2) {
            std::vector<uint8_t> up_c0, up_c1, dn_c0, dn_c1, up_c0p, up_c1p, dn_c0p, dn_c1p;
            int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            pool_stack(up_t, n_pool, true, 0, n_ff_card, up_c0, &s0);
            pool_stack(up_t, n_pool, true, n_ff_card, n_ff_card, up_c1, &s1);
            pool_stack(dn_t, n_pool, false, 0, n_ff_card, dn_c0, &s2);
            pool_stack(dn_t, n_pool, false, n_ff_card, n_ff_card, dn_c1, &s3);
            pool_stack_packed(up_t, n_pool, true, 0, n_ff_card, up_c0p, &s4);
            pool_stack_packed(up_t, n_pool, true, n_ff_card, n_ff_card, up_c1p, &s5);
            pool_stack_packed(dn_t, n_pool, false, 0, n_ff_card, dn_c0p, &s6);
            pool_stack_packed(dn_t, n_pool, false, n_ff_card, n_ff_card, dn_c1p, &s7);
            ck(cudaSetDevice(0), "cudaSetDevice");
            layer_fixture c0(n_ff_card, lat, n_exp, up_c0, dn_c0, ids, wts, x);
            ck(cudaSetDevice(0), "cudaSetDevice");
            layer_fixture c0p(n_ff_card, lat, n_exp, up_c0p, dn_c0p, ids, wts, x, true);
            ck(cudaSetDevice(1), "cudaSetDevice");
            layer_fixture c1(n_ff_card, lat, n_exp, up_c1, dn_c1, ids, wts, x);
            ck(cudaSetDevice(1), "cudaSetDevice");
            layer_fixture c1p(n_ff_card, lat, n_exp, up_c1p, dn_c1p, ids, wts, x, true);
            // the packed and 17-byte pairs must agree on both cards before their times are compared
            ck(cudaSetDevice(0), "cudaSetDevice");
            check_packed(c0, c0p, "card 0, packed");
            ck(cudaSetDevice(1), "cudaSetDevice");
            check_packed(c1, c1p, "card 1, packed");
            double t17 = 1e30, tp = 1e30;
            for (int bl = 0; bl < 5; ++bl) {
                t17 = std::min(t17, time_two_cards(c0, c1, 0, 1, reps, 1));
                tp = std::min(tp, time_two_cards(c0p, c1p, 0, 1, reps, 1));
            }
            ck(cudaSetDevice(0), "cudaSetDevice");
            const double mb = (double) n_ff_card * (double) lat * 17.0 / 32.0 * (double) n_exp / 1e6;
            std::printf("  two cards, 10 experts, %.1f MB a card: 17-byte rows %.1f us, packed %.1f us, %.2fx "
                        "(%.0f -> %.0f GB/s a card)\n",
                        mb, t17, tp, t17 / tp, mb / t17 * 1e3, mb / tp * 1e3);
        }

        // Another ten ids out of the same pool and another weight set, through the same stacks: the result follows the
        // device ids, and nothing in the call has seen the host's copy of them.
        {
            ids = pick_ids();
            for (float & w : wts) w = 0.05f + (float) (rng() % 100u) / 200.0f;
            print_ids("second id set");
            layer_fixture f(n_ff_card, lat, n_exp, up_card, down_card, ids, wts, x);
            check_and_time(f, "card slice, second ids", std::max(1, reps / 5));
            layer_fixture pk(n_ff_card, lat, n_exp, up_card_p, down_card_p, ids, wts, x, true);
            check_packed(f, pk, "card slice, second ids, packed");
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
