// Exactness and speed test for chonk_moe_fused2.cuh against the sequence chonk_forward.cu runs today.
//
// The reference is the production sequence, launch for launch, on real blk.10 weights:
//
//   part 1  moe_fused (chonk_moe_fused.cuh): moe_up_act, moe_down_mix
//   sum     the cards' 768-wide sum of the routed output (host here: one f32 add, the ring sum's arithmetic)
//   part 2  elem_rms_norm, memset upd, q8_1_quantize + q8_0_matvec_dp4a (ffn_latent_up), q8_1_quantize +
//           q8_0_matvec_dp4a (ffn_up_shexp), elem_sqrelu_clamp, q8_1_quantize + q8_0_matvec_dp4a
//           (ffn_down_shexp), k_add
//
// The candidate is moe_fused2_up + moe_fused2_down (the routed pair with the shared up appended to the second
// launch), then the same norm, then moe_shared_tail (shared down, latent up, add): 7 launches a layer against 15.
//
// The weights are the loader's slices for the plan's two-card split (ff = 2048 up rows and 2048 down columns a card,
// 1536 latent up rows) and for one card (4096 / 4096 / 3072). The routed experts are a pool of real blk.10 experts;
// the latent and the FF norm's activation are random.
//
// The three Q8 matrices run in both layouts the forward can hold them in, and both are checked and timed: ggml's
// 34-byte blocks (moe2_q8_row) and chonk_q8_pack.cuh's 32+4 arena (moe2_q8p_row, a block's 32 codes one aligned
// group). The packed fixtures are the 34-byte ones through q8_pack_host, i.e. the loader's own repack. The routed
// pair runs in both layouts too (the fixture's 17-byte stacks through moe_pack_expert_host, the loader's own repack):
// every shared/routed layout combination is checked on gu and accum through moe_fused2_up/down and moe_fused2's
// MoeLayout, and the sweep times the up's row-a-warp map against the four-row moe_up_act4_kernel in both layouts.
//
// Checks: the routed accum, the shared up's sqrelu and the final upd, all bit-identical to the reference (the routed
// accum to the per-expert loop as well), in each layout, plus the tail's two cross layouts on one card. Then the
// timings, CUDA events, interleaved and min of five blocks, each kernel in both layouts.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0
//            tools/chonk_moe_fused2_test.cu src/gguf.cpp -o bin/chonk_moe_fused2_test
// Run:   CUDA_VISIBLE_DEVICES=0 bin/chonk_moe_fused2_test [first GGUF shard] [-sweep] [-reps N]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <string>
#include <vector>

#include "../src/chonk_moe_fused2.cuh"

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif
#include "../src/gguf.hpp"

namespace {

using namespace fnx;

constexpr int N = ELEM_N;   // 3072
constexpr int LAT = 768;    // the MoE latent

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
    explicit dev_buf(size_t n) : bytes(n ? n : 1) { ck(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~dev_buf() {
        if (p) cudaFree(p);
    }
    dev_buf(dev_buf && o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; }
    dev_buf & operator=(dev_buf && o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = o.p;
            bytes = o.bytes;
            o.p = nullptr;
        }
        return *this;
    }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

__global__ void k_add_kernel(float * __restrict__ a, const float * __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

void k_add(float * a, const float * b, int n) {
    k_add_kernel<<<(n + 255) / 256, 256>>>(a, b, n);
}

__global__ void axpy_kernel(float * __restrict__ a, const float * __restrict__ y, const float * __restrict__ s,
                            int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = fmaf(y[i], *s, a[i]);
}

// min of `blocks` blocks of `reps` timed calls, in microseconds: GPU0 is shared, so a mean over one block is only as
// good as the neighbours' load.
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

// Compares two vectors; every value must be the reference's own bits (the assignment's bar), and the L2/max-error
// numbers are printed so a failure says how far off it is.
void must_match(const std::vector<float> & ref, const std::vector<float> & got, const char * what) {
    int differing = 0;
    double num = 0.0, den = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++differing;
        const double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
        max_abs = std::max(max_abs, (float) std::fabs(d));
    }
    const double l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("  %-26s bit-identical %zu/%zu, L2 rel %.3e, max abs %.3e\n", what, ref.size() - (size_t) differing,
                ref.size(), l2, (double) max_abs);
    if (differing != 0) fail(what);
}

// One row range of a Q8_0 tensor, the loader's ROWS slice (rows compacted, row_bytes = n_in / 32 * 34).
std::vector<uint8_t> q8_rows(const Tensor & t, int64_t row0, int64_t nrows) {
    const int64_t rb = (int64_t) t.row_bytes();
    std::vector<uint8_t> v((size_t) (rb * nrows));
    for (int64_t r = 0; r < nrows; ++r)
        std::memcpy(v.data() + (size_t) (r * rb), t.data + (size_t) ((row0 + r) * rb), (size_t) rb);
    return v;
}

// Every row's columns [col0, col0 + ncols), compacted, the loader's COLS slice.
std::vector<uint8_t> q8_cols(const Tensor & t, int64_t col0, int64_t ncols) {
    const int64_t rb = (int64_t) t.row_bytes();
    const int64_t cbyte = col0 / Q8_0_QK * (int64_t) sizeof(q8_0_block);
    const int64_t w = ncols / Q8_0_QK * (int64_t) sizeof(q8_0_block);
    std::vector<uint8_t> v((size_t) (w * t.nrows()));
    for (int64_t r = 0; r < t.nrows(); ++r)
        std::memcpy(v.data() + (size_t) (r * w), t.data + (size_t) (r * rb + cbyte), (size_t) w);
    return v;
}

// One slice's 34-byte rows repacked into the 32+4 arena (chonk_q8_pack.cuh): the same int8 codes, the same f16 scale
// through the same exact conversion, so the packed reader must land on the same bits as the 34-byte one.
std::vector<uint8_t> q8_pack_rows(const std::vector<uint8_t> & rows34) {
    const int64_t nblocks = (int64_t) rows34.size() / (int64_t) sizeof(q8_0_block);
    std::vector<uint8_t> v(q8_pack_bytes(nblocks));
    q8_pack_host((const q8_0_block *) rows34.data(), q8_pack_carve(v.data(), nblocks), nblocks);
    return v;
}

// A card's slice of the stacked routed experts: the up matrix's first `keep` rows, and the down matrix's first `keep`
// columns gathered compactly per row (chonk_load's ROWS and COLS slices for the plan's ff).
void pool_stack(const Tensor & t, int n_pool, bool rows_split, int keep, std::vector<uint8_t> & out,
                int64_t * stride_out) {
    const int64_t rowb = (int64_t) t.row_bytes();
    const int64_t rowb_keep = rows_split ? rowb : (int64_t) keep / 32 * 17;
    const int64_t nrows_per_expert = rows_split ? (int64_t) keep : t.ne[1];
    const int64_t stride = nrows_per_expert * rowb_keep;
    out.assign((size_t) (stride * (int64_t) n_pool), 0);
    for (int e = 0; e < n_pool; ++e) {
        const uint8_t * src = t.data + (size_t) e * (size_t) t.ne[1] * (size_t) rowb;
        for (int64_t r = 0; r < nrows_per_expert; ++r)
            std::memcpy(out.data() + (size_t) (e * stride + r * rowb_keep), src + (size_t) (r * rowb),
                        (size_t) rowb_keep);
    }
    if (stride_out) *stride_out = stride;
}

// Everything one card holds for this layer.
struct card_fixture {
    int ff = 0;          // this card's up rows and down columns
    int lat_rows = 0;    // this card's latent up rows
    int lat_row0 = 0;
    int n_exp = 0;

    int64_t up_stride = 0, down_stride = 0;
    dev_buf up, down;    // the routed experts' stack, ggml's 17-byte blocks
    dev_buf up_p, down_p;  // the same stack in chonk_moe_pack.hpp's code/scale planes
    dev_buf sh_up, sh_down, lat_up, routed_norm;
    dev_buf sh_up_p, sh_down_p, lat_up_p;   // the same three rows in chonk_q8_pack.cuh's 32+4 arena
    dev_buf ids, wts, latent, cur;
    dev_buf gu_ref, gu_lat, gu_cand, sh_ref, ln, xq;
    dev_buf upd_ref, upd_cand, accum_ref, accum_cand, accum_loop;
    dev_buf gu_routed, y, tickets;
    dev_buf gu_routed2, y2, tickets2;

    card_fixture(const Gguf & g, int card, int ncard, int ne, const std::vector<int> & ids_in,
                 const std::vector<float> & wts_in, const std::vector<float> & latent_in,
                 const std::vector<float> & cur_in, const std::vector<uint8_t> & up_bytes,
                 const std::vector<uint8_t> & down_bytes, int64_t us, int64_t ds)
        : ff((int) g.t("blk.10.ffn_up_shexp.weight").ne[1] / ncard),
          lat_rows(N / ncard),
          lat_row0(card * (N / ncard)),
          n_exp(ne),
          up_stride(us),
          down_stride(ds),
          up(up_bytes.size()),
          down(down_bytes.size()),
          up_p(up_bytes.size()),
          down_p(down_bytes.size()),
          sh_up((size_t) ff * (size_t) (N / Q8_0_QK) * sizeof(q8_0_block)),
          sh_down((size_t) N * (size_t) (ff / Q8_0_QK) * sizeof(q8_0_block)),
          lat_up((size_t) lat_rows * (size_t) (LAT / Q8_0_QK) * sizeof(q8_0_block)),
          routed_norm((size_t) LAT * sizeof(float)),
          sh_up_p(q8_pack_bytes((int64_t) ff * (N / Q8_0_QK))),
          sh_down_p(q8_pack_bytes((int64_t) N * (ff / Q8_0_QK))),
          lat_up_p(q8_pack_bytes((int64_t) lat_rows * (LAT / Q8_0_QK))),
          ids((size_t) ne * sizeof(int)),
          wts((size_t) ne * sizeof(float)),
          latent((size_t) LAT * sizeof(float)),
          cur((size_t) N * sizeof(float)),
          gu_ref((size_t) ff * sizeof(float)),
          gu_lat((size_t) ff * sizeof(float)),
          gu_cand((size_t) ff * sizeof(float)),
          sh_ref((size_t) N * sizeof(float)),
          ln((size_t) LAT * sizeof(float)),
          xq((size_t) (N / Q8_0_QK) * sizeof(q8_1_block)),
          upd_ref((size_t) N * sizeof(float)),
          upd_cand((size_t) N * sizeof(float)),
          accum_ref((size_t) LAT * sizeof(float)),
          accum_cand((size_t) LAT * sizeof(float)),
          accum_loop((size_t) LAT * sizeof(float)),
          gu_routed((size_t) ne * (size_t) ff * sizeof(float)),
          y((size_t) ne * LAT * sizeof(float)),
          tickets((size_t) moe_down_blocks(LAT) * sizeof(int)),
          gu_routed2((size_t) ne * (size_t) ff * sizeof(float)),
          y2((size_t) ne * LAT * sizeof(float)),
          tickets2((size_t) moe_down_blocks(LAT) * sizeof(int)) {
        const std::vector<uint8_t> sh_up_b = q8_rows(g.t("blk.10.ffn_up_shexp.weight"), (int64_t) card * ff, ff);
        const std::vector<uint8_t> sh_down_b = q8_cols(g.t("blk.10.ffn_down_shexp.weight"), (int64_t) card * ff, ff);
        const std::vector<uint8_t> lat_b = q8_rows(g.t("blk.10.ffn_latent_up.weight"), lat_row0, lat_rows);
        if (sh_up_b.size() != sh_up.bytes) fail("up_shexp slice size");
        if (sh_down_b.size() != sh_down.bytes) fail("down_shexp slice size");
        if (lat_b.size() != lat_up.bytes) fail("latent_up slice size");
        const std::vector<uint8_t> sh_up_p_b = q8_pack_rows(sh_up_b);
        const std::vector<uint8_t> sh_down_p_b = q8_pack_rows(sh_down_b);
        const std::vector<uint8_t> lat_p_b = q8_pack_rows(lat_b);
        if (sh_up_p_b.size() != sh_up_p.bytes) fail("packed up_shexp slice size");
        if (sh_down_p_b.size() != sh_down_p.bytes) fail("packed down_shexp slice size");
        if (lat_p_b.size() != lat_up_p.bytes) fail("packed latent_up slice size");

        ck(cudaMemcpy(up.p, up_bytes.data(), up_bytes.size(), cudaMemcpyHostToDevice), "up H2D");
        ck(cudaMemcpy(down.p, down_bytes.data(), down_bytes.size(), cudaMemcpyHostToDevice), "down H2D");
        // The same stack through the loader's own repack: an expert's rows * nb code groups ascending, then its
        // scales, so up_p/down_p are exactly what chonk_load.cu stages for a plan marked CHONK_MOE_PACK.
        {
            std::vector<uint8_t> up_pb(up_bytes.size()), down_pb(down_bytes.size());
            const int up_nb = LAT / MXFP4_QK, down_nb = ff / MXFP4_QK;
            const int up_pool = (int) (up_bytes.size() / (size_t) up_stride);
            const int down_pool = (int) (down_bytes.size() / (size_t) down_stride);
            for (int e = 0; e < up_pool; ++e) {
                moe_pack_expert_host(up_pb.data() + (size_t) e * (size_t) up_stride,
                                     up_bytes.data() + (size_t) e * (size_t) up_stride, (size_t) up_nb * 17, up_nb,
                                     ff);
            }
            for (int e = 0; e < down_pool; ++e) {
                moe_pack_expert_host(down_pb.data() + (size_t) e * (size_t) down_stride,
                                     down_bytes.data() + (size_t) e * (size_t) down_stride, (size_t) down_nb * 17,
                                     down_nb, LAT);
            }
            ck(cudaMemcpy(up_p.p, up_pb.data(), up_pb.size(), cudaMemcpyHostToDevice), "up packed H2D");
            ck(cudaMemcpy(down_p.p, down_pb.data(), down_pb.size(), cudaMemcpyHostToDevice), "down packed H2D");
        }
        ck(cudaMemcpy(sh_up.p, sh_up_b.data(), sh_up_b.size(), cudaMemcpyHostToDevice), "sh up H2D");
        ck(cudaMemcpy(sh_down.p, sh_down_b.data(), sh_down_b.size(), cudaMemcpyHostToDevice), "sh down H2D");
        ck(cudaMemcpy(lat_up.p, lat_b.data(), lat_b.size(), cudaMemcpyHostToDevice), "lat up H2D");
        ck(cudaMemcpy(sh_up_p.p, sh_up_p_b.data(), sh_up_p_b.size(), cudaMemcpyHostToDevice), "packed sh up H2D");
        ck(cudaMemcpy(sh_down_p.p, sh_down_p_b.data(), sh_down_p_b.size(), cudaMemcpyHostToDevice),
           "packed sh down H2D");
        ck(cudaMemcpy(lat_up_p.p, lat_p_b.data(), lat_p_b.size(), cudaMemcpyHostToDevice), "packed lat up H2D");
        ck(cudaMemcpy(routed_norm.p, g.t("blk.10.ffn_routed_norm.weight").data, (size_t) LAT * sizeof(float),
                      cudaMemcpyHostToDevice), "routed norm H2D");
        ck(cudaMemcpy(ids.p, ids_in.data(), ids_in.size() * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), wts_in.size() * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(latent.p, latent_in.data(), latent_in.size() * sizeof(float), cudaMemcpyHostToDevice),
           "latent H2D");
        ck(cudaMemcpy(cur.p, cur_in.data(), cur_in.size() * sizeof(float), cudaMemcpyHostToDevice), "cur H2D");
        ck(cudaMemset(tickets.p, 0, tickets.bytes), "tickets zero");
        ck(cudaMemset(tickets2.p, 0, tickets2.bytes), "tickets2 zero");
    }

    MoeFusedScratch scratch() const { return {gu_routed.as<float>(), y.as<float>(), tickets.as<int>()}; }
    MoeFusedScratch scratch2() const { return {gu_routed2.as<float>(), y2.as<float>(), tickets2.as<int>()}; }

    // The slice in either layout: `packed` picks the 32+4 arena, false the loader's 34-byte rows.
    MoeSharedSlice shared(bool packed = false) const {
        MoeSharedSlice s;
        s.up_packed = packed;
        s.down_packed = packed;
        s.lat_packed = packed;
        s.up = packed ? sh_up_p.p : sh_up.p;
        s.up_rows = ff;
        s.up_in = N;
        s.up_x = cur.as<const float>();
        s.down = packed ? sh_down_p.p : sh_down.p;
        s.down_in = ff;
        s.down_out = N;
        s.lat_up = packed ? lat_up_p.p : lat_up.p;
        s.lat_rows = lat_rows;
        s.lat_in = LAT;
        s.lat_row0 = lat_row0;
        s.gu = gu_cand.as<float>();
        return s;
    }

    // The production part 1.
    void ref_part1() const {
        moe_fused(up.p, up_stride, down.p, down_stride, ff, LAT, ids.as<const int>(), wts.as<const float>(), n_exp,
                  latent.as<const float>(), accum_ref.as<float>(), scratch());
    }

    // The loop the fused pair replaced: ids to the host, one memset, per expert up, sqrelu, down, axpy.
    void ref_loop() const {
        int ids_h[64] = {};
        ck(cudaMemcpy(ids_h, ids.p, (size_t) n_exp * sizeof(int), cudaMemcpyDeviceToHost), "ids D2H");
        ck(cudaMemset(accum_loop.p, 0, (size_t) LAT * sizeof(float)), "accum zero");
        for (int k = 0; k < n_exp; ++k) {
            mxfp4_matvec_half2((const mxfp4_block *) ((const uint8_t *) up.p + (size_t) ids_h[k] * (size_t) up_stride),
                               latent.as<const float>(), gu_lat.as<float>(), ff, LAT);
            elem_sqrelu_clamp(gu_lat.as<const float>(), gu_lat.as<float>(), ff);
            mxfp4_matvec_half2(
                    (const mxfp4_block *) ((const uint8_t *) down.p + (size_t) ids_h[k] * (size_t) down_stride),
                    gu_lat.as<const float>(), sh_ref.as<float>(), LAT, ff);
            axpy_kernel<<<(LAT + 255) / 256, 256>>>(accum_loop.as<float>(), sh_ref.as<const float>(),
                                                    wts.as<const float>() + k, LAT);
        }
    }

    // The reference's shared up, its own three launches: quantize cur, the matvec, the sqrelu.
    void ref_shared_up() const {
        q8_1_quantize(cur.as<const float>(), xq.as<q8_1_block>(), N);
        q8_0_matvec_dp4a((const q8_0_block *) sh_up.p, xq.as<q8_1_block>(), gu_ref.as<float>(), ff, N);
        elem_sqrelu_clamp(gu_ref.as<const float>(), gu_ref.as<float>(), ff);
    }

    // Part 2 of the reference: ten launches, the norm through the add.
    void ref_part2(const float * upd_sum) {
        elem_rms_norm(upd_sum, routed_norm.as<const float>(), ln.as<float>(), 1, LAT);
        ck(cudaMemset(upd_ref.p, 0, (size_t) N * sizeof(float)), "memset upd");
        q8_1_quantize(ln.as<const float>(), xq.as<q8_1_block>(), LAT);
        q8_0_matvec_dp4a((const q8_0_block *) lat_up.p, xq.as<q8_1_block>(), upd_ref.as<float>() + lat_row0, lat_rows,
                         LAT);
        q8_1_quantize(cur.as<const float>(), xq.as<q8_1_block>(), N);
        q8_0_matvec_dp4a((const q8_0_block *) sh_up.p, xq.as<q8_1_block>(), gu_lat.as<float>(), ff, N);
        elem_sqrelu_clamp(gu_lat.as<const float>(), gu_lat.as<float>(), ff);
        q8_1_quantize(gu_lat.as<const float>(), xq.as<q8_1_block>(), ff);
        q8_0_matvec_dp4a((const q8_0_block *) sh_down.p, xq.as<q8_1_block>(), sh_ref.as<float>(), N, ff);
        k_add(upd_ref.as<float>(), sh_ref.as<const float>(), N);
    }

    // The candidate's part 1: the fused pair, the shared up in its second launch.
    void cand_part1(bool shared_packed, bool routed_packed) {
        MoeSharedSlice s = shared(shared_packed);
        const void * uw = routed_packed ? up_p.p : up.p;
        const void * dw = routed_packed ? down_p.p : down.p;
        moe_fused2_up(uw, up_stride, ids.as<const int>(), latent.as<const float>(), gu_routed2.as<float>(), ff, LAT,
                      n_exp, tickets2.as<int>(), nullptr, routed_packed);
        moe_fused2_down(dw, down_stride, ids.as<const int>(), gu_routed2.as<const float>(), ff, wts.as<const float>(),
                        y2.as<float>(), accum_cand.as<float>(), LAT, n_exp, tickets2.as<int>(), s, nullptr,
                        routed_packed);
    }

    // The packed stacks through chonk_moe_fused.cuh's own pair, which the fused test pins to the 17-byte read for
    // every expert: a mismatch here would mean the fixture's packed bytes, not the decode kernels.
    void ref_part1_packed() const {
        moe_fused_packed(up_p.p, up_stride, down_p.p, down_stride, ff, LAT, ids.as<const int>(), wts.as<const float>(),
                         n_exp, latent.as<const float>(), accum_cand.as<float>(), scratch2());
    }

    // The whole pair through moe_fused2's layout argument, so the shipped entry point's dispatch is checked too.
    void cand_pair_layout(MoeLayout lay) {
        MoeSharedSlice s = shared(false);
        const void * uw = lay.up ? up_p.p : up.p;
        const void * dw = lay.down ? down_p.p : down.p;
        moe_fused2(uw, up_stride, dw, down_stride, ff, LAT, ids.as<const int>(), wts.as<const float>(), n_exp,
                   latent.as<const float>(), accum_cand.as<float>(), scratch2(), s, nullptr, lay);
    }

    // The tail's two activations quantized per block inside it: the shipped path (staging gu out of the tail measured a
    // loss on the shipped 34-byte weights -- chonk_moe_fused2.cuh's paragraph on the tail's spend has the numbers).
    void cand_part2(const float * upd_sum, bool packed) {
        MoeSharedSlice s = shared(packed);
        elem_rms_norm(upd_sum, routed_norm.as<const float>(), ln.as<float>(), 1, LAT);
        moe_shared_tail(s, ln.as<const float>(), upd_cand.as<float>(), N);
    }
};

// One (warps, rows a warp) shape of one kernel: the sweep's timing and its check both go through these.
struct shape {
    const char * name;
    int w, r;  // warps a block, rows a warp
};

template <int W, int R, bool PACKED = false>
void launch_up(const card_fixture & f, float * gu) {
    const void * w = PACKED ? f.up_p.p : f.up.p;
    moe_up_act_kernel<W, R, PACKED><<<dim3((f.ff + W * R - 1) / (W * R), 1, f.n_exp), 32 * W,
                                     mxfp4_half2_smem(LAT)>>>(
            (const uint8_t *) w, f.up_stride, f.ids.as<const int>(), f.latent.as<const float>(), gu, f.ff, LAT,
            f.tickets2.as<int>(), moe_down_blocks(LAT));
}

// The decode path's four-row shape (moe_up_act4_kernel): eight warps, four rows a warp.
template <int W, bool PACKED = false>
void launch_up4(const card_fixture & f, float * gu) {
    const void * w = PACKED ? f.up_p.p : f.up.p;
    const unsigned blocks = (unsigned) ((f.ff + W * 4 - 1) / (W * 4));
    moe_up_act4_kernel<W, PACKED><<<dim3(blocks, 1, f.n_exp), 32 * W, mxfp4_half2_smem(LAT)>>>(
            (const uint8_t *) w, f.up_stride, f.ids.as<const int>(), f.latent.as<const float>(), gu, f.ff, LAT,
            f.tickets2.as<int>(), moe_down_blocks(LAT));
}

template <int W, int R, bool UP_PACKED, bool DOWN_PACKED = false>
void launch_down_p(const card_fixture & f, const MoeSharedSlice & s, float * y, float * accum, int * tickets,
                   float * sh_gu) {
    const int nb_routed = (LAT + W * R - 1) / (W * R);
    const unsigned blocks = (unsigned) (nb_routed * f.n_exp + (s.up_rows + W - 1) / W);
    const void * dw = DOWN_PACKED ? f.down_p.p : f.down.p;
    moe_down_shared_kernel<W, R, UP_PACKED, DOWN_PACKED>
            <<<blocks, 32 * W, moe2_down_smem(f.ff, s.up_in, UP_PACKED)>>>(
                    (const uint8_t *) dw, f.down_stride, f.ids.as<const int>(), f.gu_routed2.as<const float>(), f.ff,
                    f.wts.as<const float>(), y, accum, LAT, f.ff, f.n_exp, tickets, nb_routed,
                    (const uint8_t *) s.up, s.up_rows, s.up_in, s.up_x, sh_gu);
}

template <int W, int R>
void launch_down(const card_fixture & f, const MoeSharedSlice & s, float * y, float * accum, int * tickets,
                 float * sh_gu, bool packed, bool routed_packed = false) {
    if (packed) {
        if (routed_packed) launch_down_p<W, R, true, true>(f, s, y, accum, tickets, sh_gu);
        else launch_down_p<W, R, true, false>(f, s, y, accum, tickets, sh_gu);
    } else if (routed_packed) {
        launch_down_p<W, R, false, true>(f, s, y, accum, tickets, sh_gu);
    } else {
        launch_down_p<W, R, false, false>(f, s, y, accum, tickets, sh_gu);
    }
}

template <int W, int R, bool DOWN_PACKED, bool LAT_PACKED>
void launch_tail_p(const card_fixture & f, const MoeSharedSlice & s, float * upd) {
    moe_shared_tail_kernel<W, R, DOWN_PACKED, LAT_PACKED>
            <<<(N + W * R - 1) / (W * R), 32 * W, moe2_tail_smem(s.down_in, s.lat_in, DOWN_PACKED, LAT_PACKED)>>>(
                    (const uint8_t *) s.down, s.down_in / Q8_0_QK, (const uint8_t *) s.lat_up,
                    s.lat_in / Q8_0_QK, s.gu, f.ln.as<const float>(), N, s.lat_row0, s.lat_rows, upd);
}

template <int W, int R>
void launch_tail(const card_fixture & f, const MoeSharedSlice & s, float * upd, bool packed) {
    if (packed) {
        launch_tail_p<W, R, true, true>(f, s, upd);
    } else {
        launch_tail_p<W, R, false, false>(f, s, upd);
    }
}

void run_up(const shape & c, const card_fixture & f, float * gu) {
    switch (c.w * 10 + c.r) {
        case 41: launch_up<4, 1>(f, gu); break;
        case 81: launch_up<8, 1>(f, gu); break;
        case 82: launch_up<8, 2>(f, gu); break;
        case 161: launch_up<16, 1>(f, gu); break;
        case 162: launch_up<16, 2>(f, gu); break;
        case 83: launch_up<8, 3>(f, gu); break;
    }
}

void run_down(const shape & c, const card_fixture & f, const MoeSharedSlice & s, float * y, float * accum,
              int * tickets, float * sh_gu, bool packed) {
    switch (c.w * 10 + c.r) {
        case 81: launch_down<8, 1>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 82: launch_down<8, 2>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 161: launch_down<16, 1>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 162: launch_down<16, 2>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 163: launch_down<16, 3>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 164: launch_down<16, 4>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 166: launch_down<16, 6>(f, s, y, accum, tickets, sh_gu, packed); break;
        case 323: launch_down<32, 3>(f, s, y, accum, tickets, sh_gu, packed); break;
    }
}

void run_tail(const shape & c, const card_fixture & f, const MoeSharedSlice & s, float * upd, bool packed) {
    switch (c.w * 10 + c.r) {
        case 81: launch_tail<8, 1>(f, s, upd, packed); break;
        case 82: launch_tail<8, 2>(f, s, upd, packed); break;
        case 161: launch_tail<16, 1>(f, s, upd, packed); break;
        case 162: launch_tail<16, 2>(f, s, upd, packed); break;
        case 321: launch_tail<32, 1>(f, s, upd, packed); break;
        case 322: launch_tail<32, 2>(f, s, upd, packed); break;
        case 163: launch_tail<16, 3>(f, s, upd, packed); break;
        case 164: launch_tail<16, 4>(f, s, upd, packed); break;
    }
}

// Round robin over a variant table: every round runs every variant once, so the shared card's neighbours land on all of
// them alike, and the minimum over the rounds is the variant's number.
struct rr_timer {
    cudaEvent_t a, b;
    std::vector<std::pair<const char *, std::function<void()>>> fns;
    std::vector<double> best;
    rr_timer() {
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&b), "event");
    }
    ~rr_timer() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    void add(const char * name, std::function<void()> f) {
        fns.emplace_back(name, std::move(f));
        best.push_back(1e30);
    }
    void run(int rounds) {
        for (auto & f : fns) f.second();
        ck(cudaDeviceSynchronize(), "rr warm");
        for (int r = 0; r < rounds; ++r) {
            for (size_t i = 0; i < fns.size(); ++i) {
                ck(cudaEventRecord(a), "record");
                fns[i].second();
                ck(cudaEventRecord(b), "record");
                ck(cudaEventSynchronize(b), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
                best[i] = std::min(best[i], (double) ms * 1000.0);
            }
        }
    }
    void print(const char * kernel, double mb) const {
        std::printf("   %-24s", kernel);
        for (size_t i = 0; i < fns.size(); ++i)
            std::printf("  %s %.1f/%.0f", fns[i].first, best[i], mb / best[i] * 1e3);
        std::printf("   (us / GB/s; %.2f MB a call)\n", mb);
    }
};

std::vector<float> read(const dev_buf & b, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), b.p, n * sizeof(float), cudaMemcpyDeviceToHost), "read");
    return v;
}

void check_and_time(std::vector<card_fixture> & cards, const char * label, int reps, bool sweep) {
    const int n = (int) cards.size();
    std::printf("\n%s: %d card(s), ff %d, %d experts\n", label, n, cards[0].ff, cards[0].n_exp);

    // part 1: the candidate's pair in each layout (the loader's 34-byte rows and the packed 32+4 arena), then the
    // reference's shared up (its own buffers), then the loop and the production pair on theirs.
    for (int laid = 0; laid < 2; ++laid) {
        const bool packed = laid == 1;
        for (int c = 0; c < n; ++c) cards[(size_t) c].cand_part1(packed, false);
        ck(cudaDeviceSynchronize(), "cand part1 sync");
        for (int c = 0; c < n; ++c) {
            if (laid == 0) std::printf(" card %d:\n", c);
            cards[(size_t) c].ref_shared_up();
            ck(cudaDeviceSynchronize(), "shared up sync");
            must_match(read(cards[(size_t) c].gu_ref, (size_t) cards[(size_t) c].ff),
                       read(cards[(size_t) c].gu_cand, (size_t) cards[(size_t) c].ff),
                       packed ? "shared up + sqrelu, packed" : "shared up + sqrelu, 34-byte");
        }
    }
    for (int c = 0; c < n; ++c) cards[(size_t) c].ref_loop();
    ck(cudaDeviceSynchronize(), "loop sync");
    for (int c = 0; c < n; ++c) cards[(size_t) c].ref_part1();
    ck(cudaDeviceSynchronize(), "ref part1 sync");
    for (int c = 0; c < n; ++c) {
        must_match(read(cards[(size_t) c].accum_loop, LAT), read(cards[(size_t) c].accum_ref, LAT),
                   "routed: pair vs loop");
        must_match(read(cards[(size_t) c].accum_ref, LAT), read(cards[(size_t) c].accum_cand, LAT),
                   "routed: cand vs pair");
    }
    // The fixture's packed stacks through moe_fused_packed first: gu and accum must be the 17-byte pair's bits.
    for (int c = 0; c < n; ++c) cards[(size_t) c].ref_part1_packed();
    ck(cudaDeviceSynchronize(), "moe_fused_packed sync");
    for (int c = 0; c < n; ++c) {
        must_match(read(cards[(size_t) c].gu_routed, (size_t) cards[(size_t) c].n_exp * cards[(size_t) c].ff),
                   read(cards[(size_t) c].gu_routed2, (size_t) cards[(size_t) c].n_exp * cards[(size_t) c].ff),
                   "fixture packed gu vs 17-byte pair");
        must_match(read(cards[(size_t) c].accum_ref, LAT), read(cards[(size_t) c].accum_cand, LAT),
                   "fixture packed accum vs 17-byte pair");
    }
    // The routed pair's own layout: both matrices' packed planes against the 17-byte read, the up's gu and the
    // down's mix. The four combinations are the launcher's route through moe_fused2_up/down and its dispatch.
    for (int pc = 0; pc < 2; ++pc) {
        for (int rc = 0; rc < 2; ++rc) {
            for (int c = 0; c < n; ++c) cards[(size_t) c].cand_part1(pc != 0, rc != 0);
            ck(cudaDeviceSynchronize(), "cand routed layout sync");
            for (int c = 0; c < n; ++c) {
                char tag[80];
                std::snprintf(tag, sizeof tag, "routed: gu %s/%s", rc ? "packed" : "17-byte",
                              pc ? "shared packed" : "shared 34");
                must_match(read(cards[(size_t) c].gu_routed,
                                (size_t) cards[(size_t) c].n_exp * cards[(size_t) c].ff),
                           read(cards[(size_t) c].gu_routed2,
                                (size_t) cards[(size_t) c].n_exp * cards[(size_t) c].ff),
                           tag);
                std::snprintf(tag, sizeof tag, "routed: accum %s/%s", rc ? "packed" : "17-byte",
                              pc ? "shared packed" : "shared 34");
                must_match(read(cards[(size_t) c].accum_ref, LAT), read(cards[(size_t) c].accum_cand, LAT), tag);
            }
        }
    }
    // ... and the same through moe_fused2's MoeLayout argument.
    for (int laid = 0; laid < 4; ++laid) {
        const MoeLayout lay{(laid & 1) != 0, ((laid >> 1) & 1) != 0};
        for (int c = 0; c < n; ++c) cards[(size_t) c].cand_pair_layout(lay);
        ck(cudaDeviceSynchronize(), "moe_fused2 layout sync");
        for (int c = 0; c < n; ++c) {
            must_match(read(cards[(size_t) c].accum_ref, LAT), read(cards[(size_t) c].accum_cand, LAT),
                       "routed: moe_fused2 layout vs pair");
        }
    }

    // the cards' 768-wide sum, then part 2 on both paths
    std::vector<float> sum((size_t) LAT, 0.0f);
    for (int c = 0; c < n; ++c) {
        const std::vector<float> part = read(cards[(size_t) c].accum_cand, LAT);
        for (int i = 0; i < LAT; ++i) sum[(size_t) i] = (float) (sum[(size_t) i] + part[(size_t) i]);
    }
    dev_buf upd_sum((size_t) N * sizeof(float));
    ck(cudaMemset(upd_sum.p, 0, (size_t) N * sizeof(float)), "upd zero");
    ck(cudaMemcpy(upd_sum.p, sum.data(), (size_t) LAT * sizeof(float), cudaMemcpyHostToDevice), "sum H2D");
    for (int c = 0; c < n; ++c) cards[(size_t) c].ref_part2(upd_sum.as<const float>());
    ck(cudaDeviceSynchronize(), "part2 sync");
    std::vector<std::vector<float>> upd_refs((size_t) n);
    for (int c = 0; c < n; ++c) upd_refs[(size_t) c] = read(cards[(size_t) c].upd_ref, N);
    for (int laid = 0; laid < 2; ++laid) {
        const bool packed = laid == 1;
        for (int c = 0; c < n; ++c) cards[(size_t) c].cand_part2(upd_sum.as<const float>(), packed);
        ck(cudaDeviceSynchronize(), "part2 cand sync");
        for (int c = 0; c < n; ++c) {
            must_match(upd_refs[(size_t) c], read(cards[(size_t) c].upd_cand, N),
                       packed ? "upd: cand vs ref, packed" : "upd: cand vs ref, 34-byte");
        }
    }
    // the tail's cross layouts, on card 0: the packed down with the 34-byte latent up and the other way round (the
    // four instantiations the launcher can pick), each against the same reference.
    {
        card_fixture & f = cards[0];
        const MoeSharedSlice s34 = f.shared(false), spk = f.shared(true);
        MoeSharedSlice mix = spk;
        mix.lat_packed = false;
        mix.lat_up = s34.lat_up;
        mix.lat_in = s34.lat_in;
        moe_shared_tail(mix, f.ln.as<const float>(), f.upd_cand.as<float>(), N);
        mix = s34;
        mix.down_packed = true;
        mix.down = spk.down;
        mix.down_in = spk.down_in;
        mix.down_out = spk.down_out;
        moe_shared_tail(mix, f.ln.as<const float>(), f.upd_cand.as<float>(), N);
        ck(cudaDeviceSynchronize(), "mixed tail sync");
        must_match(upd_refs[0], read(f.upd_cand, N), "upd: mixed layouts vs ref");
    }

    // timings: each path in both layouts, so the packed reader's effect on each kernel is its own pair of numbers
    for (int c = 0; c < n; ++c) {
        card_fixture & f = cards[(size_t) c];
        const MoeSharedSlice s34 = f.shared(false), spk = f.shared(true);
        const double t_ref2 = min_us([&] { f.ref_part2(upd_sum.as<const float>()); }, reps, 5);
        const double t_cand2_34 = min_us([&] { f.cand_part2(upd_sum.as<const float>(), false); }, reps, 5);
        const double t_cand2_pk = min_us([&] { f.cand_part2(upd_sum.as<const float>(), true); }, reps, 5);
        const double t_norm = min_us([&] {
            elem_rms_norm(upd_sum.as<const float>(), f.routed_norm.as<const float>(), f.ln.as<float>(), 1, LAT);
        }, reps, 5);
        const double t_tail_34 = min_us([&] {
            moe_shared_tail(s34, f.ln.as<const float>(), f.upd_cand.as<float>(), N);
        }, reps, 5);
        const double t_tail_pk = min_us([&] {
            moe_shared_tail(spk, f.ln.as<const float>(), f.upd_cand.as<float>(), N);
        }, reps, 5);
        const double t_up_pair = min_us([&] { f.ref_shared_up(); }, reps, 5);
        const double t_pair_ref = min_us([&] { f.ref_part1(); }, reps, 5);
        const double t_pair_34 = min_us([&] { f.cand_part1(false, false); }, reps, 5);
        const double t_pair_pk = min_us([&] { f.cand_part1(true, false); }, reps, 5);
        const double t_pair_34_rpk = min_us([&] { f.cand_part1(false, true); }, reps, 5);
        const double t_pair_pk_rpk = min_us([&] { f.cand_part1(true, true); }, reps, 5);
        const double t_up17 = min_us([&] { launch_up<MOE_FUSED_UP_WARPS, MOE_FUSED_UP_ROWS>(f, f.gu_routed2.as<float>()); },
                                     reps, 5);
        const double t_uppk = min_us(
                [&] { launch_up<MOE_FUSED_UP_WARPS, MOE_FUSED_UP_ROWS, true>(f, f.gu_routed2.as<float>()); }, reps, 5);
        const double t_up4 = min_us([&] { launch_up4<MOE_FUSED_UP4_WARPS>(f, f.gu_routed2.as<float>()); }, reps, 5);
        const double t_up4pk =
                min_us([&] { launch_up4<MOE_FUSED_UP4_WARPS, true>(f, f.gu_routed2.as<float>()); }, reps, 5);
        const double t_dn17 = min_us(
                [&] {
                    launch_down_p<MOE_FUSED_DOWN_WARPS, MOE_FUSED_DOWN_ROWS, false, false>(
                            f, s34, f.y2.as<float>(), f.accum_cand.as<float>(), f.tickets2.as<int>(),
                            f.gu_cand.as<float>());
                },
                reps, 5);
        const double t_dnpk = min_us(
                [&] {
                    launch_down_p<MOE_FUSED_DOWN_WARPS, MOE_FUSED_DOWN_ROWS, false, true>(
                            f, s34, f.y2.as<float>(), f.accum_cand.as<float>(), f.tickets2.as<int>(),
                            f.gu_cand.as<float>());
                },
                reps, 5);
        // the weights these launches read: a 34-byte block a 32 values, or the arena's 36
        const double tail_vals = (double) N * f.ff + (double) f.lat_rows * LAT;
        const double all_vals = tail_vals + (double) f.ff * N;
        const double tail_mb34 = tail_vals / Q8_0_QK * 34.0 / 1e6, tail_mbpk = tail_vals / Q8_0_QK * 36.0 / 1e6;
        const double all_mb34 = all_vals / Q8_0_QK * 34.0 / 1e6, all_mbpk = all_vals / Q8_0_QK * 36.0 / 1e6;
        // the routed pair's own bytes: ten experts of an up slice (ff rows x LAT values) and a down slice (LAT rows x
        // ff columns), 17 bytes a 32-value block in either layout
        const double up_mb = 10.0 * (double) f.ff * (double) (LAT / 32) * 17.0 / 1e6;
        const double dn_mb = 10.0 * (double) LAT * (double) (f.ff / 32) * 17.0 / 1e6;
        const double sh_up_mb = (double) f.ff * N / Q8_0_QK * 34.0 / 1e6;
        std::printf(" card %d: tail %.1f -> %.1f us (%.2f/%.2f MB: %.0f -> %.0f GB/s); part 2 %.1f -> %.1f (was "
                    "%.1f); part 1 %.1f -> %.1f (was %.1f); norm %.1f\n",
                    c, t_tail_34, t_tail_pk, tail_mb34, tail_mbpk, tail_mb34 / t_tail_34 * 1e3,
                    tail_mbpk / t_tail_pk * 1e3, t_cand2_34, t_cand2_pk, t_ref2, t_pair_34, t_pair_pk, t_pair_ref,
                    t_norm);
        std::printf("         routed up %.2f MB: 17-byte %.1f [%.0f] packed %.1f [%.0f] four-row %.1f [%.0f] "
                    "four-row packed %.1f [%.0f] us; down+shared-up %.2f MB: 17-byte %.1f [%.0f] packed %.1f "
                    "[%.0f] us; pair 17 %.1f, up-packed %.1f, shared-packed %.1f, both %.1f us\n",
                    up_mb, t_up17, up_mb / t_up17 * 1e3, t_uppk, up_mb / t_uppk * 1e3, t_up4, up_mb / t_up4 * 1e3,
                    t_up4pk, up_mb / t_up4pk * 1e3, dn_mb + sh_up_mb, t_dn17,
                    (dn_mb + sh_up_mb) / t_dn17 * 1e3, t_dnpk, (dn_mb + sh_up_mb) / t_dnpk * 1e3, t_pair_34,
                    t_pair_34_rpk, t_pair_pk, t_pair_pk_rpk);
        std::printf("         MoE layer %.1f -> %.1f us (was %.1f), packed saves %.1f; the three kernels stream "
                    "%.2f/%.2f MB: %.0f -> %.0f GB/s at %.1f -> %.1f us; shared up's own 3 launches %.1f us\n",
                    t_pair_34 + t_cand2_34, t_pair_pk + t_cand2_pk, t_pair_ref + t_ref2,
                    (t_pair_34 + t_cand2_34) - (t_pair_pk + t_cand2_pk), all_mb34, all_mbpk,
                    all_mb34 / (t_pair_34 + t_cand2_34) * 1e3, all_mbpk / (t_pair_pk + t_cand2_pk) * 1e3,
                    t_pair_34 + t_cand2_34, t_pair_pk + t_cand2_pk, t_up_pair);
    }

    if (sweep) {
        card_fixture & f = cards[0];
        // The shipped outputs the checks above pinned to the reference's bits: gu_routed2 (routed up), accum_cand
        // (routed down + mix), gu_cand (shared up), upd_cand (tail). Every shape below is timed round-robin and then
        // re-run into the sweep's own buffers and compared against those, so the sweep checks what it times. Both
        // layouts get the whole table: the packed reader's geometry need not be the 34-byte one's.
        dev_buf gu_var((size_t) f.n_exp * f.ff * sizeof(float)), y_var((size_t) f.n_exp * LAT * sizeof(float));
        // the narrowest row group the sweep runs is eight rows a warp, so that is the most tickets it needs
        dev_buf tic_var((size_t) ((LAT + 7) / 8) * sizeof(int));
        dev_buf accum_var((size_t) LAT * sizeof(float)), upd_var((size_t) N * sizeof(float));
        const std::vector<float> up_ref = read(f.gu_routed2, (size_t) f.n_exp * f.ff);
        const std::vector<float> down_ref = read(f.accum_cand, (size_t) LAT);
        const std::vector<float> sh_ref = read(f.gu_cand, (size_t) f.ff);
        const std::vector<float> tail_ref = read(f.upd_cand, (size_t) N);

        const double up_mb = 10.0 * f.ff * (LAT / 32.0) * 17 / 1e6;
        // the down launch's weights: the ten experts' MXFP4 down rows (17 bytes a block) plus the shared up's Q8 rows
        const double down_mxfp4_mb = 10.0 * LAT * (f.ff / 32.0) * 17 / 1e6;
        const double sh_up_vals = (double) f.ff * N, tail_vals = (double) N * f.ff + (double) f.lat_rows * LAT;
        const double sh_up_mb34 = sh_up_vals / Q8_0_QK * 34.0 / 1e6, sh_up_mbpk = sh_up_vals / Q8_0_QK * 36.0 / 1e6;
        const double tail_mb34 = tail_vals / Q8_0_QK * 34.0 / 1e6, tail_mbpk = tail_vals / Q8_0_QK * 36.0 / 1e6;
        const int rounds = std::max(8, reps / 2);
        std::printf(" card 0 kernel sweep, %d round-robin rounds (min per shape; us / GB/s):\n", rounds);

        for (int laid = 0; laid < 2; ++laid) {
            const bool packed = laid == 1;
            const char * tags = packed ? "packed" : "34-byte";
            const MoeSharedSlice s = f.shared(packed);
            dev_buf sh_gu_var((size_t) s.up_rows * sizeof(float));
            std::printf("  ---- %s weights ----\n", tags);

            // launch 1: the routed up, warps a block and rows a warp (its rows are MXFP4, so the layout does not
            // reach it; the table is here so the two runs are timed in one process)
            {
                const std::vector<shape> cases = {{"w8/r1", 8, 1},  {"w4/r1", 4, 1},  {"w8/r2", 8, 2},
                                                  {"w16/r1", 16, 1}, {"w16/r2", 16, 2}, {"w8/r3", 8, 3}};
                rr_timer t;
                for (const shape & c : cases) t.add(c.name, [&f, &gu_var, c] { run_up(c, f, gu_var.as<float>()); });
                t.run(rounds);
                t.print("moe_up_act_kernel", up_mb);
                for (const shape & c : cases) {
                    ck(cudaMemset(gu_var.p, 0, gu_var.bytes), "memset");
                    run_up(c, f, gu_var.as<float>());
                    ck(cudaDeviceSynchronize(), "sync");
                    must_match(up_ref, read(gu_var, up_ref.size()),
                               (std::string("up ") + c.name + " " + tags).c_str());
                }
            }

            // launch 2: the routed down with the shared up appended. The up launch that zeroes the tickets is outside
            // the timing (a repeated down launch leaves the counters stale, which skips only the last block's ten fma
            // a row).
            {
                const std::vector<shape> cases = {{"w16/r1", 16, 1}, {"w16/r2", 16, 2}, {"w16/r4", 16, 4},
                                                  {"w16/r6", 16, 6}, {"w32/r3", 32, 3}, {"w8/r1", 8, 1}};
                rr_timer t;
                for (const shape & c : cases)
                    t.add(c.name, [&f, &s, &y_var, &accum_var, &tic_var, &sh_gu_var, c, packed] {
                        run_down(c, f, s, y_var.as<float>(), accum_var.as<float>(), tic_var.as<int>(),
                                 sh_gu_var.as<float>(), packed);
                    });
                t.run(rounds);
                t.print("moe_down_shared_kernel", down_mxfp4_mb + (packed ? sh_up_mbpk : sh_up_mb34));
                for (const shape & c : cases) {
                    ck(cudaMemset(accum_var.p, 0, accum_var.bytes), "memset");
                    ck(cudaMemset(sh_gu_var.p, 0, sh_gu_var.bytes), "memset");
                    ck(cudaMemset(tic_var.p, 0, tic_var.bytes), "memset");
                    run_up(shape{"w8/r1", MOE_FUSED_UP_WARPS, 1}, f, f.gu_routed2.as<float>());
                    run_down(c, f, s, y_var.as<float>(), accum_var.as<float>(), tic_var.as<int>(),
                             sh_gu_var.as<float>(), packed);
                    ck(cudaDeviceSynchronize(), "sync");
                    must_match(down_ref, read(accum_var, down_ref.size()),
                               (std::string("down ") + c.name + " " + tags).c_str());
                    must_match(sh_ref, read(sh_gu_var, sh_ref.size()),
                               (std::string("sh up ") + c.name + " " + tags).c_str());
                }
            }

            // launch 3: the tail
            {
                const std::vector<shape> cases = {{"w16/r1", 16, 1}, {"w8/r1", 8, 1}, {"w32/r1", 32, 1},
                                                  {"w16/r2", 16, 2}, {"w8/r2", 8, 2}, {"w32/r2", 32, 2},
                                                  {"w16/r3", 16, 3}, {"w16/r4", 16, 4}};
                rr_timer t;
                for (const shape & c : cases)
                    t.add(c.name, [&f, &s, &upd_var, c, packed] { run_tail(c, f, s, upd_var.as<float>(), packed); });
                t.run(rounds);
                t.print("moe_shared_tail_kernel", packed ? tail_mbpk : tail_mb34);
                for (const shape & c : cases) {
                    ck(cudaMemset(upd_var.p, 0, upd_var.bytes), "memset");
                    run_tail(c, f, s, upd_var.as<float>(), packed);
                    ck(cudaDeviceSynchronize(), "sync");
                    must_match(tail_ref, read(upd_var, tail_ref.size()),
                               (std::string("tail ") + c.name + " " + tags).c_str());
                }
            }
        }

        // The routed pair's own layout: the row-a-warp map against the four-row shape's reader for the up, and the
        // packed reader on the shipped 16-warps/two-rows down launch.
        {
            std::printf("  ---- routed experts: 17-byte vs packed ----\n");
            rr_timer t;
            t.add("w8r1", [&f, &gu_var] { launch_up<8, 1>(f, gu_var.as<float>()); });
            t.add("w8r2", [&f, &gu_var] { launch_up<8, 2>(f, gu_var.as<float>()); });
            t.add("w8r2pk", [&f, &gu_var] { launch_up<8, 2, true>(f, gu_var.as<float>()); });
            t.add("four", [&f, &gu_var] { launch_up4<MOE_FUSED_UP4_WARPS>(f, gu_var.as<float>()); });
            t.add("fourpk", [&f, &gu_var] { launch_up4<MOE_FUSED_UP4_WARPS, true>(f, gu_var.as<float>()); });
            t.run(rounds);
            t.print("moe_up_act_kernel routed", up_mb);
            for (int v = 0; v < 5; ++v) {
                ck(cudaMemset(gu_var.p, 0, gu_var.bytes), "memset");
                switch (v) {
                    case 0: launch_up<8, 1>(f, gu_var.as<float>()); break;
                    case 1: launch_up<8, 2>(f, gu_var.as<float>()); break;
                    case 2: launch_up<8, 2, true>(f, gu_var.as<float>()); break;
                    case 3: launch_up4<MOE_FUSED_UP4_WARPS>(f, gu_var.as<float>()); break;
                    case 4: launch_up4<MOE_FUSED_UP4_WARPS, true>(f, gu_var.as<float>()); break;
                }
                ck(cudaDeviceSynchronize(), "sync");
                must_match(up_ref, read(gu_var, up_ref.size()), "up routed layout");
            }
        }
        {
            const MoeSharedSlice s = f.shared(false);
            dev_buf sh_gu_var((size_t) s.up_rows * sizeof(float));
            rr_timer t;
            t.add("w16r1", [&f, &s, &y_var, &accum_var, &tic_var, &sh_gu_var] {
                launch_down_p<16, 1, false, false>(f, s, y_var.as<float>(), accum_var.as<float>(), tic_var.as<int>(),
                                                   sh_gu_var.as<float>());
            });
            t.add("w16r2", [&f, &s, &y_var, &accum_var, &tic_var, &sh_gu_var] {
                launch_down_p<16, 2, false, false>(f, s, y_var.as<float>(), accum_var.as<float>(), tic_var.as<int>(),
                                                   sh_gu_var.as<float>());
            });
            t.add("w16r2pk", [&f, &s, &y_var, &accum_var, &tic_var, &sh_gu_var] {
                launch_down_p<16, 2, false, true>(f, s, y_var.as<float>(), accum_var.as<float>(), tic_var.as<int>(),
                                                  sh_gu_var.as<float>());
            });
            t.add("w16r4pk", [&f, &s, &y_var, &accum_var, &tic_var, &sh_gu_var] {
                launch_down_p<16, 4, false, true>(f, s, y_var.as<float>(), accum_var.as<float>(), tic_var.as<int>(),
                                                  sh_gu_var.as<float>());
            });
            t.run(rounds);
            t.print("moe_down_shared routed", down_mxfp4_mb + sh_up_mb34);
            for (int v = 0; v < 4; ++v) {
                ck(cudaMemset(accum_var.p, 0, accum_var.bytes), "memset");
                ck(cudaMemset(sh_gu_var.p, 0, sh_gu_var.bytes), "memset");
                ck(cudaMemset(tic_var.p, 0, tic_var.bytes), "memset");
                launch_up<8, 2>(f, f.gu_routed2.as<float>());
                switch (v) {
                    case 0:
                        launch_down_p<16, 1, false, false>(f, s, y_var.as<float>(), accum_var.as<float>(),
                                                           tic_var.as<int>(), sh_gu_var.as<float>());
                        break;
                    case 1:
                        launch_down_p<16, 2, false, false>(f, s, y_var.as<float>(), accum_var.as<float>(),
                                                           tic_var.as<int>(), sh_gu_var.as<float>());
                        break;
                    case 2:
                        launch_down_p<16, 2, false, true>(f, s, y_var.as<float>(), accum_var.as<float>(),
                                                          tic_var.as<int>(), sh_gu_var.as<float>());
                        break;
                    case 3:
                        launch_down_p<16, 4, false, true>(f, s, y_var.as<float>(), accum_var.as<float>(),
                                                          tic_var.as<int>(), sh_gu_var.as<float>());
                        break;
                }
                ck(cudaDeviceSynchronize(), "sync");
                must_match(down_ref, read(accum_var, down_ref.size()), "down routed layout");
                must_match(sh_ref, read(sh_gu_var, sh_ref.size()), "sh up routed layout");
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    int reps = 100;
    bool sweep = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "-sweep") {
            sweep = true;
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
        Gguf g(gguf);
        const Tensor & up_t = g.t("blk.10.ffn_up_exps.weight");
        const Tensor & dn_t = g.t("blk.10.ffn_down_exps.weight");
        for (const char * nm : {"blk.10.ffn_latent_up.weight", "blk.10.ffn_up_shexp.weight",
                                "blk.10.ffn_down_shexp.weight"}) {
            if (g.t(nm).type != T_Q8_0) fail((std::string(nm) + " is not Q8_0").c_str());
        }
        if (up_t.type != T_MXFP4 || dn_t.type != T_MXFP4) {
            fail("blk.10's routed experts are not MXFP4");
            return 1;
        }
        std::printf("blk.10: up_exps %d x %d x %d, down_exps %d x %d, latent_up %d x %d, up_shexp %d x %d, "
                    "down_shexp %d x %d\n",
                    (int) up_t.ne[0], (int) up_t.ne[1], (int) up_t.ne[2], (int) dn_t.ne[0], (int) dn_t.ne[1],
                    (int) g.t("blk.10.ffn_latent_up.weight").ne[0], (int) g.t("blk.10.ffn_latent_up.weight").ne[1],
                    (int) g.t("blk.10.ffn_up_shexp.weight").ne[0], (int) g.t("blk.10.ffn_up_shexp.weight").ne[1],
                    (int) g.t("blk.10.ffn_down_shexp.weight").ne[0], (int) g.t("blk.10.ffn_down_shexp.weight").ne[1]);

        const int n_exp = 10;
        const int n_pool = 16;
        std::mt19937 rng(20251218u);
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
        std::vector<float> latent((size_t) LAT), cur((size_t) N);
        for (float & v : latent) v = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;
        for (float & v : cur) v = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;
        std::printf("ids:");
        for (int i = 0; i < n_exp; ++i) std::printf(" %d", ids[(size_t) i]);
        std::printf("\n");

        // The plan's split is by 32-value units: ff = 4096 / ncard up rows and down columns a card, N / ncard latent
        // up rows. Only splits whose widest activation stays within ELEM_N are this path's (matvec falls back to the
        // f32 kernel above that), which every split of 2 or more cards is.
        auto make = [&](int ncard) {
            const int keep = (int) up_t.ne[1] / ncard;
            std::vector<uint8_t> ups, downs;
            int64_t up_stride = 0, down_stride = 0;
            pool_stack(up_t, n_pool, true, keep, ups, &up_stride);
            pool_stack(dn_t, n_pool, false, keep, downs, &down_stride);
            std::vector<card_fixture> cards;
            for (int c = 0; c < ncard; ++c)
                cards.emplace_back(g, c, ncard, n_exp, ids, wts, latent, cur, ups, downs, up_stride, down_stride);
            return cards;
        };

        {
            std::vector<card_fixture> cards = make(2);
            check_and_time(cards, "two cards (ff 2048, latent rows 1536)", reps, sweep);
        }
        {
            std::vector<card_fixture> cards = make(4);
            check_and_time(cards, "four cards (ff 1024, latent rows 768)", std::max(1, reps / 2), false);
        }
        {
            ids = pick_ids();
            for (float & w : wts) w = 0.05f + (float) (rng() % 100u) / 200.0f;
            std::printf("\nsecond id set:");
            for (int i = 0; i < n_exp; ++i) std::printf(" %d", ids[(size_t) i]);
            std::printf("\n");
            std::vector<card_fixture> cards = make(2);
            check_and_time(cards, "two cards, second ids", std::max(1, reps / 5), false);
        }

        std::printf("\nlaunches a MoE layer makes, per card, per token:\n");
        std::printf("  before 15: router, quantize sc, latent down, up, down/mix | norm, memset, quantize ln, latent up,\n"
                    "             quantize cur, shared up, sqrelu, quantize gu, shared down, add\n");
        std::printf("  after   7: router, quantize sc, latent down, up, down + shared up | norm, tail\n");
        std::printf("  saved   8: memset, quantize ln, latent up, quantize cur, shared up, sqrelu, quantize gu,\n"
                    "             shared down, add -> the shared up joins launch 2, the other eight become the tail\n");
    } catch (const std::exception & e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_failures;
    }

    if (g_failures == 0) std::printf("\nPASS: all checks\n");
    else std::printf("\nFAIL: %d checks\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
