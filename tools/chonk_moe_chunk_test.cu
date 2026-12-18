// Exactness and cost test for src/chonk_moe_chunk.cuh: the wide-chunk union-of-experts MoE (one CTA per distinct expert
// in a T-row chunk's routing, that expert's whole activation tile staged once and its full row range walked as one
// grouped GEMM) against the loop chonk_rows.cu runs today, T x moe_fused.
//
// The reference is that loop, verbatim: for each of the chunk's T rows, moe_fused (chonk_moe_fused.cuh) with that
// row's ten device ids and weights, its latent row and its accum row. The candidate is moe_chunk_union: rows_moe's
// histogram CTA over the chunk's T * 10 pairs, one up launch and one down launch over the union's experts.
//
// Weights are blk.10's real MXFP4 routed experts in the plan's card slice (2048 up rows x 768, 768 down rows x 2048
// of the 4096 columns), all 512 of them, so the routing is the model's own: 10 distinct of 512 per row, which is what
// makes ~137 experts of 160 pairs at T = 16 and ~365 of 640 at T = 64. Every expert is held twice -- ggml's 17-byte
// blocks and chonk_moe_pack.hpp's code + scale planes, the same bytes repacked in place -- so both of the union
// kernel's weight layouts are checked and timed against the same reference.
//
// Checks, for T = 1, 2, 16, 32, 64, 128, 256, 1024: every output float bit-identical to the loop's (zero diffs), in
// both layouts. Then, per T, the loop's time and bytes against the union's (min of five blocks), the achieved GB/s, the
// up/down split, and the projection to a 2048-token prompt. -sweep adds the (MT, RPW, WARPS, rt) shape sweep at
// T = 64; -wide the (mt, rt) one at T = 256 and 1024, where the chunk's pairs per expert are tens and the pair tile is
// what decides the weight re-reads. The chunk cap is 1024 rows, so the fixture's buffers (gu, y, hist) are sized for
// 10240 pairs: 84 MB, 31 MB and 205 KB.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_CHONK=1
//            tools/chonk_moe_chunk_test.cu src/gguf.cpp -o bin/chonk_moe_chunk_test
// Run:   CUDA_VISIBLE_DEVICES=1 bin/chonk_moe_chunk_test [first GGUF shard] [-sweep] [-reps N]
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

#include "../src/chonk_moe_chunk.cuh"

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

using namespace fnx::moe_chunk;
using fnx::MoeLayout;
using fnx::moe_pack_expert_host;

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
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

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

// One layer's routed experts for a chunk of up to kTMax rows, in the plan's one-card slice.
constexpr int kTMax = 1024;

struct fixture {
    int n_ff = 0, lat = 0, n_exp = 0, topk = 0, n_tok = 0, npair = 0;
    int64_t up_stride = 0, down_stride = 0;
    dev_buf up, down, up_pk, down_pk;
    dev_buf ids, wts, x;
    dev_buf ref_accum, ref_gu, ref_y, ref_tickets;
    dev_buf uni_accum, uni_gu, uni_y, uni_hist, uni_tickets;
    dev_buf rm_accum, rm_tickets;  // rows_moe's tiled union, for the crossover
    std::vector<float> x_h, wts_h;
    std::vector<int> ids_h;

    fixture(int ff, int l, int ne, int tk, int nt, const fnx::Tensor & up_t, const fnx::Tensor & dn_t,
            const std::vector<int> & ids_in, const std::vector<float> & wts_in, const std::vector<float> & x_in)
        : n_ff(ff),
          lat(l),
          n_exp(ne),
          topk(tk),
          n_tok(nt),
          npair(tk * nt),
          up_stride((int64_t) ff * (l / 32) * 17),
          down_stride((int64_t) l * (ff / 32) * 17),
          up((size_t) (up_stride * ne) + 64),
          down((size_t) (down_stride * ne) + 64),
          up_pk((size_t) (up_stride * ne) + 64),
          down_pk((size_t) (down_stride * ne) + 64),
          ids((size_t) kTMax * tk * sizeof(int)),
          wts((size_t) kTMax * tk * sizeof(float)),
          x((size_t) kTMax * l * sizeof(float)),
          ref_accum((size_t) kTMax * 3072 * sizeof(float)),
          ref_gu((size_t) tk * ff * sizeof(float)),
          ref_y((size_t) tk * l * sizeof(float)),
          ref_tickets((size_t) fnx::moe_down_blocks(l) * sizeof(int)),
          uni_accum((size_t) kTMax * 3072 * sizeof(float)),
          uni_gu((size_t) kTMax * tk * ff * sizeof(float)),
          uni_y((size_t) kTMax * tk * l * sizeof(float)),
          uni_hist(hist_ints(kTMax * tk) * sizeof(int)),
          uni_tickets((size_t) 256 * sizeof(int)),
          rm_accum((size_t) kTMax * 3072 * sizeof(float)),
          rm_tickets((size_t) fnx::rows_moe::moe_rows_down_blocks(l) * sizeof(int)),
          x_h(x_in),
          wts_h(wts_in),
          ids_h(ids_in) {
        const int64_t up_rowb = (int64_t) up_t.row_bytes();  // 768 values: 408 bytes
        const int64_t dn_rowb = (int64_t) dn_t.row_bytes();  // 4096 values: 2176 bytes
        const int64_t dn_keep = (int64_t) ff / 32 * 17;      // keep the card's 2048 of 4096 columns
        const int nb_up = l / 32, nb_dn = ff / 32;
        std::vector<uint8_t> pk_host((size_t) (up_stride + down_stride) * (size_t) ne),
                tmp((size_t) std::max(up_stride, down_stride));
        uint8_t * const up_dst = pk_host.data();
        uint8_t * const dn_dst = pk_host.data() + (size_t) up_stride * (size_t) ne;
        for (int e = 0; e < ne; ++e) {
            ck(cudaMemcpy2D(up.as<uint8_t>() + (int64_t) e * up_stride, (size_t) up_rowb,
                            up_t.data + (size_t) e * (size_t) up_t.ne[1] * (size_t) up_rowb, (size_t) up_rowb,
                            (size_t) up_rowb, (size_t) ff, cudaMemcpyHostToDevice),
               "up expert");
            ck(cudaMemcpy2D(down.as<uint8_t>() + (int64_t) e * down_stride, (size_t) dn_keep,
                            dn_t.data + (size_t) e * (size_t) dn_t.ne[1] * (size_t) dn_rowb, (size_t) dn_rowb,
                            (size_t) dn_keep, (size_t) l, cudaMemcpyHostToDevice),
               "down expert");
            // ... and the same slice in chonk_moe_pack.hpp's layout, through the loader's own transform
            for (int r = 0; r < ff; ++r) {
                std::memcpy(&tmp[(size_t) r * nb_up * 17], up_t.data + (size_t) e * (size_t) up_t.ne[1] * up_rowb +
                                                                       (size_t) r * up_rowb, (size_t) nb_up * 17);
            }
            moe_pack_expert_host(up_dst + (size_t) e * up_stride, tmp.data(), (size_t) nb_up * 17, nb_up, ff);
            for (int r = 0; r < l; ++r) {
                std::memcpy(&tmp[(size_t) r * nb_dn * 17], dn_t.data + (size_t) e * (size_t) dn_t.ne[1] * dn_rowb +
                                                                       (size_t) r * dn_rowb, (size_t) dn_keep);
            }
            moe_pack_expert_host(dn_dst + (size_t) e * down_stride, tmp.data(), (size_t) nb_dn * 17, nb_dn, l);
        }
        ck(cudaMemcpy(up_pk.p, up_dst, (size_t) up_stride * ne, cudaMemcpyHostToDevice), "up packed H2D");
        ck(cudaMemcpy(down_pk.p, dn_dst, (size_t) down_stride * ne, cudaMemcpyHostToDevice), "down packed H2D");
        ck(cudaMemcpy(ids.p, ids_in.data(), (size_t) nt * tk * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), (size_t) nt * tk * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_in.data(), (size_t) nt * l * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
    }

    void resize(int nt) {
        n_tok = nt;
        npair = nt * topk;
        ck(cudaMemcpy(ids.p, ids_h.data(), (size_t) npair * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_h.data(), (size_t) npair * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_h.data(), (size_t) nt * lat * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
    }

    // The loop chonk_rows.cu runs today: one moe_fused per row.
    void loop() const {
        const fnx::MoeFusedScratch sc{ref_gu.as<float>(), ref_y.as<float>(), ref_tickets.as<int>()};
        for (int t = 0; t < n_tok; ++t) {
            fnx::moe_fused(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>() + (int64_t) t * topk,
                           wts.as<const float>() + (int64_t) t * topk, topk, x.as<const float>() + (int64_t) t * lat,
                           ref_accum.as<float>() + (int64_t) t * 3072, sc);
        }
    }

    bool chunk(const chunk_cfg & cfg, MoeLayout lay = MoeLayout{}) const {
        return moe_chunk_union(n_exp, lay.up ? up_pk.p : up.p, up_stride, lay.down ? down_pk.p : down.p, down_stride,
                               n_ff, lat, ids.as<const int>(), wts.as<const float>(), topk, n_tok, x.as<const float>(),
                               uni_gu.as<float>(), uni_y.as<float>(), uni_hist.as<int>(), uni_tickets.as<int>(),
                               uni_accum.as<float>(), 3072, cfg, lay);
    }

    // rows_moe's tiled union (chonk_rows_moe.cuh): the T = 16 shape this header widens.
    bool tiles() const {
        return fnx::rows_moe::moe_rows_union(n_exp, up.p, up_stride, down.p, down_stride, n_ff, lat,
                                             ids.as<const int>(), wts.as<const float>(), topk, n_tok,
                                             x.as<const float>(), uni_gu.as<float>(), uni_y.as<float>(),
                                             uni_hist.as<int>(), rm_tickets.as<int>(), rm_accum.as<float>(), 3072);
    }

    // rows_moe's bytes: sum ceil(job_n / RMAX) over its two kernels' own tiles.
    double tile_bytes(int rmax_up, int rmax_down, int64_t per_expert) const {
        std::vector<int> h(hist_ints(npair));
        ck(cudaMemcpy(h.data(), uni_hist.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost), "hist D2H");
        const int n_jobs = h[0];
        const int * job_n = h.data() + kHistHead + npair;
        double b = 0.0;
        for (int z = 0; z < n_jobs; ++z) {
            b += (double) ((job_n[z] + rmax_up - 1) / rmax_up) * (double) (per_expert / 2);
            b += (double) ((job_n[z] + rmax_down - 1) / rmax_down) * (double) (per_expert / 2);
        }
        return b;
    }

    // The pairs' ceil(count / MT) passes an expert costs, summed, and the bytes that reads.
    double expert_bytes(int mt, int64_t per_expert) const {
        std::vector<int> h(hist_ints(npair));
        ck(cudaMemcpy(h.data(), uni_hist.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost), "hist D2H");
        const int n_jobs = h[0];
        const int * job_n = h.data() + kHistHead + npair;
        double passes = 0.0;
        for (int z = 0; z < n_jobs; ++z) passes += (double) ((job_n[z] + mt - 1) / mt);
        return passes * (double) per_expert;
    }

    int n_jobs() const {
        int n = 0;
        ck(cudaMemcpy(&n, uni_hist.p, sizeof(int), cudaMemcpyDeviceToHost), "n_jobs D2H");
        return n;
    }
};

// Exactness of the chunk union against the loop, per T and per layout.
void check_exact(fixture & f, int T, const chunk_cfg & cfg, MoeLayout lay, const char * tag) {
    f.resize(T);
    if (!f.chunk(cfg, lay)) fail("chunk path declined the shape");
    ck(cudaMemset(f.ref_accum.p, 0xA5, f.ref_accum.bytes), "ref accum poison");
    f.loop();
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> ref((size_t) T * 3072), got((size_t) T * 3072);
    ck(cudaMemcpy(ref.data(), f.ref_accum.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "read loop");
    ck(cudaMemcpy(got.data(), f.uni_accum.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "read chunk");
    int diff = 0, nonzero = 0;
    double maxabs = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < f.lat; ++i) {
            const size_t k = (size_t) t * 3072 + i;
            maxabs = std::max(maxabs, std::fabs((double) ref[k] - (double) got[k]));
            if (std::memcmp(&ref[k], &got[k], sizeof(float)) != 0) {
                if (diff < 3) std::printf("  T=%d row %d [%d]: loop %.9g chunk %.9g\n", T, t, i, (double) ref[k],
                                          (double) got[k]);
                ++diff;
            }
            if (ref[k] != 0.0f) ++nonzero;
        }
    }
    std::printf("  T=%3d %-7s %5d pairs on %3d experts  bit-identical %6d / %6d (%.0f%% nonzero)  diffs %d  max abs %.3g\n",
                T, tag, f.npair, f.n_jobs(), T * f.lat - diff, T * f.lat, 100.0 * (double) nonzero / (double) (T * f.lat),
                diff, maxabs);
    if (diff != 0) fail("the chunk kernel is not bit-identical to the T x moe_fused loop");
}

template <int MT, int RPW, int W, int MINB, bool PACKED>
double time_up(const fixture & f, int rt, int reps) {
    return min_us(
            [&] {
                moe_chunk_up_t<MT, RPW, W, MINB, PACKED>(PACKED ? f.up_pk.p : f.up.p, f.up_stride,
                                                         f.uni_hist.as<const int>(), f.x.as<const float>(), f.lat,
                                                         f.topk, f.uni_gu.as<float>(), f.n_ff, f.npair,
                                                         f.uni_tickets.as<int>(), rt);
            },
            reps, 5);
}

template <int MT, int RPW, int W, int MINB, bool PACKED>
double time_down(const fixture & f, int rt, int reps) {
    return min_us(
            [&] {
                moe_chunk_down_t<MT, RPW, W, MINB, PACKED>(
                        PACKED ? f.down_pk.p : f.down.p, f.down_stride, f.uni_hist.as<const int>(),
                        f.uni_gu.as<const float>(), f.n_ff, f.wts.as<const float>(), f.uni_y.as<float>(),
                        f.uni_accum.as<float>(), 3072, f.lat, f.topk, f.n_tok, f.npair, f.uni_tickets.as<int>(), rt);
            },
            reps, 5);
}

// One shape's up and down on one layout.
template <int MT, int RPW, int W, int MINB>
void time_shape(const fixture & f, int rt, int reps, bool packed, double & up, double & down) {
    if (packed) {
        up = time_up<MT, RPW, W, MINB, true>(f, rt, reps);
        down = time_down<MT, RPW, W, MINB, true>(f, rt, reps);
    } else {
        up = time_up<MT, RPW, W, MINB, false>(f, rt, reps);
        down = time_down<MT, RPW, W, MINB, false>(f, rt, reps);
    }
}

// The config's own up and down launches, dispatched on the template instance moe_chunk_union would pick.
void time_cfg(const fixture & f, const chunk_cfg & c, bool packed, int reps, double & up, double & down) {
    switch (c.mt * 100 + c.rpw * 10 + c.warps) {
        case 424: time_shape<4, 2, 4, MOE_CHUNK_MINB_424>(f, c.rt, reps, packed, up, down); return;
        case 428: time_shape<4, 2, 8, MOE_CHUNK_MINB_428>(f, c.rt, reps, packed, up, down); return;
        case 448: time_shape<4, 4, 8, MOE_CHUNK_MINB_448>(f, c.rt, reps, packed, up, down); return;
        case 828: time_shape<8, 2, 8, MOE_CHUNK_MINB_828>(f, c.rt, reps, packed, up, down); return;
        case 848: time_shape<8, 4, 8, MOE_CHUNK_MINB_848>(f, c.rt, reps, packed, up, down); return;
        case 844: time_shape<8, 4, 4, MOE_CHUNK_MINB_844>(f, c.rt, reps, packed, up, down); return;
        default: up = down = 0.0; return;
    }
}

// Cost of one T, the loop against the union in both layouts, and the projection to a 2048-token prompt.
void print_cost(fixture & f, int T, const chunk_cfg & cfg, int reps, double & loop16_us, bool & have16) {
    f.resize(T);
    const double per_expert = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0;  // up + down, one expert
    if (!f.chunk(cfg)) fail("chunk path declined the shape");
    ck(cudaDeviceSynchronize(), "sync");
    const int n_jobs = f.n_jobs();
    const double loop_bytes = per_expert * (double) f.npair;
    const double up_bytes = f.expert_bytes(cfg.mt, per_expert / 2.0);
    const double uni_bytes = 2.0 * up_bytes;

    const double t_loop = min_us([&] { f.loop(); }, reps, 5);
    if (T == 16) {
        loop16_us = t_loop;
        have16 = true;
    }
    double up_g = 0.0, down_g = 0.0, up_p = 0.0, down_p = 0.0;
    time_cfg(f, cfg, false, reps, up_g, down_g);
    time_cfg(f, cfg, true, reps, up_p, down_p);
    const double t_uni = min_us([&] { f.chunk(cfg); }, reps, 5);
    const double t_uni_pk = min_us([&] { f.chunk(cfg, MoeLayout{true, true}); }, reps, 5);

    std::printf("T=%3d: %4d pairs on %3d experts (%4.1f %% sharing)\n", T, f.npair, n_jobs,
                100.0 * (double) (f.npair - n_jobs) / (double) f.npair);
    std::printf("  loop   %3d x moe_fused %9.1f us  %8.1f MB  %6.0f GB/s\n", T, t_loop, loop_bytes / 1e6,
                loop_bytes / t_loop / 1e3);
    std::printf("  chunk  up %8.1f + down %8.1f = %8.1f us  %8.1f MB  up %5.0f down %5.0f GB/s   (mt%d w%d rt%d,"
                " up flat 4 rows p-grouped, down pf 1 row)\n",
                up_g, down_g, up_g + down_g, uni_bytes / 1e6, up_bytes / up_g / 1e3, up_bytes / down_g / 1e3, cfg.mt,
                cfg.warps, cfg.rt);
    std::printf("  packed up %8.1f + down %8.1f = %8.1f us  %8.1f MB  up %5.0f down %5.0f GB/s\n", up_p, down_p,
                up_p + down_p, uni_bytes / 1e6, up_bytes / up_p / 1e3, up_bytes / down_p / 1e3);
    std::printf("  union  hist + up + down  %9.1f us  %8.1f MB  %6.0f GB/s   (packed %9.1f us, %6.0f GB/s)\n", t_uni,
                uni_bytes / 1e6, uni_bytes / t_uni / 1e3, t_uni_pk, uni_bytes / t_uni_pk / 1e3);
    std::printf("  delta  %+9.1f us (%.2fx), %+8.1f MB (%+.1f %%)\n", t_uni - t_loop, t_loop / t_uni,
                (uni_bytes - loop_bytes) / 1e6, 100.0 * (uni_bytes - loop_bytes) / loop_bytes);
    // rows_moe's tiled union: the T = 16 shape, for the width at which widening stops paying.
    if (f.tiles()) {
        const double tb = f.tile_bytes(fnx::rows_moe::MOE_ROWS_UP_RMAX, fnx::rows_moe::MOE_ROWS_DOWN_RMAX, per_expert);
        const double t_tiles = min_us([&] { f.tiles(); }, reps, 5);
        std::printf("  tiles  hist + up + down  %9.1f us  %8.1f MB  %6.0f GB/s   (rows_moe rmax%d/%d)\n", t_tiles,
                    tb / 1e6, tb / t_tiles / 1e3, fnx::rows_moe::MOE_ROWS_UP_RMAX, fnx::rows_moe::MOE_ROWS_DOWN_RMAX);
        std::printf("  chunk vs tiles: %+9.1f us (%.2fx), %+8.1f MB\n", t_uni - t_tiles, t_tiles / t_uni,
                    (uni_bytes - tb) / 1e6);
    }
    if (have16 && T > 16) {
        // a 2048-token prompt is 2048 / T chunks of this shape; 28 layers; the two cards run their slices in parallel
        const double n_lay = 28.0, prompt = 2048.0;
        const double today = loop16_us * 1e-6 * n_lay * (prompt / 16.0);
        const double with = t_uni * 1e-6 * n_lay * (prompt / T);
        const double serve = 12.10;  // measured: chonk_serve, 2418-token prompt, 199 tok/s
        std::printf("  2048-token prompt expert term: today %.2f s (T=16 loop) -> %.2f s (T=%d chunk) of %.2f s;\n"
                    "    projected prefill %.0f tok/s (experts-only delta held to the measured serve baseline)\n",
                    today, with, T, serve, 2418.0 / (serve - today + with));
    }
}

void sweep(fixture & f, int T, int reps) {
    f.resize(T);
    if (!f.chunk(moe_chunk_cfg(f.n_tok))) fail("chunk path declined the shape");
    ck(cudaDeviceSynchronize(), "sync");
    const double per_expert = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0;
    std::printf("shape sweep at T=%d (%d pairs on %d experts, per kernel, min of five blocks):\n", T, f.npair,
                f.n_jobs());
    const int rts[] = {16, 32, 64, 128};
    for (const int rt : rts) {
        struct row {
            const char * name;
            int mt;
            double up, down, up_p, down_p;
        };
        row rows[] = {
                {"mt4 rpw2 w8 ", 4, 0, 0, 0, 0},
                {"mt4 rpw2 w4 ", 4, 0, 0, 0, 0},
                {"mt4 rpw4 w4 ", 4, 0, 0, 0, 0},
        };
        time_shape<4, 2, 8, MOE_CHUNK_MINB_428>(f, rt, reps, false, rows[0].up, rows[0].down);
        time_shape<4, 2, 4, MOE_CHUNK_MINB_424>(f, rt, reps, false, rows[1].up, rows[1].down);
        time_shape<4, 4, 4, 1>(f, rt, reps, false, rows[2].up, rows[2].down);  // 1: unbounded, this shape needs the registers
        time_shape<4, 2, 8, MOE_CHUNK_MINB_428>(f, rt, reps, true, rows[0].up_p, rows[0].down_p);
        time_shape<4, 2, 4, MOE_CHUNK_MINB_424>(f, rt, reps, true, rows[1].up_p, rows[1].down_p);
        time_shape<4, 4, 4, 1>(f, rt, reps, true, rows[2].up_p, rows[2].down_p);
        for (const row & r : rows) {
            const double b = f.expert_bytes(r.mt, per_expert / 2.0);
            std::printf("  rt%-3d %s up %7.1f us %5.0f GB/s   down %7.1f us %5.0f GB/s   sum %7.1f us  %.0f MB"
                        "   | packed up %7.1f %5.0f  down %7.1f %5.0f\n",
                        rt, r.name, r.up, b / r.up / 1e3, r.down, b / r.down / 1e3, r.up + r.down, 2.0 * b / 1e6,
                        r.up_p, b / r.up_p / 1e3, r.down_p, b / r.down_p / 1e3);
        }
    }
}

// Wide chunk widths: the pair tile (weight re-reads ceil(job_n / mt)) against rt (activation staging rt x np times),
// at the width where job_n is tens of pairs an expert.
void sweep_wide(fixture & f, int T, int reps) {
    f.resize(T);
    const double per_expert = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0;
    if (!f.chunk(moe_chunk_cfg(T))) fail("chunk path declined the shape");
    ck(cudaDeviceSynchronize(), "sync");
    std::printf("wide-chunk shape sweep at T=%d (%d pairs on %d experts):\n", T, f.npair, f.n_jobs());
    for (const int mt : {4, 8}) {
        for (const int rt : {4, 8, 16, 32}) {
            chunk_cfg cfg;
            cfg.mt = mt;
            cfg.rpw = 2;
            cfg.warps = 8;
            cfg.rt = rt;
            if (!f.chunk(cfg)) {
                std::printf("  mt%-2d rt%-2d declined (shared memory)\n", mt, rt);
                continue;
            }
            ck(cudaDeviceSynchronize(), "sync");
            const double up_b = f.expert_bytes(mt, per_expert / 2.0);
            double t_up = 0.0, t_down = 0.0, t_up_p = 0.0, t_down_p = 0.0;
            time_cfg(f, cfg, false, reps, t_up, t_down);
            time_cfg(f, cfg, true, reps, t_up_p, t_down_p);
            // The whole union (hist + up + down + the down pass's last-ticket mix): time_up/time_down launch one pass
            // each, and the mix runs only on the pass that followed the up kernel's ticket reset, so the difference
            // here is the mix. It is done by rt CTAs (one per blockIdx.x), so it scales as 1/rt and hides in nothing.
            const double t_all = min_us([&] { f.chunk(cfg); }, T > 64 ? reps / 2 : reps, 5);
            std::printf("  mt%-2d rt%-2d up %8.1f us %5.0f GB/s | down %8.1f us %5.0f GB/s | sum %8.1f us %6.0f MB"
                        " | packed up %8.1f %5.0f down %8.1f %5.0f | union %8.1f us (mix %7.1f) | us/1k tok %7.1f\n",
                        mt, rt, t_up, up_b / t_up / 1e3, t_down, up_b / t_down / 1e3, t_up + t_down, 2.0 * up_b / 1e6,
                        t_up_p, up_b / t_up_p / 1e3, t_down_p, up_b / t_down_p / 1e3, t_all, t_all - t_up - t_down,
                        t_all / T * 1e3);
        }
    }
}

// Rate against chunk width at the default shape: the same kernels at T = 16..128, so a per-CTA overhead shows as a
// rate that grows with T and the sharing shows as bytes that fall per token.
void print_rates(fixture & f, int reps) {
    const double per_expert = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0;
    std::printf("rate against chunk width (mt%d rpw%d w%d):\n", MOE_CHUNK_MT, MOE_CHUNK_RPW, MOE_CHUNK_WARPS);
    std::printf("    T  pairs  experts  up MB   up us  up GB/s  down us down GB/s  sum us  us/1k tok  hist us\n");
    for (const int T : {16, 32, 64, 128, 256, 512, 1024}) {
        f.resize(T);
        const int rts[2] = {moe_chunk_rt(T), 4};
        for (const int rt : rts) {
            chunk_cfg cfg = moe_chunk_cfg(T);
            cfg.rt = rt;
            if (!f.chunk(cfg)) fail("chunk path declined the shape");
            ck(cudaDeviceSynchronize(), "sync");
            const int n_jobs = f.n_jobs();
            const double up_b = f.expert_bytes(cfg.mt, per_expert / 2.0);
            double t_up = 0.0, t_down = 0.0;
            time_cfg(f, cfg, false, reps, t_up, t_down);
            const double t_all = min_us([&] { f.chunk(cfg); }, T > 64 ? reps / 2 : reps, 5);
            std::printf("  %3d %6d %8d %6.0f %7.1f %8.0f %8.1f %9.0f %7.1f %11.1f %8.1f  rt%d\n", T, f.npair, n_jobs,
                        up_b / 1e6, t_up, up_b / t_up / 1e3, t_down, up_b / t_down / 1e3, t_up + t_down,
                        (t_up + t_down) / T * 1e3, t_all - t_up - t_down, rt);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    bool do_sweep = false;
    bool do_wide = false;
    int reps = 20;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-sweep") {
            do_sweep = true;
        } else if (a == "-wide") {
            do_wide = true;
        } else if (a == "-reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else {
            gguf = argv[i];
        }
    }

    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device: %s (sm_%d%d, %d SMs, %.1f of %.1f GB free)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, (double) free_b / 1e9, (double) total_b / 1e9);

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
        const int n_exp = (int) up_t.ne[2];
        const int n_ff = n_ff_full / 2;  // the plan's card slice: 2048 up rows, 2048 of the down matrix's columns
        const int topk = 10;
        std::printf("blk.10 experts: up %d x %d, down %d x %d, %d experts; card slice %d up rows / %d down columns\n",
                    lat, n_ff_full, (int) dn_t.ne[0], (int) dn_t.ne[1], n_exp, n_ff, n_ff);

        // The chunk's routing: kTMax rows, each 10 distinct of the model's 512 experts, as the router's are.
        std::mt19937 rng(20261218u);
        std::vector<int> ids((size_t) kTMax * topk);
        for (int t = 0; t < kTMax; ++t) {
            std::vector<int> all((size_t) n_exp);
            for (int i = 0; i < n_exp; ++i) all[(size_t) i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            for (int k = 0; k < topk; ++k) ids[(size_t) t * topk + k] = all[(size_t) k];
        }
        std::vector<float> wts((size_t) kTMax * topk);
        for (int t = 0; t < kTMax; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k) {
                wts[(size_t) t * topk + k] = 0.1f + (float) (rng() % 1000u) / 1000.0f;
                sum += wts[(size_t) t * topk + k];
            }
            for (int k = 0; k < topk; ++k) wts[(size_t) t * topk + k] /= sum;
        }
        std::vector<float> x((size_t) kTMax * lat);
        for (float & v : x) v = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;

        fixture f(n_ff, lat, n_exp, topk, 16, up_t, dn_t, ids, wts, x);

        const chunk_cfg cfg16 = moe_chunk_cfg(16);
        std::printf("exactness against the T x moe_fused loop (mt%d w%d rt%d):\n", cfg16.mt, cfg16.warps,
                    cfg16.rt > 0 ? cfg16.rt : moe_chunk_rt(16));
        for (const int T : {1, 2, 16, 32, 64, 128, 256, 1024}) {
            chunk_cfg c = moe_chunk_cfg(T);
            if (c.rt <= 0) c.rt = moe_chunk_rt(T);
            check_exact(f, T, c, MoeLayout{}, "ggml");
            check_exact(f, T, c, MoeLayout{true, true}, "packed");
        }

        std::printf("cost per layer and card (min of five blocks, %d reps a block):\n", reps);
        double loop16 = 0.0;
        bool have16 = false;
        for (const int T : {16, 32, 64, 128, 256}) {
            chunk_cfg c = moe_chunk_cfg(T);
            if (c.rt <= 0) c.rt = moe_chunk_rt(T);
            print_cost(f, T, c, reps, loop16, have16);
        }
        print_rates(f, reps);
        if (do_sweep) sweep(f, 64, reps);
        if (do_wide) {
            sweep_wide(f, 1024, reps);
            sweep_wide(f, 256, reps);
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
