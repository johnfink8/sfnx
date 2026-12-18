// Exactness and cost test for src/chonk_rows_moe.cuh: the union-of-experts MoE (one CTA per distinct expert in a
// T-row chunk's routing) against the loop chonk_rows.cu runs today, T x moe_fused.
//
// The reference is that loop, verbatim: for each of the chunk's T rows, moe_fused (chonk_moe_fused.cuh) with that
// row's ten device ids and weights, its latent row and its accum row. The candidate is moe_rows_union: one histogram
// CTA over the chunk's T * topk pairs, one up launch and one down launch over the union's experts.
//
// Weights are blk.10's real MXFP4 routed experts in the plan's card slice (2048 up rows x 768, 768 down rows x 2048
// of the 4096 columns), all 512 of them, so the routing is the model's own: 10 distinct of 512 per row -- 137.6
// experts of 160 pairs at T = 16, 362 of 640 at T = 64, 471 of 1280 at T = 128.
//
// Checks, for T = 1, 2, 4, 8, 16, 32, 64 and 128: every output float bit-identical to the loop's. Then the loop's
// time against the union's at T = 16, 64 and 128 (min of five blocks), the bytes and weight reads each costs (the
// reads are ceil(np / RMAX) per expert, so a wide chunk pays for a small RMAX), the up/down rate against the chunk
// width, and a shape sweep (RMAX, RPW, WARPS) at T = 64 and 128.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_CHONK=1
//            tools/chonk_rows_moe_test.cu src/gguf.cpp -o bin/chonk_rows_moe_test
// Run:   CUDA_VISIBLE_DEVICES=1 bin/chonk_rows_moe_test [first GGUF shard] [-sweep] [-reps N]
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

#include "../src/chonk_rows_moe.cuh"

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

using namespace fnx::rows_moe;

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

struct fixture {
    int n_ff = 0, lat = 0, n_exp = 0, topk = 0, n_tok = 0, npair = 0;
    int64_t up_stride = 0, down_stride = 0;
    dev_buf up, down, ids, wts, x;
    dev_buf ref_accum, ref_gu, ref_y, ref_tickets;
    dev_buf uni_accum, uni_gu, uni_y, uni_hist, uni_tickets;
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
          ids((size_t) npair * sizeof(int)),
          wts((size_t) npair * sizeof(float)),
          x((size_t) nt * l * sizeof(float)),
          ref_accum((size_t) nt * 3072 * sizeof(float)),
          ref_gu((size_t) topk * ff * sizeof(float)),
          ref_y((size_t) topk * l * sizeof(float)),
          ref_tickets((size_t) fnx::moe_down_blocks(l) * sizeof(int)),
          uni_accum((size_t) nt * 3072 * sizeof(float)),
          uni_gu((size_t) npair * ff * sizeof(float)),
          uni_y((size_t) npair * l * sizeof(float)),
          uni_hist(hist_ints(npair) * sizeof(int)),
          uni_tickets((size_t) moe_rows_down_blocks(l) * sizeof(int)),
          x_h(x_in),
          wts_h(wts_in),
          ids_h(ids_in) {
        const int64_t up_rowb = (int64_t) up_t.row_bytes();          // 768 values: 408 bytes
        const int64_t dn_rowb = (int64_t) dn_t.row_bytes();          // 4096 values: 2176 bytes
        const int64_t dn_keep = (int64_t) ff / 32 * 17;              // keep the card's 2048 of 4096 columns
        for (int e = 0; e < ne; ++e) {
            ck(cudaMemcpy2D(up.as<uint8_t>() + (int64_t) e * up_stride, (size_t) up_rowb,
                            up_t.data + (size_t) e * (size_t) up_t.ne[1] * (size_t) up_rowb, (size_t) up_rowb,
                            (size_t) up_rowb, (size_t) ff, cudaMemcpyHostToDevice),
               "up expert");
            ck(cudaMemcpy2D(down.as<uint8_t>() + (int64_t) e * down_stride, (size_t) dn_keep,
                            dn_t.data + (size_t) e * (size_t) dn_t.ne[1] * (size_t) dn_rowb, (size_t) dn_rowb,
                            (size_t) dn_keep, (size_t) l, cudaMemcpyHostToDevice),
               "down expert");
        }
        ck(cudaMemcpy(ids.p, ids_in.data(), ids_in.size() * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), wts_in.size() * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
        ck(cudaMemset(ref_accum.p, 0xA5, ref_accum.bytes), "ref accum poison");
        ck(cudaMemset(uni_accum.p, 0xA5, uni_accum.bytes), "uni accum poison");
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

    bool union_pass() const {
        return moe_rows_union(n_exp, up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>(),
                              wts.as<const float>(), topk, n_tok, x.as<const float>(), uni_gu.as<float>(),
                              uni_y.as<float>(), uni_hist.as<int>(), uni_tickets.as<int>(), uni_accum.as<float>(),
                              3072);
    }
};

// The job table, checked on the host: distinct experts ascending, counts summing to the pairs, slots a permutation
// and the inverse map consistent.
void check_hist(const fixture & f) {
    std::vector<int> h(hist_ints(f.npair));
    ck(cudaMemcpy(h.data(), f.uni_hist.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost), "hist D2H");
    const int n_jobs = h[0];
    const int * ent = h.data() + kHistHead;
    const int * job_n = ent + f.npair;
    const int * job_b = job_n + f.npair;
    const int * pair_t = job_b + f.npair;
    const int * pair_slot = pair_t + f.npair;
    int total = 0;
    for (int z = 0; z < n_jobs; ++z) {
        total += job_n[z];
        if (z > 0) {
            if (!(ent[z - 1] < ent[z])) fail("hist: ent is not ascending / distinct");
            if (job_b[z] != job_b[z - 1] + job_n[z - 1]) fail("hist: job_b is not the counts' prefix");
        }
    }
    if (total != f.npair) fail("hist: job_n does not sum to n_pairs");
    std::vector<int> seen((size_t) f.npair, 0);
    for (int z = 0; z < n_jobs; ++z) {
        for (int q = 0; q < job_n[z]; ++q) {
            const int slot = job_b[z] + q;
            const int p = pair_t[slot];
            if (p < 0 || p >= f.npair) {
                fail("hist: pair_t out of range");
                continue;
            }
            ++seen[(size_t) p];
            if (pair_slot[p] != slot) fail("hist: pair_slot is not the inverse of pair_t");
            if (f.ids_h[(size_t) p] != ent[z]) fail("hist: a pair sits under the wrong expert");
        }
    }
    for (int p = 0; p < f.npair; ++p) {
        if (seen[(size_t) p] != 1) fail("hist: a pair appears more or less than once");
    }
}

// Exactness of the union path against the loop, per T.
void check_exact(const fixture & f, int T) {
    if (!f.union_pass()) fail("union path declined the shape");
    ck(cudaDeviceSynchronize(), "union sync");
    ck(cudaMemset(f.ref_accum.p, 0xA5, f.ref_accum.bytes), "ref accum poison");
    f.loop();
    ck(cudaDeviceSynchronize(), "loop sync");

    std::vector<float> ref((size_t) T * 3072), got((size_t) T * 3072);
    ck(cudaMemcpy(ref.data(), f.ref_accum.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "read loop");
    ck(cudaMemcpy(got.data(), f.uni_accum.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "read union");
    int equal = 0, diff = 0, nonzero = 0;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < f.lat; ++i) {
            const size_t k = (size_t) t * 3072 + i;
            if (std::memcmp(&ref[k], &got[k], sizeof(float)) == 0) {
                ++equal;
            } else {
                if (diff < 3) {
                    std::printf("  T=%d row %d [%d]: loop %.9g union %.9g\n", T, t, i, (double) ref[k],
                                (double) got[k]);
                }
                ++diff;
            }
            if (ref[k] != 0.0f) ++nonzero;
        }
    }
    std::printf("  T=%2d  bit-identical %5d / %5d (latent %.0f%% nonzero)\n", T, equal, T * f.lat,
                100.0 * (double) nonzero / (double) (T * f.lat));
    if (diff != 0) fail("the union kernel is not bit-identical to the T x moe_fused loop");
    check_hist(f);
}

// The union path's three launches at the defaults, one function per shape so the sweep can call them.
template <int RMAX, int RPW, int W>
void launch_up(const fixture & f) {
    moe_group_up_t<RMAX, RPW, W>(f.up.p, f.up_stride, f.uni_hist.as<const int>(), f.x.as<const float>(), f.lat,
                                 f.topk, f.uni_gu.as<float>(), f.n_ff, f.npair, f.uni_tickets.as<int>(),
                                 moe_rows_down_blocks(f.lat));
}

template <int RMAX, int RPW, int W>
void launch_down(const fixture & f) {
    ck(cudaMemset(f.uni_tickets.p, 0, f.uni_tickets.bytes), "tickets zero");
    moe_group_down_t<RMAX, RPW, W>(f.down.p, f.down_stride, f.uni_hist.as<const int>(), f.uni_gu.as<const float>(),
                                   f.n_ff, f.wts.as<const float>(), f.uni_y.as<float>(), f.uni_accum.as<float>(),
                                   3072, f.lat, f.n_ff, f.topk, f.n_tok, f.npair, f.uni_tickets.as<int>());
}

void launch_hist(const fixture & f) {
    moe_rows_hist(f.ids.as<const int>(), f.npair, f.n_exp, f.uni_hist.as<int>());
}

void print_cost(const fixture & f, int reps) {
    launch_hist(f);
    ck(cudaDeviceSynchronize(), "hist sync");
    check_hist(f);
    std::vector<int> h(hist_ints(f.npair));
    ck(cudaMemcpy(h.data(), f.uni_hist.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost), "hist D2H");
    const int n_jobs = h[0];
    const double per_expert = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0;  // up + down, one expert
    const double loop_bytes = per_expert * (double) f.npair;
    const double uni_bytes = per_expert * (double) n_jobs;

    // A CTA takes RMAX of the expert's pairs at a time, so an expert whose tile is wider than RMAX has its weights
    // read ceil(np / RMAX) times: the whole point of a wide chunk is lost if RMAX is small.
    const int * tile = h.data() + kHistHead + f.npair;   // job_n: each expert's pair count
    auto reads = [&](int rmax) {
        int n = 0;
        for (int z = 0; z < n_jobs; ++z) n += (tile[z] + rmax - 1) / rmax;
        return n;
    };
    std::printf("  expert weight reads: %d experts, RMAX 2 -> %d, 4 -> %d, 8 -> %d\n", n_jobs, reads(2), reads(4),
                reads(8));
    const double t_loop = min_us([&] { f.loop(); }, reps, 5);
    const double t_hist = min_us([&] { launch_hist(f); }, reps, 5);
    const double t_up = min_us([&] { launch_up<MOE_ROWS_UP_RMAX, MOE_ROWS_UP_RPW, MOE_ROWS_UP_WARPS>(f); }, reps, 5);
    const double t_down =
            min_us([&] { launch_down<MOE_ROWS_DOWN_RMAX, MOE_ROWS_DOWN_RPW, MOE_ROWS_DOWN_WARPS>(f); }, reps, 5);
    const double t_uni = min_us([&] { f.union_pass(); }, reps, 5);

    std::printf("T=%d, %d pairs on %d experts (%.1f %% sharing), per layer and card:\n", f.n_tok, f.npair, n_jobs,
                100.0 * (double) (f.npair - n_jobs) / (double) f.npair);
    std::printf("  loop   16 x moe_fused  %8.1f us  %7.1f MB  %5.0f GB/s\n", t_loop, loop_bytes / 1e6,
                loop_bytes / t_loop / 1e3);
    std::printf("  union  hist %5.1f + up %6.1f + down %6.1f = %6.1f us  %7.1f MB  %5.0f GB/s\n", t_hist, t_up,
                t_down, t_uni, uni_bytes / 1e6, uni_bytes / t_uni / 1e3);
    std::printf("  delta  %+.1f us (%.2fx), %+.1f MB (%+.1f %%)\n", t_uni - t_loop, t_loop / t_uni,
                (uni_bytes - loop_bytes) / 1e6, 100.0 * (uni_bytes - loop_bytes) / loop_bytes);
}

// The union's rate against the chunk width: the same two kernels at T = 1..16, so a per-CTA overhead shows as a
// rate that grows with T.
void print_rates(fixture & f, int reps) {
    const double per_expert = 2.0 * (double) f.n_ff * (double) f.lat * 17.0 / 32.0;
    std::printf("rate against chunk width (default shapes, per kernel):\n");
    std::printf("   T  pairs  experts   bytes    up us   up GB/s   down us  down GB/s\n");
    const int saved_tok = f.n_tok, saved_pair = f.npair;
    for (const int T : {1, 2, 4, 8, 16, 32, 64, 128}) {
        f.n_tok = T;
        f.npair = T * f.topk;
        launch_hist(f);
        ck(cudaDeviceSynchronize(), "hist sync");
        std::vector<int> h(hist_ints(f.npair));
        ck(cudaMemcpy(h.data(), f.uni_hist.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost), "hist D2H");
        const double bytes = per_expert * (double) h[0];
        const double t_up =
                min_us([&] { launch_up<MOE_ROWS_UP_RMAX, MOE_ROWS_UP_RPW, MOE_ROWS_UP_WARPS>(f); }, reps, 5);
        const double t_down =
                min_us([&] { launch_down<MOE_ROWS_DOWN_RMAX, MOE_ROWS_DOWN_RPW, MOE_ROWS_DOWN_WARPS>(f); }, reps, 5);
        const double half = 0.5 * bytes;
        std::printf("  %2d %6d %8d %7.1f MB %7.1f  %7.0f  %7.1f  %7.0f\n", T, f.npair, h[0], bytes / 1e6, t_up,
                    half / t_up / 1e3, t_down, half / t_down / 1e3);
    }
    f.n_tok = saved_tok;
    f.npair = saved_pair;
}

template <int RMAX, int RPW, int W>
void sweep_up(const fixture & f, int reps) {
    const double t = min_us([&] { launch_up<RMAX, RPW, W>(f); }, reps, 5);
    std::printf("  up   RMAX %d RPW %d WARPS %2d: %6.1f us\n", RMAX, RPW, W, t);
}

template <int RMAX, int RPW, int W>
void sweep_down(const fixture & f, int reps) {
    const double t = min_us([&] { launch_down<RMAX, RPW, W>(f); }, reps, 5);
    std::printf("  down RMAX %d RPW %d WARPS %2d: %6.1f us\n", RMAX, RPW, W, t);
}

void sweep(const fixture & f, int reps) {
    launch_hist(f);
    ck(cudaDeviceSynchronize(), "hist sync");
    std::printf("shape sweep at T=%d (per kernel, min of five blocks):\n", f.n_tok);
    sweep_up<1, 1, 8>(f, reps);
    sweep_up<2, 2, 8>(f, reps);
    sweep_up<2, 4, 4>(f, reps);
    sweep_up<2, 4, 8>(f, reps);
    sweep_up<4, 2, 4>(f, reps);
    sweep_up<4, 4, 4>(f, reps);
    sweep_up<4, 2, 8>(f, reps);
    sweep_up<8, 2, 8>(f, reps);
    sweep_up<8, 4, 4>(f, reps);
    sweep_down<1, 2, 8>(f, reps);
    sweep_down<2, 1, 8>(f, reps);
    sweep_down<2, 2, 8>(f, reps);
    sweep_down<2, 4, 8>(f, reps);
    sweep_down<4, 2, 8>(f, reps);
    sweep_down<4, 1, 16>(f, reps);
    sweep_down<8, 2, 8>(f, reps);
    sweep_down<8, 1, 16>(f, reps);
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    bool do_sweep = false;
    int reps = 30;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-sweep") {
            do_sweep = true;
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
        const int TMAX = 128;   // the widest chunk the rows path runs; ids/wts/x are generated for it
        std::printf("blk.10 experts: up %d x %d, down %d x %d, %d experts; card slice %d up rows / %d down columns\n",
                    lat, n_ff_full, (int) dn_t.ne[0], (int) dn_t.ne[1], n_exp, n_ff, n_ff);

        // The chunk's routing: TMAX rows, each 10 distinct of the model's 512 experts, as the router's are.
        std::mt19937 rng(20261218u);
        std::vector<int> ids((size_t) TMAX * topk);
        for (int t = 0; t < TMAX; ++t) {
            std::vector<int> all((size_t) n_exp);
            for (int i = 0; i < n_exp; ++i) all[(size_t) i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            for (int k = 0; k < topk; ++k) ids[(size_t) t * topk + k] = all[(size_t) k];
        }
        std::vector<float> wts((size_t) TMAX * topk);
        for (int t = 0; t < TMAX; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < topk; ++k) {
                wts[(size_t) t * topk + k] = 0.1f + (float) (rng() % 1000u) / 1000.0f;
                sum += wts[(size_t) t * topk + k];
            }
            for (int k = 0; k < topk; ++k) wts[(size_t) t * topk + k] /= sum;
        }
        std::vector<float> x((size_t) TMAX * lat);
        for (float & v : x) v = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;

        fixture f(n_ff, lat, n_exp, topk, TMAX, up_t, dn_t, ids, wts, x);

        std::printf("exactness against the T x moe_fused loop:\n");
        for (const int T : {1, 2, 4, 8, 16, 32, 64, 128}) {
            f.n_tok = T;
            f.npair = T * topk;
            check_exact(f, T);
        }
        f.n_tok = TMAX;
        f.npair = TMAX * topk;
        print_rates(f, reps);
        for (const int T : {16, 64, 128}) {
            f.n_tok = T;
            f.npair = T * topk;
            print_cost(f, reps);
        }
        if (do_sweep) {
            for (const int T : {64, 128}) {
                f.n_tok = T;
                f.npair = T * topk;
                sweep(f, reps);
            }
        }
        f.n_tok = TMAX;
        f.npair = TMAX * topk;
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
