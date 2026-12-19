// Exactness and cost test for src/chonk_moe_tiled.cuh: the tensor-core job-table tile GEMM against the wide-chunk
// scalar union (chonk_moe_chunk.cuh), on blk.10's real MXFP4 experts in the plan's card slice (2048 up rows x 768,
// 768 down rows x 2048 of the 4096 columns), 512 experts, the chunk's real routes (10 distinct of 512 a row).
//
// At T = 1024, 2048 and 4096 compares gu (the up pass's squared-relu output), y (the down rows) and accum (the
// token's mix) piecewise against the scalar union's slot-major outputs (mapped through the scalar histogram's own
// pair_t), reports each max |diff| and relative deviation, checks the packed-plane weight layout is bit-identical
// to the 17-byte one and that CHONK_MOE_TILED=1 dispatches the same outputs through moe_chunk_union. Then times the
// scalar union and the tiled union and each tiled launch at T = 1024 and 4096 (min of five blocks), and prints the
// weight GB/s.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_CHONK=1
//            tools/chonk_moe_tiled_test.cu src/gguf.cpp -o bin/chonk_moe_tiled_test
// Run:   CUDA_VISIBLE_DEVICES=1 bin/chonk_moe_tiled_test [first GGUF shard] [-reps N]
#include <cuda_fp16.h>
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

using namespace fnx;
using fnx::moe_chunk::chunk_cfg;
using fnx::moe_chunk::hist_ints;
using fnx::moe_chunk::kHistHead;
using fnx::moe_chunk::moe_chunk_cfg;
using fnx::moe_chunk::moe_chunk_rt;

int g_failures = 0;

const uint8_t * g_up_host = nullptr;
int64_t g_up_rowb = 0, g_up_ne1 = 0;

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

constexpr int kTMax = 4096;

struct diff_stats {
    double max_abs = 0, max_rel = 0, l2_d2 = 0, l2_a2 = 0;
    long long neq = 0, n = 0;
    float worst_a = 0, worst_b = 0;
};

void accum_diff(diff_stats & s, double a, double b) {
    const double d = std::fabs(a - b);
    if (d > 0) ++s.neq;
    if (d > s.max_abs) {
        s.max_abs = d;
        s.worst_a = (float) a;
        s.worst_b = (float) b;
    }
    const double rel = d / std::max(1e-30, std::max(std::fabs(a), std::fabs(b)));
    if (rel > s.max_rel) s.max_rel = rel;
    s.l2_d2 += d * d;
    s.l2_a2 += a * a;
    ++s.n;
}

void report_diff(const char * what, const diff_stats & s) {
    const double l2rel = std::sqrt(s.l2_d2 / std::max(1e-300, s.l2_a2));
    std::printf("  %-18s max |diff| %9.3g  l2 rel %9.3g  max rel %9.3g  differ %lld / %lld\n", what, s.max_abs,
                l2rel, s.max_rel, s.neq, s.n);
}

struct fixture {
    int n_ff = 0, lat = 0, n_exp = 0, topk = 0, n_tok = 0, npair = 0;
    int64_t up_stride = 0, down_stride = 0;
    dev_buf up, down, up_pk, down_pk;
    dev_buf ids, wts, x, hist, tickets;
    dev_buf x16;               // x's f16 rows (front of the tiled union's gu scratch)
    dev_buf s_gu, s_y, s_acc;  // scalar union / scratch
    dev_buf t_gu, t_y, t_acc;  // tiled union / debug f32 up
    std::vector<float> x_h, wts_h;
    std::vector<int> ids_h;

    fixture(int ff, int l, int ne, int tk, const Tensor & up_t, const Tensor & dn_t, const std::vector<int> & ids_in,
            const std::vector<float> & wts_in, const std::vector<float> & x_in)
        : n_ff(ff),
          lat(l),
          n_exp(ne),
          topk(tk),
          n_tok(kTMax),
          npair(kTMax * tk),
          up_stride((int64_t) ff * (l / 32) * 17),
          down_stride((int64_t) l * (ff / 32) * 17),
          up((size_t) (up_stride * ne) + 64),
          down((size_t) (down_stride * ne) + 64),
          up_pk((size_t) (up_stride * ne) + 64),
          down_pk((size_t) (down_stride * ne) + 64),
          ids((size_t) kTMax * tk * sizeof(int)),
          wts((size_t) kTMax * tk * sizeof(float)),
          x((size_t) kTMax * l * sizeof(float)),
          x16((size_t) kTMax * l * sizeof(__half)),
          hist(hist_ints(kTMax * tk) * sizeof(int)),
          tickets((size_t) 256 * sizeof(int)),
          s_gu((size_t) kTMax * tk * ff * sizeof(float)),
          s_y((size_t) kTMax * tk * l * sizeof(float)),
          s_acc((size_t) kTMax * 3072 * sizeof(float)),
          t_gu((size_t) kTMax * tk * ff * sizeof(float)),
          t_y((size_t) kTMax * tk * l * sizeof(float)),
          t_acc((size_t) kTMax * 3072 * sizeof(float)),
          x_h(x_in),
          wts_h(wts_in),
          ids_h(ids_in) {
        const int64_t up_rowb = (int64_t) up_t.row_bytes();
        const int64_t dn_rowb = (int64_t) dn_t.row_bytes();
        const int64_t dn_keep = (int64_t) ff / 32 * 17;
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
            for (int r = 0; r < ff; ++r) {
                std::memcpy(&tmp[(size_t) r * nb_up * 17],
                            up_t.data + (size_t) e * (size_t) up_t.ne[1] * (size_t) up_rowb + (size_t) r * up_rowb,
                            (size_t) nb_up * 17);
            }
            moe_pack_expert_host(up_dst + (size_t) e * up_stride, tmp.data(), (size_t) nb_up * 17, nb_up, ff);
            for (int r = 0; r < l; ++r) {
                std::memcpy(&tmp[(size_t) r * nb_dn * 17],
                            dn_t.data + (size_t) e * (size_t) dn_t.ne[1] * (size_t) dn_rowb + (size_t) r * dn_rowb,
                            (size_t) dn_keep);
            }
            moe_pack_expert_host(dn_dst + (size_t) e * down_stride, tmp.data(), (size_t) nb_dn * 17, nb_dn, l);
        }
        ck(cudaMemcpy(up_pk.p, up_dst, (size_t) up_stride * ne, cudaMemcpyHostToDevice), "up packed H2D");
        ck(cudaMemcpy(down_pk.p, dn_dst, (size_t) down_stride * ne, cudaMemcpyHostToDevice), "down packed H2D");
        ck(cudaMemcpy(ids.p, ids_in.data(), ids_in.size() * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), wts_in.size() * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
    }

    void resize(int T) {
        n_tok = T;
        npair = T * topk;
        ck(cudaMemcpy(ids.p, ids_h.data(), (size_t) npair * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_h.data(), (size_t) npair * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_h.data(), (size_t) T * lat * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
    }

    bool scalar_run(const chunk_cfg & cfg, MoeLayout lay = MoeLayout{}) const {
        return moe_chunk::moe_chunk_union(n_exp, lay.up ? up_pk.p : up.p, up_stride, lay.down ? down_pk.p : down.p,
                                          down_stride, n_ff, lat, ids.as<const int>(), wts.as<const float>(), topk,
                                          n_tok, x.as<const float>(), s_gu.as<float>(), s_y.as<float>(),
                                          hist.as<int>(), tickets.as<int>(), s_acc.as<float>(), 3072, cfg, lay);
    }

    bool tiled_run(float * y, float * acc, MoeLayout lay = MoeLayout{}) const {
        return moe_tiled::moe_tiled_union(n_exp, lay.up ? up_pk.p : up.p, up_stride, lay.down ? down_pk.p : down.p,
                                          down_stride, n_ff, lat, ids.as<const int>(), wts.as<const float>(), topk,
                                          n_tok, x.as<const float>(), reinterpret_cast<float *>(x16.p), y,
                                          hist.as<int>(), acc, 3072, lay);
    }

    const __half * h16_dev() const {
        return reinterpret_cast<const __half *>(hist.as<const int>() + moe_tiled::tiled_h16_off_ints(npair));
    }

    // The up pass's f32 epilogue value (sqrelu applied), from the tables the last tiled_run left in hist and the x
    // f16 rows tiled_run staged in x16: the reference the fused f16 epilogue must round to bit-identically.
    bool tiled_debug_gu(float * gu_out) const {
        const moe_tiled::TiledJob * jobs_gu =
                reinterpret_cast<const moe_tiled::TiledJob *>(hist.as<const int>() + moe_tiled::TL_JOBS_OFF);
        const int grid_jobs = (int) ((size_t) std::min(n_exp, npair) +
                                     ((size_t) npair + moe_tiled::TL_JOB - 1) / moe_tiled::TL_JOB);
        moe_tiled::tiled_gemm_launch<false, true, false>(up.p, up_stride, jobs_gu, hist.as<const int>(),
                                                         reinterpret_cast<const __half *>(x16.p), lat, gu_out, n_ff,
                                                         lat, grid_jobs);
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    int n_jobs() const {
        int n = 0;
        ck(cudaMemcpy(&n, hist.p, sizeof(int), cudaMemcpyDeviceToHost), "n_jobs D2H");
        return n;
    }

    // scalar's weight bytes for the passes of its mt=4 tile over the union's histogram
    double scalar_bytes(int64_t per_expert) const {
        std::vector<int> h((size_t) moe_chunk::hist_ints(npair));
        ck(cudaMemcpy(h.data(), hist.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost), "hist D2H");
        const int nj = h[0];
        const int * job_n = h.data() + kHistHead + npair;
        double passes = 0.0;
        for (int z = 0; z < nj; ++z) passes += (double) ((job_n[z] + 3) / 4);
        return passes * (double) per_expert;
    }
};

void read_floats(const void * p, size_t n, std::vector<float> & v) {
    v.resize(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "read floats");
}


float h2f(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}

// one MXFP4 row dequantized in double: value = doubled_E2M1(nibble) * 2^(e-128)
void deq_mxfp4_row(const uint8_t * row, int n, double * y) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * p = row + b * 17;
        const double d = std::ldexp(1.0, (int) p[0] - 128);
        for (int j = 0; j < 16; ++j) {
            y[b * 32 + j] = (double) mxfp4_e2m1_doubled(p[1 + j] & 0xF) * d;
            y[b * 32 + j + 16] = (double) mxfp4_e2m1_doubled(p[1 + j] >> 4) * d;
        }
    }
}

float host_sqrelu(float x) {
    if (!(x > 0.0f)) return 0.0f;
    const double t = (double) ELEM_RELU_CLAMP * std::tanh((double) x * (1.0 / (double) ELEM_RELU_CLAMP));
    const float y = (float) t;
    return y * y;
}

// The tiled path's gu/y are pair-major, the scalar union's slot-major: slot_of_pair maps p -> slot from the scalar
// histogram's own pair_t (read before the tiled pass overwrites the buffer).
void check_exact(fixture & f, int T, const chunk_cfg & cfg, int reps, bool noexact) {
    f.resize(T);
    const size_t n_pairs = (size_t) f.npair;
    // The scalar union is the reference here: moe_chunk_union dispatches the tiled path by default at this width,
    // so force the scalar path for the reference run (CHONK_MOE_TILED=0).
    setenv("CHONK_MOE_TILED", "0", 1);
    if (!f.scalar_run(cfg)) fail("scalar union declined the shape");
    unsetenv("CHONK_MOE_TILED");
    ck(cudaDeviceSynchronize(), "scalar sync");
    std::vector<int> pair_t(n_pairs), slot_of_pair(n_pairs);
    ck(cudaMemcpy(pair_t.data(), f.hist.as<const int>() + kHistHead + 3 * (int) n_pairs, n_pairs * sizeof(int),
                  cudaMemcpyDeviceToHost),
       "pair_t D2H");
    for (size_t s = 0; s < n_pairs; ++s) slot_of_pair[(size_t) pair_t[s]] = (int) s;

    if (!f.tiled_run(f.t_y.as<float>(), f.t_acc.as<float>())) fail("tiled union declined");
    ck(cudaDeviceSynchronize(), "tiled sync");
    const int njobs = f.n_jobs();
    int distinct = 0;
    {
        std::vector<char> seen((size_t) f.n_exp, 0);
        for (size_t p = 0; p < n_pairs; ++p) {
            const int e = f.ids_h[p];
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                ++distinct;
            }
        }
    }
    std::printf("T=%d: %zu pairs on %d experts, %d jobs (%.1f pairs/job, %.1f pairs/expert)\n", T, n_pairs, distinct,
                njobs, (double) n_pairs / (double) njobs, (double) n_pairs / (double) distinct);

    if (!f.tiled_debug_gu(f.t_gu.as<float>())) fail("tiled f32 up declined");
    ck(cudaDeviceSynchronize(), "debug f32 up sync");

    std::vector<float> sa, sb;
    {
        const size_t n = n_pairs * (size_t) f.n_ff;
        read_floats(f.s_gu.p, n, sa);
        read_floats(f.t_gu.p, n, sb);
        std::vector<uint16_t> h16v(n);
        ck(cudaMemcpy(h16v.data(), f.h16_dev(), n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "h16 D2H");
        long long h16neq = 0;
        for (size_t i = 0; i < n; ++i)
            h16neq += __half_as_ushort(__float2half_rn(sb[i])) != h16v[i];
        std::printf("  h16 up-vs-f32rounded  differ %lld / %zu\n", h16neq, n);
        if (h16neq != 0) fail("fused f16 up differs from the rounded f32 epilogue");
        diff_stats st;
        for (size_t p = 0; p < n_pairs; ++p) {
            const float * a = sb.data() + p * (size_t) f.n_ff;
            const float * b = sa.data() + (size_t) slot_of_pair[p] * (size_t) f.n_ff;
            for (int r = 0; r < f.n_ff; ++r) accum_diff(st, (double) a[r], (double) b[r]);
        }
        report_diff("gu tiled-scalar", st);
        if (T == 1024 && g_up_host != nullptr) {
            std::mt19937 hrng(7u);
            std::vector<double> w((size_t) f.lat);
            double worst_s = 0, worst_t = 0, l1max = 0;
            for (int sm = 0; sm < 80; ++sm) {
                const int pair = (int) (hrng() % (unsigned) n_pairs);
                const int row = (int) (hrng() % (unsigned) f.n_ff);
                const int e = f.ids_h[(size_t) pair];
                deq_mxfp4_row(g_up_host + (size_t) e * (size_t) g_up_ne1 * (size_t) g_up_rowb +
                                      (size_t) row * (size_t) g_up_rowb,
                              f.lat, w.data());
                const int tok = pair / f.topk;
                double ref = 0, l1 = 0;
                for (int k = 0; k < f.lat; ++k) {
                    const float xh = h2f(__half_as_ushort(__float2half_rn(f.x_h[(size_t) tok * f.lat + k])));
                    const double t = w[(size_t) k] * (double) xh;
                    ref += t;
                    l1 += std::fabs(t);
                }
                const float act = host_sqrelu((float) ref);
                const double sv = (double) sa[(size_t) slot_of_pair[pair] * (size_t) f.n_ff + row];
                const double tv = (double) sb[(size_t) pair * (size_t) f.n_ff + row];
                worst_s = std::max(worst_s, std::fabs(sv - (double) act));
                worst_t = std::max(worst_t, std::fabs(tv - (double) act));
                l1max = std::max(l1max, l1);
            }
            std::printf("  host f64 (80 samples): scalar max|diff| %.3g (%.2g of L1 %.3g), tiled max|diff| %.3g (%.2g of L1)\n",
                        worst_s, worst_s / l1max, l1max, worst_t, worst_t / l1max);
        }
    }
    {
        const size_t n = n_pairs * (size_t) f.lat;
        read_floats(f.s_y.p, n, sa);
        read_floats(f.t_y.p, n, sb);
        diff_stats st;
        for (size_t p = 0; p < n_pairs; ++p) {
            const float * a = sb.data() + p * (size_t) f.lat;
            const float * b = sa.data() + (size_t) slot_of_pair[p] * (size_t) f.lat;
            for (int r = 0; r < f.lat; ++r) accum_diff(st, (double) a[r], (double) b[r]);
        }
        report_diff("y tiled-scalar", st);
    }
    {
        const size_t n = (size_t) T * 3072;
        read_floats(f.s_acc.p, n, sa);
        read_floats(f.t_acc.p, n, sb);
        diff_stats st;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < f.lat; ++r) {
                const size_t i = (size_t) t * 3072 + r;
                accum_diff(st, (double) sb[i], (double) sa[i]);
            }
        report_diff("accum tiled-scalar", st);
    }

    // The packed-plane weights decode to the same f16 tile, so the packed tiled run must be bit-identical to ggml's.
    if (!noexact) {
    std::vector<uint16_t> h16_ggml(n_pairs * (size_t) f.n_ff);
    ck(cudaMemcpy(h16_ggml.data(), f.h16_dev(), h16_ggml.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
       "h16 ggml D2H");
    if (!f.tiled_run(f.s_y.as<float>(), f.s_acc.as<float>(), MoeLayout{true, true})) {
        fail("tiled packed declined");
    }
    ck(cudaDeviceSynchronize(), "tiled packed sync");
    {
        std::vector<uint16_t> h16_pk(h16_ggml.size());
        ck(cudaMemcpy(h16_pk.data(), f.h16_dev(), h16_pk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
           "h16 pk D2H");
        long long dh = 0;
        for (size_t i = 0; i < h16_ggml.size(); ++i) dh += h16_pk[i] != h16_ggml[i];
        std::printf("  h16 packed-ggml    differ %lld / %zu\n", dh, h16_ggml.size());
        const size_t ny = n_pairs * (size_t) f.lat;
        read_floats(f.t_y.p, ny, sa);
        read_floats(f.s_y.p, ny, sb);
        diff_stats sty;
        for (size_t i = 0; i < ny; ++i) accum_diff(sty, (double) sa[i], (double) sb[i]);
        report_diff("y packed-ggml", sty);
        const size_t na = (size_t) T * 3072;
        read_floats(f.t_acc.p, na, sa);
        read_floats(f.s_acc.p, na, sb);
        diff_stats sta;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < f.lat; ++r) {
                const size_t i = (size_t) t * 3072 + r;
                accum_diff(sta, (double) sa[i], (double) sb[i]);
            }
        report_diff("accum packed-ggml", sta);
        if (dh != 0 || sty.neq != 0 || sta.neq != 0) fail("packed and 17-byte tiled outputs differ");
    }

    // CHONK_MOE_TILED=1 through moe_chunk_union must dispatch the tiled path (same outputs as the direct call).
    setenv("CHONK_MOE_TILED", "1", 1);
    if (!f.scalar_run(cfg)) fail("dispatched union declined");
    unsetenv("CHONK_MOE_TILED");
    ck(cudaDeviceSynchronize(), "dispatch sync");
    {
        std::vector<uint16_t> h16_disp(h16_ggml.size());
        ck(cudaMemcpy(h16_disp.data(), f.h16_dev(), h16_disp.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
           "h16 dispatch D2H");
        long long dh = 0;
        for (size_t i = 0; i < h16_ggml.size(); ++i) dh += h16_disp[i] != h16_ggml[i];
        const size_t na = (size_t) T * 3072;
        read_floats(f.t_acc.p, na, sa);
        read_floats(f.s_acc.p, na, sb);
        diff_stats sta;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < f.lat; ++r) {
                const size_t i = (size_t) t * 3072 + r;
                accum_diff(sta, (double) sa[i], (double) sb[i]);
            }
        const size_t ny = n_pairs * (size_t) f.lat;
        read_floats(f.t_y.p, ny, sa);
        read_floats(f.s_y.p, ny, sb);
        diff_stats sty;
        for (size_t i = 0; i < ny; ++i) accum_diff(sty, (double) sa[i], (double) sb[i]);
        std::printf("  dispatch CHONK_MOE_TILED: h16 diff %lld, y diff %lld, accum diff %lld\n", dh, sty.neq,
                    sta.neq);
        if (dh != 0 || sty.neq != 0 || sta.neq != 0) {
            fail("CHONK_MOE_TILED dispatch differs from the direct tiled call");
        }
    }
    }

    // Cost: the scalar union, the tiled union, and each tiled stage, plus scalar up/down kernels for the before rows.
    f.resize(T);
    const int rt = cfg.rt > 0 ? cfg.rt : moe_chunk_rt(T);
    const int64_t per_proj = (int64_t) f.n_ff * (int64_t) f.lat * 17 / 32;  // one expert's up or down slice
    setenv("CHONK_MOE_TILED", "0", 1);
    if (!f.scalar_run(cfg)) fail("scalar union declined");
    ck(cudaDeviceSynchronize(), "pre-sync");
    const double sb_up = f.scalar_bytes(per_proj);  // one projection's slice over the union's pair-tile passes
    const double t_up_scalar = min_us(
            [&] {
                moe_chunk::moe_chunk_up_t<4, 2, 8, moe_chunk::MOE_CHUNK_MINB_428, false>(
                        f.up.p, f.up_stride, f.hist.as<const int>(), f.x.as<const float>(), f.lat, f.topk,
                        f.s_gu.as<float>(), f.n_ff, f.npair, f.tickets.as<int>(), rt);
            },
            reps, 5);
    const double t_dn_scalar = min_us(
            [&] {
                moe_chunk::moe_chunk_down_t<4, 2, 8, moe_chunk::MOE_CHUNK_MINB_428, false>(
                        f.down.p, f.down_stride, f.hist.as<const int>(), f.s_gu.as<const float>(), f.n_ff,
                        f.wts.as<const float>(), f.s_y.as<float>(), f.s_acc.as<float>(), 3072, f.lat, f.topk,
                        f.n_tok, f.npair, f.tickets.as<int>(), rt);
            },
            reps, 5);
    const double t_scalar = min_us([&] { f.scalar_run(cfg); }, reps, 5);
    unsetenv("CHONK_MOE_TILED");

    if (!f.tiled_run(f.t_y.as<float>(), f.t_acc.as<float>())) fail("tiled union declined");
    ck(cudaDeviceSynchronize(), "pre-tiled-sync");
    const double t_tiled = min_us([&] { f.tiled_run(f.t_y.as<float>(), f.t_acc.as<float>()); }, reps, 5);

    // the tiled tables from the last tiled_run
    const size_t n_pairs_s = (size_t) f.npair;
    const int njobs_t = f.n_jobs();
    const size_t jobs_alloc = moe_tiled::tiled_jobs_alloc((int) n_pairs_s);
    auto * jobs_gu = reinterpret_cast<moe_tiled::TiledJob *>(f.hist.as<int>() + moe_tiled::TL_JOBS_OFF);
    auto * jobs_dn = jobs_gu + jobs_alloc;
    auto * h16 = reinterpret_cast<__half *>(f.hist.as<int>() + moe_tiled::tiled_h16_off_ints((int) n_pairs_s));
    const int grid_jobs =
            (int) ((size_t) std::min(f.n_exp, (int) n_pairs_s) +
                   ((size_t) n_pairs_s + moe_tiled::TL_JOB - 1) / moe_tiled::TL_JOB);
    auto * njobs_p = f.hist.as<int>();
    const size_t n_gu = n_pairs_s * (size_t) f.n_ff;
    const double t_jobs = min_us(
            [&] {
                cudaMemsetAsync(f.hist.as<int>() + moe_tiled::TL_CNT_OFF, 0, (size_t) f.n_exp * sizeof(int));
                moe_tiled::k_tiled_count<<<(f.npair + 255) / 256, 256>>>(f.ids.as<const int>(), f.npair,
                                                                         f.hist.as<int>() + moe_tiled::TL_CNT_OFF);
                moe_tiled::k_tiled_jobbase<<<1, ((f.n_exp + 31) / 32) * 32>>>(
                        f.hist.as<const int>() + moe_tiled::TL_CNT_OFF, f.n_exp,
                        f.hist.as<int>() + moe_tiled::TL_JBASE_OFF, njobs_p);
                moe_tiled::k_tiled_fill<<<f.n_exp, moe_tiled::TL_FILL_THREADS>>>(
                        f.ids.as<const int>(), f.npair, f.topk, f.hist.as<const int>() + moe_tiled::TL_CNT_OFF,
                        f.hist.as<const int>() + moe_tiled::TL_JBASE_OFF, jobs_gu, jobs_dn);
            },
            reps, 5);
    // the kernels below read the tables just rebuilt
    if (!f.tiled_run(f.t_y.as<float>(), f.t_acc.as<float>())) fail("tiled union declined");
    ck(cudaDeviceSynchronize(), "tables sync");
    auto * x16 = reinterpret_cast<__half *>(f.x16.p);
    // tiled_run left h16 holding the up pass's f16 rows for the down GEMM, and x16 holding x's f16 rows.
    const double t_dn_gemm = min_us(
            [&] {
                moe_tiled::tiled_gemm_launch<false, false, false>(f.down.p, f.down_stride, jobs_dn, njobs_p, h16,
                                                                  f.n_ff, f.t_y.as<float>(), f.lat, f.n_ff,
                                                                  grid_jobs);
            },
            reps, 5);
    const double t_dn_pk = min_us(
            [&] {
                moe_tiled::tiled_gemm_launch<true, false, false>(f.down_pk.p, f.down_stride, jobs_dn, njobs_p, h16,
                                                                 f.n_ff, f.t_y.as<float>(), f.lat, f.n_ff,
                                                                 grid_jobs);
            },
            reps, 5);
    const double t_f16x = min_us(
            [&] {
                moe_tiled::k_tiled_f16<<<moe_tiled::tl_blocks(((size_t) f.n_tok * f.lat + 7) / 8), 256>>>(
                        f.x.as<const float>(), x16, (size_t) f.n_tok * f.lat);
            },
            reps, 5);
    const double t_up_gemm = min_us(
            [&] {
                moe_tiled::tiled_gemm_launch<false, true, true>(f.up.p, f.up_stride, jobs_gu, njobs_p, x16, f.lat,
                                                                h16, f.n_ff, f.lat, grid_jobs);
            },
            reps, 5);
    const double t_up_tiled = min_us(
            [&] {
                moe_tiled::k_tiled_f16<<<moe_tiled::tl_blocks(((size_t) f.n_tok * f.lat + 7) / 8), 256>>>(
                        f.x.as<const float>(), x16, (size_t) f.n_tok * f.lat);
                moe_tiled::tiled_gemm_launch<false, true, true>(f.up.p, f.up_stride, jobs_gu, njobs_p, x16, f.lat,
                                                                h16, f.n_ff, f.lat, grid_jobs);
            },
            reps, 5);
    const double t_dn_tiled = t_dn_gemm;
    const double t_up_pk = min_us(
            [&] {
                moe_tiled::k_tiled_f16<<<moe_tiled::tl_blocks(((size_t) f.n_tok * f.lat + 7) / 8), 256>>>(
                        f.x.as<const float>(), x16, (size_t) f.n_tok * f.lat);
                moe_tiled::tiled_gemm_launch<true, true, true>(f.up_pk.p, f.up_stride, jobs_gu, njobs_p, x16, f.lat,
                                                               h16, f.n_ff, f.lat, grid_jobs);
            },
            reps, 5);
    const double t_mix = min_us(
            [&] {
                moe_tiled::k_tiled_mix<<<moe_tiled::tl_blocks(((size_t) f.n_tok * f.lat + 7) / 8), 256>>>(
                        f.t_y.as<const float>(), f.wts.as<const float>(), f.topk, f.n_tok, f.lat, f.t_acc.as<float>(),
                        3072);
            },
            reps, 5);

    const double tiled_weight_bytes = (double) njobs_t * (double) per_proj;
    const double flops = 2.0 * (double) n_pairs_s * (double) f.n_ff * (double) f.lat;
    std::printf("  scalar union  %8.1f us total | up %8.1f us %5.0f GB/s (%.0f MB) | down %8.1f us %5.0f GB/s\n",
                t_scalar, t_up_scalar, sb_up / t_up_scalar / 1e3, sb_up / 1e6, t_dn_scalar,
                sb_up / t_dn_scalar / 1e3);
    std::printf("  tiled  union  %8.1f us total | up %8.1f us %5.0f GB/s (%.0f MB) | f16x %6.1f | down %8.1f us %5.0f GB/s"
                " | mix %6.1f | jobtable %6.1f\n",
                t_tiled, t_up_tiled, tiled_weight_bytes / t_up_tiled / 1e3, tiled_weight_bytes / 1e6, t_f16x,
                t_dn_tiled, tiled_weight_bytes / t_dn_tiled / 1e3, t_mix, t_jobs);
    std::printf("  tile up    %8.1f us  %5.1f TFLOPS  %5.0f GB/s (weights %.0f MB, %d jobs) | +f16x %8.1f us\n",
                t_up_gemm, flops / t_up_gemm / 1e6, tiled_weight_bytes / t_up_gemm / 1e3, tiled_weight_bytes / 1e6,
                njobs_t, t_up_tiled);
    std::printf("  tile down  %8.1f us  %5.1f TFLOPS  %5.0f GB/s\n", t_dn_gemm, flops / t_dn_gemm / 1e6,
                tiled_weight_bytes / t_dn_gemm / 1e3);
    std::printf("  tiled packed: up %8.1f us  %5.1f TFLOPS %5.0f GB/s | down %8.1f us  %5.1f TFLOPS %5.0f GB/s\n",
                t_up_pk, flops / t_up_pk / 1e6, tiled_weight_bytes / t_up_pk / 1e3, t_dn_pk, flops / t_dn_pk / 1e6,
                tiled_weight_bytes / t_dn_pk / 1e3);
    std::printf("  tiled/scalar union: %.2fx (up %.2fx, down %.2fx); jobs %d, tiled weight reads %.2fx scalar's\n",
                t_scalar / t_tiled, t_up_scalar / t_up_tiled, t_dn_scalar / t_dn_tiled, njobs_t,
                (double) njobs_t / std::max(1e-9, sb_up / (double) per_proj));
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    int reps = 5;
    std::vector<int> Ts = {64, 370, 1024, 2048, 4096};
    bool noexact = false;
    std::string routes;  // optional printf pattern (%d = T) over the dumper's binary routes files
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "-T" && i + 1 < argc) {
            Ts.clear();
            std::string s = argv[++i];
            for (size_t j = 0; j < s.size();) {
                size_t k = s.find(',', j);
                if (k == std::string::npos) k = s.size();
                if (k > j) Ts.push_back(std::atoi(s.substr(j, k - j).c_str()));
                j = k + 1;
            }
        } else if (a == "-routes" && i + 1 < argc) {
            routes = argv[++i];
        } else if (a == "-noexact") {
            noexact = true;
        } else {
            gguf = argv[i];
        }
    }
    unsetenv("CHONK_MOE_TILED");

    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device: %s (sm_%d%d, %d SMs, %.1f of %.1f GB free)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, (double) free_b / 1e9, (double) total_b / 1e9);

    try {
        Gguf g(gguf);
        const Tensor & up_t = g.t("blk.10.ffn_up_exps.weight");
        const Tensor & dn_t = g.t("blk.10.ffn_down_exps.weight");
        if (up_t.type != T_MXFP4 || dn_t.type != T_MXFP4) {
            fail("blk.10's routed experts are not MXFP4");
            return 1;
        }
        const int lat = (int) up_t.ne[0];
        const int n_ff_full = (int) up_t.ne[1];
        const int n_exp = (int) up_t.ne[2];
        const int n_ff = n_ff_full / 2;
        const int topk = 10;
        std::printf("blk.10 experts: up %d x %d, down %d x %d, %d experts; card slice %d up rows / %d down columns\n",
                    lat, n_ff_full, (int) dn_t.ne[0], (int) dn_t.ne[1], n_exp, n_ff, n_ff);
        g_up_host = (const uint8_t *) up_t.data;
        g_up_rowb = (int64_t) up_t.row_bytes();
        g_up_ne1 = (int64_t) up_t.ne[1];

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

        fixture f(n_ff, lat, n_exp, topk, up_t, dn_t, ids, wts, x);

        for (const int T : Ts) {
            chunk_cfg cfg = moe_chunk_cfg(T);
            if (cfg.rt <= 0) cfg.rt = moe_chunk_rt(T);
            const size_t npair_t = (size_t) T * (size_t) topk;
            for (size_t p = 0; p < npair_t; ++p) {
                f.ids_h[p] = ids[p];
                f.wts_h[p] = wts[p];
            }
            if (!routes.empty()) {
                char fn[512];
                std::snprintf(fn, sizeof fn, routes.c_str(), T);
                if (FILE * fp = std::fopen(fn, "rb")) {
                    int hdr[2] = {0, 0};
                    std::vector<int> ri(npair_t);
                    std::vector<float> rw(npair_t);
                    const bool ok = std::fread(hdr, sizeof hdr, 1, fp) == 1 && hdr[0] == T && hdr[1] == topk &&
                                    std::fread(ri.data(), sizeof(int), npair_t, fp) == npair_t &&
                                    std::fread(rw.data(), sizeof(float), npair_t, fp) == npair_t;
                    std::fclose(fp);
                    if (ok) {
                        for (size_t p = 0; p < npair_t; ++p) {
                            f.ids_h[p] = ri[p];
                            f.wts_h[p] = rw[p];
                        }
                        std::printf("  routes: %s (%d tokens)\n", fn, T);
                    } else {
                        fail("routes file header or size mismatch");
                    }
                }
            }
            check_exact(f, T, cfg, T >= 2048 ? std::max(1, reps - 2) : reps, noexact);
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
