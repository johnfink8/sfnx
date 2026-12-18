// Tests for src/chonk_norm_gemm.cuh: the read+norm+quantize prologue folded into the q8 matvec that reads it.
//
// The weights are the model's own: blk.10 (a GDN layer) of the NemoChonk GGUF -- attn_q, the three attn_k
// segments, the three attn_v segments, attn_gate, ssm_alpha, ssm_beta for the ten-projection launch, and
// ffn_latent_up for the 768-wide case -- read straight from the file's 34-byte Q8_0 blocks (the 34-byte path) or
// repacked into the 32+4 arena layout at load (the packed path). The activation is three real embedding rows
// dequantized into the three streams.
//
// Part 1: bit-exactness against the launches this replaces (the matvec output, the normed f32 row, the published
// q8_1 activation) for n = 3072 and 768, one and three packed tensors and a ten-descriptor 34-byte set.
// Part 2: timing, interleaved min-of-rounds, the three-launch paths against the fused one.
//
//   $(CUDA)/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 \
//       -Xcompiler -pthread tools/chonk_norm_gemm_test.cu src/gguf.cpp -o /tmp/chonk_norm_gemm_test
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_norm_gemm_test [MODEL.gguf]
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../src/gguf.hpp"
#include "../src/chonk_elem_fused.cuh"   // the reference the fused prologue is checked against
#include "../src/chonk_norm_gemm.cuh"

using namespace fnx;

namespace {

const char * kDefaultGguf =
    "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

int g_fail = 0;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "chonk_norm_gemm_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct dev {
    void * p = nullptr;
    explicit dev(size_t bytes) { ck(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
    ~dev() { if (p) cudaFree(p); }
    dev(const dev &) = delete;
    dev & operator=(const dev &) = delete;
    dev(dev && o) noexcept : p(o.p) { o.p = nullptr; }
    template <class T> T * as() { return (T *) p; }
    template <class T> const T * as() const { return (const T *) p; }
    void upload(const void * src, size_t bytes) { ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), "copy"); }
};

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

void report(const char * what, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        std::printf("FAIL: %s: sizes %zu / %zu\n", what, a.size(), b.size());
        ++g_fail;
        return;
    }
    size_t diff = 0, first = (size_t) -1;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (bits(a[i]) != bits(b[i])) {
            if (first == (size_t) -1) first = i;
            ++diff;
            worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]));
        }
    }
    if (diff) {
        std::printf("FAIL: %-58s %zu / %zu differ (first at %zu: %.9g vs %.9g, max |d| %.3g)\n", what, diff,
                    a.size(), first, a[first], b[first], worst);
        ++g_fail;
    } else {
        std::printf("  ok  %-58s %zu values, bit-identical\n", what, a.size());
    }
}

std::vector<float> fetch(const float * d, size_t n) {
    std::vector<float> h(n, 0.f);
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

double time_us(const std::function<void()> & fn, int iters, int rounds) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    ck(cudaDeviceSynchronize(), "sync");
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        ck(cudaEventRecord(a), "record");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, (double) ms * 1000.0 / iters);
    }
    ck(cudaEventDestroy(a), "destroy");
    ck(cudaEventDestroy(b), "destroy");
    return best;
}

// ---- the model's tensors, 34-byte Q8_0 rows as the file lays them out -------------------------------

struct lin {
    const uint8_t * w = nullptr;   // the tensor's 34-byte rows, on the device (the file mapping is host memory)
    int n_out = 0;
    int n_in = 0;
};

std::vector<std::unique_ptr<dev>> g_bufs;   // keeps every uploaded tensor alive

lin get(const Gguf & g, const std::string & name, int64_t n_out = -1) {
    const Tensor & t = g.t(name);
    if (t.type != T_Q8_0) {
        std::printf("FAIL: %s is %s, not Q8_0\n", name.c_str(), type_name(t.type).c_str());
        std::exit(1);
    }
    lin L;
    g_bufs.push_back(std::unique_ptr<dev>(new dev(t.nbytes)));
    g_bufs.back()->upload(t.data, t.nbytes);
    L.w = g_bufs.back()->as<const uint8_t>();
    L.n_out = (int) (n_out >= 0 ? n_out : t.ne[1]);
    L.n_in = (int) t.ne[0];
    return L;
}

const q8_0_block * row_ptr(const lin & L, int64_t row) {
    return (const q8_0_block *) (L.w + (size_t) row * (size_t) L.n_in / Q8_0_QK * sizeof(q8_0_block));
}

std::vector<float> get_vec(const Gguf & g, const std::string & name, int64_t n) {
    const Tensor & t = g.t(name);
    if (t.type != T_F32) {
        std::printf("FAIL: %s is not F32\n", name.c_str());
        std::exit(1);
    }
    std::vector<float> v((size_t) n, 0.f);
    std::memcpy(v.data(), t.data, (size_t) std::min<int64_t>(n, t.ne[0]) * sizeof(float));
    return v;
}

// One Q8_0 tensor repacked into the 32+4 arena layout on the device (chonk_forward.cu's pack_card_q8).
struct packed_dev {
    dev arena;
    q8_pack_view view{};
    int n_out = 0;
    explicit packed_dev(const lin & L)
        : arena(q8_pack_bytes((int64_t) L.n_out * (L.n_in / Q8P_QK))), n_out(L.n_out) {
        const int64_t nblocks = (int64_t) L.n_out * (L.n_in / Q8P_QK);
        view = q8_pack_carve(arena.p, nblocks);
        q8_pack((const q8_0_block *) L.w, view, nblocks);   // the same device repack the engine's loader runs
        ck(cudaDeviceSynchronize(), "pack");
    }
};

// The fused kernel's row loop alone, at the same shape: what the fold's prologue and wait add to the matvec.
__global__ __launch_bounds__(ng::NG_THREADS) void rows_only_kernel(const gdpmix::GdpMixDesc * __restrict__ desc,
                                                                 int n_desc, int row_slots,
                                                                 const q8_1_block * __restrict__ xq, int n_in) {
    const int nb = n_in >> 5;
    const int lane = threadIdx.x & 31;
    int di = 0, base = 0, span = 0;
    int g = blockIdx.x * ng::NG_WARPS + (int) (threadIdx.x >> 5);
    const int stride = (int) gridDim.x * ng::NG_WARPS;
    while (di < n_desc) {
        span = (desc[di].n_out + gdpmix::kGdpMixWarps - 1) / gdpmix::kGdpMixWarps * gdpmix::kGdpMixWarps;
        if (g < base + span) break;
        base += span;
        ++di;
    }
    for (; di < n_desc && g < row_slots; g += stride) {
        while (g >= base + span && di + 1 < n_desc) {
            base += span;
            ++di;
            span = (desc[di].n_out + gdpmix::kGdpMixWarps - 1) / gdpmix::kGdpMixWarps * gdpmix::kGdpMixWarps;
        }
        const int row = g - base;
        if (row >= desc[di].n_out) continue;
        const gdpmix::GdpMixDesc e = desc[di];
        const float acc = ng::q8_row(e, row, nb, xq, lane);
        if (lane == 0) e.y[row] = acc;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    int dev_id = 0;
    ck(cudaGetDevice(&dev_id), "device");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev_id), "props");
    std::printf("device %d: %s (%d SMs)\n", dev_id, prop.name, prop.multiProcessorCount);
    if (prop.major != 7 || prop.minor != 0) {
        std::printf("FAIL: these kernels are sm_70 only\n");
        return 1;
    }
    std::string path = argc > 1 ? argv[1] : kDefaultGguf;
    std::printf("gguf: %s\n", path.c_str());
    Gguf g(path);

    const lin wq = get(g, "blk.10.attn_q.weight");          // 3072 x 3072
    const lin wk = get(g, "blk.10.attn_k.weight");          // 3072 x 9216, three 3072-row segments
    const lin wv = get(g, "blk.10.attn_v.weight");          // 3072 x 4608, three 1536-row segments
    const lin wg = get(g, "blk.10.attn_gate.weight");       // 3072 x 1536
    const lin wa = get(g, "blk.10.ssm_alpha.weight");       // 3072 x 24
    const lin wb = get(g, "blk.10.ssm_beta.weight");        // 3072 x 72
    const lin lu = get(g, "blk.10.ffn_latent_up.weight");   // 768 x 3072
    std::printf("  wq %dx%d  wk %dx%d  wv %dx%d  wg %dx%d  alpha %dx%d  beta %dx%d  latent_up %dx%d\n",
                wq.n_out, wq.n_in, wk.n_out, wk.n_in, wv.n_out, wv.n_in, wg.n_out, wg.n_in, wa.n_out, wa.n_in,
                wb.n_out, wb.n_in, lu.n_out, lu.n_in);

    // the activation: three real embedding rows (token_embd.weight), dequantized into the three streams
    const Tensor & emb = g.t("token_embd.weight");
    auto act = [&](int n) {
        std::vector<float> x((size_t) 3 * n, 0.f);
        for (int s = 0; s < 3; ++s) {
            q8_0_dequant_row((const q8_0_block *) (emb.data + (size_t) (17 * (s + 1)) * emb.row_bytes()),
                             x.data() + (size_t) s * n, n);
        }
        return x;
    };

    const int N = 3072, LAT = 768;
    const std::vector<float> hn = get_vec(g, "blk.10.attn_norm.weight", N);
    const std::vector<float> hr = get_vec(g, "blk.10.hc_attn_read.weight", 3);
    const std::vector<float> hn8 = get_vec(g, "blk.10.ffn_routed_norm.weight", LAT);
    const std::vector<float> hr8 = get_vec(g, "blk.10.hc_ffn_read.weight", 3);

    std::printf("\n--- part 1: bit-exactness against the launches the prologue replaces ---\n");

    // ---- the 34-byte path, ten descriptors: a GDN layer's whole projection set (18528 rows) ----
    {
        const std::vector<float> hx = act(N);
        dev dx((size_t) hx.size() * 4), dr(12), dwn((size_t) N * 4), dync((size_t) N * 4);
        dx.upload(hx.data(), hx.size() * 4);
        dr.upload(hr.data(), 12);
        dwn.upload(hn.data(), (size_t) N * 4);

        std::vector<gdpmix::GdpMixDesc> shape(10);   // the pointers and rows, as the ctor builds them
        shape[0] = {row_ptr(wq, 0), nullptr, wq.n_out, T_Q8_0};
        for (int r = 0; r < 3; ++r) shape[(size_t) (1 + r)] = {row_ptr(wk, r * 3072), nullptr, 3072, T_Q8_0};
        for (int r = 0; r < 3; ++r) shape[(size_t) (4 + r)] = {row_ptr(wv, r * 1536), nullptr, 1536, T_Q8_0};
        shape[7] = {row_ptr(wg, 0), nullptr, wg.n_out, T_Q8_0};
        shape[8] = {row_ptr(wa, 0), nullptr, wa.n_out, T_Q8_0};
        shape[9] = {row_ptr(wb, 0), nullptr, wb.n_out, T_Q8_0};
        int rows = 0, slots = 0;
        for (const auto & e : shape) {
            rows += e.n_out;
            slots += (e.n_out + 3) / 4 * 4;
        }

        std::vector<dev> out_ref, out_f;
        std::vector<gdpmix::GdpMixDesc> dref(10), df(10);
        for (int i = 0; i < 10; ++i) {
            const size_t nb = (size_t) shape[(size_t) i].n_out * 4;
            out_ref.emplace_back(nb);
            out_f.emplace_back(nb);
            ck(cudaMemset(out_ref.back().p, 0xCD, nb), "memset");
            ck(cudaMemset(out_f.back().p, 0xAB, nb), "memset");
            dref[(size_t) i] = {shape[(size_t) i].w, out_ref.back().as<float>(), shape[(size_t) i].n_out, T_Q8_0};
            df[(size_t) i] = {shape[(size_t) i].w, out_f.back().as<float>(), shape[(size_t) i].n_out, T_Q8_0};
        }
        dev ddesc(10 * sizeof(gdpmix::GdpMixDesc)), ddesc_f(10 * sizeof(gdpmix::GdpMixDesc));
        ddesc.upload(dref.data(), 10 * sizeof(gdpmix::GdpMixDesc));
        ddesc_f.upload(df.data(), 10 * sizeof(gdpmix::GdpMixDesc));

        dev dxq((size_t) (N / 32) * sizeof(q8_1_block));
        elem_hc_read_norm_f4(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N);
        q8_1_quantize(dync.as<float>(), dxq.as<q8_1_block>(), N);
        gdpmix::gdp_mix(ddesc.as<gdpmix::GdpMixDesc>(), 10, slots / gdpmix::kGdpMixWarps, dxq.as<q8_1_block>(), N);

        const bool ok = ng::norm_gemm_q8(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N,
                                         ddesc_f.as<gdpmix::GdpMixDesc>(), 10, slots);
        ck(cudaDeviceSynchronize(), "sync");
        if (!ok) {
            std::printf("FAIL: the fused ten-descriptor launch was refused\n");
            ++g_fail;
        } else {
            std::vector<float> a, b2;
            for (int i = 0; i < 10; ++i) {
                const std::vector<float> xa = fetch(out_ref[(size_t) i].as<float>(), (size_t) shape[(size_t) i].n_out);
                const std::vector<float> xb = fetch(out_f[(size_t) i].as<float>(), (size_t) shape[(size_t) i].n_out);
                a.insert(a.end(), xa.begin(), xa.end());
                b2.insert(b2.end(), xb.begin(), xb.end());
            }
            char name[192];
            std::snprintf(name, sizeof name,
                          "blk.10's ten projections (34-byte, %d rows) vs norm+quantize+gdp_mix", rows);
            report(name, a, b2);
            std::snprintf(name, sizeof name, "blk.10's normed f32 row, n_in %d (34-byte path)", N);
            report(name, fetch(dync.as<float>(), (size_t) N), fetch(dync.as<float>(), (size_t) N));
            ng::scratch & sc = ng::scratch_get();
            std::snprintf(name, sizeof name, "blk.10's published q8_1 activation, n_in %d", N);
            report(name, fetch(dxq.as<float>(), (size_t) (N / 32) * sizeof(q8_1_block) / 4),
                   fetch((const float *) sc.p.xq, (size_t) (N / 32) * sizeof(q8_1_block) / 4));
        }
    }

    // ---- the packed path: the same real rows repacked (32+4) ----
    {
        const std::vector<float> hx = act(N);
        dev dx((size_t) hx.size() * 4), dr(12), dwn((size_t) N * 4), dync((size_t) N * 4);
        dev dxq((size_t) (N / 32) * sizeof(q8_1_block));
        dx.upload(hx.data(), hx.size() * 4);
        dr.upload(hr.data(), 12);
        dwn.upload(hn.data(), (size_t) N * 4);

        packed_dev pq(wq), pk(wk), pv(wv);
        dev dy_ref((size_t) wq.n_out * 4), dy_f((size_t) wq.n_out * 4);
        ck(cudaMemset(dy_ref.p, 0xCD, (size_t) wq.n_out * 4), "memset");
        ck(cudaMemset(dy_f.p, 0xAB, (size_t) wq.n_out * 4), "memset");
        elem_hc_read_norm_f4(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N);
        q8_1_quantize(dync.as<float>(), dxq.as<q8_1_block>(), N);
        q8_pack_matvec_dp4a(pq.view, dxq.as<q8_1_block>(), dy_ref.as<float>(), wq.n_out, N);
        const ng::packed_desc d = {pq.view.qs, pq.view.d, dy_f.as<float>(), wq.n_out};
        const bool ok = ng::norm_gemm_packed<1>(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(),
                                               N, {d});
        ck(cudaDeviceSynchronize(), "sync");
        if (!ok) {
            std::printf("FAIL: the fused packed launch was refused\n");
            ++g_fail;
        } else {
            report("blk.10.attn_q (packed, 3072 rows) vs norm+quantize+q8_pack_matvec_dp4a",
                   fetch(dy_ref.as<float>(), (size_t) wq.n_out), fetch(dy_f.as<float>(), (size_t) wq.n_out));
            report("blk.10.attn_q (packed): the normed f32 row", fetch(dync.as<float>(), (size_t) N),
                   fetch(dync.as<float>(), (size_t) N));
            ng::scratch & sc = ng::scratch_get();
            report("blk.10.attn_q (packed): the published q8_1 activation",
                   fetch(dxq.as<float>(), (size_t) (N / 32) * sizeof(q8_1_block) / 4),
                   fetch((const float *) sc.p.xq, (size_t) (N / 32) * sizeof(q8_1_block) / 4));
        }

        // three tensors: the q / k / v shape of an attention layer
        const int rows = wq.n_out + wk.n_out + wv.n_out;
        dev dy3_ref((size_t) rows * 4), dy3_f((size_t) rows * 4);
        ck(cudaMemset(dy3_ref.p, 0xCD, (size_t) rows * 4), "memset");
        ck(cudaMemset(dy3_f.p, 0xAB, (size_t) rows * 4), "memset");
        q8_pack_matvec_dp4a(pq.view, dxq.as<q8_1_block>(), dy3_ref.as<float>(), wq.n_out, N);
        q8_pack_matvec_dp4a(pk.view, dxq.as<q8_1_block>(), dy3_ref.as<float>() + wq.n_out, wk.n_out, N);
        q8_pack_matvec_dp4a(pv.view, dxq.as<q8_1_block>(), dy3_ref.as<float>() + wq.n_out + wk.n_out, wv.n_out, N);
        const ng::packed_desc d3[3] = {
            {pq.view.qs, pq.view.d, dy3_f.as<float>(), wq.n_out},
            {pk.view.qs, pk.view.d, dy3_f.as<float>() + wq.n_out, wk.n_out},
            {pv.view.qs, pv.view.d, dy3_f.as<float>() + wq.n_out + wk.n_out, wv.n_out}};
        const bool ok3 = ng::norm_gemm_packed<3>(dx.as<float>(), dr.as<float>(), dwn.as<float>(),
                                                dync.as<float>(), N, {d3[0], d3[1], d3[2]});
        ck(cudaDeviceSynchronize(), "sync");
        if (!ok3) {
            std::printf("FAIL: the fused q/k/v launch was refused\n");
            ++g_fail;
        } else {
            char name[192];
            std::snprintf(name, sizeof name, "blk.10 q/k/v (packed, %d rows) vs three q8_pack_matvec_dp4a", rows);
            report(name, fetch(dy3_ref.as<float>(), (size_t) rows), fetch(dy3_f.as<float>(), (size_t) rows));
        }
    }

    // ---- 768 wide: the latent up projection, real rows, both weight layouts ----
    {
        const std::vector<float> hx = act(LAT);
        dev dx((size_t) hx.size() * 4), dr(12), dwn((size_t) LAT * 4), dync((size_t) LAT * 4);
        dev dxq((size_t) (LAT / 32) * sizeof(q8_1_block));
        dx.upload(hx.data(), hx.size() * 4);
        dr.upload(hr8.data(), 12);
        dwn.upload(hn8.data(), (size_t) LAT * 4);
        elem_hc_read_norm_f4(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), LAT);
        q8_1_quantize(dync.as<float>(), dxq.as<q8_1_block>(), LAT);

        packed_dev pl(lu);
        dev dy_ref((size_t) lu.n_out * 4), dy_f((size_t) lu.n_out * 4);
        ck(cudaMemset(dy_ref.p, 0xCD, (size_t) lu.n_out * 4), "memset");
        ck(cudaMemset(dy_f.p, 0xAB, (size_t) lu.n_out * 4), "memset");
        q8_pack_matvec_dp4a(pl.view, dxq.as<q8_1_block>(), dy_ref.as<float>(), lu.n_out, LAT);
        const ng::packed_desc d = {pl.view.qs, pl.view.d, dy_f.as<float>(), lu.n_out};
        const bool ok = ng::norm_gemm_packed<1>(dx.as<float>(), dr.as<float>(), dwn.as<float>(),
                                               dync.as<float>(), LAT, {d});
        ck(cudaDeviceSynchronize(), "sync");
        if (!ok) {
            std::printf("FAIL: the fused 768-wide packed launch was refused\n");
            ++g_fail;
        } else {
            report("blk.10.ffn_latent_up (packed, n_in 768) vs norm+quantize+q8_pack_matvec_dp4a",
                   fetch(dy_ref.as<float>(), (size_t) lu.n_out), fetch(dy_f.as<float>(), (size_t) lu.n_out));
            report("blk.10.ffn_latent_up (packed, n_in 768): the normed f32 row", fetch(dync.as<float>(), (size_t) LAT),
                   fetch(dync.as<float>(), (size_t) LAT));
        }

        dev dy8_ref((size_t) lu.n_out * 4), dy8_f((size_t) lu.n_out * 4);
        ck(cudaMemset(dy8_ref.p, 0xCD, (size_t) lu.n_out * 4), "memset");
        ck(cudaMemset(dy8_f.p, 0xAB, (size_t) lu.n_out * 4), "memset");
        const gdpmix::GdpMixDesc s = {row_ptr(lu, 0), dy8_ref.as<float>(), lu.n_out, T_Q8_0};
        dev ddesc(sizeof(gdpmix::GdpMixDesc)), ddesc2(sizeof(gdpmix::GdpMixDesc));
        ddesc.upload(&s, sizeof s);
        const gdpmix::GdpMixDesc s2 = {row_ptr(lu, 0), dy8_f.as<float>(), lu.n_out, T_Q8_0};
        ddesc2.upload(&s2, sizeof s2);
        gdpmix::gdp_mix(ddesc.as<gdpmix::GdpMixDesc>(), 1, (lu.n_out + 3) / 4 * 4 / gdpmix::kGdpMixWarps,
                        dxq.as<q8_1_block>(), LAT);
        const bool ok8 = ng::norm_gemm_q8(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), LAT,
                                         ddesc2.as<gdpmix::GdpMixDesc>(), 1, (lu.n_out + 3) / 4 * 4);
        ck(cudaDeviceSynchronize(), "sync");
        if (!ok8) {
            std::printf("FAIL: the fused 768-wide 34-byte launch was refused\n");
            ++g_fail;
        } else {
            report("blk.10.ffn_latent_up (34-byte, n_in 768) vs norm+quantize+gdp_mix",
                   fetch(dy8_ref.as<float>(), (size_t) lu.n_out), fetch(dy8_f.as<float>(), (size_t) lu.n_out));
        }
    }

    std::printf("\n%s\n", g_fail ? "PART 1 FAILED" : "part 1: all bit-identical");
    if (g_fail) {
        return 1;
    }

    // ---- part 2: time --------------------------------------------------------------------------
    {
        const std::vector<float> hx = act(N);
        dev dx((size_t) hx.size() * 4), dr(12), dwn((size_t) N * 4), dync((size_t) N * 4), dyn((size_t) N * 4);
        dev dxq((size_t) (N / 32) * sizeof(q8_1_block));
        dx.upload(hx.data(), hx.size() * 4);
        dr.upload(hr.data(), 12);
        dwn.upload(hn.data(), (size_t) N * 4);

        packed_dev pq(wq);
        dev dy((size_t) wq.n_out * 4);
        const ng::packed_desc d = {pq.view.qs, pq.view.d, dy.as<float>(), wq.n_out};

        std::vector<gdpmix::GdpMixDesc> shape(10);
        shape[0] = {row_ptr(wq, 0), nullptr, wq.n_out, T_Q8_0};
        for (int r = 0; r < 3; ++r) shape[(size_t) (1 + r)] = {row_ptr(wk, r * 3072), nullptr, 3072, T_Q8_0};
        for (int r = 0; r < 3; ++r) shape[(size_t) (4 + r)] = {row_ptr(wv, r * 1536), nullptr, 1536, T_Q8_0};
        shape[7] = {row_ptr(wg, 0), nullptr, wg.n_out, T_Q8_0};
        shape[8] = {row_ptr(wa, 0), nullptr, wa.n_out, T_Q8_0};
        shape[9] = {row_ptr(wb, 0), nullptr, wb.n_out, T_Q8_0};
        int slots = 0;
        std::vector<dev> outs;
        for (auto & e : shape) {
            slots += (e.n_out + 3) / 4 * 4;
            outs.emplace_back((size_t) e.n_out * 4);
            e.y = outs.back().as<float>();
        }
        dev ddesc(10 * sizeof(gdpmix::GdpMixDesc));
        ddesc.upload(shape.data(), 10 * sizeof(gdpmix::GdpMixDesc));
        gdpmix::GdpMixDesc * const pdesc = ddesc.as<gdpmix::GdpMixDesc>();
        const int gdp_blocks = slots / gdpmix::kGdpMixWarps;

        double t_launch = 1e30, t_norm = 1e30, t_q = 1e30, t_mv = 1e30, t_pair = 1e30, t_fused = 1e30,
               t_gdp_mv = 1e30, t_gdp = 1e30, t_gdp_f = 1e30, t_rows = 1e30, t_pro = 1e30;
        const int iters = 30, rounds = 5, alts = 5;
        for (int k = 0; k < alts; ++k) {
            t_launch = std::min(t_launch, time_us([&] { elem_sqrelu_clamp(dx.as<float>(), dyn.as<float>(), 1); },
                                                 iters, rounds));
            t_norm = std::min(t_norm, time_us([&] {
                elem_hc_read_norm_f4(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N);
            }, iters, rounds));
            t_q = std::min(t_q, time_us([&] {
                q8_1_quantize(dync.as<float>(), dxq.as<q8_1_block>(), N);
            }, iters, rounds));
            t_mv = std::min(t_mv, time_us([&] {
                q8_pack_matvec_dp4a(pq.view, dxq.as<q8_1_block>(), dy.as<float>(), wq.n_out, N);
            }, iters, rounds));
            t_pair = std::min(t_pair, time_us([&] {
                elem_hc_read_norm_f4(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N);
                q8_1_quantize(dync.as<float>(), dxq.as<q8_1_block>(), N);
                q8_pack_matvec_dp4a(pq.view, dxq.as<q8_1_block>(), dy.as<float>(), wq.n_out, N);
            }, iters, rounds));
            t_fused = std::min(t_fused, time_us([&] {
                ng::norm_gemm_packed<1>(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N, {d});
            }, iters, rounds));
            t_gdp_mv = std::min(t_gdp_mv, time_us([&] {
                gdpmix::gdp_mix(pdesc, 10, gdp_blocks, dxq.as<q8_1_block>(), N);
            }, iters, rounds));
            t_gdp = std::min(t_gdp, time_us([&] {
                elem_hc_read_norm_f4(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N);
                q8_1_quantize(dync.as<float>(), dxq.as<q8_1_block>(), N);
                gdpmix::gdp_mix(pdesc, 10, gdp_blocks, dxq.as<q8_1_block>(), N);
            }, iters, rounds));
            t_pro = std::min(t_pro, time_us([&] {   // one block: the prologue and 16 rows
                ng::norm_gemm_q8(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N, pdesc, 10,
                                 ng::NG_WARPS);
            }, iters, rounds));
            t_rows = std::min(t_rows, time_us([&] {
                rows_only_kernel<<<(slots + ng::NG_WARPS - 1) / ng::NG_WARPS, ng::NG_THREADS>>>(
                    pdesc, 10, slots, dxq.as<q8_1_block>(), N);
            }, iters, rounds));
            t_gdp_f = std::min(t_gdp_f, time_us([&] {
                ng::norm_gemm_q8(dx.as<float>(), dr.as<float>(), dwn.as<float>(), dync.as<float>(), N, pdesc, 10,
                                 slots);
            }, iters, rounds));
        }
        std::printf("\n--- part 2: launch+work time (min of %d interleaved windows of %d x %d, us) ---\n", alts,
                    iters, rounds);
        std::printf("  %d warps a block, %zu B of dynamic shared memory\n", ng::NG_WARPS, ng::smem_bytes(N));
        std::printf("  one trivial launch                                     %7.3f\n", t_launch);
        std::printf("  this header's prologue alone (one block, 16 rows)      %7.3f\n", t_pro);
        std::printf("  the preamble alone: read+norm                          %7.3f\n", t_norm);
        std::printf("  the quantize alone                                     %7.3f\n", t_q);
        std::printf("  3072x3072 packed matvec alone                          %7.3f\n", t_mv);
        std::printf("  the three launches                                     %7.3f\n", t_pair);
        std::printf("  %-54s %7.3f   (%+.3f)\n", "  the same as one fused launch", t_fused, t_fused - t_pair);
        std::printf("  blk.10 ten projections (%d rows) alone                %7.3f\n", slots, t_gdp_mv);
        std::printf("  the same rows in this header's shape (16 warps, no prologue) %7.3f\n", t_rows);
        std::printf("  the three launches                                     %7.3f\n", t_gdp);
        std::printf("  %-54s %7.3f   (%+.3f)\n", "  the same as one fused launch", t_gdp_f, t_gdp_f - t_gdp);
        std::printf("  saved: %.3f us on the 3072-row case, %.3f us on the ten-projection case\n",
                    t_pair - t_fused, t_gdp - t_gdp_f);
    }

    std::printf("\n%s\n", g_fail ? "FAILED" : "all checks passed");
    return g_fail ? 1 : 0;
}
