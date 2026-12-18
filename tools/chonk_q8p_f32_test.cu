// The packed-arena f32-activation matvec (q8_pack_matvec_f32, the dense FFN's and the shared expert's down
// projections): the decode kernel against the one-warp-per-row form it replaced, bit for bit, and both on the same
// bytes.
//
//   bin/chonk_q8p_f32_test [--dev N] [--iters N]
//
// Every shape is checked with memcmp of the two results' bytes, the way --check checks a forward: the staged kernel's
// claim is that only where the activation bytes come from changed. Shapes cover the four dense layers' slice
// (3072 x 6144), a tail of output rows past Q8P_F32_OUT, and a block count that is not a multiple of the staged chunk.
// The timing is min-of-N interleaved on the 3072 x 6144 slice, reported as us a call and the weight slice's GB/s.
#include "../src/chonk_q8_pack.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

using fnx::q8_pack_matvec_f32;
using fnx::q8_pack_view;
using fnx::Q8P_QK;

// The kernel this file's change replaced, verbatim from the previous form of src/chonk_q8_pack.cuh: one warp per
// output row, Q8P_MATVEC_WARPS rows a CTA, the activation read from global once per row.
constexpr int Q8P_MATVEC_WARPS = 4;

__global__ __launch_bounds__(32 * Q8P_MATVEC_WARPS) void q8p_f32_ref_kernel(
        const int8_t * __restrict__ wq, const float * __restrict__ wd, const float * __restrict__ x,
        float * __restrict__ y, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q8P_MATVEC_WARPS + (int) (threadIdx.x >> 5);
    if (row >= n_out) {
        return;
    }
    const int nb = n_in / Q8P_QK;
    const int8_t * rq = wq + (size_t) row * nb * Q8P_QK;
    const float * rd = wd + (size_t) row * nb;
    float acc = 0.0f;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint4 wa = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK);
        const uint4 wb = *reinterpret_cast<const uint4 *>(rq + (size_t) kb * Q8P_QK + 16);
        const int8_t * qa = reinterpret_cast<const int8_t *>(&wa);
        const int8_t * qb = reinterpret_cast<const int8_t *>(&wb);
        const float * xb = x + (size_t) kb * Q8P_QK;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s = fmaf((float) qa[j], xb[j], s);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s = fmaf((float) qb[j], xb[16 + j], s);
        }
        acc = fmaf(s, rd[kb], acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

void ref_matvec(const q8_pack_view & w, const float * x, float * y, int n_out, int n_in) {
    const int rows = (n_out + Q8P_MATVEC_WARPS - 1) / Q8P_MATVEC_WARPS;
    q8p_f32_ref_kernel<<<rows, 32 * Q8P_MATVEC_WARPS>>>(w.qs, w.d, x, y, n_out, n_in);
}

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// -127..127 int8 weights, finite positive scales like the repack's fp32 of a q8_0 f16, activation in -8..8
void fill(const q8_pack_view & v, float * x, int64_t nblk, int n_in, unsigned seed) {
    std::vector<int8_t> hq((size_t) nblk * Q8P_QK);
    std::vector<float> hd((size_t) nblk), hx((size_t) n_in);
    unsigned s = seed;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return (float) (s >> 8) / 16777216.0f;
    };
    for (size_t i = 0; i < hq.size(); ++i) {
        hq[i] = (int8_t) ((int) (rnd() * 255.0f) - 127);
    }
    for (size_t i = 0; i < hd.size(); ++i) {
        hd[i] = 0.0002f + rnd() * 0.004f;
    }
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = (rnd() - 0.5f) * 16.0f;
    }
    ck(cudaMemcpy(v.qs, hq.data(), hq.size(), cudaMemcpyHostToDevice), "fill wq");
    ck(cudaMemcpy(v.d, hd.data(), hd.size() * sizeof(float), cudaMemcpyHostToDevice), "fill wd");
    ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "fill x");
}

struct Buf {
    int8_t * wq = nullptr;
    float * x = nullptr;
    float * ya = nullptr;
    float * yb = nullptr;
    ~Buf() {
        cudaFree(wq);
        cudaFree(x);
        cudaFree(ya);
        cudaFree(yb);
    }
};

Buf alloc(int n_out, int n_in) {
    Buf b;
    const int64_t nblk = (int64_t) n_out * (n_in / Q8P_QK);
    ck(cudaMalloc((void **) &b.wq, (size_t) fnx::q8_pack_bytes(nblk)), "malloc wq");
    ck(cudaMalloc((void **) &b.x, (size_t) n_in * sizeof(float)), "malloc x");
    ck(cudaMalloc((void **) &b.ya, (size_t) n_out * sizeof(float)), "malloc y");
    ck(cudaMalloc((void **) &b.yb, (size_t) n_out * sizeof(float)), "malloc y");
    return b;
}

// both kernels on the same bytes; true when the result's bytes are equal
bool check(int n_out, int n_in) {
    Buf b = alloc(n_out, n_in);
    const int64_t nblk = (int64_t) n_out * (n_in / Q8P_QK);
    const q8_pack_view v = fnx::q8_pack_carve(b.wq, nblk);
    fill(v, b.x, nblk, n_in, 12345u + (unsigned) n_out + (unsigned) n_in);
    ck(cudaMemset(b.ya, 0xA5, (size_t) n_out * sizeof(float)), "memset a");
    ck(cudaMemset(b.yb, 0xA5, (size_t) n_out * sizeof(float)), "memset b");
    ref_matvec(v, b.x, b.ya, n_out, n_in);
    q8_pack_matvec_f32(v, b.x, b.yb, n_out, n_in);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> ha((size_t) n_out), hb((size_t) n_out);
    ck(cudaMemcpy(ha.data(), b.ya, ha.size() * sizeof(float), cudaMemcpyDeviceToHost), "read a");
    ck(cudaMemcpy(hb.data(), b.yb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "read b");
    const bool same = std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(float)) == 0;
    float worst = 0.0f;
    int diffs = 0;
    for (int i = 0; i < n_out; ++i) {
        if (std::memcmp(&ha[(size_t) i], &hb[(size_t) i], sizeof(float)) != 0) {
            ++diffs;
            worst = std::max(worst, std::fabs(ha[(size_t) i] - hb[(size_t) i]));
        }
    }
    std::printf("  %5d x %5d  %s (%d rows differ, max |d| %.3e)\n", n_out, n_in, same ? "memcmp equal" : "DIFFERS",
                diffs, (double) worst);
    return same;
}

// a batch of `reps` launches between one event pair, so the pair's ~1 us costs 1/reps of the number
double time_us(int which, const q8_pack_view & v, const Buf & b, int n_out, int n_in, int reps) {
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "event");
    ck(cudaEventCreate(&t1), "event");
    ck(cudaEventRecord(t0), "rec");
    for (int i = 0; i < reps; ++i) {
        if (which == 0) {
            ref_matvec(v, b.x, b.ya, n_out, n_in);
        } else {
            q8_pack_matvec_f32(v, b.x, b.yb, n_out, n_in);
        }
    }
    ck(cudaEventRecord(t1), "rec");
    ck(cudaEventSynchronize(t1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
    ck(cudaEventDestroy(t0), "destroy");
    ck(cudaEventDestroy(t1), "destroy");
    return (double) ms * 1e3 / reps;
}

// the same footprint's ceiling: a plain read of the weight bytes, 32 lanes a warp and float4 a thread
__global__ __launch_bounds__(256) void bw_kernel(const float4 * __restrict__ p, int64_t n, float * out) {
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = p[i];
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    if (s.x == 1e30f) {
        out[0] = s.x + s.y + s.z + s.w;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    int dev = 1, iters = 15;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dev" && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--dev N] [--iters N]\n", argv[0]);
            return 2;
        }
    }
    ck(cudaSetDevice(dev), "set device");
    cudaDeviceProp p{};
    ck(cudaGetDeviceProperties(&p, dev), "props");
    std::printf("dev %d: %s, %d SMs, %.1f GB\n", dev, p.name, p.multiProcessorCount,
                (double) p.totalGlobalMem / 1e9);

    std::printf("bit identity, new staged kernel vs the one-warp-per-row form:\n");
    bool same = true;
    same &= check(3072, 6144);  // the four dense layers' ffn_down slice, and the shared expert's at nc = 1
    same &= check(3072, 3072);
    same &= check(100, 6144);   // a tail past Q8P_F32_OUT rows
    same &= check(33, 320);     // nb = 10: a staged chunk shorter than 32 blocks
    same &= check(17, 32);      // one block a row, one partial CTA
    same &= check(1, 6144);     // one row

    const int n_out = 3072, n_in = 6144;
    Buf b = alloc(n_out, n_in);
    const q8_pack_view v = fnx::q8_pack_carve(b.wq, (int64_t) n_out * (n_in / Q8P_QK));
    fill(v, b.x, (int64_t) n_out * (n_in / Q8P_QK), n_in, 999u);
    ref_matvec(v, b.x, b.ya, n_out, n_in);  // warm
    q8_pack_matvec_f32(v, b.x, b.yb, n_out, n_in);
    ck(cudaDeviceSynchronize(), "sync");

    // alternate the two so both see the same clocks; min of `iters` batches each
    const int reps = 8;
    double tr = 1e18, tn = 1e18;
    for (int i = 0; i < iters; ++i) {
        tr = std::min(tr, time_us(0, v, b, n_out, n_in, reps));
        tn = std::min(tn, time_us(1, v, b, n_out, n_in, reps));
    }
    float * dummy = nullptr;
    ck(cudaMalloc((void **) &dummy, sizeof(float)), "malloc dummy");
    bw_kernel<<<2 * p.multiProcessorCount, 256>>>(reinterpret_cast<const float4 *>(b.wq),
                                                 (int64_t) fnx::q8_pack_bytes((int64_t) n_out * (n_in / Q8P_QK)) / 16,
                                                 dummy);
    ck(cudaDeviceSynchronize(), "sync");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    double tb = 1e18;
    for (int i = 0; i < iters; ++i) {
        ck(cudaEventRecord(e0), "rec");
        for (int k = 0; k < reps; ++k) {
            bw_kernel<<<2 * p.multiProcessorCount, 256>>>(reinterpret_cast<const float4 *>(b.wq),
                                                         (int64_t) fnx::q8_pack_bytes((int64_t) n_out * (n_in / Q8P_QK)) / 16,
                                                         dummy);
        }
        ck(cudaEventRecord(e1), "rec");
        ck(cudaEventSynchronize(e1), "sync");
        float msb = 0.0f;
        ck(cudaEventElapsedTime(&msb, e0, e1), "elapsed");
        tb = std::min(tb, (double) msb * 1e3 / reps);
    }
    cudaFree(dummy);
    const double wbytes = (double) n_out * (double) (n_in / Q8P_QK) * (double) fnx::Q8P_BLOCK_BYTES;
    const double abytes = (double) n_in * sizeof(float);
    std::printf("\n3072 x 6144 packed f32 matvec (%.2f MB of weights, %.1f KB activation), min of %d:\n",
                wbytes / 1e6, abytes / 1e3, iters);
    std::printf("  one warp a row      %8.1f us  weights %6.1f GB/s\n", tr, wbytes / (tr * 1e3));
    std::printf("  staged chunks       %8.1f us  weights %6.1f GB/s  (%.2fx)\n", tn, wbytes / (tn * 1e3), tr / tn);
    std::printf("  a plain read of them%8.1f us  weights %6.1f GB/s  (the same bytes' ceiling)\n", tb,
                wbytes / (tb * 1e3));

    std::printf("\n%s\n", same ? "ALL SHAPES BIT-IDENTICAL" : "MISMATCH");
    return same ? 0 : 1;
}
