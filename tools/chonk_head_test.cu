// The vocabulary head's GEMV (src/chonk_head.cuh) against q8_0_matvec_dp4a, the engine's generic head path, on the real
// output.weight slice a card holds: the first 131072 rows of NemoChonk's output.weight (262144 x 3072, Q8_0), 427.8 MB of
// weights, on one GPU. Timing is interleaved with a rotating order and min-of-window (these cards are shared): every
// variant meets the same neighbours and keeps its best window. Five read-only probes give the context: a streaming read of
// the whole slice, one warp per row reading coalesced 16-byte chunks, one warp per row reading the q8_0 blocks with the
// kernel's own 2-byte strided loads, and the two wider-load decodes the head was measured against (4 blocks per lane from
// 34 four-byte loads, 8 blocks per lane from 17 sixteen-byte loads) -- so the report separates DRAM, access-pattern and
// arithmetic costs.
//
// This harness also measured the rewrites that lost, all of them against this kernel's 510.6 us on a V100-PCIE-32GB:
// 1/2/4/8 warps per CTA 524.5 / 521.8 / 643.1 / 622.4 us, the 4-block four-byte decode 734.2 us, the 8-block sixteen-byte
// decode 698.6 us (and 693.5 us decoded in two 4-block halves), split-K at 2 and 4 splits 552.8 / 830.7 us, and a
// coalesced 16-byte prewarm pass before the lane-strided loads 752.4 us. They are gone from this file; chonk_head.cuh's
// header keeps the table.
//
// Correctness: 64 random rows against a double-precision CPU dot over the same q8_1 activation the card computes
// (rel <= 1e-3), plus a bit-for-bit comparison with the generic path, and a 37 x 3200 case whose 100 blocks exercise the
// tail loop.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets \
//          -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -I src tools/chonk_head_test.cu src/gguf.cpp -o /tmp/chonk_head_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_head_test [model.gguf] [rows]
//        CUDA_VISIBLE_DEVICES=1 /tmp/chonk_head_test model.gguf 0 --ids DIR
// where DIR holds result_norm-p<N>.bin files from `chonk_run --dump DIR --dump-at -2`: one step's head input each. That
// second form runs the whole vocabulary through the shipped head and through q8_0_matvec_dp4a (which produced the
// reference .lgr) and reports the top-1 and top-64 id agreement per step -- the id-level impact of any head change.
#include <cuda_runtime.h>

#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_head.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/gguf.hpp"

namespace {

int g_fail = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_fail;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_fail;
    }
}

struct device_buffer {
    void * p = nullptr;
    size_t bytes = 0;
    explicit device_buffer(size_t n) : bytes(n) { check_cuda(cudaMalloc(&p, n), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

// ---- probes: the same bytes without the head's arithmetic -------------------------------------------------------------
// Whole slice, 16-byte loads, grid-stride: the practical DRAM ceiling.
__global__ __launch_bounds__(256) void read_bw_kernel(const uint4 * __restrict__ p, size_t n4, uint32_t * __restrict__ sink) {
    uint4 s = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    if ((s.x | s.y | s.z | s.w) == 0xDEADBEEFu) sink[0] = s.x;
}

// One warp per row, 16-byte loads: the head's row->warp mapping with perfectly coalesced loads.
__global__ __launch_bounds__(32) void read_row_u4_kernel(const uint8_t * __restrict__ w, size_t row_bytes, float * sink) {
    const int lane = threadIdx.x & 31;
    const uint4 * p = (const uint4 *) (const void *) (w + (size_t) blockIdx.x * row_bytes);
    const int n4 = (int) (row_bytes / 16);
    uint4 s = make_uint4(0, 0, 0, 0);
    for (int i = lane; i < n4; i += 32) {
        const uint4 v = __ldg(p + i);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    if ((s.x | s.y | s.z | s.w) == 0xDEADBEEFu) sink[blockIdx.x] = 1.0f;
}

// One warp per row, the head's own 2-byte strided block loads: what the access pattern alone costs.
__global__ __launch_bounds__(32) void read_row_u16_kernel(const uint8_t * __restrict__ w, size_t row_bytes, int nb,
                                                          float * sink) {
    const int lane = threadIdx.x & 31;
    const uint8_t * row = w + (size_t) blockIdx.x * row_bytes;
    int s = 0;
    for (int kb = lane; kb < nb; kb += 32) {
        const uint16_t * wh = (const uint16_t *) (const void *) (row + (size_t) kb * 34 + 2);
#pragma unroll
        for (int k = 0; k < 16; ++k) s += __ldg(wh + k);
        s += __ldg((const uint16_t *) (const void *) (row + (size_t) kb * 34));
    }
    if (s == 0x7FFFFFFF) sink[blockIdx.x] = 1.0f;
}

// One warp per row, the 4-block decode's read pattern: 24 lanes, 34 four-byte loads per lane (a 136-byte block group is
// four-byte aligned).
__global__ __launch_bounds__(32) void read_row_u32g_kernel(const uint8_t * __restrict__ w, size_t row_bytes,
                                                           float * sink) {
    const int lane = threadIdx.x & 31;
    const int ng = (int) (row_bytes / 136);
    const uint32_t * p = (const uint32_t *) (const void *) (w + (size_t) blockIdx.x * row_bytes);
    uint32_t s = 0;
    for (int g = lane; g < ng; g += 32) {
        for (int k = 0; k < 34; ++k) s ^= __ldg(p + (size_t) g * 34 + k);
    }
    if (s == 0xDEADBEEFu) sink[blockIdx.x] = 1.0f;
}

// One warp per row, the 8-block decode's read pattern: 12 lanes, 17 sixteen-byte loads per lane (272 bytes = 17 uint4, and
// 34 * 8k is a multiple of 16).
__global__ __launch_bounds__(32) void read_row_u4g_kernel(const uint8_t * __restrict__ w, size_t row_bytes,
                                                          float * sink) {
    const int lane = threadIdx.x & 31;
    const int ng = (int) (row_bytes / 272);
    const uint4 * p = (const uint4 *) (const void *) (w + (size_t) blockIdx.x * row_bytes);
    uint32_t s = 0;
    for (int g = lane; g < ng; g += 32) {
        for (int k = 0; k < 17; ++k) {
            const uint4 v = __ldg(p + (size_t) g * 17 + k);
            s ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (s == 0xDEADBEEFu) sink[blockIdx.x] = 1.0f;
}

// ---- id-level impact on the reference prompt ---------------------------------------------------------------------------
// Each result_norm-p<N>.bin (Forward::dump with --dump-at -2) is one step's head input. Run the whole vocabulary through
// q8_0_matvec_dp4a, which produced the reference .lgr, and through the shipped head, then compare the ids: top-1 equal,
// and how many of the top 64 agree. The vocabulary is streamed in two halves so the tool stays inside a card's spare
// memory, and ties resolve by ascending id as the engine's argmax does.
int ids_report(const fnx::Tensor & out, const std::string & dir, int n_in, int nb, int vn_total) {
    const size_t row_bytes = (size_t) nb * sizeof(fnx::q8_0_block);
    std::vector<int> pos;
    std::vector<std::string> files;
    DIR * d = opendir(dir.c_str());
    if (d == nullptr) {
        std::printf("FAIL: cannot read %s\n", dir.c_str());
        return 1;
    }
    const std::string prefix = "result_norm-p";   // then the position, then ".bin"
    while (const dirent * e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.rfind(prefix, 0) != 0) continue;
        if (n.size() < prefix.size() + 4 || n.substr(n.size() - 4) != ".bin") continue;
        pos.push_back(std::atoi(n.c_str() + prefix.size()));
        files.push_back(n);
    }
    closedir(d);
    if (files.empty()) {
        std::printf("FAIL: no result_norm-p*.bin in %s\n", dir.c_str());
        return 1;
    }
    std::vector<size_t> order(files.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pos[a] < pos[b]; });

    const int rows0 = vn_total / 2;
    device_buffer dw((size_t) rows0 * row_bytes), dx((size_t) n_in * sizeof(float)),
            dxq((size_t) nb * sizeof(fnx::q8_1_block)), dy((size_t) vn_total * sizeof(float));
    std::vector<float> x((size_t) n_in), yg((size_t) vn_total), yh((size_t) vn_total);
    int worst_overlap = 64;
    int top1_diff = 0;
    std::printf("\nid-level impact of the shipped head against q8_0_matvec_dp4a (the path that made the reference):\n");
    for (size_t oi : order) {
        std::FILE * f = std::fopen((dir + "/" + files[oi]).c_str(), "rb");
        if (f == nullptr) {
            std::printf("FAIL: cannot open %s\n", files[oi].c_str());
            return 1;
        }
        const size_t got = std::fread(x.data(), sizeof(float), x.size(), f);
        std::fclose(f);
        if (got != x.size()) {
            std::printf("FAIL: %s holds %zu floats, not %d\n", files[oi].c_str(), got, n_in);
            return 1;
        }
        check_cuda(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice), "H2D step x");
        fnx::q8_1_quantize((const float *) dx.p, (fnx::q8_1_block *) dxq.p, n_in);
        check_cuda(cudaDeviceSynchronize(), "step quantize sync");
        for (int pass = 0; pass < 2; ++pass) {
            const int first = pass == 0 ? 0 : rows0;
            const int rows = pass == 0 ? rows0 : vn_total - rows0;
            const uint8_t * src = out.data + (size_t) first * row_bytes;
            check_cuda(cudaMemcpy(dw.p, src, (size_t) rows * row_bytes, cudaMemcpyHostToDevice), "H2D half");
            fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) dw.p, (fnx::q8_1_block *) dxq.p, (float *) dy.p, rows,
                                  n_in);
            check_cuda(cudaDeviceSynchronize(), "generic sync");
            check_cuda(cudaMemcpy(yg.data() + first, dy.p, (size_t) rows * sizeof(float), cudaMemcpyDeviceToHost),
                       "D2H generic");
            fnx::head_matvec(dw.p, (const fnx::q8_1_block *) dxq.p, (float *) dy.p, rows, n_in);
            check_cuda(cudaDeviceSynchronize(), "head sync");
            check_cuda(cudaMemcpy(yh.data() + first, dy.p, (size_t) rows * sizeof(float), cudaMemcpyDeviceToHost),
                       "D2H head");
        }
        auto top = [&](const std::vector<float> & y, int k, std::vector<int> * out_ids) {
            std::vector<int> id((size_t) vn_total);
            for (int i = 0; i < vn_total; ++i) id[(size_t) i] = i;
            std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) {
                const float va = y[(size_t) a], vb = y[(size_t) b];
                return va != vb ? va > vb : a < b;
            });
            out_ids->assign(id.begin(), id.begin() + k);
        };
        std::vector<int> ga, ha;
        top(yg, 64, &ga);
        top(yh, 64, &ha);
        int overlap = 0;
        for (int a : ha) {
            for (int b : ga) {
                if (a == b) {
                    ++overlap;
                    break;
                }
            }
        }
        double max_abs = 0.0;
        for (int i = 0; i < vn_total; ++i) {
            max_abs = std::max(max_abs, std::fabs((double) yh[(size_t) i] - yg[(size_t) i]));
        }
        const bool same_top1 = ga[0] == ha[0];
        top1_diff += same_top1 ? 0 : 1;
        worst_overlap = std::min(worst_overlap, overlap);
        std::printf("  pos %2d  top-1 %6d -> %6d %s  top-64 overlap %2d/64  max|dlogit| %.4g\n", pos[oi], ga[0], ha[0],
                    same_top1 ? "same" : "DIFFERS", overlap, max_abs);
    }
    std::printf("steps with a different top-1: %d; worst top-64 overlap: %d/64\n", top1_diff, worst_overlap);
    return 0;
}

// ---- CPU reference ----------------------------------------------------------------------------------------------------
// The engine's q8_1_quantize_kernel on the host, block for block: same fmax reduction, d = m / 127, rintf.
void host_q8_1(const std::vector<float> & x, std::vector<fnx::q8_1_block> & q) {
    const int nb = (int) x.size() / fnx::Q8_0_QK;
    q.resize((size_t) nb);
    for (int b = 0; b < nb; ++b) {
        const float * xb = x.data() + (size_t) b * fnx::Q8_0_QK;
        float m = 0.0f;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) m = std::fmax(m, std::fabs(xb[j]));
        const float d = m / 127.0f;
        q[(size_t) b].d = d == 0.0f ? 1.0f : d;
        const float inv = d == 0.0f ? 0.0f : 1.0f / d;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) {
            int v = (int) std::nearbyint(xb[j] * inv);
            v = v > 127 ? 127 : (v < -127 ? -127 : v);
            q[(size_t) b].qs[j] = (int8_t) v;
        }
    }
}

// Double-precision dot of one weight row against the card's q8_1 blocks, the quantity the dp4a path computes.
double cpu_dot_row(const uint8_t * row, int nb, const std::vector<fnx::q8_1_block> & xq) {
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        fnx::q8_0_block blk;
        std::memcpy(&blk, row + (size_t) b * sizeof(fnx::q8_0_block), sizeof blk);
        long long s = 0;
        for (int j = 0; j < fnx::Q8_0_QK; ++j) s += (long long) blk.qs[j] * (long long) xq[(size_t) b].qs[j];
        acc += (double) fnx::q8_0_f16_to_f32(blk.d) * (double) xq[(size_t) b].d * (double) s;
    }
    return acc;
}

const char * kDefaultGguf =
        "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

}  // namespace

int main(int argc, char ** argv) {
    check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    if (prop.major != 7 || prop.minor != 0) {
        std::printf("FAIL: this kernel is sm_70 only (device is sm_%d%d)\n", prop.major, prop.minor);
        return 1;
    }
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("device 0: %s, %d SMs, %.0f MB free of %.0f MB\n", prop.name, prop.multiProcessorCount,
                (double) free_b / 1048576.0, (double) total_b / 1048576.0);

    const std::string path = argc > 1 ? argv[1] : kDefaultGguf;
    const int rows = argc > 2 ? std::atoi(argv[2]) : 131072;   // one card's vocabulary rows for two cards

    std::unique_ptr<fnx::Gguf> gguf;
    try {
        gguf = std::make_unique<fnx::Gguf>(path);
    } catch (const std::exception & e) {
        std::printf("FAIL: cannot read %s: %s\n", path.c_str(), e.what());
        return 1;
    }
    const fnx::Tensor & out = gguf->t("output.weight");
    std::printf("output.weight: %s, ne=[%lld, %lld], %.1f MB total\n", fnx::type_name(out.type).c_str(),
                (long long) out.ne[0], (long long) out.ne[1], (double) out.nbytes / 1e6);
    if (out.type != fnx::T_Q8_0) {
        std::printf("FAIL: output.weight is %s, the head kernel reads Q8_0\n", fnx::type_name(out.type).c_str());
        return 1;
    }
    if (out.ne[0] % fnx::Q8_0_QK != 0) {
        std::printf("FAIL: output.weight rows are not whole q8_0 blocks\n");
        return 1;
    }
    if (argc > 4 && std::string(argv[3]) == "--ids") {
        return ids_report(out, argv[4], (int) out.ne[0], (int) out.ne[0] / fnx::Q8_0_QK, (int) out.ne[1]);
    }
    if ((int64_t) rows > out.ne[1]) {
        std::printf("FAIL: %d rows is past output.weight's %lld\n", rows, (long long) out.ne[1]);
        return 1;
    }
    const int n_out = rows;
    const int n_in = (int) out.ne[0];
    const int nb = n_in / fnx::Q8_0_QK;
    const size_t row_bytes = (size_t) nb * sizeof(fnx::q8_0_block);
    const size_t w_bytes = (size_t) n_out * row_bytes;
    std::printf("slice: %d x %d Q8_0, %.1f MB on the card, %d blocks per row\n", n_out, n_in,
                (double) w_bytes / 1e6, nb);

    device_buffer dw(w_bytes);
    check_cuda(cudaMemcpy(dw.p, out.data, w_bytes, cudaMemcpyHostToDevice), "H2D output.weight slice");
    const uint8_t * wd = (const uint8_t *) dw.p;

    // Activation: one row of uniform [-1, 1), quantized on the card, read back so the CPU dot uses the same blocks.
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x((size_t) n_in);
    for (float & v : x) v = u(rng);
    device_buffer dx(x.size() * sizeof(float)), dxq((size_t) nb * sizeof(fnx::q8_1_block)),
            dy((size_t) n_out * sizeof(float)), dsink((size_t) n_out * sizeof(float));
    check_cuda(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice), "H2D x");
    fnx::q8_1_quantize((const float *) dx.p, (fnx::q8_1_block *) dxq.p, n_in);
    check_cuda(cudaGetLastError(), "q8_1_quantize launch");
    check_cuda(cudaDeviceSynchronize(), "q8_1_quantize sync");
    std::vector<fnx::q8_1_block> xq_h((size_t) nb), xq_host((size_t) nb);
    check_cuda(cudaMemcpy(xq_h.data(), dxq.p, dxq.bytes, cudaMemcpyDeviceToHost), "D2H xq");
    host_q8_1(x, xq_host);
    if (std::memcmp(xq_h.data(), xq_host.data(), dxq.bytes) != 0) {
        fail("the card's q8_1_quantize differs from the host replication");
    }
    const fnx::q8_1_block * xqd = (const fnx::q8_1_block *) dxq.p;

    // The kernel's general path: a row that is not a whole number of trips (100 blocks = 1 trip of 96 + a 4-block tail).
    {
        const int so = 37, si = 3200, sb = si / fnx::Q8_0_QK;
        std::mt19937_64 r2(777);
        std::vector<fnx::q8_0_block> wsmall((size_t) so * sb);
        for (fnx::q8_0_block & b : wsmall) {
            b.d = (uint16_t) (0x3800 + (r2() % 0x400));
            for (int j = 0; j < fnx::Q8_0_QK; ++j) b.qs[j] = (int8_t) (r2() & 0xFF);
        }
        std::vector<float> xs((size_t) si);
        for (float & v : xs) v = u(r2);
        device_buffer dws(wsmall.size() * sizeof(fnx::q8_0_block)), dxs(xs.size() * sizeof(float)),
                dxqs((size_t) sb * sizeof(fnx::q8_1_block)), dys((size_t) so * sizeof(float)),
                dysg((size_t) so * sizeof(float));
        check_cuda(cudaMemcpy(dws.p, wsmall.data(), dws.bytes, cudaMemcpyHostToDevice), "H2D small w");
        check_cuda(cudaMemcpy(dxs.p, xs.data(), dxs.bytes, cudaMemcpyHostToDevice), "H2D small x");
        fnx::q8_1_quantize((const float *) dxs.p, (fnx::q8_1_block *) dxqs.p, si);
        fnx::head_matvec(dws.p, (const fnx::q8_1_block *) dxqs.p, (float *) dys.p, so, si);
        fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) dws.p, (fnx::q8_1_block *) dxqs.p, (float *) dysg.p, so, si);
        check_cuda(cudaGetLastError(), "small launches");
        check_cuda(cudaDeviceSynchronize(), "small sync");
        std::vector<float> ys((size_t) so), ysg((size_t) so);
        check_cuda(cudaMemcpy(ys.data(), dys.p, dys.bytes, cudaMemcpyDeviceToHost), "D2H small head");
        check_cuda(cudaMemcpy(ysg.data(), dysg.p, dysg.bytes, cudaMemcpyDeviceToHost), "D2H small generic");
        const bool same = std::memcmp(ys.data(), ysg.data(), dys.bytes) == 0;
        std::printf("correctness %-28s %s (37 x 3200, one trip + a 4-block tail)\n",
                    "head_matvec (tail path)", same ? "bit-identical to generic" : "MISMATCH");
        if (!same) fail("the head kernel's tail blocks differ from the generic path");
    }

    // Rows to compare: 64 random ones.
    std::vector<int> pick((size_t) n_out);
    for (int i = 0; i < n_out; ++i) pick[(size_t) i] = i;
    std::shuffle(pick.begin(), pick.end(), rng);
    pick.resize(std::min<size_t>(64, pick.size()));
    std::sort(pick.begin(), pick.end());
    std::vector<float> ref((size_t) n_out, 0.0f);
    for (int r : pick) ref[(size_t) r] = (float) cpu_dot_row(out.data + (size_t) r * row_bytes, nb, xq_h);
    double max_ref = 0.0;
    for (int r : pick) max_ref = std::max(max_ref, std::fabs((double) ref[(size_t) r]));

    // ---- timing entries -----------------------------------------------------------------------------------------------
    struct variant {
        const char * name;
        std::function<void()> run;
        bool check;
        float us = 0.0f;
    };
    std::vector<variant> vs;
    vs.push_back({"streaming read (DRAM ceiling)",
                  [&] { read_bw_kernel<<<640, 256>>>((const uint4 *) wd, w_bytes / 16, (uint32_t *) dsink.p); }, false});
    vs.push_back({"row reads, uint4 (pattern)", [&] { read_row_u4_kernel<<<n_out, 32>>>(wd, row_bytes, (float *) dsink.p); },
                  false});
    vs.push_back({"row reads, 16-bit blocks",
                  [&] { read_row_u16_kernel<<<n_out, 32>>>(wd, row_bytes, nb, (float *) dsink.p); }, false});
    vs.push_back({"row reads, 4-block pattern",
                  [&] { read_row_u32g_kernel<<<n_out, 32>>>(wd, row_bytes, (float *) dsink.p); }, false});
    vs.push_back({"row reads, 8-block pattern",
                  [&] { read_row_u4g_kernel<<<n_out, 32>>>(wd, row_bytes, (float *) dsink.p); }, false});
    vs.push_back({"q8_0_matvec_dp4a (generic)",
                  [&] {
                      fnx::q8_0_matvec_dp4a((const fnx::q8_0_block *) wd, (fnx::q8_1_block *) dxq.p, (float *) dy.p,
                                            n_out, n_in);
                  },
                  true});
    vs.push_back({"head_matvec (chonk_head)",
                  [&] { fnx::head_matvec(wd, xqd, (float *) dy.p, n_out, n_in); }, true});

    // ---- correctness --------------------------------------------------------------------------------------------------
    std::vector<float> y((size_t) n_out), y_gen;
    for (size_t i = 0; i < vs.size(); ++i) {
        if (!vs[i].check) continue;
        vs[i].run();
        check_cuda(cudaGetLastError(), "correctness launch");
        check_cuda(cudaDeviceSynchronize(), "correctness sync");
        check_cuda(cudaMemcpy(y.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost), "D2H output");
        double max_abs = 0.0;
        int diff = 0;
        for (int r : pick) max_abs = std::max(max_abs, std::fabs((double) y[(size_t) r] - (double) ref[(size_t) r]));
        if (!y_gen.empty()) {
            for (int r = 0; r < n_out; ++r) {
                if (std::memcmp(&y[(size_t) r], &y_gen[(size_t) r], sizeof(float)) != 0) ++diff;
            }
        }
        const double rel = max_ref > 0.0 ? max_abs / max_ref : (max_abs == 0.0 ? 0.0 : 1.0);
        std::printf("correctness %-28s max abs %.4g  rel %.3g (tol 1e-3)%s\n", vs[i].name, max_abs, rel,
                    y_gen.empty() ? "" : (diff ? ", differs from generic" : ", bit-identical to generic on all rows"));
        if (!(rel <= 1e-3)) fail("an output is outside the 1e-3 relative tolerance");
        if (y_gen.empty()) y_gen = y;
    }

    // ---- timing: rotate the order every window, keep each entry's best window ----------------------------------------
    for (variant & v : vs) {
        for (int i = 0; i < 3; ++i) v.run();
    }
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> best(vs.size(), 1e30f);
    constexpr int WINDOWS = 10, ITERS = 5;
    for (int w = 0; w < WINDOWS; ++w) {
        for (size_t k = 0; k < vs.size(); ++k) {
            const size_t i = (k + (size_t) w) % vs.size();
            cudaEventRecord(e0);
            for (int it = 0; it < ITERS; ++it) vs[i].run();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            best[i] = std::min(best[i], ms / (float) ITERS);
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (size_t i = 0; i < vs.size(); ++i) vs[i].us = best[i] * 1000.0f;

    const double gb = (double) w_bytes / 1e9;
    const float base = vs[5].us;   // the generic head path; 0..4 are the read-only probes
    std::printf("\nweights read per run: %.1f MB (%.3f GB), timings interleaved, min of %d windows\n",
                (double) w_bytes / 1e6, gb, WINDOWS);
    for (const variant & v : vs) {
        std::printf("  %-32s %8.1f us  %7.1f GB/s  %.3fx\n", v.name, v.us, gb / (v.us * 1e-6), base / v.us);
    }
    std::printf("head_matvec reads the slice at %.1f%% of the streaming probe\n", 100.0 * vs[0].us / vs[6].us);
    if (!(vs[6].us < base)) fail("head_matvec is not faster than q8_0_matvec_dp4a");

    std::printf("\ndevice buffers: %.1f MB (cap 2 GB)\n",
                (double) (dw.bytes + dx.bytes + dxq.bytes + dy.bytes + dsink.bytes) / 1e6);
    if (g_fail) {
        std::printf("\nRESULT: FAIL (%d failure%s)\n", g_fail, g_fail == 1 ? "" : "s");
        return 1;
    }
    std::printf("\nRESULT: PASS\n");
    return 0;
}
