// Correctness and speed test for the aligned (SoA) MXFP4 expert layout in
// src/chonk_mxfp4_pack.cuh against chonk_mxfp4.cuh's 17-byte-block kernels.
//
// Checks, in order:
//   * the PRMT nibble decode reproduces mxfp4_e2m1_doubled for all 16 nibbles in all 8 slots,
//   * the pack pass is byte-exact (codes == raw qs bytes, scales == raw e bytes) on random
//     matrices and on real blk.10 experts,
//   * the packed matvec matches the f32 kernel, the existing half2 kernel and a double-precision
//     CPU dot product on random shapes (both pack paths, staged and direct activation paths),
//   * real blk.10 routed experts: 10 x (4096 rows x 768 cols) and 10 x (768 x 4096), the two
//     routed-expert shapes of the model, correctness plus interleaved timing against
//     mxfp4_matvec_half2 (GPU 0 is shared, so every case is re-measured in rounds and the best
//     round is reported),
//   * the pack pass over one card's 1.6 GB of 17-byte experts: time and effective GB/s for
//     reading the raw blocks and writing codes + scales, with a hash-pattern byte check at scale.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 \
//            tools/chonk_mxfp4_pack_test.cu src/gguf.cpp -o bin/chonk_mxfp4_pack_test
// Run:   CUDA_VISIBLE_DEVICES=0 bin/chonk_mxfp4_pack_test [first GGUF shard]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_mxfp4_pack.cuh"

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

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

__global__ void decode_probe_kernel(const uint32_t * in, __half * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    __half2 a, b, c, d;
    fnx::mxfp4p_decode8(in[i], a, b, c, d);
    const __half2 pairs[4] = {a, b, c, d};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        out[i * 8 + 2 * p] = __low2half(pairs[p]);
        out[i * 8 + 2 * p + 1] = __high2half(pairs[p]);
    }
}

// Decode check: a word of 4 packed nibble bytes must yield, in this order, the values of the four
// low nibbles and then the four high nibbles.
void check_decode() {
    std::vector<uint32_t> in;
    // Every nibble value in every one of the 8 slots.
    for (int slot = 0; slot < 8; ++slot) {
        for (unsigned v = 0; v < 16; ++v) {
            uint32_t w = 0;
            for (int s = 0; s < 8; ++s) w |= (uint32_t) ((s == slot) ? v : 0) << (4 * s);
            in.push_back(w);
        }
    }
    std::mt19937_64 rng(0xD3C0DEu);
    for (int i = 0; i < 4096; ++i) in.push_back((uint32_t) rng());

    device_buffer din(in.size() * 4), dout(in.size() * 8 * 2);
    check_cuda(cudaMemcpy(din.p, in.data(), in.size() * 4, cudaMemcpyHostToDevice), "H2D decode");
    decode_probe_kernel<<<(int) ((in.size() + 255) / 256), 256>>>((const uint32_t *) din.p,
                                                                  (__half *) dout.p, (int) in.size());
    check_cuda(cudaGetLastError(), "decode probe launch");
    std::vector<__half> out(in.size() * 8);
    check_cuda(cudaMemcpy(out.data(), dout.p, out.size() * 2, cudaMemcpyDeviceToHost), "D2H decode");

    int bad = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        float want[8];
        for (int j = 0; j < 4; ++j) {
            const unsigned byte = (in[i] >> (8 * j)) & 0xFFu;
            want[j] = (float) fnx::mxfp4_e2m1_doubled(byte & 0xF);
            want[4 + j] = (float) fnx::mxfp4_e2m1_doubled(byte >> 4);
        }
        for (int j = 0; j < 8; ++j) {
            if (__half2float(out[i * 8 + j]) != want[j]) {
                if (bad < 4) {
                    std::printf("  decode word %08x slot %d: got %.6g want %.6g\n", in[i], j,
                                (double) __half2float(out[i * 8 + j]), (double) want[j]);
                }
                ++bad;
            }
        }
    }
    if (bad) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "PRMT decode mismatched %d of %zu values", bad, in.size() * 8);
        fail(msg);
    } else {
        std::printf("PASS: PRMT nibble decode matches the doubled E2M1 table on %zu words\n", in.size());
    }
}

// Double-precision reference dot product over the 17-byte block layout.
void cpu_matvec(const std::vector<fnx::mxfp4_block> & w, const std::vector<float> & x,
                std::vector<double> & y, int n_out, int n_in) {
    const int nb = n_in / fnx::MXFP4_QK;
    y.assign((size_t) n_out, 0.0);
    for (int r = 0; r < n_out; ++r) {
        const fnx::mxfp4_block * row = w.data() + (size_t) r * nb;
        double acc = 0.0;
        for (int kb = 0; kb < nb; ++kb) {
            const double d = (double) fnx::mxfp4_scale(row[kb].e);
            const float * xb = x.data() + (size_t) kb * fnx::MXFP4_QK;
            for (int j = 0; j < fnx::MXFP4_QK / 2; ++j) {
                acc += (double) fnx::mxfp4_e2m1_doubled(row[kb].qs[j] & 0xF) * d * (double) xb[j];
                acc += (double) fnx::mxfp4_e2m1_doubled(row[kb].qs[j] >> 4) * d *
                       (double) xb[j + fnx::MXFP4_QK / 2];
            }
        }
        y[(size_t) r] = acc;
    }
}

struct error_stats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2_rel = 0.0;
    int worst_row = -1;
};

error_stats compare(const std::vector<double> & ref, const std::vector<float> & test) {
    error_stats s;
    double max_ref = 0.0, l2 = 0.0, l2_ref = 0.0;
    for (double v : ref) max_ref = std::max(max_ref, std::fabs(v));
    const double floor = 1e-3 * max_ref + 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs((double) test[i] - ref[i]);
        const double rel = err / std::max(std::fabs(ref[i]), floor);
        s.max_abs = std::max(s.max_abs, err);
        if (rel > s.max_rel) {
            s.max_rel = rel;
            s.worst_row = (int) i;
        }
        l2 += err * err;
        l2_ref += ref[i] * ref[i];
    }
    s.l2_rel = std::sqrt(l2 / (l2_ref + 1e-300));
    return s;
}

void report(const char * label, const error_stats & s, const char * what) {
    std::printf("  %-30s max abs %.4e   max rel %.4e   L2 rel %.4e   (worst row %d)\n", label,
                s.max_abs, s.max_rel, s.l2_rel, s.worst_row);
    if (!(s.l2_rel <= 1e-3)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: %s L2 relative error %.4e exceeds 1e-3", what, label,
                      s.l2_rel);
        fail(msg);
    }
}

std::vector<fnx::mxfp4_block> random_matrix(int n_out, int n_in, uint32_t seed) {
    const int nb = n_in / fnx::MXFP4_QK;
    std::vector<fnx::mxfp4_block> w((size_t) n_out * nb);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t r = rng();
        w[i].e = (uint8_t) (124 + ((r >> 8) % 9));  // scales 2^-4 .. 2^4
        for (int j = 0; j < 16; ++j) w[i].qs[j] = (uint8_t) rng();
    }
    return w;
}

std::vector<float> random_x(int n_in, uint32_t seed) {
    std::vector<float> x((size_t) n_in);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float & v : x) v = u(rng);
    return x;
}

// Byte-exact pack check: every code byte and scale of the packed device buffers against the raw
// host blocks.
void check_pack_bytes(const std::vector<fnx::mxfp4_block> & w, const fnx::mxfp4_pack_dims & d,
                      const uint8_t * d_codes, const uint8_t * d_scales, const char * what) {
    std::vector<uint8_t> codes(fnx::mxfp4_pack_codes_bytes(d));
    std::vector<uint8_t> scales(fnx::mxfp4_pack_scales_bytes(d));
    check_cuda(cudaMemcpy(codes.data(), d_codes, codes.size(), cudaMemcpyDeviceToHost), "D2H codes");
    check_cuda(cudaMemcpy(scales.data(), d_scales, scales.size(), cudaMemcpyDeviceToHost), "D2H scales");
    size_t bad = 0;
    const size_t nb = (size_t) d.nb;
    for (int r = 0; r < d.n_out; ++r) {
        for (size_t kb = 0; kb < nb; ++kb) {
            const fnx::mxfp4_block & b = w[(size_t) r * nb + kb];
            const uint8_t * c = codes.data() + ((size_t) r * nb + kb) * 16;
            if (scales[(size_t) r * d.scale_stride + kb] != b.e) ++bad;
            if (std::memcmp(c, b.qs, 16) != 0) ++bad;
        }
    }
    if (bad) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "%s: %zu packed bytes differ from the raw blocks", what, bad);
        fail(msg);
    }
}

// Full comparison on one matrix: pack (both verify), then f32 / half2 / packed kernels against
// the double reference. Returns nothing; leaves the last packed result in y (unused).
void check_matrix(const char * name, const std::vector<fnx::mxfp4_block> & w, const std::vector<float> & x,
                  int n_out, int n_in) {
    const fnx::mxfp4_pack_dims d = fnx::mxfp4_pack_dims_of(n_out, n_in);
    const size_t mat_bytes = w.size() * sizeof(fnx::mxfp4_block);
    device_buffer draw(mat_bytes), dx(x.size() * sizeof(float)), dy((size_t) n_out * sizeof(float));
    device_buffer dcodes(fnx::mxfp4_pack_codes_bytes(d)), dscales(fnx::mxfp4_pack_scales_bytes(d));
    check_cuda(cudaMemcpy(draw.p, w.data(), mat_bytes, cudaMemcpyHostToDevice), "H2D weights");
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    fnx::mxfp4_pack((const fnx::mxfp4_block *) draw.p, (uint8_t *) dcodes.p, (uint8_t *) dscales.p, d);
    check_cuda(cudaGetLastError(), "mxfp4_pack launch");
    check_cuda(cudaDeviceSynchronize(), "mxfp4_pack sync");
    check_pack_bytes(w, d, (const uint8_t *) dcodes.p, (const uint8_t *) dscales.p, name);

    std::vector<float> y_f32((size_t) n_out), y_h2((size_t) n_out), y_p((size_t) n_out);
    fnx::mxfp4_matvec((const fnx::mxfp4_block *) draw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
    check_cuda(cudaGetLastError(), "mxfp4_matvec launch");
    check_cuda(cudaDeviceSynchronize(), "mxfp4_matvec sync");
    check_cuda(cudaMemcpy(y_f32.data(), dy.p, y_f32.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H f32");

    fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) draw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
    check_cuda(cudaGetLastError(), "mxfp4_matvec_half2 launch");
    check_cuda(cudaDeviceSynchronize(), "mxfp4_matvec_half2 sync");
    check_cuda(cudaMemcpy(y_h2.data(), dy.p, y_h2.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H half2");

    for (int stream = 0; stream < 2; ++stream) {
        fnx::mxfp4_matvec_packed((const uint8_t *) dcodes.p, (const uint8_t *) dscales.p, (const float *) dx.p,
                                 (float *) dy.p, d, stream != 0);
        check_cuda(cudaGetLastError(), "mxfp4_matvec_packed launch");
        check_cuda(cudaDeviceSynchronize(), "mxfp4_matvec_packed sync");
        std::vector<float> y_here((size_t) n_out);
        check_cuda(cudaMemcpy(y_here.data(), dy.p, y_here.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "D2H packed");
        if (stream == 0) {
            y_p.swap(y_here);
        } else if (std::memcmp(y_here.data(), y_p.data(), y_p.size() * sizeof(float)) != 0) {
            fail("packed matvec differs between the default and the streaming weight load");
        }
    }

    std::vector<double> y_ref;
    cpu_matvec(w, x, y_ref, n_out, n_in);
    const bool staged = fnx::mxfp4_packed_smem(n_in) <= 48 * 1024;
    const bool group = (d.nb % 4) == 0;
    std::printf("%s: %dx%d (%zu KB raw, nb %d, %s pack, %s activations, scale row %d)\n", name, n_out, n_in,
                mat_bytes >> 10, d.nb, group ? "4-block" : "byte", staged ? "staged" : "direct", d.scale_stride);
    report("f32 vs double", compare(y_ref, y_f32), name);
    report("half2 vs double", compare(y_ref, y_h2), name);
    report("packed vs double", compare(y_ref, y_p), name);
    std::vector<double> ref_h2(y_h2.begin(), y_h2.end());
    report("packed vs half2", compare(ref_h2, y_p), name);
}

void check_small_shapes() {
    check_matrix("random 512x1024", random_matrix(512, 1024, 0x1234u), random_x(1024, 0x4321u), 512, 1024);
    // nb = 3: exercises the bytewise pack path, and 137 rows leaves a partial last warp.
    check_matrix("random 137x96", random_matrix(137, 96, 0x999u), random_x(96, 0x777u), 137, 96);
    // Both pack paths at other block counts, and nb just under and at one lane pass of 32 blocks.
    check_matrix("random 37x160", random_matrix(37, 160, 0x111u), random_x(160, 0x222u), 37, 160);
    check_matrix("random 200x224", random_matrix(200, 224, 0x333u), random_x(224, 0x444u), 200, 224);
    check_matrix("random 64x992", random_matrix(64, 992, 0x555u), random_x(992, 0x666u), 64, 992);
    check_matrix("random 64x1024", random_matrix(64, 1024, 0xAA55u), random_x(1024, 0x55AAu), 64, 1024);
    // nb = 1024 needs more than 48 KB of staged activations: the direct path.
    check_matrix("random 8x32768 (direct)", random_matrix(8, 32768, 0x321u), random_x(32768, 0x654u), 8, 32768);
}

// blk.10's routed experts: expert `which` is ne[1] rows of ne[0] values at a fixed stride.
struct expert_matrix {
    int n_in = 0, n_out = 0;
    std::vector<fnx::mxfp4_block> w;  // one expert
};

expert_matrix read_expert(const fnx::Gguf & g, const char * tensor, int which) {
    expert_matrix m;
    const fnx::Tensor & t = g.t(tensor);
    m.n_in = (int) t.ne[0];
    m.n_out = (int) t.ne[1];
    const size_t row_bytes = t.row_bytes();
    const size_t expert_off = (size_t) which * (size_t) m.n_out * row_bytes;
    if (t.type != fnx::T_MXFP4 || (m.n_in % fnx::MXFP4_QK) != 0 ||
        row_bytes % sizeof(fnx::mxfp4_block) != 0 || expert_off + (size_t) m.n_out * row_bytes > t.nbytes) {
        throw std::runtime_error(std::string(tensor) + " is not a usable MXFP4 matrix");
    }
    m.w.resize((size_t) m.n_out * (m.n_in / fnx::MXFP4_QK));
    std::memcpy(m.w.data(), t.data + expert_off, m.w.size() * sizeof(fnx::mxfp4_block));
    return m;
}

struct bench_case {
    std::string name;
    std::function<void()> launch;
    double bytes = 0.0;  // weight bytes touched per pass
};

// Interleaved timing: every round runs every case back to back, the best mean per case wins.
// GPU 0 is shared with other jobs, so a single pass would measure whoever co-ran with it.
std::vector<double> time_cases(std::vector<bench_case> & cases, int reps, int rounds) {
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    std::vector<double> best(cases.size(), 1e30);
    for (auto & c : cases) c.launch();  // warmup
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    for (int r = 0; r < rounds; ++r) {
        for (size_t k = 0; k < cases.size(); ++k) {
            check_cuda(cudaEventRecord(start), "cudaEventRecord");
            for (int i = 0; i < reps; ++i) cases[k].launch();
            check_cuda(cudaEventRecord(stop), "cudaEventRecord");
            check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
            best[k] = std::min(best[k], (double) ms / reps);
        }
    }
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
    return best;
}

__global__ void nop_kernel() {}

// 10 real experts of one shape. The expert slices are identically shaped and contiguous, so their
// packed slices concatenate into one packed matrix of 10 * n_out rows. Expert 0 is checked against
// the double reference, then everything is timed interleaved:
//   * the existing half2 kernel, per expert (how the model calls it) and in one launch over all
//     10 experts (kernel throughput with ten launch boundaries merged),
//   * the packed kernel both ways, default and evict-first weight loads,
//   * an empty kernel, to show what ten launches cost on this shared GPU.
void bench_real_shape(const char * label, const std::vector<expert_matrix> & experts) {
    const int n_out = experts[0].n_out, n_in = experts[0].n_in;
    const int ne = (int) experts.size();
    const int rows = n_out * ne;
    const fnx::mxfp4_pack_dims d = fnx::mxfp4_pack_dims_of(n_out, n_in);
    const fnx::mxfp4_pack_dims dall = fnx::mxfp4_pack_dims_of(rows, n_in);
    const size_t expert_bytes = (size_t) n_out * d.nb * sizeof(fnx::mxfp4_block);
    const size_t codes_stride = (size_t) n_out * d.nb * fnx::MXFP4P_CODE_BYTES;
    const size_t scales_stride = (size_t) n_out * d.scale_stride;
    const size_t bytes = expert_bytes * ne;

    device_buffer draw(bytes), dcodes(codes_stride * ne), dscales(scales_stride * ne),
            dx((size_t) n_in * sizeof(float)), dy((size_t) rows * sizeof(float));
    for (int e = 0; e < ne; ++e) {
        check_cuda(cudaMemcpy((uint8_t *) draw.p + e * expert_bytes, experts[e].w.data(), expert_bytes,
                              cudaMemcpyHostToDevice),
                   "H2D expert");
    }
    const std::vector<float> x = random_x(n_in, 0xBEEF1234u);
    check_cuda(cudaMemcpy(dx.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    fnx::mxfp4_pack((const fnx::mxfp4_block *) draw.p, (uint8_t *) dcodes.p, (uint8_t *) dscales.p, dall);
    check_cuda(cudaGetLastError(), "real pack launch");
    check_cuda(cudaDeviceSynchronize(), "real pack sync");
    check_pack_bytes(experts[0].w, d, (const uint8_t *) dcodes.p, (const uint8_t *) dscales.p, label);

    // Correctness on expert 0 (row 0 of both buffers).
    std::vector<float> y_old((size_t) n_out), y_new((size_t) n_out);
    fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) draw.p, (const float *) dx.p, (float *) dy.p, n_out, n_in);
    check_cuda(cudaGetLastError(), "real half2 launch");
    check_cuda(cudaDeviceSynchronize(), "real half2 sync");
    check_cuda(cudaMemcpy(y_old.data(), dy.p, y_old.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H old");
    fnx::mxfp4_matvec_packed((const uint8_t *) dcodes.p, (const uint8_t *) dscales.p, (const float *) dx.p,
                             (float *) dy.p, d, true);
    check_cuda(cudaGetLastError(), "real packed launch");
    check_cuda(cudaDeviceSynchronize(), "real packed sync");
    check_cuda(cudaMemcpy(y_new.data(), dy.p, y_new.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H new");

    std::vector<double> y_ref;
    cpu_matvec(experts[0].w, x, y_ref, n_out, n_in);
    std::printf("%s: real expert 0, %dx%d (e8m0 of first block %u)\n", label, n_out, n_in,
                (unsigned) experts[0].w[0].e);
    report("half2 vs double", compare(y_ref, y_old), label);
    report("packed vs double", compare(y_ref, y_new), label);
    std::vector<double> ref_old(y_old.begin(), y_old.end());
    report("packed vs half2", compare(ref_old, y_new), label);

    auto old_e = [&](int e) {
        fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) ((const uint8_t *) draw.p + e * expert_bytes),
                                (const float *) dx.p, (float *) ((uint8_t *) dy.p + (size_t) e * n_out * 4), n_out,
                                n_in);
    };
    auto new_e = [&](int e, bool stream) {
        fnx::mxfp4_matvec_packed((const uint8_t *) dcodes.p + e * codes_stride,
                                 (const uint8_t *) dscales.p + e * scales_stride, (const float *) dx.p,
                                 (float *) ((uint8_t *) dy.p + (size_t) e * n_out * 4), d, stream);
    };
    std::vector<bench_case> cases;
    cases.push_back({"empty kernel, 10 launches", [&]() {
                         for (int e = 0; e < ne; ++e) nop_kernel<<<1, 32>>>();
                     },
                     0.0});
    cases.push_back({"half2, 10 launches", [&]() {
                         for (int e = 0; e < ne; ++e) old_e(e);
                     },
                     (double) bytes});
    cases.push_back({"half2, 1 launch", [&]() {
                         fnx::mxfp4_matvec_half2((const fnx::mxfp4_block *) draw.p, (const float *) dx.p,
                                                 (float *) dy.p, rows, n_in);
                     },
                     (double) bytes});
    for (int stream = 1; stream >= 0; --stream) {
        const std::string tag = stream ? "ldcs" : "ldg";
        cases.push_back({"packed " + tag + ", 10 launches", [&, stream]() {
                             for (int e = 0; e < ne; ++e) new_e(e, stream != 0);
                         },
                         (double) bytes});
        cases.push_back({"packed " + tag + ", 1 launch", [&, stream]() {
                             fnx::mxfp4_matvec_packed((const uint8_t *) dcodes.p, (const uint8_t *) dscales.p,
                                                      (const float *) dx.p, (float *) dy.p, dall, stream != 0);
                         },
                         (double) bytes});
    }
    const std::vector<double> ms = time_cases(cases, 4, 5);
    std::printf("  %s: 10 experts, %.1f MB of weights per pass\n", label, bytes / 1e6);
    for (size_t k = 0; k < cases.size(); ++k) {
        if (cases[k].bytes > 0.0) {
            std::printf("    %-28s %8.1f us   %7.1f GB/s   %.2fx the half2 kernel\n", cases[k].name.c_str(),
                        ms[k] * 1e3, cases[k].bytes / (ms[k] * 1e-3) / 1e9, ms[1] / ms[k]);
        } else {
            std::printf("    %-28s %8.1f us\n", cases[k].name.c_str(), ms[k] * 1e3);
        }
    }
}

// -- 1.6 GB pack pass -------------------------------------------------------

__global__ void fill_hash_kernel(uint32_t * p, int64_t nwords, uint32_t seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nwords) {
        p[i] = (uint32_t) ((uint64_t) i * 2654435761ull) ^ seed;
    }
}

uint8_t hash_byte(int64_t byte_index, uint32_t seed) {
    const uint32_t w = (uint32_t) ((uint64_t) (byte_index >> 2) * 2654435761ull) ^ seed;
    return (uint8_t) (w >> (8 * (byte_index & 3)));
}

void bench_pack_pass() {
    // One card's worth of experts: 1.6 GB of 17-byte blocks.
    const int n_in = 4096;
    const int nb = n_in / fnx::MXFP4P_QK;  // 128
    const int n_out = 735000;
    const fnx::mxfp4_pack_dims d = fnx::mxfp4_pack_dims_of(n_out, n_in);
    const size_t raw_bytes = (size_t) n_out * nb * sizeof(fnx::mxfp4_block);
    const size_t codes_bytes = fnx::mxfp4_pack_codes_bytes(d);
    const size_t scales_bytes = fnx::mxfp4_pack_scales_bytes(d);
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    std::printf("pack pass: %.3f GB raw -> %.3f GB codes + %.3f GB scales (%.3f GB packed, +%.2f%%); "
                "device free %.2f GB\n",
                raw_bytes / 1e9, codes_bytes / 1e9, scales_bytes / 1e9, (codes_bytes + scales_bytes) / 1e9,
                100.0 * ((codes_bytes + scales_bytes) / (double) raw_bytes - 1.0), free_b / 1e9);
    if (free_b < raw_bytes + codes_bytes + scales_bytes + ((size_t) 64 << 20)) {
        std::printf("  SKIP: not enough free device memory\n");
        return;
    }
    device_buffer draw(raw_bytes), dcodes(codes_bytes), dscales(scales_bytes);
    if (!draw.p || !dcodes.p || !dscales.p) {
        std::printf("  SKIP: allocation failed\n");
        return;
    }
    check_cuda(cudaMemset(draw.p, 0, raw_bytes), "memset raw");

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    // Interleaved: the pack kernel against a plain device-to-device copy of the same bytes.
    double best = 1e30, best_copy = 1e30;
    for (int r = 0; r < 5; ++r) {
        check_cuda(cudaEventRecord(start), "cudaEventRecord");
        fnx::mxfp4_pack((const fnx::mxfp4_block *) draw.p, (uint8_t *) dcodes.p, (uint8_t *) dscales.p, d);
        check_cuda(cudaEventRecord(stop), "cudaEventRecord");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        best = std::min(best, (double) ms);

        check_cuda(cudaEventRecord(start), "cudaEventRecord");
        check_cuda(cudaMemcpyAsync(dcodes.p, draw.p, codes_bytes, cudaMemcpyDeviceToDevice), "D2D copy");
        check_cuda(cudaEventRecord(stop), "cudaEventRecord");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        check_cuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        best_copy = std::min(best_copy, (double) ms);
    }
    check_cuda(cudaGetLastError(), "pack pass launch");
    const double traffic = (double) (raw_bytes + codes_bytes + scales_bytes);
    std::printf("  one pass: %8.3f ms   %7.1f GB/s effective   (%.1f ms per GB of experts)\n", best,
                traffic / (best * 1e-3) / 1e9, best / (raw_bytes / 1e9));
    std::printf("  same bytes as one D2D copy: %8.3f ms   %7.1f GB/s   (%.2fx the copy)\n", best_copy,
                (2.0 * codes_bytes) / (best_copy * 1e-3) / 1e9, best / best_copy);

    // Byte check at scale with a varying pattern, so a wrong row/stride shows up.
    const uint32_t seed = 0x51ED5EEDu;
    fill_hash_kernel<<<(unsigned) ((raw_bytes / 4 + 255) / 256), 256>>>((uint32_t *) draw.p, (int64_t) (raw_bytes / 4),
                                                                        seed);
    check_cuda(cudaGetLastError(), "fill hash");
    check_cuda(cudaDeviceSynchronize(), "fill hash sync");
    fnx::mxfp4_pack((const fnx::mxfp4_block *) draw.p, (uint8_t *) dcodes.p, (uint8_t *) dscales.p, d);
    check_cuda(cudaDeviceSynchronize(), "verify pack sync");

    enum { SAMPLES = 2048 };
    std::vector<int64_t> rows(SAMPLES);
    std::vector<std::vector<uint8_t>> got_codes(SAMPLES, std::vector<uint8_t>(16));
    std::vector<uint8_t> got_scale(SAMPLES);
    std::mt19937_64 rng(0xFEEDFACEu);
    for (int i = 0; i < SAMPLES; ++i) rows[i] = (int64_t) (rng() % (uint64_t) n_out);
    // One D2H per sample keeps the code short; the bytes are tiny.
    size_t bad = 0;
    for (int i = 0; i < SAMPLES; ++i) {
        const int64_t row = rows[i];
        const int64_t kb = (int64_t) (rng() % (uint64_t) nb);
        const int64_t b = row * nb + kb;
        check_cuda(cudaMemcpy(got_codes[i].data(), (uint8_t *) dcodes.p + (size_t) b * 16, 16, cudaMemcpyDeviceToHost),
                   "D2H sample codes");
        check_cuda(cudaMemcpy(&got_scale[i], (uint8_t *) dscales.p + (size_t) row * d.scale_stride + kb, 1,
                              cudaMemcpyDeviceToHost),
                   "D2H sample scale");
        const int64_t base = b * 17;
        if (got_scale[i] != hash_byte(base, seed)) ++bad;
        for (int j = 0; j < 16; ++j) {
            if (got_codes[i][j] != hash_byte(base + 1 + j, seed)) ++bad;
        }
    }
    if (bad) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "pack pass: %zu sampled bytes differ at 1.6 GB", bad);
        fail(msg);
    } else {
        std::printf("  PASS: %d sampled blocks (codes + scales) match the raw byte pattern\n", SAMPLES);
    }
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
}

}  // namespace

int main(int argc, char ** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device %d: %s (sm_%d%d, %d SMs, %.1f GB)\n", dev, prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

    check_decode();
    check_small_shapes();

    const char * gguf = argc > 1 ? argv[1]
                                 : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    try {
        fnx::Gguf g(gguf);
        std::vector<expert_matrix> up, down;
        for (int e = 0; e < 10; ++e) {
            up.push_back(read_expert(g, "blk.10.ffn_up_exps.weight", e));
            down.push_back(read_expert(g, "blk.10.ffn_down_exps.weight", e));
        }
        bench_real_shape("blk.10 up_exps", up);
        bench_real_shape("blk.10 down_exps", down);
    } catch (const std::exception & e) {
        std::printf("NOTE: %s: %s\n", gguf, e.what());
    }
    bench_pack_pass();

    if (g_failures == 0) {
        std::printf("PASS: all checks\n");
    } else {
        std::printf("FAIL: %d checks\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
