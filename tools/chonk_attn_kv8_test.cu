// Exactness and speed of src/chonk_attn_kv8.cuh -- int8 K/V with one f32 scale per position (the "kv8"
// tier) decoded on the tensor cores -- against (a) a double-precision CPU reference over the dequantized
// int8 cache the device holds and (b) a double-precision reference over the f16 cache the f16 path reads.
//
// (a) fixes the kernel's arithmetic: the reference reads exactly the int8 codes and f32 scales the append
//     kernel wrote, so any difference is the kernel's own f32 accumulation order (and the softmax's expf).
// (b) is the format's quantization error: "quant" below. That is the number the acceptance bar is about.
//
// Two data shapes: i.i.d. N(0,1) q/k/v, the generator tools/chonk_attn_int8_test.cu and the audit use, and
// one with a per-dim scale spread (sigma_d = exp(U(-1,1))), which is what makes one scale per 256-dim
// vector expensive: with dims of equal magnitude the scale only has to cover the gaussian tail, with dims
// of unequal magnitude every quiet dim is quantized at the loud dim's step.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_kv8_test.cu -o /tmp/chonk_attn_kv8_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_attn_kv8_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_int8.cuh"
#include "../src/chonk_attn_mma.cuh"
#include "../src/chonk_attn_kv8.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::KV8_MAXPOS;
constexpr double TOL_REF = 5e-4;   // kernel vs the double reference over the same int8 cache (the repo's bar)
constexpr int MAXTOK = 4;

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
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

uint16_t to_h(float x) {
    return __half_raw(__float2half_rn(x)).x;
}

float from_h(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

double max_abs_diff(const std::vector<float> & a, const std::vector<double> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - b[i]);
        if (!std::isfinite(d)) return INFINITY;   // a NaN/Inf difference must not hide behind max()
        m = std::max(m, d);
    }
    return m;
}

double max_abs(const std::vector<double> & a) {
    double m = 0.0;
    for (double x : a) m = std::max(m, std::fabs(x));
    return m;
}

// Host quantization of one vector: scale = amax / 127 (1.0 when all zero), code = clamp(lrint(x / scale)).
struct host_vec8 {
    int8_t code[HD];
    float scale;
};

host_vec8 host_quantize(const float * x) {
    host_vec8 r{};
    float amax = 0.0f;
    for (int d = 0; d < HD; ++d) amax = std::max(amax, std::fabs(x[d]));
    r.scale = (amax > 0.0f ? amax : 127.0f) / 127.0f;
    for (int d = 0; d < HD; ++d) {
        long q = std::lrint((double) x[d] / (double) r.scale);
        q = std::max(-127L, std::min(127L, q));
        r.code[d] = (int8_t) q;
    }
    return r;
}

// Double-precision causal attention over the dequantized int8 cache: codes [dim][max_pos], scales [max_pos].
void ref_kv8(const std::vector<float> & q, int n_tok, const std::vector<int8_t> & kc, const std::vector<int8_t> & vc,
             const std::vector<float> & ks, const std::vector<float> & vs, int max_pos, int pos0, int n_pos,
             std::vector<double> & out) {
    out.assign((size_t) n_tok * HEADS * HD, 0.0);
    std::vector<double> score(MAXPOS);
    for (int t = 0; t < n_tok; ++t) {
        const int nvalid = std::min(pos0 + t + 1, n_pos);
        for (int h = 0; h < HEADS; ++h) {
            const float * qh = q.data() + ((size_t) t * HEADS + h) * HD;
            double mx = -INFINITY;
            for (int p = 0; p < nvalid; ++p) {
                const double sk = (double) ks[p];
                double s = 0.0;
                for (int d = 0; d < HD; ++d) s += (double) qh[d] * ((double) kc[(size_t) d * max_pos + p] * sk);
                score[p] = s / 16.0;
                mx = std::max(mx, score[p]);
            }
            double sum = 0.0;
            for (int p = 0; p < nvalid; ++p) {
                score[p] = std::exp(score[p] - mx);
                sum += score[p];
            }
            double * o = out.data() + ((size_t) t * HEADS + h) * HD;
            for (int d = 0; d < HD; ++d) {
                double a = 0.0;
                for (int p = 0; p < nvalid; ++p)
                    a += score[p] * (double) vc[(size_t) d * max_pos + p] * (double) vs[p];
                o[d] = a / sum;
            }
        }
    }
}

// Double-precision causal attention over the f16 cache [dim][max_pos], i.e. the semantics chonk_attn.cuh
// and chonk_attn_mma.cuh implement.
void ref_f16(const std::vector<float> & q, int n_tok, const std::vector<uint16_t> & kc,
             const std::vector<uint16_t> & vc, int max_pos, int pos0, int n_pos, std::vector<double> & out) {
    out.assign((size_t) n_tok * HEADS * HD, 0.0);
    std::vector<double> score(MAXPOS);
    for (int t = 0; t < n_tok; ++t) {
        const int nvalid = std::min(pos0 + t + 1, n_pos);
        for (int h = 0; h < HEADS; ++h) {
            const float * qh = q.data() + ((size_t) t * HEADS + h) * HD;
            double mx = -INFINITY;
            for (int p = 0; p < nvalid; ++p) {
                double s = 0.0;
                for (int d = 0; d < HD; ++d) s += (double) qh[d] * (double) from_h(kc[(size_t) d * max_pos + p]);
                score[p] = s / 16.0;
                mx = std::max(mx, score[p]);
            }
            double sum = 0.0;
            for (int p = 0; p < nvalid; ++p) {
                score[p] = std::exp(score[p] - mx);
                sum += score[p];
            }
            double * o = out.data() + ((size_t) t * HEADS + h) * HD;
            for (int d = 0; d < HD; ++d) {
                double a = 0.0;
                for (int p = 0; p < nvalid; ++p) a += score[p] * (double) from_h(vc[(size_t) d * max_pos + p]);
                o[d] = a / sum;
            }
        }
    }
}

// ---- the widening probe: 8 int8 codes -> 8 f16 halves, checked against sign extension ------------------

__global__ void widen_probe_kernel(const unsigned * patterns, __half * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint4 w = fnx::chonk_attn_kv8_widen(patterns[i], patterns[i]);
    __half * o = out + 8 * (size_t) i;
    o[0] = __ushort_as_half((unsigned short) w.x);
    o[1] = __ushort_as_half((unsigned short) (w.x >> 16));
    o[2] = __ushort_as_half((unsigned short) w.y);
    o[3] = __ushort_as_half((unsigned short) (w.y >> 16));
    o[4] = __ushort_as_half((unsigned short) w.z);
    o[5] = __ushort_as_half((unsigned short) (w.z >> 16));
    o[6] = __ushort_as_half((unsigned short) w.w);
    o[7] = __ushort_as_half((unsigned short) (w.w >> 16));
}

void widen_case() {
    constexpr int N = 257;   // every byte value (repeated four times), plus one mixed pattern
    std::vector<unsigned> pat(N);
    for (int i = 0; i < 256; ++i) pat[i] = (unsigned) i * 0x01010101u;
    pat[256] = 0x7f0080ffu;  // bytes 0xff, 0x80, 0x00, 0x7f
    device_buffer dpat(N * sizeof(unsigned)), dout((size_t) N * 8 * sizeof(__half));
    check_cuda(cudaMemcpy(dpat.p, pat.data(), N * sizeof(unsigned), cudaMemcpyHostToDevice), "H2D patterns");
    widen_probe_kernel<<<1, N>>>(reinterpret_cast<const unsigned *>(dpat.p), reinterpret_cast<__half *>(dout.p), N);
    check_cuda(cudaGetLastError(), "widen probe launch");
    check_cuda(cudaDeviceSynchronize(), "widen probe sync");
    std::vector<__half> got((size_t) N * 8);
    check_cuda(cudaMemcpy(got.data(), dout.p, got.size() * sizeof(__half), cudaMemcpyDeviceToHost), "D2H widened");
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < 8; ++j) {
            const int byte = (int) ((pat[i] >> (8 * (j & 3))) & 0xffu);
            const int want = (int) (signed char) (unsigned char) byte;
            if (__half2float(got[(size_t) i * 8 + j]) != (float) want) ++bad;
        }
    }
    std::printf("widen: %d/%d bytes sign-extended exactly (%s)\n", N * 8 - bad, N * 8, bad ? "MISMATCH" : "ok");
    if (bad) fail("chonk_attn_kv8_widen is not an exact sign extension");
}

// ---- one attention case ---------------------------------------------------------------------------------

struct case_data {
    std::vector<float> q, k, v;                 // k, v: [n_pos][HD]
    std::vector<int8_t> kc8, vc8;               // [HD][max_pos], as the append kernel wrote them
    std::vector<float> ks8, vs8;                // [max_pos]
    std::vector<uint16_t> kcf, vcf;             // [HD][max_pos] f16
};

// pos_mode 0: i.i.d. N(0,1); 1: per-dim sigma = exp(U(-1,1)) on k and v, q i.i.d.
void make_case(case_data & c, int n_tok, int n_pos, int max_pos, int pos_mode, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> sig(HD, 1.0f);
    if (pos_mode == 1)
        for (auto & s : sig) s = std::exp(ud(rng));
    else if (pos_mode == 2)
        for (int d = 0; d < HD; d += 64) sig[d] = 8.0f;   // four loud channels, as real K caches carry
    c.q.assign((size_t) n_tok * HEADS * HD, 0.0f);
    for (auto & x : c.q) x = nd(rng);
    c.k.assign((size_t) n_pos * HD, 0.0f);
    c.v.assign((size_t) n_pos * HD, 0.0f);
    for (auto & x : c.k) x = nd(rng);
    for (auto & x : c.v) x = nd(rng);
    if (pos_mode == 1) {
        for (int p = 0; p < n_pos; ++p)
            for (int d = 0; d < HD; ++d) {
                c.k[(size_t) p * HD + d] *= sig[d];
                c.v[(size_t) p * HD + d] *= sig[d];
            }
    }
    c.kcf.assign(fnx::chonk_attn_cache_elems(max_pos), 0);
    c.vcf.assign(fnx::chonk_attn_cache_elems(max_pos), 0);
    for (int p = 0; p < n_pos; ++p)
        for (int d = 0; d < HD; ++d) {
            c.kcf[(size_t) d * max_pos + p] = to_h(c.k[(size_t) p * HD + d]);
            c.vcf[(size_t) d * max_pos + p] = to_h(c.v[(size_t) p * HD + d]);
        }
    c.kc8.assign(fnx::chonk_attn_kv8_cache_bytes(max_pos), 0);
    c.vc8.assign(fnx::chonk_attn_kv8_cache_bytes(max_pos), 0);
    c.ks8.assign((size_t) max_pos, 0.0f);
    c.vs8.assign((size_t) max_pos, 0.0f);
}

// Fills the int8 cache the way the engine does -- one append launch per position -- and reads it back, so
// the reference below sees exactly the bytes the kernel multiplies.
void prepare_kv8(case_data & c, int n_pos, int max_pos, device_buffer & dk_in, device_buffer & dv_in,
                 int8_t * dkc, int8_t * dvc, float * dks, float * dvs) {
    for (int p = 0; p < n_pos; ++p) {
        check_cuda(cudaMemcpy(dk_in.p, &c.k[(size_t) p * HD], HD * sizeof(float), cudaMemcpyHostToDevice), "H2D k");
        check_cuda(cudaMemcpy(dv_in.p, &c.v[(size_t) p * HD], HD * sizeof(float), cudaMemcpyHostToDevice), "H2D v");
        fnx::chonk_attn_kv8_append_kernel<<<1, HD>>>(dkc, dvc, dks, dvs, (const float *) dk_in.p,
                                                     (const float *) dv_in.p, p, max_pos);
    }
    check_cuda(cudaGetLastError(), "append launch");
    check_cuda(cudaDeviceSynchronize(), "append sync");
    check_cuda(cudaMemcpy(c.kc8.data(), dkc, c.kc8.size(), cudaMemcpyDeviceToHost), "D2H kc8");
    check_cuda(cudaMemcpy(c.vc8.data(), dvc, c.vc8.size(), cudaMemcpyDeviceToHost), "D2H vc8");
    check_cuda(cudaMemcpy(c.ks8.data(), dks, c.ks8.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ks8");
    check_cuda(cudaMemcpy(c.vs8.data(), dvs, c.vs8.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H vs8");
}

// The append kernel's last position against the host's own quantization, bit for bit.
void append_case(const case_data & c, int n_pos, int max_pos) {
    const int p = n_pos - 1;
    const host_vec8 hk = host_quantize(&c.k[(size_t) p * HD]);
    const host_vec8 hv = host_quantize(&c.v[(size_t) p * HD]);
    int bad = 0;
    for (int d = 0; d < HD; ++d) {
        if (c.kc8[(size_t) d * max_pos + p] != hk.code[d]) ++bad;
        if (c.vc8[(size_t) d * max_pos + p] != hv.code[d]) ++bad;
    }
    const bool sok = c.ks8[p] == hk.scale && c.vs8[p] == hv.scale;
    std::printf("append at %d: codes %s (%d off), scales %s\n", p, bad ? "MISMATCH" : "bit-identical", bad,
                sok ? "bit-identical" : "MISMATCH");
    if (bad || !sok) fail("append does not match the host quantization");
}

struct result {
    double ref, quant, mag;
};

result run_case(device_buffer & dq, device_buffer & dkc, device_buffer & dvc, device_buffer & dks, device_buffer & dvs,
                device_buffer & dout, device_buffer & dws, device_buffer & dk_in, device_buffer & dv_in, case_data & c,
                int n_tok, int n_pos, int max_pos, int pos_mode, bool check_append, unsigned seed,
                bool cross_check = false) {
    make_case(c, n_tok, n_pos, max_pos, pos_mode, seed);
    prepare_kv8(c, n_pos, max_pos, dk_in, dv_in, (int8_t *) dkc.p, (int8_t *) dvc.p, (float *) dks.p,
                (float *) dvs.p);
    if (check_append) append_case(c, n_pos, max_pos);

    const int pos0 = n_pos - n_tok;
    check_cuda(cudaMemcpy(dq.p, c.q.data(), c.q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(dkc.p, c.kc8.data(), c.kc8.size(), cudaMemcpyHostToDevice), "H2D kc8");
    check_cuda(cudaMemcpy(dvc.p, c.vc8.data(), c.vc8.size(), cudaMemcpyHostToDevice), "H2D vc8");
    check_cuda(cudaMemcpy(dks.p, c.ks8.data(), c.ks8.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ks8");
    check_cuda(cudaMemcpy(dvs.p, c.vs8.data(), c.vs8.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D vs8");

    const int nsplit = fnx::chonk_attn_kv8_splits(pos0, n_pos, n_tok);
    fnx::chonk_attn_kv8((const float *) dq.p, (const int8_t *) dkc.p, (const int8_t *) dvc.p, (const float *) dks.p,
                        (const float *) dvs.p, pos0, n_pos, max_pos, n_tok, (float *) dout.p, (float *) dws.p);
    check_cuda(cudaGetLastError(), "kv8 launch");
    check_cuda(cudaDeviceSynchronize(), "kv8 sync");
    std::vector<float> got((size_t) n_tok * HEADS * HD);
    check_cuda(cudaMemcpy(got.data(), dout.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    std::vector<double> want8, wantf;
    ref_kv8(c.q, n_tok, c.kc8, c.vc8, c.ks8, c.vs8, max_pos, pos0, n_pos, want8);
    ref_f16(c.q, n_tok, c.kcf, c.vcf, max_pos, pos0, n_pos, wantf);

    const result r{max_abs_diff(got, want8), max_abs_diff(got, wantf), max_abs(wantf)};
    const char * shape = pos_mode == 1 ? " (dim spread)" : (pos_mode == 2 ? " (loud channels)" : "");
    std::printf("  %d tok at %d..%d, %d positions%s, %d split%s: kernel-vs-reference %.2e, quantization "
                "(vs f16) %.2e, |out| %.3f\n",
                n_tok, pos0, pos0 + n_tok - 1, n_pos, shape, nsplit, nsplit == 1 ? "" : "s", r.ref, r.quant, r.mag);
    if (r.ref > TOL_REF) fail("kv8 kernel differs from the reference over its own cache");

    if (cross_check) {
        // The same int8 cache is exactly chonk_attn_int8.cuh's GROUP = 256 layout, so its CUDA-core kernel
        // must land on the same answer: two implementations, one format.
        if (n_pos > fnx::CHONK_ATTN_MAXPOS) {
            fail("the cross-check needs a context within CHONK_ATTN_MAXPOS");
        } else {
            fnx::chonk_attn_int8<HD>((const float *) dq.p, (const int8_t *) dkc.p, (const int8_t *) dvc.p,
                                     (const float *) dks.p, (const float *) dvs.p, pos0, n_pos, max_pos, n_tok,
                                     (float *) dout.p);
            check_cuda(cudaGetLastError(), "int8 g256 launch");
            check_cuda(cudaDeviceSynchronize(), "int8 g256 sync");
            std::vector<float> g256(got.size());
            check_cuda(cudaMemcpy(g256.data(), dout.p, g256.size() * sizeof(float), cudaMemcpyDeviceToHost),
                       "D2H g256");
            const double d = max_abs_diff(got, std::vector<double>(g256.begin(), g256.end()));
            std::printf("  cross-check vs chonk_attn_int8<256> (same cache, CUDA cores): %.2e\n", d);
            if (!(d < 1e-4)) fail("the tensor-core kv8 decode disagrees with the CUDA-core int8 decode");
        }
    }
    return r;
}

// ---- timing ---------------------------------------------------------------------------------------------

void bench(int n_pos, int max_pos, float * dq, __half * dkf, __half * dvf, int8_t * dkc, int8_t * dvc, float * dks,
           float * dvs, float * dout, float * dws, device_buffer & dk_in, device_buffer & dv_in) {
    const int pos0 = n_pos - 1;
    const int nsplit8 = fnx::chonk_attn_kv8_splits(pos0, n_pos, 1);
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event create");
    check_cuda(cudaEventCreate(&b), "event create");
    float t8 = 1e30f, tf = 1e30f, ti8 = 1e30f;
    const int rounds = 20;
    for (int r = 0; r < rounds + 3; ++r) {
        check_cuda(cudaEventRecord(a), "event a");
        fnx::chonk_attn_kv8(dq, dkc, dvc, dks, dvs, pos0, n_pos, max_pos, 1, dout, dws);
        check_cuda(cudaEventRecord(b), "event b");
        check_cuda(cudaEventSynchronize(b), "event sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
        if (r >= 3) t8 = std::min(t8, ms);
        if (n_pos <= fnx::CHONK_ATTN_MAXPOS) {
            check_cuda(cudaEventRecord(a), "event a");
            fnx::chonk_attn_mma(dq, dkf, dvf, pos0, n_pos, max_pos, 1, dout, dws);
            check_cuda(cudaEventRecord(b), "event b");
            check_cuda(cudaEventSynchronize(b), "event sync");
            check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
            if (r >= 3) tf = std::min(tf, ms);
            // The existing CUDA-core int8 tier on the identical cache, for scale.
            check_cuda(cudaEventRecord(a), "event a");
            fnx::chonk_attn_int8<HD>(dq, dkc, dvc, dks, dvs, pos0, n_pos, max_pos, 1, dout);
            check_cuda(cudaEventRecord(b), "event b");
            check_cuda(cudaEventSynchronize(b), "event sync");
            check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
            if (r >= 3) ti8 = std::min(ti8, ms);
        }
    }
    const double bpp = fnx::chonk_attn_kv8_bytes_per_pos();
    const double bpf = 2.0 * 2.0 * HD;
    const double sweep = (double) nsplit8 * (double) fnx::KV8_CH;  // positions the kernel walks
    std::printf("bench %d positions, 1 token, %d splits, min of %d rounds:\n", n_pos, nsplit8, rounds);
    std::printf("  kv8 (int8 codes, tensor cores) %8.1f us  %6.1f GB/s over %5.2f MiB | %.0f bytes/position\n",
                t8 * 1e3, sweep * bpp / t8 / 1e6, sweep * bpp / 1048576.0, bpp);
    if (n_pos <= fnx::CHONK_ATTN_MAXPOS) {
        std::printf("  f16 (chonk_attn_mma)           %8.1f us  %6.1f GB/s over %5.2f MiB | %.0f bytes/position | "
                    "kv8 %.2fx\n",
                    tf * 1e3, sweep * bpf / tf / 1e6, sweep * bpf / 1048576.0, bpf, tf / t8);
        std::printf("  int8 (chonk_attn_int8<256>)     %8.1f us  (CUDA cores, same cache and format) | kv8 %.2fx\n",
                    ti8 * 1e3, ti8 / t8);
    } else {
        std::printf("  f16 (chonk_attn_mma)                n/a  -- capped at %d positions (CHONK_ATTN_MAXPOS)\n",
                    fnx::CHONK_ATTN_MAXPOS);
    }

    // Append cost, 64 launches each.
    std::vector<float> k(HD, 0.5f), v(HD, 0.25f);
    check_cuda(cudaMemcpy(dk_in.p, k.data(), HD * sizeof(float), cudaMemcpyHostToDevice), "H2D k");
    check_cuda(cudaMemcpy(dv_in.p, v.data(), HD * sizeof(float), cudaMemcpyHostToDevice), "H2D v");
    float ta8 = 1e30f, taf = 1e30f;
    const int pos = n_pos - 1;
    for (int r = 0; r < 12; ++r) {
        check_cuda(cudaEventRecord(a), "event a");
        for (int i = 0; i < 64; ++i)
            fnx::chonk_attn_kv8_append_kernel<<<1, HD>>>(dkc, dvc, dks, dvs, (const float *) dk_in.p,
                                                         (const float *) dv_in.p, pos, max_pos);
        check_cuda(cudaEventRecord(b), "event b");
        check_cuda(cudaEventSynchronize(b), "event sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
        if (r >= 2) ta8 = std::min(ta8, ms / 64.0f);
        check_cuda(cudaEventRecord(a), "event a");
        for (int i = 0; i < 64; ++i)
            fnx::chonk_attn_append_kernel<<<1, HD>>>(dkf, dvf, (const float *) dk_in.p, (const float *) dv_in.p, pos,
                                                     max_pos);
        check_cuda(cudaEventRecord(b), "event b");
        check_cuda(cudaEventSynchronize(b), "event sync");
        check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
        if (r >= 2) taf = std::min(taf, ms / 64.0f);
    }
    std::printf("  append (per position): kv8 %.2f us, f16 %.2f us\n", ta8 * 1e3, taf * 1e3);
    check_cuda(cudaEventDestroy(a), "event destroy");
    check_cuda(cudaEventDestroy(b), "event destroy");
}

// Both kernels with the same grid: 4 tokens x 16 splits = 64 blocks at a 2048-position context, i.e. the
// block count the 8192-position kv8 call has. This is the measured anchor for "f16 at 64 blocks".
void bench_batch(int n_pos, int max_pos, float * dq4, __half * dkf, __half * dvf, int8_t * dkc, int8_t * dvc,
                 float * dks, float * dvs, float * dout) {
    const int n_tok = 4, pos0 = n_pos - n_tok;
    device_buffer dws(fnx::chonk_attn_kv8_workspace(n_tok, fnx::chonk_attn_kv8_splits(pos0, n_pos, n_tok)));
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event create");
    check_cuda(cudaEventCreate(&b), "event create");
    float t8 = 1e30f, tf = 1e30f;
    for (int r = 0; r < 20 + 3; ++r) {
        check_cuda(cudaEventRecord(a), "event a");
        fnx::chonk_attn_kv8(dq4, dkc, dvc, dks, dvs, pos0, n_pos, max_pos, n_tok, dout, (float *) dws.p);
        check_cuda(cudaEventRecord(b), "event b");
        check_cuda(cudaEventSynchronize(b), "event sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
        if (r >= 3) t8 = std::min(t8, ms);
        check_cuda(cudaEventRecord(a), "event a");
        fnx::chonk_attn_mma(dq4, dkf, dvf, pos0, n_pos, max_pos, n_tok, dout, (float *) dws.p);
        check_cuda(cudaEventRecord(b), "event b");
        check_cuda(cudaEventSynchronize(b), "event sync");
        check_cuda(cudaEventElapsedTime(&ms, a, b), "event elapsed");
        if (r >= 3) tf = std::min(tf, ms);
    }
    std::printf("  %d blocks (%d tokens x %d positions) end-loaded: kv8 %.1f us vs f16 %.1f us (kv8 %.2fx)\n",
                n_tok * 16, n_tok, n_pos, t8 * 1e3, tf * 1e3, tf / t8);
    check_cuda(cudaEventDestroy(a), "event destroy");
    check_cuda(cudaEventDestroy(b), "event destroy");
}

void bytes_report() {
    const double bpp = fnx::chonk_attn_kv8_bytes_per_pos();
    const double bpf = 2.0 * 2.0 * HD;
    std::printf("bytes per position (K and V, scales included): kv8 %.0f (%.1f%% saved), f16 %.0f\n", bpp,
                100.0 * (1.0 - bpp / bpf), bpf);
    for (int n : {2048, 8192, 262144}) {
        std::printf("  %6d positions: kv8 %7.2f MiB vs f16 %7.2f MiB (saved %6.2f MiB)\n", n, n * bpp / 1048576.0,
                    n * bpf / 1048576.0, n * (bpf - bpp) / 1048576.0);
    }
}

}  // namespace

int main() {
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "get device");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "device props");
    std::printf("device %d: %s, %d KiB shared memory per block (opt-in), %.0f GB/s peak HBM\n", dev, prop.name,
                (int) (prop.sharedMemPerBlockOptin >> 10),
                2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8.0) / 1e6);
    std::printf("kv8: 1 f32 scale per position per tensor, %d positions per split, up to %d positions; block shared "
                "memory %zu B; kernel-vs-reference tolerance %.0e\n\n",
                fnx::KV8_CH, fnx::KV8_MAXPOS, fnx::KV8_SMEM, TOL_REF);

    widen_case();

    const int max_pos = MAXPOS;
    case_data c;
    device_buffer dq((size_t) MAXTOK * HEADS * HD * sizeof(float));
    device_buffer dkc(fnx::chonk_attn_kv8_cache_bytes(max_pos));
    device_buffer dvc(fnx::chonk_attn_kv8_cache_bytes(max_pos));
    device_buffer dks((size_t) max_pos * sizeof(float));
    device_buffer dvs((size_t) max_pos * sizeof(float));
    device_buffer dout((size_t) MAXTOK * HEADS * HD * sizeof(float));
    const int wsplits = fnx::chonk_attn_kv8_splits(max_pos - 1, max_pos, MAXTOK);
    device_buffer dws(fnx::chonk_attn_kv8_workspace(MAXTOK, wsplits));
    device_buffer dk_in(HD * sizeof(float)), dv_in(HD * sizeof(float));

    std::printf("kernel-vs-reference: the kernel's own arithmetic over the int8 cache (bar %.0e)\n"
                "quantization: the int8 cache against the f16 cache, each with its own rounding\n",
                TOL_REF);
    result r2048, r8192;
    {
        // Three seeds at both lengths: the quantization error is data-dependent, so report its range.
        const unsigned seeds[3] = {0x5eedu, 0xa11ceu, 0xbeefu};
        double q2[3], q8[3];
        for (int i = 0; i < 3; ++i) {
            r2048 = run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, 2048, max_pos, 0, i == 0,
                             seeds[i], i == 0);
            q2[i] = r2048.quant;
            r8192 = run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, max_pos, max_pos, 0, false,
                             seeds[i]);
            q8[i] = r8192.quant;
        }
        std::sort(q2, q2 + 3);
        std::sort(q8, q8 + 3);
        std::printf("  -> 3 seeds, 2048: quant %.2e / %.2e / %.2e (min/median/max)\n", q2[0], q2[1], q2[2]);
        std::printf("  -> 3 seeds, 8192: quant %.2e / %.2e / %.2e (min/median/max)\n", q8[0], q8[1], q8[2]);
        run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 4, max_pos, max_pos, 0, false, seeds[0]);
    }
    {
        // Small contexts: one split (the launch writes the normalised answer itself), a tile tail, and a
        // context that ends exactly on a split boundary.
        const unsigned seed = 0x9911u;
        run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, 100, max_pos, 0, true, seed);
        run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, 131, max_pos, 0, false, seed);
        run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, 256, max_pos, 0, false, seed);
    }
    {
        // What one scale per 256-dim vector costs when the dims are not equally loud: a smooth spread and
        // the sparse loud channels real K caches carry.
        const unsigned seed = 0x2b2bu;
        const result rd = run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, 2048, max_pos, 1, false, seed);
        const result rl = run_case(dq, dkc, dvc, dks, dvs, dout, dws, dk_in, dv_in, c, 1, 2048, max_pos, 2, false, seed);
        std::printf("  -> 2048 quant by shape: dim spread %.2e, loud channels %.2e (i.i.d. above)\n", rd.quant,
                    rl.quant);
    }

    bytes_report();

    // Timing: both caches resident and filled over the whole range, same q/k/v for both.
    {
        const unsigned seed = 0x77u;
        make_case(c, 1, max_pos, max_pos, 0, seed);
        device_buffer dkf(fnx::chonk_attn_cache_elems(max_pos) * sizeof(__half));
        device_buffer dvf(fnx::chonk_attn_cache_elems(max_pos) * sizeof(__half));
        check_cuda(cudaMemcpy(dkf.p, c.kcf.data(), c.kcf.size() * sizeof(__half), cudaMemcpyHostToDevice), "H2D kcf");
        check_cuda(cudaMemcpy(dvf.p, c.vcf.data(), c.vcf.size() * sizeof(__half), cudaMemcpyHostToDevice), "H2D vcf");
        prepare_kv8(c, max_pos, max_pos, dk_in, dv_in, (int8_t *) dkc.p, (int8_t *) dvc.p, (float *) dks.p,
                    (float *) dvs.p);
        append_case(c, max_pos, max_pos);
        check_cuda(cudaMemcpy(dq.p, c.q.data(), c.q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
        check_cuda(cudaMemcpy(dkc.p, c.kc8.data(), c.kc8.size(), cudaMemcpyHostToDevice), "H2D kc8");
        check_cuda(cudaMemcpy(dvc.p, c.vc8.data(), c.vc8.size(), cudaMemcpyHostToDevice), "H2D vc8");
        check_cuda(cudaMemcpy(dks.p, c.ks8.data(), c.ks8.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ks8");
        check_cuda(cudaMemcpy(dvs.p, c.vs8.data(), c.vs8.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D vs8");
        bench(2048, max_pos, (float *) dq.p, (__half *) dkf.p, (__half *) dvf.p, (int8_t *) dkc.p, (int8_t *) dvc.p,
              (float *) dks.p, (float *) dvs.p, (float *) dout.p, (float *) dws.p, dk_in, dv_in);
        // Four copies of the same query token, so the grid is 64 blocks like the 8192-position call below
        // (n_tok = 4 at the 2048-position context end).
        std::vector<float> q4((size_t) MAXTOK * HEADS * HD);
        for (int t = 0; t < MAXTOK; ++t) std::copy(c.q.begin(), c.q.begin() + HEADS * HD, q4.begin() + t * HEADS * HD);
        check_cuda(cudaMemcpy(dq.p, q4.data(), q4.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q4");
        bench_batch(2048, max_pos, (float *) dq.p, (__half *) dkf.p, (__half *) dvf.p, (int8_t *) dkc.p,
                    (int8_t *) dvc.p, (float *) dks.p, (float *) dvs.p, (float *) dout.p);
        bench(max_pos, max_pos, (float *) dq.p, (__half *) dkf.p, (__half *) dvf.p, (int8_t *) dkc.p, (int8_t *) dvc.p,
              (float *) dks.p, (float *) dvs.p, (float *) dout.p, (float *) dws.p, dk_in, dv_in);
    }

    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s)\n", g_failures, g_failures == 1 ? "" : "s");
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
