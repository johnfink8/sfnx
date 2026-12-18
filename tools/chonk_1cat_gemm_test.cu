// Tests and benches for the vendored 1CatRT SM70 GGUF dp4a GEMV
// (src/chonk_1cat_gemv.hpp): correctness of one_cat_gemv_q8 / _mxfp4 against
// double-precision CPU references and against our own kernels, on random
// tensors and on real blk.10 tensors from the NemoChonk GGUF, then the four
// probe shapes (Q8 3072x3072, Q8 3072x12288, MXFP4 3072x4096 and 4096x768
// with 10 experts) on GPU 0.
//
// CPU references use the same activation the implementation under test does:
// the 1Cat path quantizes x to Q8_1 first (host-replicated here), while
// mxfp4_matvec_half2 consumes the float activation directly.
//
// Build through the Makefile: make bin/chonk_1cat_gemm_test
// Run: CUDA_VISIBLE_DEVICES=0 bin/chonk_1cat_gemm_test [model.gguf]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

#include "../src/chonk_1cat_gemv.hpp"
#include "../src/chonk_mxfp4.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/gguf.hpp"
#include "../src/third_party/1cat/include/onecat/ops_gemm.h"
#include "../src/third_party/1cat/kernels/gemm/gguf_codebooks.cuh"
#include "../src/third_party/1cat/runtime/internal.hpp"

namespace {

int g_fail = 0;

#define CK(x)                                                          \
  do {                                                                 \
    cudaError_t e_ = (x);                                              \
    if (e_ != cudaSuccess) {                                           \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__,               \
                  cudaGetErrorString(e_));                             \
      ++g_fail;                                                        \
    }                                                                  \
  } while (0)

const char* kDefaultGguf =
    "/home/joe/models/nemochonk/"
    "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";

// ---- host block views (byte-identical to the device layouts) --------------
struct Q8Block {
  uint16_t d;
  int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "Q8_0 block");
struct MxBlock {
  uint8_t e;
  uint8_t qs[16];
};
static_assert(sizeof(MxBlock) == 17, "MXFP4 block");
static_assert(sizeof(fnx::q8_1_block) == 36, "q8_1 block");

Q8Block load_q8(const uint8_t* p) {
  Q8Block b;
  std::memcpy(&b, p, sizeof b);
  return b;
}
MxBlock load_mx(const uint8_t* p) {
  MxBlock b;
  std::memcpy(&b, p, sizeof b);
  return b;
}

// ---- device buffers (4 B of slack; MXFP4 reads its code window aligned) ---
struct Buf {
  void* p = nullptr;
  explicit Buf(size_t bytes) { CK(cudaMalloc(&p, bytes + 64)); }
  ~Buf() { if (p) cudaFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
};

void up(Buf& b, const void* src, size_t bytes) {
  CK(cudaMemcpyAsync(b.p, src, bytes, cudaMemcpyHostToDevice));
}

// ---- the vendored kernel alone, with a prepacked 1Cat Q8_1 activation ------
using OnecatQ81 = onecat::sm70::gguf::BlockQ8_1;

__global__ __launch_bounds__(256) void fnx_q8_to_onecat_kernel(
    const fnx::q8_1_block* __restrict__ src, OnecatQ81* __restrict__ dst,
    int groups) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  for (int g = blockIdx.x * warps + warp; g < groups; g += gridDim.x * warps) {
    dst[g].qs[lane] = src[g].qs[lane];
    if (lane == 0) dst[g].ds = __floats2half2_rn(src[g].d, 0.0f);
  }
}

void fnx_q8_to_onecat(const fnx::q8_1_block* src, OnecatQ81* dst, int n_in,
                      cudaStream_t stream) {
  const int groups = n_in / 32;
  const int blocks = (groups + 7) / 8;
  fnx_q8_to_onecat_kernel<<<blocks, 256, 0, stream>>>(src, dst, groups);
  CK(cudaGetLastError());
}

// onecat_gemm_gguf M=1 with the activation already in 1Cat's Q8_1 layout.
void onecat_gemv_only(OnecatGgmlType type, const void* w, const OnecatQ81* xq,
                      __half* out, void* partials, size_t partials_bytes,
                      int n_out, int n_in, cudaStream_t stream) {
  OnecatGemmGgufDesc d{};
  d.input = xq;
  d.weight = w;
  d.bias = nullptr;
  d.output = out;
  d.workspace = partials;
  d.workspace_bytes = partials_bytes;
  d.m = 1;
  d.n = n_out;
  d.k = n_in;
  d.ggml_type = type;
  d.input_is_q8_1 = true;
  d.fuse_silu_mul = false;
  OnecatStreamImpl si;
  si.stream = stream;
  si.device_id = 0;
  si.owned = false;
  if (onecat_gemm_gguf(
          reinterpret_cast<OnecatSession>(static_cast<uintptr_t>(1)), &d,
          &si) != ONECAT_OK)
    ++g_fail;
}

void down(void* dst, const Buf& b, size_t bytes) {
  CK(cudaMemcpyAsync(dst, b.p, bytes, cudaMemcpyDeviceToHost));
  CK(cudaStreamSynchronize(nullptr));
}

// ---- 1Cat Q8_1 activation, host replica of the kernel's quantizer ---------
struct HostQ81 {
  std::vector<int8_t> q;
  std::vector<float> d;  // half-rounded, as __low2float(ds) sees it
};

HostQ81 quantize_1cat_host(const std::vector<float>& x) {
  const int ng = (int) (x.size() / 32);
  HostQ81 out;
  out.q.resize(x.size());
  out.d.resize((size_t) ng);
  for (int g = 0; g < ng; ++g) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[(size_t) g * 32 + j]));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int j = 0; j < 32; ++j) {
      int q = amax > 0.0f ? (int) std::lrint(x[(size_t) g * 32 + j] * inv) : 0;
      q = std::max(-127, std::min(127, q));
      out.q[(size_t) g * 32 + j] = (int8_t) q;
    }
    out.d[(size_t) g] = __half2float(__float2half_rn(d));
  }
  return out;
}

// ---- CPU references (double accumulation) ---------------------------------
std::vector<double> cpu_dot_q8(const uint8_t* w, int n_out, int n_in,
                               const std::vector<int8_t>& q,
                               const std::vector<float>& d) {
  const int nb = n_in / 32;
  std::vector<double> y((size_t) n_out, 0.0);
  for (int r = 0; r < n_out; ++r) {
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
      const Q8Block blk = load_q8(w + ((size_t) r * nb + b) * sizeof(Q8Block));
      long s = 0;
      for (int j = 0; j < 32; ++j)
        s += (long) blk.qs[j] * (long) q[(size_t) b * 32 + j];
      acc += (double) fnx::q8_0_f16_to_f32(blk.d) * (double) d[(size_t) b] * (double) s;
    }
    y[(size_t) r] = acc;
  }
  return y;
}

// Float activation: what mxfp4_matvec_half2 is compared against.
std::vector<double> cpu_dot_mxfp4_f32x(const uint8_t* w, int n_out, int n_in,
                                       const std::vector<float>& x) {
  const int nb = n_in / 32;
  std::vector<double> y((size_t) n_out, 0.0);
  for (int r = 0; r < n_out; ++r) {
    double acc = 0.0;
    const uint8_t* row = w + (size_t) r * nb * sizeof(MxBlock);
    for (int b = 0; b < nb; ++b) {
      const MxBlock blk = load_mx(row + (size_t) b * sizeof(MxBlock));
      const float* xb = x.data() + (size_t) b * 32;
      double s = 0.0;
      for (int j = 0; j < 16; ++j) {
        s += (double) fnx::mxfp4_e2m1_doubled(blk.qs[j] & 0x0F) * (double) xb[j];
        s += (double) fnx::mxfp4_e2m1_doubled(blk.qs[j] >> 4) *
             (double) xb[j + 16];
      }
      acc += (double) fnx::mxfp4_scale(blk.e) * s;
    }
    y[(size_t) r] = acc;
  }
  return y;
}

// Q8_1 activation: what the 1Cat dp4a path (and our q8 dp4a) computes.
std::vector<double> cpu_dot_mxfp4_q8x(const uint8_t* w, int n_out, int n_in,
                                      const HostQ81& xq) {
  const int nb = n_in / 32;
  std::vector<double> y((size_t) n_out, 0.0);
  for (int r = 0; r < n_out; ++r) {
    double acc = 0.0;
    const uint8_t* row = w + (size_t) r * nb * sizeof(MxBlock);
    for (int b = 0; b < nb; ++b) {
      const MxBlock blk = load_mx(row + (size_t) b * sizeof(MxBlock));
      long s = 0;
      for (int j = 0; j < 16; ++j) {
        s += (long) fnx::mxfp4_e2m1_doubled(blk.qs[j] & 0x0F) *
             (long) xq.q[(size_t) b * 32 + j];
        s += (long) fnx::mxfp4_e2m1_doubled(blk.qs[j] >> 4) *
             (long) xq.q[(size_t) b * 32 + j + 16];
      }
      acc += (double) fnx::mxfp4_scale(blk.e) * (double) xq.d[(size_t) b] * (double) s;
    }
    y[(size_t) r] = acc;
  }
  return y;
}

struct Err {
  double l2 = 0.0;
  double max = 0.0;
};

Err compare(const std::vector<float>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0, mx = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double e = (double) got[i] - ref[i];
    num += e * e;
    den += ref[i] * ref[i];
    mx = std::max(mx, std::fabs(e));
  }
  Err r;
  r.l2 = std::sqrt(num / std::max(1e-300, den));
  r.max = mx;
  return r;
}

void report(const char* label, const Err& e) {
  const bool ok = e.l2 <= 1e-3;
  std::printf("  %s %-52s L2 rel %.3e  max abs %.3e\n", ok ? "PASS" : "FAIL",
              label, e.l2, e.max);
  if (!ok) ++g_fail;
}

// ---- host weight generators ------------------------------------------------
std::vector<uint8_t> gen_q8(int n_out, int n_in, uint32_t seed) {
  const int nb = n_in / 32;
  std::vector<uint8_t> w((size_t) n_out * nb * 34);
  std::mt19937_64 rng(seed);
  for (int r = 0; r < n_out; ++r) {
    for (int b = 0; b < nb; ++b) {
      Q8Block blk;
      blk.d = __half_as_ushort(__float2half_rn(0.0078125f));
      for (int j = 0; j < 32; ++j) blk.qs[j] = (int8_t) ((int) (rng() % 255) - 127);
      std::memcpy(&w[((size_t) r * nb + b) * 34], &blk, 34);
    }
  }
  return w;
}

std::vector<uint8_t> gen_mxfp4(int n_out, int n_in, uint32_t seed) {
  const int nb = n_in / 32;
  std::vector<uint8_t> w((size_t) n_out * nb * 17);
  std::mt19937_64 rng(seed);
  for (int r = 0; r < n_out; ++r) {
    for (int b = 0; b < nb; ++b) {
      MxBlock blk;
      blk.e = (uint8_t) (124 + ((rng() >> 8) % 9));
      for (int j = 0; j < 16; ++j) blk.qs[j] = (uint8_t) (rng() & 0xFFu);
      std::memcpy(&w[((size_t) r * nb + b) * 17], &blk, 17);
    }
  }
  return w;
}

std::vector<float> gen_x(int n_in, uint32_t seed) {
  std::vector<float> x((size_t) n_in);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  for (float& v : x) v = u(rng);
  return x;
}

// ---- correctness cases -----------------------------------------------------

void test_q8(const char* label, const uint8_t* w_host, int n_out, int n_in) {
  const int nb = n_in / 32;
  const size_t wb = (size_t) n_out * nb * 34;
  const std::vector<float> x = gen_x(n_in, 11u);

  Buf dw(wb), dx((size_t) n_in * 4), dy((size_t) n_out * 4);
  Buf dxq((size_t) nb * sizeof(fnx::q8_1_block)), dy_ours((size_t) n_out * 4);
  up(dw, w_host, wb);
  up(dx, x.data(), x.size() * 4);

  cudaStream_t stream = nullptr;
  CK(cudaStreamCreate(&stream));
  const cudaError_t st = one_cat_gemv_q8(dw.p, (const float*) dx.p,
                                         (float*) dy.p, n_out, n_in, stream);
  CK(cudaStreamSynchronize(stream));
  if (st != cudaSuccess) {
    std::printf("FAIL %s: one_cat_gemv_q8 -> %s\n", label,
                cudaGetErrorString(st));
    ++g_fail;
    cudaStreamDestroy(stream);
    return;
  }

  fnx::q8_1_quantize((const float*) dx.p, (fnx::q8_1_block*) dxq.p, n_in, stream);
  fnx::q8_0_matvec_dp4a((const fnx::q8_0_block*) dw.p,
                        (fnx::q8_1_block*) dxq.p, (float*) dy_ours.p, n_out,
                        n_in, stream);
  CK(cudaStreamSynchronize(stream));

  std::vector<float> y1((size_t) n_out), y2((size_t) n_out);
  std::vector<fnx::q8_1_block> xq((size_t) nb);
  down(y1.data(), dy, y1.size() * 4);
  down(y2.data(), dy_ours, y2.size() * 4);
  down(xq.data(), dxq, xq.size() * sizeof(fnx::q8_1_block));

  const HostQ81 hq = quantize_1cat_host(x);
  const std::vector<double> ref_1cat = cpu_dot_q8(w_host, n_out, n_in, hq.q, hq.d);

  std::vector<int8_t> oq((size_t) n_in);
  std::vector<float> od((size_t) nb);
  for (int b = 0; b < nb; ++b) {
    std::memcpy(&oq[(size_t) b * 32], xq[(size_t) b].qs, 32);
    od[(size_t) b] = xq[(size_t) b].d;
  }
  const std::vector<double> ref_ours =
      cpu_dot_q8(w_host, n_out, n_in, oq, od);

  char line[160];
  std::snprintf(line, sizeof line, "%s: 1Cat q8 %dx%d", label, n_out, n_in);
  report(line, compare(y1, ref_1cat));
  std::snprintf(line, sizeof line, "%s: fnx q8 dp4a %dx%d", label, n_out, n_in);
  report(line, compare(y2, ref_ours));
  cudaStreamDestroy(stream);
}

void test_mxfp4(const char* label, const uint8_t* w_host, int n_out, int n_in) {
  const int nb = n_in / 32;
  const size_t wb = (size_t) n_out * nb * 17;
  const std::vector<float> x = gen_x(n_in, 12u);

  Buf dw(wb), dx((size_t) n_in * 4), dy((size_t) n_out * 4),
      dy_ours((size_t) n_out * 4);
  up(dw, w_host, wb);
  up(dx, x.data(), x.size() * 4);

  cudaStream_t stream = nullptr;
  CK(cudaStreamCreate(&stream));
  const cudaError_t st = one_cat_gemv_mxfp4(
      dw.p, (const float*) dx.p, (float*) dy.p, n_out, n_in, stream);
  CK(cudaStreamSynchronize(stream));
  if (st != cudaSuccess) {
    std::printf("FAIL %s: one_cat_gemv_mxfp4 -> %s\n", label,
                cudaGetErrorString(st));
    ++g_fail;
    cudaStreamDestroy(stream);
    return;
  }

  fnx::mxfp4_matvec_half2((const fnx::mxfp4_block*) dw.p, (const float*) dx.p,
                          (float*) dy_ours.p, n_out, n_in, stream);
  CK(cudaStreamSynchronize(stream));

  std::vector<float> y1((size_t) n_out), y2((size_t) n_out);
  down(y1.data(), dy, y1.size() * 4);
  down(y2.data(), dy_ours, y2.size() * 4);

  const HostQ81 hq = quantize_1cat_host(x);
  const std::vector<double> ref_1cat =
      cpu_dot_mxfp4_q8x(w_host, n_out, n_in, hq);
  const std::vector<double> ref_ours =
      cpu_dot_mxfp4_f32x(w_host, n_out, n_in, x);

  char line[160];
  std::snprintf(line, sizeof line, "%s: 1Cat mxfp4 %dx%d", label, n_out, n_in);
  report(line, compare(y1, ref_1cat));
  std::snprintf(line, sizeof line, "%s: fnx mxfp4 half2 %dx%d", label, n_out,
                n_in);
  report(line, compare(y2, ref_ours));
  cudaStreamDestroy(stream);
}

// ---- timing ----------------------------------------------------------------
template <class F>
double mean_ms(F& f, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a));
  for (int i = 0; i < reps; ++i) f();
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return (double) ms / reps;
}

struct BenchCase {
  std::string name;
  std::function<void()> fn;
  double bytes = 0.0;
};

struct BenchResult {
  double us = 0.0;
};

std::vector<BenchResult> bench_section(const char* title,
                                       std::vector<BenchCase>& cs, int rounds,
                                       int reps) {
  std::printf("\n== %s ==\n", title);
  std::vector<double> best(cs.size(), 1e30);
  for (auto& c : cs)
    for (int i = 0; i < 3; ++i) c.fn();
  CK(cudaDeviceSynchronize());
  for (int r = 0; r < rounds; ++r) {
    for (size_t i = 0; i < cs.size(); ++i) {
      const double ms = mean_ms(cs[i].fn, reps);
      best[i] = std::min(best[i], ms);
    }
  }
  std::vector<BenchResult> out(cs.size());
  for (size_t i = 0; i < cs.size(); ++i) {
    const double ms = best[i];
    out[i].us = ms * 1e3;
    std::printf("  %-34s %9.1f us", cs[i].name.c_str(), ms * 1e3);
    if (cs[i].bytes > 0.0) std::printf("  %7.1f GB/s", cs[i].bytes / (ms * 1e6));
    std::printf("\n");
  }
  return out;
}

void print_ratio(const char* label, const BenchResult& onecat,
                 const BenchResult& ours) {
  std::printf("  ratio %-26s ours/1cat = %.2fx\n", label, ours.us / onecat.us);
}

// ---- real GGUF tensors -----------------------------------------------------
struct RealTensors {
  const uint8_t* q8_attn_q = nullptr;       // 3072 x 3072, T_Q8_0
  size_t q8_attn_q_bytes = 0;
  const uint8_t* up_exps = nullptr;         // ne0 768, ne1 4096, ne2 512, MXFP4
  size_t up_expert_bytes = 0;
  const uint8_t* down_exps = nullptr;       // ne0 4096, ne1 768, ne2 512, MXFP4
  size_t down_expert_bytes = 0;
  int up_nout = 0, up_nin = 0, down_nout = 0, down_nin = 0;
  int up_experts = 0, down_experts = 0;
};

bool load_real(const fnx::Gguf& g, RealTensors& rt) {
  try {
    const fnx::Tensor& q = g.t("blk.10.attn_q.weight");
    if (q.type == fnx::T_Q8_0 && q.ne[0] == 3072 && q.ne[1] == 3072) {
      rt.q8_attn_q = q.data;
      rt.q8_attn_q_bytes = q.nbytes;
    }
    const fnx::Tensor& up = g.t("blk.10.ffn_up_exps.weight");
    if (up.type == fnx::T_MXFP4 && up.ne[0] == 768 && up.ne[1] == 4096) {
      rt.up_exps = up.data;
      rt.up_nin = (int) up.ne[0];
      rt.up_nout = (int) up.ne[1];
      rt.up_experts = (int) up.ne[2];
      rt.up_expert_bytes = (size_t) rt.up_nout * up.row_bytes();
    }
    const fnx::Tensor& dn = g.t("blk.10.ffn_down_exps.weight");
    if (dn.type == fnx::T_MXFP4 && dn.ne[0] == 4096 && dn.ne[1] == 768) {
      rt.down_exps = dn.data;
      rt.down_nin = (int) dn.ne[0];
      rt.down_nout = (int) dn.ne[1];
      rt.down_experts = (int) dn.ne[2];
      rt.down_expert_bytes = (size_t) rt.down_nout * dn.row_bytes();
    }
  } catch (const std::exception& e) {
    std::printf("NOTE: real tensors unavailable: %s\n", e.what());
    return false;
  }
  return rt.q8_attn_q != nullptr || rt.up_exps != nullptr ||
         rt.down_exps != nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  cudaDeviceProp prop{};
  int dev = 0;
  CK(cudaGetDevice(&dev));
  CK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device %d: %s (sm_%d%d, %d SMs)\n", dev, prop.name, prop.major,
              prop.minor, prop.multiProcessorCount);
  if (prop.major != 7 || prop.minor != 0) {
    std::printf("FAIL: these kernels are sm_70 only\n");
    return 1;
  }
  CK(cudaSetDevice(0));

  // ---- real tensors (optional) --------------------------------------------
  RealTensors rt;
  std::unique_ptr<fnx::Gguf> gguf;
  std::string path = argc > 1 ? argv[1] : kDefaultGguf;
  {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f != nullptr) {
      std::fclose(f);
      std::printf("gguf: %s\n", path.c_str());
      try {
        gguf = std::make_unique<fnx::Gguf>(path);
        load_real(*gguf, rt);
      } catch (const std::exception& e) {
        std::printf("NOTE: cannot read %s: %s\n", path.c_str(), e.what());
        rt = RealTensors{};
      }
    } else if (argc > 1) {
      std::printf("FAIL: no such GGUF: %s\n", path.c_str());
      ++g_fail;
    } else {
      std::printf("NOTE: no GGUF at %s; random tensors only\n", path.c_str());
    }
  }

  // ---- correctness --------------------------------------------------------
  std::printf("\n--- correctness (L2 rel <= 1e-3 vs CPU) ---\n");
  {
    const auto wq = gen_q8(1024, 256, 1u);
    test_q8("random", wq.data(), 1024, 256);
    const auto wm = gen_mxfp4(1024, 256, 2u);
    test_mxfp4("random", wm.data(), 1024, 256);

    // n_out < 1024: the vendored adaptive Split-K path (and its MXFP4 branch).
    const auto wq_small = gen_q8(768, 4096, 3u);
    test_q8("random split-k", wq_small.data(), 768, 4096);
    const auto wm_small = gen_mxfp4(768, 4096, 4u);
    test_mxfp4("random split-k", wm_small.data(), 768, 4096);

    if (rt.q8_attn_q != nullptr) {
      test_q8("gguf blk.10.attn_q", rt.q8_attn_q, 3072, 3072);
    }
    if (rt.up_exps != nullptr) {
      const uint8_t* e3 = rt.up_exps + (size_t) 3 * rt.up_expert_bytes;
      test_mxfp4("gguf blk.10.ffn_up_exps e3", e3, rt.up_nout, rt.up_nin);
    }
    if (rt.down_exps != nullptr) {
      const uint8_t* e5 = rt.down_exps + (size_t) 5 * rt.down_expert_bytes;
      test_mxfp4("gguf blk.10.ffn_down_exps e5", e5, rt.down_nout,
                 rt.down_nin);
    }
  }

  // ---- benches (GPU 0) ----------------------------------------------------
  cudaStream_t stream = nullptr;
  CK(cudaStreamCreate(&stream));

  {
    // (a) Q8_0 3072 x 3072, real weights when the GGUF is there.
    const int n_out = 3072, n_in = 3072;
    std::vector<uint8_t> w_host;
    const uint8_t* wh = nullptr;
    size_t wb = 0;
    if (rt.q8_attn_q != nullptr) {
      wh = rt.q8_attn_q;
      wb = rt.q8_attn_q_bytes;
    } else {
      w_host = gen_q8(n_out, n_in, 10u);
      wh = w_host.data();
      wb = w_host.size();
    }
    const std::vector<float> x = gen_x(n_in, 13u);
    Buf dw(wb), dx((size_t) n_in * 4), dy((size_t) n_out * 4);
    Buf dxq((size_t) (n_in / 32) * sizeof(fnx::q8_1_block)), dy_ours((size_t) n_out * 4);
    Buf dxq1cat((size_t) (n_in / 32) * sizeof(OnecatQ81)), dhalf((size_t) n_out * 2);
    Buf dpart((size_t) n_out * 8 * 4);
    up(dw, wh, wb);
    up(dx, x.data(), x.size() * 4);
    fnx::q8_1_quantize((const float*) dx.p, (fnx::q8_1_block*) dxq.p, n_in,
                       stream);
    fnx_q8_to_onecat((const fnx::q8_1_block*) dxq.p, (OnecatQ81*) dxq1cat.p,
                     n_in, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<BenchCase> cs;
    cs.push_back({"1Cat gemv only (prepacked Q8_1)", [&] {
                    onecat_gemv_only(ONECAT_GGML_Q8_0, dw.p,
                                     (const OnecatQ81*) dxq1cat.p,
                                     (__half*) dhalf.p, dpart.p, (size_t) n_out * 8 * 4,
                                     n_out, n_in, stream);
                  }, (double) wb});
    cs.push_back({"1Cat API q8 (quant inside)", [&] {
                    const cudaError_t st = one_cat_gemv_q8(
                        dw.p, (const float*) dx.p, (float*) dy.p, n_out, n_in,
                        stream);
                    if (st != cudaSuccess) ++g_fail;
                  }, (double) wb});
    cs.push_back({"fnx q8: quant + dp4a matvec", [&] {
                    fnx::q8_1_quantize((const float*) dx.p,
                                       (fnx::q8_1_block*) dxq.p, n_in, stream);
                    fnx::q8_0_matvec_dp4a((const fnx::q8_0_block*) dw.p,
                                          (fnx::q8_1_block*) dxq.p,
                                          (float*) dy_ours.p, n_out, n_in,
                                          stream);
                  }, (double) wb});
    cs.push_back({"fnx q8: dp4a matvec only", [&] {
                    fnx::q8_0_matvec_dp4a((const fnx::q8_0_block*) dw.p,
                                          (fnx::q8_1_block*) dxq.p,
                                          (float*) dy_ours.p, n_out, n_in,
                                          stream);
                  }, (double) wb});
    auto r = bench_section("(a) Q8_0 3072x3072, M=1", cs, 5, 20);
    print_ratio("Q8 3072x3072 gemv only", r[0], r[2]);
    print_ratio("Q8 3072x3072 API", r[1], r[2]);
    CK(cudaStreamSynchronize(stream));
  }

  {
    // (c) Q8_0 3072 x 12288 (no real tensor at this shape).
    const int n_out = 3072, n_in = 12288;
    const auto w_host = gen_q8(n_out, n_in, 20u);
    const std::vector<float> x = gen_x(n_in, 23u);
    const size_t wb = w_host.size();
    Buf dw(wb), dx((size_t) n_in * 4), dy((size_t) n_out * 4);
    Buf dxq((size_t) (n_in / 32) * sizeof(fnx::q8_1_block)), dy_ours((size_t) n_out * 4);
    Buf dxq1cat((size_t) (n_in / 32) * sizeof(OnecatQ81)), dhalf((size_t) n_out * 2);
    Buf dpart((size_t) n_out * 8 * 4);
    up(dw, w_host.data(), wb);
    up(dx, x.data(), x.size() * 4);
    fnx::q8_1_quantize((const float*) dx.p, (fnx::q8_1_block*) dxq.p, n_in, stream);
    fnx_q8_to_onecat((const fnx::q8_1_block*) dxq.p, (OnecatQ81*) dxq1cat.p,
                     n_in, stream);

    std::vector<BenchCase> cs;
    cs.push_back({"1Cat gemv only (prepacked Q8_1)", [&] {
                    onecat_gemv_only(ONECAT_GGML_Q8_0, dw.p,
                                     (const OnecatQ81*) dxq1cat.p,
                                     (__half*) dhalf.p, dpart.p, (size_t) n_out * 8 * 4,
                                     n_out, n_in, stream);
                  }, (double) wb});
    cs.push_back({"1Cat API q8 (quant inside)", [&] {
                    const cudaError_t st = one_cat_gemv_q8(
                        dw.p, (const float*) dx.p, (float*) dy.p, n_out, n_in,
                        stream);
                    if (st != cudaSuccess) ++g_fail;
                  }, (double) wb});
    cs.push_back({"fnx q8: quant + dp4a matvec", [&] {
                    fnx::q8_1_quantize((const float*) dx.p,
                                       (fnx::q8_1_block*) dxq.p, n_in, stream);
                    fnx::q8_0_matvec_dp4a((const fnx::q8_0_block*) dw.p,
                                          (fnx::q8_1_block*) dxq.p,
                                          (float*) dy_ours.p, n_out, n_in,
                                          stream);
                  }, (double) wb});
    auto r = bench_section("(c) Q8_0 3072x12288, M=1", cs, 4, 10);
    print_ratio("Q8 3072x12288 gemv only", r[0], r[2]);
    print_ratio("Q8 3072x12288 API", r[1], r[2]);
    CK(cudaStreamSynchronize(stream));
  }

  {
    // (b) MXFP4 3072 x 4096, 10 experts (random: no real tensor at this shape).
    const int n_out = 3072, n_in = 4096, experts = 10;
    const auto w_host = gen_mxfp4(n_out, n_in, 30u);
    const size_t one = w_host.size();
    const std::vector<float> x = gen_x(n_in, 33u);
    Buf dw(one * experts), dx((size_t) n_in * 4), dy((size_t) n_out * 4),
        dy_ours((size_t) n_out * 4);
    Buf dxq((size_t) (n_in / 32) * sizeof(fnx::q8_1_block));
    Buf dxq1cat((size_t) (n_in / 32) * sizeof(OnecatQ81)), dhalf((size_t) n_out * 2);
    Buf dpart((size_t) n_out * 8 * 4);
    for (int e = 0; e < experts; ++e)
      CK(cudaMemcpyAsync((uint8_t*) dw.p + (size_t) e * one, w_host.data(), one,
                         cudaMemcpyHostToDevice, stream));
    up(dx, x.data(), x.size() * 4);
    fnx::q8_1_quantize((const float*) dx.p, (fnx::q8_1_block*) dxq.p, n_in,
                       stream);
    fnx_q8_to_onecat((const fnx::q8_1_block*) dxq.p, (OnecatQ81*) dxq1cat.p,
                     n_in, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<BenchCase> cs;
    cs.push_back({"1Cat gemv only x10 (prepacked)", [&] {
                    for (int e = 0; e < experts; ++e)
                      onecat_gemv_only(
                          ONECAT_GGML_MXFP4,
                          (const uint8_t*) dw.p + (size_t) e * one,
                          (const OnecatQ81*) dxq1cat.p, (__half*) dhalf.p,
                          dpart.p, (size_t) n_out * 8 * 4, n_out, n_in, stream);
                  }, (double) one * experts});
    cs.push_back({"1Cat API mxfp4 x10", [&] {
                    for (int e = 0; e < experts; ++e) {
                      const cudaError_t st = one_cat_gemv_mxfp4(
                          (const uint8_t*) dw.p + (size_t) e * one,
                          (const float*) dx.p, (float*) dy.p, n_out, n_in,
                          stream);
                      if (st != cudaSuccess) ++g_fail;
                    }
                  }, (double) one * experts});
    cs.push_back({"fnx mxfp4 half2 x10", [&] {
                    for (int e = 0; e < experts; ++e) {
                      fnx::mxfp4_matvec_half2(
                          (const fnx::mxfp4_block*) ((const uint8_t*) dw.p +
                                                     (size_t) e * one),
                          (const float*) dx.p, (float*) dy_ours.p, n_out, n_in,
                          stream);
                    }
                  }, (double) one * experts});
    auto r = bench_section("(b) MXFP4 3072x4096, 10 experts, M=1", cs, 4, 10);
    print_ratio("MXFP4 3072x4096 gemv only", r[0], r[2]);
    print_ratio("MXFP4 3072x4096 API", r[1], r[2]);
    CK(cudaStreamSynchronize(stream));
  }

  {
    // (b') MXFP4 4096 x 768, 10 experts: real blk.10.ffn_up_exps when present.
    const int n_out = 4096, n_in = 768, experts = 10;
    std::vector<uint8_t> w_host;
    const uint8_t* wh = nullptr;
    size_t one = 0;
    if (rt.up_exps != nullptr && rt.up_nout == n_out && rt.up_nin == n_in &&
        rt.up_experts >= experts) {
      wh = rt.up_exps;
      one = rt.up_expert_bytes;
    } else {
      w_host = gen_mxfp4(n_out, n_in, 31u);
      wh = w_host.data();
      one = w_host.size();
    }
    const std::vector<float> x = gen_x(n_in, 34u);
    Buf dw(one * experts), dx((size_t) n_in * 4), dy((size_t) n_out * 4),
        dy_ours((size_t) n_out * 4);
    Buf dxq((size_t) (n_in / 32) * sizeof(fnx::q8_1_block));
    Buf dxq1cat((size_t) (n_in / 32) * sizeof(OnecatQ81)), dhalf((size_t) n_out * 2);
    Buf dpart((size_t) n_out * 8 * 4);
    for (int e = 0; e < experts; ++e)
      CK(cudaMemcpyAsync((uint8_t*) dw.p + (size_t) e * one,
                         wh + (size_t) e * one, one, cudaMemcpyHostToDevice,
                         stream));
    up(dx, x.data(), x.size() * 4);
    fnx::q8_1_quantize((const float*) dx.p, (fnx::q8_1_block*) dxq.p, n_in,
                       stream);
    fnx_q8_to_onecat((const fnx::q8_1_block*) dxq.p, (OnecatQ81*) dxq1cat.p,
                     n_in, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<BenchCase> cs;
    cs.push_back({"1Cat gemv only x10 (prepacked)", [&] {
                    for (int e = 0; e < experts; ++e)
                      onecat_gemv_only(
                          ONECAT_GGML_MXFP4,
                          (const uint8_t*) dw.p + (size_t) e * one,
                          (const OnecatQ81*) dxq1cat.p, (__half*) dhalf.p,
                          dpart.p, (size_t) n_out * 8 * 4, n_out, n_in, stream);
                  }, (double) one * experts});
    cs.push_back({"1Cat API mxfp4 x10", [&] {
                    for (int e = 0; e < experts; ++e) {
                      const cudaError_t st = one_cat_gemv_mxfp4(
                          (const uint8_t*) dw.p + (size_t) e * one,
                          (const float*) dx.p, (float*) dy.p, n_out, n_in,
                          stream);
                      if (st != cudaSuccess) ++g_fail;
                    }
                  }, (double) one * experts});
    cs.push_back({"fnx mxfp4 half2 x10", [&] {
                    for (int e = 0; e < experts; ++e) {
                      fnx::mxfp4_matvec_half2(
                          (const fnx::mxfp4_block*) ((const uint8_t*) dw.p +
                                                     (size_t) e * one),
                          (const float*) dx.p, (float*) dy_ours.p, n_out, n_in,
                          stream);
                    }
                  }, (double) one * experts});
    auto r = bench_section("(b') MXFP4 4096x768, 10 experts, M=1", cs, 4, 10);
    print_ratio("MXFP4 4096x768 gemv only", r[0], r[2]);
    print_ratio("MXFP4 4096x768 API", r[1], r[2]);
    CK(cudaStreamSynchronize(stream));
  }

  CK(cudaStreamDestroy(stream));
  std::printf("\n");
  if (g_fail == 0) {
    std::printf("PASS: all checks\n");
    return 0;
  }
  std::printf("FAIL: %d checks\n", g_fail);
  return 1;
}
