// 1CatRT SM70 GGUF __dp4a GEMV (src/third_party/1cat/, Apache-2.0) behind
// chonk's M=1 API, plus the 1CatRT runtime symbols the vendored kernel
// references. See chonk_1cat_gemv.hpp for the contract.
//
// The activation stays inside the call: x is quantized to 1Cat's 36-byte Q8_1
// block (half2(d, sum) + int8[32], one warp per 32 values), then
// onecat_gemm_gguf runs the M=1 path with a pre-quantized input, then the
// kernel's FP16 result is widened to the caller's float vector. Scratch is a
// per-thread, per-device buffer that grows on demand.

#include "chonk_1cat_gemv.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "third_party/1cat/kernels/gemm/gguf_codebooks.cuh"
#include "third_party/1cat/runtime/internal.hpp"

namespace {

using onecat::sm70::gguf::BlockQ8_1;

thread_local char g_last_error[512] = {0};

// ---- activation quantizer: FP32 -> 1Cat Q8_1 (one warp per 32 values) ------
// Same math as the vendored quantize_one_group_q8_1: d = amax / 127,
// q = round(x / d) clamped to [-127, 127]; ds = half2(d, sum(x)).
__global__ __launch_bounds__(256) void one_cat_quantize_q8_1_kernel(
    const float* __restrict__ x, BlockQ8_1* __restrict__ y, int groups) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int stride = gridDim.x * warps;
  for (int g = blockIdx.x * warps + warp; g < groups; g += stride) {
    const float v = x[(size_t) g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (amax > 0.0f) ? __float2int_rn(v * inv) : 0;
    q = max(-127, min(127, q));
    y[g].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) y[g].ds = __floats2half2_rn(d, sum);
  }
}

__global__ __launch_bounds__(256) void one_cat_half_to_float_kernel(
    const __half* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

// ---- per-thread scratch ----------------------------------------------------
struct Scratch {
  int dev = -1;
  void* p = nullptr;
  size_t bytes = 0;
};

thread_local Scratch g_scratch;

size_t round_up(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

cudaError_t ensure_scratch(int dev, size_t bytes, void** out) {
  if (g_scratch.dev == dev && g_scratch.bytes >= bytes) {
    *out = g_scratch.p;
    return cudaSuccess;
  }
  if (g_scratch.p != nullptr) {
    int cur = dev;
    cudaGetDevice(&cur);
    if (g_scratch.dev != cur) cudaSetDevice(g_scratch.dev);
    cudaFree(g_scratch.p);
    if (g_scratch.dev != cur) cudaSetDevice(cur);
    g_scratch = Scratch{};
  }
  void* p = nullptr;
  const cudaError_t err = cudaMalloc(&p, bytes);
  if (err != cudaSuccess) return err;
  g_scratch.dev = dev;
  g_scratch.p = p;
  g_scratch.bytes = bytes;
  *out = p;
  return cudaSuccess;
}

cudaError_t map_status(OnecatStatus st) {
  switch (st) {
    case ONECAT_OK:
      return cudaSuccess;
    case ONECAT_ERR_INVALID_ARG:
      return cudaErrorInvalidValue;
    case ONECAT_ERR_OOM:
      return cudaErrorMemoryAllocation;
    case ONECAT_ERR_UNSUPPORTED:
    case ONECAT_ERR_FALLBACK_FORBIDDEN:
      return cudaErrorNotSupported;
    default:
      return cudaErrorLaunchFailure;
  }
}

cudaError_t gemv(OnecatGgmlType type, const void* w, const float* x, float* y,
                 int n_out, int n_in, cudaStream_t stream) {
  if (w == nullptr || x == nullptr || y == nullptr || n_out <= 0 || n_in <= 0)
    return cudaErrorInvalidValue;
  if ((n_in % 32) != 0) return cudaErrorInvalidValue;

  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;

  // Q8_1 activation | FP16 result | Split-K partials (<= 8 whole columns).
  const int groups = n_in / 32;
  const size_t q8_bytes = round_up((size_t) groups * sizeof(BlockQ8_1), 256u);
  const size_t half_bytes = round_up((size_t) n_out * sizeof(__half), 256u);
  const size_t part_bytes = round_up((size_t) n_out * 8u * sizeof(float), 256u);
  void* base = nullptr;
  err = ensure_scratch(dev, q8_bytes + half_bytes + part_bytes, &base);
  if (err != cudaSuccess) return err;

  auto* xq = static_cast<BlockQ8_1*>(base);
  auto* y_fp16 = reinterpret_cast<__half*>(static_cast<uint8_t*>(base) + q8_bytes);
  auto* partials = reinterpret_cast<float*>(static_cast<uint8_t*>(base) +
                                            q8_bytes + half_bytes);

  constexpr int kWarpsPerCta = 8;
  const int q_blocks = (groups + kWarpsPerCta - 1) / kWarpsPerCta;
  one_cat_quantize_q8_1_kernel<<<q_blocks, kWarpsPerCta * 32, 0, stream>>>(
      x, xq, groups);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  OnecatGemmGgufDesc desc{};
  desc.input = xq;
  desc.weight = w;
  desc.bias = nullptr;
  desc.output = y_fp16;
  desc.workspace = partials;
  desc.workspace_bytes = part_bytes;
  desc.m = 1;
  desc.n = n_out;
  desc.k = n_in;
  desc.ggml_type = type;
  desc.input_is_q8_1 = true;
  desc.fuse_silu_mul = false;

  // The vendored runtime shims below ignore the session; the stream carries
  // the device.
  OnecatStreamImpl stream_impl;
  stream_impl.stream = stream;
  stream_impl.device_id = dev;
  stream_impl.owned = false;
  const OnecatStatus st = onecat_gemm_gguf(
      reinterpret_cast<OnecatSession>(static_cast<uintptr_t>(1)), &desc,
      &stream_impl);
  if (st != ONECAT_OK) return map_status(st);

  const int threads = 256;
  one_cat_half_to_float_kernel<<<(n_out + threads - 1) / threads, threads, 0,
                                 stream>>>(y_fp16, y, n_out);
  return cudaGetLastError();
}

}  // namespace

// ============================================================================
// Public API
// ============================================================================

extern "C" cudaError_t one_cat_gemv_q8(const void* w, const float* x, float* y,
                                       int n_out, int n_in,
                                       cudaStream_t stream) {
  return gemv(ONECAT_GGML_Q8_0, w, x, y, n_out, n_in, stream);
}

extern "C" cudaError_t one_cat_gemv_mxfp4(const void* w, const float* x,
                                          float* y, int n_out, int n_in,
                                          cudaStream_t stream) {
  return gemv(ONECAT_GGML_MXFP4, w, x, y, n_out, n_in, stream);
}

// ============================================================================
// 1CatRT runtime shims (the vendored kernel calls these instead of the full
// 1CatRT runtime; no 1CatRT source is modified for them)
// ============================================================================

namespace onecat {
namespace detail {

void set_last_error(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_last_error, sizeof g_last_error, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "[1cat] %s\n", g_last_error);
}

OnecatStatus check_cuda(cudaError_t err, const char* what, int) {
  if (err == cudaSuccess) return ONECAT_OK;
  set_last_error("CUDA error in %s: %s", what, cudaGetErrorString(err));
  return ONECAT_ERR_CUDA;
}

OnecatStatus check_cublas(cublasStatus_t st, const char* what, int) {
  if (st == CUBLAS_STATUS_SUCCESS) return ONECAT_OK;
  set_last_error("cuBLAS error in %s: %d", what, static_cast<int>(st));
  return ONECAT_ERR_CUDA;
}

cudaStream_t unwrap_stream(OnecatStream s) { return s ? s->stream : nullptr; }
int unwrap_stream_device(OnecatStream s) { return s ? s->device_id : -1; }
int unwrap_device(OnecatSession) { return -1; }
cublasHandle_t unwrap_cublas(OnecatSession) { return nullptr; }
cublasLtHandle_t unwrap_cublaslt(OnecatSession) { return nullptr; }
void* unwrap_cublas_ws(OnecatSession, size_t* out_bytes) {
  if (out_bytes) *out_bytes = 0;
  return nullptr;
}
void unwrap_fp16_tiny_n_scratch(OnecatSession, float**, unsigned int**) {}

}  // namespace detail
}  // namespace onecat

// Only the M > 16 prefill path calls this, which this integration never
// enters (all calls are M = 1).
extern "C" OnecatStatus onecat_gemm_fp16(OnecatSession,
                                         const OnecatGemmFp16Desc*,
                                         OnecatStream) {
  onecat::detail::set_last_error("onecat_gemm_fp16 stub: M>16 path unused");
  return ONECAT_ERR_UNSUPPORTED;
}
