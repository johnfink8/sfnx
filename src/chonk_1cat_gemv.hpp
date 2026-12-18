// 1CatRT's SM70 GGUF __dp4a GEMV behind a small M=1 API (Apache-2.0; see
// src/third_party/1cat/). Used for decode matvecs: one activation vector,
// quantized to Q8_1 inside the call, one output row set.
//
// Weight layouts are the native ggml blocks, row-major, n_in values per row:
//   q8:    block_q8_0  (34 B: half d, 32 int8)    -- what a T_Q8_0 GGUF holds
//   mxfp4: block_mxfp4 (17 B: e8m0 e, 16 nibbles) -- what a T_MXFP4 GGUF holds
//
// All buffers are device pointers on the current CUDA device. The stream must
// belong to that device (it may be nullptr for the default stream). `w` needs
// 4 readable bytes past its end for MXFP4 (the decoder reads its code window
// through aligned 32-bit loads; see gguf_mxfp4.cuh).
//
// The vendored kernel accumulates in FP32 but stores each result as FP16
// (its native output), which this wrapper widens to float: expect ~2e-4
// relative error from that rounding, on top of the activation quantization.
//
// Scratch (Q8_1 activation, half result, Split-K partials) is owned by the
// implementation and cached per host thread; calls from one thread are
// stream-ordered, as usual. Returns the CUDA error of the launch, or
// cudaSuccess. Bad dimensions (n_in not a multiple of 32) are
// cudaErrorInvalidValue, an unsupported type/shape cudaErrorNotSupported.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// y[n_out] = W_q8[n_out, n_in] * x[n_in]
cudaError_t one_cat_gemv_q8(const void* w, const float* x, float* y,
                            int n_out, int n_in, cudaStream_t stream);

// y[n_out] = W_mxfp4[n_out, n_in] * x[n_in]
cudaError_t one_cat_gemv_mxfp4(const void* w, const float* x, float* y,
                               int n_out, int n_in, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
