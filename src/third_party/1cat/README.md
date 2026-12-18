# 1CatRT SM70 GGUF GEMV (vendored)

Source of 1CatRT's (`1Cat-vLLM 2.1.0`) SM70 native GGUF `__dp4a` M=1 GEMV, used
by sfnx-chonk's forward for decode matvecs. Apache-2.0; `LICENSE` and `NOTICE`
are the upstream files verbatim (the NOTICE also carries the MIT terms for the
ggml/llama.cpp lookup tables embedded in `kernels/gemm/gguf_codebooks.cuh`).

Files copied from `csrc/sm70/` upstream:

- `kernels/gemm/gguf_dp4a_decode.cu` — kernels, dispatch, public C ABI
- `kernels/gemm/gguf_blocks_q.cuh`, `gguf_blocks_iq.cuh`, `gguf_codebooks.cuh`
- `kernels/common/sm70_common.cuh`
- `include/onecat/*.h` (all headers `ops.h` pulls in), `runtime/internal.hpp`

## Modifications to the vendored sources

1. `kernels/gemm/gguf_dp4a_decode.cu`
   - includes `gguf_mxfp4.cuh` after the Q/IQ block headers;
   - `dot_group_m1_smem_direct()` has an `ONECAT_GGML_MXFP4` branch. Without it
     the adaptive Split-K M=1 path (`n_out < 1024`, e.g. the 768-row routed
     down-projection) would silently apply the IQ4_XS decoder to MXFP4 bytes;
   - the `ONECAT_DISPATCH_GGML_TYPE` switch has an `ONECAT_GGML_MXFP4` case.

2. `include/onecat/types.h` — `ONECAT_GGML_MXFP4_BENCH` (a benchmark-only
   extension) is renamed `ONECAT_GGML_MXFP4`; value 39 is ggml's type id.

3. `kernels/gemm/gguf_codebooks.cuh` — the MXFP4 cases in
   `ggml_type_block_elems` / `ggml_type_block_bytes` lose their bench-only
   comments; the format is now a normal member of the type table.

4. `kernels/gemm/gguf_mxfp4.cuh` — new file, not upstream: `GgufFormat<MXFP4>`
   with a pure-register 4-bit lookup (same integer dot as the IQ4_NL decoder)
   and a warp dequantizer, plus the 4-byte over-read of the aligned code
   window documented in its header (weight buffers need a small pad).

## Shims

The runtime symbols these kernels reference (`onecat::detail::*`,
`onecat_gemm_fp16`) are implemented in `src/chonk_1cat_gemv.cu`, not here. The
only public entry points used are `onecat_gemm_gguf` (M=1 with a pre-quantized
Q8_1 activation) and the kernels' own type dispatch.

## License

Apache-2.0. Changes are marked `sfnx-chonk` in comments; they are licensed
under the same terms as the rest of this repository.
