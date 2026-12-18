// The MoE experts' MXFP4 weights repacked into a code plane and a scale plane, at load time, in place.
//
// Technique from drcain1/ninfer-volta (Apache-2.0, https://github.com/drcain1/ninfer-volta):
// src/ops/linear/kernels/volta/q8_qpn.cuh's prepacked operands (a code plane of 16-byte slices and a
// separate scale plane, so the hot kernels read them with 128-bit coalesced loads) and
// src/ops/linear/kernels/volta/fused.cu's prepack_q8_codes_kernel / prepack_q8_scales_kernel, which
// rewrite a quantized matrix into that layout through a bounded scratch buffer while the model
// loads. chonk's arena is filled by the loader (src/chonk_load.cu) while the host stages it, so the
// same rewrite runs on the host as the bytes are copied and needs no scratch at all.
//
// Why: ggml's block_mxfp4 is 17 bytes with 1-byte alignment, so no block is 16-byte aligned and a
// struct copy is 17 LDG.E.U8. chonk_moe_fused.cuh's moe_load_block already avoids the struct copy
// (five aligned 32-bit loads and four PRMT byte gathers per block), but that is still five memory
// instructions to feed 16 code bytes and a scale. This layout splits one expert's weights, the same
// 17 bytes a block, into
//
//   codes  : rows * nb code groups, 16 bytes a block at (row * nb + kb) * 16  -> one LDG.E.128
//   scales : rows * nb E8M0 bytes at (row * nb + kb)                          -> one LDG.E.U8, and a
//                                                                                warp's 32 are one
//                                                                                sector
//
// so a block costs two memory instructions and no PRMT, and a warp reads 512 contiguous code bytes
// plus 32 contiguous scale bytes. The 17 bytes a block are unchanged, so an expert and a slice are
// the same size as before: the repack is in place, byte for byte, and the loader's arena accounting
// does not move. The nibble bytes are copied verbatim, so a packed expert decodes to the same 32
// values a block as the ggml one, in moe_codes16's order.
//
// The granularity is one expert's slice (rows = the card's row range, nb = values a row / 32), which
// is what makes every code group 16-byte aligned whatever nb is: a row's codes start at
// (row * nb) * 16 from the expert's base, and the expert's base is the slice's 32-byte-aligned start
// plus an expert stride of rows * nb * 17 bytes (a multiple of 16 for every split of this model's
// shapes, where rows is a multiple of 32). So both routed matrices take the single LDG.E.128,
// including ffn_up_exps whose 768-value rows are only 24 blocks. The scale plane is behind the code
// plane at rows * nb * 16, which is what a reader needs rows and nb for.
//
// The readers are chonk_moe_fused.cuh's moe_load_block_p / moe_row_packed_p (moe_fused_packed), which
// take the expert's base, nb and its row count; ggml's 17-byte path stays the default.

#pragma once

#include <cstdint>
#include <cstring>

namespace fnx {

constexpr int MOE_PACK_CODE_BYTES = 16;  // code bytes a block; the scale lives in the scale plane
constexpr int MOE_PACK_BLOCK_BYTES = 17; // sizeof(mxfp4_block): a block's codes and its scale

// fnx's own tag for an LX slice held in this layout, never a GGUF type (ggml's MXFP4 is 39, Q8_0 is
// 8): a Lin whose w points into a packed arena carries it so the dispatchers route to the packed
// readers. It follows T_Q8_PACK (chonk_q8_pack.cuh's 0x1008) out of the GGUF type range.
constexpr uint32_t T_MXFP4_PACK = 0x1009u;

// Whether an expert of `rows` rows of `nb` blocks can hold the layout: the code plane's first group
// sits at the expert's base, so that stride (rows * nb * 17 bytes) must be a multiple of 16. Every
// split of this model's routed experts (rows a multiple of 32, nb of 8) passes.
inline bool moe_pack_ok(int nb, int rows) {
    return nb > 0 && rows > 0 && ((int64_t) nb * (int64_t) rows % 16) == 0;
}

// Bytes of one expert: 16 per block of codes, then one scale a block.
inline size_t moe_pack_expert_bytes(int nb, int rows) {
    return (size_t) nb * (size_t) rows * (size_t) MOE_PACK_BLOCK_BYTES;
}

// One row of nb ggml blocks: their 16 code bytes into dst (16 a block, ascending) and their scale bytes
// into sc (one a block). The loader's staging team and moe_pack_expert_host both run this, so there is
// one copy of the transform.
inline void moe_pack_row_host(uint8_t *dst, uint8_t *sc, const uint8_t *src, int nb) {
    for (int i = 0; i < nb; ++i) {
        std::memcpy(dst + (size_t) i * MOE_PACK_CODE_BYTES, src + (size_t) i * MOE_PACK_BLOCK_BYTES + 1,
                    MOE_PACK_CODE_BYTES);
        sc[i] = src[(size_t) i * MOE_PACK_BLOCK_BYTES];
    }
}

// One expert's `rows` rows of nb blocks repacked in one buffer: every row's 16 * nb code bytes ascending,
// then the expert's rows * nb scale bytes. `src` rows are `pitch` bytes apart (ggml's 17 * nb for a
// row-major tensor, the tensor's own row for a column slice); dst's are packed. 17 * nb * rows bytes each.
inline void moe_pack_expert_host(uint8_t *dst, const uint8_t *src, size_t pitch, int nb, int rows) {
    uint8_t *sc = dst + (size_t) rows * (size_t) nb * MOE_PACK_CODE_BYTES;
    for (int r = 0; r < rows; ++r) {
        moe_pack_row_host(dst + (size_t) r * (size_t) nb * MOE_PACK_CODE_BYTES, sc + (size_t) r * nb,
                          src + (size_t) r * pitch, nb);
    }
}

}  // namespace fnx
