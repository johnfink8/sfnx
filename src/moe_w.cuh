// The routed experts' matrices and the prompt path's jobs, shared by kernels.cu (moe.cuh) and moe_mma.cu.
struct MoeW {
    const char* wa;      // the experts' matrices, expert stride sa
    size_t sa;
    size_t row_a;        // row bytes
    int nrows, ncols;
    const char* const* ep;   // or each expert's matrix (VRAM or mapped host memory): DW::ep
    // ragged MXFP4 experts: per-expert local width in 32-value blocks. kind 1 is an up matrix
    // (rows = blocks*32); kind 2 is a down matrix (cols = blocks*32, row bytes = blocks*17).
    const int* e_blocks = nullptr;
    int ragged_kind = 0;
    int out_stride = 0;  // output row stride; 0 -> nrows
    int x_stride = 0;    // input row stride in halfs; 0 -> ncols
};
__device__ __forceinline__ const char* moe_expert(const MoeW& w, int e) { return w.ep ? w.ep[e] : w.wa + (size_t) e * w.sa; }

// The loader's repacked K-quant down matrices (gguf.hpp RepackType, model.cpp ks_block), 28 bytes per 32 columns:
//   T_Q5_KS: f32 D, f32 M, u32 qh (bit l: value l's bit 4), qs[16] (byte l: value l low nibble, value l + 16 high);
//            value = D q - M
//   T_Q6_KS: f16 d, int8 sc[2] (values 0..15, 16..31), ql[16] (as Q5_KS's qs), u32 qh[2] (word h, byte b, bits
//            2w..2w+1: bits 4..5 of value 16 h + 4 w + b); value = d sc (q - 32)
constexpr ggml_type QT_Q5_KS = (ggml_type) T_Q5_KS, QT_Q6_KS = (ggml_type) T_Q6_KS;
static_assert(GGML_TYPE_COUNT <= (int) T_Q5_KS, "ggml's types reach the repacked layouts' numbers");
template <ggml_type type> constexpr bool is_ks() { return type == QT_Q5_KS || type == QT_Q6_KS; }

// bit k of the low 4 bits of t to bit 4 of byte k
__device__ __forceinline__ uint32_t ks_spread4(uint32_t t) {
    return ((t & 1u) << 4) | ((t & 2u) << 11) | ((t & 4u) << 18) | ((t & 8u) << 25);
}
// the quants of int w (0..3) of a block: values 4w..4w+3 (lo) and 16+4w..16+4w+3 (hi), one per byte
__device__ __forceinline__ void ks_q5(const uint32_t* b, int w, uint32_t& lo, uint32_t& hi) {
    const uint32_t q = b[3 + w], qh = b[2];
    lo = (q & 0x0F0F0F0Fu) | ks_spread4(qh >> (4 * w));
    hi = ((q >> 4) & 0x0F0F0F0Fu) | ks_spread4(qh >> (16 + 4 * w));
}
__device__ __forceinline__ void ks_q6(const uint32_t* b, int w, uint32_t& lo, uint32_t& hi) {
    const uint32_t q = b[1 + w];
    lo = (q & 0x0F0F0F0Fu) | (((b[5] >> (2 * w)) & 0x03030303u) << 4);
    hi = ((q >> 4) & 0x0F0F0F0Fu) | (((b[6] >> (2 * w)) & 0x03030303u) << 4);
}

// a BigJob in shared memory (thread 0 can't copy 520 bytes alone without stalling the block)
__device__ __forceinline__ void load_bigjob(BigJob& jb, const BigJob* src) {
    for (int k = threadIdx.x; k < (int) (sizeof(BigJob) / 4); k += blockDim.x)
        reinterpret_cast<int*>(&jb)[k] = reinterpret_cast<const int*>(src)[k];
    __syncthreads();
}
