// The hyper-connection read (hc.cuh's sums) for a 16-bit GGUF's matrices, f16 [rows][cols] (Q8S::h), on f32
// activations as llama.cpp's CUDA multiplies an F16 or BF16 matrix (included by kernels.cu). Four launches and no grid
// barrier: the reads it serves are not prod's, so it stays plain beside hc.cuh's tuned Q8_0 form.
//   prep:  block (stream c, row t): R' = R + bo * 2 sigmoid(inj / HC), R <- R' when bo, xs = R' * w_norm, and
//          rs = 1 / sqrt(mean of R'^2 over the stream + eps)
//   down:  a warp per down row r: per stream c the row's dot with xs over the stream's columns, sum = sum_c rs_c dot_c;
//          lo = silu(sum / HC) for r < LR, the inject rows' sum as it is
//   up:    k_gemv_bf16<T, false> of w_up . lo into g (over xs: done with it)
//   mix:   a warp per 32 columns and row: mixed = mean_c xn_c * sigmoid(g), and its q8_1 (and split twin) when asked
// Each row's sums take the same steps whatever T is.
namespace {

constexpr int H16_PREP = 256;

__global__ void __launch_bounds__(H16_PREP) k_hc16_prep(float* R, const float* bo, const float* inj_prev, const float* w_norm, float* xs,
                                                        float* rs, float eps) {
    const int c = blockIdx.x, t = blockIdx.y;
    __shared__ float red[H16_PREP / 32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += H16_PREP) {
        const size_t at = (size_t) t * D + c * N + i;
        float r = R[at];
        if (bo) {
            r = fmaf(bo[(size_t) t * N + i], 2.0f * sigm(inj_prev[t * HC + c] / (float) HC), r);
            R[at] = r;
        }
        xs[at] = r * w_norm[c * N + i];
        ss = fmaf(r, r, ss);
    }
    ss = wsum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.f;
        for (int w = 0; w < H16_PREP / 32; ++w) v += red[w];
        rs[t * HC + c] = rsqrtf(v / (float) N + eps);
    }
}

// rows [0, LR) from w_down; rows LR .. LR + HC - 1 (the inject rows) from w_down too (inj_in_down) or bf16 w_inj
template <int T>
__global__ void __launch_bounds__(256) k_hc16_down(const uint16_t* __restrict__ w_down, const uint16_t* __restrict__ w_inj, bool inj_in_down,
                                                   int nrows, const float* __restrict__ xs, const float* __restrict__ rs, float* lo,
                                                   float* inject) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= nrows) return;
    const bool bf = r >= LR && !inj_in_down;
    const uint4* w8 = reinterpret_cast<const uint4*>(bf ? w_inj + (size_t) (r - LR) * D : w_down + (size_t) r * D);
    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
        for (int k = lane; k < N / 8; k += 32) {
            const int col = c * N + k * 8;
            const uint4 u = __ldg(w8 + col / 8);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&u);
            float w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = bf ? __uint_as_float((unsigned) h[j] << 16) : __half2float(__ushort_as_half(h[j]));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 a = *reinterpret_cast<const float4*>(xs + (size_t) t * D + col);
                const float4 b = *reinterpret_cast<const float4*>(xs + (size_t) t * D + col + 4);
                acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = fmaf(rs[t * HC + c], wsum(acc[t]), sum[t]);
    }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (r < LR) lo[(size_t) t * LR + r] = silu_(sum[t] / (float) HC);
            else inject[t * HC + (r - LR)] = sum[t];
        }
}

__global__ void k_hc16_mix(const float* __restrict__ R, const float* __restrict__ w_norm, const float* __restrict__ rs,
                           const float* __restrict__ g, float* mixed, block_q8_1* q8, int8_t* tq, float* td) {
    const int b = blockIdx.x, t = blockIdx.y, lane = threadIdx.x, n = b * 32 + lane;
    float gs[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const size_t at = (size_t) t * D + c * N + n;
        gs[c] = sigm(g[at]) * (R[at] * w_norm[c * N + n] * rs[t * HC + c]);
    }
    static_assert(HC == 4, "the mean below sums four streams as hc.cuh's does");
    const float sum = (gs[0] + gs[1] + gs[2] + gs[3]) / (float) HC;
    mixed[(size_t) t * N + n] = sum;
    if (!q8) return;
    const float amax = wmax(fabsf(sum)), sm = wsum(sum);
    const float dq = amax / 127.0f;
    block_q8_1& yq = q8[(size_t) t * (N / 32) + b];
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(sum / dq);
    yq.qs[lane] = qv;
    if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
    if (tq) {
        tq[(size_t) t * N + b * 32 + lane] = qv;
        if (lane == 0) td[(size_t) t * (N / 32) + b] = __half2float(__float2half(dq));
    }
}

}  // namespace
