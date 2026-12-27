// The sampler's candidates (included by kernels.cu): per verify row, this card's slice of the head's logits with the
// row's penalties applied (llama.cpp's penalties stage, as Strata applies it: repeat multiplies a non-positive logit
// and divides a positive one, then frequency x count and presence once), then its TOPK_N highest, ordered by logit
// (descending) and token id (ascending) on ties. The vocabulary is split over TOPK_BLOCKS blocks a row, each finding
// its slice's TOPK_N highest (a radix select of the TOPK_N-th highest key, then everything at or above it sorted),
// and a second kernel merging the blocks' candidates into the row's. More than TOPK_CAP at or above a slice's
// threshold (a tie at the threshold that wide: a slice of equal logits) takes a second pass that picks the same
// TOPK_N, so the result never depends on how many tie. A NaN or inf among the logits sets err bit 16.
namespace {

constexpr int TOPK_THREADS = 1024, TOPK_CAP = 256;

__device__ __forceinline__ unsigned tk_key(float v) {   // order-preserving: a larger float, a larger key, in 32 bits
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// one block per (row, slice): this slice's penalties, then its TOPK_N highest into part_v / part_i for the merge
__global__ void __launch_bounds__(TOPK_THREADS) k_topk_parts(float* __restrict__ logits, int n, int v0, int blocks,
                                                             const int* __restrict__ pen_tok, const int* __restrict__ pen_cnt,
                                                             const int* __restrict__ pen_n, int pen_stride,
                                                             const float* __restrict__ pen_par, float* __restrict__ part_v,
                                                             int* __restrict__ part_i, unsigned* err) {
    const int row = blockIdx.y, part = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    float* L = logits + (size_t) row * n;
    const int lo = (int) ((long long) n * part / blocks);
    const int len = (int) ((long long) n * (part + 1) / blocks) - lo;
    float* S = L + lo;   // this slice, token ids v0 + lo .. v0 + lo + len - 1
    // a NaN or inf among the head's logits (before the penalties, which a request sets): err bit 16
    bool bad = false;
    for (int j = tid; j < len; j += TOPK_THREADS) bad = bad || !isfinite(S[j]);
    if (bad) atomicOr(err, 16u);
    __syncthreads();   // every logit checked before any penalty changes one
    if (pen_n != nullptr) {
        const float repeat = pen_par[row * 3], freq = pen_par[row * 3 + 1], present = pen_par[row * 3 + 2];
        for (int i = tid; i < pen_n[row]; i += TOPK_THREADS) {
            const int tok = pen_tok[row * pen_stride + i] - v0 - lo, cnt = pen_cnt[row * pen_stride + i];
            if (tok < 0 || tok >= len || cnt <= 0) continue;
            float l = S[tok];
            l = l <= 0.f ? l * repeat : l / repeat;
            S[tok] = l - (float) cnt * freq - present;
        }
        __syncthreads();
    }
    // the slice's TOPK_N-th highest key: four passes of 8 bits
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = TOPK_N;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += TOPK_THREADS) hist[b] = 0;
        __syncthreads();
        for (int jb = 0; jb < len; jb += TOPK_THREADS) {
            const int j = jb + tid;
            const unsigned k = j < len ? tk_key(S[j]) : 0u;
            const bool in = j < len && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= want) break;
                acc += hist[b];
            }
            prefix_s = prefix | ((unsigned) b << shift);
            want_s = want - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // everything at or above the threshold, then sorted: (key desc, id asc) as one 64-bit key, descending
    __shared__ unsigned long long cand[TOPK_CAP];
    __shared__ unsigned n_cand;
    for (int i = tid; i < TOPK_CAP; i += TOPK_THREADS) cand[i] = 0ull;
    if (tid == 0) n_cand = 0;
    __syncthreads();
    for (int j = tid; j < len; j += TOPK_THREADS) {
        const unsigned k = tk_key(S[j]);
        if (k >= prefix) {
            const unsigned s = atomicAdd(&n_cand, 1u);
            if (s < TOPK_CAP) cand[s] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) j);
        }
    }
    __syncthreads();
    const bool wide = n_cand > TOPK_CAP;
    __syncthreads();   // every thread has read n_cand before the wide pass resets it
    if (wide) {   // block-uniform. The first TOPK_N of the sorted set are every key above the threshold
        // (TOPK_N - want of them) and the `want` lowest ids at it: those exactly, the ties taken in id order a chunk at a
        // time (a block-wide rank from each warp's ballot), stopping once `want` are in
        __shared__ unsigned warp_n[TOPK_THREADS / 32];
        const int warp = tid >> 5;
        for (int i = tid; i < TOPK_CAP; i += TOPK_THREADS) cand[i] = 0ull;
        if (tid == 0) n_cand = 0;
        __syncthreads();
        for (int j = tid; j < len; j += TOPK_THREADS) {
            const unsigned k = tk_key(S[j]);
            if (k > prefix) cand[atomicAdd(&n_cand, 1u)] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) j);
        }
        const unsigned base = TOPK_N - want;
        unsigned taken = 0;
        for (int jb = 0; jb < len && taken < want; jb += TOPK_THREADS) {
            const int j = jb + tid;
            const bool eq = j < len && tk_key(S[j]) == prefix;
            const unsigned bal = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) warp_n[warp] = (unsigned) __popc(bal);
            __syncthreads();
            unsigned before = (unsigned) __popc(bal & ((1u << lane) - 1u)), total = 0;
            for (int w = 0; w < TOPK_THREADS / 32; ++w) {
                before += w < warp ? warp_n[w] : 0u;
                total += warp_n[w];
            }
            if (eq && taken + before < want) cand[base + taken + before] = ((unsigned long long) prefix << 32) | (0xffffffffu - (unsigned) j);
            taken += total;
            __syncthreads();   // warp_n read by every thread before the next chunk writes it
        }
        __syncthreads();
    }
    for (int size = 2; size <= TOPK_CAP; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < TOPK_CAP) {
                const int o = tid ^ stride;
                if (o > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = cand[tid], b = cand[o];
                    if (desc ? a < b : a > b) {
                        cand[tid] = b;
                        cand[o] = a;
                    }
                }
            }
            __syncthreads();
        }
    if (tid < TOPK_N) {
        const unsigned long long c = cand[tid];
        const int j = (int) (0xffffffffu - (unsigned) (c & 0xffffffffu));
        const size_t at = ((size_t) row * blocks + part) * TOPK_N + tid;
        part_i[at] = v0 + lo + j;
        part_v[at] = S[j];
    }
}

// one block per row: the blocks' candidates sorted (key desc, token asc), the first TOPK_N to out_v / out_i
__global__ void __launch_bounds__(TOPK_THREADS) k_topk_merge(const float* __restrict__ part_v, const int* __restrict__ part_i,
                                                             int blocks, float* __restrict__ out_v, int* __restrict__ out_i) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int total = blocks * TOPK_N;
    __shared__ unsigned long long cand[TOPK_BLOCKS * TOPK_N];
    int cap = 1;
    while (cap < total) cap <<= 1;
    for (int i = tid; i < cap; i += TOPK_THREADS) {
        unsigned long long c = 0ull;
        if (i < total) {
            const size_t at = (size_t) row * total + i;
            c = ((unsigned long long) tk_key(part_v[at]) << 32) | (0xffffffffu - (unsigned) part_i[at]);
        }
        cand[i] = c;
    }
    __syncthreads();
    for (int size = 2; size <= cap; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < cap) {
                const int o = tid ^ stride;
                if (o > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = cand[tid], b = cand[o];
                    if (desc ? a < b : a > b) {
                        cand[tid] = b;
                        cand[o] = a;
                    }
                }
            }
            __syncthreads();
        }
    if (tid < TOPK_N) {
        const unsigned long long c = cand[tid];
        const unsigned key = (unsigned) (c >> 32);
        const unsigned u = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
        out_v[row * TOPK_N + tid] = __uint_as_float(u);
        out_i[row * TOPK_N + tid] = (int) (0xffffffffu - (unsigned) c);
    }
}

}  // namespace
