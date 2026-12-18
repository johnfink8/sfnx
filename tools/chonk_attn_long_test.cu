// Exactness test for src/chonk_attn_long.cuh against a double-precision CPU reference of NemoChonk's
// long-context MQA decode attention: 16 query heads x 256, one KV head x 256, f16 paged K/V cache
// (256 positions per page, [dim 256][pos 256]), causal by position, scale 1/16, no RoPE, no q/k norm.
//
// The cache the reference reads is the one the kernel reads: positions 0..n_pos-2 are scattered into
// the paged pool on the host (in f16), the last position is appended by chonk_attn_long_append, and the
// whole pool is copied back and compared bit for bit against the host's f16 rows through the page
// table. The reference then runs on the same f16 bit patterns.
//
// Cases: 1, 8, 2048, 8192 and 65536 positions (random scores, all-equal scores, large logits), the page
// boundary at positions 255/256/257 (single token and a 4-token batch straddling it), a reversed page
// table, a 16-token batch at the end of an 8192-position context, and a full 262144-position context.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_long_test.cu -o /tmp/chonk_attn_long_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_attn_long_test
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../src/chonk_attn_long.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_LONG_HEADS;
constexpr int HD = fnx::CHONK_ATTN_LONG_HDIM;
constexpr int PAGE = fnx::CHONK_ATTN_LONG_PAGE;
constexpr int MAXPOS = fnx::CHONK_ATTN_LONG_MAXPOS;
constexpr size_t PAGE_ELEMS = fnx::CHONK_ATTN_LONG_PAGE_ELEMS;
constexpr double TOL = 1e-5;
constexpr uint16_t HALF_NAN = 0x7e00;  // sentinel: an unwritten position must never be read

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

// f16 bit patterns, so the reference reads exactly the bytes the kernel reads.
uint16_t to_h(float x) {
    return __half_raw(__float2half_rn(x)).x;
}

// f16 -> float lookup, so the reference's inner loops are plain float loads.
struct half_lut {
    float f[65536];
    half_lut() {
        for (int i = 0; i < 65536; ++i) {
            __half_raw r;
            r.x = (uint16_t) i;
            f[i] = __half2float(__half(r));
        }
    }
};

const half_lut & lut() {
    static half_lut l;
    return l;
}

// Logical position-major rows -> paged pool, through tab. Tiled so both sides stay in cache.
void scatter_to_pages(const std::vector<uint16_t> & rows, std::vector<uint16_t> & pool,
                      const std::vector<int> & tab, int n_rows) {
    for (int pg = 0; pg * PAGE < n_rows; ++pg) {
        const size_t dst = (size_t) tab[(size_t) pg] * PAGE_ELEMS;
        const int p_lo = pg * PAGE;
        const int p_hi = std::min(n_rows, p_lo + PAGE);
        for (int d0 = 0; d0 < HD; d0 += 32) {
            for (int j0 = 0; j0 < PAGE; j0 += 32) {
                const int jmax = std::min(32, p_hi - (p_lo + j0));
                for (int d = d0; d < d0 + 32; ++d) {
                    for (int j = 0; j < jmax; ++j) {
                        pool[dst + (size_t) d * PAGE + j0 + j] = rows[(size_t) (p_lo + j0 + j) * HD + d];
                    }
                }
            }
        }
    }
}

// Paged pool -> logical position-major rows, through tab: the bytes the kernel reads, laid out for the
// reference's contiguous-dimension inner loops.
void gather_from_pages(const std::vector<uint16_t> & pool, std::vector<uint16_t> & rows,
                       const std::vector<int> & tab, int n_rows) {
    for (int pg = 0; pg * PAGE < n_rows; ++pg) {
        const size_t src = (size_t) tab[(size_t) pg] * PAGE_ELEMS;
        const int p_lo = pg * PAGE;
        const int p_hi = std::min(n_rows, p_lo + PAGE);
        for (int d0 = 0; d0 < HD; d0 += 32) {
            for (int j0 = 0; j0 < PAGE; j0 += 32) {
                const int jmax = std::min(32, p_hi - (p_lo + j0));
                for (int d = d0; d < d0 + 32; ++d) {
                    for (int j = 0; j < jmax; ++j) {
                        rows[(size_t) (p_lo + j0 + j) * HD + d] = pool[src + (size_t) d * PAGE + j0 + j];
                    }
                }
            }
        }
    }
}

// Double-precision causal reference, position-major f16 rows: score_max bounds how well an f32 score
// can represent the logits.
void ref_attn_long(const std::vector<float> & q, int n_tok, const std::vector<uint16_t> & kmaj,
                   const std::vector<uint16_t> & vmaj, int n_pos, int pos0, std::vector<double> & out,
                   double & score_max) {
    const float * L = lut().f;
    out.assign((size_t) n_tok * HEADS * HD, 0.0);
    score_max = 0.0;
    std::vector<double> score((size_t) n_pos);
    std::vector<double> acc((size_t) HD);
    for (int t = 0; t < n_tok; ++t) {
        const int nvalid = std::min(pos0 + t + 1, n_pos);
        for (int h = 0; h < HEADS; ++h) {
            const float * qh = q.data() + ((size_t) t * HEADS + h) * HD;
            double mx = -INFINITY;
            for (int p = 0; p < nvalid; ++p) {
                const uint16_t * kp = kmaj.data() + (size_t) p * HD;
                double s = 0.0;
                for (int d = 0; d < HD; ++d) {
                    s += (double) qh[d] * (double) L[kp[d]];
                }
                score[(size_t) p] = s / 16.0;
                mx = std::max(mx, score[(size_t) p]);
                score_max = std::max(score_max, std::fabs(score[(size_t) p]));
            }
            double sum = 0.0;
            for (int p = 0; p < nvalid; ++p) {
                score[(size_t) p] = std::exp(score[(size_t) p] - mx);
                sum += score[(size_t) p];
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int p = 0; p < nvalid; ++p) {
                const double w = score[(size_t) p];
                const uint16_t * vp = vmaj.data() + (size_t) p * HD;
                for (int d = 0; d < HD; ++d) {
                    acc[(size_t) d] += w * (double) L[vp[d]];
                }
            }
            double * o = out.data() + ((size_t) t * HEADS + h) * HD;
            for (int d = 0; d < HD; ++d) {
                o[d] = acc[(size_t) d] / sum;
            }
        }
    }
}

// mode 0: random q/k/v; mode 1: every score equal (constant q and k), so the softmax is exactly
//         uniform; mode 2: large random logits, so the softmax saturates (scores +-16, as in the
//         small-context test: an f32 logit of magnitude L carries up to 2^-24 L, so larger logits
//         would exceed the 1e-5 output tolerance for reasons no accumulation order can fix).
// rev_tab: reverse the logical -> physical page mapping, to exercise the page table. use_tab false
// passes a null page table (the identity mapping) to both kernels.
void run_case(const char * name, int n_tok, int n_pos, int max_pos, int mode, float qs, float ks, float vs,
              bool rev_tab, bool use_tab = true) {
    const int pos0 = n_pos - n_tok;
    std::mt19937 rng(0x5eedu + (unsigned) (n_pos * 131 + mode * 17 + n_tok * 7 + (rev_tab ? 3 : 0)));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto draw = [&](float s) {
        if (mode == 1) return s;
        return s * nd(rng);
    };

    const int n_pages = fnx::chonk_attn_long_pages(max_pos);
    std::vector<int> tab((size_t) n_pages);
    for (int i = 0; i < n_pages; ++i) {
        tab[(size_t) i] = rev_tab ? n_pages - 1 - i : i;
    }

    std::vector<float> q((size_t) n_tok * HEADS * HD);
    for (auto & x : q) x = draw(qs);
    std::vector<float> k((size_t) n_pos * HD), v((size_t) n_pos * HD);
    for (auto & x : k) x = draw(ks);
    for (auto & x : v) x = draw(vs);

    // f16 rows the kernel must end up holding, and the pool it writes them into.
    std::vector<uint16_t> kmaj((size_t) n_pos * HD), vmaj((size_t) n_pos * HD);
    for (size_t i = 0; i < kmaj.size(); ++i) {
        kmaj[i] = to_h(k[i]);
        vmaj[i] = to_h(v[i]);
    }
    const size_t pool_elems = fnx::chonk_attn_long_cache_elems(max_pos);
    std::vector<uint16_t> kpool(pool_elems, HALF_NAN), vpool(pool_elems, HALF_NAN);
    const int last = n_pos - 1;
    if (last > 0) {
        scatter_to_pages(kmaj, kpool, tab, last);
        scatter_to_pages(vmaj, vpool, tab, last);
    }

    const size_t cache_bytes = pool_elems * sizeof(uint16_t);
    device_buffer dk(cache_bytes), dv(cache_bytes), dq(q.size() * sizeof(float)),
            dknew(HD * sizeof(float)), dvnew(HD * sizeof(float)),
            dout((size_t) n_tok * HEADS * HD * sizeof(float)), dtab((size_t) n_pages * sizeof(int));
    check_cuda(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q");
    check_cuda(cudaMemcpy(dk.p, kpool.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D kpool");
    check_cuda(cudaMemcpy(dv.p, vpool.data(), cache_bytes, cudaMemcpyHostToDevice), "H2D vpool");
    check_cuda(cudaMemcpy(dtab.p, tab.data(), tab.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D tab");
    check_cuda(cudaMemcpy(dknew.p, k.data() + (size_t) last * HD, HD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D k new");
    check_cuda(cudaMemcpy(dvnew.p, v.data() + (size_t) last * HD, HD * sizeof(float), cudaMemcpyHostToDevice),
               "H2D v new");

    // Append the final position through the kernel (all earlier ones came from the host scatter).
    const int * tab_dev = use_tab ? (const int *) dtab.p : nullptr;
    fnx::chonk_attn_long_append((__half *) dk.p, (__half *) dv.p, tab_dev, (const float *) dknew.p,
                                (const float *) dvnew.p, last);
    check_cuda(cudaGetLastError(), "append launch");
    check_cuda(cudaDeviceSynchronize(), "append sync");

    // The whole pool must equal the host f16 rows through the page table; positions past n_pos inside
    // the mapped pages must still be the sentinel.
    check_cuda(cudaMemcpy(kpool.data(), dk.p, cache_bytes, cudaMemcpyDeviceToHost), "D2H kpool");
    check_cuda(cudaMemcpy(vpool.data(), dv.p, cache_bytes, cudaMemcpyDeviceToHost), "D2H vpool");
    std::vector<uint16_t> kgot((size_t) n_pos * HD, HALF_NAN), vgot((size_t) n_pos * HD, HALF_NAN);
    gather_from_pages(kpool, kgot, tab, n_pos);
    gather_from_pages(vpool, vgot, tab, n_pos);
    int bad = 0;
    for (size_t i = 0; i < kgot.size() && bad < 8; ++i) {
        if (kgot[i] != kmaj[i] || vgot[i] != vmaj[i]) {
            ++bad;
        }
    }
    // Tail of the last mapped page: nothing may have been written there.
    {
        const int pg = (n_pos - 1) / PAGE;
        const size_t base = (size_t) tab[(size_t) pg] * PAGE_ELEMS;
        for (int j = n_pos - pg * PAGE; j < PAGE && bad < 8; ++j) {
            for (int d = 0; d < HD; ++d) {
                if (kpool[base + (size_t) d * PAGE + j] != HALF_NAN ||
                        vpool[base + (size_t) d * PAGE + j] != HALF_NAN) {
                    ++bad;
                    break;
                }
            }
        }
    }
    char label[224];
    std::snprintf(label, sizeof(label), "%s (tokens %d at positions %d..%d, cache %d of max_pos %d%s)", name, n_tok,
                  pos0, n_pos - 1, n_pos, max_pos,
                  use_tab ? (rev_tab ? ", reversed pages" : "") : ", null page table");
    if (bad) {
        char msg[320];
        std::snprintf(msg, sizeof(msg), "%s: %d cache words differ from the host f16 rows", label, bad);
        fail(msg);
        return;
    }

    fnx::chonk_attn_long((const float *) dq.p, (const __half *) dk.p, (const __half *) dv.p, tab_dev, pos0, n_pos,
                         max_pos, n_tok, (float *) dout.p);
    check_cuda(cudaGetLastError(), "attn launch");
    check_cuda(cudaDeviceSynchronize(), "attn sync");
    std::vector<float> got((size_t) n_tok * HEADS * HD);
    check_cuda(cudaMemcpy(got.data(), dout.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    std::vector<double> want;
    double score_max = 0.0;
    ref_attn_long(q, n_tok, kmaj, vmaj, n_pos, pos0, want, score_max);
    double max_err = 0.0, max_mag = 0.0;
    int64_t worst = -1;
    for (size_t i = 0; i < want.size(); ++i) {
        const double err = std::fabs((double) got[i] - want[i]);
        max_mag = std::max(max_mag, std::fabs(want[i]));
        if (err > max_err) {
            max_err = err;
            worst = (int64_t) i;
        }
    }
    if (max_err > TOL) {
        char msg[448];
        std::snprintf(msg, sizeof(msg), "%s: max abs err %.3e > %.0e at element %lld (gpu %.9g ref %.17g)", label,
                      max_err, TOL, (long long) worst, (double) got[(size_t) worst], want[(size_t) worst]);
        fail(msg);
    } else {
        std::printf("PASS: %s: max abs err %.3e (scores within +-%.1f, max |ref| %.3f)\n", label, max_err,
                    score_max, max_mag);
    }

    // The uniform-softmax case also has a closed form: the mean of the cache's v rows. Only for the
    // short contexts, where re-walking the cache a second way is cheap.
    if (mode == 1 && n_pos <= 2048) {
        double worst_u = 0.0;
        for (int t = 0; t < n_tok; ++t) {
            const int nvalid = std::min(pos0 + t + 1, n_pos);
            for (int d = 0; d < HD; ++d) {
                double m = 0.0;
                for (int p = 0; p < nvalid; ++p) m += lut().f[vmaj[(size_t) p * HD + d]];
                m /= nvalid;
                for (int h = 0; h < HEADS; ++h) {
                    worst_u = std::max(worst_u,
                                       std::fabs(m - (double) got[((size_t) t * HEADS + h) * HD + d]));
                }
            }
        }
        if (worst_u > TOL) {
            char msg[384];
            std::snprintf(msg, sizeof(msg), "%s: uniform softmax output differs from the v mean by %.3e", label,
                          worst_u);
            fail(msg);
        } else {
            std::printf("      uniform softmax: output is the v mean within %.3e\n", worst_u);
        }
    }
}

}  // namespace

int main() {
    const auto t_start = std::chrono::steady_clock::now();
    for (int len : {1, 8, 2048, 8192, 65536}) {
        const int max_pos = len;  // pages = ceil(len / 256)
        char name[64];
        for (int mode = 0; mode < 3; ++mode) {
            const char * what = mode == 0 ? "random scores" : (mode == 1 ? "all-equal scores" : "large logits");
            std::snprintf(name, sizeof(name), "%s, %d positions", what, len);
            if (mode == 1) {
                run_case(name, 1, len, max_pos, mode, 0.75f, -1.25f, 1.0f, false);
            } else if (mode == 2) {
                run_case(name, 1, len, max_pos, mode, 2.0f, 2.0f, 1.0f, false);
            } else {
                run_case(name, 1, len, max_pos, mode, 1.0f, 1.0f, 1.0f, false);
            }
        }
    }

    // Page boundary: tokens at 255 (page 0's last slot), 256 (page 1's first), 257, plus a batch whose
    // window straddles the boundary and a reversed page table over the same positions.
    run_case("page boundary, token at 255", 1, 256, 256, 0, 1.0f, 1.0f, 1.0f, false);
    run_case("page boundary, token at 255, all-equal", 1, 256, 256, 1, 0.75f, -1.25f, 1.0f, false);
    run_case("page boundary, token at 256", 1, 257, 257, 0, 1.0f, 1.0f, 1.0f, false);
    run_case("page boundary, token at 256, large logits", 1, 257, 257, 2, 2.0f, 2.0f, 1.0f, false);
    run_case("page boundary, token at 257", 1, 258, 258, 0, 1.0f, 1.0f, 1.0f, false);
    run_case("page boundary, reversed pages", 1, 258, 258, 0, 1.0f, 1.0f, 1.0f, true);
    run_case("page boundary, batch of 4 at 254..257", 4, 258, 258, 0, 1.0f, 1.0f, 1.0f, false);
    run_case("reversed page table, 2048 positions", 1, 2048, 2048, 0, 1.0f, 1.0f, 1.0f, true);
    run_case("null page table (identity), token at 257", 1, 258, 258, 0, 1.0f, 1.0f, 1.0f, false, false);
    run_case("null page table (identity), 2048 positions", 1, 2048, 2048, 2, 2.0f, 2.0f, 1.0f, false, false);
    // Fewer cached positions than the cache holds: only pages 0 and 1 are mapped with data.
    run_case("300 positions in a 4096-entry cache", 1, 300, 4096, 0, 1.0f, 1.0f, 1.0f, false);

    // Small batches: four tokens from position 0 (each sees only 0..its own), four at the end of a
    // 2048-position context, sixteen at the end of an 8192-position context.
    run_case("causal batch of 4 from position 0", 4, 4, 8, 0, 1.0f, 1.0f, 1.0f, false);
    run_case("causal batch of 4 at the end of 2048", 4, 2048, 2048, 2, 2.0f, 2.0f, 1.0f, false);
    run_case("causal batch of 16 at the end of 8192", 16, 8192, 8192, 0, 1.0f, 1.0f, 1.0f, false);

    // Full 262144-position context (1024 pages, 128 MiB per tensor).
    run_case("full 262144-position context", 1, MAXPOS, MAXPOS, 0, 1.0f, 1.0f, 1.0f, false);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (g_failures) {
        std::printf("RESULT: FAIL (%d failure%s, %.1f s)\n", g_failures, g_failures == 1 ? "" : "s", secs);
        return 1;
    }
    std::printf("RESULT: PASS (%.1f s)\n", secs);
    return 0;
}
