// Bit-identity test for chonk_ring_chunk.cuh's k_fuse (the chunk exchange folded into rows_hc_write and the
// consumer's rows_hc_norm_q8 / rows_hc_norm2_q8).
//
// One GPU stands in for both cards: own_flag[slot] is preset to the tag the kernel will use (tagw = 0 -> tag 1 ->
// slot 1), so its tid0 acquire returns at once, and recv is the peer slot prefilled with random floats.  The fused
// kernel's x (new streams), y0/y1 (normed floats when present) and xq0/xq1 (q8_1 blocks) are compared bit for bit
// against rows_hc_write_kernel followed by rows_hc_norm_q8_kernel / rows_hc_norm2_q8_kernel on the same inputs.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/chonk_ring_chunk.cuh"
#include "../src/chonk_rows.cuh"

using namespace fnx;
using namespace fnx::chonk;

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e = (x);                                                                                       \
        if (e != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e));                   \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

static float frand(unsigned & s) {
    s = s * 1664525u + 1013904223u;
    return ((float) (int) (s >> 8) / 8388608.0f) - 1.0f;
}

static float fw(unsigned & s, float v) {
    const float a = frand(s), b = frand(s), c = frand(s);
    return v * (0.5f + 0.5f * a) + 0.1f * b + 0.001f * c;
}

// Host encoding / decoding of the RING_B24 slot layout (same arithmetic as the device helpers in
// chonk_ring_chunk.cuh).  The test uses these to prefill the peer slot with a compressed partial and to build
// the reference decode + add + write + norm arithmetic the fused kernel must match bit for bit.
static void b24_scales_host(float m, float & scale, float & inv) {
    const float qmax = 8388607.0f;
    scale = m > 0.0f ? m / qmax : 0.0f;
    inv = m > 0.0f ? qmax / m : 0.0f;
}

static void b24_encode_host(const std::vector<float> & v, int T, int n, unsigned char * base) {
    const int nbpr = n / 32;
    uint2 * harr = reinterpret_cast<uint2 *>(base);
    unsigned * larr = reinterpret_cast<unsigned *>(base + (size_t) 2 * T * n);
    float * scales = reinterpret_cast<float *>(base + (size_t) 3 * T * n);
    for (int r = 0; r < T; ++r) {
        for (int blk = 0; blk < nbpr; ++blk) {
            float m = 0.0f;
            const size_t base_i = (size_t) r * n + (size_t) blk * 32;
            for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(v[base_i + k]));
            float scale, inv;
            b24_scales_host(m, scale, inv);
            scales[(size_t) r * nbpr + blk] = scale;
            for (int q4 = 0; q4 < 8; ++q4) {
                const size_t off = base_i + (size_t) q4 * 4;
                unsigned u[4];
                for (int k = 0; k < 4; ++k) {
                    int q = (int) std::lrintf(v[off + k] * inv);
                    q = q < -8388607 ? -8388607 : (q > 8388607 ? 8388607 : q);
                    u[k] = (unsigned) q & 0xffffffu;
                }
                const size_t i = (size_t) r * (n / 4) + (size_t) blk * 8 + q4;
                harr[i] = make_uint2(((u[0] >> 8) & 0xffffu) | (((u[1] >> 8) & 0xffffu) << 16),
                                     ((u[2] >> 8) & 0xffffu) | (((u[3] >> 8) & 0xffffu) << 16));
                larr[i] = (u[0] & 0xffu) | ((u[1] & 0xffu) << 8) | ((u[2] & 0xffu) << 16) |
                          ((u[3] & 0xffu) << 24);
            }
        }
    }
}

static void b24_decode_host(const unsigned char * base, int T, int n, std::vector<float> & out) {
    const int nbpr = n / 32;
    const uint2 * harr = reinterpret_cast<const uint2 *>(base);
    const unsigned * larr = reinterpret_cast<const unsigned *>(base + (size_t) 2 * T * n);
    const float * scales = reinterpret_cast<const float *>(base + (size_t) 3 * T * n);
    out.resize((size_t) T * n);
    auto sgn = [](unsigned h16, unsigned l8) {
        const int raw = (int) (((h16 & 0xffffu) << 8) | (l8 & 0xffu));
        return raw >= 0x800000 ? raw - 0x1000000 : raw;
    };
    for (int r = 0; r < T; ++r) {
        for (int blk = 0; blk < nbpr; ++blk) {
            const float sc = scales[(size_t) r * nbpr + blk];
            for (int q4 = 0; q4 < 8; ++q4) {
                const size_t i = (size_t) r * (n / 4) + (size_t) blk * 8 + q4;
                const uint2 h = harr[i];
                const unsigned l = larr[i];
                const size_t off = (size_t) r * n + (size_t) blk * 32 + (size_t) q4 * 4;
                out[off + 0] = (float) sgn(h.x & 0xffffu, l & 0xffu) * sc;
                out[off + 1] = (float) sgn(h.x >> 16, (l >> 8) & 0xffu) * sc;
                out[off + 2] = (float) sgn(h.y & 0xffffu, (l >> 16) & 0xffu) * sc;
                out[off + 3] = (float) sgn(h.y >> 16, l >> 24) * sc;
            }
        }
    }
}

static bool bits_eq(const std::vector<float> & a, const std::vector<float> & b, const char * what, int & bad) {
    if (a.size() != b.size()) {
        std::printf("  %s size mismatch\n", what);
        return false;
    }
    const size_t bytes = a.size() * sizeof(float);
    if (std::memcmp(a.data(), b.data(), bytes) == 0) return true;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (bad < 4)
                std::printf("  %s[%zu] ref %.9g fused %.9g\n", what, i, (double) b[i], (double) a[i]);
            ++bad;
            ++n;
        }
    }
    std::printf("  %s: %zu of %zu differ\n", what, n, a.size());
    return false;
}

static int run_case(int T, int sites, bool y0_on, bool y1_on, int bpr, unsigned seed, int mode) {
    const int n = 3072, nv = n / 4, nb = n / 32;
    const int slot_stride = T * n;   // fixed stride for the call (cap = T in this test)
    const size_t xs = (size_t) T * 3 * n, us = (size_t) T * n;
    float *x, *ref_x, *upd, *peer, *send, *mix, *wr, *r0, *w0, *r1, *w1;
    float *y0, *ref_y0, *y1, *ref_y1;
    q8_1_block *xq0, *ref_xq0, *xq1, *ref_xq1;
    unsigned *flag, *oflag, *cnt, *tag;
    CK(cudaMalloc(&x, xs * sizeof(float)));
    CK(cudaMalloc(&ref_x, xs * sizeof(float)));
    CK(cudaMalloc(&upd, us * sizeof(float)));
    CK(cudaMalloc(&peer, (size_t) 2 * slot_stride * sizeof(float)));
    CK(cudaMalloc(&send, (size_t) 2 * slot_stride * sizeof(float)));
    CK(cudaMalloc(&mix, 9 * sizeof(float)));
    CK(cudaMalloc(&wr, 3 * sizeof(float)));
    CK(cudaMalloc(&r0, 3 * sizeof(float)));
    CK(cudaMalloc(&w0, n * sizeof(float)));
    CK(cudaMalloc(&r1, 3 * sizeof(float)));
    CK(cudaMalloc(&w1, n * sizeof(float)));
    CK(cudaMalloc(&y0, us * sizeof(float)));
    CK(cudaMalloc(&ref_y0, us * sizeof(float)));
    CK(cudaMalloc(&y1, us * sizeof(float)));
    CK(cudaMalloc(&ref_y1, us * sizeof(float)));
    CK(cudaMalloc(&xq0, (size_t) T * nb * sizeof(q8_1_block)));
    CK(cudaMalloc(&ref_xq0, (size_t) T * nb * sizeof(q8_1_block)));
    CK(cudaMalloc(&xq1, (size_t) T * nb * sizeof(q8_1_block)));
    CK(cudaMalloc(&ref_xq1, (size_t) T * nb * sizeof(q8_1_block)));
    CK(cudaMalloc(&flag, 2 * sizeof(unsigned)));
    CK(cudaMalloc(&oflag, 2 * sizeof(unsigned)));
    CK(cudaMalloc(&cnt, 2 * sizeof(unsigned)));
    CK(cudaMalloc(&tag, sizeof(unsigned)));

    std::vector<float> hx(xs), hu(us), hp((size_t) 2 * slot_stride), hm(9), hw(3), hr0(3), hw0(n), hr1(3), hw1(n);
    unsigned s = seed;
    for (float & v : hx) v = fw(s, 3.0f);
    for (float & v : hu) v = fw(s, 2.0f);
    // only slot 1's rows are read (tag 1); fill the whole peer buffer so any out-of-slot read would show its random
    for (float & v : hp) v = fw(s, 2.0f);
    std::vector<float> hpeer(us), hpeer_dec(us);
    for (float & v : hpeer) v = fw(s, 2.0f);
    std::vector<unsigned char> pbytes((size_t) slot_stride * sizeof(float));
    if (mode == ring_chunk::RING_F32) {
        for (size_t i = 0; i < us; ++i) hp[slot_stride + i] = hpeer[i];
        hpeer_dec = hpeer;
    } else {
        b24_encode_host(hpeer, T, n, pbytes.data());
        std::memcpy(reinterpret_cast<unsigned char *>(hp.data()) + (size_t) slot_stride * sizeof(float),
                    pbytes.data(), pbytes.size());
        b24_decode_host(pbytes.data(), T, n, hpeer_dec);
    }
    for (float & v : hm) v = fw(s, 1.5f);
    for (float & v : hw) v = fw(s, 1.5f);
    for (float & v : hr0) v = fw(s, 1.5f);
    for (float & v : hr1) v = fw(s, 1.5f);
    for (float & v : hw0) v = fw(s, 1.5f);
    for (float & v : hw1) v = fw(s, 1.5f);
    CK(cudaMemcpy(x, hx.data(), xs * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ref_x, hx.data(), xs * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(upd, hu.data(), us * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(peer, hp.data(), (size_t) 2 * slot_stride * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mix, hm.data(), 9 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(wr, hw.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(r0, hr0.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w0, hw0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(r1, hr1.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w1, hw1.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    // reference: upd += decode(peer) (f32 add), rows_hc_write in place, then the norm/quant kernel(s)
    std::vector<float> href = hu;
    for (int i = 0; i < T * n; ++i) href[i] += hpeer_dec[i];
    CK(cudaMemcpy(upd, href.data(), us * sizeof(float), cudaMemcpyHostToDevice));
    rows_hc_write_kernel<<<dim3((n + 255) / 256, (unsigned) T), 256>>>(
            ref_x, 3 * n, mix, wr, upd, ref_x, n);
    CK(cudaGetLastError());
    const float eps = 1e-5f;
    if (sites == 1) {
        rows_hc_norm_q8_kernel<true><<<dim3(1, (unsigned) T), 256, (size_t) n * sizeof(float)>>>(
                ref_x, 3 * n, r0, w0, y0_on ? ref_y0 : nullptr, n, ref_xq0, n, eps);
        CK(cudaGetLastError());
    } else if (sites == 2) {
        rows_hc_norm2_q8_kernel<true><<<dim3(1, (unsigned) T), 256, (size_t) 2 * n * sizeof(float)>>>(
                ref_x, 3 * n, r0, w0, y0_on ? ref_y0 : nullptr, n, ref_xq0, r1, w1,
                y1_on ? ref_y1 : nullptr, n, ref_xq1, n, eps);
        CK(cudaGetLastError());
    }

    // fused: reset own flag so tag 1 is accepted, upd back to the partial
    std::vector<unsigned> hf(2, 0u), hc(2, 0u), ht(1, 0u);
    hf[1] = 1u;
    CK(cudaMemcpy(upd, hu.data(), us * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(flag, hf.data(), 2 * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(oflag, hf.data(), 2 * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(cnt, hc.data(), 2 * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tag, ht.data(), sizeof(unsigned), cudaMemcpyHostToDevice));
    // clear outputs so an unwritten element differs
    CK(cudaMemset(xq0, 0x5a, (size_t) T * nb * sizeof(q8_1_block)));
    CK(cudaMemset(xq1, 0x5a, (size_t) T * nb * sizeof(q8_1_block)));
    if (y0_on) CK(cudaMemset(y0, 0x5a, us * sizeof(float)));
    if (y1_on) CK(cudaMemset(y1, 0x5a, us * sizeof(float)));

    ring_chunk::FuseSite s0, s1;
    if (sites >= 1) s0 = ring_chunk::FuseSite{r0, w0, y0_on ? y0 : nullptr, n, xq0};
    if (sites >= 2) s1 = ring_chunk::FuseSite{r1, w1, y1_on ? y1 : nullptr, n, xq1};
    const char * oldm = std::getenv("CHONK_RING_F16");
    const std::string oldv = oldm != nullptr ? oldm : "";
    setenv("CHONK_RING_F16", mode == ring_chunk::RING_B24 ? "b24" : "0", 1);
    const int ok = ring_chunk::push_fuse(x, mix, wr, upd, send, peer, oflag, flag, cnt, tag, T, n, n, slot_stride, bpr, sites, s0,
                             s1, eps, nullptr, nullptr, 0);
    if (oldm != nullptr) setenv("CHONK_RING_F16", oldv.c_str(), 1);
    else unsetenv("CHONK_RING_F16");
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    if (!ok) {
        std::printf("push_fuse refused the case\n");
        return 1;
    }

    std::vector<float> hxo(xs), hy0o(us), hy1o(us), hy0r(us), hy1r(us);
    CK(cudaMemcpy(hxo.data(), x, xs * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> hxr(xs);
    CK(cudaMemcpy(hxr.data(), ref_x, xs * sizeof(float), cudaMemcpyDeviceToHost));
    int bad = 0;
    bool pass = bits_eq(hxo, hxr, "x", bad);
    if (y0_on) {
        CK(cudaMemcpy(hy0o.data(), y0, us * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy0r.data(), ref_y0, us * sizeof(float), cudaMemcpyDeviceToHost));
        pass &= bits_eq(hy0o, hy0r, "y0", bad);
    }
    if (y1_on) {
        CK(cudaMemcpy(hy1o.data(), y1, us * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy1r.data(), ref_y1, us * sizeof(float), cudaMemcpyDeviceToHost));
        pass &= bits_eq(hy1o, hy1r, "y1", bad);
    }
    if (sites >= 1) {
        std::vector<q8_1_block> a((size_t) T * nb), b((size_t) T * nb);
        CK(cudaMemcpy(a.data(), xq0, a.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), ref_xq0, b.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(q8_1_block)) != 0) {
            size_t nd = 0;
            for (size_t i = 0; i < a.size(); ++i)
                if (std::memcmp(&a[i], &b[i], sizeof(q8_1_block)) != 0) {
                    if (nd < 4)
                        std::printf("  xq0[%zu] ref d %.9g fused d %.9g\n", i, (double) b[i].d, (double) a[i].d);
                    ++nd;
                }
            std::printf("  xq0: %zu of %zu blocks differ\n", nd, a.size());
            pass = false;
        }
    }
    if (sites >= 2) {
        std::vector<q8_1_block> a((size_t) T * nb), b((size_t) T * nb);
        CK(cudaMemcpy(a.data(), xq1, a.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), ref_xq1, b.size() * sizeof(q8_1_block), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(q8_1_block)) != 0) {
            std::printf("  xq1 differs\n");
            pass = false;
        }
    }
    if (mode == ring_chunk::RING_B24) {
        // the fused publisher's own slot must be a valid B24 encoding of hu within the format's error bound
        std::vector<unsigned char> sb((size_t) slot_stride * sizeof(float));
        CK(cudaMemcpy(sb.data(), send + slot_stride, (size_t) slot_stride * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> hsend;
        b24_decode_host(sb.data(), T, n, hsend);
        double worst = 0.0;
        const int nbpr = n / 32;
        for (int r = 0; r < T; ++r) {
            for (int blk = 0; blk < nbpr; ++blk) {
                float m = 0.0f;
                for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(hu[(size_t) r * n + (size_t) blk * 32 + k]));
                for (int k = 0; k < 32; ++k) {
                    const size_t idx = (size_t) r * n + (size_t) blk * 32 + k;
                    const double ratio = m > 0.0f ? (double) std::fabs(hsend[idx] - hu[idx]) / (double) m : 0.0;
                    if (ratio > worst) worst = ratio;
                }
            }
        }
        if (worst > 4e-7) {
            std::printf("  b24 publisher error %.3e of block max exceeds 4e-7\n", worst);
            pass = false;
        }
    }
    std::printf("T=%4d sites=%d y0=%d y1=%d blocks=%d %s: %s\n", T, sites, (int) y0_on, (int) y1_on, bpr,
                mode == ring_chunk::RING_B24 ? "b24" : "f32", pass ? "bit-identical" : "MISMATCH");
    cudaFree(x); cudaFree(ref_x); cudaFree(upd); cudaFree(peer); cudaFree(send);
    cudaFree(mix); cudaFree(wr); cudaFree(r0); cudaFree(w0); cudaFree(r1); cudaFree(w1);
    cudaFree(y0); cudaFree(ref_y0); cudaFree(y1); cudaFree(ref_y1);
    cudaFree(xq0); cudaFree(ref_xq0); cudaFree(xq1); cudaFree(ref_xq1);
    cudaFree(flag); cudaFree(oflag); cudaFree(cnt); cudaFree(tag);
    return pass ? 0 : 1;
}

int main() {
    int bad = 0;
    int fails = 0;
    for (int mode : {ring_chunk::RING_F32, ring_chunk::RING_B24}) {
        fails += run_case(1, 0, false, false, 8, 1u, mode);
        fails += run_case(7, 0, false, false, 8, 2u, mode);
        fails += run_case(64, 0, false, false, 16, 3u, mode);
        fails += run_case(64, 1, false, false, 8, 4u, mode);
        fails += run_case(64, 1, true, false, 8, 5u, mode);
        fails += run_case(64, 2, true, false, 8, 6u, mode);
        fails += run_case(64, 2, true, true, 8, 7u, mode);
        fails += run_case(37, 2, false, true, 16, 8u, mode);
        fails += run_case(1024, 2, true, true, 8, 9u, mode);
        fails += run_case(1024, 1, false, false, 16, 10u, mode);
        fails += run_case(64, 2, true, true, 32, 11u, mode);
        fails += run_case(1024, 2, true, true, 32, 12u, mode);
    }
    std::printf(fails == 0 ? "PASS: every fused output is the reference kernels' bits\n"
                           : "FAIL: %d case(s)\n", fails);
    return fails != 0;
}
