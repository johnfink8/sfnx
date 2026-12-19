// RING_B24 (CHONK_RING_F16=b24) ring-exchange test: the decoded peer partial + add matches the reference arithmetic
// bit for bit for both widths (N = 3072, LAT = 768), the publisher's slot is a valid B24 encoding within the format's
// error bound, and alternating N / LAT exchanges through the fixed N-stride slots do not overwrite each other.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/chonk_ring_chunk.cuh"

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

// Same host layout/arithmetic as tools/chonk_ring_fuse_test.cu's helpers (documented in chonk_ring_chunk.cuh).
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

static double publish_error(const std::vector<float> & hu, const std::vector<unsigned char> & send_slot, int T, int n) {
    std::vector<float> dec;
    b24_decode_host(send_slot.data(), T, n, dec);
    double worst = 0.0;
    const int nbpr = n / 32;
    for (int r = 0; r < T; ++r) {
        for (int blk = 0; blk < nbpr; ++blk) {
            float m = 0.0f;
            for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(hu[(size_t) r * n + (size_t) blk * 32 + k]));
            for (int k = 0; k < 32; ++k) {
                const size_t idx = (size_t) r * n + (size_t) blk * 32 + k;
                const double ratio = m > 0.0f ? (double) std::fabs(dec[idx] - hu[idx]) / (double) m : 0.0;
                worst = std::max(worst, ratio);
            }
        }
    }
    return worst;
}

// One exchange on one card: peer slot `slot` prefilled with a B24 encoding of hpeer, own partial hu; the result must
// be hu + decode(hpeer) bit for bit and the publisher's slot must be a valid encoding of hu.
static int exchange_one(float * upd, float * send, float * peer, unsigned * flags, unsigned * oflags, unsigned * cnt,
                        unsigned * tag, int T, int n, int stride, int slot_stride, int blocks, int threads,
                        unsigned tag_next, unsigned seed, double & worst_pub, bool check_pub) {
    const size_t us = (size_t) T * n;
    const size_t us_dev = (size_t) T * stride;
    std::vector<float> hu(us), hpeer(us), hpeer_dec(us), hu_dev(us_dev, 0.0f);
    unsigned s = seed;
    for (float & v : hu) v = fw(s, 2.0f);
    for (float & v : hpeer) v = fw(s, 2.0f);
    // a few large values make the block scaling's dynamic range part of the test
    if (T * n >= 64) {
        hu[3] = 2000.0f;
        hu[7] = -1500.0f;
        hpeer[11] = 2630.0f;
    }
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < n; ++c) hu_dev[(size_t) r * stride + c] = hu[(size_t) r * n + c];
    const unsigned slot = tag_next & 1u;
    std::vector<unsigned char> pbytes((size_t) slot_stride * sizeof(float), 0);
    b24_encode_host(hpeer, T, n, pbytes.data());
    b24_decode_host(pbytes.data(), T, n, hpeer_dec);

    CK(cudaMemcpy(upd, hu_dev.data(), us_dev * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(peer + (size_t) slot * slot_stride, pbytes.data(), pbytes.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned> hf(2, 0u), ho(2, 0u), hc(2, 0u), ht(1, 0u);
    hf[slot] = tag_next;
    ht[0] = tag_next - 1u;
    CK(cudaMemcpy(flags, hf.data(), 2 * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(oflags, ho.data(), 2 * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(cnt, hc.data(), 2 * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tag, ht.data(), sizeof(unsigned), cudaMemcpyHostToDevice));

    setenv("CHONK_RING_F16", "b24", 1);
    ring_chunk::push(upd, send, peer, oflags, flags, cnt, tag, T, n, stride, blocks, threads, nullptr, nullptr, 0,
                     nullptr, slot_stride);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> out(us_dev);
    CK(cudaMemcpy(out.data(), upd, us_dev * sizeof(float), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < T; ++r) {
        for (int c = 0; c < n; ++c) {
            const size_t i = (size_t) r * n + c;
            const size_t di = (size_t) r * stride + c;
            const float ref = hu[i] + hpeer_dec[i];
            if (std::memcmp(&out[di], &ref, sizeof(float)) != 0) {
                if (bad < 4)
                    std::printf("  T=%d n=%d [%d,%d] ref %.9g got %.9g\n", T, n, r, c, (double) ref,
                                (double) out[di]);
                ++bad;
            }
        }
    }
    if (check_pub) {
        std::vector<unsigned char> sb((size_t) slot_stride * sizeof(float));
        CK(cudaMemcpy(sb.data(), send + (size_t) slot * slot_stride, (size_t) slot_stride * sizeof(float),
                      cudaMemcpyDeviceToHost));
        const double pe = publish_error(hu, sb, T, n);
        worst_pub = std::max(worst_pub, pe);
    }
    return bad;
}

int main() {
    int fails = 0;
    double worst_pub = 0.0;
    const int N = 3072;
    CK(cudaFree(nullptr));
    for (int shape = 0; shape < 4; ++shape) {
        const int blocks = shape == 0 ? 8 : (shape == 1 ? 16 : (shape == 2 ? 4 : 32));
        const int threads = 512;
        struct Case { int T, width; };
        const Case cases[] = {{1, 3072}, {7, 3072}, {64, 3072}, {64, 768}, {370, 768}, {1024, 3072}};
        for (const Case & c : cases) {
            const int cap = c.T;
            const int slot_stride = cap * N;
            const size_t us = (size_t) c.T * N;
            const size_t ss = (size_t) 2 * slot_stride;
            float *upd, *send, *peer;
            unsigned *flags, *oflags, *cnt, *tag;
            CK(cudaMalloc(&upd, us * sizeof(float)));
            CK(cudaMalloc(&send, ss * sizeof(float)));
            CK(cudaMalloc(&peer, ss * sizeof(float)));
            CK(cudaMalloc(&flags, 2 * sizeof(unsigned)));
            CK(cudaMalloc(&oflags, 2 * sizeof(unsigned)));
            CK(cudaMalloc(&cnt, 2 * sizeof(unsigned)));
            CK(cudaMalloc(&tag, sizeof(unsigned)));
            CK(cudaMemset(send, 0, ss * sizeof(float)));
            CK(cudaMemset(peer, 0, ss * sizeof(float)));
            double case_pub = 0.0;
            const int bad = exchange_one(upd, send, peer, flags, oflags, cnt, tag, c.T, c.width, N, slot_stride, blocks,
                                         threads, 1u, 100u + shape * 17u + c.T, case_pub, true);
            std::printf("T=%4d width=%4d %2dx512: %s (pub err %.3e)\n", c.T, c.width, blocks,
                        bad == 0 ? "bit-identical vs decode+add" : "MISMATCH", case_pub);
            worst_pub = std::max(worst_pub, case_pub);
            fails += bad != 0;
            cudaFree(upd); cudaFree(send); cudaFree(peer);
            cudaFree(flags); cudaFree(oflags); cudaFree(cnt); cudaFree(tag);
        }
    }
    // alternating wide / narrow exchanges through the two fixed N-stride slots: every exchange's peer slot is prefilled
    // with the right width's encoding and the sum must still match bit for bit (an overlap would show random values)
    {
        const int cap = 96, slot_stride = cap * N, T = 64;
        const size_t us = (size_t) T * N, ss = (size_t) 2 * slot_stride;
        float *upd, *send, *peer;
        unsigned *flags, *oflags, *cnt, *tag;
        CK(cudaMalloc(&upd, us * sizeof(float)));
        CK(cudaMalloc(&send, ss * sizeof(float)));
        CK(cudaMalloc(&peer, ss * sizeof(float)));
        CK(cudaMalloc(&flags, 2 * sizeof(unsigned)));
        CK(cudaMalloc(&oflags, 2 * sizeof(unsigned)));
        CK(cudaMalloc(&cnt, 2 * sizeof(unsigned)));
        CK(cudaMalloc(&tag, sizeof(unsigned)));
        CK(cudaMemset(send, 0, ss * sizeof(float)));
        CK(cudaMemset(peer, 0, ss * sizeof(float)));
        int bad_all = 0;
        const int widths[6] = {3072, 768, 3072, 768, 768, 3072};
        for (int e = 0; e < 6; ++e) {
            bad_all += exchange_one(upd, send, peer, flags, oflags, cnt, tag, T, widths[e], N, slot_stride, 8, 512,
                                    (unsigned) e + 1u, 900u + (unsigned) e, worst_pub, true);
        }
        std::printf("alternating N/LAT fixed-stride slots: %s\n",
                    bad_all == 0 ? "bit-identical vs decode+add" : "MISMATCH");
        fails += bad_all != 0;
        cudaFree(upd); cudaFree(send); cudaFree(peer);
        cudaFree(flags); cudaFree(oflags); cudaFree(cnt); cudaFree(tag);
    }
    std::printf("B24 publisher max error / block max: %.3e (bound 4e-7)\n", worst_pub);
    if (worst_pub > 4e-7) ++fails;
    std::printf(fails == 0 ? "PASS: compressed ring decoded sums are the reference arithmetic's bits\n"
                           : "FAIL: %d case(s)\n", fails);
    return fails != 0;
}
