// The decode packed-matvec variants (src/chonk_q8_pack.cuh) against the one-warp-per-row kernel they replace:
// bitwise memcmp on every shape the forward dispatches (nb 24 / 48 / 64 / 96, odd output rows, qkv fused, and the
// fused quantize + matvec for nb 64).
//
//   bin/chonk_decode_matvec_test [--dev N]
#include "../src/chonk_q8_pack.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

using fnx::q8_1_block;
using fnx::q8_pack_view;
using fnx::Q8P_QK;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// The shipped kernel the variants must match, one launch per call.
void ref_matvec(const q8_pack_view& w, const q8_1_block* xq, float* y, int n_out, int n_in) {
    const int rows = (n_out + fnx::Q8P_MATVEC_WARPS - 1) / fnx::Q8P_MATVEC_WARPS;
    fnx::q8_pack_matvec_dp4a_kernel<<<rows, 32 * fnx::Q8P_MATVEC_WARPS>>>(w.qs, w.d, xq, y, n_out, n_in);
}

struct Buf {
    uint8_t* w = nullptr;
    float* x = nullptr;
    q8_1_block* xq = nullptr;
    float* ya = nullptr;
    float* yb = nullptr;
    int n_out = 0, n_in = 0;
    q8_pack_view v{};
    ~Buf() {
        cudaFree(w);
        cudaFree(x);
        cudaFree(xq);
        cudaFree(ya);
        cudaFree(yb);
    }
};

Buf alloc(int n_out, int n_in) {
    Buf b;
    b.n_out = n_out;
    b.n_in = n_in;
    const int64_t nb = (int64_t) n_out * (n_in / Q8P_QK);
    ck(cudaMalloc((void**)&b.w, fnx::q8_pack_bytes(nb) + 64), "malloc w");
    b.v = fnx::q8_pack_carve(b.w, nb);
    ck(cudaMalloc((void**)&b.x, (size_t)n_in * sizeof(float)), "malloc x");
    ck(cudaMalloc((void**)&b.xq, (size_t)(n_in / Q8P_QK) * sizeof(q8_1_block)), "malloc xq");
    ck(cudaMalloc((void**)&b.ya, (size_t)n_out * sizeof(float)), "malloc ya");
    ck(cudaMalloc((void**)&b.yb, (size_t)n_out * sizeof(float)), "malloc yb");
    unsigned s = 12345u + (unsigned)n_out * 17u + (unsigned)n_in;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return (float)(s >> 8) / 16777216.0f;
    };
    const int nbrow = n_in / Q8P_QK;
    std::vector<int8_t> hq((size_t)nb * 32);
    std::vector<float> hd((size_t)nb), hx((size_t)n_in);
    for (auto& v : hq) v = (int8_t)((int)(rnd() * 255.0f) - 127);
    for (auto& v : hd) v = 0.0002f + rnd() * 0.004f;
    for (auto& v : hx) v = (rnd() - 0.5f) * 8.0f;
    (void)nbrow;
    ck(cudaMemcpy(b.v.qs, hq.data(), hq.size(), cudaMemcpyHostToDevice), "copy qs");
    ck(cudaMemcpy(b.v.d, hd.data(), hd.size() * sizeof(float), cudaMemcpyHostToDevice), "copy d");
    ck(cudaMemcpy(b.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    fnx::q8_1_quantize(b.x, b.xq, n_in);
    ck(cudaDeviceSynchronize(), "sync quant");
    return b;
}

bool cmp(const Buf& b, const char* name) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> ha((size_t)b.n_out), hb((size_t)b.n_out);
    ck(cudaMemcpy(ha.data(), b.ya, ha.size() * sizeof(float), cudaMemcpyDeviceToHost), "ha");
    ck(cudaMemcpy(hb.data(), b.yb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "hb");
    const bool ok = std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(float)) == 0;
    int diffs = 0;
    if (!ok) {
        for (int i = 0; i < b.n_out; ++i)
            if (std::memcmp(&ha[(size_t)i], &hb[(size_t)i], sizeof(float)) != 0) ++diffs;
    }
    if (ok)
        std::printf("  %-22s %dx%d  PASS\n", name, b.n_out, b.n_in);
    else
        std::printf("  %-22s %dx%d  FAIL diffs %d\n", name, b.n_out, b.n_in, diffs);
    return ok;
}

bool test_shape(const char* name, int n_out, int n_in) {
    Buf b = alloc(n_out, n_in);
    ref_matvec(b.v, b.xq, b.ya, n_out, n_in);
    fnx::q8_pack_matvec_dp4a(b.v, b.xq, b.yb, n_out, n_in);
    const bool ok = cmp(b, name);
    ck(cudaMemset(b.yb, 0xA5, (size_t)n_out * sizeof(float)), "memset yb");
    if (!fnx::q8_pack_matvec_quant(b.v, b.x, b.yb, n_out, n_in)) {
        return ok;
    }
    const bool okq = cmp(b, (std::string(name) + " quant").c_str());
    return ok && okq;
}

bool test_qkv() {
    const int nq = 2048, nk = 256, nv = 256, n_in = 3072;
    const int sizes[3] = {nq, nk, nv};
    Buf b[3] = {alloc(nq, n_in), alloc(nk, n_in), alloc(nv, n_in)};
    for (int i = 0; i < 3; ++i) ref_matvec(b[i].v, b[0].xq, b[i].ya, sizes[i], n_in);
    bool ok = fnx::q8_pack_matvec_dp4a_qkv(b[0].v, b[0].yb, nq, b[1].v, b[1].yb, nk, b[2].v, b[2].yb, nv, n_in,
                                           b[0].xq);
    for (int i = 0; i < 3; ++i) {
        // compare into a throwaway buffer names; use cmp on each with size
        Buf& x = b[i];
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> ha((size_t)sizes[i]), hb((size_t)sizes[i]);
        ck(cudaMemcpy(ha.data(), x.ya, ha.size() * sizeof(float), cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(hb.data(), x.yb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "hb");
        const bool one = std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(float)) == 0;
        ok = ok && one;
        std::printf("  qkv part %d             %dx%d  %s\n", i, sizes[i], n_in, one ? "PASS" : "FAIL");
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--dev" && i + 1 < argc) dev = std::atoi(argv[++i]);
    }
    ck(cudaSetDevice(dev), "set dev");
    bool ok = true;
    ok &= test_shape("rows2 nb24", 3072, 768);
    ok &= test_shape("rows2 nb24 odd", 777, 768);
    ok &= test_shape("hoist nb48", 129, 1536);
    ok &= test_shape("hoist nb64", 3072, 2048);
    ok &= test_shape("ptx nb96", 768, 3072);
    ok &= test_shape("ptx nb96 dense", 6144, 3072);
    ok &= test_qkv();
    std::printf("%s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
