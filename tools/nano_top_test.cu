// Nano's indexer selection (nano_idx_top, src/nano_kernels.cu) against a sort on the CPU: rows of scores with many
// ties, negatives and both zeros, each row's IDX_TOP highest by key (ties: the lowest positions) in position order, the
// same set exactly. Needs one GPU; takes no model.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/nano_kernels.hpp"

namespace {

void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// the kernel's order: a float's bits as an unsigned that orders as the float does
unsigned key(float f) {
    unsigned u;
    std::memcpy(&u, &f, 4);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

std::vector<int> reference(const float* s, int len) {
    std::vector<int> idx((size_t) len);
    for (int p = 0; p < len; ++p) idx[(size_t) p] = p;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return key(s[a]) > key(s[b]); });
    idx.resize(fnx::nano::IDX_TOP);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// one case: T rows from position pos0, scores drawn by kind (0: few distinct values, 1: continuous, 2: mostly one value)
int run(int T, int pos0, int kind, unsigned seed) {
    const int top = fnx::nano::IDX_TOP, smax = std::max(pos0 + T, top + 1);
    std::mt19937 rng(seed);
    std::vector<float> s((size_t) T * smax, 0.f);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p <= pos0 + t; ++p) {
            float v;
            if (kind == 0) v = (float) ((int) (rng() % 64) - 16) * 0.125f;   // ties everywhere, negatives, zeros
            else if (kind == 1) v = std::normal_distribution<float>(0.f, 3.f)(rng);
            else v = rng() % 50 ? 1.5f : std::uniform_real_distribution<float>(-1.f, 4.f)(rng);
            if (v == 0.f && rng() % 2) v = -0.f;
            s[(size_t) t * smax + p] = v;
        }
    float* ds = nullptr;
    int *dsel = nullptr, *dpos = nullptr;
    ok(cudaMalloc(&ds, s.size() * 4), "malloc");
    ok(cudaMalloc(&dsel, (size_t) T * top * 4), "malloc");
    ok(cudaMalloc(&dpos, 4), "malloc");
    ok(cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice), "copy");
    ok(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice), "copy");
    ok(cudaMemset(dsel, 0xff, (size_t) T * top * 4), "memset");
    fnx::nano_idx_top(ds, smax, dpos, dsel, T, nullptr);
    ok(cudaDeviceSynchronize(), "run");
    std::vector<int> sel((size_t) T * top);
    ok(cudaMemcpy(sel.data(), dsel, sel.size() * 4, cudaMemcpyDeviceToHost), "copy");
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int len = pos0 + t + 1;
        if (len <= top) continue;   // the kernel leaves such rows alone
        const std::vector<int> want = reference(&s[(size_t) t * smax], len);
        if (!std::equal(want.begin(), want.end(), sel.begin() + (size_t) t * top)) {
            if (bad++ < 3) std::fprintf(stderr, "kind %d, %d rows from %d: row %d differs\n", kind, T, pos0, t);
        }
    }
    cudaFree(ds);
    cudaFree(dsel);
    cudaFree(dpos);
    return bad;
}

}  // namespace

int main() {
    try {
        int bad = 0, cases = 0;
        const int pos[] = {fnx::nano::IDX_TOP - 3, 3000, 20000, 70001};
        for (int kind = 0; kind < 3; ++kind)
            for (int p0 : pos)
                for (int T : {1, 16, 37}) {
                    bad += run(T, p0, kind, 1234u + (unsigned) (kind * 977 + p0 + T));
                    ++cases;
                }
        std::printf("nano_top_test: %d cases, %d rows differ\n", cases, bad);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano_top_test: %s\n", e.what());
        return 1;
    }
}
