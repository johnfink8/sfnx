// Nano's indexer selection (nano_idx_top, src/nano_kernels.cu) against a sort on the CPU: rows of scores with many
// ties, negatives and both zeros, each row's IDX_TOP highest by key (ties: the lowest positions) in position order, the
// same set exactly. Needs one GPU; takes no model.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

// one case: T rows from position pos0, scores drawn by kind
int run(int T, int pos0, int kind, unsigned seed) {
    const int top = fnx::nano::IDX_TOP, smax = std::max(pos0 + T, top + 1);
    std::mt19937 rng(seed);
    std::vector<float> s((size_t) T * smax, 0.f);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p <= pos0 + t; ++p) {
            float v;
            if (kind == 0) v = (float) ((int) (rng() % 64) - 16) * 0.125f;   // ties everywhere, negatives, zeros
            else if (kind == 1) v = std::normal_distribution<float>(0.f, 3.f)(rng);
            else if (kind == 2) v = rng() % 50 ? 1.5f : std::uniform_real_distribution<float>(-1.f, 4.f)(rng);
            // Exactly top keys above the cut after digit one or two. The selected keys
            // have different low bits, including keys exactly equal to the lower bound.
            else if (kind == 3) v = p < top ? 1.f + (p ? rng() % 256 : 0) * 0x1p-23f : -1.f;
            else if (kind == 4) v = p < top ? 1.f + (256 + (p ? rng() % 256 : 0)) * 0x1p-23f : 1.f;
            else v = 1.f;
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
    float* scratch = nullptr;
    if (fnx::nano_split() && T <= fnx::MAXT)
        ok(cudaMalloc(&scratch, fnx::nano_attn_part_floats() * sizeof(float)), "selection scratch");
    fnx::nano_idx_top(ds, smax, dpos, dsel, T, nullptr, scratch);
    ok(cudaDeviceSynchronize(), "run");
    std::vector<int> sel((size_t) T * top);
    ok(cudaMemcpy(sel.data(), dsel, sel.size() * 4, cudaMemcpyDeviceToHost), "copy");
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int len = pos0 + t + 1;
        if (len <= top) {
            const auto first = sel.begin() + (size_t) t * top;
            if (!std::all_of(first, first + top, [](int i) { return i == -1; })) ++bad;
            continue;
        }
        const std::vector<int> want = reference(&s[(size_t) t * smax], len);
        if (!std::equal(want.begin(), want.end(), sel.begin() + (size_t) t * top)) {
            if (bad++ < 3) std::fprintf(stderr, "kind %d, %d rows from %d: row %d differs\n", kind, T, pos0, t);
        }
    }
    if (scratch) ok(cudaFree(scratch), "free selection scratch");
    cudaFree(ds);
    cudaFree(dsel);
    cudaFree(dpos);
    return bad;
}

// Compare batched scores bit for bit with separate one-row launches. The
// first lane crosses the selection threshold, others cross page and tile
// boundaries. Nonadjacent rows can also name the same page table.
template<class T>
T* managed(size_t n) {
    T* p = nullptr;
    ok(cudaMallocManaged(&p, n * sizeof(T)), "test allocation");
    return p;
}

// Zero queries make every key equiprobable. Give successive 64-key tiles
// different values so a premature position-buffer reuse changes the mean.
void check_tiles() {
    using namespace fnx;
    const int heads = nano_split() ? 16 : 8;
    auto pool = managed<uint16_t>(nano_page());
    auto table = managed<int>(1);
    auto pos = managed<int>(1);
    auto q = managed<float>(heads * HD);
    auto out = managed<float>(heads * HD);
    *table = 0;
    std::fill_n(pool, nano_page(), 0);
    std::fill_n(q, heads * HD, 0.f);
    for (int i = 0; i < NANO_PP; ++i)
        std::fill_n(pool + i * NANO_KVW + HD, HD, __half_as_ushort(__float2half(float(i / 64))));
    for (int n : {64, 65, 128, 129, 192, 255, 256}) {
        *pos = n - 1;
        float sum = 0;
        for (int i = 0; i < n; ++i) sum += i / 64;
        nano_attn_pf(q, heads * HD, heads, pool, nano_storage_slot(0), pos, table, nullptr, out, 1, nullptr);
        ok(cudaDeviceSynchronize(), "attention tiles");
        for (int j = 0; j < heads * HD; ++j)
            if (!(std::abs(out[j] - sum / n) < 1.e-6f))
                throw std::runtime_error("attention tile mean at length " + std::to_string(n));
    }
    for (void* p : std::vector<void*>{pool, table, pos, q, out}) ok(cudaFree(p), "free");
}

void check_lanes() {
    using namespace fnx;
    constexpr int T = 16, H = nano::IDX_H, D = nano::IDX_D, K = nano::IDX_TOP;
    constexpr int width = 32771, pages = (width + NANO_PP - 1) / NANO_PP;
    const int lane[T] = {0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 1, 1, 0, 2, 2};
    const int pos[T] = {2047, 2048, 2049, 4095, 8191, 8192, 32766, 32767, 32768, 32769, 32770, 4096, 4097, 2050, 8193, 8194};
    auto pool = managed<uint16_t>(4 * pages * nano_page());
    auto table = managed<int>(4 * pages);
    auto positions = managed<int>(T);
    auto pt = managed<const int*>(T);
    auto ctl = managed<const int*>(T);
    auto q = managed<float>(T * H * D);
    auto w = managed<float>(T * H);
    auto scores = managed<float>(2 * T * width);
    auto sel = managed<int>(2 * T * K);
    std::mt19937 rng(1703);
    for (int i = 0; i < 4 * pages; ++i) table[i] = 4 * pages - 1 - i;
    for (int i = 0; i < 4 * pages; ++i)
        for (int j = 0; j < NANO_PP; ++j)
            for (int k = 0; k < D; ++k)
                pool[i * nano_page() + j * NANO_KVW + 2 * HD + k] =
                    __half_as_ushort(__float2half(((int) (rng() % 257) - 128) / 128.f));
    for (int i = 0; i < T * H * D; ++i) q[i] = ((int) (rng() % 257) - 128) / 128.f;
    for (int i = 0; i < T * H; ++i) w[i] = (rng() % 257) / 256.f;
    for (int i = 0; i < T; ++i) {
        positions[i] = pos[i];
        ctl[i] = positions + i;
        pt[i] = table + pages * lane[i];
    }
    std::fill_n(scores, 2 * T * width, -1.f);
    std::fill_n(sel, 2 * T * K, -1);
    const int slot = nano_storage_slot(0);
    for (int t = 0; t < T; ++t)
        nano_idx_select(q + t * H * D, w + t * H, pool, slot, positions + t, table + pages * lane[t], {},
                        scores + t * width, width, sel + t * K, 1, nullptr);
    float* scratch = nano_split() ? managed<float>(nano_attn_part_floats()) : nullptr;
    nano_idx_select(q, w, pool, slot, nullptr, nullptr, {ctl, pt}, scores + T * width, width, sel + T * K, T, nullptr, {}, scratch);
    ok(cudaDeviceSynchronize(), "batched index");
    if (std::memcmp(scores, scores + T * width, T * width * sizeof(float)) ||
        std::memcmp(sel, sel + T * K, T * K * sizeof(int)))
        throw std::runtime_error("batched scores or selections differ from separate rows");
    if (scratch) ok(cudaFree(scratch), "free batched scratch");
    for (void* p : std::vector<void*>{pool, table, positions, pt, ctl, q, w, scores, sel}) ok(cudaFree(p), "free");
}

}  // namespace

int main() {
    try {
        check_tiles();
        check_lanes();
        int bad = 0, cases = 0;
        const int pos[] = {fnx::nano::IDX_TOP - 3, 3000, 8190, 20000, 24570, 70001, 147456};
        for (int kind = 0; kind < 6; ++kind)
            for (int p0 : pos)
                for (int T : {1, 16, 37}) {
                    bad += run(T, p0, kind, 1234u + (unsigned) (kind * 977 + p0 + T));
                    ++cases;
                }
        for (int kind = 0; kind < 6; ++kind) {
            bad += run(1, 524287, kind, 899u + kind);
            bad += run(1, 1048575, kind, 899u + kind);
            cases += 2;
        }
        std::printf("nano_top_test: %d cases, %d rows differ\n", cases, bad);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano_top_test: %s\n", e.what());
        return 1;
    }
}
