// Expert-ordered MoE decode: does an ascending-id grid (or a merged two-token expert list) buy anything over
// chonk_moe_fused.cuh's launch order, on real blk.10 routed experts?
//
// One token's ten experts are distinct, so ordering can never merge a read; what it could do is improve the address
// pattern, and that is measured here -- fused (router order) against sorted (ascending id, sort cost included).
// Two tokens in flight (two decode sequences on the same card, i.e. one GPU's L2) are the case where the same expert
// can be wanted twice: measured as two concurrent streams, unsorted and sorted, and as moe_batch2's single merged
// launch pair in which a shared expert's rows are read once and applied to both tokens.
//
// Exactness first: sorted and merged outputs must be bit for bit the fused path's (same row arithmetic, same
// slot-order mix). Then CUDA-event timings, min of several blocks, for overlaps of 0, 1, 2 and 4 experts between the
// pair, on a card's slice (2048/2048) and the whole expert (4096/4096). Every block times all the variants of one
// comparison back to back, so a neighbour on the shared GPU0 stretches them all together instead of biasing whichever
// ran in the quiet interval.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0
//            tools/chonk_moe_sort_test.cu src/gguf.cpp -o bin/chonk_moe_sort_test
// Run:   CUDA_VISIBLE_DEVICES=0 bin/chonk_moe_sort_test [first GGUF shard] [-reps N] [-blocks N]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../src/chonk_moe_sort.cuh"

#ifndef FNX_27B
#define FNX_27B 0
#endif
#ifndef FNX_35B
#define FNX_35B 0
#endif
#ifndef FNX_CHONK
#define FNX_CHONK 1
#endif
#include "../src/gguf.hpp"

namespace {

int g_failures = 0;

void fail(const char * what) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

void ck(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(err));
        ++g_failures;
    }
}

struct dev_buf {
    void * p = nullptr;
    size_t bytes = 0;
    explicit dev_buf(size_t n) : bytes(n ? n : 1) {
        ck(cudaMalloc(&p, bytes), "cudaMalloc");
    }
    ~dev_buf() {
        if (p) cudaFree(p);
    }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    template <typename T>
    T * as() const {
        return (T *) p;
    }
};

// One block of `reps` calls, in microseconds, events on the null stream. Its record and sync are the legacy null
// stream's barrier, so calls that fan out to s0/s1 are timed whole.
template <typename F>
double us_once(F && call, int reps) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    ck(cudaEventRecord(a), "record");
    for (int r = 0; r < reps; ++r) call();
    ck(cudaEventRecord(b), "record");
    ck(cudaEventSynchronize(b), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    ck(cudaEventDestroy(a), "event");
    ck(cudaEventDestroy(b), "event");
    return (double) ms * 1000.0 / (double) reps;
}

// The same for work split over two blocking streams; each stream's own span is timed and the call costs the larger,
// so neither side's tail hides in the other's queue.
template <typename F>
double us_once_pair(F && call, int reps, cudaStream_t s0, cudaStream_t s1) {
    cudaEvent_t a0, b0, a1, b1;
    ck(cudaEventCreate(&a0), "event");
    ck(cudaEventCreate(&b0), "event");
    ck(cudaEventCreate(&a1), "event");
    ck(cudaEventCreate(&b1), "event");
    ck(cudaEventRecord(a0, s0), "record");
    ck(cudaEventRecord(a1, s1), "record");
    for (int r = 0; r < reps; ++r) call();
    ck(cudaEventRecord(b0, s0), "record");
    ck(cudaEventRecord(b1, s1), "record");
    ck(cudaEventSynchronize(b0), "sync");
    ck(cudaEventSynchronize(b1), "sync");
    float m0 = 0.0f, m1 = 0.0f;
    ck(cudaEventElapsedTime(&m0, a0, b0), "elapsed");
    ck(cudaEventElapsedTime(&m1, a1, b1), "elapsed");
    ck(cudaEventDestroy(a0), "event");
    ck(cudaEventDestroy(b0), "event");
    ck(cudaEventDestroy(a1), "event");
    ck(cudaEventDestroy(b1), "event");
    return (double) std::max(m0, m1) * 1000.0 / (double) reps;
}

// Each block times every variant of one comparison, back to back; the reported number is that variant's best block.
struct timed_variant {
    const char * name;
    std::function<double()> once;
    double best = 1e30;
};

void time_variants(std::vector<timed_variant> & vs, int blocks) {
    std::printf("    ");
    for (size_t i = 0; i < vs.size(); ++i) std::printf("%-14s", vs[i].name);
    std::printf("\n");
    for (int i = 0; i < 2; ++i) {
        for (auto & v : vs) v.once();
    }
    for (int bl = 0; bl < blocks; ++bl) {
        for (auto & v : vs) v.best = std::min(v.best, v.once());
    }
    std::printf("    ");
    for (auto & v : vs) std::printf("%-8.1f us  ", v.best);
    std::printf("\n");
}

// A card's slice of the stacked experts: the up matrix's first `keep` rows, and the down matrix's first `keep`
// columns gathered compactly per row, which is what chonk_load's COLS split writes to the card.
void pool_stack(const fnx::Tensor & t, int n_pool, bool rows_split, int keep, std::vector<uint8_t> & out,
                int64_t * stride_out) {
    const int64_t rowb = (int64_t) t.row_bytes();
    const int64_t rowb_keep = rows_split ? rowb : (int64_t) keep / 32 * 17;
    const int64_t nrows_per_expert = rows_split ? (int64_t) keep : t.ne[1];
    const int64_t stride = nrows_per_expert * rowb_keep;
    out.assign((size_t) (stride * (int64_t) n_pool), 0);
    for (int e = 0; e < n_pool; ++e) {
        const uint8_t * src = t.data + (size_t) e * (size_t) t.ne[1] * (size_t) rowb;
        for (int64_t r = 0; r < nrows_per_expert; ++r) {
            std::memcpy(out.data() + (size_t) (e * stride + r * rowb_keep), src + (size_t) r * rowb,
                        (size_t) rowb_keep);
        }
    }
    if (stride_out) *stride_out = stride;
}

// Both tokens' buffers for one shape: the weight stacks plus every path's scratch. Token t's fused scratch and id
// tables sit at the token-t offset of the doubled arrays.
struct pair_fixture {
    int n_ff = 0, lat = 0, n_exp = 0, tblocks = 0;
    int64_t up_stride = 0, down_stride = 0;
    dev_buf up, down;
    dev_buf ids, wts, x, accum;
    dev_buf gu, y, tickets;
    dev_buf s_ids, pos;
    dev_buf e_ids, e_k0, e_k1, n_ent;

    pair_fixture(int ff, int l, int ne, const std::vector<uint8_t> & up_bytes, const std::vector<uint8_t> & down_bytes,
                 int64_t up_stride_in, int64_t down_stride_in)
        : n_ff(ff),
          lat(l),
          n_exp(ne),
          tblocks(fnx::moe_down_blocks(l)),
          up_stride(up_stride_in),
          down_stride(down_stride_in),
          up(up_bytes.size()),
          down(down_bytes.size()),
          ids((size_t) 2 * ne * sizeof(int)),
          wts((size_t) 2 * ne * sizeof(float)),
          x((size_t) 2 * l * sizeof(float)),
          accum((size_t) 2 * l * sizeof(float)),
          gu((size_t) 2 * ne * (size_t) ff * sizeof(float)),
          y((size_t) 2 * ne * (size_t) l * sizeof(float)),
          tickets((size_t) 2 * tblocks * sizeof(int)),
          s_ids((size_t) 2 * ne * sizeof(int)),
          pos((size_t) 2 * ne * sizeof(int)),
          e_ids((size_t) 2 * ne * sizeof(int)),
          e_k0((size_t) 2 * ne * sizeof(int)),
          e_k1((size_t) 2 * ne * sizeof(int)),
          n_ent(sizeof(int)) {
        ck(cudaMemcpy(up.p, up_bytes.data(), up_bytes.size(), cudaMemcpyHostToDevice), "up H2D");
        ck(cudaMemcpy(down.p, down_bytes.data(), down_bytes.size(), cudaMemcpyHostToDevice), "down H2D");
    }
    void upload(const std::vector<int> & ids_in, const std::vector<float> & wts_in,
                const std::vector<float> & x_in) const {
        ck(cudaMemcpy(ids.p, ids_in.data(), ids_in.size() * sizeof(int), cudaMemcpyHostToDevice), "ids H2D");
        ck(cudaMemcpy(wts.p, wts_in.data(), wts_in.size() * sizeof(float), cudaMemcpyHostToDevice), "wts H2D");
        ck(cudaMemcpy(x.p, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice), "x H2D");
        ck(cudaMemset(accum.p, 0, accum.bytes), "accum zero");
    }
    fnx::MoeFusedScratch fscr(int t) const {
        return {gu.as<float>() + (size_t) t * n_exp * n_ff, y.as<float>() + (size_t) t * n_exp * lat,
                tickets.as<int>() + (size_t) t * tblocks};
    }
    fnx::MoeSortScratch sscr(int t) const {
        return {s_ids.as<int>() + (size_t) t * n_exp, pos.as<int>() + (size_t) t * n_exp};
    }
    fnx::MoeBatch2Scratch bscr() const {
        return {e_ids.as<int>(), e_k0.as<int>(), e_k1.as<int>(), n_ent.as<int>()};
    }
    void fused(int t, cudaStream_t s = nullptr) const {
        fnx::moe_fused(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>() + (size_t) t * n_exp,
                       wts.as<const float>() + (size_t) t * n_exp, n_exp, x.as<const float>() + (size_t) t * lat,
                       accum.as<float>() + (size_t) t * lat, fscr(t), s);
    }
    void sorted(int t, cudaStream_t s = nullptr) const {
        fnx::moe_sorted(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>() + (size_t) t * n_exp,
                        wts.as<const float>() + (size_t) t * n_exp, n_exp, x.as<const float>() + (size_t) t * lat,
                        accum.as<float>() + (size_t) t * lat, fscr(t), sscr(t), s);
    }
    void b2(cudaStream_t s = nullptr) const {
        fnx::moe_batch2(up.p, up_stride, down.p, down_stride, n_ff, lat, ids.as<const int>(),
                        wts.as<const float>(), n_exp, x.as<const float>(), accum.as<float>(), fscr(0), bscr(), s);
    }
    double expert_mb() const { return 2.0 * (double) n_ff * (double) lat * 17.0 / 32.0 / 1e6; }
};

std::vector<float> read_accum(const pair_fixture & f, int t) {
    std::vector<float> v((size_t) f.lat);
    ck(cudaMemcpy(v.data(), f.accum.as<const float>() + (size_t) t * f.lat, v.size() * sizeof(float),
                  cudaMemcpyDeviceToHost),
       "read accum");
    return v;
}

bool bits_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Exactness of the two variants against the fused path for both tokens, then the sorted id table's own check.
void check_exact(const pair_fixture & f) {
    f.fused(0);
    f.fused(1);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> ref0 = read_accum(f, 0), ref1 = read_accum(f, 1);
    double n0 = 0.0, n1 = 0.0;
    for (float v : ref0) n0 += (double) v * v;
    for (float v : ref1) n1 += (double) v * v;
    if (!(n0 > 0.0) || !(n1 > 0.0)) fail("fused output is all zeros: the shape did not run");
    std::printf("  fused |accum|_2: token 0 %.4f, token 1 %.4f\n", std::sqrt(n0), std::sqrt(n1));

    ck(cudaMemset(f.accum.p, 0, f.accum.bytes), "accum zero");
    f.sorted(0);
    f.sorted(1);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> s0 = read_accum(f, 0), s1 = read_accum(f, 1);
    if (!bits_equal(s0, ref0) || !bits_equal(s1, ref1)) fail("moe_sorted is not bit-identical to moe_fused");
    std::printf("  exactness: sorted bit-identical to fused: %s\n",
                bits_equal(s0, ref0) && bits_equal(s1, ref1) ? "yes" : "no");

    std::vector<int> ids_h((size_t) 2 * f.n_exp), si((size_t) 2 * f.n_exp), pos((size_t) 2 * f.n_exp);
    ck(cudaMemcpy(ids_h.data(), f.ids.p, ids_h.size() * sizeof(int), cudaMemcpyDeviceToHost), "ids D2H");
    ck(cudaMemcpy(si.data(), f.s_ids.p, si.size() * sizeof(int), cudaMemcpyDeviceToHost), "s_ids D2H");
    ck(cudaMemcpy(pos.data(), f.pos.p, pos.size() * sizeof(int), cudaMemcpyDeviceToHost), "pos D2H");
    for (int t = 0; t < 2; ++t) {
        for (int k = 1; k < f.n_exp; ++k) {
            if (si[(size_t) t * f.n_exp + k] <= si[(size_t) t * f.n_exp + k - 1]) fail("sorted ids not ascending");
        }
        for (int k = 0; k < f.n_exp; ++k) {
            if (si[(size_t) t * f.n_exp + pos[(size_t) t * f.n_exp + k]] != ids_h[(size_t) t * f.n_exp + k]) {
                fail("sort permutation does not reproduce the ids");
            }
        }
    }

    ck(cudaMemset(f.accum.p, 0, f.accum.bytes), "accum zero");
    f.b2();
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> b0 = read_accum(f, 0), b1 = read_accum(f, 1);
    if (!bits_equal(b0, ref0) || !bits_equal(b1, ref1)) fail("moe_batch2 is not bit-identical to moe_fused");
    std::printf("  exactness: batch2 bit-identical to fused: %s\n",
                bits_equal(b0, ref0) && bits_equal(b1, ref1) ? "yes" : "no");

    int n_ent = 0;
    ck(cudaMemcpy(&n_ent, f.n_ent.p, sizeof(int), cudaMemcpyDeviceToHost), "n_ent D2H");
    std::printf("  merged expert list: %d distinct of %d pairs\n", n_ent, 2 * f.n_exp);
}

// ids1 shares exactly `shared` experts with ids0 (its first `shared`), the rest drawn from the pool's remainder, then
// shuffled so neither list is in id order -- the router's order is arbitrary with respect to the id.
void overlap_ids(const std::vector<int> & ids0, std::vector<int> & ids1, int n_pool, int shared,
                 std::mt19937 & rng) {
    std::vector<int> rest;
    rest.reserve((size_t) n_pool);
    for (int v = 0; v < n_pool; ++v) {
        if (std::find(ids0.begin(), ids0.end(), v) == ids0.end()) rest.push_back(v);
    }
    std::shuffle(rest.begin(), rest.end(), rng);
    const int n_exp = (int) ids0.size();
    ids1.assign((size_t) n_exp, 0);
    for (int i = 0; i < shared; ++i) ids1[(size_t) i] = ids0[(size_t) i];
    for (int i = shared; i < n_exp; ++i) ids1[(size_t) i] = rest[(size_t) (i - shared)];
    std::shuffle(ids1.begin(), ids1.end(), rng);
}

struct token_data {
    std::vector<int> ids0;
    std::vector<int> ids;   // [2][n_exp]
    std::vector<float> wts;
    std::vector<float> xs;
    int n_exp = 0;
};

void run_shape(pair_fixture & f, token_data & td, int reps, int blocks, cudaStream_t s0, cudaStream_t s1) {
    std::printf("\nshape n_ff %d, lat %d, %d experts (%.2f MB of weights per expert, up+down)\n", f.n_ff, f.lat,
                f.n_exp, f.expert_mb());

    std::vector<int> ids1((size_t) f.n_exp);
    std::copy(td.ids0.begin(), td.ids0.end(), td.ids.begin() + f.n_exp);
    f.upload(td.ids, td.wts, td.xs);

    {
        std::vector<timed_variant> vs = {
                {"fused 1tok", [&] { return us_once([&] { f.fused(0); }, reps); }},
                {"sorted 1tok", [&] { return us_once([&] { f.sorted(0); }, reps); }},
        };
        std::printf("  one token:\n");
        time_variants(vs, blocks);
        const double mb = f.expert_mb() * (double) f.n_exp;
        std::printf("    %.0f GB/s fused, %.0f GB/s sorted, sorted/fused %.3f\n", mb * 1e3 / vs[0].best,
                    mb * 1e3 / vs[1].best, vs[1].best / vs[0].best);
    }

    std::mt19937 rng(20251218u);
    std::printf("  two tokens on one card's L2 (fused pair and sorted pair on two streams):\n");
    for (int shared : {0, 1, 2, 4, 10}) {
        if (shared > f.n_exp) continue;
        overlap_ids(td.ids0, ids1, 64, shared, rng);
        std::copy(ids1.begin(), ids1.end(), td.ids.begin() + f.n_exp);
        f.upload(td.ids, td.wts, td.xs);

        int n_ent = 0;
        f.b2();  // fills n_ent and, being bit-exact, leaves the same accum
        ck(cudaMemcpy(&n_ent, f.n_ent.p, sizeof(int), cudaMemcpyDeviceToHost), "n_ent D2H");
        const double bytes = f.expert_mb() * (double) n_ent;

        std::printf("  overlap %d of %d:\n", shared, f.n_exp);
        std::vector<timed_variant> vs = {
                {"fused-2s", [&] { return us_once_pair([&] { f.fused(0, s0); f.fused(1, s1); }, reps, s0, s1); }},
                {"sorted-2s", [&] { return us_once_pair([&] { f.sorted(0, s0); f.sorted(1, s1); }, reps, s0, s1); }},
                {"batch2", [&] { return us_once([&] { f.b2(); }, reps); }},
        };
        time_variants(vs, blocks);
        std::printf("    batch2 reads %d of %d weight sets: %.0f GB/s, %.2fx fused-2s, %.2fx sorted-2s\n", n_ent,
                    2 * f.n_exp, bytes * 1e3 / vs[2].best, vs[0].best / vs[2].best, vs[1].best / vs[2].best);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    const char * gguf = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    int reps = 60, blocks = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-reps" && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (a == "-blocks" && i + 1 < argc) {
            blocks = std::atoi(argv[++i]);
        } else {
            gguf = argv[i];
        }
    }

    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("device: %s (sm_%d%d, %d SMs, L2 %d MB)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, (int) (prop.l2CacheSize >> 20));

    cudaStream_t s0 = nullptr, s1 = nullptr;
    ck(cudaStreamCreate(&s0), "stream");
    ck(cudaStreamCreate(&s1), "stream");

    try {
        fnx::Gguf g(gguf);
        const fnx::Tensor & up_t = g.t("blk.10.ffn_up_exps.weight");
        const fnx::Tensor & dn_t = g.t("blk.10.ffn_down_exps.weight");
        if (up_t.type != fnx::T_MXFP4 || dn_t.type != fnx::T_MXFP4) {
            fail("blk.10's routed experts are not MXFP4");
            return 1;
        }
        const int lat = (int) up_t.ne[0];
        const int n_ff_full = (int) up_t.ne[1];
        const int n_exp_t = (int) up_t.ne[2];
        std::printf("blk.10 experts: up %d x %d, down %d x %d, %d experts\n", lat, n_ff_full, (int) dn_t.ne[0],
                    (int) dn_t.ne[1], n_exp_t);

        const int n_exp = 10;
        const int n_pool = std::min(64, n_exp_t);
        if (n_exp_t < n_pool) fail("the tensor has fewer experts than the pool");
        std::mt19937 rng(20251218u);

        token_data td;
        td.n_exp = n_exp;
        td.ids0.resize((size_t) n_exp);
        {
            std::vector<int> all((size_t) n_pool);
            for (int i = 0; i < n_pool; ++i) all[(size_t) i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            std::copy(all.begin(), all.begin() + n_exp, td.ids0.begin());
        }
        td.ids.assign((size_t) 2 * n_exp, 0);
        td.wts.resize((size_t) 2 * n_exp);
        for (size_t t = 0; t < 2; ++t) {
            float sum = 0.0f;
            for (int i = 0; i < n_exp; ++i) {
                td.wts[t * n_exp + i] = 0.1f + (float) (rng() % 1000u) / 1000.0f;
                sum += td.wts[t * n_exp + i];
            }
            for (int i = 0; i < n_exp; ++i) td.wts[t * n_exp + i] /= sum;
        }
        td.xs.resize((size_t) 2 * lat);
        for (float & v : td.xs) v = (float) (int) (rng() % 2001u) / 1000.0f - 1.0f;

        std::printf("ids:");
        for (int v : td.ids0) std::printf(" %d", v);
        std::printf("\n");

        const int n_ff_card = n_ff_full / 2;
        std::vector<uint8_t> up_card, down_card, up_full, down_full;
        int64_t up_stride_card = 0, down_stride_card = 0, up_stride_full = 0, down_stride_full = 0;
        pool_stack(up_t, n_pool, true, n_ff_card, up_card, &up_stride_card);
        pool_stack(dn_t, n_pool, false, n_ff_card, down_card, &down_stride_card);
        pool_stack(up_t, n_pool, true, n_ff_full, up_full, &up_stride_full);
        pool_stack(dn_t, n_pool, false, n_ff_full, down_full, &down_stride_full);

        {
            pair_fixture f(n_ff_card, lat, n_exp, up_card, down_card, up_stride_card, down_stride_card);
            std::copy(td.ids0.begin(), td.ids0.end(), td.ids.begin());
            std::copy(td.ids0.begin(), td.ids0.end(), td.ids.begin() + n_exp);
            f.upload(td.ids, td.wts, td.xs);
            std::printf("\ncard slice (2048 / 2048):\n");
            check_exact(f);
            run_shape(f, td, reps, blocks, s0, s1);
        }
        {
            pair_fixture f(n_ff_full, lat, n_exp, up_full, down_full, up_stride_full, down_stride_full);
            std::copy(td.ids0.begin(), td.ids0.end(), td.ids.begin());
            std::copy(td.ids0.begin(), td.ids0.end(), td.ids.begin() + n_exp);
            f.upload(td.ids, td.wts, td.xs);
            std::printf("\nwhole expert (4096 / 4096):\n");
            check_exact(f);
            run_shape(f, td, reps, blocks, s0, s1);
        }
    } catch (const std::exception & e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_failures;
    }

    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    if (g_failures == 0) {
        std::printf("PASS: all checks\n");
    } else {
        std::printf("FAIL: %d checks\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
