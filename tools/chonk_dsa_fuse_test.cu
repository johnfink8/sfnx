// Test for src/chonk_dsa.cuh's fused indexer entry points, chonk_dsa_index and chonk_dsa_step_fused,
// against the five-launch path they replace (chonk_dsa_key + chonk_dsa_query, as chonk_dsa_step runs
// them) on the model's own indexer weights.
//
// The weights are the GGUF's: indexer.attn_k, indexer.attn_q_b and indexer.proj dequantized from
// Q8_0 exactly as the loader does it (q8_0_dequant_row, per row), and the four norms copied as F32.
// x is a real token's embedding row (token_embd dequantized), so the two LayerNorms see the
// magnitudes the engine feeds them, not a synthetic draw.
//
// For every attention layer (8 in NemoChonk), at pos 2050 (n_pos 2051, past the top-k) and pos 8192
// (n_pos 8193), both paths run on the same key cache and the same x, and every value they produce
// must match bit for bit -- not within a tolerance:
//   kraw[128], qn[3072], k_idx[128] (the appended key cache row), q[512], w[4], score[pos + 1],
//   mask, ids, n_kept, and the whole key cache.
//
// It then prints the launch count and the time per layer for both paths.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0
//          -DFNX_CHONK=1 tools/chonk_dsa_fuse_test.cu src/gguf.cpp -o /tmp/chonk_dsa_fuse_test
// Run:   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_dsa_fuse_test [MODEL.gguf] [--pos 2050,8192]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/chonk_dsa.cuh"
#include "../src/chonk_q8.cuh"
#include "../src/gguf.hpp"

namespace {

constexpr int N = fnx::CHONK_DSA_NEMBD;
constexpr int KD = fnx::CHONK_DSA_KEYDIM;
constexpr int QH = fnx::CHONK_DSA_QHEADS;
constexpr int QD = fnx::CHONK_DSA_QDIM;
constexpr int TOPK = fnx::CHONK_DSA_TOPK;

int g_fail = 0;

[[noreturn]] void die(const std::string & why) {
    std::fprintf(stderr, "dsa_fuse_test: %s\n", why.c_str());
    std::exit(2);
}

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        die(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

struct device_buffer {
    void * p = nullptr;
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    template <typename T>
    T * get() const { return (T *) p; }
};

// maxabs: the largest |a - b|; diffs: how many elements differ as raw bits.
struct cmp {
    double maxabs = 0.0;
    int diffs = 0;
    int at = -1;
    size_t n = 0;
};

cmp compare_f32(const std::vector<float> & a, const std::vector<float> & b) {
    cmp c;
    c.n = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > c.maxabs) {
            c.maxabs = d;
        }
        if (x != y) {
            if (c.diffs == 0) {
                c.at = (int) i;
            }
            ++c.diffs;
        }
    }
    return c;
}

cmp compare_i32(const std::vector<int> & a, const std::vector<int> & b) {
    cmp c;
    c.n = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (c.diffs == 0) {
                c.at = (int) i;
            }
            ++c.diffs;
            c.maxabs = std::max(c.maxabs, (double) std::llabs((long long) a[i] - (long long) b[i]));
        }
    }
    return c;
}

void need_bit_exact(const char * layer, int pos, const char * what, const cmp & c) {
    if (c.diffs == 0) {
        std::printf("      %-10s max abs 0, 0/%zu bits differ\n", what, c.n);
        return;
    }
    std::printf("FAIL: layer %s pos %d: %s differs in %d/%zu values (max abs %.9g, first at %d)\n", layer, pos,
                what, c.diffs, c.n, c.maxabs, c.at);
    ++g_fail;
}

// One row of a Q8_0 tensor, 3072 values, dequantized the way src/chonk_forward.cu loads the indexer.
std::vector<float> deq_rows(const fnx::Gguf & g, const std::string & name, int rows, int cols) {
    const fnx::Tensor & t = g.t(name);
    if (t.type != fnx::T_Q8_0) {
        die(name + ": type " + fnx::type_name(t.type) + ", the indexer read is Q8_0");
    }
    if ((int) t.ne[0] != cols || (int) t.ne[1] != rows) {
        die(name + ": shape " + std::to_string(t.ne[0]) + "x" + std::to_string(t.ne[1]) + ", want " +
            std::to_string(cols) + "x" + std::to_string(rows));
    }
    std::vector<float> out((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r) {
        fnx::q8_0_dequant_row((const fnx::q8_0_block *) (t.data + (size_t) r * t.row_bytes()),
                              out.data() + (size_t) r * (size_t) cols, cols);
    }
    return out;
}

std::vector<float> f32_vec(const fnx::Gguf & g, const std::string & name, size_t n) {
    const fnx::Tensor & t = g.t(name);
    if (t.type != fnx::T_F32 || t.nbytes < n * sizeof(float)) {
        die(name + ": not F32 of " + std::to_string(n) + " values");
    }
    std::vector<float> out(n);
    std::memcpy(out.data(), t.data, n * sizeof(float));
    return out;
}

struct layer_w {
    std::string name;
    device_buffer wk{(size_t) KD * N * sizeof(float)};
    device_buffer wqb{(size_t) QD * N * sizeof(float)};
    device_buffer wproj{(size_t) QH * N * sizeof(float)};
    device_buffer gk{KD * sizeof(float)}, bk{KD * sizeof(float)};
    device_buffer gq{N * sizeof(float)}, bq{N * sizeof(float)};

    fnx::chonk_dsa_weights view() const {
        fnx::chonk_dsa_weights w;
        w.wk = wk.get<const float>();
        w.gk = gk.get<const float>();
        w.bk = bk.get<const float>();
        w.wq_b = wqb.get<const float>();
        w.gq = gq.get<const float>();
        w.bq = bq.get<const float>();
        w.wproj = wproj.get<const float>();
        return w;
    }
};

void upload(const device_buffer & d, const std::vector<float> & v) {
    check_cuda(cudaMemcpy(d.p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D");
}

std::vector<float> download(const void * src, size_t n) {
    std::vector<float> v(n);
    check_cuda(cudaMemcpy(v.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
    return v;
}

std::vector<int> download_i32(const void * src, size_t n) {
    std::vector<int> v(n);
    check_cuda(cudaMemcpy(v.data(), src, n * sizeof(int), cudaMemcpyDeviceToHost), "D2H");
    return v;
}

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// Everything one call of chonk_dsa_step (or its fused twin) writes that the two paths must agree on.
struct outputs {
    std::vector<float> kc;     // the whole key cache
    std::vector<float> kraw;   // work[0..128)
    std::vector<float> qn;     // work[128..3200)
    std::vector<float> q;      // work[3200..3712)
    std::vector<float> w;      // work[3712..3716)
    std::vector<float> score;  // work[3716..3716 + n)
    std::vector<float> mask;
    std::vector<int> ids;
    int n_kept = -1;
};

outputs read_back(const float * kc, size_t nkc, const float * work, int n, int k, const float * mask,
                  const int * ids, const int * n_kept) {
    outputs o;
    o.kc = download(kc, nkc);
    o.kraw = download(work, KD);
    o.qn = download(work + KD, N);
    o.q = download(work + KD + N, QD);
    o.w = download(work + KD + N + QD, QH);
    o.score = download(work + KD + N + QD + QH, (size_t) n);
    o.mask = download(mask, (size_t) n);
    o.ids = download_i32(ids, (size_t) k);
    o.n_kept = download_i32(n_kept, 1)[0];
    return o;
}

struct case_input {
    int pos = 0;
    int max_pos = 0;
    std::vector<float> x;  // [3072] the token's activation
};

// The key cache's pre-existing rows: deterministic keys of the size a dequantized key row has (the LN
// of the projection, so ~unit scale per component), so the scores and the top-k boundary are real
// and identical for both paths.
std::vector<float> make_cache(size_t n_rows, uint32_t seed) {
    std::vector<float> c(n_rows * KD);
    uint64_t s = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (auto & v : c) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t bits = (uint32_t) (s >> 33);              // 31 bits
        v = (float) (double) bits / 2147483648.0 * 2.0f - 1.0f;  // [-1, 1)
    }
    return c;
}

void run_layer(const layer_w & lw, const case_input & in, int layer_pos_seed) {
    const fnx::chonk_dsa_weights wt = lw.view();
    const int n = in.pos + 1;
    const int k = std::min(n, TOPK);
    const size_t nkc = (size_t) in.max_pos * KD;
    const std::vector<float> cache = make_cache((size_t) in.max_pos, (uint32_t) layer_pos_seed);

    device_buffer dx(N * sizeof(float));
    device_buffer dcache_ref(nkc * sizeof(float)), dcache_fused(nkc * sizeof(float));
    device_buffer dwork_ref(fnx::chonk_dsa_workspace_floats(in.max_pos) * sizeof(float));
    device_buffer dwork_fused(fnx::chonk_dsa_workspace_floats(in.max_pos) * sizeof(float));
    device_buffer dmask_ref((size_t) in.max_pos * sizeof(float)), dmask_fused((size_t) in.max_pos * sizeof(float));
    device_buffer dids_ref((size_t) k * sizeof(int)), dids_fused((size_t) k * sizeof(int));
    device_buffer dn_ref(sizeof(int)), dn_fused(sizeof(int));

    upload(dx, in.x);
    check_cuda(cudaMemcpy(dcache_ref.p, cache.data(), nkc * sizeof(float), cudaMemcpyHostToDevice), "H2D cache");
    check_cuda(cudaMemcpy(dcache_fused.p, cache.data(), nkc * sizeof(float), cudaMemcpyHostToDevice), "H2D cache");

    // The five-launch path, exactly as chonk_dsa_step drives it.
    fnx::chonk_dsa_step(dx.get<const float>(), dcache_ref.get<float>(), in.max_pos, in.pos, wt,
                        dmask_ref.get<float>(), dids_ref.get<int>(), dn_ref.get<int>(), dwork_ref.get<float>());
    check_cuda(cudaGetLastError(), "chonk_dsa_step");
    check_cuda(cudaDeviceSynchronize(), "chonk_dsa_step sync");

    // The fused path: two launches for the weights and norms instead of five.
    fnx::chonk_dsa_step_fused(dx.get<const float>(), dcache_fused.get<float>(), in.max_pos, in.pos, wt,
                              dmask_fused.get<float>(), dids_fused.get<int>(), dn_fused.get<int>(),
                              dwork_fused.get<float>());
    check_cuda(cudaGetLastError(), "chonk_dsa_step_fused");
    check_cuda(cudaDeviceSynchronize(), "chonk_dsa_step_fused sync");

    const outputs a = read_back(dcache_ref.get<const float>(), nkc, dwork_ref.get<const float>(), n, k,
                                dmask_ref.get<const float>(), dids_ref.get<const int>(), dn_ref.get<const int>());
    const outputs b = read_back(dcache_fused.get<const float>(), nkc, dwork_fused.get<const float>(), n, k,
                                dmask_fused.get<const float>(), dids_fused.get<const int>(),
                                dn_fused.get<const int>());

    std::printf("    pos %d (n_pos %d, kept %d):\n", in.pos, n, a.n_kept);
    need_bit_exact(lw.name.c_str(), in.pos, "kraw", compare_f32(a.kraw, b.kraw));
    need_bit_exact(lw.name.c_str(), in.pos, "qn", compare_f32(a.qn, b.qn));
    need_bit_exact(lw.name.c_str(), in.pos, "key cache", compare_f32(a.kc, b.kc));
    need_bit_exact(lw.name.c_str(), in.pos, "q", compare_f32(a.q, b.q));
    need_bit_exact(lw.name.c_str(), in.pos, "w", compare_f32(a.w, b.w));
    need_bit_exact(lw.name.c_str(), in.pos, "score", compare_f32(a.score, b.score));
    need_bit_exact(lw.name.c_str(), in.pos, "mask", compare_f32(a.mask, b.mask));
    need_bit_exact(lw.name.c_str(), in.pos, "ids", compare_i32(a.ids, b.ids));
    if (a.n_kept != b.n_kept) {
        std::printf("FAIL: %s pos %d: n_kept %d vs %d\n", lw.name.c_str(), in.pos, a.n_kept, b.n_kept);
        ++g_fail;
    }
    if (a.n_kept != k) {
        std::printf("FAIL: %s pos %d: n_kept %d, want %d\n", lw.name.c_str(), in.pos, a.n_kept, k);
        ++g_fail;
    }
}

// Steady-state throughput: iters calls queued back to back, one sync at the end. This is what the
// engine sees per layer -- the larger of host issue and device time.
template <typename F>
double us_per_call_steady(F call, int iters) {
    call();  // warm
    check_cuda(cudaDeviceSynchronize(), "warm sync");
    const clock_type::time_point t0 = clock_type::now();
    for (int i = 0; i < iters; ++i) {
        call();
    }
    const double s = seconds_since(t0);
    check_cuda(cudaDeviceSynchronize(), "bench sync");
    return s * 1e6 / iters;
}

// One call's device time alone: an event pair around a single call, drained before the next.
template <typename F>
double us_per_call_latency(F call, int iters) {
    cudaEvent_t a, b;
    check_cuda(cudaEventCreate(&a), "event");
    check_cuda(cudaEventCreate(&b), "event");
    call();
    check_cuda(cudaDeviceSynchronize(), "warm sync");
    double total = 0.0;
    for (int i = 0; i < iters; ++i) {
        check_cuda(cudaEventRecord(a), "record");
        call();
        check_cuda(cudaEventRecord(b), "record");
        check_cuda(cudaEventSynchronize(b), "event sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, a, b), "elapsed");
        total += (double) ms * 1000.0;
    }
    check_cuda(cudaEventDestroy(a), "event");
    check_cuda(cudaEventDestroy(b), "event");
    return total / iters;
}

void bench(const layer_w & lw, const case_input & in) {
    const fnx::chonk_dsa_weights wt = lw.view();
    const int n = in.pos + 1;
    const int k = std::min(n, TOPK);
    const size_t nkc = (size_t) in.max_pos * KD;
    const std::vector<float> cache = make_cache((size_t) in.max_pos, 7u);

    device_buffer dx(N * sizeof(float));
    device_buffer dcache_ref(nkc * sizeof(float)), dcache_fused(nkc * sizeof(float));
    device_buffer dwork_ref(fnx::chonk_dsa_workspace_floats(in.max_pos) * sizeof(float));
    device_buffer dwork_fused(fnx::chonk_dsa_workspace_floats(in.max_pos) * sizeof(float));
    device_buffer dmask_ref((size_t) in.max_pos * sizeof(float)), dmask_fused((size_t) in.max_pos * sizeof(float));
    device_buffer dids_ref((size_t) k * sizeof(int)), dids_fused((size_t) k * sizeof(int));
    device_buffer dn_ref(sizeof(int)), dn_fused(sizeof(int));

    upload(dx, in.x);
    check_cuda(cudaMemcpy(dcache_ref.p, cache.data(), nkc * sizeof(float), cudaMemcpyHostToDevice), "H2D cache");
    check_cuda(cudaMemcpy(dcache_fused.p, cache.data(), nkc * sizeof(float), cudaMemcpyHostToDevice), "H2D cache");

    const float * x = dx.get<const float>();
    float * kc_ref = dcache_ref.get<float>();
    float * kc_fused = dcache_fused.get<float>();
    float * work_ref = dwork_ref.get<float>();
    float * work_fused = dwork_fused.get<float>();

    auto old_key = [&] {
        fnx::chonk_dsa_key(x, wt, kc_ref + (size_t) in.pos * KD, work_ref);
    };
    auto old_query = [&] {
        fnx::chonk_dsa_query(x, wt, work_ref + KD + N, work_ref + KD + N + QD, work_ref + KD);
    };
    auto old_index = [&] {
        old_key();
        old_query();
    };
    auto new_index = [&] {
        fnx::chonk_dsa_index(x, wt, kc_fused + (size_t) in.pos * KD, work_fused + KD + N,
                             work_fused + KD + N + QD, work_fused, work_fused + KD);
    };
    auto old_step = [&] {
        fnx::chonk_dsa_step(x, kc_ref, in.max_pos, in.pos, wt, dmask_ref.get<float>(), dids_ref.get<int>(),
                            dn_ref.get<int>(), work_ref);
    };
    auto new_step = [&] {
        fnx::chonk_dsa_step_fused(x, kc_fused, in.max_pos, in.pos, wt, dmask_fused.get<float>(),
                                  dids_fused.get<int>(), dn_fused.get<int>(), work_fused);
    };

    const int steady = 200, lat = 40;
    const double old_index_ss = us_per_call_steady(old_index, steady);
    const double new_index_ss = us_per_call_steady(new_index, steady);
    const double old_index_lat = us_per_call_latency(old_index, lat);
    const double new_index_lat = us_per_call_latency(new_index, lat);
    const double old_step_ss = us_per_call_steady(old_step, steady);
    const double new_step_ss = us_per_call_steady(new_step, steady);
    const double old_step_lat = us_per_call_latency(old_step, lat);
    const double new_step_lat = us_per_call_latency(new_step, lat);
    check_cuda(cudaGetLastError(), "bench");

    std::printf("\n  launches and us per layer (pos %d, one card, %s --use_fast_math build)\n", in.pos, lw.name.c_str());
    std::printf("    %-26s %8s %12s %12s %10s\n", "", "launches", "steady us", "latency us", "");
    std::printf("    %-26s %8d %12.3f %12.3f\n", "key + query (old)", 5, old_index_ss, old_index_lat);
    std::printf("    %-26s %8d %12.3f %12.3f\n", "chonk_dsa_index (new)", 2, new_index_ss, new_index_lat);
    std::printf("    %-26s %8s %12.3f %12.3f   saved %.3f / %.3f\n", "  index part", "3 less",
                old_index_ss - new_index_ss, old_index_lat - new_index_lat, old_index_ss - new_index_ss,
                old_index_lat - new_index_lat);
    std::printf("    %-26s %8d %12.3f %12.3f\n", "chonk_dsa_step (old)", 7, old_step_ss, old_step_lat);
    std::printf("    %-26s %8d %12.3f %12.3f\n", "chonk_dsa_step_fused", 4, new_step_ss, new_step_lat);
    std::printf("    %-26s %8s %12.3f %12.3f   saved %.3f / %.3f\n", "  whole step", "3 less",
                old_step_ss - new_step_ss, old_step_lat - new_step_lat, old_step_ss - new_step_ss,
                old_step_lat - new_step_lat);
}

bool g_bench_only = false;

std::vector<int> parse_ints(const char * s) {
    std::vector<int> out;
    std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        const size_t comma = str.find(',', p);
        out.push_back(std::stoi(str.substr(p, comma == std::string::npos ? std::string::npos : comma - p)));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model = "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    std::vector<int> positions{2050, 8192};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pos") == 0) {
            if (++i >= argc) die("--pos needs a list");
            positions = parse_ints(argv[i]);
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            g_bench_only = true;   // skip the bit-for-bit pass, just the timing table
        } else if (argv[i][0] == '-') {
            die(std::string("unknown option ") + argv[i]);
        } else {
            model = argv[i];
        }
    }
    if (positions.empty()) die("--pos: empty list");

    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");

    fnx::Gguf g(model);
    if ((int) g.i("nemochonk.attention.indexer.head_count") != QH ||
        (int) g.i("nemochonk.attention.indexer.key_length") != KD) {
        die("model indexer is not 4 x 128");
    }
    const int n_layer = (int) g.i("nemochonk.block_count");

    std::printf("chonk DSA fused index: %s\n  card %d (%s), %d layers\n", model.c_str(), dev, prop.name, n_layer);

    // Every layer's indexer weights, host side first, then on the card for the whole run (63 MB).
    std::vector<layer_w *> layers;
    for (int l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".indexer.attn_k.weight";
        if (!g.find(p)) {
            continue;
        }
        const std::string base = "blk." + std::to_string(l) + ".indexer.";
        layer_w * lw = new layer_w;
        lw->name = "blk." + std::to_string(l);
        upload(lw->wk, deq_rows(g, p, KD, N));
        upload(lw->wqb, deq_rows(g, base + "attn_q_b.weight", QD, N));
        upload(lw->wproj, deq_rows(g, base + "proj.weight", QH, N));
        upload(lw->gk, f32_vec(g, base + "k_norm.weight", KD));
        upload(lw->bk, f32_vec(g, base + "k_norm.bias", KD));
        upload(lw->gq, f32_vec(g, base + "q_norm.weight", N));
        upload(lw->bq, f32_vec(g, base + "q_norm.bias", N));
        layers.push_back(lw);
    }
    if (layers.size() != 8) {
        std::printf("FAIL: %zu attention layers, the model has 8\n", layers.size());
        ++g_fail;
    }

    // x: two real token embedding rows, one per position under test.
    const fnx::Tensor & emb = g.t("token_embd.weight");
    if ((int) emb.ne[0] != N) {
        die("token_embd is not 3072 values per row");
    }
    const int tokens[2] = {1234, 65535};
    std::vector<case_input> cases;
    for (size_t i = 0; i < positions.size(); ++i) {
        const int tok = tokens[i % 2];
        if (tok >= (int) emb.ne[1]) {
            die("token id out of range");
        }
        case_input in;
        in.pos = positions[i];
        in.max_pos = in.pos + 1;
        const fnx::Tensor & row = emb;
        in.x.assign((size_t) N, 0.0f);
        fnx::q8_0_dequant_row((const fnx::q8_0_block *) (row.data + (size_t) tok * row.row_bytes()), in.x.data(), N);
        double mean = 0.0, var = 0.0;
        for (int d = 0; d < N; ++d) {
            mean += (double) in.x[(size_t) d];
        }
        mean /= N;
        for (int d = 0; d < N; ++d) {
            const double t = (double) in.x[(size_t) d] - mean;
            var += t * t;
        }
        var /= N;
        std::printf("  input for pos %d: token_embd row %d, mean %.4f, var %.4f\n", in.pos, tok, mean, var);
        cases.push_back(std::move(in));
    }

    // 1. Every layer, every position: bit for bit against the five-launch path.
    for (size_t li = 0; li < layers.size() && !g_bench_only; ++li) {
        std::printf("  layer %s\n", layers[li]->name.c_str());
        for (const case_input & in : cases) {
            run_layer(*layers[li], in, (uint32_t) (li * 131u + (size_t) in.pos));
        }
    }

    if (g_fail != 0) {
        std::printf("\n%d FAILURES\n", g_fail);
        return 1;
    }
    if (!g_bench_only) {
        std::printf("\nall %zu layers bit-identical to chonk_dsa_step at %zu positions\n", layers.size(),
                    cases.size());
    }

    // 2. What the fusion buys.
    bench(*layers[0], cases[0]);

    for (layer_w * lw : layers) {
        delete lw;
    }
    std::printf("\nOK\n");
    return 0;
}
