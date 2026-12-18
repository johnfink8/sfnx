// The graph-capturable form of src/chonk_attn_mma.cuh: chonk_attn_mma_dev takes (pos0, n_pos) from a device int2
// instead of the arguments, so one captured launch serves every lane and every decode step.
//
// Three things are checked, all against the host-positioned chonk_attn_mma on a cache built the real way
// (chonk_attn_append, per position, on the device):
//   1. bit-identical output (max abs difference exactly 0, not merely small) over 32 consecutive query positions
//      of a full 2048-position cache, plus a mid-cache window and a one-split window;
//   2. per-call latency at pos 64, 1024 and 2048 for both variants, and for the dev form with the split count a
//      graph would have to freeze (the 2048-position one, ATTN_MMA_MAXSPLIT);
//   3. a captured graph holding two dev calls (two lanes) per split regime -- 16 splits and 1 -- replayed twice
//      with different positions in the int2s, each replay matching the host-positioned call at those positions.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_attn_dev_test.cu -o /tmp/chonk_attn_dev_test
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_attn_dev_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../src/chonk_attn.cuh"
#include "../src/chonk_attn_mma.cuh"

namespace {

constexpr int HEADS = fnx::CHONK_ATTN_HEADS;
constexpr int HD = fnx::CHONK_ATTN_HDIM;
constexpr int MAXPOS = fnx::CHONK_ATTN_MAXPOS;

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
    explicit device_buffer(size_t bytes) { check_cuda(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc"); }
    ~device_buffer() {
        if (p) cudaFree(p);
    }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    device_buffer(device_buffer && o) noexcept : p(o.p) { o.p = nullptr; }
};

void upload(const device_buffer & d, const void * src, size_t bytes, const char * what) {
    check_cuda(cudaMemcpy(d.p, src, bytes, cudaMemcpyHostToDevice), what);
}

// A decode cache as the engine builds it: [dim][max_pos] f16, one chonk_attn_append per position.
struct cache {
    device_buffer dk, dv;
    int max_pos;
    explicit cache(int mp, unsigned seed) : dk(fnx::chonk_attn_cache_elems(mp) * 2), dv(fnx::chonk_attn_cache_elems(mp) * 2),
                                            max_pos(mp) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> k((size_t) mp * HD), v((size_t) mp * HD);
        for (auto & x : k) x = nd(rng);
        for (auto & x : v) x = nd(rng);
        device_buffer dkd((size_t) mp * HD * sizeof(float)), dvd((size_t) mp * HD * sizeof(float));
        upload(dkd, k.data(), k.size() * sizeof(float), "H2D k");
        upload(dvd, v.data(), v.size() * sizeof(float), "H2D v");
        for (int p = 0; p < mp; ++p) {
            fnx::chonk_attn_append((__half *) dk.p, (__half *) dv.p, (const float *) dkd.p + (size_t) p * HD,
                                   (const float *) dvd.p + (size_t) p * HD, p, mp);
        }
        check_cuda(cudaDeviceSynchronize(), "cache fill");
    }
};

// q for n_tok tokens.
device_buffer make_q(int n_tok, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) n_tok * HEADS * HD);
    for (auto & x : q) x = nd(rng);
    device_buffer dq(q.size() * sizeof(float));
    upload(dq, q.data(), q.size() * sizeof(float), "H2D q");
    return dq;
}

// The dev form against the host-positioned one, elementwise; the bar is exact equality.
void compare(const char * name, const cache & c, const device_buffer & dq, int pos0, int n_pos, int n_tok,
             int nsplit_dev) {
    const int max_pos = c.max_pos;
    const int nsplit = fnx::chonk_attn_mma_splits(pos0, n_pos, n_tok);
    if (nsplit_dev < nsplit) {
        fail("the dev split count must cover the range (this is a test bug)");
        return;
    }
    const size_t ob = (size_t) n_tok * HEADS * HD * sizeof(float);
    const size_t wsb = fnx::chonk_attn_mma_workspace(n_tok, std::max(nsplit, nsplit_dev));
    device_buffer d_ref(ob), d_dev(ob), d_ws(wsb), d_ws2(wsb), d_pos(sizeof(int2));
    const int2 pv = make_int2(pos0, n_pos);
    upload(d_pos, &pv, sizeof(int2), "H2D pos");

    fnx::chonk_attn_mma((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p, pos0, n_pos, max_pos,
                        n_tok, (float *) d_ref.p, (float *) d_ws.p);
    fnx::chonk_attn_mma_dev((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p,
                            (const int2 *) d_pos.p, max_pos, n_tok, nsplit_dev, (float *) d_dev.p, (float *) d_ws2.p);
    check_cuda(cudaGetLastError(), name);
    check_cuda(cudaDeviceSynchronize(), name);

    std::vector<float> ref((size_t) n_tok * HEADS * HD), dev(ref.size());
    check_cuda(cudaMemcpy(ref.data(), d_ref.p, ob, cudaMemcpyDeviceToHost), "D2H ref");
    check_cuda(cudaMemcpy(dev.data(), d_dev.p, ob, cudaMemcpyDeviceToHost), "D2H dev");
    double diff = 0.0;
    int64_t worst = -1;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) ref[i] - (double) dev[i]);
        if (d > diff) {
            diff = d;
            worst = (int64_t) i;
        }
    }
    char label[256];
    std::snprintf(label, sizeof(label),
                  "%s (tokens %d at positions %d..%d, n_pos %d of max_pos %d, %d split%s; dev launched with %d)",
                  name, n_tok, pos0, pos0 + n_tok - 1, n_pos, max_pos, nsplit, nsplit == 1 ? "" : "s", nsplit_dev);
    if (diff != 0.0) {
        char msg[512];
        std::snprintf(msg, sizeof(msg), "%s: not bit-identical: max abs diff %.3e at element %lld (ref %.9g dev %.9g)",
                      label, diff, (long long) worst, (double) ref[(size_t) worst], (double) dev[(size_t) worst]);
        fail(msg);
    } else {
        std::printf("PASS: %s: bit-identical (max abs diff 0)\n", label);
    }
}

// Per-call time of one dev launch, best of `reps`: the kernel plus its fold, from the stream's own events.
template <typename Fn>
float time_us(Fn && fn, int reps) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = 1e9f;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a);
        fn();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best * 1000.0f;
}

// Per-call time with the launch overhead divided out: `inner` calls between one pair of events, best batch.
template <typename Fn>
float batch_us(Fn && fn, int inner, int batches) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = 1e9f;
    for (int r = 0; r < batches; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < inner; ++i) fn();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms / (float) inner);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best * 1000.0f;
}

void bench(const cache & c, int pos) {
    const int max_pos = c.max_pos;
    device_buffer dq = make_q(1, 0x1234u + (unsigned) pos);
    const int n_pos = pos + 1;
    const int nsplit = fnx::chonk_attn_mma_splits(pos, n_pos, 1);
    const int nsplit_graph = fnx::chonk_attn_mma_splits(MAXPOS - 1, MAXPOS, 1);
    const size_t wsb = fnx::chonk_attn_mma_workspace(1, std::max(nsplit, nsplit_graph));
    device_buffer d_out(HEADS * HD * sizeof(float)), d_ws(wsb), d_pos(sizeof(int2));
    const int2 pv = make_int2(pos, n_pos);
    upload(d_pos, &pv, sizeof(int2), "H2D pos");
    check_cuda(fnx::chonk_attn_mma_dev_init(), "smem opt-in (dev)");
    const int reps = pos >= MAXPOS ? 60 : 200;

    auto old_fn = [&]() {
        fnx::chonk_attn_mma((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p, pos, n_pos,
                            max_pos, 1, (float *) d_out.p, (float *) d_ws.p);
    };
    auto dev_fn = [&](int ns) {
        fnx::chonk_attn_mma_dev((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p,
                                (const int2 *) d_pos.p, max_pos, 1, ns, (float *) d_out.p, (float *) d_ws.p);
    };
    for (int w = 0; w < 5; ++w) {
        old_fn();
        dev_fn(nsplit);
    }
    check_cuda(cudaDeviceSynchronize(), "bench warmup");
    // Back to back the launch overhead is amortised, so the batch numbers are the kernels; the per-call ones
    // (best of `reps`, launch inside the events) are there for the graph-shaped question.
    const int inner = 20, batches = 15;
    const float t_old = batch_us(old_fn, inner, batches);
    const float t_dev = batch_us([&]() { dev_fn(nsplit); }, inner, batches);
    const float t_dev_g = batch_us([&]() { dev_fn(nsplit_graph); }, inner, batches);
    const float l_old = time_us(old_fn, reps), l_dev = time_us([&]() { dev_fn(nsplit); }, reps);
    check_cuda(cudaGetLastError(), "bench");
    std::printf("BENCH pos %4d (%4d positions, %2d split%s): mma %6.2f us | dev %6.2f us | dev at %2d splits %6.2f us"
                "   (per call, launch included: mma %6.2f, dev %6.2f)\n",
                pos, n_pos, nsplit, nsplit == 1 ? "" : "s", t_old, t_dev, nsplit_graph, t_dev_g, l_old, l_dev);
}

// A graph of two dev launches (two lanes), captured once and replayed with two different position pairs.
void graph_case(const char * name, const cache & c, int pos0_a, int n_pos_a, int pos0_b, int n_pos_b, int nsplit) {
    const int max_pos = c.max_pos;
    const int n_tok = 1;
    device_buffer dq = make_q(n_tok, 0x9999u + (unsigned) pos0_a);
    const size_t ob = (size_t) n_tok * HEADS * HD * sizeof(float);
    const size_t wsb = fnx::chonk_attn_mma_workspace(n_tok, nsplit);
    device_buffer out_a(ob), out_b(ob), ws_a(wsb), ws_b(wsb), pos_a(sizeof(int2)), pos_b(sizeof(int2));
    int2 pa = make_int2(pos0_a, n_pos_a), pb = make_int2(pos0_b, n_pos_b);
    upload(pos_a, &pa, sizeof(int2), "H2D pos a");
    upload(pos_b, &pb, sizeof(int2), "H2D pos b");
    check_cuda(fnx::chonk_attn_mma_dev_init(), "smem opt-in (graph)");

    cudaStream_t s;
    check_cuda(cudaStreamCreate(&s), "capture stream");
    check_cuda(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
    fnx::chonk_attn_mma_dev((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p,
                            (const int2 *) pos_a.p, max_pos, n_tok, nsplit, (float *) out_a.p, (float *) ws_a.p, s);
    fnx::chonk_attn_mma_dev((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p,
                            (const int2 *) pos_b.p, max_pos, n_tok, nsplit, (float *) out_b.p, (float *) ws_b.p, s);
    cudaGraph_t g = nullptr;
    check_cuda(cudaStreamEndCapture(s, &g), "end capture");
    cudaGraphExec_t ex = nullptr;
    check_cuda(cudaGraphInstantiate(&ex, g, 0), "instantiate");
    check_cuda(cudaStreamDestroy(s), "capture stream destroy");

    // Three replays, each with fresh positions written into the very int2s the graph reads: a range past the one
    // captured, two short ranges (with more splits than the range needs, so the empty ones have to fold away),
    // then the captured pair again.
    const int rounds[3][4] = {{pos0_a + 5, pos0_a + 6, pos0_b + 9, pos0_b + 10},
                              {1, 2, 33, 34},
                              {pos0_a, n_pos_a, pos0_b, n_pos_b}};
    const char * why[3] = {"past the captured range", "short ranges, most splits empty", "the captured pair again"};
    const int n_rounds = 3;
    bool ok = true;
    for (int r = 0; r < n_rounds; ++r) {
        int2 qa = make_int2(rounds[r][0], rounds[r][1]), qb = make_int2(rounds[r][2], rounds[r][3]);
        upload(pos_a, &qa, sizeof(int2), "H2D pos a replay");
        upload(pos_b, &qb, sizeof(int2), "H2D pos b replay");
        check_cuda(cudaGraphLaunch(ex, nullptr), "graph launch");
        check_cuda(cudaDeviceSynchronize(), "graph sync");
        // The host-positioned call for the same two positions, on a scratch buffer.
        device_buffer ref(ob), ws_ref(wsb);
        for (int lane = 0; lane < 2; ++lane) {
            const int2 want = lane == 0 ? qa : qb;
            fnx::chonk_attn_mma((const float *) dq.p, (const __half *) c.dk.p, (const __half *) c.dv.p, want.x,
                                want.y, max_pos, n_tok, (float *) ref.p, (float *) ws_ref.p);
            check_cuda(cudaDeviceSynchronize(), "reference");
            std::vector<float> a(HEADS * HD), b(HEADS * HD);
            check_cuda(cudaMemcpy(a.data(), (lane == 0 ? out_a : out_b).p, ob, cudaMemcpyDeviceToHost), "D2H graph");
            check_cuda(cudaMemcpy(b.data(), ref.p, ob, cudaMemcpyDeviceToHost), "D2H ref");
            double diff = 0.0;
            for (size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::fabs((double) a[i] - (double) b[i]));
            if (diff != 0.0) {
                char msg[320];
                std::snprintf(msg, sizeof(msg), "%s replay %d lane %d (pos0 %d, n_pos %d): max abs diff %.3e", name, r,
                              lane, want.x, want.y, diff);
                fail(msg);
                ok = false;
            }
        }
        std::printf("PASS: %s replay %d (%s): lane A (pos0 %d, n_pos %d) and lane B (pos0 %d, n_pos %d) "
                    "bit-identical\n", name, r, why[r], qa.x, qa.y, qb.x, qb.y);
    }
    if (ok) std::printf("      %s: one capture, %d split%s, two lanes, replayed %d times\n", name, nsplit,
                        nsplit == 1 ? "" : "s", n_rounds);
    check_cuda(cudaGraphExecDestroy(ex), "graph exec destroy");
    check_cuda(cudaGraphDestroy(g), "graph destroy");
}

}  // namespace

int main() {
    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, 0), "device properties");
    std::printf("GPU 0: %s, %d SMs, sm_%d%d\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);
    check_cuda(fnx::chonk_attn_mma_init(), "smem opt-in");

    const cache full(MAXPOS, 0x51eeu);

    // 1. The 32 consecutive positions of the acceptance bar, on a full cache, then a mid-cache window (n_pos not
    //    the cache's length), then a window that fits in one split (no fold at all).
    {
        device_buffer dq = make_q(32, 0x32u);
        compare("32 consecutive positions", full, dq, MAXPOS - 32, MAXPOS, 32,
                fnx::chonk_attn_mma_splits(MAXPOS - 32, MAXPOS, 32));
        compare("32 consecutive positions, dev sized for 2048", full, dq, MAXPOS - 32, MAXPOS, 32,
                fnx::chonk_attn_mma_splits(MAXPOS - 1, MAXPOS, 1));
    }
    compare("32 consecutive, mid-cache n_pos", full, make_q(32, 0x33u), 1000, 1032, 32,
            fnx::chonk_attn_mma_splits(1000, 1032, 32));
    compare("32 consecutive, one split", full, make_q(32, 0x34u), 0, 32, 32, 1);
    compare("single token, one split", full, make_q(1, 0x35u), 64, 65, 1, 1);

    // 2. Latency at three positions, both variants (and the dev form at a graph's frozen split count).
    for (int pos : {64, 1024, MAXPOS - 1}) bench(full, pos);

    // 3. Captured graphs, replayed twice each.
    graph_case("graph, 16 splits", full, 1000, 1001, 2032, 2033, fnx::chonk_attn_mma_splits(MAXPOS - 1, MAXPOS, 1));
    graph_case("graph, 1 split", full, 3, 4, 40, 41, 1);

    if (g_failures != 0) {
        std::printf("%d FAILURE%s\n", g_failures, g_failures == 1 ? "" : "S");
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
