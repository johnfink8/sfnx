// Does CUDA graph capture work on the kernels chonk's forward pass uses, and what does replay buy?
//
// One stream, one card (GPU0), a synthetic 1000-kernel token sequence shaped like the real one: dp4a
// mxfp4 matvecs of 3072x3072 (4.8 MiB of weights, inside V100's 6 MiB L2), the two elementwise ops
// (RMSNorm, sqrelu-clamp), and a ring-style producer/consumer pair whose words carry a 16-bit tag --
// the flag exchange pf_ring/moe use. Every sequence starts with a kernel that bumps a device counter
// and one whose behaviour is read from that counter through a pointer, so a replay picks up new
// argument *values* without any graph update.
//
// A second 1000-kernel sequence of only elementwise/ring work is timed too: the mixed one is dominated
// by the matvecs' GPU time (each dp4a 3072x3072 launch measures ~80 us here), so its replay win is
// small, while the cheap sequence is launch-bound and shows the win a graph actually buys. Both are
// timed plain (1000 cudaLaunchKernel) and as a graph (one cudaGraphLaunch), alternating, plus
// empty-kernel microbenchmarks that isolate pure launch cost, and a table of which runtime calls fail
// inside a capture (synchronize, cudaMalloc, graph launch, uncaptured events, ...).
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 tools/chonk_graph_probe.cu
//            -o /tmp/chonk_graph_probe
// Run:   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_graph_probe
//
// Memory: ~5 MiB of device buffers, well under 1 GiB.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "../src/chonk_elem.cuh"
#include "../src/chonk_mxfp4.cuh"

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "%s:%d  %s -> %s\n", __FILE__, __LINE__, #x,                 \
                         cudaGetErrorString(e_));                                             \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

constexpr int N_EMB  = 3072;              // n_embd, one token's row
constexpr int N_OUT  = 3072;              // dp4a matvec rows
constexpr int N_IN   = 3072;              // dp4a matvec columns (96 blocks of 32)
constexpr int RING_N = 64;                // words a ring exchange moves
constexpr int SEQ    = 1000;              // kernels per synthetic sequence
constexpr int REP    = 30;                // sequences timed per mode

// -- kernels ----------------------------------------------------------------

// The device scalar the whole pattern hangs on: bumped once per sequence, read by k_arg and by both
// ring kernels. A replay therefore sees a different value through the same kernel argument.
__global__ void k_step(int * ctr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *ctr += 1;
    }
}

// Argument that changes per replay without cudaGraphExecKernelNodeSetParams: the *value* pointed to
// changes; out[N_EMB] records the value the kernel actually used, so the host can check it.
__global__ void k_arg(const float * __restrict__ in, float * __restrict__ out, int n, const int * ctr) {
    const int v = *ctr;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = in[i] + (float) v;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[n] = (float) v;
    }
}

// Ring-style flag exchange, the shape kernels.cu's k_ring / s27_ring3.cuh use: the producer stores a
// half plus a 16-bit tag with a volatile write, the consumer spins on the tag (bounded, with an error
// word) and unpacks. Same stream, so the consumer normally finds the tag at once; the flag path is
// what matters for capture (volatile stores and clock64 are both fine to capture).
__global__ void k_ring_prod(unsigned long long * slots, const float * vals, const int * epoch) {
    const unsigned e = (unsigned) *epoch;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < RING_N) {
        const float v = vals[i] + (float) e;
        const unsigned long long w = (unsigned long long) __half_as_ushort(__float2half_rn(v)) |
                                     (unsigned long long) (e & 0xffffu) << 16;
        *(volatile unsigned long long *) &slots[i] = w;
    }
}

__global__ void k_ring_cons(const unsigned long long * slots, float * out, unsigned * err,
                            const int * epoch) {
    const unsigned e = (unsigned) *epoch & 0xffffu;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= RING_N) {
        return;
    }
    unsigned long long w = 0;
    const long long t0 = clock64();
    for (;;) {
        w = *(const volatile unsigned long long *) &slots[i];
        if ((unsigned) (w >> 16) == e) {
            break;
        }
        if (clock64() - t0 > 20000000LL) {  // ~15 ms at 1.3 GHz: never hit in-stream
            atomicOr(err, 1u);
            break;
        }
    }
    out[i] = __half2float(__ushort_as_half((unsigned short) (w & 0xffffu)));
}

__global__ void k_empty() {}

// -- buffers -----------------------------------------------------------------

struct Bufs {
    uint8_t *  w = nullptr;           // mxfp4 weights, N_OUT rows x 96 blocks x 17 B
    void *     xq = nullptr;          // 96 Q8_1 blocks
    float *    y = nullptr;           // N_OUT
    float *    rms_in = nullptr;      // 2 x N_EMB
    float *    rms_w = nullptr;       // N_EMB
    float *    rms_out = nullptr;     // 2 x N_EMB
    float *    sq_in = nullptr;       // N_EMB
    float *    sq_out = nullptr;      // N_EMB
    unsigned long long * slots = nullptr;
    float *    ring_vals = nullptr;   // RING_N
    float *    ring_out = nullptr;    // RING_N
    unsigned * err = nullptr;
    int *      ctr = nullptr;
    float *    arg_in = nullptr;      // N_EMB
    float *    arg_out = nullptr;     // N_EMB + 1
};

size_t alloc(Bufs & b) {
    const size_t wb = (size_t) N_OUT * (N_IN / 32) * 17;
    CK(cudaMalloc(&b.w, wb));
    CK(cudaMalloc(&b.xq, (size_t) (N_IN / 32) * 36));
    CK(cudaMalloc(&b.y, N_OUT * sizeof(float)));
    CK(cudaMalloc(&b.rms_in, 2 * N_EMB * sizeof(float)));
    CK(cudaMalloc(&b.rms_w, N_EMB * sizeof(float)));
    CK(cudaMalloc(&b.rms_out, 2 * N_EMB * sizeof(float)));
    CK(cudaMalloc(&b.sq_in, N_EMB * sizeof(float)));
    CK(cudaMalloc(&b.sq_out, N_EMB * sizeof(float)));
    CK(cudaMalloc(&b.slots, RING_N * sizeof(unsigned long long)));
    CK(cudaMalloc(&b.ring_vals, RING_N * sizeof(float)));
    CK(cudaMalloc(&b.ring_out, RING_N * sizeof(float)));
    CK(cudaMalloc(&b.err, sizeof(unsigned)));
    CK(cudaMalloc(&b.ctr, sizeof(int)));
    CK(cudaMalloc(&b.arg_in, N_EMB * sizeof(float)));
    CK(cudaMalloc(&b.arg_out, (N_EMB + 1) * sizeof(float)));
    return wb + (N_IN / 32) * 36 + (N_OUT + 2 * N_EMB + 2 * N_EMB + 2 * N_EMB + 2 * N_EMB + 2 * N_EMB) * 4 +
           RING_N * (8 + 8) + 8 + (N_EMB + 1) * 4;
}

void fill(Bufs & b) {
    std::vector<uint8_t> w((size_t) N_OUT * (N_IN / 32) * 17);
    for (size_t i = 0; i < w.size(); i += 17) {
        w[i] = 128;  // scale 2^0
        for (int k = 1; k < 17; ++k) {
            w[i + k] = (uint8_t) ((i / 17 * 37 + k * 11) & 0xff);
        }
    }
    std::vector<uint8_t> xq((size_t) (N_IN / 32) * 36);
    for (int k = 0; k < N_IN / 32; ++k) {
        float d = 1.0f / 127.0f;
        std::memcpy(&xq[k * 36], &d, 4);
        for (int j = 0; j < 32; ++j) {
            xq[k * 36 + 4 + j] = (int8_t) (((k * 13 + j * 7) & 0x3f) - 32);
        }
    }
    std::vector<float> rms(2 * N_EMB), rw(N_EMB), sq(N_EMB), ai(N_EMB), vals(RING_N);
    for (int i = 0; i < 2 * N_EMB; ++i) rms[i] = std::sin(0.01f * i);
    for (int i = 0; i < N_EMB; ++i) {
        rw[i] = 0.5f + 0.001f * i;
        sq[i] = std::cos(0.02f * i) * 20.0f;
        ai[i] = 0.25f * std::sin(0.003f * i);
    }
    for (int i = 0; i < RING_N; ++i) vals[i] = 0.5f + i;
    CK(cudaMemcpy(b.w, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.xq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.rms_in, rms.data(), rms.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.rms_w, rw.data(), rw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.sq_in, sq.data(), sq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.ring_vals, vals.data(), vals.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.arg_in, ai.data(), ai.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(b.slots, 0, RING_N * sizeof(unsigned long long)));
    CK(cudaMemset(b.err, 0, sizeof(unsigned)));
    CK(cudaMemset(b.ctr, 0, sizeof(int)));
}

// -- the synthetic sequence --------------------------------------------------

enum Op { STEP, ARGV, MATVEC, ELEM_NORM, ELEM_SQ, RING_P, RING_C };

std::vector<Op> make_schedule() {
    static const Op pat[10] = {MATVEC, MATVEC, MATVEC, ELEM_NORM, ELEM_SQ,
                               MATVEC, MATVEC, MATVEC, RING_P,    RING_C};
    std::vector<Op> s;
    s.reserve(SEQ);
    s.push_back(STEP);
    s.push_back(ARGV);
    for (int i = 0; s.size() < SEQ; ++i) {
        s.push_back(pat[i % 10]);
    }
    return s;
}

inline void launch_one(Op op, cudaStream_t s, Bufs & b) {
    switch (op) {
    case STEP:
        k_step<<<1, 32, 0, s>>>(b.ctr);
        break;
    case ARGV:
        k_arg<<<12, 256, 0, s>>>(b.arg_in, b.arg_out, N_EMB, b.ctr);
        break;
    case MATVEC:
        fnx::mxfp4_matvec_dp4a(b.w, b.xq, b.y, N_OUT, N_IN, s);
        break;
    case ELEM_NORM:
        fnx::elem_rms_norm(b.rms_in, b.rms_w, b.rms_out, 2, N_EMB, fnx::ELEM_EPS, s);
        break;
    case ELEM_SQ:
        fnx::elem_sqrelu_clamp(b.sq_in, b.sq_out, N_EMB, s);
        break;
    case RING_P:
        k_ring_prod<<<1, RING_N, 0, s>>>(b.slots, b.ring_vals, b.ctr);
        break;
    case RING_C:
        k_ring_cons<<<1, RING_N, 0, s>>>(b.slots, b.ring_out, b.err, b.ctr);
        break;
    }
}

void launch_seq(const std::vector<Op> & sched, cudaStream_t s, Bufs & b) {
    for (Op op : sched) {
        launch_one(op, s, b);
    }
}

// -- timing ------------------------------------------------------------------

struct Stat {
    double mean, min, med, max;
};

// min and median are the trustworthy numbers on a card another process shares: a co-tenant burst
// inflates a handful of samples, never the low ones.
Stat stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    return {sum / v.size(), v.front(), v[v.size() / 2], v.back()};
}

double event_ms(cudaStream_t s, const std::function<void()> & body, int reps) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < reps; ++i) body();
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms;
}

// Wall time of one sequence, events around it, stream drained first and after.
double one_seq_ms(cudaStream_t s, const std::function<void()> & one) {
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    one();
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms;
}

// Host cost of submitting a whole sequence's work to an idle stream: minimum of `trials` (the loop is
// CPU-only once the stream's queue is empty, so this is the enqueue cost, not GPU time).
double submit_seq_us(cudaStream_t s, const std::function<void()> & body, int trials) {
    double best = 1e18;
    for (int i = 0; i < trials; ++i) {
        CK(cudaStreamSynchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        body();
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return best;
}

}  // namespace

int main() {
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    int rt = 0, drv = 0;
    CK(cudaRuntimeGetVersion(&rt));
    CK(cudaDriverGetVersion(&drv));
    std::printf("device %d: %s  SMs=%d  L2=%d KiB  runtime %d.%d  driver %d.%d\n", dev, prop.name,
                prop.multiProcessorCount, (int) (prop.l2CacheSize >> 10), rt / 1000, (rt % 1000) / 10,
                drv / 1000, (drv % 1000) / 10);

    Bufs b;
    const size_t bytes = alloc(b);
    fill(b);
    std::printf("device buffers: %.2f MiB\n", (double) bytes / (1024.0 * 1024.0));

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));  // capture needs a non-legacy stream

    const std::vector<Op> sched = make_schedule();
    int counts[7] = {0, 0, 0, 0, 0, 0, 0};
    for (Op op : sched) counts[op]++;
    std::printf("sequence: %zu kernels (step %d, arg %d, matvec dp4a 3072x3072 %d, rmsnorm %d, sqrelu %d, "
                "ring prod %d + cons %d)\n",
                sched.size(), counts[STEP], counts[ARGV], counts[MATVEC], counts[ELEM_NORM],
                counts[ELEM_SQ], counts[RING_P], counts[RING_C]);

    // -- single-kernel cost per type, plain launches (200 each) -----------------
    launch_seq(sched, s, b);  // warm
    CK(cudaStreamSynchronize(s));
    std::printf("\nper-launch cost in-stream (plain cudaLaunchKernel, 200 launches each):\n");
    const Op types[5] = {MATVEC, ELEM_NORM, ELEM_SQ, RING_P, RING_C};
    const char * names[5] = {"matvec dp4a 3072x3072", "rmsnorm rows=2", "sqrelu n=3072",
                             "ring producer", "ring consumer"};
    for (int t = 0; t < 5; ++t) {
        const Op op = types[t];
        launch_one(op, s, b);
        CK(cudaStreamSynchronize(s));
        const double ms = event_ms(s, [&] { launch_one(op, s, b); }, 200);
        std::printf("  %-24s %7.2f us/launch\n", names[t], ms * 1000.0 / 200.0);
    }

    // -- empty-kernel microbenchmark: pure launch overhead ----------------------
    constexpr int NEMPTY = 2000;
    k_empty<<<1, 32, 0, s>>>();
    CK(cudaStreamSynchronize(s));
    double empty_plain_ms = 1e18;
    for (int r = 0; r < 3; ++r) {
        empty_plain_ms = std::min(
            empty_plain_ms, event_ms(s, [&] { for (int i = 0; i < NEMPTY; ++i) k_empty<<<1, 32, 0, s>>>(); }, 1));
    }
    cudaGraph_t g_empty = nullptr;
    cudaGraphExec_t ge_empty = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < NEMPTY; ++i) k_empty<<<1, 32, 0, s>>>();
    CK(cudaStreamEndCapture(s, &g_empty));
    CK(cudaGraphInstantiate(&ge_empty, g_empty, 0ull));
    CK(cudaGraphUpload(ge_empty, s));
    CK(cudaGraphLaunch(ge_empty, s));
    CK(cudaStreamSynchronize(s));
    double empty_graph_ms = 1e18;
    for (int r = 0; r < 3; ++r) {
        empty_graph_ms = std::min(empty_graph_ms, event_ms(s, [&] { CK(cudaGraphLaunch(ge_empty, s)); }, 1));
    }
    size_t empty_nodes = 0;
    CK(cudaGraphGetNodes(g_empty, nullptr, &empty_nodes));
    const double empty_plain_host =
        submit_seq_us(s, [&] { for (int i = 0; i < NEMPTY; ++i) k_empty<<<1, 32, 0, s>>>(); }, 10) / NEMPTY;
    const double empty_graph_host = submit_seq_us(s, [&] { CK(cudaGraphLaunch(ge_empty, s)); }, 10);
    std::printf("\nempty-kernel launch overhead (%d launches, %zu graph nodes, best of 3):\n", NEMPTY, empty_nodes);
    std::printf("  plain : %8.3f ms total  %6.2f us/launch on GPU   host enqueue %6.2f us/launch\n",
                empty_plain_ms, empty_plain_ms * 1000.0 / NEMPTY, empty_plain_host);
    std::printf("  graph : %8.3f ms total  %6.2f us/node   on GPU   host submit  %6.2f us/graph\n",
                empty_graph_ms, empty_graph_ms * 1000.0 / NEMPTY, empty_graph_host);
    std::printf("  saved per launch: %.2f us on GPU (%.2fx), %.2f us of host time\n",
                (empty_plain_ms - empty_graph_ms) * 1000.0 / NEMPTY, empty_plain_ms / empty_graph_ms,
                empty_plain_host - empty_graph_host / NEMPTY);

    // -- capture the real sequence ---------------------------------------------
    double capture_ms = 0;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    {
        const auto t0 = std::chrono::steady_clock::now();
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        launch_seq(sched, s, b);
        CK(cudaStreamEndCapture(s, &g));
        const auto t1 = std::chrono::steady_clock::now();
        capture_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    size_t nodes = 0, edges = 0;
    CK(cudaGraphGetNodes(g, nullptr, &nodes));
    CK(cudaGraphGetEdges(g, nullptr, nullptr, &edges));
    const auto ti0 = std::chrono::steady_clock::now();
    CK(cudaGraphInstantiate(&ge, g, 0ull));
    const auto ti1 = std::chrono::steady_clock::now();
    const double inst_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count();
    std::printf("\ncapture: %.3f ms host, %zu nodes / %zu edges, instantiate %.3f ms\n", capture_ms, nodes,
                edges, inst_ms);

    // warm both paths; keep the epoch counter out of the timing comparison
    launch_seq(sched, s, b);
    CK(cudaStreamSynchronize(s));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));

    // -- plain vs graph wall time, interleaved so clock drift cancels -----------
    std::vector<double> plain, graph;
    for (int r = 0; r < REP; ++r) {
        plain.push_back(one_seq_ms(s, [&] { launch_seq(sched, s, b); }));
        graph.push_back(one_seq_ms(s, [&] { CK(cudaGraphLaunch(ge, s)); }));
    }
    const Stat ps = stats(plain), gs = stats(graph);
    const double plain_host = submit_seq_us(s, [&] { launch_seq(sched, s, b); }, 10);
    const double graph_host = submit_seq_us(s, [&] { CK(cudaGraphLaunch(ge, s)); }, 10);
    const double save = ps.min - gs.min;  // best-case, uncontended by the other tenant
    std::printf("\nsequence wall time, %d sequences each, alternating plain/graph (%zu kernels/sequence):\n", REP,
                sched.size());
    std::printf("  plain : min %7.3f  median %7.3f  mean %7.3f  max %7.3f ms   host enqueue %8.1f us/seq"
                " (%5.2f us/launch)\n",
                ps.min, ps.med, ps.mean, ps.max, plain_host, plain_host / sched.size());
    std::printf("  graph : min %7.3f  median %7.3f  mean %7.3f  max %7.3f ms   host submit  %8.1f us/seq\n",
                gs.min, gs.med, gs.mean, gs.max, graph_host);
    std::printf("  best-case saving %.3f ms/sequence (%.2f%%), %.3fx; host enqueue saved %.1f us/sequence\n", save,
                100.0 * save / ps.min, ps.min / gs.min, plain_host - graph_host);

    // -- launch-bound variant: the same 1000 kernels without the 80 us matvecs ---
    // Everything here is elementwise or ring-flag work (~2-7 us of GPU time), which is where the
    // engine's ~4000 launches actually spend their time budget.
    std::vector<Op> sched_b;
    sched_b.push_back(STEP);
    {
        static const Op cheap[10] = {ELEM_NORM, ELEM_SQ, RING_P, RING_C, ELEM_SQ,
                                     ELEM_NORM, ELEM_SQ, RING_P, RING_C, ELEM_SQ};
        for (int i = 0; sched_b.size() < SEQ; ++i) sched_b.push_back(cheap[i % 10]);
    }
    cudaGraph_t g_b = nullptr;
    cudaGraphExec_t ge_b = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launch_seq(sched_b, s, b);
    CK(cudaStreamEndCapture(s, &g_b));
    CK(cudaGraphInstantiate(&ge_b, g_b, 0ull));
    CK(cudaGraphUpload(ge_b, s));
    CK(cudaGraphLaunch(ge_b, s));
    CK(cudaStreamSynchronize(s));
    std::vector<double> plain_b, graph_b;
    for (int r = 0; r < REP; ++r) {
        plain_b.push_back(one_seq_ms(s, [&] { launch_seq(sched_b, s, b); }));
        graph_b.push_back(one_seq_ms(s, [&] { CK(cudaGraphLaunch(ge_b, s)); }));
    }
    const Stat psb = stats(plain_b), gsb = stats(graph_b);
    int cb[7] = {0, 0, 0, 0, 0, 0, 0};
    for (Op op : sched_b) cb[op]++;
    std::printf("\nlaunch-bound sequence (1000 elementwise/ring kernels, no matvec: %d rmsnorm + %d sqrelu + "
                "%d ring pairs):\n",
                cb[ELEM_NORM], cb[ELEM_SQ], cb[RING_P]);
    std::printf("  plain : min %7.3f  median %7.3f  mean %7.3f ms  (%6.3f us/kernel at median)\n", psb.min,
                psb.med, psb.mean, psb.med * 1000.0 / sched_b.size());
    std::printf("  graph : min %7.3f  median %7.3f  mean %7.3f ms  (%6.3f us/kernel at median)\n", gsb.min,
                gsb.med, gsb.mean, gsb.med * 1000.0 / sched_b.size());
    std::printf("  best-case saving %.3f ms/sequence (%.2f%%), %.3fx\n", psb.min - gsb.min,
                100.0 * (psb.min - gsb.min) / psb.min, psb.min / gsb.min);

    // -- longer shots: 10 sequences per shot, alternating, to expose clock drift --
    const int shot = 10;
    double shot_plain = 0, shot_graph = 0;
    std::printf("  10-sequence shots, alternating (a shared card drifts; per-shot ratios show it):\n");
    for (int r = 0; r < 4; ++r) {
        const double p = event_ms(s, [&] { for (int i = 0; i < shot; ++i) launch_seq(sched, s, b); }, 1);
        const double g = event_ms(s, [&] { for (int i = 0; i < shot; ++i) CK(cudaGraphLaunch(ge, s)); }, 1);
        std::printf("    shot %d: plain %8.3f ms  graph %8.3f ms  (%+.2f%% for graph)\n", r, p, g,
                    100.0 * (g - p) / p);
        shot_plain += p;
        shot_graph += g;
    }
    std::printf("    totals: plain %.3f ms  graph %.3f ms\n", shot_plain, shot_graph);

    // hot-queue enqueue cost: 20000 empty launches with no synchronization in between (the queue
    // saturates and cudaLaunchKernel blocks), versus repeats of a 2000-node graph launch.
    const double hot_plain = event_ms(s, [&] { for (int i = 0; i < 20000; ++i) k_empty<<<1, 32, 0, s>>>(); }, 1);
    const double hot_graph = event_ms(s, [&] { for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge_empty, s)); }, 1);
    const double hot_plain_host =
        submit_seq_us(s, [&] { for (int i = 0; i < 20000; ++i) k_empty<<<1, 32, 0, s>>>(); }, 3) / 20000.0;
    std::printf("  hot-queue 20000 empty launches: %8.3f ms  (%.2f us/launch, host %.2f us) | 20 x 2000-node graph: "
                "%8.3f ms (%.2f us/node)\n",
                hot_plain, hot_plain * 1000.0 / 20000.0, hot_plain_host, hot_graph,
                hot_graph * 1000.0 / 40000.0);

    // -- numerics: graph replay must compute exactly what plain launches did ----
    // The kernels are deterministic and the buffers are not touched between the two paths, so y and the
    // sqrelu output must be bit-identical after a plain sequence and after a graph replay.
    std::vector<float> y_plain(N_OUT), y_graph(N_OUT), sq_plain(N_EMB), sq_graph(N_EMB);
    CK(cudaMemcpy(y_plain.data(), b.y, N_OUT * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sq_plain.data(), b.sq_out, N_EMB * 4, cudaMemcpyDeviceToHost));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(y_graph.data(), b.y, N_OUT * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sq_graph.data(), b.sq_out, N_EMB * 4, cudaMemcpyDeviceToHost));
    const bool y_eq = std::memcmp(y_plain.data(), y_graph.data(), N_OUT * 4) == 0;
    const bool sq_eq = std::memcmp(sq_plain.data(), sq_graph.data(), N_EMB * 4) == 0;
    std::printf("\nbit-identical plain vs graph replay: matvec y %s, sqrelu %s (y[0]=%.9g, sq[0]=%.9g)\n",
                y_eq ? "yes" : "NO", sq_eq ? "yes" : "NO", (double) y_plain[0], (double) sq_plain[0]);

    // -- per-replay argument values --------------------------------------------
    // Reset the counter, run plain once and graph once, then replay the graph repeatedly and read back
    // the value k_arg used (stored in arg_out[N_EMB]).
    // s is a non-blocking stream: a cudaMemset on the legacy stream does not order against it.
    CK(cudaMemsetAsync(b.ctr, 0, sizeof(int), s));
    CK(cudaMemsetAsync(b.slots, 0, RING_N * sizeof(unsigned long long), s));
    CK(cudaMemsetAsync(b.err, 0, sizeof(unsigned), s));
    CK(cudaStreamSynchronize(s));
    launch_seq(sched, s, b);
    CK(cudaStreamSynchronize(s));
    int ctr_plain = 0;
    float seen_plain = 0;
    CK(cudaMemcpy(&ctr_plain, b.ctr, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&seen_plain, b.arg_out + N_EMB, 4, cudaMemcpyDeviceToHost));
    unsigned err = 0;
    CK(cudaMemcpy(&err, b.err, 4, cudaMemcpyDeviceToHost));

    CK(cudaMemsetAsync(b.ctr, 0, sizeof(int), s));
    CK(cudaMemsetAsync(b.slots, 0, RING_N * sizeof(unsigned long long), s));
    CK(cudaStreamSynchronize(s));
    std::vector<float> seen;
    for (int r = 0; r < 9; ++r) {
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        float v = 0;
        CK(cudaMemcpy(&v, b.arg_out + N_EMB, 4, cudaMemcpyDeviceToHost));
        seen.push_back(v);
    }
    CK(cudaMemcpy(&err, b.err, 4, cudaMemcpyDeviceToHost));
    std::printf("\nargument from device memory: plain sequence ctr=%d, k_arg used %.0f; graph replays used",
                ctr_plain, seen_plain);
    for (float v : seen) std::printf(" %.0f", v);
    std::printf("  (ring flag errors: %u)\n", err);

    // Host updates the same device int between replays, with a pinned 4-byte H2D copy on the stream and
    // no cudaGraphExecKernelNodeSetParams: the node re-reads memory, so the new value takes effect.
    int * pin = nullptr;
    CK(cudaHostAlloc(&pin, sizeof(int), cudaHostAllocDefault));
    *pin = 1000;
    CK(cudaMemcpyAsync(b.ctr, pin, sizeof(int), cudaMemcpyHostToDevice, s));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    float seen_pinned = 0;
    CK(cudaMemcpy(&seen_pinned, b.arg_out + N_EMB, 4, cudaMemcpyDeviceToHost));
    std::printf("after a pinned H2D write of ctr=1000 between replays, k_arg used %.0f (expected 1001)\n",
                seen_pinned);
    CK(cudaFreeHost(pin));

    // A pinned H2D memcpyAsync captured as a graph node replays with whatever the host buffer holds at
    // launch time -- the way a per-token scalar gets into a graph without any graph update call.
    {
        int * sh = nullptr;
        CK(cudaHostAlloc(&sh, 4, cudaHostAllocDefault));
        *sh = 42;
        cudaGraph_t gm = nullptr;
        cudaGraphExec_t gem = nullptr;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        CK(cudaMemcpyAsync(b.ctr, sh, 4, cudaMemcpyHostToDevice, s));
        CK(cudaStreamEndCapture(s, &gm));
        CK(cudaGraphInstantiate(&gem, gm, 0ull));
        CK(cudaGraphLaunch(gem, s));
        CK(cudaStreamSynchronize(s));
        int g1 = 0, g2 = 0;
        CK(cudaMemcpy(&g1, b.ctr, 4, cudaMemcpyDeviceToHost));
        *sh = 43;
        CK(cudaGraphLaunch(gem, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(&g2, b.ctr, 4, cudaMemcpyDeviceToHost));
        std::printf("captured pinned H2D memcpy node: replay 1 set ctr=%d, host buffer 43 -> replay 2 set ctr=%d\n",
                    g1, g2);
        CK(cudaGraphExecDestroy(gem));
        CK(cudaGraphDestroy(gm));
        CK(cudaFreeHost(sh));
    }

    // -- multi-stream fork/join under capture ----------------------------------
    // The engine's own shape: two independent kernels that may overlap, joined by an event pair. Capture
    // only accepts this if every forked stream rejoins before EndCapture.
    cudaStream_t s2;
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    cudaEvent_t f0, f1;
    CK(cudaEventCreateWithFlags(&f0, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&f1, cudaEventDisableTiming));
    auto fork_body = [&] {
        CK(cudaEventRecord(f0, s));
        CK(cudaStreamWaitEvent(s2, f0, 0));
        fnx::mxfp4_matvec_dp4a(b.w, b.xq, b.y, N_OUT, N_IN, s);
        fnx::elem_sqrelu_clamp(b.sq_in, b.sq_out, N_EMB, s2);
        CK(cudaEventRecord(f1, s2));
        CK(cudaStreamWaitEvent(s, f1, 0));
    };
    fork_body();
    CK(cudaStreamSynchronize(s));
    const double fork_plain_ms = event_ms(s, fork_body, 100);
    cudaGraph_t g_fork = nullptr;
    cudaGraphExec_t ge_fork = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    fork_body();
    CK(cudaStreamEndCapture(s, &g_fork));
    size_t fork_nodes = 0;
    CK(cudaGraphGetNodes(g_fork, nullptr, &fork_nodes));
    CK(cudaGraphInstantiate(&ge_fork, g_fork, 0ull));
    CK(cudaGraphLaunch(ge_fork, s));
    CK(cudaStreamSynchronize(s));
    const double fork_graph_ms = event_ms(s, [&] { CK(cudaGraphLaunch(ge_fork, s)); }, 100);
    std::printf("\nmulti-stream fork/join (matvec on A || sqrelu on B), 100x: plain %7.3f ms  graph %7.3f ms  "
                "(%zu nodes)  %.2fx\n",
                fork_plain_ms, fork_graph_ms, fork_nodes, fork_plain_ms / fork_graph_ms);

    // Host cost of one cudaGraphLaunch grows with the node count (V100 has no device-side graph launch;
    // that needs sm_90+), so measure it for a 1-node, the 1000-node and the 2000-node graph.
    const double sub_1 = submit_seq_us(s, [&] { CK(cudaGraphLaunch(ge_fork, s)); }, 20);
    const double sub_seq = submit_seq_us(s, [&] { CK(cudaGraphLaunch(ge, s)); }, 20);
    const double sub_2000 = submit_seq_us(s, [&] { CK(cudaGraphLaunch(ge_empty, s)); }, 20);
    std::printf("graph launch host cost: %zu nodes %.1f us (%.2f us/node) | %zu nodes %.1f us (%.2f us/node) | "
                "%zu nodes %.1f us (%.2f us/node)\n",
                fork_nodes, sub_1, sub_1 / fork_nodes, nodes, sub_seq, sub_seq / nodes, empty_nodes, sub_2000,
                sub_2000 / empty_nodes);

    // -- capture constraints: what fails inside a capture -----------------------
    // Each case begins a capture on the non-blocking stream, makes one call, then ends the capture and
    // reports what the call and EndCapture returned.
    std::printf("\ncapture constraints (inside = the call's own return, end = cudaStreamEndCapture):\n");

    cudaGraphExec_t ge_trivial = nullptr;
    cudaGraph_t g_trivial = nullptr;
    {
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        k_empty<<<1, 32, 0, s>>>();
        CK(cudaStreamEndCapture(s, &g_trivial));
        CK(cudaGraphInstantiate(&ge_trivial, g_trivial, 0ull));
    }
    auto recovery = [&] {
        cudaGraph_t gt = nullptr;
        cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        k_empty<<<1, 32, 0, s>>>();
        e = cudaStreamEndCapture(s, &gt);
        if (e == cudaSuccess) {
            cudaGraphExec_t ne = nullptr;
            e = cudaGraphInstantiate(&ne, gt, 0ull);
            if (e == cudaSuccess) {
                if (ge_trivial) CK(cudaGraphExecDestroy(ge_trivial));
                ge_trivial = ne;
            }
            CK(cudaGraphDestroy(gt));
        }
        return e;
    };

    auto inside = [&](const char * label, const std::function<cudaError_t()> & body) {
        (void) cudaGetLastError();
        cudaError_t be = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (be != cudaSuccess) {
            std::printf("  %-46s begin=%s\n", label, cudaGetErrorString(be));
            return;
        }
        const cudaError_t in = body();
        (void) cudaGetLastError();  // clear whatever the body left sticky
        cudaGraph_t gg = nullptr;
        const cudaError_t en = cudaStreamEndCapture(s, &gg);
        if (gg) CK(cudaGraphDestroy(gg));
        const cudaError_t rec = recovery();
        std::printf("  %-46s inside=%-34s end=%-34s recovery=%s\n", label, cudaGetErrorString(in),
                    cudaGetErrorString(en), cudaGetErrorString(rec));
    };

    // legacy default stream cannot be captured at all
    {
        cudaError_t e = cudaStreamBeginCapture(0, cudaStreamCaptureModeThreadLocal);
        std::printf("  %-46s begin=%s\n", "begin capture on legacy default stream", cudaGetErrorString(e));
        (void) cudaGetLastError();
    }
    // an event recorded outside the capture, for the cross-stream wait case
    cudaEvent_t outer = nullptr;
    CK(cudaEventCreateWithFlags(&outer, cudaEventDisableTiming));
    CK(cudaEventRecord(outer, s));
    CK(cudaStreamSynchronize(s));
    inside("cudaStreamSynchronize(stream)", [&] { return cudaStreamSynchronize(s); });
    inside("cudaDeviceSynchronize()", [&] { return cudaDeviceSynchronize(); });
    inside("cudaMalloc(64)", [&] { void * p = nullptr; return cudaMalloc(&p, 64); });
    inside("cudaMemcpy sync H2D", [&] {
        int h = 7;
        return cudaMemcpy(b.ctr, &h, 4, cudaMemcpyHostToDevice);
    });
    int * hp = nullptr;
    CK(cudaHostAlloc(&hp, 4, cudaHostAllocDefault));
    *hp = 11;
    inside("cudaMemcpyAsync pageable H2D", [&] {
        static int h = 9;
        return cudaMemcpyAsync(b.ctr, &h, 4, cudaMemcpyHostToDevice, s);
    });
    inside("cudaMemcpyAsync pinned H2D", [&] { return cudaMemcpyAsync(b.ctr, hp, 4, cudaMemcpyHostToDevice, s); });
    inside("cudaMemsetAsync", [&] { return cudaMemsetAsync(b.ctr, 0, 4, s); });
    inside("cudaEventRecord(disableTiming)", [&] { return cudaEventRecord(f0, s); });
    inside("cudaEventRecord(timing event)", [&] {
        static cudaEvent_t et = nullptr;
        if (!et) CK(cudaEventCreate(&et));
        return cudaEventRecord(et, s);
    });
    inside("cudaEventSynchronize", [&] { return cudaEventSynchronize(f0); });
    inside("cudaStreamWaitEvent on outer event", [&] { return cudaStreamWaitEvent(s, outer, 0); });
    inside("cudaGraphLaunch", [&] { return cudaGraphLaunch(ge_trivial, s); });
    inside("cudaGraphInstantiate of a ready graph", [&] {
        cudaGraphExec_t ge2 = nullptr;
        const cudaError_t r = cudaGraphInstantiate(&ge2, g_trivial, 0ull);
        if (r == cudaSuccess) CK(cudaGraphExecDestroy(ge2));
        return r;
    });
    inside("cudaGetLastError (harmless)", [&] { (void) cudaGetLastError(); return cudaSuccess; });
    inside("cudaStreamSynchronize(other stream s2)", [&] { return cudaStreamSynchronize(s2); });
    inside("cudaLaunchHostFunc", [&] { return cudaLaunchHostFunc(s, [](void *) {}, nullptr); });
    inside("cudaMallocAsync(512) from the default pool", [&] {
        static void * p = nullptr;
        const cudaError_t r = cudaMallocAsync(&p, 512, s);
        if (r == cudaSuccess) CK(cudaFreeAsync(p, s));
        return r;
    });

    // same sync memcpy, but in Global mode: any synchronizing call anywhere is refused
    {
        (void) cudaGetLastError();
        const cudaError_t be = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
        int h = 5;
        const cudaError_t in = cudaMemcpy(b.ctr, &h, 4, cudaMemcpyHostToDevice);
        (void) cudaGetLastError();
        cudaGraph_t gg = nullptr;
        const cudaError_t en = cudaStreamEndCapture(s, &gg);
        if (gg) CK(cudaGraphDestroy(gg));
        std::printf("  %-46s inside=%-34s end=%s\n", "Global mode: cudaMemcpy sync H2D (stream 0)",
                    cudaGetErrorString(in), cudaGetErrorString(en));
        (void) recovery();
    }

    // A synchronizing cudaMemcpy on the legacy stream "succeeds" during capture but is not a node: the
    // copy happens host-side and replay does not repeat it. Proof: reset the target after capture, launch
    // the graph, and the value stays reset.
    {
        (void) cudaGetLastError();
        cudaGraph_t gc = nullptr;
        cudaGraphExec_t gec = nullptr;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        int h = 123;
        const cudaError_t mc = cudaMemcpy(b.ctr, &h, 4, cudaMemcpyHostToDevice);  // legacy stream
        const cudaError_t ec = cudaStreamEndCapture(s, &gc);
        size_t nn = 0;
        CK(cudaGraphGetNodes(gc, nullptr, &nn));
        CK(cudaGraphInstantiate(&gec, gc, 0ull));
        CK(cudaMemsetAsync(b.ctr, 0, 4, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaGraphLaunch(gec, s));
        CK(cudaStreamSynchronize(s));
        int got = -1;
        CK(cudaMemcpy(&got, b.ctr, 4, cudaMemcpyDeviceToHost));
        std::printf("  %-46s memcpy=%s end=%s nodes=%zu, replay leaves ctr=%d (a node would set 123)\n",
                    "sync memcpy during capture is not a node", cudaGetErrorString(mc),
                    cudaGetErrorString(ec), nn, got);
        CK(cudaGraphExecDestroy(gec));
        CK(cudaGraphDestroy(gc));
    }

    // fork that never rejoins
    {
        (void) cudaGetLastError();
        cudaError_t be = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (be == cudaSuccess) {
            CK(cudaEventRecord(f0, s));
            CK(cudaStreamWaitEvent(s2, f0, 0));
            k_empty<<<1, 32, 0, s2>>>();  // s2 never waits on s again
            cudaGraph_t ga = nullptr, gb = nullptr;
            const cudaError_t ea = cudaStreamEndCapture(s, &ga);
            const cudaError_t eb = cudaStreamEndCapture(s2, &gb);
            if (ga) CK(cudaGraphDestroy(ga));
            if (gb) CK(cudaGraphDestroy(gb));
            const cudaError_t rec = recovery();
            std::printf("  %-46s end(A)=%-34s end(B)=%-34s recovery=%s\n", "fork without join", 
                        cudaGetErrorString(ea), cudaGetErrorString(eb), cudaGetErrorString(rec));
        }
    }

    // capture modes
    for (int m = 0; m < 3; ++m) {
        const cudaStreamCaptureMode mode = m == 0   ? cudaStreamCaptureModeThreadLocal
                                           : m == 1 ? cudaStreamCaptureModeGlobal
                                                    : cudaStreamCaptureModeRelaxed;
        const char * nm = m == 0 ? "ThreadLocal" : m == 1 ? "Global" : "Relaxed";
        cudaGraph_t gm = nullptr;
        CK(cudaStreamBeginCapture(s, mode));
        launch_seq(sched, s, b);
        const cudaError_t e = cudaStreamEndCapture(s, &gm);
        size_t n = 0;
        if (gm) {
            CK(cudaGraphGetNodes(gm, nullptr, &n));
            CK(cudaGraphDestroy(gm));
        }
        std::printf("  capture mode %-44s end=%s (%zu nodes)\n", nm, cudaGetErrorString(e), n);
    }

    // -- summary ---------------------------------------------------------------
    {
        const double dispatch = (empty_plain_ms - empty_graph_ms) * 1000.0 / NEMPTY;
        const double mix_per = save * 1000.0 / sched.size();
        const double cheap_per = (psb.min - gsb.min) * 1000.0 / sched_b.size();
        std::printf("\nsummary (best-case samples, quiet card):\n");
        std::printf("  plain: %.2f us/launch dispatch, %.2f us host enqueue; graph: %.2f us/node dispatch, "
                    "%.2f us/node submit\n",
                    empty_plain_ms * 1000.0 / NEMPTY, empty_plain_host, empty_graph_ms * 1000.0 / NEMPTY,
                    empty_graph_host / empty_nodes);
        std::printf("  1000-kernel mix: %.3f ms saved (%.2f us/launch visible)\n", save, mix_per);
        std::printf("  1000 cheap kernels: %.3f ms saved (%.2f us/launch visible)\n", psb.min - gsb.min,
                    cheap_per);
        std::printf("  projected on the engine's ~4000 launches: %.2f-%.2f ms of GPU time saved, %.1f ms less "
                    "host enqueue work\n",
                    4000.0 * mix_per / 1000.0, 4000.0 * dispatch / 1000.0,
                    4000.0 * (plain_host - graph_host) / sched.size() / 1000.0);
    }

    // -- done -------------------------------------------------------------------
    CK(cudaGraphExecDestroy(ge_b));
    CK(cudaGraphDestroy(g_b));
    if (ge_trivial != nullptr) {
        const cudaError_t e = cudaGraphExecDestroy(ge_trivial);
        std::printf("destroy of the recovered exec: %s\n", cudaGetErrorString(e));
    }
    CK(cudaGraphDestroy(g_trivial));
    CK(cudaEventDestroy(outer));
    CK(cudaFreeHost(hp));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaGraphExecDestroy(ge_empty));
    CK(cudaGraphDestroy(g_empty));
    CK(cudaGraphExecDestroy(ge_fork));
    CK(cudaGraphDestroy(g_fork));
    CK(cudaStreamDestroy(s2));
    CK(cudaStreamDestroy(s));
    CK(cudaEventDestroy(f0));
    CK(cudaEventDestroy(f1));
    CK(cudaFree(b.w));
    CK(cudaFree(b.xq));
    CK(cudaFree(b.y));
    CK(cudaFree(b.rms_in));
    CK(cudaFree(b.rms_w));
    CK(cudaFree(b.rms_out));
    CK(cudaFree(b.sq_in));
    CK(cudaFree(b.sq_out));
    CK(cudaFree(b.slots));
    CK(cudaFree(b.ring_vals));
    CK(cudaFree(b.ring_out));
    CK(cudaFree(b.err));
    CK(cudaFree(b.ctr));
    CK(cudaFree(b.arg_in));
    CK(cudaFree(b.arg_out));
    return 0;
}
