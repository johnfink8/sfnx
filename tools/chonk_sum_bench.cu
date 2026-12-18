// How much of the cross-card sum's per-token cost disappears when the add is fused into the consumer.
//
// The reference 2-card forward's sum_across() waits for both cards, stages each card's 12 KB partial
// (N = 3072 floats) through the pinned host, adds on the host and copies the total back.  The
// stream-side alternative measured here is the same shape without the host: a fork event on the
// producing stream, a wait on the consumer stream, a 12 KB device-to-device peer-style copy and add,
// and a join event back.  This bench emulates two cards as two device buffers on one card (GPU0) so
// the sync/copy cost can be measured without touching GPUs 1-2.  Both shapes are timed against the
// fused consumer:
//
//   current: record fork on s0 -> s1 waits -> memcpy D2D 12 KB -> add kernel on s1 -> record join
//            on s1 -> s0 waits join.  One fork/join pair and one copy-engine transfer per sum.
//   fused:   add kernel on s0 reading partial A and partial B and writing the result.  No copy, no
//            event, the only dependency is stream order.
//
// Each variant runs 1000 iterations between two cuda events; 68 sums per token (the assignment's
// count) scale the result to ms/token.  The bench cannot emulate the cross-card producer wait that
// makes each real sum a barrier, so it measures only the sync/copy/add/event harness around it.
//
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 \
//       -o /tmp/chonk_sum_bench tools/chonk_sum_bench.cu
//   CUDA_VISIBLE_DEVICES=0 /tmp/chonk_sum_bench
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                         \
    do {                                                                                              \
        cudaError_t e_ = (x);                                                                         \
        if (e_ != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));    \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

static constexpr int N = 3072;                 // floats in a cross-card partial: 12 KiB
static constexpr int BYTES = N * sizeof(float);
static constexpr int ITERS = 1000;
static constexpr int SUMS_PER_TOKEN = 68;      // one mixer + one FFN sum per layer
static constexpr int REPEATS = 5;

__global__ void vadd(const float* a, const float* b, float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        out[i] = a[i] + b[i];
}

// fork/join only, no transfer: the event round trip's floor
static double bench_events(cudaStream_t s0, cudaStream_t s1, cudaEvent_t fork, cudaEvent_t join) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (int r = 0; r < 2; ++r) {   // warmup
        CK(cudaEventRecord(fork, s0));
        CK(cudaStreamWaitEvent(s1, fork, 0));
        CK(cudaEventRecord(join, s1));
        CK(cudaStreamWaitEvent(s0, join, 0));
    }
    CK(cudaEventRecord(t0, s0));
    for (int i = 0; i < ITERS; ++i) {
        CK(cudaEventRecord(fork, s0));
        CK(cudaStreamWaitEvent(s1, fork, 0));
        CK(cudaEventRecord(join, s1));
        CK(cudaStreamWaitEvent(s0, join, 0));
    }
    CK(cudaEventRecord(t1, s0));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return ms * 1000.0 / ITERS;   // us per sum
}

// 12 KiB D2D copy only (the peer transfer emulated on one card)
static double bench_copy(cudaStream_t s1, const float* src, float* dst) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (int r = 0; r < 2; ++r) CK(cudaMemcpyAsync(dst, src, BYTES, cudaMemcpyDeviceToDevice, s1));
    CK(cudaEventRecord(t0, s1));
    for (int i = 0; i < ITERS; ++i) CK(cudaMemcpyAsync(dst, src, BYTES, cudaMemcpyDeviceToDevice, s1));
    CK(cudaEventRecord(t1, s1));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return ms * 1000.0 / ITERS;
}

// add kernel only, one stream, no events
static double bench_add(cudaStream_t s, const float* a, const float* b, float* out) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (int r = 0; r < 2; ++r) vadd<<<12, 256, 0, s>>>(a, b, out);
    CK(cudaEventRecord(t0, s));
    for (int i = 0; i < ITERS; ++i) vadd<<<12, 256, 0, s>>>(a, b, out);
    CK(cudaEventRecord(t1, s));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return ms * 1000.0 / ITERS;
}

// the current pattern: fork -> (wait) copy + add on the second stream -> join -> (wait)
static double bench_current(cudaStream_t s0, cudaStream_t s1, const float* a, const float* b, float* stage,
                            float* out, cudaEvent_t fork, cudaEvent_t join) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (int r = 0; r < 2; ++r) {   // warmup
        CK(cudaEventRecord(fork, s0));
        CK(cudaStreamWaitEvent(s1, fork, 0));
        CK(cudaMemcpyAsync(stage, a, BYTES, cudaMemcpyDeviceToDevice, s1));
        vadd<<<12, 256, 0, s1>>>(stage, b, out);
        CK(cudaEventRecord(join, s1));
        CK(cudaStreamWaitEvent(s0, join, 0));
    }
    CK(cudaEventRecord(t0, s0));
    for (int i = 0; i < ITERS; ++i) {
        CK(cudaEventRecord(fork, s0));
        CK(cudaStreamWaitEvent(s1, fork, 0));
        CK(cudaMemcpyAsync(stage, a, BYTES, cudaMemcpyDeviceToDevice, s1));
        vadd<<<12, 256, 0, s1>>>(stage, b, out);
        CK(cudaEventRecord(join, s1));
        CK(cudaStreamWaitEvent(s0, join, 0));
    }
    CK(cudaEventRecord(t1, s0));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return ms * 1000.0 / ITERS;
}

// fused: one kernel on one stream reads both partials; no copy and no cross-stream event
static double bench_fused(cudaStream_t s0, const float* a, const float* b, float* out) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (int r = 0; r < 2; ++r) vadd<<<12, 256, 0, s0>>>(a, b, out);
    CK(cudaEventRecord(t0, s0));
    for (int i = 0; i < ITERS; ++i) vadd<<<12, 256, 0, s0>>>(a, b, out);
    CK(cudaEventRecord(t1, s0));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return ms * 1000.0 / ITERS;
}

// the forward's actual sum_across() shape with two fake cards on one device: per-card stream sync,
// blocking 12 KiB D2H, the host add, and a blocking 12 KiB H2D back to each card
static double bench_hostsum(cudaStream_t s0, cudaStream_t s1, float* upd0, float* upd1, float* hpart0,
                            float* hpart1, float* hsum) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    auto one = [&] {
        CK(cudaStreamSynchronize(s0));
        CK(cudaStreamSynchronize(s1));
        CK(cudaMemcpy(hpart0, upd0, BYTES, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hpart1, upd1, BYTES, cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) hsum[i] = hpart0[i] + hpart1[i];
        CK(cudaMemcpy(upd0, hsum, BYTES, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(upd1, hsum, BYTES, cudaMemcpyHostToDevice));
    };
    for (int r = 0; r < 2; ++r) one();   // warmup
    CK(cudaEventRecord(t0, s0));
    for (int i = 0; i < ITERS; ++i) one();
    CK(cudaEventRecord(t1, s0));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return ms * 1000.0 / ITERS;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <typename F>
static double run_repeats(F fn, int reps) {
    std::vector<double> us;
    for (int r = 0; r < reps; ++r) us.push_back(fn());
    return median(us);
}

int main() {
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));

    float *a = nullptr, *b = nullptr, *stage = nullptr, *out = nullptr;
    float *upd0 = nullptr, *upd1 = nullptr;
    CK(cudaMalloc(&a, BYTES));
    CK(cudaMalloc(&b, BYTES));
    CK(cudaMalloc(&stage, BYTES));
    CK(cudaMalloc(&out, BYTES));
    CK(cudaMalloc(&upd0, BYTES));
    CK(cudaMalloc(&upd1, BYTES));
    float *hpart0 = nullptr, *hpart1 = nullptr, *hsum = nullptr;
    CK(cudaMallocHost(&hpart0, BYTES));
    CK(cudaMallocHost(&hpart1, BYTES));
    CK(cudaMallocHost(&hsum, BYTES));
    // a[i] = 1, b[i] = 2 -> out[i] = 3
    {
        std::vector<float> ha(N, 1.0f), hb(N, 2.0f);
        CK(cudaMemcpy(a, ha.data(), BYTES, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b, hb.data(), BYTES, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(upd0, ha.data(), BYTES, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(upd1, hb.data(), BYTES, cudaMemcpyHostToDevice));
    }

    cudaStream_t s0, s1;
    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    cudaEvent_t fork, join;
    CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));

    // correctness of both paths: out must be a + b
    vadd<<<12, 256, 0, s0>>>(a, b, out);
    CK(cudaStreamSynchronize(s0));
    std::vector<float> h(N);
    CK(cudaMemcpy(h.data(), out, BYTES, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (float v : h) ok = ok && v == 3.0f;
    CK(cudaMemset(out, 0, BYTES));
    CK(cudaEventRecord(fork, s0));
    CK(cudaStreamWaitEvent(s1, fork, 0));
    CK(cudaMemcpyAsync(stage, a, BYTES, cudaMemcpyDeviceToDevice, s1));
    vadd<<<12, 256, 0, s1>>>(stage, b, out);
    CK(cudaEventRecord(join, s1));
    CK(cudaStreamWaitEvent(s0, join, 0));
    CK(cudaStreamSynchronize(s0));
    CK(cudaMemcpy(h.data(), out, BYTES, cudaMemcpyDeviceToHost));
    for (float v : h) ok = ok && v == 3.0f;
    // the host path writes the total back to both cards
    CK(cudaStreamSynchronize(s0));
    CK(cudaStreamSynchronize(s1));
    CK(cudaMemcpy(hpart0, upd0, BYTES, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hpart1, upd1, BYTES, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i) hsum[i] = hpart0[i] + hpart1[i];
    for (int i = 0; i < N; ++i) ok = ok && hsum[i] == 3.0f;
    std::printf("correctness: %s (out == a + b on all paths)\n", ok ? "ok" : "FAILED");
    CK(cudaMemset(upd0, 0, BYTES));
    CK(cudaMemset(upd1, 0, BYTES));

    // medians of five 1000-iteration runs
    double ev_us = run_repeats([&] { return bench_events(s0, s1, fork, join); }, REPEATS);
    double cp_us = run_repeats([&] { return bench_copy(s1, a, stage); }, REPEATS);
    double ad_us = run_repeats([&] { return bench_add(s0, a, b, out); }, REPEATS);
    double cu_us = run_repeats([&] { return bench_current(s0, s1, a, b, stage, out, fork, join); }, REPEATS);
    double fu_us = run_repeats([&] { return bench_fused(s0, a, b, out); }, REPEATS);
    double ho_us = run_repeats([&] { return bench_hostsum(s0, s1, upd0, upd1, hpart0, hpart1, hsum); }, REPEATS);

    std::printf("device %d: %s, %d floats = %d B per partial, %d iterations, median of %d runs\n", dev,
                prop.name, N, BYTES, ITERS, REPEATS);
    std::printf("  event fork/join only      %8.3f us/sum   %7.2f ms/token\n", ev_us, ev_us * SUMS_PER_TOKEN / 1000.0);
    std::printf("  12 KiB D2D copy only      %8.3f us/sum   %7.2f ms/token\n", cp_us, cp_us * SUMS_PER_TOKEN / 1000.0);
    std::printf("  add kernel only           %8.3f us/sum   %7.2f ms/token\n", ad_us, ad_us * SUMS_PER_TOKEN / 1000.0);
    std::printf("  current: event+copy+add   %8.3f us/sum   %7.2f ms/token\n", cu_us, cu_us * SUMS_PER_TOKEN / 1000.0);
    std::printf("  fused: add on one stream  %8.3f us/sum   %7.2f ms/token\n", fu_us, fu_us * SUMS_PER_TOKEN / 1000.0);
    std::printf("  saving                    %8.3f us/sum   %7.2f ms/token (%.1f%% of current)\n",
                cu_us - fu_us, (cu_us - fu_us) * SUMS_PER_TOKEN / 1000.0, 100.0 * (cu_us - fu_us) / cu_us);
    std::printf("  host-staged sum_across    %8.3f us/sum   %7.2f ms/token\n", ho_us, ho_us * SUMS_PER_TOKEN / 1000.0);
    std::printf("  saving vs host path       %8.3f us/sum   %7.2f ms/token (%.1f%% of host path)\n",
                ho_us - fu_us, (ho_us - fu_us) * SUMS_PER_TOKEN / 1000.0, 100.0 * (ho_us - fu_us) / ho_us);
    // The 31 ms attributed to the sums is a per-sum barrier: cudaStreamSynchronize waits for the other card's
    // producer, and a fused add still needs that wait before it can read partial B.  One card cannot emulate
    // the cross-card producer wait, so only the harness part (sync/copy/add/event) is measured here.
    std::printf("  of the 31.0 ms/token: event+copy+add harness %.2f ms removable, host-staged harness %.2f ms removable;\n"
                "  the remaining %.2f-%.2f ms is the producer wait inside each sum's barrier and does not go away.\n",
                (cu_us - fu_us) * SUMS_PER_TOKEN / 1000.0, (ho_us - fu_us) * SUMS_PER_TOKEN / 1000.0,
                31.0 - (ho_us - fu_us) * SUMS_PER_TOKEN / 1000.0, 31.0 - (cu_us - fu_us) * SUMS_PER_TOKEN / 1000.0);

    CK(cudaEventDestroy(fork));
    CK(cudaEventDestroy(join));
    CK(cudaStreamDestroy(s0));
    CK(cudaStreamDestroy(s1));
    CK(cudaFree(a));
    CK(cudaFree(b));
    CK(cudaFree(stage));
    CK(cudaFree(out));
    CK(cudaFree(upd0));
    CK(cudaFree(upd1));
    CK(cudaFreeHost(hpart0));
    CK(cudaFreeHost(hpart1));
    CK(cudaFreeHost(hsum));
    return 0;
}
