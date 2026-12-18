// Whole-token CUDA graph capture for NemoChonk's dense forward (pos < CHONK_ATTN_MAXPOS = 2048).
//
// The decode path is already shaped for a graph: every value a token's kernels depend on lives in device memory, so
// a replay picks up the new token without cudaGraphExecUpdate or any node-parameter rewrite.
//
//   pos         chonk_attn_step_dev reads it from device memory (the dense attention path; the DSA branch is above
//               CHONK_ATTN_MAXPOS and is not capturable, see below)
//   ids, wts    chonk_router writes them on the device; moe_fused reads them there
//   GDN gates   CardState::gdp_gates holds the per-layer dt/a rows the ctor uploaded once
//   MoE tickets moe_up_act_kernel zeroes them on every call (no memset, no D2H)
//   embed/head  the token's row comes in by an async H2D from a pinned host buffer whose address never changes
//
// What is left is the host side of Forward::token, which capture refuses or silently freezes. Each line is the call
// the harness (tools/chonk_graph_test.cu) puts inside a capture and reports:
//
//   where                                   call                                  capture  fix
//   Forward::sync() (2x/token)              cudaStreamSynchronize                 refused  drop it: stream order is
//                                                                                            the dependency
//   Forward::sum_across (no peer)           cudaEventSynchronize, host add, H2D    refused  the peer ring path
//                                                                                            (already device-side)
//   Forward::attn_mix, DSA branch           cudaMemcpyAsync(D2H)+stream sync      refused  dense path never takes it;
//                                                                                            DSA needs a device-side
//                                                                                            count + a fixed max grid
//   quant_act's first call                  cudaMalloc                            refused  allocate in the ctor
//   chonk_router's first call               cudaMalloc (static scratch)           refused  warm it once before capture
//   Forward::reset()                        cudaMemset (sync)                     refused  cudaMemsetAsync, outside
//                                                                                            the captured region
//   Forward::logits/put/where               cudaMemcpy (sync D2H)                 refused  after the replay; keep
//                                                                                            dump/trace off while
//                                                                                            capturing
//   Forward::sum_across, peer ring          tag_ = ++tag_ (host), slot = tag&1     FROZEN   one unsigned counter in
//                                                                                            device memory, bumped
//                                                                                            inside k_ring_sum
//   cudaStreamBeginCapture(0, ...)          legacy default stream                 refused  a stream from
//                                                                                            cudaStreamCreate[WithFlags]
//   two cards in one graph                  kernels on both cards' streams        refused  one graph per card, each
//                                                                                            on its own stream, launched
//                                                                                            together (the ring is the
//                                                                                            only cross-card dependency)
//
// The ring is the one place a captured token is not just "the same launches replayed": the tag has to keep advancing
// on the device (a frozen tag makes the peer's flag check pass on stale data) and each graph's ring kernel spins
// until the peer card's kernel publishes, so both cards' graphs must be launched for every token. The unbounded
// `while (*peer_flag != tag)` in chonk_forward.cu's k_ring_sum also turns a lost peer into a hung card; a clock64
// bound with an error word (as here) makes that a failure instead.
//
// Usage (one TokenGraph per card, both launched per token):
//
//   fnx::chonk::TokenGraph g[2];
//   for (int c = 0; c < 2; ++c) {
//       cudaSetDevice(dev[c]);
//       cudaError_t e = g[c].capture(stream[c], [&] { issue_token(c); });   // no host sync inside
//       ...
//       g[c].upload(stream[c]);
//   }
//   // per token: write the pinned embedding/pos, then
//   for (int c = 0; c < 2; ++c) { cudaSetDevice(dev[c]); g[c].launch(stream[c]); }
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>

#include <cuda_runtime.h>

namespace fnx::chonk {

// One stream's whole-token graph: capture a body that issues only kernels/memcpys on `stream`, instantiate it, replay
// it. The graph owns nothing it was launched with, so every buffer the captured body touched must outlive it.
struct TokenGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    size_t nodes = 0;
    size_t edges = 0;
    double capture_ms = 0;      // BeginCapture .. EndCapture, host time
    double instantiate_ms = 0;  // cudaGraphInstantiate, host time

    bool valid() const { return exec != nullptr; }

    // Captures everything body() issues on `stream`. ThreadLocal mode: another thread's stream (a second card's) is
    // not dragged in, which is what lets two cards be captured from two threads at once. The body must not
    // synchronize, allocate, or read a device value back to the host: any of those fails inside (and returns the
    // error here) or, worse, is captured as a frozen host constant.
    cudaError_t capture(cudaStream_t stream, const std::function<void()>& body) {
        destroy();
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        body();
        e = cudaGetLastError();  // a call the capture refused leaves its own error here
        if (e != cudaSuccess) {  // end (and drop) the capture so the stream is usable again
            cudaGraph_t bad = nullptr;
            (void) cudaStreamEndCapture(stream, &bad);
            if (bad != nullptr) cudaGraphDestroy(bad);
            (void) cudaGetLastError();
            return e;
        }
        e = cudaStreamEndCapture(stream, &graph);
        capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (e != cudaSuccess) {
            graph = nullptr;
            return e;
        }
        if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) nodes = 0;
        if (cudaGraphGetEdges(graph, nullptr, nullptr, &edges) != cudaSuccess) edges = 0;
        const auto t1 = std::chrono::steady_clock::now();
        e = cudaGraphInstantiate(&exec, graph, 0ull);
        instantiate_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        if (e != cudaSuccess) {
            exec = nullptr;
            return e;
        }
        return cudaSuccess;
    }

    // Optional but cheaper on the first replay: stage the graph's instructions before it is needed.
    cudaError_t upload(cudaStream_t stream) const {
        return exec != nullptr ? cudaGraphUpload(exec, stream) : cudaErrorInvalidValue;
    }

    cudaError_t launch(cudaStream_t stream) const {
        return exec != nullptr ? cudaGraphLaunch(exec, stream) : cudaErrorInvalidValue;
    }

    void destroy() {
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        if (graph != nullptr) cudaGraphDestroy(graph);
        exec = nullptr;
        graph = nullptr;
        nodes = edges = 0;
        capture_ms = instantiate_ms = 0;
    }

    ~TokenGraph() { destroy(); }
};

}  // namespace fnx::chonk
