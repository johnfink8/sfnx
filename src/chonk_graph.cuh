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
// What is left is the host side of Forward::token. Measured (tools/chonk_graph_test.cu, 2x V100, CUDA 12.9), the
// calls there fall in two groups: refused outright, or accepted and silently *not* replayed (they run once, at
// capture time, and contribute no node). Both need work; the second kind is the dangerous one because the capture
// succeeds.
//
//   where                                   call                                 behaviour in a capture
//   Forward::sync() (2x/token)              cudaStreamSynchronize                REFUSED (operation not permitted
//                                                                                when stream is capturing)
//   Forward::sum_across (no peer)           cudaEventSynchronize                 REFUSED (event recorded in a
//                                                                                capturing stream)
//   Forward::attn_mix, DSA branch           cudaMemcpyAsync(D2H)+stream sync     REFUSED (the sync)
//   quant_act's first call                  cudaMalloc                           REFUSED
//   chonk_router's first call               cudaMalloc (static scratch)          REFUSED
//   same stream, second BeginCapture        cudaStreamBeginCapture               REFUSED (present state)
//   cudaStreamBeginCapture(0, ...)          legacy default stream                REFUSED
//   Forward::reset()                        cudaMemset (sync)                    accepted, NOT captured: runs once at
//                                                                                capture time, never replayed
//   Forward::put/putf/where/logits          cudaMemcpy (sync D2H)                accepted, NOT captured: returns the
//                                                                                capture-time value (a dump would be
//                                                                                stale, silently)
//   embedding (std::vector host_emb_)       cudaMemcpyAsync pageable H2D         captured as a node; the replay reads
//                                                                                whatever the host has at launch
//   Forward::sum_across, peer ring          tag_ = ++tag_ (host), slot = tag&1   FROZEN host constant: the peer's
//                                                                                flag check passes on stale slots
//
// and the two multi-device facts the real forward's interleaved loop depends on:
//
//   - a graph belongs to one device, but two cudaStreamBeginCapture calls on two devices' streams can be open at the
//     same time from one thread, and the interleaved loop then records each card's half into its own graph. That is
//     how the harness captures a token (both graphs, 1384 nodes each) and it replays bit-exactly.
//   - work on a stream that is NOT capturing is not refused: it runs eagerly, outside the graph, and the graph
//     silently loses it. Capturing one card and not the other would drop that card's half of the token (and its ring
//     kernel, so the captured card would spin at replay).
//
// Allocation-free, sync-free body required: everything the body allocates must exist before BeginCapture.
// The ring is the one place a captured token is not just "the same launches replayed": the tag has to keep advancing
// on the device (a frozen tag makes the peer's flag check pass on stale data) and each graph's ring kernel spins
// until the peer card's kernel publishes, so both cards' graphs must be launched for every token. The unbounded
// `while (*peer_flag != tag)` in chonk_forward.cu's k_ring_sum also turns a lost peer into a hung card; a clock64
// bound with an error word (as here) makes that a failure instead.
//
// Measured with the harness (40 layers, 1384 nodes/card, one 2-card token, 2x V100-PCIE-32GB, CUDA 12.9): capture
// 28.7 ms of host time for both cards, instantiate 10.7 + 10.5 ms, first replay 16.2 ms (upload + module loads). A
// replay is bit-identical to the eager token on x / upd / att / logits, both cards, at pos 0, pos 1, and a different
// token row. Cost per token, 16 interleaved shots on shared cards, the quiet run: eager 14.48 ms min / 14.86 median
// with 6.5 ms of host enqueue; replay 13.74 ms min / 14.93 median with 0.97 ms of host submit. The device time is
// the token's own GPU work either way -- on V100 (no device-side graph launch before sm_90) a 1384-node graph costs
// about what 1384 launches cost the device -- so the graph buys host time: 1384 launches/card become one, and
// 5.5 ms/token of enqueue leaves the critical path.
//
// Usage: capture both cards at once from this thread (that is what keeps the interleaved loop capturable), then
// launch both graphs per token.
//
//   fnx::chonk::TokenGraph g[2];
//   {
//       for (int c = 0; c < 2; ++c) { cudaSetDevice(dev[c]); BeginCapture(stream[c], ThreadLocal); }
//       issue_token(token);                       // the loop as it is, minus its two stream syncs
//       for (int c = 0; c < 2; ++c) { cudaSetDevice(dev[c]); EndCapture(stream[c], &g[c].graph); }
//       for (int c = 0; c < 2; ++c) { cudaSetDevice(dev[c]); Instantiate(&g[c].exec, g[c].graph); }
//   }
//   // per token: write the pinned embedding/pos, then
//   for (int c = 0; c < 2; ++c) { cudaSetDevice(dev[c]); g[c].launch(stream[c]); }
//   // and only then read logits / dump (a sync D2H inside a capture is silently skipped)
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <vector>

#include <cuda_runtime.h>

#include "chonk_q8.cuh"

namespace fnx::chonk {

// The token's embedding row, dequantized on the device from the id in device memory: a captured graph cannot see a
// host argument change, so the row index arrives the way the position does.  One thread per 32-value block runs the
// same q8_0_dequant_block the host row reader does (chonk_q8.cuh's q8_0_dequant_row), so the values are exactly the
// bytes that reader produces; the row lands in all three residual streams (x is stream-major, 3 * n floats).
__global__ void chonk_embed_row_kernel(const uint8_t * __restrict__ emb, const int * __restrict__ ctl,
                                       float * __restrict__ x, int n, int64_t row_bytes) {
    const uint8_t * row = emb + (int64_t) ctl[2] * row_bytes;
    const int nb = n / Q8_0_QK;
    for (int kb = (int) (blockIdx.x * blockDim.x + threadIdx.x); kb < nb; kb += (int) (gridDim.x * blockDim.x)) {
        q8_0_block b;
        memcpy(&b, row + (size_t) kb * sizeof(q8_0_block), sizeof b);
        float v[Q8_0_QK];
        q8_0_dequant_block(b, v);
        for (int j = 0; j < Q8_0_QK; ++j) {
            const float f = v[j];
            x[(size_t) kb * Q8_0_QK + j] = f;
            x[(size_t) n + kb * Q8_0_QK + j] = f;
            x[(size_t) 2 * n + kb * Q8_0_QK + j] = f;
        }
    }
}

inline void chonk_embed_row(const void * emb, const int * ctl, float * x, int n, int64_t row_bytes,
                            cudaStream_t stream = nullptr) {
    if (emb == nullptr || ctl == nullptr || x == nullptr || n <= 0 || row_bytes <= 0) return;
    chonk_embed_row_kernel<<<1, 96, 0, stream>>>((const uint8_t *) emb, ctl, x, n, row_bytes);
}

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

    // Takes ownership of an already-ended capture: counts it, instantiates it.  For a caller that had to open
    // several devices' captures at once and could only end them one stream at a time (see capture_cards).
    cudaError_t adopt(cudaGraph_t gr) {
        destroy();
        if (gr == nullptr) return cudaErrorInvalidValue;
        graph = gr;
        if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) nodes = 0;
        if (cudaGraphGetEdges(graph, nullptr, nullptr, &edges) != cudaSuccess) edges = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const cudaError_t e = cudaGraphInstantiate(&exec, graph, 0ull);
        instantiate_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (e != cudaSuccess) {
            exec = nullptr;
            return e;
        }
        return cudaSuccess;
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

// Captures one whole-token body across every card at once: every stream is put into ThreadLocal capture first, the
// caller's body issues the token (both cards' halves, interleaved, exactly as the eager loop does), then each stream's
// capture is closed into its own graph.  `devs[c]` is the device that owns `streams[c]`; a stream must be captured
// while its own device is current, which is why the devices are passed rather than queried.  A failure anywhere ends
// and drops every capture it opened, so the caller's streams are left usable and nothing was executed.
inline cudaError_t capture_cards(std::vector<TokenGraph>& g, const std::vector<int>& devs,
                                 const std::vector<cudaStream_t>& streams, const std::function<void()>& body) {
    if (g.size() != streams.size() || devs.size() != streams.size() || streams.empty()) return cudaErrorInvalidValue;
    const auto t0 = std::chrono::steady_clock::now();
    size_t opened = 0;
    for (size_t c = 0; c < streams.size(); ++c) {
        if (cudaSetDevice(devs[c]) != cudaSuccess) break;
        const cudaError_t e = cudaStreamBeginCapture(streams[c], cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) break;
        ++opened;
    }
    cudaError_t err = cudaSuccess;
    if (opened != streams.size()) {
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaErrorInvalidValue;
    } else {
        body();
        err = cudaGetLastError();  // a call the capture refused left its own error here
    }
    std::vector<cudaGraph_t> raw(streams.size(), nullptr);
    for (size_t c = 0; c < opened; ++c) {
        cudaSetDevice(devs[c]);
        cudaGraph_t gr = nullptr;
        const cudaError_t e = cudaStreamEndCapture(streams[c], &gr);
        if (e == cudaSuccess) {
            raw[c] = gr;
        } else if (err == cudaSuccess) {
            err = e;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (err != cudaSuccess) {
        for (cudaGraph_t gr : raw)
            if (gr != nullptr) cudaGraphDestroy(gr);
        cudaGetLastError();
        return err;
    }
    for (size_t c = 0; c < streams.size(); ++c) {
        cudaSetDevice(devs[c]);
        g[c].capture_ms = ms;
        const cudaError_t e = g[c].adopt(raw[c]);
        if (e != cudaSuccess) {
            // the graphs already adopted stay with their owners; a failed one keeps its graph, drops its exec
            return e;
        }
    }
    return cudaSuccess;
}

// One graph launch per card, in order.  Both cards' graphs must be launched for every token: each one's ring kernel
// spins until its peer's publishes, so a card left out would hang the other.
inline cudaError_t launch_cards(const std::vector<TokenGraph>& g, const std::vector<int>& devs,
                                const std::vector<cudaStream_t>& streams) {
    if (g.size() != streams.size() || devs.size() != streams.size()) return cudaErrorInvalidValue;
    for (size_t c = 0; c < streams.size(); ++c) {
        cudaSetDevice(devs[c]);
        const cudaError_t e = g[c].launch(streams[c]);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

inline cudaError_t upload_cards(const std::vector<TokenGraph>& g, const std::vector<int>& devs,
                                const std::vector<cudaStream_t>& streams) {
    if (g.size() != streams.size() || devs.size() != streams.size()) return cudaErrorInvalidValue;
    for (size_t c = 0; c < streams.size(); ++c) {
        cudaSetDevice(devs[c]);
        const cudaError_t e = g[c].upload(streams[c]);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace fnx::chonk
