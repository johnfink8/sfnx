// Whole-token CUDA graph capture for NemoChonk's dense forward (max_pos <= CHONK_ATTN_MAXPOS = 2048).
//
// A captured token body must be *fully* driven by device memory: a graph node cannot see a host argument change, so
// every scalar a token's kernels differ by has to arrive the way a launch would have carried it. Forward::token's
// decode path is now shaped that way (src/chonk_forward.cu):
//
//   pos, n_pos  CardState::ctl[0], ctl[1]: chonk_attn_append_dev and chonk_attn_mma_dev read them (the latter as one
//               int2), so one graph replays at every position below the cap
//   ring tag    (ctl[2] << 8) | call: the token's seq from device memory, the sum's index baked into its node
//   embedding   the token's row is dequantized on the host into a pinned buffer and copied by H2D nodes, whose source
//               address never changes (the GGUF's embedding table is host-mapped, not in either card's arena)
//   ids, wts    chonk_router writes them on the device; moe_fused reads them there
//   GDN gates   CardState::gdp_gates holds the per-layer dt/a rows the ctor uploaded once
//   MoE tickets moe_up_act_kernel zeroes them on every call (no memset, no D2H)
//
// What a capture does with the host calls that remain (measured here, 2x V100, CUDA 12.9):
//
//   where                                   call                                 behaviour in a capture
//   Forward::sync()                         cudaStreamSynchronize                REFUSED (operation not permitted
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
//   cudaEventRecord (a timing event)        any stream                           accepted, NOT captured either: the
//                                                                                record is dropped, so elapsed time on
//                                                                                that event afterwards fails -- measure
//                                                                                a token's span with events *outside*
//                                                                                the body, as Forward::token does
//
// so the body is issued sync-free and allocation-free (Forward::token_issue), and the ctor pre-touches the two lazy
// allocations and the shared-memory opt-ins that a capture would otherwise hit on its first call.
//
// Two multi-device facts the interleaved loop depends on:
//
//   - a graph belongs to one device, but two cudaStreamBeginCapture calls on two devices' streams can be open at the
//     same time from one thread, and the interleaved loop then records each card's half into its own graph
//     (capture_cards below; both graphs end up at 783 nodes for this model's 40 layers).
//   - work on a stream that is NOT capturing is not refused: it runs eagerly, outside the graph, and the graph
//     silently loses it. Capturing one card and not the other would drop that card's half of the token (and its ring
//     kernel, so the captured card would spin at replay), which is why capture_cards opens every stream before the
//     body runs and drops every graph it opened if any of them fails.
//
// The ring is the one place a captured token is not just "the same launches replayed": the tag has to keep advancing
// on the device (a frozen tag makes the peer's flag check pass on stale data) and each graph's ring kernel spins
// until the peer card's kernel publishes, so both cards' graphs must be launched for every token. Its spin is
// bounded: a lost peer writes an error word and stops instead of hanging the card, and Forward::argmax reports it.
//
// Measured on the real model (tools/chonk_graph_test.cu: 40 layers, 32 tokens replayed twice with an eager control
// pass either side, same ids and positions, 2x V100-PCIE-32GB, CUDA 12.9, sfnx-chonk 4ae65af): a replay is
// byte-identical to the eager token's whole 262144-value logits vector at every one of 96 step comparisons; capture
// 2.9 + 3.0 ms of host time plus one upload, instantiate 2.9 + 3.0 ms. Host submit per token 2.28 -> 0.39 ms (min;
// -1.9 ms, -83%) and the token's device span 11.08 -> 11.10 ms: on V100 (no device-side graph launch before sm_90) a
// 783-node graph costs about what 783 launches cost the device, so what the graph buys is host time -- the whole
// enqueue leaves the critical path, which is the prerequisite for anything that wants the host free (speculation,
// prefix reuse, more than one lane).
//
// Usage: capture both cards at once from this thread (that is what keeps the interleaved loop capturable), then
// launch both graphs per token.
//
//   fnx::chonk::TokenGraph g[2];
//   capture_cards(g, devs, streams, [] { issue_token(); });   // sets one capture per stream, adopted + instantiated
//   // per token: write the pinned ctl/row, then
//   launch_cards(g, devs, streams);
//   // and only then read logits / dump (a sync D2H inside a capture is silently skipped)
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <vector>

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
