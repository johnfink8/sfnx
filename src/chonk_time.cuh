// Per-stage timing for the one-token path (Forward::token): the decode twin of chonk_rows.cu's CHONK_ROWS_PROF.
//
// The same shape as the prefill profiler -- a cudaEvent pair around a stage on its card's stream, summed over the
// token's 40 layers, then set against the wall clock the tokens took -- at the decode path's finer grain (29 stages
// against prefill's 10 phases), because the decode loop's problem is not one wide kernel but ~1,100 small ones.
//
// What the stages do not account for is host time between launches; the report prints it as wall - device busy.
//
// Nothing runs unless CHONK_DECODE_PROF is set (or a caller turns it on), and every call is a no-op when it is not:
// the counters are read at the launch sites, not sampled later.  Usage, in a program that drives Forward:
//
//   dprof::Prof& p = dprof::prof();
//   p.reset();                                   // zero the sums, keep the pooled events
//   for (int i = 0; i < n; ++i) { p.begin_token(); fwd.token(id, pos); p.collect(); }
//   p.report();                                  // ms/token, %, launches, bytes, and the 900 GB/s column
//
// begin_token() marks the host clock; collect() may be called once the streams are idle (token() ends with a sync, so
// its events are complete), and sums each pair's cudaEventElapsedTime into the stage's total.  The event pool is
// reused, so a steady-state token neither creates nor destroys anything.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

namespace fnx::chonk {
namespace dprof {

enum Stage {
    EMB,          // the embedding row's three H2D copies (the dequant itself is host work)
    HC_MOE_PRE,   // the MoE shortcut's hc read + pre-FFN norm
    HC_ATTN,      // the mixer's hc read + attention norm
    ATTN_QKV,     // the activation quantize and the q/k/v matvecs
    ATTN_APPEND,  // the KV cache's append
    ATTN_MMA,     // tensor-core attention (or the DSA gather past 2048)
    ATTN_DSA,     // the indexer's key update (passes above 2048 only)
    ATTN_WO,
    GDP_PROJ,     // the GDN layer's 10 projection matvecs, one descriptor launch
    GDP_STEP,     // the per-group Householder step (one launch, all groups)
    GDP_HIST,     // the conv window's history copy
    GDP_WO,
    HC_W_ATTN,
    SUM_MIX,      // sum_across(N) after the mixer
    HC_R_FFN,
    DENSE_UP,
    DENSE_ACT,    // sqrelu_clamp
    DENSE_DOWN,
    MOE_ROUTER,
    MOE_LDOWN,
    MOE_FUSED,    // the 10 routed experts' up/down pair + the shared up, one launch
    SUM_LAT,      // sum_across(768)
    MOE_RNORM,
    MOE_TAIL,     // latent up + shared down + the add
    SUM_FFN,      // sum_across(N) after the FFN
    HC_W_FFN,
    HEAD_READ,
    HEAD_QUANT,
    HEAD_MMA,
    COUNT
};

inline const char* stage_name(int s) {
    static const char* const k[COUNT] = {
        "emb",      "hc_moe_pre", "hc_attn",   "attn_qkv",  "attn_append", "attn_mma",   "attn_dsa",  "attn_wo",
        "gdp_proj", "gdp_step",   "gdp_hist",  "gdp_wo",    "hc_w_attn",   "sum_mix",    "hc_r_ffn",  "dense_up",
        "dense_act","dense_down", "moe_router","moe_ldown", "moe_fused",   "sum_lat",    "moe_rnorm", "moe_tail",
        "sum_ffn",  "hc_w_ffn",   "head_read", "head_quant", "head_mma"};
    return s >= 0 && s < COUNT ? k[s] : "?";
}

// A stage that is one stream op (or one memcpy) reports launches = 1; a stage that is several reports the count.
struct Prof {
    bool on = false;
    long tokens = 0;          // tokens the sums cover
    double token_wall_ms = 0; // host wall the tokens took, for the percentage column

    // the pooled event pairs, one per occurrence within a token (40 layers x 2 calls at most)
    struct Ev {
        cudaEvent_t a = nullptr, b = nullptr;
    };
    std::vector<Ev> pool[16][COUNT];
    int used[16][COUNT] = {};
    int open[16][COUNT];

    double ms[16][COUNT] = {};
    double bytes[16][COUNT] = {};
    long launches[16][COUNT] = {};

    // host-side spans the events cannot see (the embedding row's dequant); one open span a stage
    double hms[COUNT] = {};
    long hn[COUNT] = {};
    int cur_dev = -1;   // avoid a cudaSetDevice() a stage site already did (token() sets the card per card already)
    int ndev = 0;       // the cards the sums cover, so a launch count is per card
    std::chrono::steady_clock::time_point hob[COUNT], token_t0;
    bool hopen[COUNT] = {};

    Prof() {
        const char* e = std::getenv("CHONK_DECODE_PROF");
        on = e != nullptr && e[0] != '\0' && e[0] != '0';
        for (int d = 0; d < 16; ++d)
            for (int s = 0; s < COUNT; ++s) open[d][s] = -1;
    }

    void set_on(bool v) { on = v; }
    bool enabled() const { return on; }

    void begin_token() {
        if (on) token_t0 = std::chrono::steady_clock::now();
    }

    void begin(int dev, int st, cudaStream_t stream) {
        if (!on || dev < 0 || dev >= 16 || st < 0 || st >= COUNT) return;
        if (dev != cur_dev) {
            cudaSetDevice(dev);
            cur_dev = dev;
        }
        ndev = std::max(ndev, dev + 1);
        const int i = used[dev][st];
        if (i == (int) pool[dev][st].size()) {
            Ev e;
            if (cudaEventCreateWithFlags(&e.a, cudaEventDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&e.b, cudaEventDefault) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
            pool[dev][st].push_back(e);
        }
        if (cudaEventRecord(pool[dev][st][(size_t) i].a, stream) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        open[dev][st] = i;
        used[dev][st] = i + 1;
    }

    void end(int dev, int st, cudaStream_t stream, double nbytes = 0.0, int nlaunch = 1) {
        if (!on || dev < 0 || dev >= 16 || st < 0 || st >= COUNT) return;
        const int i = open[dev][st];
        if (i < 0) return;
        open[dev][st] = -1;
        if (dev != cur_dev) {
            cudaSetDevice(dev);
            cur_dev = dev;
        }
        if (cudaEventRecord(pool[dev][st][(size_t) i].b, stream) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        bytes[dev][st] += nbytes;
        launches[dev][st] += nlaunch;
    }

    // host span, for work no event pair can see
    void hbegin(int st) {
        if (!on || st < 0 || st >= COUNT || hopen[st]) return;
        hopen[st] = true;
        hob[st] = std::chrono::steady_clock::now();
    }

    void hend(int st) {
        if (!on || st < 0 || st >= COUNT || !hopen[st]) return;
        hopen[st] = false;
        hms[st] += std::chrono::duration<double>(std::chrono::steady_clock::now() - hob[st]).count() * 1e3;
        ++hn[st];
    }

    // Sums the token's pairs; call once the streams are idle and before the next token reuses the pool.
    void collect() {
        if (!on) return;
        for (int d = 0; d < 16; ++d) {
            bool any = false;
            for (int s = 0; s < COUNT; ++s) any = any || used[d][s] > 0;
            if (!any) continue;
            if (d != cur_dev) {
                cudaSetDevice(d);
                cur_dev = d;
            }
            for (int s = 0; s < COUNT; ++s) {
                for (int i = 0; i < used[d][s]; ++i) {
                    float m = 0.0f;
                    if (cudaEventElapsedTime(&m, pool[d][s][(size_t) i].a, pool[d][s][(size_t) i].b) == cudaSuccess)
                        ms[d][s] += (double) m;
                    else
                        cudaGetLastError();   // an incomplete pair (a stream the caller did not sync): drop it
                }
                used[d][s] = 0;
            }
        }
        ++tokens;
        token_wall_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - token_t0).count() * 1e3;
    }

    // zero every sum, keeping the pooled events
    void reset() {
        for (int d = 0; d < 16; ++d)
            for (int s = 0; s < COUNT; ++s) {
                ms[d][s] = bytes[d][s] = 0.0;
                launches[d][s] = 0;
                used[d][s] = 0;
                open[d][s] = -1;
            }
        for (int s = 0; s < COUNT; ++s) {
            hms[s] = 0.0;
            hn[s] = 0;
            hopen[s] = false;
        }
        tokens = 0;
        token_wall_ms = 0.0;
    }

    // One line a stage: ms/token on the slower card, its share of the token, its launches a token, the bytes it read
    // on that card (weight bytes where the stage is a matvec, buffer bytes where it is elementwise), and what those
    // bytes would take at 900 GB/s.
    void report() const {
        const double n = (double) std::max(1L, tokens);
        const double wall = token_wall_ms / n;
        std::printf("decode prof: %ld token(s), %ld stage(s), %.3f ms/token profiled wall\n", tokens,
                    (long) COUNT, wall);
        std::printf("  %-11s %9s %6s %8s %11s %11s %10s\n", "stage", "ms/token", "%", "launch", "bytes/tok",
                    "MiB/tok", "ms@900GB/s");
        double busy = 0.0;
        long nl = 0;
        double bytes_total = 0.0;
        for (int s = 0; s < COUNT; ++s) {
            double m = 0.0, b = 0.0;
            long l = 0;
            for (int d = 0; d < 16; ++d) {
                m = std::max(m, ms[d][s]);       // the cards run side by side
                b = std::max(b, bytes[d][s]);    // the split is symmetric; the larger slice is the roofline's
                l += launches[d][s];
            }
            if (m <= 0.0 && b <= 0.0 && l == 0 && hms[s] <= 0.0) continue;
            const double mt = m / n + hms[s] / n;
            const double bt = b / n;
            busy += mt;
            nl += l;
            bytes_total += bt;
            std::printf("  %-11s %9.4f %6.1f %8.1f %11.1f %11.1f %10.4f\n", stage_name(s), mt,
                        wall > 0 ? 100.0 * mt / wall : 0.0, (double) l / n / std::max(1, ndev), bt,
                        bt / (1024.0 * 1024.0),
                        bt / 900.0e9 * 1e3);
        }
        std::printf("  %-11s %9.4f %6.1f %8.1f %11.1f %11.1f\n", "busy sum", busy,
                    wall > 0 ? 100.0 * busy / wall : 0.0, (double) nl / n / std::max(1, ndev), bytes_total,
                    bytes_total / (1024.0 * 1024.0));
        std::printf("  %-11s %9.4f %6.1f   (wall - device busy: host time between launches)\n", "host",
                    wall - busy, wall > 0 ? 100.0 * (wall - busy) / wall : 0.0);
        std::fflush(stdout);
    }
};

inline Prof& prof() {
    static Prof p;
    return p;
}

}  // namespace dprof
}  // namespace fnx::chonk
