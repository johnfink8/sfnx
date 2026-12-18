// The chunked GDP-3 recurrence (src/chonk_gdp_chunk.cuh) against the per-row production step, on the real shape: 12
// groups a card, conv 4, state [kGdpS][kGdpV] a group, 3 delta updates a row.
//
// What it checks, for T = 16, 32, 48, 64 rows from one warm state:
//   - the chunk's per-row outputs (y, all 12 groups x 64 value dims a row) against T sequential calls of
//     gdpfast::gdp_groups_step_fast, the kernel the prefill path runs today at 16.6 us a row: max abs and the
//     sequential run's own scale;
//   - the final state, which is the sensitive part (it carries into the next chunk);
//   - every column split (gdp_chunk_split = 1, 2, 4, 8) against the same run, so the split is a pure partition;
// and times both paths (min of 7 interleaved repeats after a warmup) for us/layer at T rows, and the state bytes each
// moves.
//
// The gates are exercised with the model's own ssm_a spread: layer 1's groups run from -0.07 (a slow decay: the chunk
// carries across all 64 rows) to -21 (the state is wiped every row); layer 0 adds -2549, whose exp(g_log) underflows.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 --use_fast_math -I src \
//       tools/chonk_gdp_chunk_test.cu -o /tmp/chonk_gdp_chunk_test
// Run (a card's 12 groups; the caller holds the GPU lock):
//   CUDA_VISIBLE_DEVICES=1 /tmp/chonk_gdp_chunk_test [iters]

#include "chonk_gdp_chunk.cuh"

// The per-row oracle: the staged production kernel, called directly. gdp_groups_step_fast (what production dispatches)
// gained a column-split probe whose definitions live in another agent's in-flight tree, so calling st3 keeps this tool
// linkable on its own; st3 is the arithmetic production ran at 16.6 us a row and is bit-identical to the register path.
static inline cudaError_t row_step(const fnx::chonk::GdpGroupsArgs& a, int ng, cudaStream_t st) {
    return fnx::chonk::gdpfast::gdp_groups_step_fast_st3<true>(a, ng, st);
}

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <random>
#include <vector>

using namespace fnx::chonk;

#define CUDA_TRY(x)                                                                             \
    do {                                                                                        \
        const cudaError_t err_ = (x);                                                           \
        if (err_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "%s: %s\n", cudaGetErrorName(err_), cudaGetErrorString(err_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

constexpr int kNg = 12;                    // groups a card
constexpr int kCh = kGdpCh;                // 704 conv channels a group
constexpr int kLd = kNg * kCh;             // the card's conv row
constexpr int kRows = 128;                 // warmup rows: a realistic state before the measured chunk
constexpr int kTmax = 64;

// the model's ssm_a / ssm_dt, layer 0 and 1 (read from the GGUF): both the slow and the underflowing decays
constexpr float kA[kNg] = {-10.5843f, -19.4676f, -244.6919f, -0.1332f, -0.0736f, -2549.7485f,
                           -0.4950f, -7.1060f,  -21.3809f,  -8.3729f, -0.1738f, -1.7967f};
constexpr float kDt[kNg] = {-4.2188f, -2.5781f, -1.3906f, -4.0938f, -7.2812f, 3.5156f,
                            -9.8125f, -3.3125f, -1.8516f, -1.7188f, -0.8516f, -3.0156f};

float normal(std::mt19937& rng, float mu, float sd) {
    return std::normal_distribution<float>(mu, sd)(rng);
}

struct Dev {
    float* conv = nullptr;   // [kRows + kTmax + 3][kLd]
    float* convw = nullptr;  // [4][kLd]
    float* alph = nullptr;   // [rows][24]
    float* bet = nullptr;    // [rows][72]
    float* z = nullptr;      // [rows][kNg * kV]
    float* nw = nullptr;     // [kNg * kV]
    float* dt = nullptr;     // [kNg]
    float* a = nullptr;      // [kNg]
    float* hist = nullptr;   // [3][kLd], the reference's history out
    float* state = nullptr;  // [kNg][kGdpState]
    float* st_ref = nullptr; // the same, for the sequential path
    float* st_chunk = nullptr;
    float* yref = nullptr;   // [rows][kNg * kV]
    float* ychunk = nullptr;
    float* scr = nullptr;    // gdp_chunk_scratch_floats(kTmax, kNg)
    int nrows = kRows + 128;   // the rows-entry check below runs 100 rows past the warmup
};

void up(float** p, const std::vector<float>& v) {
    CUDA_TRY(cudaMalloc((void**) p, v.size() * sizeof(float)));
    CUDA_TRY(cudaMemcpy(*p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
}

// the per-row arguments of the sequential path, row `t` of the conv buffer
GdpGroupsArgs row_args(const Dev& d, int t) {
    GdpGroupsArgs a{};
    a.conv_win = d.conv + (size_t) t * kLd;
    a.conv_w = d.convw;
    a.ldw = kLd;
    a.ld = kLd;
    a.q = 0;
    a.q_stride = kGdpS;
    a.k = kNg * kGdpS;
    a.k_stride = kGdpS;
    a.k_step = kNg * kGdpS;
    a.v = kNg * kGdpS + 3 * kNg * kGdpS;
    a.v_stride = kGdpV;
    a.v_step = kNg * kGdpV;
    a.alpha = d.alph + (size_t) t * 24;
    a.alpha_stride = 1;
    a.dt = d.dt;
    a.dt_stride = 1;
    a.a = d.a;
    a.a_stride = 1;
    a.beta = d.bet + (size_t) t * 72;
    a.beta_stride = 1;
    a.beta_step = 24;
    a.state = d.state;
    a.state_out = d.state;
    a.z = d.z + (size_t) t * kNg * kGdpV;
    a.nw = d.nw;
    a.eps_norm = 1e-5f;
    a.y = d.yref + (size_t) t * kNg * kGdpV;
    a.hist_out = d.hist;
    a.mixed = nullptr;
    return a;
}

gdpchunk::GdpChunkArgs chunk_args(const Dev& d, int t0, int T) {
    gdpchunk::GdpChunkArgs a{};
    a.conv_win = d.conv + (size_t) t0 * kLd;
    a.ld = kLd;
    a.conv_w = d.convw;
    a.ldw = kLd;
    a.q = 0;
    a.q_stride = kGdpS;
    a.k = kNg * kGdpS;
    a.k_stride = kGdpS;
    a.k_step = kNg * kGdpS;
    a.v = kNg * kGdpS + 3 * kNg * kGdpS;
    a.v_stride = kGdpV;
    a.v_step = kNg * kGdpV;
    a.alpha = d.alph + (size_t) t0 * 24;
    a.alpha_row = 24;
    a.alpha_stride = 1;
    a.beta = d.bet + (size_t) t0 * 72;
    a.beta_row = 72;
    a.beta_stride = 1;
    a.beta_step = 24;
    a.dt = d.dt;
    a.dt_stride = 1;
    a.a = d.a;
    a.a_stride = 1;
    a.state = d.st_chunk;
    a.z = d.z + (size_t) t0 * kNg * kGdpV;
    a.z_row = kNg * kGdpV;
    a.nw = d.nw;
    a.eps_norm = 1e-5f;
    a.state_out = d.st_chunk;
    a.y = d.ychunk;
    a.y_row = kNg * kGdpV;
    a.mixed = nullptr;
    a.mixed_row = 0;
    a.scr = d.scr;
    a.T = T;
    return a;
}

// the four launches separately, min of `iters` repeats: prep a, prep b, rec (split 4), epilogue
template <int SPLIT>
void time_phases(const Dev& d, int T, int iters, double* out_us) {
    const int st = gdpchunk::scr_floats(T);
    const gdpchunk::GdpChunkArgs a = chunk_args(d, kRows, T);
    constexpr int KV0 = kGdpV / SPLIT;
    const dim3 grid(T, kNg), pgrid(gdpchunk::scr_nsc(T), kNg);
    const std::size_t shm = (std::size_t) (KV0 * gdpchunk::kPad + gdpchunk::kTileRows * KV0 +
                                        gdpchunk::kTileRows * gdpchunk::kPad + gdpchunk::kSub * gdpchunk::kPad +
                                        gdpchunk::kMPairs * 9 + gdpchunk::kPPairs * 3) * sizeof(float);
    CUDA_TRY(cudaFuncSetAttribute(gdpchunk::gdp_chunk_rec_kernel<SPLIT>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024 - 1024));
    cudaEvent_t e0, e1;
    CUDA_TRY(cudaEventCreate(&e0));
    CUDA_TRY(cudaEventCreate(&e1));
    for (int p = 0; p < 4; ++p) {
        out_us[p] = 1e9;
        for (int r = 0; r < iters; ++r) {
            CUDA_TRY(cudaEventRecord(e0));
            switch (p) {
                case 0: gdpchunk::gdp_chunk_prep_a_kernel<<<grid, gdpchunk::kPrepThr, 0, nullptr>>>(a, st); break;
                case 1: gdpchunk::gdp_chunk_prep_b_kernel<<<dim3(gdpchunk::scr_nsc(T), kNg), gdpchunk::kPrepBThr, 0, nullptr>>>(a, st); break;
                case 2:
                    gdpchunk::gdp_chunk_rec_kernel<SPLIT>
                        <<<kNg * SPLIT, gdpchunk::kRecThr, shm, nullptr>>>(a, st);
                    break;
                default: gdpchunk::gdp_chunk_epi_kernel<<<grid, kGdpV, 0, nullptr>>>(a); break;
            }
            CUDA_TRY(cudaEventRecord(e1));
            CUDA_TRY(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
            out_us[p] = std::min(out_us[p], (double) ms * 1000.0);
        }
    }
    CUDA_TRY(cudaEventDestroy(e0));
    CUDA_TRY(cudaEventDestroy(e1));
}

// a device buffer with 64 floats of sentinel either side, so a store outside the live range is visible
struct Buf {
    float* base = nullptr;
    float* p = nullptr;
    std::size_t n = 0;

    void alloc(std::size_t nn) {
        n = nn;
        CUDA_TRY(cudaMalloc((void**) &base, (nn + 128) * sizeof(float)));
        CUDA_TRY(cudaMemset(base, 0xAB, (nn + 128) * sizeof(float)));
        p = base + 64;
    }
    bool guards_ok() const {
        std::vector<float> h(128);
        CUDA_TRY(cudaMemcpy(h.data(), base, 64 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaMemcpy(h.data() + 64, base + 64 + n, 64 * sizeof(float), cudaMemcpyDeviceToHost));
        const unsigned* u = reinterpret_cast<const unsigned*>(h.data());
        for (int i = 0; i < 128; ++i) {
            if (u[i] != 0xABABABABu) return false;
        }
        return true;
    }
    void fill_from(const float* src) const { CUDA_TRY(cudaMemcpy(p, src, n * sizeof(float), cudaMemcpyDeviceToDevice)); }
};

// bit compare of two same-sized device buffers; returns the number of differing floats, and the first differing
// index and values when there is one
int bitdiff(const char* what, const float* a, const float* b, std::size_t n) {
    std::vector<float> ha(n), hb(n);
    CUDA_TRY(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
    const unsigned* ua = reinterpret_cast<const unsigned*>(ha.data());
    const unsigned* ub = reinterpret_cast<const unsigned*>(hb.data());
    int bad = 0, first = -1;
    for (std::size_t i = 0; i < n; ++i) {
        if (ua[i] != ub[i]) {
            if (first < 0) first = (int) i;
            ++bad;
        }
    }
    if (bad) {
        std::printf("  %-6s DIFFERS on %d of %zu floats; first %d: per-row %.9g (0x%08x) pipe %.9g (0x%08x)\n", what, bad,
                    n, first, ha[(std::size_t) first], ua[first], hb[(std::size_t) first], ub[first]);
    }
    return bad;
}

// the pipe's two launches separately, min of `iters` repeats
void time_pipe(const Dev& d, int T, int iters, double* out_us) {
    gdpchunk::GdpRowsArgs ra{};
    ra.row = row_args(d, kRows);
    ra.row.state = ra.row.state_out = d.st_chunk;
    ra.row.y = d.ychunk;
    ra.T = T;
    ra.conv_row = kLd;
    ra.alpha_row = 24;
    ra.beta_row = 72;
    ra.z_row = kNg * kGdpV;
    ra.y_row = kNg * kGdpV;
    gdppipe::GdpPipeArgs p{};
    p.row = ra.row;
    p.T = T;
    p.ng = kNg;
    p.conv_row = kLd;
    p.alpha_row = 24;
    p.beta_row = 72;
    p.z_row = kNg * kGdpV;
    p.y_row = kNg * kGdpV;
    int dev = 0;
    CUDA_TRY(cudaGetDevice(&dev));
    p.scr = gdppipe::gdp_pipe_scratch(dev, kNg, T, kLd);
    if (p.scr == nullptr) {
        std::printf("  pipe scratch allocation failed\n");
        out_us[0] = out_us[1] = out_us[2] = 0.0;
        return;
    }
    cudaEvent_t e0, e1;
    CUDA_TRY(cudaEventCreate(&e0));
    CUDA_TRY(cudaEventCreate(&e1));
    for (int k = 0; k < 3; ++k) out_us[k] = 1e9;
    for (int r = 0; r < iters; ++r) {
        // prep
        CUDA_TRY(cudaEventRecord(e0));
        gdppipe::gdp_pipe_prep_kernel<<<dim3((unsigned) T, (unsigned) kNg), kGdpS, 0, nullptr>>>(p);
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
        out_us[0] = std::min(out_us[0], (double) ms * 1000.0);
        // chain
        CUDA_TRY(cudaEventRecord(e0));
        gdppipe::gdp_pipe_chain_kernel<false, 8><<<kNg, kGdpS, 0, nullptr>>>(p, nullptr);
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
        out_us[1] = std::min(out_us[1], (double) ms * 1000.0);
        // both
        CUDA_TRY(cudaEventRecord(e0));
        CUDA_TRY(gdppipe::gdp_pipe_run(p, nullptr));
        CUDA_TRY(cudaEventRecord(e1));
        CUDA_TRY(cudaEventSynchronize(e1));
        CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
        out_us[2] = std::min(out_us[2], (double) ms * 1000.0);
    }
    CUDA_TRY(cudaEventDestroy(e0));
    CUDA_TRY(cudaEventDestroy(e1));
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 7;
    std::mt19937 rng(1234);
    Dev d;

    // inputs: conv rows, the four taps, the projections' outputs, the model's gates
    std::vector<float> conv((size_t) (d.nrows + 3) * kLd), convw((size_t) 4 * kLd);
    for (auto& v : conv) v = normal(rng, 0.0f, 1.0f);
    for (auto& v : convw) v = normal(rng, 0.0f, 0.5f);
    std::vector<float> alph((size_t) d.nrows * 24), bet((size_t) d.nrows * 72), z((size_t) d.nrows * kNg * kGdpV);
    for (auto& v : alph) v = normal(rng, 0.0f, 1.5f);          // ssm_alpha x
    for (auto& v : bet) v = normal(rng, 0.0f, 1.5f);           // ssm_beta logits
    for (auto& v : z) v = normal(rng, 0.0f, 1.0f);             // Wg x
    std::vector<float> nw((size_t) kNg * kGdpV), dt(kNg), av(kNg);
    for (auto& v : nw) v = normal(rng, 1.0f, 0.2f);
    for (int g = 0; g < kNg; ++g) dt[(size_t) g] = kDt[g], av[(size_t) g] = kA[g];
    std::vector<float> zero((size_t) kNg * kGdpState, 0.0f), hist((size_t) 3 * kLd, 0.0f);

    up(&d.conv, conv), up(&d.convw, convw), up(&d.alph, alph), up(&d.bet, bet), up(&d.z, z), up(&d.nw, nw);
    up(&d.dt, dt), up(&d.a, av), up(&d.hist, hist), up(&d.state, zero);
    CUDA_TRY(cudaMalloc((void**) &d.st_ref, (size_t) kNg * kGdpState * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &d.st_chunk, (size_t) kNg * kGdpState * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &d.yref, (size_t) d.nrows * kNg * kGdpV * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &d.ychunk, (size_t) d.nrows * kNg * kGdpV * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**) &d.scr, gdpchunk::gdp_chunk_scratch_floats(kTmax, kNg) * sizeof(float)));

    // a realistic state: the sequential path over kRows rows from zero
    for (int t = 0; t < kRows; ++t) {
        CUDA_TRY(row_step(row_args(d, t), kNg, nullptr));
    }
    CUDA_TRY(cudaMemcpy(d.st_ref, d.state, (size_t) kNg * kGdpState * sizeof(float), cudaMemcpyDeviceToDevice));
    std::vector<float> st_h((size_t) kNg * kGdpState), st2_h((size_t) kNg * kGdpState);
    CUDA_TRY(cudaMemcpy(st_h.data(), d.state, st_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float smax = 0.0f;
    for (float v : st_h) smax = std::max(smax, std::fabs(v));
    std::printf("chonk gdp chunk: %d groups, conv 4, state [%d][%d], warm state max |S| %.4f\n", kNg, kGdpS, kGdpV,
                smax);
    std::printf("                 sequential reference: gdpfast::gdp_groups_step_fast, one call a row\n\n");

    // T = 1, 10 and 44 are the rows path's shapes (a last chunk is whatever is left): every scratch region must
    // stay 16-byte aligned for those, which is what scr_up4 and scr_floats' rounding to 8 floats buy
    std::vector<int> Tset = {1, 10, 16, 32, 44, 64};
    if (argc > 2) Tset.assign(1, std::atoi(argv[2]));
    const int Ns[] = {1, 2, 4, 8};
    const int NT = (int) Tset.size();
    std::vector<double> us_seq((size_t) NT, 0.0);
    std::vector<std::array<double, 4>> us_chunk((size_t) NT);
    for (auto& u : us_chunk) u.fill(0.0);
    std::vector<float> yerr((size_t) NT, 0.0f), serr((size_t) NT, 0.0f);
    int bad = 0;
    for (int it = 0; it < NT; ++it) {
        const int T = Tset[(size_t) it];
        // reference: T rows from st_ref, writing yref
        CUDA_TRY(cudaMemcpy(d.state, d.st_ref, (size_t) kNg * kGdpState * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int t = 0; t < T; ++t) {
            CUDA_TRY(row_step(row_args(d, kRows + t), kNg, nullptr));
        }
        std::vector<float> yr((size_t) T * kNg * kGdpV), yc((size_t) T * kNg * kGdpV);
        CUDA_TRY(cudaMemcpy(yr.data(), d.yref + (size_t) kRows * kNg * kGdpV, yr.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaMemcpy(st2_h.data(), d.state, st2_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int is = 0; is < 4; ++is) {
            const int sp = Ns[is];
            gdpchunk::gdp_chunk_split = sp;
            CUDA_TRY(cudaMemcpy(d.st_chunk, d.st_ref, (size_t) kNg * kGdpState * sizeof(float),
                                cudaMemcpyDeviceToDevice));
            CUDA_TRY(gdpchunk::gdp_groups_chunk(chunk_args(d, kRows, T), kNg, nullptr));
            CUDA_TRY(cudaMemcpy(yc.data(), d.ychunk, yc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_TRY(cudaMemcpy(st_h.data(), d.st_chunk, st_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float ey = 0.0f;
            int ynan = 0;
            for (size_t i = 0; i < yr.size(); ++i) {
                if (!std::isfinite(yc[i])) ++ynan;
                ey = std::max(ey, std::fabs(yc[i] - yr[i]));
            }
            float es = 0.0f;
            int snan = 0;
            for (size_t i = 0; i < st_h.size(); ++i) {
                if (!std::isfinite(st_h[i])) ++snan;
                es = std::max(es, std::fabs(st_h[i] - st2_h[i]));
            }
            yerr[(size_t) it] = std::max(yerr[(size_t) it], ey);
            serr[(size_t) it] = std::max(serr[(size_t) it], es);
            if (ynan || snan) {
                std::printf("  T=%2d split=%d: %d non-finite y, %d non-finite state\n", T, sp, ynan, snan);
                ++bad;
            }
            std::printf("  T=%2d split=%d: y max abs %.3e   state max abs %.3e   (state max |S| %.3f)\n", T, sp, ey,
                        es, smax);
        }
        // timing: min of `iters` interleaved repeats
        for (int w = 0; w < 2; ++w) {
            for (int t = 0; t < T; ++t) CUDA_TRY(row_step(row_args(d, kRows + t), kNg, nullptr));
            CUDA_TRY(gdpchunk::gdp_groups_chunk(chunk_args(d, kRows, T), kNg, nullptr));
        }
        CUDA_TRY(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CUDA_TRY(cudaEventCreate(&e0));
        CUDA_TRY(cudaEventCreate(&e1));
        for (int r = 0; r < iters; ++r) {
            CUDA_TRY(cudaEventRecord(e0));
            for (int t = 0; t < T; ++t) CUDA_TRY(row_step(row_args(d, kRows + t), kNg, nullptr));
            CUDA_TRY(cudaEventRecord(e1));
            CUDA_TRY(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
            us_seq[(size_t) it] = r == 0 ? ms * 1000.0 : std::min(us_seq[(size_t) it], (double) ms * 1000.0);
            for (int is = 0; is < 4; ++is) {
                gdpchunk::gdp_chunk_split = Ns[is];
                CUDA_TRY(cudaEventRecord(e0));
                CUDA_TRY(gdpchunk::gdp_groups_chunk(chunk_args(d, kRows, T), kNg, nullptr));
                CUDA_TRY(cudaEventRecord(e1));
                CUDA_TRY(cudaEventSynchronize(e1));
                CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
                us_chunk[(size_t) it][is] = r == 0 ? ms * 1000.0 : std::min(us_chunk[(size_t) it][is], (double) ms * 1000.0);
            }
        }
        CUDA_TRY(cudaEventDestroy(e0));
        CUDA_TRY(cudaEventDestroy(e1));
    }

    std::printf("\nus per layer, T rows (12 groups; min of %d repeats)\n", iters);
    std::printf("   T   sequential  chunk s1  chunk s2  chunk s4  chunk s8   best us/row  speedup  state bytes\n");
    for (int it = 0; it < NT; ++it) {
        const int T = Tset[(size_t) it];
        double best = us_chunk[(size_t) it][0];
        for (int is = 1; is < 4; ++is) best = std::min(best, us_chunk[(size_t) it][is]);
        const size_t seq_bytes = (size_t) T * kNg * kGdpState * 2 * sizeof(float);
        const size_t ch_bytes = (size_t) kNg * kGdpState * 2 * sizeof(float);
        std::printf("%4d  %9.2f  %8.2f  %8.2f  %8.2f  %8.2f   %10.3f  %6.1fx  %.2f MB -> %.2f MB\n", T, us_seq[(size_t) it],
                    us_chunk[(size_t) it][0], us_chunk[(size_t) it][1], us_chunk[(size_t) it][2], us_chunk[(size_t) it][3], best / T, us_seq[(size_t) it] / best,
                    seq_bytes / 1048576.0, ch_bytes / 1048576.0);
    }
    // ---- the rows entry, over a width the chunk cannot hold: T = 100 must flow through gdp_groups_rows_wy as
    // 64 + 36 slices, each starting from the state the last one left, and still land on the per-row path's values
    {
        const int T = 100;
        std::vector<float> yr((size_t) T * kNg * kGdpV), yc((size_t) T * kNg * kGdpV);
        CUDA_TRY(cudaMemcpy(d.state, d.st_ref, (size_t) kNg * kGdpState * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int t = 0; t < T; ++t) CUDA_TRY(row_step(row_args(d, kRows + t), kNg, nullptr));
        CUDA_TRY(cudaMemcpy(yr.data(), d.yref + (size_t) kRows * kNg * kGdpV, yr.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaMemcpy(st2_h.data(), d.state, st2_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        gdpchunk::GdpRowsArgs ra{};
        ra.row = row_args(d, kRows);
        ra.row.state = ra.row.state_out = d.st_chunk;
        ra.row.y = d.ychunk;
        ra.T = T;
        ra.conv_row = kLd;
        ra.alpha_row = 24;
        ra.beta_row = 72;
        ra.z_row = kNg * kGdpV;
        ra.y_row = kNg * kGdpV;
        CUDA_TRY(cudaMemcpy(d.st_chunk, d.st_ref, (size_t) kNg * kGdpState * sizeof(float),
                            cudaMemcpyDeviceToDevice));
        CUDA_TRY(gdpchunk::gdp_groups_rows_wy(ra, kNg, nullptr));
        CUDA_TRY(cudaMemcpy(yc.data(), d.ychunk, yc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaMemcpy(st_h.data(), d.st_chunk, st_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float ey = 0.0f, es = 0.0f;
        for (size_t i = 0; i < yc.size(); ++i) ey = std::max(ey, std::fabs(yc[i] - yr[i]));
        for (size_t i = 0; i < st_h.size(); ++i) es = std::max(es, std::fabs(st_h[i] - st2_h[i]));
        std::printf("  rows entry T=%d (%d slices of %d): y max abs %.3e   state max abs %.3e\n", T,
                    (T + gdpchunk::kChunkMax - 1) / gdpchunk::kChunkMax, gdpchunk::kChunkMax, ey, es);
        bad += (ey > 1e-4f || es > 1e-4f) ? 1 : 0;
    }

    // ---- the pipelined form (chonk_gdp_pipe) against the per-row loop: 32 layers x 4 positions, bit for bit -------
    int pipe_bad = 0;
    {
        const int L = 32, T = kTmax, TS = 100;
        const int posv[4] = {0, 7, 19, 33};
        std::vector<float> alv((size_t) L * kNg), dtv((size_t) L * kNg);
        for (int l = 0; l < L; ++l) {
            for (int g = 0; g < kNg; ++g) {
                alv[(size_t) l * kNg + g] = kA[g] * (1.0f + 0.11f * (float) l);
                dtv[(size_t) l * kNg + g] = kDt[g] * (1.0f - 0.013f * (float) l);
            }
        }
        float* da = nullptr;
        float* ddt = nullptr;
        up(&da, alv);
        up(&ddt, dtv);
        Buf st_o, st_p, y_o, y_p, hi_o, hi_p, mx_o, mx_p;
        st_o.alloc((size_t) kNg * kGdpState);
        st_p.alloc((size_t) kNg * kGdpState);
        y_o.alloc((size_t) TS * kNg * kGdpV);
        y_p.alloc((size_t) TS * kNg * kGdpV);
        hi_o.alloc((size_t) 3 * kLd);
        hi_p.alloc((size_t) 3 * kLd);
        mx_o.alloc((size_t) kNg * kGdpCh);
        mx_p.alloc((size_t) kNg * kGdpCh);
        int badbits = 0;
        bool guards = true;

        // one (layer, position) pair through both paths, from the same warm state
        auto compare = [&](int l, int t0, int nrow, bool report) {
            GdpGroupsArgs base = row_args(d, 0);
            base.a = da + (size_t) l * kNg;
            base.dt = ddt + (size_t) l * kNg;
            base.eps_norm = 1e-5f;
            st_o.fill_from(d.st_ref);
            for (int t = 0; t < nrow; ++t) {
                GdpGroupsArgs r = base;
                r.conv_win = d.conv + (size_t) (t0 + t) * kLd;
                r.alpha = d.alph + (size_t) (t0 + t) * 24;
                r.beta = d.bet + (size_t) (t0 + t) * 72;
                r.z = d.z + (size_t) (t0 + t) * kNg * kGdpV;
                r.state = r.state_out = st_o.p;
                r.y = y_o.p + (size_t) t * kNg * kGdpV;
                r.hist_out = hi_o.p;
                r.mixed = mx_o.p;
                CUDA_TRY(row_step(r, kNg, nullptr));
            }
            st_p.fill_from(d.st_ref);
            gdpchunk::GdpRowsArgs ra{};
            ra.row = base;
            ra.row.conv_win = d.conv + (size_t) t0 * kLd;
            ra.row.alpha = d.alph + (size_t) t0 * 24;
            ra.row.beta = d.bet + (size_t) t0 * 72;
            ra.row.z = d.z + (size_t) t0 * kNg * kGdpV;
            ra.row.state = ra.row.state_out = st_p.p;
            ra.row.y = y_p.p;
            ra.row.hist_out = hi_p.p;
            ra.row.mixed = mx_p.p;
            ra.T = nrow;
            ra.conv_row = kLd;
            ra.alpha_row = 24;
            ra.beta_row = 72;
            ra.z_row = kNg * kGdpV;
            ra.y_row = kNg * kGdpV;
            CUDA_TRY(gdpchunk::gdp_groups_rows_pipe(ra, kNg, nullptr));
            int b = bitdiff("state", st_o.p, st_p.p, (size_t) kNg * kGdpState);
            b += bitdiff("y", y_o.p, y_p.p, (size_t) nrow * kNg * kGdpV);
            b += bitdiff("hist", hi_o.p, hi_p.p, (size_t) 3 * kLd);
            b += bitdiff("mixed", mx_o.p, mx_p.p, (size_t) kNg * kGdpCh);
            guards = guards && st_p.guards_ok() && y_p.guards_ok() && hi_p.guards_ok() && mx_p.guards_ok();
            if (b && !report) {
                return b;
            }
            if (b) {
                std::printf("  layer %d, position %d, T=%d: %d differing floats\n", l, t0 - kRows, nrow, b);
            }
            return b;
        };

        for (int l = 0; l < L; ++l) {
            for (int pi = 0; pi < 4; ++pi) {
                badbits += compare(l, kRows + posv[pi], T, true);
            }
        }
        std::printf("\npipe vs the per-row loop, %d layers x 4 positions, T=%d: %d differing bits over state/y/hist/"
                    "mixed, canaries %s\n", L, T, badbits, guards ? "intact" : "OVERWRITTEN");
        // a chunk wider than one chain CTA's u park (100 = 64 + 36 rows) through the slice path
        const int wide = compare(3, kRows, 100, true);
        std::printf("pipe slice path T=100 (64 + 36): %d differing bits\n", wide);
        badbits += wide;
        pipe_bad = badbits;

        // timing at T = 64: the per-row loop against prep + chain, min of `iters` repeats
        const int Tt = kTmax;
        double us[3] = {0.0, 0.0, 0.0};
        time_pipe(d, Tt, iters, us);
        double us_row = 1e9;
        cudaEvent_t e0, e1;
        CUDA_TRY(cudaEventCreate(&e0));
        CUDA_TRY(cudaEventCreate(&e1));
        for (int r = 0; r < iters; ++r) {
            CUDA_TRY(cudaEventRecord(e0));
            for (int t = 0; t < Tt; ++t) {
                CUDA_TRY(row_step(row_args(d, kRows + t), kNg, nullptr));
            }
            CUDA_TRY(cudaEventRecord(e1));
            CUDA_TRY(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_TRY(cudaEventElapsedTime(&ms, e0, e1));
            us_row = r == 0 ? ms * 1000.0 : std::min(us_row, (double) ms * 1000.0);
        }
        // the chain's own clock: block 0's row loop and deferred epilogue, at T = 64
        unsigned long long clk[4] = {};
        gdpchunk::GdpRowsArgs ra{};
        ra.row = row_args(d, kRows);
        ra.row.state = ra.row.state_out = d.st_chunk;
        ra.row.y = d.ychunk;
        ra.T = Tt;
        ra.conv_row = kLd;
        ra.alpha_row = 24;
        ra.beta_row = 72;
        ra.z_row = kNg * kGdpV;
        ra.y_row = kNg * kGdpV;
        gdppipe::GdpPipeArgs p{};
        p.row = ra.row;
        p.T = Tt;
        p.ng = kNg;
        p.conv_row = kLd;
        p.alpha_row = 24;
        p.beta_row = 72;
        p.z_row = kNg * kGdpV;
        p.y_row = kNg * kGdpV;
        int dev = 0;
        CUDA_TRY(cudaGetDevice(&dev));
        p.scr = gdppipe::gdp_pipe_scratch(dev, kNg, Tt, kLd);
        unsigned long long* dclk = nullptr;
        CUDA_TRY(cudaMalloc((void**) &dclk, 4 * sizeof(unsigned long long)));
        gdppipe::gdp_pipe_prep_kernel<<<dim3((unsigned) Tt, (unsigned) kNg), kGdpS, 0, nullptr>>>(p);
        gdppipe::gdp_pipe_chain_kernel<true, 8><<<kNg, kGdpS, 0, nullptr>>>(p, dclk);
        CUDA_TRY(cudaMemcpy(clk, dclk, 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaEventDestroy(e0));
        CUDA_TRY(cudaEventDestroy(e1));

        std::printf("\nus per layer at T=%d, %d groups (min of %d repeats; pipe = prep + chain)\n", Tt, kNg, iters);
        std::printf("  per-row loop  %8.2f   %6.3f us/row\n", us_row, us_row / Tt);
        std::printf("  pipe          %8.2f   %6.3f us/row   (prep %6.2f + chain %6.2f)\n", us[2], us[2] / Tt, us[0],
                    us[1]);
        std::printf("  gdn stage, 32 layers: per-row %7.3f ms   pipe %7.3f ms   %.2fx\n", 32.0 * us_row / 1000.0,
                    32.0 * us[2] / 1000.0, us_row / us[2]);
        std::printf("  chain clock (block 0, %d rows): %llu cycles total, %llu a row (lane 0 computes %llu, %llu a "
                    "row); deferred epilogue %llu\n",
                    Tt, clk[1] - clk[0], (clk[1] - clk[0]) / (unsigned long long) Tt, clk[3],
                    clk[3] / (unsigned long long) Tt, clk[2] - clk[1]);
    }

    std::printf("\nphases of the chunk path (us): prep a / prep b / rec / epilogue\n");
    for (int it = 0; it < NT; ++it) {
        double ph[4], ph1[4], ph8[4];
        time_phases<4>(d, Tset[(size_t) it], iters, ph);
        time_phases<1>(d, Tset[(size_t) it], iters, ph1);
        time_phases<8>(d, Tset[(size_t) it], iters, ph8);
        std::printf("  T=%2d  %7.2f  %7.2f  s1 %7.2f  s4 %7.2f  s8 %7.2f  epi %7.2f\n", Tset[(size_t) it], ph1[0],
                    ph1[1], ph1[2], ph[2], ph8[2], ph[3]);
    }
    std::printf("\nmax abs over all T and splits: y %.3e, state %.3e\n", *std::max_element(yerr.begin(), yerr.end()),
                *std::max_element(serr.begin(), serr.end()));
    if (bad) {
        std::printf("FAIL: %d non-finite results\n", bad);
        return 1;
    }
    if (pipe_bad) {
        std::printf("FAIL: pipe is not bit-identical to the per-row step (%d differing floats)\n", pipe_bad);
        return 1;
    }
    return 0;
}
