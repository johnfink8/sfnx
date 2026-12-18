// The token embedding's device read (src/chonk_embed.cuh) on the real token_embd rows: bit-for-bit the values the
// host's q8_0_dequant_row produces, a peer card's slice as well as its own, a captured launch replaying another id,
// and what the move off the host saves per token.
//
// It stages the vocabulary's Q8_0 rows the way the loader stages them into the arena (each card's row range as one
// contiguous run of 34-byte rows), runs one launch per card into the three residual streams, and compares every
// stream with q8_0_dequant_row over the GGUF mapping. Then:
//   - the graph check captures chonk_embed on card 0 (a row card 0 does not hold, so the peer read is in the graph),
//     stages a different id, replays, and compares again: the launch's parameters never change.
//   - the timing interleaves today's embedding block (host dequant + 3 pageable H2D memcpys a card + the stream
//     sync) with the new one (4 pinned bytes + one launch a card, no sync), min and median of each.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets \
//          -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -Xcompiler -pthread \
//          -o /tmp/chonk_embed_test tools/chonk_embed_test.cu src/gguf.cpp
// Run:   CUDA_VISIBLE_DEVICES=1,2 /tmp/chonk_embed_test \
//          /home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf [--gpus 1,2] \
//          [--reps 200]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/chonk_embed.cuh"
#include "../src/chonk_graph.cuh"
#include "../src/gguf.hpp"

namespace {

int g_fail = 0;

void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++g_fail;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double lowest(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}

std::vector<int> parse_gpus(const char* s) {
    std::vector<int> devs;
    const std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        const size_t comma = str.find(',', p);
        const std::string one = str.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        if (!one.empty()) devs.push_back(std::stoi(one));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (devs.empty() || devs.size() > fnx::kEmbedMaxCards) throw std::runtime_error("--gpus: 1..8 devices");
    return devs;
}

// chonk_plan.hpp's split of ne1 rows over n cards, and the same range in card c
int64_t run_lo(int64_t total, int n, int c) {
    const int64_t q = total / n, r = total % n;
    return c * q + (c < r ? c : r);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The reference the host path produces: one row of the GGUF mapping, dequantized by the engine's own function.
std::vector<float> host_row(const fnx::Tensor& te, int id, int n) {
    std::vector<float> out((size_t) n);
    fnx::q8_0_dequant_row((const fnx::q8_0_block*) (te.data + (size_t) id * te.row_bytes()), out.data(), n);
    return out;
}

int first_bad(const std::vector<float>& got, const std::vector<float>& want, int n) {
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < n; ++i) {
            const size_t k = (size_t) s * n + i;
            if (std::memcmp(&got[k], &want[(size_t) i], sizeof(float)) != 0) return (int) k;
        }
    }
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string model, gpus = "1,2";
    int reps = 200;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--gpus" && i + 1 < argc) gpus = argv[++i];
            else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else if (model.empty()) model = a;
            else throw std::runtime_error("unexpected argument " + a);
        }
        if (model.empty()) {
            std::fprintf(stderr, "usage: %s MODEL.gguf [--gpus 1,2] [--reps 200]\n", argv[0]);
            return 2;
        }
        if (reps < 8) throw std::runtime_error("--reps must be at least 8");
        const std::vector<int> devs = parse_gpus(gpus.c_str());
        const int nc = (int) devs.size();

        fnx::Gguf g(model);
        const fnx::Tensor& te = g.t("token_embd.weight");
        if (te.type != fnx::T_Q8_0) throw std::runtime_error("token_embd.weight is not Q8_0");
        const int n = (int) te.ne[0], vocab = (int) te.ne[1];
        if (n % fnx::Q8_0_QK != 0 || n <= 0) throw std::runtime_error("token_embd.weight's row is not a Q8_0 row");
        const size_t rowb = te.row_bytes();
        if (rowb != (size_t) (n / fnx::Q8_0_QK) * sizeof(fnx::q8_0_block))
            throw std::runtime_error("token_embd.weight's row is not contiguous Q8_0 blocks");
        if (te.nrows() != vocab) throw std::runtime_error("token_embd.weight is not one row a token");
        std::printf("chonk_embed_test: %s\ntoken_embd.weight: %d x %d Q8_0, %zu bytes a row, %d card(s)\n", model.c_str(),
                    n, vocab, rowb, nc);

        // Each card's slice of the vocabulary, copied the way the loader copies it into the arena: the GGUF's rows
        // [lo, hi) as one contiguous run. x is the residual streams' 3n floats.
        std::vector<int64_t> lo((size_t) nc), hi((size_t) nc);
        std::vector<uint8_t*> slice((size_t) nc, nullptr);
        std::vector<float*> x((size_t) nc, nullptr);
        std::vector<cudaStream_t> stream((size_t) nc, nullptr);
        fnx::EmbedSlices sl;
        sl.n = nc;
        for (int c = 0; c < nc; ++c) {
            lo[(size_t) c] = run_lo(vocab, nc, c);
            hi[(size_t) c] = run_lo(vocab, nc, c + 1);
            const size_t bytes = (size_t) (hi[(size_t) c] - lo[(size_t) c]) * rowb;
            ck(cudaSetDevice(devs[(size_t) c]), "cudaSetDevice");
            ck(cudaMalloc((void**) &slice[(size_t) c], bytes), "cudaMalloc slice");
            ck(cudaMemcpy(slice[(size_t) c], te.data + (size_t) lo[(size_t) c] * rowb, bytes, cudaMemcpyHostToDevice),
               "slice H2D");
            ck(cudaMalloc((void**) &x[(size_t) c], (size_t) 3 * n * sizeof(float)), "cudaMalloc x");
            ck(cudaStreamCreate(&stream[(size_t) c]), "cudaStreamCreate");
            sl.s[c].w = slice[(size_t) c];
            sl.s[c].row0 = (int) lo[(size_t) c];
            sl.s[c].rows = (int) (hi[(size_t) c] - lo[(size_t) c]);
            std::printf("  card %d (gpu %d): rows [%lld, %lld)\n", c, devs[(size_t) c], (long long) lo[(size_t) c],
                        (long long) hi[(size_t) c]);
        }

        // peer access both ways: a card reads the slice whose range holds the row
        bool peer = nc == 1;
        for (int c = 0; c < nc; ++c) {
            for (int d = 0; d < nc; ++d) {
                if (c == d) continue;
                ck(cudaSetDevice(devs[(size_t) c]), "cudaSetDevice");
                const cudaError_t e = cudaDeviceEnablePeerAccess(devs[(size_t) d], 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    std::printf("WARN: gpu %d -> gpu %d peer access: %s\n", devs[(size_t) c], devs[(size_t) d],
                                cudaGetErrorString(e));
                    cudaGetLastError();
                } else {
                    peer = true;
                }
            }
        }
        if (nc > 1 && !peer) throw std::runtime_error("no peer access between the cards: the cross-slice read cannot run");

        // ids from both ends of every card's range, the boundaries, and a deterministic spread
        std::vector<int> ids = {0, 1, 2, 31, 32, 33, 3071, 3072, vocab - 1};
        for (int c = 0; c < nc; ++c) {
            for (int64_t d = -1; d <= 1; ++d) {
                const int64_t id = lo[(size_t) c] + d;
                if (id >= 0 && id < vocab) ids.push_back((int) id);
            }
        }
        uint64_t rng = 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < 24; ++i) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            ids.push_back((int) ((rng >> 33) % (uint64_t) vocab));
        }

        // ---- correctness: every stream against the host's dequantization, bit for bit ------------------------------- #
        const std::vector<float> nan3((size_t) 3 * n, NAN);
        int checked = 0;
        for (int id : ids) {
            for (int c = 0; c < nc; ++c) {
                ck(cudaSetDevice(devs[(size_t) c]), "cudaSetDevice");
                ck(cudaMemcpyAsync(x[(size_t) c], nan3.data(), nan3.size() * sizeof(float), cudaMemcpyHostToDevice,
                                   stream[(size_t) c]), "x NaN fill");
                ck(fnx::chonk_embed(id, sl, x[(size_t) c], n, stream[(size_t) c]), "chonk_embed");
            }
            const std::vector<float> want = host_row(te, id, n);
            for (int c = 0; c < nc; ++c) {
                ck(cudaSetDevice(devs[(size_t) c]), "cudaSetDevice");
                ck(cudaStreamSynchronize(stream[(size_t) c]), "embedding sync");
                std::vector<float> got(nan3.size());
                ck(cudaMemcpy(got.data(), x[(size_t) c], got.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "x D2H");
                const int bad = first_bad(got, want, n);
                if (bad >= 0) {
                    fail("card " + std::to_string(c) + " id " + std::to_string(id) + ": x[" + std::to_string(bad) +
                         "] = " + std::to_string(got[(size_t) bad]) + ", host dequantization gives " +
                         std::to_string(want[(size_t) (bad % n)]));
                }
            }
            ++checked;
        }
        std::printf("correctness: %d ids x %d card(s), every x value bit-identical to q8_0_dequant_row\n", checked, nc);

        // ---- a captured launch replays a different id ---------------------------------------------------------------- #
        if (peer && nc > 1) {
            const int id_a = (int) lo[1] + 3;   // card 0 does not hold it: the peer read is inside the graph
            const int id_b = (int) lo[0] + 5;   // card 0's own slice
            ck(cudaSetDevice(devs[0]), "cudaSetDevice");
            fnx::chonk::TokenGraph tg;
            const cudaError_t ce = tg.capture(stream[0], [&] {
                ck(fnx::chonk_embed(id_a, sl, x[0], n, stream[0]), "captured chonk_embed");
            });
            if (ce != cudaSuccess) {
                fail(std::string("capture of chonk_embed: ") + cudaGetErrorString(ce));
            } else {
                for (const auto& [id, why] : {std::pair<int, const char*> {id_b, "replay, card 0's own row"},
                                              {id_a, "replay, the peer's row"}}) {
                    *fnx::chonk_embed_tok_stage() = id;
                    ck(cudaSetDevice(devs[0]), "cudaSetDevice");
                    ck(tg.launch(stream[0]), "graph launch");
                    ck(cudaStreamSynchronize(stream[0]), "graph sync");
                    std::vector<float> got((size_t) 3 * n);
                    ck(cudaMemcpy(got.data(), x[0], got.size() * sizeof(float), cudaMemcpyDeviceToHost), "x D2H");
                    const std::vector<float> want = host_row(te, id, n);
                    const int bad = first_bad(got, want, n);
                    if (bad >= 0) fail(std::string("graph ") + why + ", id " + std::to_string(id) + ": x[" +
                                       std::to_string(bad) + "] differs");
                }
                std::printf("graph: chonk_embed captured on gpu %d (%zu nodes), replayed two ids, both bit-identical\n",
                            devs[0], tg.nodes);
            }
        }

        // ---- timing: today's block against the new one --------------------------------------------------------------- #
        // old: host dequantization into a pageable vector, 3 H2D memcpys a card, then the stream sync token() had.
        // new: stage the id (4 pinned bytes) and launch, once a card; no sync, exactly what token() now does.
        const std::vector<float> nanx(nan3.size(), NAN);
        std::vector<float> hemb((size_t) n, 0.f);
        auto sync_all = [&] { for (int c = 0; c < nc; ++c) { cudaSetDevice(devs[(size_t) c]); ck(cudaStreamSynchronize(stream[(size_t) c]), "sync"); } };
        auto old_path = [&](int id) {
            fnx::q8_0_dequant_row((const fnx::q8_0_block*) (te.data + (size_t) id * te.row_bytes()), hemb.data(), n);
            for (int c = 0; c < nc; ++c) {
                cudaSetDevice(devs[(size_t) c]);
                for (int s = 0; s < 3; ++s)
                    ck(cudaMemcpyAsync(x[(size_t) c] + (size_t) s * n, hemb.data(), (size_t) n * sizeof(float),
                                       cudaMemcpyHostToDevice, stream[(size_t) c]), "embedding H2D");
            }
            sync_all();
        };
        auto new_path = [&](int id) {
            for (int c = 0; c < nc; ++c) {
                cudaSetDevice(devs[(size_t) c]);
                ck(fnx::chonk_embed(id, sl, x[(size_t) c], n, stream[(size_t) c]), "chonk_embed");
            }
        };
        auto new_drained = [&](int id) { new_path(id); sync_all(); };

        std::vector<double> t_old, t_new, t_news;
        for (int rep = 0; rep < reps; ++rep) {
            const int id = ids[(size_t) rep % ids.size()];
            sync_all();
            if ((rep & 1) == 0) {
                double t0 = now_ms();
                old_path(id);
                t_old.push_back(now_ms() - t0);
                t0 = now_ms();
                new_path(id);
                t_new.push_back(now_ms() - t0);
            } else {
                double t0 = now_ms();
                new_path(id);
                t_new.push_back(now_ms() - t0);
                sync_all();
                t0 = now_ms();
                old_path(id);
                t_old.push_back(now_ms() - t0);
            }
            sync_all();
            double t0 = now_ms();
            new_drained(id);
            t_news.push_back(now_ms() - t0);
        }
        // the new path must produce the old path's values, not merely the host's
        for (int rep = 0; rep < 4; ++rep) {
            const int id = ids[(size_t) rep];
            old_path(id);
            std::vector<std::vector<float>> a((size_t) nc);
            for (int c = 0; c < nc; ++c) {
                a[(size_t) c].resize(nanx.size());
                cudaSetDevice(devs[(size_t) c]);
                ck(cudaMemcpy(a[(size_t) c].data(), x[(size_t) c], a[(size_t) c].size() * sizeof(float),
                              cudaMemcpyDeviceToHost), "x D2H");
            }
            new_path(id);
            for (int c = 0; c < nc; ++c) {
                cudaSetDevice(devs[(size_t) c]);
                ck(cudaStreamSynchronize(stream[(size_t) c]), "sync");
                std::vector<float> b(nanx.size());
                ck(cudaMemcpy(b.data(), x[(size_t) c], b.size() * sizeof(float), cudaMemcpyDeviceToHost), "x D2H");
                if (!same_bits(a[(size_t) c], b)) fail("new path != old path on id " + std::to_string(id) + ", card " +
                                                       std::to_string(c));
            }
        }

        const double old_med = median(t_old), new_med = median(t_new), news_med = median(t_news);
        std::printf("embedding stage, %d reps over %zu ids, %d card(s):\n", reps, ids.size(), nc);
        std::printf("  today: host dequant + 3 pageable H2D a card + sync   %.1f us/token (min %.1f)\n",
                    old_med * 1e3, lowest(t_old) * 1e3);
        std::printf("  now:   4 pinned bytes + one launch a card, no sync   %.1f us/token (min %.1f)\n",
                    new_med * 1e3, lowest(t_new) * 1e3);
        std::printf("  saved on the host's critical path                    %.1f us/token (%.4f ms)\n",
                    (old_med - new_med) * 1e3, old_med - new_med);
        std::printf("  now, launch to fully drained device                  %.1f us/token (min %.1f)\n", news_med * 1e3,
                    lowest(t_news) * 1e3);
        if (old_med - news_med > 0) std::printf("  even launch-to-drain beats today by                  %.1f us/token\n",
                                                (old_med - news_med) * 1e3);

        for (int c = 0; c < nc; ++c) {
            cudaSetDevice(devs[(size_t) c]);
            if (stream[(size_t) c] != nullptr) cudaStreamDestroy(stream[(size_t) c]);
            if (x[(size_t) c] != nullptr) cudaFree(x[(size_t) c]);
            if (slice[(size_t) c] != nullptr) cudaFree(slice[(size_t) c]);
        }
        std::printf("chonk_embed_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_embed_test: %s\n", e.what());
        return 1;
    }
}
