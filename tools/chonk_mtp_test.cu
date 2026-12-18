// The MTP draft shard on the cards: its placement, its arena's accounting, its own caches, one draft step.
//
//   nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_35B=0 -DFNX_CHONK=1 -Xcompiler -pthread
//        -Xlinker --allow-multiple-definition -o bin/chonk_mtp_test tools/chonk_mtp_test.cu src/chonk_mtp.cu
//        src/chonk_load.cu src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
//   bin/chonk_mtp_test SHARD.gguf TRUNK.gguf [--gpus 1,2] [--max-pos 2048] [--steps 3]
//                                      [--tokens data/chonk-ref/prompt-instr.bin]
//
// Prints: the shard's tensors and the bytes each card holds of them, the arena's planned/allocated/copied (asserted
// equal), the free VRAM a card had before and after, the load's own seconds, and one draft step's time and output.
//
// What it cannot check here: the draft's *numbers*. A draft step's logits are the trunk's head over this layer's
// output, so a reference is llama.cpp 80ca635's draft-mtp path (common/speculative.cpp) -- a draft context for this
// shard at the same prompt positions, with the same trunk read as its h input. Nothing in this repository produces
// that yet; data/chonk-ref/mxfp4-greedy.lgr holds the *trunk's* logits for the same prompt, which fixes the h the
// draft would see at each position but not the draft's answer. Until that reference exists the step is checked for
// shape and for the two cards agreeing with each other (only the 768-latent is split, so the layer's output must be
// identical on every card), which is what the run prints.
#include "../src/chonk_mtp.cuh"

#include "../src/chonk_attn.cuh"
#include "../src/chonk_dsa_f16.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ref_tokens.hpp"

namespace {

using namespace fnx;
using namespace fnx::chonk;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("  FAIL %s\n", what.c_str());
    ++failures;
}

std::string mib(size_t b) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f MiB", (double) b / (1024.0 * 1024.0));
    return buf;
}

std::string gib(size_t b) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.3f GiB", (double) b / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

std::vector<int> parse_gpus(const char* s) {
    std::vector<int> devs;
    const std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        const size_t comma = str.find(',', p);
        const std::string one = str.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        if (one.empty()) throw std::runtime_error("--gpus: empty device index");
        devs.push_back(std::stoi(one));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (devs.empty()) throw std::runtime_error("--gpus: no devices");
    return devs;
}

// the bytes one slice takes, as chonk_plan.hpp's and chonk_load.cu's rules give them
size_t slice_bytes(const TensorPlan& tp, const Slice& s) {
    const Tensor& t = *tp.t;
    if (tp.split == Split::COPY) return t.nbytes;
    if (tp.split == Split::ROWS) return (size_t) s.nrows * t.ne[2] * (size_t) (t.ne[0] / 32) * 17;
    return (size_t) t.ne[1] * t.ne[2] * (size_t) (s.ncols / 32) * 17;
}

const char* split_name(Split s) {
    return s == Split::COPY ? "copy" : s == Split::ROWS ? "rows" : "cols";
}

void sync(int dev) {
    cudaSetDevice(dev);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cudaGetLastError()));
}

}  // namespace

int main(int argc, char** argv) {
    std::string shard_path, trunk_path, tokens_path = "data/chonk-ref/prompt-instr.bin";
    std::vector<int> devs{1, 2};
    int max_pos = 2048, steps = 3;
    try {
        for (int i = 1; i < argc; ++i) {
            auto arg = [&](const char* name) -> const char* {
                if (i + 1 >= argc) throw std::runtime_error(std::string(name) + " needs a value");
                return argv[++i];
            };
            if (std::strcmp(argv[i], "--gpus") == 0) devs = parse_gpus(arg("--gpus"));
            else if (std::strcmp(argv[i], "--max-pos") == 0) max_pos = std::stoi(arg("--max-pos"));
            else if (std::strcmp(argv[i], "--steps") == 0) steps = std::stoi(arg("--steps"));
            else if (std::strcmp(argv[i], "--tokens") == 0) tokens_path = arg("--tokens");
            else if (argv[i][0] == '-') throw std::runtime_error(std::string("unknown option ") + argv[i]);
            else if (shard_path.empty()) shard_path = argv[i];
            else if (trunk_path.empty()) trunk_path = argv[i];
            else throw std::runtime_error("two model paths, not three");
        }
        if (shard_path.empty() || trunk_path.empty()) {
            std::fprintf(stderr, "usage: chonk_mtp_test SHARD.gguf TRUNK.gguf [--gpus 1,2] [--max-pos 2048] "
                                 "[--steps 3] [--tokens FILE]\n");
            return 2;
        }
        if (steps < 1 || steps > max_pos) throw std::runtime_error("--steps outside 1..max_pos");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_mtp_test: %s\n", e.what());
        return 2;
    }

    try {
        Gguf shard(shard_path);
        Gguf trunk(trunk_path);
        std::printf("shard %s\n  %d tensor(s), %d shard(s)\ntrunk %s\n", shard_path.c_str(),
                    (int) shard.tensors().size(), shard.shards(), trunk_path.c_str());

        const MtpPlan plan = plan_mtp(shard, trunk, devs, max_pos);
        std::printf("plan: %d card(s) %d dev(s), max_pos %d\n", plan.ncard, (int) plan.devs.size(), plan.max_pos);
        size_t total = 0, replicated = 0;
        for (int c = 0; c < plan.ncard; ++c) {
            std::printf("  card %d: %s\n", c, mib(plan.cards.bytes[(size_t) c]).c_str());
            total += plan.cards.bytes[(size_t) c];
        }
        for (const TensorPlan& tp : plan.cards.tensors) {
            if (tp.split != Split::COPY) continue;
            replicated += tp.t->nbytes;
            std::printf("  replicated %-40s %s\n", tp.name.c_str(), mib(tp.t->nbytes).c_str());
        }
        for (const TensorPlan& tp : plan.cards.tensors) {
            if (tp.split == Split::COPY) continue;
            for (int c = 0; c < plan.ncard; ++c)
                for (const Slice& s : tp.slices) {
                    if (s.card != c) continue;
                    std::printf("  %-40s card %d %s [%lld, %lld) %s\n", tp.name.c_str(), c, split_name(tp.split),
                                (long long) (tp.split == Split::ROWS ? s.row0 : s.col0),
                                (long long) (tp.split == Split::ROWS ? s.row0 + s.nrows : s.col0 + s.ncols),
                                mib(slice_bytes(tp, s)).c_str());
                }
        }
        std::printf("  arena total %s over %d card(s); shard's layer %s, of which f32-gathered %s; duplicated (not "
                    "copied) %s\n",
                    gib(total).c_str(), plan.ncard, gib(plan.weights_bytes).c_str(),
                    gib(plan.gathered_bytes).c_str(), gib(plan.skipped_bytes).c_str());
        // the accounting the loader enforces, ahead of it: the layer once, plus a copy of every replicated tensor a card
        check(total == plan.weights_bytes - plan.gathered_bytes + (size_t) (plan.ncard - 1) * replicated,
              "arena total = the layer less what the cards read as f32, plus the replicated tensors on the extra cards");
        check(plan.skipped_bytes == (size_t) 2 * 3072 * 262144 * 2, "token_embd and output are the 3 GiB skipped");

        std::printf("loading...\n");
        std::vector<std::unique_ptr<Mtp>> holder;
        holder.push_back(Mtp::load(shard, plan));
        Mtp& mtp = *holder[0];
        std::printf("%s", mtp.report().c_str());
        std::printf("  expert stacks: %s\n", mtp.weights(0).up_exps.type == T_MXFP4 ? "ggml's 17-byte blocks"
                                                                                   : "chonk_moe_pack.hpp's planes");

        // the arenas' accounting, and that the duplicated pair is not in them
        for (int c = 0; c < mtp.ncard(); ++c) {
            const CardLoad& cl = mtp.card_load(c);
            const std::string at = "card " + std::to_string(c);
            check(cl.allocated == cl.planned, at + ": allocated == planned");
            check(cl.copied == cl.planned, at + ": copied == planned");
            check(cl.planned == plan.cards.bytes[(size_t) c], at + ": the loader's plan is the plan's");
            check(!cl.refs.empty(), at + ": slices");
            for (const TensorRef& r : cl.refs)
                check(r.name != "token_embd.weight" && r.name != "output.weight",
                      at + ": the duplicated pair is not in the arena (" + r.name + ")");
        }

        // the arena's contents: a slice starts where the plan says it does (a row of a COPY tensor, the ROWS row0 of
        // card 1's expert stack, the COLS byte offset of card 1's down stack)
        {
            auto cmp = [](int c, const char* what, const void* dev, const uint8_t* src, size_t n) {
                std::vector<uint8_t> have(n);
                cudaSetDevice(c);
                const bool ok = cudaMemcpy(have.data(), dev, n, cudaMemcpyDeviceToHost) == cudaSuccess &&
                                std::memcmp(have.data(), src, n) == 0;
                check(ok, std::string("card ") + std::to_string(c) + ": " + what + " starts where the plan says");
            };
            const Tensor& q = shard.t("blk.40.attn_q.weight");
            cmp(0, "attn_q row 0", mtp.weights(0).wq.w, q.data, 64);
            const bool raw = mtp.weights(0).up_exps.type == T_MXFP4;
            const Tensor& ue = shard.t("blk.40.ffn_up_exps.weight");
            for (int c = 0; c < mtp.ncard() && raw; ++c) {
                const MtpLin& l = mtp.weights(c).up_exps;
                const size_t row0 = (size_t) mtp.weights(c).ff0;   // this card's first FF row
                cmp(c, "ffn_up_exps expert 0's first row", l.w, ue.data + row0 * ue.row_bytes(), 64);
            }
            const Tensor& de = shard.t("blk.40.ffn_down_exps.weight");
            for (int c = 0; c < mtp.ncard() && raw; ++c) {
                const MtpLin& l = mtp.weights(c).down_exps;
                const size_t col0 = (size_t) mtp.weights(c).ff0;   // the same FF index: up's rows are down's columns
                cmp(c, "ffn_down_exps expert 0's first kept column", l.w, de.data + (col0 / 32) * 17, 64);
            }
        }

        // one draft step: e and x from the prompt's own token embeddings, at positions 0..
        const std::vector<int> toks = ref_tokens(tokens_path.c_str());
        if (toks.size() < 2) throw std::runtime_error("the prompt has fewer than two tokens");
        std::printf("prompt %s: %zu token(s), first %d %d %d\n", tokens_path.c_str(), toks.size(), toks[0],
                    toks.size() > 1 ? toks[1] : -1, toks.size() > 2 ? toks[2] : -1);
        if ((int) toks.size() < steps + 1) throw std::runtime_error("the prompt is shorter than the steps");
        std::vector<float*> hx((size_t) mtp.ncard(), nullptr);
        for (int c = 0; c < mtp.ncard(); ++c) {
            cudaSetDevice(mtp.card(c).dev);
            check(cudaMalloc((void**) &hx[(size_t) c], (size_t) MTP_N * sizeof(float)) == cudaSuccess, "hx alloc");
        }
        // a step a prompt token: e is the trunk's embedding of it and x a stand-in for the trunk's read (the same
        // row -- this checks the placement and measures the step; the draft's numbers need the trunk's h, see above)
        auto put_step_input = [&](int k) {
            mtp.embed(toks[(size_t) k]);
            const std::vector<float>& h = mtp.host_embed();
            for (int c = 0; c < mtp.ncard(); ++c) {
                cudaSetDevice(mtp.card(c).dev);
                cudaMemcpy(hx[(size_t) c], h.data(), (size_t) MTP_N * sizeof(float), cudaMemcpyHostToDevice);
            }
        };

        std::vector<std::vector<float>> outs((size_t) mtp.ncard());
        std::vector<float> prev;
        float prev_moved = 0.f;
        std::printf("one draft step x%d:\n", steps);
        for (int k = 0; k < steps; ++k) {
            put_step_input(k + 1);
            int tok = -1;
            cudaDeviceSynchronize();
            const double t0 = [] {
                using clk = std::chrono::steady_clock;
                return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
            }();
            mtp.step_skeleton(hx.data(), k, &tok);
            const double dt = [] {
                using clk = std::chrono::steady_clock;
                return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
            }() - t0;
            std::string line;
            char buf[128];
            for (int c = 0; c < mtp.ncard(); ++c) {
                mtp.read(c, mtp.card(c).out, outs[(size_t) c], MTP_N);
                float mx = 0.f, sum = 0.f;
                bool finite = true;
                for (float v : outs[(size_t) c]) {
                    if (!std::isfinite(v)) finite = false;
                    mx = std::fmax(mx, std::fabs(v));
                    sum += v;
                }
                check(finite, "card " + std::to_string(c) + ": the step's output is finite");
                std::snprintf(buf, sizeof buf, "  card %d max|x| %.6f sum %.3f", c, mx, sum);
                line += buf;
                if (c == 0) {
                    std::vector<float> att;
                    mtp.read(0, mtp.card(0).att, att, MTP_HEADS * MTP_HDIM);
                    float am = 0.f;
                    for (float v : att) am = std::fmax(am, std::fabs(v));
                    if (!prev.empty()) {
                        prev_moved = 0.f;
                        for (int i = 0; i < MTP_N; ++i)
                            prev_moved = std::fmax(prev_moved, std::fabs(outs[0][(size_t) i] - prev[(size_t) i]));
                        std::snprintf(buf, sizeof buf, "; this step moved the output by %.3e", prev_moved);
                        line += buf;
                    }
                    std::snprintf(buf, sizeof buf, "; max|att| %.4f", am);
                    line += buf;
                    prev = outs[0];
                }
            }
            if (mtp.ncard() > 1) {
                float worst = 0.f;
                for (int i = 0; i < MTP_N; ++i) {
                    float lo = outs[0][(size_t) i], hi = outs[0][(size_t) i];
                    for (int c = 1; c < mtp.ncard(); ++c) {
                        lo = std::fmin(lo, outs[(size_t) c][(size_t) i]);
                        hi = std::fmax(hi, outs[(size_t) c][(size_t) i]);
                    }
                    worst = std::fmax(worst, hi - lo);
                }
                std::snprintf(buf, sizeof buf, "; cards differ by %.3e", worst);
                line += buf;
                check(worst < 1e-5f, "the cards agree: only the 768-latent is split");
                if (k > 0) check(prev_moved > 1e-4f, "the step moved its output: the KV cache and the position matter");
            }
            std::printf("  step %d: %7.1f us, token %d%s\n", k, dt * 1e6, tok, line.c_str());
        }

        // one projection's numbers, on the weights the step just read: latent_down's row 0 against a host double dot
        {
            std::vector<float> rt, lat;
            mtp.read(0, mtp.card(0).rt, rt, MTP_N);
            mtp.read(0, mtp.card(0).latent, lat, MTP_LAT);
            const Tensor& t = shard.t("blk.40.ffn_latent_down.weight");
            const __half* row = reinterpret_cast<const __half*>(t.data);
            double s = 0.0;
            for (int i = 0; i < MTP_N; ++i) s += (double) __half2float(row[i]) * (double) rt[(size_t) i];
            const double got = lat[0];
            const double rel = std::fabs(got - s) / (1.0 + std::fabs(s));
            std::printf("latent_down row 0: host %.6f, card %.6f, rel %.2e\n", s, got, rel);
            check(rel < 2e-3, "a projection's row is the host's dot to f32 rounding");
        }

        // the indexer's own state, which the sliding-window step does not read: one append and index at position 0
        {
            MtpCard& b = mtp.card(0);
            cudaSetDevice(b.dev);
            chonk_dsa_f16_step(b.cur, b.idx_kc, plan.max_pos, 0, b.w.idx, b.dsa_mask, b.dsa_ids, b.dsa_n, b.dsa_work,
                               b.stream);
            sync(b.dev);
            int n = 0;
            float mask0 = -1.f;
            cudaMemcpy(&n, b.dsa_n, sizeof n, cudaMemcpyDeviceToHost);
            cudaMemcpy(&mask0, b.dsa_mask, sizeof mask0, cudaMemcpyDeviceToHost);
            std::printf("indexer: n_kept %d, mask[0] %g\n", n, mask0);
            check(n == 1, "the indexer keeps the one cached position");
        }

        for (float*& p : hx) {
            if (p != nullptr) cudaFree(p);
            p = nullptr;
        }
        std::printf("%s\n", failures == 0 ? "ok" : "FAILURES (see above)");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chonk_mtp_test: %s\n", e.what());
        return 1;
    }
}
