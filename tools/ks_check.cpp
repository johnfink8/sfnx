// Host-only check of the loader's K-quant repack (src/quant_host.hpp ks_block): every Q5_K and Q6_K tensor of a model,
// on rows spread through it, decoded from the repacked 32-column blocks, must equal ggml's own dequantization bit for
// bit (each value is one f32 rounding either way: d sc and dmin m are exact products). It checks the repack and the
// host decoder only: the kernels' own decoders of these blocks (moe_w.cuh, moe.cuh, moe_mma.cuh) are judged by the exact
// check's logits.
// make bin/ks_check (or make ref) && bin/ks_check MODEL.gguf [ROWS]   (ROWS per tensor, default 64; the first shard of a split model)
#include "../src/gguf.hpp"
#include "../src/quant_host.hpp"

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [ROWS]\n", argv[0]);
        return 2;
    }
    const int want = argc == 3 ? std::atoi(argv[2]) : 64;
    if (want < 1) {
        std::fprintf(stderr, "ks_check: ROWS must be at least 1\n");
        return 2;
    }
    try {
        const fnx::Gguf g(argv[1]);
        int tensors = 0, bad = 0;
        long long rows_checked = 0;
        for (const auto& kv : g.tensors()) {
            const fnx::Tensor& t = kv.second;
            if (t.type != fnx::T_Q5_K && t.type != fnx::T_Q6_K) continue;
            const ggml_type gt = t.type == fnx::T_Q5_K ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K;
            const auto* tr = ggml_get_type_traits(gt);
            if (!tr || !tr->to_float) throw std::runtime_error("ggml has no to_float for " + t.name);
            const int64_t nrows = t.nrows(), step = nrows > want ? nrows / want : 1;
            std::vector<float> ref((size_t) t.ne[0]);
            int64_t first_bad = -1;
            for (int64_t r = 0; r < nrows; r = r + step < nrows || r == nrows - 1 ? r + step : nrows - 1) {
                fnx::Tensor row = t;
                row.ne[1] = row.ne[2] = row.ne[3] = 1;
                row.data = t.data + (size_t) r * t.row_bytes();
                row.nbytes = t.row_bytes();
                const std::vector<float> got = fnx::dequant(row);
                tr->to_float(row.data, ref.data(), t.ne[0]);
                for (int64_t i = 0; i < t.ne[0]; ++i)
                    if (std::memcmp(&got[(size_t) i], &ref[(size_t) i], 4) != 0) {
                        if (first_bad < 0)
                            std::fprintf(stderr, "%s row %lld value %lld: repacked %.9g, ggml %.9g\n", t.name.c_str(), (long long) r,
                                         (long long) i, got[(size_t) i], ref[(size_t) i]);
                        first_bad = r;
                        break;
                    }
                ++rows_checked;
                if (r == nrows - 1) break;
            }
            ++tensors;
            if (first_bad >= 0) ++bad;
        }
        if (!tensors) {
            std::fprintf(stderr, "ks_check: %s has no Q5_K or Q6_K tensor\n", argv[1]);
            return 1;
        }
        std::printf("ks_check: %d Q5_K/Q6_K tensors, %lld rows: %s\n", tensors, rows_checked, bad ? "MISMATCH" : "all equal");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ks_check: %s\n", e.what());
        return 1;
    }
}
