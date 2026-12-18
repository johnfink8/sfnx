// The loader's packed MXFP4 expert slices, byte for byte against a host packing of the same GGUF rows.
//
// CHONK_MOE_PACK makes chonk_load.cu stage the routed experts in chonk_moe_pack.hpp's layout (an expert's code plane,
// then its scale plane). The loader's byte accounting only proves the slice is the planned *size*; this reads the
// slices back and compares them with moe_pack_expert_host, for every expert on every card and both routed matrices --
// the up (a ROWS slice, rows [row0, row0 + nrows)) and the down (a COLS slice, columns [col0, col0 + ncols)).
//
// Build: /usr/local/cuda/bin/nvcc -O2 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_27B=0 -DFNX_CHONK=1 -Xcompiler -pthread
//          tools/chonk_packcheck.cpp src/chonk_load.cu src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
//          -o bin/chonk_packcheck
// Run:   CHONK_MOE_PACK=1 bin/chonk_packcheck [MODEL.gguf]      (two cards, gpus 1 and 2, 27 GB each)
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/chonk_load.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_moe_pack.hpp"
#include "../src/chonk_plan.hpp"

int main(int argc, char** argv) {
    const char* model = argc > 1 ? argv[1] : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    try {
        fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, 2);
        std::vector<int> devs{1, 2};
        fnx::chonk::Loaded l = fnx::chonk::load_cards(plan, devs);
        int bad = 0;
        for (int c = 0; c < 2; ++c) {
            for (const char* nm : {"blk.10.ffn_up_exps.weight", "blk.10.ffn_down_exps.weight"}) {
                const fnx::chonk::TensorRef* r = fnx::chonk::find(l, c, nm);
                if (r == nullptr) { std::printf("missing %s on card %d\n", nm, c); ++bad; continue; }
                const fnx::Tensor& t = g.t(nm);
                const bool rows = std::strcmp(nm, "blk.10.ffn_up_exps.weight") == 0;
                const int nb = rows ? (int) (t.ne[0] / 32) : (int) (r->ncols / 32);
                const int erows = rows ? (int) r->nrows : (int) t.ne[1];
                const size_t ebytes = (size_t) nb * (size_t) erows * 17;
                const size_t rowb = t.row_bytes();
                const size_t cbyte = rows ? 0 : (size_t) (r->col0 / 32) * 17;
                std::printf("%s card %d: %s, nb %d, rows %d, %zu bytes an expert, row0 %lld col0 %lld\n", nm, c,
                            (const char*) (r->packed ? "packed" : "RAW"), nb, erows, ebytes, (long long) r->row0,
                            (long long) r->col0);
                cudaSetDevice(devs[(size_t) c]);
                std::vector<unsigned char> got(ebytes), want(ebytes);
                for (int e = 0; e < (int) t.ne[2]; ++e) {
                    const unsigned char* src = t.data + (size_t) (e * t.ne[1] + (rows ? r->row0 : 0)) * rowb + cbyte;
                    fnx::moe_pack_expert_host(want.data(), src, rowb, nb, erows);
                    if (cudaMemcpy(got.data(), (const unsigned char*) r->ptr + (size_t) e * ebytes, ebytes,
                                   cudaMemcpyDeviceToHost) != cudaSuccess) {
                        std::printf("  memcpy failed\n"); ++bad; break;
                    }
                    if (std::memcmp(got.data(), want.data(), ebytes) != 0) {
                        size_t at = 0;
                        while (at < ebytes && got[at] == want[at]) ++at;
                        std::printf("  expert %d differs at byte %zu of %zu (got %02x want %02x)\n", e, at, ebytes,
                                    got[at], want[at]);
                        ++bad;
                        if (bad > 4) break;
                    }
                }
                if (bad == 0) std::printf("  all %d experts byte-identical to the host packing\n", (int) t.ne[2]);
            }
        }
        fnx::chonk::release(l);
        std::printf(bad == 0 ? "PASS: the loader's packed slices match the host packing\n"
                             : "FAIL: %d mismatches\n", bad);
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "packcheck: %s\n", e.what());
        return 1;
    }
}
