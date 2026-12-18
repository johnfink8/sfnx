// The loader's packed Q8_0 slices against chonk_q8_pack.cuh's device repack: byte-for-byte on every slice.
//
// The plan (CHONK_NOPACK unset) names the Q8_0 slices the loader stages already packed; load_cards writes them into
// the arena with q8_pack_host_block. This probe checks a packed load three ways per slice:
//   1. arena == q8_pack_host(the slice's gathered 34-byte blocks)   -- what the loader wrote is the host repack
//   2. q8_pack (device) == the same host image                      -- the device pass the loader replaced
//   3. qs plane and scale plane at the carve's offsets              -- the arena slice is a q8_pack_view
// Every slice's blocks are gathered here from the GGUF the way chonk_load.cu's slice rules say (a COLS slice one row
// at a time, a ROWS slice one expert at a time), so the arena's own placement is what is being compared.
//
// Build: /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_70 -ccbin g++-14 -DFNX_CHONK=1 -DFNX_27B=0 -DFNX_35B=0 \
//            -Xcompiler -pthread -o bin/chonk_pack_host_test tools/chonk_pack_host_test.cu src/chonk_load.cu \
//            src/chonk_model.cpp src/chonk_plan.cpp src/gguf.cpp
// Run:   bin/chonk_pack_host_test MODEL.gguf [--gpus 1,2]
#include "../src/chonk_load.hpp"
#include "../src/chonk_model.hpp"
#include "../src/chonk_plan.hpp"
#include "../src/chonk_q8_pack.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

[[noreturn]] void bad(const std::string& s) { throw std::runtime_error("pack_host_test: " + s); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) bad(std::string(what) + ": " + cudaGetErrorString(e));
}

bool ends_with(const std::string& s, const char* t) {
    const size_t n = std::strlen(t);
    return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
}

std::vector<int> parse_gpus(const char* s) {
    std::vector<int> devs;
    const std::string str(s);
    size_t p = 0;
    while (p < str.size()) {
        const size_t comma = str.find(',', p);
        devs.push_back(std::stoi(str.substr(p, comma == std::string::npos ? std::string::npos : comma - p)));
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    return devs;
}

// One slice's compact 34-byte blocks, as the copy path would stage them: COLS gathers w bytes out of every row, ROWS
// an expert's kept rows at a time.
std::vector<uint8_t> gather(const fnx::Tensor& t, const fnx::chonk::Slice& s, fnx::chonk::Split split) {
    const size_t blockb = sizeof(fnx::q8_0_block);
    const size_t rowb = t.row_bytes();
    std::vector<uint8_t> out;
    if (split == fnx::chonk::Split::COLS) {
        const size_t cbyte = (size_t) (s.col0 / 32) * blockb;
        const size_t w = (size_t) (s.ncols / 32) * blockb;
        const int64_t rows = t.ne[1] * t.ne[2];
        out.resize((size_t) rows * w);
        for (int64_t r = 0; r < rows; ++r)
            std::memcpy(out.data() + (size_t) r * w, t.data + (size_t) r * rowb + cbyte, w);
    } else {
        const size_t w = (size_t) s.nrows * rowb;
        out.resize(w * (size_t) t.ne[2]);
        for (int64_t e = 0; e < t.ne[2]; ++e)
            std::memcpy(out.data() + (size_t) e * w, t.data + (size_t) (e * t.ne[1] + s.row0) * rowb, w);
    }
    return out;
}

// The same blocks repacked by chonk_q8_pack.cuh's device pass, brought back: the layout the old second arena held.
std::vector<uint8_t> device_pack(const std::vector<uint8_t>& blocks, int dev) {
    ck(cudaSetDevice(dev), "cudaSetDevice");
    const int64_t nb = (int64_t) blocks.size() / (int64_t) sizeof(fnx::q8_0_block);
    std::vector<uint8_t> out(fnx::q8_pack_bytes(nb));
    void* src = nullptr;
    void* dst = nullptr;
    ck(cudaMalloc(&src, blocks.size()), "cudaMalloc blocks");
    ck(cudaMalloc(&dst, out.size()), "cudaMalloc packed");
    ck(cudaMemcpy(src, blocks.data(), blocks.size(), cudaMemcpyHostToDevice), "H2D blocks");
    fnx::q8_pack((const fnx::q8_0_block*) src, fnx::q8_pack_carve(dst, nb), nb);
    ck(cudaDeviceSynchronize(), "pack kernel");
    ck(cudaMemcpy(out.data(), dst, out.size(), cudaMemcpyDeviceToHost), "D2H packed");
    ck(cudaFree(src), "cudaFree blocks");
    ck(cudaFree(dst), "cudaFree packed");
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model;
        std::vector<int> devs{1, 2};
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--gpus") == 0 && i + 1 < argc) devs = parse_gpus(argv[++i]);
            else if (argv[i][0] == '-') bad(std::string("unknown option ") + argv[i]);
            else model = argv[i];
        }
        if (model.empty()) bad("usage: chonk_pack_host_test MODEL.gguf [--gpus 1,2]");

        const fnx::Gguf g(model);
        const fnx::chonk::Geometry geo = fnx::chonk::read_geometry(g);
        fnx::chonk::check_tensors(g, geo);
        const fnx::chonk::CardPlan plan = fnx::chonk::plan_cards(g, geo, (int) devs.size());

        int packed_tensors = 0;
        for (const fnx::chonk::TensorPlan& tp : plan.tensors) packed_tensors += tp.pack ? 1 : 0;
        if (packed_tensors == 0) bad("the plan packs nothing: CHONK_NOPACK is set?");
        std::printf("plan: %d packed Q8 tensors, cards:", packed_tensors);
        for (int c = 0; c < plan.ncard; ++c) std::printf(" %zu B", plan.bytes[(size_t) c]);
        std::printf("\n");
        std::fflush(stdout);

        fnx::chonk::Loaded l = fnx::chonk::load_cards(plan, devs);
        ck(cudaGetLastError(), "load left an error");   // the loader's own syncs should have raised it already

        std::vector<size_t> next((size_t) devs.size(), 0);
        int slices = 0, repack_only = 0, bad_host = 0, bad_device = 0, bad_carve = 0;
        size_t bytes = 0;
        for (const fnx::chonk::TensorPlan& tp : plan.tensors) {
            const bool old_arena = ends_with(tp.name, ".ffn_up_shexp.weight") ||
                                   ends_with(tp.name, ".ffn_down_shexp.weight") ||
                                   ends_with(tp.name, ".ffn_latent_up.weight");
            for (const fnx::chonk::Slice& s : tp.slices) {
                const fnx::chonk::CardLoad& cl = l.cards[(size_t) s.card];
                const fnx::chonk::TensorRef& r = cl.refs[next[(size_t) s.card]++];
                if (r.name != tp.name || r.packed != tp.pack) bad(tp.name + ": the refs are not in plan order");
                // the loader-packed slices, plus the three the 34-byte arena used to pack (chonk_moe_fused2 reads
                // those as 34-byte rows): the repack equality is checked on all of them, the arena only on the former
                if (!tp.pack && !old_arena) continue;
                const bool in_arena = tp.pack;

                const std::vector<uint8_t> blocks = gather(*tp.t, s, tp.split);
                const int64_t nb = (int64_t) blocks.size() / (int64_t) sizeof(fnx::q8_0_block);
                if (nb == 0) bad(tp.name + ": no blocks");
                const size_t pbytes = fnx::q8_pack_bytes(nb);

                // the host image, and the two planes the carve splits it into
                std::vector<uint8_t> host(pbytes);
                fnx::q8_pack_host((const fnx::q8_0_block*) blocks.data(), fnx::q8_pack_carve(host.data(), nb), nb);

                // the device repack of the same blocks
                const std::vector<uint8_t> dev = device_pack(blocks, cl.dev);

                // the arena slice the loader wrote
                bool h = false;
                if (in_arena) {
                    std::vector<uint8_t> arena(pbytes);
                    ck(cudaSetDevice(cl.dev), "cudaSetDevice");
                    ck(cudaMemcpy(arena.data(), r.ptr, pbytes, cudaMemcpyDeviceToHost), "D2H arena");
                    h = std::memcmp(arena.data(), host.data(), pbytes) != 0;
                } else {
                    ++repack_only;
                }

                const bool d = std::memcmp(dev.data(), host.data(), pbytes) != 0;
                if (h) {
                    ++bad_host;
                    std::printf("FAIL %s card %d: the arena differs from q8_pack_host (%lld blocks)\n", tp.name.c_str(),
                                s.card, (long long) nb);
                }
                if (d) {
                    ++bad_device;
                    std::printf("FAIL %s card %d: q8_pack differs from q8_pack_host (%lld blocks)\n", tp.name.c_str(),
                                s.card, (long long) nb);
                }
                // the carve at this base: qs 32 bytes a block, then the scales
                fnx::q8_pack_view v = fnx::q8_pack_carve(host.data(), nb);
                if ((size_t) ((const uint8_t*) v.d - host.data()) != (size_t) nb * 32) {
                    ++bad_carve;
                    std::printf("FAIL %s: the scale plane is not nblocks * 32 bytes in\n", tp.name.c_str());
                }
                bytes += pbytes;
                ++slices;
            }
        }
        std::fflush(stdout);
        fnx::chonk::release(l);

        std::printf("slices: %d (arena %d + repack-only %d), %.1f MB; host vs arena %s, host vs device %s, carve %s\n",
                    slices, slices - repack_only, repack_only, (double) bytes / 1e6, bad_host ? "DIFF" : "identical",
                    bad_device ? "DIFF" : "identical", bad_carve ? "DIFF" : "ok");
        return (bad_host || bad_device || bad_carve) ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pack_host_test: %s\n", e.what());
        return 2;
    }
}
