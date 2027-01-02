#include "model.hpp"
#include "card_check.hpp"
#include "env.hpp"
#include "rope_gguf.hpp"

#include "moe_types.hpp"
#include "quant_host.hpp"
#include "store.hpp"
#if FNX_NANO
#include "nano_kernels.hpp"
#endif

#include <cuda_runtime.h>

#include <sys/mman.h>
#include <sys/stat.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <thread>

#ifdef FNX_MX_BAND
#include "mx_layout.cuh"
#endif

namespace fnx {

#if FNX_NANO
bool nano_hybrid() {
#ifdef FNX_ATTENTION_COSTS
    static const bool enabled = nano_split() && env_flag("FNX_NANO_SEGMENTS");
    return enabled;
#else
    return false;
#endif
}
#endif

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// a card's PCI address in sysfs's spelling
std::string card_bdf(int dev) {
    char bus[32];
    ck(cudaDeviceGetPCIBusId(bus, sizeof bus, dev), "cudaDeviceGetPCIBusId");
    try {
        return sysfs_bdf(bus);
    } catch (const std::exception& e) {
        throw std::runtime_error("card " + std::to_string(dev) + ": " + e.what());
    }
}
// the ring stores straight into the next card's memory: with translated IOMMU domains every such write faults
// (dmesg: "DMAR: ... PTE Write access is not set") and the first window ends in a ring timeout that names nothing.
// Each card's IOMMU group must be identity (boot with iommu=pt); a card whose iommu_group link is absent has no IOMMU
// in the way. Only absent: a link that cannot be read or points nowhere (iommu_groups hidden from this process) is
// refused, as a translated domain behind it would look the same
void require_identity_iommu(int dev, const std::string& dir) {
    if (access(dir.c_str(), F_OK) != 0)
        throw std::runtime_error("card " + std::to_string(dev) + ": no " + dir + " to read its IOMMU group from");
    const std::string link = dir + "/iommu_group", path = link + "/type";
    struct stat st;
    if (lstat(link.c_str(), &st) != 0) {
        if (errno == ENOENT) return;
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + link + ": " + std::strerror(errno));
    }
    std::FILE* f = std::fopen(path.c_str(), "r");
    char type[64] = {0};
    if (!f || !std::fgets(type, sizeof type, f)) {
        if (f) std::fclose(f);
        throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    }
    std::fclose(f);
    std::string t(type);
    while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
    if (t != "identity")
        throw std::runtime_error("card " + std::to_string(dev) + " is in an IOMMU group of type '" + t + "' (" + path +
                                 "): the ring's writes between cards need identity domains; boot with iommu=pt");
}
// the card's BAR1 from sysfs, held to its memory (require_bar1_covers)
void check_bar1(int dev, const std::string& bdf, const std::string& dir, const cudaDeviceProp& prop) {
    const std::string path = dir + "/resource";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("card " + std::to_string(dev) + ": cannot open " + path + " to read its BAR1 from");
    std::string text;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    const bool bad = std::ferror(f);
    std::fclose(f);
    if (bad) throw std::runtime_error("card " + std::to_string(dev) + ": cannot read " + path);
    require_bar1_covers(dev, bdf, prop.name, bar1_bytes(text, path), prop.totalGlobalMem, NCARD);
}
// the Makefile passes the arch the kernels were compiled for (ARCH): a default here would let a card of another one
// run them through the driver's PTX compiler unchecked
#ifndef FNX_ARCH
#error "FNX_ARCH is unset: build through the Makefile (make ARCH=70 or 86)"
#endif
// The cards are checked before anything is placed on them (src/card_check.hpp has the rules): a card that fails one
// would otherwise take the whole load first and then fail far from the cause, an sm_70 build on 24 GB cards out of
// memory, a short BAR1 as a ring that never completes. The IOMMU check comes before BAR1's, as it is the one that
// refuses a card with no sysfs directory: BAR1's would only say it cannot open the file
void check_cards() {
    const bool skip_bar1 = env_flag("FNX_SKIP_BAR1_CHECK");
    if (skip_bar1) std::fprintf(stderr, "fnx: FNX_SKIP_BAR1_CHECK=1: the cards' BAR1 is not checked against their memory\n");
    for (int dev = 0; dev < NCARD; ++dev) {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
        require_card_arch(dev, prop.name, prop.major, prop.minor, FNX_ARCH);
        const std::string bdf = card_bdf(dev), dir = "/sys/bus/pci/devices/" + bdf;
        require_identity_iommu(dev, dir);
        if (!skip_bar1) check_bar1(dev, bdf, dir, prop);
    }
}

// an F32 tensor's first n values, read on the host
const float* f32_data(const Tensor& t, size_t n) {
    if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
    if (t.nbytes < n * sizeof(float)) throw std::runtime_error(t.name + " holds fewer than " + std::to_string(n) + " values");
    return (const float*) t.data;
}

// a tensor's range of the mapping locked, LOCKERS threads each faulting in a part: one thread faults a cold file in
// readahead-sized pieces (1.1 GB/s from the NVMe), 16 side by side reached 2.3 (tools/stage_test.cpp)
void lock_in_ram(const Tensor& t) {
    constexpr int LOCKERS = 16;
    constexpr uintptr_t PG = 4096;
    const uintptr_t a = (uintptr_t) t.data / PG * PG, e = (uintptr_t) t.data + t.nbytes;
    const uintptr_t part = ((e - a) / LOCKERS + PG - 1) / PG * PG;
    std::vector<int> err(LOCKERS, 0);
    std::vector<std::thread> th;
    for (int i = 0; i < LOCKERS; ++i)
        th.emplace_back([&, i] {
            const uintptr_t lo = std::min(e, a + (uintptr_t) i * part), hi = std::min(e, lo + part);
            if (hi > lo && mlock((const void*) lo, hi - lo) != 0) err[(size_t) i] = errno;
        });
    for (auto& x : th) x.join();
    for (int en : err)
        if (en)
            throw std::runtime_error("fnx: mlock of " + t.name + " (" + std::to_string(t.nbytes >> 20) + " MiB) failed: " + std::strerror(en) +
                                     "; run with RLIMIT_MEMLOCK raised (systemd-run -p LimitMEMLOCK=infinity)");
}

// the stager's groups for load_card: group l every tensor of layer l, group NL the output head's. The head is read
// through the page cache: the draft layer (Mtp) takes its rows of output.weight from the mapping after the load
std::vector<Stager::Group> stage_groups(const Gguf& g) {
#if FNX_27B
    // and group NL + 1 the draft layer, blk.NL (Flash-Next's comes from separate files, Mtp)
    std::vector<Stager::Group> gs(NL + 2);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l <= NL)
            gs[(size_t) (l < NL ? l : NL + 1)].names.push_back(kv.first);
    }
    gs[NL].names = {"output_norm.weight", "output.weight"};
#else
    // the 35B: group NL + 1 its draft layer, blk.NL, as the 27B's (Flash-Next's comes from separate files, Mtp)
    constexpr int DRAFT = FNX_35B ? 1 : 0;
    std::vector<Stager::Group> gs(NL + 1 + DRAFT);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < NL + DRAFT)
            gs[(size_t) (l < NL ? l : NL + 1)].names.push_back(kv.first);
    }
    gs[NL].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"};
#endif
    gs[NL].cached = true;
    return gs;
}

// the column slicers take block indices that the callers count in 32-value blocks (ff0 / 32, HS / 32, HD / 32)
TypeInfo block32(const Tensor& t) {
    const TypeInfo ti = type_info(t.type);
    if (ti.block != 32) throw std::runtime_error(t.name + ": sliced by columns, which needs 32-value blocks, not " + std::to_string(ti.block));
    return ti;
}

// a layer's routed experts as the ExpertCache sees them: gate|up (Nano: up) and down, each expert stride bytes; 0: none
#if FNX_NANO
size_t ec_stride_gu(const LayerW& L) { return L.e_up_stride; }
size_t ec_stride_dn(const LayerW& L) { return L.e_dn_stride; }
DW& ec_gu(LayerW& L) { return L.e_up; }
DW& ec_dn(LayerW& L) { return L.e_dn; }
#else
size_t ec_stride_gu(const LayerW& L) { return L.gu_e_stride; }
size_t ec_stride_dn(const LayerW& L) { return L.down_e_stride; }
DW& ec_gu(LayerW& L) { return L.gu_e; }
DW& ec_dn(LayerW& L) { return L.down_e; }
#endif

struct Up {
    CardW& c;
    Store* store = nullptr;               // the lab's holder: the shared memory instead of cudaMalloc / cudaHostAlloc
    std::vector<void*>* track = nullptr;  // a worker placing its experts: what it allocates (Model::free_experts)
    template <typename T> T* put(const void* host, size_t bytes) {
        void* d = nullptr;
        if (store) d = store->dev(c.dev, bytes);
        else ck(cudaMalloc(&d, bytes), "cudaMalloc");
        if (track) track->push_back(d);
        ck(cudaMemcpy(d, host, bytes, cudaMemcpyDefault), "upload");
        c.bytes += bytes;
        return (T*) d;
    }
    // a norm as the window reads it: exactly n floats. A tensor of another width would feed garbage rows silently;
    // the whole tensor must match, so extra rows fail too (the window never reads them)
    float* f32(const Tensor& t, size_t n) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if (t.nbytes != n * 4)
            throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 4) + " floats, not the " + std::to_string(n) +
                                     " the window reads it at");
        return put<float>(t.data, t.nbytes);
    }
    // where a tensor's routed experts are assembled: with an ExpertCache (host_of) their mapped page-locked host copy,
    // else tmp
    uint8_t* expert_buf(size_t bytes, const char** host_of, std::vector<uint8_t>& tmp) {
        if (!host_of) {
            tmp.resize(bytes);
            return tmp.data();
        }
        void* hp = nullptr;
        const cudaError_t err = store ? (hp = store->host(c.dev, bytes), cudaSuccess) : cudaHostAlloc(&hp, bytes, cudaHostAllocMapped);
        if (err != cudaSuccess)
            throw std::runtime_error("place: " + std::to_string(bytes >> 20) + " MiB of page-locked host memory for experts: " +
                                     cudaGetErrorString(err));
        c.host_bytes += bytes;
        return (uint8_t*) hp;
    }
    // routed experts (h from expert_buf: every expert's matrix, stride bytes apart): to VRAM at p, or with an
    // ExpertCache each one's address in host_of (the layer's row of the card's host addresses); order (if given) is
    // the expert id at each host-copy position p, so a cold-first layout lets staging copy its prefix contiguously
    void place(DW& w, uint8_t* h, size_t bytes, size_t stride, const char** host_of, const int* order = nullptr) {
        if (!host_of) {
            w.p = put<uint8_t>(h, bytes);
#ifdef FNX_MX_BAND
            if (w.type == T_MXFP4)
                mx::pack_device(w.p, w.n_in / 32, mx::bands(w.p, w.n_in, w.n_out, stride, bytes));
#endif
            return;
        }
        void* dp = nullptr;
#ifdef FNX_MX_BAND
        if (w.type == T_MXFP4)
            mx::pack_host(h, w.n_in / 32, mx::bands(h, w.n_in, w.n_out, stride, bytes));
#endif
        if (store) dp = (void*) h;   // the shared host memory has one address for the CPU and the cards
        else ck(cudaHostGetDevicePointer(&dp, (void*) h, 0), "place: mapped pointer");
        for (size_t p = 0; p < bytes / stride; ++p) host_of[order ? (size_t) order[p] : p] = (const char*) dp + p * stride;
    }
    // the card's ExpertCache: a slot for each resident expert (res) in its size's pool, filled from its host copy; the
    // layers' tables. With arena_score (FNX_ARENA) the largest pool's slots go coldest first and are neither allocated
    // nor filled here: the engine puts them in its arena (Engine::arena_fill); until then its experts point at RAM
    // (layers without routed experts, Nano's dense and FFN-less blocks, are in no pool and hold no resident expert)
    void expert_cache(const std::vector<std::vector<char>>& res, const std::vector<const char*>& hgu, const std::vector<const char*>& hdn,
                      const std::vector<double>* arena_score) {
        ExpertCache& ec = c.ec;
        std::vector<std::pair<size_t, size_t>> sizes;   // each pool's (gate|up, down) bytes
        for (int l = 0; l < NL; ++l) {
            const LayerW& L = c.L[(size_t) l];
            ec.pool_of[l] = -1;
            if (!ec_stride_gu(L)) {
                if (std::find(res[(size_t) l].begin(), res[(size_t) l].end(), 1) != res[(size_t) l].end())
                    throw std::runtime_error("expert cache: block " + std::to_string(l) + " has no routed experts to keep resident");
                continue;
            }
            if (ec_stride_gu(L) % 16 || ec_stride_dn(L) % 16) throw std::runtime_error("expert cache: expert strides not in 16-byte units");
            const std::pair<size_t, size_t> s{ec_stride_gu(L), ec_stride_dn(L)};
            auto it = std::find(sizes.begin(), sizes.end(), s);
            if (it == sizes.end()) {
                if (sizes.size() == EC_POOLS) throw std::runtime_error("expert cache: more than " + std::to_string(EC_POOLS) + " expert sizes");
                sizes.push_back(s);
                it = sizes.end() - 1;
            }
            ec.pool_of[l] = (int) (it - sizes.begin());
        }
        ec.n_pools = (int) sizes.size();
        if (arena_score) {   // the largest pool by bytes
            size_t most = 0;
            for (int p = 0; p < ec.n_pools; ++p) {
                size_t b = 0;
                for (int l = 0; l < NL; ++l) b += ec.pool_of[l] == p ? (size_t) NEXP * (sizes[(size_t) p].first + sizes[(size_t) p].second) : 0;
                if (b > most) most = b, ec.arena_pool = p;
            }
        }
        std::vector<int> owner, slot_of((size_t) NL * NEXP, -1);
        for (int p = 0; p < ec.n_pools; ++p) {
            ec.s0[p] = (int) owner.size();
            for (int l = 0; l < NL; ++l)
                if (ec.pool_of[l] == p)
                    for (int e = 0; e < NEXP; ++e)
                        if (res[(size_t) l][(size_t) e]) owner.push_back(l * NEXP + e);
            if (p == ec.arena_pool)
                std::stable_sort(owner.begin() + ec.s0[p], owner.end(),
                                 [&](int a, int b) { return (*arena_score)[(size_t) a] < (*arena_score)[(size_t) b]; });
            for (int s = ec.s0[p]; s < (int) owner.size(); ++s) slot_of[(size_t) owner[(size_t) s]] = s;
            ec.n[p] = (int) owner.size() - ec.s0[p];
            if (ec.n[p] < 2 * MAXT * TOPK)
                throw std::runtime_error("expert cache: pool " + std::to_string(p) + " has " + std::to_string(ec.n[p]) + " slots, a window needs " +
                                         std::to_string(2 * MAXT * TOPK) + " (fewer experts in RAM)");
            ec.dn_off[p] = sizes[(size_t) p].first;
            ec.slot_bytes[p] = sizes[(size_t) p].first + sizes[(size_t) p].second;
            if (p == ec.arena_pool) continue;
            ck(cudaMalloc(&ec.pool[p], (size_t) ec.n[p] * ec.slot_bytes[p]), "expert cache: slots");
            if (track) track->push_back(ec.pool[p]);
            c.bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
        }
        ec.n_slots = (int) owner.size();
        ec.arena_full = arena_score && ec.n_slots == NL * NEXP;
        std::vector<const char*> epg(hgu), epd(hdn);
        for (int s = 0; s < ec.n_slots; ++s) {
            const int i = owner[(size_t) s], p = ec.pool_of[i / NEXP];
            if (p == ec.arena_pool) continue;
            const LayerW& L = c.L[(size_t) (i / NEXP)];
            char* at = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
            ck(cudaMemcpy(at, hgu[(size_t) i], ec_stride_gu(L), cudaMemcpyDefault), "expert cache: fill");
            ck(cudaMemcpy(at + ec.dn_off[p], hdn[(size_t) i], ec_stride_dn(L), cudaMemcpyDefault), "expert cache: fill");
            epg[(size_t) i] = at;
            epd[(size_t) i] = at + ec.dn_off[p];
        }
        ec.ep_gu = put<const char*>(epg.data(), epg.size() * sizeof(char*));
        ec.ep_dn = put<const char*>(epd.data(), epd.size() * sizeof(char*));
        ec.host_gu = put<const char*>(hgu.data(), hgu.size() * sizeof(char*));
        ec.host_dn = put<const char*>(hdn.data(), hdn.size() * sizeof(char*));
        c.ec_host_gu = hgu;
        c.ec_host_dn = hdn;
        ec.slot_of = put<int>(slot_of.data(), slot_of.size() * sizeof(int));
        c.ec_owner0 = owner;
        c.ec_slot0 = slot_of;
        ec.owner = put<int>(owner.data(), owner.size() * sizeof(int));
        const std::vector<unsigned char> ref((size_t) ec.n_slots, 0);
        ec.ref = put<unsigned char>(ref.data(), ref.size());
        ec.hand = put<int>(ec.s0, sizeof ec.s0);   // each pool's hand at its first slot
        const int none[EC_POOLS] = {};
        ec.lent = put<int>(none, sizeof none);
        for (int l = 0; l < NL; ++l)
            if (ec.pool_of[l] >= 0) {
                ec_gu(c.L[(size_t) l]).ep = ec.ep_gu + (size_t) l * NEXP;
                ec_dn(c.L[(size_t) l]).ep = ec.ep_dn + (size_t) l * NEXP;
            }
    }
    // row r of t (counting every matrix's rows, in order), which must be one of its rows: a row list made from the model's
    // geometry would otherwise read the next tensor's bytes from the mapping when a GGUF's tensor is shorter than it
    static const uint8_t* row_of(const Tensor& t, int r, size_t row_bytes) {
        if (r < 0 || r >= t.nrows())
            throw std::runtime_error(t.name + ": row " + std::to_string(r) + " asked for, it has " + std::to_string(t.nrows()));
        return t.data + (size_t) r * row_bytes;
    }
    // rows `rows` of a 2-D F32 tensor (ne1 indexes rows)
    float* f32_rows(const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");
        if ((size_t) t.ne[0] != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(t.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h(rows.size() * (size_t) t.ne[0]);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(&h[i * t.ne[0]], row_of(t, rows[i], (size_t) t.ne[0] * 4), (size_t) t.ne[0] * 4);
        return put<float>(h.data(), h.size() * 4);
    }
    // Q8_0 -> bf16, the whole tensor; F32 -> bf16 likewise
    uint16_t* bf16(const Tensor& t) {
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<uint16_t> h(n);
        if (t.type == T_F32) {
            const float* f = (const float*) t.data;
            for (size_t i = 0; i < n; ++i) h[i] = f32_to_bf16(f[i]);
        } else if (t.type == T_Q8_0) {
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t* blk = t.data + b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const float d = f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) h[b * 32 + j] = f32_to_bf16(d * (float) (int8_t) blk[2 + j]);
            }
        } else if (t.type == T_BF16) {
            std::memcpy(h.data(), t.data, n * 2);
        } else {
            throw std::runtime_error(t.name + ": bf16 conversion supports F32, Q8_0 and BF16");
        }
        for (uint16_t v : h)
            if ((v & 0x7f80u) == 0x7f80u) throw std::runtime_error("fnx: " + t.name + " holds an inf or NaN");
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // a dense matrix for q8s_gemv: Q8_0 slices move to the split layout (other types stay as they are)
    DW dense(DW w) {
        if (w.type != T_Q8_0) return w;
        const size_t bytes = (size_t) w.n_out * w.row_bytes, nblk = bytes / 34;
        std::vector<uint8_t> h(bytes);
        ck(cudaMemcpy(h.data(), w.p, bytes, cudaMemcpyDeviceToHost), "dense: download");
        if (store) store->free_dev(c.dev, w.p, bytes);   // the upload just before: its room is used again
        else ck(cudaFree(w.p), "dense: free");
        if (track) track->erase(std::remove(track->begin(), track->end(), (void*) w.p), track->end());   // not freed twice
        c.bytes -= bytes;
        std::vector<int8_t> q(nblk * 32);
        std::vector<uint16_t> d(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            std::memcpy(&d[b], &h[b * 34], 2);
            std::memcpy(&q[b * 32], &h[b * 34 + 2], 32);
        }
        w.p = nullptr;
        w.s.q = put<int8_t>(q.data(), q.size());
        w.s.d = put<uint16_t>(d.data(), d.size() * 2);
        return w;
    }
    // bf16 values [n] as the split int8 layout (per 32 values: d = amax / 127, ggml's rounding)
    Q8S q8split_bf16(const uint16_t* v, size_t n) {
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            float x[32], amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) v[b * 32 + j] << 16;
                std::memcpy(&x[j], &u, 4);
                amax = std::max(amax, std::fabs(x[j]));
            }
            const float dd = amax / 127.0f, id = dd > 0.f ? 1.0f / dd : 0.f;
            for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::lround(x[j] * id);
            d[b] = f32_to_f16(dd);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // a whole Q8_0 tensor as int8 values and f16 scales
    Q8S q8split(const Tensor& t) {
        if (t.type != T_Q8_0) throw std::runtime_error(t.name + ": q8split needs Q8_0 (a 16-bit matrix goes to hc_mat / f16_all)");
        const size_t n = (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
        std::vector<int8_t> q(n);
        std::vector<uint16_t> d(n / 32);
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = t.data + b * 34;
            std::memcpy(&d[b], blk, 2);
            std::memcpy(&q[b * 32], blk + 2, 32);
        }
        Q8S s;
        s.q = put<int8_t>(q.data(), q.size());
        s.d = put<uint16_t>(d.data(), d.size() * 2);
        return s;
    }
    // ---- 16-bit matrices (F16, or BF16 held as F16: plan_16bit refused values past F16's range and counted those
    // under its normal range, which round to subnormals)
    static bool w16(uint32_t type) { return type == T_F16 || type == T_BF16; }
    // n values of t from src as f16
    static void to_f16(const Tensor& t, const uint8_t* src, size_t n, uint16_t* o) {
        if (t.type != T_F16 && t.type != T_BF16) throw std::runtime_error(t.name + " is " + type_name(t.type) + ", not F16 or BF16");
        for (size_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, src + 2 * i, 2);
            float f = 0.f;
            if (t.type == T_F16) {
                o[i] = b;
            } else {
                const uint32_t u = (uint32_t) b << 16;
                std::memcpy(&f, &u, 4);
                o[i] = f32_to_f16(f);
            }
            if ((o[i] & 0x7c00u) == 0x7c00u)
                throw std::runtime_error(t.name + ": " + (t.type == T_BF16 && std::isfinite(f) ? "a BF16 value (" + std::to_string(f) + ") past F16's range"
                                                                                               : std::string("an inf or NaN weight")));
        }
    }
    static void need_w16(const Tensor& t, int64_t cols_multiple) {
        if (!w16(t.type)) throw std::runtime_error(t.name + " is " + type_name(t.type) + ", not F16 or BF16");
        if (t.ne[0] % cols_multiple)
            throw std::runtime_error(t.name + " is " + std::to_string(t.ne[0]) + " wide: the f16 reads take rows of a multiple of " +
                                     std::to_string(cols_multiple));
    }
    // the whole of a 16-bit matrix as f16 (the hc matrices)
    uint16_t* f16_all(const Tensor& t) {
        need_w16(t, 8);
        const size_t n = (size_t) t.ne[0] * (size_t) t.nrows();
        if (t.nbytes != n * 2) throw std::runtime_error(t.name + ": " + std::to_string(t.nbytes) + " bytes, not 2 a value");
        std::vector<uint16_t> h(n);
        to_f16(t, t.data, n, h.data());
        return put<uint16_t>(h.data(), h.size() * 2);
    }
    // rows r1 of t1 then r2 of t2 (one 16-bit matrix of the same width when t2 is given) as an F16 DW
    DW f16_rows2(const Tensor& t1, const std::vector<int>& r1, const Tensor* t2, const std::vector<int>& r2) {
        need_w16(t1, 8);
        if (t2) {
            need_w16(*t2, 8);
            if (t2->ne[0] != t1.ne[0]) throw std::runtime_error(t1.name + " and " + t2->name + " do not stack");
        }
        DW w;
        w.type = T_F16;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size());
        w.row_bytes = (size_t) t1.ne[0] * 2;
        std::vector<uint16_t> h((size_t) w.n_out * (size_t) w.n_in);
        size_t i = 0;
        for (int r : r1) to_f16(t1, row_of(t1, r, w.row_bytes), (size_t) w.n_in, &h[i++ * (size_t) w.n_in]);
        for (int r : r2) to_f16(*t2, row_of(*t2, r, w.row_bytes), (size_t) w.n_in, &h[i++ * (size_t) w.n_in]);
        w.p = put<uint16_t>(h.data(), h.size() * 2);
        return w;
    }
    // every row, keeping input blocks `blocks` (32 columns each) of each, as an F16 DW
    DW f16_cols(const Tensor& t, const std::vector<int>& blocks) {
        need_w16(t, 32);
        DW w;
        w.type = T_F16;
        w.n_in = (int) blocks.size() * 32;
        w.n_out = (int) t.ne[1];
        w.row_bytes = (size_t) w.n_in * 2;
        for (int b : blocks)
            if (b < 0 || (int64_t) (b + 1) * 32 > t.ne[0])
                throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(t.ne[0] / 32));
        std::vector<uint16_t> h((size_t) w.n_out * (size_t) w.n_in);
        for (int r = 0; r < w.n_out; ++r) {
            const uint8_t* src = row_of(t, r, (size_t) t.ne[0] * 2);
            for (size_t b = 0; b < blocks.size(); ++b)
                to_f16(t, src + (size_t) blocks[b] * 64, 32, &h[(size_t) r * w.n_in + b * 32]);
        }
        w.p = put<uint16_t>(h.data(), h.size() * 2);
        return w;
    }
    // the hc read's matrices: Q8_0 split, or a 16-bit GGUF's as f16
    Q8S hc_mat(const Tensor& t, int64_t nrows, int64_t width) {
        if (t.ne[0] != width || t.nrows() != nrows || t.ne[1] != nrows)
            throw std::runtime_error("fnx: " + t.name + " is " + std::to_string(t.ne[0]) + " by " + std::to_string(t.nrows()) + ", not the " +
                                     std::to_string(width) + " by " + std::to_string(nrows) + " the hc read takes");
        if (!w16(t.type)) return q8split(t);
        Q8S s;
        s.h = f16_all(t);
        return s;
    }
    // a dense matrix's rows / column blocks: a 16-bit GGUF's as f16, any other type as dense() takes it
    // width: the input the matrix is read against (the activation's row), checked for every type
    static void need_width(const Tensor& t, int64_t width) {
        if (t.ne[0] != width)
            throw std::runtime_error("fnx: " + t.name + " is " + std::to_string(t.ne[0]) + " wide, not the " + std::to_string(width) +
                                     " its input row holds");
    }
    DW drows(const Tensor& t, int64_t width, const std::vector<int>& rs) {
        need_width(t, width);
        return w16(t.type) ? f16_rows2(t, rs, nullptr, {}) : dense(rows(t, rs));
    }
    DW drows2(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2, int64_t width) {
        need_width(t1, width);
        need_width(t2, width);
        if (w16(t1.type) != w16(t2.type))
            throw std::runtime_error(t1.name + " (" + type_name(t1.type) + ") and " + t2.name + " (" + type_name(t2.type) +
                                     ") are read as one matrix: both 16-bit or neither");
        return w16(t1.type) ? f16_rows2(t1, r1, &t2, r2) : dense(rows2(t1, r1, t2, r2));
    }
    DW dcols(const Tensor& t, int64_t width, int64_t nrows, const std::vector<int>& blocks) {
        need_width(t, width);
        if (t.ne[1] != nrows || t.nrows() != nrows)
            throw std::runtime_error("fnx: " + t.name + " has " + std::to_string(t.nrows()) + " rows, not the " + std::to_string(nrows) +
                                     " its output takes");
        return w16(t.type) ? f16_cols(t, blocks) : dense(cols(t, blocks));
    }
    // whole rows of a quantized 2-D tensor (or of matrix `mat` of a 3-D one)
    DW rows(const Tensor& t, const std::vector<int>& rows) {
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = (int) rows.size();
        w.row_bytes = t.row_bytes();
        std::vector<uint8_t> h(rows.size() * w.row_bytes);
        for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&h[i * w.row_bytes], row_of(t, rows[i], w.row_bytes), w.row_bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // rows r1 of t1 then rows r2 of t2 (same type and row width), one matrix
    DW rows2(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size());
        w.row_bytes = t1.row_bytes();
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (int r : r1) { std::memcpy(&h[o], row_of(t1, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        for (int r : r2) { std::memcpy(&h[o], row_of(t2, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#if FNX_27B
    // rows r1 of t1, r2 of t2, then r3 of t3, one matrix
    DW rows3(const Tensor& t1, const std::vector<int>& r1, const Tensor& t2, const std::vector<int>& r2, const Tensor& t3,
             const std::vector<int>& r3) {
        for (const Tensor* t : {&t2, &t3})
            if (t1.type != t->type || t1.ne[0] != t->ne[0]) throw std::runtime_error(t1.name + " and " + t->name + " do not stack");
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = (int) (r1.size() + r2.size() + r3.size());
        w.row_bytes = t1.row_bytes();
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        size_t o = 0;
        for (const auto& [t, rs] : {std::pair{&t1, &r1}, std::pair{&t2, &r2}, std::pair{&t3, &r3}})
            for (int r : *rs) { std::memcpy(&h[o], row_of(*t, r, w.row_bytes), w.row_bytes); o += w.row_bytes; }
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
#endif
    // rows `rows` of t as f32, appended to h (F32 rows as they are, Q8_0 rows dequantized)
    static void f32_rows_into(std::vector<float>& h, const Tensor& t, const std::vector<int>& rows, size_t row_floats) {
        const size_t n = (size_t) t.ne[0];
        if (n != row_floats)
            throw std::runtime_error(t.name + " is " + std::to_string(n) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        for (int r : rows) {
            if (t.type == T_F32) {
                const float* row = (const float*) row_of(t, r, n * 4);
                h.insert(h.end(), row, row + n);
            } else if (t.type == T_Q8_0 && n % 32 == 0) {
                const uint8_t* row = row_of(t, r, t.row_bytes());
                for (size_t b = 0; b < n / 32; ++b) {
                    uint16_t dh;
                    std::memcpy(&dh, row + b * 34, 2);
                    const float d = f16_to_f32(dh);
                    for (int j = 0; j < 32; ++j) h.push_back(d * (float) (int8_t) row[b * 34 + 2 + j]);
                }
            } else {
                throw std::runtime_error(t.name + " is neither F32 nor Q8_0");
            }
        }
    }
    // rows `rows` of t1 then of t2 as f32
    float* f32_rows2(const Tensor& t1, const Tensor& t2, const std::vector<int>& rows, size_t row_floats) {
        std::vector<float> h;
        f32_rows_into(h, t1, rows, row_floats);
        f32_rows_into(h, t2, rows, row_floats);
        return put<float>(h.data(), h.size() * 4);
    }
    // rows r1 then rows r2 of one tensor as f32
    float* f32_rows_of(const Tensor& t, const std::vector<int>& r1, const std::vector<int>& r2, size_t row_floats) {
        std::vector<float> h;
        f32_rows_into(h, t, r1, row_floats);
        f32_rows_into(h, t, r2, row_floats);
        return put<float>(h.data(), h.size() * 4);
    }
    // an F32 or F16 tensor of exactly n values as f32 (F16 widens exactly)
    float* f32_wide(const Tensor& t, size_t n) {
        if (t.type == T_F32) return f32(t, n);
        if (t.type != T_F16) throw std::runtime_error(t.name + " is neither F32 nor F16");
        if (t.nbytes != n * 2)
            throw std::runtime_error(t.name + " holds " + std::to_string(t.nbytes / 2) + " values, not the " + std::to_string(n) +
                                     " the window reads it at");
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t v;
            std::memcpy(&v, t.data + 2 * i, 2);
            h[i] = f16_to_f32(v);
        }
        return put<float>(h.data(), h.size() * 4);
    }
    // every row, keeping input blocks `blocks` (block indices along ne0) of each: a column slice
    DW cols(const Tensor& t, const std::vector<int>& blocks) {
        const TypeInfo ti = block32(t);
        DW w;
        w.type = t.type;
        w.n_in = (int) blocks.size() * ti.block;
        w.n_out = (int) t.ne[1];
        w.row_bytes = blocks.size() * ti.bytes;
        const size_t src_row = t.row_bytes();
        for (int b : blocks)
            if (b < 0 || (size_t) (b + 1) * ti.bytes > src_row)
                throw std::runtime_error(t.name + ": block " + std::to_string(b) + " asked for, a row has " + std::to_string(src_row / ti.bytes));
        std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
        for (int r = 0; r < w.n_out; ++r)
            for (size_t b = 0; b < blocks.size(); ++b)
                std::memcpy(&h[(size_t) r * w.row_bytes + b * ti.bytes], t.data + (size_t) r * src_row + (size_t) blocks[b] * ti.bytes, ti.bytes);
        w.p = put<uint8_t>(h.data(), h.size());
        return w;
    }
    // per expert: rows [r0, r1) (gate / up), expert-major
    static void row_range(const Tensor& t, int r0, int r1) {
        if (r0 < 0 || r1 <= r0 || r1 > t.ne[1])
            throw std::runtime_error(t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") asked for, it has " +
                                     std::to_string(t.ne[1]) + " a matrix");
    }
    DW expert_rows(const Tensor& t, int r0, int r1, size_t& stride, const char** host_of = nullptr, const int* order = nullptr) {
        row_range(t, r0, r1);
        DW w;
        w.type = t.type;
        w.n_in = (int) t.ne[0];
        w.n_out = r1 - r0;
        w.row_bytes = t.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_mat = (size_t) t.ne[1] * w.row_bytes;
        const size_t bytes = (size_t) t.ne[2] * stride;
        std::vector<uint8_t> tmp;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        if (order && host_of)
            for (int64_t p = 0; p < t.ne[2]; ++p)
                std::memcpy(&h[(size_t) p * stride], t.data + (size_t) order[p] * src_mat + (size_t) r0 * w.row_bytes, stride);
        else
            for (int64_t e = 0; e < t.ne[2]; ++e) std::memcpy(&h[e * stride], t.data + e * src_mat + (size_t) r0 * w.row_bytes, stride);
        place(w, h, bytes, stride, host_of, order);
        return w;
    }
    // per expert: rows [r0, r1) of t1 then of t2 (gate; up), expert-major
    DW expert_rows2(const Tensor& t1, const Tensor& t2, int r0, int r1, size_t& stride, const char** host_of = nullptr) {
        if (t1.type != t2.type || t1.ne[0] != t2.ne[0] || t1.ne[2] != t2.ne[2]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        row_range(t1, r0, r1);
        row_range(t2, r0, r1);
        DW w;
        w.type = t1.type;
        w.n_in = (int) t1.ne[0];
        w.n_out = 2 * (r1 - r0);
        w.row_bytes = t1.row_bytes();
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t half = (size_t) (r1 - r0) * w.row_bytes, src_mat = (size_t) t1.ne[1] * w.row_bytes;
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t1.ne[2] * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t e = 0; e < t1.ne[2]; ++e) {
            std::memcpy(&h[e * stride], t1.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
            std::memcpy(&h[e * stride + half], t2.data + e * src_mat + (size_t) r0 * w.row_bytes, half);
        }
        place(w, h, bytes, stride, host_of);
        return w;
    }
    // f32 tensors' rows one after another
    float* f32_cat(const Tensor& t1, const Tensor& t2, size_t row_floats) {
        if (t1.type != T_F32 || t2.type != T_F32 || t1.ne[0] != t2.ne[0]) throw std::runtime_error(t1.name + " and " + t2.name + " do not stack");
        if ((size_t) t1.ne[0] != row_floats)
            throw std::runtime_error(t1.name + " is " + std::to_string(t1.ne[0]) + " floats a row, not the " + std::to_string(row_floats) +
                                     " its reader takes");
        std::vector<float> h((const float*) t1.data, (const float*) t1.data + t1.ne[0] * t1.ne[1]);
        h.insert(h.end(), (const float*) t2.data, (const float*) t2.data + t2.ne[0] * t2.ne[1]);
        return put<float>(h.data(), h.size() * 4);
    }
    // per expert: every row, input blocks [b0, b1) (down), expert-major
    DW expert_cols(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of = nullptr, const int* order = nullptr) {
        if (ks_type(t.type)) return expert_cols_ks(t, b0, b1, stride, host_of);
        const TypeInfo ti = block32(t);
        DW w;
        w.type = t.type;
        w.n_in = (b1 - b0) * ti.block;
        w.n_out = (int) t.ne[1];
        w.row_bytes = (size_t) (b1 - b0) * ti.bytes;
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_row = t.row_bytes(), src_mat = (size_t) t.ne[1] * src_row;
        if (b0 < 0 || b1 <= b0 || (size_t) b1 * ti.bytes > src_row)
            throw std::runtime_error(t.name + ": blocks [" + std::to_string(b0) + ", " + std::to_string(b1) + ") asked for, a row has " +
                                     std::to_string(src_row / ti.bytes));
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t.ne[2] * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        if (order && host_of)
            for (int64_t p = 0; p < t.ne[2]; ++p)
                for (int r = 0; r < w.n_out; ++r)
                    std::memcpy(&h[(size_t) p * stride + (size_t) r * w.row_bytes],
                                t.data + (size_t) order[p] * src_mat + (size_t) r * src_row + (size_t) b0 * ti.bytes, w.row_bytes);
        else
            for (int64_t e = 0; e < t.ne[2]; ++e)
                for (int r = 0; r < w.n_out; ++r)
                    std::memcpy(&h[e * stride + (size_t) r * w.row_bytes], t.data + e * src_mat + (size_t) r * src_row + (size_t) b0 * ti.bytes, w.row_bytes);
        place(w, h, bytes, stride, host_of, order);
        return w;
    }
    // expert_cols of a Q5_K / Q6_K tensor: its 256-value superblocks don't split at a card's 32-column boundaries, so
    // the slice's blocks are repacked (ks_block) into T_Q5_KS / T_Q6_KS
    DW expert_cols_ks(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of) {
        const TypeInfo ti = type_info(t.type);
        DW w;
        w.type = ks_type(t.type);
        w.n_in = (b1 - b0) * 32;
        w.n_out = (int) t.ne[1];
        w.row_bytes = (size_t) (b1 - b0) * KS_BLOCK_BYTES;
        stride = (size_t) w.n_out * w.row_bytes;
        const size_t src_row = t.row_bytes(), src_mat = (size_t) t.ne[1] * src_row;
        if (t.ne[0] % ti.block || b0 < 0 || b1 <= b0 || (int64_t) b1 * 32 > t.ne[0])
            throw std::runtime_error(t.name + ": 32-column blocks [" + std::to_string(b0) + ", " + std::to_string(b1) + ") asked for, a row has " +
                                     std::to_string(t.ne[0] / 32));
        std::vector<uint8_t> tmp;
        const size_t bytes = (size_t) t.ne[2] * stride;
        uint8_t* h = expert_buf(bytes, host_of, tmp);
        for (int64_t e = 0; e < t.ne[2]; ++e)
            for (int r = 0; r < w.n_out; ++r) {
                const uint8_t* src = t.data + e * src_mat + (size_t) r * src_row;
                uint8_t* dst = &h[e * stride + (size_t) r * w.row_bytes];
                for (int b = b0; b < b1; ++b) ks_block(t.type, src + (size_t) (b / 8) * ti.bytes, b % 8, dst + (size_t) (b - b0) * KS_BLOCK_BYTES);
            }
        place(w, h, bytes, stride, host_of);
        return w;
    }
};

std::vector<int> range(int a, int b) {
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

// every card's error, joined: the first is often only the abort another card's failure caused ("card 0: card 1 failed")
void throw_card_errors(const std::vector<std::string>& errs) {
    std::string all;
    for (size_t c = 0; c < errs.size(); ++c)
        if (!errs[c].empty()) all += (all.empty() ? "" : "; ") + ("card " + std::to_string(c) + ": " + errs[c]);
    if (!all.empty()) throw std::runtime_error(all);
}

// an Mtp's device memory (its cards' allocs), on each card's device
void free_mtp_cards(std::vector<MtpCard>& cards) {
    for (MtpCard& mc : cards) {
        if (mc.allocs.empty()) continue;
        if (cudaSetDevice(mc.dev) != cudaSuccess) std::fprintf(stderr, "mtp: cudaSetDevice(%d) failed while freeing\n", mc.dev);
        for (size_t i = 0; i < mc.allocs.size(); ++i) {
            const cudaError_t e = cudaFree(mc.allocs[i]);
            if (e == cudaSuccess) continue;
            cudaGetLastError();
            cudaPointerAttributes at{};
            const cudaError_t ea = cudaPointerGetAttributes(&at, mc.allocs[i]);
            cudaGetLastError();
            std::fprintf(stderr, "mtp: card %d: cudaFree of allocation %zu of %zu (%p) failed: %s (%s); the pointer: %s, type %d, device %d\n",
                         mc.dev, i, mc.allocs.size(), mc.allocs[i], cudaGetErrorName(e), cudaGetErrorString(e),
                         ea == cudaSuccess ? "known" : cudaGetErrorName(ea), (int) at.type, at.device);
        }
        mc.allocs.clear();
    }
}

#if FNX_NANO
// Mistral 5 Nano's blocks: stage group l is block l's tensors (blk.40, the draft block, is the Mtp's), group NL the head's
std::vector<Stager::Group> nano_groups(const Gguf& g) {
    std::vector<Stager::Group> gs(NL + 1);
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < NL) gs[(size_t) l].names.push_back(kv.first);
    }
    gs[NL].names = {"hc_head_read.weight", "output_norm.weight", "output.weight"};
    return gs;
}

// a card's blocks, as nano_kernels.hpp reads them (nano::plan checked every tensor's type and shape against the
// contract before this runs; the shapes are checked again here as the window reads them): the GDP projection's rows
// q | k | v | gate | alpha | beta for the card's heads, one Q8_0 matrix; the MQA's q rows for its query heads, K | V |
// the indexer's key copied; the FF widths' slices; the head's vocabulary rows

// the rows and columns of the file's tensors one card reads
struct NanoSlices {
    std::vector<int> heads, qr, kr, vr, gr, br, conv_r, ob;   // GDP: its heads' q, k, v, gate, beta rows; conv channels; output blocks
    std::vector<int> kv_r, ik_r, iq_r, lat_r, out_r, fe_r, fd_r, fe_b, fd_b;
    int ffs = 0, fds = 0;
};

NanoSlices nano_slices(const CardW& c) {
    NanoSlices s;
    const int GH = nano::GH;
    s.heads = range(c.gh0, c.gh0 + c.ngh);
    for (int h : s.heads)
        for (int i = 0; i < GK_; ++i) s.qr.push_back(h * GK_ + i);
    for (int k = 0; k < GR; ++k)
        for (int h : s.heads)
            for (int i = 0; i < GK_; ++i) s.kr.push_back((k * GH + h) * GK_ + i);
    for (int k = 0; k < GR; ++k)
        for (int h : s.heads)
            for (int j = 0; j < GV; ++j) s.vr.push_back((k * GH + h) * GV + j);
    for (int h : s.heads)
        for (int j = 0; j < GV; ++j) s.gr.push_back(h * GV + j);
    for (int k = 0; k < GR; ++k)
        for (int h : s.heads) s.br.push_back(k * GH + h);
    s.conv_r = s.qr;   // the conv's channels: q at 0, k at GH * 128, v after the k
    for (int r : s.kr) s.conv_r.push_back(GH * GK_ + r);
    for (int r : s.vr) s.conv_r.push_back(GH * GK_ * (1 + GR) + r);
    for (int h : s.heads)
        for (int b = 0; b < GV / 32; ++b) s.ob.push_back(h * GV / 32 + b);
    s.kv_r = range(0, HD), s.ik_r = range(0, nano::IDX_D), s.iq_r = range(0, nano::IDX_H * nano::IDX_D);
    s.lat_r = range(0, LAT), s.out_r = range(0, N), s.fe_r = range(c.ff0, c.ff1), s.fd_r = range(c.fd0, c.fd1);
    s.fe_b = range(c.ff0 / 32, c.ff1 / 32), s.fd_b = range(c.fd0 / 32, c.fd1 / 32);
    s.ffs = c.ff1 - c.ff0, s.fds = c.fd1 - c.fd0;
    return s;
}

void nano_q8(const DW& d, int out, int in, const std::string& what) {
    if (!d.s.q) throw std::runtime_error("nano: " + what + " is not Q8_0 (the window's matrices read Q8_0)");
    if (d.n_out != out || d.n_in != in)
        throw std::runtime_error("nano: " + what + " is " + std::to_string(d.n_out) + " x " + std::to_string(d.n_in) + ", not " +
                                 std::to_string(out) + " x " + std::to_string(in));
}

// a small F32 tensor of exactly n values, on the host
const float* nano_f32v(const Tensor& t, size_t n) {
    if (t.type != T_F32 || t.nbytes != n * 4) throw std::runtime_error("nano: " + t.name + " is not " + std::to_string(n) + " F32 values");
    return (const float*) t.data;
}

// rows of N-wide matrices stacked as one, each list in its own tensor's rows
DW nano_stack(Up& up, std::initializer_list<std::pair<const Tensor*, const std::vector<int>*>> parts) {
    const Tensor& t0 = *parts.begin()->first;
    DW w;
    w.type = t0.type;
    w.n_in = (int) t0.ne[0];
    w.row_bytes = t0.row_bytes();
    for (const auto& [t, rows] : parts) {
        if (t->type != t0.type || t->ne[0] != t0.ne[0]) throw std::runtime_error("nano: " + t0.name + " and " + t->name + " do not stack");
        w.n_out += (int) rows->size();
    }
    std::vector<uint8_t> h((size_t) w.n_out * w.row_bytes);
    size_t o = 0;
    for (const auto& [t, rows] : parts)
        for (int r : *rows) {
            std::memcpy(&h[o], Up::row_of(*t, r, w.row_bytes), w.row_bytes);
            o += w.row_bytes;
        }
    w.p = up.put<uint8_t>(h.data(), h.size());
    return up.dense(w);
}

float* nano_pick(Up& up, const Tensor& t, size_t n, const std::vector<int>& idx) {
    const float* f = nano_f32v(t, n);
    std::vector<float> h;
    for (int i : idx) h.push_back(f[i]);
    return up.put<float>(h.data(), h.size() * 4);
}

// one block's tensors (T: its tensor by name after "blk.L."): a GDP or an MQA mixer and an FFN of the given kind; with
// streams, its residual streams' reads, writes and mixes (the draft block has none)
void nano_load_block(Up& up, const std::function<const Tensor&(const std::string&)>& T, const CardW& c, const NanoSlices& s, LayerW& w,
                     int slot, nano::Ffn ffn, bool streams, const std::string& at, const char** host_up = nullptr,
                     const char** host_dn = nullptr, const int* order = nullptr,
                     const std::vector<int>* ragged_ff = nullptr) {
    const int g = c.ngh, GH = nano::GH;
    if (streams) {
        std::vector<float> hc(HCW_N, 0.f);   // the parts a block has no FFN or no MoE for are never read
        auto put_hc = [&](const char* name, int off, int n) {
            const float* f = nano_f32v(T(name), (size_t) n);
            std::copy(f, f + n, hc.begin() + off);
        };
        put_hc("hc_attn_read.weight", HCW_ATTN_READ, 3);
        put_hc("hc_attn_write.weight", HCW_ATTN_WRITE, 3);
        put_hc("hc_attn_mix.weight", HCW_ATTN_MIX, 9);
        if (ffn != nano::Ffn::NONE) {
            put_hc("hc_ffn_read.weight", HCW_FFN_READ, 3);
            put_hc("hc_ffn_write.weight", HCW_FFN_WRITE, 3);
            put_hc("hc_ffn_mix.weight", HCW_FFN_MIX, 9);
        }
        if (ffn == nano::Ffn::MOE) put_hc("hc_moe_read.weight", HCW_MOE_READ, 3);
        w.hc = up.put<float>(hc.data(), hc.size() * 4);
    }
    w.attn_norm = up.f32(T("attn_norm.weight"), N);
    if (slot >= 0) {
        if (nano_owns(slot, c.dev) || (slot < NANO_MQA && nano_hybrid())) {
            const int q0 = nano_split() ? 0 : c.q0, nq = nano_split() ? nano::NQH : c.nq;
            w.a_q = up.dense(up.rows(T("attn_q.weight"), range(q0 * HD, (q0 + nq) * HD)));
            nano_q8(w.a_q, nq * HD, N, at + "attn_q rows");
            for (int i = 0; i < (nano_split() ? NCARD : 1); ++i) {
                const int a = nano_split() ? nano::run_lo(nano::NQH, NCARD, i) : c.q0;
                const int b = nano_split() ? nano::run_lo(nano::NQH, NCARD, i + 1) : c.q0 + c.nq;
                w.a_out[i] = up.dense(up.cols(T("attn_output.weight"), range(a * HD / 32, b * HD / 32)));
                nano_q8(w.a_out[i], N, (b - a) * HD, at + "attn_output columns");
            }
        }
        w.a_kv = nano_stack(up, {{&T("attn_k.weight"), &s.kv_r}, {&T("attn_v.weight"), &s.kv_r}, {&T("indexer.attn_k.weight"), &s.ik_r}});
        w.idx_proj = up.f32_rows(T("indexer.proj.weight"), range(0, nano::IDX_H), N);
        w.idx_qb = up.dense(up.rows(T("indexer.attn_q_b.weight"), s.iq_r));
        w.idx_kn_w = up.f32(T("indexer.k_norm.weight"), nano::IDX_D);
        w.idx_kn_b = up.f32(T("indexer.k_norm.bias"), nano::IDX_D);
        w.idx_qn_w = up.f32(T("indexer.q_norm.weight"), N);
        w.idx_qn_b = up.f32(T("indexer.q_norm.bias"), N);
        nano_q8(w.a_kv, NANO_KV_ROWS, N, at + "K | V | indexer key");
        nano_q8(w.idx_qb, nano::IDX_H * nano::IDX_D, N, at + "indexer.attn_q_b");
    } else {
        w.g_in = nano_stack(up, {{&T("attn_q.weight"), &s.qr},
                                 {&T("attn_k.weight"), &s.kr},
                                 {&T("attn_v.weight"), &s.vr},
                                 {&T("attn_gate.weight"), &s.gr},
                                 {&T("ssm_alpha.weight"), &s.heads},
                                 {&T("ssm_beta.weight"), &s.br}});
        w.g_out = up.dense(up.cols(T("attn_output.weight"), s.ob));
        w.conv = up.f32_rows(T("ssm_conv1d.weight"), s.conv_r, 4);
        w.dt_bias = nano_pick(up, T("ssm_dt.bias"), GH, s.heads);
        w.ssm_a = nano_pick(up, T("ssm_a.weight"), GH, s.heads);
        w.ssm_norm = nano_pick(up, T("ssm_norm.weight"), (size_t) GH * GV, s.gr);
        nano_q8(w.g_in, g * (GK_ * (1 + GR) + GR * GV + GV + 1 + GR), N, at + "GDP q | k | v | gate | alpha | beta");
        nano_q8(w.g_out, N, g * GV, at + "attn_output columns");
    }
    if (ffn != nano::Ffn::NONE) w.ffn_norm = up.f32(T("ffn_norm.weight"), N);
    if (ffn == nano::Ffn::DENSE) {
        w.d_up = up.dense(up.rows(T("ffn_up.weight"), s.fd_r));
        w.d_dn = up.dense(up.cols(T("ffn_down.weight"), s.fd_b));
        nano_q8(w.d_up, s.fds, N, at + "ffn_up rows");
        nano_q8(w.d_dn, N, s.fds, at + "ffn_down columns");
    }
    if (ffn == nano::Ffn::MOE) {
        w.pre_exp_norm = up.f32(T("ffn_pre_exp_norm.weight"), N);
        w.router = up.f32_rows(T("ffn_gate_inp.weight"), range(0, NEXP), N);
        w.lat_dn = up.dense(up.rows(T("ffn_latent_down.weight"), s.lat_r));
        w.probs_b = up.f32(T("exp_probs_b.bias"), NEXP);
        w.routed_norm = up.f32(T("ffn_routed_norm.weight"), LAT);
        w.lat_up = up.dense(up.rows(T("ffn_latent_up.weight"), s.out_r));
        if (ragged_ff) {
            if (host_up || host_dn) throw std::runtime_error("nano: ragged experts need all experts in VRAM");
            const std::vector<int>& rf = *ragged_ff;
            if ((int) rf.size() != NEXP) throw std::runtime_error("nano: ragged expert width table is not " + std::to_string(NEXP) + " long");
            const Tensor& tu = T("ffn_up_exps.weight");
            const Tensor& td = T("ffn_down_exps.weight");
            if (tu.type != T_MXFP4 || td.type != T_MXFP4)
                throw std::runtime_error("nano: ragged experts are not MXFP4");
            const size_t row_bytes = (size_t) (LAT / 32) * 17;
            long long sum_ff = 0;
            std::vector<int> blocks((size_t) NEXP, 0);
            std::vector<size_t> offs((size_t) NEXP, 0);
            size_t total_bytes = 0;
            for (int e = 0; e < NEXP; ++e) {
                const int ff = rf[(size_t) e];
                if (ff <= 0 || ff > nano::FFE || ff % (32 * NCARD) != 0)
                    throw std::runtime_error("nano: " + at + "ragged expert " + std::to_string(e) + " width " + std::to_string(ff));
                const int local_blocks = ff / (32 * NCARD);
                blocks[(size_t) e] = local_blocks;
                offs[(size_t) e] = total_bytes;
                total_bytes += (size_t) local_blocks * (size_t) 32 * row_bytes;
                sum_ff += ff;
            }
            if ((size_t) sum_ff * row_bytes != tu.nbytes || (size_t) sum_ff * row_bytes != td.nbytes)
                throw std::runtime_error("nano: " + at + "ragged expert tensors do not match their width table");
            // Up: each expert's selected hidden rows, flattened as [LAT, sum_ff]. The card takes its
            // contiguous half of every expert's rows.
            std::vector<uint8_t> hup(total_bytes);
            long long prefix = 0;
            for (int e = 0; e < NEXP; ++e) {
                const int ff = rf[(size_t) e];
                const int local_blocks = blocks[(size_t) e];
                const int local_els = local_blocks * 32;
                const size_t src = (size_t) (prefix + (long long) c.dev * local_els) * row_bytes;
                std::memcpy(hup.data() + offs[(size_t) e], tu.data + src, (size_t) local_els * row_bytes);
                prefix += ff;
            }
#ifdef FNX_MX_BAND
            for (int e = 0; e < NEXP; ++e)
                mx::pack_host(hup.data() + offs[(size_t) e], LAT / 32, blocks[(size_t) e]);
#endif
            uint8_t* up_dev = up.put<uint8_t>(hup.data(), hup.size());
            // Down: per expert LAT rows of [ff/32] blocks; the card takes its half of the blocks
            // from every row. Ragged down experts use a width-independent row-major layout:
            // all row payload uint4s, then the row scales. Both are coalesced in the decode
            // and tensor-core readers.
            std::vector<uint8_t> hdn(total_bytes);
            prefix = 0;
            for (int e = 0; e < NEXP; ++e) {
                const int ff = rf[(size_t) e];
                const int total_blocks = ff / 32;
                const int local_blocks = blocks[(size_t) e];
                const size_t src_expert = (size_t) (prefix / 32) * (size_t) LAT * 17;
                uint8_t* dst = hdn.data() + offs[(size_t) e];
                uint4* pay = reinterpret_cast<uint4*>(dst);
                uint8_t* sc = dst + (size_t) 16 * LAT * local_blocks;
                for (int r = 0; r < LAT; ++r) {
                    const uint8_t* src = td.data + src_expert + ((size_t) r * total_blocks + (size_t) c.dev * local_blocks) * 17;
                    for (int b = 0; b < local_blocks; ++b, src += 17) {
                        const size_t idx = (size_t) r * local_blocks + b;
                        std::memcpy(&pay[idx], src + 1, 16);
                        sc[idx] = src[0];
                    }
                }
                prefix += ff;
            }
            uint8_t* dn_dev = up.put<uint8_t>(hdn.data(), hdn.size());
            std::vector<const char*> up_ptrs((size_t) NEXP), dn_ptrs((size_t) NEXP);
            for (int e = 0; e < NEXP; ++e) {
                up_ptrs[(size_t) e] = reinterpret_cast<const char*>(up_dev + offs[(size_t) e]);
                dn_ptrs[(size_t) e] = reinterpret_cast<const char*>(dn_dev + offs[(size_t) e]);
            }
            w.ragged = true;
            w.e_blocks = up.put<int>(blocks.data(), blocks.size() * sizeof(int));
            w.e_up = DW{};
            w.e_dn = DW{};
            w.e_up.type = T_MXFP4;
            w.e_up.n_in = LAT;
            w.e_up.n_out = s.ffs;
            w.e_up.row_bytes = row_bytes;
            w.e_up.p = up_dev;
            w.e_up.ep = up.put<const char*>(up_ptrs.data(), up_ptrs.size() * sizeof(const char*));
            w.e_dn.type = T_MXFP4;
            w.e_dn.n_in = s.ffs;
            w.e_dn.n_out = LAT;
            w.e_dn.row_bytes = (size_t) (s.ffs / 32) * 17;
            // ragged down weights use the row-major payload+scale layout (not band-packed)
            w.e_dn.p = dn_dev;
            w.e_dn.ep = up.put<const char*>(dn_ptrs.data(), dn_ptrs.size() * sizeof(const char*));
            w.e_up_stride = 0;
            w.e_dn_stride = 0;
        } else {
            w.e_up = up.expert_rows(T("ffn_up_exps.weight"), c.ff0, c.ff1, w.e_up_stride, host_up, host_up ? order : nullptr);
            w.e_dn = up.expert_cols(T("ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.e_dn_stride, host_dn, host_dn ? order : nullptr);
        }
        w.sh_up = up.dense(up.rows(T("ffn_up_shexp.weight"), s.fe_r));
        w.sh_dn = up.dense(up.cols(T("ffn_down_shexp.weight"), s.fe_b));
        nano_q8(w.lat_dn, LAT, N, at + "ffn_latent_down");
        nano_q8(w.lat_up, N, LAT, at + "ffn_latent_up");
        nano_q8(w.sh_up, s.ffs, N, at + "ffn_up_shexp rows");
        nano_q8(w.sh_dn, N, s.ffs, at + "ffn_down_shexp columns");
        for (const DW* d : {&w.e_up, &w.e_dn})
            if (d->type != T_MXFP4) throw std::runtime_error("nano: " + at + "routed experts are not MXFP4 (the expert kernels read MXFP4)");
        if (w.e_up.n_in != LAT || w.e_up.n_out != s.ffs || w.e_dn.n_in != s.ffs || w.e_dn.n_out != LAT)
            throw std::runtime_error("nano: " + at + "routed experts are not " + std::to_string(LAT) + " -> " + std::to_string(s.ffs) + " -> " +
                                     std::to_string(LAT) + " on this card");
    }
}

// resident: the routed experts VRAM holds (Model::resident; empty: all of them). With some out, every routed expert gets a
// copy in mapped page-locked RAM and the card an ExpertCache of slots for the resident ones
void nano_load_card(Stager& st, CardW& c, const std::vector<std::vector<char>>& resident,
                    const std::vector<std::vector<int>>& host_order, const nano::Plan& plan) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    Up up{c};
    const NanoSlices s = nano_slices(c);
    c.L.resize(NL);
    if (!resident.empty()) {
        c.ec_host_gu.assign((size_t) NL * NEXP, nullptr);
        c.ec_host_dn.assign((size_t) NL * NEXP, nullptr);
    }
    for (int l = 0; l < NL; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        const bool host = !resident.empty() && nano_moe(l);
        const int* order = nullptr;
        if (host) {
            if ((int) host_order.size() != NL || (int) host_order[(size_t) l].size() != NEXP)
                throw std::runtime_error("nano: block " + std::to_string(l) + "'s experts have no host order");
            order = host_order[(size_t) l].data();
        }
        const std::vector<int>* ragged_ff = (l < (int) plan.blocks.size() && plan.blocks[(size_t) l].ragged)
                                                ? &plan.blocks[(size_t) l].expert_ff : nullptr;
        nano_load_block(up, [&](const std::string& n) -> const Tensor& { return st.t(l, blk + n); }, c, s, c.L[(size_t) l], nano_mqa(l) ? nano_slot(l) : -1,
                        nano_noffn(l) ? nano::Ffn::NONE : nano_dense(l) ? nano::Ffn::DENSE : nano::Ffn::MOE, true,
                        "block " + std::to_string(l) + "'s ", host ? &c.ec_host_gu[(size_t) l * NEXP] : nullptr,
                        host ? &c.ec_host_dn[(size_t) l * NEXP] : nullptr, order, ragged_ff);
        st.done(l);
    }
    if (!resident.empty()) up.expert_cache(resident, c.ec_host_gu, c.ec_host_dn, nullptr);
    c.hc_head = up.put<float>(nano_f32v(st.t(NL, "hc_head_read.weight"), 3), 12);
    c.out_norm = up.f32(st.t(NL, "output_norm.weight"), N);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    nano_q8(c.out, c.v1 - c.v0, N, "output.weight's rows");
    st.done(NL);
}

}  // namespace

Model::Model(const std::string& path, Load how, Store* store, const std::string* image) : g(path) {
    (void) store, (void) image;
    if (how != Load::PLAIN) throw std::runtime_error("nano: plain loads only (the lab's holder does not hold Nano)");
    {
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        if (ndev != NCARD)
            throw std::runtime_error("nano: built for " + std::to_string(NCARD) + " cards (FNX_NCARD), " + std::to_string(ndev) +
                                     " visible: set CUDA_VISIBLE_DEVICES (a config's \"gpu\") to " + std::to_string(NCARD) +
                                     " of them, or build for " + std::to_string(ndev) + " (make FNX_NCARD=" + std::to_string(ndev) + ")");
        check_cards();
    }
    // settings Qwen's engine reads that Nano's would leave unread: no arena (the K/V pool does not borrow expert slots),
    // no n-gram table
    for (const char* v : {"FNX_ARENA", "FNX_NGRAM", "FNX_NGRAM_CACHE_MIB", "FNX_NGRAM_THREADS"})
        if (std::getenv(v)) throw std::runtime_error(std::string("nano: ") + v + " is set, and Nano has no arena and no n-gram table");
    plan = nano::plan(nano::layout_of(g), nullptr, NCARD);
    {   // the engine's blocks are compiled (model.hpp's nano_mqa, nano_dense, nano_noffn): a file of another pattern is refused
        nano::Plan compiled;
        for (int l = 0; l < NL; ++l)
            compiled.blocks.push_back({nano_mqa(l) ? nano::Mixer::MQA : nano::Mixer::GDP,
                                       nano_noffn(l) ? nano::Ffn::NONE : nano_dense(l) ? nano::Ffn::DENSE : nano::Ffn::MOE});
        if (plan.pattern() != compiled.pattern())
            throw std::runtime_error("nano: the file's blocks are " + plan.pattern() + ", and this engine is built for " + compiled.pattern());
    }
    eps = plan.eps_rms;
    eps_ln = plan.eps_ln;
    expert_scale = plan.expert_scale;
    ctx_train = plan.ctx_train;
    rope_base = 0;   // no rotary
    tok_embd = &g.t("token_embd.weight");
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("nano: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    vocab = (int) tok_embd->ne[1];
    {   // [IMG]: a picture's cells in a prompt (tools/sfnx.cpp, GENI), each with its row from the mmproj (sfnx-vision)
        const std::vector<std::string>& toks = g.tokens();
        const auto it = std::find(toks.begin(), toks.end(), "[IMG]");
        if (it == toks.end()) throw std::runtime_error("nano: the tokenizer has no [IMG] token");
        ple_image = it - toks.begin();
        // tools/sfnx.cpp stops on 2 and ends a turn at 3, as the server's profile (front/src/profile.rs) does
        if (toks.size() < 4 || toks[2] != "</s>" || toks[3] != "[INST]")
            throw std::runtime_error("nano: the tokenizer's ids 2 and 3 are not </s> and [INST] (the engine's stop and turn ids)");
    }
    if (g.t("output.weight").ne[1] != vocab || g.t("output.weight").ne[0] != N)
        throw std::runtime_error("nano: output.weight is not [" + std::to_string(N) + "][" + std::to_string(vocab) + "] (token_embd's vocabulary)");
    {
        const auto t0 = std::chrono::steady_clock::now();
        lock_in_ram(*tok_embd);
        std::fprintf(stderr, "nano: %s (%.1f GB) locked in RAM in %.1f s\n", tok_embd->name.c_str(), tok_embd->nbytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    cards.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        const nano::CardSplit& s = plan.cards[(size_t) c];
        CardW& cw = cards[(size_t) c];
        cw.dev = c;
        cw.gh0 = s.gh0, cw.ngh = s.gh1 - s.gh0;
        cw.q0 = s.q0, cw.nq = s.q1 - s.q0;
        cw.ff0 = s.fe0, cw.ff1 = s.fe1;
        cw.fd0 = s.fd0, cw.fd1 = s.fd1;
        cw.v0 = s.v0, cw.v1 = s.v1;
        if (cw.nq > NANO_NQ_MAX) throw std::runtime_error("nano: card " + std::to_string(c) + " holds " + std::to_string(cw.nq) + " query heads, the attention takes " + std::to_string(NANO_NQ_MAX));
    }
    if (plan.ragged) {
        if (const char* ram_s = std::getenv("FNX_EXPERT_RAM_GIB")) {
            char* end = nullptr;
            const double gib = std::strtod(ram_s, &end);
            if (end == ram_s || *end || gib != 0)
                throw std::runtime_error("nano: a ragged pruned model needs every expert in VRAM; set FNX_EXPERT_RAM_GIB=0");
        }
    }
    choose_residency();
    const auto t0 = std::chrono::steady_clock::now();
    Stager st(g, nano_groups(g), NCARD);
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                nano_load_card(st, cards[(size_t) c], resident, host_order, plan);
            } catch (const std::exception& e) {
                errs[(size_t) c] = e.what();
                if (std::strstr(e.what(), "out of memory"))
                    errs[(size_t) c] += std::string(" (the weights do not fit this card's VRAM: FNX_EXPERT_RAM_GIB=G keeps the coldest G GiB of "
                                                    "routed experts in RAM") + (resident.empty() ? ")" : ", more of them)");
                st.abort("card " + std::to_string(c) + " failed");
            }
        });
    for (auto& t : th) t.join();
    throw_card_errors(errs);
    std::fprintf(stderr, "nano: weights read in %.1f s of reading (%.1f GB from the disk, %.1f GB from the page cache), placed in %.1f s\n",
                 st.read_seconds(), st.disk_bytes() / 1e9, st.cache_bytes() / 1e9,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// FNX_EXPERT_RAM_GIB=G (default 0: every routed expert in VRAM) keeps the coldest G GiB of them (whole experts, every
// card's slices) in RAM, ranked by FNX_EXPERT_PROFILE (FNX_ROUTE_COUNT's tallies, [decode | prompt][NL][NEXP]; default
// data/expert-routes-nano.bin): decode and prompt picks weighted equally, per byte
void Model::choose_residency() {
    resident.clear();
    host_order.clear();
    const char* ram_s = std::getenv("FNX_EXPERT_RAM_GIB");
    if (!ram_s) {
        if (std::getenv("FNX_EXPERT_PROFILE")) throw std::runtime_error("nano: FNX_EXPERT_PROFILE is set without FNX_EXPERT_RAM_GIB, which it ranks for");
        return;
    }
    char* end = nullptr;
    const double gib = std::strtod(ram_s, &end);
    if (end == ram_s || *end || !(gib >= 0)) throw std::runtime_error(std::string("nano: FNX_EXPERT_RAM_GIB: GiB (0 or more), not '") + ram_s + "'");
    if (gib == 0) {
        if (std::getenv("FNX_EXPERT_PROFILE")) throw std::runtime_error("nano: FNX_EXPERT_PROFILE is set with FNX_EXPERT_RAM_GIB=0, which puts no expert in RAM to rank");
        return;
    }
    const char* prof_s = std::getenv("FNX_EXPERT_PROFILE");
    const std::string prof = prof_s ? prof_s : std::string(FNX_DIR) + "/data/expert-routes-nano.bin";
    std::vector<unsigned> cnt((size_t) 2 * NL * NEXP);
    {
        std::FILE* f = std::fopen(prof.c_str(), "rb");
        const bool ok = f && std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) == cnt.size() && std::fgetc(f) == EOF;
        if (f) std::fclose(f);
        if (!ok) throw std::runtime_error("nano: FNX_EXPERT_PROFILE " + prof + ": not " + std::to_string(cnt.size()) + " tallies (FNX_ROUTE_COUNT's)");
    }
    double td = 0, tp = 0;
    for (int i = 0; i < NL * NEXP; ++i) td += cnt[(size_t) i], tp += cnt[(size_t) (NL * NEXP + i)];
    if (td == 0 || tp == 0) throw std::runtime_error("nano: FNX_EXPERT_PROFILE " + prof + ": no decode or no prompt picks tallied");
    std::vector<double> bytes(NL, 0.0), score((size_t) NL * NEXP, 0.0);
    std::vector<int> order;
    for (int l = 0; l < NL; ++l) {
        if (!nano_moe(l)) {
            for (int e = 0; e < NEXP; ++e)
                if (cnt[(size_t) l * NEXP + e] || cnt[(size_t) (NL + l) * NEXP + e])
                    throw std::runtime_error("nano: FNX_EXPERT_PROFILE " + prof + ": picks tallied in block " + std::to_string(l) + ", which has no routed experts");
            continue;
        }
        const std::string b = "blk." + std::to_string(l) + ".";
        bytes[(size_t) l] = (double) (g.t(b + "ffn_up_exps.weight").nbytes + g.t(b + "ffn_down_exps.weight").nbytes) / NEXP;
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            score[i] = (cnt[i] / td + cnt[(size_t) NL * NEXP + i] / tp) / bytes[(size_t) l];
            order.push_back((int) i);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] < score[(size_t) b]; });
    resident.assign(NL, std::vector<char>(NEXP, 0));
    for (int l = 0; l < NL; ++l)
        if (nano_moe(l)) std::fill(resident[(size_t) l].begin(), resident[(size_t) l].end(), 1);
    const double want = gib * (double) (1ull << 30);
    double moved = 0;
    int n = 0;
    for (int i : order) {
        if (moved >= want) break;
        resident[(size_t) (i / NEXP)][(size_t) (i % NEXP)] = 0;
        moved += bytes[(size_t) (i / NEXP)];
        ++n;
    }
    if (n == (int) order.size()) throw std::runtime_error("nano: FNX_EXPERT_RAM_GIB=" + std::string(ram_s) + " puts every routed expert in RAM; a window needs slots");
    host_order.assign(NL, {});
    for (int l = 0; l < NL; ++l) {
        if (!nano_moe(l)) continue;
        std::vector<int>& h = host_order[(size_t) l];
        h.resize(NEXP);
        for (int e = 0; e < NEXP; ++e) h[(size_t) e] = e;
        const size_t base = (size_t) l * NEXP;
        std::stable_sort(h.begin(), h.end(), [&](int a, int b) { return score[base + (size_t) a] < score[base + (size_t) b]; });
    }
    std::fprintf(stderr, "nano: %d of %zu routed experts (%.1f GiB) in RAM, ranked by %s\n", n, order.size(), moved / (1ull << 30), prof.c_str());
}
void Model::place_experts() { throw std::runtime_error("nano: no lab workers (plain loads only)"); }
void Model::free_experts() { throw std::runtime_error("nano: no lab workers (plain loads only)"); }
std::string Model::image() const { throw std::runtime_error("nano: no lab holder (plain loads only)"); }
void Model::restore(const std::string&, const Store&) { throw std::runtime_error("nano: no lab holder (plain loads only)"); }

// the draft block: "nextn" for the main GGUF's own (blk.NL), else the path of a GGUF holding it (Unsloth's mtp-*.gguf),
// held to the same contract beside the main one. Split as the trunk's blocks are, with its input projection and norms
// copied, and the draft head: this card's share of output.weight's rows (the whole vocabulary; vocab_file must be empty)
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    std::unique_ptr<Gguf> own;
    const Gguf* src = &m.g;
    if (dir == "nextn") {
        if (m.plan.draft != nano::Draft::MAIN) throw std::runtime_error("mtp: the main GGUF has no draft block (nextn_predict_layers 0): give the draft GGUF's path");
    } else {
        own = std::make_unique<Gguf>(dir);
        const nano::Layout dl = nano::layout_of(*own);
        const nano::Plan p = nano::plan(nano::layout_of(m.g), &dl, NCARD);
        if (p.draft != nano::Draft::FILE) throw std::runtime_error("mtp: " + dir + " is not a draft GGUF of this model");
        // the same checkpoint's: the draft GGUF carries the embeddings and the head it was trained with, byte for byte
        // the main GGUF's (a draft block of another release or fine-tune loads with the same shapes and drafts poorly)
        for (const char* name : {"token_embd.weight", "output.weight"}) {
            const Tensor& a = m.g.t(name);
            const Tensor& b = own->t(name);
            if (a.type != b.type || a.nbytes != b.nbytes || std::memcmp(a.data, b.data, a.nbytes) != 0)
                throw std::runtime_error("mtp: " + dir + "'s " + name + " is not the main GGUF's: a draft block of another checkpoint");
        }
        src = own.get();
    }
    // the draft head reads the whole vocabulary: no draft vocabulary file is made for Nano yet, and a file of another
    // model's ids (Flash-Next's are all inside Nano's range) would pass every id check
    if (!vocab_file.empty())
        throw std::runtime_error("mtp: Nano has no draft vocabulary files yet (its draft head reads the whole vocabulary): " + vocab_file);
    for (int i = 0; i < m.vocab; ++i) vocab.push_back(i);
    const std::string blk = "blk." + std::to_string(m.plan.draft_block) + ".";
    const Tensor& out_w = m.g.t("output.weight");
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
        th.emplace_back([&, c] {
            try {
                MtpCard& mc = cards[c];
                const CardW& cw = m.cards[(size_t) c];
                ck(cudaSetDevice(cw.dev), "cudaSetDevice");
                mc.dev = cw.dev;
                CardW sink = cw;   // the trunk's split; Up counts bytes into it
                sink.L.clear();
                Up up{sink, nullptr, &mc.allocs};
                auto T = [&](const std::string& n) -> const Tensor& { return src->t(blk + n); };
                nano_load_block(up, T, cw, nano_slices(cw), mc.L, NANO_SLOTS - 1, nano::Ffn::MOE, false, "the draft block's ");
                mc.eh = up.dense(up.rows(T("nextn.eh_proj.weight"), range(0, N)));
                nano_q8(mc.eh, N, 2 * N, "the draft block's nextn.eh_proj");
                mc.enorm = up.f32(T("nextn.enorm.weight"), N);
                mc.hnorm = up.f32(T("nextn.hnorm.weight"), N);
                mc.head_norm = up.f32(T("nextn.shared_head_norm.weight"), N);
                mc.head = up.dense(up.rows(out_w, std::vector<int>(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1)));
                nano_q8(mc.head, mc.dv1 - mc.dv0, N, "the draft head's output.weight rows");
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    }
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);   // no destructor runs for a constructor that throws
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
Mtp::~Mtp() { free_mtp_cards(cards); }

#else
#if FNX_27B
// The 27B's layers on a card, from load_card's channel lists: the recurrent layers as Flash-Next's; attention split by
// heads (K/V too: each card keeps its own heads' cache, src/s27_attn.cuh), q | gate, K and V stacked in one matrix;
// the dense FFN by FF width; then the head, and the draft layer (blk.NL, stage group NL + 1). Every matrix q8s reads
// is Q8_0: the 27B's path has no other matvec
void load_layers_27b(Stager& st, CardW& c, Up& up, const std::vector<int>& conv_rows, const std::vector<int>& zrows,
                     const std::vector<int>& vblocks, const std::vector<int>& qrows, const std::vector<int>& kvrows,
                     const std::vector<int>& woblocks) {
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    const std::vector<int>& vheads = c.vheads;
    auto q8 = [](const DW& d, const std::string& what) {
        if (!d.s.q) throw std::runtime_error("27b: " + what + " is not Q8_0 (the 27B's matvecs read Q8_0 only)");
    };
    // the shape the window writes and reads it at (rows are the output stride; a wrong one would land at another)
    auto shape = [](const DW& d, int out, int in, const std::string& what) {
        if (d.n_out != out || d.n_in != in)
            throw std::runtime_error("27b: " + what + " is " + std::to_string(d.n_out) + " x " + std::to_string(d.n_in) + ", not " +
                                     std::to_string(out) + " x " + std::to_string(in));
    };
    const int ffs = c.fd1 - c.fd0, qkv = c.nq * 2 * HD + 2 * c.nkv * HD;
    auto attn = [&](LayerW& w, auto&& T) {
        w.wq = up.dense(up.rows3(T("attn_q.weight"), qrows, T("attn_k.weight"), kvrows, T("attn_v.weight"), kvrows));
        w.wo = up.dense(up.cols(T("attn_output.weight"), woblocks));
        w.q_norm = up.f32(T("attn_q_norm.weight"), HD);
        w.k_norm = up.f32(T("attn_k_norm.weight"), HD);
    };
    auto ffn = [&](LayerW& w, auto&& T) {
        w.attn_norm = up.f32(T("attn_norm.weight"), N);
        w.ffn_norm = up.f32(T("post_attention_norm.weight"), N);
        w.ffn_gu = up.dense(up.rows2(T("ffn_gate.weight"), range(c.fd0, c.fd1), T("ffn_up.weight"), range(c.fd0, c.fd1)));
        w.ffn_down = up.dense(up.cols(T("ffn_down.weight"), range(c.fd0 / 32, c.fd1 / 32)));
    };
    c.L.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        auto T = [&](const char* s) -> const Tensor& { return L(l, s); };
        if (!is_attn(l)) {
            w.qkvz = up.dense(up.rows2(T("attn_qkv.weight"), conv_rows, T("attn_gate.weight"), zrows));
            w.ab = up.f32_rows2(T("ssm_alpha.weight"), T("ssm_beta.weight"), vheads, N);
            w.ssm_out = up.dense(up.cols(T("ssm_out.weight"), vblocks));
            w.conv = up.f32_rows(T("ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(T("ssm_a"), nh);
            const float* df = f32_data(T("ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(T("ssm_norm.weight"), HS);
            q8(w.qkvz, "layer " + std::to_string(l) + "'s qkv | gate"), q8(w.ssm_out, "layer " + std::to_string(l) + "'s ssm_out");
            shape(w.qkvz, c.conv_ch() + c.nv() * HS, N, "layer " + std::to_string(l) + "'s qkv | gate");
            shape(w.ssm_out, N, c.nv() * HS, "layer " + std::to_string(l) + "'s ssm_out");
        } else {
            attn(w, T);
            q8(w.wq, "layer " + std::to_string(l) + "'s q | k | v"), q8(w.wo, "layer " + std::to_string(l) + "'s attn_output");
            shape(w.wq, qkv, N, "layer " + std::to_string(l) + "'s q | k | v");
            shape(w.wo, N, c.nq * HD, "layer " + std::to_string(l) + "'s attn_output");
        }
        ffn(w, T);
        q8(w.ffn_gu, "layer " + std::to_string(l) + "'s gate | up"), q8(w.ffn_down, "layer " + std::to_string(l) + "'s down");
        shape(w.ffn_gu, 2 * ffs, N, "layer " + std::to_string(l) + "'s gate | up");
        shape(w.ffn_down, N, ffs, "layer " + std::to_string(l) + "'s down");
        st.done(l);
    }
    c.out_norm = up.f32(st.t(NL, "output_norm.weight"), N);
    c.out = up.dense(up.rows(st.t(NL, "output.weight"), range(c.v0, c.v1)));
    q8(c.out, "output.weight");
    shape(c.out, c.v1 - c.v0, N, "output.weight's rows");
    st.done(NL);
    {
        auto T = [&](const char* s) -> const Tensor& { return st.t(NL + 1, "blk." + std::to_string(NL) + "." + s); };
        attn(c.mtp, T);
        ffn(c.mtp, T);
        c.mtp_eh = up.dense(up.rows(T("nextn.eh_proj.weight"), range(0, N)));   // every card the whole of it
        c.mtp_enorm = up.f32(T("nextn.enorm.weight"), N);
        c.mtp_hnorm = up.f32(T("nextn.hnorm.weight"), N);
        c.mtp_head_norm = up.f32(T("nextn.shared_head_norm.weight"), N);
        for (const DW* d : {&c.mtp.wq, &c.mtp.wo, &c.mtp.ffn_gu, &c.mtp.ffn_down, &c.mtp_eh}) q8(*d, "a draft layer matrix");
        shape(c.mtp.wq, qkv, N, "the draft layer's q | k | v");
        shape(c.mtp.wo, N, c.nq * HD, "the draft layer's attn_output");
        shape(c.mtp.ffn_gu, 2 * ffs, N, "the draft layer's gate | up");
        shape(c.mtp.ffn_down, N, ffs, "the draft layer's down");
        shape(c.mtp_eh, N, 2 * N, "the draft layer's eh_proj");
        st.done(NL + 1);
    }
}
#endif

// The tensors come from st: group l is layer l's, group NL the output head's (stage_groups); each group is given back
// once this card is through with it.
// host_experts: every routed expert to a host copy (an ExpertCache, or the lab's holder); store: the holder's shared memory
void load_card(Stager& st, CardW& c, const std::vector<std::vector<char>>& resident, const std::vector<double>* arena_score,
               Store* store, bool host_experts) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    Up up{c, store};
    auto L = [&](int l, const char* s) -> const Tensor& { return st.t(l, "blk." + std::to_string(l) + "." + s); };
    // recurrent channel lists: q, k for this card's key heads; v for its value heads (s * NKH + k)
    std::vector<int> qch, kch, vch, vblocks;
    const std::vector<int>& vheads = c.vheads;
    for (int k = c.k0; k < c.k0 + c.nk; ++k)
        for (int i = 0; i < HS; ++i) { qch.push_back(k * HS + i); kch.push_back(NKH * HS + k * HS + i); }
    {
        std::vector<int> vmap;
        std::vector<bool> seen(c.nk, false);
        for (int h : vheads) {
            const int kl = h % NKH - c.k0;
            if (kl < 0 || kl >= c.nk) throw std::runtime_error("fnx: a value head whose key head is not on its card");
            vmap.push_back(kl | (seen[kl] ? 0 : 1 << 8));
            seen[kl] = true;
            for (int i = 0; i < HS; ++i) vch.push_back(2 * NKH * HS + h * HS + i);
            for (int b = 0; b < HS / 32; ++b) vblocks.push_back(h * HS / 32 + b);
        }
        for (int kl = 0; kl < c.nk; ++kl)
            if (!seen[kl]) throw std::runtime_error("fnx: a key head with no value head on its card");
        c.vmap = up.put<int>(vmap.data(), vmap.size() * 4);
    }
    std::vector<int> conv_rows = qch;
    conv_rows.insert(conv_rows.end(), kch.begin(), kch.end());
    conv_rows.insert(conv_rows.end(), vch.begin(), vch.end());
    std::vector<int> zrows;
    for (int ch : vch) zrows.push_back(ch - 2 * NKH * HS);
    // attention rows: q heads (q + gate, 2 * HD rows each), KV heads; wo input blocks of the q heads
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
#if FNX_27B
    (void) resident, (void) arena_score, (void) host_experts;
    load_layers_27b(st, c, up, conv_rows, zrows, vblocks, qrows, kvrows, woblocks);
    return;
#endif
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    c.L.resize(NL);
    std::vector<const char*> hgu(host_experts ? (size_t) NL * NEXP : 0), hdn(hgu.size());   // the experts' host copies
    for (int l = 0; l < NL; ++l) {
        LayerW& w = c.L[l];
        const char** hg = host_experts ? hgu.data() + (size_t) l * NEXP : nullptr;
        const char** hd = host_experts ? hdn.data() + (size_t) l * NEXP : nullptr;
        const std::string blk = "blk." + std::to_string(l) + ".";
        const char* hp[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            const std::string pre = hp[h];
            w.hc_norm[h] = up.f32(L(l, (pre + "norm.weight").c_str()), D);
            if (st.has(l, blk + pre + "down_inject.weight")) {   // a newer converter's: the down rows, then the inject rows
                const Tensor& di = L(l, (pre + "down_inject.weight").c_str());
                if (di.ne[0] != D || di.ne[1] != LR + HC)
                    throw std::runtime_error("fnx: " + di.name + " is " + std::to_string(di.ne[0]) + " by " + std::to_string(di.ne[1]) +
                                             ", not the " + std::to_string(D) + " by " + std::to_string(LR + HC) + " the hc read takes");
                w.hc_down[h] = up.hc_mat(di, LR + HC, D);
                w.hc_inj_q8[h] = true;
            } else {
                w.hc_down[h] = up.hc_mat(L(l, (pre + "down.weight").c_str()), LR, D);
                const Tensor& inj = L(l, (pre + "inject.weight").c_str());
                if (inj.ne[0] != D || inj.ne[1] != HC || inj.nrows() != HC)
                    throw std::runtime_error("fnx: " + inj.name + " is " + std::to_string(inj.ne[0]) + " by " + std::to_string(inj.nrows()) +
                                             ", not the " + std::to_string(D) + " by " + std::to_string(HC) + " the hc read takes");
                w.hc_inj[h] = up.bf16(inj);
            }
            w.hc_up[h] = up.hc_mat(L(l, (pre + "up.weight").c_str()), D, LR);
        }
        const Tensor& gi = L(l, "ffn_gate_inp.weight");
        const Tensor& gs = L(l, "ffn_gate_inp_shexp.weight");
        if (gi.ne[1] != NEXP || gs.ne[1] != 1)
            throw std::runtime_error("fnx: " + gi.name + " holds " + std::to_string(gi.ne[1]) + " rows and " + gs.name + " " +
                                     std::to_string(gs.ne[1]) + ", not the " + std::to_string(NEXP) +
                                     " gate rows and 1 shared row k_router_route reads");
        w.router = up.f32_cat(gi, gs, N);
        if (!is_attn(l)) {
            constexpr int QKV_ROWS = 2 * NKH * HS + NVH * HS;
            if (st.has(l, blk + "attn_qkv_gate.weight")) {   // q | k | v rows, then the gate's
                const Tensor& t = L(l, "attn_qkv_gate.weight");
                if (t.ne[0] != N || t.ne[1] != QKV_ROWS + NVH * HS)
                    throw std::runtime_error("fnx: " + t.name + " is " + std::to_string(t.ne[0]) + " by " + std::to_string(t.ne[1]) +
                                             ", not " + std::to_string(N) + " by " + std::to_string(QKV_ROWS + NVH * HS));
                std::vector<int> zr;
                for (int r : zrows) zr.push_back(QKV_ROWS + r);
                w.qkvz = up.drows2(t, conv_rows, t, zr, N);
            } else {
                w.qkvz = up.drows2(L(l, "attn_qkv.weight"), conv_rows, L(l, "attn_gate.weight"), zrows, N);
            }
            if (st.has(l, blk + "ssm_beta_alpha.weight")) {   // beta rows, then alpha's
                const Tensor& t = L(l, "ssm_beta_alpha.weight");
                if (t.ne[1] != 2 * NVH)
                    throw std::runtime_error("fnx: " + t.name + " has " + std::to_string(t.ne[1]) + " rows, not " + std::to_string(2 * NVH));
                std::vector<int> ar;
                for (int h : vheads) ar.push_back(NVH + h);
                w.ab = up.f32_rows_of(t, ar, vheads, N);
            } else {
                w.ab = up.f32_rows2(L(l, "ssm_alpha.weight"), L(l, "ssm_beta.weight"), vheads, N);
            }
            w.ssm_out = up.dcols(L(l, "ssm_out.weight"), NVH * HS, N, vblocks);
            w.conv = up.f32_rows(L(l, "ssm_conv1d.weight"), conv_rows, 4);
            std::vector<float> a, dt;
            const size_t nh = (size_t) *std::max_element(vheads.begin(), vheads.end()) + 1;
            const float* af = f32_data(L(l, "ssm_a"), nh);
            const float* df = f32_data(L(l, "ssm_dt.bias"), nh);
            for (int h : vheads) { a.push_back(af[h]); dt.push_back(df[h]); }
            w.ssm_a = up.put<float>(a.data(), a.size() * 4);
            w.dt_bias = up.put<float>(dt.data(), dt.size() * 4);
            w.ssm_norm = up.f32(L(l, "ssm_norm.weight"), HS);
        } else {
            w.wq = up.drows(L(l, "attn_q.weight"), N, qrows_all);
            w.wk = up.drows(L(l, "attn_k.weight"), N, kvrows_all);
            w.wv = up.drows(L(l, "attn_v.weight"), N, kvrows_all);
            w.wo = up.dcols(L(l, "attn_output.weight"), NQH * HD, N, woblocks);
            w.q_norm = up.f32(L(l, "attn_q_norm.weight"), HD);
            w.k_norm = up.f32(L(l, "attn_k_norm.weight"), HD);
            const Tensor& iq = L(l, "indexer.q_proj.weight");
            const Tensor& ik = L(l, "indexer.k_proj.weight");
            if (iq.ne[1] != QSA_HEADS * QSA_KEY || iq.ne[0] != N || ik.ne[1] != QSA_KEY || ik.ne[0] != N)
                throw std::runtime_error("fnx: " + iq.name + " is " + std::to_string(iq.ne[0]) + " by " + std::to_string(iq.ne[1]) +
                                         " and " + ik.name + " is " + std::to_string(ik.ne[0]) + " by " + std::to_string(ik.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(QSA_HEADS * QSA_KEY) + " and " +
                                         std::to_string(N) + " by " + std::to_string(QSA_KEY) + " k_idx_proj reads");
            w.idx_wq = up.bf16(iq);
            w.idx_wk = up.bf16(ik);
            w.idx_qn = up.f32(L(l, "indexer.q_norm.weight"), QSA_KEY);
            w.idx_kn = up.f32(L(l, "indexer.k_norm.weight"), QSA_KEY);
        }
        {
            const Tensor &tg = L(l, "ffn_gate_exps.weight"), &td = L(l, "ffn_down_exps.weight");
            if (!moe_gu_type_ok(tg.type) || !moe_down_type_ok(ks_type(td.type) ? ks_type(td.type) : td.type))
                throw std::runtime_error("fnx: layer " + std::to_string(l) + "'s routed experts are gate|up " + type_name(tg.type) +
                                         ", down " + type_name(td.type) +
                                         ": the expert kernels take gate|up Q4_K, Q5_K, Q5_1, Q6_K or Q8_0 and down Q5_1, Q8_0, Q5_K or Q6_K "
                                         "(src/moe_types.hpp)");
        }
        w.gu_e = up.expert_rows2(L(l, "ffn_gate_exps.weight"), L(l, "ffn_up_exps.weight"), c.ff0, c.ff1, w.gu_e_stride, hg);
        w.down_e = up.expert_cols(L(l, "ffn_down_exps.weight"), c.ff0 / 32, c.ff1 / 32, w.down_e_stride, hd);
        w.sh_gu = up.drows2(L(l, "ffn_gate_shexp.weight"), range(c.ff0, c.ff1), L(l, "ffn_up_shexp.weight"), range(c.ff0, c.ff1), N);
        w.sh_down = up.dcols(L(l, "ffn_down_shexp.weight"), FF_SH, N, range(c.ff0 / 32, c.ff1 / 32));
        for (const DW* d : {&w.sh_gu, &w.sh_down})
            if (!d->s.q && d->type != T_F16) throw std::runtime_error("fnx: layer " + std::to_string(l) + "'s shared expert is not Q8_0, F16 or BF16");
        if (l == PLE_LAYER) {
            const Tensor& pk = L(l, "ple_key.weight");
            const Tensor& pv = L(l, "ple_value.weight");
            // dense() reads N-wide xq rows and writes D-float rows into b->ple_key, N-float into b->ple_val
            if (pk.ne[0] != N || pk.ne[1] != D)
                throw std::runtime_error("fnx: " + pk.name + " is " + std::to_string(pk.ne[0]) + " by " + std::to_string(pk.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(D) + " its dense into the ple_key rows reads");
            if (pv.ne[0] != N || pv.ne[1] != N)
                throw std::runtime_error("fnx: " + pv.name + " is " + std::to_string(pv.ne[0]) + " by " + std::to_string(pv.ne[1]) +
                                         ", not the " + std::to_string(N) + " by " + std::to_string(N) + " its dense into the ple_val rows reads");
            c.ple_key = up.dense(up.rows(pk, range(0, (int) pk.ne[1])));
            c.ple_value = up.dense(up.rows(pv, range(0, (int) pv.ne[1])));
            c.ple_norm_key = up.f32(L(l, "ple_norm_key.weight"), D);
            c.ple_norm_query = up.f32(L(l, "ple_norm_query.weight"), D);
            c.ple_norm_conv = up.f32(L(l, "ple_norm_conv.weight"), D);
            const Tensor& pc = L(l, "ple_conv1d.weight");   // k_ple_conv reads w[ch * 4 + k]: 4 a row, D of them
            if (pc.ne[0] != 4 || pc.ne[1] != D)
                throw std::runtime_error("fnx: " + pc.name + " is " + std::to_string(pc.ne[0]) + " by " + std::to_string(pc.ne[1]) +
                                         ", not the 4 by " + std::to_string(D) + " k_ple_conv reads");
            c.ple_conv = up.f32_wide(pc, 4 * D);
        }
        st.done(l);
    }
    c.head_norm = up.f32(st.t(NL, "output_hc_norm.weight"), D);
    c.head_down = up.hc_mat(st.t(NL, "output_hc_down.weight"), LR, D);
    c.head_up = up.hc_mat(st.t(NL, "output_hc_up.weight"), D, LR);
    c.out = up.drows(st.t(NL, "output.weight"), N, range(c.v0, c.v1));
    st.done(NL);
    if (!resident.empty()) {   // tracked, so the engine can place them again with more in RAM (Engine: VRAM short)
        const size_t before = c.bytes;
        Up ue{c, store, &c.expert_mem};
        ue.expert_cache(resident, hgu, hdn, arena_score);
        c.expert_bytes = c.bytes - before;
    } else if (host_experts) c.ec_host_gu = hgu, c.ec_host_dn = hdn;   // the holder: placed by a worker
}

// ---------------------------------------------------------------- the draft layer
// Strata's runtime files: dense.txt lines "name kind rows cols offset bytes" into dense.bin (kind q8_0 | bf16 | f32)
struct MtpFiles {
    std::map<std::string, Tensor> t;
    void* base = nullptr;
    size_t size = 0;
    std::vector<uint8_t> gate_b, up_b, down_b;   // the experts' blocks: [512][640][2560], [512][640][2560], [512][2560][640]
    uint32_t etype = T_Q4_0;
    Tensor gate, up, down;
    explicit MtpFiles(const std::string& dir) {
        const int fd = ::open((dir + "/dense.bin").c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("mtp: cannot open " + dir + "/dense.bin");
        size = (size_t) lseek(fd, 0, SEEK_END);
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("mtp: cannot map dense.bin");
        std::ifstream idx(dir + "/dense.txt");
        if (!idx) throw std::runtime_error("mtp: cannot open " + dir + "/dense.txt");
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows, cols;
            uint64_t off, bytes;
            if (!(is >> name >> kind >> rows >> cols >> off >> bytes)) throw std::runtime_error("mtp: dense.txt: " + line);
            Tensor x;
            x.name = name;
            x.type = kind == "q8_0" ? T_Q8_0 : kind == "bf16" ? T_BF16 : kind == "f32" ? T_F32 : 0xffffffffu;
            if (x.type == 0xffffffffu) throw std::runtime_error("mtp: dense.txt: kind " + kind);
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.n_dims = 2;
            x.data = (const uint8_t*) base + off;
            x.nbytes = bytes;
            if (off + bytes > size || x.row_bytes() * rows != bytes) throw std::runtime_error("mtp: dense.txt: " + name + " does not fit");
            t[name] = x;
        }
        // FNX_MTP_EXPERTS: q2_0 is Strata's experts.bin (unpacked to Q4_0 blocks), q4_0 is tools/mtp_experts.py's
        // experts-q4_0.bin, made from the BF16 checkpoint; the same VRAM either way. Q8_0 drafted exactly as Q4_0 did
        // for ~420 MiB more a card, which the arena's reserve does not count: not offered.
        const char* ex_s = std::getenv("FNX_MTP_EXPERTS");
        const std::string ex = ex_s ? ex_s : "q4_0";
        if (ex == "q2_0") experts(dir + "/experts.bin");
        else if (ex == "q4_0") experts_blocks(dir + "/experts-q4_0.bin", T_Q4_0, 18);
        else throw std::runtime_error("mtp: FNX_MTP_EXPERTS=" + ex + ": q2_0 or q4_0");
        std::fprintf(stderr, "fnx: draft layer experts %s\n", ex.c_str());
        views();
    }
#if FNX_35B
    std::deque<std::vector<uint8_t>> owned;   // the matrices made here (a deque: their addresses stay put)
    // The 35B's draft layer from its GGUF (blk.NL), under the names of Strata's runtime files: the projections
    // requantized to Q8_0, the hyper-connection matrices to BF16 (as those files hold them; the loader splits them to
    // Q8 itself), norms and the router F32 as stored, the experts read from the mapping as they are. A draft layer
    // changes which tokens are tried, never the output, so its requantization is free.
    explicit MtpFiles(const Gguf& g) {
        const std::string b = "blk." + std::to_string(NL) + ".";
        auto src = [&](const std::string& n) -> const Tensor& { return g.t(b + n); };
        auto add = [&](const std::string& name, uint32_t type, int64_t rows, int64_t cols, std::vector<uint8_t> bytes) {
            owned.push_back(std::move(bytes));
            Tensor x;
            x.name = name;
            x.type = type;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.n_dims = 2;
            x.data = owned.back().data();
            x.nbytes = owned.back().size();
            if (x.row_bytes() * (size_t) rows != x.nbytes) throw std::runtime_error("mtp: " + name + " was made the wrong size");
            t[name] = x;
        };
        // rows [r0, r1), columns [c0, c1) of a tensor's values
        auto part = [](const Tensor& s, const std::vector<float>& v, int64_t r0, int64_t r1, int64_t c0, int64_t c1) {
            if (r0 < 0 || r1 > s.nrows() || r1 <= r0 || c0 < 0 || c1 > s.ne[0] || c1 <= c0)
                throw std::runtime_error("mtp: " + s.name + " has no rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") x columns [" +
                                         std::to_string(c0) + ", " + std::to_string(c1) + ")");
            std::vector<float> o;
            o.reserve((size_t) ((r1 - r0) * (c1 - c0)));
            for (int64_t r = r0; r < r1; ++r) o.insert(o.end(), v.begin() + r * s.ne[0] + c0, v.begin() + r * s.ne[0] + c1);
            return o;
        };
        auto q8 = [&](const std::string& name, const std::vector<float>& v, int64_t rows, int64_t cols) {
            if (cols % 32) throw std::runtime_error("mtp: " + name + " is " + std::to_string(cols) + " columns, not whole Q8_0 blocks");
            std::vector<uint8_t> o((size_t) (rows * cols / 32 * 34));
            quant_q8_0(v.data(), rows * cols, o.data());
            add(name, T_Q8_0, rows, cols, std::move(o));
        };
        auto bf16 = [&](const std::string& name, const std::vector<float>& v, int64_t rows, int64_t cols) {
            std::vector<uint8_t> o(v.size() * 2);
            for (size_t i = 0; i < v.size(); ++i) {
                const uint16_t h = f32_to_bf16(v[i]);
                std::memcpy(&o[2 * i], &h, 2);
            }
            add(name, T_BF16, rows, cols, std::move(o));
        };
        auto whole = [&](const std::string& n) { return src(n).nrows(); };
        auto q8_of = [&](const std::string& name, const std::string& n) {
            const Tensor& s = src(n);
            q8(name, dequant(s), s.nrows(), s.ne[0]);
        };
        auto as_is = [&](const std::string& name, const std::string& n) {
            Tensor x = src(n);
            x.name = name;
            t[name] = x;
        };
        {
            const Tensor& eh = src("nextn.eh_proj.weight");
            if (eh.ne[0] != 2 * N || eh.ne[1] != N) throw std::runtime_error("mtp: nextn.eh_proj.weight is not [embedding | hidden] (2N) to N");
            const std::vector<float> v = dequant(eh);
            q8("fc_embedding.weight", part(eh, v, 0, N, 0, N), N, N);
            q8("fc_hidden.weight", part(eh, v, 0, N, N, 2 * N), N, N);
        }
        as_is("pre_fc_norm_embedding.weight", "nextn.enorm.weight");
        as_is("pre_fc_norm_hidden.weight", "nextn.hnorm.weight");
        as_is("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight");
        {
            const Tensor &dn = src("nextn.hc_head_down.weight"), &upw = src("nextn.hc_head_up.weight");
            bf16("hyper_connection_mixer.input_mix_weight_down.weight", dequant(dn), dn.nrows(), dn.ne[0]);
            bf16("hyper_connection_mixer.input_mix_weight_up.weight", dequant(upw), upw.nrows(), upw.ne[0]);
        }
        const char* hp[2][2] = {{"attn_hyper_connection.", "hc_attn_"}, {"mlp_hyper_connection.", "hc_ffn_"}};
        for (const auto& h : hp) {
            const std::string to = h[0], from = h[1];
            as_is(to + "hc_norm.weight", from + "norm.weight");
            const Tensor& di = src(from + "down_inject.weight");
            if (di.nrows() != LR + HC || di.ne[0] != D)
                throw std::runtime_error("mtp: " + di.name + " is not the down rows (LR) then the inject rows (HC) over D");
            const std::vector<float> v = dequant(di);
            bf16(to + "input_mix_weight_down.weight", part(di, v, 0, LR, 0, D), LR, D);
            bf16(to + "block_inject_weight.weight", part(di, v, LR, LR + HC, 0, D), HC, D);
            const Tensor& u = src(from + "up.weight");
            bf16(to + "input_mix_weight_up.weight", dequant(u), u.nrows(), u.ne[0]);
        }
        as_is("mlp.gate.weight", "ffn_gate_inp.weight");
        as_is("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight");
        q8_of("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight");
        q8_of("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight");
        q8_of("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight");
        q8_of("self_attn.q_proj.weight", "attn_q.weight");
        q8_of("self_attn.k_proj.weight", "attn_k.weight");
        q8_of("self_attn.v_proj.weight", "attn_v.weight");
        q8_of("self_attn.o_proj.weight", "attn_output.weight");
        as_is("self_attn.q_norm.weight", "attn_q_norm.weight");
        as_is("self_attn.k_norm.weight", "attn_k_norm.weight");
        {   // the indexer's query rows, then its key rows
            const Tensor &iq = src("indexer.q_proj.weight"), &ik = src("indexer.k_proj.weight");
            if (iq.ne[0] != ik.ne[0]) throw std::runtime_error("mtp: the indexer's q_proj and k_proj differ in width");
            std::vector<float> v = dequant(iq);
            const std::vector<float> k = dequant(ik);
            v.insert(v.end(), k.begin(), k.end());
            q8("self_attn.indexer.index_qk_proj.weight", v, whole("indexer.q_proj.weight") + whole("indexer.k_proj.weight"), iq.ne[0]);
        }
        as_is("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight");
        as_is("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight");
        // the experts as stored when the MoE kernels read their type. A 16-bit file's (Unsloth's UD-Q8_K_XL keeps the
        // draft layer's in BF16, which no MoE kernel reads) are rounded to Q8_0 like the projections above: a draft
        // layer changes which tokens are tried, never the output
        bool rounded = false;
        auto expert_t = [&](const std::string& n, bool is_down) -> Tensor {
            const Tensor& s = src(n);
            const uint32_t use = is_down && ks_type(s.type) ? ks_type(s.type) : s.type;
            if (is_down ? moe_down_type_ok(use) : moe_gu_type_ok(s.type)) return s;
            if (s.type != T_F16 && s.type != T_BF16 && s.type != T_F32)
                throw std::runtime_error("mtp: " + s.name + " is " + type_name(s.type) +
                                         ": the MoE kernels don't read it, and only F32, F16 and BF16 are rounded to Q8_0 here");
            if (s.ne[0] % 32) throw std::runtime_error("mtp: " + s.name + " is " + std::to_string(s.ne[0]) + " wide, not whole Q8_0 blocks");
            const std::vector<float> v = dequant(s);
            std::vector<uint8_t> o(v.size() / 32 * 34);
            quant_q8_0(v.data(), (int64_t) v.size(), o.data());
            owned.push_back(std::move(o));
            Tensor x = s;
            x.type = T_Q8_0;
            x.data = owned.back().data();
            x.nbytes = owned.back().size();
            rounded = true;
            return x;
        };
        gate = expert_t("ffn_gate_exps.weight", false);
        up = expert_t("ffn_up_exps.weight", false);
        down = expert_t("ffn_down_exps.weight", true);
        if (gate.type != up.type)
            throw std::runtime_error("mtp: the draft layer's gate experts are " + type_name(gate.type) + " and its up experts " +
                                     type_name(up.type) + ": they are read as one matrix");
        etype = gate.type;
        std::fprintf(stderr, "fnx: draft layer from the GGUF (%s), experts %s\n", (b + "*").c_str(),
                     rounded ? "rounded to Q8_0 (the file's type has no MoE kernel)" : "as stored");
    }
#endif
    ~MtpFiles() { if (base) munmap(base, size); }
    MtpFiles(const MtpFiles&) = delete;
    MtpFiles& operator=(const MtpFiles&) = delete;
    const Tensor& operator[](const std::string& n) const {
        const auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("mtp: " + n + " is missing");
        return it->second;
    }
    // experts.bin: per expert codes (gate/up rows interleaved, 640 B each; then 2560 down rows of 160 B), then the
    // fp16 scales (gate/up rows, 40 each; down rows, 10 each). Q2_0: value j of a 64-value block is code j (byte j / 4,
    // bits 2 (j % 4)) minus one, times the scale. Q4_0 keeps 32 values per block: nibble = code + 7 (value i low,
    // i + 16 high), the same scale for both halves of a Q2_0 block.
    void experts(const std::string& path) {
        constexpr int H = N, F = FF, NE = NEXP;
        constexpr size_t ROW_GU = H / 4, ROW_D = F / 4, SC_GU = H / 64, SC_D = F / 64;
        constexpr size_t O_D = 2ull * F * ROW_GU, O_GS = O_D + (size_t) H * ROW_D, O_DS = O_GS + 2ull * F * SC_GU * 2;
        constexpr size_t BLOB = O_DS + (size_t) H * SC_D * 2;
#if !FNX_27B && !FNX_35B
        static_assert(BLOB == 1382400, "Strata's Q2_0 expert blob");
#endif
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path);
        const size_t qrow_gu = (size_t) H / 32 * 18, qrow_d = (size_t) F / 32 * 18;
        gate_b.resize((size_t) NE * F * qrow_gu);
        up_b.resize((size_t) NE * F * qrow_gu);
        down_b.resize((size_t) NE * H * qrow_d);
        etype = T_Q4_0;
        std::vector<uint8_t> blob(BLOB);
        // one row of n values: codes (n / 4 bytes) and n / 64 scales -> n / 32 Q4_0 blocks
        auto row = [](const uint8_t* codes, const uint8_t* scales, int n, uint8_t* out) {
            for (int b = 0; b < n / 64; ++b) {
                uint16_t d;
                std::memcpy(&d, scales + b * 2, 2);
                const uint8_t* c = codes + b * 16;
                auto code = [&](int j) { return (c[j / 4] >> (2 * (j % 4))) & 3; };
                for (int h = 0; h < 2; ++h) {
                    uint8_t* o = out + (size_t) (2 * b + h) * 18;
                    std::memcpy(o, &d, 2);
                    for (int i = 0; i < 16; ++i)
                        o[2 + i] = (uint8_t) ((code(32 * h + i) + 7) | ((code(32 * h + 16 + i) + 7) << 4));
                }
            }
        };
        for (int e = 0; e < NE; ++e) {
            if (std::fread(blob.data(), 1, BLOB, f) != BLOB) {
                std::fclose(f);
                throw std::runtime_error("mtp: experts.bin is truncated");
            }
            for (int r = 0; r < F; ++r) {
                row(&blob[(2 * r) * ROW_GU], &blob[O_GS + (2 * r) * SC_GU * 2], H, &gate_b[((size_t) e * F + r) * qrow_gu]);
                row(&blob[(2 * r + 1) * ROW_GU], &blob[O_GS + (2 * r + 1) * SC_GU * 2], H, &up_b[((size_t) e * F + r) * qrow_gu]);
            }
            for (int r = 0; r < H; ++r)
                row(&blob[O_D + r * ROW_D], &blob[O_DS + r * SC_D * 2], F, &down_b[((size_t) e * H + r) * qrow_d]);
        }
        std::fclose(f);
    }
    // experts-q4_0.bin / experts-q8_0.bin: gate, up, down, each [512][rows] rows of 32-value blocks of `bb` bytes
    void experts_blocks(const std::string& path, uint32_t type, size_t bb) {
        const size_t qrow_gu = (size_t) N / 32 * bb, qrow_d = (size_t) FF / 32 * bb;
        gate_b.resize((size_t) NEXP * FF * qrow_gu);
        up_b.resize((size_t) NEXP * FF * qrow_gu);
        down_b.resize((size_t) NEXP * N * qrow_d);
        etype = type;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + path + " (tools/mtp_experts.py makes it)");
        const bool ok = std::fread(gate_b.data(), 1, gate_b.size(), f) == gate_b.size() &&
                        std::fread(up_b.data(), 1, up_b.size(), f) == up_b.size() &&
                        std::fread(down_b.data(), 1, down_b.size(), f) == down_b.size() && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!ok) throw std::runtime_error("mtp: " + path + " is not " + std::to_string(gate_b.size() * 2 + down_b.size()) + " bytes");
    }
    void views() {
        constexpr int H = N, F = FF;
        auto view = [this](const char* name, std::vector<uint8_t>& v, int64_t cols, int64_t rows) {
            Tensor x;
            x.name = name;
            x.type = etype;
            x.ne[0] = cols;
            x.ne[1] = rows;
            x.ne[2] = NEXP;
            x.n_dims = 3;
            x.data = v.data();
            x.nbytes = v.size();
            return x;
        };
        gate = view("mtp gate", gate_b, H, F);
        up = view("mtp up", up_b, H, F);
        down = view("mtp down", down_b, F, H);
    }
};

void load_mtp_card(const Model& m, const MtpFiles& f, const CardW& c, const std::vector<int>& vocab, MtpCard& mc) {
    ck(cudaSetDevice(c.dev), "cudaSetDevice");
    CardW sink;   // Up counts bytes into a CardW
    sink.dev = c.dev;
    mc.dev = c.dev;
    Up up{sink, nullptr, &mc.allocs};
    auto bf16_of = [&](const Tensor& t) {
        if (t.type != T_BF16) throw std::runtime_error("mtp: " + t.name + " is not bf16");
        return (const uint16_t*) t.data;
    };
    auto q8 = [&](const char* name) { return up.q8split_bf16(bf16_of(f[name]), (size_t) f[name].ne[0] * f[name].ne[1]); };
    std::vector<int> qrows, kvrows, woblocks;
    for (int h = c.q0; h < c.q0 + c.nq; ++h) {
        for (int i = 0; i < 2 * HD; ++i) qrows.push_back(h * 2 * HD + i);
        for (int b = 0; b < HD / 32; ++b) woblocks.push_back(h * HD / 32 + b);
    }
    for (int h = c.kv0; h < c.kv0 + c.nkv; ++h)
        for (int i = 0; i < HD; ++i) kvrows.push_back(h * HD + i);
    // the K/V cache is split by position: every card projects q for every head and k/v for both KV heads
    std::vector<int> qrows_all, kvrows_all;
    for (int i = 0; i < NQH * 2 * HD; ++i) qrows_all.push_back(i);
    for (int i = 0; i < NKVH * HD; ++i) kvrows_all.push_back(i);
    LayerW& w = mc.L;
    const char* hp[2] = {"attn_hyper_connection.", "mlp_hyper_connection."};
    for (int h = 0; h < 2; ++h) {
        const std::string p = hp[h];
        w.hc_norm[h] = up.f32(f[p + "hc_norm.weight"], D);
        w.hc_down[h] = q8((p + "input_mix_weight_down.weight").c_str());
        w.hc_up[h] = q8((p + "input_mix_weight_up.weight").c_str());
        const Tensor& inj = f[p + "block_inject_weight.weight"];
        w.hc_inj[h] = up.put<uint16_t>(bf16_of(inj), inj.nbytes);
    }
    {   // the router's rows, then the shared expert's gate, as f32 (from BF16, or the GGUF's F32)
        const Tensor &r = f["mlp.gate.weight"], &sg = f["mlp.shared_expert_gate.weight"];
        if (r.ne[1] != NEXP || r.ne[0] != N)
            throw std::runtime_error("mtp: mlp.gate.weight is " + std::to_string(r.ne[0]) + " by " + std::to_string(r.ne[1]) +
                                     ", not the " + std::to_string(N) + " by " + std::to_string(NEXP) + " the router reads");
        if (sg.ne[0] != N || sg.ne[1] != 1)
            throw std::runtime_error("mtp: mlp.shared_expert_gate.weight is " + std::to_string(sg.ne[0]) + " by " +
                                     std::to_string(sg.ne[1]) + ", not the " + std::to_string(N) + " by 1 it reads");
        std::vector<float> h((size_t) (NEXP + 1) * N);
        auto floats = [&](const Tensor& t, size_t n, float* o) {
            if (t.type == T_F32) {
                std::memcpy(o, t.data, n * 4);
                return;
            }
            const uint16_t* a = bf16_of(t);
            for (size_t i = 0; i < n; ++i) { const uint32_t u = (uint32_t) a[i] << 16; std::memcpy(&o[i], &u, 4); }
        };
        floats(r, (size_t) NEXP * N, h.data());
        floats(sg, (size_t) N, h.data() + (size_t) NEXP * N);
        w.router = up.put<float>(h.data(), h.size() * 4);
    }
    w.wq = up.dense(up.rows(f["self_attn.q_proj.weight"], qrows_all));
    w.wk = up.dense(up.rows(f["self_attn.k_proj.weight"], kvrows_all));
    w.wv = up.dense(up.rows(f["self_attn.v_proj.weight"], kvrows_all));
    w.wo = up.dense(up.cols(f["self_attn.o_proj.weight"], woblocks));
    w.q_norm = up.f32(f["self_attn.q_norm.weight"], HD);
    w.k_norm = up.f32(f["self_attn.k_norm.weight"], HD);
    const Tensor& iqk = f["self_attn.indexer.index_qk_proj.weight"];
    if (iqk.ne[1] != (QSA_HEADS + 1) * QSA_KEY || iqk.ne[0] != N)
        throw std::runtime_error("mtp: " + iqk.name + " is " + std::to_string(iqk.ne[0]) + " by " + std::to_string(iqk.ne[1]) + ", not the " +
                                 std::to_string(N) + " by " + std::to_string((QSA_HEADS + 1) * QSA_KEY) + " (queries then key) it reads");
    w.idx_qk = up.dense(up.rows(iqk, range(0, (QSA_HEADS + 1) * QSA_KEY)));
    w.idx_qn = up.f32(f["self_attn.indexer.q_layernorm.weight"], QSA_KEY);
    w.idx_kn = up.f32(f["self_attn.indexer.k_layernorm.weight"], QSA_KEY);
    w.gu_e = up.expert_rows2(f.gate, f.up, c.ff0, c.ff1, w.gu_e_stride);
    w.down_e = up.expert_cols(f.down, c.ff0 / 32, c.ff1 / 32, w.down_e_stride);
    w.sh_gu = up.dense(up.rows2(f["mlp.shared_expert.gate_proj.weight"], range(c.ff0, c.ff1), f["mlp.shared_expert.up_proj.weight"],
                                range(c.ff0, c.ff1)));
    w.sh_down = up.dense(up.cols(f["mlp.shared_expert.down_proj.weight"], range(c.ff0 / 32, c.ff1 / 32)));
    mc.fc_emb = up.dense(up.rows(f["fc_embedding.weight"], range(0, N)));
    mc.fc_hid = up.dense(up.rows(f["fc_hidden.weight"], range(0, N)));
    mc.norm_emb = up.f32(f["pre_fc_norm_embedding.weight"], N);
    mc.norm_hid = up.f32(f["pre_fc_norm_hidden.weight"], D);
    mc.mix_norm = up.f32(f["hyper_connection_mixer.hc_norm.weight"], D);
    mc.mix_down = q8("hyper_connection_mixer.input_mix_weight_down.weight");
    mc.mix_up = q8("hyper_connection_mixer.input_mix_weight_up.weight");
    std::vector<int> rows(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1);
#if FNX_35B
    {   // the draft head reads Q8_0: the GGUF's output rows (Q6_K) requantized, the draft's own rows only
        const Tensor& o = *m.g.find("output.weight");
        if (o.ne[0] % 32) throw std::runtime_error("mtp: output.weight rows are not whole Q8_0 blocks");
        std::vector<uint8_t> q(rows.size() * (size_t) (o.ne[0] / 32 * 34));
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] < 0 || rows[i] >= o.ne[1]) throw std::runtime_error("mtp: draft token " + std::to_string(rows[i]) + " is past output.weight");
            Tensor r = o;
            r.ne[1] = 1;
            r.data = o.data + (size_t) rows[i] * o.row_bytes();
            r.nbytes = o.row_bytes();
            const std::vector<float> v = dequant(r);
            quant_q8_0(v.data(), o.ne[0], &q[i * (size_t) (o.ne[0] / 32 * 34)]);
        }
        Tensor h;
        h.name = "output.weight (the draft's rows, Q8_0)";
        h.type = T_Q8_0;
        h.ne[0] = o.ne[0];
        h.ne[1] = (int64_t) rows.size();
        h.n_dims = 2;
        h.data = q.data();
        h.nbytes = q.size();
        mc.head = up.dense(up.rows(h, range(0, (int) rows.size())));
    }
#else
    mc.head = up.dense(up.rows(*m.g.find("output.weight"), rows));
#endif
    for (const DW* d : {&mc.head, &w.wq, &w.wk, &w.wv, &w.wo, &w.idx_qk, &w.sh_gu, &w.sh_down, &mc.fc_emb, &mc.fc_hid})
        if (!d->s.q) throw std::runtime_error("mtp: a projection is not Q8_0");
}

}  // namespace

#if FNX_27B
// the 27B's draft head: this card's rows of output.weight for its share of the draft vocabulary (the layer itself came
// with the model). dir names where the layer comes from, so a Flash-Next runtime directory in a 27B config fails here
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
    if (dir != "nextn") throw std::runtime_error("mtp: the 27B's draft layer is the GGUF's own: its directory is \"nextn\", not \"" + dir + "\"");
    if (vocab_file.empty()) throw std::runtime_error("mtp: the 27B needs a draft vocabulary file");
    {
        std::FILE* f = std::fopen(vocab_file.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vocab_file);
        struct stat stb{};
        if (fstat(fileno(f), &stb) != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vocab_file + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vocab_file + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vocab_file + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vocab_file + " holds a token outside the vocabulary");
    }
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
        th.emplace_back([&, c] {
            try {
                MtpCard& mc = cards[c];
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                CardW sink;   // Up counts bytes into a CardW
                sink.dev = mc.dev = m.cards[c].dev;
                Up up{sink, nullptr, &mc.allocs};
                mc.head = up.dense(up.rows(*m.g.find("output.weight"), std::vector<int>(vocab.begin() + mc.dv0, vocab.begin() + mc.dv1)));
                if (!mc.head.s.q) throw std::runtime_error("mtp: output.weight is not Q8_0");
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    }
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#else
Mtp::Mtp(const Model& m, const std::string& dir, const std::string& vocab_file) {
#if FNX_35B
    if (dir != "nextn") throw std::runtime_error("mtp: the 35B's draft layer is the GGUF's own: its directory is \"nextn\", not \"" + dir + "\"");
    if (vocab_file.empty()) throw std::runtime_error("mtp: the 35B needs a draft vocabulary file");
#endif
    {
        const std::string vf = vocab_file.empty() ? dir + "/draft_vocab.bin" : vocab_file;
        std::FILE* f = std::fopen(vf.c_str(), "rb");
        if (!f) throw std::runtime_error("mtp: cannot open " + vf);
        struct stat stb{};
        if (fstat(fileno(f), &stb) != 0 || stb.st_size % 4 != 0) {
            std::fclose(f);
            throw std::runtime_error("mtp: " + vf + " is not whole int32 token ids (" + std::to_string((long long) stb.st_size) + " bytes)");
        }
        int32_t id;
        while (std::fread(&id, 4, 1, f) == 1) vocab.push_back(id);
        const bool io_bad = std::ferror(f) != 0;
        std::fclose(f);
        if (io_bad || vocab.size() * 4 != (size_t) stb.st_size)
            throw std::runtime_error("mtp: " + vf + " stopped at " + std::to_string(vocab.size() * 4) +
                                     " of its " + std::to_string((long long) stb.st_size) + " bytes");
        if (vocab.empty()) throw std::runtime_error("mtp: " + vf + " is empty");
        for (int id2 : vocab)
            if (id2 < 0 || id2 >= m.vocab) throw std::runtime_error("mtp: " + vf + " holds a token outside the vocabulary");
    }
#if FNX_35B
    const MtpFiles files(m.g);
#else
    const MtpFiles files(dir);
#endif
    cards.resize(NCARD);
    const int step = ((int) vocab.size() + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dv0 = std::min((int) vocab.size(), c * step);
        cards[c].dv1 = std::min((int) vocab.size(), (c + 1) * step);
    }
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try { load_mtp_card(m, files, m.cards[c], vocab, cards[c]); } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    for (int c = 0; c < NCARD; ++c)
        if (!errs[c].empty()) {
            free_mtp_cards(cards);   // no destructor runs for a constructor that throws
            throw std::runtime_error("mtp card " + std::to_string(c) + ": " + errs[c]);
        }
}
#endif

Mtp::~Mtp() { free_mtp_cards(cards); }

#if !FNX_27B
// A 16-bit GGUF's dense matrices (the hc reads', the mixers' projections, the shared expert, the output head) are held
// as F16, which the decode gemv and cuBLAS read (a V100 has no BF16 arithmetic). F16 holds a BF16 value exactly unless
// it is past 65504, refused here, or under 2^-14, F16's least normal value, rounded to F16's subnormals and counted.
// An F32 matrix there is refused: the engine has no 32-bit path for them. Checked over the file before any card loads,
// with one line of what it found.
// Each dense matrix's type is checked there too, against what both of its readers take: prefill reads the layers'
// matrices as the Q8_0 split or f16 only (pf_dense_xh), so a K-quant there would load, decode, and fail on the first
// long prompt; prefill never reads the output head, decode does (dense(): the split, f16, or mmvq's types), and the
// draft head built from it takes a narrower set, checked as the Mtp is built at start (dequant, "a projection is not
// Q8_0"); the PLE projections as the split, f16 or bf16 (ple_dense, pf_dense_bf16), both the same type
static void plan_16bit(const Gguf& g) {
    static const char* const roles[] = {"hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_down_inject.weight", "hc_ffn_down.weight",
                                        "hc_ffn_up.weight", "hc_ffn_down_inject.weight", "attn_qkv_gate.weight", "attn_qkv.weight",
                                        "attn_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                        "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
    auto dense_role = [&](const std::string& name) {
        if (name == "output.weight" || name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;
        if (name.rfind("blk.", 0) != 0) return false;
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos || std::atoi(name.c_str() + 4) >= NL) return false;   // the draft layer: MtpFiles
        for (const char* r : roles)
            if (name.compare(dot + 1, std::string::npos, r) == 0) return true;
        return false;
    };
    auto is_ple = [](const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return false;
        const size_t dot = name.find('.', 4);
        return dot != std::string::npos &&
               (name.compare(dot + 1, std::string::npos, "ple_key.weight") == 0 || name.compare(dot + 1, std::string::npos, "ple_value.weight") == 0);
    };
    // a 16-bit tensor's values: an inf or NaN refuses the file
    auto finite16 = [](const std::string& name, const Tensor& t) {
        const uint16_t* v = reinterpret_cast<const uint16_t*>(t.data);
        const uint16_t exp = t.type == T_F16 ? 0x7c00u : 0x7f80u;
        for (size_t i = 0; i < t.nbytes / 2; ++i)
            if ((v[i] & exp) == exp) throw std::runtime_error("fnx: " + name + " holds an inf or NaN");
    };
    // the layers' indexer projections and the separate hc inject rows are held as bf16 (Up::bf16): F32, Q8_0 or BF16
    auto is_bf16_held = [](const std::string& name) {
        if (name.rfind("blk.", 0) != 0 || std::atoi(name.c_str() + 4) >= NL) return false;
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos) return false;
        for (const char* r : {"indexer.q_proj.weight", "indexer.k_proj.weight", "hc_attn_inject.weight", "hc_ffn_inject.weight"})
            if (name.compare(dot + 1, std::string::npos, r) == 0) return true;
        return false;
    };
    uint32_t ple_type = UINT32_MAX;
    std::string ple_first;
    for (const auto& [name, t] : g.tensors()) {
        if (is_bf16_held(name) && t.type != T_F32 && t.type != T_Q8_0 && t.type != T_BF16)
            throw std::runtime_error("fnx: " + name + " is " + type_name(t.type) + ": it is held as bf16, from F32, Q8_0 or BF16");
        if (!is_ple(name)) continue;
        if (t.type != T_Q8_0 && t.type != T_F16 && t.type != T_BF16)
            throw std::runtime_error("fnx: " + name + " is " + type_name(t.type) +
                                     ": the PLE projections are read as Q8_0 or 16-bit (F16, BF16), both the same type");
        if (ple_type == UINT32_MAX) ple_type = t.type, ple_first = name;
        else if (t.type != ple_type)
            throw std::runtime_error("fnx: " + ple_first + " is " + type_name(ple_type) + " and " + name + " " + type_name(t.type) +
                                     ": the PLE projections are read as one type");
        if (t.type != T_Q8_0) finite16(name, t);
    }
    size_t n_f16 = 0, n_bf16 = 0, rounded = 0;
    float worst = 0.f;
    for (const auto& [name, t] : g.tensors()) {
        if (!dense_role(name)) continue;
        if (name == "output.weight") {
            if (t.type != T_Q8_0 && t.type != T_F16 && t.type != T_BF16 && t.type != T_Q4_K && t.type != T_Q5_K && t.type != T_Q5_1 &&
                t.type != T_Q6_K)
                throw std::runtime_error("fnx: output.weight is " + type_name(t.type) +
                                         ": the output head is read as Q8_0, 16-bit (F16, BF16), Q4_K, Q5_K, Q5_1 or Q6_K");
        } else if (t.type != T_Q8_0 && t.type != T_F16 && t.type != T_BF16) {
            throw std::runtime_error("fnx: " + name + " is " + type_name(t.type) +
                                     ": the layers' dense matrices are read as Q8_0 or 16-bit (F16, BF16), the types prompt reading "
                                     "takes as well as decode");
        }
        if (t.type != T_F16 && t.type != T_BF16) continue;
        const uint16_t* v = reinterpret_cast<const uint16_t*>(t.data);
        if (t.type == T_F16) {
            ++n_f16;
            finite16(name, t);
            continue;
        }
        ++n_bf16;
        for (size_t i = 0; i < t.nbytes / 2; ++i) {
            const uint32_t u = (uint32_t) v[i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            if (!std::isfinite(f)) throw std::runtime_error("fnx: " + name + " holds an inf or NaN");
            const uint16_t h = f32_to_f16(f);
            if ((h & 0x7c00u) == 0x7c00u)
                throw std::runtime_error("fnx: " + name + " holds " + std::to_string(f) +
                                         ", past F16's range: its BF16 values can't be held as F16, which the engine reads");
            const float back = f16_to_f32(h);
            if (back != f) {
                ++rounded;
                worst = std::max(worst, std::fabs(back - f));
            }
        }
    }
    if (n_f16 + n_bf16)
        std::fprintf(stderr, "fnx: dense matrices: %zu F16, %zu BF16 held as F16 (%zu values under F16's normal range rounded, by %.3g at most)\n",
                     n_f16, n_bf16, rounded, (double) worst);
}
#endif

Model::Model(const std::string& path, Load how, Store* store, const std::string* image) : g(path) {
    // the cards first: reading the embeddings into RAM below takes seconds on a cold cache
    {
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        // a build for another count than the cards it is given is a config or build mistake (a 2-card binary on
        // prod's three would serve, slower): CUDA_VISIBLE_DEVICES (the config's "gpu") must name exactly NCARD
        if (ndev != NCARD)
            throw std::runtime_error("fnx: built for " + std::to_string(NCARD) + " cards (FNX_NCARD), " + std::to_string(ndev) +
                                     " visible: set CUDA_VISIBLE_DEVICES (a config's \"gpu\") to " + std::to_string(NCARD) +
                                     " of them, or build for " + std::to_string(ndev) + " (make FNX_NCARD=" + std::to_string(ndev) + ")");
        check_cards();
    }
#if FNX_27B
    const std::string p = "qwen35.";
    // block_count holds the draft (nextn) layer too
    if (g.i(p + "block_count") != NL + g.i(p + "nextn_predict_layers") || g.i(p + "nextn_predict_layers") != 1 ||
        g.i(p + "embedding_length") != N || g.i(p + "feed_forward_length") != FFD || g.i(p + "ssm.group_count") != NKH ||
        g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "full_attention_interval") != 4 ||
        g.i(p + "attention.key_length") != HD || g.i(p + "attention.value_length") != HD || g.i(p + "ssm.state_size") != HS ||
        g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.conv_kernel") != 4 || g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error("27b: this GGUF's geometry is not Qwen3.8-27B's");
#else
    const std::string p = "qwen4exp.";
#if FNX_35B
    // the draft layer is the GGUF's blk.NL (block_count counts it); the layer pattern, the PLE layer and the widths the
    // constants hold, read where the GGUF names them
    const char* model_name = "Qwen4-35B-A3B's";
    const int64_t blocks = NL + 1;
    if (g.i(p + "nextn_predict_layers") != 1 || g.i(p + "full_attention_interval") != 4 ||
        g.i(p + "embedding_length_per_layer_input") != PLE_DIM || g.i(p + "expert_shared_feed_forward_length") != FF_SH ||
        g.i(p + "ssm.inner_size") != NVH * HS || g.i(p + "ssm.state_size") != HS || g.i(p + "attention.key_length") != HD)
        throw std::runtime_error("fnx: this GGUF's geometry is not Qwen4-35B-A3B's (the draft layer, layer pattern or widths)");
    {
        const std::vector<int64_t> pl = g.ia(p + "ple.layers");
        if (pl.size() != 1 || pl[0] != PLE_LAYER) throw std::runtime_error("fnx: this GGUF's PLE layer is not layer " + std::to_string(PLE_LAYER));
    }
#else
    const char* model_name = "Flash-Next's";
    const int64_t blocks = NL;
#endif
    if (g.i(p + "block_count") != blocks || g.i(p + "embedding_length") != N || g.i(p + "expert_count") != NEXP ||
        g.i(p + "ssm.group_count") != NKH || g.i(p + "ssm.time_step_rank") != NVH || g.i(p + "attention.head_count") != NQH ||
        g.i(p + "attention.head_count_kv") != NKVH || g.i(p + "hyper_connection.count") != HC ||
        g.i(p + "hyper_connection.low_rank") != LR || g.i(p + "expert_feed_forward_length") != FF ||
        g.i(p + "attention.indexer.head_count") != QSA_HEADS || g.i(p + "attention.indexer.key_length") != QSA_KEY ||
        g.i(p + "attention.indexer.top_k") != QSA_TOP_K || g.i(p + "expert_used_count") != TOPK ||
        g.i(p + "rope.dimension_count") != NROT)
        throw std::runtime_error(std::string("fnx: this GGUF's geometry is not ") + model_name);
    // the shared expert is split by the routed experts' ff ranges (CardW ff0, ff1)
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (g.t(b + "ffn_gate_shexp.weight").ne[1] != FF || g.t(b + "ffn_up_shexp.weight").ne[1] != FF || g.t(b + "ffn_down_shexp.weight").ne[0] != FF)
            throw std::runtime_error("fnx: layer " + std::to_string(l) + "'s shared expert is not " + std::to_string(FF) + " wide");
    }
#endif
    eps = (float) g.f(p + "attention.layer_norm_rms_epsilon");
    rope_base = (float) g.f(p + "rope.freq_base");
    // the trained length bounds the context (Engine refuses past it, or past it x FNX_ROPE_SCALE), so a model must name it
    {
        const int64_t n = g.i(p + "context_length");
        if (n <= 0 || n > INT32_MAX) throw std::runtime_error("fnx: " + p + "context_length " + std::to_string(n) + " is not a context length");
        ctx_train = (int) n;
    }
    // the model's own rotary scaling, which Engine runs by default (choose_rope); what sFNX cannot follow throws here
    {
        const ModelRope mr = model_rope(g, p);
        yarn_factor = mr.yarn_factor;
        yarn_orig = mr.yarn_orig;
    }
    tok_embd = &g.t("token_embd.weight");
#if FNX_27B
    if (tok_embd->type != T_Q8_0) throw std::runtime_error("27b: token_embd.weight is not Q8_0 (the host's embedding reads Q8_0)");
    for (const char* v : {"FNX_NGRAM", "FNX_NGRAM_CACHE_MIB", "FNX_NGRAM_THREADS"})
        if (std::getenv(v)) throw std::runtime_error(std::string("27b: ") + v + " is set, and the 27B has no PLE table");
    vocab = (int) tok_embd->ne[1];
    if (g.t("output.weight").ne[1] != vocab || g.t("output.weight").ne[0] != N)
        throw std::runtime_error("27b: output.weight is not [" + std::to_string(N) + "][" + std::to_string(vocab) + "] (token_embd's vocabulary)");
    {   // the host gathers its rows every window: a row read from the disk costs milliseconds, so keep it in RAM
        const auto t0 = std::chrono::steady_clock::now();
        lock_in_ram(*tok_embd);
        std::fprintf(stderr, "27b: %s (%.1f GB) locked in RAM in %.1f s\n", tok_embd->name.c_str(), tok_embd->nbytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
#else
    ple_table = &g.t("per_layer_token_embd.weight");
    if (tok_embd->type != T_Q8_0 && tok_embd->type != T_IQ4_NL)
        throw std::runtime_error("fnx: token_embd.weight is neither Q8_0 nor IQ4_NL (the host's embedding reads those)");
    if (ple_table->type != T_IQ4_NL && ple_table->type != T_Q8_0)
        throw std::runtime_error("fnx: per_layer_token_embd.weight is neither IQ4_NL nor Q8_0 (the host's PLE rows read those)");
    vocab = (int) tok_embd->ne[1];
    // the host gathers rows of these two every window: a row faulted in from the disk through the mapping costs
    // milliseconds, so they are locked in RAM; FNX_NGRAM=disk leaves the table on the disk and reads its rows (PleRows)
    {
        const PleRows::Mode mode = PleRows::mode_from_env();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<const Tensor*> lock{tok_embd};
        if (mode == PleRows::Mode::RAM) lock.push_back(ple_table);
        size_t bytes = 0;
        std::string names;
        for (const Tensor* t : lock) {
            lock_in_ram(*t);
            bytes += t->nbytes;
            names += (names.empty() ? "" : " and ") + t->name;
        }
        std::fprintf(stderr, "fnx: %s (%.1f GB) locked in RAM in %.1f s\n", names.c_str(), bytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        // the lab's holder runs no engine: no read pool, no cache, no probe of the disk (each worker makes its own)
        if (how != Load::HOLD) {
            ple_rows = std::make_unique<PleRows>(g, *ple_table, mode);
            std::fprintf(stderr, "fnx: %s\n", ple_rows->describe().c_str());
            if (mode == PleRows::Mode::DISK) std::fprintf(stderr, "fnx: n-gram table: its disk, %s\n", ple_rows->probe(2048).c_str());
        }
    }
    for (int64_t v : g.ia(p + "ple.layer_multipliers")) ple.mult.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_offsets")) ple.off.push_back((uint64_t) v);
    for (int64_t v : g.ia(p + "ple.head_vocab_sizes")) ple.vocab.push_back((uint64_t) v);
    // the gather reads ple.mult[0..PLE_ORDERS) and a head h at mixed % ple.vocab[h] + ple.off[h]: the arrays must be that
    // long and every head's range must stay inside the table, or the gather reads rows (or zero-modulo) the metadata invented
    if (ple.mult.size() != PLE_ORDERS || ple.off.size() != PLE_HEADS || ple.vocab.size() != PLE_HEADS)
        throw std::runtime_error("fnx: the PLE metadata holds " + std::to_string(ple.mult.size()) + " multipliers and " +
                                 std::to_string(ple.off.size()) + " offsets and " + std::to_string(ple.vocab.size()) +
                                 " vocab sizes, want " + std::to_string(PLE_ORDERS) + " and " + std::to_string(PLE_HEADS) + " and " +
                                 std::to_string(PLE_HEADS));
    {
        // a zero multiplier drops its n-gram from the hash silently: the gather still runs, on fewer orders than the model trained with
        for (int j = 0; j < PLE_ORDERS; ++j)
            if (!ple.mult[j]) throw std::runtime_error("fnx: PLE multiplier " + std::to_string(j) + " is 0, which drops that n-gram from the hash");
        static_assert(PLE_HEADS * PLE_DIM == N, "the gather tiles PLE_HEADS rows of PLE_DIM into one embedding row");
        if (ple_table->ne[0] != PLE_DIM)
            throw std::runtime_error("fnx: " + ple_table->name + " is " + std::to_string(ple_table->ne[0]) + " a row, not the " +
                                     std::to_string(PLE_DIM) + " the gather tiles into the embedding");
        const uint64_t rows = (uint64_t) ple_table->ne[1];   // the gather reads rows of per_layer_token_embd, not the layer's key table
        for (int h = 0; h < PLE_HEADS; ++h) {
            // head h gathers rows [off, off+vocab): bound each side on its own so a negative offset (which wraps huge)
            // trips the check instead of slipping past a summed top
            if (!ple.vocab[h]) throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " has an empty vocabulary");
            if (ple.off[h] >= rows || ple.vocab[h] > rows - ple.off[h])
                throw std::runtime_error("fnx: PLE head " + std::to_string(h) + " gathers from row " + std::to_string((int64_t) ple.off[h]) +
                                         " for " + std::to_string(ple.vocab[h]) + ", past " + ple_table->name + "'s " + std::to_string(rows));
        }
    }
    ple.eos = g.i(p + "ple.eos_token_id");
    ple_image = g.i(p + "ple.image_token_id");
#endif
    cards.resize(NCARD);
    // key heads per card (their q and k), value heads (numbered s * NKH + k, listed ascending: the order the card's
    // slices are laid out in) and FF slices, by card_split.hpp's rule
    int kparts[NCARD][2], ffparts[NCARD][2];
    std::vector<std::vector<int>> vparts(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        kparts[c][0] = khead_first(NCARD, c);
        kparts[c][1] = khead_count(NCARD, c);
        ffparts[c][0] = ff_lo(NCARD, c);
        ffparts[c][1] = ff_hi(NCARD, c);
    }
    for (int v = 0; v < NVH; ++v) vparts[(size_t) vhead_card(NCARD, v)].push_back(v);
    for (int c = 0; c < NCARD; ++c) {
        const std::string slice = "card " + std::to_string(c) + "'s FF slice [" + std::to_string(ffparts[c][0]) + ", " +
                                  std::to_string(ffparts[c][1]) + ")";
        if (ffparts[c][0] % 32 || ffparts[c][1] % 32) throw std::runtime_error("fnx: " + slice + " is not whole 32-value blocks");
        if (ffparts[c][1] - ffparts[c][0] > FF_CARD_MAX)
            throw std::runtime_error("fnx: " + slice + " is wider than FF_CARD_MAX (" + std::to_string(FF_CARD_MAX) + ")");
        if (ffparts[c][0] != (c ? ffparts[c - 1][1] : 0)) throw std::runtime_error("fnx: " + slice + " does not start where the last ended");
    }
    if (ffparts[NCARD - 1][1] != FF) throw std::runtime_error("fnx: the cards' FF slices do not cover the FF width");
    {   // every value head on exactly one card, beside its key head (value head v belongs to key head v % NKH)
        std::vector<int> seen(NVH, 0);
        for (int c = 0; c < NCARD; ++c)
            for (const int v : vparts[(size_t) c]) {
                if (v < 0 || v >= NVH) throw std::runtime_error("fnx: card " + std::to_string(c) + " lists value head " + std::to_string(v));
                ++seen[(size_t) v];
                const int k = v % NKH;
                if (k < kparts[c][0] || k >= kparts[c][0] + kparts[c][1])
                    throw std::runtime_error("fnx: card " + std::to_string(c) + " has value head " + std::to_string(v) + " without its key head " +
                                             std::to_string(k));
            }
        for (int v = 0; v < NVH; ++v)
            if (seen[(size_t) v] != 1)
                throw std::runtime_error("fnx: value head " + std::to_string(v) + " is on " + std::to_string(seen[(size_t) v]) + " cards");
    }
    const int vstep = (vocab + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        CardW& cw = cards[c];
        cw.dev = c;
        cw.k0 = kparts[c][0];
        cw.nk = kparts[c][1];
        cw.vheads = vparts[c];
        cw.q0 = qhead_lo(NCARD, c);
        cw.nq = qhead_hi(NCARD, c) - qhead_lo(NCARD, c);
        cw.kv0 = cw.q0 / (NQH / NKVH);
        cw.nkv = (cw.q0 + cw.nq - 1) / (NQH / NKVH) - cw.kv0 + 1;
        cw.ff0 = ffparts[c][0];
        cw.ff1 = ffparts[c][1];
        cw.v0 = c * vstep;
        cw.v1 = std::min(vocab, (c + 1) * vstep);
    }
#if FNX_27B
    for (int c = 0; c < NCARD; ++c) cards[c].fd0 = ffd_lo(NCARD, c), cards[c].fd1 = ffd_lo(NCARD, c + 1);
    if (cards[NCARD - 1].fd1 != FFD) throw std::runtime_error("27b: the cards' dense FF slices do not cover its width");
    {   // the image-pad token, whose runs in a prompt are a picture's cells (tools/sfnx.cpp, GENI)
        const std::vector<std::string>& toks = g.tokens();
        const auto it = std::find(toks.begin(), toks.end(), "<|image_pad|>");
        if (it == toks.end()) throw std::runtime_error("27b: the tokenizer has no <|image_pad|> token");
        ple_image = it - toks.begin();
        // the ids the engine process stops and starts turns on (tools/sfnx.cpp's EOS and 248045, front/src/profile.rs's
        // eos_ids), which are Flash-Next's tokenizer's: a GGUF tokenized otherwise would run past its turns' ends
        for (const auto& [id, want] : {std::pair{248044, "<|endoftext|>"}, std::pair{248045, "<|im_start|>"}, std::pair{248046, "<|im_end|>"}})
            if ((size_t) id >= toks.size() || toks[(size_t) id] != want)
                throw std::runtime_error("27b: token " + std::to_string(id) + " is '" + ((size_t) id < toks.size() ? toks[(size_t) id] : "") +
                                         "', the engine stops on it as " + want);
    }
    if (how != Load::PLAIN) throw std::runtime_error("27b: plain loads only (the lab's holder does not hold the 27B)");
#endif
    if (how == Load::ATTACH) {   // a lab worker: the holder's weights are mapped already; take its tables, place the experts
        if (!image) throw std::runtime_error("fnx: attaching needs the holder's image");
        if (!store) throw std::runtime_error("fnx: attaching needs the store the holder's memory is mapped in");
        restore(*image, *store);
        place_experts();
        return;
    }
    if (how == Load::HOLD && !store) throw std::runtime_error("fnx: holding needs a store");
#if !FNX_27B
    plan_16bit(g);
    if (how == Load::PLAIN) choose_residency();   // the holder leaves that to its workers: every expert to a host copy
#endif
    const auto t0 = std::chrono::steady_clock::now();
    Stager st(g, stage_groups(g), NCARD);
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                load_card(st, cards[c], resident, arena ? &score : nullptr, how == Load::HOLD ? store : nullptr,
                          how == Load::HOLD || !resident.empty());
            } catch (const std::exception& e) {
                errs[c] = e.what();
                st.abort("card " + std::to_string(c) + " failed");   // the other cards wait on groups no one gives back
            }
        });
    for (auto& t : th) t.join();
    throw_card_errors(errs);
    // the disk rate only when the disk gave nearly all of it (tools/lab.sh estimates its next cold loads from it)
    const double disk = st.disk_bytes() / 1e9, cache = st.cache_bytes() / 1e9;
    char rate[64] = "";
    if (cache < 0.05 * (disk + cache)) std::snprintf(rate, sizeof rate, " at %.2f GB/s", disk / st.read_seconds());
    std::fprintf(stderr, "fnx: weights read in %.1f s of reading (%.1f GB from the disk%s, %.1f GB from the page cache), placed in %.1f s\n",
                 st.read_seconds(), disk, rate, cache, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void Model::choose_residency() {
    resident.clear();
    score.clear();
    // prod's settings are the defaults: the arena, the coldest 3 GiB of experts in RAM, ranked by
    // data/expert-routes.bin (expert use tallied over an agentic code-review panel).
    // FNX_ARENA=0 and FNX_EXPERT_RAM_GIB=off together: every expert in VRAM, no expert cache
    const char* ram_s = std::getenv("FNX_EXPERT_RAM_GIB");
    const char* arena_s = std::getenv("FNX_ARENA");
    if (arena_s && std::strcmp(arena_s, "0") && std::strcmp(arena_s, "1"))
        throw std::runtime_error(std::string("fnx: FNX_ARENA: 0 or 1, not '") + arena_s + "'");
    arena = !arena_s || !std::strcmp(arena_s, "1");
    const bool cache = !(ram_s && !std::strcmp(ram_s, "off"));
#if FNX_35B
    // the 35B's experts fit in three cards' VRAM with room to spare (~11 GiB a card at Q8_0, ~7 at UD-Q4_K_XL): none in RAM
    // unless asked
    double ram_gib = 0.0;
    const char* prof_name = "/data/expert-routes-35b.bin";
#else
    double ram_gib = 3.0;
    const char* prof_name = "/data/expert-routes.bin";
#endif
    if (ram_s && cache) {
        char* end = nullptr;
        ram_gib = std::strtod(ram_s, &end);
        if (end == ram_s || *end || ram_gib < 0)
            throw std::runtime_error(std::string("fnx: FNX_EXPERT_RAM_GIB: GiB (0 or more) or off, not '") + ram_s + "'");
    }
    if (arena && !cache) throw std::runtime_error("fnx: FNX_EXPERT_RAM_GIB=off needs FNX_ARENA=0 (the arena lends the cache's slots)");
    if (cache) {
        const double want = ram_gib * (double) (1ull << 30);
        const char* prof_s = std::getenv("FNX_EXPERT_PROFILE");
        const std::string prof_d = std::string(FNX_DIR) + prof_name;
        const char* prof = prof_s ? prof_s : prof_d.c_str();
        std::vector<unsigned> cnt((size_t) 2 * NL * NEXP);
        {
            std::FILE* f = std::fopen(prof, "rb");
            if (!f || std::fread(cnt.data(), sizeof(unsigned), cnt.size(), f) != cnt.size() || std::fgetc(f) != EOF)
                throw std::runtime_error(std::string("fnx: FNX_EXPERT_PROFILE ") + prof + ": not " + std::to_string(cnt.size()) + " tallies");
            std::fclose(f);
        }
        // decode and prompt picks weighted equally (each kind's share of its total), per byte; the coldest go to RAM
        double td = 0, tp = 0;
        for (int i = 0; i < NL * NEXP; ++i) { td += cnt[(size_t) i]; tp += cnt[(size_t) (NL * NEXP + i)]; }
        std::vector<double> bytes(NL);
        score.assign((size_t) NL * NEXP, 0.0);
        for (int l = 0; l < NL; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            bytes[(size_t) l] = (double) (g.t(b + "ffn_gate_exps.weight").nbytes + g.t(b + "ffn_up_exps.weight").nbytes +
                                          g.t(b + "ffn_down_exps.weight").nbytes) / NEXP;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                score[i] = (cnt[i] / std::max(1.0, td) + cnt[(size_t) NL * NEXP + i] / std::max(1.0, tp)) / bytes[(size_t) l];
            }
        }
        std::vector<int> order((size_t) NL * NEXP);
        for (int i = 0; i < NL * NEXP; ++i) order[(size_t) i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] < score[(size_t) b]; });
        resident.assign(NL, std::vector<char>(NEXP, 1));
        double moved = 0;
        int n = 0, extra = 0;
        for (int i : order) {
            if (moved >= want && extra++ >= ram_extra) break;
            resident[(size_t) (i / NEXP)][(size_t) (i % NEXP)] = 0;
            moved += bytes[(size_t) (i / NEXP)];
            ++n;
        }
        std::fprintf(stderr, "fnx: %d of %d routed experts (%.1f GiB) in RAM, ranked by %s%s\n", n, NL * NEXP, moved / (1ull << 30), prof,
                     ram_extra ? (" (" + std::to_string(ram_extra) + " of them because VRAM was short)").c_str() : "");
    }
}

namespace {
template <typename F>
void each_card(std::vector<CardW>& cards, F f) {
    std::vector<std::thread> th;
    std::vector<std::string> errs(NCARD);
    for (int c = 0; c < NCARD; ++c)
        th.emplace_back([&, c] {
            try {
                ck(cudaSetDevice(cards[c].dev), "cudaSetDevice");
                f(cards[c]);
            } catch (const std::exception& e) { errs[c] = e.what(); }
        });
    for (auto& t : th) t.join();
    throw_card_errors(errs);
}
}  // namespace

void Model::place_experts() {
    choose_residency();
    each_card(cards, [&](CardW& c) {
        if (c.ec_host_gu.size() != (size_t) NL * NEXP) throw std::runtime_error("fnx: placing experts needs their host copies");
        const size_t before = c.bytes;
        Up up{c, nullptr, &c.expert_mem};
        if (resident.empty()) {   // every expert in VRAM: each layer's host copy is one block
            for (int l = 0; l < NL; ++l) {
                LayerW& L = c.L[(size_t) l];
                L.gu_e.p = up.put<uint8_t>(c.ec_host_gu[(size_t) l * NEXP], (size_t) NEXP * L.gu_e_stride);
                L.down_e.p = up.put<uint8_t>(c.ec_host_dn[(size_t) l * NEXP], (size_t) NEXP * L.down_e_stride);
            }
        } else {
            const std::vector<const char*> hgu = c.ec_host_gu, hdn = c.ec_host_dn;
            up.expert_cache(resident, hgu, hdn, arena ? &score : nullptr);
        }
        c.expert_bytes = c.bytes - before;
    });
}

void Model::free_experts() {
    each_card(cards, [&](CardW& c) {
        for (void* p : c.expert_mem) ck(cudaFree(p), "free experts");
        c.expert_mem.clear();
        c.bytes -= c.expert_bytes;
        c.expert_bytes = 0;
        c.ec = ExpertCache{};
        c.ec_owner0.clear();
        c.ec_slot0.clear();
        for (LayerW& L : c.L) {
            L.gu_e.p = L.down_e.p = nullptr;
            L.gu_e.ep = L.down_e.ep = nullptr;
        }
    });
}

// ---------------------------------------------------------------- the holder's tables for a worker
// Per card what load_card stored (the geometry the constructor sets again): its pointers, the layers, the experts'
// host copies. card_fields lists them once for both directions; a field added to CardW without it fails the size check.
namespace {
static_assert(std::is_trivially_copyable<LayerW>::value && std::is_trivially_copyable<DW>::value, "layers copied as bytes");
struct Img {
    std::string s;
    size_t at = 0;
    template <typename T> void put(const T& v) { s.append((const char*) &v, sizeof v); }
    template <typename T> void get(T& v) {
        if (at + sizeof v > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        std::memcpy((void*) &v, s.data() + at, sizeof v);
        at += sizeof v;
    }
    template <typename T> void put_vec(const std::vector<T>& v) {
        put((uint64_t) v.size());
        s.append((const char*) v.data(), v.size() * sizeof(T));
    }
    template <typename T> void get_vec(std::vector<T>& v) {
        uint64_t n = 0;
        get(n);
        if (at + n * sizeof(T) > s.size()) throw std::runtime_error("fnx: the holder's image is short");
        v.resize(n);
        std::memcpy((void*) v.data(), s.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};
template <typename F>
void card_fields(CardW& c, F f) {
    f(c.vmap), f(c.head_norm), f(c.head_down), f(c.head_up), f(c.out), f(c.ple_key), f(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv), f(c.bytes), f(c.host_bytes);
}
#if !FNX_27B   // the 27B has no holder (plain loads only)
static_assert(sizeof(CardW) == (FNX_35B ? 904 : 936), "CardW changed: put what load_card stores in card_fields, then update this size");
#endif
// every address load_card stores, in a card and in a layer: a worker moves them to where it mapped the holder's memory
template <typename F>
void card_ptrs(CardW& c, F f) {
    auto q8 = [&](Q8S& s) { f(s.q), f(s.d), f(s.h); };
    auto dw = [&](DW& d) { f(d.p), q8(d.s), f(d.ep); };
    f(c.vmap), f(c.head_norm), q8(c.head_down), q8(c.head_up), dw(c.out), dw(c.ple_key), dw(c.ple_value), f(c.ple_norm_key),
        f(c.ple_norm_query), f(c.ple_norm_conv), f(c.ple_conv);
    for (LayerW& w : c.L) {
        for (int h = 0; h < 2; ++h) f(w.hc_norm[h]), q8(w.hc_down[h]), q8(w.hc_up[h]), f(w.hc_inj[h]);
        f(w.router), dw(w.qkv), dw(w.z), dw(w.ssm_out), dw(w.qkvz), f(w.ab), f(w.conv), f(w.alpha), f(w.beta), f(w.ssm_a),
            f(w.dt_bias), f(w.ssm_norm);
        dw(w.wq), dw(w.wk), dw(w.wv), dw(w.wo), f(w.q_norm), f(w.k_norm), f(w.idx_wq), f(w.idx_wk), dw(w.idx_qk), f(w.idx_qn),
            f(w.idx_kn);
        dw(w.gu_e), dw(w.down_e), dw(w.sh_gu), dw(w.sh_down);
    }
    for (const char*& p : c.ec_host_gu) f(p);
    for (const char*& p : c.ec_host_dn) f(p);
}
#if !FNX_27B
static_assert(sizeof(LayerW) == 1096, "LayerW changed: put its new addresses in card_ptrs, then update this size");
#endif
}  // namespace

std::string Model::image() const {
    Img m;
    m.put((uint32_t) 0x31474d49);   // "IMG1"
    for (const CardW& cc : cards) {
        CardW& c = const_cast<CardW&>(cc);
        card_fields(c, [&](auto& v) { m.put(v); });
        m.put_vec(c.L);
        m.put_vec(c.ec_host_gu);
        m.put_vec(c.ec_host_dn);
    }
    return m.s;
}

void Model::restore(const std::string& image, const Store& store) {
    Img m{image};
    uint32_t magic = 0;
    m.get(magic);
    if (magic != 0x31474d49) throw std::runtime_error("fnx: not a holder's image");
    for (CardW& c : cards) {
        card_fields(c, [&](auto& v) { m.get(v); });
        m.get_vec(c.L);
        m.get_vec(c.ec_host_gu);
        m.get_vec(c.ec_host_dn);
        if (c.L.size() != (size_t) NL) throw std::runtime_error("fnx: the holder's image has another layer count");
        card_ptrs(c, [&](auto& p) { store.move_ptr(p); });
    }
    if (m.at != image.size()) throw std::runtime_error("fnx: the holder's image is longer than its cards");
}
#endif   // FNX_NANO

}  // namespace fnx
