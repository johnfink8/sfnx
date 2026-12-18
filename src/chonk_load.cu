// The NemoChonk loader's device side: one cudaMalloc arena per card, then each TensorPlan slice copied into it at
// the plan's cursor. The slice rules are chonk_plan.hpp's: COPY the tensor, ROWS a row range of every expert, COLS a
// column byte range of every row.
#include "chonk_load.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx::chonk {
namespace {

[[noreturn]] void bad(const std::string& s) { throw std::runtime_error("nemochonk load: " + s); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) bad(std::string(what) + ": " + cudaGetErrorString(e));
}

std::string gb(size_t b) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2f GB", (double) b / 1e9);
    return buf;
}

// bytes per value, as a block: MXFP4 17/32, Q8_0 34/32, F16 2, F32 4. Everything else is refused by name.
struct BlockBytes {
    int64_t block = 0, bytes = 0;
};

BlockBytes block_bytes(const Tensor& t) {
    switch (t.type) {
        case T_MXFP4: return {32, 17};
        case T_Q8_0: return {32, 34};
        case T_F16: return {1, 2};
        case T_F32: return {1, 4};
        default: bad("tensor " + t.name + " is " + type_name(t.type) + ", which the loader does not split by column");
    }
}

// the slice's bytes copied to dst (which has room); returns how many were written.
size_t copy_slice(const TensorPlan& tp, const Slice& s, uint8_t* dst, size_t room) {
    const Tensor& t = *tp.t;
    if (t.data == nullptr && t.nbytes != 0) bad("tensor " + t.name + " has no data");
    if (t.ne[3] != 1) bad("tensor " + t.name + " is 4-D (" + std::to_string(t.ne[3]) + " of dim 3)");
    const int64_t ne1 = t.ne[1], ne2 = t.ne[2];
    const size_t rowb = t.row_bytes();
    size_t out = 0;

    if (tp.split == Split::COLS) {
        const BlockBytes vb = block_bytes(t);
        if (s.row0 != 0) bad(t.name + ": COLS slice has row0 " + std::to_string(s.row0));
        if (s.col0 < 0 || s.ncols < 0 || s.col0 + s.ncols > t.ne[0])
            bad(t.name + ": COLS columns [" + std::to_string(s.col0) + ", " + std::to_string(s.col0 + s.ncols) + ") of " +
                std::to_string(t.ne[0]));
        if (s.col0 % vb.block != 0 || s.ncols % vb.block != 0)
            bad(t.name + ": COLS slice [" + std::to_string(s.col0) + ", " + std::to_string(s.col0 + s.ncols) +
                ") is not on a " + std::to_string(vb.block) + "-value block boundary");
        const size_t cbyte = (size_t) (s.col0 / vb.block) * (size_t) vb.bytes;
        const size_t w = (size_t) (s.ncols / vb.block) * (size_t) vb.bytes;
        if (cbyte + w > rowb) bad(t.name + ": COLS slice ends past the row");
        const int64_t rows = ne1 * ne2;
        if (rows > 0 && (size_t) (rows - 1) * rowb + cbyte + w > t.nbytes)
            bad(t.name + ": COLS slice ends past the tensor");
        if (w * (size_t) rows > room) bad(t.name + ": COLS slice " + std::to_string(w * (size_t) rows) + " bytes, " +
                                          std::to_string(room) + " left");
        // A row's columns are not contiguous in the source: gather whole rows into a staging buffer, one device copy
        // per buffer-full, rather than one small transfer per row.
        const size_t chunk = 8u << 20;
        const size_t per = w == 0 ? 0 : std::max<size_t>(1, chunk / w);
        std::vector<uint8_t> stage(w * per);
        for (int64_t r = 0; r < rows;) {
            const size_t n = per == 0 ? 0 : std::min<size_t>(per, (size_t) (rows - r));
            for (size_t i = 0; i < n; ++i)
                std::memcpy(stage.data() + i * w, t.data + (size_t) (r + (int64_t) i) * rowb + cbyte, w);
            if (n != 0) ck(cudaMemcpy(dst + out, stage.data(), n * w, cudaMemcpyHostToDevice), "cudaMemcpy");
            out += n * w;
            r += (int64_t) n;
            if (n == 0) break;
        }
    } else {  // COPY is the whole tensor: every expert's full row range
        if (s.col0 != 0 || s.ncols != t.ne[0]) bad(t.name + ": ROWS slice does not span the row");
        if (s.row0 < 0 || s.nrows < 0 || s.row0 + s.nrows > ne1)
            bad(t.name + ": ROWS [" + std::to_string(s.row0) + ", " + std::to_string(s.row0 + s.nrows) + ") of " +
                std::to_string(ne1));
        const size_t w = (size_t) s.nrows * rowb;
        if (w * (size_t) ne2 > room) bad(t.name + ": ROWS slice " + std::to_string(w * (size_t) ne2) + " bytes, " +
                                          std::to_string(room) + " left");
        for (int64_t e = 0; e < ne2; ++e) {
            const size_t src = (size_t) (e * ne1 + s.row0) * rowb;
            if (src + w > t.nbytes) bad(t.name + ": ROWS slice ends past the tensor");
            if (w != 0) ck(cudaMemcpy(dst + out, t.data + src, w, cudaMemcpyHostToDevice), "cudaMemcpy");
            out += w;
        }
    }
    if (out > room) bad(t.name + ": slice " + std::to_string(out) + " bytes, " + std::to_string(room) + " left");
    return out;
}

}  // namespace

Loaded load_cards(const CardPlan& plan, const std::vector<int>& devs) {
    if ((int) devs.size() != plan.ncard)
        bad(std::to_string(devs.size()) + " devices for " + std::to_string(plan.ncard) + " cards");
    if ((int) plan.bytes.size() != plan.ncard) bad("card plan holds " + std::to_string(plan.bytes.size()) + " byte counts");

    Loaded l;
    l.cards.resize((size_t) plan.ncard);
    try {
        for (int c = 0; c < plan.ncard; ++c) {
            CardLoad& cl = l.cards[(size_t) c];
            cl.card = c;
            cl.dev = devs[(size_t) c];
            cl.planned = plan.bytes[(size_t) c];

            ck(cudaSetDevice(cl.dev), "cudaSetDevice");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            cl.free_before = fr;
            if (cl.planned != 0) {
                const cudaError_t e = cudaMalloc(&cl.base, cl.planned);
                if (e != cudaSuccess)
                    bad("cudaMalloc " + gb(cl.planned) + " on gpu " + std::to_string(cl.dev) + ": " +
                        cudaGetErrorString(e) + " (" + gb(fr) + " free)");
                cl.allocated = cl.planned;
            }

            uint8_t* dst = (uint8_t*) cl.base;
            size_t cursor = 0;
            for (const TensorPlan& tp : plan.tensors) {
                for (const Slice& s : tp.slices) {
                    if (s.card != c) continue;
                    cl.refs.push_back({tp.name, tp.split, c, dst + cursor, s.row0, s.nrows, s.col0, s.ncols});
                    cursor += copy_slice(tp, s, dst + cursor, cl.planned - cursor);
                }
            }
            ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            cl.copied = cursor;
            if (cl.copied != cl.planned)
                bad("card " + std::to_string(c) + " copied " + std::to_string(cl.copied) + " bytes, planned " +
                    std::to_string(cl.planned));
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            cl.free_after = fr;
        }
    } catch (...) {
        release(l);
        throw;
    }
    return l;
}

const TensorRef* find(const Loaded& l, int card, const std::string& name) {
    if (card < 0 || card >= (int) l.cards.size()) bad("no card " + std::to_string(card));
    for (const TensorRef& r : l.cards[(size_t) card].refs)
        if (r.name == name) return &r;
    return nullptr;
}

std::vector<const TensorRef*> find_all(const Loaded& l, int card, const std::string& name) {
    if (card < 0 || card >= (int) l.cards.size()) bad("no card " + std::to_string(card));
    std::vector<const TensorRef*> out;
    for (const TensorRef& r : l.cards[(size_t) card].refs)
        if (r.name == name) out.push_back(&r);
    return out;
}

void release(Loaded& l) {
    for (CardLoad& cl : l.cards) {
        cl.refs.clear();
        if (cl.base == nullptr) continue;
        cudaSetDevice(cl.dev);
        cudaFree(cl.base);
        cl.base = nullptr;
    }
}

}  // namespace fnx::chonk
