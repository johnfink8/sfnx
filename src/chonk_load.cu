// The NemoChonk loader's device side: one cudaMalloc arena per card, then each TensorPlan slice copied into it at
// the plan's cursor. The slice rules are chonk_plan.hpp's: COPY the tensor, ROWS a row range of every expert, COLS a
// column byte range of every row.
//
// A thread per card, its own stream. Every slice is staged through a small ring of page-locked host blocks and handed
// to the copy engine with cudaMemcpyAsync, so the host fills the next block while the last one crosses PCIe. The
// cards' copies run at the same time, and a COLS slice's gather (one row at a time out of a strided tensor) runs on
// the host while that card's stream still drains the blocks before it.
#include "chonk_load.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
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

// One card's staging ring: kStageSlots page-locked blocks, each submitted by cudaMemcpyAsync as soon as it fills, and
// the block reused only once the copy that was in it has finished. 8 MiB is ~0.7 ms over a V100's PCIe link, and the
// four of them keep the copy engine busy while the host gathers the next few.
constexpr size_t kStageBlock = 8u << 20;
constexpr int kStageSlots = 4;

class Stage {
public:
    Stage(int dev, uint8_t* arena) : arena_(arena) {
        ck(cudaSetDevice(dev), "cudaSetDevice");
        const cudaError_t s = cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking);
        if (s != cudaSuccess) bad("cudaStreamCreate: " + std::string(cudaGetErrorString(s)));
        try {
            for (int i = 0; i < kStageSlots; ++i) {
                const cudaError_t h = cudaHostAlloc((void**) &slot_[i], kStageBlock, cudaHostAllocPortable);
                if (h != cudaSuccess) bad("cudaHostAlloc " + std::to_string(kStageBlock >> 20) + " MiB: " + cudaGetErrorString(h));
                const cudaError_t e = cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming);
                if (e != cudaSuccess) bad("cudaEventCreate: " + std::string(cudaGetErrorString(e)));
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Stage() { cleanup(); }

    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    // src's n bytes go to the arena after the bytes already handed over. The write lands in the ring, so the caller
    // may free or reuse src as soon as it returns.
    void put(const uint8_t* src, size_t n) {
        while (n != 0) {
            if (filled_ == kStageBlock) submit(true);
            const size_t take = std::min(n, kStageBlock - filled_);
            std::memcpy(slot_[cur_] + filled_, src, take);
            filled_ += take;
            src += take;
            n -= take;
        }
    }

    // the last partial block, then the card's stream drained
    void finish() {
        submit(false);
        ck(cudaStreamSynchronize(st_), "cudaStreamSynchronize");
    }

    size_t submitted() const { return at_; }

private:
    // The block in slot cur_ is handed to the stream; true moves on to the next slot (waiting for its old DMA first),
    // false is the end of the card's data.
    void submit(bool more) {
        if (filled_ == 0) {
            if (more) bad("staging: empty block submitted");
            return;
        }
        ck(cudaMemcpyAsync(arena_ + at_, slot_[cur_], filled_, cudaMemcpyHostToDevice, st_), "cudaMemcpyAsync");
        ck(cudaEventRecord(done_[cur_], st_), "cudaEventRecord");
        at_ += filled_;
        filled_ = 0;
        used_[cur_] = true;
        if (!more) return;
        cur_ = (cur_ + 1) % kStageSlots;
        if (used_[cur_]) {   // the block from kStageSlots submits ago is still crossing PCIe
            ck(cudaEventSynchronize(done_[cur_]), "cudaEventSynchronize");
            used_[cur_] = false;
        }
    }

    void cleanup() {
        if (st_ != nullptr) cudaStreamSynchronize(st_);
        for (int i = 0; i < kStageSlots; ++i) {
            if (done_[i] != nullptr) cudaEventDestroy(done_[i]);
            done_[i] = nullptr;
            if (slot_[i] != nullptr) cudaFreeHost(slot_[i]);
            slot_[i] = nullptr;
        }
        if (st_ != nullptr) cudaStreamDestroy(st_);
        st_ = nullptr;
    }

    uint8_t* arena_ = nullptr;
    cudaStream_t st_ = nullptr;
    char* slot_[kStageSlots] = {};
    cudaEvent_t done_[kStageSlots] = {};
    bool used_[kStageSlots] = {};   // the slot holds a submitted block whose DMA has not been waited for
    int cur_ = 0;
    size_t filled_ = 0;   // bytes in the block being filled
    size_t at_ = 0;       // arena offset of the next block's DMA
};

// the slice's bytes handed to the card's staging ring; returns how many were written.
size_t copy_slice(const TensorPlan& tp, const Slice& s, Stage& stage, size_t room) {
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
        // A row's columns are not contiguous in the source: gather the slice's w bytes out of every row into the
        // staging block, which the copy engine is draining in the background.
        for (int64_t r = 0; r < rows; ++r) stage.put(t.data + (size_t) r * rowb + cbyte, w);
        out = w * (size_t) rows;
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
            stage.put(t.data + src, w);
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
    std::vector<std::exception_ptr> err((size_t) plan.ncard);
    std::atomic<bool> failed{false};

    // f on a thread per card: the first failure is rethrown once every thread has ended
    std::vector<std::thread> th;
    for (int c = 0; c < plan.ncard; ++c)
        th.emplace_back([&, c] {
            CardLoad& cl = l.cards[(size_t) c];
            try {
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

                Stage stage(cl.dev, (uint8_t*) cl.base);
                uint8_t* dst = (uint8_t*) cl.base;
                size_t cursor = 0;
                for (const TensorPlan& tp : plan.tensors) {
                    for (const Slice& s : tp.slices) {
                        if (s.card != c) continue;
                        cl.refs.push_back({tp.name, tp.split, c, dst + cursor, s.row0, s.nrows, s.col0, s.ncols});
                        cursor += copy_slice(tp, s, stage, cl.planned - cursor);
                        if (failed.load(std::memory_order_relaxed)) bad("another card's load failed");
                    }
                }
                stage.finish();
                if (stage.submitted() != cursor) bad("card " + std::to_string(c) + " submitted " + std::to_string(stage.submitted()) +
                                                     " bytes, copied " + std::to_string(cursor));
                cl.copied = cursor;
                if (cl.copied != cl.planned)
                    bad("card " + std::to_string(c) + " copied " + std::to_string(cl.copied) + " bytes, planned " +
                        std::to_string(cl.planned));
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                cl.free_after = fr;
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                err[(size_t) c] = std::current_exception();
            }
        });
    for (std::thread& t : th) t.join();
    for (const std::exception_ptr& e : err)
        if (e) {
            release(l);
            std::rethrow_exception(e);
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
