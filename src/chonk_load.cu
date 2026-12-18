// The NemoChonk loader's device side: one cudaMalloc arena per card, then each TensorPlan slice copied into it at
// the plan's cursor. The slice rules are chonk_plan.hpp's: COPY the tensor, ROWS a row range of every expert, COLS a
// column byte range of every row.
//
// A thread per card, its own stream. Every slice is staged through a small ring of page-locked host blocks and handed
// to the copy engine with cudaMemcpyAsync, so the host fills the next block while the last one crosses PCIe. The
// cards' copies run at the same time, and a COLS slice's gather (one row at a time out of a strided tensor) runs on
// the host while that card's stream still drains the blocks before it, with FNX_LOAD_THREADS host threads taking
// every N-th row between them.
#include "chonk_load.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "chonk_moe_pack.hpp"
#include "chonk_q8_pack.cuh"

namespace fnx::chonk {

static_assert(Q8P_BLOCK_BYTES == kQ8PackBlockBytes,
              "the plan's packed Q8 block size is chonk_q8_pack.cuh's 32+4");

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

double tnow() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// host threads filling one card's staging ring: a COLS slice's gather is a memcpy per row, and one thread of memcpy
// leaves the link idle (4.5 GB/s against an 11.5 GB/s link). FNX_LOAD_THREADS sets it, default 4; CHONK_LOAD_THREADS
// is the same knob under the model's prefix, and 1 is the escape hatch back to the single-threaded fill.
int fill_threads() {
    static const int n = [] {
        const char* s = std::getenv("FNX_LOAD_THREADS");
        if (s == nullptr) s = std::getenv("CHONK_LOAD_THREADS");
        const int v = s != nullptr ? std::atoi(s) : 4;
        return v < 1 ? 1 : v > 16 ? 16 : v;
    }();
    return n;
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

// The staging fill's helpers: fill_threads() - 1 threads that take every N-th row of a gather while the caller takes
// tid 0. One job at a time, alive for the whole card, so a COLS slice costs a wake-up instead of a thread creation.
class FillTeam {
public:
    using Job = void (*)(void*, int);

    explicit FillTeam(int n) : n_(n) {
        for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { serve(i); });
    }

    ~FillTeam() {
        {
            std::lock_guard<std::mutex> g(m_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (std::thread& t : th_) t.join();
    }

    FillTeam(const FillTeam&) = delete;
    FillTeam& operator=(const FillTeam&) = delete;

    int size() const { return n_; }

    // job(arg, tid) on every thread; returns once all of them have done this generation's share
    void run(Job job, void* arg) {
        if (n_ == 1) {
            job(arg, 0);
            return;
        }
        std::unique_lock<std::mutex> lk(m_);
        job_ = job;
        arg_ = arg;
        ++gen_;
        cv_.notify_all();
        lk.unlock();
        job(arg, 0);
        lk.lock();
        done_cv_.wait(lk, [this] { return finished_ == n_ - 1; });
        finished_ = 0;
    }

private:
    void serve(int tid) {
        std::unique_lock<std::mutex> lk(m_);
        long seen = 0;
        for (;;) {
            cv_.wait(lk, [this, seen] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            Job job = job_;
            void* arg = arg_;
            lk.unlock();
            job(arg, tid);
            lk.lock();
            ++finished_;
            done_cv_.notify_one();
        }
    }

    int n_ = 1;
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    Job job_ = nullptr;
    void* arg_ = nullptr;
    long gen_ = 0;
    int finished_ = 0;
    bool stop_ = false;
};

// one chunk of an expert's codes, shared by the team: rows [row0, row0 + rows) of the source, nb blocks each, their
// 16 code bytes into dst and their scale bytes into the expert's scale buffer (chonk_moe_pack.hpp)
struct PackChunk {
    const uint8_t* src = nullptr;
    size_t pitch = 0;
    int nb = 0;
    int64_t row0 = 0;
    int64_t rows = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    int n = 1;
};

void pack_job(void* p, int tid) {
    const PackChunk& c = *static_cast<PackChunk*>(p);
    for (int64_t r = tid; r < c.rows; r += c.n) {
        // dst is this chunk's window into the staging ring (row 0 is the chunk's first); the scale plane is
        // one buffer for the whole expert, so its rows are numbered from the expert's first (c.row0).
        moe_pack_row_host(c.dst + (size_t) r * (size_t) c.nb * MOE_PACK_CODE_BYTES,
                          c.scales + (size_t) (c.row0 + r) * (size_t) c.nb,
                          c.src + (size_t) (c.row0 + r) * c.pitch, c.nb);
    }
}

// one chunk of a gather shared by the team: rows [row0, row0 + rows) of the source, w bytes each, into dst
struct GatherChunk {
    const uint8_t* src = nullptr;   // row 0's first kept byte
    size_t pitch = 0;               // the source row
    size_t w = 0;                   // the kept bytes of a row
    int64_t row0 = 0;
    int64_t rows = 0;
    uint8_t* dst = nullptr;         // the chunk's first byte in the staging block
    int n = 1;
};

void gather_job(void* p, int tid) {
    const GatherChunk& c = *static_cast<GatherChunk*>(p);
    for (int64_t i = tid; i < c.rows; i += c.n)
        std::memcpy(c.dst + (size_t) i * c.w, c.src + (size_t) (c.row0 + i) * c.pitch, c.w);
}

class Stage {
public:
    Stage(int dev, uint8_t* arena) : arena_(arena), team_(fill_threads()) {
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
        const double t0 = tnow();
        while (n != 0) {
            if (filled_ == kStageBlock) submit(true);
            const size_t take = std::min(n, kStageBlock - filled_);
            std::memcpy(slot_[cur_] + filled_, src, take);
            filled_ += take;
            src += take;
            n -= take;
        }
        put_s_ += tnow() - t0;
    }

    // A COLS slice: rows of w bytes out of a row of pitch, the row's cbyte offset in. Whole rows go into the pending
    // block — a block may end up short of kStageBlock by less than w, which is exactly what put()'s own cross-block
    // copies do — so every memcpy is the one row it was before, and the team takes every N-th row of each chunk.
    void gather(const uint8_t* src, size_t pitch, size_t cbyte, size_t w, int64_t rows) {
        if (w == 0 || w > kStageBlock)
            bad("staging: a " + std::to_string(w) + "-byte row does not fit a " + std::to_string(kStageBlock) + "-byte block");
        const double t0 = tnow();
        int64_t r = 0;
        while (r < rows) {
            if (kStageBlock - filled_ < w) submit(true);   // this block cannot hold another whole row
            const int64_t m = std::min(rows - r, (int64_t) ((kStageBlock - filled_) / w));
            GatherChunk c{src + cbyte, pitch, w, r, m, (uint8_t*) slot_[cur_] + filled_, team_.size()};
            team_.run(gather_job, &c);
            filled_ += (size_t) m * w;
            r += m;
        }
        gather_s_ += tnow() - t0;
    }

    // One expert in the packed MXFP4 layout (chonk_moe_pack.hpp): `rows` rows of `nb` blocks, `pitch` bytes apart,
    // become rows * nb * 16 code bytes and then the same count of scale bytes -- in place, 17 * nb * rows either way.
    // The fill team packs every N-th row into the staging ring while the code plane streams, and the scales follow.
    void pack_expert(const uint8_t* src, size_t pitch, int nb, int64_t rows) {
        const size_t w = (size_t) nb * MOE_PACK_CODE_BYTES;
        if (w == 0 || w > kStageBlock)
            bad("staging: a " + std::to_string(w) + "-byte packed row does not fit a " +
                std::to_string(kStageBlock) + "-byte block");
        const double t0 = tnow();
        const size_t nsc = (size_t) nb * (size_t) rows;
        if (scales_.size() < nsc) scales_.resize(nsc);
        int64_t r = 0;
        while (r < rows) {
            if (kStageBlock - filled_ < w) submit(true);   // this block cannot hold another whole row
            const int64_t m = std::min(rows - r, (int64_t) ((kStageBlock - filled_) / w));
            PackChunk c{src, pitch, nb, r, m, (uint8_t*) slot_[cur_] + filled_, scales_.data(), team_.size()};
            team_.run(pack_job, &c);
            filled_ += (size_t) m * w;
            r += m;
        }
        put(scales_.data(), nsc);
        pack_s_ += tnow() - t0;
    }

    // zero the bytes up to arena offset off: a packed slice must start 32-byte aligned for its qs plane's uint4
    // loads. The gap follows the previous slice's last byte, so no kernel reads it; submitting it keeps the arena one
    // contiguous write and submitted() equal to the plan's cursor.
    void align(size_t off) {
        static const uint8_t zeros[32] = {};
        const size_t have = at_ + filled_;
        if (off < have || off - have >= sizeof zeros)
            bad("staging: align to " + std::to_string(off) + " from " + std::to_string(have));
        put(zeros, off - have);
    }

    // the last partial block, then the card's stream drained
    void finish() {
        submit(false);
        const double t0 = tnow();
        ck(cudaStreamSynchronize(st_), "cudaStreamSynchronize");
        wait_s_ += tnow() - t0;
    }

    size_t submitted() const { return at_; }
    double submit_s() const { return submit_s_; }
    double wait_s() const { return wait_s_; }
    double put_s() const { return put_s_; }
    double gather_s() const { return gather_s_; }
    double pack_s() const { return pack_s_; }
    int dmas() const { return dmas_; }

private:
    // The block in slot cur_ is handed to the stream; true moves on to the next slot (waiting for its old DMA first),
    // false is the end of the card's data.
    void submit(bool more) {
        if (filled_ == 0) {
            if (more) bad("staging: empty block submitted");
            return;
        }
        const double t0 = tnow();
        ck(cudaMemcpyAsync(arena_ + at_, slot_[cur_], filled_, cudaMemcpyHostToDevice, st_), "cudaMemcpyAsync");
        ck(cudaEventRecord(done_[cur_], st_), "cudaEventRecord");
        submit_s_ += tnow() - t0;
        ++dmas_;
        at_ += filled_;
        filled_ = 0;
        used_[cur_] = true;
        if (!more) return;
        cur_ = (cur_ + 1) % kStageSlots;
        if (used_[cur_]) {   // the block from kStageSlots submits ago is still crossing PCIe
            const double w0 = tnow();
            ck(cudaEventSynchronize(done_[cur_]), "cudaEventSynchronize");
            wait_s_ += tnow() - w0;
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
    FillTeam team_;
    cudaStream_t st_ = nullptr;
    char* slot_[kStageSlots] = {};
    cudaEvent_t done_[kStageSlots] = {};
    bool used_[kStageSlots] = {};   // the slot holds a submitted block whose DMA has not been waited for
    int cur_ = 0;
    size_t filled_ = 0;   // bytes in the block being filled
    size_t at_ = 0;       // arena offset of the next block's DMA
    double submit_s_ = 0, wait_s_ = 0, put_s_ = 0, gather_s_ = 0, pack_s_ = 0;
    std::vector<uint8_t> scales_;   // one expert's scale plane while its code plane streams
    int dmas_ = 0;
};

// One packed Q8_0 slice (chonk_q8_pack.cuh's 32+4): the block runs a 34-byte copy would stage, each repacked on the
// host into the slice's qs plane (32 bytes a block, ascending) with its fp32 scale carried to the scale plane. The
// planes are contiguous, so the qs bytes go to the staging ring as they are produced and the scales follow once the
// slice's qs plane is in: a slice's qs plane is up to ~20 MB, its scale plane ~2 MB.
constexpr int64_t kPackChunkBlocks = 256;   // blocks repacked per staging put (8 KB of qs bytes)

size_t copy_slice_packed_q8(const TensorPlan& tp, const Slice& s, Stage& stage, size_t room) {
    const Tensor& t = *tp.t;
    if (t.type != T_Q8_0) bad(t.name + ": a packed Q8 slice must be Q8_0, not " + type_name(t.type));
    if (t.data == nullptr && t.nbytes != 0) bad("tensor " + t.name + " has no data");
    if (t.ne[3] != 1) bad("tensor " + t.name + " is 4-D (" + std::to_string(t.ne[3]) + " of dim 3)");
    if (t.ne[0] % Q8P_QK != 0) bad(t.name + ": " + std::to_string(t.ne[0]) + " values a row is not a multiple of 32");
    const size_t rowb = t.row_bytes();
    const size_t blockb = sizeof(q8_0_block);

    // The slice is `runs` contiguous block runs, `step` bytes apart, of nb_run blocks each: one a row (COLS) or one
    // an expert's kept rows (ROWS, and COPY, which is row 0..ne1 of every expert).
    size_t first = 0, step = 0;
    int64_t runs = 0, nb_run = 0;
    if (tp.split == Split::COLS) {
        if (s.row0 != 0) bad(t.name + ": COLS slice has row0 " + std::to_string(s.row0));
        if (s.col0 < 0 || s.ncols < 0 || s.col0 + s.ncols > t.ne[0])
            bad(t.name + ": COLS columns [" + std::to_string(s.col0) + ", " + std::to_string(s.col0 + s.ncols) + ") of " +
                std::to_string(t.ne[0]));
        if (s.col0 % Q8P_QK != 0 || s.ncols % Q8P_QK != 0)
            bad(t.name + ": COLS slice [" + std::to_string(s.col0) + ", " + std::to_string(s.col0 + s.ncols) +
                ") is not on a 32-value block boundary");
        first = (size_t) (s.col0 / Q8P_QK) * blockb;
        const size_t w = (size_t) (s.ncols / Q8P_QK) * blockb;
        if (first + w > rowb) bad(t.name + ": COLS slice ends past the row");
        runs = t.ne[1] * t.ne[2];
        step = rowb;
        nb_run = s.ncols / Q8P_QK;
        if (runs > 0 && (size_t) (runs - 1) * rowb + first + w > t.nbytes)
            bad(t.name + ": COLS slice ends past the tensor");
    } else {
        if (s.col0 != 0 || s.ncols != t.ne[0]) bad(t.name + ": a packed non-COLS slice does not span the row");
        if (s.row0 < 0 || s.nrows < 0 || s.row0 + s.nrows > t.ne[1])
            bad(t.name + ": ROWS [" + std::to_string(s.row0) + ", " + std::to_string(s.row0 + s.nrows) + ") of " +
                std::to_string(t.ne[1]));
        runs = t.ne[2];
        first = (size_t) s.row0 * rowb;
        step = (size_t) t.ne[1] * rowb;
        nb_run = s.nrows * (t.ne[0] / Q8P_QK);
        if (runs > 0 && first + (size_t) s.nrows * rowb > t.nbytes) bad(t.name + ": ROWS slice ends past the tensor");
    }
    const int64_t nblocks = runs * nb_run;
    const size_t out = (size_t) nblocks * Q8P_BLOCK_BYTES;
    if (out > room) bad(t.name + ": packed slice " + std::to_string(out) + " bytes, " + std::to_string(room) + " left");

    std::vector<int8_t> qs((size_t) std::min(nb_run, kPackChunkBlocks) * Q8P_QK);
    std::vector<float> scales((size_t) nblocks);
    int64_t at = 0;
    for (int64_t r = 0; r < runs; ++r) {
        const size_t src = first + (size_t) r * step;
        if (src + (size_t) nb_run * blockb > t.nbytes) bad(t.name + ": packed slice ends past the tensor");
        for (int64_t done = 0; done < nb_run;) {
            const int64_t take = std::min(nb_run - done, kPackChunkBlocks);
            for (int64_t i = 0; i < take; ++i)
                q8_pack_host_block((const q8_0_block*) (t.data + src + (size_t) (done + i) * blockb),
                                   qs.data() + (size_t) i * Q8P_QK, &scales[(size_t) (at + i)]);
            stage.put((const uint8_t*) qs.data(), (size_t) take * Q8P_QK);
            at += take;
            done += take;
        }
    }
    stage.put((const uint8_t*) scales.data(), (size_t) nblocks * sizeof(float));
    return out;
}

// One MXFP4 expert slice in the prepacked layout (chonk_moe_pack.hpp): an expert's 17 * nb * rows bytes become its
// rows * nb code groups ascending and then those blocks' scale bytes, so an expert and the slice keep their byte counts
// and the repack is in place. Every expert is packed on the host straight into the staging ring, the team taking every
// N-th row.
size_t copy_slice_packed_mxfp4(const TensorPlan& tp, const Slice& s, Stage& stage, size_t room) {
    const Tensor& t = *tp.t;
    if (t.data == nullptr && t.nbytes != 0) bad("tensor " + t.name + " has no data");
    if (t.ne[3] != 1) bad("tensor " + t.name + " is 4-D (" + std::to_string(t.ne[3]) + " of dim 3)");
    if (t.ne[0] % 32 != 0) bad(t.name + ": " + std::to_string(t.ne[0]) + " values a row is not a multiple of 32");
    const size_t rowb = t.row_bytes();
    const int64_t nb_tensor = t.ne[0] / 32;
    if ((size_t) nb_tensor * MOE_PACK_BLOCK_BYTES != rowb)
        bad(t.name + ": a row is " + std::to_string(rowb) + " bytes, not " +
            std::to_string(nb_tensor * MOE_PACK_BLOCK_BYTES));
    size_t out = 0;
    if (tp.split == Split::COLS) {
        if (s.row0 != 0) bad(t.name + ": COLS slice has row0 " + std::to_string(s.row0));
        if (s.col0 < 0 || s.ncols < 0 || s.col0 + s.ncols > t.ne[0])
            bad(t.name + ": COLS columns [" + std::to_string(s.col0) + ", " + std::to_string(s.col0 + s.ncols) + ") of " +
                std::to_string(t.ne[0]));
        if (s.col0 % 32 != 0 || s.ncols % 32 != 0)
            bad(t.name + ": COLS slice [" + std::to_string(s.col0) + ", " + std::to_string(s.col0 + s.ncols) +
                ") is not on a 32-value block boundary");
        const int64_t nb = s.ncols / 32;
        const size_t first = (size_t) (s.col0 / 32) * MOE_PACK_BLOCK_BYTES;
        const size_t w = (size_t) nb * MOE_PACK_BLOCK_BYTES;
        if (first + w > rowb) bad(t.name + ": COLS slice ends past the row");
        const int64_t rows = t.ne[1] * t.ne[2];
        if (rows > 0 && (size_t) (rows - 1) * rowb + first + w > t.nbytes)
            bad(t.name + ": COLS slice ends past the tensor");
        if (!moe_pack_ok((int) nb, (int) t.ne[1]))
            bad(t.name + ": an expert of " + std::to_string(nb) + " blocks a row and " + std::to_string(t.ne[1]) +
                " rows is not the packed layout's");
        out = w * (size_t) rows;
        if (out > room) bad(t.name + ": packed slice " + std::to_string(out) + " bytes, " + std::to_string(room) + " left");
        // one expert's planes at a time: its rows' kept columns (pitch rowb), rows = the tensor's row count
        for (int64_t e = 0; e < t.ne[2]; ++e) {
            const size_t src = (size_t) e * (size_t) t.ne[1] * rowb + first;
            if (src + (size_t) (t.ne[1] - 1) * rowb + w > t.nbytes) bad(t.name + ": COLS slice ends past the tensor");
            stage.pack_expert(t.data + src, rowb, (int) nb, t.ne[1]);
        }
    } else {
        if (s.col0 != 0 || s.ncols != t.ne[0]) bad(t.name + ": ROWS slice does not span the row");
        if (s.row0 < 0 || s.nrows < 0 || s.row0 + s.nrows > t.ne[1])
            bad(t.name + ": ROWS [" + std::to_string(s.row0) + ", " + std::to_string(s.row0 + s.nrows) + ") of " +
                std::to_string(t.ne[1]));
        if (!moe_pack_ok((int) nb_tensor, (int) s.nrows))
            bad(t.name + ": an expert of " + std::to_string(nb_tensor) + " blocks a row and " + std::to_string(s.nrows) +
                " rows is not the packed layout's");
        out = (size_t) s.nrows * rowb * (size_t) t.ne[2];
        if (out > room) bad(t.name + ": packed slice " + std::to_string(out) + " bytes, " + std::to_string(room) + " left");
        for (int64_t e = 0; e < t.ne[2]; ++e) {
            const size_t src = (size_t) (e * t.ne[1] + s.row0) * rowb;
            if (src + (size_t) s.nrows * rowb > t.nbytes) bad(t.name + ": ROWS slice ends past the tensor");
            stage.pack_expert(t.data + src, rowb, (int) nb_tensor, s.nrows);
        }
    }
    return out;
}

// A packed slice, in whichever layout its type names: the Q8 32+4 planes or the MXFP4 code/scale planes.
size_t copy_slice_packed(const TensorPlan& tp, const Slice& s, Stage& stage, size_t room) {
    if (tp.t->type == T_MXFP4) return copy_slice_packed_mxfp4(tp, s, stage, room);
    return copy_slice_packed_q8(tp, s, stage, room);
}

// the slice's bytes handed to the card's staging ring; returns how many were written.
size_t copy_slice(const TensorPlan& tp, const Slice& s, Stage& stage, size_t room) {
    if (tp.pack) return copy_slice_packed(tp, s, stage, room);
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
        stage.gather(t.data, rowb, cbyte, w, rows);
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
    std::vector<double> pack_s((size_t) plan.ncard, 0.0);   // the host repack's share of each card's fill
    std::atomic<bool> failed{false};
    const double load_start = tnow();

    // f on a thread per card: the first failure is rethrown once every thread has ended
    std::vector<std::thread> th;
    for (int c = 0; c < plan.ncard; ++c)
        th.emplace_back([&, c] {
            CardLoad& cl = l.cards[(size_t) c];
            try {
                cl.card = c;
                cl.dev = devs[(size_t) c];
                cl.planned = plan.bytes[(size_t) c];

                const double t_malloc = tnow();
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
                cl.malloc_s = tnow() - t_malloc;

                Stage stage(cl.dev, (uint8_t*) cl.base);
                uint8_t* dst = (uint8_t*) cl.base;
                size_t cursor = 0;
                for (const TensorPlan& tp : plan.tensors) {
                    for (const Slice& s : tp.slices) {
                        if (s.card != c) continue;
                        if (tp.pack) {   // the plan placed a packed slice on a 32-byte boundary (its qs plane's uint4 loads)
                            const size_t aligned = (cursor + 31) & ~(size_t) 31;
                            stage.align(aligned);
                            cursor = aligned;
                        }
                        cl.refs.push_back({tp.name, tp.split, c, dst + cursor, s.row0, s.nrows, s.col0, s.ncols, tp.pack});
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
                cl.submit_s = stage.submit_s();
                cl.wait_s = stage.wait_s();
                cl.put_s = stage.put_s();
                cl.gather_s = stage.gather_s();
                cl.dmas = stage.dmas();
                pack_s[(size_t) c] = stage.pack_s();
                cl.wall_s = tnow() - t_malloc;
                cl.fill_s = cl.wall_s - cl.malloc_s - cl.submit_s - cl.wait_s;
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

    // one line per load: the cards' wall time and the split of it (fill + malloc + submit + wait = wall)
    std::printf("nemochonk load: %d card(s) of %s in %.2f s;", plan.ncard, gb(plan.bytes[0]).c_str(), tnow() - load_start);
    for (const CardLoad& cl : l.cards)
        std::printf(" card %d %.2f s = fill %.2f (gather %.2f + put %.2f + pack %.2f) + malloc %.2f + submit %.2f + "
                    "wait %.2f (%d dmas);",
                    cl.card, cl.wall_s, cl.fill_s, cl.gather_s, cl.put_s, pack_s[(size_t) cl.card], cl.malloc_s,
                    cl.submit_s, cl.wait_s, cl.dmas);
    std::printf("\n");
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
