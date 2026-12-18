// What the loader's staging fill costs on the host, with no card involved: page cache -> page-cache memcpy, one thread
// against four, in the two shapes src/chonk_load.cu produces.
//
//   contiguous  one memcpy of the whole run                 (COPY / ROWS slices, Stage::put)
//   gather      1088-byte rows out of a 2176-byte pitch     (a COLS slice, copy_slice's per-row gather)
//
// The gather is the FF down matrix's MXFP4 slice on a 2-card split: 32 blocks of 17 bytes per row kept out of 128, so
// 1088 of every 2176 bytes. Both modes write the same destination bytes whichever thread count is used; the probe
// compares the two thread counts' destinations byte for byte, which is the loader's own claim (same bytes, same
// offsets, different thread).
//
//   g++-14 -O2 -std=c++17 -pthread -o bin/load_threads_probe tools/load_threads_probe.cpp
//   bin/load_threads_probe [file [GiB]]
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr size_t kRowBytes = 2176;   // 4096 values of MXFP4 at 17/32
constexpr size_t kKeep = 1088;       // half the blocks, one card's COLS slice

double now() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// rows [r0, r1) of the gather, thread `tid` of `n` taking every n-th row from r0 + tid
void gather_rows(const uint8_t* src, uint8_t* dst, size_t r0, size_t r1, int tid, int n) {
    for (size_t r = r0 + (size_t) tid; r < r1; r += (size_t) n)
        std::memcpy(dst + r * kKeep, src + r * kRowBytes, kKeep);
}

// the same over whole runs: thread tid copies run numbers tid, tid + n, ... out of the run table
void copy_runs(const uint8_t* src, uint8_t* dst, const std::vector<std::pair<size_t, size_t>>& runs, int tid, int n) {
    for (size_t i = (size_t) tid; i < runs.size(); i += (size_t) n)
        std::memcpy(dst + runs[i].first, src + runs[i].first, runs[i].second);
}

template <class F>
double timed(F f) {
    const double t0 = now();
    f();
    return now() - t0;
}

void report(const char* what, size_t bytes, double s) {
    std::printf("  %-10s %6.1f GB in %6.3f s = %6.2f GB/s\n", what, (double) bytes / 1e9, s, (double) bytes / 1e9 / s);
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/home/joe/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf";
    const double gib = argc > 2 ? std::atof(argv[2]) : 2.0;

    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) { std::perror(path); return 1; }
    struct stat st {};
    if (::fstat(fd, &st) != 0) { std::perror("fstat"); return 1; }
    size_t bytes = std::min((size_t) st.st_size, (size_t) (gib * (1ull << 30)));
    bytes = (bytes / kRowBytes) * kRowBytes;   // whole rows only
    const uint8_t* src = (const uint8_t*) ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (src == MAP_FAILED) { std::perror("mmap"); return 1; }
    ::close(fd);

    // the loader reads weights that a write just left in the page cache; make sure the probe does too
    const double warm = timed([&] {
        ::madvise((void*) src, bytes, MADV_WILLNEED);
        volatile uint64_t sum = 0;
        for (size_t i = 0; i < bytes; i += 4096) sum += src[i];
        (void) sum;
    });
    std::printf("%s: %zu rows of %zu bytes (%.2f GiB), warmed in %.2f s\n", path, bytes / kRowBytes, kRowBytes,
                (double) bytes / 1073741824.0, warm);

    const size_t rows = bytes / kRowBytes;
    const size_t out = rows * kKeep;
    uint8_t* dst = (uint8_t*) ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (dst == MAP_FAILED) { std::perror("mmap dst"); return 1; }
    ::madvise(dst, bytes, MADV_HUGEPAGE);

    // ROWS/COPY shape: the same bytes as contiguous runs. 4 MiB each, the mixer's expert-sized pieces.
    constexpr size_t kRun = 4u << 20;
    std::vector<std::pair<size_t, size_t>> runs;
    const size_t runnable = (bytes / kRun) * kRun;
    for (size_t o = 0; o < runnable; o += kRun) runs.push_back({o, kRun});

    std::printf("\ngather 1088 of every 2176 bytes (%zu rows, %.2f GB out)\n", rows, (double) out / 1e9);
    double best[2] = {1e9, 1e9};
    std::vector<uint8_t> one(out > (1u << 26) ? (1u << 26) : out);   // a fingerprint of the 1-thread result
    for (int n : {1, 4}) {
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<std::thread> th;
            const double s = timed([&] {
                for (int t = 1; t < n; ++t) th.emplace_back(gather_rows, src, dst, (size_t) 0, rows, t, n);
                gather_rows(src, dst, 0, rows, 0, n);
                for (std::thread& t : th) t.join();
            });
            best[n == 1 ? 0 : 1] = std::min(best[n == 1 ? 0 : 1], s);
            if (n == 1 && rep == 0) std::memcpy(one.data(), dst, one.size());
            std::printf("  n=%d rep %d: %.3f s\n", n, rep, s);
        }
    }
    if (std::memcmp(one.data(), dst, one.size()) != 0) { std::printf("  FAIL: 1-thread and 4-thread bytes differ\n"); return 1; }
    report("gather 1", out, best[0]);
    report("gather 4", out, best[1]);
    std::printf("  speedup %.2fx; destinations identical in the first %.1f MiB\n", best[0] / best[1], (double) one.size() / 1048576.0);

    std::printf("\ncontiguous 4 MiB runs (%zu runs, %.2f GB out)\n", runs.size(), (double) runnable / 1e9);
    double cbest[2] = {1e9, 1e9};
    for (int n : {1, 4}) {
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<std::thread> th;
            const double s = timed([&] {
                for (int t = 1; t < n; ++t) th.emplace_back(copy_runs, src, dst, std::cref(runs), t, n);
                copy_runs(src, dst, runs, 0, n);
                for (std::thread& t : th) t.join();
            });
            cbest[n == 1 ? 0 : 1] = std::min(cbest[n == 1 ? 0 : 1], s);
            std::printf("  n=%d rep %d: %.3f s\n", n, rep, s);
        }
    }
    report("runs 1", runnable, cbest[0]);
    report("runs 4", runnable, cbest[1]);
    std::printf("  speedup %.2fx\n", cbest[0] / cbest[1]);
    return 0;
}
