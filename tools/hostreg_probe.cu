// What pinning host memory costs a process, in the two shapes the loader could use it:
//
//   memfd      a memfd of GIB GiB, filled, then mapped a second time and registered (portable, mapped: every card's
//              context) as another process would have it. Needs one card's context.
//   --file     the real shard: mmap(PROT_READ, MAP_SHARED) of a GGUF, page cache warm, registered with
//              cudaHostRegisterReadOnly. This is the cost of the loader pinning its mapping and DMA'ing straight out of
//              the page cache instead of staging it through a pinned ring.
//
// Both print GB/s of the range and ns per 4 KiB page; the loader's break-even (R1) is 32 GB/s, i.e. 128 ns a page.
//
//   nvcc -O3 -arch=sm_70 -o bin/hostreg_probe tools/hostreg_probe.cu
//   bin/hostreg_probe 16
//   CUDA_VISIBLE_DEVICES=1 bin/hostreg_probe --file /home/joe/models/nemochonk/NemoChonk-...-00001-of-00002.gguf --bytes 8
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// every 4 KiB page resident in the page cache? mincore's vec is 0 for a resident page, 1 for one that is not.
static void residency(const void* p, size_t n) {
    const size_t pages = n / 4096;
    std::vector<unsigned char> vec(pages);
    if (mincore((void*) p, n, vec.data()) != 0) { std::perror("mincore"); return; }
    size_t res = 0;
    for (unsigned char v : vec) res += (v & 1) != 0;   // bit 0 set: resident
    std::printf("  resident %.1f%% of %.2f GB (%zu of %zu pages)\n", 100.0 * (double) res / (double) pages,
                (double) n / 1e9, res, pages);
}

static int attrs() {
    int ro = 0, hr = 0;
    if (cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, 0) != cudaSuccess) {
        std::printf("  (no device 0: %s)\n", cudaGetErrorString(cudaGetLastError()));
    }
    cudaDeviceGetAttribute(&hr, cudaDevAttrHostRegisterSupported, 0);
    std::printf("  cudaHostRegister %s, cudaHostRegisterReadOnly %s\n", hr ? "supported" : "NOT supported",
                ro ? "supported" : "NOT supported");
    return ro && hr;
}

static int file_mode(const char* path, double gib, bool no_cuda) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) { std::perror(path); return 1; }
    struct stat st {};
    if (fstat(fd, &st) != 0) { std::perror("fstat"); return 1; }
    size_t bytes = (size_t) st.st_size;
    if (gib > 0 && (size_t) (gib * (1ull << 30)) < bytes) bytes = (size_t) (gib * (1ull << 30));
    bytes &= ~(size_t) 4095;
    auto t = std::chrono::steady_clock::now();
    void* p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { std::perror("mmap"); return 1; }
    std::printf("%s: %.2f GB read-only mapping in %.3f s\n", path, (double) bytes / 1e9, since(t));
    ::close(fd);
    madvise(p, bytes, MADV_WILLNEED);
    t = std::chrono::steady_clock::now();
    volatile unsigned long sum = 0;
    for (size_t i = 0; i < bytes; i += 4096) sum += ((const unsigned char*) p)[i];
    (void) sum;
    std::printf("  page cache warm in %.2f s (%.1f GB/s of faults)\n", since(t), (double) bytes / 1e9 / since(t));
    residency(p, bytes);
    const size_t pages = bytes / 4096;
    // mlock is the pin's own page work (page-table walk, refcount; no DMA mapping), and the floor of any
    // cudaHostRegister. RLIMIT_MEMLOCK is far below a shard, so time the largest chunk it allows, 64 times.
    struct rlimit rl {};
    getrlimit(RLIMIT_MEMLOCK, &rl);
    size_t chunk = rl.rlim_cur == RLIM_INFINITY ? bytes : std::min(bytes, (size_t) rl.rlim_cur / 2);
    chunk &= ~(size_t) 4095;
    if (chunk == 0) chunk = 4096;
    t = std::chrono::steady_clock::now();
    int ml = 0;
    constexpr int kRounds = 64;
    for (int i = 0; i < kRounds && ml == 0; ++i) {
        ml = mlock(p, chunk);
        if (ml == 0) munlock(p, chunk);
    }
    const double mls = since(t) / kRounds;
    if (ml == 0)
        std::printf("mlock %.1f MiB: %.1f ns/page (rlimit %.1f MiB; a pin also maps the range for the device)\n",
                    (double) chunk / 1048576.0, mls * 1e9 / (double) (chunk / 4096), (double) rl.rlim_cur / 1048576.0);
    else
        std::printf("mlock: %s\n", std::strerror(errno));
    if (!no_cuda && !attrs()) { munmap(p, bytes); return 0; }
    if (no_cuda) { std::printf("  (--no-cuda: register not timed)\n"); munmap(p, bytes); return 0; }

    t = std::chrono::steady_clock::now();
    const cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
    const double s = since(t);
    if (e != cudaSuccess) {
        std::printf("cudaHostRegisterReadOnly: %s\n", cudaGetErrorString(e));
        munmap(p, bytes);
        return 1;
    }
    std::printf("cudaHostRegisterReadOnly: %.2f GB in %.2f s = %.1f GB/s, %.1f ns/page\n", (double) bytes / 1e9, s,
                (double) bytes / 1e9 / s, s * 1e9 / (double) pages);
    t = std::chrono::steady_clock::now();
    cudaHostUnregister(p);
    std::printf("unregister in %.2f s\n", since(t));
    munmap(p, bytes);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 2 && std::strcmp(argv[1], "--file") == 0) {
        double gib = 0;   // GiB to map and pin; 0 is the whole shard
        bool no_cuda = false;
        for (int i = 3; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bytes") == 0 && i + 1 < argc) gib = std::atof(argv[++i]);
            else if (std::strcmp(argv[i], "--no-cuda") == 0) no_cuda = true;
            else gib = std::atof(argv[i]);
        }
        return file_mode(argv[2], gib, no_cuda);
    }
    const size_t bytes = (size_t) (argc > 1 ? std::atof(argv[1]) : 16) * (1ull << 30);
    const int fd = memfd_create("hostreg_probe", 0);
    if (fd < 0 || ftruncate(fd, (off_t) bytes) != 0) { std::perror("memfd"); return 1; }
    auto t = std::chrono::steady_clock::now();
    void* a = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (a == MAP_FAILED) { std::perror("mmap"); return 1; }
    std::memset(a, 1, bytes);
    std::printf("filled %.1f GiB in %.2f s\n", bytes / 1073741824.0, since(t));
    // a second mapping of the same pages, as another process would have
    t = std::chrono::steady_clock::now();
    void* b = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (b == MAP_FAILED) { std::perror("mmap 2"); return 1; }
    std::printf("second mapping (populated) in %.2f s\n", since(t));
    attrs();
    cudaFree(nullptr);
    for (int d = 0; d < 3; ++d) { cudaSetDevice(d); cudaFree(nullptr); }
    cudaSetDevice(0);
    t = std::chrono::steady_clock::now();
    const cudaError_t e = cudaHostRegister(b, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
    std::printf("cudaHostRegister: %s in %.2f s (%.1f GiB/s)\n", cudaGetErrorString(e), since(t), bytes / 1073741824.0 / since(t));
    void* dp = nullptr;
    cudaHostGetDevicePointer(&dp, b, 0);
    std::printf("device pointer %s the host pointer\n", dp == b ? "equals" : "differs from");
    t = std::chrono::steady_clock::now();
    cudaHostUnregister(b);
    std::printf("unregister in %.2f s\n", since(t));
    return 0;
}
