// The pictures of a GENI prompt, in prompt order: the file the front end names (front/src/service.rs, join_pictures),
// records of int32 'SVE1', n, nx, ny, width, then n x width floats. The file is mapped, not read: every turn of a
// conversation names all its pictures again, and only those the conversation cache does not hold have their rows read.
// Whoever writes the file must not shorten it afterwards: a row past its end ends the process (SIGBUS).
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sfnx {

class PictureRows {
public:
    struct Picture {
        int n, nx, ny;
        const float* rows;   // n x width, valid as long as the PictureRows, moved or not
    };

    PictureRows() = default;

    PictureRows(const std::string& path, int width) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        int why = errno;
        if (fd < 0) throw std::runtime_error("GENI: cannot open " + path + ": " + std::strerror(why));
        struct stat st {};
        const bool sized = ::fstat(fd, &st) == 0;
        const size_t size = sized ? (size_t) st.st_size : 0;
        void* const at = size ? ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        why = errno;
        ::close(fd);
        if (sized && !size) throw std::runtime_error("GENI: the embeddings file is empty");
        if (at == MAP_FAILED) throw std::runtime_error("GENI: cannot map " + path + ": " + std::strerror(why));
        map_ = {static_cast<const char*>(at), Unmap{size}};

        for (size_t off = 0; off < size;) {
            int32_t h[5];
            const bool whole = size - off >= sizeof h;
            if (whole) std::memcpy(h, map_.get() + off, sizeof h);
            if (!whole || h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] || h[4] != width)
                throw std::runtime_error("GENI: bad embeddings file (expected sfnx-vision records of width " + std::to_string(width) + ")");
            off += sizeof h;
            const size_t bytes = (size_t) h[1] * (size_t) width * sizeof(float);
            if (size - off < bytes) throw std::runtime_error("GENI: short embeddings file");
            pictures_.push_back({h[1], h[2], h[3], reinterpret_cast<const float*>(map_.get() + off)});
            off += bytes;
        }
    }

    const std::vector<Picture>& pictures() const { return pictures_; }

private:
    struct Unmap {
        size_t size;
        void operator()(const char* p) const { ::munmap(const_cast<char*>(p), size); }
    };
    std::unique_ptr<const char, Unmap> map_;
    std::vector<Picture> pictures_;
};

}  // namespace sfnx
