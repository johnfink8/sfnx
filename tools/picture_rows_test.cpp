// picture_rows_test: the pictures file of a GENI prompt (picture_rows.hpp), whole and broken, no GPU.
//
//   bin/picture_rows_test
#include "picture_rows.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace {

constexpr int WIDTH = 6;
int failures = 0;

void expect(bool ok, const std::string& what) {
    std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

float value(int picture, int i) { return (float) (picture * 1000 + i) + 0.25f; }

std::string record(int picture, int nx, int ny, int width = WIDTH) {
    const int32_t h[5] = {0x31455653, nx * ny, nx, ny, width};
    std::string out((const char*) h, sizeof h);
    for (int i = 0; i < nx * ny * width; ++i) {
        const float v = value(picture, i);
        out.append((const char*) &v, sizeof v);
    }
    return out;
}

struct File {
    std::string path = "/tmp/picture_rows_test.XXXXXX";
    explicit File(const std::string& bytes) {
        const int fd = ::mkstemp(path.data());
        if (fd < 0 || ::write(fd, bytes.data(), bytes.size()) != (ssize_t) bytes.size()) {
            std::perror(path.c_str());
            std::exit(2);
        }
        ::close(fd);
    }
    ~File() { ::unlink(path.c_str()); }
};

void refused(const std::string& bytes, const std::string& want, const std::string& what) {
    const File f(bytes);
    std::string got = "nothing";
    try {
        const sfnx::PictureRows p(f.path, WIDTH);
    } catch (const std::runtime_error& e) {
        got = e.what();
    }
    expect(got.find(want) != std::string::npos, what);
    if (got.find(want) == std::string::npos) std::printf("    said: %s\n", got.c_str());
}

std::string with(std::string bytes, size_t word, int32_t v) {
    std::memcpy(bytes.data() + word * 4, &v, 4);
    return bytes;
}

}  // namespace

int main() {
    static_assert(!std::is_copy_constructible_v<sfnx::PictureRows> && std::is_nothrow_move_constructible_v<sfnx::PictureRows>);
    {
        // the second and third pictures start off a page's start, the third past the first page
        const int grid[3][2] = {{3, 2}, {40, 25}, {1, 1}};
        std::string bytes;
        for (int k = 0; k < 3; ++k) bytes += record(k, grid[k][0], grid[k][1]);
        sfnx::PictureRows held;
        const float* before = nullptr;
        {
            const File f(bytes);
            sfnx::PictureRows p(f.path, WIDTH);
            before = p.pictures().at(1).rows;
            held = std::move(p);
        }
        expect(held.pictures().size() == 3 && held.pictures()[1].rows == before, "three pictures, their rows where they were after a move");
        bool grids = true, rows = true;
        for (int k = 0; k < (int) held.pictures().size(); ++k) {
            const auto& p = held.pictures()[(size_t) k];
            grids &= p.nx == grid[k][0] && p.ny == grid[k][1] && p.n == p.nx * p.ny;
            for (int i = 0; i < p.n * WIDTH; ++i) rows &= p.rows[i] == value(k, i);
        }
        expect(grids, "each with its grid");
        expect(rows, "every row's values, with the file deleted since");
    }
    {
        // the server's own kind: a file in memory, opened by its descriptor's name, the descriptor closed since
        const std::string bytes = record(4, 3, 2) + record(5, 30, 20);
        const int fd = ::memfd_create("picture_rows_test", MFD_CLOEXEC);
        if (fd < 0 || ::write(fd, bytes.data(), bytes.size()) != (ssize_t) bytes.size()) {
            std::perror("memfd");
            return 2;
        }
        const sfnx::PictureRows p("/proc/" + std::to_string(::getpid()) + "/fd/" + std::to_string(fd), WIDTH);
        ::close(fd);
        bool rows = p.pictures().size() == 2;
        for (int k = 0; rows && k < 2; ++k)
            for (int i = 0; i < p.pictures()[(size_t) k].n * WIDTH; ++i) rows &= p.pictures()[(size_t) k].rows[i] == value(4 + k, i);
        expect(rows, "a file in memory: every row's values, with its descriptor closed since");
    }
    const std::string one = record(0, 3, 2), bad = "bad embeddings file (expected sfnx-vision records of width 6)";
    refused("", "is empty", "an empty file is refused");
    refused(one.substr(0, 12), bad, "a file cut inside its first header is refused");
    refused(one + one.substr(0, 19), bad, "a file cut inside a later header is refused");
    refused(one.substr(0, one.size() - 1), "short embeddings file", "a file cut inside its rows is refused");
    refused(one + one.substr(0, 20), "short embeddings file", "a header with no rows behind it is refused");
    refused(with(one, 0, 7), bad, "a record without its mark is refused");
    refused(with(one, 1, 7), bad, "a count that is not its grid's is refused");
    refused(with(with(one, 1, 0), 2, 0), bad, "a picture without cells is refused");
    refused(with(with(one, 2, -3), 3, -2), bad, "a negative grid is refused");
    refused(record(0, 3, 2, WIDTH + 1), bad, "rows of another width are refused");
    refused(with(with(with(one, 1, 0x7fffffff), 2, 0x7fffffff), 3, 1), "short embeddings file", "a count far past the file's end is refused");
    std::string missing = "nothing";
    try {
        const sfnx::PictureRows p("/nowhere/pictures.sve", WIDTH);
    } catch (const std::runtime_error& e) {
        missing = e.what();
    }
    expect(missing == "GENI: cannot open /nowhere/pictures.sve: No such file or directory", "a file that is not there is refused, with the reason");
    std::printf(failures ? "picture_rows_test: %d FAILED\n" : "picture_rows_test: all ok\n", failures);
    return failures ? 1 : 0;
}
