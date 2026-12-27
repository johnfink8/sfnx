// Nano's picture encoder as the server runs it (vision/sfnx_vision.cpp has the protocol):
//   sfnx-vision-nano --gpu --mmproj <mmproj.gguf> [--max-tokens N] [--model PATH] [--threads N]
// Without --max-tokens a picture may be the model's largest, as with llama.cpp: 55 x 55 merged patches.
// The server gives this encoder and the CPU fallback the same settings: --model and --threads are the fallback's alone.
// A card's failure ends the process without an answer, and the server starts it again.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "encoder.hpp"
#include "picture.hpp"
#include "wuffs-image.h"

using Clock = std::chrono::steady_clock;

namespace {

double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

int positive(const std::string& name, const std::string& v) {
    size_t end = 0;
    const int n = std::stoi(v, &end);
    if (end != v.size() || n < 1) throw std::runtime_error(name + " needs a positive number, not " + v);
    return n;
}

void write(const std::string& path, const pixtral::Encoder& enc, const float* rows, int across, int down) {
    const int n = across * down + down - 1;
    const int32_t head[5] = {0x31455653, n, n, 1, pixtral::WIDTH};
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "wb"), std::fclose);
    if (!f) throw std::runtime_error("cannot write " + path);
    bool ok = std::fwrite(head, sizeof head, 1, f.get()) == 1;
    for (int y = 0; y < down; ++y) {
        const size_t row = (size_t) across * pixtral::WIDTH;
        ok = ok && std::fwrite(rows + y * row, sizeof(float), row, f.get()) == row;
        if (y + 1 < down) ok = ok && std::fwrite(enc.row_break(), sizeof(float), pixtral::WIDTH, f.get()) == (size_t) pixtral::WIDTH;
    }
    if (std::fclose(f.release()) != 0 || !ok) throw std::runtime_error("short write to " + path);
}

}  // namespace

int main(int argc, char** argv) try {
    std::string mmproj;
    constexpr int SIDE = pixtral::EDGE / (2 * pixtral::PATCH);
    int max_tokens = SIDE * SIDE;
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") { gpu = true; continue; }
        if (i + 1 == argc) throw std::runtime_error(a + ": unknown, or needs a value");
        const std::string v = argv[++i];
        if (a == "--mmproj") mmproj = v;
        else if (a == "--max-tokens") max_tokens = positive(a, v);
        else if (a != "--model" && a != "--threads") throw std::runtime_error("unknown argument " + a);
    }
    if (mmproj.empty() || !gpu) throw std::runtime_error("needs --mmproj <mmproj.gguf> and --gpu: this encoder runs on the cards only");
    const bool trace = std::getenv("SFNX_VISION_TRACE") != nullptr;

    const auto began = Clock::now();
    pixtral::Encoder enc(mmproj.c_str(), max_tokens);
    {
        // CUDA takes the rest of its memory at the first use: now, before the engine sizes its caches
        const pixtral::Size s{2048, 2048};
        const std::vector<uint8_t> gray((size_t) s.w * s.h * 3, 128);
        enc.encode(gray.data(), s, pixtral::target(s.w, s.h, max_tokens));
    }
    std::fprintf(stderr, "sfnx-vision-nano: loaded and warmed up in %.1f s\n", ms(began, Clock::now()) / 1e3);
    std::printf("READY %d\n", pixtral::WIDTH);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line) && line != "QUIT") {
        try {
            const size_t cut = line.rfind(' ');
            if (line.rfind("ENC ", 0) != 0 || cut <= 4 || cut + 1 >= line.size()) throw std::runtime_error("expected: ENC <image> <output>");
            const std::string img = line.substr(4, cut - 4), out = line.substr(cut + 1);
            const auto t0 = Clock::now();
            std::ifstream file(img, std::ios::binary | std::ios::ate);
            const std::streamoff size = file.tellg();
            if (!file || size < 0) throw std::runtime_error("cannot open " + img);
            std::vector<unsigned char> data((size_t) size);
            file.seekg(0);
            if (!file.read(reinterpret_cast<char*>(data.data()), size)) throw std::runtime_error("cannot read all of " + img);
            pixtral::Size from{};
            const std::unique_ptr<unsigned char, void (*)(void*)> rgb(wuffs_image_load_rgb_from_memory(data.data(), data.size(), &from.w, &from.h),
                                                                      wuffs_image_free);
            if (!rgb) throw std::runtime_error("the image is damaged or of another format");
            const auto t1 = Clock::now();
            const pixtral::Size to = pixtral::target(from.w, from.h, max_tokens);
            const int across = to.w / (2 * pixtral::PATCH), down = to.h / (2 * pixtral::PATCH), n = across * down + down - 1;
            const float* rows = enc.encode(rgb.get(), from, to);
            const auto t2 = Clock::now();
            write(out, enc, rows, across, down);
            const auto t3 = Clock::now();
            std::printf("OK %d %d 1 %.0f\n", n, n, ms(t0, t3));
            if (trace)
                std::fprintf(stderr, "vision: %d x %d merged patches: read %.1f encode %.1f write %.1f ms\n", across, down, ms(t0, t1), ms(t1, t2), ms(t2, t3));
        } catch (const pixtral::CardFault& e) {
            std::fprintf(stderr, "sfnx-vision-nano: %s; ending\n", e.what());
            std::_Exit(1);
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::printf("ERR %s\n", e.what());
    std::fflush(stdout);
    return 1;
}
