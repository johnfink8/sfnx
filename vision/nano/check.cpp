// The pictures' sizes and resize against llama.cpp's mtmd: the target size of every shape tried, and every pixel of random
// pictures, rounded to f16. nano_vision_check <mmproj.gguf>, on idle cards.
#include <cstdio>
#include <random>

#include "encoder.hpp"
#include "mtmd-image.cpp"
#include "picture.hpp"

int main(int argc, char** argv) try {
    if (argc != 2) return std::fprintf(stderr, "usage: nano_vision_check <mmproj.gguf>\n"), 2;
    constexpr int MERGED = 2 * pixtral::PATCH;
    mtmd_hparams hp;
    hp.patch_size = pixtral::PATCH;
    hp.n_merge = 2;
    hp.image_longest_edge = 1540;
    hp.image_round_half_even = true;
    hp.image_resize_algo = static_cast<resize_algo>(RESIZE_ALGO_BICUBIC | RESIZE_ALGO_FLAG_OPENCV);
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, sd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    std::copy_n(mean, 3, hp.image_mean);
    std::copy_n(sd, 3, hp.image_std);

    std::mt19937 rng(1);
    long sizes = 0, pictures = 0;
    auto size_ok = [&](int w, int h, int most) {
        hp.image_max_pixels = most * MERGED * MERGED;
        const mtmd_image_size a = mtmd_image_preprocessor_longest_edge::get_target_size(hp, {w, h});
        const pixtral::Size b = pixtral::target(w, h, most);
        ++sizes;
        if (a.width == b.w && a.height == b.h) return true;
        std::printf("%d x %d, at most %d tokens: mtmd %d x %d, here %d x %d\n", w, h, most, a.width, a.height, b.w, b.h);
        return false;
    };
    for (int most : {1, 16, 100, 256, 768, 1024, 2000, 3025}) {
        for (int w = 1; w <= 2200; w += 3)
            for (int h = 1; h <= 2200; h += 3)
                if (!size_ok(w, h, most)) return 1;
        for (int i = 0; i < 200000; ++i)
            if (!size_ok(1 + rng() % 12000, 1 + rng() % 12000, most)) return 1;
    }

    // the last at 256 tokens comes to 1568 x 112, longer than EDGE
    const int shapes[][3] = {{1024, 1920, 1080}, {1024, 1080, 1920}, {1024, 896, 896}, {1024, 28, 28}, {1024, 1, 1}, {1024, 3000, 17},
                             {1024, 640, 480}, {1024, 333, 777}, {1024, 4032, 3024}, {1024, 13000, 13000}, {1024, 40000, 300},
                             {1024, 300, 40000}, {3025, 2000, 2000}, {16, 40000, 300}, {256, 1429, 113}};
    std::unique_ptr<pixtral::Encoder> enc;
    int most = 0;
    for (const auto& s : shapes) {
        const int w = s[1], h = s[2];
        if (s[0] != most) enc.reset(), enc = std::make_unique<pixtral::Encoder>(argv[1], most = s[0]);
        std::vector<unsigned char> rgb((size_t) w * h * 3);
        for (auto& v : rgb) v = (unsigned char) rng();
        mtmd_image_u8 img;
        img.set_size({w, h}, false);
        img.cpy_buf(rgb);
        const pixtral::Size to = pixtral::target(w, h, most);
        mtmd_image_f32 want;
        want.resize_bicubic_opencv(img, {to.w, to.h});
        want.normalize(hp.image_mean, hp.image_std);
        std::vector<uint16_t> got((size_t) to.w * to.h * 3);
        enc->patches(rgb.data(), {w, h}, to, got.data());
        const int pw = to.w / pixtral::PATCH, across = pw / 2;
        for (int y = 0; y < to.h; ++y)
            for (int x = 0; x < to.w; ++x)
                for (int c = 0; c < 3; ++c) {
                    const int px = x / pixtral::PATCH, py = y / pixtral::PATCH;
                    const size_t patch = (size_t) (py / 2 * across + px / 2) * 4 + py % 2 * 2 + px % 2;
                    const uint16_t a = ggml_fp32_to_fp16(want.get_ro_buf()[((size_t) y * to.w + x) * 3 + c]);
                    const uint16_t b = got[patch * pixtral::PATCH_DIM + c * pixtral::PATCH * pixtral::PATCH + y % pixtral::PATCH * pixtral::PATCH + x % pixtral::PATCH];
                    if (a != b) {
                        std::printf("%d x %d: pixel (%d, %d, %d): mtmd %04x, here %04x\n", w, h, x, y, c, a, b);
                        return 1;
                    }
                }
        ++pictures;
    }
    std::printf("the same as mtmd: %ld sizes, every pixel of %ld pictures\n", sizes, pictures);
} catch (const std::exception& e) {
    std::printf("%s\n", e.what());
    return 1;
}
