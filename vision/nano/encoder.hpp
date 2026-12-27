// Nano's Pixtral encoder with every layer split across the cards (encoder.cu).
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>

namespace pixtral {

constexpr int PATCH = 14, PATCH_DIM = 3 * PATCH * PATCH;   // a patch's values: [channel][y][x]
constexpr int WIDTH = 3072;                                // the text model's

struct Size {
    int w, h;
};

// A card's or a CUDA library's failure: its context may be lost, so the encoder is not used again
struct CardFault : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Encoder {
public:
    // every visible card takes a share; a picture has at most max_tokens merged (2 x 2) patches
    Encoder(const char* mmproj, int max_tokens);
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // a picture's merged patches' embeddings, [to.w / 28 * to.h / 28][WIDTH] in raster order, valid until the next call
    const float* encode(const uint8_t* rgb, Size from, Size to);
    const float* row_break() const;   // [WIDTH]: the text model reads it between two rows of merged patches
    // the resized, normalized patches alone, f16 [patches][PATCH_DIM]: merged patch by merged patch in raster order, each its
    // four patches (top left, top right, bottom left, bottom right)
    void patches(const uint8_t* rgb, Size from, Size to, uint16_t* out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace pixtral
