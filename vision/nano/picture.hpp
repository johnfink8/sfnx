// How Nano's encoder sizes and resizes a picture, bit for bit as llama.cpp's mtmd does it (check.cpp compares the two).
#pragma once

#include <vector>

#include "encoder.hpp"

namespace pixtral {

constexpr int EDGE = 1540;   // the longest edge a picture is first shrunk to

// what a w x h picture is resized to: whole merged patches, at most max_tokens of them
Size target(int w, int h, int max_tokens);

// the four input positions an output position is made of along one axis, and their weights (cv2.INTER_CUBIC's)
struct Taps {
    int at[4];
    float w[4];
};
std::vector<Taps> taps(int in, int out);

}  // namespace pixtral
