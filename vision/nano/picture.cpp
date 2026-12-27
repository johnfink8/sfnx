#include "picture.hpp"

#include <algorithm>
#include <cmath>

namespace pixtral {

constexpr int ALIGN = 2 * PATCH;

std::vector<Taps> taps(int in, int out) {
    std::vector<Taps> t(out);
    const double scale = double(in) / out;
    constexpr float a = -0.75f;
    for (int i = 0; i < out; ++i) {
        const float pos = (i + 0.5) * scale - 0.5;
        const int base = int(std::floor(pos));
        const float x = pos - base, y = 1.0f - x;
        for (int j = 0; j < 4; ++j) t[i].at[j] = std::clamp(base + j - 1, 0, in - 1);
        float* w = t[i].w;
        w[0] = a * x * y * y;
        w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
        w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
        w[3] = 1 - w[0] - w[1] - w[2];
    }
    return t;
}

Size target(int w, int h, int max_tokens) {
    const double ratio = double(std::max(w, h)) / EDGE;
    if (ratio > 1.0) {
        w = std::max(1, (int) std::nearbyint(w / ratio));
        h = std::max(1, (int) std::nearbyint(h / ratio));
    }
    const int most = max_tokens * ALIGN * ALIGN;
    const float edge = std::min(EDGE, std::max(w, h)), scale = std::min(edge / w, edge / h);
    auto up = [](float x) { return (int) std::ceil(x / (float) ALIGN) * ALIGN; };
    auto down = [](float x) { return std::max(ALIGN, (int) std::floor(x / (float) ALIGN) * ALIGN); };
    Size s{up(w * scale), up(h * scale)};
    if (s.w * s.h > most) {
        const float beta = std::sqrt((float) h * w / most);
        s = {down(w / beta), down(h / beta)};
    }
    if (s.w * s.h > most) {   // a thin picture, its short edge raised to one merged patch
        int &longer = s.w > s.h ? s.w : s.h, &shorter = s.w > s.h ? s.h : s.w;
        longer = std::max(ALIGN, most / shorter / ALIGN * ALIGN);
    }
    return s;
}

}  // namespace pixtral
