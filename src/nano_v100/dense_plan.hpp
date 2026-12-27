#pragma once
inline int dense_rows(int rows, int cols, int window) {
    if (rows == 512 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 1};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 640 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 1};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 768 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 1};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 1280 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 1};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 1344 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 1376 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 1536 && cols == 3072) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 512) {
        constexpr int widths[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 768) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 1, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 1280) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 1344) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 1376) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 1536) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 1, 1, 4, 2, 1, 1, 2, 1, 1, 1, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 4096) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 4, 4, 4, 1, 1, 4, 4, 4, 4, 2, 1};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 3072 && cols == 6144) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 1};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 4096 && cols == 3072) {
        constexpr int widths[] = {2, 2, 2, 1, 4, 2, 4, 2, 4, 4, 4, 4, 4, 4, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 6176 && cols == 3072) {
        constexpr int widths[] = {2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }

    // two cards' 9264 x 3072 (GDP input, 12 heads): the three-card 6176 x 3072 plan scaled to 1.5x rows
    if (rows == 9264 && cols == 3072) {
        constexpr int widths[] = {2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    // two cards' 6144 x 3072 (dense FFN up): nearly the three-card 6176 x 3072 shape, same plan
    if (rows == 6144 && cols == 3072) {
        constexpr int widths[] = {2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 87380 && cols == 3072) {
        constexpr int widths[] = {1, 1, 2, 1, 4, 4, 1, 4, 4, 1, 4, 4, 4, 4, 1, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    if (rows == 87382 && cols == 3072) {
        constexpr int widths[] = {1, 1, 2, 1, 4, 4, 1, 4, 4, 1, 4, 4, 4, 4, 1, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    // two cards' output heads: the whole vocabulary over two cards, as the three-card heads' plan
    if (rows == 131072 && cols == 3072) {
        constexpr int widths[] = {1, 1, 2, 1, 4, 4, 1, 4, 4, 1, 4, 4, 4, 4, 1, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    // two cards' 2048 x 3072 (MQA query, shared expert up): two rows a warp from window 3
    if (rows == 2048 && cols == 3072) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 2, 1, 2, 1, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    // two cards' 3072 x 2048 (MQA output, shared expert down)
    if (rows == 3072 && cols == 2048) {
        constexpr int widths[] = {1, 1, 2, 2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 1, 2, 2};
        return window >= 1 && window <= 16 ? widths[window - 1] : 0;
    }
    return 0;
}
