// The model's global view, as the reference prepares it: PIL ImageOps.pad to a square with
// bicubic resampling (Pillow's fixed-point 8-bit path, horizontal pass first) on gray, then
// (x / 255 - 0.5) / 0.5 into CHW floats. Transparent pixels are composited over white first.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace usvg {

struct Placement {   // the picture's rectangle inside the padded square, in pixels
    int x = 0, y = 0, w = 0, h = 0;
};

namespace detail {

constexpr int kPrecision = 32 - 8 - 2;

inline double bicubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

struct Coeffs {
    int ksize = 0;
    std::vector<int> bounds;   // (xmin, count) per output pixel
    std::vector<int32_t> k;    // fixed point
};

inline Coeffs coeffs(int in_size, int out_size) {
    Coeffs c;
    const double scale = double(in_size) / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filterscale;
    c.ksize = int(std::ceil(support)) * 2 + 1;
    c.bounds.resize(size_t(out_size) * 2);
    c.k.assign(size_t(out_size) * c.ksize, 0);
    std::vector<double> kk(c.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            kk[x] = bicubic((x + xmin - center + 0.5) * ss);
            ww += kk[x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double w = ww != 0.0 ? kk[x] / ww : kk[x];
            c.k[size_t(xx) * c.ksize + x] =
                w < 0 ? int(-0.5 + w * (1 << kPrecision)) : int(0.5 + w * (1 << kPrecision));
        }
        c.bounds[xx * 2] = xmin;
        c.bounds[xx * 2 + 1] = xmax;
    }
    return c;
}

inline uint8_t clip8(int64_t v) {
    v >>= kPrecision;
    return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v);
}

// RGB, 3 bytes per pixel.
inline std::vector<uint8_t> resize(const std::vector<uint8_t> &in, int w, int h, int ow, int oh) {
    if (ow == w && oh == h) return in;
    const Coeffs ch = coeffs(w, ow), cv = coeffs(h, oh);
    const int y_first = cv.bounds[0];
    const int y_last = cv.bounds[size_t(oh) * 2 - 2] + cv.bounds[size_t(oh) * 2 - 1];
    std::vector<uint8_t> tmp;
    const uint8_t *src = in.data();
    int rows_off = 0;
    if (ow != w) {
        const int th = y_last - y_first;
        tmp.resize(size_t(ow) * th * 3);
        for (int y = 0; y < th; ++y) {
            const uint8_t *row = in.data() + size_t(y + y_first) * w * 3;
            for (int xx = 0; xx < ow; ++xx) {
                const int xmin = ch.bounds[xx * 2], n = ch.bounds[xx * 2 + 1];
                const int32_t *k = &ch.k[size_t(xx) * ch.ksize];
                for (int c = 0; c < 3; ++c) {
                    int64_t s = 1 << (kPrecision - 1);
                    for (int x = 0; x < n; ++x) s += int64_t(row[(x + xmin) * 3 + c]) * k[x];
                    tmp[(size_t(y) * ow + xx) * 3 + c] = clip8(s);
                }
            }
        }
        src = tmp.data();
        rows_off = y_first;
    }
    if (oh == h) return tmp;
    std::vector<uint8_t> out(size_t(ow) * oh * 3);
    for (int yy = 0; yy < oh; ++yy) {
        const int ymin = cv.bounds[yy * 2] - rows_off, n = cv.bounds[yy * 2 + 1];
        const int32_t *k = &cv.k[size_t(yy) * cv.ksize];
        for (int xx = 0; xx < ow; ++xx)
            for (int c = 0; c < 3; ++c) {
                int64_t s = 1 << (kPrecision - 1);
                for (int y = 0; y < n; ++y) s += int64_t(src[(size_t(y + ymin) * ow + xx) * 3 + c]) * k[y];
                out[(size_t(yy) * ow + xx) * 3 + c] = clip8(s);
            }
    }
    return out;
}

// Python's round(): halves to even.
inline int round_half_even(double v) {
    const double r = std::nearbyint(v);   // default rounding mode is to nearest even
    return int(r);
}

}  // namespace detail

inline Placement place(int width, int height, int size) {
    if (width == height) return {0, 0, size, size};
    if (width > height) {
        const int nh = detail::round_half_even(double(height) / width * size);
        return {0, detail::round_half_even((size - nh) * 0.5), size, nh};
    }
    const int nw = detail::round_half_even(double(width) / height * size);
    return {detail::round_half_even((size - nw) * 0.5), 0, nw, size};
}

// rgba: straight RGBA8. out: 3 x size x size floats.
inline Placement prepare_rgba8(const uint8_t *rgba, int width, int height, int stride, int size, int pad,
                               float *out) {
    std::vector<uint8_t> rgb(size_t(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        const uint8_t *row = rgba + size_t(y) * stride;
        for (int x = 0; x < width; ++x) {
            const int a = row[x * 4 + 3];
            for (int c = 0; c < 3; ++c)   // over white
                rgb[(size_t(y) * width + x) * 3 + c] = uint8_t((row[x * 4 + c] * a + 255 * (255 - a) + 127) / 255);
        }
    }
    const Placement p = place(width, height, size);
    const std::vector<uint8_t> fit = detail::resize(rgb, width, height, p.w, p.h);
    const size_t plane = size_t(size) * size;
    const float padv = (float(pad) / 255.0f - 0.5f) / 0.5f;
    for (size_t i = 0; i < 3 * plane; ++i) out[i] = padv;
    for (int y = 0; y < p.h; ++y)
        for (int x = 0; x < p.w; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = float(fit[(size_t(y) * p.w + x) * 3 + c]) / 255.0f;
                out[c * plane + size_t(y + p.y) * size + (x + p.x)] = (v - 0.5f) / 0.5f;
            }
    return p;
}

// True for flat graphics (diagrams, charts, logos, UI): at least 90% of the picture, averaged to
// about 256 px on its long side and composited over white, falls in its 8 most common colors at
// 4 bits per channel. Photos, renders and gradient art measure 20 to 86%.
inline bool is_graphic(const uint8_t *rgba, int width, int height, int stride) {
    const int block = std::max(1, (std::max(width, height) + 255) / 256);
    std::vector<int> count(4096, 0);
    int cells = 0;
    for (int by = 0; by < height; by += block)
        for (int bx = 0; bx < width; bx += block) {
            double sum[3] = {0, 0, 0};
            int n = 0;
            for (int y = by; y < std::min(height, by + block); ++y)
                for (int x = bx; x < std::min(width, bx + block); ++x, ++n) {
                    const uint8_t *p = rgba + size_t(y) * stride + size_t(x) * 4;
                    for (int c = 0; c < 3; ++c) sum[c] += (p[c] * p[3] + 255.0 * (255 - p[3])) / 255.0;
                }
            int key = 0;
            for (int c = 0; c < 3; ++c) key = (key << 4) | (std::min(255, int(sum[c] / n + 0.5)) >> 4);
            ++count[key];
            ++cells;
        }
    std::partial_sort(count.begin(), count.begin() + 8, count.end(), std::greater<int>());
    int top = 0;
    for (int i = 0; i < 8; ++i) top += count[i];
    return top >= 0.9 * cells;
}

}  // namespace usvg
