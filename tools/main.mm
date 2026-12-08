// unlimited-svg: trace a picture into SVG with the Metal runtime.
//
//   unlimited-svg trace IN -o OUT.svg [--pack DIR] [--lane q8|f16] [--max-tokens N]
//                 [--temperature T] [--seed S] [--dump DIR] [--quiet]
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "usvg.h"

static int usage() {
    fprintf(stderr,
            "usage: unlimited-svg trace IN -o OUT.svg [--pack DIR] [--lane q8|f16] [--max-tokens N]\n"
            "                     [--temperature T] [--seed S] [--dump DIR] [--quiet]\n");
    return 2;
}

static bool load_rgba(const char *path, std::vector<uint8_t> &px, int &w, int &h) {
    NSURL *url = [NSURL fileURLWithPath:@(path)];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    NSDictionary *props = (__bridge_transfer NSDictionary *)CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    const int pw = [props[(id)kCGImagePropertyPixelWidth] intValue];
    const int ph = [props[(id)kCGImagePropertyPixelHeight] intValue];
    NSDictionary *opts = @{(id)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                           (id)kCGImageSourceCreateThumbnailWithTransform: @YES,
                           (id)kCGImageSourceThumbnailMaxPixelSize: @(std::max(pw, ph))};
    CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    CFRelease(src);
    if (!img) return false;
    w = int(CGImageGetWidth(img));
    h = int(CGImageGetHeight(img));
    px.assign(size_t(w) * h * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(px.data(), w, h, 8, size_t(w) * 4, cs,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    // Over white, as the library composites transparency: the buffer is then straight and opaque.
    CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
    CGContextFillRect(ctx, CGRectMake(0, 0, w, h));
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);
    return true;
}

struct Progress {
    bool quiet;
    int last = 0;
};

static int on_progress(void *ctx, const char *bytes, size_t len, int tokens) {
    auto *p = (Progress *)ctx;
    if (!p->quiet && tokens - p->last >= 256) {
        fprintf(stderr, "\r%d tokens", tokens);
        p->last = tokens;
    }
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3 || strcmp(argv[1], "trace") != 0) return usage();
        const char *in = argv[2];
        std::string out, pack, lane, dump;
        usvg_settings st{0, -1.0f, 0};
        bool quiet = false;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
            const char *v = nullptr;
            if (a == "-o" && (v = next())) out = v;
            else if (a == "--pack" && (v = next())) pack = v;
            else if (a == "--lane" && (v = next())) lane = v;
            else if (a == "--max-tokens" && (v = next())) st.max_new_tokens = atoi(v);
            else if (a == "--temperature" && (v = next())) st.temperature = float(atof(v));
            else if (a == "--seed" && (v = next())) st.seed = uint32_t(strtoul(v, nullptr, 10));
            else if (a == "--dump" && (v = next())) dump = v;
            else if (a == "--quiet") quiet = true;
            else return usage();
        }
        if (out.empty()) return usage();
        if (pack.empty()) {
            const char *home = getenv("HOME");
            pack = std::string(home ? home : "") + "/Models/unlimited-svg-current";
        }
        if (!dump.empty()) {
            [[NSFileManager defaultManager] createDirectoryAtPath:@(dump.c_str()) withIntermediateDirectories:YES
                                                       attributes:nil error:nil];
            setenv("USVG_DUMP", dump.c_str(), 1);
        }
        std::vector<uint8_t> px;
        int w = 0, h = 0;
        if (!load_rgba(in, px, w, h)) {
            fprintf(stderr, "cannot read %s\n", in);
            return 1;
        }
        char err[512] = {0};
        usvg_session *s = nullptr;
        if (usvg_session_open(pack.c_str(), lane.empty() ? nullptr : lane.c_str(), &s, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        Progress prog{quiet};
        char *svg = nullptr;
        size_t len = 0;
        usvg_stats stats{};
        const int rc = usvg_trace_rgba8(s, px.data(), w, h, w * 4, &st, on_progress, &prog, &svg, &len, &stats, err,
                                        sizeof err);
        if (!quiet) fprintf(stderr, "\r");
        if (rc) {
            fprintf(stderr, "%s\n", err);
            usvg_session_close(s);
            return 1;
        }
        FILE *f = fopen(out.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", out.c_str());
            return 1;
        }
        fwrite(svg, 1, len, f);
        fclose(f);
        usvg_free(svg);
        const double tps = stats.decode_ms > 0 ? stats.new_tokens / (stats.decode_ms / 1000.0) : 0;
        printf("{\"prepare_ms\":%.1f,\"vision_ms\":%.1f,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,"
               "\"prompt_tokens\":%d,\"new_tokens\":%d,\"finished\":%d,\"tokens_per_s\":%.1f,"
               "\"temperature\":%.2f,\"svg_bytes\":%zu}\n",
               stats.prepare_ms, stats.vision_ms, stats.prefill_ms, stats.decode_ms, stats.prompt_tokens,
               stats.new_tokens, stats.finished, tps, stats.temperature, len);
        usvg_session_close(s);
        return 0;
    }
}
