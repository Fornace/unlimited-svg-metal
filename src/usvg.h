// unlimited-svg-metal: picture to SVG with baidu/Unlimited-SVG on Metal.
//
// A session maps one release (weights, vocab.bin, generation.json, usvg.metallib) and keeps its
// pipelines and buffers between calls; it is not thread safe. Every call returns 0 on success
// and writes a message into err otherwise.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct usvg_session usvg_session;

typedef struct {
    int max_new_tokens;   // 0: the card's max_new_tokens
    float temperature;    // < 0: the card's temperature for this kind of picture; 0: greedy
    uint32_t seed;
} usvg_settings;

typedef struct {
    double prepare_ms, vision_ms, prefill_ms, decode_ms;
    int prompt_tokens;
    int new_tokens;
    int finished;         // 1: the model closed the drawing (EOS); 0: budget or stop
    float temperature;    // the temperature decoding used
    // The picture's rectangle as fractions of the model's square canvas (the padding is outside).
    double content_x, content_y, content_w, content_h;
} usvg_stats;

// Newly decoded bytes (not necessarily whole UTF-8 sequences) and the token count so far.
// Return nonzero to stop decoding.
typedef int (*usvg_progress)(void *ctx, const char *bytes, size_t len, int tokens);

// dir holds generation.json, vocab.bin, usvg.metallib and weights-<lane>.safetensors;
// lane NULL picks the card's "lane".
int usvg_session_open(const char *dir, const char *lane, usvg_session **out, char *err, size_t err_len);
void usvg_session_close(usvg_session *s);
uint64_t usvg_session_weights_bytes(const usvg_session *s);

// Straight (unpremultiplied) sRGB RGBA8; transparent pixels are composited over white.
// *svg receives the drawing framed to the picture (width and height of the input, viewBox on
// the picture's rectangle), with any element left open closed. Free it with usvg_free.
int usvg_trace_rgba8(usvg_session *s, const uint8_t *rgba, int width, int height, int stride,
                     const usvg_settings *settings, usvg_progress progress, void *ctx,
                     char **svg, size_t *svg_len, usvg_stats *stats, char *err, size_t err_len);

// A renderable document from a decoded prefix: cut after the last complete tag, close every
// open element, then frame like usvg_trace_rgba8 on the stats' content rectangle (width/height 0
// keeps the model's canvas). Returns nonzero while no element is complete.
int usvg_finish_svg(const char *text, size_t len, double x, double y, double w, double h,
                    int width, int height, char **svg, size_t *svg_len);

// The picture's rectangle in the model's canvas for a width x height input, as fractions:
// what usvg_stats reports, available before tracing for usvg_finish_svg.
void usvg_placement(int width, int height, double *x, double *y, double *w, double *h);

void usvg_free(void *p);

#ifdef __cplusplus
}
#endif
