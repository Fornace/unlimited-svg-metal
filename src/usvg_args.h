// Kernel argument structs, shared byte for byte by the host (src/*.mm) and shaders/usvg.metal.
#pragma once
#ifdef __METAL_VERSION__
#define USVG_U32 uint
#else
#include <cstdint>
#define USVG_U32 uint32_t
#endif

// Epilogue activations for the tensor GEMM.
#define USVG_ACT_NONE 0
#define USVG_ACT_GELU 1        // exact erf GELU (SAM)
#define USVG_ACT_QUICK_GELU 2  // x * sigmoid(1.702 x) (CLIP)

struct GemmArgs {
    int m, n, k;
    int lda;            // halves between A rows
    int ldd;            // elements between D rows (and residual rows)
    int has_bias, has_scale, has_residual, act;
};

struct NormArgs {
    int rows, cols;
    float eps;
    int in_stride, out_stride;
};

struct Im2colArgs {
    int h, w, c, oh, ow, stride;
};

struct SamAttnArgs {
    int grid;      // 128
    int heads;     // 12
    int window;    // 14 (window kernel)
    int windows;   // windows per side (10)
    float scale;
};

struct AttnArgs {      // dense attention, one query per thread, head dim 64
    int tokens, heads, ld;   // ld: halves per token row of the qkv buffer
    float scale;
    int rel;           // SAM global: add relh[KY] + relw[KX] (grid = 128)
    int grid;
};

struct LmArgs {
    int tokens;        // rows in this pass
    int pos0;          // position of the first row
    int layer;
    int max_ctx;       // positions per head in the KV cache
    float eps;
};

struct GemvArgs {
    int rows, cols;
    int has_residual;
};

struct DecodeArgs {
    int pos;           // position of the token being decoded
    int step;          // index into the token ring of the token being decoded
    int layer;
    int max_ctx;
    int chunks;        // attention partial chunks
    float temperature;
    USVG_U32 seed;
    int top_k;         // sampling draws from the top_k logits
};

struct RouteArgs {
    int tokens, experts, top_k, cols;
};

struct MoeArgs {
    int tokens;        // decode: 1
    int inter;         // routed expert width (896)
    int shared_inter;  // shared expert width (1792)
    int cols;          // hidden (1280)
    int top_k;
};
