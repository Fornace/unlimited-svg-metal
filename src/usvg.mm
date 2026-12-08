// Host runtime for unlimited-svg-metal. See src/usvg.h for the C ABI.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "usvg.h"
#include "usvg_args.h"
#include "svg_text.h"
#include "image_prep.h"

namespace {

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Fail : std::runtime_error {
    using std::runtime_error::runtime_error;
};
[[noreturn]] static void fail(const std::string &m) { throw Fail(m); }

// ---------------------------------------------------------------------------------------------
// Weight pack: one mapped safetensors file bound as one Metal buffer.
// ---------------------------------------------------------------------------------------------

struct Tensor {
    size_t offset = 0, bytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct Pack {
    void *map = nullptr;
    size_t map_bytes = 0, file_bytes = 0, data_start = 0;
    id<MTLBuffer> buf = nil;
    std::unordered_map<std::string, Tensor> tensors;
    std::string lane;

    ~Pack() {
        buf = nil;
        if (map) munmap(map, map_bytes);
    }

    void open(id<MTLDevice> dev, const std::string &path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) fail("cannot open " + path);
        struct stat st{};
        fstat(fd, &st);
        file_bytes = size_t(st.st_size);
        const size_t page = size_t(getpagesize());
        map_bytes = (file_bytes + page - 1) / page * page;
        // Shared read-only mapping: GPU residency wires the page cache pages, nothing is copied.
        map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { map = nullptr; fail("cannot map " + path); }
        uint64_t header_len = 0;
        memcpy(&header_len, map, 8);
        data_start = 8 + header_len;
        NSData *json = [NSData dataWithBytesNoCopy:(char *)map + 8 length:header_len freeWhenDone:NO];
        NSDictionary *header = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
        if (![header isKindOfClass:NSDictionary.class]) fail("unreadable weights header in " + path);
        for (NSString *key in header) {
            NSDictionary *v = header[key];
            if ([key isEqualToString:@"__metadata__"]) {
                lane = [v[@"lane"] UTF8String] ?: "";
                continue;
            }
            Tensor t;
            t.dtype = [v[@"dtype"] UTF8String];
            for (NSNumber *n in v[@"shape"]) t.shape.push_back(n.longLongValue);
            NSArray *off = v[@"data_offsets"];
            t.offset = [off[0] unsignedLongLongValue];
            t.bytes = [off[1] unsignedLongLongValue] - t.offset;
            tensors[key.UTF8String] = t;
        }
        buf = [dev newBufferWithBytesNoCopy:map length:map_bytes
                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                deallocator:nil];
        if (!buf) fail("cannot bind " + path + " as a Metal buffer");
    }

    const Tensor *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const Tensor &get(const std::string &name) const {
        auto *t = find(name);
        if (!t) fail("weights lack " + name);
        return *t;
    }
    size_t off(const std::string &name) const { return data_start + get(name).offset; }
};

// ---------------------------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------------------------

struct Bind {
    id<MTLBuffer> buf = nil;
    size_t off = 0;
    const void *bytes = nullptr;
    size_t len = 0;
};
static Bind B(id<MTLBuffer> b, size_t off = 0) { return {b, off, nullptr, 0}; }
template <class T> static Bind V(const T &v) { return {nil, 0, &v, sizeof(T)}; }
static const Bind NIL = {nil, 0, nullptr, 0};

struct Weight {     // a matrix in the pack: values plus its scales (none for F16)
    size_t w = 0, s = 0;
    bool q = false;    // INT8, one F32 scale per row
    bool q4 = false;   // INT4, one F16 scale per group of 32
    const char *suffix() const { return q4 ? "q4" : q ? "q" : "h"; }
    bool scaled() const { return q || q4; }
};

struct Session {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes;
    Pack pack;
    bool q8 = false;

    // card
    int image_size = 2048, grid = 32, eos = 1, context = 32768, max_new = 30000, bos = 0, image_token = 0;
    float graphics_temperature = 0.0f, photos_temperature = 0.0f;  // the card's, by kind of picture
    int top_k = 50;
    std::vector<int> after;
    std::vector<uint32_t> vocab_off;
    std::string vocab_bytes;

    int prompt_tokens() const { return 1 + (grid * (grid + 1) + 1) + int(after.size()); }

    // command recording. Buffers are untracked, so consecutive command buffers would overlap on the
    // GPU: each one waits for the event its predecessor signals.
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLEvent> order = nil;
    uint64_t submitted = 0;

    std::unordered_map<std::string, id<MTLBuffer>> scratch;

    id<MTLBuffer> buf(const char *name, size_t bytes) {
        auto it = scratch.find(name);
        if (it != scratch.end() && it->second.length >= bytes) return it->second;
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                           options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!b) fail(std::string("cannot allocate ") + name);
        b.label = [NSString stringWithUTF8String:name];
        scratch[name] = b;
        return b;
    }

    id<MTLComputePipelineState> pipe(const std::string &name) {
        auto it = pipes.find(name);
        if (it != pipes.end()) return it->second;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (!fn) fail("metallib lacks " + name);
        NSError *e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) fail("pipeline " + name + ": " + std::string(e.localizedDescription.UTF8String));
        pipes[name] = p;
        return p;
    }

    void begin() {
        if (!order) order = [dev newEvent];
        cb = [queue commandBufferWithUnretainedReferences];
        if (submitted) [cb encodeWaitForEvent:order value:submitted];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    id<MTLCommandBuffer> submit() {
        [enc endEncoding];
        [cb encodeSignalEvent:order value:++submitted];
        [cb commit];
        id<MTLCommandBuffer> done = cb;
        enc = nil;
        cb = nil;
        return done;
    }
    void finish() {
        id<MTLCommandBuffer> c = submit();
        [c waitUntilCompleted];
        if (c.error) fail(std::string("GPU: ") + c.error.localizedDescription.UTF8String);
    }

    // Threadgroups (gx, gy, gz) of (tx, ty, tz) threads; bindings at indices 0, 1, ...
    void run(const std::string &kernel, MTLSize groups, MTLSize threads, std::initializer_list<Bind> binds,
             size_t tg_mem = 0) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pipe(kernel)];
        NSUInteger i = 0;
        for (const Bind &b : binds) {
            if (b.bytes) [enc setBytes:b.bytes length:b.len atIndex:i];
            else [enc setBuffer:b.buf offset:b.off atIndex:i];
            ++i;
        }
        if (tg_mem) [enc setThreadgroupMemoryLength:(tg_mem + 15) / 16 * 16 atIndex:0];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    }

    // ---- weights ----
    Bind W(const std::string &name) { return B(pack.buf, pack.off(name)); }
    Weight matrix(const std::string &name) {
        Weight m;
        if (pack.find(name + ".q4")) {
            m.q4 = true;
            m.w = pack.off(name + ".q4");
            m.s = pack.off(name + ".g");
        } else if (pack.find(name + ".q")) {
            m.q = true;
            m.w = pack.off(name + ".q");
            m.s = pack.off(name + ".s");
        } else {
            m.w = pack.off(name);
        }
        return m;
    }

    // D = act(A . W^T (* scale) + bias) + residual
    // D = act(A . W^T (* row scale) + bias) + residual; W is F16 or INT8 rows in `wb`.
    void gemm(id<MTLBuffer> A, size_t a_off, int m, int n, int k, id<MTLBuffer> wb, size_t w_off, bool w_q,
              size_t s_off, const Bind &bias, id<MTLBuffer> D, size_t d_off, bool d_half, bool residual,
              int act = USVG_ACT_NONE) {
        GemmArgs g{m, n, k, k, n, bias.buf != nil ? 1 : 0, w_q ? 1 : 0, residual ? 1 : 0, act};
        std::string name = std::string("gemm_h_") + (w_q ? "q_" : "h_") + (d_half ? "h" : "f");
        run(name, MTLSizeMake((n + 127) / 128, (m + 31) / 32, 1), MTLSizeMake(128, 1, 1),
            {V(g), B(A, a_off), B(wb, w_off), bias, w_q ? B(pack.buf, s_off) : NIL,
             residual ? B(D, d_off) : NIL, B(D, d_off)});
    }
    void gemm_w(id<MTLBuffer> A, int m, int n, int k, const Weight &w, id<MTLBuffer> D, bool d_half, bool residual) {
        gemm(A, 0, m, n, k, pack.buf, w.w, w.q, w.s, NIL, D, 0, d_half, residual);
    }
    // vision GEMM with F16 weights and F32 bias
    void vgemm(id<MTLBuffer> A, int m, int n, int k, const std::string &w, const char *bias,
               id<MTLBuffer> D, bool d_half, bool residual, int act = USVG_ACT_NONE) {
        gemm(A, 0, m, n, k, pack.buf, pack.off(w), false, 0, bias ? W(bias) : NIL, D, 0, d_half, residual, act);
    }
    // one expert's rows of a stacked expert matrix: F16/INT8 in place, INT4 expanded to F16 first
    void expert_gemm(id<MTLBuffer> A, size_t a_off, int m, int n, int k, const Weight &w, int e,
                     id<MTLBuffer> D, size_t d_off) {
        if (w.q4) {
            id<MTLBuffer> deq = buf("lm.deq", size_t(n) * k * 2);
            const int shape[2] = {n, k};
            run("dequant_q4", MTLSizeMake((k / 2 + 255) / 256, n, 1), MTLSizeMake(256, 1, 1),
                {B(pack.buf, w.w + size_t(e) * n * k / 2), B(pack.buf, w.s + size_t(e) * n * (k / 32) * 2), B(deq), V(shape)});
            gemm(A, a_off, m, n, k, deq, 0, false, 0, NIL, D, d_off, false, false);
            return;
        }
        gemm(A, a_off, m, n, k, pack.buf, w.w + size_t(e) * n * k * (w.q ? 1 : 2), w.q, w.s + size_t(e) * n * 4,
             NIL, D, d_off, false, false);
    }
    Bind scales(const Weight &w) { return w.scaled() ? B(pack.buf, w.s) : NIL; }

    void layernorm(id<MTLBuffer> x, int rows, int cols, const std::string &p, float eps,
                   id<MTLBuffer> out_h, id<MTLBuffer> out_f) {
        NormArgs a{rows, cols, eps, cols, cols};
        run("layernorm", MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1),
            {V(a), B(x), W(p + ".w"), W(p + ".b"), out_h ? B(out_h) : NIL, out_f ? B(out_f) : NIL});
    }
    void rmsnorm(id<MTLBuffer> x, size_t x_off, int rows, const std::string &w, id<MTLBuffer> out_h,
                 id<MTLBuffer> out_f) {
        NormArgs a{rows, 1280, 1e-6f, 1280, 1280};
        run("rmsnorm", MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1),
            {V(a), B(x, x_off), W(w), out_h ? B(out_h) : NIL, out_f ? B(out_f) : NIL});
    }
};

// ---------------------------------------------------------------------------------------------
// Vision encoder: 2048 x 2048 normalized CHW -> projected image features [1024][1280]
// ---------------------------------------------------------------------------------------------

static void encode_vision(Session &S, id<MTLBuffer> img, id<MTLBuffer> proj_out,
                          id<MTLBuffer> sam_dump, id<MTLBuffer> clip_dump) {
    const int N = 16384, C = 768;
    id<MTLBuffer> patches = S.buf("v.patches", size_t(N) * C * 2);
    id<MTLBuffer> x = S.buf("v.x", size_t(N) * C * 4);
    id<MTLBuffer> xn = S.buf("v.xn", size_t(N) * C * 2);
    id<MTLBuffer> qkv = S.buf("v.qkv", size_t(N) * 3 * C * 2);
    id<MTLBuffer> att = S.buf("v.att", size_t(N) * C * 2);
    id<MTLBuffer> hid = S.buf("v.hid", size_t(N) * 4 * C * 2);

    S.run("sam_patch_im2col", MTLSizeMake(768 / 256, N, 1), MTLSizeMake(256, 1, 1), {B(img), B(patches)});
    S.vgemm(patches, N, C, C, "sam.patch.w", "sam.patch.b", x, false, false);
    const uint32_t count = uint32_t(N) * C;
    S.run("add_half_into", MTLSizeMake((count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
          {B(x), S.W("sam.pos"), V(count)});

    for (int i = 0; i < 12; ++i) {
        const std::string p = "sam." + std::to_string(i) + ".";
        const bool global = i == 2 || i == 5 || i == 8 || i == 11;
        S.layernorm(x, N, C, p + "norm1", 1e-6f, xn, nil);
        S.vgemm(xn, N, 3 * C, C, p + "qkv.w", (p + "qkv.b").c_str(), qkv, true, false);
        if (global) {
            id<MTLBuffer> relh = S.buf("v.relh", size_t(12) * N * 128 * 4);
            id<MTLBuffer> relw = S.buf("v.relw", size_t(12) * N * 128 * 4);
            AttnArgs a{N, 12, 3 * C, 0.125f, 1, 128};
            S.run("sam_relpos", MTLSizeMake(1, N, 12), MTLSizeMake(128, 1, 1),
                  {V(a), B(qkv), S.W(p + "relh"), S.W(p + "relw"), B(relh), B(relw)});
            S.run("attn_flash64", MTLSizeMake(N / 16, 12, 1), MTLSizeMake(128, 1, 1),
                  {V(a), B(qkv), B(relh), B(relw), B(att)});
        } else {
            id<MTLBuffer> wqkv = S.buf("v.wqkv", size_t(100) * 196 * 3 * C * 2);
            S.run("sam_window_part", MTLSizeMake(3 * C / 256, 196, 100), MTLSizeMake(256, 1, 1),
                  {B(qkv), S.W(p + "qkv.b"), B(wqkv)});
            AttnArgs a{196, 12, 3 * C, 0.125f, 1, 14};
            S.run("attn_window64", MTLSizeMake(100 * 13, 12, 1), MTLSizeMake(128, 1, 1),
                  {V(a), B(wqkv), S.W(p + "relh"), S.W(p + "relw"), B(att)});
        }
        S.vgemm(att, N, C, C, p + "proj.w", (p + "proj.b").c_str(), x, false, true);
        S.layernorm(x, N, C, p + "norm2", 1e-6f, xn, nil);
        S.vgemm(xn, N, 4 * C, C, p + "fc1.w", (p + "fc1.b").c_str(), hid, true, false, USVG_ACT_GELU);
        S.vgemm(hid, N, C, 4 * C, p + "fc2.w", (p + "fc2.b").c_str(), x, false, true);
    }

    // neck: 1x1 conv, LayerNorm2d, 3x3 conv, LayerNorm2d; then two stride-2 3x3 convs
    id<MTLBuffer> y = S.buf("v.y", size_t(N) * 256 * 4);
    id<MTLBuffer> yh = S.buf("v.yh", size_t(N) * 256 * 2);
    id<MTLBuffer> cols = S.buf("v.cols", size_t(N) * 9 * 256 * 2);
    S.run("f32_to_f16", MTLSizeMake((count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {B(x), B(xn), V(count)});
    S.vgemm(xn, N, 256, C, "sam.neck0.w", nullptr, y, false, false);
    S.layernorm(y, N, 256, "sam.neck1", 1e-6f, yh, nil);
    Im2colArgs ic{128, 128, 256, 128, 128, 1};
    S.run("im2col3x3", MTLSizeMake(9 * 256 / 256, N, 1), MTLSizeMake(256, 1, 1), {V(ic), B(yh), B(cols)});
    S.vgemm(cols, N, 256, 9 * 256, "sam.neck2.w", nullptr, y, false, false);
    S.layernorm(y, N, 256, "sam.neck3", 1e-6f, yh, nil);
    ic = {128, 128, 256, 64, 64, 2};
    S.run("im2col3x3", MTLSizeMake(9 * 256 / 256, 64 * 64, 1), MTLSizeMake(256, 1, 1), {V(ic), B(yh), B(cols)});
    id<MTLBuffer> x2 = S.buf("v.x2", size_t(64) * 64 * 512 * 2);
    S.vgemm(cols, 64 * 64, 512, 9 * 256, "sam.net2.w", nullptr, x2, true, false);
    ic = {64, 64, 512, 32, 32, 2};
    S.run("im2col3x3", MTLSizeMake(9 * 512 / 256, 32 * 32, 1), MTLSizeMake(256, 1, 1), {V(ic), B(x2), B(cols)});
    id<MTLBuffer> sam = sam_dump ? sam_dump : S.buf("v.sam", size_t(1024) * 1024 * 4);
    S.vgemm(cols, 1024, 1024, 9 * 512, "sam.net3.w", nullptr, sam, false, false);

    // CLIP-L on the SAM features
    const int T = 1025, D = 1024;
    id<MTLBuffer> e = S.buf("c.e", size_t(T) * D * 4);
    id<MTLBuffer> cx = clip_dump ? clip_dump : S.buf("c.x", size_t(T) * D * 4);
    S.run("clip_embed", MTLSizeMake(D / 256, T, 1), MTLSizeMake(256, 1, 1),
          {B(sam), S.W("clip.cls"), S.W("clip.pos"), B(e)});
    S.layernorm(e, T, D, "clip.pre", 1e-5f, nil, cx);
    for (int i = 0; i < 24; ++i) {
        const std::string p = "clip." + std::to_string(i) + ".";
        S.layernorm(cx, T, D, p + "ln1", 1e-5f, xn, nil);
        S.vgemm(xn, T, 3 * D, D, p + "qkv.w", (p + "qkv.b").c_str(), qkv, true, false);
        AttnArgs a{T, 16, 3 * D, 0.125f, 0, 1};
        S.run("attn_flash64", MTLSizeMake((T + 15) / 16, 16, 1), MTLSizeMake(128, 1, 1),
              {V(a), B(qkv), NIL, NIL, B(att)});
        S.vgemm(att, T, D, D, p + "out.w", (p + "out.b").c_str(), cx, false, true);
        S.layernorm(cx, T, D, p + "ln2", 1e-5f, xn, nil);
        S.vgemm(xn, T, 4 * D, D, p + "fc1.w", (p + "fc1.b").c_str(), hid, true, false, USVG_ACT_QUICK_GELU);
        S.vgemm(hid, T, D, 4 * D, p + "fc2.w", (p + "fc2.b").c_str(), cx, false, true);
    }

    id<MTLBuffer> cat = S.buf("c.cat", size_t(1024) * 2048 * 2);
    S.run("vision_concat", MTLSizeMake(2048 / 256, 1024, 1), MTLSizeMake(256, 1, 1), {B(cx), B(sam), B(cat)});
    S.vgemm(cat, 1024, 1280, 2048, "proj.w", "proj.b", proj_out, false, false);
}

// ---------------------------------------------------------------------------------------------
// Language model
// ---------------------------------------------------------------------------------------------

struct LmState {
    int max_ctx = 0;
    id<MTLBuffer> kp;                             // the prompt's keys, F16 rows of 128
    id<MTLBuffer> kc, ks, vc, vs, rope, tokens;   // generated keys (Hadamard-turned) and all values, int8 rows of 128, their scales
};

static void ensure_lm(Session &S, LmState &L, int max_ctx) {
    max_ctx = (max_ctx + 255) / 256 * 256;
    if (L.max_ctx >= max_ctx) return;
    L.max_ctx = max_ctx;
    const size_t rows = size_t(12) * 10 * max_ctx;
    L.kp = S.buf("lm.kprompt", size_t(12) * 10 * S.prompt_tokens() * 128 * 2);
    L.kc = S.buf("lm.kcache", rows * 128);
    L.ks = S.buf("lm.kscale", rows * 4);
    L.vc = S.buf("lm.vcache", rows * 128);
    L.vs = S.buf("lm.vscale", rows * 4);
    L.rope = S.buf("lm.rope", size_t(max_ctx) * 64 * 8);
    L.tokens = S.buf("lm.tokens", size_t(max_ctx + 2) * 4);
    // cos/sin of float32(pos) * float32(inv_freq), as LlamaRotaryEmbedding computes them
    float *r = (float *)L.rope.contents;
    for (int i = 0; i < 64; ++i) {
        const float inv = float(1.0 / std::pow(10000.0, double(2 * i) / 128.0));
        for (int pos = 0; pos < max_ctx; ++pos) {
            const float a = float(pos) * inv;
            r[(size_t(pos) * 64 + i) * 2] = float(std::cos(double(a)));
            r[(size_t(pos) * 64 + i) * 2 + 1] = float(std::sin(double(a)));
        }
    }
}

static void prefill(Session &S, LmState &L, id<MTLBuffer> proj, std::vector<int> &ids,
                    float temperature, uint32_t seed, std::vector<float> *logits_dump) {
    const int T = int(ids.size()), H = 1280;
    id<MTLBuffer> idb = S.buf("lm.ids", size_t(T) * 4);
    memcpy(idb.contents, ids.data(), size_t(T) * 4);
    id<MTLBuffer> h = S.buf("lm.h", size_t(T) * H * 4);
    id<MTLBuffer> xh = S.buf("lm.xh", size_t(T) * H * 2);
    id<MTLBuffer> xf = S.buf("lm.xf", size_t(T) * H * 4);
    id<MTLBuffer> qkv = S.buf("lm.qkv", size_t(T) * 3840 * 4);
    id<MTLBuffer> q = S.buf("lm.q", size_t(T) * H * 4);
    id<MTLBuffer> ao = S.buf("lm.ao", size_t(T) * H * 2);
    const Weight emb = S.matrix("lm.embed");
    S.begin();
    S.run(emb.q ? "lm_prompt_embed_q" : "lm_prompt_embed_h", MTLSizeMake(H / 256, T, 1), MTLSizeMake(256, 1, 1),
          {B(proj), S.W("newline"), S.W("viewsep"), B(S.pack.buf, emb.w), S.scales(emb),
           B(idb), B(h), V(T)});
    const int K = 6, E = 64, I = 896, SI = 1792;
    for (int l = 0; l < 12; ++l) {
        const std::string p = "lm." + std::to_string(l) + ".";
        S.rmsnorm(h, 0, T, p + "ln1", xh, nil);
        S.gemm_w(xh, T, 3840, H, S.matrix(p + "qkv"), qkv, false, false);
        LmArgs la{T, 0, l, L.max_ctx, 1e-6f};
        S.run("lm_rope_kv", MTLSizeMake(1, 10, T), MTLSizeMake(64, 1, 1),
              {V(la), B(qkv), B(L.rope), B(L.kp), B(L.vc), B(q), B(L.vs)});
        S.run("lm_attn_prefill", MTLSizeMake(T, 10, 1), MTLSizeMake(32, 1, 1),
              {V(la), B(q), B(L.kp), B(L.vc), B(L.vs), B(ao)});
        S.gemm_w(ao, T, H, H, S.matrix(p + "o"), h, false, true);
        S.rmsnorm(h, 0, T, p + "ln2", xh, xf);
        if (l == 0) {
            const int DI = 6848;
            id<MTLBuffer> gu = S.buf("lm.gu", size_t(T) * 2 * DI * 4);
            id<MTLBuffer> act = S.buf("lm.act", size_t(T) * DI * 2);
            S.gemm_w(xh, T, 2 * DI, H, S.matrix(p + "gate_up"), gu, false, false);
            const int sh[2] = {T, DI};
            S.run("swiglu_rows", MTLSizeMake((DI + 255) / 256, T, 1), MTLSizeMake(256, 1, 1),
                  {B(gu), B(act), V(sh)});
            S.gemm_w(act, T, H, DI, S.matrix(p + "down"), h, false, true);
            continue;
        }
        // routing needs the host: experts are processed as contiguous groups of tokens
        id<MTLBuffer> rid = S.buf("lm.rid", size_t(T) * K * 4);
        id<MTLBuffer> rwt = S.buf("lm.rwt", size_t(T) * K * 4);
        RouteArgs ra{T, E, K, H};
        S.run("lm_router", MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1),
              {V(ra), B(xf), S.W(p + "router"), B(rid), B(rwt)});
        S.finish();
        const int *r = (const int *)rid.contents;
        std::vector<int> count(E, 0), start(E + 1, 0);
        for (int i = 0; i < T * K; ++i) count[r[i]]++;
        for (int e = 0; e < E; ++e) start[e + 1] = start[e] + count[e];
        id<MTLBuffer> perm = S.buf("lm.perm", size_t(T) * K * 4);
        id<MTLBuffer> slot = S.buf("lm.slot", size_t(T) * K * 4);
        int *pm = (int *)perm.contents, *sl = (int *)slot.contents;
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k) {
                const int at = fill[r[t * K + k]]++;
                pm[at] = t;
                sl[t * K + k] = at;
            }
        S.begin();
        id<MTLBuffer> xs = S.buf("lm.xs", size_t(T) * K * H * 2);
        id<MTLBuffer> gu = S.buf("lm.egu", size_t(T) * K * 2 * I * 4);
        id<MTLBuffer> act = S.buf("lm.eact", size_t(T) * K * I * 2);
        id<MTLBuffer> ys = S.buf("lm.ys", size_t(T) * K * H * 4);
        const int rows_shape[2] = {T * K, H};
        S.run("gather_rows", MTLSizeMake(H / 256, T * K, 1), MTLSizeMake(256, 1, 1),
              {B(xh), B(perm), B(xs), V(rows_shape)});
        const Weight egu = S.matrix(p + "experts.gate_up"), edn = S.matrix(p + "experts.down");
        // one dispatch per expert matrix over every (expert, 32-row block)
        id<MTLBuffer> tiles = S.buf(("lm.tiles" + std::to_string(l)).c_str(), size_t(T * K / 32 + E) * 16);
        int *tl = (int *)tiles.contents, nt = 0;
        for (int e = 0; e < E; ++e)
            for (int m0 = 0; m0 < count[e]; m0 += 32) {
                tl[nt * 4] = e; tl[nt * 4 + 1] = start[e] + m0; tl[nt * 4 + 2] = std::min(32, count[e] - m0); tl[nt * 4 + 3] = 0;
                ++nt;
            }
        auto grouped = [&](id<MTLBuffer> A, int n, int k, const Weight &w, id<MTLBuffer> D) {
            if (w.q4) fail("the grouped expert GEMM serves the q8 and f16 lanes");
            GemmArgs g{0, n, k, k, n, 0, w.q ? 1 : 0, 0, 0};
            S.run(w.q ? "gemm_grouped_q_f" : "gemm_grouped_h_f", MTLSizeMake((n + 127) / 128, nt, 1), MTLSizeMake(128, 1, 1),
                  {V(g), B(A), B(S.pack.buf, w.w), w.q ? B(S.pack.buf, w.s) : NIL, B(tiles), B(D)});
        };
        grouped(xs, 2 * I, H, egu, gu);
        const int act_shape[2] = {T * K, I};
        S.run("swiglu_rows", MTLSizeMake((I + 255) / 256, T * K, 1), MTLSizeMake(256, 1, 1),
              {B(gu), B(act), V(act_shape)});
        grouped(act, H, I, edn, ys);
        id<MTLBuffer> sgu = S.buf("lm.sgu", size_t(T) * 2 * SI * 4);
        id<MTLBuffer> sact = S.buf("lm.sact", size_t(T) * SI * 2);
        id<MTLBuffer> sh = S.buf("lm.sh", size_t(T) * H * 4);
        S.gemm_w(xh, T, 2 * SI, H, S.matrix(p + "shared.gate_up"), sgu, false, false);
        const int sact_shape[2] = {T, SI};
        S.run("swiglu_rows", MTLSizeMake((SI + 255) / 256, T, 1), MTLSizeMake(256, 1, 1),
              {B(sgu), B(sact), V(sact_shape)});
        S.gemm_w(sact, T, H, SI, S.matrix(p + "shared.down"), sh, false, false);
        const int comb[3] = {T, H, K};
        S.run("moe_combine", MTLSizeMake(H / 256, T, 1), MTLSizeMake(256, 1, 1),
              {B(h), B(sh), B(ys), B(slot), B(rwt), V(comb)});
    }
    // last position -> first new token
    id<MTLBuffer> logits = S.buf("d.logits", size_t(129280) * 4);
    const Weight head = S.matrix("lm.head");
    GemvArgs ga{129280, H, 0};
    S.run(std::string("gemv_") + head.suffix(), MTLSizeMake(129280 / 8, 1, 1), MTLSizeMake(256, 1, 1),
          {V(ga), B(S.pack.buf, head.w), S.scales(head), B(h, size_t(T - 1) * H * 4), B(logits), NIL, S.W("lm.norm")},
          H * 4);
    DecodeArgs da{T, -1, 0, L.max_ctx, 1, temperature, seed, S.top_k, S.prompt_tokens()};
    const int vocab = 129280;
    S.run("lm_pick", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), {V(da), B(logits), V(vocab), B(L.tokens)});
    S.finish();
    if (logits_dump) {
        const float *lg = (const float *)logits.contents;
        logits_dump->assign(lg, lg + vocab);
    }
}

// One decode step for tokens[step] at position pos; writes tokens[step + 1]. Seven dispatches a
// layer: q|k|v with RoPE into the cache, attention, merge, output projection, router, gate/up,
// down; every RMSNorm is fused into the dispatch that reads it.
static void encode_step(Session &S, LmState &L, int step, int pos, float temperature, uint32_t seed) {
    const int H = 1280, K = 6, I = 896, SI = 1792, DI = 6848;
    id<MTLBuffer> x = S.buf("d.x", H * 4);
    id<MTLBuffer> xn = S.buf("d.xn", H * 4);
    id<MTLBuffer> q = S.buf("d.q", H * 4);
    id<MTLBuffer> ao = S.buf("d.ao", H * 4);
    id<MTLBuffer> rid = S.buf("d.rid", K * 4);
    id<MTLBuffer> rwt = S.buf("d.rwt", K * 4);
    id<MTLBuffer> rlg = S.buf("d.rlg", 64 * 4);
    id<MTLBuffer> act = S.buf("d.act", DI * 4);
    id<MTLBuffer> act_sh = S.buf("d.act_sh", SI * 4);
    id<MTLBuffer> logits = S.buf("d.logits", size_t(129280) * 4);
    const int keys = pos + 1;
    // Split-K attention: one 32-key block per simdgroup up to 8,192 keys, so the cache spreads
    // over the whole GPU.
    const int chunks = std::max(1, std::min(256, (keys + 31) / 32));
    id<MTLBuffer> part = S.buf("d.part", size_t(10) * 256 * 130 * 4);
    id<MTLBuffer> kvcur = S.buf("d.kvcur", 2560 * 4);
    DecodeArgs da{pos, step, 0, L.max_ctx, chunks, temperature, seed, S.top_k, S.prompt_tokens()};
    auto at = [&](size_t off) { return B(S.pack.buf, off); };

    const Weight emb = S.matrix("lm.embed");
    S.run(std::string("lm_embed_token_") + emb.suffix(), MTLSizeMake(H / 256, 1, 1), MTLSizeMake(256, 1, 1),
          {V(da), B(L.tokens), at(emb.w), S.scales(emb), B(x)});
    for (int l = 0; l < 12; ++l) {
        const std::string p = "lm." + std::to_string(l) + ".";
        da.layer = l;
        const Weight wqkv = S.matrix(p + "qkv");
        LmArgs la{1, pos, l, L.max_ctx, 1e-6f};
        S.run(std::string("dec_qkv_") + wqkv.suffix(), MTLSizeMake(240, 1, 1), MTLSizeMake(256, 1, 1),
              {V(la), at(wqkv.w), S.scales(wqkv), B(x), S.W(p + "ln1"), B(L.rope), B(kvcur), B(q)});
        S.run("lm_attn_decode", MTLSizeMake(chunks, 10, 1), MTLSizeMake(32, 1, 1),
              {V(da), B(q), B(L.kc), B(L.vc), B(L.vs), B(kvcur), B(part), B(L.ks), B(L.kp)});
        S.run("lm_attn_merge", MTLSizeMake(10, 1, 1), MTLSizeMake(128, 1, 1),
              {V(da), B(part), B(ao), B(kvcur), B(L.kc), B(L.vc), B(L.vs), B(L.ks)});
        const Weight wo = S.matrix(p + "o");
        GemvArgs g{H, H, 1};
        S.run(std::string("gemv_") + wo.suffix(), MTLSizeMake(H / 8, 1, 1), MTLSizeMake(256, 1, 1),
              {V(g), at(wo.w), S.scales(wo), B(ao), B(x), B(x), NIL}, H * 4);
        if (l == 0) {
            const Weight gu = S.matrix(p + "gate_up"), dn = S.matrix(p + "down");
            MoeArgs ma{1, DI, 0, H, 1};
            S.run(std::string("gemv_gate_up_") + gu.suffix(), MTLSizeMake(DI / 8, 1, 1), MTLSizeMake(256, 1, 1),
                  {V(ma), at(gu.w), S.scales(gu), B(x), NIL, B(act), S.W(p + "ln2")});
            g = {H, DI, 1};
            S.run(std::string("gemv_") + dn.suffix(), MTLSizeMake(H / 8, 1, 1), MTLSizeMake(256, 1, 1),
                  {V(g), at(dn.w), S.scales(dn), B(act), B(x), B(x), NIL}, DI * 4);
            continue;
        }
        RouteArgs ra{1, 64, K, H};
        S.run("dec_router", MTLSizeMake(64, 1, 1), MTLSizeMake(256, 1, 1),
              {V(ra), B(x), S.W(p + "router"), B(rlg), S.W(p + "ln2"), B(xn)});
        const Weight egu = S.matrix(p + "experts.gate_up"), edn = S.matrix(p + "experts.down");
        const Weight sgu = S.matrix(p + "shared.gate_up"), sdn = S.matrix(p + "shared.down");
        MoeArgs ma{1, I, SI, H, K};
        S.run(std::string("moe_gate_up_") + egu.suffix(), MTLSizeMake(I / 8, K + 2, 1), MTLSizeMake(256, 1, 1),
              {V(ma), at(egu.w), S.scales(egu), at(sgu.w), S.scales(sgu), B(xn), B(rlg), B(act), B(act_sh), B(rid),
               B(rwt)});
        S.run(std::string("moe_down_") + edn.suffix(), MTLSizeMake(H / 8, 1, 1), MTLSizeMake(256, 1, 1),
              {V(ma), at(edn.w), S.scales(edn), at(sdn.w), S.scales(sdn), B(act), B(act_sh), B(rid), B(rwt), B(x)});
    }
    const Weight head = S.matrix("lm.head");
    GemvArgs g{129280, H, 0};
    S.run(std::string("gemv_") + head.suffix(), MTLSizeMake(129280 / 8, 1, 1), MTLSizeMake(256, 1, 1),
          {V(g), at(head.w), S.scales(head), B(x), B(logits), NIL, S.W("lm.norm")}, H * 4);
    const int vocab = 129280;
    S.run("lm_pick", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1), {V(da), B(logits), V(vocab), B(L.tokens)});
}

static void copy_err(char *err, size_t len, const std::string &m) {
    if (err && len) {
        strncpy(err, m.c_str(), len - 1);
        err[len - 1] = 0;
    }
}

static char *dup_bytes(const std::string &s, size_t *len) {
    char *p = (char *)malloc(s.size() + 1);
    memcpy(p, s.data(), s.size());
    p[s.size()] = 0;
    if (len) *len = s.size();
    return p;
}

}  // namespace

struct usvg_session {
    Session S;
    LmState L;
    std::string dir;
    // parity dumps (CLI only)
    std::string dump_dir;
};

// ---------------------------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------------------------

extern "C" int usvg_session_open(const char *dir, const char *lane, usvg_session **out, char *err, size_t err_len) {
    @autoreleasepool {
        try {
            auto *s = new usvg_session();
            s->dir = dir;
            Session &S = s->S;
            S.dev = MTLCreateSystemDefaultDevice();
            if (!S.dev) fail("no Metal device");
            S.queue = [S.dev newCommandQueue];
            const std::string root(dir);
            NSError *e = nil;
            S.lib = [S.dev newLibraryWithURL:[NSURL fileURLWithPath:@((root + "/usvg.metallib").c_str())] error:&e];
            if (!S.lib) fail("cannot load " + root + "/usvg.metallib");
            NSData *cardData = [NSData dataWithContentsOfFile:@((root + "/generation.json").c_str())];
            NSDictionary *card = cardData ? [NSJSONSerialization JSONObjectWithData:cardData options:0 error:nil] : nil;
            if (![card isKindOfClass:NSDictionary.class]) fail("cannot read " + root + "/generation.json");
            S.image_size = [card[@"image_size"] intValue];
            S.eos = [card[@"eos"] intValue];
            S.context = [card[@"context"] intValue];
            S.max_new = [card[@"max_new_tokens"] intValue];
            // {"graphics": t, "photos": t}: the card keeps detail on flat graphics and samples photos,
            // where greedy decoding can repeat one shape until the budget runs out.
            NSDictionary *temps = card[@"temperature"];
            S.graphics_temperature = [temps[@"graphics"] floatValue];
            S.photos_temperature = [temps[@"photos"] floatValue];
            if (card[@"top_k"]) S.top_k = [card[@"top_k"] intValue];
            NSDictionary *prompt = card[@"prompt"];
            S.bos = [prompt[@"bos"] intValue];
            S.image_token = [prompt[@"image_token"] intValue];
            S.grid = [prompt[@"image_grid"] intValue];
            for (NSNumber *n in prompt[@"after"]) S.after.push_back(n.intValue);
            if (S.image_size != 2048 || S.grid != 32 || [prompt[@"before"] count] != 0)
                fail("this runtime serves the 2048 global view with an empty prefix");
            std::string chosen = lane ? lane : ([card[@"lane"] UTF8String] ?: "q8");
            S.pack.open(S.dev, root + "/weights-" + chosen + ".safetensors");
            S.q8 = S.pack.find("lm.head.q") != nullptr;
            // vocab.bin
            NSData *vb = [NSData dataWithContentsOfFile:@((root + "/vocab.bin").c_str())];
            if (vb.length < 4) fail("cannot read " + root + "/vocab.bin");
            const uint8_t *vp = (const uint8_t *)vb.bytes;
            uint32_t n = 0;
            memcpy(&n, vp, 4);
            S.vocab_off.resize(n + 1);
            memcpy(S.vocab_off.data(), vp + 4, size_t(n + 1) * 4);
            S.vocab_bytes.assign((const char *)vp + 4 + size_t(n + 1) * 4, S.vocab_off[n]);
            if (const char *d = getenv("USVG_DUMP")) s->dump_dir = d;
            *out = s;
            return 0;
        } catch (const std::exception &ex) {
            copy_err(err, err_len, ex.what());
            return 1;
        }
    }
}

extern "C" void usvg_session_close(usvg_session *s) {
    @autoreleasepool { delete s; }
}

extern "C" uint64_t usvg_session_weights_bytes(const usvg_session *s) { return s ? s->S.pack.file_bytes : 0; }

extern "C" void usvg_free(void *p) { free(p); }

extern "C" void usvg_placement(int width, int height, double *x, double *y, double *w, double *h) {
    const usvg::Placement p = usvg::place(width, height, 2048);
    *x = p.x / 2048.0;
    *y = p.y / 2048.0;
    *w = p.w / 2048.0;
    *h = p.h / 2048.0;
}

extern "C" int usvg_finish_svg(const char *text, size_t len, double x, double y, double w, double h,
                               int width, int height, char **svg, size_t *svg_len) {
    std::string doc = usvg::close_partial(std::string(text, len));
    if (doc.empty()) return 1;
    if (width > 0 && height > 0) doc = usvg::frame(doc, x, y, w, h, width, height);
    *svg = dup_bytes(doc, svg_len);
    return 0;
}

static void write_dump(const std::string &dir, const char *name, const void *p, size_t bytes) {
    if (dir.empty()) return;
    FILE *f = fopen((dir + "/" + name).c_str(), "wb");
    if (!f) return;
    fwrite(p, 1, bytes, f);
    fclose(f);
}

extern "C" int usvg_trace_rgba8(usvg_session *s, const uint8_t *rgba, int width, int height, int stride,
                                const usvg_settings *settings, usvg_progress progress, void *ctx,
                                char **svg, size_t *svg_len, usvg_stats *stats, char *err, size_t err_len) {
    @autoreleasepool {
        try {
            Session &S = s->S;
            usvg_stats st{};
            const float temperature = settings && settings->temperature >= 0 ? settings->temperature
                : usvg::is_graphic(rgba, width, height, stride) ? S.graphics_temperature : S.photos_temperature;
            st.temperature = temperature;
            const uint32_t seed = settings ? settings->seed : 0;
            const int prompt = S.prompt_tokens();
            int budget = settings && settings->max_new_tokens > 0 ? settings->max_new_tokens : S.max_new;
            budget = std::min(budget, S.context - prompt);

            auto t0 = Clock::now();
            id<MTLBuffer> img = S.buf("v.img", size_t(3) * 2048 * 2048 * 4);
            const usvg::Placement place = usvg::prepare_rgba8(rgba, width, height, stride, 2048, 127,
                                                              (float *)img.contents);
            st.content_x = place.x / 2048.0;
            st.content_y = place.y / 2048.0;
            st.content_w = place.w / 2048.0;
            st.content_h = place.h / 2048.0;
            st.prepare_ms = ms_since(t0);

            t0 = Clock::now();
            const bool dump = !s->dump_dir.empty();
            id<MTLBuffer> proj = S.buf("v.proj", size_t(1024) * 1280 * 4);
            id<MTLBuffer> sam_d = dump ? S.buf("dump.sam", size_t(1024) * 1024 * 4) : nil;
            id<MTLBuffer> clip_d = dump ? S.buf("dump.clip", size_t(1025) * 1024 * 4) : nil;
            S.begin();
            encode_vision(S, img, proj, sam_d, clip_d);
            id<MTLCommandBuffer> vision = S.submit();
            // the cache and its RoPE table are set up while the GPU encodes the picture
            ensure_lm(S, s->L, prompt + budget + 1);
            [vision waitUntilCompleted];
            if (vision.error) fail(std::string("GPU: ") + vision.error.localizedDescription.UTF8String);
            st.vision_ms = ms_since(t0);
            if (dump) {
                write_dump(s->dump_dir, "sam.f32", sam_d.contents, size_t(1024) * 1024 * 4);
                write_dump(s->dump_dir, "clip.f32", clip_d.contents, size_t(1025) * 1024 * 4);
                write_dump(s->dump_dir, "projector.f32", proj.contents, size_t(1024) * 1280 * 4);
            }

            t0 = Clock::now();
            std::vector<int> ids;
            ids.push_back(S.bos);
            for (int r = 0; r < S.grid; ++r)
                for (int c = 0; c <= S.grid; ++c) ids.push_back(S.image_token);
            ids.push_back(S.image_token);
            ids.insert(ids.end(), S.after.begin(), S.after.end());
            std::vector<float> logits;
            prefill(S, s->L, proj, ids, temperature, seed, dump ? &logits : nullptr);
            st.prefill_ms = ms_since(t0);
            st.prompt_tokens = prompt;
            if (dump) write_dump(s->dump_dir, "prefill_logits.f32", logits.data(), logits.size() * 4);

            t0 = Clock::now();
            const int *tok = (const int *)s->L.tokens.contents;
            std::string text;
            int produced = 0;   // tokens[0 .. produced) are final
            bool done = false, stop = false;
            auto consume = [&](int upto) {
                std::string fresh;
                while (produced < upto && !done) {
                    const int t = tok[produced];
                    if (t == S.eos) { done = true; st.finished = 1; break; }
                    if (t >= 0 && t + 1 < int(S.vocab_off.size()))
                        fresh.append(S.vocab_bytes, S.vocab_off[t], S.vocab_off[t + 1] - S.vocab_off[t]);
                    ++produced;
                }
                text += fresh;
                if (progress && !fresh.empty() && progress(ctx, fresh.data(), fresh.size(), produced)) stop = true;
            };
            consume(1);
            // Steps run in command buffers of `batch`, two in flight: the GPU never waits on the host.
            // Step k decodes tokens[k] into tokens[k + 1].
            // A dump runs its first steps one at a time and keeps their logits.
            const int dump_steps = dump ? 4 : 0;
            std::vector<float> step_logits;
            int encoded = 0;
            std::deque<std::pair<id<MTLCommandBuffer>, int>> inflight;
            while (!done && !stop) {
                const bool single = encoded < dump_steps;
                while (inflight.size() < (single ? 1u : 2u) && encoded < budget - 1) {
                    S.begin();
                    const int end = std::min(budget - 1, encoded + (encoded < dump_steps ? 1 : 16));
                    for (int k = encoded; k < end; ++k) encode_step(S, s->L, k, prompt + k, temperature, seed);
                    inflight.emplace_back(S.submit(), end + 1);
                    encoded = end;
                }
                if (inflight.empty()) break;
                auto [c, upto] = inflight.front();
                inflight.pop_front();
                [c waitUntilCompleted];
                if (c.error) fail(std::string("GPU: ") + c.error.localizedDescription.UTF8String);
                if (upto - 1 <= dump_steps) {
                    const float *lg = (const float *)S.scratch.at("d.logits").contents;
                    step_logits.insert(step_logits.end(), lg, lg + 129280);
                }
                consume(upto);
            }
            if (dump && !step_logits.empty())
                write_dump(s->dump_dir, "step_logits.f32", step_logits.data(), step_logits.size() * 4);
            for (auto &c : inflight) [c.first waitUntilCompleted];
            st.new_tokens = produced;
            st.decode_ms = ms_since(t0);
            if (dump) write_dump(s->dump_dir, "tokens.i32", tok, size_t(produced + (st.finished ? 1 : 0)) * 4);

            std::string doc = usvg::close_partial(text);
            if (doc.empty()) fail("the model wrote no SVG element");
            doc = usvg::frame(doc, st.content_x, st.content_y, st.content_w, st.content_h, width, height);
            *svg = dup_bytes(doc, svg_len);
            if (stats) *stats = st;
            return 0;
        } catch (const std::exception &ex) {
            copy_err(err, err_len, ex.what());
            return 1;
        }
    }
}
