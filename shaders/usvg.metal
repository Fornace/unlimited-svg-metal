// Unlimited-SVG on Metal 4.1: DeepEncoder (SAM ViT-B + CLIP-L) and the DeepSeek-V2 MoE decoder.
// Argument structs live in src/usvg_args.h, shared with the host.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "../src/usvg_args.h"

using namespace metal;
using namespace mpp::tensor_ops;

template <typename T>
using no_as = __tensor_ops_detail::__remove_addrspace_t<T>;

#define UNROLL _Pragma("clang loop unroll(full)")

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------

// erf with fractional error below 1.2e-7 (Numerical Recipes erfc Chebyshev fit).
static inline float erf_precise(float x) {
    const float z = fabs(x);
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float r = t * precise::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f +
                    t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f +
                    t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? 1.0f - r : r - 1.0f;
}

static inline float activate(float v, int act) {
    if (act == USVG_ACT_GELU) return 0.5f * v * (1.0f + erf_precise(v * 0.70710678118654752f));
    if (act == USVG_ACT_QUICK_GELU) return v / (1.0f + precise::exp(-1.702f * v));
    return v;
}

static inline float silu(float g) { return g / (1.0f + precise::exp(-g)); }

// Sum over a threadgroup of up to 1024 threads; every thread gets the total.
static inline float tg_sum(float v, threadgroup float *scratch, uint tid, uint nthreads) {
    const uint lane = tid & 31, sg = tid >> 5, nsg = (nthreads + 31) >> 5;
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < nsg; ++i) total += scratch[i];
    return total;
}

template <typename WT>
static inline float4 load4(device const WT *w);
template <> inline float4 load4<int8_t>(device const int8_t *w) { return float4(*(device const char4 *)w); }
template <> inline float4 load4<half>(device const half *w) { return float4(*(device const half4 *)w); }

// dot(w[0:cols], x[0:cols]) by one simdgroup; x in threadgroup memory. cols % 128 == 0 or the
// tail lanes skip.
template <typename WT, typename XP>
static inline float row_dot(device const WT *w, XP x, int cols, ushort lane) {
    float acc = 0.0f;
    for (int c = lane * 4; c < cols; c += 128) acc += dot(load4<WT>(w + c), float4(x[c], x[c + 1], x[c + 2], x[c + 3]));
    return simd_sum(acc);
}

// x into threadgroup memory (cols floats), RMS-normalized by `norm` when given: the same sums in
// the same order as the rmsnorm kernel, so the fused and separate paths agree exactly.
static inline void stage(threadgroup float *dst, device const float *src, int cols, uint tid, uint nt,
                         device const float *norm = nullptr, threadgroup float *red = nullptr) {
    float ss = 0.0f;
    for (int c = tid; c < cols; c += nt) { const float v = src[c]; dst[c] = v; ss += v * v; }
    if (norm) {
        const float inv = precise::rsqrt(tg_sum(ss, red, tid, nt) / float(cols) + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = tid; c < cols; c += nt) dst[c] = norm[c] * (dst[c] * inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------------------------
// Tensor GEMM: D[m, n] = act(A[m, :] . W[n, :] * scale[n] + bias[n]) + residual[m, n]
// A is half or float [m, lda]; W is half or int8 [n, k]; D is float or half [m, ldd].
// ---------------------------------------------------------------------------------------------

template <typename AT, typename WT, typename DT>
[[kernel, max_total_threads_per_threadgroup(128)]]
void gemm(constant GemmArgs &p [[buffer(0)]],
                 device AT *A [[buffer(1)]],
                 device WT *W [[buffer(2)]],
                 device const float *bias [[buffer(3)]],
                 device const float *scale [[buffer(4)]],
                 device const float *residual [[buffer(5)]],
                 device DT *D [[buffer(6)]],
                 uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr int TM = 32, TN = 128;
    auto a = tensor<device AT, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(p.k, p.m), array<int32_t, 2>({1, p.lda}));
    auto w = tensor<device WT, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    const int m0 = int(tile.y) * TM, n0 = int(tile.x) * TN;
    auto at = a.slice(0, m0);
    auto wt = w.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<no_as<decltype(at)>, no_as<decltype(wt)>, float>();
    UNROLL for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(at, wt, acc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto c = acc.get_multidimensional_index(i);
        const int n = n0 + int(c[0]), m = m0 + int(c[1]);
        if (n >= p.n || m >= p.m) continue;
        float v = acc[i];
        if (p.has_scale) v *= scale[n];
        if (p.has_bias) v += bias[n];
        v = activate(v, p.act);
        const ulong o = ulong(m) * ulong(p.ldd) + ulong(n);
        if (p.has_residual) v += residual[o];
        D[o] = DT(v);
    }
}

#define GEMM_INST(NAME, AT, WT, DT)                                                               \
    template [[host_name(NAME)]] kernel void gemm<AT, WT, DT>(                                    \
        constant GemmArgs &, device AT *, device WT *, device const float *, device const float *, \
        device const float *, device DT *, uint2);
GEMM_INST("gemm_h_h_f", half, half, float)
GEMM_INST("gemm_h_h_h", half, half, half)
GEMM_INST("gemm_h_q_f", half, int8_t, float)
GEMM_INST("gemm_h_q_h", half, int8_t, half)

// Grouped expert GEMM: every (expert, 32-row block) of the routed rows in one dispatch.
// tiles[y] = (expert, first row, rows); A rows and D rows are in expert order, W is the stacked
// [experts][n][k] matrix with per-row scales [experts][n]. Grid: (ceil(n / 128), tiles) of 128.
template <typename WT, typename DT>
[[kernel, max_total_threads_per_threadgroup(128)]]
void gemm_grouped(constant GemmArgs &p [[buffer(0)]],
                         device half *A [[buffer(1)]],
                         device WT *W [[buffer(2)]],
                         device const float *scale [[buffer(3)]],
                         device const int4 *tiles [[buffer(4)]],
                         device DT *D [[buffer(5)]],
                         uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr int TM = 32, TN = 128;
    const int4 t = tiles[tile.y];
    const int e = t.x, row0 = t.y, rows = t.z;
    auto a = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(row0) * p.lda, dextents<int32_t, 2>(p.k, rows), array<int32_t, 2>({1, p.lda}));
    auto w = tensor<device WT, dextents<int32_t, 2>, tensor_inline>(
        W + ulong(e) * p.n * p.k, dextents<int32_t, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    const int n0 = int(tile.x) * TN;
    auto wt = w.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<no_as<decltype(a)>, no_as<decltype(wt)>, float>();
    UNROLL for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(a, wt, acc);
    device const float *se = scale ? scale + ulong(e) * p.n : nullptr;
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto c = acc.get_multidimensional_index(i);
        const int n = n0 + int(c[0]), m = int(c[1]);
        if (n >= p.n || m >= rows) continue;
        float v = acc[i];
        if (se) v *= se[n];
        D[ulong(row0 + m) * p.ldd + n] = DT(v);
    }
}
template [[host_name("gemm_grouped_q_f")]] kernel void gemm_grouped<int8_t, float>(
    constant GemmArgs &, device half *, device int8_t *, device const float *, device const int4 *, device float *, uint2);
template [[host_name("gemm_grouped_h_f")]] kernel void gemm_grouped<half, float>(
    constant GemmArgs &, device half *, device half *, device const float *, device const int4 *, device float *, uint2);

// ---------------------------------------------------------------------------------------------
// Norms (one threadgroup per row)
// ---------------------------------------------------------------------------------------------

kernel void layernorm(constant NormArgs &p [[buffer(0)]],
                      device const float *x [[buffer(1)]],
                      device const float *w [[buffer(2)]],
                      device const float *b [[buffer(3)]],
                      device half *out_h [[buffer(4)]],
                      device float *out_f [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    device const float *xr = x + ulong(row) * p.in_stride;
    float s = 0.0f;
    for (int c = tid; c < p.cols; c += nt) s += xr[c];
    const float mean = tg_sum(s, scratch, tid, nt) / float(p.cols);
    float v = 0.0f;
    for (int c = tid; c < p.cols; c += nt) { const float d = xr[c] - mean; v += d * d; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float var = tg_sum(v, scratch, tid, nt) / float(p.cols);
    const float inv = 1.0f / precise::sqrt(var + p.eps);
    for (int c = tid; c < p.cols; c += nt) {
        const float y = (xr[c] - mean) * inv * w[c] + b[c];
        if (out_h) out_h[ulong(row) * p.out_stride + c] = half(y);
        if (out_f) out_f[ulong(row) * p.out_stride + c] = y;
    }
}

kernel void rmsnorm(constant NormArgs &p [[buffer(0)]],
                    device const float *x [[buffer(1)]],
                    device const float *w [[buffer(2)]],
                    device half *out_h [[buffer(3)]],
                    device float *out_f [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    device const float *xr = x + ulong(row) * p.in_stride;
    float s = 0.0f;
    for (int c = tid; c < p.cols; c += nt) s += xr[c] * xr[c];
    const float inv = precise::rsqrt(tg_sum(s, scratch, tid, nt) / float(p.cols) + p.eps);
    for (int c = tid; c < p.cols; c += nt) {
        const float y = w[c] * (xr[c] * inv);
        if (out_h) out_h[ulong(row) * p.out_stride + c] = half(y);
        if (out_f) out_f[ulong(row) * p.out_stride + c] = y;
    }
}

// ---------------------------------------------------------------------------------------------
// Vision: layout helpers
// ---------------------------------------------------------------------------------------------

// img: normalized float [3][2048][2048]. out: [16384 patches][768], columns (c, ky, kx).
kernel void sam_patch_im2col(device const float *img [[buffer(0)]],
                             device half *out [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x, patch = gid.y;
    if (col >= 768 || patch >= 16384) return;
    const uint c = col / 256, r = col % 256, ky = r / 16, kx = r % 16;
    const uint py = patch / 128, px = patch % 128;
    out[ulong(patch) * 768 + col] = half(img[(ulong(c) * 2048 + py * 16 + ky) * 2048 + px * 16 + kx]);
}

kernel void f32_to_f16(device const float *x [[buffer(0)]],
                       device half *y [[buffer(1)]],
                       constant uint &count [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < count) y[i] = half(x[i]);
}

// in: [h][w][c] half. out: [(oh*ow)][9c] half, columns (ky, kx, c), zero padding 1.
kernel void im2col3x3(constant Im2colArgs &p [[buffer(0)]],
                      device const half *in [[buffer(1)]],
                      device half *out [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const int col = int(gid.x), pix = int(gid.y);
    if (col >= 9 * p.c || pix >= p.oh * p.ow) return;
    const int tap = col / p.c, ch = col % p.c, ky = tap / 3, kx = tap % 3;
    const int oy = pix / p.ow, ox = pix % p.ow;
    const int iy = oy * p.stride - 1 + ky, ix = ox * p.stride - 1 + kx;
    half v = 0.0h;
    if (iy >= 0 && iy < p.h && ix >= 0 && ix < p.w) v = in[(ulong(iy) * p.w + ix) * p.c + ch];
    out[ulong(pix) * 9 * p.c + col] = v;
}

// x[i] += pos[i]
kernel void add_half_into(device float *x [[buffer(0)]],
                          device const half *pos [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < count) x[i] += float(pos[i]);
}

// CLIP embeddings: row 0 = cls + pos[0], row 1 + i = sam[i] + pos[1 + i].
kernel void clip_embed(device const float *sam [[buffer(0)]],
                       device const float *cls [[buffer(1)]],
                       device const half *pos [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, row = gid.y;
    if (c >= 1024 || row >= 1025) return;
    const float base = row == 0 ? cls[c] : sam[ulong(row - 1) * 1024 + c];
    out[ulong(row) * 1024 + c] = base + float(pos[ulong(row) * 1024 + c]);
}

// Projector input: [clip tokens 1..1024 | sam features], 2048 columns, half.
kernel void vision_concat(device const float *clip [[buffer(0)]],
                          device const float *sam [[buffer(1)]],
                          device half *out [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, row = gid.y;
    if (c >= 2048 || row >= 1024) return;
    const float v = c < 1024 ? clip[ulong(row + 1) * 1024 + c] : sam[ulong(row) * 1024 + c - 1024];
    out[ulong(row) * 2048 + c] = half(v);
}

// relh[h][q][ky] = q . Rh[qy - ky + G - 1], relw[h][q][kx] = q . Rw[qx - kx + G - 1] (SAM global).
kernel void sam_relpos(constant AttnArgs &p [[buffer(0)]],
                       device const half *qkv [[buffer(1)]],
                       device const float *rel_h [[buffer(2)]],   // [255][64]
                       device const float *rel_w [[buffer(3)]],
                       device float *relh [[buffer(4)]],          // [heads][tokens][grid]
                       device float *relw [[buffer(5)]],
                       uint3 gid [[thread_position_in_grid]]) {
    const int kk = int(gid.x), q = int(gid.y), h = int(gid.z), G = p.grid;
    if (kk >= G || q >= p.tokens) return;
    const int qy = q / G, qx = q % G;
    device const half *qp = qkv + ulong(q) * p.ld + h * 64;
    device const float *a = rel_h + (qy - kk + G - 1) * 64;
    device const float *b = rel_w + (qx - kk + G - 1) * 64;
    float sa = 0.0f, sb = 0.0f;
    for (int d = 0; d < 64; ++d) { const float qd = float(qp[d]); sa += qd * a[d]; sb += qd * b[d]; }
    const ulong o = (ulong(h) * p.tokens + q) * G + kk;
    relh[o] = sa;
    relw[o] = sb;
}

// Dense attention on the tensor units, head dim 64: SAM global layers (with the decomposed
// relative positions relh[h][q][ky] + relw[h][q][kx] on the 128 grid), CLIP (rel = 0) and, as
// attn_window64, SAM's 14 x 14 windows.
// One threadgroup per 16 queries of one head; its 4 simdgroups take every 4th block of 64 keys,
// each with its own online softmax, then merge. S = (q . k) * scale + bias in FP32, P rounds to
// half for P . V, the row sum adds the same half P. qkv: [tokens][ld] half ([q | k | v]).
// Grid: (ceil(tokens / 16), heads) threadgroups of 128; windows: (100 * 13, heads), qkv laid out
// window by window (sam_window_part), relh and relw the [27][64] tables.
namespace fa {
constant constexpr int BQ = 16, BK = 64, HD = 64;
constant constexpr auto kS = matmul2d_descriptor(BQ, BK, HD, false, true, false);
constant constexpr auto kO = matmul2d_descriptor(BQ, HD, BK, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
using DevH = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
}

template <bool WIN>
[[kernel, max_total_threads_per_threadgroup(128)]]
void flash64(constant AttnArgs &p [[buffer(0)]], device half *qkv [[buffer(1)]],
             device const float *relh [[buffer(2)]], device const float *relw [[buffer(3)]],
             device half *out [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
             uint tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
             ushort lane [[thread_index_in_simdgroup]]) {
    using namespace fa;
    constexpr int WW = 14, WT = WW * WW, WQ = (WT + BQ - 1) / BQ;   // window side, tokens, query tiles
    const int win = WIN ? int(tg.x) / WQ : 0;
    const int h = int(tg.y), r0 = (WIN ? int(tg.x) % WQ : int(tg.x)) * BQ, C = p.heads * HD;
    if (WIN) qkv += ulong(win) * WT * p.ld;
    const int tokens = WIN ? WT : p.tokens, nq = min(BQ, tokens - r0);
    threadgroup float scratch[2 * BQ * 128];   // relh and relw rows, then the four partial outputs
    threadgroup float (*bias_h)[128] = (threadgroup float (*)[128])&scratch[0];
    threadgroup float (*bias_w)[128] = (threadgroup float (*)[128])&scratch[BQ * 128];
    threadgroup half prob[4][BQ][BK];
    threadgroup float rowMax[4][BQ], rowM[4][BQ], rowL[4][BQ], rowC[4][BQ];
    if (WIN) {
        // bias_h[r][ky] = q . Rh[qy - ky + 13], bias_w[r][kx] = q . Rw[qx - kx + 13]
        for (int i = tid; i < BQ * 2 * WW; i += 128) {
            const int r = i / (2 * WW), j = i % (2 * WW), kk = j % WW, qi = min(r0 + r, WT - 1);
            device const half *qp = qkv + ulong(qi) * p.ld + h * HD;
            device const float *t = j < WW ? relh + (qi / WW - kk + WW - 1) * HD : relw + (qi % WW - kk + WW - 1) * HD;
            float acc = 0.0f;
            for (int d = 0; d < HD; ++d) acc += float(qp[d]) * t[d];
            if (j < WW) bias_h[r][kk] = acc; else bias_w[r][kk] = acc;
        }
    } else if (p.rel) {
        for (int i = tid; i < BQ * 128; i += 128) {
            const int r = i / 128, c = i % 128;
            const ulong o = (ulong(h) * p.tokens + min(r0 + r, p.tokens - 1)) * 128 + c;
            bias_h[r][c] = relh[o];
            bias_w[r][c] = relw[o];
        }
    }
    if (lane < BQ) { rowM[sg][lane] = -FLT_MAX; rowL[sg][lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    matmul2d<kS, execution_simdgroup> opS;
    matmul2d<kO, execution_simdgroup> opO;
    auto cS = opS.get_destination_cooperative_tensor<DevH, DevH, float>();
    auto cMax = opS.get_row_reduction_destination_cooperative_tensor<DevH, DevH, float>();
    auto cP = opO.get_left_input_cooperative_tensor<half, half, float>();
    auto cO = opO.get_destination_cooperative_tensor<no_as<decltype(cP)>, DevH, float>();
    UNROLL for (ushort e = 0; e < cO.get_capacity(); ++e)
        if (cO.is_valid_element(e)) cO[e] = 0.0f;
    // Where the layouts allow (M5), the running max, scale and sum of each row stay in registers:
    // row tensors reach their elements through map_iterator, and P goes straight from the score
    // tile into the P . V operand. Elsewhere rows go through threadgroup memory.
    auto cM = cMax, cC = cMax, cL = cMax, cSum = cMax;
    auto cCo = opO.get_row_reduction_destination_cooperative_tensor<no_as<decltype(cP)>, DevH, float>();
    bool direct = is_iterator_compatible(cS, cM) && is_iterator_compatible(cO, cCo) &&
                  cS.get_capacity() == cP.get_capacity() && cM.get_capacity() == cCo.get_capacity();
    UNROLL for (ushort e = 0; e < cS.get_capacity(); ++e) {
        const auto a = cS.get_multidimensional_index(e), b = cP.get_multidimensional_index(e);
        direct = direct && cS.is_valid_element(e) == cP.is_valid_element(e) && a[0] == b[0] && a[1] == b[1];
    }
    UNROLL for (ushort i = 0; i < cM.get_capacity(); ++i) {
        direct = direct && cM.is_valid_element(i) == cCo.is_valid_element(i) &&
                 cM.get_multidimensional_index(i)[0] == cCo.get_multidimensional_index(i)[0];
        cM[i] = -FLT_MAX;
        cL[i] = 0.0f;
    }
    const float l2e = M_LOG2E_F, sc = p.scale * M_LOG2E_F;
    DevH tQ(qkv + ulong(r0) * p.ld + h * HD, dextents<int32_t, 2>(HD, nq), array<int32_t, 2>{1, p.ld});
    for (int k0 = int(sg) * BK; k0 < tokens; k0 += 4 * BK) {
        const int nk = min(BK, tokens - k0);
        DevH tK(qkv + ulong(k0) * p.ld + C + h * HD, dextents<int32_t, 2>(HD, nk), array<int32_t, 2>{1, p.ld});
        opS.run(tQ, tK, cS);
        const int ky = k0 >> 7, kx0 = k0 & 127;
        UNROLL for (ushort e = 0; e < cS.get_capacity(); ++e) {
            if (!cS.is_valid_element(e)) continue;
            const auto xy = cS.get_multidimensional_index(e);
            const int col = xy[0], r = xy[1];
            float v = cS[e] * sc;
            if (WIN) v += (bias_h[r][(k0 + col) / WW] + bias_w[r][(k0 + col) % WW]) * l2e;
            else if (p.rel) v += (bias_h[r][ky] + bias_w[r][kx0 + col]) * l2e;
            cS[e] = (r < nq && col < nk) ? v : -INFINITY;
        }
        reduce_rows(cS, cMax, reduction_operation::max, -FLT_MAX);
        DevH tV(qkv + ulong(k0) * p.ld + 2 * C + h * HD, dextents<int32_t, 2>(HD, nk), array<int32_t, 2>{1, p.ld});
        if (direct) {
            UNROLL for (ushort i = 0; i < cM.get_capacity(); ++i) {
                if (!cM.is_valid_element(i)) continue;
                const float newM = max(cM[i], cMax[i]);
                cC[i] = precise::exp2(cM[i] - newM);
                cM[i] = newM;
            }
            UNROLL for (ushort e = 0; e < cS.get_capacity(); ++e) {
                if (!cS.is_valid_element(e)) continue;
                const half pv = half(precise::exp2(cS[e] - *cM.map_iterator(cS.get_iterator(e))));
                cS[e] = float(pv);
                cP[e] = pv;
            }
            reduce_rows(cS, cSum, reduction_operation::sum, 0.0f);
            UNROLL for (ushort i = 0; i < cM.get_capacity(); ++i) {
                if (!cM.is_valid_element(i)) continue;
                cL[i] = fma(cL[i], cC[i], cSum[i]);
                cCo[i] = cC[i];
            }
            UNROLL for (ushort e = 0; e < cO.get_capacity(); ++e)
                if (cO.is_valid_element(e)) cO[e] *= *cCo.map_iterator(cO.get_iterator(e));
            opO.run(cP, tV, cO);
            continue;
        }
        tensor<threadgroup float, dextents<int32_t, 1>, tensor_inline> tMax(&rowMax[sg][0], dextents<int32_t, 1>(BQ));
        cMax.store(tMax);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < BQ) {
            const float oldM = rowM[sg][lane], newM = max(oldM, rowMax[sg][lane]);
            rowC[sg][lane] = precise::exp2(oldM - newM);
            rowM[sg][lane] = newM;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (ushort e = 0; e < cS.get_capacity(); ++e) {
            if (!cS.is_valid_element(e)) continue;
            const auto xy = cS.get_multidimensional_index(e);
            prob[sg][xy[1]][xy[0]] = half(precise::exp2(cS[e] - rowM[sg][xy[1]]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < BQ) {
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            UNROLL for (short c = 0; c < 4; ++c)
                UNROLL for (short j = 0; j < 16; ++j) s4[c] += float(prob[sg][lane][c * 16 + j]);
            rowL[sg][lane] = fma(rowL[sg][lane], rowC[sg][lane], (s4[0] + s4[1]) + (s4[2] + s4[3]));
        }
        UNROLL for (ushort e = 0; e < cP.get_capacity(); ++e) {
            if (!cP.is_valid_element(e)) continue;
            const auto xy = cP.get_multidimensional_index(e);
            cP[e] = prob[sg][xy[1]][xy[0]];
        }
        UNROLL for (ushort e = 0; e < cO.get_capacity(); ++e) {
            if (!cO.is_valid_element(e)) continue;
            const auto xy = cO.get_multidimensional_index(e);
            cO[e] *= rowC[sg][xy[1]];
        }
        opO.run(cP, tV, cO);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (direct) {
        tensor<threadgroup float, dextents<int32_t, 1>, tensor_inline> tM(&rowM[sg][0], dextents<int32_t, 1>(BQ));
        tensor<threadgroup float, dextents<int32_t, 1>, tensor_inline> tL(&rowL[sg][0], dextents<int32_t, 1>(BQ));
        cM.store(tM);
        cL.store(tL);
    }
    // merge the four key quarters: partial O into the bias rows, then one output per thread pair
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float (*part)[BQ][HD] = (threadgroup float (*)[BQ][HD])&scratch[0];   // [4][16][64]
    UNROLL for (ushort e = 0; e < cO.get_capacity(); ++e) {
        if (!cO.is_valid_element(e)) continue;
        const auto xy = cO.get_multidimensional_index(e);
        part[sg][xy[1]][xy[0]] = cO[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < BQ * HD; i += 128) {
        const int r = i / HD, d = i % HD;
        if (r >= nq) continue;
        float M = -FLT_MAX;
        UNROLL for (int s = 0; s < 4; ++s) M = max(M, rowM[s][r]);
        float L = 0.0f, acc = 0.0f;
        UNROLL for (int s = 0; s < 4; ++s) {
            if (rowL[s][r] == 0.0f) continue;
            const float c = precise::exp2(rowM[s][r] - M);
            L = fma(rowL[s][r], c, L);
            acc = fma(part[s][r][d], c, acc);
        }
        int row = r0 + r;
        if (WIN) {
            const int Y = (win / 10) * WW + row / WW, X = (win % 10) * WW + row % WW;
            if (Y >= 128 || X >= 128) continue;   // window padding
            row = Y * 128 + X;
        }
        out[ulong(row) * C + h * HD + d] = half(acc / L);
    }
}

template [[host_name("attn_flash64")]] kernel void flash64<false>(
    constant AttnArgs &, device half *, device const float *, device const float *, device half *, uint2, uint, ushort, ushort);
template [[host_name("attn_window64")]] kernel void flash64<true>(
    constant AttnArgs &, device half *, device const float *, device const float *, device half *, uint2, uint, ushort, ushort);

// SAM's 128 x 128 qkv rows regrouped window by window: [100][196][2304], rows past the grid (the
// window padding to 140) take the projection bias, as zero inputs would.
kernel void sam_window_part(device const half *qkv [[buffer(0)]],
                            device const float *bias [[buffer(1)]],
                            device half *part [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x), i = int(gid.y), w = int(gid.z);
    const int Y = (w / 10) * 14 + i / 14, X = (w % 10) * 14 + i % 14;
    part[(ulong(w) * 196 + i) * 2304 + c] = Y < 128 && X < 128 ? qkv[ulong(Y * 128 + X) * 2304 + c] : half(bias[c]);
}

// ---------------------------------------------------------------------------------------------
// Language model: prefill helpers
// ---------------------------------------------------------------------------------------------

// Input embeddings for the prompt: bos, 32 rows of (32 image tokens + newline), view separator,
// then the text tokens after the image. Text rows come from the (possibly quantized) embedding.
template <typename WT>
kernel void lm_prompt_embed(device const float *proj [[buffer(0)]],        // [1024][1280]
                            device const float *newline [[buffer(1)]],
                            device const float *viewsep [[buffer(2)]],
                            device const WT *embed [[buffer(3)]],
                            device const float *embed_scale [[buffer(4)]],
                            device const int *ids [[buffer(5)]],          // [tokens]
                            device float *out [[buffer(6)]],              // [tokens][1280]
                            constant int &tokens [[buffer(7)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x), t = int(gid.y);
    if (c >= 1280 || t >= tokens) return;
    float v;
    const int img = t - 1;  // image tokens occupy positions 1 .. 1057
    if (img >= 0 && img < 1056) {
        const int r = img / 33, col = img % 33;
        v = col < 32 ? proj[ulong(r * 32 + col) * 1280 + c] : newline[c];
    } else if (img == 1056) {
        v = viewsep[c];
    } else {
        const int id = ids[t];
        v = float(embed[ulong(id) * 1280 + c]) * (embed_scale ? embed_scale[id] : 1.0f);
    }
    out[ulong(t) * 1280 + c] = v;
}
template [[host_name("lm_prompt_embed_q")]] kernel void lm_prompt_embed<int8_t>(
    device const float *, device const float *, device const float *, device const int8_t *,
    device const float *, device const int *, device float *, constant int &, uint2);
template [[host_name("lm_prompt_embed_h")]] kernel void lm_prompt_embed<half>(
    device const float *, device const float *, device const float *, device const half *,
    device const float *, device const int *, device float *, constant int &, uint2);

// The cache holds k in F16 and v as int8 rows of 128 with one scale per (layer, head, position):
// q = rint(x * 127 / max|x|), x ~ q * max|x| / 127. Keys stay F16: they carry outlier channels, and
// int8 keys moved the charts' next-token distributions ten times farther from F16 weights than q8.
static inline char kv_q8(float x, float inv) { return char(clamp(rint(x * inv), -127.0f, 127.0f)); }
static inline float kv_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }

// RoPE on q and k, k and v into the cache. qkv: [tokens][3840] float. q_out: [tokens][1280] float.
// rope: [positions][64] float2 (cos, sin). Grid: (1, 10, tokens) threadgroups of 64, one per (head, token).
kernel void lm_rope_kv(constant LmArgs &p [[buffer(0)]],
                       device const float *qkv [[buffer(1)]],
                       device const float2 *rope [[buffer(2)]],
                       device half *kprompt [[buffer(3)]],     // [layers][heads][tokens][128]
                       device char *vcache [[buffer(4)]],
                       device float *q_out [[buffer(5)]],
                       device float *vscale [[buffer(6)]],
                       uint3 gid [[thread_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    const int i = int(gid.x), h = int(gid.y), t = int(gid.z);
    if (t >= p.tokens) return;
    const int pos = p.pos0 + t;
    const float2 cs = rope[ulong(pos) * 64 + i];
    device const float *row = qkv + ulong(t) * 3840;
    const float q1 = row[h * 128 + i], q2 = row[h * 128 + 64 + i];
    const float k1 = row[1280 + h * 128 + i], k2 = row[1280 + h * 128 + 64 + i];
    q_out[ulong(t) * 1280 + h * 128 + i] = q1 * cs.x - q2 * cs.y;
    q_out[ulong(t) * 1280 + h * 128 + 64 + i] = q2 * cs.x + q1 * cs.y;
    const float kl = k1 * cs.x - k2 * cs.y, kh = k2 * cs.x + k1 * cs.y;
    const float vl = row[2560 + h * 128 + i], vh = row[2560 + h * 128 + 64 + i];
    const float vm = simd_max(max(abs(vl), abs(vh)));
    if (lane == 0) red[sg] = vm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float va = max(red[0], red[1]);
    const ulong r = (ulong(p.layer) * 10 + h) * p.max_ctx + pos, base = r * 128;
    const ulong kbase = ((ulong(p.layer) * 10 + h) * p.tokens + pos) * 128;
    const float vi = kv_inv(va);
    kprompt[kbase + i] = half(kl);
    kprompt[kbase + 64 + i] = half(kh);
    vcache[base + i] = kv_q8(vl, vi);
    vcache[base + 64 + i] = kv_q8(vh, vi);
    if (i == 0) vscale[r] = va / 127.0f;
}

// Decode: RMSNorm, the fused q|k|v projection, RoPE; k and v of p.pos0 go to kvcur ([k | v] float)
// for attention to read and the merge to quantize into the cache. Each
// simdgroup takes one rotation pair (rows i and i + 64 of a head) of q, k or v.
// Grid: 240 threadgroups of 256.
template <typename WT>
kernel void dec_qkv(constant LmArgs &p [[buffer(0)]],
                    device const WT *W [[buffer(1)]],          // [3840][1280]
                    device const float *scale [[buffer(2)]],
                    device const float *x [[buffer(3)]],
                    device const float *norm [[buffer(4)]],
                    device const float2 *rope [[buffer(5)]],
                    device float *kvcur [[buffer(6)]],         // [2][1280]
                    device float *q [[buffer(7)]],             // [1280]
                    uint tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[1280];
    threadgroup float red[32];
    stage(xs, x, 1280, tid, 256, norm, red);
    const int task = int(tg) * 8 + sg;
    if (task >= 1920) return;
    const int part = task / 640, h = (task % 640) / 64, i = task % 64;
    const int r1 = part * 1280 + h * 128 + i, r2 = r1 + 64;
    threadgroup const float *xt = xs;
    float a = row_dot<WT>(W + ulong(r1) * 1280, xt, 1280, lane);
    float b = row_dot<WT>(W + ulong(r2) * 1280, xt, 1280, lane);
    if (scale) { a *= scale[r1]; b *= scale[r2]; }
    if (lane != 0) return;
    if (part == 2) {
        kvcur[1280 + h * 128 + i] = a;
        kvcur[1280 + h * 128 + 64 + i] = b;
        return;
    }
    const float2 cs = rope[ulong(p.pos0) * 64 + i];
    const float lo = a * cs.x - b * cs.y, hi = b * cs.x + a * cs.y;
    if (part == 0) {
        q[h * 128 + i] = lo;
        q[h * 128 + 64 + i] = hi;
    } else {
        kvcur[h * 128 + i] = lo;
        kvcur[h * 128 + 64 + i] = hi;
    }
}
template [[host_name("dec_qkv_q")]] kernel void dec_qkv<int8_t>(constant LmArgs &, device const int8_t *,
    device const float *, device const float *, device const float *, device const float2 *, device float *,
    device float *, uint, uint, ushort, ushort);
template [[host_name("dec_qkv_h")]] kernel void dec_qkv<half>(constant LmArgs &, device const half *,
    device const float *, device const float *, device const float *, device const float2 *, device float *,
    device float *, uint, uint, ushort, ushort);

// Causal attention over the cache for keys [k0, k1), one simdgroup per (query, head): lanes take
// 32 keys at a time for the scores, then 4 dims each for the values. Returns the unnormalized
// accumulator, running max and sum so the decode split can merge chunks.
struct AttnPartial { float4 acc; float m, l; };

// One head's cache. The prompt's keys (positions < prompt, the picture) stay F16 and meet the
// plain query q. Generated keys are turned by the unnormalized 128-point Hadamard H (H^T H = 128 I)
// and stored in int8 with a scale per row, so they meet the rotated query qr: qr . (H k) = 128 q . k.
// The current position's key comes unrotated in F32 (kcur). Values are int8 with a scale per row.
struct KvRows {
    device const half *kp; int prompt;
    device const char *k; device const float *ks;
    device const char *v; device const float *vs;
};

template <typename QR>
static inline AttnPartial attend(QR qr, device const float *q, KvRows kv, int k0, int k1, int cur,
                                 device const float *kcur, device const float *vcur, ushort lane) {
    AttnPartial r = {float4(0.0f), -INFINITY, 0.0f};
    const float scale = 0.088388347648318441f;  // 128^-0.5
    const float rscale = scale / 128.0f;
    for (int j0 = k0; j0 < k1; j0 += 32) {
        const int j = j0 + lane;
        float s = -INFINITY, vs = 1.0f;
        if (j == cur) {
            float acc = 0.0f;
            UNROLL for (int d = 0; d < 32; ++d)
                acc += dot(*(device const float4 *)(q + 4 * d), *(device const float4 *)(kcur + 4 * d));
            s = acc * scale;
        } else if (j < k1 && j < kv.prompt) {
            device const half4 *kp = (device const half4 *)(kv.kp + ulong(j) * 128);
            float acc = 0.0f;
            UNROLL for (int d = 0; d < 32; ++d) {
                const float4 k4 = float4(kp[d]);
                const float4 qd = *(device const float4 *)(q + 4 * d);
                acc += dot(qd, k4);
            }
            s = acc * scale;
            vs = kv.vs[j];
        } else if (j < k1) {
            device const char4 *kp = (device const char4 *)(kv.k + ulong(j) * 128);
            float acc = 0.0f;
            UNROLL for (int d = 0; d < 32; ++d) acc += dot(float4(qr[4 * d], qr[4 * d + 1], qr[4 * d + 2], qr[4 * d + 3]), float4(kp[d]));
            s = acc * kv.ks[j] * rscale;
            vs = kv.vs[j];
        }
        const float bm = simd_max(s);
        const float mn = max(r.m, bm);
        const float corr = precise::exp(r.m - mn);
        const float pj = j < k1 ? precise::exp(s - mn) : 0.0f;
        r.l = r.l * corr + simd_sum(pj);
        r.acc *= corr;
        const int nb = min(32, k1 - j0);
        const float wj = pj * vs;
        if (nb == 32 && (cur < j0 || cur >= j0 + 32)) {
            // a full block from the cache: eight rows of v in flight, added in key order
            device const char *vb = kv.v + ulong(j0) * 128 + lane * 4;
            UNROLL for (int t0 = 0; t0 < 32; t0 += 8) {
                char4 vv[8];
                UNROLL for (int t = 0; t < 8; ++t) vv[t] = *(device const char4 *)(vb + (t0 + t) * 128);
                UNROLL for (int t = 0; t < 8; ++t) r.acc += simd_shuffle(wj, ushort(t0 + t)) * float4(vv[t]);
            }
        } else {
            for (int t = 0; t < nb; ++t) {
                const float wt = simd_shuffle(wj, ushort(t));
                const float4 v4 = j0 + t == cur ? *(device const float4 *)(vcur + lane * 4)
                                                : float4(*(device const char4 *)(kv.v + ulong(j0 + t) * 128 + lane * 4));
                r.acc += wt * v4;
            }
        }
        r.m = mn;
    }
    return r;
}

// Prefill: grid (tokens, 10) simdgroups as threadgroups of 32.
kernel void lm_attn_prefill(constant LmArgs &p [[buffer(0)]],
                            device const float *q [[buffer(1)]],
                            device const half *kprompt [[buffer(2)]],
                            device const char *vcache [[buffer(3)]],
                            device const float *vscale [[buffer(4)]],
                            device half *out [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.x), h = int(tg.y);
    if (t >= p.tokens) return;
    const int pos = p.pos0 + t;
    device const float *qp = q + ulong(t) * 1280 + h * 128;
    const ulong rows = (ulong(p.layer) * 10 + h) * p.max_ctx;
    const KvRows kv = {kprompt + (ulong(p.layer) * 10 + h) * p.tokens * 128, p.tokens, nullptr, nullptr,
                       vcache + rows * 128, vscale + rows};
    const AttnPartial r = attend(qp, qp, kv, 0, pos + 1, -1, nullptr, nullptr, lane);
    *(device half4 *)(out + ulong(t) * 1280 + h * 128 + lane * 4) = half4(r.acc / r.l);
}

// silu(gate) * up over interleaved rows: in [rows][2 * inter] float, out [rows][inter] half.
kernel void swiglu_rows(device const float *in [[buffer(0)]],
                        device half *out [[buffer(1)]],
                        constant int2 &shape [[buffer(2)]],   // (rows, inter)
                        uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x), r = int(gid.y);
    if (i >= shape.y || r >= shape.x) return;
    device const float *row = in + ulong(r) * 2 * shape.y;
    out[ulong(r) * shape.y + i] = half(silu(row[2 * i]) * row[2 * i + 1]);
}

// Router: softmax over 64 expert logits (F32 weights, F32 input), greedy top-k, weights are the
// raw softmax probabilities (norm_topk_prob = false, routed_scaling_factor = 1).
// One threadgroup of 256 threads per token.
// Softmax over 64 router logits (a = experts 0..31, b = 32..63, one per lane), then the top_k
// experts and their probabilities. The lower expert index wins a tie, like torch.topk.
template <typename IP, typename FP>
static inline void softmax_topk(float a, float b, int top_k, ushort lane, IP ids, FP wts) {
    const float mx = simd_max(max(a, b));
    a = precise::exp(a - mx);
    b = precise::exp(b - mx);
    const float sum = simd_sum(a + b);
    a /= sum;
    b /= sum;
    for (int k = 0; k < top_k; ++k) {
        float v = a; int idx = lane;
        if (b > a) { v = b; idx = lane + 32; }
        const float best = simd_max(v);
        const int pick = simd_min(v == best ? idx : 1 << 30);
        if (lane == 0) { ids[k] = pick; wts[k] = best; }
        if (pick == lane) a = -1.0f;
        if (pick == lane + 32) b = -1.0f;
    }
}

// Decode: RMSNorm x into x_out, then the 64 router logits, one threadgroup each. moe_gate_up picks
// the experts from them.
kernel void dec_router(constant RouteArgs &p [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device const float *w [[buffer(2)]],      // [64][cols]
                       device float *logits [[buffer(3)]],      // [64]
                       device const float *norm [[buffer(4)]],
                       device float *x_out [[buffer(5)]],
                       uint g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xr[1280];
    threadgroup float red[32];
    stage(xr, x, p.cols, tid, 256, norm, red);
    if (g == 0) for (int c = tid; c < p.cols; c += 256) x_out[c] = xr[c];
    device const float *wr = w + ulong(g) * p.cols;
    float s = 0.0f;
    for (int c = tid; c < p.cols; c += 256) s += xr[c] * wr[c];
    s = tg_sum(s, red, tid, 256);
    if (tid == 0) logits[g] = s;
}

kernel void lm_router(constant RouteArgs &p [[buffer(0)]],
                      device const float *x [[buffer(1)]],      // [tokens][cols]
                      device const float *w [[buffer(2)]],      // [64][cols]
                      device int *ids [[buffer(3)]],            // [tokens][top_k]
                      device float *wts [[buffer(4)]],
                      uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float logits[64];
    threadgroup float xr[1280];
    stage(xr, x + ulong(t) * p.cols, p.cols, tid, 256);
    for (int e = sg; e < p.experts; e += 8) {
        device const float *wr = w + ulong(e) * p.cols;
        float s = 0.0f;
        for (int c = lane; c < p.cols; c += 32) s += xr[c] * wr[c];
        s = simd_sum(s);
        if (lane == 0) logits[e] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    softmax_topk(logits[lane], logits[lane + 32], p.top_k, lane, ids + ulong(t) * p.top_k, wts + ulong(t) * p.top_k);
}

// Gather normalized rows into expert order: xs[i] = x[perm[i]].
kernel void gather_rows(device const half *x [[buffer(0)]],
                        device const int *perm [[buffer(1)]],
                        device half *xs [[buffer(2)]],
                        constant int2 &shape [[buffer(3)]],   // (rows, cols)
                        uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x), r = int(gid.y);
    if (c >= shape.y || r >= shape.x) return;
    xs[ulong(r) * shape.y + c] = x[ulong(perm[r]) * shape.y + c];
}

// x[t] += shared[t] + sum_k wts[t][k] * ys[slot[t][k]]
kernel void moe_combine(device float *x [[buffer(0)]],
                        device const float *shared [[buffer(1)]],
                        device const float *ys [[buffer(2)]],
                        device const int *slot [[buffer(3)]],
                        device const float *wts [[buffer(4)]],
                        constant int3 &shape [[buffer(5)]],    // (tokens, cols, top_k)
                        uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x), t = int(gid.y);
    if (c >= shape.y || t >= shape.x) return;
    float routed = 0.0f;
    for (int k = 0; k < shape.z; ++k) {
        const int s = slot[t * shape.z + k];
        routed += ys[ulong(s) * shape.y + c] * wts[t * shape.z + k];
    }
    x[ulong(t) * shape.y + c] += routed + shared[ulong(t) * shape.y + c];
}

// ---------------------------------------------------------------------------------------------
// Language model: decode (one token, no host round trip between steps)
// ---------------------------------------------------------------------------------------------

// y[r] = dot(W[r], x) * scale[r] (+ residual[r]), with x RMS-normalized by `norm` when given.
// Threadgroups of 256 threads, 8 rows each.
template <typename WT>
kernel void gemv(constant GemvArgs &p [[buffer(0)]],
                 device const WT *W [[buffer(1)]],
                 device const float *scale [[buffer(2)]],
                 device const float *x [[buffer(3)]],
                 device float *y [[buffer(4)]],
                 device const float *residual [[buffer(5)]],
                 device const float *norm [[buffer(6)]],
                 threadgroup float *xs [[threadgroup(0)]],
                 uint tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[32];
    stage(xs, x, p.cols, tid, 256, norm, red);
    const int r = int(tg) * 8 + sg;
    if (r >= p.rows) return;
    float v = row_dot<WT>(W + ulong(r) * p.cols, (threadgroup const float *)xs, p.cols, lane);
    if (scale) v *= scale[r];
    if (p.has_residual) v += residual[r];
    if (lane == 0) y[r] = v;
}
#define GEMV_INST(NAME, WT)                                                                           \
    template [[host_name(NAME)]] kernel void gemv<WT>(constant GemvArgs &, device const WT *,        \
        device const float *, device const float *, device float *, device const float *,             \
        device const float *, threadgroup float *, uint, uint, ushort, ushort);
GEMV_INST("gemv_q", int8_t)
GEMV_INST("gemv_h", half)
// A matrix in the pack as rows of `cols` values: INT8 with an F32 scale per row, F16, or INT4
// (code + 8, two per byte, low nibble first) with an F16 scale per group of 32.
template <typename WT>
struct Rows {
    device const WT *w;
    device const float *s;
    int cols;
    Rows(device const void *w_, device const void *s_, int c) : w((device const WT *)w_), s((device const float *)s_), cols(c) {}
    template <typename XP>
    float dot(ulong r, XP x, ushort lane) const {
        const float v = row_dot<WT>(w + r * cols, x, cols, lane);
        return s ? v * s[r] : v;
    }
};

struct Q4Rows {
    device const uchar *w;
    device const half *g;
    int cols;
    Q4Rows(device const void *w_, device const void *g_, int c) : w((device const uchar *)w_), g((device const half *)g_), cols(c) {}
    template <typename XP>
    float dot(ulong r, XP x, ushort lane) const {
        device const uchar *wr = w + r * (cols / 2);
        device const half *gr = g + r * (cols / 32);
        float acc = 0.0f;
        for (int c = lane * 8; c < cols; c += 256) {
            const uint q = *(device const uint *)(wr + c / 2);
            float part = 0.0f;
            UNROLL for (int j = 0; j < 8; ++j) part += float(int((q >> (4 * j)) & 15u) - 8) * x[c + j];
            acc += part * float(gr[c / 32]);
        }
        return simd_sum(acc);
    }
};

// act[s][i] = silu(dot(W[e][2i], x)) * dot(W[e][2i + 1], x) for routed slot s with e = ids[s];
// with ids null, slot s uses matrix block s (the shared expert or the dense MLP).
// Grid: (ceil(inter / 8), slots) threadgroups of 256.
template <typename R>
kernel void gemv_gate_up(constant MoeArgs &p [[buffer(0)]],
                         device const void *W [[buffer(1)]],         // [experts][2 inter][cols]
                         device const void *scale [[buffer(2)]],
                         device const float *x [[buffer(3)]],
                         device const int *ids [[buffer(4)]],
                         device float *act [[buffer(5)]],            // [slots][inter]
                         device const float *norm [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[1280];
    threadgroup float red[32];
    stage(xs, x, p.cols, tid, 256, norm, red);
    const int i = int(tg.x) * 8 + sg, s = int(tg.y);
    if (i >= p.inter) return;
    const R rows(W, scale, p.cols);
    const ulong row = ulong(ids ? ids[s] : s) * 2 * p.inter + 2 * i;
    const float g = rows.dot(row, (threadgroup const float *)xs, lane);
    const float u = rows.dot(row + 1, (threadgroup const float *)xs, lane);
    if (lane == 0) act[ulong(s) * p.inter + i] = silu(g) * u;
}
#define GATE_UP_INST(NAME, R)                                                                      \
    template [[host_name(NAME)]] kernel void gemv_gate_up<R>(constant MoeArgs &, device const void *, \
        device const void *, device const float *, device const int *, device float *, device const float *, \
        uint2, uint, ushort, ushort);
GATE_UP_INST("gemv_gate_up_q", Rows<int8_t>)
GATE_UP_INST("gemv_gate_up_h", Rows<half>)
GATE_UP_INST("gemv_gate_up_q4", Q4Rows)

// Routed slots 0..top_k-1 (expert ids[s], inter rows) and the shared expert as two more slots of
// inter rows each (shared_inter == 2 inter): act[s][i] and act_shared[i] = silu(gate) * up.
// x is already normalized. Grid: (inter / 8, top_k + 2) threadgroups of 256.
template <typename RR, typename RS>
kernel void moe_gate_up(constant MoeArgs &p [[buffer(0)]],
                        device const void *Wr [[buffer(1)]],
                        device const void *sr [[buffer(2)]],
                        device const void *Ws [[buffer(3)]],
                        device const void *ss [[buffer(4)]],
                        device const float *x [[buffer(5)]],
                        device const float *logits [[buffer(6)]],   // [64] from dec_router
                        device float *act [[buffer(7)]],
                        device float *act_shared [[buffer(8)]],
                        device int *ids_out [[buffer(9)]],
                        device float *wts_out [[buffer(10)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[1280];
    threadgroup int ids[8];
    threadgroup float wts[8];
    if (sg == 0) softmax_topk(logits[lane], logits[lane + 32], p.top_k, lane, ids, wts);
    stage(xs, x, p.cols, tid, 256);
    if (tg.x == 0 && tg.y == 0 && tid < uint(p.top_k)) { ids_out[tid] = ids[tid]; wts_out[tid] = wts[tid]; }
    const int i = int(tg.x) * 8 + sg, s = int(tg.y);
    if (i >= p.inter) return;
    threadgroup const float *xt = xs;
    if (s < p.top_k) {
        const RR rows(Wr, sr, p.cols);
        const ulong row = ulong(ids[s]) * 2 * p.inter + 2 * i;
        const float g = rows.dot(row, xt, lane), u = rows.dot(row + 1, xt, lane);
        if (lane == 0) act[ulong(s) * p.inter + i] = silu(g) * u;
    } else {
        const RS rows(Ws, ss, p.cols);
        const int j = (s - p.top_k) * p.inter + i;
        const float g = rows.dot(ulong(2 * j), xt, lane), u = rows.dot(ulong(2 * j + 1), xt, lane);
        if (lane == 0) act_shared[j] = silu(g) * u;
    }
}
#define MOE_GATE_UP_INST(NAME, RR, RS)                                                                 \
    template [[host_name(NAME)]] kernel void moe_gate_up<RR, RS>(constant MoeArgs &, device const void *, \
        device const void *, device const void *, device const void *, device const float *,               \
        device const float *, device float *, device float *, device int *, device float *, uint2, uint, ushort, ushort);
MOE_GATE_UP_INST("moe_gate_up_q", Rows<int8_t>, Rows<int8_t>)
MOE_GATE_UP_INST("moe_gate_up_h", Rows<half>, Rows<half>)
MOE_GATE_UP_INST("moe_gate_up_q4", Q4Rows, Rows<int8_t>)

// x[o] += sum_s wts[s] * dot(Wd[ids[s]][o], act[s]) + dot(Ws[o], act_shared)
// Grid: ceil(cols / 8) threadgroups of 256.
template <typename RD, typename RS>
kernel void moe_down(constant MoeArgs &p [[buffer(0)]],
                     device const void *Wd [[buffer(1)]],          // [experts][cols][inter]
                     device const void *sd [[buffer(2)]],
                     device const void *Ws [[buffer(3)]],          // [cols][shared_inter]
                     device const void *ss [[buffer(4)]],
                     device const float *act [[buffer(5)]],        // [top_k][inter]
                     device const float *act_shared [[buffer(6)]], // [shared_inter]
                     device const int *ids [[buffer(7)]],
                     device const float *wts [[buffer(8)]],
                     device float *x [[buffer(9)]],
                     uint tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const int o = int(tg) * 8 + sg;
    if (o >= p.cols) return;
    const RD routed(Wd, sd, p.inter);
    const RS shared(Ws, ss, p.shared_inter);
    float v = 0.0f;
    for (int s = 0; s < p.top_k; ++s) v += routed.dot(ulong(ids[s]) * p.cols + o, act + s * p.inter, lane) * wts[s];
    const float sh = shared.dot(ulong(o), act_shared, lane);
    if (lane == 0) x[o] += v + sh;
}
#define DOWN_INST(NAME, RD, RS)                                                                   \
    template [[host_name(NAME)]] kernel void moe_down<RD, RS>(constant MoeArgs &, device const void *, \
        device const void *, device const void *, device const void *, device const float *,          \
        device const float *, device const int *, device const float *, device float *, uint, ushort, ushort);
DOWN_INST("moe_down_q", Rows<int8_t>, Rows<int8_t>)
DOWN_INST("moe_down_h", Rows<half>, Rows<half>)
DOWN_INST("moe_down_q4", Q4Rows, Rows<int8_t>)

// INT4 rows to F16 for the prefill GEMMs. Grid: (cols / 2, rows).
kernel void dequant_q4(device const uchar *w [[buffer(0)]],
                       device const half *g [[buffer(1)]],
                       device half *out [[buffer(2)]],
                       constant int2 &shape [[buffer(3)]],    // (rows, cols)
                       uint2 gid [[thread_position_in_grid]]) {
    const int b = int(gid.x), r = int(gid.y), cols = shape.y;
    if (2 * b >= cols || r >= shape.x) return;
    const uchar q = w[ulong(r) * (cols / 2) + b];
    const float s = float(g[ulong(r) * (cols / 32) + (2 * b) / 32]);
    out[ulong(r) * cols + 2 * b] = half(float(int(q & 15) - 8) * s);
    out[ulong(r) * cols + 2 * b + 1] = half(float(int(q >> 4) - 8) * s);
}

// x = embed[tokens[step]] * scale
template <typename WT>
kernel void lm_embed_token(constant DecodeArgs &p [[buffer(0)]],
                           device const int *tokens [[buffer(1)]],
                           device const WT *embed [[buffer(2)]],
                           device const float *scale [[buffer(3)]],
                           device float *x [[buffer(4)]],
                           uint c [[thread_position_in_grid]]) {
    if (c >= 1280) return;
    const int id = tokens[p.step];
    x[c] = float(embed[ulong(id) * 1280 + c]) * (scale ? scale[id] : 1.0f);
}
template [[host_name("lm_embed_token_q")]] kernel void lm_embed_token<int8_t>(constant DecodeArgs &,
    device const int *, device const int8_t *, device const float *, device float *, uint);
template [[host_name("lm_embed_token_h")]] kernel void lm_embed_token<half>(constant DecodeArgs &,
    device const int *, device const half *, device const float *, device float *, uint);

// Decode attention, split over key chunks: partial (m, l, acc[128]) per (chunk, head).
// Grid: (chunks, 10) threadgroups of 32 (one simdgroup); chunk c covers keys [c*len, (c+1)*len).
kernel void lm_attn_decode(constant DecodeArgs &p [[buffer(0)]],
                           device const float *q [[buffer(1)]],      // [1280]
                           device const char *kcache [[buffer(2)]],
                           device const char *vcache [[buffer(3)]],
                           device const float *vscale [[buffer(4)]],
                           device const float *kvcur [[buffer(5)]],  // [k | v] of p.pos
                           device float *part [[buffer(6)]],         // [10][chunks][130]
                           device const float *kscale [[buffer(7)]],
                           device const half *kprompt [[buffer(8)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float qr[128];
    const int c = int(tg.x), h = int(tg.y);
    {
        // lane holds dims lane + 32 b; bits 5 and 6 of the index within the lane, 0 to 4 across lanes
        float4 v = float4(q[h * 128 + lane], q[h * 128 + 32 + lane], q[h * 128 + 64 + lane], q[h * 128 + 96 + lane]);
        v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        UNROLL for (ushort m = 1; m < 32; m <<= 1) {
            const float4 o = simd_shuffle_xor(v, m);
            v = (lane & m) ? o - v : v + o;
        }
        qr[lane] = v.x; qr[32 + lane] = v.y; qr[64 + lane] = v.z; qr[96 + lane] = v.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int keys = p.pos + 1;
    const int len = (keys + p.chunks - 1) / p.chunks;
    const int k0 = c * len, k1 = min(keys, k0 + len);
    const ulong rows = (ulong(p.layer) * 10 + h) * p.max_ctx;
    const KvRows kv = {kprompt + (ulong(p.layer) * 10 + h) * p.prompt * 128, p.prompt, kcache + rows * 128, kscale + rows,
                       vcache + rows * 128, vscale + rows};
    AttnPartial r = {float4(0.0f), -INFINITY, 0.0f};
    if (k0 < k1)
        r = attend((threadgroup const float *)qr, q + h * 128, kv, k0, k1, p.pos, kvcur + h * 128, kvcur + 1280 + h * 128, lane);
    device float *o = part + (ulong(h) * p.chunks + c) * 130;
    *(device float4 *)(o + lane * 4) = r.acc;
    if (lane == 0) { o[128] = r.m; o[129] = r.l; }
}

// Merge the chunks of each head into out[1280], and quantize k, v of p.pos into the cache.
// Grid: 10 threadgroups of 128.
kernel void lm_attn_merge(constant DecodeArgs &p [[buffer(0)]],
                          device const float *part [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          device const float *kvcur [[buffer(3)]],
                          device char *kcache [[buffer(4)]],
                          device char *vcache [[buffer(5)]],
                          device float *vscale [[buffer(6)]],
                          device float *kscale [[buffer(7)]],
                          uint h [[threadgroup_position_in_grid]],
                          uint d [[thread_index_in_threadgroup]]) {
    threadgroup float w[256];
    threadgroup float red[32];
    threadgroup float qred[8];
    threadgroup float kx[128];
    {
        // the key turned by H as lm_attn_decode turns the query: bits 0 to 4 across lanes, 5 and 6 across simdgroups
        const ushort lane = ushort(d & 31);
        float k = kvcur[h * 128 + d];
        UNROLL for (ushort m = 1; m < 32; m <<= 1) {
            const float o = simd_shuffle_xor(k, m);
            k = (lane & m) ? o - k : k + o;
        }
        kx[d] = k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k = (d & 32) ? kx[d ^ 32] - k : k + kx[d ^ 32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kx[d] = k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k = (d & 64) ? kx[d ^ 64] - k : k + kx[d ^ 64];
        const float vx = kvcur[1280 + h * 128 + d];
        const float vm = simd_max(abs(vx)), km = simd_max(abs(k));
        if (lane == 0) { qred[d >> 5] = vm; qred[4 + (d >> 5)] = km; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float va = max(max(qred[0], qred[1]), max(qred[2], qred[3]));
        const float ka = max(max(qred[4], qred[5]), max(qred[6], qred[7]));
        const ulong r = (ulong(p.layer) * 10 + h) * p.max_ctx + p.pos;
        kcache[r * 128 + d] = kv_q8(k, kv_inv(ka));
        vcache[r * 128 + d] = kv_q8(vx, kv_inv(va));
        if (d == 0) { vscale[r] = va / 127.0f; kscale[r] = ka / 127.0f; }
    }
    device const float *ph = part + ulong(h) * p.chunks * 130;
    float m = -INFINITY;
    for (int c = d; c < p.chunks; c += 128) m = max(m, ph[c * 130 + 128]);
    m = simd_max(m);
    if ((d & 31) == 0) red[d >> 5] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(max(red[0], red[1]), max(red[2], red[3]));
    float l = 0.0f;
    for (int c = d; c < p.chunks; c += 128) {
        const float lc = ph[c * 130 + 129];
        const float wc = lc == 0.0f ? 0.0f : precise::exp(ph[c * 130 + 128] - m);
        w[c] = wc;
        l += lc * wc;
    }
    l = tg_sum(l, red + 4, d, 128);
    // the loads go out eight at a time; the sum keeps its chunk order
    float acc = 0.0f;
    int c = 0;
    for (; c + 8 <= p.chunks; c += 8) {
        float v[8];
        UNROLL for (int j = 0; j < 8; ++j) v[j] = ph[(c + j) * 130 + d];
        UNROLL for (int j = 0; j < 8; ++j) acc += v[j] * w[c + j];
    }
    for (; c < p.chunks; ++c) acc += ph[c * 130 + d] * w[c];
    out[h * 128 + d] = acc / l;
}

// Greedy (temperature 0) or Gumbel-max sampling over the logits; writes tokens[step + 1].
// One threadgroup of 1024 threads. Ties go to the lower index, like torch.argmax.
static inline float gumbel(uint seed, uint step, uint i) {
    uint h = seed ^ (step * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu);
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    const float u = (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -precise::log(-precise::log(u));
}

kernel void lm_pick(constant DecodeArgs &p [[buffer(0)]],
                    device const float *logits [[buffer(1)]],
                    constant int &vocab [[buffer(2)]],
                    device int *tokens [[buffer(3)]],
                    uint tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup float red[32];
    float best = -INFINITY;
    int idx = 0x7fffffff;
    if (p.temperature > 0.0f) {
        // Sampling draws from the top_k logits, like Transformers' default top_k: the kept set is the
        // union of each thread's 8 largest logits (the top 50 of 129,280 never put 9 in one thread's
        // 126), cut by the bisection between the largest kept logit and 64 below it that stops where
        // fewer than top_k kept logits lie above. A count >= top_k at `mid` means the top_k-th
        // largest kept logit is >= mid, so the bisection needs only that logit. Each thread maximum
        // is kept, which bounds that logit from below; the lists are built only from logits above
        // the bound (they agree with the full lists there, and the cut lies above it), then merged
        // per simdgroup and across simdgroups. Then Gumbel-max over the kept logits above the cut.
        threadgroup float sgtop[32][64];
        const int kk = min(p.top_k, 64);
        float tmax = -INFINITY;
        for (int i0 = tid; i0 < vocab; i0 += 16 * 1024) {
            float vb[16];
            UNROLL for (int u = 0; u < 16; ++u) vb[u] = i0 + u * 1024 < vocab ? logits[i0 + u * 1024] : -INFINITY;
            UNROLL for (int u = 0; u < 16; ++u) tmax = max(tmax, vb[u]);
        }
        // the top_k-th largest thread maximum
        {
            float head = tmax;
            for (int n = 0; n < kk; ++n) {
                const float top = simd_max(head);
                const ushort who = simd_min(head == top ? lane : ushort(32));
                if (lane == who) head = -INFINITY;
                if (lane == 0) sgtop[sg][n] = top;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            int at = 0;
            float kth = -INFINITY;
            for (int n = 0; n < kk; ++n) {
                const float head = at < kk ? sgtop[lane][at] : -INFINITY;
                const float top = simd_max(head);
                const ushort who = simd_min(head == top ? lane : ushort(32));
                if (lane == who) ++at;
                kth = top;
            }
            if (lane == 0) red[2] = kth;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float floor_kept = red[2] - 1e-3f;
        float tv[8];
        int ti[8];
        UNROLL for (int j = 0; j < 8; ++j) { tv[j] = -INFINITY; ti[j] = 0; }
        for (int i0 = tid; i0 < vocab; i0 += 16 * 1024) {
            float vb[16];
            UNROLL for (int u = 0; u < 16; ++u) vb[u] = i0 + u * 1024 < vocab ? logits[i0 + u * 1024] : -INFINITY;
            UNROLL for (int u = 0; u < 16; ++u) {
                float v = vb[u];
                if (!(v >= floor_kept && v > tv[7])) continue;
                int k = i0 + u * 1024;
                UNROLL for (int j = 0; j < 8; ++j) {
                    if (v > tv[j]) {
                        const float tvj = tv[j]; const int tij = ti[j];
                        tv[j] = v; ti[j] = k; v = tvj; k = tij;
                    }
                }
            }
        }
        {
            int at = 0;
            for (int n = 0; n < kk; ++n) {
                float head = -INFINITY;
                UNROLL for (int j = 0; j < 8; ++j) head = at == j ? tv[j] : head;
                const float top = simd_max(head);
                const ushort who = simd_min(head == top ? lane : ushort(32));
                if (lane == who) ++at;
                if (lane == 0) sgtop[sg][n] = top;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            int at = 0;
            float mx = -INFINITY, kth = -INFINITY;
            for (int n = 0; n < kk; ++n) {
                const float head = at < kk ? sgtop[lane][at] : -INFINITY;
                const float top = simd_max(head);
                const ushort who = simd_min(head == top ? lane : ushort(32));
                if (lane == who) ++at;
                if (n == 0) mx = top;
                kth = top;
            }
            if (lane == 0) { red[0] = mx; red[1] = kth; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mx = red[0], kth = red[1];
        float lo = mx - 64.0f, hi = mx;
        for (int it = 0; it < 20; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (kth >= mid) lo = mid; else hi = mid;
        }
        UNROLL for (int j = 0; j < 8; ++j) {
            if (tv[j] < lo) continue;
            const float v = tv[j] / p.temperature + gumbel(p.seed, uint(p.step), uint(ti[j]));
            if (v > best || (v == best && ti[j] < idx)) { best = v; idx = ti[j]; }
        }
    } else {
        for (int i0 = tid; i0 < vocab; i0 += 16 * 1024) {
            float vb[16];
            UNROLL for (int u = 0; u < 16; ++u) vb[u] = i0 + u * 1024 < vocab ? logits[i0 + u * 1024] : -INFINITY;
            UNROLL for (int u = 0; u < 16; ++u) if (vb[u] > best) { best = vb[u]; idx = i0 + u * 1024; }
        }
    }
    float m = simd_max(best);
    int mi = simd_min(best == m ? idx : 0x7fffffff);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { bv[sg] = m; bi[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    best = bv[lane];
    idx = bi[lane];
    m = simd_max(best);
    mi = simd_min(best == m ? idx : 0x7fffffff);
    if (lane == 0) tokens[p.step + 1] = mi;
}
