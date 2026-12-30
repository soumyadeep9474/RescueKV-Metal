// Qwen3 model kernels: embedding, RMSNorm, Q4_K / Q6_K matrix-vector and
// matrix-matrix products, QK-norm with RoPE, FP16 cache append and SwiGLU.
// Weight formats follow the GGUF block layouts; the code is written from the
// format description, not copied from llama.cpp.
#include "common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant uint FC_WTYPE [[function_constant(RKV_FC_WTYPE)]];
constant bool FC_BAL_ [[function_constant(RKV_FC_BAL)]];  // fp16_append: balanced Keys (src/key_balance.h)
constant bool FC_BAL = is_function_constant_defined(FC_BAL_) ? FC_BAL_ : false;

struct BlockQ4K {   // 256 weights: w = d * sc * q - dmin * m, 8 sub-blocks of 32
  half d;
  half dmin;
  uchar scales[12]; // 6-bit scales and mins
  uchar qs[128];    // sub-block 2j: low nibbles of qs[32j..], 2j+1: high nibbles
};
struct BlockQ6K {   // 256 weights: w = d * sc * (q - 32), 16 sub-blocks of 16
  uchar ql[128];
  uchar qh[64];
  char scales[16];
  half d;
};
static_assert(sizeof(BlockQ4K) == 144, "Q4_K block is 144 bytes");
static_assert(sizeof(BlockQ6K) == 210, "Q6_K block is 210 bytes");

inline uchar2 q4k_scale_min(uint j, device const uchar* q) {
  if (j < 4) return uchar2(q[j] & 63, q[j + 4] & 63);
  return uchar2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

inline float q4k_elem(device const uchar* row, uint e) {
  device const BlockQ4K* b = (device const BlockQ4K*)row + e / 256;
  const uint i = e % 256, s = i / 32, l = i % 32;
  const uchar2 sm = q4k_scale_min(s, b->scales);
  const uchar q = b->qs[32 * (s / 2) + l];
  const float v = (s & 1) ? float(q >> 4) : float(q & 15);
  return float(b->d) * float(sm.x) * v - float(b->dmin) * float(sm.y);
}

inline float q6k_elem(device const uchar* row, uint e) {
  device const BlockQ6K* b = (device const BlockQ6K*)row + e / 256;
  const uint i = e % 256, h = i / 128, r = i % 128, quarter = r / 32, l = r % 32;
  const uchar lo = b->ql[64 * h + l + ((quarter & 1) ? 32 : 0)];
  const uchar hi = b->qh[32 * h + l];
  const int q = ((lo >> (quarter >= 2 ? 4 : 0)) & 15) | (((hi >> (2 * quarter)) & 3) << 4);
  return float(b->d) * float(b->scales[8 * h + l / 16 + 2 * quarter]) * float(q - 32);
}

// ---- Embedding ------------------------------------------------------------------------
kernel void embed(
    device const uchar*  W   [[buffer(0)]],
    device const int*    tok [[buffer(1)]],
    device float*        x   [[buffer(2)]],
    constant EmbedArgs&  a   [[buffer(3)]],
    uint   t   [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]])
{
  device const uchar* row = W + size_t(tok[t]) * a.row_bytes;
  for (uint e = tid; e < a.n_embd; e += ntg) {
    float v;
    if (a.type == RKV_TYPE_Q4K) v = q4k_elem(row, e);
    else if (a.type == RKV_TYPE_Q6K) v = q6k_elem(row, e);
    else if (a.type == RKV_TYPE_F16) v = float(((device const half*)row)[e]);
    else v = ((device const float*)row)[e];
    x[size_t(t) * a.n_embd + e] = v;
  }
}

// ---- RMSNorm: one threadgroup per row ----------------------------------------------------
kernel void rmsnorm(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       y   [[buffer(2)]],
    constant NormArgs&  a   [[buffer(3)]],
    threadgroup float*  red [[threadgroup(0)]],
    uint   row  [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort ntg  [[threads_per_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  device const float* xr = x + size_t(row) * a.x_stride;
  float ss = 0.0f;
  for (uint i = tid; i < a.n; i += ntg) {
    const float v = xr[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < (uint(ntg) + 31) / 32; ++s) total += red[s];
  const float r = rsqrt(total / float(a.n) + a.eps);
  device float* yr = y + size_t(row) * a.y_stride;
  for (uint i = tid; i < a.n; i += ntg) yr[i] = xr[i] * r * w[i];
}

// ---- Matrix-vector (decode) ------------------------------------------------------------
// y[row] = sum_k W[row][k] x[k] (+ y[row]), one simdgroup per row: 8 lanes
// share a block of 256 weights, 32 each. A lane requests all it needs of a
// block before it uses any of it, so that its loads overlap.

// d * scale of sub-blocks 2 j and 2 j + 1, then dmin * min of the two, from the
// 16 bytes in front of a block's weights.
inline float4 q4k_header(uint4 w, uint j) {
  const half2 d = as_type<half2>(w.x);
  const uint s = 16 * (j & 1), a = w.y >> s, b = w.z >> s, c = w.w >> s;
  const uint4 m = uint4(a, a >> 8, b, b >> 8);  // sub-blocks 4 .. 7 have their top two bits here
  const uint4 v = j < 2 ? m & 63u : (uint4(c, c >> 8, c >> 4, c >> 12) & 15u) | ((m >> 2) & 48u);
  return float4(d.xxyy) * float4(v);
}

kernel void matvec_q4k(
    device const uchar*  W [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant MatvecArgs& a [[buffer(3)]],
    uint   row  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  // The lane's weights: 16 bytes, the low halves of sub-block 2 j and the high
  // halves of 2 j + 1. Byte p of four words is taken at once and left in its
  // place, which gives the codes times 2^(8 p), or 2^(8 p + 4).
  const uint nb = a.n_in / 256, j = lane / 2 % 4, i = lane % 2;
  const float4 low = float4(1.0f, 0x1p-8f, 0x1p-16f, 0x1p-24f), high = low * 0x1p-4f;
  float acc = 0.0f;
  for (uint b = lane / 8; b < nb; b += 4) {
    device const uchar* blk = W + size_t(row) * a.row_bytes + b * sizeof(BlockQ4K);
    device const float4* xb = x + b * 64 + j * 16 + i * 4;
    float4 in[8];
#pragma clang loop unroll(full)
    for (uint k = 0; k < 4; ++k) {
      in[k] = xb[k];
      in[4 + k] = xb[8 + k];
    }
    const uint4 head = uint4(*(device const packed_uint4*)blk);
    const uint4 q = uint4(*(device const packed_uint4*)(blk + 16 + j * 32 + i * 16));
    const float4x4 l = transpose(float4x4(in[0], in[1], in[2], in[3]));  // l[p]: the inputs of byte p
    const float4x4 h = transpose(float4x4(in[4], in[5], in[6], in[7]));
    float dl = 0.0f, dh = 0.0f;
#pragma clang loop unroll(full)
    for (uint p = 0; p < 4; ++p) {
      dl += low[p] * dot(float4(q & (15u << (8 * p))), l[p]);
      dh += high[p] * dot(float4(q & (240u << (8 * p))), h[p]);
    }
    const float4 s = q4k_header(head, j);
    acc += s.x * dl + s.y * dh - (s.z * dot(l[0] + l[1] + l[2] + l[3], float4(1.0f)) + s.w * dot(h[0] + h[1] + h[2] + h[3], float4(1.0f)));
  }
  const float s = simd_sum(acc);
  if (lane == 0) y[row] = a.accumulate ? y[row] + s : s;
}

kernel void matvec_q6k(
    device const uchar*  W [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant MatvecArgs& a [[buffer(3)]],
    uint   row  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  // The lane's weights: elements 8 i .. + 7 of the four quarters of half h of
  // a block. A Q6_K block has 210 bytes, so words are read as packed ushorts.
  const uint nb = a.n_in / 256, h = lane / 4 % 2, i = lane % 4;
  auto words = [](device const uchar* p) { return as_type<uint2>(ushort4(*(device const packed_ushort4*)p)); };
  float acc = 0.0f;
  for (uint b = lane / 8; b < nb; b += 4) {
    device const uchar* blk = W + size_t(row) * a.row_bytes + b * sizeof(BlockQ6K);
    device const float4* xb = x + b * 64 + h * 32 + i * 2;
    const uint2 even = words(blk + h * 64 + i * 8), odd = words(blk + h * 64 + i * 8 + 32);  // low 4 bits: quarters 0, 2 and 1, 3
    const uint2 top = words(blk + 128 + h * 32 + i * 8);                                      // high 2 bits of all four
    const uint2 scales = words(blk + 192 + h * 8) >> (8 * (i / 2));                           // bytes 0 and 2 of each word
    const float d = float(*(device const half*)(blk + 208));
    float4 in[8], dots = 0.0f, sums = 0.0f;  // of quarter q: in[2 q], in[2 q + 1]
#pragma clang loop unroll(full)
    for (uint q = 0; q < 8; ++q) in[q] = xb[q / 2 * 8 + q % 2];
#pragma clang loop unroll(full)
    for (uint w = 0; w < 2; ++w) {
      const uint e = even[w], o = odd[w], t = top[w];
      const uint4 c = uint4((e & 0x0F0F0F0Fu) | ((t & 0x03030303u) << 4), (o & 0x0F0F0F0Fu) | ((t & 0x0C0C0C0Cu) << 2),
                            ((e >> 4) & 0x0F0F0F0Fu) | (t & 0x30303030u), ((o >> 4) & 0x0F0F0F0Fu) | ((t & 0xC0C0C0C0u) >> 2));
#pragma clang loop unroll(full)
      for (uint q = 0; q < 4; ++q) {
        dots[q] += dot(float4(as_type<uchar4>(c[q])), in[2 * q + w]);
        sums[q] += dot(in[2 * q + w], float4(1.0f));
      }
    }
    const char4 s0 = as_type<char4>(scales.x), s1 = as_type<char4>(scales.y);
    acc += d * dot(float4(s0.x, s0.z, s1.x, s1.z), dots - 32.0f * sums);
  }
  const float s = simd_sum(acc);
  if (lane == 0) y[row] = a.accumulate ? y[row] + s : s;
}

// ---- Matrix-matrix: Y[N][M] = X[N][K] * W[M][K]^T (+ Y) ----------------------------------
// On the matrix units (MetalPerformancePrimitives). A threadgroup computes GT_BM
// output columns, one per weight row, for BN tokens per simdgroup. Per k-step
// it dequantizes a tile of GT_BM x BK weights to half in threadgroup memory.
// Each simdgroup then multiplies that tile with its own tokens, read as half
// from device memory (to_half writes them), and adds the product to a
// cooperative float tensor, which starts from Y when accumulating.
//
// The shape decides the speed: a simdgroup keeps a matrix unit busy with 1,024
// to 2,048 outputs, and with one product over several simdgroups most shapes
// reach half of that. Sharing the tile divides the cost of dequantizing it.
//
// With FC_XSCALE, row n of X was multiplied by the power of two xs[n], which
// brought it into the range of half; its output row is divided by it.
#define GT_BM 32

constant bool FC_XSCALE [[function_constant(RKV_FC_XSCALE)]];

inline half4 q4k_half4(uint q, float d, float m) {
  return half4(d * float4(q & 15, (q >> 8) & 15, (q >> 16) & 15, (q >> 24) & 15) - m);
}

// 32 consecutive weights of a row as 8 half4, from index k, a multiple of 32.
// A tensor starts at a multiple of 8 bytes and a Q6_K block has 210, hence the
// packed types.
inline void dequant32(device const uchar* row, uint k, threadgroup half4* out) {
  if (FC_WTYPE == RKV_TYPE_Q4K) {
    device const BlockQ4K* b = (device const BlockQ4K*)row + k / 256;
    const uint s = (k % 256) / 32, shift = 4 * (s & 1);
    const uchar2 sm = q4k_scale_min(s, b->scales);
    const float d = float(b->d) * float(sm.x), m = float(b->dmin) * float(sm.y);
    device const packed_uint4* qs = (device const packed_uint4*)(b->qs + 32 * (s / 2));
    for (uint i = 0; i < 2; ++i) {
      const uint4 q = uint4(qs[i]) >> shift;
      out[4 * i] = q4k_half4(q.x, d, m);
      out[4 * i + 1] = q4k_half4(q.y, d, m);
      out[4 * i + 2] = q4k_half4(q.z, d, m);
      out[4 * i + 3] = q4k_half4(q.w, d, m);
    }
  } else if (FC_WTYPE == RKV_TYPE_Q6K) {
    device const BlockQ6K* b = (device const BlockQ6K*)row + k / 256;
    const uint h = (k % 256) / 128, quarter = (k % 128) / 32;
    device const packed_ushort2* ql = (device const packed_ushort2*)(b->ql + 64 * h + 32 * (quarter & 1));
    device const packed_ushort2* qh = (device const packed_ushort2*)(b->qh + 32 * h);
    const ushort shl = quarter >= 2 ? 4 : 0, shh = 2 * quarter;
    for (uint i = 0; i < 8; ++i) {
      const float d = float(b->d) * float(b->scales[8 * h + 2 * quarter + i / 4]);
      const ushort2 lo = ushort2(ql[i]) >> shl, hi = ushort2(qh[i]) >> shh;
      const ushort2 even = (lo & 15) | ((hi & 3) << 4), odd = ((lo >> 8) & 15) | (((hi >> 8) & 3) << 4);
      out[i] = half4(d * (float4(even.x, odd.x, even.y, odd.y) - 32.0f));
    }
  } else if (FC_WTYPE == RKV_TYPE_F16) {
    device const packed_half4* w = (device const packed_half4*)((device const half*)row + k);
    for (uint i = 0; i < 8; ++i) out[i] = half4(w[i]);
  } else {
    device const packed_float4* w = (device const packed_float4*)((device const float*)row + k);
    for (uint i = 0; i < 8; ++i) out[i] = half4(float4(w[i]));
  }
}

template <uint BN, uint BK>
kernel void gemm_tensor(
    device const uchar*  W    [[buffer(0)]],
    device half*         X    [[buffer(1)]],  // [n_tok][n_in]
    device float*        Y    [[buffer(2)]],
    constant GemmArgs&   a    [[buffer(3)]],
    device const float*  xs   [[buffer(4), function_constant(FC_XSCALE)]],  // [n_tok]
    threadgroup half*    tile [[threadgroup(0)]],                           // [GT_BM][BK]
    uint2  tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg  [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]])
{
  using namespace mpp::tensor_ops;
  using XTensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using WTensor = tensor<threadgroup half, extents<int32_t, BK, GT_BM>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(BN, GT_BM, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto C = op.template get_destination_cooperative_tensor<XTensor, WTensor, float>();
  XTensor tX(X, dextents<int32_t, 2>(a.n_in, a.n_tok));
  WTensor tW(tile, extents<int32_t, BK, GT_BM>());
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.n_out, a.n_tok),
                                                               array<int32_t, 2>{1, int(a.y_stride)});
  const uint m0 = tg.x * GT_BM, n0 = (tg.y * nsg + sg) * BN;
  const bool active = n0 < a.n_tok;  // simdgroups past the last token only help to dequantize
  auto mY = tY.slice(m0, active ? n0 : 0);

  bool scaled = false;  // a row of this simdgroup has a scale other than 1 (rare)
  if (FC_XSCALE)
    for (uint n = n0; n < min(n0 + BN, a.n_tok); ++n) scaled |= xs[n] != 1.0f;
  auto row_scale = [&](uint16_t i) {
    const uint n = n0 + uint(C.get_multidimensional_index(i)[1]);
    return n < a.n_tok ? xs[n] : 1.0f;
  };
  if (a.accumulate && active) {
    C.load(mY);
    if (scaled)
      for (uint16_t i = 0; i < C.get_capacity(); ++i)
        if (C.is_valid_element(i)) C[i] *= row_scale(i);
  } else {
    for (uint16_t i = 0; i < C.get_capacity(); ++i)
      if (C.is_valid_element(i)) C[i] = 0.0f;
  }
  for (uint k0 = 0; k0 < a.n_in; k0 += BK) {
    for (uint i = tid; i < GT_BM * BK / 32; i += 32 * nsg) {
      const uint r = i / (BK / 32), c = i % (BK / 32) * 32;
      dequant32(W + size_t(m0 + r) * a.row_bytes, k0 + c, (threadgroup half4*)(tile + r * BK + c));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
      auto mX = tX.slice(k0, n0);
      op.run(mX, tW, C);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!active) return;
  if (scaled)
    for (uint16_t i = 0; i < C.get_capacity(); ++i)
      if (C.is_valid_element(i)) C[i] /= row_scale(i);
  C.store(mY);
}
#define GEMM_TENSOR(BN, BK)                                                                                 \
  template [[host_name("gemm_tensor_" #BN "_" #BK)]] kernel void gemm_tensor<BN, BK>(                       \
      device const uchar*, device half*, device float*, constant GemmArgs&, device const float*, threadgroup half*, \
      uint2, ushort, ushort, ushort);
GEMM_TENSOR(32, 64)
GEMM_TENSOR(32, 128)
GEMM_TENSOR(64, 64)
GEMM_TENSOR(64, 128)
GEMM_TENSOR(64, 256)

// Activations for gemm_tensor: xh[row][n] = half(x[row][n]), with FC_XSCALE
// times xs[row]. One threadgroup per row.
kernel void to_half(
    device const float4* x  [[buffer(0)]],
    device half4*        xh [[buffer(1)]],
    constant uint&       n  [[buffer(2)]],  // elements per row, a multiple of 4
    device const float*  xs [[buffer(3), function_constant(FC_XSCALE)]],
    uint   row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]])
{
  const float s = FC_XSCALE ? xs[row] : 1.0f;
  const size_t r = size_t(row) * (n / 4);
  for (uint i = tid; i < n / 4; i += ntg) xh[r + i] = half4(x[r + i] * s);
}

// ---- QK-norm and RoPE, in place ----------------------------------------------------------
// One simdgroup per (head, token). Heads [0, n_q) are queries, then n_kv keys.
// NEOX RoPE pairs element i with i + 64, which sits in lane l ^ 16.
kernel void qk_norm_rope(
    device float*        q        [[buffer(0)]],
    device float*        k        [[buffer(1)]],
    device const float*  qw       [[buffer(2)]],
    device const float*  kw       [[buffer(3)]],
    device const float*  inv_freq [[buffer(4)]],
    constant RopeArgs&   a        [[buffer(5)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint head = tg.x, t = tg.y;
  const bool isq = head < a.n_q;
  device float4* v = isq ? (device float4*)(q + (size_t(t) * a.n_q + head) * RKV_D)
                         : (device float4*)(k + (size_t(t) * a.n_kv + head - a.n_q) * RKV_D);
  device const float4* w = (device const float4*)(isq ? qw : kw);
  float4 x = v[lane];
  const float ss = simd_sum(dot(x, x));
  x = x * rsqrt(ss / float(RKV_D) + a.eps) * w[lane];
  const float4 o = simd_shuffle_xor(x, ushort(16));
  const float pos = float(a.pos0 + t);
  const uint i0 = 4 * (lane & 15);
  float4 c, s;
  for (uint e = 0; e < 4; ++e) {
    const float th = pos * inv_freq[i0 + e];
    c[e] = precise::cos(th);
    s[e] = precise::sin(th);
  }
  v[lane] = lane < 16 ? x * c - o * s : x * c + o * s;
}

// ---- FP16 cache append: K, V -> cache rows [pos0, pos0 + n_tok); q -> q * scale -------------
kernel void fp16_append(
    device const float* q     [[buffer(0)]],
    device const float* k     [[buffer(1)]],
    device const float* v     [[buffer(2)]],
    device float*       q_att [[buffer(3)]],
    device half4*       Kc    [[buffer(4)]],  // this layer: [n_kv][head_stride][128]
    device half4*       Vc    [[buffer(5)]],
    constant RopeArgs&  a     [[buffer(6)]],
    device const float4* bal  [[buffer(7), function_constant(FC_BAL)]],  // this layer: [n_kv][128]
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint head = tg.x, t = tg.y;
  if (head < a.n_q) {
    const size_t o = (size_t(t) * a.n_q + head) * (RKV_D / 4);
    float4 x = ((device const float4*)q)[o + lane];
    if (FC_BAL) x /= bal[head / (a.n_q / a.n_kv) * 32 + lane];
    ((device float4*)q_att)[o + lane] = x * a.q_scale;
  } else {
    const uint h = head - a.n_q;
    const size_t src = (size_t(t) * a.n_kv + h) * (RKV_D / 4);
    const size_t dst = (size_t(h) * a.head_stride + a.pos0 + t) * (RKV_D / 4);
    float4 x = ((device const float4*)k)[src + lane];
    if (FC_BAL) x *= bal[h * 32 + lane];
    Kc[dst + lane] = half4(x);
    Vc[dst + lane] = half4(((device const float4*)v)[src + lane]);
  }
}

// ---- SwiGLU: h = silu(g) * u ----------------------------------------------------------------
// One threadgroup per token. h can leave the range of half (Qwen3-8B reaches
// 103,221 in layer 2 when a text starts with "import"), and the GEMM that
// reads it converts to half, so each token also gets a scale for that: 1, or
// the power of two that brings its largest |h| into [2^14, 2^15).
kernel void swiglu(
    device const float* g   [[buffer(0)]],
    device const float* u   [[buffer(1)]],
    device float*       h   [[buffer(2)]],
    device float*       xs  [[buffer(3)]],  // [n_tok]
    constant uint&      n   [[buffer(4)]],  // elements per token
    threadgroup float*  red [[threadgroup(0)]],
    uint   t    [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort ntg  [[threads_per_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const size_t row = size_t(t) * n;
  float mx = 0.0f;
  for (uint i = tid; i < n; i += ntg) {
    const float x = g[row + i];
    const float v = x / (1.0f + exp(-x)) * u[row + i];
    h[row + i] = v;
    mx = max(mx, abs(v));
  }
  mx = simd_max(mx);
  if (lane == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  for (uint s = 0; s < (uint(ntg) + 31) / 32; ++s) mx = max(mx, red[s]);
  xs[t] = mx > 65504.0f ? ldexp(1.0f, 14 - ilogb(mx)) : 1.0f;
}
