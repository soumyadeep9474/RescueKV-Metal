// Qwen3 model kernels: embedding, RMSNorm, Q4_K / Q6_K matrix-vector and
// matrix-matrix products, QK-norm with RoPE, FP16 cache append and SwiGLU.
// Weight formats follow the GGUF block layouts; the code is written from the
// format description, not copied from llama.cpp.
#include "common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant uint FC_WTYPE [[function_constant(RKV_FC_WTYPE)]];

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

// 16 consecutive weights starting at in-block index i (a multiple of 16).
inline void q4k_dequant16(device const BlockQ4K* b, uint i, thread half* out) {
  const uint s = i / 32;
  const uchar2 sm = q4k_scale_min(s, b->scales);
  const float d = float(b->d) * float(sm.x), m = float(b->dmin) * float(sm.y);
  device const uchar* q = b->qs + 32 * (s / 2) + (i % 32);
  if (s & 1) {
    for (uint k = 0; k < 16; ++k) out[k] = half(d * float(q[k] >> 4) - m);
  } else {
    for (uint k = 0; k < 16; ++k) out[k] = half(d * float(q[k] & 15) - m);
  }
}

inline void q6k_dequant16(device const BlockQ6K* b, uint i, thread half* out) {
  const uint h = i / 128, r = i % 128, quarter = r / 32, l0 = r % 32;
  const float d = float(b->d) * float(b->scales[8 * h + l0 / 16 + 2 * quarter]);
  device const uchar* ql = b->ql + 64 * h + l0 + ((quarter & 1) ? 32 : 0);
  device const uchar* qh = b->qh + 32 * h + l0;
  const uint shl = quarter >= 2 ? 4 : 0, shh = 2 * quarter;
  for (uint k = 0; k < 16; ++k) {
    const int q = ((ql[k] >> shl) & 15) | (((qh[k] >> shh) & 3) << 4);
    out[k] = half(d * float(q - 32));
  }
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
// One simdgroup computes MV_NR rows; 8 lanes share a 256-weight block and each
// lane handles 32 of its weights. y[r] = sum_k W[r][k] x[k] (+ y[r]).
#define MV_NR 2
#define MV_NSG 2

kernel void matvec_q4k(
    device const uchar*  W [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant MatvecArgs& a [[buffer(3)]],
    uint   tg   [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint row0 = (tg * MV_NSG + sg) * MV_NR;
  if (row0 >= a.n_out) return;
  const uint nb = a.n_in / 256;
  const ushort bo = lane >> 3, sub = lane & 7, j = sub >> 1, hf = sub & 1;
  float acc[MV_NR] = {0.0f, 0.0f};
  for (uint b = bo; b < nb; b += 4) {
    device const float4* xl = (device const float4*)(x + 256 * b + 64 * j + 16 * hf);
    device const float4* xh = xl + 8;
    const float4 l0 = xl[0], l1 = xl[1], l2 = xl[2], l3 = xl[3];
    const float4 h0 = xh[0], h1 = xh[1], h2 = xh[2], h3 = xh[3];
    const float sl = dot(l0 + l1 + l2 + l3, float4(1.0f));
    const float sh = dot(h0 + h1 + h2 + h3, float4(1.0f));
    for (ushort r = 0; r < MV_NR; ++r) {
      const uint row = row0 + r;
      if (row >= a.n_out) break;
      device const BlockQ4K* blk = (device const BlockQ4K*)(W + size_t(row) * a.row_bytes) + b;
      const uint4 q = *((device const uint4*)(blk->qs + 32 * j + 16 * hf));
      float dl = 0.0f, dh = 0.0f;
      dl += dot(float4(q.x & 15, (q.x >> 8) & 15, (q.x >> 16) & 15, (q.x >> 24) & 15), l0);
      dh += dot(float4((q.x >> 4) & 15, (q.x >> 12) & 15, (q.x >> 20) & 15, (q.x >> 28) & 15), h0);
      dl += dot(float4(q.y & 15, (q.y >> 8) & 15, (q.y >> 16) & 15, (q.y >> 24) & 15), l1);
      dh += dot(float4((q.y >> 4) & 15, (q.y >> 12) & 15, (q.y >> 20) & 15, (q.y >> 28) & 15), h1);
      dl += dot(float4(q.z & 15, (q.z >> 8) & 15, (q.z >> 16) & 15, (q.z >> 24) & 15), l2);
      dh += dot(float4((q.z >> 4) & 15, (q.z >> 12) & 15, (q.z >> 20) & 15, (q.z >> 28) & 15), h2);
      dl += dot(float4(q.w & 15, (q.w >> 8) & 15, (q.w >> 16) & 15, (q.w >> 24) & 15), l3);
      dh += dot(float4((q.w >> 4) & 15, (q.w >> 12) & 15, (q.w >> 20) & 15, (q.w >> 28) & 15), h3);
      const uchar2 s0 = q4k_scale_min(2 * j, blk->scales), s1 = q4k_scale_min(2 * j + 1, blk->scales);
      acc[r] += float(blk->d) * (float(s0.x) * dl + float(s1.x) * dh) -
                float(blk->dmin) * (float(s0.y) * sl + float(s1.y) * sh);
    }
  }
  for (ushort r = 0; r < MV_NR; ++r) {
    const uint row = row0 + r;
    const float s = simd_sum(acc[r]);
    if (lane == 0 && row < a.n_out) y[row] = a.accumulate ? y[row] + s : s;
  }
}

kernel void matvec_q6k(
    device const uchar*  W [[buffer(0)]],
    device const float*  x [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant MatvecArgs& a [[buffer(3)]],
    uint   tg   [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint row0 = (tg * MV_NSG + sg) * MV_NR;
  if (row0 >= a.n_out) return;
  const uint nb = a.n_in / 256;
  const ushort bo = lane >> 3, sub = lane & 7, h = sub >> 2, l0 = (sub & 3) * 8;
  float acc[MV_NR] = {0.0f, 0.0f};
  for (uint b = bo; b < nb; b += 4) {
    device const float4* xb = (device const float4*)(x + 256 * b + 128 * h + l0);
    const float4 x1a = xb[0], x1b = xb[1], x2a = xb[8], x2b = xb[9];
    const float4 x3a = xb[16], x3b = xb[17], x4a = xb[24], x4b = xb[25];
    const float sx1 = dot(x1a + x1b, float4(1.0f)), sx2 = dot(x2a + x2b, float4(1.0f));
    const float sx3 = dot(x3a + x3b, float4(1.0f)), sx4 = dot(x4a + x4b, float4(1.0f));
    for (ushort r = 0; r < MV_NR; ++r) {
      const uint row = row0 + r;
      if (row >= a.n_out) break;
      device const BlockQ6K* blk = (device const BlockQ6K*)(W + size_t(row) * a.row_bytes) + b;
      device const uchar* qa = blk->ql + 64 * h + l0;
      device const uchar* qb = qa + 32;
      device const uchar* qh = blk->qh + 32 * h + l0;
      float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
      for (ushort k = 0; k < 8; ++k) {
        const uint A = qa[k], B = qb[k], Hh = qh[k];
        const float xa = k < 4 ? x1a[k] : x1b[k - 4];
        const float xb2 = k < 4 ? x2a[k] : x2b[k - 4];
        const float xc = k < 4 ? x3a[k] : x3b[k - 4];
        const float xd = k < 4 ? x4a[k] : x4b[k - 4];
        s1 += float((A & 15) | ((Hh & 3) << 4)) * xa;
        s2 += float((B & 15) | (((Hh >> 2) & 3) << 4)) * xb2;
        s3 += float((A >> 4) | (((Hh >> 4) & 3) << 4)) * xc;
        s4 += float((B >> 4) | (((Hh >> 6) & 3) << 4)) * xd;
      }
      device const char* sc = blk->scales + 8 * h + l0 / 16;
      acc[r] += float(blk->d) * (float(sc[0]) * (s1 - 32.0f * sx1) + float(sc[2]) * (s2 - 32.0f * sx2) +
                                 float(sc[4]) * (s3 - 32.0f * sx3) + float(sc[6]) * (s4 - 32.0f * sx4));
    }
  }
  for (ushort r = 0; r < MV_NR; ++r) {
    const uint row = row0 + r;
    const float s = simd_sum(acc[r]);
    if (lane == 0 && row < a.n_out) y[row] = a.accumulate ? y[row] + s : s;
  }
}

// ---- Matrix-matrix (prefill): Y[N][M] = X[N][K] * W[M][K]^T (+ Y) -------------------------
// Tile: 64 weight rows x 32 tokens, k-step 32. Weights are dequantized to half
// in threadgroup memory; 4 simdgroups each own a 32 x 16 sub-tile of 8x8 MMAs.
#define GM_BM 64
#define GM_BN 32
#define GM_BK 32
#define GM_WS 40
#define GM_XS 40

kernel void gemm(
    device const uchar* W    [[buffer(0)]],
    device const float* X    [[buffer(1)]],
    device float*       Y    [[buffer(2)]],
    constant GemmArgs&  a    [[buffer(3)]],
    threadgroup half*   smem [[threadgroup(0)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
  threadgroup half* Ws = smem;
  threadgroup half* Xs = smem + GM_BM * GM_WS;
  const uint m0 = tg.x * GM_BM, n0 = tg.y * GM_BN;
  const uint sm = 32 * (sg >> 1), sn = 16 * (sg & 1);
  simdgroup_float8x8 acc[4][2];
  for (uint i = 0; i < 4; ++i)
    for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint wr = tid >> 1, wh = tid & 1;
  device const uchar* wrow = W + size_t(m0 + wr) * a.row_bytes;
  const uint xr = tid >> 2, xp = tid & 3;
  const bool xvalid = n0 + xr < a.n_tok;
  device const float* xrow = X + size_t(xvalid ? n0 + xr : 0) * a.x_stride;

  for (uint k0 = 0; k0 < a.n_in; k0 += GM_BK) {
    half wv[16];
    const uint blk = k0 / 256, i = k0 % 256 + 16 * wh;
    if (FC_WTYPE == RKV_TYPE_Q4K) {
      q4k_dequant16((device const BlockQ4K*)wrow + blk, i, wv);
    } else if (FC_WTYPE == RKV_TYPE_Q6K) {
      q6k_dequant16((device const BlockQ6K*)wrow + blk, i, wv);
    } else {
      device const float* wf = (device const float*)wrow + k0 + 16 * wh;
      for (uint k = 0; k < 16; ++k) wv[k] = half(wf[k]);
    }
    for (uint k = 0; k < 16; ++k) Ws[wr * GM_WS + 16 * wh + k] = wv[k];
    const float4 xa = xvalid ? *((device const float4*)(xrow + k0 + 8 * xp)) : float4(0.0f);
    const float4 xb = xvalid ? *((device const float4*)(xrow + k0 + 8 * xp + 4)) : float4(0.0f);
    threadgroup half4* xd = (threadgroup half4*)(Xs + xr * GM_XS + 8 * xp);
    xd[0] = half4(xa);
    xd[1] = half4(xb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < GM_BK; kk += 8) {
      simdgroup_half8x8 A[4], B[2];
      for (uint i2 = 0; i2 < 4; ++i2) simdgroup_load(A[i2], Ws + (sm + 8 * i2) * GM_WS + kk, GM_WS);
      for (uint j = 0; j < 2; ++j) simdgroup_load(B[j], Xs + (sn + 8 * j) * GM_XS + kk, GM_XS, ulong2(0, 0), true);
      for (uint i2 = 0; i2 < 4; ++i2)
        for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i2][j], A[i2], B[j], acc[i2][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* stage = (threadgroup float*)smem;  // [32 tokens][64 rows]
  for (uint i = 0; i < 4; ++i)
    for (uint j = 0; j < 2; ++j)
      simdgroup_store(acc[i][j], stage + (sn + 8 * j) * GM_BM + sm + 8 * i, GM_BM, ulong2(0, 0), true);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < GM_BN * GM_BM; idx += 128) {
    const uint n = idx / GM_BM, m = idx % GM_BM;
    if (n0 + n < a.n_tok) {
      device float* dst = Y + size_t(n0 + n) * a.y_stride + m0 + m;
      *dst = a.accumulate ? *dst + stage[idx] : stage[idx];
    }
  }
}

// The same product on the matrix units (MetalPerformancePrimitives): tile of
// 64 weight rows x BN tokens, k-step 64. Weights are dequantized and
// activations converted to half in threadgroup memory; 4 simdgroups run
// C[BN][64] += X[BN][64] * W[64][64]^T into a cooperative float tensor,
// which starts from Y when accumulating.
#define GT_BM 64
#define GT_BK 64
#define GT_LD 72

inline void dequant32(device const uchar* row, uint k, thread half* out) {
  if (FC_WTYPE == RKV_TYPE_Q4K) {
    device const BlockQ4K* b = (device const BlockQ4K*)row + k / 256;
    q4k_dequant16(b, k % 256, out);
    q4k_dequant16(b, k % 256 + 16, out + 16);
  } else if (FC_WTYPE == RKV_TYPE_Q6K) {
    device const BlockQ6K* b = (device const BlockQ6K*)row + k / 256;
    q6k_dequant16(b, k % 256, out);
    q6k_dequant16(b, k % 256 + 16, out + 16);
  } else if (FC_WTYPE == RKV_TYPE_F16) {
    for (uint i = 0; i < 32; ++i) out[i] = ((device const half*)row)[k + i];
  } else {
    for (uint i = 0; i < 32; ++i) out[i] = half(((device const float*)row)[k + i]);
  }
}

template <uint BN>
kernel void gemm_tensor(
    device const uchar* W    [[buffer(0)]],
    device const float* X    [[buffer(1)]],
    device float*       Y    [[buffer(2)]],
    constant GemmArgs&  a    [[buffer(3)]],
    threadgroup half*   smem [[threadgroup(0)]],  // W [64][GT_LD], X [BN][GT_LD]
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
  using namespace mpp::tensor_ops;
  using TgT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  threadgroup half* Ws = smem;
  threadgroup half* Xs = smem + GT_BM * GT_LD;
  const uint m0 = tg.x * GT_BM, n0 = tg.y * BN;
  TgT tW(Ws, dextents<int32_t, 2>(GT_BK, GT_BM), array<int32_t, 2>{1, GT_LD});
  TgT tX(Xs, dextents<int32_t, 2>(GT_BK, int(BN)), array<int32_t, 2>{1, GT_LD});
  constexpr auto desc = matmul2d_descriptor(int(BN), GT_BM, GT_BK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto C = op.template get_destination_cooperative_tensor<TgT, TgT, float>();
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.n_out, a.n_tok),
                                                               array<int32_t, 2>{1, int(a.y_stride)});
  auto mY = tY.slice(m0, n0);
  if (a.accumulate) {
    C.load(mY);
  } else {
    for (uint16_t i = 0; i < C.get_capacity(); ++i)
      if (C.is_valid_element(i)) C[i] = 0.0f;
  }
  const uint wr = tid >> 1, wh = tid & 1;
  device const uchar* wrow = W + size_t(m0 + wr) * a.row_bytes;
  for (uint k0 = 0; k0 < a.n_in; k0 += GT_BK) {
    half wv[32];
    dequant32(wrow, k0 + 32 * wh, wv);
    threadgroup half4* wd = (threadgroup half4*)(Ws + wr * GT_LD + 32 * wh);
    for (uint i = 0; i < 8; ++i) wd[i] = half4(wv[4 * i], wv[4 * i + 1], wv[4 * i + 2], wv[4 * i + 3]);
    for (uint i = tid; i < BN * (GT_BK / 4); i += 128) {
      const uint r = i / (GT_BK / 4), c = i % (GT_BK / 4);
      const float4 v = n0 + r < a.n_tok ? *((device const float4*)(X + size_t(n0 + r) * a.x_stride + k0) + c) : float4(0.0f);
      *((threadgroup half4*)(Xs + r * GT_LD) + c) = half4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tW, C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  C.store(mY);
}
template [[host_name("gemm_tensor_32")]] kernel void gemm_tensor<32>(device const uchar*, device const float*, device float*,
                                                                    constant GemmArgs&, threadgroup half*, uint2, ushort);
template [[host_name("gemm_tensor_64")]] kernel void gemm_tensor<64>(device const uchar*, device const float*, device float*,
                                                                    constant GemmArgs&, threadgroup half*, uint2, ushort);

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
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint head = tg.x, t = tg.y;
  if (head < a.n_q) {
    const size_t o = (size_t(t) * a.n_q + head) * (RKV_D / 4);
    ((device float4*)q_att)[o + lane] = ((device const float4*)q)[o + lane] * a.q_scale;
  } else {
    const uint h = head - a.n_q;
    const size_t src = (size_t(t) * a.n_kv + h) * (RKV_D / 4);
    const size_t dst = (size_t(h) * a.head_stride + a.pos0 + t) * (RKV_D / 4);
    Kc[dst + lane] = half4(((device const float4*)k)[src + lane]);
    Vc[dst + lane] = half4(((device const float4*)v)[src + lane]);
  }
}

// ---- SwiGLU: h = silu(g) * u ----------------------------------------------------------------
kernel void swiglu(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float*       h [[buffer(2)]],
    constant uint&      n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
  if (i >= n) return;
  const float x = g[i];
  h[i] = x / (1.0f + exp(-x)) * u[i];
}

// ---- Residual add (used when a projection cannot accumulate in place) ---------------------
kernel void add_inplace(
    device float*       y [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
  if (i < n) y[i] += x[i];
}
