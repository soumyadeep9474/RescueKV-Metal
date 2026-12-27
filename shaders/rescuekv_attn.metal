// RescueKV attention.
//
// Decode: a map kernel splits the sealed blocks into partials on 32-token
// boundaries; one simdgroup handles one partial of one KV head and scores
// every query head of its group, so each stored vector is unpacked once. The
// last partial of each head is the FP16 hot window. A merge kernel combines
// the partials and un-rotates the result. Queries arrive rotated and scaled
// by 1/sqrt(128); everything is attended in rotated space. Two map kernels:
// rkv_attn_map works a block of 32 tokens at a time (G = 1, 2 or 4 query
// heads per KV head); rkv_attn_map_tok, the phase 6 kernel, one token at a
// time (any G up to 8).
//
// Centered Keys: a quantized Key is mu + scale * c, so its score is
// q.mu + scale * (q.c). q.mu is computed once per head. Pool and hot rows are
// stored uncentered and scored as they are.
//
// Prefill: the kernel of fp16_attn_prefill (mpp_attn.h) with a tile loader
// that dequantizes sealed blocks (or copies pool rows) into threadgroup
// memory, then reads the scratch rows of the hot window and the chunk.
#include "common.h"
#include "mpp_attn.h"

constant uint FC_G      [[function_constant(RKV_FC_G)]];
constant bool FC_ROTATE [[function_constant(RKV_FC_ROTATE)]];
constant uint FC_KBITS  [[function_constant(RKV_FC_KBITS)]];
constant uint FC_VBITS  [[function_constant(RKV_FC_VBITS)]];
constant bool FC_KLLOYD [[function_constant(RKV_FC_KLLOYD)]];
constant bool FC_VLLOYD [[function_constant(RKV_FC_VLLOYD)]];
constant bool FC_PF_FAST [[function_constant(RKV_FC_PF_FAST)]];
constant bool FC_POOL8_ [[function_constant(RKV_FC_POOL8)]];
constant bool FC_POOL8 = is_function_constant_defined(FC_POOL8_) ? FC_POOL8_ : false;

// Elements 4c..4c+3 of pool row `slot` of one stream (common.h layout).
inline float4 pool_row(device const half4* pool, uint slots, uint stream, uint slot, uint c) {
  const size_t r = size_t(stream) * slots + slot;
  if (FC_POOL8) {
    device const half* scales = (device const half*)((device const char*)pool + size_t(2) * slots * RKV_D);
    return float4(((device const char4*)pool)[r * 32 + c]) * float(scales[r]);
  }
  return float4(pool[r * 32 + c]);
}

// Quantizer levels of elements 4c..4c+3 of a packed row (multiply by the scale).
inline float4 key_levels(const device uchar* row, ushort c) {
  if (FC_KBITS == 3) return FC_KLLOYD ? rkv_levels<3, true>(unpack3(row, c)) : rkv_levels<3, false>(unpack3(row, c));
  if (FC_KBITS == 4) return FC_KLLOYD ? rkv_levels<4, true>(unpack4(row, c)) : rkv_levels<4, false>(unpack4(row, c));
  return rkv_levels<8, false>(unpack8(row, c));
}
inline float4 value_levels(const device uchar* row, ushort c) {
  if (FC_VBITS == 3) return FC_VLLOYD ? rkv_levels<3, true>(unpack3(row, c)) : rkv_levels<3, false>(unpack3(row, c));
  if (FC_VBITS == 4) return FC_VLLOYD ? rkv_levels<4, true>(unpack4(row, c)) : rkv_levels<4, false>(unpack4(row, c));
  return rkv_levels<8, false>(unpack8(row, c));
}

// Online softmax over one more token for every query head of the group.
// `add[g]` is added to the score (q.mu for centered quantized Keys).
inline void rkv_attend(thread float* mx, thread float* sum, thread float4* o, const thread float4* qv, float4 k,
                       float4 v, const thread float* add, bool use_add) {
  for (uint g = 0; g < FC_G; ++g) {
    const float s = simd_sum(dot(qv[g], k)) + (use_add ? add[g] : 0.0f);
    const float m = max(mx[g], s), f = fast::exp(mx[g] - m), e = fast::exp(s - m);
    mx[g] = m;
    sum[g] = sum[g] * f + e;
    o[g] = o[g] * f + e * v;
  }
}

// The partial of query head g of KV head h: {max, sum, -, -, o[128]}.
inline void rkv_write_partial(device float* part, constant RkvAttnArgs& a, uint h, uint G, uint g, uint p, float mx,
                              float sum, float4 o, ushort lane) {
  device float* dst = part + ((h * G + g) * a.parts_total + p) * RKV_PART;
  if (lane == 0) {
    dst[0] = mx;
    dst[1] = sum;
  }
  ((device float4*)(dst + 4))[lane] = o;
}

// The hot window (FP16 rows, at most 64 tokens), one token at a time: the
// last partial of each KV head, in both map kernels.
inline void rkv_hot_partial(device const float* q, device const half4* hotK, device const half4* hotV,
                            device float* part, constant RkvAttnArgs& a, uint p, uint h, ushort lane) {
  float4 qv[8], o[8];
  float mx[8], sum[8], add[8];
  for (uint g = 0; g < FC_G; ++g) {
    qv[g] = ((device const float4*)(q + (h * FC_G + g) * RKV_D))[lane];
    o[g] = 0.0f;
    mx[g] = -FLT_MAX;
    sum[g] = 0.0f;
    add[g] = 0.0f;
  }
  for (uint i = 0; i < a.n_hot; ++i) {
    const size_t r = (size_t(h) * RKV_HOT + ((a.hot_first + i) & (RKV_HOT - 1))) * 32 + lane;
    rkv_attend(mx, sum, o, qv, float4(hotK[r]), float4(hotV[r]), add, false);
  }
  for (uint g = 0; g < FC_G; ++g) rkv_write_partial(part, a, h, FC_G, g, p, mx[g], sum[g], o[g], lane);
}

// ---- Decode, a block at a time ---------------------------------------------------------
// The per-token kernel below spends most of its time on work repeated for
// every token: a 32-lane sum per query head for each score, and the online
// softmax (two exponentials, and o rescaled) on every lane. This kernel works
// a block of 32 tokens at a time, in chunks of C = 32 / G tokens. On the M5,
// moving values between lanes costs far more than arithmetic (a shuffle per
// head and token took 0.2 ms of a 0.44 ms Value pass at 32K), so the design
// keeps such moves few.
//
// Keys: lane L dots its 4 elements with token (t ^ sigma) of the chunk for
// every query head, t = 0..C-1, sigma = L >> log2(G). Summing the C * G
// partials across lanes, by halving on the token bits (the xor in the token
// order lines the partners up, so no selects) and then on the head bits,
// leaves lane L with the score of token sigma for head L & (G - 1): about one
// shuffle per partial instead of the five of a simd_sum.
// Softmax: one max per head for the block, so o is rescaled once per block.
// Values: the weights go through threadgroup memory, so one load gives a
// token's weights for every head; each lane accumulates its 4 elements.
//
// Codes are not turned into levels. With uniform levels, the codes are
// masked in place in the lane's word and converted, giving code * 2^pos;
// the query is prescaled by 2^-pos, so the dot is sum(q * code), and
// a block's Values accumulate sum(w * code * 2^pos). The level offset
// (2^b - 1) / 2 is subtracted once per score (offset * sum(q)) and once per
// block (offset times the block's weights), before the block is added to o:
// once per partial would cancel a sum over hundreds of tokens and lose bits.
// The value scale goes into the weight. Lloyd-Max levels are looked up as
// before, with no prescale or offset.
//
// Rescued vectors: the seal writes codes and scales for every token, so the
// loops read every token from the codes. A rescued Key's score is then
// replaced by its pool row's; a rescued Value's weight is left out of the
// loop and applied to its pool row after the block is added to o.

// Where a lane's four codes sit in a packed row (unpack3/4/8 layout).
struct RkvLaneCodes {
  uint byte0;   // first byte of the lane's word in a row
  uint4 pos;    // bit of each code in the word
  uint4 mask;
  float4 pre;   // 2^-pos (uniform levels) or 1 (Lloyd-Max)
  float4 inv;   // 1 / pre (Lloyd-Max: 1)
  float off;    // (2^bits - 1) / 2 (uniform levels) or 0 (Lloyd-Max)
};

inline RkvLaneCodes rkv_lane_codes(uint bits, bool lloyd, ushort lane) {
  RkvLaneCodes f;
  const uint p0 = bits == 3 ? 4 * (lane & 1) : 0;
  f.byte0 = bits == 3 ? (3 * lane) >> 1 : (bits == 4 ? 2 * lane : 4 * lane);
  f.pos = p0 + bits * uint4(0, 1, 2, 3);
  f.mask = uint4((1u << bits) - 1u) << f.pos;
  f.pre = lloyd ? float4(1.0f) : ldexp(float4(1.0f), -int4(f.pos));
  f.inv = lloyd ? float4(1.0f) : ldexp(float4(1.0f), int4(f.pos));
  f.off = lloyd ? 0.0f : 0.5f * float((1u << bits) - 1u);
  return f;
}

// The lane's four values of a row (`p` points at its word): code * 2^pos, or
// the Lloyd-Max levels.
inline float4 rkv_code_values(const device uchar* p, RkvLaneCodes f, uint bits, bool lloyd) {
  const uint w = bits == 8 ? *(const device uint*)p : (uint(p[0]) | (uint(p[1]) << 8));
  if (lloyd) {
    const uint4 c = (uint4(w) & f.mask) >> f.pos;
    if (bits == 3) return float4(RKV_LLOYD3[c.x], RKV_LLOYD3[c.y], RKV_LLOYD3[c.z], RKV_LLOYD3[c.w]);
    return float4(RKV_LLOYD4[c.x], RKV_LLOYD4[c.y], RKV_LLOYD4[c.z], RKV_LLOYD4[c.w]);
  }
  return float4(uint4(w) & f.mask);
}

// Halving on the token bits: slot t gets slot t + D of lane L ^ (D * G), for
// D = C/2, ..., 1. Each step is its own instantiation with a constant trip
// count: with loops whose bound depends on an outer loop, the compiler left
// the array in memory and the sum took half the kernel's time.
template <uint G, uint D>
inline void rkv_fold_tokens(thread float (&s)[32]) {
  for (uint t = 0; t < D; ++t)
    for (uint g = 0; g < G; ++g) s[t * G + g] += simd_shuffle_xor(s[(t + D) * G + g], ushort(D * G));
  if constexpr (D > 1) rkv_fold_tokens<G, D / 2>(s);
}

// Halving on the head bits, D = G/2, ..., 1: lanes with bit D set keep the
// upper half of the heads, the others the lower half.
template <uint D>
inline void rkv_fold_heads(thread float (&s)[32], ushort lane) {
  const bool up = (lane & D) != 0;
  for (uint g = 0; g < D; ++g) {
    const float send = up ? s[g] : s[g + D], keep = up ? s[g + D] : s[g];
    s[g] = keep + simd_shuffle_xor(send, ushort(D));
  }
  if constexpr (D > 1) rkv_fold_heads<D / 2>(s, lane);
}

template <uint G>
inline void rkv_sealed_partial(device const float* q, device const uchar* kcodes, device const uchar* vcodes,
                               device const half* kscale, device const half* vscale, device const uint2* kdir,
                               device const uint2* vdir, device const half4* pool, device const float4* mu,
                               device float* part, constant RkvAttnArgs& a, uint p, uint h, ushort lane,
                               threadgroup float* tgw) {
  constexpr uint C = 32 / G;                            // tokens per chunk
  constexpr uint LG = G == 1 ? 0 : (G == 2 ? 1 : 2);    // log2(G)
  constexpr uint CMASK = 0xFFFFFFFFu >> (32 - C);
  const uint sig = lane >> LG;                          // the lane's token in a chunk, after the sum
  const uint gl = lane & (G - 1);                       // and its query head
  const RkvLaneCodes kf = rkv_lane_codes(FC_KBITS, FC_KLLOYD, lane);
  const RkvLaneCodes vf = rkv_lane_codes(FC_VBITS, FC_VLLOYD, lane);

  float4 qp[G], o[G];
  float qsum = 0.0f, qmu = 0.0f;  // of head gl: sum(q), q.mu
  const float4 m = a.center != 0 ? mu[h * 32 + lane] : float4(0.0f);
  for (uint g = 0; g < G; ++g) {
    const float4 qv = ((device const float4*)(q + (h * G + g) * RKV_D))[lane];
    qp[g] = qv * kf.pre;
    o[g] = 0.0f;
    const float s = simd_sum(qv.x + qv.y + qv.z + qv.w), sm = simd_sum(dot(qv, m));
    if (g == gl) {
      qsum = s;
      qmu = sm;
    }
  }
  const float qoff = kf.off * qsum;
  // Of head gl: the running max (the same on all its lanes) and this lane's
  // share of the weight sum.
  float mx = -FLT_MAX, l = 0.0f;

  const uint nb = a.head_stride / RKV_BLOCK;
  const uint b0 = p * a.part_tokens / RKV_BLOCK;
  const uint b1 = min(p * a.part_tokens + a.part_tokens, a.n_tokens) / RKV_BLOCK;
  const uint kcb = 16 * FC_KBITS, vcb = 16 * FC_VBITS;
  for (uint b = b0; b < b1; ++b) {
    const uint2 dk = kdir[h * nb + b], dv = vdir[h * nb + b];
    const size_t i0 = size_t(h) * a.head_stride + b * RKV_BLOCK;
    device const uchar* kc = kcodes + i0 * kcb + kf.byte0;
    device const uchar* vc = vcodes + i0 * vcb + vf.byte0;
    device const half* ks = kscale + i0;
    device const half* vs = vscale + i0;

    float sc[G];  // score of token c * C + sig, head gl
    for (uint c = 0; c < G; ++c) {
      float s[32];  // s[t * G + g]
      for (uint t = 0; t < C; ++t) {
        const float4 x = rkv_code_values(kc + (c * C + (t ^ sig)) * kcb, kf, FC_KBITS, FC_KLLOYD);
        for (uint g = 0; g < G; ++g) s[t * G + g] = dot(qp[g], x);
      }
      rkv_fold_tokens<G, C / 2>(s);
      if constexpr (G > 1) rkv_fold_heads<G / 2>(s, lane);
      sc[c] = fma(float(ks[c * C + sig]), s[0] - qoff, qmu);
      for (uint r = (dk.x >> (c * C)) & CMASK; r != 0; r &= r - 1u) {
        const uint j = ctz(r), t = c * C + j;
        const float4 x = pool_row(pool, a.slots, 0, dk.y + popcount(dk.x & ((1u << t) - 1u)), lane) * kf.inv;
        float e[32];  // only e[0..G-1]: the lane's dots, then its head's
        for (uint g = 0; g < G; ++g) e[g] = dot(qp[g], x);
        if constexpr (G > 1) rkv_fold_heads<G / 2>(e, lane);
        for (uint k = 0; k < 5 - LG; ++k) e[0] += simd_shuffle_xor(e[0], ushort(16 >> k));
        if (sig == j) sc[c] = e[0];
      }
    }

    float bm = sc[0];
    for (uint c = 1; c < G; ++c) bm = max(bm, sc[c]);
    for (uint k = 0; k < 5 - LG; ++k) bm = max(bm, simd_shuffle_xor(bm, ushort(16 >> k)));
    const float mn = max(mx, bm), f = fast::exp(mx - mn);
    mx = mn;
    float w[G], wv[G];  // weight of token c * C + sig for head gl; times its Value scale, 0 if rescued
    float sl = 0.0f, sq = 0.0f;
    for (uint c = 0; c < G; ++c) {
      const uint t = c * C + sig;
      w[c] = fast::exp(sc[c] - mn);
      wv[c] = ((dv.x >> t) & 1u) != 0 ? 0.0f : w[c] * float(vs[t]);
      sl += w[c];
      sq += wv[c];
    }
    l = l * f + sl;
    for (uint k = 0; k < 5 - LG; ++k) sq += simd_shuffle_xor(sq, ushort(16 >> k));  // over the block, per head

    // The weights through threadgroup memory: one load gives a token's
    // weights for every head.
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the previous block's reads are done
    for (uint c = 0; c < G; ++c) {
      tgw[c * 32 + lane] = wv[c];
      tgw[(G + c) * 32 + lane] = w[c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float4 ob[G];  // the block's sum of w * vs * code * 2^pos
    for (uint g = 0; g < G; ++g) ob[g] = 0.0f;
    for (uint c = 0; c < G; ++c)
      for (uint j = 0; j < C; ++j) {
        const float4 x = rkv_code_values(vc + (c * C + j) * vcb, vf, FC_VBITS, FC_VLLOYD);
        threadgroup const float* wj = tgw + c * 32 + j * G;  // token c * C + j, heads 0..G-1
        if constexpr (G == 4) {
          const float4 w4 = *(threadgroup const float4*)wj;
          for (uint g = 0; g < G; ++g) ob[g] += w4[g] * x;
        } else {
          for (uint g = 0; g < G; ++g) ob[g] += wj[g] * x;
        }
      }
    for (uint g = 0; g < G; ++g)
      o[g] = fma(o[g], simd_shuffle(f, ushort(g)), fma(ob[g], vf.pre, -vf.off * simd_shuffle(sq, ushort(g))));
    for (uint c = 0; c < G; ++c)
      for (uint r = (dv.x >> (c * C)) & CMASK; r != 0; r &= r - 1u) {
        const uint j = ctz(r), t = c * C + j;
        const float4 x = pool_row(pool, a.slots, 1, dv.y + popcount(dv.x & ((1u << t) - 1u)), lane);
        threadgroup const float* wj = tgw + (G + c) * 32 + j * G;
        for (uint g = 0; g < G; ++g) o[g] += wj[g] * x;
      }
  }

  for (uint k = 0; k < 5 - LG; ++k) l += simd_shuffle_xor(l, ushort(16 >> k));
  for (uint g = 0; g < G; ++g)
    rkv_write_partial(part, a, h, G, g, p, simd_shuffle(mx, ushort(g)), simd_shuffle(l, ushort(g)), o[g], lane);
}

// One simdgroup per (partial, KV head); partial n_parts is the hot window.
kernel void rkv_attn_map(
    device const float*   q      [[buffer(0)]],   // [Hq][128], rotated, scaled
    device const uchar*   kcodes [[buffer(1)]],   // this layer: [n_kv][T][16 * KBITS]
    device const uchar*   vcodes [[buffer(2)]],
    device const half*    kscale [[buffer(3)]],   // this layer: [n_kv][T]
    device const half*    vscale [[buffer(4)]],
    device const uint2*   kdir   [[buffer(5)]],   // this layer: [n_kv][T / 32]
    device const uint2*   vdir   [[buffer(6)]],
    device const half4*   pool   [[buffer(7)]],   // this layer, FP16 or INT8 rows (common.h)
    device const half4*   hotK   [[buffer(8)]],   // this layer: [n_kv][64][128]
    device const half4*   hotV   [[buffer(9)]],
    device const float4*  mu     [[buffer(10)]],  // this layer: [n_kv][128]
    device float*         part   [[buffer(11)]],  // [Hq][parts_total][RKV_PART]
    constant RkvAttnArgs& a      [[buffer(12)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup float tgw[256];  // block weights [chunk][lane]: times the Value scale (0 if rescued), then as they are
  const uint p = tg.x, h = tg.y;
  if (p == a.n_parts) {
    rkv_hot_partial(q, hotK, hotV, part, a, p, h, lane);
  } else if (FC_G == 4) {
    rkv_sealed_partial<4>(q, kcodes, vcodes, kscale, vscale, kdir, vdir, pool, mu, part, a, p, h, lane, tgw);
  } else if (FC_G == 2) {
    rkv_sealed_partial<2>(q, kcodes, vcodes, kscale, vscale, kdir, vdir, pool, mu, part, a, p, h, lane, tgw);
  } else {
    rkv_sealed_partial<1>(q, kcodes, vcodes, kscale, vscale, kdir, vdir, pool, mu, part, a, p, h, lane, tgw);
  }
}

// ---- Decode, a token at a time (phase 6) -------------------------------------------------
// Same buffers and partials as rkv_attn_map; any G up to 8.
kernel void rkv_attn_map_tok(
    device const float*   q      [[buffer(0)]],
    device const uchar*   kcodes [[buffer(1)]],
    device const uchar*   vcodes [[buffer(2)]],
    device const half*    kscale [[buffer(3)]],
    device const half*    vscale [[buffer(4)]],
    device const uint2*   kdir   [[buffer(5)]],
    device const uint2*   vdir   [[buffer(6)]],
    device const half4*   pool   [[buffer(7)]],
    device const half4*   hotK   [[buffer(8)]],
    device const half4*   hotV   [[buffer(9)]],
    device const float4*  mu     [[buffer(10)]],
    device float*         part   [[buffer(11)]],
    constant RkvAttnArgs& a      [[buffer(12)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint p = tg.x, h = tg.y;
  if (p == a.n_parts) {
    rkv_hot_partial(q, hotK, hotV, part, a, p, h, lane);
    return;
  }
  float4 qv[8], o[8];
  float mx[8], sum[8], qmu[8];
  const float4 m = a.center != 0 ? mu[h * 32 + lane] : float4(0.0f);
  for (uint g = 0; g < FC_G; ++g) {
    qv[g] = ((device const float4*)(q + (h * FC_G + g) * RKV_D))[lane];
    o[g] = 0.0f;
    mx[g] = -FLT_MAX;
    sum[g] = 0.0f;
    qmu[g] = simd_sum(dot(qv[g], m));
  }

  const uint nb = a.head_stride / RKV_BLOCK;
  const uint b0 = p * a.part_tokens / RKV_BLOCK;
  const uint b1 = min(p * a.part_tokens + a.part_tokens, a.n_tokens) / RKV_BLOCK;
  const uint kcb = 16 * FC_KBITS, vcb = 16 * FC_VBITS;
  for (uint b = b0; b < b1; ++b) {
    const uint2 dk = kdir[h * nb + b], dv = vdir[h * nb + b];
    const size_t i0 = size_t(h) * a.head_stride + b * RKV_BLOCK;
    device const uchar* kc = kcodes + i0 * kcb;
    device const uchar* vc = vcodes + i0 * vcb;
    device const half* ks = kscale + i0;
    device const half* vs = vscale + i0;
    if ((dk.x | dv.x) == 0) {
      // No rescued token in this block: no branch in the loop.
      for (uint t = 0; t < RKV_BLOCK; ++t) {
        const float4 k = key_levels(kc + t * kcb, lane) * float(ks[t]);
        const float4 v = value_levels(vc + t * vcb, lane) * float(vs[t]);
        rkv_attend(mx, sum, o, qv, k, v, qmu, true);
      }
    } else {
      // All 32 lanes work on the same token, so these branches are uniform.
      for (uint t = 0; t < RKV_BLOCK; ++t) {
        const uint bit = 1u << t;
        const bool kq = (dk.x & bit) == 0;
        const float4 k = kq ? key_levels(kc + t * kcb, lane) * float(ks[t])
                            : pool_row(pool, a.slots, 0, dk.y + popcount(dk.x & (bit - 1u)), lane);
        const float4 v = (dv.x & bit) == 0 ? value_levels(vc + t * vcb, lane) * float(vs[t])
                                           : pool_row(pool, a.slots, 1, dv.y + popcount(dv.x & (bit - 1u)), lane);
        rkv_attend(mx, sum, o, qv, k, v, qmu, kq);
      }
    }
  }
  for (uint g = 0; g < FC_G; ++g) rkv_write_partial(part, a, h, FC_G, g, p, mx[g], sum[g], o[g], lane);
}

kernel void rkv_attn_merge(
    device const float*   part [[buffer(0)]],
    device float*         out  [[buffer(1)]],  // [Hq][128], un-rotated
    constant RkvAttnArgs& a    [[buffer(2)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  if (FC_ROTATE) rkv_merge<true>(part, out, a.parts_total, qh, lane);
  else rkv_merge<false>(part, out, a.parts_total, qh, lane);
}

// ---- Prefill ------------------------------------------------------------------------
// pf::prefill (mpp_attn.h), as fp16_attn_prefill, with a tile loader that
// dequantizes keys below n_sealed from their blocks (or copies pool rows) and
// copies the scratch rows (the hot window and the chunk) after them.

// Row c4 (half4 column c4) of key t of one stream, for a tile.
template <bool KEY>
inline half4 rkv_tile_row(uint t, uint c4, uint h, constant PrefillArgs& a, device const uchar* codes,
                          device const half* scale, device const uint2* dir, device const half4* pool,
                          device const float4* mu, device const half4* scr) {
  if (t < a.n_sealed) {
    const uint nb = a.head_stride / RKV_BLOCK, bit = 1u << (t % RKV_BLOCK);
    const uint2 d = dir[h * nb + t / RKV_BLOCK];
    if (d.x & bit) return half4(pool_row(pool, a.slots, KEY ? 0 : 1, d.y + popcount(d.x & (bit - 1u)), c4));
    const size_t i = size_t(h) * a.head_stride + t;
    if (KEY) {
      float4 x = key_levels(codes + i * (16 * FC_KBITS), c4) * float(scale[i]);
      if (a.center != 0) x += mu[h * 32 + c4];
      return half4(x);
    }
    return half4(value_levels(codes + i * (16 * FC_VBITS), c4) * float(scale[i]));
  }
  return scr[(size_t(h) * a.scratch.stride + rkv_row(a.scratch, t)) * 32 + c4];
}

kernel void rkv_attn_prefill(
    device const float*   q      [[buffer(0)]],   // [n_tok][n_q][128], rotated, scaled
    device const uchar*   kcodes [[buffer(1)]],
    device const uchar*   vcodes [[buffer(2)]],
    device const half*    kscale [[buffer(3)]],
    device const half*    vscale [[buffer(4)]],
    device const uint2*   kdir   [[buffer(5)]],
    device const uint2*   vdir   [[buffer(6)]],
    device const half4*   pool   [[buffer(7)]],
    device const float4*  mu     [[buffer(8)]],
    device const half4*   SK     [[buffer(9)]],   // scratch rows a.scratch
    device const half4*   SV     [[buffer(10)]],
    device float*         out    [[buffer(11)]],  // [n_tok][n_q][128], rotated
    device float*         part   [[buffer(12)]],  // partials when n_parts > 1
    constant PrefillArgs& a      [[buffer(13)]],
    threadgroup half*     smem   [[threadgroup(0)]],
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint h = tg.y;
  pf::prefill(q, out, part, a, smem, tg, tid, sg, lane, FC_G, FC_PF_FAST,
              [&](uint t, uint c4) { return rkv_tile_row<true>(t, c4, h, a, kcodes, kscale, kdir, pool, mu, SK); },
              [&](uint t, uint c4) { return rkv_tile_row<false>(t, c4, h, a, vcodes, vscale, vdir, pool, mu, SV); });
}

// Un-rotates attention outputs in place: one simdgroup per 128-element row.
kernel void rkv_unrotate_rows(
    device float4* x [[buffer(0)]],
    uint   row  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const size_t i = size_t(row) * 32 + lane;
  x[i] = unrotate128(x[i], lane);
}
