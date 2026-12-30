// RescueKV attention: prefill, and the decode kernels in plain floating point.
//
// Decode: rescuekv_decode.metal describes the split into partials and has the
// kernel that runs on the M5. The two map kernels here do the same work
// without the matrix units, for GPUs whose tensors are laid out differently:
// rkv_attn_map takes a block of 32 tokens at a time (uniform codes, G = 1, 2
// or 4 query heads per KV head), rkv_attn_map_tok one token at a time (any
// format, also Lloyd-Max levels, and any G up to 8). One simdgroup handles one
// partition of one KV head and scores every query head of its group, so each
// stored vector is unpacked once.
//
// Centered Keys: a quantized Key is mu + scale * c, so its score is
// q.mu + scale * (q.c). q.mu is computed once per head. Pool and hot rows are
// stored uncentered and scored as they are.
//
// Prefill: the kernel of fp16_attn_prefill (mpp_attn.h) with a tile loader
// that dequantizes sealed blocks (or copies pool rows) into threadgroup
// memory, then reads the scratch rows of the hot window and the chunk. For a
// long chunk, rkv_unpack writes the rows of a KV head to a buffer first and
// fp16_attn_prefill itself reads them.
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
// Further bits (src/planes.h); not for rkv_attn_map.
constant uint FC_KMORE_ [[function_constant(RKV_FC_KMORE)]];
constant uint FC_VMORE_ [[function_constant(RKV_FC_VMORE)]];
constant bool FC_KFIX_  [[function_constant(RKV_FC_KFIX)]];
constant bool FC_KFIX = is_function_constant_defined(FC_KFIX_) ? FC_KFIX_ : false;
constant uint FC_KMORE = is_function_constant_defined(FC_KMORE_) ? FC_KMORE_ : 0u;
constant uint FC_VMORE = is_function_constant_defined(FC_VMORE_) ? FC_VMORE_ : 0u;
constant bool FC_PLANES = FC_KMORE + FC_VMORE != 0u;

// Elements 4c..4c+3 of pool row `slot` of one stream (common.h layout). scale:
// the token's.
inline float4 pool_row(device const half4* pool, uint slots, uint stream, uint slot, uint c, float scale) {
  const size_t i = (size_t(stream) * slots + slot) * 32 + c;
  return FC_POOL8 ? float4(((device const char4*)pool)[i]) * scale : float4(pool[i]);
}

// Quantizer levels of elements 4c..4c+3 of a packed row (multiply by the scale).
inline float4 key_levels(const device uchar* row, ushort c) {
  if (FC_KBITS == 2) return FC_KLLOYD ? rkv_levels<2, true>(unpack2(row, c)) : rkv_levels<2, false>(unpack2(row, c));
  if (FC_KBITS == 3) return FC_KLLOYD ? rkv_levels<3, true>(unpack3(row, c)) : rkv_levels<3, false>(unpack3(row, c));
  if (FC_KBITS == 4) return FC_KLLOYD ? rkv_levels<4, true>(unpack4(row, c)) : rkv_levels<4, false>(unpack4(row, c));
  return rkv_levels<8, false>(unpack8(row, c));
}
// Uniform levels of a code with further bits, in steps of the short code.
struct RkvPlanes {
  device const uint* layer;  // cell 0 of the layer
  device const uint* cells;  // of the block
  uint count;
  float step;                // of the longer code
};
template <bool KEY>
inline RkvPlanes rkv_planes(device const uint* layer, device const uint* cells, size_t block, constant RkvSteps& steps) {
  const uint more = KEY ? FC_KMORE : FC_VMORE, n = more != 0 ? rkv_count_planes(cells + block * more, 0, more) : 0;
  return {layer, cells + block * more, n, KEY ? steps.k[n] : steps.v[n]};
}
template <bool KEY>
inline float4 rkv_long_levels(const device uchar* row, RkvPlanes p, uint token, ushort c) {
  const uint bits = KEY ? FC_KBITS : FC_VBITS, more = KEY ? FC_KMORE : FC_VMORE;
  ushort4 x = bits == 2 ? unpack2(row, c) : bits == 3 ? unpack3(row, c) : unpack4(row, c);
#pragma clang loop unroll(full)
  for (uint j = 0; j < RKV_PLANES; ++j)
    if (j < more) x = rkv_add_plane(x, p.layer + size_t(p.cells[j]) * (RKV_CELL / 4) + token * 4, uint(j < p.count), c);
  return (float4(x) - 0.5f * float((1u << (bits + p.count)) - 1u)) * p.step;
}

inline float4 value_levels(const device uchar* row, ushort c) {
  if (FC_VBITS == 2) return FC_VLLOYD ? rkv_levels<2, true>(unpack2(row, c)) : rkv_levels<2, false>(unpack2(row, c));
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
// Codes are not turned into levels: the loops use them as numbers. The level
// offset (2^b - 1) / 2 is subtracted once per score (offset * sum(q)) and once
// per block (offset times the block's weights), before the block is added to
// o: once per partial would cancel a sum over hundreds of tokens and lose
// bits. The value scale goes into the weight.
//
// Rescued vectors: the seal writes codes for every token, so the loops read
// every token from the codes. A rescued Key's score is then replaced by its
// pool row's; a rescued Value's weight is left out of the loop and applied to
// its pool row after the block is added to o.

// Where a lane's four codes are in a packed row, so that each row takes two
// loads and five operations (unpack2 to unpack8 of common.h): the codes are
// ((w[i0] >> s0) & m0) | ((w[i1] >> s1) & m1), a byte each.
struct RkvLaneCodes {
  uint i0, s0, m0;
  uint i1, s1, m1;  // 3 bits only: the top bits of lanes 6 and 7 of a quarter
};
inline RkvLaneCodes rkv_lane_codes(uint bits, ushort lane) {
  const uint q = lane / 8, j = lane % 8;
  if (bits == 2) return {uint(lane) / 4, 2 * (j % 4), 0x03030303u, 0u, 0u, 0u};
  if (bits == 3 && j < 6) return {3 * q + j % 3, 3 * (j / 3), 0x07070707u, 3 * q + j % 3, 0u, 0u};
  if (bits == 3) return {3 * q + j - 6, 6u, 0x03030303u, 3 * q + 2, j - 2, 0x04040404u};
  if (bits == 4) return {4 * q + j % 4, 4 * (j / 4), 0x0F0F0F0Fu, 0u, 0u, 0u};
  return {lane, 0u, 0xFFFFFFFFu, 0u, 0u, 0u};
}
// The lane's four codes of a row.
inline float4 rkv_code_values(const device uchar* row, RkvLaneCodes f, uint bits) {
  const device uint* w = (const device uint*)row;
  uint x = (w[f.i0] >> f.s0) & f.m0;
  if (bits == 3) x |= (w[f.i1] >> f.s1) & f.m1;
  return float4(as_type<uchar4>(x));
}
inline float rkv_code_offset(uint bits) { return 0.5f * float((1u << bits) - 1u); }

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
  const RkvLaneCodes kf = rkv_lane_codes(FC_KBITS, lane), vf = rkv_lane_codes(FC_VBITS, lane);

  float4 qv[G], o[G];
  float qsum = 0.0f, qmu = 0.0f;  // of head gl: sum(q), q.mu
  const float4 m = a.center != 0 ? mu[h * 32 + lane] : float4(0.0f);
  for (uint g = 0; g < G; ++g) {
    qv[g] = ((device const float4*)(q + (h * G + g) * RKV_D))[lane];
    o[g] = 0.0f;
    const float s = simd_sum(qv[g].x + qv[g].y + qv[g].z + qv[g].w), sm = simd_sum(dot(qv[g], m));
    if (g == gl) {
      qsum = s;
      qmu = sm;
    }
  }
  const float qoff = rkv_code_offset(FC_KBITS) * qsum, voff = rkv_code_offset(FC_VBITS);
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
    device const uchar* kc = kcodes + i0 * kcb;
    device const uchar* vc = vcodes + i0 * vcb;
    device const half* ks = kscale + i0;
    device const half* vs = vscale + i0;

    float sc[G];  // score of token c * C + sig, head gl
    for (uint c = 0; c < G; ++c) {
      float s[32];  // s[t * G + g]
      for (uint t = 0; t < C; ++t) {
        const float4 x = rkv_code_values(kc + (c * C + (t ^ sig)) * kcb, kf, FC_KBITS);
        for (uint g = 0; g < G; ++g) s[t * G + g] = dot(qv[g], x);
      }
      rkv_fold_tokens<G, C / 2>(s);
      if constexpr (G > 1) rkv_fold_heads<G / 2>(s, lane);
      sc[c] = fma(float(ks[c * C + sig]), s[0] - qoff, qmu);
      for (uint r = (dk.x >> (c * C)) & CMASK; r != 0; r &= r - 1u) {
        const uint j = ctz(r), t = c * C + j;
        const float4 x = pool_row(pool, a.slots, 0, dk.y + popcount(dk.x & ((1u << t) - 1u)), lane, float(ks[t]));
        float e[32];  // only e[0..G-1]: the lane's dots, then its head's
        for (uint g = 0; g < G; ++g) e[g] = dot(qv[g], x);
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
    float4 ob[G];  // the block's sum of w * vs * code
    for (uint g = 0; g < G; ++g) ob[g] = 0.0f;
    for (uint c = 0; c < G; ++c)
      for (uint j = 0; j < C; ++j) {
        const float4 x = rkv_code_values(vc + (c * C + j) * vcb, vf, FC_VBITS);
        threadgroup const float* wj = tgw + c * 32 + j * G;  // token c * C + j, heads 0..G-1
        if constexpr (G == 4) {
          const float4 w4 = *(threadgroup const float4*)wj;
          for (uint g = 0; g < G; ++g) ob[g] += w4[g] * x;
        } else {
          for (uint g = 0; g < G; ++g) ob[g] += wj[g] * x;
        }
      }
    for (uint g = 0; g < G; ++g)
      o[g] = fma(o[g], simd_shuffle(f, ushort(g)), ob[g] - voff * simd_shuffle(sq, ushort(g)));
    for (uint c = 0; c < G; ++c)
      for (uint r = (dv.x >> (c * C)) & CMASK; r != 0; r &= r - 1u) {
        const uint j = ctz(r), t = c * C + j;
        const float4 x = pool_row(pool, a.slots, 1, dv.y + popcount(dv.x & ((1u << t) - 1u)), lane, float(vs[t]));
        threadgroup const float* wj = tgw + (G + c) * 32 + j * G;
        for (uint g = 0; g < G; ++g) o[g] += wj[g] * x;
      }
  }

  for (uint k = 0; k < 5 - LG; ++k) l += simd_shuffle_xor(l, ushort(16 >> k));
  for (uint g = 0; g < G; ++g)
    rkv_write_partial(part, a, h, G, g, p, simd_shuffle(mx, ushort(g)), simd_shuffle(l, ushort(g)), o[g], lane);
}

// One simdgroup per (partition, KV head).
kernel void rkv_attn_map(
    device const float*   q      [[buffer(0)]],   // [Hq][128], rotated, scaled
    device const uchar*   kcodes [[buffer(1)]],   // this layer: [n_kv][T][16 * KBITS]
    device const uchar*   vcodes [[buffer(2)]],
    device const half*    kscale [[buffer(3)]],   // this layer: [n_kv][T]
    device const half*    vscale [[buffer(4)]],
    device const uint2*   kdir   [[buffer(5)]],   // this layer: [n_kv][T / 32]
    device const uint2*   vdir   [[buffer(6)]],
    device const half4*   pool   [[buffer(7)]],   // this layer, FP16 or INT8 rows (common.h)
    device const float4*  mu     [[buffer(8)]],   // this layer: [n_kv][128]
    device float*         part   [[buffer(10)]],  // [Hq][parts_total][RKV_PART]
    constant RkvAttnArgs& a      [[buffer(11)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup float tgw[256];  // block weights [chunk][lane]: times the Value scale (0 if rescued), then as they are
  const uint p = tg.x, h = tg.y;
  if (FC_G == 4) {
    rkv_sealed_partial<4>(q, kcodes, vcodes, kscale, vscale, kdir, vdir, pool, mu, part, a, p, h, lane, tgw);
  } else if (FC_G == 2) {
    rkv_sealed_partial<2>(q, kcodes, vcodes, kscale, vscale, kdir, vdir, pool, mu, part, a, p, h, lane, tgw);
  } else {
    rkv_sealed_partial<1>(q, kcodes, vcodes, kscale, vscale, kdir, vdir, pool, mu, part, a, p, h, lane, tgw);
  }
}

// ---- Decode, a token at a time ----------------------------------------------------------
// Same buffers and partials as rkv_attn_map; any format, any G up to 8.
kernel void rkv_attn_map_tok(
    device const float*   q      [[buffer(0)]],
    device const uchar*   kcodes [[buffer(1)]],
    device const uchar*   vcodes [[buffer(2)]],
    device const half*    kscale [[buffer(3)]],
    device const half*    vscale [[buffer(4)]],
    device const uint2*   kdir   [[buffer(5)]],
    device const uint2*   vdir   [[buffer(6)]],
    device const half4*   pool   [[buffer(7)]],
    device const float4*  mu     [[buffer(8)]],
    device float*         part   [[buffer(10)]],
    constant RkvAttnArgs& a      [[buffer(11)]],
    device const uint*    kcells [[buffer(14), function_constant(FC_PLANES)]],  // this layer: [n_kv][T / 32][KMORE]
    device const uint*    vcells [[buffer(15), function_constant(FC_PLANES)]],
    constant RkvSteps&    steps  [[buffer(16), function_constant(FC_PLANES)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint p = tg.x, h = tg.y;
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
    if (FC_PLANES) {
      device const uint* layer = (device const uint*)kcodes;
      const RkvPlanes kp = rkv_planes<true>(layer, kcells, h * nb + b, steps), vp = rkv_planes<false>(layer, vcells, h * nb + b, steps);
      for (uint t = 0; t < RKV_BLOCK; ++t) {
        const uint bit = 1u << t;
        const bool kq = (dk.x & bit) == 0;
        const float sk = float(ks[t]), sv = float(vs[t]);
        const float4 k = kq ? rkv_long_levels<true>(kc + t * kcb, kp, t, lane) * sk
                            : pool_row(pool, a.slots, 0, dk.y + popcount(dk.x & (bit - 1u)), lane, sk);
        const float4 v = (dv.x & bit) == 0 ? rkv_long_levels<false>(vc + t * vcb, vp, t, lane) * sv
                                           : pool_row(pool, a.slots, 1, dv.y + popcount(dv.x & (bit - 1u)), lane, sv);
        rkv_attend(mx, sum, o, qv, k, v, qmu, kq);
      }
    } else if ((dk.x | dv.x) == 0) {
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
        const float sk = float(ks[t]), sv = float(vs[t]);
        const float4 k = kq ? key_levels(kc + t * kcb, lane) * sk
                            : pool_row(pool, a.slots, 0, dk.y + popcount(dk.x & (bit - 1u)), lane, sk);
        const float4 v = (dv.x & bit) == 0 ? value_levels(vc + t * vcb, lane) * sv
                                           : pool_row(pool, a.slots, 1, dv.y + popcount(dv.x & (bit - 1u)), lane, sv);
        rkv_attend(mx, sum, o, qv, k, v, qmu, kq);
      }
    }
  }
  for (uint g = 0; g < FC_G; ++g) rkv_write_partial(part, a, h, FC_G, g, p, mx[g], sum[g], o[g], lane);
}

// ---- Prefill ------------------------------------------------------------------------
// pf::prefill (mpp_attn.h), as fp16_attn_prefill, with a tile loader that
// dequantizes keys below n_sealed from their blocks (or copies pool rows) and
// copies the scratch rows (the hot window and the chunk) after them.

// A quarter of a packed row (common.h) is the unit of work of a lane.
struct RkvQuarter {
  uint4 a, b;
};
inline RkvQuarter rkv_load_quarter(device const uchar* row, uint part, uint bits) {
  RkvQuarter w;
  w.b = uint4(0u);
  if (bits == 2) {
    w.a = uint4(*(device const uint2*)(row + 8 * part), 0u, 0u);
  } else if (bits == 3) {
    w.a = uint4(uint3(*(device const packed_uint3*)(row + 12 * part)), 0u);
  } else if (bits == 4) {
    w.a = *(device const uint4*)(row + 16 * part);
  } else {
    w.a = *(device const uint4*)(row + 32 * part);
    w.b = *(device const uint4*)(row + 32 * part + 16);
  }
  return w;
}
// Its codes, a byte each: elements 0 .. 15 in a, 16 .. 31 in b.
inline RkvQuarter rkv_quarter_codes(RkvQuarter w, uint bits) {
  RkvQuarter c = w;
  if (bits == 2) rkv_quarter2(w.a.xy, c.a, c.b);
  else if (bits == 3) rkv_quarter3(w.a.xyz, c.a, c.b);
  else if (bits == 4) rkv_quarter4(w.a, c.a, c.b);
  return c;
}
// Levels of elements 4j .. 4j + 3, from the codes.
template <bool KEY>
inline float4 rkv_quarter_levels(RkvQuarter codes, uint j) {
  const uint bits = KEY ? FC_KBITS : FC_VBITS;
  const bool lloyd = KEY ? FC_KLLOYD : FC_VLLOYD;
  const ushort4 c = ushort4(as_type<uchar4>(j < 4 ? codes.a[j] : codes.b[j - 4]));
  if (bits == 2) return lloyd ? rkv_levels<2, true>(c) : rkv_levels<2, false>(c);
  if (bits == 3) return lloyd ? rkv_levels<3, true>(c) : rkv_levels<3, false>(c);
  if (bits == 4) return lloyd ? rkv_levels<4, true>(c) : rkv_levels<4, false>(c);
  return rkv_levels<8, false>(c);
}

// One stream of a KV head: what a sealed row is rebuilt from.
struct RkvSealed {
  device const uchar* codes;   // [T][16 * bits]
  device const half* scale;    // [T], of the codes or the INT8 pool row
  device const uint2* dir;     // [T / 32]
  device const half4* pool;    // of the layer
  device const float4* mu;     // [32]
  uint slots, center;
  device const uint* layer;    // cell 0 of the layer
  device const uint* cells;    // [T / 32][more], of the planes
};

// Rebuilds quarter `part` of row r of the sealed block of 32 tokens at t0.
template <bool KEY>
inline void rkv_unpack_quarter(thread half4 (&x)[8], thread const RkvSealed& s, constant RkvSteps* steps, uint t0, uint r, uint part) {
  const uint bits = KEY ? FC_KBITS : FC_VBITS, more = KEY ? FC_KMORE : FC_VMORE;
  const uint2 d = s.dir[t0 / RKV_BLOCK];
  RkvQuarter w = rkv_quarter_codes(rkv_load_quarter(s.codes + size_t(t0 + r) * (16 * bits), part, bits), bits);
  const float scale = float(s.scale[t0 + r]);
  uint planes = 0;
#pragma clang loop unroll(full)
  for (uint j = 0; j < RKV_PLANES; ++j) {
    if (j >= more) continue;
    const uint cell = s.cells[t0 / RKV_BLOCK * more + j], on = uint(cell != 0);
    rkv_add_plane(w.a, w.b, s.layer[size_t(cell) * (RKV_CELL / 4) + r * 4 + part], on);
    planes += on;
  }
  const uint bit = 1u << r;
  if (d.x & bit) {
    const uint slot = d.y + popcount(d.x & (bit - 1u));
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) x[j] = half4(pool_row(s.pool, s.slots, KEY ? 0 : 1, slot, part * 8 + j, scale));
    return;
  }
  const float middle = 0.5f * float((1u << (bits + planes)) - 1u);
  const float step = more != 0 ? scale * (KEY ? steps->k[planes] : steps->v[planes]) : scale;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; ++j) {
    float4 v = more != 0 ? float4(as_type<uchar4>(j < 4 ? w.a[j] : w.b[j - 4])) - middle : rkv_quarter_levels<KEY>(w, j);
    v *= step;
    if (KEY && s.center != 0) v += s.mu[part * 8 + j];
    x[j] = half4(v);
  }
}

// Half the variance of the elements of the errors of Keys k .. k + 3, k a
// multiple of 4: 0 for those that are exact.
inline float4 rkv_key_noise(thread const RkvSealed& s, constant RkvNoise* noise, uint n_sealed, uint k) {
  if (k >= n_sealed) return float4(0.0f);
  const uint b = k / RKV_BLOCK, planes = FC_KMORE != 0 ? rkv_count_planes(s.cells + b * FC_KMORE, 0, FC_KMORE) : 0;
  const float4 scale = float4(*(device const half4*)(s.scale + k));
  const uint4 kept = (uint4(s.dir[b].x) >> (k % RKV_BLOCK + uint4(0, 1, 2, 3))) & 1u;
  return select(noise->k[planes] * scale * scale, float4(0.0f), kept != 0u);
}

// Fills the tile with keys k0 .. k0 + PF_NK - 1 of one stream of a KV head.
// Each half of the tile is a block of 32 tokens, sealed or not, that 128
// threads (half of the threadgroup) load, a quarter of a row each. scr: the
// head's scratch rows.
template <bool KEY>
inline void rkv_load_tile(threadgroup half* tile, uint k0, uint ke, constant PrefillArgs& a, thread const RkvSealed& s,
                          constant RkvSteps* steps, device const half4* scr, ushort sg, ushort lane) {
  static_assert(PF_NK == 2 * RKV_BLOCK && RKV_PF_SG_CODES == 8, "one lane per quarter of a row");
  const uint block = sg / 4, t0 = k0 + block * RKV_BLOCK, i = (sg % 4) * 32 + lane;
  threadgroup half4* dst = (threadgroup half4*)tile + block * RKV_BLOCK * 32;
  if (t0 >= a.n_sealed) {
    pf::copy_rows<RKV_BLOCK, 128>(scr + size_t(rkv_row(a.scratch, t0)) * 32, (threadgroup half*)dst, ke > t0 ? ke - t0 : 0, i);
    return;
  }
  half4 x[8];
  rkv_unpack_quarter<KEY>(x, s, steps, t0, i / 4, i % 4);
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; ++j) dst[i * 8 + j] = x[j];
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
    device const uint*    kcells [[buffer(14), function_constant(FC_PLANES)]],  // this layer: [n_kv][T / 32][KMORE]
    device const uint*    vcells [[buffer(15), function_constant(FC_PLANES)]],
    constant RkvSteps&    steps_ [[buffer(16), function_constant(FC_PLANES)]],
    constant RkvNoise&    noise_ [[buffer(17), function_constant(FC_KFIX)]],
    threadgroup half*     smem   [[threadgroup(0)]],
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint h = a.q0 / FC_G + tg.y, T = a.head_stride;
  const size_t row = size_t(h) * T, srow = size_t(h) * a.scratch.stride * 32;
  device const uint* layer = (device const uint*)kcodes;
  RkvSealed k = {kcodes + row * 16 * FC_KBITS, kscale + row, kdir + row / RKV_BLOCK, pool, mu + h * 32, a.slots, a.center, layer, nullptr};
  RkvSealed v = {vcodes + row * 16 * FC_VBITS, vscale + row, vdir + row / RKV_BLOCK, pool, mu + h * 32, a.slots, 0, layer, nullptr};
  constant RkvSteps* steps = nullptr;
  if (FC_PLANES) {
    steps = &steps_;
    k.cells = kcells + row / RKV_BLOCK * FC_KMORE;
    v.cells = vcells + row / RKV_BLOCK * FC_VMORE;
  }
  constant RkvNoise* noise = nullptr;
  if (FC_KFIX) noise = &noise_;
  pf::prefill<RKV_PF_SG_CODES>(
      q, out, part, a, smem, tg, sg, lane, FC_G, FC_PF_FAST,
      [&](threadgroup half* tile, uint k0, uint ke) { rkv_load_tile<true>(tile, k0, ke, a, k, steps, SK + srow, sg, lane); },
      [&](threadgroup half* tile, uint k0, uint ke) { rkv_load_tile<false>(tile, k0, ke, a, v, steps, SV + srow, sg, lane); },
      FC_KFIX, [&](uint k0) { return rkv_key_noise(k, noise, a.n_sealed, k0); });
}

// Writes every row that a chunk attends to, sealed or not, as FP16 for some KV
// heads: wide [KV head][K, V][stride][128], row = position. A long chunk reads
// each tile many times, so fp16_attn_prefill on these rows beats rebuilding
// them in every tile load above. One threadgroup of four simdgroups per block
// of 32 tokens, grid (blocks, KV heads, streams).
kernel void rkv_unpack(
    device const uchar*   kcodes [[buffer(0)]],
    device const uchar*   vcodes [[buffer(1)]],
    device const half*    kscale [[buffer(2)]],
    device const half*    vscale [[buffer(3)]],
    device const uint2*   kdir   [[buffer(4)]],
    device const uint2*   vdir   [[buffer(5)]],
    device const half4*   pool   [[buffer(6)]],
    device const float4*  mu     [[buffer(7)]],
    device const half4*   SK     [[buffer(8)]],
    device const half4*   SV     [[buffer(9)]],
    device half4*         wide   [[buffer(10)]],
    constant PrefillArgs& a      [[buffer(11)]],
    constant uint&        stride [[buffer(12)]],
    device const uint*    kcells [[buffer(14), function_constant(FC_PLANES)]],  // this layer: [n_kv][T / 32][KMORE]
    device const uint*    vcells [[buffer(15), function_constant(FC_PLANES)]],
    constant RkvSteps&    steps_ [[buffer(16), function_constant(FC_PLANES)]],
    uint3  tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
  const uint h = a.q0 / FC_G + tg.y, T = a.head_stride, t0 = tg.x * RKV_BLOCK;
  const bool key = tg.z == 0;
  device half4* dst = wide + ((size_t(tg.y) * 2 + tg.z) * stride + t0) * 32;
  if (t0 >= a.n_sealed) {
    device const half4* src = (key ? SK : SV) + (size_t(h) * a.scratch.stride + rkv_row(a.scratch, t0)) * 32;
    for (uint i = tid; i < RKV_BLOCK * 32; i += 128)
      if (t0 + i / 32 < a.pos0 + a.n_tok) dst[i] = src[i];
    return;
  }
  const size_t row = size_t(h) * T;
  device const uint* layer = (device const uint*)kcodes;
  constant RkvSteps* steps = nullptr;
  if (FC_PLANES) steps = &steps_;
  half4 x[8];
  if (key) {
    RkvSealed s = {kcodes + row * 16 * FC_KBITS, kscale + row, kdir + row / RKV_BLOCK, pool, mu + h * 32, a.slots, a.center, layer, nullptr};
    if (FC_PLANES) s.cells = kcells + row / RKV_BLOCK * FC_KMORE;
    rkv_unpack_quarter<true>(x, s, steps, t0, tid / 4, tid % 4);
  } else {
    RkvSealed s = {vcodes + row * 16 * FC_VBITS, vscale + row, vdir + row / RKV_BLOCK, pool, mu + h * 32, a.slots, 0, layer, nullptr};
    if (FC_PLANES) s.cells = vcells + row / RKV_BLOCK * FC_VMORE;
    rkv_unpack_quarter<false>(x, s, steps, t0, tid / 4, tid % 4);
  }
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; ++j) dst[tid * 8 + j] = x[j];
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
