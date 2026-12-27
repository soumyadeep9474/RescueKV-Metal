// RescueKV-Metal: definitions shared by the host code and the Metal shaders.
// The Metal-only helpers sit inside #ifdef __METAL_VERSION__.
#ifndef RESCUEKV_COMMON_H
#define RESCUEKV_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define RKV_TABLE constant
#else
#include <cstdint>
#define RKV_TABLE inline constexpr
#endif

#define RKV_D      128  // elements per K or V vector (head dimension)
#define RKV_BLOCK  32   // tokens per sealed block
#define RKV_HOT    64   // hot-window capacity in tokens
#define RKV_SINKS  32   // first tokens that always go to the pool
#define RKV_HBINS  64   // bins of the per-layer, per-stream error histogram

// Sign vector D of the rotation y = H D x / sqrt(128). Bit e (word e/32,
// bit e%32) set means element e is negated. splitmix64, seed "RESCUEKV1".
#define RKV_SIGN_W0 0xf35cfc7fu
#define RKV_SIGN_W1 0xe0de1631u
#define RKV_SIGN_W2 0x19bf8a28u
#define RKV_SIGN_W3 0xa978e57eu

// Uniform quantizer step over sigma, optimal for Gaussian input.
#define RKV_STEP3 0.5865f
#define RKV_STEP4 0.3352f
#define RKV_STEP8 0.03076f

// Lloyd-Max levels for Gaussian input, in units of sigma, and the decision
// thresholds between them (midpoints). code = number of thresholds <= x/sigma.
RKV_TABLE float RKV_LLOYD3[8] = {-2.1520f, -1.3440f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3440f, 2.1520f};
RKV_TABLE float RKV_LLOYD3_T[7] = {-1.7480f, -1.0500f, -0.50055f, 0.0f, 0.50055f, 1.0500f, 1.7480f};
RKV_TABLE float RKV_LLOYD4[16] = {-2.7326f, -2.0690f, -1.6181f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
                                  0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6181f,  2.0690f,  2.7326f};
RKV_TABLE float RKV_LLOYD4_T[15] = {-2.4008f, -1.84355f, -1.43715f, -1.0993f, -0.7996f, -0.52245f, -0.25825f, 0.0f,
                                    0.25825f, 0.52245f,  0.7996f,   1.0993f,  1.43715f, 1.84355f,  2.4008f};

// Rescue triggers.
#define RKV_TRIG_NONE  0u
#define RKV_TRIG_L2    1u
#define RKV_TRIG_NORM  2u  // OTT rule: smallest Key norm, layers >= 2 only
#define RKV_TRIG_RAND  3u

// Per layer and stream counters, written by the seal kernel with atomics.
struct RkvCounters {
  uint32_t next;      // pool slots claimed so far (may pass the pool end)
  uint32_t overflow;  // rescues dropped because the pool was full
  uint32_t rescued;   // rows written to the pool
  uint32_t sealed;    // tokens sealed
  uint32_t hist[RKV_HBINS];
};

// Per layer and stream rescue parameters, written by the CPU between
// command buffers.
struct RkvTau {
  float tau;        // trigger threshold (error or Key norm)
  float hist_lo;    // log2 of the lower edge of bin 0
  float hist_bpo;   // bins per octave
  uint32_t rnd_thr; // random trigger: rescue when hash < rnd_thr
};

// Rows of FP16 K/V vectors for one layer: position p sits at row
// (p - first) & mask of its KV head, and heads are `stride` rows apart. The hot
// window is a ring (first 0, mask 63, stride 64); the prefill scratch starts
// at its first position (mask ~0).
struct RkvRows {
  uint32_t first;
  uint32_t mask;
  uint32_t stride;
  uint32_t pad;
};

// Function-constant indices.
#define RKV_FC_G       0   // uint: query heads per KV head
#define RKV_FC_ROTATE  1   // bool: vectors are stored rotated
#define RKV_FC_KBITS   2   // uint: 3, 4 or 8
#define RKV_FC_VBITS   3
#define RKV_FC_KLLOYD  4   // bool: Lloyd-Max levels for Keys
#define RKV_FC_VLLOYD  5
#define RKV_FC_STATS   6   // bool: seal only fills the histogram
#define RKV_FC_TRIGGER 7   // uint: RKV_TRIG_*
#define RKV_FC_POOL8   8   // bool: INT8 pool rows instead of FP16 (layout below)
#define RKV_FC_WTYPE   9   // uint: weight type of a matrix kernel (RKV_TYPE_*)
#define RKV_FC_SEAL_SG 10  // uint: simdgroups per seal threadgroup (8: 4 tokens each, 32: 1 token each)
#define RKV_FC_PF_FAST 11  // bool: prefill attention uses the measured cooperative tensor layout

// Pool of one layer, `slots` rows per stream. FP16: half [2][slots][128].
// INT8 (RKV_FC_POOL8): char [2][slots][128], then one half scale per row,
// [2][slots]; a row is q * scale with scale = max|x| / 127. The layer stride
// is rounded up to 256 bytes.

// One attention partial per query head: {max, sum, -, -, o[128]}.
#define RKV_PART 132

// Prefill attention tiles (mpp_attn.h): query rows per simdgroup, keys per
// tile, simdgroups per threadgroup.
#define RKV_PF_MQ 16
#define RKV_PF_NK 64
#define RKV_PF_SG 4

struct RkvAttnArgs {
  uint32_t n_tokens;     // tokens in the main range (FP16 cache: all; RescueKV: sealed)
  uint32_t part_tokens;  // tokens per partial, a multiple of 32
  uint32_t n_parts;      // partials over the main range
  uint32_t parts_total;  // partials per query head in the buffer (n_parts, +1 for the hot window)
  uint32_t head_stride;  // token capacity per KV head
  uint32_t n_hot;        // RescueKV: tokens in the hot window
  uint32_t hot_first;    // RescueKV: position of the first hot token
  uint32_t slots;        // RescueKV: pool rows per stream of this layer
  uint32_t center;       // RescueKV: 1 if Keys are centered
  uint32_t pad0, pad1, pad2;
};

// Prefill attention, both caches: a chunk of queries against everything
// before it and itself, causal. The keys are split into n_parts partitions of
// part_keys keys; with one partition the output is written directly, else
// partials go to a buffer and prefill_merge combines them. RescueKV keys are
// the sealed prefix and then the scratch rows (the hot window and the chunk).
struct PrefillArgs {
  uint32_t n_tok;        // queries in the chunk
  uint32_t pos0;         // position of the first query
  uint32_t n_q;          // query heads
  uint32_t head_stride;  // FP16: token capacity per KV head; RescueKV: T
  uint32_t n_parts;      // key partitions
  uint32_t part_keys;    // keys per partition, a multiple of 64
  uint32_t n_sealed;     // RescueKV: sealed prefix, a multiple of 32
  uint32_t slots;        // RescueKV: pool rows per stream of this layer
  uint32_t center;       // RescueKV: 1 if Keys are centered
  uint32_t pad0, pad1, pad2;
  RkvRows scratch;       // RescueKV: rows of positions n_sealed .. pos0 + n_tok - 1
};

// ---- Model kernel arguments ----------------------------------------------------
#define RKV_TYPE_F32  0u
#define RKV_TYPE_F16  1u
#define RKV_TYPE_Q4K 12u
#define RKV_TYPE_Q6K 14u

struct MatvecArgs {
  uint32_t n_in;        // elements per weight row
  uint32_t n_out;       // weight rows
  uint32_t row_bytes;
  uint32_t accumulate;  // 1: y += W x
};

struct GemmArgs {
  uint32_t n_in;        // elements per weight row (K)
  uint32_t n_out;       // weight rows (M)
  uint32_t n_tok;       // activation rows (N)
  uint32_t row_bytes;
  uint32_t x_stride;    // floats between activation rows
  uint32_t y_stride;    // floats between output rows
  uint32_t accumulate;  // 1: Y += X W^T
  uint32_t pad;
};

struct NormArgs {
  uint32_t n;
  float eps;
  uint32_t x_stride;
  uint32_t y_stride;
};

struct EmbedArgs {
  uint32_t n_embd;
  uint32_t row_bytes;
  uint32_t type;
  uint32_t pad;
};

struct RopeArgs {
  uint32_t n_q;         // query heads
  uint32_t n_kv;        // KV heads
  uint32_t pos0;        // position of the first token
  uint32_t n_tok;
  float eps;
  float q_scale;        // applied when the query is written for attention
  uint32_t head_stride; // token capacity per KV head of the cache
  uint32_t pad;
};

// Fake quantization of the FP16 cache (phase-4 probe): quantize and
// reconstruct sealed tokens in place, with the rescue policy of RescueKV.
struct FakeQuantArgs {
  uint32_t first;        // first token to seal
  uint32_t head_stride;  // token capacity per KV head
  uint32_t layer;
  uint32_t write;        // 0: only fill the histogram
  uint32_t count;        // 1: add each token's metric to the histogram
  uint32_t slots;        // emulated pool rows per stream of this layer
  uint32_t sinks;        // 1: the first RKV_SINKS tokens are always rescued
  uint32_t center;       // bit 0: subtract the per-head mean from Keys, bit 1: from Values
};

struct MeanArgs {
  uint32_t first;        // first token of the range
  uint32_t count;
  uint32_t head_stride;
  uint32_t pad;
};

// ---- RescueKV cache (rescuekv_append.metal) ---------------------------------------
struct RkvAppendArgs {
  uint32_t n_q;          // query heads
  uint32_t n_kv;         // KV heads
  uint32_t pos0;         // position of the first token
  uint32_t n_tok;
  float q_scale;         // 1/sqrt(128), applied to the attention-ready query
  uint32_t pad0, pad1, pad2;
  RkvRows dst;           // where K and V go
};

struct RkvCopyArgs {
  uint32_t p0;           // first position; the grid covers the count
  uint32_t pad0, pad1, pad2;
  RkvRows src, dst;
};

struct RkvMeanArgs {
  uint32_t p0, p1;       // mean over positions [p0, p1)
  uint32_t pad0, pad1;
  RkvRows src;
};

struct RkvSealArgs {
  uint32_t first;        // first position to seal, a multiple of 32
  uint32_t head_stride;  // T: sealed-token capacity per KV head
  uint32_t layer;
  uint32_t slots;        // pool rows per stream of this layer
  uint32_t sinks;        // 1: the first RKV_SINKS positions always go to the pool
  uint32_t center;       // 1: subtract the per-head mean from Keys before quantizing
  uint32_t count;        // 1: add each token's metric to the histogram
  uint32_t pool;         // 1: a pool exists (otherwise nothing is rescued)
  RkvRows src;           // where the FP16 vectors to seal are
};

// Deterministic per-token hash for the random trigger (murmur3 finalizer).
static inline uint32_t rkv_hash(uint32_t layer, uint32_t head, uint32_t token) {
  uint32_t h = layer * 0x9E3779B1u ^ (head + 0x7F4A7C15u) * 0x85EBCA77u ^ token * 0xC2B2AE3Du;
  h ^= h >> 16; h *= 0x85EBCA6Bu;
  h ^= h >> 13; h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

#ifdef __METAL_VERSION__

constant uint RKV_SIGN[4] = {RKV_SIGN_W0, RKV_SIGN_W1, RKV_SIGN_W2, RKV_SIGN_W3};

// Lane l of 32 holds elements 4l..4l+3 of a 128-element vector. Four 3-bit
// codes are 12 bits, so two lanes share 3 bytes.
inline ushort4 unpack3(const device uchar* v, ushort lane) {
  ushort b = (3 * lane) >> 1;
  ushort w = ushort(v[b]) | ushort(ushort(v[b + 1]) << 8);
  w >>= 4 * (lane & 1);
  return (ushort4(w) >> ushort4(0, 3, 6, 9)) & 7;
}

// Two lanes share the middle byte. Only the even lane writes, or the bytes race.
inline void pack3(device uchar* v, ushort4 c, ushort lane) {
  uint w  = uint(c.x) | uint(c.y) << 3 | uint(c.z) << 6 | uint(c.w) << 9;
  uint hi = simd_shuffle_xor(w, ushort(1));
  if ((lane & 1) == 0) {
    uint t = w | (hi << 12);
    device uchar* p = v + 3 * (lane >> 1);
    p[0] = uchar(t); p[1] = uchar(t >> 8); p[2] = uchar(t >> 16);
  }
}

// 4-bit codes: lane l owns bytes 2l and 2l+1.
inline ushort4 unpack4(const device uchar* v, ushort lane) {
  ushort w = ushort(v[2 * lane]) | ushort(ushort(v[2 * lane + 1]) << 8);
  return (ushort4(w) >> ushort4(0, 4, 8, 12)) & 15;
}
inline void pack4(device uchar* v, ushort4 c, ushort lane) {
  v[2 * lane]     = uchar(c.x | (c.y << 4));
  v[2 * lane + 1] = uchar(c.z | (c.w << 4));
}

// 8-bit codes: lane l owns bytes 4l..4l+3.
inline ushort4 unpack8(const device uchar* v, ushort lane) {
  return ushort4(((const device uchar4*)v)[lane]);
}
inline void pack8(device uchar* v, ushort4 c, ushort lane) {
  ((device uchar4*)v)[lane] = uchar4(c);
}

template <int BITS> inline ushort4 unpack_codes(const device uchar* v, ushort lane);
template <> inline ushort4 unpack_codes<3>(const device uchar* v, ushort lane) { return unpack3(v, lane); }
template <> inline ushort4 unpack_codes<4>(const device uchar* v, ushort lane) { return unpack4(v, lane); }
template <> inline ushort4 unpack_codes<8>(const device uchar* v, ushort lane) { return unpack8(v, lane); }

// Every lane of the simdgroup must call these (pack3 shuffles).
template <int BITS> inline void pack_codes(device uchar* v, ushort4 c, ushort lane);
template <> inline void pack_codes<3>(device uchar* v, ushort4 c, ushort lane) { pack3(v, c, lane); }
template <> inline void pack_codes<4>(device uchar* v, ushort4 c, ushort lane) { pack4(v, c, lane); }
template <> inline void pack_codes<8>(device uchar* v, ushort4 c, ushort lane) { pack8(v, c, lane); }

inline uint rkv_row(RkvRows r, uint p) { return (p - r.first) & r.mask; }

// Normalized 128-point Hadamard. rotate(x) = hadamard(x * sign); unrotate(y) = hadamard(y) * sign.
inline float4 hadamard128(float4 x, ushort lane) {
  x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
  x = float4(x.x + x.z, x.y + x.w, x.x - x.z, x.y - x.w);
  for (ushort s = 1; s < 32; s <<= 1) {
    float4 o = simd_shuffle_xor(x, s);
    x = (lane & s) ? o - x : x + o;
  }
  return x * 0.08838835f;
}

inline float4 rkv_sign4(ushort lane) {
  uint w = RKV_SIGN[lane >> 3] >> (4 * (lane & 7));
  return float4((w & 1) ? -1.0f : 1.0f, (w & 2) ? -1.0f : 1.0f,
                (w & 4) ? -1.0f : 1.0f, (w & 8) ? -1.0f : 1.0f);
}
inline float4 rotate128(float4 x, ushort lane) { return hadamard128(x * rkv_sign4(lane), lane); }
inline float4 unrotate128(float4 y, ushort lane) { return hadamard128(y, lane) * rkv_sign4(lane); }

// Level value c for a code. Uniform levels are code - (2^b - 1)/2; Lloyd-Max
// levels are in units of sigma.
template <int BITS, bool LLOYD> inline float4 rkv_levels(ushort4 c) {
  if (LLOYD) {
    if (BITS == 3) return float4(RKV_LLOYD3[c.x], RKV_LLOYD3[c.y], RKV_LLOYD3[c.z], RKV_LLOYD3[c.w]);
    return float4(RKV_LLOYD4[c.x], RKV_LLOYD4[c.y], RKV_LLOYD4[c.z], RKV_LLOYD4[c.w]);
  }
  return float4(c) - 0.5f * float((1 << BITS) - 1);
}

// The per-vector quantizer (one simdgroup, lane l holds elements 4l..4l+3).
// Keys use the unbiased scale xx/xc, Values the least-squares scale xc/cc;
// the error uses the scale after rounding to half. Same expressions as
// ref::quantize.
struct RkvQ {
  float4 c;       // level values of this lane's elements
  ushort4 code;
  float scale;    // stored scale (a half value)
  float err;      // ||x - scale * c||
  float xx;       // ||x||^2
};

template <int BITS, bool LLOYD, bool KEY>
inline RkvQ rkv_quantize(float4 x) {
  constexpr bool L = LLOYD && BITS != 8;
  RkvQ q;
  q.xx = simd_sum(dot(x, x));
  if (!(q.xx > 0.0f)) {
    q.code = ushort4(1u << (BITS - 1));
    q.c = float4(0.0f);
    q.scale = 0.0f;
    q.err = 0.0f;
    return q;
  }
  const float sigma = sqrt(q.xx * (1.0f / RKV_D));
  const float step = BITS == 3 ? RKV_STEP3 : (BITS == 4 ? RKV_STEP4 : RKV_STEP8);
  const float inv = L ? 1.0f / sigma : 1.0f / (step * sigma);
  const float4 u = x * inv;
  if (L) {
    ushort4 code = ushort4(0);
    if (BITS == 3) {
      for (int i = 0; i < 7; ++i) code += ushort4(u >= RKV_LLOYD3_T[i]);
    } else {
      for (int i = 0; i < 15; ++i) code += ushort4(u >= RKV_LLOYD4_T[i]);
    }
    q.code = code;
  } else {
    q.code = ushort4(clamp(floor(u) + float(1 << (BITS - 1)), 0.0f, float((1 << BITS) - 1)));
  }
  q.c = rkv_levels<BITS, L>(q.code);
  const float xc = simd_sum(dot(x, q.c)), cc = simd_sum(dot(q.c, q.c));
  const float s = min(KEY ? q.xx / xc : xc / cc, 65504.0f);
  q.scale = float(half(s));
  q.err = sqrt(max(q.xx - 2.0f * q.scale * xc + q.scale * q.scale * cc, 0.0f));
  return q;
}

// Histogram bin of a trigger metric, as ref::hist_bin.
inline uint rkv_hist_bin(float metric, float lo, float bpo) {
  const float b = metric > 0.0f ? floor((log2(metric) - lo) * bpo) : 0.0f;
  return uint(clamp(b, 0.0f, float(RKV_HBINS - 1)));
}

// Merge of attention partials for one query head (one simdgroup). Each
// partial is rescaled by exp(max_p - max); empty partials have sum 0.
template <bool ROT>
inline void rkv_merge(device const float* part, device float* out, uint parts_total, uint qh, ushort lane) {
  device const float* base = part + qh * parts_total * RKV_PART;
  float mx = -FLT_MAX;
  for (uint p = 0; p < parts_total; ++p)
    if (base[p * RKV_PART + 1] > 0.0f) mx = max(mx, base[p * RKV_PART]);
  float sum = 0.0f;
  float4 acc = 0.0f;
  for (uint p = 0; p < parts_total; ++p) {
    device const float* pp = base + p * RKV_PART;
    const float l = pp[1];
    if (l > 0.0f) {
      const float f = fast::exp(pp[0] - mx);
      sum += l * f;
      acc += f * ((device const float4*)(pp + 4))[lane];
    }
  }
  float4 r = sum > 0.0f ? acc / sum : float4(0.0f);
  if (ROT) r = unrotate128(r, lane);
  ((device float4*)(out + qh * RKV_D))[lane] = r;
}

#endif  // __METAL_VERSION__
#endif  // RESCUEKV_COMMON_H
