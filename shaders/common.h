// RescueKV-Metal: definitions shared by the host code and the Metal shaders.
// The Metal-only helpers sit inside #ifdef __METAL_VERSION__.
#ifndef RESCUEKV_COMMON_H
#define RESCUEKV_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define RKV_TABLE constant
#else
#include <bit>
#include <cstdint>
#define RKV_TABLE inline constexpr
#endif

#define RKV_D      128  // elements per K or V vector (head dimension)
#define RKV_BLOCK  32   // tokens per sealed block
#define RKV_HOT    64   // hot-window capacity in tokens
#define RKV_SINKS  32   // first tokens that always go to the pool
#define RKV_PLANES 4    // further bits a block of codes can have (src/planes.h)
#define RKV_HBINS  64   // bins of the per-layer, per-stream error histogram

// Sign vector D of the rotation y = H D x / sqrt(128). Bit e (word e/32,
// bit e%32) set means element e is negated. splitmix64, seed "RESCUEKV1".
#define RKV_SIGN_W0 0xf35cfc7fu
#define RKV_SIGN_W1 0xe0de1631u
#define RKV_SIGN_W2 0x19bf8a28u
#define RKV_SIGN_W3 0xa978e57eu

// Uniform quantizer step over sigma, optimal for Gaussian input.
#define RKV_STEP2 0.9957f
#define RKV_STEP3 0.5865f
#define RKV_STEP4 0.3352f
// A code that can have further bits gets a step this much wider. Its range is
// then larger, which the longer codes need. For normal data the squared error
// of a 4-bit code grows by 12%, and that of the same with one, two and three
// further bits falls by 12%, 45% and 65%.
#define RKV_WIDEN 1.15f
#define RKV_STEP8 0.03076f

// Lloyd-Max levels for Gaussian input, in units of sigma, and the decision
// thresholds between them (midpoints). code = number of thresholds <= x/sigma.
RKV_TABLE float RKV_LLOYD2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
RKV_TABLE float RKV_LLOYD2_T[3] = {-0.9816f, 0.0f, 0.9816f};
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

// Per layer and stream counters, written by the seal kernels.
struct RkvCounters {
  uint32_t next;      // pool rows handed out so far, at most `slots`
  uint32_t overflow;  // rescues dropped because the pool was full
  uint32_t rescued;   // rows written to the pool
  uint32_t sealed;    // tokens sealed
  uint32_t hist[RKV_HBINS];
  uint32_t nonfinite; // sealed vectors that hold a NaN or an infinity
};
// Word of RkvCounters.nonfinite, for the atomics of the kernels.
#define RKV_CNT_NONFINITE (4 + RKV_HBINS)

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
#define RKV_FC_KBITS   2   // uint: 2, 3, 4 or 8
#define RKV_FC_VBITS   3
#define RKV_FC_KLLOYD  4   // bool: Lloyd-Max levels for Keys
#define RKV_FC_VLLOYD  5
#define RKV_FC_STATS   6   // bool: seal only fills the histogram
#define RKV_FC_TRIGGER 7   // uint: RKV_TRIG_*
#define RKV_FC_POOL8   8   // bool: INT8 pool rows instead of FP16 (layout below)
#define RKV_FC_WTYPE   9   // uint: weight type of a matrix kernel (RKV_TYPE_*)
#define RKV_FC_XSCALE  10  // bool: the activation rows of a GEMM come with scales (swiglu)
#define RKV_FC_PF_FAST 11  // bool: prefill attention uses the measured cooperative tensor layout
#define RKV_FC_QUERY8 12   // bool: rkv_append also writes the query as int8 (rkv_attn_int8)
#define RKV_FC_KMORE  13   // uint: further bits a block of Keys can have (src/planes.h), 0 to RKV_PLANES
#define RKV_FC_VMORE  14
#define RKV_FC_VUNB   15   // bool: Values get the unbiased scale, as Keys
#define RKV_FC_KFIX   16   // bool: attention takes the noise of the codes out of the scores (RkvNoise)
#define RKV_FC_BAL    17   // bool: the append kernels balance Keys and queries (src/key_balance.h)
#define RKV_FC_AIM    18   // bool: the errors of the codes of the Keys have no part along the expected query

// Pool of one layer, `slots` rows per stream. FP16: half [2][slots][128].
// INT8 (RKV_FC_POOL8): char [2][slots][128], then one half per row,
// [2][slots]. A row is q * scale with scale = max|x| / 127. That scale takes
// the token's place in the array of scales, so attention finds the scale of
// every token there, rescued or not; the half in the pool keeps the scale of
// the token's codes. The layer stride is rounded up to 256 bytes.

// One attention partial per query head: {max, sum, -, -, o[128]}.
#define RKV_PART 132
// Partials of the hot window in RescueKV's decode attention.
#define RKV_HOT_PARTS 4
// Most tokens in a partition of rkv_attn_int8: its scores take 16 bytes of
// threadgroup memory per token.
#define RKV_INT8_PART 1024

// Prefill attention tiles (mpp_attn.h): query rows per simdgroup, keys per
// tile, and the simdgroups of a threadgroup, which share each tile: 4 when it
// is copied from FP16 rows, 8 when it is rebuilt from codes.
#define RKV_PF_MQ 16
#define RKV_PF_NK 64
#define RKV_PF_SG 4
#define RKV_PF_SG_CODES 8

struct RkvAttnArgs {
  uint32_t n_tokens;     // tokens in the main range (FP16 cache: all; RescueKV: sealed)
  uint32_t part_tokens;  // tokens per partial, a multiple of 32
  uint32_t n_parts;      // partials over the main range
  uint32_t parts_total;  // partials per query head in the buffer (RescueKV: n_parts + RKV_HOT_PARTS)
  uint32_t head_stride;  // token capacity per KV head
  uint32_t n_hot;        // RescueKV: tokens in the hot window
  uint32_t hot_first;    // RescueKV: position of the first hot token
  uint32_t slots;        // RescueKV: pool rows per stream of this layer
  uint32_t center;       // RescueKV: 1 if Keys are centered
  uint32_t pad0, pad1, pad2;
};

// What a step of a code with n further bits is worth, in steps of the short
// code: ref::nested_gain / 2^n.
struct RkvSteps {
  float k[RKV_PLANES + 1], v[RKV_PLANES + 1];
};

// Half the variance of an element of a Key read from a code with n further
// bits, over its stored scale squared (ref::nested_noise). A score that
// carries random noise of variance s has an exponential that is exp(s / 2) too
// large on average: quantized Keys would take attention from the exact ones.
struct RkvNoise {
  float k[RKV_PLANES + 1];
};

// A query head as rkv_attn_int8 takes it (rkv_write_query8 in int8_attn.h).
struct RkvQuery8 {
  float mu;              // q . (mean of the Keys)
  float unit;            // max|q| / 254: the value of a doubled score of 1
  int32_t sum[3];        // of each piece over the elements
  uint32_t pad;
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
  uint32_t q0;           // first query head of the launch
  uint32_t launch_q;     // query heads of the launch; the partials hold their rows only
  uint32_t pad0;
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
  uint32_t y_stride;    // floats between output rows
  uint32_t accumulate;  // 1: Y += X W^T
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
  uint32_t center;       // 1 if Keys are centered (RKV_FC_QUERY8 only)
  uint32_t pad0, pad1;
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

// ---- A Key mean that turns with RoPE (src/rope_mean.h) ----------------------------
// Elements i and i + 64 of a Key or a query are a pair, a point in the plane
// that RoPE turns by freq radians per token.
struct RkvTurn {
  float freq;
  float keep;            // the length that a turning point of length 1 has left when it is averaged over a block
  float ahead_c;         // the mean of cos and sin of freq * s over the distances s from which later queries
  float ahead_s;         // read a token
};

// Sums over the tokens so far without the first, with the turn of RoPE taken
// back: one per KV head. The query of a token is the mean over the query heads
// of the KV head.
struct RkvRunning {
  float sum[2][RKV_D];   // Keys, queries
  uint32_t n[2];         // vectors in them; those with a NaN or an infinity are left out
  uint32_t pad[2];
};

// Block b works with the means of tokens 1 .. 64 * 2^rkv_epoch(b) - 1, the
// longest such span that is there when it is sealed. So they do not depend on
// how the text was split into forwards.
static inline uint32_t rkv_epoch(uint32_t block) {
#ifdef __METAL_VERSION__
  return 30u - clz(block + 2u);
#else
  return 30u - static_cast<uint32_t>(std::countl_zero(block + 2u));
#endif
}

// The error of the code of a Key along the expected query counts this many
// times one in any other direction, and that many elements may take another
// code for it (rkv_aim). On Qwen3-4B 45% of the squared length of the queries
// lies along it.
#define RKV_AIM_WEIGHT 64.0f
#define RKV_AIM_STEPS 3

struct RkvMeansArgs {
  uint32_t pos0;         // position of the first token
  uint32_t n_tok;
  uint32_t n_q, n_kv;
  uint32_t epochs;       // means per KV head
  uint32_t pad0, pad1, pad2;
};

struct RkvBlockRowArgs {
  uint32_t first;        // first block
  uint32_t stride;       // rows per KV head of the output, which starts with that of the first block
  uint32_t epochs;
  float q_scale;         // as in RkvAppendArgs
};

// Sealing blocks [first / 32, first / 32 + n_blocks) of every KV head, for the
// packed cache and for fake quantization (fakequant.metal).
struct RkvSealArgs {
  uint32_t first;        // first position to seal, a multiple of 32
  uint32_t n_blocks;     // blocks of 32 tokens per KV head
  uint32_t n_kv;
  uint32_t head_stride;  // T: sealed-token capacity per KV head
  uint32_t layer;
  uint32_t slots;        // pool rows per stream of this layer, 0 without a pool
  uint32_t sinks;        // 1: the first RKV_SINKS positions always go to the pool
  uint32_t center;       // bit 0: subtract the per-head mean from Keys before quantizing; bit 1: from Values (fake quantization only)
  uint32_t count;        // 1: add each token's metric to the histogram
  uint32_t pad0, pad1, pad2;
  RkvRows src;           // where the FP16 vectors to seal are
};

// Kernels of the experiments with the choice on the CPU (fakequant.metal).
struct LabArgs {
  uint32_t first, n;     // tokens
  uint32_t head_stride;  // token capacity per KV head
  uint32_t stream;       // 0: Keys, 1: Values
  uint32_t center;       // 1: subtract the mean of the head first
  uint32_t bits;         // affine formats
  float full;            // how much of the length that the least-squares scale loses is given back: 0 none, 1 all
  uint32_t blocks;       // > 0: there are a mean Key and an expected query per block of 32 tokens, this many per head
  uint32_t turn;         // 1: that mean is subtracted, not the one of the head
  uint32_t aim;          // 1: the errors of the Keys have no part along the expected query; 2: nor those of the
                         // shorter forms of a nested code
  uint32_t pad0, pad1;
};

// Nested codes (ref::Nested) in the FP16 cache: how to write and to shorten them.
struct LabNestArgs {
  uint32_t first, n;     // tokens
  uint32_t head_stride;
  uint32_t stream;
  uint32_t center;
  uint32_t base;         // bits of the base code
  float step;            // its step over the rms of the vector
  float full;            // as in LabArgs
  float gain[8];         // ref::nested_gain of base + i bits
  uint32_t blocks, turn, aim;  // as in LabArgs
  uint32_t pad0;
};

// Rescue keys: the order in which vectors get pool rows, larger first. 0: the
// vector does not want one. Sinks, and vectors with a NaN or an infinity, come
// before everything else.
#define RKV_KEY_FIRST 0xFFFFu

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

// ---- Packed codes ----
// A row of 128 codes is four quarters of 32. The codes of a quarter lie so
// that masks and shifts of whole words give one byte per code, in order.
// Code e of a quarter, with j = e / 4 and k = e % 4:
//   2 bits, 8 bytes: bits 2 (j % 4) and up of byte 4 (j / 4) + k.
//   3 bits, 12 bytes: for j < 6, bits 3 (j / 3) and up of byte 4 (j % 3) + k.
//     For j = 6 and 7 the low two bits are bits 6 and 7 of byte 4 (j - 6) + k,
//     and the top bit is bit j of byte 8 + k.
//   4 bits, 16 bytes: the low half of byte e, or the high half of byte e - 16.
//   8 bits, 32 bytes: byte e.
// Lane l of 32 holds elements 4l..4l+3 of a vector: j = l % 8 of quarter l / 8.

// The 32 codes of a quarter, a byte each: 0..15 in a, 16..31 in b.
inline void rkv_quarter2(uint2 w, thread uint4& a, thread uint4& b) {
  a = (uint4(w.x) >> uint4(0, 2, 4, 6)) & 0x03030303u;
  b = (uint4(w.y) >> uint4(0, 2, 4, 6)) & 0x03030303u;
}
inline void rkv_quarter3(uint3 w, thread uint4& a, thread uint4& b) {
  const uint3 x = w & 0x07070707u, y = (w >> 3) & 0x07070707u, r = (w >> 6) & 0x03030303u;
  a = uint4(x, y.x);
  b = uint4(y.yz, r.x | ((r.z & 0x01010101u) << 2), r.y | ((r.z & 0x02020202u) << 1));
}
inline void rkv_quarter4(uint4 w, thread uint4& a, thread uint4& b) {
  a = w & 0x0F0F0F0Fu;
  b = (w >> 4) & 0x0F0F0F0Fu;
}

// Further bits (src/planes.h): a plane is one more bit for the codes of a
// block, 16 bytes per row, a uint per quarter. Bit 8 k + j of it belongs to
// code 4 j + k. The first plane holds the bit right after the short code.
#define RKV_CELL (RKV_BLOCK * RKV_D / 8)  // bytes of a plane

// Appends a bit to every code of a quarter, a byte each. on: 0 leaves them.
inline void rkv_add_plane(thread uint4& a, thread uint4& b, uint plane, uint on) {
  const uint one = on * 0x01010101u;
  a = (a << on) | ((uint4(plane) >> uint4(0, 1, 2, 3)) & one);
  b = (b << on) | ((uint4(plane) >> uint4(4, 5, 6, 7)) & one);
}
// The same for the four codes of a lane. row: the token's 16 bytes.
inline ushort4 rkv_add_plane(ushort4 c, device const uint* row, uint on, ushort lane) {
  const uint w = (row[lane / 8] >> (lane % 8)) & (on * 0x01010101u);
  return (c << ushort(on)) | ushort4(as_type<uchar4>(w));
}
// Every lane of the simdgroup must call it (it shuffles).
inline void rkv_write_plane(device uint* row, ushort4 bit, ushort lane) {
  uint w = as_type<uint>(uchar4(bit)) << (lane % 8);
  w |= simd_shuffle_xor(w, ushort(1));
  w |= simd_shuffle_xor(w, ushort(2));
  w |= simd_shuffle_xor(w, ushort(4));
  if (lane % 8 == 0) row[lane / 8] = w;
}
// The planes that block b has; they are the first of its `more` places.
inline uint rkv_count_planes(device const uint* cells, uint b, uint more) {
  uint n = 0;
#pragma clang loop unroll(full)
  for (uint j = 0; j < RKV_PLANES; ++j)
    if (j < more) n += uint(cells[b * more + j] != 0);
  return n;
}

inline ushort4 unpack2(const device uchar* v, ushort lane) {
  const uint w = ((const device uint*)v)[lane / 4];
  return ushort4(as_type<uchar4>((w >> (2 * (lane % 4))) & 0x03030303u));
}
inline void pack2(device uchar* v, ushort4 c, ushort lane) {
  uint x = as_type<uint>(uchar4(c));
  x |= simd_shuffle_xor(x, ushort(1)) << 2;
  x |= simd_shuffle_xor(x, ushort(2)) << 4;
  if (lane % 4 == 0) ((device uint*)v)[lane / 4] = x;
}

inline ushort4 unpack3(const device uchar* v, ushort lane) {
  const device uint* w = (const device uint*)v + lane / 8 * 3;
  const uint j = lane % 8, x = w[j < 6 ? j % 3 : j - 6], z = w[2];
  const uint c = j < 6 ? (x >> (3 * (j / 3))) & 0x07070707u : ((x >> 6) & 0x03030303u) | (((z >> j) & 0x01010101u) << 2);
  return ushort4(as_type<uchar4>(c));
}
inline void pack3(device uchar* v, ushort4 c, ushort lane) {
  const uint x = as_type<uint>(uchar4(c));
  const ushort q = lane & 24, j = lane & 7;
  const uint y = simd_shuffle(x, ushort(q | ((j + 3) & 7)));
  const uint c6 = simd_shuffle(x, ushort(q | 6)), c7 = simd_shuffle(x, ushort(q | 7));
  if (j > 2) return;
  const uint top = j == 0   ? (c6 & 0x03030303u) << 6
                   : j == 1 ? (c7 & 0x03030303u) << 6
                            : ((c6 >> 2) & 0x01010101u) << 6 | ((c7 >> 2) & 0x01010101u) << 7;
  ((device uint*)v)[q / 8 * 3 + j] = x | y << 3 | top;
}

inline ushort4 unpack4(const device uchar* v, ushort lane) {
  const uint j = lane % 8, w = ((const device uint*)v)[lane / 8 * 4 + j % 4];
  return ushort4(as_type<uchar4>((w >> (4 * (j / 4))) & 0x0F0F0F0Fu));
}
inline void pack4(device uchar* v, ushort4 c, ushort lane) {
  const uint x = as_type<uint>(uchar4(c)), y = simd_shuffle_xor(x, ushort(4));
  if ((lane & 4) == 0) ((device uint*)v)[lane / 8 * 4 + lane % 8] = x | y << 4;
}

inline ushort4 unpack8(const device uchar* v, ushort lane) {
  return ushort4(((const device uchar4*)v)[lane]);
}
inline void pack8(device uchar* v, ushort4 c, ushort lane) {
  ((device uchar4*)v)[lane] = uchar4(c);
}

template <int BITS> inline ushort4 unpack_codes(const device uchar* v, ushort lane);
template <> inline ushort4 unpack_codes<2>(const device uchar* v, ushort lane) { return unpack2(v, lane); }
template <> inline ushort4 unpack_codes<3>(const device uchar* v, ushort lane) { return unpack3(v, lane); }
template <> inline ushort4 unpack_codes<4>(const device uchar* v, ushort lane) { return unpack4(v, lane); }
template <> inline ushort4 unpack_codes<8>(const device uchar* v, ushort lane) { return unpack8(v, lane); }

// Every lane of the simdgroup must call these (they shuffle).
template <int BITS> inline void pack_codes(device uchar* v, ushort4 c, ushort lane);
template <> inline void pack_codes<2>(device uchar* v, ushort4 c, ushort lane) { pack2(v, c, lane); }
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
    if (BITS == 2) return float4(RKV_LLOYD2[c.x], RKV_LLOYD2[c.y], RKV_LLOYD2[c.z], RKV_LLOYD2[c.w]);
    if (BITS == 3) return float4(RKV_LLOYD3[c.x], RKV_LLOYD3[c.y], RKV_LLOYD3[c.z], RKV_LLOYD3[c.w]);
    return float4(RKV_LLOYD4[c.x], RKV_LLOYD4[c.y], RKV_LLOYD4[c.z], RKV_LLOYD4[c.w]);
  }
  return float4(c) - 0.5f * float((1 << BITS) - 1);
}

// The per-vector quantizer (one simdgroup, lane l holds elements 4l..4l+3).
// The error uses the scale after rounding to half. Same expressions as
// ref::quantize. A vector that holds a NaN or an infinity gets a NaN scale and
// an infinite error (no other vector has one): it reads back as NaN, never as
// a plausible vector.
struct RkvQ {
  float4 c;       // level values of this lane's elements
  float4 u;       // uniform levels: the elements in steps of the code
  ushort4 code;
  float scale;    // stored scale (a half value)
  float err;      // ||x - scale * c||
  float xx;       // ||x||^2
};

template <int BITS, bool L>
inline ushort4 rkv_code(float4 u) {  // u: in units of sigma (Lloyd-Max) or of the step
  if (!L) return ushort4(clamp(floor(u) + float(1 << (BITS - 1)), 0.0f, float((1 << BITS) - 1)));
  ushort4 code = ushort4(0);
  if (BITS == 2) {
    for (int i = 0; i < 3; ++i) code += ushort4(u >= RKV_LLOYD2_T[i]);
  } else if (BITS == 3) {
    for (int i = 0; i < 7; ++i) code += ushort4(u >= RKV_LLOYD3_T[i]);
  } else {
    for (int i = 0; i < 15; ++i) code += ushort4(u >= RKV_LLOYD4_T[i]);
  }
  return code;
}

// Takes the part along `to` out of the error x - unit * c of uniform levels c:
// RKV_AIM_STEPS times the step up or down of a single element that is worth
// most, among equal ones the first. An element may have the levels lo to hi.
// Those next to a threshold cost little, those where `to` is large help most.
inline float4 rkv_aim(float4 x, float4 to, float4 c, float4 lo, float4 hi, float unit, ushort lane) {
  const float tt = simd_sum(dot(to, to));
  if (!(tt > 0.0f) || !isfinite(tt)) return c;
  const float4 u = to * rsqrt(tt);
  const uint4 place = 4 * lane + uint4(0, 1, 2, 3);
  float4 r = x - unit * c;
  float along = simd_sum(dot(u, r));
  for (uint i = 0; i < RKV_AIM_STEPS; ++i) {
    // What the step that makes `along` smaller takes from |r|^2 + RKV_AIM_WEIGHT along^2.
    const float4 way = select(float4(-1.0f), float4(1.0f), along * u > 0.0f), d = way * unit, du = d * u;
    float4 worth = d * (2.0f * r - d) + RKV_AIM_WEIGHT * du * (2.0f * along - du);
    worth = select(float4(0.0f), worth, c + way >= lo && c + way <= hi);
    const float most = simd_max(max(max(worth.x, worth.y), max(worth.z, worth.w)));
    if (!(most > 0.0f)) break;
    const uint4 at = select(uint4(RKV_D), place, worth == most);
    const bool4 mine = place == simd_min(min(min(at.x, at.y), min(at.z, at.w)));
    c += select(float4(0.0f), way, mine);
    r -= select(float4(0.0f), d, mine);
    along -= simd_sum(dot(select(float4(0.0f), du, mine), float4(1.0f)));
  }
  return c;
}

// unbiased: the scale xx/xc, else the least-squares one, xc/cc (ref::Scale).
// widen: a factor for the step of uniform levels. aimed, for uniform levels:
// the error has almost no part along `to` (rkv_aim).
template <int BITS, bool LLOYD>
inline RkvQ rkv_quantize(float4 x, bool unbiased, float widen = 1.0f, bool aimed = false, float4 to = float4(0.0f), ushort lane = 0) {
  constexpr bool L = LLOYD && BITS != 8;
  RkvQ q;
  q.xx = simd_sum(dot(x, x));
  if (!(q.xx > 0.0f) || !isfinite(q.xx)) {
    const bool zero = q.xx == 0.0f;
    q.code = ushort4(1u << (BITS - 1));
    q.c = q.u = float4(0.0f);
    q.scale = zero ? 0.0f : NAN;
    q.err = zero ? 0.0f : INFINITY;
    return q;
  }
  const float sigma = sqrt(q.xx * (1.0f / RKV_D));
  const float step = widen * (BITS == 2 ? RKV_STEP2 : BITS == 3 ? RKV_STEP3 : BITS == 4 ? RKV_STEP4 : RKV_STEP8);
  const float inv = L ? 1.0f / sigma : 1.0f / (step * sigma);
  q.u = x * inv;
  q.code = rkv_code<BITS, L>(q.u);
  q.c = rkv_levels<BITS, L>(q.code);
  for (bool done = !aimed || L;; done = true) {
    const float xc = simd_sum(dot(x, q.c)), cc = simd_sum(dot(q.c, q.c));
    const float s = min(unbiased ? q.xx / xc : xc / cc, 65504.0f);
    q.scale = float(half(s));
    q.err = sqrt(max(q.xx - 2.0f * q.scale * xc + q.scale * q.scale * cc, 0.0f));
    if (done) return q;
    const float most = 0.5f * float((1 << BITS) - 1);
    q.c = rkv_aim(x, to, q.c, float4(-most), float4(most), q.scale, lane);
    q.code = ushort4(q.c + most);
  }
}

// The code with `more` further bits, for the elements u in steps of the short
// one: the code nearest to u whose first bits are the short code.
inline ushort4 rkv_long_code(float4 u, ushort4 code, uint bits, uint more) {
  const float4 first = float4(code) * float(1u << more);
  return ushort4(clamp(floor(u * float(1u << more)) + float(1u << (bits + more - 1)), first, first + float((1u << more) - 1u)));
}

// Histogram bin of a trigger metric, as ref::hist_bin.
inline uint rkv_hist_bin(float metric, float lo, float bpo) {
  const float b = metric > 0.0f ? floor((log2(metric) - lo) * bpo) : 0.0f;
  return uint(clamp(b, 0.0f, float(RKV_HBINS - 1)));
}

// Rescue key of a finite vector that is not a sink, as ref::rescue_key: 0 if
// the trigger leaves it, else its place in the trigger's own order, compared
// in half precision (the bits of positive halves sort like their values).
inline ushort rkv_rescue_key(uint trigger, float metric, RkvTau tau, uint layer, uint head, uint token) {
  if (trigger == RKV_TRIG_L2) return metric > tau.tau ? max(as_type<ushort>(half(metric)), ushort(1)) : ushort(0);
  if (trigger == RKV_TRIG_NORM) return layer >= 2 && metric < tau.tau ? ushort(0x7C01 - as_type<ushort>(half(metric))) : ushort(0);
  if (trigger == RKV_TRIG_RAND) {
    const uint hash = rkv_hash(layer, head, token);
    return hash < tau.rnd_thr ? ushort(1 + (~hash >> 17)) : ushort(0);
  }
  return 0;
}

// What the first pass of a seal does with one vector's error, on one lane:
// histogram, count of non-finite vectors, and the rescue key it returns.
// metric is what the trigger compares: the error, or the Key norm.
inline ushort rkv_score(uint trigger, bool stats, float err, float metric, uint token, uint head, uint s,
                        device RkvCounters* cnt, constant RkvTau* tau, constant RkvSealArgs& a) {
  device atomic_uint* c = (device atomic_uint*)(cnt + s);
  const bool sink = a.sinks != 0 && token < RKV_SINKS;
  const bool bad = isinf(err);  // the vector holds a NaN or an infinity
  if (a.count != 0 && !sink && isfinite(metric))
    atomic_fetch_add_explicit(c + 4 + rkv_hist_bin(metric, tau[s].hist_lo, tau[s].hist_bpo), 1u, memory_order_relaxed);
  if (stats) return 0;
  if (bad) atomic_fetch_add_explicit(c + RKV_CNT_NONFINITE, 1u, memory_order_relaxed);
  if (a.slots == 0) return 0;
  if (sink || bad) return ushort(RKV_KEY_FIRST);
  // The norm and random triggers decide both streams with the Key threshold.
  return rkv_rescue_key(trigger, metric, trigger == RKV_TRIG_L2 ? tau[s] : tau[0], a.layer, head, token);
}

// ---- Merging attention partials ----
// Each partial of a query head is rescaled by exp(max_p - max); empty partials
// have sum 0. The tests are != 0 and not > 0: a partial that saw a NaN must
// reach the output, not be left out like an empty one.

// Prefill, a few partials: one simdgroup per row. base: the row's partials.
inline float4 rkv_merge_few(device const float* base, uint parts, ushort lane) {
  float mx = -FLT_MAX;
  for (uint p = 0; p < parts; ++p)
    if (base[p * RKV_PART + 1] != 0.0f) mx = max(mx, base[p * RKV_PART]);
  float sum = 0.0f;
  float4 acc = 0.0f;
  for (uint p = 0; p < parts; ++p) {
    device const float* x = base + p * RKV_PART;
    if (x[1] == 0.0f) continue;
    const float f = fast::exp(x[0] - mx);
    sum += x[1] * f;
    acc += f * ((device const float4*)(x + 4))[lane];
  }
  return sum != 0.0f ? acc / sum : float4(0.0f);
}

// Decode, up to hundreds of partials: a threadgroup of four simdgroups per
// query head shares them, and a thread has eight loads on their way at a time.
// Returns the output to the first simdgroup. sums [128] and tops [4] are
// threadgroup memory.
inline float4 rkv_merge_many(device const float* base, uint parts, threadgroup float4* sums, threadgroup float* tops,
                             ushort sg, ushort lane) {
  const uint tid = sg * 32 + lane;
  float mx = -FLT_MAX;
  for (uint p = tid; p < parts; p += 128) {
    const float2 x = *(device const float2*)(base + p * RKV_PART);
    if (x.y != 0.0f) mx = max(mx, x.x);
  }
  tops[sg] = simd_max(mx);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = max(max(tops[0], tops[1]), max(tops[2], tops[3]));
  float sum = 0.0f;
  float4 acc = 0.0f;
  for (uint p0 = sg; p0 < parts; p0 += 32) {
    float2 x[8];
    float4 o[8];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) {
      device const float* b = base + min(p0 + 4 * j, parts - 1) * RKV_PART;
      x[j] = *(device const float2*)b;
      o[j] = ((device const float4*)(b + 4))[lane];
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) {
      if (p0 + 4 * j >= parts || x[j].y == 0.0f) continue;
      const float f = fast::exp(x[j].x - mx);
      sum += x[j].y * f;
      acc += f * o[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sums[tid] = acc;
  tops[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return 0.0f;
  acc = sums[lane] + sums[lane + 32] + sums[lane + 64] + sums[lane + 96];
  sum = tops[0] + tops[1] + tops[2] + tops[3];
  return sum != 0.0f ? acc / sum : float4(0.0f);
}

#endif  // __METAL_VERSION__
#endif  // RESCUEKV_COMMON_H
