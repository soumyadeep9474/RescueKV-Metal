// Phase-4 probe: fake quantization of the FP16 cache. Each sealed token is
// quantized and immediately reconstructed in place, unless the rescue policy
// keeps it, so the model sees exactly the values RescueKV would give it
// without the packed format. It seals in the same three passes, with the same
// scores and the same second pass (rkv_assign) as the real cache: fq_seal
// scores the vectors, and fq_apply overwrites those that got no pool row.
#include "common.h"

constant bool FC_ROTATE  [[function_constant(RKV_FC_ROTATE)]];
constant uint FC_KBITS   [[function_constant(RKV_FC_KBITS)]];   // 2, 3, 4, 8, or 16 (left in FP16)
constant uint FC_VBITS   [[function_constant(RKV_FC_VBITS)]];
constant bool FC_KLLOYD  [[function_constant(RKV_FC_KLLOYD)]];
constant bool FC_VLLOYD  [[function_constant(RKV_FC_VLLOYD)]];
constant bool FC_STATS   [[function_constant(RKV_FC_STATS)]];   // fq_seal only fills the histogram
constant uint FC_TRIGGER [[function_constant(RKV_FC_TRIGGER)]];
constant bool FC_VUNB_   [[function_constant(RKV_FC_VUNB)]];    // the unbiased scale for Values too
constant bool FC_VUNB = is_function_constant_defined(FC_VUNB_) ? FC_VUNB_ : false;

inline RkvQ fq_bits(float4 x, uint bits, bool lloyd, bool unbiased, bool aimed, float4 to, ushort lane) {
  if (bits == 2) return lloyd ? rkv_quantize<2, true>(x, unbiased) : rkv_quantize<2, false>(x, unbiased, 1.0f, aimed, to, lane);
  if (bits == 3) return lloyd ? rkv_quantize<3, true>(x, unbiased) : rkv_quantize<3, false>(x, unbiased, 1.0f, aimed, to, lane);
  if (bits == 4) return lloyd ? rkv_quantize<4, true>(x, unbiased) : rkv_quantize<4, false>(x, unbiased, 1.0f, aimed, to, lane);
  return rkv_quantize<8, false>(x, unbiased, 1.0f, aimed, to, lane);
}

// Quantizes a vector of stream s (0: Keys) after centering and rotation.
// aimed: the errors of the Keys have no part along `to`, which is rotated here.
inline RkvQ fq_quantize(uint s, float4 x, ushort lane, bool aimed = false, float4 to = float4(0.0f)) {
  if (FC_ROTATE) x = rotate128(x, lane);
  if (FC_ROTATE && aimed && s == 0) to = rotate128(to, lane);
  return s == 0 ? fq_bits(x, FC_KBITS, FC_KLLOYD, true, aimed, to, lane) : fq_bits(x, FC_VBITS, FC_VLLOYD, FC_VUNB, false, to, lane);
}

// Per-head mean of a token range, for centering (not in the spec; an
// experiment). One simdgroup per (KV head, stream).
kernel void fq_mean(
    device const half4* K  [[buffer(0)]],
    device const half4* V  [[buffer(1)]],
    device float4*      mu [[buffer(2)]],  // this layer: [2][n_kv][128]
    constant MeanArgs&  a  [[buffer(3)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    uint2  ntg  [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint h = tg.x, s = tg.y;
  device const half4* src = (s == 0 ? K : V) + size_t(h) * a.head_stride * 32;
  float4 acc = 0.0f;
  uint n = 0;
  for (uint t = a.first; t < a.first + a.count; ++t) {
    const float4 x = float4(src[t * 32 + lane]);
    if (!simd_all(all(isfinite(x)))) continue;  // as rkv_mean
    acc += x;
    ++n;
  }
  mu[(s * ntg.x + h) * 32 + lane] = acc / float(max(n, 1u));
}

// One simdgroup per (token, KV head, stream), as rkv_seal: the histogram and
// the rescue key of each vector.
kernel void fq_seal(
    device const half4*   K    [[buffer(0)]],  // this layer: [n_kv][a.head_stride][128]
    device const half4*   V    [[buffer(1)]],
    device ushort*        keys [[buffer(2)]],  // [2][n_kv][32 * n_blocks]
    device RkvCounters*   cnt  [[buffer(3)]],  // this layer: {K, V}
    constant RkvTau*      tau  [[buffer(4)]],  // this layer: {K, V}
    constant RkvSealArgs& a    [[buffer(5)]],
    device const float4*  mu   [[buffer(6)]],  // this layer: [2][n_kv][128]
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint h = tg.y, s = tg.z, t = a.first + tg.x;
  device ushort* key = keys + (size_t(s) * a.n_kv + h) * a.n_blocks * RKV_BLOCK + tg.x;
  if ((s == 0 ? FC_KBITS : FC_VBITS) == 16) {
    if (lane == 0 && !FC_STATS) *key = 0;
    return;
  }
  const size_t i = (size_t(h) * a.head_stride + t) * 32 + lane;
  float4 x = float4((s == 0 ? K : V)[i]);
  if ((a.center >> s) & 1u) x -= mu[(s * a.n_kv + h) * 32 + lane];
  const float err = fq_quantize(s, x, lane).err;
  float metric = err;
  if (FC_TRIGGER == RKV_TRIG_NORM) {
    const float4 k = float4(K[i]);
    metric = sqrt(simd_sum(dot(k, k)));
  }
  if (lane != 0) return;
  const ushort order = rkv_score(FC_TRIGGER, FC_STATS, err, metric, t, h, s, cnt, tau, a);
  if (!FC_STATS) *key = order;
}

// One simdgroup per (token, KV head, stream), after rkv_assign: replaces each
// vector without a pool row by its reconstruction.
kernel void fq_apply(
    device half4*         K    [[buffer(0)]],
    device half4*         V    [[buffer(1)]],
    device const uint2*   kdir [[buffer(2)]],  // this layer: [n_kv][a.head_stride / 32] {mask, base}
    device const uint2*   vdir [[buffer(3)]],
    constant RkvSealArgs& a    [[buffer(4)]],
    device const float4*  mu   [[buffer(5)]],
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint h = tg.y, s = tg.z, t = a.first + tg.x;
  if ((s == 0 ? FC_KBITS : FC_VBITS) == 16) return;
  const uint mask = (s == 0 ? kdir : vdir)[size_t(h) * (a.head_stride / RKV_BLOCK) + t / RKV_BLOCK].x;
  if ((mask >> (t % RKV_BLOCK)) & 1u) return;
  device half4* row = (s == 0 ? K : V) + (size_t(h) * a.head_stride + t) * 32 + lane;
  const float4 m = ((a.center >> s) & 1u) ? mu[(s * a.n_kv + h) * 32 + lane] : float4(0.0f);
  const RkvQ q = fq_quantize(s, float4(*row) - m, lane);
  float4 r = q.c * q.scale;
  if (FC_ROTATE) r = unrotate128(r, lane);
  *row = half4(r + m);
}

// ---- Experiments with the choice on the CPU (bench/lab_cache.h) ------------------------------
// Every layer in one dispatch: X is one stream of the FP16 cache,
// [L][n_kv][head_stride][128]. The means are [L][n_kv][128], or if they turn
// with RoPE [L][n_kv][a.blocks][128], as the expected queries are.

template <class Args>
inline float4 lab_mean(device const float4* mu, constant Args& a, uint head, uint token, ushort lane) {
  if (a.center == 0) return float4(0.0f);
  return mu[(a.turn != 0 ? size_t(head) * a.blocks + token / RKV_BLOCK : size_t(head)) * 32 + lane];
}
template <class Args>
inline float4 lab_query(device const float4* to, constant Args& a, uint head, uint token, ushort lane) {
  return a.blocks != 0 && a.stream == 0 ? to[(size_t(head) * a.blocks + token / RKV_BLOCK) * 32 + lane] : float4(0.0f);
}

// The scale between the least-squares one (full = 0), with which a vector
// comes back too short, and the unbiased one (1).
inline float lab_scale(float xx, float xc, float cc, float full) {
  if (full == 1.0f) return xx / xc;
  return full == 0.0f ? xc / cc : xc / cc * powr(xx * cc / (xc * xc), full);
}

// Squared quantization error and squared norm of tokens [first, first + n), and
// the score that the expected query gives a Key without its mean: one
// simdgroup per (token, KV head of any layer).
kernel void lab_measure(
    device const half4*    X   [[buffer(0)]],
    device packed_float3*  out [[buffer(1)]],  // [L * n_kv][n]
    constant LabArgs&      a   [[buffer(2)]],
    device const float4*   mu  [[buffer(3)]],
    device const float4*   to  [[buffer(6)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint head = tg.y, t = a.first + tg.x;
  const float4 x = float4(X[((size_t(head) * a.head_stride + t) * 32) + lane]);
  const float4 y = x - lab_mean(mu, a, head, t, lane), q = lab_query(to, a, head, t, lane);
  const float err = fq_quantize(a.stream, y, lane, a.aim != 0, q).err;
  const float norm2 = simd_sum(dot(x, x)), score = simd_sum(dot(y, q));
  if (lane == 0) out[size_t(head) * a.n + tg.x] = packed_float3(err * err, norm2, score);
}

// Replaces the listed rows by their reconstruction from codes and scale.
kernel void lab_quantize_rows(
    device half4*         X    [[buffer(0)]],
    device const uint*    rows [[buffer(1)]],  // token rows of X
    constant LabArgs&     a    [[buffer(2)]],
    device const float4*  mu   [[buffer(3)]],
    device const float4*  to   [[buffer(6)]],
    uint   tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  device half4* row = X + size_t(rows[tg]) * 32 + lane;
  const uint head = rows[tg] / a.head_stride, t = rows[tg] % a.head_stride;
  const float4 m = lab_mean(mu, a, head, t, lane);
  const RkvQ q = fq_quantize(a.stream, float4(*row) - m, lane, a.aim != 0, lab_query(to, a, head, t, lane));
  float scale = q.scale;
  if (a.full != (a.stream == 0 ? 1.0f : 0.0f) && scale > 0.0f) {
    const float4 x = FC_ROTATE ? rotate128(float4(*row) - m, lane) : float4(*row) - m;
    scale = float(half(lab_scale(simd_sum(dot(x, x)), simd_sum(dot(x, q.c)), simd_sum(dot(q.c, q.c)), a.full)));
  }
  float4 r = q.c * scale;
  if (FC_ROTATE) r = unrotate128(r, lane);
  *row = half4(r + m);
}

// Nested codes. What a vector needs to be read and shortened: the scale of the
// base code and the bits it has now, 0 if it is not coded.
struct LabCode {
  half scale;
  ushort bits;
};

inline float4 lab_nested_code(float4 u, uint bits) {  // u: in steps of this width
  return clamp(floor(u) + float(1u << (bits - 1)), 0.0f, float((1u << bits) - 1u));
}
inline float4 lab_nested_level(float4 code, uint bits) { return code - 0.5f * float((1u << bits) - 1u); }

inline float lab_nested_unit(float scale, constant LabNestArgs& a, uint bits) {
  return scale * a.gain[bits - a.base] / float(1u << (bits - a.base));
}

// The base code of a rotated vector, its scale and one over its step, as
// ref::quantize_nested. False if there is nothing to code. to: rotated, for
// a.aim.
inline bool lab_nested_base(float4 x, float4 to, constant LabNestArgs& a, ushort lane, thread float4& code, thread float& scale, thread float& inv) {
  const float xx = simd_sum(dot(x, x));
  if (!(xx > 0.0f) || !isfinite(xx)) return false;
  inv = 1.0f / (a.step * sqrt(xx * (1.0f / RKV_D)));
  float4 c = lab_nested_level(lab_nested_code(x * inv, a.base), a.base);
  const float most = 0.5f * float((1u << a.base) - 1u);
  for (bool done = a.aim == 0 || a.stream != 0;; done = true) {
    scale = float(half(min(lab_scale(xx, simd_sum(dot(x, c)), simd_sum(dot(c, c)), a.full), 65504.0f)));
    if (done) break;
    c = rkv_aim(x, to, c, float4(-most), float4(most), scale, lane);
  }
  code = c + most;
  return true;
}

// The code with `bits` bits whose first ones are the base code: bit by bit if
// each shorter code shall be free of errors along `to`, else at once.
inline float4 lab_nested_long(float4 x, float4 to, float4 code, float scale, float inv, constant LabNestArgs& a, ushort lane, uint bits) {
  const bool aimed = a.aim == 2 && a.stream == 0;
  for (uint b = aimed ? a.base + 1 : bits; b <= bits; ++b) {
    const float parts = aimed ? 2.0f : float(1u << (bits - a.base));
    const float4 lo = code * parts, hi = lo + (parts - 1.0f);
    code = clamp(floor(x * inv * float(1u << (b - a.base))) + float(1u << (b - 1)), lo, hi);
    if (!aimed) break;
    const float half_way = 0.5f * float((1u << b) - 1u);
    code = rkv_aim(x, to, code - half_way, lo - half_way, hi - half_way, lab_nested_unit(scale, a, b), lane) + half_way;
  }
  return code;
}

// As lab_measure, for the base code.
kernel void lab_nest_measure(
    device const half4*    X   [[buffer(0)]],
    device packed_float3*  out [[buffer(1)]],  // [L * n_kv][n]
    constant LabNestArgs&  a   [[buffer(2)]],
    device const float4*   mu  [[buffer(3)]],
    device const float4*   to  [[buffer(6)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint t = a.first + tg.x;
  const float4 row = float4(X[(size_t(tg.y) * a.head_stride + t) * 32 + lane]);
  float4 x = row - lab_mean(mu, a, tg.y, t, lane), q = lab_query(to, a, tg.y, t, lane), code;
  const float score = simd_sum(dot(x, q)), norm2 = simd_sum(dot(row, row));
  if (FC_ROTATE) x = rotate128(x, lane), q = rotate128(q, lane);
  float scale, inv, err2;
  if (lab_nested_base(x, q, a, lane, code, scale, inv)) {
    const float4 d = x - lab_nested_level(code, a.base) * scale;
    err2 = simd_sum(dot(d, d));
  } else {
    err2 = simd_all(all(x == 0.0f)) ? 0.0f : INFINITY;
  }
  if (lane == 0) out[size_t(tg.y) * a.n + tg.x] = packed_float3(err2, norm2, score);
}

// The sum of the squared norms of the queries of each KV head in this forward.
kernel void lab_query_power(
    device const float4*   q    [[buffer(0)]],  // [n][n_head][128]
    device float*          out  [[buffer(1)]],  // [n_kv] of this layer
    constant uint3&        n    [[buffer(2)]],  // tokens, query heads per KV head, KV heads
    uint   tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  float sum = 0.0f;
  for (uint t = 0; t < n.x; ++t)
    for (uint g = 0; g < n.y; ++g) {
      const float4 x = q[((size_t(t) * n.z + tg) * n.y + g) * 32 + lane];
      sum += dot(x, x);
    }
  sum = simd_sum(sum);
  if (lane == 0) out[tg] = sum;
}

// Codes the listed rows with as many bits as they have now.
kernel void lab_nest_rows(
    device half4*          X     [[buffer(0)]],
    device const uint*     rows  [[buffer(1)]],
    constant LabNestArgs&  a     [[buffer(2)]],
    device const float4*   mu    [[buffer(3)]],
    device const uchar*    bits  [[buffer(4)]],  // [L * n_kv][head_stride]
    device LabCode*        state [[buffer(5)]],  // [L * n_kv][head_stride]
    device const float4*   to    [[buffer(6)]],
    uint   tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint r = rows[tg], b = bits[r], head = r / a.head_stride, t = r % a.head_stride;
  device half4* row = X + size_t(r) * 32 + lane;
  const float4 m = lab_mean(mu, a, head, t, lane);
  float4 x = float4(*row) - m, q = lab_query(to, a, head, t, lane), code;
  if (FC_ROTATE) x = rotate128(x, lane), q = rotate128(q, lane);
  float scale, inv;
  if (!lab_nested_base(x, q, a, lane, code, scale, inv)) return;
  x = lab_nested_level(lab_nested_long(x, q, code, scale, inv, a, lane, b), b) * lab_nested_unit(scale, a, b);
  *row = half4((FC_ROTATE ? unrotate128(x, lane) : x) + m);
  if (lane == 0) state[r] = LabCode{half(scale), ushort(b)};
}

// Takes from the listed rows the bits they have too many. Rows that are not
// coded (exact ones) stay as they are.
kernel void lab_nest_shorten(
    device half4*          X     [[buffer(0)]],
    device const uint*     rows  [[buffer(1)]],
    constant LabNestArgs&  a     [[buffer(2)]],
    device const float4*   mu    [[buffer(3)]],
    device const uchar*    bits  [[buffer(4)]],
    device LabCode*        state [[buffer(5)]],
    uint   tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint r = rows[tg], to = bits[r];
  const LabCode s = state[r];
  if (uint(s.bits) <= to) return;
  device half4* row = X + size_t(r) * 32 + lane;
  const float4 m = lab_mean(mu, a, r / a.head_stride, r % a.head_stride, lane);
  float4 x = float4(*row) - m;
  if (FC_ROTATE) x = rotate128(x, lane);
  const uint from = s.bits;
  const float4 code = rint(x / lab_nested_unit(float(s.scale), a, from) + 0.5f * float((1u << from) - 1u));
  x = lab_nested_level(floor(code / float(1u << (from - to))), to) * lab_nested_unit(float(s.scale), a, to);
  *row = half4((FC_ROTATE ? unrotate128(x, lane) : x) + m);
  simdgroup_barrier(mem_flags::mem_device);  // every lane has read the state
  if (lane == 0) state[r].bits = ushort(to);
}

// Replaces the listed rows by what INT8 pool rows give back.
kernel void lab_int8_rows(
    device half4*         X    [[buffer(0)]],
    device const uint*    rows [[buffer(1)]],
    uint   tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  device half4* row = X + size_t(rows[tg]) * 32 + lane;
  float4 x = float4(*row);
  if (FC_ROTATE) x = float4(half4(rotate128(x, lane)));
  const float4 y = abs(x);
  const float scale = float(half(simd_max(max(max(y.x, y.y), max(y.z, y.w))) * (1.0f / 127.0f)));
  x = scale > 0.0f ? clamp(rint(x / scale), -127.0f, 127.0f) * scale : float4(0.0f);
  *row = half4(FC_ROTATE ? unrotate128(x, lane) : x);
}

// Affine quantization of a value in a group with the given extremes, as ref::affine_group.
inline float4 lab_affine(float4 x, float4 lo, float4 hi, uint bits) {
  const float top = float((1u << bits) - 1u);
  const float4 step = float4(half4((hi - lo) / top)), zero = float4(half4(lo));
  return select(zero, zero + clamp(rint((x - zero) / step), 0.0f, top) * step, step > 0.0f);
}

// Groups of 32 elements of each token: one simdgroup per (token, KV head of any layer).
kernel void lab_affine_rows(
    device half4*         X    [[buffer(0)]],
    constant LabArgs&     a    [[buffer(1)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  device half4* row = X + (size_t(tg.y) * a.head_stride + a.first + tg.x) * 32 + lane;
  const float4 x = float4(*row);
  float lo = min(min(x.x, x.y), min(x.z, x.w)), hi = max(max(x.x, x.y), max(x.z, x.w));
  for (ushort s = 1; s < 8; s <<= 1) {
    lo = min(lo, simd_shuffle_xor(lo, s));
    hi = max(hi, simd_shuffle_xor(hi, s));
  }
  *row = half4(lab_affine(x, lo, hi, a.bits));
}

// Groups of 32 tokens of each element: one simdgroup per (block, KV head of any layer).
kernel void lab_affine_blocks(
    device half4*         X    [[buffer(0)]],
    constant LabArgs&     a    [[buffer(1)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  device half4* block = X + (size_t(tg.y) * a.head_stride + a.first + tg.x * RKV_BLOCK) * 32 + lane;
  float4 lo = INFINITY, hi = -INFINITY;
  for (uint t = 0; t < RKV_BLOCK; ++t) {
    const float4 x = float4(block[t * 32]);
    lo = min(lo, x);
    hi = max(hi, x);
  }
  for (uint t = 0; t < RKV_BLOCK; ++t) block[t * 32] = half4(lab_affine(float4(block[t * 32]), lo, hi, a.bits));
}
