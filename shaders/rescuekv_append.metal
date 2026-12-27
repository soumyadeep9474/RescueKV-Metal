// RescueKV append and seal.
//
// New K and V vectors are rotated and written in FP16 to the hot window (a
// 64-row ring per layer) or, during prefill, to one scratch buffer shared by
// all layers. Every 32 tokens, rkv_seal quantizes a block, measures each
// token's error, and copies the tokens that trip the trigger to the FP16
// pool. The pool rows and the hot window hold rotated, uncentered vectors.
#include "common.h"

constant bool FC_ROTATE   [[function_constant(RKV_FC_ROTATE)]];
constant uint FC_KBITS    [[function_constant(RKV_FC_KBITS)]];    // 3, 4 or 8
constant uint FC_VBITS    [[function_constant(RKV_FC_VBITS)]];
constant bool FC_KLLOYD   [[function_constant(RKV_FC_KLLOYD)]];
constant bool FC_VLLOYD   [[function_constant(RKV_FC_VLLOYD)]];
constant bool FC_STATS    [[function_constant(RKV_FC_STATS)]];    // seal only fills the histogram
constant uint FC_TRIGGER  [[function_constant(RKV_FC_TRIGGER)]];
constant uint FC_SEAL_SG_ [[function_constant(RKV_FC_SEAL_SG)]];
constant uint SEAL_SG = is_function_constant_defined(FC_SEAL_SG_) ? FC_SEAL_SG_ : 8;
constant bool FC_POOL8_   [[function_constant(RKV_FC_POOL8)]];    // INT8 pool rows
constant bool FC_POOL8 = is_function_constant_defined(FC_POOL8_) ? FC_POOL8_ : false;

// One simdgroup per (head, token): query heads first, then KV heads. Queries
// are rotated and scaled for attention; K and V are rotated and rounded to
// FP16 once.
kernel void rkv_append(
    device const float*     q     [[buffer(0)]],  // [n_tok][n_q][128], after RoPE
    device const float*     k     [[buffer(1)]],  // [n_tok][n_kv][128]
    device const float*     v     [[buffer(2)]],
    device float*           q_att [[buffer(3)]],  // [n_tok][n_q][128]
    device half4*           Kd    [[buffer(4)]],  // rows a.dst of this layer
    device half4*           Vd    [[buffer(5)]],
    constant RkvAppendArgs& a     [[buffer(6)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint head = tg.x, t = tg.y;
  if (head < a.n_q) {
    const size_t o = (size_t(t) * a.n_q + head) * 32 + lane;
    float4 x = ((device const float4*)q)[o];
    if (FC_ROTATE) x = rotate128(x, lane);
    ((device float4*)q_att)[o] = x * a.q_scale;
    return;
  }
  const uint h = head - a.n_q;
  const size_t s = (size_t(t) * a.n_kv + h) * 32 + lane;
  float4 kx = ((device const float4*)k)[s], vx = ((device const float4*)v)[s];
  if (FC_ROTATE) {
    kx = rotate128(kx, lane);
    vx = rotate128(vx, lane);
  }
  const size_t d = (size_t(h) * a.dst.stride + rkv_row(a.dst, a.pos0 + t)) * 32 + lane;
  Kd[d] = half4(kx);
  Vd[d] = half4(vx);
}

// Copies the K and V rows of positions [p0, p0 + count) between the hot ring
// and the prefill scratch. One simdgroup per (position, KV head).
kernel void rkv_copy_rows(
    device const half4*   Ks [[buffer(0)]],
    device const half4*   Vs [[buffer(1)]],
    device half4*         Kd [[buffer(2)]],
    device half4*         Vd [[buffer(3)]],
    constant RkvCopyArgs& a  [[buffer(4)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint p = a.p0 + tg.x, h = tg.y;
  const size_t s = (size_t(h) * a.src.stride + rkv_row(a.src, p)) * 32 + lane;
  const size_t d = (size_t(h) * a.dst.stride + rkv_row(a.dst, p)) * 32 + lane;
  Kd[d] = Ks[s];
  Vd[d] = Vs[s];
}

// Key centering (an addition to the spec, see README): the per-head mean of
// the stored (rotated) Keys over positions [p0, p1), summed in position
// order. One simdgroup per KV head.
kernel void rkv_mean(
    device const half4*   Ks [[buffer(0)]],
    device float4*        mu [[buffer(1)]],  // this layer: [n_kv][128]
    constant RkvMeanArgs& a  [[buffer(2)]],
    uint   h    [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  float4 acc = 0.0f;
  for (uint p = a.p0; p < a.p1; ++p) acc += float4(Ks[(size_t(h) * a.src.stride + rkv_row(a.src, p)) * 32 + lane]);
  mu[h * 32 + lane] = acc / float(max(a.p1 - a.p0, 1u));
}

// ---- Seal ------------------------------------------------------------------------

// Quantizes one vector, writes its codes and scale unless stats-only, and
// returns its error.
template <int B, bool L, bool KEY>
inline float seal_one(float4 x, device uchar* codes, device half* scale, ushort lane) {
  const RkvQ q = rkv_quantize<B, L, KEY>(x);
  if (!FC_STATS) {
    pack_codes<B>(codes, q.code, lane);
    if (lane == 0) *scale = half(q.scale);
  }
  return q.err;
}

inline float seal_quantize(bool key, float4 x, device uchar* codes, device half* scale, ushort lane) {
  if (key) {
    if (FC_KBITS == 3) return FC_KLLOYD ? seal_one<3, true, true>(x, codes, scale, lane)
                                        : seal_one<3, false, true>(x, codes, scale, lane);
    if (FC_KBITS == 4) return FC_KLLOYD ? seal_one<4, true, true>(x, codes, scale, lane)
                                        : seal_one<4, false, true>(x, codes, scale, lane);
    return seal_one<8, false, true>(x, codes, scale, lane);
  }
  if (FC_VBITS == 3) return FC_VLLOYD ? seal_one<3, true, false>(x, codes, scale, lane)
                                      : seal_one<3, false, false>(x, codes, scale, lane);
  if (FC_VBITS == 4) return FC_VLLOYD ? seal_one<4, true, false>(x, codes, scale, lane)
                                      : seal_one<4, false, false>(x, codes, scale, lane);
  return seal_one<8, false, false>(x, codes, scale, lane);
}

// One threadgroup seals one block (32 tokens) of one KV head and one stream:
// SEAL_SG simdgroups, each holding 32 / SEAL_SG tokens in registers.
//  1. Load each vector once, quantize, write codes and scale, add the error
//     (or Key norm) to the histogram, and put the rescue bit in threadgroup
//     memory.
//  2. After a barrier, one thread combines the bits into the block mask and
//     claims all its pool rows with one atomic add. Rows past the pool end
//     are dropped (their mask bits cleared, the quantized version kept) and
//     counted as overflow. It writes {mask, base} to the directory.
//  3. After a second barrier, each simdgroup copies its rescued vectors from
//     registers to slot base + popcount(mask & (bit - 1)).
// No thread returns before a barrier unless all do (FC_STATS).
kernel void rkv_seal(
    device const half4*   Ks     [[buffer(0)]],   // rows a.src of this layer
    device const half4*   Vs     [[buffer(1)]],
    device uchar*         kcodes [[buffer(2)]],   // this layer: [n_kv][T][16 * KBITS]
    device uchar*         vcodes [[buffer(3)]],   // this layer: [n_kv][T][16 * VBITS]
    device half*          kscale [[buffer(4)]],   // this layer: [n_kv][T]
    device half*          vscale [[buffer(5)]],
    device uint2*         kdir   [[buffer(6)]],   // this layer: [n_kv][T / 32] {mask, base}
    device uint2*         vdir   [[buffer(7)]],
    device half4*         pool   [[buffer(8)]],   // this layer, FP16 or INT8 rows (common.h)
    device RkvCounters*   cnt    [[buffer(9)]],   // this layer: {K, V}
    constant RkvTau*      tau    [[buffer(10)]],  // this layer: {K, V}
    constant RkvSealArgs& a      [[buffer(11)]],
    device const float4*  mu     [[buffer(12)]],  // this layer: [n_kv][128], mean of the stored Keys
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint blk = a.first / RKV_BLOCK + tg.x, h = tg.y, s = tg.z;
  const bool key = s == 0;
  const uint tps = RKV_BLOCK / SEAL_SG;
  threadgroup uint flags[RKV_BLOCK];
  threadgroup uint shared_mb[2];

  device const half4* src = key ? Ks : Vs;
  device uchar* codes = key ? kcodes : vcodes;
  device half* scales = key ? kscale : vscale;
  const uint cb = 16 * (key ? FC_KBITS : FC_VBITS);
  device atomic_uint* c = (device atomic_uint*)(cnt + s);
  const RkvTau tu = tau[s];
  const float4 m = (key && a.center != 0) ? mu[h * 32 + lane] : float4(0.0f);

  half4 raw[4];
  for (uint j = 0; j < tps; ++j) {
    const uint tl = sg * tps + j;
    const uint p = blk * RKV_BLOCK + tl;
    const size_t row = size_t(h) * a.src.stride + rkv_row(a.src, p);
    raw[j] = src[row * 32 + lane];
    const size_t at = size_t(h) * a.head_stride + p;
    const float err = seal_quantize(key, float4(raw[j]) - m, codes + at * cb, scales + at, lane);
    float metric = err;
    if (FC_TRIGGER == RKV_TRIG_NORM) {
      const float4 kr = key ? float4(raw[j]) : float4(Ks[row * 32 + lane]);
      metric = sqrt(simd_sum(dot(kr, kr)));
    }
    const bool sink = a.sinks != 0 && p < RKV_SINKS;
    if (a.count != 0 && !sink && lane == 0)
      atomic_fetch_add_explicit(c + 4 + rkv_hist_bin(metric, tu.hist_lo, tu.hist_bpo), 1u, memory_order_relaxed);
    bool r = sink;
    if (!sink) {
      if (FC_TRIGGER == RKV_TRIG_L2) r = metric > tu.tau;
      else if (FC_TRIGGER == RKV_TRIG_NORM) r = a.layer >= 2 && metric < tau[0].tau;
      else if (FC_TRIGGER == RKV_TRIG_RAND) r = rkv_hash(a.layer, h, p) < tau[0].rnd_thr;
    }
    if (lane == 0) flags[tl] = (r && a.pool != 0) ? 1u : 0u;
  }
  if (FC_STATS) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0) {
    uint mask = simd_or(flags[lane] << lane);
    if (lane == 0) {
      uint base = 0;
      const uint n = popcount(mask);
      if (n > 0) {
        base = atomic_fetch_add_explicit(c + 0, n, memory_order_relaxed);
        if (base + n > a.slots) {
          // Keep the lowest rows that still fit, as ref::seal_block does.
          const uint keep = a.slots > base ? a.slots - base : 0u;
          uint rest = mask, kept = 0;
          for (uint i = 0; i < keep; ++i) {
            const uint low = rest & (~rest + 1u);
            kept |= low;
            rest ^= low;
          }
          atomic_fetch_add_explicit(c + 1, n - keep, memory_order_relaxed);
          mask = kept;
        }
        atomic_fetch_add_explicit(c + 2, popcount(mask), memory_order_relaxed);
      }
      atomic_fetch_add_explicit(c + 3, uint(RKV_BLOCK), memory_order_relaxed);
      (key ? kdir : vdir)[size_t(h) * (a.head_stride / RKV_BLOCK) + blk] = uint2(mask, base);
      shared_mb[0] = mask;
      shared_mb[1] = base;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint mask = shared_mb[0], base = shared_mb[1];
  if (FC_POOL8) {
    device char4* rows = (device char4*)pool + size_t(s) * a.slots * 32;
    device half* scales = (device half*)((device char*)pool + size_t(2) * a.slots * RKV_D) + size_t(s) * a.slots;
    for (uint j = 0; j < tps; ++j) {
      const uint bit = 1u << (sg * tps + j);
      if (!(mask & bit)) continue;  // uniform: the whole simdgroup holds token j
      const uint slot = base + popcount(mask & (bit - 1u));
      const float4 x = float4(raw[j]);
      const float4 ax = abs(x);
      const half hs = half(simd_max(max(max(ax.x, ax.y), max(ax.z, ax.w))) / 127.0f);
      const float sc = float(hs);
      rows[size_t(slot) * 32 + lane] = char4(sc > 0.0f ? clamp(rint(x / sc), -127.0f, 127.0f) : float4(0.0f));
      if (lane == 0) scales[slot] = hs;
    }
    return;
  }
  device half4* rows = pool + size_t(s) * a.slots * 32;
  for (uint j = 0; j < tps; ++j) {
    const uint bit = 1u << (sg * tps + j);
    if (mask & bit) rows[size_t(base + popcount(mask & (bit - 1u))) * 32 + lane] = raw[j];
  }
}
