// Phase-4 probe: fake quantization of the FP16 cache. Each sealed token is
// quantized and immediately reconstructed in place, unless the rescue policy
// keeps it, so the model sees exactly the values RescueKV would give it
// without the packed format. The rescue decision, histogram and pool
// accounting follow the seal step of the real cache.
#include "common.h"

constant bool FC_ROTATE  [[function_constant(RKV_FC_ROTATE)]];
constant uint FC_KBITS   [[function_constant(RKV_FC_KBITS)]];   // 3, 4, 8, or 16 (left in FP16)
constant uint FC_VBITS   [[function_constant(RKV_FC_VBITS)]];
constant bool FC_KLLOYD  [[function_constant(RKV_FC_KLLOYD)]];
constant bool FC_VLLOYD  [[function_constant(RKV_FC_VLLOYD)]];
constant uint FC_TRIGGER [[function_constant(RKV_FC_TRIGGER)]];

template <bool KEY>
inline RkvQ fq_quantize(float4 x, uint bits, bool lloyd) {
  if (bits == 3) return lloyd ? rkv_quantize<3, true, KEY>(x) : rkv_quantize<3, false, KEY>(x);
  if (bits == 4) return lloyd ? rkv_quantize<4, true, KEY>(x) : rkv_quantize<4, false, KEY>(x);
  return rkv_quantize<8, false, KEY>(x);
}

// Counter words of RkvCounters: next, overflow, rescued, sealed, hist[64].
inline bool fq_claim(device atomic_uint* c, uint slots) {
  const uint slot = atomic_fetch_add_explicit(c + 0, 1u, memory_order_relaxed);
  if (slot >= slots) {
    atomic_fetch_add_explicit(c + 1, 1u, memory_order_relaxed);
    return false;
  }
  atomic_fetch_add_explicit(c + 2, 1u, memory_order_relaxed);
  return true;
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
  for (uint t = a.first; t < a.first + a.count; ++t) acc += float4(src[t * 32 + lane]);
  mu[(s * ntg.x + h) * 32 + lane] = acc / float(max(a.count, 1u));
}

// One simdgroup per (token, KV head); both streams.
kernel void fq_seal(
    device half4*           K    [[buffer(0)]],  // this layer: [n_kv][head_stride][128]
    device half4*           V    [[buffer(1)]],
    device RkvCounters*     cnt  [[buffer(2)]],  // this layer: {K, V}
    constant RkvTau*        tau  [[buffer(3)]],  // this layer: {K, V}
    constant FakeQuantArgs& a    [[buffer(4)]],
    device const float4*    mu   [[buffer(5)]],  // this layer: [2][n_kv][128]
    uint2  tg   [[threadgroup_position_in_grid]],
    uint2  ntg  [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint t = a.first + tg.x, h = tg.y;
  const size_t i = (size_t(h) * a.head_stride + t) * 32 + lane;
  const float4 rk_raw = float4(K[i]);
  const float4 mk = (a.center & 1u) ? mu[h * 32 + lane] : float4(0.0f);
  const float4 mvv = (a.center & 2u) ? mu[(ntg.y + h) * 32 + lane] : float4(0.0f);
  float4 xk = rk_raw - mk, xv = float4(V[i]) - mvv;
  if (FC_ROTATE) {
    xk = rotate128(xk, lane);
    xv = rotate128(xv, lane);
  }
  const bool qk = FC_KBITS != 16, qv = FC_VBITS != 16;
  const RkvQ k = fq_quantize<true>(xk, FC_KBITS, FC_KLLOYD);
  const RkvQ v = fq_quantize<false>(xv, FC_VBITS, FC_VLLOYD);
  const float knorm = sqrt(simd_sum(dot(rk_raw, rk_raw)));
  const bool norm_rule = FC_TRIGGER == RKV_TRIG_NORM;
  const float metric_k = norm_rule ? knorm : k.err, metric_v = norm_rule ? knorm : v.err;
  const bool sink = a.sinks != 0 && t < RKV_SINKS;
  device atomic_uint* ck = (device atomic_uint*)(cnt + 0);
  device atomic_uint* cv = (device atomic_uint*)(cnt + 1);

  if (a.count != 0 && !sink && lane == 0) {
    if (qk) atomic_fetch_add_explicit(ck + 4 + rkv_hist_bin(metric_k, tau[0].hist_lo, tau[0].hist_bpo), 1u, memory_order_relaxed);
    if (qv) atomic_fetch_add_explicit(cv + 4 + rkv_hist_bin(metric_v, tau[1].hist_lo, tau[1].hist_bpo), 1u, memory_order_relaxed);
  }
  if (a.write == 0) return;

  bool rk = false, rv = false;
  if (sink) {
    rk = true;
    rv = true;
  } else if (FC_TRIGGER == RKV_TRIG_L2) {
    rk = k.err > tau[0].tau;
    rv = v.err > tau[1].tau;
  } else if (FC_TRIGGER == RKV_TRIG_NORM) {
    rk = rv = a.layer >= 2 && knorm < tau[0].tau;
  } else if (FC_TRIGGER == RKV_TRIG_RAND) {
    rk = rv = rkv_hash(a.layer, h, t) < tau[0].rnd_thr;
  }
  rk = rk && qk;
  rv = rv && qv;
  uint ok = 0;
  if (lane == 0) {
    if (rk) ok |= fq_claim(ck, a.slots) ? 1u : 0u;
    if (rv) ok |= fq_claim(cv, a.slots) ? 2u : 0u;
    if (qk) atomic_fetch_add_explicit(ck + 3, 1u, memory_order_relaxed);
    if (qv) atomic_fetch_add_explicit(cv + 3, 1u, memory_order_relaxed);
  }
  ok = simd_broadcast(ok, ushort(0));
  rk = (ok & 1u) != 0;
  rv = (ok & 2u) != 0;
  if (qk && !rk) {
    float4 r = k.c * k.scale;
    if (FC_ROTATE) r = unrotate128(r, lane);
    K[i] = half4(r + mk);
  }
  if (qv && !rv) {
    float4 r = v.c * v.scale;
    if (FC_ROTATE) r = unrotate128(r, lane);
    V[i] = half4(r + mvv);
  }
}
