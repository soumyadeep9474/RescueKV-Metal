// FP16 baseline attention: the same map and merge structure as the RescueKV
// kernels, with plain FP16 K and V ([H][T][128] per layer, not rotated).
#include "common.h"
#include "mpp_attn.h"

constant uint FC_G [[function_constant(RKV_FC_G)]];
constant bool FC_PF_FAST [[function_constant(RKV_FC_PF_FAST)]];

// One simdgroup per (partial, KV head). Lane l holds elements 4l..4l+3. Every
// query head of the group is scored against each K/V load.
kernel void fp16_attn_map(
    device const float*   q    [[buffer(0)]],  // [Hq][128], scaled by 1/sqrt(128)
    device const half4*   K    [[buffer(1)]],
    device const half4*   V    [[buffer(2)]],
    device float*         part [[buffer(3)]],  // [Hq][parts_total][RKV_PART]
    constant RkvAttnArgs& a    [[buffer(4)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint p = tg.x, h = tg.y;
  const uint t0 = p * a.part_tokens;
  const uint t1 = min(t0 + a.part_tokens, a.n_tokens);

  float4 qv[8], o[8];
  float mx[8], sum[8];
  for (uint g = 0; g < FC_G; ++g) {
    qv[g] = ((device const float4*)(q + (h * FC_G + g) * RKV_D))[lane];
    o[g] = 0.0f;
    mx[g] = -FLT_MAX;
    sum[g] = 0.0f;
  }
  device const half4* kh = K + size_t(h) * a.head_stride * 32;
  device const half4* vh = V + size_t(h) * a.head_stride * 32;
  for (uint t = t0; t < t1; ++t) {
    const float4 k = float4(kh[t * 32 + lane]);
    const float4 v = float4(vh[t * 32 + lane]);
    for (uint g = 0; g < FC_G; ++g) {
      const float s = simd_sum(dot(qv[g], k));
      const float m = max(mx[g], s), f = fast::exp(mx[g] - m), e = fast::exp(s - m);
      mx[g] = m;
      sum[g] = sum[g] * f + e;
      o[g] = o[g] * f + e * v;
    }
  }
  for (uint g = 0; g < FC_G; ++g) {
    device float* dst = part + ((h * FC_G + g) * a.parts_total + p) * RKV_PART;
    if (lane == 0) { dst[0] = mx[g]; dst[1] = sum[g]; }
    ((device float4*)(dst + 4))[lane] = o[g];
  }
}

// ---- Prefill: a chunk of queries against the cache, causal -----------------------------
// pf::prefill (mpp_attn.h) with tiles copied from the cache.
kernel void fp16_attn_prefill(
    device const float*   q    [[buffer(0)]],  // [n_tok][n_q][128], scaled by 1/sqrt(128)
    device const half4*   K    [[buffer(1)]],  // this layer: [H][head_stride][128]
    device const half4*   V    [[buffer(2)]],
    device float*         out  [[buffer(3)]],  // [n_tok][n_q][128]
    device float*         part [[buffer(4)]],  // partials when n_parts > 1
    constant PrefillArgs& a    [[buffer(5)]],
    threadgroup half*     smem [[threadgroup(0)]],
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  device const half4* Kh = K + size_t(tg.y) * a.head_stride * 32;
  device const half4* Vh = V + size_t(tg.y) * a.head_stride * 32;
  pf::prefill<RKV_PF_SG>(
      q, out, part, a, smem, tg, sg, lane, FC_G, FC_PF_FAST,
      [&](threadgroup half* tile, uint k0, uint ke) {
        pf::copy_rows<PF_NK, RKV_PF_SG * 32>(Kh + size_t(k0) * 32, tile, ke - k0, tid);
      },
      [&](threadgroup half* tile, uint k0, uint ke) {
        pf::copy_rows<PF_NK, RKV_PF_SG * 32>(Vh + size_t(k0) * 32, tile, ke - k0, tid);
      },
      false, [](uint) { return float4(0.0f); });
}

// One simdgroup: the cooperative tensor layout (pf::layout_probe).
kernel void prefill_layout_probe(device int* o [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
  pf::layout_probe(o, lane);
}

// Combines the key partitions of every (query, head) row of a launch: one
// simdgroup per row.
kernel void prefill_merge(
    device const float*   part [[buffer(0)]],
    device float*         out  [[buffer(1)]],  // [n_tok][n_q][128]
    constant PrefillArgs& a    [[buffer(2)]],
    uint   row  [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const float4 r = rkv_merge_few(part + size_t(row) * a.n_parts * RKV_PART, a.n_parts, lane);
  ((device float4*)(out + pf::out_row(a, row / a.launch_q, row % a.launch_q) * RKV_D))[lane] = r;
}

// One threadgroup of four simdgroups per query head.
kernel void fp16_attn_merge(
    device const float*   part [[buffer(0)]],
    device float*         out  [[buffer(1)]],  // [Hq][128]
    constant RkvAttnArgs& a    [[buffer(2)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup float4 sums[128];
  threadgroup float tops[4];
  const float4 r = rkv_merge_many(part + size_t(qh) * a.parts_total * RKV_PART, a.parts_total, sums, tops, sg, lane);
  if (sg == 0) ((device float4*)(out + size_t(qh) * RKV_D))[lane] = r;
}
