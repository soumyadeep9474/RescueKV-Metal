// Prefill attention on the matrix units (MetalPerformancePrimitives tensor ops),
// shared by the FP16 and RescueKV caches, which differ only in the tile loader.
//
// A simdgroup owns PF_MQ = 16 query rows: 16 / G positions times the G query
// heads of one KV head (row r = position r / G, head r % G). If G does not
// divide 16, the last rows hold no query (Qwen3-14B: G = 5, one row of zeros
// whose result nobody reads). For each tile of
// PF_NK keys it computes S = Q K^T into a cooperative tensor, folds the tile
// into an online softmax (running max m, sum l), writes P = exp(S - m) as half
// to threadgroup memory and accumulates O += P V in a second cooperative
// tensor. O is rescaled only when a row's max grew. A threadgroup has SG
// simdgroups, consecutive in position, all on the same KV head, and shares
// each tile among them.
//
// Loading the tiles limits the speed, not the matrix units: with one load at a
// time per thread, the FP16 kernel spent 18 of its 41 ms per layer waiting for
// memory (32K keys, 512 tokens). So the loaders fetch everything a thread
// needs for a tile before they use any of it.
//
// Q and P enter the matrix units as half, as in any FP16 attention kernel;
// S, the softmax and O are float.
//
// Masked scores are -inf and m starts at -FLT_MAX, so a row that sees no key
// of a tile (or of a whole key partition) gets P = 0 and an empty partial.
//
// Cooperative tensors distribute their elements among lanes in an
// implementation-defined way. The generic path finds each element's row with
// get_multidimensional_index and map_iterator, which costs as much as the two
// matrix products. The fast path (FC_PF_FAST) uses the layout measured on
// this GPU instead: lane l holds rows r0 and r0 + 8 and columns c0..c0+3 of
// every 16-column block, element i in block i / 8, row r0 + 8 * ((i / 4) % 2),
// column c0 + i % 4. The host checks this layout once with
// prefill_layout_probe and uses the fast path only if it matches.
#ifndef RESCUEKV_MPP_ATTN_H
#define RESCUEKV_MPP_ATTN_H

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define PF_MQ RKV_PF_MQ
#define PF_NK RKV_PF_NK

namespace pf {

using namespace mpp::tensor_ops;

using TgTensor = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;

constexpr constant auto kScoreDesc =
    matmul2d_descriptor(PF_MQ, PF_NK, 128, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr constant auto kValueDesc =
    matmul2d_descriptor(PF_MQ, 128, PF_NK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
using ScoreOp = matmul2d<kScoreDesc, metal::execution_simdgroup>;
using ValueOp = matmul2d<kValueDesc, metal::execution_simdgroup>;

// Whether row r of a simdgroup, which is token t, holds a query.
inline bool has_query(constant PrefillArgs& a, uint r, uint t, uint G) { return r < PF_MQ / G * G && t < a.n_tok; }

// Query head g (counted from a.q0) of token t: its row of the output, and the
// first float of its partial of key partition z.
inline size_t out_row(constant PrefillArgs& a, uint t, uint g) { return size_t(t) * a.n_q + a.q0 + g; }
inline size_t part_row(constant PrefillArgs& a, uint t, uint g, uint z) {
  return ((size_t(t) * a.launch_q + g) * a.n_parts + z) * RKV_PART;
}

// Stages the simdgroup's 16 query rows as half: [16][128].
inline void stage_q(device const float* q, threadgroup half* Qs, constant PrefillArgs& a, uint t0, uint h, uint G,
                    ushort lane) {
  for (uint i = lane; i < PF_MQ * 32; i += 32) {
    const uint r = i / 32, c = i % 32, t = t0 + r / G;
    const float4 v = has_query(a, r, t, G) ? ((device const float4*)(q + out_row(a, t, h * G + r % G) * 128))[c] : float4(0.0f);
    ((threadgroup half4*)(Qs + r * 128))[c] = half4(v);
  }
}

// Folds one tile of scores into (m, l, O) and writes P to Ps [16][PF_NK].
// Row r is position qpos0 + r / G; column c is key k0 + c; keys >= kend and
// keys after the row's position are masked.
template <class ST, class RT, class OT, class Noise>
inline void softmax_tile(thread ST& S, thread RT& m, thread RT& l, thread RT& corr, thread RT& red, thread OT& O,
                         uint k0, uint kend, uint qpos0, uint G, threadgroup half* Ps, bool noisy, thread const float* qn, Noise noise) {
  if (noisy) {
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
      if (!S.is_valid_element(i)) continue;
      const auto idx = S.get_multidimensional_index(i);
      const uint k = k0 + uint(idx[0]);
      S[i] -= qn[uint(idx[1])] * noise(k & ~3u)[k & 3u];
    }
  }
  if (k0 + PF_NK > kend || k0 + PF_NK > qpos0 + 1) {
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
      if (!S.is_valid_element(i)) continue;
      const auto idx = S.get_multidimensional_index(i);
      const uint k = k0 + uint(idx[0]);
      if (k >= kend || k > qpos0 + uint(idx[1]) / G) S[i] = -INFINITY;
    }
  }
  reduce_rows(S, red, reduction_operation::max, -INFINITY);
  bool moved = false;
  for (uint16_t i = 0; i < m.get_capacity(); ++i) {
    if (!m.is_valid_element(i)) continue;
    const float mn = max(m[i], red[i]);
    moved |= mn > m[i];
    corr[i] = fast::exp(m[i] - mn);
    m[i] = mn;
  }
  for (auto it = S.begin(); it != S.end(); it++) {
    if (!it.is_valid_element()) continue;
    *it = fast::exp(*it - *m.map_iterator(it));
  }
  reduce_rows(S, red, reduction_operation::sum, 0.0f);
  for (uint16_t i = 0; i < l.get_capacity(); ++i)
    if (l.is_valid_element(i)) l[i] = l[i] * corr[i] + red[i];
  if (simd_any(moved)) {
    for (auto it = O.begin(); it != O.end(); it++) {
      if (!it.is_valid_element()) continue;
      *it *= *corr.map_iterator(it);
    }
  }
  for (uint16_t i = 0; i < S.get_capacity(); ++i) {
    if (!S.is_valid_element(i)) continue;
    const auto idx = S.get_multidimensional_index(i);
    Ps[idx[1] * PF_NK + idx[0]] = half(S[i]);
  }
}

inline uint lane_row(ushort lane) { return ((lane >> 1) & 3) | (((lane >> 4) & 1) << 2); }
inline uint lane_col(ushort lane) { return 4 * ((lane & 1) | (((lane >> 3) & 1) << 1)); }

// softmax_tile for the measured layout. m, l: (row r0, row r0 + 8) of this lane;
// the four lanes l, l^1, l^8, l^9 share those rows.
template <class ST, class OT, class Noise>
inline void softmax_tile_fast(thread ST& S, thread float2& m, thread float2& l, thread OT& O, uint k0, uint kend,
                              uint qpos0, uint G, threadgroup half* Ps, ushort lane, bool noisy, thread const float* qn, Noise noise) {
  const uint r0 = lane_row(lane), c0 = lane_col(lane);
  if (noisy) {
    const float2 q = float2(qn[r0], qn[r0 + 8]);
#pragma clang loop unroll(full)
    for (uint16_t u = 0; u < PF_NK / 16; ++u) {
      const float4 v = noise(k0 + 16 * u + c0);
#pragma clang loop unroll(full)
      for (uint16_t j = 0; j < 4; ++j) {
        S[8 * u + j] -= q.x * v[j];
        S[8 * u + 4 + j] -= q.y * v[j];
      }
    }
  }
  if (k0 + PF_NK > kend || k0 + PF_NK > qpos0 + 1) {
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < PF_NK / 2; ++i) {
      const uint k = k0 + 16 * (i / 8) + c0 + i % 4, row = r0 + 8 * ((i / 4) % 2);
      if (k >= kend || k > qpos0 + row / G) S[i] = -INFINITY;
    }
  }
  float2 mx = float2(-INFINITY);
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < PF_NK / 2; ++i) {
    if ((i / 4) % 2 == 0) mx.x = max(mx.x, S[i]);
    else mx.y = max(mx.y, S[i]);
  }
  mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
  mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
  const float2 mn = max(m, mx);
  const float2 corr = fast::exp(m - mn);
  const bool moved = any(mn > m);
  m = mn;
  float2 sum = 0.0f;
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < PF_NK / 2; ++i) {
    const bool hi = (i / 4) % 2;
    const float p = fast::exp(S[i] - (hi ? m.y : m.x));
    S[i] = p;
    if (hi) sum.y += p;
    else sum.x += p;
  }
  sum += simd_shuffle_xor(sum, ushort(1));
  sum += simd_shuffle_xor(sum, ushort(8));
  l = l * corr + sum;
  if (simd_any(moved)) {
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 64; ++i) O[i] *= ((i / 4) % 2) ? corr.y : corr.x;
  }
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < PF_NK / 2; i += 4) {
    threadgroup half4* dst = (threadgroup half4*)(Ps + (r0 + 8 * ((i / 4) % 2)) * PF_NK + 16 * (i / 8) + c0);
    *dst = half4(S[i], S[i + 1], S[i + 2], S[i + 3]);
  }
}

// write_rows for the measured layout.
template <class OT>
inline void write_rows_fast(float2 m, float2 l, thread OT& O, device float* out, device float* part,
                            constant PrefillArgs& a, uint z, uint t0, uint h, uint G, ushort lane) {
  const uint r0 = lane_row(lane), c0 = lane_col(lane);
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < 64; i += 4) {
    const bool hi = (i / 4) % 2;
    const uint row = r0 + 8 * hi, t = t0 + row / G;
    if (!has_query(a, row, t, G)) continue;
    const float4 o = float4(O[i], O[i + 1], O[i + 2], O[i + 3]);
    const uint col = 16 * (i / 8) + c0;
    if (a.n_parts == 1) *(device float4*)(out + out_row(a, t, h * G + row % G) * 128 + col) = o / (hi ? l.y : l.x);
    else *(device float4*)(part + part_row(a, t, h * G + row % G, z) + 4 + col) = o;
  }
  if (a.n_parts == 1 || (lane & 9) != 0) return;
  for (uint hi = 0; hi < 2; ++hi) {
    const uint row = r0 + 8 * hi, t = t0 + row / G;
    if (!has_query(a, row, t, G)) continue;
    device float* p = part + part_row(a, t, h * G + row % G, z);
    p[0] = hi ? m.y : m.x;
    p[1] = hi ? l.y : l.x;
  }
}

// Writes the simdgroup's rows: normalized to out [n_tok][n_q][128] when there
// is one key partition, else unnormalized to the partial of partition z:
// {m, l, -, -, O[128]} at part_row().
template <class RT, class OT>
inline void write_rows(thread RT& m, thread RT& l, thread OT& O, device float* out, device float* part,
                       constant PrefillArgs& a, uint z, uint t0, uint h, uint G) {
  for (auto it = O.begin(); it != O.end(); it++) {
    if (!it.is_valid_element()) continue;
    const auto idx = it.get_multidimensional_index();
    const uint r = uint(idx[1]), t = t0 + r / G;
    if (!has_query(a, r, t, G)) continue;
    if (a.n_parts == 1) out[out_row(a, t, h * G + r % G) * 128 + idx[0]] = *it / *l.map_iterator(it);
    else part[part_row(a, t, h * G + r % G, z) + 4 + idx[0]] = *it;
  }
  if (a.n_parts == 1) return;
  for (uint16_t i = 0; i < m.get_capacity(); ++i) {
    if (!m.is_valid_element(i)) continue;
    const uint r = uint(m.get_multidimensional_index(i)[0]), t = t0 + r / G;
    if (!has_query(a, r, t, G)) continue;
    device float* p = part + part_row(a, t, h * G + r % G, z);
    p[0] = m[i];
    p[1] = l[i];
  }
}

// Copies N consecutive rows with NT threads. Rows from `valid` on hold no key:
// they are not read, and the tile gets zeros. tid: 0 .. NT - 1, all of them.
template <uint N, uint NT>
inline void copy_rows(device const half4* rows, threadgroup half* tile, uint valid, uint tid) {
  constexpr uint nt = NT, per = N * 32 / NT;
  half4 x[per];
  if (valid >= N) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < per; ++i) x[i] = rows[tid + i * nt];
  } else {
#pragma clang loop unroll(full)
    for (uint i = 0; i < per; ++i) x[i] = (tid + i * nt) / 32 < valid ? rows[tid + i * nt] : half4(0.0h);
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < per; ++i) ((threadgroup half4*)tile)[tid + i * nt] = x[i];
}

// The whole prefill attention of one threadgroup. Its SG simdgroups share
// tiles of PF_NK keys, loaded through one threadgroup buffer (the K tile,
// then the V tile); Q is moved to registers, so it is staged in that buffer
// too. load_k(tile, k0, ke) and load_v(tile, k0, ke) are called by every
// thread and fill the tile with rows k0 .. k0 + PF_NK - 1 of KV head tg.y,
// zeros from row ke on. Threadgroup memory: tile [PF_NK][128], then
// P [SG][16][PF_NK]. Grid (ceil(n_tok / (SG * 16 / G)), KV heads, key
// partitions); tg.y counts from the first KV head of the launch.
// noisy: noise(k) gives half the variance of the elements of the errors of
// keys k .. k + 3, k a multiple of 4, whose effect on the scores is taken out.
template <uint SG, class LoadK, class LoadV, class Noise>
inline void prefill(device const float* q, device float* out, device float* part, constant PrefillArgs& a,
                    threadgroup half* smem, uint3 tg, ushort sg, ushort lane, uint G, bool fast, LoadK load_k, LoadV load_v,
                    bool noisy, Noise noise) {
  const uint pps = PF_MQ / G;
  const uint h = tg.y, z = tg.z;
  const uint tg0 = tg.x * SG * pps, t0 = tg0 + sg * pps;
  threadgroup half* tile = smem;
  threadgroup half* Ps = smem + PF_NK * 128 + sg * PF_MQ * PF_NK;
  threadgroup half* Qs = smem + sg * PF_MQ * 128;
  stage_q(q, Qs, a, t0, h, G, lane);
  simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  float qn[PF_MQ];  // squared lengths of the queries
  if (noisy) {
#pragma clang loop unroll(full)
    for (uint r = 0; r < PF_MQ; ++r) {
      const float4 v = float4(((threadgroup const half4*)(Qs + r * 128))[lane]);
      qn[r] = simd_sum(dot(v, v));
    }
  }

  TgTensor tQ(Qs, metal::dextents<int32_t, 2>(128, PF_MQ));
  TgTensor tT(tile, metal::dextents<int32_t, 2>(128, PF_NK));
  TgTensor tP(Ps, metal::dextents<int32_t, 2>(PF_NK, PF_MQ));
  ScoreOp op1;
  ValueOp op2;
  auto Qc = op1.get_left_input_cooperative_tensor<half, half, float>();
  Qc.load(tQ);
  using QT = metal::remove_addrspace_t<decltype(Qc)>;
  auto O = op2.get_destination_cooperative_tensor<TgTensor, TgTensor, float>();
  for (uint16_t i = 0; i < O.get_capacity(); ++i)
    if (O.is_valid_element(i)) O[i] = 0.0f;
  auto m = op1.get_row_reduction_destination_cooperative_tensor<QT, TgTensor, float>();
  auto l = op1.get_row_reduction_destination_cooperative_tensor<QT, TgTensor, float>();
  auto corr = op1.get_row_reduction_destination_cooperative_tensor<QT, TgTensor, float>();
  auto red = op1.get_row_reduction_destination_cooperative_tensor<QT, TgTensor, float>();
  for (uint16_t i = 0; i < m.get_capacity(); ++i)
    if (m.is_valid_element(i)) {
      m[i] = -FLT_MAX;
      l[i] = 0.0f;
    }
  float2 fm = float2(-FLT_MAX), fl = float2(0.0f);  // the fast path's m and l

  const uint kend = a.pos0 + min(tg0 + SG * pps, a.n_tok);  // keys the threadgroup can see
  const uint kb = z * a.part_keys, ke = min(kb + a.part_keys, kend);
  for (uint k0 = kb; k0 < ke; k0 += PF_NK) {
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    load_k(tile, k0, ke);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    auto S = op1.get_destination_cooperative_tensor<QT, TgTensor, float>();
    op1.run(Qc, tT, S);
    if (fast) softmax_tile_fast(S, fm, fl, O, k0, ke, a.pos0 + t0, G, Ps, lane, noisy, qn, noise);
    else softmax_tile(S, m, l, corr, red, O, k0, ke, a.pos0 + t0, G, Ps, noisy, qn, noise);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    load_v(tile, k0, ke);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    op2.run(tP, tT, O);
  }
  if (fast) write_rows_fast(fm, fl, O, out, part, a, z, t0, h, G, lane);
  else write_rows(m, l, O, out, part, a, z, t0, h, G);
}

// Writes the element coordinates of a score tensor S and an output tensor O on
// every lane, for the host to compare with the measured layout: per lane 512
// ints, [0] = S capacity, [1] = O capacity, then (column, row, valid) triples
// of S from [2] and of O from [200].
template <class ST, class OT>
inline void write_layout(thread ST& S, thread OT& O, device int* o, ushort lane) {
  device int* p = o + lane * 512;
  p[0] = S.get_capacity();
  p[1] = O.get_capacity();
  for (uint16_t i = 0; i < min(uint(S.get_capacity()), 64u); ++i) {
    const auto x = S.get_multidimensional_index(i);
    p[2 + 3 * i] = x[0];
    p[3 + 3 * i] = x[1];
    p[4 + 3 * i] = S.is_valid_element(i);
  }
  for (uint16_t i = 0; i < min(uint(O.get_capacity()), 100u); ++i) {
    const auto x = O.get_multidimensional_index(i);
    p[200 + 3 * i] = x[0];
    p[201 + 3 * i] = x[1];
    p[202 + 3 * i] = O.is_valid_element(i);
  }
}
// Of the tensors of prefill().
inline void layout_probe(device int* o, ushort lane) {
  ScoreOp op1;
  ValueOp op2;
  using QT = metal::remove_addrspace_t<decltype(op1.get_left_input_cooperative_tensor<half, half, float>())>;
  auto S = op1.get_destination_cooperative_tensor<QT, TgTensor, float>();
  auto O = op2.get_destination_cooperative_tensor<TgTensor, TgTensor, float>();
  write_layout(S, O, o, lane);
}

}  // namespace pf

#endif  // RESCUEKV_MPP_ATTN_H
