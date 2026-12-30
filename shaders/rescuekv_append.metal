// RescueKV append and seal.
//
// New K and V vectors are rotated and written in FP16 to the hot window (a
// 64-row ring per layer) or, during prefill, to one scratch buffer shared by
// all layers. Every 32 tokens a block is sealed: rkv_seal quantizes it and
// measures each vector's error, rkv_assign gives pool rows to the vectors that
// trip the trigger, and rkv_rescue copies those to the pool. The pool rows and
// the hot window hold rotated, uncentered vectors.
#include "common.h"
#include "int8_attn.h"

constant bool FC_ROTATE   [[function_constant(RKV_FC_ROTATE)]];
constant uint FC_KBITS    [[function_constant(RKV_FC_KBITS)]];    // 2, 3, 4 or 8
constant uint FC_VBITS    [[function_constant(RKV_FC_VBITS)]];
constant bool FC_KLLOYD   [[function_constant(RKV_FC_KLLOYD)]];
constant bool FC_VLLOYD   [[function_constant(RKV_FC_VLLOYD)]];
constant bool FC_STATS    [[function_constant(RKV_FC_STATS)]];    // seal only fills the histogram
constant uint FC_TRIGGER  [[function_constant(RKV_FC_TRIGGER)]];
constant bool FC_POOL8_   [[function_constant(RKV_FC_POOL8)]];    // INT8 pool rows
constant bool FC_POOL8 = is_function_constant_defined(FC_POOL8_) ? FC_POOL8_ : false;
constant bool FC_QUERY8_  [[function_constant(RKV_FC_QUERY8)]];   // decode with rkv_attn_int8
constant bool FC_QUERY8 = is_function_constant_defined(FC_QUERY8_) ? FC_QUERY8_ : false;
constant uint FC_KMORE_   [[function_constant(RKV_FC_KMORE)]];    // further bits, src/planes.h
constant uint FC_VMORE_   [[function_constant(RKV_FC_VMORE)]];
constant uint FC_KMORE = is_function_constant_defined(FC_KMORE_) ? FC_KMORE_ : 0u;
constant uint FC_VMORE = is_function_constant_defined(FC_VMORE_) ? FC_VMORE_ : 0u;
constant bool FC_PLANES = FC_KMORE + FC_VMORE != 0u;
constant bool FC_VUNB_    [[function_constant(RKV_FC_VUNB)]];     // the unbiased scale for Values too
constant bool FC_VUNB = is_function_constant_defined(FC_VUNB_) ? FC_VUNB_ : false;
constant bool FC_BAL_     [[function_constant(RKV_FC_BAL)]];      // balanced Keys (src/key_balance.h)
constant bool FC_BAL = is_function_constant_defined(FC_BAL_) ? FC_BAL_ : false;

// One simdgroup per (head, token): query heads first, then KV heads. Queries
// are rotated and scaled for attention; K and V are rotated and rounded to
// FP16 once. Balanced: before the rotation, the elements of a Key are
// multiplied by the factors of its head and those of a query divided by them,
// which leaves their product as it is.
kernel void rkv_append(
    device const float*     q     [[buffer(0)]],  // [n_tok][n_q][128], after RoPE
    device const float*     k     [[buffer(1)]],  // [n_tok][n_kv][128]
    device const float*     v     [[buffer(2)]],
    device float*           q_att [[buffer(3)]],  // [n_tok][n_q][128]
    device half4*           Kd    [[buffer(4)]],  // rows a.dst of this layer
    device half4*           Vd    [[buffer(5)]],
    constant RkvAppendArgs& a     [[buffer(6)]],
    device const float4*    mu    [[buffer(7), function_constant(FC_QUERY8)]],  // this layer: [n_kv][128]
    device char*            rows8 [[buffer(8), function_constant(FC_QUERY8)]],  // of rkv_attn_int8, for one token
    device RkvQuery8*       info8 [[buffer(9), function_constant(FC_QUERY8)]],
    device const float4*    bal   [[buffer(10), function_constant(FC_BAL)]],    // this layer: [n_kv][128]
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint head = tg.x, t = tg.y, G = a.n_q / a.n_kv;
  if (head < a.n_q) {
    const size_t o = (size_t(t) * a.n_q + head) * 32 + lane;
    float4 x = ((device const float4*)q)[o];
    if (FC_BAL) x /= bal[head / G * 32 + lane];
    if (FC_ROTATE) x = rotate128(x, lane);
    x *= a.q_scale;
    ((device float4*)q_att)[o] = x;
    if (FC_QUERY8) rkv_write_query8(x, a.center != 0 ? mu[head / G * 32 + lane] : float4(0.0f), head, G, rows8, info8, lane);
    return;
  }
  const uint h = head - a.n_q;
  const size_t s = (size_t(t) * a.n_kv + h) * 32 + lane;
  float4 kx = ((device const float4*)k)[s], vx = ((device const float4*)v)[s];
  if (FC_BAL) kx *= bal[h * 32 + lane];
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
// order. Keys that hold a NaN or an infinity are left out. One simdgroup per
// KV head.
kernel void rkv_mean(
    device const half4*   Ks [[buffer(0)]],
    device float4*        mu [[buffer(1)]],  // this layer: [n_kv][128]
    constant RkvMeanArgs& a  [[buffer(2)]],
    uint   h    [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  float4 acc = 0.0f;
  uint n = 0;
  for (uint p = a.p0; p < a.p1; ++p) {
    const float4 x = float4(Ks[(size_t(h) * a.src.stride + rkv_row(a.src, p)) * 32 + lane]);
    if (!simd_all(all(isfinite(x)))) continue;
    acc += x;
    ++n;
  }
  mu[h * 32 + lane] = acc / float(max(n, 1u));
}

// ---- A Key mean that turns with RoPE (src/rope_mean.h) ----------------------------

// Pairs of a lane: lanes l and l + 16 hold the two elements of pairs 4 l .. 4 l + 3.
inline float4 rkv_pairs(device const RkvTurn* turn, ushort lane, uint field) {
  device const float* t = (device const float*)(turn + 4 * (lane & 15)) + field;
  return float4(t[0], t[4], t[8], t[12]);
}
// Multiplies the pairs, as complex numbers, by c + i s.
inline float4 rkv_turn(float4 x, float4 c, float4 s, ushort lane) {
  const float4 o = simd_shuffle_xor(x, ushort(16));
  return lane < 16 ? x * c - o * s : x * c + o * s;
}

// Adds the Keys and queries of a forward to the running sums, and writes the
// means of every epoch that ends in it. One simdgroup per KV head; the tokens
// are added in order, so that the sums do not depend on the forwards.
kernel void rkv_key_means(
    device const float4*   q     [[buffer(0)]],  // [n_tok][n_q][128], after RoPE
    device const float4*   k     [[buffer(1)]],  // [n_tok][n_kv][128]
    device RkvRunning*     run   [[buffer(2)]],  // this layer: [n_kv]
    device float4*         means [[buffer(3)]],  // this layer: [n_kv][epochs][2][128], Keys and queries
    device const RkvTurn*  turn  [[buffer(4)]],  // [64]
    constant RkvMeansArgs& a     [[buffer(5)]],
    uint   h    [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint G = a.n_q / a.n_kv;
  const float4 freq = rkv_pairs(turn, lane, 0);
  float4 sum[2];
  uint n[2];
  for (uint j = 0; j < 2; ++j) {
    sum[j] = ((device const float4*)run[h].sum[j])[lane];
    n[j] = run[h].n[j];
  }
  for (uint t = 0; t < a.n_tok; ++t) {
    const uint p = a.pos0 + t;
    if (p != 0) {
      float4 x[2] = {k[(size_t(t) * a.n_kv + h) * 32 + lane], float4(0.0f)};
      for (uint g = 0; g < G; ++g) x[1] += q[(size_t(t) * a.n_q + h * G + g) * 32 + lane];
      x[1] *= 1.0f / float(G);
      const float4 angle = float(p) * freq, c = precise::cos(angle), s = precise::sin(angle);
      for (uint j = 0; j < 2; ++j) {
        const float4 y = rkv_turn(x[j], c, -s, lane);
        if (!simd_all(all(isfinite(x[j])))) continue;
        sum[j] += y;
        ++n[j];
      }
    }
    const uint end = p + 1;
    if (end < RKV_HOT || popcount(end) != 1) continue;
    const uint e = 25 - clz(end);
    if (e >= a.epochs) continue;
    for (uint j = 0; j < 2; ++j) means[((h * a.epochs + e) * 2 + j) * 32 + lane] = sum[j] / float(max(n[j], 1u));
  }
  for (uint j = 0; j < 2; ++j) {
    ((device float4*)run[h].sum[j])[lane] = sum[j];
    if (lane == 0) run[h].n[j] = n[j];
  }
}

// What the blocks from a.first on are worked with, as vectors like the stored
// Keys and queries, one simdgroup per (block, KV head, kind). Kind 0: the mean
// Key over the 32 positions of the block. Kind 1: the query that later tokens
// are expected to read it with.
kernel void rkv_block_rows(
    device const float4*      means [[buffer(0)]],  // this layer, as rkv_key_means writes them
    device const RkvTurn*     turn  [[buffer(1)]],
    constant RkvBlockRowArgs& a     [[buffer(2)]],
    device float4*            key   [[buffer(3)]],  // [n_kv][a.stride][128]
    device float4*            query [[buffer(4)]],
    device const float4*      bal   [[buffer(5), function_constant(FC_BAL)]],  // this layer: [n_kv][128]
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint b = a.first + tg.x, h = tg.y;
  const bool keys = tg.z == 0;
  float4 x = means[((h * a.epochs + rkv_epoch(b)) * 2 + tg.z) * 32 + lane];
  if (!keys) x = rkv_turn(x, rkv_pairs(turn, lane, 2), rkv_pairs(turn, lane, 3), lane) * a.q_scale;
  const float4 angle = (float(b * RKV_BLOCK) + 0.5f * float(RKV_BLOCK - 1)) * rkv_pairs(turn, lane, 0);
  x = rkv_turn(x, precise::cos(angle), precise::sin(angle), lane) * rkv_pairs(turn, lane, 1);
  if (FC_BAL) x = keys ? x * bal[h * 32 + lane] : x / bal[h * 32 + lane];
  if (FC_ROTATE) x = rotate128(x, lane);
  (keys ? key : query)[(size_t(h) * a.stride + tg.x) * 32 + lane] = x;
}

// ---- Seal ------------------------------------------------------------------------

// Where the codes of one vector go.
struct SealTo {
  device uchar* codes;
  device half* scale;
  device uint* layer;         // cell 0 of the layer
  device const uint* cells;   // of the planes of the block, 0 for none
  uint token;                 // in the block
};

// Quantizes one vector, writes its codes and scale unless stats-only, and
// returns its error, which is that of the short code.
template <int B, bool L, bool KEY>
inline float seal_one(float4 x, SealTo to, ushort lane) {
  const uint more = KEY ? FC_KMORE : FC_VMORE;
  const RkvQ q = rkv_quantize<B, L>(x, KEY || FC_VUNB, more != 0 ? RKV_WIDEN : 1.0f);
  if (!FC_STATS) {
    pack_codes<B>(to.codes, q.code, lane);
    if (lane == 0) *to.scale = half(q.scale);
    if (more != 0) {
      const ushort4 c = rkv_long_code(q.u, q.code, B, more);
#pragma clang loop unroll(full)
      for (uint j = 0; j < RKV_PLANES; ++j) {
        if (j >= more || to.cells[j] == 0) continue;
        rkv_write_plane(to.layer + size_t(to.cells[j]) * (RKV_CELL / 4) + to.token * 4, (c >> ushort(more - 1 - j)) & ushort(1), lane);
      }
    }
  }
  return q.err;
}

template <bool KEY>
inline float seal_bits(float4 x, SealTo to, ushort lane) {
  const uint bits = KEY ? FC_KBITS : FC_VBITS;
  const bool lloyd = KEY ? FC_KLLOYD : FC_VLLOYD;
  if (bits == 2) return lloyd ? seal_one<2, true, KEY>(x, to, lane) : seal_one<2, false, KEY>(x, to, lane);
  if (bits == 3) return lloyd ? seal_one<3, true, KEY>(x, to, lane) : seal_one<3, false, KEY>(x, to, lane);
  if (bits == 4) return lloyd ? seal_one<4, true, KEY>(x, to, lane) : seal_one<4, false, KEY>(x, to, lane);
  return seal_one<8, false, KEY>(x, to, lane);
}

// Sealing takes three passes over the blocks of all KV heads and both streams.
// They are separate dispatches because the second needs the first one's result
// for every vector: which of them get the pool's last rows must depend on
// their errors, not on which threadgroup ran first.

// Pass 1, one simdgroup per (token, KV head, stream): codes and scale, the
// planes that have a cell, the histogram, and the rescue key. With FC_STATS
// only the histogram.
kernel void rkv_seal(
    device const half4*   Ks     [[buffer(0)]],   // rows a.src of this layer
    device const half4*   Vs     [[buffer(1)]],
    device uchar*         kcodes [[buffer(2)]],   // this layer: [n_kv][T][16 * KBITS]
    device uchar*         vcodes [[buffer(3)]],   // this layer: [n_kv][T][16 * VBITS]
    device half*          kscale [[buffer(4)]],   // this layer: [n_kv][T]
    device half*          vscale [[buffer(5)]],
    device ushort*        keys   [[buffer(6)]],   // [2][n_kv][32 * n_blocks]
    device RkvCounters*   cnt    [[buffer(7)]],   // this layer: {K, V}
    constant RkvTau*      tau    [[buffer(8)]],   // this layer: {K, V}
    constant RkvSealArgs& a      [[buffer(9)]],
    device const float4*  mu     [[buffer(10)]],  // this layer: [n_kv][128], mean of the stored Keys
    device const uint*    cells  [[buffer(11), function_constant(FC_PLANES)]],  // this layer, PlaneShape::entry
    device float*         errs   [[buffer(12), function_constant(FC_PLANES)]],  // [2][n_kv][32 * n_blocks]
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint h = tg.y, s = tg.z, p = a.first + tg.x;
  const bool key = s == 0;
  const size_t row = (size_t(h) * a.src.stride + rkv_row(a.src, p)) * 32 + lane;
  const size_t at = size_t(h) * a.head_stride + p;
  float4 x = float4((key ? Ks : Vs)[row]);
  if (key && a.center != 0) x -= mu[h * 32 + lane];
  SealTo to = {key ? kcodes + at * (16 * FC_KBITS) : vcodes + at * (16 * FC_VBITS), (key ? kscale : vscale) + at,
               (device uint*)kcodes, nullptr, p % RKV_BLOCK};
  if (FC_PLANES) {
    const uint nb = a.head_stride / RKV_BLOCK;
    to.cells = cells + (key ? 0 : size_t(a.n_kv) * nb * FC_KMORE) + size_t(h * nb + p / RKV_BLOCK) * (key ? FC_KMORE : FC_VMORE);
  }
  const float err = key ? seal_bits<true>(x, to, lane) : seal_bits<false>(x, to, lane);
  float metric = err;
  if (FC_TRIGGER == RKV_TRIG_NORM) {
    const float4 k = float4(Ks[row]);
    metric = sqrt(simd_sum(dot(k, k)));
  }
  if (lane != 0) return;
  const ushort order = rkv_score(FC_TRIGGER, FC_STATS, err, metric, p, h, s, cnt, tau, a);
  if (FC_STATS) return;
  const size_t i = (size_t(s) * a.n_kv + h) * a.n_blocks * RKV_BLOCK + tg.x;
  keys[i] = order;
  if (FC_PLANES) errs[i] = isfinite(err) ? err * err : 0.0f;
}

// Pass 2, one threadgroup per stream: hands out the rows left in the pool and
// writes the directory and the counters. Every vector with a key gets a row if
// they all fit. If not, the largest keys do, and among equal keys the first in
// (head, position) order. Rows are numbered in that order too, so the result
// depends on the vectors alone.
kernel void rkv_assign(
    device const ushort*  keys [[buffer(0)]],  // [2][n_kv][32 * n_blocks]
    device uint2*         kdir [[buffer(1)]],  // this layer: [n_kv][T / 32] {mask, base}
    device uint2*         vdir [[buffer(2)]],
    device RkvCounters*   cnt  [[buffer(3)]],  // this layer: {K, V}
    constant RkvSealArgs& a    [[buffer(4)]],
    uint   s    [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort nsg  [[simdgroups_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup atomic_uint wanted, hist[2][256];
  const uint n = a.n_kv * a.n_blocks;  // blocks, head by head; a lane reads the key of one token
  device const ushort* key = keys + size_t(s) * n * RKV_BLOCK;
  device uint2* dir = s == 0 ? kdir : vdir;
  auto entry = [&](uint i) {
    return size_t(i / a.n_blocks) * (a.head_stride / RKV_BLOCK) + a.first / RKV_BLOCK + i % a.n_blocks;
  };

  if (tid == 0) atomic_store_explicit(&wanted, 0u, memory_order_relaxed);
  for (uint i = tid; i < 512; i += nsg * 32) atomic_store_explicit(&hist[i / 256][i % 256], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint mine = 0;
  for (uint i = sg; i < n; i += nsg) mine += simd_sum(uint(key[i * RKV_BLOCK + lane] != 0));
  if (lane == 0) atomic_fetch_add_explicit(&wanted, mine, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Keys above `cut` get a row, and the first `ties` keys equal to it.
  const uint want = atomic_load_explicit(&wanted, memory_order_relaxed), next = cnt[s].next;
  const uint room = a.slots - min(next, a.slots);
  uint cut = 0, ties = 0;
  if (want > room) {
    if (room == 0) {
      cut = RKV_KEY_FIRST;
    } else {
      // The key in place `room` from the top: first its high byte, then its
      // low byte among the keys that share the high one.
      ties = room;
      for (uint level = 0; level < 2; ++level) {
        for (uint i = sg; i < n; i += nsg) {
          const uint k = key[i * RKV_BLOCK + lane];
          if (k != 0 && (level == 0 || (k >> 8) == (cut >> 8)))
            atomic_fetch_add_explicit(&hist[level][level == 0 ? k >> 8 : k & 255], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above = 0;  // keys in higher bins
        for (uint b = 0; b < 256; b += 32) {
          const uint bin = 255 - b - lane, m = atomic_load_explicit(&hist[level][bin], memory_order_relaxed);
          const uint before = above + simd_prefix_exclusive_sum(m);
          const bool here = before < ties && ties <= before + m;
          if (simd_any(here)) {
            cut |= simd_max(here ? bin : 0u) << (level == 0 ? 8 : 0);
            above = simd_max(here ? before : 0u);
            break;
          }
          above += simd_sum(m);
        }
        ties -= above;
      }
    }
  }

  // The directory holds {above the cut, equal to it} for a moment.
  for (uint i = sg; i < n; i += nsg) {
    const uint k = key[i * RKV_BLOCK + lane];
    const uint2 m = uint2(simd_or(uint(k > cut) << lane), simd_or(uint(k == cut && k != 0) << lane));
    if (lane == 0) dir[entry(i)] = m;
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (sg != 0) return;
  uint tied = 0, used = 0;  // equal keys seen, rows handed out
  for (uint i = lane; i < (n + 31) / 32 * 32; i += 32) {
    uint2 m = i < n ? dir[entry(i)] : uint2(0);
    const uint eq = popcount(m.y), before = tied + simd_prefix_exclusive_sum(eq);
    for (uint keep = ties - min(ties, before); popcount(m.y) > keep;) m.y ^= 0x80000000u >> clz(m.y);
    const uint mask = m.x | m.y, rows = popcount(mask);
    const uint base = next + used + simd_prefix_exclusive_sum(rows);
    if (i < n) dir[entry(i)] = uint2(mask, base);
    tied += simd_sum(eq);
    used += simd_sum(rows);
  }
  if (lane != 0) return;
  cnt[s].next = next + used;
  cnt[s].rescued += used;
  cnt[s].overflow += want - used;
  cnt[s].sealed += n * RKV_BLOCK;
}

// Pass 3, one simdgroup per (block, KV head, stream): copies the rescued
// vectors to their rows. An INT8 row and the token's codes swap scales
// (common.h). With planes it also sums the errors of the other vectors.
kernel void rkv_rescue(
    device const half4*   Ks     [[buffer(0)]],  // rows a.src of this layer
    device const half4*   Vs     [[buffer(1)]],
    device const uint2*   kdir   [[buffer(2)]],  // this layer: [n_kv][T / 32] {mask, base}
    device const uint2*   vdir   [[buffer(3)]],
    device half4*         pool   [[buffer(4)]],  // this layer, FP16 or INT8 rows (common.h)
    constant RkvSealArgs& a      [[buffer(5)]],
    device half*          kscale [[buffer(6)]],  // this layer: [n_kv][T]
    device half*          vscale [[buffer(7)]],
    device const float*   errs   [[buffer(8), function_constant(FC_PLANES)]],   // as pass 1 wrote them
    device float*         error  [[buffer(9), function_constant(FC_PLANES)]],   // this layer: [2][n_kv][T / 32]
    uint3  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  const uint blk = a.first / RKV_BLOCK + tg.x, h = tg.y, s = tg.z;
  device const half4* src = s == 0 ? Ks : Vs;
  device half* scale = (s == 0 ? kscale : vscale) + size_t(h) * a.head_stride;
  const uint2 d = (s == 0 ? kdir : vdir)[size_t(h) * (a.head_stride / RKV_BLOCK) + blk];
  if (FC_PLANES) {
    const float e = errs[((size_t(s) * a.n_kv + h) * a.n_blocks + tg.x) * RKV_BLOCK + lane];
    const float sum = simd_sum(((d.x >> lane) & 1u) != 0 ? 0.0f : e);
    if (lane == 0) error[(size_t(s) * a.n_kv + h) * (a.head_stride / RKV_BLOCK) + blk] = sum;
  }
  size_t row = size_t(s) * a.slots + d.y;  // in the pool of both streams
  for (uint mask = d.x; mask != 0; mask &= mask - 1, ++row) {
    const uint p = blk * RKV_BLOCK + ctz(mask);
    const half4 raw = src[(size_t(h) * a.src.stride + rkv_row(a.src, p)) * 32 + lane];
    if (!FC_POOL8) {
      pool[row * 32 + lane] = raw;
      continue;
    }
    const float4 x = float4(raw), ax = abs(x);
    const half hs = simd_all(all(isfinite(x))) ? half(simd_max(max(max(ax.x, ax.y), max(ax.z, ax.w))) / 127.0f) : half(NAN);
    const float sc = float(hs);
    ((device char4*)pool)[row * 32 + lane] = char4(sc > 0.0f ? clamp(rint(x / sc), -127.0f, 127.0f) : float4(0.0f));
    if (lane == 0) {
      ((device half*)((device char*)pool + size_t(2) * a.slots * RKV_D))[row] = scale[p];
      scale[p] = hs;
    }
  }
}
