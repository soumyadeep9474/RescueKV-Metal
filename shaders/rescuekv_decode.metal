// RescueKV decode attention: one token's queries against the cache.
//
// rkv_attn_int8 splits the sealed tokens of each KV head into partitions, one
// simdgroup each, rkv_attn_hot takes the FP16 hot window, and rkv_attn_merge
// combines the partials and un-rotates the result. Queries arrive rotated and
// scaled by 1/sqrt(128); everything is attended in rotated space. The kernels
// of rescuekv_attn.metal take the place of rkv_attn_int8 for Lloyd-Max levels,
// and on GPUs whose tensors are laid out differently.
//
// What the cache stores is small integers, codes and INT8 pool rows, and the
// matrix units multiply int8 by int8 exactly, into int32. So nothing is turned
// into levels. A tile of 32 tokens goes to threadgroup memory as bytes, with
// the pool row of a rescued token in place of its codes, and the scale of a
// token is applied to its finished score:
//
// 1. Keys: S = P T' for every tile T, with the query as the operand P
//    (int8_attn.h). A score is the sum of the query's three pieces, times the
//    scale of the token, plus q . mean unless the token was rescued.
// 2. One softmax over the partition.
// 3. Values: O = W T, summed over the tiles in int32. The operand W holds the
//    weights times the scales of the Values.
//
// A code c stands for the level c - z / 2 with z = 2^bits - 1. A row of the
// tile holds c, so a product is twice too small and off by z times the sum of
// the operand: 2 p.c - z sum(p), still exact. 8-bit codes do not fit an int8:
// the tile holds c - 128, and z is -1. Rows of the pool have no offset.
//
// A block may have further bits (src/planes.h). Its tile then holds the longer
// codes: z is that of their length, and a step of theirs is worth RkvSteps.
//
// Memory decides the speed. A thread that waits for each load before it asks
// for the next gets a fraction of the bandwidth, so it requests everything it
// needs for a tile at once, one tile ahead of the products: the loads of tile
// b + 1 are under way while tile b is multiplied.
//
// FP16 pool rows do not fit the tile: their rows there are zero, and a loop
// over the rescued tokens adds their part in float.
#include "common.h"
#include "int8_attn.h"
#include "mpp_attn.h"

constant uint FC_G      [[function_constant(RKV_FC_G)]];
constant bool FC_ROTATE [[function_constant(RKV_FC_ROTATE)]];
constant uint FC_KBITS  [[function_constant(RKV_FC_KBITS)]];
constant uint FC_VBITS  [[function_constant(RKV_FC_VBITS)]];
constant bool FC_POOL8  [[function_constant(RKV_FC_POOL8)]];
constant uint FC_KMORE_ [[function_constant(RKV_FC_KMORE)]];
constant uint FC_VMORE_ [[function_constant(RKV_FC_VMORE)]];
constant uint FC_KMORE = is_function_constant_defined(FC_KMORE_) ? FC_KMORE_ : 0u;
constant uint FC_VMORE = is_function_constant_defined(FC_VMORE_) ? FC_VMORE_ : 0u;
constant bool FC_PLANES = FC_KMORE + FC_VMORE != 0u;

using namespace mpp::tensor_ops;

namespace {

using ByteTensor = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
using Shape = dextents<int32_t, 2>;

constexpr constant auto kKeyDesc =
    matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto kValueDesc =
    matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
using KeyOp = matmul2d<kKeyDesc, execution_simdgroup>;
using ValueOp = matmul2d<kValueDesc, execution_simdgroup>;

// The layout of both results, checked by int8_layout_probe: a lane has rows r
// and r + 8, r = pf::lane_row, and columns c .. c + 3 of every 16, c =
// pf::lane_col; element i is of row r + 8 ((i / 4) % 2) and column
// 16 (i / 8) + c + i % 4. With the rows of int8_attn.h, lanes l and l ^ 16 have
// the same head and columns: l has pieces 0 and 1 if bit 4 is clear, else
// piece 2.
inline uint lane_head(ushort lane) { return (lane >> 1) & 3; }
inline bool lane_low(ushort lane) { return (lane & 16) != 0; }  // has piece 2
// The four tokens of a tile whose scores a lane ends up with, from this one on.
inline uint lane_token(ushort lane) { return 16 * (lane >> 4) + pf::lane_col(lane); }

// Puts the pieces together. a and b: the lane's part of two groups of four
// columns; it returns one of them, lane ^ 16 the other.
inline float4 fold(float4 a, float4 b, ushort lane) {
  return (lane_low(lane) ? b : a) + simd_shuffle_xor(lane_low(lane) ? a : b, ushort(16));
}
// Pieces 0 and 1 (hi, mid), or piece 2 (hi), as one number.
inline float4 pieces(int4 hi, int4 mid, ushort lane) {
  return lane_low(lane) ? float4(hi) * 0x1p-14f : fma(float4(mid), 0x1p-7f, float4(hi));
}
// Over the lanes of a head.
inline float head_max(float x) {
  x = max(x, simd_shuffle_xor(x, ushort(1)));
  x = max(x, simd_shuffle_xor(x, ushort(8)));
  return max(x, simd_shuffle_xor(x, ushort(16)));
}
template <class T>
inline T head_sum(T x) {
  x += simd_shuffle_xor(x, ushort(1));
  x += simd_shuffle_xor(x, ushort(8));
  return x + simd_shuffle_xor(x, ushort(16));
}

// One stream of a KV head, from the first block of the partition on.
struct Stream {
  device const uchar* codes;
  device const half* scale;
  device const uint2* dir;
  device const uchar* pool;  // rows of the stream
  uint last;                 // its last row; there is always one
  device const uint* layer;  // cell 0 of the layer
  device const uint* cells;  // of the planes
};

// A lane's share of a tile, requested from memory: quarter rows of codes,
// tokens lane / 4 + 8 u and quarter lane % 4 (`more`: the second half of a
// quarter of 8-bit codes); elements 4 lane .. + 3 of the first four rescued
// rows; the scales of tokens lane_token .. + 3. The rows are requested whether
// or not the block has that many: they are the next block's, and a branch here
// takes 6% more time.
struct Load {
  uint4 code[4], more[4];
  uint row[4];
  half4 wide[4];
  half4 scale;
  uint2 dir;  // {mask, base} of the block
  uint plane[RKV_PLANES][4];  // further bits of the same quarter rows
  uint planes;                // that the block has; the others were read from cell 0
};

inline uint offset_of(uint bits) { return bits == 8 ? 0xFFFFFFFFu : (1u << bits) - 1u; }  // z above

template <bool KEY>
inline void request(thread Load& x, thread const Stream& s, uint b, ushort lane) {
  const uint bits = KEY ? FC_KBITS : FC_VBITS;
  const uint2 dir = s.dir[b];
#pragma clang loop unroll(full)
  for (uint u = 0; u < 4; ++u) {
    const uint i = b * 128 + u * 32 + lane;
    if (bits == 2) {
      x.code[u] = uint4(((device const uint2*)s.codes)[i], 0u, 0u);
    } else if (bits == 3) {
      x.code[u] = uint4(uint3(((device const packed_uint3*)s.codes)[i]), 0u);
    } else if (bits == 4) {
      x.code[u] = ((device const uint4*)s.codes)[i];
    } else {
      x.code[u] = ((device const uint4*)s.codes)[2 * i];
      x.more[u] = ((device const uint4*)s.codes)[2 * i + 1];
    }
  }
  x.scale = *(device const half4*)(s.scale + b * RKV_BLOCK + lane_token(lane));
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    const size_t i = size_t(min(dir.y + j, s.last)) * 32 + lane;
    if (FC_POOL8) x.row[j] = ((device const uint*)s.pool)[i];
    else x.wide[j] = ((device const half4*)s.pool)[i];
  }
  const uint more = KEY ? FC_KMORE : FC_VMORE;
  uint planes = 0;
#pragma clang loop unroll(full)
  for (uint j = 0; j < RKV_PLANES; ++j) {
    if (j >= more) continue;
    const uint cell = s.cells[b * more + j];
    planes += uint(cell != 0);
    device const uint* p = s.layer + size_t(cell) * (RKV_CELL / 4) + lane;
#pragma clang loop unroll(full)
    for (uint u = 0; u < 4; ++u) x.plane[j][u] = p[u * 32];
  }
  x.planes = planes;
  x.dir = dir;
}

// Writes the lane's share of the tile.
template <bool KEY>
inline void unpack(thread const Load& x, thread const Stream& s, threadgroup uchar* tile, ushort lane) {
  const uint bits = KEY ? FC_KBITS : FC_VBITS;
#pragma clang loop unroll(full)
  for (uint u = 0; u < 4; ++u) {
    uint4 a, b;
    if (bits == 2) {
      rkv_quarter2(x.code[u].xy, a, b);
    } else if (bits == 3) {
      rkv_quarter3(x.code[u].xyz, a, b);
    } else if (bits == 4) {
      rkv_quarter4(x.code[u], a, b);
    } else {
      a = x.code[u] ^ 0x80808080u;
      b = x.more[u] ^ 0x80808080u;
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < RKV_PLANES; ++j)
      if (j < (KEY ? FC_KMORE : FC_VMORE)) rkv_add_plane(a, b, x.plane[j][u], uint(j < x.planes));
    const bool rescued = ((x.dir.x >> (u * 8 + lane / 4)) & 1u) != 0;
    threadgroup uint4* dst = (threadgroup uint4*)tile + (u * 32 + lane) * 2;
    if (!rescued) {
      dst[0] = a;
      dst[1] = b;
    } else if (!FC_POOL8) {
      dst[0] = dst[1] = uint4(0u);
    }
  }
  if (!FC_POOL8) return;
  uint r = x.dir.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    if (r != 0) ((threadgroup uint*)tile)[ctz(r) * 32 + lane] = x.row[j];
    r &= r - 1u;
  }
  for (uint j = 4; r != 0; ++j, r &= r - 1u)
    ((threadgroup uint*)tile)[ctz(r) * 32 + lane] = ((device const uint*)s.pool)[size_t(x.dir.y + j) * 32 + lane];
}

// Calls fn(token, row) for every rescued token of the tile; FP16 pool.
template <class Fn>
inline void each_wide(thread const Load& x, thread const Stream& s, ushort lane, Fn fn) {
  uint r = x.dir.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    if (r != 0) fn(uint(ctz(r)), float4(x.wide[j]));
    r &= r - 1u;
  }
  for (uint j = 4; r != 0; ++j, r &= r - 1u)
    fn(uint(ctz(r)), float4(((device const half4*)s.pool)[size_t(x.dir.y + j) * 32 + lane]));
}

inline bool4 rescued(uint mask, uint token) { return ((uint4(mask) >> (token + uint4(0, 1, 2, 3))) & 1u) != 0u; }

}  // namespace

// Grid (partitions, KV heads x sets of 4 query heads). Threadgroup memory: the
// tile [32][128], the operand P [16][128] and later W [16][32], then the scores
// [tiles][32 lanes] of four tokens each: 6,144 bytes + 16 per token of a
// partition.
kernel void rkv_attn_int8(
    device const char*      qrows  [[buffer(0)]],   // [n_kv * sets][16][128]
    device const uchar*     kcodes [[buffer(1)]],   // this layer: [n_kv][T][16 * KBITS]
    device const uchar*     vcodes [[buffer(2)]],
    device const half*      kscale [[buffer(3)]],   // this layer: [n_kv][T]
    device const half*      vscale [[buffer(4)]],
    device const uint2*     kdir   [[buffer(5)]],   // this layer: [n_kv][T / 32]
    device const uint2*     vdir   [[buffer(6)]],
    device const uchar*     pool   [[buffer(7)]],   // this layer, FP16 or INT8 rows (common.h)
    device const RkvQuery8* info   [[buffer(8)]],   // [Hq]
    device const float*     q      [[buffer(9)]],   // [Hq][128], rotated, scaled; FP16 pool only
    device float*           part   [[buffer(10)]],  // [Hq][parts_total][RKV_PART]
    constant RkvAttnArgs&   a      [[buffer(11)]],
    device const uint*      kcells [[buffer(14), function_constant(FC_PLANES)]],  // this layer: [n_kv][T / 32][KMORE]
    device const uint*      vcells [[buffer(15), function_constant(FC_PLANES)]],
    constant RkvSteps&      steps  [[buffer(16), function_constant(FC_PLANES)]],
    threadgroup uchar*      tile   [[threadgroup(0)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup char* left = (threadgroup char*)tile + 4096;
  threadgroup float4* scores = (threadgroup float4*)(tile + 4096 + 2048);
  const uint p = tg.x, h = tg.y / rkv_sets(FC_G), g0 = tg.y % rkv_sets(FC_G) * 4, heads = min(FC_G - g0, 4u);
  const uint g = lane_head(lane), c0 = pf::lane_col(lane), own = lane_token(lane);
  const uint b0 = p * a.part_tokens / RKV_BLOCK;
  const uint n = min(p * a.part_tokens + a.part_tokens, a.n_tokens) / RKV_BLOCK - b0;
  const size_t row = size_t(h) * a.head_stride + b0 * RKV_BLOCK, stream_rows = size_t(a.slots) * RKV_D * (FC_POOL8 ? 1 : 2);
  const uint last = max(a.slots, 1u) - 1u;
  Stream K = {kcodes + row * 16 * FC_KBITS, kscale + row, kdir + row / RKV_BLOCK, pool, last, (device const uint*)kcodes, nullptr};
  Stream V = {vcodes + row * 16 * FC_VBITS, vscale + row, vdir + row / RKV_BLOCK, pool + stream_rows, last, K.layer, nullptr};
  if (FC_KMORE != 0) K.cells = kcells + row / RKV_BLOCK * FC_KMORE;
  if (FC_VMORE != 0) V.cells = vcells + row / RKV_BLOCK * FC_VMORE;

  Load now, next;
  request<true>(now, K, 0, lane);
  const RkvQuery8 me = info[h * FC_G + g0 + min(g, heads - 1)];
  const int sum0 = me.sum[lane_low(lane) ? 2 : 0], sum1 = lane_low(lane) ? 0 : me.sum[1];
  {
    uint4 x[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) x[i] = ((device const uint4*)(qrows + size_t(tg.y) * 2048))[i * 32 + lane];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) ((threadgroup uint4*)left)[i * 32 + lane] = x[i];
  }
  float4 qv[4], ow[4];  // FP16 pool: the queries, and the sums over rescued Values
  if (!FC_POOL8)
    for (uint i = 0; i < 4; ++i) {
      qv[i] = i < heads ? ((device const float4*)(q + (h * FC_G + g0 + i) * RKV_D))[lane] : float4(0.0f);
      ow[i] = 0.0f;
    }

  KeyOp key_op;
  ValueOp value_op;
  const ByteTensor P((threadgroup int8_t*)left, Shape(128, 16)), W((threadgroup int8_t*)left, Shape(32, 16));
  const ByteTensor T((threadgroup int8_t*)tile, Shape(128, 32));

  // Keys.
  bool bad = false;  // a score or a scale of the lane's tokens is not finite
  float mx = -FLT_MAX;
  for (uint b = 0; b < n; ++b) {
    if (b + 1 < n) request<true>(next, K, b + 1, lane);
    else request<false>(next, V, 0, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    unpack<true>(now, K, tile, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto S = key_op.get_destination_cooperative_tensor<ByteTensor, ByteTensor, int32_t>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) S[i] = 0;
    key_op.run(P, T, S);
    const int zk = int(offset_of(FC_KBITS + (FC_KMORE != 0 ? now.planes : 0u))), off0 = zk * sum0, off1 = zk * sum1;
    float4 v[2];
#pragma clang loop unroll(full)
    for (ushort u = 0; u < 2; ++u) {
      const bool4 r = rescued(now.dir.x, 16 * u + c0);
      const int4 x = int4(S[8 * u], S[8 * u + 1], S[8 * u + 2], S[8 * u + 3]);
      const int4 y = int4(S[8 * u + 4], S[8 * u + 5], S[8 * u + 6], S[8 * u + 7]);
      v[u] = pieces(2 * x - select(int4(off0), int4(0), r), 2 * y - select(int4(off1), int4(0), r), lane);
    }
    const bool4 r = rescued(now.dir.x, own);
    float4 scale = float4(now.scale);
    if (FC_KMORE != 0) scale *= select(float4(steps.k[now.planes]), float4(1.0f), r);
    float4 s = fma(fold(v[0], v[1], lane) * me.unit, scale, select(float4(me.mu), float4(0.0f), r));
    if (!FC_POOL8)
      each_wide(now, K, lane, [&](uint t, float4 x) {
        float e = 0.0f;
        for (uint i = 0; i < 4; ++i) {
          const float d = simd_sum(dot(qv[i], x));
          if (i == g) e = d;
        }
        s = select(s, float4(e), own + uint4(0, 1, 2, 3) == t);
      });
    scores[b * 32 + lane] = s;
    bad |= !all(isfinite(s));
    mx = max(mx, rkv_max4(s));
    now = next;
  }
  mx = head_max(mx);

  // Softmax, times the scales of the Values. A Value in an FP16 pool keeps its
  // plain weight, for the loop over the rescued tokens below.
  float l = 0.0f, top = 0.0f;
  for (uint b = 0; b < n; ++b) {
    const float4 w = fast::exp(scores[b * 32 + lane] - mx);
    float4 vs = float4(*(device const half4*)(V.scale + b * RKV_BLOCK + own));
    bool4 wide = false;
    if (!FC_POOL8 || FC_VMORE != 0) {
      const bool4 r = rescued(V.dir[b].x, own);
      if (FC_VMORE != 0) vs *= select(float4(steps.v[rkv_count_planes(V.cells, b, FC_VMORE)]), float4(1.0f), r);
      if (!FC_POOL8) {
        wide = r;
        vs = select(vs, float4(1.0f), wide);
      }
    }
    l += w.x + w.y + w.z + w.w;
    bad |= !all(isfinite(vs));
    const float4 x = w * vs;
    top = max(top, rkv_max4(FC_POOL8 ? x : select(x, float4(0.0f), wide)));
    scores[b * 32 + lane] = x;
  }
  top = head_max(top);
  const float up = top > 0.0f ? 127.0f / top : 0.0f;

  // Values.
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) ((threadgroup uint*)left)[i * 32 + lane] = 0u;  // the four rows without a piece
  auto O = value_op.get_destination_cooperative_tensor<ByteTensor, ByteTensor, int32_t>();
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 64; ++i) O[i] = 0;
  int3 wsum = 0;  // of the pieces over the quantized tokens, times z
  for (uint b = 0; b < n; ++b) {
    if (b + 1 < n) request<false>(next, V, b + 1, lane);
    const RkvPieces x = rkv_split(scores[b * 32 + lane] * up);
    const int4 coded = select(int4(1), int4(0), rescued(now.dir.x, own));
    const int zv = int(offset_of(FC_VBITS + (FC_VMORE != 0 ? now.planes : 0u)));
    wsum += zv * int3(rkv_sum4(x.p0 * coded), rkv_sum4(x.p1 * coded), rkv_sum4(x.p2 * coded));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *(threadgroup char4*)(left + g * 32 + own) = char4(x.p0);
    *(threadgroup char4*)(left + (g + 8) * 32 + own) = char4(x.p1);
    *(threadgroup char4*)(left + (g + 4) * 32 + own) = char4(x.p2);
    unpack<false>(now, V, tile, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    value_op.run(W, T, O);
    if (!FC_POOL8)
      each_wide(now, V, lane, [&](uint t, float4 y) {
        // The weights of token t: lanes with lane_token = t - t % 4.
        threadgroup const float4* wt = scores + b * 32 + ((t >> 4 << 4) | ((t >> 3 & 1) << 3) | (t >> 2 & 1));
        for (uint i = 0; i < 4; ++i) ow[i] += ((threadgroup const float*)(wt + 2 * i))[t % 4] * y;
      });
    now = next;
  }
  wsum = head_sum(wsum);
  l = head_sum(l + (bad ? NAN : 0.0f));

  if (!FC_POOL8) {  // to the lanes that have these elements below
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) ((threadgroup float4*)tile)[i * 32 + lane] = ow[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (g >= heads) return;
  device float* dst = part + (size_t(h * FC_G + g0 + g) * a.parts_total + p) * RKV_PART;
  if ((lane & 25) == 0) {  // one lane per head
    dst[0] = mx;
    dst[1] = l;
  }
  const float down = top / 254.0f;
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 4; ++i) {
    float4 v[2];
#pragma clang loop unroll(full)
    for (ushort u = 0; u < 2; ++u) {
      const ushort j = 8 * (i + 4 * u);
      const int4 x = int4(O[j], O[j + 1], O[j + 2], O[j + 3]), y = int4(O[j + 4], O[j + 5], O[j + 6], O[j + 7]);
      v[u] = pieces(2 * x - (lane_low(lane) ? wsum.z : wsum.x), 2 * y - (lane_low(lane) ? 0 : wsum.y), lane);
    }
    const uint col = 16 * (i + (lane_low(lane) ? 4 : 0)) + c0;
    float4 o = fold(v[0], v[1], lane) * down;
    if (!FC_POOL8) o += *(threadgroup const float4*)(tile + (g * RKV_D + col) * 4);
    *(device float4*)(dst + 4 + col) = o;
  }
}

// The hot window, at most 64 FP16 rows per KV head: RKV_HOT_PARTS simdgroups
// with 16 rows each, as partials n_parts and up. Used with every map kernel.
kernel void rkv_attn_hot(
    device const float*   q    [[buffer(0)]],  // [Hq][128], rotated, scaled
    device const half4*   K    [[buffer(1)]],  // this layer: [n_kv][64][128]
    device const half4*   V    [[buffer(2)]],
    device float*         part [[buffer(3)]],
    constant RkvAttnArgs& a    [[buffer(4)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
  constexpr uint kRows = RKV_HOT / RKV_HOT_PARTS;
  const uint h = tg.y, first = tg.x * kRows;
  half4 k[kRows], v[kRows];
#pragma clang loop unroll(full)
  for (uint i = 0; i < kRows; ++i) {
    const size_t r = (size_t(h) * RKV_HOT + ((a.hot_first + first + i) & (RKV_HOT - 1))) * 32 + lane;
    k[i] = K[r];
    v[i] = V[r];
  }
  float4 qv[8], o[8];
  float mx[8], sum[8];
  for (uint g = 0; g < FC_G; ++g) {
    qv[g] = ((device const float4*)(q + (h * FC_G + g) * RKV_D))[lane];
    o[g] = 0.0f;
    mx[g] = -FLT_MAX;
    sum[g] = 0.0f;
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < kRows; ++i) {
    if (first + i >= a.n_hot) break;
    for (uint g = 0; g < FC_G; ++g) {
      const float s = simd_sum(dot(qv[g], float4(k[i])));
      const float m = max(mx[g], s), f = fast::exp(mx[g] - m), e = fast::exp(s - m);
      mx[g] = m;
      sum[g] = sum[g] * f + e;
      o[g] = o[g] * f + e * float4(v[i]);
    }
  }
  for (uint g = 0; g < FC_G; ++g) {
    device float* dst = part + (size_t(h * FC_G + g) * a.parts_total + a.n_parts + tg.x) * RKV_PART;
    if (lane == 0) {
      dst[0] = mx[g];
      dst[1] = sum[g];
    }
    ((device float4*)(dst + 4))[lane] = o[g];
  }
}

// One threadgroup of four simdgroups per query head.
kernel void rkv_attn_merge(
    device const float*   part [[buffer(0)]],
    device float*         out  [[buffer(1)]],  // [Hq][128], un-rotated
    constant RkvAttnArgs& a    [[buffer(2)]],
    uint   qh   [[threadgroup_position_in_grid]],
    ushort sg   [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
  threadgroup float4 sums[128];
  threadgroup float tops[4];
  float4 r = rkv_merge_many(part + size_t(qh) * a.parts_total * RKV_PART, a.parts_total, sums, tops, sg, lane);
  if (sg != 0) return;
  if (FC_ROTATE) r = unrotate128(r, lane);
  ((device float4*)(out + size_t(qh) * RKV_D))[lane] = r;
}

// One simdgroup: the layout of the results of the two products, for the host
// (pf::write_layout).
kernel void int8_layout_probe(device int* o [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
  KeyOp key_op;
  ValueOp value_op;
  auto S = key_op.get_destination_cooperative_tensor<ByteTensor, ByteTensor, int32_t>();
  auto O = value_op.get_destination_cooperative_tensor<ByteTensor, ByteTensor, int32_t>();
  pf::write_layout(S, O, o, lane);
}
