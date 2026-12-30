// The left operands of the integer products of decode attention
// (rescuekv_decode.metal): a query, or the weights of a partition, as int8.
//
// A vector x is scaled to max|x| = 127 and split into three pieces,
//   x = p0 + p1 / 128 + p2 / 16384, all in [-127, 127],
// which leaves an error of 2^-15 at most: 2.4e-7 of the largest element.
//
// An operand has 16 rows for up to 4 query heads: piece 0 of head g is row g,
// piece 1 row g + 8 and piece 2 row g + 4. In the result of a product, a lane
// then has pieces 0 and 1 of one head, or its piece 2 (rkv_fold).
#ifndef RESCUEKV_INT8_ATTN_H
#define RESCUEKV_INT8_ATTN_H

#include "common.h"

struct RkvPieces {
  int4 p0, p1, p2;
};

inline RkvPieces rkv_split(float4 x) {  // |x| <= 127
  RkvPieces p;
  const float4 a = rint(x), r = (x - a) * 128.0f, b = rint(r);
  p.p0 = int4(a);
  p.p1 = int4(b);
  p.p2 = int4(rint((r - b) * 128.0f));
  return p;
}

inline int rkv_sum4(int4 x) { return x.x + x.y + x.z + x.w; }
inline float rkv_max4(float4 x) { return max(max(x.x, x.y), max(x.z, x.w)); }

// A KV head whose group has more than 4 query heads has several operands.
inline uint rkv_sets(uint G) { return (G + 3) / 4; }

// Writes a query head: its rows of the operand of its set, rows [sets][16][128],
// and what the kernel needs to know of it. x and mean: the lane's elements of
// the attention-ready query and of the Key mean. One simdgroup.
inline void rkv_write_query8(float4 x, float4 mean, uint head, uint G, device char* rows, device RkvQuery8* info, ushort lane) {
  const uint g = head % G, set = head / G * rkv_sets(G) + g / 4;
  const float top = simd_max(rkv_max4(abs(x)));
  const bool finite = simd_all(all(isfinite(x)));
  const RkvPieces p = rkv_split(x * (top > 0.0f ? 127.0f / top : 0.0f));
  device char4* r = (device char4*)(rows + size_t(set) * 16 * RKV_D) + g % 4 * 32 + lane;
  r[0] = char4(p.p0);
  r[8 * 32] = char4(p.p1);
  r[4 * 32] = char4(p.p2);
  const float mu = simd_sum(dot(x, mean));
  const int3 sum = simd_sum(int3(rkv_sum4(p.p0), rkv_sum4(p.p1), rkv_sum4(p.p2)));
  // The pieces cannot hold a NaN or an infinity, so the unit does.
  if (lane == 0) info[head] = RkvQuery8{mu, finite ? top / 254.0f : NAN, {sum.x, sum.y, sum.z}, 0};
}

#endif  // RESCUEKV_INT8_ATTN_H
