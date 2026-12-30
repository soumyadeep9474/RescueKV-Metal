// Factors that make the error of a quantized Key cost less, from the weights
// alone.
//
// A code of a rotated vector x has the same error in every direction, in
// proportion to |x|^2. If the elements of the Keys k are multiplied by D before
// they are quantized, and those of the queries q divided by it, the scores
// q . k stay as they are, but the noise of the codes in them is on average
// proportional to
//
//   sum_i(C_i / D_i^2) * sum_i(S_i D_i^2),
//
// with C_i and S_i the mean squares of element i of the queries and of the
// centered Keys. It is smallest for D_i^4 = C_i / S_i: then the elements that
// the queries read most are stored largest. The text decides C and S, but much
// of what makes them uneven is in the weights: both vectors come from one
// input x, as g * W x / rms(W x), with g the weights of the norm. For an x that
// has no preferred direction, the mean product of elements i and j is
// proportional to g_i g_j (row i of W . row j of W).
//
// RoPE then turns elements i and i + 64 into each other, by an angle that
// grows with the position. The mean squares are taken over the positions of a
// usual context (kUsualTokens). Pairs that turn often in it share the mean of
// their two; the others keep what makes their elements differ. The query heads
// that read a KV head count alike.
#pragma once

#include <vector>

namespace rkv {

class GgufFile;
struct Qwen3Config;

// D as [n_layer][n_kv][128], with a geometric mean of 1 for every head.
std::vector<float> key_balance(const GgufFile& f, const Qwen3Config& c);

}  // namespace rkv
