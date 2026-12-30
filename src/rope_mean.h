// The mean Key and the mean query of a head, as vectors that turn with RoPE.
//
// The Keys of a head have much in common. A code needs to hold only what is
// left without their mean (centering), so its error gets smaller. But the
// common part is a constant of the vectors before RoPE. RoPE turns each pair of
// elements by an angle that grows with the position, so a mean of the stored
// Keys of the first tokens fits later ones less and less. Here the mean is
// taken before RoPE and turned to where a block stands: one vector for its 32
// tokens, the average over their positions. Pairs that turn fast average out
// and stay in the codes.
//
// Queries have a common part too, and most of their length lies along it. The
// error of a code along the query that later tokens are expected to have
// disturbs every one of their scores, so the codes are chosen without it. And
// the score of a token with that query tells how much attention it will get.
//
// Both means come from the text itself, with no calibration, and are renewed
// each time it has doubled (rkv_epoch in shaders/common.h).
#pragma once

#include <cstdint>
#include <vector>

#include "../shaders/common.h"

namespace rkv {

// The context that things which depend on its length are made for. One length
// for all, so that what a cache holds does not depend on its capacity.
constexpr uint32_t kUsualTokens = 32768;

// Radians per token of the 64 pairs.
std::vector<float> rope_frequencies(double base);

// Per pair of elements. The share of the attention that a token gets from
// later ones falls about as one over the distance, so `ahead` weighs the
// distances like that. inv_freq: 64 values.
std::vector<RkvTurn> rope_turns(const std::vector<float>& inv_freq, uint32_t tokens = kUsualTokens);

// How many epochs the first `blocks` blocks have.
constexpr uint32_t rope_epochs(uint32_t blocks) { return blocks == 0 ? 1 : rkv_epoch(blocks - 1) + 1; }

}  // namespace rkv
