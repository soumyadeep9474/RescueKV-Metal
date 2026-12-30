// CPU reference for the means that turn with RoPE (../rope_mean.h).
#pragma once

#include <cstdint>
#include <vector>

#include "quant_ref.h"

namespace rkv::ref {

// rkv_key_means for one KV head: tokens [pos, pos + n). keys [n][128] and
// queries [n][G][128] are as after RoPE. means [epochs][2][128].
void key_means(const float* keys, const float* queries, uint32_t G, uint32_t pos, uint32_t n, const RkvTurn* turn,
               uint32_t epochs, RkvRunning& run, float* means);

// rkv_block_rows for one block: the mean Key (kind 0) or the expected query
// (kind 1). balance: the factors of the head, or null.
void block_row(const float* means, const RkvTurn* turn, uint32_t block, int kind, float q_scale, const float* balance,
               bool rotated, float* out);

}  // namespace rkv::ref
