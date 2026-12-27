// CPU reference for the seal step, the rescue lookup and attention.
#pragma once

#include <cstdint>
#include <vector>

#include "quant_ref.h"

namespace rkv::ref {

struct StreamFormat {
  int bits = 3;
  Levels levels = Levels::Uniform;
};

// One layer and one stream of a RescueKV cache, laid out as on the GPU.
struct StreamCache {
  int H = 0;                      // KV heads
  int T = 0;                      // token capacity, a multiple of 32
  StreamFormat fmt;
  uint32_t slots = 0;             // pool rows
  std::vector<uint8_t> codes;     // [H][T][code_bytes]
  std::vector<uint16_t> scale;    // [H][T], half bits
  std::vector<uint32_t> dir;      // [H][T/32][2] = {mask, base}
  std::vector<uint16_t> pool;     // [slots][128], half bits
  bool pool8 = false;             // INT8 pool: rows in pool_q, scales in pool_s
  std::vector<int8_t> pool_q;     // [slots][128]
  std::vector<uint16_t> pool_s;   // [slots], half bits
  // Key centering (an addition to the spec): [H][128], subtracted before
  // quantizing and added back on lookup. Pool rows stay uncentered. Empty:
  // no centering.
  std::vector<float> mu;
  RkvCounters counters{};

  void init(int heads, int capacity, StreamFormat f, uint32_t pool_slots, bool int8_pool = false);
  int cb() const { return code_bytes(fmt.bits); }
};

struct SealParams {
  Trigger trigger = Trigger::L2;
  RkvTau tau{};
  uint32_t layer = 0;
  bool stats_only = false;
  bool protect_sinks = true;
};

// Histogram bin of a trigger metric (error or Key norm).
int hist_bin(float metric, const RkvTau& tau);

// Rescue decision for a token that is not an attention sink.
bool decide_rescue(Trigger trig, float metric, const RkvTau& tau, uint32_t layer, uint32_t head, uint32_t token);

// Seals block b of head h. src holds the block's 32 vectors as half bits,
// already rotated when rotation is on. knorm holds their Key norms, which
// the small-norm trigger uses for both streams. errs (optional) receives
// each token's quantization error.
void seal_block(StreamCache& c, Stream s, int h, int b, const uint16_t* src, const float* knorm,
                const SealParams& p, float* errs = nullptr);

bool is_rescued(const StreamCache& c, int h, int t);
// Token t's vector as attention sees it: the pool row if rescued, else the
// dequantized codes.
void lookup(const StreamCache& c, int h, int t, float* out);

// Threshold at which a fraction frac of the histogram lies above (from_top)
// or below it, interpolated in log2 within the bin.
float quantile_from_hist(const uint32_t* hist, const RkvTau& tau, double frac, bool from_top);

// Exact attention in double precision: out[g] = sum_t softmax_t(scale * q[g].k_t) v_t
// for G query heads over n tokens. q is [G][128], k and v are [n][128].
void attention(const float* q, int G, const float* k, const float* v, int n, float scale, float* out);

// Relative L2 error ||a - b|| / ||b||.
double rel_l2(const float* a, const float* b, size_t n);

}  // namespace rkv::ref
