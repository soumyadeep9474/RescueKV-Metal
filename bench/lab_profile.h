// Experiments with other quantizers and other choices of what stays exact, on
// the FP16 cache (lab_cache.h). This part needs no GPU: the profiles, the size
// a packed cache would have, and the choice itself.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "cache_config.h"
#include "ref/quant_ref.h"

namespace rkv::bench {

struct LabProfile {
  enum class Format {
    Rescue,  // RescueKV's quantizer: q
    Affine,  // min/max groups of 32 along every vector, as plain int4 caches have
    Kivi,    // KIVI (2402.02750): Keys per channel over 32 tokens, Values in groups of 32 along the vector
  };
  enum class Keep {
    None,
    Rows,   // the rows with the largest scores among all tokens sealed so far
    Pairs,  // K and V of a token together, a fixed number per layer and head, as Argus (2611.10511) does
  };
  enum class Scope { Head, Stream, Layer, Model };  // who competes for the same rows
  enum class Score {
    Error,     // squared error of the vector
    Relative,  // divided by its squared norm
    Scaled,    // divided by the mean squared error of its layer and stream
  };
  std::string spec;
  Format format = Format::Rescue;
  QuantProfile q;            // bits; Rescue: levels, rotation, centering, type of the pool rows
  uint32_t window = RKV_HOT; // FP16 rows for the newest tokens; blocks of 32 leave it
  Keep keep = Keep::None;
  double share[2] = {0, 0};  // exact rows as a share of the Keys and of the Values of the capacity
  uint32_t sinks = RKV_SINKS;  // that many tokens at the start get the first of these rows, whatever their scores
  Scope scope = Scope::Stream;
  Score score = Score::Error;
  double newest = 0;         // share of the capacity: the newest tokens, whose rows all stay exact
  enum class Free {          // what the memory of codes that do not exist yet holds in the meantime
    Nothing,
    Rows,    // more rows of the same choice
    Newest,  // more of the newest tokens
    Planes,  // more extra bits
  };
  Free free = Free::Nothing;
  // Nested codes (ref::Nested): extra bits, one plane of 128 bits per vector
  // and bit, for as many tokens as there is memory for.
  bool nested = false;
  double planes = 0;         // planes per token and KV head that a full cache has room for
  std::string order = "kvkvkv";  // which planes come first: the first Key bit of every token, then the first Value bit, ...
  bool oldest = false;       // the oldest tokens get them, not the newest
  // > 0: not by age. The heads and streams of a layer share the planes, and
  // each goes where it takes away the most squared error. Errors count
  // relative to the mean of their layer and stream, those of Keys this many
  // times those of Values.
  double by_error = 0;
  // By how much an error in a vector moves the output of its head, to first
  // order, instead of relative to the mean: an error dv of a Value moves it by
  // a |dv|, with a the attention weight of the token, and an error dk of a Key
  // by about a |q| |dk| / d * |v - o|, for dk in no particular direction.
  // by_error is then a factor on top for Keys.
  bool by_output = false;
  bool by_block = false;     // with by_error: the 32 tokens of a block get the same planes, by their mean error
  // With by_error: an error counts age^-fade as much, age being the tokens
  // that came after it. The older a token, the less attention it usually gets.
  double fade = 0;
  // With by_error: planes per token and KV head that a full cache keeps for
  // layer 0 beyond those of the others, which pay for them in equal parts.
  double first = 0;
  // >= 0: everything else stays exact, to see what one layer, or one stream,
  // contributes to the damage.
  int only_layer = -1, only_stream = -1;
  // The other way round: these stay exact, {layer, stream or -1 for both}.
  std::vector<std::pair<int, int>> skip;
  bool touches(uint32_t layer, uint32_t s) const {
    for (const auto& [l, stream] : skip)
      if (int(layer) == l && (stream < 0 || int(s) == stream)) return false;
    return (only_layer < 0 || int(layer) == only_layer) && (only_stream < 0 || int(s) == only_stream);
  }
  // Of the base codes of K and V. 0: that of the 3-bit codes, twice or half of
  // it for a bit less or more, so that the codes of all widths are nested.
  double step[2] = {0, 0};
  // The scale of K and V: the least-squares one (0), the unbiased one (1), or
  // between. The least-squares one makes a vector shorter by its squared error.
  double full[2] = {1, 0};
  // Keys are centered with a mean that turns with RoPE (rope_mean.h).
  bool turn = false;
  // The errors of the Keys' codes have no part along the query that later
  // tokens are expected to have: those of the base code (1), and those of every
  // longer one (2).
  uint32_t aim = 0;
  // > 0: the errors of a token count e^(this times its score), the score being
  // what the expected query gives its Key less the mean Key: in choosing the
  // exact rows, and in choosing who gets the planes.
  double seen = 0, plane_seen = 0;
  bool rope_mean() const { return turn || aim > 0 || seen > 0 || plane_seen > 0; }
  ref::Nested nest(uint32_t s) const {
    const int bits = s == 0 ? q.kbits : q.vbits;
    return {bits, float(step[s] > 0 ? step[s] : std::ldexp(double(RKV_STEP3), 3 - bits))};
  }
};

// "lab:BASE[+OPTION]...". BASE: a profile without a trigger such as
// k3-v3-rot-none-ctrk, or int<b>g32, or kivi<b>. OPTION: w<tokens> (the FP16
// window), top<percent> or pairs<percent> (what stays exact), ktop<percent>
// and vtop<percent> (the same for one stream), new<percent> (the newest
// tokens stay exact), elastic or elasticnew (the memory of codes that do not
// exist yet holds more rows, or more of the newest tokens), int8 (the exact
// rows), sinks<tokens> (at the start, that get a row in any case), head |
// layer | model (who shares the rows; default: the heads of a layer
// and stream), rel | scaled (the score), nest<percent> (nested codes, with
// room for this many extra planes per 100 tokens and KV head in a full
// cache), planes<k and v> (their order), steady (without the memory of codes
// that do not exist yet), oldest, err<weight of Keys> or out<weight of Keys>
// (who gets them), blk (whole blocks of 32 tokens), base<bits>, step<x> (the
// base codes; with a k or a v in front those of one stream), fade<x> (old
// errors count less), first<percent> (more planes for layer 0, fewer for the
// others), kfull<x> and vfull<x> (the scales, 0 to 1), turn, aim or aimall
// (the base code, or all of them), seen<x> and pseen<x>,
// only<layer>, onlyk<layer> or onlyv<layer>, onlyk or
// onlyv for all layers (the rest stays exact), skip<layer>, skipk<layer> or
// skipv<layer>, as often as wanted (these stay exact). False if the spec does
// not start with "lab:"; fails if the rest is wrong.
bool parse_lab(const std::string& spec, LabProfile& out);

// Tokens sealed once the cache holds `len`, with an FP16 window of `window` rows.
uint32_t lab_sealed(uint32_t len, uint32_t window);

// Bytes that a packed cache with this profile would allocate for `capacity`
// tokens and chunks of up to max_chunk tokens, everything included that a
// RescueKvCache allocates (rescue_layout). A kept row costs its elements, its
// scale if INT8, a score of 2 bytes, and its place: the directory's mask and
// base, or 4 bytes for the position of a pair.
uint64_t lab_bytes(const LabProfile& p, const ModelDims& dims, uint32_t capacity, uint32_t max_chunk);

// A vector when it is sealed: its squared error with the base code, its
// squared norm, and for a Key the score that the expected query gives it.
struct Measured {
  float err2, norm2, score = 0;
};

// How many bits each row has under nested codes. By age, every layer and head
// gets the same: the planes are handed out in the profile's order, each to the
// newest tokens first. As the cache fills, the last ones in the order go
// first, those of the oldest tokens before others. By error, see
// LabProfile::by_error. Bits only ever go away.
class Planes {
 public:
  Planes(const LabProfile& p, const ModelDims& dims, uint32_t capacity);
  void reset();
  // Tokens [first, first + n) are new, m as for Keeper::add. weight, for
  // LabProfile::by_output: what a squared error counts, [L][2][H]. Returns the
  // older rows that lost bits, as Keeper::row.
  std::vector<uint32_t> add(uint32_t first, uint32_t n, const Measured* m, const double* weight = nullptr);
  uint32_t bits(uint32_t row) const { return bits_[row]; }
  // Planes per head there is room for.
  uint64_t room(uint32_t sealed) const;

 private:
  std::vector<uint32_t> add_by_age(uint32_t first);
  std::vector<uint32_t> add_by_error(uint32_t first, uint32_t n, const Measured* m, const double* weight);
  LabProfile p_;
  uint32_t L_, H_, T_;
  uint32_t most_;                 // tokens sealed in a full cache
  uint32_t sealed_ = 0;
  std::vector<uint8_t> bits_;     // per row
  std::vector<uint8_t> age_[2];   // by age: per token of a stream
  std::vector<float> err2_;       // by error: per row
  std::vector<std::vector<uint32_t>> holders_;  // per layer: rows with extra bits
  std::vector<double> sum_, count_;             // squared errors per layer and stream
  float value_[2][8] = {};        // what the next plane takes away, over the error of the base code
};

// Which sealed rows stay exact, for every layer, stream (0: K, 1: V), head and
// token. Rows only ever leave the set: a token that was not kept is quantized
// for good, as in a cache that stores each token once. Since the room never
// grows, the rows kept by a score that never changes are the best ones of the
// whole text at every length.
class Keeper {
 public:
  Keeper(const LabProfile& p, const ModelDims& dims, uint32_t capacity);
  void reset();
  // Tokens [first, first + n) of every head, [L][2][H][n]. Returns the rows to
  // quantize now, new ones and older ones that lost their place, as
  // row(l, s, h, t).
  std::vector<uint32_t> add(uint32_t first, uint32_t n, const Measured* m);
  uint32_t row(uint32_t l, uint32_t s, uint32_t h, uint32_t t) const { return ((l * 2 + s) * H_ + h) * T_ + t; }
  bool kept(uint32_t row) const { return kept_[row] != 0; }
  // Rows (or pairs) that a scope of stream s may keep by score once `sealed`
  // tokens are sealed, and the number of newest tokens that stay besides.
  uint64_t room(uint32_t s, uint32_t sealed) const;
  uint32_t newest(uint32_t sealed) const;
  bool keeps_any() const { return p_.keep != LabProfile::Keep::None || p_.newest > 0 || p_.free == LabProfile::Free::Newest; }
  uint32_t most_sealed() const { return most_; }
  SealTotals totals(uint32_t stream) const;

 private:
  size_t scope_of(uint32_t row) const;
  // Bytes per head of the codes of stream s that `sealed` tokens leave unused.
  double free_bytes(uint32_t s, uint32_t sealed) const { return double(most_ - sealed) * 16 * (s == 0 ? p_.q.kbits : p_.q.vbits); }
  LabProfile p_;
  uint32_t L_, H_, T_;
  uint32_t most_ = 0;            // tokens sealed in a full cache
  uint32_t newest_from_ = 0;     // the first of the newest tokens
  std::vector<uint8_t> kept_;    // per row
  std::vector<float> score_;     // per row
  std::vector<std::vector<uint32_t>> set_;  // per scope: rows kept (Pairs: the K rows)
  struct Mean {
    double sum = 0, n = 0;
  };
  std::vector<Mean> mean_;       // squared error per layer and stream
  uint32_t sealed_ = 0;          // tokens
};

}  // namespace rkv::bench
