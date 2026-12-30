// Geometry of the KV caches, the quantization profile and the rescue policy:
// everything about the caches that needs no GPU, so it builds and is tested
// on any machine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../shaders/common.h"
#include "planes.h"
#include "ref/quant_ref.h"

namespace rkv {

struct ModelDims {
  uint32_t n_layer = 0;
  uint32_t n_head = 0;   // query heads
  uint32_t n_kv = 0;     // KV heads
  uint32_t head_dim = 0;
  uint32_t group() const { return n_head / n_kv; }
};

// What a cache can use of the model besides its shape (Qwen3::key_facts).
struct KeyFacts {
  std::vector<float> balance;   // the factors of balanced Keys, [n_layer][n_kv][128] (key_balance.h)
  std::vector<float> inv_freq;  // radians per token of the 64 pairs of elements that RoPE turns (rope_mean.h)
};

// Largest capacity the 32-bit positions and row indices are checked for.
constexpr uint32_t kMaxCapacity = 1u << 22;

// ---- Attention launches --------------------------------------------------------------

// Decode: n tokens in contiguous partitions, one simdgroup and one partial per
// KV head each. The boundaries fall on blocks of 32 tokens.
struct PartPlan {
  uint32_t part_tokens = 32;
  uint32_t n_parts = 0;
};
// At most `target` partitions.
PartPlan plan_parts(uint32_t n_tokens, uint32_t target);
// The fastest number for the kernels in plain floating point, measured on the
// M5: that of the FP16 cache only waits for memory, those of RescueKV compute
// more.
constexpr uint32_t fp16_parts(uint32_t n_tokens) { return n_tokens < 2560 ? 20 : 16; }
constexpr uint32_t kFloatParts = 64;
// For rkv_attn_int8. A partition never exceeds RKV_INT8_PART tokens, so there
// may be more than `target`. target 0: the fastest plan, measured from 256 to
// 64K tokens, where more partitions keep more cores busy but take longer to
// merge: 32 up to 4K tokens, then partitions of 128 tokens times the cube root
// of n_tokens / 4K.
PartPlan plan_int8(uint32_t n_tokens, uint32_t target);
// Partials per query head that decode attention over up to `tokens` sealed
// tokens may need, with any kernel, the hot window included.
uint32_t most_decode_parts(uint32_t tokens, uint32_t target);

// Prefill attention launch (mpp_attn.h) over kv_heads KV heads: threadgroups
// of `simdgroups` simdgroups cover simdgroups * (16 / G) positions of one KV
// head. The keys may be split into partitions, whose partials prefill_merge
// combines: the last threadgroups of a launch leave GPU cores idle, less so if
// there are more and smaller ones, but every partition writes and merges one
// more partial per query row. On the M5, five partitions of at least 8 keys
// per simdgroup of the launch are within a few percent of the best split.
constexpr uint32_t kPrefillParts = 5;
struct PrefillPlan {
  uint32_t tg_x = 0;       // threadgroups along the chunk
  uint32_t n_parts = 1;    // key partitions
  uint32_t part_keys = 0;  // keys per partition, a multiple of RKV_PF_NK
};
// part_bytes: size of the partials buffer, which the launch must fit in.
PrefillPlan plan_prefill(uint32_t n_tok, uint32_t kend, uint32_t kv_heads, uint32_t group, uint32_t simdgroups,
                         size_t part_bytes);
// A chunk of this many tokens or more reads each tile so often that RescueKV
// first writes the rows it attends to as FP16, one or a few KV heads at a time
// (rkv_unpack), and runs the FP16 kernel on them.
constexpr uint32_t kUnpackTokens = 256;
// Bytes of the rescue keys of a seal of `tokens` tokens per KV head.
size_t seal_key_bytes(const ModelDims& dims, uint32_t tokens);
// Bytes for the partials of prefill: kPrefillParts partitions of 128 tokens.
// Longer chunks get fewer partitions, and gain less from them.
size_t prefill_part_bytes(const ModelDims& dims);
// The operands and head constants of rkv_attn_int8 for one token: rows
// [KV heads x sets][16][128] int8, then an RkvQuery8 per query head.
size_t query8_row_bytes(const ModelDims& dims);
size_t query8_bytes(const ModelDims& dims);
// Query heads per KV head that prefill attention can tile: 1 to 16. Those that
// divide 16 leave no row of a tile unused.
bool prefill_group_ok(uint32_t group);

// ---- Quantization profile and rescue policy ------------------------------------------

struct QuantProfile {
  int kbits = 3, vbits = 3;  // 2, 3, 4 or 8; 16 leaves the stream in FP16
  bool klloyd = false, vlloyd = false;
  bool rotate = true;
  uint32_t trigger = 1;      // RKV_TRIG_*
  double rho = 0.025;        // pool rows per stream, as a share of heads x capacity
  uint32_t center = 0;       // experiment, not in the spec: bit 0 centers Keys, bit 1 Values
  bool pool8 = false;        // INT8 pool rows (128 bytes + an FP16 scale) instead of FP16
  bool vunbiased = false;    // Values with the unbiased scale, as Keys always have it, instead of the least-squares one
  bool kfix = false;         // attention takes the noise of the codes of the Keys out of the scores (RkvNoise)
  bool balanced = false;     // Keys and queries are balanced before the rotation (key_balance.h)
  // Further bits while the cache is not full (planes.h): up to kmore for a
  // block of Keys and vmore for one of Values. A full cache keeps room for
  // `spare` planes per block and KV head. key_weight: what the error of a
  // block of Keys counts, against 1 for one of Values, each over the mean of
  // its layer and stream. fade: the weight falls with the age of the block
  // (PlaneShape).
  uint32_t kmore = 0, vmore = 0;
  double spare = 0;
  double key_weight = 1;
  double fade = 0;
  bool planes() const { return kmore + vmore > 0; }
  ref::Scale scale(uint32_t s) const { return s == 0 || vunbiased ? ref::Scale::Unbiased : ref::Scale::LeastSquares; }
  ref::Nested nested(uint32_t s) const;  // the codes of the Keys (0) or Values (1), if their levels are uniform
  bool pool() const { return trigger != 0 && rho > 0; }
  std::string name() const;
  // Every field that changes what a cache stores, as one line of text.
  std::string key() const;
};
const char* trigger_name(uint32_t trigger);
// A profile by its name: fields with dashes between them, such as
// k3-v3-rot-l2-5-int8-ctrk, the default. k<bits>[lm] and v<bits>[lm], with lm
// for Lloyd-Max levels; rot | norot; a trigger none | l2 | norm | rand; the
// size of the pool in percent; int8 for INT8 pool rows; ctrk for centered Keys
// (ctr and ctrv, for both or Values, are experiments); unbv for the unbiased
// scale of the Values; bal for balanced Keys. For further bits
// (planes.h): more<K bits>.<V bits>, spare<planes per 100 blocks and KV head
// that a full cache keeps>, weight<of the Keys>, fade<exponent of the age>.
// Fails on anything else; `option` starts the message.
QuantProfile profile_by_name(const std::string& name, const std::string& option = "profile");

// Sets the per-layer, per-stream threshold tau from the seal histograms.
// Sinks (the first 32 tokens) count in the budget. tau is the quantile of
// the histogram (all tokens sealed so far) that spreads what is left of 90%
// of the pool over the capacity still unsealed. This paces the budget: if
// earlier tokens took more than their share, later ones get less, so a drift
// of the error distribution cannot overflow the pool, and the last 10% of
// the rows absorbs bursts within one seal.
class RescuePolicy {
 public:
  void init(const QuantProfile& p, uint32_t n_kv, uint32_t capacity);
  uint32_t slots() const { return slots_; }  // pool rows per layer and stream
  double rate() const { return rate_; }      // target share of non-sink tokens with an empty pool
  bool needs_histogram() const;              // L2 and small-norm triggers
  bool from_top() const;                     // rescue large metrics (L2) or small (norm)
  RkvTau initial() const;                    // before calibration: no triggered rescue
  // After a stats-only pass in the coarse range: tau for the first real seal,
  // then a fine range around the median; clears the histogram. False if the
  // histogram is still empty.
  bool calibrate(RkvCounters& c, RkvTau& t) const;
  // Between command buffers, with `sealed` tokens per head sealed so far.
  double paced_rate(const RkvCounters& c, uint32_t sealed) const;
  void update(const RkvCounters& c, RkvTau& t, uint32_t sealed) const;

 private:
  QuantProfile p_;
  uint32_t slots_ = 0, n_kv_ = 0, cap_ = 0;
  double rate_ = 0;
};

// What the book of the planes of a layer works with, for blocks of `sealed`
// tokens per KV head, and what the kernels multiply the scales with.
PlaneShape plane_shape(const QuantProfile& p, const ModelDims& dims, uint32_t sealed);
RkvSteps plane_steps(const QuantProfile& p);
RkvNoise key_noise(const QuantProfile& p);

// Sums of the seal counters over layers.
struct SealTotals {
  uint64_t sealed = 0, rescued = 0, overflow = 0;
  uint64_t nonfinite = 0;  // vectors with a NaN or an infinity
};

// Tokens sealed once a cache holds `len` tokens: whole blocks, leaving
// 32..63 tokens in the hot window.
uint32_t sealed_after(uint32_t len);

// ---- Memory ----------------------------------------------------------------------------

// The capacity a cache gets when asked for `capacity` tokens: whole blocks of
// 32. Fails if the head grouping or the capacity is not supported.
uint32_t cache_capacity(const ModelDims& dims, uint32_t capacity);

// Byte sizes of the buffers of a RescueKvCache. The cache allocates exactly
// these, so a context can be checked against the memory before it does.
struct RescueLayout {
  uint32_t cap = 0;           // capacity in tokens, a multiple of 32
  uint32_t T = 0;             // sealed tokens per KV head at that capacity
  uint32_t scratch_rows = 0;  // rows per KV head of the prefill scratch
  uint32_t slots = 0;         // pool rows per layer and stream
  // The codes of a layer: those of the Keys, of the Values, and the spare
  // cells of its planes.
  size_t kcodes_layer = 0, vcodes_layer = 0, codes_layer = 0;
  size_t codes = 0, kscale = 0, vscale = 0, kdir = 0, vdir = 0;
  size_t cells = 0, errors = 0;  // planes: where they are, and the error of every block
  size_t errs = 0;               // planes: the errors of the vectors of one seal
  size_t pool_layer = 0, pool = 0;
  size_t hot = 0, scratch = 0;  // per stream
  size_t counters = 0, tau = 0, mu = 0, balance = 0;
  size_t keys = 0;              // rescue keys of one seal
  // Working memory of attention, not cache: the partials (prefill and decode
  // never run together, so they share it) and the integer query.
  size_t part = 0, query8 = 0;
  uint64_t cache_bytes() const;
  uint64_t total_bytes() const { return cache_bytes() + part + query8; }
};
// Fails if the profile, the head grouping or the capacity is not supported.
// target_parts: decode partitions, 0 for the usual ones.
RescueLayout rescue_layout(const ModelDims& dims, uint32_t capacity, const QuantProfile& p, uint32_t max_chunk,
                           uint32_t target_parts = 0);
// The partials buffer of an FP16 cache, and the total of the cache with it.
size_t fp16_part_bytes(const ModelDims& dims, uint32_t target_parts = 0);
uint64_t fp16_cache_bytes(const ModelDims& dims, uint32_t capacity, uint32_t target_parts = 0);

}  // namespace rkv
