// KV caches: the FP16 baseline and RescueKV share one interface so the model
// code does not know which one it drives.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../shaders/common.h"
#include "allocator.h"
#include "device.h"

namespace rkv {

struct ModelDims {
  uint32_t n_layer = 0;
  uint32_t n_head = 0;   // query heads
  uint32_t n_kv = 0;     // KV heads
  uint32_t head_dim = 0;
  uint32_t group() const { return n_head / n_kv; }
};

// Split n tokens into at most `target` contiguous partials whose boundaries
// fall on 32-token blocks.
struct PartPlan {
  uint32_t part_tokens = 32;
  uint32_t n_parts = 0;
};
PartPlan plan_parts(uint32_t n_tokens, uint32_t target);

// Activations of one layer for n tokens, all float:
// q, q_att, attn [n][n_head][128]; k, v [n][n_kv][128].
struct LayerIO {
  const MTL::Buffer* q;
  const MTL::Buffer* k;
  const MTL::Buffer* v;
  const MTL::Buffer* q_att;  // scratch for the attention-ready query
  const MTL::Buffer* attn;   // output
};

class KvCache {
 public:
  virtual ~KvCache() = default;
  virtual void reset() = 0;
  virtual uint32_t capacity() const = 0;
  virtual uint32_t length() const = 0;

  // Called before a chunk of n tokens at positions [pos, pos + n) is encoded.
  virtual void begin_forward(uint32_t pos, uint32_t n) { (void)pos; (void)n; }
  // Appends the layer's K and V and writes the attention output of q.
  virtual void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) = 0;
  // When true after encode_layer(layer), the model runs the command buffer,
  // calls on_sync(layer), then encode_resume(layer) on a new command buffer.
  virtual bool wants_sync(uint32_t layer) const { (void)layer; return false; }
  virtual void on_sync(uint32_t layer) { (void)layer; }
  virtual void encode_resume(Cmd& cmd, uint32_t layer) { (void)cmd; (void)layer; }
  // Called after the last command buffer of the chunk completed.
  virtual void end_forward(uint32_t pos, uint32_t n) = 0;

  virtual uint64_t allocated_bytes() const = 0;  // allocatedSize() of every cache buffer
  virtual uint64_t used_bytes() const = 0;       // bytes holding tokens now
  virtual std::string describe() const = 0;

  // Returning to an earlier length: save() captures the state at the current
  // length, restore() returns to it (between forwards). Used to ask several
  // questions after one context. Tokens sealed before save() stay as they
  // are, so this never rewinds past a sealed block.
  virtual std::vector<uint8_t> save() const = 0;
  virtual void restore(const std::vector<uint8_t>& state) = 0;
};

// FP16 baseline: K and V as [layer][kv head][capacity][128] half, not rotated.
class Fp16Cache : public KvCache {
 public:
  Fp16Cache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, uint32_t target_parts = 64);
  ~Fp16Cache() override;

  void reset() override { len_ = 0; }
  uint32_t capacity() const override { return cap_; }
  uint32_t length() const override { return len_; }
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  void end_forward(uint32_t pos, uint32_t n) override { len_ = pos + n; }
  uint64_t allocated_bytes() const override;
  uint64_t used_bytes() const override;
  std::string describe() const override { return "fp16"; }
  std::vector<uint8_t> save() const override;
  void restore(const std::vector<uint8_t>& state) override;

  void set_target_parts(uint32_t p);  // decode partials; grows the buffer when needed
  const Buffer& keys() const { return k_; }
  const Buffer& values() const { return v_; }
  size_t layer_offset(uint32_t layer) const;  // bytes

 protected:
  Device& dev_;
  Allocator& al_;
  ModelDims dims_;
  uint32_t cap_;
  uint32_t len_ = 0;
  uint32_t target_parts_;
  Buffer k_, v_, part_, ppart_;  // part_: decode partials; ppart_: prefill partials
};

// ---- Quantization profile and rescue policy ------------------------------------------

struct QuantProfile {
  int kbits = 3, vbits = 3;  // 3, 4 or 8; 16 leaves the stream in FP16
  bool klloyd = false, vlloyd = false;
  bool rotate = true;
  uint32_t trigger = 1;      // RKV_TRIG_*
  double rho = 0.025;        // pool rows per stream, as a share of heads x capacity
  uint32_t center = 0;       // experiment, not in the spec: bit 0 centers Keys, bit 1 Values
  bool pool8 = false;        // INT8 pool rows (128 bytes + an FP16 scale) instead of FP16
  bool pool() const { return trigger != 0 && rho > 0; }
  std::string name() const;
};
const char* trigger_name(uint32_t trigger);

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

struct SealTotals {
  uint64_t sealed = 0, rescued = 0, overflow = 0;
};

// The FP16 cache with fake quantization: full blocks that leave the hot
// window (32..63 most recent tokens stay exact) are quantized and
// reconstructed in place, or kept when rescued. Attention is the plain FP16
// kernel, so this measures the quantizer and rescue policy without the
// packed format.
class FakeQuantCache : public Fp16Cache {
 public:
  FakeQuantCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, const QuantProfile& p,
                 uint32_t target_parts = 64);
  ~FakeQuantCache() override;

  void reset() override;
  void begin_forward(uint32_t pos, uint32_t n) override;
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  bool wants_sync(uint32_t layer) const override { (void)layer; return calibrating_; }
  void on_sync(uint32_t layer) override;
  void encode_resume(Cmd& cmd, uint32_t layer) override;
  void end_forward(uint32_t pos, uint32_t n) override;
  std::string describe() const override { return "fake-quant " + prof_.name(); }
  std::vector<uint8_t> save() const override;  // not supported: seals overwrite the FP16 rows
  void restore(const std::vector<uint8_t>& state) override;

  using Totals = SealTotals;
  Totals totals(int stream) const;  // summed over layers
  const QuantProfile& profile() const { return prof_; }
  const RescuePolicy& policy() const { return policy_; }
  const RkvCounters* counters() const { return counters_.as<RkvCounters>(); }  // [L][2]
  const RkvTau* taus() const { return tau_.as<RkvTau>(); }                     // [L][2]

 private:
  void encode_seal(Cmd& cmd, uint32_t layer, bool write, bool count);
  QuantProfile prof_;
  RescuePolicy policy_;
  Buffer counters_, tau_, mu_;
  std::vector<uint8_t> calibrated_;  // per layer
  std::vector<uint8_t> mu_ready_;    // per layer
  uint32_t sealed_ = 0, seal_to_ = 0;
  bool calibrating_ = false;
};

// Tokens sealed once a cache holds `len` tokens: whole blocks, leaving
// 32..63 tokens in the hot window.
uint32_t sealed_after(uint32_t len);

// The RescueKV cache (section 5 of the design). Per layer and stream (K, V):
// packed codes [H][T][16 * bits], one FP16 scale per vector, a {mask, base}
// directory entry per block of 32 tokens, an FP16 pool of `slots` rows,
// counters and the rescue threshold. Per layer: the hot window, a ring of 64
// FP16 rows per KV head (row = position & 63). One scratch buffer of
// max_chunk + 64 rows per KV head serves prefill for every layer: the hot
// rows are copied in, the chunk is appended after them, full blocks are
// sealed from it, and the rest goes back to the ring. Stored vectors are
// rotated when the profile rotates. Key centering, when on, subtracts a
// per-head mean of the stored Keys (fixed at the first seal) before
// quantizing; pool and hot rows stay uncentered.
// encode_layer appends, attends (sealed blocks + hot window, or + scratch
// during prefill), then seals, so attention sees a block in FP16 until the
// forward after it fills.
class RescueKvCache : public KvCache {
 public:
  RescueKvCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, const QuantProfile& p,
               uint32_t max_chunk, uint32_t target_parts = 64);
  ~RescueKvCache() override;

  void reset() override;
  uint32_t capacity() const override { return cap_; }
  uint32_t length() const override { return len_; }
  void begin_forward(uint32_t pos, uint32_t n) override;
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  bool wants_sync(uint32_t layer) const override { (void)layer; return calibrating_ || split_pending_; }
  void on_sync(uint32_t layer) override;
  void encode_resume(Cmd& cmd, uint32_t layer) override;
  void end_forward(uint32_t pos, uint32_t n) override;
  uint64_t allocated_bytes() const override;
  uint64_t used_bytes() const override;
  std::string describe() const override { return "rescuekv " + prof_.name(); }

  // Benchmarks: when on, a due seal is left out of encode_layer and encoded
  // by encode_resume after a sync, so it can run in a command buffer of its
  // own and be timed alone (with the copy of the unsealed chunk rows back to
  // the ring, which belongs to it). Off by default; nothing else changes.
  void set_split_seal(bool on) { split_seal_ = on; }
  std::vector<uint8_t> save() const override;
  void restore(const std::vector<uint8_t>& state) override;

  // Simdgroups per seal threadgroup: 32 (one token each, default; falls back
  // to 8 if the pipeline cannot run 1024 threads) or 8 (four tokens each).
  void set_seal_simdgroups(uint32_t sg) { seal_sg_ = sg; }
  void set_target_parts(uint32_t p);  // decode partials over the sealed blocks
  // Decode attention reads the sealed blocks with rkv_attn_map (a block at a
  // time) when there are 1, 2 or 4 query heads per KV head, else with
  // rkv_attn_map_tok (a token at a time). Benchmarks and tests: force the
  // per-token kernel.
  void set_token_attention(bool on) { tok_attn_ = on; }
  bool block_attention() const;

  // Inspection between command buffers (tests, --stats). Vectors are in the
  // stored (rotated) space.
  uint32_t sealed() const { return sealed_; }
  uint32_t sealed_capacity() const { return T_; }
  uint32_t code_bytes(int stream) const;
  bool is_rescued(uint32_t layer, int stream, uint32_t head, uint32_t pos) const;  // pos < sealed()
  void lookup(uint32_t layer, int stream, uint32_t head, uint32_t pos, float* out) const;   // pos < sealed()
  void hot_row(uint32_t layer, int stream, uint32_t head, uint32_t pos, float* out) const;  // sealed() <= pos < length()
  const float* key_mean(uint32_t layer) const;  // [n_kv][128]
  SealTotals totals(int stream) const;          // summed over layers
  const QuantProfile& profile() const { return prof_; }
  const RescuePolicy& policy() const { return policy_; }
  const RkvCounters* counters() const { return counters_.as<RkvCounters>(); }  // [L][2]
  const RkvTau* taus() const { return tau_.as<RkvTau>(); }                     // [L][2]

 private:
  RkvRows ring_rows() const { return {0, RKV_HOT - 1, RKV_HOT, 0}; }
  RkvRows scratch_rows() const { return {sealed_, 0xFFFFFFFFu, scratch_rows_, 0}; }
  size_t ring_off(uint32_t layer) const;
  void encode_copy(Cmd& cmd, uint32_t layer, uint32_t p0, uint32_t count, bool to_scratch);
  void encode_decode_attention(Cmd& cmd, uint32_t layer, uint32_t pos, const LayerIO& io);
  void encode_prefill_attention(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io);
  void encode_seal(Cmd& cmd, uint32_t layer, bool stats_only);
  void encode_scatter(Cmd& cmd, uint32_t layer);
  FnConsts format_consts() const;  // bit widths and levels of K and V, pool row format
  size_t pool_layer_bytes() const; // one layer's pool (shaders/common.h layout)
  Buffer alloc(size_t bytes);

  Device& dev_;
  Allocator& al_;
  ModelDims dims_;
  QuantProfile prof_;
  RescuePolicy policy_;
  uint32_t cap_ = 0;            // tokens, a multiple of 32
  uint32_t T_ = 0;              // sealed-token capacity per KV head
  uint32_t max_chunk_ = 0;
  uint32_t scratch_rows_ = 0;   // rows per KV head of the prefill scratch
  uint32_t target_parts_ = 64;
  uint32_t seal_sg_ = 32;
  uint32_t len_ = 0, sealed_ = 0, seal_to_ = 0;
  uint32_t fwd_pos_ = 0, fwd_n_ = 0;
  bool calibrating_ = false;
  bool split_seal_ = false, split_pending_ = false;
  bool tok_attn_ = false;
  std::vector<uint8_t> calibrated_;  // per layer
  std::vector<uint8_t> mu_ready_;    // per layer
  Buffer kcodes_, vcodes_, kscale_, vscale_, kdir_, vdir_, pool_, hot_k_, hot_v_, scr_k_, scr_v_;
  Buffer counters_, tau_, mu_;
  Buffer part_, ppart_;  // decode and prefill attention partials (not cache memory, as for the FP16 cache)
};

// Encoders shared by the caches and the kernel tests.
struct Fp16AttnCall {
  const MTL::Buffer* q; size_t q_off;
  const MTL::Buffer* k; size_t k_off;
  const MTL::Buffer* v; size_t v_off;
  const MTL::Buffer* part;
  const MTL::Buffer* out; size_t out_off;
  uint32_t n_tokens;
  uint32_t head_stride;
  uint32_t kv_heads;
  uint32_t group;
  uint32_t target_parts;
};
void encode_fp16_attention(Device& dev, Cmd& cmd, const Fp16AttnCall& c);

// Prefill attention launch (mpp_attn.h): threadgroups of RKV_PF_SG simdgroups
// cover RKV_PF_SG * 16 / G positions of one KV head. When that gives fewer
// than kPrefillTargetTg threadgroups (small chunks), the keys are split into
// partitions of at least 512 keys whose partials prefill_merge combines.
constexpr uint32_t kPrefillTargetTg = 160;
struct PrefillPlan {
  uint32_t tg_x = 0;       // threadgroups along the chunk
  uint32_t n_parts = 1;    // key partitions
  uint32_t part_keys = 0;  // keys per partition, a multiple of RKV_PF_NK
};
PrefillPlan plan_prefill(uint32_t n_tok, uint32_t kend, uint32_t kv_heads, uint32_t group);
// Bytes of a partials buffer that fits every plan_prefill result.
size_t prefill_part_bytes(const ModelDims& dims);
// True if this GPU's cooperative tensor layout is the one the fast softmax
// path of mpp_attn.h assumes (checked once per device with a probe kernel).
bool prefill_fast_layout(Device& dev);
// Tests: -1 probes (default), 0 forces the generic path, 1 the fast path.
void force_prefill_layout(int mode);

struct Fp16PrefillCall {
  const MTL::Buffer* q;     // [n_tok][n_q][128], scaled
  const MTL::Buffer* k; size_t k_off;
  const MTL::Buffer* v; size_t v_off;
  const MTL::Buffer* out;   // [n_tok][n_q][128]
  const MTL::Buffer* part;  // prefill_part_bytes()
  uint32_t n_tok, pos0, head_stride, kv_heads, group;
};
void encode_fp16_prefill(Device& dev, Cmd& cmd, const Fp16PrefillCall& c);

}  // namespace rkv
