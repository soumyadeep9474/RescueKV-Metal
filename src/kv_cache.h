// KV caches: the FP16 baseline and RescueKV share one interface so the model
// code does not know which one it drives.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../shaders/common.h"
#include "allocator.h"
#include "cache_config.h"
#include "cache_file.h"
#include "device.h"

namespace rkv {

// Activations of one layer for n tokens, all float:
// q, q_att, attn [n][n_head][128]; k, v [n][n_kv][128].
struct LayerIO {
  const MTL::Buffer* q;
  const MTL::Buffer* k;
  const MTL::Buffer* v;
  const MTL::Buffer* q_att;  // scratch for the attention-ready query
  const MTL::Buffer* attn;   // output; null: RescueKV only takes K and V (speculative.h)
  // Memory whose contents nothing needs until the layer is done: the cache may
  // use it as scratch. Optional; with too little of it, prefill is slower.
  const MTL::Buffer* spare = nullptr;
  size_t spare_bytes = 0;
};

class KvCache {
 public:
  virtual ~KvCache() = default;
  virtual void reset() = 0;
  virtual uint32_t capacity() const = 0;
  virtual uint32_t length() const = 0;

  // Called before a chunk of n tokens at positions [pos, pos + n) is encoded.
  // Fails, and changes nothing, when the chunk does not start at length() or
  // does not fit. If anything fails after it and before end_forward, the
  // cache is half written: it takes no chunk until reset() or restore().
  virtual void begin_forward(uint32_t pos, uint32_t n) = 0;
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
  // are, so this never rewinds past a sealed block. restore() fails if the
  // state comes from another cache, or if tokens it relies on have been
  // overwritten since (after a reset and a refill, for example).
  virtual std::vector<uint8_t> save() const = 0;
  virtual void restore(const std::vector<uint8_t>& state) = 0;

  // Drops the tokens from position n on (between forwards). Attention goes on
  // reading the others exactly as before, with one exception in RescueKV: the
  // up to 31 tokens that are left of a sealed block return to the hot window,
  // rounded to FP16, and are quantized again when their block is full. For
  // uniform codes of 2 to 4 bits that gives the same codes again, for all but
  // unusual vectors. Pool rows of the dropped tokens are free again.
  virtual void truncate(uint32_t n) = 0;

  // The same content in another run of the program (saved_cache.h): write()
  // gives everything the cache holds, read() takes it into a cache of the same
  // model shape and profile. The capacity may differ, if the content fits.
  // read() trusts nothing it is given: it checks all that attention, seals and
  // truncate() rely on, and leaves the cache empty when it fails.
  virtual void write(ByteSink& to) const = 0;
  virtual void read(ByteSource& from) = 0;
};

// Tells whether the rows a saved state relies on are still those it was saved
// with. Every write of units (tokens or blocks) takes a new stamp; a state
// keeps the newest stamp of its time and the random id of its cache.
class FillStamps {
 public:
  explicit FillStamps(size_t units);
  void write(size_t first, size_t count);
  uint64_t id() const { return id_; }
  uint64_t now() const { return now_; }
  bool intact(size_t units, uint64_t then) const;  // units [0, units) unchanged since `then`

 private:
  uint64_t id_, now_ = 0;
  std::vector<uint64_t> at_;
};

// FP16 baseline: K and V as [layer][kv head][capacity][128] half, not rotated.
class Fp16Cache : public KvCache {
 public:
  // target_parts: decode partitions per KV head; 0 for the usual number.
  Fp16Cache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, uint32_t target_parts = 0);

  void reset() override { len_ = 0; open_ = false; }
  uint32_t capacity() const override { return cap_; }
  uint32_t length() const override { return len_; }
  void begin_forward(uint32_t pos, uint32_t n) override;
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  void end_forward(uint32_t pos, uint32_t n) override { len_ = pos + n; open_ = false; }
  uint64_t allocated_bytes() const override;
  uint64_t used_bytes() const override;
  std::string describe() const override { return "fp16"; }
  std::vector<uint8_t> save() const override;
  void restore(const std::vector<uint8_t>& state) override;
  void truncate(uint32_t n) override;
  void write(ByteSink& to) const override;
  void read(ByteSource& from) override;

  const Buffer& keys() const { return k_; }
  const Buffer& values() const { return v_; }
  size_t layer_offset(uint32_t layer) const;  // bytes

 protected:
  // Calls fn(data, bytes) for every row that holds tokens.
  template <class Fn>
  void each_used(Fn fn) const;
  Device& dev_;
  Allocator& al_;
  ModelDims dims_;
  uint32_t cap_;
  uint32_t len_ = 0;
  // For the caches that quantize in place: holds balanced Keys from now on
  // (key_balance.h), and balances the queries of attention.
  void balance_keys(const std::vector<float>& factors);
  bool open_ = false;  // between begin_forward and end_forward
  uint32_t target_parts_;
  FillStamps stamps_;  // per token
  Buffer k_, v_, part_;  // part_: attention partials
  Buffer bal_;
};

// The means of Keys and queries that turn with RoPE (rope_mean.h), for every
// layer of a cache, and what the blocks of tokens are worked with.
class RopeMeans {
 public:
  RopeMeans() = default;  // of a cache without them
  // For blocks 0 .. blocks - 1.
  RopeMeans(Allocator& al, const ModelDims& dims, uint32_t blocks, const std::vector<float>& inv_freq);
  bool on() const { return epochs_ > 0; }
  uint32_t epochs() const { return epochs_; }
  void reset();
  // Takes in the Keys and queries of a forward, [n][heads][128], after RoPE.
  void encode_sums(Device& dev, Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const MTL::Buffer* q, const MTL::Buffer* k) const;
  // For blocks first .. first + n - 1 of every KV head: the mean of the Keys
  // to key, and unless that is null the expected query to query, both
  // [n_kv][stride][128] floats. balance: factors of the layer, or null.
  struct Rows {
    const MTL::Buffer* key;
    size_t key_off;
    const MTL::Buffer* query;
    size_t query_off;
    uint32_t stride;
  };
  void encode_rows(Device& dev, Cmd& cmd, uint32_t layer, uint32_t first, uint32_t n, const Rows& to, bool rotate,
                   const MTL::Buffer* balance, size_t balance_off) const;
  const RkvTurn* turns() const { return turn_.as<RkvTurn>(); }
  const float* means(uint32_t layer) const { return means_.as<float>() + mean_off(layer) / sizeof(float); }  // [n_kv][epochs][2][128]

 private:
  size_t mean_off(uint32_t layer) const { return size_t(layer) * dims_.n_kv * epochs_ * 2 * RKV_D * sizeof(float); }
  ModelDims dims_;
  uint32_t epochs_ = 0;
  Buffer turn_, run_, means_;
};

// The FP16 cache with fake quantization: full blocks that leave the hot
// window (32..63 most recent tokens stay exact) are quantized and
// reconstructed in place, or kept when rescued. Attention is the plain FP16
// kernel, so this measures the quantizer and rescue policy without the
// packed format.
class FakeQuantCache : public Fp16Cache {
 public:
  // facts: as for RescueKvCache.
  FakeQuantCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, const QuantProfile& p,
                 const KeyFacts& facts = {}, uint32_t target_parts = 0);

  void reset() override;
  void begin_forward(uint32_t pos, uint32_t n) override;
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  bool wants_sync(uint32_t layer) const override { (void)layer; return calibrating_; }
  void on_sync(uint32_t layer) override;
  void encode_resume(Cmd& cmd, uint32_t layer) override;
  void end_forward(uint32_t pos, uint32_t n) override;
  std::string describe() const override { return "fake-quant " + prof_.name(); }
  // Not supported: seals overwrite the FP16 rows.
  std::vector<uint8_t> save() const override;
  void restore(const std::vector<uint8_t>& state) override;
  void truncate(uint32_t n) override;
  void write(ByteSink& to) const override;
  void read(ByteSource& from) override;

  using Totals = SealTotals;
  Totals totals(int stream) const;  // summed over layers
  bool is_rescued(uint32_t layer, int stream, uint32_t head, uint32_t pos) const;  // of a sealed token
  uint32_t sealed() const { return sealed_; }
  const QuantProfile& profile() const { return prof_; }
  const RescuePolicy& policy() const { return policy_; }
  const RkvCounters* counters() const { return counters_.as<RkvCounters>(); }  // [L][2]
  const RkvTau* taus() const { return tau_.as<RkvTau>(); }                     // [L][2]

 private:
  void encode_seal(Cmd& cmd, uint32_t layer, bool stats_only, bool count);
  size_t dir_offset(uint32_t layer, int stream) const;  // bytes
  QuantProfile prof_;
  RescuePolicy policy_;
  Buffer counters_, tau_, mu_, keys_;
  Buffer dir_;  // [L][2][n_kv][capacity / 32] {mask, base}, as in the real cache
  std::vector<uint8_t> calibrated_;  // per layer
  std::vector<uint8_t> mu_ready_;    // per layer
  uint32_t sealed_ = 0, seal_to_ = 0;
  bool calibrating_ = false;
};

// The RescueKV cache (section 5 of the design). Per layer and stream (K, V):
// packed codes [H][T][16 * bits], one FP16 scale per vector, a {mask, base}
// directory entry per block of 32 tokens, a pool of `slots` FP16 or INT8
// rows, counters and the rescue threshold. If the profile has further bits,
// they stand where the codes of later tokens will go, and in spare cells
// after the codes of the layer; a table says where, and another has the error
// of every block (planes.h). Per layer: the hot window, a ring of 64
// FP16 rows per KV head (row = position & 63). One scratch buffer of
// max_chunk + 64 rows per KV head serves prefill for every layer: the hot
// rows are copied in, the chunk is appended after them, full blocks are
// sealed from it, and the rest goes back to the ring. Stored vectors are
// rotated when the profile rotates, and Keys balanced before that when it
// says so (key_balance.h). Key centering, when on, subtracts a
// per-head mean of the stored Keys (fixed at the first seal) before
// quantizing; pool and hot rows stay uncentered.
// encode_layer appends, attends (sealed blocks + hot window, or + scratch
// during prefill), then seals, so attention sees a block in FP16 until the
// forward after it fills.
class RescueKvCache : public KvCache {
 public:
  // facts: what the profile needs to know of the model (Qwen3::key_facts).
  RescueKvCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, const QuantProfile& p,
               uint32_t max_chunk, const KeyFacts& facts = {}, uint32_t target_parts = 0);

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
  void truncate(uint32_t n) override;
  void write(ByteSink& to) const override;
  void read(ByteSource& from) override;

  // How decode attention reads the sealed blocks. Int8: rkv_attn_int8, on the
  // matrix units; needs uniform levels and the measured tensor layout. Block:
  // rkv_attn_map; needs uniform levels and 1, 2 or 4 query heads per KV head.
  // Token: rkv_attn_map_tok, for everything. The first that can is used.
  // Benchmarks and tests: start the search at another.
  enum class DecodeKernel { Int8, Block, Token };
  void prefer_decode_kernel(DecodeKernel k) { first_kernel_ = k; }
  DecodeKernel decode_kernel() const;

  // Inspection between command buffers (tests, --stats). Vectors are as they
  // are stored: balanced and rotated.
  uint32_t sealed() const { return sealed_; }
  uint32_t sealed_capacity() const { return T_; }
  uint32_t code_bytes(int stream) const;
  // The code of a token with all bits it has now; returns their number. pos < sealed().
  int code(uint32_t layer, int stream, uint32_t head, uint32_t pos, uint8_t* out) const;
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
  size_t ring_off(uint32_t layer) const;  // bytes: the layer's hot window
  size_t mean_off(uint32_t layer) const;  // bytes: the layer's Key means
  void encode_copy(Cmd& cmd, uint32_t layer, uint32_t p0, uint32_t count, bool to_scratch);
  void encode_decode_attention(Cmd& cmd, uint32_t layer, uint32_t pos, const LayerIO& io);
  void encode_prefill_attention(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io);
  // Binds codes, scales, directories (K, V each) and the pool of a layer at
  // index .. index + 6, and its planes at 14 .. 16 if it can have some.
  void bind_sealed(Cmd& cmd, uint32_t index, uint32_t layer) const;
  uint8_t* cell(uint32_t layer, uint32_t c) const { return codes_.as<uint8_t>() + layer * lay_.codes_layer + c * kCellBytes; }
  uint32_t* cells(uint32_t layer) const { return cells_.as<uint32_t>() + layer * shape_.entries(); }
  float* errors(uint32_t layer) const { return errors_.as<float>() + size_t(layer) * 2 * shape_.heads * shape_.blocks; }
  void make_room(uint32_t blocks);  // moves and drops planes before these blocks are sealed
  // Calls fn(cell) for every plane, in the order of layers, streams, heads, blocks.
  template <class Fn>
  void each_plane(Fn fn) const;
  void write_planes(ByteSink& to) const;
  void read_planes(ByteSource& from);
  void encode_seal(Cmd& cmd, uint32_t layer, bool stats_only);
  void encode_scatter(Cmd& cmd, uint32_t layer);
  FnConsts format_consts() const;  // bit widths and levels of K and V, pool row format
  void start_over();  // forgets what the seals have learned from the text, and all planes
  void unseal(uint32_t first, uint32_t n);
  void pace();        // thresholds for the pool rows and the capacity that are left
  // Calls fn(data, bytes) for everything that holds tokens: codes, scales,
  // directories, pool rows and hot rows.
  template <class Fn>
  void each_used(Fn fn) const;
  void check_content() const;  // fails if anything read from outside is wrong

  Device& dev_;
  Allocator& al_;
  ModelDims dims_;
  QuantProfile prof_;
  RescueLayout lay_;
  RescuePolicy policy_;
  uint32_t cap_ = 0;            // tokens, a multiple of 32
  uint32_t T_ = 0;              // sealed-token capacity per KV head
  uint32_t max_chunk_ = 0;
  uint32_t scratch_rows_ = 0;   // rows per KV head of the prefill scratch
  uint32_t target_parts_ = 0;
  uint32_t len_ = 0, sealed_ = 0, seal_to_ = 0;
  uint32_t fwd_pos_ = 0, fwd_n_ = 0;
  bool open_ = false;           // between begin_forward and end_forward
  bool calibrating_ = false;
  bool split_seal_ = false, split_pending_ = false;
  DecodeKernel first_kernel_ = DecodeKernel::Int8;
  std::vector<uint8_t> calibrated_;  // per layer
  std::vector<uint8_t> mu_ready_;    // per layer
  FillStamps stamps_;                // per sealed block
  Buffer codes_, kscale_, vscale_, kdir_, vdir_, pool_, hot_k_, hot_v_, scr_k_, scr_v_;
  Buffer counters_, tau_, mu_, bal_, keys_;
  // Further bits, if the profile has them (planes.h).
  PlaneShape shape_;
  RkvSteps steps_{};
  std::vector<PlaneBook> books_;     // for the threads that share the layers
  Buffer cells_, errors_, errs_;
  Buffer part_, query8_;  // working memory of attention, not cache memory (as for the FP16 cache)
};

// Encoders shared by the caches and the kernel tests.

// A seal of blocks of one layer: where its buffers are, {K, V} each, with byte
// offsets. The kernels (rescuekv_append.metal) name the layouts.
struct SealCall {
  struct At {
    const MTL::Buffer* buf = nullptr;
    size_t off = 0;
  };
  At src[2], codes[2], scale[2], dir[2];
  At pool, counters, tau, mean, keys;
  At cells, errs, error;  // planes, if the format has them: PlaneShape's table, the errors of the seal, those of all blocks
  RkvSealArgs args{};
};
// format: bit widths and levels of K and V, pool row format. stats_only fills
// the histogram and writes nothing else.
void encode_seal_passes(Device& dev, Cmd& cmd, FnConsts format, uint32_t trigger, bool stats_only, const SealCall& c);
// The second pass alone.
void encode_assign(Device& dev, Cmd& cmd, const SealCall& c);
// A seal by fake quantization (fakequant.metal): no codes, scales or pool, and
// the vectors in src are overwritten. fc also holds the rotation, the trigger
// and stats_only.
void encode_fake_seal(Device& dev, Cmd& cmd, const FnConsts& fc, bool stats_only, const SealCall& c);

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

// True if this GPU lays out its cooperative tensors as measured on the M5
// (checked once per device with a probe kernel): those of prefill attention,
// for the fast softmax path of mpp_attn.h, and those of rkv_attn_int8.
bool prefill_fast_layout(Device& dev);
bool decode_int8_layout(Device& dev);
// Tests: -1 probes (default), 0 takes the paths for another layout, 1 those
// for the measured one.
void force_tensor_layout(int mode);

struct Fp16PrefillCall {
  const MTL::Buffer* q;     // [n_tok][n_q][128], scaled
  const MTL::Buffer* k; size_t k_off;
  const MTL::Buffer* v; size_t v_off;
  const MTL::Buffer* out;   // [n_tok][n_q][128]
  const MTL::Buffer* part;  // partials; its size limits the key partitions
  uint32_t n_tok, pos0, head_stride, kv_heads, group;
  uint32_t q0 = 0;   // first query head of the launch
  uint32_t n_q = 0;  // query heads per token in q and out; 0: kv_heads * group
};
void encode_fp16_prefill(Device& dev, Cmd& cmd, const Fp16PrefillCall& c);

}  // namespace rkv
