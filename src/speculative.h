// Speculative decoding with the model as its own draft (QuantSpec,
// 2502.10424): a RescueKV cache, which is faster to read, guesses the next
// tokens one after the other, and the FP16 cache checks all guesses in one
// forward. What comes out is what the FP16 cache alone would give.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "kv_cache.h"
#include "sampler.h"

namespace rkv {

class Qwen3;

// An FP16 cache and a RescueKV cache that hold the same tokens. Attention reads
// the first; the second takes the same K and V beside it.
class PairedCache final : public KvCache {
 public:
  // Both must have the same dimensions and capacity.
  PairedCache(Fp16Cache& full, RescueKvCache& draft);
  void reset() override;
  uint32_t capacity() const override { return full_.capacity(); }
  uint32_t length() const override { return full_.length(); }
  void begin_forward(uint32_t pos, uint32_t n) override;
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  bool wants_sync(uint32_t layer) const override { return draft_.wants_sync(layer); }
  void on_sync(uint32_t layer) override { draft_.on_sync(layer); }
  void encode_resume(Cmd& cmd, uint32_t layer) override { draft_.encode_resume(cmd, layer); }
  void end_forward(uint32_t pos, uint32_t n) override;
  uint64_t allocated_bytes() const override { return full_.allocated_bytes() + draft_.allocated_bytes(); }
  uint64_t used_bytes() const override { return full_.used_bytes() + draft_.used_bytes(); }
  std::string describe() const override { return full_.describe() + " with drafts by " + draft_.describe(); }
  std::vector<uint8_t> save() const override;  // not supported
  void restore(const std::vector<uint8_t>& state) override;
  void truncate(uint32_t n) override;
  void write(ByteSink& to) const override;
  void read(ByteSource& from) override;

 private:
  Fp16Cache& full_;
  RescueKvCache& draft_;
};

class Speculator {
 public:
  // Up to this many guesses never reach a sealed block, so a wrong one costs
  // the draft cache nothing.
  static constexpr uint32_t kMostAhead = 31;
  // ahead: guesses per forward of the FP16 cache, at most kMostAhead.
  Speculator(Qwen3& model, PairedCache& pair, RescueKvCache& draft, uint32_t ahead);

  // Runs `id`, which comes after the tokens of the caches, and returns the
  // tokens that follow it, one to `most`: those that sampling from the FP16
  // cache would give. All but the last are in the caches afterwards. Ends
  // after a token for which `last` holds.
  std::vector<int32_t> next(int32_t id, uint32_t most, Sampler& sampler, const std::function<bool(int32_t)>& last);

  double gpu_ms() const { return gpu_ms_; }  // of the last call
  uint64_t guesses() const { return guesses_; }
  uint64_t right() const { return right_; }

 private:
  Qwen3& model_;
  PairedCache& pair_;
  RescueKvCache& draft_;
  uint32_t ahead_;
  double gpu_ms_ = 0;
  uint64_t guesses_ = 0, right_ = 0;
};

}  // namespace rkv
