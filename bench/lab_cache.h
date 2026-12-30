// The FP16 cache with an experimental quantizer: tokens that leave the FP16
// window are replaced in place by what a packed cache would give back, or stay
// exact if the profile keeps them. Attention is the plain FP16 kernel, so this
// measures quality only; allocated_bytes() is what a packed cache would need.
//
// Everything is sealed at the end of a forward, all layers at once, and the
// choice of what stays exact is made on the CPU in between (lab_profile.h).
#pragma once

#include <memory>
#include <string>

#include "kv_cache.h"
#include "lab_profile.h"
#include "qwen3.h"

namespace rkv::bench {

class LabCache : public Fp16Cache {
 public:
  // facts: as for RescueKvCache.
  LabCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, const LabProfile& p, uint32_t max_chunk,
           const KeyFacts& facts = {});

  void reset() override;
  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override;
  void end_forward(uint32_t pos, uint32_t n) override;
  uint64_t allocated_bytes() const override { return packed_bytes_; }
  std::string describe() const override { return prof_.spec; }
  // Not supported: sealing overwrites the FP16 rows.
  std::vector<uint8_t> save() const override;
  void restore(const std::vector<uint8_t>& state) override;
  void truncate(uint32_t n) override;
  void write(ByteSink& to) const override;
  void read(ByteSource& from) override;

  uint32_t sealed() const { return sealed_; }
  SealTotals totals(int stream) const;
  const Keeper& keeper() const { return keeper_; }
  const Planes& planes() const { return planes_; }

  // What the blocks of a layer are worked with, [n_kv][capacity / 32][128]
  // (LabProfile::rope_mean).
  const float* block_means(uint32_t layer) const { return block_mean_.as<float>() + row_off(layer, 0) / sizeof(float); }
  const float* block_queries(uint32_t layer) const { return block_query_.as<float>() + row_off(layer, 0) / sizeof(float); }

 private:
  size_t row_off(uint32_t layer, uint32_t block) const {
    return (size_t(layer) * dims_.n_kv * (cap_ / RKV_BLOCK) + block) * RKV_D * sizeof(float);
  }
  void seal(uint32_t first, uint32_t n);
  // Binds the mean and the expected queries of a stream for a kernel.
  void bind_means(Cmd& cmd, uint32_t s) const;
  FnConsts format() const;
  LabNestArgs nest_args(uint32_t s, uint32_t first, uint32_t n) const;
  // What a squared error counts, for LabProfile::by_output: [L][2][H].
  std::vector<double> output_weights() const;
  // Runs a kernel over the listed rows of both streams.
  void run_rows(Cmd& cmd, const char* kernel, const std::vector<uint32_t> (&list)[2], Buffer& rows, LabArgs a);
  LabProfile prof_;
  Keeper keeper_;
  Planes planes_;
  uint64_t packed_bytes_;
  Buffer mu_;       // [2][L][H][128], Keys first
  Buffer measured_; // [2][L][H][n] {squared error, squared norm}
  Buffer rows_[3];  // rows to quantize, new rows that stay (for INT8), rows to shorten; each Keys first
  Buffer bits_, code_;  // nested codes, [2][L][H][capacity]: bits, LabCode
  Buffer power_;        // by_output: [L][H] squared norms of the queries of this forward
  std::vector<double> query2_, value2_;  // sums of squared norms so far, [L][H]
  double queries_ = 0;                   // tokens
  uint32_t sealed_ = 0;
  bool have_mean_ = false;
  RopeMeans rope_;                   // of a profile that needs them
  Buffer block_mean_, block_query_;  // [L][H][capacity / 32][128]
};

// A cache for a profile spec: "fp16", a RescueKV profile, or "lab:...".
std::unique_ptr<KvCache> make_cache(Device& dev, Allocator& al, const Qwen3& model, uint32_t capacity, const std::string& spec,
                                    uint32_t max_chunk);
// GPU memory it takes, partials included. An experimental cache needs that of
// the FP16 cache, whatever the size of the packed cache it stands for.
uint64_t cache_memory(const ModelDims& dims, uint32_t capacity, const std::string& spec, uint32_t max_chunk);
// Fails unless every spec is one of these. For before a results file is made.
void check_specs(const std::vector<std::string>& specs);
// What the spec is called in results.
std::string spec_name(const std::string& spec);

}  // namespace rkv::bench
