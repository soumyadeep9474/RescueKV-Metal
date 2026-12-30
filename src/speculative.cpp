#include "speculative.h"

#include <algorithm>

#include "error.h"
#include "qwen3.h"

namespace rkv {

PairedCache::PairedCache(Fp16Cache& full, RescueKvCache& draft) : full_(full), draft_(draft) {
  if (full.capacity() != draft.capacity() || full.length() != draft.length()) fatal("two caches of a pair must be equally long");
}

void PairedCache::reset() {
  full_.reset();
  draft_.reset();
}

void PairedCache::begin_forward(uint32_t pos, uint32_t n) {
  draft_.begin_forward(pos, n);  // the stricter one first: if it refuses, nothing has begun
  full_.begin_forward(pos, n);
}

void PairedCache::encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  full_.encode_layer(cmd, layer, pos, n, io);
  LayerIO only_append = io;
  only_append.attn = nullptr;
  draft_.encode_layer(cmd, layer, pos, n, only_append);
}

void PairedCache::end_forward(uint32_t pos, uint32_t n) {
  full_.end_forward(pos, n);
  draft_.end_forward(pos, n);
}

std::vector<uint8_t> PairedCache::save() const { fatal("a pair of caches keeps no states"); }
void PairedCache::restore(const std::vector<uint8_t>&) { fatal("a pair of caches keeps no states"); }

void PairedCache::truncate(uint32_t n) {
  full_.truncate(n);
  draft_.truncate(n);
}

void PairedCache::write(ByteSink& to) const {
  full_.write(to);
  draft_.write(to);
}

void PairedCache::read(ByteSource& from) {
  try {
    full_.read(from);
    draft_.read(from);
    if (full_.length() != draft_.length()) fatal("the saved cache is damaged: its lengths");
  } catch (...) {
    reset();
    throw;
  }
}

Speculator::Speculator(Qwen3& model, PairedCache& pair, RescueKvCache& draft, uint32_t ahead)
    : model_(model), pair_(pair), draft_(draft), ahead_(ahead) {
  if (ahead > kMostAhead || ahead >= model.max_chunk()) fatal("cannot guess " + std::to_string(ahead) + " tokens ahead");
}

std::vector<int32_t> Speculator::next(int32_t id, uint32_t most, Sampler& sampler, const std::function<bool(int32_t)>& last) {
  const uint32_t pos = pair_.length(), V = model_.cfg().n_vocab;
  if (most == 0 || pos >= pair_.capacity()) fatal("no room for another token");
  const uint32_t ahead = std::min({ahead_, most - 1, pair_.capacity() - pos - 1});
  gpu_ms_ = 0;
  // The guesses use the random numbers that the checks will use after them, so
  // that both draw the same token wherever the two caches nearly agree.
  Sampler guess = sampler;
  std::vector<int32_t> chunk = {id};
  while (chunk.size() <= ahead) {
    model_.forward(draft_, &chunk.back(), 1, 1);
    gpu_ms_ += model_.gpu_ms();
    const int32_t g = guess.sample(model_.logits(), V);
    if (last(g)) break;
    chunk.push_back(g);
  }
  draft_.truncate(pos);

  const uint32_t n = uint32_t(chunk.size());
  model_.forward(pair_, chunk.data(), n, n);
  gpu_ms_ += model_.gpu_ms();
  std::vector<int32_t> out;
  for (uint32_t i = 0; i < n; ++i) {
    out.push_back(sampler.sample(model_.logits() + size_t(i) * V, V));
    if (last(out.back()) || i + 1 == n || out.back() != chunk[i + 1]) break;
  }
  pair_.truncate(pos + uint32_t(out.size()));
  guesses_ += n - 1;
  right_ += out.size() - 1;
  return out;
}

}  // namespace rkv
