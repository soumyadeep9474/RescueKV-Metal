// Configuration of a Qwen3 model, read from GGUF metadata and checked against
// every tensor of the file before anything is allocated.
#pragma once

#include <cstdint>
#include <string>

#include "cache_config.h"

namespace rkv {

class GgufFile;

struct Qwen3Config {
  uint32_t n_layer = 0, n_embd = 0, n_head = 0, n_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
  uint32_t ctx_train = 0;
  float rope_base = 0, eps = 0;
  bool tied_output = false;
  ModelDims dims() const { return {n_layer, n_head, n_kv, head_dim}; }
  std::string describe() const;
  // Bytes of the activation buffers for chunks of max_chunk tokens, with
  // logits for one token.
  uint64_t activation_bytes(uint32_t max_chunk) const;
};

// Fails unless the metadata describes a model this engine runs, and the file
// holds exactly the tensors of that model with the shapes it implies. The
// kernels index memory by these numbers, so nothing may disagree.
Qwen3Config read_qwen3_config(const GgufFile& f);

}  // namespace rkv
