// Qwen3 forward pass on Metal. Every shape and constant comes from the GGUF.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "allocator.h"
#include "device.h"
#include "gguf.h"
#include "kv_cache.h"

namespace rkv {

struct Qwen3Config {
  uint32_t n_layer = 0, n_embd = 0, n_head = 0, n_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
  uint32_t ctx_train = 0;
  float rope_base = 0, eps = 0;
  bool tied_output = false;
  ModelDims dims() const { return {n_layer, n_head, n_kv, head_dim}; }
  std::string describe() const;
};

struct Weight {
  GgufFile::Ref ref;
  uint32_t type = 0;
  uint32_t n_in = 0, n_out = 0;
  uint32_t row_bytes = 0;
};

// Y[n_tok][n_out] = X[n_tok][n_in] * W^T (+ Y): the matrix-vector kernels for
// one token of a Q4_K or Q6_K matrix, else the tensor-op GEMM. Strides in floats.
void encode_matmul(Device& dev, Cmd& cmd, const Weight& w, const MTL::Buffer* x, size_t x_off, uint32_t x_stride,
                   const MTL::Buffer* y, size_t y_off, uint32_t y_stride, uint32_t n_tok, bool accumulate);

class Qwen3 {
 public:
  Qwen3(Device& dev, Allocator& al, GgufFile& f, uint32_t max_chunk = 512);
  ~Qwen3();

  const Qwen3Config& cfg() const { return cfg_; }
  uint32_t max_chunk() const { return max_chunk_; }

  // Runs n <= max_chunk tokens at positions [cache.length(), +n). Computes
  // logits for the last `logits_rows` tokens (0, 1 or n).
  void forward(KvCache& cache, const int32_t* tokens, uint32_t n, uint32_t logits_rows);
  // Runs a whole prompt in chunks; logits of the last token.
  void prefill(KvCache& cache, const std::vector<int32_t>& tokens);
  const float* logits() const { return logits_.as<float>(); }  // [logits_rows][n_vocab]
  const Buffer& logits_buffer() const { return logits_; }

  double gpu_ms() const { return gpu_ms_; }      // GPU time of the last forward()
  int commands() const { return commands_; }     // command buffers of the last forward()

 private:
  void encode_matmul(Cmd& cmd, const Weight& w, const MTL::Buffer* x, size_t x_off, uint32_t x_stride,
                     const MTL::Buffer* y, size_t y_off, uint32_t y_stride, uint32_t n_tok, bool accumulate) {
    rkv::encode_matmul(dev_, cmd, w, x, x_off, x_stride, y, y_off, y_stride, n_tok, accumulate);
  }
  void encode_norm(Cmd& cmd, const Weight& w, const MTL::Buffer* x, size_t x_off, const MTL::Buffer* y, size_t y_off,
                   uint32_t rows, uint32_t n);
  void ensure_logits(uint32_t rows);
  Weight weight(const std::string& name, bool matrix);

  Device& dev_;
  Allocator& al_;
  GgufFile& f_;
  Qwen3Config cfg_;
  uint32_t max_chunk_;

  struct Layer {
    Weight attn_norm, wq, wk, wv, wo, q_norm, k_norm, ffn_norm, wg, wu, wd;
  };
  std::vector<Layer> layers_;
  Weight tok_embd_, out_norm_, out_;

  Buffer tokens_, x_, xn_, q_, k_, v_, q_att_, attn_, g_, u_, inv_freq_, logits_;
  uint32_t logits_cap_rows_ = 0;
  double gpu_ms_ = 0;
  int commands_ = 0;
};

}  // namespace rkv
