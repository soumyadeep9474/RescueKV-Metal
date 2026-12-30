// Qwen3 forward pass on Metal. Every shape and constant comes from the GGUF.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include "allocator.h"
#include "device.h"
#include "gguf.h"
#include "kv_cache.h"
#include "qwen3_config.h"
#include "weights.h"

namespace rkv {

struct Weight {
  WeightBuffers::Ref ref;
  uint32_t type = 0;
  uint32_t n_in = 0, n_out = 0;
  uint32_t row_bytes = 0;
};

// The input [n_tok][n_in] of matrix products. The matrix-vector kernels read x;
// the GEMM runs on the matrix units and reads h, the same values as half.
// Half ends at 65,504. If x may exceed that, scale holds a power of two per
// token that keeps h in range (encode_swiglu writes them); the product is the
// same as without.
struct MatmulInput {
  const MTL::Buffer* x;
  size_t x_off;
  const MTL::Buffer* h;
  const MTL::Buffer* scale = nullptr;
};

// True if encode_matmul runs the GEMM: always, except for one token of a Q4_K
// or Q6_K matrix.
bool uses_gemm(const Weight& w, uint32_t n_tok);

// Writes in.h from in.x: once for all the products that share the input, and
// only needed if one of them uses the GEMM.
void encode_to_half(Device& dev, Cmd& cmd, const MatmulInput& in, uint32_t n_tok, uint32_t n_in);

// Y[n_tok][n_out] = X * W^T (+ Y), with y_stride floats between rows of Y.
void encode_matmul(Device& dev, Cmd& cmd, const Weight& w, const MatmulInput& in, const MTL::Buffer* y, size_t y_off,
                   uint32_t y_stride, uint32_t n_tok, bool accumulate);

// g[n_tok][n] = silu(g) * u, and the scale of each token for MatmulInput.
void encode_swiglu(Device& dev, Cmd& cmd, const MTL::Buffer* g, const MTL::Buffer* u, size_t u_off,
                   const MTL::Buffer* scale, uint32_t n_tok, uint32_t n);

class Qwen3 {
 public:
  // Checks the file (read_qwen3_config) before it allocates anything. The
  // file must outlive the model.
  Qwen3(Device& dev, Allocator& al, const GgufFile& f, uint32_t max_chunk = 512);

  const Qwen3Config& cfg() const { return cfg_; }
  uint32_t max_chunk() const { return max_chunk_; }

  // Runs n <= max_chunk tokens at positions [cache.length(), +n). Computes
  // logits for the last `logits_rows` tokens (0, 1 or n).
  void forward(KvCache& cache, const int32_t* tokens, uint32_t n, uint32_t logits_rows);
  // Runs a whole prompt in chunks; logits of the last token.
  void prefill(KvCache& cache, const std::vector<int32_t>& tokens);
  const float* logits() const { return logits_.as<float>(); }  // [logits_rows][n_vocab]
  const Buffer& logits_buffer() const { return logits_; }

  // What a cache with this profile needs to know of the model. The factors of
  // balanced Keys only if it has them.
  KeyFacts key_facts(const QuantProfile& p) const;

  double gpu_ms() const { return gpu_ms_; }      // GPU time of the last forward()
  int commands() const { return commands_; }     // command buffers of the last forward()

 private:
  // y = x W^T (+ y) for every (W, y) of `products`, all with the same input.
  struct Product {
    const Weight& w;
    const Buffer& y;
    size_t y_off = 0;
  };
  void encode_products(Cmd& cmd, const Buffer& x, std::initializer_list<Product> products, uint32_t n_tok,
                       bool accumulate, const MTL::Buffer* scale = nullptr);
  void encode_norm(Cmd& cmd, const Weight& w, const MTL::Buffer* x, size_t x_off, const MTL::Buffer* y, size_t y_off,
                   uint32_t rows, uint32_t n);
  void ensure_logits(uint32_t rows);
  Weight weight(const std::string& name) const;

  Device& dev_;
  Allocator& al_;
  const GgufFile& f_;
  Qwen3Config cfg_;
  WeightBuffers weights_;
  uint32_t max_chunk_;

  struct Layer {
    Weight attn_norm, wq, wk, wv, wo, q_norm, k_norm, ffn_norm, wg, wu, wd;
  };
  std::vector<Layer> layers_;
  Weight tok_embd_, out_norm_, out_;

  Buffer tokens_, x_, xn_, q_, k_, v_, q_att_, attn_, h_scale_, half_in_, inv_freq_, logits_;
  Buffer ffn_;  // both products of the feed-forward layer, the gate first; spare memory during attention
  uint32_t logits_cap_rows_ = 0;
  double gpu_ms_ = 0;
  int commands_ = 0;
  mutable std::vector<float> key_balance_;  // once asked for
};

}  // namespace rkv
