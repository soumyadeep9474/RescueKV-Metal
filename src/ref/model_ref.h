// CPU reference for the model kernels: weight dequantization, RMSNorm, RoPE,
// matrix-vector products and a full (slow) Qwen3 forward pass.
#pragma once

#include <cstdint>
#include <vector>

namespace rkv {
class GgufFile;
struct GgufTensor;
}

namespace rkv::ref {

// Dequantizes one row (ne[0] elements) of a weight tensor.
void dequant_row(const GgufFile& f, const GgufTensor& t, uint64_t row, float* out);

void rmsnorm(const float* x, const float* w, int n, float eps, float* out);

// NEOX RoPE on one 128-element head: element i pairs with i + 64.
void rope_neox(float* x, uint32_t pos, const float* inv_freq);
std::vector<float> rope_inv_freq(double base);  // 64 values, computed in double

// y = W x, rows split across threads.
void matvec(const GgufFile& f, const GgufTensor& w, const float* x, float* y);

struct Qwen3Ref {
  explicit Qwen3Ref(const GgufFile& f);
  // Runs the tokens one by one through an exact float cache (K and V rounded
  // to half as the FP16 cache stores them). Returns the last token's logits.
  std::vector<float> forward(const std::vector<int32_t>& tokens);

  const GgufFile& f;
  uint32_t n_layer, n_embd, n_head, n_kv, head_dim, n_ff, n_vocab;
  float eps;
  std::vector<float> inv_freq;
};

}  // namespace rkv::ref
