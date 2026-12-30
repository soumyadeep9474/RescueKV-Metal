// Token sampling from a row of logits on the CPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace rkv {

struct SamplerConfig {
  float temperature = 0.0f;  // 0: greedy
  int top_k = 0;             // 0: off
  float top_p = 1.0f;        // 1: off
  uint64_t seed = 1;
};

// argmax and sample fail if a logit is NaN or the largest is infinite: a
// broken model or cache must not turn into plausible text.
class Sampler {
 public:
  explicit Sampler(SamplerConfig c = {}) : c_(c), state_(c.seed) {}
  int32_t sample(const float* logits, size_t n);

  static int32_t argmax(const float* logits, size_t n);
  static double logsumexp(const float* logits, size_t n);
  // log p(id) under softmax(logits)
  static double logprob(const float* logits, size_t n, int32_t id) { return logits[id] - logsumexp(logits, n); }

 private:
  double uniform();
  SamplerConfig c_;
  uint64_t state_;
  std::vector<std::pair<float, int32_t>> buf_;  // candidates: scaled logit and id
};

}  // namespace rkv
