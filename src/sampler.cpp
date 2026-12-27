#include "sampler.h"

#include <algorithm>
#include <cmath>

namespace rkv {

int32_t Sampler::argmax(const float* logits, size_t n) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (logits[i] > logits[best]) best = i;
  return static_cast<int32_t>(best);
}

double Sampler::logsumexp(const float* logits, size_t n) {
  double mx = logits[0];
  for (size_t i = 1; i < n; ++i) mx = std::max(mx, double(logits[i]));
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += std::exp(double(logits[i]) - mx);
  return mx + std::log(s);
}

double Sampler::uniform() {
  uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return (z >> 11) * 0x1.0p-53;
}

int32_t Sampler::sample(const float* logits, size_t n) {
  if (c_.temperature <= 0.0f) return argmax(logits, n);
  buf_.resize(n);
  for (size_t i = 0; i < n; ++i) buf_[i] = {logits[i] / c_.temperature, static_cast<int32_t>(i)};
  size_t keep = n;
  if (c_.top_k > 0 && static_cast<size_t>(c_.top_k) < n) keep = static_cast<size_t>(c_.top_k);
  std::partial_sort(buf_.begin(), buf_.begin() + keep, buf_.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  buf_.resize(keep);
  const double mx = buf_[0].first;
  double total = 0;
  std::vector<double> p(keep);
  for (size_t i = 0; i < keep; ++i) total += p[i] = std::exp(buf_[i].first - mx);
  if (c_.top_p < 1.0f) {
    double cum = 0;
    size_t k = 0;
    for (; k < keep; ++k) {
      cum += p[k] / total;
      if (cum >= c_.top_p) { ++k; break; }
    }
    keep = std::max<size_t>(1, std::min(k, keep));
    total = 0;
    for (size_t i = 0; i < keep; ++i) total += p[i];
  }
  double r = uniform() * total;
  for (size_t i = 0; i < keep; ++i) {
    r -= p[i];
    if (r <= 0) return buf_[i].second;
  }
  return buf_[keep - 1].second;
}

}  // namespace rkv
