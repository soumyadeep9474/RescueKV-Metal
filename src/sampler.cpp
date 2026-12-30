#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "error.h"

namespace rkv {

int32_t Sampler::argmax(const float* logits, size_t n) {
  size_t best = 0, nan = 0;
  for (size_t i = 0; i < n; ++i) {
    nan += std::isnan(logits[i]);
    if (logits[i] > logits[best]) best = i;
  }
  if (nan > 0) fatal(std::to_string(nan) + " of " + std::to_string(n) + " logits are NaN");
  if (n == 0 || !std::isfinite(logits[best])) fatal("the largest logit is not a finite number");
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

// The candidates are drawn by falling probability, equal ones by id. With
// top_k they are all sorted at once. Without it they come in bands of logits,
// each sorted when it is needed: there are 150,000 tokens, and sampling seldom
// gets past the first hundred.
int32_t Sampler::sample(const float* logits, size_t n) {
  const int32_t top = argmax(logits, n);  // also checks the logits
  // A temperature so small that the scaled logits overflow is greedy.
  if (c_.temperature <= 0.0f || !std::isfinite(logits[top] / c_.temperature)) return top;
  const float most = logits[top] / c_.temperature, inf = std::numeric_limits<float>::infinity();
  const auto weight = [&](float x) { return std::exp(double(x) - most); };  // softmax before the division
  const auto likelier = [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; };

  float width = 8, end = inf;  // the next band: from most - width up to end
  const auto more = [&] {
    if (end == -inf) return false;
    const float begin = width > 64 ? -inf : most - width;
    const size_t had = buf_.size();
    for (size_t i = 0; i < n; ++i) {
      const float x = logits[i] / c_.temperature;
      if (x >= begin && x < end) buf_.push_back({x, static_cast<int32_t>(i)});
    }
    std::sort(buf_.begin() + had, buf_.end(), likelier);
    end = begin;
    width *= 2;
    return true;
  };
  const auto has = [&](size_t i) {
    while (i >= buf_.size())
      if (!more()) return false;
    return true;
  };

  buf_.clear();
  double total = 0;
  if (c_.top_k > 0 && static_cast<size_t>(c_.top_k) < n) {
    buf_.resize(n);
    for (size_t i = 0; i < n; ++i) buf_[i] = {logits[i] / c_.temperature, static_cast<int32_t>(i)};
    std::partial_sort(buf_.begin(), buf_.begin() + c_.top_k, buf_.end(), likelier);
    buf_.resize(static_cast<size_t>(c_.top_k));
    end = -inf;
    for (const auto& [x, id] : buf_) total += weight(x);
  } else {
    for (size_t i = 0; i < n; ++i) total += weight(logits[i] / c_.temperature);
  }
  if (c_.top_p < 1.0f) {  // the fewest tokens that hold top_p of the probability, and at least one
    double sum = 0;
    size_t k = 0;
    while ((k == 0 || sum < c_.top_p * total) && has(k)) sum += weight(buf_[k++].first);
    buf_.resize(k);
    end = -inf;
    total = sum;
  }
  double r = uniform() * total;
  size_t drawn = 0;
  for (size_t i = 0; has(i); ++i) {
    const double w = weight(buf_[i].first);
    if (w == 0) break;  // rounding left some of r: the last possible token
    drawn = i;
    r -= w;
    if (r <= 0) break;
  }
  return buf_[drawn].second;
}

}  // namespace rkv
