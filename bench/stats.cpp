#include "stats.h"

#include <algorithm>
#include <cmath>

#include "bench_util.h"
#include "error.h"

namespace rkv::bench {

namespace {

constexpr double kZ95 = 1.959963984540054;  // two-sided 95% of the normal distribution

// The q-quantile of sorted values.
double sorted_quantile(const std::vector<double>& v, double q) {
  const double at = q * double(v.size() - 1);
  const size_t i = static_cast<size_t>(at);
  if (i + 1 >= v.size()) return v.back();
  return v[i] + (at - double(i)) * (v[i + 1] - v[i]);
}

}  // namespace

double quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return sorted_quantile(v, q);
}

Interval bootstrap(size_t units, size_t block, const Statistic& stat, uint64_t seed, size_t resamples) {
  if (units == 0 || units > UINT32_MAX || block == 0 || resamples < 2) fatal("bootstrap: nothing to resample");
  std::vector<uint32_t> all(units);
  for (size_t i = 0; i < units; ++i) all[i] = static_cast<uint32_t>(i);
  Interval r;
  r.point = stat(all);
  std::vector<double> v(resamples);
  // Batches, so that each thread fills one list of indices again and again.
  constexpr size_t kBatch = 100;
  parallel_for((resamples + kBatch - 1) / kBatch, [&](size_t b) {
    std::vector<uint32_t> drawn(units);
    for (size_t s = b * kBatch; s < std::min(resamples, (b + 1) * kBatch); ++s) {
      Rng rng(seed + (uint64_t(s) << 32));
      for (size_t i = 0; i < units;) {
        size_t at = rng.below(static_cast<uint32_t>(units));
        for (size_t k = 0; k < block && i < units; ++k) {
          drawn[i++] = static_cast<uint32_t>(at);
          if (++at == units) at = 0;
        }
      }
      v[s] = stat(drawn);
      if (!std::isfinite(v[s])) fatal("bootstrap: the statistic of a resample is not finite");
    }
  });
  std::sort(v.begin(), v.end());
  r.lo = sorted_quantile(v, 0.025);
  r.hi = sorted_quantile(v, 0.975);
  return r;
}

size_t cube_root_block(size_t units) {
  size_t b = 1;
  while (b * b * b < units) ++b;
  return b;
}

double mcnemar_p(uint32_t lost, uint32_t gained) {
  const uint32_t n = lost + gained, k = std::min(lost, gained);
  if (n == 0) return 1.0;
  double tail = 0;
  for (uint32_t i = 0; i <= k; ++i)
    tail += std::exp(std::lgamma(n + 1.0) - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0) - n * std::log(2.0));
  return std::min(1.0, 2.0 * tail);
}

Interval paired_difference(double n, double lost, double gained) {
  if (!(n > 0) || !(lost >= 0) || !(gained >= 0) || lost + gained > n * (1 + 1e-9)) fatal("paired_difference: impossible counts");
  // Under a difference of d, the rate p of lost pairs that fits the counts
  // best solves 2n p^2 - ((lost + gained) + (gained - lost - 2n) d) p - lost d (1 - d) = 0,
  // and gained - lost has the variance n (2p + d - d^2).
  const auto score = [&](double d) {
    const double b = -(lost + gained) - (gained - lost - 2 * n) * d, c = -lost * d * (1 - d);
    const double p = std::max(0.0, (-b + std::sqrt(std::max(0.0, b * b - 8 * n * c))) / (4 * n));
    const double var = n * (2 * p + d * (1 - d)), num = gained - lost - n * d;
    if (var <= 0) return num == 0 ? 0.0 : std::copysign(HUGE_VAL, num);
    return num / std::sqrt(var);
  };
  // The score falls as d rises: the interval ends where it crosses +z and -z.
  const auto cross = [&](double z) {
    double a = -1, b = 1;
    for (int i = 0; i < 100; ++i) {
      const double m = 0.5 * (a + b);
      (score(m) > z ? a : b) = m;
    }
    return 0.5 * (a + b);
  };
  return {(gained - lost) / n, cross(kZ95), cross(-kZ95)};
}

Interval wider(const Interval& a, const Interval& b) { return {a.point, std::min(a.lo, b.lo), std::max(a.hi, b.hi)}; }

const char* margin_verdict(const Interval& d, double margin) {
  return d.lo > -margin ? "within" : d.hi < -margin ? "worse" : "open";
}

}  // namespace rkv::bench
