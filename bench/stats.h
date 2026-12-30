// Intervals and tests for the evaluation and benchmark programs: a difference
// without an interval does not say whether it is real. No GPU, no Mac.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace rkv::bench {

// splitmix64: the same numbers on every platform (std distributions are not).
class Rng {
 public:
  explicit Rng(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return static_cast<uint32_t>(next() % n); }  // [0, n)
  double unit() { return double(next() >> 11) * 0x1.0p-53; }                // [0, 1)

 private:
  uint64_t s_;
};

// The q-quantile, interpolated between the two nearest values; 0 if v is empty.
double quantile(std::vector<double> v, double q);
inline double median(std::vector<double> v) { return quantile(std::move(v), 0.5); }

// A value and its 95% interval.
struct Interval {
  double point = 0, lo = 0, hi = 0;
  bool excludes(double x) const { return x < lo || x > hi; }
};

// 95% percentile bootstrap of a statistic of `units` consecutive observations:
// pieces of a text, rounds of a timing run, documents. Neighbours resemble
// each other, so runs of `block` units are drawn together, wrapping around at
// the end (circular block bootstrap, Politis and Romano 1992); with block = 1
// the units count as independent. `stat` gets the indices drawn, `units` of
// them. The same seed gives the same interval on any number of threads.
using Statistic = std::function<double(const std::vector<uint32_t>& drawn)>;
Interval bootstrap(size_t units, size_t block, const Statistic& stat, uint64_t seed = 1, size_t resamples = 10000);

// Block length for a short series such as the rounds of a timing run: the cube
// root of its length, rounded up.
size_t cube_root_block(size_t units);

// Two-sided exact McNemar test of the pairs that flipped: a binomial with p = 1/2.
double mcnemar_p(uint32_t lost, uint32_t gained);

// The difference of two paired proportions, (gained - lost) / n, with Tango's
// 95% score interval (Statistics in Medicine 17, 1998). It stays sensible when
// few pairs or none flipped, where a bootstrap gives an interval of no width.
Interval paired_difference(double n, double lost, double gained);

// The wider of two intervals of the same value, on each side.
Interval wider(const Interval& a, const Interval& b);

// Non-inferiority: "within" if the whole interval of the difference lies above
// -margin, "worse" if all of it lies below, "open" if the data cannot tell.
const char* margin_verdict(const Interval& difference, double margin);

}  // namespace rkv::bench
