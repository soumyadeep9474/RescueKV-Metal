// The intervals and tests behind every comparison in the results: known values,
// and simulations of how often a 95% interval holds the truth.
#include <cmath>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../bench/bench_util.h"
#include "../bench/stats.h"
#include "../src/error.h"
#include "runner.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

double gauss(Rng& r) {
  return std::sqrt(-2 * std::log(1 - r.unit())) * std::cos(6.283185307179586 * r.unit());
}

double mean_of(const std::vector<double>& x, const std::vector<uint32_t>& drawn) {
  double s = 0;
  for (uint32_t i : drawn) s += x[i];
  return s / double(drawn.size());
}

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

bool throws(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const Error&) {
    return true;
  }
  return false;
}

}  // namespace

TEST(stats, known_values) {
  // The reference outputs of splitmix64 for the seed 1234567.
  Rng r(1234567);
  CHECK(r.next() == 6457827717110365317ull);
  CHECK(r.next() == 3203168211198807973ull);
  CHECK(r.next() == 9817491932198370423ull);

  CHECK(median({4, 1, 3, 2}) == 2.5);
  CHECK(median({5, 1, 3}) == 3);
  CHECK(quantile({4, 1, 3, 2}, 0) == 1 && quantile({4, 1, 3, 2}, 1) == 4);
  CHECK(near(quantile({0, 10}, 0.25), 2.5, 1e-12));
  CHECK(median({}) == 0);

  CHECK(mcnemar_p(0, 0) == 1);
  CHECK(near(mcnemar_p(4, 1), 0.375, 1e-12));  // 2 (1 + 5) / 2^5
  CHECK(near(mcnemar_p(0, 10), 2.0 / 1024, 1e-12));
  CHECK(mcnemar_p(3, 3) == 1);

  CHECK(cube_root_block(1) == 1 && cube_root_block(20) == 3 && cube_root_block(27) == 3 && cube_root_block(60) == 4);
}

TEST(stats, bootstrap_basics) {
  Rng r(1);
  std::vector<double> x(400);
  for (double& v : x) v = 3 + 2 * gauss(r);
  const Statistic mean = [&](const std::vector<uint32_t>& d) { return mean_of(x, d); };
  const Interval a = bootstrap(x.size(), 1, mean);
  double s = 0, ss = 0;
  for (double v : x) s += v, ss += v * v;
  const double m = s / 400, sd = std::sqrt(ss / 400 - m * m);
  CHECK(near(a.point, m, 1e-12));
  CHECK_MSG(near((a.hi - a.lo) / (2 * 1.96 * sd / 20), 1, 0.05), "width %g, expected %g", a.hi - a.lo, 2 * 1.96 * sd / 20);
  CHECK(a.lo < a.point && a.point < a.hi);
  const Interval b = bootstrap(x.size(), 1, mean), c = bootstrap(x.size(), 1, mean, 2);
  CHECK(a.lo == b.lo && a.hi == b.hi);  // the same on every run and any number of threads
  CHECK(a.lo != c.lo);

  // Every unit is drawn equally often, whatever the block length.
  for (size_t block : {1, 7, 400, 1000}) {
    std::vector<double> times(50);
    const Statistic count = [&](const std::vector<uint32_t>& d) {
      CHECK(d.size() == 50);
      for (size_t i = 1; i < std::min(block, d.size()); ++i) CHECK(d[i] == (d[i - 1] + 1) % 50);
      return double(d[17]);
    };
    const Interval u = bootstrap(50, block, count, 3, 4000);
    CHECK_MSG(u.lo <= 2 && u.hi >= 47, "block %zu: %g to %g", block, u.lo, u.hi);
  }
  const std::vector<double> same(30, 1.5);
  const Interval flat = bootstrap(30, 4, [&](const std::vector<uint32_t>& d) { return mean_of(same, d); });
  CHECK(flat.point == 1.5 && flat.lo == 1.5 && flat.hi == 1.5);
  CHECK(flat.excludes(1.4) && !flat.excludes(1.5));
  CHECK(throws([&] { bootstrap(0, 1, mean); }));
  CHECK(throws([&] { bootstrap(10, 0, mean); }));
  CHECK(throws([&] { bootstrap(10, 1, [](const std::vector<uint32_t>& d) { return d[0] == 0 ? NAN : 1.0; }); }));
}

// A text is not a sequence of independent tokens. On a series whose neighbours
// are correlated, single units give an interval that is far too narrow; blocks
// repair most of it.
TEST(stats, blocks_cover_correlated_series) {
  constexpr int kSeries = 400;
  constexpr size_t kLen = 1024, kResamples = 300;
  int covered[2] = {}, k = 0;
  for (size_t block : {size_t(1), size_t(64)}) {
    for (int s = 0; s < kSeries; ++s) {
      Rng r(100 + s);
      std::vector<double> x(kLen);
      double v = gauss(r) / std::sqrt(1 - 0.8 * 0.8);
      for (double& e : x) e = v = 0.8 * v + gauss(r);  // mean 0
      const Interval i = bootstrap(kLen, block, [&](const std::vector<uint32_t>& d) { return mean_of(x, d); }, 1, kResamples);
      covered[k] += !i.excludes(0);
    }
    ++k;
  }
  ctx.metric("95% interval holds the true mean, single units, %", 100.0 * covered[0] / kSeries);
  ctx.metric("95% interval holds the true mean, blocks of 64, %", 100.0 * covered[1] / kSeries);
  CHECK(covered[0] < 0.65 * kSeries);
  CHECK(covered[1] > 0.89 * kSeries);
}

TEST(stats, paired_difference_interval) {
  // Nothing flipped: z^2 / (n + z^2) on both sides, not an interval of width 0.
  const double z2 = 1.959963984540054 * 1.959963984540054;
  for (double n : {10.0, 50.0, 690.0}) {
    const Interval i = paired_difference(n, 0, 0);
    CHECK(i.point == 0);
    CHECK_MSG(near(i.hi, z2 / (n + z2), 1e-9) && near(i.lo, -z2 / (n + z2), 1e-9), "n %g: %g to %g", n, i.lo, i.hi);
  }
  // Exchanging the two caches mirrors the interval.
  const Interval a = paired_difference(50, 4, 1), b = paired_difference(50, 1, 4);
  CHECK(near(a.point, -0.06, 1e-12) && near(a.lo, -b.hi, 1e-9) && near(a.hi, -b.lo, 1e-9));
  CHECK(a.lo < a.point && a.point < a.hi);
  // Everything lost: the score is -sqrt(n (1 + d) / (1 - d)).
  const Interval all = paired_difference(20, 20, 0);
  CHECK(all.point == -1 && near(all.lo, -1, 1e-9) && near(all.hi, (z2 / 20 - 1) / (z2 / 20 + 1), 1e-9));
  CHECK(throws([] { paired_difference(10, 8, 3); }));
  CHECK(throws([] { paired_difference(0, 0, 0); }));

  // How often the interval holds the true difference.
  int held = 0, wide_enough = 0;
  constexpr int kTrials = 4000;
  for (int t = 0; t < kTrials; ++t) {
    Rng r(t);
    double lost = 0, gained = 0;
    for (int i = 0; i < 200; ++i) {
      const double u = r.unit();
      lost += u < 0.06;
      gained += u >= 0.06 && u < 0.10;
    }
    const Interval i = paired_difference(200, lost, gained);
    held += !i.excludes(-0.02);
    wide_enough += i.hi > i.lo;
  }
  ctx.metric("95% interval holds the true difference, %", 100.0 * held / kTrials);
  CHECK(held > 0.935 * kTrials && held < 0.97 * kTrials);
  CHECK(wide_enough == kTrials);
}

TEST(stats, verdicts) {
  CHECK(!std::strcmp(margin_verdict({0, -2.9, 1}, 3), "within"));
  CHECK(!std::strcmp(margin_verdict({-2, -3.1, 1}, 3), "open"));
  CHECK(!std::strcmp(margin_verdict({-9, -14, -3.2}, 3), "worse"));
  CHECK(!std::strcmp(margin_verdict({-6, -14, 2}, 3), "open"));
  const Interval w = wider({1, 0, 3}, {1, 0.5, 4});
  CHECK(w.point == 1 && w.lo == 0 && w.hi == 4);
}
