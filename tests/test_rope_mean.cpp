// The mean Key and the expected query that turn with RoPE (rope_mean.h), and
// codes whose errors leave out that query.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../src/ref/mean_ref.h"
#include "../src/ref/quant_ref.h"
#include "../src/rope_mean.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::Rng;

namespace {

constexpr double kBase = 5e6;

// Turns the pairs of x as RoPE does at a position.
void rope(const double* x, double pos, const std::vector<float>& freq, double* out) {
  for (size_t i = 0; i < 64; ++i) {
    const double c = std::cos(pos * freq[i]), s = std::sin(pos * freq[i]);
    out[i] = x[i] * c - x[i + 64] * s;
    out[i + 64] = x[i] * s + x[i + 64] * c;
  }
}

}  // namespace

TEST(rope, turns) {
  const std::vector<float> freq = rope_frequencies(kBase);
  CHECK(freq.size() == 64 && freq[0] == 1.0f && std::fabs(freq[32] / std::pow(kBase, -0.5) - 1) < 1e-6);
  double off = 0;
  for (const uint32_t tokens : {4096u, kUsualTokens}) {
    const std::vector<RkvTurn> t = rope_turns(freq, tokens);
    for (size_t i = 0; i < 64; ++i) {
      double keep = 0, c = 0, s = 0, all = 0;
      for (int j = 0; j < RKV_BLOCK; ++j) keep += std::cos(freq[i] * (j - 0.5 * (RKV_BLOCK - 1))) / RKV_BLOCK;
      for (uint32_t d = RKV_HOT; d < tokens; ++d) {
        c += std::cos(double(d) * freq[i]) / d;
        s += std::sin(double(d) * freq[i]) / d;
        all += 1.0 / d;
      }
      CHECK(t[i].freq == freq[i]);
      off = std::max({off, std::fabs(t[i].keep - keep), std::fabs(t[i].ahead_c - c / all), std::fabs(t[i].ahead_s - s / all)});
    }
    CHECK(std::fabs(t[0].keep) < 0.1f && t[63].keep > 0.9999f && t[63].ahead_c > 0.99f);
  }
  ctx.metric("largest difference to the sums over all positions", off);
  CHECK(off < 1e-6);
}

// The means that a block works with are of the longest span of tokens
// 0 .. 64 * 2^e - 1 that the cache holds at least when it is sealed.
TEST(rope, epochs) {
  for (uint32_t b = 0; b < 100000; ++b) {
    const uint32_t there = 32 * b + RKV_HOT, e = rkv_epoch(b);
    CHECK((uint64_t(RKV_HOT) << e) <= there && (uint64_t(RKV_HOT) << (e + 1)) > there);
  }
  CHECK(rope_epochs(0) == 1 && rope_epochs(1) == 1 && rope_epochs(2) == 1 && rope_epochs(3) == 2 && rope_epochs(1024) == 10);
}

// Keys and queries with a common part are found again: the row of a block is
// the mean of that part over the positions of the block.
TEST(rope, finds_the_common_part) {
  Rng rng(3);
  const std::vector<float> freq = rope_frequencies(kBase);
  const std::vector<RkvTurn> turn = rope_turns(freq);
  const uint32_t n = 2048, G = 2, blocks = (n - 32) / 32, epochs = rope_epochs(blocks);
  double common[2][128];
  for (auto& c : common)
    for (double& x : c) x = 2 * rng.gauss();
  std::vector<float> k(size_t(n) * 128), q(size_t(n) * G * 128);
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t i = 0; i <= G; ++i) {
      double x[128], y[128];
      for (int e = 0; e < 128; ++e) x[e] = (t == 0 ? 50.0 : common[i > 0][e]) + rng.gauss() * 0.5;  // the first token is like no other
      rope(x, t, freq, y);
      for (int e = 0; e < 128; ++e) (i == 0 ? k[size_t(t) * 128 + size_t(e)] : q[(size_t(t) * G + i - 1) * 128 + size_t(e)]) = float(y[e]);
    }
  k[size_t(700) * 128 + 3] = NAN;  // left out
  std::vector<float> means(size_t(epochs) * 2 * 128), chunked(means.size());
  RkvRunning run{}, other{};
  ref::key_means(k.data(), q.data(), G, 0, n, turn.data(), epochs, run, means.data());
  for (uint32_t at = 0, step = 1; at < n; at += step, step = 1 + step * 7 % 300)
    ref::key_means(&k[size_t(at) * 128], &q[size_t(at) * G * 128], G, at, std::min(step, n - at), turn.data(), epochs, other, chunked.data());
  CHECK(run.n[0] == n - 2 && run.n[1] == n - 1 && other.n[0] == n - 2);
  CHECK(means == chunked && std::equal(run.sum[0], run.sum[0] + 256, other.sum[0]));

  std::vector<float> balance(128);
  for (float& x : balance) x = float(std::exp(0.5 * rng.gauss()));
  double worst[2] = {};
  for (const uint32_t b : {0u, 5u, 62u - 1u})
    for (int kind = 0; kind < 2; ++kind)
      for (const bool rotated : {false, true}) {
        double want[128] = {}, y[128];
        if (kind == 0) {
          for (int j = 0; j < 32; ++j) {
            rope(common[0], b * 32 + j, freq, y);
            for (int e = 0; e < 128; ++e) want[e] += y[e] / 32 * balance[size_t(e)];
          }
        } else {
          // Read from s tokens later, for a token of the block, with weights 1 / s.
          double all = 0;
          for (int j = 0; j < 32; j += 5)
            for (uint32_t s = RKV_HOT; s < kUsualTokens; s += 1 + s / 64) {
              const double w = (1.0 + s / 64) / s;
              rope(common[1], double(b * 32 + uint32_t(j)) + s, freq, y);
              for (int e = 0; e < 128; ++e) want[e] += w * y[e] / balance[size_t(e)] * 0.25;
              all += w;
            }
          for (double& x : want) x /= all;
        }
        float got[128], back[128];
        ref::block_row(means.data(), turn.data(), b, kind, 0.25f, balance.data(), rotated, got);
        if (rotated) ref::unrotate(got, back);
        double num = 0, den = 0;
        for (int e = 0; e < 128; ++e) {
          const double d = (rotated ? back : got)[e] - want[e];
          num += d * d;
          den += want[e] * want[e];
        }
        worst[kind] = std::max(worst[kind], std::sqrt(num / den));
      }
  ctx.metric("mean Key of a block, rel L2 to the common part of its tokens", worst[0]);
  ctx.metric("expected query, rel L2", worst[1]);
  CHECK(worst[0] < 0.06);  // the mean of the first 63 tokens has an error of 0.5 / 2 / sqrt(63) = 0.03
  CHECK(worst[1] < 0.12);
}

// Codes chosen without errors along one direction.
TEST(rope, aimed_codes) {
  Rng rng(4);
  struct Case {
    const char* name;
    int bits, base;  // base > 0: nested
    bool all;
  };
  for (const Case& c : {Case{"2 bits", 2, 0, false}, Case{"3 bits", 3, 0, false}, Case{"4 bits", 4, 0, false}, Case{"5 bits, nested in 4", 5, 4, true},
                        Case{"4 bits, nested in 2", 4, 2, true}, Case{"6 bits, nested in 4", 6, 4, true}, Case{"6 bits, only the first 4", 6, 4, false}}) {
    double along[2] = {}, all[2] = {}, shorter[2] = {};
    for (int n = 0; n < 4000; ++n) {
      float x[128], to[128];
      double len = 0;
      for (int e = 0; e < 128; ++e) x[e] = float(rng.gauss()), to[e] = float(rng.gauss()), len += double(to[e]) * to[e];
      for (int aimed = 0; aimed < 2; ++aimed) {
        const ref::Aim aim{aimed ? to : nullptr, c.all};
        ref::Quantized q;
        float y[128];
        if (c.base > 0) {
          const ref::Nested nest{c.base, ref::step_over_sigma(c.base) * RKV_WIDEN};
          ref::quantize_nested(x, nest, c.bits, ref::Scale::Unbiased, q, aim);
          uint8_t first[128];
          for (int e = 0; e < 128; ++e) first[e] = uint8_t(q.codes[e] >> 1);
          ref::dequantize_nested(first, q.scale, nest, c.bits - 1, ref::Scale::Unbiased, y);
          double p = 0;
          for (int e = 0; e < 128; ++e) p += (x[e] - y[e]) * double(to[e]);
          shorter[aimed] += p * p / len;
          ref::dequantize_nested(q.codes, q.scale, nest, c.bits, ref::Scale::Unbiased, y);
        } else {
          ref::quantize(x, c.bits, ref::Levels::Uniform, ref::Scale::Unbiased, q, aim);
          ref::dequantize(q.codes, q.scale, c.bits, ref::Levels::Uniform, y);
        }
        double p = 0;
        for (int e = 0; e < 128; ++e) {
          p += (x[e] - y[e]) * double(to[e]);
          all[aimed] += (x[e] - y[e]) * double(x[e] - y[e]);
        }
        along[aimed] += p * p / len;
      }
    }
    ctx.metric(std::string(c.name) + ": squared error along the direction, aimed / plain", along[1] / along[0]);
    ctx.metric(std::string(c.name) + ": squared error, aimed / plain", all[1] / all[0]);
    if (c.base > 0) ctx.metric(std::string(c.name) + ": along the direction with one bit less", shorter[1] / shorter[0]);
    CHECK(all[1] / all[0] < 1.15);
    if (c.base == 0 || c.all) CHECK(along[1] / along[0] < 0.1);
    if (c.all) CHECK(shorter[1] / shorter[0] < 0.1);
  }
  // A direction of zero changes nothing.
  float x[128], zero[128] = {};
  for (float& e : x) e = float(rng.gauss());
  ref::Quantized a, b;
  ref::quantize(x, 3, ref::Levels::Uniform, ref::Scale::Unbiased, a);
  ref::quantize(x, 3, ref::Levels::Uniform, ref::Scale::Unbiased, b, {zero, false});
  CHECK(std::equal(a.codes, a.codes + 128, b.codes) && a.scale_bits == b.scale_bits);
}
