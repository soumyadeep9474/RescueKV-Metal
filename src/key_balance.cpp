#include "key_balance.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <string>
#include <thread>

#include "gguf.h"
#include "qwen3_config.h"
#include "ref/model_ref.h"
#include "rope_mean.h"

namespace rkv {

namespace {

constexpr int kPairs = RKV_D / 2;

// The means of cos^2, sin^2 and cos sin of position * freq over the positions.
struct Turned {
  double cc, ss, cs;
};

std::vector<Turned> turned(const Qwen3Config& c) {
  std::vector<Turned> out;
  for (const float freq : rope_frequencies(c.rope_base)) {
    // Sums of e^(2 i t freq) over t = 0 .. T - 1.
    const double T = kUsualTokens, f = freq, one = std::sin(f);
    const double r = one == 0 ? 1.0 : std::sin(T * f) / (one * T);
    const double cos2 = r * std::cos((T - 1) * f), sin2 = r * std::sin((T - 1) * f);
    out.push_back({0.5 + 0.5 * cos2, 0.5 - 0.5 * cos2, 0.5 * sin2});
  }
  return out;
}

// Adds the mean squares of the elements of one head of a projection after RoPE
// to sum. g: the weights of the norm.
void add_head(const GgufFile& f, const GgufTensor& w, const float* g, uint64_t head, const std::vector<Turned>& turn, double* sum) {
  const size_t n = w.row_len();
  std::vector<float> rows(RKV_D * n);
  double all = 0;
  for (uint64_t i = 0; i < RKV_D; ++i) ref::dequant_row(f, w, head * RKV_D + i, &rows[i * n]);
  for (const float x : rows) all += double(x) * x;
  for (int i = 0; i < kPairs; ++i) {
    const float *a = &rows[size_t(i) * n], *b = &rows[size_t(i + kPairs) * n];
    double aa = 0, bb = 0, ab = 0;
    for (size_t j = 0; j < n; ++j) {
      aa += double(a[j]) * a[j];
      bb += double(b[j]) * b[j];
      ab += double(a[j]) * b[j];
    }
    const double ga = g[i], gb = g[i + kPairs];
    aa *= ga * ga / all, bb *= gb * gb / all, ab *= ga * gb / all;
    const Turned& t = turn[size_t(i)];
    sum[i] += t.cc * aa + t.ss * bb - 2 * t.cs * ab;
    sum[i + kPairs] += t.ss * aa + t.cc * bb + 2 * t.cs * ab;
  }
}

void balance_head(const GgufFile& f, const Qwen3Config& c, const std::vector<Turned>& turn, uint32_t layer, uint32_t head, float* out) {
  const std::string b = "blk." + std::to_string(layer) + ".attn_";
  const uint32_t group = c.n_head / c.n_kv;
  float gq[RKV_D], gk[RKV_D];
  ref::dequant_row(f, f.need(b + "q_norm.weight"), 0, gq);
  ref::dequant_row(f, f.need(b + "k_norm.weight"), 0, gk);
  double q[RKV_D] = {}, k[RKV_D] = {}, d[RKV_D], mean = 0;
  for (uint32_t i = 0; i < group; ++i) add_head(f, f.need(b + "q.weight"), gq, head * group + i, turn, q);
  add_head(f, f.need(b + "k.weight"), gk, head, turn, k);
  for (int i = 0; i < RKV_D; ++i) {
    // An element that the weights set to zero is not worth extreme factors.
    const double r = 0.25 * std::log(q[i] / k[i]);
    d[i] = std::isnan(r) ? 0.0 : std::clamp(r, -5.0, 5.0);
    mean += d[i] / RKV_D;
  }
  for (int i = 0; i < RKV_D; ++i) out[i] = static_cast<float>(std::exp(d[i] - mean));
}

}  // namespace

std::vector<float> key_balance(const GgufFile& f, const Qwen3Config& c) {
  const uint32_t heads = c.n_layer * c.n_kv;
  const std::vector<Turned> turn = turned(c);
  std::vector<float> d(size_t(heads) * RKV_D);
  std::vector<std::exception_ptr> failed(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
  std::atomic<uint32_t> next{0};
  std::vector<std::thread> threads;
  for (std::exception_ptr& e : failed)
    threads.emplace_back([&] {
      try {
        for (uint32_t i; (i = next++) < heads;) balance_head(f, c, turn, i / c.n_kv, i % c.n_kv, &d[size_t(i) * RKV_D]);
      } catch (...) {
        e = std::current_exception();
      }
    });
  for (std::thread& t : threads) t.join();
  for (const std::exception_ptr& e : failed)
    if (e) std::rethrow_exception(e);
  return d;
}

}  // namespace rkv
