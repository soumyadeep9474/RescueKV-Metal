// The factors of balanced Keys (key_balance.h), from the weights of small
// random models.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../src/gguf.h"
#include "../src/key_balance.h"
#include "../src/qwen3_config.h"
#include "../src/ref/model_ref.h"
#include "../src/rope_mean.h"
#include "gguf_writer.h"
#include "runner.h"
#include "scratch.h"

using namespace rkv;
using rkv::test::GgufWriter;
using rkv::test::TempModel;
using rkv::test::TinyModel;

namespace {

struct Angles {
  std::vector<double> cc, ss, cs;  // means over the positions of a usual context, per pair
};

Angles angles(const Qwen3Config& c) {
  Angles a;
  for (const float f : rope_frequencies(c.rope_base)) {
    double cc = 0, ss = 0, cs = 0;
    for (uint32_t t = 0; t < kUsualTokens; ++t) {
      const double x = std::cos(double(t) * f), y = std::sin(double(t) * f);
      cc += x * x, ss += y * y, cs += x * y;
    }
    a.cc.push_back(cc / kUsualTokens), a.ss.push_back(ss / kUsualTokens), a.cs.push_back(cs / kUsualTokens);
  }
  return a;
}

// Mean squares of the elements of one head of a projection after RoPE: the
// input is every unit vector in turn, so it has no preferred direction.
std::vector<double> mean_squares(const GgufFile& f, const Angles& a, const std::string& name, uint32_t layer, uint32_t head) {
  const std::string b = "blk." + std::to_string(layer) + ".attn_" + name;
  const GgufTensor& w = f.need(b + ".weight");
  std::vector<float> g(128), row(w.row_len()), x(128 * w.row_len());
  ref::dequant_row(f, f.need(b + "_norm.weight"), 0, g.data());
  double all = 0;
  for (uint32_t i = 0; i < 128; ++i) {
    ref::dequant_row(f, w, head * 128 + i, row.data());
    for (size_t j = 0; j < row.size(); ++j) x[j * 128 + i] = row[j] * g[i], all += double(row[j]) * row[j];
  }
  std::vector<double> m(128);
  for (size_t j = 0; j < row.size(); ++j)
    for (size_t i = 0; i < 64; ++i) {  // the mean of (cos u - sin v)^2 and (sin u + cos v)^2
      const double u = x[j * 128 + i], v = x[j * 128 + i + 64];
      m[i] += (a.cc[i] * u * u + a.ss[i] * v * v - 2 * a.cs[i] * u * v) / all;
      m[i + 64] += (a.ss[i] * u * u + a.cc[i] * v * v + 2 * a.cs[i] * u * v) / all;
    }
  return m;
}

// What the noise of quantized Keys in the scores is proportional to.
double noise(const std::vector<double>& c, const std::vector<double>& s, const float* d) {
  double a = 0, b = 0;
  for (size_t i = 0; i < 128; ++i) a += c[i] / (double(d[i]) * d[i]), b += s[i] * d[i] * d[i];
  return a * b;
}

void scale_row(GgufWriter::Tensor& t, size_t row, float by) {
  float* x = reinterpret_cast<float*>(t.data.data()) + row * t.ne[0];
  for (size_t i = 0; i < t.ne[0]; ++i) x[i] *= by;
}

}  // namespace

TEST(balance, follows_the_weights) {
  double off = 0, gain = 0, apart = 0;
  for (uint32_t type : {uint32_t(GGML_F32), uint32_t(GGML_Q4_K)}) {
    TinyModel m;
    m.heads = 6;
    m.kv = 2;
    m.matrix = type;
    GgufWriter w = tiny_qwen3(m);
    if (type == GGML_F32)
      for (size_t r : {3, 70, 200}) scale_row(w.find("blk.1.attn_k.weight"), r, 8.0f);
    const TempModel file(w.build());
    const GgufFile f(file.path);
    const Qwen3Config c = read_qwen3_config(f);
    const Angles a = angles(c);
    const std::vector<float> d = key_balance(f, c);
    CHECK(d.size() == size_t(c.n_layer) * c.n_kv * 128);
    for (uint32_t l = 0; l < c.n_layer; ++l)
      for (uint32_t h = 0; h < c.n_kv; ++h) {
        std::vector<double> q(128), k = mean_squares(f, a, "k", l, h);
        for (uint32_t g = 0; g < 3; ++g) {
          const std::vector<double> one = mean_squares(f, a, "q", l, h * 3 + g);
          for (size_t i = 0; i < 128; ++i) q[i] += one[i];
        }
        const float* got = &d[(size_t(l) * c.n_kv + h) * 128];
        double mean = 0;
        for (size_t i = 0; i < 128; ++i) mean += std::log(q[i] / k[i]) / 4 / 128;
        for (size_t i = 0; i < 128; ++i)
          off = std::max(off, std::fabs(got[i] / std::exp(std::log(q[i] / k[i]) / 4 - mean) - 1));
        // A pair that turns often has one factor, one that hardly turns has two.
        CHECK(std::fabs(got[0] / got[64] - 1) < 1e-3f);
        apart = std::max(apart, double(std::fabs(std::log(got[63] / got[127]))));
        // The best factors: none does better, and any change does worse.
        const std::vector<float> one(128, 1.0f);
        const double best = noise(q, k, got);
        gain = std::max(gain, noise(q, k, one.data()) / best);
        CHECK(best <= noise(q, k, one.data()));
        for (size_t i = 0; i < 128; i += 7) {
          std::vector<float> other(got, got + 128);
          other[i] *= 1.1f;
          CHECK(best < noise(q, k, other.data()));
        }
      }
  }
  ctx.metric("largest relative difference to the formula", off);
  ctx.metric("less noise than without them, at most", gain);
  CHECK(off < 1e-5);
  CHECK(gain > 1.5);
  CHECK(apart > 0.05);
}

// Weights that are zero or broken must not give factors that are.
TEST(balance, odd_weights) {
  TinyModel m;
  m.heads = 4;
  m.kv = 2;
  GgufWriter w = tiny_qwen3(m);
  auto row = [&](const char* name, size_t r, float by) { scale_row(w.find(name), r, by); };
  row("blk.0.attn_k.weight", 5, 0.0f), row("blk.0.attn_k.weight", 69, 0.0f);  // both elements of a pair
  row("blk.0.attn_q.weight", 9, 0.0f), row("blk.0.attn_q.weight", 73, 0.0f);
  for (size_t r = 0; r < 128; ++r) row("blk.1.attn_k.weight", r, 0.0f);       // a whole head
  row("blk.1.attn_k.weight", 130, NAN), row("blk.1.attn_q.weight", 260, INFINITY);
  const TempModel file(w.build());
  const GgufFile f(file.path);
  for (float x : key_balance(f, read_qwen3_config(f))) CHECK(x > 1e-3f && x < 1e3f);
}
