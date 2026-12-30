#include "mean_ref.h"

#include <bit>
#include <cmath>

namespace rkv::ref {

namespace {

// Multiplies the pairs of x, as complex numbers, by length * e^(i angle).
void turn_pair(double& a, double& b, double angle, double length = 1) {
  const double c = std::cos(angle) * length, s = std::sin(angle) * length, x = a * c - b * s;
  b = a * s + b * c;
  a = x;
}

}  // namespace

void key_means(const float* keys, const float* queries, uint32_t G, uint32_t pos, uint32_t n, const RkvTurn* turn,
               uint32_t epochs, RkvRunning& run, float* means) {
  for (uint32_t t = 0; t < n; ++t) {
    const uint32_t p = pos + t;
    for (int j = 0; j < 2 && p > 0; ++j) {
      double x[kD] = {};
      bool finite = true;
      for (int e = 0; e < kD; ++e) {
        if (j == 0) x[e] = keys[size_t(t) * kD + size_t(e)];
        else
          for (uint32_t g = 0; g < G; ++g) x[e] += double(queries[(size_t(t) * G + g) * kD + size_t(e)]) / G;
        finite = finite && std::isfinite(x[e]);
      }
      if (!finite) continue;
      for (int i = 0; i < kD / 2; ++i) turn_pair(x[i], x[i + kD / 2], -double(float(p) * turn[i].freq));
      for (int e = 0; e < kD; ++e) run.sum[j][e] += static_cast<float>(x[e]);
      ++run.n[j];
    }
    const uint32_t end = p + 1;
    if (end < RKV_HOT || !std::has_single_bit(end)) continue;
    const uint32_t e = uint32_t(std::countr_zero(end)) - 6;
    if (e >= epochs) continue;
    for (uint32_t j = 0; j < 2; ++j)
      for (uint32_t i = 0; i < kD; ++i) means[(e * 2 + j) * kD + i] = run.sum[j][i] / static_cast<float>(run.n[j] > 0 ? run.n[j] : 1);
  }
}

void block_row(const float* means, const RkvTurn* turn, uint32_t block, int kind, float q_scale, const float* balance,
               bool rotated, float* out) {
  const float* m = means + (size_t(rkv_epoch(block)) * 2 + size_t(kind)) * kD;
  double x[kD];
  for (int e = 0; e < kD; ++e) x[e] = m[e];
  const double middle = double(block) * RKV_BLOCK + 0.5 * (RKV_BLOCK - 1);
  for (int i = 0; i < kD / 2; ++i) {
    double &a = x[i], &b = x[i + kD / 2];
    if (kind == 1) {
      const double c = turn[i].ahead_c, s = turn[i].ahead_s, y = a * c - b * s;
      b = a * s + b * c;
      a = y;
    }
    turn_pair(a, b, middle * turn[i].freq, turn[i].keep);
  }
  float y[kD];
  for (int e = 0; e < kD; ++e) {
    const double f = balance ? (kind == 0 ? balance[e] : 1.0 / balance[e]) : 1.0;
    y[e] = static_cast<float>(x[e] * f * (kind == 1 ? q_scale : 1.0f));
  }
  if (rotated) rotate(y, out);
  else
    for (int e = 0; e < kD; ++e) out[e] = y[e];
}

}  // namespace rkv::ref
