#include "quant_ref.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace rkv::ref {

uint16_t to_half_bits(float f) {
  _Float16 h = static_cast<_Float16>(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

float from_half_bits(uint16_t b) {
  _Float16 h;
  std::memcpy(&h, &b, 2);
  return static_cast<float>(h);
}

void quantize_row8(const uint16_t* src, int8_t* q, uint16_t* scale) {
  float amax = 0.0f;
  bool finite = true;
  for (int e = 0; e < kD; ++e) {
    const float x = std::fabs(from_half_bits(src[e]));
    finite = finite && std::isfinite(x);
    amax = std::max(amax, x);
  }
  const uint16_t sh = finite ? to_half_bits(amax / 127.0f) : kHalfNan;
  const float s = from_half_bits(sh);
  for (int e = 0; e < kD; ++e)
    q[e] = s > 0.0f ? static_cast<int8_t>(std::clamp(std::nearbyint(from_half_bits(src[e]) / s), -127.0f, 127.0f)) : 0;
  *scale = sh;
}

void dequantize_row8(const int8_t* q, uint16_t scale, float* out) {
  const float s = from_half_bits(scale);
  for (int e = 0; e < kD; ++e) out[e] = float(q[e]) * s;
}

// ---- Packed codes -----------------------------------------------------------

int code_bytes(int bits) { return kD * bits / 8; }

void pack(const uint8_t* c, int bits, uint8_t* out) {
  assert(bits == 2 || bits == 3 || bits == 4 || bits == 8);
  std::memset(out, 0, static_cast<size_t>(code_bytes(bits)));
  for (int i = 0; i < kD; ++i) {
    uint8_t* q = out + i / 32 * 4 * bits;  // the quarter
    const int e = i % 32, j = e / 4, k = e % 4;
    auto put = [&](int byte, int bit, int v) { q[byte] = static_cast<uint8_t>(q[byte] | v << bit); };
    if (bits == 8) {
      q[e] = c[i];
    } else if (bits == 4) {
      put(e % 16, e / 16 * 4, c[i]);
    } else if (bits == 2) {
      put(4 * (j / 4) + k, j % 4 * 2, c[i]);
    } else if (j < 6) {
      put(4 * (j % 3) + k, j / 3 * 3, c[i]);
    } else {
      put(4 * (j - 6) + k, 6, c[i] & 3);
      put(8 + k, j, c[i] >> 2);
    }
  }
}

void unpack(const uint8_t* in, int bits, uint8_t* c) {
  assert(bits == 2 || bits == 3 || bits == 4 || bits == 8);
  for (int i = 0; i < kD; ++i) {
    const uint8_t* q = in + i / 32 * 4 * bits;
    const int e = i % 32, j = e / 4, k = e % 4;
    int v;
    if (bits == 8) v = q[e];
    else if (bits == 4) v = (q[e % 16] >> (e / 16 * 4)) & 15;
    else if (bits == 2) v = (q[4 * (j / 4) + k] >> (j % 4 * 2)) & 3;
    else if (j < 6) v = (q[4 * (j % 3) + k] >> (j / 3 * 3)) & 7;
    else v = q[4 * (j - 6) + k] >> 6 | ((q[8 + k] >> j) & 1) << 2;
    c[i] = static_cast<uint8_t>(v);
  }
}

// ---- Rotation ----------------------------------------------------------------

static constexpr uint32_t kSignWords[4] = {RKV_SIGN_W0, RKV_SIGN_W1, RKV_SIGN_W2, RKV_SIGN_W3};

bool sign_negative(int e) { return (kSignWords[e >> 5] >> (e & 31)) & 1u; }

// Same butterfly order as hadamard128() in shaders/common.h: element bit 0,
// bit 1, then bits 2..6 (the lane bits).
void hadamard128(float* x) {
  for (int h = 1; h < kD; h <<= 1)
    for (int i = 0; i < kD; i += 2 * h)
      for (int j = i; j < i + h; ++j) {
        float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
  for (int i = 0; i < kD; ++i) x[i] *= 0.08838835f;
}

void rotate(const float* x, float* y) {
  for (int e = 0; e < kD; ++e) y[e] = sign_negative(e) ? -x[e] : x[e];
  hadamard128(y);
}

void unrotate(const float* y, float* x) {
  float t[kD];
  std::memcpy(t, y, sizeof t);
  hadamard128(t);
  for (int e = 0; e < kD; ++e) x[e] = sign_negative(e) ? -t[e] : t[e];
}

// ---- Quantizer -----------------------------------------------------------------

float step_over_sigma(int bits) {
  switch (bits) {
    case 2: return RKV_STEP2;
    case 3: return RKV_STEP3;
    case 4: return RKV_STEP4;
    case 8: return RKV_STEP8;
    default: assert(false); return 0;
  }
}

float level_value(int code, int bits, Levels lv) {
  if (lv == Levels::LloydMax) {
    if (bits == 2) return RKV_LLOYD2[code];
    if (bits == 3) return RKV_LLOYD3[code];
    if (bits == 4) return RKV_LLOYD4[code];
  }
  return static_cast<float>(code) - 0.5f * static_cast<float>((1 << bits) - 1);
}

int quantize_code(float u, int bits, Levels lv) {
  if (lv == Levels::LloydMax && bits <= 4) {
    const float* t = bits == 2 ? RKV_LLOYD2_T : bits == 3 ? RKV_LLOYD3_T : RKV_LLOYD4_T;
    const int n = (1 << bits) - 1;
    int code = 0;
    for (int j = 0; j < n; ++j) code += (u >= t[j]) ? 1 : 0;
    return code;
  }
  // u = x / step
  const int hi = (1 << bits) - 1;
  float f = std::floor(u) + static_cast<float>(1 << (bits - 1));
  return static_cast<int>(std::clamp(f, 0.0f, static_cast<float>(hi)));
}

namespace {

// As rkv_aim in common.h. A code c stands for unit * (c - middle), and that of
// element i may be from lo[i] to lo[i] + more.
void aim_codes(const float* x, const float* to, double unit, double middle, const uint8_t* lo, int more, uint8_t* codes) {
  double tt = 0, along = 0, u[kD], r[kD];
  for (int i = 0; i < kD; ++i) tt += double(to[i]) * to[i];
  if (!(tt > 0) || !std::isfinite(tt)) return;
  for (int i = 0; i < kD; ++i) {
    u[i] = to[i] / std::sqrt(tt);
    r[i] = x[i] - unit * (codes[i] - middle);
    along += u[i] * r[i];
  }
  for (int step = 0; step < RKV_AIM_STEPS; ++step) {
    double most = 0;
    int at = 0, by = 0;
    for (int i = 0; i < kD; ++i) {
      const int way = along * u[i] > 0 ? 1 : -1;
      if (codes[i] + way < lo[i] || codes[i] + way > lo[i] + more) continue;
      const double d = way * unit, du = d * u[i], worth = d * (2 * r[i] - d) + double(RKV_AIM_WEIGHT) * du * (2 * along - du);
      if (worth > most) most = worth, at = i, by = way;
    }
    if (by == 0) return;
    codes[at] = static_cast<uint8_t>(codes[at] + by);
    r[at] -= by * unit;
    along -= by * unit * u[at];
  }
}

}  // namespace

// Sums are made in double precision: where the GPU differs, it is its own
// rounding, not that of the reference.
void quantize(const float* x, int bits, Levels lv, Scale s, Quantized& q, const Aim& aim) {
  if (lv == Levels::LloydMax && bits == 8) lv = Levels::Uniform;
  double sum = 0;
  for (int i = 0; i < kD; ++i) sum += double(x[i]) * x[i];
  const float xx = q.xx = static_cast<float>(sum);
  if (!(xx > 0) || !std::isfinite(xx)) {
    const bool zero = xx == 0;
    for (int i = 0; i < kD; ++i) q.codes[i] = static_cast<uint8_t>(1 << (bits - 1));
    q.scale_bits = zero ? 0 : kHalfNan;
    q.scale = from_half_bits(q.scale_bits);
    q.err = zero ? 0 : INFINITY;
    q.xc = 0; q.cc = 0; q.cosine = 1;
    return;
  }
  const float sigma = std::sqrt(xx * (1.0f / kD));
  // The GPU uses the same expressions: one reciprocal, then a multiply.
  const float inv = lv == Levels::LloydMax ? 1.0f / sigma : 1.0f / (step_over_sigma(bits) * sigma);
  for (int i = 0; i < kD; ++i) q.codes[i] = static_cast<uint8_t>(quantize_code(x[i] * inv, bits, lv));
  double xc, cc;
  for (bool done = !aim.to || lv != Levels::Uniform;; done = true) {
    xc = cc = 0;
    for (int i = 0; i < kD; ++i) {
      const double c = level_value(q.codes[i], bits, lv);
      xc += x[i] * c;
      cc += c * c;
    }
    q.xc = static_cast<float>(xc);
    q.cc = static_cast<float>(cc);
    const float scale = static_cast<float>(s == Scale::Unbiased ? sum / xc : xc / cc);
    q.scale_bits = to_half_bits(std::min(scale, 65504.0f));
    q.scale = from_half_bits(q.scale_bits);
    if (done) break;
    const uint8_t lo[kD] = {};
    aim_codes(x, aim.to, q.scale, 0.5 * ((1 << bits) - 1), lo, (1 << bits) - 1, q.codes);
  }
  const double sc = q.scale;
  q.err = static_cast<float>(std::sqrt(std::max(sum - 2 * sc * xc + sc * sc * cc, 0.0)));
  q.cosine = static_cast<float>(xc / std::sqrt(sum * cc));
}

void dequantize(const uint8_t* codes, float scale, int bits, Levels lv, float* out) {
  if (lv == Levels::LloydMax && bits == 8) lv = Levels::Uniform;
  for (int i = 0; i < kD; ++i) out[i] = scale * level_value(codes[i], bits, lv);
}

namespace {

// The scale of a uniform code with this many levels for a standard normal
// value: the least-squares one (full = 0), the unbiased one (1), or between.
double normal_scale(int levels, double step, double full, double* error = nullptr) {
  auto density = [](double x) { return std::exp(-0.5 * x * x) * 0.3989422804014327; };
  auto below = [](double x) { return 0.5 * std::erfc(-x * 0.7071067811865476); };
  double xc = 0, cc = 0;
  for (int i = 0; i < levels; ++i) {
    const double lo = (i - levels / 2) * step, hi = lo + step, c = i - 0.5 * (levels - 1);
    const double p0 = i == 0 ? 0 : below(lo), p1 = i == levels - 1 ? 1 : below(hi);
    const double d0 = i == 0 ? 0 : density(lo), d1 = i == levels - 1 ? 0 : density(hi);
    xc += c * (d0 - d1);
    cc += c * c * (p1 - p0);
  }
  const double scale = full == 1 ? 1.0 / xc : full == 0 ? xc / cc : xc / cc * std::pow(cc / (xc * xc), full);
  if (error) *error = std::sqrt(1 - 2 * scale * xc + scale * scale * cc);
  return scale;
}

double full_of(Scale s) { return s == Scale::Unbiased ? 1 : 0; }

float nested_level(int code, int bits) { return static_cast<float>(code) - 0.5f * static_cast<float>((1 << bits) - 1); }

}  // namespace

float nested_gain(const Nested& n, int bits, double full) {
  const double f = static_cast<double>(1 << (bits - n.base));
  return static_cast<float>(normal_scale(1 << bits, n.step / f, full) * f / normal_scale(1 << n.base, n.step, full));
}

float nested_gain(const Nested& n, int bits, Scale s) { return nested_gain(n, bits, full_of(s)); }

double nested_error(const Nested& n, int bits, double full) {
  double error;
  normal_scale(1 << bits, n.step / static_cast<double>(1 << (bits - n.base)), full, &error);
  return error;
}

double nested_error(const Nested& n, int bits, Scale s) { return nested_error(n, bits, full_of(s)); }

double nested_noise(const Nested& n, int bits, Scale s) {
  const double e = nested_error(n, bits, s) / normal_scale(1 << n.base, n.step, full_of(s));
  return e * e;
}

void quantize_nested(const float* x, const Nested& n, int bits, Scale s, Quantized& q, const Aim& aim) {
  double sum = 0;
  for (int i = 0; i < kD; ++i) sum += double(x[i]) * x[i];
  const float xx = q.xx = static_cast<float>(sum);
  if (!(xx > 0) || !std::isfinite(xx)) {
    const bool zero = xx == 0;
    for (int i = 0; i < kD; ++i) q.codes[i] = static_cast<uint8_t>(1 << (bits - 1));
    q.scale_bits = zero ? 0 : kHalfNan;
    q.scale = from_half_bits(q.scale_bits);
    q.err = zero ? 0 : INFINITY;
    q.xc = 0; q.cc = 0; q.cosine = 1;
    return;
  }
  const float inv = 1.0f / (n.step * std::sqrt(xx * (1.0f / kD)));
  uint8_t lo[kD] = {};
  for (int i = 0; i < kD; ++i) q.codes[i] = static_cast<uint8_t>(quantize_code(x[i] * inv, n.base, Levels::Uniform));
  for (bool done = !aim.to;; done = true) {  // the base code
    double xc = 0, cc = 0;
    for (int i = 0; i < kD; ++i) {
      const double c = nested_level(q.codes[i], n.base);
      xc += x[i] * c;
      cc += c * c;
    }
    q.xc = static_cast<float>(xc);
    q.cc = static_cast<float>(cc);
    q.scale_bits = to_half_bits(std::min(static_cast<float>(s == Scale::Unbiased ? sum / xc : xc / cc), 65504.0f));
    q.scale = from_half_bits(q.scale_bits);
    if (done) break;
    aim_codes(x, aim.to, q.scale, 0.5 * ((1 << n.base) - 1), lo, (1 << n.base) - 1, q.codes);
  }
  // The rest: bit by bit, or all at once.
  for (int from = n.base, to; from < bits; from = to) {
    to = aim.to && aim.all ? from + 1 : bits;
    const int parts = 1 << (to - from), left = 1 << (to - n.base);
    for (int i = 0; i < kD; ++i) {
      lo[i] = static_cast<uint8_t>(q.codes[i] * parts);
      const float u = std::floor(x[i] * inv * static_cast<float>(left)) + static_cast<float>(1 << (to - 1));
      q.codes[i] = static_cast<uint8_t>(std::clamp(u, float(lo[i]), float(lo[i] + parts - 1)));
    }
    if (aim.to && aim.all) aim_codes(x, aim.to, double(q.scale) * nested_gain(n, to, s) / left, 0.5 * ((1 << to) - 1), lo, 1, q.codes);
  }
  float y[kD];
  double e2 = 0, xy = 0, yy = 0;
  dequantize_nested(q.codes, q.scale, n, bits, s, y);
  for (int i = 0; i < kD; ++i) {
    e2 += (double(x[i]) - y[i]) * (double(x[i]) - y[i]);
    xy += double(x[i]) * y[i];
    yy += double(y[i]) * y[i];
  }
  q.err = static_cast<float>(std::sqrt(e2));
  q.cosine = static_cast<float>(xy / std::sqrt(sum * yy));
}

void add_plane(const uint8_t* row, uint8_t* codes) {
  for (int e = 0; e < kD; ++e) {
    const int quarter = e / 32, bit = 8 * (e % 4) + e % 32 / 4;
    codes[e] = static_cast<uint8_t>(codes[e] << 1 | (row[quarter * 4 + bit / 8] >> (bit % 8) & 1));
  }
}

void dequantize_nested(const uint8_t* codes, float scale, const Nested& n, int bits, Scale s, float* out) {
  const float sc = scale * nested_gain(n, bits, s) / static_cast<float>(1 << (bits - n.base));
  for (int i = 0; i < kD; ++i) out[i] = sc * nested_level(codes[i], bits);
}

void affine_group(float* x, int n, int stride, int bits) {
  float mn = x[0], mx = x[0];
  for (int i = 1; i < n; ++i) {
    mn = std::min(mn, x[i * stride]);
    mx = std::max(mx, x[i * stride]);
  }
  const float top = static_cast<float>((1 << bits) - 1);
  const float step = round_to_half((mx - mn) / top), lo = round_to_half(mn);
  for (int i = 0; i < n; ++i) {
    float& v = x[i * stride];
    v = step > 0 ? lo + std::clamp(std::nearbyint((v - lo) / step), 0.0f, top) * step : lo;
  }
}

}  // namespace rkv::ref
