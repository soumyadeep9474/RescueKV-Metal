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
  for (int e = 0; e < kD; ++e) amax = std::max(amax, std::fabs(from_half_bits(src[e])));
  const uint16_t sh = to_half_bits(amax / 127.0f);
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
  switch (bits) {
    case 3:
      for (int m = 0; m < 16; ++m) {
        const uint8_t* e = c + 8 * m;  // lane 2m: elements 8m..8m+3, lane 2m+1: 8m+4..8m+7
        uint32_t lo = e[0] | (e[1] << 3) | (e[2] << 6) | (e[3] << 9);
        uint32_t hi = e[4] | (e[5] << 3) | (e[6] << 6) | (e[7] << 9);
        uint32_t t = lo | (hi << 12);
        out[3 * m + 0] = static_cast<uint8_t>(t);
        out[3 * m + 1] = static_cast<uint8_t>(t >> 8);
        out[3 * m + 2] = static_cast<uint8_t>(t >> 16);
      }
      break;
    case 4:
      for (int i = 0; i < kD / 2; ++i) out[i] = static_cast<uint8_t>(c[2 * i] | (c[2 * i + 1] << 4));
      break;
    case 8:
      std::memcpy(out, c, kD);
      break;
    default:
      assert(false && "bits must be 3, 4 or 8");
  }
}

void unpack3_lane(const uint8_t* v, int lane, uint8_t out[4]) {
  uint16_t b = static_cast<uint16_t>((3 * lane) >> 1);
  uint16_t w = static_cast<uint16_t>(v[b] | (v[b + 1] << 8));
  w = static_cast<uint16_t>(w >> (4 * (lane & 1)));
  for (int j = 0; j < 4; ++j) out[j] = static_cast<uint8_t>((w >> (3 * j)) & 7);
}

void unpack(const uint8_t* in, int bits, uint8_t* c) {
  switch (bits) {
    case 3:
      for (int lane = 0; lane < 32; ++lane) unpack3_lane(in, lane, c + 4 * lane);
      break;
    case 4:
      for (int e = 0; e < kD; ++e) c[e] = static_cast<uint8_t>((in[e / 2] >> (4 * (e & 1))) & 15);
      break;
    case 8:
      std::memcpy(c, in, kD);
      break;
    default:
      assert(false && "bits must be 3, 4 or 8");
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
    case 3: return RKV_STEP3;
    case 4: return RKV_STEP4;
    case 8: return RKV_STEP8;
    default: assert(false); return 0;
  }
}

float level_value(int code, int bits, Levels lv) {
  if (lv == Levels::LloydMax) {
    if (bits == 3) return RKV_LLOYD3[code];
    if (bits == 4) return RKV_LLOYD4[code];
  }
  return static_cast<float>(code) - 0.5f * static_cast<float>((1 << bits) - 1);
}

int quantize_code(float u, int bits, Levels lv) {
  if (lv == Levels::LloydMax && (bits == 3 || bits == 4)) {
    const float* t = bits == 3 ? RKV_LLOYD3_T : RKV_LLOYD4_T;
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

void quantize(const float* x, int bits, Levels lv, Stream s, Quantized& q) {
  if (lv == Levels::LloydMax && bits == 8) lv = Levels::Uniform;
  float xx = 0;
  for (int i = 0; i < kD; ++i) xx += x[i] * x[i];
  q.xx = xx;
  if (!(xx > 0)) {
    for (int i = 0; i < kD; ++i) q.codes[i] = static_cast<uint8_t>(1 << (bits - 1));
    q.scale_bits = 0; q.scale = 0; q.xc = 0; q.cc = 0; q.err = 0; q.cosine = 1;
    return;
  }
  const float sigma = std::sqrt(xx * (1.0f / kD));
  // The GPU uses the same expressions: one reciprocal, then a multiply.
  const float inv = lv == Levels::LloydMax ? 1.0f / sigma : 1.0f / (step_over_sigma(bits) * sigma);
  float xc = 0, cc = 0;
  for (int i = 0; i < kD; ++i) {
    int code = quantize_code(x[i] * inv, bits, lv);
    q.codes[i] = static_cast<uint8_t>(code);
    float c = level_value(code, bits, lv);
    xc += x[i] * c;
    cc += c * c;
  }
  q.xc = xc;
  q.cc = cc;
  float scale = (s == Stream::K) ? xx / xc : xc / cc;
  scale = std::min(scale, 65504.0f);
  q.scale_bits = to_half_bits(scale);
  q.scale = from_half_bits(q.scale_bits);
  const float sc = q.scale;
  float e2 = xx - 2.0f * sc * xc + sc * sc * cc;
  q.err = std::sqrt(std::max(e2, 0.0f));
  q.cosine = xc / std::sqrt(xx * cc);
}

void dequantize(const uint8_t* codes, float scale, int bits, Levels lv, float* out) {
  if (lv == Levels::LloydMax && bits == 8) lv = Levels::Uniform;
  for (int i = 0; i < kD; ++i) out[i] = scale * level_value(codes[i], bits, lv);
}

void affine_roundtrip(const float* x, int bits, float* out) {
  float mn = x[0], mx = x[0];
  for (int i = 1; i < kD; ++i) { mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); }
  const int hi = (1 << bits) - 1;
  const float step = round_to_half((mx - mn) / static_cast<float>(hi));
  const float zero = round_to_half(mn);
  if (!(step > 0)) {
    for (int i = 0; i < kD; ++i) out[i] = zero;
    return;
  }
  for (int i = 0; i < kD; ++i) {
    float c = std::clamp(std::nearbyint((x[i] - zero) / step), 0.0f, static_cast<float>(hi));
    out[i] = zero + c * step;
  }
}

}  // namespace rkv::ref
