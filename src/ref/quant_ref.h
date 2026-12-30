// CPU reference for packing, rotation and the per-vector quantizer.
// Every GPU kernel that touches these formats is tested against this code.
#pragma once

#include <cstddef>
#include <cstdint>

#include "../../shaders/common.h"

namespace rkv::ref {

inline constexpr int kD = RKV_D;
inline constexpr int kBlock = RKV_BLOCK;
inline constexpr int kHot = RKV_HOT;
inline constexpr int kSinks = RKV_SINKS;
inline constexpr int kHistBins = RKV_HBINS;

enum class Levels : int { Uniform = 0, LloydMax = 1 };
// The scale kept with the code c of a vector x. The least-squares one, x.c / c.c,
// has the smallest error, but gives every vector back too short, by its squared
// error: 4% with 3 bits, 12% with 2. The unbiased one, x.x / x.c, gives back its
// full length along x. Its error is a little larger and has no part along x, so
// sums over many vectors lose most of it.
enum class Scale : int { LeastSquares = 0, Unbiased = 1 };
enum class Trigger : uint32_t { None = RKV_TRIG_NONE, L2 = RKV_TRIG_L2, SmallNorm = RKV_TRIG_NORM, Random = RKV_TRIG_RAND };

// IEEE binary16 conversions with round-to-nearest-even, as the GPU does.
uint16_t to_half_bits(float f);
float from_half_bits(uint16_t h);
inline float round_to_half(float f) { return from_half_bits(to_half_bits(f)); }
inline constexpr uint16_t kHalfNan = 0x7E00;

// INT8 pool rows: scale = max|x| / 127 rounded to FP16, q = x / scale rounded
// to nearest even and clamped to [-127, 127]; a zero row has scale 0, a row
// with a NaN or an infinity a NaN scale.
void quantize_row8(const uint16_t* src, int8_t* q, uint16_t* scale);
void dequantize_row8(const int8_t* q, uint16_t scale, float* out);

// ---- Packed codes -----------------------------------------------------------
// The layout is described in shaders/common.h.
int code_bytes(int bits);
void pack(const uint8_t* codes, int bits, uint8_t* out);
void unpack(const uint8_t* in, int bits, uint8_t* codes);

// ---- Rotation ----------------------------------------------------------------
bool sign_negative(int e);
void hadamard128(float* x);                 // in place, normalized, self-inverse
void rotate(const float* x, float* y);      // y = H D x / sqrt(128)
void unrotate(const float* y, float* x);    // x = D H y / sqrt(128)

// ---- Quantizer -----------------------------------------------------------------
float step_over_sigma(int bits);            // uniform step / sigma
float level_value(int code, int bits, Levels lv);
int quantize_code(float x_over_sigma, int bits, Levels lv);  // uses the step for uniform levels

struct Quantized {
  uint8_t codes[kD];
  uint16_t scale_bits = 0;  // stored scale, IEEE half
  float scale = 0;          // value of the stored half
  float xx = 0, xc = 0, cc = 0;
  float err = 0;            // ||x - scale * c|| with the stored scale
  float cosine = 1;
};

// A direction that the error of a code shall have almost no part along: that
// of the query which is expected to read the vector (../rope_mean.h).
struct Aim {
  const float* to = nullptr;  // null: none
  bool all = false;           // nested codes: the shorter forms of the code as well
};

// A vector that holds a NaN or an infinity gets a NaN scale and an infinite
// error, which no other vector has.
void quantize(const float* x, int bits, Levels lv, Scale s, Quantized& q, const Aim& aim = {});
void dequantize(const uint8_t* codes, float scale, int bits, Levels lv, float* out);

// Nested uniform codes. Every bit after the first `base` halves the cells, so
// that the first `base` bits of a longer code are the base code: extra bits
// can be dropped later without touching the rest. Only the scale of the base
// code is stored. That of a longer code is it, times a gain that depends on
// the widths alone: the ratio of the two best scales for normal data.
struct Nested {
  int base = 3;              // bits of the base code
  float step = RKV_STEP3;    // its step over the rms of the vector
};
float nested_gain(const Nested& n, int bits, Scale s);
// The same for scales that give back this share of the length that is lost
// with the least-squares one: 1 is the unbiased scale.
float nested_gain(const Nested& n, int bits, double full);
// The error of normal data over their length, at `bits` bits.
double nested_error(const Nested& n, int bits, Scale s);
double nested_error(const Nested& n, int bits, double full);
// The variance of an element of that error, over the square of the stored scale.
double nested_noise(const Nested& n, int bits, Scale s);
// q.codes has `bits` bits, q.scale is the stored one, q.err the error of
// dequantize_nested. Broken vectors are treated as by quantize.
void quantize_nested(const float* x, const Nested& n, int bits, Scale s, Quantized& q, const Aim& aim = {});
// One more bit for every code, from the 16 bytes of a row of a plane (common.h).
void add_plane(const uint8_t* row, uint8_t* codes);
void dequantize_nested(const uint8_t* codes, float scale, const Nested& n, int bits, Scale s, float* out);

// Affine (min/max) quantizer over one group of n values that lie `stride`
// apart, replaced by what is read back: lo + code * step, lo and step kept as
// FP16. For the probe and for other methods as baselines: int4 in groups of 32
// along the vector; KIVI's Keys, one channel over 32 tokens.
void affine_group(float* x, int n, int stride, int bits);

}  // namespace rkv::ref
