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

enum class Stream : int { K = 0, V = 1 };
enum class Levels : int { Uniform = 0, LloydMax = 1 };
enum class Trigger : uint32_t { None = RKV_TRIG_NONE, L2 = RKV_TRIG_L2, SmallNorm = RKV_TRIG_NORM, Random = RKV_TRIG_RAND };

// IEEE binary16 conversions with round-to-nearest-even, as the GPU does.
uint16_t to_half_bits(float f);
float from_half_bits(uint16_t h);
inline float round_to_half(float f) { return from_half_bits(to_half_bits(f)); }

// INT8 pool rows: scale = max|x| / 127 rounded to FP16, q = x / scale rounded
// to nearest even and clamped to [-127, 127]; a zero row has scale 0.
void quantize_row8(const uint16_t* src, int8_t* q, uint16_t* scale);
void dequantize_row8(const int8_t* q, uint16_t scale, float* out);

// ---- Packed codes -----------------------------------------------------------
// Lane l of 32 holds elements 4l..4l+3. 3-bit: lanes 2m and 2m+1 share bytes
// 3m..3m+2 (24 bits, even lane in the low 12). 4-bit: element e is nibble e.
// 8-bit: element e is byte e.
int code_bytes(int bits);
void pack(const uint8_t* codes, int bits, uint8_t* out);
void unpack(const uint8_t* in, int bits, uint8_t* codes);
// Literal emulation of unpack3() in shaders/common.h for one lane.
void unpack3_lane(const uint8_t* v, int lane, uint8_t out[4]);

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

// Keys use the unbiased scale xx/xc, Values the least-squares scale xc/cc.
void quantize(const float* x, int bits, Levels lv, Stream s, Quantized& q);
void dequantize(const uint8_t* codes, float scale, int bits, Levels lv, float* out);

// Per-vector affine (min/max) quantizer, used only by the phase-4 probe.
void affine_roundtrip(const float* x, int bits, float* out);

}  // namespace rkv::ref
