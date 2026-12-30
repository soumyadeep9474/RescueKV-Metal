// The experimental cache against the CPU references of its quantizers.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <vector>

#include "../bench/lab_cache.h"
#include "../src/rope_mean.h"
#include "cache_driver.h"
#include "runner.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

// What a sealed vector should read back as, from its FP16 values. bits: of its
// code, if codes are nested. to: the expected query of its block, or null.
void expected(const LabProfile& p, int s, const uint16_t* x, const float* mu, const float* to, bool kept, int nested_bits, float* out) {
  const ref::Scale scale = p.full[s] == 1 ? ref::Scale::Unbiased : ref::Scale::LeastSquares;
  float v[128], y[128], r[128];
  for (int e = 0; e < 128; ++e) v[e] = ref::from_half_bits(x[e]);
  if (kept && !p.q.pool8) {
    std::memcpy(out, v, sizeof v);
    return;
  }
  for (int e = 0; e < 128 && !kept; ++e) v[e] -= mu[e];
  if (p.q.rotate) ref::rotate(v, y);
  else std::memcpy(y, v, sizeof y);
  float turned[128];
  if (to && p.q.rotate) ref::rotate(to, turned), to = turned;
  const ref::Aim aim{s == 0 && p.aim > 0 ? to : nullptr, p.aim == 2};
  if (kept) {
    uint16_t h[128], scale;
    int8_t q[128];
    for (int e = 0; e < 128; ++e) h[e] = ref::to_half_bits(y[e]);
    ref::quantize_row8(h, q, &scale);
    ref::dequantize_row8(q, scale, r);
  } else if (p.nested) {
    ref::Quantized q;
    ref::quantize_nested(y, p.nest(uint32_t(s)), nested_bits, scale, q, aim);
    ref::dequantize_nested(q.codes, q.scale, p.nest(uint32_t(s)), nested_bits, scale, r);
  } else {
    ref::Quantized q;
    const int bits = s == 0 ? p.q.kbits : p.q.vbits;
    const ref::Levels lv = (s == 0 ? p.q.klloyd : p.q.vlloyd) ? ref::Levels::LloydMax : ref::Levels::Uniform;
    ref::quantize(y, bits, lv, scale, q, aim);
    ref::dequantize(q.codes, q.scale, bits, lv, r);
  }
  if (p.q.rotate) ref::unrotate(r, out);
  else std::memcpy(out, r, sizeof r);
  for (int e = 0; e < 128 && !kept; ++e) out[e] += mu[e];
}

}  // namespace

TEST(lab_cache, matches_reference) {
  Device dev;
  Allocator al(dev);
  const ModelDims d{2, 8, 2, 128};
  const uint32_t len = 700, cap = 736;
  const test::Inputs in(d, len, 21);
  for (const char* spec : {"lab:k3-v3-rot-none-ctrk+top5+int8", "lab:k3-v3-rot-none-ctrk+pairs4", "lab:k3lm-v4-norot-none+top10+model+scaled",
                           "lab:k3-v3-rot-none-ctrk+top5+elastic", "lab:k3-v3-rot-none-ctrk+ktop3+vtop7+new5+elasticnew+int8",
                           "lab:k3-v3-rot-none-ctrk+top5+int8+nest30", "lab:k3-v3-norot-none+nest0+base2+step1.2+planeskvkvkkv",
                           "lab:k3-v3-rot-none-ctrk+top5+nest60+err2", "lab:k3-v3-rot-none-ctrk+top5+nest60+out1",
                           "lab:k4-v2-rot-none-ctrk+top5+vfull1", "lab:k4-v2-rot-none-ctrk-unbv+nest60+kfull0",
                           "lab:k3-v3-rot-none-ctrk+turn+top5+seen0.25", "lab:k3-v3-rot-none-ctrk+turn+aim+top5",
                           "lab:k4-v2-rot-none-ctrk-unbv+turn+aimall+top5+nest60+err2+seen0.25+pseen0.25",
                           "lab:k4-v2-norot-none-ctrk-unbv+aim+nest60",
                           "lab:int4g32", "lab:kivi2+w128", "lab:kivi4"}) {
    LabProfile p;
    CHECK(parse_lab(spec, p));
    KeyFacts facts;
    facts.inv_freq = rope_frequencies(1e6);
    LabCache cache(dev, al, d, cap, p, 128, facts);
    test::Driver drv(dev, al, d, 128);
    // Prefill in uneven chunks, then token by token.
    for (uint32_t n : {100u, 128u, 32u, 5u, 128u, 128u}) drv.forward(cache, in, n);
    while (cache.length() < len) drv.forward(cache, in, 1);
    const uint32_t sealed = cache.sealed();
    CHECK(sealed == lab_sealed(len, p.window) && cache.allocated_bytes() == lab_bytes(p, d, cap, 128));

    double worst = 0, untouched = 0, error = 0, expected_error = 0;
    size_t moved = 0, vectors = 0;
    std::vector<uint16_t> x(size_t(len) * 128);
    std::vector<float> want(size_t(len) * 128);
    for (uint32_t l = 0; l < d.n_layer; ++l)
      for (int s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < d.n_kv; ++h) {
          for (uint32_t t = 0; t < len; ++t)
            for (int e = 0; e < 128; ++e)
              x[t * 128 + e] = ref::to_half_bits((s == 0 ? in.k : in.v)[l][(size_t(t) * d.n_kv + h) * 128 + e]);
          std::vector<float> mu(128, 0.0f);
          if (s == 0 && p.q.center) {  // tokens 1..99: those present at the first seal
            for (int e = 0; e < 128; ++e) {
              double sum = 0;
              for (int t = 1; t < 100; ++t) sum += ref::from_half_bits(x[t * 128 + e]);
              mu[e] = float(sum / 99);
            }
          }
          if (p.format == LabProfile::Format::Rescue) {
            for (uint32_t t = 0; t < sealed; ++t) {
              const size_t block = (size_t(h) * (cap / 32) + t / 32) * 128;
              expected(p, s, &x[t * 128], s == 0 && p.turn ? cache.block_means(l) + block : mu.data(),
                       p.rope_mean() ? cache.block_queries(l) + block : nullptr, cache.keeper().kept(cache.keeper().row(l, uint32_t(s), h, t)),
                       p.nested ? int(cache.planes().bits(cache.keeper().row(l, uint32_t(s), h, t))) : 0, &want[t * 128]);
            }
          } else {
            for (size_t i = 0; i < want.size(); ++i) want[i] = ref::from_half_bits(x[i]);
            for (uint32_t t = 0; t < sealed; ++t) {
              if (p.format == LabProfile::Format::Kivi && s == 0) {
                if (t % 32 == 0)
                  for (int e = 0; e < 128; ++e) ref::affine_group(&want[t * 128 + e], 32, 128, p.q.kbits);
              } else {
                for (int g = 0; g < 4; ++g) ref::affine_group(&want[t * 128 + g * 32], 32, 1, p.q.vbits);
              }
            }
          }
          const uint16_t* got = (s == 0 ? cache.keys() : cache.values()).as<uint16_t>() + (size_t(l) * d.n_kv + h) * cap * 128;
          for (uint32_t t = 0; t < len; ++t) {
            double num = 0, den = 0;
            for (int e = 0; e < 128; ++e) {
              const double a = ref::from_half_bits(got[t * 128 + e]), b = t < sealed ? want[t * 128 + e] : ref::from_half_bits(x[t * 128 + e]);
              num += (a - b) * (a - b);
              den += b * b;
              if (t < sealed) {
                const double exact = ref::from_half_bits(x[t * 128 + e]);
                error += (a - exact) * (a - exact);
                expected_error += (b - exact) * (b - exact);
              }
            }
            const double rel = std::sqrt(num / den);
            (t < sealed ? worst : untouched) = std::max(t < sealed ? worst : untouched, rel);
            moved += t < sealed && rel > 2e-3;
            vectors += t < sealed;
          }
        }
    ctx.metric(std::string(spec) + ": worst rel L2 of a sealed vector", worst);
    ctx.metric(std::string(spec) + ": vectors with a code one step off", double(moved));
    ctx.metric(std::string(spec) + ": squared error over the expected one", error / expected_error);
    // A value next to a rounding boundary can get the neighboring 3-bit code
    // on the GPU, 0.05 of the vector's length away. That is rare, but not
    // for an INT8 row that lost its place: it is quantized a second time, and
    // INT8 moves one element in a hundred over a boundary. Both codes are
    // equally good there. With a window of INT8 rows every row goes this way.
    const bool codes = p.format == LabProfile::Format::Rescue, all8 = p.q.pool8 && (p.newest > 0 || p.free == LabProfile::Free::Newest);
    CHECK(untouched == 0 && worst < (all8 ? 0.25 : codes ? 0.12 : 2e-3));
    CHECK(double(moved) <= (all8 ? 1.0 : p.q.pool8 ? 0.02 : codes ? 0.001 : 0.0) * double(vectors));
    CHECK(std::fabs(error / expected_error - 1) < (p.q.pool8 ? 2e-3 : 1e-4));
  }
}

// One pool for the whole model takes rows where they are needed most; its
// caches must stay consistent when they start over.
TEST(lab_cache, starts_over) {
  Device dev;
  Allocator al(dev);
  const ModelDims d{2, 8, 2, 128};
  const test::Inputs in(d, 300, 5);
  LabProfile p;
  CHECK(parse_lab("lab:k3-v3-rot-none-ctrk+top5+int8+model+scaled", p));
  LabCache cache(dev, al, d, 320, p, 64);
  test::Driver drv(dev, al, d, 64);
  const size_t bytes = size_t(2) * 2 * 320 * 256;
  drv.fill(cache, in, 300);
  const std::vector<uint8_t> k(static_cast<const uint8_t*>(cache.keys().data()), static_cast<const uint8_t*>(cache.keys().data()) + bytes);
  const SealTotals before = cache.totals(0);
  cache.reset();
  CHECK(cache.sealed() == 0 && cache.totals(0).rescued == 0);
  drv.fill(cache, in, 300);
  CHECK(std::memcmp(k.data(), cache.keys().data(), bytes) == 0 && cache.totals(0).rescued == before.rescued);
  CHECK(cache.totals(0).rescued + cache.totals(1).rescued == cache.keeper().room(0, cache.sealed()));
}
