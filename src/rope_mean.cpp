#include "rope_mean.h"

#include <cmath>
#include <complex>

#include "error.h"

namespace rkv {

std::vector<float> rope_frequencies(double base) {
  std::vector<float> f(RKV_D / 2);
  for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(1.0 / std::pow(base, 2.0 * double(i) / RKV_D));
  return f;
}

std::vector<RkvTurn> rope_turns(const std::vector<float>& inv_freq, uint32_t tokens) {
  if (inv_freq.size() != RKV_D / 2) fatal("a mean that turns with RoPE needs the frequencies of the model");
  std::vector<RkvTurn> out(inv_freq.size());
  for (size_t i = 0; i < out.size(); ++i) {
    const double f = inv_freq[i], half = std::sin(0.5 * f);
    // The mean of cos(f (j - 15.5)) over j = 0 .. 31; that of the sine is 0.
    const double keep = half == 0 ? 1.0 : std::sin(0.5 * RKV_BLOCK * f) / (RKV_BLOCK * half);
    double c = 0, s = 0, all = 0;
    const std::complex<double> one = std::polar(1.0, f);
    std::complex<double> z = std::polar(1.0, f * RKV_HOT);
    for (uint32_t at = RKV_HOT; at < tokens; ++at, z *= one) {
      const double w = 1.0 / at;
      c += w * z.real();
      s += w * z.imag();
      all += w;
    }
    out[i] = {inv_freq[i], float(keep), all > 0 ? float(c / all) : 1.0f, all > 0 ? float(s / all) : 0.0f};
  }
  return out;
}

}  // namespace rkv
