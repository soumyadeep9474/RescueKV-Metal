// Phase 1: CPU reference for packing, rotation, quantizer, seal and attention.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#include "../src/ref/cache_ref.h"
#include "../src/ref/quant_ref.h"
#include "runner.h"
#include "util.h"

using namespace rkv::ref;
using rkv::test::Rng;

TEST(ref, pack_roundtrip) {
  Rng rng(1);
  const int kVectors = 100000;
  for (int bits : {2, 3, 4, 8}) {
    long bad = 0;
    for (int n = 0; n < kVectors; ++n) {
      uint8_t c[kD], back[kD], packed[128];
      for (int e = 0; e < kD; ++e) c[e] = static_cast<uint8_t>(rng.u32() & ((1u << bits) - 1));
      std::memset(packed, 0xAB, sizeof packed);
      pack(c, bits, packed);
      unpack(packed, bits, back);
      bad += std::memcmp(c, back, kD) != 0;
      // The layout is made for whole words: masks and shifts of the words of a
      // quarter give its codes as bytes, in order (rkv_quarter2 to
      // rkv_quarter4 in shaders/common.h).
      for (int u = 0; u < 4 && bits != 8; ++u) {
        uint32_t w[4] = {}, b[8] = {};
        std::memcpy(w, packed + u * 4 * bits, size_t(4 * bits));
        if (bits == 2) {
          for (int i = 0; i < 8; ++i) b[i] = (w[i / 4] >> (2 * (i % 4))) & 0x03030303u;
          bad += std::memcmp(b, c + 32 * u, 32) != 0;
          continue;
        }
        for (int i = 0; i < bits; ++i) {
          b[i] = w[i] & (bits == 3 ? 0x07070707u : 0x0F0F0F0Fu);
          b[i + bits] = (w[i] >> bits) & (bits == 3 ? 0x07070707u : 0x0F0F0F0Fu);
        }
        if (bits == 3)
          for (int i = 0; i < 2; ++i) b[6 + i] = ((w[i] >> 6) & 0x03030303u) | ((w[2] >> (4 + i)) & 0x04040404u);
        bad += std::memcmp(b, c + 32 * u, 32) != 0;
      }
      for (int i = code_bytes(bits); i < 128; ++i) bad += packed[i] != 0xAB;  // nothing past the row
    }
    ctx.metric("bits " + std::to_string(bits) + ": vectors with a mismatch", static_cast<double>(bad));
    CHECK(bad == 0);
  }
}

TEST(ref, rotation_roundtrip) {
  Rng rng(2);
  double worst_rt = 0, worst_matrix = 0, worst_norm = 0;
  for (int n = 0; n < 100000; ++n) {
    float x[kD], y[kD], z[kD];
    const double s = std::exp(4.0 * (rng.uniform() - 0.5));  // scales from 0.14 to 7.4
    for (int e = 0; e < kD; ++e) x[e] = static_cast<float>(s * rng.gauss());
    if (n % 4 == 0) x[rng.u32() % kD] *= 50.0f;  // one dominant coordinate
    rotate(x, y);
    unrotate(y, z);
    worst_rt = std::max(worst_rt, rel_l2(z, x, kD));
    double nx = 0, ny = 0;
    for (int e = 0; e < kD; ++e) { nx += double(x[e]) * x[e]; ny += double(y[e]) * y[e]; }
    worst_norm = std::max(worst_norm, std::fabs(std::sqrt(ny / nx) - 1.0));
    if (n < 2000) {  // explicit matrix: y_i = sum_j (-1)^popcount(i&j) s_j x_j / sqrt(128)
      float ref[kD];
      for (int i = 0; i < kD; ++i) {
        double acc = 0;
        for (int j = 0; j < kD; ++j) {
          double v = sign_negative(j) ? -x[j] : x[j];
          acc += (std::popcount(static_cast<unsigned>(i & j)) & 1) ? -v : v;
        }
        ref[i] = static_cast<float>(acc / std::sqrt(128.0));
      }
      worst_matrix = std::max(worst_matrix, rel_l2(y, ref, kD));
    }
  }
  ctx.metric("max rel L2 of unrotate(rotate(x)) - x", worst_rt);
  ctx.metric("max rel L2 of rotate(x) vs explicit H*D/sqrt(128)", worst_matrix);
  ctx.metric("max | |rotate(x)|/|x| - 1 |", worst_norm);
  CHECK(worst_rt < 1e-5);
  CHECK(worst_matrix < 1e-5);
  CHECK(worst_norm < 1e-5);
}

TEST(ref, gaussian_quantizer) {
  Rng rng(3);
  const int kVectors = 100000;
  struct Acc { double rel = 0, cosine = 0, mse = 0, dot_ratio = 0, formula_gap = 0; };
  auto run = [&](int bits, Levels lv, Scale s) {
    Acc a;
    for (int n = 0; n < kVectors; ++n) {
      float x[kD], xh[kD];
      const double sc = std::exp(3.0 * (rng.uniform() - 0.5));
      for (int e = 0; e < kD; ++e) x[e] = static_cast<float>(sc * rng.gauss());
      Quantized q;
      quantize(x, bits, lv, s, q);
      dequantize(q.codes, q.scale, bits, lv, xh);
      double d2 = 0, xx = 0, xd = 0;
      for (int e = 0; e < kD; ++e) {
        d2 += (double(x[e]) - xh[e]) * (double(x[e]) - xh[e]);
        xx += double(x[e]) * x[e];
        xd += double(x[e]) * xh[e];
      }
      a.rel += std::sqrt(d2 / xx);
      a.mse += d2 / xx;
      a.cosine += q.cosine;
      a.dot_ratio += xd / xx;
      a.formula_gap = std::max(a.formula_gap, std::fabs(q.err - std::sqrt(d2)) / std::sqrt(xx));
    }
    a.rel /= kVectors; a.cosine /= kVectors; a.mse /= kVectors; a.dot_ratio /= kVectors;
    return a;
  };
  const Acc v3 = run(3, Levels::Uniform, Scale::LeastSquares);
  const Acc k3 = run(3, Levels::Uniform, Scale::Unbiased);
  const Acc v3l = run(3, Levels::LloydMax, Scale::LeastSquares);
  const Acc v2 = run(2, Levels::Uniform, Scale::LeastSquares);
  const Acc u2 = run(2, Levels::Uniform, Scale::Unbiased);
  const Acc v2l = run(2, Levels::LloydMax, Scale::LeastSquares);
  const Acc v4 = run(4, Levels::Uniform, Scale::LeastSquares);
  const Acc v8 = run(8, Levels::Uniform, Scale::LeastSquares);
  ctx.metric("3-bit uniform, V scale: mean relative error", v3.rel);
  ctx.metric("3-bit uniform, V scale: mean cosine", v3.cosine);
  ctx.metric("3-bit uniform, K scale: mean relative error", k3.rel);
  ctx.metric("3-bit uniform, K scale: mean <x,xhat>/<x,x>", k3.dot_ratio);
  ctx.metric("3-bit uniform, V scale: mean <x,xhat>/<x,x>", v3.dot_ratio);
  ctx.metric("3-bit Lloyd-Max, V scale: mean relative error", v3l.rel);
  ctx.metric("Lloyd-Max squared-error change vs uniform", v3l.mse / v3.mse - 1.0);
  ctx.metric("2-bit uniform, V scale: mean squared relative error", v2.mse);
  ctx.metric("2-bit uniform, V scale: mean <x,xhat>/<x,x>", v2.dot_ratio);
  ctx.metric("2-bit uniform, unbiased scale: mean squared relative error", u2.mse);
  ctx.metric("2-bit uniform, unbiased scale: mean <x,xhat>/<x,x>", u2.dot_ratio);
  ctx.metric("2-bit Lloyd-Max, V scale: mean squared relative error", v2l.mse);
  ctx.metric("4-bit uniform, V scale: mean relative error", v4.rel);
  ctx.metric("8-bit uniform, V scale: mean relative error", v8.rel);
  ctx.metric("max |err formula - direct| / |x|", std::max({v3.formula_gap, k3.formula_gap, v3l.formula_gap}));
  CHECK(v3.rel > 0.17 && v3.rel < 0.21);
  CHECK(k3.rel > 0.17 && k3.rel < 0.21);
  CHECK(v3.cosine > 0.975 && v3.cosine < 0.99);
  CHECK(std::fabs(k3.dot_ratio - 1.0) < 2e-3);    // unbiased dot products
  CHECK(v3.dot_ratio < 0.975);                     // least squares shrinks
  CHECK(v3l.mse < v3.mse);
  CHECK(v4.rel < 0.12 && v8.rel < 0.012);
  // For normal data the best scales give 0.1188 and 0.1175.
  CHECK(v2.mse > 0.115 && v2.mse < 0.122 && v2l.mse < v2.mse);
  // The least-squares scale takes its squared error from the length, the
  // unbiased one takes nothing and has e^2 / (1 - e^2).
  CHECK(std::fabs(v2.dot_ratio - (1 - v2.mse)) < 1e-3 && std::fabs(u2.dot_ratio - 1) < 1e-3);
  CHECK(u2.mse > v2.mse && std::fabs(u2.mse / (v2.mse / (1 - v2.mse)) - 1) < 0.01);
  CHECK(std::max({v3.formula_gap, k3.formula_gap, v3l.formula_gap}) < 1e-4);

  // Zero vector: scale 0, error 0.
  float z[kD] = {};
  Quantized q;
  quantize(z, 3, Levels::Uniform, Scale::Unbiased, q);
  CHECK(q.scale_bits == 0 && q.err == 0);
}

namespace {
// Random rotated-looking vectors with a spread of norms, stored as half bits.
void make_vectors(Rng& rng, size_t n, uint16_t* out, float* norms) {
  for (size_t t = 0; t < n; ++t) {
    const double sc = std::exp(1.5 * rng.gauss());
    double nn = 0;
    for (int e = 0; e < kD; ++e) {
      out[t * kD + e] = to_half_bits(static_cast<float>(sc * rng.gauss()));
      const double v = from_half_bits(out[t * kD + e]);
      nn += v * v;
    }
    norms[t] = static_cast<float>(std::sqrt(nn));
  }
}
}  // namespace

// The first bits of a longer code are the shorter code, and the scale of a
// longer code follows from the stored one closely enough.
TEST(ref, nested_codes) {
  Rng rng(17);
  for (const Nested n : {Nested{3, RKV_STEP3}, Nested{3, 0.65f}, Nested{2, 1.2f}})
    for (Scale s : {Scale::Unbiased, Scale::LeastSquares}) {
      const int kVectors = 20000, top = 7;
      long bad = 0;
      double err2[8] = {}, best2[8] = {}, noise[8] = {}, worst_gain = 0, worst_noise = 0;
      for (int v = 0; v < kVectors; ++v) {
        float x[kD], y[kD];
        for (int e = 0; e < kD; ++e) x[e] = float(3.0 * rng.gauss());
        Quantized longest, q, plain;
        quantize_nested(x, n, top, s, longest);
        for (int b = n.base; b <= top; ++b) {
          quantize_nested(x, n, b, s, q);
          bad += q.scale_bits != longest.scale_bits;
          for (int e = 0; e < kD; ++e) bad += q.codes[e] != longest.codes[e] >> (top - b);
          dequantize_nested(q.codes, q.scale, n, b, s, y);
          const double rel = rel_l2(y, x, kD);
          bad += std::fabs(rel * std::sqrt(q.xx) - q.err) > 1e-4 * std::sqrt(q.xx);
          err2[b] += rel * rel;
          noise[b] += q.err * q.err / (kD * q.scale * q.scale);
          double xy = 0, yy = 0;  // the best scale of this very vector
          for (int e = 0; e < kD; ++e) xy += double(x[e]) * y[e], yy += double(y[e]) * y[e];
          best2[b] += 1 - xy * xy / (yy * q.xx);
        }
        if (n.base == 3 && n.step == RKV_STEP3) {
          quantize(x, 3, Levels::Uniform, s, plain);
          quantize_nested(x, n, 3, s, q);
          bad += plain.scale_bits != q.scale_bits || std::memcmp(plain.codes, q.codes, kD) != 0;
        }
      }
      CHECK(bad == 0);
      const std::string name = "base " + std::to_string(n.base) + " step " + std::to_string(n.step).substr(0, 6) + (s == Scale::Unbiased ? " K" : " V");
      for (int b = n.base; b <= top; ++b) {
        const double e = std::sqrt(err2[b] / kVectors), best = std::sqrt(best2[b] / kVectors);
        ctx.metric(name + ", " + std::to_string(b) + " bits: rel error", e);
        if (b <= 5) worst_gain = std::max(worst_gain, e / best);
        CHECK(b == n.base || err2[b] < err2[b - 1]);
        if (b <= n.base + 2) worst_noise = std::max(worst_noise, std::fabs(noise[b] / kVectors / nested_noise(n, b, s) - 1));
      }
      ctx.metric(name + ": variance of the errors over the expected one, minus 1, up to 2 further bits", worst_noise);
      CHECK(worst_noise < 0.10);  // the scale of the short code varies more than that of a long one would
      // Two bits say less about the best scale of a longer code than three.
      ctx.metric(name + ": error over that of the best scale, up to 5 bits", worst_gain);
      CHECK(worst_gain < (n.base == 3 ? 1.04 : 1.10));
    }
}

TEST(ref, seal_lookup) {
  Rng rng(4);
  const int H = 3, T = 512, nb = T / kBlock;
  for (Trigger trig : {Trigger::None, Trigger::L2, Trigger::SmallNorm, Trigger::Random}) {
    StreamCache c;
    c.init(H, T, {3, Levels::Uniform}, 10000);
    SealParams p;
    p.trigger = trig;
    p.layer = 5;
    p.tau.hist_lo = -8; p.tau.hist_bpo = 2;
    p.tau.tau = trig == Trigger::SmallNorm ? 4.0f : 8.0f;
    p.tau.rnd_thr = 0x10000000u;  // 1/16
    std::vector<uint16_t> src(static_cast<size_t>(H) * T * kD);
    std::vector<float> norms(static_cast<size_t>(H) * T), errs(static_cast<size_t>(H) * T);
    make_vectors(rng, static_cast<size_t>(H) * T, src.data(), norms.data());
    seal(c, 0, nb, src.data(), norms.data(), p, errs.data());
    long wrong_decision = 0, wrong_row = 0, rescued = 0;
    for (int h = 0; h < H; ++h)
      for (int t = 0; t < T; ++t) {
        const bool sink = t < kSinks;
        const bool want = sink || rescue_key(trig, trig == Trigger::SmallNorm ? norms[h * T + t] : errs[h * T + t], p.tau,
                                             p.layer, h, t) != 0;
        const bool got = is_rescued(c, h, t);
        wrong_decision += want != got;
        rescued += got;
        float v[kD];
        lookup(c, h, t, v);
        const uint16_t* x = &src[(static_cast<size_t>(h) * T + t) * kD];
        if (got) {
          for (int e = 0; e < kD; ++e) wrong_row += to_half_bits(v[e]) != x[e];
        } else {
          float xf[kD], xh[kD];
          for (int e = 0; e < kD; ++e) xf[e] = from_half_bits(x[e]);
          Quantized q;
          quantize(xf, 3, Levels::Uniform, Scale::Unbiased, q);
          dequantize(q.codes, q.scale, 3, Levels::Uniform, xh);
          wrong_row += rel_l2(v, xh, kD) > 1e-6;
        }
      }
    const char* names[] = {"none", "l2", "small_norm", "random"};
    ctx.metric(std::string(names[static_cast<int>(trig)]) + ": rescued tokens of " + std::to_string(H * T),
               static_cast<double>(rescued));
    CHECK(wrong_decision == 0);
    CHECK(wrong_row == 0);
    CHECK(c.counters.overflow == 0);
    CHECK(c.counters.rescued == static_cast<uint32_t>(rescued));
    CHECK(c.counters.next == static_cast<uint32_t>(rescued));
    uint32_t hist_total = 0;
    for (uint32_t v : c.counters.hist) hist_total += v;
    CHECK(hist_total == static_cast<uint32_t>(H * (T - kSinks)));
  }
}

TEST(ref, rescue_keys_follow_the_trigger) {
  // Larger errors, smaller norms and smaller hashes come first; never the key
  // of a sink, and 0 exactly for what the trigger leaves.
  Rng rng(7);
  const RkvTau tau{2.0f, -8.0f, 2.0f, 0x40000000u};
  for (int i = 0; i < 20000; ++i) {
    const float a = static_cast<float>(std::exp(3 * rng.gauss())), b = static_cast<float>(std::exp(3 * rng.gauss()));
    const uint16_t la = rescue_key(Trigger::L2, a, tau, 5, 0, 0), lb = rescue_key(Trigger::L2, b, tau, 5, 0, 0);
    const uint16_t na = rescue_key(Trigger::SmallNorm, a, tau, 5, 0, 0), nb = rescue_key(Trigger::SmallNorm, b, tau, 5, 0, 0);
    CHECK((la != 0) == (a > tau.tau) && (na != 0) == (a < tau.tau));
    CHECK(la != RKV_KEY_FIRST && na != RKV_KEY_FIRST);
    if (la && lb && a > b) CHECK(la >= lb);
    if (na && nb && a > b) CHECK(na <= nb);
    const uint32_t ha = rkv_hash(5, 1, uint32_t(i)), hb = rkv_hash(5, 1, uint32_t(i + 1));
    const uint16_t ra = rescue_key(Trigger::Random, 0, tau, 5, 1, uint32_t(i)), rb = rescue_key(Trigger::Random, 0, tau, 5, 1, uint32_t(i + 1));
    CHECK((ra != 0) == (ha < tau.rnd_thr) && ra != RKV_KEY_FIRST);
    if (ra && rb && ha < hb) CHECK(ra >= rb);
  }
  for (float big : {65504.0f, 65520.0f, 7e5f, 3e38f}) CHECK(rescue_key(Trigger::L2, big, tau, 5, 0, 0) < RKV_KEY_FIRST);
  CHECK(rescue_key(Trigger::L2, 1e-30f, RkvTau{-1.0f, 0, 0, 0}, 5, 0, 0) == 1);
  CHECK(rescue_key(Trigger::SmallNorm, 1.0f, tau, 1, 0, 0) == 0);  // the OTT rule starts at layer 2
}

TEST(ref, rows_go_to_the_largest_keys) {
  const std::vector<uint16_t> keys = {5, 0, 9, 5, 0xFFFF, 5, 1, 9};
  auto got = [&](size_t room) {
    std::string s;
    for (uint8_t k : assign_rows(keys, room)) s += k ? '1' : '0';
    return s;
  };
  CHECK(got(0) == "00000000");
  CHECK(got(1) == "00001000");
  CHECK(got(2) == "00101000");  // of two equal keys the first
  CHECK(got(3) == "00101001");
  CHECK(got(5) == "10111001");
  CHECK(got(7) == "10111111");  // all that want one
  CHECK(got(99) == "10111111");
}

TEST(ref, seal_overflow) {
  Rng rng(5);
  const int H = 2, T = 256, nb = T / kBlock;
  const uint32_t slots = 70;  // sinks alone need 64
  StreamCache c;
  c.init(H, T, {3, Levels::Uniform, Scale::LeastSquares}, slots);
  const uint16_t sentinel = 0x7BFF;
  c.pool.resize(static_cast<size_t>(slots + 8) * kD, sentinel);  // guard rows after the pool
  SealParams p;
  p.trigger = Trigger::L2;
  p.tau = {0.0f, -8.0f, 2.0f, 0};  // tau 0: every token wants rescue
  std::vector<uint16_t> src(size_t(H) * T * kD);
  std::vector<float> norms(size_t(H) * T), errs(norms.size());
  make_vectors(rng, norms.size(), src.data(), norms.data());
  seal(c, 0, nb, src.data(), norms.data(), p, errs.data());
  long guard_touched = 0;
  for (size_t i = static_cast<size_t>(slots) * kD; i < c.pool.size(); ++i) guard_touched += c.pool[i] != sentinel;
  uint32_t mask_bits = 0;
  for (int h = 0; h < H; ++h)
    for (int b = 0; b < nb; ++b) mask_bits += std::popcount(c.dir[(static_cast<size_t>(h) * nb + b) * 2]);
  ctx.metric("pool slots", slots);
  ctx.metric("rescues requested", static_cast<double>(H * T));
  ctx.metric("overflow counter", c.counters.overflow);
  ctx.metric("mask bits set", mask_bits);
  // The sinks, then the six largest errors of the other tokens.
  std::vector<float> rest;
  for (int h = 0; h < H; ++h)
    for (int t = 0; t < T; ++t) {
      if (t < kSinks) CHECK(is_rescued(c, h, t));
      else rest.push_back(errs[size_t(h) * T + t]);
    }
  std::sort(rest.rbegin(), rest.rend());
  for (int h = 0; h < H; ++h)
    for (int t = kSinks; t < T; ++t) CHECK(is_rescued(c, h, t) == (errs[size_t(h) * T + t] >= rest[5]));
  // A seal into a full pool rescues nothing and stays in bounds.
  seal(c, 1, 2, src.data(), norms.data(), p);
  CHECK(c.counters.next == slots && c.counters.overflow == static_cast<uint32_t>(H * T) - slots + 2 * 2 * kBlock);
  for (int h = 0; h < H; ++h) CHECK(!is_rescued(c, h, kBlock) && !is_rescued(c, h, 3 * kBlock - 1));
  c.counters.overflow -= 2 * 2 * kBlock;
  CHECK(guard_touched == 0);
  CHECK(mask_bits == slots);
  CHECK(c.counters.overflow == static_cast<uint32_t>(H * T) - slots);
  CHECK(c.counters.rescued == slots);
}

TEST(ref, quantile) {
  Rng rng(6);
  // Log-normal errors, binned at 8 bins per octave around the median.
  const int n = 200000;
  std::vector<float> e(n);
  for (auto& v : e) v = static_cast<float>(std::exp(0.4 * rng.gauss()) * 3.0);
  RkvTau tau{0, static_cast<float>(std::log2(3.0) - 4.0), 8.0f, 0};
  uint32_t hist[kHistBins] = {};
  for (float v : e) hist[hist_bin(v, tau)] += 1;
  for (double frac : {0.0225, 0.045, 0.09}) {
    float t = quantile_from_hist(hist, tau, frac, true);
    double above = 0;
    for (float v : e) above += v > t;
    above /= n;
    ctx.metric("target " + std::to_string(frac) + ": fraction above tau", above);
    CHECK(std::fabs(above / frac - 1.0) < 0.05);
    float tl = quantile_from_hist(hist, tau, frac, false);
    double below = 0;
    for (float v : e) below += v < tl;
    below /= n;
    CHECK(std::fabs(below / frac - 1.0) < 0.05);
  }
}

TEST(ref, attention_rotation_invariance) {
  Rng rng(7);
  const int G = 4, n = 300;
  std::vector<float> q(G * kD), k(n * kD), v(n * kD), qr(G * kD), kr(n * kD), vr(n * kD);
  for (auto& x : q) x = static_cast<float>(rng.gauss());
  for (auto& x : k) x = static_cast<float>(rng.gauss());
  for (auto& x : v) x = static_cast<float>(rng.gauss());
  for (int g = 0; g < G; ++g) rotate(&q[g * kD], &qr[g * kD]);
  for (int t = 0; t < n; ++t) { rotate(&k[t * kD], &kr[t * kD]); rotate(&v[t * kD], &vr[t * kD]); }
  std::vector<float> o(G * kD), orot(G * kD), oback(G * kD);
  const float scale = 1.0f / std::sqrt(128.0f);
  attention(q.data(), G, k.data(), v.data(), n, scale, o.data());
  attention(qr.data(), G, kr.data(), vr.data(), n, scale, orot.data());
  for (int g = 0; g < G; ++g) unrotate(&orot[g * kD], &oback[g * kD]);
  const double d = rel_l2(oback.data(), o.data(), o.size());
  ctx.metric("rel L2: attention in rotated space, un-rotated, vs plain", d);
  CHECK(d < 1e-5);
}
