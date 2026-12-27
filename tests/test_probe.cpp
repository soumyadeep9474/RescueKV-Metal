// Phase 4: the fake-quantization kernel against the CPU reference, and the
// rescue policy's calibration.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "../shaders/common.h"
#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/kv_cache.h"
#include "../src/ref/cache_ref.h"
#include "../src/ref/quant_ref.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::Rng;

namespace {

// K/V-like data: Gaussian with a few strong channels, log-normal norms and,
// for Keys, a constant offset shared by every token.
void fill_like_kv(Rng& rng, uint16_t* out, size_t n_vec, bool key_like) {
  for (size_t i = 0; i < n_vec; ++i) {
    const double norm = std::exp(0.5 * rng.gauss());
    for (int d = 0; d < 128; ++d) {
      double x = rng.gauss() * norm;
      if (key_like && (d == 5 || d == 70)) x *= 12.0;
      if (key_like && d == 17) x += 30.0;
      out[i * 128 + d] = ref::to_half_bits(static_cast<float>(x));
    }
  }
}

struct Expect {
  bool rescued;
  float err;
  std::vector<float> value;  // what the cache should hold afterwards
};

Expect expect(const uint16_t* src, const float* mu, int bits, bool lloyd, bool rotate, ref::Stream s) {
  float x[128], y[128], r[128];
  for (int d = 0; d < 128; ++d) x[d] = ref::from_half_bits(src[d]) - mu[d];
  if (rotate) ref::rotate(x, y);
  else std::memcpy(y, x, sizeof y);
  ref::Quantized q;
  const ref::Levels lv = lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform;
  ref::quantize(y, bits, lv, s, q);
  ref::dequantize(q.codes, q.scale, bits, lv, r);
  Expect e;
  e.rescued = false;
  e.err = q.err;
  e.value.resize(128);
  if (rotate) ref::unrotate(r, e.value.data());
  else std::memcpy(e.value.data(), r, sizeof r);
  for (int d = 0; d < 128; ++d) e.value[d] = ref::round_to_half(e.value[d] + mu[d]);
  return e;
}

}  // namespace

TEST(probe, fakequant_matches_reference) {
  Device dev;
  Allocator al(dev);
  const uint32_t H = 8, T = 1024;
  struct Cfg {
    int kbits, vbits;
    bool lloyd, rotate;
    uint32_t center;
  };
  const Cfg cfgs[] = {{3, 3, false, false, 0}, {3, 3, false, true, 0}, {3, 3, true, true, 0},
                      {4, 3, false, true, 0},  {8, 3, false, true, 0}, {3, 3, false, true, 3}};
  Rng rng(41);
  for (const Cfg& cf : cfgs) {
    std::vector<uint16_t> K(size_t(H) * T * 128), V(size_t(H) * T * 128);
    fill_like_kv(rng, K.data(), size_t(H) * T, true);
    fill_like_kv(rng, V.data(), size_t(H) * T, false);
    Buffer kb = al.alloc("t", K.size() * 2), vb = al.alloc("t", V.size() * 2);
    Buffer mub = al.alloc("t", 2 * H * 128 * sizeof(float));
    std::memcpy(kb.data(), K.data(), K.size() * 2);
    std::memcpy(vb.data(), V.data(), V.size() * 2);
    // Centering: the GPU mean of tokens 1..511 against the CPU one.
    std::vector<float> mu(2 * H * 128, 0.0f);
    if (cf.center) {
      MeanArgs m{1, 511, T, 0};
      Cmd cmd(dev);
      cmd.set(dev.pipeline("fq_mean"));
      cmd.buf(0, kb.get()); cmd.buf(1, vb.get()); cmd.buf(2, mub.get()); cmd.arg(3, m);
      cmd.dispatch(H, 2, 1, 32);
      cmd.run();
      double worst_mu = 0;
      for (int s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < H; ++h) {
          std::vector<double> want(128, 0.0);
          const uint16_t* src = s == 0 ? K.data() : V.data();
          for (uint32_t t = 1; t < 512; ++t)
            for (int d = 0; d < 128; ++d) want[d] += ref::from_half_bits(src[(size_t(h) * T + t) * 128 + d]) / 511.0;
          for (int d = 0; d < 128; ++d) {
            const float g = mub.as<float>()[(s * H + h) * 128 + d];
            worst_mu = std::max(worst_mu, std::fabs(g - want[d]));
            mu[(s * H + h) * 128 + d] = g;
          }
        }
      ctx.metric("fq_mean: max |GPU - CPU| of the per-head mean", worst_mu);
      CHECK(worst_mu < 1e-4);
    }
    // CPU expectations and a threshold that rescues about 3% per stream.
    std::vector<Expect> ek, ev;
    std::vector<float> errs_k, errs_v;
    for (size_t i = 0; i < size_t(H) * T; ++i) {
      const size_t h = i / T;
      ek.push_back(expect(&K[i * 128], &mu[h * 128], cf.kbits, cf.lloyd, cf.rotate, ref::Stream::K));
      ev.push_back(expect(&V[i * 128], &mu[(H + h) * 128], cf.vbits, cf.lloyd, cf.rotate, ref::Stream::V));
      errs_k.push_back(ek.back().err);
      errs_v.push_back(ev.back().err);
    }
    auto q97 = [](std::vector<float> e) {
      std::nth_element(e.begin(), e.begin() + e.size() * 97 / 100, e.end());
      return e[e.size() * 97 / 100];
    };
    RkvTau tau[2] = {};
    tau[0].tau = q97(errs_k);
    tau[1].tau = q97(errs_v);
    for (auto& t : tau) { t.hist_lo = -16; t.hist_bpo = 2; }

    Buffer cnt = al.alloc("t", 2 * sizeof(RkvCounters)), tb = al.alloc("t", 2 * sizeof(RkvTau));
    std::memcpy(tb.data(), tau, sizeof tau);
    FakeQuantArgs a{};
    a.first = 0;
    a.head_stride = T;
    a.layer = 5;
    a.write = 1;
    a.count = 1;
    a.slots = H * T;
    a.sinks = 1;
    a.center = cf.center;
    FnConsts fc;
    fc.b(RKV_FC_ROTATE, cf.rotate).u(RKV_FC_KBITS, cf.kbits).u(RKV_FC_VBITS, cf.vbits).b(RKV_FC_KLLOYD, cf.lloyd)
        .b(RKV_FC_VLLOYD, cf.lloyd).u(RKV_FC_TRIGGER, RKV_TRIG_L2);
    {
      Cmd cmd(dev);
      cmd.set(dev.pipeline("fq_seal", fc));
      cmd.buf(0, kb.get());
      cmd.buf(1, vb.get());
      cmd.buf(2, cnt.get());
      cmd.buf(3, tb.get());
      cmd.arg(4, a);
      cmd.buf(5, mub.get());
      cmd.dispatch(T, H, 1, 32);
      cmd.run();
    }
    long bad_value = 0, bad_decision = 0, near_tau = 0, rescued[2] = {0, 0};
    double worst = 0;
    for (int s = 0; s < 2; ++s) {
      const uint16_t* src = s == 0 ? K.data() : V.data();
      const uint16_t* got = s == 0 ? kb.as<uint16_t>() : vb.as<uint16_t>();
      const std::vector<Expect>& ex = s == 0 ? ek : ev;
      for (uint32_t h = 0; h < H; ++h)
        for (uint32_t t = 0; t < T; ++t) {
          const size_t i = size_t(h) * T + t;
          const bool want_rescue = t < RKV_SINKS || ex[i].err > tau[s].tau;
          const bool kept = std::memcmp(&got[i * 128], &src[i * 128], 256) == 0;
          rescued[s] += kept;
          if (kept != want_rescue) {
            // GPU and CPU sum in different orders; a code can flip at a
            // boundary and move the error by about 1%. Anything farther
            // from tau is a real bug.
            if (std::fabs(ex[i].err - tau[s].tau) <= 0.02f * tau[s].tau) ++near_tau;
            else ++bad_decision;
            continue;
          }
          if (kept) continue;
          float g[128];
          for (int d = 0; d < 128; ++d) g[d] = ref::from_half_bits(got[i * 128 + d]);
          const double e = ref::rel_l2(g, ex[i].value.data(), 128);
          worst = std::max(worst, e);
          if (e > 1e-3) ++bad_value;
        }
    }
    const RkvCounters* c = cnt.as<RkvCounters>();
    uint64_t hist_k = 0, hist_v = 0;
    for (int b = 0; b < RKV_HBINS; ++b) { hist_k += c[0].hist[b]; hist_v += c[1].hist[b]; }
    char name[96];
    std::snprintf(name, sizeof name, "K%d/V%d %s %s%s", cf.kbits, cf.vbits, cf.lloyd ? "lloyd" : "uniform",
                  cf.rotate ? "rot" : "norot", cf.center ? " ctr" : "");
    ctx.metric(std::string(name) + ": vectors off by > 1e-3 rel", static_cast<double>(bad_value));
    ctx.metric(std::string(name) + ": worst rel L2 of any reconstructed vector", worst);
    ctx.metric(std::string(name) + ": rescue decisions that differ (all within 2% of tau)", static_cast<double>(near_tau));
    ctx.metric(std::string(name) + ": rescue decisions that differ farther from tau", static_cast<double>(bad_decision));
    const double total = 2.0 * H * T;
    CHECK(bad_value <= static_cast<long>(0.001 * total));
    CHECK(bad_decision == 0);
    CHECK(near_tau <= static_cast<long>(0.001 * total));
    CHECK(c[0].rescued == static_cast<uint32_t>(rescued[0]) && c[1].rescued == static_cast<uint32_t>(rescued[1]));
    CHECK(c[0].sealed == H * T && c[1].sealed == H * T);
    CHECK(hist_k == H * (T - RKV_SINKS) && hist_v == H * (T - RKV_SINKS));
    CHECK(c[0].overflow == 0 && c[1].overflow == 0);
    al.free(kb); al.free(vb); al.free(cnt); al.free(tb); al.free(mub);
  }
}

TEST(probe, fakequant_overflow_is_counted) {
  Device dev;
  Allocator al(dev);
  const uint32_t H = 4, T = 256, slots = 40;
  Rng rng(43);
  std::vector<uint16_t> K(size_t(H) * T * 128), V(size_t(H) * T * 128);
  fill_like_kv(rng, K.data(), size_t(H) * T, true);
  fill_like_kv(rng, V.data(), size_t(H) * T, false);
  Buffer kb = al.alloc("t", K.size() * 2), vb = al.alloc("t", V.size() * 2);
  Buffer cnt = al.alloc("t", 2 * sizeof(RkvCounters)), tb = al.alloc("t", 2 * sizeof(RkvTau));
  std::memcpy(kb.data(), K.data(), K.size() * 2);
  std::memcpy(vb.data(), V.data(), V.size() * 2);
  RkvTau tau[2] = {};
  tau[0].tau = tau[1].tau = -1.0f;  // everything wants the pool
  std::memcpy(tb.data(), tau, sizeof tau);
  FakeQuantArgs a{};
  a.head_stride = T;
  a.write = 1;
  a.slots = slots;
  a.sinks = 1;
  FnConsts fc;
  fc.b(RKV_FC_ROTATE, true).u(RKV_FC_KBITS, 3).u(RKV_FC_VBITS, 3).b(RKV_FC_KLLOYD, false).b(RKV_FC_VLLOYD, false)
      .u(RKV_FC_TRIGGER, RKV_TRIG_L2);
  {
    Cmd cmd(dev);
    cmd.set(dev.pipeline("fq_seal", fc));
    Buffer mub = al.alloc("t", 2 * H * 128 * sizeof(float));
    cmd.buf(0, kb.get()); cmd.buf(1, vb.get()); cmd.buf(2, cnt.get()); cmd.buf(3, tb.get()); cmd.arg(4, a);
    cmd.buf(5, mub.get());
    cmd.dispatch(T, H, 1, 32);
    cmd.run();
    al.free(mub);
  }
  const RkvCounters* c = cnt.as<RkvCounters>();
  long kept = 0;
  for (size_t i = 0; i < size_t(H) * T; ++i) kept += std::memcmp(kb.as<uint16_t>() + i * 128, &K[i * 128], 256) == 0;
  ctx.metric("K rows kept with 40 slots", static_cast<double>(kept));
  ctx.metric("K overflow", c[0].overflow);
  CHECK(c[0].rescued == slots && c[1].rescued == slots);
  CHECK(c[0].overflow == H * T - slots && c[1].overflow == H * T - slots);
  CHECK(kept == slots);
  al.free(kb); al.free(vb); al.free(cnt); al.free(tb);
}

TEST(probe, rescue_policy_calibration) {
  // Coarse histogram -> tau and fine range -> fine histogram -> tau.
  QuantProfile p;
  p.trigger = RKV_TRIG_L2;
  p.rho = 0.025;
  RescuePolicy pol;
  pol.init(p, 8, 32768);
  ctx.metric("slots per layer and stream (8 heads, 32768 tokens, 2.5%)", pol.slots());
  ctx.metric("target rate of triggered rescues", pol.rate());
  CHECK(pol.slots() == 6554);
  CHECK(std::fabs(pol.rate() - (0.9 * 0.025 * 32768 - 32) / (32768 - 32)) < 1e-12);
  Rng rng(44);
  std::vector<float> m(200000);
  for (float& x : m) x = static_cast<float>(std::exp(0.6 * rng.gauss()) * 3.0);
  RkvCounters c{};
  RkvTau t = pol.initial();
  for (float x : m) c.hist[ref::hist_bin(x, t)]++;
  CHECK(pol.calibrate(c, t));
  auto above = [&](float tau) {
    size_t n = 0;
    for (float x : m) n += x > tau;
    return double(n) / double(m.size());
  };
  const double coarse = above(t.tau);
  for (float x : m) c.hist[ref::hist_bin(x, t)]++;
  // Pacing: a quarter of the capacity sealed and a third of the pool used.
  c.next = pol.slots() / 3;
  const uint32_t sealed = 32768 / 4;
  const double paced = pol.paced_rate(c, sealed);
  const double want = (0.9 * pol.slots() - pol.slots() / 3) / (8.0 * (32768 - sealed));
  pol.update(c, t, sealed);
  const double fine = above(t.tau);
  ctx.metric("share above tau, coarse histogram (target = rate)", coarse);
  ctx.metric("paced rate after using 1/3 of the pool in 1/4 of the capacity", paced);
  ctx.metric("share above tau, fine histogram (target = paced rate)", fine);
  CHECK(std::fabs(coarse / pol.rate() - 1) < 0.25);
  CHECK(std::fabs(paced - want) < 1e-12);
  CHECK(std::fabs(fine / paced - 1) < 0.03);
  // An overspent pool pauses triggered rescue instead of overflowing.
  c.next = pol.slots() + 100;
  CHECK(pol.paced_rate(c, sealed) == 0.0);
}
