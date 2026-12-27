// Phase 5: append and seal (shaders/rescuekv_append.metal) against the CPU
// reference. Gate: at least 99.9% of codes equal the CPU reference; every
// rescued row is found at its slot; no out-of-bounds write under forced
// overflow; 50 runs give identical looked-up contents.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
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

constexpr uint8_t kSentinel = 0xA5;  // fill of every guard byte
constexpr size_t kGuard = 4096;      // bytes before and after each output region

// A raw K- or V-like vector before rotation: Gaussian with a log-normal norm.
// Keys get two strong channels and constant offsets shared by every token,
// the structure that Key centering removes.
void raw_vector(Rng& rng, bool key, float* x) {
  const double norm = std::exp(0.5 * rng.gauss());
  for (int d = 0; d < 128; ++d) {
    double v = rng.gauss() * norm;
    if (key && (d == 5 || d == 70)) v *= 12.0;
    if (key && d == 17) v += 30.0;
    if (key && d == 90) v -= 8.0;
    x[d] = static_cast<float>(v);
  }
}

// The stored form: rotated, rounded to FP16.
void stored_vector(const float* x, bool rotate, uint16_t* out) {
  float y[128];
  if (rotate) ref::rotate(x, y);
  else std::memcpy(y, x, sizeof y);
  for (int d = 0; d < 128; ++d) out[d] = ref::to_half_bits(y[d]);
}

float norm_of(const uint16_t* h) {
  float s = 0;
  for (int d = 0; d < 128; ++d) s += ref::from_half_bits(h[d]) * ref::from_half_bits(h[d]);
  return std::sqrt(s);
}

// Per-head mean over positions [1, 512), summed in position order like rkv_mean.
std::vector<float> head_means(const std::vector<uint16_t>& K, int H, int T) {
  std::vector<float> mu(size_t(H) * 128, 0.0f);
  for (int h = 0; h < H; ++h) {
    float acc[128] = {};
    for (int t = 1; t < 512; ++t)
      for (int d = 0; d < 128; ++d) acc[d] += ref::from_half_bits(K[(size_t(h) * T + t) * 128 + d]);
    for (int d = 0; d < 128; ++d) mu[size_t(h) * 128 + d] = acc[d] / 511.0f;
  }
  return mu;
}

Buffer guarded(Allocator& al, size_t bytes) {
  Buffer b = al.alloc("test", bytes + 2 * kGuard);
  std::memset(b.data(), kSentinel, b.size());
  return b;
}

bool guards_intact(const Buffer& b, size_t bytes) {
  const uint8_t* p = b.as<uint8_t>();
  for (size_t i = 0; i < kGuard; ++i)
    if (p[i] != kSentinel || p[kGuard + bytes + i] != kSentinel) return false;
  return true;
}

bool region_untouched(const Buffer& b, size_t bytes) {
  const uint8_t* p = b.as<uint8_t>() + kGuard;
  for (size_t i = 0; i < bytes; ++i)
    if (p[i] != kSentinel) return false;
  return true;
}

struct SealCase {
  int H = 8, T = 1024;
  int kbits = 3, vbits = 3;
  bool lloyd = false, center = false, stats = false;
  uint32_t trigger = RKV_TRIG_L2, sg = 8, slots = 0, layer = 5;
  bool sinks = true, pool = true, count = true, pool8 = false;
  RkvTau tau[2] = {};
  ref::StreamFormat fmt(int s) const {
    return {s == 0 ? kbits : vbits, lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform};
  }
};

// Output buffers of one rkv_seal dispatch, each with guard bytes around it.
struct SealOut {
  Buffer codes[2], scale[2], dir[2], pool, cnt;
  size_t codes_bytes[2] = {}, scale_bytes = 0, dir_bytes = 0, pool_bytes = 0;
};

SealOut run_seal(Device& dev, Allocator& al, const SealCase& c, const std::vector<uint16_t>& K,
                 const std::vector<uint16_t>& V, const std::vector<float>& mu, double* gpu_ms = nullptr) {
  SealOut o;
  const size_t HT = size_t(c.H) * c.T;
  for (int s = 0; s < 2; ++s) {
    o.codes_bytes[s] = HT * 16 * size_t(s == 0 ? c.kbits : c.vbits);
    o.codes[s] = guarded(al, o.codes_bytes[s]);
    o.scale[s] = guarded(al, HT * 2);
    o.dir[s] = guarded(al, HT / 32 * 8);
  }
  o.scale_bytes = HT * 2;
  o.dir_bytes = HT / 32 * 8;
  o.pool_bytes = 2 * size_t(std::max(c.slots, 1u)) * (c.pool8 ? 128 + 2 : 256);
  o.pool = guarded(al, o.pool_bytes);
  o.cnt = al.alloc("test", 2 * sizeof(RkvCounters));
  Buffer kb = al.alloc("test", K.size() * 2), vb = al.alloc("test", V.size() * 2);
  Buffer mub = al.alloc("test", size_t(c.H) * 128 * 4), tb = al.alloc("test", sizeof c.tau);
  std::memcpy(kb.data(), K.data(), K.size() * 2);
  std::memcpy(vb.data(), V.data(), V.size() * 2);
  if (!mu.empty()) std::memcpy(mub.data(), mu.data(), mu.size() * 4);
  std::memcpy(tb.data(), c.tau, sizeof c.tau);

  RkvSealArgs a{};
  a.first = 0;
  a.head_stride = static_cast<uint32_t>(c.T);
  a.layer = c.layer;
  a.slots = c.slots;
  a.sinks = c.sinks ? 1u : 0u;
  a.center = c.center ? 1u : 0u;
  a.count = c.count ? 1u : 0u;
  a.pool = c.pool ? 1u : 0u;
  a.src = {0, 0xFFFFFFFFu, static_cast<uint32_t>(c.T), 0};
  FnConsts fc;
  fc.u(RKV_FC_KBITS, c.kbits).u(RKV_FC_VBITS, c.vbits).b(RKV_FC_KLLOYD, c.lloyd).b(RKV_FC_VLLOYD, c.lloyd)
      .b(RKV_FC_STATS, c.stats).u(RKV_FC_TRIGGER, c.trigger).u(RKV_FC_SEAL_SG, c.sg).b(RKV_FC_POOL8, c.pool8);
  Cmd cmd(dev);
  cmd.set(dev.pipeline("rkv_seal", fc));
  cmd.buf(0, kb.get());
  cmd.buf(1, vb.get());
  cmd.buf(2, o.codes[0].get(), kGuard);
  cmd.buf(3, o.codes[1].get(), kGuard);
  cmd.buf(4, o.scale[0].get(), kGuard);
  cmd.buf(5, o.scale[1].get(), kGuard);
  cmd.buf(6, o.dir[0].get(), kGuard);
  cmd.buf(7, o.dir[1].get(), kGuard);
  cmd.buf(8, o.pool.get(), kGuard);
  cmd.buf(9, o.cnt.get());
  cmd.buf(10, tb.get());
  cmd.arg(11, a);
  cmd.buf(12, mub.get());
  cmd.dispatch(static_cast<uint32_t>(c.T / 32), static_cast<uint32_t>(c.H), 2, 32 * c.sg);
  cmd.run();
  if (gpu_ms) *gpu_ms = cmd.gpu_ms();
  al.free(kb);
  al.free(vb);
  al.free(mub);
  al.free(tb);
  return o;
}

void free_out(Allocator& al, SealOut& o) {
  for (int s = 0; s < 2; ++s) {
    al.free(o.codes[s]);
    al.free(o.scale[s]);
    al.free(o.dir[s]);
  }
  al.free(o.pool);
  al.free(o.cnt);
}

// The GPU output of one stream as a CPU StreamCache (same layout), so that
// ref::lookup and ref::is_rescued read it.
ref::StreamCache gpu_stream(const SealOut& o, const SealCase& c, int s, const std::vector<float>& mu) {
  ref::StreamCache sc;
  sc.init(c.H, c.T, c.fmt(s), c.slots, c.pool8);
  std::memcpy(sc.codes.data(), o.codes[s].as<uint8_t>() + kGuard, sc.codes.size());
  std::memcpy(sc.scale.data(), o.scale[s].as<uint8_t>() + kGuard, sc.scale.size() * 2);
  std::memcpy(sc.dir.data(), o.dir[s].as<uint8_t>() + kGuard, sc.dir.size() * 4);
  const uint8_t* pool = o.pool.as<uint8_t>() + kGuard;
  if (c.pool8) {  // rows [2][slots][128] int8, then scales [2][slots] half
    std::memcpy(sc.pool_q.data(), pool + size_t(s) * c.slots * 128, sc.pool_q.size());
    std::memcpy(sc.pool_s.data(), pool + size_t(2) * c.slots * 128 + size_t(s) * c.slots * 2, sc.pool_s.size() * 2);
  } else {
    std::memcpy(sc.pool.data(), pool + size_t(s) * c.slots * 256, sc.pool.size() * 2);
  }
  if (s == 0 && c.center) sc.mu = mu;
  sc.counters = o.cnt.as<RkvCounters>()[s];
  return sc;
}

ref::StreamCache cpu_stream(const SealCase& c, int s, const std::vector<uint16_t>& src, const std::vector<float>& knorm,
                            const std::vector<float>& mu, std::vector<float>* errs) {
  ref::StreamCache sc;
  sc.init(c.H, c.T, c.fmt(s), c.slots, c.pool8);
  if (s == 0 && c.center) sc.mu = mu;
  ref::SealParams p;
  p.trigger = static_cast<ref::Trigger>(c.trigger);
  p.tau = c.tau[s];
  if (c.trigger == RKV_TRIG_NORM || c.trigger == RKV_TRIG_RAND) {
    p.tau.tau = c.tau[0].tau;  // the kernel decides both streams with the Key threshold
    p.tau.rnd_thr = c.tau[0].rnd_thr;
  }
  p.layer = c.layer;
  p.stats_only = c.stats;
  p.protect_sinks = c.sinks;
  if (errs) errs->assign(size_t(c.H) * c.T, 0.0f);
  for (int h = 0; h < c.H; ++h)
    for (int b = 0; b < c.T / 32; ++b) {
      const size_t t0 = size_t(h) * c.T + 32 * b;
      ref::seal_block(sc, static_cast<ref::Stream>(s), h, b, &src[t0 * 128], &knorm[t0], p, errs ? &(*errs)[t0] : nullptr);
    }
  return sc;
}

struct Compare {
  long codes = 0, codes_equal = 0;
  long scales = 0, scales_equal = 0, scale_ulp_max = 0;
  long differ_near = 0, differ_far = 0;  // rescue decisions, near or far from tau
  long rescued = 0, rows_wrong = 0, slot_bad = 0;
  long row8_elems = 0, row8_off1 = 0, row8_off_more = 0, row8_scale_off = 0;  // INT8 rows vs the reference
  double row8_err_sum = 0;                                                   // their relative error vs FP16
  long lookups_off = 0;                  // not-rescued tokens whose lookup differs by > 1e-6
  long hist_total = 0, hist_l1 = 0;
};

// Compares GPU and CPU seal results of one stream. `metric` is what the
// trigger compares with `tau` (CPU error, or Key norm).
Compare compare(const ref::StreamCache& g, const ref::StreamCache& r, const std::vector<uint16_t>& src,
                const std::vector<float>& metric, float tau, bool exact_decisions) {
  Compare k;
  const int H = g.H, T = g.T, cb = g.cb();
  std::vector<uint8_t> used(g.slots, 0);
  for (int h = 0; h < H; ++h)
    for (int t = 0; t < T; ++t) {
      const size_t i = size_t(h) * T + t;
      uint8_t cg[128], cr[128];
      ref::unpack(&g.codes[i * cb], g.fmt.bits, cg);
      ref::unpack(&r.codes[i * cb], r.fmt.bits, cr);
      for (int e = 0; e < 128; ++e) k.codes_equal += cg[e] == cr[e];
      k.codes += 128;
      k.scales += 1;
      k.scales_equal += g.scale[i] == r.scale[i];
      k.scale_ulp_max = std::max<long>(k.scale_ulp_max, std::labs(long(g.scale[i]) - long(r.scale[i])));
      const bool rg = ref::is_rescued(g, h, t), rr = ref::is_rescued(r, h, t);
      if (rg != rr) {
        const bool near = !exact_decisions && std::fabs(metric[i] - tau) <= 0.02f * std::fabs(tau);
        (near ? k.differ_near : k.differ_far) += 1;
      }
      if (rg) {
        ++k.rescued;
        const size_t d = (size_t(h) * (T / 32) + t / 32) * 2;
        const uint32_t mask = g.dir[d], base = g.dir[d + 1], bit = 1u << (t % 32);
        const uint32_t slot = base + static_cast<uint32_t>(std::popcount(mask & (bit - 1)));
        if (slot >= g.slots || used[slot]) {
          ++k.slot_bad;
          continue;
        }
        used[slot] = 1;
        if (g.pool8) {
          int8_t q[128];
          uint16_t sc = 0;
          ref::quantize_row8(&src[i * 128], q, &sc);
          const int8_t* gq = &g.pool_q[size_t(slot) * 128];
          for (int e = 0; e < 128; ++e) {
            const int d = std::abs(int(gq[e]) - int(q[e]));
            k.row8_off1 += d == 1;
            k.row8_off_more += d > 1;
          }
          k.row8_elems += 128;
          k.row8_scale_off += g.pool_s[slot] != sc;
          float got[128], want[128];
          ref::dequantize_row8(gq, g.pool_s[slot], got);
          for (int e = 0; e < 128; ++e) want[e] = ref::from_half_bits(src[i * 128 + e]);
          k.row8_err_sum += ref::rel_l2(got, want, 128);
        } else if (std::memcmp(&g.pool[size_t(slot) * 128], &src[i * 128], 256) != 0) {
          ++k.rows_wrong;
        }
      } else if (!rr) {
        float a[128], b[128];
        ref::lookup(g, h, t, a);
        ref::lookup(r, h, t, b);
        if (ref::rel_l2(a, b, 128) > 1e-6) ++k.lookups_off;
      }
    }
  for (int b = 0; b < RKV_HBINS; ++b) {
    k.hist_total += g.counters.hist[b];
    k.hist_l1 += std::labs(long(g.counters.hist[b]) - long(r.counters.hist[b]));
  }
  return k;
}

float quantile(std::vector<float> v, double q) {
  const size_t i = std::min(v.size() - 1, static_cast<size_t>(q * double(v.size())));
  std::nth_element(v.begin(), v.begin() + i, v.end());
  return v[i];
}

// K and V rows ([H][T][128] half, rotated) and the Key norms.
struct Rows {
  std::vector<uint16_t> K, V;
  std::vector<float> knorm;
};

Rows make_rows(Rng& rng, int H, int T, bool rotate) {
  Rows r;
  r.K.resize(size_t(H) * T * 128);
  r.V.resize(r.K.size());
  r.knorm.resize(size_t(H) * T);
  float x[128];
  for (size_t i = 0; i < size_t(H) * T; ++i) {
    raw_vector(rng, true, x);
    stored_vector(x, rotate, &r.K[i * 128]);
    raw_vector(rng, false, x);
    stored_vector(x, rotate, &r.V[i * 128]);
    r.knorm[i] = norm_of(&r.K[i * 128]);
  }
  return r;
}

}  // namespace

TEST(seal, append_rotates) {
  Device dev;
  Allocator al(dev);
  const uint32_t nq = 16, nkv = 8, n = 40, pos0 = 50;
  Rng rng(51);
  std::vector<float> q(size_t(n) * nq * 128), k(size_t(n) * nkv * 128), v(k.size());
  for (float& x : q) x = static_cast<float>(rng.gauss());
  for (size_t i = 0; i < size_t(n) * nkv; ++i) {
    raw_vector(rng, true, &k[i * 128]);
    raw_vector(rng, false, &v[i * 128]);
  }
  Buffer qb = al.alloc("test", q.size() * 4), kb = al.alloc("test", k.size() * 4), vb = al.alloc("test", v.size() * 4);
  Buffer qa = al.alloc("test", q.size() * 4);
  std::memcpy(qb.data(), q.data(), q.size() * 4);
  std::memcpy(kb.data(), k.data(), k.size() * 4);
  std::memcpy(vb.data(), v.data(), v.size() * 4);
  struct Dst {
    RkvRows rows;
    const char* name;
  };
  // The hot ring (positions 50..89 wrap at 64) and a scratch starting at 30.
  const Dst dsts[] = {{{0, 63, 64, 0}, "ring"}, {{30, 0xFFFFFFFFu, 100, 0}, "scratch"}};
  for (bool rotate : {true, false})
    for (const Dst& dst : dsts) {
      const size_t rows_bytes = size_t(nkv) * dst.rows.stride * 256;
      Buffer Kd = guarded(al, rows_bytes), Vd = guarded(al, rows_bytes);
      RkvAppendArgs a{};
      a.n_q = nq;
      a.n_kv = nkv;
      a.pos0 = pos0;
      a.n_tok = n;
      a.q_scale = 1.0f / std::sqrt(128.0f);
      a.dst = dst.rows;
      {
        Cmd cmd(dev);
        cmd.set(dev.pipeline("rkv_append", FnConsts().b(RKV_FC_ROTATE, rotate)));
        cmd.buf(0, qb.get());
        cmd.buf(1, kb.get());
        cmd.buf(2, vb.get());
        cmd.buf(3, qa.get());
        cmd.buf(4, Kd.get(), kGuard);
        cmd.buf(5, Vd.get(), kGuard);
        cmd.arg(6, a);
        cmd.dispatch(nq + nkv, n, 1, 32);
        cmd.run();
      }
      long wrong = 0, stray = 0;
      std::vector<uint8_t> written(size_t(nkv) * dst.rows.stride, 0);
      for (uint32_t t = 0; t < n; ++t)
        for (uint32_t h = 0; h < nkv; ++h) {
          const uint32_t row = (pos0 + t - dst.rows.first) & dst.rows.mask;
          written[size_t(h) * dst.rows.stride + row] = 1;
          uint16_t want[128];
          for (int s = 0; s < 2; ++s) {
            stored_vector(&(s == 0 ? k : v)[(size_t(t) * nkv + h) * 128], rotate, want);
            const uint16_t* got = (s == 0 ? Kd : Vd).as<uint16_t>() + kGuard / 2 + (size_t(h) * dst.rows.stride + row) * 128;
            wrong += std::memcmp(got, want, 256) != 0;
          }
        }
      for (size_t r = 0; r < written.size(); ++r)
        if (!written[r])
          for (int s = 0; s < 2; ++s) {
            const uint8_t* p = (s == 0 ? Kd : Vd).as<uint8_t>() + kGuard + r * 256;
            for (int i = 0; i < 256; ++i) stray += p[i] != kSentinel;
          }
      double q_err = 0;
      for (size_t i = 0; i < size_t(n) * nq; ++i) {
        float y[128];
        if (rotate) ref::rotate(&q[i * 128], y);
        else std::memcpy(y, &q[i * 128], sizeof y);
        for (float& e : y) e *= a.q_scale;
        q_err = std::max(q_err, ref::rel_l2(qa.as<float>() + i * 128, y, 128));
      }
      const std::string tag = std::string(rotate ? "rotated" : "plain") + ", " + dst.name + ": ";
      ctx.metric(tag + "K/V rows not bit-equal to the CPU", static_cast<double>(wrong));
      ctx.metric(tag + "max rel L2 of the query vs CPU", q_err);
      CHECK(wrong == 0);
      CHECK(stray == 0);
      CHECK(guards_intact(Kd, rows_bytes) && guards_intact(Vd, rows_bytes));
      CHECK(q_err < 1e-6);
      al.free(Kd);
      al.free(Vd);
    }
  al.free(qb);
  al.free(kb);
  al.free(vb);
  al.free(qa);
}

TEST(seal, matches_reference) {
  Device dev;
  Allocator al(dev);
  struct Cfg {
    int kbits, vbits;
    bool lloyd, center;
    uint32_t trigger, sg;
    const char* name;
    bool pool8 = false;
  };
  const Cfg cfgs[] = {
      {3, 3, false, true, RKV_TRIG_L2, 8, "K3/V3 ctrK l2 (chosen)"},
      {3, 3, false, true, RKV_TRIG_L2, 32, "K3/V3 ctrK l2, 32x1"},
      {3, 3, false, false, RKV_TRIG_L2, 8, "K3/V3 l2"},
      {3, 3, true, true, RKV_TRIG_L2, 8, "K3/V3 Lloyd-Max ctrK l2"},
      {4, 3, false, true, RKV_TRIG_L2, 8, "K4/V3 ctrK l2"},
      {8, 3, false, false, RKV_TRIG_L2, 8, "K8/V3 l2"},
      {3, 3, false, true, RKV_TRIG_NORM, 8, "K3/V3 ctrK small-norm"},
      {3, 3, false, true, RKV_TRIG_RAND, 8, "K3/V3 ctrK random"},
      {3, 3, false, true, RKV_TRIG_NONE, 8, "K3/V3 ctrK no rescue"},
      {3, 3, false, true, RKV_TRIG_L2, 8, "K3/V3 ctrK l2 INT8 pool", true},
      {3, 3, false, true, RKV_TRIG_L2, 32, "K3/V3 ctrK l2 INT8 pool, 32x1", true},
  };
  Rng rng(52);
  long codes_all = 0, codes_equal_all = 0;
  for (const Cfg& cf : cfgs) {
    SealCase c;
    c.kbits = cf.kbits;
    c.vbits = cf.vbits;
    c.lloyd = cf.lloyd;
    c.center = cf.center;
    c.trigger = cf.trigger;
    c.sg = cf.sg;
    c.pool8 = cf.pool8;
    c.pool = c.sinks = cf.trigger != RKV_TRIG_NONE;
    c.slots = c.pool ? static_cast<uint32_t>(c.H * c.T) : 0;
    const Rows rows = make_rows(rng, c.H, c.T, true);
    const std::vector<float> mu = c.center ? head_means(rows.K, c.H, c.T) : std::vector<float>();
    // Thresholds that rescue about 3% of the non-sink tokens of each stream.
    std::vector<float> errs[2];
    for (int s = 0; s < 2; ++s) {
      SealCase probe = c;
      probe.tau[s].tau = INFINITY;
      cpu_stream(probe, s, s == 0 ? rows.K : rows.V, rows.knorm, mu, &errs[s]);
    }
    for (int s = 0; s < 2; ++s) {
      c.tau[s].hist_lo = -8.0f;
      c.tau[s].hist_bpo = 4.0f;
      if (cf.trigger == RKV_TRIG_L2) c.tau[s].tau = quantile(errs[s], 0.97);
      if (cf.trigger == RKV_TRIG_NORM) c.tau[s].tau = quantile(rows.knorm, 0.03);
      if (cf.trigger == RKV_TRIG_RAND) c.tau[s].rnd_thr = static_cast<uint32_t>(0.03 * 4294967296.0);
    }
    SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu);
    for (int s = 0; s < 2; ++s) {
      const std::vector<uint16_t>& src = s == 0 ? rows.K : rows.V;
      const ref::StreamCache g = gpu_stream(o, c, s, mu);
      const ref::StreamCache r = cpu_stream(c, s, src, rows.knorm, mu, nullptr);
      const bool norm = cf.trigger == RKV_TRIG_NORM;
      const Compare k = compare(g, r, src, norm ? rows.knorm : errs[s], norm ? c.tau[0].tau : c.tau[s].tau,
                                cf.trigger == RKV_TRIG_RAND || cf.trigger == RKV_TRIG_NONE);
      const std::string tag = std::string(cf.name) + (s == 0 ? " K: " : " V: ");
      const double share = double(k.codes_equal) / double(k.codes);
      ctx.metric(tag + "codes equal to the CPU (share)", share);
      if (s == 0 || cf.trigger == RKV_TRIG_L2) {
        ctx.metric(tag + "rescued tokens", static_cast<double>(k.rescued));
        ctx.metric(tag + "decisions differing within 2% of tau", static_cast<double>(k.differ_near));
      }
      codes_all += k.codes;
      codes_equal_all += k.codes_equal;
      const long n_tok = long(c.H) * c.T;
      CHECK(share >= 0.999);
      CHECK(k.scales_equal >= long(0.999 * double(k.scales)) && k.scale_ulp_max <= 1);
      CHECK(k.differ_far == 0);
      CHECK(k.differ_near <= n_tok / 1000);
      CHECK(k.slot_bad == 0);
      CHECK(k.rows_wrong == 0);
      if (c.pool8) {
        ctx.metric(tag + "INT8 row elements one code off the CPU", static_cast<double>(k.row8_off1));
        ctx.metric(tag + "INT8 rows: mean relative error vs the FP16 row", k.row8_err_sum / double(std::max(1L, k.rescued)));
        CHECK(k.row8_off_more == 0 && k.row8_off1 <= k.row8_elems / 1000);
        CHECK(k.row8_scale_off <= k.rescued / 1000);
        CHECK(k.row8_err_sum / double(std::max(1L, k.rescued)) < 0.01);
      }
      CHECK(k.lookups_off <= n_tok / 1000);
      CHECK(g.counters.rescued == static_cast<uint32_t>(k.rescued));
      CHECK(g.counters.next == g.counters.rescued);
      CHECK(g.counters.overflow == 0);
      CHECK(g.counters.sealed == static_cast<uint32_t>(n_tok));
      CHECK(k.hist_total == (c.sinks ? n_tok - c.H * RKV_SINKS : n_tok));
      CHECK(k.hist_l1 <= std::max<long>(2, k.hist_total / 1000));
      if (c.sinks)
        for (int h = 0; h < c.H; ++h)
          for (int t = 0; t < RKV_SINKS; ++t) CHECK(ref::is_rescued(g, h, t));
      if (!c.pool) CHECK(k.rescued == 0);
    }
    for (int s = 0; s < 2; ++s) {
      CHECK(guards_intact(o.codes[s], o.codes_bytes[s]));
      CHECK(guards_intact(o.scale[s], o.scale_bytes));
      CHECK(guards_intact(o.dir[s], o.dir_bytes));
    }
    CHECK(guards_intact(o.pool, o.pool_bytes));
    free_out(al, o);
  }
  ctx.metric("all configurations: share of codes equal to the CPU", double(codes_equal_all) / double(codes_all));
}

TEST(seal, overflow_stays_in_bounds) {
  Device dev;
  Allocator al(dev);
  Rng rng(53);
  SealCase c;
  c.H = 4;
  c.T = 256;
  c.center = true;
  c.slots = 100;  // 1,024 tokens per stream want a row
  c.tau[0] = c.tau[1] = RkvTau{-1.0f, -8.0f, 4.0f, 0};
  const Rows rows = make_rows(rng, c.H, c.T, true);
  const std::vector<float> mu(size_t(c.H) * 128, 0.5f);
  const long n_tok = long(c.H) * c.T;
  for (uint32_t sg : {8u, 32u}) {
    c.sg = sg;
    SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu);
    bool guards = guards_intact(o.pool, o.pool_bytes);
    for (int s = 0; s < 2; ++s)
      guards = guards && guards_intact(o.codes[s], o.codes_bytes[s]) && guards_intact(o.scale[s], o.scale_bytes) &&
               guards_intact(o.dir[s], o.dir_bytes);
    for (int s = 0; s < 2; ++s) {
      const std::vector<uint16_t>& src = s == 0 ? rows.K : rows.V;
      const ref::StreamCache g = gpu_stream(o, c, s, mu);
      const ref::StreamCache r = cpu_stream(c, s, src, rows.knorm, mu, nullptr);
      long bits = 0, rows_wrong = 0, slot_bad = 0, codes_equal = 0;
      std::vector<int> used(c.slots, 0);
      for (int h = 0; h < c.H; ++h)
        for (int b = 0; b < c.T / 32; ++b) {
          const size_t d = (size_t(h) * (c.T / 32) + b) * 2;
          const uint32_t mask = g.dir[d], base = g.dir[d + 1];
          bits += std::popcount(mask);
          for (int t = 0; t < 32; ++t) {
            const uint32_t bit = 1u << t;
            if (!(mask & bit)) continue;
            const uint32_t slot = base + static_cast<uint32_t>(std::popcount(mask & (bit - 1)));
            if (slot >= c.slots) {
              ++slot_bad;
              continue;
            }
            used[slot] += 1;
            rows_wrong += std::memcmp(&g.pool[size_t(slot) * 128], &src[(size_t(h) * c.T + 32 * b + t) * 128], 256) != 0;
          }
        }
      for (size_t i = 0; i < g.codes.size(); ++i) codes_equal += g.codes[i] == r.codes[i];
      long slots_once = 0;
      for (int u : used) slots_once += u == 1;
      const std::string tag = std::string(sg == 8 ? "8x4" : "32x1") + (s == 0 ? " K: " : " V: ");
      ctx.metric(tag + "overflow counter", g.counters.overflow);
      ctx.metric(tag + "mask bits set", static_cast<double>(bits));
      CHECK(g.counters.next == static_cast<uint32_t>(n_tok));
      CHECK(g.counters.overflow == static_cast<uint32_t>(n_tok) - c.slots);
      CHECK(g.counters.rescued == c.slots);
      CHECK(g.counters.sealed == static_cast<uint32_t>(n_tok));
      CHECK(bits == static_cast<long>(c.slots));
      CHECK(slots_once == static_cast<long>(c.slots));
      CHECK(slot_bad == 0 && rows_wrong == 0);
      CHECK(codes_equal >= static_cast<long>(0.999 * double(g.codes.size())));  // the 3-bit versions stay
    }
    ctx.metric(std::string(sg == 8 ? "8x4" : "32x1") + ": guard bytes intact (1 = yes)", guards ? 1 : 0);
    CHECK(guards);
    free_out(al, o);
  }
}

TEST(seal, stats_only_writes_nothing_else) {
  Device dev;
  Allocator al(dev);
  Rng rng(54);
  SealCase c;
  c.H = 4;
  c.T = 256;
  c.center = true;
  c.stats = true;
  c.slots = 1024;
  const Rows rows = make_rows(rng, c.H, c.T, true);
  const std::vector<float> mu = head_means(rows.K, c.H, c.T);
  for (int s = 0; s < 2; ++s) c.tau[s] = RkvTau{0.0f, -16.0f, 2.0f, 0};  // every token would be rescued
  SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu);
  bool untouched = region_untouched(o.pool, o.pool_bytes);
  for (int s = 0; s < 2; ++s)
    untouched = untouched && region_untouched(o.codes[s], o.codes_bytes[s]) &&
                region_untouched(o.scale[s], o.scale_bytes) && region_untouched(o.dir[s], o.dir_bytes);
  ctx.metric("codes, scales, directory and pool untouched (1 = yes)", untouched ? 1 : 0);
  CHECK(untouched);
  for (int s = 0; s < 2; ++s) {
    const RkvCounters& g = o.cnt.as<RkvCounters>()[s];
    const ref::StreamCache r = cpu_stream(c, s, s == 0 ? rows.K : rows.V, rows.knorm, mu, nullptr);
    long total = 0, l1 = 0;
    for (int b = 0; b < RKV_HBINS; ++b) {
      total += g.hist[b];
      l1 += std::labs(long(g.hist[b]) - long(r.counters.hist[b]));
    }
    CHECK(g.next == 0 && g.overflow == 0 && g.rescued == 0 && g.sealed == 0);
    CHECK(total == long(c.H) * (c.T - RKV_SINKS));
    CHECK(l1 <= 2);
  }
  free_out(al, o);
}

namespace {

// Drives a RescueKvCache through a fixed schedule of prefill chunks and
// decode steps without a model: synthetic K/V for 3 layers, 8 KV heads.
struct Flow {
  ModelDims dims{3, 16, 8, 128};
  uint32_t cap = 4096, max_chunk = 512;
  std::vector<uint32_t> chunks;
  uint32_t len = 0;
  std::vector<std::vector<float>> q, k, v;  // per layer: [len][heads][128]
  std::vector<Buffer> qb, kb, vb, qa, at;   // per layer: max_chunk rows

  struct Record {
    uint32_t first = 0, to = 0;
    std::vector<RkvTau> tau;  // [L][2], the thresholds this forward's seals used
  };

  Flow(Allocator& al) {
    for (uint32_t n : {512u, 512u, 333u}) chunks.push_back(n);
    for (int i = 0; i < 70; ++i) chunks.push_back(1);
    chunks.push_back(512);
    for (int i = 0; i < 40; ++i) chunks.push_back(1);
    chunks.push_back(200);
    for (int i = 0; i < 9; ++i) chunks.push_back(1);
    for (uint32_t n : chunks) len += n;
    Rng rng(55);
    const uint32_t nq = dims.n_head, nkv = dims.n_kv;
    for (uint32_t l = 0; l < dims.n_layer; ++l) {
      q.emplace_back(size_t(len) * nq * 128);
      k.emplace_back(size_t(len) * nkv * 128);
      v.emplace_back(size_t(len) * nkv * 128);
      for (float& x : q.back()) x = static_cast<float>(rng.gauss());
      for (size_t i = 0; i < size_t(len) * nkv; ++i) {
        raw_vector(rng, true, &k.back()[i * 128]);
        raw_vector(rng, false, &v.back()[i * 128]);
      }
      qb.push_back(al.alloc("test", size_t(max_chunk) * nq * 128 * 4));
      qa.push_back(al.alloc("test", size_t(max_chunk) * nq * 128 * 4));
      at.push_back(al.alloc("test", size_t(max_chunk) * nq * 128 * 4));
      kb.push_back(al.alloc("test", size_t(max_chunk) * nkv * 128 * 4));
      vb.push_back(al.alloc("test", size_t(max_chunk) * nkv * 128 * 4));
    }
  }

  void free(Allocator& al) {
    for (auto* list : {&qb, &kb, &vb, &qa, &at})
      for (Buffer& b : *list) al.free(b);
  }

  void run(Device& dev, RescueKvCache& cache, std::vector<Record>* rec) {
    cache.reset();
    uint32_t pos = 0;
    const uint32_t L = dims.n_layer, nq = dims.n_head, nkv = dims.n_kv;
    for (uint32_t n : chunks) {
      for (uint32_t l = 0; l < L; ++l) {
        std::memcpy(qb[l].data(), &q[l][size_t(pos) * nq * 128], size_t(n) * nq * 128 * 4);
        std::memcpy(kb[l].data(), &k[l][size_t(pos) * nkv * 128], size_t(n) * nkv * 128 * 4);
        std::memcpy(vb[l].data(), &v[l][size_t(pos) * nkv * 128], size_t(n) * nkv * 128 * 4);
      }
      Record r;
      r.first = cache.sealed();
      r.tau.assign(cache.taus(), cache.taus() + 2 * L);
      cache.begin_forward(pos, n);
      auto cmd = std::make_unique<Cmd>(dev);
      for (uint32_t l = 0; l < L; ++l) {
        cache.encode_layer(*cmd, l, pos, n, LayerIO{qb[l].get(), kb[l].get(), vb[l].get(), qa[l].get(), at[l].get()});
        if (cache.wants_sync(l)) {
          cmd->run();
          cmd.reset();  // each Cmd owns an autorelease pool: release before the next one
          cmd = std::make_unique<Cmd>(dev);
          cache.on_sync(l);
          r.tau[2 * l] = cache.taus()[2 * l];
          r.tau[2 * l + 1] = cache.taus()[2 * l + 1];
          cache.encode_resume(*cmd, l);
        }
      }
      cmd->run();
      cmd.reset();
      cache.end_forward(pos, n);
      r.to = cache.sealed();
      if (rec && r.to > r.first) rec->push_back(r);
      pos += n;
    }
  }

  // FNV-1a over everything attention will read: looked-up sealed vectors,
  // hot rows and rescue bits.
  uint64_t digest(const RescueKvCache& cache) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
      const uint8_t* b = static_cast<const uint8_t*>(p);
      for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    float x[128];
    for (uint32_t l = 0; l < dims.n_layer; ++l)
      for (int s = 0; s < 2; ++s)
        for (uint32_t hd = 0; hd < dims.n_kv; ++hd)
          for (uint32_t p = 0; p < cache.length(); ++p) {
            if (p < cache.sealed()) {
              cache.lookup(l, s, hd, p, x);
              const uint8_t bit = cache.is_rescued(l, s, hd, p) ? 1 : 0;
              mix(&bit, 1);
            } else {
              cache.hot_row(l, s, hd, p, x);
            }
            mix(x, sizeof x);
          }
    return h;
  }
};

}  // namespace

TEST(seal, cache_flow_is_deterministic) {
  Device dev;
  Allocator al(dev);
  Flow f(al);
  QuantProfile prof;  // the chosen profile: K3/V3, rotation, L2 2.5%, centered Keys
  prof.kbits = prof.vbits = 3;
  prof.rotate = true;
  prof.trigger = RKV_TRIG_L2;
  prof.rho = 0.025;
  prof.center = 1;
  auto cache = std::make_unique<RescueKvCache>(dev, al, f.dims, f.cap, prof, f.max_chunk);
  std::vector<Flow::Record> rec;
  f.run(dev, *cache, &rec);
  const uint32_t L = f.dims.n_layer, H = f.dims.n_kv, sealed = cache->sealed(), len = cache->length();
  ctx.metric("tokens in the schedule", len);
  ctx.metric("forwards", static_cast<double>(f.chunks.size()));
  ctx.metric("sealed tokens per head", sealed);
  ctx.metric("pool rows per layer and stream", cache->policy().slots());
  CHECK(len == f.len);
  CHECK(sealed == sealed_after(len));

  // Run 1 against the CPU: what each stored vector must look like.
  long hot_wrong = 0, rescued_wrong = 0, lookups_off = 0, vectors = 0, differ_near = 0, differ_far = 0;
  long rescued_nonsink[2] = {0, 0}, sinks_kept = 0;
  double mu_err = 0, mu_max = 0;
  for (uint32_t l = 0; l < L; ++l) {
    // The Key mean: positions [1, 512) of the first chunk, stored form.
    for (uint32_t hd = 0; hd < H; ++hd) {
      float acc[128] = {};
      uint16_t st[128];
      for (uint32_t p = 1; p < 512; ++p) {
        stored_vector(&f.k[l][(size_t(p) * H + hd) * 128], true, st);
        for (int d = 0; d < 128; ++d) acc[d] += ref::from_half_bits(st[d]);
      }
      for (int d = 0; d < 128; ++d) {
        const float want = acc[d] / 511.0f, got = cache->key_mean(l)[hd * 128 + d];
        mu_err = std::max(mu_err, double(std::fabs(want - got)));
        mu_max = std::max(mu_max, double(std::fabs(want)));
      }
    }
    for (int s = 0; s < 2; ++s)
      for (uint32_t hd = 0; hd < H; ++hd)
        for (uint32_t p = 0; p < len; ++p) {
          uint16_t st[128];
          stored_vector(&(s == 0 ? f.k[l] : f.v[l])[(size_t(p) * H + hd) * 128], true, st);
          float got[128];
          if (p >= sealed) {
            cache->hot_row(l, s, hd, p, got);
            for (int d = 0; d < 128; ++d) hot_wrong += ref::to_half_bits(got[d]) != st[d];
            continue;
          }
          ++vectors;
          cache->lookup(l, s, hd, p, got);
          const bool gpu_r = cache->is_rescued(l, s, hd, p);
          float x[128], want[128];
          const float* mu = cache->key_mean(l) + size_t(hd) * 128;
          for (int d = 0; d < 128; ++d) x[d] = ref::from_half_bits(st[d]) - (s == 0 ? mu[d] : 0.0f);
          ref::Quantized qz;
          ref::quantize(x, 3, ref::Levels::Uniform, static_cast<ref::Stream>(s), qz);
          const Flow::Record* r = nullptr;
          for (const auto& e : rec)
            if (p >= e.first && p < e.to) r = &e;
          const float tau = r ? r->tau[2 * l + s].tau : INFINITY;
          const bool cpu_r = p < RKV_SINKS || qz.err > tau;
          if (gpu_r != cpu_r) (std::fabs(qz.err - tau) <= 0.02f * tau ? differ_near : differ_far) += 1;
          if (p < RKV_SINKS) sinks_kept += gpu_r;
          else rescued_nonsink[s] += gpu_r;
          if (gpu_r) {
            for (int d = 0; d < 128; ++d) rescued_wrong += ref::to_half_bits(got[d]) != st[d];
          } else {
            ref::dequantize(qz.codes, qz.scale, 3, ref::Levels::Uniform, want);
            if (s == 0)
              for (int d = 0; d < 128; ++d) want[d] += mu[d];
            lookups_off += ref::rel_l2(got, want, 128) > 1e-6;
          }
        }
  }
  const SealTotals tk = cache->totals(0), tv = cache->totals(1);
  const double nonsink = double(L) * H * (sealed - RKV_SINKS);
  ctx.metric("Key mean: max |GPU - CPU| / max |mean|", mu_err / mu_max);
  ctx.metric("hot-window elements not equal to the stored vector", static_cast<double>(hot_wrong));
  ctx.metric("rescued elements not equal to the stored vector", static_cast<double>(rescued_wrong));
  ctx.metric("quantized vectors off the CPU by > 1e-6 rel", static_cast<double>(lookups_off));
  ctx.metric("decisions differing within 2% of tau", static_cast<double>(differ_near));
  ctx.metric("decisions differing farther from tau", static_cast<double>(differ_far));
  ctx.metric("K: triggered rescues, share of non-sink tokens", rescued_nonsink[0] / nonsink);
  ctx.metric("V: triggered rescues, share of non-sink tokens", rescued_nonsink[1] / nonsink);
  ctx.metric("overflow, K + V", static_cast<double>(tk.overflow + tv.overflow));
  CHECK(mu_err <= 1e-5 * mu_max);
  CHECK(hot_wrong == 0);
  CHECK(rescued_wrong == 0);
  CHECK(lookups_off <= vectors / 1000);
  CHECK(differ_far == 0);
  CHECK(differ_near <= vectors / 1000);
  CHECK(sinks_kept == long(L) * 2 * H * RKV_SINKS);
  CHECK(tk.overflow == 0 && tv.overflow == 0);
  CHECK(tk.sealed == uint64_t(L) * H * sealed && tv.sealed == uint64_t(L) * H * sealed);
  CHECK(rescued_nonsink[0] > 0 && rescued_nonsink[1] > 0);

  // 50 runs: identical looked-up contents. Every tenth run uses a new cache;
  // the others reset the old one.
  const uint64_t first = f.digest(*cache);
  int same = 1;
  for (int run = 1; run < 50; ++run) {
    if (run % 10 == 0) cache = std::make_unique<RescueKvCache>(dev, al, f.dims, f.cap, prof, f.max_chunk);
    f.run(dev, *cache, nullptr);
    same += f.digest(*cache) == first;
  }
  ctx.metric("runs with identical looked-up contents (of 50)", same);
  CHECK(same == 50);
  cache.reset();
  f.free(al);
}

TEST(seal, seal_time) {
  // One 512-token prefill chunk of one layer: 16 blocks x 8 heads x 2 streams.
  Device dev;
  Allocator al(dev);
  Rng rng(56);
  SealCase c;
  c.T = 512;
  c.center = true;
  c.slots = 4096;
  const Rows rows = make_rows(rng, c.H, c.T, true);
  const std::vector<float> mu = head_means(rows.K, c.H, c.T);
  for (int s = 0; s < 2; ++s) c.tau[s] = RkvTau{8.0f, -8.0f, 4.0f, 0};
  for (uint32_t sg : {8u, 32u}) {
    c.sg = sg;
    std::vector<double> ms;
    for (int i = 0; i < 25; ++i) {
      double t = 0;
      SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu, &t);
      if (i >= 5) ms.push_back(t);
      free_out(al, o);
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    ctx.metric(std::string("seal of 512 tokens x 8 heads x K+V, ") + (sg == 8 ? "8x4" : "32x1") + ", median GPU ms",
               ms[ms.size() / 2]);
  }
}
