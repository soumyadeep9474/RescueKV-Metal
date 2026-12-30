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
#include "../src/ref/mean_ref.h"
#include "../src/ref/quant_ref.h"
#include "../src/rope_mean.h"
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
  const int n = std::min(T, 512);
  for (int h = 0; h < H; ++h) {
    float acc[128] = {};
    for (int t = 1; t < n; ++t)
      for (int d = 0; d < 128; ++d) acc[d] += ref::from_half_bits(K[(size_t(h) * T + t) * 128 + d]);
    for (int d = 0; d < 128; ++d) mu[size_t(h) * 128 + d] = acc[d] / float(n - 1);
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
  bool lloyd = false, center = false, stats = false, vunbiased = false;
  uint32_t trigger = RKV_TRIG_L2, slots = 0, layer = 5;
  bool sinks = true, count = true, pool8 = false;
  RkvTau tau[2] = {};
  ref::StreamFormat fmt(int s) const {
    return {s == 0 ? kbits : vbits, lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform,
            s == 0 || vunbiased ? ref::Scale::Unbiased : ref::Scale::LeastSquares};
  }
};

// Output buffers of one seal, each with guard bytes around it.
struct SealOut {
  Buffer codes[2], scale[2], dir[2], pool, keys, cnt;
  size_t codes_bytes[2] = {}, scale_bytes = 0, dir_bytes = 0, pool_bytes = 0, keys_bytes = 0;
  bool intact() const {
    bool ok = guards_intact(pool, pool_bytes) && guards_intact(keys, keys_bytes);
    for (int s = 0; s < 2; ++s)
      ok = ok && guards_intact(codes[s], codes_bytes[s]) && guards_intact(scale[s], scale_bytes) && guards_intact(dir[s], dir_bytes);
    return ok;
  }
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
  o.keys_bytes = 2 * HT * 2;
  o.keys = guarded(al, o.keys_bytes);
  o.cnt = al.alloc("test", 2 * sizeof(RkvCounters));
  Buffer kb = al.alloc("test", K.size() * 2), vb = al.alloc("test", V.size() * 2);
  Buffer mub = al.alloc("test", size_t(c.H) * 128 * 4), tb = al.alloc("test", sizeof c.tau);
  std::memcpy(kb.data(), K.data(), K.size() * 2);
  std::memcpy(vb.data(), V.data(), V.size() * 2);
  if (!mu.empty()) std::memcpy(mub.data(), mu.data(), mu.size() * 4);
  std::memcpy(tb.data(), c.tau, sizeof c.tau);

  SealCall call;
  RkvSealArgs& a = call.args;
  a.n_blocks = static_cast<uint32_t>(c.T / 32);
  a.n_kv = static_cast<uint32_t>(c.H);
  a.head_stride = static_cast<uint32_t>(c.T);
  a.layer = c.layer;
  a.slots = c.slots;
  a.sinks = c.sinks ? 1u : 0u;
  a.center = c.center ? 1u : 0u;
  a.count = c.count ? 1u : 0u;
  a.src = {0, 0xFFFFFFFFu, static_cast<uint32_t>(c.T), 0};
  call.src[0] = {kb.get(), 0};
  call.src[1] = {vb.get(), 0};
  for (int s = 0; s < 2; ++s) {
    call.codes[s] = {o.codes[s].get(), kGuard};
    call.scale[s] = {o.scale[s].get(), kGuard};
    call.dir[s] = {o.dir[s].get(), kGuard};
  }
  call.pool = {o.pool.get(), kGuard};
  call.keys = {o.keys.get(), kGuard};
  call.counters = {o.cnt.get(), 0};
  call.tau = {tb.get(), 0};
  call.mean = {mub.get(), 0};
  FnConsts fc;
  fc.u(RKV_FC_KBITS, c.kbits).u(RKV_FC_VBITS, c.vbits).b(RKV_FC_KLLOYD, c.lloyd).b(RKV_FC_VLLOYD, c.lloyd)
      .b(RKV_FC_POOL8, c.pool8).b(RKV_FC_VUNB, c.vunbiased);
  Cmd cmd(dev);
  encode_seal_passes(dev, cmd, fc, c.trigger, c.stats, call);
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
  al.free(o.keys);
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
  ref::seal(sc, 0, c.T / 32, src.data(), knorm.data(), p, errs ? errs->data() : nullptr);
  return sc;
}

struct Compare {
  long codes = 0, codes_equal = 0;
  long scales = 0, scales_equal = 0;
  long scale_ulp_max = 0;  // where all codes are equal: another code is another scale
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
      long same = 0;
      for (int e = 0; e < 128; ++e) same += cg[e] == cr[e];
      k.codes_equal += same;
      k.codes += 128;
      k.scales += 1;
      const long sg = ref::code_scale(g, h, t), sr = ref::code_scale(r, h, t);
      k.scales_equal += sg == sr;
      if (same == 128) k.scale_ulp_max = std::max(k.scale_ulp_max, std::labs(sg - sr));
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
          k.row8_scale_off += g.scale[i] != sc;
          float got[128], want[128];
          ref::dequantize_row8(gq, g.scale[i], got);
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

// The means that turn with RoPE, and what the blocks get from them.
TEST(seal, means_that_turn) {
  Device dev;
  Allocator al(dev);
  const ModelDims d{2, 12, 4, 128};
  const uint32_t n = 1100, blocks = 40, G = d.n_head / d.n_kv;
  const std::vector<float> freq = rope_frequencies(1e6);
  Rng rng(52);
  std::vector<float> q(size_t(n) * d.n_head * 128), k(size_t(n) * d.n_kv * 128);
  for (float& x : q) x = static_cast<float>(1 + rng.gauss());
  for (float& x : k) x = static_cast<float>(3 + rng.gauss());
  k[(size_t(300) * d.n_kv + 1) * 128 + 77] = INFINITY;
  q[(size_t(500) * d.n_head + 2 * G) * 128] = NAN;
  RopeMeans whole(al, d, blocks, freq), parts(al, d, blocks, freq);
  CHECK(whole.epochs() == 5);
  Buffer qb = al.alloc("test", q.size() * 4), kb = al.alloc("test", k.size() * 4);
  auto run = [&](const RopeMeans& r, uint32_t pos, uint32_t count) {
    std::memcpy(qb.data(), &q[size_t(pos) * d.n_head * 128], size_t(count) * d.n_head * 512);
    std::memcpy(kb.data(), &k[size_t(pos) * d.n_kv * 128], size_t(count) * d.n_kv * 512);
    Cmd cmd(dev);
    r.encode_sums(dev, cmd, 1, pos, count, qb.get(), kb.get());
    cmd.run();
  };
  run(whole, 0, n);
  for (uint32_t pos = 0, step = 1; pos < n; pos += step, step = 1 + step * 13 % 170) run(parts, pos, std::min(step, n - pos));
  const size_t floats = size_t(d.n_kv) * whole.epochs() * 2 * 128;
  CHECK(std::memcmp(whole.means(1), parts.means(1), floats * 4) == 0);
  CHECK(std::count(whole.means(0), whole.means(0) + floats, 0.0f) == long(floats));  // the other layer

  std::vector<float> bal(size_t(d.n_kv) * 128);
  for (float& x : bal) x = static_cast<float>(std::exp(rng.gauss()));
  Buffer bb = al.alloc("test", bal.size() * 4);
  std::memcpy(bb.data(), bal.data(), bal.size() * 4);
  double means = 0, rows = 0;
  std::vector<std::vector<float>> want;  // per head
  for (uint32_t h = 0; h < d.n_kv; ++h) {
    std::vector<float> hk(size_t(n) * 128), hq(size_t(n) * G * 128);
    for (uint32_t t = 0; t < n; ++t) {
      std::copy_n(&k[(size_t(t) * d.n_kv + h) * 128], 128, &hk[size_t(t) * 128]);
      std::copy_n(&q[(size_t(t) * d.n_head + h * G) * 128], G * 128, &hq[size_t(t) * G * 128]);
    }
    RkvRunning r{};
    want.emplace_back(size_t(whole.epochs()) * 2 * 128);
    ref::key_means(hk.data(), hq.data(), G, 0, n, whole.turns(), whole.epochs(), r, want.back().data());
    CHECK(r.n[0] == n - 1 - (h == 1) && r.n[1] == n - 1 - (h == 2));
    for (size_t i = 0; i < want.back().size(); i += 128)
      means = std::max(means, ref::rel_l2(whole.means(1) + size_t(h) * want.back().size() + i, &want.back()[i], 128));
  }
  const uint32_t first = 7, count = 20, stride = 25;
  Buffer key = al.alloc("test", size_t(d.n_kv) * stride * 512), query = al.alloc("test", size_t(d.n_kv) * stride * 512);
  for (const bool rotate : {false, true})
    for (const bool balanced : {false, true})
      for (const bool both : {false, true}) {
        std::memset(key.data(), 0, key.size());
        std::memset(query.data(), 0, query.size());
        {
          Cmd cmd(dev);
          whole.encode_rows(dev, cmd, 1, first, count, {key.get(), 0, both ? query.get() : nullptr, 0, stride}, rotate,
                            balanced ? bb.get() : nullptr, 0);
          cmd.run();
        }
        for (uint32_t h = 0; h < d.n_kv; ++h)
          for (uint32_t b = 0; b < stride; ++b)
            for (int kind = 0; kind < 2; ++kind) {
              const float* got = (kind == 0 ? key : query).as<float>() + (size_t(h) * stride + b) * 128;
              float ref_row[128];
              if (b >= count || (kind == 1 && !both)) {
                CHECK(std::count(got, got + 128, 0.0f) == 128);
                continue;
              }
              ref::block_row(want[h].data(), whole.turns(), first + b, kind, 1.0f / std::sqrt(128.0f), balanced ? &bal[size_t(h) * 128] : nullptr,
                             rotate, ref_row);
              rows = std::max(rows, ref::rel_l2(got, ref_row, 128));
            }
      }
  ctx.metric("means, rel L2 to the reference", means);
  ctx.metric("rows of the blocks, rel L2 to the reference", rows);
  CHECK(means < 1e-4 && rows < 1e-4);
  whole.reset();
  CHECK(std::count(whole.means(1), whole.means(1) + floats, 0.0f) == long(floats));
}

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
  std::vector<float> bal(size_t(nkv) * 128);  // factors of balanced Keys
  for (float& x : bal) x = static_cast<float>(std::exp(rng.gauss()));
  Buffer bb = al.alloc("test", bal.size() * 4);
  std::memcpy(bb.data(), bal.data(), bal.size() * 4);
  struct Dst {
    RkvRows rows;
    const char* name;
  };
  // The hot ring (positions 50..89 wrap at 64) and a scratch starting at 30.
  const Dst dsts[] = {{{0, 63, 64, 0}, "ring"}, {{30, 0xFFFFFFFFu, 100, 0}, "scratch"}};
  struct Form {
    bool rotate, balanced;
  };
  for (const auto& [rotate, balanced] : {Form{true, false}, Form{false, false}, Form{true, true}})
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
        cmd.set(dev.pipeline("rkv_append", FnConsts().b(RKV_FC_ROTATE, rotate).b(RKV_FC_BAL, balanced)));
        cmd.buf(0, qb.get());
        cmd.buf(1, kb.get());
        cmd.buf(2, vb.get());
        cmd.buf(3, qa.get());
        cmd.buf(4, Kd.get(), kGuard);
        cmd.buf(5, Vd.get(), kGuard);
        cmd.arg(6, a);
        if (balanced) cmd.buf(10, bb.get());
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
            float x[128];
            std::memcpy(x, &(s == 0 ? k : v)[(size_t(t) * nkv + h) * 128], sizeof x);
            for (int e = 0; e < 128 && s == 0 && balanced; ++e) x[e] *= bal[h * 128 + e];
            stored_vector(x, rotate, want);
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
        float x[128], y[128];
        std::memcpy(x, &q[i * 128], sizeof x);
        for (int e = 0; e < 128 && balanced; ++e) x[e] /= bal[i % nq / (nq / nkv) * 128 + size_t(e)];
        if (rotate) ref::rotate(x, y);
        else std::memcpy(y, x, sizeof y);
        for (float& e : y) e *= a.q_scale;
        q_err = std::max(q_err, ref::rel_l2(qa.as<float>() + i * 128, y, 128));
      }
      const std::string tag = std::string(balanced ? "balanced and " : "") + (rotate ? "rotated" : "plain") + ", " + dst.name + ": ";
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
    uint32_t trigger;
    const char* name;
    bool pool8 = false, vunbiased = false;
  };
  const Cfg cfgs[] = {
      {3, 3, false, true, RKV_TRIG_L2, "K3/V3 ctrK l2"},
      {3, 3, false, false, RKV_TRIG_L2, "K3/V3 l2"},
      {3, 3, true, true, RKV_TRIG_L2, "K3/V3 Lloyd-Max ctrK l2"},
      {4, 3, false, true, RKV_TRIG_L2, "K4/V3 ctrK l2"},
      {8, 3, false, false, RKV_TRIG_L2, "K8/V3 l2"},
      {2, 2, false, true, RKV_TRIG_L2, "K2/V2 ctrK l2"},
      {4, 2, true, true, RKV_TRIG_L2, "K4/V2 Lloyd-Max ctrK l2"},
      {3, 3, false, true, RKV_TRIG_NORM, "K3/V3 ctrK small-norm"},
      {3, 3, false, true, RKV_TRIG_RAND, "K3/V3 ctrK random"},
      {3, 3, false, true, RKV_TRIG_NONE, "K3/V3 ctrK no rescue"},
      {3, 3, false, true, RKV_TRIG_L2, "K3/V3 ctrK l2 INT8 pool", true},
      {4, 2, false, true, RKV_TRIG_L2, "K4/V2 ctrK l2 INT8 pool, unbiased Values", true, true},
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
    c.pool8 = cf.pool8;
    c.vunbiased = cf.vunbiased;
    c.sinks = cf.trigger != RKV_TRIG_NONE;
    c.slots = c.sinks ? static_cast<uint32_t>(c.H * c.T) : 0;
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
      ctx.metric(tag + "scales off the CPU", double(k.scales - k.scales_equal));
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
      // An 8-bit error is a small difference of large sums, so it moves
      // across a bin edge more often.
      CHECK(k.hist_l1 <= std::max<long>(2, k.hist_total / ((s == 0 ? cf.kbits : cf.vbits) == 8 ? 100 : 1000)));
      if (c.sinks)
        for (int h = 0; h < c.H; ++h)
          for (int t = 0; t < RKV_SINKS; ++t) CHECK(ref::is_rescued(g, h, t));
      if (c.slots == 0) CHECK(k.rescued == 0);
      // The same vectors in the same rows, so the used part of the pool is equal too.
      if (k.differ_near == 0)
        CHECK(g.dir == r.dir && (c.pool8 || std::equal(r.pool.begin(), r.pool.begin() + long(r.counters.next) * 128, g.pool.begin())));
    }
    CHECK(o.intact());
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
  {
    SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu);
    const bool guards = o.intact();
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
      const std::string tag = s == 0 ? "K: " : "V: ";
      ctx.metric(tag + "overflow counter", g.counters.overflow);
      ctx.metric(tag + "mask bits set", static_cast<double>(bits));
      CHECK(g.counters.next == c.slots);
      CHECK(g.counters.overflow == static_cast<uint32_t>(n_tok) - c.slots);
      CHECK(g.counters.rescued == c.slots);
      CHECK(g.counters.sealed == static_cast<uint32_t>(n_tok));
      CHECK(bits == static_cast<long>(c.slots));
      CHECK(slots_once == static_cast<long>(c.slots));
      CHECK(slot_bad == 0 && rows_wrong == 0);
      CHECK(codes_equal >= static_cast<long>(0.999 * double(g.codes.size())));  // the 3-bit versions stay
    }
    ctx.metric("guard bytes intact (1 = yes)", guards ? 1 : 0);
    CHECK(guards);
    free_out(al, o);
  }
}

TEST(seal, overflow_keeps_the_largest_errors) {
  // More tokens want a row than the pool has. The rows must go to the largest
  // errors, and every run must give the same bytes: blocks are sealed in
  // parallel, so a pool that serves whoever comes first depends on timing.
  Device dev;
  Allocator al(dev);
  Rng rng(57);
  for (uint32_t trigger : {RKV_TRIG_L2, RKV_TRIG_NORM, RKV_TRIG_RAND}) {
    SealCase c;
    c.center = true;
    c.trigger = trigger;
    c.slots = 1200;
    const Rows rows = make_rows(rng, c.H, c.T, true);
    const std::vector<float> mu = head_means(rows.K, c.H, c.T);
    const size_t n_tok = size_t(c.H) * c.T;
    std::vector<float> errs[2];
    for (int s = 0; s < 2; ++s) {
      cpu_stream(c, s, s == 0 ? rows.K : rows.V, rows.knorm, mu, &errs[s]);
      c.tau[s] = RkvTau{0, -8.0f, 4.0f, 0x66666666u};  // the random trigger: 40% of the tokens
      if (trigger == RKV_TRIG_L2) c.tau[s].tau = quantile(errs[s], 0.6);
      if (trigger == RKV_TRIG_NORM) c.tau[s].tau = quantile(rows.knorm, 0.4);
    }
    const char* name = trigger_name(trigger);
    std::vector<uint8_t> first;
    int same = 0;
    constexpr int kRuns = 12;
    for (int run = 0; run < kRuns; ++run) {
      SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu);
      std::vector<uint8_t> bytes;
      for (const Buffer* b : {&o.dir[0], &o.dir[1], &o.pool, &o.cnt}) bytes.insert(bytes.end(), b->as<uint8_t>(), b->as<uint8_t>() + b->size());
      if (run == 0) {
        first = bytes;
        for (int s = 0; s < 2; ++s) {
          const std::vector<uint16_t>& src = s == 0 ? rows.K : rows.V;
          const ref::StreamCache g = gpu_stream(o, c, s, mu), r = cpu_stream(c, s, src, rows.knorm, mu, nullptr);
          // Urgency of every token: larger is more urgent.
          auto urgency = [&](size_t i) {
            if (trigger == RKV_TRIG_L2) return double(errs[s][i]);
            if (trigger == RKV_TRIG_NORM) return -double(rows.knorm[i]);
            return -double(rkv_hash(c.layer, uint32_t(i / c.T), uint32_t(i % c.T)));
          };
          double lowest_kept = INFINITY, highest_dropped = -INFINITY;
          long kept = 0, wanted = 0, sinks = 0, differ = 0;
          for (size_t i = 0; i < n_tok; ++i) {
            const int h = int(i / c.T), t = int(i % c.T);
            const bool sink = t < RKV_SINKS;
            const bool want = sink || (trigger == RKV_TRIG_L2     ? errs[s][i] > c.tau[s].tau
                                       : trigger == RKV_TRIG_NORM ? rows.knorm[i] < c.tau[0].tau
                                                                  : rkv_hash(c.layer, uint32_t(h), uint32_t(t)) < c.tau[0].rnd_thr);
            const bool got = ref::is_rescued(g, h, t);
            differ += got != ref::is_rescued(r, h, t);
            wanted += want;
            kept += got;
            sinks += got && sink;
            if (sink || !want) continue;
            if (got) lowest_kept = std::min(lowest_kept, urgency(i));
            else highest_dropped = std::max(highest_dropped, urgency(i));
          }
          const std::string tag = std::string(name) + (s == 0 ? " K: " : " V: ");
          ctx.metric(tag + "rows wanted (the pool has 1200)", double(wanted));
          ctx.metric(tag + "lowest urgency kept", lowest_kept);
          ctx.metric(tag + "highest urgency dropped", highest_dropped);
          ctx.metric(tag + "decisions that differ from the CPU", double(differ));
          CHECK(kept == long(c.slots));
          CHECK(sinks == long(c.H) * RKV_SINKS);
          // One FP16 step of slack: that is the precision of the order.
          CHECK(highest_dropped <= lowest_kept + 2e-3 * std::fabs(lowest_kept));
          CHECK(g.counters.overflow > 0 && std::labs(long(g.counters.overflow) - (wanted - long(c.slots))) <= 4);
          CHECK(differ <= 4);
        }
      }
      same += bytes == first;
      free_out(al, o);
    }
    ctx.metric(std::string(name) + ": runs with identical bytes (of 12)", same);
    CHECK(same == kRuns);
  }
}

TEST(seal, assign_matches_reference) {
  // rkv_assign alone, on random keys: few and many ties, any number of free
  // rows, blocks that start inside the cache, and a pool already in use.
  Device dev;
  Allocator al(dev);
  Rng rng(58);
  const uint32_t T = 4096;
  long cases = 0, wrong = 0, over = 0;
  Buffer keys = al.alloc("test", 2 * 8 * size_t(T) * 2), cnt = al.alloc("test", 2 * sizeof(RkvCounters));
  for (int i = 0; i < 300; ++i) {
    const uint32_t H = 1 + rng.u32() % 8, nb = 1 + rng.u32() % (i % 10 == 0 ? 128 : 20);
    const uint32_t first = 32 * (rng.u32() % (T / 32 - nb + 1)), next = rng.u32() % 50;
    const size_t n = size_t(H) * nb * 32, dir_bytes = size_t(H) * (T / 32) * 8;
    const uint32_t distinct = i % 3 == 0 ? 3 : i % 3 == 1 ? 700 : 65535;
    std::vector<uint16_t> k[2];
    size_t want[2] = {0, 0};
    for (int s = 0; s < 2; ++s)
      for (size_t j = 0; j < n; ++j) {
        const uint32_t r = rng.u32();
        k[s].push_back(r % 3 == 0 ? 0 : r % 97 == 1 ? 0xFFFF : uint16_t(1 + (r >> 8) % distinct * (65534 / distinct)));
        want[s] += k[s].back() != 0;
      }
    // Around the number of keys of the first stream, and at the extremes.
    const uint32_t room = i % 7 == 0 ? 0 : i % 7 == 1 ? 1 : i % 7 == 2 ? uint32_t(want[0]) : rng.u32() % uint32_t(want[0] + 20);
    for (int s = 0; s < 2; ++s) std::memcpy(keys.as<uint16_t>() + s * n, k[s].data(), n * 2);
    std::memset(cnt.data(), 0, cnt.size());
    Buffer dir[2] = {guarded(al, dir_bytes), guarded(al, dir_bytes)};
    SealCall c;
    c.args.first = first;
    c.args.n_blocks = nb;
    c.args.n_kv = H;
    c.args.head_stride = T;
    c.args.slots = next + room;
    c.keys = {keys.get(), 0};
    c.counters = {cnt.get(), 0};
    for (int s = 0; s < 2; ++s) {
      c.dir[s] = {dir[s].get(), kGuard};
      cnt.as<RkvCounters>()[s].next = next;
    }
    {
      Cmd cmd(dev);
      encode_assign(dev, cmd, c);
      cmd.run();
    }
    for (int s = 0; s < 2; ++s) {
      const std::vector<uint8_t> kept = ref::assign_rows(k[s], room);
      const RkvCounters& g = cnt.as<RkvCounters>()[s];
      std::vector<uint32_t> expect(dir_bytes / 4, 0xA5A5A5A5u);  // other blocks stay as they were
      uint32_t row = next;
      for (size_t j = 0; j < n; ++j) {
        uint32_t* d = &expect[(j / (nb * 32) * (T / 32) + first / 32 + j % (nb * 32) / 32) * 2];
        if (j % 32 == 0) {
          d[0] = 0;
          d[1] = row;
        }
        d[0] |= uint32_t(kept[j]) << (j % 32);
        row += kept[j];
      }
      const uint32_t used = row - next;
      wrong += std::memcmp(dir[s].as<uint8_t>() + kGuard, expect.data(), dir_bytes) != 0 || g.next != row || g.rescued != used ||
               g.overflow != want[s] - used || g.sealed != n;
      over += want[s] > room;
      CHECK(guards_intact(dir[s], dir_bytes));
      al.free(dir[s]);
      ++cases;
    }
  }
  ctx.metric("streams assigned", double(cases));
  ctx.metric("of them with more keys than rows", double(over));
  ctx.metric("directories or counters that differ from the CPU", double(wrong));
  CHECK(wrong == 0 && over > cases / 3);
}

TEST(seal, nonfinite_vectors_are_rescued_and_counted) {
  // The review's finding 9 on the GPU: a vector with a NaN or an infinity must
  // take a row whatever the trigger, stay out of the histogram, and read back
  // as not finite, with and without a pool.
  Device dev;
  Allocator al(dev);
  Rng rng(59);
  const uint16_t bads[] = {0x7E00, 0x7C00, 0xFC00, 0xFE01};
  for (uint32_t trigger : {RKV_TRIG_NONE, RKV_TRIG_L2, RKV_TRIG_NORM, RKV_TRIG_RAND})
    for (int bits : {2, 3, 8})
      for (bool pool8 : {false, true})
        for (uint32_t slots : {400u, 0u}) {
          SealCase c;
          c.H = 2;
          c.T = 128;
          c.kbits = c.vbits = bits;
          c.trigger = trigger;
          c.pool8 = pool8;
          c.slots = slots;
          c.center = true;
          for (int s = 0; s < 2; ++s) c.tau[s] = RkvTau{trigger == RKV_TRIG_NORM ? 0.0f : INFINITY, -8.0f, 4.0f, 0};
          Rows rows = make_rows(rng, c.H, c.T, true);
          const std::vector<float> mu(size_t(c.H) * 128, 0.5f);
          std::vector<uint8_t> bad[2];
          for (int s = 0; s < 2; ++s) {
            bad[s].assign(size_t(c.H) * c.T, 0);
            for (uint16_t b : bads) {
              const size_t i = rng.u32() % bad[s].size();
              bad[s][i] = 1;
              (s == 0 ? rows.K : rows.V)[i * 128 + rng.u32() % 128] = b;
            }
          }
          for (size_t i = 0; i < rows.knorm.size(); ++i) rows.knorm[i] = norm_of(&rows.K[i * 128]);
          SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu);
          for (int s = 0; s < 2; ++s) {
            const ref::StreamCache g = gpu_stream(o, c, s, mu);
            const ref::StreamCache r = cpu_stream(c, s, s == 0 ? rows.K : rows.V, rows.knorm, mu, nullptr);
            long wrong = 0, n_bad = 0;
            for (size_t i = 0; i < bad[s].size(); ++i) {
              const int h = int(i / c.T), t = int(i % c.T);
              n_bad += bad[s][i];
              wrong += ref::is_rescued(g, h, t) != (slots > 0 && (bad[s][i] || t < RKV_SINKS));
              float v[128];
              ref::lookup(g, h, t, v);
              const bool finite = std::all_of(v, v + 128, [](float x) { return std::isfinite(x); });
              wrong += finite == (bad[s][i] != 0);
            }
            long hist = 0, hist_ref = 0;
            for (int b = 0; b < RKV_HBINS; ++b) {
              hist += g.counters.hist[b];
              hist_ref += r.counters.hist[b];
            }
            CHECK(wrong == 0);
            CHECK(g.counters.nonfinite == uint32_t(n_bad) && r.counters.nonfinite == uint32_t(n_bad));
            CHECK(hist == hist_ref);
            CHECK(g.counters.rescued == r.counters.rescued && g.counters.overflow == 0);
          }
          CHECK(o.intact());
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
    const std::string tag = s == 0 ? "K: " : "V: ";
    ctx.metric(tag + "vectors in the histogram", double(total));
    ctx.metric(tag + "histogram counts that differ from the CPU", double(l1));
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
          ref::quantize(x, 3, ref::Levels::Uniform, prof.scale(uint32_t(s)), qz);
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
  std::vector<double> ms;
  for (int i = 0; i < 25; ++i) {
    double t = 0;
    SealOut o = run_seal(dev, al, c, rows.K, rows.V, mu, &t);
    if (i >= 5) ms.push_back(t);
    free_out(al, o);
  }
  std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
  ctx.metric("seal of 512 tokens x 8 heads x K+V, median GPU ms", ms[ms.size() / 2]);
}
