// Phase 6: fused attention (shaders/rescuekv_attn.metal). Gate: within 1e-3 of
// the CPU reference on the same cache; with 100% rescue, within 1e-3 of the
// FP16 kernel.
#include <algorithm>
#include <cmath>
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

// Qwen3-4B/8B attention shape: 32 query heads over 8 KV heads.
const ModelDims kDims{1, 32, 8, 128};

// Activations as the model would produce them after RoPE: Keys with strong
// channels and constant offsets, Values plain, queries scaled so that scores
// spread over a few units.
struct Inputs {
  ModelDims dims;
  uint32_t len;
  std::vector<std::vector<float>> q, k, v;  // per layer: [len][heads][128]

  Inputs(const ModelDims& d, uint32_t n, uint64_t seed) : dims(d), len(n) {
    Rng rng(seed);
    for (uint32_t l = 0; l < d.n_layer; ++l) {
      q.emplace_back(size_t(n) * d.n_head * 128);
      k.emplace_back(size_t(n) * d.n_kv * 128);
      v.emplace_back(size_t(n) * d.n_kv * 128);
      for (float& x : q.back()) x = static_cast<float>(0.3 * rng.gauss());
      for (size_t i = 0; i < size_t(n) * d.n_kv; ++i) {
        const double nk = std::exp(0.3 * rng.gauss()), nv = std::exp(0.5 * rng.gauss());
        for (int e = 0; e < 128; ++e) {
          double x = rng.gauss() * nk;
          if (e == 5 || e == 70) x *= 6.0;
          if (e == 17) x += 12.0;
          k.back()[i * 128 + e] = static_cast<float>(x);
          v.back()[i * 128 + e] = static_cast<float>(rng.gauss() * nv);
        }
      }
    }
  }

  // The vector as the cache stores it in FP16: rotated or not.
  void stored(uint32_t l, int s, uint32_t h, uint32_t p, bool rotate, float* out) const {
    const float* x = &(s == 0 ? k : v)[l][(size_t(p) * dims.n_kv + h) * 128];
    float y[128];
    if (rotate) ref::rotate(x, y);
    else std::memcpy(y, x, sizeof y);
    for (int e = 0; e < 128; ++e) out[e] = ref::round_to_half(y[e]);
  }
};

// Runs forwards through any KvCache the way Qwen3::forward does, with the
// synthetic activations in per-layer buffers.
struct Driver {
  Device& dev;
  Allocator& al;
  ModelDims dims;
  uint32_t max_chunk;
  std::vector<Buffer> qb, kb, vb, qa, at;

  Driver(Device& d, Allocator& a, const ModelDims& m, uint32_t chunk) : dev(d), al(a), dims(m), max_chunk(chunk) {
    for (uint32_t l = 0; l < m.n_layer; ++l) {
      qb.push_back(al.alloc("test", size_t(chunk) * m.n_head * 128 * 4));
      qa.push_back(al.alloc("test", size_t(chunk) * m.n_head * 128 * 4));
      at.push_back(al.alloc("test", size_t(chunk) * m.n_head * 128 * 4));
      kb.push_back(al.alloc("test", size_t(chunk) * m.n_kv * 128 * 4));
      vb.push_back(al.alloc("test", size_t(chunk) * m.n_kv * 128 * 4));
    }
  }
  ~Driver() {
    for (auto* list : {&qb, &kb, &vb, &qa, &at})
      for (Buffer& b : *list) al.free(b);
  }

  void forward(KvCache& cache, const Inputs& in, uint32_t n) {
    const uint32_t pos = cache.length(), nq = dims.n_head, nkv = dims.n_kv;
    for (uint32_t l = 0; l < dims.n_layer; ++l) {
      std::memcpy(qb[l].data(), &in.q[l][size_t(pos) * nq * 128], size_t(n) * nq * 128 * 4);
      std::memcpy(kb[l].data(), &in.k[l][size_t(pos) * nkv * 128], size_t(n) * nkv * 128 * 4);
      std::memcpy(vb[l].data(), &in.v[l][size_t(pos) * nkv * 128], size_t(n) * nkv * 128 * 4);
    }
    cache.begin_forward(pos, n);
    auto cmd = std::make_unique<Cmd>(dev);
    for (uint32_t l = 0; l < dims.n_layer; ++l) {
      cache.encode_layer(*cmd, l, pos, n, LayerIO{qb[l].get(), kb[l].get(), vb[l].get(), qa[l].get(), at[l].get()});
      if (cache.wants_sync(l)) {
        cmd->run();
        cmd.reset();
        cmd = std::make_unique<Cmd>(dev);
        cache.on_sync(l);
        cache.encode_resume(*cmd, l);
      }
    }
    cmd->run();
    cmd.reset();
    cache.end_forward(pos, n);
  }

  // Prefill in chunks up to `len` tokens.
  void fill(KvCache& cache, const Inputs& in, uint32_t len) {
    while (cache.length() < len) forward(cache, in, std::min(max_chunk, len - cache.length()));
  }
};

QuantProfile chosen() {
  QuantProfile p;
  p.kbits = p.vbits = 3;
  p.rotate = true;
  p.trigger = RKV_TRIG_L2;
  p.rho = 0.025;
  p.center = 1;
  return p;
}

// CPU attention for the query rows `rows` of layer 0 against positions
// [0, n_keys(row)): sealed positions below `sealed_before` come from the
// cache's lookup, later ones are the stored FP16 vectors. Returns the worst
// relative L2 error over every query head of every row.
double attention_error(const RescueKvCache& cache, const Inputs& in, const Driver& drv, uint32_t sealed_before,
                       uint32_t pos0, uint32_t n_rows, bool rotate) {
  const ModelDims& d = in.dims;
  const uint32_t G = d.group();
  const uint32_t n_max = pos0 + n_rows;
  double worst = 0;
  std::vector<float> K(size_t(n_max) * 128), V(size_t(n_max) * 128);
  for (uint32_t h = 0; h < d.n_kv; ++h) {
    for (uint32_t p = 0; p < n_max; ++p) {
      if (p < sealed_before) {
        cache.lookup(0, 0, h, p, &K[size_t(p) * 128]);
        cache.lookup(0, 1, h, p, &V[size_t(p) * 128]);
      } else {
        in.stored(0, 0, h, p, rotate, &K[size_t(p) * 128]);
        in.stored(0, 1, h, p, rotate, &V[size_t(p) * 128]);
      }
    }
    for (uint32_t r = 0; r < n_rows; ++r) {
      const float* q = drv.qa[0].as<float>() + (size_t(r) * d.n_head + h * G) * 128;
      std::vector<float> o(size_t(G) * 128), ob(size_t(G) * 128);
      ref::attention(q, static_cast<int>(G), K.data(), V.data(), static_cast<int>(pos0 + r + 1), 1.0f, o.data());
      for (uint32_t g = 0; g < G; ++g) {
        if (rotate) ref::unrotate(&o[g * 128], &ob[g * 128]);
        else std::memcpy(&ob[g * 128], &o[g * 128], 128 * 4);
        const float* got = drv.at[0].as<float>() + (size_t(r) * d.n_head + h * G + g) * 128;
        worst = std::max(worst, ref::rel_l2(got, &ob[g * 128], 128));
      }
    }
  }
  return worst;
}

}  // namespace

TEST(attn, decode_matches_reference) {
  Device dev;
  Allocator al(dev);
  struct Cfg {
    QuantProfile p;
    const char* name;
    std::vector<uint32_t> lengths;
  };
  std::vector<Cfg> cfgs;
  cfgs.push_back({chosen(), "K3/V3 rot l2 2.5% ctrK", {1, 31, 32, 33, 63, 64, 65, 97, 1000, 4095, 4096, 4097}});
  QuantProfile p = chosen();
  p.rotate = false;
  p.center = 0;
  cfgs.push_back({p, "K3/V3 norot l2 2.5%", {65, 4096}});
  p = chosen();
  p.kbits = 4;
  cfgs.push_back({p, "K4/V3 rot l2 2.5% ctrK", {65, 4096}});
  p = chosen();
  p.kbits = 8;
  p.vbits = 4;
  p.center = 0;
  cfgs.push_back({p, "K8/V4 rot l2 2.5%", {65, 4096}});
  p = chosen();
  p.klloyd = p.vlloyd = true;
  cfgs.push_back({p, "K3/V3 Lloyd-Max rot l2 2.5% ctrK", {4096}});
  p = chosen();
  p.trigger = RKV_TRIG_NONE;
  cfgs.push_back({p, "K3/V3 rot no-rescue ctrK", {4096}});
  p = chosen();
  p.trigger = RKV_TRIG_NORM;
  cfgs.push_back({p, "K3/V3 rot small-norm 2.5% ctrK", {4096}});
  p = chosen();
  p.rho = 0.10;
  cfgs.push_back({p, "K3/V3 rot l2 10% ctrK", {4096}});
  p = chosen();
  p.rho = 0.05;
  p.pool8 = true;
  cfgs.push_back({p, "K3/V3 rot l2 5% INT8 pool ctrK", {65, 1000, 4096}});

  const Inputs in(kDims, 4097, 61);
  double worst_all = 0;
  for (const Cfg& c : cfgs)
    for (uint32_t n : c.lengths) {
      RescueKvCache cache(dev, al, kDims, 4224, c.p, 512);
      Driver drv(dev, al, kDims, 512);
      drv.fill(cache, in, n - 1);
      const uint32_t sealed_before = cache.sealed();
      drv.forward(cache, in, 1);  // the decode step under test
      const double err = attention_error(cache, in, drv, sealed_before, n - 1, 1, c.p.rotate);
      const SealTotals tk = cache.totals(0), tv = cache.totals(1);
      ctx.metric(std::string(c.name) + ", N=" + std::to_string(n) + ": rel L2 vs CPU", err);
      worst_all = std::max(worst_all, err);
      CHECK_MSG(err < 1e-3, "%s N=%u: %.3g", c.name, n, err);
      CHECK(tk.overflow == 0 && tv.overflow == 0);
    }
  ctx.metric("worst rel L2 over all profiles and lengths", worst_all);
}

TEST(attn, decode_long) {
  // N = 65536, as in the phase 2 gate of the FP16 kernel.
  Device dev;
  Allocator al(dev);
  const uint32_t n = 65536;
  const Inputs in(kDims, n, 65);
  RescueKvCache cache(dev, al, kDims, n + 32, chosen(), 512);
  Driver drv(dev, al, kDims, 512);
  drv.fill(cache, in, n - 1);
  const uint32_t sealed_before = cache.sealed();
  drv.forward(cache, in, 1);
  const double err = attention_error(cache, in, drv, sealed_before, n - 1, 1, true);
  const SealTotals tk = cache.totals(0), tv = cache.totals(1);
  ctx.metric("N=65536: rel L2 vs CPU", err);
  ctx.metric("K rescued share", double(tk.rescued) / double(tk.sealed));
  ctx.metric("V rescued share", double(tv.rescued) / double(tv.sealed));
  CHECK(err < 1e-3);
  CHECK(tk.overflow == 0 && tv.overflow == 0);
}

TEST(attn, decode_group_sizes) {
  // rkv_attn_map serves 1, 2 or 4 query heads per KV head, rkv_attn_map_tok
  // 8 (and any group when forced). The default profile, against the CPU.
  Device dev;
  Allocator al(dev);
  QuantProfile p = chosen();
  p.rho = 0.05;
  p.pool8 = true;
  struct Case {
    uint32_t n_head;
    bool tok;
  };
  for (const Case c : {Case{8, false}, Case{16, false}, Case{64, false}, Case{32, true}}) {
    const ModelDims d{1, c.n_head, 8, 128};
    const Inputs in(d, 4097, 68);
    for (uint32_t n : {65u, 1000u, 4097u}) {
      RescueKvCache cache(dev, al, d, 4224, p, 512);
      cache.set_token_attention(c.tok);
      Driver drv(dev, al, d, 512);
      drv.fill(cache, in, n - 1);
      const uint32_t sealed_before = cache.sealed();
      drv.forward(cache, in, 1);
      const double err = attention_error(cache, in, drv, sealed_before, n - 1, 1, true);
      ctx.metric("G=" + std::to_string(d.group()) + (cache.block_attention() ? " block" : " per-token") +
                     " kernel, N=" + std::to_string(n) + ": rel L2 vs CPU",
                 err);
      CHECK_MSG(err < 1e-3, "G=%u N=%u: %.3g", d.group(), n, err);
      CHECK(cache.totals(0).overflow == 0 && cache.totals(1).overflow == 0);
    }
  }
}

TEST(attn, decode_partials) {
  // The number of partials changes the split, not the result.
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 4096, 62);
  for (uint32_t parts : {1u, 16u, 64u, 256u}) {
    RescueKvCache cache(dev, al, kDims, 4224, chosen(), 512, parts);
    Driver drv(dev, al, kDims, 512);
    drv.fill(cache, in, 4095);
    const uint32_t sealed_before = cache.sealed();
    drv.forward(cache, in, 1);
    const double err = attention_error(cache, in, drv, sealed_before, 4095, 1, true);
    ctx.metric("N=4096, P=" + std::to_string(parts) + ": rel L2 vs CPU", err);
    CHECK(err < 1e-3);
  }
}

TEST(attn, prefill_matches_reference) {
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 2100, 63);
  struct Case {
    uint32_t before, n;
  };
  // A first chunk (no sealed prefix), a chunk after sealed blocks with a hot
  // window to gather, and a short one.
  const Case cases[] = {{0, 300}, {1203, 512}, {1715, 77}};
  for (const QuantProfile& p : {chosen(),
                                [] {
                                  QuantProfile q = chosen();
                                  q.rotate = false;
                                  q.center = 0;
                                  return q;
                                }(),
                                [] {
                                  QuantProfile q = chosen();
                                  q.rho = 0.05;
                                  q.pool8 = true;
                                  return q;
                                }()}) {
    for (const Case& c : cases) {
      RescueKvCache cache(dev, al, kDims, 4224, p, 512);
      Driver drv(dev, al, kDims, 512);
      drv.fill(cache, in, c.before);
      const uint32_t sealed_before = cache.sealed();
      drv.forward(cache, in, c.n);
      const double err = attention_error(cache, in, drv, sealed_before, c.before, c.n, p.rotate);
      ctx.metric(p.name() + ": chunk of " + std::to_string(c.n) + " at " + std::to_string(c.before) + ", rel L2 vs CPU", err);
      CHECK(err < 3e-3);  // FP16 inputs to the matrix units, as fp16_attn_prefill
    }
  }
}

TEST(attn, restore_replays_exactly) {
  // Context, save, question A, restore, question B, restore, question A: the
  // second A must equal the first bit for bit, and a fresh cache running
  // context + A must too. The questions cross seal boundaries.
  Device dev;
  Allocator al(dev);
  const uint32_t ctx_len = 2000;
  const Inputs ia(kDims, ctx_len + 100, 66);
  const Inputs ib(kDims, ctx_len + 100, 67);  // questions read only positions >= ctx_len
  auto question = [&](KvCache& c, Driver& d, const Inputs& in) {
    std::vector<float> outs;
    auto grab = [&](uint32_t rows) {
      const float* a = d.at[0].as<float>();
      outs.insert(outs.end(), a, a + size_t(rows) * kDims.n_head * 128);
    };
    d.forward(c, in, 40);
    grab(40);
    for (int i = 0; i < 30; ++i) {
      d.forward(c, in, 1);
      grab(1);
    }
    return outs;
  };
  for (const char* kind : {"rescuekv", "fp16"}) {
    const bool dk = std::string(kind) == "rescuekv";
    std::unique_ptr<KvCache> c, fresh;
    if (dk) {
      c = std::make_unique<RescueKvCache>(dev, al, kDims, 4224, chosen(), 512);
      fresh = std::make_unique<RescueKvCache>(dev, al, kDims, 4224, chosen(), 512);
    } else {
      c = std::make_unique<Fp16Cache>(dev, al, kDims, 4224);
      fresh = std::make_unique<Fp16Cache>(dev, al, kDims, 4224);
    }
    Driver d(dev, al, kDims, 512);
    d.fill(*c, ia, ctx_len);
    const std::vector<uint8_t> s = c->save();
    const std::vector<float> a1 = question(*c, d, ia);
    c->restore(s);
    const std::vector<float> b = question(*c, d, ib);
    c->restore(s);
    const std::vector<float> a2 = question(*c, d, ia);
    d.fill(*fresh, ia, ctx_len);
    const std::vector<float> a3 = question(*fresh, d, ia);
    const bool same_again = a1.size() == a2.size() && std::memcmp(a1.data(), a2.data(), a1.size() * 4) == 0;
    const bool same_fresh = a1.size() == a3.size() && std::memcmp(a1.data(), a3.data(), a1.size() * 4) == 0;
    const bool b_differs = std::memcmp(a1.data(), b.data(), std::min(a1.size(), b.size()) * 4) != 0;
    ctx.metric(std::string(kind) + ": question A after restore is bit-identical (1 = yes)", same_again ? 1 : 0);
    ctx.metric(std::string(kind) + ": question A equals a fresh cache (1 = yes)", same_fresh ? 1 : 0);
    CHECK(same_again && same_fresh && b_differs);
    if (dk) {
      const RescueKvCache& dc = static_cast<const RescueKvCache&>(*c);
      CHECK(dc.totals(0).overflow == 0 && dc.totals(1).overflow == 0);
    }
  }
}

TEST(attn, full_rescue_matches_fp16) {
  Device dev;
  Allocator al(dev);
  QuantProfile p = chosen();
  p.rho = 1.0;  // every token in the pool: the 3-bit path is never read
  const Inputs in(kDims, 4097, 64);
  double worst_decode = 0;
  for (uint32_t n : {1u, 33u, 64u, 65u, 1000u, 4096u, 4097u}) {
    RescueKvCache dk(dev, al, kDims, 4224, p, 512);
    Fp16Cache fp(dev, al, kDims, 4224);
    Driver da(dev, al, kDims, 512), db(dev, al, kDims, 512);
    da.fill(dk, in, n - 1);
    db.fill(fp, in, n - 1);
    da.forward(dk, in, 1);
    db.forward(fp, in, 1);
    double err = 0;
    for (uint32_t qh = 0; qh < kDims.n_head; ++qh)
      err = std::max(err, ref::rel_l2(da.at[0].as<float>() + qh * 128, db.at[0].as<float>() + qh * 128, 128));
    const SealTotals t = dk.totals(0);
    ctx.metric("N=" + std::to_string(n) + ": decode rel L2, RescueKV (100% rescue) vs FP16 kernel", err);
    worst_decode = std::max(worst_decode, err);
    CHECK_MSG(err < 1e-3, "N=%u: %.3g", n, err);
    CHECK(t.rescued == t.sealed && t.overflow == 0);
  }
  // Prefill: a 512-token chunk after 1,203 tokens.
  RescueKvCache dk(dev, al, kDims, 4224, p, 512);
  Fp16Cache fp(dev, al, kDims, 4224);
  Driver da(dev, al, kDims, 512), db(dev, al, kDims, 512);
  da.fill(dk, in, 1203);
  db.fill(fp, in, 1203);
  da.forward(dk, in, 512);
  db.forward(fp, in, 512);
  double err = 0;
  for (uint32_t r = 0; r < 512 * kDims.n_head; ++r)
    err = std::max(err, ref::rel_l2(da.at[0].as<float>() + size_t(r) * 128, db.at[0].as<float>() + size_t(r) * 128, 128));
  ctx.metric("prefill chunk of 512 at 1203: rel L2, RescueKV (100% rescue) vs FP16 kernel", err);
  ctx.metric("worst decode rel L2 vs FP16", worst_decode);
  CHECK(err < 3e-3);
}
