// Fused attention (shaders/rescuekv_decode.metal, shaders/rescuekv_attn.metal).
// Gate: within 1e-3 of the CPU reference on the same cache; with 100% rescue,
// within 1e-3 of the FP16 kernel.
#include <algorithm>
#include <array>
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
#include "cache_driver.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::chosen;
using rkv::test::Driver;
using rkv::test::Inputs;
using rkv::test::Rng;

namespace {

// Qwen3-4B/8B attention shape: 32 query heads over 8 KV heads.
const ModelDims kDims{1, 32, 8, 128};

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

using Kernel = RescueKvCache::DecodeKernel;
const char* name_of(Kernel k) { return k == Kernel::Int8 ? "int8" : k == Kernel::Block ? "block" : "per-token"; }

// The default profile: 5% of INT8 pool rows.
QuantProfile int8_rows() {
  QuantProfile p = chosen();
  p.rho = 0.05;
  p.pool8 = true;
  return p;
}

// The decode step at position n - 1 with every kernel that can run it, against
// the CPU. on(kernel, error).
template <class On>
void decode_step(Device& dev, Allocator& al, const Inputs& in, const QuantProfile& p, uint32_t n, On on, uint32_t cap = 4224) {
  RescueKvCache cache(dev, al, in.dims, cap, p, 512);
  Driver drv(dev, al, in.dims, 512);
  drv.fill(cache, in, n - 1);
  const uint32_t sealed_before = cache.sealed();
  const std::vector<uint8_t> state = cache.save();
  for (Kernel k : {Kernel::Int8, Kernel::Block, Kernel::Token}) {
    cache.prefer_decode_kernel(k);
    if (cache.decode_kernel() != k) continue;
    cache.restore(state);
    drv.forward(cache, in, 1);
    on(k, attention_error(cache, in, drv, sealed_before, n - 1, 1, p.rotate));
  }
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
  cfgs.push_back({int8_rows(), "K3/V3 rot l2 5% INT8 pool ctrK", {1, 31, 32, 33, 63, 64, 65, 97, 1000, 4095, 4096, 4097}});
  cfgs.push_back({chosen(), "K3/V3 rot l2 2.5% ctrK", {64, 65, 97, 1000, 4096}});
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
  p = int8_rows();
  p.kbits = 4;
  p.vbits = 8;
  cfgs.push_back({p, "K4/V8 rot l2 5% INT8 pool ctrK", {65, 4096}});
  p = int8_rows();
  p.vbits = 2;
  cfgs.push_back({p, "K3/V2 rot l2 5% INT8 pool ctrK", {65, 4096}});
  p = chosen();
  p.kbits = 2;
  p.vbits = 4;
  cfgs.push_back({p, "K2/V4 rot l2 2.5% ctrK", {65, 4096}});
  p = chosen();
  p.kbits = p.vbits = 2;
  p.klloyd = p.vlloyd = true;
  cfgs.push_back({p, "K2/V2 Lloyd-Max rot l2 2.5% ctrK", {4096}});
  p = int8_rows();
  p.kbits = p.vbits = 8;
  cfgs.push_back({p, "K8/V8 rot l2 5% INT8 pool ctrK", {65, 4096}});
  p = chosen();
  p.klloyd = p.vlloyd = true;
  cfgs.push_back({p, "K3/V3 Lloyd-Max rot l2 2.5% ctrK", {4096}});
  p.kbits = p.vbits = 4;
  cfgs.push_back({p, "K4/V4 Lloyd-Max rot l2 2.5% ctrK", {4096}});
  p = chosen();
  p.trigger = RKV_TRIG_NONE;
  cfgs.push_back({p, "K3/V3 rot no-rescue ctrK", {65, 4096}});
  p = chosen();
  p.trigger = RKV_TRIG_NORM;
  cfgs.push_back({p, "K3/V3 rot small-norm 2.5% ctrK", {4096}});
  p = chosen();
  p.rho = 0.10;
  cfgs.push_back({p, "K3/V3 rot l2 10% ctrK", {4096}});
  p = int8_rows();
  p.rho = 0.40;  // more rescued rows per tile than are requested ahead
  cfgs.push_back({p, "K3/V3 rot l2 40% INT8 pool ctrK", {1000, 4096}});
  p = int8_rows();
  p.rho = 0.01;
  p.kbits = 4;
  p.vbits = 2;
  p.kmore = p.vmore = 2;
  p.spare = 0.7;
  p.key_weight = 1.4;
  cfgs.push_back({p, "K4/V2 rot l2 1% INT8 pool ctrK, two further bits", {65, 1000, 3000, 4097}});
  p.vunbiased = true;
  cfgs.push_back({p, "K4/V2 rot l2 1% INT8 pool ctrK, unbiased Values, two further bits", {3000}});
  p.vunbiased = false;
  p.pool8 = false;
  p.kbits = p.vbits = 3;
  p.kmore = 4;
  p.vmore = 1;
  p.key_weight = 14;
  cfgs.push_back({p, "K3/V3 rot l2 1% ctrK, +4/+1 bits", {1000, 3000, 4097}});
  p.kmore = 0;
  p.vmore = 3;
  cfgs.push_back({p, "K3/V3 rot l2 1% ctrK, +0/+3 bits", {3000}});

  const Inputs in(kDims, 4097, 61);
  double worst[3] = {};
  for (const Cfg& c : cfgs)
    for (uint32_t n : c.lengths)
      decode_step(dev, al, in, c.p, n, [&](Kernel k, double err) {
        if (k == Kernel::Int8) ctx.metric(std::string(c.name) + ", N=" + std::to_string(n) + ": rel L2 vs CPU", err);
        worst[int(k)] = std::max(worst[int(k)], err);
        CHECK_MSG(err < 1e-3, "%s, %s kernel, N=%u: %.3g", c.name, name_of(k), n, err);
      });
  for (Kernel k : {Kernel::Int8, Kernel::Block, Kernel::Token})
    ctx.metric(std::string("worst rel L2 over all profiles and lengths, ") + name_of(k) + " kernel", worst[int(k)]);
}

TEST(attn, decode_extreme_inputs) {
  // What the integer kernel could lose: queries, Keys and Values that are zero,
  // tiny, huge, or have one element far above the rest.
  Device dev;
  Allocator al(dev);
  const uint32_t n = 1200;
  Inputs in(kDims, n, 76);
  auto row = [](std::vector<float>& x, size_t i) { return &x[i * 128]; };
  const size_t q0 = size_t(n - 1) * kDims.n_head;
  std::fill_n(row(in.q[0], q0 + 1), 128, 0.0f);
  for (int e = 0; e < 128; ++e) row(in.q[0], q0 + 2)[e] *= 1e-6f;
  row(in.q[0], q0 + 3)[40] = 30.0f;  // softmax on one token
  for (int e = 0; e < 128; ++e) row(in.q[0], q0 + 4)[e] = e == 9 ? 5.0f : 1e-4f * float(e % 7);
  for (uint32_t t = 0; t < n; ++t) {
    float *k = row(in.k[0], size_t(t) * kDims.n_kv + 5), *v = row(in.v[0], size_t(t) * kDims.n_kv + 5);
    const float s = t % 11 == 0 ? 0.0f : t % 13 == 0 ? 1e-4f : t % 97 == 0 ? 300.0f : 1.0f;
    for (int e = 0; e < 128; ++e) {
      k[e] *= t % 3 == 0 ? s : 1.0f;
      v[e] *= t % 3 != 0 ? s : 1.0f;
    }
    if (t % 17 == 0) v[31] = 20000.0f;
  }
  double worst[3] = {};
  for (const QuantProfile& p : {int8_rows(), chosen()})
    for (uint32_t len : {200u, n})
      decode_step(dev, al, in, p, len, [&](Kernel k, double err) {
        worst[int(k)] = std::max(worst[int(k)], err);
        CHECK_MSG(err < 1e-3, "%s, %s kernel, N=%u: %.3g", p.name().c_str(), name_of(k), len, err);
      });
  for (Kernel k : {Kernel::Int8, Kernel::Block, Kernel::Token})
    ctx.metric(std::string("worst rel L2 vs CPU, ") + name_of(k) + " kernel", worst[int(k)]);
}

TEST(attn, output_is_repeatable) {
  // A race in threadgroup memory, or between overlapping launches, would show
  // up here as an output that is not bit for bit the same every time.
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 4200, 67);
  Driver drv(dev, al, kDims, 512);
  for (const bool fp16 : {true, false})
    for (Kernel kernel : {Kernel::Int8, Kernel::Block, Kernel::Token})
      for (uint32_t n : {1u, 100u, 300u}) {
        if ((fp16 || n > 1) && kernel != Kernel::Int8) continue;  // these differ in decode only
        std::unique_ptr<KvCache> cache;
        if (fp16) {
          cache = std::make_unique<Fp16Cache>(dev, al, kDims, 4224);
        } else {
          auto c = std::make_unique<RescueKvCache>(dev, al, kDims, 4224, int8_rows(), 512);
          c->prefer_decode_kernel(kernel);
          cache = std::move(c);
        }
        drv.fill(*cache, in, 3900);
        const std::vector<uint8_t> state = cache->save();
        std::vector<uint8_t> first(size_t(n) * kDims.n_head * 512);
        int differing = 0;
        for (int r = 0; r < 20; ++r) {
          cache->restore(state);
          drv.forward(*cache, in, n);
          const void* out = drv.at[0].data();
          if (r == 0) std::memcpy(first.data(), out, first.size());
          else differing += std::memcmp(first.data(), out, first.size()) != 0;
        }
        CHECK_MSG(differing == 0, "%s, %s kernel, %u tokens: %d of 20 outputs differ", fp16 ? "FP16" : "RescueKV",
                  name_of(kernel), n, differing);
      }
}

TEST(attn, decode_long) {
  // N = 65536, as in the phase 2 gate of the FP16 kernel.
  Device dev;
  Allocator al(dev);
  const uint32_t n = 65536;
  const Inputs in(kDims, n, 65);
  RescueKvCache cache(dev, al, kDims, n + 32, int8_rows(), 512);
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
  // 1 to 8 query heads per KV head with every kernel that serves them.
  Device dev;
  Allocator al(dev);
  for (uint32_t G : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
    const ModelDims d{1, 4 * G, 4, 128};
    const Inputs in(d, 2049, 68);
    double worst[3] = {};
    bool ran[3] = {};
    for (const QuantProfile& p : {int8_rows(), chosen()})
      for (uint32_t n : {65u, 1000u, 2049u})
        decode_step(dev, al, in, p, n, [&](Kernel k, double err) {
          ran[int(k)] = true;
          worst[int(k)] = std::max(worst[int(k)], err);
          CHECK_MSG(err < 1e-3, "%s, G=%u, %s kernel, N=%u: %.3g", p.name().c_str(), G, name_of(k), n, err);
        }, 2112);
    CHECK(ran[int(Kernel::Token)] && ran[int(Kernel::Block)] == (G == 1 || G == 2 || G == 4) && ran[int(Kernel::Int8)] == decode_int8_layout(dev));
    for (Kernel k : {Kernel::Int8, Kernel::Block, Kernel::Token})
      if (ran[int(k)]) ctx.metric("G=" + std::to_string(G) + ", " + name_of(k) + " kernel: worst rel L2 vs CPU", worst[int(k)]);
  }
}

TEST(attn, decode_partials) {
  // The number of partitions changes the split, not the result. The integer
  // kernel takes at most RKV_INT8_PART tokens in one, whatever is asked for.
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 4096, 62);
  for (Kernel k : {Kernel::Int8, Kernel::Block})
    for (uint32_t parts : {0u, 1u, 16u, 64u, 256u}) {
      RescueKvCache cache(dev, al, kDims, 4224, int8_rows(), 512, {}, parts);
      cache.prefer_decode_kernel(k);
      Driver drv(dev, al, kDims, 512);
      drv.fill(cache, in, 4095);
      const uint32_t sealed_before = cache.sealed();
      drv.forward(cache, in, 1);
      const double err = attention_error(cache, in, drv, sealed_before, 4095, 1, true);
      ctx.metric(std::string(name_of(k)) + " kernel, N=4096, " + (parts != 0 ? std::to_string(parts) : "usual") + " partitions: rel L2 vs CPU", err);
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
  // window to gather, and one below kUnpackTokens.
  const Case cases[] = {{0, 300}, {1203, 512}, {1715, 77}};
  for (const QuantProfile& p : {chosen(),
                                [] {
                                  QuantProfile q = chosen();
                                  q.rotate = false;
                                  q.center = 0;
                                  return q;
                                }(),
                                int8_rows(),
                                [] {
                                  QuantProfile q = int8_rows();
                                  q.kbits = 4;
                                  q.vbits = 2;
                                  q.kmore = q.vmore = 2;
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

TEST(attn, prefill_formats) {
  // Every storage format and head grouping, for a chunk whose tiles are
  // rebuilt from codes (255 tokens) and one whose KV heads are unpacked first
  // (256), against the CPU. The unpacked rows must be those of lookup().
  Device dev;
  Allocator al(dev);
  struct Cfg {
    QuantProfile p;
    uint32_t group;
  };
  std::vector<Cfg> cfgs;
  for (uint32_t g : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) cfgs.push_back({int8_rows(), g});
  const struct {
    int kbits, vbits;
    bool klloyd, vlloyd, rotate;
    uint32_t center, trigger;
  } formats[] = {{4, 3, false, false, true, 1, RKV_TRIG_L2},  {3, 4, false, false, true, 0, RKV_TRIG_L2},
                 {8, 4, false, false, true, 1, RKV_TRIG_L2},  {4, 8, false, false, false, 0, RKV_TRIG_L2},
                 {3, 4, true, true, true, 1, RKV_TRIG_L2},    {4, 3, true, true, true, 0, RKV_TRIG_L2},
                 {2, 4, false, false, true, 1, RKV_TRIG_L2},  {4, 2, true, true, true, 1, RKV_TRIG_L2},
                 {3, 3, false, false, true, 1, RKV_TRIG_NONE}};
  for (const auto& f : formats) {
    QuantProfile p = chosen();
    p.kbits = f.kbits, p.vbits = f.vbits, p.klloyd = f.klloyd, p.vlloyd = f.vlloyd;
    p.rotate = f.rotate, p.center = f.center, p.trigger = f.trigger;
    cfgs.push_back({p, 4});
  }
  for (const auto& [kbits, vbits, kmore, vmore] : {std::array{4, 2, 2, 2}, std::array{3, 3, 4, 1}, std::array{2, 4, 0, 3}}) {
    QuantProfile p = int8_rows();
    p.kbits = kbits, p.vbits = vbits, p.kmore = uint32_t(kmore), p.vmore = uint32_t(vmore);
    p.spare = 0.2;
    cfgs.push_back({p, 4});
  }
  const uint32_t before = 403;
  double worst = 0, worst_row = 0;
  for (const Cfg& c : cfgs) {
    const ModelDims d{1, 4 * c.group, 4, 128};
    const Inputs in(d, before + kUnpackTokens, 69);
    for (uint32_t n : {kUnpackTokens - 1, kUnpackTokens}) {
      RescueKvCache cache(dev, al, d, 1024, c.p, 512);
      Driver drv(dev, al, d, 512);
      drv.fill(cache, in, before);
      const uint32_t sealed = cache.sealed();
      drv.forward(cache, in, n);
      const double err = attention_error(cache, in, drv, sealed, before, n, c.p.rotate);
      worst = std::max(worst, err);
      CHECK_MSG(err < 3e-3, "%s G=%u, %u tokens: %.3g", c.p.name().c_str(), c.group, n, err);
      if (n < kUnpackTokens) continue;
      const uint32_t stride = (before + n + RKV_BLOCK - 1) / RKV_BLOCK * RKV_BLOCK;
      const uint16_t* w = drv.spare.as<uint16_t>();  // [KV head][K, V][stride][128]
      for (uint32_t h = 0; h < d.n_kv; ++h)
        for (int s = 0; s < 2; ++s)
          for (uint32_t p = 0; p < before + n; ++p) {
            float want[128], got[128];
            if (p < sealed) cache.lookup(0, s, h, p, want);
            else in.stored(0, s, h, p, c.p.rotate, want);
            const uint16_t* row = w + ((size_t(h) * 2 + size_t(s)) * stride + p) * 128;
            for (int e = 0; e < 128; ++e) {
              got[e] = ref::from_half_bits(row[e]);
              want[e] = ref::round_to_half(want[e]);
            }
            worst_row = std::max(worst_row, ref::rel_l2(got, want, 128));
          }
    }
  }
  ctx.metric("worst rel L2 vs CPU over formats, groupings and both paths", worst);
  ctx.metric("worst rel L2 of an unpacked row vs lookup()", worst_row);
  CHECK(worst_row < 1e-4);
}

TEST(attn, other_tensor_layout) {
  // The paths for GPUs whose cooperative tensors are laid out differently.
  Device dev;
  Allocator al(dev);
  force_tensor_layout(0);
  for (uint32_t G : {4u, 5u}) {
    const ModelDims d{1, 4 * G, 4, 128};
    const Inputs in(d, 700, 70);
    for (uint32_t n : {1u, 77u, 256u}) {
      RescueKvCache cache(dev, al, d, 1024, int8_rows(), 512);
      CHECK(cache.decode_kernel() == (G == 4 ? Kernel::Block : Kernel::Token));
      Driver drv(dev, al, d, 512);
      drv.fill(cache, in, 403);
      const uint32_t sealed = cache.sealed();
      drv.forward(cache, in, n);
      const double err = attention_error(cache, in, drv, sealed, 403, n, true);
      ctx.metric("another layout, G=" + std::to_string(G) + ", chunk of " + std::to_string(n) + ": rel L2 vs CPU", err);
      CHECK(err < (n == 1 ? 1e-3 : 3e-3));
    }
  }
  force_tensor_layout(-1);
  ctx.metric("this GPU has the measured layout for prefill (1 = yes)", prefill_fast_layout(dev));
  ctx.metric("and for integer decode (1 = yes)", decode_int8_layout(dev));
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

// Balanced Keys and queries give the scores of the plain ones, in every cache
// that has them.
TEST(attn, balanced_keys_match_fp16) {
  Device dev;
  Allocator al(dev);
  QuantProfile p = chosen(), none = p;
  p.balanced = none.balanced = true;
  p.rho = 1.0;  // as in full_rescue_matches_fp16
  none.kbits = none.vbits = 16;
  Rng rng(77);
  // Mild ones: they undo nothing in random Keys and queries, so they make the
  // rounding of FP16 weigh more, which this test must not measure.
  KeyFacts facts;
  facts.balance.resize(size_t(kDims.n_kv) * 128);
  for (float& x : facts.balance) x = static_cast<float>(std::exp(0.3 * rng.gauss()));
  const Inputs in(kDims, 1300, 64);
  double worst[2] = {};
  for (uint32_t n : {1u, 33u, 300u, 1300u})  // the last token, then the last up to 300
    for (uint32_t last : {1u, std::min(n, 300u)}) {
      RescueKvCache dk(dev, al, kDims, 2048, p, 512, facts);
      FakeQuantCache fq(dev, al, kDims, 2048, none, facts);
      Fp16Cache fp(dev, al, kDims, 2048);
      KvCache* caches[] = {&fp, &dk, &fq};
      std::vector<std::vector<float>> out;
      for (KvCache* c : caches) {
        Driver drv(dev, al, kDims, 512);
        drv.fill(*c, in, n - last);
        drv.forward(*c, in, last);
        out.emplace_back(drv.at[0].as<float>(), drv.at[0].as<float>() + size_t(last) * kDims.n_head * 128);
      }
      for (size_t c = 0; c < 2; ++c)
        for (size_t r = 0; r < out[0].size(); r += 128) worst[c] = std::max(worst[c], ref::rel_l2(&out[c + 1][r], &out[0][r], 128));
    }
  ctx.metric("rel L2 to the FP16 cache, RescueKV with 100% rescue", worst[0]);
  ctx.metric("rel L2 to the FP16 cache, FP16 rows with balanced Keys", worst[1]);
  CHECK(worst[0] < 1e-3);
  CHECK(worst[1] < 1e-3);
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
