// The sampler, the attention plans, the cache geometry and the rescue policy:
// everything about a generation that is decided on the CPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../src/cache_config.h"
#include "../src/error.h"
#include "../src/options.h"
#include "../src/ref/cache_ref.h"
#include "../src/sampler.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::Rng;

namespace {

template <class Fn>
bool throws(Fn fn) {
  try {
    fn();
  } catch (const Error&) {
    return true;
  }
  return false;
}

}  // namespace

// The review's finding 8: a NaN must not turn into a token.
TEST(sampler, broken_logits_are_an_error) {
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  for (size_t at = 0; at < 4; ++at) {
    std::vector<float> x = {1, 9, 3, 2};
    CHECK(Sampler::argmax(x.data(), 4) == 1);
    x[at] = nan;
    CHECK_MSG(throws([&] { Sampler::argmax(x.data(), 4); }), "argmax accepted a NaN at %zu", at);
    for (float temp : {0.0f, 1.0f}) {
      SamplerConfig c;
      c.temperature = temp;
      CHECK_MSG(throws([&] { Sampler(c).sample(x.data(), 4); }), "sample accepted a NaN at %zu", at);
    }
    x[at] = inf;
    CHECK(throws([&] { Sampler::argmax(x.data(), 4); }));
  }
  const std::vector<float> none(4, -inf), some = {-inf, 2, -inf, 1};
  CHECK(throws([&] { Sampler::argmax(none.data(), 4); }));
  CHECK(Sampler::argmax(some.data(), 4) == 1);  // a masked token is fine
  CHECK(throws([&] { Sampler::argmax(some.data(), 0); }));
}

TEST(sampler, sampling_follows_the_distribution) {
  const std::vector<float> x = {0, 1, 2, 3, -5};
  double z = 0;
  for (float v : x) z += std::exp(double(v));
  auto freq = [&](SamplerConfig c) {
    Sampler s(c);
    std::vector<double> f(x.size());
    for (int i = 0; i < 200000; ++i) f[size_t(s.sample(x.data(), x.size()))] += 1.0 / 200000;
    return f;
  };
  SamplerConfig c;
  c.temperature = 1;
  const std::vector<double> f = freq(c);
  double worst = 0;
  for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::fabs(f[i] - std::exp(double(x[i])) / z));
  ctx.metric("largest gap to the softmax", worst);
  CHECK(worst < 0.005);
  c.top_k = 2;
  const std::vector<double> k2 = freq(c);
  CHECK(k2[0] == 0 && k2[1] == 0 && k2[4] == 0 && std::fabs(k2[3] - 1 / (1 + std::exp(-1.0))) < 0.005);
  c.top_k = 0;
  c.top_p = 0.5f;
  CHECK(freq(c)[3] > 0.999999);
  SamplerConfig cold;
  cold.temperature = 1e-40f;  // dividing by it overflows
  CHECK(Sampler(cold).sample(x.data(), x.size()) == 3);
}

// Sorting only the candidates that are needed draws the same tokens as sorting
// all of them.
TEST(sampler, bands_match_a_full_sort) {
  const float inf = std::numeric_limits<float>::infinity();
  const auto full_sort = [](const std::vector<float>& x, const SamplerConfig& c, double u) {
    std::vector<std::pair<double, int>> v;
    for (size_t i = 0; i < x.size(); ++i) v.push_back({-double(x[i] / c.temperature), int(i)});
    std::sort(v.begin(), v.end());
    if (c.top_k > 0 && size_t(c.top_k) < v.size()) v.resize(size_t(c.top_k));
    double total = 0, sum = 0;
    for (const auto& [x, id] : v) total += std::exp(v[0].first - x);
    if (c.top_p < 1) {
      size_t k = 0;
      while (k == 0 || (k < v.size() && sum < c.top_p * total)) sum += std::exp(v[0].first - v[k++].first);
      v.resize(k);
      total = sum;
    }
    double r = u * total;
    for (const auto& [x, id] : v)
      if ((r -= std::exp(v[0].first - x)) <= 0) return id;
    return v.back().second;
  };
  Rng rng(12);
  std::vector<float> x(3000);
  for (float& v : x) v = static_cast<float>(4 * rng.gauss());
  std::vector<float> ties = x, masked = x;
  for (float& v : ties) v = std::round(v * 2) / 2;
  for (size_t i = 0; i < masked.size(); i += 3) masked[i] = -inf;
  long drawn = 0, wrong = 0, impossible = 0;
  for (const std::vector<float>* l : {&x, &ties, &masked})
    for (float temp : {0.1f, 0.7f, 1.0f, 3.0f, 50.0f})
      for (int top_k : {0, 1, 40, 2999, 3000, 9000})
        for (float top_p : {1.0f, 0.95f, 0.5f, 0.001f, 0.0f}) {
          SamplerConfig c;
          c.temperature = temp, c.top_k = top_k, c.top_p = top_p, c.seed = uint64_t(drawn) + 1;
          Sampler s(c);
          uint64_t state = c.seed;
          for (int i = 0; i < 8; ++i, ++drawn) {
            uint64_t z = (state += 0x9e3779b97f4a7c15ull);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            const int32_t id = s.sample(l->data(), l->size());
            wrong += id != full_sort(*l, c, double((z ^ (z >> 31)) >> 11) * 0x1.0p-53);
            impossible += (*l)[size_t(id)] == -inf;
          }
        }
  ctx.metric("tokens drawn", double(drawn));
  ctx.metric("other than with a full sort", double(wrong));
  CHECK(wrong == 0);
  CHECK(impossible == 0);

  std::vector<float> vocab(151936);  // Qwen3's
  for (float& v : vocab) v = static_cast<float>(3 * rng.gauss());
  SamplerConfig c;
  c.temperature = 0.8f;
  Sampler s(c);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 20; ++i) s.sample(vocab.data(), vocab.size());
  ctx.metric("ms per token, 151,936 logits, no top_k", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3 / 20);
}

// Partials cover the tokens exactly, on block boundaries.
TEST(policy, attention_plans) {
  long bad = 0;
  for (uint32_t n = 0; n < 5000; n += 7)
    for (uint32_t target : {0u, 1u, 7u, 64u, 5000u}) {
      const PartPlan p = plan_parts(n, target);
      bad += p.part_tokens % RKV_BLOCK != 0 || p.n_parts > std::max(1u, target);
      bad += n > 0 && ((p.n_parts - 1) * p.part_tokens >= n || p.n_parts * p.part_tokens < n);
    }
  // The integer decode kernel: any sealed length, and a buffer for the partials
  // that holds those of every length up to the capacity.
  for (uint32_t target : {0u, 1u, 16u, 256u}) {
    uint32_t most = 0;
    for (uint32_t n = 0; n <= kMaxCapacity; n += n < 300000 ? RKV_BLOCK : 4096 + RKV_BLOCK) {
      const PartPlan p = plan_int8(n, target), f = plan_parts(n, target != 0 ? target : kFloatParts);
      bad += p.part_tokens % RKV_BLOCK != 0 || p.part_tokens == 0 || p.part_tokens > RKV_INT8_PART;
      bad += n == 0 ? p.n_parts != 0 : (p.n_parts - 1) * p.part_tokens >= n || p.n_parts * p.part_tokens < n;
      bad += target != 0 && p.n_parts > target && p.part_tokens < RKV_INT8_PART;
      most = std::max({most, p.n_parts, f.n_parts});
      bad += most + RKV_HOT_PARTS > most_decode_parts(n, target);
    }
  }
  size_t need = 0;
  for (uint32_t kv : {1u, 2u, 4u, 8u, 16u})
    for (uint32_t g : {1u, 2u, 3u, 4u, 5u, 7u, 8u}) {
      const ModelDims d{1, kv * g, kv, 128};
      for (uint32_t n : {2u, 5u, 32u, 77u, 128u, 512u, 2048u})
        for (uint32_t end : {n, 600u + n, 33000u})
          for (uint32_t sg : {uint32_t(RKV_PF_SG), uint32_t(RKV_PF_SG_CODES)})
            for (uint32_t heads = kv; heads > 0; heads /= 2)  // KV heads of the launch
              for (size_t bytes : {size_t(0), size_t(100000), prefill_part_bytes(d)}) {
                const PrefillPlan p = plan_prefill(n, end, heads, g, sg, bytes);
                bad += p.part_keys % RKV_PF_NK != 0 || (p.n_parts - 1) * p.part_keys >= end || p.n_parts * p.part_keys < end;
                bad += p.tg_x * sg * (RKV_PF_MQ / g) < n;
                need = size_t(n) * heads * g * p.n_parts * RKV_PART * sizeof(float);
                bad += p.n_parts > kPrefillParts || (p.n_parts > 1 && need > bytes);  // the buffer holds the partials
              }
    }
  CHECK(bad == 0);
  for (uint32_t g : {0u, 17u, 32u}) CHECK(!prefill_group_ok(g) && throws([&] { plan_prefill(4, 4, 1, g, RKV_PF_SG, 0); }));
}

TEST(policy, cache_geometry) {
  const ModelDims d{36, 32, 8, 128};
  QuantProfile p;
  p.pool8 = true;
  p.rho = 0.05;
  p.center = 1;
  const RescueLayout l = rescue_layout(d, 32768, p, 512);
  CHECK(l.cap == 32768 && l.T == 32736 && l.slots == 13095);
  // Bytes of the documented 32K cache (RESULTS.md): 4.47 times below FP16.
  const double fp16 = 2.0 * 36 * 8 * 32768 * 128 * 2;
  ctx.metric("RescueKV cache at 32K, MB", double(l.cache_bytes()) / 1e6);
  ctx.metric("FP16 cache at 32K, MB", fp16 / 1e6);
  CHECK(std::fabs(fp16 / double(l.cache_bytes()) - 4.47) < 0.01);
  CHECK(fp16_cache_bytes(d, 32768) >= uint64_t(fp16));

  // Everything stays inside 32-bit positions and 64-bit sizes at the limit.
  CHECK(rescue_layout(d, kMaxCapacity, p, 512).cap == kMaxCapacity);
  for (uint32_t cap : {0u, kMaxCapacity + 1, UINT32_MAX}) {
    CHECK(throws([&] { rescue_layout(d, cap, p, 512); }));
    CHECK(throws([&] { fp16_cache_bytes(d, cap); }));
  }
  CHECK(rescue_layout(d, 1, p, 512).cap == 32 && rescue_layout(d, 1, p, 512).T == 0);
  for (const ModelDims bad : {ModelDims{0, 1, 1, 128}, ModelDims{1, 0, 1, 128}, ModelDims{1, 1, 0, 128}, ModelDims{1, 3, 2, 128}, ModelDims{1, 1, 1, 64}})
    CHECK(throws([&] { rescue_layout(bad, 64, p, 512); }));
  CHECK(rescue_layout({1, 40, 8, 128}, 64, p, 512).cap == 64);  // 5 query heads per KV head, as Qwen3-14B
  CHECK(throws([&] { rescue_layout({1, 34, 2, 128}, 64, p, 512); }));
  for (int bits : {0, 1, 5, 16}) {
    QuantProfile q = p;
    q.kbits = bits;
    CHECK(throws([&] { rescue_layout(d, 64, q, 512); }));
  }
}

TEST(policy, further_bits) {
  const ModelDims d{36, 32, 8, 128};
  QuantProfile p = Options::default_profile();
  const RescueLayout plain = rescue_layout(d, 32768, p, 512);
  CHECK(plain.cells == 0 && plain.errors == 0 && plain.errs == 0 && plain.codes_layer == plain.kcodes_layer + plain.vcodes_layer);
  p.kbits = 4;
  p.vbits = 2;
  p.kmore = p.vmore = 2;
  p.spare = 0.75;
  p.key_weight = 1.5;
  const RescueLayout l = rescue_layout(d, 32768, p, 512);
  const uint32_t blocks = l.T / RKV_BLOCK;
  CHECK(l.codes_layer == size_t(8 * blocks) * (6 * 512) + size_t(6 * blocks) * 512);  // 0.75 planes for 8 heads
  CHECK(l.cells == size_t(36) * 8 * blocks * 4 * 4 && l.errors == size_t(36) * 2 * 8 * blocks * 4);
  // A longer code is worth more to the Keys, and every further bit less than the last one.
  const PlaneShape s = plane_shape(p, d, l.T);
  CHECK(s.gain[0][0] > s.gain[1][0] && s.gain[0][0] > 2 * s.gain[0][1] && s.gain[1][0] > 2 * s.gain[1][1] && s.gain[0][2] == 0);
  const RkvSteps t = plane_steps(p);
  CHECK(t.k[0] == 1 && t.v[0] == 1);
  for (int j = 1; j <= 2; ++j) CHECK(std::fabs(t.k[j] * float(1 << j) - 1) < 0.1f && std::fabs(t.v[j] * float(1 << j) - 1) < 0.2f);
  // With the unbiased scale a longer Value is not longer than the short one,
  // with the least-squares scale it is, by what the short one had lost.
  QuantProfile u = p;
  u.vunbiased = true;
  const RkvSteps tu = plane_steps(u);
  CHECK(tu.k[1] == t.k[1] && tu.v[1] < t.v[1] && plane_shape(u, d, l.T).gain[1][0] > s.gain[1][0]);
  auto refused = [&](auto change) {
    QuantProfile q = p;
    change(q);
    return throws([&] { rescue_layout(d, 64, q, 512); });
  };
  CHECK(!refused([](QuantProfile&) {}));
  CHECK(refused([](QuantProfile& q) { q.klloyd = true; }) && refused([](QuantProfile& q) { q.kbits = 8; }));
  CHECK(refused([](QuantProfile& q) { q.kmore = 4; }) && refused([](QuantProfile& q) { q.vmore = 5; }));
  CHECK(refused([](QuantProfile& q) { q.spare = -0.1; }) && refused([](QuantProfile& q) { q.spare = NAN; }));
  CHECK(refused([](QuantProfile& q) { q.key_weight = 0; }) && refused([](QuantProfile& q) { q.key_weight = INFINITY; }));
  CHECK(refused([](QuantProfile& q) { q.fade = -1; }) && refused([](QuantProfile& q) { q.fade = NAN; }));
}

// Two profiles that store anything differently have different keys.
TEST(policy, profile_keys_differ) {
  std::vector<std::string> keys;
  auto add = [&](auto change) {
    QuantProfile p;
    change(p);
    keys.push_back(p.key());
  };
  add([](QuantProfile&) {});
  add([](QuantProfile& p) { p.kbits = 4; });
  add([](QuantProfile& p) { p.vbits = 4; });
  add([](QuantProfile& p) { p.klloyd = true; });
  add([](QuantProfile& p) { p.vlloyd = true; });
  add([](QuantProfile& p) { p.rotate = false; });
  add([](QuantProfile& p) { p.trigger = RKV_TRIG_NORM; });
  add([](QuantProfile& p) { p.rho = 0.0250000001; });
  add([](QuantProfile& p) { p.center = 1; });
  add([](QuantProfile& p) { p.pool8 = true; });
  add([](QuantProfile& p) { p.vunbiased = true; });
  add([](QuantProfile& p) { p.balanced = true; });
  add([](QuantProfile& p) { p.kmore = 1; });
  add([](QuantProfile& p) { p.vmore = 1; });
  std::sort(keys.begin(), keys.end());
  CHECK(std::unique(keys.begin(), keys.end()) == keys.end());
}

// ---- Vectors with a NaN or an infinity (the review's finding 9) ---------------------------------

TEST(ref, nonfinite_vectors_cannot_hide) {
  using namespace rkv::ref;
  Rng rng(9);
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  for (float bad : {nan, inf, -inf})
    for (int bits : {3, 4, 8})
      for (Scale s : {Scale::Unbiased, Scale::LeastSquares}) {
        float x[kD], back[kD];
        for (float& v : x) v = static_cast<float>(rng.gauss());
        x[rng.u32() % kD] = bad;
        Quantized q;
        quantize(x, bits, Levels::Uniform, s, q);
        dequantize(q.codes, q.scale, bits, Levels::Uniform, back);
        CHECK(std::isinf(q.err) && q.err > 0);
        CHECK(std::isnan(back[0]) && std::isnan(back[kD - 1]));  // never a plausible vector
      }

  // Sealed: rescued whatever the trigger, counted, and out of the histogram.
  for (Trigger trig : {Trigger::None, Trigger::L2, Trigger::SmallNorm, Trigger::Random})
    for (bool pool8 : {false, true})
      for (uint32_t slots : {64u, 0u}) {
        StreamCache c;
        c.init(1, 64, {3, Levels::Uniform}, slots, pool8);
        std::vector<uint16_t> src(size_t(kBlock) * kD);
        std::vector<float> norms(kBlock);
        for (uint16_t& v : src) v = to_half_bits(static_cast<float>(rng.gauss()));
        src[5 * kD + 3] = 0x7E00;   // NaN in token 5
        src[9 * kD + 77] = 0xFC00;  // -infinity in token 9
        for (int t = 0; t < kBlock; ++t) {
          float n = 0;
          for (int e = 0; e < kD; ++e) n += from_half_bits(src[size_t(t * kD + e)]) * from_half_bits(src[size_t(t * kD + e)]);
          norms[size_t(t)] = std::sqrt(n);
        }
        SealParams p;
        p.trigger = trig;
        p.tau = {trig == Trigger::SmallNorm ? 0.0f : INFINITY, -8.0f, 2.0f, 0};  // the triggers rescue nothing
        p.layer = 3;
        seal(c, 1, 1, src.data(), norms.data(), p);
        CHECK(c.counters.nonfinite == 2);
        uint32_t hist = 0;
        for (uint32_t h : c.counters.hist) hist += h;
        CHECK(hist == uint32_t(kBlock) - 2);
        for (int t : {5, 9}) {
          CHECK(is_rescued(c, 0, kBlock + t) == (slots > 0));
          float v[kD];
          lookup(c, 0, kBlock + t, v);
          bool finite = true;
          for (float e : v) finite = finite && std::isfinite(e);
          CHECK(!finite);
        }
        CHECK(!is_rescued(c, 0, kBlock + 6));
      }
}
