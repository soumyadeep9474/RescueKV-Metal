// What the caches promise beyond correct attention: bad numbers show, states
// return only where they belong, a refused chunk changes nothing, and memory
// is what the estimate said.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/kv_cache.h"
#include "cache_driver.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::chosen;
using rkv::test::Driver;
using rkv::test::error_of;
using rkv::test::Inputs;

namespace {

const ModelDims kDims{1, 16, 4, 128};

QuantProfile int8_pool() {
  QuantProfile p = chosen();
  p.rho = 0.05;
  p.pool8 = true;
  return p;
}

// "fp16", "rescuekv" (FP16 pool rows), "int8" (INT8 rows) or "no pool", the
// last three also with "@block" or "@tok" for another decode kernel.
std::unique_ptr<KvCache> make_cache(Device& dev, Allocator& al, const std::string& kind, uint32_t cap = 4096) {
  if (kind == "fp16") return std::make_unique<Fp16Cache>(dev, al, kDims, cap);
  QuantProfile p = kind.starts_with("int8") ? int8_pool() : chosen();
  if (kind.starts_with("no pool")) p.trigger = RKV_TRIG_NONE;
  auto c = std::make_unique<RescueKvCache>(dev, al, kDims, cap, p, 512);
  using Kernel = RescueKvCache::DecodeKernel;
  if (kind.ends_with("@block")) c->prefer_decode_kernel(Kernel::Block);
  if (kind.ends_with("@tok")) c->prefer_decode_kernel(Kernel::Token);
  return c;
}

std::vector<float> output(const Driver& d, uint32_t rows) {
  const float* a = d.at[0].as<float>();
  return std::vector<float>(a, a + size_t(rows) * kDims.n_head * 128);
}

bool finite(const float* x, size_t n) {
  return std::all_of(x, x + n, [](float v) { return std::isfinite(v); });
}

}  // namespace

TEST(cache, nonfinite_vectors_reach_the_output) {
  // One Key or Value element is not finite. Every query of its KV head that can
  // see the token must get a non-finite output, or a numerical failure would
  // look like a plausible answer. No other output may be affected, with one
  // exception: a Value of the chunk itself also hits earlier queries of its
  // head, because the matrix units multiply it by their weight of 0.
  Device dev;
  Allocator al(dev);
  const uint32_t bad_head = 2, G = kDims.group();
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  struct Case {
    const char* name;
    uint32_t token, before, n;  // the bad token; tokens before the tested chunk; the chunk
  };
  const Case cases[] = {{"decode, sealed token", 700, 1500, 1},
                        {"decode, token of the hot window", 1490, 1500, 1},
                        {"decode, the token itself", 1500, 1500, 1},
                        {"prefill, sealed token", 700, 1500, 40},
                        {"prefill, token of the hot window", 1490, 1500, 40},
                        {"prefill, token of the chunk", 1520, 1500, 40},
                        {"prefill in one key partition, sealed token", 100, 480, 512},
                        {"first chunk", 200, 0, 512}};
  Driver drv(dev, al, kDims, 512);
  for (const char* kind : {"fp16", "rescuekv", "int8", "no pool", "rescuekv@block", "int8@block", "no pool@block",
                           "rescuekv@tok", "int8@tok", "no pool@tok"})
    for (int s = 0; s < 2; ++s) {
      long hidden = 0, spread = 0;
      for (const Case& c : cases) {
        if (std::string(kind).find('@') != std::string::npos && c.n > 1) continue;  // only decode differs
        Inputs in(kDims, c.before + c.n, 71);
        (s == 0 ? in.k : in.v)[0][(size_t(c.token) * kDims.n_kv + bad_head) * 128 + 77] = nan;
        auto cache = make_cache(dev, al, kind);
        drv.fill(*cache, in, c.before);
        drv.forward(*cache, in, c.n);
        const std::vector<float> out = output(drv, c.n);
        for (uint32_t r = 0; r < c.n; ++r)
          for (uint32_t h = 0; h < kDims.n_head; ++h) {
            const bool sees = h / G == bad_head && c.before + r >= c.token;
            const bool ok = finite(&out[(size_t(r) * kDims.n_head + h) * 128], 128);
            const bool masked = s == 1 && h / G == bad_head && c.token >= c.before && c.n > 1;
            hidden += sees && ok;
            spread += !sees && !masked && !ok;
          }
        CHECK_MSG(hidden + spread == 0, "%s, %s, NaN in %s", kind, c.name, s == 0 ? "K" : "V");
        if (std::string(kind) != "fp16") {
          const auto& r = static_cast<const RescueKvCache&>(*cache);
          CHECK(r.totals(s).nonfinite == (c.token < r.sealed() ? 1u : 0u));
          CHECK(r.totals(1 - s).nonfinite == 0);
          if (c.token < r.sealed() && r.profile().pool()) CHECK(r.is_rescued(0, s, bad_head, c.token));
        }
      }
      const std::string tag = std::string(kind) + (s == 0 ? ", NaN in K: " : ", NaN in V: ");
      ctx.metric(tag + "outputs that hide it", double(hidden));
      ctx.metric(tag + "outputs hit without seeing it", double(spread));
      CHECK(hidden == 0 && spread == 0);
    }

  // The same for the query of a decode step: its own output, and no other.
  for (const char* kind : {"fp16", "rescuekv", "int8", "no pool", "int8@block", "int8@tok"})
    for (uint32_t before : {40u, 1500u})
      for (float bad : {nan, inf, -inf})
        for (uint32_t bad_query : {0u, 5u, 15u}) {
          Inputs in(kDims, before + 1, 75);
          in.q[0][(size_t(before) * kDims.n_head + bad_query) * 128 + 3] = bad;
          auto cache = make_cache(dev, al, kind);
          drv.fill(*cache, in, before);
          drv.forward(*cache, in, 1);
          const std::vector<float> out = output(drv, 1);
          for (uint32_t h = 0; h < kDims.n_head; ++h)
            CHECK_MSG(finite(&out[size_t(h) * 128], 128) == (h != bad_query), "%s, %u tokens before, query head %u, bad one %u", kind,
                      before, h, bad_query);
        }
}

TEST(cache, restore_takes_only_its_own_states) {
  Device dev;
  Allocator al(dev);
  const Inputs a(kDims, 1400, 72), b(kDims, 1400, 73);
  Driver drv(dev, al, kDims, 512);
  for (const char* kind : {"fp16", "rescuekv"}) {
    auto c = make_cache(dev, al, kind), twin = make_cache(dev, al, kind);
    auto other = make_cache(dev, al, std::string(kind) == "fp16" ? "rescuekv" : "fp16");
    drv.fill(*c, a, 1000);
    drv.fill(*twin, a, 1000);
    drv.fill(*other, a, 1000);
    const std::vector<uint8_t> s = c->save();
    drv.forward(*c, a, 100);
    const std::vector<float> want = output(drv, 100);

    // Not its own.
    CHECK(error_of([&] { c->restore(other->save()); }).find("another kind") != std::string::npos);
    CHECK(error_of([&] { c->restore(twin->save()); }).find("another cache") != std::string::npos);
    for (size_t cut : {size_t(0), size_t(7), s.size() / 2, s.size() - 1})
      CHECK(!error_of([&] { c->restore(std::vector<uint8_t>(s.begin(), s.begin() + long(cut))); }).empty());
    std::vector<uint8_t> longer = s;
    longer.push_back(0);
    CHECK(!error_of([&] { c->restore(longer); }).empty());
    CHECK(c->length() == 1100);  // a refused state changes nothing

    // Its own, also after a reset that nothing has overwritten.
    for (bool reset : {false, true}) {
      if (reset) c->reset();
      c->restore(s);
      CHECK(c->length() == 1000);
      drv.forward(*c, a, 100);
      CHECK(output(drv, 100) == want);
    }

    // A later state whose last tokens were written again after going back.
    const std::vector<uint8_t> late = c->save();
    c->restore(s);
    drv.forward(*c, b, 100);
    CHECK(error_of([&] { c->restore(late); }).find("stale") != std::string::npos);
    c->restore(s);  // the earlier one still holds
    drv.forward(*c, a, 100);
    CHECK(output(drv, 100) == want);

    // A reset and a refill with another text overwrites everything.
    c->reset();
    drv.fill(*c, b, 1000);
    CHECK(error_of([&] { c->restore(s); }).find("stale") != std::string::npos);
  }
}

TEST(cache, refused_chunks_change_nothing) {
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 700, 74);
  Driver drv(dev, al, kDims, 512);
  for (const char* kind : {"fp16", "rescuekv"}) {
    auto plain = make_cache(dev, al, kind, 640), c = make_cache(dev, al, kind, 640);
    for (uint32_t len : {300u, 600u, 640u}) drv.fill(*plain, in, len);
    const std::vector<float> want = output(drv, 40);

    drv.fill(*c, in, 300);
    const uint32_t n = c->length();
    CHECK(!error_of([&] { c->begin_forward(n - 1, 1); }).empty());     // not where the cache ends
    CHECK(!error_of([&] { c->begin_forward(n + 1, 1); }).empty());
    CHECK(!error_of([&] { c->begin_forward(n, 341); }).empty());       // past the capacity
    CHECK(!error_of([&] { c->begin_forward(n, UINT32_MAX); }).empty());
    if (std::string(kind) != "fp16") CHECK(!error_of([&] { c->begin_forward(n, 600); }).empty());
    CHECK(c->length() == n);
    for (uint32_t len : {600u, 640u}) drv.fill(*c, in, len);
    CHECK(output(drv, 40) == want);

    // A forward that never ends (its command buffer failed, say): the rows are
    // half written, so nothing is accepted until a restore or a reset.
    c->reset();
    drv.fill(*c, in, 300);
    const std::vector<uint8_t> s = c->save();
    c->begin_forward(300, 1);
    CHECK(error_of([&] { c->begin_forward(300, 1); }).find("failed") != std::string::npos);
    CHECK(!error_of([&] { c->save(); }).empty());
    c->restore(s);
    for (uint32_t len : {600u, 640u}) drv.fill(*c, in, len);
    CHECK(output(drv, 40) == want);
    CHECK(c->length() == 640);
    CHECK(!error_of([&] { c->begin_forward(640, 1); }).empty());  // full
  }
}

TEST(cache, memory_estimate_equals_allocation) {
  // The estimate is checked against the memory before a cache is made, so it
  // must count every buffer.
  Device dev;
  double slack = 0;  // the most bytes per buffer that an allocation was larger
  auto close = [&](uint64_t estimate, uint64_t real, size_t buffers) {
    CHECK(real >= estimate && real - estimate <= buffers * 16384);  // one page of rounding each
    slack = std::max(slack, double(real - estimate) / double(buffers));
  };
  for (const ModelDims& d : {ModelDims{3, 32, 8, 128}, ModelDims{2, 16, 4, 128}, ModelDims{1, 8, 8, 128}})
    for (uint32_t cap : {64u, 1000u, 4096u}) {
      for (uint32_t chunk : {1u, 512u}) {
        for (const bool planes : {false, true}) {
          QuantProfile p = int8_pool();
          if (cap == 1000) p.trigger = RKV_TRIG_NONE;
          if (planes) p.kmore = 2, p.vmore = 1, p.spare = 0.3;
          p.balanced = cap == 4096;
          KeyFacts facts;
          if (p.balanced) facts.balance.assign(size_t(d.n_layer) * d.n_kv * RKV_D, 1.0f);
          Allocator al(dev);
          const RescueKvCache c(dev, al, d, cap, p, chunk, facts);
          const RescueLayout l = rescue_layout(d, cap, p, chunk);
          close(l.total_bytes(), al.total(), 20);
          close(l.cache_bytes(), c.allocated_bytes(), 18);
          CHECK(c.used_bytes() == 0);
        }
      }
      Allocator al(dev);
      const Fp16Cache c(dev, al, d, cap);
      close(fp16_cache_bytes(d, cap), al.total(), 3);
    }
  ctx.metric("most rounding per buffer, bytes", slack);
}

TEST(cache, balanced_keys_need_good_factors) {
  Device dev;
  Allocator al(dev);
  QuantProfile p = chosen();
  p.balanced = true;
  const ModelDims d{2, 8, 4, 128};
  const std::vector<float> good(size_t(2) * 4 * 128, 0.5f);
  auto refused = [&](const std::vector<float>& f) {
    return !error_of([&] { RescueKvCache c(dev, al, d, 256, p, 64, KeyFacts{f, {}}); }).empty();
  };
  CHECK(!refused(good));
  CHECK(refused({}));
  CHECK(refused(std::vector<float>(good.size() - 1, 1.0f)));
  for (float bad : {0.0f, -1.0f, NAN, INFINITY}) {
    std::vector<float> f = good;
    f[700] = bad;
    CHECK(refused(f));
  }
  CHECK(al.total() == 0);
}

TEST(cache, failed_construction_frees_its_buffers) {
  Device dev;
  Allocator al(dev);
  const Buffer keep = al.alloc("test", 1000);
  const uint64_t before = al.total();
  // Enough layers that a later buffer (the pool or the hot window) is larger
  // than any buffer may be, after the first ones were allocated.
  const uint32_t layers = static_cast<uint32_t>(dev.max_buffer_length() / (8ull * RKV_HOT * 256) + 1);
  QuantProfile p = chosen();
  const std::string e = error_of([&] { RescueKvCache c(dev, al, ModelDims{layers, 8, 8, 128}, 64, p, 512); });
  ctx.note("refused: " + e);
  CHECK(e.find("maxBufferLength") != std::string::npos);
  CHECK(al.total() == before);
}
