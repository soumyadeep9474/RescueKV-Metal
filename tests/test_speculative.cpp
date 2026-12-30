// Speculative decoding: the output must be that of the FP16 cache alone, and
// the cache that guesses must stay an exact follower of it.
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/error.h"
#include "../src/gguf.h"
#include "../src/kv_cache.h"
#include "../src/qwen3.h"
#include "../src/sampler.h"
#include "../src/speculative.h"
#include "cache_driver.h"
#include "gguf_writer.h"
#include "runner.h"
#include "scratch.h"
#include "util.h"

using namespace rkv;
using rkv::test::chosen;
using rkv::test::content;
using rkv::test::Driver;
using rkv::test::Inputs;
using rkv::test::Rng;
using rkv::test::TempModel;

namespace {

QuantProfile small_pool() {
  QuantProfile p = chosen();
  p.rho = 0.25;
  p.pool8 = true;
  return p;
}

}  // namespace

TEST(speculative, a_pair_is_two_equal_caches) {
  Device dev;
  Allocator al(dev);
  const ModelDims d{2, 8, 2, 128};
  const Inputs in(d, 600, 101);
  Driver drv(dev, al, d, 200);
  Fp16Cache full(dev, al, d, 640), alone(dev, al, d, 640);
  RescueKvCache draft(dev, al, d, 640, small_pool(), 200), follower(dev, al, d, 640, small_pool(), 200);
  PairedCache pair(full, draft);
  auto step = [&](KvCache& c, uint32_t n) {
    drv.forward(c, in, n);
    const uint8_t* x = drv.at[1].as<uint8_t>();
    return std::vector<uint8_t>(x, x + size_t(n) * d.n_head * 512);
  };
  Rng rng(102);
  long different = 0;
  for (int i = 0; i < 40; ++i) {
    const uint32_t n = std::min(i % 3 == 0 ? 1 + rng.u32() % 200 : 1 + rng.u32() % 9, 600 - pair.length());
    if (n > 0) {
      const std::vector<uint8_t> a = step(alone, n), b = step(pair, n);
      step(follower, n);
      different += a != b;
    }
    if (rng.u32() % 2 == 0 || n == 0) {
      const uint32_t to = pair.length() - rng.u32() % (std::min(pair.length(), i % 5 == 0 ? 300u : 9u) + 1);
      for (KvCache* c : {static_cast<KvCache*>(&alone), static_cast<KvCache*>(&pair), static_cast<KvCache*>(&follower)}) c->truncate(to);
    }
    different += content(draft) != content(follower) || content(full) != content(alone);
  }
  ctx.metric("outputs or contents that differ", double(different));
  CHECK(different == 0);
}

TEST(speculative, output_is_that_of_the_fp16_cache) {
  Device dev;
  long guesses = 0, right = 0, runs = 0, tokens[2] = {}, close[2] = {};  // greedy, sampled
  for (uint32_t kv : {1u, 2u}) {
    test::TinyModel m;
    m.heads = 4;
    m.kv = kv;
    const TempModel file(test::tiny_qwen3(m).build());
    const GgufFile f(file.path);
    Allocator al(dev);
    Qwen3 model(dev, al, f, 256);
    const ModelDims d = model.cfg().dims();
    const uint32_t cap = 416, V = model.cfg().n_vocab;
    Fp16Cache alone(dev, al, d, cap), full(dev, al, d, cap);
    RescueKvCache draft(dev, al, d, cap, small_pool(), 256);
    PairedCache pair(full, draft);
    Rng rng(103);
    std::vector<int32_t> prompt(230);
    for (int32_t& id : prompt) id = int32_t(rng.u32() % 320);
    for (float temperature : {0.0f, 1.0f})
      for (uint32_t ahead : {0u, 1u, 4u, 31u}) {
        const SamplerConfig sc{temperature, 0, 0.95f, 7};
        const uint32_t total = cap - uint32_t(prompt.size());  // until the context is full
        auto never = [](int32_t) { return false; };
        Sampler s1(sc), s2(sc);
        std::vector<int32_t> got;
        pair.reset();
        model.prefill(pair, prompt);
        Speculator spec(model, pair, draft, ahead);
        got.push_back(s2.sample(model.logits(), V));
        while (got.size() <= total) {
          const std::vector<int32_t> next = spec.next(got.back(), total + 1 - uint32_t(got.size()), s2, never);
          CHECK(!next.empty() && next.size() <= ahead + 1);
          got.insert(got.end(), next.begin(), next.end());
          CHECK(pair.length() == prompt.size() + got.size() - 1 && draft.length() == pair.length());
        }
        // What the FP16 cache alone says after the same text. The matrix units
        // take FP16, so a chunk and single tokens do not round alike: where
        // two tokens are as likely as each other, either is right.
        alone.reset();
        model.prefill(alone, prompt);
        for (size_t i = 0; i < got.size(); ++i) {
          const float* x = model.logits();
          const int32_t want = s1.sample(x, V);
          if (want != got[i]) {
            const float a = std::min(x[want], x[got[i]]), b = std::max(x[want], x[got[i]]);
            const auto between = std::count_if(x, x + V, [&](float y) { return y > a && y < b; });
            CHECK_MSG(b - a < 0.02f || (temperature > 0 && between == 0), "%u KV heads, temperature %g, %u ahead, token %zu: %d with %.4f, not %d with %.4f",
                      kv, double(temperature), ahead, i, got[i], double(x[got[i]]), want, double(x[want]));
            ++close[temperature > 0];
          }
          if (i + 1 < got.size()) model.forward(alone, &got[i], 1, 1);
        }
        tokens[temperature > 0] += long(got.size());
        ++runs;
        guesses += long(spec.guesses());
        right += long(spec.right());
      }
    // A token that ends the text ends the call, whether it was guessed or not.
    pair.reset();
    model.prefill(pair, prompt);
    Sampler s{SamplerConfig{}};
    const int32_t first = s.sample(model.logits(), V);
    Speculator spec(model, pair, draft, 8);
    const std::vector<int32_t> all = spec.next(first, 100, s, [](int32_t) { return false; });
    pair.truncate(uint32_t(prompt.size()));
    const std::vector<int32_t> cut = spec.next(first, 100, s, [&](int32_t t) { return t == all[0]; });
    CHECK(cut.size() == 1 && cut[0] == all[0]);
  }
  ctx.metric("texts generated", double(runs));
  for (int i = 0; i < 2; ++i) {
    ctx.metric(i == 0 ? "greedy tokens" : "sampled tokens", double(tokens[i]));
    ctx.metric("of them another one, just as likely, than from the FP16 cache alone", double(close[i]));
  }
  ctx.metric("tokens guessed", double(guesses));
  ctx.metric("of them right", double(right));
  CHECK(right > 0 && right < guesses);
  // This model has 320 tokens that are all about as likely, so their order,
  // which the sampler draws by, changes easily.
  CHECK(close[0] <= tokens[0] / 100 && close[1] <= tokens[1] / 10);
}
