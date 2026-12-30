// A cache in a file: the same content comes back, in a cache of another
// capacity too, and a file that is damaged, foreign or hostile is refused
// before attention could read it.
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../src/allocator.h"
#include "../src/cache_file.h"
#include "../src/device.h"
#include "../src/kv_cache.h"
#include "../src/saved_cache.h"
#include "cache_driver.h"
#include "cases.h"
#include "gguf_writer.h"
#include "runner.h"
#include "scratch.h"
#include "util.h"

using namespace rkv;
using rkv::test::bytes_of;
using rkv::test::chosen;
using rkv::test::content;
using rkv::test::Driver;
using rkv::test::error_of;
using rkv::test::Inputs;
using rkv::test::MemorySource;
using rkv::test::Rng;
using rkv::test::Scratch;
using rkv::test::write_bytes;

namespace {

const ModelDims kDims{2, 4, 2, 128};

QuantProfile profile(double rho, bool pool8, int kbits = 3, int vbits = 3) {
  QuantProfile p = chosen();
  p.rho = rho;
  p.pool8 = pool8;
  p.kbits = kbits;
  p.vbits = vbits;
  return p;
}

std::unique_ptr<KvCache> make(Device& dev, Allocator& al, const QuantProfile* p, uint32_t cap, const ModelDims& d = kDims) {
  if (!p) return std::make_unique<Fp16Cache>(dev, al, d, cap);
  return std::make_unique<RescueKvCache>(dev, al, d, cap, *p, 256);
}

std::vector<int32_t> some_tokens(uint32_t n) {
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; ++i) t[i] = int32_t(i * 7919 % 150000);
  return t;
}

}  // namespace

TEST(saved_cache, content_comes_back) {
  Device dev;
  Allocator al(dev);
  Scratch tmp("saved_cache");
  const Inputs in(kDims, 760, 91);
  Driver drv(dev, al, kDims, 256);
  const QuantProfile a = profile(0.25, true), b = profile(0.1, false, 4, 2), c = [] {
    QuantProfile p = chosen();
    p.trigger = RKV_TRIG_NONE;
    return p;
  }();
  QuantProfile d = profile(0.15, true, 4, 2);
  d.kmore = d.vmore = 2;
  d.spare = 0.5;
  const std::string path = tmp.file("saved");
  for (const QuantProfile* p : {static_cast<const QuantProfile*>(nullptr), &a, &b, &c, static_cast<const QuantProfile*>(&d)})
    for (uint32_t len : {0u, 1u, 20u, 63u, 64u, 300u, 700u}) {
      auto from = make(dev, al, p, 800), to = make(dev, al, p, 800), large = make(dev, al, p, 1600);
      drv.fill(*from, in, len);
      const std::vector<int32_t> tokens = some_tokens(len);
      save_cache(path, *from, tokens, 7);
      drv.fill(*to, in, 100);  // what was there before is gone
      CHECK(load_cache(path, *to, 7) == tokens && load_cache(path, *large, 7) == tokens);
      CHECK(to->length() == len && content(*to) == content(*from));
      // Both go on in the same way, bit for bit.
      for (uint32_t n : {1u, 40u, 1u}) {
        std::vector<uint8_t> out[2];
        for (KvCache* k : {from.get(), to.get()}) {
          drv.forward(*k, in, n);
          const uint8_t* x = drv.at[1].as<uint8_t>();
          out[k == to.get()].assign(x, x + size_t(n) * kDims.n_head * 512);
        }
        CHECK(out[0] == out[1]);
        drv.forward(*large, in, n);
        CHECK(large->length() == from->length());
      }
      CHECK(content(*to) == content(*from));
    }
}

TEST(saved_cache, foreign_and_damaged_files_are_refused) {
  Device dev;
  Allocator al(dev);
  Scratch tmp("saved_cache");
  const Inputs in(kDims, 760, 92);
  Driver drv(dev, al, kDims, 256);
  const QuantProfile p = profile(0.25, true), q = profile(0.25, true, 4, 3);
  const std::string path = tmp.file("saved"), bad = tmp.file("bad");
  auto why = [&](KvCache& c, const std::string& file, uint64_t model = 7) {
    const std::string e = error_of([&] { load_cache(file, c, model); });
    CHECK(e.empty() || c.length() == 0);
    return e;
  };
  auto has = [](const std::string& e, const char* what) { return e.find(what) != std::string::npos; };
  auto c = make(dev, al, &p, 800), fp16 = make(dev, al, nullptr, 800), other = make(dev, al, &q, 800),
       small = make(dev, al, &p, 512), shape = make(dev, al, &p, 800, ModelDims{1, 4, 2, 128});
  drv.fill(*c, in, 700);
  save_cache(path, *c, some_tokens(700), 7);
  CHECK(!error_of([&] { save_cache(path, *c, some_tokens(699), 7); }).empty());
  CHECK(has(why(*c, path, 8), "another model"));
  CHECK(has(why(*fp16, path), "another kind"));
  CHECK(has(why(*other, path), "another profile"));
  CHECK(has(why(*small, path), "room for 512"));
  CHECK(has(why(*shape, path), "another shape"));

  // A pool that had room for more rows than this one has.
  const QuantProfile all = profile(1.0, true);
  auto rich = make(dev, al, &all, 1600), poor = make(dev, al, &all, 320);
  drv.fill(*rich, in, 300);
  save_cache(path, *rich, some_tokens(300), 7);
  CHECK(why(*poor, path).empty());
  drv.fill(*rich, in, 340);
  save_cache(path, *rich, some_tokens(340), 7);
  CHECK(!why(*poor, path).empty());

  // Damage anywhere.
  Rng rng(93);
  drv.fill(*c, in, 200);
  save_cache(path, *c, some_tokens(200), 7);
  const std::string good = bytes_of(path);
  long accepted = 0;
  const int cases = 200;
  for (int i = 0; i < cases; ++i) {
    std::string s = good;
    if (i % 10 == 0) s.resize(size_t(rng.next() % good.size()));
    else s[size_t(rng.next() % s.size())] ^= char(1 << (rng.next() % 8));
    write_bytes(bad, s);
    accepted += why(*c, bad).empty();
  }
  ctx.metric("damaged files", cases);
  ctx.metric("accepted", double(accepted));
  CHECK(accepted == 0);
  CHECK(why(*c, path).empty() && c->length() == 200);  // the good one still loads
}

TEST(saved_cache, model_id_tells_models_apart) {
  auto id = [](float eps, uint8_t last, const char* name) {
    test::GgufWriter w;
    w.str("general.architecture", "qwen3").f32("eps", eps);
    std::vector<uint8_t> data(64, 1);
    data.back() = last;
    w.tensor(name, {16}, GGML_F32, data);
    return model_id(GgufFile(w.build(), "test"));
  };
  const uint64_t x = id(1e-6f, 1, "a");
  CHECK(x == id(1e-6f, 1, "a"));
  CHECK(x != id(1e-5f, 1, "a") && x != id(1e-6f, 2, "a") && x != id(1e-6f, 1, "b"));
}

TEST(saved_cache, hostile_content_is_refused_or_harmless) {
  // The checksum finds damage, not intent. Here nothing stands between the
  // changed content and the cache: it must be refused, or leave a cache that
  // can be used, cut and filled like any other. Run it under Metal's
  // validation layers to see accesses out of bounds.
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 512, 94);
  Driver drv(dev, al, kDims, 256);
  std::vector<std::unique_ptr<KvCache>> caches;
  std::vector<std::vector<uint8_t>> images;
  const QuantProfile a = profile(0.25, true), b = profile(0.25, false, 4, 2);
  QuantProfile d = profile(0.15, true, 4, 2);
  d.kmore = d.vmore = 2;
  for (const QuantProfile* p : {static_cast<const QuantProfile*>(nullptr), &a, &b, static_cast<const QuantProfile*>(&d)}) {
    caches.push_back(make(dev, al, p, 416));
    drv.fill(*caches.back(), in, 230);
    images.push_back(content(*caches.back()));
  }
  // The planes come last. Before them: how many each block has, and its error.
  const auto& last = static_cast<const RescueKvCache&>(*caches.back());
  const size_t numbers = size_t(kDims.n_layer) * 2 * kDims.n_kv * (last.sealed() / RKV_BLOCK) * 5;
  size_t planes = 0;
  for (uint32_t l = 0; l < kDims.n_layer; ++l)
    for (uint32_t h = 0; h < kDims.n_kv; ++h)
      for (uint32_t t = 0; t < last.sealed(); t += RKV_BLOCK) {
        uint8_t code[RKV_D];
        planes += size_t(last.code(l, 0, h, t, code) - d.kbits + last.code(l, 1, h, t, code) - d.vbits);
      }
  const size_t tables = images.back().size() - planes * kCellBytes - numbers;
  CHECK(planes > 0);
  long refused = 0, taken = 0;
  test::run_cases(
      ctx,
      [&](Rng& rng) -> std::string {
        const size_t i = rng.u32() % caches.size();
        KvCache& c = *caches[i];
        std::vector<uint8_t> image = images[i];
        const size_t words = image.size() / 4;
        for (uint32_t k = 1 + rng.u32() % 3; k > 0; --k) {
          // Half of the changes hit the numbers in front (lengths, counters,
          // thresholds) or those of the planes.
          size_t at = rng.u32() % words;
          if (rng.u32() % 2 == 0) at = i == 3 && rng.u32() % 2 == 0 ? (tables + rng.u32() % numbers) / 4 : rng.u32() % std::min<size_t>(words, 500);
          uint32_t w;
          std::memcpy(&w, &image[at * 4], 4);
          const uint32_t odd[] = {0u, 1u, 31u, 32u, 64u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x7FC00000u, 0xFFFF7E00u};
          switch (rng.u32() % 4) {
            case 0: w = rng.u32(); break;
            case 1: w = odd[rng.u32() % std::size(odd)]; break;
            case 2: w += rng.u32() % 65 - 32; break;
            default: w ^= 1u << (rng.u32() % 32);
          }
          std::memcpy(&image[at * 4], &w, 4);
        }
        if (rng.u32() % 16 == 0) image.resize(rng.u32() % image.size());
        MemorySource from(image);
        if (!error_of([&] { c.read(from); }).empty()) {
          ++refused;
          if (c.length() != 0) return "a refused cache is not empty";
        } else {
          ++taken;
          if (c.length() > c.capacity()) return "more tokens than room";
          if (c.length() < c.capacity()) drv.forward(c, in, 1, 0);
          c.truncate(rng.u32() % (c.length() + 1));
        }
        const uint32_t n = std::min(100u, c.capacity() - c.length());
        if (n > 0) drv.forward(c, in, n, 0);
        c.truncate(c.length() / 2);
        return "";
      },
      300);
  ctx.metric("refused", double(refused));
  ctx.metric("taken", double(taken));
  CHECK(refused > 0 && taken > 0);
}
