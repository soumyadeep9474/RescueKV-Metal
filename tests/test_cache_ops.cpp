// Random sequences of everything a cache can do (append, prefill, save,
// restore, truncate, reset, and moving its content to another cache as a file
// would) against a copy of the history kept on the CPU.
// After every operation the whole history is read back and must be that copy,
// bit for bit, and the output of every forward is compared with attention over
// it in double precision. Only three things may change what a token reads as,
// and all are checked where they happen: sealing, against the CPU quantizer;
// making room for others, which takes the last bits of its code away; and
// cutting a sealed block, which rounds what is left of it to FP16.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/error.h"
#include "../src/kv_cache.h"
#include "../src/ref/cache_ref.h"
#include "../src/ref/quant_ref.h"
#include "cache_driver.h"
#include "cases.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::chosen;
using rkv::test::Driver;
using rkv::test::Inputs;
using rkv::test::Rng;

namespace {

const ModelDims kDims{2, 4, 2, 128};
constexpr uint32_t kCap = 416, kChunk = 100, kD = RKV_D;

struct Code {
  int bits = 0;
  uint8_t c[kD];
};

// What attention reads for every token, FP32: [layer][stream][position][head][128].
// For a profile with further bits also the codes.
struct History {
  std::vector<float> x[2][2];
  std::vector<Code> codes[2][2];
  float* row(uint32_t l, int s, uint32_t p, uint32_t h) { return &x[l][s][(size_t(p) * kDims.n_kv + h) * kD]; }
  Code& code(uint32_t l, int s, uint32_t p, uint32_t h) { return codes[l][s][size_t(p) * kDims.n_kv + h]; }
  void resize(uint32_t n, bool with_codes) {
    for (auto& layer : x)
      for (auto& v : layer) v.resize(size_t(n) * kDims.n_kv * kD);
    for (auto& layer : codes)
      for (auto& v : layer) v.resize(with_codes ? size_t(n) * kDims.n_kv : 0);
  }
};

struct Saved {
  std::vector<uint8_t> state;
  History history;
  uint32_t len;
  uint32_t relies;  // on tokens before this position that are not in the state itself
  uint32_t intact;  // up to here nothing has been written again since
};

// One of two equal caches, and the copy of its history.
class Twin {
 public:
  Twin(KvCache& a, KvCache& b, Driver& drv, const Inputs& in) : cache_(&a), other_(&b), drv_(drv), in_(in) {
    rkv_ = dynamic_cast<RescueKvCache*>(cache_);
    cache_->reset();
  }

  void move() {
    const std::vector<uint8_t> all = test::content(*cache_);
    test::MemorySource from(all);
    other_->read(from);
    wrong_ += from.at != all.size() || test::content(*other_) != all;
    cache_->reset();
    std::swap(cache_, other_);
    rkv_ = dynamic_cast<RescueKvCache*>(cache_);
    saved_.clear();
    ++moved;
  }

  void append(Rng& rng, uint32_t n) {
    const uint32_t from = rng.u32() % (in_.len - n + 1), pos = len_, sealed = kept();
    drv_.forward(*cache_, in_, n, from);
    len_ += n;
    now_.resize(len_, planes());
    if (planes() && kept() > sealed) shorten(sealed);
    for (uint32_t l = 0; l < kDims.n_layer; ++l)
      for (int s = 0; s < 2; ++s)
        for (uint32_t i = 0; i < n; ++i)
          for (uint32_t h = 0; h < kDims.n_kv; ++h) in_.stored(l, s, h, from + i, rotated(), now_.row(l, s, pos + i, h));
    check_output(pos, 0);
    if (n > 1) check_output(pos, n - 1);
    written_from(rkv_ ? sealed : pos, rkv_ ? kept() > sealed : true);
    for (uint32_t p = sealed; rkv_ && p < kept(); ++p) check_sealed(p);
  }

  void truncate(uint32_t n) {
    const uint32_t before = kept();
    cache_->truncate(n);
    len_ = n;
    now_.resize(n, planes());
    if (!rkv_ || kept() == before) return;
    written_from(kept(), true);
    for (uint32_t p = kept(); p < n; ++p)
      each_row(p, [&](uint32_t l, int s, uint32_t h, float* want) {
        float got[kD];
        read(l, s, p, h, got);
        for (uint32_t e = 0; e < kD; ++e) wrong_ += got[e] != ref::round_to_half(want[e]);
        std::memcpy(want, got, sizeof got);
      });
    if (kept() == 0) wrong_ += rkv_->totals(0).sealed + rkv_->totals(1).sealed + rkv_->totals(0).overflow;
    ++cuts;
  }

  void reset() {
    cache_->reset();
    len_ = 0;
    now_.resize(0, false);
  }

  void save() {
    if (saved_.size() == 4) saved_.erase(saved_.begin());
    const uint32_t relies = rkv_ ? kept() : len_;
    saved_.push_back({cache_->save(), now_, len_, relies, relies});
  }

  // Goes back to a saved state, which must be refused if tokens it relies on
  // are gone, and only then.
  void restore(Rng& rng) {
    if (saved_.empty()) return;
    const Saved& s = saved_[rng.u32() % saved_.size()];
    std::string error;
    try {
      cache_->restore(s.state);
    } catch (const Error& e) {
      error = e.what();
    }
    wrong_ += error.empty() != (s.intact >= s.relies) || (!error.empty() && error.find("stale") == std::string::npos);
    if (!error.empty()) return void(++refused);
    now_ = s.history;
    len_ = s.len;
    ++restored;
  }

  // Everything the cache holds, and what it says about itself.
  std::string check() {
    wrong_ += cache_->length() != len_;
    for (uint32_t p = 0; p < len_; ++p)
      each_row(p, [&](uint32_t l, int s, uint32_t h, float* want) {
        float got[kD];
        read(l, s, p, h, got);
        wrong_ += std::memcmp(got, want, sizeof got) != 0;
      });
    for (int s = 0; rkv_ && s < 2; ++s)
      for (uint32_t l = 0; l < kDims.n_layer; ++l) {
        uint32_t rescued = 0;
        for (uint32_t h = 0; h < kDims.n_kv; ++h)
          for (uint32_t p = 0; p < kept(); ++p) rescued += rkv_->is_rescued(l, s, h, p);
        const RkvCounters& c = rkv_->counters()[2 * l + uint32_t(s)];
        wrong_ += c.sealed != kept() * kDims.n_kv || c.rescued != rescued || c.next != rescued || c.nonfinite != 0;
      }
    char b[160];
    std::snprintf(b, sizeof b, "%s, %u tokens: %ld rows or counts are wrong, worst output error %.3g", cache_->describe().c_str(), len_,
                  wrong_, worst_now_);
    const bool ok = wrong_ == 0 && worst_now_ < 1;
    return ok ? "" : b;
  }

  uint32_t len() const { return len_; }
  long cuts = 0, restored = 0, refused = 0, moved = 0;
  long longer = 0, shortened = 0;  // vectors sealed with further bits, and those that lost some later
  double worst_decode = 0, worst_prefill = 0;

 private:
  uint32_t kept() const { return rkv_ ? rkv_->sealed() : 0; }
  bool planes() const { return rkv_ && rkv_->profile().planes(); }

  // Codes of tokens before `sealed` may have lost bits to make room for the
  // blocks after them: the last ones, and nothing else changes.
  void shorten(uint32_t sealed) {
    for (uint32_t p = 0; p < sealed; ++p)
      each_row(p, [&](uint32_t l, int s, uint32_t h, float* want) {
        Code now, &before = now_.code(l, s, p, h);
        now.bits = rkv_->code(l, s, h, p, now.c);
        const int less = before.bits - now.bits;
        wrong_ += less < 0;
        if (less <= 0) return;
        for (uint32_t e = 0; e < kD; ++e) wrong_ += now.c[e] != before.c[e] >> less;
        before = now;
        read(l, s, p, h, want);
        ++shortened;
      });
  }
  bool rotated() const { return rkv_ && rkv_->profile().rotate; }
  void written_from(uint32_t pos, bool any) {
    for (Saved& s : saved_)
      if (any) s.intact = std::min(s.intact, pos);
  }
  template <class Fn>
  void each_row(uint32_t p, Fn fn) {
    for (uint32_t l = 0; l < kDims.n_layer; ++l)
      for (int s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < kDims.n_kv; ++h) fn(l, s, h, now_.row(l, s, p, h));
  }
  void read(uint32_t l, int s, uint32_t p, uint32_t h, float* out) const {
    if (rkv_) return p < rkv_->sealed() ? rkv_->lookup(l, s, h, p, out) : rkv_->hot_row(l, s, h, p, out);
    const auto& f = static_cast<const Fp16Cache&>(*cache_);
    const uint16_t* x = (s == 0 ? f.keys() : f.values()).as<uint16_t>() + f.layer_offset(l) / 2 + (size_t(h) * f.capacity() + p) * kD;
    for (uint32_t e = 0; e < kD; ++e) out[e] = ref::from_half_bits(x[e]);
  }

  // Row `r` of the forward that began at pos, for every query head.
  void check_output(uint32_t pos, uint32_t r) {
    const uint32_t n = pos + r + 1, G = kDims.group();
    std::vector<float> K(size_t(n) * kD), V(size_t(n) * kD), o(size_t(G) * kD);
    const bool prefill = len_ - pos > 1;
    double worst = 0;
    for (uint32_t l = 0; l < kDims.n_layer; ++l)
      for (uint32_t h = 0; h < kDims.n_kv; ++h) {
        for (uint32_t p = 0; p < n; ++p) {
          std::memcpy(&K[size_t(p) * kD], now_.row(l, 0, p, h), kD * sizeof(float));
          std::memcpy(&V[size_t(p) * kD], now_.row(l, 1, p, h), kD * sizeof(float));
        }
        const size_t first = (size_t(r) * kDims.n_head + h * G) * kD;
        ref::attention(drv_.qa[l].as<float>() + first, int(G), K.data(), V.data(), int(n), 1.0f, o.data());
        for (uint32_t g = 0; g < G; ++g) {
          float want[kD];
          if (rotated()) ref::unrotate(&o[g * kD], want);
          else std::memcpy(want, &o[g * kD], sizeof want);
          worst = std::max(worst, ref::rel_l2(drv_.at[l].as<float>() + first + g * kD, want, kD));
        }
      }
    (prefill ? worst_prefill : worst_decode) = std::max(prefill ? worst_prefill : worst_decode, worst);
    // The matrix units of prefill take their inputs in FP16.
    worst_now_ = std::max(worst_now_, worst / (prefill ? 2e-3 : 1e-4));
  }

  // A token that was just sealed: rescued rows hold it, codes come as close to
  // it as those of the CPU quantizer.
  void check_sealed(uint32_t p) {
    const QuantProfile& f = rkv_->profile();
    each_row(p, [&](uint32_t l, int s, uint32_t h, float* want) {
      float got[kD], x[kD];
      read(l, s, p, h, got);
      double off = 0, size = 0, most = 0;
      for (uint32_t e = 0; e < kD; ++e) {
        off += (double(got[e]) - want[e]) * (double(got[e]) - want[e]);
        size += double(want[e]) * want[e];
        most = std::max(most, std::fabs(double(want[e])));
      }
      if (rkv_->is_rescued(l, s, h, p)) {
        if (!f.pool8) wrong_ += std::memcmp(got, want, sizeof got) != 0;
        for (uint32_t e = 0; f.pool8 && e < kD; ++e) wrong_ += std::fabs(double(got[e]) - want[e]) > most * (0.501 / 127);
      } else {
        wrong_ += p < RKV_SINKS && f.pool();
        const bool centered = s == 0 && (f.center & 1u) != 0, lloyd = s == 0 ? f.klloyd : f.vlloyd;
        const float* mean = rkv_->key_mean(l) + size_t(h) * kD;
        for (uint32_t e = 0; e < kD; ++e) x[e] = want[e] - (centered ? mean[e] : 0.0f);
        const ref::Scale scale = f.scale(uint32_t(s));
        const int bits = s == 0 ? f.kbits : f.vbits;
        ref::Quantized q;
        if (f.planes()) {
          uint8_t c[kD];
          ref::quantize_nested(x, f.nested(uint32_t(s)), rkv_->code(l, s, h, p, c), scale, q);
        } else {
          ref::quantize(x, bits, lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform, scale, q);
        }
        wrong_ += std::sqrt(off) > 1.001 * q.err + 1e-3 * std::sqrt(size);
      }
      if (f.planes()) {
        Code& c = now_.code(l, s, p, h);
        c.bits = rkv_->code(l, s, h, p, c.c);
        longer += c.bits > (s == 0 ? f.kbits : f.vbits);
      }
      std::memcpy(want, got, sizeof got);
    });
  }

  KvCache *cache_, *other_;
  RescueKvCache* rkv_;  // cache_, if it is one
  Driver& drv_;
  const Inputs& in_;
  History now_;
  uint32_t len_ = 0;
  std::vector<Saved> saved_;
  long wrong_ = 0;
  double worst_now_ = 0;  // output error over what is allowed
};

// Budgets that leave room for more than the sinks at this small capacity.
std::vector<QuantProfile> profiles() {
  std::vector<QuantProfile> all;
  QuantProfile p = chosen();
  p.rho = 0.25;
  p.pool8 = true;
  all.push_back(p);  // the default, with a larger pool
  p.pool8 = false;
  p.kbits = 4;
  p.vbits = 2;
  all.push_back(p);
  p = chosen();
  p.trigger = RKV_TRIG_NONE;
  all.push_back(p);
  p = chosen();
  p.rho = 1.0;  // every token is rescued
  all.push_back(p);
  p = chosen();
  p.trigger = RKV_TRIG_RAND;
  p.rho = 0.4;
  p.rotate = false;
  p.center = 0;
  p.klloyd = p.vlloyd = true;
  all.push_back(p);
  p = chosen();
  p.rho = 0.15;
  p.pool8 = true;
  p.kbits = 4;
  p.vbits = 2;
  p.vunbiased = true;
  p.kmore = p.vmore = 2;
  p.spare = 0.7;
  p.key_weight = 1.4;
  all.push_back(p);
  p = chosen();  // no pool, and nothing spare: a full cache has the short codes only
  p.trigger = RKV_TRIG_NONE;
  p.vbits = 2;
  p.kmore = 4;
  p.vmore = 1;
  all.push_back(p);
  return all;
}

}  // namespace

TEST(cache_ops, random_sequences_match_a_copy) {
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 1024, 81);
  Driver drv(dev, al, kDims, kChunk);
  std::vector<std::unique_ptr<KvCache>> caches;  // two of each
  for (int i = 0; i < 2; ++i) caches.push_back(std::make_unique<Fp16Cache>(dev, al, kDims, kCap));
  for (const QuantProfile& p : profiles())
    for (int i = 0; i < 2; ++i) caches.push_back(std::make_unique<RescueKvCache>(dev, al, kDims, kCap, p, kChunk));
  long operations = 0, cuts = 0, restored = 0, refused = 0, moved = 0, longer = 0, shortened = 0;
  double decode = 0, prefill = 0;
  test::run_cases(
      ctx,
      [&](Rng& rng) -> std::string {
        const size_t kind = rng.u32() % (caches.size() / 2);
        Twin t(*caches[2 * kind], *caches[2 * kind + 1], drv, in);
        std::string wrong;
        const uint32_t steps = 4 + rng.u32() % 12;
        for (uint32_t i = 0; i < steps && wrong.empty(); ++i, ++operations) {
          const uint32_t room = kCap - t.len(), what = rng.u32() % 100;
          if (what < 30) {
            if (room > 0) t.append(rng, 1 + rng.u32() % std::min(room, kChunk));
          } else if (what < 50) {
            for (uint32_t k = std::min(room, 1 + rng.u32() % 24); k > 0; --k) t.append(rng, 1);
          } else if (what < 60) {
            t.save();
          } else if (what < 75) {
            t.restore(rng);
          } else if (what < 94) {
            // Mostly a little, as speculative decoding would; else anywhere.
            t.truncate(rng.u32() % 2 == 0 ? t.len() - rng.u32() % (std::min(t.len(), 70u) + 1) : rng.u32() % (t.len() + 1));
          } else if (what < 97) {
            t.move();
          } else {
            t.reset();
          }
          wrong = t.check();
          if (!wrong.empty()) wrong = "operation " + std::to_string(i) + ": " + wrong;
        }
        cuts += t.cuts;
        restored += t.restored;
        refused += t.refused;
        moved += t.moved;
        longer += t.longer;
        shortened += t.shortened;
        decode = std::max(decode, t.worst_decode);
        prefill = std::max(prefill, t.worst_prefill);
        return wrong;
      },
      200);
  ctx.metric("operations", double(operations));
  ctx.metric("sealed blocks taken back", double(cuts));
  ctx.metric("states restored", double(restored));
  ctx.metric("states refused, as they should be", double(refused));
  ctx.metric("moves to another cache", double(moved));
  ctx.metric("vectors sealed with further bits", double(longer));
  ctx.metric("vectors that lost some of them later", double(shortened));
  ctx.metric("worst rel L2 of a decode step vs CPU", decode);
  ctx.metric("worst rel L2 of a prefill chunk vs CPU", prefill);
}

TEST(cache_ops, cut_blocks_get_their_codes_back) {
  // The tokens left of a cut block are quantized a second time, from what the
  // first codes stood for. For uniform codes that is the same again.
  Device dev;
  Allocator al(dev);
  const uint32_t len = 700;
  const Inputs in(kDims, len, 82);
  Driver drv(dev, al, kDims, 256);
  for (const auto& [kbits, vbits] : {std::pair{3, 3}, {4, 2}, {2, 4}}) {
    QuantProfile p = chosen();
    p.trigger = RKV_TRIG_NONE;
    p.kbits = kbits;
    p.vbits = vbits;
    RescueKvCache c(dev, al, kDims, 1024, p, 256);
    drv.fill(c, in, len);
    long rows = 0, moved = 0;
    double worst = 0;
    for (uint32_t cut : {95u, 191u, 250u, 319u, 415u, 500u}) {
      const uint32_t from = cut / RKV_BLOCK * RKV_BLOCK;
      std::vector<float> before;
      float x[kD];
      auto rows_now = [&](auto fn) {
        for (uint32_t l = 0; l < kDims.n_layer; ++l)
          for (int s = 0; s < 2; ++s)
            for (uint32_t h = 0; h < kDims.n_kv; ++h)
              for (uint32_t t = from; t < cut; ++t) {
                c.lookup(l, s, h, t, x);
                fn();
              }
      };
      rows_now([&] { before.insert(before.end(), x, x + kD); });
      c.truncate(cut);
      CHECK(c.length() == cut && c.sealed() == from);
      drv.fill(c, in, len);
      size_t i = 0;
      rows_now([&] {
        const double e = ref::rel_l2(x, &before[i], kD);
        i += kD;
        ++rows;
        moved += e > 1e-3;
        worst = std::max(worst, e);
      });
    }
    const std::string tag = "K" + std::to_string(kbits) + "/V" + std::to_string(vbits) + ": ";
    ctx.metric(tag + "tokens sealed a second time", double(rows));
    ctx.metric(tag + "of them with other codes", double(moved));
    ctx.metric(tag + "largest relative change", worst);
    CHECK(moved <= rows / 200);
  }
}

TEST(cache_ops, truncation_counts_broken_vectors) {
  // A NaN leaves the count when its token does, and is counted again when a
  // block that was cut behind it is sealed again.
  Device dev;
  Allocator al(dev);
  Inputs in(kDims, 300, 83);
  for (uint32_t token : {40u, 100u, 200u}) in.k[1][(size_t(token) * kDims.n_kv + 1) * kD + 3] = NAN;
  Driver drv(dev, al, kDims, kChunk);
  for (const bool pool8 : {false, true}) {
    QuantProfile p = chosen();
    p.rho = 0.25;
    p.pool8 = pool8;
    RescueKvCache c(dev, al, kDims, kCap, p, kChunk);
    drv.fill(c, in, 300);
    CHECK(c.totals(0).nonfinite == 3 && c.totals(1).nonfinite == 0);
    c.truncate(110);
    CHECK(c.sealed() == 96 && c.totals(0).nonfinite == 1);
    drv.fill(c, in, 300);
    CHECK(c.totals(0).nonfinite == 3);
    c.truncate(20);
    CHECK(c.sealed() == 0 && c.totals(0).nonfinite == 0);
  }
}

TEST(cache_ops, bad_truncations_change_nothing) {
  Device dev;
  Allocator al(dev);
  const Inputs in(kDims, 200, 84);
  Driver drv(dev, al, kDims, kChunk);
  auto refused = [](KvCache& c, uint32_t n) {
    try {
      c.truncate(n);
    } catch (const Error&) {
      return true;
    }
    return false;
  };
  Fp16Cache a(dev, al, kDims, kCap);
  RescueKvCache b(dev, al, kDims, kCap, chosen(), kChunk);
  for (KvCache* c : {static_cast<KvCache*>(&a), static_cast<KvCache*>(&b)}) {
    drv.fill(*c, in, 150);
    CHECK(refused(*c, 151) && refused(*c, UINT32_MAX) && c->length() == 150);
    CHECK(!refused(*c, 150) && c->length() == 150);
    const std::vector<uint8_t> s = c->save();
    c->begin_forward(150, 1);  // never ends
    CHECK(refused(*c, 10));
    c->restore(s);
    CHECK(!refused(*c, 10) && c->length() == 10);
  }
}
