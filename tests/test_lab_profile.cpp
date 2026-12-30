// Experimental profiles: their spelling, the size of the packed cache they
// stand for, and which rows stay exact.
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../bench/lab_profile.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using namespace rkv::bench;
using rkv::test::Rng;

namespace {

LabProfile lab(const std::string& spec) {
  LabProfile p;
  if (!parse_lab(spec, p)) throw std::runtime_error(spec + " is no lab profile");
  return p;
}

bool refused(const std::string& spec) {
  try {
    LabProfile p;
    parse_lab(spec, p);
    return false;
  } catch (const std::exception&) {
    return true;
  }
}

const ModelDims kQwen4B{36, 32, 8, 128};

}  // namespace

TEST(lab, specs) {
  LabProfile p;
  CHECK(!parse_lab("k3-v3-rot-none", p) && !parse_lab("fp16", p));
  p = lab("lab:k3-v3-rot-none-ctrk+top5+int8+model+scaled");
  CHECK(p.format == LabProfile::Format::Rescue && p.q.kbits == 3 && p.q.rotate && p.q.center == 1 && p.q.pool8 && !p.q.pool());
  CHECK(p.keep == LabProfile::Keep::Rows && p.share[0] == 0.05 && p.share[1] == 0.05 && p.window == 64);
  CHECK(p.scope == LabProfile::Scope::Model && p.score == LabProfile::Score::Scaled);
  p = lab("lab:kivi2+w1472");
  CHECK(p.format == LabProfile::Format::Kivi && p.q.kbits == 2 && p.q.vbits == 2 && p.window == 1472);
  p = lab("lab:int4g32");
  CHECK(p.format == LabProfile::Format::Affine && p.q.kbits == 4 && p.keep == LabProfile::Keep::None);
  p = lab("lab:k3-v3-rot-none-ctrk+pairs2.74");
  CHECK(p.keep == LabProfile::Keep::Pairs && std::fabs(p.share[0] - 0.0274) < 1e-12);
  p = lab("lab:k3-v3-rot-none-ctrk+ktop3+vtop7+new2+elastic");
  CHECK(p.keep == LabProfile::Keep::Rows && p.share[0] == 0.03 && p.share[1] == 0.07 && p.newest == 0.02 && p.free == LabProfile::Free::Rows);
  CHECK(lab("lab:k3-v3-rot-none-ctrk+elasticnew").free == LabProfile::Free::Newest);
  p = lab("lab:k3-v3-rot-none-ctrk+top1+int8+nest65+step0.63+planeskvk");
  CHECK(p.nested && p.planes == 0.65 && p.free == LabProfile::Free::Planes && p.order == "kvk" && p.step[0] == 0.63 && p.step[1] == 0.63 && !p.oldest);
  p = lab("lab:k3-v3-rot-none-ctrk+nest100+vbase2+kstep0.6");
  CHECK(p.nest(0).base == 3 && p.nest(0).step == 0.6f && p.nest(1).base == 2 && p.nest(1).step == 2 * RKV_STEP3);
  p = lab("lab:k3-v3-rot-none-ctrk+nest0+kbase2+steady+oldest");
  CHECK(p.nested && p.planes == 0 && p.free == LabProfile::Free::Nothing && p.oldest && p.nest(0).base == 2 && p.nest(1).base == 3);
  p = lab("lab:k4-v2-rot-none-ctrk+top5+int8");
  CHECK(p.q.kbits == 4 && p.q.vbits == 2 && !p.nested);
  p = lab("lab:k3-v3-rot-none-ctrk+onlyk");
  CHECK(p.only_layer == -1 && p.only_stream == 0 && p.touches(0, 0) && p.touches(35, 0) && !p.touches(0, 1) && !p.touches(35, 1));
  p = lab("lab:k3-v3-rot-none-ctrk+onlyv7");
  CHECK(p.touches(7, 1) && !p.touches(7, 0) && !p.touches(6, 1));
  p = lab("lab:k3-v3-rot-none-ctrk+only12");
  CHECK(p.touches(12, 0) && p.touches(12, 1) && !p.touches(0, 0));
  CHECK(p.full[0] == 1 && p.full[1] == 0);
  p = lab("lab:k3-v3-rot-none-ctrk+vfull1+kfull0.5");
  CHECK(p.full[0] == 0.5 && p.full[1] == 1);
  p = lab("lab:k3-v3-rot-none-ctrk+skipk0+skip4");
  CHECK(!p.touches(0, 0) && p.touches(0, 1) && !p.touches(4, 0) && !p.touches(4, 1) && p.touches(5, 0));
  p = lab("lab:k3-v3-rot-none-ctrk+nest40+err2.5");
  CHECK(p.nested && p.by_error == 2.5 && p.sinks == RKV_SINKS);
  CHECK(lab("lab:k3-v3-rot-none-ctrk+top5+sinks4").sinks == 4 && !p.rope_mean());
  p = lab("lab:k3-v3-rot-none-ctrk+turn+aim+top5+seen0.25");
  CHECK(p.turn && p.aim == 1 && p.seen == 0.25 && p.plane_seen == 0 && p.rope_mean());
  p = lab("lab:k3-v3-rot-none+aimall+nest40+err1+pseen0.5");
  CHECK(!p.turn && p.aim == 2 && p.seen == 0 && p.plane_seen == 0.5 && p.rope_mean());
  for (const char* bad : {"lab:", "lab:fp16", "lab:k3-v3-rot-l2-5", "lab:kivi", "lab:kivi9", "lab:int4g32+top5", "lab:k3-v3-rot-none+top",
                          "lab:k3-v3-rot-none+topfive", "lab:k3-v3-rot-none+top101", "lab:k3-v3-rot-none+what", "lab:kivi2+w32",
                          "lab:k3-v3-rot-none+elastic", "lab:int4g32+elasticnew", "lab:kivi2+new5", "lab:k3-v3-rot-none+base2",
                          "lab:k3-v3-rot-none+step0.6", "lab:k3-v3-rot-none+steady", "lab:k3-v3-rot-none+nest5+elasticnew",
                          "lab:k3lm-v3-rot-none+nest5", "lab:k3-v3-rot-none+nest5+planeskx", "lab:k3-v3-rot-none+nest5+planeskkkkk",
                          "lab:k3-v3-rot-none+err1", "lab:k3-v3-rot-none+nest5+err1+oldest", "lab:k3-v3-rot-none+nest5+blk", "lab:k3-v3-rot-none+nest5+fade1",
                          "lab:kivi2+nest5", "lab:kivi2+skip1", "lab:k3-v3-rot-none+skip", "lab:k3-v3-rot-none+skipk", "lab:kivi2+vfull1",
                          "lab:k3-v3-rot-none+vfull3", "lab:k3-v3-rot-none+nest40+first10", "lab:k3-v3-rot-none+sinks0",
                          "lab:k3-v3-rot-none+top5+sinks", "lab:k3-v3-rot-none+turn", "lab:int4g32+aim", "lab:k3-v3-rot-none+aimall",
                          "lab:k3-v3-rot-none+seen1", "lab:k3-v3-rot-none+nest40+pseen1"})
    CHECK_MSG(refused(bad), "%s was accepted", bad);
}

// The accounting must agree with what the real cache allocates where both exist.
TEST(lab, sizes_match_the_real_cache) {
  for (uint32_t cap : {4096u, 32768u}) {
    QuantProfile q;
    q.trigger = RKV_TRIG_NONE;
    q.rho = 0;
    q.center = 1;
    CHECK(lab_bytes(lab("lab:k3-v3-rot-none-ctrk"), kQwen4B, cap, 512) == rescue_layout(kQwen4B, cap, q, 512).cache_bytes());
    q.trigger = RKV_TRIG_L2;
    q.rho = 0.05;
    q.pool8 = true;
    const RescueLayout l = rescue_layout(kQwen4B, cap, q, 512);
    // One score of 2 bytes per row on top; the real pool is padded to 256 bytes per layer.
    const int64_t more = int64_t(lab_bytes(lab("lab:k3-v3-rot-none-ctrk+top5+int8"), kQwen4B, cap, 512)) - int64_t(l.cache_bytes());
    const int64_t scores = int64_t(36) * 2 * l.slots * 2;
    CHECK_MSG(more <= scores && more > scores - 36 * 256, "%lld bytes more, expected %lld", (long long)more, (long long)scores);
    // Sharing among more heads changes the size by rounding only.
    for (const char* scope : {"+head", "+layer", "+model"}) {
      const double a = double(lab_bytes(lab("lab:k3-v3-rot-none-ctrk+top5+int8"), kQwen4B, cap, 512)),
                   b = double(lab_bytes(lab(std::string("lab:k3-v3-rot-none-ctrk+top5+int8") + scope), kQwen4B, cap, 512));
      CHECK(std::fabs(a / b - 1) < 1e-3);
    }
  }
  // What waits in the memory of later codes is free. Rows of the newest tokens take their place, 130 bytes each.
  const std::string top = "lab:k3-v3-rot-none-ctrk+top5+int8";
  const uint64_t plain = lab_bytes(lab(top), kQwen4B, 32768, 512);
  CHECK(lab_bytes(lab(top + "+elastic"), kQwen4B, 32768, 512) == plain && lab_bytes(lab(top + "+elasticnew"), kQwen4B, 32768, 512) == plain);
  CHECK(lab_bytes(lab(top + "+new2"), kQwen4B, 32768, 512) - plain == uint64_t(2) * 36 * 8 * 130 * uint64_t(0.02 * lab_sealed(32768, 64)));
  // Bits per element of the sealed part: int4 in groups of 32 takes 5, KIVI at 2 bits takes 3.
  auto bits = [](const std::string& spec, uint32_t cap) {
    const LabProfile p = lab(spec);
    const double T = lab_sealed(cap, p.window), hot = 2.0 * 36 * 8 * p.window * 256 + 2.0 * 8 * (512 + 64) * 256;
    return (double(lab_bytes(p, kQwen4B, cap, 512)) - hot) * 8 / (2.0 * 36 * 8 * T * 128);
  };
  CHECK(std::fabs(bits("lab:int4g32", 32768) - 5) < 1e-9);
  CHECK(std::fabs(bits("lab:kivi2", 32768) - 3) < 1e-9);
  CHECK(std::fabs(bits("lab:kivi2+w1472", 32768) - 3) < 1e-9);
}

TEST(lab, window) {
  for (uint32_t len = 0; len < 400; ++len) CHECK(lab_sealed(len, 64) == sealed_after(len));
  CHECK(lab_sealed(1471, 1472) == 0 && lab_sealed(1472, 1472) == 32 && lab_sealed(1503, 1472) == 32 && lab_sealed(1504, 1472) == 64);
}

// Fed block by block, the rows kept are at every length the best ones of all
// tokens so far: nothing is lost by choosing as the text comes in.
TEST(lab, keeps_the_best_rows_of_the_whole_text) {
  const ModelDims d{3, 8, 2, 128};
  const uint32_t T = 640, L = 3, H = 2;
  test::Rng rng(11);
  std::vector<Measured> all(size_t(L) * 2 * H * T);
  for (Measured& m : all) m = {float(std::exp(rng.gauss())), float(1 + rng.uniform())};
  for (int i = 0; i < 300; ++i) all[rng.u32() % all.size()].err2 = 0.5f;  // equal scores
  all[size_t(T) * 3 + 200].err2 = INFINITY;
  for (const char* spec : {"+top5", "+top5+head", "+top5+layer", "+top20+model", "+top5+rel", "+pairs5", "+top5+model+scaled", "+top100",
                           "+ktop3+vtop9", "+top5+elastic", "+top5+elastic+int8", "+top5+elastic+model+int8", "+pairs5+elastic+int8",
                           "+top5+sinks0", "+top5+sinks100"}) {
    const LabProfile p = lab(std::string("lab:k3-v3-rot-none-ctrk") + spec);
    Keeper k(p, d, T + 32);
    CHECK(k.most_sealed() == T);
    std::set<uint32_t> gone;
    uint32_t at = 0;
    for (uint32_t n : {64u, 32u, 32u, 128u, 256u, 128u}) {
      std::vector<Measured> m;
      for (uint32_t row = 0; row < L * 2 * H; ++row)
        for (uint32_t i = 0; i < n; ++i) m.push_back(all[size_t(row) * T + at + i]);
      for (uint32_t r : k.add(at, n, m.data())) CHECK(gone.insert(r).second);  // a row leaves once
      at += n;
      // Per scope: the rows of all tokens so far, best first.
      const bool pairs = p.keep == LabProfile::Keep::Pairs;
      std::vector<std::vector<std::pair<double, uint32_t>>> scope(L * 2 * H);
      double mean[L * 2] = {}, count[L * 2] = {};
      for (uint32_t ls = 0; ls < L * 2; ++ls)
        for (uint32_t h = 0; h < H; ++h)
          for (uint32_t t = p.sinks; t < at; ++t)
            if (const float e = all[(size_t(ls) * H + h) * T + t].err2; std::isfinite(e)) mean[ls] += e, count[ls] += 1;
      for (uint32_t ls = 0; ls < L * 2; ++ls)
        for (uint32_t h = 0; h < H; ++h)
          for (uint32_t t = 0; t < at; ++t) {
            auto value = [&](uint32_t x) {
              const Measured& e = all[(size_t(x) * H + h) * T + t];
              if (t < p.sinks || !std::isfinite(e.err2)) return double(INFINITY);
              const double w = count[x] / mean[x];
              return p.score == LabProfile::Score::Relative ? double(e.err2 / e.norm2) : p.score == LabProfile::Score::Scaled || pairs ? e.err2 * w : double(e.err2);
            };
            if (pairs && ls % 2 == 1) continue;
            const uint32_t s = pairs || p.scope == LabProfile::Scope::Head ? ls * H + h
                               : p.scope == LabProfile::Scope::Stream      ? ls
                               : p.scope == LabProfile::Scope::Layer       ? ls / 2
                                                                           : 0;
            scope[s].push_back({pairs ? value(ls) + value(ls + 1) : value(ls), k.row(ls / 2, ls % 2, h, t)});
          }
      const bool fixed = p.score != LabProfile::Score::Scaled && !pairs;  // else the weights change with the text
      for (auto& v : scope) {
        if (v.empty()) continue;
        const size_t room = k.room(v[0].second / (T + 32) / H % 2, at);
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        size_t kept = 0;
        for (size_t i = 0; i < v.size(); ++i) {
          kept += k.kept(v[i].second);
          if (fixed) CHECK(k.kept(v[i].second) == (i < room));
          if (std::isinf(v[i].first)) CHECK(k.kept(v[i].second) || i >= room);  // the first tokens and broken rows, as far as they fit
          CHECK(k.kept(v[i].second) != (gone.count(v[i].second) > 0));
          if (pairs) CHECK(k.kept(v[i].second) == k.kept(v[i].second + H * (T + 32)));
        }
        CHECK(kept == std::min(room, v.size()));
      }
    }
  }
}

// Extra bits: never more than there is memory for, all of it used while some
// token could use more, gone for good once they are gone, the newest tokens
// and the first planes of the order before others.
TEST(lab, planes) {
  const uint32_t cap = 1024;
  const ModelDims d{3, 8, 2, 128};
  for (const char* spec : {"+nest50", "+nest0", "+nest65+planeskkvv", "+nest30+steady", "+nest0+base2+planeskvkvkkvv", "+nest40+oldest"}) {
    const LabProfile p = lab(std::string("lab:k3-v3-rot-none-ctrk") + spec);
    Planes planes(p, d, cap);
    const Keeper k(p, d, cap);  // for the numbers of the rows
    const uint32_t T = lab_sealed(cap, 64), wanted = uint32_t(p.order.size());
    std::vector<uint8_t> last[2];
    for (uint32_t sealed = 32; sealed <= T; sealed += 32) {
      const std::vector<uint32_t> shorter = planes.add(sealed - 32, 32, nullptr);
      const uint64_t room = planes.room(sealed);
      uint64_t used = 0;
      size_t lost = 0;
      for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t base = uint32_t(p.nest(s).base);
        std::vector<uint8_t> now(sealed);
        for (uint32_t t = 0; t < sealed; ++t) {
          now[t] = uint8_t(planes.bits(k.row(0, s, 0, t)));
          for (uint32_t l = 0; l < 3; ++l) CHECK(planes.bits(k.row(l, s, l % 2, t)) == now[t]);
          CHECK(now[t] >= base && now[t] <= 7);
          if (t < last[s].size()) CHECK(now[t] <= last[s][t]);
          if (t < last[s].size()) lost += now[t] < last[s][t];
          if (t > 0 && !p.oldest) CHECK(now[t] >= now[t - 1]);
          used += now[t] - base;
        }
        last[s] = now;
      }
      CHECK(shorter.size() == lost * 3 * 2);
      for (const uint32_t r : shorter) CHECK(r % cap < sealed - 32);
      if (!p.oldest) CHECK_MSG(used == std::min<uint64_t>(room, uint64_t(wanted) * sealed), "%s: %llu planes at %u tokens, room for %llu", spec,
                               (unsigned long long)used, sealed, (unsigned long long)room);
      else CHECK(used <= room);
    }
  }
  // While the cache is no fuller than 6 / 7, every Key has a fourth bit.
  const LabProfile plain = lab("lab:k3-v3-rot-none-ctrk+nest0");
  Planes planes(plain, d, 32768);
  const Keeper k(plain, d, 32768);
  const uint32_t T = lab_sealed(32768, 64);
  planes.add(0, T * 6 / 7 / 32 * 32, nullptr);
  CHECK(planes.bits(k.row(1, 0, 1, 0)) == 4 && planes.bits(k.row(1, 1, 1, 0)) == 3 && planes.bits(k.row(1, 1, 1, 1000)) == 3);
  // The size counts the room of a full cache.
  const uint64_t with = lab_bytes(lab("lab:k3-v3-rot-none-ctrk+nest65"), kQwen4B, 32768, 512),
                 without = lab_bytes(lab("lab:k3-v3-rot-none-ctrk"), kQwen4B, 32768, 512);
  CHECK(with - without == uint64_t(36) * 8 * uint64_t(0.65 * T + 0.5) * 16 + T / 32 * 16);
}

// Extra bits by error: handed out at once, they are the ones that take away
// the most squared error, that of old tokens counting less if the profile says
// so. In turn, they never exceed the room, use it, and only ever go away.
TEST(lab, planes_by_error) {
  const uint32_t cap = 512, L = 2, H = 3;
  const ModelDims d{L, 12, H, 128};
  Rng rng(9);
  const uint32_t T = lab_sealed(cap, 64);
  std::vector<Measured> all(size_t(L) * 2 * H * T);
  for (Measured& x : all) x = {float(std::exp(0.8 * rng.gauss())), 1.0f};
  const double kw = 2;
  const LabProfile p = lab("lab:k3-v3-rot-none-ctrk+nest70+err2+steady");
  const Keeper k(p, d, cap);
  auto value = [&](uint32_t s, int j) {
    auto e2 = [&](int b) { return std::pow(ref::nested_error(p.nest(s), b, p.full[s]), 2); };
    return (e2(3 + j) - e2(4 + j)) / e2(3);
  };
  CHECK(value(0, 0) > 0.6 && value(0, 0) < 0.7 && value(0, 1) < value(0, 0) / 3);
  for (const double fade : {0.0, 1.0}) {
    Planes planes(fade == 0 ? p : lab(p.spec + "+fade1"), d, cap);
    CHECK(planes.add(0, T, all.data()).empty());
    for (uint32_t l = 0; l < L; ++l) {
      std::vector<double> v;
      double mean[2] = {}, got = 0;
      size_t used = 0;
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t i = 0; i < H * T; ++i) mean[s] += all[((l * 2 + s) * H) * T + i].err2 / (H * T);
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < H; ++h)
          for (uint32_t t = 0; t < T; ++t) {
            const double e = all[((l * 2 + s) * H + h) * T + t].err2 / mean[s] * (s == 0 ? kw : 1) * std::pow(T - t / 32 * 32, -fade);
            for (int j = 0; j < 4; ++j) {
              v.push_back(e * value(s, j));
              if (planes.bits(k.row(l, s, h, t)) > uint32_t(3 + j)) got += v.back(), ++used;
            }
          }
      std::sort(v.rbegin(), v.rend());
      const uint64_t places = planes.room(T) * H;
      double best = 0;
      for (uint64_t i = 0; i < places; ++i) best += v[i];
      CHECK(used == places && std::fabs(got / best - 1) < 1e-5);
    }
  }
  {
    // More of them for layer 0, taken from the others.
    Planes even(p, d, cap), other(lab(p.spec + "+first50"), d, cap);
    even.add(0, T, all.data());
    other.add(0, T, all.data());
    int64_t extra[L] = {};
    for (uint32_t l = 0; l < L; ++l)
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < H; ++h)
          for (uint32_t t = 0; t < T; ++t) extra[l] += int64_t(other.bits(k.row(l, s, h, t))) - int64_t(even.bits(k.row(l, s, h, t)));
    CHECK(extra[0] == int64_t(T) * H / 2 && extra[1] == -extra[0]);
  }
  for (const char* spec : {"lab:k3-v3-rot-none-ctrk+nest70+err2", "lab:k3-v3-rot-none-ctrk+top2+nest10+err0.5",
                           "lab:k3-v3-rot-none-ctrk+nest70+err2+blk", "lab:k3-v3-rot-none-ctrk+nest70+err2+fade1+steady"}) {
    const LabProfile q = lab(spec);
    Planes planes(q, d, cap);
    std::vector<uint8_t> last(size_t(L) * 2 * H * cap, 7);
    for (uint32_t from = 0; from < T; from += 32) {
      std::vector<Measured> m;
      for (size_t c = 0; c < size_t(L) * 2 * H; ++c) m.insert(m.end(), all.begin() + long(c * T + from), all.begin() + long(c * T + from + 32));
      const std::vector<uint32_t> shorter = planes.add(from, 32, m.data());
      std::set<uint32_t> lost(shorter.begin(), shorter.end());
      CHECK(lost.size() == shorter.size());
      for (uint32_t l = 0; l < L; ++l) {
        uint64_t used = 0, most = 0;
        for (uint32_t s = 0; s < 2; ++s)
          for (uint32_t h = 0; h < H; ++h)
            for (uint32_t t = 0; t < from + 32; ++t) {
              const uint32_t r = k.row(l, s, h, t), b = planes.bits(r);
              const bool exact = q.keep != LabProfile::Keep::None && t < q.sinks;
              CHECK(b >= 3 && b <= (exact ? 3u : 7u) && b <= last[r]);
              if (t < from) CHECK((b < last[r]) == (lost.count(r) > 0));
              used += b - 3;
              most += exact ? 0 : 4;
              last[r] = uint8_t(b);
            }
        const uint64_t places = planes.room(from + 32) * H;
        // The mean errors move while the text goes on, so a plane given up
        // earlier can be missed later: a few places may stay empty. Of whole
        // blocks, less than one more.
        CHECK(used <= places && double(used) + (q.by_block ? 32 : 0) >= 0.98 * double(std::min(places, most)));
        for (uint32_t r = k.row(l, 0, 0, 0); q.by_block && r < k.row(l, 1, H - 1, 0) + from + 32; r += 32)
          for (uint32_t i = 1; i < 32 && r % cap < from + 32; ++i) CHECK(planes.bits(r + i) == planes.bits(r));
      }
    }
  }
}

// The newest tokens keep all their rows; the others compete as before. With an
// elastic window, everything is exact until the codes need the memory.
TEST(lab, keeps_the_newest_tokens) {
  const ModelDims d{2, 8, 2, 128};
  const uint32_t T = 640, L = 2, H = 2;
  test::Rng rng(12);
  for (const char* spec : {"+new10", "+top5+new10", "+elasticnew+int8", "+top5+elasticnew+int8", "+pairs5+new5+elasticnew"}) {
    const LabProfile p = lab(std::string("lab:k3-v3-rot-none-ctrk") + spec);
    Keeper k(p, d, T + 32);
    std::set<uint32_t> gone;
    uint32_t before = 0;
    for (uint32_t at = 0; at < T; at += 32) {
      std::vector<Measured> m(size_t(L) * 2 * H * 32);
      for (Measured& x : m) x = {float(std::exp(rng.gauss())), 1.0f};
      for (uint32_t r : k.add(at, 32, m.data())) CHECK(gone.insert(r).second);
      const uint32_t sealed = at + 32, newest = std::min(sealed, k.newest(sealed)), from = sealed - newest;
      CHECK(from >= before);
      before = from;
      size_t kept[2] = {0, 0};
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t l = 0; l < L; ++l)
          for (uint32_t h = 0; h < H; ++h)
            for (uint32_t t = 0; t < sealed; ++t) {
              const bool here = k.kept(k.row(l, s, h, t));
              CHECK(here != (gone.count(k.row(l, s, h, t)) > 0) && (here || t < from));
              kept[s] += here && t < from;
            }
      const bool pairs = p.keep == LabProfile::Keep::Pairs;
      const uint64_t scopes = pairs ? L * H : L, most = pairs ? from : from * H;  // per stream
      for (uint32_t s = 0; s < 2; ++s) CHECK(kept[s] == scopes * std::min<uint64_t>(k.room(s, sealed), most));
    }
    // 3 + 3 bits against 2 x 130 bytes per token.
    if (p.free == LabProfile::Free::Newest && p.q.pool8 && p.newest == 0)
      CHECK(k.newest(T) == 0 && k.newest(0) == T * 96 / 260 && k.newest(T / 2) == T / 2 * 96 / 260);
  }
}
