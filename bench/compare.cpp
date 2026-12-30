// rescuekv_eval compare: perplexity runs with intervals.
//
//   rescuekv_eval compare --in A_units.csv[,B_units.csv,...] --out FILE.csv [--base SPEC]
//     One line per text (a NAME_units.csv of `rescuekv_eval ppl`) and profile:
//     the change of the perplexity against the FP16 cache, the mean
//     KL(FP16 || profile) and the top-1 agreement, each with a 95% interval.
//     The intervals come from a circular block bootstrap in blocks of 1,024
//     tokens, since neighbouring tokens resemble each other. They describe
//     this text: how much the result would move with other pages of it.
//     A single token can decide a mean KL. kl_trim is the mean without the 1%
//     of the units of 128 tokens that differ most, for each profile its own.
//     With --base, also the differences from that profile, block by block on
//     the same tokens: its perplexity and mean KL subtracted.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bench_util.h"
#include "error.h"
#include "evaluation.h"
#include "machine.h"
#include "parse_num.h"
#include "stats.h"

namespace rkv::bench {

namespace {

constexpr size_t kBlockUnits = 1024 / kUnitTokens;

// The sums of one unit of a text under one profile.
struct Unit {
  uint32_t first = 0, tokens = 0;
  double nll = 0, kl = 0, same = 0;
};

struct Text {
  std::string name;
  std::vector<std::string> specs;  // in the order of the file
  std::map<std::string, std::vector<Unit>> units;
};

Text read_units(const std::string& path) {
  Text t;
  t.name = base_name(path);
  if (t.name.ends_with("_units.csv")) t.name.resize(t.name.size() - 10);
  for (const std::vector<std::string>& f : read_rows(path)) {
    if (f.size() != 6) fatal(path + " is not a file of perplexity units");
    if (!t.units.count(f[0])) t.specs.push_back(f[0]);
    t.units[f[0]].push_back({parse_int<uint32_t>(f[1], path, 1, UINT32_MAX), parse_int<uint32_t>(f[2], path, 1, UINT32_MAX),
                             parse_real(f[3], path, -1e18, 1e18), parse_real(f[4], path, -1e18, 1e18),
                             parse_real(f[5], path, 0, 1e18)});
  }
  if (!t.units.count("fp16")) fatal(path + " has no rows of the FP16 cache");
  const std::vector<Unit>& fp = t.units["fp16"];
  for (const auto& [spec, v] : t.units) {
    bool same = v.size() == fp.size();
    for (size_t i = 0; same && i < v.size(); ++i) same = v[i].first == fp[i].first && v[i].tokens == fp[i].tokens;
    if (!same) fatal(path + ": " + spec + " and fp16 do not cover the same tokens");
  }
  return t;
}

// sum(fn(unit)) / tokens over the drawn units.
template <class Fn>
Interval per_token(const std::vector<Unit>& like, Fn fn) {
  return bootstrap(like.size(), kBlockUnits, [&](const std::vector<uint32_t>& drawn) {
    double s = 0, n = 0;
    for (uint32_t i : drawn) {
      s += fn(i);
      n += like[i].tokens;
    }
    return s / n;
  });
}

// The mean KL without the worst 1% of the units, rounded up.
Interval trimmed_kl(const std::vector<Unit>& u) {
  const size_t cut = (u.size() + 99) / 100;
  return bootstrap(u.size(), kBlockUnits, [&](const std::vector<uint32_t>& drawn) {
    std::vector<std::pair<double, uint32_t>> v;
    v.reserve(drawn.size());
    for (uint32_t i : drawn) v.push_back({u[i].kl / u[i].tokens, i});
    std::nth_element(v.begin(), v.begin() + long(cut), v.end(), std::greater<>());
    double s = 0, n = 0;
    for (size_t i = cut; i < v.size(); ++i) {
      s += u[v[i].second].kl;
      n += u[v[i].second].tokens;
    }
    return n > 0 ? s / n : 0;
  });
}

// A difference of mean log-likelihoods as a change of the perplexity in percent.
Interval as_pct(const Interval& x) {
  auto f = [](double d) { return 100.0 * std::expm1(d); };
  return {f(x.point), f(x.lo), f(x.hi)};
}

}  // namespace

int run_compare(const ArgList& args) {
  const std::vector<std::string> in = split_list(args.need("in"));
  const std::string out = args.need("out"), base = args.str("base", "");
  args.check_used();
  std::vector<std::string> prov = {"rescuekv_eval compare, " + now_iso()};
  std::vector<Text> texts;
  for (const std::string& path : in) {
    texts.push_back(read_units(path));
    prov.push_back("from " + file_id(path).describe());
    if (!base.empty() && !texts.back().units.count(base)) fatal(path + " has no rows of " + base);
  }
  prov.push_back("95% intervals: circular block bootstrap in blocks of 1024 tokens, 10000 resamples; differences are paired, on the same tokens");
  if (!base.empty()) prov.push_back("vs_base: against " + base + "; negative: closer to FP16 than it");
  Csv csv(out, "", prov,
          "text,spec,tokens,ppl,ppl_change_pct,ppl_lo,ppl_hi,mean_kl,kl_lo,kl_hi,top1_pct,top1_lo,top1_hi,"
          "ppl_vs_base_pct,ppl_vs_base_lo,ppl_vs_base_hi,kl_vs_base,kl_vs_base_lo,kl_vs_base_hi,kl_trim,kl_trim_lo,kl_trim_hi");
  std::printf("%-12s %-30s %9s  %-26s %-28s %-8s %-24s%s\n", "text", "profile", "ppl", "change % [95%]", "mean KL [95%]", "trimmed", "top-1 % [95%]",
              base.empty() ? "" : "KL minus base [95%]");
  for (const Text& t : texts) {
    const std::vector<Unit>& fp = t.units.at("fp16");
    for (const std::string& spec : t.specs) {
      const std::vector<Unit>& u = t.units.at(spec);
      double n = 0, nll = 0;
      for (const Unit& x : u) {
        n += x.tokens;
        nll += x.nll;
      }
      const Interval dp = as_pct(per_token(fp, [&](size_t i) { return u[i].nll - fp[i].nll; })),
                     kl = per_token(fp, [&](size_t i) { return u[i].kl; }), trim = trimmed_kl(u),
                     top = per_token(fp, [&](size_t i) { return 100.0 * u[i].same; });
      Interval bp, bk;
      if (!base.empty()) {
        const std::vector<Unit>& b = t.units.at(base);
        bp = as_pct(per_token(fp, [&](size_t i) { return u[i].nll - b[i].nll; }));
        bk = per_token(fp, [&](size_t i) { return u[i].kl - b[i].kl; });
      }
      std::printf("%-12s %-30s %9.4f  %+6.3f [%+6.3f, %+6.3f]  %.5f [%.5f, %.5f]  %.5f  %5.2f [%5.2f, %5.2f]", t.name.c_str(), spec.c_str(),
                  std::exp(nll / n), dp.point, dp.lo, dp.hi, kl.point, kl.lo, kl.hi, trim.point, top.point, top.lo, top.hi);
      if (!base.empty()) std::printf("  %+.5f [%+.5f, %+.5f]", bk.point, bk.lo, bk.hi);
      std::printf("\n");
      csv.row("%s,%s,%.0f,%.6f,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f", t.name.c_str(),
              spec.c_str(), n, std::exp(nll / n), dp.point, dp.lo, dp.hi, kl.point, kl.lo, kl.hi, top.point, top.lo, top.hi, bp.point, bp.lo,
              bp.hi, bk.point, bk.lo, bk.hi, trim.point, trim.lo, trim.hi);
    }
  }
  return 0;
}

}  // namespace rkv::bench
