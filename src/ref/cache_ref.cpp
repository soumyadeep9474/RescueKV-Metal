#include "cache_ref.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace rkv::ref {

void StreamCache::init(int heads, int capacity, StreamFormat f, uint32_t pool_slots, bool int8_pool) {
  H = heads;
  T = capacity;
  fmt = f;
  slots = pool_slots;
  pool8 = int8_pool;
  codes.assign(static_cast<size_t>(H) * T * cb(), 0);
  scale.assign(static_cast<size_t>(H) * T, 0);
  dir.assign(static_cast<size_t>(H) * (T / kBlock) * 2, 0);
  pool.assign(pool8 ? 0 : static_cast<size_t>(slots) * kD, 0);
  pool_q.assign(pool8 ? static_cast<size_t>(slots) * kD : 0, 0);
  pool_s.assign(pool8 ? slots : 0, 0);
  mu.clear();
  counters = RkvCounters{};
}

int hist_bin(float metric, const RkvTau& tau) {
  if (!(metric > 0)) return 0;
  float b = std::floor((std::log2(metric) - tau.hist_lo) * tau.hist_bpo);
  return static_cast<int>(std::clamp(b, 0.0f, static_cast<float>(kHistBins - 1)));
}

bool decide_rescue(Trigger trig, float metric, const RkvTau& tau, uint32_t layer, uint32_t head, uint32_t token) {
  switch (trig) {
    case Trigger::None: return false;
    case Trigger::L2: return metric > tau.tau;
    case Trigger::SmallNorm: return layer >= 2 && metric < tau.tau;
    case Trigger::Random: return rkv_hash(layer, head, token) < tau.rnd_thr;
  }
  return false;
}

void seal_block(StreamCache& c, Stream s, int h, int b, const uint16_t* src, const float* knorm,
                const SealParams& p, float* errs) {
  const int cb = c.cb();
  uint32_t mask = 0;
  for (int t = 0; t < kBlock; ++t) {
    const uint32_t i = static_cast<uint32_t>(kBlock * b + t);
    float x[kD];
    for (int e = 0; e < kD; ++e) x[e] = from_half_bits(src[t * kD + e]);
    if (!c.mu.empty())
      for (int e = 0; e < kD; ++e) x[e] -= c.mu[static_cast<size_t>(h) * kD + e];
    Quantized q;
    quantize(x, c.fmt.bits, c.fmt.levels, s, q);
    if (errs) errs[t] = q.err;
    const float metric = (p.trigger == Trigger::SmallNorm) ? knorm[t] : q.err;
    const bool sink = p.protect_sinks && i < static_cast<uint32_t>(kSinks);
    if (!sink) c.counters.hist[hist_bin(metric, p.tau)] += 1;
    if (p.stats_only) continue;
    const size_t at = static_cast<size_t>(h) * c.T + i;
    pack(q.codes, c.fmt.bits, &c.codes[at * cb]);
    c.scale[at] = q.scale_bits;
    if (sink || decide_rescue(p.trigger, metric, p.tau, p.layer, static_cast<uint32_t>(h), i)) mask |= 1u << t;
  }
  if (p.stats_only) return;

  uint32_t base = 0;
  const uint32_t cnt = static_cast<uint32_t>(std::popcount(mask));
  if (cnt > 0) {
    base = c.counters.next;
    c.counters.next += cnt;
    if (base + cnt > c.slots) {
      const uint32_t keep = c.slots > base ? c.slots - base : 0;
      uint32_t m = mask, kept = 0;
      for (uint32_t k = 0; k < keep; ++k) {
        uint32_t low = m & (~m + 1u);
        kept |= low;
        m ^= low;
      }
      c.counters.overflow += cnt - keep;
      mask = kept;
    }
    c.counters.rescued += static_cast<uint32_t>(std::popcount(mask));
  }
  c.counters.sealed += kBlock;
  const size_t d = (static_cast<size_t>(h) * (c.T / kBlock) + b) * 2;
  c.dir[d] = mask;
  c.dir[d + 1] = base;
  for (int t = 0; t < kBlock; ++t) {
    const uint32_t bit = 1u << t;
    if (!(mask & bit)) continue;
    const uint32_t slot = base + static_cast<uint32_t>(std::popcount(mask & (bit - 1)));
    if (c.pool8) quantize_row8(src + t * kD, &c.pool_q[static_cast<size_t>(slot) * kD], &c.pool_s[slot]);
    else std::memcpy(&c.pool[static_cast<size_t>(slot) * kD], src + t * kD, kD * sizeof(uint16_t));
  }
}

bool is_rescued(const StreamCache& c, int h, int t) {
  const size_t d = (static_cast<size_t>(h) * (c.T / kBlock) + t / kBlock) * 2;
  return (c.dir[d] >> (t % kBlock)) & 1u;
}

void lookup(const StreamCache& c, int h, int t, float* out) {
  const size_t d = (static_cast<size_t>(h) * (c.T / kBlock) + t / kBlock) * 2;
  const uint32_t mask = c.dir[d], base = c.dir[d + 1], bit = 1u << (t % kBlock);
  if (mask & bit) {
    const uint32_t slot = base + static_cast<uint32_t>(std::popcount(mask & (bit - 1)));
    if (c.pool8) dequantize_row8(&c.pool_q[static_cast<size_t>(slot) * kD], c.pool_s[slot], out);
    else for (int e = 0; e < kD; ++e) out[e] = from_half_bits(c.pool[static_cast<size_t>(slot) * kD + e]);
    return;
  }
  const size_t at = static_cast<size_t>(h) * c.T + t;
  uint8_t codes[kD];
  unpack(&c.codes[at * c.cb()], c.fmt.bits, codes);
  dequantize(codes, from_half_bits(c.scale[at]), c.fmt.bits, c.fmt.levels, out);
  if (!c.mu.empty())
    for (int e = 0; e < kD; ++e) out[e] += c.mu[static_cast<size_t>(h) * kD + e];
}

float quantile_from_hist(const uint32_t* hist, const RkvTau& tau, double frac, bool from_top) {
  double total = 0;
  for (int i = 0; i < kHistBins; ++i) total += hist[i];
  if (total <= 0 || frac <= 0) return from_top ? INFINITY : 0.0f;
  const double target = frac * total;
  double cum = 0;
  for (int k = 0; k < kHistBins; ++k) {
    const int bin = from_top ? kHistBins - 1 - k : k;
    const double n = hist[bin];
    if (n > 0 && cum + n >= target) {
      const double f = (target - cum) / n;  // share of this bin to take
      const double pos = from_top ? bin + 1 - f : bin + f;
      return static_cast<float>(std::exp2(tau.hist_lo + pos / tau.hist_bpo));
    }
    cum += n;
  }
  return from_top ? 0.0f : INFINITY;
}

void attention(const float* q, int G, const float* k, const float* v, int n, float scale, float* out) {
  std::vector<double> s(static_cast<size_t>(n));
  for (int g = 0; g < G; ++g) {
    double mx = -1e300;
    for (int t = 0; t < n; ++t) {
      double d = 0;
      for (int e = 0; e < kD; ++e) d += static_cast<double>(q[g * kD + e]) * k[static_cast<size_t>(t) * kD + e];
      s[t] = d * scale;
      mx = std::max(mx, s[t]);
    }
    double sum = 0;
    double acc[kD] = {};
    for (int t = 0; t < n; ++t) {
      const double w = std::exp(s[t] - mx);
      sum += w;
      for (int e = 0; e < kD; ++e) acc[e] += w * v[static_cast<size_t>(t) * kD + e];
    }
    for (int e = 0; e < kD; ++e) out[g * kD + e] = static_cast<float>(n > 0 ? acc[e] / sum : 0.0);
  }
}

double rel_l2(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    num += d * d;
    den += static_cast<double>(b[i]) * b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

}  // namespace rkv::ref
