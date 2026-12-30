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

uint16_t rescue_key(Trigger trig, float metric, const RkvTau& tau, uint32_t layer, uint32_t head, uint32_t token) {
  switch (trig) {
    case Trigger::None: return 0;
    case Trigger::L2: return metric > tau.tau ? std::max<uint16_t>(to_half_bits(metric), 1) : 0;
    case Trigger::SmallNorm: return layer >= 2 && metric < tau.tau ? static_cast<uint16_t>(0x7C01 - to_half_bits(metric)) : 0;
    case Trigger::Random: {
      const uint32_t hash = rkv_hash(layer, head, token);
      return hash < tau.rnd_thr ? static_cast<uint16_t>(1 + (~hash >> 17)) : 0;
    }
  }
  return 0;
}

std::vector<uint8_t> assign_rows(const std::vector<uint16_t>& keys, size_t room) {
  std::vector<size_t> want;
  for (size_t i = 0; i < keys.size(); ++i)
    if (keys[i] != 0) want.push_back(i);
  std::stable_sort(want.begin(), want.end(), [&](size_t a, size_t b) { return keys[a] > keys[b]; });
  if (want.size() > room) want.resize(room);
  std::vector<uint8_t> kept(keys.size(), 0);
  for (size_t i : want) kept[i] = 1;
  return kept;
}

void seal(StreamCache& c, int b0, int n, const uint16_t* src, const float* knorm, const SealParams& p, float* errs) {
  const size_t tokens = static_cast<size_t>(n) * kBlock, first = static_cast<size_t>(b0) * kBlock;
  std::vector<uint16_t> keys(c.H * tokens, 0);
  for (size_t i = 0; i < keys.size(); ++i) {
    const size_t h = i / tokens, t = first + i % tokens;
    float x[kD];
    for (int e = 0; e < kD; ++e) x[e] = from_half_bits(src[i * kD + e]);
    if (!c.mu.empty())
      for (int e = 0; e < kD; ++e) x[e] -= c.mu[h * kD + e];
    Quantized q;
    quantize(x, c.fmt.bits, c.fmt.levels, c.fmt.scale, q);
    if (errs) errs[i] = q.err;
    const float metric = (p.trigger == Trigger::SmallNorm) ? knorm[i] : q.err;
    const bool sink = p.protect_sinks && t < static_cast<size_t>(kSinks);
    const bool bad = std::isinf(q.err);  // the vector holds a NaN or an infinity
    if (!sink && std::isfinite(metric)) c.counters.hist[hist_bin(metric, p.tau)] += 1;
    if (p.stats_only) continue;
    c.counters.nonfinite += bad;
    const size_t at = h * c.T + t;
    pack(q.codes, c.fmt.bits, &c.codes[at * c.cb()]);
    c.scale[at] = q.scale_bits;
    if (c.slots == 0) continue;
    keys[i] = sink || bad ? RKV_KEY_FIRST
                          : rescue_key(p.trigger, metric, p.tau, p.layer, static_cast<uint32_t>(h), static_cast<uint32_t>(t));
  }
  if (p.stats_only) return;

  // Rows in (head, position) order.
  const std::vector<uint8_t> kept = assign_rows(keys, c.slots - c.counters.next);
  uint32_t row = c.counters.next;
  for (size_t i = 0; i < keys.size(); ++i) {
    const size_t h = i / tokens, t = first + i % tokens;
    uint32_t* dir = &c.dir[(h * (c.T / kBlock) + t / kBlock) * 2];
    if (t % kBlock == 0) {
      dir[0] = 0;
      dir[1] = row;
    }
    if (!kept[i]) {
      c.counters.overflow += keys[i] != 0;
      continue;
    }
    dir[0] |= 1u << (t % kBlock);
    if (c.pool8) {
      uint16_t& scale = c.scale[h * c.T + t];
      c.pool_s[row] = scale;
      quantize_row8(src + i * kD, &c.pool_q[static_cast<size_t>(row) * kD], &scale);
    } else {
      std::memcpy(&c.pool[static_cast<size_t>(row) * kD], src + i * kD, kD * sizeof(uint16_t));
    }
    ++row;
  }
  c.counters.rescued += row - c.counters.next;
  c.counters.next = row;
  c.counters.sealed += static_cast<uint32_t>(keys.size());
}

bool is_rescued(const StreamCache& c, int h, int t) {
  const size_t d = (static_cast<size_t>(h) * (c.T / kBlock) + t / kBlock) * 2;
  return (c.dir[d] >> (t % kBlock)) & 1u;
}

uint32_t pool_row(const StreamCache& c, int h, int t) {
  const size_t d = (static_cast<size_t>(h) * (c.T / kBlock) + t / kBlock) * 2;
  return c.dir[d + 1] + static_cast<uint32_t>(std::popcount(c.dir[d] & ((1u << (t % kBlock)) - 1)));
}

uint16_t code_scale(const StreamCache& c, int h, int t) {
  return c.pool8 && is_rescued(c, h, t) ? c.pool_s[pool_row(c, h, t)] : c.scale[static_cast<size_t>(h) * c.T + t];
}

void lookup(const StreamCache& c, int h, int t, float* out) {
  const size_t at = static_cast<size_t>(h) * c.T + t;
  if (is_rescued(c, h, t)) {
    const size_t row = static_cast<size_t>(pool_row(c, h, t)) * kD;
    if (c.pool8) dequantize_row8(&c.pool_q[row], c.scale[at], out);
    else for (int e = 0; e < kD; ++e) out[e] = from_half_bits(c.pool[row + e]);
    return;
  }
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
