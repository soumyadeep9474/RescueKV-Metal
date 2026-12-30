#include "cache_config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "error.h"
#include "parse_num.h"
#include "ref/cache_ref.h"

namespace rkv {

uint32_t sealed_after(uint32_t len) { return len >= 64 ? (len - 32) / RKV_BLOCK * RKV_BLOCK : 0; }

// ---- Attention launches --------------------------------------------------------------

PartPlan plan_parts(uint32_t n_tokens, uint32_t target) {
  PartPlan p;
  const uint32_t blocks = (n_tokens + RKV_BLOCK - 1) / RKV_BLOCK;
  if (blocks == 0) return p;
  const uint32_t want = std::max(1u, std::min(target, blocks));
  const uint32_t per = (blocks + want - 1) / want;
  p.part_tokens = per * RKV_BLOCK;
  p.n_parts = (blocks + per - 1) / per;
  return p;
}

namespace {
constexpr uint32_t kShort = 4096;  // tokens, see plan_int8
constexpr uint32_t kShortParts = 32;
}  // namespace

PartPlan plan_int8(uint32_t n_tokens, uint32_t target) {
  const uint32_t parts = target != 0 ? target : kShortParts;
  uint32_t per = (n_tokens + parts - 1) / parts;
  if (target == 0 && n_tokens > kShort) per = 64 * static_cast<uint32_t>(std::lround(2 * std::cbrt(double(n_tokens) / kShort)));
  PartPlan p;
  p.part_tokens = std::clamp((per + RKV_BLOCK - 1) / RKV_BLOCK * RKV_BLOCK, uint32_t(RKV_BLOCK), uint32_t(RKV_INT8_PART));
  p.n_parts = (n_tokens + p.part_tokens - 1) / p.part_tokens;
  return p;
}

uint32_t most_decode_parts(uint32_t tokens, uint32_t target) {
  uint32_t parts = target;
  if (target == 0) {
    // plan_int8 with its rounding always down, which grows with the length.
    const double steps = 2 * std::cbrt(std::max(1.0, double(tokens) / kShort)) - 0.5;
    parts = std::max(kFloatParts, static_cast<uint32_t>(tokens / (64 * steps)) + 1);
  }
  return std::max(parts, (tokens + RKV_INT8_PART - 1) / RKV_INT8_PART) + RKV_HOT_PARTS;
}

bool prefill_group_ok(uint32_t group) { return group >= 1 && group <= RKV_PF_MQ; }

PrefillPlan plan_prefill(uint32_t n_tok, uint32_t kend, uint32_t kv_heads, uint32_t group, uint32_t simdgroups,
                         size_t part_bytes) {
  if (!prefill_group_ok(group)) fatal("prefill attention takes 1 to 16 query heads per KV head");
  const uint32_t per_tg = simdgroups * (RKV_PF_MQ / group);
  PrefillPlan p;
  p.tg_x = (n_tok + per_tg - 1) / per_tg;
  const uint64_t worth = kend / (8ull * simdgroups * p.tg_x * kv_heads);
  const uint64_t fit = part_bytes / (size_t(n_tok) * kv_heads * group * RKV_PART * sizeof(float));
  const uint32_t parts = static_cast<uint32_t>(std::clamp<uint64_t>(std::min(worth, fit), 1, kPrefillParts));
  p.part_keys = ((kend + parts - 1) / parts + RKV_PF_NK - 1) / RKV_PF_NK * RKV_PF_NK;
  p.n_parts = (kend + p.part_keys - 1) / p.part_keys;
  return p;
}

size_t seal_key_bytes(const ModelDims& dims, uint32_t tokens) { return 2 * size_t(dims.n_kv) * tokens * sizeof(uint16_t); }

size_t prefill_part_bytes(const ModelDims& dims) {
  return size_t(kPrefillParts) * 128 * dims.n_head * RKV_PART * sizeof(float);
}

size_t query8_row_bytes(const ModelDims& dims) { return size_t(dims.n_kv) * ((dims.group() + 3) / 4) * 16 * RKV_D; }

size_t query8_bytes(const ModelDims& dims) { return query8_row_bytes(dims) + dims.n_head * sizeof(RkvQuery8); }

// ---- Profile ---------------------------------------------------------------------------

const char* trigger_name(uint32_t trigger) {
  switch (trigger) {
    case RKV_TRIG_NONE: return "none";
    case RKV_TRIG_L2: return "l2";
    case RKV_TRIG_NORM: return "small-norm";
    case RKV_TRIG_RAND: return "random";
  }
  return "?";
}

std::string QuantProfile::name() const {
  auto bits = [](int n, bool lloyd) { return n == 16 ? std::string("16") : std::to_string(n) + (lloyd ? "lm" : ""); };
  char b[160];
  if (pool())
    std::snprintf(b, sizeof b, "K%s/V%s %s %s %.4g%%", bits(kbits, klloyd).c_str(), bits(vbits, vlloyd).c_str(),
                  rotate ? "rot" : "norot", trigger_name(trigger), rho * 100);
  else
    std::snprintf(b, sizeof b, "K%s/V%s %s no-rescue", bits(kbits, klloyd).c_str(), bits(vbits, vlloyd).c_str(),
                  rotate ? "rot" : "norot");
  static const char* ctr[4] = {"", " ctrK", " ctrV", " ctrKV"};
  std::string s = std::string(b) + (pool() && pool8 ? " int8-pool" : "") + ctr[center & 3] + (vunbiased ? " unbV" : "") + (kfix ? " fixK" : "") +
                  (balanced ? " bal" : "");
  if (planes()) {
    std::snprintf(b, sizeof b, " +%u/+%u bits, spare %.4g%%, weight %.3g, fade %.3g", kmore, vmore, spare * 100, key_weight, fade);
    s += b;
  }
  return s;
}

std::string QuantProfile::key() const {
  char b[200];
  std::snprintf(b, sizeof b, "k%d%s v%d%s rot%d trig%u rho%.17g ctr%u pool%d", kbits, klloyd ? "lm" : "", vbits,
                vlloyd ? "lm" : "", rotate ? 1 : 0, trigger, rho, center, pool8 ? 8 : 16);
  std::string s = b;
  if (vunbiased) s += " unbv";
  if (kfix) s += " fixk";
  if (balanced) s += " bal";
  if (planes()) {
    std::snprintf(b, sizeof b, " more%u,%u spare%.17g weight%.17g fade%.17g", kmore, vmore, spare, key_weight, fade);
    s += b;
  }
  return s;
}

QuantProfile profile_by_name(const std::string& name, const std::string& option) {
  QuantProfile p;
  p.trigger = RKV_TRIG_NONE;
  p.rho = 0;
  const std::string what = option + " " + name;
  bool have_k = false, have_v = false, have_trigger = false, have_rho = false, have_more = false;
  auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
  auto once = [&](bool& have, const std::string& f) {
    if (have) fatal(what + ": field '" + f + "' repeats an earlier one");
    have = true;
  };
  for (const std::string& f : split_list(name, '-')) {
    if ((f[0] == 'k' || f[0] == 'v') && f.size() > 1 && digit(f[1])) {
      const bool k = f[0] == 'k', lm = f.size() > 2 && f.compare(f.size() - 2, 2, "lm") == 0;
      const int b = parse_int<int>(f.substr(1, f.size() - 1 - (lm ? 2 : 0)), what, 2, 16);
      if (b != 2 && b != 3 && b != 4 && b != 8 && b != 16) fatal(what + ": bits must be 2, 3, 4, 8 or 16");
      if (lm && b > 4) fatal(what + ": Lloyd-Max levels exist for 2, 3 and 4 bits only");
      once(k ? have_k : have_v, f);
      (k ? p.kbits : p.vbits) = b;
      (k ? p.klloyd : p.vlloyd) = lm;
    } else if (f == "ctr" || f == "ctrk" || f == "ctrv") {
      p.center = f == "ctr" ? 3 : f == "ctrk" ? 1 : 2;
    } else if (f == "rot" || f == "norot") {
      p.rotate = f == "rot";
    } else if (f == "none" || f == "l2" || f == "norm" || f == "rand") {
      once(have_trigger, f);
      p.trigger = f == "none" ? RKV_TRIG_NONE : f == "l2" ? RKV_TRIG_L2 : f == "norm" ? RKV_TRIG_NORM : RKV_TRIG_RAND;
    } else if (f == "int8") {
      p.pool8 = true;
    } else if (f == "unbv") {
      p.vunbiased = true;
    } else if (f == "fixk") {
      p.kfix = true;
    } else if (f == "bal") {
      p.balanced = true;
    } else if (f.starts_with("more")) {
      once(have_more, f);
      const std::vector<std::string> n = split_list(f.substr(4), '.');
      if (n.size() != 2) fatal(what + ": '" + f + "' is not more<K bits>.<V bits>");
      p.kmore = parse_int<uint32_t>(n[0], what, 0, RKV_PLANES);
      p.vmore = parse_int<uint32_t>(n[1], what, 0, RKV_PLANES);
    } else if (f.starts_with("spare")) {
      p.spare = parse_real(f.substr(5), what, 0, 200 * RKV_PLANES) / 100.0;
    } else if (f.starts_with("weight")) {
      p.key_weight = parse_real(f.substr(6), what, 0.001, 1000);
    } else if (f.starts_with("fade")) {
      p.fade = parse_real(f.substr(4), what, 0, 4);
    } else if (digit(f[0]) || f[0] == '.') {
      once(have_rho, f);
      p.rho = parse_real(f, what, 0, 100) / 100.0;
    } else {
      fatal(what + ": unknown field '" + f + "'");
    }
  }
  if (!have_k || !have_v) fatal(what + " needs k<bits> and v<bits>");
  if (p.trigger != RKV_TRIG_NONE && p.rho <= 0) fatal(what + " has a trigger but no budget");
  if (p.trigger == RKV_TRIG_NONE && p.rho > 0) fatal(what + " has a budget but no trigger");
  if (!p.planes() && (p.spare > 0 || p.key_weight != 1 || p.fade > 0)) fatal(what + ": spare, weight and fade need more<K bits>.<V bits>");
  return p;
}

// ---- Further bits --------------------------------------------------------------------

ref::Nested QuantProfile::nested(uint32_t s) const {
  const int bits = s == 0 ? kbits : vbits;
  return {bits, ref::step_over_sigma(bits) * ((s == 0 ? kmore : vmore) > 0 ? RKV_WIDEN : 1.0f)};
}

PlaneShape plane_shape(const QuantProfile& p, const ModelDims& dims, uint32_t sealed) {
  PlaneShape c;
  c.heads = dims.n_kv;
  c.blocks = sealed / RKV_BLOCK;
  c.spare = static_cast<uint32_t>(std::lround(p.spare * c.heads * c.blocks));
  c.fade = p.fade;
  for (uint32_t s = 0; s < 2; ++s) {
    const ref::Nested n = p.nested(s);
    c.base[s] = uint32_t(n.base);
    c.most[s] = s == 0 ? p.kmore : p.vmore;
    auto e2 = [&](int bits) { return std::pow(ref::nested_error(n, bits, p.scale(s)), 2); };
    for (uint32_t j = 0; j < c.most[s]; ++j) {
      const int bits = n.base + int(j);
      c.gain[s][j] = static_cast<float>((s == 0 ? p.key_weight : 1.0) * (e2(bits) - e2(bits + 1)) / e2(n.base));
    }
  }
  return c;
}

RkvSteps plane_steps(const QuantProfile& p) {
  RkvSteps t{};
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t j = 0; j <= (s == 0 ? p.kmore : p.vmore); ++j)
      (s == 0 ? t.k : t.v)[j] = ref::nested_gain(p.nested(s), p.nested(s).base + int(j), p.scale(s)) / float(1u << j);
  return t;
}

RkvNoise key_noise(const QuantProfile& p) {
  RkvNoise t{};
  for (uint32_t j = 0; j <= p.kmore; ++j) t.k[j] = static_cast<float>(0.5 * ref::nested_noise(p.nested(0), p.kbits + int(j), p.scale(0)));
  return t;
}

// ---- Rescue policy -------------------------------------------------------------------

void RescuePolicy::init(const QuantProfile& p, uint32_t n_kv, uint32_t capacity) {
  p_ = p;
  slots_ = 0;
  rate_ = 0;
  n_kv_ = n_kv;
  cap_ = capacity;
  if (!p.pool()) return;
  if (p.rho >= 1.0) {
    slots_ = n_kv * capacity;
    rate_ = 1.0;
    return;
  }
  slots_ = static_cast<uint32_t>(std::ceil(p.rho * double(n_kv) * double(capacity)));
  // The sinks always go to the pool, so it holds at least them (this only
  // matters below about 1,300 tokens at 2.5%).
  slots_ = std::max(slots_, n_kv * std::min<uint32_t>(capacity, RKV_SINKS));
  const double T = capacity;
  rate_ = T > RKV_SINKS ? std::max(0.0, (0.9 * p.rho * T - RKV_SINKS) / (T - RKV_SINKS)) : 0.0;
}

bool RescuePolicy::needs_histogram() const {
  return p_.pool() && rate_ < 1.0 && (p_.trigger == RKV_TRIG_L2 || p_.trigger == RKV_TRIG_NORM);
}

bool RescuePolicy::from_top() const { return p_.trigger != RKV_TRIG_NORM; }

RkvTau RescuePolicy::initial() const {
  RkvTau t{};
  t.hist_lo = -16.0f;  // coarse range: 2^-16 .. 2^16, two bins per octave
  t.hist_bpo = 2.0f;
  t.tau = 0.0f;
  if (p_.trigger == RKV_TRIG_L2) t.tau = rate_ >= 1.0 ? -1.0f : INFINITY;
  if (p_.trigger == RKV_TRIG_NORM) t.tau = rate_ >= 1.0 ? INFINITY : 0.0f;
  t.rnd_thr = p_.trigger == RKV_TRIG_RAND ? static_cast<uint32_t>(std::min(4294967295.0, rate_ * 4294967296.0)) : 0u;
  return t;
}

bool RescuePolicy::calibrate(RkvCounters& c, RkvTau& t) const {
  uint64_t total = 0;
  for (uint32_t h : c.hist) total += h;
  if (total == 0) return false;
  t.tau = ref::quantile_from_hist(c.hist, t, rate_, from_top());
  const float med = ref::quantile_from_hist(c.hist, t, 0.5, false);
  t.hist_lo = std::floor(std::log2(std::max(med, 1e-30f))) - (from_top() ? 2.0f : 6.0f);
  t.hist_bpo = 8.0f;  // eight octaves at eight bins each
  std::memset(c.hist, 0, sizeof c.hist);
  return true;
}

double RescuePolicy::paced_rate(const RkvCounters& c, uint32_t sealed) const {
  if (rate_ >= 1.0) return 1.0;
  const double used = std::min<double>(c.next, slots_);
  const double left_tokens = double(n_kv_) * (double(cap_) - std::max<double>(sealed, RKV_SINKS));
  if (left_tokens <= 0) return 0.0;
  // Aim at 90% of the whole pool; the last 10% absorbs bursts.
  return std::clamp((0.9 * double(slots_) - used) / left_tokens, 0.0, 1.0);
}

void RescuePolicy::update(const RkvCounters& c, RkvTau& t, uint32_t sealed) const {
  uint64_t total = 0;
  for (uint32_t h : c.hist) total += h;
  if (total > 0) t.tau = ref::quantile_from_hist(c.hist, t, paced_rate(c, sealed), from_top());
}

// ---- Memory ----------------------------------------------------------------------------

uint32_t cache_capacity(const ModelDims& dims, uint32_t capacity) {
  if (dims.n_layer == 0 || dims.n_head == 0 || dims.n_kv == 0 || dims.n_head % dims.n_kv != 0)
    fatal(std::to_string(dims.n_head) + " query heads cannot share " + std::to_string(dims.n_kv) + " KV heads");
  if (dims.head_dim != RKV_D) fatal("the caches need head dimension 128");
  if (capacity == 0 || capacity > kMaxCapacity)
    fatal("cache capacity must be between 1 and " + std::to_string(kMaxCapacity) + " tokens");
  return (capacity + RKV_BLOCK - 1) / RKV_BLOCK * RKV_BLOCK;
}

uint64_t RescueLayout::cache_bytes() const {
  return uint64_t(codes) + kscale + vscale + kdir + vdir + pool + 2 * uint64_t(hot) + 2 * uint64_t(scratch) + counters +
         tau + mu + balance + keys + cells + errors + errs;
}

RescueLayout rescue_layout(const ModelDims& dims, uint32_t capacity, const QuantProfile& p, uint32_t max_chunk,
                           uint32_t target_parts) {
  RescueLayout l;
  l.cap = cache_capacity(dims, capacity);
  auto ok_bits = [](int b) { return b == 2 || b == 3 || b == 4 || b == 8; };
  if (!ok_bits(p.kbits) || !ok_bits(p.vbits)) fatal("RescueKV stores 2, 3, 4 or 8 bits per element");
  if (p.center > 1) fatal("RescueKV centers Keys only");
  if (!(p.rho >= 0 && p.rho <= 1)) fatal("rescue rate must be between 0 and 1");
  if (p.planes()) {
    if (p.klloyd || p.vlloyd) fatal("only codes with uniform levels can have further bits");
    if (p.kmore > RKV_PLANES || p.vmore > RKV_PLANES || p.kbits + int(p.kmore) > 7 || p.vbits + int(p.vmore) > 7)
      fatal("a code can have " + std::to_string(RKV_PLANES) + " further bits, and 7 in all");
    if (!(p.spare >= 0 && p.spare <= RKV_PLANES * 2)) fatal("spare planes per block must be between 0 and " + std::to_string(RKV_PLANES * 2));
    if (!(p.key_weight > 0 && std::isfinite(p.key_weight))) fatal("the weight of the Keys must be positive");
    if (!(p.fade >= 0 && p.fade <= 4)) fatal("the fading of the errors must be between 0 and 4");
  }
  if (max_chunk > 1 && !prefill_group_ok(dims.group())) fatal("prefill attention takes 1 to 16 query heads per KV head");
  l.T = sealed_after(l.cap);
  max_chunk = std::max(1u, max_chunk);
  l.scratch_rows = max_chunk + RKV_HOT;
  RescuePolicy policy;
  policy.init(p, dims.n_kv, l.T);
  l.slots = policy.slots();

  const size_t L = dims.n_layer, H = dims.n_kv, T = l.T, row = RKV_D * sizeof(uint16_t);
  l.kcodes_layer = H * T * 16 * size_t(p.kbits);
  l.vcodes_layer = H * T * 16 * size_t(p.vbits);
  l.codes_layer = l.kcodes_layer + l.vcodes_layer;
  if (p.planes() && T > 0) {
    const PlaneShape c = plane_shape(p, dims, l.T);
    l.codes_layer = size_t(c.cells()) * kCellBytes;
    l.cells = L * c.entries() * sizeof(uint32_t);
    l.errors = L * 2 * H * c.blocks * sizeof(float);
    l.errs = 2 * H * std::min<size_t>(T, l.scratch_rows) * sizeof(float);
  }
  l.codes = L * l.codes_layer;
  l.kscale = l.vscale = L * H * T * sizeof(uint16_t);
  l.kdir = l.vdir = L * H * (T / RKV_BLOCK) * 2 * sizeof(uint32_t);
  const size_t rows = 2 * size_t(l.slots);
  l.pool_layer = ((p.pool8 ? rows * (RKV_D + sizeof(uint16_t)) : rows * row) + 255) / 256 * 256;
  l.pool = L * l.pool_layer;
  l.hot = L * H * RKV_HOT * row;
  l.scratch = max_chunk > 1 ? H * l.scratch_rows * row : 0;
  l.counters = L * 2 * sizeof(RkvCounters);
  l.tau = L * 2 * sizeof(RkvTau);
  l.mu = L * H * RKV_D * sizeof(float);
  l.balance = p.balanced ? l.mu : 0;
  l.keys = seal_key_bytes(dims, l.scratch_rows);
  l.part = std::max(size_t(dims.n_head) * most_decode_parts(l.T, target_parts) * RKV_PART * sizeof(float),
                    max_chunk > 1 ? prefill_part_bytes(dims) : 0);
  l.query8 = query8_bytes(dims);
  return l;
}

size_t fp16_part_bytes(const ModelDims& dims, uint32_t target_parts) {
  const uint32_t parts = target_parts != 0 ? target_parts : fp16_parts(0);  // the most is for short lengths
  return std::max(size_t(dims.n_head) * parts * RKV_PART * sizeof(float), prefill_part_bytes(dims));
}

uint64_t fp16_cache_bytes(const ModelDims& dims, uint32_t capacity, uint32_t target_parts) {
  const uint64_t cap = cache_capacity(dims, capacity);
  return 2 * uint64_t(dims.n_layer) * dims.n_kv * cap * dims.head_dim * sizeof(uint16_t) + fp16_part_bytes(dims, target_parts);
}

}  // namespace rkv
