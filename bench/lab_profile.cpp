#include "lab_profile.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bench_util.h"
#include "error.h"
#include "parse_num.h"
#include "rope_mean.h"

namespace rkv::bench {

bool parse_lab(const std::string& spec, LabProfile& out) {
  if (!spec.starts_with("lab:")) return false;
  const std::vector<std::string> f = split_list(spec.substr(4), '+');
  if (f.empty()) fatal("profile '" + spec + "' has no base");
  LabProfile p;
  p.spec = spec;
  bool steady = false, based = false;
  const std::string& base = f[0];
  auto bits = [&](const std::string& s) { return parse_int<int>(s, "profile '" + spec + "'", 1, 8); };
  if (base.starts_with("kivi")) {
    p.format = LabProfile::Format::Kivi;
    p.q.kbits = p.q.vbits = bits(base.substr(4));
  } else if (base.starts_with("int") && base.ends_with("g32")) {
    p.format = LabProfile::Format::Affine;
    p.q.kbits = p.q.vbits = bits(base.substr(3, base.size() - 6));
  } else {
    if (!parse_profile(base, p.q)) fatal("profile '" + spec + "': fp16 has nothing to quantize");
    if (p.q.pool()) fatal("profile '" + spec + "': the base must have no trigger; use +top or +pairs");
    if (p.q.center > 1) fatal("profile '" + spec + "': only Keys can be centered");
    if (p.q.vunbiased) p.full[1] = 1, p.q.vunbiased = false;
  }
  p.q.trigger = RKV_TRIG_NONE;
  p.q.rho = 0;
  for (size_t i = 1; i < f.size(); ++i) {
    const std::string& o = f[i];
    auto percent = [&](size_t skip) { return parse_real(o.substr(skip), "profile '" + spec + "'", 0.001, 100) / 100; };
    if (o == "int8") p.q.pool8 = true;
    else if (o == "head") p.scope = LabProfile::Scope::Head;
    else if (o == "layer") p.scope = LabProfile::Scope::Layer;
    else if (o == "model") p.scope = LabProfile::Scope::Model;
    else if (o == "rel") p.score = LabProfile::Score::Relative;
    else if (o == "scaled") p.score = LabProfile::Score::Scaled;
    else if (o == "elastic") p.free = LabProfile::Free::Rows;
    else if (o == "elasticnew") p.free = LabProfile::Free::Newest;
    else if (o.starts_with("top")) p.keep = LabProfile::Keep::Rows, p.share[0] = p.share[1] = percent(3);
    else if (o.starts_with("ktop")) p.keep = LabProfile::Keep::Rows, p.share[0] = percent(4);
    else if (o.starts_with("vtop")) p.keep = LabProfile::Keep::Rows, p.share[1] = percent(4);
    else if (o.starts_with("pairs")) p.keep = LabProfile::Keep::Pairs, p.share[0] = p.share[1] = percent(5);
    else if (o.starts_with("new")) p.newest = percent(3);
    else if (o.starts_with("sinks")) p.sinks = parse_int<uint32_t>(o.substr(5), "profile '" + spec + "'", 0, 4096);
    else if (o.starts_with("nest")) p.nested = true, p.planes = parse_real(o.substr(4), "profile '" + spec + "'", 0, 1000) / 100;
    else if (o.starts_with("planes")) p.order = o.substr(6);
    else if (o == "steady") steady = true;
    else if (o == "oldest") p.oldest = true;
    else if (o.starts_with("err")) p.by_error = parse_real(o.substr(3), "profile '" + spec + "'", 0.001, 1000);
    else if (o.starts_with("out")) p.by_output = true, p.by_error = parse_real(o.substr(3), "profile '" + spec + "'", 0.001, 1000);
    else if (o == "blk") p.by_block = true;
    else if (o.starts_with("fade")) p.fade = parse_real(o.substr(4), "profile '" + spec + "'", 0, 4);
    else if (o.starts_with("first")) p.first = parse_real(o.substr(5), "profile '" + spec + "'", 0, 1000) / 100;
    else if (o.starts_with("base")) p.q.kbits = p.q.vbits = bits(o.substr(4)), based = true;
    else if (o.starts_with("kbase")) p.q.kbits = bits(o.substr(5)), based = true;
    else if (o.starts_with("vbase")) p.q.vbits = bits(o.substr(5)), based = true;
    else if (o.starts_with("step")) p.step[0] = p.step[1] = parse_real(o.substr(4), "profile '" + spec + "'", 0.01, 4);
    else if (o.starts_with("kstep")) p.step[0] = parse_real(o.substr(5), "profile '" + spec + "'", 0.01, 4);
    else if (o.starts_with("vstep")) p.step[1] = parse_real(o.substr(5), "profile '" + spec + "'", 0.01, 4);
    else if (o.starts_with("kfull")) p.full[0] = parse_real(o.substr(5), "profile '" + spec + "'", 0, 2);
    else if (o.starts_with("vfull")) p.full[1] = parse_real(o.substr(5), "profile '" + spec + "'", 0, 2);
    else if (o == "turn") p.turn = true;
    else if (o == "aim") p.aim = 1;
    else if (o == "aimall") p.aim = 2;
    else if (o.starts_with("seen")) p.seen = parse_real(o.substr(4), "profile '" + spec + "'", 0.001, 4);
    else if (o.starts_with("pseen")) p.plane_seen = parse_real(o.substr(5), "profile '" + spec + "'", 0.001, 4);
    else if (o.starts_with("skip")) {
      const bool one = o.size() > 4 && (o[4] == 'k' || o[4] == 'v');
      p.skip.emplace_back(parse_int<int>(o.substr(one ? 5 : 4), "profile '" + spec + "'", 0, 1000), one ? o[4] == 'v' : -1);
    } else if (o.starts_with("only")) {
      const bool one = o.size() > 4 && (o[4] == 'k' || o[4] == 'v');
      p.only_stream = one ? o[4] == 'v' : -1;
      p.only_layer = one && o.size() == 5 ? -1 : parse_int<int>(o.substr(one ? 5 : 4), "profile '" + spec + "'", 0, 1000);
    }
    else if (o.starts_with("w")) p.window = parse_int<uint32_t>(o.substr(1), "profile '" + spec + "'", 64, 1u << 20) / RKV_BLOCK * RKV_BLOCK;
    else fatal("profile '" + spec + "': unknown option '" + o + "'");
  }
  const bool rows = p.keep != LabProfile::Keep::None;
  if ((rows || p.newest > 0 || p.free != LabProfile::Free::Nothing) && p.format != LabProfile::Format::Rescue)
    fatal("profile '" + spec + "': only RescueKV's quantizer can keep rows");
  if (p.free == LabProfile::Free::Rows && !rows && !p.nested) fatal("profile '" + spec + "': elastic needs top, pairs or nest");
  if (p.sinks != RKV_SINKS && !rows) fatal("profile '" + spec + "': sinks needs top or pairs");
  if (p.rope_mean() && p.format != LabProfile::Format::Rescue) fatal("profile '" + spec + "': turn, aim and seen need RescueKV's quantizer");
  if (p.turn && p.q.center != 1) fatal("profile '" + spec + "': turn needs centered Keys");
  if (p.aim > 0 && p.q.klloyd) fatal("profile '" + spec + "': aim needs uniform levels");
  if (p.seen > 0 && !rows) fatal("profile '" + spec + "': seen needs top or pairs");
  if (p.aim == 2 && !p.nested) fatal("profile '" + spec + "': aimall needs nest");
  if (p.plane_seen > 0 && !(p.by_error > 0)) fatal("profile '" + spec + "': pseen needs err or out");
  if ((p.only_layer >= 0 || p.only_stream >= 0 || !p.skip.empty() || p.full[0] != 1 || p.full[1] != 0) && p.format != LabProfile::Format::Rescue)
    fatal("profile '" + spec + "': only, skip, kfull and vfull need RescueKV's quantizer");
  if (p.nested) {
    if (p.format != LabProfile::Format::Rescue || p.q.klloyd || p.q.vlloyd) fatal("profile '" + spec + "': only uniform levels can be nested");
    if (p.free != LabProfile::Free::Nothing) fatal("profile '" + spec + "': the free memory holds the extra bits");
    if (!steady) p.free = LabProfile::Free::Planes;
    for (const char c : p.order)
      if (c != 'k' && c != 'v') fatal("profile '" + spec + "': the order of the planes is made of k and v");
    // A code must fit an int8.
    if (p.q.kbits + std::count(p.order.begin(), p.order.end(), 'k') > 7 || p.q.vbits + std::count(p.order.begin(), p.order.end(), 'v') > 7)
      fatal("profile '" + spec + "': codes of more than 7 bits");
    if (p.by_error > 0 && (p.oldest || p.order != LabProfile{}.order)) fatal("profile '" + spec + "': the planes go by error or by age");
    if ((p.by_block || p.fade > 0 || p.first > 0) && !(p.by_error > 0)) fatal("profile '" + spec + "': blk, fade and first need err or out");
  } else if (based || steady || p.oldest || p.by_error > 0 || p.by_block || p.fade > 0 || p.first > 0 || p.step[0] > 0 || p.step[1] > 0 ||
             p.order != LabProfile{}.order) {
    fatal("profile '" + spec + "': base, steady, oldest, err, out, fade, first, step and planes need nest");
  }
  out = p;
  return true;
}

uint32_t lab_sealed(uint32_t len, uint32_t window) {
  const uint32_t blocks = len / RKV_BLOCK, stay = window / RKV_BLOCK - 1;
  return blocks > stay ? (blocks - stay) * RKV_BLOCK : 0;
}

namespace {

// Extra planes per head that fit with `sealed` of at most `most` tokens sealed.
uint64_t plane_room(const LabProfile& p, uint32_t most, uint32_t sealed) {
  uint64_t n = static_cast<uint64_t>(p.planes * most + 0.5);
  if (p.free == LabProfile::Free::Planes) n += uint64_t(most - sealed) * uint64_t(p.q.kbits + p.q.vbits);
  return n;
}

// A kept row as it is stored: its elements, and its scale if they are INT8.
uint32_t kept_row_bytes(const LabProfile& p) { return p.q.pool8 ? RKV_D + 2 : RKV_D * 2; }
// With its score, and for a pair with its position. The place of a single row
// is in the directory.
uint32_t kept_bytes(const LabProfile& p) { return p.keep == LabProfile::Keep::Pairs ? 2 * kept_row_bytes(p) + 4 + 2 : kept_row_bytes(p) + 2; }

}  // namespace

uint64_t lab_bytes(const LabProfile& p, const ModelDims& dims, uint32_t capacity, uint32_t max_chunk) {
  const uint64_t L = dims.n_layer, H = dims.n_kv, T = lab_sealed(cache_capacity(dims, capacity), p.window), row = RKV_D * 2;
  QuantProfile like = p.q;  // for the parts that do not depend on the codes
  like.kbits = like.vbits = 4;
  const RescueLayout l = rescue_layout(dims, capacity, like, max_chunk);
  uint64_t bytes = 2 * uint64_t(l.scratch) + 2 * L * H * p.window * row;     // FP16 rows
  bytes += L * H * T * 16 * uint64_t(p.q.kbits + p.q.vbits);                 // codes
  if (p.format != LabProfile::Format::Rescue) return bytes + 2 * L * H * T * 16;  // step and offset of 4 groups of 32 per vector
  bytes += 2 * L * H * T * 2 + uint64_t(l.mu) + l.counters + l.tau + l.keys;  // scales, means and small change
  bytes += l.balance;
  if (p.rope_mean()) bytes += L * H * (sizeof(RkvRunning) + rope_epochs(uint32_t(T / RKV_BLOCK)) * 2 * RKV_D * sizeof(float));
  if (p.nested) {
    bytes += L * H * plane_room(p, uint32_t(T), uint32_t(T)) * (RKV_D / 8);
    // Where they are: by age the same for every head. By error a mask and a base
    // per block, head and stream for the first two extra bits, and a byte per
    // vector that says how large its error was; for whole blocks two places of
    // 2 bytes and an error of 2.
    bytes += p.by_block ? 2 * L * H * (T / RKV_BLOCK) * 6 : p.by_error > 0 ? 2 * L * H * ((T / RKV_BLOCK) * 8 * 2 + T) : (T / RKV_BLOCK) * 16;
  }
  const Keeper full(p, dims, capacity);
  bytes += 2 * L * H * full.newest(full.most_sealed()) * kept_row_bytes(p);
  const uint64_t kept[2] = {full.room(0, full.most_sealed()), full.room(1, full.most_sealed())};
  if (p.keep == LabProfile::Keep::Pairs) return bytes + L * H * kept[0] * kept_bytes(p);
  bytes += 2 * L * H * (T / RKV_BLOCK) * 8;  // the directory
  using S = LabProfile::Scope;
  const uint64_t rows = p.scope == S::Head ? L * H * (kept[0] + kept[1]) : p.scope == S::Stream ? L * (kept[0] + kept[1]) : p.scope == S::Layer ? L * kept[0] : kept[0];
  return bytes + rows * kept_bytes(p);
}

// ---- Extra bits ----------------------------------------------------------------------------

Planes::Planes(const LabProfile& p, const ModelDims& dims, uint32_t capacity)
    : p_(p), L_(dims.n_layer), H_(dims.n_kv), T_(cache_capacity(dims, capacity)), most_(lab_sealed(T_, p.window)) {
  for (uint32_t s = 0; s < 2 && p.nested; ++s) {
    const ref::Nested n = p.nest(s);
    auto e2 = [&](int bits) { return std::pow(ref::nested_error(n, bits, p.full[s]), 2); };
    for (int b = n.base; b < 7; ++b) value_[s][b - n.base] = float((e2(b) - e2(b + 1)) / e2(n.base));
  }
  reset();
}

void Planes::reset() {
  sealed_ = 0;
  if (!p_.nested) return;
  const size_t rows = size_t(L_) * 2 * H_ * T_;
  bits_.assign(rows, 0);
  age_[0].clear(), age_[1].clear();
  if (p_.by_error > 0) {
    err2_.assign(rows, 0.0f);
    holders_.assign(L_, {});
    sum_.assign(size_t(L_) * 2, 0.0);
    count_.assign(size_t(L_) * 2, 0.0);
  }
}

uint64_t Planes::room(uint32_t sealed) const { return plane_room(p_, most_, sealed); }

std::vector<uint32_t> Planes::add(uint32_t first, uint32_t n, const Measured* m, const double* weight) {
  if (first != sealed_ || n > most_ - sealed_) fatal("an experiment sealed the wrong tokens");
  sealed_ += n;
  return p_.by_error > 0 ? add_by_error(first, n, m, weight) : add_by_age(first);
}

std::vector<uint32_t> Planes::add_by_age(uint32_t first) {
  std::vector<uint8_t> now[2];
  now[0].assign(sealed_, uint8_t(p_.q.kbits));
  now[1].assign(sealed_, uint8_t(p_.q.vbits));
  uint64_t left = room(sealed_);
  for (const char c : p_.order) {
    const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(sealed_, left)), from = p_.oldest ? 0 : sealed_ - n;
    left -= n;
    std::vector<uint8_t>& b = now[c == 'k' ? 0 : 1];
    for (uint32_t t = from; t < from + n; ++t) ++b[t];
  }
  std::vector<uint32_t> shorter;
  for (uint32_t s = 0; s < 2; ++s) {
    for (uint32_t t = 0; t < sealed_; ++t) {
      if (t < first) {
        if (now[s][t] >= age_[s][t]) {  // what is gone stays gone
          now[s][t] = age_[s][t];
          continue;
        }
      }
      for (uint32_t l = 0; l < L_; ++l)
        for (uint32_t h = 0; h < H_; ++h) {
          const uint32_t r = ((l * 2 + s) * H_ + h) * T_ + t;
          bits_[r] = now[s][t];
          if (t < first) shorter.push_back(r);
        }
    }
    age_[s] = std::move(now[s]);
  }
  return shorter;
}

std::vector<uint32_t> Planes::add_by_error(uint32_t first, uint32_t n, const Measured* m, const double* weight_of) {
  const uint64_t even = room(sealed_) * H_, more = uint64_t(p_.first * most_ * H_);  // planes of a layer
  // By the first token of the block, so that a block keeps equal values.
  std::vector<float> fade(sealed_, 1.0f);
  for (uint32_t t = 0; t < sealed_ && p_.fade > 0; ++t) fade[t] = float(std::pow(double(sealed_ - t / RKV_BLOCK * RKV_BLOCK), -p_.fade));
  std::vector<std::vector<uint32_t>> shorter(L_);
  parallel_for(L_, [&](size_t l) {
    const uint64_t less = L_ > 1 ? more / (L_ - 1) : 0, places = l == 0 ? even + more : even > less ? even - less : 0;
    std::vector<uint32_t>& hold = holders_[l];
    const size_t old = hold.size();
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < H_; ++h)
        for (uint32_t i = 0; i < n; ++i) {
          const uint32_t r = uint32_t(((l * 2 + s) * H_ + h) * T_ + first + i);
          const float e2 = m[((l * 2 + s) * H_ + h) * n + i].err2;
          bits_[r] = uint8_t(p_.nest(s).base);
          // Tokens that stay exact in any case need no planes.
          if (!std::isfinite(e2) || (p_.keep != LabProfile::Keep::None && first + i < p_.sinks)) continue;
          sum_[2 * l + s] += e2;
          count_[2 * l + s] += 1;
          err2_[r] = e2;
          bits_[r] = 7;
          hold.push_back(r);
        }
    if (p_.by_block) {
      for (size_t i = old; i < hold.size();) {  // the rows of a block follow each other
        size_t j = i;
        double sum = 0;
        for (; j < hold.size() && hold[j] / RKV_BLOCK == hold[i] / RKV_BLOCK; ++j) sum += err2_[hold[j]];
        for (size_t k = i; k < j; ++k) err2_[hold[k]] = float(sum / double(j - i));
        i = j;
      }
    }
    std::vector<double> weight(size_t(2) * H_);
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < H_; ++h)
        weight[s * H_ + h] = (s == 0 ? p_.by_error : 1.0) *
                             (p_.by_output ? weight_of[(2 * l + s) * H_ + h] : sum_[2 * l + s] > 0 ? count_[2 * l + s] / sum_[2 * l + s] : 1.0);
    auto stream = [&](uint32_t r) { return r / T_ / H_ % 2; };
    auto error = [&](uint32_t r) { return float(err2_[r] * weight[r / T_ % (2 * H_)]) * fade[r % T_]; };  // the row's head and stream
    std::vector<float> values;
    for (const uint32_t r : hold) {
      const uint32_t s = stream(r);
      const float e = error(r);
      for (int b = p_.nest(s).base; b < bits_[r]; ++b) values.push_back(e * value_[s][b - p_.nest(s).base]);
    }
    if (values.size() <= places) return;
    std::nth_element(values.begin(), values.begin() + long(places), values.end(), std::greater<float>());
    const float limit = values[places];  // the largest one that has no place
    size_t kept = 0;
    for (size_t i = 0; i < hold.size(); ++i) {
      const uint32_t r = hold[i], s = stream(r);
      const int base = p_.nest(s).base;
      const float e = error(r);
      int b = bits_[r];
      while (b > base && !(e * value_[s][b - 1 - base] > limit)) --b;
      if (b < bits_[r] && i < old) shorter[l].push_back(r);
      bits_[r] = uint8_t(b);
      if (b > base) hold[kept++] = r;
    }
    hold.resize(kept);
  });
  std::vector<uint32_t> out;
  for (const auto& v : shorter) out.insert(out.end(), v.begin(), v.end());
  return out;
}

// ---- What stays exact ----------------------------------------------------------------------

Keeper::Keeper(const LabProfile& p, const ModelDims& dims, uint32_t capacity)
    : p_(p), L_(dims.n_layer), H_(dims.n_kv), T_(cache_capacity(dims, capacity)), most_(lab_sealed(T_, p.window)) {
  if (uint64_t(L_) * 2 * H_ * T_ > std::numeric_limits<uint32_t>::max()) fatal("the capacity is too large for an experiment");
  reset();
}

uint64_t Keeper::room(uint32_t s, uint32_t sealed) const {
  if (p_.keep == LabProfile::Keep::None) return 0;
  using S = LabProfile::Scope;
  const bool pairs = p_.keep == LabProfile::Keep::Pairs, both = pairs || p_.scope == S::Layer || p_.scope == S::Model;
  const double heads = pairs || p_.scope == S::Head ? 1 : p_.scope == S::Model ? double(H_) * L_ : H_;
  // Of a scope with both streams, a pair counts once and other rows one by one.
  const double share = pairs ? p_.share[0] : both ? p_.share[0] + p_.share[1] : p_.share[s];
  double rows = std::ceil(share * most_ * heads);
  if (p_.free == LabProfile::Free::Rows) rows += std::floor((both ? free_bytes(0, sealed) + free_bytes(1, sealed) : free_bytes(s, sealed)) * heads / kept_bytes(p_));
  return static_cast<uint64_t>(rows);
}

uint32_t Keeper::newest(uint32_t sealed) const {
  double n = std::floor(p_.newest * most_);
  if (p_.free == LabProfile::Free::Newest) n += std::floor((free_bytes(0, sealed) + free_bytes(1, sealed)) / (2.0 * kept_row_bytes(p_)));
  return static_cast<uint32_t>(n);
}

void Keeper::reset() {
  const size_t rows = size_t(L_) * 2 * H_ * T_;
  kept_.assign(rows, 0);
  score_.assign(rows, 0.0f);
  set_.assign(size_t(L_) * 2 * H_, {});  // as many as the finest scope needs
  mean_.assign(size_t(L_) * 2, {});
  sealed_ = newest_from_ = 0;
}

size_t Keeper::scope_of(uint32_t r) const {
  const uint32_t h = r / T_ % H_, ls = r / T_ / H_;  // ls = 2 * layer + stream
  if (p_.keep == LabProfile::Keep::Pairs) return size_t(ls / 2) * H_ + h;
  switch (p_.scope) {
    case LabProfile::Scope::Head: return size_t(ls) * H_ + h;
    case LabProfile::Scope::Stream: return ls;
    case LabProfile::Scope::Layer: return ls / 2;
    case LabProfile::Scope::Model: return 0;
  }
  return 0;
}

std::vector<uint32_t> Keeper::add(uint32_t first, uint32_t n, const Measured* m) {
  if (first != sealed_ || n > most_ - sealed_) fatal("an experiment sealed the wrong tokens");
  std::vector<uint32_t> out;
  const bool pairs = p_.keep == LabProfile::Keep::Pairs, any = keeps_any();
  for (uint32_t l = 0; l < L_; ++l)
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < H_; ++h)
        for (uint32_t i = 0; i < n; ++i) {
          const Measured& x = m[((size_t(l) * 2 + s) * H_ + h) * n + i];
          const uint32_t r = row(l, s, h, first + i);
          const bool must = first + i < p_.sinks || !std::isfinite(x.err2);
          float v = x.err2;
          if (p_.score == LabProfile::Score::Relative) v = x.norm2 > 0 ? x.err2 / x.norm2 : 0.0f;
          if (!must) {
            mean_[2 * l + s].sum += x.err2;
            mean_[2 * l + s].n += 1;
          }
          score_[r] = must ? std::numeric_limits<float>::infinity() : v;
          if (any) kept_[r] = 1;
          else out.push_back(r);
        }
  sealed_ += n;
  if (!any) return out;
  // The newest tokens stay. The ones that are not among them any more compete
  // for the other rows, if there are any.
  const uint32_t from = std::max(newest_from_, sealed_ - std::min(sealed_, newest(sealed_)));
  for (uint32_t l = 0; l < L_; ++l)
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < H_; ++h)
        for (uint32_t t = newest_from_; t < from; ++t) {
          const uint32_t r = row(l, s, h, t);
          if (p_.keep == LabProfile::Keep::None) kept_[r] = 2;  // leaves now
          else if (!pairs || s == 0) set_[scope_of(r)].push_back(r);
        }
  newest_from_ = from;
  auto weight = [&](uint32_t r) {  // one over the mean error of the row's layer and stream
    const Mean& x = mean_[r / T_ / H_];
    return x.sum > 0 ? x.n / x.sum : 1.0;
  };
  auto value = [&](uint32_t r) -> double {
    if (pairs) return score_[r] * weight(r) + score_[r + H_ * T_] * weight(r + H_ * T_);
    return p_.score == LabProfile::Score::Scaled ? score_[r] * weight(r) : score_[r];
  };
  parallel_for(set_.size(), [&](size_t c) {
    std::vector<uint32_t>& v = set_[c];
    if (v.empty()) return;
    const uint64_t places = room(v[0] / T_ / H_ % 2, sealed_);
    if (v.size() <= places) return;
    std::vector<std::pair<double, uint32_t>> order(v.size());
    for (size_t i = 0; i < v.size(); ++i) order[i] = {value(v[i]), v[i]};
    // The largest first; among equal ones the earlier row.
    std::nth_element(order.begin(), order.begin() + long(places), order.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t i = 0; i < order.size(); ++i) {
      if (i < places) v[i] = order[i].second;
      else kept_[order[i].second] = 2;  // leaves now
    }
    v.resize(places);
  });
  // Old and new rows that leave, in the order of their index.
  for (size_t r = 0; r < kept_.size(); ++r) {
    if (kept_[r] != 2) continue;
    kept_[r] = 0;
    out.push_back(static_cast<uint32_t>(r));
    if (pairs) {
      kept_[r + size_t(H_) * T_] = 0;
      out.push_back(static_cast<uint32_t>(r + size_t(H_) * T_));
    }
  }
  return out;
}

SealTotals Keeper::totals(uint32_t stream) const {
  SealTotals t;
  t.sealed = uint64_t(sealed_) * L_ * H_;
  for (uint32_t l = 0; l < L_; ++l)
    for (uint32_t h = 0; h < H_; ++h)
      for (uint32_t i = 0; i < T_; ++i) t.rescued += kept_[row(l, stream, h, i)] != 0;
  return t;
}

}  // namespace rkv::bench
