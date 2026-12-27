#include "kv_cache.h"

#include <algorithm>
#include <map>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "../shaders/common.h"
#include "ref/cache_ref.h"

namespace rkv {

namespace {

// Byte serialization of cache states for save() and restore().
struct StateWriter {
  std::vector<uint8_t> b;
  void bytes(const void* p, size_t n) {
    const uint8_t* q = static_cast<const uint8_t*>(p);
    b.insert(b.end(), q, q + n);
  }
  template <class T>
  void pod(const T& v) { bytes(&v, sizeof v); }
};

struct StateReader {
  const std::vector<uint8_t>& b;
  size_t at = 0;
  void bytes(void* p, size_t n) {
    if (at + n > b.size()) fatal("cache state is truncated");
    std::memcpy(p, b.data() + at, n);
    at += n;
  }
  template <class T>
  void pod(T& v) { bytes(&v, sizeof v); }
};

constexpr uint32_t kFp16Tag = 0x43363146u;  // "F16C"
constexpr uint32_t kRkvTag = 0x43564B52u;   // "RKVC"

}  // namespace

uint32_t sealed_after(uint32_t len) { return len >= 64 ? (len - 32) / RKV_BLOCK * RKV_BLOCK : 0; }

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
  return std::string(b) + (pool() && pool8 ? " int8-pool" : "") + ctr[center & 3];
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

// ---- Fake-quantized FP16 cache -----------------------------------------------------------

FakeQuantCache::FakeQuantCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity,
                               const QuantProfile& p, uint32_t target_parts)
    : Fp16Cache(dev, al, dims, capacity, target_parts), prof_(p) {
  if (p.pool8) fatal("fake quantization emulates FP16 pool rows only");
  policy_.init(p, dims.n_kv, cap_);
  counters_ = al_.alloc("kv_meta", size_t(dims.n_layer) * 2 * sizeof(RkvCounters));
  tau_ = al_.alloc("kv_meta", size_t(dims.n_layer) * 2 * sizeof(RkvTau));
  mu_ = al_.alloc("kv_meta", size_t(dims.n_layer) * 2 * dims.n_kv * RKV_D * sizeof(float));
  reset();
}

FakeQuantCache::~FakeQuantCache() {
  al_.free(counters_);
  al_.free(tau_);
  al_.free(mu_);
}

void FakeQuantCache::reset() {
  Fp16Cache::reset();
  std::memset(counters_.data(), 0, counters_.size());
  const RkvTau t0 = policy_.initial();
  for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i) tau_.as<RkvTau>()[i] = t0;
  calibrated_.assign(dims_.n_layer, policy_.needs_histogram() ? 0 : 1);
  mu_ready_.assign(dims_.n_layer, 0);
  std::memset(mu_.data(), 0, mu_.size());
  sealed_ = seal_to_ = 0;
  calibrating_ = false;
}

void FakeQuantCache::begin_forward(uint32_t pos, uint32_t n) {
  seal_to_ = std::max(sealed_, sealed_after(pos + n));
  calibrating_ = false;
}

void FakeQuantCache::encode_seal(Cmd& cmd, uint32_t layer, bool write, bool count) {
  FakeQuantArgs a{};
  a.first = sealed_;
  a.head_stride = cap_;
  a.layer = layer;
  a.write = write ? 1u : 0u;
  a.count = count ? 1u : 0u;
  a.slots = policy_.slots();
  a.sinks = prof_.pool() ? 1u : 0u;
  a.center = prof_.center & 3u;
  FnConsts fc;
  fc.b(RKV_FC_ROTATE, prof_.rotate)
      .u(RKV_FC_KBITS, static_cast<uint32_t>(prof_.kbits))
      .u(RKV_FC_VBITS, static_cast<uint32_t>(prof_.vbits))
      .b(RKV_FC_KLLOYD, prof_.klloyd)
      .b(RKV_FC_VLLOYD, prof_.vlloyd)
      .u(RKV_FC_TRIGGER, prof_.trigger);
  cmd.set(dev_.pipeline("fq_seal", fc));
  cmd.buf(0, k_.get(), layer_offset(layer));
  cmd.buf(1, v_.get(), layer_offset(layer));
  cmd.buf(2, counters_.get(), size_t(layer) * 2 * sizeof(RkvCounters));
  cmd.buf(3, tau_.get(), size_t(layer) * 2 * sizeof(RkvTau));
  cmd.arg(4, a);
  cmd.buf(5, mu_.get(), size_t(layer) * 2 * dims_.n_kv * RKV_D * sizeof(float));
  cmd.dispatch(seal_to_ - sealed_, dims_.n_kv, 1, 32);
}

void FakeQuantCache::encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  Fp16Cache::encode_layer(cmd, layer, pos, n, io);
  calibrating_ = false;
  if (seal_to_ <= sealed_ || (prof_.kbits == 16 && prof_.vbits == 16)) return;
  if (prof_.center != 0 && !mu_ready_[layer]) {
    // The mean of the tokens present at the first seal (at most the first
    // 512), without the first token; fixed from then on.
    MeanArgs m{};
    m.first = 1;
    m.count = std::min(pos + n, 512u) - 1;
    m.head_stride = cap_;
    cmd.set(dev_.pipeline("fq_mean"));
    cmd.buf(0, k_.get(), layer_offset(layer));
    cmd.buf(1, v_.get(), layer_offset(layer));
    cmd.buf(2, mu_.get(), size_t(layer) * 2 * dims_.n_kv * RKV_D * sizeof(float));
    cmd.arg(3, m);
    cmd.dispatch(dims_.n_kv, 2, 1, 32);
    mu_ready_[layer] = 1;
  }
  if (!calibrated_[layer]) {
    encode_seal(cmd, layer, false, true);  // stats only, coarse range
    calibrating_ = true;
  } else {
    encode_seal(cmd, layer, true, policy_.needs_histogram());
  }
}

void FakeQuantCache::on_sync(uint32_t layer) {
  RkvCounters* c = counters_.as<RkvCounters>() + 2 * layer;
  RkvTau* t = tau_.as<RkvTau>() + 2 * layer;
  const bool ok_k = prof_.kbits == 16 || policy_.calibrate(c[0], t[0]);
  const bool ok_v = prof_.vbits == 16 || policy_.calibrate(c[1], t[1]);
  calibrated_[layer] = ok_k && ok_v ? 1 : 0;
}

void FakeQuantCache::encode_resume(Cmd& cmd, uint32_t layer) {
  encode_seal(cmd, layer, true, calibrated_[layer] != 0 && policy_.needs_histogram());
  calibrating_ = false;
}

void FakeQuantCache::end_forward(uint32_t pos, uint32_t n) {
  Fp16Cache::end_forward(pos, n);
  if (seal_to_ <= sealed_) return;
  sealed_ = seal_to_;
  if (!policy_.needs_histogram()) return;
  RkvCounters* c = counters_.as<RkvCounters>();
  RkvTau* t = tau_.as<RkvTau>();
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    if (!calibrated_[l]) continue;
    if (prof_.kbits != 16) policy_.update(c[2 * l], t[2 * l], sealed_);
    if (prof_.vbits != 16) policy_.update(c[2 * l + 1], t[2 * l + 1], sealed_);
  }
}

std::vector<uint8_t> FakeQuantCache::save() const {
  fatal("the fake-quantized cache cannot return to an earlier length");
}

void FakeQuantCache::restore(const std::vector<uint8_t>&) {
  fatal("the fake-quantized cache cannot return to an earlier length");
}

FakeQuantCache::Totals FakeQuantCache::totals(int stream) const {
  Totals s;
  const RkvCounters* c = counters_.as<RkvCounters>();
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    s.sealed += c[2 * l + stream].sealed;
    s.rescued += c[2 * l + stream].rescued;
    s.overflow += c[2 * l + stream].overflow;
  }
  return s;
}

// ---- RescueKV cache -------------------------------------------------------------------

RescueKvCache::RescueKvCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity,
                           const QuantProfile& p, uint32_t max_chunk, uint32_t target_parts)
    : dev_(dev), al_(al), dims_(dims), prof_(p), max_chunk_(std::max(1u, max_chunk)),
      target_parts_(std::max(1u, target_parts)) {
  auto ok_bits = [](int b) { return b == 3 || b == 4 || b == 8; };
  if (!ok_bits(p.kbits) || !ok_bits(p.vbits)) fatal("RescueKV stores 3, 4 or 8 bits per element");
  if (p.center > 1) fatal("RescueKV centers Keys only");
  if (!(p.rho >= 0 && p.rho <= 1)) fatal("rescue rate must be between 0 and 1");
  if (dims.head_dim != RKV_D) fatal("RescueKV needs head dimension 128");
  cap_ = (capacity + RKV_BLOCK - 1) / RKV_BLOCK * RKV_BLOCK;
  T_ = sealed_after(cap_);
  scratch_rows_ = max_chunk_ + RKV_HOT;
  policy_.init(p, dims.n_kv, T_);

  const size_t L = dims.n_layer, H = dims.n_kv, T = T_, row = RKV_D * sizeof(uint16_t);
  kcodes_ = alloc(L * H * T * code_bytes(0));
  vcodes_ = alloc(L * H * T * code_bytes(1));
  kscale_ = alloc(L * H * T * sizeof(uint16_t));
  vscale_ = alloc(L * H * T * sizeof(uint16_t));
  kdir_ = alloc(L * H * (T / RKV_BLOCK) * 2 * sizeof(uint32_t));
  vdir_ = alloc(L * H * (T / RKV_BLOCK) * 2 * sizeof(uint32_t));
  pool_ = alloc(L * pool_layer_bytes());
  hot_k_ = alloc(L * H * RKV_HOT * row);
  hot_v_ = alloc(L * H * RKV_HOT * row);
  scr_k_ = alloc(max_chunk_ > 1 ? H * scratch_rows_ * row : 0);
  scr_v_ = alloc(max_chunk_ > 1 ? H * scratch_rows_ * row : 0);
  counters_ = alloc(L * 2 * sizeof(RkvCounters));
  tau_ = alloc(L * 2 * sizeof(RkvTau));
  mu_ = alloc(L * H * RKV_D * sizeof(float));
  part_ = al_.alloc("attn_scratch", size_t(dims.n_head) * (target_parts_ + 1) * RKV_PART * sizeof(float));
  ppart_ = al_.alloc("attn_scratch", max_chunk_ > 1 ? prefill_part_bytes(dims) : 16);
  prefill_fast_layout(dev_);
  reset();
}

void RescueKvCache::set_target_parts(uint32_t p) {
  p = std::max(1u, p);
  if (p > target_parts_) {
    al_.free(part_);
    part_ = al_.alloc("attn_scratch", size_t(dims_.n_head) * (p + 1) * RKV_PART * sizeof(float));
  }
  target_parts_ = p;
}

FnConsts RescueKvCache::format_consts() const {
  FnConsts fc;
  fc.u(RKV_FC_KBITS, uint32_t(prof_.kbits))
      .u(RKV_FC_VBITS, uint32_t(prof_.vbits))
      .b(RKV_FC_KLLOYD, prof_.klloyd)
      .b(RKV_FC_VLLOYD, prof_.vlloyd)
      .b(RKV_FC_POOL8, prof_.pool8);
  return fc;
}

size_t RescueKvCache::pool_layer_bytes() const {
  const size_t rows = 2 * size_t(policy_.slots());
  const size_t bytes = prof_.pool8 ? rows * (RKV_D + sizeof(uint16_t)) : rows * RKV_D * sizeof(uint16_t);
  return (bytes + 255) / 256 * 256;
}

Buffer RescueKvCache::alloc(size_t bytes) {
  // Metal has no empty buffers; a 16-byte one keeps every binding valid.
  bytes = std::max<size_t>(bytes, 16);
  if (bytes > dev_.max_buffer_length())
    fatal("RescueKV buffer of " + std::to_string(bytes) + " bytes exceeds maxBufferLength " +
          std::to_string(dev_.max_buffer_length()));
  return al_.alloc("kv", bytes);
}

RescueKvCache::~RescueKvCache() {
  for (Buffer* b : {&kcodes_, &vcodes_, &kscale_, &vscale_, &kdir_, &vdir_, &pool_, &hot_k_, &hot_v_, &scr_k_, &scr_v_,
                    &counters_, &tau_, &mu_, &part_, &ppart_})
    al_.free(*b);
}

void RescueKvCache::reset() {
  len_ = sealed_ = seal_to_ = 0;
  fwd_pos_ = fwd_n_ = 0;
  calibrating_ = split_pending_ = false;
  std::memset(counters_.data(), 0, counters_.size());
  const RkvTau t0 = policy_.initial();
  for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i) tau_.as<RkvTau>()[i] = t0;
  calibrated_.assign(dims_.n_layer, policy_.needs_histogram() ? 0 : 1);
  mu_ready_.assign(dims_.n_layer, 0);
  std::memset(mu_.data(), 0, mu_.size());
}

uint32_t RescueKvCache::code_bytes(int stream) const { return 16u * uint32_t(stream == 0 ? prof_.kbits : prof_.vbits); }

size_t RescueKvCache::ring_off(uint32_t layer) const {
  return size_t(layer) * dims_.n_kv * RKV_HOT * RKV_D * sizeof(uint16_t);
}

void RescueKvCache::begin_forward(uint32_t pos, uint32_t n) {
  if (pos != len_) fatal("RescueKV cache: a forward must start at the current length (rewinding is not supported)");
  fwd_pos_ = pos;
  fwd_n_ = n;
  seal_to_ = std::max(sealed_, std::min(sealed_after(pos + n), T_));
  calibrating_ = split_pending_ = false;
}

void RescueKvCache::encode_copy(Cmd& cmd, uint32_t layer, uint32_t p0, uint32_t count, bool to_scratch) {
  RkvCopyArgs a{};
  a.p0 = p0;
  a.src = to_scratch ? ring_rows() : scratch_rows();
  a.dst = to_scratch ? scratch_rows() : ring_rows();
  const size_t ro = ring_off(layer);
  cmd.set(dev_.pipeline("rkv_copy_rows"));
  if (to_scratch) {
    cmd.buf(0, hot_k_.get(), ro);
    cmd.buf(1, hot_v_.get(), ro);
    cmd.buf(2, scr_k_.get());
    cmd.buf(3, scr_v_.get());
  } else {
    cmd.buf(0, scr_k_.get());
    cmd.buf(1, scr_v_.get());
    cmd.buf(2, hot_k_.get(), ro);
    cmd.buf(3, hot_v_.get(), ro);
  }
  cmd.arg(4, a);
  cmd.dispatch(count, dims_.n_kv, 1, 32);
}

void RescueKvCache::encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  if (pos != fwd_pos_ || n != fwd_n_) fatal("RescueKV cache: encode_layer outside begin_forward");
  if (pos + n > cap_) fatal("RescueKV cache is full: capacity " + std::to_string(cap_));
  calibrating_ = split_pending_ = false;
  const bool prefill = n > 1;
  if (prefill && (pos - sealed_) + n > scratch_rows_)
    fatal("prefill chunk of " + std::to_string(n) + " tokens does not fit the scratch of " +
          std::to_string(scratch_rows_) + " rows");

  // Prefill: the hot window goes to the scratch first, so the chunk follows it.
  if (prefill && pos > sealed_) encode_copy(cmd, layer, sealed_, pos - sealed_, true);

  RkvAppendArgs a{};
  a.n_q = dims_.n_head;
  a.n_kv = dims_.n_kv;
  a.pos0 = pos;
  a.n_tok = n;
  a.q_scale = 1.0f / std::sqrt(float(dims_.head_dim));
  a.dst = prefill ? scratch_rows() : ring_rows();
  const size_t ro = ring_off(layer);
  cmd.set(dev_.pipeline("rkv_append", FnConsts().b(RKV_FC_ROTATE, prof_.rotate)));
  cmd.buf(0, io.q);
  cmd.buf(1, io.k);
  cmd.buf(2, io.v);
  cmd.buf(3, io.q_att);
  cmd.buf(4, prefill ? scr_k_.get() : hot_k_.get(), prefill ? 0 : ro);
  cmd.buf(5, prefill ? scr_v_.get() : hot_v_.get(), prefill ? 0 : ro);
  cmd.arg(6, a);
  cmd.dispatch(dims_.n_head + dims_.n_kv, n, 1, 32);

  if (prefill) encode_prefill_attention(cmd, layer, pos, n, io);
  else encode_decode_attention(cmd, layer, pos, io);

  if (seal_to_ > sealed_) {
    if ((prof_.center & 1u) && !mu_ready_[layer]) {
      // The mean of the Keys present at the first seal, at most the first
      // 512, without the first token. Fixed from then on.
      if (sealed_ != 0) fatal("RescueKV cache: Key mean after the first seal");
      RkvMeanArgs m{};
      m.p0 = 1;
      m.p1 = std::min(pos + n, 512u);
      m.src = prefill ? scratch_rows() : ring_rows();
      cmd.set(dev_.pipeline("rkv_mean"));
      cmd.buf(0, prefill ? scr_k_.get() : hot_k_.get(), prefill ? 0 : ro);
      cmd.buf(1, mu_.get(), size_t(layer) * dims_.n_kv * RKV_D * sizeof(float));
      cmd.arg(2, m);
      cmd.dispatch(dims_.n_kv, 1, 1, 32);
      mu_ready_[layer] = 1;
    }
    if (!calibrated_[layer]) {
      encode_seal(cmd, layer, true);  // stats only; the real seal follows the sync
      calibrating_ = true;
      return;
    }
    if (split_seal_) {
      split_pending_ = true;  // benchmarks: encode_resume seals
      return;
    }
    encode_seal(cmd, layer, false);
  }
  encode_scatter(cmd, layer);
}

bool RescueKvCache::block_attention() const {
  const uint32_t G = dims_.group();
  return !tok_attn_ && (G == 1 || G == 2 || G == 4);
}

void RescueKvCache::encode_decode_attention(Cmd& cmd, uint32_t layer, uint32_t pos, const LayerIO& io) {
  const PartPlan plan = plan_parts(sealed_, target_parts_);
  RkvAttnArgs a{};
  a.n_tokens = sealed_;
  a.part_tokens = plan.part_tokens;
  a.n_parts = plan.n_parts;
  a.parts_total = plan.n_parts + 1;  // + the hot window
  a.head_stride = T_;
  a.n_hot = pos + 1 - sealed_;
  a.hot_first = sealed_;
  a.slots = policy_.slots();
  a.center = prof_.center & 1u;
  const size_t L = layer, H = dims_.n_kv, T = T_, nb = T_ / RKV_BLOCK, ro = ring_off(layer);
  FnConsts fc = format_consts();
  fc.u(RKV_FC_G, dims_.group());
  cmd.set(dev_.pipeline(block_attention() ? "rkv_attn_map" : "rkv_attn_map_tok", fc));
  cmd.buf(0, io.q_att);
  cmd.buf(1, kcodes_.get(), L * H * T * code_bytes(0));
  cmd.buf(2, vcodes_.get(), L * H * T * code_bytes(1));
  cmd.buf(3, kscale_.get(), L * H * T * sizeof(uint16_t));
  cmd.buf(4, vscale_.get(), L * H * T * sizeof(uint16_t));
  cmd.buf(5, kdir_.get(), L * H * nb * 2 * sizeof(uint32_t));
  cmd.buf(6, vdir_.get(), L * H * nb * 2 * sizeof(uint32_t));
  cmd.buf(7, pool_.get(), L * pool_layer_bytes());
  cmd.buf(8, hot_k_.get(), ro);
  cmd.buf(9, hot_v_.get(), ro);
  cmd.buf(10, mu_.get(), L * H * RKV_D * sizeof(float));
  cmd.buf(11, part_.get());
  cmd.arg(12, a);
  cmd.dispatch(plan.n_parts + 1, dims_.n_kv, 1, 32);
  cmd.set(dev_.pipeline("rkv_attn_merge", FnConsts().b(RKV_FC_ROTATE, prof_.rotate)));
  cmd.buf(0, part_.get());
  cmd.buf(1, io.attn);
  cmd.arg(2, a);
  cmd.dispatch(dims_.n_head, 1, 1, 32);
}

void RescueKvCache::encode_prefill_attention(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  const uint32_t G = dims_.group();
  const PrefillPlan plan = plan_prefill(n, pos + n, dims_.n_kv, G);
  PrefillArgs a{};
  a.n_tok = n;
  a.pos0 = pos;
  a.n_q = dims_.n_head;
  a.head_stride = T_;
  a.n_parts = plan.n_parts;
  a.part_keys = plan.part_keys;
  a.n_sealed = sealed_;
  a.slots = policy_.slots();
  a.center = prof_.center & 1u;
  a.scratch = scratch_rows();
  const size_t L = layer, H = dims_.n_kv, T = T_, nb = T_ / RKV_BLOCK;
  FnConsts fc = format_consts();
  fc.u(RKV_FC_G, G).b(RKV_FC_PF_FAST, prefill_fast_layout(dev_));
  cmd.set(dev_.pipeline("rkv_attn_prefill", fc));
  cmd.buf(0, io.q_att);
  cmd.buf(1, kcodes_.get(), L * H * T * code_bytes(0));
  cmd.buf(2, vcodes_.get(), L * H * T * code_bytes(1));
  cmd.buf(3, kscale_.get(), L * H * T * sizeof(uint16_t));
  cmd.buf(4, vscale_.get(), L * H * T * sizeof(uint16_t));
  cmd.buf(5, kdir_.get(), L * H * nb * 2 * sizeof(uint32_t));
  cmd.buf(6, vdir_.get(), L * H * nb * 2 * sizeof(uint32_t));
  cmd.buf(7, pool_.get(), L * pool_layer_bytes());
  cmd.buf(8, mu_.get(), L * H * RKV_D * sizeof(float));
  cmd.buf(9, scr_k_.get());
  cmd.buf(10, scr_v_.get());
  cmd.buf(11, io.attn);
  cmd.buf(12, ppart_.get());
  cmd.arg(13, a);
  cmd.tgmem(0, (RKV_PF_NK * RKV_D + RKV_PF_SG * RKV_PF_MQ * RKV_PF_NK) * sizeof(uint16_t));
  cmd.dispatch(plan.tg_x, dims_.n_kv, plan.n_parts, 32 * RKV_PF_SG);
  if (plan.n_parts > 1) {
    cmd.set(dev_.pipeline("prefill_merge"));
    cmd.buf(0, ppart_.get());
    cmd.buf(1, io.attn);
    cmd.arg(2, a);
    cmd.dispatch(n * dims_.n_head, 1, 1, 32);
  }
  if (prof_.rotate) {
    cmd.set(dev_.pipeline("rkv_unrotate_rows"));
    cmd.buf(0, io.attn);
    cmd.dispatch(n * dims_.n_head, 1, 1, 32);
  }
}

void RescueKvCache::encode_seal(Cmd& cmd, uint32_t layer, bool stats_only) {
  const bool prefill = fwd_n_ > 1;
  RkvSealArgs a{};
  a.first = sealed_;
  a.head_stride = T_;
  a.layer = layer;
  a.slots = policy_.slots();
  a.sinks = prof_.pool() ? 1u : 0u;
  a.center = prof_.center & 1u;
  a.count = (stats_only || (calibrated_[layer] && policy_.needs_histogram())) ? 1u : 0u;
  a.pool = prof_.pool() ? 1u : 0u;
  a.src = prefill ? scratch_rows() : ring_rows();
  auto pipe = [&](uint32_t sg) {
    FnConsts fc = format_consts();
    fc.b(RKV_FC_STATS, stats_only).u(RKV_FC_TRIGGER, prof_.trigger).u(RKV_FC_SEAL_SG, sg);
    return dev_.pipeline("rkv_seal", fc);
  };
  // One token per simdgroup (1024 threads) when the pipeline allows it,
  // else four tokens per simdgroup (256 threads).
  uint32_t sg = seal_sg_;
  MTL::ComputePipelineState* ps = pipe(sg);
  if (ps->maxTotalThreadsPerThreadgroup() < 32 * sg) {
    sg = 8;
    ps = pipe(sg);
  }
  const size_t L = layer, H = dims_.n_kv, T = T_, nb = T_ / RKV_BLOCK;
  const size_t ro = ring_off(layer);
  cmd.set(ps);
  cmd.buf(0, prefill ? scr_k_.get() : hot_k_.get(), prefill ? 0 : ro);
  cmd.buf(1, prefill ? scr_v_.get() : hot_v_.get(), prefill ? 0 : ro);
  cmd.buf(2, kcodes_.get(), L * H * T * code_bytes(0));
  cmd.buf(3, vcodes_.get(), L * H * T * code_bytes(1));
  cmd.buf(4, kscale_.get(), L * H * T * sizeof(uint16_t));
  cmd.buf(5, vscale_.get(), L * H * T * sizeof(uint16_t));
  cmd.buf(6, kdir_.get(), L * H * nb * 2 * sizeof(uint32_t));
  cmd.buf(7, vdir_.get(), L * H * nb * 2 * sizeof(uint32_t));
  cmd.buf(8, pool_.get(), L * pool_layer_bytes());
  cmd.buf(9, counters_.get(), L * 2 * sizeof(RkvCounters));
  cmd.buf(10, tau_.get(), L * 2 * sizeof(RkvTau));
  cmd.arg(11, a);
  cmd.buf(12, mu_.get(), L * H * RKV_D * sizeof(float));
  cmd.dispatch((seal_to_ - sealed_) / RKV_BLOCK, dims_.n_kv, 2, 32 * sg);
}

// Prefill: the chunk's tokens that stay unsealed go from the scratch to the
// ring. Older ring rows that stay unsealed are already there.
void RescueKvCache::encode_scatter(Cmd& cmd, uint32_t layer) {
  if (fwd_n_ <= 1) return;
  const uint32_t end = fwd_pos_ + fwd_n_, from = std::max(seal_to_, fwd_pos_);
  if (end > from) encode_copy(cmd, layer, from, end - from, false);
}

void RescueKvCache::on_sync(uint32_t layer) {
  if (!calibrating_) return;  // a split seal: nothing to calibrate
  RkvCounters* c = counters_.as<RkvCounters>() + 2 * layer;
  RkvTau* t = tau_.as<RkvTau>() + 2 * layer;
  const bool ok_k = policy_.calibrate(c[0], t[0]);
  const bool ok_v = policy_.calibrate(c[1], t[1]);
  calibrated_[layer] = ok_k && ok_v ? 1 : 0;
}

void RescueKvCache::encode_resume(Cmd& cmd, uint32_t layer) {
  encode_seal(cmd, layer, false);
  encode_scatter(cmd, layer);
  calibrating_ = split_pending_ = false;
}

void RescueKvCache::end_forward(uint32_t pos, uint32_t n) {
  len_ = pos + n;
  if (seal_to_ <= sealed_) return;
  sealed_ = seal_to_;
  if (!policy_.needs_histogram()) return;
  RkvCounters* c = counters_.as<RkvCounters>();
  RkvTau* t = tau_.as<RkvTau>();
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    if (!calibrated_[l]) continue;
    policy_.update(c[2 * l], t[2 * l], sealed_);
    policy_.update(c[2 * l + 1], t[2 * l + 1], sealed_);
  }
}

bool RescueKvCache::is_rescued(uint32_t layer, int stream, uint32_t head, uint32_t pos) const {
  const size_t nb = T_ / RKV_BLOCK;
  const uint32_t* d = (stream == 0 ? kdir_ : vdir_).as<uint32_t>() + ((size_t(layer) * dims_.n_kv + head) * nb + pos / RKV_BLOCK) * 2;
  return (d[0] >> (pos % RKV_BLOCK)) & 1u;
}

void RescueKvCache::lookup(uint32_t layer, int stream, uint32_t head, uint32_t pos, float* out) const {
  const size_t nb = T_ / RKV_BLOCK, H = dims_.n_kv;
  const uint32_t* d = (stream == 0 ? kdir_ : vdir_).as<uint32_t>() + ((size_t(layer) * H + head) * nb + pos / RKV_BLOCK) * 2;
  const uint32_t mask = d[0], base = d[1], bit = 1u << (pos % RKV_BLOCK);
  if (mask & bit) {
    const size_t slot = base + static_cast<uint32_t>(std::popcount(mask & (bit - 1)));
    const size_t slots = policy_.slots(), r = size_t(stream) * slots + slot;
    const uint8_t* p = pool_.as<uint8_t>() + size_t(layer) * pool_layer_bytes();
    if (prof_.pool8) {
      const uint16_t sc = reinterpret_cast<const uint16_t*>(p + 2 * slots * RKV_D)[r];
      ref::dequantize_row8(reinterpret_cast<const int8_t*>(p) + r * RKV_D, sc, out);
    } else {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(p) + r * RKV_D;
      for (int e = 0; e < RKV_D; ++e) out[e] = ref::from_half_bits(row[e]);
    }
    return;
  }
  const size_t at = (size_t(layer) * H + head) * T_ + pos;
  const int bits = stream == 0 ? prof_.kbits : prof_.vbits;
  const bool lloyd = stream == 0 ? prof_.klloyd : prof_.vlloyd;
  const ref::Levels lv = lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform;
  uint8_t codes[RKV_D];
  ref::unpack((stream == 0 ? kcodes_ : vcodes_).as<uint8_t>() + at * code_bytes(stream), bits, codes);
  ref::dequantize(codes, ref::from_half_bits((stream == 0 ? kscale_ : vscale_).as<uint16_t>()[at]), bits, lv, out);
  if (stream == 0 && (prof_.center & 1u)) {
    const float* m = key_mean(layer) + size_t(head) * RKV_D;
    for (int e = 0; e < RKV_D; ++e) out[e] += m[e];
  }
}

void RescueKvCache::hot_row(uint32_t layer, int stream, uint32_t head, uint32_t pos, float* out) const {
  const uint16_t* r = (stream == 0 ? hot_k_ : hot_v_).as<uint16_t>() +
                      ((size_t(layer) * dims_.n_kv + head) * RKV_HOT + (pos & (RKV_HOT - 1))) * RKV_D;
  for (int e = 0; e < RKV_D; ++e) out[e] = ref::from_half_bits(r[e]);
}

const float* RescueKvCache::key_mean(uint32_t layer) const {
  return mu_.as<float>() + size_t(layer) * dims_.n_kv * RKV_D;
}

SealTotals RescueKvCache::totals(int stream) const {
  SealTotals s;
  const RkvCounters* c = counters_.as<RkvCounters>();
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    s.sealed += c[2 * l + stream].sealed;
    s.rescued += c[2 * l + stream].rescued;
    s.overflow += c[2 * l + stream].overflow;
  }
  return s;
}

// Blocks sealed after save() are sealed again after restore(), and pool rows
// claimed after it are claimed again, so the state is the scalars, the
// counters and thresholds, the Key means and the hot rings.
std::vector<uint8_t> RescueKvCache::save() const {
  StateWriter w;
  w.pod(kRkvTag);
  w.pod(cap_);
  w.pod(dims_.n_layer);
  w.pod(len_);
  w.pod(sealed_);
  w.bytes(calibrated_.data(), calibrated_.size());
  w.bytes(mu_ready_.data(), mu_ready_.size());
  w.bytes(counters_.data(), counters_.size());
  w.bytes(tau_.data(), tau_.size());
  w.bytes(mu_.data(), mu_.size());
  w.bytes(hot_k_.data(), hot_k_.size());
  w.bytes(hot_v_.data(), hot_v_.size());
  return std::move(w.b);
}

void RescueKvCache::restore(const std::vector<uint8_t>& state) {
  StateReader r{state};
  uint32_t tag = 0, cap = 0, layers = 0;
  r.pod(tag);
  r.pod(cap);
  r.pod(layers);
  if (tag != kRkvTag || cap != cap_ || layers != dims_.n_layer) fatal("cache state belongs to another cache");
  r.pod(len_);
  r.pod(sealed_);
  r.bytes(calibrated_.data(), calibrated_.size());
  r.bytes(mu_ready_.data(), mu_ready_.size());
  r.bytes(counters_.data(), counters_.size());
  r.bytes(tau_.data(), tau_.size());
  r.bytes(mu_.data(), mu_.size());
  r.bytes(hot_k_.data(), hot_k_.size());
  r.bytes(hot_v_.data(), hot_v_.size());
  seal_to_ = sealed_;
  fwd_pos_ = fwd_n_ = 0;
  calibrating_ = split_pending_ = false;
}

uint64_t RescueKvCache::allocated_bytes() const {
  uint64_t n = 0;
  for (const Buffer* b : {&kcodes_, &vcodes_, &kscale_, &vscale_, &kdir_, &vdir_, &pool_, &hot_k_, &hot_v_, &scr_k_,
                          &scr_v_, &counters_, &tau_, &mu_})
    n += b->get()->allocatedSize();
  return n;
}

uint64_t RescueKvCache::used_bytes() const {
  const uint64_t LH = uint64_t(dims_.n_layer) * dims_.n_kv, row = RKV_D * sizeof(uint16_t);
  uint64_t n = uint64_t(sealed_) * LH * (code_bytes(0) + code_bytes(1) + 2 * sizeof(uint16_t));
  n += uint64_t(sealed_ / RKV_BLOCK) * LH * 2 * 2 * sizeof(uint32_t);
  const RkvCounters* c = counters_.as<RkvCounters>();
  const uint64_t prow = prof_.pool8 ? RKV_D + sizeof(uint16_t) : row;
  for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i) n += uint64_t(std::min(c[i].next, policy_.slots())) * prow;
  n += uint64_t(len_ - sealed_) * LH * 2 * row;
  return n;
}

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

void encode_fp16_attention(Device& dev, Cmd& cmd, const Fp16AttnCall& c) {
  const PartPlan plan = plan_parts(c.n_tokens, c.target_parts);
  RkvAttnArgs a{};
  a.n_tokens = c.n_tokens;
  a.part_tokens = plan.part_tokens;
  a.n_parts = plan.n_parts;
  a.parts_total = plan.n_parts;
  a.head_stride = c.head_stride;
  FnConsts fc;
  fc.u(RKV_FC_G, c.group);
  cmd.set(dev.pipeline("fp16_attn_map", fc));
  cmd.buf(0, c.q, c.q_off);
  cmd.buf(1, c.k, c.k_off);
  cmd.buf(2, c.v, c.v_off);
  cmd.buf(3, c.part);
  cmd.arg(4, a);
  cmd.dispatch(plan.n_parts, c.kv_heads, 1, 32);
  cmd.set(dev.pipeline("fp16_attn_merge"));
  cmd.buf(0, c.part);
  cmd.buf(1, c.out, c.out_off);
  cmd.arg(2, a);
  cmd.dispatch(c.kv_heads * c.group, 1, 1, 32);
}

PrefillPlan plan_prefill(uint32_t n_tok, uint32_t kend, uint32_t kv_heads, uint32_t group) {
  if (group == 0 || RKV_PF_MQ % group != 0) fatal("prefill attention needs 16 / (query heads per KV head) to be whole");
  const uint32_t per_tg = RKV_PF_SG * (RKV_PF_MQ / group);
  PrefillPlan p;
  p.tg_x = (n_tok + per_tg - 1) / per_tg;
  uint32_t parts = std::max(1u, kPrefillTargetTg / (p.tg_x * kv_heads));
  parts = std::min(parts, std::max(1u, kend / 512));
  p.part_keys = ((kend + parts - 1) / parts + RKV_PF_NK - 1) / RKV_PF_NK * RKV_PF_NK;
  p.n_parts = (kend + p.part_keys - 1) / p.part_keys;
  return p;
}

namespace {

int g_layout_force = -1;
std::map<const MTL::Device*, bool> g_layout;

// Runs prefill_layout_probe and compares every lane's element coordinates
// with the layout the fast path assumes (mpp_attn.h).
bool probe_layout(Device& dev) {
  auto buf = NS::TransferPtr(dev.mtl()->newBuffer(32 * 512 * sizeof(int32_t), MTL::ResourceStorageModeShared));
  std::memset(buf->contents(), 0xff, buf->length());
  {
    Cmd cmd(dev);
    cmd.set(dev.pipeline("prefill_layout_probe"));
    cmd.buf(0, buf.get());
    cmd.dispatch(1, 1, 1, 32);
    cmd.run();
  }
  const int32_t* p = static_cast<const int32_t*>(buf->contents());
  for (uint32_t lane = 0; lane < 32; ++lane) {
    const int32_t* q = p + lane * 512;
    if (q[0] != RKV_PF_NK / 2 || q[1] != 64) return false;
    const uint32_t r0 = ((lane >> 1) & 3) | (((lane >> 4) & 1) << 2);
    const uint32_t c0 = 4 * ((lane & 1) | (((lane >> 3) & 1) << 1));
    auto matches = [&](const int32_t* e, uint32_t n) {
      for (uint32_t i = 0; i < n; ++i) {
        const int32_t col = int32_t(16 * (i / 8) + c0 + i % 4), row = int32_t(r0 + 8 * ((i / 4) % 2));
        if (e[3 * i] != col || e[3 * i + 1] != row || e[3 * i + 2] != 1) return false;
      }
      return true;
    };
    if (!matches(q + 2, RKV_PF_NK / 2) || !matches(q + 200, 64)) return false;
  }
  return true;
}

}  // namespace

bool prefill_fast_layout(Device& dev) {
  if (g_layout_force >= 0) return g_layout_force == 1;
  auto it = g_layout.find(dev.mtl());
  if (it == g_layout.end()) it = g_layout.emplace(dev.mtl(), probe_layout(dev)).first;
  return it->second;
}

void force_prefill_layout(int mode) { g_layout_force = mode; }

size_t prefill_part_bytes(const ModelDims& dims) {
  // Partitions are only made while tg_x * kv_heads <= kPrefillTargetTg / 2,
  // so n_parts * n_tok <= kPrefillTargetTg / kv_heads * per_tg.
  const uint32_t per_tg = RKV_PF_SG * (RKV_PF_MQ / std::max(1u, dims.group()));
  const size_t rows = size_t(kPrefillTargetTg / std::max(1u, dims.n_kv) + 1) * per_tg;
  return rows * dims.n_head * RKV_PART * sizeof(float);
}

void encode_fp16_prefill(Device& dev, Cmd& cmd, const Fp16PrefillCall& c) {
  const PrefillPlan plan = plan_prefill(c.n_tok, c.pos0 + c.n_tok, c.kv_heads, c.group);
  PrefillArgs a{};
  a.n_tok = c.n_tok;
  a.pos0 = c.pos0;
  a.n_q = c.kv_heads * c.group;
  a.head_stride = c.head_stride;
  a.n_parts = plan.n_parts;
  a.part_keys = plan.part_keys;
  cmd.set(dev.pipeline("fp16_attn_prefill",
                       FnConsts().u(RKV_FC_G, c.group).b(RKV_FC_PF_FAST, prefill_fast_layout(dev))));
  cmd.buf(0, c.q);
  cmd.buf(1, c.k, c.k_off);
  cmd.buf(2, c.v, c.v_off);
  cmd.buf(3, c.out);
  cmd.buf(4, c.part);
  cmd.arg(5, a);
  cmd.tgmem(0, (RKV_PF_NK * RKV_D + RKV_PF_SG * RKV_PF_MQ * RKV_PF_NK) * sizeof(uint16_t));
  cmd.dispatch(plan.tg_x, c.kv_heads, plan.n_parts, 32 * RKV_PF_SG);
  if (plan.n_parts > 1) {
    cmd.set(dev.pipeline("prefill_merge"));
    cmd.buf(0, c.part);
    cmd.buf(1, c.out);
    cmd.arg(2, a);
    cmd.dispatch(c.n_tok * a.n_q, 1, 1, 32);
  }
}

// ---- FP16 cache ----------------------------------------------------------------------

Fp16Cache::Fp16Cache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, uint32_t target_parts)
    : dev_(dev), al_(al), dims_(dims), cap_((capacity + RKV_BLOCK - 1) / RKV_BLOCK * RKV_BLOCK), target_parts_(target_parts) {
  const size_t per_stream = size_t(dims_.n_layer) * dims_.n_kv * cap_ * dims_.head_dim * sizeof(uint16_t);
  k_ = al_.alloc("kv", per_stream);
  v_ = al_.alloc("kv", per_stream);
  const uint32_t max_parts = std::max(1u, target_parts_);
  part_ = al_.alloc("attn_scratch", size_t(dims_.n_head) * max_parts * RKV_PART * sizeof(float));
  ppart_ = al_.alloc("attn_scratch", prefill_part_bytes(dims_));
  prefill_fast_layout(dev_);
}

void Fp16Cache::set_target_parts(uint32_t p) {
  p = std::max(1u, p);
  if (p > std::max(1u, target_parts_)) {
    al_.free(part_);
    part_ = al_.alloc("attn_scratch", size_t(dims_.n_head) * p * RKV_PART * sizeof(float));
  }
  target_parts_ = p;
}

Fp16Cache::~Fp16Cache() {
  al_.free(k_);
  al_.free(v_);
  al_.free(part_);
  al_.free(ppart_);
}

size_t Fp16Cache::layer_offset(uint32_t layer) const {
  return size_t(layer) * dims_.n_kv * cap_ * dims_.head_dim * sizeof(uint16_t);
}

uint64_t Fp16Cache::allocated_bytes() const { return k_.get()->allocatedSize() + v_.get()->allocatedSize(); }

std::vector<uint8_t> Fp16Cache::save() const {
  StateWriter w;
  w.pod(kFp16Tag);
  w.pod(cap_);
  w.pod(len_);
  return std::move(w.b);
}

void Fp16Cache::restore(const std::vector<uint8_t>& state) {
  StateReader r{state};
  uint32_t tag = 0, cap = 0;
  r.pod(tag);
  r.pod(cap);
  if (tag != kFp16Tag || cap != cap_) fatal("cache state belongs to another cache");
  r.pod(len_);
}

uint64_t Fp16Cache::used_bytes() const {
  return uint64_t(len_) * dims_.n_layer * dims_.n_kv * dims_.head_dim * 2 * sizeof(uint16_t);
}

void Fp16Cache::encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  if (pos + n > cap_) fatal("FP16 cache is full: capacity " + std::to_string(cap_));
  const size_t off = layer_offset(layer);
  RopeArgs ra{};
  ra.n_q = dims_.n_head;
  ra.n_kv = dims_.n_kv;
  ra.pos0 = pos;
  ra.n_tok = n;
  ra.q_scale = 1.0f / std::sqrt(float(dims_.head_dim));
  ra.head_stride = cap_;
  cmd.set(dev_.pipeline("fp16_append"));
  cmd.buf(0, io.q);
  cmd.buf(1, io.k);
  cmd.buf(2, io.v);
  cmd.buf(3, io.q_att);
  cmd.buf(4, k_.get(), off);
  cmd.buf(5, v_.get(), off);
  cmd.arg(6, ra);
  cmd.dispatch(dims_.n_head + dims_.n_kv, n, 1, 32);
  if (n == 1) {
    encode_fp16_attention(dev_, cmd, {io.q_att, 0, k_.get(), off, v_.get(), off, part_.get(), io.attn, 0, pos + 1, cap_,
                                      dims_.n_kv, dims_.group(), target_parts_});
  } else {
    encode_fp16_prefill(dev_, cmd,
                        {io.q_att, k_.get(), off, v_.get(), off, io.attn, ppart_.get(), n, pos, cap_, dims_.n_kv, dims_.group()});
  }
}

}  // namespace rkv
