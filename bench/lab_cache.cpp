#include "lab_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "bench_util.h"
#include "error.h"

namespace rkv::bench {

LabCache::LabCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, const LabProfile& p, uint32_t max_chunk,
                   const KeyFacts& facts)
    : Fp16Cache(dev, al, dims, capacity), prof_(p), keeper_(p, dims, capacity), planes_(p, dims, capacity),
      packed_bytes_(lab_bytes(p, dims, capacity, max_chunk)) {
  const size_t heads = size_t(dims.n_layer) * dims.n_kv;
  mu_ = al.alloc("kv_meta", 2 * heads * RKV_D * sizeof(float));
  if (p.nested) {
    bits_ = al.alloc("kv_meta", 2 * heads * cap_);
    code_ = al.alloc("kv_meta", 2 * heads * cap_ * 4);
  }
  if (p.by_output) power_ = al.alloc("kv_meta", heads * sizeof(float));
  if (p.q.balanced) balance_keys(facts.balance);
  if (p.rope_mean()) {
    rope_ = RopeMeans(al, dims, cap_ / RKV_BLOCK, facts.inv_freq);
    block_mean_ = al.alloc("kv_meta", row_off(dims.n_layer, 0));
    block_query_ = al.alloc("kv_meta", row_off(dims.n_layer, 0));
  }
  reset();
}

void LabCache::reset() {
  Fp16Cache::reset();
  keeper_.reset();
  planes_.reset();
  if (prof_.nested) std::memset(code_.data(), 0, code_.size());
  std::memset(mu_.data(), 0, mu_.size());
  rope_.reset();
  query2_.assign(size_t(dims_.n_layer) * dims_.n_kv, 0.0);
  value2_ = query2_;
  queries_ = 0;
  sealed_ = 0;
  have_mean_ = false;
}

void LabCache::encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  Fp16Cache::encode_layer(cmd, layer, pos, n, io);
  if (rope_.on()) rope_.encode_sums(dev_, cmd, layer, pos, n, io.q, io.k);
  if (!prof_.by_output) return;
  const uint32_t shape[4] = {n, dims_.n_head / dims_.n_kv, dims_.n_kv, 0};  // a uint3 takes 16 bytes
  cmd.set(dev_.pipeline("lab_query_power"));
  cmd.buf(0, io.q);
  cmd.buf(1, power_.get(), size_t(layer) * dims_.n_kv * sizeof(float));
  cmd.arg(2, shape);
  cmd.dispatch(dims_.n_kv, 1, 1, 32);
}

std::vector<double> LabCache::output_weights() const {
  const uint32_t H = dims_.n_kv, L = dims_.n_layer, G = dims_.n_head / H;
  std::vector<double> w(size_t(L) * 2 * H, 1.0);
  for (uint32_t l = 0; l < L; ++l)
    for (uint32_t h = 0; h < H; ++h) {
      // The spread of the Values of a head around their mean stands for |v - o|^2.
      const float* mean = mu_.as<float>() + (size_t(L + l) * H + h) * RKV_D;
      double m2 = 0;
      for (int e = 0; e < RKV_D; ++e) m2 += double(mean[e]) * mean[e];
      const size_t lh = size_t(l) * H + h;
      const double spread = std::max(value2_[lh] / sealed_ - m2, 0.0);
      w[(size_t(l) * 2) * H + h] = query2_[lh] / (queries_ * G) * spread / (double(RKV_D) * RKV_D);
    }
  return w;
}

FnConsts LabCache::format() const {
  FnConsts fc;
  fc.b(RKV_FC_ROTATE, prof_.q.rotate).u(RKV_FC_KBITS, uint32_t(prof_.q.kbits)).u(RKV_FC_VBITS, uint32_t(prof_.q.vbits));
  fc.b(RKV_FC_KLLOYD, prof_.q.klloyd).b(RKV_FC_VLLOYD, prof_.q.vlloyd).u(RKV_FC_TRIGGER, RKV_TRIG_NONE).b(RKV_FC_STATS, false);
  return fc;
}

LabNestArgs LabCache::nest_args(uint32_t s, uint32_t first, uint32_t n) const {
  const ref::Nested nest = prof_.nest(s);
  LabNestArgs a{};
  a.first = first;
  a.n = n;
  a.head_stride = cap_;
  a.stream = s;
  a.center = (prof_.q.center >> s) & 1u;
  a.base = uint32_t(nest.base);
  a.step = nest.step;
  a.full = float(prof_.full[s]);
  for (int i = 0; i < 8 && nest.base + i <= 8; ++i) a.gain[i] = ref::nested_gain(nest, nest.base + i, prof_.full[s]);
  a.blocks = rope_.on() ? cap_ / RKV_BLOCK : 0;
  a.turn = prof_.turn;
  a.aim = prof_.aim;
  return a;
}

void LabCache::bind_means(Cmd& cmd, uint32_t s) const {
  const size_t heads = size_t(dims_.n_layer) * dims_.n_kv;
  if (s == 0 && prof_.turn) cmd.buf(3, block_mean_.get());
  else cmd.buf(3, mu_.get(), s * heads * RKV_D * sizeof(float));
  cmd.buf(6, (rope_.on() ? block_query_ : mu_).get());
}

void LabCache::end_forward(uint32_t pos, uint32_t n) {
  Fp16Cache::end_forward(pos, n);
  if (prof_.by_output) {
    for (size_t i = 0; i < query2_.size(); ++i) query2_[i] += power_.as<float>()[i];
    queries_ += n;
  }
  const uint32_t to = lab_sealed(len_, prof_.window);
  if (to > sealed_) seal(sealed_, to - sealed_);
}

void LabCache::seal(uint32_t first, uint32_t n) {
  const uint32_t heads = dims_.n_layer * dims_.n_kv;
  const MTL::Buffer* x[2] = {k_.get(), v_.get()};
  LabArgs a{};
  a.first = first;
  a.n = n;
  a.head_stride = cap_;
  if (prof_.format != LabProfile::Format::Rescue) {
    Cmd cmd(dev_);
    for (uint32_t s = 0; s < 2; ++s) {
      a.bits = uint32_t(s == 0 ? prof_.q.kbits : prof_.q.vbits);
      const bool blocks = prof_.format == LabProfile::Format::Kivi && s == 0;
      cmd.set(dev_.pipeline(blocks ? "lab_affine_blocks" : "lab_affine_rows"));
      cmd.buf(0, x[s]);
      cmd.arg(1, a);
      cmd.dispatch(blocks ? n / RKV_BLOCK : n, heads, 1, 32);
    }
    cmd.run();
    sealed_ = first + n;
    return;
  }

  a.blocks = rope_.on() ? cap_ / RKV_BLOCK : 0;
  a.turn = prof_.turn;
  a.aim = prof_.aim;
  static_assert(sizeof(Measured) == 12);  // a packed_float3
  const size_t measured_bytes = size_t(heads) * n * sizeof(Measured);
  if (measured_.size() < 2 * measured_bytes) measured_ = al_.alloc("kv_meta", 2 * measured_bytes);
  {
    Cmd cmd(dev_);
    for (uint32_t l = 0; l < dims_.n_layer && rope_.on(); ++l) {
      const size_t to = row_off(l, first / RKV_BLOCK);
      rope_.encode_rows(dev_, cmd, l, first / RKV_BLOCK, n / RKV_BLOCK, {block_mean_.get(), to, block_query_.get(), to, cap_ / RKV_BLOCK},
                        false, prof_.q.balanced ? bal_.get() : nullptr, size_t(l) * dims_.n_kv * RKV_D * sizeof(float));
    }
    if (prof_.q.center != 0 && !have_mean_) {
      // As the real cache: the mean of the tokens present at the first seal
      // (at most 511), without the first token; fixed from then on.
      MeanArgs m{};
      m.first = 1;
      m.count = std::min(len_, 512u) - 1;
      m.head_stride = cap_;
      cmd.set(dev_.pipeline("fq_mean"));
      cmd.buf(0, k_.get());
      cmd.buf(1, v_.get());
      cmd.buf(2, mu_.get());
      cmd.arg(3, m);
      cmd.dispatch(heads, 2, 1, 32);
      have_mean_ = true;
    }
    for (uint32_t s = 0; s < 2; ++s) {
      a.stream = s;
      a.center = (prof_.q.center >> s) & 1u;
      cmd.set(dev_.pipeline(prof_.nested ? "lab_nest_measure" : "lab_measure", format()));
      cmd.buf(0, x[s]);
      cmd.buf(1, measured_.get(), s * measured_bytes);
      if (prof_.nested) cmd.arg(2, nest_args(s, first, n));
      else cmd.arg(2, a);
      bind_means(cmd, s);
      cmd.dispatch(n, heads, 1, 32);
    }
    cmd.run();
  }
  // [2][L][H][n] -> [L][2][H][n]
  const Measured* from = measured_.as<Measured>();
  std::vector<Measured> m(size_t(heads) * 2 * n);
  const size_t part = size_t(dims_.n_kv) * n;
  for (size_t l = 0; l < dims_.n_layer; ++l)
    for (size_t s = 0; s < 2; ++s) std::copy_n(from + (s * dims_.n_layer + l) * part, part, m.begin() + long((2 * l + s) * part));
  // Both errors of a token count more if its Key fits the expected query.
  const uint32_t H = dims_.n_kv;
  auto counted = [&](double times) {
    std::vector<Measured> w = m;
    for (size_t l = 0; l < dims_.n_layer && times > 0; ++l)
      for (size_t h = 0; h < H; ++h)
        for (size_t i = 0; i < n; ++i) {
          Measured &k = w[((2 * l) * H + h) * n + i], &v = w[((2 * l + 1) * H + h) * n + i];
          const double by = std::isfinite(k.score) ? std::exp(std::min(2 * times * double(k.score), 60.0)) : 1.0;
          k.err2 = float(k.err2 * by);
          v.err2 = float(v.err2 * by);
        }
    return w;
  };
  const std::vector<uint32_t> leave = keeper_.add(first, n, counted(prof_.seen).data());

  // The rows of each stream, as rows of its buffer. A row that leaves later
  // is quantized from its INT8 values: a packed cache would return to the codes
  // it made from the FP16 values, which differ in few elements.
  std::vector<uint32_t> list[2], stay[2], shorter[2];
  auto sort_out = [&](const std::vector<uint32_t>& rows, std::vector<uint32_t> (&to)[2]) {
    for (uint32_t r : rows) {
      const uint32_t h = r / cap_ % H, ls = r / cap_ / H;
      if (prof_.touches(ls / 2, ls % 2)) to[ls % 2].push_back((ls / 2 * H + h) * cap_ + r % cap_);
    }
  };
  sort_out(leave, list);
  if (prof_.q.pool8 && keeper_.keeps_any())
    for (uint32_t l = 0; l < dims_.n_layer; ++l)
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < H; ++h)
          for (uint32_t t = first; t < first + n; ++t)
            if (prof_.touches(l, s) && keeper_.kept(keeper_.row(l, s, h, t))) stay[s].push_back((l * H + h) * cap_ + t);
  if (prof_.nested) {
    std::vector<double> weight;
    if (prof_.by_output) {
      for (size_t l = 0; l < dims_.n_layer; ++l)
        for (size_t h = 0; h < H; ++h)
          for (uint32_t i = 0; i < n; ++i) {
            const float v2 = m[((2 * l + 1) * H + h) * n + i].norm2;
            if (std::isfinite(v2)) value2_[l * H + h] += v2;
          }
      sealed_ = first + n;
      weight = output_weights();
    }
    sort_out(planes_.add(first, n, counted(prof_.plane_seen).data(), weight.data()), shorter);
    auto set_bits = [&](uint32_t s, uint32_t r) {  // r: row of the stream
      const uint32_t h = r / cap_;
      bits_.as<uint8_t>()[(size_t(s) * heads + h) * cap_ + r % cap_] = uint8_t(planes_.bits(keeper_.row(h / H, s, h % H, r % cap_)));
    };
    for (uint32_t s = 0; s < 2; ++s) {
      for (uint32_t r : shorter[s]) set_bits(s, r);
      for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t t = first; t < first + n; ++t) set_bits(s, h * cap_ + t);
    }
  }
  // Older rows that lose bits first; then the rows to code, with the bits they have now.
  Cmd cmd(dev_);
  run_rows(cmd, "lab_nest_shorten", shorter, rows_[2], a);
  run_rows(cmd, prof_.nested ? "lab_nest_rows" : "lab_quantize_rows", list, rows_[0], a);
  run_rows(cmd, "lab_int8_rows", stay, rows_[1], a);
  cmd.run();
  sealed_ = first + n;
}

void LabCache::run_rows(Cmd& cmd, const char* kernel, const std::vector<uint32_t> (&list)[2], Buffer& rows, LabArgs a) {
  const size_t total = list[0].size() + list[1].size();
  if (total == 0) return;
  if (rows.size() < total * sizeof(uint32_t)) rows = al_.alloc("kv_meta", total * sizeof(uint32_t));
  size_t at = 0;
  for (uint32_t s = 0; s < 2; ++s) {
    if (list[s].empty()) continue;
    std::copy(list[s].begin(), list[s].end(), rows.as<uint32_t>() + at);
    a.stream = s;
    a.center = (prof_.q.center >> s) & 1u;
    a.full = float(prof_.full[s]);
    cmd.set(dev_.pipeline(kernel, format()));
    cmd.buf(0, (s == 0 ? k_ : v_).get());
    cmd.buf(1, rows.get(), at * sizeof(uint32_t));
    const size_t heads = size_t(dims_.n_layer) * dims_.n_kv;
    bind_means(cmd, s);
    if (prof_.nested) {
      cmd.arg(2, nest_args(s, a.first, a.n));
      cmd.buf(4, bits_.get(), size_t(s) * heads * cap_);
      cmd.buf(5, code_.get(), size_t(s) * heads * cap_ * 4);
    } else {
      cmd.arg(2, a);
    }
    cmd.dispatch(uint32_t(list[s].size()), 1, 1, 32);
    at += list[s].size();
  }
}

SealTotals LabCache::totals(int stream) const { return keeper_.totals(uint32_t(stream)); }

std::vector<uint8_t> LabCache::save() const { fatal("an experimental cache cannot return to an earlier length"); }
void LabCache::restore(const std::vector<uint8_t>&) { fatal("an experimental cache cannot return to an earlier length"); }
void LabCache::truncate(uint32_t) { fatal("an experimental cache cannot return to an earlier length"); }
void LabCache::write(ByteSink&) const { fatal("an experimental cache cannot be saved"); }
void LabCache::read(ByteSource&) { fatal("an experimental cache cannot be saved"); }

// ---- Profile specs ----------------------------------------------------------------------------

std::unique_ptr<KvCache> make_cache(Device& dev, Allocator& al, const Qwen3& model, uint32_t capacity, const std::string& spec,
                                    uint32_t max_chunk) {
  const ModelDims dims = model.cfg().dims();
  LabProfile lab;
  if (parse_lab(spec, lab)) return std::make_unique<LabCache>(dev, al, dims, capacity, lab, max_chunk, model.key_facts(lab.q));
  QuantProfile p;
  if (parse_profile(spec, p)) return std::make_unique<RescueKvCache>(dev, al, dims, capacity, p, max_chunk, model.key_facts(p));
  return std::make_unique<Fp16Cache>(dev, al, dims, capacity);
}

uint64_t cache_memory(const ModelDims& dims, uint32_t capacity, const std::string& spec, uint32_t max_chunk) {
  LabProfile lab;
  QuantProfile p;
  if (!parse_lab(spec, lab) && parse_profile(spec, p)) return rescue_layout(dims, capacity, p, max_chunk).total_bytes();
  return fp16_cache_bytes(dims, capacity);
}

void check_specs(const std::vector<std::string>& specs) {
  std::vector<std::string> plain;
  for (const std::string& s : specs) {
    LabProfile lab;
    if (!parse_lab(s, lab)) plain.push_back(s);
  }
  check_profiles(plain);
}

std::string spec_name(const std::string& spec) {
  LabProfile lab;
  QuantProfile p;
  if (parse_lab(spec, lab)) return spec;
  return parse_profile(spec, p) ? p.name() : "fp16";
}

}  // namespace rkv::bench
