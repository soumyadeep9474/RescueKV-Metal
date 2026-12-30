#include "kv_cache.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <random>

#include <dispatch/dispatch.h>

#include "../shaders/common.h"
#include "error.h"
#include "ref/cache_ref.h"
#include "rope_mean.h"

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
    if (n > b.size() - at) fatal("cache state is truncated");
    std::memcpy(p, b.data() + at, n);
    at += n;
  }
  template <class T>
  void pod(T& v) { bytes(&v, sizeof v); }
};

// Every state starts with this. A state holds no K or V rows but the hot
// ones, so it is only good for the cache that saved it. planes: those it
// holds, which other tokens may displace later.
struct StateHead {
  uint32_t tag, len, sealed, planes;
  uint64_t cache, stamp;
};
constexpr uint32_t kFp16Tag = 0x43363146u;  // "F16C"
constexpr uint32_t kRkvTag = 0x43564B52u;   // "RKVC"

// Threads that choose the planes of the layers before a seal.
constexpr uint32_t kBookThreads = 8;

// The first section of write(), which says what follows.
struct ContentHead {
  uint32_t tag, n_layer, n_head, n_kv, head_dim;
  uint32_t len, sealed;
  uint32_t key;  // length of the profile's key, the next section
};

void write_head(ByteSink& to, uint32_t tag, const ModelDims& d, uint32_t len, uint32_t sealed, const std::string& key) {
  to.pod(ContentHead{tag, d.n_layer, d.n_head, d.n_kv, d.head_dim, len, sealed, uint32_t(key.size())});
  to.put(key.data(), key.size());
}

// Checks that the content belongs to a cache like this one, and fits.
ContentHead read_head(ByteSource& from, uint32_t tag, const ModelDims& d, uint32_t cap, const std::string& key) {
  const ContentHead h = from.pod<ContentHead>();
  if (h.tag != tag) fatal("the saved cache is of another kind (FP16 or RescueKV, see --cache)");
  if (h.n_layer != d.n_layer || h.n_head != d.n_head || h.n_kv != d.n_kv || h.head_dim != d.head_dim)
    fatal("the saved cache belongs to a model of another shape");
  std::string theirs(std::min(h.key, 256u), '\0');
  from.get(theirs.data(), theirs.size());
  if (theirs != key) fatal("the saved cache has another profile: " + theirs + "; this one has " + key);
  if (h.len > cap) fatal("the saved cache holds " + std::to_string(h.len) + " tokens, this one has room for " + std::to_string(cap));
  return h;
}

// Reads the head and checks it: the kind of cache, the size of the state,
// its origin, and that the units it relies on are unchanged.
template <class Units>
StateHead open_state(StateReader& r, uint32_t tag, size_t size, const FillStamps& stamps, Units units) {
  StateHead h{};
  r.pod(h);
  if (h.tag != tag || r.b.size() != size + h.planes * kCellBytes) fatal("the cache state belongs to another kind of cache");
  if (h.cache != stamps.id()) fatal("the cache state belongs to another cache");
  if (!stamps.intact(units(h), h.stamp)) fatal("the cache state is stale: tokens it relies on have been overwritten");
  return h;
}

// Threadgroup memory of a prefill attention threadgroup: the tile, then the
// softmax weights of each simdgroup.
constexpr size_t prefill_tile_bytes(uint32_t simdgroups) {
  return (RKV_PF_NK * RKV_D + simdgroups * RKV_PF_MQ * RKV_PF_NK) * sizeof(uint16_t);
}

// Combines the partials of a launch with several key partitions.
void encode_prefill_merge(Device& dev, Cmd& cmd, const PrefillArgs& a, const MTL::Buffer* part, const MTL::Buffer* out) {
  cmd.set(dev.pipeline("prefill_merge"));
  cmd.buf(0, part);
  cmd.buf(1, out);
  cmd.arg(2, a);
  cmd.dispatch(a.n_tok * a.launch_q, 1, 1, 32);
}

// What begin_forward checks before it changes anything.
void check_begin(bool open, uint32_t len, uint32_t cap, uint32_t pos, uint32_t n) {
  if (open) fatal("the last forward on this cache failed: reset or restore it first");
  if (pos != len) fatal("a forward must start at the current length of the cache (truncate() goes back)");
  if (n > cap - len) fatal("the cache is full: " + std::to_string(uint64_t(len) + n) + " tokens, capacity " + std::to_string(cap));
}

// The factors of balanced Keys in a buffer of their own.
Buffer balance_buffer(Allocator& al, const ModelDims& d, const std::vector<float>& factors) {
  if (factors.size() != size_t(d.n_layer) * d.n_kv * RKV_D) fatal("balanced Keys need the factors of the model");
  for (float x : factors)
    if (!(x > 0) || !std::isfinite(x)) fatal("a factor of the balanced Keys is not a positive number");
  Buffer b = al.alloc("kv", factors.size() * sizeof(float));
  std::memcpy(b.data(), factors.data(), b.size());
  return b;
}

void check_truncate(bool open, uint32_t len, uint32_t n) {
  if (open) fatal("truncate() of a cache that is half written");
  if (n > len) fatal("the cache holds " + std::to_string(len) + " tokens, so it cannot be cut to " + std::to_string(n));
}

}  // namespace

FillStamps::FillStamps(size_t units) : at_(units, 0) {
  std::random_device rd;
  id_ = uint64_t(rd()) << 32 | rd();
}

void FillStamps::write(size_t first, size_t count) {
  ++now_;
  std::fill_n(at_.begin() + long(first), count, now_);
}

bool FillStamps::intact(size_t units, uint64_t then) const {
  return units <= at_.size() && std::all_of(at_.begin(), at_.begin() + long(units), [&](uint64_t s) { return s <= then; });
}

// ---- Means that turn with RoPE -----------------------------------------------------------

RopeMeans::RopeMeans(Allocator& al, const ModelDims& dims, uint32_t blocks, const std::vector<float>& inv_freq)
    : dims_(dims), epochs_(rope_epochs(blocks)) {
  const std::vector<RkvTurn> t = rope_turns(inv_freq);
  turn_ = al.alloc("kv", t.size() * sizeof(RkvTurn));
  std::memcpy(turn_.data(), t.data(), turn_.size());
  run_ = al.alloc("kv", size_t(dims.n_layer) * dims.n_kv * sizeof(RkvRunning));
  means_ = al.alloc("kv", mean_off(dims.n_layer));
  reset();
}

void RopeMeans::reset() {
  if (!on()) return;
  std::memset(run_.data(), 0, run_.size());
  std::memset(means_.data(), 0, means_.size());
}

void RopeMeans::encode_sums(Device& dev, Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const MTL::Buffer* q,
                            const MTL::Buffer* k) const {
  if (pos >= uint64_t(RKV_HOT) << (epochs_ - 1)) return;  // the last mean is there
  RkvMeansArgs a{};
  a.pos0 = pos;
  a.n_tok = n;
  a.n_q = dims_.n_head;
  a.n_kv = dims_.n_kv;
  a.epochs = epochs_;
  cmd.set(dev.pipeline("rkv_key_means"));
  cmd.buf(0, q);
  cmd.buf(1, k);
  cmd.buf(2, run_.get(), size_t(layer) * dims_.n_kv * sizeof(RkvRunning));
  cmd.buf(3, means_.get(), mean_off(layer));
  cmd.buf(4, turn_.get());
  cmd.arg(5, a);
  cmd.dispatch(dims_.n_kv, 1, 1, 32);
}

void RopeMeans::encode_rows(Device& dev, Cmd& cmd, uint32_t layer, uint32_t first, uint32_t n, const Rows& to, bool rotate,
                            const MTL::Buffer* balance, size_t balance_off) const {
  RkvBlockRowArgs a{};
  a.first = first;
  a.stride = to.stride;
  a.epochs = epochs_;
  a.q_scale = 1.0f / std::sqrt(float(RKV_D));
  cmd.set(dev.pipeline("rkv_block_rows", FnConsts().b(RKV_FC_ROTATE, rotate).b(RKV_FC_BAL, balance != nullptr)));
  cmd.buf(0, means_.get(), mean_off(layer));
  cmd.buf(1, turn_.get());
  cmd.arg(2, a);
  cmd.buf(3, to.key, to.key_off);
  cmd.buf(4, to.query ? to.query : to.key, to.query ? to.query_off : to.key_off);
  if (balance) cmd.buf(5, balance, balance_off);
  cmd.dispatch(n, dims_.n_kv, to.query ? 2 : 1, 32);
}

// ---- Fake-quantized FP16 cache -----------------------------------------------------------

FakeQuantCache::FakeQuantCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity,
                               const QuantProfile& p, const KeyFacts& facts, uint32_t target_parts)
    : Fp16Cache(dev, al, dims, capacity, target_parts), prof_(p) {
  if (p.pool8) fatal("fake quantization emulates FP16 pool rows only");
  if (p.balanced) balance_keys(facts.balance);
  policy_.init(p, dims.n_kv, cap_);
  counters_ = al_.alloc("kv_meta", size_t(dims.n_layer) * 2 * sizeof(RkvCounters));
  tau_ = al_.alloc("kv_meta", size_t(dims.n_layer) * 2 * sizeof(RkvTau));
  mu_ = al_.alloc("kv_meta", size_t(dims.n_layer) * 2 * dims.n_kv * RKV_D * sizeof(float));
  keys_ = al_.alloc("kv_meta", seal_key_bytes(dims, cap_));
  dir_ = al_.alloc("kv_meta", dir_offset(dims.n_layer, 0));
  reset();
}

size_t FakeQuantCache::dir_offset(uint32_t layer, int stream) const {
  return (size_t(layer) * 2 + size_t(stream)) * dims_.n_kv * (cap_ / RKV_BLOCK) * 2 * sizeof(uint32_t);
}

bool FakeQuantCache::is_rescued(uint32_t layer, int stream, uint32_t head, uint32_t pos) const {
  const uint32_t* d = dir_.as<uint32_t>() + dir_offset(layer, stream) / sizeof(uint32_t) + (size_t(head) * (cap_ / RKV_BLOCK) + pos / RKV_BLOCK) * 2;
  return (d[0] >> (pos % RKV_BLOCK)) & 1u;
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
  Fp16Cache::begin_forward(pos, n);
  seal_to_ = std::max(sealed_, sealed_after(pos + n));
  calibrating_ = false;
}

void FakeQuantCache::encode_seal(Cmd& cmd, uint32_t layer, bool stats_only, bool count) {
  SealCall c;
  RkvSealArgs& a = c.args;
  a.first = sealed_;
  a.n_blocks = (seal_to_ - sealed_) / RKV_BLOCK;
  a.n_kv = dims_.n_kv;
  a.head_stride = cap_;
  a.layer = layer;
  a.slots = policy_.slots();
  a.sinks = prof_.pool() ? 1u : 0u;
  a.center = prof_.center & 3u;
  a.count = count ? 1u : 0u;
  c.src[0] = {k_.get(), layer_offset(layer)};
  c.src[1] = {v_.get(), layer_offset(layer)};
  c.dir[0] = {dir_.get(), dir_offset(layer, 0)};
  c.dir[1] = {dir_.get(), dir_offset(layer, 1)};
  c.counters = {counters_.get(), size_t(layer) * 2 * sizeof(RkvCounters)};
  c.tau = {tau_.get(), size_t(layer) * 2 * sizeof(RkvTau)};
  c.mean = {mu_.get(), size_t(layer) * 2 * dims_.n_kv * RKV_D * sizeof(float)};
  c.keys = {keys_.get(), 0};
  FnConsts fc;
  fc.b(RKV_FC_ROTATE, prof_.rotate)
      .u(RKV_FC_KBITS, static_cast<uint32_t>(prof_.kbits))
      .u(RKV_FC_VBITS, static_cast<uint32_t>(prof_.vbits))
      .b(RKV_FC_KLLOYD, prof_.klloyd)
      .b(RKV_FC_VLLOYD, prof_.vlloyd)
      .b(RKV_FC_VUNB, prof_.vunbiased)
      .u(RKV_FC_TRIGGER, prof_.trigger)
      .b(RKV_FC_STATS, stats_only);
  encode_fake_seal(dev_, cmd, fc, stats_only, c);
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
    encode_seal(cmd, layer, true, true);  // coarse range
    calibrating_ = true;
  } else {
    encode_seal(cmd, layer, false, policy_.needs_histogram());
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
  encode_seal(cmd, layer, false, calibrated_[layer] != 0 && policy_.needs_histogram());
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

void FakeQuantCache::truncate(uint32_t) { fatal("the fake-quantized cache cannot return to an earlier length"); }
void FakeQuantCache::write(ByteSink&) const { fatal("the fake-quantized cache cannot be saved"); }
void FakeQuantCache::read(ByteSource&) { fatal("the fake-quantized cache cannot be saved"); }

FakeQuantCache::Totals FakeQuantCache::totals(int stream) const {
  Totals s;
  const RkvCounters* c = counters_.as<RkvCounters>();
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    s.sealed += c[2 * l + stream].sealed;
    s.rescued += c[2 * l + stream].rescued;
    s.overflow += c[2 * l + stream].overflow;
    s.nonfinite += c[2 * l + stream].nonfinite;
  }
  return s;
}

// ---- RescueKV cache -------------------------------------------------------------------

RescueKvCache::RescueKvCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity,
                           const QuantProfile& p, uint32_t max_chunk, const KeyFacts& facts, uint32_t target_parts)
    : dev_(dev), al_(al), dims_(dims), prof_(p), lay_(rescue_layout(dims, capacity, p, max_chunk, target_parts)),
      cap_(lay_.cap), T_(lay_.T), max_chunk_(std::max(1u, max_chunk)), scratch_rows_(lay_.scratch_rows),
      target_parts_(target_parts), stamps_(lay_.T / RKV_BLOCK) {
  policy_.init(p, dims.n_kv, T_);
  auto kv = [&](size_t bytes) { return al_.alloc("kv", bytes); };
  codes_ = kv(lay_.codes);
  if (lay_.cells > 0) {
    shape_ = plane_shape(p, dims, T_);
    steps_ = plane_steps(p);
    books_.assign(std::min(dims.n_layer, kBookThreads), PlaneBook(shape_));
    cells_ = kv(lay_.cells);
    errors_ = kv(lay_.errors);
    errs_ = kv(lay_.errs);
  }
  kscale_ = kv(lay_.kscale);
  vscale_ = kv(lay_.vscale);
  kdir_ = kv(lay_.kdir);
  vdir_ = kv(lay_.vdir);
  pool_ = kv(std::max<size_t>(lay_.pool, 2 * RKV_D * sizeof(uint16_t)));  // rkv_attn_int8 reads a row even without a pool
  hot_k_ = kv(lay_.hot);
  hot_v_ = kv(lay_.hot);
  scr_k_ = kv(lay_.scratch);
  scr_v_ = kv(lay_.scratch);
  counters_ = kv(lay_.counters);
  tau_ = kv(lay_.tau);
  mu_ = kv(lay_.mu);
  if (p.balanced) bal_ = balance_buffer(al_, dims, facts.balance);
  keys_ = kv(lay_.keys);
  part_ = al_.alloc("attn_scratch", lay_.part);
  query8_ = al_.alloc("attn_scratch", lay_.query8);
  prefill_fast_layout(dev_);
  decode_int8_layout(dev_);
  reset();
}

FnConsts RescueKvCache::format_consts() const {
  FnConsts fc;
  fc.u(RKV_FC_KBITS, uint32_t(prof_.kbits))
      .u(RKV_FC_VBITS, uint32_t(prof_.vbits))
      .b(RKV_FC_KLLOYD, prof_.klloyd)
      .b(RKV_FC_VLLOYD, prof_.vlloyd)
      .b(RKV_FC_VUNB, prof_.vunbiased)
      .b(RKV_FC_KFIX, prof_.kfix)
      .b(RKV_FC_POOL8, prof_.pool8 || !prof_.pool());  // without a pool: the kernels for INT8 rows do less
  if (!books_.empty()) fc.u(RKV_FC_KMORE, prof_.kmore).u(RKV_FC_VMORE, prof_.vmore);
  return fc;
}

void RescueKvCache::reset() {
  len_ = sealed_ = seal_to_ = 0;
  fwd_pos_ = fwd_n_ = 0;
  open_ = false;
  calibrating_ = split_pending_ = false;
  start_over();
}

void RescueKvCache::start_over() {
  std::memset(counters_.data(), 0, counters_.size());
  const RkvTau t0 = policy_.initial();
  for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i) tau_.as<RkvTau>()[i] = t0;
  calibrated_.assign(dims_.n_layer, policy_.needs_histogram() ? 0 : 1);
  mu_ready_.assign(dims_.n_layer, 0);
  std::memset(mu_.data(), 0, mu_.size());
  if (!books_.empty()) std::memset(cells_.data(), 0, cells_.size());
}

uint32_t RescueKvCache::code_bytes(int stream) const { return 16u * uint32_t(stream == 0 ? prof_.kbits : prof_.vbits); }

void RescueKvCache::make_room(uint32_t blocks) {
  // Every layer has its own cells. Errors leave the other threads through `error`.
  struct Work {
    RescueKvCache* c;
    uint32_t blocks;
    std::mutex m;
    std::exception_ptr error;
  } work{this, blocks, {}, {}};
  dispatch_apply_f(books_.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &work, [](void* ctx, size_t i) {
    Work& w = *static_cast<Work*>(ctx);
    RescueKvCache& c = *w.c;
    try {
      for (uint32_t l = uint32_t(i); l < c.dims_.n_layer; l += uint32_t(c.books_.size()))
        for (const CellMove& m : c.books_[i].make_room(c.cells(l), c.errors(l), c.sealed_ / RKV_BLOCK, w.blocks))
          std::memcpy(c.cell(l, m.to), c.cell(l, m.from), kCellBytes);
    } catch (...) {
      const std::lock_guard<std::mutex> g(w.m);
      w.error = std::current_exception();
    }
  });
  if (work.error) std::rethrow_exception(work.error);
}

size_t RescueKvCache::ring_off(uint32_t layer) const {
  return size_t(layer) * dims_.n_kv * RKV_HOT * RKV_D * sizeof(uint16_t);
}

size_t RescueKvCache::mean_off(uint32_t layer) const { return size_t(layer) * dims_.n_kv * RKV_D * sizeof(float); }

void RescueKvCache::begin_forward(uint32_t pos, uint32_t n) {
  check_begin(open_, len_, cap_, pos, n);
  if (n > 1 && pos - sealed_ + n > scratch_rows_)
    fatal("prefill chunk of " + std::to_string(n) + " tokens does not fit the scratch of " + std::to_string(scratch_rows_) + " rows");
  open_ = true;
  fwd_pos_ = pos;
  fwd_n_ = n;
  seal_to_ = std::max(sealed_, std::min(sealed_after(pos + n), T_));
  calibrating_ = split_pending_ = false;
  if (seal_to_ == sealed_) return;
  stamps_.write(sealed_ / RKV_BLOCK, (seal_to_ - sealed_) / RKV_BLOCK);
  if (!books_.empty()) make_room((seal_to_ - sealed_) / RKV_BLOCK);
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
  if (!open_ || pos != fwd_pos_ || n != fwd_n_) fatal("encode_layer outside begin_forward");
  calibrating_ = split_pending_ = false;
  const bool prefill = n > 1;

  // Prefill: the hot window goes to the scratch first, so the chunk follows it.
  if (prefill && pos > sealed_) encode_copy(cmd, layer, sealed_, pos - sealed_, true);

  RkvAppendArgs a{};
  a.n_q = dims_.n_head;
  a.n_kv = dims_.n_kv;
  a.pos0 = pos;
  a.n_tok = n;
  a.q_scale = 1.0f / std::sqrt(float(dims_.head_dim));
  a.dst = prefill ? scratch_rows() : ring_rows();
  a.center = prof_.center & 1u;
  const size_t ro = ring_off(layer);
  const bool query8 = io.attn && !prefill && decode_kernel() == DecodeKernel::Int8;
  cmd.set(dev_.pipeline("rkv_append", FnConsts().b(RKV_FC_ROTATE, prof_.rotate).b(RKV_FC_QUERY8, query8).b(RKV_FC_BAL, prof_.balanced)));
  cmd.buf(0, io.q);
  cmd.buf(1, io.k);
  cmd.buf(2, io.v);
  cmd.buf(3, io.q_att);
  cmd.buf(4, prefill ? scr_k_.get() : hot_k_.get(), prefill ? 0 : ro);
  cmd.buf(5, prefill ? scr_v_.get() : hot_v_.get(), prefill ? 0 : ro);
  cmd.arg(6, a);
  if (query8) {
    cmd.buf(7, mu_.get(), mean_off(layer));
    cmd.buf(8, query8_.get());
    cmd.buf(9, query8_.get(), query8_row_bytes(dims_));
  }
  if (prof_.balanced) cmd.buf(10, bal_.get(), mean_off(layer));  // laid out as the means
  cmd.dispatch(dims_.n_head + dims_.n_kv, n, 1, 32);

  if (io.attn && prefill) encode_prefill_attention(cmd, layer, pos, n, io);
  else if (io.attn) encode_decode_attention(cmd, layer, pos, io);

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
      cmd.buf(1, mu_.get(), mean_off(layer));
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

RescueKvCache::DecodeKernel RescueKvCache::decode_kernel() const {
  const uint32_t G = dims_.group();
  const bool uniform = !prof_.klloyd && !prof_.vlloyd;
  if (first_kernel_ == DecodeKernel::Int8 && uniform && decode_int8_layout(dev_)) return DecodeKernel::Int8;
  if (first_kernel_ != DecodeKernel::Token && uniform && books_.empty() && (G == 1 || G == 2 || G == 4)) return DecodeKernel::Block;
  return DecodeKernel::Token;
}

void RescueKvCache::bind_sealed(Cmd& cmd, uint32_t index, uint32_t layer) const {
  const size_t LH = size_t(layer) * dims_.n_kv, T = T_, nb = T_ / RKV_BLOCK, codes = layer * lay_.codes_layer;
  cmd.buf(index, codes_.get(), codes);
  cmd.buf(index + 1, codes_.get(), codes + lay_.kcodes_layer);
  cmd.buf(index + 2, kscale_.get(), LH * T * sizeof(uint16_t));
  cmd.buf(index + 3, vscale_.get(), LH * T * sizeof(uint16_t));
  cmd.buf(index + 4, kdir_.get(), LH * nb * 2 * sizeof(uint32_t));
  cmd.buf(index + 5, vdir_.get(), LH * nb * 2 * sizeof(uint32_t));
  cmd.buf(index + 6, pool_.get(), layer * lay_.pool_layer);
  if (books_.empty()) return;
  const size_t table = layer * shape_.entries();
  cmd.buf(14, cells_.get(), table * sizeof(uint32_t));
  cmd.buf(15, cells_.get(), (table + shape_.entry(1, 0, 0)) * sizeof(uint32_t));
  cmd.arg(16, steps_);
}

void RescueKvCache::encode_decode_attention(Cmd& cmd, uint32_t layer, uint32_t pos, const LayerIO& io) {
  if (prof_.kfix) fatal("fixk: not in the decode kernels yet");
  const DecodeKernel kernel = decode_kernel();
  const bool int8 = kernel == DecodeKernel::Int8;
  const PartPlan plan = int8 ? plan_int8(sealed_, target_parts_) : plan_parts(sealed_, target_parts_ != 0 ? target_parts_ : kFloatParts);
  RkvAttnArgs a{};
  a.n_tokens = sealed_;
  a.part_tokens = plan.part_tokens;
  a.n_parts = plan.n_parts;
  a.parts_total = plan.n_parts + RKV_HOT_PARTS;
  a.head_stride = T_;
  a.n_hot = pos + 1 - sealed_;
  a.hot_first = sealed_;
  a.slots = policy_.slots();
  a.center = prof_.center & 1u;
  const uint32_t G = dims_.group();
  const size_t ro = ring_off(layer);
  cmd.set(dev_.pipeline("rkv_attn_hot", FnConsts().u(RKV_FC_G, G)));
  cmd.buf(0, io.q_att);
  cmd.buf(1, hot_k_.get(), ro);
  cmd.buf(2, hot_v_.get(), ro);
  cmd.buf(3, part_.get());
  cmd.arg(4, a);
  cmd.dispatch(RKV_HOT_PARTS, dims_.n_kv, 1, 32);
  if (plan.n_parts > 0) {
    FnConsts fc = format_consts();
    fc.u(RKV_FC_G, G);
    cmd.set(dev_.pipeline(int8 ? "rkv_attn_int8" : kernel == DecodeKernel::Block ? "rkv_attn_map" : "rkv_attn_map_tok", fc));
    bind_sealed(cmd, 1, layer);
    cmd.buf(10, part_.get());
    cmd.arg(11, a);
    uint32_t heads = dims_.n_kv;
    if (int8) {
      cmd.buf(0, query8_.get());
      cmd.buf(8, query8_.get(), query8_row_bytes(dims_));
      cmd.buf(9, io.q_att);
      cmd.tgmem(0, 6144 + size_t(16) * plan.part_tokens);
      heads *= (G + 3) / 4;
    } else {
      cmd.buf(0, io.q_att);
      cmd.buf(8, mu_.get(), mean_off(layer));
    }
    cmd.overlap();  // the hot window has partials of its own
    cmd.dispatch(plan.n_parts, heads, 1, 32);
  }
  cmd.set(dev_.pipeline("rkv_attn_merge", FnConsts().b(RKV_FC_ROTATE, prof_.rotate)));
  cmd.buf(0, part_.get());
  cmd.buf(1, io.attn);
  cmd.arg(2, a);
  cmd.dispatch(dims_.n_head, 1, 1, 128);
}

void RescueKvCache::encode_prefill_attention(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  const uint32_t G = dims_.group();
  PrefillArgs a{};
  a.n_tok = n;
  a.pos0 = pos;
  a.n_q = dims_.n_head;
  a.head_stride = T_;
  a.n_sealed = sealed_;
  a.slots = policy_.slots();
  a.center = prof_.center & 1u;
  a.scratch = scratch_rows();
  FnConsts fc = format_consts();
  fc.u(RKV_FC_G, G);
  // A long chunk: the rows it attends to are written out as FP16, as many KV
  // heads at a time as the spare memory holds. Those are then an FP16 cache.
  const uint32_t blocks = (pos + n + RKV_BLOCK - 1) / RKV_BLOCK, stride = blocks * RKV_BLOCK;
  const size_t stream = size_t(stride) * RKV_D * sizeof(uint16_t);
  if (n >= kUnpackTokens && io.spare_bytes >= 2 * stream) {
    if (prof_.kfix) fatal("fixk: not for long chunks yet");
    const uint32_t step = static_cast<uint32_t>(std::min<size_t>(dims_.n_kv, io.spare_bytes / (2 * stream)));
    for (uint32_t h = 0; h < dims_.n_kv; h += step) {
      const uint32_t heads = std::min(step, dims_.n_kv - h);
      a.q0 = h * G;
      cmd.set(dev_.pipeline("rkv_unpack", fc));
      bind_sealed(cmd, 0, layer);
      cmd.buf(7, mu_.get(), mean_off(layer));
      cmd.buf(8, scr_k_.get());
      cmd.buf(9, scr_v_.get());
      cmd.buf(10, io.spare);
      cmd.arg(11, a);
      cmd.arg(12, stride);
      cmd.dispatch(blocks, heads, 2, 128);
      encode_fp16_prefill(dev_, cmd,
                          {.q = io.q_att, .k = io.spare, .k_off = 0, .v = io.spare, .v_off = stream, .out = io.attn,
                           .part = part_.get(), .n_tok = n, .pos0 = pos, .head_stride = 2 * stride, .kv_heads = heads,
                           .group = G, .q0 = a.q0, .n_q = a.n_q});
    }
  } else {
    const PrefillPlan plan = plan_prefill(n, pos + n, dims_.n_kv, G, RKV_PF_SG_CODES, part_.size());
    a.n_parts = plan.n_parts;
    a.part_keys = plan.part_keys;
    a.launch_q = a.n_q;
    fc.b(RKV_FC_PF_FAST, prefill_fast_layout(dev_));
    cmd.set(dev_.pipeline("rkv_attn_prefill", fc));
    cmd.buf(0, io.q_att);
    bind_sealed(cmd, 1, layer);
    cmd.buf(8, mu_.get(), mean_off(layer));
    cmd.buf(9, scr_k_.get());
    cmd.buf(10, scr_v_.get());
    cmd.buf(11, io.attn);
    cmd.buf(12, part_.get());
    cmd.arg(13, a);
    if (prof_.kfix) cmd.arg(17, key_noise(prof_));
    cmd.tgmem(0, prefill_tile_bytes(RKV_PF_SG_CODES));
    cmd.dispatch(plan.tg_x, dims_.n_kv, plan.n_parts, 32 * RKV_PF_SG_CODES);
    if (plan.n_parts > 1) encode_prefill_merge(dev_, cmd, a, part_.get(), io.attn);
  }
  if (prof_.rotate) {
    cmd.set(dev_.pipeline("rkv_unrotate_rows"));
    cmd.buf(0, io.attn);
    cmd.dispatch(n * dims_.n_head, 1, 1, 32);
  }
}

void RescueKvCache::encode_seal(Cmd& cmd, uint32_t layer, bool stats_only) {
  const bool prefill = fwd_n_ > 1;
  SealCall c;
  RkvSealArgs& a = c.args;
  a.first = sealed_;
  a.n_blocks = (seal_to_ - sealed_) / RKV_BLOCK;
  a.n_kv = dims_.n_kv;
  a.head_stride = T_;
  a.layer = layer;
  a.slots = policy_.slots();
  a.sinks = prof_.pool() ? 1u : 0u;
  a.center = prof_.center & 1u;
  a.count = (stats_only || (calibrated_[layer] && policy_.needs_histogram())) ? 1u : 0u;
  a.src = prefill ? scratch_rows() : ring_rows();
  const size_t L = layer, H = dims_.n_kv, T = T_, nb = T_ / RKV_BLOCK, from = prefill ? 0 : ring_off(layer);
  c.src[0] = {prefill ? scr_k_.get() : hot_k_.get(), from};
  c.src[1] = {prefill ? scr_v_.get() : hot_v_.get(), from};
  c.codes[0] = {codes_.get(), L * lay_.codes_layer};
  c.codes[1] = {codes_.get(), L * lay_.codes_layer + lay_.kcodes_layer};
  c.scale[0] = {kscale_.get(), L * H * T * sizeof(uint16_t)};
  c.scale[1] = {vscale_.get(), L * H * T * sizeof(uint16_t)};
  c.dir[0] = {kdir_.get(), L * H * nb * 2 * sizeof(uint32_t)};
  c.dir[1] = {vdir_.get(), L * H * nb * 2 * sizeof(uint32_t)};
  c.pool = {pool_.get(), L * lay_.pool_layer};
  c.counters = {counters_.get(), L * 2 * sizeof(RkvCounters)};
  c.tau = {tau_.get(), L * 2 * sizeof(RkvTau)};
  c.mean = {mu_.get(), mean_off(layer)};
  c.keys = {keys_.get(), 0};
  if (!books_.empty()) {
    c.cells = {cells_.get(), L * shape_.entries() * sizeof(uint32_t)};
    c.errs = {errs_.get(), 0};
    c.error = {errors_.get(), L * 2 * H * nb * sizeof(float)};
  }
  encode_seal_passes(dev_, cmd, format_consts(), prof_.trigger, stats_only, c);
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
  open_ = false;
  len_ = pos + n;
  if (seal_to_ <= sealed_) return;
  sealed_ = seal_to_;
  pace();
}

void RescueKvCache::pace() {
  if (!policy_.needs_histogram()) return;
  for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i)
    if (calibrated_[i / 2]) policy_.update(counters_.as<RkvCounters>()[i], tau_.as<RkvTau>()[i], sealed_);
}

bool RescueKvCache::is_rescued(uint32_t layer, int stream, uint32_t head, uint32_t pos) const {
  const size_t nb = T_ / RKV_BLOCK;
  const uint32_t* d = (stream == 0 ? kdir_ : vdir_).as<uint32_t>() + ((size_t(layer) * dims_.n_kv + head) * nb + pos / RKV_BLOCK) * 2;
  return (d[0] >> (pos % RKV_BLOCK)) & 1u;
}

int RescueKvCache::code(uint32_t layer, int stream, uint32_t head, uint32_t pos, uint8_t* out) const {
  int bits = stream == 0 ? prof_.kbits : prof_.vbits;
  const size_t at = size_t(head) * T_ + pos, first = layer * lay_.codes_layer + (stream == 0 ? 0 : lay_.kcodes_layer);
  ref::unpack(codes_.as<uint8_t>() + first + at * code_bytes(stream), bits, out);
  if (books_.empty()) return bits;
  const uint32_t* c = cells(layer) + shape_.entry(uint32_t(stream), head, pos / RKV_BLOCK);
  for (uint32_t j = 0; j < shape_.most[stream] && c[j] != 0; ++j, ++bits)
    ref::add_plane(cell(layer, c[j]) + pos % RKV_BLOCK * (RKV_D / 8), out);
  return bits;
}

void RescueKvCache::lookup(uint32_t layer, int stream, uint32_t head, uint32_t pos, float* out) const {
  const size_t nb = T_ / RKV_BLOCK, H = dims_.n_kv;
  const uint32_t* d = (stream == 0 ? kdir_ : vdir_).as<uint32_t>() + ((size_t(layer) * H + head) * nb + pos / RKV_BLOCK) * 2;
  const uint32_t mask = d[0], base = d[1], bit = 1u << (pos % RKV_BLOCK);
  const size_t at = (size_t(layer) * H + head) * T_ + pos;
  const uint16_t scale = (stream == 0 ? kscale_ : vscale_).as<uint16_t>()[at];
  if (mask & bit) {
    const size_t slot = base + static_cast<uint32_t>(std::popcount(mask & (bit - 1)));
    const size_t r = size_t(stream) * policy_.slots() + slot;
    const uint8_t* p = pool_.as<uint8_t>() + size_t(layer) * lay_.pool_layer;
    if (prof_.pool8) {
      ref::dequantize_row8(reinterpret_cast<const int8_t*>(p) + r * RKV_D, scale, out);
    } else {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(p) + r * RKV_D;
      for (int e = 0; e < RKV_D; ++e) out[e] = ref::from_half_bits(row[e]);
    }
    return;
  }
  const bool lloyd = stream == 0 ? prof_.klloyd : prof_.vlloyd;
  uint8_t codes[RKV_D];
  const int bits = code(layer, stream, head, pos, codes), more = bits - (stream == 0 ? prof_.kbits : prof_.vbits);
  const float step = books_.empty() ? 1.0f : (stream == 0 ? steps_.k : steps_.v)[more];
  ref::dequantize(codes, ref::from_half_bits(scale) * step, bits, lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform, out);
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
    s.nonfinite += c[2 * l + stream].nonfinite;
  }
  return s;
}

// Blocks sealed after save() are sealed again after restore(), and pool rows
// claimed after it are claimed again, so the state is the scalars, the
// counters and thresholds, the Key means and the hot rings. Planes lie where
// later blocks go, so the state holds them too.
std::vector<uint8_t> RescueKvCache::save() const {
  if (open_) fatal("save() of a cache that is half written");
  StateWriter w;
  uint32_t planes = 0;
  each_plane([&](const uint8_t*) { ++planes; });
  w.pod(StateHead{kRkvTag, len_, sealed_, planes, stamps_.id(), stamps_.now()});
  w.bytes(calibrated_.data(), calibrated_.size());
  w.bytes(mu_ready_.data(), mu_ready_.size());
  w.bytes(counters_.data(), counters_.size());
  w.bytes(tau_.data(), tau_.size());
  w.bytes(mu_.data(), mu_.size());
  w.bytes(hot_k_.data(), hot_k_.size());
  w.bytes(hot_v_.data(), hot_v_.size());
  if (books_.empty()) return std::move(w.b);
  w.b.reserve(w.b.size() + cells_.size() + errors_.size() + planes * kCellBytes);
  w.bytes(cells_.data(), cells_.size());
  w.bytes(errors_.data(), errors_.size());
  each_plane([&](const uint8_t* p) { w.bytes(p, kCellBytes); });
  return std::move(w.b);
}

void RescueKvCache::restore(const std::vector<uint8_t>& state) {
  StateReader r{state};
  const size_t size = sizeof(StateHead) + calibrated_.size() + mu_ready_.size() + counters_.size() + tau_.size() +
                      mu_.size() + hot_k_.size() + hot_v_.size() + cells_.size() + errors_.size();
  const StateHead h = open_state(r, kRkvTag, size, stamps_, [](const StateHead& s) { return s.sealed / RKV_BLOCK; });
  open_ = false;
  len_ = h.len;
  sealed_ = h.sealed;
  r.bytes(calibrated_.data(), calibrated_.size());
  r.bytes(mu_ready_.data(), mu_ready_.size());
  r.bytes(counters_.data(), counters_.size());
  r.bytes(tau_.data(), tau_.size());
  r.bytes(mu_.data(), mu_.size());
  r.bytes(hot_k_.data(), hot_k_.size());
  r.bytes(hot_v_.data(), hot_v_.size());
  if (!books_.empty()) {
    r.bytes(cells_.data(), cells_.size());
    r.bytes(errors_.data(), errors_.size());
    each_plane([&](uint8_t* p) { r.bytes(p, kCellBytes); });
  }
  seal_to_ = sealed_;
  fwd_pos_ = fwd_n_ = 0;
  calibrating_ = split_pending_ = false;
}

void RescueKvCache::truncate(uint32_t n) {
  check_truncate(open_, len_, n);
  if (n < sealed_) unseal(n / RKV_BLOCK, n);
  len_ = n;
  seal_to_ = sealed_;
}

// Takes the sealed blocks from `first` on back. Their tokens before position n
// go to the hot window, as attention has read them. What stays of the pool is
// moved together: a seal of several blocks numbers its rows by KV head first,
// so the rows of one block can lie between those of others.
void RescueKvCache::unseal(uint32_t first, uint32_t n) {
  const size_t H = dims_.n_kv, nb = T_ / RKV_BLOCK, row = prof_.pool8 ? RKV_D : RKV_D * sizeof(uint16_t);
  const uint32_t last = sealed_ / RKV_BLOCK;
  float x[RKV_D];
  std::vector<uint32_t*> after;  // directory entries of kept blocks with rows behind the first gap
  for (uint32_t l = 0; l < dims_.n_layer; ++l)
    for (int s = 0; s < 2; ++s) {
      uint16_t* ring = (s == 0 ? hot_k_ : hot_v_).as<uint16_t>() + ring_off(l) / sizeof(uint16_t);
      for (uint32_t h = 0; h < H; ++h)
        for (uint32_t p = first * RKV_BLOCK; p < n; ++p) {
          lookup(l, s, h, p, x);
          uint16_t* to = ring + (size_t(h) * RKV_HOT + p % RKV_HOT) * RKV_D;
          for (int e = 0; e < RKV_D; ++e) to[e] = ref::to_half_bits(x[e]);
        }

      RkvCounters& c = counters_.as<RkvCounters>()[2 * l + uint32_t(s)];
      uint32_t* dir = (s == 0 ? kdir_ : vdir_).as<uint32_t>() + size_t(l) * H * nb * 2;
      const uint16_t* scale = (s == 0 ? kscale_ : vscale_).as<uint16_t>() + size_t(l) * H * T_;
      uint32_t gap = c.next;
      for (size_t h = 0; h < H; ++h)
        for (size_t b = first; b < last; ++b) {
          const uint32_t* d = dir + (h * nb + b) * 2;
          if (d[0] != 0) gap = std::min(gap, d[1]);
          // Only a vector with a NaN or an infinity has such a scale.
          for (size_t t = b * RKV_BLOCK; t < (b + 1) * RKV_BLOCK; ++t) c.nonfinite -= std::isnan(ref::from_half_bits(scale[h * T_ + t]));
        }
      after.clear();
      for (size_t h = 0; h < H; ++h)
        for (size_t b = 0; b < first; ++b) {
          uint32_t* d = dir + (h * nb + b) * 2;
          if (d[0] != 0 && d[1] > gap) after.push_back(d);
        }
      std::sort(after.begin(), after.end(), [](const uint32_t* a, const uint32_t* b) { return a[1] < b[1]; });
      uint8_t* rows = pool_.as<uint8_t>() + l * lay_.pool_layer + size_t(s) * policy_.slots() * row;
      for (uint32_t* d : after) {
        const uint32_t count = uint32_t(std::popcount(d[0]));
        std::memmove(rows + gap * row, rows + d[1] * row, count * row);
        d[1] = gap;
        gap += count;
      }
      c.next = c.rescued = gap;
      c.sealed = uint32_t(H) * first * RKV_BLOCK;
    }
  for (uint32_t l = 0; l < dims_.n_layer && !books_.empty(); ++l) books_[0].forget(cells(l), first);
  stamps_.write(first, last - first);
  sealed_ = first * RKV_BLOCK;
  // The histograms keep the dropped tokens: their errors are not stored.
  if (sealed_ == 0) start_over();
  else pace();
}

template <class Fn>
void RescueKvCache::each_used(Fn fn) const {
  const size_t H = dims_.n_kv, T = T_, nb = T_ / RKV_BLOCK, row = prof_.pool8 ? RKV_D : RKV_D * sizeof(uint16_t);
  auto part = [&](const Buffer& b, size_t at, size_t bytes) {
    if (bytes > 0) fn(b.as<uint8_t>() + at, bytes);
  };
  for (uint32_t l = 0; l < dims_.n_layer; ++l)
    for (int s = 0; s < 2; ++s) {
      const size_t LH = l * H, cb = code_bytes(s), codes = l * lay_.codes_layer + (s == 0 ? 0 : lay_.kcodes_layer);
      for (size_t h = 0; h < H; ++h) part(codes_, codes + h * T * cb, sealed_ * cb);
      for (size_t h = 0; h < H; ++h) part(s == 0 ? kscale_ : vscale_, (LH + h) * T * sizeof(uint16_t), sealed_ * sizeof(uint16_t));
      for (size_t h = 0; h < H; ++h) part(s == 0 ? kdir_ : vdir_, (LH + h) * nb * 8, sealed_ / RKV_BLOCK * 8);
      part(pool_, l * lay_.pool_layer + s * policy_.slots() * row, counters()[2 * l + uint32_t(s)].next * row);
      for (size_t h = 0; h < H; ++h)
        for (uint32_t p = sealed_; p < len_; ++p)
          part(s == 0 ? hot_k_ : hot_v_, ring_off(l) + (h * RKV_HOT + p % RKV_HOT) * RKV_D * sizeof(uint16_t), RKV_D * sizeof(uint16_t));
    }
}

template <class Fn>
void RescueKvCache::each_plane(Fn fn) const {
  for (uint32_t l = 0; l < dims_.n_layer && !books_.empty(); ++l) {
    const uint32_t* c = cells(l);
    for (size_t i = 0; i < shape_.entries(); ++i)
      if (c[i] != 0) fn(cell(l, c[i]));
  }
}

// How many planes every block has and its error, then the planes. Another
// cache keeps them elsewhere.
void RescueKvCache::write_planes(ByteSink& to) const {
  const uint32_t n = sealed_ / RKV_BLOCK;
  std::vector<uint8_t> width;
  std::vector<float> error;
  for (uint32_t l = 0; l < dims_.n_layer; ++l)
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < dims_.n_kv; ++h) {
        const uint32_t* c = cells(l) + shape_.entry(s, h, 0);
        for (uint32_t b = 0; b < n; ++b, c += shape_.most[s]) width.push_back(uint8_t(shape_.most[s] - std::count(c, c + shape_.most[s], 0u)));
        const float* e = errors(l) + (size_t(s) * dims_.n_kv + h) * shape_.blocks;
        error.insert(error.end(), e, e + n);
      }
  to.put(width.data(), width.size());
  to.put(error.data(), error.size() * sizeof(float));
  each_plane([&](const uint8_t* p) { to.put(p, kCellBytes); });
}

void RescueKvCache::read_planes(ByteSource& from) {
  const uint32_t n = sealed_ / RKV_BLOCK;
  const size_t layer = size_t(2) * dims_.n_kv * n;
  std::vector<uint8_t> width(dims_.n_layer * layer);
  std::vector<float> error(width.size());
  from.get(width.data(), width.size());
  from.get(error.data(), error.size() * sizeof(float));
  for (size_t i = 0; i < width.size(); ++i)
    if (width[i] > shape_.most[i / (size_t(n) * dims_.n_kv) % 2] || !(error[i] >= 0) || !std::isfinite(error[i]))
      fatal("the saved cache is damaged: its further bits");
  uint8_t dropped[kCellBytes];
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    const uint8_t* w = width.data() + l * layer;
    for (size_t i = 0; i < layer; i += n) std::copy_n(&error[l * layer + i], n, errors(l) + i / n * shape_.blocks);
    books_[0].place(cells(l), errors(l), n, w);
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < dims_.n_kv; ++h)
        for (uint32_t b = 0; b < n; ++b)
          for (uint32_t j = 0; j < w[(size_t(s) * dims_.n_kv + h) * n + b]; ++j) {
            const uint32_t c = cells(l)[shape_.entry(s, h, b) + j];
            from.get(c != 0 ? cell(l, c) : dropped, kCellBytes);
          }
  }
}

void RescueKvCache::write(ByteSink& to) const {
  if (open_) fatal("a half written cache cannot be saved");
  write_head(to, kRkvTag, dims_, len_, sealed_, prof_.key());
  to.put(calibrated_.data(), calibrated_.size());
  to.put(mu_ready_.data(), mu_ready_.size());
  to.put(counters_.data(), counters_.size());
  to.put(tau_.data(), tau_.size());
  to.put(mu_.data(), mu_.size());
  each_used([&](const uint8_t* p, size_t n) { to.put(p, n); });
  if (!books_.empty() && sealed_ > 0) write_planes(to);
}

void RescueKvCache::read(ByteSource& from) {
  reset();
  stamps_.write(0, T_ / RKV_BLOCK);
  try {
    const ContentHead h = read_head(from, kRkvTag, dims_, cap_, prof_.key());
    if (h.sealed > h.len || h.sealed % RKV_BLOCK != 0 || h.len - h.sealed >= RKV_HOT) fatal("the saved cache is damaged: its lengths");
    if (h.sealed > T_) fatal("the saved cache holds " + std::to_string(h.sealed) + " sealed tokens, this one has room for " + std::to_string(T_));
    from.get(calibrated_.data(), calibrated_.size());
    from.get(mu_ready_.data(), mu_ready_.size());
    from.get(counters_.data(), counters_.size());
    from.get(tau_.data(), tau_.size());
    from.get(mu_.data(), mu_.size());
    for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i)
      if (counters()[i].next > policy_.slots())
        fatal("the saved cache has " + std::to_string(counters()[i].next) + " rescued rows in a layer, this one has room for " +
              std::to_string(policy_.slots()) + ": it needs a larger capacity");
    len_ = h.len;
    sealed_ = seal_to_ = h.sealed;
    each_used([&](uint8_t* p, size_t n) { from.get(p, n); });
    if (!books_.empty() && sealed_ > 0) read_planes(from);
    check_content();
  } catch (...) {
    reset();
    throw;
  }
  pace();  // for this capacity
}

void RescueKvCache::check_content() const {
  auto need = [](bool ok, const char* what) {
    if (!ok) fatal(std::string("the saved cache is damaged: ") + what);
  };
  const size_t H = dims_.n_kv, blocks = sealed_ / RKV_BLOCK, nb = T_ / RKV_BLOCK;
  for (uint32_t l = 0; l < dims_.n_layer; ++l) {
    need(calibrated_[l] <= 1 && mu_ready_[l] <= 1, "its flags");
    need(sealed_ == 0 || (prof_.center & 1u) == 0 || mu_ready_[l] == 1, "no Key mean");
  }
  for (size_t i = 0; i < size_t(dims_.n_layer) * H * RKV_D; ++i) need(std::isfinite(mu_.as<float>()[i]), "its Key means");
  std::vector<std::pair<uint32_t, uint32_t>> runs;  // rows of a block: first, count
  for (uint32_t l = 0; l < dims_.n_layer; ++l)
    for (int s = 0; s < 2; ++s) {
      const RkvCounters& c = counters()[2 * l + uint32_t(s)];
      const RkvTau &t = taus()[2 * l + uint32_t(s)], t0 = policy_.initial();
      need(c.sealed == sealed_ * H && c.rescued == c.next, "its counters");
      need(!std::isnan(t.tau) && std::fabs(t.hist_lo) < 1000 && (t.hist_bpo == 2.0f || t.hist_bpo == 8.0f) && t.rnd_thr == t0.rnd_thr,
           "its thresholds");
      const uint32_t* dir = (s == 0 ? kdir_ : vdir_).as<uint32_t>() + l * H * nb * 2;
      const uint16_t* scale = (s == 0 ? kscale_ : vscale_).as<uint16_t>() + l * H * T_;
      runs.clear();
      uint32_t broken = 0;
      for (size_t h = 0; h < H; ++h) {
        for (size_t b = 0; b < blocks; ++b) {
          const uint32_t* d = dir + (h * nb + b) * 2;
          need(d[1] <= c.next, "its directory");
          if (d[0] != 0) runs.emplace_back(d[1], uint32_t(std::popcount(d[0])));
        }
        for (uint32_t p = 0; p < sealed_; ++p) {
          const float x = ref::from_half_bits(scale[h * T_ + p]);
          need(x >= 0 || std::isnan(x), "its scales");
          need(!std::isinf(x), "its scales");
          broken += std::isnan(x);
        }
      }
      need(broken == c.nonfinite, "its scales");
      // Every used row belongs to one block.
      std::sort(runs.begin(), runs.end());
      uint32_t at = 0;
      for (const auto& [first, count] : runs) {
        need(first == at, "its directory");
        at += count;
      }
      need(at == c.next, "its directory");
    }
}

uint64_t RescueKvCache::allocated_bytes() const {
  uint64_t n = 0;
  for (const Buffer* b : {&codes_, &kscale_, &vscale_, &kdir_, &vdir_, &pool_, &hot_k_, &hot_v_, &scr_k_, &scr_v_,
                          &counters_, &tau_, &mu_, &bal_, &keys_, &cells_, &errors_, &errs_})
    if (*b) n += b->get()->allocatedSize();
  return n;
}

uint64_t RescueKvCache::used_bytes() const {
  const uint64_t LH = uint64_t(dims_.n_layer) * dims_.n_kv, row = RKV_D * sizeof(uint16_t);
  uint64_t n = uint64_t(sealed_) * LH * (code_bytes(0) + code_bytes(1) + 2 * sizeof(uint16_t));
  n += uint64_t(sealed_ / RKV_BLOCK) * LH * 2 * 2 * sizeof(uint32_t);
  const RkvCounters* c = counters_.as<RkvCounters>();
  const uint64_t prow = prof_.pool8 ? RKV_D + sizeof(uint16_t) : row;
  for (uint32_t i = 0; i < 2 * dims_.n_layer; ++i) n += uint64_t(c[i].next) * prow;
  n += uint64_t(len_ - sealed_) * LH * 2 * row;
  each_plane([&](const uint8_t*) { n += kCellBytes; });
  return n;
}

// ---- Seal ------------------------------------------------------------------------------

namespace {

void bind(Cmd& cmd, uint32_t index, const SealCall::At& at) { cmd.buf(index, at.buf, at.off); }

}  // namespace

void encode_assign(Device& dev, Cmd& cmd, const SealCall& c) {
  // One simdgroup per block, as many as a threadgroup can have.
  MTL::ComputePipelineState* ps = dev.pipeline("rkv_assign");
  const uint32_t most = static_cast<uint32_t>(ps->maxTotalThreadsPerThreadgroup()) / 32;
  cmd.set(ps);
  bind(cmd, 0, c.keys);
  bind(cmd, 1, c.dir[0]);
  bind(cmd, 2, c.dir[1]);
  bind(cmd, 3, c.counters);
  cmd.arg(4, c.args);
  cmd.dispatch(2, 1, 1, 32 * std::clamp(c.args.n_kv * c.args.n_blocks, 1u, std::max(1u, most)));
}

void encode_seal_passes(Device& dev, Cmd& cmd, FnConsts format, uint32_t trigger, bool stats_only, const SealCall& c) {
  const RkvSealArgs& a = c.args;
  FnConsts fc = format;
  fc.b(RKV_FC_STATS, stats_only).u(RKV_FC_TRIGGER, trigger);
  cmd.set(dev.pipeline("rkv_seal", fc));
  bind(cmd, 0, c.src[0]);
  bind(cmd, 1, c.src[1]);
  bind(cmd, 2, c.codes[0]);
  bind(cmd, 3, c.codes[1]);
  bind(cmd, 4, c.scale[0]);
  bind(cmd, 5, c.scale[1]);
  bind(cmd, 6, c.keys);
  bind(cmd, 7, c.counters);
  bind(cmd, 8, c.tau);
  cmd.arg(9, a);
  bind(cmd, 10, c.mean);
  const bool planes = c.cells.buf != nullptr;
  if (planes) {
    bind(cmd, 11, c.cells);
    bind(cmd, 12, c.errs);
  }
  cmd.dispatch(a.n_blocks * RKV_BLOCK, a.n_kv, 2, 32);
  if (stats_only) return;
  encode_assign(dev, cmd, c);
  if (a.slots == 0 && !planes) return;
  cmd.set(dev.pipeline("rkv_rescue", format));
  bind(cmd, 0, c.src[0]);
  bind(cmd, 1, c.src[1]);
  bind(cmd, 2, c.dir[0]);
  bind(cmd, 3, c.dir[1]);
  bind(cmd, 4, c.pool);
  cmd.arg(5, a);
  bind(cmd, 6, c.scale[0]);
  bind(cmd, 7, c.scale[1]);
  if (planes) {
    bind(cmd, 8, c.errs);
    bind(cmd, 9, c.error);
  }
  cmd.dispatch(a.n_blocks, a.n_kv, 2, 32);
}

void encode_fake_seal(Device& dev, Cmd& cmd, const FnConsts& fc, bool stats_only, const SealCall& c) {
  const RkvSealArgs& a = c.args;
  cmd.set(dev.pipeline("fq_seal", fc));
  bind(cmd, 0, c.src[0]);
  bind(cmd, 1, c.src[1]);
  bind(cmd, 2, c.keys);
  bind(cmd, 3, c.counters);
  bind(cmd, 4, c.tau);
  cmd.arg(5, a);
  bind(cmd, 6, c.mean);
  cmd.dispatch(a.n_blocks * RKV_BLOCK, a.n_kv, 2, 32);
  if (stats_only) return;
  encode_assign(dev, cmd, c);
  cmd.set(dev.pipeline("fq_apply", fc));
  bind(cmd, 0, c.src[0]);
  bind(cmd, 1, c.src[1]);
  bind(cmd, 2, c.dir[0]);
  bind(cmd, 3, c.dir[1]);
  cmd.arg(4, a);
  bind(cmd, 5, c.mean);
  cmd.dispatch(a.n_blocks * RKV_BLOCK, a.n_kv, 2, 32);
}

// ---- Attention ---------------------------------------------------------------------------

void encode_fp16_attention(Device& dev, Cmd& cmd, const Fp16AttnCall& c) {
  const PartPlan plan = plan_parts(c.n_tokens, c.target_parts != 0 ? c.target_parts : fp16_parts(c.n_tokens));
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
  cmd.dispatch(c.kv_heads * c.group, 1, 1, 128);
}

namespace {

int g_layout_force = -1;
std::map<std::pair<const MTL::Device*, std::string>, bool> g_layout;

// Runs a kernel that calls pf::write_layout and compares every lane's element
// coordinates with the measured layout (mpp_attn.h). keys: columns of the
// score tensor.
bool probe_layout(Device& dev, const std::string& kernel, uint32_t keys) {
  auto buf = NS::TransferPtr(dev.mtl()->newBuffer(32 * 512 * sizeof(int32_t), MTL::ResourceStorageModeShared));
  std::memset(buf->contents(), 0xff, buf->length());
  {
    Cmd cmd(dev);
    cmd.set(dev.pipeline(kernel));
    cmd.buf(0, buf.get());
    cmd.dispatch(1, 1, 1, 32);
    cmd.run();
  }
  const int32_t* p = static_cast<const int32_t*>(buf->contents());
  for (uint32_t lane = 0; lane < 32; ++lane) {
    const int32_t* q = p + lane * 512;
    if (q[0] != int32_t(keys / 2) || q[1] != 64) return false;
    const uint32_t r0 = ((lane >> 1) & 3) | (((lane >> 4) & 1) << 2);
    const uint32_t c0 = 4 * ((lane & 1) | (((lane >> 3) & 1) << 1));
    auto matches = [&](const int32_t* e, uint32_t n) {
      for (uint32_t i = 0; i < n; ++i) {
        const int32_t col = int32_t(16 * (i / 8) + c0 + i % 4), row = int32_t(r0 + 8 * ((i / 4) % 2));
        if (e[3 * i] != col || e[3 * i + 1] != row || e[3 * i + 2] != 1) return false;
      }
      return true;
    };
    if (!matches(q + 2, keys / 2) || !matches(q + 200, 64)) return false;
  }
  return true;
}

bool measured_layout(Device& dev, const std::string& kernel, uint32_t keys) {
  if (g_layout_force >= 0) return g_layout_force == 1;
  const std::pair<const MTL::Device*, std::string> key{dev.mtl(), kernel};
  auto it = g_layout.find(key);
  if (it == g_layout.end()) it = g_layout.emplace(key, probe_layout(dev, kernel, keys)).first;
  return it->second;
}

}  // namespace

bool prefill_fast_layout(Device& dev) { return measured_layout(dev, "prefill_layout_probe", RKV_PF_NK); }
bool decode_int8_layout(Device& dev) { return measured_layout(dev, "int8_layout_probe", RKV_BLOCK); }

void force_tensor_layout(int mode) { g_layout_force = mode; }

void encode_fp16_prefill(Device& dev, Cmd& cmd, const Fp16PrefillCall& c) {
  const PrefillPlan plan = plan_prefill(c.n_tok, c.pos0 + c.n_tok, c.kv_heads, c.group, RKV_PF_SG, c.part->length());
  PrefillArgs a{};
  a.n_tok = c.n_tok;
  a.pos0 = c.pos0;
  a.launch_q = c.kv_heads * c.group;
  a.n_q = c.n_q != 0 ? c.n_q : a.launch_q;
  a.q0 = c.q0;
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
  cmd.tgmem(0, prefill_tile_bytes(RKV_PF_SG));
  cmd.dispatch(plan.tg_x, c.kv_heads, plan.n_parts, 32 * RKV_PF_SG);
  if (plan.n_parts > 1) encode_prefill_merge(dev, cmd, a, c.part, c.out);
}

// ---- FP16 cache ----------------------------------------------------------------------

Fp16Cache::Fp16Cache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, uint32_t target_parts)
    : dev_(dev), al_(al), dims_(dims), cap_(cache_capacity(dims, capacity)), target_parts_(target_parts), stamps_(cap_) {
  const size_t per_stream = size_t(dims_.n_layer) * dims_.n_kv * cap_ * dims_.head_dim * sizeof(uint16_t);
  k_ = al_.alloc("kv", per_stream);
  v_ = al_.alloc("kv", per_stream);
  part_ = al_.alloc("attn_scratch", fp16_part_bytes(dims_, target_parts_));
  prefill_fast_layout(dev_);
}

void Fp16Cache::balance_keys(const std::vector<float>& factors) { bal_ = balance_buffer(al_, dims_, factors); }

size_t Fp16Cache::layer_offset(uint32_t layer) const {
  return size_t(layer) * dims_.n_kv * cap_ * dims_.head_dim * sizeof(uint16_t);
}

uint64_t Fp16Cache::allocated_bytes() const { return k_.get()->allocatedSize() + v_.get()->allocatedSize(); }

std::vector<uint8_t> Fp16Cache::save() const {
  if (open_) fatal("save() of a cache that is half written");
  StateWriter w;
  w.pod(StateHead{kFp16Tag, len_, 0, 0, stamps_.id(), stamps_.now()});
  return std::move(w.b);
}

void Fp16Cache::restore(const std::vector<uint8_t>& state) {
  StateReader r{state};
  len_ = open_state(r, kFp16Tag, sizeof(StateHead), stamps_, [](const StateHead& s) { return s.len; }).len;
  open_ = false;
}

void Fp16Cache::truncate(uint32_t n) {
  check_truncate(open_, len_, n);
  len_ = n;
}

template <class Fn>
void Fp16Cache::each_used(Fn fn) const {
  const size_t row = RKV_D * sizeof(uint16_t);
  for (uint32_t l = 0; l < dims_.n_layer && len_ > 0; ++l)
    for (const Buffer* b : {&k_, &v_})
      for (size_t h = 0; h < dims_.n_kv; ++h) fn(b->as<uint8_t>() + layer_offset(l) + h * cap_ * row, len_ * row);
}

void Fp16Cache::write(ByteSink& to) const {
  if (open_) fatal("a half written cache cannot be saved");
  write_head(to, kFp16Tag, dims_, len_, 0, describe());
  each_used([&](const uint8_t* p, size_t n) { to.put(p, n); });
}

void Fp16Cache::read(ByteSource& from) {
  reset();
  stamps_.write(0, cap_);
  try {
    len_ = read_head(from, kFp16Tag, dims_, cap_, describe()).len;
    each_used([&](uint8_t* p, size_t n) { from.get(p, n); });
  } catch (...) {
    reset();
    throw;
  }
}

void Fp16Cache::begin_forward(uint32_t pos, uint32_t n) {
  check_begin(open_, len_, cap_, pos, n);
  open_ = true;
  stamps_.write(pos, n);
}

uint64_t Fp16Cache::used_bytes() const {
  return uint64_t(len_) * dims_.n_layer * dims_.n_kv * dims_.head_dim * 2 * sizeof(uint16_t);
}

void Fp16Cache::encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) {
  if (!open_ || pos != len_ || n > cap_ - pos) fatal("encode_layer outside begin_forward");
  const size_t off = layer_offset(layer);
  RopeArgs ra{};
  ra.n_q = dims_.n_head;
  ra.n_kv = dims_.n_kv;
  ra.pos0 = pos;
  ra.n_tok = n;
  ra.q_scale = 1.0f / std::sqrt(float(dims_.head_dim));
  ra.head_stride = cap_;
  cmd.set(dev_.pipeline("fp16_append", FnConsts().b(RKV_FC_BAL, bool(bal_))));
  cmd.buf(0, io.q);
  cmd.buf(1, io.k);
  cmd.buf(2, io.v);
  cmd.buf(3, io.q_att);
  cmd.buf(4, k_.get(), off);
  cmd.buf(5, v_.get(), off);
  cmd.arg(6, ra);
  if (bal_) cmd.buf(7, bal_.get(), size_t(layer) * dims_.n_kv * RKV_D * sizeof(float));
  cmd.dispatch(dims_.n_head + dims_.n_kv, n, 1, 32);
  if (n == 1) {
    encode_fp16_attention(dev_, cmd, {io.q_att, 0, k_.get(), off, v_.get(), off, part_.get(), io.attn, 0, pos + 1, cap_,
                                      dims_.n_kv, dims_.group(), target_parts_});
  } else {
    encode_fp16_prefill(dev_, cmd,
                        {io.q_att, k_.get(), off, v_.get(), off, io.attn, part_.get(), n, pos, cap_, dims_.n_kv, dims_.group()});
  }
}

}  // namespace rkv
