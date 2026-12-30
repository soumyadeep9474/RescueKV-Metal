// Runs the KV caches without a model: synthetic activations, and a driver that
// makes the same calls as Qwen3::forward.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "../src/allocator.h"
#include "../src/cache_file.h"
#include "../src/device.h"
#include "../src/error.h"
#include "../src/kv_cache.h"
#include "../src/ref/quant_ref.h"
#include "util.h"

namespace rkv::test {

// Activations as the model would produce them after RoPE: Keys with strong
// channels and constant offsets, Values plain, queries scaled so that scores
// spread over a few units.
struct Inputs {
  ModelDims dims;
  uint32_t len;
  std::vector<std::vector<float>> q, k, v;  // per layer: [len][heads][128]

  Inputs(const ModelDims& d, uint32_t n, uint64_t seed) : dims(d), len(n) {
    Rng rng(seed);
    for (uint32_t l = 0; l < d.n_layer; ++l) {
      q.emplace_back(size_t(n) * d.n_head * 128);
      k.emplace_back(size_t(n) * d.n_kv * 128);
      v.emplace_back(size_t(n) * d.n_kv * 128);
      for (float& x : q.back()) x = static_cast<float>(0.3 * rng.gauss());
      for (size_t i = 0; i < size_t(n) * d.n_kv; ++i) {
        const double nk = std::exp(0.3 * rng.gauss()), nv = std::exp(0.5 * rng.gauss());
        for (int e = 0; e < 128; ++e) {
          double x = rng.gauss() * nk;
          if (e == 5 || e == 70) x *= 6.0;
          if (e == 17) x += 12.0;
          k.back()[i * 128 + e] = static_cast<float>(x);
          v.back()[i * 128 + e] = static_cast<float>(rng.gauss() * nv);
        }
      }
    }
  }

  // The vector as the cache stores it in FP16: rotated or not.
  void stored(uint32_t l, int s, uint32_t h, uint32_t p, bool rotate, float* out) const {
    const float* x = &(s == 0 ? k : v)[l][(size_t(p) * dims.n_kv + h) * 128];
    float y[128];
    if (rotate) ref::rotate(x, y);
    else std::memcpy(y, x, sizeof y);
    for (int e = 0; e < 128; ++e) out[e] = ref::round_to_half(y[e]);
  }
};

// Runs forwards through any KvCache the way Qwen3::forward does, with the
// synthetic activations in per-layer buffers.
struct Driver {
  Device& dev;
  Allocator& al;
  ModelDims dims;
  uint32_t max_chunk;
  std::vector<Buffer> qb, kb, vb, qa, at;
  Buffer spare;  // spare_rows rows of K and of V

  Driver(Device& d, Allocator& a, const ModelDims& m, uint32_t chunk, uint32_t spare_rows = 8192)
      : dev(d), al(a), dims(m), max_chunk(chunk), spare(a.alloc("test", size_t(spare_rows) * 2 * 256)) {
    for (uint32_t l = 0; l < m.n_layer; ++l) {
      qb.push_back(al.alloc("test", size_t(chunk) * m.n_head * 128 * 4));
      qa.push_back(al.alloc("test", size_t(chunk) * m.n_head * 128 * 4));
      at.push_back(al.alloc("test", size_t(chunk) * m.n_head * 128 * 4));
      kb.push_back(al.alloc("test", size_t(chunk) * m.n_kv * 128 * 4));
      vb.push_back(al.alloc("test", size_t(chunk) * m.n_kv * 128 * 4));
    }
  }
  ~Driver() {
    for (auto* list : {&qb, &kb, &vb, &qa, &at})
      for (Buffer& b : *list) al.free(b);
    al.free(spare);
  }

  void forward(KvCache& cache, const Inputs& in, uint32_t n) { forward(cache, in, n, cache.length()); }

  // The next n tokens get the activations of tokens from, from + 1, ... of `in`.
  void forward(KvCache& cache, const Inputs& in, uint32_t n, uint32_t from) {
    const uint32_t pos = cache.length(), nq = dims.n_head, nkv = dims.n_kv;
    for (uint32_t l = 0; l < dims.n_layer; ++l) {
      std::memcpy(qb[l].data(), &in.q[l][size_t(from) * nq * 128], size_t(n) * nq * 128 * 4);
      std::memcpy(kb[l].data(), &in.k[l][size_t(from) * nkv * 128], size_t(n) * nkv * 128 * 4);
      std::memcpy(vb[l].data(), &in.v[l][size_t(from) * nkv * 128], size_t(n) * nkv * 128 * 4);
    }
    cache.begin_forward(pos, n);
    auto cmd = std::make_unique<Cmd>(dev);
    for (uint32_t l = 0; l < dims.n_layer; ++l) {
      cache.encode_layer(*cmd, l, pos, n,
                         LayerIO{qb[l].get(), kb[l].get(), vb[l].get(), qa[l].get(), at[l].get(), spare.get(), spare.size()});
      if (cache.wants_sync(l)) {
        cmd->run();
        cmd.reset();
        cmd = std::make_unique<Cmd>(dev);
        cache.on_sync(l);
        cache.encode_resume(*cmd, l);
      }
    }
    cmd->run();
    cmd.reset();
    cache.end_forward(pos, n);
  }

  // Prefill in chunks up to `len` tokens.
  void fill(KvCache& cache, const Inputs& in, uint32_t len) {
    while (cache.length() < len) forward(cache, in, std::min(max_chunk, len - cache.length()));
  }
};

// What KvCache::write() and read() exchange with a file, in memory.
struct MemorySink final : ByteSink {
  std::vector<uint8_t> b;
  void put(const void* p, size_t n) override { b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); }
};
struct MemorySource final : ByteSource {
  const std::vector<uint8_t>& b;
  size_t at = 0;
  explicit MemorySource(const std::vector<uint8_t>& from) : b(from) {}
  void get(void* p, size_t n) override {
    if (n > b.size() - at) fatal("the content ends too early");
    std::memcpy(p, b.data() + at, n);
    at += n;
  }
};
inline std::vector<uint8_t> content(const KvCache& c) {
  MemorySink s;
  c.write(s);
  return s.b;
}

// The profile the results were first measured with: K3/V3, rotation, centered
// Keys, L2 trigger, 2.5% of FP16 pool rows.
inline QuantProfile chosen() {
  QuantProfile p;
  p.kbits = p.vbits = 3;
  p.rotate = true;
  p.trigger = RKV_TRIG_L2;
  p.rho = 0.025;
  p.center = 1;
  return p;
}

}  // namespace rkv::test
