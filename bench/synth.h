// Synthetic activations for kernel benchmarks: a cache is driven the way
// Qwen3::forward drives it, with K/V/Q vectors drawn from a fixed pool so
// that long contexts cost no generation time.
#pragma once

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "allocator.h"
#include "device.h"
#include "kv_cache.h"

namespace rkv::bench {

class SynthDriver {
 public:
  SynthDriver(Device& dev, Allocator& al, const ModelDims& dims, uint32_t max_chunk, uint64_t seed = 1)
      : dev_(dev), al_(al), dims_(dims), max_chunk_(max_chunk) {
    // A pool of 4096 vectors per kind; Keys get strong channels and offsets.
    uint64_t s = seed;
    auto next = [&s]() {
      uint64_t z = (s += 0x9e3779b97f4a7c15ull);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      return z ^ (z >> 31);
    };
    auto gauss = [&]() {
      double u1 = ((next() >> 11) + 1) * 0x1.0p-53, u2 = (next() >> 11) * 0x1.0p-53;
      return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    };
    pool_k_.resize(kPool * 128);
    pool_v_.resize(kPool * 128);
    pool_q_.resize(kPool * 128);
    for (size_t i = 0; i < kPool; ++i) {
      const double nk = std::exp(0.3 * gauss()), nv = std::exp(0.5 * gauss());
      for (int e = 0; e < 128; ++e) {
        double x = gauss() * nk;
        if (e == 5 || e == 70) x *= 6.0;
        if (e == 17) x += 12.0;
        pool_k_[i * 128 + e] = static_cast<float>(x);
        pool_v_[i * 128 + e] = static_cast<float>(gauss() * nv);
        pool_q_[i * 128 + e] = static_cast<float>(0.3 * gauss());
      }
    }
    for (uint32_t l = 0; l < dims.n_layer; ++l) {
      qb_.push_back(al.alloc("bench", size_t(max_chunk) * dims.n_head * 128 * 4));
      qa_.push_back(al.alloc("bench", size_t(max_chunk) * dims.n_head * 128 * 4));
      at_.push_back(al.alloc("bench", size_t(max_chunk) * dims.n_head * 128 * 4));
      kb_.push_back(al.alloc("bench", size_t(max_chunk) * dims.n_kv * 128 * 4));
      vb_.push_back(al.alloc("bench", size_t(max_chunk) * dims.n_kv * 128 * 4));
    }
    spare_ = al.alloc("bench", 2 * size_t(max_chunk) * 9728 * 4);  // what Qwen3-4B leaves idle during attention
  }
  ~SynthDriver() {
    for (auto* list : {&qb_, &kb_, &vb_, &qa_, &at_})
      for (Buffer& b : *list) al_.free(b);
    al_.free(spare_);
  }
  SynthDriver(const SynthDriver&) = delete;
  SynthDriver& operator=(const SynthDriver&) = delete;

  // One forward of n tokens at the cache's length; returns its GPU time in ms.
  // With seal_ms, the work encode_resume adds after a sync (the seal of a
  // RescueKV cache in split-seal mode) runs in a command buffer of its own,
  // whose GPU time is added to *seal_ms as well as to the total.
  double forward(KvCache& cache, uint32_t n, double* seal_ms = nullptr) {
    const uint32_t pos = cache.length();
    for (uint32_t l = 0; l < dims_.n_layer; ++l) {
      float* q = qb_[l].as<float>();
      float* k = kb_[l].as<float>();
      float* v = vb_[l].as<float>();
      for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t h = 0; h < dims_.n_head; ++h)
          std::memcpy(q + (size_t(t) * dims_.n_head + h) * 128, &pool_q_[pick(l, pos + t, h) * 128], 512);
        for (uint32_t h = 0; h < dims_.n_kv; ++h) {
          std::memcpy(k + (size_t(t) * dims_.n_kv + h) * 128, &pool_k_[pick(l, pos + t, 100 + h) * 128], 512);
          std::memcpy(v + (size_t(t) * dims_.n_kv + h) * 128, &pool_v_[pick(l, pos + t, 200 + h) * 128], 512);
        }
      }
    }
    double ms = 0;
    cache.begin_forward(pos, n);
    auto cmd = std::make_unique<Cmd>(dev_);
    for (uint32_t l = 0; l < dims_.n_layer; ++l) {
      cache.encode_layer(*cmd, l, pos, n,
                         LayerIO{qb_[l].get(), kb_[l].get(), vb_[l].get(), qa_[l].get(), at_[l].get(), spare_.get(), spare_.size()});
      if (cache.wants_sync(l)) {
        cmd->run();
        ms += cmd->gpu_ms();
        cmd.reset();
        cmd = std::make_unique<Cmd>(dev_);
        cache.on_sync(l);
        cache.encode_resume(*cmd, l);
        if (seal_ms) {
          cmd->run();
          ms += cmd->gpu_ms();
          *seal_ms += cmd->gpu_ms();
          cmd.reset();
          cmd = std::make_unique<Cmd>(dev_);
        }
      }
    }
    cmd->run();
    ms += cmd->gpu_ms();
    cmd.reset();
    cache.end_forward(pos, n);
    return ms;
  }

  // The attention output of the last forward: [token][query head][128].
  const Buffer& output(uint32_t layer) const { return at_[layer]; }

  // Fills the cache to `len` tokens with full chunks.
  void fill(KvCache& cache, uint32_t len) {
    while (cache.length() < len) forward(cache, std::min(max_chunk_, len - cache.length()));
  }

 private:
  static constexpr size_t kPool = 4096;
  static size_t pick(uint32_t l, uint32_t pos, uint32_t h) {
    uint64_t z = (uint64_t(l) << 48) ^ (uint64_t(pos) << 12) ^ h;
    z = (z ^ (z >> 33)) * 0xff51afd7ed558ccdull;
    z = (z ^ (z >> 33)) * 0xc4ceb9fe1a85ec53ull;
    return size_t((z ^ (z >> 33)) % kPool);
  }

  Device& dev_;
  Allocator& al_;
  ModelDims dims_;
  uint32_t max_chunk_;
  std::vector<float> pool_k_, pool_v_, pool_q_;
  std::vector<Buffer> qb_, kb_, vb_, qa_, at_;
  Buffer spare_;
};

}  // namespace rkv::bench
