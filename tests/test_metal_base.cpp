// Phase 2: device, allocator, shader build, FP16 map and merge kernels.
#include <cmath>
#include <cstring>
#include <vector>

#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/kv_cache.h"
#include "../src/ref/cache_ref.h"
#include "../src/ref/quant_ref.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::Rng;

namespace {

// Runs FP16 attention on random data and returns the worst relative L2 error
// over the query heads against the double-precision reference.
double fp16_attention_error(Device& dev, Allocator& al, int n, uint32_t target_parts, double q_scale, double* gpu_ms) {
  const int H = 8, G = 4, Hq = H * G, D = RKV_D;
  const int T = (n + 31) / 32 * 32;
  Rng rng(1000 + n + target_parts);
  Buffer k = al.alloc("test", size_t(H) * T * D * 2), v = al.alloc("test", size_t(H) * T * D * 2);
  Buffer q = al.alloc("test", size_t(Hq) * D * 4), out = al.alloc("test", size_t(Hq) * D * 4);
  const PartPlan plan = plan_parts(n, target_parts);
  Buffer part = al.alloc("test", size_t(Hq) * std::max(plan.n_parts, 1u) * RKV_PART * 4);
  uint16_t* kp = k.as<uint16_t>();
  uint16_t* vp = v.as<uint16_t>();
  for (size_t i = 0; i < size_t(H) * T * D; ++i) {
    kp[i] = ref::to_half_bits(static_cast<float>(rng.gauss()));
    vp[i] = ref::to_half_bits(static_cast<float>(rng.gauss()));
  }
  float* qp = q.as<float>();
  for (int i = 0; i < Hq * D; ++i) qp[i] = static_cast<float>(q_scale * rng.gauss() / std::sqrt(128.0));
  {
    Cmd cmd(dev);
    encode_fp16_attention(dev, cmd, {q.get(), 0, k.get(), 0, v.get(), 0, part.get(), out.get(), 0,
                                     static_cast<uint32_t>(n), static_cast<uint32_t>(T), H, G, target_parts});
    cmd.run();
    if (gpu_ms) *gpu_ms = cmd.gpu_ms();
  }
  double worst = 0;
  std::vector<float> kf(size_t(n) * D), vf(size_t(n) * D), o(G * D);
  for (int h = 0; h < H; ++h) {
    for (size_t i = 0; i < size_t(n) * D; ++i) {
      kf[i] = ref::from_half_bits(kp[size_t(h) * T * D + i]);
      vf[i] = ref::from_half_bits(vp[size_t(h) * T * D + i]);
    }
    ref::attention(qp + h * G * D, G, kf.data(), vf.data(), n, 1.0f, o.data());
    for (int g = 0; g < G; ++g)
      worst = std::max(worst, ref::rel_l2(out.as<float>() + (h * G + g) * D, o.data() + g * D, D));
  }
  al.free(k); al.free(v); al.free(q); al.free(out); al.free(part);
  return worst;
}

}  // namespace

TEST(metal, device_info) {
  Device dev;
  ctx.note("device: " + dev.name());
  ctx.metric("recommendedMaxWorkingSetSize (GB)", dev.max_working_set() / 1e9);
  ctx.metric("maxBufferLength (GB)", dev.max_buffer_length() / 1e9);
  MTL::ComputePipelineState* p = dev.pipeline("fp16_attn_map", FnConsts().u(RKV_FC_G, 4));
  ctx.metric("fp16_attn_map maxTotalThreadsPerThreadgroup", static_cast<double>(p->maxTotalThreadsPerThreadgroup()));
  ctx.metric("fp16_attn_map threadExecutionWidth", static_cast<double>(p->threadExecutionWidth()));
  CHECK(p->threadExecutionWidth() == 32);
  Allocator al(dev);
  Buffer b = al.alloc("x", 100000);
  CHECK(al.allocated("x") >= 100000);
  CHECK(b.as<uint8_t>()[99999] == 0);
  al.free(b);
  CHECK(al.allocated("x") == 0);
}

TEST(metal, fp16_attention_matches_reference) {
  Device dev;
  Allocator al(dev);
  for (int n : {1, 31, 32, 33, 4095, 4096, 65536}) {
    double ms = 0;
    const double err = fp16_attention_error(dev, al, n, 64, 3.0, &ms);
    ctx.metric("N=" + std::to_string(n) + " rel L2 (P=64)", err);
    CHECK_MSG(err < 1e-3, "N=%d error %.3g", n, err);
  }
  for (uint32_t p : {1u, 16u, 256u}) {
    const double err = fp16_attention_error(dev, al, 4096, p, 3.0, nullptr);
    ctx.metric("N=4096 rel L2 (P=" + std::to_string(p) + ")", err);
    CHECK(err < 1e-3);
  }
  // Very peaked scores: one token dominates.
  const double err = fp16_attention_error(dev, al, 4096, 64, 30.0, nullptr);
  ctx.metric("N=4096 rel L2, peaked scores", err);
  CHECK(err < 1e-3);
}
