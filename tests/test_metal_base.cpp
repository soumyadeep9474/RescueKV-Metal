// Phase 2: device, allocator, shader build, FP16 map and merge kernels.
#include <cmath>
#include <cstring>
#include <vector>

#include "../bench/gpu_meter.h"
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
// over the query heads against the double-precision reference. target_parts: 0
// for the usual partitions.
double fp16_attention_error(Device& dev, Allocator& al, int n, uint32_t target_parts, double q_scale, double* gpu_ms) {
  const int H = 8, G = 4, Hq = H * G, D = RKV_D;
  const int T = (n + 31) / 32 * 32;
  Rng rng(1000 + n + target_parts);
  Buffer k = al.alloc("test", size_t(H) * T * D * 2), v = al.alloc("test", size_t(H) * T * D * 2);
  Buffer q = al.alloc("test", size_t(Hq) * D * 4), out = al.alloc("test", size_t(Hq) * D * 4);
  const PartPlan plan = plan_parts(n, target_parts != 0 ? target_parts : fp16_parts(n));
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
  for (int n : {1, 31, 32, 33, 600, 2560, 4095, 4096, 65536}) {
    double ms = 0;
    const double err = fp16_attention_error(dev, al, n, 0, 3.0, &ms);
    ctx.metric("N=" + std::to_string(n) + " rel L2 (usual partitions)", err);
    CHECK_MSG(err < 1e-3, "N=%d error %.3g", n, err);
  }
  for (uint32_t p : {1u, 64u, 256u}) {
    const double err = fp16_attention_error(dev, al, 4096, p, 3.0, nullptr);
    ctx.metric("N=4096 rel L2 (P=" + std::to_string(p) + ")", err);
    CHECK(err < 1e-3);
  }
  // Very peaked scores: one token dominates.
  const double err = fp16_attention_error(dev, al, 4096, 64, 30.0, nullptr);
  ctx.metric("N=4096 rel L2, peaked scores", err);
  CHECK(err < 1e-3);
}

TEST(metal, profiled_kernels_run_one_by_one) {
  // Two launches that only share what they read. Metal would run their passes
  // at the same time, and the times of the kernels would add up to more than
  // the command took.
  Device dev;
  Allocator al(dev);
  const uint32_t n = 16384;
  const int runs = 20;
  const Buffer kv = al.alloc("test", size_t(8) * n * RKV_D * 2), q = al.alloc("test", size_t(32) * RKV_D * 4);
  Buffer part[2], out[2];
  for (int i = 0; i < 2; ++i) {
    part[i] = al.alloc("test", size_t(32) * 32 * RKV_PART * 4);
    out[i] = al.alloc("test", size_t(32) * RKV_D * 4);
  }
  dev.start_profile();
  double total = 0, sum = 0;
  for (int r = 0; r < runs; ++r) {
    Cmd cmd(dev);
    for (int i = 0; i < 2; ++i)
      encode_fp16_attention(dev, cmd, {q.get(), 0, kv.get(), 0, kv.get(), 0, part[i].get(), out[i].get(), 0, n, n, 8, 4, 0});
    cmd.run();
    total += cmd.gpu_ms();
  }
  uint64_t dispatches = 0;
  for (const auto& [kernel, t] : dev.stop_profile()) {
    sum += t.ms;
    dispatches += t.dispatches;
  }
  ctx.metric("GPU time of the commands (ms)", total);
  ctx.metric("sum over the kernels (ms)", sum);
  CHECK(dispatches == uint64_t(runs) * 4);  // a map and a merge per launch
  CHECK(sum <= 1.02 * total);
  CHECK(sum > 0.5 * total);
}

TEST(metal, gpu_meter) {
  // The clock and energy counters of the benchmarks read plausible values
  // while the GPU works, or are not available at all.
  bench::GpuMeter meter;
  ctx.metric("the counters can be read (1 = yes)", meter.available());
  if (!meter.available()) return;
  Device dev;
  Allocator al(dev);
  const uint32_t n = 16384;
  const Buffer kv = al.alloc("test", size_t(8) * n * RKV_D * 2), q = al.alloc("test", size_t(32) * RKV_D * 4);
  const Buffer part = al.alloc("test", size_t(32) * 32 * RKV_PART * 4), out = al.alloc("test", size_t(32) * RKV_D * 4);
  double busy = 0;
  meter.start();
  while (busy < 0.5) {
    Cmd cmd(dev);
    for (int i = 0; i < 20; ++i)
      encode_fp16_attention(dev, cmd, {q.get(), 0, kv.get(), 0, kv.get(), 0, part.get(), out.get(), 0, n, n, 8, 4, 0});
    cmd.run();
    busy += cmd.gpu_ms() * 1e-3;
  }
  const bench::GpuMeter::Reading r = meter.stop();
  ctx.metric("GPU time of the commands (s)", busy);
  ctx.metric("time with the GPU powered (s)", r.active_s);
  ctx.metric("mean clock (MHz)", r.mhz);
  ctx.metric("mean power (W)", r.joules / r.active_s);
  CHECK(r.active_s > 0.9 * busy);
  CHECK(r.mhz > 100 && r.mhz < 5000);
  CHECK(r.joules / r.active_s > 0.2 && r.joules / r.active_s < 300);
}
