// Phase 3: GGUF loader, model kernels against the CPU reference, and the
// GPU forward pass against the CPU forward pass.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

#include "../shaders/common.h"
#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/gguf.h"
#include "../src/kv_cache.h"
#include "../src/qwen3.h"
#include "../src/ref/cache_ref.h"
#include "../src/ref/model_ref.h"
#include "../src/ref/quant_ref.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"
#include "ollama.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::Rng;

namespace {

const GgufTensor* first_of_type(const GgufFile& f, uint32_t type) {
  for (const auto& t : f.tensors())
    if (t.type == type && t.name.rfind("blk.", 0) == 0 && t.ne.size() == 2) return &t;
  return nullptr;
}

}  // namespace

TEST(model, gguf_load) {
  const std::string path = test::model_path();
  CHECK_MSG(!path.empty(), "no model: set RESCUEKV_GGUF or RESCUEKV_TAG");
  if (path.empty()) return;
  GgufFile f(path);
  ctx.note("model file: " + path);
  ctx.note("architecture: " + f.str("general.architecture") + ", name: " + (f.has("general.name") ? f.str("general.name") : "?"));
  std::map<std::string, int> types;
  for (const auto& t : f.tensors()) types[ggml_type_name(t.type)]++;
  for (const auto& [k, v] : types) ctx.metric("tensors of type " + k, v);
  CHECK(f.str("general.architecture") == "qwen3");
  Device dev;
  Allocator al(dev);
  f.bind(al, 1ull << 30);  // force several overlapping views
  ctx.metric("no-copy buffers with a 1 GiB limit", static_cast<double>(f.buffer_count()));
  CHECK(f.buffer_count() >= 2);
  long bad = 0;
  for (const auto& t : f.tensors()) {
    const GgufFile::Ref r = f.ref(t);
    bad += static_cast<const uint8_t*>(const_cast<MTL::Buffer*>(r.buf)->contents()) + r.off != f.data(t);
  }
  ctx.metric("tensors whose Metal view is not the mmap itself", static_cast<double>(bad));
  CHECK(bad == 0);
  CHECK(al.allocated("weights") >= f.file_size());
}

TEST(model, matmul_kernels) {
  const std::string path = test::model_path();
  if (path.empty()) { ctx.fail(__FILE__, __LINE__, "no model"); return; }
  Device dev;
  Allocator al(dev);
  GgufFile f(path);
  f.bind(al, dev.max_buffer_length());
  Rng rng(11);
  std::vector<const GgufTensor*> mats = {first_of_type(f, GGML_Q4_K), first_of_type(f, GGML_Q6_K)};
  for (const GgufTensor* t : mats) {
    CHECK(t != nullptr);
    if (!t) continue;
    const uint32_t n_in = static_cast<uint32_t>(t->ne[0]), n_out = static_cast<uint32_t>(t->rows());
    const Weight w{f.ref(*t), t->type, n_in, n_out, static_cast<uint32_t>(t->row_bytes())};
    // n = 1 is the matrix-vector kernel; 5, 32 and 77 use 32-token tiles, 128
    // and 512 64-token tiles. The accumulating runs add onto Y = 1.
    for (uint32_t ntok : {1u, 5u, 32u, 77u, 128u, 512u}) {
      Buffer X = al.alloc("test", size_t(ntok) * n_in * 4), Y = al.alloc("test", size_t(ntok) * n_out * 4);
      for (size_t i = 0; i < size_t(ntok) * n_in; ++i) X.as<float>()[i] = static_cast<float>(rng.gauss());
      std::vector<float> ref(size_t(ntok) * n_out);
      const uint32_t rows = std::min(ntok, 40u);  // rows checked against the CPU
      for (uint32_t r = 0; r < rows; ++r) ref::matvec(f, *t, X.as<float>() + size_t(r) * n_in, ref.data() + size_t(r) * n_out);
      for (int acc = 0; acc < 2; ++acc) {
        for (size_t i = 0; i < size_t(ntok) * n_out; ++i) Y.as<float>()[i] = acc ? 1.0f : 0.0f;
        Cmd cmd(dev);
        encode_matmul(dev, cmd, w, X.get(), 0, n_in, Y.get(), 0, n_out, ntok, acc == 1);
        cmd.run();
        double worst = 0;
        std::vector<float> got(n_out);
        for (uint32_t r = 0; r < rows; ++r) {
          for (uint32_t i = 0; i < n_out; ++i) got[i] = Y.as<float>()[size_t(r) * n_out + i] - (acc ? 1.0f : 0.0f);
          worst = std::max(worst, ref::rel_l2(got.data(), ref.data() + size_t(r) * n_out, n_out));
        }
        const bool mv = ntok == 1;
        ctx.metric(std::string(ggml_type_name(t->type)) + " " + t->name + (mv ? " matvec" : " gemm n=" + std::to_string(ntok)) +
                       (acc ? " +=" : ""),
                   worst);
        CHECK(worst < (mv ? 1e-4 : 3e-3));
      }
      al.free(X);
      al.free(Y);
    }
  }
}

TEST(model, norm_rope_attention_kernels) {
  Device dev;
  Allocator al(dev);
  Rng rng(12);
  // qk_norm_rope against the CPU reference.
  const uint32_t nq = 32, nkv = 8, ntok = 3, pos0 = 1000;
  Buffer q = al.alloc("t", size_t(ntok) * nq * 128 * 4), k = al.alloc("t", size_t(ntok) * nkv * 128 * 4);
  Buffer qw = al.alloc("t", 128 * 4), kw = al.alloc("t", 128 * 4), inv = al.alloc("t", 64 * 4);
  for (size_t i = 0; i < size_t(ntok) * nq * 128; ++i) q.as<float>()[i] = static_cast<float>(rng.gauss() * 3);
  for (size_t i = 0; i < size_t(ntok) * nkv * 128; ++i) k.as<float>()[i] = static_cast<float>(rng.gauss() * 3);
  for (int i = 0; i < 128; ++i) { qw.as<float>()[i] = static_cast<float>(1 + 0.3 * rng.gauss()); kw.as<float>()[i] = static_cast<float>(1 + 0.3 * rng.gauss()); }
  const std::vector<float> invf = ref::rope_inv_freq(5e6);
  std::memcpy(inv.data(), invf.data(), 64 * 4);
  std::vector<float> qref(q.as<float>(), q.as<float>() + size_t(ntok) * nq * 128), kref(k.as<float>(), k.as<float>() + size_t(ntok) * nkv * 128);
  {
    RopeArgs ra{};
    ra.n_q = nq; ra.n_kv = nkv; ra.pos0 = pos0; ra.n_tok = ntok; ra.eps = 1e-6f;
    Cmd cmd(dev);
    cmd.set(dev.pipeline("qk_norm_rope"));
    cmd.buf(0, q.get()); cmd.buf(1, k.get()); cmd.buf(2, qw.get()); cmd.buf(3, kw.get()); cmd.buf(4, inv.get()); cmd.arg(5, ra);
    cmd.dispatch(nq + nkv, ntok, 1, 32);
    cmd.run();
  }
  double worst = 0;
  for (uint32_t t = 0; t < ntok; ++t) {
    for (uint32_t h = 0; h < nq + nkv; ++h) {
      float* src = h < nq ? &qref[(t * nq + h) * 128] : &kref[(t * nkv + h - nq) * 128];
      const float* gpu = h < nq ? q.as<float>() + (t * nq + h) * 128 : k.as<float>() + (t * nkv + h - nq) * 128;
      float tmp[128];
      ref::rmsnorm(src, h < nq ? qw.as<float>() : kw.as<float>(), 128, 1e-6f, tmp);
      ref::rope_neox(tmp, pos0 + t, invf.data());
      worst = std::max(worst, ref::rel_l2(gpu, tmp, 128));
    }
  }
  ctx.metric("qk_norm_rope rel L2 (pos ~1000)", worst);
  CHECK(worst < 1e-5);

  // Prefill attention against the CPU reference with a causal mask. The
  // 32- and 5-query chunks at long contexts are split into key partitions.
  const uint32_t H = 8, G = 4, T = 4096;
  Buffer K = al.alloc("t", size_t(H) * T * 128 * 2), V = al.alloc("t", size_t(H) * T * 128 * 2);
  Buffer part = al.alloc("t", prefill_part_bytes(ModelDims{1, H * G, H, 128}));
  for (size_t i = 0; i < size_t(H) * T * 128; ++i) {
    K.as<uint16_t>()[i] = ref::to_half_bits(static_cast<float>(rng.gauss()));
    V.as<uint16_t>()[i] = ref::to_half_bits(static_cast<float>(rng.gauss()));
  }
  std::vector<float> kf(size_t(T) * 128), vf(size_t(T) * 128), o(128);
  struct Case { uint32_t n, p0; };
  const bool fast = prefill_fast_layout(dev);
  ctx.metric("cooperative tensor layout matches the fast path (1 = yes)", fast ? 1 : 0);
  for (int mode = 0; mode < 2; ++mode)
  for (const Case c : {Case{77, 100}, Case{512, 1500}, Case{32, 3000}, Case{5, 2000}}) {
    if (mode == 1 && !fast) break;
    force_prefill_layout(mode);
    const uint32_t n = c.n, p0 = c.p0;
    Buffer Q = al.alloc("t", size_t(n) * H * G * 128 * 4), O = al.alloc("t", size_t(n) * H * G * 128 * 4);
    for (size_t i = 0; i < size_t(n) * H * G * 128; ++i) Q.as<float>()[i] = static_cast<float>(rng.gauss() * 2 / std::sqrt(128.0));
    {
      Cmd cmd(dev);
      encode_fp16_prefill(dev, cmd, {Q.get(), K.get(), 0, V.get(), 0, O.get(), part.get(), n, p0, T, H, G});
      cmd.run();
    }
    double worst_att = 0;
    for (uint32_t h = 0; h < H; ++h) {
      for (size_t i = 0; i < size_t(p0 + n) * 128; ++i) {
        kf[i] = ref::from_half_bits(K.as<uint16_t>()[size_t(h) * T * 128 + i]);
        vf[i] = ref::from_half_bits(V.as<uint16_t>()[size_t(h) * T * 128 + i]);
      }
      for (uint32_t i = 0; i < n; ++i)
        for (uint32_t g = 0; g < G; ++g) {
          const float* qq = Q.as<float>() + (size_t(i) * H * G + h * G + g) * 128;
          ref::attention(qq, 1, kf.data(), vf.data(), static_cast<int>(p0 + i + 1), 1.0f, o.data());
          worst_att = std::max(worst_att, ref::rel_l2(O.as<float>() + (size_t(i) * H * G + h * G + g) * 128, o.data(), 128));
        }
    }
    const PrefillPlan plan = plan_prefill(n, p0 + n, H, G);
    ctx.metric(std::string(mode ? "fast" : "generic") + " fp16_attn_prefill rel L2 (" + std::to_string(n) +
                   " queries at " + std::to_string(p0) + ", " + std::to_string(plan.n_parts) + " key partitions)",
               worst_att);
    CHECK(worst_att < 3e-3);
    al.free(Q);
    al.free(O);
  }
  force_prefill_layout(-1);
  al.free(K);
  al.free(V);
  al.free(part);
}

TEST(model, forward_matches_cpu) {
  const std::string path = test::model_path();
  if (path.empty()) { ctx.fail(__FILE__, __LINE__, "no model"); return; }
  Device dev;
  Allocator al(dev);
  GgufFile f(path);
  Qwen3 model(dev, al, f, 64);
  Tokenizer tok(f);
  ctx.note("config: " + model.cfg().describe());
  const std::vector<int32_t> ids = tok.encode("The capital of France is");
  const uint32_t V = model.cfg().n_vocab;
  Fp16Cache c1(dev, al, model.cfg().dims(), 64), c2(dev, al, model.cfg().dims(), 64);
  model.forward(c1, ids.data(), static_cast<uint32_t>(ids.size()), 1);
  const std::vector<float> prefill(model.logits(), model.logits() + V);
  for (size_t i = 0; i < ids.size(); ++i) model.forward(c2, &ids[i], 1, 1);
  const std::vector<float> decode(model.logits(), model.logits() + V);
  ref::Qwen3Ref cpu(f);
  const std::vector<float> want = cpu.forward(ids);
  const double e_pre = ref::rel_l2(prefill.data(), want.data(), V), e_dec = ref::rel_l2(decode.data(), want.data(), V);
  const int32_t a_pre = Sampler::argmax(prefill.data(), V), a_dec = Sampler::argmax(decode.data(), V), a_cpu = Sampler::argmax(want.data(), V);
  ctx.metric("logits rel L2, GPU prefill (GEMM path) vs CPU", e_pre);
  ctx.metric("logits rel L2, GPU decode (matvec path) vs CPU", e_dec);
  ctx.note("argmax: prefill '" + tok.piece(a_pre) + "', decode '" + tok.piece(a_dec) + "', cpu '" + tok.piece(a_cpu) + "'");
  CHECK(e_pre < 2e-2);
  CHECK(e_dec < 2e-2);
  CHECK(a_pre == a_cpu && a_dec == a_cpu);
}
