// Phase 3: GGUF loader, model kernels against the CPU reference, and the
// GPU forward pass against the CPU forward pass.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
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
#include "../src/weights.h"
#include "gguf_writer.h"
#include "ollama.h"
#include "runner.h"
#include "scratch.h"
#include "util.h"

using namespace rkv;
using rkv::test::Rng;
using rkv::test::TempModel;

namespace {

const GgufTensor* first_of_type(const GgufFile& f, uint32_t type) {
  for (const auto& t : f.tensors())
    if (t.type == type && t.name.rfind("blk.", 0) == 0 && t.ne.size() == 2) return &t;
  return nullptr;
}

// GPU prefill, in one chunk and in two, and GPU decode against the CPU
// reference: the worst relative L2 error of the last logits.
double worst_logits_error(Device& dev, const GgufFile& f, const std::vector<int32_t>& ids) {
  Allocator al(dev);
  Qwen3 model(dev, al, f, 512);
  ref::Qwen3Ref cpu(f);
  const std::vector<float> want = cpu.forward(ids);
  const uint32_t n = static_cast<uint32_t>(ids.size());
  Fp16Cache cache(dev, al, model.cfg().dims(), 1024);
  double worst = 0;
  auto check = [&] {
    const double e = ref::rel_l2(model.logits(), want.data(), want.size());
    worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
  };
  model.forward(cache, ids.data(), n, 1);
  check();
  cache.reset();
  model.forward(cache, ids.data(), n / 3, 0);
  model.forward(cache, ids.data() + n / 3, n - n / 3, 1);
  check();
  cache.reset();
  for (uint32_t i = 0; i < n; ++i) model.forward(cache, &ids[i], 1, 1);
  check();
  return worst;
}

}  // namespace

TEST(model, every_matrix_type_matches_cpu) {
  // Two-layer models with random weights: each type a GGUF may use for its
  // matrices and its embedding, tied and separate outputs, head groups of 1,
  // 2, 4, 5 (Qwen3-14B) and 8, and widths that need a narrower tile (192, 384).
  struct Case {
    uint32_t matrix, embedding, heads, kv;
    bool tied;
    uint32_t embd = 256;
  };
  const Case cases[] = {{GGML_F32, GGML_F32, 2, 1, true},   {GGML_F16, GGML_F16, 4, 1, true},   {GGML_Q4_K, GGML_Q4_K, 2, 1, true},
                        {GGML_Q6_K, GGML_Q6_K, 4, 2, false}, {GGML_Q4_K, GGML_Q6_K, 4, 4, true}, {GGML_F16, GGML_Q4_K, 8, 1, false},
                        {GGML_F16, GGML_F32, 1, 1, true, 384}, {GGML_F32, GGML_F16, 1, 1, false, 192},
                        {GGML_F32, GGML_F32, 10, 2, false}};
  Device dev;
  Rng rng(13);
  std::vector<int32_t> ids(150);
  for (int32_t& id : ids) id = static_cast<int32_t>(rng.u32() % 320);
  for (const Case& c : cases) {
    test::TinyModel m;
    m.matrix = c.matrix;
    m.embedding = c.embedding;
    m.heads = c.heads;
    m.kv = c.kv;
    m.tied = c.tied;
    m.embd = c.embd;
    const TempModel file(test::tiny_qwen3(m).build());
    const GgufFile f(file.path);
    const double e = worst_logits_error(dev, f, ids);
    ctx.metric(std::string(ggml_type_name(c.matrix)) + " matrices, " + ggml_type_name(c.embedding) + " embedding, " + std::to_string(c.heads) +
                   "/" + std::to_string(c.kv) + " heads, width " + std::to_string(c.embd) + (c.tied ? "" : ", separate output") + ": worst rel L2",
               e);
    CHECK(e < 5e-3);
  }
}

TEST(model, weights_aligned_to_8_bytes) {
  // A file may set its alignment to 8, and then a tensor may start 8 bytes
  // past a multiple of 16. The kernels load weights in larger pieces.
  Device dev;
  Rng rng(15);
  std::vector<int32_t> ids(150);
  for (int32_t& id : ids) id = static_cast<int32_t>(rng.u32() % 320);
  for (uint32_t type : {uint32_t(GGML_Q4_K), uint32_t(GGML_Q6_K), uint32_t(GGML_F16), uint32_t(GGML_F32)}) {
    test::TinyModel m;
    m.matrix = m.embedding = type;
    m.align = 8;
    bool shifted = false;
    for (int longer = 0; longer < 2 && !shifted; ++longer, m.name += "8 bytes.") {
      const TempModel file(test::tiny_qwen3(m).build());
      const GgufFile f(file.path);
      const auto at = reinterpret_cast<uintptr_t>(f.data(f.need("blk.0.attn_q.weight")));
      shifted = at % 16 == 8;
      if (!shifted) continue;
      const double e = worst_logits_error(dev, f, ids);
      ctx.metric(std::string(ggml_type_name(type)) + " at 8 bytes past a multiple of 16: worst rel L2", e);
      CHECK(e < 5e-3);
    }
    CHECK(shifted);
  }
}

TEST(model, activations_beyond_fp16) {
  // The matrix units read activations as FP16, which ends at 65,504. A token
  // may exceed that in the MLP: Qwen3-8B reaches 103,221 in layer 2 when a
  // text starts with "import". Here larger gate and up matrices make it
  // happen at a few tokens, at most tokens and at all of them.
  Device dev;
  Rng rng(14);
  std::vector<int32_t> ids(150);
  for (int32_t& id : ids) id = static_cast<int32_t>(rng.u32() % 320);
  for (uint32_t type : {uint32_t(GGML_F32), uint32_t(GGML_F16)}) {
    for (float factor : {100.0f, 400.0f, 2000.0f}) {
      test::TinyModel m;
      m.matrix = type;
      test::GgufWriter w = test::tiny_qwen3(m);
      for (auto& t : w.tensors) {
        if (t.name.find("ffn_gate") == std::string::npos && t.name.find("ffn_up") == std::string::npos) continue;
        for (size_t i = 0; i < t.data.size(); i += type == GGML_F32 ? 4 : 2) {
          if (type == GGML_F32) {
            float x;
            std::memcpy(&x, &t.data[i], 4);
            x *= factor;
            std::memcpy(&t.data[i], &x, 4);
          } else {
            uint16_t h;
            std::memcpy(&h, &t.data[i], 2);
            h = ref::to_half_bits(ref::from_half_bits(h) * factor);
            std::memcpy(&t.data[i], &h, 2);
          }
        }
      }
      const TempModel file(w.build());
      const GgufFile f(file.path);
      const double e = worst_logits_error(dev, f, ids);
      ctx.metric(std::string(ggml_type_name(type)) + ", MLP activations x " + std::to_string(int(factor * factor)) + ": worst rel L2", e);
      CHECK(e < 5e-3);
    }
  }
}

TEST(model, gguf_load) {
  const std::string path = test::model_path();
  CHECK_MSG(!path.empty(), "no model: set RESCUEKV_GGUF or RESCUEKV_TAG");
  if (path.empty()) return;
  GgufFile f(path);
  ctx.note("model file: " + path.substr(path.find_last_of('/') + 1));
  ctx.note("architecture: " + f.str("general.architecture") + ", name: " + (f.has("general.name") ? f.str("general.name") : "?"));
  std::map<std::string, int> types;
  for (const auto& t : f.tensors()) types[ggml_type_name(t.type)]++;
  for (const auto& [k, v] : types) ctx.metric("tensors of type " + k, v);
  CHECK(f.str("general.architecture") == "qwen3");
  Device dev;
  Allocator al(dev);
  const WeightBuffers views(al, f, 1ull << 30);  // force several overlapping views
  ctx.metric("no-copy buffers with a 1 GiB limit", static_cast<double>(views.count()));
  CHECK(views.count() >= 2);
  long bad = 0;
  for (const auto& t : f.tensors()) {
    const WeightBuffers::Ref r = views.ref(t);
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
  const WeightBuffers views(al, f, dev.max_buffer_length());
  Rng rng(11);
  std::vector<const GgufTensor*> mats = {first_of_type(f, GGML_Q4_K), first_of_type(f, GGML_Q6_K)};
  for (const GgufTensor* t : mats) {
    CHECK(t != nullptr);
    if (!t) continue;
    const uint32_t n_in = static_cast<uint32_t>(t->ne[0]), n_out = static_cast<uint32_t>(t->rows());
    const Weight w{views.ref(*t), t->type, n_in, n_out, static_cast<uint32_t>(t->row_bytes())};
    // n = 1 is the matrix-vector kernel. 5, 32 and 77 use 32 tokens per
    // simdgroup, the others 64; with 77, 128 and 200 some simdgroups have few
    // tokens or none. The accumulating runs add onto Y = 1. Metal's shader
    // validation does not see stores through tensors, so guard values stand
    // before, between and after the rows: 256 rows, a whole threadgroup, at
    // both ends, and 32 columns.
    const uint32_t stride = n_out + 32, pad = 256, guard = 0x7fc0beefu;  // a NaN
    for (uint32_t ntok : {1u, 5u, 32u, 77u, 128u, 200u, 512u}) {
      const size_t words = size_t(ntok + 2 * pad) * stride, y_off = size_t(pad) * stride;
      Buffer X = al.alloc("test", size_t(ntok) * n_in * 4), H = al.alloc("test", size_t(ntok) * n_in * 2);
      Buffer Y = al.alloc("test", words * 4);
      const MatmulInput in{X.get(), 0, H.get()};
      auto inside = [&](size_t i) { return i >= y_off && i < y_off + size_t(ntok) * stride && i % stride < n_out; };
      for (size_t i = 0; i < size_t(ntok) * n_in; ++i) X.as<float>()[i] = static_cast<float>(rng.gauss());
      // Rows checked against the CPU: at most 40, from the first to the last.
      std::vector<uint32_t> rows(std::min(ntok, 40u));
      for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<uint32_t>(i * (ntok - 1) / std::max<size_t>(rows.size() - 1, 1));
      std::vector<float> ref(rows.size() * n_out);
      for (size_t i = 0; i < rows.size(); ++i) ref::matvec(f, *t, X.as<float>() + size_t(rows[i]) * n_in, ref.data() + i * n_out);
      for (int acc = 0; acc < 2; ++acc) {
        for (size_t i = 0; i < words; ++i) {
          if (acc && inside(i)) Y.as<float>()[i] = 1.0f;
          else Y.as<uint32_t>()[i] = guard;
        }
        Cmd cmd(dev);
        CHECK(uses_gemm(w, ntok) == (ntok != 1));
        if (uses_gemm(w, ntok)) encode_to_half(dev, cmd, in, ntok, n_in);
        encode_matmul(dev, cmd, w, in, Y.get(), y_off * 4, stride, ntok, acc == 1);
        cmd.run();
        size_t outside = 0;
        for (size_t i = 0; i < words; ++i) outside += !inside(i) && Y.as<uint32_t>()[i] != guard;
        CHECK_MSG(outside == 0, "%zu words written outside the output rows", outside);
        double worst = 0;
        std::vector<float> got(n_out);
        for (size_t r = 0; r < rows.size(); ++r) {
          for (uint32_t i = 0; i < n_out; ++i) got[i] = Y.as<float>()[y_off + size_t(rows[r]) * stride + i] - (acc ? 1.0f : 0.0f);
          worst = std::max(worst, ref::rel_l2(got.data(), ref.data() + r * n_out, n_out));
        }
        const bool mv = ntok == 1;
        ctx.metric(std::string(ggml_type_name(t->type)) + " " + t->name + (mv ? " matvec" : " gemm n=" + std::to_string(ntok)) +
                       (acc ? " +=" : ""),
                   worst);
        CHECK(worst < (mv ? 1e-4 : 3e-3));
      }
      al.free(X);
      al.free(H);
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
    force_tensor_layout(mode);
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
    const PrefillPlan plan = plan_prefill(n, p0 + n, H, G, RKV_PF_SG, part.size());
    ctx.metric(std::string(mode ? "fast" : "generic") + " fp16_attn_prefill rel L2 (" + std::to_string(n) +
                   " queries at " + std::to_string(p0) + ", " + std::to_string(plan.n_parts) + " key partitions)",
               worst_att);
    CHECK(worst_att < 3e-3);
    al.free(Q);
    al.free(O);
  }
  force_tensor_layout(-1);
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
  const std::vector<int32_t> ids = tok.encode("The capital of France is", Specials::None);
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
