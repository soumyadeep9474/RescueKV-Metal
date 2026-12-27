#include "qwen3.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "../shaders/common.h"

namespace rkv {

std::string Qwen3Config::describe() const {
  char b[320];
  std::snprintf(b, sizeof b,
                "layers %u, embd %u, heads %u, kv heads %u, head dim %u, ffn %u, vocab %u, trained ctx %u, "
                "rope base %.0f, eps %.0e, %s output",
                n_layer, n_embd, n_head, n_kv, head_dim, n_ff, n_vocab, ctx_train, double(rope_base), double(eps),
                tied_output ? "tied" : "separate");
  return b;
}

Weight Qwen3::weight(const std::string& name, bool matrix) {
  const GgufTensor& t = f_.need(name);
  Weight w;
  w.ref = f_.ref(t);
  w.type = t.type;
  w.n_in = static_cast<uint32_t>(t.ne[0]);
  w.n_out = static_cast<uint32_t>(t.rows());
  w.row_bytes = static_cast<uint32_t>(t.row_bytes());
  if (matrix && t.type != GGML_Q4_K && t.type != GGML_Q6_K && t.type != GGML_F32)
    fatal("matrix " + name + " has type " + ggml_type_name(t.type) + "; supported: Q4_K, Q6_K, F32");
  if (!matrix && t.type != GGML_F32) fatal("norm weight " + name + " must be F32");
  return w;
}

Qwen3::Qwen3(Device& dev, Allocator& al, GgufFile& f, uint32_t max_chunk)
    : dev_(dev), al_(al), f_(f), max_chunk_(max_chunk) {
  const std::string arch = f.str("general.architecture");
  if (arch != "qwen3") fatal("general.architecture is '" + arch + "'; this engine runs qwen3");
  if (f.buffer_count() == 0) {
    uint64_t maxbuf = dev.max_buffer_length();
    if (const char* e = std::getenv("RESCUEKV_MAX_BUFFER")) maxbuf = std::strtoull(e, nullptr, 10);
    f.bind(al, maxbuf);
  }
  cfg_.n_layer = static_cast<uint32_t>(f.u64("qwen3.block_count"));
  cfg_.n_embd = static_cast<uint32_t>(f.u64("qwen3.embedding_length"));
  cfg_.n_head = static_cast<uint32_t>(f.u64("qwen3.attention.head_count"));
  cfg_.n_kv = static_cast<uint32_t>(f.u64("qwen3.attention.head_count_kv"));
  cfg_.head_dim = static_cast<uint32_t>(f.u64("qwen3.attention.key_length"));
  const uint32_t vdim = f.has("qwen3.attention.value_length") ? static_cast<uint32_t>(f.u64("qwen3.attention.value_length")) : cfg_.head_dim;
  cfg_.n_ff = static_cast<uint32_t>(f.u64("qwen3.feed_forward_length"));
  cfg_.ctx_train = static_cast<uint32_t>(f.u64("qwen3.context_length"));
  cfg_.rope_base = static_cast<float>(f.f64("qwen3.rope.freq_base"));
  cfg_.eps = static_cast<float>(f.f64("qwen3.attention.layer_norm_rms_epsilon"));
  if (cfg_.head_dim != RKV_D || vdim != RKV_D) fatal("head dimension must be 128");
  if (cfg_.n_head % cfg_.n_kv != 0 || cfg_.n_head / cfg_.n_kv > 8) fatal("unsupported head grouping");
  if (f.has("qwen3.rope.scaling.type") && f.str("qwen3.rope.scaling.type") != "none")
    fatal("RoPE scaling '" + f.str("qwen3.rope.scaling.type") + "' is not implemented");

  tok_embd_ = weight("token_embd.weight", true);
  cfg_.n_vocab = tok_embd_.n_out;
  out_norm_ = weight("output_norm.weight", false);
  if (f.find("output.weight")) {
    out_ = weight("output.weight", true);
  } else {
    out_ = tok_embd_;
    cfg_.tied_output = true;
  }
  for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    Layer L;
    L.attn_norm = weight(b + "attn_norm.weight", false);
    L.wq = weight(b + "attn_q.weight", true);
    L.wk = weight(b + "attn_k.weight", true);
    L.wv = weight(b + "attn_v.weight", true);
    L.wo = weight(b + "attn_output.weight", true);
    L.q_norm = weight(b + "attn_q_norm.weight", false);
    L.k_norm = weight(b + "attn_k_norm.weight", false);
    L.ffn_norm = weight(b + "ffn_norm.weight", false);
    L.wg = weight(b + "ffn_gate.weight", true);
    L.wu = weight(b + "ffn_up.weight", true);
    L.wd = weight(b + "ffn_down.weight", true);
    layers_.push_back(L);
  }

  const size_t C = max_chunk_, E = cfg_.n_embd, QD = size_t(cfg_.n_head) * RKV_D, KD = size_t(cfg_.n_kv) * RKV_D;
  tokens_ = al_.alloc("activations", C * sizeof(int32_t));
  x_ = al_.alloc("activations", C * E * 4);
  xn_ = al_.alloc("activations", C * E * 4);
  q_ = al_.alloc("activations", C * QD * 4);
  q_att_ = al_.alloc("activations", C * QD * 4);
  attn_ = al_.alloc("activations", C * QD * 4);
  k_ = al_.alloc("activations", C * KD * 4);
  v_ = al_.alloc("activations", C * KD * 4);
  g_ = al_.alloc("activations", C * cfg_.n_ff * 4);
  u_ = al_.alloc("activations", C * cfg_.n_ff * 4);
  inv_freq_ = al_.alloc("activations", 64 * 4);
  float* inv = inv_freq_.as<float>();
  for (int i = 0; i < 64; ++i) inv[i] = static_cast<float>(1.0 / std::pow(double(cfg_.rope_base), (2.0 * i) / 128.0));
  ensure_logits(1);
}

Qwen3::~Qwen3() {
  for (Buffer* b : {&tokens_, &x_, &xn_, &q_, &q_att_, &attn_, &k_, &v_, &g_, &u_, &inv_freq_, &logits_}) al_.free(*b);
}

void Qwen3::ensure_logits(uint32_t rows) {
  if (rows <= logits_cap_rows_) return;
  al_.free(logits_);
  logits_ = al_.alloc("activations", size_t(rows) * cfg_.n_vocab * 4);
  logits_cap_rows_ = rows;
}

void encode_matmul(Device& dev, Cmd& cmd, const Weight& w, const MTL::Buffer* x, size_t x_off, uint32_t x_stride,
                   const MTL::Buffer* y, size_t y_off, uint32_t y_stride, uint32_t n_tok, bool accumulate) {
  if (n_tok == 1 && (w.type == GGML_Q4_K || w.type == GGML_Q6_K)) {
    const MatvecArgs a{w.n_in, w.n_out, w.row_bytes, accumulate ? 1u : 0u};
    cmd.set(dev.pipeline(w.type == GGML_Q4_K ? "matvec_q4k" : "matvec_q6k"));
    cmd.buf(0, w.ref.buf, w.ref.off);
    cmd.buf(1, x, x_off);
    cmd.buf(2, y, y_off);
    cmd.arg(3, a);
    cmd.dispatch((w.n_out + 3) / 4, 1, 1, 64);
    return;
  }
  if (w.n_out % 64 != 0 || w.n_in % 64 != 0) fatal("matrix shape not supported by the GEMM kernel");
  const GemmArgs a{w.n_in, w.n_out, n_tok, w.row_bytes, x_stride, y_stride, accumulate ? 1u : 0u, 0};
  // 64-token tiles once there are enough tokens to fill them.
  const uint32_t bn = n_tok >= 128 ? 64 : 32;
  cmd.set(dev.pipeline(bn == 64 ? "gemm_tensor_64" : "gemm_tensor_32", FnConsts().u(RKV_FC_WTYPE, w.type)));
  cmd.buf(0, w.ref.buf, w.ref.off);
  cmd.buf(1, x, x_off);
  cmd.buf(2, y, y_off);
  cmd.arg(3, a);
  cmd.tgmem(0, (64 + bn) * 72 * sizeof(uint16_t));
  cmd.dispatch(w.n_out / 64, (n_tok + bn - 1) / bn, 1, 128);
}

void Qwen3::encode_norm(Cmd& cmd, const Weight& w, const MTL::Buffer* x, size_t x_off, const MTL::Buffer* y,
                        size_t y_off, uint32_t rows, uint32_t n) {
  const NormArgs a{n, cfg_.eps, n, n};
  cmd.set(dev_.pipeline("rmsnorm"));
  cmd.buf(0, x, x_off);
  cmd.buf(1, w.ref.buf, w.ref.off);
  cmd.buf(2, y, y_off);
  cmd.arg(3, a);
  cmd.tgmem(0, 32 * sizeof(float));
  cmd.dispatch(rows, 1, 1, 256);
}

void Qwen3::forward(KvCache& cache, const int32_t* tokens, uint32_t n, uint32_t logits_rows) {
  if (n == 0 || n > max_chunk_) fatal("forward: chunk of " + std::to_string(n) + " tokens");
  if (logits_rows > n) fatal("forward: more logit rows than tokens");
  const uint32_t pos = cache.length();
  if (pos + n > cache.capacity())
    fatal("context full: " + std::to_string(pos + n) + " tokens, capacity " + std::to_string(cache.capacity()));
  for (uint32_t i = 0; i < n; ++i)
    if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) >= cfg_.n_vocab) fatal("token id out of range");
  std::memcpy(tokens_.data(), tokens, n * sizeof(int32_t));
  ensure_logits(logits_rows);
  gpu_ms_ = 0;
  commands_ = 0;

  const uint32_t E = cfg_.n_embd, F = cfg_.n_ff, QD = cfg_.n_head * RKV_D, KD = cfg_.n_kv * RKV_D;
  cache.begin_forward(pos, n);
  auto cmd = std::make_unique<Cmd>(dev_);
  auto flush = [&] {
    cmd->run();
    gpu_ms_ += cmd->gpu_ms();
    ++commands_;
    cmd.reset();
    cmd = std::make_unique<Cmd>(dev_);
  };

  const EmbedArgs ea{E, tok_embd_.row_bytes, tok_embd_.type, 0};
  cmd->set(dev_.pipeline("embed"));
  cmd->buf(0, tok_embd_.ref.buf, tok_embd_.ref.off);
  cmd->buf(1, tokens_.get());
  cmd->buf(2, x_.get());
  cmd->arg(3, ea);
  cmd->dispatch(n, 1, 1, 256);

  const uint32_t nh = n * F;
  for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
    const Layer& L = layers_[l];
    encode_norm(*cmd, L.attn_norm, x_.get(), 0, xn_.get(), 0, n, E);
    encode_matmul(*cmd, L.wq, xn_.get(), 0, E, q_.get(), 0, QD, n, false);
    encode_matmul(*cmd, L.wk, xn_.get(), 0, E, k_.get(), 0, KD, n, false);
    encode_matmul(*cmd, L.wv, xn_.get(), 0, E, v_.get(), 0, KD, n, false);
    RopeArgs ra{};
    ra.n_q = cfg_.n_head;
    ra.n_kv = cfg_.n_kv;
    ra.pos0 = pos;
    ra.n_tok = n;
    ra.eps = cfg_.eps;
    cmd->set(dev_.pipeline("qk_norm_rope"));
    cmd->buf(0, q_.get());
    cmd->buf(1, k_.get());
    cmd->buf(2, L.q_norm.ref.buf, L.q_norm.ref.off);
    cmd->buf(3, L.k_norm.ref.buf, L.k_norm.ref.off);
    cmd->buf(4, inv_freq_.get());
    cmd->arg(5, ra);
    cmd->dispatch(cfg_.n_head + cfg_.n_kv, n, 1, 32);

    cache.encode_layer(*cmd, l, pos, n, LayerIO{q_.get(), k_.get(), v_.get(), q_att_.get(), attn_.get()});
    if (cache.wants_sync(l)) {
      flush();
      cache.on_sync(l);
      cache.encode_resume(*cmd, l);
    }

    encode_matmul(*cmd, L.wo, attn_.get(), 0, QD, x_.get(), 0, E, n, true);
    encode_norm(*cmd, L.ffn_norm, x_.get(), 0, xn_.get(), 0, n, E);
    encode_matmul(*cmd, L.wg, xn_.get(), 0, E, g_.get(), 0, F, n, false);
    encode_matmul(*cmd, L.wu, xn_.get(), 0, E, u_.get(), 0, F, n, false);
    cmd->set(dev_.pipeline("swiglu"));
    cmd->buf(0, g_.get());
    cmd->buf(1, u_.get());
    cmd->buf(2, g_.get());
    cmd->arg(3, nh);
    cmd->dispatch((nh + 255) / 256, 1, 1, 256);
    encode_matmul(*cmd, L.wd, g_.get(), 0, F, x_.get(), 0, E, n, true);
  }
  if (logits_rows > 0) {
    const uint32_t first = n - logits_rows;
    encode_norm(*cmd, out_norm_, x_.get(), size_t(first) * E * 4, xn_.get(), 0, logits_rows, E);
    encode_matmul(*cmd, out_, xn_.get(), 0, E, logits_.get(), 0, cfg_.n_vocab, logits_rows, false);
  }
  cmd->run();
  gpu_ms_ += cmd->gpu_ms();
  ++commands_;
  cmd.reset();
  cache.end_forward(pos, n);
}

void Qwen3::prefill(KvCache& cache, const std::vector<int32_t>& tokens) {
  double ms = 0;
  int cmds = 0;
  for (size_t i = 0; i < tokens.size(); i += max_chunk_) {
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(max_chunk_, tokens.size() - i));
    const bool last = i + n == tokens.size();
    forward(cache, tokens.data() + i, n, last ? 1 : 0);
    ms += gpu_ms_;
    cmds += commands_;
  }
  gpu_ms_ = ms;
  commands_ = cmds;
}

}  // namespace rkv
