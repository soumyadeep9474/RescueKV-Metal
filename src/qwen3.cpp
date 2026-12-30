#include "qwen3.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "../shaders/common.h"
#include "error.h"
#include "key_balance.h"
#include "parse_num.h"
#include "rope_mean.h"

namespace rkv {

namespace {

uint64_t max_view(const Device& dev) {
  if (const char* e = std::getenv("RESCUEKV_MAX_BUFFER")) return parse_int<uint64_t>(e, "RESCUEKV_MAX_BUFFER", 1, UINT64_MAX);
  return dev.max_buffer_length();
}

}  // namespace

// A tensor whose type and shape read_qwen3_config has checked.
Weight Qwen3::weight(const std::string& name) const {
  const GgufTensor& t = f_.need(name);
  Weight w;
  w.ref = weights_.ref(t);
  w.type = t.type;
  w.n_in = static_cast<uint32_t>(t.ne[0]);
  w.n_out = static_cast<uint32_t>(t.rows());
  w.row_bytes = static_cast<uint32_t>(t.row_bytes());
  return w;
}

Qwen3::Qwen3(Device& dev, Allocator& al, const GgufFile& f, uint32_t max_chunk)
    : dev_(dev), al_(al), f_(f), cfg_(read_qwen3_config(f)), weights_(al, f, max_view(dev)), max_chunk_(max_chunk) {
  tok_embd_ = weight("token_embd.weight");
  out_norm_ = weight("output_norm.weight");
  out_ = cfg_.tied_output ? tok_embd_ : weight("output.weight");
  for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    Layer L;
    L.attn_norm = weight(b + "attn_norm.weight");
    L.wq = weight(b + "attn_q.weight");
    L.wk = weight(b + "attn_k.weight");
    L.wv = weight(b + "attn_v.weight");
    L.wo = weight(b + "attn_output.weight");
    L.q_norm = weight(b + "attn_q_norm.weight");
    L.k_norm = weight(b + "attn_k_norm.weight");
    L.ffn_norm = weight(b + "ffn_norm.weight");
    L.wg = weight(b + "ffn_gate.weight");
    L.wu = weight(b + "ffn_up.weight");
    L.wd = weight(b + "ffn_down.weight");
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
  ffn_ = al_.alloc("activations", 2 * C * cfg_.n_ff * 4);
  h_scale_ = al_.alloc("activations", C * 4);
  half_in_ = al_.alloc("activations", C * std::max({E, QD, size_t(cfg_.n_ff)}) * 2);
  inv_freq_ = al_.alloc("activations", 64 * 4);
  std::memcpy(inv_freq_.data(), rope_frequencies(cfg_.rope_base).data(), 64 * 4);
  ensure_logits(1);
}

KeyFacts Qwen3::key_facts(const QuantProfile& p) const {
  KeyFacts k;
  k.inv_freq = rope_frequencies(cfg_.rope_base);
  if (!p.balanced) return k;
  if (key_balance_.empty()) key_balance_ = key_balance(f_, cfg_);
  k.balance = key_balance_;
  return k;
}

void Qwen3::ensure_logits(uint32_t rows) {
  if (rows <= logits_cap_rows_) return;
  logits_cap_rows_ = 0;
  al_.free(logits_);  // first, so that both never exist at once
  logits_ = al_.alloc("activations", size_t(rows) * cfg_.n_vocab * 4);
  logits_cap_rows_ = rows;
}

bool uses_gemm(const Weight& w, uint32_t n_tok) { return n_tok != 1 || (w.type != GGML_Q4_K && w.type != GGML_Q6_K); }

void encode_to_half(Device& dev, Cmd& cmd, const MatmulInput& in, uint32_t n_tok, uint32_t n_in) {
  cmd.set(dev.pipeline("to_half", FnConsts().b(RKV_FC_XSCALE, in.scale != nullptr)));
  cmd.buf(0, in.x, in.x_off);
  cmd.buf(1, in.h);
  cmd.arg(2, n_in);
  if (in.scale) cmd.buf(3, in.scale);
  cmd.dispatch(n_tok, 1, 1, 256);
}

void encode_matmul(Device& dev, Cmd& cmd, const Weight& w, const MatmulInput& in, const MTL::Buffer* y, size_t y_off,
                   uint32_t y_stride, uint32_t n_tok, bool accumulate) {
  if (!uses_gemm(w, n_tok)) {
    const MatvecArgs a{w.n_in, w.n_out, w.row_bytes, accumulate ? 1u : 0u};
    cmd.set(dev.pipeline(w.type == GGML_Q4_K ? "matvec_q4k" : "matvec_q6k"));
    cmd.buf(0, w.ref.buf, w.ref.off);
    cmd.buf(1, in.x, in.x_off);
    cmd.buf(2, y, y_off);
    cmd.arg(3, a);
    cmd.dispatch(w.n_out, 1, 1, 32);
    return;
  }
  if (w.n_out % 32 != 0 || w.n_in % 64 != 0) fatal("matrix shape not supported by the GEMM kernel");
  const GemmArgs a{w.n_in, w.n_out, n_tok, w.row_bytes, y_stride, accumulate ? 1u : 0u};
  // The fastest shapes measured: tokens per simdgroup, simdgroups, k-step.
  const uint32_t bn = n_tok >= 128 ? 64 : 32, sg = n_tok > 64 ? 4 : 2;
  uint32_t bk = bn == 64 ? 256 : 128;
  while (w.n_in % bk != 0) bk /= 2;
  cmd.set(dev.pipeline("gemm_tensor_" + std::to_string(bn) + "_" + std::to_string(bk),
                       FnConsts().u(RKV_FC_WTYPE, w.type).b(RKV_FC_XSCALE, in.scale != nullptr)));
  cmd.buf(0, w.ref.buf, w.ref.off);
  cmd.buf(1, in.h);
  cmd.buf(2, y, y_off);
  cmd.arg(3, a);
  if (in.scale) cmd.buf(4, in.scale);
  cmd.tgmem(0, 32 * bk * sizeof(uint16_t));
  cmd.dispatch(w.n_out / 32, (n_tok + bn * sg - 1) / (bn * sg), 1, 32 * sg);
}

void Qwen3::encode_products(Cmd& cmd, const Buffer& x, std::initializer_list<Product> products, uint32_t n_tok,
                            bool accumulate, const MTL::Buffer* scale) {
  const MatmulInput in{x.get(), 0, half_in_.get(), scale};
  for (const Product& p : products)
    if (uses_gemm(p.w, n_tok)) {
      encode_to_half(dev_, cmd, in, n_tok, p.w.n_in);
      break;
    }
  bool first = true;
  for (const Product& p : products) {
    if (!first) cmd.overlap();  // one input, separate outputs
    encode_matmul(dev_, cmd, p.w, in, p.y.get(), p.y_off, p.w.n_out, n_tok, accumulate);
    first = false;
  }
}

void encode_swiglu(Device& dev, Cmd& cmd, const MTL::Buffer* g, const MTL::Buffer* u, size_t u_off,
                   const MTL::Buffer* scale, uint32_t n_tok, uint32_t n) {
  cmd.set(dev.pipeline("swiglu"));
  cmd.buf(0, g);
  cmd.buf(1, u, u_off);
  cmd.buf(2, g);
  cmd.buf(3, scale);
  cmd.arg(4, n);
  cmd.tgmem(0, 32 * sizeof(float));
  cmd.dispatch(n_tok, 1, 1, 256);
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

  const uint32_t E = cfg_.n_embd, F = cfg_.n_ff;
  const size_t up = size_t(max_chunk_) * F * 4;  // of the up projection in ffn_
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

  for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
    const Layer& L = layers_[l];
    encode_norm(*cmd, L.attn_norm, x_.get(), 0, xn_.get(), 0, n, E);
    encode_products(*cmd, xn_, {{L.wq, q_}, {L.wk, k_}, {L.wv, v_}}, n, false);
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

    cache.encode_layer(*cmd, l, pos, n,
                       LayerIO{q_.get(), k_.get(), v_.get(), q_att_.get(), attn_.get(), ffn_.get(), ffn_.size()});
    if (cache.wants_sync(l)) {
      flush();
      cache.on_sync(l);
      cache.encode_resume(*cmd, l);
    }

    encode_products(*cmd, attn_, {{L.wo, x_}}, n, true);
    encode_norm(*cmd, L.ffn_norm, x_.get(), 0, xn_.get(), 0, n, E);
    encode_products(*cmd, xn_, {{L.wg, ffn_}, {L.wu, ffn_, up}}, n, false);
    encode_swiglu(dev_, *cmd, ffn_.get(), ffn_.get(), up, h_scale_.get(), n, F);
    encode_products(*cmd, ffn_, {{L.wd, x_}}, n, true, h_scale_.get());
  }
  if (logits_rows > 0) {
    const uint32_t first = n - logits_rows;
    encode_norm(*cmd, out_norm_, x_.get(), size_t(first) * E * 4, xn_.get(), 0, logits_rows, E);
    encode_products(*cmd, xn_, {{out_, logits_}}, logits_rows, false);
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
