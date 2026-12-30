#include "qwen3_config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "error.h"
#include "gguf.h"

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

uint64_t Qwen3Config::activation_bytes(uint32_t max_chunk) const {
  const uint64_t C = max_chunk, QD = uint64_t(n_head) * RKV_D, KD = uint64_t(n_kv) * RKV_D;
  const uint64_t widest_input = std::max({uint64_t(n_embd), QD, uint64_t(n_ff)});
  return 4 * (2 * C + 2 * C * n_embd + 3 * C * QD + 2 * C * KD + 2 * C * n_ff + 64 + n_vocab) + 2 * C * widest_input;
}

namespace {

std::string shape_of(const std::vector<uint64_t>& ne) {
  std::string s = "[";
  for (size_t i = 0; i < ne.size(); ++i) s += (i ? ", " : "") + std::to_string(ne[i]);
  return s + "]";
}

uint32_t in_range(const GgufFile& f, const std::string& key, uint32_t lo, uint32_t hi) {
  const uint32_t v = f.u32(key);
  if (v < lo || v > hi)
    fatal("GGUF key " + key + " is " + std::to_string(v) + " (" + std::to_string(lo) + " to " + std::to_string(hi) + " expected)");
  return v;
}

// The matrix kernels work in tiles of 32 rows and at least 64 columns.
uint32_t tiled(const std::string& what, uint32_t v) {
  if (v % 64 != 0) fatal(what + " is " + std::to_string(v) + "; the matrix kernels need a multiple of 64");
  return v;
}

struct Checker {
  const GgufFile& f;
  size_t used = 0;
  void matrix(const std::string& name, uint64_t n_in, uint64_t n_out) {
    check(name, {n_in, n_out});
  }
  void norm(const std::string& name, uint64_t n) {
    check(name, {n});
    if (f.need(name).type != GGML_F32) fatal("norm weight " + name + " must be F32");
  }
  void check(const std::string& name, const std::vector<uint64_t>& want) {
    const GgufTensor& t = f.need(name);
    if (t.ne != want) fatal("tensor " + name + " has shape " + shape_of(t.ne) + "; the metadata implies " + shape_of(want));
    ++used;
  }
};

}  // namespace

Qwen3Config read_qwen3_config(const GgufFile& f) {
  const std::string arch = f.str("general.architecture");
  if (arch != "qwen3") fatal("general.architecture is '" + arch + "'; this engine runs qwen3");
  Qwen3Config c;
  c.n_layer = in_range(f, "qwen3.block_count", 1, 1024);
  c.n_embd = tiled("qwen3.embedding_length", in_range(f, "qwen3.embedding_length", 64, 1u << 17));
  c.n_head = in_range(f, "qwen3.attention.head_count", 1, 1024);
  c.n_kv = in_range(f, "qwen3.attention.head_count_kv", 1, 1024);
  c.head_dim = f.u32("qwen3.attention.key_length");
  const uint32_t vdim = f.has("qwen3.attention.value_length") ? f.u32("qwen3.attention.value_length") : c.head_dim;
  c.n_ff = tiled("qwen3.feed_forward_length", in_range(f, "qwen3.feed_forward_length", 64, 1u << 19));
  c.ctx_train = in_range(f, "qwen3.context_length", 1, UINT32_MAX);
  c.rope_base = static_cast<float>(f.f64("qwen3.rope.freq_base"));
  c.eps = static_cast<float>(f.f64("qwen3.attention.layer_norm_rms_epsilon"));
  if (!std::isfinite(c.rope_base) || c.rope_base <= 0) fatal("qwen3.rope.freq_base is not a positive number");
  if (!std::isfinite(c.eps) || c.eps < 0) fatal("qwen3.attention.layer_norm_rms_epsilon is not a number >= 0");
  if (c.head_dim != RKV_D || vdim != RKV_D)
    fatal("head dimension is " + std::to_string(c.head_dim) + " (Values " + std::to_string(vdim) + "); this engine needs 128");
  if (c.n_head % c.n_kv != 0 || c.n_head / c.n_kv > 8)
    fatal(std::to_string(c.n_head) + " query heads over " + std::to_string(c.n_kv) +
          " KV heads are not supported: 1 to 8 query heads per KV head are");
  if (f.has("qwen3.rope.scaling.type") && f.str("qwen3.rope.scaling.type") != "none")
    fatal("RoPE scaling '" + f.str("qwen3.rope.scaling.type") + "' is not implemented");

  const GgufTensor& emb = f.need("token_embd.weight");
  if (emb.ne.size() != 2 || emb.ne[1] > (1u << 24)) fatal("tensor token_embd.weight has shape " + shape_of(emb.ne));
  c.n_vocab = tiled("the vocabulary size", static_cast<uint32_t>(emb.ne[1]));
  c.tied_output = f.find("output.weight") == nullptr;

  const uint64_t E = c.n_embd, QD = uint64_t(c.n_head) * RKV_D, KD = uint64_t(c.n_kv) * RKV_D;
  Checker k{f};
  k.matrix("token_embd.weight", E, c.n_vocab);
  if (!c.tied_output) k.matrix("output.weight", E, c.n_vocab);
  k.norm("output_norm.weight", E);
  for (uint32_t l = 0; l < c.n_layer; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    k.norm(b + "attn_norm.weight", E);
    k.matrix(b + "attn_q.weight", E, QD);
    k.matrix(b + "attn_k.weight", E, KD);
    k.matrix(b + "attn_v.weight", E, KD);
    k.matrix(b + "attn_output.weight", QD, E);
    k.norm(b + "attn_q_norm.weight", RKV_D);
    k.norm(b + "attn_k_norm.weight", RKV_D);
    k.norm(b + "ffn_norm.weight", E);
    k.matrix(b + "ffn_gate.weight", E, c.n_ff);
    k.matrix(b + "ffn_up.weight", E, c.n_ff);
    k.matrix(b + "ffn_down.weight", c.n_ff, E);
  }
  // A tensor the engine would ignore (a bias, RoPE factors) means another model.
  if (k.used != f.tensors().size())
    fatal(f.path() + " holds " + std::to_string(f.tensors().size()) + " tensors; a Qwen3 model of " +
          std::to_string(c.n_layer) + " layers has " + std::to_string(k.used));
  return c;
}

}  // namespace rkv
