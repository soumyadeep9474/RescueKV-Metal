// GGUF files built in memory for the tests: valid ones, deliberately broken
// ones, and a tiny Qwen3 model with a byte-level vocabulary, so the parser,
// the tokenizer and the matrix kernels are tested without a model file.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "../src/gguf.h"
#include "../src/ref/quant_ref.h"
#include "../src/utf8.h"
#include "util.h"

namespace rkv::test {

struct Bytes {
  std::vector<uint8_t> b;
  std::vector<size_t> fields;  // where each number starts, for the fuzzer
  template <class T>
  Bytes& pod(T v) {
    fields.push_back(b.size());
    const uint8_t* q = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), q, q + sizeof v);
    return *this;
  }
  Bytes& str(const std::string& s) {
    pod<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
    return *this;
  }
  Bytes& append(const Bytes& o) {
    for (size_t f : o.fields) fields.push_back(b.size() + f);
    b.insert(b.end(), o.b.begin(), o.b.end());
    return *this;
  }
};

class GgufWriter {
 public:
  uint32_t magic = 0x46554747u, version = 3;
  uint64_t align = 32;           // of the data section and the offsets this writes
  int64_t extra_tensors = 0, extra_keys = 0;  // added to the counts in the header

  struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type = 0;
    std::vector<uint8_t> data;
    bool forced = false;         // write `offset` instead of the computed one
    uint64_t offset = 0;
  };
  std::vector<Tensor> tensors;

  // Metadata: a key of a GGUF value type, then its raw bytes.
  GgufWriter& raw(const std::string& key, uint32_t type, const Bytes& v) {
    kv_.str(key).pod(type).append(v);
    ++n_kv_;
    return *this;
  }
  GgufWriter& u32(const std::string& key, uint32_t v) { return raw(key, 4, Bytes().pod(v)); }
  GgufWriter& f32(const std::string& key, float v) { return raw(key, 6, Bytes().pod(v)); }
  GgufWriter& str(const std::string& key, const std::string& v) { return raw(key, 8, Bytes().str(v)); }
  GgufWriter& strs(const std::string& key, const std::vector<std::string>& v) {
    Bytes a;
    a.pod<uint32_t>(8).pod<uint64_t>(v.size());
    for (const std::string& s : v) a.str(s);
    return raw(key, 9, a);
  }
  GgufWriter& i32s(const std::string& key, const std::vector<int32_t>& v) {
    Bytes a;
    a.pod<uint32_t>(5).pod<uint64_t>(v.size());
    for (int32_t x : v) a.pod(x);
    return raw(key, 9, a);
  }
  GgufWriter& tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type, std::vector<uint8_t> data) {
    tensors.push_back({name, std::move(ne), type, std::move(data), false, 0});
    return *this;
  }
  Tensor& find(const std::string& name) {
    for (Tensor& t : tensors)
      if (t.name == name) return t;
    std::abort();
  }

  // The file; optionally the positions of the numbers in its header and the
  // header's size.
  std::vector<uint8_t> build(std::vector<size_t>* fields = nullptr, size_t* header = nullptr) const {
    Bytes out;
    out.pod(magic).pod(version).pod<uint64_t>(tensors.size() + uint64_t(extra_tensors)).pod<uint64_t>(n_kv_ + uint64_t(extra_keys));
    out.append(kv_);
    uint64_t at = 0;
    std::vector<uint64_t> offs;
    for (const Tensor& t : tensors) {
      offs.push_back(at);
      out.str(t.name).pod<uint32_t>(static_cast<uint32_t>(t.ne.size()));
      for (uint64_t d : t.ne) out.pod(d);
      out.pod(t.type).pod(t.forced ? t.offset : at);
      at = (at + t.data.size() + align - 1) / align * align;
    }
    if (fields) *fields = out.fields;
    if (header) *header = out.b.size();
    const size_t start = (out.b.size() + align - 1) / align * align;
    out.b.resize(start + at);
    for (size_t i = 0; i < tensors.size(); ++i)
      if (!tensors[i].data.empty()) std::memcpy(out.b.data() + start + offs[i], tensors[i].data.data(), tensors[i].data.size());
    return out.b;
  }

 private:
  Bytes kv_;
  uint64_t n_kv_ = 0;
};

// ---- A small byte-level vocabulary -------------------------------------------------------

struct TinyVocab {
  std::vector<std::string> tokens, merges;
  std::vector<int32_t> types;
};

// GPT-2's printable stand-in for a byte, as UTF-8.
inline std::string byte_piece(int byte) {
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    if (b == byte) {
      std::string s;
      append_utf8(s, keep ? uint32_t(b) : uint32_t(256 + n));
      return s;
    }
    n += !keep;
  }
  return "";
}

// The 256 bytes, a few merges, Qwen's control and user-defined tokens, and
// unused entries up to `size`.
inline TinyVocab tiny_vocab(size_t size = 320) {
  TinyVocab v;
  auto add = [&](const std::string& t, int32_t type) {
    v.tokens.push_back(t);
    v.types.push_back(type);
  };
  for (int b = 0; b < 256; ++b) add(byte_piece(b), 1);
  const std::string sp = byte_piece(' ');
  for (const auto& [a, b] : std::vector<std::pair<std::string, std::string>>{
           {"h", "e"}, {"l", "l"}, {"he", "ll"}, {"hell", "o"}, {"t", "h"}, {"th", "e"}, {sp, "the"}, {"a", "n"},
           {"an", "d"}, {sp, "and"}, {"i", "n"}, {"in", "g"}, {"a", "a"}, {"aa", "aa"}, {"1", "2"}, {sp, "a"}}) {
    v.merges.push_back(a + " " + b);
    add(a + b, 1);
  }
  for (const char* t : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>"}) add(t, 3);
  for (const char* t : {"<think>", "</think>", "<tool_call>"}) add(t, 4);
  for (int i = 0; v.tokens.size() < size; ++i) add("[PAD" + std::to_string(i) + "]", 5);
  return v;
}

inline void write_vocab(GgufWriter& w, const TinyVocab& v) {
  w.str("tokenizer.ggml.model", "gpt2").str("tokenizer.ggml.pre", "qwen2");
  w.strs("tokenizer.ggml.tokens", v.tokens).i32s("tokenizer.ggml.token_type", v.types).strs("tokenizer.ggml.merges", v.merges);
  for (size_t i = 0; i < v.tokens.size(); ++i)
    if (v.tokens[i] == "<|im_end|>") w.u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(i));
}

// ---- A tiny Qwen3 --------------------------------------------------------------------------

struct TinyModel {
  uint32_t layers = 2, embd = 256, heads = 2, kv = 1, ffn = 256, vocab = 320;
  uint64_t align = 32;         // general.alignment
  std::string name = "tiny";   // general.name; its length moves the data section
  uint32_t matrix = GGML_F32;  // type of every matrix but the embedding
  uint32_t embedding = GGML_F32;
  bool tied = true;
  uint64_t seed = 1;
  bool data = true;            // false: zeros, for tests that only parse
};

inline std::vector<uint8_t> tiny_tensor(Rng& rng, uint32_t type, uint64_t n_in, uint64_t n_out, double sigma, double mean, bool fill) {
  const uint64_t n = n_in * n_out;
  Bytes d;
  if (type == GGML_F32 || type == GGML_F16) {
    d.b.reserve(n * 4);
    for (uint64_t i = 0; i < n; ++i) {
      const float x = fill ? static_cast<float>(mean + sigma * rng.gauss()) : 0.0f;
      if (type == GGML_F32) d.pod(x);
      else d.pod(ref::to_half_bits(x));
    }
    return d.b;
  }
  // Random codes and sub-block scales; the block scale keeps them small.
  const bool q4 = type == GGML_Q4_K;
  for (uint64_t b = 0; b < n / 256; ++b) {
    const size_t at = d.b.size();
    d.b.resize(at + (q4 ? 144 : 210));
    if (!fill) continue;
    for (size_t i = at; i < d.b.size(); ++i) d.b[i] = static_cast<uint8_t>(rng.u32());
    const uint16_t s = ref::to_half_bits(static_cast<float>(sigma * (q4 ? 0.004 : 0.0007))), m = ref::to_half_bits(static_cast<float>(sigma * 0.03));
    if (q4) {
      std::memcpy(&d.b[at], &s, 2);
      std::memcpy(&d.b[at + 2], &m, 2);
    } else {
      std::memcpy(&d.b[at + 208], &s, 2);
    }
  }
  return d.b;
}

inline GgufWriter tiny_qwen3(const TinyModel& m) {
  GgufWriter w;
  w.align = m.align;
  w.str("general.architecture", "qwen3").str("general.name", m.name);
  if (m.align != 32) w.u32("general.alignment", static_cast<uint32_t>(m.align));
  w.u32("qwen3.block_count", m.layers).u32("qwen3.context_length", 4096).u32("qwen3.embedding_length", m.embd);
  w.u32("qwen3.feed_forward_length", m.ffn).u32("qwen3.attention.head_count", m.heads).u32("qwen3.attention.head_count_kv", m.kv);
  w.u32("qwen3.attention.key_length", 128).u32("qwen3.attention.value_length", 128);
  w.f32("qwen3.rope.freq_base", 1e6f).f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
  write_vocab(w, tiny_vocab(m.vocab));
  Rng rng(m.seed);
  auto mat = [&](const std::string& name, uint64_t n_in, uint64_t n_out, uint32_t type) {
    w.tensor(name, {n_in, n_out}, type, tiny_tensor(rng, type, n_in, n_out, 1.0 / std::sqrt(double(n_in)), 0, m.data));
  };
  auto norm = [&](const std::string& name, uint64_t n) { w.tensor(name, {n}, GGML_F32, tiny_tensor(rng, GGML_F32, n, 1, 0.1, 1.0, m.data)); };
  const uint64_t E = m.embd, QD = uint64_t(m.heads) * 128, KD = uint64_t(m.kv) * 128;
  mat("token_embd.weight", E, m.vocab, m.embedding);
  if (!m.tied) mat("output.weight", E, m.vocab, m.matrix);
  norm("output_norm.weight", E);
  for (uint32_t l = 0; l < m.layers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    norm(b + "attn_norm.weight", E);
    mat(b + "attn_q.weight", E, QD, m.matrix);
    mat(b + "attn_k.weight", E, KD, m.matrix);
    mat(b + "attn_v.weight", E, KD, m.matrix);
    mat(b + "attn_output.weight", QD, E, m.matrix);
    norm(b + "attn_q_norm.weight", 128);
    norm(b + "attn_k_norm.weight", 128);
    norm(b + "ffn_norm.weight", E);
    mat(b + "ffn_gate.weight", E, m.ffn, m.matrix);
    mat(b + "ffn_up.weight", E, m.ffn, m.matrix);
    mat(b + "ffn_down.weight", m.ffn, E, m.matrix);
  }
  return w;
}

}  // namespace rkv::test
