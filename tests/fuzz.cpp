// A deterministic mutation fuzzer for the two parsers of untrusted input, the
// GGUF file and the text to tokenize. tests/cases.h tells how to run more
// cases. Build with -DRESCUEKV_SANITIZE=ON to catch what does not crash by
// itself.
#include <algorithm>
#include <string>
#include <vector>

#include "../src/chat.h"
#include "../src/error.h"
#include "../src/gguf.h"
#include "../src/nfc.h"
#include "../src/qwen3_config.h"
#include "../src/tokenizer.h"
#include "../src/utf8.h"
#include "cases.h"
#include "gguf_writer.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::Bytes;
using rkv::test::GgufWriter;
using rkv::test::Rng;
using rkv::test::run_cases;

namespace {

struct Base {
  std::vector<uint8_t> image;
  std::vector<size_t> fields;  // where numbers start in the header
  size_t header = 0;           // bytes before the data section
};

Base base(const GgufWriter& w) {
  Base b;
  b.image = w.build(&b.fields, &b.header);
  return b;
}

std::vector<Base> bases() {
  GgufWriter types;
  types.u32("general.alignment", 32).raw("a", 0, Bytes().pod<uint8_t>(1)).raw("b", 1, Bytes().pod<int8_t>(-1)).raw("c", 2, Bytes().pod<uint16_t>(2));
  types.raw("d", 3, Bytes().pod<int16_t>(-2)).raw("e", 5, Bytes().pod<int32_t>(-3)).f32("f", 1).raw("g", 7, Bytes().pod<uint8_t>(1));
  types.str("h", "text").strs("i", {"x", "", "yz"}).i32s("j", {1, 2, 3}).raw("k", 10, Bytes().pod<uint64_t>(5)).raw("l", 12, Bytes().pod<double>(2));
  types.tensor("t", {4}, GGML_F32, std::vector<uint8_t>(16)).tensor("u", {256, 2}, GGML_Q4_K, std::vector<uint8_t>(288));
  types.tensor("v", {256}, GGML_Q6_K, std::vector<uint8_t>(210)).tensor("w", {3, 2, 1, 2}, GGML_F16, std::vector<uint8_t>(24));
  GgufWriter vocab;
  write_vocab(vocab, test::tiny_vocab());
  test::TinyModel m;
  m.layers = 1;
  m.embd = 64;
  m.heads = 1;
  m.ffn = 64;
  m.matrix = m.embedding = GGML_F16;
  m.data = false;
  return {base(types), base(vocab), base(tiny_qwen3(m))};
}

uint64_t interesting(Rng& rng, uint64_t size) {
  static const uint64_t v[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 14, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 4096, 65535, 65536,
                               0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000, 1ull << 33, 1ull << 56, 1ull << 60, 1ull << 61,
                               1ull << 62, 1ull << 63, (1ull << 63) - 1, ~0ull};
  const uint64_t x = rng.u32() % 4 == 0 ? size : v[rng.u32() % std::size(v)];
  switch (rng.u32() % 4) {
    case 0: return x + rng.u32() % 64;
    case 1: return x - rng.u32() % 64;
    default: return x;
  }
}

void mutate(Rng& rng, std::vector<uint8_t>& im, const Base& b) {
  const size_t header = std::min(b.header, im.size());
  if (header == 0) return;
  // Mostly where a number is; numbers decide everything in this format.
  const size_t at = rng.u32() % 4 != 0 ? std::min(b.fields[rng.u32() % b.fields.size()], im.size() - 1) : rng.u32() % header;
  const size_t n = std::min<size_t>(1 + rng.u32() % 16, im.size() - at);
  auto put = [&](uint64_t v, size_t bytes) { std::memcpy(&im[at], &v, std::min(bytes, im.size() - at)); };
  auto get = [&](size_t bytes) {
    uint64_t v = 0;
    std::memcpy(&v, &im[at], std::min(bytes, im.size() - at));
    return v;
  };
  const size_t width = rng.u32() % 2 ? 8 : 4;
  switch (rng.u32() % 9) {
    case 0: im[at] ^= uint8_t(1u << (rng.u32() % 8)); break;
    case 1: im[at] = static_cast<uint8_t>(rng.u32()); break;
    case 2:
    case 3: put(interesting(rng, im.size()), width); break;
    case 4: put(get(width) + (rng.u32() % 65) - 32, width); break;
    case 5: im.erase(im.begin() + long(at), im.begin() + long(at + n)); break;
    case 6: {
      std::vector<uint8_t> in(n);
      for (uint8_t& x : in) x = static_cast<uint8_t>(rng.u32() % 3 ? 0 : rng.u32());
      im.insert(im.begin() + long(at), in.begin(), in.end());
      break;
    }
    case 7: {
      const size_t from = rng.u32() % (header - std::min(header - 1, n) + 1);
      std::vector<uint8_t> run(im.begin() + long(std::min(from, im.size() - n)), im.begin() + long(std::min(from, im.size() - n) + n));
      std::copy(run.begin(), run.end(), im.begin() + long(at));
      break;
    }
    default: im.resize(rng.u32() % 3 ? at : rng.u32() % (im.size() + 1)); break;
  }
}

}  // namespace

// A mutated file is refused with an Error, or everything it promises holds:
// all data lies in the file and every accessor works.
TEST(fuzz, gguf) {
  const std::vector<Base> from = bases();
  long parsed = 0, models = 0, vocabularies = 0;
  volatile uint64_t sink = 0;
  run_cases(ctx, [&](Rng& rng) -> std::string {
    const Base& b = from[rng.u32() % from.size()];
    std::vector<uint8_t> im = b.image;
    for (uint32_t k = 1 + rng.u32() % 3; k > 0 && !im.empty(); --k) mutate(rng, im, b);
    im.shrink_to_fit();
    try {
      const GgufFile f(std::move(im), "fuzz");
      ++parsed;
      for (const GgufTensor& t : f.tensors()) {
        if (t.nbytes == 0 || t.offset > f.file_size() || t.nbytes > f.file_size() - t.offset) return "tensor " + t.name + " lies outside the file";
        if (t.rows() * t.row_bytes() != t.nbytes) return "tensor " + t.name + " has inconsistent sizes";
        sink = sink + f.data(t)[0] + f.data(t)[t.nbytes - 1];
        if (f.find(t.name) != &t) return "tensor " + t.name + " is not found by name";
      }
      for (const auto& [key, v] : f.kv()) {
        int ok = 0;  // each accessor works or throws Error
        auto attempt = [&](auto get) {
          try {
            get();
            ++ok;
          } catch (const Error&) {
          }
        };
        attempt([&] { f.str(key); });
        attempt([&] { f.f64(key); });
        attempt([&] { f.strs(key); });
        attempt([&] { f.ints(key); });
        attempt([&] { f.u64(key); });
        if (ok > 1) return "key " + key + " reads as several types";
      }
      try {
        const Qwen3Config c = read_qwen3_config(f);
        ++models;
        sink = sink + rescue_layout(c.dims(), 4096, QuantProfile{}, 512).total_bytes() + c.activation_bytes(512);
      } catch (const Error&) {
      }
      try {
        const Tokenizer tok(f);
        ++vocabularies;
        for (Specials level : {Specials::None, Specials::UserDefined, Specials::All})
          for (int32_t id : tok.encode("the <|im_start|>and hello <think>12</think>\n\xff e\xcc\x81", level)) {
            if (id < 0 || size_t(id) >= tok.size()) return "token id outside the vocabulary";
            sink = sink + tok.piece(id).size();
          }
      } catch (const Error&) {
      }
    } catch (const Error&) {
    }
    return "";
  });
  ctx.metric("accepted files", double(parsed));
  ctx.metric("  with a valid model", double(models));
  ctx.metric("  with a valid vocabulary", double(vocabularies));
}

TEST(fuzz, tokenizer) {
  GgufWriter w;
  write_vocab(w, test::tiny_vocab());
  const Tokenizer tok(GgufFile(w.build(), "vocab"));
  static const char* const bits[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<|im_", "_start|>", "the", " and",
                                     "hello", "'ll", "'RE", "'", "12", " ", "  ", "\n", "\r\n", "\t", "a", "aaaa", "\xcc\x81", "\xcc\xb8", "\xe1\x84\x80",
                                     "\xe1\x85\xa1", "\xe1\x86\xa8", "\xea\xb0\x80", "\xc3\xa9", "\xf0\x9f\x99\x82", "\xe2\x80\xa8", "\xff", "\xc3", "\xe1\x84", "\xed\xa0\x80"};
  long bytes = 0;
  run_cases(ctx, [&](Rng& rng) -> std::string {
    std::string s;
    for (uint32_t k = rng.u32() % 24; k > 0; --k) {
      switch (rng.u32() % 8) {
        case 0: s += static_cast<char>(rng.u32()); break;
        case 1: append_utf8(s, rng.u32() % kInvalidByte); break;
        case 2: s += std::string(rng.u32() % 40, "aeh l\n"[rng.u32() % 6]); break;
        default: s += bits[rng.u32() % std::size(bits)];
      }
    }
    if (!s.empty() && rng.u32() % 4 == 0) s[rng.u32() % s.size()] ^= char(1u << (rng.u32() % 8));
    s.shrink_to_fit();
    bytes += long(s.size());
    const std::string n = nfc(s);
    if (nfc(n) != n) return "normalizing twice changes the text";
    const std::vector<int32_t> none = tok.encode(s, Specials::None);
    if (tok.decode(none) != n) return "decode(encode(s)) is not nfc(s)";
    for (Specials level : {Specials::None, Specials::UserDefined}) {
      for (int32_t id : tok.encode(s, level))
        if (tok.is_control(id)) return "text produced the control token " + tok.piece(id);
    }
    size_t control = 0;
    for (int32_t id : encode_chat(tok, s, s)) control += tok.is_control(id);
    if (control != (s.empty() ? 3u : 5u)) return "a chat of two turns has " + std::to_string(control) + " control tokens";
    for (int32_t id : tok.encode(s, Specials::All))
      if (id < 0 || size_t(id) >= tok.size()) return "token id outside the vocabulary";
    return "";
  });
  ctx.metric("bytes tokenized", double(bytes));
}
