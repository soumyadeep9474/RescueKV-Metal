// Byte-level BPE tokenizer built from the vocabulary and merges in the GGUF,
// with the NFC normalization and the pre-tokenizer of Qwen2/Qwen3.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rkv {

class GgufFile;

// Which tokens written literally in a text become their single id.
enum class Specials {
  None,         // none: the text is only text
  UserDefined,  // user-defined ones (<think>, <tool_call>), never control tokens
  All,          // control tokens too (<|im_start|>): only for text the program wrote itself
};

class Tokenizer {
 public:
  explicit Tokenizer(const GgufFile& f);

  std::vector<int32_t> encode(const std::string& text, Specials specials) const;
  std::string decode(const std::vector<int32_t>& ids) const;
  std::string piece(int32_t id) const;  // the token's bytes

  int32_t id(const std::string& token) const;  // -1 when absent
  bool is_control(int32_t id) const;
  bool is_eog(int32_t id) const;               // end of generation
  size_t size() const { return tokens_.size(); }

  // The pre-tokenizer on its own, exposed for tests.
  std::vector<std::string> pretokenize(const std::string& text) const;

 private:
  static constexpr int32_t kNormal = 1, kControl = 3, kUserDefined = 4;  // tokenizer.ggml.token_type
  struct Merge {
    uint32_t rank;
    int32_t sym;  // the merged symbol
  };
  struct Special {
    std::string text;
    int32_t id;
    bool control;
  };
  struct Hash {
    size_t operator()(uint64_t x) const {
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
      return static_cast<size_t>(x ^ (x >> 31));
    }
  };
  struct Scratch;
  void bpe(std::string_view word, Scratch& s, std::vector<int32_t>& out) const;
  void encode_text(std::string_view text, Scratch& s, std::vector<int32_t>& out) const;

  std::vector<std::string> tokens_;  // byte-level strings
  std::vector<int32_t> types_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<uint64_t, Merge, Hash> merges_;  // (left << 32 | right) -> merge
  // A symbol is a token id, or a number past them for a string that only
  // merges produce.
  int32_t byte_sym_[256] = {};       // byte -> its one-byte token
  std::vector<Special> specials_;    // longest first
  bool special_first_[256] = {};     // first bytes of special tokens
  std::vector<int32_t> eog_;
  std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

}  // namespace rkv
