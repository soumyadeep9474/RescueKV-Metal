// Byte-level BPE tokenizer built from the vocabulary and merges in the GGUF,
// with the Qwen2/Qwen3 pre-tokenizer.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rkv {

class GgufFile;

class Tokenizer {
 public:
  explicit Tokenizer(const GgufFile& f);

  // parse_special: control and user-defined tokens written literally in the
  // text (for example <|im_start|>) map to their ids.
  std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
  std::string decode(const std::vector<int32_t>& ids) const;
  std::string piece(int32_t id) const;  // the token's bytes

  int32_t id(const std::string& token) const;  // -1 when absent
  bool is_eog(int32_t id) const;              // end of generation
  size_t size() const { return tokens_.size(); }

  // The pre-tokenizer on its own, exposed for tests.
  std::vector<std::string> pretokenize(const std::string& text) const;

 private:
  void bpe(const std::string& word, std::vector<int32_t>& out) const;

  std::vector<std::string> tokens_;              // byte-level strings
  std::vector<int32_t> types_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::string, int32_t> ranks_;  // "a b" -> merge rank
  std::vector<std::pair<std::string, int32_t>> specials_;  // longest first
  bool special_first_[256] = {};                          // first bytes of special tokens
  std::vector<int32_t> eog_;
  std::string byte_to_piece_[256];               // byte -> byte-level UTF-8 char
  std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
  mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
};

}  // namespace rkv
