#include "tokenizer.h"

#include <algorithm>
#include <climits>

#include "device.h"
#include "gguf.h"
#include "unicode_data.h"

namespace rkv {

namespace {

std::string utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s += static_cast<char>(cp);
  } else if (cp < 0x800) {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    s += static_cast<char>(0xE0 | (cp >> 12));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    s += static_cast<char>(0xF0 | (cp >> 18));
    s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}

// Decodes one code point at s[i]; invalid bytes decode as themselves (one byte).
uint32_t next_cp(const std::string& s, size_t i, size_t& len) {
  const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned char c = b(i);
  auto cont = [&](size_t k) { return k < s.size() && (b(k) & 0xC0) == 0x80; };
  if (c < 0x80) { len = 1; return c; }
  if ((c & 0xE0) == 0xC0 && cont(i + 1)) { len = 2; return ((c & 0x1F) << 6) | (b(i + 1) & 0x3F); }
  if ((c & 0xF0) == 0xE0 && cont(i + 1) && cont(i + 2)) {
    len = 3;
    return ((c & 0x0F) << 12) | ((b(i + 1) & 0x3F) << 6) | (b(i + 2) & 0x3F);
  }
  if ((c & 0xF8) == 0xF0 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
    len = 4;
    return ((c & 0x07) << 18) | ((b(i + 1) & 0x3F) << 12) | ((b(i + 2) & 0x3F) << 6) | (b(i + 3) & 0x3F);
  }
  len = 1;
  return 0xFFFD;
}

int category(uint32_t cp) {  // 0 other, 1 letter, 2 number
  if (cp < 0x80) {
    if ((cp | 0x20) >= 'a' && (cp | 0x20) <= 'z') return 1;
    if (cp >= '0' && cp <= '9') return 2;
    return 0;
  }
  const auto* lo = std::begin(unicode::kRanges);
  const auto* hi = std::end(unicode::kRanges);
  const auto* it = std::upper_bound(lo, hi, cp, [](uint32_t v, const unicode::Range& r) { return v < r.first; });
  if (it == lo) return 0;
  --it;
  return cp <= it->last ? it->cls : 0;
}

bool is_space(uint32_t c) {
  return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_letter(uint32_t c) { return category(c) == 1; }
bool is_number(uint32_t c) { return category(c) == 2; }
bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
uint32_t ascii_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

}  // namespace

Tokenizer::Tokenizer(const GgufFile& f) {
  if (f.str("tokenizer.ggml.model") != "gpt2") fatal("tokenizer.ggml.model is not gpt2 (byte-level BPE)");
  const std::string pre = f.has("tokenizer.ggml.pre") ? f.str("tokenizer.ggml.pre") : "";
  if (pre != "qwen2") fatal("tokenizer.ggml.pre is '" + pre + "'; this tokenizer implements qwen2");
  tokens_ = f.strs("tokenizer.ggml.tokens");
  const auto& types = f.ints("tokenizer.ggml.token_type");
  types_.assign(types.begin(), types.end());
  vocab_.reserve(tokens_.size());
  for (size_t i = 0; i < tokens_.size(); ++i) vocab_.emplace(tokens_[i], static_cast<int32_t>(i));
  const auto& merges = f.strs("tokenizer.ggml.merges");
  ranks_.reserve(merges.size());
  for (size_t i = 0; i < merges.size(); ++i) ranks_.emplace(merges[i], static_cast<int32_t>(i));
  // GPT-2 byte map: printable bytes map to themselves, the rest to 256 + n.
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const uint32_t cp = keep ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
    byte_to_piece_[b] = utf8(cp);
    cp_to_byte_[cp] = static_cast<uint8_t>(b);
  }
  // Control (3) and user-defined (4) tokens are matched literally.
  for (size_t i = 0; i < tokens_.size(); ++i)
    if (i < types_.size() && (types_[i] == 3 || types_[i] == 4)) specials_.emplace_back(tokens_[i], static_cast<int32_t>(i));
  std::sort(specials_.begin(), specials_.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  for (const auto& [s, t] : specials_)
    if (!s.empty()) special_first_[static_cast<unsigned char>(s[0])] = true;
  if (f.has("tokenizer.ggml.eos_token_id")) eog_.push_back(static_cast<int32_t>(f.u64("tokenizer.ggml.eos_token_id")));
  for (const char* s : {"<|im_end|>", "<|endoftext|>"})
    if (id(s) >= 0) eog_.push_back(id(s));
}

int32_t Tokenizer::id(const std::string& token) const {
  auto it = vocab_.find(token);
  return it == vocab_.end() ? -1 : it->second;
}

bool Tokenizer::is_eog(int32_t t) const { return std::find(eog_.begin(), eog_.end(), t) != eog_.end(); }

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
  // Implements, in order of the alternatives:
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  std::vector<uint32_t> cp;
  std::vector<size_t> off;
  for (size_t i = 0; i < text.size();) {
    size_t len;
    cp.push_back(next_cp(text, i, len));
    off.push_back(i);
    i += len;
  }
  off.push_back(text.size());
  const size_t n = cp.size();
  auto other = [&](uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); };
  std::vector<std::string> words;
  size_t i = 0;
  while (i < n) {
    const uint32_t c = cp[i];
    size_t end = 0;
    if (c == '\'' && i + 1 < n) {
      const uint32_t c1 = ascii_lower(cp[i + 1]);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') end = i + 2;
      else if (i + 2 < n) {
        const uint32_t c2 = ascii_lower(cp[i + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) end = i + 3;
      }
    }
    if (!end) {
      size_t k = (!is_letter(c) && !is_number(c) && !is_crlf(c)) ? i + 1 : i;
      if (k < n && is_letter(cp[k])) {
        while (k < n && is_letter(cp[k])) ++k;
        end = k;
      }
    }
    if (!end && is_number(c)) end = i + 1;
    if (!end) {
      size_t k = c == ' ' ? i + 1 : i;
      if (k < n && other(cp[k])) {
        while (k < n && other(cp[k])) ++k;
        while (k < n && is_crlf(cp[k])) ++k;
        end = k;
      }
    }
    if (!end && is_space(c)) {
      size_t e = i;
      while (e < n && is_space(cp[e])) ++e;
      size_t last = n;
      for (size_t k = i; k < e; ++k)
        if (is_crlf(cp[k])) last = k;
      if (last != n) end = last + 1;              // \s*[\r\n]+
      else if (e == n) end = e;                   // \s+(?!\S) at the end of the text
      else if (e - i >= 2) end = e - 1;           // \s+(?!\S): leave one space for the next word
      else end = e;                               // \s+
    }
    if (!end) end = i + 1;
    words.push_back(text.substr(off[i], off[end] - off[i]));
    i = end;
  }
  return words;
}

void Tokenizer::bpe(const std::string& word, std::vector<int32_t>& out) const {
  auto hit = cache_.find(word);
  if (hit != cache_.end()) {
    out.insert(out.end(), hit->second.begin(), hit->second.end());
    return;
  }
  std::vector<std::string> sym;
  sym.reserve(word.size());
  for (unsigned char b : word) sym.push_back(byte_to_piece_[b]);
  while (sym.size() > 1) {
    int32_t best = INT32_MAX;
    size_t at = 0;
    for (size_t k = 0; k + 1 < sym.size(); ++k) {
      auto r = ranks_.find(sym[k] + " " + sym[k + 1]);
      if (r != ranks_.end() && r->second < best) {
        best = r->second;
        at = k;
      }
    }
    if (best == INT32_MAX) break;
    const std::string a = sym[at], b = sym[at + 1];
    std::vector<std::string> merged;
    merged.reserve(sym.size());
    for (size_t k = 0; k < sym.size();) {
      if (k + 1 < sym.size() && sym[k] == a && sym[k + 1] == b) {
        merged.push_back(a + b);
        k += 2;
      } else {
        merged.push_back(sym[k]);
        ++k;
      }
    }
    sym.swap(merged);
  }
  std::vector<int32_t> ids;
  for (const std::string& s : sym) {
    const int32_t t = id(s);
    if (t >= 0) {
      ids.push_back(t);
      continue;
    }
    // Not in the vocabulary: fall back to its single-byte pieces.
    for (size_t k = 0; k < s.size();) {
      size_t len;
      const uint32_t c = next_cp(s, k, len);
      auto b = cp_to_byte_.find(c);
      if (b != cp_to_byte_.end()) ids.push_back(id(byte_to_piece_[b->second]));
      k += len;
    }
  }
  cache_.emplace(word, ids);
  out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
  std::vector<int32_t> out;
  size_t start = 0;
  auto run = [&](size_t end) {
    if (end > start)
      for (const std::string& w : pretokenize(text.substr(start, end - start))) bpe(w, out);
  };
  if (parse_special) {
    for (size_t i = 0; i < text.size();) {
      int32_t sid = -1;
      size_t slen = 0;
      if (special_first_[static_cast<unsigned char>(text[i])]) {
        for (const auto& [s, t] : specials_)
          if (text.compare(i, s.size(), s) == 0) {
            sid = t;
            slen = s.size();
            break;
          }
      }
      if (sid >= 0) {
        run(i);
        out.push_back(sid);
        i += slen;
        start = i;
      } else {
        ++i;
      }
    }
  }
  run(text.size());
  return out;
}

std::string Tokenizer::piece(int32_t t) const {
  if (t < 0 || static_cast<size_t>(t) >= tokens_.size()) return "";
  const std::string& s = tokens_[t];
  std::string out;
  for (size_t k = 0; k < s.size();) {
    size_t len;
    const uint32_t c = next_cp(s, k, len);
    auto b = cp_to_byte_.find(c);
    if (b != cp_to_byte_.end()) out += static_cast<char>(b->second);
    else out += s.substr(k, len);
    k += len;
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t t : ids) out += piece(t);
  return out;
}

}  // namespace rkv
