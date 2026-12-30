#include "tokenizer.h"

#include <algorithm>
#include <queue>

#include "error.h"
#include "gguf.h"
#include "nfc.h"
#include "unicode_data.h"
#include "utf8.h"

namespace rkv {

namespace {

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

// Calls word(begin, end) with byte offsets for every match of, in order of
// the alternatives:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
template <class Fn>
void split_words(std::string_view text, std::vector<uint32_t>& cp, std::vector<size_t>& off, Fn word) {
  cp.clear();
  off.clear();
  for (size_t i = 0, len = 0; i < text.size(); i += len) {
    cp.push_back(decode_utf8(text, i, len));
    off.push_back(i);
  }
  off.push_back(text.size());
  const size_t n = cp.size();
  auto other = [&](uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); };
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
    word(off[i], off[end]);
    i = end;
  }
}

}  // namespace

// Working memory of one encode() call, reused from word to word.
struct Tokenizer::Scratch {
  struct Pair {
    uint32_t rank, pos;
    int32_t left, right;
    bool operator>(const Pair& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
  };
  std::vector<uint32_t> cp;
  std::vector<size_t> off;
  std::vector<int32_t> sym;           // symbol at each position, -1 once merged away
  std::vector<uint32_t> prev, next;   // neighbours still alive
  std::vector<Pair> heap, fresh;
};

Tokenizer::Tokenizer(const GgufFile& f) {
  if (f.str("tokenizer.ggml.model") != "gpt2") fatal("tokenizer.ggml.model is not gpt2 (byte-level BPE)");
  const std::string pre = f.has("tokenizer.ggml.pre") ? f.str("tokenizer.ggml.pre") : "";
  if (pre != "qwen2") fatal("tokenizer.ggml.pre is '" + pre + "'; this tokenizer implements qwen2");
  tokens_ = f.strs("tokenizer.ggml.tokens");
  if (tokens_.empty() || tokens_.size() > (1u << 24)) fatal("the vocabulary has " + std::to_string(tokens_.size()) + " tokens");
  const std::vector<int64_t> types = f.ints("tokenizer.ggml.token_type");
  if (types.size() != tokens_.size())
    fatal("tokenizer.ggml.token_type has " + std::to_string(types.size()) + " entries for " + std::to_string(tokens_.size()) + " tokens");
  types_.reserve(types.size());
  for (int64_t t : types) types_.push_back(t >= 0 && t <= 6 ? static_cast<int32_t>(t) : 0);
  vocab_.reserve(tokens_.size());
  for (size_t i = 0; i < tokens_.size(); ++i) vocab_.emplace(tokens_[i], static_cast<int32_t>(i));

  // GPT-2 byte map: printable bytes map to themselves, the rest to 256 + n.
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const uint32_t cp = keep ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
    std::string piece;
    append_utf8(piece, cp);
    cp_to_byte_[cp] = static_cast<uint8_t>(b);
    byte_sym_[b] = id(piece);
    if (byte_sym_[b] < 0) fatal("the vocabulary has no token for byte " + std::to_string(b));
  }

  // Merges by symbol.
  std::unordered_map<std::string, int32_t> extra;
  auto symbol = [&](const std::string& s) {
    const int32_t t = id(s);
    if (t >= 0) return t;
    return extra.emplace(s, static_cast<int32_t>(tokens_.size() + extra.size())).first->second;
  };
  const std::vector<std::string> merges = f.strs("tokenizer.ggml.merges");
  if (merges.size() > (1u << 24)) fatal("the vocabulary has " + std::to_string(merges.size()) + " merges");
  merges_.reserve(merges.size());
  for (size_t i = 0; i < merges.size(); ++i) {
    const std::string& m = merges[i];
    const size_t sp = m.find(' ');
    if (sp == std::string::npos || sp == 0 || sp + 1 == m.size() || m.find(' ', sp + 1) != std::string::npos)
      fatal("merge " + std::to_string(i) + " of the vocabulary is not two symbols");
    const std::string a = m.substr(0, sp), b = m.substr(sp + 1);
    const uint64_t key = uint64_t(uint32_t(symbol(a))) << 32 | uint32_t(symbol(b));
    merges_.emplace(key, Merge{static_cast<uint32_t>(i), symbol(a + b)});  // the first of equal merges counts
  }

  // Control and user-defined tokens are matched literally.
  for (size_t i = 0; i < tokens_.size(); ++i)
    if ((types_[i] == kControl || types_[i] == kUserDefined) && !tokens_[i].empty())
      specials_.push_back({tokens_[i], static_cast<int32_t>(i), types_[i] == kControl});
  std::stable_sort(specials_.begin(), specials_.end(),
                   [](const Special& a, const Special& b) { return a.text.size() > b.text.size(); });
  for (const Special& s : specials_) special_first_[static_cast<unsigned char>(s.text[0])] = true;
  if (f.has("tokenizer.ggml.eos_token_id")) {
    const uint64_t eos = f.u64("tokenizer.ggml.eos_token_id");
    if (eos >= tokens_.size()) fatal("tokenizer.ggml.eos_token_id is outside the vocabulary");
    eog_.push_back(static_cast<int32_t>(eos));
  }
  for (const char* s : {"<|im_end|>", "<|endoftext|>"})
    if (id(s) >= 0) eog_.push_back(id(s));
}

int32_t Tokenizer::id(const std::string& token) const {
  auto it = vocab_.find(token);
  return it == vocab_.end() ? -1 : it->second;
}

bool Tokenizer::is_control(int32_t t) const {
  return t >= 0 && static_cast<size_t>(t) < types_.size() && types_[static_cast<size_t>(t)] == kControl;
}

bool Tokenizer::is_eog(int32_t t) const { return std::find(eog_.begin(), eog_.end(), t) != eog_.end(); }

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
  std::vector<uint32_t> cp;
  std::vector<size_t> off;
  std::vector<std::string> words;
  split_words(text, cp, off, [&](size_t b, size_t e) { words.push_back(text.substr(b, e - b)); });
  return words;
}

// Merges the pair of lowest rank, everywhere in the word from left to right,
// until no neighbours merge. The pairs wait in a heap ordered by rank and
// position, so a word of n bytes takes O(n log n).
void Tokenizer::bpe(std::string_view word, Scratch& s, std::vector<int32_t>& out) const {
  const uint32_t n = static_cast<uint32_t>(word.size()), end = n;
  s.sym.resize(n);
  s.prev.resize(n);
  s.next.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    s.sym[i] = byte_sym_[static_cast<unsigned char>(word[i])];
    s.prev[i] = i == 0 ? end : i - 1;
    s.next[i] = i + 1;
  }
  const auto after = std::greater<Scratch::Pair>();
  s.heap.clear();
  auto add = [&](uint32_t pos, std::vector<Scratch::Pair>& to) {
    const uint32_t r = s.next[pos];
    if (r == end) return;
    const auto it = merges_.find(uint64_t(uint32_t(s.sym[pos])) << 32 | uint32_t(s.sym[r]));
    if (it != merges_.end()) to.push_back({it->second.rank, pos, s.sym[pos], s.sym[r]});
  };
  for (uint32_t i = 0; i + 1 < n; ++i) add(i, s.heap);
  std::make_heap(s.heap.begin(), s.heap.end(), after);
  while (!s.heap.empty()) {
    const uint32_t rank = s.heap.front().rank;
    s.fresh.clear();  // pairs this round creates wait until it is over
    while (!s.heap.empty() && s.heap.front().rank == rank) {
      std::pop_heap(s.heap.begin(), s.heap.end(), after);
      const Scratch::Pair p = s.heap.back();
      s.heap.pop_back();
      const uint32_t r = s.next[p.pos];
      if (s.sym[p.pos] != p.left || r == end || s.sym[r] != p.right) continue;  // one side has merged since
      s.sym[p.pos] = merges_.find(uint64_t(uint32_t(p.left)) << 32 | uint32_t(p.right))->second.sym;
      s.sym[r] = -1;
      s.next[p.pos] = s.next[r];
      if (s.next[r] != end) s.prev[s.next[r]] = p.pos;
      add(p.pos, s.fresh);
      if (s.prev[p.pos] != end) add(s.prev[p.pos], s.fresh);
    }
    for (const Scratch::Pair& p : s.fresh) {
      s.heap.push_back(p);
      std::push_heap(s.heap.begin(), s.heap.end(), after);
    }
  }
  for (uint32_t i = 0; i != end; i = s.next[i]) {
    const int32_t t = s.sym[i];
    if (static_cast<size_t>(t) < tokens_.size()) {
      out.push_back(t);
      continue;
    }
    // A merge result that is no token: its single bytes.
    const uint32_t stop = s.next[i];
    for (uint32_t k = i; k < stop; ++k) out.push_back(byte_sym_[static_cast<unsigned char>(word[k])]);
  }
}

void Tokenizer::encode_text(std::string_view text, Scratch& s, std::vector<int32_t>& out) const {
  if (text.empty()) return;
  const std::string t = nfc(std::string(text));
  split_words(t, s.cp, s.off, [&](size_t b, size_t e) { bpe(std::string_view(t).substr(b, e - b), s, out); });
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, Specials specials) const {
  if (text.size() > (1u << 30)) fatal("text of " + std::to_string(text.size()) + " bytes is too long to tokenize at once");
  std::vector<int32_t> out;
  Scratch scratch;
  const std::string_view all = text;
  size_t start = 0;
  if (specials != Specials::None) {
    for (size_t i = 0; i < text.size();) {
      const Special* hit = nullptr;
      if (special_first_[static_cast<unsigned char>(text[i])]) {
        for (const Special& s : specials_)
          if ((specials == Specials::All || !s.control) && all.compare(i, s.text.size(), s.text) == 0) {
            hit = &s;
            break;
          }
      }
      if (!hit) {
        ++i;
        continue;
      }
      encode_text(all.substr(start, i - start), scratch, out);
      out.push_back(hit->id);
      i += hit->text.size();
      start = i;
    }
  }
  encode_text(all.substr(start), scratch, out);
  return out;
}

std::string Tokenizer::piece(int32_t t) const {
  if (t < 0 || static_cast<size_t>(t) >= tokens_.size()) return "";
  const std::string& s = tokens_[static_cast<size_t>(t)];
  const int32_t type = types_[static_cast<size_t>(t)];
  if (type == kControl || type == kUserDefined) return s;  // stored as plain text
  std::string out;
  for (size_t k = 0, len = 0; k < s.size(); k += len) {
    const uint32_t c = decode_utf8(s, k, len);
    auto b = cp_to_byte_.find(c);
    if (b != cp_to_byte_.end()) out += static_cast<char>(b->second);
    else out += s.substr(k, len);
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t t : ids) out += piece(t);
  return out;
}

}  // namespace rkv
