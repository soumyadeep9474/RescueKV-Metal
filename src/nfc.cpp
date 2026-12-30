#include "nfc.h"

#include <algorithm>
#include <vector>

#include "nfc_data.h"
#include "utf8.h"

namespace rkv {

namespace {

constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kSCount = kLCount * kVCount * kTCount;

struct Unit {
  uint32_t cp;
  uint8_t ccc;  // canonical combining class
};

uint8_t combining_class(uint32_t cp) {
  const auto* lo = std::begin(unicode::kClasses);
  const auto* it = std::upper_bound(lo, std::end(unicode::kClasses), cp,
                                    [](uint32_t v, const unicode::ClassRange& r) { return v < r.first; });
  if (it == lo) return 0;
  --it;
  return cp <= it->last ? it->ccc : 0;
}

void decompose(uint32_t cp, std::vector<Unit>& out) {
  if (cp < 0xC0) {  // nothing below U+00C0 decomposes or combines
    out.push_back({cp, 0});
    return;
  }
  if (cp >= kSBase && cp < kSBase + kSCount) {
    const uint32_t s = cp - kSBase, t = s % kTCount;
    out.push_back({kLBase + s / (kVCount * kTCount), 0});
    out.push_back({kVBase + s % (kVCount * kTCount) / kTCount, 0});
    if (t != 0) out.push_back({kTBase + t, 0});
    return;
  }
  const auto* end = std::end(unicode::kDecompositions);
  const auto* it = std::lower_bound(std::begin(unicode::kDecompositions), end, cp,
                                    [](const unicode::Decomposition& d, uint32_t v) { return d.cp < v; });
  if (it != end && it->cp == cp) {
    for (uint32_t c : it->to)
      if (c != 0) out.push_back({c, combining_class(c)});
  } else {
    out.push_back({cp, combining_class(cp)});
  }
}

// The primary composite of a and b, or 0.
uint32_t compose(uint32_t a, uint32_t b) {
  if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount)
    return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
  if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount)
    return a + (b - kTBase);
  const auto* end = std::end(unicode::kCompositions);
  const auto* it = std::lower_bound(std::begin(unicode::kCompositions), end, std::pair(a, b),
                                    [](const unicode::Composition& c, const std::pair<uint32_t, uint32_t>& v) {
                                      return std::pair(c.first, c.second) < v;
                                    });
  return it != end && it->first == a && it->second == b ? it->cp : 0;
}

}  // namespace

std::string nfc(const std::string& text) {
  // Below U+0300 every code point is in NFC and none combines with the one
  // before it. The lead bytes of U+0300 and above start at 0xCC.
  if (std::none_of(text.begin(), text.end(), [](char c) { return static_cast<unsigned char>(c) >= 0xCC; })) return text;

  std::vector<Unit> u;
  u.reserve(text.size());
  for (size_t i = 0, len = 0; i < text.size(); i += len) decompose(decode_utf8(text, i, len), u);
  // Canonical order: runs of combining marks sorted by class, stably.
  for (size_t i = 0; i < u.size();) {
    if (u[i].ccc == 0) {
      ++i;
      continue;
    }
    size_t e = i;
    while (e < u.size() && u[e].ccc != 0) ++e;
    std::stable_sort(u.begin() + long(i), u.begin() + long(e), [](const Unit& a, const Unit& b) { return a.ccc < b.ccc; });
    i = e;
  }
  // Each character composes with the last starter unless one between them
  // has the same or a higher class.
  size_t n = 0, starter = 0;  // u[0 .. n) is the output
  bool have_starter = false;
  for (const Unit c : u) {
    if (have_starter && (starter + 1 == n || u[n - 1].ccc < c.ccc)) {
      if (const uint32_t p = compose(u[starter].cp, c.cp)) {
        u[starter].cp = p;
        continue;
      }
    }
    if (c.ccc == 0) {
      starter = n;
      have_starter = true;
    }
    u[n++] = c;
  }
  std::string out;
  out.reserve(text.size());
  for (size_t i = 0; i < n; ++i) append_utf8(out, u[i].cp);
  return out;
}

}  // namespace rkv
