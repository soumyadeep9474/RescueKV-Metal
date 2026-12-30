// Numbers and lists from command-line text. The whole text must be a number
// inside the given range, or the parse fails and names the option.
#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "error.h"

namespace rkv {

// The items between the separators; empty ones are dropped.
inline std::vector<std::string> split_list(const std::string& s, char sep = ',') {
  std::vector<std::string> v;
  for (size_t at = 0; at < s.size();) {
    const size_t end = std::min(s.find(sep, at), s.size());
    if (end > at) v.push_back(s.substr(at, end - at));
    at = end + 1;
  }
  return v;
}

template <class T>
T parse_int(const std::string& text, const std::string& what, T lo, T hi) {
  T v{};
  const char* end = text.data() + text.size();
  const auto r = std::from_chars(text.data(), end, v);
  if (r.ec == std::errc::invalid_argument || r.ptr != end) fatal(what + ": '" + text + "' is not a whole number");
  if (r.ec != std::errc() || v < lo || v > hi)
    fatal(what + ": " + text + " is not between " + std::to_string(lo) + " and " + std::to_string(hi));
  return v;
}

inline double parse_real(const std::string& text, const std::string& what, double lo, double hi) {
  char* end = nullptr;
  const double v = std::strtod(text.c_str(), &end);
  if (text.empty() || std::isspace(static_cast<unsigned char>(text[0])) || end != text.c_str() + text.size() || !std::isfinite(v))
    fatal(what + ": '" + text + "' is not a number");
  if (v < lo || v > hi) {
    char b[80];
    std::snprintf(b, sizeof b, " is not between %g and %g", lo, hi);
    fatal(what + ": " + text + b);
  }
  return v;
}

}  // namespace rkv
