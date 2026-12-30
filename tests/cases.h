// Tests made of many random cases. Case i of a seed is the same on every run
// and does not depend on the cases before it:
//   RESCUEKV_FUZZ_CASES  cases per test, in place of the test's own number
//   RESCUEKV_FUZZ_SEED   which cases (default 1)
//   RESCUEKV_FUZZ_FIRST  first case, to replay one
#pragma once

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>

#include "../src/parse_num.h"
#include "runner.h"
#include "util.h"

namespace rkv::test {

inline uint64_t env(const char* name, uint64_t def) {
  const char* e = std::getenv(name);
  return e ? parse_int<uint64_t>(e, name, 0, UINT64_MAX) : def;
}

// Calls one(rng) for every case. It returns what went wrong, "" if nothing
// did. Reports the first few such cases, and those that throw.
template <class Fn>
void run_cases(Context& ctx, Fn one, uint64_t usual = 20000) {
  const uint64_t cases = env("RESCUEKV_FUZZ_CASES", usual), seed = env("RESCUEKV_FUZZ_SEED", 1), first = env("RESCUEKV_FUZZ_FIRST", 0);
  long bad = 0;
  for (uint64_t i = first; i < first + cases; ++i) {
    Rng rng(seed * 0x9E3779B97F4A7C15ull ^ (i * 0xD6E8FEB86659FD93ull));
    std::string what;
    try {
      what = one(rng);
    } catch (const std::exception& e) {
      what = std::string("exception ") + e.what();
    }
    if (!what.empty() && bad++ < 5) ctx.fail(__FILE__, __LINE__, "seed " + std::to_string(seed) + ", case " + std::to_string(i) + ": " + what);
  }
  ctx.metric("cases", double(cases));
}

}  // namespace rkv::test
