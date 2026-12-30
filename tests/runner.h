// Minimal test runner: TEST(group, name) registers a case, CHECK records a
// failure, ctx.metric prints a measured number. No framework.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "../src/error.h"

namespace rkv::test {

struct Context {
  int failures = 0;
  void fail(const char* file, int line, const std::string& msg);
  void metric(const std::string& name, double value);
  void note(const std::string& text);
};

struct Case {
  std::string group, name;
  void (*fn)(Context&);
};

std::vector<Case>& registry();

struct Registrar {
  Registrar(const char* g, const char* n, void (*fn)(Context&)) { registry().push_back({g, n, fn}); }
};

// The message of the error that fn throws, or "" when it throws none.
template <class Fn>
std::string error_of(Fn fn) {
  try {
    fn();
  } catch (const Error& e) {
    return e.what();
  }
  return "";
}

}  // namespace rkv::test

#define TEST(group, name)                                                                 \
  static void group##_##name(rkv::test::Context&);                                        \
  static rkv::test::Registrar reg_##group##_##name(#group, #name, group##_##name);        \
  static void group##_##name(rkv::test::Context& ctx)

#define CHECK(cond)                                         \
  do {                                                      \
    if (!(cond)) ctx.fail(__FILE__, __LINE__, #cond);       \
  } while (0)

#define CHECK_MSG(cond, ...)                                \
  do {                                                      \
    if (!(cond)) {                                          \
      char msg_[512];                                       \
      std::snprintf(msg_, sizeof msg_, __VA_ARGS__);        \
      ctx.fail(__FILE__, __LINE__, msg_);                   \
    }                                                       \
  } while (0)
