#include "runner.h"

#include <chrono>
#include <cstring>

namespace rkv::test {

std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}

void Context::fail(const char* file, int line, const std::string& msg) {
  ++failures;
  std::printf("    FAIL %s:%d: %s\n", file, line, msg.c_str());
}

void Context::metric(const std::string& name, double value) { std::printf("    %-44s %.6g\n", name.c_str(), value); }

void Context::note(const std::string& text) { std::printf("    %s\n", text.c_str()); }

}  // namespace rkv::test

// usage: rescuekv_tests [--list] [group | group.name]...
int main(int argc, char** argv) {
  using namespace rkv::test;
  std::vector<std::string> filters;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--list") == 0) {
      for (auto& c : registry()) std::printf("%s.%s\n", c.group.c_str(), c.name.c_str());
      return 0;
    }
    filters.push_back(argv[i]);
  }
  int run = 0, failed = 0;
  for (auto& c : registry()) {
    const std::string full = c.group + "." + c.name;
    bool selected = filters.empty();
    for (auto& f : filters) selected |= (f == c.group || f == full);
    if (!selected) continue;
    std::printf("[ RUN  ] %s\n", full.c_str());
    std::fflush(stdout);
    Context ctx;
    auto t0 = std::chrono::steady_clock::now();
    c.fn(ctx);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++run;
    if (ctx.failures) ++failed;
    std::printf("[ %s ] %s (%.0f ms)\n", ctx.failures ? "FAIL" : " OK ", full.c_str(), ms);
    std::fflush(stdout);
  }
  std::printf("%d tests, %d failed\n", run, failed);
  return failed ? 1 : 0;
}
