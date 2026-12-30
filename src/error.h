// Errors. Library code reports a failure by throwing Error and never ends the
// process; the programs print the message and exit with status 1 (run_main).
#pragma once

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace rkv {

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

[[noreturn]] inline void fatal(const std::string& msg) { throw Error(msg); }

// The text with its control characters replaced. Names and strings from a
// model file reach the terminal and the results files through this, so they
// can neither move the cursor nor start a line. keep: characters left alone.
inline std::string without_controls(std::string s, const std::string& keep = "") {
  for (char& c : s)
    if ((static_cast<unsigned char>(c) < 0x20 || c == 0x7f) && keep.find(c) == std::string::npos) c = '?';
  return s;
}

// Runs a program's main function; prints what it throws and returns 1.
template <class Fn>
int run_main(Fn fn) {
  try {
    return fn();
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "rescuekv: %s\n", without_controls(e.what(), "\n").c_str());
    return 1;
  }
}

}  // namespace rkv
