// Command-line options of the rescuekv program.
#pragma once

#include <string>
#include <vector>

#include "cache_config.h"
#include "error.h"
#include "sampler.h"

namespace rkv {

struct Options {
  std::string model, prompt, system;
  std::string prompt_file;  // instead of prompt; "-" is standard input
  std::string load_cache, save_cache;  // files, saved_cache.h
  std::string cache = "rescuekv";
  uint32_t draft = 0;  // with the FP16 cache: tokens that a RescueKV cache guesses ahead, 0 for none
  uint32_t ctx = 4096;
  uint32_t n_predict = 256;
  bool chat = false;  // read more messages from standard input, one per line
  bool raw = false;
  bool stats = false;
  bool help = false;
  SamplerConfig sampling;
  // RescueKV profile. The defaults: the profile chosen in phase 4 (K3/V3,
  // rotation, L2 rescue, centered Keys), with the pool of DECISIONS.md D14,
  // 5% of tokens in INT8 rows, which takes the memory of a 2.5% FP16 pool.
  QuantProfile profile = default_profile();
  static QuantProfile default_profile();
};

// A wrong command line; the program prints the usage text with it.
class UsageError : public Error {
 public:
  using Error::Error;
};

// Fails with UsageError on an unknown option, a missing value, or a number
// that is malformed or out of range.
Options parse_options(const std::vector<std::string>& args);
const char* usage_text();

}  // namespace rkv
