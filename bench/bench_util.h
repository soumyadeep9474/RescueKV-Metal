// Helpers shared by the benchmark and evaluation programs that need no Mac:
// arguments, result files, profile specs and scoring.
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "cache_config.h"
#include "parse_num.h"

namespace rkv::bench {

std::string read_file(const std::string& path);
std::string now_iso();
std::string base_name(const std::string& path);  // the file name without its folders

// Runs fn(i) for i in [0, n) on all CPU cores; rethrows the first exception.
void parallel_for(size_t n, const std::function<void(size_t)>& fn);

struct RowScore {
  double nll = 0;      // -log softmax(row)[target]
  int32_t argmax = 0;
};
// Scores rows of logits [rows][V] against targets (target < 0: nll left 0).
// Fails on a NaN or an infinite largest logit.
void score_rows(const float* logits, size_t rows, size_t V, const int32_t* targets, RowScore* out);

// Profile specs: "fp16", for which it returns false, or the name of a
// RescueKV profile (profile_by_name). 16 bits leave a stream as it is.
bool parse_profile(const std::string& spec, QuantProfile& out);
// Fails unless every item is such a spec. For before a results file is made.
void check_profiles(const std::vector<std::string>& specs);

// Tokens per row of the NAME_units.csv files of `rescuekv_eval ppl`.
constexpr size_t kUnitTokens = 128;

// A results file: '#' lines for provenance, a header row, then rows. A file is
// never overwritten. The path must be new, unless `resume` is set: then rows
// are added to an existing file, but only if it was made with the same key
// (everything that affects a result, kept in its "# key: " line) and the same
// header, so two experiments cannot end up in one file.
class Csv {
 public:
  Csv(const std::string& path, const std::string& key, const std::vector<std::string>& comments,
      const std::string& header, bool resume = false);
  ~Csv();
  Csv(const Csv&) = delete;
  Csv& operator=(const Csv&) = delete;
  void row(const char* fmt, ...) __attribute__((format(printf, 2, 3)));

 private:
  FILE* f_ = nullptr;
  std::string path_;
};
// The rows of such a file, split at commas (no field holds one). Empty if the
// file does not exist; fails on a row whose length differs from the header's.
std::vector<std::vector<std::string>> read_rows(const std::string& path);

// Arguments as --name value pairs and bare --flags. Each may be given once.
class ArgList {
 public:
  ArgList(int argc, char** argv, int first);
  std::string str(const std::string& name, const std::string& def) const;
  std::string need(const std::string& name) const;  // fails if absent or empty
  long num(const std::string& name, long def, long lo, long hi) const;
  std::vector<uint32_t> nums(const std::string& name, const std::string& def, uint32_t lo, uint32_t hi) const;
  bool flag(const std::string& name) const;
  void check_used() const;  // fails on an argument nobody asked for

 private:
  std::vector<std::pair<std::string, std::string>> kv_;
  mutable std::vector<bool> used_;
};

}  // namespace rkv::bench
