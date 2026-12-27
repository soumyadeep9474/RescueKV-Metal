// Helpers shared by the benchmark and evaluation programs.
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "kv_cache.h"

namespace rkv::bench {

std::string read_file(const std::string& path);
std::string sha256_hex(const std::string& data);
std::string now_iso();

// Conditions of a timing run, for CSV provenance: the power source (pmset),
// "AC Power" or "Battery Power"; Low Power Mode; the OS thermal state
// (nominal, fair, serious, critical).
std::string power_source();
bool low_power_mode();
std::string thermal_state();
std::string run_conditions();  // the three in one line, and what KeepAwake holds

// Holds a user-initiated NSProcessInfo activity while it lives, so macOS does
// not idle-sleep in the middle of a run. With display = true it also keeps the
// display on, so the Mac stays fully awake while timing: a Mac that sleeps
// pauses the run, and in a background wake with the display off (Power Nap)
// its GPU runs at about half speed.
class KeepAwake {
 public:
  KeepAwake(const std::string& reason, bool display);
  ~KeepAwake();
  KeepAwake(const KeepAwake&) = delete;
  KeepAwake& operator=(const KeepAwake&) = delete;

 private:
  NS::Object* activity_ = nullptr;
};

// Runs fn(i) for i in [0, n) on all CPU cores.
void parallel_for(size_t n, const std::function<void(size_t)>& fn);

struct RowScore {
  double nll = 0;      // -log softmax(row)[target]
  int32_t argmax = 0;
};
// Scores rows of logits [rows][V] against targets (target < 0: nll left 0).
void score_rows(const float* logits, size_t rows, size_t V, const int32_t* targets, RowScore* out);

// Profile specs: "fp16", or dash-separated fields such as k3-v3-rot-l2-2.5:
// k<bits>[lm], v<bits>[lm] (lm: Lloyd-Max levels, bits 16 keeps the stream),
// rot | norot, a trigger none | l2 | norm | rand, the rescue budget in
// percent, optionally int8 (INT8 pool rows) and ctr | ctrk | ctrv (per-head
// mean subtraction, an experiment outside the spec). Returns false for "fp16".
bool parse_profile(const std::string& spec, QuantProfile& out);

// A CSV file with '#' comment lines for provenance, then a header row. With
// append, an existing non-empty file is extended without a new header.
class Csv {
 public:
  Csv(const std::string& path, const std::vector<std::string>& comments, const std::string& header,
      bool append = false);
  ~Csv();
  Csv(const Csv&) = delete;
  Csv& operator=(const Csv&) = delete;
  void row(const char* fmt, ...) __attribute__((format(printf, 2, 3)));

 private:
  FILE* f_ = nullptr;
};

// Arguments as --name value pairs and bare --flags.
class ArgList {
 public:
  ArgList(int argc, char** argv, int first);
  std::string str(const std::string& name, const std::string& def) const;
  long num(const std::string& name, long def) const;
  double real(const std::string& name, double def) const;
  bool flag(const std::string& name) const;
  void check_used() const;  // fails on an argument nobody asked for

 private:
  std::vector<std::pair<std::string, std::string>> kv_;
  mutable std::vector<bool> used_;
};

}  // namespace rkv::bench
