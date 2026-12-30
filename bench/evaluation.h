// What the evaluation modes of rescuekv_eval share: running tokens through a
// cache, greedy or sampled replies, and scoring logits against those of the
// FP16 cache.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bench_util.h"
#include "kv_cache.h"
#include "sampler.h"

namespace rkv {
class Qwen3;
class Tokenizer;
}

namespace rkv::bench {

double now_s();

// Exits the process when no forward has finished for `limit` seconds, so a
// GPU that stops making progress ends a long run with a message instead of
// stalling it.
class Watchdog {
 public:
  explicit Watchdog(double limit_s) : limit_(limit_s), last_(now_s()), th_([this] { loop(); }) {}
  ~Watchdog();
  void beat(const std::string& where);
  void beat();

 private:
  void loop();
  double limit_;
  std::mutex m_;
  double last_;
  std::string where_ = "start";
  std::atomic<bool> stop_{false};
  std::thread th_;  // declared last: starts after the members it reads
};

// The seal counters of a cache; fails if it holds a NaN or an infinity, which
// no result may.
SealTotals checked_totals(const KvCache& cache, int stream);

// The FP16 reference of one chunk: logits, log-sum-exp and probabilities.
struct RefChunk {
  std::vector<float> logits;
  std::vector<double> p, lse;
};
// Scores the FP16 logits x [n][V] and keeps them in `ref`. Per row: the
// negative log-likelihood of its target (0 without one, target < 0) and the argmax.
void score_ref(const float* x, uint32_t n, uint32_t V, const int32_t* targets, RefChunk& ref, double* nll, int32_t* am);
// The same for another cache's logits of the same tokens, and KL(FP16 || cache).
void score_vs_ref(const float* x, uint32_t n, uint32_t V, const int32_t* targets, const RefChunk& ref, double* nll,
                  int32_t* am, double* kl);

// Runs `ids` in chunks after what the cache holds, with the logits of the last
// token if asked for. Returns the seconds it took and adds to the GPU seconds.
double run_tokens(Qwen3& model, KvCache& cache, const std::vector<int32_t>& ids, bool last_logits, Watchdog& wd, double& gpu_s);

// Continues from the logits of the last forward until the model ends its turn,
// `max_new` tokens were made or the cache is full.
struct Reply {
  std::string text;
  std::vector<int32_t> ids;
};
Reply generate(Qwen3& model, KvCache& cache, const Tokenizer& tok, int max_new, Sampler& sampler, Watchdog& wd);

// A field of a results file: no commas, quotes or line breaks, at most max_len bytes.
std::string csv_safe(const std::string& s, size_t max_len);

// Modes that live in files of their own (suite.cpp, compare.cpp).
int run_suite(const ArgList& args);
int run_verdicts(const ArgList& args);
int run_compare(const ArgList& args);

}  // namespace rkv::bench
