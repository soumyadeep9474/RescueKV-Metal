#include "evaluation.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "error.h"
#include "lab_cache.h"
#include "qwen3.h"
#include "tokenizer.h"

namespace rkv::bench {

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

Watchdog::~Watchdog() {
  stop_ = true;
  th_.join();
}

void Watchdog::beat(const std::string& where) {
  std::lock_guard<std::mutex> g(m_);
  last_ = now_s();
  where_ = where;
}

void Watchdog::beat() {
  std::lock_guard<std::mutex> g(m_);
  last_ = now_s();
}

void Watchdog::loop() {
  while (!stop_) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    std::lock_guard<std::mutex> g(m_);
    if (now_s() - last_ > limit_) {
      std::fprintf(stderr, "\nwatchdog: no forward finished for %.0f s (%s); exiting\n", limit_, where_.c_str());
      std::fflush(stderr);
      std::_Exit(3);
    }
  }
}

SealTotals checked_totals(const KvCache& cache, int stream) {
  if (const auto* lab = dynamic_cast<const LabCache*>(&cache)) return lab->totals(stream);
  const auto* d = dynamic_cast<const RescueKvCache*>(&cache);
  if (!d) return {};
  const SealTotals t = d->totals(stream);
  if (t.nonfinite > 0) fatal(d->describe() + ": the cache holds " + std::to_string(t.nonfinite) + " vectors with a NaN or an infinity");
  return t;
}

void score_ref(const float* x, uint32_t n, uint32_t V, const int32_t* targets, RefChunk& ref, double* nll, int32_t* am) {
  ref.logits.assign(x, x + size_t(n) * V);
  ref.p.resize(size_t(n) * V);
  ref.lse.resize(n);
  parallel_for(n, [&](size_t r) {
    const float* a = x + r * V;
    size_t best = 0;
    for (size_t i = 1; i < V; ++i)
      if (a[i] > a[best]) best = i;
    const double mx = a[best];
    double s = 0;
    for (size_t i = 0; i < V; ++i) s += std::exp(double(a[i]) - mx);
    if (!std::isfinite(s)) fatal("the FP16 logits hold a NaN or an infinity");
    const double lse = mx + std::log(s);
    double* p = &ref.p[r * V];
    for (size_t i = 0; i < V; ++i) p[i] = std::exp(double(a[i]) - lse);
    ref.lse[r] = lse;
    am[r] = static_cast<int32_t>(best);
    nll[r] = targets[r] >= 0 ? lse - a[targets[r]] : 0.0;
  });
}

// KL(P || Q) = sum_i p_i (a_i - b_i) + lse(b) - lse(a), P = softmax(a) the
// FP16 distribution and Q = softmax(b).
void score_vs_ref(const float* x, uint32_t n, uint32_t V, const int32_t* targets, const RefChunk& ref, double* nll,
                  int32_t* am, double* kl) {
  parallel_for(n, [&](size_t r) {
    const float* b = x + r * V;
    const float* a = &ref.logits[r * V];
    const double* p = &ref.p[r * V];
    size_t best = 0;
    for (size_t i = 1; i < V; ++i)
      if (b[i] > b[best]) best = i;
    const double mx = b[best];
    double s = 0, dot = 0;
    for (size_t i = 0; i < V; ++i) {
      s += std::exp(double(b[i]) - mx);
      dot += p[i] * (double(a[i]) - double(b[i]));
    }
    if (!std::isfinite(s)) fatal("the logits of a RescueKV cache hold a NaN or an infinity");
    const double lse = mx + std::log(s);
    am[r] = static_cast<int32_t>(best);
    nll[r] = targets[r] >= 0 ? lse - b[targets[r]] : 0.0;
    kl[r] = dot + lse - ref.lse[r];
  });
}

double run_tokens(Qwen3& model, KvCache& cache, const std::vector<int32_t>& ids, bool last_logits, Watchdog& wd, double& gpu_s) {
  const double t0 = now_s();
  for (size_t i = 0; i < ids.size(); i += model.max_chunk()) {
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(model.max_chunk(), ids.size() - i));
    const bool last = i + n == ids.size();
    model.forward(cache, ids.data() + i, n, last && last_logits ? 1 : 0);
    gpu_s += model.gpu_ms() / 1000.0;
    wd.beat();
  }
  return now_s() - t0;
}

Reply generate(Qwen3& model, KvCache& cache, const Tokenizer& tok, int max_new, Sampler& sampler, Watchdog& wd) {
  Reply out;
  for (int k = 0; k < max_new; ++k) {
    const int32_t id = sampler.sample(model.logits(), model.cfg().n_vocab);
    if (tok.is_eog(id)) break;
    out.text += tok.piece(id);
    out.ids.push_back(id);
    if (k + 1 == max_new || cache.length() + 1 > cache.capacity()) break;
    model.forward(cache, &id, 1, 1);
    wd.beat();
  }
  return out;
}

std::string csv_safe(const std::string& s, size_t max_len) {
  std::string o;
  for (char c : s) {
    if (o.size() >= max_len) break;
    o += (c == ',' || c == '\n' || c == '\r' || c == '"') ? ' ' : c;
  }
  return o;
}

}  // namespace rkv::bench
