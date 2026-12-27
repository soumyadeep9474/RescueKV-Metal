// rescuekv_eval: quality of RescueKV against the FP16 cache, both run by this engine
// on the same inputs (phase 7).
//
//   rescuekv_eval ppl --model GGUF --text FILE [--tokens 32768] [--chunk 32] [--group 6]
//                    [--profiles k3-v3-rot-l2-5-int8-ctrk,...] [--out results] [--name eval_ppl]
//     One context: the first `tokens` tokens of FILE, run in chunks of `chunk`
//     tokens, every token after the first scored. The FP16 cache and up to
//     `group` RescueKV caches run in lockstep on each chunk, so KL(FP16 || RescueKV)
//     and top-1 agreement use the full next-token distributions. The FP16 pass
//     is repeated for each group; it is deterministic, which is checked. Rows
//     are written per group; a restarted run skips the groups already in the
//     CSV (delete it to start over).
//
//   rescuekv_eval tasks --model GGUF --text FILE [--ctx 16384,32768] [--samples 50] [--seed 1]
//                      [--profiles k3-v3-rot-l2-5-int8-ctrk] [--chains 1] [--hops 4] [--needles 4]
//                      [--max-new 96] [--out results/eval_tasks.csv] [--dump FILE]
//     Long-context retrieval. A sample is a document of consecutive lines of
//     FILE that fills a `ctx`-token cache, with facts inserted between lines
//     at random depths: chains of variable assignments as in RULER's variable
//     tracking (VAR A = 12345, VAR B = VAR A, ...) and key-value "special magic
//     numbers". The document is prefilled once per cache and two questions
//     follow it through save/restore, in RULER's wording with its answer
//     prefixes: all variables assigned a chain's number (multi-hop; right when
//     the answer names every variable of the chain, RULER's string_match_all)
//     and the number of one key (multi-needle; right when the answer's first
//     number is the key's). Greedy decoding with /no_think. Rows are appended
//     to the CSV and finished work is skipped, so a stopped run continues and
//     profiles can be added later. The FP16 cache always runs.
//
//   rescuekv_eval summary [--in results/eval_tasks.csv] [--out results/eval_tasks_summary.csv]
//     Per cell (context, task, profile): paired samples, accuracy of FP16 and
//     of the profile, the difference in points, the flips in both directions
//     and the exact McNemar p-value of the flips.
#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "allocator.h"
#include "bench_util.h"
#include "device.h"
#include "gguf.h"
#include "kv_cache.h"
#include "qwen3.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  for (std::string item; std::getline(ss, item, sep);)
    if (!item.empty()) v.push_back(item);
  return v;
}

// Exits the process when no forward has finished for `limit` seconds, so a
// GPU that stops making progress ends a long run with a message instead of
// stalling it.
class Watchdog {
 public:
  explicit Watchdog(double limit_s) : limit_(limit_s), last_(now_s()), th_([this] { loop(); }) {}
  ~Watchdog() {
    stop_ = true;
    th_.join();
  }
  void beat(const std::string& where) {
    std::lock_guard<std::mutex> g(m_);
    last_ = now_s();
    where_ = where;
  }
  void beat() {
    std::lock_guard<std::mutex> g(m_);
    last_ = now_s();
  }

 private:
  void loop() {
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
  double limit_;
  std::mutex m_;
  double last_;
  std::string where_ = "start";
  std::atomic<bool> stop_{false};
  std::thread th_;  // declared last: starts after the members it reads
};

std::string provenance_model(const GgufFile& f) {
  return "model " + f.path() + " (" + (f.has("general.name") ? f.str("general.name") : std::string("?")) + ")";
}

// ---- ppl ------------------------------------------------------------------------------------

// The FP16 reference of one chunk: logits, log-sum-exp and probabilities.
struct RefChunk {
  std::vector<float> logits;
  std::vector<double> p, lse;
};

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
    const double lse = mx + std::log(s);
    am[r] = static_cast<int32_t>(best);
    nll[r] = targets[r] >= 0 ? lse - b[targets[r]] : 0.0;
    kl[r] = dot + lse - ref.lse[r];
  });
}

struct Track {
  std::string spec, label;
  QuantProfile prof;
  std::unique_ptr<KvCache> cache;
  std::vector<double> nll, kl;
  std::vector<int32_t> argmax;
  double gpu_s = 0;
};

double quantile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(q * double(v.size() - 1) + 0.5))];
}

int run_ppl(const ArgList& args) {
  const std::string model_path = args.str("model", ""), text_path = args.str("text", "");
  const size_t N = static_cast<size_t>(args.num("tokens", 32768));
  const uint32_t chunk = static_cast<uint32_t>(args.num("chunk", 32));
  const size_t group = static_cast<size_t>(std::max(1L, args.num("group", 6)));
  const std::string list = args.str("profiles", "k3-v3-rot-l2-5-int8-ctrk");
  const std::string out_dir = args.str("out", "results"), name = args.str("name", "eval_ppl");
  args.check_used();
  if (model_path.empty() || text_path.empty()) fatal("ppl needs --model and --text");
  std::vector<std::string> specs;
  for (const std::string& s : split(list, ','))
    if (s != "fp16") specs.push_back(s);
  if (specs.empty()) fatal("--profiles names no RescueKV profile");

  Device dev;
  Allocator al(dev);
  GgufFile f(model_path);
  Qwen3 model(dev, al, f, chunk);
  Tokenizer tok(f);
  const std::string text = read_file(text_path);
  std::vector<int32_t> ids = tok.encode(text, false);
  if (ids.size() < N) fatal(text_path + " has only " + std::to_string(ids.size()) + " tokens");
  ids.resize(N);
  std::vector<int32_t> targets(N, -1);
  for (size_t i = 0; i + 1 < N; ++i) targets[i] = ids[i + 1];
  const ModelDims dims = model.cfg().dims();
  const uint32_t V = model.cfg().n_vocab;
  const size_t scored = N - 1;

  // Resume: groups whose profiles all have rows are skipped.
  std::set<std::string> have;
  {
    std::ifstream in(out_dir + "/" + name + ".csv");
    std::string line;
    bool header = true;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      if (header) {
        header = false;
        continue;
      }
      have.insert(line.substr(0, line.find(',')));
    }
  }
  const bool resume = !have.empty();
  const std::vector<std::string> prov = {
      "rescuekv_eval ppl, " + now_iso() + ", device " + dev.name(), provenance_model(f),
      "text " + text_path + " sha256 " + sha256_hex(text) + ", first " + std::to_string(N) + " tokens, chunks of " +
          std::to_string(chunk) + ", " + std::to_string(scored) + " tokens scored",
      "real caches (packed RescueKV, not fake quantization) at capacity " + std::to_string(N) +
          "; KL(FP16 || profile) in nats over the full vocabulary; top-1 = same argmax as FP16"};
  Csv csv(out_dir + "/" + name + ".csv", prov,
          "spec,profile,tokens_scored,ppl,delta_ppl_pct,top1_agree_pct,mean_kl,p99_kl,max_kl,k_rescued_pct,"
          "v_rescued_pct,k_overflow,v_overflow,cache_bytes,ratio_vs_fp16,gpu_s",
          resume);
  Csv bcsv(out_dir + "/" + name + "_by_position.csv", prov, "spec,first_token,last_token,ppl,mean_kl,top1_agree_pct",
           resume);

  Watchdog wd(900);
  std::vector<double> fp_nll0;  // FP16 pass of the first group run
  std::vector<int32_t> fp_am0;
  double fp_ppl = 0;
  bool fp_written = have.count("fp16") > 0;
  std::printf("\n%-30s %9s %8s %8s %9s %9s %8s %8s %8s %7s %7s\n", "profile", "ppl", "dppl%", "top1%", "mean KL",
              "p99 KL", "K resc%", "V resc%", "overflow", "ratio", "GPU s");
  for (size_t g0 = 0; g0 < specs.size(); g0 += group) {
    bool done = true;
    for (size_t j = g0; j < std::min(specs.size(), g0 + group); ++j) done = done && have.count(specs[j]) > 0;
    if (done) {
      std::printf("group %zu: already in %s/%s.csv\n", g0 / group + 1, out_dir.c_str(), name.c_str());
      continue;
    }
    std::vector<Track> tr(1 + std::min(group, specs.size() - g0));
    tr[0].spec = tr[0].label = "fp16";
    tr[0].cache = std::make_unique<Fp16Cache>(dev, al, dims, static_cast<uint32_t>(N));
    for (size_t j = 1; j < tr.size(); ++j) {
      Track& t = tr[j];
      t.spec = specs[g0 + j - 1];
      if (!parse_profile(t.spec, t.prof)) fatal("bad profile " + t.spec);
      t.label = t.prof.name();
      t.cache = std::make_unique<RescueKvCache>(dev, al, dims, static_cast<uint32_t>(N), t.prof, chunk);
    }
    if (al.total() > dev.max_working_set())
      fatal("this group needs " + std::to_string(al.total() / 1000000) + " MB of GPU memory; use a smaller --group");
    dev.commit_residency();
    for (Track& t : tr) {
      t.nll.assign(N, 0.0);
      t.kl.assign(N, 0.0);
      t.argmax.assign(N, -1);
    }
    RefChunk ref;
    const double t0 = now_s();
    for (size_t i = 0; i < N; i += chunk) {
      const uint32_t n = static_cast<uint32_t>(std::min<size_t>(chunk, N - i));
      for (size_t j = 0; j < tr.size(); ++j) {
        Track& t = tr[j];
        model.forward(*t.cache, ids.data() + i, n, n);
        t.gpu_s += model.gpu_ms() / 1000.0;
        if (j == 0) score_ref(model.logits(), n, V, targets.data() + i, ref, &t.nll[i], &t.argmax[i]);
        else score_vs_ref(model.logits(), n, V, targets.data() + i, ref, &t.nll[i], &t.argmax[i], &t.kl[i]);
      }
      wd.beat("ppl, token " + std::to_string(i));
      if ((i + n) % 4096 == 0 || i + n == N)
        std::fprintf(stderr, "  [group %zu] %zu/%zu tokens, %.0f s\n", g0 / group + 1, i + n, N, now_s() - t0);
    }
    if (fp_nll0.empty()) {
      fp_nll0.assign(tr[0].nll.begin(), tr[0].nll.end());
      fp_am0.assign(tr[0].argmax.begin(), tr[0].argmax.end());
    } else if (fp_nll0 != tr[0].nll || fp_am0 != tr[0].argmax) {
      fatal("the FP16 pass of group " + std::to_string(g0 / group + 1) + " differs from the first one");
    }
    {
      double sum = 0;
      for (size_t i = 0; i < scored; ++i) sum += tr[0].nll[i];
      fp_ppl = std::exp(sum / double(scored));
    }
    const uint64_t fp_bytes = tr[0].cache->allocated_bytes();
    for (size_t j = fp_written ? 1 : 0; j < tr.size(); ++j) {
      const Track& t = tr[j];
      double sum = 0, kl_sum = 0;
      size_t same = 0;
      for (size_t i = 0; i < scored; ++i) {
        sum += t.nll[i];
        kl_sum += t.kl[i];
        same += t.argmax[i] == tr[0].argmax[i];
      }
      const double ppl = std::exp(sum / double(scored));
      const std::vector<double> kls(t.kl.begin(), t.kl.begin() + scored);
      const double mean_kl = kl_sum / double(scored), p99 = quantile(kls, 0.99),
                   mx = *std::max_element(kls.begin(), kls.end());
      SealTotals tk, tv;
      if (j > 0) {
        const auto* d = static_cast<const RescueKvCache*>(t.cache.get());
        tk = d->totals(0);
        tv = d->totals(1);
      }
      const double kres = tk.sealed ? 100.0 * double(tk.rescued) / double(tk.sealed) : 0.0;
      const double vres = tv.sealed ? 100.0 * double(tv.rescued) / double(tv.sealed) : 0.0;
      const uint64_t bytes = t.cache->allocated_bytes();
      const double dppl = 100.0 * (ppl / fp_ppl - 1.0), agree = 100.0 * double(same) / double(scored),
                   ratio = double(fp_bytes) / double(bytes);
      std::printf("%-30s %9.4f %+8.3f %8.2f %9.5f %9.5f %8.3f %8.3f %8llu %7.3f %7.1f\n", t.label.c_str(), ppl, dppl,
                  agree, mean_kl, p99, kres, vres, (unsigned long long)(tk.overflow + tv.overflow), ratio, t.gpu_s);
      std::fflush(stdout);
      csv.row("%s,%s,%zu,%.6f,%.4f,%.4f,%.6f,%.6f,%.6f,%.4f,%.4f,%llu,%llu,%llu,%.4f,%.1f", t.spec.c_str(),
              t.label.c_str(), scored, ppl, dppl, agree, mean_kl, p99, mx, kres, vres, (unsigned long long)tk.overflow,
              (unsigned long long)tv.overflow, (unsigned long long)bytes, ratio, t.gpu_s);
      for (size_t b0 = 0; b0 < scored; b0 += 4096) {
        const size_t b1 = std::min(scored, b0 + 4096);
        double s = 0, k = 0;
        size_t a = 0;
        for (size_t i = b0; i < b1; ++i) {
          s += t.nll[i];
          k += t.kl[i];
          a += t.argmax[i] == tr[0].argmax[i];
        }
        const double m = double(b1 - b0);
        bcsv.row("%s,%zu,%zu,%.6f,%.6f,%.4f", t.spec.c_str(), b0 + 1, b1, std::exp(s / m), k / m, 100.0 * double(a) / m);
      }
    }
    fp_written = true;
  }
  std::printf("\nwrote %s/%s.csv\n", out_dir.c_str(), name.c_str());
  return 0;
}

// ---- tasks ----------------------------------------------------------------------------------

// splitmix64: the same numbers on every platform (std distributions are not).
class Rng {
 public:
  explicit Rng(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return static_cast<uint32_t>(next() % n); }
  double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }

 private:
  uint64_t s_;
};

uint64_t mix_seed(uint64_t base, uint64_t ctx, uint64_t sample) {
  Rng r(base ^ (ctx << 20) ^ (sample * 0x9e3779b97f4a7c15ull));
  r.next();
  return r.next();
}

const char* const kAdjectives[] = {
    "amber", "brisk", "calm", "dusty", "eager", "faint", "gentle", "hollow", "icy", "jolly", "keen", "lofty",
    "mellow", "narrow", "olive", "proud", "quiet", "rapid", "silent", "tidy", "upper", "vivid", "wary", "young",
    "bold", "crisp", "dark", "early", "fancy", "grand", "humble", "ivory", "lucky", "misty", "noble", "pale"};
const char* const kNouns[] = {
    "anchor", "badger", "canyon", "dolphin", "ember", "falcon", "garden", "harbor", "island", "jungle", "kettle",
    "lantern", "meadow", "needle", "orchard", "pebble", "quarry", "river", "saddle", "tunnel", "valley", "walrus",
    "willow", "beacon", "cactus", "desert", "engine", "forest", "glacier", "hammer", "lagoon", "marble", "nectar",
    "otter", "parrot", "rocket"};

// Facts per document.
// Facts per document. One chain of four hops is RULER's default for
// variable tracking.
struct TaskSpec {
  int chains = 1, hops = 4, needles = 4;
};

struct Sample {
  std::string doc;  // filler lines with the facts inserted
  std::string mh_value;               // multi-hop: the number a chain starts from
  std::vector<std::string> mh_vars;   // and every variable of that chain
  std::string mn_key, mn_answer;      // multi-needle: a key and its number
  uint32_t doc_tokens = 0;
};

class TaskGen {
 public:
  TaskGen(const Tokenizer& tok, const std::string& text) : tok_(tok), text_(text) {
    size_t a = 0;
    while (a < text.size()) {
      size_t b = text.find('\n', a);
      if (b == std::string::npos) b = text.size();
      lines_.push_back(text.substr(a, b - a) + "\n");
      a = b + 1;
    }
    // Sequential: the tokenizer's word cache is not thread-safe.
    tokens_.resize(lines_.size());
    for (size_t i = 0; i < lines_.size(); ++i) tokens_[i] = static_cast<uint32_t>(count(lines_[i]));
  }

  // A document of at most `budget` tokens.
  Sample make(const TaskSpec& ts, uint32_t budget, uint64_t seed) const {
    Rng r(seed);
    std::set<std::string> names;
    std::set<uint32_t> numbers;
    auto fresh_name = [&] {
      for (;;) {
        std::string s;
        for (int i = 0; i < 5; ++i) s += static_cast<char>('A' + r.below(26));
        if (!names.count(s) && text_.find(s) == std::string::npos) {
          names.insert(s);
          return s;
        }
      }
    };
    auto fresh_number = [&](uint32_t lo, uint32_t hi) {
      for (;;) {
        const uint32_t v = lo + r.below(hi - lo + 1);
        if (numbers.insert(v).second) return v;
      }
    };
    struct Fact {
      double depth;
      std::string line;
    };
    std::vector<Fact> facts;
    std::vector<std::vector<std::string>> vars(ts.chains);
    std::vector<uint32_t> value(ts.chains);
    for (int c = 0; c < ts.chains; ++c) {
      value[c] = fresh_number(10000, 99999);
      std::vector<double> d(ts.hops + 1);
      for (double& x : d) x = 0.05 + 0.9 * r.unit();
      std::sort(d.begin(), d.end());
      vars[c].push_back(fresh_name());
      facts.push_back({d[0], "VAR " + vars[c][0] + " = " + std::to_string(value[c]) + ".\n"});
      for (int h = 1; h <= ts.hops; ++h) {
        vars[c].push_back(fresh_name());
        facts.push_back({d[h], "VAR " + vars[c][h] + " = VAR " + vars[c][h - 1] + ".\n"});
      }
    }
    std::set<std::string> keys;
    std::vector<std::string> key(ts.needles);
    std::vector<uint32_t> kval(ts.needles);
    for (int k = 0; k < ts.needles; ++k) {
      do {
        key[k] = std::string(kAdjectives[r.below(std::size(kAdjectives))]) + "-" + kNouns[r.below(std::size(kNouns))];
      } while (!keys.insert(key[k]).second);
      kval[k] = fresh_number(1000000, 9999999);
      facts.push_back({0.05 + 0.9 * r.unit(),
                       "One of the special magic numbers for " + key[k] + " is: " + std::to_string(kval[k]) + ".\n"});
    }
    std::stable_sort(facts.begin(), facts.end(), [](const Fact& a, const Fact& b) { return a.depth < b.depth; });
    const uint32_t ask_chain = r.below(ts.chains), ask_key = r.below(ts.needles);
    const uint32_t start = r.below(static_cast<uint32_t>(lines_.size()));

    size_t fact_tokens = 0;
    for (const Fact& x : facts) fact_tokens += count(x.line);
    size_t n_lines = 0, total = fact_tokens;
    while (total + tokens_[(start + n_lines) % lines_.size()] <= budget) total += tokens_[(start + n_lines++) % lines_.size()];
    Sample s;
    for (;;) {
      s.doc.clear();
      size_t next_fact = 0;
      for (size_t i = 0; i < n_lines; ++i) {
        while (next_fact < facts.size() && static_cast<size_t>(facts[next_fact].depth * double(n_lines)) <= i)
          s.doc += facts[next_fact++].line;
        s.doc += lines_[(start + i) % lines_.size()];
      }
      while (next_fact < facts.size()) s.doc += facts[next_fact++].line;
      s.doc_tokens = static_cast<uint32_t>(count(s.doc));
      if (s.doc_tokens <= budget) break;
      n_lines -= std::min(n_lines, size_t(s.doc_tokens - budget) / 8 + 1);
    }
    s.mh_value = std::to_string(value[ask_chain]);
    s.mh_vars = vars[ask_chain];
    s.mn_key = key[ask_key];
    s.mn_answer = std::to_string(kval[ask_key]);
    return s;
  }

 private:
  size_t count(const std::string& t) const { return tok_.encode(t, false).size(); }
  const Tokenizer& tok_;
  const std::string& text_;
  std::vector<std::string> lines_;
  std::vector<uint32_t> tokens_;
};

// The prompts follow RULER's variable-tracking and needle templates,
// including its answer prefixes in the assistant turn.
const char kIntro[] =
    "<|im_start|>user\nMemorize and track the chains of variable assignment hidden in the following text. Some special "
    "magic numbers are hidden in it too. I will quiz you about them afterwards.\n\n";
const char kTurn[] = " /no_think<|im_end|>\n<|im_start|>assistant\n";

std::string mh_question(const Sample& s) {
  return "Question: Find all variables that are assigned the value " + s.mh_value + " in the text above." + kTurn +
         "According to the chain(s) of variable assignment in the text above, " + std::to_string(s.mh_vars.size()) +
         " variables are assigned the value " + s.mh_value + ", they are:";
}
std::string mn_question(const Sample& s) {
  return "Question: What is the special magic number for " + s.mn_key + " mentioned in the text above?" + kTurn +
         "The special magic number for " + s.mn_key + " mentioned in the text above is";
}

// Words of five capital letters in a reply (variable names).
std::set<std::string> names_in(const std::string& s) {
  std::set<std::string> out;
  for (size_t i = 0; i < s.size();) {
    size_t j = i;
    while (j < s.size() && s[j] >= 'A' && s[j] <= 'Z') ++j;
    if (j - i == 5 && (i == 0 || !std::isalpha(static_cast<unsigned char>(s[i - 1]))) &&
        (j == s.size() || !std::isalpha(static_cast<unsigned char>(s[j]))))
      out.insert(s.substr(i, 5));
    i = j > i ? j : i + 1;
  }
  return out;
}

// The first number in a reply, with thousands separators dropped.
std::string first_number(const std::string& s) {
  std::string d;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c >= '0' && c <= '9') d += c;
    else if (!d.empty() && c == ',' && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9') continue;
    else if (!d.empty()) break;
  }
  return d;
}

std::string csv_safe(const std::string& s, size_t max_len = 60) {
  std::string o;
  for (char c : s) {
    if (o.size() >= max_len) break;
    o += (c == ',' || c == '\n' || c == '\r' || c == '"') ? ' ' : c;
  }
  return o;
}

struct Row {
  uint32_t ctx = 0, sample = 0;
  std::string config, task;
  bool correct = false;
};

std::vector<Row> read_rows(const std::string& path) {
  std::vector<Row> rows;
  std::ifstream in(path);
  std::string line;
  bool header = true;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (header) {
      header = false;
      continue;
    }
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string x; std::getline(ss, x, ',');) f.push_back(x);
    if (f.size() < 8) continue;
    Row r;
    r.ctx = static_cast<uint32_t>(std::stoul(f[0]));
    r.sample = static_cast<uint32_t>(std::stoul(f[1]));
    r.config = f[3];
    r.task = f[4];
    r.correct = f[7] == "1";
    rows.push_back(r);
  }
  return rows;
}

double run_tokens(Qwen3& model, KvCache& cache, const std::vector<int32_t>& ids, bool last_logits, Watchdog& wd,
                      double& gpu_s) {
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

std::string generate(Qwen3& model, KvCache& cache, const Tokenizer& tok, int max_new, Watchdog& wd) {
  const uint32_t V = model.cfg().n_vocab;
  std::string out;
  for (int k = 0; k < max_new; ++k) {
    const int32_t id = Sampler::argmax(model.logits(), V);
    if (tok.is_eog(id)) break;
    out += tok.piece(id);
    if (k + 1 == max_new || cache.length() + 1 > cache.capacity()) break;
    model.forward(cache, &id, 1, 1);
    wd.beat();
  }
  return out;
}

int run_summary(const std::string& in, const std::string& out);

int run_tasks(const ArgList& args) {
  const std::string model_path = args.str("model", ""), text_path = args.str("text", "");
  std::vector<uint32_t> ctxs;
  for (const std::string& s : split(args.str("ctx", "16384,32768"), ',')) ctxs.push_back(std::stoul(s));
  const uint32_t samples = static_cast<uint32_t>(args.num("samples", 50));
  const uint64_t seed = static_cast<uint64_t>(args.num("seed", 1));
  const int max_new = static_cast<int>(args.num("max-new", 96));
  const std::string list = args.str("profiles", "k3-v3-rot-l2-5-int8-ctrk");
  const std::string out = args.str("out", "results/eval_tasks.csv");
  const std::string dump = args.str("dump", "");
  TaskSpec ts;
  ts.chains = static_cast<int>(args.num("chains", ts.chains));
  ts.hops = static_cast<int>(args.num("hops", ts.hops));
  ts.needles = static_cast<int>(args.num("needles", ts.needles));
  args.check_used();
  if (ts.chains < 1 || ts.hops < 1 || ts.needles < 1) fatal("--chains, --hops and --needles must be at least 1");
  if (model_path.empty() || text_path.empty()) fatal("tasks needs --model and --text");
  std::vector<std::string> configs = {"fp16"};
  for (const std::string& s : split(list, ','))
    if (s != "fp16" && s != "none") configs.push_back(s);

  Device dev;
  Allocator al(dev);
  GgufFile f(model_path);
  Qwen3 model(dev, al, f, 512);
  Tokenizer tok(f);
  const std::string text = read_file(text_path);
  const TaskGen gen(tok, text);
  const ModelDims dims = model.cfg().dims();

  std::set<std::string> done;
  for (const Row& r : read_rows(out))
    done.insert(std::to_string(r.ctx) + "|" + std::to_string(r.sample) + "|" + r.config + "|" + r.task);
  Csv csv(out,
          {"rescuekv_eval tasks, " + now_iso() + ", device " + dev.name(), provenance_model(f),
           "filler " + text_path + " sha256 " + sha256_hex(text) + ", base seed " + std::to_string(seed),
           std::to_string(ts.chains) + " chains of " + std::to_string(ts.hops) + " hops and " + std::to_string(ts.needles) +
               " needles per document; greedy decoding, /no_think, at most " + std::to_string(max_new) + " new tokens",
           "multihop: correct when the answer names every variable of the chain; multineedle: when its first number is the "
           "expected one"},
          "ctx,sample,seed,config,task,expected,answer,correct,context_tokens,question_tokens,prefill_s,prefill_gpu_s,"
          "k_rescued_pct,v_rescued_pct,overflow,cache_bytes",
          true);
  Watchdog wd(900);
  const size_t intro_tokens = tok.encode(kIntro).size();
  for (uint32_t ctx : ctxs) {
    std::vector<std::unique_ptr<KvCache>> caches;
    for (const std::string& c : configs) {
      QuantProfile p;
      if (!parse_profile(c, p)) caches.push_back(std::make_unique<Fp16Cache>(dev, al, dims, ctx));
      else caches.push_back(std::make_unique<RescueKvCache>(dev, al, dims, ctx, p, model.max_chunk()));
    }
    if (al.total() > dev.max_working_set()) fatal("the caches for ctx " + std::to_string(ctx) + " do not fit in GPU memory");
    dev.commit_residency();
    // Room after the document: the longest question and the answer.
    const uint32_t budget = ctx - static_cast<uint32_t>(intro_tokens) - 128 - static_cast<uint32_t>(max_new);
    for (uint32_t s = 0; s < samples; ++s) {
      const std::string key = std::to_string(ctx) + "|" + std::to_string(s) + "|";
      bool all_done = true;
      for (const std::string& c : configs)
        all_done = all_done && done.count(key + c + "|multihop") && done.count(key + c + "|multineedle");
      if (all_done) continue;
      const uint64_t sseed = mix_seed(seed, ctx, s);
      const Sample smp = gen.make(ts, budget, sseed);
      const std::vector<int32_t> ctx_ids = tok.encode(kIntro + smp.doc + "\n");
      const std::vector<int32_t> q_ids[2] = {tok.encode(mh_question(smp)), tok.encode(mn_question(smp))};
      const char* task_name[2] = {"multihop", "multineedle"};
      std::string chain;
      for (const std::string& v : smp.mh_vars) chain += (chain.empty() ? "" : " ") + v;
      const std::string expected[2] = {chain, smp.mn_answer};
      for (const auto& q : q_ids)
        if (ctx_ids.size() + q.size() + max_new > ctx) fatal("sample does not fit its context (generator bug)");
      if (!dump.empty() && s == 0 && ctx == ctxs[0]) {
        std::ofstream o(dump);
        o << kIntro << smp.doc << "\n" << mh_question(smp) << "\n[expected " << chain << "]\n"
          << mn_question(smp) << "\n[expected " << smp.mn_answer << "]\n";
      }
      std::printf("ctx %u sample %2u (%zu context tokens):", ctx, s, ctx_ids.size());
      std::fflush(stdout);
      for (size_t c = 0; c < configs.size(); ++c) {
        if (done.count(key + configs[c] + "|multihop") && done.count(key + configs[c] + "|multineedle")) continue;
        KvCache& cache = *caches[c];
        cache.reset();
        wd.beat("ctx " + std::to_string(ctx) + " sample " + std::to_string(s) + " " + configs[c]);
        double gpu_s = 0;
        const double wall = run_tokens(model, cache, ctx_ids, false, wd, gpu_s);
        SealTotals tk, tv;
        if (auto* d = dynamic_cast<RescueKvCache*>(&cache)) {
          tk = d->totals(0);
          tv = d->totals(1);
        }
        const std::vector<uint8_t> state = cache.save();
        std::printf(" | %s", configs[c].c_str());
        for (int t = 0; t < 2; ++t) {
          if (t > 0) cache.restore(state);
          double qgpu = 0;
          run_tokens(model, cache, q_ids[t], true, wd, qgpu);
          const std::string answer = generate(model, cache, tok, max_new, wd);
          bool ok = false;
          if (t == 1) {
            ok = first_number(answer) == expected[t];
          } else {
            const std::set<std::string> got = names_in(answer);
            ok = std::all_of(smp.mh_vars.begin(), smp.mh_vars.end(), [&](const std::string& v) { return got.count(v) > 0; });
          }
          std::printf(" %s %s", t == 0 ? "MH" : "MN", ok ? "ok" : "x");
          csv.row("%u,%u,%llu,%s,%s,%s,%s,%d,%zu,%zu,%.2f,%.2f,%.4f,%.4f,%llu,%llu", ctx, s, (unsigned long long)sseed,
                  configs[c].c_str(), task_name[t], expected[t].c_str(), csv_safe(answer, 200).c_str(), ok ? 1 : 0,
                  ctx_ids.size(), q_ids[t].size(), wall, gpu_s, tk.sealed ? 100.0 * double(tk.rescued) / double(tk.sealed) : 0.0,
                  tv.sealed ? 100.0 * double(tv.rescued) / double(tv.sealed) : 0.0,
                  (unsigned long long)(tk.overflow + tv.overflow), (unsigned long long)cache.allocated_bytes());
        }
        std::printf(" (%.0f s)", wall);
        std::fflush(stdout);
      }
      std::printf("\n");
    }
  }
  const std::string summary = out.size() > 4 ? out.substr(0, out.size() - 4) + "_summary.csv" : out + "_summary.csv";
  return run_summary(out, summary);
}

// Two-sided exact McNemar test: the flips as a binomial with p = 1/2.
double mcnemar_p(uint32_t b, uint32_t c) {
  const uint32_t n = b + c, k = std::min(b, c);
  if (n == 0) return 1.0;
  double tail = 0;
  for (uint32_t i = 0; i <= k; ++i) tail += std::exp(std::lgamma(n + 1.0) - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0) - n * std::log(2.0));
  return std::min(1.0, 2.0 * tail);
}

int run_summary(const std::string& in, const std::string& out) {
  const std::vector<Row> rows = read_rows(in);
  // (ctx, task) -> config -> sample -> correct
  std::map<std::pair<uint32_t, std::string>, std::map<std::string, std::map<uint32_t, bool>>> cells;
  for (const Row& r : rows) cells[{r.ctx, r.task}][r.config][r.sample] = r.correct;
  Csv csv(out, {"rescuekv_eval summary of " + in + ", " + now_iso(),
                "lost = FP16 right and the profile wrong; gained = the reverse; delta in points; "
                "gate: delta >= -3 points"},
          "ctx,task,config,paired,fp16_correct,config_correct,fp16_acc_pct,config_acc_pct,delta_points,lost,gained,"
          "mcnemar_p,within_3_points");
  std::printf("\n%6s %-12s %-28s %6s %8s %8s %7s %5s %6s %9s\n", "ctx", "task", "profile", "paired", "FP16 %", "prof %",
              "delta", "lost", "gained", "McNemar p");
  for (const auto& [cell, by_cfg] : cells) {
    const auto fp = by_cfg.find("fp16");
    if (fp == by_cfg.end()) continue;
    for (const auto& [cfg, by_sample] : by_cfg) {
      if (cfg == "fp16") continue;
      uint32_t n = 0, a = 0, b = 0, lost = 0, gained = 0;
      for (const auto& [s, ok] : by_sample) {
        const auto it = fp->second.find(s);
        if (it == fp->second.end()) continue;
        ++n;
        a += it->second;
        b += ok;
        lost += it->second && !ok;
        gained += !it->second && ok;
      }
      if (n == 0) continue;
      const double fa = 100.0 * a / n, pa = 100.0 * b / n, d = pa - fa, p = mcnemar_p(lost, gained);
      std::printf("%6u %-12s %-28s %6u %8.1f %8.1f %+7.1f %5u %6u %9.3f\n", cell.first, cell.second.c_str(), cfg.c_str(),
                  n, fa, pa, d, lost, gained, p);
      csv.row("%u,%s,%s,%u,%u,%u,%.1f,%.1f,%.1f,%u,%u,%.4f,%s", cell.first, cell.second.c_str(), cfg.c_str(), n, a, b, fa,
              pa, d, lost, gained, p, d >= -3.0 ? "yes" : "no");
    }
  }
  std::printf("\nwrote %s\n", out.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: rescuekv_eval ppl --model GGUF --text FILE [--tokens 32768] [--chunk 32] [--group 6] "
                 "[--profiles LIST] [--out DIR] [--name NAME]\n"
                 "       rescuekv_eval tasks --model GGUF --text FILE [--ctx 16384,32768] [--samples 50] [--seed 1] "
                 "[--profiles LIST] [--out FILE.csv] [--dump FILE]\n"
                 "       rescuekv_eval summary [--in FILE.csv] [--out FILE.csv]\n");
    return 2;
  }
  const std::string mode = argv[1];
  const ArgList args(argc, argv, 2);
  const KeepAwake awake("rescuekv_eval " + mode, false);
  if (mode == "ppl") return run_ppl(args);
  if (mode == "tasks") return run_tasks(args);
  if (mode == "summary") {
    const std::string in = args.str("in", "results/eval_tasks.csv");
    const std::string out = args.str("out", in.substr(0, in.size() - 4) + "_summary.csv");
    args.check_used();
    return run_summary(in, out);
  }
  fatal("unknown mode " + mode);
}
