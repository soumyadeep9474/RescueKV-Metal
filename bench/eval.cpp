// rescuekv_eval: quality of RescueKV against the FP16 cache, both run by this engine
// on the same inputs. The modes suite and verdicts are in suite.cpp, compare
// is in compare.cpp.
//
// A results file is never overwritten. A stopped run continues when it is
// started again with the same file, but only if everything that affects a
// result is the same: the model, the text, the settings, the seed and the
// engine (the "# key:" line of the file). Otherwise it is refused.
//
//   rescuekv_eval ppl --model GGUF --text FILE --name NAME [--tokens 32768] [--chunk 32] [--group 8]
//                    [--capacity 0] [--profiles k3-v3-rot-l2-5-int8-ctrk,...] [--worst 0] [--out results]
//     One context: the first `tokens` tokens of FILE, run in chunks of `chunk`
//     tokens, every token after the first scored. The caches have room for
//     `capacity` tokens, or if it is 0 just for these. The FP16 cache and as many
//     others as fit in GPU memory, at most `group`, run in lockstep on each
//     chunk, so KL(FP16 || other) and top-1 agreement use the full next-token
//     distributions. The FP16 pass is repeated for each group; it is
//     deterministic, which is checked. Rows are written per group; a restarted
//     run skips the profiles already in the CSV. NAME_units.csv keeps the sums
//     of every 128 tokens, for `compare`. With --worst, NAME_worst.csv lists
//     that many tokens of every profile, those with the largest KL, with the
//     text before them. A profile is a RescueKV profile or an experiment on the
//     FP16 cache, "lab:..." (lab_profile.h), such as other published methods at
//     the same size.
//
//   rescuekv_eval tasks --model GGUF --text FILE --out FILE.csv [--ctx 16384,32768] [--samples 50] [--seed 1]
//                      [--profiles k3-v3-rot-l2-5-int8-ctrk] [--chains 1] [--hops 4] [--needles 4]
//                      [--max-new 96] [--dump FILE]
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
//     profiles can be added later. The FP16 cache always runs. The document is
//     encoded as text, so nothing in it can be a control token.
//
//   rescuekv_eval summary --in FILE.csv --out FILE.csv
//     Per cell (context, task, profile): paired samples, accuracy of FP16 and
//     of the profile, the difference in points, the flips in both directions
//     and the exact McNemar p-value of the flips.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "allocator.h"
#include "bench_util.h"
#include "chat.h"
#include "device.h"
#include "error.h"
#include "evaluation.h"
#include "gguf.h"
#include "kv_cache.h"
#include "lab_cache.h"
#include "machine.h"
#include "parse_num.h"
#include "qwen3.h"
#include "sampler.h"
#include "stats.h"
#include "tokenizer.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

// ---- ppl ------------------------------------------------------------------------------------

struct Track {
  std::string spec, label;
  std::unique_ptr<KvCache> cache;
  std::vector<double> nll, kl;
  std::vector<int32_t> argmax;
  double gpu_s = 0;
};

int run_ppl(const ArgList& args) {
  const std::string model_path = args.need("model"), text_path = args.need("text");
  const size_t N = static_cast<size_t>(args.num("tokens", 32768, 2, 1l << 20));
  const uint32_t chunk = static_cast<uint32_t>(args.num("chunk", 32, 1, 4096));
  const size_t group = static_cast<size_t>(args.num("group", 8, 1, 64));
  const size_t room_for = static_cast<size_t>(args.num("capacity", 0, 0, 1l << 20));
  const size_t worst = static_cast<size_t>(args.num("worst", 0, 0, 1l << 20));
  const uint32_t cap = static_cast<uint32_t>(room_for == 0 ? N : room_for);
  if (cap < N) fatal("--capacity is smaller than --tokens");
  const std::string list = args.str("profiles", "k3-v3-rot-l2-5-int8-ctrk");
  const std::string out_dir = args.str("out", "results"), name = args.need("name");
  args.check_used();
  std::vector<std::string> specs;
  for (const std::string& s : split_list(list))
    if (s != "fp16") specs.push_back(s);
  if (specs.empty()) fatal("--profiles names no RescueKV profile");
  check_specs(specs);

  Device dev;
  Allocator al(dev);
  const GgufFile f(model_path);
  Qwen3 model(dev, al, f, chunk);
  const Tokenizer tok(f);
  std::vector<int32_t> ids = tok.encode(read_file(text_path), Specials::None);
  if (ids.size() < N) fatal(text_path + " has only " + std::to_string(ids.size()) + " tokens");
  ids.resize(N);
  std::vector<int32_t> targets(N, -1);
  for (size_t i = 0; i + 1 < N; ++i) targets[i] = ids[i + 1];
  const ModelDims dims = model.cfg().dims();
  const uint32_t V = model.cfg().n_vocab;
  const size_t scored = N - 1;

  // Resume: profiles that have rows are skipped.
  std::set<std::string> have;
  for (const auto& r : read_rows(out_dir + "/" + name + ".csv")) have.insert(r[0]);
  std::erase_if(specs, [&](const std::string& s) { return have.count(s) > 0; });
  if (specs.empty()) std::printf("nothing to do: every profile is in %s/%s.csv\n", out_dir.c_str(), name.c_str());
  const FileId model_id = file_id(model_path), text_id = file_id(text_path);
  const std::string engine = engine_id();
  const std::string key = "ppl model=" + model_id.sha256 + " text=" + text_id.sha256 + " engine=" + engine +
                          " tokens=" + std::to_string(N) + " chunk=" + std::to_string(chunk) + " capacity=" + std::to_string(cap);
  const std::vector<std::string> prov = {
      "rescuekv_eval ppl, " + now_iso() + ", device " + dev.name() + ", engine " + engine, describe_model(f, model_id),
      "text " + text_id.describe() + ", first " + std::to_string(N) + " tokens, chunks of " +
          std::to_string(chunk) + ", " + std::to_string(scored) + " tokens scored",
      "packed caches at capacity " + std::to_string(cap) +
          ", except lab:... rows: those quantize inside the FP16 cache, and their cache_bytes are what a packed cache would "
          "allocate; KL(FP16 || profile) in nats over the full vocabulary; top-1 = same argmax as FP16"};
  Csv csv(out_dir + "/" + name + ".csv", key, prov,
          "spec,profile,tokens_scored,ppl,delta_ppl_pct,top1_agree_pct,mean_kl,p99_kl,max_kl,k_rescued_pct,"
          "v_rescued_pct,k_overflow,v_overflow,cache_bytes,ratio_vs_fp16,gpu_s",
          true);
  Csv bcsv(out_dir + "/" + name + "_by_position.csv", key, prov, "spec,first_token,last_token,ppl,mean_kl,top1_agree_pct",
           true);
  Csv ucsv(out_dir + "/" + name + "_units.csv", key, prov, "spec,first_token,tokens,nll,kl,same_top1", true);
  std::unique_ptr<Csv> wcsv;
  if (worst > 0)
    wcsv = std::make_unique<Csv>(out_dir + "/" + name + "_worst.csv", key, prov,
                                 "spec,token,kl,nll_fp16,nll,text_token,choice_fp16,choice,before", true);

  Watchdog wd(900);
  std::vector<double> fp_nll0;  // FP16 pass of the first group run
  std::vector<int32_t> fp_am0;
  double fp_ppl = 0;
  bool fp_written = have.count("fp16") > 0;
  std::printf("\n%-30s %9s %8s %8s %9s %9s %8s %8s %8s %7s %7s\n", "profile", "ppl", "dppl%", "top1%", "mean KL",
              "p99 KL", "K resc%", "V resc%", "overflow", "ratio", "GPU s");
  const uint64_t room = dev.max_working_set() - std::min<uint64_t>(dev.max_working_set(), al.total());
  for (size_t g0 = 0, g = 1; g0 < specs.size(); ++g) {
    std::vector<Track> tr(1);
    tr[0].spec = "fp16";
    uint64_t need = cache_memory(dims, cap, "fp16", chunk);
    while (tr.size() <= group && g0 + tr.size() - 1 < specs.size()) {
      const std::string& s = specs[g0 + tr.size() - 1];
      need += cache_memory(dims, cap, s, chunk);
      if (need > room) break;
      tr.emplace_back().spec = s;
    }
    if (tr.size() == 1) fatal(specs[g0] + " and the FP16 cache do not fit in GPU memory together");
    for (Track& t : tr) {
      t.label = spec_name(t.spec);
      t.cache = make_cache(dev, al, model, cap, t.spec, chunk);
    }
    g0 += tr.size() - 1;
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
        std::fprintf(stderr, "  [group %zu, %zu caches] %zu/%zu tokens, %.0f s\n", g, tr.size(), i + n, N, now_s() - t0);
    }
    if (fp_nll0.empty()) {
      fp_nll0.assign(tr[0].nll.begin(), tr[0].nll.end());
      fp_am0.assign(tr[0].argmax.begin(), tr[0].argmax.end());
    } else if (fp_nll0 != tr[0].nll || fp_am0 != tr[0].argmax) {
      fatal("the FP16 pass of group " + std::to_string(g) + " differs from the first one");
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
      const SealTotals tk = checked_totals(*t.cache, 0), tv = checked_totals(*t.cache, 1);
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
      for (size_t u0 = 0; u0 < scored; u0 += kUnitTokens) {
        const size_t u1 = std::min(scored, u0 + kUnitTokens);
        double s = 0, k = 0;
        size_t a = 0;
        for (size_t i = u0; i < u1; ++i) {
          s += t.nll[i];
          k += t.kl[i];
          a += t.argmax[i] == tr[0].argmax[i];
        }
        ucsv.row("%s,%zu,%zu,%.9g,%.9g,%zu", t.spec.c_str(), u0 + 1, u1 - u0, s, k, a);
      }
      if (wcsv && j > 0) {
        std::vector<size_t> by(scored);
        std::iota(by.begin(), by.end(), size_t(0));
        const size_t show = std::min(worst, scored);
        std::partial_sort(by.begin(), by.begin() + long(show), by.end(), [&](size_t a, size_t b) { return t.kl[a] > t.kl[b]; });
        auto text = [&](const std::vector<int32_t>& part) { return csv_safe(tok.decode(part), 240); };
        for (size_t r = 0; r < show; ++r) {
          const size_t i = by[r];  // what follows ids[i] was predicted
          const std::vector<int32_t> before(ids.begin() + long(i < 24 ? 0 : i - 23), ids.begin() + long(i + 1));
          wcsv->row("%s,%zu,%.6f,%.6f,%.6f,%s,%s,%s,%s", t.spec.c_str(), i + 1, t.kl[i], tr[0].nll[i], t.nll[i], text({targets[i]}).c_str(),
                    text({tr[0].argmax[i]}).c_str(), text({t.argmax[i]}).c_str(), text(before).c_str());
        }
      }
    }
    fp_written = true;
  }
  std::printf("\nwrote %s/%s.csv\n", out_dir.c_str(), name.c_str());
  return 0;
}

// ---- tasks ----------------------------------------------------------------------------------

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
    tokens_.resize(lines_.size());
    parallel_for(lines_.size(), [&](size_t i) { tokens_[i] = static_cast<uint32_t>(count(lines_[i])); });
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
  size_t count(const std::string& t) const { return tok_.encode(t, Specials::None).size(); }
  const Tokenizer& tok_;
  const std::string& text_;
  std::vector<std::string> lines_;
  std::vector<uint32_t> tokens_;
};

// The prompts follow RULER's variable-tracking and needle templates,
// including its answer prefixes in the assistant turn.
const char kIntro[] =
    "Memorize and track the chains of variable assignment hidden in the following text. Some special "
    "magic numbers are hidden in it too. I will quiz you about them afterwards.\n\n";

// A question ends the user turn that the document is in; the reply starts
// with a given prefix.
struct Question {
  std::string text, prefix;
  std::vector<int32_t> encode(const Tokenizer& tok) const {
    std::vector<int32_t> ids = tok.encode(text + " /no_think", Specials::None);
    for (const std::vector<int32_t>& t : {close_turn(tok), open_turn(tok, "assistant", prefix)}) ids.insert(ids.end(), t.begin(), t.end());
    return ids;
  }
};
Question mh_question(const Sample& s) {
  return {"Question: Find all variables that are assigned the value " + s.mh_value + " in the text above.",
          "According to the chain(s) of variable assignment in the text above, " + std::to_string(s.mh_vars.size()) +
              " variables are assigned the value " + s.mh_value + ", they are:"};
}
Question mn_question(const Sample& s) {
  return {"Question: What is the special magic number for " + s.mn_key + " mentioned in the text above?",
          "The special magic number for " + s.mn_key + " mentioned in the text above is"};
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

struct Row {
  uint32_t ctx = 0, sample = 0;
  std::string config, task;
  bool correct = false;
};

std::vector<Row> read_task_rows(const std::string& path) {
  std::vector<Row> rows;
  for (const std::vector<std::string>& f : read_rows(path)) {
    if (f.size() < 8) fatal(path + " is not a file of task results");
    Row r;
    r.ctx = parse_int<uint32_t>(f[0], path, 1, UINT32_MAX);
    r.sample = parse_int<uint32_t>(f[1], path, 0, UINT32_MAX);
    r.config = f[3];
    r.task = f[4];
    r.correct = f[7] == "1";
    rows.push_back(r);
  }
  return rows;
}

int run_summary(const std::string& in, const std::string& out);  // out may be empty: print only

int run_tasks(const ArgList& args) {
  const std::string model_path = args.need("model"), text_path = args.need("text");
  const std::vector<uint32_t> ctxs = args.nums("ctx", "16384,32768", 2048, 1u << 20);
  const uint32_t samples = static_cast<uint32_t>(args.num("samples", 50, 1, 100000));
  const uint64_t seed = static_cast<uint64_t>(args.num("seed", 1, 0, INT64_MAX));
  const int max_new = static_cast<int>(args.num("max-new", 96, 1, 1024));
  const std::string list = args.str("profiles", "k3-v3-rot-l2-5-int8-ctrk");
  const std::string out = args.need("out");
  const std::string dump = args.str("dump", "");
  TaskSpec ts;
  ts.chains = static_cast<int>(args.num("chains", ts.chains, 1, 100));
  ts.hops = static_cast<int>(args.num("hops", ts.hops, 1, 100));
  ts.needles = static_cast<int>(args.num("needles", ts.needles, 1, 100));
  args.check_used();
  std::vector<std::string> configs = {"fp16"};
  for (const std::string& s : split_list(list))
    if (s != "fp16" && s != "none") configs.push_back(s);
  check_profiles(configs);

  Device dev;
  Allocator al(dev);
  const GgufFile f(model_path);
  Qwen3 model(dev, al, f, 512);
  const Tokenizer tok(f);
  const std::string text = read_file(text_path);
  const TaskGen gen(tok, text);
  const ModelDims dims = model.cfg().dims();

  std::set<std::string> done;
  for (const Row& r : read_task_rows(out))
    done.insert(std::to_string(r.ctx) + "|" + std::to_string(r.sample) + "|" + r.config + "|" + r.task);
  const FileId model_id = file_id(model_path), text_id = file_id(text_path);
  const std::string engine = engine_id();
  const std::string key = "tasks model=" + model_id.sha256 + " filler=" + text_id.sha256 + " engine=" + engine +
                          " seed=" + std::to_string(seed) + " chains=" + std::to_string(ts.chains) + " hops=" + std::to_string(ts.hops) +
                          " needles=" + std::to_string(ts.needles) + " max_new=" + std::to_string(max_new);
  Csv csv(out, key,
          {"rescuekv_eval tasks, " + now_iso() + ", device " + dev.name() + ", engine " + engine, describe_model(f, model_id),
           "filler " + text_id.describe() + ", base seed " + std::to_string(seed),
           std::to_string(ts.chains) + " chains of " + std::to_string(ts.hops) + " hops and " + std::to_string(ts.needles) +
               " needles per document; greedy decoding, /no_think, at most " + std::to_string(max_new) + " new tokens",
           "multihop: correct when the answer names every variable of the chain; multineedle: when its first number is the "
           "expected one"},
          "ctx,sample,seed,config,task,expected,answer,correct,context_tokens,question_tokens,prefill_s,prefill_gpu_s,"
          "k_rescued_pct,v_rescued_pct,overflow,cache_bytes",
          true);
  Watchdog wd(900);
  Sampler greedy;
  const size_t intro_tokens = open_turn(tok, "user", kIntro).size();
  for (uint32_t ctx : ctxs) {
    std::vector<std::unique_ptr<KvCache>> caches;
    for (const std::string& c : configs) {
      QuantProfile p;
      if (!parse_profile(c, p)) caches.push_back(std::make_unique<Fp16Cache>(dev, al, dims, ctx));
      else caches.push_back(std::make_unique<RescueKvCache>(dev, al, dims, ctx, p, model.max_chunk(), model.key_facts(p)));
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
      // The document is text of the user's turn, whatever it contains.
      const std::vector<int32_t> ctx_ids = open_turn(tok, "user", kIntro + smp.doc + "\n");
      const Question question[2] = {mh_question(smp), mn_question(smp)};
      const std::vector<int32_t> q_ids[2] = {question[0].encode(tok), question[1].encode(tok)};
      const char* task_name[2] = {"multihop", "multineedle"};
      std::string chain;
      for (const std::string& v : smp.mh_vars) chain += (chain.empty() ? "" : " ") + v;
      const std::string expected[2] = {chain, smp.mn_answer};
      for (const auto& q : q_ids)
        if (ctx_ids.size() + q.size() + max_new > ctx) fatal("sample does not fit its context (generator bug)");
      if (!dump.empty() && s == 0 && ctx == ctxs[0]) {
        std::ofstream o(dump);
        o << kIntro << smp.doc << "\n";
        for (int t = 0; t < 2; ++t) o << question[t].text << "\n[reply] " << question[t].prefix << "\n[expected] " << expected[t] << "\n";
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
        const SealTotals tk = checked_totals(cache, 0), tv = checked_totals(cache, 1);
        const std::vector<uint8_t> state = cache.save();
        std::printf(" | %s", configs[c].c_str());
        for (int t = 0; t < 2; ++t) {
          if (t > 0) cache.restore(state);
          double qgpu = 0;
          run_tokens(model, cache, q_ids[t], true, wd, qgpu);
          const std::string answer = generate(model, cache, tok, max_new, greedy, wd).text;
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
  return run_summary(out, "");
}

int run_summary(const std::string& in, const std::string& out) {
  const std::vector<Row> rows = read_task_rows(in);
  if (rows.empty()) fatal(in + " has no results");
  // (ctx, task) -> config -> sample -> correct
  std::map<std::pair<uint32_t, std::string>, std::map<std::string, std::map<uint32_t, bool>>> cells;
  for (const Row& r : rows) cells[{r.ctx, r.task}][r.config][r.sample] = r.correct;
  std::unique_ptr<Csv> csv;
  if (!out.empty())
    csv = std::make_unique<Csv>(out, "", std::vector<std::string>{"rescuekv_eval summary of " + file_id(in).describe() + ", " + now_iso(),
                                "lost = FP16 right and the profile wrong; gained = the reverse; delta in points; "
                                "gate: delta >= -3 points"},
                                "ctx,task,config,paired,fp16_correct,config_correct,fp16_acc_pct,config_acc_pct,delta_points,lost,"
                                "gained,mcnemar_p,within_3_points");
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
      if (csv)
        csv->row("%u,%s,%s,%u,%u,%u,%.1f,%.1f,%.1f,%u,%u,%.4f,%s", cell.first, cell.second.c_str(), cfg.c_str(), n, a, b, fa,
                 pa, d, lost, gained, p, d >= -3.0 ? "yes" : "no");
    }
  }
  if (csv) std::printf("\nwrote %s\n", out.c_str());
  return 0;
}

int summarize(const ArgList& args) {
  const std::string in = args.need("in"), out = args.need("out");
  args.check_used();
  return run_summary(in, out);
}

}  // namespace

int main(int argc, char** argv) {
  return run_main([&] {
    const std::string mode = argc < 2 ? "" : argv[1];
    int (*const run)(const ArgList&) = mode == "ppl"       ? run_ppl
                                       : mode == "tasks"   ? run_tasks
                                       : mode == "summary" ? summarize
                                       : mode == "suite"    ? run_suite
                                       : mode == "verdicts" ? run_verdicts
                                       : mode == "compare"  ? run_compare
                                                            : nullptr;
    if (!run) {
      std::fprintf(stderr,
                   "usage: rescuekv_eval ppl --model GGUF --text FILE --name NAME [--tokens 32768] [--chunk 32] [--group 8] "
                   "[--profiles LIST] [--out DIR]\n"
                   "       rescuekv_eval tasks --model GGUF --text FILE --out FILE.csv [--ctx 16384,32768] [--samples 50] [--seed 1] "
                   "[--profiles LIST] [--dump FILE]\n"
                   "       rescuekv_eval summary --in FILE.csv --out FILE.csv\n"
                   "       rescuekv_eval suite|verdicts|compare ... (bench/suite.cpp, bench/compare.cpp)\n");
      return 2;
    }
    const ArgList args(argc, argv, 2);
    const KeepAwake awake("rescuekv_eval " + mode, false);
    return run(args);
  });
}
