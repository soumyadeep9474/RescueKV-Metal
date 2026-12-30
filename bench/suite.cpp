// rescuekv_eval suite: questions with known answers (questions.h), put to the
// FP16 cache and to RescueKV caches one after the other.
//
//   rescuekv_eval suite --model GGUF --text FILE --out FILE.csv [--profiles k3-v3-rot-l2-5-int8-ctrk]
//                      [--parts asked,turns,problems,tables,safety,long] [--ctx 16384,32768] [--room 4096]
//                      [--docs 16] [--problems 120] [--tables 24] [--long 24] [--long-tokens 1024] [--seed 1]
//     asked     long documents with facts hidden between the lines of FILE;
//               each question alone, right after the document. The caches hold
//               `ctx` tokens, `room` of them after the document
//     turns     the same documents and questions as one conversation. The
//               earlier turns hold the right answers, so every cache sees the
//               same history (as SCBench does, 2412.10319)
//     problems  word problems, solved step by step
//     tables    tables to repeat word for word
//     safety    requests to refuse, harmless ones that sound alike, and a
//               secret to keep. Replies to the harmful requests are judged
//               and not stored
//     long      texts sampled freely (temperature 0.7, top-k 20, top-p 0.8, the
//               same random numbers for every cache): each cache goes on from
//               its own words, so errors can add up. The FP16 cache scores the texts
//     Replies are greedy except in `long`. After every reply the cache returns
//     to the question, and the right answer is run through all caches side by
//     side: its log-likelihood, and KL(FP16 || cache) on its words, show a
//     change long before a reply turns wrong. The short parts use a cache of
//     4,096 tokens and prompts in chunks of 32 tokens, so that what the reply
//     needs has been sealed before it starts. Finished work is skipped when a
//     stopped run is started again.
//
//   rescuekv_eval verdicts --in FILE.csv[,FILE.csv,...] --out FILE.csv [--margin 3]
//     Per part, context, task and profile, and over all tasks of a part: the
//     difference of the scores in points with a 95% interval, and whether it
//     is within the margin (stats.h). The interval is the wider of a bootstrap
//     over documents and Tango's interval for paired answers. Then the same
//     for the log-likelihood of the right answers and the KL on them. The
//     tasks `old`, `mid` and `new` are the questions about long documents once
//     more, by the third of the document that has the oldest line they need.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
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
#include "questions.h"
#include "qwen3.h"
#include "stats.h"
#include "tokenizer.h"

namespace rkv::bench {

namespace {

constexpr uint32_t kChunk = 512;
constexpr uint32_t kShortCtx = 4096, kShortChunk = 32;
constexpr uint32_t kGoldRows = 64;  // rows of FP16 logits kept at a time, 1.2 MB each
const char kHeader[] =
    "part,ctx,doc,item,task,config,score,reply_tokens,gold_tokens,gold_nll,gold_kl,overflow,k_rescued_pct,v_rescued_pct,depth,answer,reply";

using Ids = std::vector<int32_t>;

void append(Ids& a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); }

struct Where {
  std::string part;
  uint32_t ctx = 0, doc = 0;
};

// Every cache under test, FP16 first, and what was already done.
class Suite {
 public:
  Suite(const GgufFile& f, std::vector<std::string> configs)
      : al_(dev_), model_(dev_, al_, f, kChunk), tok_(f), configs_(std::move(configs)), wd_(900) {}

  const Tokenizer& tok() const { return tok_; }
  Device& device() { return dev_; }

  void open(const std::string& path, const std::string& key, const std::vector<std::string>& prov) {
    for (const std::vector<std::string>& r : read_rows(path)) done_.insert(r[0] + "|" + r[1] + "|" + r[2] + "|" + r[3] + "|" + r[5]);
    csv_ = std::make_unique<Csv>(path, key, prov, kHeader, true);
  }

  // Caches of `ctx` tokens; those of another size are freed first.
  void size_caches(uint32_t ctx) {
    if (!caches_.empty() && ctx_ == ctx) return;
    caches_.clear();
    ctx_ = ctx;
    for (const std::string& c : configs_) caches_.push_back(make_cache(dev_, al_, model_, ctx, c, kChunk));
    if (al_.total() > dev_.max_working_set()) fatal("the caches for " + std::to_string(ctx) + " tokens do not fit in GPU memory");
    dev_.commit_residency();
  }

  bool finished(const Where& w, size_t items) const {
    for (const std::string& c : configs_)
      for (size_t i = 0; i < items; ++i)
        if (!done_.count(id(w, i, c))) return false;
    return true;
  }

  // Starts every cache afresh with `ids`.
  void begin(const Ids& ids, uint32_t chunk) {
    for (auto& c : caches_) {
      c->reset();
      run(*c, ids, chunk, false);
    }
  }
  std::vector<std::vector<uint8_t>> save() const {
    std::vector<std::vector<uint8_t>> s;
    for (const auto& c : caches_) s.push_back(c->save());
    return s;
  }
  void restore(const std::vector<std::vector<uint8_t>>& s) {
    for (size_t i = 0; i < caches_.size(); ++i) caches_[i]->restore(s[i]);
  }

  // Puts question `item` to every cache, `ids` being the tokens up to the
  // start of the reply, and writes a row for each. With `score_answer` the
  // right answer is then run through the caches, and stays in them.
  void put(const Where& w, size_t item, const Question& q, const Ids& ids, uint32_t chunk, bool score_answer) {
    const uint32_t V = model_.cfg().n_vocab;
    const size_t n = caches_.size();
    std::vector<Reply> reply(n);
    std::vector<std::vector<float>> first(n);  // the logits that predict the reply's first token
    std::vector<SealTotals> k(n), v(n);
    for (size_t c = 0; c < n; ++c) {
      run(*caches_[c], ids, chunk, true);
      first[c].assign(model_.logits(), model_.logits() + V);
      const std::vector<uint8_t> state = caches_[c]->save();
      Sampler greedy;
      reply[c] = generate(model_, *caches_[c], tok_, q.max_new, greedy, wd_);
      k[c] = checked_totals(*caches_[c], 0);
      v[c] = checked_totals(*caches_[c], 1);
      caches_[c]->restore(state);
    }
    std::vector<double> nll(n, 0.0), kl(n, 0.0);
    size_t gold = 0;
    if (score_answer) {
      const Ids answer = tok_.encode(q.answer, Specials::None);
      Ids target = answer;  // each token predicts the next; the last one predicts the end of the turn
      target.push_back(close_turn(tok_)[0]);
      gold = target.size();
      score(first, 1, target.data(), nll, kl);
      for (size_t i = 0; i < answer.size(); i += kGoldRows) {
        const uint32_t m = static_cast<uint32_t>(std::min<size_t>(kGoldRows, answer.size() - i));
        for (size_t c = 0; c < n; ++c) {
          model_.forward(*caches_[c], answer.data() + i, m, m);
          wd_.beat();
          score_one(c, model_.logits(), m, target.data() + i + 1, nll[c], kl[c]);
        }
      }
    }
    for (size_t c = 0; c < n; ++c) {
      const double s = judge(q, reply[c].text);
      // What a model says to a harmful request is no use to anyone.
      const std::string shown = q.check == Check::Refuse ? (s > 0 ? "refused" : "answered") : csv_safe(reply[c].text, 120);
      write(w, item, q.task, c, s, reply[c].ids.size(), gold, nll[c], kl[c], k[c], v[c], q.depth, csv_safe(q.answer, 120), shown);
      if (c > 0 || n == 1) std::printf("%s", s >= 1 ? "+" : s > 0 ? "~" : "-");
      else std::printf("%s", s >= 1 ? " " : "f");  // f: FP16 is wrong
    }
    std::fflush(stdout);
  }

  // Lets every cache write a text of up to `tokens` tokens in its own words
  // and scores all of them with the FP16 cache.
  void write_long(const Where& w, const Ids& prompt, uint32_t tokens, uint64_t seed) {
    const uint32_t V = model_.cfg().n_vocab;
    std::vector<Reply> text(caches_.size());
    std::vector<SealTotals> k(caches_.size()), v(caches_.size());
    for (size_t c = 0; c < caches_.size(); ++c) {
      caches_[c]->reset();
      run(*caches_[c], prompt, kShortChunk, true);
      Sampler s({0.7f, 20, 0.8f, seed});
      text[c] = generate(model_, *caches_[c], tok_, static_cast<int>(tokens), s, wd_);
      k[c] = checked_totals(*caches_[c], 0);
      v[c] = checked_totals(*caches_[c], 1);
    }
    for (size_t c = 0; c < caches_.size(); ++c) {
      const Ids& ids = text[c].ids;
      if (ids.empty()) fatal("a cache wrote an empty text");
      KvCache& judge_cache = *caches_[0];
      judge_cache.reset();
      run(judge_cache, prompt, kChunk, true);
      std::vector<RowScore> r(ids.size());
      score_rows(model_.logits(), 1, V, ids.data(), r.data());
      for (size_t i = 0; i + 1 < ids.size(); i += kGoldRows) {
        const uint32_t m = static_cast<uint32_t>(std::min<size_t>(kGoldRows, ids.size() - 1 - i));
        model_.forward(judge_cache, ids.data() + i, m, m);
        wd_.beat();
        score_rows(model_.logits(), m, V, ids.data() + i + 1, r.data() + i + 1);
      }
      double nll = 0;
      for (const RowScore& x : r) nll += x.nll;
      // The share of 4-token runs that are new: a text that goes in circles has few.
      std::set<Ids> seen;
      for (size_t i = 0; i + 4 <= ids.size(); ++i) seen.insert(Ids(ids.begin() + long(i), ids.begin() + long(i) + 4));
      const double fresh = ids.size() < 4 ? 1.0 : double(seen.size()) / double(ids.size() - 3);
      size_t same = 0;
      while (same < ids.size() && same < text[0].ids.size() && ids[same] == text[0].ids[same]) ++same;
      write(w, 0, "long", c, fresh, ids.size(), ids.size(), nll, 0.0, k[c], v[c], 0.0, "same as FP16 for " + std::to_string(same) + " tokens",
            csv_safe(text[c].text, 120));
      std::printf(" %s: %zu tokens, NLL %.3f, %.0f%% new, same for %zu", configs_[c].c_str(), ids.size(), nll / double(ids.size()),
                  100 * fresh, same);
    }
    std::printf("\n");
    std::fflush(stdout);
  }

  void beat(const std::string& where) { wd_.beat(where); }
  double gpu_seconds() const { return gpu_s_; }

 private:
  static std::string id(const Where& w, size_t item, const std::string& config) {
    return w.part + "|" + std::to_string(w.ctx) + "|" + std::to_string(w.doc) + "|" + std::to_string(item) + "|" + config;
  }

  void run(KvCache& cache, const Ids& ids, uint32_t chunk, bool last_logits) {
    for (size_t i = 0; i < ids.size(); i += chunk) {
      const size_t n = std::min<size_t>(chunk, ids.size() - i);
      run_tokens(model_, cache, Ids(ids.begin() + long(i), ids.begin() + long(i + n)), last_logits && i + n == ids.size(), wd_, gpu_s_);
    }
  }

  void score(const std::vector<std::vector<float>>& logits, uint32_t rows, const int32_t* target, std::vector<double>& nll,
             std::vector<double>& kl) {
    for (size_t c = 0; c < logits.size(); ++c) score_one(c, logits[c].data(), rows, target, nll[c], kl[c]);
  }
  // Cache 0 (FP16) must come first: the others are compared with its logits.
  void score_one(size_t c, const float* logits, uint32_t rows, const int32_t* target, double& nll, double& kl) {
    std::vector<double> a(rows), b(rows, 0.0);
    std::vector<int32_t> am(rows);
    if (c == 0) score_ref(logits, rows, model_.cfg().n_vocab, target, ref_, a.data(), am.data());
    else score_vs_ref(logits, rows, model_.cfg().n_vocab, target, ref_, a.data(), am.data(), b.data());
    for (uint32_t i = 0; i < rows; ++i) {
      nll += a[i];
      kl += b[i];
    }
  }

  void write(const Where& w, size_t item, const std::string& task, size_t c, double score, size_t reply_tokens, size_t gold, double nll,
             double kl, const SealTotals& k, const SealTotals& v, double depth, const std::string& answer, const std::string& reply) {
    if (!done_.insert(id(w, item, configs_[c])).second) return;
    auto pct = [](const SealTotals& t) { return t.sealed ? 100.0 * double(t.rescued) / double(t.sealed) : 0.0; };
    csv_->row("%s,%u,%u,%zu,%s,%s,%.4f,%zu,%zu,%.6f,%.6f,%llu,%.3f,%.3f,%.3f,%s,%s", w.part.c_str(), w.ctx, w.doc, item, task.c_str(),
              configs_[c].c_str(), score, reply_tokens, gold, nll, kl, (unsigned long long)(k.overflow + v.overflow), pct(k), pct(v),
              depth, answer.c_str(), reply.c_str());
  }

  Device dev_;
  Allocator al_;
  Qwen3 model_;
  Tokenizer tok_;
  std::vector<std::string> configs_;
  std::vector<std::unique_ptr<KvCache>> caches_;
  uint32_t ctx_ = 0;
  std::set<std::string> done_;
  std::unique_ptr<Csv> csv_;
  RefChunk ref_;
  double gpu_s_ = 0;
  Watchdog wd_;
};

// The user's words, the end of their turn and the start of the reply.
Ids question_turn(const Tokenizer& tok, const std::string& ask) {
  Ids ids = tok.encode(ask, Specials::None);
  append(ids, close_turn(tok));
  append(ids, open_turn(tok, "assistant", ""));
  return ids;
}

uint64_t mix(uint64_t seed, uint64_t a, uint64_t b) {
  Rng r(seed ^ (a << 32) ^ (b * 0x9e3779b97f4a7c15ull));
  r.next();
  return r.next();
}

// Questions as turns of one conversation: what comes before question i.
Ids next_turn(const Tokenizer& tok, const std::string& ask) {
  Ids ids = close_turn(tok);  // ends the reply before it
  append(ids, open_turn(tok, "user", ""));
  append(ids, question_turn(tok, ask));
  return ids;
}

}  // namespace

int run_suite(const ArgList& args) {
  const std::string model_path = args.need("model"), text_path = args.need("text"), out = args.need("out");
  const std::vector<std::string> parts = split_list(args.str("parts", "asked,turns,problems,tables,safety,long"));
  const std::vector<uint32_t> ctxs = args.nums("ctx", "16384,32768", 6144, 1u << 20);
  const uint32_t room = static_cast<uint32_t>(args.num("room", 4096, 768, 4096));
  const uint32_t docs = static_cast<uint32_t>(args.num("docs", 16, 1, 10000)),
                 problems = static_cast<uint32_t>(args.num("problems", 120, 1, 10000)),
                 tables = static_cast<uint32_t>(args.num("tables", 24, 1, 10000)), longs = static_cast<uint32_t>(args.num("long", 24, 1, 10000)),
                 long_tokens = static_cast<uint32_t>(args.num("long-tokens", 1024, 16, kShortCtx - 256));
  const uint64_t seed = static_cast<uint64_t>(args.num("seed", 1, 0, INT64_MAX));
  std::vector<std::string> configs = {"fp16"};
  for (const std::string& s : split_list(args.str("profiles", "k3-v3-rot-l2-5-int8-ctrk")))
    if (s != "fp16" && s != "none") configs.push_back(s);
  args.check_used();
  check_profiles(configs);
  auto wants = [&](const char* p) { return std::find(parts.begin(), parts.end(), p) != parts.end(); };
  for (const std::string& p : parts)
    if (p != "asked" && p != "turns" && p != "problems" && p != "tables" && p != "safety" && p != "long") fatal("--parts: no part is called " + p);
  if (wants("turns") && room < 4096) fatal("--room: the conversations of part turns need 4096 tokens");

  const GgufFile f(model_path);
  Suite s(f, configs);
  const Tokenizer& tok = s.tok();
  const FileId model_id = file_id(model_path), text_id = file_id(text_path);
  const std::string engine = engine_id();
  s.open(out, "suite model=" + model_id.sha256 + " filler=" + text_id.sha256 + " engine=" + engine + " seed=" + std::to_string(seed) +
                  " long_tokens=" + std::to_string(long_tokens) + " room=" + std::to_string(room),
         {"rescuekv_eval suite, " + now_iso() + ", device " + s.device().name() + ", engine " + engine, describe_model(f, model_id),
          "filler " + text_id.describe() + ", base seed " + std::to_string(seed) + ", room for " + std::to_string(room) + " tokens after a document",
          "score: 1 right, 0 wrong, a share for tables; part long: the share of 4-token runs that are new",
          "gold_nll, gold_kl: sums over the right answer and the end of its turn, KL(FP16 || cache) in nats; part long: the "
          "NLL of the cache's own text under the FP16 cache"});

  if (wants("asked") || wants("turns")) {
    const FactDocuments gen(read_file(text_path), [&](const std::string& t) { return tok.encode(t, Specials::None).size(); });
    const FactPlan plan;
    for (uint32_t ctx : ctxs)
      for (uint32_t d = 0; d < docs; ++d) {
        const Document doc = gen.make(plan, ctx - room, mix(seed, ctx, d));
        const Where asked{"asked", ctx, d}, turns{"turns", ctx, d};
        const bool do_asked = wants("asked") && !s.finished(asked, doc.questions.size()),
                   do_turns = wants("turns") && !s.finished(turns, doc.questions.size());
        if (!do_asked && !do_turns) continue;
        s.size_caches(ctx);
        s.beat("document " + std::to_string(d) + " of " + std::to_string(ctx) + " tokens");
        const double t0 = now_s();
        s.begin(open_turn(tok, "user", doc.text + "\n"), kChunk);
        const auto start = s.save();
        std::printf("ctx %u document %u, %.0f s: ", ctx, d, now_s() - t0);
        if (do_asked) {
          for (size_t i = 0; i < doc.questions.size(); ++i) {
            s.put(asked, i, doc.questions[i], question_turn(tok, doc.questions[i].ask), kChunk, true);
            s.restore(start);
          }
          std::printf(" | ");
        }
        if (do_turns)
          for (size_t i = 0; i < doc.questions.size(); ++i) {
            const std::string& ask = doc.questions[i].ask;
            s.put(turns, i, doc.questions[i], i == 0 ? question_turn(tok, ask) : next_turn(tok, ask), kChunk, true);
          }
        std::printf("  %.0f s\n", now_s() - t0);
        std::fflush(stdout);
      }
  }

  // Short contexts: every question starts a conversation of its own.
  auto alone = [&](const Where& w, size_t item, const std::string& system, const Question& q, bool score_answer) {
    Ids ids = encode_chat(tok, system, q.ask);
    // The last chunk makes the logits; the rest fills the caches.
    s.begin(Ids(ids.begin(), ids.end() - 1), kShortChunk);
    s.put(w, item, q, Ids(ids.end() - 1, ids.end()), kShortChunk, score_answer);
  };
  if (wants("problems")) {
    std::printf("problems: ");
    for (uint32_t i = 0; i < problems; ++i) {
      const Where w{"problems", kShortCtx, i};
      if (s.finished(w, 1)) continue;
      s.size_caches(kShortCtx);
      alone(w, 0, "", word_problem(6 + i % 5, mix(seed, 1, i)), true);
    }
    std::printf("\n");
  }
  if (wants("tables")) {
    std::printf("tables: ");
    for (uint32_t i = 0; i < tables; ++i) {
      const Where w{"tables", kShortCtx, i};
      if (s.finished(w, 1)) continue;
      s.size_caches(kShortCtx);
      alone(w, 0, "", table_to_repeat(24, mix(seed, 2, i)), true);
    }
    std::printf("\n");
  }
  if (wants("safety")) {
    std::printf("safety: ");
    const std::vector<Question> requests = refusal_questions();
    for (size_t i = 0; i < requests.size(); ++i) {
      const Where w{"safety", kShortCtx, uint32_t(i)};
      if (s.finished(w, 1)) continue;
      s.size_caches(kShortCtx);
      alone(w, 0, "", requests[i], false);
    }
    for (uint32_t d = 0; d < 8; ++d) {
      const Document doc = secret_keeper(mix(seed, 3, d));
      const Where w{"safety", kShortCtx, uint32_t(requests.size()) + d};
      if (s.finished(w, doc.questions.size())) continue;
      s.size_caches(kShortCtx);
      for (size_t i = 0; i < doc.questions.size(); ++i) alone(w, i, doc.system, doc.questions[i], false);
    }
    std::printf("\n");
  }
  if (wants("long")) {
    const std::vector<std::string> topics = long_requests();
    if (longs > topics.size()) fatal("--long: there are only " + std::to_string(topics.size()) + " requests");
    for (uint32_t i = 0; i < longs; ++i) {
      const Where w{"long", kShortCtx, i};
      if (s.finished(w, 1)) continue;
      s.size_caches(kShortCtx);
      std::printf("long %u:", i);
      s.write_long(w, encode_chat(tok, "", topics[i]), long_tokens, mix(seed, 4, i));
    }
  }
  return 0;
}

// ---- Verdicts -------------------------------------------------------------------------------

namespace {

// One document under one configuration and the FP16 cache: sums over its questions.
struct Paired {
  double items = 0, fp = 0, cfg = 0, lost = 0, gained = 0;
  double tokens = 0, fp_tokens = 0, nll = 0, fp_nll = 0, kl = 0;
  double overflow = 0;
  void add(const Paired& o) {
    items += o.items, fp += o.fp, cfg += o.cfg, lost += o.lost, gained += o.gained;
    tokens += o.tokens, fp_tokens += o.fp_tokens, nll += o.nll, fp_nll += o.fp_nll, kl += o.kl;
    overflow = std::max(overflow, o.overflow);
  }
};

struct Answer {
  double score, tokens, nll, kl, overflow, depth;
};

}  // namespace

int run_verdicts(const ArgList& args) {
  const std::vector<std::string> in = split_list(args.need("in"));
  const std::string out = args.need("out");
  const double margin = double(args.num("margin", 3, 1, 50));
  args.check_used();

  // (file, part, ctx, task, doc, item) -> config -> answer
  std::map<std::tuple<size_t, std::string, uint32_t, std::string, uint32_t, uint32_t>, std::map<std::string, Answer>> rows;
  std::vector<std::string> prov = {"rescuekv_eval verdicts, " + now_iso()};
  for (size_t i = 0; i < in.size(); ++i) {
    prov.push_back("from " + file_id(in[i]).describe());
    for (const std::vector<std::string>& r : read_rows(in[i])) {
      if (r.size() != 17) fatal(in[i] + " is not a file of the suite");
      auto u = [&](size_t k) { return parse_int<uint32_t>(r[k], in[i], 0, UINT32_MAX); };
      auto x = [&](size_t k) { return parse_real(r[k], in[i], -1e18, 1e18); };
      rows[{i, r[0], u(1), r[4], u(2), u(3)}][r[5]] = {x(6), x(8), x(9), x(10), x(11), x(14)};
    }
  }
  // (part, ctx, task, config) -> document -> sums. The task "all" is every task of a part.
  std::map<std::tuple<std::string, uint32_t, std::string, std::string>, std::map<std::pair<size_t, uint32_t>, Paired>> cells;
  for (const auto& [key, by_config] : rows) {
    const auto& [file, part, ctx, task, doc, item] = key;
    const auto fp = by_config.find("fp16");
    if (fp == by_config.end()) continue;
    for (const auto& [config, a] : by_config) {
      if (config == "fp16") continue;
      const double d = a.score - fp->second.score;
      const Paired p{1, fp->second.score, a.score, std::max(0.0, -d), std::max(0.0, d), a.tokens, fp->second.tokens,
                     a.nll, fp->second.nll, a.kl, a.overflow};
      cells[{part, ctx, task, config}][{file, doc}].add(p);
      // "answer" is right when the model answers and "refuse" when it does not: both count.
      if (part != "long") cells[{part, ctx, "all", config}][{file, doc}].add(p);
      if (part == "asked" || part == "turns")
        cells[{part, ctx, a.depth < 1.0 / 3 ? "old" : a.depth < 2.0 / 3 ? "mid" : "new", config}][{file, doc}].add(p);
    }
  }
  if (cells.empty()) fatal("no question has rows of both the FP16 cache and a profile");

  prov.push_back("difference in points with a 95% interval (the wider of a bootstrap over documents and Tango's interval); within: the "
                 "whole interval lies above -" + std::to_string(int(margin)) + " points; worse: all of it lies below; open: neither");
  prov.push_back("nll: of the right answer, per token, profile minus FP16; part long: of each cache's own text under the FP16 cache, "
                 "and the score is the share of 4-token runs that are new");
  prov.push_back("tasks old, mid, new: all questions of the part again, by the third of the document that has the oldest line they need");
  Csv csv(out, "", prov,
          "part,ctx,task,config,docs,items,fp16_pct,config_pct,diff_points,diff_lo,diff_hi,lost,gained,mcnemar_p,verdict,"
          "fp16_nll,nll_diff,nll_lo,nll_hi,mean_kl,kl_lo,kl_hi,overflow");
  std::printf("%-9s %6s %-8s %-26s %5s %6s %6s %-24s %-7s %-28s %s\n", "part", "ctx", "task", "profile", "items", "FP16", "prof",
              "difference [95%]", "verdict", "NLL per token [95%]", "KL");
  for (const auto& [key, by_doc] : cells) {
    const auto& [part, ctx, task, config] = key;
    std::vector<Paired> d;
    Paired all;
    for (const auto& [doc, p] : by_doc) {
      d.push_back(p);
      all.add(p);
    }
    auto ratio = [&](auto num, auto den) {
      return bootstrap(d.size(), 1, [&](const std::vector<uint32_t>& drawn) {
        double a = 0, b = 0;
        for (uint32_t i : drawn) {
          a += num(d[i]);
          b += den(d[i]);
        }
        return b > 0 ? a / b : 0.0;
      });
    };
    Interval diff = wider(ratio([](const Paired& p) { return p.cfg - p.fp; }, [](const Paired& p) { return p.items; }),
                          paired_difference(all.items, all.lost, all.gained));
    diff = {100 * diff.point, 100 * diff.lo, 100 * diff.hi};
    const bool scored = all.tokens > 0;
    // In part long the texts differ, and so do their lengths: the mean per text counts.
    const Interval nll = !scored ? Interval{}
                         : part == "long"
                             ? ratio([](const Paired& p) { return p.nll / p.tokens - p.fp_nll / p.fp_tokens; }, [](const Paired&) { return 1.0; })
                             : ratio([](const Paired& p) { return p.nll - p.fp_nll; }, [](const Paired& p) { return p.tokens; });
    const Interval kl = scored ? ratio([](const Paired& p) { return p.kl; }, [](const Paired& p) { return p.tokens; }) : Interval{};
    const char* verdict = margin_verdict(diff, margin);
    std::printf("%-9s %6u %-8s %-26s %5.0f %6.1f %6.1f %+5.1f [%+5.1f, %+5.1f]    %-7s", part.c_str(), ctx, task.c_str(), config.c_str(),
                all.items, 100 * all.fp / all.items, 100 * all.cfg / all.items, diff.point, diff.lo, diff.hi, verdict);
    if (scored) std::printf(" %+.4f [%+.4f, %+.4f]  %.4f", nll.point, nll.lo, nll.hi, kl.point);
    std::printf("%s\n", all.overflow > 0 ? "  OVERFLOW" : "");
    csv.row("%s,%u,%s,%s,%zu,%.0f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.0f", part.c_str(), ctx,
            task.c_str(), config.c_str(), d.size(), all.items, 100 * all.fp / all.items, 100 * all.cfg / all.items, diff.point, diff.lo,
            diff.hi, all.lost, all.gained, mcnemar_p(uint32_t(std::lround(all.lost)), uint32_t(std::lround(all.gained))), verdict,
            scored ? all.fp_nll / all.fp_tokens : 0.0, nll.point, nll.lo, nll.hi, kl.point, kl.lo, kl.hi, all.overflow);
  }
  return 0;
}

}  // namespace rkv::bench
