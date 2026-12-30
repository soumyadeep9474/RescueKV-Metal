// rescuekv: run Qwen3 from a GGUF file with an FP16 or RescueKV KV cache.
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "allocator.h"
#include "chat.h"
#include "device.h"
#include "error.h"
#include "gguf.h"
#include "kv_cache.h"
#include "options.h"
#include "qwen3.h"
#include "sampler.h"
#include "saved_cache.h"
#include "speculative.h"
#include "tokenizer.h"

using namespace rkv;

namespace {

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// The content of a file, or of standard input for "-", without a newline at
// its end.
std::string read_prompt(const std::string& path) {
  std::FILE* f = path == "-" ? stdin : std::fopen(path.c_str(), "rb");
  if (!f) fatal("cannot open " + path + ": " + std::strerror(errno));
  std::string s;
  char part[1 << 16];
  for (size_t n; (n = std::fread(part, 1, sizeof part, f)) > 0;) s.append(part, n);
  const std::string error = std::ferror(f) ? std::strerror(errno) : "";
  if (f != stdin) std::fclose(f);
  if (!error.empty()) fatal("cannot read " + path + ": " + error);
  if (s.ends_with('\n')) s.pop_back();
  if (s.ends_with('\r')) s.pop_back();
  return s;
}

// The next message of a chat, or false at the end of the input. Somebody at a
// keyboard sees a prompt.
bool read_message(std::string& line) {
  if (isatty(STDIN_FILENO)) std::fputs("> ", stderr);
  if (!std::getline(std::cin, line)) return false;
  if (line.ends_with('\r')) line.pop_back();
  return true;
}

// Feeds prompts and writes the replies to standard output as they come. ahead
// may be null: then every token takes a forward of its own.
class Session {
 public:
  Session(Qwen3& model, KvCache& cache, const Tokenizer& tok, const SamplerConfig& sampling, Speculator* ahead)
      : model_(model), cache_(cache), tok_(tok), sampler_(sampling), ahead_(ahead) {}

  // Before the first turn: the cache comes from a file and holds these tokens.
  // Those that the first turn does not begin with will be dropped.
  void start_from(std::vector<int32_t> tokens) {
    held_ = std::move(tokens);
    loaded_ = true;
  }
  const std::vector<int32_t>& held() const { return held_; }

  // The tokens that would fit after a prompt of n more tokens.
  uint32_t room(size_t n) const {
    const size_t used = (loaded_ ? 0 : cache_.length()) + waiting_.size() + n;
    return used < cache_.capacity() ? uint32_t(cache_.capacity() - used) : 0;
  }

  // Qwen's chat template leaves out what the model thought before its earlier
  // replies: the cache goes back to the start of the last reply, and what
  // came after </think> is fed again with the next turn.
  void drop_thinking() {
    const std::string end = "</think>";
    const size_t at = reply_.rfind(end);
    if (at == std::string::npos) return;
    const size_t from = reply_.find_first_not_of('\n', at + end.size());
    cut(reply_at_);
    waiting_ = from == std::string::npos ? std::vector<int32_t>() : tok_.encode(reply_.substr(from), Specials::UserDefined);
    reply_.clear();
  }

  // Feeds the tokens and generates up to `limit` more.
  void turn(const std::vector<int32_t>& ids, uint32_t limit) {
    size_t from = 0;
    if (loaded_) {
      // At least one token is left to run, for the logits after it.
      while (from + 1 < ids.size() && from < held_.size() && ids[from] == held_[from]) ++from;
      cut(uint32_t(from));
      reused_ = uint32_t(from);
      loaded_ = false;
    }
    waiting_.insert(waiting_.end(), ids.begin() + long(from), ids.end());
    const double t0 = now_ms();
    model_.prefill(cache_, waiting_);
    held_.insert(held_.end(), waiting_.begin(), waiting_.end());
    const double t1 = now_ms();
    fed_ += waiting_.size();
    waiting_.clear();
    reply_.clear();
    reply_at_ = cache_.length();
    prefill_ms_ += t1 - t0;
    prefill_gpu_ += model_.gpu_ms();
    // The tokens chosen last. Only the last one is not in the cache yet.
    std::vector<int32_t> now;
    if (limit > 0) now = {sampler_.sample(model_.logits(), model_.cfg().n_vocab)};
    while (!now.empty()) {
      for (const int32_t id : now)
        if (!tok_.is_eog(id)) say(id), --limit;
      const int32_t id = now.back();
      if (tok_.is_eog(id)) break;
      if (limit == 0) {
        waiting_ = {id};  // the next turn, if there is one, starts with it
        break;
      }
      now = after(id, limit);
      held_.push_back(id);
      held_.insert(held_.end(), now.begin(), now.end() - 1);
      decoded_ += uint32_t(now.size());
    }
    decode_ms_ += now_ms() - t1;
    std::printf("\n");
    std::fflush(stdout);
  }

  void print_timings() const {
    if (reused_ > 0) std::fprintf(stderr, "taken from the saved cache: %u tokens\n", reused_);
    if (fed_ > 0)
      std::fprintf(stderr, "prefill: %zu tokens, %.1f ms wall, %.1f ms GPU, %.1f tok/s\n", fed_, prefill_ms_, prefill_gpu_,
                   double(fed_) / (prefill_ms_ / 1000.0));
    if (decoded_ > 0)
      std::fprintf(stderr, "decode: %u tokens, %.1f ms wall, %.1f ms GPU, %.1f tok/s\n", generated_, decode_ms_, decode_gpu_,
                   decoded_ / (decode_ms_ / 1000.0));
    if (ahead_ && ahead_->guesses() > 0)
      std::fprintf(stderr, "drafts: %llu tokens guessed, %llu right (%.1f%%)\n", (unsigned long long)ahead_->guesses(),
                   (unsigned long long)ahead_->right(), 100.0 * double(ahead_->right()) / double(ahead_->guesses()));
  }

 private:
  void say(int32_t id) {
    const std::string piece = tok_.piece(id);
    // A model can be talked into writing escape sequences. A terminal would
    // obey them: retitle the window, or fill the clipboard.
    const std::string shown = terminal_ ? without_controls(piece, "\n\t") : piece;
    std::fwrite(shown.data(), 1, shown.size(), stdout);
    std::fflush(stdout);
    reply_ += piece;
    ++generated_;
  }

  // Runs id and returns what comes after it, one to `most` tokens.
  std::vector<int32_t> after(int32_t id, uint32_t most) {
    if (ahead_) {
      std::vector<int32_t> ids = ahead_->next(id, most, sampler_, [&](int32_t t) { return tok_.is_eog(t); });
      decode_gpu_ += ahead_->gpu_ms();
      return ids;
    }
    model_.forward(cache_, &id, 1, 1);
    decode_gpu_ += model_.gpu_ms();
    return {sampler_.sample(model_.logits(), model_.cfg().n_vocab)};
  }

  void cut(uint32_t n) {
    cache_.truncate(n);
    held_.resize(n);
  }

  Qwen3& model_;
  KvCache& cache_;
  const Tokenizer& tok_;
  Sampler sampler_;
  Speculator* ahead_;
  const bool terminal_ = isatty(STDOUT_FILENO) != 0;
  std::vector<int32_t> held_;     // the tokens of the cache
  std::vector<int32_t> waiting_;  // written, but not yet in the cache
  bool loaded_ = false;           // held_ comes from a file, and no turn has begun
  uint32_t reused_ = 0;
  std::string reply_;             // the last one, and where it starts in the cache
  uint32_t reply_at_ = 0;
  size_t fed_ = 0;
  uint32_t generated_ = 0, decoded_ = 0;
  double prefill_ms_ = 0, prefill_gpu_ = 0, decode_ms_ = 0, decode_gpu_ = 0;
};

int run(const Options& o) {
  // Everything that can refuse the job comes before the GPU: the file, the
  // model it describes, the prompt and the context length.
  const GgufFile f(o.model);
  const Qwen3Config cfg = read_qwen3_config(f);
  const Tokenizer tok(f);
  if (o.ctx > cfg.ctx_train)
    fatal("--ctx " + std::to_string(o.ctx) + " is more than the " + std::to_string(cfg.ctx_train) + " tokens the model was trained on");
  const std::string text = o.prompt_file.empty() ? o.prompt : read_prompt(o.prompt_file);
  Conversation talk(tok, o.system);
  std::vector<int32_t> prompt;
  if (o.raw) prompt = tok.encode(text, Specials::All);
  else if (!text.empty()) prompt = talk.say(text);
  if (prompt.empty() && !o.chat) fatal("the prompt has no tokens");
  if (!o.save_cache.empty()) check_replaceable(o.save_cache);  // now, not after the work
  if (prompt.size() + o.n_predict > o.ctx)
    fatal("prompt (" + std::to_string(prompt.size()) + " tokens) plus --n-predict " + std::to_string(o.n_predict) +
          " does not fit in --ctx " + std::to_string(o.ctx));

  // The memory the context needs, before any of it is allocated.
  constexpr uint32_t kChunk = 512;
  const bool fp16 = o.cache == "fp16", quantized = !fp16 || o.draft > 0;
  const uint64_t cache_bytes = (fp16 ? fp16_cache_bytes(cfg.dims(), o.ctx) : 0) +
                               (quantized ? rescue_layout(cfg.dims(), o.ctx, o.profile, kChunk).total_bytes() : 0);
  const uint64_t need = f.map_len() + cfg.activation_bytes(kChunk) + cache_bytes;
  Device dev;
  if (need > dev.max_working_set()) {
    char b[256];
    std::snprintf(b, sizeof b, "--ctx %u needs %.2f GB of GPU memory (weights %.2f GB, cache %.2f GB); recommendedMaxWorkingSetSize is %.2f GB",
                  o.ctx, double(need) / 1e9, double(f.map_len()) / 1e9, double(cache_bytes) / 1e9, double(dev.max_working_set()) / 1e9);
    fatal(b);
  }

  Allocator al(dev);
  Qwen3 model(dev, al, f, kChunk);
  std::unique_ptr<Fp16Cache> exact;
  std::unique_ptr<RescueKvCache> rkv;
  std::unique_ptr<PairedCache> pair;
  std::unique_ptr<Speculator> ahead;
  if (fp16) exact = std::make_unique<Fp16Cache>(dev, al, cfg.dims(), o.ctx);
  if (quantized) rkv = std::make_unique<RescueKvCache>(dev, al, cfg.dims(), o.ctx, o.profile, kChunk, model.key_facts(o.profile));
  KvCache* cache = fp16 ? static_cast<KvCache*>(exact.get()) : rkv.get();
  if (fp16 && quantized) {
    pair = std::make_unique<PairedCache>(*exact, *rkv);
    ahead = std::make_unique<Speculator>(model, *pair, *rkv, o.draft);
    cache = pair.get();
  }
  dev.commit_residency();

  Session session(model, *cache, tok, o.sampling, ahead.get());
  if (!o.load_cache.empty()) session.start_from(load_cache(o.load_cache, *cache, model_id(f)));
  if (!prompt.empty()) session.turn(prompt, o.n_predict);
  bool full = false;
  for (std::string line; o.chat && !full && read_message(line);) {
    if (line.empty()) continue;
    session.drop_thinking();
    prompt = talk.say(line);
    const uint32_t room = session.room(prompt.size());
    full = room == 0;
    if (!full) session.turn(prompt, std::min(room, o.n_predict));
  }

  if (!o.save_cache.empty()) save_cache(o.save_cache, *cache, session.held(), model_id(f));

  if (rkv) {
    const uint64_t bad = rkv->totals(0).nonfinite + rkv->totals(1).nonfinite;
    if (bad > 0)
      std::fprintf(stderr, "warning: %llu cached vectors hold a NaN or an infinity; the output is not reliable\n", (unsigned long long)bad);
  }
  if (o.stats) {
    const double fp16_bytes = double(cfg.n_layer) * cfg.n_kv * cfg.head_dim * 2 * 2 * cache->capacity();
    std::fprintf(stderr, "model: %s\n", cfg.describe().c_str());
    std::fprintf(stderr, "cache: %s, capacity %u tokens, %u used\n", cache->describe().c_str(), cache->capacity(), cache->length());
    std::fprintf(stderr, "cache allocated: %.1f MiB (FP16 for the same capacity: %.1f MiB, ratio %.2fx); in use %.1f MiB\n",
                 double(cache->allocated_bytes()) / 1048576.0, fp16_bytes / 1048576.0, fp16_bytes / double(cache->allocated_bytes()),
                 double(cache->used_bytes()) / 1048576.0);
    if (rkv) {
      for (int s = 0; s < 2; ++s) {
        const SealTotals t = rkv->totals(s);
        std::fprintf(stderr, "%s: sealed %llu vectors, rescued %llu (%.2f%%), overflow %llu, not finite %llu, pool %u rows per layer\n",
                     s == 0 ? "K" : "V", (unsigned long long)t.sealed, (unsigned long long)t.rescued,
                     t.sealed ? 100.0 * double(t.rescued) / double(t.sealed) : 0.0, (unsigned long long)t.overflow,
                     (unsigned long long)t.nonfinite, rkv->policy().slots());
      }
    }
    std::fprintf(stderr, "GPU memory: %.2f GB allocated, recommendedMaxWorkingSetSize %.2f GB, maxBufferLength %.2f GB\n",
                 double(al.total()) / 1e9, double(dev.max_working_set()) / 1e9, double(dev.max_buffer_length()) / 1e9);
    session.print_timings();
    std::fprintf(stderr, "%s", al.report().c_str());
  }
  if (full) fatal("the message does not fit: the context of " + std::to_string(o.ctx) + " tokens is full (see --ctx)");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  return run_main([&] {
    try {
      const Options o = parse_options(std::vector<std::string>(argv + 1, argv + argc));
      if (o.help) {
        std::fputs(usage_text(), stdout);
        return 0;
      }
      return run(o);
    } catch (const UsageError& e) {
      std::fprintf(stderr, "%srescuekv: %s\n", usage_text(), e.what());
      return 2;
    }
  });
}
