// rescuekv: run Qwen3 from a GGUF file with an FP16 or RescueKV KV cache.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "allocator.h"
#include "device.h"
#include "gguf.h"
#include "kv_cache.h"
#include "qwen3.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace rkv;

namespace {

struct Options {
  std::string model, prompt, system;
  std::string cache = "rescuekv";
  uint32_t ctx = 4096;
  int n_predict = 256;
  bool raw = false;
  bool stats = false;
  SamplerConfig sampling;
  // RescueKV profile. The defaults: the profile chosen in phase 4 (K3/V3,
  // rotation, L2 rescue, centered Keys), with the pool of DECISIONS.md D14,
  // 5% of tokens in INT8 rows, which takes the memory of a 2.5% FP16 pool.
  int kbits = 3, vbits = 3;
  bool rotate = true;
  std::string rescue = "l2";
  double rho = 0.05;
  std::string pool = "int8";
  std::string center = "k";
};

void usage() {
  std::fprintf(stderr,
               "usage: rescuekv --model <file.gguf> --prompt <text> [options]\n"
               "  --ctx N            context capacity in tokens (default 4096)\n"
               "  --n-predict N      tokens to generate (default 256)\n"
               "  --system TEXT      system message for the chat template\n"
               "  --raw              send the prompt as is, without the chat template\n"
               "  --temp T --top-k K --top-p P --seed S   sampling (default greedy)\n"
               "  --cache rescuekv|fp16   KV cache (default rescuekv)\n"
               "  RescueKV profile (defaults: K3/V3, rotation, L2 rescue of 5%% into INT8 rows, centered Keys):\n"
               "  --kbits 3|4|8 --vbits 3|4|8\n"
               "  --rotate on|off    sign-randomized Hadamard rotation of every stored vector\n"
               "  --rescue none|l2|norm|random --rho R   rescue trigger and pool size (share of tokens)\n"
               "  --pool fp16|int8   pool row format\n"
               "  --center k|none    subtract a per-head Key mean before quantizing\n"
               "  --stats            print cache size, rescue counters and timings\n");
}

QuantProfile profile_of(const Options& o) {
  QuantProfile p;
  p.kbits = o.kbits;
  p.vbits = o.vbits;
  p.rotate = o.rotate;
  p.rho = o.rho;
  if (o.rescue == "none") p.trigger = RKV_TRIG_NONE;
  else if (o.rescue == "l2") p.trigger = RKV_TRIG_L2;
  else if (o.rescue == "norm") p.trigger = RKV_TRIG_NORM;
  else if (o.rescue == "random") p.trigger = RKV_TRIG_RAND;
  else fatal("--rescue must be none, l2, norm or random");
  if (o.center == "k") p.center = 1;
  else if (o.center == "none") p.center = 0;
  else fatal("--center must be k or none");
  if (o.pool == "int8") p.pool8 = true;
  else if (o.pool != "fp16") fatal("--pool must be fp16 or int8");
  return p;
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { usage(); fatal("missing value for " + a); }
      return argv[++i];
    };
    if (a == "--model") o.model = next();
    else if (a == "--prompt") o.prompt = next();
    else if (a == "--system") o.system = next();
    else if (a == "--ctx") o.ctx = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--n-predict") o.n_predict = std::stoi(next());
    else if (a == "--raw") o.raw = true;
    else if (a == "--stats") o.stats = true;
    else if (a == "--temp") o.sampling.temperature = std::stof(next());
    else if (a == "--top-k") o.sampling.top_k = std::stoi(next());
    else if (a == "--top-p") o.sampling.top_p = std::stof(next());
    else if (a == "--seed") o.sampling.seed = std::stoull(next());
    else if (a == "--cache") o.cache = next();
    else if (a == "--kbits") o.kbits = std::stoi(next());
    else if (a == "--vbits") o.vbits = std::stoi(next());
    else if (a == "--rotate") {
      const std::string v = next();
      if (v != "on" && v != "off") fatal("--rotate must be on or off");
      o.rotate = v == "on";
    }
    else if (a == "--rescue") o.rescue = next();
    else if (a == "--rho") o.rho = std::stod(next());
    else if (a == "--pool") o.pool = next();
    else if (a == "--center") o.center = next();
    else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
    else { usage(); fatal("unknown option " + a); }
  }
  if (o.model.empty() || o.prompt.empty()) { usage(); std::exit(2); }
  return o;
}

std::string chat(const Options& o) {
  if (o.raw) return o.prompt;
  std::string s;
  if (!o.system.empty()) s += "<|im_start|>system\n" + o.system + "<|im_end|>\n";
  return s + "<|im_start|>user\n" + o.prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
  const Options o = parse(argc, argv);
  Device dev;
  Allocator al(dev);
  GgufFile f(o.model);
  Qwen3 model(dev, al, f);
  Tokenizer tok(f);
  const std::vector<int32_t> prompt = tok.encode(chat(o));
  if (prompt.size() + static_cast<size_t>(o.n_predict) > o.ctx)
    fatal("prompt (" + std::to_string(prompt.size()) + " tokens) plus --n-predict does not fit in --ctx " + std::to_string(o.ctx));

  std::unique_ptr<KvCache> cache;
  RescueKvCache* rkv = nullptr;
  if (o.cache == "fp16") {
    cache = std::make_unique<Fp16Cache>(dev, al, model.cfg().dims(), o.ctx);
  } else if (o.cache == "rescuekv") {
    auto d = std::make_unique<RescueKvCache>(dev, al, model.cfg().dims(), o.ctx, profile_of(o), model.max_chunk());
    rkv = d.get();
    cache = std::move(d);
  } else {
    fatal("--cache must be rescuekv or fp16");
  }
  // Refuse a context that does not fit: weights, cache and activations
  // against the GPU's recommended working set.
  if (al.total() > dev.max_working_set()) {
    char b[256];
    std::snprintf(b, sizeof b, "--ctx %u needs %.2f GB of GPU memory; recommendedMaxWorkingSetSize is %.2f GB "
                  "(maxBufferLength %.2f GB)", o.ctx, al.total() / 1e9, dev.max_working_set() / 1e9,
                  dev.max_buffer_length() / 1e9);
    fatal(b);
  }
  dev.commit_residency();

  const double t0 = now_ms();
  model.prefill(*cache, prompt);
  const double t1 = now_ms();
  const double prefill_gpu = model.gpu_ms();

  Sampler sampler(o.sampling);
  const uint32_t V = model.cfg().n_vocab;
  int generated = 0;
  double decode_gpu = 0;
  const double t2 = now_ms();
  for (; generated < o.n_predict; ++generated) {
    const int32_t id = sampler.sample(model.logits(), V);
    if (tok.is_eog(id)) break;
    const std::string piece = tok.piece(id);
    std::fwrite(piece.data(), 1, piece.size(), stdout);
    std::fflush(stdout);
    if (generated + 1 == o.n_predict) { ++generated; break; }
    model.forward(*cache, &id, 1, 1);
    decode_gpu += model.gpu_ms();
  }
  const double t3 = now_ms();
  std::printf("\n");
  std::fflush(stdout);

  if (o.stats) {
    const Qwen3Config& c = model.cfg();
    const double fp16_bytes = double(c.n_layer) * c.n_kv * c.head_dim * 2 * 2 * cache->capacity();
    std::fprintf(stderr, "model: %s\n", c.describe().c_str());
    std::fprintf(stderr, "cache: %s, capacity %u tokens, %u used\n", cache->describe().c_str(), cache->capacity(), cache->length());
    std::fprintf(stderr, "cache allocated: %.1f MiB (FP16 for the same capacity: %.1f MiB, ratio %.2fx); in use %.1f MiB\n",
                 cache->allocated_bytes() / 1048576.0, fp16_bytes / 1048576.0, fp16_bytes / double(cache->allocated_bytes()),
                 cache->used_bytes() / 1048576.0);
    if (rkv) {
      for (int s = 0; s < 2; ++s) {
        const SealTotals t = rkv->totals(s);
        std::fprintf(stderr, "%s: sealed %llu vectors, rescued %llu (%.2f%%), overflow %llu, pool %u rows per layer\n",
                     s == 0 ? "K" : "V", (unsigned long long)t.sealed, (unsigned long long)t.rescued,
                     t.sealed ? 100.0 * double(t.rescued) / double(t.sealed) : 0.0, (unsigned long long)t.overflow,
                     rkv->policy().slots());
      }
    }
    std::fprintf(stderr, "GPU memory: %.2f GB allocated, recommendedMaxWorkingSetSize %.2f GB, maxBufferLength %.2f GB\n",
                 al.total() / 1e9, dev.max_working_set() / 1e9, dev.max_buffer_length() / 1e9);
    std::fprintf(stderr, "prefill: %zu tokens, %.1f ms wall, %.1f ms GPU, %.1f tok/s\n", prompt.size(), t1 - t0, prefill_gpu,
                 prompt.size() / ((t1 - t0) / 1000.0));
    if (generated > 1)
      std::fprintf(stderr, "decode: %d tokens, %.1f ms wall, %.1f ms GPU, %.1f tok/s\n", generated, t3 - t2, decode_gpu,
                   (generated - 1) / ((t3 - t2) / 1000.0));
    std::fprintf(stderr, "%s", al.report().c_str());
  }
  return 0;
}
