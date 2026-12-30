// rescuekv_kernels: GPU timings of the cache kernels and of whole Qwen3 steps.
//
//   rescuekv_kernels attn --out FILE.csv [--ctx 4096,8192,16384,32768,65536] [--chunk 1,32,512]
//                        [--runs 20] [--warm 3] [--layers 1] [--parts 0] [--profiles LIST]
//                        [--capacity 0] [--sustained 0] [--seconds 1] [--rest 0]
//   rescuekv_kernels e2e  --model GGUF --text FILE --out FILE.csv [--ctx 4096,8192,16384,32768,65536]
//                        [--runs 20] [--warm 3] [--parts 0] [--profiles LIST] [--by-kernel 0]
//                        [--capacity 0] [--sustained 0] [--seconds 1] [--rest 0]
//   rescuekv_kernels gemm --model GGUF --out FILE.csv [--tokens 32,128,512] [--runs 10]
//   rescuekv_kernels prompt --model GGUF --text FILE --tokens N [--offset 0] --out FILE
//   rescuekv_kernels sizes --model GGUF --out FILE.csv [--ctx 16384,32768,65536] [--profiles LIST]
//   rescuekv_kernels repeat --out FILE.csv [--ctx 8192] [--chunk 1,100] [--runs 100] [--profiles LIST]
//
// A results file is never overwritten: --out must name a new one. Every timed
// command buffer, warm-up included, also gets a row in FILE_rounds.csv, so that
// an interval or another statistic can be computed later.
//
// paired_speedup: how many times faster than FP16 in the same round, the median
// over the rounds. paired_lo and paired_hi are its 95% interval, a bootstrap of
// blocks of neighbouring rounds, which share heat and clocks.
//
// sizes: allocatedSize() of every buffer of a cache built for the model at
// each capacity (max chunk 512, as the CLI), and FP16 bytes / RescueKV bytes.
// No GPU work; one cache exists at a time.
//
// prompt: writes the text of N consecutive tokens of FILE, from token
// `offset` on, wrapping around at the end, for the Ollama reference
// (scripts/ollama_ref.sh), so both engines get prompts of the same length.
//
// repeat: runs the same forward again and again and counts the outputs that
// are not bit for bit the first one. It must find none; the exit status says
// so. Also of use under Metal's shader validation, whose instrumented kernels
// are not always exact (RESULTS.md).
//
// attn: synthetic activations (synth.h) drive the FP16 cache and one RescueKV
// cache per profile through `layers` layers of 32 query heads and 8 KV heads.
// For every context length the caches are filled to that many tokens; then a
// forward of `chunk` tokens (append, attention and, for RescueKV, the seal when
// one is due) is timed with GPUStartTime/GPUEndTime. Every run first restores
// the filled state, so all runs see the same context. The configurations take
// turns, in an order that rotates by one every round, so that they all run
// under the same changing conditions (heat, GPU clocks). Warm-up rounds do not
// count; the median of `runs` is reported.
// --parts sets the number of decode partitions per KV head; 0 leaves it to the
// caches. A profile ending in "@block" decodes with rkv_attn_map, one ending
// in "@tok" with rkv_attn_map_tok, instead of the kernel the cache would use.
// The seal is also timed alone, in split-seal mode (its own command buffer):
// for a 512-token chunk (16 blocks per head) and for the decode step that
// completes a block (one block per head).
//
// e2e: the same protocol for whole Qwen3 forwards (every layer, logits of the
// last token): one decode step and one 512-token prefill chunk at each
// context. Each cache is filled by running the model on the first `ctx`
// tokens of FILE, and the timed steps continue that text, so the rescue
// thresholds, Key means and pool are those of real use. The caches take turns
// during the fill too; its chunks are the "fill" rows of FILE_rounds.csv, with
// the tokens before the chunk as ctx. (Synthetic
// activations calibrate the thresholds on data unlike the model's: the timed
// prefill chunk, which runs the real model, then overflowed the pool.)
// A reference takes part in every round: an FP16 cache holding 64 tokens. Its
// steps do the same work outside attention as the others, under the same
// heat and clocks, so a step's time minus the reference's is that step's
// attention in the model, and the reference's own time, the same work at
// every context, shows how the GPU clocks moved during the run.
//
// With --by-kernel N, N more rounds of each step time every kernel by itself
// with GPU time stamps (Device::start_profile); FILE_kernels.csv gets the
// median time of each. Kernels that may overlap are one row.
//
// With --sustained N, N more rounds let every configuration work without a
// break for --seconds or longer, as in real use. Decode takes 32 steps in a
// row, so the seal counts as often as it happens; then the filled state is
// restored and the next 32 follow. FILE_sustained.csv gets, for every round,
// the mean GPU and wall time per token, the mean clock of the GPU and the
// energy it took (gpu_meter.h; the whole GPU, whoever uses it).
//
// The caches have room for --capacity tokens, or just for those of the test. A
// profile with further bits reads more of a cache that is not full.
//
// Filling the caches heats the Mac. --rest S waits S seconds after it, so that
// the rounds that follow start cooler.
//
// Bytes read by a decode step: the cache bytes holding tokens (used_bytes:
// codes, scales, directory, claimed pool rows and hot rows for RescueKV; every
// K and V row for FP16), plus, for e2e, the weights (every tensor except the
// token embedding, whose single row is negligible, unless it doubles as the
// output head). Effective GB/s divides them by the median time.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "bench_util.h"
#include "error.h"
#include "gguf.h"
#include "gpu_meter.h"
#include "machine.h"
#include "qwen3.h"
#include "rope_mean.h"
#include "stats.h"
#include "synth.h"
#include "tokenizer.h"
#include "weights.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

constexpr double kPeakGBs = 153.0;  // M5 memory bandwidth (section 4 of the design)
const char* kAttnProfiles = "k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-l2-5-ctrk,k3-v3-rot-l2-10-ctrk,k3-v3-rot-l2-5-int8-ctrk";
const char* kRepeatProfiles = "k3-v3-rot-l2-5-int8-ctrk,k3-v3-rot-l2-5-int8-ctrk@block,k3-v3-rot-l2-5-int8-ctrk@tok";
const char* kContexts = "4096,8192,16384,32768,65536";
constexpr uint32_t kMaxTokens = 1u << 20;  // of a context or a chunk given on the command line

struct Stats {
  double med = 0, p10 = 0, p90 = 0;
};

Stats stats(const std::vector<double>& v) { return {median(v), quantile(v, 0.1), quantile(v, 0.9)}; }

// See paired_speedup above. t[i] and fp[i] are of the same round.
Interval paired_speedup(const std::vector<double>& fp, const std::vector<double>& t) {
  return bootstrap(t.size(), cube_root_block(t.size()), [&](const std::vector<uint32_t>& drawn) {
    std::vector<double> ratio(drawn.size());
    for (size_t i = 0; i < drawn.size(); ++i) ratio[i] = fp[drawn[i]] / t[drawn[i]];
    return median(std::move(ratio));
  });
}

// The name of a second results file: FILE.csv -> FILE_what.csv.
std::string beside(const std::string& out, const std::string& what) {
  return (out.size() > 4 && out.ends_with(".csv") ? out.substr(0, out.size() - 4) : out) + "_" + what + ".csv";
}

// FILE_rounds.csv: the time of every command buffer behind FILE.csv.
class RoundLog {
 public:
  RoundLog(const std::string& out, const std::vector<std::string>& provenance)
      : csv_(beside(out, "rounds"), "", provenance, "ctx,tokens,what,config,round,order,kept,gpu_ms") {}
  void row(uint32_t ctx, uint32_t tokens, const std::string& what, const std::string& config, int round, size_t order, bool kept, double ms) {
    csv_.row("%u,%u,%s,%s,%d,%zu,%d,%.6f", ctx, tokens, what.c_str(), config.c_str(), round, order, kept ? 1 : 0, ms);
  }

 private:
  Csv csv_;
};

// What a series of rounds times: a step of `tokens` tokens at context `ctx`.
struct Series {
  uint32_t ctx, tokens;
  std::string what;
};

// One cache under test.
struct Config {
  std::string name;  // "fp16" or the profile spec
  std::unique_ptr<KvCache> cache;
  RescueKvCache* dk = nullptr;
  std::vector<uint8_t> state;  // after the fill
  uint64_t used = 0;           // used_bytes() after the fill
};

// A profile may name the decode kernel after an @.
std::string without_kernel(const std::string& s) { return s.substr(0, s.find('@')); }
RescueKvCache::DecodeKernel kernel_of(const std::string& s) {
  const std::string k = s.substr(std::min(s.size(), s.find('@')));
  if (k == "@block") return RescueKvCache::DecodeKernel::Block;
  if (k == "@tok") return RescueKvCache::DecodeKernel::Token;
  if (!k.empty()) fatal("unknown decode kernel in '" + s + "': @block or @tok");
  return RescueKvCache::DecodeKernel::Int8;
}

std::vector<std::string> profile_list(const ArgList& args, const std::string& def) {
  const std::vector<std::string> v = split_list(args.str("profiles", def));
  std::vector<std::string> plain;
  for (const std::string& s : v) {
    kernel_of(s);
    plain.push_back(without_kernel(s));
  }
  check_profiles(plain);
  return v;
}

// parts: decode partitions (the caches' target_parts) for every configuration.
std::vector<Config> make_configs(Device& dev, Allocator& al, const ModelDims& dims, uint32_t cap,
                                 const std::vector<std::string>& profiles, uint32_t max_chunk, uint32_t parts) {
  std::vector<Config> v;
  Config f;
  f.name = "fp16";
  f.cache = std::make_unique<Fp16Cache>(dev, al, dims, cap, parts);
  v.push_back(std::move(f));
  for (const std::string& s : profiles) {
    QuantProfile p;
    if (!parse_profile(without_kernel(s), p)) continue;  // FP16 is always the first configuration
    Config c;
    c.name = s;
    // Random data has no balance; the kernels do the same work with factors of 1.
    KeyFacts facts;
    if (p.balanced) facts.balance.assign(size_t(dims.n_layer) * dims.n_kv * RKV_D, 1.0f);
    facts.inv_freq = rope_frequencies(1e6);
    auto d = std::make_unique<RescueKvCache>(dev, al, dims, cap, p, max_chunk, facts, parts);
    d->prefer_decode_kernel(kernel_of(s));
    c.dk = d.get();
    c.cache = std::move(d);
    v.push_back(std::move(c));
  }
  return v;
}

// warm + runs rounds; each round calls fn on every configuration, in an order
// rotated by one per round. Returns the kept times per configuration.
template <class Fn>
std::vector<std::vector<double>> rounds(RoundLog& log, const Series& s, const std::vector<Config*>& cfg, int warm, int runs, Fn fn) {
  std::vector<std::vector<double>> t(cfg.size());
  for (int r = 0; r < warm + runs; ++r)
    for (size_t j = 0; j < cfg.size(); ++j) {
      const size_t c = (j + size_t(r)) % cfg.size();
      const double ms = fn(*cfg[c]);
      log.row(s.ctx, s.tokens, s.what, cfg[c]->name, r, j, r >= warm, ms);
      if (r >= warm) t[c].push_back(ms);
    }
  return t;
}

std::vector<Config*> pointers(std::vector<Config>& cfg, bool rescuekv_only) {
  std::vector<Config*> v;
  for (Config& c : cfg)
    if (!rescuekv_only || c.dk) v.push_back(&c);
  return v;
}

// FILE_sustained.csv, see --sustained above.
class Sustained {
 public:
  Sustained(const std::string& out, const std::vector<std::string>& provenance, int rounds, double seconds)
      : rounds_(rounds), seconds_(seconds), start_(Clock::now()) {
    if (rounds == 0) return;
    if (!meter_.available()) std::fprintf(stderr, "note: this Mac's GPU clock and energy cannot be read\n");
    csv_ = std::make_unique<Csv>(beside(out, "sustained"), "", provenance,
                                 "ctx,what,config,round,order,at_s,tokens,gpu_ms_per_token,wall_ms_per_token,gpu_mhz,"
                                 "gpu_mj_per_token,thermal");
  }

  // cycle(config) runs a cycle of s.tokens tokens and returns its GPU ms.
  // cfg[0] is the FP16 cache.
  template <class Fn>
  void run(const Series& s, const std::vector<Config*>& cfg, Fn cycle) {
    if (!csv_) return;
    std::vector<std::vector<double>> ms(cfg.size()), mj(cfg.size()), mhz(cfg.size());
    for (int r = 0; r < rounds_; ++r)
      for (size_t j = 0; j < cfg.size(); ++j) {
        const size_t c = (j + size_t(r)) % cfg.size();
        const Clock::time_point t0 = Clock::now();
        double gpu = 0, tokens = 0, wall = 0;
        meter_.start();
        while (wall < seconds_) {
          gpu += cycle(*cfg[c]);
          tokens += s.tokens;
          wall = seconds_since(t0);
        }
        const GpuMeter::Reading m = meter_.stop();
        ms[c].push_back(gpu / tokens);
        mj[c].push_back(m.joules * 1e3 / tokens);
        mhz[c].push_back(m.mhz);
        csv_->row("%u,%s,%s,%d,%zu,%.2f,%.0f,%.5f,%.5f,%.1f,%.4f,%s", s.ctx, s.what.c_str(), cfg[c]->name.c_str(), r, j,
                  seconds_since(start_), tokens, ms[c].back(), wall * 1e3 / tokens, m.mhz, mj[c].back(), thermal_state().c_str());
      }
    for (size_t c = 0; c < cfg.size(); ++c) {
      std::printf("sustained %-8s %6u  %-28s %9.4f ms %9.3f mJ per token at %4.0f MHz", s.what.c_str(), s.ctx, cfg[c]->name.c_str(),
                  median(ms[c]), median(mj[c]), median(mhz[c]));
      if (cfg[c]->dk) {
        const Interval t = paired_speedup(ms[0], ms[c]), e = paired_speedup(mj[0], mj[c]);
        std::printf("  FP16 takes %.3f [%.3f, %.3f] times the time, %.3f [%.3f, %.3f] times the energy", t.point, t.lo, t.hi, e.point,
                    e.lo, e.hi);
      }
      std::printf("\n");
    }
  }

 private:
  using Clock = std::chrono::steady_clock;
  static double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
  int rounds_;
  double seconds_;
  Clock::time_point start_;
  GpuMeter meter_;
  std::unique_ptr<Csv> csv_;
};

std::string describe_parts(uint32_t parts) {
  return parts != 0 ? "at most " + std::to_string(parts) + " decode partitions" : "the usual decode partitions of each cache";
}

std::string describe_rest(uint32_t rest) { return "pause after filling the caches: " + std::to_string(rest) + " s"; }
std::string describe_capacity(uint32_t capacity) {
  return "caches with room for " + (capacity == 0 ? "the tokens of the test" : std::to_string(capacity) + " tokens");
}

void pause(uint32_t rest) { std::this_thread::sleep_for(std::chrono::seconds(rest)); }

double rescued_pct(const RescueKvCache* d, int stream) {
  if (!d) return 0;
  const SealTotals t = d->totals(stream);
  return t.sealed ? 100.0 * double(t.rescued) / double(t.sealed) : 0.0;
}

uint64_t overflow(const RescueKvCache* d) { return d ? d->totals(0).overflow + d->totals(1).overflow : 0; }

void warn_conditions() {
  const std::string ps = power_source();
  if (ps != "AC Power") std::fprintf(stderr, "warning: running on %s; the design asks for mains power\n", ps.c_str());
  if (low_power_mode()) std::fprintf(stderr, "warning: Low Power Mode is on\n");
}

// GPU time of each matrix of layer 0 at the given token counts: `reps`
// products per command buffer, median over runs.
int run_gemm(const ArgList& args) {
  const std::string model = args.need("model");
  const std::vector<uint32_t> toks = args.nums("tokens", "32,128,512", 1, 4096);
  const int runs = static_cast<int>(args.num("runs", 10, 1, 1000)), reps = 8;
  const std::string out = args.need("out");
  args.check_used();
  Device dev;
  Allocator al(dev);
  const GgufFile f(model);
  read_qwen3_config(f);
  const WeightBuffers wb(al, f, dev.max_buffer_length());
  const char* names[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
  std::vector<Weight> ws;
  uint32_t max_in = 0, max_out = 0;
  for (const char* n : names) {
    const GgufTensor& t = f.need(std::string("blk.0.") + n + ".weight");
    Weight w;
    w.ref = wb.ref(t);
    w.type = t.type;
    w.n_in = static_cast<uint32_t>(t.ne[0]);
    w.n_out = static_cast<uint32_t>(t.rows());
    w.row_bytes = static_cast<uint32_t>(t.row_bytes());
    ws.push_back(w);
    max_in = std::max(max_in, w.n_in);
    max_out = std::max(max_out, w.n_out);
  }
  const uint32_t T = *std::max_element(toks.begin(), toks.end());
  Buffer x = al.alloc("bench", size_t(T) * max_in * 4), h = al.alloc("bench", size_t(T) * max_in * 2);
  Buffer y = al.alloc("bench", size_t(T) * max_out * 4);
  const MatmulInput in{x.get(), 0, h.get()};
  float* xp = x.as<float>();
  for (size_t i = 0; i < size_t(T) * max_in; ++i) xp[i] = float(int(i * 2654435761u % 2001u) - 1000) * 1e-3f;
  const std::vector<std::string> prov = {
      "rescuekv_kernels gemm, " + now_iso(), "device " + dev.name() + ", engine " + engine_id(),
      describe_model(f, file_id(model)), "conditions at start: " + run_conditions(),
      "GPU ms of one product Y = X W^T for the matrices of layer 0, the conversion of X to half included; " + std::to_string(reps) +
          " products per command buffer, median of " + std::to_string(runs) + " runs after 0.3 s of the same work"};
  Csv csv(out, "", prov, "matrix,type,n_in,n_out,tokens,median_ms,tflops");
  RoundLog log(out, prov);
  std::printf("%-12s %5s %6s %6s %6s %10s %8s\n", "matrix", "type", "n_in", "n_out", "tokens", "median ms", "TFLOPS");
  for (uint32_t n : toks) {
    double layer_ms = 0;
    for (size_t i = 0; i < ws.size(); ++i) {
      const Weight& w = ws[i];
      std::vector<double> t;
      // An idle GPU starts at a low clock.
      for (double busy_ms = 0; t.size() < size_t(runs);) {
        Cmd cmd(dev);
        for (int k = 0; k < reps; ++k) {
          if (uses_gemm(w, n)) encode_to_half(dev, cmd, in, n, w.n_in);
          encode_matmul(dev, cmd, w, in, y.get(), 0, w.n_out, n, false);
        }
        cmd.run();
        const bool keep = busy_ms > 300;
        busy_ms += cmd.gpu_ms();
        log.row(0, n, names[i], ggml_type_name(w.type), int(t.size()), 0, keep, cmd.gpu_ms() / reps);
        if (keep) t.push_back(cmd.gpu_ms() / reps);
      }
      const double ms = median(t), tf = 2.0 * n * w.n_in * w.n_out / (ms * 1e-3) / 1e12;
      layer_ms += ms;
      std::printf("%-12s %5s %6u %6u %6u %10.4f %8.2f\n", names[i], ggml_type_name(w.type), w.n_in, w.n_out, n, ms, tf);
      csv.row("%s,%s,%u,%u,%u,%.5f,%.3f", names[i], ggml_type_name(w.type), w.n_in, w.n_out, n, ms, tf);
    }
    std::printf("%-12s %5s %6s %6s %6u %10.4f\n", "layer total", "", "", "", n, layer_ms);
  }
  return 0;
}

int run_attn(const ArgList& args) {
  const std::vector<uint32_t> ctxs = args.nums("ctx", kContexts, 1, kMaxTokens);
  const std::vector<uint32_t> chunks = args.nums("chunk", "1,32,512", 1, 4096);
  const int runs = static_cast<int>(args.num("runs", 20, 1, 1000)), warm = static_cast<int>(args.num("warm", 3, 0, 1000));
  const uint32_t layers = static_cast<uint32_t>(args.num("layers", 1, 1, 256));
  const uint32_t parts = static_cast<uint32_t>(args.num("parts", 0, 0, 4096));
  const int sustain = static_cast<int>(args.num("sustained", 0, 0, 10000));
  const double seconds = static_cast<double>(args.num("seconds", 1, 1, 600));
  const uint32_t rest = static_cast<uint32_t>(args.num("rest", 0, 0, 3600));
  const uint32_t capacity = static_cast<uint32_t>(args.num("capacity", 0, 0, 2 * kMaxTokens));
  const std::vector<std::string> profiles = profile_list(args, kAttnProfiles);
  const std::string out = args.need("out");
  args.check_used();
  const ModelDims dims{layers, 32, 8, 128};
  const uint32_t max_chunk = std::max(512u, *std::max_element(chunks.begin(), chunks.end()));

  Device dev;
  Allocator al(dev);
  warn_conditions();
  const std::vector<std::string> prov = {
      "rescuekv_kernels attn, " + now_iso(), "device " + dev.name() + ", engine " + engine_id(),
      "conditions at start: " + run_conditions(),
      std::to_string(layers) + " layer(s), 32 query heads, 8 KV heads, head dim 128, synthetic activations, " + describe_parts(parts),
      describe_rest(rest), describe_capacity(capacity),
      "forward: GPU ms of one forward of `chunk` tokens on a cache holding `ctx` tokens (append, attention, the seal "
      "when due); seal: the seal alone in its own command buffer (chunk 512: 16 blocks per head; chunk 1: the decode "
      "step that completes a block, 1 block per head)",
      "median of " + std::to_string(runs) + " runs after " + std::to_string(warm) +
          " warm-up rounds, configurations alternating in a rotating order; paired_speedup: FP16 time / this time in the "
          "same round, median and 95% block-bootstrap interval",
      "decode rows: bytes_read = cache bytes holding tokens; GB/s = bytes_read / median; peak 153 GB/s"};
  Csv csv(out, "", prov,
          "cache,profile,ctx,chunk,what,median_ms,p10_ms,p90_ms,runs,bytes_read,gb_per_s,pct_of_peak,alloc_bytes,"
          "used_bytes,k_rescued_pct,v_rescued_pct,overflow,thermal,paired_speedup,paired_lo,paired_hi");
  RoundLog log(out, prov);
  Sustained sustained(out, prov, sustain, seconds);
  std::printf("%-34s %6s %5s %-7s %9s %8s %8s %9s %7s %10s  %s\n", "cache", "ctx", "chunk", "what", "median ms", "p10", "p90",
              "MB read", "GB/s", "alloc MB", "speedup in the same round");
  for (uint32_t ctx : ctxs) {
    const uint32_t cap = std::max(ctx + max_chunk + 64, capacity);
    std::vector<Config> cfg = make_configs(dev, al, dims, cap, profiles, max_chunk, parts);
    SynthDriver drv(dev, al, dims, max_chunk);
    for (Config& c : cfg) {
      drv.fill(*c.cache, ctx);
      c.state = c.cache->save();
      c.used = c.cache->used_bytes();
      if (overflow(c.dk)) std::fprintf(stderr, "warning: %s overflowed while filling to %u\n", c.name.c_str(), ctx);
    }
    pause(rest);
    // fp: the times of FP16 in the same rounds, where it has any.
    auto emit = [&](const Config& c, uint32_t n, const char* what, const std::vector<double>& t, const std::vector<double>* fp) {
      const Stats s = stats(t);
      const Interval x = fp ? paired_speedup(*fp, t) : Interval{};
      const bool decode = n == 1 && std::string(what) == "forward";
      const double bytes = decode ? double(c.used) : 0.0, gbs = decode ? bytes / (s.med * 1e-3) / 1e9 : 0.0;
      const std::string label = c.name == "fp16" ? "fp16" : "rescuekv " + c.name;
      std::printf("%-34s %6u %5u %-7s %9.4f %8.4f %8.4f %9.2f %7.1f %10.2f", label.c_str(), ctx, n, what, s.med, s.p10,
                  s.p90, bytes / 1e6, gbs, double(c.cache->allocated_bytes()) / 1e6);
      if (fp && c.dk) std::printf("  %.3f [%.3f, %.3f]", x.point, x.lo, x.hi);
      std::printf("\n");
      csv.row("%s,%s,%u,%u,%s,%.5f,%.5f,%.5f,%zu,%.0f,%.2f,%.1f,%llu,%llu,%.3f,%.3f,%llu,%s,%.4f,%.4f,%.4f", c.dk ? "rescuekv" : "fp16",
              c.name.c_str(), ctx, n, what, s.med, s.p10, s.p90, t.size(), bytes, gbs, 100.0 * gbs / kPeakGBs,
              (unsigned long long)c.cache->allocated_bytes(), (unsigned long long)c.used, rescued_pct(c.dk, 0),
              rescued_pct(c.dk, 1), (unsigned long long)overflow(c.dk), thermal_state().c_str(), x.point, x.lo, x.hi);
    };
    for (uint32_t n : chunks) {
      const auto t = rounds(log, {ctx, n, "forward"}, pointers(cfg, false), warm, runs, [&](Config& c) {
        c.cache->restore(c.state);
        return drv.forward(*c.cache, n);
      });
      for (size_t i = 0; i < cfg.size(); ++i) emit(cfg[i], n, "forward", t[i], &t[0]);
    }
    for (uint32_t n : chunks) {
      const uint32_t cycle = n == 1 ? RKV_BLOCK : n;
      sustained.run({ctx, cycle, n == 1 ? "decode" : "chunk of " + std::to_string(n)}, pointers(cfg, false), [&](Config& c) {
        double ms = 0;
        c.cache->restore(c.state);
        for (uint32_t i = 0; i < cycle; i += n) ms += drv.forward(*c.cache, n);
        return ms;
      });
    }
    const std::vector<Config*> dks = pointers(cfg, true);
    if (!dks.empty()) {
      const auto tp = rounds(log, {ctx, 512, "seal"}, dks, warm, runs, [&](Config& c) {
        c.cache->restore(c.state);
        c.dk->set_split_seal(true);
        double seal = 0;
        drv.forward(*c.cache, 512, &seal);
        c.dk->set_split_seal(false);
        return seal;
      });
      const auto td = rounds(log, {ctx, 1, "seal"}, dks, warm, runs, [&](Config& c) {
        c.cache->restore(c.state);
        drv.forward(*c.cache, 31);  // the next decode step completes a block
        c.dk->set_split_seal(true);
        double seal = 0;
        drv.forward(*c.cache, 1, &seal);
        c.dk->set_split_seal(false);
        return seal;
      });
      for (size_t i = 0; i < dks.size(); ++i) {
        emit(*dks[i], 512, "seal", tp[i], nullptr);
        emit(*dks[i], 1, "seal", td[i], nullptr);
      }
    }
  }
  return 0;
}

int run_e2e(const ArgList& args) {
  const std::string model_path = args.need("model");
  const std::string text_path = args.need("text");  // the caches are filled by running the model on it
  const std::vector<uint32_t> ctxs = args.nums("ctx", kContexts, 1, kMaxTokens);
  const int runs = static_cast<int>(args.num("runs", 20, 1, 1000)), warm = static_cast<int>(args.num("warm", 3, 0, 1000));
  const std::vector<std::string> profiles = profile_list(args, "k3-v3-rot-l2-5-int8-ctrk");
  const std::string out = args.need("out");
  const uint32_t parts = static_cast<uint32_t>(args.num("parts", 0, 0, 4096));
  const int by_kernel = static_cast<int>(args.num("by-kernel", 0, 0, 1000));
  const int sustain = static_cast<int>(args.num("sustained", 0, 0, 10000));
  const double seconds = static_cast<double>(args.num("seconds", 1, 1, 600));
  const uint32_t rest = static_cast<uint32_t>(args.num("rest", 0, 0, 3600));
  const uint32_t capacity = static_cast<uint32_t>(args.num("capacity", 0, 0, 2 * kMaxTokens));
  args.check_used();
  constexpr uint32_t kChunk = 512;

  Device dev;
  Allocator al(dev);
  GgufFile f(model_path);
  Qwen3 model(dev, al, f, kChunk);
  const ModelDims dims = model.cfg().dims();
  uint64_t wbytes = 0;
  for (const GgufTensor& t : f.tensors())
    if (t.name != "token_embd.weight" || model.cfg().tied_output) wbytes += t.nbytes;
  warn_conditions();
  // The text, as one token stream that wraps around at its end.
  const std::vector<int32_t> text = Tokenizer(f).encode(read_file(text_path), Specials::None);
  if (text.empty()) fatal(text_path + " has no tokens");

  const std::vector<std::string> prov = {
      "rescuekv_kernels e2e, " + now_iso(), "device " + dev.name() + ", engine " + engine_id(),
      describe_model(f, file_id(model_path)) + "; " + model.cfg().describe(), "text " + file_id(text_path).describe(),
      "conditions at start: " + run_conditions(),
      describe_parts(parts), describe_rest(rest), describe_capacity(capacity),
      "GPU ms of one whole forward (every layer, logits of the last token) on caches filled by running the "
      "model on the first `ctx` tokens of the text (" + std::to_string(text.size()) +
          " tokens, wrapping around), in chunks of " + std::to_string(kChunk) +
          ": a decode step, and a prefill chunk of " + std::to_string(kChunk) + " tokens, continuing the text",
      "median of " + std::to_string(runs) + " runs after " + std::to_string(warm) +
          " warm-up rounds, configurations alternating in a rotating order",
      "decode bytes_read = weights read per token (" + std::to_string(wbytes) +
          " bytes) + cache bytes holding tokens; ceiling_speedup = (weights + FP16 cache) / (weights + this "
          "cache), the most a decode step can gain at equal bandwidth (section 4 of the design)",
      "speedup_vs_fp16: ratio of the medians; paired_speedup: FP16 time / this time in the same round, median and 95% "
      "block-bootstrap interval",
      "fp16-ref64 rows: an FP16 cache holding 64 tokens, timed in the same rounds as the other rows of that "
      "ctx; it does all the work of a step outside attention, so (a row's time - this one's) is that step's "
      "attention in the model; k/v_rescued_pct and overflow: as the last run of that step left the cache"};
  Csv csv(out, "", prov,
          "cache,profile,ctx,step,median_ms,p10_ms,p90_ms,runs,tokens_per_s,bytes_read,gb_per_s,pct_of_peak,alloc_bytes,"
          "used_bytes,speedup_vs_fp16,ceiling_speedup,k_rescued_pct,v_rescued_pct,overflow,thermal,paired_speedup,paired_lo,"
          "paired_hi");
  RoundLog log(out, prov);
  Sustained sustained(out, prov, sustain, seconds);
  std::unique_ptr<Csv> kernels;
  if (by_kernel > 0)
    kernels = std::make_unique<Csv>(beside(out, "kernels"), "", prov,
                                    "cache,profile,ctx,step,kernel,dispatches,median_ms,min_ms,max_ms,rounds");
  std::printf("weights read per decode step: %.3f GB; peak %.0f GB/s\n", double(wbytes) / 1e9, kPeakGBs);
  std::printf("%-34s %6s %-8s %9s %8s %8s %8s %7s %8s  %s\n", "cache", "ctx", "step", "median ms", "p10", "p90", "tok/s",
              "GB/s", "ceiling", "speedup in the same round");
  constexpr uint32_t kRef = 64;
  Config ref;
  ref.name = "fp16-ref64";
  ref.cache = std::make_unique<Fp16Cache>(dev, al, dims, kRef + kChunk + 64);
  {
    std::vector<int32_t> t(kRef);
    for (uint32_t i = 0; i < kRef; ++i) t[i] = text[i % text.size()];
    model.forward(*ref.cache, t.data(), kRef, 0);
    ref.state = ref.cache->save();
    ref.used = ref.cache->used_bytes();
  }
  for (uint32_t ctx : ctxs) {
    const uint32_t cap = std::max(ctx + kChunk + 64, capacity);
    std::vector<Config> cfg = make_configs(dev, al, dims, cap, profiles, kChunk, parts);
    // Keep 1.5 GB for activations.
    while (al.total() + uint64_t(1.5e9) > dev.max_working_set() && cfg.size() > 2) {
      std::fprintf(stderr, "note: ctx %u: dropping %s to fit the GPU working set\n", ctx, cfg.back().name.c_str());
      cfg.pop_back();
    }
    if (al.total() + uint64_t(1.5e9) > dev.max_working_set()) {
      std::fprintf(stderr, "note: skipping ctx %u: caches need %.2f GB, working set %.2f GB\n", ctx,
                   double(al.total()) / 1e9, double(dev.max_working_set()) / 1e9);
      continue;
    }
    // Tokens 0 .. ctx-1 fill the cache; the timed steps take the next ones.
    std::vector<int32_t> toks(ctx + kChunk);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = text[i % text.size()];
    // The caches take turns, chunk by chunk, so that the times of the fill can be compared too.
    std::vector<double> fill_ms(cfg.size(), 0.0);
    for (uint32_t pos = 0, r = 0; pos < ctx; pos += kChunk, ++r)
      for (size_t j = 0; j < cfg.size(); ++j) {
        const size_t c = (j + r) % cfg.size();
        const uint32_t n = std::min(kChunk, ctx - pos);
        model.forward(*cfg[c].cache, toks.data() + pos, n, 0);
        log.row(pos, n, "fill", cfg[c].name, static_cast<int>(r), j, true, model.gpu_ms());
        fill_ms[c] += model.gpu_ms();
      }
    for (size_t i = 0; i < cfg.size(); ++i) {
      Config& c = cfg[i];
      c.state = c.cache->save();
      c.used = c.cache->used_bytes();
      std::printf("filled %s to %u tokens: %.2f s of GPU time, %.3f times FP16's\n", c.name.c_str(), ctx, fill_ms[i] / 1000.0,
                  fill_ms[i] / fill_ms[0]);
      if (overflow(c.dk)) std::fprintf(stderr, "warning: %s overflowed while filling to %u\n", c.name.c_str(), ctx);
    }
    pause(rest);
    // Rescue counters as each round leaves them: the fill plus one timed step.
    struct After {
      double k_pct = 0, v_pct = 0;
      uint64_t overflow = 0;
    };
    std::vector<After> after[2];
    std::vector<Config*> all = pointers(cfg, false);
    all.push_back(&ref);
    auto record = [&](std::vector<After>& v) {
      for (const Config* c : all) v.push_back({rescued_pct(c->dk, 0), rescued_pct(c->dk, 1), overflow(c->dk)});
    };
    // Each cache continues the text from where its fill stopped.
    const auto td = rounds(log, {ctx, 1, "decode"}, all, warm, runs, [&](Config& c) {
      c.cache->restore(c.state);
      model.forward(*c.cache, toks.data() + c.cache->length(), 1, 1);
      return model.gpu_ms();
    });
    record(after[0]);
    const auto tp = rounds(log, {ctx, kChunk, "prefill"}, all, warm, runs, [&](Config& c) {
      c.cache->restore(c.state);
      model.forward(*c.cache, toks.data() + c.cache->length(), kChunk, 1);
      return model.gpu_ms();
    });
    record(after[1]);
    sustained.run({ctx, RKV_BLOCK, "decode"}, all, [&](Config& c) {
      double ms = 0;
      c.cache->restore(c.state);
      for (uint32_t i = 0; i < RKV_BLOCK; ++i) {
        model.forward(*c.cache, toks.data() + c.cache->length(), 1, 1);
        ms += model.gpu_ms();
      }
      return ms;
    });
    sustained.run({ctx, kChunk, "prefill"}, all, [&](Config& c) {
      c.cache->restore(c.state);
      model.forward(*c.cache, toks.data() + c.cache->length(), kChunk, 1);
      return model.gpu_ms();
    });
    if (kernels) {
      // [step][configuration][kernel]: its time in each round
      std::vector<std::map<std::string, std::vector<Device::KernelTime>>> times[2];
      for (int step = 0; step < 2; ++step) {
        times[step].resize(all.size());
        for (int r = 0; r < by_kernel; ++r)
          for (size_t i = 0; i < all.size(); ++i) {
            const size_t at = (i + size_t(r)) % all.size();
            Config& c = *all[at];
            c.cache->restore(c.state);
            dev.start_profile();
            model.forward(*c.cache, toks.data() + c.cache->length(), step == 0 ? 1 : kChunk, 1);
            for (const auto& [name, t] : dev.stop_profile()) times[step][at][name].push_back(t);
          }
        for (size_t i = 0; i < all.size(); ++i)
          for (const auto& [name, t] : times[step][i]) {
            std::vector<double> ms;
            for (const Device::KernelTime& x : t) ms.push_back(x.ms);
            kernels->row("%s,%s,%u,%s,%s,%llu,%.4f,%.4f,%.4f,%zu", all[i]->dk ? "rescuekv" : "fp16", all[i]->name.c_str(), ctx,
                         step == 0 ? "decode" : "prefill", name.c_str(), (unsigned long long)t[0].dispatches, median(ms),
                         *std::min_element(ms.begin(), ms.end()), *std::max_element(ms.begin(), ms.end()), ms.size());
          }
      }
    }
    const double fp_dec = median(td[0]), fp_pre = median(tp[0]);
    for (size_t i = 0; i < all.size(); ++i) {
      const Config& c = *all[i];
      const bool is_ref = all[i] == &ref;
      const std::string label = is_ref ? "fp16, 64 tokens (reference)" : c.dk ? "rescuekv " + c.name : "fp16";
      for (int step = 0; step < 2; ++step) {
        const Stats s = stats(step == 0 ? td[i] : tp[i]);
        const Interval x = is_ref ? Interval{} : step == 0 ? paired_speedup(td[0], td[i]) : paired_speedup(tp[0], tp[i]);
        const uint32_t n = step == 0 ? 1 : kChunk;
        const double bytes = step == 0 ? double(wbytes + c.used) : 0.0;
        const double gbs = step == 0 ? bytes / (s.med * 1e-3) / 1e9 : 0.0;
        const double speedup = is_ref ? 0.0 : (step == 0 ? fp_dec : fp_pre) / s.med;
        const double ceiling =
            step == 0 && !is_ref ? double(wbytes + cfg[0].used) / double(wbytes + c.used) : 0.0;
        std::printf("%-34s %6u %-8s %9.3f %8.3f %8.3f %8.1f %7.1f %8.3f", label.c_str(), ctx,
                    step == 0 ? "decode" : "prefill", s.med, s.p10, s.p90, n / (s.med * 1e-3), gbs, ceiling);
        if (c.dk) std::printf("  %.3f [%.3f, %.3f]", x.point, x.lo, x.hi);
        std::printf("\n");
        csv.row("%s,%s,%u,%s,%.4f,%.4f,%.4f,%zu,%.2f,%.0f,%.2f,%.1f,%llu,%llu,%.4f,%.4f,%.3f,%.3f,%llu,%s,%.4f,%.4f,%.4f",
                c.dk ? "rescuekv" : "fp16", c.name.c_str(), ctx, step == 0 ? "decode" : "prefill", s.med, s.p10, s.p90,
                step == 0 ? td[i].size() : tp[i].size(), n / (s.med * 1e-3), bytes, gbs, 100.0 * gbs / kPeakGBs,
                (unsigned long long)c.cache->allocated_bytes(), (unsigned long long)c.used, speedup, ceiling,
                after[step][i].k_pct, after[step][i].v_pct, (unsigned long long)after[step][i].overflow,
                thermal_state().c_str(), x.point, x.lo, x.hi);
      }
    }
  }
  return 0;
}

int run_sizes(const ArgList& args) {
  const std::string model_path = args.need("model");
  const std::vector<uint32_t> ctxs = args.nums("ctx", "16384,32768,65536", 1, kMaxTokens);
  const std::vector<std::string> profiles = profile_list(
      args, "k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-l2-5-ctrk,k3-v3-rot-l2-10-ctrk,k3-v3-rot-l2-2.5-int8-ctrk,"
            "k3-v3-rot-l2-5-int8-ctrk,k4-v3-rot-l2-2-ctrk,k8-v3-rot-l2-2.5");
  const std::string out = args.need("out");
  args.check_used();
  Device dev;
  Allocator al(dev);
  const GgufFile f(model_path);
  const Qwen3Config cfg = read_qwen3_config(f);
  const ModelDims dims = cfg.dims();
  Csv csv(out, "",
          {"rescuekv_kernels sizes, " + now_iso(), "device " + dev.name() + ", engine " + engine_id(),
           describe_model(f, file_id(model_path)) + "; " + cfg.describe(),
           "alloc_bytes: allocatedSize() of every buffer of the cache (codes, scales, directory, pool, hot window, "
           "prefill scratch for 512-token chunks, counters, thresholds, Key means); spec_ratio: 16 / (b + 16/128 + "
           "64/(32*128) + pool bits), averaged over K and V, without the hot window"},
          "cache,profile,ctx,alloc_bytes,ratio_vs_fp16,spec_ratio");
  std::printf("%-30s %6s %14s %8s %8s\n", "cache", "ctx", "alloc bytes", "ratio", "formula");
  for (uint32_t ctx : ctxs) {
    uint64_t fp = 0;
    {
      Fp16Cache c(dev, al, dims, ctx);
      fp = c.allocated_bytes();
    }
    std::printf("%-30s %6u %14llu %8.3f %8s\n", "fp16", ctx, (unsigned long long)fp, 1.0, "");
    csv.row("fp16,fp16,%u,%llu,1.0000,1.0000", ctx, (unsigned long long)fp);
    for (const std::string& s : profiles) {
      QuantProfile p;
      if (!parse_profile(s, p)) continue;
      RescueKvCache c(dev, al, dims, ctx, p, 512);
      const uint64_t b = c.allocated_bytes();
      auto bits = [&](int b_) {
        const double pool = p.pool() ? (p.pool8 ? p.rho * (8.0 + 16.0 / 128) : p.rho * 16.0) : 0.0;
        return b_ + 16.0 / 128 + 64.0 / (32 * 128) + pool;
      };
      const double formula = 16.0 / (0.5 * (bits(p.kbits) + bits(p.vbits)));
      std::printf("%-30s %6u %14llu %8.3f %8.3f\n", s.c_str(), ctx, (unsigned long long)b, double(fp) / double(b), formula);
      csv.row("rescuekv,%s,%u,%llu,%.4f,%.4f", s.c_str(), ctx, (unsigned long long)b, double(fp) / double(b), formula);
    }
  }
  return 0;
}

int run_repeat(const ArgList& args) {
  const std::vector<uint32_t> ctxs = args.nums("ctx", "8192", 1, kMaxTokens), chunks = args.nums("chunk", "1,100", 1, 4096);
  const int runs = static_cast<int>(args.num("runs", 100, 2, 1000000));
  const std::vector<std::string> profiles = profile_list(args, kRepeatProfiles);
  const std::string out = args.need("out");
  args.check_used();
  const ModelDims dims{1, 32, 8, 128};
  const uint32_t max_chunk = std::max(512u, *std::max_element(chunks.begin(), chunks.end()));
  std::string validation;
  for (const char* v : {"MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION", "MTL_SHADER_VALIDATION_RESOURCE_USAGE"})
    if (const char* s = std::getenv(v)) validation += std::string(validation.empty() ? "" : ", ") + v + "=" + s;
  Device dev;
  Allocator al(dev);
  Csv csv(out, "",
          {"rescuekv_kernels repeat, " + now_iso(), "device " + dev.name() + ", engine " + engine_id(),
           "conditions at start: " + run_conditions(), "Metal validation: " + (validation.empty() ? "off" : validation),
           "one layer, 32 query heads, 8 KV heads, synthetic activations; the same forward of `chunk` tokens `runs` times from the "
           "same state; differing: runs whose attention output is not bit for bit that of the first"},
          "cache,profile,ctx,chunk,runs,differing");
  SynthDriver drv(dev, al, dims, max_chunk);
  bool all = true;
  for (uint32_t ctx : ctxs)
    for (Config& c : make_configs(dev, al, dims, ctx + max_chunk + 64, profiles, max_chunk, 0)) {
      drv.fill(*c.cache, ctx);
      c.state = c.cache->save();
      for (uint32_t n : chunks) {
        std::vector<uint8_t> first(size_t(n) * dims.n_head * dims.head_dim * sizeof(float));
        int differing = 0;
        for (int r = 0; r < runs; ++r) {
          c.cache->restore(c.state);
          drv.forward(*c.cache, n);
          if (r == 0) std::memcpy(first.data(), drv.output(0).data(), first.size());
          else differing += std::memcmp(first.data(), drv.output(0).data(), first.size()) != 0;
        }
        all = all && differing == 0;
        std::printf("%-34s %6u tokens, chunk %4u: %d of %d runs differ\n", c.name.c_str(), ctx, n, differing, runs);
        csv.row("%s,%s,%u,%u,%d,%d", c.dk ? "rescuekv" : "fp16", c.name.c_str(), ctx, n, runs, differing);
      }
    }
  return all ? 0 : 1;
}

int run_prompt(const ArgList& args) {
  const std::string model_path = args.need("model"), text_path = args.need("text"), out = args.need("out");
  const long n = args.num("tokens", 0, 1, kMaxTokens), offset = args.num("offset", 0, 0, 1l << 40);
  args.check_used();
  if (n < 1) fatal("--tokens is required");
  const GgufFile f(model_path);
  const Tokenizer tok(f);
  const std::vector<int32_t> all = tok.encode(read_file(text_path), Specials::None);
  if (all.empty()) fatal(text_path + " has no tokens");
  std::vector<int32_t> ids(static_cast<size_t>(n));
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = all[(size_t(offset) + i) % all.size()];
  const std::string text = tok.decode(ids);
  std::ofstream o(out, std::ios::binary);
  o << text;
  if (!o) fatal("cannot write " + out);
  std::printf("%s: %ld tokens of %s (%zu in the file), %zu tokens when encoded again\n", out.c_str(), n,
              text_path.c_str(), all.size(), tok.encode(text, Specials::None).size());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  return run_main([&] {
    const std::string mode = argc < 2 ? "" : argv[1];
    int (*const run)(const ArgList&) = mode == "attn"     ? run_attn
                                       : mode == "e2e"    ? run_e2e
                                       : mode == "gemm"   ? run_gemm
                                       : mode == "prompt" ? run_prompt
                                       : mode == "repeat" ? run_repeat
                                       : mode == "sizes"  ? run_sizes
                                                          : nullptr;
    if (!run) {
      std::fprintf(stderr, "usage: rescuekv_kernels attn|e2e|gemm|prompt|repeat|sizes [options]\n");
      return 2;
    }
    const ArgList args(argc, argv, 2);
    const KeepAwake awake("rescuekv_kernels " + mode, mode == "attn" || mode == "e2e" || mode == "gemm");
    return run(args);
  });
}
