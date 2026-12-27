// rescuekv_kernels: GPU timings of the cache kernels and of whole Qwen3 steps.
//
//   rescuekv_kernels attn [--ctx 4096,8192,16384,32768,65536] [--chunk 1,32,512]
//                        [--runs 20] [--warm 3] [--layers 1] [--parts 64] [--profiles LIST]
//                        [--out results/kernels_attn.csv]
//   rescuekv_kernels e2e  --model GGUF --text FILE [--ctx 4096,8192,16384,32768,65536] [--runs 20]
//                        [--warm 3] [--parts 64] [--profiles LIST] [--out results/e2e.csv]
//   rescuekv_kernels gemm --model GGUF [--tokens 32,128,512] [--runs 10] [--out results/kernels_gemm.csv]
//   rescuekv_kernels prompt --model GGUF --text FILE --tokens N [--offset 0] --out FILE
//   rescuekv_kernels sizes --model GGUF [--ctx 16384,32768,65536] [--profiles LIST] [--out results/sizes.csv]
//
// sizes: allocatedSize() of every buffer of a cache built for the model at
// each capacity (max chunk 512, as the CLI), and FP16 bytes / RescueKV bytes.
// No GPU work; one cache exists at a time.
//
// prompt: writes the text of N consecutive tokens of FILE, from token
// `offset` on, wrapping around at the end, for the Ollama reference
// (scripts/ollama_ref.sh), so both engines get prompts of the same length.
//
// attn: synthetic activations (synth.h) drive the FP16 cache and one RescueKV
// cache per profile through `layers` layers of 32 query heads and 8 KV heads.
// For every context length the caches are filled to that many tokens; then a
// forward of `chunk` tokens (append, attention and, for RescueKV, the seal when
// one is due) is timed with GPUStartTime/GPUEndTime. Every run first restores
// the filled state, so all runs see the same context. The configurations take
// turns, in an order that rotates by one every round, so that they all run
// under the same changing conditions (heat, GPU clocks). Warm-up rounds are
// dropped; the median of `runs` is reported.
// A profile ending in "@tok" decodes with the per-token kernel of phase 6
// (rkv_attn_map_tok) instead of the block kernel, for comparisons.
// The seal is also timed alone, in split-seal mode (its own command buffer):
// for a 512-token chunk (16 blocks per head) and for the decode step that
// completes a block (one block per head).
//
// e2e: the same protocol for whole Qwen3 forwards (every layer, logits of the
// last token): one decode step and one 512-token prefill chunk at each
// context. Each cache is filled by running the model on the first `ctx`
// tokens of FILE, and the timed steps continue that text, so the rescue
// thresholds, Key means and pool are those of real use. (Synthetic
// activations calibrate the thresholds on data unlike the model's: the timed
// prefill chunk, which runs the real model, then overflowed the pool.)
// A reference takes part in every round: an FP16 cache holding 64 tokens. Its
// steps do the same work outside attention as the others, under the same
// heat and clocks, so a step's time minus the reference's is that step's
// attention in the model, and the reference's own time, the same work at
// every context, shows how the GPU clocks moved during the run.
//
// Bytes read by a decode step: the cache bytes holding tokens (used_bytes:
// codes, scales, directory, claimed pool rows and hot rows for RescueKV; every
// K and V row for FP16), plus, for e2e, the weights (every tensor except the
// token embedding, whose single row is negligible, unless it doubles as the
// output head). Effective GB/s divides them by the median time.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <fstream>

#include "bench_util.h"
#include "gguf.h"
#include "qwen3.h"
#include "synth.h"
#include "tokenizer.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

constexpr double kPeakGBs = 153.0;  // M5 memory bandwidth (section 4 of the design)
const char* kAttnProfiles = "k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-l2-5-ctrk,k3-v3-rot-l2-10-ctrk,k3-v3-rot-l2-5-int8-ctrk";
const char* kContexts = "4096,8192,16384,32768,65536";

std::vector<uint32_t> parse_list(const std::string& s) {
  std::vector<uint32_t> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(static_cast<uint32_t>(std::stoul(item)));
  return v;
}

std::vector<std::string> split_list(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty()) v.push_back(item);
  return v;
}

struct Stats {
  double med = 0, p10 = 0, p90 = 0;
};

Stats stats(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
  s.med = v[v.size() / 2];
  s.p10 = at(0.1);
  s.p90 = at(0.9);
  return s;
}

double median(std::vector<double> v) { return stats(std::move(v)).med; }

// One cache under test.
struct Config {
  std::string name;  // "fp16" or the profile spec
  std::unique_ptr<KvCache> cache;
  RescueKvCache* dk = nullptr;
  std::vector<uint8_t> state;  // after the fill
  uint64_t used = 0;           // used_bytes() after the fill
};

// parts: decode partials (the caches' target_parts) for every configuration.
std::vector<Config> make_configs(Device& dev, Allocator& al, const ModelDims& dims, uint32_t cap,
                                 const std::vector<std::string>& profiles, uint32_t max_chunk, uint32_t parts) {
  std::vector<Config> v;
  Config f;
  f.name = "fp16";
  f.cache = std::make_unique<Fp16Cache>(dev, al, dims, cap, parts);
  v.push_back(std::move(f));
  for (const std::string& s : profiles) {
    // A profile ending in "@tok" decodes with the per-token kernel (rkv_attn_map_tok).
    const bool tok = s.size() > 4 && s.compare(s.size() - 4, 4, "@tok") == 0;
    QuantProfile p;
    if (!parse_profile(tok ? s.substr(0, s.size() - 4) : s, p)) continue;  // FP16 is always the first configuration
    Config c;
    c.name = s;
    auto d = std::make_unique<RescueKvCache>(dev, al, dims, cap, p, max_chunk, parts);
    d->set_token_attention(tok);
    c.dk = d.get();
    c.cache = std::move(d);
    v.push_back(std::move(c));
  }
  return v;
}

// warm + runs rounds; each round calls fn on every configuration, in an order
// rotated by one per round. Returns the kept times per configuration.
template <class Fn>
std::vector<std::vector<double>> rounds(const std::vector<Config*>& cfg, int warm, int runs, Fn fn) {
  std::vector<std::vector<double>> t(cfg.size());
  for (int r = 0; r < warm + runs; ++r)
    for (size_t j = 0; j < cfg.size(); ++j) {
      const size_t c = (j + size_t(r)) % cfg.size();
      const double ms = fn(*cfg[c]);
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
  const std::string model = args.str("model", "");
  const std::vector<uint32_t> toks = parse_list(args.str("tokens", "32,128,512"));
  const int runs = static_cast<int>(args.num("runs", 10)), warm = 2, reps = 8;
  const std::string out = args.str("out", "results/kernels_gemm.csv");
  args.check_used();
  if (model.empty()) fatal("--model is required");
  Device dev;
  Allocator al(dev);
  GgufFile f(model);
  f.bind(al, dev.max_buffer_length());
  const char* names[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
  std::vector<Weight> ws;
  uint32_t max_in = 0, max_out = 0;
  for (const char* n : names) {
    const GgufTensor& t = f.need(std::string("blk.0.") + n + ".weight");
    Weight w;
    w.ref = f.ref(t);
    w.type = t.type;
    w.n_in = static_cast<uint32_t>(t.ne[0]);
    w.n_out = static_cast<uint32_t>(t.rows());
    w.row_bytes = static_cast<uint32_t>(t.row_bytes());
    ws.push_back(w);
    max_in = std::max(max_in, w.n_in);
    max_out = std::max(max_out, w.n_out);
  }
  const uint32_t T = *std::max_element(toks.begin(), toks.end());
  Buffer x = al.alloc("bench", size_t(T) * max_in * 4), y = al.alloc("bench", size_t(T) * max_out * 4);
  float* xp = x.as<float>();
  for (size_t i = 0; i < size_t(T) * max_in; ++i) xp[i] = float(int(i * 2654435761u % 2001u) - 1000) * 1e-3f;
  Csv csv(out, {"rescuekv_kernels gemm, " + now_iso(), "device " + dev.name(), "model " + model,
                "conditions at start: " + run_conditions(),
                "GPU ms of one product Y = X W^T for the matrices of layer 0; " + std::to_string(reps) +
                    " products per command buffer, median of " + std::to_string(runs) + " runs"},
          "matrix,type,n_in,n_out,tokens,median_ms,tflops");
  std::printf("%-12s %5s %6s %6s %6s %10s %8s\n", "matrix", "type", "n_in", "n_out", "tokens", "median ms", "TFLOPS");
  for (uint32_t n : toks) {
    double layer_ms = 0;
    for (size_t i = 0; i < ws.size(); ++i) {
      const Weight& w = ws[i];
      std::vector<double> t;
      for (int r = 0; r < warm + runs; ++r) {
        Cmd cmd(dev);
        for (int k = 0; k < reps; ++k) encode_matmul(dev, cmd, w, x.get(), 0, w.n_in, y.get(), 0, w.n_out, n, false);
        cmd.run();
        if (r >= warm) t.push_back(cmd.gpu_ms() / reps);
      }
      const double ms = median(t), tf = 2.0 * n * w.n_in * w.n_out / (ms * 1e-3) / 1e12;
      layer_ms += ms;
      std::printf("%-12s %5s %6u %6u %6u %10.4f %8.2f\n", names[i], ggml_type_name(w.type), w.n_in, w.n_out, n, ms, tf);
      csv.row("%s,%s,%u,%u,%u,%.5f,%.3f", names[i], ggml_type_name(w.type), w.n_in, w.n_out, n, ms, tf);
    }
    std::printf("%-12s %5s %6s %6s %6u %10.4f\n", "layer total", "", "", "", n, layer_ms);
  }
  al.free(x);
  al.free(y);
  return 0;
}

int run_attn(const ArgList& args) {
  const std::vector<uint32_t> ctxs = parse_list(args.str("ctx", kContexts));
  const std::vector<uint32_t> chunks = parse_list(args.str("chunk", "1,32,512"));
  const int runs = static_cast<int>(args.num("runs", 20)), warm = static_cast<int>(args.num("warm", 3));
  const uint32_t layers = static_cast<uint32_t>(args.num("layers", 1));
  const uint32_t parts = static_cast<uint32_t>(args.num("parts", 64));
  const std::vector<std::string> profiles = split_list(args.str("profiles", kAttnProfiles));
  const std::string out = args.str("out", "results/kernels_attn.csv");
  args.check_used();
  if (runs < 1 || layers < 1 || parts < 1) fatal("--runs, --layers and --parts must be at least 1");
  const ModelDims dims{layers, 32, 8, 128};
  const uint32_t max_chunk = std::max(512u, *std::max_element(chunks.begin(), chunks.end()));

  Device dev;
  Allocator al(dev);
  warn_conditions();
  Csv csv(out,
          {"rescuekv_kernels attn, " + now_iso(), "device " + dev.name(), "conditions at start: " + run_conditions(),
           std::to_string(layers) + " layer(s), 32 query heads, 8 KV heads, head dim 128, synthetic activations, " +
               std::to_string(parts) + " decode partials",
           "forward: GPU ms of one forward of `chunk` tokens on a cache holding `ctx` tokens (append, attention, the seal "
           "when due); seal: the seal alone in its own command buffer (chunk 512: 16 blocks per head; chunk 1: the decode "
           "step that completes a block, 1 block per head)",
           "median of " + std::to_string(runs) + " runs after " + std::to_string(warm) +
               " warm-up rounds, configurations alternating in a rotating order",
           "decode rows: bytes_read = cache bytes holding tokens; GB/s = bytes_read / median; peak 153 GB/s"},
          "cache,profile,ctx,chunk,what,median_ms,p10_ms,p90_ms,runs,bytes_read,gb_per_s,pct_of_peak,alloc_bytes,"
          "used_bytes,k_rescued_pct,v_rescued_pct,overflow,thermal");
  std::printf("%-34s %6s %5s %-7s %9s %8s %8s %9s %7s %10s\n", "cache", "ctx", "chunk", "what", "median ms", "p10", "p90",
              "MB read", "GB/s", "alloc MB");
  for (uint32_t ctx : ctxs) {
    const uint32_t cap = ctx + max_chunk + 64;
    std::vector<Config> cfg = make_configs(dev, al, dims, cap, profiles, max_chunk, parts);
    SynthDriver drv(dev, al, dims, max_chunk);
    for (Config& c : cfg) {
      drv.fill(*c.cache, ctx);
      c.state = c.cache->save();
      c.used = c.cache->used_bytes();
      if (overflow(c.dk)) std::fprintf(stderr, "warning: %s overflowed while filling to %u\n", c.name.c_str(), ctx);
    }
    auto emit = [&](const Config& c, uint32_t n, const char* what, const std::vector<double>& t) {
      const Stats s = stats(t);
      const bool decode = n == 1 && std::string(what) == "forward";
      const double bytes = decode ? double(c.used) : 0.0, gbs = decode ? bytes / (s.med * 1e-3) / 1e9 : 0.0;
      const std::string label = c.name == "fp16" ? "fp16" : "rescuekv " + c.name;
      std::printf("%-34s %6u %5u %-7s %9.4f %8.4f %8.4f %9.2f %7.1f %10.2f\n", label.c_str(), ctx, n, what, s.med, s.p10,
                  s.p90, bytes / 1e6, gbs, double(c.cache->allocated_bytes()) / 1e6);
      csv.row("%s,%s,%u,%u,%s,%.5f,%.5f,%.5f,%zu,%.0f,%.2f,%.1f,%llu,%llu,%.3f,%.3f,%llu,%s", c.dk ? "rescuekv" : "fp16",
              c.name.c_str(), ctx, n, what, s.med, s.p10, s.p90, t.size(), bytes, gbs, 100.0 * gbs / kPeakGBs,
              (unsigned long long)c.cache->allocated_bytes(), (unsigned long long)c.used, rescued_pct(c.dk, 0),
              rescued_pct(c.dk, 1), (unsigned long long)overflow(c.dk), thermal_state().c_str());
    };
    for (uint32_t n : chunks) {
      const auto t = rounds(pointers(cfg, false), warm, runs, [&](Config& c) {
        c.cache->restore(c.state);
        return drv.forward(*c.cache, n);
      });
      for (size_t i = 0; i < cfg.size(); ++i) emit(cfg[i], n, "forward", t[i]);
    }
    const std::vector<Config*> dks = pointers(cfg, true);
    if (!dks.empty()) {
      const auto tp = rounds(dks, warm, runs, [&](Config& c) {
        c.cache->restore(c.state);
        c.dk->set_split_seal(true);
        double seal = 0;
        drv.forward(*c.cache, 512, &seal);
        c.dk->set_split_seal(false);
        return seal;
      });
      const auto td = rounds(dks, warm, runs, [&](Config& c) {
        c.cache->restore(c.state);
        drv.forward(*c.cache, 31);  // the next decode step completes a block
        c.dk->set_split_seal(true);
        double seal = 0;
        drv.forward(*c.cache, 1, &seal);
        c.dk->set_split_seal(false);
        return seal;
      });
      for (size_t i = 0; i < dks.size(); ++i) {
        emit(*dks[i], 512, "seal", tp[i]);
        emit(*dks[i], 1, "seal", td[i]);
      }
    }
  }
  return 0;
}

int run_e2e(const ArgList& args) {
  const std::string model_path = args.str("model", ""), text_path = args.str("text", "");
  const std::vector<uint32_t> ctxs = parse_list(args.str("ctx", kContexts));
  const int runs = static_cast<int>(args.num("runs", 20)), warm = static_cast<int>(args.num("warm", 3));
  const std::vector<std::string> profiles = split_list(args.str("profiles", "k3-v3-rot-l2-5-int8-ctrk"));
  const std::string out = args.str("out", "results/e2e.csv");
  const uint32_t parts = static_cast<uint32_t>(args.num("parts", 64));
  args.check_used();
  if (parts < 1) fatal("--parts must be at least 1");
  if (model_path.empty()) fatal("--model is required");
  if (text_path.empty()) fatal("--text is required: the caches are filled by running the model on it");
  if (runs < 1) fatal("--runs must be at least 1");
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
  const std::vector<int32_t> text = Tokenizer(f).encode(read_file(text_path), false);
  if (text.empty()) fatal(text_path + " has no tokens");

  Csv csv(out,
          {"rescuekv_kernels e2e, " + now_iso(), "device " + dev.name(),
           "model " + model_path + " (" + (f.has("general.name") ? f.str("general.name") : std::string("?")) + "), " +
               model.cfg().describe(),
           "conditions at start: " + run_conditions(),
           std::to_string(parts) + " decode partials",
           "GPU ms of one whole forward (every layer, logits of the last token) on caches filled by running the "
           "model on the first `ctx` tokens of " + text_path + " (" + std::to_string(text.size()) +
               " tokens, wrapping around), in chunks of " + std::to_string(kChunk) +
               ": a decode step, and a prefill chunk of " + std::to_string(kChunk) + " tokens, continuing the text",
           "median of " + std::to_string(runs) + " runs after " + std::to_string(warm) +
               " warm-up rounds, configurations alternating in a rotating order",
           "decode bytes_read = weights read per token (" + std::to_string(wbytes) +
               " bytes) + cache bytes holding tokens; ceiling_speedup = (weights + FP16 cache) / (weights + this "
               "cache), the most a decode step can gain at equal bandwidth (section 4 of the design)",
           "fp16-ref64 rows: an FP16 cache holding 64 tokens, timed in the same rounds as the other rows of that "
           "ctx; it does all the work of a step outside attention, so (a row's time - this one's) is that step's "
           "attention in the model; k/v_rescued_pct and overflow: as the last run of that step left the cache"},
          "cache,profile,ctx,step,median_ms,p10_ms,p90_ms,runs,tokens_per_s,bytes_read,gb_per_s,pct_of_peak,alloc_bytes,"
          "used_bytes,speedup_vs_fp16,ceiling_speedup,k_rescued_pct,v_rescued_pct,overflow,thermal");
  std::printf("weights read per decode step: %.3f GB; peak %.0f GB/s\n", double(wbytes) / 1e9, kPeakGBs);
  std::printf("%-34s %6s %-8s %9s %8s %8s %8s %7s %8s %8s\n", "cache", "ctx", "step", "median ms", "p10", "p90", "tok/s",
              "GB/s", "speedup", "ceiling");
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
    const uint32_t cap = ctx + kChunk + 64;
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
    for (Config& c : cfg) {
      double fill_ms = 0;
      for (uint32_t pos = 0; pos < ctx; pos += kChunk) {
        model.forward(*c.cache, toks.data() + pos, std::min(kChunk, ctx - pos), 0);
        fill_ms += model.gpu_ms();
      }
      c.state = c.cache->save();
      c.used = c.cache->used_bytes();
      std::printf("filled %s to %u tokens: %.1f s of GPU time\n", c.name.c_str(), ctx, fill_ms / 1000.0);
      if (overflow(c.dk)) std::fprintf(stderr, "warning: %s overflowed while filling to %u\n", c.name.c_str(), ctx);
    }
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
    const auto td = rounds(all, warm, runs, [&](Config& c) {
      c.cache->restore(c.state);
      model.forward(*c.cache, toks.data() + c.cache->length(), 1, 1);
      return model.gpu_ms();
    });
    record(after[0]);
    const auto tp = rounds(all, warm, runs, [&](Config& c) {
      c.cache->restore(c.state);
      model.forward(*c.cache, toks.data() + c.cache->length(), kChunk, 1);
      return model.gpu_ms();
    });
    record(after[1]);
    const double fp_dec = median(td[0]), fp_pre = median(tp[0]);
    for (size_t i = 0; i < all.size(); ++i) {
      const Config& c = *all[i];
      const bool is_ref = all[i] == &ref;
      const std::string label = is_ref ? "fp16, 64 tokens (reference)" : c.dk ? "rescuekv " + c.name : "fp16";
      for (int step = 0; step < 2; ++step) {
        const Stats s = stats(step == 0 ? td[i] : tp[i]);
        const uint32_t n = step == 0 ? 1 : kChunk;
        const double bytes = step == 0 ? double(wbytes + c.used) : 0.0;
        const double gbs = step == 0 ? bytes / (s.med * 1e-3) / 1e9 : 0.0;
        const double speedup = is_ref ? 0.0 : (step == 0 ? fp_dec : fp_pre) / s.med;
        const double ceiling =
            step == 0 && !is_ref ? double(wbytes + cfg[0].used) / double(wbytes + c.used) : 0.0;
        std::printf("%-34s %6u %-8s %9.3f %8.3f %8.3f %8.1f %7.1f %8.3f %8.3f\n", label.c_str(), ctx,
                    step == 0 ? "decode" : "prefill", s.med, s.p10, s.p90, n / (s.med * 1e-3), gbs, speedup, ceiling);
        csv.row("%s,%s,%u,%s,%.4f,%.4f,%.4f,%zu,%.2f,%.0f,%.2f,%.1f,%llu,%llu,%.4f,%.4f,%.3f,%.3f,%llu,%s",
                c.dk ? "rescuekv" : "fp16", c.name.c_str(), ctx, step == 0 ? "decode" : "prefill", s.med, s.p10, s.p90,
                step == 0 ? td[i].size() : tp[i].size(), n / (s.med * 1e-3), bytes, gbs, 100.0 * gbs / kPeakGBs,
                (unsigned long long)c.cache->allocated_bytes(), (unsigned long long)c.used, speedup, ceiling,
                after[step][i].k_pct, after[step][i].v_pct, (unsigned long long)after[step][i].overflow,
                thermal_state().c_str());
      }
    }
  }
  return 0;
}

int run_sizes(const ArgList& args) {
  const std::string model_path = args.str("model", "");
  const std::vector<uint32_t> ctxs = parse_list(args.str("ctx", "16384,32768,65536"));
  const std::vector<std::string> profiles = split_list(args.str(
      "profiles", "k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-l2-5-ctrk,k3-v3-rot-l2-10-ctrk,k3-v3-rot-l2-2.5-int8-ctrk,"
                  "k3-v3-rot-l2-5-int8-ctrk,k4-v3-rot-l2-2-ctrk,k8-v3-rot-l2-2.5"));
  const std::string out = args.str("out", "results/sizes.csv");
  args.check_used();
  if (model_path.empty()) fatal("--model is required");
  Device dev;
  Allocator al(dev);
  GgufFile f(model_path);
  const Qwen3Config cfg = [&] {
    Qwen3 m(dev, al, f, 512);
    return m.cfg();
  }();
  const ModelDims dims = cfg.dims();
  Csv csv(out,
          {"rescuekv_kernels sizes, " + now_iso(), "device " + dev.name(), "model " + model_path + ", " + cfg.describe(),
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

int run_prompt(const ArgList& args) {
  const std::string model_path = args.str("model", ""), text_path = args.str("text", ""), out = args.str("out", "");
  const long n = args.num("tokens", 0), offset = args.num("offset", 0);
  args.check_used();
  if (model_path.empty() || text_path.empty() || out.empty() || n <= 0 || offset < 0)
    fatal("prompt needs --model, --text, --tokens N > 0 and --out");
  GgufFile f(model_path);
  Tokenizer tok(f);
  const std::vector<int32_t> all = tok.encode(read_file(text_path), false);
  if (all.empty()) fatal(text_path + " has no tokens");
  std::vector<int32_t> ids(static_cast<size_t>(n));
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = all[(size_t(offset) + i) % all.size()];
  const std::string text = tok.decode(ids);
  std::ofstream o(out, std::ios::binary);
  o << text;
  if (!o) fatal("cannot write " + out);
  std::printf("%s: %ld tokens of %s (%zu in the file), %zu tokens when encoded again\n", out.c_str(), n,
              text_path.c_str(), all.size(), tok.encode(text, false).size());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: rescuekv_kernels attn|e2e|gemm|prompt|sizes [options]\n");
    return 2;
  }
  const std::string mode = argv[1];
  ArgList args(argc, argv, 2);
  const KeepAwake awake("rescuekv_kernels " + mode, mode == "attn" || mode == "e2e" || mode == "gemm");
  if (mode == "attn") return run_attn(args);
  if (mode == "e2e") return run_e2e(args);
  if (mode == "gemm") return run_gemm(args);
  if (mode == "prompt") return run_prompt(args);
  if (mode == "sizes") return run_sizes(args);
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
