#include "options.h"

#include <functional>
#include <map>

#include "parse_num.h"

namespace rkv {

namespace {
constexpr uint32_t kMostDraft = 31;  // Speculator::kMostAhead, which needs the GPU part to include
}

const char* usage_text() {
  return "usage: rescuekv --model <file.gguf> [--prompt <text> | --prompt-file <file>] [--chat] [options]\n"
         "  --prompt TEXT      the prompt\n"
         "  --prompt-file F    the prompt is the content of a file (- for standard input), without a\n"
         "                     newline at its end\n"
         "  --chat             after the prompt, if there is one, read messages from standard input,\n"
         "                     one per line, and answer each; the cache of the earlier turns stays\n"
         "  --save-cache F     at the end, keep the cache in a file\n"
         "  --load-cache F     take the start of the prompt that is the same as in the file from\n"
         "                     there, in place of reading it again\n"
         "  --ctx N            context capacity in tokens (default 4096)\n"
         "  --n-predict N      tokens to generate per answer (default 256)\n"
         "  --system TEXT      system message for the chat template\n"
         "  --raw              send the prompt as is, without the chat template; control\n"
         "                     tokens written in it, such as <|im_start|>, are parsed\n"
         "  --temp T --top-k K --top-p P --seed S   sampling (default greedy)\n"
         "  --cache rescuekv|fp16   KV cache (default rescuekv)\n"
         "  --draft N          with --cache fp16: a RescueKV cache guesses N tokens (up to 31) ahead,\n"
         "                     and the FP16 cache checks them in one step, so the text is still its own\n"
         "  RescueKV profile (defaults: K3/V3, rotation, L2 rescue of 5% into INT8 rows, centered Keys):\n"
         "  --profile NAME     everything below in one name, as the benchmarks write it (README.md);\n"
         "                     the default is k3-v3-rot-l2-5-int8-ctrk\n"
         "  --kbits 2|3|4|8 --vbits 2|3|4|8\n"
         "  --rotate on|off    sign-randomized Hadamard rotation of every stored vector\n"
         "  --rescue none|l2|norm|random --rho R   rescue trigger and pool size (share of tokens)\n"
         "  --pool fp16|int8   pool row format\n"
         "  --center k|none    subtract a per-head Key mean before quantizing\n"
         "  --stats            print cache size, rescue counters and timings\n";
}

QuantProfile Options::default_profile() {
  QuantProfile p;
  p.kbits = p.vbits = 3;
  p.rotate = true;
  p.trigger = RKV_TRIG_L2;
  p.rho = 0.05;
  p.pool8 = true;
  p.center = 1;
  return p;
}

namespace {

template <class T>
T choice(const std::string& option, const std::string& v, const std::map<std::string, T>& from) {
  const auto it = from.find(v);
  if (it != from.end()) return it->second;
  std::string all;
  for (const auto& [name, x] : from) all += (all.empty() ? "" : ", ") + name;
  fatal(option + ": '" + v + "' is not one of " + all);
}

Options parse(const std::vector<std::string>& args) {
  Options o;
  QuantProfile& p = o.profile;
  bool named = false;
  std::string field;  // the last option that set a part of the profile
  using Value = const std::string&;
  const std::map<std::string, std::function<void(Value)>> with_value = {
      {"--model", [&](Value v) { o.model = v; }},
      {"--prompt", [&](Value v) { o.prompt = v; }},
      {"--prompt-file", [&](Value v) { o.prompt_file = v; }},
      {"--load-cache", [&](Value v) { o.load_cache = v; }},
      {"--save-cache", [&](Value v) { o.save_cache = v; }},
      {"--system", [&](Value v) { o.system = v; }},
      {"--ctx", [&](Value v) { o.ctx = parse_int<uint32_t>(v, "--ctx", 1, kMaxCapacity); }},
      {"--n-predict", [&](Value v) { o.n_predict = parse_int<uint32_t>(v, "--n-predict", 0, kMaxCapacity); }},
      {"--temp", [&](Value v) { o.sampling.temperature = static_cast<float>(parse_real(v, "--temp", 0, 100)); }},
      {"--top-k", [&](Value v) { o.sampling.top_k = parse_int<int>(v, "--top-k", 0, INT32_MAX); }},
      {"--top-p", [&](Value v) { o.sampling.top_p = static_cast<float>(parse_real(v, "--top-p", 0, 1)); }},
      {"--seed", [&](Value v) { o.sampling.seed = parse_int<uint64_t>(v, "--seed", 0, UINT64_MAX); }},
      {"--cache", [&](Value v) { o.cache = choice<std::string>("--cache", v, {{"rescuekv", "rescuekv"}, {"fp16", "fp16"}}); }},
      {"--draft", [&](Value v) { o.draft = parse_int<uint32_t>(v, "--draft", 0, kMostDraft); }},
      {"--profile", [&](Value v) { p = profile_by_name(v, "--profile"), named = true; }},
  };
  const std::map<std::string, std::function<void(Value)>> of_profile = {
      {"--kbits", [&](Value v) { p.kbits = choice<int>("--kbits", v, {{"2", 2}, {"3", 3}, {"4", 4}, {"8", 8}}); }},
      {"--vbits", [&](Value v) { p.vbits = choice<int>("--vbits", v, {{"2", 2}, {"3", 3}, {"4", 4}, {"8", 8}}); }},
      {"--rotate", [&](Value v) { p.rotate = choice<bool>("--rotate", v, {{"on", true}, {"off", false}}); }},
      {"--rescue", [&](Value v) {
         p.trigger = choice<uint32_t>("--rescue", v, {{"none", RKV_TRIG_NONE}, {"l2", RKV_TRIG_L2},
                                                      {"norm", RKV_TRIG_NORM}, {"random", RKV_TRIG_RAND}});
       }},
      {"--rho", [&](Value v) { p.rho = parse_real(v, "--rho", 0, 1); }},
      {"--pool", [&](Value v) { p.pool8 = choice<bool>("--pool", v, {{"int8", true}, {"fp16", false}}); }},
      {"--center", [&](Value v) { p.center = choice<uint32_t>("--center", v, {{"k", 1}, {"none", 0}}); }},
  };
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a == "-h" || a == "--help") {
      o.help = true;
      return o;
    }
    if (a == "--raw") {
      o.raw = true;
    } else if (a == "--chat") {
      o.chat = true;
    } else if (a == "--stats") {
      o.stats = true;
    } else {
      const auto it = with_value.find(a), part = of_profile.find(a);
      if (it == with_value.end() && part == of_profile.end()) fatal("unknown option " + a);
      if (i + 1 >= args.size()) fatal("missing value for " + a);
      (part != of_profile.end() ? part : it)->second(args[++i]);
      if (part != of_profile.end()) field = a;
    }
  }
  if (named && !field.empty()) fatal("--profile sets everything, so it does not go with " + field);
  if (o.model.empty()) fatal("--model is required");
  if (o.prompt.empty() && o.prompt_file.empty() && !o.chat) fatal("--prompt, --prompt-file or --chat is required");
  if (!o.prompt.empty() && !o.prompt_file.empty()) fatal("--prompt and --prompt-file exclude each other");
  if (o.chat && o.raw) fatal("--chat needs the chat template, so it does not go with --raw");
  if (o.chat && o.prompt_file == "-") fatal("--chat and --prompt-file - both read standard input");
  if (o.draft > 0 && o.cache != "fp16") fatal("--draft guesses for the FP16 cache: add --cache fp16");
  return o;
}

}  // namespace

Options parse_options(const std::vector<std::string>& args) {
  try {
    return parse(args);
  } catch (const Error& e) {
    throw UsageError(e.what());
  }
}

}  // namespace rkv
