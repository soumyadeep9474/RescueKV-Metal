// The command line: every malformed or out-of-range value is refused.
#include <string>
#include <vector>

#include "../src/options.h"
#include "../src/parse_num.h"
#include "runner.h"

using namespace rkv;

namespace {

std::string refusal(std::vector<std::string> extra) {
  std::vector<std::string> args = {"--model", "m.gguf", "--prompt", "hi"};
  args.insert(args.end(), extra.begin(), extra.end());
  try {
    parse_options(args);
  } catch (const UsageError& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST(options, defaults_and_values) {
  const Options d = parse_options({"--model", "m.gguf", "--prompt", "hi"});
  CHECK(d.ctx == 4096 && d.n_predict == 256 && d.cache == "rescuekv" && !d.raw && !d.stats);
  CHECK(d.profile.key() == Options::default_profile().key());
  CHECK(d.profile.name() == "K3/V3 rot l2 5% int8-pool ctrK");
  const Options o = parse_options({"--model", "m", "--prompt", "p", "--ctx", "8192", "--n-predict", "0", "--temp", "0.7", "--top-k", "40",
                                   "--top-p", "0.9", "--seed", "18446744073709551615", "--cache", "fp16", "--kbits", "4", "--vbits", "8",
                                   "--rotate", "off", "--rescue", "random", "--rho", "0.1", "--pool", "fp16", "--center", "none",
                                   "--system", "s", "--raw", "--stats"});
  CHECK(o.ctx == 8192 && o.n_predict == 0 && o.cache == "fp16" && o.system == "s" && o.raw && o.stats);
  CHECK(o.sampling.temperature == 0.7f && o.sampling.top_k == 40 && o.sampling.top_p == 0.9f && o.sampling.seed == ~0ull);
  CHECK(o.profile.kbits == 4 && o.profile.vbits == 8 && !o.profile.rotate && o.profile.trigger == RKV_TRIG_RAND);
  CHECK(o.profile.rho == 0.1 && !o.profile.pool8 && o.profile.center == 0);
  CHECK(parse_options({"--help"}).help);
  const Options f = parse_options({"--model", "m", "--prompt-file", "-"}), c = parse_options({"--model", "m", "--chat"});
  CHECK(f.prompt_file == "-" && f.prompt.empty() && !f.chat && c.chat && c.prompt.empty());
  const Options s = parse_options({"--model", "m", "--prompt", "p", "--load-cache", "a", "--save-cache", "b"});
  CHECK(s.load_cache == "a" && s.save_cache == "b");
  const Options n = parse_options({"--model", "m", "--prompt", "p", "--profile", "k3-v3-rot-l2-5-int8-ctrk"});
  CHECK(n.profile.key() == Options::default_profile().key());
  const Options m = parse_options({"--profile", "k4-v2-rot-l2-1-int8-ctrk-more3.4-spare57-weight1.4-fade1", "--model", "m", "--prompt", "p"});
  CHECK(m.profile.kbits == 4 && m.profile.vbits == 2 && m.profile.rho == 0.01 && m.profile.kmore == 3 && m.profile.vmore == 4 && m.profile.fade == 1);
}

TEST(options, bad_values_are_refused) {
  const std::vector<std::vector<std::string>> bad = {
      {"--ctx", "abc"}, {"--ctx", ""}, {"--ctx", "0"}, {"--ctx", "-1"}, {"--ctx", "4294967297"}, {"--ctx", "4096x"},
      {"--ctx", " 4096"}, {"--ctx", "1e4"}, {"--ctx", "99999999999999999999"}, {"--ctx", "4194305"}, {"--ctx"},
      {"--n-predict", "-1"}, {"--n-predict", "1.5"}, {"--temp", "nan"}, {"--temp", "-1"}, {"--temp", "inf"}, {"--temp", "x"},
      {"--top-k", "-1"}, {"--top-k", "9999999999"}, {"--top-p", "1.1"}, {"--top-p", "-0.1"}, {"--seed", "-1"},
      {"--seed", "18446744073709551616"}, {"--rho", "1.5"}, {"--rho", "nan"}, {"--rho", "5%"}, {"--kbits", "1"}, {"--kbits", "16"},
      {"--rotate", "yes"}, {"--rescue", "l3"}, {"--pool", "int4"}, {"--center", "v"}, {"--cache", "none"}, {"--draft", "32"}, {"--nope"}, {"extra"},
      {"--profile", "fp16"}, {"--profile", "k3-v3-rot-l2"}, {"--profile", ""}, {"--profile", "k3-v3-none", "--rho", "0.1"},
      {"--kbits", "4", "--profile", "k3-v3-none"},
  };
  for (const auto& b : bad) {
    const std::string e = refusal(b);
    CHECK_MSG(!e.empty(), "%s %s was accepted", b[0].c_str(), b.size() > 1 ? b[1].c_str() : "(nothing)");
    if (b.size() > 1) CHECK_MSG(e.find(b[0]) != std::string::npos, "the message for %s does not name it: %s", b[0].c_str(), e.c_str());
  }
  for (const auto& missing : {std::vector<std::string>{}, {"--model", "m"}, {"--prompt", "p"}, {"--prompt-file", "f"}, {"--chat"},
                              {"--model", "m", "--prompt", "p", "--prompt-file", "f"}, {"--model", "m", "--chat", "--raw"},
                              {"--model", "m", "--chat", "--prompt-file", "-"}, {"--model", "m", "--prompt", "p", "--draft", "4"}}) {
    bool refused = false;
    try {
      parse_options(missing);
    } catch (const UsageError&) {
      refused = true;
    }
    CHECK(refused);
  }
}
