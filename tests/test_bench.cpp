// The helpers behind every number in results/: files that cannot be
// overwritten or mixed, arguments that cannot be misread, and scoring that
// refuses broken logits.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "../bench/bench_util.h"
#include "../src/error.h"
#include "runner.h"

using namespace rkv;
using namespace rkv::bench;
using rkv::test::error_of;

namespace {

// A path in the temporary folder that does not exist yet, removed at the end.
struct TempPath {
  std::string path;
  TempPath() {
    static int n = 0;
    std::filesystem::path p;
    do p = std::filesystem::temp_directory_path() / ("rescuekv_bench_" + std::to_string(++n) + "_" + std::to_string(std::rand()));
    while (std::filesystem::exists(p));
    path = p.string();
  }
  ~TempPath() { std::remove(path.c_str()); }
};

void append(const std::string& path, const std::string& text) { std::ofstream(path, std::ios::app) << text; }

ArgList arguments(std::vector<std::string> a) {
  std::vector<char*> v;
  for (std::string& s : a) v.push_back(s.data());
  return ArgList(int(v.size()), v.data(), 0);
}

}  // namespace

TEST(bench, results_are_never_overwritten) {
  const TempPath t;
  { Csv(t.path, "", {"first run"}, "a,b").row("%d,%s", 1, "x"); }
  const std::string before = read_file(t.path);
  CHECK(before == "# first run\na,b\n1,x\n");
  CHECK(error_of([&] { Csv(t.path, "", {"second run"}, "a,b"); }).find("never overwritten") != std::string::npos);
  CHECK(read_file(t.path) == before);
  CHECK(!error_of([&] { Csv(t.path + "/no/such/folder.csv", "", {}, "a"); }).empty());
}

// A model file's name for itself goes into the comments. It cannot add a row.
TEST(bench, comments_stay_comments) {
  const TempPath t;
  { Csv(t.path, "", {"model evil\nfp16,1\r\n\x1b[2J: 7 bytes"}, "a,b").row("rescuekv,2"); }
  CHECK(read_rows(t.path) == (std::vector<std::vector<std::string>>{{"rescuekv", "2"}}));
  CHECK(read_file(t.path) == "# model evil?fp16,1???[2J: 7 bytes\na,b\nrescuekv,2\n");
  CHECK(without_controls("two\nlines\t\x7f", "\n") == "two\nlines??");
}

TEST(bench, resumed_runs_cannot_mix_experiments) {
  const TempPath t;
  const std::string key = "ppl model=aa text=bb seed=1";
  { Csv(t.path, key, {"run"}, "a,b", true).row("1,x"); }
  { Csv(t.path, key, {"run again"}, "a,b", true).row("2,y"); }
  const std::vector<std::vector<std::string>> want = {{"1", "x"}, {"2", "y"}};
  CHECK(read_rows(t.path) == want);
  const std::string before = read_file(t.path);
  CHECK(before.find("run again") == std::string::npos);  // one header, one key line
  // Another seed, text or model; other columns; a file without a key.
  CHECK(error_of([&] { Csv(t.path, "ppl model=aa text=bb seed=2", {}, "a,b", true); }).find("another experiment") != std::string::npos);
  CHECK(error_of([&] { Csv(t.path, key, {}, "a,b,c", true); }).find("other columns") != std::string::npos);
  CHECK(read_file(t.path) == before);
  const TempPath old;
  append(old.path, "# made before keys existed\na,b\n1,x\n");
  CHECK(!error_of([&] { Csv(old.path, key, {}, "a,b", true); }).empty());
  // A run that died in the middle of a row.
  append(t.path, "3,");
  CHECK(error_of([&] { Csv(t.path, key, {}, "a,b", true); }).find("middle of a row") != std::string::npos);
}

TEST(bench, rows_are_read_strictly) {
  const TempPath t;
  CHECK(read_rows(t.path).empty());  // no such file
  append(t.path, "# note\n# key: k\na,b,c\n1,,3\n# later note\n4,5,\n");
  const std::vector<std::vector<std::string>> want = {{"1", "", "3"}, {"4", "5", ""}};
  CHECK(read_rows(t.path) == want);
  append(t.path, "1,2\n");
  CHECK(!error_of([&] { read_rows(t.path); }).empty());
}

TEST(bench, arguments_are_checked) {
  const ArgList a = arguments({"--ctx", "4096,8192", "--runs", "20", "--fresh", "--name", "x"});
  CHECK(a.nums("ctx", "1", 1, 1u << 20) == (std::vector<uint32_t>{4096, 8192}));
  CHECK(a.num("runs", 5, 1, 100) == 20);
  CHECK(a.num("warm", 3, 0, 100) == 3);
  CHECK(a.flag("fresh") && !a.flag("other"));
  CHECK(error_of([&] { a.check_used(); }).find("--name") != std::string::npos);
  CHECK(a.need("name") == "x");
  a.check_used();
  CHECK(!error_of([&] { a.need("out"); }).empty());
  for (const std::vector<std::string>& bad :
       {std::vector<std::string>{"--runs", "20", "--runs", "30"}, {"stray"}, {"--runs", "20x"}, {"--runs", ""}, {"--runs", "0"},
        {"--runs", "101"}, {"--runs", "99999999999999999999"}, {"--runs"}})
    CHECK(!error_of([&] { arguments(bad).num("runs", 5, 1, 100); }).empty());
  CHECK(!error_of([&] { arguments({"--ctx", ","}).nums("ctx", "1", 1, 10); }).empty());
  CHECK(!error_of([&] { arguments({"--ctx", "4,-1"}).nums("ctx", "1", 1, 10); }).empty());
}

TEST(bench, profile_specs) {
  QuantProfile p;
  CHECK(!parse_profile("fp16", p));
  CHECK(parse_profile("k3-v3-rot-l2-5-int8-ctrk", p));
  CHECK(p.kbits == 3 && p.vbits == 3 && p.rotate && p.trigger == RKV_TRIG_L2 && p.pool8 && p.center == 1);
  CHECK(std::fabs(p.rho - 0.05) < 1e-12);
  CHECK(parse_profile("k4lm-v16-norot-none", p));
  CHECK(p.kbits == 4 && p.klloyd && p.vbits == 16 && !p.vlloyd && !p.rotate && p.trigger == RKV_TRIG_NONE && p.rho == 0);
  CHECK(parse_profile("k3-v2lm-rot-l2-5", p) && p.kbits == 3 && !p.klloyd && p.vbits == 2 && p.vlloyd);
  CHECK(!p.planes() && p.key().find("more") == std::string::npos && p.key().find("unbv") == std::string::npos);
  CHECK(!p.vunbiased && p.scale(0) == ref::Scale::Unbiased && p.scale(1) == ref::Scale::LeastSquares);
  CHECK(parse_profile("k4-v2-rot-l2-5-int8-ctrk-unbv", p) && p.vunbiased && p.scale(1) == ref::Scale::Unbiased);
  CHECK(p.name() == "K4/V2 rot l2 5% int8-pool ctrK unbV" && p.key().ends_with(" unbv"));
  CHECK(parse_profile("k4-v2-rot-l2-1-int8-ctrk-more2.1-spare73-weight1.4-fade0.5", p));
  CHECK(p.planes() && p.kmore == 2 && p.vmore == 1 && std::fabs(p.spare - 0.73) < 1e-12 && p.key_weight == 1.4 && p.fade == 0.5);
  CHECK(p.name() == "K4/V2 rot l2 1% int8-pool ctrK +2/+1 bits, spare 73%, weight 1.4, fade 0.5");
  for (const char* bad : {"", "k3", "k3-v3-l2", "k3-v3-5", "k5-v3-none", "k1-v3-none", "k3-v3-l2-101", "k3-v3-l2-nan", "k3-v3-l2-5-10", "k3-k4-v3-none",
                          "k3-v3-l2-norm-5", "k3-v3-rot-l2-5-ctrx", "k8lm-v3-none", "K3-V3-none", "k3-v3-l2--5x", "k3-v3-none-more2",
                          "k3-v3-none-more5.1", "k3-v3-none-spare10", "k3-v3-none-fade1", "k3-v3-none-more1.1-spare-1", "k3-v3-none-more1.1-weight0",
                          "k3-v3-none-more1.1-fade5"})
    CHECK_MSG(!error_of([&] { parse_profile(bad, p); }).empty(), "accepted: %s", bad);
  check_profiles({"fp16", "k3-v3-rot-l2-5"});
  CHECK(!error_of([&] { check_profiles({"k3-v3-rot-l2-5", "k3-v3-rot-l2-ctrk"}); }).empty());
}

TEST(bench, scores_refuse_broken_logits) {
  std::vector<float> x = {1, 2, 3, 0, 0, 0};
  const int32_t target[2] = {2, -1};
  RowScore s[2];
  score_rows(x.data(), 2, 3, target, s);
  CHECK(s[0].argmax == 2 && std::fabs(s[0].nll - std::log(1 + std::exp(-1.0) + std::exp(-2.0))) < 1e-6);
  CHECK(s[1].argmax == 0 && s[1].nll == 0);
  for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    for (size_t at = 0; at < x.size(); ++at) {
      std::vector<float> y = x;
      y[at] = bad;
      CHECK(!error_of([&] { score_rows(y.data(), 2, 3, target, s); }).empty());
    }
}

TEST(bench, parallel_for_reports_errors) {
  std::atomic<int> sum{0};
  parallel_for(1000, [&](size_t i) { sum += int(i); });
  CHECK(sum == 499500);
  CHECK(error_of([] { parallel_for(1000, [](size_t i) { if (i == 700) fatal("item 700"); }); }) == "item 700");
  parallel_for(0, [](size_t) { fatal("nothing to do"); });
}
