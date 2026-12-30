#include "bench_util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#include "error.h"
#include "parse_num.h"

namespace rkv::bench {

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fatal("cannot read " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string now_iso() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char b[32];
  std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S", &tm);
  return b;
}

std::string base_name(const std::string& path) { return path.substr(path.find_last_of('/') + 1); }

void parallel_for(size_t n, const std::function<void(size_t)>& fn) {
  const size_t threads = std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
  if (threads <= 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  std::mutex m;
  std::exception_ptr error;
  std::vector<std::thread> pool;
  for (size_t t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      try {
        for (size_t i; (i = next.fetch_add(1)) < n;) fn(i);
      } catch (...) {
        next = n;
        const std::lock_guard<std::mutex> g(m);
        if (!error) error = std::current_exception();
      }
    });
  for (auto& th : pool) th.join();
  if (error) std::rethrow_exception(error);
}

void score_rows(const float* logits, size_t rows, size_t V, const int32_t* targets, RowScore* out) {
  parallel_for(rows, [&](size_t r) {
    const float* x = logits + r * V;
    size_t best = 0;
    for (size_t i = 1; i < V; ++i)
      if (x[i] > x[best]) best = i;
    const float mx = x[best];
    double s = 0;
    for (size_t i = 0; i < V; ++i) s += std::exp(double(x[i] - mx));
    if (!std::isfinite(s)) fatal("the logits hold a NaN or an infinity");
    out[r].argmax = static_cast<int32_t>(best);
    out[r].nll = targets[r] >= 0 ? std::log(s) + mx - x[targets[r]] : 0.0;
  });
}

bool parse_profile(const std::string& spec, QuantProfile& p) {
  if (spec == "fp16") return false;
  p = profile_by_name(spec);
  return true;
}

void check_profiles(const std::vector<std::string>& specs) {
  QuantProfile p;
  for (const std::string& s : specs) parse_profile(s, p);
}

// ---- Result files --------------------------------------------------------------------------

namespace {

const char kKeyMark[] = "# key: ";

// The key line, the header row and the rows of a results file.
struct FileText {
  bool exists = false, whole = true;  // whole: the last line has its end
  std::string key, header;
  std::vector<std::string> rows;
};

FileText read_results(const std::string& path) {
  FileText t;
  std::ifstream probe(path, std::ios::binary);
  if (!probe) return t;
  probe.close();
  const std::string text = read_file(path);
  t.exists = !text.empty();
  t.whole = text.empty() || text.back() == '\n';
  std::stringstream ss(text);
  for (std::string line; std::getline(ss, line);) {
    if (line.rfind(kKeyMark, 0) == 0) t.key = line.substr(sizeof kKeyMark - 1);
    else if (line.empty() || line[0] == '#') continue;
    else if (t.header.empty()) t.header = line;
    else t.rows.push_back(line);
  }
  return t;
}

}  // namespace

Csv::Csv(const std::string& path, const std::string& key, const std::vector<std::string>& comments,
         const std::string& header, bool resume)
    : path_(path) {
  const FileText old = read_results(path);
  if (old.exists) {
    if (!resume) fatal(path + " exists, and results are never overwritten: give this run a new name");
    if (old.key != key)
      fatal(path + " belongs to another experiment: give this run a new name\n  its key: " +
            (old.key.empty() ? "(none)" : old.key) + "\n  this run: " + key);
    if (old.header != header) fatal(path + " has other columns: give this run a new name");
    if (!old.whole) fatal(path + " ends in the middle of a row");
  }
  f_ = std::fopen(path.c_str(), "a");
  if (!f_) fatal("cannot write " + path);
  if (old.exists) return;
  if (!key.empty()) std::fprintf(f_, "%s%s\n", kKeyMark, key.c_str());
  for (const auto& c : comments) std::fprintf(f_, "# %s\n", without_controls(c).c_str());
  std::fprintf(f_, "%s\n", header.c_str());
  std::fflush(f_);
}

Csv::~Csv() {
  if (f_) std::fclose(f_);
}

void Csv::row(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(f_, fmt, ap);
  va_end(ap);
  std::fputc('\n', f_);
  if (std::fflush(f_) != 0 || std::ferror(f_)) fatal("cannot write " + path_);
}

std::vector<std::vector<std::string>> read_rows(const std::string& path) {
  const FileText t = read_results(path);
  auto fields = [](const std::string& line) {
    std::vector<std::string> v;
    size_t a = 0;
    for (size_t b; (b = line.find(',', a)) != std::string::npos; a = b + 1) v.push_back(line.substr(a, b - a));
    v.push_back(line.substr(a));
    return v;
  };
  const size_t n = fields(t.header).size();
  std::vector<std::vector<std::string>> rows;
  for (const std::string& line : t.rows) {
    rows.push_back(fields(line));
    if (rows.back().size() != n) fatal(path + ": a row has " + std::to_string(rows.back().size()) + " fields, the header " + std::to_string(n));
  }
  return rows;
}

// ---- Arguments ------------------------------------------------------------------------------

ArgList::ArgList(int argc, char** argv, int first) {
  for (int i = first; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) fatal("unexpected argument " + a);
    a = a.substr(2);
    for (const auto& kv : kv_)
      if (kv.first == a) fatal("--" + a + " is given twice");
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv_.emplace_back(a, argv[++i]);
    else kv_.emplace_back(a, "");
  }
  used_.assign(kv_.size(), false);
}

std::string ArgList::str(const std::string& name, const std::string& def) const {
  for (size_t i = 0; i < kv_.size(); ++i)
    if (kv_[i].first == name) {
      used_[i] = true;
      if (kv_[i].second.empty()) fatal("--" + name + " needs a value");
      return kv_[i].second;
    }
  return def;
}

std::string ArgList::need(const std::string& name) const {
  const std::string s = str(name, "");
  if (s.empty()) fatal("--" + name + " is required");
  return s;
}

long ArgList::num(const std::string& name, long def, long lo, long hi) const {
  const std::string s = str(name, "");
  return s.empty() ? def : parse_int<long>(s, "--" + name, lo, hi);
}

std::vector<uint32_t> ArgList::nums(const std::string& name, const std::string& def, uint32_t lo, uint32_t hi) const {
  std::vector<uint32_t> v;
  for (const std::string& s : split_list(str(name, def))) v.push_back(parse_int<uint32_t>(s, "--" + name, lo, hi));
  if (v.empty()) fatal("--" + name + " names no value");
  return v;
}

bool ArgList::flag(const std::string& name) const {
  for (size_t i = 0; i < kv_.size(); ++i)
    if (kv_[i].first == name) {
      used_[i] = true;
      if (!kv_[i].second.empty()) fatal("--" + name + " takes no value");
      return true;
    }
  return false;
}

void ArgList::check_used() const {
  for (size_t i = 0; i < kv_.size(); ++i)
    if (!used_[i]) fatal("unknown option --" + kv_[i].first);
}

}  // namespace rkv::bench
