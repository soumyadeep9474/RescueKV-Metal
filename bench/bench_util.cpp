#include "bench_util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <ctime>
#include <fstream>
#include <sstream>
#include <thread>

#include "../shaders/common.h"
#include "device.h"

namespace rkv::bench {

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fatal("cannot read " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// FIPS 180-4 SHA-256.
std::string sha256_hex(const std::string& data) {
  static const uint32_t K[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
      0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
      0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
      0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::string m = data;
  const uint64_t bits = uint64_t(data.size()) * 8;
  m += static_cast<char>(0x80);
  while (m.size() % 64 != 56) m += '\0';
  for (int i = 7; i >= 0; --i) m += static_cast<char>((bits >> (8 * i)) & 0xff);
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (size_t off = 0; off < m.size(); off += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = uint32_t(uint8_t(m[off + 4 * i])) << 24 | uint32_t(uint8_t(m[off + 4 * i + 1])) << 16 |
             uint32_t(uint8_t(m[off + 4 * i + 2])) << 8 | uint32_t(uint8_t(m[off + 4 * i + 3]));
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  char out[65];
  for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
  return out;
}

std::string power_source() {
  FILE* p = popen("/usr/bin/pmset -g ps 2>/dev/null", "r");
  if (!p) return "unknown";
  char line[256] = {0};
  std::string out = "unknown";
  if (std::fgets(line, sizeof line, p)) {
    const std::string l = line;
    const size_t a = l.find('\''), b = a == std::string::npos ? a : l.find('\'', a + 1);
    if (b != std::string::npos) out = l.substr(a + 1, b - a - 1);
  }
  pclose(p);
  return out;
}

bool low_power_mode() { return NS::ProcessInfo::processInfo()->isLowPowerModeEnabled(); }

std::string thermal_state() {
  switch (NS::ProcessInfo::processInfo()->thermalState()) {
    case NS::ProcessInfoThermalStateNominal: return "nominal";
    case NS::ProcessInfoThermalStateFair: return "fair";
    case NS::ProcessInfoThermalStateSerious: return "serious";
    case NS::ProcessInfoThermalStateCritical: return "critical";
  }
  return "unknown";
}

namespace {
std::atomic<int> g_awake{0};  // 0: nothing held; 1: idle sleep blocked; 2: and the display kept on
}

KeepAwake::KeepAwake(const std::string& reason, bool display) {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  NS::ActivityOptions opts = NS::ActivityUserInitiated;
  if (display) opts |= NS::ActivityIdleDisplaySleepDisabled;
  NS::Object* a =
      NS::ProcessInfo::processInfo()->beginActivity(opts, NS::String::string(reason.c_str(), NS::UTF8StringEncoding));
  if (a) activity_ = a->retain();
  pool->release();
  if (activity_) g_awake = display ? 2 : 1;
}

KeepAwake::~KeepAwake() {
  if (!activity_) return;
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  NS::ProcessInfo::processInfo()->endActivity(activity_);
  activity_->release();
  pool->release();
  g_awake = 0;
}

std::string run_conditions() {
  const int a = g_awake.load();
  return "power " + power_source() + ", low power mode " + (low_power_mode() ? "on" : "off") + ", thermal state " +
         thermal_state() +
         (a == 2 ? ", idle sleep blocked and display kept on" : a == 1 ? ", idle sleep blocked" : ", idle sleep allowed");
}

std::string now_iso() {
  const std::time_t t = std::time(nullptr);
  char b[32];
  std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  return b;
}

void parallel_for(size_t n, const std::function<void(size_t)>& fn) {
  const size_t threads = std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
  if (threads <= 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  for (size_t t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < n;) fn(i);
    });
  for (auto& th : pool) th.join();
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
    out[r].argmax = static_cast<int32_t>(best);
    out[r].nll = targets[r] >= 0 ? std::log(s) + mx - x[targets[r]] : 0.0;
  });
}

bool parse_profile(const std::string& spec, QuantProfile& p) {
  if (spec == "fp16") return false;
  p = QuantProfile{};
  p.trigger = RKV_TRIG_NONE;
  p.rho = 0;
  std::stringstream ss(spec);
  std::string f;
  bool have_k = false, have_v = false;
  while (std::getline(ss, f, '-')) {
    if (f.empty()) continue;
    auto bits = [&](const std::string& s, int& b, bool& lm) {
      lm = s.size() > 2 && s.compare(s.size() - 2, 2, "lm") == 0;
      b = std::stoi(s.substr(1, s.size() - 1 - (lm ? 2 : 0)));
      if (b != 3 && b != 4 && b != 8 && b != 16) fatal("bits must be 3, 4, 8 or 16 in profile " + spec);
      if (lm && b != 3 && b != 4) fatal("Lloyd-Max levels exist for 3 and 4 bits only: " + spec);
    };
    if (f[0] == 'k' && f.size() > 1 && std::isdigit(static_cast<unsigned char>(f[1]))) { bits(f, p.kbits, p.klloyd); have_k = true; }
    else if (f[0] == 'v' && f.size() > 1 && std::isdigit(static_cast<unsigned char>(f[1]))) { bits(f, p.vbits, p.vlloyd); have_v = true; }
    else if (f == "ctr") p.center = 3;
    else if (f == "ctrk") p.center = 1;
    else if (f == "ctrv") p.center = 2;
    else if (f == "rot") p.rotate = true;
    else if (f == "norot") p.rotate = false;
    else if (f == "none") p.trigger = RKV_TRIG_NONE;
    else if (f == "l2") p.trigger = RKV_TRIG_L2;
    else if (f == "norm") p.trigger = RKV_TRIG_NORM;
    else if (f == "rand") p.trigger = RKV_TRIG_RAND;
    else if (f == "int8") p.pool8 = true;
    else if (std::isdigit(static_cast<unsigned char>(f[0])) || f[0] == '.') p.rho = std::stod(f) / 100.0;
    else fatal("unknown field '" + f + "' in profile " + spec);
  }
  if (!have_k || !have_v) fatal("profile " + spec + " needs k<bits> and v<bits>");
  if (p.trigger != RKV_TRIG_NONE && p.rho <= 0) fatal("profile " + spec + " has a trigger but no budget");
  return true;
}

Csv::Csv(const std::string& path, const std::vector<std::string>& comments, const std::string& header, bool append) {
  bool fresh = true;
  if (append) {
    if (FILE* e = std::fopen(path.c_str(), "r")) {
      fresh = std::fgetc(e) == EOF;
      std::fclose(e);
    }
  }
  f_ = std::fopen(path.c_str(), fresh ? "w" : "a");
  if (!f_) fatal("cannot write " + path);
  if (!fresh) return;
  for (const auto& c : comments) std::fprintf(f_, "# %s\n", c.c_str());
  std::fprintf(f_, "%s\n", header.c_str());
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
  std::fflush(f_);
}

ArgList::ArgList(int argc, char** argv, int first) {
  for (int i = first; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) fatal("unexpected argument " + a);
    a = a.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv_.emplace_back(a, argv[++i]);
    else kv_.emplace_back(a, "");
  }
  used_.assign(kv_.size(), false);
}

std::string ArgList::str(const std::string& name, const std::string& def) const {
  for (size_t i = 0; i < kv_.size(); ++i)
    if (kv_[i].first == name) { used_[i] = true; return kv_[i].second; }
  return def;
}

long ArgList::num(const std::string& name, long def) const {
  const std::string s = str(name, "");
  return s.empty() ? def : std::stol(s);
}

double ArgList::real(const std::string& name, double def) const {
  const std::string s = str(name, "");
  return s.empty() ? def : std::stod(s);
}

bool ArgList::flag(const std::string& name) const {
  for (size_t i = 0; i < kv_.size(); ++i)
    if (kv_[i].first == name) { used_[i] = true; return true; }
  return false;
}

void ArgList::check_used() const {
  for (size_t i = 0; i < kv_.size(); ++i)
    if (!used_[i]) fatal("unknown option --" + kv_[i].first);
}

}  // namespace rkv::bench
