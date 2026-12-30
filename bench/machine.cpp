#include "machine.h"

#include <CommonCrypto/CommonDigest.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "bench_util.h"
#include "device.h"
#include "error.h"
#include "gguf.h"

namespace rkv::bench {

namespace {

std::string hex(const unsigned char (&d)[CC_SHA256_DIGEST_LENGTH]) {
  std::string s;
  char b[3];
  for (unsigned char c : d) {
    std::snprintf(b, sizeof b, "%02x", c);
    s += b;
  }
  return s;
}

std::atomic<int> g_awake{0};  // 0: nothing held; 1: idle sleep blocked; 2: and the display kept on

}  // namespace

std::string sha256_hex(const std::string& data) {
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  for (size_t at = 0; at < data.size(); at += 1u << 30)
    CC_SHA256_Update(&c, data.data() + at, static_cast<CC_LONG>(std::min<size_t>(1u << 30, data.size() - at)));
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(d, &c);
  return hex(d);
}

std::string FileId::describe() const { return name + ", " + std::to_string(bytes) + " bytes, sha256 " + sha256; }

FileId file_id(const std::string& path) {
  const std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
  if (!f) fatal("cannot read " + path);
  FileId id;
  id.name = base_name(path);
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  std::vector<unsigned char> buf(size_t(8) << 20);
  for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), f.get())) > 0;) {
    CC_SHA256_Update(&c, buf.data(), static_cast<CC_LONG>(n));
    id.bytes += n;
  }
  if (std::ferror(f.get())) fatal("cannot read " + path);
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(d, &c);
  id.sha256 = hex(d);
  return id;
}

std::string describe_model(const GgufFile& f, const FileId& id) {
  return "model " + (f.has("general.name") ? f.str("general.name") : std::string("(unnamed)")) + ": " + id.describe();
}

std::string engine_id() {
  return sha256_hex(file_id(program_path()).sha256 + file_id(metallib_path()).sha256).substr(0, 16);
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
         (a == 2 ? ", idle sleep blocked and display kept on" : a == 1 ? ", idle sleep blocked" : ", idle sleep allowed") +
         ", macOS " + NS::ProcessInfo::processInfo()->operatingSystemVersionString()->utf8String();
}

}  // namespace rkv::bench
