#include "gpu_meter.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rkv::bench {

namespace {

std::string text(CFStringRef s) {
  char b[128] = "";
  if (s) CFStringGetCString(s, b, sizeof b, kCFStringEncodingUTF8);
  return b;
}

// Owns a Core Foundation object.
template <class T>
class Ref {
 public:
  Ref() = default;
  explicit Ref(T p) : p_(p) {}
  Ref(Ref&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  Ref& operator=(Ref&& o) noexcept {
    std::swap(p_, o.p_);
    return *this;
  }
  ~Ref() {
    if (p_) CFRelease(p_);
  }
  T get() const { return p_; }
  explicit operator bool() const { return p_ != nullptr; }

 private:
  T p_ = nullptr;
};

// The clocks of the GPU's performance states in MHz, state 0 (off) first: the
// power manager's table of (Hz, mV) pairs.
std::vector<double> gpu_clocks() {
  std::vector<double> v;
  io_iterator_t it = 0;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AppleARMIODevice"), &it) != KERN_SUCCESS) return v;
  for (io_object_t o; (o = IOIteratorNext(it)) != 0; IOObjectRelease(o)) {
    io_name_t name;
    if (IORegistryEntryGetName(o, name) != KERN_SUCCESS || std::strcmp(name, "pmgr") != 0) continue;
    const Ref<CFTypeRef> p(IORegistryEntryCreateCFProperty(o, CFSTR("voltage-states9"), kCFAllocatorDefault, 0));
    if (!p || CFGetTypeID(p.get()) != CFDataGetTypeID()) continue;
    const CFDataRef d = static_cast<CFDataRef>(p.get());
    for (CFIndex i = 0; i + 8 <= CFDataGetLength(d); i += 8) {
      uint32_t hz;
      std::memcpy(&hz, CFDataGetBytePtr(d) + i, 4);
      v.push_back(hz / 1e6);
    }
  }
  IOObjectRelease(it);
  return v;
}

}  // namespace

struct GpuMeter::Impl {
  // The part of libIOReport used here. A channel is a dictionary.
  CFDictionaryRef (*copy_channels)(CFStringRef group, CFStringRef subgroup, uint64_t, uint64_t, uint64_t);
  void (*merge)(CFMutableDictionaryRef into, CFDictionaryRef from, CFTypeRef);
  CFTypeRef (*subscribe)(void*, CFMutableDictionaryRef wanted, CFMutableDictionaryRef* got, uint64_t, CFTypeRef);
  CFDictionaryRef (*samples)(CFTypeRef subscription, CFMutableDictionaryRef channels, CFTypeRef);
  CFDictionaryRef (*difference)(CFDictionaryRef from, CFDictionaryRef to, CFTypeRef);
  CFStringRef (*name)(CFDictionaryRef channel);
  CFStringRef (*unit)(CFDictionaryRef channel);
  int64_t (*integer)(CFDictionaryRef channel, int32_t);
  int32_t (*states)(CFDictionaryRef channel);
  int64_t (*residency)(CFDictionaryRef channel, int32_t state);

  std::vector<double> clocks;
  Ref<CFTypeRef> subscription;
  Ref<CFMutableDictionaryRef> channels;
  Ref<CFDictionaryRef> first;

  bool open() {
    void* lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);  // stays loaded
    if (!lib) return false;
    bool all = true;
    auto load = [&](auto& f, const char* symbol) {
      f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, symbol));
      all = all && f != nullptr;
    };
    load(copy_channels, "IOReportCopyChannelsInGroup");
    load(merge, "IOReportMergeChannels");
    load(subscribe, "IOReportCreateSubscription");
    load(samples, "IOReportCreateSamples");
    load(difference, "IOReportCreateSamplesDelta");
    load(name, "IOReportChannelGetChannelName");
    load(unit, "IOReportChannelGetUnitLabel");
    load(integer, "IOReportSimpleGetIntegerValue");
    load(states, "IOReportStateGetCount");
    load(residency, "IOReportStateGetResidency");
    if (!all) return false;
    clocks = gpu_clocks();
    const Ref<CFDictionaryRef> energy(copy_channels(CFSTR("Energy Model"), nullptr, 0, 0, 0));
    const Ref<CFDictionaryRef> clock(copy_channels(CFSTR("GPU Stats"), CFSTR("GPU Performance States"), 0, 0, 0));
    if (!energy || !clock || clocks.size() < 2) return false;
    const Ref<CFMutableDictionaryRef> wanted(CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, energy.get()));
    merge(wanted.get(), clock.get(), nullptr);
    CFMutableDictionaryRef got = nullptr;
    subscription = Ref<CFTypeRef>(subscribe(nullptr, wanted.get(), &got, 0, nullptr));
    channels = Ref<CFMutableDictionaryRef>(got);
    if (!subscription || !channels) return false;
    // One reading, to see that both channels are there.
    first = Ref<CFDictionaryRef>(samples(subscription.get(), channels.get(), nullptr));
    bool has_energy = false, has_clock = false;
    read(has_energy, has_clock);
    return has_energy && has_clock;
  }

  Reading read(bool& has_energy, bool& has_clock) {
    Reading r;
    const Ref<CFDictionaryRef> now(samples(subscription.get(), channels.get(), nullptr));
    if (!first || !now) return r;
    const Ref<CFDictionaryRef> d(difference(first.get(), now.get(), nullptr));
    if (!d) return r;
    const CFArrayRef list = static_cast<CFArrayRef>(CFDictionaryGetValue(d.get(), CFSTR("IOReportChannels")));
    for (CFIndex i = 0; list && i < CFArrayGetCount(list); ++i) {
      const CFDictionaryRef c = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, i));
      const std::string n = text(name(c));
      if (n == "GPU Energy") {
        const std::string u = text(unit(c));
        const double scale = u.starts_with("nJ") ? 1e-9 : u.starts_with("uJ") ? 1e-6 : u.starts_with("mJ") ? 1e-3 : 0.0;
        r.joules = double(integer(c, 0)) * scale;
        has_energy = scale > 0;
      } else if (n == "GPUPH" && states(c) >= int32_t(clocks.size())) {
        double ticks = 0, cycles = 0;
        bool known = true;  // the chip may list more states than its table has, but then does not use them
        for (int32_t s = 1; s < states(c); ++s) {
          const double t = double(residency(c, s));
          ticks += t;
          if (size_t(s) < clocks.size()) cycles += t * clocks[size_t(s)];
          else known = known && t == 0;
        }
        r.active_s = ticks / 24e6;
        r.mhz = known && ticks > 0 ? cycles / ticks : 0.0;
        has_clock = text(unit(c)).starts_with("24Mticks");
      }
    }
    return r;
  }
};

GpuMeter::GpuMeter() : m_(std::make_unique<Impl>()) {
  if (!m_->open()) m_.reset();
}
GpuMeter::~GpuMeter() = default;

void GpuMeter::start() {
  if (m_) m_->first = Ref<CFDictionaryRef>(m_->samples(m_->subscription.get(), m_->channels.get(), nullptr));
}

GpuMeter::Reading GpuMeter::stop() {
  bool e = false, c = false;
  return m_ ? m_->read(e, c) : Reading{};
}

}  // namespace rkv::bench
