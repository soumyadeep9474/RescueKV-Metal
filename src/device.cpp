// The one translation unit that holds the metal-cpp implementation.
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include "device.h"

#include <mach-o/dyld.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <set>
#include <utility>

#include "error.h"
#include "parse_num.h"

namespace rkv {

namespace {

struct Pool {
  NS::AutoreleasePool* p = NS::AutoreleasePool::alloc()->init();
  ~Pool() { p->release(); }
};

std::string err_str(const NS::Error* e) {
  if (!e) return "unknown error";
  const NS::String* d = e->localizedDescription();
  return d ? d->utf8String() : "unknown error";
}

NS::String* ns(const std::string& s) { return NS::String::string(s.c_str(), NS::UTF8StringEncoding); }

}  // namespace

std::string program_path() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string exe(size, '\0');
  if (_NSGetExecutablePath(exe.data(), &size) != 0) fatal("cannot find the path of this program");
  exe.resize(exe.find('\0'));
  return exe;
}

std::string metallib_path() {
  if (const char* env = std::getenv("RESCUEKV_METALLIB")) return env;
  const std::string exe = program_path(), beside = exe.substr(0, exe.rfind('/') + 1) + "rescuekv.metallib";
  return access(beside.c_str(), R_OK) == 0 ? beside : RESCUEKV_METALLIB;
}

// ---- Function constants ------------------------------------------------------------

FnConsts& FnConsts::b(uint32_t index, bool v) {
  items_.push_back({index, MTL::DataTypeBool, v ? 1u : 0u});
  return *this;
}

FnConsts& FnConsts::u(uint32_t index, uint32_t v) {
  items_.push_back({index, MTL::DataTypeUInt, v});
  return *this;
}

FnConsts& FnConsts::f(uint32_t index, float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  items_.push_back({index, MTL::DataTypeFloat, bits});
  return *this;
}

std::string FnConsts::key() const {
  std::string k;
  for (const Item& it : items_)
    k += "|" + std::to_string(it.index) + ":" + std::to_string(static_cast<int>(it.type)) + ":" + std::to_string(it.bits);
  return k;
}

NS::SharedPtr<MTL::FunctionConstantValues> FnConsts::make() const {
  auto v = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
  for (const Item& it : items_) {
    if (it.type == MTL::DataTypeBool) {
      const bool b = it.bits != 0;
      v->setConstantValue(&b, it.type, it.index);
    } else {
      v->setConstantValue(&it.bits, it.type, it.index);
    }
  }
  return v;
}

// ---- Device --------------------------------------------------------------------------

Device::Device() {
  Pool pool;
  dev_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!dev_) fatal("no Metal device");
  // Prefill attention uses Metal 4 tensor operations.
  if (!dev_->supportsFamily(MTL::GPUFamilyMetal4)) fatal(name() + " does not support Metal 4");
  queue_ = NS::TransferPtr(dev_->newCommandQueue());
  const std::string path = metallib_path();
  NS::Error* err = nullptr;
  lib_ = NS::TransferPtr(dev_->newLibrary(ns(path), &err));
  if (!lib_) fatal("cannot load shader library " + path + ": " + err_str(err));
  auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
  desc->setInitialCapacity(64);
  residency_ = NS::TransferPtr(dev_->newResidencySet(desc.get(), &err));
  if (!residency_) fatal("cannot create residency set: " + err_str(err));
  queue_->addResidencySet(residency_.get());
  if (const char* t = std::getenv("RESCUEKV_GPU_TIMEOUT")) trace_.timeout_s = parse_real(t, "RESCUEKV_GPU_TIMEOUT", 0, 1e6);
  if (const char* t = std::getenv("RESCUEKV_GPU_TRACE")) trace_.on = parse_int<int>(t, "RESCUEKV_GPU_TRACE", 0, 1) == 1;
  if (trace_.on && trace_.timeout_s <= 0) trace_.timeout_s = 300;
  if (trace_.timeout_s > 0) {
    trace_.event = NS::TransferPtr(dev_->newSharedEvent());
    std::fprintf(stderr, "rescuekv: command buffers time out after %g s%s\n", trace_.timeout_s,
                 trace_.on ? "; one encoder per dispatch (RESCUEKV_GPU_TRACE)" : "");
  }
}

std::string Device::pipeline_name(const MTL::ComputePipelineState* p) const {
  auto it = pipe_names_.find(p);
  return it == pipe_names_.end() ? "?" : it->second;
}

std::string Device::name() const { return dev_->name()->utf8String(); }

MTL::ComputePipelineState* Device::pipeline(const std::string& name, const FnConsts& fc) {
  const std::string key = name + fc.key();
  auto it = pipes_.find(key);
  if (it != pipes_.end()) return it->second.get();
  Pool pool;
  NS::Error* err = nullptr;
  auto values = fc.make();
  auto fn = NS::TransferPtr(lib_->newFunction(ns(name), values.get(), &err));
  if (!fn) fatal("shader function " + name + ": " + err_str(err));
  auto ps = NS::TransferPtr(dev_->newComputePipelineState(fn.get(), &err));
  if (!ps) fatal("pipeline " + name + ": " + err_str(err));
  MTL::ComputePipelineState* raw = ps.get();
  pipes_.emplace(key, std::move(ps));
  pipe_names_[raw] = key;
  return raw;
}

namespace {
constexpr NS::UInteger kSamples = 4096;  // 32 KB, the most a sample buffer holds
}

void Device::start_profile() {
  Pool pool;
  if (!dev_->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary)) fatal(name() + " cannot time single kernels");
  const NS::Array* sets = dev_->counterSets();
  const MTL::CounterSet* stamps = nullptr;
  for (NS::UInteger i = 0; sets && i < sets->count(); ++i) {
    const auto* s = sets->object<MTL::CounterSet>(i);
    if (s->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) stamps = s;
  }
  if (!stamps) fatal(name() + " has no time stamp counter");
  auto desc = NS::TransferPtr(MTL::CounterSampleBufferDescriptor::alloc()->init());
  desc->setCounterSet(stamps);
  desc->setSampleCount(kSamples);
  desc->setStorageMode(MTL::StorageModeShared);
  NS::Error* err = nullptr;
  samples_ = NS::TransferPtr(dev_->newCounterSampleBuffer(desc.get(), &err));
  if (!samples_) fatal("cannot create a counter sample buffer: " + err_str(err));
  fence_ = NS::TransferPtr(dev_->newFence());
  kernel_times_.clear();
}

std::map<std::string, Device::KernelTime> Device::stop_profile() {
  samples_.reset();
  fence_.reset();
  return std::move(kernel_times_);
}

void Device::add_profile(const std::string& kernel, uint64_t dispatches, double ms) {
  KernelTime& t = kernel_times_[kernel];
  t.dispatches += dispatches;
  t.ms += ms;
}

void Device::add_resident(const MTL::Allocation* a) {
  residency_->addAllocation(a);
  residency_dirty_ = true;
}

void Device::remove_resident(const MTL::Allocation* a) {
  residency_->removeAllocation(a);
  residency_dirty_ = true;
}

void Device::commit_residency() {
  if (!residency_dirty_) return;
  residency_->commit();
  residency_->requestResidency();
  residency_dirty_ = false;
}

// ---- Command buffer -----------------------------------------------------------------

Cmd::Cmd(Device& d) : dev_(d), trace_(d.trace().on), profile_(!d.trace().on && d.profile_samples() != nullptr) {
  pool_ = NS::AutoreleasePool::alloc()->init();
  d.commit_residency();
  cb_ = NS::RetainPtr(d.queue()->commandBuffer());
  enc_ = NS::RetainPtr(cb_->computeCommandEncoder(MTL::DispatchTypeConcurrent));
}

Cmd::~Cmd() {
  if (!done_) enc_->endEncoding();
  enc_.reset();
  cb_.reset();
  pool_->release();
}

void Cmd::set(MTL::ComputePipelineState* p) {
  if (p == cur_) return;
  enc_->setComputePipelineState(p);
  cur_ = p;
}

void Cmd::buf(uint32_t index, const MTL::Buffer* b, size_t offset) {
  enc_->setBuffer(b, offset, index);
  if (trace_ || profile_) sbind_[index] = Bind{b, offset, {}};
}

void Cmd::bytes(uint32_t index, const void* p, size_t n) {
  enc_->setBytes(p, n, index);
  if (trace_ || profile_)
    sbind_[index] = Bind{nullptr, 0, std::vector<uint8_t>(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n)};
}

void Cmd::tgmem(uint32_t index, size_t n) {
  enc_->setThreadgroupMemoryLength(n, index);
  if (trace_ || profile_) stg_[index] = n;
}

void Cmd::replay_bindings() {
  enc_->setComputePipelineState(cur_);
  for (const auto& [i, b] : sbind_) {
    if (b.buf) enc_->setBuffer(b.buf, b.offset, i);
    else enc_->setBytes(b.bytes.data(), b.bytes.size(), i);
  }
  for (const auto& [i, n] : stg_) enc_->setThreadgroupMemoryLength(n, i);
}

void Cmd::dispatch(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
  const uint64_t threads = uint64_t(tx) * ty * tz;
  if (!cur_) fatal("dispatch without a pipeline");
  if (threads > cur_->maxTotalThreadsPerThreadgroup())
    fatal("threadgroup of " + std::to_string(threads) + " threads exceeds the pipeline limit of " +
          std::to_string(cur_->maxTotalThreadsPerThreadgroup()));
  if (gx == 0 || gy == 0 || gz == 0) {
    overlap_ = false;  // it was for this dispatch
    return;
  }
  if (trace_) {
    Device::Trace& tr = dev_.trace();
    if (enc_used_) {
      // The previous dispatch keeps its encoder, then signals; this one gets
      // a new encoder with every binding replayed.
      enc_->endEncoding();
      cb_->encodeSignalEvent(tr.event.get(), recs_.back().value);
      enc_ = NS::RetainPtr(cb_->computeCommandEncoder());
      replay_bindings();
    }
    Rec r{++tr.value, cur_, {gx, gy, gz}, {tx, ty, tz}, {}};
    for (const auto& [i, b] : sbind_)
      if (!b.buf) r.args[i] = b.bytes;
    recs_.push_back(std::move(r));
    enc_used_ = true;
  }
  if (profile_) {
    if (!started_ || !overlap_) {
      if (2 * timed_.size() + 2 > kSamples) fatal("too many dispatches to time in one command buffer");
      if (started_) enc_->updateFence(dev_.profile_fence());
      enc_->endEncoding();
      const auto desc = MTL::ComputePassDescriptor::computePassDescriptor();
      desc->setDispatchType(MTL::DispatchTypeConcurrent);
      auto* at = desc->sampleBufferAttachments()->object(0);
      at->setSampleBuffer(dev_.profile_samples());
      at->setStartOfEncoderSampleIndex(2 * timed_.size());
      at->setEndOfEncoderSampleIndex(2 * timed_.size() + 1);
      enc_ = NS::RetainPtr(cb_->computeCommandEncoder(desc));
      if (started_) enc_->waitForFence(dev_.profile_fence());
      replay_bindings();
      timed_.emplace_back();
    }
    timed_.back().push_back(dev_.pipeline_name(cur_));
  } else if (started_ && !overlap_) {
    enc_->memoryBarrier(MTL::BarrierScopeBuffers);
  }
  started_ = true;
  overlap_ = false;
  enc_->dispatchThreadgroups(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
}

void Cmd::run() {
  enc_->endEncoding();
  Device::Trace& tr = dev_.trace();
  uint64_t last = 0;
  if (tr.timeout_s > 0) {
    last = (trace_ && !recs_.empty()) ? recs_.back().value : ++tr.value;
    cb_->encodeSignalEvent(tr.event.get(), last);
  }
  cb_->commit();
  if (tr.timeout_s > 0 && !tr.event->waitUntilSignaledValue(last, uint64_t(tr.timeout_s * 1000.0))) report_hang(last);
  cb_->waitUntilCompleted();
  done_ = true;
  if (cb_->status() == MTL::CommandBufferStatusError) fatal("command buffer failed: " + err_str(cb_->error()));
  if (!timed_.empty()) read_profile();
}

void Cmd::read_profile() {
  NS::Data* data = dev_.profile_samples()->resolveCounterRange(NS::Range(0, 2 * timed_.size()));
  if (!data || data->length() < 2 * timed_.size() * sizeof(MTL::CounterResultTimestamp)) fatal("cannot read the time stamps");
  const auto* t = static_cast<const MTL::CounterResultTimestamp*>(data->bytes());
  for (size_t i = 0; i < timed_.size(); ++i) {
    std::string name;
    std::set<std::string> seen;
    for (const std::string& key : timed_[i]) {
      const std::string kernel = key.substr(0, key.find('|'));  // without its constants
      if (seen.insert(kernel).second) name += (name.empty() ? "" : "+") + kernel;
    }
    if (t[2 * i].timestamp == MTL::CounterErrorValue || t[2 * i + 1].timestamp == MTL::CounterErrorValue)
      fatal("no time stamp for " + name);
    dev_.add_profile(name, timed_[i].size(), double(t[2 * i + 1].timestamp - t[2 * i].timestamp) * 1e-6);  // from ns
  }
}

void Cmd::report_hang(uint64_t last) const {
  const Device::Trace& tr = dev_.trace();
  const uint64_t done = tr.event->signaledValue();
  const std::time_t now = std::time(nullptr);
  char when[32];
  std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
  std::fprintf(stderr, "\nrescuekv: %s: command buffer not finished after %g s (event at %llu, waiting for %llu)\n",
               when, tr.timeout_s, static_cast<unsigned long long>(done), static_cast<unsigned long long>(last));
  for (size_t i = 0; i < recs_.size(); ++i) {
    if (recs_[i].value <= done) continue;
    std::fprintf(stderr, "  dispatch %zu of %zu has not finished: %s grid %ux%ux%u, threadgroup %ux%ux%u\n", i + 1,
                 recs_.size(), dev_.pipeline_name(recs_[i].pipe).c_str(), recs_[i].g[0], recs_[i].g[1], recs_[i].g[2],
                 recs_[i].t[0], recs_[i].t[1], recs_[i].t[2]);
    for (const auto& [idx, v] : recs_[i].args) {
      std::fprintf(stderr, "    bytes(%u):", idx);
      for (size_t w = 0; w + 4 <= v.size(); w += 4) {
        uint32_t x;
        std::memcpy(&x, v.data() + w, 4);
        std::fprintf(stderr, " %u", x);
      }
      std::fprintf(stderr, "\n");
    }
    for (size_t j = i > 3 ? i - 3 : 0; j < i; ++j)
      std::fprintf(stderr, "  finished before it: %s\n", dev_.pipeline_name(recs_[j].pipe).c_str());
    break;
  }
  std::fflush(stderr);
  std::_Exit(75);
}

double Cmd::gpu_ms() const { return (cb_->GPUEndTime() - cb_->GPUStartTime()) * 1e3; }

}  // namespace rkv
