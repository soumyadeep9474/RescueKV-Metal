// Metal device, pipeline cache and command-buffer helpers (metal-cpp, no ARC:
// every owned object sits in an NS::SharedPtr).
#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace rkv {

[[noreturn]] void fatal(const std::string& msg);

// Function-constant values that specialize a pipeline.
class FnConsts {
 public:
  FnConsts& b(uint32_t index, bool v);
  FnConsts& u(uint32_t index, uint32_t v);
  FnConsts& f(uint32_t index, float v);
  std::string key() const;
  NS::SharedPtr<MTL::FunctionConstantValues> make() const;

 private:
  struct Item {
    uint32_t index;
    MTL::DataType type;
    uint32_t bits;
  };
  std::vector<Item> items_;
};

class Device {
 public:
  Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  MTL::Device* mtl() const { return dev_.get(); }
  MTL::CommandQueue* queue() const { return queue_.get(); }
  MTL::ComputePipelineState* pipeline(const std::string& name, const FnConsts& fc = FnConsts());

  uint64_t max_working_set() const { return dev_->recommendedMaxWorkingSetSize(); }
  uint64_t max_buffer_length() const { return dev_->maxBufferLength(); }
  std::string name() const;

  // Allocations added here are kept resident for every command buffer.
  void add_resident(const MTL::Allocation* a);
  void remove_resident(const MTL::Allocation* a);
  void commit_residency();

  // Hang diagnostics, off unless set in the environment. RESCUEKV_GPU_TIMEOUT
  // (seconds): Cmd::run exits with code 75 instead of waiting forever for a
  // command buffer. RESCUEKV_GPU_TRACE=1 (timeout 300 s unless set): every
  // dispatch also gets its own encoder followed by an event signal, so the
  // report names the dispatch that did not finish. Neither changes what the
  // kernels compute.
  struct Trace {
    bool on = false;
    double timeout_s = 0;
    NS::SharedPtr<MTL::SharedEvent> event;
    uint64_t value = 0;  // last value handed out
  };
  Trace& trace() { return trace_; }
  std::string pipeline_name(const MTL::ComputePipelineState* p) const;

 private:
  NS::SharedPtr<MTL::Device> dev_;
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::Library> lib_;
  NS::SharedPtr<MTL::ResidencySet> residency_;
  bool residency_dirty_ = false;
  std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipes_;
  std::unordered_map<const MTL::ComputePipelineState*, std::string> pipe_names_;
  Trace trace_;
};

// One command buffer with one serial compute encoder, inside its own
// autorelease pool. Every dispatch sees the writes of the ones before it.
class Cmd {
 public:
  explicit Cmd(Device& d);
  ~Cmd();
  Cmd(const Cmd&) = delete;
  Cmd& operator=(const Cmd&) = delete;

  void set(MTL::ComputePipelineState* p);
  void buf(uint32_t index, const MTL::Buffer* b, size_t offset = 0);
  void bytes(uint32_t index, const void* p, size_t n);
  template <class T>
  void arg(uint32_t index, const T& v) { bytes(index, &v, sizeof v); }
  void tgmem(uint32_t index, size_t n);
  // Dispatches gx*gy*gz threadgroups of tx*ty*tz threads. Fails if the
  // pipeline cannot run that many threads per threadgroup.
  void dispatch(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty = 1, uint32_t tz = 1);
  // Ends encoding, commits and waits. Fails loudly on a GPU error.
  void run();
  double gpu_ms() const;  // GPUEndTime - GPUStartTime of the finished buffer

 private:
  [[noreturn]] void report_hang(uint64_t last) const;
  struct Rec {  // trace mode: one dispatch
    uint64_t value;
    const MTL::ComputePipelineState* pipe;
    uint32_t g[3], t[3];
    std::map<uint32_t, std::vector<uint8_t>> args;
  };
  Device& dev_;
  NS::AutoreleasePool* pool_ = nullptr;
  NS::SharedPtr<MTL::CommandBuffer> cb_;
  NS::SharedPtr<MTL::ComputeCommandEncoder> enc_;
  MTL::ComputePipelineState* cur_ = nullptr;
  bool done_ = false;
  bool trace_ = false;     // copy of the device setting
  bool enc_used_ = false;  // trace mode: the encoder holds a dispatch
  std::vector<Rec> recs_;
  // Trace mode: the bindings to replay. Buffers and bytes share one index
  // space (the last call wins), so they share one map.
  struct Bind {
    const MTL::Buffer* buf = nullptr;
    size_t offset = 0;
    std::vector<uint8_t> bytes;
  };
  std::map<uint32_t, Bind> sbind_;
  std::map<uint32_t, size_t> stg_;
};

}  // namespace rkv
