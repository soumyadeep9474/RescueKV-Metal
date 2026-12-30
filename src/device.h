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

std::string program_path();
// The compiled shaders: RESCUEKV_METALLIB in the environment, else
// rescuekv.metallib next to the program, else the one of its build folder.
std::string metallib_path();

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

  // GPU time by kernel, for the benchmarks. After start_profile(), every
  // dispatch, together with those that overlap it, gets an encoder of its own
  // with a time stamp at both ends. The encoders cost a few microseconds each,
  // so a step takes longer than without; the times of the kernels leave that
  // out. A fence keeps the encoders apart: without it Metal runs two at the
  // same time when they share no buffer that one of them writes. Kernels that
  // overlap are one row, their names joined by +.
  struct KernelTime {
    uint64_t dispatches = 0;
    double ms = 0;
  };
  void start_profile();
  std::map<std::string, KernelTime> stop_profile();  // since start_profile()
  MTL::CounterSampleBuffer* profile_samples() const { return samples_.get(); }  // null when off
  MTL::Fence* profile_fence() const { return fence_.get(); }
  void add_profile(const std::string& kernel, uint64_t dispatches, double ms);

 private:
  NS::SharedPtr<MTL::Device> dev_;
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::Library> lib_;
  NS::SharedPtr<MTL::ResidencySet> residency_;
  bool residency_dirty_ = false;
  std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipes_;
  std::unordered_map<const MTL::ComputePipelineState*, std::string> pipe_names_;
  Trace trace_;
  NS::SharedPtr<MTL::CounterSampleBuffer> samples_;
  NS::SharedPtr<MTL::Fence> fence_;
  std::map<std::string, KernelTime> kernel_times_;
};

// One command buffer with one compute encoder, inside its own autorelease
// pool. Every dispatch waits for the ones before it and sees their writes,
// except where overlap() says it need not.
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
  // The next dispatch may run at the same time as the one before it (and as
  // those that one overlaps): neither writes what the other reads or writes.
  void overlap() { overlap_ = true; }
  // Dispatches gx*gy*gz threadgroups of tx*ty*tz threads. Fails if the
  // pipeline cannot run that many threads per threadgroup.
  void dispatch(uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty = 1, uint32_t tz = 1);
  // Ends encoding, commits and waits. Fails loudly on a GPU error.
  void run();
  double gpu_ms() const;  // GPUEndTime - GPUStartTime of the finished buffer

 private:
  [[noreturn]] void report_hang(uint64_t last) const;
  void replay_bindings();  // into the new encoder enc_
  void read_profile();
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
  bool started_ = false;   // the encoder holds a dispatch
  bool overlap_ = false;   // for the next dispatch
  bool trace_ = false;     // copy of the device setting
  bool enc_used_ = false;  // trace mode: the encoder holds a dispatch
  std::vector<Rec> recs_;
  // Profile mode: the kernels of each encoder, whose time stamps are samples
  // 2i and 2i + 1.
  bool profile_ = false;
  std::vector<std::vector<std::string>> timed_;
  // Trace and profile mode: the bindings to replay. Buffers and bytes share
  // one index space (the last call wins), so they share one map.
  struct Bind {
    const MTL::Buffer* buf = nullptr;
    size_t offset = 0;
    std::vector<uint8_t> bytes;
  };
  std::map<uint32_t, Bind> sbind_;
  std::map<uint32_t, size_t> stg_;
};

}  // namespace rkv
