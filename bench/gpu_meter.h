// GPU energy and clock, from the counters that macOS keeps for itself.
//
// They need no administrator rights, unlike powermetrics, but the library that
// reads them (libIOReport) is private. It is loaded at run time and used by the
// benchmarks only: if anything about it is not as expected, there is no meter,
// and the results say so.
#pragma once

#include <memory>

namespace rkv::bench {

class GpuMeter {
 public:
  GpuMeter();
  ~GpuMeter();
  GpuMeter(const GpuMeter&) = delete;
  GpuMeter& operator=(const GpuMeter&) = delete;

  bool available() const { return m_ != nullptr; }

  // What the whole GPU did between start() and stop(), for any program.
  struct Reading {
    double joules = 0;    // the counter moves about every 20 ms: measure for a second or more
    double active_s = 0;  // time with the GPU powered
    double mhz = 0;       // mean clock over that time; exact for short stretches too
  };
  void start();
  Reading stop();

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace rkv::bench
