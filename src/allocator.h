// Shared-storage buffers with byte accounting per category. Every buffer is
// added to the device's residency set.
#pragma once

#include <cstdint>
#include <map>
#include <string>

#include "device.h"

namespace rkv {

struct Buffer {
  NS::SharedPtr<MTL::Buffer> b;
  MTL::Buffer* get() const { return b.get(); }
  void* data() const { return b->contents(); }
  template <class T>
  T* as() const { return static_cast<T*>(b->contents()); }
  size_t size() const { return b ? b->length() : 0; }
  explicit operator bool() const { return static_cast<bool>(b); }
};

class Allocator {
 public:
  explicit Allocator(Device& d) : dev_(d) {}
  // A zero-filled buffer in shared storage.
  Buffer alloc(const std::string& category, size_t bytes);
  // A buffer over existing memory without copying. ptr and bytes must be
  // multiples of the page size.
  Buffer wrap(const std::string& category, void* ptr, size_t bytes);
  void free(Buffer& b);

  uint64_t allocated(const std::string& category) const;  // sum of allocatedSize()
  uint64_t total() const;
  std::string report() const;

 private:
  Device& dev_;
  struct Rec {
    std::string category;
    uint64_t bytes;
  };
  std::map<const MTL::Buffer*, Rec> recs_;
};

}  // namespace rkv
