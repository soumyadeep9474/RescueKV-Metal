// Shared-storage buffers with byte accounting per category. Every buffer is
// added to the device's residency set.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include "device.h"

namespace rkv {

class Allocator;

// A Metal buffer that leaves the residency set and the accounting when it is
// destroyed. The allocator must outlive it.
class Buffer {
 public:
  Buffer() = default;
  Buffer(Buffer&& o) noexcept { swap(o); }
  Buffer& operator=(Buffer&& o) noexcept {
    Buffer t(std::move(o));
    swap(t);
    return *this;
  }
  ~Buffer();
  MTL::Buffer* get() const { return b_.get(); }
  void* data() const { return b_->contents(); }
  template <class T>
  T* as() const { return static_cast<T*>(b_->contents()); }
  size_t size() const { return b_ ? b_->length() : 0; }
  explicit operator bool() const { return static_cast<bool>(b_); }

 private:
  friend class Allocator;
  void swap(Buffer& o) noexcept {
    std::swap(b_, o.b_);
    std::swap(owner_, o.owner_);
  }
  NS::SharedPtr<MTL::Buffer> b_;
  Allocator* owner_ = nullptr;
};

class Allocator {
 public:
  explicit Allocator(Device& d) : dev_(d) {}
  Allocator(const Allocator&) = delete;
  Allocator& operator=(const Allocator&) = delete;
  // A zero-filled buffer in shared storage.
  Buffer alloc(const std::string& category, size_t bytes);
  // A buffer over existing memory without copying. ptr and bytes must be
  // multiples of the page size.
  Buffer wrap(const std::string& category, void* ptr, size_t bytes);
  void free(Buffer& b);  // before its destructor would

  uint64_t allocated(const std::string& category) const;  // sum of allocatedSize()
  uint64_t total() const;
  std::string report() const;

 private:
  void own(Buffer& b, const std::string& category);
  Device& dev_;
  struct Rec {
    std::string category;
    uint64_t bytes;
  };
  std::map<const MTL::Buffer*, Rec> recs_;
};

}  // namespace rkv
