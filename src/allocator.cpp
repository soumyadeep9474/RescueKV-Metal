#include "allocator.h"

#include <cstdio>
#include <cstring>

#include "error.h"

namespace rkv {

Buffer::~Buffer() {
  if (owner_) owner_->free(*this);
}

void Allocator::own(Buffer& b, const std::string& category) {
  b.owner_ = this;
  dev_.add_resident(b.get());
  recs_[b.get()] = {category, b.get()->allocatedSize()};
}

Buffer Allocator::alloc(const std::string& category, size_t bytes) {
  if (bytes == 0) bytes = 16;
  if (bytes > dev_.max_buffer_length())
    fatal("buffer of " + std::to_string(bytes) + " bytes for " + category + " exceeds maxBufferLength " +
          std::to_string(dev_.max_buffer_length()));
  Buffer out;
  out.b_ = NS::TransferPtr(dev_.mtl()->newBuffer(bytes, MTL::ResourceStorageModeShared));
  if (!out.b_) fatal("cannot allocate " + std::to_string(bytes) + " bytes for " + category);
  std::memset(out.data(), 0, bytes);
  own(out, category);
  return out;
}

Buffer Allocator::wrap(const std::string& category, void* ptr, size_t bytes) {
  Buffer out;
  out.b_ = NS::TransferPtr(dev_.mtl()->newBuffer(ptr, bytes, MTL::ResourceStorageModeShared, nullptr));
  if (!out.b_) fatal("cannot wrap " + std::to_string(bytes) + " bytes for " + category + " without copying");
  own(out, category);
  return out;
}

void Allocator::free(Buffer& b) {
  if (!b) return;
  dev_.remove_resident(b.get());
  recs_.erase(b.get());
  b.b_.reset();
  b.owner_ = nullptr;
}

uint64_t Allocator::allocated(const std::string& category) const {
  uint64_t s = 0;
  for (const auto& [buf, r] : recs_)
    if (r.category == category) s += r.bytes;
  return s;
}

uint64_t Allocator::total() const {
  uint64_t s = 0;
  for (const auto& [buf, r] : recs_) s += r.bytes;
  return s;
}

std::string Allocator::report() const {
  std::map<std::string, uint64_t> by;
  for (const auto& [buf, r] : recs_) by[r.category] += r.bytes;
  std::string out;
  char line[160];
  for (const auto& [cat, bytes] : by) {
    std::snprintf(line, sizeof line, "  %-12s %10.1f MiB\n", cat.c_str(), bytes / 1048576.0);
    out += line;
  }
  return out;
}

}  // namespace rkv
