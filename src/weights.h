// The tensors of a GGUF file as Metal buffers: no-copy views of its mapping,
// so the weights are never duplicated in memory.
#pragma once

#include <cstdint>
#include <vector>

#include "allocator.h"
#include "gguf.h"

namespace rkv {

class WeightBuffers {
 public:
  // Views of at most max_buffer bytes each. They overlap so that every
  // tensor lies wholly inside one of them. The file must outlive this.
  WeightBuffers(Allocator& al, const GgufFile& f, uint64_t max_buffer);

  struct Ref {
    const MTL::Buffer* buf = nullptr;
    size_t off = 0;
  };
  Ref ref(const GgufTensor& t) const;
  size_t count() const { return views_.size(); }

 private:
  struct View {
    Buffer buf;
    uint64_t start, len;
  };
  std::vector<View> views_;
};

}  // namespace rkv
