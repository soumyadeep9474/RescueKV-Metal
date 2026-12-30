#include "weights.h"

#include <unistd.h>

#include <algorithm>

#include "error.h"

namespace rkv {

WeightBuffers::WeightBuffers(Allocator& al, const GgufFile& f, uint64_t max_buffer) {
  if (!f.map()) fatal(f.path() + " is not mapped from a file");
  const uint64_t page = static_cast<uint64_t>(getpagesize()), size = f.map_len();
  max_buffer = max_buffer / page * page;
  if (size <= max_buffer) {
    views_.push_back({al.wrap("weights", f.map(), size), 0, size});
    return;
  }
  // Consecutive views step by max_buffer - biggest tensor (page aligned), so
  // each tensor fits wholly in at least one view.
  uint64_t biggest = 0;
  for (const GgufTensor& t : f.tensors()) biggest = std::max(biggest, t.nbytes);
  const uint64_t overlap = (biggest + page - 1) / page * page + page;
  if (overlap >= max_buffer) fatal("a tensor is larger than the maximum Metal buffer");
  const uint64_t step = max_buffer - overlap;
  for (uint64_t start = 0; start < size; start += step) {
    const uint64_t len = std::min<uint64_t>(max_buffer, size - start);
    views_.push_back({al.wrap("weights", f.map() + start, len), start, len});
    if (start + len >= size) break;
  }
}

WeightBuffers::Ref WeightBuffers::ref(const GgufTensor& t) const {
  for (const View& v : views_)
    if (t.offset >= v.start && t.offset + t.nbytes <= v.start + v.len)
      return {v.buf.get(), static_cast<size_t>(t.offset - v.start)};
  fatal("tensor " + t.name + " is not inside any bound buffer");
}

}  // namespace rkv
