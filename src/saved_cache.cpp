#include "saved_cache.h"

#include <algorithm>

#include "cache_file.h"
#include "error.h"
#include "gguf.h"
#include "kv_cache.h"

namespace rkv {

namespace {

// Counts what a cache would write.
struct Size final : ByteSink {
  uint64_t n = 0;
  void put(const void*, size_t k) override { n += k; }
};

struct Head {
  uint64_t model;
  uint64_t tokens;
};

}  // namespace

uint64_t model_id(const GgufFile& f) {
  Checksum sum;
  auto text = [&](const std::string& s) { sum.add(s.data(), s.size()); };
  auto number = [&](uint64_t x) { sum.add(&x, sizeof x); };
  number(f.file_size());
  for (const auto& [key, v] : f.kv()) {
    text(key);
    text(v.s);
    number(v.type);
    number(v.u);
    sum.add(&v.f, sizeof v.f);
    number(v.arr_type);
    number(v.arr_count);
  }
  for (const GgufTensor& t : f.tensors()) {
    text(t.name);
    number(t.type);
    for (uint64_t n : t.ne) number(n);
    sum.add(f.data(t), size_t(std::min<uint64_t>(t.nbytes, 4096)));
  }
  return sum.value();
}

void save_cache(const std::string& path, const KvCache& cache, const std::vector<int32_t>& tokens, uint64_t model) {
  if (tokens.size() != cache.length()) fatal("the tokens to save are not those of the cache");
  Size size;
  cache.write(size);
  const size_t ids = tokens.size() * sizeof(int32_t);
  CacheFileWriter w(path, sizeof(Head) + ids + size.n);
  w.pod(Head{model, tokens.size()});
  w.put(tokens.data(), ids);
  cache.write(w);
  w.finish();
}

std::vector<int32_t> load_cache(const std::string& path, KvCache& cache, uint64_t model) {
  cache.reset();  // whatever happens next
  CacheFileReader r(path);
  const Head h = r.pod<Head>();
  if (h.model != model) fatal(path + " was made with another model");
  if (h.tokens > cache.capacity())
    fatal(path + " holds " + std::to_string(h.tokens) + " tokens; the context has room for " + std::to_string(cache.capacity()) + " (see --ctx)");
  std::vector<int32_t> tokens(h.tokens);
  r.get(tokens.data(), tokens.size() * sizeof(int32_t));
  try {
    cache.read(r);
    r.finish();
    if (cache.length() != tokens.size()) fatal(path + " is damaged: its lengths");
  } catch (...) {
    cache.reset();
    throw;
  }
  return tokens;
}

}  // namespace rkv
