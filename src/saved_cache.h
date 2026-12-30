// A prefix kept in a file: the tokens of a prompt, and a cache filled with
// them. A later run loads it in place of reading those tokens again.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rkv {

class GgufFile;
class KvCache;

// Tells models apart whose K and V would differ: a checksum over the metadata,
// the list of tensors and the first 4 KB of each one's data. Reading all of a
// file would take as long as loading it.
uint64_t model_id(const GgufFile& f);

// `tokens` are those the cache holds, in order.
void save_cache(const std::string& path, const KvCache& cache, const std::vector<int32_t>& tokens, uint64_t model);

// Fills the cache and returns its tokens. Fails, with the cache left empty, if
// the file is damaged, belongs to another model, kind of cache or profile, or
// does not fit.
std::vector<int32_t> load_cache(const std::string& path, KvCache& cache, uint64_t model);

}  // namespace rkv
