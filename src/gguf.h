// GGUF v3 reader: mmaps the file read-only and wraps the mapping in no-copy
// Metal buffers. Nothing in the file is ever written.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "allocator.h"

namespace rkv {

enum GgmlType : uint32_t {
  GGML_F32 = 0,
  GGML_F16 = 1,
  GGML_Q4_K = 12,
  GGML_Q6_K = 14,
};

const char* ggml_type_name(uint32_t t);

struct GgufTensor {
  std::string name;
  uint32_t type = 0;
  std::vector<uint64_t> ne;  // ne[0] is the contiguous dimension
  uint64_t offset = 0;       // absolute offset of the data in the file
  uint64_t nbytes = 0;
  uint64_t row_len() const { return ne.empty() ? 0 : ne[0]; }
  uint64_t rows() const;
  uint64_t row_bytes() const;
};

struct GgufValue {
  uint32_t type = 0;  // GGUF value type of the scalar, or 9 for arrays
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  std::string s;
  uint32_t arr_type = 0;
  std::vector<std::string> strs;
  std::vector<int64_t> ints;
  std::vector<double> flts;
};

class GgufFile {
 public:
  explicit GgufFile(const std::string& path);
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  const std::string& path() const { return path_; }
  uint64_t file_size() const { return file_size_; }
  uint32_t version() const { return version_; }

  bool has(const std::string& key) const { return kv_.count(key) != 0; }
  const GgufValue& value(const std::string& key) const;
  std::string str(const std::string& key) const;
  uint64_t u64(const std::string& key) const;
  double f64(const std::string& key) const;
  const std::vector<std::string>& strs(const std::string& key) const;
  const std::vector<int64_t>& ints(const std::string& key) const;
  const std::map<std::string, GgufValue>& kv() const { return kv_; }

  const std::vector<GgufTensor>& tensors() const { return tensors_; }
  const GgufTensor* find(const std::string& name) const;
  const GgufTensor& need(const std::string& name) const;
  const uint8_t* data(const GgufTensor& t) const { return map_ + t.offset; }

  // Wraps the mapping in no-copy buffers of at most max_buffer bytes each.
  // Buffers overlap so that every tensor lies wholly inside one of them.
  void bind(Allocator& al, uint64_t max_buffer);
  struct Ref {
    const MTL::Buffer* buf = nullptr;
    size_t off = 0;
  };
  Ref ref(const GgufTensor& t) const;
  size_t buffer_count() const { return bufs_.size(); }

 private:
  std::string path_;
  int fd_ = -1;
  uint8_t* map_ = nullptr;
  size_t map_len_ = 0;
  uint64_t file_size_ = 0;
  uint32_t version_ = 0;
  std::map<std::string, GgufValue> kv_;
  std::vector<GgufTensor> tensors_;
  std::map<std::string, size_t> index_;
  std::vector<Buffer> bufs_;
  std::vector<uint64_t> buf_start_, buf_len_;
};

}  // namespace rkv
