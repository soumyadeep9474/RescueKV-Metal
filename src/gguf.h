// GGUF v2/v3 reader. The file is mapped read-only and checked completely
// before anything uses it: every count, length, type, dimension and offset
// comes from the file and is treated as hostile. Nothing in the file is ever
// written, and nothing here needs Metal (weights.h wraps the mapping in
// buffers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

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
  std::vector<uint64_t> ne;  // 1 to 4 dimensions, none zero; ne[0] is the contiguous one
  uint64_t offset = 0;       // absolute offset of the data in the file
  uint64_t nbytes = 0;       // offset + nbytes <= file size
  uint64_t row_len() const { return ne.empty() ? 0 : ne[0]; }
  uint64_t rows() const;     // product of the other dimensions
  uint64_t row_bytes() const;
};

struct GgufValue {
  uint32_t type = 0;  // GGUF value type of the scalar, or 9 for arrays
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  std::string s;
  // Arrays stay in the file; strs() and ints() decode them on request.
  uint32_t arr_type = 0;
  uint64_t arr_count = 0;
  uint64_t arr_offset = 0;
};

class GgufFile {
 public:
  // What the GGUF specification allows, and sanity limits on the two counts.
  static constexpr uint64_t kMaxKey = 65535, kMaxName = 64, kMaxDims = 4;
  static constexpr uint64_t kMaxKeys = 65536, kMaxTensors = 65536;

  explicit GgufFile(const std::string& path);
  GgufFile(std::vector<uint8_t> image, const std::string& name);  // a file held in memory (tests)
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  const std::string& path() const { return path_; }
  uint64_t file_size() const { return size_; }
  uint32_t version() const { return version_; }

  // Metadata. A getter fails when the key is missing or holds another type.
  bool has(const std::string& key) const { return kv_.count(key) != 0; }
  const GgufValue& value(const std::string& key) const;
  std::string str(const std::string& key) const;
  uint64_t u64(const std::string& key) const;  // any integer type, not negative
  uint32_t u32(const std::string& key) const;  // the same, and it fits 32 bits
  double f64(const std::string& key) const;    // F32 or F64
  std::vector<std::string> strs(const std::string& key) const;
  std::vector<int64_t> ints(const std::string& key) const;  // an array of any integer type
  const std::map<std::string, GgufValue>& kv() const { return kv_; }

  const std::vector<GgufTensor>& tensors() const { return tensors_; }
  const GgufTensor* find(const std::string& name) const;
  const GgufTensor& need(const std::string& name) const;
  const uint8_t* data(const GgufTensor& t) const { return base_ + t.offset; }

  // The mapping, a whole number of pages; null for an image in memory.
  uint8_t* map() const { return map_; }
  size_t map_len() const { return map_len_; }

 private:
  void parse();
  void unmap();

  std::string path_;
  std::vector<uint8_t> image_;
  const uint8_t* base_ = nullptr;
  uint64_t size_ = 0;
  uint8_t* map_ = nullptr;
  size_t map_len_ = 0;
  uint32_t version_ = 0;
  std::map<std::string, GgufValue> kv_;
  std::vector<GgufTensor> tensors_;
  std::map<std::string, size_t> index_;
};

}  // namespace rkv
