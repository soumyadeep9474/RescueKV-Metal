#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace rkv {

const char* ggml_type_name(uint32_t t) {
  switch (t) {
    case GGML_F32: return "F32";
    case GGML_F16: return "F16";
    case GGML_Q4_K: return "Q4_K";
    case GGML_Q6_K: return "Q6_K";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 13: return "Q5_K";
    case 30: return "BF16";
    default: return "unknown";
  }
}

uint64_t GgufTensor::rows() const {
  uint64_t r = 1;
  for (size_t i = 1; i < ne.size(); ++i) r *= ne[i];
  return r;
}

uint64_t GgufTensor::row_bytes() const {
  switch (type) {
    case GGML_F32: return ne[0] * 4;
    case GGML_F16: return ne[0] * 2;
    case GGML_Q4_K: return ne[0] / 256 * 144;
    case GGML_Q6_K: return ne[0] / 256 * 210;
    default: return 0;
  }
}

namespace {

struct Reader {
  const uint8_t* p;
  uint64_t n;
  uint64_t o = 0;
  const std::string& path;
  void need(uint64_t k) {
    if (k > n - o) fatal("GGUF file " + path + " is truncated or corrupt");
  }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p + o, sizeof(T));
    o += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t len = get<uint64_t>();
    need(len);
    std::string s(reinterpret_cast<const char*>(p + o), len);
    o += len;
    return s;
  }
};

enum : uint32_t {
  V_U8 = 0, V_I8 = 1, V_U16 = 2, V_I16 = 3, V_U32 = 4, V_I32 = 5, V_F32 = 6, V_BOOL = 7,
  V_STR = 8, V_ARR = 9, V_U64 = 10, V_I64 = 11, V_F64 = 12
};

void read_scalar(Reader& r, uint32_t ty, GgufValue& v) {
  switch (ty) {
    case V_U8: v.u = r.get<uint8_t>(); v.i = static_cast<int64_t>(v.u); v.f = static_cast<double>(v.u); break;
    case V_I8: v.i = r.get<int8_t>(); v.u = static_cast<uint64_t>(v.i); v.f = static_cast<double>(v.i); break;
    case V_U16: v.u = r.get<uint16_t>(); v.i = static_cast<int64_t>(v.u); v.f = static_cast<double>(v.u); break;
    case V_I16: v.i = r.get<int16_t>(); v.u = static_cast<uint64_t>(v.i); v.f = static_cast<double>(v.i); break;
    case V_U32: v.u = r.get<uint32_t>(); v.i = static_cast<int64_t>(v.u); v.f = static_cast<double>(v.u); break;
    case V_I32: v.i = r.get<int32_t>(); v.u = static_cast<uint64_t>(v.i); v.f = static_cast<double>(v.i); break;
    case V_F32: v.f = r.get<float>(); break;
    case V_BOOL: v.u = r.get<uint8_t>(); v.i = static_cast<int64_t>(v.u); break;
    case V_STR: v.s = r.str(); break;
    case V_U64: v.u = r.get<uint64_t>(); v.i = static_cast<int64_t>(v.u); v.f = static_cast<double>(v.u); break;
    case V_I64: v.i = r.get<int64_t>(); v.u = static_cast<uint64_t>(v.i); v.f = static_cast<double>(v.i); break;
    case V_F64: v.f = r.get<double>(); break;
    default: fatal("GGUF: unknown value type " + std::to_string(ty));
  }
}

}  // namespace

GgufFile::GgufFile(const std::string& path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) fatal("cannot open " + path);
  struct stat st {};
  if (fstat(fd_, &st) != 0) fatal("cannot stat " + path);
  file_size_ = static_cast<uint64_t>(st.st_size);
  const size_t page = static_cast<size_t>(getpagesize());
  map_len_ = (file_size_ + page - 1) / page * page;
  void* m = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, fd_, 0);
  if (m == MAP_FAILED) fatal("cannot mmap " + path);
  map_ = static_cast<uint8_t*>(m);

  Reader r{map_, file_size_, 0, path_};
  if (r.get<uint32_t>() != 0x46554747u) fatal(path + " is not a GGUF file");
  version_ = r.get<uint32_t>();
  if (version_ < 2 || version_ > 3) fatal("unsupported GGUF version " + std::to_string(version_));
  const uint64_t n_tensors = r.get<uint64_t>();
  const uint64_t n_kv = r.get<uint64_t>();
  for (uint64_t k = 0; k < n_kv; ++k) {
    std::string key = r.str();
    GgufValue v;
    v.type = r.get<uint32_t>();
    if (v.type == V_ARR) {
      v.arr_type = r.get<uint32_t>();
      const uint64_t cnt = r.get<uint64_t>();
      for (uint64_t j = 0; j < cnt; ++j) {
        GgufValue e;
        read_scalar(r, v.arr_type, e);
        if (v.arr_type == V_STR) v.strs.push_back(std::move(e.s));
        else if (v.arr_type == V_F32 || v.arr_type == V_F64) v.flts.push_back(e.f);
        else v.ints.push_back(e.i);
      }
    } else {
      read_scalar(r, v.type, v);
    }
    kv_.emplace(std::move(key), std::move(v));
  }
  for (uint64_t k = 0; k < n_tensors; ++k) {
    GgufTensor t;
    t.name = r.str();
    const uint32_t nd = r.get<uint32_t>();
    for (uint32_t d = 0; d < nd; ++d) t.ne.push_back(r.get<uint64_t>());
    t.type = r.get<uint32_t>();
    t.offset = r.get<uint64_t>();
    tensors_.push_back(std::move(t));
  }
  const uint64_t align = has("general.alignment") ? u64("general.alignment") : 32;
  const uint64_t data_start = (r.o + align - 1) / align * align;
  for (size_t k = 0; k < tensors_.size(); ++k) {
    GgufTensor& t = tensors_[k];
    if (t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_Q4_K && t.type != GGML_Q6_K)
      fatal("tensor " + t.name + " has unsupported type " + ggml_type_name(t.type) +
            " (supported: F32, F16, Q4_K, Q6_K)");
    if ((t.type == GGML_Q4_K || t.type == GGML_Q6_K) && t.ne[0] % 256 != 0)
      fatal("tensor " + t.name + " rows are not a multiple of 256");
    t.offset += data_start;
    t.nbytes = t.row_bytes() * t.rows();
    if (t.offset + t.nbytes > file_size_) fatal("tensor " + t.name + " extends past the end of the file");
    index_[t.name] = k;
  }
}

GgufFile::~GgufFile() {
  bufs_.clear();
  if (map_) munmap(map_, map_len_);
  if (fd_ >= 0) ::close(fd_);
}

const GgufValue& GgufFile::value(const std::string& key) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) fatal("GGUF key " + key + " is missing in " + path_);
  return it->second;
}

std::string GgufFile::str(const std::string& key) const { return value(key).s; }
uint64_t GgufFile::u64(const std::string& key) const { return value(key).u; }
double GgufFile::f64(const std::string& key) const { return value(key).f; }
const std::vector<std::string>& GgufFile::strs(const std::string& key) const { return value(key).strs; }
const std::vector<int64_t>& GgufFile::ints(const std::string& key) const { return value(key).ints; }

const GgufTensor* GgufFile::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

const GgufTensor& GgufFile::need(const std::string& name) const {
  const GgufTensor* t = find(name);
  if (!t) fatal("tensor " + name + " is missing in " + path_);
  return *t;
}

void GgufFile::bind(Allocator& al, uint64_t max_buffer) {
  const uint64_t page = static_cast<uint64_t>(getpagesize());
  max_buffer = max_buffer / page * page;
  uint64_t biggest = 0;
  for (const GgufTensor& t : tensors_) biggest = std::max(biggest, t.nbytes);
  if (map_len_ <= max_buffer) {
    bufs_.push_back(al.wrap("weights", map_, map_len_));
    buf_start_.push_back(0);
    buf_len_.push_back(map_len_);
    return;
  }
  // Consecutive views step by max_buffer - biggest tensor (page aligned), so
  // each tensor fits wholly in at least one view.
  const uint64_t overlap = (biggest + page - 1) / page * page + page;
  if (overlap >= max_buffer) fatal("a tensor is larger than the maximum Metal buffer");
  const uint64_t step = max_buffer - overlap;
  for (uint64_t start = 0; start < map_len_; start += step) {
    const uint64_t len = std::min<uint64_t>(max_buffer, map_len_ - start);
    bufs_.push_back(al.wrap("weights", map_ + start, len));
    buf_start_.push_back(start);
    buf_len_.push_back(len);
    if (start + len >= map_len_) break;
  }
}

GgufFile::Ref GgufFile::ref(const GgufTensor& t) const {
  for (size_t k = 0; k < bufs_.size(); ++k)
    if (t.offset >= buf_start_[k] && t.offset + t.nbytes <= buf_start_[k] + buf_len_[k])
      return {bufs_[k].get(), static_cast<size_t>(t.offset - buf_start_[k])};
  fatal("tensor " + t.name + " is not inside any bound buffer");
}

}  // namespace rkv
