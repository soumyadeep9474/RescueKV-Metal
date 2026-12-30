#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

#include "error.h"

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
    case GGML_F32: return row_len() * 4;
    case GGML_F16: return row_len() * 2;
    case GGML_Q4_K: return row_len() / 256 * 144;
    case GGML_Q6_K: return row_len() / 256 * 210;
    default: return 0;
  }
}

namespace {

enum : uint32_t {
  V_U8 = 0, V_I8 = 1, V_U16 = 2, V_I16 = 3, V_U32 = 4, V_I32 = 5, V_F32 = 6, V_BOOL = 7,
  V_STR = 8, V_ARR = 9, V_U64 = 10, V_I64 = 11, V_F64 = 12
};

const char* value_type_name(uint32_t ty) {
  static const char* const names[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64", "f64"};
  return ty < std::size(names) ? names[ty] : "unknown";
}

// Bytes of a scalar in the file; 0 for strings, arrays and unknown types.
uint64_t scalar_size(uint32_t ty) {
  switch (ty) {
    case V_U8: case V_I8: case V_BOOL: return 1;
    case V_U16: case V_I16: return 2;
    case V_U32: case V_I32: case V_F32: return 4;
    case V_U64: case V_I64: case V_F64: return 8;
    default: return 0;
  }
}

bool is_integer(uint32_t ty) { return ty <= V_I32 || ty == V_U64 || ty == V_I64; }

// Reads only inside [p, p + n); fails instead of passing the end.
struct Reader {
  const uint8_t* p;
  uint64_t n;
  uint64_t o;
  const std::string& path;
  [[noreturn]] void bad(const std::string& what) const { fatal("GGUF file " + path + ": " + what); }
  void need(uint64_t k) const {
    if (k > n - o) bad("truncated or corrupt at byte " + std::to_string(o));
  }
  void skip(uint64_t k) {
    need(k);
    o += k;
  }
  template <class T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p + o, sizeof(T));
    o += sizeof(T);
    return v;
  }
  std::string str(uint64_t max_len = UINT64_MAX, const char* what = "string") {
    const uint64_t len = get<uint64_t>();
    if (len > max_len) bad(std::string(what) + " of " + std::to_string(len) + " bytes (at most " + std::to_string(max_len) + ")");
    need(len);
    std::string s(reinterpret_cast<const char*>(p + o), len);
    o += len;
    return s;
  }
};

void read_scalar(Reader& r, uint32_t ty, GgufValue& v) {
  auto unsigned_value = [&](uint64_t x) { v.u = x; v.i = static_cast<int64_t>(x); v.f = static_cast<double>(x); };
  auto signed_value = [&](int64_t x) { v.i = x; v.u = static_cast<uint64_t>(x); v.f = static_cast<double>(x); };
  switch (ty) {
    case V_U8: unsigned_value(r.get<uint8_t>()); break;
    case V_I8: signed_value(r.get<int8_t>()); break;
    case V_U16: unsigned_value(r.get<uint16_t>()); break;
    case V_I16: signed_value(r.get<int16_t>()); break;
    case V_U32: unsigned_value(r.get<uint32_t>()); break;
    case V_I32: signed_value(r.get<int32_t>()); break;
    case V_F32: v.f = r.get<float>(); break;
    case V_BOOL:
      unsigned_value(r.get<uint8_t>());
      if (v.u > 1) r.bad("a bool holds " + std::to_string(v.u));
      break;
    case V_STR: v.s = r.str(); break;
    case V_U64: unsigned_value(r.get<uint64_t>()); break;
    case V_I64: signed_value(r.get<int64_t>()); break;
    case V_F64: v.f = r.get<double>(); break;
    default: r.bad("unknown value type " + std::to_string(ty));
  }
}

// a + b and a * b, false when the result does not fit 64 bits.
bool add_ok(uint64_t a, uint64_t b, uint64_t& out) { return !__builtin_add_overflow(a, b, &out); }
bool mul_ok(uint64_t a, uint64_t b, uint64_t& out) { return !__builtin_mul_overflow(a, b, &out); }

// Size of a tensor's data. Every product is checked: a row of ne[0] elements,
// then the number of rows, then both together.
bool tensor_bytes(const GgufTensor& t, uint64_t& bytes) {
  uint64_t row = 0, rows = 1;
  if (t.type == GGML_F32 || t.type == GGML_F16) {
    if (!mul_ok(t.ne[0], t.type == GGML_F32 ? 4 : 2, row)) return false;
  } else if (!mul_ok(t.ne[0] / 256, t.type == GGML_Q4_K ? 144 : 210, row)) {
    return false;
  }
  for (size_t d = 1; d < t.ne.size(); ++d)
    if (!mul_ok(rows, t.ne[d], rows)) return false;
  return mul_ok(row, rows, bytes);
}

bool printable(const std::string& s) {
  for (unsigned char c : s)
    if (c < 0x20 || c > 0x7e) return false;
  return true;
}

}  // namespace

GgufFile::GgufFile(const std::string& path) : path_(path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fatal("cannot open " + path);
  struct stat st {};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    fatal("not a regular file: " + path);
  }
  size_ = static_cast<uint64_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    fatal(path + " is empty");
  }
  const size_t page = static_cast<size_t>(getpagesize());
  map_len_ = (size_ + page - 1) / page * page;
  void* m = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);  // the mapping keeps the file
  if (m == MAP_FAILED) fatal("cannot mmap " + path);
  map_ = static_cast<uint8_t*>(m);
  base_ = map_;
  try {
    parse();
  } catch (...) {
    unmap();  // the destructor does not run
    throw;
  }
}

GgufFile::GgufFile(std::vector<uint8_t> image, const std::string& name) : path_(name), image_(std::move(image)) {
  base_ = image_.data();
  size_ = image_.size();
  parse();
}

GgufFile::~GgufFile() { unmap(); }

void GgufFile::unmap() {
  if (map_) munmap(map_, map_len_);
  map_ = nullptr;
}

void GgufFile::parse() {
  Reader r{base_, size_, 0, path_};
  if (size_ < 4 || r.get<uint32_t>() != 0x46554747u) fatal(path_ + " is not a GGUF file");
  version_ = r.get<uint32_t>();
  if (version_ == 0x02000000u || version_ == 0x03000000u) r.bad("big-endian files are not supported");
  if (version_ < 2 || version_ > 3) r.bad("unsupported version " + std::to_string(version_));
  const uint64_t n_tensors = r.get<uint64_t>();
  const uint64_t n_kv = r.get<uint64_t>();
  if (n_tensors > kMaxTensors) r.bad("claims " + std::to_string(n_tensors) + " tensors");
  if (n_kv > kMaxKeys) r.bad("claims " + std::to_string(n_kv) + " metadata keys");

  for (uint64_t k = 0; k < n_kv; ++k) {
    std::string key = r.str(kMaxKey, "metadata key");
    if (key.empty() || !printable(key)) r.bad("metadata key " + std::to_string(k) + " is empty or not printable ASCII");
    GgufValue v;
    v.type = r.get<uint32_t>();
    if (v.type == V_ARR) {
      v.arr_type = r.get<uint32_t>();
      v.arr_count = r.get<uint64_t>();
      v.arr_offset = r.o;
      const uint64_t size = scalar_size(v.arr_type);
      uint64_t bytes = 0;
      if (size > 0) {
        if (!mul_ok(v.arr_count, size, bytes)) r.bad("array " + key + " is too long");
        r.skip(bytes);
      } else if (v.arr_type == V_STR) {
        if (!mul_ok(v.arr_count, 8, bytes)) r.bad("array " + key + " is too long");
        r.need(bytes);  // each string has at least its 8-byte length
        for (uint64_t j = 0; j < v.arr_count; ++j) r.skip(r.get<uint64_t>());
      } else {
        r.bad("array " + key + " has element type " + value_type_name(v.arr_type) + " (" + std::to_string(v.arr_type) + ")");
      }
    } else {
      read_scalar(r, v.type, v);
    }
    if (!kv_.emplace(key, std::move(v)).second) r.bad("metadata key " + key + " appears twice");
  }

  for (uint64_t k = 0; k < n_tensors; ++k) {
    GgufTensor t;
    t.name = r.str(kMaxName, "tensor name");
    if (t.name.empty() || !printable(t.name)) r.bad("the name of tensor " + std::to_string(k) + " is empty or not printable ASCII");
    const uint32_t nd = r.get<uint32_t>();
    if (nd == 0 || nd > kMaxDims) r.bad("tensor " + t.name + " has " + std::to_string(nd) + " dimensions (1 to 4 expected)");
    for (uint32_t d = 0; d < nd; ++d) {
      t.ne.push_back(r.get<uint64_t>());
      if (t.ne.back() == 0) r.bad("tensor " + t.name + " has a dimension of 0");
    }
    t.type = r.get<uint32_t>();
    t.offset = r.get<uint64_t>();
    if (!index_.emplace(t.name, tensors_.size()).second) r.bad("tensor " + t.name + " appears twice");
    tensors_.push_back(std::move(t));
  }

  uint64_t align = 32;
  if (has("general.alignment")) {
    align = u64("general.alignment");
    if (align == 0 || align % 8 != 0) r.bad("general.alignment is " + std::to_string(align) + " (a multiple of 8 expected)");
  }
  // The data section starts at the next multiple of the alignment.
  uint64_t data_start = 0;
  if (!add_ok(r.o, align - 1, data_start)) r.bad("general.alignment is too large");
  data_start = data_start / align * align;

  for (GgufTensor& t : tensors_) {
    if (t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_Q4_K && t.type != GGML_Q6_K)
      r.bad("tensor " + t.name + " has unsupported type " + ggml_type_name(t.type) + " (" + std::to_string(t.type) +
            "; supported: F32, F16, Q4_K, Q6_K)");
    if ((t.type == GGML_Q4_K || t.type == GGML_Q6_K) && t.ne[0] % 256 != 0)
      r.bad("rows of tensor " + t.name + " are not a multiple of 256");
    if (!tensor_bytes(t, t.nbytes)) r.bad("the size of tensor " + t.name + " does not fit 64 bits");
    if (t.offset % align != 0) r.bad("the offset of tensor " + t.name + " is not a multiple of the alignment");
    uint64_t end = 0;
    if (!add_ok(t.offset, data_start, t.offset) || !add_ok(t.offset, t.nbytes, end) || end > size_)
      r.bad("tensor " + t.name + " extends past the end of the file");
  }
}

const GgufValue& GgufFile::value(const std::string& key) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) fatal("GGUF key " + key + " is missing in " + path_);
  return it->second;
}

namespace {

[[noreturn]] void wrong_type(const std::string& key, const GgufValue& v, const char* wanted) {
  std::string is = value_type_name(v.type);
  if (v.type == V_ARR) is += std::string(" of ") + value_type_name(v.arr_type);
  fatal("GGUF key " + key + " is of type " + is + "; " + wanted + " expected");
}

}  // namespace

std::string GgufFile::str(const std::string& key) const {
  const GgufValue& v = value(key);
  if (v.type != V_STR) wrong_type(key, v, "a string");
  return v.s;
}

uint64_t GgufFile::u64(const std::string& key) const {
  const GgufValue& v = value(key);
  if (!is_integer(v.type)) wrong_type(key, v, "an integer");
  if ((v.type == V_I8 || v.type == V_I16 || v.type == V_I32 || v.type == V_I64) && v.i < 0)
    fatal("GGUF key " + key + " is negative");
  return v.u;
}

uint32_t GgufFile::u32(const std::string& key) const {
  const uint64_t v = u64(key);
  if (v > UINT32_MAX) fatal("GGUF key " + key + " is too large: " + std::to_string(v));
  return static_cast<uint32_t>(v);
}

double GgufFile::f64(const std::string& key) const {
  const GgufValue& v = value(key);
  if (v.type != V_F32 && v.type != V_F64) wrong_type(key, v, "a float");
  return v.f;
}

std::vector<std::string> GgufFile::strs(const std::string& key) const {
  const GgufValue& v = value(key);
  if (v.type != V_ARR || v.arr_type != V_STR) wrong_type(key, v, "an array of strings");
  Reader r{base_, size_, v.arr_offset, path_};
  std::vector<std::string> out;
  out.reserve(v.arr_count);  // parse() walked the array: it is in the file
  for (uint64_t j = 0; j < v.arr_count; ++j) out.push_back(r.str());
  return out;
}

std::vector<int64_t> GgufFile::ints(const std::string& key) const {
  const GgufValue& v = value(key);
  if (v.type != V_ARR || !is_integer(v.arr_type)) wrong_type(key, v, "an array of integers");
  Reader r{base_, size_, v.arr_offset, path_};
  std::vector<int64_t> out;
  out.reserve(v.arr_count);
  for (uint64_t j = 0; j < v.arr_count; ++j) {
    GgufValue e;
    read_scalar(r, v.arr_type, e);
    if (v.arr_type == V_U64 && e.u > uint64_t(INT64_MAX)) fatal("GGUF key " + key + " holds a value beyond 63 bits");
    out.push_back(e.i);
  }
  return out;
}

const GgufTensor* GgufFile::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

const GgufTensor& GgufFile::need(const std::string& name) const {
  const GgufTensor* t = find(name);
  if (!t) fatal("tensor " + name + " is missing in " + path_);
  return *t;
}

}  // namespace rkv
