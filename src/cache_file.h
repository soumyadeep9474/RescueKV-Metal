// Files that hold a saved cache: a header, sections of bytes, a checksum over
// everything. A file is written under another name and gets its own when it is
// complete, so an interrupted run leaves no half file. Only its owner may read
// it. A file that was cut, extended or changed anywhere is refused.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

namespace rkv {

// A running checksum of 64 bits. Every step is reversible for a given word and
// for a given state, so two inputs that differ in a single word of 8 bytes
// never have the same sum. It finds damage, not forgery: the reader of a file
// must still check what the bytes mean.
class Checksum {
 public:
  void add(const void* data, size_t n);  // n counts too: "ab", "c" is not "a", "bc"
  uint64_t value() const { return h_; }

 private:
  void word(uint64_t w) {
    h_ = (h_ ^ w) * 0x9e3779b97f4a7c15ull;
    h_ ^= h_ >> 32;
  }
  uint64_t h_ = 0x243f6a8885a308d3ull;
};

// Where a cache writes its content, one section after the other, and where it
// reads it from: a file, or the memory of a test.
class ByteSink {
 public:
  virtual ~ByteSink() = default;
  virtual void put(const void* data, size_t n) = 0;
  template <class T>
  void pod(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    put(&v, sizeof v);
  }
};
class ByteSource {
 public:
  virtual ~ByteSource() = default;
  // The next section, of the size it was written with.
  virtual void get(void* data, size_t n) = 0;
  template <class T>
  T pod() {
    static_assert(std::is_trivially_copyable_v<T>);
    T v;
    get(&v, sizeof v);
    return v;
  }
};

// Fails if `path` exists and is not a cache file, which nothing here replaces.
void check_replaceable(const std::string& path);

class CacheFileWriter final : public ByteSink {
 public:
  // bytes: the size of all sections together. Calls check_replaceable.
  CacheFileWriter(const std::string& path, uint64_t bytes);
  ~CacheFileWriter() override;  // removes the file if finish() was not reached
  CacheFileWriter(const CacheFileWriter&) = delete;
  CacheFileWriter& operator=(const CacheFileWriter&) = delete;
  void put(const void* data, size_t n) override;
  void finish();

 private:
  void write(const void* data, size_t n);
  void drop();
  std::string path_, part_;
  std::FILE* f_ = nullptr;
  uint64_t left_;
  Checksum sum_;
};

class CacheFileReader final : public ByteSource {
 public:
  // Fails unless `path` is a cache file of this version with the size its
  // header names.
  explicit CacheFileReader(const std::string& path);
  ~CacheFileReader() override;
  CacheFileReader(const CacheFileReader&) = delete;
  CacheFileReader& operator=(const CacheFileReader&) = delete;
  uint64_t left() const { return left_; }  // bytes of sections not read yet
  // Until finish() returns, the bytes may be wrong: allocate nothing by them.
  void get(void* data, size_t n) override;
  // Fails if sections are left, or if the checksum does not match what was read.
  void finish();

 private:
  void read(void* data, size_t n);
  std::string path_;
  std::FILE* f_ = nullptr;
  uint64_t left_ = 0;
  Checksum sum_;
};

}  // namespace rkv
