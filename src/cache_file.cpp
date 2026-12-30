#include "cache_file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "error.h"

namespace rkv {

namespace {

struct Head {
  char magic[8];
  uint32_t version, reserved;
  uint64_t bytes;  // of all sections
};
constexpr char kMagic[8] = {'R', 'K', 'V', 'c', 'a', 'c', 'h', 'e'};
constexpr uint32_t kVersion = 1;
constexpr uint64_t kAround = sizeof(Head) + sizeof(uint64_t);  // header and checksum

[[noreturn]] void failed(const std::string& what, const std::string& path) {
  fatal("cannot " + what + " " + path + ": " + std::strerror(errno));
}

}  // namespace

void Checksum::add(const void* data, size_t n) {
  const auto* p = static_cast<const unsigned char*>(data);
  uint64_t w;
  size_t at = 0;
  for (; at + sizeof w <= n; at += sizeof w) {
    std::memcpy(&w, p + at, sizeof w);
    word(w);
  }
  if (at < n) {
    w = 0;
    std::memcpy(&w, p + at, n - at);
    word(w);
  }
  word(n);
}

void check_replaceable(const std::string& path) {
  if (std::FILE* old = std::fopen(path.c_str(), "rb")) {
    char magic[8] = {};
    const bool ours = std::fread(magic, 1, sizeof magic, old) == sizeof magic && std::memcmp(magic, kMagic, sizeof magic) == 0;
    std::fclose(old);
    if (!ours) fatal(path + " exists and is not a saved cache; it is not replaced");
  } else if (errno != ENOENT) {
    failed("open", path);
  }
}

CacheFileWriter::CacheFileWriter(const std::string& path, uint64_t bytes)
    : path_(path), part_(path + ".part" + std::to_string(getpid())), left_(bytes) {
  check_replaceable(path);
  const int fd = open(part_.c_str(), O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR);
  if (fd < 0) failed("create", part_);
  f_ = fdopen(fd, "wb");
  if (!f_) {
    close(fd);
    failed("create", part_);
  }
  Head h{};
  std::memcpy(h.magic, kMagic, sizeof h.magic);
  h.version = kVersion;
  h.bytes = bytes;
  try {
    write(&h, sizeof h);
  } catch (...) {
    drop();  // no destructor runs for an object that was never complete
    throw;
  }
  sum_.add(&h, sizeof h);
}

CacheFileWriter::~CacheFileWriter() { drop(); }

void CacheFileWriter::drop() {
  if (!f_) return;
  std::fclose(f_);
  f_ = nullptr;
  std::remove(part_.c_str());
}

void CacheFileWriter::write(const void* data, size_t n) {
  if (std::fwrite(data, 1, n, f_) != n) failed("write", part_);
}

void CacheFileWriter::put(const void* data, size_t n) {
  if (n > left_) fatal("more sections than announced for " + path_);
  left_ -= n;
  write(data, n);
  sum_.add(data, n);
}

void CacheFileWriter::finish() {
  if (left_ != 0) fatal("fewer sections than announced for " + path_);
  const uint64_t sum = sum_.value();
  write(&sum, sizeof sum);
  if (std::fflush(f_) != 0 || fsync(fileno(f_)) != 0) failed("write", part_);
  std::FILE* f = f_;
  f_ = nullptr;
  if (std::fclose(f) != 0 || std::rename(part_.c_str(), path_.c_str()) != 0) {
    const int e = errno;
    std::remove(part_.c_str());
    errno = e;
    failed("write", path_);
  }
}

CacheFileReader::CacheFileReader(const std::string& path) : path_(path) {
  f_ = std::fopen(path.c_str(), "rb");
  if (!f_) failed("open", path);
  try {
    struct stat st{};
    if (fstat(fileno(f_), &st) != 0) failed("read", path);
    if (!S_ISREG(st.st_mode)) fatal(path + " is not a file");
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    Head h{};
    if (size < kAround) fatal(path + " is not a saved cache");
    read(&h, sizeof h);
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) fatal(path + " is not a saved cache");
    if (h.version != kVersion)
      fatal(path + " has format " + std::to_string(h.version) + "; this program reads format " + std::to_string(kVersion));
    if (h.bytes != size - kAround) fatal(path + " is damaged: it has " + std::to_string(size) + " bytes, its header names " + std::to_string(h.bytes) + " and " + std::to_string(kAround));
    left_ = h.bytes;
    sum_.add(&h, sizeof h);
  } catch (...) {
    std::fclose(f_);
    throw;
  }
}

CacheFileReader::~CacheFileReader() { std::fclose(f_); }

void CacheFileReader::read(void* data, size_t n) {
  if (std::fread(data, 1, n, f_) == n) return;
  if (std::ferror(f_)) failed("read", path_);
  fatal(path_ + " is damaged: it ends too early");
}

void CacheFileReader::get(void* data, size_t n) {
  if (n > left_) fatal(path_ + " is damaged: a section is missing");
  left_ -= n;
  read(data, n);
  sum_.add(data, n);
}

void CacheFileReader::finish() {
  if (left_ != 0) fatal(path_ + " is damaged: " + std::to_string(left_) + " bytes too many");
  uint64_t sum = 0;
  read(&sum, sizeof sum);
  if (sum != sum_.value()) fatal(path_ + " is damaged: its checksum does not match");
}

}  // namespace rkv
