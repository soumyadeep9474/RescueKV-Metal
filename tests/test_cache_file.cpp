// Saved cache files: what was written comes back, and a file that was damaged
// anywhere is refused.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "../src/cache_file.h"
#include "runner.h"
#include "scratch.h"
#include "util.h"

using namespace rkv;
using rkv::test::bytes_of;
using rkv::test::error_of;
using rkv::test::Rng;
using rkv::test::Scratch;
using rkv::test::write_bytes;
namespace fs = std::filesystem;

namespace {

const std::vector<size_t> kSections = {4, 0, 1000, 13, 4096};

void read_all(const std::string& path, std::vector<std::string>* out = nullptr) {
  CacheFileReader r(path);
  for (size_t n : kSections) {
    std::string s(n, '\0');
    r.get(s.data(), n);
    if (out) out->push_back(s);
  }
  r.finish();
}

}  // namespace

TEST(cache_file, round_trip_and_damage) {
  Scratch tmp("cache_file");
  Rng rng(3);
  std::vector<std::string> sections;
  size_t total = 0;
  for (size_t n : kSections) {
    std::string s(n, '\0');
    for (char& c : s) c = char(rng.next());
    sections.push_back(s);
    total += n;
  }
  const std::string path = tmp.file("saved"), bad = tmp.file("damaged");
  {
    CacheFileWriter w(path, total);
    for (const std::string& s : sections) w.put(s.data(), s.size());
    CHECK(!fs::exists(path));  // not before it is complete
    w.finish();
  }
  std::vector<std::string> back;
  read_all(path, &back);
  CHECK(back == sections);

  const std::string good = bytes_of(path);
  long accepted = 0, cases = 0;
  const auto refused = [&](const std::string& s) {
    write_bytes(bad, s);
    ++cases;
    accepted += error_of([&] { read_all(bad); }).empty();
  };
  for (int i = 0; i < 2000; ++i) {  // one bit, anywhere
    std::string s = good;
    s[size_t(rng.next() % s.size())] ^= char(1 << (rng.next() % 8));
    refused(s);
  }
  for (int i = 0; i < 500; ++i) {  // a run of other bytes
    std::string s = good;
    const size_t at = size_t(rng.next() % s.size()), n = 1 + size_t(rng.next() % 64);
    for (size_t j = at; j < std::min(s.size(), at + n); ++j) s[j] = char(rng.next());
    if (s != good) refused(s);
  }
  for (size_t n = 0; n < good.size(); n += 1 + n / 16) refused(good.substr(0, n));  // cut
  for (size_t n : {1, 8, 4096}) refused(good + std::string(n, '\0'));               // extended
  for (size_t at = 0; at + 16 <= good.size(); at += 97) {                           // two words exchanged
    std::string s = good;
    for (size_t j = 0; j < 8; ++j) std::swap(s[at + j], s[at + 8 + j]);
    if (s != good) refused(s);
  }
  ctx.metric("damaged files", double(cases));
  ctx.metric("accepted", double(accepted));
  CHECK(accepted == 0);
}

TEST(cache_file, writing_is_all_or_nothing) {
  Scratch tmp("cache_file");
  const std::string path = tmp.file("saved");
  const uint64_t x = 7;
  const auto files = [&] { return std::distance(fs::directory_iterator(tmp.dir), fs::directory_iterator{}); };
  {
    CacheFileWriter w(path, 16);
    w.pod(x);
  }  // never finished
  CHECK(files() == 0);
  CHECK(!error_of([&] {
    CacheFileWriter w(path, 16);
    w.pod(x);
    w.finish();  // a section is missing
  }).empty());
  CHECK(!error_of([&] {
    CacheFileWriter w(path, 4);
    w.pod(x);  // more than announced
  }).empty());
  CHECK(files() == 0);
  for (uint64_t v : {x, x + 1}) {  // the second replaces the first
    CacheFileWriter w(path, 8);
    w.pod(v);
    w.finish();
  }
  {
    CacheFileReader r(path);
    CHECK(r.left() == 8);
    CHECK(r.pod<uint64_t>() == x + 1);
    r.finish();
  }
  CHECK(files() == 1);
  CHECK((fs::status(path).permissions() & fs::perms::all) == (fs::perms::owner_read | fs::perms::owner_write));
  // Another file is neither replaced nor read.
  const std::string note = tmp.file("note");
  write_bytes(note, "something the user wrote, longer than a header and a checksum");
  CHECK(!error_of([&] { CacheFileWriter w(note, 8); }).empty());
  CHECK(!error_of([&] { CacheFileReader r(note); }).empty());
  CHECK(bytes_of(note).starts_with("something"));
  CHECK(!error_of([&] { CacheFileReader r(tmp.dir.string()); }).empty());
  CHECK(!error_of([&] { CacheFileReader r(tmp.file("missing")); }).empty());
  CHECK(!error_of([&] { CacheFileWriter w((tmp.dir / "no" / "such").string(), 8); }).empty());
}
