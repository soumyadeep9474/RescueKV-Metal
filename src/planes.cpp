#include "planes.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <string>

#include "error.h"

namespace rkv {

uint32_t PlaneShape::needed_by(uint32_t cell) const {
  const uint32_t keys = heads * blocks * base[0], values = heads * blocks * base[1];
  if (cell < keys) return cell / base[0] % blocks;
  if (cell - keys < values) return (cell - keys) / base[1] % blocks;
  return blocks;
}

PlaneBook::PlaneBook(const PlaneShape& p) : p_(p) {
  for (int s = 0; s < 2; ++s)
    if (p.base[s] == 0 || p.most[s] > RKV_PLANES || p.base[s] + p.most[s] > 7)
      fatal(std::to_string(p.most[s]) + " further bits for codes of " + std::to_string(p.base[s]));
  if (p.heads == 0 || p.blocks == 0) fatal("planes for a cache without tokens");
  fade_.resize(size_t(p.blocks) + 1);
  for (uint32_t age = 1; age <= p.blocks; ++age) fade_[age] = static_cast<float>(std::pow(double(age), -p.fade));
}

// Of the planes that width_ allows for blocks [0, n), leaves those that help
// most and fit. Those of a block without an error, whose tokens are all exact,
// help nobody and go first.
void PlaneBook::choose(const float* error, const float* unit, uint32_t n) {
  // The bits of a positive float sort like its value; of equal ones the newer
  // block comes first, and in a block the lower plane.
  const uint32_t H = p_.heads;
  value_.clear();
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t h = 0; h < H; ++h)
      for (uint32_t b = 0; b < n; ++b) {
        const float e = error[at(s, h, b)] * unit[s] * fade_[n - b];
        for (uint32_t j = 0; j < width_[at(s, h, b)]; ++j) {
          const float v = std::max(e * p_.gain[s][j], 0.0f);
          const uint32_t order = ((b * 2 + s) * H + h) * RKV_PLANES + (RKV_PLANES - 1 - j);
          value_.push_back(uint64_t(std::bit_cast<uint32_t>(v)) << 32 | order);
        }
      }
  if (const size_t most = p_.room(n); value_.size() > most) {
    std::nth_element(value_.begin(), value_.begin() + long(most), value_.end(), std::greater<uint64_t>());
    value_.resize(most);
  }
  std::fill(width_.begin(), width_.end(), uint8_t(0));
  for (const uint64_t v : value_) {
    const uint32_t block = uint32_t(v) / RKV_PLANES;
    ++width_[at(block / H % 2, block % H, block / H / 2)];
  }
}

// Gives the homeless planes the free cells that short codes need last. room()
// counts exactly these cells, so there are enough. The first ones are those of
// `moves`.
void PlaneBook::house(uint32_t end, std::vector<CellMove>& moves) {
  size_t placed = 0;
  auto offer = [&](uint32_t cell) {
    if (used_[cell]) return placed < homeless_.size();
    *homeless_[placed] = cell;
    if (placed < moves.size()) moves[placed].to = cell;
    return ++placed < homeless_.size();
  };
  bool more = !homeless_.empty();
  for (uint32_t c = p_.cells(); more && c > p_.cells() - p_.spare; --c) more = offer(c - 1);
  for (uint32_t b = p_.blocks; more && b > end; --b)
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < p_.heads; ++h)
        for (uint32_t i = 0; more && i < p_.base[s]; ++i) more = offer(p_.home(s, h, b - 1) + i);
  if (more) fatal("planes without a cell");
}

std::vector<CellMove> PlaneBook::make_room(uint32_t* cells, float* error, uint32_t first, uint32_t n) {
  const uint32_t H = p_.heads, end = first + n;
  if (n == 0 || end > p_.blocks)
    fatal("blocks " + std::to_string(first) + " to " + std::to_string(end) + " of " + std::to_string(p_.blocks) + " cannot have planes");

  // Errors count relative to the mean of their stream. A block without an
  // error, because all its tokens are exact, says nothing about the others.
  float unit[2];
  std::vector<float> guess(H);
  for (uint32_t s = 0; s < 2; ++s) {
    double all = 0;
    uint32_t count = 0;
    for (uint32_t h = 0; h < H; ++h) {
      double sum = 0;
      uint32_t k = 0;
      for (uint32_t b = 0; b < first; ++b)
        if (const float e = error[at(s, h, b)]; e > 0) sum += e, ++k;
      guess[h] = k > 0 ? float(sum / k) : 0.0f;
      all += sum;
      count += k;
    }
    const float mean = count > 0 ? float(all / count) : 1.0f;
    unit[s] = 1.0f / mean;
    for (uint32_t h = 0; h < H; ++h)
      for (uint32_t b = first; b < end; ++b) error[at(s, h, b)] = guess[h] > 0 ? guess[h] : mean;
  }

  // The planes there are, and all that the new blocks may get.
  width_.assign(size_t(2) * H * p_.blocks, 0);
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t h = 0; h < H; ++h)
      for (uint32_t b = 0; b < end; ++b) {
        const uint32_t* c = cells + p_.entry(s, h, b);
        uint8_t& w = width_[at(s, h, b)];
        while (w < p_.most[s] && (b >= first || c[w] != 0)) ++w;
      }
  choose(error, unit, end);

  // Planes that go, planes that stand in the way, and planes to come.
  used_.assign(p_.cells(), 0);
  homeless_.clear();
  std::vector<CellMove> moves;
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t h = 0; h < H; ++h)
      for (uint32_t b = 0; b < first; ++b) {
        uint32_t* c = cells + p_.entry(s, h, b);
        for (uint32_t j = 0; j < p_.most[s] && c[j] != 0; ++j) {
          if (j >= width_[at(s, h, b)]) {
            c[j] = 0;
          } else if (p_.needed_by(c[j]) < end) {
            moves.push_back({c[j], 0});
            homeless_.push_back(c + j);
          } else {
            used_[c[j]] = 1;
          }
        }
      }
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t h = 0; h < H; ++h)
      for (uint32_t b = first; b < end; ++b)
        for (uint32_t j = 0; j < p_.most[s]; ++j) {
          uint32_t* c = cells + p_.entry(s, h, b) + j;
          *c = 0;
          if (j < width_[at(s, h, b)]) homeless_.push_back(c);
        }
  house(end, moves);
  return moves;
}

void PlaneBook::place(uint32_t* cells, const float* error, uint32_t n, const uint8_t* width) {
  if (n > p_.blocks) fatal(std::to_string(n) + " blocks cannot have planes in " + std::to_string(p_.blocks));
  forget(cells, 0);
  width_.assign(size_t(2) * p_.heads * p_.blocks, 0);
  float unit[2];
  for (uint32_t s = 0; s < 2; ++s) {
    double all = 0;
    uint32_t count = 0;
    for (uint32_t h = 0; h < p_.heads; ++h)
      for (uint32_t b = 0; b < n; ++b) {
        width_[at(s, h, b)] = std::min(width[(size_t(s) * p_.heads + h) * n + b], uint8_t(p_.most[s]));
        if (const float e = error[at(s, h, b)]; e > 0) all += e, ++count;
      }
    unit[s] = count > 0 ? float(count / all) : 1.0f;
  }
  choose(error, unit, n);
  used_.assign(p_.cells(), 0);
  homeless_.clear();
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t h = 0; h < p_.heads; ++h)
      for (uint32_t b = 0; b < n; ++b)
        for (uint32_t j = 0; j < width_[at(s, h, b)]; ++j) homeless_.push_back(cells + p_.entry(s, h, b) + j);
  std::vector<CellMove> none;
  house(n, none);
}

void PlaneBook::forget(uint32_t* cells, uint32_t first) const {
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t h = 0; h < p_.heads; ++h)
      std::fill_n(cells + p_.entry(s, h, 0) + size_t(first) * p_.most[s], size_t(p_.blocks - first) * p_.most[s], 0u);
}

}  // namespace rkv
