// Extra bits for a cache that is not full yet.
//
// Every bit added to a uniform code halves its cells, so the first bits of a
// long code are the short code (ref::Nested). The cache keeps the short codes
// at fixed places. The places of tokens that have not come yet are free, and
// hold further bits of the tokens that have: a plane is one more bit for all
// elements of a block of 32 tokens, in one KV head and stream, and fills a
// cell of 512 bytes. When new tokens need their places, the planes that help
// least go. What is left is exactly the shorter code, as if it had been
// written that way: nothing is quantized twice.
//
// All choices are made here, on the CPU, between two command buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "common.h"

namespace rkv {

// The codes of a layer are an array of cells: the short codes of the Keys,
// head after head, then those of the Values, then spare cells.
struct PlaneShape {
  uint32_t heads = 0;
  uint32_t blocks = 0;        // per head
  uint32_t base[2] = {0, 0};  // bits of the short codes of Keys and Values
  uint32_t most[2] = {0, 0};  // further bits a block can have, up to RKV_PLANES
  uint32_t spare = 0;         // cells for planes only
  // What plane j of a block saves, per unit of the block's error. Falls with j.
  float gain[2][RKV_PLANES] = {};
  // An error counts age^-fade as much, the age being the blocks from it to the
  // newest one: attention mostly goes to what is new.
  double fade = 0;

  uint32_t cells() const { return heads * blocks * (base[0] + base[1]) + spare; }
  // The first cell of the short code of a block.
  uint32_t home(uint32_t s, uint32_t h, uint32_t b) const {
    return (s == 0 ? 0 : heads * blocks * base[0]) + (h * blocks + b) * base[s];
  }
  // The block whose short code goes to a cell; `blocks` for the spare ones.
  uint32_t needed_by(uint32_t cell) const;
  // The table that says where the planes are: [heads][blocks][most[0]] cells
  // for the Keys, then [heads][blocks][most[1]] for the Values. 0: no plane.
  size_t entry(uint32_t s, uint32_t h, uint32_t b) const {
    return (s == 0 ? 0 : size_t(heads) * blocks * most[0]) + (size_t(h) * blocks + b) * most[s];
  }
  size_t entries() const { return size_t(heads) * blocks * (most[0] + most[1]); }
  // Planes that fit once every head has n blocks.
  uint32_t room(uint32_t n) const { return heads * (blocks - n) * (base[0] + base[1]) + spare; }
};

struct CellMove {
  uint32_t from, to;
};

constexpr size_t kCellBytes = RKV_BLOCK * RKV_D / 8;

// Decides which planes a layer has, and where. The state is in the caller's
// tables, which the kernels use too: the cells of the planes (above), and the
// error of every block, [2][heads][blocks], the summed squared error of its
// short codes.
class PlaneBook {
 public:
  explicit PlaneBook(const PlaneShape& p);

  // Makes room for blocks [first, first + n), the next ones of every head, and
  // gives them planes. Their errors are not known yet: they count as average
  // blocks of their head, and `error` says so until the caller fills it in.
  // Returns the planes to copy before the blocks are written.
  std::vector<CellMove> make_room(uint32_t* cells, float* error, uint32_t first, uint32_t n);
  // For blocks [0, n) that come from another cache, where they had `width`
  // planes each, [2][heads][n]. All get a cell if there is room, else those
  // that help most.
  void place(uint32_t* cells, const float* error, uint32_t n, const uint8_t* width);
  // Blocks from `first` on are gone.
  void forget(uint32_t* cells, uint32_t first) const;
  const PlaneShape& shape() const { return p_; }

 private:
  size_t at(uint32_t s, uint32_t h, uint32_t b) const { return (size_t(s) * p_.heads + h) * p_.blocks + b; }
  void choose(const float* error, const float* unit, uint32_t n);
  void house(uint32_t end, std::vector<CellMove>& moves);
  PlaneShape p_;
  std::vector<uint64_t> value_;  // of all planes, with the block and the plane
  std::vector<uint8_t> width_;   // planes per block
  std::vector<uint8_t> used_;    // per cell
  std::vector<float> fade_;      // per age
  std::vector<uint32_t*> homeless_;  // entries of planes that need a cell
};

}  // namespace rkv
