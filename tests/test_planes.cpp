// The extra bits of a cache that is not full: which planes there are, and
// that no two things ever share a cell.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

#include "../src/planes.h"
#include "runner.h"
#include "util.h"

using namespace rkv;
using rkv::test::error_of;
using rkv::test::Rng;

namespace {

// What a cell holds: part of a short code, or a plane.
uint64_t name(uint32_t kind, uint32_t s, uint32_t h, uint32_t b, uint32_t i) {
  return 1 + (((uint64_t(kind) * 2 + s) * 64 + h) * 65536 + b) * 16 + i;
}

struct Model {
  PlaneBook book;
  std::vector<uint32_t> cells;
  std::vector<float> error;
  std::vector<uint64_t> memory;
  uint32_t sealed = 0;
  uint64_t moves = 0;

  explicit Model(const PlaneShape& p)
      : book(p), cells(p.entries()), error(size_t(2) * p.heads * p.blocks), memory(p.cells()) {}
  size_t at(uint32_t s, uint32_t h, uint32_t b) const { return (size_t(s) * book.shape().heads + h) * book.shape().blocks + b; }
  uint32_t planes() const { return uint32_t(std::count_if(cells.begin(), cells.end(), [](uint32_t c) { return c != 0; })); }
  uint32_t cell(uint32_t s, uint32_t h, uint32_t b, uint32_t j) const { return cells[book.shape().entry(s, h, b) + j]; }

  // What every plane is worth in the choice before n blocks are sealed, by
  // block and plane, and what the best choice is worth.
  struct Worth {
    std::vector<double> plane;
    double best;
  };
  Worth worth(uint32_t n) const {
    const PlaneShape& p = book.shape();
    double unit[2];
    std::vector<double> e(error.begin(), error.end());
    for (uint32_t s = 0; s < 2; ++s) {
      double all = 0, count = 0;
      for (uint32_t h = 0; h < p.heads; ++h)
        for (uint32_t b = 0; b < sealed; ++b) all += error[at(s, h, b)], count += error[at(s, h, b)] > 0;
      unit[s] = count > 0 ? all / count : 1;
      for (uint32_t h = 0; h < p.heads; ++h) {
        double sum = 0, k = 0;
        for (uint32_t b = 0; b < sealed; ++b) sum += error[at(s, h, b)], k += error[at(s, h, b)] > 0;
        for (uint32_t b = sealed; b < sealed + n; ++b) e[at(s, h, b)] = k > 0 ? sum / k : unit[s];
      }
    }
    Worth w{std::vector<double>(e.size() * RKV_PLANES), 0};
    std::vector<double> all;
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < p.heads; ++h)
        for (uint32_t b = 0; b < sealed + n; ++b)
          for (uint32_t j = 0; j < p.most[s] && (b >= sealed || cell(s, h, b, j) != 0); ++j) {
            all.push_back(e[at(s, h, b)] / unit[s] * p.gain[s][j] * std::pow(sealed + n - b, -p.fade));
            w.plane[at(s, h, b) * RKV_PLANES + j] = all.back();
          }
    std::sort(all.begin(), all.end(), std::greater<double>());
    for (size_t i = 0; i < std::min<size_t>(all.size(), p.room(sealed + n)); ++i) w.best += all[i];
    return w;
  }

  // Seals n blocks; returns the number of cells that hold something else.
  uint32_t seal(uint32_t n, Rng& rng) {
    const PlaneShape& p = book.shape();
    for (const CellMove& m : book.make_room(cells.data(), error.data(), sealed, n)) {
      memory[m.to] = memory[m.from];
      ++moves;
    }
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < p.heads; ++h)
        for (uint32_t b = sealed; b < sealed + n; ++b) {
          for (uint32_t i = 0; i < p.base[s]; ++i) memory[p.home(s, h, b) + i] = name(0, s, h, b, i);
          for (uint32_t j = 0; j < p.most[s]; ++j)
            if (const uint32_t c = cell(s, h, b, j); c != 0) memory[c] = name(1, s, h, b, j);
          error[at(s, h, b)] = b == 0 ? 0.0f : float((s == 0 ? 3.0 : 40.0) * std::exp(0.6 * rng.gauss()));
        }
    sealed += n;
    return broken();
  }

  void cut(uint32_t blocks) {
    book.forget(cells.data(), blocks);
    sealed = blocks;
  }

  // Planes per block, [2][heads][sealed].
  std::vector<uint8_t> widths() const {
    std::vector<uint8_t> w;
    const PlaneShape& p = book.shape();
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < p.heads; ++h)
        for (uint32_t b = 0; b < sealed; ++b) {
          w.push_back(0);
          for (uint32_t j = 0; j < p.most[s]; ++j) w.back() += cell(s, h, b, j) != 0;
        }
    return w;
  }

  // Cells that do not hold what the tables say.
  uint32_t broken() const {
    const PlaneShape& p = book.shape();
    uint32_t bad = 0;
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t h = 0; h < p.heads; ++h)
        for (uint32_t b = 0; b < p.blocks; ++b) {
          for (uint32_t i = 0; b < sealed && i < p.base[s]; ++i) bad += memory[p.home(s, h, b) + i] != name(0, s, h, b, i);
          for (uint32_t j = 0; j < p.most[s]; ++j) {
            const uint32_t c = cell(s, h, b, j);
            if (c != 0) bad += b >= sealed || memory[c] != name(1, s, h, b, j) || (j > 0 && cell(s, h, b, j - 1) == 0);
          }
        }
    return bad;
  }
};

PlaneShape shape(uint32_t heads, uint32_t blocks, uint32_t kb, uint32_t vb, uint32_t mk, uint32_t mv, uint32_t spare) {
  PlaneShape p;
  p.heads = heads;
  p.blocks = blocks;
  p.base[0] = kb;
  p.base[1] = vb;
  p.most[0] = mk;
  p.most[1] = mv;
  p.spare = spare;
  for (int j = 0; j < RKV_PLANES; ++j) {
    p.gain[0][j] = float(std::pow(0.3, j));
    p.gain[1][j] = float(0.2 * std::pow(0.3, j));
  }
  return p;
}

}  // namespace

TEST(planes, no_cell_is_used_twice) {
  Rng rng(111);
  uint64_t steps = 0, moves = 0, wrong = 0;
  double worst = 0;
  for (int round = 0; round < 60; ++round) {
    const uint32_t heads = 1 + rng.u32() % 8, blocks = 2 + rng.u32() % 90, kb = 2 + rng.u32() % 3, vb = 2 + rng.u32() % 3;
    const uint32_t mk = rng.u32() % (std::min(4u, 7 - kb) + 1), mv = rng.u32() % (std::min(4u, 7 - vb) + 1);
    PlaneShape form = shape(heads, blocks, kb, vb, mk, mv, rng.u32() % 3 == 0 ? rng.u32() % (heads * blocks) : 0);
    form.fade = rng.u32() % 4 * 0.5;
    Model m(form);
    for (int i = 0; i < 80; ++i) {
      if (m.sealed == blocks || (m.sealed > 0 && rng.u32() % 6 == 0)) {
        m.cut(rng.u32() % (m.sealed + 1));
        wrong += m.broken();
        continue;
      }
      const uint32_t n = std::min(blocks - m.sealed, rng.u32() % 3 == 0 ? 1 + rng.u32() % 16 : 1);
      const Model::Worth w = m.worth(n);
      wrong += m.seal(n, rng);
      const PlaneShape& p = m.book.shape();
      double have = 0;
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < heads; ++h)
          for (uint32_t b = 0; b < blocks; ++b)
            for (uint32_t j = 0; j < p.most[s]; ++j) have += m.cell(s, h, b, j) != 0 ? w.plane[m.at(s, h, b) * RKV_PLANES + j] : 0.0;
      if (w.best > 0) worst = std::max(worst, 1 - have / w.best);
      ++steps;
    }
    moves += m.moves;
  }
  ctx.metric("seals", double(steps));
  ctx.metric("planes moved", double(moves));
  ctx.metric("cells that hold something else", double(wrong));
  ctx.metric("largest share of the best choice's worth that is missing", worst);
  CHECK(wrong == 0);
  CHECK(worst < 1e-5);  // the book adds up in FP32
}

TEST(planes, move_to_another_cache) {
  // To one of the same size all planes go along, to a smaller one those that
  // fit; and the places are as good as those that make_room() finds.
  Rng rng(113);
  uint64_t moved = 0, lost = 0, wrong = 0;
  for (int round = 0; round < 40; ++round) {
    const uint32_t blocks = 24 + rng.u32() % 40, most = 1 + rng.u32() % 4;
    Model a(shape(4, blocks, 3, 3, most, most, 40));
    while (a.sealed < 20) wrong += a.seal(1 + rng.u32() % 3, rng);
    const std::vector<uint8_t> w = a.widths();
    for (const uint32_t other : {blocks, blocks + 9, 24u}) {
      Model b(shape(4, other, 3, 3, most, most, 40));
      b.sealed = a.sealed;
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < 4; ++h)
          for (uint32_t k = 0; k < a.sealed; ++k) b.error[b.at(s, h, k)] = a.error[a.at(s, h, k)];
      b.book.place(b.cells.data(), b.error.data(), b.sealed, w.data());
      const std::vector<uint8_t> now = b.widths();
      const uint32_t room = b.book.shape().room(b.sealed), had = a.planes(), have = b.planes();
      moved += have;
      lost += had - have;
      wrong += have != std::min(had, room);
      for (size_t i = 0; i < w.size(); ++i) wrong += now[i] > w[i];
      const PlaneShape& p = b.book.shape();
      std::vector<uint8_t> used(p.cells());
      for (const uint32_t c : b.cells)
        if (c != 0) wrong += used[c]++ != 0 || p.needed_by(c) < b.sealed;
      for (uint32_t s = 0; s < 2; ++s)
        for (uint32_t h = 0; h < 4; ++h)
          for (uint32_t k = 0; k < b.sealed; ++k) {
            for (uint32_t i = 0; i < p.base[s]; ++i) b.memory[p.home(s, h, k) + i] = name(0, s, h, k, i);
            for (uint32_t j = 0; j < most; ++j)
              if (const uint32_t c = b.cell(s, h, k, j); c != 0) b.memory[c] = name(1, s, h, k, j);
          }
      while (b.sealed < other) wrong += b.seal(1, rng);
    }
  }
  ctx.metric("planes moved", double(moved));
  ctx.metric("planes without room", double(lost));
  ctx.metric("wrong", double(wrong));
  CHECK(wrong == 0 && moved > 0 && lost > 0);
}

TEST(planes, a_full_cache_keeps_the_spare_cells) {
  Rng rng(112);
  Model m(shape(8, 128, 4, 2, 2, 2, 700));
  uint32_t before = 0;
  bool falls = true;
  for (uint32_t b = 0; b < 128; ++b) {
    CHECK(m.seal(1, rng) == 0);
    const uint32_t now = m.planes();
    CHECK(now <= m.book.shape().room(m.sealed));
    if (b >= 100) falls = falls && now <= before;
    before = now;
  }
  CHECK(falls && m.planes() == 700);
  // The planes go to the largest errors: the mean error of Key blocks with a plane is above that of blocks without.
  double with = 0, without = 0, n = 0, k = 0;
  for (uint32_t h = 0; h < 8; ++h)
    for (uint32_t b = 1; b < 128; ++b) {
      const bool has = m.cell(0, h, b, 0) != 0;
      (has ? with : without) += m.error[m.at(0, h, b)];
      (has ? n : k) += 1;
    }
  ctx.metric("mean error with a plane / without", with / n / (without / k));
  CHECK(with / n > without / k);
}

TEST(planes, bad_shapes_are_refused) {
  CHECK(!error_of([] { PlaneBook b(shape(0, 16, 4, 2, 2, 2, 0)); }).empty());
  CHECK(!error_of([] { PlaneBook b(shape(8, 16, 4, 2, RKV_PLANES + 1, 2, 0)); }).empty());
  PlaneBook b(shape(2, 16, 4, 2, 2, 2, 0));
  std::vector<uint32_t> cells(b.shape().entries());
  std::vector<float> error(2 * 2 * 16);
  CHECK(!error_of([&] { b.make_room(cells.data(), error.data(), 15, 2); }).empty());
  CHECK(!error_of([&] { b.make_room(cells.data(), error.data(), 3, 0); }).empty());
}
