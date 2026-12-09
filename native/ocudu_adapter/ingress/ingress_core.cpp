// Ingress of stored receiver grids into a DU (Sprint 5.4, built with Sprint 5.1). See ingress_core.h.
// ASCII only.

#include "ingress_core.h"
#include <cstring>
#include <fstream>

namespace isac_ingress {

// ---------------------------------------------------------------------------------------------- store

stimulus_store::stimulus_store(const carrier& shape_, std::size_t members_) : grid(shape_), member_count(members_)
{
  if (grid.rx_ports == 0 || grid.symbols == 0 || grid.subcarriers == 0) {
    throw input_error("the carrier grid of a stimulus store has a receive port, a symbol and a subcarrier");
  }
  if (member_count == 0) {
    throw input_error("a stimulus store serves at least one member of a grant set");
  }
  empty.assign(grid.subcarriers, cf32(0.0F, 0.0F));
}

int stimulus_store::add(const stimulus_entry& entry)
{
  if (entry.stimulus_id.empty()) {
    throw input_error("a stimulus entry has no identifier");
  }
  for (const stimulus_entry& other : described) {
    if (other.stimulus_id == entry.stimulus_id) {
      throw input_error("two stimulus entries are named " + entry.stimulus_id);
    }
  }
  described.push_back(entry);
  grids.resize(described.size() * member_count);
  hashes.resize(described.size() * member_count);
  return static_cast<int>(described.size() - 1);
}

std::size_t stimulus_store::index_of(int entry, int member) const
{
  if (entry < 0 || static_cast<std::size_t>(entry) >= described.size() || member < 0 ||
      static_cast<std::size_t>(member) >= member_count) {
    throw input_error("the stimulus store has no entry " + std::to_string(entry) + " for the member " +
                      std::to_string(member));
  }
  return static_cast<std::size_t>(entry) * member_count + static_cast<std::size_t>(member);
}

void stimulus_store::set(int entry, int member, const std::vector<cf32>& values)
{
  const std::size_t index = index_of(entry, member);
  if (values.size() != grid.values()) {
    throw input_error("a grid of the entry " + described[static_cast<std::size_t>(entry)].stimulus_id + " holds " +
                      std::to_string(values.size()) + " values, and the carrier grid has " +
                      std::to_string(grid.values()));
  }
  if (!grids[index].empty()) {
    throw input_error("the entry " + described[static_cast<std::size_t>(entry)].stimulus_id +
                      " holds a grid for the member " + std::to_string(member) + " already");
  }
  grids[index]  = values;
  hashes[index] = isac_replay::sha256_hex(values.data(), values.size() * sizeof(cf32));
}

void stimulus_store::load(int entry, int member, const std::string& path, const std::string& sha256)
{
  index_of(entry, member);
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw input_error("cannot read the stimulus grid " + path);
  }
  const std::streamoff bytes = file.tellg();
  if (bytes < 0 || static_cast<std::size_t>(bytes) != grid.values() * sizeof(cf32)) {
    throw input_error("the stimulus grid " + path + " holds " + std::to_string(bytes) + " bytes, and the carrier grid needs " +
                      std::to_string(grid.values() * sizeof(cf32)));
  }
  std::vector<cf32> values(grid.values());
  file.seekg(0);
  file.read(reinterpret_cast<char*>(values.data()), bytes);
  if (!file) {
    throw input_error("cannot read the stimulus grid " + path);
  }
  const std::string found = isac_replay::sha256_hex(values.data(), values.size() * sizeof(cf32));
  if (found != sha256) {
    throw input_error("the stimulus grid " + path + " has the hash " + found + ", and the plan binds " + sha256);
  }
  set(entry, member, values);
}

void stimulus_store::verify() const
{
  if (described.empty()) {
    throw input_error("the stimulus store holds no entry");
  }
  for (std::size_t entry = 0; entry != described.size(); ++entry) {
    for (std::size_t member = 0; member != member_count; ++member) {
      if (grids[entry * member_count + member].empty()) {
        throw input_error("the entry " + described[entry].stimulus_id + " holds no grid for the member " +
                          std::to_string(member) + ": every member of the set needs one before its slot");
      }
    }
  }
}

const std::string& stimulus_store::grid_sha256(int entry, int member) const
{
  return hashes[index_of(entry, member)];
}

bool stimulus_store::has(int entry, int member) const noexcept
{
  if (entry < 0 || static_cast<std::size_t>(entry) >= described.size() || member < 0 ||
      static_cast<std::size_t>(member) >= member_count) {
    return false;
  }
  return !grids[static_cast<std::size_t>(entry) * member_count + static_cast<std::size_t>(member)].empty();
}

const cf32* stimulus_store::row(int entry, int member, unsigned port, unsigned symbol) const noexcept
{
  if (!has(entry, member) || port >= grid.rx_ports || symbol >= grid.symbols) {
    return nullptr;
  }
  const std::vector<cf32>& values = grids[static_cast<std::size_t>(entry) * member_count + static_cast<std::size_t>(member)];
  return values.data() + (static_cast<std::size_t>(port) * grid.symbols + symbol) * grid.subcarriers;
}

std::vector<int> stimulus_store::order_of(const std::vector<std::string>& identifiers) const
{
  std::vector<int> order;
  for (const std::string& name : identifiers) {
    int found = -1;
    for (std::size_t entry = 0; entry != described.size(); ++entry) {
      if (described[entry].stimulus_id == name) {
        found = static_cast<int>(entry);
      }
    }
    if (found < 0) {
      throw input_error("the stimulus order names the entry " + name + ", which the store does not hold");
    }
    order.push_back(found);
  }
  if (order.empty()) {
    throw input_error("the stimulus order names no entry");
  }
  return order;
}

// ---------------------------------------------------------------------------------------------- rows

std::size_t rows_of(const stimulus_store& store, const isac_du::delivery* found, std::size_t count, unsigned port,
                    unsigned symbol, segment* out, std::size_t capacity) noexcept
{
  if (capacity == 0) {
    return 0;
  }
  const unsigned width = store.shape().subcarriers;
  // The whole row: the grid of the first grant, or zeros.
  const cf32* base = count != 0 ? store.row(found[0].stimulus, found[0].member, port, symbol) : nullptr;
  out[0].first_subcarrier = 0;
  out[0].count            = width;
  out[0].values           = base != nullptr ? base : store.zeros();
  std::size_t written     = 1;
  // A first grant without a grid, and every further grant: its own allocation from its own grid.
  for (std::size_t item = (base != nullptr ? 1 : 0); item < count && written < capacity; ++item) {
    const unsigned first = found[item].prb_start * 12U;
    if (first >= width) {
      continue;
    }
    const unsigned span = found[item].prb_count * 12U < width - first ? found[item].prb_count * 12U : width - first;
    const cf32*    row  = store.row(found[item].stimulus, found[item].member, port, symbol);
    if (row == nullptr) {
      continue; // zeros are there already
    }
    out[written].first_subcarrier = first;
    out[written].count            = span;
    out[written].values           = row + first;
    ++written;
  }
  return written;
}

// ---------------------------------------------------------------------------------------------- feed

slot_feed::slot_feed(isac_du::ledger& book_, const stimulus_store& store_, std::atomic<std::uint64_t>& generations_,
                     unsigned cell_) :
  book(book_), store(store_), generations(generations_), sector(cell_)
{
  if (cell_ >= isac_du::MAX_CELLS) {
    throw input_error("a feed serves the cells 0 to " + std::to_string(isac_du::MAX_CELLS - 1));
  }
}

bool slot_feed::begin(const isac_du::slot_id& slot, unsigned, bool valid, std::int64_t t_ns) noexcept
{
  ++tally.symbols;
  if (!valid) {
    ++tally.invalid;
    return false;
  }
  if (open && slot.sfn == current.sfn && slot.slot == current.slot && slot.numerology == current.numerology) {
    ++tally.repeated;
    return false;
  }
  open               = true;
  current            = slot;
  current_generation = generations.fetch_add(1, std::memory_order_relaxed) + 1;
  held = book.deliver(sector, slot, current_generation, t_ns, found, isac_du::MAX_GRANTS_PER_SLOT);
  ++tally.slots;
  if (held == 0) {
    ++tally.zero_slots;
  } else {
    ++tally.stimulated;
    tally.grids += held;
  }
  return true;
}

std::size_t slot_feed::dispatch(std::int64_t t_ns, long* out, std::size_t capacity) noexcept
{
  if (!open) {
    return 0;
  }
  const std::size_t started = book.dispatch(sector, current, current_generation, t_ns, out, capacity);
  tally.dispatched += started;
  return started;
}

} // namespace isac_ingress
