// Ingress of stored receiver grids into a DU (Sprint 5.4, selector split_profiles; built with Sprint 5.1).
// Host-free core.
//
// A DU that runs without a UE receives nothing: its radio unit hands it empty grids on time. An
// ingress adapter stands at one boundary of the DU and puts the stored grid of a slot there
// instead. This core is what every such adapter shares: the stimulus store, which holds the
// receiver grids that were prepared before the run, and the feed of one sector, which asks the
// ledger of the DU which grants a slot carries and says what each symbol of the slot has to hold.
//
// The first adapter is upper_phy_grid (upper_phy_grid.h): it stands between the radio unit and
// the upper PHY and writes resource elements. Split 8 and split 7.2x get adapters of their own
// (Sprint 5.4), which read the same store.
//
// A stimulus grid is Y[rx_port, symbol, subcarrier] over the whole carrier grid, little-endian
// complex64, as grid_apply of Sprint 2.3 stores it: the values are those the receiver grid
// returned, so writing them again changes no bit. The store computes nothing. It binds every
// file by its hash before the run and hands out rows.
//
// What a slot holds.
//   no admitted grant    zeros on every element, so that a decode of that slot reads no grid of
//                        an earlier slot
//   one admitted grant   the grid of its stimulus, on every element
//   several              the grid of the first on every element, and over it, for every further
//                        grant, the subcarriers of its own allocation from its own grid
//
// The grid of a slot is complete before its first symbol is handed over, and its grants are
// marked dispatched before that hand-over: a result can then never arrive for a grant that the
// ledger does not hold as dispatched.
//
// Threads. One feed belongs to the thread of one radio unit sector. The store is read-only once
// the run has begun. Nothing here allocates, hashes or formats text after the plan was loaded.
//
// This file includes the grant binding core and the channel application core, and nothing of
// OCUDU. ASCII only.

#pragma once

#include "grant_core.h"
#include "replay_core.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace isac_ingress {

using isac_replay::cf32;
using isac_replay::input_error;
using isac_replay::state_error;

constexpr const char* ADAPTER_UPPER_PHY_GRID = "upper_phy_grid";
constexpr const char* SEAM_RU_UPLINK_SYMBOLS = "ru_uplink_symbols";
constexpr const char* GRID_FORMAT            = "<c8 [rx_port, symbol, subcarrier]";

/// The carrier grid of a cell as a receiver sees it.
struct carrier {
  unsigned rx_ports    = 0;
  unsigned symbols     = 0;
  unsigned subcarriers = 0;

  std::size_t values() const { return static_cast<std::size_t>(rx_ports) * symbols * subcarriers; }
};

/// One class of stimulus: for every member of the declared set, the receiver grid that carries it.
struct stimulus_entry {
  std::string stimulus_id;
  std::string kind;   ///< What the entry is, in the words of the launch plan: "known_good", "crc_failure", ...
  std::string expect; ///< The outcome it is expected to end in: "decoded" or "crc_fail". Never applied here.
};

/// The receiver grids of a run, prepared before it.
class stimulus_store
{
public:
  /// Throws input_error for a carrier without a port, a symbol or a subcarrier and for a set without a member.
  stimulus_store(const carrier& shape_, std::size_t members_);

  /// Adds an entry and returns its index. Throws input_error for an identifier that is empty or taken.
  int add(const stimulus_entry& entry);
  /// Reads the grid of one member for one entry. Throws input_error for a file that cannot be
  /// read, that holds another number of values than the carrier, that has another hash than the
  /// plan binds, and for a second grid of one member and entry.
  void load(int entry, int member, const std::string& path, const std::string& sha256);
  /// The same from memory, for a unit case and for a fixture that has no file.
  void set(int entry, int member, const std::vector<cf32>& values);
  /// Throws input_error unless every entry holds a grid for every member.
  void verify() const;

  const carrier&        shape() const { return grid; }
  std::size_t           entries() const { return described.size(); }
  std::size_t           members() const { return member_count; }
  const stimulus_entry& entry(int index) const { return described.at(static_cast<std::size_t>(index)); }
  const std::string&    grid_sha256(int entry, int member) const;
  bool                  has(int entry, int member) const noexcept;
  /// One row of a grid: subcarriers values. Null for a grid the store does not hold.
  const cf32* row(int entry, int member, unsigned port, unsigned symbol) const noexcept;
  /// A row of zeros.
  const cf32* zeros() const noexcept { return empty.data(); }
  /// The stimulus order of a ledger from a list of entry identifiers. Throws input_error for an unknown one.
  std::vector<int> order_of(const std::vector<std::string>& identifiers) const;

private:
  std::size_t index_of(int entry, int member) const;

  carrier                        grid;
  std::size_t                    member_count;
  std::vector<stimulus_entry>    described;
  std::vector<std::vector<cf32>> grids;  ///< entries * members, row-major.
  std::vector<std::string>       hashes; ///< The hash of each grid, as its file had it.
  std::vector<cf32>              empty;
};

/// A run of subcarriers of one symbol and one port.
struct segment {
  unsigned    first_subcarrier = 0;
  unsigned    count            = 0;
  const cf32* values           = nullptr;
};

/// What one symbol of one port of a slot holds, from the admitted grants of the slot: at most
/// count + 1 segments, the later ones over the earlier ones. With no grant it is one segment of
/// zeros. A grant whose stimulus the store does not hold contributes zeros on its allocation.
/// Returns the number of segments, never more than capacity. It allocates nothing.
std::size_t rows_of(const stimulus_store& store, const isac_du::delivery* found, std::size_t count, unsigned port,
                    unsigned symbol, segment* out, std::size_t capacity) noexcept;

/// What a feed counted.
struct feed_counts {
  std::uint64_t slots          = 0; ///< Slots whose grid was handed over.
  std::uint64_t stimulated     = 0; ///< Of those, slots that carried at least one admitted grant.
  std::uint64_t zero_slots     = 0; ///< Slots that were handed over as zeros.
  std::uint64_t grids          = 0; ///< Stimulus grids handed over: one per admitted grant.
  std::uint64_t dispatched     = 0; ///< Grants marked dispatched.
  std::uint64_t symbols        = 0; ///< Symbol notifications seen.
  std::uint64_t repeated       = 0; ///< Notifications of a slot whose grid was handed over already.
  std::uint64_t invalid        = 0; ///< Notifications the radio unit marked invalid. Nothing is written for them.
};

/// The feed of one sector: one slot at a time, in the order the radio unit names them.
class slot_feed
{
public:
  /// The ledger and the store are not owned and must outlive the feed. The generations of every
  /// feed of a run come from one counter, which the caller owns.
  slot_feed(isac_du::ledger& book_, const stimulus_store& store_, std::atomic<std::uint64_t>& generations_,
            unsigned cell_);

  /// A symbol of a slot is about to be handed to the receiver. True when this is the first
  /// notification of that slot: the caller then writes the grid of the whole slot, from
  /// segments(), calls dispatch() and only then hands the symbol over.
  bool begin(const isac_du::slot_id& slot, unsigned symbol, bool valid, std::int64_t t_ns) noexcept;
  /// The segments of one symbol and one port of the slot that begin() opened.
  std::size_t segments(unsigned port, unsigned symbol, segment* out, std::size_t capacity) const noexcept
  {
    return rows_of(store, found, held, port, symbol, out, capacity);
  }
  /// Marks the grants of the open slot dispatched and returns their lines, at most capacity.
  std::size_t dispatch(std::int64_t t_ns, long* out, std::size_t capacity) noexcept;

  /// The admitted grants of the open slot.
  const isac_du::delivery* deliveries() const noexcept { return found; }
  std::size_t              delivered() const noexcept { return held; }
  std::uint64_t            generation() const noexcept { return current_generation; }
  const feed_counts&       counts() const noexcept { return tally; }
  unsigned                 cell() const noexcept { return sector; }

private:
  isac_du::ledger&            book;
  const stimulus_store&       store;
  std::atomic<std::uint64_t>& generations;
  unsigned                    sector;
  bool                        open = false;
  isac_du::slot_id            current;
  std::uint64_t               current_generation = 0;
  isac_du::delivery           found[isac_du::MAX_GRANTS_PER_SLOT];
  std::size_t                 held = 0;
  feed_counts                 tally;
};

} // namespace isac_ingress
