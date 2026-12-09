// Binding of live uplink allocations to received grids (Sprint 5.1, selector du_grants). Host-free core.
//
// The staged harness of Sprints 2 to 4 decodes a schedule that was fixed before the run. A DU has
// no such schedule: its scheduler decides, slot by slot, what a UE may send. This core is what
// the adapter keeps of those decisions. It takes the scheduler's uplink descriptor as plain
// fields, places its slot on an absolute axis inside an epoch, decides whether the launch
// profile declared a transmit grid for it, and follows the grant until the receiver reported
// what it decoded. Every offered grant ends in exactly one outcome.
//
//     decoded            the receiver reported a CRC pass and every byte equals the original block
//     payload_mismatch   the receiver reported a CRC pass and a byte differs
//     crc_fail           the receiver reported a CRC failure. It stays in the denominator
//     discarded          the receiver gave the PDU up before it decoded: no block came back
//     no_stimulus        the grant is outside the declared set. It is listed, it is compared with
//                        no transport block and it is in no sensing denominator
//     late               the grant arrived when the grid of its slot was already handed over
//     canceled           the allocation was withdrawn, or its epoch ended, before a result
//     missing            no result arrived within the declared number of slots
//
// The CRC flag is the receiver's own. Nothing here sets it and nothing forces an acknowledgement:
// the test mode of the pinned DU forces one towards its MAC, above the point this core reads.
//
// Absolute slots. A slot is named by its frame number, 0 to 1023, and its index in the frame. The
// clock keeps an anchor, the newest slot the scheduler named, and reads every other slot as the
// one nearest to it. The slot behind the last slot of frame 1023 is one slot later, in every
// numerology. An epoch is one run of a DU: a restart begins the next, and a slot number that
// repeats behind a restart is another slot.
//
// Ownership. A grant is tied to the grid it was decoded from by the generation of the fill: the
// ingress numbers every grid it hands over. A result attaches to a grant only when that grant was
// dispatched, was not closed, and carries the generation the result names where it names one. A
// result for anything else is counted and attaches to nothing.
//
// Two parts. The scheduler's side (offer, cancel) reads no header of a PHY and moves with the
// L2. The receiver's side (deliver, dispatch, complete) stays with the PHY of the host. Both
// meet in the ledger and nowhere else.
//
// Threads. A scheduler thread offers, the thread of the radio unit delivers and dispatches, and
// the threads of the receiver complete. The ledger takes a spin lock for a few loads and stores
// and makes no system call, allocates nothing and formats no text between open and close.
//
// This file includes the channel application core, for the hash and the error types, and nothing
// of OCUDU. ASCII only.

#pragma once

#include "replay_core.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace isac_du {

using isac_replay::input_error;
using isac_replay::state_error;

constexpr const char* GRANT_SCHEMA  = "du-grant/v1";
constexpr const char* RADIO_SCHEMA  = "du-radio/v1";
constexpr const char* REPORT_SCHEMA = "du-run/v1";
constexpr unsigned    NOF_SFNS      = 1024;
constexpr unsigned    MAX_NUMEROLOGY = 4;
/// Grants of one slot and one cell that the ledger follows.
constexpr std::size_t MAX_GRANTS_PER_SLOT = 8;

// ---------------------------------------------------------------------------------------------- slots

/// A slot as a scheduler and a receiver name it.
struct slot_id {
  unsigned numerology = 1;
  unsigned sfn        = 0; ///< System frame number, 0 to 1023.
  unsigned slot       = 0; ///< Index in the frame.
};

/// Slots of one frame: 10 at 15 kHz, 20 at 30 kHz. Throws input_error for a numerology above 4.
unsigned slots_per_frame(unsigned numerology);
/// Position of a slot in the 1024 frames. Throws input_error for a slot outside its frame.
std::uint32_t slot_count(const slot_id& slot);

/// Absolute slots inside one epoch.
class slot_clock
{
public:
  explicit slot_clock(unsigned numerology_);

  /// Reads a slot and moves the anchor to it when it is newer. The scheduler's side calls it.
  /// The first slot of an epoch has the absolute value of its position in the 1024 frames.
  std::uint64_t advance(const slot_id& slot);
  /// Reads a slot against the anchor and leaves the anchor. Throws state_error before the first advance.
  std::uint64_t locate(const slot_id& slot) const;
  /// Begins the next epoch: the next advance starts again.
  void          reset();
  bool          started() const { return running; }
  std::uint64_t anchor() const { return newest; }
  /// Times the anchor passed frame 1023.
  std::uint64_t wraps() const { return wrapped; }

private:
  std::uint64_t unwrap(const slot_id& slot) const;

  unsigned      numerology;
  std::uint64_t period;
  bool          running = false;
  std::uint64_t newest  = 0;
  std::uint64_t wrapped = 0;
};

// ---------------------------------------------------------------------------------------------- descriptor

enum class mcs_table : std::uint8_t { qam64 = 0, qam256 = 1, qam64_low_se = 2, other = 3 };

const char* to_string(mcs_table value);
/// "qam64", "qam256" or "qam64LowSe", as a grant record names its table. Throws input_error otherwise.
mcs_table mcs_table_of(const std::string& name);

/// The uplink scheduling descriptor of one PUSCH, as this core reads it. The scheduler's side
/// fills it from the native descriptor of the host, field by field.
struct descriptor {
  unsigned      cell     = 0;
  unsigned      rnti     = 0;
  unsigned      ue_index = 0;
  slot_id       slot;
  unsigned      bwp_start    = 0; ///< First common resource block of the bandwidth part.
  unsigned      bwp_size     = 0;
  unsigned      prb_start    = 0; ///< First resource block of the allocation, inside the bandwidth part.
  unsigned      prb_count    = 0;
  bool          contiguous   = true;
  unsigned      symbol_start = 0;
  unsigned      symbol_count = 0;
  mcs_table     table        = mcs_table::qam64;
  unsigned      mcs_index    = 0;
  unsigned      rv           = 0;
  bool          new_data     = true;
  unsigned      harq_id      = 0;
  unsigned      tbs_bytes    = 0;
  unsigned      layers       = 1;
  unsigned      dmrs_type    = 1;
  std::uint32_t dmrs_symbol_mask   = 0; ///< Bit n is set when symbol n of the slot carries DM-RS.
  unsigned      dmrs_cdm_groups    = 2; ///< CDM groups without data.
  unsigned      dmrs_scrambling_id = 0;
  unsigned      n_scid             = 0;
  unsigned      n_id               = 0; ///< Data scrambling identity.
  bool          uci                 = false; ///< Control information is multiplexed on the PUSCH.
  bool          transform_precoding = false;
  bool          frequency_hopping   = false;
  unsigned      k2        = 0;
  unsigned      nof_retxs = 0;
};

// ---------------------------------------------------------------------------------------------- declared set

/// One member of the declared grant set: a grant whose transmit grid exists before its slot.
struct member {
  std::string   member_id;
  std::string   grant_id;
  std::string   record_sha256; ///< Identity of the grant record the transmit grid was generated for.
  unsigned      cell      = 0;
  unsigned      rnti      = 0;
  unsigned      slot      = 0; ///< Index in the frame.
  unsigned      bwp_start = 0;
  unsigned      bwp_size  = 0;
  unsigned      prb_start = 0;
  unsigned      prb_count = 0;
  unsigned      symbol_start = 0;
  unsigned      symbol_count = 0;
  mcs_table     table     = mcs_table::qam64;
  unsigned      mcs_index = 0;
  unsigned      rv        = 0;
  unsigned      layers    = 1;
  unsigned      dmrs_type = 1;
  std::uint32_t dmrs_symbol_mask   = 0;
  unsigned      dmrs_cdm_groups    = 2;
  unsigned      dmrs_scrambling_id = 0;
  unsigned      n_scid             = 0;
  unsigned      n_id               = 0;
  std::string               tb_sha256;
  std::vector<std::uint8_t> tb; ///< The original transport block. The receiver never reads it.
};

/// Why a descriptor is not the grant of a member, or an empty text when it is. The reasons, in
/// the order they are tested: "uci", "transform_precoding", "frequency_hopping", "not_contiguous",
/// "layers", "retransmission" (no new data), "rv", "cell", "rnti", "slot", "bwp", "symbols",
/// "dmrs", "n_id", "mcs", "prb" and "tbs".
const char* mismatch(const member& wanted, const descriptor& found) noexcept;

/// The grants that the scheduler may issue, as the launch profile declares them.
class grant_set
{
public:
  /// Throws input_error for a member without an identifier, with an identifier that is taken,
  /// without a block or DM-RS symbol, with a transport block of another size than it names, and
  /// for a member that one descriptor would match together with an earlier member.
  void add(member item);
  /// Throws input_error unless the bytes of every transport block have the hash their member names.
  void verify() const;

  /// The member a descriptor is the grant of, or -1. reason is then the first difference from the
  /// member that agrees with it longest, or "empty_set". It allocates nothing.
  int match(const descriptor& found, const char*& reason) const noexcept;

  std::size_t   size() const { return members.size(); }
  const member& at(std::size_t index) const { return members.at(index); }

private:
  std::vector<member> members;
};

// ---------------------------------------------------------------------------------------------- outcomes

enum class outcome : std::uint8_t {
  pending = 0,
  decoded,
  payload_mismatch,
  crc_fail,
  discarded,
  no_stimulus,
  late,
  canceled,
  missing
};

const char* to_string(outcome value);
/// True for an outcome that a result of the receiver produced.
bool is_decode(outcome value);

/// The rule that turns a result of the receiver into an outcome. A reference in another language
/// repeats it (ocudu_cuda_isac.episodes.du_grants.classify).
///   the PDU was given up                          -> discarded
///   CRC failure                                   -> crc_fail
///   CRC pass, a byte differs from the original    -> payload_mismatch
///   CRC pass, every byte equal                    -> decoded
outcome classify(bool discarded, bool crc_ok, bool bytes_equal);

enum class stage : std::uint8_t { offered = 0, delivered = 1, dispatched = 2, closed = 3 };

const char* to_string(stage value);

/// What the receiver reported of one PDU.
struct completion {
  unsigned            cell = 0;
  slot_id             slot;
  unsigned            rnti      = 0;
  unsigned            harq_id   = 0;
  bool                crc_ok    = false;
  bool                discarded = false;   ///< The receiver gave the PDU up: no block came back.
  const std::uint8_t* bytes     = nullptr; ///< The decoded block. Read inside the call and never kept.
  std::size_t         nof_bytes = 0;
  float               sinr_db   = 0.0F;
  bool                resident  = false; ///< The accelerated path of the receiver produced the result, by its own flag.
  unsigned            codeblocks = 0;    ///< Code blocks the decoder reported for the block.
  std::uint64_t       generation = 0; ///< The generation of the grid that was decoded, or 0 when the caller cannot name it.
  std::int64_t        t_ns       = 0;
};

/// One line of the account: one offered grant.
struct line {
  std::uint64_t sequence      = 0; ///< Position in the account, from 0.
  std::uint64_t epoch         = 0;
  std::uint64_t absolute_slot = 0;
  descriptor    grant;
  int           member   = -1;   ///< Index into the declared set, or -1.
  const char*   reason   = "";   ///< Why the grant has no stimulus, or why it was closed without a result.
  int           stimulus = -1;   ///< Index of the stimulus entry that was handed over, or -1.
  std::uint64_t admitted_ordinal = 0; ///< Counts the admitted grants of the run, from 0. It selects the stimulus.
  std::uint64_t generation = 0;  ///< Generation of the fill that carried the grant, or 0.
  stage         state      = stage::offered;
  stage         reached    = stage::offered; ///< How far the grant came before it was closed.
  outcome       result     = outcome::pending;
  bool          completed  = false;
  bool          crc_ok     = false;
  bool          bytes_equal = false;
  long long     first_differing_byte = -1;
  std::size_t   bytes   = 0;
  float         sinr_db = 0.0F;
  bool          resident   = false; ///< The accelerated path of the receiver produced the result.
  unsigned      codeblocks = 0;
  long          kept    = -1; ///< Position of the decoded block among the kept ones, or -1.
  std::int64_t  t_offer_ns    = 0;
  std::int64_t  t_deliver_ns  = 0;
  std::int64_t  t_dispatch_ns = 0;
  std::int64_t  t_complete_ns = 0;
};

/// What the ledger counted beside its lines. No count is a line, and no line is missing from one.
struct counters {
  std::uint64_t results          = 0; ///< Uplink results the scheduler notified, with or without a PUSCH.
  std::uint64_t empty_results    = 0; ///< Of those, results without a PUSCH.
  std::uint64_t offered          = 0;
  std::uint64_t admitted         = 0;
  std::uint64_t no_stimulus      = 0;
  std::uint64_t late             = 0;
  std::uint64_t canceled         = 0;
  std::uint64_t missing          = 0;
  std::uint64_t delivered        = 0;
  std::uint64_t dispatched       = 0;
  std::uint64_t completions      = 0; ///< Results that attached to a grant.
  std::uint64_t stale_completions     = 0; ///< Results for a grant that was not dispatched, was closed or has another generation.
  std::uint64_t unknown_completions   = 0; ///< Results for a slot, a UE or a HARQ process the ledger holds no grant of.
  std::uint64_t duplicate_completions = 0; ///< Second results for a grant that already has one.
  std::uint64_t duplicate_offers = 0; ///< Second grants for one cell, UE and slot. The first one stands.
  std::uint64_t stale_reads      = 0; ///< Dispatches that named another generation than the fill. Nothing was dispatched.
  std::uint64_t after_close      = 0; ///< Grants the scheduler issued behind the close. They are not offered.
  std::uint64_t overflow         = 0; ///< Grants beyond the reserved account or the grants of one slot.
  std::uint64_t slot_overruns    = 0; ///< Slots whose place in the window was taken while a grant of them was open.
  std::uint64_t epochs           = 0;
  std::uint64_t sfn_wraps        = 0;
};

struct ledger_config {
  unsigned    numerology       = 1;
  std::size_t max_grants       = 4096; ///< Lines that are reserved before the run. The run offers no more.
  unsigned    window_slots     = 256;  ///< Slots the ledger looks back. A power of two.
  unsigned    completion_slots = 32;   ///< Slots after which a grant without a result ends as missing.
  /// Decoded blocks that are kept for the archive, each up to keep_bytes long. 0 keeps none.
  std::size_t keep_blocks = 0;
  std::size_t keep_bytes  = 0;
};

/// One grant of a slot that the ingress hands a grid for.
struct delivery {
  long     index     = -1; ///< The line.
  int      member    = -1;
  int      stimulus  = -1;
  unsigned prb_start = 0; ///< In the carrier grid: bwp_start + prb_start.
  unsigned prb_count = 0;
};

/// The account of one run of a DU.
class ledger
{
public:
  /// The set is not owned and must outlive the ledger. stimulus_order names, for the n-th admitted
  /// grant, the stimulus entry at position n modulo its size. Throws input_error for a window
  /// that is no power of two, for a completion time beyond half the window and for an empty order.
  ledger(const ledger_config& config_, const grant_set& set_, std::vector<int> stimulus_order);

  /// Begins the next epoch: every open grant ends as canceled with the reason "restart", the
  /// window and the clock start again. The first epoch is 1 and begins with the constructor.
  void          begin_epoch(std::int64_t t_ns = 0);
  std::uint64_t epoch() const { return current_epoch; }

  // ---- The scheduler's side. No header of a PHY is needed to call it.
  /// One uplink result of the scheduler for a slot, with pusch_count grants in it.
  void on_result(const slot_id& slot, std::size_t pusch_count) noexcept;
  /// Offers one grant. Returns its line, or -1 when it was not offered: behind the close, beyond
  /// the account, or a second grant for one cell, UE and slot.
  long offer(const descriptor& grant, std::int64_t t_ns) noexcept;
  /// Withdraws the open grant of a cell, a UE and a slot. False when there is none.
  bool cancel(unsigned cell, const slot_id& slot, unsigned rnti, std::int64_t t_ns) noexcept;

  // ---- The receiver's side.
  /// The grid of a slot is about to be handed to the receiver under this generation, which must
  /// be larger than every generation before it. Returns the admitted grants of the slot, at most
  /// capacity, and marks them delivered. A grant that is offered for the slot later ends as late.
  std::size_t deliver(unsigned cell, const slot_id& slot, std::uint64_t generation, std::int64_t t_ns, delivery* out,
                      std::size_t capacity) noexcept;
  /// The last symbol of the slot is handed over: its delivered grants are dispatched. A dispatch
  /// under another generation than the fill dispatches nothing and is counted. Returns the lines.
  std::size_t dispatch(unsigned cell, const slot_id& slot, std::uint64_t generation, std::int64_t t_ns, long* out,
                       std::size_t capacity) noexcept;
  /// A result of the receiver. Returns the line it attached to, or -1.
  long complete(const completion& result) noexcept;

  /// No further grant is offered. Results of the offered grants are still taken.
  void close() noexcept;
  bool closed() const noexcept { return shut.load(std::memory_order_acquire); }
  /// Ends every open grant: canceled for a grant that was never dispatched, missing for one that was.
  void finish(std::int64_t t_ns = 0);

  const std::vector<line>& lines() const { return account; }
  counters                 counts() const;
  std::size_t              open() const;
  /// True when the line has ended. For a caller that follows one grant from another thread.
  bool                     ended(long index) const noexcept;
  const grant_set&         members() const { return set; }
  /// The kept decoded block of a line, or null.
  const std::uint8_t* kept_block(const line& item) const;

  /// One du-grant/v1 line per offered grant, in the order of the offers.
  void write_grants(std::ostream& out, const std::string& run_id) const;
  /// One du-radio/v1 line per offered grant, in the same order and under the same key.
  void write_radio(std::ostream& out, const std::string& run_id) const;
  /// The key of a line: unique in a run, across epochs and across the wrap of the frame number.
  static std::string key_of(const line& item);

private:
  struct bucket {
    std::uint64_t absolute_slot = ~std::uint64_t{0};
    std::uint32_t count         = 0;
    long          items[MAX_GRANTS_PER_SLOT];
  };
  class guard;

  bucket&       place(unsigned cell, std::uint64_t absolute_slot) noexcept;
  bucket*       find(unsigned cell, std::uint64_t absolute_slot) noexcept;
  void          end(line& item, outcome result, const char* reason, std::int64_t t_ns) noexcept;
  void          sweep(std::int64_t t_ns) noexcept;

  ledger_config          config;
  const grant_set&       set;
  std::vector<int>       order;
  slot_clock             clock;
  std::vector<line>      account;
  std::vector<bucket>    window; ///< window_slots buckets per cell, for MAX_CELLS cells.
  std::vector<std::uint8_t> kept_bytes;
  std::size_t            kept_count = 0;
  counters               tally;
  std::uint64_t          current_epoch   = 0;
  std::uint64_t          admitted_so_far = 0;
  std::uint64_t          last_generation = 0;
  std::uint64_t          delivered_through[4] = {0, 0, 0, 0};
  bool                   delivered_any[4]     = {false, false, false, false};
  std::size_t            oldest_open = 0;
  std::atomic<bool>      shut{false};
  mutable std::atomic_flag busy = ATOMIC_FLAG_INIT;
};

/// Cells one ledger follows.
constexpr unsigned MAX_CELLS = 4;

} // namespace isac_du
