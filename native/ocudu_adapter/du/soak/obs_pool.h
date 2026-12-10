// The observer pool of a scheduled DU (workshop step I-04, selector du_soak; a pass of Sprint 5.3).
// Host-free core.
//
// Sprint 5.1 captured the receiver's estimate on the DU with the capture core of Sprint 5.2, which
// holds one capture at a time and keeps what it captured in memory until the DU has stopped. A DU
// decodes the slots of an uplink burst back to back, so a grant whose slot arrived while the
// capture before it was still open had no estimate: 3 and 5 percent of the admitted members of the
// accepted run. This core lifts that limit and publishes while the DU runs.
//
//   credits     A fixed number of captures may be open at once. A credit is the page-locked
//               staging of one estimate and a place in the order of publication. Its count is the
//               slot count of the ring: a record that the consumer has not released holds a slot,
//               a capture that is open will need one, and the two together never exceed the ring.
//   admission   Before the grid of a slot is handed to the receiver, on the thread of the radio
//               unit: one credit or a counted drop. Without a credit no estimate is copied and no
//               observer work is done, and the radio job is dispatched as before: nothing here
//               can hold a dispatch back.
//   tap         The receiver's tap, on the thread that demodulates. It finds the open capture of
//               its PDU by RNTI, frame and slot, compares what the receiver reports with what the
//               grant said, and submits one asynchronous copy into the staging of that credit. It
//               takes no lock, never waits and never throws. An estimate of a PDU that no capture
//               is open for is counted and never copied.
//   completion  When the result of the decode arrives, on a thread of the receiver: it asks for
//               the completion of the copy without waiting for the device, sets the validity
//               bits, and publishes. Records are published in the order of their admission, which
//               is the order of their slots: a completion that arrives ahead of an earlier one
//               waits for nothing, and the earlier completion publishes both.
//   epochs      A consumer that attaches begins a new epoch of the ring, and the ring reclaims
//               what the consumer before it held. Every capture that was open then is abandoned,
//               and its credit gets a new generation. A completion names the generation it was
//               admitted under: one of an old epoch is counted as stale and releases nothing.
//
// The timed mode, and no other: no digest, no text and no allocation between the admission and
// the publication store. The copy lands in the staging of its credit and is copied into its slot
// at the publication, because the ring gives one slot at a time and a DU has more than one
// capture open. The ring admits by a probe: the pool asks the ring for a slot, reads the depth it
// reports and gives the slot back, so that a full ring is a drop at the admission and not after
// the copy. The probes are counted, and the report reconciles them with the count of the ring.
//
// The record. The payload is the estimate as the receiver holds it, in the layout of Sprint 5.2,
// for the blocks of the grant alone. Its header places it in the frame of the cell:
// first_subcarrier is twelve times the first block of the grant in the carrier grid. A grant of
// blocks 10 to 41 lands at subcarrier 120, and a sensing plan that reads the whole carrier finds
// the rest of its frame invalid. The sample times are those of the slot and its DM-RS symbols.
//
// Reconciliation. Every admitted grant has one line and one outcome. At shutdown every credit
// that was taken has come back, and the counts of the pool are those of the ring.
//
// Threads. The thread of the radio unit admits and serves the control channel of the ring, the
// threads of the receiver tap and complete. The pool takes a spin lock for the admission and for
// the publication and makes no system call under it but those of the control channel, at most
// once per service period and never between a try_acquire and its publication store.
//
// This file includes the capture core of Sprint 5.2, for the layout, the validity scan and the
// producer's view, and the ring. Nothing of OCUDU or CUDA. ASCII only.

#pragma once

#include "estimate_core.h"
#include "obs/ring.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace isac_du {

constexpr const char* OBSERVATION_SCHEMA  = "du-observation/v1";
constexpr const char* OBSERVER_RUN_SCHEMA = "du-observer-run/v1";
constexpr const char* OBSERVER_LINES_FILE = "observer.jsonl";
constexpr const char* OBSERVER_REPORT_FILE = "du_observer.json";
/// Credits one pool holds at most: captures that are open at once.
constexpr std::size_t MAX_CREDITS = 64;

/// T_c from slot 0 of the epoch to the start of the useful part of one symbol of a slot. The
/// sensing core computes the same value and refuses a record with another.
std::uint64_t symbol_start_tc(unsigned numerology, std::uint64_t absolute_slot, unsigned symbol);
/// Length of the useful part of a symbol in T_c.
std::uint64_t symbol_useful_tc(unsigned numerology);

/// The device side of the pool: one copy per credit may be in flight.
class credit_copier
{
public:
  virtual ~credit_copier() = default;
  /// Enqueues the copy of view.bytes bytes from view.estimates to destination, ordered after the
  /// producer of the estimate, and marks its end for this credit. It never waits for the device.
  /// False when nothing was enqueued.
  virtual bool submit(std::size_t credit, const isac_estimate::producer_view& view, void* destination) noexcept = 0;
  /// The state of the copy that was submitted last for this credit. It never waits for the device.
  virtual isac_estimate::copy_state poll(std::size_t credit) noexcept = 0;
  /// Waits until that copy has ended. Only at shutdown, never inside a decode.
  virtual isac_estimate::copy_state drain(std::size_t credit) noexcept = 0;
  /// "producer" or "side".
  virtual const char* stream_name() const noexcept = 0;
};

/// One admitted grant of the DU, as the observer is told of it before its slot is handed over.
struct opportunity {
  long          grant         = -1; ///< The line of the grant in the ledger.
  std::uint64_t sequence      = 0;  ///< The sequence of that line: unique in a run.
  std::uint64_t ledger_epoch  = 0;
  std::uint64_t absolute_slot = 0;
  unsigned      cell          = 0;
  unsigned      rnti          = 0;
  unsigned      sfn           = 0;
  unsigned      slot          = 0;
  unsigned      start_prb     = 0; ///< First block of the grant in the carrier grid.
  unsigned      nof_prb       = 0;
  unsigned      dmrs_type     = 1;
  std::uint32_t dmrs_symbol_mask = 0;
  int           member        = -1;
  std::uint64_t grid_generation = 0;
};

enum class observation : std::uint8_t {
  pending = 0,
  published, ///< One obs/v1 record on the ring.
  dropped,   ///< No credit at the admission. No estimate was copied.
  absent,    ///< The receiver reported no estimate for the decode: it did not run the resident path.
  refused,   ///< The receiver reported an estimate that is not the one of the grant.
  failed,    ///< The copy was not submitted, ended with an error or did not complete in time, or no result came.
  abandoned  ///< The epoch of the ring ended, or the run did, while the capture was open.
};
const char* to_string(observation value);

/// One line of the account: what became of the observation of one admitted grant.
struct observer_line {
  long          grant         = -1;
  std::uint64_t sequence      = 0;
  std::uint64_t ledger_epoch  = 0;
  std::uint64_t absolute_slot = 0;
  unsigned      cell          = 0;
  unsigned      rnti          = 0;
  int           member        = -1;
  observation   result        = observation::pending;
  const char*   reason        = ""; ///< Empty for published. "no_credit", "no_estimate", a refusal of the capture
                                    ///< core, "submit", "copy", "timeout", "no_result", "epoch" or "run_ended".
  bool          credited      = false; ///< A credit was taken at the admission.
  bool          seen          = false; ///< The receiver called the tap for this decode.
  bool          resident      = false;
  std::uint32_t credit        = 0;
  std::uint32_t generation    = 0; ///< Of the credit, when it was taken.
  std::uint64_t ordinal       = 0; ///< Place among the credited captures: the order of publication.
  std::uint32_t open          = 0; ///< Captures that were open when this one was admitted, this one included.
  std::uint32_t held          = 0; ///< Records the ring held when this one was admitted.
  std::uint64_t ring_epoch    = 0;
  std::uint64_t ring_sequence = 0;
  std::uint32_t depth         = 0; ///< Records the ring held when this one was published.
  std::uint32_t bytes         = 0; ///< Header, host block, validity bits and payload of the record.
  std::uint32_t first_subcarrier = 0;
  std::uint32_t subcarrier_count = 0;
  std::uint32_t valid         = 0;
  std::uint32_t holes         = 0;
  std::uint32_t polls         = 0;
  std::uint64_t grid_generation = 0;
  std::int64_t  t_admit_ns    = 0; ///< Before the admission, on the thread of the radio unit.
  std::int64_t  t_tap_ns      = 0; ///< The tap was entered.
  std::int64_t  t_submit_ns   = 0; ///< The copy is enqueued and the tap returns.
  std::int64_t  t_resolve_ns  = 0; ///< The result of the decode arrived.
  std::int64_t  t_complete_ns = 0; ///< The completion of the copy was observed: t_ready_ns of the record.
  std::int64_t  t_publish_ns  = 0; ///< As the ring stamped it, just before the publication store.
  std::int64_t  t_done_ns     = 0; ///< After the publication store.
};

struct pool_config {
  std::size_t   credits          = 8;       ///< The slot count of the ring.
  unsigned      numerology       = 1;
  unsigned      rx_ports         = 0;
  std::size_t   max_payload_bytes = 0;      ///< Of the largest grant the pool may be told of.
  std::uint8_t* staging          = nullptr; ///< credits * max_payload_bytes bytes, page-locked for the device.
  std::size_t   max_grants       = 0;       ///< Lines of the ledger: the account is reserved for as many.
  std::int64_t  resolve_limit_ns = 2000000; ///< How long a completion asks for the end of its copy.
  std::int64_t  expire_ns        = 32000000; ///< A capture without a result for this long ends as failed.
  std::int64_t  service_ns       = 5000000; ///< The control channel of the ring is read at most this often.
};

/// What the pool counted beside its lines.
struct pool_counts {
  std::uint64_t offered     = 0; ///< Admissions that were asked: one line each.
  std::uint64_t taken       = 0; ///< Credits taken.
  std::uint64_t returned    = 0; ///< Credits that came back.
  std::uint64_t open        = 0; ///< taken - returned: zero at shutdown.
  std::uint64_t published   = 0;
  std::uint64_t dropped     = 0;
  std::uint64_t absent      = 0;
  std::uint64_t refused     = 0;
  std::uint64_t failed      = 0;
  std::uint64_t abandoned   = 0;
  std::uint64_t pending     = 0; ///< Lines without an outcome: zero at shutdown.
  std::uint64_t probes      = 0; ///< Slots the admission acquired to read the depth of the ring, and gave back.
  std::uint64_t estimates   = 0; ///< Calls of the tap.
  std::uint64_t unexpected  = 0; ///< Of those, for a PDU without an open capture, before the close. Never copied.
  std::uint64_t after_close = 0; ///< Of those, behind the close of the run. Never copied.
  std::uint64_t stale_completions = 0; ///< Completions of a capture of an old epoch. They release nothing.
  std::uint64_t late_copies = 0; ///< Copies that ran out of time and ended later: their credit came back then.
  std::uint64_t epochs      = 0; ///< Epochs of the ring the pool saw begin behind its first.
  std::uint32_t high_water  = 0; ///< The most captures that were open at once.
  std::uint32_t held_high_water = 0; ///< The most records the ring held at an admission or a publication.
  std::uint64_t lock_spins  = 0; ///< Times a thread found the lock of the pool taken.
};

class observer_pool
{
public:
  /// The ring and the copier are not owned and must outlive the pool. Throws input_error for a
  /// number of credits that is not the slot count of the ring, for no staging, and for a ring
  /// that cannot carry the largest estimate with the host block of a record.
  observer_pool(obs::producer& ring_, credit_copier& device_, const pool_config& config_);

  /// The record header of one opportunity, complete but for what a publication adds. Throws
  /// input_error for an estimate without an element and for more receive ports than a record names.
  static obs::record_header header_of(const opportunity& wanted, unsigned numerology, unsigned rx_ports);

  // ---- The thread of the radio unit.
  /// One credit or a counted drop, before the grid of the slot is handed over. True with a
  /// credit. It never waits, and a false leaves the dispatch of the grant as it is.
  bool admit(const opportunity& wanted) noexcept;
  /// Reads the control channel of the ring when the service period has passed: a consumer that
  /// attached, one that left. admit() calls it. It makes system calls.
  void service(bool now = false) noexcept;

  // ---- The threads of the receiver.
  /// The receiver's tap. Never waits, never throws, takes no lock.
  void on_estimate(const isac_estimate::producer_view& view) noexcept;
  /// The result of the decode of one grant arrived. A grant without an open capture is ignored.
  void complete(long grant) noexcept;

  // ---- The owner, around the run.
  /// The run closed: an estimate without a capture is counted as behind the close from here on.
  void close() noexcept { closing.store(true, std::memory_order_release); }
  /// Ends every open capture, waits for the copies in flight and takes every credit back.
  /// After the last decode, never inside one.
  void finish();

  const std::vector<observer_line>& account() const { return lines; }
  pool_counts                       counts() const;
  std::size_t                       credits() const { return config.credits; }
  const char*                       copy_stream() const { return device.stream_name(); }
  /// One du-observation/v1 line per admitted grant, in the order of the admissions.
  void write_lines(std::ostream& out, const std::string& run_id) const;

private:
  enum state_id : int { FREE = 0, ADMITTED = 1, TAPPING = 2, TAPPED = 3, RESOLVING = 4, READY = 5, FLYING = 6 };
  enum class verdict : std::uint8_t { none, submitted, refused, failed };

  struct entry {
    std::atomic<int>           state{FREE};
    std::atomic<std::uint64_t> key{0};
    std::uint32_t              generation = 0;
    std::size_t                line       = 0;
    std::uint64_t              ordinal    = 0;
    bool                       abandon    = false; ///< The epoch ended while a completion held the entry.
    obs::record_header         header;
    isac_estimate::expectation expected;
    std::size_t                elements = 0;
    // Written by the tap between TAPPING and TAPPED.
    verdict                       tap_verdict = verdict::none;
    const char*                   tap_reason  = "";
    isac_estimate::producer_view  view;
    std::int64_t                  t_tap_ns    = 0;
    std::int64_t                  t_submit_ns = 0;
    // Written by the completion that holds the entry.
    isac_estimate::copy_state     copied = isac_estimate::copy_state::pending;
    isac_estimate::payload_counts counted;
    std::int64_t                  t_resolve_ns  = 0;
    std::int64_t                  t_complete_ns = 0;
    std::uint32_t                 polls         = 0;
    std::int64_t                  t_admit_ns    = 0;
  };

  class guard;
  static std::uint64_t key_of(unsigned rnti, unsigned sfn, unsigned slot) noexcept;
  std::uint8_t*        staging_of(std::size_t credit) const noexcept { return config.staging + credit * config.max_payload_bytes; }
  std::uint8_t*        mask_of(std::size_t credit) noexcept { return masks.data() + credit * mask_bytes; }
  void                 await_tap(entry& item) noexcept;
  void                 end(entry& item, observation result, const char* reason) noexcept;
  void                 give_back(entry& item) noexcept;
  void                 settle() noexcept;
  void                 sweep(std::int64_t now) noexcept;
  void                 turn_epoch() noexcept;
  void                 publish(entry& item) noexcept;

  obs::producer&             ring;
  credit_copier&             device;
  pool_config                config;
  std::size_t                mask_bytes = 0;
  std::vector<entry>         entries;
  std::vector<std::uint8_t>  masks;       ///< Validity bits of each credit, set outside the lock.
  std::vector<observer_line> lines;       ///< Reserved before the run.
  std::vector<long>          line_of;     ///< Line of the pool for a line of the ledger, or -1.
  std::vector<std::uint32_t> by_ordinal;  ///< The credit of an ordinal that is not settled, modulo the credits.
  std::uint64_t              next_ordinal = 0; ///< The next credited capture to take.
  std::uint64_t              settled      = 0; ///< Every ordinal below is published or ended.
  std::uint64_t              epoch_seen   = 0;
  std::int64_t               served_ns    = 0;
  std::uint32_t              open_now     = 0;
  pool_counts                tally;
  std::atomic<std::uint64_t> seen_estimates{0};
  std::atomic<std::uint64_t> strays{0};
  std::atomic<std::uint64_t> strays_closed{0};
  mutable std::atomic<std::uint64_t> spins{0};
  std::atomic<bool>          closing{false};
  mutable std::atomic_flag   busy = ATOMIC_FLAG_INIT;
};

} // namespace isac_du
