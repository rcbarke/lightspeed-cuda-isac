// The two factors that force a sensor to overlap a receiver on one device (workshop step I-05,
// selector memory_paths; a pass of Sprint 5.5).
//
// In every arm of the demonstration a window closes with the last uplink slot of its period, so
// the one submission of a window falls into the slack behind its burst and meets no decode. This
// core holds what the study adds to make the two clients overlap, each factor varied alone:
//
//   window_phase  a window of consecutive uplink slots ends at another slot of a burst than the
//                 last one, so that its submission is followed by the decode of the next slot.
//                 The plan of the demonstration is not changed for it: the plan reads the slots
//                 of one period, as the specification of its artifact names them, and this core
//                 shows it every record under the slot that a window of the asked phase gives
//                 it. The record itself is not touched: the header is copied, and the copy names
//                 the shown slot with the two sample times of that slot.
//   sensor_load   the plan is submitted more than once per window. After the decision of a
//                 window is collected, the records of that window are offered to the plan again
//                 and submitted again, one submission behind the other, and the credits of the
//                 carrier return when the last one has completed.
//
// The loop keeps the rules of the sensor loop of Sprint 3.6 for everything else: it holds the
// records of an open window in place, it reads every published record before it submits and
// never works through a backlog, it closes a window that can no longer complete, and it
// allocates, formats and writes nothing while records arrive.
//
// Every submission leaves one line with its marks on the host's monotonic clock, from which the
// overlap with the decodes of a receiver is measured and not assumed. A line of a window whose
// phase is the one of the demonstration, first submission, is the decision of that window. Every
// other line carries the label load_only: it states what the sensor costs and nothing about
// detection.
//
// This core is host-free: it includes the public header of the sensing core for its plain
// structures, the record definition of the ring and the time rules of the core, and links none
// of them. The plan is behind the interface chain, which sense_overlap.cpp binds to a plan of the
// core and the unit target to a double. ASCII only.

#pragma once

#include "core/record.h"
#include "sense_core/sense_core.h"
#include "sensor_loop.h"
#include <cstdint>
#include <string>
#include <vector>

namespace overlap {

constexpr std::uint32_t MAX_SLOTS = SENSE_MAX_WINDOW_RECORDS;
constexpr std::uint32_t MAX_LOAD  = 64;
constexpr const char    SUBMISSION_SCHEMA[] = "sense-overlap-submission/v1";
constexpr const char    LABEL_WINDOW[]      = "window";
constexpr const char    LABEL_LOAD_ONLY[]   = "load_only";

/// The window that the plan reads, and the slot of a burst at which a window of the study ends.
struct window_rule {
  std::uint32_t period_slots     = 0;
  std::uint32_t slots[MAX_SLOTS] = {0, 0, 0, 0, 0, 0, 0, 0}; ///< Of one period, rising: the uplink slots of a burst.
  std::uint32_t need             = 0;                        ///< Slots of one window.
  std::uint32_t ends_at          = 0; ///< 0: the first slot of a burst. need - 1: the last, as in the demonstration.
  int           mu               = 0; ///< Numerology of the cell.
};

/// Why a rule names no window, or an empty text.
std::string check(const window_rule& rule);

/// By how many uplink slots the windows of a rule lie ahead of those of the demonstration.
inline std::uint32_t shift_of(const window_rule& rule)
{
  return rule.need - 1 - rule.ends_at;
}

/// The name of a phase: first, second, third and so on by the slot of a burst at which a window ends.
const char* phase_name(std::uint32_t ends_at);
/// The slot index of a phase name, or MAX_SLOTS for a name that is none.
std::uint32_t phase_of(const std::string& name);

/// The slot under which a record is shown to the plan. False: its slot is none of a burst, and
/// the plan is shown the record as it is.
bool shown_slot(const window_rule& rule, std::uint64_t absolute_slot, std::uint64_t& shown, std::uint32_t& index);

/// Rewrites the copy of a header for the plan: the shown slot and the sample times of that slot.
/// Returns false and changes nothing where the slot is none of a burst, where the phase is the
/// one of the demonstration, or where the sample times of the record are not those of its own
/// slot: the plan then refuses the record as it would have.
bool show(const window_rule& rule, obs::record_header& header);

/// The plan, as the loop needs it. sense_overlap.cpp binds it to a plan of the sensing core.
class chain
{
public:
  virtual ~chain() = default;
  virtual sense_status  offer(const sense_view& view, sense_answer answers[2], std::uint32_t& count) = 0;
  virtual bool          ready()                                                                      = 0;
  virtual std::uint32_t held(std::uint64_t& oldest_sequence)                                         = 0;
  virtual sense_status  submit()                                                                     = 0;
  virtual bool          poll()                                                                       = 0;
  virtual sense_status  collect(sense_decision& decision)                                            = 0;
  virtual sense_status  close_open(sense_answer& answer)                                             = 0;
};

struct loop_options {
  std::uint32_t load    = 1;           ///< Submissions of the plan per window.
  std::int64_t  poll_ns = 20000000;    ///< How long one next() may wait.
  std::int64_t  idle_ns = 30000000000; ///< Give up when no record arrived for this long.
  std::int64_t  open_ns = 20000000;    ///< Close a window that is filling when its carrier was silent this long. 0: never.
  std::size_t   lines   = 65536;       ///< Submissions to keep.
  sense_clock   clock       = nullptr;
  void*         clock_owner = nullptr;
};

/// One submission of the plan, as plain data.
struct submission {
  std::uint64_t window = 0;         ///< Ordinal of its window among the windows that were submitted.
  std::uint32_t repeat = 0, of = 0; ///< Which submission of its window, from 0, and how many the window has.
  std::uint64_t epoch = 0, episode = 0;
  std::uint32_t records = 0;
  std::uint64_t sequence[MAX_SLOTS]    = {0, 0, 0, 0, 0, 0, 0, 0};
  std::uint64_t opportunity[MAX_SLOTS] = {0, 0, 0, 0, 0, 0, 0, 0};
  std::uint64_t slot[MAX_SLOTS]        = {0, 0, 0, 0, 0, 0, 0, 0}; ///< As the record names it.
  std::uint64_t shown[MAX_SLOTS]       = {0, 0, 0, 0, 0, 0, 0, 0}; ///< As the plan was shown it.
  std::int64_t  t_ready_ns = 0, t_publish_ns = 0, t_notify_ns = 0, t_submit_ns = 0, t_ingest_ns = 0, t_kernels_ns = 0,
                t_engine_ns = 0, t_decision_ns = 0;
  std::int32_t  status = 0; ///< sense_decision_status.
  std::int32_t  late   = 0;
  float         logit   = 0.0f;
  std::int32_t  present = 0;
  std::uint32_t valid = 0, elements = 0;
};

struct loop_counters {
  std::uint64_t read = 0, stale_reads = 0, shown = 0;
  std::uint64_t filling = 0, gap = 0, invalid = 0, rejected = 0, ready = 0, stale_skipped = 0;
  std::uint64_t windows = 0;        ///< Windows that were submitted.
  std::uint64_t submissions = 0;    ///< Submissions of all of them.
  std::uint64_t repeats = 0;        ///< Of those, the ones behind the first of a window.
  std::uint64_t repeats_cut = 0;    ///< Repeats that did not run: the window was stale, or the plan did not take it again.
  std::uint64_t lines_not_kept = 0;
  std::uint64_t closed_open = 0;
  std::int64_t  first_record_ns = 0, last_record_ns = 0;
  bool          closed = false, idle = false;
};

class sensor
{
public:
  /// Allocates everything the loop will keep. The chain is warm and the source not attached yet.
  sensor(chain& plan, const window_rule& rule, const loop_options& options);

  /// Runs until the source says that no record follows, or was idle for too long. Returns
  /// SENSE_OK, or the status of a refusal of the plan.
  sense_status run(sense::record_source& source);

  const std::vector<submission>& lines() const { return kept; }
  std::size_t                    count() const { return kept_lines; }
  const loop_counters&           counters() const { return counts; }
  const window_rule&             rule() const { return window; }

  /// One line of submissions.jsonl, after the last record.
  std::string line_json(std::size_t number) const;

private:
  struct held_record {
    sense_view         view;   ///< As the source gave it, with the notification time.
    obs::record_header header; ///< As the plan is shown it.
    std::uint64_t      slot  = 0;     ///< As the record names it.
    bool               shown = false; ///< The plan is shown the copy of the header and not the record's own.
    bool               used  = false;
  };

  std::int64_t now() const;
  void         keep(const sense_decision& decision, std::uint32_t repeat);
  bool         count_answers(const sense_answer* answers, std::uint32_t count);
  void         release(sense::record_source& source);
  sense_status decide(sense::record_source& source);
  sense_status once(sense_decision& decision);

  chain&                  plan;
  window_rule             window;
  loop_options            options;
  held_record             filling[MAX_SLOTS]; ///< The records of the window that is filling, by their place in it.
  held_record             held[MAX_SLOTS];    ///< The records of the complete window that the plan holds as ready.
  std::vector<submission> kept;
  std::size_t             kept_lines = 0;
  loop_counters           counts;
};

} // namespace overlap
