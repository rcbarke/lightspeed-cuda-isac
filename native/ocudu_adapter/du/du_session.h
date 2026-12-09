// One run of a DU with its grants bound (Sprint 5.1, selector du_grants). Host-free core.
//
// A session is everything the adapter holds for one launch of a DU: the declared grant set with
// the original transport blocks, the stimulus store, the ledger and one feed per sector. It is
// built from a plan before the DU starts, and it writes the records of the run after the DU has
// stopped. Between the two it only forwards: the scheduler's side offers grants, the ingress
// asks its feed, the receiver's side completes.
//
// The plan, du-plan/v1, is written offline by ocudu_cuda_isac.episodes.du_grants. It names the
// run, the cell, the members of the declared set with the hash of each transport block, the
// stimulus entries with the hash of each grid, the order in which the entries are handed to the
// admitted grants, the number of grants after which the run closes, and the tap. Every file is
// bound by its hash here, before the first slot. The reader of the JSON file is du_plan.h.
//
// What a run leaves in its output directory, written after the DU has stopped:
//   grants.jsonl      one du-grant/v1 line per offered grant
//   radio.jsonl       one du-radio/v1 line per offered grant, in the same order, under the same key
//   decoded/NNNN.bin  the decoded blocks that were kept, by the position that radio.jsonl names
//   du_run.json       the du-run/v1 report: what the ledger and the feeds counted, what the plan
//                     bound, which side of the DU was reached and what the tap did
//
// No file is opened, no hash is taken and no text is formatted between the constructor and
// write().
//
// This file includes the grant binding core and the ingress core, and nothing of OCUDU. ASCII only.

#pragma once

#include "grant_core.h"
#include "ingress_core.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace isac_du {

constexpr const char* PLAN_SCHEMA  = "du-plan/v1";
constexpr const char* TAP_NONE     = "none";
constexpr const char* TAP_O3       = "o3";
constexpr const char* GRANTS_FILE  = "grants.jsonl";
constexpr const char* RADIO_FILE   = "radio.jsonl";
constexpr const char* REPORT_FILE  = "du_run.json";
constexpr const char* DECODED_DIR  = "decoded";

struct file_ref {
  std::string path;
  std::string sha256; ///< The hash that binds the file. Empty: nothing binds it, and the plan is refused.
};

struct plan_member {
  member   item; ///< Without its transport block: the session reads it from tb.
  file_ref tb;
};

struct plan_stimulus {
  isac_ingress::stimulus_entry entry;
  std::vector<file_ref>        grids; ///< One per member, in the order of the members.
};

struct tap_plan {
  std::string mode        = TAP_NONE; ///< "none": the control without an observer. "o3": the receiver's own estimate.
  std::string copy_stream = "producer";
  unsigned    timeout_us  = 2000;
  std::size_t keep        = 0; ///< Estimates that are kept for the archive.
};

struct session_plan {
  std::string           run_id;
  std::string           arm;
  std::string           output_dir;
  unsigned              cells = 1;
  isac_ingress::carrier grid;
  ledger_config         book;
  std::size_t           stop_after_grants = 0; ///< The run closes when this many grants were offered. 0: it never does.
  std::vector<plan_member>   members;
  std::vector<plan_stimulus> stimuli;
  std::vector<std::string>   order; ///< Stimulus identifiers, handed to the admitted grants in turn.
  tap_plan                   tap;
};

/// One interposer of the adapter in the DU, with what it saw.
struct seam_report {
  std::string   name;
  std::string   symbol; ///< The upstream function or interface it stands at.
  bool          installed = false;
  std::uint64_t calls     = 0;
};

/// What the tap did, in the words of the capture core. The receiver's side fills it.
struct tap_report {
  std::string   mode = TAP_NONE;
  std::string   copy_stream;
  std::uint64_t expected   = 0; ///< Decodes a capture was opened for.
  std::uint64_t captured   = 0;
  std::uint64_t absent     = 0; ///< Decodes for which the receiver reported no estimate: it ran the host path.
  std::uint64_t refused    = 0;
  std::uint64_t failed     = 0;
  std::uint64_t skipped    = 0; ///< Decodes that found the capture of the decode before them still open.
  std::uint64_t unexpected = 0; ///< Estimates of PDUs that no capture was open for. None is copied.
  std::uint64_t kept       = 0;
  std::string   note;
};

class session
{
public:
  /// Reads every transport block and every grid and binds each by its hash. Throws input_error
  /// for a plan that names no run, no member, no stimulus or no output directory, for a file
  /// that is not bound, and for everything the set, the store and the ledger refuse.
  explicit session(const session_plan& plan_);

  const session_plan&                 plan() const { return described; }
  ledger&                             book() { return *account; }
  const isac_ingress::stimulus_store& store() const { return *grids; }
  isac_ingress::slot_feed&            feed(unsigned cell) { return *feeds.at(cell); }
  bool                                tapped() const { return described.tap.mode != TAP_NONE; }

  /// The scheduler's side: one uplink result with its grants. When the declared number of grants
  /// was offered, the ledger is closed and the stop callback is called once, from this thread.
  void on_uplink_result(const slot_id& slot, const descriptor* grants, std::size_t count, std::int64_t t_ns) noexcept;
  /// Called once when the run closes. The owner asks its application to stop.
  void on_stop(std::function<void()> callback) { stop = std::move(callback); }
  bool closing() const noexcept { return account->closed(); }

  /// A seam of the adapter, registered before the run and counted during it.
  std::atomic<std::uint64_t>& seam(const std::string& name, const std::string& symbol);
  void                        installed(const std::string& name);
  tap_report&                 tap() { return tapping; }
  /// The upstream symbols the scheduler's side reads, each with the file that declares it.
  void declare_symbols(std::vector<std::pair<std::string, std::string>> symbols) { upstream = std::move(symbols); }

  /// Ends every open grant and writes the records into the output directory, which must exist
  /// and must not hold a result. Throws input_error otherwise.
  void write(std::int64_t t_ns);

private:
  struct seam_state {
    seam_report                report;
    std::atomic<std::uint64_t> calls{0};
  };

  session_plan                                  described;
  grant_set                                     set;
  std::unique_ptr<isac_ingress::stimulus_store> grids;
  std::unique_ptr<ledger>                       account;
  std::atomic<std::uint64_t>                    generations{0};
  std::vector<std::unique_ptr<isac_ingress::slot_feed>> feeds;
  std::vector<std::unique_ptr<seam_state>>      seams;
  tap_report                                    tapping;
  std::vector<std::pair<std::string, std::string>> upstream;
  std::function<void()>                         stop;
  std::atomic<bool>                             stopped{false};
  bool                                          written = false;
};

} // namespace isac_du
