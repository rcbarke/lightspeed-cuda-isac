// The scheduler's side of the grant binding (Sprint 5.1, selector du_grants). Part 1 of two.
//
// This is the part of the receiver side that moves with the L2. It stands where the DU-high
// hands the result of its scheduler to whatever is below it, reads every uplink scheduling
// descriptor, forms the identity of each grant and offers it to the ledger. It forwards every
// call unchanged and never waits.
//
// It includes no header of a PHY: the DU-high, its MAC result interface, the scheduler's result
// and the types of the RAN they are made of, and nothing else of OCUDU. A build of this part
// with the PHY headers removed from its include path succeeds, and the adapter build runs that
// build as a test. scheduler_symbols() lists every upstream symbol it uses with the file that
// declares it, so that the list can be compared with another branch of the L2 when one is pinned.
//
// ASCII only.

#pragma once

#include "du_runtime.h"
#include "ocudu/mac/mac_cell_result.h"
#include "ocudu/scheduler/result/sched_result.h"
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace isac_du {

/// Every upstream symbol the scheduler's side uses, with the file of the pinned source that declares it.
std::vector<std::pair<std::string, std::string>> scheduler_symbols();

/// The descriptor of one PUSCH grant of a cell, field by field from the scheduler's own.
descriptor read_grant(unsigned cell, ocudu::slot_point slot, const ocudu::ul_sched_info& grant);

/// Reads the uplink results of one cell and forwards every call.
class scheduler_cell_tap final : public ocudu::mac_cell_result_notifier
{
public:
  scheduler_cell_tap(session& run_, std::atomic<std::uint64_t>& calls_, unsigned cell_,
                     ocudu::mac_cell_result_notifier& real_) :
    run(run_), calls(calls_), cell(cell_), real(real_)
  {
  }

  void on_new_downlink_scheduler_results(const ocudu::mac_dl_sched_result& dl_res) override
  {
    real.on_new_downlink_scheduler_results(dl_res);
  }
  void on_new_downlink_data(const ocudu::mac_dl_data_result& dl_data) override { real.on_new_downlink_data(dl_data); }
  void on_new_uplink_scheduler_results(const ocudu::mac_ul_sched_result& ul_res) override;
  void on_cell_results_completion(ocudu::slot_point slot) override { real.on_cell_results_completion(slot); }

private:
  session&                         run;
  std::atomic<std::uint64_t>&      calls;
  unsigned                         cell;
  ocudu::mac_cell_result_notifier& real;
};

/// The MAC result notifier of a DU-high with one tap per cell.
class scheduler_tap final : public ocudu::mac_result_notifier
{
public:
  scheduler_tap(session& run_, ocudu::mac_result_notifier& real_);

  ocudu::mac_cell_result_notifier& get_cell(ocudu::du_cell_index_t cell_index) override;

private:
  session&                                         run;
  std::atomic<std::uint64_t>&                      calls;
  ocudu::mac_result_notifier&                      real;
  std::vector<std::unique_ptr<scheduler_cell_tap>> cells;
};

} // namespace isac_du
