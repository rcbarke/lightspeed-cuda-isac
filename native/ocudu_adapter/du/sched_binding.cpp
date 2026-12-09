// The scheduler's side of the grant binding (Sprint 5.1, selector du_grants). See sched_binding.h.
// No header of a PHY. ASCII only.

#include "sched_binding.h"

namespace isac_du {

std::vector<std::pair<std::string, std::string>> scheduler_symbols()
{
  return {
      {"ocudu::odu::make_du_high", "include/ocudu/du/du_high/du_high_factory.h"},
      {"ocudu::odu::du_high_dependencies", "include/ocudu/du/du_high/du_high_configuration.h"},
      {"ocudu::mac_result_notifier", "include/ocudu/mac/mac_cell_result.h"},
      {"ocudu::mac_cell_result_notifier", "include/ocudu/mac/mac_cell_result.h"},
      {"ocudu::mac_ul_sched_result", "include/ocudu/mac/mac_cell_result.h"},
      {"ocudu::ul_sched_result", "include/ocudu/scheduler/result/sched_result.h"},
      {"ocudu::ul_sched_info", "include/ocudu/scheduler/result/pusch_info.h"},
      {"ocudu::pusch_information", "include/ocudu/scheduler/result/pusch_info.h"},
      {"ocudu::dmrs_information", "include/ocudu/scheduler/result/dmrs_info.h"},
      {"ocudu::vrb_alloc", "include/ocudu/scheduler/result/vrb_alloc.h"},
      {"ocudu::bwp_configuration", "include/ocudu/ran/bwp/bwp_configuration.h"},
      {"ocudu::slot_point", "include/ocudu/ran/slot_point.h"},
      {"ocudu::pusch_mcs_table", "include/ocudu/ran/pusch/pusch_mcs.h"},
      {"ocudu::sch_mcs_index", "include/ocudu/ran/sch/sch_mcs.h"},
      {"ocudu::harq_id_t", "include/ocudu/ran/harq_id.h"},
      {"ocudu::rnti_t", "include/ocudu/ran/rnti.h"},
      {"ocudu::du_cell_index_t", "include/ocudu/ran/du_types.h"},
  };
}

descriptor read_grant(unsigned cell, ocudu::slot_point slot, const ocudu::ul_sched_info& grant)
{
  const ocudu::pusch_information& pusch = grant.pusch_cfg;
  descriptor                      found;
  found.cell            = cell;
  found.rnti            = ocudu::to_value(pusch.rnti);
  found.ue_index        = static_cast<unsigned>(grant.context.ue_index);
  found.slot.numerology = slot.numerology();
  found.slot.sfn        = slot.sfn();
  found.slot.slot       = slot.slot_index();
  if (pusch.bwp_cfg != nullptr) {
    found.bwp_start = pusch.bwp_cfg->crbs.start();
    found.bwp_size  = pusch.bwp_cfg->crbs.length();
  }
  if (pusch.rbs.is_type1()) {
    found.prb_start  = pusch.rbs.type1().start();
    found.prb_count  = pusch.rbs.type1().length();
    found.contiguous = true;
  } else {
    // Allocation type 0 names groups of blocks. No member of a declared set is one.
    found.contiguous = false;
  }
  found.symbol_start = pusch.symbols.start();
  found.symbol_count = pusch.symbols.length();
  switch (pusch.mcs_table) {
    case ocudu::pusch_mcs_table::qam64:
      found.table = mcs_table::qam64;
      break;
    case ocudu::pusch_mcs_table::qam256:
      found.table = mcs_table::qam256;
      break;
    case ocudu::pusch_mcs_table::qam64LowSe:
      found.table = mcs_table::qam64_low_se;
      break;
    default:
      found.table = mcs_table::other;
      break;
  }
  found.mcs_index           = pusch.mcs_index.value();
  found.rv                  = pusch.rv_index;
  found.new_data            = pusch.new_data;
  found.harq_id             = static_cast<unsigned>(pusch.harq_id);
  found.tbs_bytes           = static_cast<unsigned>(pusch.tb_size_bytes.value());
  found.layers              = pusch.nof_layers;
  found.dmrs_type           = pusch.dmrs.config_type == ocudu::dmrs_config_type::type1 ? 1U : 2U;
  found.dmrs_symbol_mask    = static_cast<std::uint32_t>(pusch.dmrs.dmrs_symb_pos.to_uint64());
  found.dmrs_cdm_groups     = pusch.dmrs.num_dmrs_cdm_grps_no_data;
  found.dmrs_scrambling_id  = pusch.dmrs.dmrs_scrambling_id;
  found.n_scid              = pusch.dmrs.n_scid ? 1U : 0U;
  found.n_id                = pusch.n_id;
  found.uci                 = grant.uci.has_value();
  found.transform_precoding = pusch.transform_precoding;
  found.frequency_hopping   = pusch.intra_slot_freq_hopping;
  found.k2                  = grant.context.k2;
  found.nof_retxs           = grant.context.nof_retxs;
  return found;
}

void scheduler_cell_tap::on_new_uplink_scheduler_results(const ocudu::mac_ul_sched_result& ul_res)
{
  calls.fetch_add(1, std::memory_order_relaxed);
  if (ul_res.slot.valid()) {
    slot_id slot;
    slot.numerology = ul_res.slot.numerology();
    slot.sfn        = ul_res.slot.sfn();
    slot.slot       = ul_res.slot.slot_index();
    descriptor  grants[MAX_GRANTS_PER_SLOT];
    std::size_t count = 0;
    // The MAC notifies a null result when it could not compute one for the slot.
    if (ul_res.ul_res != nullptr) {
      for (const ocudu::ul_sched_info& grant : ul_res.ul_res->puschs) {
        if (count == MAX_GRANTS_PER_SLOT) {
          break;
        }
        grants[count++] = read_grant(cell, ul_res.slot, grant);
      }
    }
    run.on_uplink_result(slot, grants, count, now_ns());
  }
  real.on_new_uplink_scheduler_results(ul_res);
}

scheduler_tap::scheduler_tap(session& run_, ocudu::mac_result_notifier& real_) :
  run(run_), calls(run_.seam(SEAM_SCHEDULER, "ocudu::odu::make_du_high")), real(real_)
{
  // One tap per cell the plan serves, made before the DU runs: get_cell is called from the DU's threads.
  for (unsigned cell = 0; cell != run.plan().cells; ++cell) {
    cells.emplace_back(new scheduler_cell_tap(run, calls, cell, real.get_cell(ocudu::to_du_cell_index(cell))));
  }
}

ocudu::mac_cell_result_notifier& scheduler_tap::get_cell(ocudu::du_cell_index_t cell_index)
{
  const std::size_t cell = static_cast<std::size_t>(cell_index);
  if (cell < cells.size()) {
    return *cells[cell];
  }
  // A cell the plan does not serve is not followed.
  return real.get_cell(cell_index);
}

namespace {

std::unique_ptr<scheduler_tap> bound;

} // namespace

ocudu::mac_result_notifier& bind_scheduler(ocudu::mac_result_notifier& real)
{
  session* run = active_session();
  if (run == nullptr) {
    return real;
  }
  if (bound) {
    throw state_error("the scheduler of this process is bound already: one DU-high per run");
  }
  bound.reset(new scheduler_tap(*run, real));
  run->declare_symbols(scheduler_symbols());
  run->installed(SEAM_SCHEDULER);
  return *bound;
}

} // namespace isac_du
