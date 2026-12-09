// The ingress adapter at the upper-PHY grid (Sprint 5.4, selector split_profiles; built with Sprint 5.1).
//
// The first of the three ingress adapters: it serves the monolithic gNB, where no radio and no
// fronthaul lie between the DU and the grid. It stands between the radio unit and the upper PHY,
// on the interface by which a radio unit announces each received uplink symbol
// (ocudu::ru_uplink_plane_rx_symbol_notifier). The radio unit behind it is the dummy radio unit
// of the pinned source, which gives the DU its timing and hands back the grid of each uplink
// slot as it got it. This adapter writes the stored grid of the slot into that grid before the
// first symbol of the slot is announced, through the writer of the grid, as a radio does. The
// receiver is not changed and does not know.
//
// The grid of an uplink slot is owned by the uplink processor of the upper PHY: it lends the
// grid to the radio unit with the uplink request of the slot, and reads it when the last symbol
// of an allocation is announced. Between the two the grid belongs to this side.
//
// Order inside a slot, on the thread of the radio unit:
//   1. the feed asks the ledger for the admitted grants of the slot, under a new generation
//   2. every symbol of every receive port is written: the stimulus, or zeros
//   3. the grants are marked dispatched, and the capture of the receiver's estimate is opened
//   4. the symbol is announced to the upper PHY
// A decode can start only inside step 4, so a result never arrives for a grant that is not
// dispatched, and an estimate never arrives for a capture that is not open.
//
// ASCII only.

#include "du_runtime.h"
#include "ingress_core.h"
#include "ocudu/phy/support/prach_buffer_context.h"
#include "ocudu/phy/support/resource_grid_reader.h"
#include "ocudu/phy/support/resource_grid_writer.h"
#include "ocudu/phy/support/shared_resource_grid.h"
#include "ocudu/ru/ru_uplink_plane.h"
#include <memory>

namespace isac_du {

namespace {

constexpr const char* SEAM_REFUSED = "ingress_grid_refused";

class grid_symbol_source final : public ocudu::ru_uplink_plane_rx_symbol_notifier
{
public:
  grid_symbol_source(session& run_, ocudu::ru_uplink_plane_rx_symbol_notifier& real_) :
    run(run_),
    calls(run_.seam(SEAM_INGRESS, "ocudu::flexible_o_du_factory::create_radio_unit")),
    refused(run_.seam(SEAM_REFUSED, "ocudu::resource_grid_reader")),
    real(real_)
  {
  }

  void on_new_uplink_symbol(const ocudu::ru_uplink_rx_symbol_context& context, const ocudu::shared_resource_grid& grid,
                            bool is_valid) override
  {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (context.sector < run.plan().cells && context.slot.valid()) {
      isac_ingress::slot_feed& feed = run.feed(context.sector);
      slot_id                  slot;
      slot.numerology = context.slot.numerology();
      slot.sfn        = context.slot.sfn();
      slot.slot       = context.slot.slot_index();
      if (feed.begin(slot, context.symbol_id, is_valid && grid.is_valid(), now_ns())) {
        const isac_ingress::carrier&       shape  = run.store().shape();
        const ocudu::resource_grid_reader& reader = grid.get_reader();
        // A grid of another size than the plan names is not written: the run then shows its
        // decodes as failures, and the report says why.
        if (reader.get_nof_ports() == shape.rx_ports && reader.get_nof_subc() == shape.subcarriers &&
            reader.get_nof_symbols() >= shape.symbols) {
          ocudu::resource_grid_writer& writer = grid.get_writer();
          isac_ingress::segment        found[MAX_GRANTS_PER_SLOT + 1];
          for (unsigned port = 0; port != shape.rx_ports; ++port) {
            for (unsigned symbol = 0; symbol != shape.symbols; ++symbol) {
              const std::size_t count = feed.segments(port, symbol, found, MAX_GRANTS_PER_SLOT + 1);
              for (std::size_t item = 0; item != count; ++item) {
                writer.put(port, symbol, found[item].first_subcarrier,
                           ocudu::span<const ocudu::cf_t>(found[item].values, found[item].count));
              }
            }
          }
        } else {
          refused.fetch_add(1, std::memory_order_relaxed);
        }
        long              lines[MAX_GRANTS_PER_SLOT];
        const std::size_t started = feed.dispatch(now_ns(), lines, MAX_GRANTS_PER_SLOT);
        if (started != 0) {
          expect_estimates(context.sector, lines, started, feed.generation());
        }
      }
    }
    real.on_new_uplink_symbol(context, grid, is_valid);
  }

  void on_new_prach_window_data(const ocudu::prach_buffer_context& context, ocudu::shared_prach_buffer buffer) override
  {
    real.on_new_prach_window_data(context, std::move(buffer));
  }

private:
  session&                                   run;
  std::atomic<std::uint64_t>&                calls;
  std::atomic<std::uint64_t>&                refused;
  ocudu::ru_uplink_plane_rx_symbol_notifier& real;
};

std::unique_ptr<grid_symbol_source> source;

} // namespace

ocudu::ru_uplink_plane_rx_symbol_notifier& bind_ingress(ocudu::ru_uplink_plane_rx_symbol_notifier& real)
{
  session* run = active_session();
  if (run == nullptr) {
    return real;
  }
  if (source) {
    throw state_error("the ingress of this process is bound already: one radio unit per run");
  }
  source.reset(new grid_symbol_source(*run, real));
  run->installed(SEAM_INGRESS);
  return *source;
}

} // namespace isac_du
