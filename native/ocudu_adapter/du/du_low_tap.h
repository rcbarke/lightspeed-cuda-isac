// The DU low of the pinned source, with the receiver's side of the grant binding in the one
// connection its upper PHY accepts (Sprint 5.1, selector du_grants). Part 2 of two.
//
// Why this exists. The upper PHY of the pinned source reports what it decoded to one notifier,
// and it accepts that notifier once: upper_phy::set_rx_results_notifier ends in
// upper_phy_rx_results_notifier_wrapper::connect, which is a fatal error when a notifier is
// connected already ("Results notifier already configured."). The pinned source makes that one
// connection itself, in the constructor of its O-DU low. A second connection after the O-DU low
// was made therefore stops the process, and that is what the first run of this binding did.
//
// What it does. ocudu::odu::make_du_low returns the DU low that the O-DU low is then built
// around. The executable of the adapter is linked with the option --wrap for that function
// (phy_handoff.cpp), and what it hands on is the DU low below: the DU low of the pinned source
// behind its own interface, ocudu::odu::du_low, with the upper PHY of every cell behind its own
// interface, ocudu::upper_phy. Every call is forwarded as it is. The one exception is
// set_rx_results_notifier: the notifier the pinned source wants connected is given to a binder,
// and what the binder returns is connected in its place. So the pinned source still makes one
// connection per cell, at the place and at the time it always did, and the receiver's side is
// in it. Nothing here calls set_rx_results_notifier a second time.
//
// Both classes use the public headers of the pinned source alone. A pure virtual function that
// the pinned source adds to either interface stops the build of this file, which is the wanted
// outcome: the interface changed and this file must follow it.
//
// ASCII only.

#pragma once

#include "ocudu/du/du_low/du_low.h"
#include "ocudu/phy/upper/upper_phy.h"
#include <memory>
#include <utility>
#include <vector>

namespace isac_du {

/// Given the notifier that the pinned source connects for one cell, returns the one to connect.
using results_binder = ocudu::upper_phy_rx_results_notifier& (*)(unsigned cell, ocudu::upper_phy_rx_results_notifier&);

/// The upper PHY of one cell. Everything is the pinned upper PHY's; its results pass the binder.
class tapped_upper_phy final : public ocudu::upper_phy
{
public:
  tapped_upper_phy(ocudu::upper_phy& real_, unsigned cell_, results_binder bind_) :
    real(real_), cell(cell_), bind(bind_)
  {
  }

  ocudu::upper_phy_operation_controller& get_operation_controller() override { return real.get_operation_controller(); }
  ocudu::upper_phy_rx_symbol_handler&    get_rx_symbol_handler() override { return real.get_rx_symbol_handler(); }
  ocudu::upper_phy_timing_handler&       get_timing_handler() override { return real.get_timing_handler(); }
  ocudu::upper_phy_error_handler&        get_error_handler() override { return real.get_error_handler(); }
  ocudu::downlink_processor_pool& get_downlink_processor_pool() override { return real.get_downlink_processor_pool(); }
  ocudu::resource_grid_pool&      get_downlink_resource_grid_pool() override
  {
    return real.get_downlink_resource_grid_pool();
  }
  ocudu::uplink_request_processor& get_uplink_request_processor() override
  {
    return real.get_uplink_request_processor();
  }
  ocudu::uplink_pdu_slot_repository_pool& get_uplink_pdu_slot_repository() override
  {
    return real.get_uplink_pdu_slot_repository();
  }
  ocudu::upper_phy_metrics_collector*  get_metrics_collector() override { return real.get_metrics_collector(); }
  const ocudu::downlink_pdu_validator& get_downlink_pdu_validator() const override
  {
    return real.get_downlink_pdu_validator();
  }
  const ocudu::uplink_pdu_validator& get_uplink_pdu_validator() const override
  {
    return real.get_uplink_pdu_validator();
  }
  void set_timing_notifier(ocudu::upper_phy_timing_notifier& notifier) override { real.set_timing_notifier(notifier); }
  void set_error_notifier(ocudu::upper_phy_error_notifier& notifier) override { real.set_error_notifier(notifier); }
  void stop() override { real.stop(); }

  /// The one connection of this cell. The pinned upper PHY accepts no second one.
  void set_rx_results_notifier(ocudu::upper_phy_rx_results_notifier& notifier) override
  {
    ++connected;
    real.set_rx_results_notifier(bind(cell, notifier));
  }

  /// How often the pinned source connected this cell: one, once the O-DU low is made.
  unsigned connections() const noexcept { return connected; }

private:
  ocudu::upper_phy& real;
  unsigned          cell;
  results_binder    bind;
  unsigned          connected = 0;
};

/// The DU low of the pinned source, handing out the upper PHYs above.
class tapped_du_low final : public ocudu::odu::du_low
{
public:
  tapped_du_low(std::unique_ptr<ocudu::odu::du_low> real_, unsigned nof_cells, results_binder bind) :
    real(std::move(real_))
  {
    cells.reserve(nof_cells);
    for (unsigned cell = 0; cell != nof_cells; ++cell) {
      cells.emplace_back(new tapped_upper_phy(real->get_upper_phy(cell), cell, bind));
    }
  }

  ocudu::du_operation_controller& get_operation_controller() override { return real->get_operation_controller(); }

  ocudu::upper_phy& get_upper_phy(unsigned cell_id) override
  {
    if (cell_id < cells.size()) {
      return *cells[cell_id];
    }
    return real->get_upper_phy(cell_id);
  }

  ocudu::odu::du_low_metrics_collector* get_metrics_collector() override { return real->get_metrics_collector(); }

  /// How often the pinned source connected one cell.
  unsigned connections(unsigned cell_id) const noexcept
  {
    return cell_id < cells.size() ? cells[cell_id]->connections() : 0;
  }

private:
  std::unique_ptr<ocudu::odu::du_low>            real;
  std::vector<std::unique_ptr<tapped_upper_phy>> cells;
};

} // namespace isac_du
