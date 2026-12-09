// The adapter inside a DU process (Sprint 5.1, selector du_grants).
//
// One DU process serves one run. The application unit of the adapter (replay_unit.cpp) starts
// the runtime when the environment names a plan, before the DU is built, and ends it after the
// DU has stopped. In between, three seams of the adapter ask for the session of the process:
//
//   the scheduler's side   bind_scheduler, called where the DU-high is made (du_high_wrap.cpp).
//                          It reads the scheduler's result. It includes no header of a PHY and
//                          moves with the L2.
//   the receiver's side    bind_receiver, called in the one connection that the O-DU low of
//                          the pinned source makes for the results of a cell, through the DU
//                          low the adapter hands on where the DU low is made (phy_handoff.cpp,
//                          du_low_tap.h). It reads what the upper PHY decoded and owns the
//                          capture of the receiver's estimate. It stays with the PHY.
//   the ingress            bind_ingress, called where the radio unit is made (replay_unit.cpp
//                          through ingress/upper_phy_grid.cpp).
//
// A fourth seam binds nothing. du_gnb links one source of the pinned scheduler with a correction
// (pin/, sched_attach_hook.h): a UE whose configuration was confirmed before its contention
// resolution was acknowledged is added to its slices at that acknowledgement, where the pinned
// source leaves it in no slice and never schedules it again. The test mode of the DU-high
// produces that order, so without the correction a launch serves its test UE or does not,
// by the slot in which the UE was created. The seam says whether the corrected object is in
// this executable and how often the correction acted.
//
// A process whose environment names no plan has no session. Every seam then returns what it was
// given, and the executable is the gNB of the pinned source with nothing between its parts
// but that correction.
//
// This header names the upstream interfaces by declaration only, so that the scheduler's side
// can include it without a header of the PHY. ASCII only.

#pragma once

#include "du_session.h"
#include <string>

namespace ocudu {
class mac_result_notifier;
class upper_phy_rx_results_notifier;
class ru_uplink_plane_rx_symbol_notifier;
} // namespace ocudu

namespace isac_du {

/// The environment variable that names the du-plan/v1 file of the run.
constexpr const char* PLAN_VARIABLE = "ISAC_DU_PLAN";

constexpr const char* SEAM_SCHEDULER = "scheduler";
constexpr const char* SEAM_RECEIVER  = "receiver";
constexpr const char* SEAM_INGRESS   = "ingress";
constexpr const char* SEAM_TAP       = "estimate_tap";
constexpr const char* SEAM_ATTACH    = "scheduler_attach";

/// Starts the runtime from the plan the environment names. Returns false when it names none.
/// Throws input_error for a plan that is refused: the caller then starts no DU.
bool start_runtime();
/// The session of this process, or null.
session* active_session() noexcept;
/// Ends the run: every open grant ends, and the records are written. After the DU has stopped.
void finish_runtime();
/// Host monotonic time in nanoseconds, the clock of every record of the adapter.
std::int64_t now_ns() noexcept;

/// The scheduler's side. Returns a notifier that reads every uplink result and forwards
/// everything to the given one, or the given one when the process has no session.
ocudu::mac_result_notifier& bind_scheduler(ocudu::mac_result_notifier& real);

/// The receiver's side of one cell. Returns a notifier that reads every PUSCH result and
/// forwards everything to the given one, or the given one when the process has no session.
/// What it returns is what the pinned source connects to its upper PHY, once: the upper PHY
/// accepts no second connection, so nothing may connect what this returns a second time.
ocudu::upper_phy_rx_results_notifier& bind_receiver(unsigned cell, ocudu::upper_phy_rx_results_notifier& real);
/// Opens the capture of the receiver's estimate for the dispatched grants of a slot. Called by
/// the ingress, on the thread of the radio unit, before the first symbol of the slot is handed over.
void expect_estimates(unsigned cell, const long* lines, std::size_t count, std::uint64_t generation) noexcept;
/// Writes what the receiver's side kept, after the DU has stopped and before the session writes.
void finish_receiver();

/// The ingress. Returns a notifier that fills the grid of every slot before its first symbol is
/// handed to the given one, or the given one when the process has no session.
ocudu::ru_uplink_plane_rx_symbol_notifier& bind_ingress(ocudu::ru_uplink_plane_rx_symbol_notifier& real);

} // namespace isac_du
