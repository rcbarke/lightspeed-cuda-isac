// The observer of a scheduled DU on the ring (workshop step I-04, selector du_soak): what the
// receiver's side of the grant binding calls. Part 2 of two, with phy_handoff.cpp.
//
// A run whose environment names an observer plan (ISAC_DU_OBSERVER) publishes the receiver's
// estimate of every admitted grant to an observation ring while the DU runs, in the timed mode,
// through the observer pool of obs_pool.h. The four functions below are the places where the
// receiver's side of Sprint 5.1 hands over: before the O-DU low is made, before the grid of a
// slot is handed to the upper PHY, when a result arrives, and after the DU has stopped. A run
// without an observer plan is the run of Sprint 5.1, and every function returns at once.
//
// ring_handoff.cpp exists only in the DU build with the route to the receiver's estimate
// (ISAC_O3_ROUTE): the estimate is produced on the device. ASCII only.

#pragma once

#include "../du_session.h"
#include <cstddef>
#include <cstdint>

namespace isac_du {

constexpr const char* SEAM_OBSERVER = "observer_ring";
/// The environment variable that names the du-observer/v1 file of the run.
constexpr const char* OBSERVER_VARIABLE = "ISAC_DU_OBSERVER";

/// Before the O-DU low is built, and after the DU low of the pinned source exists: creates the
/// ring, the page-locked staging and the pool, registers the tap with the receiver and waits for
/// the consumer of the ring. Does nothing without an observer plan. Throws input_error for a
/// plan that is refused, for a run that also asks for the audited tap of Sprint 5.1, and when no
/// consumer attached in time: the caller then starts no DU.
void prepare_observer(session& run);
/// The thread of the radio unit, before the first symbol of a slot is handed over: one credit
/// or a counted drop for every dispatched grant of the slot.
void observe_grants(session& run, const long* lines, std::size_t count, std::uint64_t generation) noexcept;
/// A thread of the receiver, when the result of a grant has arrived.
void observe_result(long index) noexcept;
/// After the DU has stopped: settles the pool, tells the consumer that no record follows and
/// writes observer.jsonl and du_observer.json into the output directory of the run.
void finish_observer(session& run);

} // namespace isac_du
