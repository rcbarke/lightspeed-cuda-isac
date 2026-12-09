// What the corrected scheduler source of the DU sees of the adapter (Sprint 5.1, selector du_grants).
//
// du_gnb compiles one source of the pinned scheduler a second time, with the correction of
// pin/0001-sched-add-ue-to-slices-at-conres-ack.patch, and links that object in front of the
// archive of the scheduler. The build includes this header into that one translation unit, by
// the option -include, and into no other. It does two things there.
//
//   The marker. The translation unit that includes this header defines
//   isac_du_scheduler_correction. The runtime of the adapter refers to it weakly: a du_gnb that
//   holds the corrected object reports the seam scheduler_attach as installed, and any other
//   executable reports it as not installed.
//
//   The hook. The correction calls isac_du_scheduler_attach() each time it adds a UE to its
//   slices at the acknowledgement of its contention resolution, which is each time the order
//   that starves a UE of the pinned scheduler occurred. The runtime counts the calls, and the
//   report of a run names them.
//
// No header of OCUDU and none of the adapter. ASCII only.

#pragma once

extern "C" {
/// Defined by the runtime of the adapter (du_runtime.cpp). Never waits and never allocates.
void isac_du_scheduler_attach() noexcept;
/// Defined here, once: by the corrected source of the scheduler and by nothing else.
extern const unsigned isac_du_scheduler_correction;
const unsigned isac_du_scheduler_correction = 1;
}

#define ISAC_DU_SCHEDULER_ATTACH() isac_du_scheduler_attach()
