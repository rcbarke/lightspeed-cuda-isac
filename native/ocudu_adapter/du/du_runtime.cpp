// The adapter inside a DU process (Sprint 5.1, selector du_grants). See du_runtime.h.
// This file includes the plan reader, which uses the JSON library of the locked OCUDU source,
// and nothing else of OCUDU. ASCII only.

#include "du_runtime.h"
#include "du_plan.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <memory>
#include <unistd.h>

extern "C" {
// Defined by the one source of the pinned scheduler that du_gnb compiles with its correction
// (sched_attach_hook.h), and by nothing in any other executable: the reference is weak.
extern const unsigned isac_du_scheduler_correction __attribute__((weak));
void isac_du_scheduler_attach() noexcept;
}

namespace isac_du {

namespace {

std::unique_ptr<session> current;
// The count of the seam scheduler_attach, while a session runs.
std::atomic<std::atomic<std::uint64_t>*> attached{nullptr};

} // namespace

std::int64_t now_ns() noexcept
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool start_runtime()
{
  const char* path = std::getenv(PLAN_VARIABLE);
  if (path == nullptr || *path == '\0') {
    return false;
  }
  if (current) {
    throw state_error("the runtime of this process was started already");
  }
  current.reset(new session(read_plan(path)));
  // The seams, registered before the DU is built: a seam that the DU never reaches stays
  // "installed": false in the report, and the run is then no run of the DU path.
  current->seam(SEAM_SCHEDULER, "ocudu::odu::make_du_high");
  current->seam(SEAM_RECEIVER, "ocudu::odu::make_du_low");
  current->seam(SEAM_INGRESS, "ocudu::flexible_o_du_factory::create_radio_unit");
  if (current->tapped()) {
    current->seam(SEAM_TAP, "ocudu::set_pusch_resident_estimate_tap");
  }
  // The correction of the scheduler. It is installed where the corrected object is linked into
  // this executable, and it is counted each time it adds a UE to its slices.
  attached.store(&current->seam(SEAM_ATTACH, "ocudu::ue_cell_event_manager::handle_harq_ind"),
                 std::memory_order_release);
  if (&isac_du_scheduler_correction != nullptr && isac_du_scheduler_correction == 1) {
    current->installed(SEAM_ATTACH);
  }
  // The run closes at its declared number of grants: the application is asked to stop as an
  // operator would ask it, and stops its DU in its own order.
  current->on_stop([]() { ::kill(::getpid(), SIGINT); });
  return true;
}

session* active_session() noexcept
{
  return current.get();
}

void finish_runtime()
{
  if (!current) {
    return;
  }
  finish_receiver();
  current->write(now_ns());
  attached.store(nullptr, std::memory_order_release);
  current.reset();
}

} // namespace isac_du

// Called by the corrected source of the scheduler, on the thread that runs the slot of a cell.
extern "C" void isac_du_scheduler_attach() noexcept
{
  std::atomic<std::uint64_t>* count = isac_du::attached.load(std::memory_order_acquire);
  if (count != nullptr) {
    count->fetch_add(1, std::memory_order_relaxed);
  }
}
