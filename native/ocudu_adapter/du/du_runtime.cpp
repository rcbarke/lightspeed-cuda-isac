// The adapter inside a DU process (Sprint 5.1, selector du_grants). See du_runtime.h.
// This file includes the plan reader, which uses the JSON library of the locked OCUDU source,
// and nothing else of OCUDU. ASCII only.

#include "du_runtime.h"
#include "du_plan.h"
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <memory>
#include <unistd.h>

namespace isac_du {

namespace {

std::unique_ptr<session> current;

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
  current->seam(SEAM_RECEIVER, "ocudu::odu::make_o_du_low");
  current->seam(SEAM_INGRESS, "ocudu::flexible_o_du_factory::create_radio_unit");
  if (current->tapped()) {
    current->seam(SEAM_TAP, "ocudu::set_pusch_resident_estimate_tap");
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
  current.reset();
}

} // namespace isac_du
