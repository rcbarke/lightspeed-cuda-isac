// Where the scheduler's side enters the DU (Sprint 5.1, selector du_grants). Part 1 of two.
//
// The gNB of the pinned source makes its DU-high in one place, ocudu::odu::make_du_high, and
// hands it the notifier that takes the scheduler's result. The executable of the adapter is
// linked with the option --wrap for that function: every call of it reaches the function below,
// which puts the scheduler's side in front of that notifier and then calls the function of the
// pinned source, unchanged. No file of the pinned source is edited, and none is copied.
//
// The symbol of that function is given by the build (ISAC_SYMBOL_MAKE_DU_HIGH), which first asks
// the archives of the receiver for it: a build against a source whose function has another
// signature stops there, and never links an executable without this seam.
// A run then proves it once more: the report of the session says whether the seam was installed
// and how many results passed it.
//
// No header of a PHY. ASCII only.

#include "du_runtime.h"
#include "ocudu/du/du_high/du_high_factory.h"

#if !defined(ISAC_SYMBOL_MAKE_DU_HIGH)
#error "du_high_wrap.cpp belongs to the adapter build with the gNB import: the build names the wrapped symbol"
#endif
#define ISAC_TEXT_(value) #value
#define ISAC_TEXT(value) ISAC_TEXT_(value)

namespace isac_du {

/// The function of the pinned source.
std::unique_ptr<ocudu::odu::du_high> real_make_du_high(const ocudu::odu::du_high_configuration& du_hi_cfg,
                                                       const ocudu::odu::du_high_dependencies&  dependencies)
    __asm__("__real_" ISAC_TEXT(ISAC_SYMBOL_MAKE_DU_HIGH));

/// What every caller of ocudu::odu::make_du_high reaches in this executable.
std::unique_ptr<ocudu::odu::du_high> wrap_make_du_high(const ocudu::odu::du_high_configuration& du_hi_cfg,
                                                       const ocudu::odu::du_high_dependencies&  dependencies)
    __asm__("__wrap_" ISAC_TEXT(ISAC_SYMBOL_MAKE_DU_HIGH));

std::unique_ptr<ocudu::odu::du_high> wrap_make_du_high(const ocudu::odu::du_high_configuration& du_hi_cfg,
                                                       const ocudu::odu::du_high_dependencies&  dependencies)
{
  if (active_session() == nullptr || dependencies.phy_adapter == nullptr) {
    return real_make_du_high(du_hi_cfg, dependencies);
  }
  ocudu::odu::du_high_dependencies bound = dependencies;
  bound.phy_adapter                      = &bind_scheduler(*dependencies.phy_adapter);
  return real_make_du_high(du_hi_cfg, bound);
}

} // namespace isac_du
