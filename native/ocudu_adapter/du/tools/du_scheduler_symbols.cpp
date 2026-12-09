// Prints the upstream symbols the scheduler's side of the grant binding uses (Sprint 5.1, selector du_grants).
//
//     du_scheduler_symbols                 one JSON object per line: {"symbol": ..., "file": ...}
//     du_scheduler_symbols --check DIR...  succeeds when none of the given include directories
//                                          holds ocudu/phy, and says so
//
// The list is the one the run of a DU writes into its report. The build receipt holds it, with
// the check of every file against the pinned source, so that it can be compared with the L2 of
// another branch when one is pinned. This tool is linked from the objects of the scheduler's
// side that were compiled without the headers of the PHY.
//
// ASCII only.

#include "sched_binding.h"
#include <iostream>
#include <string>
#include <sys/stat.h>

namespace isac_du {
// The scheduler's side names the receiver's side by declaration only. This tool has no receiver.
void finish_receiver() {}
} // namespace isac_du

int main(int argc, char** argv)
{
  if (argc > 1 && std::string(argv[1]) == "--check") {
    if (argc < 3) {
      std::cerr << "usage: du_scheduler_symbols --check DIR..." << std::endl;
      return 2;
    }
    for (int item = 2; item != argc; ++item) {
      struct stat info;
      const std::string phy = std::string(argv[item]) + "/ocudu/phy";
      const std::string mac = std::string(argv[item]) + "/ocudu/mac";
      if (::stat(phy.c_str(), &info) == 0) {
        std::cerr << "du_scheduler_symbols: " << phy << " exists" << std::endl;
        return 1;
      }
      if (::stat(mac.c_str(), &info) != 0) {
        std::cerr << "du_scheduler_symbols: " << mac << " is missing: the directory is no include directory" << std::endl;
        return 1;
      }
    }
    std::cout << "du_scheduler_symbols: no header of a PHY on the include path of the scheduler's side ("
              << argc - 2 << " include director" << (argc == 3 ? "y" : "ies") << " without ocudu/phy)" << std::endl;
    return 0;
  }
  for (const std::pair<std::string, std::string>& item : isac_du::scheduler_symbols()) {
    std::cout << "{\"symbol\": \"" << item.first << "\", \"file\": \"" << item.second << "\"}" << std::endl;
  }
  return 0;
}
