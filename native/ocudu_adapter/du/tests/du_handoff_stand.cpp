// A stand for the receiver's side of the grant binding (Sprint 5.1, selector du_grants):
// phy_handoff.cpp as the DU compiles it, entered the way the DU enters it, without a DU.
//
// What it is. One executable of five objects and the host-free cores:
//
//   this file, part 1    plays lib/du/du_low/du_low_factory.cpp of the pinned source: it defines
//                        ocudu::odu::make_du_low under the symbol of the pinned source. The DU
//                        low it makes holds, for every cell, the class of the pinned source that
//                        refuses a second connection (upper_phy_rx_results_notifier_wrapper).
//   this file, part 2    plays lib/du/du_low/o_du_low_factory.cpp and o_du_low_impl.cpp: from
//                        another object it calls make_du_low and connects every cell once.
//   this file, part 3    the cases, with a session of a small plan.
//   phy_handoff.cpp      the receiver's side itself.
//   the wrapper          lib/phy/upper/upper_phy_rx_results_notifier_wrapper.cpp of the pinned
//                        source, compiled as it is.
//
// The executable is linked with the option --wrap for the symbol of make_du_low, as du_gnb is.
// tests/unit/test_du_grants.py builds and runs it where the pinned source is present. It is no
// target of the DU build: that build links the receiver's side with the route to the receiver's
// estimate, which needs the device, and this stand needs none.
//
//     du_handoff_stand CASE DIRECTORY     DIRECTORY is an empty scratch directory of the caller
//
// The cases.
//   no_session          Without a session the DU low of the pinned source is handed on as it is.
//   session             With a session, the one connection per cell holds the results tap: every
//                       result of the upper PHY reaches the ledger under the key of its grant
//                       and then the notifier of the pinned source, the decodes of a known-good
//                       grid end as decoded with equal bytes and those of the CRC failure grid
//                       as crc_fail, and the report names the seam with its calls.
//   tap_without_route   A plan that asks for the tap on an executable without the route starts
//                       no DU: the process ends with status 2 and says why.
//
// ASCII only.

#include "lib/phy/upper/upper_phy_rx_results_notifier_wrapper.h"
#include "ocudu/du/du_low/du_low.h"
#include "ocudu/du/du_low/du_low_config.h"
#include "ocudu/du/du_low/du_low_factory.h"
#include "ocudu/du/du_operation_controller.h"
#include "ocudu/phy/upper/upper_phy.h"
#include "ocudu/phy/upper/upper_phy_rx_results_notifier.h"
#include <memory>
#include <vector>

#if !defined(ISAC_STAND_PART)
#error "du_handoff_stand.cpp is compiled three times, with ISAC_STAND_PART 1, 2 and 3"
#endif

namespace stand {

/// One address per part of an upper PHY that the stand never builds. Compared, never used.
extern unsigned char parts[16];

template <typename T>
T& part(unsigned index)
{
  return *reinterpret_cast<T*>(&parts[index]);
}

/// What an upper PHY of the pinned source does with its results (upper_phy_impl).
class pinned_upper_phy final : public ocudu::upper_phy
{
public:
  ocudu::upper_phy_operation_controller& get_operation_controller() override
  {
    return part<ocudu::upper_phy_operation_controller>(0);
  }
  ocudu::upper_phy_rx_symbol_handler& get_rx_symbol_handler() override
  {
    return part<ocudu::upper_phy_rx_symbol_handler>(1);
  }
  ocudu::upper_phy_timing_handler& get_timing_handler() override { return part<ocudu::upper_phy_timing_handler>(2); }
  ocudu::upper_phy_error_handler&  get_error_handler() override { return part<ocudu::upper_phy_error_handler>(3); }
  ocudu::downlink_processor_pool&  get_downlink_processor_pool() override
  {
    return part<ocudu::downlink_processor_pool>(4);
  }
  ocudu::resource_grid_pool& get_downlink_resource_grid_pool() override { return part<ocudu::resource_grid_pool>(5); }
  ocudu::uplink_request_processor& get_uplink_request_processor() override
  {
    return part<ocudu::uplink_request_processor>(6);
  }
  ocudu::uplink_pdu_slot_repository_pool& get_uplink_pdu_slot_repository() override
  {
    return part<ocudu::uplink_pdu_slot_repository_pool>(7);
  }
  ocudu::upper_phy_metrics_collector* get_metrics_collector() override
  {
    return &part<ocudu::upper_phy_metrics_collector>(8);
  }
  const ocudu::downlink_pdu_validator& get_downlink_pdu_validator() const override
  {
    return part<ocudu::downlink_pdu_validator>(9);
  }
  const ocudu::uplink_pdu_validator& get_uplink_pdu_validator() const override
  {
    return part<ocudu::uplink_pdu_validator>(10);
  }
  void set_timing_notifier(ocudu::upper_phy_timing_notifier&) override {}
  void set_error_notifier(ocudu::upper_phy_error_notifier&) override {}
  void stop() override {}

  // As upper_phy_impl::set_rx_results_notifier of the pinned source.
  void set_rx_results_notifier(ocudu::upper_phy_rx_results_notifier& notifier) override { results.connect(notifier); }

  /// A decode of this upper PHY reports its result.
  void report(const ocudu::ul_pusch_results_data& result) { results.on_new_pusch_results_data(result); }

  ocudu::upper_phy_rx_results_notifier_wrapper results;
};

/// A DU low as the pinned source makes one: it owns the upper PHY of every cell.
class pinned_du_low final : public ocudu::odu::du_low, public ocudu::du_operation_controller
{
public:
  explicit pinned_du_low(unsigned nof_cells) : cells(nof_cells) {}

  ocudu::du_operation_controller&       get_operation_controller() override { return *this; }
  ocudu::upper_phy&                     get_upper_phy(unsigned cell_id) override { return cells.at(cell_id); }
  ocudu::odu::du_low_metrics_collector* get_metrics_collector() override { return nullptr; }
  void                                  start() override {}
  void                                  stop() override {}

  std::vector<pinned_upper_phy> cells;
};

/// The DU low that part 1 made last.
extern pinned_du_low* made;

/// Part 2: makes the DU low and connects every cell once, as the O-DU low of the pinned source does.
std::unique_ptr<ocudu::odu::du_low> make_as_the_o_du_low_does(std::vector<ocudu::upper_phy_rx_results_notifier*>& fapi);

} // namespace stand

#if ISAC_STAND_PART == 1

unsigned char         stand::parts[16];
stand::pinned_du_low* stand::made = nullptr;

std::unique_ptr<ocudu::odu::du_low> ocudu::odu::make_du_low(const du_low_config& config, du_low_dependencies&& deps)
{
  const du_low_dependencies taken = std::move(deps);
  auto                      low   = std::make_unique<stand::pinned_du_low>(static_cast<unsigned>(config.cells.size()));
  stand::made                     = taken.cells.size() == config.cells.size() ? low.get() : nullptr;
  return low;
}

#elif ISAC_STAND_PART == 2

std::unique_ptr<ocudu::odu::du_low>
stand::make_as_the_o_du_low_does(std::vector<ocudu::upper_phy_rx_results_notifier*>& fapi)
{
  ocudu::odu::du_low_config       config;
  ocudu::odu::du_low_dependencies deps;
  config.cells.resize(fapi.size());
  deps.cells.resize(fapi.size());
  // lib/du/du_low/o_du_low_factory.cpp of the pinned source.
  std::unique_ptr<ocudu::odu::du_low> low = ocudu::odu::make_du_low(config, std::move(deps));
  // The constructor of o_du_low_impl: one connection per cell, and no other.
  for (unsigned cell = 0; cell != fapi.size(); ++cell) {
    low->get_upper_phy(cell).set_rx_results_notifier(*fapi[cell]);
  }
  return low;
}

#else

#include "du_runtime.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {

using namespace isac_du;
using isac_ingress::cf32;

int      failures = 0;
session* current  = nullptr;

#define CHECK(condition)                                                                                               \
  do {                                                                                                                 \
    if (!(condition)) {                                                                                                \
      std::fprintf(stderr, "du_handoff_stand: line %d: %s\n", __LINE__, #condition);                                   \
      ++failures;                                                                                                      \
    }                                                                                                                  \
  } while (false)

std::string read_text(const std::string& path)
{
  std::ifstream      file(path, std::ios::binary);
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

std::size_t count_lines(const std::string& text)
{
  std::size_t lines = 0;
  for (const char letter : text) {
    lines += letter == '\n' ? 1 : 0;
  }
  return lines;
}

file_ref write_bytes(const std::string& path, const void* data, std::size_t bytes)
{
  std::ofstream file(path, std::ios::binary);
  file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  file_ref ref;
  ref.path   = path;
  ref.sha256 = isac_replay::sha256_hex(data, bytes);
  return ref;
}

/// A plan of two members on the uplink slots 7 and 8 of a small carrier, with a known-good and
/// a CRC failure entry, as the unit cases of the session use it.
session_plan small_plan(const std::string& directory)
{
  session_plan plan;
  plan.run_id                = "handoff-stand";
  plan.arm                   = "stand";
  plan.output_dir            = directory + "/du";
  plan.grid.rx_ports         = 2;
  plan.grid.symbols          = 14;
  plan.grid.subcarriers      = 48;
  plan.book.max_grants       = 16;
  plan.book.window_slots     = 64;
  plan.book.completion_slots = 16;
  plan.book.keep_blocks      = 1;
  plan.stop_after_grants     = 6;
  plan.order                 = {"unity", "unity", "zero"};
  ::mkdir(plan.output_dir.c_str(), 0777);
  for (const unsigned slot : {7U, 8U}) {
    plan_member entry;
    entry.item.member_id          = "s" + std::to_string(slot);
    entry.item.grant_id           = "grant-s" + std::to_string(slot);
    entry.item.record_sha256      = "record-s" + std::to_string(slot);
    entry.item.rnti               = 0x1234;
    entry.item.slot               = slot;
    entry.item.bwp_size           = 4;
    entry.item.prb_count          = 4;
    entry.item.symbol_count       = 14;
    entry.item.mcs_index          = 10;
    entry.item.dmrs_symbol_mask   = (1U << 2) | (1U << 11);
    entry.item.dmrs_scrambling_id = 1;
    entry.item.n_id               = 1;
    const std::vector<std::uint8_t> block(20, static_cast<std::uint8_t>(slot));
    entry.tb = write_bytes(directory + "/tb-" + std::to_string(slot) + ".bin", block.data(), block.size());
    plan.members.push_back(entry);
  }
  for (const char* name : {"unity", "zero"}) {
    const bool    good = std::string(name) == "unity";
    plan_stimulus entry;
    entry.entry.stimulus_id = name;
    entry.entry.kind        = good ? "known_good" : "crc_failure";
    entry.entry.expect      = good ? "decoded" : "crc_fail";
    for (unsigned item = 0; item != 2; ++item) {
      const std::vector<cf32> values(plan.grid.values(), good ? cf32(1.0F + item, 0.5F) : cf32());
      entry.grids.push_back(write_bytes(
          directory + "/" + name + "-" + std::to_string(item) + ".c64", values.data(), values.size() * sizeof(cf32)));
    }
    plan.stimuli.push_back(entry);
  }
  return plan;
}

/// The grant the scheduler issues for one member in one frame.
descriptor grant_for(const member& item, unsigned sfn, unsigned harq_id)
{
  descriptor grant;
  grant.rnti               = item.rnti;
  grant.slot.numerology    = 1;
  grant.slot.sfn           = sfn;
  grant.slot.slot          = item.slot;
  grant.bwp_size           = item.bwp_size;
  grant.prb_count          = item.prb_count;
  grant.symbol_count       = item.symbol_count;
  grant.mcs_index          = item.mcs_index;
  grant.harq_id            = harq_id;
  grant.tbs_bytes          = static_cast<unsigned>(item.tb.size());
  grant.dmrs_symbol_mask   = item.dmrs_symbol_mask;
  grant.dmrs_scrambling_id = item.dmrs_scrambling_id;
  grant.n_id               = item.n_id;
  return grant;
}

/// What the notifier of the pinned source saw, in order.
std::vector<std::string> seen;

/// Stands where the FAPI adaptor of the pinned source takes the results of a cell.
class fapi_notifier final : public ocudu::upper_phy_rx_results_notifier
{
public:
  void on_new_prach_results(const ocudu::ul_prach_results&) override {}
  void on_new_pusch_results_control(const ocudu::ul_pusch_results_control&) override {}
  void on_new_pusch_results_data(const ocudu::ul_pusch_results_data& result) override
  {
    seen.push_back(std::to_string(result.slot.sfn()) + "." + std::to_string(result.slot.slot_index()) +
                   (result.decoder_result.tb_crc_ok ? " ok" : " ko"));
  }
  void on_new_pucch_results(const ocudu::ul_pucch_results&) override {}
  void on_new_srs_results(const ocudu::ul_srs_results&) override {}
};

ocudu::ul_pusch_results_data result_of(unsigned rnti, unsigned sfn, unsigned slot, unsigned harq_id)
{
  return ocudu::ul_pusch_results_data::create_discarded(
      ocudu::to_rnti(static_cast<std::uint16_t>(rnti)), ocudu::slot_point(1, sfn, slot), ocudu::to_harq_id(harq_id));
}

void no_session()
{
  fapi_notifier                                      fapi;
  std::vector<ocudu::upper_phy_rx_results_notifier*> notifiers = {&fapi};
  std::unique_ptr<ocudu::odu::du_low>                low       = stand::make_as_the_o_du_low_does(notifiers);
  CHECK(stand::made != nullptr);
  CHECK(low.get() == static_cast<ocudu::odu::du_low*>(stand::made));
  CHECK(&low->get_upper_phy(0) == static_cast<ocudu::upper_phy*>(&stand::made->cells[0]));
  stand::made->cells[0].report(result_of(0x1234, 3, 7, 0));
  CHECK(seen == std::vector<std::string>{"3.7 ko"});
}

void with_session(bool tapped, const std::string& directory)
{
  session_plan plan = small_plan(directory);
  if (tapped) {
    plan.tap.mode = TAP_O3;
  }
  session run(plan);
  current        = &run;
  unsigned stops = 0;
  run.on_stop([&stops]() { ++stops; });
  // As start_runtime registers them, before the DU is built.
  std::atomic<std::uint64_t>& scheduler = run.seam(SEAM_SCHEDULER, "ocudu::odu::make_du_high");
  run.seam(SEAM_RECEIVER, "ocudu::odu::make_du_low");
  run.installed(SEAM_SCHEDULER);

  fapi_notifier                                      fapi;
  std::vector<ocudu::upper_phy_rx_results_notifier*> notifiers = {&fapi};
  // A plan with the tap ends the process here on an executable without the route.
  std::unique_ptr<ocudu::odu::du_low> low = stand::make_as_the_o_du_low_does(notifiers);
  CHECK(stand::made != nullptr);
  CHECK(low.get() != static_cast<ocudu::odu::du_low*>(stand::made));
  CHECK(&low->get_upper_phy(0) != static_cast<ocudu::upper_phy*>(&stand::made->cells[0]));
  CHECK(&low->get_operation_controller() == static_cast<ocudu::du_operation_controller*>(stand::made));

  const grant_set& set     = run.book().members();
  unsigned         harq    = 0;
  std::size_t      offered = 0;
  long             lines[MAX_GRANTS_PER_SLOT];
  for (unsigned sfn = 0; sfn != 4 && !run.closing(); ++sfn) {
    for (std::size_t index = 0; index != set.size(); ++index) {
      const descriptor grant = grant_for(set.at(index), sfn, harq++);
      scheduler.fetch_add(1);
      run.on_uplink_result(grant.slot, &grant, 1, 10);
      if (run.book().lines().size() == offered) {
        continue; // behind the close: not offered
      }
      ++offered;
      CHECK(run.feed(0).begin(grant.slot, 0, true, 11));
      CHECK(run.feed(0).dispatch(12, lines, MAX_GRANTS_PER_SLOT) == 1);
      const bool good = run.book().lines().back().stimulus == 0;
      // The result as the upper PHY reports it, through the wrapper of the pinned source.
      ocudu::ul_pusch_results_data result = result_of(grant.rnti, grant.slot.sfn, grant.slot.slot, grant.harq_id);
      result.decoder_result.tb_crc_ok     = good;
      result.decoder_result.nof_codeblocks_total = 1;
      if (good) {
        result.payload = ocudu::span<const std::uint8_t>(set.at(index).tb.data(), set.at(index).tb.size());
      }
      stand::made->cells[0].report(result);
    }
  }
  // A PDU that the uplink processor gave up, of a grant nobody offered: forwarded, and counted as unknown.
  stand::made->cells[0].report(result_of(0x4444, 9, 9, 3));
  CHECK(offered == 6 && stops == 1 && run.closing());
  const std::vector<std::string> wanted = {"0.7 ok", "0.8 ok", "1.7 ko", "1.8 ok", "2.7 ok", "2.8 ko", "9.9 ko"};
  CHECK(seen == wanted);
  finish_receiver();
  run.write(99);
  current                  = nullptr;
  const std::string radio  = read_text(plan.output_dir + "/radio.jsonl");
  const std::string report = read_text(plan.output_dir + "/du_run.json");
  CHECK(count_lines(radio) == 6);
  CHECK(radio.find("\"key\": \"du.1.7.0.4660\", \"sequence\": 0, \"outcome\": \"decoded\"") != std::string::npos);
  CHECK(radio.find("\"crc_ok\": true, \"bytes\": 20, \"bytes_equal\": true") != std::string::npos);
  CHECK(report.find("\"decoded\": 4, \"payload_mismatch\": 0, \"crc_fail\": 2") != std::string::npos);
  CHECK(report.find("\"completions\": 6, \"stale_completions\": 0, \"unknown_completions\": 1") != std::string::npos);
  CHECK(report.find("\"pending\": 0") != std::string::npos);
  CHECK(report.find(
            "\"name\": \"receiver\", \"symbol\": \"ocudu::odu::make_du_low\", \"installed\": true, \"calls\": 7") !=
        std::string::npos);
}

} // namespace

// What the runtime of a DU process gives the receiver's side (du_runtime.cpp).
namespace isac_du {

session* active_session() noexcept
{
  return current;
}

std::int64_t now_ns() noexcept
{
  return 13;
}

} // namespace isac_du

int main(int argc, char** argv)
{
  const std::string name      = argc == 3 ? argv[1] : "";
  const std::string directory = argc == 3 ? argv[2] : "";
  if (name == "no_session") {
    no_session();
  } else if (name == "session") {
    with_session(false, directory);
  } else if (name == "tap_without_route") {
    with_session(true, directory);
    std::fprintf(stderr, "du_handoff_stand: a plan with the tap built a DU low on an executable without the route\n");
    return 1;
  } else {
    std::fprintf(stderr, "usage: du_handoff_stand no_session|session|tap_without_route DIRECTORY\n");
    return 2;
  }
  if (failures != 0) {
    std::fprintf(stderr, "du_handoff_stand: %s: %d check(s) failed\n", name.c_str(), failures);
    return 1;
  }
  std::printf("du_handoff_stand: %s: passed\n", name.c_str());
  return 0;
}

#endif
