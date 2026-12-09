// Unit cases of the DU session (Sprint 5.1, selector du_grants).
//
// The target links du_session, grant_core, ingress_core and replay_core and nothing else: no
// OCUDU library, no test framework. A case writes the files of a small plan into a scratch
// directory, plays the scheduler, the radio unit and the receiver of a DU, and reads the records
// the session leaves.
//
//     du_session_test            run every case
//     du_session_test NAME       run one case (CTest registers each)
//     du_session_test --list     print the case names
//
// ASCII only.

#include "du_session.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace isac_du;
using isac_ingress::cf32;

std::uint64_t allocation_count();

namespace {

int failures = 0;

void failed(const char* file, int line, const std::string& what)
{
  ++failures;
  std::cerr << file << ":" << line << ": " << what << std::endl;
}

#define CHECK(condition)                                                                                               \
  do {                                                                                                                 \
    if (!(condition)) {                                                                                                \
      failed(__FILE__, __LINE__, "expected " #condition);                                                              \
    }                                                                                                                  \
  } while (false)

#define CHECK_THROWS(statement, type, text)                                                                            \
  do {                                                                                                                 \
    bool thrown_ = false;                                                                                              \
    try {                                                                                                              \
      statement;                                                                                                       \
    } catch (const type& error_) {                                                                                     \
      thrown_ = true;                                                                                                  \
      if (std::string(error_.what()).find(text) == std::string::npos) {                                                \
        failed(__FILE__, __LINE__, std::string("message '") + error_.what() + "' lacks '" + (text) + "'");             \
      }                                                                                                                \
    } catch (const std::exception& error_) {                                                                           \
      thrown_ = true;                                                                                                  \
      failed(__FILE__, __LINE__, std::string("another exception: ") + error_.what());                                  \
    }                                                                                                                  \
    if (!thrown_) {                                                                                                    \
      failed(__FILE__, __LINE__, "no exception from " #statement);                                                     \
    }                                                                                                                  \
  } while (false)

std::string scratch()
{
  char pattern[] = "/tmp/du_session_test_XXXXXX";
  if (mkdtemp(pattern) == nullptr) {
    throw std::runtime_error("no scratch directory");
  }
  return pattern;
}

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

/// A plan of two members on the uplink slots 7 and 8 of a small carrier, with two stimulus entries.
session_plan small_plan(const std::string& directory)
{
  session_plan plan;
  plan.run_id            = "unit-session";
  plan.arm               = "full/tap_off";
  plan.output_dir        = directory + "/native";
  plan.grid.rx_ports     = 2;
  plan.grid.symbols      = 14;
  plan.grid.subcarriers  = 48;
  plan.book.max_grants   = 16;
  plan.book.window_slots = 64;
  plan.book.completion_slots = 16;
  plan.book.keep_blocks  = 1;
  plan.stop_after_grants = 6;
  plan.order             = {"unity", "unity", "zero"};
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
    plan_stimulus entry;
    entry.entry.stimulus_id = name;
    entry.entry.kind        = std::string(name) == "unity" ? "known_good" : "crc_failure";
    entry.entry.expect      = std::string(name) == "unity" ? "decoded" : "crc_fail";
    for (unsigned item = 0; item != 2; ++item) {
      const std::vector<cf32> values(plan.grid.values(), std::string(name) == "unity" ? cf32(1.0F + item, 0.5F) : cf32());
      entry.grids.push_back(write_bytes(directory + "/" + name + "-" + std::to_string(item) + ".c64", values.data(),
                                        values.size() * sizeof(cf32)));
    }
    plan.stimuli.push_back(entry);
  }
  return plan;
}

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

// ---------------------------------------------------------------------------------------------- cases

// What a plan is refused for, before a DU is started.
void case_refusals()
{
  const std::string  directory = scratch();
  const session_plan plan      = small_plan(directory);
  {
    session ok(plan);
    CHECK(ok.book().members().size() == 2 && ok.store().entries() == 2 && !ok.tapped());
  }
  session_plan other = plan;
  other.run_id.clear();
  CHECK_THROWS(session{other}, input_error, "names its run");
  other = plan;
  other.members.clear();
  CHECK_THROWS(session{other}, input_error, "declares no grant");
  other = plan;
  other.stimuli.clear();
  CHECK_THROWS(session{other}, input_error, "no stimulus entry");
  other          = plan;
  other.tap.mode = "o2";
  CHECK_THROWS(session{other}, input_error, "'none' or 'o3'");
  other                   = plan;
  other.stop_after_grants = 17;
  CHECK_THROWS(session{other}, input_error, "reserves 16");
  other = plan;
  other.members[0].tb.sha256.clear();
  CHECK_THROWS(session{other}, input_error, "is not bound");
  other = plan;
  other.members[1].tb.sha256 = std::string(64, 'a');
  CHECK_THROWS(session{other}, input_error, "the plan binds");
  other = plan;
  other.stimuli[1].grids.pop_back();
  CHECK_THROWS(session{other}, input_error, "1 grids for 2 members");
  other = plan;
  other.stimuli[0].grids[1].sha256 = std::string(64, 'b');
  CHECK_THROWS(session{other}, input_error, "the plan binds");
  other       = plan;
  other.order = {"unity", "flat"};
  CHECK_THROWS(session{other}, input_error, "does not hold");
  other       = plan;
  other.cells = 0;
  CHECK_THROWS(session{other}, input_error, "1 to 4 cells");
  other = plan;
  other.members[1].item.cell = 1;
  CHECK_THROWS(session{other}, input_error, "does not serve");
}

// A run: the scheduler offers, the feed hands the grids over, the receiver answers, the run
// closes at the declared number of grants, and the records hold every grant once.
void case_run()
{
  const std::string directory = scratch();
  session_plan      plan      = small_plan(directory);
  plan.tap.mode               = TAP_O3;
  session run(plan);
  CHECK(run.tapped());
  unsigned stops = 0;
  run.on_stop([&stops]() { ++stops; });
  std::atomic<std::uint64_t>& scheduler = run.seam("scheduler", "ocudu::odu::make_du_high");
  run.seam("receiver", "ocudu::odu::make_o_du_low");
  run.installed("scheduler");
  CHECK_THROWS(run.installed("other"), state_error, "no seam");
  run.declare_symbols({{"ocudu::ul_sched_info", "include/ocudu/scheduler/result/pusch_info.h"}});
  const grant_set& set  = run.book().members();
  unsigned         harq = 0;
  long             lines[MAX_GRANTS_PER_SLOT];
  isac_ingress::segment found[4];
  std::size_t      offered = 0;
  const std::uint64_t before = allocation_count();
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
      CHECK(run.feed(0).segments(1, 3, found, 4) == 1);
      const line& item = run.book().lines().back();
      CHECK(found[0].values == run.store().row(item.stimulus, item.member, 1, 3));
      CHECK(run.feed(0).dispatch(12, lines, MAX_GRANTS_PER_SLOT) == 1);
      completion result;
      result.slot      = grant.slot;
      result.rnti      = grant.rnti;
      result.harq_id   = grant.harq_id;
      result.crc_ok    = item.stimulus == 0;
      result.bytes     = result.crc_ok ? set.at(index).tb.data() : nullptr;
      result.nof_bytes = result.crc_ok ? set.at(index).tb.size() : 0;
      result.sinr_db   = 25.5F;
      result.t_ns      = 13;
      CHECK(run.book().complete(result) == static_cast<long>(offered) - 1);
    }
  }
  // An uplink result without a PUSCH is counted and offers nothing.
  slot_id quiet;
  quiet.sfn  = 9;
  quiet.slot = 9;
  run.on_uplink_result(quiet, nullptr, 0, 14);
  CHECK(allocation_count() == before);
  CHECK(offered == 6 && stops == 1 && run.closing());
  run.tap().expected = 6;
  run.tap().captured = 4;
  run.tap().absent   = 2;
  run.write(99);
  CHECK_THROWS(run.write(100), state_error, "written already");
  const std::string grants = read_text(plan.output_dir + "/grants.jsonl");
  const std::string radio  = read_text(plan.output_dir + "/radio.jsonl");
  const std::string report = read_text(plan.output_dir + "/du_run.json");
  CHECK(count_lines(grants) == 6 && count_lines(radio) == 6);
  CHECK(report.find("\"schema\": \"du-run/v1\"") != std::string::npos);
  CHECK(report.find("\"arm\": \"full/tap_off\"") != std::string::npos);
  CHECK(report.find("\"closed\": true") != std::string::npos);
  CHECK(report.find("\"offered\": 6, \"after_close\": 0") != std::string::npos);
  CHECK(report.find("\"results\": 7, \"empty_results\": 1") != std::string::npos);
  CHECK(report.find("\"decoded\": 4, \"payload_mismatch\": 0, \"crc_fail\": 2") != std::string::npos);
  CHECK(report.find("\"pending\": 0") != std::string::npos);
  CHECK(report.find("\"slots\": 6, \"stimulated\": 6, \"zero_slots\": 0, \"grids\": 6, \"dispatched\": 6") != std::string::npos);
  CHECK(report.find("\"name\": \"scheduler\", \"symbol\": \"ocudu::odu::make_du_high\", \"installed\": true, \"calls\": 6") !=
        std::string::npos);
  CHECK(report.find("\"name\": \"receiver\", \"symbol\": \"ocudu::odu::make_o_du_low\", \"installed\": false, \"calls\": 0") !=
        std::string::npos);
  CHECK(report.find("\"symbol\": \"ocudu::ul_sched_info\", \"file\": \"include/ocudu/scheduler/result/pusch_info.h\"") !=
        std::string::npos);
  CHECK(report.find("\"mode\": \"o3\", \"copy_stream\": \"producer\", \"expected\": 6, \"captured\": 4, \"absent\": 2") !=
        std::string::npos);
  CHECK(report.find("\"order\": [\"unity\", \"unity\", \"zero\"]") != std::string::npos);
  CHECK(report.find(plan.members[0].tb.sha256) != std::string::npos);
  CHECK(report.find(plan.stimuli[1].grids[1].sha256) != std::string::npos);
  // The one decoded block that was kept is the original block of its member.
  const std::string kept = read_text(plan.output_dir + "/decoded/0000.bin");
  CHECK(kept.size() == 20 && kept == std::string(20, static_cast<char>(7)));
  CHECK(report.find("\"kept_blocks\": 1") != std::string::npos);
  // A second run into the same directory is refused: a run is never overwritten.
  session again(plan);
  CHECK_THROWS(again.write(1), input_error, "never overwritten");
  session_plan nowhere = plan;
  nowhere.output_dir   = directory + "/missing";
  session lost(nowhere);
  CHECK_THROWS(lost.write(1), input_error, "does not exist");
}

// A run that is stopped from outside leaves its open grants with a counted outcome.
void case_stopped_early()
{
  const std::string directory = scratch();
  session_plan      plan      = small_plan(directory);
  plan.stop_after_grants      = 0;
  plan.book.completion_slots  = 32; // the third grant lies twenty slots behind the first, which stays open
  session          run(plan);
  const grant_set& set = run.book().members();
  long             lines[MAX_GRANTS_PER_SLOT];
  const descriptor first  = grant_for(set.at(0), 0, 0);
  const descriptor second = grant_for(set.at(1), 0, 1);
  const descriptor third  = grant_for(set.at(0), 1, 2);
  run.on_uplink_result(first.slot, &first, 1, 1);
  run.on_uplink_result(second.slot, &second, 1, 2);
  run.on_uplink_result(third.slot, &third, 1, 3);
  CHECK(run.feed(0).begin(first.slot, 0, true, 4));
  CHECK(run.feed(0).dispatch(5, lines, MAX_GRANTS_PER_SLOT) == 1);
  CHECK(!run.closing());
  run.write(50);
  const std::string radio = read_text(plan.output_dir + "/radio.jsonl");
  CHECK(count_lines(radio) == 3);
  CHECK(radio.find("\"outcome\": \"missing\", \"reason\": \"no_result\", \"stage\": \"dispatched\"") != std::string::npos);
  CHECK(radio.find("\"outcome\": \"canceled\", \"reason\": \"run_ended\", \"stage\": \"offered\"") != std::string::npos);
  const std::string report = read_text(plan.output_dir + "/du_run.json");
  CHECK(report.find("\"closed\": false") != std::string::npos);
  CHECK(report.find("\"canceled\": 2, \"missing\": 1, \"pending\": 0") != std::string::npos);
  struct stat info;
  CHECK(::stat((plan.output_dir + "/decoded").c_str(), &info) != 0);
}

struct named_case {
  const char* name;
  void (*body)();
};

const named_case CASES[] = {{"refusals", case_refusals}, {"run", case_run}, {"stopped_early", case_stopped_early}};

} // namespace

int main(int argc, char** argv)
{
  const std::string selected = argc > 1 ? argv[1] : "";
  if (selected == "--list") {
    for (const named_case& item : CASES) {
      std::cout << item.name << "\n";
    }
    return 0;
  }
  unsigned ran = 0;
  for (const named_case& item : CASES) {
    if (!selected.empty() && selected != item.name) {
      continue;
    }
    const int before = failures;
    try {
      item.body();
    } catch (const std::exception& error) {
      failed(__FILE__, __LINE__, std::string(item.name) + " threw: " + error.what());
    }
    std::cout << (failures == before ? "PASS  " : "FAIL  ") << item.name << std::endl;
    ++ran;
  }
  if (ran == 0) {
    std::cerr << "du_session_test: no case named '" << selected << "'" << std::endl;
    return 2;
  }
  return failures == 0 ? 0 : 1;
}
