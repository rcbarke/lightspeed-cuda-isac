// The paced calls of the timed runner of workshop step I-10: what needs no GPU and no header of the Framework.
//
// A schedule is the release times of the offered uplink slots of a cell, as the pacing of Sprint 4.1 releases
// the staged harness. One release is one call of the PUSCH pipeline of the pin. For every call the runner
// writes the time marks of a receiver job: its release, its start and its completion on the device. A call
// that starts after its release is recorded with its lateness and never dropped. After the completion mark,
// and outside the sample, the CRC of the block is read: a call whose CRC fails is counted and is no sample.
//
// This header holds the schedule, the loop and the lines. tests/unit/test_framework_runner.py builds
// ws_schedule_test.cpp against it with any C++20 compiler. ASCII only.
#ifndef WS_SCHEDULE_HPP
#define WS_SCHEDULE_HPP

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ws {

inline constexpr const char* SCHEDULE_SCHEMA = "framework-schedule/v1";
inline constexpr const char* CALL_SCHEMA     = "framework-call/v1";

// One release of the offered schedule: its position, its time from the start of the run, the uplink slot
// index it stands for and the grid it reads.
struct release {
  std::uint32_t index      = 0;
  std::int64_t  release_ns = 0;
  std::uint32_t slot       = 0;
  std::uint32_t grid       = 0;
};

// The time marks of one call, on the monotonic clock of the host.
struct call {
  release      of;
  std::int64_t t_release_ns  = 0;
  std::int64_t t_start_ns    = 0;
  std::int64_t t_complete_ns = 0;
  bool         crc_ok        = false;

  [[nodiscard]] std::int64_t lateness_ns() const { return t_start_ns > t_release_ns ? t_start_ns - t_release_ns : 0; }
  [[nodiscard]] std::int64_t service_ns() const { return t_complete_ns - t_start_ns; }
  // A call whose CRC failed is counted and is no sample of the service time.
  [[nodiscard]] bool sample() const { return crc_ok; }
};

struct counts {
  std::uint64_t calls      = 0;
  std::uint64_t crc_failed = 0;
  std::uint64_t late       = 0;
  [[nodiscard]] std::uint64_t samples() const { return calls - crc_failed; }
};

// The schedule of a file: the schema on its first line, then "index release_ns slot grid" per release. The
// releases are numbered from zero, without a gap, and their times do not fall.
inline std::vector<release> read_schedule(std::istream& in)
{
  std::string first;
  if (!std::getline(in, first) || first != SCHEDULE_SCHEMA) {
    throw std::runtime_error(std::string("the schedule does not begin with the line ") + SCHEDULE_SCHEMA);
  }
  std::vector<release> made;
  std::string          text;
  while (std::getline(in, text)) {
    if (text.empty()) {
      continue;
    }
    std::istringstream words(text);
    release            item;
    std::string        rest;
    if (!(words >> item.index >> item.release_ns >> item.slot >> item.grid) || (words >> rest)) {
      throw std::runtime_error("a line of the schedule is not 'index release_ns slot grid': " + text);
    }
    if (item.index != made.size()) {
      throw std::runtime_error("the releases of a schedule are numbered from zero, without a gap: " + text);
    }
    if (item.release_ns < 0 || (!made.empty() && item.release_ns < made.back().release_ns)) {
      throw std::runtime_error("the release times of a schedule do not fall: " + text);
    }
    made.push_back(item);
  }
  if (made.empty()) {
    throw std::runtime_error("the schedule holds no release");
  }
  return made;
}

inline std::vector<release> read_schedule(const std::string& path)
{
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot read the schedule " + path);
  }
  return read_schedule(in);
}

// One call as one line of JSON. The lines of a run are in the order of release.
inline std::string line(const call& made)
{
  std::ostringstream out;
  out << "{\"schema\":\"" << CALL_SCHEMA << "\",\"index\":" << made.of.index << ",\"slot\":" << made.of.slot
      << ",\"grid\":" << made.of.grid << ",\"t_release_ns\":" << made.t_release_ns << ",\"t_start_ns\":"
      << made.t_start_ns << ",\"t_complete_ns\":" << made.t_complete_ns << ",\"lateness_ns\":" << made.lateness_ns()
      << ",\"service_ns\":" << made.service_ns() << ",\"crc_ok\":" << (made.crc_ok ? "true" : "false")
      << ",\"sample\":" << (made.sample() ? "true" : "false") << "}";
  return out.str();
}

// The paced loop. now() reads the monotonic clock, wait_until(t) returns no earlier than t where t lies ahead
// and at once where it does not, execute(release) runs the pipeline and returns when its stream is
// synchronized, and verify(release) reads the CRC of the block after the completion mark. Every release gives
// one call, in the order of release: a call that cannot start at its release starts late, and is never dropped.
template <typename Now, typename Wait, typename Execute, typename Verify, typename Sink>
counts run(const std::vector<release>& schedule,
           std::int64_t                 t_origin_ns,
           Now&&                        now,
           Wait&&                       wait_until,
           Execute&&                    execute,
           Verify&&                     verify,
           Sink&&                       sink)
{
  counts found;
  for (const release& item : schedule) {
    call made;
    made.of           = item;
    made.t_release_ns = t_origin_ns + item.release_ns;
    wait_until(made.t_release_ns);
    made.t_start_ns = now();
    execute(item);
    made.t_complete_ns = now();
    made.crc_ok        = verify(item);
    ++found.calls;
    found.crc_failed += made.crc_ok ? 0 : 1;
    found.late += made.lateness_ns() > 0 ? 1 : 0;
    sink(made);
  }
  return found;
}

// What a grant asks of the runtime of the pin, against the constants that dimension it
// (ran/runtime/common/ran_common.hpp). A grant beyond one of them is refused before a launch, with the
// constant and both values.
struct runtime_limits {
  std::uint32_t max_ul_layers = 1;
  std::uint32_t max_antennas  = 4;
  std::uint32_t num_prbs      = 273;
  std::uint32_t max_qam_bits  = 8;
};

struct grant_shape {
  std::uint32_t layers   = 1;
  std::uint32_t rx_ports = 4;
  std::uint32_t prbs     = 273;
  std::uint32_t qam_bits = 4;
};

inline std::string refusal(const grant_shape& grant, const runtime_limits& limits)
{
  const auto say = [](const char* name, std::uint32_t limit, std::uint32_t value, const char* what) {
    return std::string(name) + " of the pinned runtime is " + std::to_string(limit) + ", and the grant has " +
           std::to_string(value) + " " + what;
  };
  if (grant.layers > limits.max_ul_layers) {
    return say("MAX_UL_LAYERS", limits.max_ul_layers, grant.layers, "layers");
  }
  if (grant.rx_ports > limits.max_antennas) {
    return say("MAX_ANTENNAS", limits.max_antennas, grant.rx_ports, "rx ports");
  }
  if (grant.prbs > limits.num_prbs) {
    return say("NUM_PRBS_SUPPORTED", limits.num_prbs, grant.prbs, "blocks");
  }
  if (grant.qam_bits > limits.max_qam_bits) {
    return say("MAX_QAM_BITS", limits.max_qam_bits, grant.qam_bits, "qam bits");
  }
  return {};
}

} // namespace ws

#endif // WS_SCHEDULE_HPP
