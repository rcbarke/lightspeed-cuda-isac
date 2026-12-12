// Unit vectors of the paced loop of the timed runner (workshop step I-10). No GPU and no header of the
// Framework: c++ -std=c++20 ws_schedule_test.cpp -o ws_schedule_test && ./ws_schedule_test
// It prints one line per vector, "ok NAME" or "FAIL NAME: why", and exits with the count of failures.
#include "ws_schedule.hpp"

#include <functional>
#include <iostream>

namespace {

int failures = 0;

void check(const char* name, bool passed, const std::string& why = "")
{
  if (passed) {
    std::cout << "ok " << name << "\n";
  } else {
    std::cout << "FAIL " << name << ": " << why << "\n";
    ++failures;
  }
}

std::vector<ws::release> twenty()
{
  std::ostringstream text;
  text << ws::SCHEDULE_SCHEMA << "\n";
  for (int index = 0; index != 20; ++index) {
    // Three uplink slots of 500 us at the end of each period of 5 ms.
    text << index << " " << (index / 3) * 5000000LL + (7 + index % 3) * 500000LL << " " << 7 + index % 3 << " "
         << index << "\n";
  }
  std::istringstream in(text.str());
  return ws::read_schedule(in);
}

// A clock that a test moves: a wait jumps to its time, and a call takes what the test says.
struct fake_clock {
  std::int64_t t = 0;
  std::int64_t operator()() const { return t; }
};

bool refused(const std::string& text)
{
  std::istringstream in(text);
  try {
    ws::read_schedule(in);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

} // namespace

int main()
{
  const std::vector<ws::release> schedule = twenty();
  check("a schedule of 20 releases is read in order", schedule.size() == 20 && schedule[19].index == 19);

  // 20 releases give 20 lines in the order of release.
  {
    fake_clock            clock;
    std::vector<ws::call> lines;
    const ws::counts      found = ws::run(
        schedule, 1000, std::ref(clock),
        [&clock](std::int64_t t) { clock.t = t > clock.t ? t : clock.t; },
        [&clock](const ws::release&) { clock.t += 250000; },
        [](const ws::release&) { return true; },
        [&lines](const ws::call& made) { lines.push_back(made); });
    bool ordered = lines.size() == 20;
    for (std::size_t index = 0; ordered && index != lines.size(); ++index) {
      ordered = lines[index].of.index == index && lines[index].lateness_ns() == 0 &&
                lines[index].service_ns() == 250000 && lines[index].t_release_ns == 1000 + schedule[index].release_ns;
    }
    check("20 releases give 20 lines in the order of release", ordered && found.calls == 20 && found.samples() == 20);
    check("a line names its marks",
          ws::line(lines[0]).find("\"t_release_ns\":3501000") != std::string::npos &&
              ws::line(lines[0]).find("\"sample\":true") != std::string::npos,
          ws::line(lines[0]));
  }

  // A call that starts after its release is recorded with its lateness and never dropped.
  {
    fake_clock            clock;
    std::vector<ws::call> lines;
    const ws::counts      found = ws::run(
        schedule, 0, std::ref(clock),
        [&clock](std::int64_t t) { clock.t = t > clock.t ? t : clock.t; },
        // The second call takes 1.2 ms: the third release, 500 us behind it, has passed when it ends.
        [&clock](const ws::release& item) { clock.t += item.index == 1 ? 1200000 : 100000; },
        [](const ws::release&) { return true; },
        [&lines](const ws::call& made) { lines.push_back(made); });
    check("a late call is recorded with its lateness and never dropped",
          found.calls == 20 && lines.size() == 20 && found.late == 1 && lines[2].lateness_ns() == 700000 &&
              lines[2].of.index == 2 && lines[3].lateness_ns() == 0,
          "late " + std::to_string(found.late) + ", lateness " + std::to_string(lines[2].lateness_ns()));
  }

  // A call whose CRC fails is counted and excluded.
  {
    fake_clock            clock;
    std::vector<ws::call> lines;
    const ws::counts      found = ws::run(
        schedule, 0, std::ref(clock),
        [&clock](std::int64_t t) { clock.t = t > clock.t ? t : clock.t; },
        [&clock](const ws::release&) { clock.t += 100000; },
        [](const ws::release& item) { return item.index != 5; },
        [&lines](const ws::call& made) { lines.push_back(made); });
    check("a call whose CRC fails is counted and is no sample",
          found.calls == 20 && found.crc_failed == 1 && found.samples() == 19 && !lines[5].sample() &&
              ws::line(lines[5]).find("\"sample\":false") != std::string::npos);
  }

  // A grant that a constant of the runtime does not hold is refused with the constant and both values.
  {
    ws::grant_shape two_layers;
    two_layers.layers = 2;
    ws::grant_shape five_antennas;
    five_antennas.rx_ports = 5;
    check("two layers are refused with the constant and both values",
          ws::refusal(two_layers, {}) == "MAX_UL_LAYERS of the pinned runtime is 1, and the grant has 2 layers",
          ws::refusal(two_layers, {}));
    check("five antennas are refused with the constant and both values",
          ws::refusal(five_antennas, {}) == "MAX_ANTENNAS of the pinned runtime is 4, and the grant has 5 rx ports",
          ws::refusal(five_antennas, {}));
    check("the grant of the study is held by every constant", ws::refusal({}, {}).empty());
  }

  check("a schedule without its schema is refused", refused("0 0 7 0\n"));
  check("a gap in the numbering is refused", refused(std::string(ws::SCHEDULE_SCHEMA) + "\n0 0 7 0\n2 500000 8 1\n"));
  check("a release time that falls is refused",
        refused(std::string(ws::SCHEDULE_SCHEMA) + "\n0 500000 7 0\n1 0 8 1\n"));
  check("an empty schedule is refused", refused(std::string(ws::SCHEDULE_SCHEMA) + "\n"));
  return failures;
}
