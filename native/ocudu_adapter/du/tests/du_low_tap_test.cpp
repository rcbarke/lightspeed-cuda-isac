// The one connection of the upper PHY's results, against the notifier of the pinned source
// itself (Sprint 5.1, selector du_grants): du_low_tap_test <case>
//
// What it uses of the pinned source. The class that refuses a second connection,
// ocudu::upper_phy_rx_results_notifier_wrapper, is linked as the pinned source defines it
// (lib/phy/upper/upper_phy_rx_results_notifier_wrapper.cpp), and so are the interfaces of the DU
// low and of the upper PHY. The upper PHY below does with it what upper_phy_impl of the pinned
// source does: set_rx_results_notifier connects that wrapper, and the results of a decode are
// reported through it. Nothing else of an upper PHY is built: this target needs no device.
//
// The cases.
//   connects_once                The O-DU low of the pinned source connects each cell once. With
//                                the DU low of the adapter in between, that one connection holds
//                                the tap of the adapter, a result reaches the tap first and the
//                                notifier of the pinned source second, and the upper PHY of the
//                                pinned source was connected once.
//   forwards_everything          Every other call on the DU low and on the upper PHY of the
//                                adapter reaches the object of the pinned source, and a binder
//                                that returns what it was given leaves the connection as it was.
//   second_connection_is_fatal   The control, and what the first run of this binding did: a
//                                connection after the one of the O-DU low stops the process in
//                                the pinned source. The case makes that connection in a child
//                                process and requires that the child was ended by an abort with
//                                the message of the pinned source.
//
// ASCII only.

#include "du_low_tap.h"
#include "lib/phy/upper/upper_phy_rx_results_notifier_wrapper.h"
#include "ocudu/du/du_operation_controller.h"
#include "ocudu/phy/upper/upper_phy_rx_results_notifier.h"
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition)                                                                                               \
  do {                                                                                                                 \
    if (!(condition)) {                                                                                                \
      std::fprintf(stderr, "du_low_tap_test: line %d: %s\n", __LINE__, #condition);                                    \
      ++failures;                                                                                                      \
    }                                                                                                                  \
  } while (false)

/// One address per part of an upper PHY that this target never builds. The parts are compared by
/// address and never used.
unsigned char parts[16];

template <typename T>
T& part(unsigned index)
{
  return *reinterpret_cast<T*>(&parts[index]);
}

/// What an upper PHY of the pinned source does with its results: upper_phy_impl holds this
/// wrapper, reports through it, and connects it in set_rx_results_notifier.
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
  void set_timing_notifier(ocudu::upper_phy_timing_notifier& notifier) override { timing = &notifier; }
  void set_error_notifier(ocudu::upper_phy_error_notifier& notifier) override { error = &notifier; }
  void stop() override { ++stops; }

  // As upper_phy_impl::set_rx_results_notifier of the pinned source.
  void set_rx_results_notifier(ocudu::upper_phy_rx_results_notifier& notifier) override { results.connect(notifier); }

  /// A decode of this upper PHY reports its result.
  void report(const ocudu::ul_pusch_results_data& result) { results.on_new_pusch_results_data(result); }

  ocudu::upper_phy_rx_results_notifier_wrapper results;
  ocudu::upper_phy_timing_notifier*            timing = nullptr;
  ocudu::upper_phy_error_notifier*             error  = nullptr;
  unsigned                                     stops  = 0;
};

/// A DU low as the pinned source makes one: it owns the upper PHY of every cell.
class pinned_du_low final : public ocudu::odu::du_low, public ocudu::du_operation_controller
{
public:
  explicit pinned_du_low(unsigned nof_cells) : cells(nof_cells) {}

  ocudu::du_operation_controller&       get_operation_controller() override { return *this; }
  ocudu::upper_phy&                     get_upper_phy(unsigned cell_id) override { return cells.at(cell_id); }
  ocudu::odu::du_low_metrics_collector* get_metrics_collector() override
  {
    return &part<ocudu::odu::du_low_metrics_collector>(11);
  }
  void start() override { ++starts; }
  void stop() override
  {
    for (pinned_upper_phy& cell : cells) {
      cell.stop();
    }
  }

  std::vector<pinned_upper_phy> cells;
  unsigned                      starts = 0;
};

/// The order in which one result is seen.
std::vector<std::string> seen;

/// A notifier that names itself for every PUSCH result and hands it on when it has a next one.
class named_notifier final : public ocudu::upper_phy_rx_results_notifier
{
public:
  explicit named_notifier(std::string name_, ocudu::upper_phy_rx_results_notifier* next_ = nullptr) :
    name(std::move(name_)), next(next_)
  {
  }

  void on_new_prach_results(const ocudu::ul_prach_results&) override {}
  void on_new_pusch_results_control(const ocudu::ul_pusch_results_control&) override {}
  void on_new_pusch_results_data(const ocudu::ul_pusch_results_data& result) override
  {
    seen.push_back(name + ":" + std::to_string(ocudu::to_value(result.rnti)));
    if (next != nullptr) {
      next->on_new_pusch_results_data(result);
    }
  }
  void on_new_pucch_results(const ocudu::ul_pucch_results&) override {}
  void on_new_srs_results(const ocudu::ul_srs_results&) override {}

private:
  std::string                           name;
  ocudu::upper_phy_rx_results_notifier* next;
};

/// The taps a binder made, as the receiver's side keeps them.
std::vector<std::unique_ptr<named_notifier>> taps;

/// As bind_receiver with a session: a tap in front of the notifier of the pinned source.
ocudu::upper_phy_rx_results_notifier& bind_tap(unsigned cell, ocudu::upper_phy_rx_results_notifier& real)
{
  taps.emplace_back(new named_notifier("tap" + std::to_string(cell), &real));
  return *taps.back();
}

/// As bind_receiver for a cell the plan does not name: what it was given.
ocudu::upper_phy_rx_results_notifier& bind_nothing(unsigned, ocudu::upper_phy_rx_results_notifier& real)
{
  return real;
}

/// What the constructor of the O-DU low of the pinned source does with the DU low it was given
/// (lib/du/du_low/o_du_low_impl.cpp): one connection per cell.
void connect_as_the_o_du_low_does(ocudu::odu::du_low& low, std::vector<named_notifier>& fapi)
{
  for (unsigned cell = 0; cell != fapi.size(); ++cell) {
    ocudu::upper_phy& upper = low.get_upper_phy(cell);
    upper.set_rx_results_notifier(fapi[cell]);
    upper.set_timing_notifier(part<ocudu::upper_phy_timing_notifier>(12));
    upper.set_error_notifier(part<ocudu::upper_phy_error_notifier>(13));
  }
}

ocudu::ul_pusch_results_data result_of(unsigned rnti)
{
  return ocudu::ul_pusch_results_data::create_discarded(
      ocudu::to_rnti(static_cast<std::uint16_t>(rnti)), ocudu::slot_point(1, 0, 7), ocudu::to_harq_id(0));
}

void connects_once()
{
  auto                        owned  = std::make_unique<pinned_du_low>(2);
  pinned_du_low&              pinned = *owned;
  isac_du::tapped_du_low      low(std::move(owned), 2, &bind_tap);
  std::vector<named_notifier> fapi;
  fapi.emplace_back("fapi0");
  fapi.emplace_back("fapi1");
  CHECK(low.connections(0) == 0 && low.connections(1) == 0 && taps.empty());
  connect_as_the_o_du_low_does(low, fapi);
  CHECK(low.connections(0) == 1);
  CHECK(low.connections(1) == 1);
  CHECK(taps.size() == 2);
  // A result of each cell reaches the tap of its cell first and the notifier of the pinned source second.
  pinned.cells[0].report(result_of(0x4601));
  pinned.cells[1].report(result_of(0x4602));
  pinned.cells[0].report(result_of(0x4603));
  const std::vector<std::string> wanted = {
      "tap0:17921", "fapi0:17921", "tap1:17922", "fapi1:17922", "tap0:17923", "fapi0:17923"};
  CHECK(seen == wanted);
  CHECK(pinned.cells[0].timing == &part<ocudu::upper_phy_timing_notifier>(12));
  CHECK(pinned.cells[1].error == &part<ocudu::upper_phy_error_notifier>(13));
}

void forwards_everything()
{
  auto           owned  = std::make_unique<pinned_du_low>(2);
  pinned_du_low& pinned = *owned;
  // One cell of two stands behind the adapter: the other one is the upper PHY of the pinned source itself.
  isac_du::tapped_du_low low(std::move(owned), 1, &bind_nothing);
  ocudu::upper_phy&      upper = low.get_upper_phy(0);
  CHECK(&upper != static_cast<ocudu::upper_phy*>(&pinned.cells[0]));
  CHECK(&low.get_upper_phy(1) == static_cast<ocudu::upper_phy*>(&pinned.cells[1]));
  CHECK(&low.get_upper_phy(0) == &upper);
  CHECK(&low.get_operation_controller() == static_cast<ocudu::du_operation_controller*>(&pinned));
  CHECK(low.get_metrics_collector() == &part<ocudu::odu::du_low_metrics_collector>(11));
  CHECK(&upper.get_operation_controller() == &part<ocudu::upper_phy_operation_controller>(0));
  CHECK(&upper.get_rx_symbol_handler() == &part<ocudu::upper_phy_rx_symbol_handler>(1));
  CHECK(&upper.get_timing_handler() == &part<ocudu::upper_phy_timing_handler>(2));
  CHECK(&upper.get_error_handler() == &part<ocudu::upper_phy_error_handler>(3));
  CHECK(&upper.get_downlink_processor_pool() == &part<ocudu::downlink_processor_pool>(4));
  CHECK(&upper.get_downlink_resource_grid_pool() == &part<ocudu::resource_grid_pool>(5));
  CHECK(&upper.get_uplink_request_processor() == &part<ocudu::uplink_request_processor>(6));
  CHECK(&upper.get_uplink_pdu_slot_repository() == &part<ocudu::uplink_pdu_slot_repository_pool>(7));
  CHECK(upper.get_metrics_collector() == &part<ocudu::upper_phy_metrics_collector>(8));
  const ocudu::upper_phy& fixed = upper;
  CHECK(&fixed.get_downlink_pdu_validator() == &part<ocudu::downlink_pdu_validator>(9));
  CHECK(&fixed.get_uplink_pdu_validator() == &part<ocudu::uplink_pdu_validator>(10));
  upper.set_timing_notifier(part<ocudu::upper_phy_timing_notifier>(12));
  upper.set_error_notifier(part<ocudu::upper_phy_error_notifier>(13));
  CHECK(pinned.cells[0].timing == &part<ocudu::upper_phy_timing_notifier>(12));
  CHECK(pinned.cells[0].error == &part<ocudu::upper_phy_error_notifier>(13));
  // The DU low stops as the DU low of the pinned source stops, through its own controller.
  low.get_operation_controller().stop();
  CHECK(pinned.cells[0].stops == 1 && pinned.cells[1].stops == 1);
  upper.stop();
  CHECK(pinned.cells[0].stops == 2 && pinned.cells[1].stops == 1);
  // A binder that returns what it was given: the notifier of the pinned source is connected, once.
  named_notifier fapi("fapi0");
  upper.set_rx_results_notifier(fapi);
  CHECK(low.connections(0) == 1 && low.connections(1) == 0 && low.connections(7) == 0);
  pinned.cells[0].report(result_of(0x4601));
  CHECK(seen == std::vector<std::string>{"fapi0:17921"});
}

constexpr const char* REFUSAL = "Results notifier already configured.";

void second_connection_is_fatal()
{
  auto                        owned  = std::make_unique<pinned_du_low>(1);
  pinned_du_low&              pinned = *owned;
  isac_du::tapped_du_low      low(std::move(owned), 1, &bind_tap);
  std::vector<named_notifier> fapi;
  fapi.emplace_back("fapi0");
  connect_as_the_o_du_low_does(low, fapi);
  CHECK(low.connections(0) == 1);
  int ends[2] = {-1, -1};
  if (::pipe(ends) != 0) {
    std::perror("du_low_tap_test: pipe");
    ++failures;
    return;
  }
  std::fflush(nullptr);
  const pid_t child = ::fork();
  if (child < 0) {
    std::perror("du_low_tap_test: fork");
    ++failures;
    return;
  }
  if (child == 0) {
    // The child says what the pinned source says on the pipe, and leaves no core file behind.
    struct rlimit none = {0, 0};
    ::setrlimit(RLIMIT_CORE, &none);
    ::dup2(ends[1], STDERR_FILENO);
    ::close(ends[0]);
    ::close(ends[1]);
    // What the first run of the binding did after the O-DU low was made.
    named_notifier late("late", &fapi[0]);
    pinned.cells[0].set_rx_results_notifier(late);
    std::_Exit(0);
  }
  ::close(ends[1]);
  std::string said;
  char        block[256];
  for (ssize_t count = ::read(ends[0], block, sizeof(block)); count > 0;
       count         = ::read(ends[0], block, sizeof(block))) {
    said.append(block, static_cast<std::size_t>(count));
  }
  ::close(ends[0]);
  int status = 0;
  CHECK(::waitpid(child, &status, 0) == child);
  std::printf("du_low_tap_test: a second connection of one cell: the pinned source said \"%s\"\n",
              said.substr(0, said.find('\n')).c_str());
  if (WIFEXITED(status)) {
    std::fprintf(stderr,
                 "du_low_tap_test: the pinned source accepted a second connection (status %d): its upper PHY "
                 "changed, and du_low_tap.h must be looked at again\n",
                 WEXITSTATUS(status));
  }
  CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
  CHECK(said.find(REFUSAL) != std::string::npos);
}

} // namespace

int main(int argc, char** argv)
{
  const std::string name = argc == 2 ? argv[1] : "";
  if (name == "connects_once") {
    connects_once();
  } else if (name == "forwards_everything") {
    forwards_everything();
  } else if (name == "second_connection_is_fatal") {
    second_connection_is_fatal();
  } else {
    std::fprintf(stderr, "usage: du_low_tap_test connects_once|forwards_everything|second_connection_is_fatal\n");
    return 2;
  }
  if (failures != 0) {
    std::fprintf(stderr, "du_low_tap_test: %s: %d check(s) failed\n", name.c_str(), failures);
    return 1;
  }
  std::printf("du_low_tap_test: %s: passed\n", name.c_str());
  return 0;
}
