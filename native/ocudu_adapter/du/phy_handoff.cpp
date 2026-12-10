// The receiver's side of the grant binding (Sprint 5.1, selector du_grants). Part 2 of two.
//
// This part belongs to the PHY of OCUDU and stays with it. It stands where the upper PHY reports
// what it decoded, keys every result of a PUSCH to the grant the ledger holds for it, and hands
// the identity of a grant to the capture core of Sprint 5.2 before the decode of that grant can
// start. It forwards every result unchanged, and the CRC flag it records is the receiver's own:
// the test mode of the pinned DU forces an acknowledgement towards its MAC, above this point.
//
// Where it enters. The upper PHY of the pinned source accepts the notifier of its results once,
// and the pinned source connects it itself, in the constructor of its O-DU low: a second
// connection is a fatal error there. The O-DU low is built around the DU low that
// ocudu::odu::make_du_low returns. The executable of the adapter is linked with the option
// --wrap for that function: the function below calls the function of the pinned source and
// hands on its DU low behind the interface of a DU low (du_low_tap.h), so that the one
// connection the pinned source makes for a cell passes bind_receiver, and what is connected is
// this side with the notifier of the pinned source behind it. No file of the pinned source is
// edited, and none is copied.
//
// The capture, from Sprint 5.2. The capture core takes its expectation from the PDU of the
// decode that is about to start, and expect is to be called by the thread that hands that PDU
// to the processor. At the pinned commit that thread is the thread of the radio unit: its
// notification of the last symbol of an allocation runs uplink_processor_impl::process_pusch,
// which enqueues the decode on the PUSCH executor of the upper PHY. The ingress therefore calls
// expect_estimates on that thread before it hands the first symbol of a slot over, and no
// decode of that slot can have started. The demodulator calls the tap inside the decode, on a
// thread of the PUSCH executor, and the result of the decode arrives here, where the capture is
// resolved. One capture is open at a time, as the core requires: a grant whose slot arrives
// while the capture of the grant before it is still open is counted as skipped and not captured.
// The copy is enqueued on the producer's own stream: a DU decodes PDUs back to back.
//
// The capture runs in the mode audit and publishes to no ring: the payload of a captured
// estimate is kept in memory, up to the number the plan names, and written after the DU has
// stopped. The ring and the timed mode of a DU belong to Sprint 5.3: its pass in the workshop
// step I-04 is soak/. A run whose environment names an observer plan publishes through the pool
// of soak/obs_pool.h, and this file hands over to it in four places (soak/ring_handoff.h): before
// the O-DU low is made, before the grid of a slot is handed over, when a result arrives and
// after the DU has stopped. A run without an observer plan is the run of Sprint 5.1.
//
// ASCII only.

#include "du_low_tap.h"
#include "du_runtime.h"
#include "soak/ring_handoff.h"
#include "ocudu/du/du_low/du_low.h"
#include "ocudu/du/du_low/du_low_config.h"
#include "ocudu/du/du_low/du_low_factory.h"
#include "ocudu/phy/upper/upper_phy.h"
#include "ocudu/phy/upper/upper_phy_rx_results_notifier.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sys/stat.h>
#include <vector>

#ifdef ISAC_O3_ROUTE
#include "estimate_tap.h"
#endif

#if !defined(ISAC_SYMBOL_MAKE_DU_LOW)
#error "phy_handoff.cpp belongs to the adapter build with the gNB import: the build names the wrapped symbol"
#endif
#define ISAC_TEXT_(value) #value
#define ISAC_TEXT(value) ISAC_TEXT_(value)

namespace isac_du {

namespace {

#ifdef ISAC_O3_ROUTE

constexpr const char* ESTIMATE_SCHEMA = "du-estimate/v1";
constexpr const char* ESTIMATES_DIR   = "estimates";
constexpr const char* ESTIMATES_FILE  = "estimates.jsonl";

/// The capture of the receiver's estimate for the grants of one run.
class estimate_keeper
{
public:
  explicit estimate_keeper(session& run_) : run(run_), seen(run_.seam(SEAM_TAP, "ocudu::set_pusch_resident_estimate_tap"))
  {
    const grant_set& set   = run.book().members();
    const unsigned   ports = run.plan().grid.rx_ports;
    for (std::size_t item = 0; item != set.size(); ++item) {
      const member&           bound = set.at(item);
      isac_estimate::layout   shape;
      shape.dmrs_symbols = static_cast<unsigned>(__builtin_popcount(bound.dmrs_symbol_mask));
      shape.prbs         = bound.prb_count;
      shape.rx_ports     = ports;
      payload_bytes      = shape.payload_bytes() > payload_bytes ? shape.payload_bytes() : payload_bytes;
      mask_bytes         = shape.mask_bytes() > mask_bytes ? shape.mask_bytes() : mask_bytes;
    }
    isac_estimate::capture_config wanted;
    wanted.mode             = isac_replay::evidence::audit;
    wanted.slot_landing     = false;
    wanted.resolve_limit_ns = static_cast<std::int64_t>(run.plan().tap.timeout_us) * 1000;
    route.reset(new isac_estimate::device_route(run.plan().tap.copy_stream == isac_estimate::COPY_SIDE, payload_bytes,
                                                nullptr, wanted));
    // One prepared decode per member and frame number: the expectation of a capture names the
    // frame, and nothing may be prepared once the run has begun.
    std::vector<unsigned> antenna_map(ports);
    for (unsigned port = 0; port != ports; ++port) {
      antenna_map[port] = port;
    }
    const unsigned per_frame = slots_per_frame(run.plan().book.numerology);
    for (std::size_t item = 0; item != set.size(); ++item) {
      const member& bound = set.at(item);
      for (unsigned sfn = 0; sfn != NOF_SFNS; ++sfn) {
        isac_observer::bound_slot slot;
        slot.opportunity_id = bound.member_id;
        slot.cell           = bound.cell;
        slot.ue             = bound.rnti;
        slot.sfn            = sfn;
        slot.slot           = bound.slot;
        slot.absolute_slot  = static_cast<std::uint64_t>(sfn) * per_frame + bound.slot;
        isac_estimate::expectation expected;
        expected.rnti             = bound.rnti;
        expected.sfn              = sfn;
        expected.slot             = bound.slot;
        expected.start_prb        = bound.bwp_start + bound.prb_start;
        expected.nof_prb          = bound.prb_count;
        expected.rx_ports         = ports;
        expected.dmrs_type        = bound.dmrs_type;
        expected.dmrs_symbol_mask = bound.dmrs_symbol_mask;
        route->captures().prepare(slot, expected, antenna_map, 0, static_cast<std::uint32_t>(item));
      }
    }
    route->captures().reserve(run.plan().book.max_grants);
    keep = run.plan().tap.keep;
    payloads.resize(keep * payload_bytes);
    masks.resize(keep * mask_bytes);
    kept.reserve(keep);
    route->open();
    run.installed(SEAM_TAP);
  }

  /// The thread of the radio unit, before the first symbol of the slot of this grant is handed over.
  void expect(long index, std::uint64_t generation) noexcept
  {
    const long open = open_line.load(std::memory_order_acquire);
    if (open >= 0) {
      // The capture of an earlier grant is open. When that grant has ended in the ledger, its
      // decode is over or lost: the capture is closed here. Otherwise this grant is not captured.
      if (!run.book().ended(open) || !close_open(open)) {
        ++run.tap().skipped;
        return;
      }
    }
    const line& item = run.book().lines()[static_cast<std::size_t>(index)];
    if (item.member < 0) {
      return;
    }
    isac_replay::ticket grid;
    grid.grid       = item.grant.cell;
    grid.generation = generation;
    try {
      open_line.store(index, std::memory_order_release);
      route->captures().expect(static_cast<std::size_t>(item.member) * NOF_SFNS + item.grant.slot.sfn, grid);
      ++run.tap().expected;
    } catch (const std::exception&) {
      open_line.store(-1, std::memory_order_release);
      ++run.tap().failed;
    }
  }

  /// A thread of the receiver, when the result of this grant has arrived.
  void resolve(long index) noexcept
  {
    if (open_line.load(std::memory_order_acquire) == index) {
      close_open(index);
    }
  }

  void finish()
  {
    route->close();
    const long open = open_line.load(std::memory_order_acquire);
    if (open >= 0) {
      close_open(open);
    }
    run.tap().unexpected = route->captures().unexpected() + route->captures().overruns();
    run.tap().kept       = kept.size();
    seen.store(route->copier_of().submitted(), std::memory_order_relaxed);
    if (!route->copier_of().last_error().empty()) {
      run.tap().note = "the last CUDA status of the copier that was no success: " + route->copier_of().last_error();
    }
    route->captures().settle();
    write();
  }

private:
  struct kept_estimate {
    long                           index = -1;
    isac_estimate::capture_line    capture;
    isac_estimate::layout          shape;
    unsigned                       start_prb = 0;
  };

  /// Closes the open capture once, whichever thread comes first.
  bool close_open(long index) noexcept
  {
    if (resolving.test_and_set(std::memory_order_acquire)) {
      return false;
    }
    bool closed = false;
    if (open_line.load(std::memory_order_acquire) == index) {
      try {
        const isac_estimate::capture_line& done = route->captures().resolve();
        tap_report&                        tally = run.tap();
        switch (done.result) {
          case isac_estimate::outcome::captured:
          case isac_estimate::outcome::published:
            ++tally.captured;
            if (kept.size() < keep && done.landed && route->captures().payload() != nullptr) {
              const isac_estimate::layout shape = route->captures().expected_of(done.handle).shape();
              kept_estimate               item;
              item.index     = index;
              item.capture   = done;
              item.shape     = shape;
              item.start_prb = route->captures().expected_of(done.handle).start_prb;
              std::memcpy(payloads.data() + kept.size() * payload_bytes, route->captures().payload(),
                          shape.payload_bytes());
              std::memcpy(masks.data() + kept.size() * mask_bytes, route->captures().mask(), shape.mask_bytes());
              kept.push_back(item); // inside the reserved list: no allocation
            }
            break;
          case isac_estimate::outcome::absent:
            ++tally.absent;
            break;
          case isac_estimate::outcome::refused:
            ++tally.refused;
            break;
          default:
            ++tally.failed;
            break;
        }
      } catch (const std::exception&) {
        ++run.tap().failed;
      }
      open_line.store(-1, std::memory_order_release);
      closed = true;
    }
    resolving.clear(std::memory_order_release);
    return closed;
  }

  void write()
  {
    if (kept.empty()) {
      return;
    }
    const std::string directory = run.plan().output_dir;
    if (::mkdir((directory + "/" + ESTIMATES_DIR).c_str(), 0777) != 0) {
      throw input_error(directory + " holds estimates already, or cannot hold them. A run is never overwritten.");
    }
    std::ofstream list(directory + "/" + ESTIMATES_FILE, std::ios::binary);
    for (std::size_t position = 0; position != kept.size(); ++position) {
      const kept_estimate& item = kept[position];
      const line&          held = run.book().lines()[static_cast<std::size_t>(item.index)];
      char                 name[48];
      std::snprintf(name, sizeof(name), "%s/%04zu", ESTIMATES_DIR, position);
      const std::uint8_t* payload = payloads.data() + position * payload_bytes;
      {
        std::ofstream file(directory + "/" + name + ".cfp16", std::ios::binary);
        file.write(reinterpret_cast<const char*>(payload), static_cast<std::streamsize>(item.shape.payload_bytes()));
        std::ofstream mask(directory + "/" + name + ".mask", std::ios::binary);
        mask.write(reinterpret_cast<const char*>(masks.data() + position * mask_bytes),
                   static_cast<std::streamsize>(item.shape.mask_bytes()));
        if (!file.good() || !mask.good()) {
          throw input_error("cannot write an estimate into " + directory);
        }
      }
      const isac_estimate::capture_line& done = item.capture;
      list << "{\"schema\": \"" << ESTIMATE_SCHEMA << "\", \"key\": \"" << ledger::key_of(held) << "\", \"sequence\": "
           << held.sequence << ", \"file\": \"" << name << ".cfp16\", \"mask_file\": \"" << name << ".mask\", \"sha256\": \""
           << isac_replay::sha256_hex(payload, item.shape.payload_bytes()) << "\", \"stage\": \""
           << isac_estimate::STAGE_O3 << "\", \"layout\": \"" << isac_estimate::LAYOUT_O3_FP16 << "\", \"dtype\": \""
           << isac_estimate::DTYPE_CFP16 << "\", \"shape\": [" << item.shape.dmrs_symbols << ", " << item.shape.prbs
           << ", " << item.shape.rx_ports << ", " << isac_estimate::SUBCARRIERS_PER_PRB << "], \"first_subcarrier\": "
           << item.start_prb * isac_estimate::SUBCARRIERS_PER_PRB << ", \"dmrs_symbol_mask\": "
           << done.producer.dmrs_symbol_mask << ", \"valid\": " << done.counts.valid << ", \"holes\": "
           << done.counts.holes << ", \"nonzero\": " << done.counts.nonzero << ", \"launch\": " << done.producer.launch
           << ", \"dmrs_scaling\": " << done.producer.dmrs_scaling << ", \"frequency_smoothing\": "
           << (done.producer.frequency_smoothing ? "true" : "false") << ", \"resident\": "
           << (done.producer.resident ? "true" : "false") << ", \"copy_stream\": \"" << done.copy_stream
           << "\", \"landing\": \"" << done.landing << "\", \"grid_generation\": " << done.grid.generation
           << ", \"submit_us\": " << done.submit_us << ", \"resolve_us\": " << done.resolve_us << ", \"polls\": "
           << done.polls << "}\n";
    }
    if (!list.good()) {
      throw input_error("cannot write " + std::string(ESTIMATES_FILE) + " into " + directory);
    }
  }

  session&                                     run;
  std::atomic<std::uint64_t>&                  seen;
  std::unique_ptr<isac_estimate::device_route> route;
  std::size_t                                  payload_bytes = 0;
  std::size_t                                  mask_bytes    = 0;
  std::size_t                                  keep          = 0;
  std::vector<std::uint8_t>                    payloads;
  std::vector<std::uint8_t>                    masks;
  std::vector<kept_estimate>                   kept;
  std::atomic<long>                            open_line{-1};
  std::atomic_flag                             resolving = ATOMIC_FLAG_INIT;
};

std::unique_ptr<estimate_keeper> keeper;

#endif // ISAC_O3_ROUTE

/// Reads the PUSCH results of one cell and forwards every result.
class results_tap final : public ocudu::upper_phy_rx_results_notifier
{
public:
  results_tap(session& run_, unsigned cell_, ocudu::upper_phy_rx_results_notifier& real_) :
    run(run_), calls(run_.seam(SEAM_RECEIVER, "ocudu::odu::make_du_low")), cell(cell_), real(real_)
  {
  }

  void on_new_prach_results(const ocudu::ul_prach_results& result) override { real.on_new_prach_results(result); }
  void on_new_pusch_results_control(const ocudu::ul_pusch_results_control& result) override
  {
    real.on_new_pusch_results_control(result);
  }
  void on_new_pusch_results_data(const ocudu::ul_pusch_results_data& result) override
  {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (result.slot.valid()) {
      completion done;
      done.cell            = cell;
      done.slot.numerology = result.slot.numerology();
      done.slot.sfn        = result.slot.sfn();
      done.slot.slot       = result.slot.slot_index();
      done.rnti            = ocudu::to_value(result.rnti);
      done.harq_id         = static_cast<unsigned>(result.harq_id);
      done.crc_ok          = result.decoder_result.tb_crc_ok;
      // A PDU that the uplink processor gave up is reported without a code block and without a pass.
      done.discarded  = !result.decoder_result.tb_crc_ok && result.decoder_result.nof_codeblocks_total == 0;
      done.codeblocks = result.decoder_result.nof_codeblocks_total;
      done.resident   = result.decoder_result.acceleration_pipeline_timing.valid;
      done.bytes      = result.payload.empty() ? nullptr : result.payload.data();
      done.nof_bytes  = result.payload.size();
      const std::optional<float> sinr = result.csi.get_sinr_dB();
      done.sinr_db                    = sinr.has_value() ? sinr.value() : 0.0F;
      done.t_ns                       = now_ns();
      const long index                = run.book().complete(done);
#ifdef ISAC_O3_ROUTE
      if (index >= 0 && keeper) {
        keeper->resolve(index);
      }
      if (index >= 0) {
        observe_result(index); // the observer on the ring, where the run has one
      }
#else
      (void)index;
#endif
    }
    real.on_new_pusch_results_data(result);
  }
  void on_new_pucch_results(const ocudu::ul_pucch_results& result) override { real.on_new_pucch_results(result); }
  void on_new_srs_results(const ocudu::ul_srs_results& result) override { real.on_new_srs_results(result); }

private:
  session&                              run;
  std::atomic<std::uint64_t>&           calls;
  unsigned                              cell;
  ocudu::upper_phy_rx_results_notifier& real;
};

std::vector<std::unique_ptr<results_tap>> taps;

} // namespace

ocudu::upper_phy_rx_results_notifier& bind_receiver(unsigned cell, ocudu::upper_phy_rx_results_notifier& real)
{
  session* run = active_session();
  if (run == nullptr || cell >= run->plan().cells) {
    return real;
  }
  taps.emplace_back(new results_tap(*run, cell, real));
  run->installed(SEAM_RECEIVER);
  return *taps.back();
}

void expect_estimates(unsigned, const long* lines, std::size_t count, std::uint64_t generation) noexcept
{
#ifdef ISAC_O3_ROUTE
  if (keeper && count != 0) {
    // One capture is open at a time: the first admitted grant of the slot is the one that is captured.
    keeper->expect(lines[0], generation);
    if (count > 1) {
      active_session()->tap().skipped += count - 1;
    }
  }
  session* run = active_session();
  if (run != nullptr && count != 0) {
    observe_grants(*run, lines, count, generation); // the observer on the ring, where the run has one
  }
#else
  (void)lines;
  (void)count;
  (void)generation;
#endif
}

void finish_receiver()
{
#ifdef ISAC_O3_ROUTE
  if (keeper) {
    keeper->finish();
    keeper.reset();
  }
  session* run = active_session();
  if (run != nullptr) {
    finish_observer(*run);
  }
#endif
  taps.clear();
}

namespace {

/// Before the O-DU low is built: what the receiver's side needs for the whole run. The DU low of
/// the pinned source exists by now, so its device context does too.
void prepare_receiver(session& run)
{
#ifdef ISAC_O3_ROUTE
  // The observer on the ring, where the environment names an observer plan. It waits for its consumer.
  prepare_observer(run);
#else
  const char* observer = std::getenv(OBSERVER_VARIABLE);
  if (observer != nullptr && *observer != '\0') {
    throw input_error("the environment names an observer plan, and this executable was built without the route to the "
                      "receiver's estimate. Build it against the patched receiver: python scripts/native_du.py build");
  }
#endif
  if (!run.tapped()) {
    return;
  }
#ifdef ISAC_O3_ROUTE
  if (!keeper) {
    keeper.reset(new estimate_keeper(run));
  }
#else
  throw input_error("the plan asks for the tap 'o3', and this executable was built without the route to the "
                    "receiver's estimate. Build it against the patched receiver: python scripts/native_du.py build");
#endif
}

} // namespace

/// The function of the pinned source.
std::unique_ptr<ocudu::odu::du_low> real_make_du_low(const ocudu::odu::du_low_config& config,
                                                     ocudu::odu::du_low_dependencies&& deps)
    __asm__("__real_" ISAC_TEXT(ISAC_SYMBOL_MAKE_DU_LOW));

/// What every caller of ocudu::odu::make_du_low reaches in this executable.
std::unique_ptr<ocudu::odu::du_low> wrap_make_du_low(const ocudu::odu::du_low_config& config,
                                                     ocudu::odu::du_low_dependencies&& deps)
    __asm__("__wrap_" ISAC_TEXT(ISAC_SYMBOL_MAKE_DU_LOW));

std::unique_ptr<ocudu::odu::du_low> wrap_make_du_low(const ocudu::odu::du_low_config& config,
                                                     ocudu::odu::du_low_dependencies&& deps)
{
  const unsigned                      nof_cells = static_cast<unsigned>(config.cells.size());
  std::unique_ptr<ocudu::odu::du_low> low       = real_make_du_low(config, std::move(deps));
  session*                            run       = active_session();
  if (run == nullptr || !low) {
    return low;
  }
  try {
    prepare_receiver(*run);
  } catch (const std::exception& error) {
    // The DU is half built and its workers run: the process ends here, without their destructors.
    std::cerr << "du_gnb: " << error.what() << std::endl;
    std::fflush(nullptr);
    std::_Exit(2);
  }
  // The O-DU low of the pinned source connects the upper PHY of each cell once, through this
  // DU low: bind_receiver is in that connection, and nothing connects a second time.
  return std::unique_ptr<ocudu::odu::du_low>(new tapped_du_low(std::move(low), nof_cells, &bind_receiver));
}

} // namespace isac_du
