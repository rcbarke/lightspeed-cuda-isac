// The observer of a scheduled DU on the ring (workshop step I-04, selector du_soak). See
// ring_handoff.h and obs_pool.h.
//
// The device side. Every kernel that writes the estimate of a PDU is enqueued on the stream the
// receiver reports before it calls the tap. The copy is enqueued on that stream, so the stream
// runs it before every later kernel of the same demodulator, and an event is recorded behind it:
// one event per credit, because more than one copy may be in flight. A completion asks its event
// for its state and never waits for it. No call here synchronizes a stream or the device while a
// decode runs. The staging of every credit is one page-locked allocation of the CUDA runtime.
//
// It uses the CUDA runtime API and no kernel. ASCII only.

#include "ring_handoff.h"
#include "../du_runtime.h"
#include "estimate_tap.h"
#include "obs_pool.h"
#include "observer_plan.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace isac_du {

namespace {

/// The copier of the pool: one asynchronous device-to-host copy and one event per credit.
class credit_device final : public credit_copier
{
public:
  explicit credit_device(std::size_t credits)
  {
    check(cudaGetDevice(&device), "the current CUDA device");
    done.assign(credits, nullptr);
    for (cudaEvent_t& event : done) {
      check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "the completion event of a copy");
    }
  }
  credit_device(const credit_device&)            = delete;
  credit_device& operator=(const credit_device&) = delete;
  ~credit_device() override
  {
    for (cudaEvent_t event : done) {
      if (event != nullptr) {
        cudaEventDestroy(event);
      }
    }
  }

  bool submit(std::size_t credit, const isac_estimate::producer_view& view, void* destination) noexcept override
  {
    if (view.device != device) {
      last.store(static_cast<int>(cudaErrorInvalidDevice), std::memory_order_relaxed);
      return false;
    }
    const cudaStream_t stream = static_cast<cudaStream_t>(view.stream);
    cudaError_t        status = cudaMemcpyAsync(destination, view.estimates, view.bytes, cudaMemcpyDeviceToHost, stream);
    if (status == cudaSuccess) {
      // From here on the copy is enqueued. Without its event its completion cannot be observed:
      // the capture ends as a failed submission and its staging is not read.
      status = cudaEventRecord(done[credit], stream);
    }
    if (status != cudaSuccess) {
      last.store(static_cast<int>(status), std::memory_order_relaxed);
      return false;
    }
    copies.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  isac_estimate::copy_state poll(std::size_t credit) noexcept override
  {
    const cudaError_t status = cudaEventQuery(done[credit]);
    if (status == cudaSuccess) {
      return isac_estimate::copy_state::complete;
    }
    if (status == cudaErrorNotReady) {
      return isac_estimate::copy_state::pending;
    }
    last.store(static_cast<int>(status), std::memory_order_relaxed);
    return isac_estimate::copy_state::failed;
  }

  isac_estimate::copy_state drain(std::size_t credit) noexcept override
  {
    const cudaError_t status = cudaEventSynchronize(done[credit]);
    if (status != cudaSuccess) {
      last.store(static_cast<int>(status), std::memory_order_relaxed);
      return isac_estimate::copy_state::failed;
    }
    return isac_estimate::copy_state::complete;
  }

  const char* stream_name() const noexcept override { return COPY_PRODUCER; }

  std::uint64_t submitted() const noexcept { return copies.load(std::memory_order_relaxed); }
  /// The name of the last CUDA status that was not a success, or an empty text.
  std::string last_error() const
  {
    const cudaError_t status = static_cast<cudaError_t>(last.load(std::memory_order_relaxed));
    return status == cudaSuccess ? std::string() : isac_estimate::cuda_text(status);
  }

private:
  static void check(cudaError_t status, const char* what)
  {
    if (status != cudaSuccess) {
      throw input_error(std::string("the CUDA runtime gave no ") + what + " (" + isac_estimate::cuda_text(status) + ")");
    }
  }

  int                        device = 0;
  std::vector<cudaEvent_t>   done;
  std::atomic<int>           last{static_cast<int>(cudaSuccess)};
  std::atomic<std::uint64_t> copies{0};
};

/// The observer that the patched demodulator calls. It translates and forwards, and holds no state.
class pool_tap final : public ocudu::pusch_resident_estimate_tap
{
public:
  explicit pool_tap(observer_pool& taker_) : taker(taker_) {}

  void on_estimate(const ocudu::pusch_resident_estimate& estimate) noexcept override
  {
    isac_estimate::producer_view view;
    view.estimates               = estimate.estimates;
    view.bytes                   = estimate.nof_bytes;
    view.stream                  = estimate.stream;
    view.device                  = estimate.device_id;
    view.launch                  = estimate.launch;
    view.rnti                    = estimate.rnti;
    view.sfn                     = estimate.sfn;
    view.slot                    = estimate.slot_index;
    view.numerology              = estimate.numerology;
    view.start_prb               = estimate.start_prb;
    view.nof_prb                 = estimate.nof_prb;
    view.contiguous              = estimate.contiguous;
    view.dmrs_symbol_mask        = estimate.dmrs_symbol_mask;
    view.nof_dmrs_symbols        = estimate.nof_dmrs_symbols;
    view.rx_ports                = estimate.nof_rx_ports;
    view.layers                  = estimate.nof_tx_layers;
    view.dmrs_type               = estimate.dmrs_type;
    view.dmrs_scaling            = estimate.dmrs_scaling;
    view.frequency_interpolation = estimate.frequency_interpolation;
    view.frequency_smoothing     = estimate.frequency_smoothing;
    view.resident                = estimate.resident_mode;
    taker.on_estimate(view);
  }

private:
  observer_pool& taker;
};

/// Everything the DU holds for the observer of one run. Members are declared in the order they
/// are created, so that the tap is taken away from the receiver before the pool goes, and the
/// page-locked memory is freed last.
class ring_observer
{
public:
  ring_observer(session& run_, const observer_plan& plan_) :
    run(run_), plan(plan_), seen(run_.seam(SEAM_OBSERVER, "ocudu::set_pusch_resident_estimate_tap"))
  {
    const grant_set& set   = run.book().members();
    const unsigned   ports = run.plan().grid.rx_ports;
    std::size_t      mask  = 0;
    for (std::size_t item = 0; item != set.size(); ++item) {
      isac_estimate::layout shape;
      shape.dmrs_symbols = static_cast<unsigned>(__builtin_popcount(set.at(item).dmrs_symbol_mask));
      shape.prbs         = set.at(item).prb_count;
      shape.rx_ports     = ports;
      payload_bytes      = shape.payload_bytes() > payload_bytes ? shape.payload_bytes() : payload_bytes;
      mask               = shape.mask_bytes() > mask ? shape.mask_bytes() : mask;
    }
    if (payload_bytes == 0) {
      throw input_error("the declared set of the run holds no estimate to observe");
    }
    obs::ring_config wanted;
    wanted.socket_path      = plan.socket;
    wanted.slot_count       = static_cast<std::uint32_t>(plan.credits);
    wanted.host_capacity    = static_cast<std::uint32_t>(sizeof(isac_transport::staged_host));
    wanted.mask_capacity    = static_cast<std::uint32_t>(mask);
    wanted.payload_capacity = static_cast<std::uint32_t>(payload_bytes);
    try {
      ring.reset(new obs::producer(wanted));
    } catch (const obs::ring_error& error) {
      throw input_error(std::string("the ring of the observer was not created: ") + error.what());
    }
    try {
      staging.reset(new isac_estimate::device_staging(plan.credits * payload_bytes));
    } catch (const std::exception& error) {
      throw input_error(error.what());
    }
    device.reset(new credit_device(plan.credits));
    pool_config config;
    config.credits           = plan.credits;
    config.numerology        = run.plan().book.numerology;
    config.rx_ports          = ports;
    config.max_payload_bytes = payload_bytes;
    config.staging           = staging->get();
    config.max_grants        = run.plan().book.max_grants;
    config.resolve_limit_ns  = static_cast<std::int64_t>(plan.timeout_us) * 1000;
    config.expire_ns         = static_cast<std::int64_t>(plan.expire_slots) * (1000000LL >> run.plan().book.numerology);
    config.service_ns        = static_cast<std::int64_t>(plan.service_us) * 1000;
    // The consumer first: a timed record exists in a slot of the ring only, and a sensor is warm
    // before the receiver exists. The DU has not started, so this wait holds no slot back.
    const std::int64_t before = now_ns();
    attached                  = ring->wait_attached(std::chrono::milliseconds(plan.attach_ms));
    waited_ms                 = static_cast<double>(now_ns() - before) / 1.0e6;
    if (!attached) {
      throw input_error("no consumer attached to the ring " + plan.socket + " within " + std::to_string(plan.attach_ms) +
                        " ms: a run with an observer plan publishes to a consumer. Start the sensor, or obs_tail, first.");
    }
    first_epoch = ring->epoch();
    pool.reset(new observer_pool(*ring, *device, config));
    tap.reset(new pool_tap(*pool));
    try {
      registered.reset(new isac_estimate::tap_registration(*tap));
    } catch (const std::exception& error) {
      throw input_error(error.what());
    }
    run.installed(SEAM_OBSERVER);
  }

  void admit(const long* lines, std::size_t count, std::uint64_t generation) noexcept
  {
    if (run.closing()) {
      pool->close(); // an estimate without a capture is one of a grant behind the close from here on
    }
    for (std::size_t position = 0; position != count; ++position) {
      const line& item = run.book().lines()[static_cast<std::size_t>(lines[position])];
      if (item.member < 0) {
        continue;
      }
      opportunity wanted;
      wanted.grant            = lines[position];
      wanted.sequence         = item.sequence;
      wanted.ledger_epoch     = item.epoch;
      wanted.absolute_slot    = item.absolute_slot;
      wanted.cell             = item.grant.cell;
      wanted.rnti             = item.grant.rnti;
      wanted.sfn              = item.grant.slot.sfn;
      wanted.slot             = item.grant.slot.slot;
      wanted.start_prb        = item.grant.bwp_start + item.grant.prb_start;
      wanted.nof_prb          = item.grant.prb_count;
      wanted.dmrs_type        = item.grant.dmrs_type;
      wanted.dmrs_symbol_mask = item.grant.dmrs_symbol_mask;
      wanted.member           = item.member;
      wanted.grid_generation  = generation;
      pool->admit(wanted);
    }
  }

  void complete(long index) noexcept { pool->complete(index); }

  void finish()
  {
    pool->close();
    registered.reset(); // the tap is taken away from the receiver: no estimate arrives from here on
    pool->finish();
    const pool_counts counted = pool->counts();
    seen.store(counted.estimates, std::memory_order_relaxed);
    // The consumer releases what it still holds, and is then told that no record follows.
    const std::uint64_t        unreleased = ring->drain(std::chrono::milliseconds(plan.drain_ms));
    const bool                 still      = ring->attached();
    const obs::producer_counts circle     = ring->counts();
    ring->finish();
    write(counted, circle, unreleased, still);
    std::cout << "du_gnb: observer published " << counted.published << " of " << counted.offered
              << " admitted grants to the ring, " << counted.dropped << " without a credit, " << unreleased
              << " not released by the consumer" << std::endl;
  }

private:
  void write(const pool_counts& counted, const obs::producer_counts& circle, std::uint64_t unreleased, bool still)
  {
    const std::string directory = run.plan().output_dir;
    {
      std::ofstream list(directory + "/" + OBSERVER_LINES_FILE, std::ios::binary);
      pool->write_lines(list, run.plan().run_id);
      if (!list.good()) {
        throw input_error("cannot write " + std::string(OBSERVER_LINES_FILE) + " into " + directory);
      }
    }
    const counters radio = run.book().counts();
    const std::uint64_t ended = counted.published + counted.dropped + counted.absent + counted.refused + counted.failed +
                                counted.abandoned;
    std::ofstream out(directory + "/" + OBSERVER_REPORT_FILE, std::ios::binary);
    out << "{\n  \"schema\": \"" << OBSERVER_RUN_SCHEMA << "\",\n  \"run_id\": \"" << run.plan().run_id
        << "\",\n  \"arm\": \"" << run.plan().arm << "\",\n  \"label\": \"" << plan.label
        << "\",\n  \"evidence\": \"timed\",\n  \"digest\": \"none\",\n  \"stage\": \"" << isac_estimate::STAGE_O3
        << "\",\n  \"layout\": \"" << isac_estimate::LAYOUT_O3_FP16 << "\",\n  \"copy_stream\": \"" << pool->copy_stream()
        << "\",\n  \"landing\": \"" << isac_estimate::LANDING_STAGING << "\",\n  \"socket\": \"" << plan.socket
        << "\",\n  \"credits\": " << plan.credits << ",\n  \"payload_capacity\": " << payload_bytes
        << ",\n  \"timeout_us\": " << plan.timeout_us << ",\n  \"expire_slots\": " << plan.expire_slots
        << ",\n  \"service_us\": " << plan.service_us << ",\n  \"consumer\": {\"attached\": "
        << (attached ? "true" : "false") << ", \"waited_ms\": " << waited_ms << ", \"first_epoch\": " << first_epoch
        << ", \"attached_at_end\": " << (still ? "true" : "false") << ", \"unreleased\": " << unreleased
        << ", \"drain_ms\": " << plan.drain_ms << "},\n  \"pool\": {\"offered\": " << counted.offered
        << ", \"taken\": " << counted.taken << ", \"returned\": " << counted.returned << ", \"open\": " << counted.open
        << ", \"published\": " << counted.published << ", \"dropped\": " << counted.dropped << ", \"absent\": "
        << counted.absent << ", \"refused\": " << counted.refused << ", \"failed\": " << counted.failed
        << ", \"abandoned\": " << counted.abandoned << ", \"pending\": " << counted.pending << ", \"probes\": "
        << counted.probes << ", \"estimates\": " << counted.estimates << ", \"unexpected\": " << counted.unexpected
        << ", \"after_close\": " << counted.after_close << ", \"stale_completions\": " << counted.stale_completions
        << ", \"late_copies\": " << counted.late_copies << ", \"epochs\": " << counted.epochs << ", \"high_water\": "
        << counted.high_water << ", \"held_high_water\": " << counted.held_high_water << ", \"lock_spins\": "
        << counted.lock_spins << "},\n  \"ring\": {\"admitted\": " << circle.admitted << ", \"published\": "
        << circle.published << ", \"dropped\": " << circle.dropped << ", \"cancelled\": " << circle.cancelled
        << ", \"reclaimed\": " << circle.reclaimed << ", \"released\": " << circle.released << ", \"pending\": "
        << circle.pending << ", \"faults\": " << circle.faults << ", \"epochs\": " << circle.epochs << ", \"refused\": "
        << circle.refused << ", \"wakes\": " << circle.wakes << ", \"window_calls\": " << circle.window_calls
        << ", \"max_depth\": " << circle.max_depth << "},\n  \"ledger\": {\"offered\": " << radio.offered
        << ", \"admitted\": " << radio.admitted << ", \"dispatched\": " << radio.dispatched << ", \"completions\": "
        << radio.completions << ", \"after_close\": " << radio.after_close << ", \"unknown_completions\": "
        << radio.unknown_completions << "},\n  \"copier\": {\"submitted\": " << device->submitted()
        << ", \"last_error\": \"" << device->last_error() << "\"},\n  \"reconciled\": {\"lines\": "
        << (ended == counted.offered && counted.pending == 0 ? "true" : "false") << ", \"credits\": "
        << (counted.taken == counted.returned && counted.open == 0 ? "true" : "false") << ", \"ring\": "
        << (circle.published == counted.published ? "true" : "false") << ", \"probes\": "
        << (circle.cancelled == counted.probes ? "true" : "false") << "}\n}\n";
    if (!out.good()) {
      throw input_error("cannot write " + std::string(OBSERVER_REPORT_FILE) + " into " + directory);
    }
  }

  session&                                         run;
  observer_plan                                    plan;
  std::atomic<std::uint64_t>&                      seen;
  std::size_t                                      payload_bytes = 0;
  std::unique_ptr<isac_estimate::device_staging>   staging;
  std::unique_ptr<obs::producer>                   ring;
  std::unique_ptr<credit_device>                   device;
  std::unique_ptr<observer_pool>                   pool;
  std::unique_ptr<pool_tap>                        tap;
  std::unique_ptr<isac_estimate::tap_registration> registered;
  bool                                             attached    = false;
  double                                           waited_ms   = 0.0;
  std::uint64_t                                    first_epoch = 0;
};

std::unique_ptr<ring_observer> watcher;

} // namespace

void prepare_observer(session& run)
{
  const char* path = std::getenv(OBSERVER_VARIABLE);
  if (path == nullptr || *path == '\0' || watcher) {
    return;
  }
  const observer_plan plan = read_observer_plan(path);
  if (run.tapped()) {
    throw input_error("the plan asks for the audited tap 'o3' and the environment names an observer plan: the receiver "
                      "has one tap. An arm that publishes to a ring names the tap 'none' in its plan.");
  }
  if (plan.run_id != run.plan().run_id || plan.arm != run.plan().arm) {
    throw input_error("the observer plan is of the run " + plan.run_id + " and the arm " + plan.arm +
                      ", and the plan of the DU of " + run.plan().run_id + " and " + run.plan().arm);
  }
  watcher.reset(new ring_observer(run, plan));
  std::cout << "du_gnb: observer ring " << plan.socket << ", timed, " << plan.credits << " credits, copy stream "
            << plan.copy_stream << ", label " << plan.label << ", consumer attached" << std::endl;
}

void observe_grants(session&, const long* lines, std::size_t count, std::uint64_t generation) noexcept
{
  if (watcher) {
    watcher->admit(lines, count, generation);
  }
}

void observe_result(long index) noexcept
{
  if (watcher) {
    watcher->complete(index);
  }
}

void finish_observer(session&)
{
  if (!watcher) {
    return;
  }
  try {
    watcher->finish();
  } catch (const std::exception& error) {
    // The records of the grants are written behind this: a fault here must not lose them.
    std::cerr << "du_gnb: the records of the observer were not written: " << error.what() << std::endl;
  }
  watcher.reset();
}

} // namespace isac_du
