// Unit cases of the observer pool of a scheduled DU (workshop step I-04, selector du_soak).
//
// The target links the pool, the capture core of Sprint 5.2 with its glue, the grant binding core
// of Sprint 5.1 and the ring, and nothing else: no OCUDU library, no CUDA and no test framework.
// The device is a fake: one buffer that every launch overwrites, and one copy per credit that
// completes when the case says so. A copy takes the bytes of the buffer when it is submitted, as
// a copy on the producer's own stream is run before a later launch. The consumer is the one of
// the ring library, in this process. The ledger of the first case is the one of the DU.
//
//     obs_pool_test             run every case
//     obs_pool_test NAME        run one case (CTest registers each)
//     obs_pool_test --list      print the case names
//
// alloc_count.cpp of transport/tests replaces the global allocation functions, so that a case
// can count allocations. ASCII only.

#include "core/record.h"
#include "grant_core.h"
#include "obs_pool.h"
#include "obs_publisher.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

// Allocations of this process so far, counted by the replaced allocation functions of alloc_count.cpp.
std::uint64_t allocation_count();

using namespace isac_du;
using isac_estimate::copy_state;
using isac_estimate::producer_view;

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

#define CHECK_THROWS(statement, text)                                                                                  \
  do {                                                                                                                 \
    bool thrown_ = false;                                                                                              \
    try {                                                                                                              \
      statement;                                                                                                       \
    } catch (const std::exception& error_) {                                                                           \
      thrown_ = true;                                                                                                  \
      if (std::string(error_.what()).find(text) == std::string::npos) {                                                \
        failed(__FILE__, __LINE__, std::string("message '") + error_.what() + "' lacks '" + (text) + "'");             \
      }                                                                                                                \
    }                                                                                                                  \
    if (!thrown_) {                                                                                                    \
      failed(__FILE__, __LINE__, "no exception from " #statement);                                                     \
    }                                                                                                                  \
  } while (false)

// The cell of the demonstration and the region wide of the launch profile: blocks 10 to 41 of 51,
// DM-RS on the symbols 2 and 11, four receive ports.
constexpr unsigned      RNTI      = 0x1234;
constexpr std::uint32_t DMRS      = (1U << 2) | (1U << 11);
constexpr unsigned      START_PRB = 10;
constexpr unsigned      PRBS      = 32;
constexpr unsigned      PORTS     = 4;
constexpr std::size_t   ELEMENTS  = 2 * PRBS * PORTS * 12; // 3072
constexpr std::size_t   BYTES     = ELEMENTS * 4;          // 12288

/// The fake device. One buffer, as the kernel handle of the receiver has one, and one copy per credit.
class fake_device final : public credit_copier
{
public:
  explicit fake_device(std::size_t credits) : shadows(credits, std::vector<std::uint8_t>(BYTES)), copies(credits)
  {
    for (copy& item : copies) {
      item.state.store(IDLE);
    }
  }

  /// Writes one estimate into the device buffer: every element has the value of this launch.
  producer_view launch(unsigned sfn, unsigned slot, float value, unsigned nof_prb = PRBS)
  {
    const std::uint16_t real = isac_estimate::float_to_half(value), imaginary = isac_estimate::float_to_half(-value);
    for (std::size_t element = 0; element != ELEMENTS; ++element) {
      std::memcpy(buffer + 4 * element, &real, 2);
      std::memcpy(buffer + 4 * element + 2, &imaginary, 2);
    }
    producer_view view;
    view.estimates        = buffer;
    view.bytes            = static_cast<std::size_t>(2) * nof_prb * PORTS * 12 * 4;
    view.stream           = this;
    view.launch           = ++launches;
    view.rnti             = RNTI;
    view.sfn              = sfn;
    view.slot             = slot;
    view.numerology       = 1;
    view.start_prb        = START_PRB;
    view.nof_prb          = nof_prb;
    view.dmrs_symbol_mask = DMRS;
    view.nof_dmrs_symbols = 2;
    view.rx_ports         = PORTS;
    view.layers           = 1;
    view.dmrs_type        = 1;
    view.dmrs_scaling     = 1.41253757F;
    view.resident         = true;
    return view;
  }

  bool submit(std::size_t credit, const producer_view& view, void* destination) noexcept override
  {
    if (fail_submit) {
      return false;
    }
    copy& item = copies[credit];
    std::memcpy(shadows[credit].data(), view.estimates, view.bytes); // ordered before every later launch
    item.destination = destination;
    item.bytes       = view.bytes;
    submitted.fetch_add(1, std::memory_order_relaxed);
    if (immediate) {
      std::memcpy(destination, shadows[credit].data(), view.bytes);
      item.state.store(DONE, std::memory_order_release);
    } else {
      item.state.store(PENDING, std::memory_order_release);
    }
    return true;
  }
  copy_state poll(std::size_t credit) noexcept override
  {
    polls.fetch_add(1, std::memory_order_relaxed);
    const int now = copies[credit].state.load(std::memory_order_acquire);
    return now == DONE ? copy_state::complete : now == BROKEN ? copy_state::failed : copy_state::pending;
  }
  copy_state drain(std::size_t credit) noexcept override
  {
    ++drains;
    if (copies[credit].state.load() == PENDING) {
      land(credit);
    }
    return poll(credit);
  }
  const char* stream_name() const noexcept override { return "producer"; }

  /// The device carries the copy of one credit out.
  void land(std::size_t credit)
  {
    copy& item = copies[credit];
    std::memcpy(item.destination, shadows[credit].data(), item.bytes);
    item.state.store(DONE, std::memory_order_release);
  }
  void break_copy(std::size_t credit) { copies[credit].state.store(BROKEN, std::memory_order_release); }

  bool                       immediate   = true;
  bool                       fail_submit = false;
  std::atomic<std::uint64_t> submitted{0};
  std::atomic<std::uint64_t> polls{0};
  std::uint64_t              drains = 0;

private:
  enum : int { IDLE = 0, PENDING = 1, DONE = 2, BROKEN = 3 };
  struct copy {
    std::atomic<int> state;
    void*            destination = nullptr;
    std::size_t      bytes       = 0;
  };
  std::uint8_t                           buffer[BYTES] = {};
  std::vector<std::vector<std::uint8_t>> shadows;
  std::vector<copy>                      copies;
  std::uint64_t                          launches = 0;
};

std::string scratch_directory()
{
  const char* base    = std::getenv("TMPDIR");
  std::string pattern = std::string(base != nullptr && *base != '\0' ? base : "/tmp") + "/obs-pool-test-XXXXXX";
  if (::mkdtemp(&pattern[0]) == nullptr) {
    throw std::runtime_error("cannot create a scratch directory");
  }
  return pattern;
}

/// One ring sized for the estimate of the region wide, and its consumer in this process.
struct ring_fixture {
  std::string                    directory = scratch_directory();
  obs::ring_config               config;
  std::unique_ptr<obs::producer> writer;
  std::unique_ptr<obs::consumer> reader;

  explicit ring_fixture(std::uint32_t slots, bool attach_now = true)
  {
    config.socket_path      = directory + "/o3.sock";
    config.slot_count       = slots;
    config.host_capacity    = sizeof(isac_transport::staged_host);
    config.mask_capacity    = static_cast<std::uint32_t>((ELEMENTS + 7) / 8);
    config.payload_capacity = static_cast<std::uint32_t>(BYTES);
    writer.reset(new obs::producer(config));
    if (attach_now) {
      attach(nullptr);
    }
  }
  /// A consumer attaches. With a pool, the pool serves the control channel, as it does in the DU.
  void attach(observer_pool* pool)
  {
    std::atomic<bool> finished{false};
    std::thread       worker([&]() {
      obs::consumer_config settings;
      settings.socket_path = config.socket_path;
      reader.reset(new obs::consumer(settings));
      finished = true;
    });
    while (!finished) {
      if (pool != nullptr) {
        pool->service(true);
      } else {
        writer->service();
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    worker.join();
  }
  ~ring_fixture()
  {
    reader.reset();
    writer.reset();
    ::unlink((directory + "/o3.sock").c_str());
    ::rmdir(directory.c_str());
  }
};

struct pool_fixture {
  ring_fixture                   ring;
  fake_device                    device;
  std::vector<std::uint8_t>      staging;
  pool_config                    config;
  std::unique_ptr<observer_pool> pool;

  explicit pool_fixture(std::uint32_t credits, std::size_t max_grants = 64, std::int64_t resolve_limit_ns = 2000000,
                        std::int64_t expire_ns = 32000000) :
    ring(credits), device(credits), staging(credits * BYTES)
  {
    config.credits           = credits;
    config.numerology        = 1;
    config.rx_ports          = PORTS;
    config.max_payload_bytes = BYTES;
    config.staging           = staging.data();
    config.max_grants        = max_grants;
    config.resolve_limit_ns  = resolve_limit_ns;
    config.expire_ns         = expire_ns;
    config.service_ns        = 0;
    pool.reset(new observer_pool(*ring.writer, device, config));
  }
};

/// The opportunity of the grant of blocks 10 to 41 in one slot of one frame.
opportunity grant_in(long grant, unsigned sfn, unsigned slot, unsigned prbs = PRBS)
{
  opportunity wanted;
  wanted.grant            = grant;
  wanted.sequence         = static_cast<std::uint64_t>(grant);
  wanted.ledger_epoch     = 1;
  wanted.absolute_slot    = static_cast<std::uint64_t>(sfn) * 20 + slot;
  wanted.cell             = 0;
  wanted.rnti             = RNTI;
  wanted.sfn              = sfn;
  wanted.slot             = slot;
  wanted.start_prb        = START_PRB;
  wanted.nof_prb          = prbs;
  wanted.dmrs_type        = 1;
  wanted.dmrs_symbol_mask = DMRS;
  wanted.member           = 0;
  wanted.grid_generation  = static_cast<std::uint64_t>(grant) + 1;
  return wanted;
}

/// The next record of the ring, or a failure of the case.
bool read_one(obs::consumer& reader, obs::record_view& view)
{
  return reader.next(view, std::chrono::milliseconds(200)) == obs::read_result::record;
}

float first_value(const obs::record_view& view)
{
  return isac_estimate::value_at(view.payload, 0).real();
}

// ---------------------------------------------------------------------------------------------- cases

/// A member of the declared set in one uplink slot: blocks 10 to 41 of the demonstration cell.
member member_in(unsigned slot)
{
  member item;
  item.member_id          = "wide-s" + std::to_string(slot);
  item.grant_id           = "grant-" + item.member_id;
  item.record_sha256      = "record-" + item.member_id;
  item.rnti               = RNTI;
  item.slot               = slot;
  item.bwp_start          = 0;
  item.bwp_size           = 51;
  item.prb_start          = START_PRB;
  item.prb_count          = PRBS;
  item.symbol_start       = 0;
  item.symbol_count       = 14;
  item.table              = mcs_table::qam64;
  item.mcs_index          = 10;
  item.dmrs_symbol_mask   = DMRS;
  item.dmrs_scrambling_id = 1;
  item.n_id               = 1;
  item.tb.assign(64, static_cast<std::uint8_t>(slot));
  item.tb_sha256 = isac_replay::sha256_hex(item.tb.data(), item.tb.size());
  return item;
}

descriptor grant_of(const member& item, unsigned sfn)
{
  descriptor grant;
  grant.cell               = item.cell;
  grant.rnti               = item.rnti;
  grant.slot.numerology    = 1;
  grant.slot.sfn           = sfn;
  grant.slot.slot          = item.slot;
  grant.bwp_start          = item.bwp_start;
  grant.bwp_size           = item.bwp_size;
  grant.prb_start          = item.prb_start;
  grant.prb_count          = item.prb_count;
  grant.symbol_start       = item.symbol_start;
  grant.symbol_count       = item.symbol_count;
  grant.table              = item.table;
  grant.mcs_index          = item.mcs_index;
  grant.rv                 = item.rv;
  grant.new_data           = true;
  grant.tbs_bytes          = static_cast<unsigned>(item.tb.size());
  grant.layers             = item.layers;
  grant.dmrs_type          = item.dmrs_type;
  grant.dmrs_symbol_mask   = item.dmrs_symbol_mask;
  grant.dmrs_cdm_groups    = item.dmrs_cdm_groups;
  grant.dmrs_scrambling_id = item.dmrs_scrambling_id;
  grant.n_scid             = item.n_scid;
  grant.n_id               = item.n_id;
  return grant;
}

/// With two observer credits and no release, three grants: the first two publish, the third
/// drops observer work, and all three radio jobs dispatch.
void case_two_credits()
{
  pool_fixture bench(2);
  grant_set    set;
  for (unsigned slot : {7U, 8U, 9U}) {
    set.add(member_in(slot));
  }
  ledger_config book_config;
  book_config.numerology = 1;
  book_config.max_grants = 16;
  ledger book(book_config, set, {0});
  std::uint64_t generation = 0;
  long          lines[3]   = {-1, -1, -1};
  for (unsigned index = 0; index != 3; ++index) {
    const unsigned slot = 7 + index;
    slot_id        at;
    at.sfn  = 12;
    at.slot = slot;
    book.on_result(at, 1);
    lines[index] = book.offer(grant_of(set.at(index), 12), 0);
    CHECK(lines[index] == static_cast<long>(index));
    // The radio job: the grid of the slot is handed over, with or without an observer credit.
    delivery    found[MAX_GRANTS_PER_SLOT];
    const auto  count = book.deliver(0, at, ++generation, 0, found, MAX_GRANTS_PER_SLOT);
    long        started[MAX_GRANTS_PER_SLOT];
    const auto  dispatched = book.dispatch(0, at, generation, 0, started, MAX_GRANTS_PER_SLOT);
    CHECK(count == 1 && dispatched == 1 && started[0] == lines[index]);
    opportunity wanted = grant_in(lines[index], 12, slot);
    wanted.absolute_slot = book.lines()[static_cast<std::size_t>(lines[index])].absolute_slot;
    const bool credited  = bench.pool->admit(wanted);
    CHECK(credited == (index < 2));
    // The decode: the receiver reports its estimate and then its result.
    bench.pool->on_estimate(bench.device.launch(12, slot, 1.0F + static_cast<float>(index)));
    completion done;
    done.slot    = at;
    done.rnti    = RNTI;
    done.crc_ok  = true;
    done.bytes   = set.at(index).tb.data();
    done.nof_bytes = set.at(index).tb.size();
    CHECK(book.complete(done) == lines[index]);
    bench.pool->complete(lines[index]);
  }
  const counters radio = book.counts();
  CHECK(radio.dispatched == 3 && radio.completions == 3 && radio.admitted == 3);
  const pool_counts seen = bench.pool->counts();
  CHECK(seen.offered == 3 && seen.published == 2 && seen.dropped == 1 && seen.taken == 2 && seen.returned == 2);
  CHECK(bench.device.submitted.load() == 2); // no estimate was copied for the third grant
  CHECK(seen.estimates == 3 && seen.unexpected == 1);
  const std::vector<observer_line>& account = bench.pool->account();
  CHECK(account.size() == 3);
  CHECK(account[0].result == observation::published && account[1].result == observation::published);
  CHECK(account[2].result == observation::dropped && std::string(account[2].reason) == "no_credit" && !account[2].credited);
  CHECK(account[2].held == 2);
  CHECK(bench.ring.writer->published() == 2);
  // Once the consumer released one record, the next grant has a credit again.
  obs::record_view view;
  CHECK(read_one(*bench.ring.reader, view));
  bench.ring.reader->release(view.sequence + 1);
  CHECK(bench.pool->admit(grant_in(3, 13, 7)));
  bench.pool->on_estimate(bench.device.launch(13, 7, 9.0F));
  bench.pool->complete(3);
  CHECK(bench.pool->counts().published == 3);
  // The ring counted its own drop, and every probe that acquired a slot gave it back.
  const obs::producer_counts ring = bench.ring.writer->counts();
  CHECK(ring.dropped == 1 && ring.cancelled == bench.pool->counts().probes && ring.published == 3);
}

/// A completion of an old epoch never releases a slot of the new one.
void case_old_epoch()
{
  pool_fixture bench(2);
  CHECK(bench.pool->admit(grant_in(0, 12, 7)));
  bench.pool->on_estimate(bench.device.launch(12, 7, 1.0F));
  const std::uint64_t first_epoch = bench.ring.writer->epoch();
  // The consumer is killed and another one attaches: a new epoch.
  bench.ring.reader->abandon();
  bench.ring.reader.reset();
  bench.ring.attach(bench.pool.get());
  CHECK(bench.ring.writer->epoch() == first_epoch + 1);
  pool_counts seen = bench.pool->counts();
  CHECK(seen.epochs == 1 && seen.abandoned == 1 && seen.open == 0 && seen.taken == 1 && seen.returned == 1);
  CHECK(std::string(bench.pool->account()[0].reason) == "epoch");
  // A grant of the new epoch takes the credit the old capture had.
  CHECK(bench.pool->admit(grant_in(1, 12, 8)));
  CHECK(bench.pool->account()[1].credit == bench.pool->account()[0].credit);
  CHECK(bench.pool->account()[1].generation != bench.pool->account()[0].generation);
  // The completion of the old capture arrives now. It releases nothing and publishes nothing.
  bench.pool->complete(0);
  seen = bench.pool->counts();
  CHECK(seen.stale_completions == 1 && seen.open == 1 && seen.published == 0);
  CHECK(bench.pool->account()[1].result == observation::pending);
  CHECK(bench.ring.writer->published() == 0);
  // Only the completion of the current generation releases the credit.
  bench.pool->on_estimate(bench.device.launch(12, 8, 2.0F));
  bench.pool->complete(1);
  seen = bench.pool->counts();
  CHECK(seen.published == 1 && seen.open == 0 && seen.taken == 2 && seen.returned == 2);
  CHECK(bench.pool->account()[1].ring_epoch == first_epoch + 1);
  obs::record_view view;
  CHECK(read_one(*bench.ring.reader, view));
  CHECK(view.header->opportunity == 1 && view.header->epoch == first_epoch + 1 && first_value(view) == 2.0F);
  // A second completion of the same grant is stale as well.
  bench.pool->complete(1);
  CHECK(bench.pool->counts().stale_completions == 2 && bench.pool->counts().published == 1);
  // An epoch that ends while a completion holds its capture abandons that capture too.
  bench.device.immediate = false;
  CHECK(bench.pool->admit(grant_in(2, 12, 9)));
  bench.pool->on_estimate(bench.device.launch(12, 9, 3.0F));
  bench.ring.reader->abandon();
  bench.ring.reader.reset();
  bench.ring.attach(bench.pool.get());
  seen = bench.pool->counts();
  CHECK(seen.abandoned == 2 && seen.open == 1); // the copy is in flight: its credit stays out
  bench.device.land(bench.pool->account()[2].credit);
  CHECK(bench.pool->admit(grant_in(3, 13, 7))); // the admission finds the copy ended
  seen = bench.pool->counts();
  CHECK(seen.late_copies == 1 && seen.open == 1);
  bench.pool->finish();
  seen = bench.pool->counts();
  CHECK(seen.open == 0 && seen.pending == 0 && seen.abandoned == 3);
  CHECK(std::string(bench.pool->account()[3].reason) == "run_ended");
}

/// A record of blocks 10 to 41 lands at subcarrier 120 of the frame.
void case_block_offset()
{
  const obs::record_header header = observer_pool::header_of(grant_in(5, 12, 7), 1, PORTS);
  CHECK(header.first_subcarrier == 120 && header.subcarrier_count == 384 && header.subcarrier_step == 1);
  CHECK(header.rank == 4 && header.shape[0] == 2 && header.shape[1] == 32 && header.shape[2] == 4 && header.shape[3] == 12);
  CHECK(header.strides[0] == 32 * 4 * 12 && header.strides[1] == 48 && header.strides[2] == 12 && header.strides[3] == 1);
  CHECK(header.payload_bytes == BYTES && header.mask_bytes == (ELEMENTS + 7) / 8);
  CHECK(header.stage == obs::STAGE_O3 && header.layout == obs::LAYOUT_OCUDU_O3_FP16 && header.dtype == obs::DTYPE_CFP16);
  // The timed mode without a digest.
  CHECK(header.digest_kind == obs::DIGEST_NONE && header.evidence == obs::EVIDENCE_TIMED);
  CHECK(header.absolute_slot == 247 && header.ue == RNTI && header.opportunity == 5 && header.grant == 1);
  // The sample times are those the sensing core computes, or it refuses the record.
  for (std::uint64_t slot : {0ULL, 1ULL, 7ULL, 247ULL, 20467ULL, 20489ULL, 1000003ULL}) {
    for (unsigned symbol : {0U, 2U, 7U, 11U, 13U}) {
      CHECK(symbol_start_tc(1, slot, symbol) == sense::symbol_time_tc(1, slot, symbol));
      CHECK(symbol_start_tc(0, slot, symbol) == sense::symbol_time_tc(0, slot, symbol));
    }
  }
  CHECK(symbol_useful_tc(1) == sense::useful_tc(1));
  CHECK(header.t_first_sample == sense::symbol_time_tc(1, 247, 2));
  CHECK(header.t_last_sample == sense::symbol_time_tc(1, 247, 11) + sense::useful_tc(1));
  // A grant of other blocks lands at its own offset.
  opportunity low = grant_in(6, 12, 8, 16);
  low.start_prb   = 26;
  CHECK(observer_pool::header_of(low, 1, PORTS).first_subcarrier == 312);
  CHECK(observer_pool::header_of(low, 1, PORTS).subcarrier_count == 192);
  opportunity none = grant_in(7, 12, 9, 0);
  CHECK_THROWS(observer_pool::header_of(none, 1, PORTS), "no_element");
  CHECK_THROWS(observer_pool::header_of(grant_in(8, 12, 9), 1, 17), "rx_ports");

  // The record on the ring: the header of the grant, the bytes of the device, every element valid.
  pool_fixture bench(2);
  CHECK(bench.pool->admit(grant_in(5, 12, 7)));
  bench.pool->on_estimate(bench.device.launch(12, 7, 0.5F));
  bench.pool->complete(5);
  obs::record_view view;
  CHECK(read_one(*bench.ring.reader, view));
  CHECK(view.header->first_subcarrier == 120 && view.header->subcarrier_count == 384);
  CHECK(view.header->valid == ELEMENTS && view.header->payload_bytes == BYTES);
  CHECK(view.header->producer_steps == (obs::STEP_PILOT_LS | obs::STEP_FREQ_INTERP));
  CHECK(view.header->digest_kind == obs::DIGEST_NONE && view.header->evidence == obs::EVIDENCE_TIMED);
  bool zero = true;
  for (unsigned n = 0; n != 32; ++n) {
    zero = zero && view.header->digest[n] == 0;
  }
  CHECK(zero);
  CHECK(first_value(view) == 0.5F && isac_estimate::value_at(view.payload, ELEMENTS - 1).imag() == -0.5F);
  CHECK(view.mask[0] == 0xff && view.mask[(ELEMENTS + 7) / 8 - 1] == 0xff);
  isac_transport::staged_host host;
  std::memcpy(&host, view.host, sizeof(host));
  CHECK(host.kind == isac_transport::HOST_STAGED_HARNESS && host.opportunity_sequence == 5 && host.sfn == 12 && host.slot == 7);
  const observer_line& line = bench.pool->account()[0];
  CHECK(line.first_subcarrier == 120 && line.subcarrier_count == 384 && line.valid == ELEMENTS && line.holes == 0);
  CHECK(line.t_admit_ns <= line.t_tap_ns && line.t_tap_ns <= line.t_submit_ns && line.t_submit_ns <= line.t_resolve_ns);
  CHECK(line.t_resolve_ns <= line.t_complete_ns && line.t_complete_ns <= line.t_publish_ns && line.t_publish_ns <= line.t_done_ns);
  CHECK(view.header->t_ready_ns == line.t_complete_ns && view.header->t_publish_ns == line.t_publish_ns);
}

/// A capture no longer waits for the one before it: the slots of a burst are open together, and
/// their records are published in the order of their slots.
void case_back_to_back()
{
  pool_fixture bench(4);
  bench.device.immediate = false;
  for (long grant = 0; grant != 3; ++grant) {
    CHECK(bench.pool->admit(grant_in(grant, 12, 7 + static_cast<unsigned>(grant))));
  }
  CHECK(bench.pool->counts().high_water == 3 && bench.pool->counts().open == 3);
  // The receiver demodulates the three slots, each into the one buffer of its kernel handle.
  for (long grant = 0; grant != 3; ++grant) {
    bench.pool->on_estimate(bench.device.launch(12, 7 + static_cast<unsigned>(grant), 10.0F + static_cast<float>(grant)));
  }
  CHECK(bench.device.submitted.load() == 3);
  for (std::size_t credit = 0; credit != 3; ++credit) {
    bench.device.land(credit);
  }
  // The results arrive out of order. Nothing is published ahead of an earlier slot.
  bench.pool->complete(2);
  bench.pool->complete(1);
  CHECK(bench.ring.writer->published() == 0 && bench.pool->counts().published == 0);
  bench.pool->complete(0);
  CHECK(bench.ring.writer->published() == 3 && bench.pool->counts().published == 3 && bench.pool->counts().open == 0);
  for (long grant = 0; grant != 3; ++grant) {
    obs::record_view view;
    CHECK(read_one(*bench.ring.reader, view));
    CHECK(view.sequence == static_cast<std::uint64_t>(grant) && view.header->opportunity == static_cast<std::uint64_t>(grant));
    CHECK(view.header->absolute_slot == 247 + static_cast<std::uint64_t>(grant));
    // Each record holds the estimate of its own slot, although the device has one buffer.
    CHECK(first_value(view) == 10.0F + static_cast<float>(grant));
    CHECK(bench.pool->account()[static_cast<std::size_t>(grant)].ring_sequence == static_cast<std::uint64_t>(grant));
  }
  // Open captures count against the ring: four credits, one record held, three open, and no more.
  obs::record_view view;
  bench.ring.reader->release(2);
  for (long grant = 3; grant != 6; ++grant) {
    CHECK(bench.pool->admit(grant_in(grant, 13, 4 + static_cast<unsigned>(grant))));
  }
  CHECK(!bench.pool->admit(grant_in(6, 13, 17)));
  CHECK(bench.pool->account()[6].held == 1 && bench.pool->account()[6].open == 3);
  (void)view;
  bench.pool->finish();
  CHECK(bench.pool->counts().open == 0 && bench.pool->counts().abandoned == 3);
}

/// Every admitted grant has one outcome, and every credit comes back.
void case_reconcile()
{
  pool_fixture bench(4, 64, 0, 3000000); // a completion asks once; a capture expires after 3 ms
  fake_device& device = bench.device;
  observer_pool& pool = *bench.pool;
  // absent: the decode returned and the receiver reported no estimate.
  CHECK(pool.admit(grant_in(0, 12, 7)));
  pool.complete(0);
  // refused: the receiver reported an estimate of other blocks.
  CHECK(pool.admit(grant_in(1, 12, 8)));
  pool.on_estimate(device.launch(12, 8, 1.0F, 16));
  pool.complete(1);
  // failed: the copy was not enqueued.
  device.fail_submit = true;
  CHECK(pool.admit(grant_in(2, 12, 9)));
  pool.on_estimate(device.launch(12, 9, 1.0F));
  pool.complete(2);
  device.fail_submit = false;
  // failed: the copy ended with an error.
  device.immediate = false;
  CHECK(pool.admit(grant_in(3, 12, 17)));
  pool.on_estimate(device.launch(12, 17, 1.0F));
  device.break_copy(pool.account()[3].credit);
  pool.complete(3);
  // failed: the copy did not complete in time. Its credit stays out until the copy has ended.
  CHECK(pool.admit(grant_in(4, 12, 18)));
  pool.on_estimate(device.launch(12, 18, 1.0F));
  pool.complete(4);
  pool_counts seen = pool.counts();
  CHECK(seen.absent == 1 && seen.refused == 1 && seen.failed == 3 && seen.open == 1);
  CHECK(std::string(pool.account()[0].reason) == "no_estimate" && std::string(pool.account()[1].reason) == "other_allocation");
  CHECK(std::string(pool.account()[2].reason) == "submit" && std::string(pool.account()[3].reason) == "copy");
  CHECK(std::string(pool.account()[4].reason) == "timeout");
  device.land(pool.account()[4].credit);
  device.immediate = true;
  // An estimate of a PDU without a capture is counted and never copied.
  const std::uint64_t copies = device.submitted.load();
  pool.on_estimate(device.launch(12, 19, 1.0F));
  CHECK(device.submitted.load() == copies && pool.counts().unexpected == 1);
  // failed: no result came for a grant. The next admission after its time takes the credit back.
  CHECK(pool.admit(grant_in(5, 13, 7)));
  CHECK(pool.counts().late_copies == 1); // that admission found the late copy ended
  pool.on_estimate(device.launch(13, 7, 1.0F));
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CHECK(pool.admit(grant_in(6, 13, 8)));
  CHECK(pool.account()[5].result == observation::failed && std::string(pool.account()[5].reason) == "no_result");
  pool.complete(5); // its result, late: stale
  CHECK(pool.counts().stale_completions == 1);
  // published, and one capture that is open when the run ends.
  pool.on_estimate(device.launch(13, 8, 4.0F));
  pool.complete(6);
  CHECK(pool.admit(grant_in(7, 13, 9)));
  pool.close();
  pool.on_estimate(device.launch(13, 17, 1.0F)); // a grant behind the close
  pool.finish();
  seen = pool.counts();
  CHECK(seen.offered == 8 && pool.account().size() == 8);
  CHECK(seen.published + seen.dropped + seen.absent + seen.refused + seen.failed + seen.abandoned == seen.offered);
  CHECK(seen.published == 1 && seen.dropped == 0 && seen.absent == 1 && seen.refused == 1 && seen.failed == 4 && seen.abandoned == 1);
  CHECK(seen.taken == 8 && seen.returned == 8 && seen.open == 0 && seen.pending == 0);
  CHECK(seen.unexpected == 1 && seen.after_close == 1 && seen.estimates == 8);
  const obs::producer_counts ring = bench.ring.writer->counts();
  CHECK(ring.published == seen.published && ring.cancelled == seen.probes && ring.dropped == 0);
  // The lines are written as one record each, with the key of the grant.
  std::string text;
  {
    struct sink : std::streambuf {
      std::string* to;
      int_type     overflow(int_type letter) override
      {
        to->push_back(static_cast<char>(letter));
        return letter;
      }
    } buffer;
    buffer.to = &text;
    std::ostream out(&buffer);
    pool.write_lines(out, "unit");
  }
  std::size_t count = 0;
  for (char letter : text) {
    count += letter == '\n' ? 1U : 0U;
  }
  CHECK(count == 8);
  CHECK(text.find("\"schema\": \"du-observation/v1\"") != std::string::npos);
  CHECK(text.find("\"key\": \"du.1.268.0.4660\", \"sequence\": 6, \"absolute_slot\": 268, \"member\": 0, \"outcome\": \"published\"") !=
        std::string::npos);
}

/// The timed mode: nothing is allocated between the admission and the publication store.
void case_no_allocation()
{
  pool_fixture bench(4, 256);
  const std::uint64_t before = allocation_count();
  const std::uint64_t calls  = bench.ring.writer->counts().window_calls;
  for (long grant = 0; grant != 200; ++grant) {
    const unsigned sfn = 12 + static_cast<unsigned>(grant / 3), slot = 7 + static_cast<unsigned>(grant % 3);
    if (!bench.pool->admit(grant_in(grant, sfn, slot))) {
      failed(__FILE__, __LINE__, "a grant found no credit");
      break;
    }
    bench.pool->on_estimate(bench.device.launch(sfn, slot, 1.0F));
    bench.pool->complete(grant);
    obs::record_view view;
    if (bench.ring.reader->next(view, std::chrono::nanoseconds(0)) == obs::read_result::record) {
      bench.ring.reader->release(view.sequence + 1);
    }
  }
  CHECK(allocation_count() == before);
  CHECK(bench.pool->counts().published == 200);
  // No system call of the ring between a try_acquire and its publication store.
  CHECK(bench.ring.writer->counts().window_calls == calls);
}

/// The three kinds of threads of a DU on one pool: the radio unit admits, two threads of the
/// receiver tap and complete, and the consumer releases.
void case_threads()
{
  constexpr long GRANTS = 3000;
  pool_fixture   bench(8, GRANTS, 2000000, 10000000000LL); // no capture expires on a slow host
  std::atomic<long> admitted_through{-1};
  std::atomic<bool> stop{false};
  std::atomic<std::uint64_t> read{0};
  std::vector<std::uint8_t>  credited(GRANTS, 0);
  std::atomic<bool>          disorder{false};
  std::thread consumer([&]() {
    std::uint64_t last = 0;
    bool          any  = false;
    while (!stop.load()) {
      obs::record_view view;
      if (bench.ring.reader->next(view, std::chrono::microseconds(200)) == obs::read_result::record) {
        if (any && view.header->absolute_slot <= last) {
          disorder = true;
        }
        any  = true;
        last = view.header->absolute_slot;
        bench.ring.reader->release(view.sequence + 1);
        read.fetch_add(1);
      }
    }
  });
  // The receiver: each grant is demodulated and then completed, on one of two threads. A device
  // buffer per thread, as two demodulators have two kernel handles.
  std::vector<std::unique_ptr<fake_device>> handles;
  handles.emplace_back(new fake_device(8));
  handles.emplace_back(new fake_device(8));
  auto receiver = [&](long parity) {
    long next = parity;
    while (next < GRANTS) {
      if (admitted_through.load(std::memory_order_acquire) < next) {
        std::this_thread::yield();
        continue;
      }
      const unsigned sfn = static_cast<unsigned>(next / 20) % 1024, slot = static_cast<unsigned>(next % 20);
      producer_view  view = handles[static_cast<std::size_t>(parity)]->launch(sfn, slot, 1.0F);
      bench.pool->on_estimate(view);
      bench.pool->complete(next);
      next += 2;
    }
  };
  std::thread first(receiver, 0), second(receiver, 1);
  for (long grant = 0; grant != GRANTS; ++grant) {
    opportunity wanted   = grant_in(grant, static_cast<unsigned>(grant / 20) % 1024, static_cast<unsigned>(grant % 20));
    wanted.absolute_slot = static_cast<std::uint64_t>(grant);
    credited[static_cast<std::size_t>(grant)] = bench.pool->admit(wanted) ? 1 : 0;
    admitted_through.store(grant, std::memory_order_release);
    if (grant % 3 == 2) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  first.join();
  second.join();
  bench.pool->finish();
  const pool_counts seen = bench.pool->counts();
  const auto        until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (read.load() != seen.published && std::chrono::steady_clock::now() < until) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  stop = true;
  consumer.join();
  CHECK(seen.offered == static_cast<std::uint64_t>(GRANTS) && seen.open == 0 && seen.pending == 0);
  CHECK(seen.taken == seen.returned && seen.published + seen.dropped == seen.offered);
  CHECK(seen.published > 0 && read.load() == seen.published && !disorder.load());
  CHECK(seen.absent == 0 && seen.refused == 0 && seen.failed == 0 && seen.abandoned == 0 && seen.stale_completions == 0);
  std::uint64_t sum = 0;
  for (std::uint8_t flag : credited) {
    sum += flag;
  }
  CHECK(sum == seen.taken && seen.high_water <= 8);
  const obs::producer_counts ring = bench.ring.writer->counts();
  CHECK(ring.published == seen.published && ring.cancelled == seen.probes && ring.faults == 0);
}

/// What the pool refuses before a run.
void case_refusals()
{
  ring_fixture              ring(4);
  fake_device               device(4);
  std::vector<std::uint8_t> staging(4 * BYTES);
  pool_config               config;
  config.credits           = 4;
  config.rx_ports          = PORTS;
  config.max_payload_bytes = BYTES;
  config.staging           = staging.data();
  config.max_grants        = 8;
  pool_config wrong = config;
  wrong.credits     = 2;
  CHECK_THROWS(observer_pool(*ring.writer, device, wrong), "as many credits as its ring has slots");
  wrong         = config;
  wrong.staging = nullptr;
  CHECK_THROWS(observer_pool(*ring.writer, device, wrong), "no staging");
  wrong                   = config;
  wrong.max_payload_bytes = BYTES + 4;
  CHECK_THROWS(observer_pool(*ring.writer, device, wrong), "the ring cannot carry");
  wrong          = config;
  wrong.rx_ports = 0;
  CHECK_THROWS(observer_pool(*ring.writer, device, wrong), "receive ports");
  wrong           = config;
  wrong.expire_ns = 0;
  CHECK_THROWS(observer_pool(*ring.writer, device, wrong), "expires");
  observer_pool pool(*ring.writer, device, config);
  // A grant beyond the account of the ledger, and one beyond the reserved lines, has no line.
  CHECK(!pool.admit(grant_in(8, 12, 7)));
  CHECK(pool.counts().offered == 0);
  // An estimate larger than the staging of a credit is refused at the admission.
  opportunity wide = grant_in(0, 12, 7, 51);
  wide.start_prb   = 0;
  CHECK(!pool.admit(wide));
  CHECK(pool.account()[0].result == observation::refused && std::string(pool.account()[0].reason) == "size");
  pool.complete(0);  // ignored: no capture was opened
  pool.complete(-1); // ignored
  pool.complete(99); // ignored
  CHECK(pool.counts().stale_completions == 0 && pool.counts().open == 0);
  CHECK(std::string(to_string(observation::abandoned)) == "abandoned" && std::string(pool.copy_stream()) == "producer");
}

struct named_case {
  const char*           name;
  std::function<void()> run;
};

const named_case CASES[] = {
    {"two_credits", case_two_credits},   {"old_epoch", case_old_epoch},     {"block_offset", case_block_offset},
    {"back_to_back", case_back_to_back}, {"reconcile", case_reconcile},     {"no_allocation", case_no_allocation},
    {"threads", case_threads},           {"refusals", case_refusals},
};

} // namespace

int main(int argc, char** argv)
{
  const std::string wanted = argc > 1 ? argv[1] : "";
  if (wanted == "--list") {
    for (const named_case& item : CASES) {
      std::cout << item.name << std::endl;
    }
    return 0;
  }
  bool found = false;
  for (const named_case& item : CASES) {
    if (!wanted.empty() && wanted != item.name) {
      continue;
    }
    found            = true;
    const int before = failures;
    try {
      item.run();
    } catch (const std::exception& error) {
      failed(__FILE__, __LINE__, std::string("the case ") + item.name + " ended with an exception: " + error.what());
    }
    std::cout << "obs_pool_test: " << item.name << ": " << (failures == before ? "passed" : "FAILED") << std::endl;
  }
  if (!found) {
    std::cerr << "obs_pool_test: no case " << wanted << std::endl;
    return 2;
  }
  return failures == 0 ? 0 : 1;
}
