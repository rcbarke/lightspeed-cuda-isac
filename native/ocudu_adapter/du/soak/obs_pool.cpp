// The observer pool of a scheduled DU (workshop step I-04, selector du_soak). See obs_pool.h.
// This file includes the capture core of Sprint 5.2 and the ring, and nothing of OCUDU or CUDA.
// ASCII only.

#include "obs_pool.h"
#include "obs_publisher.h"
#include <cstring>
#include <ostream>

namespace isac_du {

using isac_estimate::copy_state;
using isac_replay::input_error;

namespace {

constexpr std::uint64_t KAPPA            = 64;
constexpr std::uint64_t TC_PER_SUBFRAME  = 1966080; // 480 kHz * 4096 / 1000
constexpr unsigned      SYMBOLS_PER_SLOT = 14;
constexpr unsigned      SUBCARRIERS      = isac_estimate::SUBCARRIERS_PER_PRB;

/// Fills the header and the expectation of one opportunity. False, with the reason, for a shape
/// that no record can carry. It allocates nothing and never throws.
bool make_header(const opportunity& wanted, unsigned numerology, unsigned rx_ports, obs::record_header& header,
                 isac_estimate::expectation& expected, const char*& reason) noexcept
{
  expected.rnti             = wanted.rnti;
  expected.sfn              = wanted.sfn;
  expected.slot             = wanted.slot;
  expected.start_prb        = wanted.start_prb;
  expected.nof_prb          = wanted.nof_prb;
  expected.rx_ports         = rx_ports;
  expected.dmrs_type        = wanted.dmrs_type;
  expected.dmrs_symbol_mask = wanted.dmrs_symbol_mask;
  const unsigned symbols    = static_cast<unsigned>(__builtin_popcount(wanted.dmrs_symbol_mask));
  if (symbols == 0 || wanted.nof_prb == 0 || rx_ports == 0) {
    reason = "no_element";
    return false;
  }
  if (rx_ports > obs::MAX_PLANES) {
    reason = "rx_ports";
    return false;
  }
  if ((wanted.dmrs_symbol_mask >> SYMBOLS_PER_SLOT) != 0 || numerology > 4) {
    reason = "symbols";
    return false;
  }
  isac_estimate::layout rectangle;
  rectangle.dmrs_symbols = symbols;
  rectangle.prbs         = wanted.nof_prb;
  rectangle.rx_ports     = rx_ports;
  unsigned first = 0, last = 0;
  for (unsigned symbol = 0; symbol != SYMBOLS_PER_SLOT; ++symbol) {
    if (((wanted.dmrs_symbol_mask >> symbol) & 1U) != 0) {
      last = symbol;
    }
  }
  while (((wanted.dmrs_symbol_mask >> first) & 1U) == 0) {
    ++first;
  }
  std::memset(&header, 0, sizeof(header));
  header.schema        = obs::RECORD_SCHEMA;
  header.header_bytes  = obs::RECORD_HEADER_BYTES;
  // The DU replays stimulus classes and no episode: the episode key is zero. The opportunity is
  // the sequence of the grant in the ledger, which no other grant of the run has.
  header.episode       = 0;
  header.opportunity   = wanted.sequence;
  header.grant         = static_cast<std::uint64_t>(wanted.member + 1);
  header.absolute_slot = wanted.absolute_slot;
  header.cell          = wanted.cell;
  header.ue            = wanted.rnti;
  header.stage         = obs::STAGE_O3;
  header.source        = obs::SOURCE_PUSCH_DMRS;
  header.layout        = obs::LAYOUT_OCUDU_O3_FP16;
  header.dtype         = obs::DTYPE_CFP16;
  header.rank          = 4;
  header.shape[0]      = rectangle.dmrs_symbols;
  header.shape[1]      = rectangle.prbs;
  header.shape[2]      = rectangle.rx_ports;
  header.shape[3]      = SUBCARRIERS;
  header.strides[0]    = rectangle.prbs * rectangle.rx_ports * SUBCARRIERS;
  header.strides[1]    = rectangle.rx_ports * SUBCARRIERS;
  header.strides[2]    = SUBCARRIERS;
  header.strides[3]    = 1;
  // The place of the grant in the frame of the cell: its first block in the carrier grid.
  header.first_subcarrier = wanted.start_prb * SUBCARRIERS;
  header.subcarrier_step  = 1;
  header.subcarrier_count = rectangle.prbs * SUBCARRIERS;
  header.dmrs_symbols     = wanted.dmrs_symbol_mask;
  header.rx_count         = static_cast<std::uint16_t>(rx_ports);
  header.layer_count      = 1;
  for (unsigned plane = 0; plane != rx_ports; ++plane) {
    header.antenna_map[plane] = static_cast<std::uint16_t>(plane);
  }
  header.mask_bytes     = static_cast<std::uint32_t>(rectangle.mask_bytes());
  header.payload_bytes  = static_cast<std::uint32_t>(rectangle.payload_bytes());
  header.host_bytes     = sizeof(isac_transport::staged_host);
  header.time_unit      = obs::TIME_TC;
  header.digest_kind    = obs::DIGEST_NONE; // the timed mode: no digest is taken while the DU runs
  header.evidence       = obs::EVIDENCE_TIMED;
  header.port           = 0;
  header.t_first_sample = symbol_start_tc(numerology, wanted.absolute_slot, first);
  header.t_last_sample  = symbol_start_tc(numerology, wanted.absolute_slot, last) + symbol_useful_tc(numerology);
  reason                = "";
  return true;
}

void put_text(std::ostream& out, const char* key, const char* value)
{
  out << '"' << key << "\": \"" << value << '"';
}

} // namespace

std::uint64_t symbol_useful_tc(unsigned numerology)
{
  return (2048 * KAPPA) >> numerology;
}

std::uint64_t symbol_start_tc(unsigned numerology, std::uint64_t absolute_slot, unsigned symbol)
{
  const std::uint64_t per      = 1ULL << numerology; // slots per subframe
  const std::uint64_t useful   = (2048 * KAPPA) >> numerology;
  const std::uint64_t prefix   = (144 * KAPPA) >> numerology;
  const std::uint64_t boundary = 7ULL << numerology; // symbols per half subframe
  const std::uint64_t first    = (absolute_slot % per) * SYMBOLS_PER_SLOT;
  std::uint64_t       start    = (absolute_slot / per) * TC_PER_SUBFRAME;
  // The first symbol of every half subframe carries the longer cyclic prefix.
  for (std::uint64_t index = 0; index != first + symbol; ++index) {
    start += useful + prefix + (index % boundary == 0 ? 16 * KAPPA : 0);
  }
  return start + prefix + ((first + symbol) % boundary == 0 ? 16 * KAPPA : 0);
}

const char* to_string(observation value)
{
  switch (value) {
    case observation::pending:
      return "pending";
    case observation::published:
      return "published";
    case observation::dropped:
      return "dropped";
    case observation::absent:
      return "absent";
    case observation::refused:
      return "refused";
    case observation::failed:
      return "failed";
    case observation::abandoned:
      return "abandoned";
  }
  return "unknown";
}

/// The lock of the pool: a few loads and stores, and the copy of one record into its slot.
class observer_pool::guard
{
public:
  explicit guard(const observer_pool& owner_) : owner(owner_)
  {
    bool waited = false;
    while (owner.busy.test_and_set(std::memory_order_acquire)) {
      waited = true;
    }
    if (waited) {
      owner.spins.fetch_add(1, std::memory_order_relaxed);
    }
  }
  ~guard() { owner.busy.clear(std::memory_order_release); }
  guard(const guard&)            = delete;
  guard& operator=(const guard&) = delete;

private:
  const observer_pool& owner;
};

observer_pool::observer_pool(obs::producer& ring_, credit_copier& device_, const pool_config& config_) :
  ring(ring_), device(device_), config(config_), entries(config_.credits)
{
  const obs::segment_header& segment = ring.header();
  if (config.credits == 0 || config.credits > MAX_CREDITS || config.credits != segment.slot_count) {
    throw input_error("the observer pool has as many credits as its ring has slots, at most " +
                      std::to_string(MAX_CREDITS) + ": " + std::to_string(config.credits) + " credits for a ring of " +
                      std::to_string(segment.slot_count) + " slots");
  }
  if (config.staging == nullptr || config.max_payload_bytes == 0) {
    throw input_error("the observer pool has no staging for the copies of its credits");
  }
  if (config.rx_ports == 0 || config.rx_ports > obs::MAX_PLANES || config.numerology > 4) {
    throw input_error("the observer pool names one to " + std::to_string(obs::MAX_PLANES) +
                      " receive ports and a numerology of 0 to 4");
  }
  if (config.resolve_limit_ns < 0 || config.expire_ns <= 0 || config.service_ns < 0) {
    throw input_error("the times of the observer pool are not negative, and a capture expires after a positive time");
  }
  mask_bytes = (config.max_payload_bytes / isac_estimate::ELEMENT_BYTES + 7) / 8;
  if (config.max_payload_bytes > segment.payload_capacity || mask_bytes > segment.mask_capacity ||
      sizeof(isac_transport::staged_host) > segment.host_capacity) {
    throw input_error("the ring cannot carry the largest estimate of the pool: it needs " +
                      std::to_string(config.max_payload_bytes) + " payload bytes, " + std::to_string(mask_bytes) +
                      " mask bytes and " + std::to_string(sizeof(isac_transport::staged_host)) +
                      " bytes of host block, and a slot holds " + std::to_string(segment.payload_capacity) + ", " +
                      std::to_string(segment.mask_capacity) + " and " + std::to_string(segment.host_capacity));
  }
  masks.assign(config.credits * mask_bytes, 0);
  lines.reserve(config.max_grants);
  line_of.assign(config.max_grants, -1);
  by_ordinal.assign(config.credits, 0);
  epoch_seen = ring.epoch();
}

obs::record_header observer_pool::header_of(const opportunity& wanted, unsigned numerology, unsigned rx_ports)
{
  obs::record_header         header;
  isac_estimate::expectation expected;
  const char*                reason = "";
  if (!make_header(wanted, numerology, rx_ports, header, expected, reason)) {
    throw input_error(std::string("no record can carry the estimate of this grant: ") + reason);
  }
  return header;
}

std::uint64_t observer_pool::key_of(unsigned rnti, unsigned sfn, unsigned slot) noexcept
{
  // Never zero: a free credit has the key zero.
  return (1ULL << 63) | (static_cast<std::uint64_t>(rnti & 0xffffU) << 32) | (static_cast<std::uint64_t>(sfn & 0xffffU) << 16) |
         (slot & 0xffffU);
}

void observer_pool::await_tap(entry& item) noexcept
{
  // A tap that is inside its call on another thread ends within a few device calls.
  while (item.state.load(std::memory_order_acquire) == TAPPING) {
  }
}

void observer_pool::end(entry& item, observation result, const char* reason) noexcept
{
  observer_line& line = lines[item.line];
  line.result         = result;
  line.reason         = reason;
  line.seen           = item.tap_verdict != verdict::none;
  line.resident       = line.seen && item.view.resident;
  line.polls          = item.polls;
  line.t_tap_ns       = item.t_tap_ns;
  line.t_submit_ns    = item.t_submit_ns;
  line.t_resolve_ns   = item.t_resolve_ns;
  line.t_complete_ns  = item.t_complete_ns;
  line.t_done_ns      = obs::monotonic_ns();
  switch (result) {
    case observation::published:
      ++tally.published;
      break;
    case observation::dropped:
      ++tally.dropped;
      break;
    case observation::absent:
      ++tally.absent;
      break;
    case observation::refused:
      ++tally.refused;
      break;
    case observation::failed:
      ++tally.failed;
      break;
    case observation::abandoned:
      ++tally.abandoned;
      break;
    case observation::pending:
      break;
  }
}

void observer_pool::give_back(entry& item) noexcept
{
  ++item.generation; // a completion that still names the old generation releases nothing
  item.key.store(0, std::memory_order_relaxed);
  item.state.store(FREE, std::memory_order_release);
  --open_now;
  ++tally.returned;
}

void observer_pool::publish(entry& item) noexcept
{
  const std::size_t credit = static_cast<std::size_t>(&item - entries.data());
  observer_line&    line   = lines[item.line];
  obs::slot         slot;
  if (!ring.try_acquire(slot)) {
    // The credit rule keeps a slot free for every open capture. A ring that has none broke it.
    end(item, observation::dropped, "no_credit");
    return;
  }
  std::memcpy(slot.header, &item.header, sizeof(obs::record_header));
  obs::record_header* header = slot.header;
  header->producer_steps     = obs::STEP_PILOT_LS | (item.view.frequency_interpolation ? obs::STEP_FREQ_INTERP : 0U) |
                               (item.view.frequency_smoothing ? obs::STEP_SMOOTHING : 0U);
  header->scale              = static_cast<double>(item.view.dmrs_scaling);
  header->valid              = static_cast<std::uint32_t>(item.counted.valid);
  header->t_ready_ns         = item.t_complete_ns;
  // The host block has the layout of the staged harness, so that the readers of an archive read
  // it: its fields are those of the grant. A sensing core never reads it.
  isac_transport::staged_host host;
  std::memset(&host, 0, sizeof(host));
  host.kind                 = isac_transport::HOST_STAGED_HARNESS;
  host.opportunity_sequence = static_cast<std::uint32_t>(line.sequence);
  host.grid_index           = line.cell;
  host.sfn                  = item.expected.sfn;
  host.grid_generation      = line.grid_generation;
  host.slot                 = item.expected.slot;
  host.t_read_ns            = item.t_tap_ns;
  std::memcpy(slot.host, &host, sizeof(host));
  std::memcpy(slot.mask, mask_of(credit), header->mask_bytes);
  std::memcpy(slot.payload, staging_of(credit), header->payload_bytes);
  line.ring_sequence = slot.sequence;
  line.depth         = slot.depth;
  line.valid         = static_cast<std::uint32_t>(item.counted.valid);
  line.holes         = static_cast<std::uint32_t>(item.counted.holes);
  line.bytes         = header->header_bytes + header->host_bytes + header->mask_bytes + header->payload_bytes;
  if (slot.depth + 1 > tally.held_high_water) {
    tally.held_high_water = slot.depth + 1;
  }
  ring.publish(slot);
  line.ring_epoch   = header->epoch;
  line.t_publish_ns = header->t_publish_ns;
  end(item, observation::published, "");
}

void observer_pool::settle() noexcept
{
  // In the order of the admissions, which is the order of the slots: the consumer reads a window
  // slot by slot, and a record of an earlier slot behind a later one would begin a new history.
  while (settled != next_ordinal) {
    entry& item = entries[by_ordinal[settled % config.credits]];
    if (item.ordinal != settled) {
      ++settled; // the credit of this ordinal was given back by the turn of an epoch
      continue;
    }
    if (item.state.load(std::memory_order_acquire) != READY) {
      return;
    }
    const std::size_t credit  = static_cast<std::size_t>(&item - entries.data());
    bool              flying  = false;
    const bool        sent    = item.tap_verdict == verdict::submitted;
    if (item.abandon) {
      // Ended by its owner: an expired capture, or one that was open when the run ended.
      flying = sent && device.poll(credit) == copy_state::pending;
    } else if (item.tap_verdict == verdict::none) {
      end(item, observation::absent, "no_estimate");
    } else if (item.tap_verdict == verdict::refused) {
      end(item, observation::refused, item.tap_reason);
    } else if (item.tap_verdict == verdict::failed) {
      end(item, observation::failed, item.tap_reason);
    } else if (item.copied == copy_state::complete) {
      publish(item);
    } else if (item.copied == copy_state::failed) {
      end(item, observation::failed, "copy");
    } else {
      // The copy may still write the staging of this credit: the credit stays out until it has ended.
      end(item, observation::failed, "timeout");
      flying = true;
    }
    if (flying) {
      item.state.store(FLYING, std::memory_order_release);
    } else {
      give_back(item);
    }
    ++settled;
  }
}

void observer_pool::sweep(std::int64_t now) noexcept
{
  bool expired = false;
  for (std::size_t credit = 0; credit != entries.size(); ++credit) {
    entry&    item = entries[credit];
    const int held = item.state.load(std::memory_order_acquire);
    if (held == FLYING) {
      if (device.poll(credit) != copy_state::pending) {
        ++tally.late_copies;
        give_back(item);
      }
    } else if ((held == ADMITTED || held == TAPPED) && now - item.t_admit_ns > config.expire_ns) {
      // No result came for this grant: the ledger ends it as missing, and the pool takes its place back.
      int wanted = held;
      if (item.state.compare_exchange_strong(wanted, RESOLVING, std::memory_order_acq_rel)) {
        item.t_resolve_ns = now;
        item.abandon      = true;
        end(item, observation::failed, "no_result");
        item.state.store(READY, std::memory_order_release);
        expired = true;
      }
    }
  }
  if (expired) {
    settle();
  }
}

void observer_pool::turn_epoch() noexcept
{
  // A consumer attached, and the ring reclaimed what the one before it held. Every capture that
  // is open belongs to the old epoch: it is abandoned, and nothing of it is published.
  for (std::size_t credit = 0; credit != entries.size(); ++credit) {
    entry& item = entries[credit];
    for (;;) {
      int held = item.state.load(std::memory_order_acquire);
      if (held == TAPPING) {
        continue;
      }
      if (held == RESOLVING) {
        // A completion holds it, outside the lock. It closes the line and gives the credit back
        // when it returns.
        item.abandon = true;
        break;
      }
      if (held == FREE || held == FLYING) {
        break;
      }
      if (held == ADMITTED && !item.state.compare_exchange_strong(held, RESOLVING, std::memory_order_acq_rel)) {
        continue; // the tap took it meanwhile
      }
      item.state.store(RESOLVING, std::memory_order_release);
      if (lines[item.line].result == observation::pending) {
        end(item, observation::abandoned, "epoch");
      }
      item.abandon = false;
      if (item.tap_verdict == verdict::submitted && device.poll(credit) == copy_state::pending) {
        item.state.store(FLYING, std::memory_order_release);
      } else {
        give_back(item);
      }
      break;
    }
  }
  settled    = next_ordinal;
  epoch_seen = ring.epoch();
  ++tally.epochs;
}

void observer_pool::service(bool now) noexcept
{
  const std::int64_t at = obs::monotonic_ns();
  guard              lock(*this);
  if (!now && at - served_ns < config.service_ns) {
    return;
  }
  served_ns = at;
  try {
    ring.service();
  } catch (const std::exception&) {
    // A fault of the control channel ends no decode: the ring keeps its last accepted counts.
  }
  if (ring.epoch() != epoch_seen) {
    turn_epoch();
  }
}

bool observer_pool::admit(const opportunity& wanted) noexcept
{
  const std::int64_t at = obs::monotonic_ns();
  service(false);
  guard lock(*this);
  sweep(at);
  if (lines.size() == lines.capacity() || wanted.grant < 0 || static_cast<std::size_t>(wanted.grant) >= line_of.size()) {
    return false; // beyond the reserved account, as the ledger reserves its own
  }
  lines.emplace_back(); // inside the reserved account: no allocation
  observer_line& line  = lines.back();
  line.grant           = wanted.grant;
  line.sequence        = wanted.sequence;
  line.ledger_epoch    = wanted.ledger_epoch;
  line.absolute_slot   = wanted.absolute_slot;
  line.cell            = wanted.cell;
  line.rnti            = wanted.rnti;
  line.member          = wanted.member;
  line.grid_generation = wanted.grid_generation;
  line.t_admit_ns      = at;
  line.first_subcarrier = wanted.start_prb * SUBCARRIERS;
  line.subcarrier_count = wanted.nof_prb * SUBCARRIERS;
  line_of[static_cast<std::size_t>(wanted.grant)] = static_cast<long>(lines.size() - 1);
  ++tally.offered;

  // The depth of the ring, by a probe: a slot is acquired, its depth is read, and it is given back.
  obs::slot  probe;
  const bool room = ring.try_acquire(probe);
  line.held       = room ? probe.depth : static_cast<std::uint32_t>(config.credits);
  if (room) {
    ring.cancel(probe);
    ++tally.probes;
  }
  if (line.held > tally.held_high_water) {
    tally.held_high_water = line.held;
  }
  std::size_t credit = entries.size();
  for (std::size_t index = 0; index != entries.size(); ++index) {
    if (entries[index].state.load(std::memory_order_acquire) == FREE) {
      credit = index;
      break;
    }
  }
  line.open = open_now;
  if (!room || line.held + open_now >= config.credits || credit == entries.size()) {
    line.result    = observation::dropped;
    line.reason    = "no_credit";
    line.t_done_ns = obs::monotonic_ns();
    ++tally.dropped;
    return false;
  }
  entry&      item   = entries[credit];
  const char* reason = "";
  if (!make_header(wanted, config.numerology, config.rx_ports, item.header, item.expected, reason) ||
      item.header.payload_bytes > config.max_payload_bytes) {
    line.result    = observation::refused;
    line.reason    = *reason != '\0' ? reason : "size";
    line.t_done_ns = obs::monotonic_ns();
    ++tally.refused;
    return false;
  }
  item.line          = lines.size() - 1;
  item.ordinal       = next_ordinal++;
  item.abandon       = false;
  item.elements      = item.expected.shape().elements();
  item.tap_verdict   = verdict::none;
  item.tap_reason    = "";
  item.view          = isac_estimate::producer_view();
  item.t_tap_ns      = 0;
  item.t_submit_ns   = 0;
  item.copied        = copy_state::pending;
  item.counted       = isac_estimate::payload_counts();
  item.t_resolve_ns  = 0;
  item.t_complete_ns = 0;
  item.polls         = 0;
  item.t_admit_ns    = at;
  by_ordinal[item.ordinal % config.credits] = static_cast<std::uint32_t>(credit);
  ++open_now;
  ++tally.taken;
  if (open_now > tally.high_water) {
    tally.high_water = open_now;
  }
  line.credited   = true;
  line.credit     = static_cast<std::uint32_t>(credit);
  line.generation = item.generation;
  line.ordinal    = item.ordinal;
  line.open       = open_now;
  item.key.store(key_of(wanted.rnti, wanted.sfn, wanted.slot), std::memory_order_relaxed);
  item.state.store(ADMITTED, std::memory_order_release); // from here on the tap may take it
  return true;
}

void observer_pool::on_estimate(const isac_estimate::producer_view& view) noexcept
{
  seen_estimates.fetch_add(1, std::memory_order_relaxed);
  const std::uint64_t key   = key_of(view.rnti, view.sfn, view.slot);
  entry*              found = nullptr;
  std::size_t         credit = 0;
  for (std::size_t index = 0; index != entries.size() && found == nullptr; ++index) {
    entry& item = entries[index];
    if (item.state.load(std::memory_order_acquire) != ADMITTED || item.key.load(std::memory_order_relaxed) != key) {
      continue;
    }
    int wanted = ADMITTED;
    if (!item.state.compare_exchange_strong(wanted, TAPPING, std::memory_order_acq_rel)) {
      continue;
    }
    if (item.key.load(std::memory_order_relaxed) != key) {
      // The credit was given back and taken for another grant between the two loads.
      item.state.store(ADMITTED, std::memory_order_release);
      continue;
    }
    found  = &item;
    credit = index;
  }
  if (found == nullptr) {
    // No capture is open for this PDU: a grant outside the set, one without a credit, or one
    // that the scheduler issued behind the close. Nothing is copied.
    (closing.load(std::memory_order_acquire) ? strays_closed : strays).fetch_add(1, std::memory_order_relaxed);
    return;
  }
  found->t_tap_ns = obs::monotonic_ns();
  found->view     = view;
  const char* why = isac_estimate::refusal(found->expected, view);
  if (*why != '\0') {
    found->tap_verdict = verdict::refused;
    found->tap_reason  = why;
  } else if (device.submit(credit, view, staging_of(credit))) {
    found->tap_verdict = verdict::submitted;
  } else {
    found->tap_verdict = verdict::failed;
    found->tap_reason  = "submit";
  }
  found->t_submit_ns = obs::monotonic_ns();
  found->state.store(TAPPED, std::memory_order_release);
}

void observer_pool::complete(long grant) noexcept
{
  if (grant < 0 || static_cast<std::size_t>(grant) >= line_of.size()) {
    return;
  }
  entry*      item   = nullptr;
  std::size_t credit = 0;
  {
    guard      lock(*this);
    const long index = line_of[static_cast<std::size_t>(grant)];
    if (index < 0 || !lines[static_cast<std::size_t>(index)].credited) {
      return; // no capture was opened for this grant
    }
    const observer_line& line = lines[static_cast<std::size_t>(index)];
    entry&               held = entries[line.credit];
    if (line.result != observation::pending || held.generation != line.generation ||
        held.line != static_cast<std::size_t>(index)) {
      // The capture ended before its result came: its epoch ended, or it expired. The credit it
      // had may be another capture's by now, and this completion releases nothing.
      ++tally.stale_completions;
      return;
    }
    for (;;) {
      int now = held.state.load(std::memory_order_acquire);
      if (now == TAPPING) {
        continue;
      }
      if (now == ADMITTED) {
        if (held.state.compare_exchange_strong(now, RESOLVING, std::memory_order_acq_rel)) {
          break;
        }
        continue;
      }
      if (now == TAPPED) {
        held.state.store(RESOLVING, std::memory_order_release);
        break;
      }
      return; // a second result for one grant: the first one holds the capture
    }
    item   = &held;
    credit = line.credit;
  }
  // Outside the lock: the entry is this thread's until it is READY.
  item->t_resolve_ns = obs::monotonic_ns();
  if (item->tap_verdict == verdict::submitted) {
    // Ask for the completion of the copy without waiting for the device.
    for (;;) {
      item->copied = device.poll(credit);
      ++item->polls;
      const std::int64_t asked = obs::monotonic_ns();
      if (item->copied != copy_state::pending) {
        item->t_complete_ns = asked;
        break;
      }
      if (asked - item->t_resolve_ns >= config.resolve_limit_ns) {
        break;
      }
    }
    if (item->copied == copy_state::complete) {
      item->counted = isac_estimate::scan(staging_of(credit), item->elements, mask_of(credit));
    }
  }
  guard lock(*this);
  if (item->abandon) {
    // The epoch ended while this completion held the capture. Nothing of it is published.
    item->abandon = false;
    if (lines[item->line].result == observation::pending) {
      end(*item, observation::abandoned, "epoch");
    }
    if (item->tap_verdict == verdict::submitted && item->copied == copy_state::pending) {
      item->state.store(FLYING, std::memory_order_release);
    } else {
      give_back(*item);
    }
    return;
  }
  item->state.store(READY, std::memory_order_release);
  settle();
}

void observer_pool::finish()
{
  guard lock(*this);
  // What is complete is published. What is open has no result and will get none.
  for (std::size_t credit = 0; credit != entries.size(); ++credit) {
    entry& item = entries[credit];
    await_tap(item);
    const int held = item.state.load(std::memory_order_acquire);
    if (held == ADMITTED || held == TAPPED) {
      if (item.tap_verdict == verdict::submitted) {
        device.drain(credit);
      }
      item.t_resolve_ns = obs::monotonic_ns();
      item.abandon      = true;
      end(item, observation::abandoned, "run_ended");
      item.state.store(READY, std::memory_order_release);
    }
  }
  settle();
  for (std::size_t credit = 0; credit != entries.size(); ++credit) {
    entry& item = entries[credit];
    if (item.state.load(std::memory_order_acquire) == FLYING) {
      device.drain(credit);
      ++tally.late_copies;
      give_back(item);
    }
  }
}

pool_counts observer_pool::counts() const
{
  guard       lock(*this);
  pool_counts made  = tally;
  made.open         = made.taken - made.returned;
  made.estimates    = seen_estimates.load(std::memory_order_relaxed);
  made.unexpected   = strays.load(std::memory_order_relaxed);
  made.after_close  = strays_closed.load(std::memory_order_relaxed);
  made.lock_spins   = spins.load(std::memory_order_relaxed);
  made.pending      = 0;
  for (const observer_line& line : lines) {
    made.pending += line.result == observation::pending ? 1U : 0U;
  }
  return made;
}

void observer_pool::write_lines(std::ostream& out, const std::string& run_id) const
{
  for (const observer_line& line : lines) {
    out << "{";
    put_text(out, "schema", OBSERVATION_SCHEMA);
    out << ", \"run_id\": \"" << run_id << "\", \"key\": \"du." << line.ledger_epoch << "." << line.absolute_slot << "."
        << line.cell << "." << line.rnti << "\", \"sequence\": " << line.sequence << ", \"absolute_slot\": "
        << line.absolute_slot << ", \"member\": " << line.member << ", ";
    put_text(out, "outcome", to_string(line.result));
    out << ", ";
    put_text(out, "reason", line.reason);
    out << ", \"credited\": " << (line.credited ? "true" : "false") << ", \"seen\": " << (line.seen ? "true" : "false")
        << ", \"resident\": " << (line.resident ? "true" : "false") << ", \"credit\": " << line.credit
        << ", \"generation\": " << line.generation << ", \"ordinal\": " << line.ordinal << ", \"open\": " << line.open
        << ", \"held\": " << line.held << ", \"ring_epoch\": " << line.ring_epoch << ", \"ring_sequence\": "
        << line.ring_sequence << ", \"depth\": " << line.depth << ", \"bytes\": " << line.bytes
        << ", \"first_subcarrier\": " << line.first_subcarrier << ", \"subcarrier_count\": " << line.subcarrier_count
        << ", \"valid\": " << line.valid << ", \"holes\": " << line.holes << ", \"polls\": " << line.polls
        << ", \"grid_generation\": " << line.grid_generation << ", \"t_admit_ns\": " << line.t_admit_ns
        << ", \"t_tap_ns\": " << line.t_tap_ns << ", \"t_submit_ns\": " << line.t_submit_ns << ", \"t_resolve_ns\": "
        << line.t_resolve_ns << ", \"t_complete_ns\": " << line.t_complete_ns << ", \"t_publish_ns\": "
        << line.t_publish_ns << ", \"t_done_ns\": " << line.t_done_ns << "}\n";
  }
}

} // namespace isac_du
