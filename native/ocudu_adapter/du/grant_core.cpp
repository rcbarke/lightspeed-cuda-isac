// Binding of live uplink allocations to received grids (Sprint 5.1, selector du_grants). See grant_core.h.
// ASCII only.

#include "grant_core.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <ostream>

namespace isac_du {

// ---------------------------------------------------------------------------------------------- slots

unsigned slots_per_frame(unsigned numerology)
{
  if (numerology > MAX_NUMEROLOGY) {
    throw input_error("a numerology is 0 to " + std::to_string(MAX_NUMEROLOGY) + ", not " + std::to_string(numerology));
  }
  return 10U << numerology;
}

std::uint32_t slot_count(const slot_id& slot)
{
  const unsigned per_frame = slots_per_frame(slot.numerology);
  if (slot.sfn >= NOF_SFNS || slot.slot >= per_frame) {
    throw input_error("frame " + std::to_string(slot.sfn) + ", slot " + std::to_string(slot.slot) +
                      " is no slot of numerology " + std::to_string(slot.numerology));
  }
  return slot.sfn * per_frame + slot.slot;
}

namespace {

/// The position of a slot in the 1024 frames, or false for a slot that is none.
bool position(const slot_id& slot, unsigned numerology, std::uint32_t& count) noexcept
{
  if (slot.numerology != numerology || numerology > MAX_NUMEROLOGY) {
    return false;
  }
  const unsigned per_frame = 10U << numerology;
  if (slot.sfn >= NOF_SFNS || slot.slot >= per_frame) {
    return false;
  }
  count = slot.sfn * per_frame + slot.slot;
  return true;
}

/// The absolute slot nearest to anchor that lies at count in the 1024 frames, or false when that
/// slot would lie before the first slot of the axis.
bool nearest(std::uint64_t anchor, std::uint64_t period, std::uint32_t count, std::uint64_t& absolute) noexcept
{
  const std::int64_t span = static_cast<std::int64_t>(period);
  std::int64_t       step = static_cast<std::int64_t>(count) - static_cast<std::int64_t>(anchor % period);
  if (step >= span / 2) {
    step -= span;
  } else if (step < -span / 2) {
    step += span;
  }
  const std::int64_t value = static_cast<std::int64_t>(anchor) + step;
  if (value < 0) {
    return false;
  }
  absolute = static_cast<std::uint64_t>(value);
  return true;
}

} // namespace

slot_clock::slot_clock(unsigned numerology_) :
  numerology(numerology_), period(static_cast<std::uint64_t>(slots_per_frame(numerology_)) * NOF_SFNS)
{
}

std::uint64_t slot_clock::unwrap(const slot_id& slot) const
{
  if (slot.numerology != numerology) {
    throw input_error("a slot of numerology " + std::to_string(slot.numerology) + " on a clock of numerology " +
                      std::to_string(numerology));
  }
  const std::uint32_t count    = slot_count(slot);
  std::uint64_t       absolute = 0;
  if (!nearest(newest, period, count, absolute)) {
    throw state_error("frame " + std::to_string(slot.sfn) + ", slot " + std::to_string(slot.slot) +
                      " lies before the first slot of the epoch");
  }
  return absolute;
}

std::uint64_t slot_clock::advance(const slot_id& slot)
{
  if (!running) {
    if (slot.numerology != numerology) {
      throw input_error("a slot of numerology " + std::to_string(slot.numerology) + " on a clock of numerology " +
                        std::to_string(numerology));
    }
    newest  = slot_count(slot);
    running = true;
    return newest;
  }
  const std::uint64_t absolute = unwrap(slot);
  if (absolute > newest) {
    wrapped += absolute / period - newest / period;
    newest = absolute;
  }
  return absolute;
}

std::uint64_t slot_clock::locate(const slot_id& slot) const
{
  if (!running) {
    throw state_error("the clock of the epoch has not started: no slot was offered yet");
  }
  return unwrap(slot);
}

void slot_clock::reset()
{
  running = false;
  newest  = 0;
}

// ---------------------------------------------------------------------------------------------- descriptor

const char* to_string(mcs_table value)
{
  switch (value) {
    case mcs_table::qam64:
      return "qam64";
    case mcs_table::qam256:
      return "qam256";
    case mcs_table::qam64_low_se:
      return "qam64LowSe";
    default:
      return "other";
  }
}

mcs_table mcs_table_of(const std::string& name)
{
  if (name == "qam64") {
    return mcs_table::qam64;
  }
  if (name == "qam256") {
    return mcs_table::qam256;
  }
  if (name == "qam64LowSe") {
    return mcs_table::qam64_low_se;
  }
  throw input_error("an MCS table is qam64, qam256 or qam64LowSe, not '" + name + "'");
}

// ---------------------------------------------------------------------------------------------- declared set

namespace {

const char* const REASONS[] = {"uci",  "transform_precoding", "frequency_hopping", "not_contiguous", "layers",
                               "retransmission", "rv", "cell", "rnti", "slot", "bwp", "symbols", "dmrs", "n_id",
                               "mcs", "prb", "tbs"};
constexpr int     MATCHED   = static_cast<int>(sizeof(REASONS) / sizeof(REASONS[0]));

/// Position in REASONS of the first difference, or MATCHED.
int first_difference(const member& wanted, const descriptor& found) noexcept
{
  if (found.uci) {
    return 0;
  }
  if (found.transform_precoding) {
    return 1;
  }
  if (found.frequency_hopping) {
    return 2;
  }
  if (!found.contiguous) {
    return 3;
  }
  if (found.layers != wanted.layers) {
    return 4;
  }
  if (!found.new_data) {
    return 5;
  }
  if (found.rv != wanted.rv) {
    return 6;
  }
  if (found.cell != wanted.cell) {
    return 7;
  }
  if (found.rnti != wanted.rnti) {
    return 8;
  }
  if (found.slot.slot != wanted.slot) {
    return 9;
  }
  if (found.bwp_start != wanted.bwp_start || found.bwp_size != wanted.bwp_size) {
    return 10;
  }
  if (found.symbol_start != wanted.symbol_start || found.symbol_count != wanted.symbol_count) {
    return 11;
  }
  if (found.dmrs_type != wanted.dmrs_type || found.dmrs_symbol_mask != wanted.dmrs_symbol_mask ||
      found.dmrs_cdm_groups != wanted.dmrs_cdm_groups || found.dmrs_scrambling_id != wanted.dmrs_scrambling_id ||
      found.n_scid != wanted.n_scid) {
    return 12;
  }
  if (found.n_id != wanted.n_id) {
    return 13;
  }
  if (found.table != wanted.table || found.mcs_index != wanted.mcs_index) {
    return 14;
  }
  if (found.prb_start != wanted.prb_start || found.prb_count != wanted.prb_count) {
    return 15;
  }
  if (found.tbs_bytes != wanted.tb.size()) {
    return 16;
  }
  return MATCHED;
}

/// The descriptor that is exactly the grant of a member.
descriptor grant_of(const member& item)
{
  descriptor grant;
  grant.cell               = item.cell;
  grant.rnti               = item.rnti;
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
  grant.layers             = item.layers;
  grant.dmrs_type          = item.dmrs_type;
  grant.dmrs_symbol_mask   = item.dmrs_symbol_mask;
  grant.dmrs_cdm_groups    = item.dmrs_cdm_groups;
  grant.dmrs_scrambling_id = item.dmrs_scrambling_id;
  grant.n_scid             = item.n_scid;
  grant.n_id               = item.n_id;
  grant.tbs_bytes          = static_cast<unsigned>(item.tb.size());
  return grant;
}

} // namespace

const char* mismatch(const member& wanted, const descriptor& found) noexcept
{
  const int where = first_difference(wanted, found);
  return where == MATCHED ? "" : REASONS[where];
}

void grant_set::add(member item)
{
  if (item.member_id.empty()) {
    throw input_error("a member of the grant set has no identifier");
  }
  if (item.prb_count == 0 || item.symbol_count == 0 || item.dmrs_symbol_mask == 0 || item.bwp_size == 0) {
    throw input_error("the member " + item.member_id + " names no resource block, no symbol or no DM-RS symbol");
  }
  if (item.prb_start + item.prb_count > item.bwp_size) {
    throw input_error("the member " + item.member_id + " allocates blocks beyond its bandwidth part");
  }
  if (item.tb.empty()) {
    throw input_error("the member " + item.member_id + " has no transport block");
  }
  if (item.table == mcs_table::other) {
    throw input_error("the member " + item.member_id + " names no MCS table of a grant record");
  }
  const descriptor grant = grant_of(item);
  for (const member& other : members) {
    if (other.member_id == item.member_id) {
      throw input_error("two members of the grant set are named " + item.member_id);
    }
    if (first_difference(other, grant) == MATCHED) {
      throw input_error("the members " + other.member_id + " and " + item.member_id +
                        " are one grant: a descriptor would match both");
    }
  }
  members.push_back(std::move(item));
}

void grant_set::verify() const
{
  for (const member& item : members) {
    const std::string found = isac_replay::sha256_hex(item.tb.data(), item.tb.size());
    if (found != item.tb_sha256) {
      throw input_error("the transport block of the member " + item.member_id + " has the hash " + found +
                        ", and the set binds " + item.tb_sha256);
    }
  }
}

int grant_set::match(const descriptor& found, const char*& reason) const noexcept
{
  int best = -1;
  for (std::size_t index = 0; index != members.size(); ++index) {
    const int where = first_difference(members[index], found);
    if (where == MATCHED) {
      reason = "";
      return static_cast<int>(index);
    }
    best = std::max(best, where);
  }
  reason = best < 0 ? "empty_set" : REASONS[best];
  return -1;
}

// ---------------------------------------------------------------------------------------------- outcomes

const char* to_string(outcome value)
{
  switch (value) {
    case outcome::pending:
      return "pending";
    case outcome::decoded:
      return "decoded";
    case outcome::payload_mismatch:
      return "payload_mismatch";
    case outcome::crc_fail:
      return "crc_fail";
    case outcome::discarded:
      return "discarded";
    case outcome::no_stimulus:
      return "no_stimulus";
    case outcome::late:
      return "late";
    case outcome::canceled:
      return "canceled";
    default:
      return "missing";
  }
}

bool is_decode(outcome value)
{
  return value == outcome::decoded || value == outcome::payload_mismatch || value == outcome::crc_fail ||
         value == outcome::discarded;
}

outcome classify(bool discarded, bool crc_ok, bool bytes_equal)
{
  if (discarded) {
    return outcome::discarded;
  }
  if (!crc_ok) {
    return outcome::crc_fail;
  }
  return bytes_equal ? outcome::decoded : outcome::payload_mismatch;
}

const char* to_string(stage value)
{
  switch (value) {
    case stage::offered:
      return "offered";
    case stage::delivered:
      return "delivered";
    case stage::dispatched:
      return "dispatched";
    default:
      return "closed";
  }
}

// ---------------------------------------------------------------------------------------------- ledger

/// A spin lock: a few loads and stores, never a system call.
class ledger::guard
{
public:
  explicit guard(std::atomic_flag& flag_) : flag(flag_)
  {
    while (flag.test_and_set(std::memory_order_acquire)) {
    }
  }
  guard(const guard&)            = delete;
  guard& operator=(const guard&) = delete;
  ~guard() { flag.clear(std::memory_order_release); }

private:
  std::atomic_flag& flag;
};

ledger::ledger(const ledger_config& config_, const grant_set& set_, std::vector<int> stimulus_order) :
  config(config_), set(set_), order(std::move(stimulus_order)), clock(config_.numerology)
{
  if (config.window_slots < 2 || (config.window_slots & (config.window_slots - 1)) != 0) {
    throw input_error("the window of a ledger is a power of two of at least 2 slots, not " +
                      std::to_string(config.window_slots));
  }
  if (config.completion_slots == 0 || config.completion_slots > config.window_slots / 2) {
    throw input_error("a result is awaited for 1 to " + std::to_string(config.window_slots / 2) +
                      " slots, half the window, not " + std::to_string(config.completion_slots));
  }
  if (config.max_grants == 0) {
    throw input_error("a ledger reserves at least one grant");
  }
  if (order.empty()) {
    throw input_error("the stimulus order of a ledger names at least one entry");
  }
  account.reserve(config.max_grants);
  window.resize(static_cast<std::size_t>(config.window_slots) * MAX_CELLS);
  kept_bytes.resize(config.keep_blocks * config.keep_bytes);
  current_epoch = 1;
  tally.epochs  = 1;
}

void ledger::end(line& item, outcome result, const char* reason, std::int64_t t_ns) noexcept
{
  if (item.result == outcome::pending) {
    item.result = result;
    item.reason = reason;
    if (result == outcome::canceled) {
      ++tally.canceled;
    } else if (result == outcome::missing) {
      ++tally.missing;
    }
  }
  if (item.t_complete_ns == 0) {
    item.t_complete_ns = t_ns;
  }
  item.state = stage::closed;
}

void ledger::begin_epoch(std::int64_t t_ns)
{
  guard lock(busy);
  for (line& item : account) {
    if (item.state != stage::closed) {
      end(item, outcome::canceled, "restart", t_ns);
    }
  }
  for (bucket& slot : window) {
    slot.absolute_slot = ~std::uint64_t{0};
    slot.count         = 0;
  }
  clock.reset();
  for (unsigned cell = 0; cell != MAX_CELLS; ++cell) {
    delivered_through[cell] = 0;
    delivered_any[cell]     = false;
  }
  oldest_open = account.size();
  ++current_epoch;
  ++tally.epochs;
}

ledger::bucket& ledger::place(unsigned cell, std::uint64_t absolute_slot) noexcept
{
  bucket& slot = window[static_cast<std::size_t>(cell) * config.window_slots + (absolute_slot & (config.window_slots - 1))];
  if (slot.absolute_slot != absolute_slot) {
    for (std::uint32_t item = 0; item != slot.count; ++item) {
      line& held = account[static_cast<std::size_t>(slot.items[item])];
      if (held.state != stage::closed) {
        ++tally.slot_overruns;
        end(held, held.state == stage::dispatched ? outcome::missing : outcome::canceled, "window", 0);
      }
    }
    slot.absolute_slot = absolute_slot;
    slot.count         = 0;
  }
  return slot;
}

ledger::bucket* ledger::find(unsigned cell, std::uint64_t absolute_slot) noexcept
{
  if (cell >= MAX_CELLS) {
    return nullptr;
  }
  bucket& slot = window[static_cast<std::size_t>(cell) * config.window_slots + (absolute_slot & (config.window_slots - 1))];
  return slot.absolute_slot == absolute_slot ? &slot : nullptr;
}

void ledger::sweep(std::int64_t t_ns) noexcept
{
  while (oldest_open < account.size()) {
    line& item = account[oldest_open];
    if (item.state != stage::closed) {
      if (item.epoch != current_epoch || clock.anchor() < item.absolute_slot + config.completion_slots) {
        break;
      }
      // The slots a result is awaited for have passed.
      if (item.state == stage::dispatched) {
        end(item, outcome::missing, "no_result", t_ns);
      } else {
        end(item, outcome::missing, "not_dispatched", t_ns);
      }
    }
    ++oldest_open;
  }
}

void ledger::on_result(const slot_id&, std::size_t pusch_count) noexcept
{
  guard lock(busy);
  ++tally.results;
  if (pusch_count == 0) {
    ++tally.empty_results;
  }
}

long ledger::offer(const descriptor& grant, std::int64_t t_ns) noexcept
{
  guard lock(busy);
  if (shut.load(std::memory_order_relaxed)) {
    ++tally.after_close;
    return -1;
  }
  std::uint32_t count = 0;
  if (grant.cell >= MAX_CELLS || !position(grant.slot, config.numerology, count)) {
    ++tally.overflow;
    return -1;
  }
  std::uint64_t absolute = 0;
  if (!clock.started()) {
    absolute = clock.advance(grant.slot); // the first slot of the epoch: it cannot throw for a slot that position accepted
  } else {
    const std::uint64_t period = static_cast<std::uint64_t>(10U << config.numerology) * NOF_SFNS;
    if (!nearest(clock.anchor(), period, count, absolute)) {
      ++tally.overflow;
      return -1;
    }
    if (absolute > clock.anchor()) {
      absolute = clock.advance(grant.slot);
    }
  }
  tally.sfn_wraps = clock.wraps();
  sweep(t_ns);
  if (account.size() == config.max_grants) {
    ++tally.overflow;
    return -1;
  }
  bucket& slot = place(grant.cell, absolute);
  for (std::uint32_t item = 0; item != slot.count; ++item) {
    if (account[static_cast<std::size_t>(slot.items[item])].grant.rnti == grant.rnti) {
      ++tally.duplicate_offers;
      return -1;
    }
  }
  if (slot.count == MAX_GRANTS_PER_SLOT) {
    ++tally.overflow;
    return -1;
  }
  const long index = static_cast<long>(account.size());
  account.emplace_back(); // inside the reserved account: no allocation
  line& item         = account.back();
  item.sequence      = static_cast<std::uint64_t>(index);
  item.epoch         = current_epoch;
  item.absolute_slot = absolute;
  item.grant         = grant;
  item.t_offer_ns    = t_ns;
  const char* reason = "";
  item.member        = set.match(grant, reason);
  ++tally.offered;
  if (delivered_any[grant.cell] && absolute <= delivered_through[grant.cell]) {
    // The grid of this slot was handed over already: nothing can carry the grant any more.
    item.result = outcome::late;
    item.reason = "slot_delivered";
    item.state  = stage::closed;
    ++tally.late;
  } else if (item.member >= 0) {
    item.admitted_ordinal = admitted_so_far++;
    item.stimulus         = order[static_cast<std::size_t>(item.admitted_ordinal % order.size())];
    ++tally.admitted;
  } else {
    item.result = outcome::no_stimulus;
    item.reason = reason;
    ++tally.no_stimulus;
  }
  slot.items[slot.count++] = index;
  return index;
}

bool ledger::cancel(unsigned cell, const slot_id& slot, unsigned rnti, std::int64_t t_ns) noexcept
{
  guard         lock(busy);
  std::uint32_t count    = 0;
  std::uint64_t absolute = 0;
  if (!clock.started() || !position(slot, config.numerology, count) ||
      !nearest(clock.anchor(), static_cast<std::uint64_t>(10U << config.numerology) * NOF_SFNS, count, absolute)) {
    return false;
  }
  bucket* found = find(cell, absolute);
  if (found == nullptr) {
    return false;
  }
  for (std::uint32_t item = 0; item != found->count; ++item) {
    line& held = account[static_cast<std::size_t>(found->items[item])];
    if (held.grant.rnti == rnti && held.state != stage::closed) {
      if (held.result == outcome::pending) {
        end(held, outcome::canceled, "withdrawn", t_ns);
      } else {
        // A grant without a stimulus keeps its outcome and takes no result any more.
        held.state = stage::closed;
      }
      return true;
    }
  }
  return false;
}

std::size_t ledger::deliver(unsigned cell, const slot_id& slot, std::uint64_t generation, std::int64_t t_ns,
                            delivery* out, std::size_t capacity) noexcept
{
  guard lock(busy);
  if (generation <= last_generation) {
    ++tally.stale_reads; // a generation is never used twice: nothing is delivered under it
    return 0;
  }
  last_generation        = generation;
  std::uint32_t count    = 0;
  std::uint64_t absolute = 0;
  if (cell >= MAX_CELLS || !clock.started() || !position(slot, config.numerology, count) ||
      !nearest(clock.anchor(), static_cast<std::uint64_t>(10U << config.numerology) * NOF_SFNS, count, absolute)) {
    return 0;
  }
  if (!delivered_any[cell] || absolute > delivered_through[cell]) {
    delivered_through[cell] = absolute;
    delivered_any[cell]     = true;
  }
  bucket* found = find(cell, absolute);
  if (found == nullptr) {
    return 0;
  }
  std::size_t handed = 0;
  for (std::uint32_t item = 0; item != found->count; ++item) {
    line& held = account[static_cast<std::size_t>(found->items[item])];
    if (held.state != stage::offered || held.epoch != current_epoch) {
      continue; // closed, canceled or delivered before: no stale read is dispatched
    }
    held.state        = stage::delivered;
    held.reached      = stage::delivered;
    held.generation   = generation;
    held.t_deliver_ns = t_ns;
    ++tally.delivered;
    if (held.result == outcome::pending && held.member >= 0 && handed < capacity) {
      out[handed].index     = found->items[item];
      out[handed].member    = held.member;
      out[handed].stimulus  = held.stimulus;
      out[handed].prb_start = held.grant.bwp_start + held.grant.prb_start;
      out[handed].prb_count = held.grant.prb_count;
      ++handed;
    }
  }
  return handed;
}

std::size_t ledger::dispatch(unsigned cell, const slot_id& slot, std::uint64_t generation, std::int64_t t_ns, long* out,
                             std::size_t capacity) noexcept
{
  guard         lock(busy);
  std::uint32_t count    = 0;
  std::uint64_t absolute = 0;
  if (cell >= MAX_CELLS || !clock.started() || !position(slot, config.numerology, count) ||
      !nearest(clock.anchor(), static_cast<std::uint64_t>(10U << config.numerology) * NOF_SFNS, count, absolute)) {
    return 0;
  }
  bucket* found = find(cell, absolute);
  if (found == nullptr) {
    return 0;
  }
  std::size_t started = 0;
  bool        stale   = false;
  for (std::uint32_t item = 0; item != found->count; ++item) {
    line& held = account[static_cast<std::size_t>(found->items[item])];
    if (held.state != stage::delivered) {
      continue;
    }
    if (held.generation != generation) {
      stale = true; // the grid that is dispatched is not the grid that was filled for this grant
      continue;
    }
    held.state         = stage::dispatched;
    held.reached       = stage::dispatched;
    held.t_dispatch_ns = t_ns;
    ++tally.dispatched;
    if (started < capacity) {
      out[started++] = found->items[item];
    }
  }
  if (stale) {
    ++tally.stale_reads;
  }
  return started;
}

long ledger::complete(const completion& result) noexcept
{
  guard         lock(busy);
  std::uint32_t count    = 0;
  std::uint64_t absolute = 0;
  if (result.cell >= MAX_CELLS || !clock.started() || !position(result.slot, config.numerology, count) ||
      !nearest(clock.anchor(), static_cast<std::uint64_t>(10U << config.numerology) * NOF_SFNS, count, absolute)) {
    ++tally.unknown_completions;
    return -1;
  }
  bucket* found = find(result.cell, absolute);
  long    index = -1;
  if (found != nullptr) {
    for (std::uint32_t item = 0; item != found->count; ++item) {
      const line& held = account[static_cast<std::size_t>(found->items[item])];
      if (held.grant.rnti == result.rnti && held.grant.harq_id == result.harq_id) {
        index = found->items[item];
        break;
      }
    }
  }
  if (index < 0) {
    ++tally.unknown_completions;
    return -1;
  }
  line& item = account[static_cast<std::size_t>(index)];
  if (item.completed) {
    ++tally.duplicate_completions;
    return -1;
  }
  if (item.state != stage::dispatched || item.epoch != current_epoch ||
      (result.generation != 0 && result.generation != item.generation)) {
    // A result of an older allocation, of a grant that was withdrawn, or of another grid.
    ++tally.stale_completions;
    return -1;
  }
  item.completed     = true;
  item.crc_ok        = result.crc_ok && !result.discarded;
  item.bytes         = result.discarded ? 0 : result.nof_bytes;
  item.sinr_db       = result.sinr_db;
  item.resident      = result.resident;
  item.codeblocks    = result.codeblocks;
  item.t_complete_ns = result.t_ns;
  ++tally.completions;
  if (item.member >= 0) {
    const std::vector<std::uint8_t>& original = set.at(static_cast<std::size_t>(item.member)).tb;
    if (!result.discarded && result.bytes != nullptr) {
      const std::size_t shared = std::min(result.nof_bytes, original.size());
      long long         first  = -1;
      for (std::size_t byte = 0; byte != shared; ++byte) {
        if (result.bytes[byte] != original[byte]) {
          first = static_cast<long long>(byte);
          break;
        }
      }
      item.first_differing_byte = first;
      item.bytes_equal          = first < 0 && result.nof_bytes == original.size();
    }
  }
  if (item.result == outcome::pending) {
    item.result = classify(result.discarded, item.crc_ok, item.bytes_equal);
    if (item.crc_ok && kept_count < config.keep_blocks && result.bytes != nullptr &&
        result.nof_bytes <= config.keep_bytes) {
      std::memcpy(kept_bytes.data() + kept_count * config.keep_bytes, result.bytes, result.nof_bytes);
      item.kept = static_cast<long>(kept_count++);
    }
  }
  item.state = stage::closed;
  return index;
}

void ledger::close() noexcept
{
  shut.store(true, std::memory_order_release);
}

void ledger::finish(std::int64_t t_ns)
{
  guard lock(busy);
  shut.store(true, std::memory_order_release);
  for (line& item : account) {
    if (item.state == stage::closed) {
      continue;
    }
    if (item.state == stage::dispatched) {
      end(item, outcome::missing, "no_result", t_ns);
    } else {
      end(item, outcome::canceled, "run_ended", t_ns);
    }
  }
  oldest_open = account.size();
}

counters ledger::counts() const
{
  guard lock(busy);
  return tally;
}

std::size_t ledger::open() const
{
  guard       lock(busy);
  std::size_t count = 0;
  for (const line& item : account) {
    count += item.state != stage::closed ? 1 : 0;
  }
  return count;
}

bool ledger::ended(long index) const noexcept
{
  guard lock(busy);
  return index >= 0 && static_cast<std::size_t>(index) < account.size() &&
         account[static_cast<std::size_t>(index)].state == stage::closed;
}

const std::uint8_t* ledger::kept_block(const line& item) const
{
  if (item.kept < 0 || static_cast<std::size_t>(item.kept) >= kept_count) {
    return nullptr;
  }
  return kept_bytes.data() + static_cast<std::size_t>(item.kept) * config.keep_bytes;
}

// ---------------------------------------------------------------------------------------------- records

std::string ledger::key_of(const line& item)
{
  return "du." + std::to_string(item.epoch) + "." + std::to_string(item.absolute_slot) + "." +
         std::to_string(item.grant.cell) + "." + std::to_string(item.grant.rnti);
}

namespace {

/// A text as a JSON string. The identifiers of a plan are ASCII: a quote, a backslash and a
/// control character are the only characters that need an escape.
void quoted(std::ostream& out, const std::string& text)
{
  static const char* const digits = "0123456789abcdef";
  out << '"';
  for (const char letter : text) {
    const unsigned char code = static_cast<unsigned char>(letter);
    if (letter == '"' || letter == '\\') {
      out << '\\' << letter;
    } else if (code < 0x20 || code > 0x7e) {
      out << "\\u00" << digits[code >> 4] << digits[code & 0xf];
    } else {
      out << letter;
    }
  }
  out << '"';
}

const char* flag(bool value)
{
  return value ? "true" : "false";
}

} // namespace

void ledger::write_grants(std::ostream& out, const std::string& run_id) const
{
  guard lock(busy);
  for (const line& item : account) {
    const descriptor& grant = item.grant;
    out << "{\"schema\": \"" << GRANT_SCHEMA << "\", \"run_id\": ";
    quoted(out, run_id);
    out << ", \"key\": ";
    quoted(out, key_of(item));
    out << ", \"sequence\": " << item.sequence << ", \"epoch\": " << item.epoch << ", \"absolute_slot\": "
        << item.absolute_slot << ", \"cell\": " << grant.cell << ", \"rnti\": " << grant.rnti << ", \"ue_index\": "
        << grant.ue_index << ", \"numerology\": " << grant.slot.numerology << ", \"sfn\": " << grant.slot.sfn
        << ", \"slot\": " << grant.slot.slot << ", \"harq_id\": " << grant.harq_id << ", \"new_data\": "
        << flag(grant.new_data) << ", \"rv\": " << grant.rv << ", \"mcs\": {\"table\": \"" << to_string(grant.table)
        << "\", \"index\": " << grant.mcs_index << "}, \"bwp\": {\"start_rb\": " << grant.bwp_start << ", \"size_rb\": "
        << grant.bwp_size << "}, \"allocation\": {\"prb_start\": " << grant.prb_start << ", \"prb_count\": "
        << grant.prb_count << ", \"contiguous\": " << flag(grant.contiguous) << ", \"symbol_start\": "
        << grant.symbol_start << ", \"symbol_count\": " << grant.symbol_count << "}, \"dmrs\": {\"config_type\": "
        << grant.dmrs_type << ", \"symbol_mask\": " << grant.dmrs_symbol_mask << ", \"symbols\": [";
    bool first = true;
    for (unsigned symbol = 0; symbol != 32; ++symbol) {
      if ((grant.dmrs_symbol_mask >> symbol) & 1U) {
        out << (first ? "" : ", ") << symbol;
        first = false;
      }
    }
    out << "], \"cdm_groups_without_data\": " << grant.dmrs_cdm_groups << ", \"scrambling_id\": "
        << grant.dmrs_scrambling_id << ", \"n_scid\": " << grant.n_scid << "}, \"n_id\": " << grant.n_id
        << ", \"layers\": " << grant.layers << ", \"tbs_bytes\": " << grant.tbs_bytes << ", \"uci\": " << flag(grant.uci)
        << ", \"transform_precoding\": " << flag(grant.transform_precoding) << ", \"frequency_hopping\": "
        << flag(grant.frequency_hopping) << ", \"k2\": " << grant.k2 << ", \"nof_retxs\": " << grant.nof_retxs
        << ", \"admission\": \""
        << (item.result == outcome::late ? "late" : item.member >= 0 && item.result != outcome::no_stimulus ? "admitted"
                                                                                                           : "no_stimulus")
        << "\", \"reason\": ";
    quoted(out, item.result == outcome::no_stimulus || item.result == outcome::late ? item.reason : "");
    out << ", \"member\": ";
    if (item.member >= 0) {
      const member& bound = set.at(static_cast<std::size_t>(item.member));
      out << item.member << ", \"member_id\": ";
      quoted(out, bound.member_id);
      out << ", \"grant_id\": ";
      quoted(out, bound.grant_id);
      out << ", \"record_sha256\": ";
      quoted(out, bound.record_sha256);
    } else {
      out << "null, \"member_id\": null, \"grant_id\": null, \"record_sha256\": null";
    }
    out << ", \"stimulus\": ";
    if (item.stimulus >= 0) {
      out << item.stimulus;
    } else {
      out << "null";
    }
    out << ", \"admitted_ordinal\": ";
    if (item.stimulus >= 0) {
      out << item.admitted_ordinal;
    } else {
      out << "null";
    }
    out << ", \"t_offer_ns\": " << item.t_offer_ns << "}\n";
  }
}

void ledger::write_radio(std::ostream& out, const std::string& run_id) const
{
  guard lock(busy);
  for (const line& item : account) {
    out << "{\"schema\": \"" << RADIO_SCHEMA << "\", \"run_id\": ";
    quoted(out, run_id);
    out << ", \"key\": ";
    quoted(out, key_of(item));
    out << ", \"sequence\": " << item.sequence << ", \"outcome\": \"" << to_string(item.result) << "\", \"reason\": ";
    quoted(out, item.reason);
    out << ", \"stage\": \"" << to_string(item.reached) << "\", \"grid_generation\": ";
    if (item.generation != 0) {
      out << item.generation;
    } else {
      out << "null";
    }
    out << ", \"completed\": " << flag(item.completed) << ", \"crc_ok\": ";
    if (item.completed) {
      out << flag(item.crc_ok);
    } else {
      out << "null";
    }
    out << ", \"bytes\": " << item.bytes << ", \"bytes_equal\": ";
    if (item.completed && item.member >= 0) {
      out << flag(item.bytes_equal);
    } else {
      out << "null";
    }
    out << ", \"first_differing_byte\": " << item.first_differing_byte << ", \"sinr_db\": ";
    if (item.completed && std::isfinite(item.sinr_db)) {
      out << item.sinr_db;
    } else {
      out << "null";
    }
    out << ", \"resident\": ";
    if (item.completed) {
      out << flag(item.resident);
    } else {
      out << "null";
    }
    out << ", \"codeblocks\": " << item.codeblocks << ", \"kept\": ";
    if (item.kept >= 0) {
      out << item.kept;
    } else {
      out << "null";
    }
    out << ", \"t_offer_ns\": " << item.t_offer_ns << ", \"t_deliver_ns\": " << item.t_deliver_ns
        << ", \"t_dispatch_ns\": " << item.t_dispatch_ns << ", \"t_complete_ns\": " << item.t_complete_ns << "}\n";
  }
}

} // namespace isac_du
