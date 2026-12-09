// Unit cases of the grant binding core (Sprint 5.1, selector du_grants).
//
// The target links grant_core and replay_core and nothing else: no OCUDU library, no test
// framework. A case plays the three sides of a DU itself: it offers the grants a scheduler would
// issue, hands over the grids as a radio unit would and reports results as a receiver would.
//
//     grant_core_test            run every case
//     grant_core_test NAME       run one case (CTest registers each)
//     grant_core_test --list     print the case names
//     grant_core_test --records DIR
//                                write grants.jsonl and radio.jsonl of a small scripted run into
//                                DIR, for a reader in another language to count
//
// ASCII only.

#include "grant_core.h"
#include "replay_core.h"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace isac_du;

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

// The statement must throw the given type with a message that holds the given text.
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

constexpr unsigned      RNTI = 0x1234;
constexpr std::uint32_t DMRS = (1U << 2) | (1U << 11);

slot_id at(unsigned sfn, unsigned slot, unsigned numerology = 1)
{
  slot_id value;
  value.numerology = numerology;
  value.sfn        = sfn;
  value.slot       = slot;
  return value;
}

/// The transport block of a member: bytes that depend on its name, so that two members never share one.
std::vector<std::uint8_t> block_of(const std::string& name, std::size_t bytes)
{
  std::vector<std::uint8_t> block(bytes);
  unsigned                  state = 17;
  for (const char letter : name) {
    state = state * 131U + static_cast<unsigned char>(letter);
  }
  for (std::size_t index = 0; index != bytes; ++index) {
    state        = state * 1103515245U + 12345U;
    block[index] = static_cast<std::uint8_t>(state >> 16);
  }
  return block;
}

/// A member of the demonstration cell: 51 blocks at 30 kHz, DM-RS on symbols 2 and 11.
member make_member(const std::string& name, unsigned slot, unsigned prb_start, unsigned prb_count, unsigned rnti = RNTI,
                   std::size_t bytes = 0)
{
  member item;
  item.member_id          = name;
  item.grant_id           = "grant-" + name;
  item.record_sha256      = "record-" + name;
  item.rnti               = rnti;
  item.slot               = slot;
  item.bwp_start          = 0;
  item.bwp_size           = 51;
  item.prb_start          = prb_start;
  item.prb_count          = prb_count;
  item.symbol_start       = 0;
  item.symbol_count       = 14;
  item.table              = mcs_table::qam64;
  item.mcs_index          = 10;
  item.rv                 = 0;
  item.layers             = 1;
  item.dmrs_type          = 1;
  item.dmrs_symbol_mask   = DMRS;
  item.dmrs_cdm_groups    = 2;
  item.dmrs_scrambling_id = 1;
  item.n_scid             = 0;
  item.n_id               = 1;
  item.tb                 = block_of(name, bytes != 0 ? bytes : 8U + 3U * prb_count);
  item.tb_sha256          = isac_replay::sha256_hex(item.tb.data(), item.tb.size());
  return item;
}

/// The descriptor a scheduler issues for a member in a frame, on a HARQ process.
descriptor grant_for(const member& item, unsigned sfn, unsigned harq_id = 0)
{
  descriptor grant;
  grant.cell               = item.cell;
  grant.rnti               = item.rnti;
  grant.slot               = at(sfn, item.slot);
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
  grant.harq_id            = harq_id;
  grant.tbs_bytes          = static_cast<unsigned>(item.tb.size());
  grant.layers             = item.layers;
  grant.dmrs_type          = item.dmrs_type;
  grant.dmrs_symbol_mask   = item.dmrs_symbol_mask;
  grant.dmrs_cdm_groups    = item.dmrs_cdm_groups;
  grant.dmrs_scrambling_id = item.dmrs_scrambling_id;
  grant.n_scid             = item.n_scid;
  grant.n_id               = item.n_id;
  grant.k2                 = 4;
  return grant;
}

/// What a receiver reports of a grant: a CRC flag and the bytes it decoded.
completion result_for(const descriptor& grant, bool crc_ok, const std::vector<std::uint8_t>& bytes, std::int64_t t_ns = 0)
{
  completion result;
  result.cell      = grant.cell;
  result.slot      = grant.slot;
  result.rnti      = grant.rnti;
  result.harq_id   = grant.harq_id;
  result.crc_ok    = crc_ok;
  result.bytes     = bytes.empty() ? nullptr : bytes.data();
  result.nof_bytes = bytes.size();
  result.sinr_db   = 30.0F;
  result.t_ns      = t_ns;
  return result;
}

ledger_config small_config()
{
  ledger_config config;
  config.numerology       = 1;
  config.max_grants       = 64;
  config.window_slots     = 64;
  config.completion_slots = 16;
  return config;
}

/// Hands over the grid of a slot and dispatches it, as the ingress does. Returns the deliveries.
std::vector<delivery> hand_over(ledger& book, const slot_id& slot, std::uint64_t generation, unsigned cell = 0)
{
  delivery          found[MAX_GRANTS_PER_SLOT];
  const std::size_t count = book.deliver(cell, slot, generation, 100, found, MAX_GRANTS_PER_SLOT);
  long              lines[MAX_GRANTS_PER_SLOT];
  book.dispatch(cell, slot, generation, 200, lines, MAX_GRANTS_PER_SLOT);
  return std::vector<delivery>(found, found + count);
}

// ---------------------------------------------------------------------------------------------- cases

// The final slot of frame 1023 and then frame 0, at 30 kHz: the absolute slot increases by one.
void case_sfn_wrap()
{
  CHECK(slots_per_frame(0) == 10 && slots_per_frame(1) == 20 && slots_per_frame(4) == 160);
  CHECK(slot_count(at(1023, 19)) == 20479);
  slot_clock clock(1);
  CHECK(!clock.started());
  CHECK_THROWS(clock.locate(at(0, 0)), state_error, "not started");
  const std::uint64_t last = clock.advance(at(1023, 19));
  const std::uint64_t next = clock.advance(at(0, 0));
  CHECK(last == 20479);
  CHECK(next == last + 1);
  CHECK(clock.wraps() == 1);
  CHECK(clock.anchor() == 20480);
  // A slot that lies behind the anchor is read where it was, across the wrap, and moves nothing.
  CHECK(clock.locate(at(1023, 17)) == 20477);
  CHECK(clock.advance(at(1023, 18)) == 20478);
  CHECK(clock.anchor() == 20480);
  // A second pass of frame 1023 is a second wrap, and one slot later again. A slot is read as the
  // one nearest to the anchor, so the scheduler is followed in steps of less than 512 frames.
  CHECK(clock.advance(at(400, 0)) == 20480 + 400 * 20);
  CHECK(clock.advance(at(800, 0)) == 20480 + 800 * 20);
  CHECK(clock.advance(at(1023, 19)) == 2 * 20480 - 1);
  CHECK(clock.advance(at(0, 0)) == 2 * 20480);
  CHECK(clock.wraps() == 2);
  // Every numerology wraps by one slot.
  for (unsigned numerology = 0; numerology <= MAX_NUMEROLOGY; ++numerology) {
    slot_clock    other(numerology);
    const unsigned per_frame = slots_per_frame(numerology);
    const std::uint64_t end  = other.advance(at(1023, per_frame - 1, numerology));
    CHECK(other.advance(at(0, 0, numerology)) == end + 1);
  }
  // A restart begins the axis again.
  clock.reset();
  CHECK(!clock.started());
  CHECK(clock.advance(at(3, 7)) == 67);
  CHECK_THROWS(clock.advance(at(1024, 0)), input_error, "no slot");
  CHECK_THROWS(clock.advance(at(0, 20)), input_error, "no slot");
  CHECK_THROWS(clock.advance(at(0, 0, 0)), input_error, "numerology");
  CHECK_THROWS(slots_per_frame(5), input_error, "numerology");
}

// The wrap inside a ledger: a grant in the last slot of frame 1023 and one in frame 0 are two
// grants under two keys, and a result for each attaches to its own.
void case_wrap_keys()
{
  grant_set set;
  set.add(make_member("s19", 19, 0, 51));
  set.add(make_member("s7", 7, 0, 51));
  ledger book(small_config(), set, {0});
  const descriptor before = grant_for(set.at(0), 1023, 5);
  const descriptor behind = grant_for(set.at(1), 0, 5);
  const long       first  = book.offer(before, 1);
  const long       second = book.offer(behind, 2);
  CHECK(first == 0 && second == 1);
  CHECK(book.lines()[0].absolute_slot == 20479);
  CHECK(book.lines()[1].absolute_slot == 20487);
  CHECK(ledger::key_of(book.lines()[0]) == "du.1.20479.0.4660");
  CHECK(ledger::key_of(book.lines()[1]) == "du.1.20487.0.4660");
  CHECK(book.counts().sfn_wraps == 1);
  hand_over(book, before.slot, 1);
  hand_over(book, behind.slot, 2);
  // The same HARQ process on both: the slot tells them apart.
  CHECK(book.complete(result_for(behind, true, set.at(1).tb)) == 1);
  CHECK(book.complete(result_for(before, true, set.at(0).tb)) == 0);
  CHECK(book.lines()[0].result == outcome::decoded && book.lines()[1].result == outcome::decoded);
}

// Two UEs are granted in one slot. Each grant resolves to its own payload.
void case_two_ues()
{
  grant_set set;
  set.add(make_member("ue-a", 7, 0, 25, 0x44));
  set.add(make_member("ue-b", 7, 25, 26, 0x45));
  CHECK(set.at(0).tb != set.at(1).tb);
  ledger           book(small_config(), set, {0});
  const descriptor a = grant_for(set.at(0), 12, 3);
  const descriptor b = grant_for(set.at(1), 12, 3);
  book.on_result(a.slot, 2);
  CHECK(book.offer(a, 1) == 0);
  CHECK(book.offer(b, 1) == 1);
  CHECK(book.lines()[0].member == 0 && book.lines()[1].member == 1);
  const std::vector<delivery> found = hand_over(book, a.slot, 1);
  CHECK(found.size() == 2);
  CHECK(found[0].member == 0 && found[0].prb_start == 0 && found[0].prb_count == 25);
  CHECK(found[1].member == 1 && found[1].prb_start == 25 && found[1].prb_count == 26);
  // The receiver reports the second UE first, each with the block of its own grant.
  CHECK(book.complete(result_for(b, true, set.at(1).tb)) == 1);
  CHECK(book.complete(result_for(a, true, set.at(0).tb)) == 0);
  CHECK(book.lines()[0].result == outcome::decoded && book.lines()[0].bytes_equal);
  CHECK(book.lines()[1].result == outcome::decoded && book.lines()[1].bytes_equal);
  // A block that belongs to the other UE is a mismatch, not a decode.
  ledger           other(small_config(), set, {0});
  CHECK(other.offer(a, 1) == 0 && other.offer(b, 1) == 1);
  hand_over(other, a.slot, 1);
  CHECK(other.complete(result_for(a, true, set.at(1).tb)) == 0);
  CHECK(other.lines()[0].result == outcome::payload_mismatch);
  CHECK(other.lines()[0].first_differing_byte >= 0 || other.lines()[0].bytes != set.at(0).tb.size());
  // A second grant for one UE in one slot is not offered: the first one stands.
  CHECK(other.offer(a, 2) == -1);
  CHECK(other.counts().duplicate_offers == 1);
  CHECK(other.counts().results == 0 && book.counts().results == 1 && book.counts().empty_results == 0);
}

// The result of the later slot arrives first.
void case_out_of_order()
{
  grant_set set;
  set.add(make_member("s7", 7, 0, 51));
  set.add(make_member("s8", 8, 0, 51));
  set.add(make_member("s9", 9, 0, 51));
  ledger           book(small_config(), set, {0});
  const descriptor g7 = grant_for(set.at(0), 40, 1);
  const descriptor g8 = grant_for(set.at(1), 40, 2);
  const descriptor g9 = grant_for(set.at(2), 40, 3);
  CHECK(book.offer(g7, 1) == 0 && book.offer(g8, 2) == 1 && book.offer(g9, 3) == 2);
  hand_over(book, g7.slot, 1);
  hand_over(book, g8.slot, 2);
  hand_over(book, g9.slot, 3);
  CHECK(book.complete(result_for(g9, true, set.at(2).tb, 30)) == 2);
  CHECK(book.complete(result_for(g7, false, {}, 31)) == 0);
  CHECK(book.complete(result_for(g8, true, set.at(1).tb, 32)) == 1);
  CHECK(book.lines()[0].result == outcome::crc_fail);
  CHECK(book.lines()[1].result == outcome::decoded);
  CHECK(book.lines()[2].result == outcome::decoded);
  CHECK(book.lines()[2].t_complete_ns == 30 && book.lines()[0].t_complete_ns == 31);
  // A second result for a grant that has one is counted and changes nothing.
  CHECK(book.complete(result_for(g7, true, set.at(0).tb)) == -1);
  CHECK(book.lines()[0].result == outcome::crc_fail);
  CHECK(book.counts().duplicate_completions == 1 && book.counts().completions == 3);
  CHECK(book.open() == 0);
}

// An allocation is withdrawn before its slot. Its grid is not handed over, and a result that
// arrives for it attaches to nothing.
void case_canceled()
{
  grant_set set;
  set.add(make_member("s7", 7, 0, 51));
  set.add(make_member("s8", 8, 0, 51));
  ledger           book(small_config(), set, {0});
  const descriptor g7 = grant_for(set.at(0), 2, 1);
  const descriptor g8 = grant_for(set.at(1), 2, 2);
  CHECK(book.offer(g7, 1) == 0 && book.offer(g8, 2) == 1);
  CHECK(book.cancel(0, g7.slot, RNTI, 5));
  CHECK(!book.cancel(0, g7.slot, RNTI, 6));
  CHECK(!book.cancel(0, at(2, 9), RNTI, 6));
  CHECK(book.lines()[0].result == outcome::canceled);
  CHECK(std::string(book.lines()[0].reason) == "withdrawn");
  // No stale read is dispatched: the slot of the withdrawn grant hands over nothing.
  CHECK(hand_over(book, g7.slot, 1).empty());
  CHECK(book.lines()[0].reached == stage::offered && book.lines()[0].generation == 0);
  CHECK(book.complete(result_for(g7, true, set.at(0).tb)) == -1);
  CHECK(book.counts().stale_completions == 1);
  CHECK(book.lines()[0].result == outcome::canceled && !book.lines()[0].completed);
  // The next grant is untouched.
  CHECK(hand_over(book, g8.slot, 2).size() == 1);
  CHECK(book.complete(result_for(g8, true, set.at(1).tb)) == 1);
  CHECK(book.lines()[1].result == outcome::decoded);
  CHECK(book.counts().canceled == 1 && book.counts().delivered == 1 && book.counts().dispatched == 1);
}

// A generation names one fill. It is never used twice, a dispatch under another generation
// dispatches nothing, and a result that names another generation attaches to nothing.
void case_reused_generation()
{
  grant_set set;
  set.add(make_member("s7", 7, 0, 51));
  set.add(make_member("s8", 8, 0, 51));
  ledger           book(small_config(), set, {0});
  const descriptor g7 = grant_for(set.at(0), 9, 1);
  const descriptor g8 = grant_for(set.at(1), 9, 2);
  CHECK(book.offer(g7, 1) == 0 && book.offer(g8, 2) == 1);
  delivery found[MAX_GRANTS_PER_SLOT];
  long     lines[MAX_GRANTS_PER_SLOT];
  CHECK(book.deliver(0, g7.slot, 7, 10, found, MAX_GRANTS_PER_SLOT) == 1);
  // The generation of the first fill for the second slot: nothing is delivered.
  CHECK(book.deliver(0, g8.slot, 7, 11, found, MAX_GRANTS_PER_SLOT) == 0);
  CHECK(book.lines()[1].reached == stage::offered);
  CHECK(book.counts().stale_reads == 1);
  // A dispatch that names another grid than the one that was filled.
  CHECK(book.dispatch(0, g7.slot, 6, 12, lines, MAX_GRANTS_PER_SLOT) == 0);
  CHECK(book.lines()[0].reached == stage::delivered);
  CHECK(book.counts().stale_reads == 2);
  CHECK(book.dispatch(0, g7.slot, 7, 13, lines, MAX_GRANTS_PER_SLOT) == 1 && lines[0] == 0);
  // A result from another grid.
  completion other = result_for(g7, true, set.at(0).tb);
  other.generation = 6;
  CHECK(book.complete(other) == -1);
  CHECK(book.counts().stale_completions == 1 && !book.lines()[0].completed);
  other.generation = 7;
  CHECK(book.complete(other) == 0);
  CHECK(book.lines()[0].result == outcome::decoded && book.lines()[0].generation == 7);
  // The second slot under a generation of its own.
  CHECK(book.deliver(0, g8.slot, 8, 14, found, MAX_GRANTS_PER_SLOT) == 1);
  CHECK(book.dispatch(0, g8.slot, 8, 15, lines, MAX_GRANTS_PER_SLOT) == 1);
  CHECK(book.complete(result_for(g8, true, set.at(1).tb)) == 1);
}

// A restart begins a new epoch. The frame and slot numbers repeat, and a result of the old
// epoch never attaches to the allocation of the new one.
void case_restart()
{
  grant_set set;
  set.add(make_member("s7", 7, 0, 51));
  ledger           book(small_config(), set, {0});
  const descriptor old_grant = grant_for(set.at(0), 100, 4);
  CHECK(book.offer(old_grant, 1) == 0);
  hand_over(book, old_grant.slot, 1);
  CHECK(book.lines()[0].reached == stage::dispatched);
  book.begin_epoch(50);
  CHECK(book.epoch() == 2 && book.counts().epochs == 2);
  CHECK(book.lines()[0].result == outcome::canceled && std::string(book.lines()[0].reason) == "restart");
  // The result of the old decode arrives before anything was offered: there is no clock yet.
  CHECK(book.complete(result_for(old_grant, true, set.at(0).tb)) == -1);
  CHECK(book.counts().unknown_completions == 1);
  // The new epoch issues the same frame, slot, UE and HARQ process.
  const descriptor new_grant = old_grant;
  CHECK(book.offer(new_grant, 60) == 1);
  CHECK(book.lines()[1].epoch == 2 && book.lines()[1].absolute_slot == book.lines()[0].absolute_slot);
  CHECK(ledger::key_of(book.lines()[0]) != ledger::key_of(book.lines()[1]));
  // An old result while the new allocation is not dispatched attaches to nothing.
  CHECK(book.complete(result_for(old_grant, true, set.at(0).tb)) == -1);
  CHECK(book.counts().stale_completions == 1);
  CHECK(!book.lines()[1].completed && book.lines()[1].result == outcome::pending);
  // An old result that names the grid of the old epoch attaches to nothing, dispatched or not.
  hand_over(book, new_grant.slot, 2);
  completion stale = result_for(old_grant, true, set.at(0).tb);
  stale.generation = 1;
  CHECK(book.complete(stale) == -1);
  CHECK(book.counts().stale_completions == 2);
  // Only a result of the current generation closes the new allocation.
  completion fresh = result_for(new_grant, true, set.at(0).tb);
  fresh.generation = 2;
  CHECK(book.complete(fresh) == 1);
  CHECK(book.lines()[1].result == outcome::decoded);
  CHECK(book.lines()[0].result == outcome::canceled && !book.lines()[0].completed);
}

// The declared set: two allocations, blocks 0 to 50 and blocks 10 to 33, over the uplink slots
// 7, 8 and 9 bind six transmit grids. A grant of blocks 0 to 24 is outside the set.
void case_declared_set()
{
  grant_set set;
  for (const unsigned slot : {7U, 8U, 9U}) {
    set.add(make_member("full-s" + std::to_string(slot), slot, 0, 51));
    set.add(make_member("mid-s" + std::to_string(slot), slot, 10, 24));
  }
  CHECK(set.size() == 6);
  set.verify();
  std::set<std::string> grids;
  for (std::size_t index = 0; index != set.size(); ++index) {
    grids.insert(set.at(index).record_sha256);
  }
  CHECK(grids.size() == 6);
  ledger book(small_config(), set, {0});
  // Every member is found by its own grant and by no other.
  for (std::size_t index = 0; index != set.size(); ++index) {
    const char* reason = "x";
    CHECK(set.match(grant_for(set.at(index), 3), reason) == static_cast<int>(index));
    CHECK(std::string(reason).empty());
  }
  // Blocks 0 to 24 in slot 7.
  descriptor outside = grant_for(set.at(0), 3, 6);
  outside.prb_count  = 25;
  outside.tbs_bytes  = 83;
  const char* reason = "";
  CHECK(set.match(outside, reason) == -1);
  CHECK(std::string(reason) == "prb");
  const descriptor inside = grant_for(set.at(3), 3, 7); // mid, slot 8
  CHECK(book.offer(outside, 1) == 0);
  CHECK(book.offer(inside, 2) == 1);
  // It is listed once, with its reason, and has no stimulus.
  CHECK(book.lines().size() == 2);
  CHECK(book.lines()[0].result == outcome::no_stimulus && book.lines()[0].member == -1);
  CHECK(std::string(book.lines()[0].reason) == "prb" && book.lines()[0].stimulus == -1);
  CHECK(book.counts().no_stimulus == 1 && book.counts().admitted == 1 && book.counts().offered == 2);
  // It is counted in no window: the ingress is handed no grid for it.
  CHECK(hand_over(book, outside.slot, 1).empty());
  const std::vector<delivery> found = hand_over(book, inside.slot, 2);
  CHECK(found.size() == 1 && found[0].member == 3 && found[0].prb_start == 10 && found[0].prb_count == 24);
  // The receiver still decodes what the grid of that slot held. Its result is kept beside the
  // outcome and never becomes one: the grant is compared with no transport block.
  CHECK(book.complete(result_for(outside, false, {})) == 0);
  CHECK(book.lines()[0].result == outcome::no_stimulus && book.lines()[0].completed && !book.lines()[0].crc_ok);
  CHECK(!book.lines()[0].bytes_equal && book.lines()[0].first_differing_byte == -1);
  CHECK(book.complete(result_for(inside, true, set.at(3).tb)) == 1);
  CHECK(book.lines()[1].result == outcome::decoded);
  std::ostringstream grants;
  book.write_grants(grants, "unit");
  const std::string text = grants.str();
  CHECK(text.find("\"admission\": \"no_stimulus\", \"reason\": \"prb\", \"member\": null") != std::string::npos);
  CHECK(text.find("\"admission\": \"admitted\", \"reason\": \"\", \"member\": 3, \"member_id\": \"mid-s8\"") !=
        std::string::npos);
}

// Every reason a grant is outside the set, in the order the reasons are tested.
void case_reasons()
{
  const member     wanted = make_member("s7", 7, 0, 51);
  const descriptor equal  = grant_for(wanted, 0);
  CHECK(std::string(mismatch(wanted, equal)).empty());
  struct change {
    const char*                      reason;
    std::function<void(descriptor&)> apply;
  };
  const std::vector<change> changes = {
      {"uci", [](descriptor& grant) { grant.uci = true; }},
      {"transform_precoding", [](descriptor& grant) { grant.transform_precoding = true; }},
      {"frequency_hopping", [](descriptor& grant) { grant.frequency_hopping = true; }},
      {"not_contiguous", [](descriptor& grant) { grant.contiguous = false; }},
      {"layers", [](descriptor& grant) { grant.layers = 2; }},
      {"retransmission", [](descriptor& grant) { grant.new_data = false; }},
      {"rv", [](descriptor& grant) { grant.rv = 2; }},
      {"cell", [](descriptor& grant) { grant.cell = 1; }},
      {"rnti", [](descriptor& grant) { grant.rnti = 0x45; }},
      {"slot", [](descriptor& grant) { grant.slot.slot = 8; }},
      {"bwp", [](descriptor& grant) { grant.bwp_start = 10; }},
      {"symbols", [](descriptor& grant) { grant.symbol_count = 13; }},
      {"dmrs", [](descriptor& grant) { grant.dmrs_symbol_mask = (1U << 2) | (1U << 7) | (1U << 11); }},
      {"n_id", [](descriptor& grant) { grant.n_id = 2; }},
      {"mcs", [](descriptor& grant) { grant.mcs_index = 11; }},
      {"prb", [](descriptor& grant) { grant.prb_start = 1; }},
      {"tbs", [](descriptor& grant) { grant.tbs_bytes += 1; }},
  };
  descriptor all = equal;
  for (std::size_t index = changes.size(); index-- != 0;) {
    descriptor one = equal;
    changes[index].apply(one);
    CHECK(std::string(mismatch(wanted, one)) == changes[index].reason);
    // With every later difference present as well, the earlier one is still the one that is named.
    changes[index].apply(all);
    CHECK(std::string(mismatch(wanted, all)) == changes[index].reason);
  }
  // The reason of a set is that of the member that agrees longest.
  grant_set set;
  const char* reason = "";
  CHECK(set.match(equal, reason) == -1 && std::string(reason) == "empty_set");
  set.add(make_member("s7", 7, 0, 51));
  set.add(make_member("s8", 8, 0, 51));
  descriptor moved = equal;
  moved.mcs_index  = 12;
  CHECK(set.match(moved, reason) == -1 && std::string(reason) == "mcs");
  moved.slot.slot = 9;
  CHECK(set.match(moved, reason) == -1 && std::string(reason) == "slot");
  CHECK(mcs_table_of("qam256") == mcs_table::qam256 && std::string(to_string(mcs_table::qam64_low_se)) == "qam64LowSe");
  CHECK_THROWS(mcs_table_of("qam1024"), input_error, "MCS table");
}

// A grant that arrives when the grid of its slot was handed over ends as late. A grant whose
// result never arrives ends as missing. Both are counted, and neither blocks the run.
void case_late_and_missing()
{
  grant_set set;
  for (const unsigned slot : {7U, 8U, 9U}) {
    set.add(make_member("s" + std::to_string(slot), slot, 0, 51));
  }
  ledger_config config    = small_config();
  config.completion_slots = 4;
  ledger           book(config, set, {0});
  const descriptor g7 = grant_for(set.at(0), 0, 1);
  const descriptor g8 = grant_for(set.at(1), 0, 2);
  const descriptor g9 = grant_for(set.at(2), 0, 3);
  CHECK(book.offer(g7, 1) == 0);
  CHECK(book.offer(g9, 2) == 1);
  hand_over(book, g7.slot, 1);
  hand_over(book, g9.slot, 2);
  // Slot 8 is offered behind slot 9: its grid is gone.
  CHECK(book.offer(g8, 3) == 2);
  CHECK(book.lines()[2].result == outcome::late && book.lines()[2].state == stage::closed);
  CHECK(std::string(book.lines()[2].reason) == "slot_delivered" && book.lines()[2].stimulus == -1);
  CHECK(book.counts().late == 1 && book.counts().admitted == 2);
  // No result for slot 7. The scheduler goes on, and after four slots the grant is missing.
  CHECK(book.complete(result_for(g9, true, set.at(2).tb)) == 1);
  CHECK(book.lines()[0].result == outcome::pending);
  const descriptor next = grant_for(set.at(0), 1, 4); // frame 1, slot 7: twenty slots later
  CHECK(book.offer(next, 9) == 3);
  CHECK(book.lines()[0].result == outcome::missing && std::string(book.lines()[0].reason) == "no_result");
  CHECK(book.counts().missing == 1);
  // The result arrives after all: the grant is closed and takes none.
  CHECK(book.complete(result_for(g7, true, set.at(0).tb)) == -1);
  CHECK(book.counts().stale_completions == 1 && !book.lines()[0].completed);
  // A grant that was never handed over, because its slot never came to the radio unit.
  const descriptor far = grant_for(set.at(1), 2, 5);
  CHECK(book.offer(far, 12) == 4);
  CHECK(book.lines()[3].result == outcome::missing && std::string(book.lines()[3].reason) == "not_dispatched");
  book.finish(20);
  CHECK(book.lines()[4].result == outcome::canceled && std::string(book.lines()[4].reason) == "run_ended");
  CHECK(book.open() == 0);
  // A PDU that the receiver gave up is its own outcome.
  ledger other(small_config(), set, {0});
  CHECK(other.offer(g7, 1) == 0);
  hand_over(other, g7.slot, 1);
  completion dropped = result_for(g7, false, {});
  dropped.discarded  = true;
  CHECK(other.complete(dropped) == 0);
  CHECK(other.lines()[0].result == outcome::discarded && other.lines()[0].bytes == 0);
  CHECK(classify(true, true, true) == outcome::discarded && classify(false, false, true) == outcome::crc_fail);
  CHECK(classify(false, true, false) == outcome::payload_mismatch && classify(false, true, true) == outcome::decoded);
  CHECK(is_decode(outcome::crc_fail) && !is_decode(outcome::no_stimulus) && !is_decode(outcome::missing));
}

// The stimulus of an admitted grant follows the declared order, by the count of admitted grants.
void case_stimulus_order()
{
  grant_set set;
  for (const unsigned slot : {7U, 8U, 9U}) {
    set.add(make_member("s" + std::to_string(slot), slot, 0, 51));
  }
  ledger     book(small_config(), set, {0, 0, 0, 1});
  descriptor outside = grant_for(set.at(0), 0);
  outside.rv         = 2;
  unsigned harq      = 0;
  std::vector<int> seen;
  for (unsigned sfn = 0; sfn != 3; ++sfn) {
    for (std::size_t index = 0; index != set.size(); ++index) {
      if (sfn == 1 && index == 0) {
        outside.slot = at(sfn, 7);
        outside.harq_id = harq++;
        CHECK(book.offer(outside, 1) >= 0); // a grant outside the set takes no place in the order
        continue;
      }
      const long line = book.offer(grant_for(set.at(index), sfn, harq++), 1);
      CHECK(line >= 0);
      seen.push_back(book.lines()[static_cast<std::size_t>(line)].stimulus);
    }
  }
  CHECK((seen == std::vector<int>{0, 0, 0, 1, 0, 0, 0, 1}));
  CHECK(book.lines()[3].stimulus == -1 && book.lines()[3].result == outcome::no_stimulus);
  CHECK(book.counts().admitted == 8 && book.counts().no_stimulus == 1);
}

// Every offered grant is in both records exactly once, under a key that is unique across the
// wrap of the frame number and across a restart. Nothing is allocated between the first offer
// and the close.
void case_accounting()
{
  grant_set set;
  for (const unsigned slot : {7U, 8U, 9U, 17U, 18U, 19U}) {
    set.add(make_member("s" + std::to_string(slot), slot, 0, 51));
  }
  ledger_config config = small_config();
  config.max_grants    = 40;
  config.keep_blocks   = 2;
  config.keep_bytes    = 256;
  ledger   book(config, set, {0, 1});
  unsigned harq       = 0;
  std::uint64_t fills = 0;
  const std::vector<std::uint8_t> nothing;
  delivery found[MAX_GRANTS_PER_SLOT];
  long     started[MAX_GRANTS_PER_SLOT];
  const std::uint64_t before = allocation_count();
  std::size_t offered = 0;
  for (unsigned frame = 0; frame != 4; ++frame) {
    const unsigned sfn = (1022 + frame) % NOF_SFNS; // 1022, 1023, 0, 1: the wrap lies inside the run
    for (std::size_t index = 0; index != set.size(); ++index) {
      const descriptor grant = grant_for(set.at(index), sfn, harq++ % 16);
      book.on_result(grant.slot, 1);
      const long line = book.offer(grant, 10);
      CHECK(line == static_cast<long>(offered));
      ++offered;
      ++fills;
      CHECK(book.deliver(0, grant.slot, fills, 11, found, MAX_GRANTS_PER_SLOT) == 1);
      CHECK(book.dispatch(0, grant.slot, fills, 12, started, MAX_GRANTS_PER_SLOT) == 1);
      const bool fail = book.lines()[static_cast<std::size_t>(line)].stimulus == 1;
      CHECK(book.complete(result_for(grant, !fail, fail ? nothing : set.at(index).tb, 20)) == line);
    }
    if (frame == 1) {
      book.begin_epoch(30); // a restart between frame 1023 and frame 0
    }
  }
  book.close();
  CHECK(allocation_count() == before);
  CHECK(book.offer(grant_for(set.at(0), 5), 40) == -1);
  CHECK(book.counts().after_close == 1 && book.closed());
  book.finish(50);
  const counters tally = book.counts();
  CHECK(tally.offered == 24 && tally.admitted == 24 && tally.completions == 24 && tally.epochs == 2);
  CHECK(tally.results == 24 && tally.overflow == 0 && tally.unknown_completions == 0 && tally.stale_completions == 0);
  std::ostringstream grants;
  std::ostringstream radio;
  book.write_grants(grants, "unit-run");
  book.write_radio(radio, "unit-run");
  std::set<std::string> keys;
  std::size_t           lines = 0;
  std::size_t           decoded = 0;
  std::size_t           failed_crc = 0;
  std::istringstream    read(radio.str());
  for (std::string text; std::getline(read, text);) {
    ++lines;
    const std::size_t from = text.find("\"key\": \"") + 8;
    keys.insert(text.substr(from, text.find('"', from) - from));
    decoded += text.find("\"outcome\": \"decoded\"") != std::string::npos ? 1 : 0;
    failed_crc += text.find("\"outcome\": \"crc_fail\"") != std::string::npos ? 1 : 0;
    CHECK(text.find("\"schema\": \"du-radio/v1\", \"run_id\": \"unit-run\"") == 1);
  }
  CHECK(lines == 24 && keys.size() == 24);
  CHECK(decoded == 12 && failed_crc == 12);
  std::size_t        grant_lines = 0;
  std::istringstream read_grants(grants.str());
  for (std::string text; std::getline(read_grants, text);) {
    const std::size_t from = text.find("\"key\": \"") + 8;
    CHECK(keys.count(text.substr(from, text.find('"', from) - from)) == 1);
    CHECK(text.front() == '{' && text.back() == '}');
    ++grant_lines;
  }
  CHECK(grant_lines == 24);
  // The first two decoded blocks were kept for the archive, and they are the original bytes.
  std::size_t kept = 0;
  for (const line& item : book.lines()) {
    if (item.kept >= 0) {
      const std::uint8_t* block = book.kept_block(item);
      const member&       bound = set.at(static_cast<std::size_t>(item.member));
      CHECK(block != nullptr && std::memcmp(block, bound.tb.data(), bound.tb.size()) == 0);
      ++kept;
    }
  }
  CHECK(kept == 2);
  // The account is reserved: a grant beyond it is counted and not offered.
  ledger_config tiny = small_config();
  tiny.max_grants    = 2;
  ledger small(tiny, set, {0});
  CHECK(small.offer(grant_for(set.at(0), 0, 0), 1) == 0 && small.offer(grant_for(set.at(1), 0, 1), 1) == 1);
  CHECK(small.offer(grant_for(set.at(2), 0, 2), 1) == -1);
  CHECK(small.counts().overflow == 1 && small.lines().size() == 2);
}

// What a set and a ledger refuse.
void case_refusals()
{
  grant_set set;
  set.add(make_member("s7", 7, 0, 51));
  CHECK_THROWS(set.add(make_member("s7", 8, 0, 51)), input_error, "are named");
  CHECK_THROWS(set.add(make_member("again", 7, 0, 51, RNTI, 161)), input_error, "one grant");
  member empty = make_member("empty", 8, 0, 51);
  empty.tb.clear();
  CHECK_THROWS(set.add(empty), input_error, "no transport block");
  member nameless = make_member("", 8, 0, 51);
  CHECK_THROWS(set.add(nameless), input_error, "no identifier");
  member beyond = make_member("beyond", 8, 40, 24);
  CHECK_THROWS(set.add(beyond), input_error, "beyond its bandwidth part");
  member pilots = make_member("pilots", 8, 0, 51);
  pilots.dmrs_symbol_mask = 0;
  CHECK_THROWS(set.add(pilots), input_error, "no DM-RS symbol");
  member table = make_member("table", 8, 0, 51);
  table.table  = mcs_table::other;
  CHECK_THROWS(set.add(table), input_error, "MCS table");
  CHECK(set.size() == 1);
  set.verify();
  grant_set changed;
  member    other = make_member("changed", 7, 0, 51);
  other.tb[3] ^= 0x01;
  changed.add(other);
  CHECK_THROWS(changed.verify(), input_error, "has the hash");

  ledger_config config = small_config();
  config.window_slots  = 48;
  CHECK_THROWS(ledger(config, set, {0}), input_error, "power of two");
  config                  = small_config();
  config.completion_slots = 40;
  CHECK_THROWS(ledger(config, set, {0}), input_error, "half the window");
  config            = small_config();
  config.max_grants = 0;
  CHECK_THROWS(ledger(config, set, {0}), input_error, "at least one grant");
  CHECK_THROWS(ledger(small_config(), set, {}), input_error, "stimulus order");
  // A grant of another numerology, of a cell beyond the ledger and of no slot is counted and not offered.
  ledger     book(small_config(), set, {0});
  descriptor wrong = grant_for(set.at(0), 0);
  wrong.slot.numerology = 0;
  CHECK(book.offer(wrong, 1) == -1);
  wrong      = grant_for(set.at(0), 0);
  wrong.cell = MAX_CELLS;
  CHECK(book.offer(wrong, 1) == -1);
  CHECK(book.counts().overflow == 2 && book.lines().empty());
  // A result before any grant, and a result for a UE the ledger holds no grant of.
  CHECK(book.complete(result_for(grant_for(set.at(0), 0), true, set.at(0).tb)) == -1);
  CHECK(book.offer(grant_for(set.at(0), 0, 1), 1) == 0);
  completion stranger = result_for(grant_for(set.at(0), 0, 1), true, set.at(0).tb);
  stranger.rnti       = 0x99;
  CHECK(book.complete(stranger) == -1);
  CHECK(book.counts().unknown_completions == 2);
}

// A scheduler, a radio unit and a receiver on three threads. Every grant ends once.
void case_threads()
{
  grant_set set;
  for (const unsigned slot : {7U, 8U, 9U, 17U, 18U, 19U}) {
    set.add(make_member("s" + std::to_string(slot), slot, 0, 51));
  }
  ledger_config config    = small_config();
  config.max_grants       = 4096;
  config.window_slots     = 256;
  config.completion_slots = 64;
  ledger            book(config, set, {0});
  const unsigned    frames = 600;
  std::atomic<long> offered{0};
  std::atomic<long> handed{0};
  std::atomic<long> answered{0};
  std::atomic<bool> scheduler_done{false};
  std::atomic<bool> radio_done{false};
  std::thread       scheduler([&]() {
    for (unsigned frame = 0; frame != frames; ++frame) {
      for (std::size_t index = 0; index != set.size(); ++index) {
        // The scheduler runs at most a few grants ahead of the radio unit and of the receiver.
        while (offered.load() - handed.load() > 8 || offered.load() - answered.load() > 8) {
          std::this_thread::yield();
        }
        const unsigned count = static_cast<unsigned>(offered.load());
        if (book.offer(grant_for(set.at(index), (1000 + frame) % NOF_SFNS, count % 16), 1) >= 0) {
          offered.fetch_add(1);
        }
      }
    }
    scheduler_done.store(true);
  });
  std::atomic<long> dispatched{0};
  std::thread       radio([&]() {
    long          next = 0;
    std::uint64_t fill = 0;
    while (!scheduler_done.load() || next < offered.load()) {
      if (next >= offered.load()) {
        std::this_thread::yield();
        continue;
      }
      const descriptor grant = book.lines()[static_cast<std::size_t>(next)].grant;
      delivery         found[MAX_GRANTS_PER_SLOT];
      long             lines[MAX_GRANTS_PER_SLOT];
      book.deliver(0, grant.slot, ++fill, 2, found, MAX_GRANTS_PER_SLOT);
      book.dispatch(0, grant.slot, fill, 3, lines, MAX_GRANTS_PER_SLOT);
      ++next;
      handed.store(next);
      dispatched.store(next);
    }
    radio_done.store(true);
  });
  std::thread receiver([&]() {
    long next = 0;
    while (!radio_done.load() || next < dispatched.load()) {
      if (next >= dispatched.load()) {
        std::this_thread::yield();
        continue;
      }
      const line&   item  = book.lines()[static_cast<std::size_t>(next)];
      const member& bound = set.at(static_cast<std::size_t>(item.member));
      book.complete(result_for(item.grant, true, bound.tb, 4));
      ++next;
      answered.store(next);
    }
  });
  scheduler.join();
  radio.join();
  receiver.join();
  book.finish(5);
  const counters tally = book.counts();
  CHECK(tally.offered == frames * 6 && tally.admitted == frames * 6);
  CHECK(tally.completions == frames * 6 && tally.missing == 0 && tally.canceled == 0 && tally.late == 0);
  CHECK(tally.stale_completions == 0 && tally.unknown_completions == 0 && tally.slot_overruns == 0);
  CHECK(tally.sfn_wraps == 1);
  std::size_t   decoded = 0;
  std::uint64_t last    = 0;
  for (const line& item : book.lines()) {
    decoded += item.result == outcome::decoded ? 1 : 0;
    CHECK(item.absolute_slot > last || item.sequence == 0);
    last = item.absolute_slot;
  }
  CHECK(decoded == frames * 6);
}

struct named_case {
  const char* name;
  void (*body)();
};

const named_case CASES[] = {
    {"sfn_wrap", case_sfn_wrap},
    {"wrap_keys", case_wrap_keys},
    {"two_ues", case_two_ues},
    {"out_of_order", case_out_of_order},
    {"canceled", case_canceled},
    {"reused_generation", case_reused_generation},
    {"restart", case_restart},
    {"declared_set", case_declared_set},
    {"reasons", case_reasons},
    {"late_and_missing", case_late_and_missing},
    {"stimulus_order", case_stimulus_order},
    {"accounting", case_accounting},
    {"refusals", case_refusals},
    {"threads", case_threads},
};

// A scripted run for a reader in another language: the six grids of the declared set, a grant
// outside it, a CRC failure, a restart and a grant that is never answered.
int write_records(const std::string& directory)
{
  grant_set set;
  for (const unsigned slot : {7U, 8U, 9U}) {
    set.add(make_member("full-s" + std::to_string(slot), slot, 0, 51));
    set.add(make_member("mid-s" + std::to_string(slot), slot, 10, 24));
  }
  ledger        book(small_config(), set, {0, 0, 1});
  std::uint64_t fill = 0;
  unsigned      harq = 0;
  for (const unsigned sfn : {1023U, 0U}) {
    for (std::size_t index = 0; index != set.size(); index += 2) {
      const std::size_t which = index + (sfn == 0 ? 1 : 0);
      const descriptor  grant = grant_for(set.at(which), sfn, harq++);
      book.on_result(grant.slot, 1);
      const long line = book.offer(grant, 1000 + 10 * harq);
      hand_over(book, grant.slot, ++fill);
      const bool fail = book.lines()[static_cast<std::size_t>(line)].stimulus == 1;
      book.complete(result_for(grant, !fail, fail ? std::vector<std::uint8_t>() : set.at(which).tb, 2000 + 10 * harq));
    }
  }
  descriptor outside = grant_for(set.at(0), 1, harq++);
  outside.prb_count  = 25;
  outside.tbs_bytes  = 83;
  book.offer(outside, 3000);
  const descriptor unanswered = grant_for(set.at(2), 1, harq++);
  book.offer(unanswered, 3010);
  hand_over(book, unanswered.slot, ++fill);
  book.begin_epoch(4000);
  const descriptor again = grant_for(set.at(0), 1, harq++);
  book.offer(again, 5000);
  hand_over(book, again.slot, ++fill);
  book.complete(result_for(again, true, set.at(0).tb, 5100));
  book.finish(6000);
  std::ofstream grants(directory + "/grants.jsonl", std::ios::binary);
  std::ofstream radio(directory + "/radio.jsonl", std::ios::binary);
  if (!grants || !radio) {
    std::cerr << "grant_core_test: cannot write into " << directory << std::endl;
    return 1;
  }
  book.write_grants(grants, "unit-records");
  book.write_radio(radio, "unit-records");
  return grants.good() && radio.good() ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
  const std::string selected = argc > 1 ? argv[1] : "";
  if (selected == "--records") {
    if (argc != 3) {
      std::cerr << "usage: grant_core_test --records DIR" << std::endl;
      return 2;
    }
    return write_records(argv[2]);
  }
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
    std::cerr << "grant_core_test: no case named '" << selected << "'" << std::endl;
    return 2;
  }
  return failures == 0 ? 0 : 1;
}
