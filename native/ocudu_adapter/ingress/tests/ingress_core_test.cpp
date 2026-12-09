// Unit cases of the ingress core (Sprint 5.4, selector split_profiles; built with Sprint 5.1).
//
// The target links ingress_core, grant_core and replay_core and nothing else: no OCUDU library,
// no test framework. A case plays the scheduler and the radio unit of a DU and reads what the
// feed would write into the grid of each slot.
//
//     ingress_core_test            run every case
//     ingress_core_test NAME       run one case (CTest registers each)
//     ingress_core_test --list     print the case names
//
// ASCII only.

#include "grant_core.h"
#include "ingress_core.h"
#include "replay_core.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace isac_ingress;
using isac_du::delivery;
using isac_du::descriptor;
using isac_du::grant_set;
using isac_du::ledger;
using isac_du::ledger_config;
using isac_du::member;
using isac_du::slot_id;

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

/// A small carrier: two receive ports, three symbols and four resource blocks.
carrier small_carrier()
{
  carrier shape;
  shape.rx_ports    = 2;
  shape.symbols     = 3;
  shape.subcarriers = 48;
  return shape;
}

/// A grid whose every value names its member, entry, port, symbol and subcarrier.
std::vector<cf32> grid_of(const carrier& shape, unsigned entry, unsigned member_index)
{
  std::vector<cf32> values(shape.values());
  for (unsigned port = 0; port != shape.rx_ports; ++port) {
    for (unsigned symbol = 0; symbol != shape.symbols; ++symbol) {
      for (unsigned subcarrier = 0; subcarrier != shape.subcarriers; ++subcarrier) {
        values[(static_cast<std::size_t>(port) * shape.symbols + symbol) * shape.subcarriers + subcarrier] =
            cf32(static_cast<float>(1000 * (entry + 1) + 100 * (member_index + 1) + 10 * port + symbol),
                 static_cast<float>(subcarrier));
      }
    }
  }
  return values;
}

member make_member(const std::string& name, unsigned slot, unsigned prb_start, unsigned prb_count, unsigned rnti)
{
  member item;
  item.member_id          = name;
  item.grant_id           = "grant-" + name;
  item.record_sha256      = "record-" + name;
  item.rnti               = rnti;
  item.slot               = slot;
  item.bwp_size           = 4;
  item.prb_start          = prb_start;
  item.prb_count          = prb_count;
  item.symbol_count       = 3;
  item.mcs_index          = 10;
  item.dmrs_symbol_mask   = 1U << 1;
  item.dmrs_scrambling_id = 1;
  item.n_id               = 1;
  item.tb.assign(4 + prb_count, static_cast<std::uint8_t>(rnti));
  item.tb_sha256 = isac_replay::sha256_hex(item.tb.data(), item.tb.size());
  return item;
}

descriptor grant_for(const member& item, unsigned sfn, unsigned harq_id)
{
  descriptor grant;
  grant.rnti               = item.rnti;
  grant.slot.numerology    = 1;
  grant.slot.sfn           = sfn;
  grant.slot.slot          = item.slot;
  grant.bwp_size           = item.bwp_size;
  grant.prb_start          = item.prb_start;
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

ledger_config small_config()
{
  ledger_config config;
  config.max_grants       = 32;
  config.window_slots     = 64;
  config.completion_slots = 16;
  return config;
}

/// Two entries, each with a grid for each of the given members.
void fill(stimulus_store& store, std::size_t members)
{
  stimulus_entry good;
  good.stimulus_id = "unity";
  good.kind        = "known_good";
  good.expect      = "decoded";
  stimulus_entry bad;
  bad.stimulus_id = "zero";
  bad.kind        = "crc_failure";
  bad.expect      = "crc_fail";
  store.add(good);
  store.add(bad);
  for (unsigned entry = 0; entry != 2; ++entry) {
    for (unsigned item = 0; item != members; ++item) {
      store.set(static_cast<int>(entry), static_cast<int>(item), grid_of(store.shape(), entry, item));
    }
  }
}

// ---------------------------------------------------------------------------------------------- cases

// What a store refuses, and what it hands out.
void case_store()
{
  const carrier shape = small_carrier();
  carrier       none  = shape;
  none.rx_ports       = 0;
  CHECK_THROWS(stimulus_store(none, 1), input_error, "receive port");
  CHECK_THROWS(stimulus_store(shape, 0), input_error, "at least one member");
  stimulus_store store(shape, 2);
  CHECK_THROWS(store.verify(), input_error, "holds no entry");
  stimulus_entry entry;
  CHECK_THROWS(store.add(entry), input_error, "no identifier");
  entry.stimulus_id = "unity";
  entry.kind        = "known_good";
  entry.expect      = "decoded";
  CHECK(store.add(entry) == 0);
  CHECK_THROWS(store.add(entry), input_error, "are named");
  CHECK_THROWS(store.verify(), input_error, "holds no grid for the member 0");
  store.set(0, 0, grid_of(shape, 0, 0));
  CHECK_THROWS(store.set(0, 0, grid_of(shape, 0, 0)), input_error, "already");
  CHECK_THROWS(store.set(0, 1, std::vector<cf32>(7)), input_error, "holds 7 values");
  CHECK_THROWS(store.set(1, 0, grid_of(shape, 0, 0)), input_error, "no entry 1");
  CHECK_THROWS(store.verify(), input_error, "holds no grid for the member 1");
  CHECK(store.has(0, 0) && !store.has(0, 1) && !store.has(3, 0) && !store.has(0, -1));
  CHECK(store.row(0, 1, 0, 0) == nullptr && store.row(0, 0, 2, 0) == nullptr && store.row(0, 0, 0, 3) == nullptr);
  // A row is the row of the file: port 1, symbol 2 begins at value (1 * 3 + 2) * 48.
  const std::vector<cf32> values = grid_of(shape, 0, 0);
  const cf32*             row    = store.row(0, 0, 1, 2);
  CHECK(row != nullptr && row[0] == values[5 * 48] && row[47] == values[5 * 48 + 47]);
  CHECK(row[5] == cf32(1112.0F, 5.0F));
  CHECK(store.zeros()[0] == cf32(0.0F, 0.0F) && store.zeros()[47] == cf32(0.0F, 0.0F));
  CHECK((store.order_of({"unity", "unity"}) == std::vector<int>{0, 0}));
  CHECK_THROWS(store.order_of({"unity", "other"}), input_error, "does not hold");
  CHECK_THROWS(store.order_of({}), input_error, "names no entry");

  // A file: bound by its hash, refused with another one and with another size.
  char pattern[] = "/tmp/ingress_core_test_XXXXXX";
  const int handle = mkstemp(pattern);
  CHECK(handle >= 0);
  if (handle >= 0) {
    close(handle);
  }
  const std::string path = pattern;
  {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(cf32)));
  }
  const std::string hash = isac_replay::sha256_hex(values.data(), values.size() * sizeof(cf32));
  CHECK_THROWS(store.load(0, 1, path, std::string(64, '0')), input_error, "the plan binds");
  CHECK_THROWS(store.load(0, 1, path + ".none", hash), input_error, "cannot read");
  store.load(0, 1, path, hash);
  CHECK(store.grid_sha256(0, 1) == hash && store.grid_sha256(0, 0) == hash);
  store.verify();
  {
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file.put('x');
  }
  stimulus_store other(shape, 1);
  other.add(entry);
  CHECK_THROWS(other.load(0, 0, path, hash), input_error, "bytes");
  std::remove(path.c_str());
}

// One grant: its grid on every element. No grant: zeros on every element.
void case_rows()
{
  const carrier  shape = small_carrier();
  stimulus_store store(shape, 2);
  fill(store, 2);
  delivery one[1];
  one[0].member    = 1;
  one[0].stimulus  = 0;
  one[0].prb_start = 2;
  one[0].prb_count = 2;
  segment found[4];
  CHECK(rows_of(store, one, 1, 1, 2, found, 4) == 1);
  CHECK(found[0].first_subcarrier == 0 && found[0].count == 48 && found[0].values == store.row(0, 1, 1, 2));
  CHECK(found[0].values[30] == cf32(1212.0F, 30.0F));
  CHECK(rows_of(store, one, 0, 1, 2, found, 4) == 1);
  CHECK(found[0].count == 48 && found[0].values == store.zeros());
  CHECK(rows_of(store, one, 1, 1, 2, found, 0) == 0);
  // A grant whose stimulus the store does not hold: zeros, never the grid of another grant.
  one[0].stimulus = 5;
  CHECK(rows_of(store, one, 1, 0, 0, found, 4) == 1 && found[0].values == store.zeros());
}

// Two grants in one slot: the first grid everywhere, and the allocation of the second from its own.
void case_two_grants()
{
  const carrier  shape = small_carrier();
  stimulus_store store(shape, 2);
  fill(store, 2);
  delivery both[2];
  both[0].member    = 0;
  both[0].stimulus  = 0;
  both[0].prb_start = 0;
  both[0].prb_count = 2;
  both[1].member    = 1;
  both[1].stimulus  = 1;
  both[1].prb_start = 2;
  both[1].prb_count = 2;
  segment found[4];
  CHECK(rows_of(store, both, 2, 0, 1, found, 4) == 2);
  CHECK(found[0].first_subcarrier == 0 && found[0].count == 48 && found[0].values == store.row(0, 0, 0, 1));
  CHECK(found[1].first_subcarrier == 24 && found[1].count == 24 && found[1].values == store.row(1, 1, 0, 1) + 24);
  // What the grid holds once both segments are written, in their order.
  std::vector<cf32> written(48);
  for (std::size_t item = 0; item != 2; ++item) {
    for (unsigned k = 0; k != found[item].count; ++k) {
      written[found[item].first_subcarrier + k] = found[item].values[k];
    }
  }
  CHECK(written[0] == cf32(1101.0F, 0.0F) && written[23] == cf32(1101.0F, 23.0F));
  CHECK(written[24] == cf32(2201.0F, 24.0F) && written[47] == cf32(2201.0F, 47.0F));
  // An allocation that reaches beyond the carrier is cut at its edge.
  both[1].prb_start = 3;
  both[1].prb_count = 5;
  CHECK(rows_of(store, both, 2, 0, 1, found, 4) == 2 && found[1].first_subcarrier == 36 && found[1].count == 12);
  both[1].prb_start = 4;
  CHECK(rows_of(store, both, 2, 0, 1, found, 4) == 1);
  // No room for the second segment: the first one is returned, never a part of a row.
  both[1].prb_start = 2;
  CHECK(rows_of(store, both, 2, 0, 1, found, 1) == 1);
}

// The feed of a sector: one fill per slot under a generation of its own, the grants dispatched
// before the first symbol is handed over, zeros for a slot without an admitted grant.
void case_feed()
{
  const carrier shape = small_carrier();
  grant_set     set;
  set.add(make_member("a7", 7, 0, 4, 0x44));
  set.add(make_member("a8", 8, 0, 4, 0x44));
  stimulus_store store(shape, 2);
  fill(store, 2);
  store.verify();
  ledger                     book(small_config(), set, store.order_of({"unity", "zero"}));
  std::atomic<std::uint64_t> generations{0};
  slot_feed                  feed(book, store, generations, 0);
  CHECK_THROWS(slot_feed(book, store, generations, isac_du::MAX_CELLS), input_error, "cells 0 to");
  const descriptor g7 = grant_for(set.at(0), 5, 1);
  const descriptor g8 = grant_for(set.at(1), 5, 2);
  descriptor       g9 = grant_for(set.at(1), 5, 3);
  g9.slot.slot        = 9; // outside the set
  CHECK(book.offer(g7, 1) == 0 && book.offer(g8, 2) == 1 && book.offer(g9, 3) == 2);
  long    lines[isac_du::MAX_GRANTS_PER_SLOT];
  segment found[4];
  // A dispatch before any slot was opened starts nothing.
  CHECK(feed.dispatch(1, lines, isac_du::MAX_GRANTS_PER_SLOT) == 0);
  const std::uint64_t before = allocation_count();
  // Slot 7: the first notification opens it, the thirteen others change nothing.
  CHECK(feed.begin(g7.slot, 0, true, 10));
  CHECK(feed.delivered() == 1 && feed.generation() == 1 && feed.deliveries()[0].stimulus == 0);
  CHECK(feed.segments(1, 2, found, 4) == 1 && found[0].values == store.row(0, 0, 1, 2));
  CHECK(book.lines()[0].reached == isac_du::stage::delivered);
  CHECK(feed.dispatch(11, lines, isac_du::MAX_GRANTS_PER_SLOT) == 1 && lines[0] == 0);
  CHECK(book.lines()[0].reached == isac_du::stage::dispatched && book.lines()[0].generation == 1);
  for (unsigned symbol = 1; symbol != 14; ++symbol) {
    CHECK(!feed.begin(g7.slot, symbol, true, 12));
  }
  // Slot 8 takes the second entry of the order, under the next generation.
  CHECK(feed.begin(g8.slot, 0, true, 20));
  CHECK(feed.generation() == 2 && feed.deliveries()[0].stimulus == 1);
  CHECK(feed.segments(0, 0, found, 4) == 1 && found[0].values == store.row(1, 1, 0, 0));
  CHECK(feed.dispatch(21, lines, isac_du::MAX_GRANTS_PER_SLOT) == 1 && lines[0] == 1);
  // Slot 9 carries a grant without a stimulus: zeros, and the grant is dispatched all the same,
  // so that the result of its decode finds it.
  CHECK(feed.begin(g9.slot, 0, true, 30));
  CHECK(feed.delivered() == 0 && feed.generation() == 3);
  CHECK(feed.segments(0, 1, found, 4) == 1 && found[0].values == store.zeros() && found[0].count == 48);
  CHECK(feed.dispatch(31, lines, isac_du::MAX_GRANTS_PER_SLOT) == 1 && lines[0] == 2);
  // A slot the scheduler granted nothing in, and a symbol the radio unit marks invalid.
  slot_id quiet = g9.slot;
  quiet.sfn     = 6;
  CHECK(feed.begin(quiet, 0, true, 40) && feed.delivered() == 0);
  CHECK(feed.dispatch(41, lines, isac_du::MAX_GRANTS_PER_SLOT) == 0);
  slot_id broken = quiet;
  broken.slot    = 10;
  CHECK(!feed.begin(broken, 0, false, 50));
  CHECK(allocation_count() == before);
  const feed_counts& tally = feed.counts();
  CHECK(tally.slots == 4 && tally.stimulated == 2 && tally.zero_slots == 2 && tally.grids == 2);
  CHECK(tally.dispatched == 3 && tally.symbols == 18 && tally.repeated == 13 && tally.invalid == 1);
  CHECK(generations.load() == 4);
  CHECK(book.counts().delivered == 3 && book.counts().dispatched == 3 && book.counts().stale_reads == 0);
}

// Two sectors share one counter of generations: no two fills of a run have one generation.
void case_two_sectors()
{
  const carrier shape = small_carrier();
  grant_set     set;
  member        first = make_member("c0", 7, 0, 4, 0x44);
  member        second = make_member("c1", 7, 0, 4, 0x44);
  second.cell = 1;
  set.add(first);
  set.add(second);
  stimulus_store store(shape, 2);
  fill(store, 2);
  ledger                     book(small_config(), set, {0});
  std::atomic<std::uint64_t> generations{0};
  slot_feed                  feed0(book, store, generations, 0);
  slot_feed                  feed1(book, store, generations, 1);
  descriptor                 g0 = grant_for(set.at(0), 0, 1);
  descriptor                 g1 = grant_for(set.at(1), 0, 1);
  g1.cell                       = 1;
  CHECK(book.offer(g0, 1) == 0 && book.offer(g1, 1) == 1);
  long lines[isac_du::MAX_GRANTS_PER_SLOT];
  CHECK(feed0.begin(g0.slot, 0, true, 1) && feed1.begin(g1.slot, 0, true, 1));
  CHECK(feed0.generation() == 1 && feed1.generation() == 2);
  CHECK(feed0.delivered() == 1 && feed0.deliveries()[0].member == 0);
  CHECK(feed1.delivered() == 1 && feed1.deliveries()[0].member == 1);
  CHECK(feed0.dispatch(2, lines, isac_du::MAX_GRANTS_PER_SLOT) == 1 && lines[0] == 0);
  CHECK(feed1.dispatch(2, lines, isac_du::MAX_GRANTS_PER_SLOT) == 1 && lines[0] == 1);
  CHECK(book.lines()[0].generation == 1 && book.lines()[1].generation == 2);
}

struct named_case {
  const char* name;
  void (*body)();
};

const named_case CASES[] = {
    {"store", case_store}, {"rows", case_rows}, {"two_grants", case_two_grants}, {"feed", case_feed},
    {"two_sectors", case_two_sectors},
};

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
    std::cerr << "ingress_core_test: no case named '" << selected << "'" << std::endl;
    return 2;
  }
  return failures == 0 ? 0 : 1;
}
