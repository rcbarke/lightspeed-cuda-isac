// Unit cases of the two overlap factors and of the loop that applies them (workshop step I-05,
// selector memory_paths).
//
// The loop runs here on a double of the plan that keeps the window rules of the sensing core:
// the slots of one period, a new history for a slot that does not rise, a gap for a window whose
// last slot arrives without the others, and one running window at a time. The double refuses a
// record whose sample times are not those of its slot, as the plan does, by the time rules of the
// core's own header. Nothing of the core is linked: no artifact, no engine and no device.
//
//     overlap_core_test <case>
//
// ASCII only.

#include "overlap_core.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

std::uint64_t allocation_count(); // native/sense_core/tests/alloc_count.cpp

namespace {

int failures = 0;

#define CHECK(condition)                                                                                               \
  do {                                                                                                                 \
    if (!(condition)) {                                                                                                \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition);                               \
      ++failures;                                                                                                      \
    }                                                                                                                  \
  } while (0)

constexpr std::uint32_t PERIOD = 10;
constexpr int           MU     = 1; // 30 kHz
constexpr unsigned      DMRS[2] = {2, 11};

overlap::window_rule rule_of(std::uint32_t ends_at)
{
  overlap::window_rule rule;
  rule.period_slots = PERIOD;
  rule.slots[0]     = 7;
  rule.slots[1]     = 8;
  rule.slots[2]     = 9;
  rule.need         = 3;
  rule.ends_at      = ends_at;
  rule.mu           = MU;
  return rule;
}

obs::record_header header_of(std::uint64_t slot, std::uint64_t sequence, std::uint64_t episode = 0x3000)
{
  obs::record_header header;
  std::memset(&header, 0, sizeof(header));
  header.schema         = obs::RECORD_SCHEMA;
  header.header_bytes   = obs::RECORD_HEADER_BYTES;
  header.epoch          = 1;
  header.sequence       = sequence;
  header.episode        = episode;
  header.opportunity    = 0xabc0000000000000ULL + (episode << 16) + slot;
  header.absolute_slot  = slot;
  header.dmrs_symbols   = (1U << DMRS[0]) | (1U << DMRS[1]);
  header.time_unit      = obs::TIME_TC;
  header.t_first_sample = sense::symbol_time_tc(MU, slot, DMRS[0]);
  header.t_last_sample  = sense::symbol_time_tc(MU, slot, DMRS[1]) + sense::useful_tc(MU);
  header.t_ready_ns     = 1000 * static_cast<std::int64_t>(sequence);
  header.t_publish_ns   = 1000 * static_cast<std::int64_t>(sequence) + 5;
  return header;
}

/// A clock that moves by one step with every reading.
struct fake_clock {
  std::int64_t        t = 1000000;
  static std::int64_t read(void* owner)
  {
    fake_clock* clock = static_cast<fake_clock*>(owner);
    clock->t += 100;
    return clock->t;
  }
};

/// The records of a carrier, in order. A live carrier has published one record more than it
/// delivered when it stands at one of the places of ahead, or at every place with always_ahead.
struct fake_source final : sense::record_source {
  std::vector<obs::record_header> headers;
  std::vector<std::size_t>        ahead;
  std::size_t                     at = 0;
  std::uint64_t                   released = 0;
  std::uint8_t                    payload[8] = {0, 0, 0, 0, 0, 0, 0, 0}, mask[1] = {0xff};
  bool                            is_live = false, always_ahead = false;

  result next(sense_view& view, std::int64_t) override
  {
    if (at == headers.size()) {
      return result::closed;
    }
    view.record  = &headers[at++];
    view.payload = payload;
    view.mask    = mask;
    view.memory  = SENSE_MEMORY_HOST_SHARED;
    view.device  = -1;
    return result::record;
  }
  std::uint64_t pending() override
  {
    if (at == headers.size()) {
      return 0;
    }
    for (std::size_t place : ahead) {
      if (place == at) {
        return 1;
      }
    }
    return always_ahead ? 1 : 0;
  }
  void          release(std::uint64_t sequence) override { released = sequence > released ? sequence : released; }
  std::uint64_t position() override { return at; }
  bool          live() const override { return is_live; }
};

/// A double of the plan with the window rules of the sensing core.
struct fake_plan final : overlap::chain {
  struct window {
    obs::record_header slot[3];
    bool               used[3] = {false, false, false};
    std::uint64_t      period  = 0;
    std::uint32_t      have    = 0;
    bool               active  = false;
  };
  fake_clock*   clock = nullptr;
  fake_source*  source = nullptr;
  window        filling, complete, running;
  bool          has_key = false;
  std::uint64_t key_episode = 0;
  std::int64_t  last_slot = -1, t_submit = 0;
  int           polls = 0, polls_needed = 2, stale_window = -1;
  std::uint64_t offers = 0, resets = 0, gaps = 0, refused = 0, skipped = 0, submissions = 0, collected = 0;
  std::uint64_t released_at_submit_beyond = 0; ///< Submissions that found a record of theirs released by the carrier.
  std::vector<std::uint64_t> submitted_first;  ///< The carrier sequence of the first record of every submission.

  void drop(window& item)
  {
    item.active = false;
    item.have   = 0;
    item.used[0] = item.used[1] = item.used[2] = false;
  }

  sense_status offer(const sense_view& view, sense_answer answers[2], std::uint32_t& count) override
  {
    ++offers;
    count = 0;
    const obs::record_header header = sense::read_header(view.record);
    sense_answer&            answer = answers[0];
    std::memset(&answer, 0, sizeof(answer));
    if (header.t_first_sample != sense::symbol_time_tc(MU, header.absolute_slot, DMRS[0]) ||
        header.t_last_sample != sense::symbol_time_tc(MU, header.absolute_slot, DMRS[1]) + sense::useful_tc(MU)) {
      answer.kind = SENSE_ANSWER_REJECTED;
      ++refused;
      count = 1;
      return SENSE_OK;
    }
    const std::int64_t slot = static_cast<std::int64_t>(header.absolute_slot);
    if (!has_key || header.episode != key_episode || slot <= last_slot) {
      resets += has_key ? 1 : 0;
      drop(filling);
      has_key     = true;
      key_episode = header.episode;
    }
    last_slot                    = slot;
    const std::uint64_t period   = header.absolute_slot / PERIOD;
    const std::uint32_t position = static_cast<std::uint32_t>(header.absolute_slot % PERIOD);
    if (position < 7) {
      return SENSE_OK; // a slot outside the window: passed
    }
    const std::uint32_t index = position - 7;
    if (filling.active && filling.period != period) {
      answers[count++].kind = SENSE_ANSWER_GAP;
      ++gaps;
      drop(filling);
    }
    if (!filling.active) {
      filling.active = true;
      filling.period = period;
      filling.have   = 0;
    }
    filling.slot[index] = header;
    filling.used[index] = true;
    ++filling.have;
    sense_answer& last = answers[count];
    std::memset(&last, 0, sizeof(last));
    if (index != 2) {
      last.kind = SENSE_ANSWER_FILLING;
      ++count;
    } else if (filling.have != 3) {
      last.kind = SENSE_ANSWER_GAP;
      ++gaps;
      drop(filling);
      ++count;
    } else {
      count = 0;
      if (complete.active) {
        answers[count++].kind = SENSE_ANSWER_STALE_SKIPPED;
        ++skipped;
      }
      std::memset(&answers[count], 0, sizeof(sense_answer));
      answers[count++].kind = SENSE_ANSWER_READY;
      complete = filling;
      drop(filling);
    }
    return SENSE_OK;
  }
  bool ready() override { return complete.active; }
  std::uint32_t held(std::uint64_t& oldest) override
  {
    std::uint32_t count = 0;
    oldest              = ~0ULL;
    for (const window* item : {&filling, &complete, &running}) {
      for (unsigned n = 0; n != 3; ++n) {
        if (item->used[n]) {
          ++count;
          oldest = item->slot[n].sequence < oldest ? item->slot[n].sequence : oldest;
        }
      }
    }
    return count;
  }
  sense_status submit() override
  {
    if (!complete.active || running.active) {
      return SENSE_E_STATE;
    }
    running = complete;
    drop(complete);
    polls    = 0;
    t_submit = fake_clock::read(clock);
    submitted_first.push_back(running.slot[0].sequence);
    if (source != nullptr && source->released > running.slot[0].sequence) {
      ++released_at_submit_beyond;
    }
    ++submissions;
    return SENSE_OK;
  }
  bool poll() override { return running.active && ++polls >= polls_needed; }
  sense_status collect(sense_decision& decision) override
  {
    if (!running.active) {
      return SENSE_E_STATE;
    }
    std::memset(&decision, 0, sizeof(decision));
    decision.status       = static_cast<int>(collected) == stale_window ? SENSE_DECISION_STALE : SENSE_DECISION_OK;
    decision.epoch        = running.slot[0].epoch;
    decision.episode      = running.slot[0].episode;
    decision.period       = running.period;
    decision.contributors = 3;
    for (unsigned n = 0; n != 3; ++n) {
      decision.contributing[n].sequence      = running.slot[n].sequence;
      decision.contributing[n].opportunity   = running.slot[n].opportunity;
      decision.contributing[n].absolute_slot = running.slot[n].absolute_slot;
    }
    decision.t_ready_ns    = running.slot[2].t_ready_ns;
    decision.t_publish_ns  = running.slot[2].t_publish_ns;
    decision.t_submit_ns   = t_submit;
    decision.t_ingest_ns   = t_submit + 10;
    decision.t_kernels_ns  = t_submit + 20;
    decision.t_engine_ns   = t_submit + 30;
    decision.t_decision_ns = fake_clock::read(clock);
    decision.logit         = -1.5f + static_cast<float>(running.period);
    decision.present       = decision.logit > 0.0f ? 1 : 0;
    decision.valid = decision.elements = 96;
    drop(running);
    ++collected;
    return SENSE_OK;
  }
  sense_status close_open(sense_answer& answer) override
  {
    std::memset(&answer, 0, sizeof(answer));
    if (!filling.active) {
      return SENSE_E_STATE;
    }
    answer.kind = SENSE_ANSWER_GAP;
    drop(filling);
    return SENSE_OK;
  }
};

/// The uplink slots of some periods of one episode, in the order of the carrier.
void periods(fake_source& source, unsigned count, std::uint64_t episode = 0x3000)
{
  for (unsigned period = 0; period != count; ++period) {
    for (std::uint64_t slot : {7U, 8U, 9U}) {
      source.headers.push_back(header_of(PERIOD * period + slot, source.headers.size(), episode));
    }
  }
}

struct bench {
  fake_clock            clock;
  fake_source           source;
  fake_plan             plan;
  overlap::loop_options options;

  bench()
  {
    plan.clock          = &clock;
    plan.source         = &source;
    options.clock       = &fake_clock::read;
    options.clock_owner = &clock;
    options.lines       = 256;
  }
};

// ---------------------------------------------------------------------------------------------- cases

/// A window of three consecutive uplink slots that ends at the first or the second slot of a
/// burst is shown to the plan as the three slots of one period.
void case_phase_slots()
{
  std::uint64_t shown = 0;
  std::uint32_t index = 0;
  // The phase of the demonstration: every slot is shown as itself.
  const overlap::window_rule third = rule_of(2);
  CHECK(overlap::shift_of(third) == 0);
  for (std::uint64_t slot : {7U, 8U, 9U, 17U, 29U}) {
    CHECK(overlap::shown_slot(third, slot, shown, index) && shown == slot && index == slot % PERIOD - 7);
  }
  // A window that ends at the first slot of a burst: slots 8 and 9 of one period and slot 7 of the next.
  const overlap::window_rule first = rule_of(0);
  CHECK(overlap::shift_of(first) == 2);
  const std::uint64_t window_first[3] = {8, 9, 17};
  for (unsigned n = 0; n != 3; ++n) {
    CHECK(overlap::shown_slot(first, window_first[n], shown, index) && shown == 17 + n && index == n);
  }
  CHECK(overlap::shown_slot(first, 7, shown, index) && shown == 9 && index == 2); // the first record closes a window
  // A window that ends at the second slot of a burst: slot 9 of one period and slots 7 and 8 of the next.
  const overlap::window_rule second = rule_of(1);
  CHECK(overlap::shift_of(second) == 1);
  const std::uint64_t window_second[3] = {9, 17, 18};
  for (unsigned n = 0; n != 3; ++n) {
    CHECK(overlap::shown_slot(second, window_second[n], shown, index) && shown == 17 + n && index == n);
  }
  // Far into a run, and a slot of the downlink.
  CHECK(overlap::shown_slot(first, 10 * 4000 + 8, shown, index) && shown == 10 * 4001 + 7 && index == 0);
  CHECK(!overlap::shown_slot(first, 23, shown, index) && shown == 23 && index == overlap::MAX_SLOTS);
  CHECK(std::string(overlap::phase_name(0)) == "first" && std::string(overlap::phase_name(2)) == "third");
  CHECK(overlap::phase_of("second") == 1 && overlap::phase_of("last") == overlap::MAX_SLOTS);
}

/// The copy of a header that the plan is shown names the shown slot with the sample times of
/// that slot, by the time rules of the core. The record keeps its keys.
void case_phase_times()
{
  const overlap::window_rule first = rule_of(0);
  obs::record_header         header = header_of(8, 41);
  const obs::record_header   before = header;
  CHECK(overlap::show(first, header));
  CHECK(header.absolute_slot == 17);
  CHECK(header.t_first_sample == sense::symbol_time_tc(MU, 17, DMRS[0]));
  CHECK(header.t_last_sample == sense::symbol_time_tc(MU, 17, DMRS[1]) + sense::useful_tc(MU));
  CHECK(header.sequence == before.sequence && header.opportunity == before.opportunity && header.episode == before.episode &&
        header.t_ready_ns == before.t_ready_ns && header.t_publish_ns == before.t_publish_ns);
  // Slot 8 lies 4.5 ms before slot 17 at 30 kHz: 9 slots of 0.5 ms, in T_c.
  CHECK(header.t_first_sample - before.t_first_sample == 9 * (sense::TC_PER_SECOND / 2000));
  // The phase of the demonstration changes nothing, and neither does a slot outside a burst.
  obs::record_header same = before;
  CHECK(!overlap::show(rule_of(2), same) && std::memcmp(&same, &before, sizeof(same)) == 0);
  obs::record_header downlink = header_of(3, 1);
  const obs::record_header kept = downlink;
  CHECK(!overlap::show(first, downlink) && std::memcmp(&downlink, &kept, sizeof(kept)) == 0);
  // A record whose sample times are not those of its own slot is shown as it is: the plan refuses it.
  obs::record_header wrong = before;
  wrong.t_last_sample += 1;
  const obs::record_header wrong_before = wrong;
  CHECK(!overlap::show(first, wrong) && std::memcmp(&wrong, &wrong_before, sizeof(wrong)) == 0);
  obs::record_header other_unit = before;
  other_unit.time_unit = obs::TIME_TAI_NS;
  CHECK(!overlap::show(first, other_unit) && other_unit.absolute_slot == 8);
}

/// With a load of one in the phase of the demonstration the loop is the sensor loop: one
/// submission per window, each the decision of its window.
void case_one_per_window()
{
  bench made;
  periods(made.source, 4);
  overlap::sensor sensor(made.plan, rule_of(2), made.options);
  CHECK(sensor.run(made.source) == SENSE_OK);
  const overlap::loop_counters& counts = sensor.counters();
  CHECK(counts.read == 12 && counts.windows == 4 && counts.submissions == 4 && counts.repeats == 0);
  CHECK(counts.shown == 0 && counts.filling == 8 && counts.ready == 4 && counts.gap == 0 && counts.closed);
  CHECK(made.plan.offers == 12 && made.plan.resets == 0 && sensor.count() == 4);
  for (std::size_t n = 0; n != sensor.count(); ++n) {
    const overlap::submission& line = sensor.lines()[n];
    CHECK(line.window == n && line.repeat == 0 && line.of == 1 && line.records == 3);
    for (unsigned k = 0; k != 3; ++k) {
      CHECK(line.sequence[k] == 3 * n + k && line.slot[k] == PERIOD * n + 7 + k && line.shown[k] == line.slot[k]);
    }
    CHECK(sensor.line_json(n).find("\"label\": \"window\"") != std::string::npos);
  }
  CHECK(made.source.released == 12);
}

/// A load of four submits the plan four times per window, one submission behind the other, on
/// the records of that window, and the carrier keeps them until the last one has completed.
void case_load_repeats()
{
  bench made;
  made.options.load = 4;
  periods(made.source, 3);
  overlap::sensor sensor(made.plan, rule_of(2), made.options);
  CHECK(sensor.run(made.source) == SENSE_OK);
  const overlap::loop_counters& counts = sensor.counters();
  CHECK(counts.windows == 3 && counts.submissions == 12 && counts.repeats == 9 && counts.repeats_cut == 0);
  CHECK(made.plan.submissions == 12 && made.plan.collected == 12 && sensor.count() == 12);
  // The plan takes the records of a window again as a new history: three resets per window.
  CHECK(made.plan.offers == 9 + 27 && made.plan.resets == 9);
  // Only the first pass of a record is an answer of the carrier's stream.
  CHECK(counts.read == 9 && counts.filling == 6 && counts.ready == 3);
  CHECK(made.plan.released_at_submit_beyond == 0);
  for (std::size_t n = 0; n != 12; ++n) {
    const overlap::submission& line = sensor.lines()[n];
    CHECK(line.window == n / 4 && line.repeat == n % 4 && line.of == 4);
    CHECK(line.sequence[0] == 3 * (n / 4) && line.sequence[2] == 3 * (n / 4) + 2);
    CHECK(made.plan.submitted_first[n] == 3 * (n / 4));
    // Submissions follow each other: each is submitted after the decision of the one before it.
    CHECK(n == 0 || line.t_submit_ns > sensor.lines()[n - 1].t_decision_ns);
    CHECK(line.t_submit_ns < line.t_engine_ns && line.t_engine_ns <= line.t_decision_ns);
  }
  CHECK(made.source.released == 9);
}

/// Only the first submission of a window in the phase of the demonstration is the decision of
/// that window. Every other line is load, and a line of another phase names both slots.
void case_labels()
{
  bench third;
  third.options.load = 2;
  periods(third.source, 2);
  overlap::sensor a(third.plan, rule_of(2), third.options);
  CHECK(a.run(third.source) == SENSE_OK && a.count() == 4);
  CHECK(a.line_json(0).find("\"label\": \"window\"") != std::string::npos);
  CHECK(a.line_json(1).find("\"label\": \"load_only\"") != std::string::npos);
  CHECK(a.line_json(2).find("\"label\": \"window\"") != std::string::npos);
  CHECK(a.line_json(0).find("\"window_phase\": \"third\"") != std::string::npos);
  CHECK(a.line_json(0).find("\"schema\": \"sense-overlap-submission/v1\"") != std::string::npos);

  bench first;
  periods(first.source, 3);
  overlap::sensor b(first.plan, rule_of(0), first.options);
  CHECK(b.run(first.source) == SENSE_OK);
  // The first record of an episode closes a window that holds no other record: a gap. Then
  // slots 8, 9 and 7 of the next period, twice. The last two records fill a window that never ends.
  const overlap::loop_counters& counts = b.counters();
  CHECK(counts.read == 9 && counts.shown == 9 && counts.gap == 1 && counts.windows == 2 && b.count() == 2);
  CHECK(first.plan.refused == 0 && first.plan.gaps == 1);
  const overlap::submission& line = b.lines()[0];
  CHECK(line.slot[0] == 8 && line.slot[1] == 9 && line.slot[2] == 17);
  CHECK(line.shown[0] == 17 && line.shown[1] == 18 && line.shown[2] == 19);
  CHECK(line.sequence[0] == 1 && line.sequence[2] == 3);
  const std::string text = b.line_json(0);
  CHECK(text.find("\"label\": \"load_only\"") != std::string::npos && text.find("\"label\": \"window\"") == std::string::npos);
  CHECK(text.find("\"window_phase\": \"first\"") != std::string::npos);
  CHECK(text.find("\"absolute_slot\": 8, \"shown_slot\": 17") != std::string::npos);
  CHECK(text.find("\"absolute_slot\": 17, \"shown_slot\": 19") != std::string::npos);
  char key[64];
  std::snprintf(key, sizeof(key), "\"opportunity\": \"%016llx\"", static_cast<unsigned long long>(line.opportunity[0]));
  CHECK(text.find(key) != std::string::npos);
  // A window that ends at the second slot of a burst: slot 9 and slots 7 and 8 of the next period.
  bench second;
  second.options.load = 2;
  periods(second.source, 3);
  overlap::sensor c(second.plan, rule_of(1), second.options);
  CHECK(c.run(second.source) == SENSE_OK && c.counters().windows == 2 && c.count() == 4);
  CHECK(c.lines()[0].slot[0] == 9 && c.lines()[0].slot[1] == 17 && c.lines()[0].slot[2] == 18);
  CHECK(c.lines()[1].repeat == 1 && c.lines()[1].slot[2] == 18 && second.plan.released_at_submit_beyond == 0);
}

/// A complete window that is submitted after a record of the next window was read keeps its
/// own records in its line, and runs once: its load would cost the next window. A sensor that
/// fell a whole window behind skips to the newest one, as the sensor loop does.
void case_backlog()
{
  bench made;
  made.options.load   = 3;
  made.source.is_live = true;
  made.source.ahead   = {3}; // when the first window is complete, the first record of the second is published
  periods(made.source, 3);
  overlap::sensor sensor(made.plan, rule_of(2), made.options);
  CHECK(sensor.run(made.source) == SENSE_OK);
  const overlap::loop_counters& counts = sensor.counters();
  CHECK(counts.windows == 3 && sensor.count() == 1 + 3 + 3);
  CHECK(counts.repeats == 4 && counts.repeats_cut == 2 && counts.stale_skipped == 0 && counts.gap == 0);
  CHECK(made.plan.gaps == 0 && made.plan.resets == 4 && made.plan.released_at_submit_beyond == 0);
  // The line of the first window names its own records, and not the record that was read behind them.
  const overlap::submission& first = sensor.lines()[0];
  CHECK(first.window == 0 && first.repeat == 0 && first.of == 3);
  CHECK(first.sequence[0] == 0 && first.sequence[1] == 1 && first.sequence[2] == 2 && first.slot[0] == 7);
  // The second window lost nothing to the first: it is complete and runs its whole load.
  for (unsigned n = 0; n != 3; ++n) {
    CHECK(sensor.lines()[1 + n].window == 1 && sensor.lines()[1 + n].repeat == n && sensor.lines()[1 + n].sequence[0] == 3);
    CHECK(sensor.lines()[4 + n].window == 2 && sensor.lines()[4 + n].repeat == n && sensor.lines()[4 + n].sequence[2] == 8);
  }

  // A carrier that is always one record ahead: a complete window is overtaken before it runs.
  bench behind;
  behind.options.load        = 3;
  behind.source.is_live      = true;
  behind.source.always_ahead = true;
  periods(behind.source, 3);
  overlap::sensor late(behind.plan, rule_of(2), behind.options);
  CHECK(late.run(behind.source) == SENSE_OK);
  CHECK(late.counters().windows == 1 && late.counters().stale_skipped == 2 && late.count() == 3);
  CHECK(late.lines()[0].sequence[0] == 6 && late.lines()[2].repeat == 2 && behind.plan.skipped == 2);
}

/// A window of which a record was rewritten while it was read yields no score, and no load.
void case_stale()
{
  bench made;
  made.options.load      = 4;
  made.plan.stale_window = 0;
  periods(made.source, 2);
  overlap::sensor sensor(made.plan, rule_of(2), made.options);
  CHECK(sensor.run(made.source) == SENSE_OK);
  CHECK(sensor.counters().windows == 2 && sensor.counters().repeats == 3 && sensor.counters().repeats_cut == 3);
  CHECK(sensor.count() == 5 && sensor.lines()[0].status == SENSE_DECISION_STALE);
  const std::string text = sensor.line_json(0);
  CHECK(text.find("\"status\": \"stale\"") != std::string::npos && text.find("\"logit\": null") != std::string::npos);
  CHECK(sensor.line_json(1).find("\"status\": \"ok\"") != std::string::npos);
}

/// The loop keeps what it was given room for, counts the rest, and allocates nothing while
/// records arrive.
void case_bounded()
{
  bench small;
  small.options.lines = 3;
  small.options.load  = 2;
  periods(small.source, 3);
  overlap::sensor a(small.plan, rule_of(2), small.options);
  CHECK(a.run(small.source) == SENSE_OK);
  CHECK(a.count() == 3 && a.counters().lines_not_kept == 3 && a.counters().submissions == 6);

  bench made;
  made.options.load  = 8;
  made.options.lines = 1024;
  periods(made.source, 40);
  made.plan.submitted_first.reserve(1024);
  overlap::sensor b(made.plan, rule_of(0), made.options);
  const std::uint64_t before = allocation_count();
  const sense_status  ran    = b.run(made.source);
  const std::uint64_t after  = allocation_count();
  CHECK(ran == SENSE_OK && b.counters().windows == 39 && b.count() == 39 * 8);
  CHECK(after == before);
  // A load outside its range is brought into it.
  bench wide;
  wide.options.load = 1000;
  periods(wide.source, 1);
  overlap::sensor c(wide.plan, rule_of(2), wide.options);
  CHECK(c.run(wide.source) == SENSE_OK && c.counters().submissions == overlap::MAX_LOAD);
}

/// What names no window is refused with its reason.
void case_refusals()
{
  CHECK(overlap::check(rule_of(2)).empty() && overlap::check(rule_of(0)).empty());
  CHECK(overlap::check(rule_of(3)).find("ends at one of the first 3 slots of a burst") != std::string::npos);
  overlap::window_rule rule = rule_of(2);
  rule.slots[1]             = 7;
  CHECK(overlap::check(rule).find("rising slots of one period") != std::string::npos);
  rule          = rule_of(2);
  rule.slots[2] = 10;
  CHECK(overlap::check(rule).find("rising slots of one period") != std::string::npos);
  rule      = rule_of(2);
  rule.need = 0;
  CHECK(overlap::check(rule).find("1 to 8 slots") != std::string::npos);
  rule    = rule_of(2);
  rule.mu = 4;
  CHECK(overlap::check(rule).find("numerology") != std::string::npos);
  rule              = rule_of(2);
  rule.period_slots = 2;
  CHECK(overlap::check(rule).find("no fewer slots") != std::string::npos);
  // Two episodes on one carrier in a moved phase: a window never spans them.
  bench made;
  periods(made.source, 3, 0x3000);
  periods(made.source, 3, 0x3001);
  overlap::sensor sensor(made.plan, rule_of(0), made.options);
  CHECK(sensor.run(made.source) == SENSE_OK);
  CHECK(sensor.counters().windows == 4 && sensor.counters().gap == 2);
  for (std::size_t n = 0; n != sensor.count(); ++n) {
    CHECK(sensor.lines()[n].episode == (n < 2 ? 0x3000U : 0x3001U));
  }
}

} // namespace

int main(int argc, char** argv)
{
  const std::map<std::string, void (*)()> cases = {
      {"phase_slots", case_phase_slots}, {"phase_times", case_phase_times}, {"one_per_window", case_one_per_window},
      {"load_repeats", case_load_repeats}, {"labels", case_labels},         {"backlog", case_backlog},
      {"stale", case_stale},               {"bounded", case_bounded},       {"refusals", case_refusals}};
  if (argc != 2) {
    std::fprintf(stderr, "Usage: overlap_core_test <case>\n");
    for (const auto& item : cases) {
      std::fprintf(stderr, "  %s\n", item.first.c_str());
    }
    return 2;
  }
  const auto found = cases.find(argv[1]);
  if (found == cases.end()) {
    std::fprintf(stderr, "overlap_core_test: no case %s\n", argv[1]);
    return 2;
  }
  try {
    found->second();
  } catch (const std::exception& fault) {
    std::fprintf(stderr, "%s: %s\n", argv[1], fault.what());
    return 1;
  }
  if (failures != 0) {
    std::fprintf(stderr, "%s: %d check(s) failed\n", argv[1], failures);
    return 1;
  }
  std::printf("%s: ok\n", argv[1]);
  return 0;
}
