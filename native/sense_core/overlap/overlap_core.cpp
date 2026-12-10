// The two overlap factors of the study and the loop that applies them (workshop step I-05,
// selector memory_paths). Host-free. ASCII only.

#include "overlap_core.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <time.h>

namespace overlap {

namespace {

const char* const PHASES[MAX_SLOTS] = {"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"};

std::int64_t monotonic_ns()
{
  timespec stamp;
  ::clock_gettime(CLOCK_MONOTONIC, &stamp);
  return static_cast<std::int64_t>(stamp.tv_sec) * 1000000000LL + stamp.tv_nsec;
}

inline void relax()
{
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

void put(std::string& out, const char* format, long long value)
{
  char text[96];
  std::snprintf(text, sizeof(text), format, value);
  out += text;
}

void put_key(std::string& out, const char* name, std::uint64_t value)
{
  char text[96];
  std::snprintf(text, sizeof(text), "\"%s\": \"%016llx\"", name, static_cast<unsigned long long>(value));
  out += text;
}

} // namespace

std::string check(const window_rule& rule)
{
  if (rule.need < 1 || rule.need > MAX_SLOTS) {
    return "a window holds 1 to " + std::to_string(MAX_SLOTS) + " slots of a period";
  }
  if (rule.period_slots < rule.need) {
    return "a period holds no fewer slots than a window";
  }
  for (std::uint32_t n = 0; n != rule.need; ++n) {
    if (rule.slots[n] >= rule.period_slots || (n != 0 && rule.slots[n] <= rule.slots[n - 1])) {
      return "the slots of a window are rising slots of one period";
    }
  }
  if (rule.ends_at >= rule.need) {
    return "a window of " + std::to_string(rule.need) + " slots ends at one of the first " + std::to_string(rule.need) +
           " slots of a burst";
  }
  if (rule.mu < 0 || rule.mu > 3) {
    return "the numerology of a cell is 0 to 3";
  }
  return "";
}

const char* phase_name(std::uint32_t ends_at)
{
  return ends_at < MAX_SLOTS ? PHASES[ends_at] : "none";
}

std::uint32_t phase_of(const std::string& name)
{
  for (std::uint32_t n = 0; n != MAX_SLOTS; ++n) {
    if (name == PHASES[n]) {
      return n;
    }
  }
  return MAX_SLOTS;
}

bool shown_slot(const window_rule& rule, std::uint64_t absolute_slot, std::uint64_t& shown, std::uint32_t& index)
{
  const std::uint64_t period   = absolute_slot / rule.period_slots;
  const std::uint32_t position = static_cast<std::uint32_t>(absolute_slot % rule.period_slots);
  for (std::uint32_t n = 0; n != rule.need; ++n) {
    if (rule.slots[n] == position) {
      // The uplink slots of a carrier, counted through its bursts, and moved by the shift of the
      // phase: the last slot of a window of the study is shown as the last slot of a period.
      const std::uint64_t ordinal = period * rule.need + n + shift_of(rule);
      index                       = static_cast<std::uint32_t>(ordinal % rule.need);
      shown                       = (ordinal / rule.need) * rule.period_slots + rule.slots[index];
      return true;
    }
  }
  shown = absolute_slot;
  index = MAX_SLOTS;
  return false;
}

bool show(const window_rule& rule, obs::record_header& header)
{
  std::uint64_t shown = 0;
  std::uint32_t index = 0;
  if (shift_of(rule) == 0 || !shown_slot(rule, header.absolute_slot, shown, index)) {
    return false;
  }
  unsigned       symbols[sense::SYMBOLS_PER_SLOT];
  const unsigned count = sense::symbols_of(header, symbols);
  if (count == 0 || header.time_unit != obs::TIME_TC ||
      header.t_first_sample != sense::symbol_time_tc(rule.mu, header.absolute_slot, symbols[0]) ||
      header.t_last_sample != sense::symbol_time_tc(rule.mu, header.absolute_slot, symbols[count - 1]) + sense::useful_tc(rule.mu)) {
    return false; // not the times of its own slot: the plan refuses the record as it is
  }
  header.absolute_slot  = shown;
  header.t_first_sample = sense::symbol_time_tc(rule.mu, shown, symbols[0]);
  header.t_last_sample  = sense::symbol_time_tc(rule.mu, shown, symbols[count - 1]) + sense::useful_tc(rule.mu);
  return true;
}

sensor::sensor(chain& plan_, const window_rule& rule_, const loop_options& options_) :
  plan(plan_), window(rule_), options(options_)
{
  if (options.load < 1) {
    options.load = 1;
  }
  if (options.load > MAX_LOAD) {
    options.load = MAX_LOAD;
  }
  // Everything the loop will keep, allocated and touched before the first record.
  kept.assign(options.lines, submission());
  for (held_record* set : {filling, held}) {
    for (std::uint32_t n = 0; n != MAX_SLOTS; ++n) {
      std::memset(&set[n].view, 0, sizeof(set[n].view));
      std::memset(&set[n].header, 0, sizeof(set[n].header));
      set[n].slot  = 0;
      set[n].shown = false;
      set[n].used  = false;
    }
  }
}

std::int64_t sensor::now() const
{
  return options.clock != nullptr ? options.clock(options.clock_owner) : monotonic_ns();
}

bool sensor::count_answers(const sense_answer* answers, std::uint32_t count)
{
  bool complete = false;
  for (std::uint32_t n = 0; n != count; ++n) {
    switch (answers[n].kind) {
      case SENSE_ANSWER_FILLING: ++counts.filling; break;
      case SENSE_ANSWER_GAP: ++counts.gap; break;
      case SENSE_ANSWER_INVALID: ++counts.invalid; break;
      case SENSE_ANSWER_REJECTED: ++counts.rejected; break;
      case SENSE_ANSWER_READY:
        ++counts.ready;
        complete = true;
        break;
      case SENSE_ANSWER_STALE_SKIPPED: ++counts.stale_skipped; break;
      default: break;
    }
  }
  return complete;
}

void sensor::keep(const sense_decision& decision, std::uint32_t repeat)
{
  if (kept_lines == kept.size()) {
    ++counts.lines_not_kept;
    return;
  }
  submission& line = kept[kept_lines++];
  line             = submission();
  line.window      = counts.windows - 1;
  line.repeat      = repeat;
  line.of          = options.load;
  line.epoch       = decision.epoch;
  line.episode     = decision.episode;
  line.records     = window.need;
  for (std::uint32_t n = 0; n != window.need; ++n) {
    if (held[n].used) {
      line.sequence[n]    = held[n].header.sequence;
      line.opportunity[n] = held[n].header.opportunity;
      line.slot[n]        = held[n].slot;
      line.shown[n]       = held[n].header.absolute_slot;
    } else if (n < decision.contributors) {
      // No record of this place was kept beside the plan: the line says what the plan read.
      line.sequence[n]    = decision.contributing[n].sequence;
      line.opportunity[n] = decision.contributing[n].opportunity;
      line.slot[n]        = decision.contributing[n].absolute_slot;
      line.shown[n]       = decision.contributing[n].absolute_slot;
    }
  }
  line.t_ready_ns    = decision.t_ready_ns;
  line.t_publish_ns  = decision.t_publish_ns;
  line.t_notify_ns   = decision.t_notify_ns;
  line.t_submit_ns   = decision.t_submit_ns;
  line.t_ingest_ns   = decision.t_ingest_ns;
  line.t_kernels_ns  = decision.t_kernels_ns;
  line.t_engine_ns   = decision.t_engine_ns;
  line.t_decision_ns = decision.t_decision_ns;
  line.status        = decision.status;
  line.late          = decision.late;
  line.logit         = decision.logit;
  line.present       = decision.present;
  line.valid         = decision.valid;
  line.elements      = decision.elements;
}

void sensor::release(sense::record_source& source)
{
  std::uint64_t       oldest = 0;
  const std::uint32_t count  = plan.held(oldest);
  source.release(count != 0 ? oldest : source.position());
}

sense_status sensor::once(sense_decision& decision)
{
  sense_status status = plan.submit();
  if (status != SENSE_OK) {
    return status;
  }
  ++counts.submissions;
  while (!plan.poll()) {
    relax(); // the completion event is asked for its state: nothing here waits in the runtime
  }
  return plan.collect(decision);
}

sense_status sensor::decide(sense::record_source& source)
{
  sense_decision decision;
  sense_status   status = once(decision);
  if (status != SENSE_OK) {
    return status;
  }
  ++counts.windows;
  keep(decision, 0);
  // The load: the records of the window are offered and submitted again, one submission behind
  // the other. They are held by the carrier until the last one has completed. A window runs
  // once, and the submissions it did not run are counted, where a record of it was rewritten,
  // where this loop does not hold every record of it, and where a record of a later window was
  // offered before it was submitted: the plan takes a record of an earlier slot for a new
  // history and gives up the window that is filling, so the load of one window would cost the
  // next one.
  bool whole = decision.status != SENSE_DECISION_STALE;
  for (std::uint32_t n = 0; n != window.need; ++n) {
    whole = whole && held[n].used && held[n].header.epoch == held[0].header.epoch &&
            held[n].header.episode == held[0].header.episode;
  }
  for (std::uint32_t n = 0; n != MAX_SLOTS; ++n) {
    whole = whole && !filling[n].used;
  }
  for (std::uint32_t repeat = 1; repeat < options.load; ++repeat) {
    if (!whole) {
      counts.repeats_cut += options.load - repeat;
      break;
    }
    sense_answer  answers[2];
    std::uint32_t count = 0;
    for (std::uint32_t n = 0; n != window.need && status == SENSE_OK; ++n) {
      sense_view again = held[n].view;
      if (held[n].shown) {
        again.record = &held[n].header;
      }
      status = plan.offer(again, answers, count);
    }
    if (status != SENSE_OK) {
      return status;
    }
    if (!plan.ready()) {
      counts.repeats_cut += options.load - repeat;
      break;
    }
    status = once(decision);
    if (status != SENSE_OK) {
      return status;
    }
    ++counts.repeats;
    keep(decision, repeat);
  }
  for (std::uint32_t n = 0; n != window.need; ++n) {
    held[n].used = false;
  }
  release(source);
  return SENSE_OK;
}

sense_status sensor::run(sense::record_source& source)
{
  std::int64_t last = now();
  for (;;) {
    sense_view view;
    std::memset(&view, 0, sizeof(view));
    const sense::record_source::result got = source.next(view, options.poll_ns);
    if (got == sense::record_source::result::closed) {
      counts.closed = true;
      break;
    }
    if (got == sense::record_source::result::none) {
      const std::int64_t silent = now() - last;
      if (silent > options.idle_ns) {
        counts.idle = true;
        break;
      }
      std::uint64_t oldest = 0;
      if (options.open_ns > 0 && silent >= options.open_ns && !plan.ready() && plan.held(oldest) != 0) {
        // The last slot of the window that is filling cannot arrive any more: its credits return now.
        sense_answer answer;
        if (plan.close_open(answer) == SENSE_OK) {
          ++counts.closed_open;
        }
        release(source);
      }
      continue;
    }
    if (got == sense::record_source::result::stale) {
      ++counts.stale_reads;
      release(source);
      last = now();
      continue;
    }
    const std::int64_t seen = now();
    last                    = seen;
    view.t_notify_ns        = seen;
    if (counts.read++ == 0) {
      counts.first_record_ns = seen;
    }
    counts.last_record_ns = seen;

    // The record as the plan is shown it. A record of a burst is kept beside the plan, so that
    // the load can offer it again.
    sense_view          offered = view;
    obs::record_header  header  = sense::read_header(view.record);
    std::uint64_t       shown   = 0;
    std::uint32_t       index   = 0;
    if (shown_slot(window, header.absolute_slot, shown, index)) {
      held_record& place = filling[index];
      place.view         = view;
      place.slot         = header.absolute_slot;
      place.header       = header;
      place.shown        = show(window, place.header);
      place.used         = true;
      if (place.shown) {
        ++counts.shown;
        offered.record = &place.header;
      }
    }
    sense_answer  answers[2];
    std::uint32_t count  = 0;
    sense_status  status = plan.offer(offered, answers, count);
    if (status != SENSE_OK) {
      return status;
    }
    if (count_answers(answers, count)) {
      // The window is complete: its records are the ones the plan now holds as ready. A record
      // of a later window that is read before this one is submitted does not take their place.
      for (std::uint32_t n = 0; n != MAX_SLOTS; ++n) {
        held[n]         = filling[n];
        filling[n].used = false;
      }
    }
    if (!plan.ready()) {
      release(source);
      continue;
    }
    if (source.live() && source.pending() > 0) {
      // More records are published already. They are read before anything is submitted: when
      // they complete a newer window, this one is skipped and never queued behind it.
      release(source);
      continue;
    }
    status = decide(source);
    if (status != SENSE_OK) {
      return status;
    }
  }
  if (plan.ready()) {
    const sense_status status = decide(source); // the newest complete window, when the carrier ended
    if (status != SENSE_OK) {
      return status;
    }
  }
  release(source);
  return SENSE_OK;
}

std::string sensor::line_json(std::size_t number) const
{
  const submission& line = kept[number];
  // A line of a window in the phase of the demonstration, first submission, is the decision of
  // that window. Every other line is load.
  const bool   decides = shift_of(window) == 0 && line.repeat == 0;
  const char*  status  = line.status == SENSE_DECISION_OK ? "ok" : line.status == SENSE_DECISION_INVALID ? "invalid" : "stale";
  std::string  out     = "{\"schema\": \"";
  out += SUBMISSION_SCHEMA;
  out += "\"";
  put(out, ", \"line\": %lld", static_cast<long long>(number));
  put(out, ", \"window\": %lld", static_cast<long long>(line.window));
  put(out, ", \"repeat\": %lld", line.repeat);
  put(out, ", \"of\": %lld", line.of);
  out += ", \"label\": \"";
  out += decides ? LABEL_WINDOW : LABEL_LOAD_ONLY;
  out += "\", \"window_phase\": \"";
  out += phase_name(window.ends_at);
  out += "\", \"status\": \"";
  out += status;
  out += "\"";
  put(out, ", \"epoch\": %lld, ", static_cast<long long>(line.epoch));
  put_key(out, "episode", line.episode);
  out += ", \"contributing\": [";
  for (std::uint32_t n = 0; n != line.records; ++n) {
    out += n != 0 ? ", {" : "{";
    put(out, "\"sequence\": %lld, ", static_cast<long long>(line.sequence[n]));
    put_key(out, "opportunity", line.opportunity[n]);
    put(out, ", \"absolute_slot\": %lld", static_cast<long long>(line.slot[n]));
    put(out, ", \"shown_slot\": %lld}", static_cast<long long>(line.shown[n]));
  }
  out += "], \"marks\": {";
  put(out, "\"t_ready_ns\": %lld", static_cast<long long>(line.t_ready_ns));
  put(out, ", \"t_publish_ns\": %lld", static_cast<long long>(line.t_publish_ns));
  put(out, ", \"t_notify_ns\": %lld", static_cast<long long>(line.t_notify_ns));
  put(out, ", \"t_submit_ns\": %lld", static_cast<long long>(line.t_submit_ns));
  put(out, ", \"t_ingest_ns\": %lld", static_cast<long long>(line.t_ingest_ns));
  put(out, ", \"t_kernels_ns\": %lld", static_cast<long long>(line.t_kernels_ns));
  put(out, ", \"t_engine_ns\": %lld", static_cast<long long>(line.t_engine_ns));
  put(out, ", \"t_decision_ns\": %lld}", static_cast<long long>(line.t_decision_ns));
  if (line.status == SENSE_DECISION_OK && std::isfinite(line.logit)) {
    char text[96];
    std::snprintf(text, sizeof(text), ", \"logit\": %.9g, \"present\": %s", static_cast<double>(line.logit),
                  line.present != 0 ? "true" : "false");
    out += text;
  } else {
    out += ", \"logit\": null, \"present\": null";
  }
  put(out, ", \"valid\": %lld", line.valid);
  put(out, ", \"elements\": %lld", line.elements);
  out += line.late != 0 ? ", \"late\": true}" : ", \"late\": false}";
  return out;
}

} // namespace overlap
