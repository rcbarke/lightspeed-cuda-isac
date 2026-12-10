// sense_overlap: the sensor process of the study of GPU sharing (workshop step I-05, selector
// memory_paths; a pass of Sprint 5.5).
//
// It is sense_host with the two factors that force a sensor to overlap a receiver on one device,
// and nothing else of it changed: it is the only consumer of one observation ring, loads one
// frozen artifact, builds one plan of the native core for the cuSense-like branch, warms it up,
// and only then attaches. The plan, its units, its engine and the artifact are those of the
// demonstration, loaded as sense_host loads them. What differs is in overlap_core.h:
//
//     --window-phase NAME   the slot of a burst at which a window ends: the last one, as in the
//                           demonstration, or an earlier one, so that the submission of a window
//                           is followed by the decode of the next slot
//     --sensor-load N       how often the plan is submitted per window
//
//     sense_overlap --socket PATH --artifact DIR --output-dir DIR [options]   a live ring
//     sense_overlap --archive DIR --artifact DIR --output-dir DIR [options]   the records of a
//                                                                             consumer archive
//     sense_overlap --build | --study                                         what this build is
//
// Nothing is allocated, formatted or written while records arrive. After the producer said that
// no record follows, it writes
//
//     submissions.jsonl   one sense-overlap-submission/v1 line per submission of the plan, with
//                         its marks on the host's monotonic clock and its label
//     overlap.json        the sense-overlap-report/v1 of the run: the window, the factors, the
//                         plan, the counts, and what this client saw of the device and of its
//                         own environment
//
// It writes no decisions.jsonl: a reader of a cuSense sensor does not take its output for one.
// A line with the label window is the decision of a window of the demonstration. A line with
// the label load_only is no input of a detection count.
//
// It links overlap_core, sense_core and obs_ring. ASCII only.

#include "core/json.h"
#include "obs/ring.h"
#include "overlap_core.h"
#include "sense_core/sense_core.h"
#include "sources.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
#if defined(SENSE_OVERLAP_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace {

using sense::json::put_double;
using sense::json::put_int;
using sense::json::put_string;

constexpr const char REPORT_SCHEMA[] = "sense-overlap-report/v1";
// What a client of an MPS server may be given through its environment. Each is recorded as this
// process saw it.
const char* const CLIENT_ENVIRONMENT[] = {"CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                                          "CUDA_MPS_CLIENT_PRIORITY", "CUDA_MPS_SM_PARTITION", "CUDA_VISIBLE_DEVICES"};

void usage()
{
  std::puts(
      "Usage: sense_overlap --socket PATH --artifact DIR --output-dir DIR [options]\n"
      "       sense_overlap --archive DIR --artifact DIR --output-dir DIR [options]\n"
      "       sense_overlap --build | --study\n"
      "  --socket PATH           control channel of the producer's ring: the sensor is its consumer\n"
      "  --archive DIR           the records of a consumer archive, in order, instead of a ring\n"
      "  --artifact DIR          directory of a frozen cusense-artifact/v1 artifact\n"
      "  --output-dir DIR        existing, empty directory for the output of the sensor\n"
      "  --window-phase NAME     the slot of a burst at which a window ends: first, second, third, ... (default:\n"
      "                          the last slot of the window of the artifact, as in the demonstration)\n"
      "  --sensor-load N         submissions of the plan per window, 1 to 64 (default 1)\n"
      "  --expect-sha256 HEX     the hash a freeze record names for the artifact\n"
      "  --device NAME           cuda, cuda:N or host: the twin of the kernels on the CPU\n"
      "  --engine NAME           tensorrt, libtorch or host_reference\n"
      "  --engine-dir DIR        the engine directory of the backend: model.plan or model.ts with engine.json\n"
      "  --no-graph              enqueue the engine directly and capture no CUDA graph\n"
      "  --wait MODE             spin (default): poll the published count. wait: sleep on the eventfd\n"
      "  --connect-ms N          how long to try to attach (default 10000)\n"
      "  --idle-ms N             give up when no record arrived for this long (default 30000)\n"
      "  --open-ms N             close a window that is filling as a gap when no record arrived for this\n"
      "                          long, so that its credits return to the producer (default 20, 0: never)\n"
      "  --release POLICY        immediate: the one release of this tool\n"
      "  --budget-us I,K,E,W     budgets of the ingest, the kernels, the engine and the window, 0 for none\n"
      "  --evidence MODE         timed: the one evidence mode of this tool\n"
      "  --lines N               submissions to keep (default 65536)\n"
      "  --windows N             accepted and not used: this tool keeps no tensor of a window\n"
      "  --ready-file PATH       written when the plan is warm, before the sensor attaches\n"
      "  --warm-rounds N         runs of the chain before the first record (default 3)\n"
      "  --cpu N                 run on this CPU");
}

bool write_text(const std::string& path, const std::string& text)
{
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const bool ok = text.empty() || std::fwrite(text.data(), 1, text.size(), file) == text.size();
  return std::fclose(file) == 0 && ok;
}

bool empty_directory(const std::string& path)
{
  DIR* listing = ::opendir(path.c_str());
  if (listing == nullptr) {
    return false;
  }
  bool empty = true;
  while (const dirent* found = ::readdir(listing)) {
    if (std::strcmp(found->d_name, ".") != 0 && std::strcmp(found->d_name, "..") != 0) {
      empty = false;
    }
  }
  ::closedir(listing);
  return empty;
}

std::string read_text(const std::string& path)
{
  std::string all;
  std::FILE*  file = std::fopen(path.c_str(), "rb");
  char        chunk[65536];
  std::size_t got;
  while (file != nullptr && (got = std::fread(chunk, 1, sizeof(chunk), file)) != 0) {
    all.append(chunk, got);
  }
  if (file != nullptr) {
    std::fclose(file);
  }
  return all;
}

void put_member(std::string& out, const char* key, const std::string& value)
{
  out += '"';
  out += key;
  out += "\": ";
  put_string(out, value);
}

void put_member(std::string& out, const char* key, std::int64_t value)
{
  out += '"';
  out += key;
  out += "\": ";
  put_int(out, value);
}

void put_flag(std::string& out, const char* key, bool value)
{
  out += '"';
  out += key;
  out += value ? "\": true" : "\": false";
}

/// What this build is, without a plan and without a device.
std::string study_json()
{
  std::string out = "{\"tool\": \"sense_overlap\", \"schema\": \"";
  out += overlap::SUBMISSION_SCHEMA;
  out += "\", \"report\": \"";
  out += REPORT_SCHEMA;
  out += "\", \"factors\": [\"window_phase\", \"sensor_load\"], \"phases\": [";
  for (std::uint32_t n = 0; n != overlap::MAX_SLOTS; ++n) {
    out += n != 0 ? ", \"" : "\"";
    out += overlap::phase_name(n);
    out += "\"";
  }
  out += "], ";
  put_member(out, "max_load", static_cast<std::int64_t>(overlap::MAX_LOAD));
  out += ", \"labels\": [\"";
  out += overlap::LABEL_WINDOW;
  out += "\", \"";
  out += overlap::LABEL_LOAD_ONLY;
  out += "\"], ";
#if defined(SENSE_OVERLAP_CUDA)
  put_flag(out, "reads_the_device", true);
#else
  put_flag(out, "reads_the_device", false);
#endif
  out += "}";
  return out;
}

/// The plan of the core behind the interface of the loop.
class plan_chain final : public overlap::chain
{
public:
  explicit plan_chain(sense_plan* plan_) : plan(plan_) {}
  sense_status offer(const sense_view& view, sense_answer answers[2], std::uint32_t& count) override
  {
    return sense_plan_offer(plan, &view, answers, &count);
  }
  bool          ready() override { return sense_plan_ready(plan) != 0; }
  std::uint32_t held(std::uint64_t& oldest_sequence) override { return sense_plan_held(plan, &oldest_sequence); }
  sense_status  submit() override { return sense_plan_submit(plan); }
  bool          poll() override { return sense_plan_poll(plan) != 0; }
  sense_status  collect(sense_decision& decision) override { return sense_plan_collect(plan, &decision); }
  sense_status  close_open(sense_answer& answer) override { return sense_plan_close_open(plan, &answer); }

private:
  sense_plan* plan;
};

/// The window that the plan reads, from the specification of the artifact the plan was built from.
overlap::window_rule rule_of(const std::string& artifact_dir, const sense_plan_info& info)
{
  const sense::json::value manifest = sense::json::parse(read_text(artifact_dir + "/model.json"));
  const sense::json::value& spec    = manifest.object_at("input").object_at("spec");
  const sense::json::value& radio   = spec.object_at("radio");
  overlap::window_rule      rule;
  rule.period_slots = static_cast<std::uint32_t>(radio.integer_at("period_slots"));
  rule.mu           = sense::numerology(static_cast<int>(radio.integer_at("scs_khz")));
  for (const sense::json::value& slot : spec.object_at("window").array_at("slots_in_period").items) {
    if (rule.need == overlap::MAX_SLOTS) {
      throw std::runtime_error("the window of the artifact holds more slots than this tool keeps");
    }
    rule.slots[rule.need++] = static_cast<std::uint32_t>(slot.number);
  }
  if (rule.period_slots != info.period_slots || rule.need != info.window_records ||
      radio.integer_at("scs_khz") != static_cast<std::int64_t>(info.scs_khz)) {
    throw std::runtime_error("the specification of the artifact and the plan that was built from it name two windows");
  }
  return rule;
}

} // namespace

int main(int argc, char** argv)
{
  std::string socket_path, archive_dir, artifact_dir, output_dir, expect, device, engine, engine_dir, wait_name = "spin";
  std::string release_name = "immediate", evidence = "timed", ready_file, budget_text, phase_name;
  long        connect_ms = 10000, idle_ms = 30000, lines = 65536, windows = 0, warm_rounds = 3, cpu = -1, open_ms = 20;
  long        load = 1;
  bool        no_graph = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg  = argv[i];
    const bool        more = i + 1 < argc;
    if (arg == "--help") {
      usage();
      return 0;
    } else if (arg == "--build") {
      std::puts(sense_core_build_json());
      return 0;
    } else if (arg == "--study") {
      std::puts(study_json().c_str());
      return 0;
    } else if (arg == "--socket" && more) {
      socket_path = argv[++i];
    } else if (arg == "--archive" && more) {
      archive_dir = argv[++i];
    } else if (arg == "--artifact" && more) {
      artifact_dir = argv[++i];
    } else if (arg == "--output-dir" && more) {
      output_dir = argv[++i];
    } else if (arg == "--window-phase" && more) {
      phase_name = argv[++i];
    } else if (arg == "--sensor-load" && more) {
      load = std::atol(argv[++i]);
    } else if (arg == "--expect-sha256" && more) {
      expect = argv[++i];
    } else if (arg == "--device" && more) {
      device = argv[++i];
    } else if (arg == "--engine" && more) {
      engine = argv[++i];
    } else if (arg == "--engine-dir" && more) {
      engine_dir = argv[++i];
    } else if (arg == "--no-graph") {
      no_graph = true;
    } else if (arg == "--wait" && more) {
      wait_name = argv[++i];
    } else if (arg == "--connect-ms" && more) {
      connect_ms = std::atol(argv[++i]);
    } else if (arg == "--idle-ms" && more) {
      idle_ms = std::atol(argv[++i]);
    } else if (arg == "--open-ms" && more) {
      open_ms = std::atol(argv[++i]);
    } else if (arg == "--release" && more) {
      release_name = argv[++i];
    } else if (arg == "--budget-us" && more) {
      budget_text = argv[++i];
    } else if (arg == "--evidence" && more) {
      evidence = argv[++i];
    } else if (arg == "--lines" && more) {
      lines = std::atol(argv[++i]);
    } else if (arg == "--windows" && more) {
      windows = std::atol(argv[++i]);
    } else if (arg == "--ready-file" && more) {
      ready_file = argv[++i];
    } else if (arg == "--warm-rounds" && more) {
      warm_rounds = std::atol(argv[++i]);
    } else if (arg == "--cpu" && more) {
      cpu = std::atol(argv[++i]);
    } else {
      usage();
      std::fprintf(stderr, "sense_overlap: unknown or incomplete option '%s'\n", arg.c_str());
      return 2;
    }
  }
  long budgets[4] = {0, 0, 0, 0};
  if (!budget_text.empty() &&
      std::sscanf(budget_text.c_str(), "%ld,%ld,%ld,%ld", &budgets[0], &budgets[1], &budgets[2], &budgets[3]) != 4) {
    std::fprintf(stderr, "sense_overlap: --budget-us takes four numbers: ingest,kernels,engine,window\n");
    return 2;
  }
  if (socket_path.empty() == archive_dir.empty() || artifact_dir.empty() || output_dir.empty() ||
      (wait_name != "spin" && wait_name != "wait") || connect_ms < 0 || idle_ms < 1 || lines < 1 || windows < 0 ||
      warm_rounds < 0 || open_ms < 0 || budgets[0] < 0 || budgets[1] < 0 || budgets[2] < 0 || budgets[3] < 0) {
    std::fprintf(stderr, "sense_overlap: one of --socket and --archive is required, with --artifact and --output-dir; "
                         "--wait is spin or wait, and no count is negative\n");
    return 2;
  }
  if (release_name != "immediate" || evidence != "timed") {
    std::fprintf(stderr, "sense_overlap: this tool submits a window when it is complete and keeps no window mean: "
                         "--release is immediate and --evidence is timed. The other release and the audit are those "
                         "of sense_host\n");
    return 2;
  }
  if (load < 1 || load > static_cast<long>(overlap::MAX_LOAD)) {
    std::fprintf(stderr, "sense_overlap: --sensor-load is 1 to %u submissions of the plan per window\n", overlap::MAX_LOAD);
    return 2;
  }
  if (!phase_name.empty() && overlap::phase_of(phase_name) == overlap::MAX_SLOTS) {
    std::fprintf(stderr, "sense_overlap: --window-phase names the slot of a burst at which a window ends: first, "
                         "second, third and so on\n");
    return 2;
  }
  if (!empty_directory(output_dir)) {
    std::fprintf(stderr, "sense_overlap: the output directory %s does not exist or is not empty\n", output_dir.c_str());
    return 2;
  }
  if (cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<unsigned>(cpu), &set);
    if (::sched_setaffinity(0, sizeof(set), &set) != 0) {
      std::fprintf(stderr, "sense_overlap: cannot run on CPU %ld\n", cpu);
      return 2;
    }
  }

  // The plan: the artifact with every hash checked, the workspaces and the engine. Loaded once,
  // with the options sense_host gives a timed run.
  sense_options options;
  std::memset(&options, 0, sizeof(options));
  options.api_version       = SENSE_CORE_API_VERSION;
  options.device            = device.empty() ? nullptr : device.c_str();
  options.engine            = engine.empty() ? nullptr : engine.c_str();
  options.engine_path       = engine_dir.empty() ? nullptr : engine_dir.c_str();
  options.expect_sha256     = expect.empty() ? nullptr : expect.c_str();
  options.keep_mean         = 0;
  options.use_graph         = no_graph ? 0 : 1;
  options.budget_ingest_ns  = budgets[0] * 1000;
  options.budget_kernels_ns = budgets[1] * 1000;
  options.budget_engine_ns  = budgets[2] * 1000;
  options.budget_window_ns  = budgets[3] * 1000;
  sense_plan* plan          = nullptr;
  if (sense_plan_create(artifact_dir.c_str(), &options, &plan) != SENSE_OK) {
    std::fprintf(stderr, "sense_overlap: %s\n", sense_last_error());
    return 2;
  }
  std::int64_t warm_ns = 0;
  if (sense_plan_warm_up(plan, static_cast<std::uint32_t>(warm_rounds), &warm_ns) != SENSE_OK) {
    std::fprintf(stderr, "sense_overlap: the warm-up failed: %s\n", sense_last_error());
    sense_plan_destroy(plan);
    return 1;
  }
  sense_plan_info info;
  sense_plan_info_get(plan, &info);

  int status = 0;
  try {
    overlap::window_rule rule = rule_of(artifact_dir, info);
    rule.ends_at              = phase_name.empty() ? rule.need - 1 : overlap::phase_of(phase_name);
    const std::string refusal = overlap::check(rule);
    if (!refusal.empty()) {
      throw std::invalid_argument("the window of this run is refused: " + refusal);
    }

    // What this client sees of the device, after its context exists: under a limit of the MPS
    // server the count of multiprocessors is the share of this client.
    long        multiprocessors = -1;
    std::string device_reason;
#if defined(SENSE_OVERLAP_CUDA)
    if (std::strncmp(info.device, "cuda", 4) == 0) {
      const char* colon   = std::strchr(info.device, ':');
      const int   ordinal = colon != nullptr ? std::atoi(colon + 1) : 0;
      int         found   = 0;
      const cudaError_t asked = cudaDeviceGetAttribute(&found, cudaDevAttrMultiProcessorCount, ordinal);
      if (asked == cudaSuccess) {
        multiprocessors = found;
      } else {
        device_reason = std::string("the CUDA runtime did not name it: ") + cudaGetErrorString(asked);
      }
    } else {
      device_reason = "the plan runs on the host twin";
    }
#else
    device_reason = "this build holds no CUDA device";
#endif

    overlap::loop_options loop;
    loop.load    = static_cast<std::uint32_t>(load);
    loop.idle_ns = idle_ms * 1000000LL;
    loop.open_ns = open_ms * 1000000LL;
    loop.lines   = static_cast<std::size_t>(lines);
    plan_chain      chain(plan);
    // Everything is allocated and touched before the sensor attaches.
    overlap::sensor sensor(chain, rule, loop);

    if (!ready_file.empty()) {
      std::string ready = "{";
      put_member(ready, "tool", std::string("sense_overlap"));
      ready += ", ";
      put_member(ready, "device", std::string(info.device));
      ready += ", ";
      put_member(ready, "engine_backend", std::string(info.engine_backend));
      ready += ", ";
      put_member(ready, "artifact_sha256", std::string(info.artifact_sha256));
      ready += ", ";
      put_member(ready, "window_phase", std::string(overlap::phase_name(rule.ends_at)));
      ready += ", ";
      put_member(ready, "sensor_load", static_cast<std::int64_t>(load));
      ready += ", ";
      ready += "\"multiprocessors\": ";
      ready += multiprocessors < 0 ? std::string("null") : std::to_string(multiprocessors);
      ready += ", \"warm_up_ms\": ";
      put_double(ready, static_cast<double>(warm_ns) / 1.0e6);
      ready += ", ";
      put_member(ready, "t_ready_ns", obs::monotonic_ns());
      ready += "}\n";
      if (!write_text(ready_file, ready)) {
        throw std::runtime_error("cannot write the ready file " + ready_file);
      }
    }

    std::string  source_json;
    sense_status ran = SENSE_OK;
    if (!archive_dir.empty()) {
      sense::archive_source records(archive_dir);
      ran         = sensor.run(records);
      source_json = "{\"kind\": \"archive\", ";
      put_member(source_json, "directory", archive_dir);
      source_json += ", ";
      put_member(source_json, "records", static_cast<std::int64_t>(records.records()));
      source_json += "}";
    } else {
      obs::consumer_config config;
      config.socket_path   = socket_path;
      config.mode          = wait_name == "wait" ? obs::wait_mode::wait : obs::wait_mode::spin;
      config.connect_limit = std::chrono::milliseconds(connect_ms);
      obs::consumer              reader(config);
      const obs::segment_header& ring = reader.header();
      sense::ring_source         records(reader, nullptr);
      ran = sensor.run(records);
      reader.release(reader.position()); // nothing is held any more
      const obs::consumer_counts counts = reader.counts();
      source_json = "{\"kind\": \"ring\", ";
      put_member(source_json, "socket", socket_path);
      source_json += ", ";
      put_member(source_json, "wait", wait_name);
      source_json += ", ";
      put_member(source_json, "epoch", static_cast<std::int64_t>(reader.epoch()));
      source_json += ", ";
      put_member(source_json, "records", static_cast<std::int64_t>(counts.read));
      source_json += ", ";
      put_member(source_json, "stale", static_cast<std::int64_t>(counts.stale));
      source_json += ", ";
      put_member(source_json, "released", static_cast<std::int64_t>(counts.released));
      source_json += ", ";
      put_member(source_json, "skipped", static_cast<std::int64_t>(counts.skipped));
      source_json += ", ";
      put_member(source_json, "sleeps", static_cast<std::int64_t>(counts.sleeps));
      source_json += ", ";
      put_member(source_json, "slot_count", static_cast<std::int64_t>(ring.slot_count));
      source_json += ", ";
      put_member(source_json, "ended", std::string(sensor.counters().closed ? "closed" : "idle"));
      source_json += "}";
    }
    if (ran != SENSE_OK) {
      throw std::runtime_error(std::string("the plan refused a call: ") + sense_last_error());
    }
    std::uint32_t open_have = 0, open_need = 0;
    sense_plan_finish(plan, &open_have, &open_need);
    const overlap::loop_counters& done = sensor.counters();
    if (done.lines_not_kept != 0) {
      throw std::runtime_error(std::to_string(done.lines_not_kept) + " submissions were not kept: raise --lines");
    }

    // After the last record: the lines and the report.
    std::string   text;
    std::uint64_t by_status[3] = {0, 0, 0}, deciding = 0;
    for (std::size_t number = 0; number != sensor.count(); ++number) {
      const overlap::submission& line = sensor.lines()[number];
      ++by_status[line.status == SENSE_DECISION_OK ? 0 : line.status == SENSE_DECISION_INVALID ? 1 : 2];
      deciding += overlap::shift_of(rule) == 0 && line.repeat == 0 ? 1U : 0U;
      text += sensor.line_json(number);
      text += '\n';
    }
    if (!write_text(output_dir + "/submissions.jsonl", text)) {
      throw std::runtime_error("cannot write submissions.jsonl");
    }
    sense_counters counters;
    sense_plan_counters(plan, &counters);

    std::string report = "{\"schema\": \"";
    report += REPORT_SCHEMA;
    report += "\", \"tool\": \"sense_overlap\", ";
    put_member(report, "window_phase", std::string(overlap::phase_name(rule.ends_at)));
    report += ", ";
    put_member(report, "sensor_load", static_cast<std::int64_t>(load));
    report += ", \"window\": {";
    put_member(report, "period_slots", static_cast<std::int64_t>(rule.period_slots));
    report += ", \"slots\": [";
    for (std::uint32_t n = 0; n != rule.need; ++n) {
      report += n != 0 ? ", " : "";
      put_int(report, rule.slots[n]);
    }
    report += "], ";
    put_member(report, "ends_at", static_cast<std::int64_t>(rule.ends_at));
    report += ", ";
    put_member(report, "shift_uplink_slots", static_cast<std::int64_t>(overlap::shift_of(rule)));
    report += ", ";
    put_member(report, "scs_khz", static_cast<std::int64_t>(info.scs_khz));
    report += "}, \"artifact\": {";
    put_member(report, "directory", artifact_dir);
    report += ", ";
    put_member(report, "sha256", std::string(info.artifact_sha256));
    report += ", ";
    put_member(report, "model_id", std::string(info.model_id));
    report += ", ";
    put_member(report, "spec_sha256", std::string(info.spec_sha256));
    report += ", \"threshold_logit\": ";
    put_double(report, info.threshold_logit);
    report += "}, \"runtime\": {\"entry\": \"native\", ";
    put_member(report, "device", std::string(info.device));
    report += ", ";
    put_member(report, "device_name", std::string(info.device_name));
    report += ", ";
    put_member(report, "engine_backend", std::string(info.engine_backend));
    report += ", ";
    put_member(report, "engine_detail", std::string(info.engine_detail));
    report += ", ";
    put_member(report, "engine_sha256", std::string(info.engine_sha256));
    report += ", ";
    put_flag(report, "engine_graph", info.engine_graph != 0);
    report += ", ";
    put_flag(report, "timing_valid", info.timing_valid != 0);
    report += ", ";
    put_member(report, "core_sources_sha256", std::string(info.core_sources_sha256));
    report += ", ";
    put_member(report, "plan_sha256", std::string(info.plan_sha256));
    report += "}, \"client\": {";
    put_member(report, "pid", static_cast<std::int64_t>(::getpid()));
    report += ", ";
    put_member(report, "cpu", static_cast<std::int64_t>(cpu));
    report += ", \"multiprocessors\": ";
    report += multiprocessors < 0 ? std::string("null") : std::to_string(multiprocessors);
    report += ", \"multiprocessors_reason\": ";
    if (device_reason.empty()) {
      report += "null";
    } else {
      put_string(report, device_reason);
    }
    report += ", \"environment\": {";
    bool first = true;
    for (const char* name : CLIENT_ENVIRONMENT) {
      const char* value = std::getenv(name);
      report += first ? "\"" : ", \"";
      report += name;
      report += "\": ";
      if (value == nullptr) {
        report += "null";
      } else {
        put_string(report, value);
      }
      first = false;
    }
    report += "}}, \"source\": " + source_json + ", \"warm_up_ms\": ";
    put_double(report, static_cast<double>(warm_ns) / 1.0e6);
    report += ", \"counts\": {";
    put_member(report, "records", static_cast<std::int64_t>(done.read));
    report += ", ";
    put_member(report, "stale_reads", static_cast<std::int64_t>(done.stale_reads));
    report += ", ";
    put_member(report, "shown_under_another_slot", static_cast<std::int64_t>(done.shown));
    report += ", ";
    put_member(report, "filling", static_cast<std::int64_t>(done.filling));
    report += ", ";
    put_member(report, "gap", static_cast<std::int64_t>(done.gap));
    report += ", ";
    put_member(report, "invalid", static_cast<std::int64_t>(done.invalid));
    report += ", ";
    put_member(report, "rejected", static_cast<std::int64_t>(done.rejected));
    report += ", ";
    put_member(report, "complete", static_cast<std::int64_t>(done.ready));
    report += ", ";
    put_member(report, "stale_skipped", static_cast<std::int64_t>(done.stale_skipped));
    report += ", ";
    put_member(report, "closed_open", static_cast<std::int64_t>(done.closed_open));
    report += ", ";
    put_member(report, "windows", static_cast<std::int64_t>(done.windows));
    report += ", ";
    put_member(report, "submissions", static_cast<std::int64_t>(done.submissions));
    report += ", ";
    put_member(report, "repeats", static_cast<std::int64_t>(done.repeats));
    report += ", ";
    put_member(report, "repeats_cut", static_cast<std::int64_t>(done.repeats_cut));
    report += ", ";
    put_member(report, "lines", static_cast<std::int64_t>(sensor.count()));
    report += ", ";
    put_member(report, "label_window", static_cast<std::int64_t>(deciding));
    report += ", ";
    put_member(report, "label_load_only", static_cast<std::int64_t>(sensor.count() - deciding));
    report += ", ";
    put_member(report, "ok", static_cast<std::int64_t>(by_status[0]));
    report += ", ";
    put_member(report, "invalid_decisions", static_cast<std::int64_t>(by_status[1]));
    report += ", ";
    put_member(report, "stale", static_cast<std::int64_t>(by_status[2]));
    report += ", \"open_at_end\": {";
    put_member(report, "have", static_cast<std::int64_t>(open_have));
    report += ", ";
    put_member(report, "need", static_cast<std::int64_t>(open_need));
    report += "}}, \"plan_counts\": {";
    put_member(report, "records", static_cast<std::int64_t>(counters.records));
    report += ", ";
    put_member(report, "passed", static_cast<std::int64_t>(counters.passed));
    report += ", ";
    put_member(report, "resets", static_cast<std::int64_t>(counters.resets));
    report += ", ";
    put_member(report, "ready", static_cast<std::int64_t>(counters.ready));
    report += ", ";
    put_member(report, "submissions", static_cast<std::int64_t>(counters.submissions));
    report += ", ";
    put_member(report, "decisions", static_cast<std::int64_t>(counters.decisions));
    report += ", ";
    put_member(report, "scored", static_cast<std::int64_t>(counters.scored));
    report += ", ";
    put_member(report, "late", static_cast<std::int64_t>(counters.late));
    report += ", ";
    put_member(report, "device_calls", static_cast<std::int64_t>(counters.device_calls));
    report += ", ";
    put_member(report, "device_calls_in_an_open_window", static_cast<std::int64_t>(counters.device_calls_open));
    report += ", ";
    put_member(report, "device_allocations", static_cast<std::int64_t>(counters.device_allocations));
    report += "}, \"budget_us\": {";
    put_member(report, "ingest", static_cast<std::int64_t>(budgets[0]));
    report += ", ";
    put_member(report, "kernels", static_cast<std::int64_t>(budgets[1]));
    report += ", ";
    put_member(report, "engine", static_cast<std::int64_t>(budgets[2]));
    report += ", ";
    put_member(report, "window", static_cast<std::int64_t>(budgets[3]));
    report += "}, \"files\": {\"submissions.jsonl\": ";
    put_int(report, static_cast<std::int64_t>(sensor.count()));
    report += "}}\n";
    if (!write_text(output_dir + "/overlap.json", report)) {
      throw std::runtime_error("cannot write overlap.json");
    }
    std::printf("sense_overlap: %llu submissions of %llu windows on %s with the %s backend, window phase %s, load %ld: "
                "%llu with the label window and %llu load_only; %llu gaps, %llu invalid, %llu rejected, %llu skipped\n",
                static_cast<unsigned long long>(done.submissions), static_cast<unsigned long long>(done.windows),
                info.device, info.engine_backend, overlap::phase_name(rule.ends_at), load,
                static_cast<unsigned long long>(deciding), static_cast<unsigned long long>(sensor.count() - deciding),
                static_cast<unsigned long long>(done.gap), static_cast<unsigned long long>(done.invalid),
                static_cast<unsigned long long>(done.rejected), static_cast<unsigned long long>(done.stale_skipped));
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "sense_overlap: %s\n", error.what());
    status = 2;
  } catch (const obs::ring_error& error) {
    std::fprintf(stderr, "sense_overlap: %s\n", error.what());
    status = 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "sense_overlap: %s\n", error.what());
    status = 1;
  }
  sense_plan_destroy(plan);
  return status;
}
