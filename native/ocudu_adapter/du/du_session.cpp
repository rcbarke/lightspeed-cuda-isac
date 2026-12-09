// One run of a DU with its grants bound (Sprint 5.1, selector du_grants). See du_session.h.
// ASCII only.

#include "du_session.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace isac_du {

namespace {

std::vector<std::uint8_t> read_bound(const file_ref& file, const std::string& what)
{
  if (file.path.empty() || file.sha256.empty()) {
    throw input_error(what + " is not bound: the plan names no file or no hash for it");
  }
  std::ifstream stream(file.path, std::ios::binary | std::ios::ate);
  if (!stream) {
    throw input_error("cannot read " + what + ": " + file.path);
  }
  const std::streamoff      bytes = stream.tellg();
  std::vector<std::uint8_t> data(bytes > 0 ? static_cast<std::size_t>(bytes) : 0);
  stream.seekg(0);
  if (!data.empty()) {
    stream.read(reinterpret_cast<char*>(data.data()), bytes);
  }
  if (!stream) {
    throw input_error("cannot read " + what + ": " + file.path);
  }
  const std::string found = isac_replay::sha256_hex(data.data(), data.size());
  if (found != file.sha256) {
    throw input_error(what + " at " + file.path + " has the hash " + found + ", and the plan binds " + file.sha256);
  }
  return data;
}

bool exists(const std::string& path)
{
  struct stat info;
  return ::stat(path.c_str(), &info) == 0;
}

bool is_directory(const std::string& path)
{
  struct stat info;
  return ::stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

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

} // namespace

session::session(const session_plan& plan_) : described(plan_)
{
  if (described.run_id.empty() || described.output_dir.empty()) {
    throw input_error("a plan names its run and its output directory");
  }
  if (described.cells == 0 || described.cells > MAX_CELLS) {
    throw input_error("a plan serves 1 to " + std::to_string(MAX_CELLS) + " cells");
  }
  if (described.members.empty()) {
    throw input_error("the plan declares no grant: the set of grants the scheduler may issue is empty");
  }
  if (described.stimuli.empty()) {
    throw input_error("the plan names no stimulus entry");
  }
  if (described.tap.mode != TAP_NONE && described.tap.mode != TAP_O3) {
    throw input_error("a tap is 'none' or 'o3', not '" + described.tap.mode + "'");
  }
  if (described.stop_after_grants > described.book.max_grants) {
    throw input_error("the run closes after " + std::to_string(described.stop_after_grants) + " grants, and the ledger "
                      "reserves " + std::to_string(described.book.max_grants));
  }
  for (const plan_member& entry : described.members) {
    member item = entry.item;
    item.tb     = read_bound(entry.tb, "the transport block of the member " + item.member_id);
    item.tb_sha256 = entry.tb.sha256;
    if (item.cell >= described.cells) {
      throw input_error("the member " + item.member_id + " is of a cell the plan does not serve");
    }
    set.add(std::move(item));
  }
  set.verify();
  grids.reset(new isac_ingress::stimulus_store(described.grid, set.size()));
  for (const plan_stimulus& entry : described.stimuli) {
    if (entry.grids.size() != set.size()) {
      throw input_error("the stimulus entry " + entry.entry.stimulus_id + " names " + std::to_string(entry.grids.size()) +
                        " grids for " + std::to_string(set.size()) + " members");
    }
    const int index = grids->add(entry.entry);
    for (std::size_t item = 0; item != entry.grids.size(); ++item) {
      if (entry.grids[item].path.empty() || entry.grids[item].sha256.empty()) {
        throw input_error("a grid of the stimulus entry " + entry.entry.stimulus_id + " is not bound");
      }
      grids->load(index, static_cast<int>(item), entry.grids[item].path, entry.grids[item].sha256);
    }
  }
  grids->verify();
  // The largest block of the set bounds a kept block.
  std::size_t largest = 0;
  for (std::size_t item = 0; item != set.size(); ++item) {
    largest = set.at(item).tb.size() > largest ? set.at(item).tb.size() : largest;
  }
  ledger_config config = described.book;
  if (config.keep_blocks != 0 && config.keep_bytes < largest) {
    config.keep_bytes = largest;
  }
  described.book = config;
  account.reset(new ledger(config, set, grids->order_of(described.order)));
  for (unsigned cell = 0; cell != described.cells; ++cell) {
    feeds.emplace_back(new isac_ingress::slot_feed(*account, *grids, generations, cell));
  }
  tapping.mode        = described.tap.mode;
  tapping.copy_stream = described.tap.mode == TAP_NONE ? "" : described.tap.copy_stream;
}

void session::on_uplink_result(const slot_id& slot, const descriptor* grants, std::size_t count,
                               std::int64_t t_ns) noexcept
{
  account->on_result(slot, count);
  for (std::size_t item = 0; item != count; ++item) {
    account->offer(grants[item], t_ns);
  }
  if (described.stop_after_grants != 0 && !stopped.load(std::memory_order_relaxed) &&
      account->lines().size() >= described.stop_after_grants) {
    if (!stopped.exchange(true, std::memory_order_acq_rel)) {
      account->close();
      if (stop) {
        stop();
      }
    }
  }
}

std::atomic<std::uint64_t>& session::seam(const std::string& name, const std::string& symbol)
{
  for (const std::unique_ptr<seam_state>& item : seams) {
    if (item->report.name == name) {
      return item->calls;
    }
  }
  seams.emplace_back(new seam_state());
  seams.back()->report.name   = name;
  seams.back()->report.symbol = symbol;
  return seams.back()->calls;
}

void session::installed(const std::string& name)
{
  for (const std::unique_ptr<seam_state>& item : seams) {
    if (item->report.name == name) {
      item->report.installed = true;
      return;
    }
  }
  throw state_error("the session has no seam named " + name);
}

void session::write(std::int64_t t_ns)
{
  if (written) {
    throw state_error("the records of the run " + described.run_id + " were written already");
  }
  const std::string& directory = described.output_dir;
  if (!is_directory(directory)) {
    throw input_error("the output directory " + directory + " does not exist");
  }
  for (const char* name : {GRANTS_FILE, RADIO_FILE, REPORT_FILE, DECODED_DIR}) {
    if (exists(directory + "/" + name)) {
      throw input_error(directory + " holds a result already (" + name + "). A run is never overwritten.");
    }
  }
  account->finish(t_ns);
  {
    std::ofstream grants(directory + "/" + GRANTS_FILE, std::ios::binary);
    std::ofstream radio(directory + "/" + RADIO_FILE, std::ios::binary);
    account->write_grants(grants, described.run_id);
    account->write_radio(radio, described.run_id);
    if (!grants.good() || !radio.good()) {
      throw input_error("cannot write the records of the run into " + directory);
    }
  }
  // The decoded blocks that were kept, each under the position its radio line names.
  std::size_t kept = 0;
  for (const line& item : account->lines()) {
    const std::uint8_t* block = account->kept_block(item);
    if (block == nullptr) {
      continue;
    }
    if (kept == 0 && ::mkdir((directory + "/" + DECODED_DIR).c_str(), 0777) != 0) {
      throw input_error("cannot create " + directory + "/" + DECODED_DIR);
    }
    char name[32];
    std::snprintf(name, sizeof(name), "/%04ld.bin", item.kept);
    std::ofstream file(directory + "/" + DECODED_DIR + name, std::ios::binary);
    file.write(reinterpret_cast<const char*>(block), static_cast<std::streamsize>(item.bytes));
    if (!file.good()) {
      throw input_error("cannot write a decoded block into " + directory);
    }
    ++kept;
  }
  const counters tally = account->counts();
  std::size_t    outcomes[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (const line& item : account->lines()) {
    ++outcomes[static_cast<std::size_t>(item.result)];
  }
  std::ostringstream out;
  out << "{\n  \"schema\": \"" << REPORT_SCHEMA << "\",\n  \"run_id\": ";
  quoted(out, described.run_id);
  out << ",\n  \"arm\": ";
  quoted(out, described.arm);
  out << ",\n  \"plan_schema\": \"" << PLAN_SCHEMA << "\",\n  \"numerology\": " << described.book.numerology
      << ",\n  \"cells\": " << described.cells << ",\n  \"carrier\": {\"rx_ports\": " << described.grid.rx_ports
      << ", \"symbols\": " << described.grid.symbols << ", \"subcarriers\": " << described.grid.subcarriers
      << "},\n  \"limits\": {\"max_grants\": " << described.book.max_grants << ", \"stop_after_grants\": "
      << described.stop_after_grants << ", \"window_slots\": " << described.book.window_slots
      << ", \"completion_slots\": " << described.book.completion_slots << ", \"keep_blocks\": "
      << described.book.keep_blocks << "},\n  \"closed\": " << (stopped.load() ? "true" : "false")
      << ",\n  \"scheduler\": {\"results\": " << tally.results << ", \"empty_results\": " << tally.empty_results
      << ", \"offered\": " << tally.offered << ", \"after_close\": " << tally.after_close << ", \"duplicate_offers\": "
      << tally.duplicate_offers << ", \"overflow\": " << tally.overflow << ", \"sfn_wraps\": " << tally.sfn_wraps
      << ", \"epochs\": " << tally.epochs << "},\n  \"ledger\": {\"lines\": " << account->lines().size()
      << ", \"admitted\": " << tally.admitted << ", \"delivered\": " << tally.delivered << ", \"dispatched\": "
      << tally.dispatched << ", \"completions\": " << tally.completions << ", \"stale_completions\": "
      << tally.stale_completions << ", \"unknown_completions\": " << tally.unknown_completions
      << ", \"duplicate_completions\": " << tally.duplicate_completions << ", \"stale_reads\": " << tally.stale_reads
      << ", \"slot_overruns\": " << tally.slot_overruns << ", \"kept_blocks\": " << kept << "},\n  \"outcomes\": {";
  static const outcome ORDER[] = {outcome::decoded, outcome::payload_mismatch, outcome::crc_fail, outcome::discarded,
                                  outcome::no_stimulus, outcome::late, outcome::canceled, outcome::missing,
                                  outcome::pending};
  for (std::size_t item = 0; item != 9; ++item) {
    out << (item == 0 ? "" : ", ") << '"' << to_string(ORDER[item]) << "\": " << outcomes[static_cast<std::size_t>(ORDER[item])];
  }
  out << "},\n  \"ingress\": {\"adapter\": \"" << isac_ingress::ADAPTER_UPPER_PHY_GRID << "\", \"seam\": \""
      << isac_ingress::SEAM_RU_UPLINK_SYMBOLS << "\", \"generations\": " << generations.load() << ", \"sectors\": [";
  for (std::size_t cell = 0; cell != feeds.size(); ++cell) {
    const isac_ingress::feed_counts& fed = feeds[cell]->counts();
    out << (cell == 0 ? "" : ", ") << "{\"cell\": " << cell << ", \"slots\": " << fed.slots << ", \"stimulated\": "
        << fed.stimulated << ", \"zero_slots\": " << fed.zero_slots << ", \"grids\": " << fed.grids
        << ", \"dispatched\": " << fed.dispatched << ", \"symbols\": " << fed.symbols << ", \"repeated\": "
        << fed.repeated << ", \"invalid\": " << fed.invalid << "}";
  }
  out << "]},\n  \"members\": [";
  for (std::size_t item = 0; item != set.size(); ++item) {
    const member& bound = set.at(item);
    out << (item == 0 ? "\n    " : ",\n    ") << "{\"member_id\": ";
    quoted(out, bound.member_id);
    out << ", \"grant_id\": ";
    quoted(out, bound.grant_id);
    out << ", \"record_sha256\": ";
    quoted(out, bound.record_sha256);
    out << ", \"tb_sha256\": ";
    quoted(out, bound.tb_sha256);
    out << ", \"tb_bytes\": " << bound.tb.size() << ", \"slot\": " << bound.slot << ", \"prb_start\": " << bound.prb_start
        << ", \"prb_count\": " << bound.prb_count << "}";
  }
  out << "\n  ],\n  \"stimuli\": [";
  for (std::size_t entry = 0; entry != grids->entries(); ++entry) {
    const isac_ingress::stimulus_entry& bound = grids->entry(static_cast<int>(entry));
    out << (entry == 0 ? "\n    " : ",\n    ") << "{\"stimulus_id\": ";
    quoted(out, bound.stimulus_id);
    out << ", \"kind\": ";
    quoted(out, bound.kind);
    out << ", \"expect\": ";
    quoted(out, bound.expect);
    out << ", \"grids\": [";
    for (std::size_t item = 0; item != set.size(); ++item) {
      out << (item == 0 ? "" : ", ");
      quoted(out, grids->grid_sha256(static_cast<int>(entry), static_cast<int>(item)));
    }
    out << "]}";
  }
  out << "\n  ],\n  \"order\": [";
  for (std::size_t item = 0; item != described.order.size(); ++item) {
    out << (item == 0 ? "" : ", ");
    quoted(out, described.order[item]);
  }
  out << "],\n  \"seams\": [";
  for (std::size_t item = 0; item != seams.size(); ++item) {
    out << (item == 0 ? "\n    " : ",\n    ") << "{\"name\": ";
    quoted(out, seams[item]->report.name);
    out << ", \"symbol\": ";
    quoted(out, seams[item]->report.symbol);
    out << ", \"installed\": " << (seams[item]->report.installed ? "true" : "false") << ", \"calls\": "
        << seams[item]->calls.load() << "}";
  }
  out << "\n  ],\n  \"scheduler_symbols\": [";
  for (std::size_t item = 0; item != upstream.size(); ++item) {
    out << (item == 0 ? "\n    " : ",\n    ") << "{\"symbol\": ";
    quoted(out, upstream[item].first);
    out << ", \"file\": ";
    quoted(out, upstream[item].second);
    out << "}";
  }
  out << "\n  ],\n  \"tap\": {\"mode\": ";
  quoted(out, tapping.mode);
  out << ", \"copy_stream\": ";
  quoted(out, tapping.copy_stream);
  out << ", \"expected\": " << tapping.expected << ", \"captured\": " << tapping.captured << ", \"absent\": "
      << tapping.absent << ", \"refused\": " << tapping.refused << ", \"failed\": " << tapping.failed << ", \"skipped\": "
      << tapping.skipped << ", \"unexpected\": " << tapping.unexpected << ", \"kept\": " << tapping.kept << ", \"note\": ";
  quoted(out, tapping.note);
  out << "}\n}\n";
  std::ofstream report(directory + "/" + REPORT_FILE, std::ios::binary);
  report << out.str();
  if (!report.good()) {
    throw input_error("cannot write " + std::string(REPORT_FILE) + " into " + directory);
  }
  written = true;
}

} // namespace isac_du
