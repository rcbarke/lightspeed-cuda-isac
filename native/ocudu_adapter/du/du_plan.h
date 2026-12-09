// Reader of a du-plan/v1 file (Sprint 5.1, selector du_grants).
//
// The plan is written offline by ocudu_cuda_isac.episodes.du_grants. This reader only translates
// it into a session_plan: the rules are in the cores (grant_set, stimulus_store, ledger, session),
// so that a harness that builds a session_plan another way meets the same refusals. Header only.
// It uses the JSON library of the locked OCUDU source. ASCII only.

#pragma once

#include "du_session.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>

namespace isac_du {

namespace plan_detail {

using json = nlohmann::json;

/// Requires an object with exactly the given keys.
inline void keys(const json& object, const std::string& where, std::initializer_list<const char*> required)
{
  if (!object.is_object()) {
    throw input_error(where + " must be an object");
  }
  for (const char* key : required) {
    if (!object.contains(key)) {
      throw input_error(where + " has no field '" + key + "'");
    }
  }
  for (auto item = object.begin(); item != object.end(); ++item) {
    bool known = false;
    for (const char* key : required) {
      known = known || item.key() == key;
    }
    if (!known) {
      throw input_error(where + " has the unknown field '" + item.key() + "'");
    }
  }
}

inline std::string text(const json& object, const char* key, const std::string& where)
{
  const json& value = object.at(key);
  if (!value.is_string() || value.get<std::string>().empty()) {
    throw input_error(where + "." + key + " must be a nonempty string");
  }
  return value.get<std::string>();
}

inline std::size_t count(const json& object, const char* key, const std::string& where, std::size_t limit)
{
  const json& value = object.at(key);
  if (!value.is_number_integer() || value.get<long long>() < 0 ||
      static_cast<unsigned long long>(value.get<long long>()) > limit) {
    throw input_error(where + "." + key + " must be an integer from 0 to " + std::to_string(limit));
  }
  return static_cast<std::size_t>(value.get<long long>());
}

inline file_ref file(const json& object, const char* key, const std::string& where)
{
  const json& value = object.at(key);
  keys(value, where + "." + key, {"path", "sha256"});
  file_ref ref;
  ref.path   = text(value, "path", where + "." + key);
  ref.sha256 = text(value, "sha256", where + "." + key);
  return ref;
}

} // namespace plan_detail

/// Reads a plan file. Throws input_error for a file that cannot be read or parsed, for another
/// schema and for a field that is missing, unknown or out of its range.
inline session_plan read_plan(const std::string& path)
{
  using namespace plan_detail;
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw input_error("cannot read the plan " + path);
  }
  json root;
  try {
    root = json::parse(std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()));
  } catch (const json::exception& error) {
    throw input_error("the plan " + path + " is no JSON document: " + error.what());
  }
  keys(root, "the plan", {"schema", "run_id", "arm", "output_dir", "cell", "limits", "members", "stimuli", "order", "tap"});
  if (text(root, "schema", "the plan") != PLAN_SCHEMA) {
    throw input_error("the plan " + path + " is no " + PLAN_SCHEMA + " file");
  }
  session_plan plan;
  plan.run_id     = text(root, "run_id", "the plan");
  plan.arm        = text(root, "arm", "the plan");
  plan.output_dir = text(root, "output_dir", "the plan");

  const json& cell = root.at("cell");
  keys(cell, "cell", {"cells", "numerology", "rx_ports", "symbols", "subcarriers"});
  plan.cells            = static_cast<unsigned>(count(cell, "cells", "cell", MAX_CELLS));
  plan.book.numerology  = static_cast<unsigned>(count(cell, "numerology", "cell", MAX_NUMEROLOGY));
  plan.grid.rx_ports    = static_cast<unsigned>(count(cell, "rx_ports", "cell", 64));
  plan.grid.symbols     = static_cast<unsigned>(count(cell, "symbols", "cell", 14));
  plan.grid.subcarriers = static_cast<unsigned>(count(cell, "subcarriers", "cell", 275 * 12));

  const json& limits = root.at("limits");
  keys(limits, "limits", {"max_grants", "stop_after_grants", "window_slots", "completion_slots", "keep_blocks"});
  plan.book.max_grants       = count(limits, "max_grants", "limits", 1U << 22);
  plan.stop_after_grants     = count(limits, "stop_after_grants", "limits", 1U << 22);
  plan.book.window_slots     = static_cast<unsigned>(count(limits, "window_slots", "limits", 1U << 16));
  plan.book.completion_slots = static_cast<unsigned>(count(limits, "completion_slots", "limits", 1U << 15));
  plan.book.keep_blocks      = count(limits, "keep_blocks", "limits", 4096);

  const json& members = root.at("members");
  if (!members.is_array()) {
    throw input_error("members must be a list");
  }
  for (const json& entry : members) {
    const std::string where = "a member";
    keys(entry, where,
         {"member_id", "grant_id", "record_sha256", "cell", "rnti", "slot", "bwp_start", "bwp_size", "prb_start",
          "prb_count", "symbol_start", "symbol_count", "mcs_table", "mcs_index", "rv", "layers", "dmrs_type",
          "dmrs_symbol_mask", "dmrs_cdm_groups", "dmrs_scrambling_id", "n_scid", "n_id", "tb"});
    plan_member item;
    item.item.member_id          = text(entry, "member_id", where);
    item.item.grant_id           = text(entry, "grant_id", where);
    item.item.record_sha256      = text(entry, "record_sha256", where);
    item.item.cell               = static_cast<unsigned>(count(entry, "cell", where, MAX_CELLS - 1));
    item.item.rnti               = static_cast<unsigned>(count(entry, "rnti", where, 65535));
    item.item.slot               = static_cast<unsigned>(count(entry, "slot", where, 159));
    item.item.bwp_start          = static_cast<unsigned>(count(entry, "bwp_start", where, 274));
    item.item.bwp_size           = static_cast<unsigned>(count(entry, "bwp_size", where, 275));
    item.item.prb_start          = static_cast<unsigned>(count(entry, "prb_start", where, 274));
    item.item.prb_count          = static_cast<unsigned>(count(entry, "prb_count", where, 275));
    item.item.symbol_start       = static_cast<unsigned>(count(entry, "symbol_start", where, 13));
    item.item.symbol_count       = static_cast<unsigned>(count(entry, "symbol_count", where, 14));
    item.item.table              = mcs_table_of(text(entry, "mcs_table", where));
    item.item.mcs_index          = static_cast<unsigned>(count(entry, "mcs_index", where, 31));
    item.item.rv                 = static_cast<unsigned>(count(entry, "rv", where, 3));
    item.item.layers             = static_cast<unsigned>(count(entry, "layers", where, 4));
    item.item.dmrs_type          = static_cast<unsigned>(count(entry, "dmrs_type", where, 2));
    item.item.dmrs_symbol_mask   = static_cast<std::uint32_t>(count(entry, "dmrs_symbol_mask", where, (1U << 14) - 1));
    item.item.dmrs_cdm_groups    = static_cast<unsigned>(count(entry, "dmrs_cdm_groups", where, 3));
    item.item.dmrs_scrambling_id = static_cast<unsigned>(count(entry, "dmrs_scrambling_id", where, 65535));
    item.item.n_scid             = static_cast<unsigned>(count(entry, "n_scid", where, 1));
    item.item.n_id               = static_cast<unsigned>(count(entry, "n_id", where, 1023));
    item.tb                      = file(entry, "tb", where);
    plan.members.push_back(item);
  }

  const json& stimuli = root.at("stimuli");
  if (!stimuli.is_array()) {
    throw input_error("stimuli must be a list");
  }
  for (const json& entry : stimuli) {
    const std::string where = "a stimulus entry";
    keys(entry, where, {"stimulus_id", "kind", "expect", "grids"});
    plan_stimulus item;
    item.entry.stimulus_id = text(entry, "stimulus_id", where);
    item.entry.kind        = text(entry, "kind", where);
    item.entry.expect      = text(entry, "expect", where);
    const json& grids      = entry.at("grids");
    if (!grids.is_array()) {
      throw input_error(where + ".grids must be a list");
    }
    for (const json& grid : grids) {
      keys(grid, where + ".grids[]", {"path", "sha256"});
      file_ref ref;
      ref.path   = text(grid, "path", where + ".grids[]");
      ref.sha256 = text(grid, "sha256", where + ".grids[]");
      item.grids.push_back(ref);
    }
    plan.stimuli.push_back(item);
  }

  const json& order = root.at("order");
  if (!order.is_array()) {
    throw input_error("order must be a list");
  }
  for (const json& name : order) {
    if (!name.is_string()) {
      throw input_error("order names stimulus entries");
    }
    plan.order.push_back(name.get<std::string>());
  }

  const json& tap = root.at("tap");
  keys(tap, "tap", {"mode", "copy_stream", "timeout_us", "keep"});
  plan.tap.mode        = text(tap, "mode", "tap");
  plan.tap.copy_stream = text(tap, "copy_stream", "tap");
  plan.tap.timeout_us  = static_cast<unsigned>(count(tap, "timeout_us", "tap", 1000000));
  plan.tap.keep        = count(tap, "keep", "tap", 4096);
  return plan;
}

} // namespace isac_du
