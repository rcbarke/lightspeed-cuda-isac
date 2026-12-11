// SRS as a sensing source, staged on the estimator of the pin (workshop step I-07, selector channel_sources).
//
//   srs_stage --fixture --config FILE --output-dir DIR [--cuda]
//       Writes the transmit grid of one SRS occasion with the sequence generator of the pinned
//       source and the mapping that get_srs_information of the pin derives, and proves it on the
//       unity channel with the estimator of the pin: on the host, and with --cuda on the device.
//   srs_stage --plan FILE --output-dir DIR
//       Reads a srs-stage-plan/v1 file. It names a grid-apply-plan/v1 file, the channel
//       application of Sprint 2.3, whose one grant is the SRS occasion. For every opportunity the
//       tool forms Y = g (H X + W) in a pinned resource grid with the core of replay/, reads the
//       grid of the SRS symbols back, computes the least squares on the comb and hands the same
//       grid to the SRS estimator of the pin, once for each backend the plan names.
//   srs_stage --self-test
//       The unit vectors of the card on the host path, at the default entry of both cells. It
//       starts no work on a device.
//   srs_stage --backends
//       Says whether the CUDA SRS estimator of the linked build can be created.
//
// An occasion yields three things, which the files of DIR hold in the order of the plan:
//   o1_symbol.c64     the stored grid of the SRS symbols on every receive port, the stage O1:
//                     complex64 [opportunity, rx_port, srs_symbol, subcarrier], read back through
//                     the reader of the grid, which is the route of the estimator
//   o2_comb.c64       the least squares on the comb, the stage O2: complex64
//                     [opportunity, rx_port, srs_symbol, pilot], with o2_valid.u8 beside it
//   estimates.jsonl   what the estimator of the pin returns, the executed evidence of the
//                     source: one wideband coefficient for each receive port, an EPRE, an RSRP, a
//                     noise variance and a time alignment, for each backend
// The estimator returns no estimate per subcarrier: its least squares on the comb does not leave
// it. A delay profile is therefore read from O1 or O2 and never from the executed evidence.
//
// Which backend executed is not read from a private header of the pin. The backend cuda is the
// estimator that the factory of the pin creates with the acceleration mode "enabled": the forced
// device path, which hands no estimate to the host. Where the device does not produce an
// estimate that path returns an empty result, without an EPRE, and the tool counts it as
// dropped. The backend host is the factory with the mode "disabled". The variables
// OCUDU_SRS_ACCELERATION* change both, so the tool refuses to run with one of them set.
//
// The arithmetic of the channel application is in replay_core, that of the least squares and
// every rule of an SRS resource in srs_core. This file adds the plan, the pinned grid, the
// pinned generator and the pinned estimator. Built out of the OCUDU tree against the accepted
// build. ASCII only.

#include "../replay/pinned_grid.h"
#include "../replay/replay_plan.h"
#include "srs_core.h"
#include "nlohmann/json.hpp"
#include "ocudu/ocudulog/ocudulog.h"
#include "ocudu/phy/antenna_ports.h"
#include "ocudu/phy/generic_functions/generic_functions_factories.h"
#include "ocudu/phy/support/support_factories.h"
#include "ocudu/phy/support/time_alignment_estimator/time_alignment_estimator_factories.h"
#include "ocudu/phy/upper/sequence_generators/sequence_generator_factories.h"
#include "ocudu/phy/upper/signal_processors/srs/srs_estimator.h"
#include "ocudu/phy/upper/signal_processors/srs/srs_estimator_configuration.h"
#include "ocudu/phy/upper/signal_processors/srs/srs_estimator_factory.h"
#include "ocudu/phy/upper/signal_processors/srs/srs_estimator_result.h"
#include "ocudu/ran/cyclic_prefix.h"
#include "ocudu/ran/resource_block.h"
#include "ocudu/ran/slot_point.h"
#include "ocudu/ran/srs/srs_information.h"
#include "ocudu/ran/srs/srs_resource_configuration.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

extern char** environ;

using namespace isac_srs;
using isac_replay::grid_shape;
using isac_replay::pinned_grid;
using isac_replay::run_spec;
using isac_replay::session;
using isac_replay::sha256_hex;
using json = nlohmann::json;

namespace {

constexpr const char* PLAN_SCHEMA     = "srs-stage-plan/v1";
constexpr const char* NATIVE_SCHEMA   = "srs-stage-native/v1";
constexpr const char* FIXTURE_CONFIG  = "srs-fixture-config/v1";
constexpr const char* FIXTURE_SCHEMA  = "srs-fixture-native/v1";
constexpr const char* SOURCE_SCHEMA   = "sensing-source/v1";
constexpr const char* REPORT_FILE     = "native.json";
constexpr const char* X_FILE          = "x_native.c64";
constexpr const char* SEQUENCE_FILE   = "sequence.c64";
constexpr const char* O1_FILE         = "o1_symbol.c64";
constexpr const char* O2_FILE         = "o2_comb.c64";
constexpr const char* VALID_FILE      = "o2_valid.u8";
constexpr const char* ESTIMATES_FILE  = "estimates.jsonl";
constexpr const char* ENV_PREFIX      = "OCUDU_SRS_ACCELERATION";
constexpr double      UNITY_TOLERANCE = 1e-3;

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

std::string read_file(const std::string& path, const char* what)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw input_error(std::string("cannot read ") + what + " " + path);
  }
  return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

json parse(const std::string& raw, const char* what)
{
  try {
    return json::parse(raw);
  } catch (const json::exception& error) {
    throw input_error(std::string(what) + " is not valid JSON: " + error.what());
  }
}

unsigned count_of(const json& object, const char* key, const std::string& where, unsigned limit)
{
  if (!object.is_object() || !object.contains(key) || !object.at(key).is_number_integer() ||
      object.at(key).get<long long>() < 0 || object.at(key).get<long long>() > static_cast<long long>(limit)) {
    throw input_error(where + "." + key + " must be an integer from 0 to " + std::to_string(limit));
  }
  return static_cast<unsigned>(object.at(key).get<long long>());
}

std::string text_of(const json& object, const char* key, const std::string& where)
{
  if (!object.is_object() || !object.contains(key) || !object.at(key).is_string() ||
      object.at(key).get<std::string>().empty()) {
    throw input_error(where + "." + key + " must be a nonempty string");
  }
  return object.at(key).get<std::string>();
}

/// A file that only appends, with the hash of what was written.
class output_file
{
public:
  explicit output_file(const std::string& path_) : path(path_), stream(path_, std::ios::binary)
  {
    if (!stream) {
      throw std::runtime_error("cannot write " + path);
    }
  }

  void write(const void* data, std::size_t size)
  {
    stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!stream) {
      throw std::runtime_error("cannot write " + path);
    }
    hash.update(data, size);
    bytes += size;
  }

  json close()
  {
    stream.close();
    if (!stream) {
      throw std::runtime_error("cannot write " + path);
    }
    return {{"sha256", hash.hex()}, {"bytes", bytes}};
  }

private:
  std::string         path;
  std::ofstream       stream;
  isac_replay::sha256 hash;
  std::size_t         bytes = 0;
};

// ---------------------------------------------------------------------------------------------- the resource

/// Reads the configuration of an SRS resource: the fields of the default entry of a cell profile.
resource read_resource(const json& made, unsigned& period_slots, unsigned& period_offset)
{
  const std::string where = "configuration";
  if (!made.is_object()) {
    throw input_error("configuration must be an object");
  }
  resource item;
  item.antenna_ports = count_of(made, "nof_antenna_ports", where, 4);
  item.symbols       = count_of(made, "nof_symbols", where, 4);
  item.start_symbol  = count_of(made, "start_symbol", where, 13);
  item.c_srs         = count_of(made, "configuration_index", where, 63);
  item.sequence_id   = count_of(made, "sequence_id", where, 1023);
  item.b_srs         = count_of(made, "bandwidth_index", where, 3);
  item.comb_size     = count_of(made, "comb_size", where, 4);
  item.comb_offset   = count_of(made, "comb_offset", where, 3);
  item.cyclic_shift  = count_of(made, "cyclic_shift", where, 11);
  item.freq_position = count_of(made, "freq_position", where, 67);
  item.freq_shift    = count_of(made, "freq_shift", where, 268);
  item.b_hop         = count_of(made, "freq_hopping", where, 3);
  item.hopping       = text_of(made, "hopping", where);
  if (!made.contains("periodicity") || !made.at("periodicity").is_object()) {
    throw input_error("configuration.periodicity must hold slots and offset");
  }
  period_slots  = count_of(made.at("periodicity"), "slots", "configuration.periodicity", 2560);
  period_offset = count_of(made.at("periodicity"), "offset", "configuration.periodicity", 2559);
  if (period_slots == 0 || period_offset >= period_slots) {
    throw input_error("the offset of the periodicity lies inside its period");
  }
  check(item);
  return item;
}

unsigned numerology_of(unsigned scs_khz)
{
  switch (scs_khz) {
    case 15:
      return 0;
    case 30:
      return 1;
    case 60:
      return 2;
    case 120:
      return 3;
    default:
      throw input_error("the subcarrier spacing must be 15, 30, 60 or 120 kHz");
  }
}

/// The resource as the pin holds it. The entries that hop are refused by the core before this is called.
ocudu::srs_resource_configuration to_pin(const resource& item, unsigned period_slots, unsigned period_offset)
{
  ocudu::srs_resource_configuration made;
  made.nof_antenna_ports   = static_cast<ocudu::srs_resource_configuration::one_two_four_enum>(item.antenna_ports);
  made.nof_symbols         = static_cast<ocudu::srs_nof_symbols>(item.symbols);
  made.start_symbol        = item.start_symbol;
  made.configuration_index = item.c_srs;
  made.sequence_id         = item.sequence_id;
  made.bandwidth_index     = item.b_srs;
  made.comb_size           = item.comb_size == 4 ? ocudu::tx_comb_size::n4 : ocudu::tx_comb_size::n2;
  made.comb_offset         = item.comb_offset;
  made.cyclic_shift        = item.cyclic_shift;
  made.freq_position       = item.freq_position;
  made.freq_shift          = item.freq_shift;
  made.freq_hopping        = item.b_hop;
  made.hopping             = ocudu::srs_group_or_sequence_hopping::neither;
  made.periodicity         = ocudu::srs_resource_configuration::periodicity_and_offset{
      static_cast<uint16_t>(period_slots), static_cast<uint16_t>(period_offset)};
  return made;
}

/// What the pin derives of the resource, checked against the second implementation of the core.
information pinned_information(const resource& item, const ocudu::srs_resource_configuration& pinned)
{
  const information           expected = derive(item, 0);
  const ocudu::srs_information found   = ocudu::get_srs_information(pinned, 0);
  if (found.sequence_length != expected.sequence_length || found.sequence_group != expected.sequence_group ||
      found.sequence_number != expected.sequence_number || found.n_cs != expected.n_cs ||
      found.n_cs_max != expected.n_cs_max || found.mapping_initial_subcarrier != expected.initial_subcarrier ||
      found.comb_size != expected.comb_size) {
    throw std::runtime_error(
        "get_srs_information of the pin differs from the core: the pin gives a length of " +
        std::to_string(found.sequence_length) + ", group " + std::to_string(found.sequence_group) +
        ", cyclic shift " + std::to_string(found.n_cs) + " of " + std::to_string(found.n_cs_max) + ", first subcarrier " +
        std::to_string(found.mapping_initial_subcarrier) + " and comb " + std::to_string(found.comb_size) +
        ", the core a length of " + std::to_string(expected.sequence_length) + ", group " +
        std::to_string(expected.sequence_group) + ", cyclic shift " + std::to_string(expected.n_cs) + " of " +
        std::to_string(expected.n_cs_max) + ", first subcarrier " + std::to_string(expected.initial_subcarrier) +
        " and comb " + std::to_string(expected.comb_size));
  }
  return expected;
}

json information_json(const information& info)
{
  return {{"sequence_length", info.sequence_length},
          {"sequence_group", info.sequence_group},
          {"sequence_number", info.sequence_number},
          {"n_cs", info.n_cs},
          {"n_cs_max", info.n_cs_max},
          {"mapping_initial_subcarrier", info.initial_subcarrier},
          {"comb_size", info.comb_size},
          {"sounding_blocks", info.sounding_blocks},
          {"zadoff_chu_length", info.zadoff_chu_length},
          {"source", "get_srs_information of the pinned source, equal to the core field for field"}};
}

/// The sequence of the resource, written by the generator of the pinned source.
std::vector<cf32> pinned_sequence(const information& info)
{
  std::shared_ptr<ocudu::low_papr_sequence_generator_factory> factory =
      ocudu::create_low_papr_sequence_generator_sw_factory();
  if (!factory) {
    throw std::runtime_error("the low-PAPR sequence generator factory of the pin is not available");
  }
  std::unique_ptr<ocudu::low_papr_sequence_generator> generator = factory->create();
  if (!generator) {
    throw std::runtime_error("the pin created no low-PAPR sequence generator");
  }
  std::vector<cf32> made(info.sequence_length);
  generator->generate(ocudu::span<ocudu::cf_t>(made.data(), made.size()), info.sequence_group, info.sequence_number,
                      info.n_cs, info.n_cs_max);
  return made;
}

// ---------------------------------------------------------------------------------------------- the estimator

void refuse_acceleration_variables()
{
  for (char** item = environ; item != nullptr && *item != nullptr; ++item) {
    if (std::strncmp(*item, ENV_PREFIX, std::strlen(ENV_PREFIX)) == 0) {
      throw input_error(std::string("the environment holds ") + *item +
                        ": a variable OCUDU_SRS_ACCELERATION* changes which path of the estimator executes, and a "
                        "backend of this tool is named by the mode its factory was created with. Unset it.");
    }
  }
}

/// The acceleration mode of the pin's factory that a backend of this tool stands for.
const char* mode_of(const std::string& backend)
{
  if (backend == "cuda") {
    return "enabled";
  }
  if (backend == "host") {
    return "disabled";
  }
  throw input_error("a backend is cuda or host, not '" + backend + "'");
}

std::unique_ptr<ocudu::srs_estimator> make_estimator(const std::string& backend)
{
  const std::string mode = mode_of(backend);
  if (backend == "cuda" && !ocudu::is_srs_estimator_acceleration_available()) {
    throw std::runtime_error("the backend cuda was asked for, and the CUDA SRS estimator of the linked build is not "
                             "available: is_srs_estimator_acceleration_available of the pin says so");
  }
  std::shared_ptr<ocudu::low_papr_sequence_generator_factory> sequences =
      ocudu::create_low_papr_sequence_generator_sw_factory();
  std::shared_ptr<ocudu::dft_processor_factory>             dft = ocudu::create_dft_processor_factory();
  std::shared_ptr<ocudu::time_alignment_estimator_factory>  alignment =
      dft ? ocudu::create_time_alignment_estimator_dft_factory(dft) : nullptr;
  if (!sequences || !dft || !alignment) {
    throw std::runtime_error("a factory of the pin that its SRS estimator needs is not available");
  }
  std::shared_ptr<ocudu::srs_estimator_factory> factory =
      ocudu::create_srs_estimator_generic_factory(sequences, alignment, ocudu::MAX_NOF_PRBS, mode);
  if (!factory) {
    throw std::runtime_error("the pin returned no SRS estimator factory");
  }
  std::unique_ptr<ocudu::srs_estimator> made = factory->create();
  if (!made) {
    throw std::runtime_error("the pin created no SRS estimator for the backend " + backend);
  }
  return made;
}

estimate to_estimate(const ocudu::srs_estimator_result& result, unsigned rx_ports, unsigned tx_ports)
{
  estimate made;
  // The forced device path returns an empty result where the device produced none. Both paths set
  // the EPRE of an estimate they produced.
  made.produced = result.epre_dB.has_value() && result.rsrp_dB.has_value() && result.noise_variance.has_value() &&
                  result.channel_matrix.get_nof_rx_ports() == rx_ports &&
                  result.channel_matrix.get_nof_tx_ports() == tx_ports;
  if (!made.produced) {
    return made;
  }
  for (unsigned rx = 0; rx != rx_ports; ++rx) {
    for (unsigned tx = 0; tx != tx_ports; ++tx) {
      made.coefficients.push_back(result.channel_matrix.get_coefficient(rx, tx));
    }
  }
  made.epre_db          = *result.epre_dB;
  made.rsrp_db          = *result.rsrp_dB;
  made.noise_variance   = *result.noise_variance;
  made.time_alignment_s = result.time_alignment.time_alignment;
  made.resolution_s     = result.time_alignment.resolution;
  made.min_s            = result.time_alignment.min;
  made.max_s            = result.time_alignment.max;
  return made;
}

json number(double value)
{
  return std::isfinite(value) ? json(value) : json(nullptr);
}

json estimate_json(const estimate& item)
{
  if (!item.produced) {
    return {{"produced", false}};
  }
  json coefficients = json::array();
  for (const cf32& value : item.coefficients) {
    coefficients.push_back({number(value.real()), number(value.imag())});
  }
  return {{"produced", true},
          {"coefficients", coefficients},
          {"epre_db", number(item.epre_db)},
          {"rsrp_db", number(item.rsrp_db)},
          {"noise_variance", number(item.noise_variance)},
          {"time_alignment_s", number(item.time_alignment_s)},
          {"resolution_s", number(item.resolution_s)},
          {"min_s", number(item.min_s)},
          {"max_s", number(item.max_s)}};
}

ocudu::srs_estimator_configuration
estimator_configuration(const ocudu::srs_resource_configuration& pinned, unsigned scs_khz, unsigned sfn, unsigned slot,
                        const std::vector<unsigned>& rx_ports)
{
  ocudu::srs_estimator_configuration config;
  config.slot     = ocudu::slot_point(numerology_of(scs_khz), sfn, slot);
  config.resource = pinned;
  for (unsigned port : rx_ports) {
    config.ports.push_back(static_cast<uint8_t>(port));
  }
  return config;
}

struct backend_state {
  std::string                           name;
  std::unique_ptr<ocudu::srs_estimator> estimator;
  std::size_t                           estimated = 0;
  std::size_t                           dropped   = 0;
  double                                first_us  = 0.0;
  std::vector<double>                   call_us;
};

estimate run_estimator(backend_state& backend, const ocudu::resource_grid_reader& reader,
                       const ocudu::srs_estimator_configuration& config, unsigned tx_ports)
{
  const auto                         started = std::chrono::steady_clock::now();
  const ocudu::srs_estimator_result  result  = backend.estimator->estimate(reader, config);
  const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
  const estimate made = to_estimate(result, static_cast<unsigned>(config.ports.size()), tx_ports);
  if (backend.estimated + backend.dropped == 0) {
    backend.first_us = elapsed; // the first call configures the estimator and is no sample
  } else {
    backend.call_us.push_back(elapsed);
  }
  if (made.produced) {
    ++backend.estimated;
  } else {
    ++backend.dropped;
  }
  return made;
}

json backend_json(const backend_state& backend)
{
  const spread times = summary(backend.call_us);
  return {{"acceleration_mode", mode_of(backend.name)},
          {"estimated", backend.estimated},
          {"dropped", backend.dropped},
          {"first_call_us", backend.first_us},
          {"call_us",
           {{"count", times.count}, {"mean", times.mean}, {"p50", times.p50}, {"p99", times.p99}, {"max", times.max}}},
          {"call_boundary",
           "the call of srs_estimator::estimate on a grid in host memory, by the monotonic clock of this process: a "
           "staged call, without a schedule and without a second client. It is recorded and grades nothing"}};
}

// ---------------------------------------------------------------------------------------------- the transmit grid

/// X[tx_port, symbol, subcarrier] of one port over the carrier grid: the sequence on the comb of each symbol.
std::vector<cf32> transmit_grid(const resource& item, const information& info, const std::vector<cf32>& sequence,
                                unsigned subcarriers)
{
  if (info.initial_subcarrier + info.comb_size * (info.sequence_length - 1) >= subcarriers) {
    throw input_error("the comb of the occasion leaves the carrier grid of " + std::to_string(subcarriers) +
                      " subcarriers");
  }
  std::vector<cf32> grid(static_cast<std::size_t>(SYMBOLS_PER_SLOT) * subcarriers, cf32(0.0F, 0.0F));
  for (unsigned symbol = item.start_symbol; symbol != item.start_symbol + item.symbols; ++symbol) {
    for (unsigned index = 0; index != info.sequence_length; ++index) {
      grid[static_cast<std::size_t>(symbol) * subcarriers + info.initial_subcarrier + info.comb_size * index] =
          sequence[index];
    }
  }
  return grid;
}

/// Writes g[rx] X, rotated by a delay, to every plane of a grid: the unity channel and its variants.
void put_flat(pinned_grid& grid, const std::vector<cf32>& x, unsigned subcarriers, const std::vector<cf32>& gains,
              double delay_s, double scs_hz)
{
  grid.clear();
  std::vector<cf32> row(subcarriers);
  for (unsigned rx = 0; rx != gains.size(); ++rx) {
    for (unsigned symbol = 0; symbol != SYMBOLS_PER_SLOT; ++symbol) {
      for (unsigned k = 0; k != subcarriers; ++k) {
        const double angle = -2.0 * M_PI * static_cast<double>(k) * scs_hz * delay_s;
        const std::complex<double> value = std::complex<double>(x[static_cast<std::size_t>(symbol) * subcarriers + k]) *
                                           std::complex<double>(gains[rx]) *
                                           std::complex<double>(std::cos(angle), std::sin(angle));
        row[k] = cf32(static_cast<float>(value.real()), static_cast<float>(value.imag()));
      }
      grid.put(rx, symbol, row.data(), subcarriers);
    }
  }
}

json unity_json(const estimate& result, const unity_verdict& verdict)
{
  return {{"estimate", estimate_json(result)},
          {"passed", verdict.passed},
          {"largest_coefficient_difference", verdict.largest_difference},
          {"tolerance", UNITY_TOLERANCE},
          {"reason", verdict.reason.empty() ? json(nullptr) : json(verdict.reason)}};
}

// ---------------------------------------------------------------------------------------------- the fixture

int run_fixture(const std::string& config_path, const std::string& output_dir, bool with_cuda)
{
  if (!is_directory(output_dir)) {
    throw input_error("the output directory " + output_dir + " does not exist");
  }
  const std::string report_path = output_dir + "/" + REPORT_FILE;
  if (exists(report_path) || exists(output_dir + "/" + X_FILE)) {
    throw input_error("the output directory already holds a result. Evidence is never overwritten.");
  }
  const std::string raw    = read_file(config_path, "the fixture configuration");
  const json        config = parse(raw, "the fixture configuration");
  if (!config.is_object() || text_of(config, "schema", "the configuration") != FIXTURE_CONFIG) {
    throw input_error(std::string("the configuration is no ") + FIXTURE_CONFIG + " object");
  }
  const unsigned scs_khz  = count_of(config, "scs_khz", "the configuration", 120);
  const unsigned grid_rb  = count_of(config, "grid_size_rb", "the configuration", 275);
  const unsigned rx_ports = count_of(config, "rx_ports", "the configuration", ocudu::srs_constants::max_nof_rx_ports);
  const unsigned sfn      = count_of(config, "sfn", "the configuration", 1023);
  const unsigned slot     = count_of(config, "slot", "the configuration", 159);
  if (grid_rb == 0 || rx_ports == 0) {
    throw input_error("the grid and the receive ports of the configuration are not empty");
  }
  unsigned       period_slots = 0, period_offset = 0;
  const resource item = read_resource(config.at("configuration"), period_slots, period_offset);
  if (item.antenna_ports != 1) {
    throw input_error("the staged fixture writes one transmit port: the cells of the study have one");
  }
  const unsigned subcarriers = grid_rb * SUBCARRIERS_PER_RB;
  const ocudu::srs_resource_configuration pinned   = to_pin(item, period_slots, period_offset);
  const information                       info     = pinned_information(item, pinned);
  const std::vector<cf32>                 sequence = pinned_sequence(info);
  const std::vector<cf32>                 x        = transmit_grid(item, info, sequence, subcarriers);
  const std::vector<element>              elements = mask(item, 0);

  double largest_off_unit = 0.0;
  for (const cf32& value : sequence) {
    largest_off_unit = std::max(largest_off_unit, std::fabs(static_cast<double>(std::abs(value)) - 1.0));
  }
  std::size_t nonzero = 0;
  for (const cf32& value : x) {
    nonzero += (value.real() != 0.0F || value.imag() != 0.0F) ? 1 : 0;
  }
  if (nonzero != elements.size()) {
    throw std::runtime_error("the transmit grid holds " + std::to_string(nonzero) + " elements and the mask " +
                             std::to_string(elements.size()) + ": an element of the sequence is zero");
  }

  // The unity channel: the transmit grid on every receive port of a pinned grid, without noise.
  std::shared_ptr<ocudu::resource_grid_factory> factory = ocudu::create_resource_grid_factory();
  if (!factory) {
    throw std::runtime_error("the pinned resource grid factory is not available");
  }
  pinned_grid             grid(*factory, rx_ports, ocudu::MAX_NSYMB_PER_SLOT, ocudu::MAX_NOF_SUBCARRIERS);
  const std::vector<cf32> ones(rx_ports, cf32(1.0F, 0.0F));
  put_flat(grid, x, subcarriers, ones, 0.0, 1000.0 * scs_khz);
  std::vector<unsigned> ports(rx_ports);
  for (unsigned rx = 0; rx != rx_ports; ++rx) {
    ports[rx] = rx;
  }
  const ocudu::srs_estimator_configuration estimator_config = estimator_configuration(pinned, scs_khz, sfn, slot, ports);
  json                                     unity_checks     = json::object();
  bool                                     all_passed       = true;
  std::vector<std::string>                 backends         = {"host"};
  if (with_cuda) {
    backends.push_back("cuda");
  }
  for (const std::string& name : backends) {
    backend_state backend;
    backend.name      = name;
    backend.estimator = make_estimator(name);
    const estimate      result  = run_estimator(backend, grid.ocudu_grid().get_reader(), estimator_config, 1);
    const unity_verdict verdict = unity(result, UNITY_TOLERANCE);
    unity_checks[name]          = unity_json(result, verdict);
    all_passed                  = all_passed && verdict.passed;
  }

  output_file x_file(output_dir + "/" + X_FILE);
  x_file.write(x.data(), x.size() * sizeof(cf32));
  output_file sequence_file(output_dir + "/" + SEQUENCE_FILE);
  sequence_file.write(sequence.data(), sequence.size() * sizeof(cf32));
  json files            = json::object();
  files[X_FILE]         = x_file.close();
  files[SEQUENCE_FILE]  = sequence_file.close();
  files[X_FILE]["shape"]        = {1, SYMBOLS_PER_SLOT, subcarriers};
  files[X_FILE]["axes"]         = {"tx_port", "symbol", "subcarrier"};
  files[X_FILE]["dtype"]        = "complex64, little-endian";
  files[SEQUENCE_FILE]["shape"] = {sequence.size()};
  files[SEQUENCE_FILE]["dtype"] = "complex64, little-endian";

  json report = {{"schema", FIXTURE_SCHEMA},
                 {"config_sha256", sha256_hex(raw.data(), raw.size())},
                 {"carrier", {{"scs_khz", scs_khz}, {"grid_size_rb", grid_rb}, {"subcarriers", subcarriers}}},
                 {"rx_ports", rx_ports},
                 {"slot", {{"sfn", sfn}, {"slot", slot}}},
                 {"configuration", config.at("configuration")},
                 {"information", information_json(info)},
                 {"mask",
                  {{"elements", elements.size()},
                   {"sha256", mask_sha256(elements)},
                   {"first", {elements.front().symbol, elements.front().subcarrier}},
                   {"last", {elements.back().symbol, elements.back().subcarrier}},
                   {"written_by", "the mapping that get_srs_information of the pinned source derives"}}},
                 {"sequence",
                  {{"generator", "create_low_papr_sequence_generator_sw_factory of the pinned source"},
                   {"length", sequence.size()},
                   {"largest_off_unit_magnitude", largest_off_unit}}},
                 {"amplitude", 1.0},
                 {"files", files},
                 {"unity", unity_checks},
                 {"unity_passed", all_passed},
                 {"acceleration_available", ocudu::is_srs_estimator_acceleration_available()}};
  std::ofstream stream(report_path);
  stream << report.dump(2) << "\n";
  stream.close();
  if (!stream) {
    throw std::runtime_error("cannot write " + report_path);
  }
  std::cout << "srs_stage fixture: " << elements.size() << " pilots on symbol " << item.start_symbol << ", mask "
            << mask_sha256(elements).substr(0, 16) << ", unity " << (all_passed ? "passed" : "FAILED") << " on "
            << backends.size() << " backend(s), report " << report_path << std::endl;
  return all_passed ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------- the staged run

int run_plan(const std::string& plan_path, const std::string& output_dir)
{
  if (!is_directory(output_dir)) {
    throw input_error("the output directory " + output_dir + " does not exist");
  }
  const std::string report_path = output_dir + "/" + REPORT_FILE;
  for (const char* name : {REPORT_FILE, O1_FILE, O2_FILE, VALID_FILE, ESTIMATES_FILE}) {
    if (exists(output_dir + "/" + name)) {
      throw input_error("the output directory already holds a result. Evidence is never overwritten.");
    }
  }

  // ---- Everything is read and checked before a grid exists or a file is written. ----
  const std::string plan_raw = read_file(plan_path, "the plan");
  const json        plan     = parse(plan_raw, "the plan");
  if (!plan.is_object() || text_of(plan, "schema", "the plan") != PLAN_SCHEMA) {
    throw input_error(std::string("the plan schema is not ") + PLAN_SCHEMA);
  }
  for (const char* key : {"run_id", "channel", "source", "carrier", "configuration", "rx_ports", "backends", "tolerance"}) {
    if (!plan.contains(key)) {
      throw input_error(std::string("the plan has no field '") + key + "'");
    }
  }
  const std::string run_id  = text_of(plan, "run_id", "the plan");
  const unsigned    scs_khz = count_of(plan.at("carrier"), "scs_khz", "carrier", 120);
  const unsigned    grid_rb = count_of(plan.at("carrier"), "grid_size_rb", "carrier", 275);
  unsigned          period_slots = 0, period_offset = 0;
  const resource    item = read_resource(plan.at("configuration"), period_slots, period_offset);
  if (item.antenna_ports != 1) {
    throw input_error("the staged source holds one transmit port");
  }
  std::vector<unsigned> rx_ports;
  if (!plan.at("rx_ports").is_array() || plan.at("rx_ports").empty()) {
    throw input_error("rx_ports must be a nonempty list");
  }
  for (const json& port : plan.at("rx_ports")) {
    if (!port.is_number_integer() || port.get<long long>() < 0 || port.get<long long>() >= ocudu::MAX_PORTS) {
      throw input_error("a receive port is an index of the grid");
    }
    rx_ports.push_back(static_cast<unsigned>(port.get<long long>()));
  }
  if (rx_ports.size() > ocudu::srs_constants::max_nof_rx_ports) {
    throw input_error("the estimator of the pin takes at most " +
                      std::to_string(ocudu::srs_constants::max_nof_rx_ports) + " receive ports");
  }
  std::vector<std::string> backend_names;
  if (!plan.at("backends").is_array() || plan.at("backends").empty()) {
    throw input_error("backends must be a nonempty list of cuda and host");
  }
  for (const json& name : plan.at("backends")) {
    if (!name.is_string()) {
      throw input_error("a backend is cuda or host");
    }
    mode_of(name.get<std::string>());
    if (std::find(backend_names.begin(), backend_names.end(), name.get<std::string>()) != backend_names.end()) {
      throw input_error("a backend is listed twice");
    }
    backend_names.push_back(name.get<std::string>());
  }
  if (!plan.at("tolerance").is_object() || !plan.at("tolerance").contains("sequence") ||
      !plan.at("tolerance").at("sequence").is_number()) {
    throw input_error("tolerance.sequence must be a number");
  }
  const double sequence_tolerance = plan.at("tolerance").at("sequence").get<double>();
  if (!(sequence_tolerance > 0.0) || !(sequence_tolerance < 1e-3)) {
    throw input_error("tolerance.sequence is positive and below 1e-3");
  }

  // The channel plan: the stimulus of Sprint 2.3, bound by its hash.
  const isac_replay::file_ref channel_ref = isac_replay::plan_detail::file(plan.at("channel"), "the channel plan");
  std::string                 channel_sha256;
  const run_spec              spec = isac_replay::load_plan(channel_ref.path, &channel_sha256);
  if (channel_ref.sha256.empty() || channel_sha256 != channel_ref.sha256) {
    throw input_error("the channel plan " + channel_ref.path + " has the hash " + channel_sha256 + ", and the plan binds " +
                      (channel_ref.sha256.empty() ? std::string("none") : channel_ref.sha256));
  }
  const unsigned subcarriers = grid_rb * SUBCARRIERS_PER_RB;
  if (spec.symbols != SYMBOLS_PER_SLOT || spec.subcarriers != subcarriers || spec.tx_ports != 1 ||
      spec.rx_ports != rx_ports.size()) {
    throw input_error("the channel plan holds a grid of " + std::to_string(spec.rx_ports) + " receive ports, " +
                      std::to_string(spec.tx_ports) + " transmit port(s), " + std::to_string(spec.symbols) +
                      " symbols and " + std::to_string(spec.subcarriers) + " subcarriers, and the plan names " +
                      std::to_string(rx_ports.size()) + " receive ports and " + std::to_string(subcarriers) +
                      " subcarriers of one transmit port");
  }
  for (unsigned port : rx_ports) {
    if (port >= spec.rx_ports) {
      throw input_error("a receive port of the plan is no plane of the channel plan");
    }
  }
  if (spec.grants.size() != 1) {
    throw input_error("the channel plan of an SRS run binds one grant, the occasion, and it binds " +
                      std::to_string(spec.grants.size()));
  }
  const unsigned slots_per_frame = 10U << numerology_of(scs_khz);
  for (const isac_replay::opportunity_spec& opportunity : spec.opportunities) {
    if (opportunity.slot >= slots_per_frame ||
        (opportunity.sfn * slots_per_frame + opportunity.slot) % period_slots != period_offset) {
      throw input_error("the opportunity " + opportunity.opportunity_id + ", frame " + std::to_string(opportunity.sfn) +
                        " slot " + std::to_string(opportunity.slot) + ", is no occasion of a resource with a period of " +
                        std::to_string(period_slots) + " slots and an offset of " + std::to_string(period_offset));
    }
  }
  refuse_acceleration_variables();

  const ocudu::srs_resource_configuration pinned   = to_pin(item, period_slots, period_offset);
  const information                       info     = pinned_information(item, pinned);
  const std::vector<cf32>                 sequence = pinned_sequence(info);
  const std::vector<element>              elements = mask(item, 0);
  const std::size_t                       pilots   = info.sequence_length;

  // The source record: the mask and the reference that a consumer of the source reads.
  const isac_replay::file_ref source_ref = isac_replay::plan_detail::file(plan.at("source"), "the source record");
  const std::string           source_raw = read_file(source_ref.path, "the source record");
  const std::string           source_sha256 = sha256_hex(source_raw.data(), source_raw.size());
  if (source_ref.sha256.empty() || source_sha256 != source_ref.sha256) {
    throw input_error("the source record " + source_ref.path + " has the hash " + source_sha256 + ", and the plan binds " +
                      (source_ref.sha256.empty() ? std::string("none") : source_ref.sha256));
  }
  const json source = parse(source_raw, "the source record");
  if (!source.is_object() || text_of(source, "schema", "the source record") != SOURCE_SCHEMA ||
      text_of(source, "source", "the source record") != "srs") {
    throw input_error(std::string("the source record is no ") + SOURCE_SCHEMA + " record of the source srs");
  }
  const json& index  = source.at("mask").at("index");
  const json& values = source.at("reference").at("values");
  if (!index.is_array() || index.size() != elements.size() || !values.is_array() || values.size() != 1 ||
      !values.at(0).is_array() || values.at(0).size() != elements.size()) {
    throw input_error("the source record holds " + std::to_string(index.is_array() ? index.size() : 0) +
                      " pilots and the resource of the plan " + std::to_string(elements.size()));
  }
  std::vector<cf32> reference(elements.size());
  double            reference_difference = 0.0;
  for (std::size_t i = 0; i != elements.size(); ++i) {
    const json& place = index.at(i);
    if (!place.is_array() || place.size() != 2 || place.at(0).get<long long>() != elements[i].symbol ||
        place.at(1).get<long long>() != elements[i].subcarrier) {
      throw input_error("the mask of the source record differs from the mask of the resource at pilot " +
                        std::to_string(i));
    }
    const json& pair = values.at(0).at(i);
    if (!pair.is_array() || pair.size() != 2 || !pair.at(0).is_number() || !pair.at(1).is_number()) {
      throw input_error("a reference value of the source record is no [real, imaginary] pair");
    }
    reference[i] = cf32(static_cast<float>(pair.at(0).get<double>()), static_cast<float>(pair.at(1).get<double>()));
    const std::complex<double> pinned_value(sequence[i % pilots]);
    reference_difference = std::max(
        reference_difference, std::abs(std::complex<double>(pair.at(0).get<double>(), pair.at(1).get<double>()) - pinned_value));
  }
  if (reference_difference > sequence_tolerance) {
    throw input_error("the reference of the source record differs from the sequence of the pin's generator by " +
                      std::to_string(reference_difference) + ", beyond the tolerance " +
                      std::to_string(sequence_tolerance));
  }

  // The stimulus: every array mapped and verified against its hash, the gain checked.
  const session    replay(spec);
  const grid_shape shape = replay.shape();
  const isac_replay::allocation& occasion = replay.scheduled(0);
  if (occasion.active.size() != elements.size()) {
    throw input_error("the grant of the channel plan occupies " + std::to_string(occasion.active.size()) +
                      " elements and the resource " + std::to_string(elements.size()));
  }
  std::size_t x_differs = 0;
  for (std::size_t i = 0; i != elements.size(); ++i) {
    const std::size_t flat = static_cast<std::size_t>(elements[i].symbol) * subcarriers + elements[i].subcarrier;
    if (occasion.active[i] != flat) {
      throw input_error("the occupied elements of the grant differ from the mask of the resource at pilot " +
                        std::to_string(i));
    }
    const cf32 written = occasion.x[flat];
    x_differs += (written.real() != sequence[i % pilots].real() || written.imag() != sequence[i % pilots].imag()) ? 1 : 0;
  }
  if (x_differs != 0) {
    throw input_error("the transmit grid of the channel plan differs from the sequence of the pin's generator on " +
                      std::to_string(x_differs) + " of " + std::to_string(elements.size()) +
                      " pilots: it is not the grid that the fixture of this build wrote");
  }

  std::vector<backend_state> backends(backend_names.size());
  for (std::size_t i = 0; i != backend_names.size(); ++i) {
    backends[i].name      = backend_names[i];
    backends[i].estimator = make_estimator(backend_names[i]);
  }
  std::shared_ptr<ocudu::resource_grid_factory> factory = ocudu::create_resource_grid_factory();
  if (!factory) {
    throw std::runtime_error("the pinned resource grid factory is not available");
  }
  pinned_grid grid(*factory, shape.rx_ports, ocudu::MAX_NSYMB_PER_SLOT, ocudu::MAX_NOF_SUBCARRIERS);

  output_file   o1_file(output_dir + "/" + O1_FILE);
  output_file   o2_file(output_dir + "/" + O2_FILE);
  output_file   valid_file(output_dir + "/" + VALID_FILE);
  output_file   estimates_file(output_dir + "/" + ESTIMATES_FILE);
  std::vector<cf32>         row(subcarriers);
  std::vector<cf32>         comb(pilots);
  std::vector<cf32>         squares(pilots);
  std::vector<std::uint8_t> valid(pilots);
  std::size_t               valid_count = 0;
  std::vector<double>       fill_us;
  const std::size_t         total = replay.opportunities();

  for (std::size_t sequence_number = 0; sequence_number != total; ++sequence_number) {
    const isac_replay::opportunity_spec& opportunity = spec.opportunities[sequence_number];
    const auto                           started     = std::chrono::steady_clock::now();
    grid.clear();
    replay.fill(sequence_number, grid);
    fill_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count());

    // O1 and O2 are read through the reader of the grid, before an estimator touches it.
    std::size_t occasion_valid = 0;
    for (unsigned port : rx_ports) {
      for (unsigned symbol = item.start_symbol; symbol != item.start_symbol + item.symbols; ++symbol) {
        grid.get(port, symbol, row.data(), subcarriers);
        o1_file.write(row.data(), row.size() * sizeof(cf32));
        for (std::size_t i = 0; i != pilots; ++i) {
          comb[i] = row[info.initial_subcarrier + info.comb_size * i];
        }
        least_squares(comb.data(), reference.data() + (symbol - item.start_symbol) * pilots, pilots, squares.data(),
                      valid.data());
        o2_file.write(squares.data(), squares.size() * sizeof(cf32));
        valid_file.write(valid.data(), valid.size());
        for (std::uint8_t bit : valid) {
          occasion_valid += bit;
        }
      }
    }
    valid_count += occasion_valid;

    const ocudu::srs_estimator_configuration config =
        estimator_configuration(pinned, scs_khz, opportunity.sfn, opportunity.slot, rx_ports);
    json found = json::object();
    for (backend_state& backend : backends) {
      found[backend.name] = estimate_json(run_estimator(backend, grid.ocudu_grid().get_reader(), config, 1));
    }
    const json line = {{"sequence", sequence_number},
                       {"opportunity_id", opportunity.opportunity_id},
                       {"realization_id", opportunity.realization_id},
                       {"index", opportunity.index},
                       {"sfn", opportunity.sfn},
                       {"slot", opportunity.slot},
                       {"o2_valid", occasion_valid},
                       {"estimates", found}};
    const std::string text = line.dump() + "\n";
    estimates_file.write(text.data(), text.size());
  }

  json files            = json::object();
  files[O1_FILE]        = o1_file.close();
  files[O2_FILE]        = o2_file.close();
  files[VALID_FILE]     = valid_file.close();
  files[ESTIMATES_FILE] = estimates_file.close();
  files[O1_FILE]["shape"]    = {total, rx_ports.size(), item.symbols, subcarriers};
  files[O1_FILE]["axes"]     = {"opportunity", "rx_port", "srs_symbol", "subcarrier"};
  files[O1_FILE]["dtype"]    = "complex64, little-endian: the stored complex bf16 of the grid, widened without change";
  files[O2_FILE]["shape"]    = {total, rx_ports.size(), item.symbols, pilots};
  files[O2_FILE]["axes"]     = {"opportunity", "rx_port", "srs_symbol", "pilot"};
  files[O2_FILE]["dtype"]    = "complex64, little-endian";
  files[VALID_FILE]["shape"] = {total, rx_ports.size(), item.symbols, pilots};
  files[VALID_FILE]["dtype"] = "uint8: 1 where the estimate is finite";
  files[ESTIMATES_FILE]["lines"] = total;

  json backends_json = json::object();
  bool complete      = true;
  for (const backend_state& backend : backends) {
    backends_json[backend.name] = backend_json(backend);
    complete                    = complete && backend.dropped == 0 && backend.estimated == total;
  }
  const spread fills = summary(fill_us);
  json         verified = json::array();
  for (const isac_replay::verified_file& file : replay.files()) {
    verified.push_back({{"role", file.role}, {"path", file.path}, {"sha256", file.sha256}, {"bytes", file.bytes}});
  }
  const json report = {
      {"schema", NATIVE_SCHEMA},
      {"run_id", run_id},
      {"plan_sha256", sha256_hex(plan_raw.data(), plan_raw.size())},
      {"channel_plan_sha256", channel_sha256},
      {"source_sha256", source_sha256},
      {"carrier", {{"scs_khz", scs_khz}, {"grid_size_rb", grid_rb}, {"subcarriers", subcarriers}}},
      {"rx_ports", rx_ports},
      {"configuration", plan.at("configuration")},
      {"information", information_json(info)},
      {"mask", {{"elements", elements.size()}, {"sha256", mask_sha256(elements)}}},
      {"reference",
       {{"largest_difference_to_the_generator_of_the_pin", reference_difference},
        {"tolerance", sequence_tolerance},
        {"pilots", elements.size()}}},
      {"transmit_grid", {{"pilots", elements.size()}, {"pilots_that_differ_from_the_generator_of_the_pin", x_differs}}},
      {"gain", {{"value", spec.gain.value}, {"source", spec.gain.source}}},
      {"rule", "Y = g (H X + W) by the core of replay/, then H = Y conj(X) / |X|^2 on the comb by the core of srs/"},
      {"opportunities", total},
      {"o2", {{"values", total * rx_ports.size() * item.symbols * pilots}, {"valid", valid_count}}},
      {"fill_us", {{"count", fills.count}, {"mean", fills.mean}, {"p50", fills.p50}, {"p99", fills.p99}, {"max", fills.max}}},
      {"backends", backends_json},
      {"complete", complete},
      {"acceleration_available", ocudu::is_srs_estimator_acceleration_available()},
      {"grid", {{"factory", "create_resource_grid_factory of the pinned source"}, {"storage", grid.storage()}}},
      {"files", files},
      {"verified", verified}};
  std::ofstream stream(report_path);
  stream << report.dump(2) << "\n";
  stream.close();
  if (!stream) {
    throw std::runtime_error("cannot write " + report_path);
  }
  std::cout << "srs_stage: " << run_id << ", " << total << " occasions";
  for (const backend_state& backend : backends) {
    std::cout << ", " << backend.name << " " << backend.estimated << " estimated and " << backend.dropped << " dropped";
  }
  std::cout << ", report " << report_path << std::endl;
  // An estimate that a backend dropped is an outcome that the report states, and the run is then not complete.
  return complete ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------- the self-test

int run_self_test()
{
  int  failures = 0;
  auto check_line = [&failures](bool passed, const std::string& what) {
    std::cout << (passed ? "PASS  " : "FAIL  ") << what << std::endl;
    failures += passed ? 0 : 1;
  };
  std::shared_ptr<ocudu::resource_grid_factory> factory = ocudu::create_resource_grid_factory();
  if (!factory) {
    throw std::runtime_error("the pinned resource grid factory is not available");
  }
  struct cell_case {
    const char* name;
    unsigned    c_srs;
    unsigned    grid_rb;
  };
  const unsigned rx_count = 4;
  const double   scs_hz   = 30000.0;
  for (const cell_case& cell : {cell_case{"demo_20mhz", 12, 51}, cell_case{"ota_100mhz", 61, 273}}) {
    resource item;
    item.c_srs       = cell.c_srs;
    item.sequence_id = 1;
    const unsigned                          subcarriers = cell.grid_rb * SUBCARRIERS_PER_RB;
    const ocudu::srs_resource_configuration pinned      = to_pin(item, 10, 7);
    const information                       info        = pinned_information(item, pinned);
    const std::vector<cf32>                 sequence    = pinned_sequence(info);
    const std::vector<cf32>                 x           = transmit_grid(item, info, sequence, subcarriers);
    const std::string                       where       = std::string(cell.name) + ": ";
    check_line(true, where + "get_srs_information of the pin equals the core: " + std::to_string(info.sequence_length) +
                         " pilots, Zadoff-Chu length " + std::to_string(info.zadoff_chu_length));
    double off_unit = 0.0;
    for (const cf32& value : sequence) {
      off_unit = std::max(off_unit, std::fabs(static_cast<double>(std::abs(value)) - 1.0));
    }
    check_line(off_unit < 1e-5, where + "the sequence of the pin's generator has unit magnitude");

    pinned_grid           grid(*factory, rx_count, ocudu::MAX_NSYMB_PER_SLOT, ocudu::MAX_NOF_SUBCARRIERS);
    std::vector<unsigned> ports = {0, 1, 2, 3};
    const ocudu::srs_estimator_configuration config = estimator_configuration(pinned, 30, 0, 7, ports);
    backend_state                            host;
    host.name      = "host";
    host.estimator = make_estimator("host");

    // The unity channel: a time alignment of zero within its resolution and equal coefficients.
    put_flat(grid, x, subcarriers, std::vector<cf32>(rx_count, cf32(1.0F, 0.0F)), 0.0, scs_hz);
    const estimate      plain   = run_estimator(host, grid.ocudu_grid().get_reader(), config, 1);
    const unity_verdict verdict = unity(plain, UNITY_TOLERANCE);
    check_line(verdict.passed, where + "on the unity channel the estimator of the pin reports a time alignment of zero "
                                       "within its resolution and equal coefficients on the four ports" +
                                   (verdict.reason.empty() ? std::string() : " (" + verdict.reason + ")"));

    // Least squares on the stored grid of the unity channel is one within the storage of the grid.
    std::vector<cf32>         row(subcarriers), comb(info.sequence_length), squares(info.sequence_length);
    std::vector<std::uint8_t> valid(info.sequence_length);
    grid.get(0, item.start_symbol, row.data(), subcarriers);
    for (unsigned i = 0; i != info.sequence_length; ++i) {
      comb[i] = row[info.initial_subcarrier + info.comb_size * i];
    }
    least_squares(comb.data(), sequence.data(), info.sequence_length, squares.data(), valid.data());
    double worst = 0.0;
    for (const cf32& value : squares) {
      worst = std::max(worst, static_cast<double>(std::abs(value - cf32(1.0F, 0.0F))));
    }
    check_line(worst < 1.0 / 64.0, where + "least squares on the comb of the unity channel is one within the storage "
                                           "of the grid");

    // A flat channel of another gain on every port: the coefficients in the unit of the grid recover it.
    const std::vector<cf32> gains = {{0.5F, 0.0F}, {0.0F, 0.25F}, {-0.125F, 0.0F}, {0.25F, -0.25F}};
    put_flat(grid, x, subcarriers, gains, 0.0, scs_hz);
    const estimate          flat      = run_estimator(host, grid.ocudu_grid().get_reader(), config, 1);
    const std::vector<cf32> recovered = flat.produced ? denormalized(flat) : std::vector<cf32>();
    double                  gain_error = 1.0;
    if (recovered.size() == gains.size()) {
      gain_error = 0.0;
      for (unsigned rx = 0; rx != rx_count; ++rx) {
        gain_error = std::max(gain_error, static_cast<double>(std::abs(recovered[rx] - gains[rx])));
      }
    }
    check_line(gain_error < 5e-3, where + "the wideband coefficients times the noise deviation are the gains of a flat "
                                          "channel, port by port");

    // A delay of 20 sample periods of the sounded band: the time alignment reports it with its sign.
    const double delay = 100.0e-9;
    put_flat(grid, x, subcarriers, std::vector<cf32>(rx_count, cf32(1.0F, 0.0F)), delay, scs_hz);
    const estimate late = run_estimator(host, grid.ocudu_grid().get_reader(), config, 1);
    check_line(late.produced && std::fabs(late.time_alignment_s - delay) <= std::max(late.resolution_s, 1.0e-9),
               where + "a delay of 100 ns is reported as a time alignment of +100 ns within its resolution");
  }
  check_line(!hops(resource()), "the default resource does not hop");
  if (failures != 0) {
    std::cout << "srs_stage self-test: " << failures << " check(s) failed" << std::endl;
    return 1;
  }
  std::cout << "srs_stage self-test: all checks passed" << std::endl;
  return 0;
}

void usage()
{
  std::cout << "Usage: srs_stage --fixture --config FILE --output-dir DIR [--cuda]\n"
               "       srs_stage --plan FILE --output-dir DIR\n"
               "       srs_stage --self-test\n"
               "       srs_stage --backends\n"
               "--fixture writes the transmit grid of one SRS occasion with the sequence generator of the pinned\n"
               "source and proves it on the unity channel. --plan forms the received grid of every opportunity of a\n"
               "grid-apply-plan/v1 file and executes the SRS estimator of the pin on it, for each backend of the plan:\n"
               "cuda, the forced device path, and host. DIR must exist and must not hold a result.\n";
}

int run(int argc, char** argv)
{
  std::string plan_path, config_path, output_dir;
  bool        fixture = false, self_check = false, with_cuda = false, list_backends = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--plan" && i + 1 < argc) {
      plan_path = argv[++i];
    } else if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "--output-dir" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "--fixture") {
      fixture = true;
    } else if (arg == "--cuda") {
      with_cuda = true;
    } else if (arg == "--self-test") {
      self_check = true;
    } else if (arg == "--backends") {
      list_backends = true;
    } else if (arg == "--help") {
      usage();
      return 0;
    } else {
      usage();
      throw input_error("unknown or incomplete option '" + arg + "'");
    }
  }
  ocudulog::init();
  ocudulog::fetch_basic_logger("ALL").set_level(ocudulog::basic_levels::warning);
  ocudulog::fetch_basic_logger("PHY").set_level(ocudulog::basic_levels::warning);
  if (self_check) {
    return run_self_test();
  }
  if (list_backends) {
    std::cout << "srs_stage backends: host; cuda "
              << (ocudu::is_srs_estimator_acceleration_available() ? "available" : "not available")
              << ", by is_srs_estimator_acceleration_available of the pinned source" << std::endl;
    return 0;
  }
  if (fixture) {
    if (config_path.empty() || output_dir.empty() || !plan_path.empty()) {
      usage();
      throw input_error("--fixture takes --config and --output-dir");
    }
    if (with_cuda) {
      refuse_acceleration_variables();
    }
    return run_fixture(config_path, output_dir, with_cuda);
  }
  if (plan_path.empty() || output_dir.empty() || !config_path.empty() || with_cuda) {
    usage();
    throw input_error("--plan and --output-dir are required");
  }
  return run_plan(plan_path, output_dir);
}

} // namespace

int main(int argc, char** argv)
{
  try {
    return run(argc, argv);
  } catch (const input_error& error) {
    std::cerr << "srs_stage: input error: " << error.what() << std::endl;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "srs_stage: " << error.what() << std::endl;
    return 1;
  }
}
