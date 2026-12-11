// The transmit grids of the six further sensing sources, from the generators of the pin (workshop
// step I-09, selector channel_sources).
//
//   source_fixture --config FILE --output-dir DIR
//       Reads a source-fixture-config/v1 file: one cell, and for each source its configuration in
//       the fields of the pin's own configuration structure, with the slots of a frame in which
//       an occasion lies. For every source and every such slot the tool clears a pinned resource
//       grid, calls the generator of the pin, reads the grid back through its reader and writes
//       it as complex64 [symbol, subcarrier], with the mask of the elements that the generator
//       filled, by hash.
//   source_fixture --self-test
//       Every generator at a built-in entry of 51 and of 273 blocks, and the unity proof of the
//       PUCCH reference. It starts no work on a device.
//
// Which generator writes which source:
//   ssb          pss_processor, sss_processor and dmrs_pbch_processor of the pin
//   pdsch_dmrs   dmrs_pdsch_processor, one layer on one port
//   pdcch_dmrs   dmrs_pdcch_processor, one layer on one port
//   csi_rs       nzp_csi_rs_generator, one port
//   prs          prs_generator, one port
//   pucch_dmrs   the pin holds an estimator and no generator. The reference of format 2 is formed
//                here from the pseudo-random generator of the pin, with the initial state, the
//                advance and the amplitude that dmrs_pucch_estimator_format2 of the pin uses, on
//                subcarriers 1, 4, 7 and 10 of its blocks. The DM-RS estimator of the pin's PUCCH
//                receiver then proves it: on the unity channel, the grid itself on every receive
//                port without noise, it returns a channel of one.
//
// The tool computes no estimate of its own and applies no channel: the replay of this step is
// offline. A transmit grid holds what the resource grid of the pin stores, complex bf16, widened
// without change. Built out of the OCUDU tree against the accepted build. ASCII only.

#include "../replay/replay_core.h"
#include "nlohmann/json.hpp"
#include "ocudu/ocudulog/ocudulog.h"
#include "ocudu/phy/generic_functions/generic_functions_factories.h"
#include "ocudu/phy/generic_functions/precoding/precoding_factories.h"
#include "ocudu/phy/support/precoding_configuration.h"
#include "ocudu/phy/support/resource_grid.h"
#include "ocudu/phy/support/resource_grid_reader.h"
#include "ocudu/phy/support/resource_grid_writer.h"
#include "ocudu/phy/support/support_factories.h"
#include "ocudu/phy/support/time_alignment_estimator/time_alignment_estimator_factories.h"
#include "ocudu/phy/upper/channel_estimation.h"
#include "ocudu/phy/upper/sequence_generators/sequence_generator_factories.h"
#include "ocudu/phy/upper/signal_processors/channel_estimator/factories.h"
#include "ocudu/phy/upper/signal_processors/nzp_csi_rs/factories.h"
#include "ocudu/phy/upper/signal_processors/pdcch/factories.h"
#include "ocudu/phy/upper/signal_processors/pdsch/factories.h"
#include "ocudu/phy/upper/signal_processors/prs/factories.h"
#include "ocudu/phy/upper/signal_processors/prs/prs_generator_configuration.h"
#include "ocudu/phy/upper/signal_processors/pucch/factories.h"
#include "ocudu/phy/upper/signal_processors/ssb/factories.h"
#include "ocudu/ran/cyclic_prefix.h"
#include "ocudu/ran/precoding/precoding_codebooks.h"
#include "ocudu/ran/resource_block.h"
#include "ocudu/ran/slot_point.h"
#include "ocudu/ran/subcarrier_spacing.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

using isac_replay::input_error;
using isac_replay::sha256_hex;
using json = nlohmann::json;

namespace {

constexpr const char* CONFIG_SCHEMA   = "source-fixture-config/v1";
constexpr const char* NATIVE_SCHEMA   = "source-fixture-native/v1";
constexpr const char* REPORT_FILE     = "native.json";
constexpr unsigned    SYMBOLS         = 14;
constexpr unsigned    RE_PER_RB       = 12;
constexpr unsigned    PUCCH_F2_DMRS   = 4;
constexpr double      UNITY_TOLERANCE = 2e-2;

using cf32 = std::complex<float>;

bool is_directory(const std::string& path)
{
  struct stat info;
  return ::stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

bool exists(const std::string& path)
{
  struct stat info;
  return ::stat(path.c_str(), &info) == 0;
}

std::string read_file(const std::string& path, const char* what)
{
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw input_error(std::string("cannot read ") + what + " " + path);
  }
  return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const void* data, std::size_t bytes)
{
  if (exists(path)) {
    throw input_error(path + " already exists: a fixture is never overwritten");
  }
  std::ofstream stream(path, std::ios::binary);
  stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  if (!stream) {
    throw std::runtime_error("cannot write " + path);
  }
}

/// A member of an object, by value: the configuration of a source is a few numbers.
json member(const json& object, const char* key, const std::string& where)
{
  if (!object.is_object() || !object.contains(key)) {
    throw input_error(where + " holds no " + key);
  }
  return object.at(key);
}

unsigned count_of(const json& object, const char* key, const std::string& where, unsigned limit)
{
  const json  value = member(object, key, where);
  if (!value.is_number_integer() || value.get<long long>() < 0 || value.get<long long>() > static_cast<long long>(limit)) {
    throw input_error(where + "." + key + " must be an integer from 0 to " + std::to_string(limit));
  }
  return value.get<unsigned>();
}

double number_of(const json& object, const char* key, const std::string& where)
{
  const json  value = member(object, key, where);
  if (!value.is_number() || !std::isfinite(value.get<double>())) {
    throw input_error(where + "." + key + " must be a finite number");
  }
  return value.get<double>();
}

std::string text_of(const json& object, const char* key, const std::string& where)
{
  const json  value = member(object, key, where);
  if (!value.is_string()) {
    throw input_error(where + "." + key + " must be a string");
  }
  return value.get<std::string>();
}

/// An interval of blocks, [first, end), as the profile of a cell writes it.
std::pair<unsigned, unsigned> blocks_of(const json& object, const char* key, const std::string& where, unsigned grid_rb)
{
  const json  value = member(object, key, where);
  if (!value.is_array() || value.size() != 2 || !value[0].is_number_integer() || !value[1].is_number_integer() ||
      value[0].get<long long>() < 0 || value[1].get<long long>() <= value[0].get<long long>() ||
      value[1].get<long long>() > static_cast<long long>(grid_rb)) {
    throw input_error(where + "." + key + " must be [first block, end block) inside the grid of " +
                      std::to_string(grid_rb) + " blocks");
  }
  return {value[0].get<unsigned>(), value[1].get<unsigned>()};
}

/// The factories of the pin that the generators share. Nothing here asks for a device.
struct pin_factories {
  std::shared_ptr<ocudu::resource_grid_factory>           grid;
  std::shared_ptr<ocudu::pseudo_random_generator_factory> prg;
  std::shared_ptr<ocudu::channel_precoder_factory>        precoder;
  std::shared_ptr<ocudu::resource_grid_mapper_factory>    mapper;

  pin_factories()
  {
    grid     = ocudu::create_resource_grid_factory();
    prg      = ocudu::create_pseudo_random_generator_sw_factory();
    precoder = ocudu::create_channel_precoder_factory("auto");
    if (!grid || !prg || !precoder) {
      throw std::runtime_error("a factory of the pin could not be created");
    }
    mapper = ocudu::create_resource_grid_mapper_factory(precoder);
    if (!mapper) {
      throw std::runtime_error("the resource grid mapper factory of the pin could not be created");
    }
  }
};

struct carrier {
  unsigned scs_khz  = 30;
  unsigned grid_rb  = 0;
  unsigned rx_ports = 1;

  unsigned subcarriers() const { return RE_PER_RB * grid_rb; }
  unsigned numerology() const { return scs_khz == 15 ? 0 : scs_khz == 30 ? 1 : scs_khz == 60 ? 2 : 3; }
  unsigned slots_per_frame() const { return 10U << numerology(); }
  ocudu::slot_point slot(unsigned sfn, unsigned index) const { return ocudu::slot_point(numerology(), sfn, index); }
};

ocudu::precoding_configuration one_port()
{
  return ocudu::precoding_configuration::make_wideband(ocudu::make_identity(1));
}

ocudu::crb_bitmap block_mask(std::pair<unsigned, unsigned> blocks, unsigned grid_rb)
{
  ocudu::crb_bitmap mask(grid_rb);
  mask.fill(blocks.first, blocks.second, true);
  return mask;
}

// ---------------------------------------------------------------- the generators
std::string map_ssb(ocudu::resource_grid_writer& grid, const pin_factories& pin, const carrier& cell, unsigned slot,
                    const json& made)
{
  const std::string where = "the configuration of ssb";
  unsigned          pci   = count_of(made, "phys_cell_id", where, 1007);
  unsigned          first = count_of(made, "ssb_first_subcarrier", where, cell.subcarriers());
  unsigned          start = count_of(made, "ssb_first_symbol", where, SYMBOLS - 4);
  unsigned          index = count_of(made, "ssb_idx", where, 63);
  unsigned          l_max = count_of(made, "L_max", where, 64);
  if (text_of(made, "beta_pss", where) != "dB_0") {
    throw input_error(where + ": the staged entry holds the PSS at the power of the SSS, beta_pss dB_0");
  }
  if (first + 240 > cell.subcarriers() || (l_max != 4 && l_max != 8 && l_max != 64)) {
    throw input_error(where + ": the block of 240 subcarriers leaves the grid, or L_max is none of 4, 8 and 64");
  }
  auto pss  = ocudu::create_pss_processor_factory_sw();
  auto sss  = ocudu::create_sss_processor_factory_sw();
  auto dmrs = ocudu::create_dmrs_pbch_processor_factory_sw(pin.prg);
  if (!pss || !sss || !dmrs) {
    throw std::runtime_error("an SSB factory of the pin could not be created");
  }
  ocudu::pss_processor::config_t pss_config;
  pss_config.phys_cell_id         = static_cast<ocudu::pci_t>(pci);
  pss_config.ssb_first_subcarrier = first;
  pss_config.ssb_first_symbol     = start;
  pss_config.amplitude            = 1.0F;
  pss_config.ports.push_back(0);
  pss->create()->map(grid, pss_config);
  ocudu::sss_processor::config_t sss_config;
  sss_config.phys_cell_id         = static_cast<ocudu::pci_t>(pci);
  sss_config.ssb_first_subcarrier = first;
  sss_config.ssb_first_symbol     = start;
  sss_config.amplitude            = 1.0F;
  sss_config.ports.push_back(0);
  sss->create()->map(grid, sss_config);
  ocudu::dmrs_pbch_processor::config_t dmrs_config;
  dmrs_config.phys_cell_id         = static_cast<ocudu::pci_t>(pci);
  dmrs_config.ssb_idx              = static_cast<uint8_t>(index);
  dmrs_config.L_max                = l_max;
  dmrs_config.ssb_first_subcarrier = first;
  dmrs_config.ssb_first_symbol     = start;
  // The half-frame bit: an occasion in the second half of a frame carries it. With L_max 8 or 64
  // the initial state of the pin does not read it.
  dmrs_config.hrf       = slot >= cell.slots_per_frame() / 2;
  dmrs_config.amplitude = 1.0F;
  dmrs_config.ports.push_back(0);
  dmrs->create()->map(grid, dmrs_config);
  return "pss_processor, sss_processor and dmrs_pbch_processor of the pin";
}

std::string map_pdsch(ocudu::resource_grid_writer& grid, const pin_factories& pin, const carrier& cell, unsigned slot,
                      const json& made)
{
  const std::string where = "the configuration of pdsch_dmrs";
  if (text_of(made, "type", where) != "type1") {
    throw input_error(where + ": the staged entry is DM-RS configuration type 1");
  }
  auto factory = ocudu::create_dmrs_pdsch_processor_factory_sw(pin.prg, pin.mapper);
  if (!factory) {
    throw std::runtime_error("the PDSCH DM-RS factory of the pin could not be created");
  }
  ocudu::dmrs_pdsch_processor::config_t config;
  config.slot                 = cell.slot(0, slot);
  config.reference_point_k_rb = count_of(made, "reference_point_k_rb", where, 274);
  config.type                 = ocudu::dmrs_config_type::type1;
  config.scrambling_id        = count_of(made, "scrambling_id", where, 65535);
  config.n_scid               = count_of(made, "n_scid", where, 1) == 1;
  config.amplitude            = static_cast<float>(number_of(made, "amplitude", where));
  config.symbols_mask         = ocudu::symbol_slot_mask(SYMBOLS);
  const json  symbols         = member(made, "symbols_mask", where);
  if (!symbols.is_array() || symbols.empty()) {
    throw input_error(where + ".symbols_mask lists the DM-RS symbols");
  }
  for (const json& symbol : symbols) {
    if (!symbol.is_number_integer() || symbol.get<long long>() < 0 || symbol.get<long long>() >= SYMBOLS) {
      throw input_error(where + ".symbols_mask holds a symbol outside the slot");
    }
    config.symbols_mask.set(symbol.get<unsigned>());
  }
  config.rb_mask   = block_mask(blocks_of(made, "rb_mask", where, cell.grid_rb), cell.grid_rb);
  config.precoding = one_port();
  factory->create()->map(grid, config);
  return "dmrs_pdsch_processor of the pin, one layer on one port";
}

std::string map_pdcch(ocudu::resource_grid_writer& grid, const pin_factories& pin, const carrier& cell, unsigned slot,
                      const json& made)
{
  const std::string where   = "the configuration of pdcch_dmrs";
  auto              factory = ocudu::create_dmrs_pdcch_processor_factory_sw(pin.prg, pin.mapper);
  if (!factory) {
    throw std::runtime_error("the PDCCH DM-RS factory of the pin could not be created");
  }
  ocudu::dmrs_pdcch_processor::config_t config;
  config.slot                 = cell.slot(0, slot);
  config.cp                   = ocudu::cyclic_prefix::NORMAL;
  config.reference_point_k_rb = count_of(made, "reference_point_k_rb", where, 274);
  config.rb_mask              = block_mask(blocks_of(made, "rb_mask", where, cell.grid_rb), cell.grid_rb);
  config.start_symbol_index   = count_of(made, "start_symbol_index", where, SYMBOLS - 1);
  config.duration             = count_of(made, "duration", where, 3);
  config.n_id                 = count_of(made, "n_id", where, 65535);
  config.amplitude            = static_cast<float>(number_of(made, "amplitude", where));
  config.precoding            = one_port();
  if (config.duration == 0 || config.start_symbol_index + config.duration > SYMBOLS) {
    throw input_error(where + ": the symbols of the CORESET leave the slot");
  }
  factory->create()->map(grid, config);
  return "dmrs_pdcch_processor of the pin, one layer on one port";
}

std::string map_csi_rs(ocudu::resource_grid_writer& grid, const pin_factories& pin, const carrier& cell, unsigned slot,
                       const json& made)
{
  const std::string where = "the configuration of csi_rs";
  if (count_of(made, "csi_rs_mapping_table_row", where, 18) != 1 || text_of(made, "cdm", where) != "no_cdm" ||
      text_of(made, "freq_density", where) != "three") {
    throw input_error(where + ": the staged entry is row 1 of the mapping table, one port without CDM at density 3");
  }
  auto factory = ocudu::create_nzp_csi_rs_generator_factory_sw(pin.prg, pin.mapper);
  if (!factory) {
    throw std::runtime_error("the NZP CSI-RS factory of the pin could not be created");
  }
  ocudu::nzp_csi_rs_generator::config_t config;
  config.slot                     = cell.slot(0, slot);
  config.cp                       = ocudu::cyclic_prefix::NORMAL;
  config.start_rb                 = count_of(made, "start_rb", where, 274);
  config.nof_rb                   = count_of(made, "nof_rb", where, 275);
  config.csi_rs_mapping_table_row = 1;
  const json  references          = member(made, "freq_allocation_ref_idx", where);
  if (!references.is_array() || references.size() != 1 || !references[0].is_number_integer() ||
      references[0].get<long long>() < 0 || references[0].get<long long>() > 3) {
    throw input_error(where + ".freq_allocation_ref_idx holds one index k_0 from 0 to 3 on row 1");
  }
  config.freq_allocation_ref_idx.push_back(references[0].get<unsigned>());
  config.symbol_l0     = count_of(made, "symbol_l0", where, SYMBOLS - 1);
  config.symbol_l1     = count_of(made, "symbol_l1", where, SYMBOLS - 1);
  config.cdm           = ocudu::csi_rs_cdm_type::no_CDM;
  config.freq_density  = ocudu::csi_rs_freq_density_type::three;
  config.scrambling_id = count_of(made, "scrambling_id", where, 1023);
  config.amplitude     = static_cast<float>(number_of(made, "amplitude", where));
  config.precoding     = one_port();
  if (config.nof_rb == 0 || config.start_rb + config.nof_rb > cell.grid_rb) {
    throw input_error(where + ": the band leaves the grid");
  }
  factory->create()->map(grid, config);
  return "nzp_csi_rs_generator of the pin, one port";
}

std::string map_prs(ocudu::resource_grid_writer& grid, const pin_factories& pin, const carrier& cell, unsigned slot,
                    const json& made)
{
  const std::string where   = "the configuration of prs";
  auto              factory = ocudu::create_prs_generator_generic_factory(pin.prg, pin.precoder);
  if (!factory) {
    throw std::runtime_error("the PRS factory of the pin could not be created");
  }
  unsigned comb     = count_of(made, "comb_size", where, 12);
  unsigned duration = count_of(made, "duration", where, 12);
  if ((comb != 2 && comb != 4 && comb != 6 && comb != 12) ||
      (duration != 2 && duration != 4 && duration != 6 && duration != 12) || duration < comb || duration % comb != 0) {
    throw input_error(where + ": the comb and the duration are 2, 4, 6 or 12, and the duration is a multiple of the comb");
  }
  auto                               blocks = blocks_of(made, "freq_alloc", where, cell.grid_rb);
  ocudu::prs_generator_configuration config;
  config.slot            = cell.slot(0, slot);
  config.cp              = ocudu::cyclic_prefix::NORMAL;
  config.n_id_prs        = static_cast<uint16_t>(count_of(made, "n_id_prs", where, 4095));
  config.comb_size       = static_cast<ocudu::prs_comb_size>(comb);
  config.comb_offset     = static_cast<uint8_t>(count_of(made, "comb_offset", where, comb - 1));
  config.duration        = static_cast<ocudu::prs_num_symbols>(duration);
  config.start_symbol    = static_cast<uint8_t>(count_of(made, "start_symbol", where, SYMBOLS - 1));
  config.prb_start       = static_cast<uint16_t>(count_of(made, "prb_start", where, 2176));
  config.freq_alloc      = ocudu::interval<uint16_t>(static_cast<uint16_t>(blocks.first), static_cast<uint16_t>(blocks.second));
  config.power_offset_dB = static_cast<float>(number_of(made, "power_offset_dB", where));
  config.precoding       = one_port();
  if (config.start_symbol + duration > SYMBOLS) {
    throw input_error(where + ": the symbols of the resource leave the slot");
  }
  auto validator = factory->create_validator();
  if (validator) {
    auto valid = validator->is_valid(config);
    if (!valid.has_value()) {
      throw input_error(where + ": the validator of the pin refuses it: " + valid.error());
    }
  }
  factory->create()->generate(grid, config);
  return "prs_generator of the pin, one port";
}

struct pucch_entry {
  unsigned start_symbol = 0;
  unsigned symbols      = 0;
  unsigned first_block  = 0;
  unsigned blocks       = 0;
  unsigned n_id_0       = 0;
};

pucch_entry pucch_of(const json& made, const carrier& cell)
{
  const std::string where = "the configuration of pucch_dmrs";
  unsigned          format = count_of(made, "format", where, 4);
  if (format == 0) {
    throw input_error("PUCCH format 0 carries no DM-RS: it is refused as a pilot source");
  }
  if (format != 2) {
    throw input_error(where + ": the staged entry is PUCCH format 2; format " + std::to_string(format) +
                      " is accepted as an entry by the source module and is not staged by this step");
  }
  if (text_of(made, "group_hopping", where) != "neither" || !member(made, "second_hop_prb", where).is_null()) {
    throw input_error(where + ": the staged entry hops neither in its group nor in frequency");
  }
  pucch_entry entry;
  entry.start_symbol = count_of(made, "start_symbol_index", where, SYMBOLS - 1);
  entry.symbols      = count_of(made, "nof_symbols", where, 2);
  entry.first_block  = count_of(made, "starting_prb", where, 274);
  entry.blocks       = count_of(made, "nof_prb", where, 16);
  entry.n_id_0       = count_of(made, "n_id_0", where, 65535);
  if (entry.symbols == 0 || entry.blocks == 0 || entry.start_symbol + entry.symbols > SYMBOLS ||
      entry.first_block + entry.blocks > cell.grid_rb) {
    throw input_error(where + ": the symbols leave the slot or the blocks leave the grid");
  }
  return entry;
}

/// The reference of PUCCH format 2, from the pseudo-random generator of the pin: the initial state,
/// the advance and the amplitude of dmrs_pucch_estimator_format2 of the pin (TS 38.211 6.4.1.3.2).
std::string map_pucch(ocudu::resource_grid_writer& grid, const pin_factories& pin, const carrier& cell, unsigned slot,
                      const json& made)
{
  pucch_entry entry = pucch_of(made, cell);
  auto        prg   = pin.prg->create();
  if (!prg) {
    throw std::runtime_error("the pseudo-random generator of the pin could not be created");
  }
  std::vector<ocudu::cf_t> sequence(entry.blocks * PUCCH_F2_DMRS);
  for (unsigned symbol = entry.start_symbol; symbol != entry.start_symbol + entry.symbols; ++symbol) {
    std::uint64_t n_id   = entry.n_id_0;
    std::uint64_t state  = ((static_cast<std::uint64_t>(SYMBOLS) * slot + symbol + 1) * (2 * n_id + 1) * (1ULL << 17) +
                            2 * n_id) % (1ULL << 31);
    prg->init(static_cast<unsigned>(state));
    prg->advance(entry.first_block * PUCCH_F2_DMRS * 2);
    prg->generate(ocudu::span<ocudu::cf_t>(sequence), static_cast<float>(M_SQRT1_2));
    for (unsigned index = 0; index != sequence.size(); ++index) {
      unsigned subcarrier = RE_PER_RB * (entry.first_block + index / PUCCH_F2_DMRS) + 3 * (index % PUCCH_F2_DMRS) + 1;
      grid.put(0, symbol, subcarrier, ocudu::span<const ocudu::cf_t>(&sequence[index], 1));
    }
  }
  return "the pseudo-random generator of the pin, with the initial state, the advance and the amplitude of "
         "dmrs_pucch_estimator_format2 of the pin: the pin holds no PUCCH generator";
}

/// The unity proof of the PUCCH reference: the transmit grid on every receive port, without noise,
/// through the DM-RS estimator of the pin's PUCCH receiver.
json prove_pucch(const pin_factories& pin, const carrier& cell, unsigned slot, const json& made,
                 const std::vector<cf32>& x)
{
  pucch_entry entry = pucch_of(made, cell);
  auto        lpg   = ocudu::create_low_papr_sequence_generator_sw_factory();
  auto        lpc   = ocudu::create_low_papr_sequence_collection_sw_factory(lpg);
  auto        dft   = ocudu::create_dft_processor_factory_generic();
  auto        ta    = dft ? ocudu::create_time_alignment_estimator_dft_factory(dft) : nullptr;
  auto        port  = ta ? ocudu::create_port_channel_estimator_factory_sw(ta) : nullptr;
  auto factory      = (lpg && lpc && port) ? ocudu::create_dmrs_pucch_estimator_factory_sw(pin.prg, lpc, lpg, port) : nullptr;
  if (!factory) {
    throw std::runtime_error("the PUCCH DM-RS estimator factory of the pin could not be created");
  }
  auto estimator = factory->create();
  auto grid      = pin.grid->create(cell.rx_ports, SYMBOLS, cell.subcarriers());
  if (!estimator || !grid) {
    throw std::runtime_error("the PUCCH DM-RS estimator or a grid of the pin could not be created");
  }
  grid->set_all_zero();
  for (unsigned plane = 0; plane != cell.rx_ports; ++plane) {
    for (unsigned symbol = 0; symbol != SYMBOLS; ++symbol) {
      grid->get_writer().put(plane, symbol, 0,
                             ocudu::span<const ocudu::cf_t>(&x[symbol * cell.subcarriers()], cell.subcarriers()));
    }
  }
  ocudu::dmrs_pucch_estimator::format2_configuration config;
  config.slot               = cell.slot(0, slot);
  config.cp                 = ocudu::cyclic_prefix::NORMAL;
  config.group_hopping      = ocudu::pucch_group_hopping::NEITHER;
  config.start_symbol_index = entry.start_symbol;
  config.nof_symbols        = entry.symbols;
  config.starting_prb       = entry.first_block;
  config.second_hop_prb     = std::nullopt;
  config.nof_prb            = entry.blocks;
  config.n_id_0             = entry.n_id_0;
  for (unsigned plane = 0; plane != cell.rx_ports; ++plane) {
    config.ports.push_back(static_cast<uint8_t>(plane));
  }
  ocudu::channel_estimate::channel_estimate_dimensions dims;
  dims.nof_prb       = cell.grid_rb;
  dims.nof_symbols   = SYMBOLS;
  dims.nof_rx_ports  = cell.rx_ports;
  dims.nof_tx_layers = 1;
  ocudu::channel_estimate estimate(dims);
  estimator->estimate(estimate, grid->get_reader(), config);
  double largest = 0.0, alignment = 0.0;
  json   ports = json::array();
  bool   finite = true;
  for (unsigned plane = 0; plane != cell.rx_ports; ++plane) {
    double here = 0.0;
    for (unsigned symbol = entry.start_symbol; symbol != entry.start_symbol + entry.symbols; ++symbol) {
      ocudu::span<const ocudu::cbf16_t> values = estimate.get_symbol_ch_estimate(symbol, plane, 0);
      for (unsigned k = RE_PER_RB * entry.first_block; k != RE_PER_RB * (entry.first_block + entry.blocks); ++k) {
        ocudu::cf_t value = ocudu::to_cf(values[k]);
        finite            = finite && std::isfinite(value.real()) && std::isfinite(value.imag());
        here              = std::max(here, static_cast<double>(std::abs(value - ocudu::cf_t(1.0F, 0.0F))));
      }
    }
    double seconds = estimate.get_time_alignment(plane, 0).to_seconds();
    largest        = std::max(largest, here);
    alignment      = std::max(alignment, std::abs(seconds));
    ports.push_back({{"port", plane},
                     {"largest_difference_to_one", here},
                     {"rsrp", estimate.get_rsrp(plane, 0)},
                     {"epre", estimate.get_epre(plane)},
                     {"noise_variance", estimate.get_noise_variance(plane)},
                     {"time_alignment_s", seconds}});
  }
  // One sample of the largest FFT of the numerology bounds what the estimator can resolve of a delay.
  double sample_s = 1.0 / (4096.0 * 1000.0 * cell.scs_khz);
  bool   passed   = finite && largest <= UNITY_TOLERANCE && alignment <= sample_s;
  return {{"passed", passed},
          {"estimator", "dmrs_pucch_estimator of the pin, format 2: the DM-RS estimator of its PUCCH receiver"},
          {"channel", "unity: the transmit grid on every receive port, without noise"},
          {"rx_ports", cell.rx_ports},
          {"largest_difference_to_one", largest},
          {"tolerance", UNITY_TOLERANCE},
          {"largest_time_alignment_s", alignment},
          {"time_alignment_bound_s", sample_s},
          {"ports", ports},
          {"reason", passed ? json(nullptr)
                            : json(!finite ? "the estimate is not finite"
                                           : largest > UNITY_TOLERANCE
                                                 ? "the estimated channel differs from one beyond the tolerance"
                                                 : "the estimator reports a time alignment on a channel without delay")}};
}

// ---------------------------------------------------------------- one occasion
struct occasion {
  std::vector<cf32> x;
  std::string       generator;
  std::string       mask_sha256;
  unsigned          elements = 0;
  std::vector<unsigned> symbols;
};

occasion generate(const pin_factories& pin, const carrier& cell, const std::string& source, unsigned slot,
                  const json& made)
{
  if (slot >= cell.slots_per_frame()) {
    throw input_error("the slot " + std::to_string(slot) + " of " + source + " is no slot of a frame");
  }
  auto grid = pin.grid->create(1, SYMBOLS, cell.subcarriers());
  if (!grid) {
    throw std::runtime_error("the resource grid factory of the pin returned no grid");
  }
  grid->set_all_zero();
  occasion found;
  if (source == "ssb") {
    found.generator = map_ssb(grid->get_writer(), pin, cell, slot, made);
  } else if (source == "pdsch_dmrs") {
    found.generator = map_pdsch(grid->get_writer(), pin, cell, slot, made);
  } else if (source == "pdcch_dmrs") {
    found.generator = map_pdcch(grid->get_writer(), pin, cell, slot, made);
  } else if (source == "csi_rs") {
    found.generator = map_csi_rs(grid->get_writer(), pin, cell, slot, made);
  } else if (source == "prs") {
    found.generator = map_prs(grid->get_writer(), pin, cell, slot, made);
  } else if (source == "pucch_dmrs") {
    found.generator = map_pucch(grid->get_writer(), pin, cell, slot, made);
  } else {
    throw input_error("unknown source " + source + ": this tool writes ssb, pdsch_dmrs, pdcch_dmrs, pucch_dmrs, csi_rs "
                      "and prs");
  }
  found.x.assign(static_cast<std::size_t>(SYMBOLS) * cell.subcarriers(), cf32(0.0F, 0.0F));
  std::string lines;
  for (unsigned symbol = 0; symbol != SYMBOLS; ++symbol) {
    cf32* row = &found.x[static_cast<std::size_t>(symbol) * cell.subcarriers()];
    grid->get_reader().get(ocudu::span<ocudu::cf_t>(row, cell.subcarriers()), 0, symbol, 0);
    bool any = false;
    for (unsigned k = 0; k != cell.subcarriers(); ++k) {
      if (!std::isfinite(row[k].real()) || !std::isfinite(row[k].imag())) {
        throw std::runtime_error("the generator of " + source + " wrote a value that is not finite");
      }
      if (row[k].real() != 0.0F || row[k].imag() != 0.0F) {
        lines += std::to_string(symbol) + ":" + std::to_string(k) + "\n";
        ++found.elements;
        any = true;
      }
    }
    if (any) {
      found.symbols.push_back(symbol);
    }
  }
  if (found.elements == 0) {
    throw std::runtime_error("the generator of " + source + " filled no element: a reference of zero power is refused");
  }
  found.mask_sha256 = sha256_hex(lines.data(), lines.size());
  return found;
}

json file_entry(const std::string& directory, const std::string& name, const std::vector<cf32>& values)
{
  write_file(directory + "/" + name, values.data(), values.size() * sizeof(cf32));
  return {{"file", name},
          {"sha256", sha256_hex(values.data(), values.size() * sizeof(cf32))},
          {"bytes", values.size() * sizeof(cf32)}};
}

int run_config(const std::string& config_path, const std::string& directory)
{
  std::string raw = read_file(config_path, "the configuration");
  json        config;
  try {
    config = json::parse(raw);
  } catch (const json::exception& error) {
    throw input_error(std::string("the configuration is not valid JSON: ") + error.what());
  }
  if (text_of(config, "schema", "the configuration") != CONFIG_SCHEMA) {
    throw input_error(std::string("the configuration is no ") + CONFIG_SCHEMA + " object");
  }
  if (!is_directory(directory)) {
    throw input_error(directory + " is no directory");
  }
  if (exists(directory + "/" + REPORT_FILE)) {
    throw input_error(directory + " holds a report already: a fixture is never overwritten");
  }
  carrier cell;
  cell.scs_khz  = count_of(config, "scs_khz", "the configuration", 120);
  cell.grid_rb  = count_of(config, "grid_size_rb", "the configuration", 275);
  cell.rx_ports = count_of(config, "rx_ports", "the configuration", 16);
  if ((cell.scs_khz != 15 && cell.scs_khz != 30 && cell.scs_khz != 60 && cell.scs_khz != 120) || cell.grid_rb == 0 ||
      cell.rx_ports == 0) {
    throw input_error("the configuration names a subcarrier spacing of 15, 30, 60 or 120 kHz, a grid and receive ports");
  }
  const json  sources = member(config, "sources", "the configuration");
  if (!sources.is_array() || sources.empty()) {
    throw input_error("the configuration lists its sources");
  }
  pin_factories pin;
  json          made = json::array();
  for (const json& item : sources) {
    std::string source = text_of(item, "source", "a source of the configuration");
    const json  slots  = member(item, "slots", "the source " + source);
    const json  entry  = member(item, "configuration", "the source " + source);
    if (!slots.is_array() || slots.empty()) {
      throw input_error("the source " + source + " lists the slots of a frame in which an occasion lies");
    }
    json occasions = json::array();
    for (const json& value : slots) {
      if (!value.is_number_integer() || value.get<long long>() < 0) {
        throw input_error("a slot of the source " + source + " is no slot of a frame");
      }
      unsigned slot  = value.get<unsigned>();
      occasion found = generate(pin, cell, source, slot, entry);
      char     name[96];
      std::snprintf(name, sizeof(name), "x_%s_slot%02u.c64", source.c_str(), slot);
      json one = {{"slot", slot},
                  {"x", file_entry(directory, name, found.x)},
                  {"shape", {SYMBOLS, cell.subcarriers()}},
                  {"mask", {{"sha256", found.mask_sha256}, {"elements", found.elements}, {"symbols", found.symbols},
                            {"what", "the elements that the generator filled, as \"symbol:subcarrier\" lines in the "
                                     "order of the grid"}}},
                  {"unity", nullptr}};
      if (source == "pucch_dmrs") {
        one["unity"] = prove_pucch(pin, cell, slot, entry, found.x);
      }
      occasions.push_back(one);
      if (occasions.size() == 1) {
        made.push_back({{"source", source}, {"generator", found.generator}, {"configuration", entry}});
      }
    }
    made.back()["occasions"] = occasions;
  }
  json report = {{"schema", NATIVE_SCHEMA},
                 {"config_sha256", sha256_hex(raw.data(), raw.size())},
                 {"cell", config.value("cell", json(nullptr))},
                 {"carrier", {{"scs_khz", cell.scs_khz}, {"grid_size_rb", cell.grid_rb}, {"subcarriers", cell.subcarriers()}}},
                 {"rx_ports", cell.rx_ports},
                 {"storage", "complex bf16 in the pinned resource grid, widened without change"},
                 {"written_by", "the generators of the pinned source, on the CPU: no device was asked for"},
                 {"sources", made}};
  std::string text = report.dump(2) + "\n";
  write_file(directory + "/" + REPORT_FILE, text.data(), text.size());
  bool passed = true;
  for (const json& item : made) {
    for (const json& one : item.at("occasions")) {
      if (!one.at("unity").is_null() && !one.at("unity").at("passed").get<bool>()) {
        passed = false;
        std::cout << "source_fixture: the unity proof of " << item.at("source").get<std::string>() << " failed: "
                  << one.at("unity").at("reason").get<std::string>() << "\n";
      }
    }
  }
  std::cout << "source_fixture: " << made.size() << " source(s) written to " << directory << "\n";
  return passed ? 0 : 1;
}

// ---------------------------------------------------------------- self-test
json builtin(const std::string& source, unsigned grid_rb)
{
  unsigned wide = 4 * (grid_rb / 4);
  if (source == "ssb") {
    unsigned first = RE_PER_RB * ((grid_rb - 20) / 2);
    return {{"phys_cell_id", 1}, {"beta_pss", "dB_0"}, {"ssb_idx", 0}, {"L_max", 8}, {"ssb_first_subcarrier", first},
            {"ssb_first_symbol", 2}};
  }
  if (source == "pdsch_dmrs") {
    return {{"reference_point_k_rb", 0}, {"type", "type1"}, {"scrambling_id", 1}, {"n_scid", 0},
            {"amplitude", 1.4125375446227544}, {"symbols_mask", {2, 11}}, {"rb_mask", {0, grid_rb}}};
  }
  if (source == "pdcch_dmrs") {
    return {{"reference_point_k_rb", 0}, {"rb_mask", {0, 24}}, {"start_symbol_index", 0}, {"duration", 2}, {"n_id", 1},
            {"amplitude", 1.0}};
  }
  if (source == "csi_rs") {
    return {{"start_rb", 0}, {"nof_rb", wide}, {"csi_rs_mapping_table_row", 1}, {"freq_allocation_ref_idx", {0}},
            {"symbol_l0", 4}, {"symbol_l1", 0}, {"cdm", "no_cdm"}, {"freq_density", "three"}, {"scrambling_id", 1},
            {"amplitude", 1.0}};
  }
  if (source == "prs") {
    return {{"n_id_prs", 1}, {"comb_size", 2}, {"comb_offset", 0}, {"duration", 2}, {"start_symbol", 2}, {"prb_start", 0},
            {"freq_alloc", {0, wide}}, {"power_offset_dB", 0.0}};
  }
  return {{"format", 2}, {"group_hopping", "neither"}, {"start_symbol_index", 12}, {"nof_symbols", 2}, {"starting_prb", 0},
          {"second_hop_prb", nullptr}, {"nof_prb", 1}, {"n_id_0", 1}};
}

int self_test()
{
  unsigned failures = 0;
  auto check = [&failures](bool passed, const std::string& what) {
    std::cout << (passed ? "PASS  " : "FAIL  ") << what << "\n";
    failures += passed ? 0 : 1;
  };
  pin_factories pin;
  for (unsigned grid_rb : {51U, 273U}) {
    carrier cell;
    cell.grid_rb  = grid_rb;
    cell.rx_ports = 4;
    unsigned wide = 4 * (grid_rb / 4);
    struct wanted {
      const char* source;
      unsigned    slot;
      unsigned    elements;
    };
    const wanted list[] = {{"ssb", 0, 127 + 127 + 144},        {"pdcch_dmrs", 1, 2 * 24 * 3},
                           {"pdsch_dmrs", 2, 2 * 6 * grid_rb}, {"csi_rs", 3, 3 * wide},
                           {"prs", 4, 2 * 6 * wide},           {"pucch_dmrs", 8, 2 * 4}};
    for (const wanted& item : list) {
      json     entry = builtin(item.source, grid_rb);
      occasion first = generate(pin, cell, item.source, item.slot, entry);
      check(first.elements == item.elements, std::string(item.source) + " at " + std::to_string(grid_rb) + " blocks fills " +
                                                 std::to_string(first.elements) + " elements, expected " +
                                                 std::to_string(item.elements));
      occasion again = generate(pin, cell, item.source, item.slot, entry);
      check(again.x == first.x, std::string(item.source) + " at " + std::to_string(grid_rb) +
                                    " blocks: a second call writes the same grid");
      occasion later   = generate(pin, cell, item.source, item.slot + 10, entry);
      bool     changes = std::string(item.source) != "ssb";
      check(later.mask_sha256 == first.mask_sha256 && (later.x != first.x) == changes,
            std::string(item.source) + " at " + std::to_string(grid_rb) + " blocks: ten slots later the mask is the same " +
                "and the values " + (changes ? "differ, as the initial state of its sequence reads the slot" :
                                               "are the same, as no sequence of the block reads the slot"));
      if (std::string(item.source) == "pucch_dmrs") {
        json proof = prove_pucch(pin, cell, item.slot, entry, first.x);
        check(proof.at("passed").get<bool>(),
              "pucch_dmrs at " + std::to_string(grid_rb) + " blocks: on the unity channel the estimator of the pin "
              "returns one within " + std::to_string(proof.at("largest_difference_to_one").get<double>()));
        // A reference written for another identity is no reference of this entry: the proof must fail.
        json other      = entry;
        other["n_id_0"] = 2;
        occasion wrong  = generate(pin, cell, item.source, item.slot, other);
        check(!prove_pucch(pin, cell, item.slot, entry, wrong.x).at("passed").get<bool>(),
              "pucch_dmrs at " + std::to_string(grid_rb) + " blocks: the reference of another identity fails the proof");
      }
    }
    json zero       = builtin("pucch_dmrs", grid_rb);
    zero["format"]  = 0;
    bool was_refused = false;
    try {
      generate(pin, cell, "pucch_dmrs", 8, zero);
    } catch (const input_error&) {
      was_refused = true;
    }
    check(was_refused, "PUCCH format 0 at " + std::to_string(grid_rb) + " blocks is refused: it carries no DM-RS");
  }
  std::cout << (failures == 0 ? "source_fixture self-test: all checks passed\n"
                              : "source_fixture self-test: " + std::to_string(failures) + " check(s) failed\n");
  return failures == 0 ? 0 : 1;
}

void usage(std::ostream& stream)
{
  stream << "usage: source_fixture --config FILE --output-dir DIR\n"
            "       source_fixture --self-test\n";
}

} // namespace

int main(int argc, char** argv)
{
  std::string config, directory;
  bool        test = false;
  for (int index = 1; index < argc; ++index) {
    std::string word = argv[index];
    if (word == "--help") {
      usage(std::cout);
      return 0;
    }
    if (word == "--self-test") {
      test = true;
    } else if (word == "--config" && index + 1 < argc) {
      config = argv[++index];
    } else if (word == "--output-dir" && index + 1 < argc) {
      directory = argv[++index];
    } else {
      usage(std::cerr);
      return 2;
    }
  }
  try {
    // The loggers of the pin write to no sink of this tool.
    ocudulog::init();
    if (test) {
      return self_test();
    }
    if (config.empty() || directory.empty()) {
      usage(std::cerr);
      return 2;
    }
    return run_config(config, directory);
  } catch (const input_error& error) {
    std::cerr << "source_fixture: " << error.what() << "\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "source_fixture: " << error.what() << "\n";
    return 3;
  }
}
