// The timed runner of workshop step I-10: the PUSCH pipeline of the pinned Aerial Framework, called at the
// release times of an offered schedule.
//
// The pipeline is ran::pusch::PuschPipeline of the pin, composed as its own benchmark pusch_pipeline_bench
// composes it: the engine of the inner receiver, then the derate matcher, the LDPC decoder and the CRC of its
// runtime. The boundary of a call is the one of that benchmark: the call of execute with the synchronization
// of its stream, from the received grid on the device to the CRC and the payload on the device, after
// configure_io and the warm-up calls, which are no samples. Nothing of the Framework's driver, of its task
// scheduler, of a fronthaul or of an emulator executes here: a row of this tool carries the label call_timed
// beside tv_direct, and it supports no slot timing of the Framework's runtime.
//
// Two workloads:
//   vector   the reference vector of the pin, read by the helper of its benchmark (PuschPipelineRunner)
//   grant    a grant of the study: one pipeline object for each uplink slot index, each constructed with
//            RAN_TRT_ENGINE_PATH set to the engine of its slot, the parameters of the outer receiver formed
//            from the grant, and the grids of an entry held on the device in half precision
//
// This directory is added to a copy of the pinned tree by a recorded patch, with one add_subdirectory line.
// No source file of the Framework is changed. ASCII only.
//
//   ws_pusch_runner --workload vector --mode stream|graph --schedule FILE --lines FILE --summary FILE
//                   [--vector FILE] [--warmup N]
//   ws_pusch_runner --workload grant --mode stream|graph --schedule FILE --lines FILE --summary FILE
//                   --parameters FILE --engines FILE --grids FILE --payload FILE [--warmup N]
//
// The files of the workload grant hold "name value" per line: the parameters that the stimulus record names
// under receiver.runtime with n_prb, the engine file of each slot index, and the grid file of each grid
// number of the schedule. The vector workload reads its engine where the module of the pin reads it: the
// file that RAN_TRT_ENGINE_PATH names.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <driver_types.h>

#include <gsl-lite/gsl-lite.hpp>

#include <cuda_runtime_api.h>

#include "aerial_tv/aerial_tv_utils.hpp"
#include "aerial_tv/cuphy_pusch_tv.hpp"
#include "ldpc/derate_match_params.hpp"
#include "ldpc/ldpc_params.hpp"
#include "ldpc/outer_rx_params.hpp"
#include "memory/unique_ptr_utils.hpp"
#include "pipeline/imodule_factory.hpp"
#include "pipeline/types.hpp"
#include "pusch/pusch_defines.hpp"
#include "pusch/pusch_module_factories.hpp"
#include "pusch/pusch_pipeline.hpp"
#include "pusch_pipeline_runner.hpp"
#include "pusch_test_utils.hpp"
#include "ran_common.hpp"
#include "tensor/data_types.hpp"
#include "tensor/tensor_info.hpp"
#include "utils/cuda_stream.hpp"
#include "ws_schedule.hpp"

namespace {

namespace pipeline = framework::pipeline;
namespace tensor   = framework::tensor;
using framework::utils::CudaStream;

constexpr std::int64_t SPIN_NS = 200000; // sleep to 200 us before a release, then read the clock until it

std::int64_t now_ns()
{
  timespec value{};
  clock_gettime(CLOCK_MONOTONIC, &value);
  return static_cast<std::int64_t>(value.tv_sec) * 1000000000LL + value.tv_nsec;
}

void wait_until(std::int64_t t_ns)
{
  if (t_ns - now_ns() > SPIN_NS) {
    const std::int64_t wake = t_ns - SPIN_NS;
    timespec           until{};
    until.tv_sec  = static_cast<time_t>(wake / 1000000000LL);
    until.tv_nsec = static_cast<long>(wake % 1000000000LL);
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr);
  }
  while (now_ns() < t_ns) {
  }
}

void cuda(cudaError_t status, const char* what)
{
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

std::vector<std::uint8_t> read_bytes(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot read " + path);
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// "name value" per line: the parameters of the outer receiver of one grant, and the file of each engine and grid.
std::map<std::string, std::string> read_pairs(const std::string& path)
{
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot read " + path);
  }
  std::map<std::string, std::string> made;
  std::string                        name;
  std::string                        value;
  while (in >> name >> value) {
    made[name] = value;
  }
  return made;
}

std::uint64_t number(const std::map<std::string, std::string>& pairs, const std::string& name)
{
  const auto found = pairs.find(name);
  if (found == pairs.end()) {
    throw std::runtime_error("the parameters name no " + name);
  }
  return std::stoull(found->second);
}

// What a call left on the device, read after its completion mark and outside its sample.
bool crc_passed(const std::vector<pipeline::PortInfo>& outputs)
{
  std::uint32_t crc = 1;
  cuda(cudaMemcpy(&crc, outputs.at(2).tensors.at(0).device_ptr, sizeof(crc), cudaMemcpyDeviceToHost),
       "the CRC of a block could not be read");
  return crc == 0;
}

std::vector<std::uint8_t> payload_of(const std::vector<pipeline::PortInfo>& outputs, std::size_t bytes)
{
  std::vector<std::uint8_t> made(bytes);
  cuda(cudaMemcpy(made.data(), outputs.at(3).tensors.at(0).device_ptr, bytes, cudaMemcpyDeviceToHost),
       "the payload of a block could not be read");
  return made;
}

bool same_bytes(const std::vector<std::uint8_t>& got, const std::vector<std::uint8_t>& want, std::size_t bytes)
{
  return got.size() >= bytes && want.size() >= bytes && std::equal(got.begin(), got.begin() + bytes, want.begin());
}

struct options {
  std::map<std::string, std::string> values;
  [[nodiscard]] std::string          get(const std::string& name, const std::string& fallback = "") const
  {
    const auto found = values.find(name);
    return found == values.end() ? fallback : found->second;
  }
  [[nodiscard]] std::string need(const std::string& name) const
  {
    const auto found = values.find(name);
    if (found == values.end()) {
      throw std::runtime_error("the option --" + name + " is required");
    }
    return found->second;
  }
};

struct outcome {
  ws::counts  found;
  bool        first_payload_equal = false;
  bool        last_payload_equal  = false;
  std::size_t payload_bytes       = 0;
  std::string engine;
};

// The reference vector of the pin through the helper of its benchmark.
outcome run_vector(const options& opts, pipeline::ExecutionMode mode, const std::vector<ws::release>& schedule,
                   std::ofstream& lines, std::size_t warmup)
{
  const std::string path =
      opts.get("vector", (std::filesystem::path{TEST_VECTOR_PATH} / ran::aerial_tv::TEST_HDF5_FILES[1]).string());
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("the reference vector " + path + " is not on this host: fetch the large-file objects of "
                             "the pinned tree");
  }
  const CudaStream               stream;
  ran::pusch::PuschPipelineRunner runner{path, mode};
  runner.configure(stream);
  runner.warmup(stream.get());
  for (std::size_t index = 0; index != warmup; ++index) {
    runner.execute_once(stream);
    if (!stream.synchronize()) {
      throw std::runtime_error("the stream did not synchronize during the warm-up");
    }
  }
  const auto&       vector   = runner.get_test_vector();
  const auto        outer    = ran::aerial_tv::to_pusch_outer_rx_params(vector);
  const std::size_t bytes    = outer[0].ldpc_params().transport_block_size() / 8U;
  const auto        expected = vector.read_array<std::uint8_t>("tb_payload").data;
  outcome           made;
  made.payload_bytes = bytes;
  const char* engine = std::getenv("RAN_TRT_ENGINE_PATH");
  made.engine        = engine != nullptr ? engine : "";
  const std::int64_t origin = now_ns() + 20000000LL;
  made.found = ws::run(
      schedule, origin, now_ns, wait_until,
      [&](const ws::release&) {
        runner.execute_once(stream);
        if (!stream.synchronize()) {
          throw std::runtime_error("the stream did not synchronize after a call");
        }
      },
      [&](const ws::release& item) {
        const bool ok = crc_passed(runner.get_external_outputs());
        if (item.index == 0 || item.index + 1 == schedule.size()) {
          const bool equal = same_bytes(payload_of(runner.get_external_outputs(), bytes), expected, bytes);
          (item.index == 0 ? made.first_payload_equal : made.last_payload_equal) = equal;
          if (schedule.size() == 1) {
            made.last_payload_equal = equal;
          }
        }
        return ok;
      },
      [&](const ws::call& call) { lines << ws::line(call) << "\n"; });
  return made;
}

// One pipeline object of one uplink slot index of the grant, with its input buffer and its outputs.
struct slot_pipeline {
  std::unique_ptr<ran::pusch::PuschModuleFactory>    factory;
  std::unique_ptr<ran::pusch::PuschPipeline>         pipeline;
  framework::memory::UniqueDevicePtr<std::byte>      input;
  std::vector<pipeline::PortInfo>                    inputs;
  std::vector<pipeline::PortInfo>                    outputs;
};

// A grant of the study: the parameters of the outer receiver are formed here, from the grant, and no vector
// of cuPHY is written.
outcome run_grant(const options& opts, pipeline::ExecutionMode mode, const std::vector<ws::release>& schedule,
                  std::ofstream& lines, std::size_t warmup)
{
  const auto parameters = read_pairs(opts.need("parameters"));
  const auto engines    = read_pairs(opts.need("engines"));
  const auto grids      = read_pairs(opts.need("grids"));
  const auto expected   = read_bytes(opts.need("payload"));

  ws::grant_shape shape;
  shape.layers   = static_cast<std::uint32_t>(number(parameters, "num_layers"));
  shape.rx_ports = static_cast<std::uint32_t>(number(parameters, "rx_ports"));
  shape.prbs     = static_cast<std::uint32_t>(number(parameters, "n_prb"));
  shape.qam_bits = static_cast<std::uint32_t>(number(parameters, "mod_order"));
  ws::runtime_limits limits;
  limits.max_ul_layers = ran::common::MAX_UL_LAYERS;
  limits.max_antennas  = ran::common::MAX_ANTENNAS;
  limits.num_prbs      = ran::common::NUM_PRBS_SUPPORTED;
  limits.max_qam_bits  = ran::common::MAX_QAM_BITS;
  const std::string refused = ws::refusal(shape, limits);
  if (!refused.empty()) {
    throw std::runtime_error("the grant is refused before a launch: " + refused);
  }

  const ran::common::PhyParams phy{.num_rx_ant    = static_cast<std::uint16_t>(shape.rx_ports),
                                   .cyclic_prefix = ran::common::CYCLIC_PREFIX_NORMAL,
                                   .bandwidth     = ran::common::BANDWIDTH_SUPPORTED_MHZ,
                                   .num_prb       = shape.prbs};
  const tensor::TensorInfo grid_info{tensor::NvDataType::TensorR16F,
                                     {phy.num_rx_ant, ran::common::OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX,
                                      static_cast<std::size_t>(phy.num_prb) * ran::common::NUM_SUBCARRIERS_PER_PRB,
                                      ran::common::REAL_IMAG_INTERLEAVED}};
  const std::size_t grid_bytes = grid_info.get_total_elements() * 2U;

  const ran::ldpc::LdpcParams ldpc(static_cast<std::uint32_t>(number(parameters, "tb_size_bits")),
                                   static_cast<float>(number(parameters, "code_rate_x1024")) / 1024.0F,
                                   static_cast<std::uint32_t>(number(parameters, "rate_matching_length")),
                                   static_cast<std::uint8_t>(number(parameters, "rv")));
  const ran::ldpc::DerateMatchParams derate{
      .mod_order               = static_cast<ran::ldpc::ModulationOrder>(shape.qam_bits),
      .n_dmrs_cdm_grps_no_data = static_cast<std::uint8_t>(number(parameters, "n_dmrs_cdm_grps_no_data")),
      .ndi                     = static_cast<ran::ldpc::NewDataIndicator>(number(parameters, "ndi")),
      .num_layers              = shape.layers,
      .user_group_idx          = 0,
      .num_ue_grp_layers       = shape.layers,
      .layer_map               = {0},
      .scrambling_init         = static_cast<std::uint32_t>(number(parameters, "scrambling_init"))};
  const std::vector<ran::ldpc::SingleTbPuschOuterRxParams> blocks{ran::ldpc::SingleTbPuschOuterRxParams{ldpc, derate}};
  const std::vector<std::uint16_t>                         users{0};
  const std::size_t bytes = ldpc.transport_block_size() / 8U;

  const CudaStream stream;
  // The grids of the entry, held on the device in half precision.
  std::vector<framework::memory::UniqueDevicePtr<std::byte>> held;
  std::uint32_t                                                count = 0;
  for (const ws::release& item : schedule) {
    count = std::max(count, item.grid + 1);
  }
  for (std::uint32_t index = 0; index != count; ++index) {
    const auto found = grids.find(std::to_string(index));
    if (found == grids.end()) {
      throw std::runtime_error("the schedule reads the grid " + std::to_string(index) + ", which the list of grids "
                               "does not name");
    }
    const auto data = read_bytes(found->second);
    if (data.size() != grid_bytes) {
      throw std::runtime_error(found->second + " holds " + std::to_string(data.size()) + " bytes, and a grid of this "
                               "cell " + std::to_string(grid_bytes));
    }
    held.push_back(framework::memory::make_unique_device<std::byte>(grid_bytes));
    cuda(cudaMemcpy(held.back().get(), data.data(), grid_bytes, cudaMemcpyHostToDevice), "a grid was not copied to "
         "the device");
  }

  // One pipeline object for each uplink slot index: the module reads RAN_TRT_ENGINE_PATH when it is constructed.
  std::map<std::uint32_t, slot_pipeline> by_slot;
  outcome                                made;
  made.payload_bytes = bytes;
  for (const ws::release& item : schedule) {
    if (by_slot.count(item.slot) != 0) {
      continue;
    }
    const auto engine = engines.find(std::to_string(item.slot));
    if (engine == engines.end()) {
      throw std::runtime_error("the slot index " + std::to_string(item.slot) + " has no engine: the slot number is a "
                               "constant of an engine at compile time");
    }
    setenv("RAN_TRT_ENGINE_PATH", engine->second.c_str(), 1);
    made.engine += (made.engine.empty() ? "" : " ") + engine->second;
    slot_pipeline one;
    one.factory = std::make_unique<ran::pusch::PuschModuleFactory>();
    const auto spec =
        ran::pusch::create_pusch_pipeline_spec("ws_slot_" + std::to_string(item.slot), phy, mode);
    one.pipeline = std::make_unique<ran::pusch::PuschPipeline>(
        "pusch_pipeline", gsl_lite::not_null<pipeline::IModuleFactory*>(one.factory.get()), spec);
    one.pipeline->setup();
    one.input = framework::memory::make_unique_device<std::byte>(grid_bytes);
    const pipeline::DeviceTensor grid{.device_ptr = one.input.get(), .tensor_info = grid_info};
    one.inputs  = {pipeline::PortInfo{.name = "xtf", .tensors = {grid}}};
    one.outputs.resize(ran::pusch::NUM_EXTERNAL_OUTPUTS);
    cuda(cudaMemcpy(one.input.get(), held.at(item.grid).get(), grid_bytes, cudaMemcpyDeviceToDevice),
         "the first grid of a slot was not placed");
    pipeline::DynamicParams            params{};
    const ran::pusch::PuschDynamicParams input{.inner_rx_params = {},
                                               .outer_rx_params = ran::ldpc::PuschOuterRxParams{blocks, users}};
    params.module_specific_params = input;
    one.pipeline->configure_io(params, one.inputs, one.outputs, stream.get());
    one.pipeline->warmup(stream.get());
    if (!stream.synchronize()) {
      throw std::runtime_error("the stream did not synchronize after configure_io");
    }
    const auto execute = [&](slot_pipeline& which) {
      if (mode == pipeline::ExecutionMode::Stream) {
        which.pipeline->execute_stream(stream.get());
      } else {
        which.pipeline->execute_graph(stream.get());
      }
      if (!stream.synchronize()) {
        throw std::runtime_error("the stream did not synchronize after a call");
      }
    };
    for (std::size_t index = 0; index != warmup; ++index) {
      execute(one);
    }
    by_slot.emplace(item.slot, std::move(one));
  }

  const std::int64_t origin = now_ns() + 20000000LL;
  made.found = ws::run(
      schedule, origin, now_ns,
      // The grid of a call is placed in the input of its pipeline before its release: no part of a sample.
      [&](std::int64_t t_ns) {
        wait_until(t_ns);
      },
      [&](const ws::release& item) {
        slot_pipeline& which = by_slot.at(item.slot);
        if (mode == pipeline::ExecutionMode::Stream) {
          which.pipeline->execute_stream(stream.get());
        } else {
          which.pipeline->execute_graph(stream.get());
        }
        if (!stream.synchronize()) {
          throw std::runtime_error("the stream did not synchronize after a call");
        }
      },
      [&](const ws::release& item) {
        slot_pipeline& which = by_slot.at(item.slot);
        const bool     ok    = crc_passed(which.outputs);
        if (item.index == 0 || item.index + 1 == schedule.size()) {
          const bool equal = same_bytes(payload_of(which.outputs, bytes), expected, bytes);
          (item.index == 0 ? made.first_payload_equal : made.last_payload_equal) = equal;
          if (schedule.size() == 1) {
            made.last_payload_equal = equal;
          }
        }
        // The grid of the next call of this slot index, behind the completion mark of this one.
        for (std::size_t next = item.index + 1; next < schedule.size(); ++next) {
          if (schedule[next].slot == item.slot) {
            cuda(cudaMemcpy(which.input.get(), held.at(schedule[next].grid).get(), grid_bytes,
                            cudaMemcpyDeviceToDevice),
                 "the next grid of a slot was not placed");
            break;
          }
        }
        return ok;
      },
      [&](const ws::call& call) { lines << ws::line(call) << "\n"; });
  return made;
}

} // namespace

int main(int argc, char** argv)
{
  options opts;
  for (int index = 1; index + 1 < argc; index += 2) {
    const std::string name = argv[index];
    if (name.rfind("--", 0) != 0) {
      std::cerr << "ws_pusch_runner: an option is --name value\n";
      return 2;
    }
    opts.values[name.substr(2)] = argv[index + 1];
  }
  try {
    const std::string workload  = opts.need("workload");
    const std::string mode_name = opts.get("mode", "stream");
    if (mode_name != "stream" && mode_name != "graph") {
      throw std::runtime_error("the mode is stream or graph");
    }
    const auto mode = mode_name == "stream" ? pipeline::ExecutionMode::Stream : pipeline::ExecutionMode::Graph;
    const std::vector<ws::release> schedule = ws::read_schedule(opts.need("schedule"));
    const std::size_t              warmup   = static_cast<std::size_t>(std::stoul(opts.get("warmup", "10")));
    std::ofstream                  lines(opts.need("lines"));
    if (!lines) {
      throw std::runtime_error("cannot write " + opts.need("lines"));
    }
    outcome made;
    if (workload == "vector") {
      made = run_vector(opts, mode, schedule, lines, warmup);
    } else if (workload == "grant") {
      made = run_grant(opts, mode, schedule, lines, warmup);
    } else {
      throw std::runtime_error("the workload is vector or grant");
    }
    lines.close();
    std::ofstream summary(opts.need("summary"));
    summary << "{\"schema\":\"framework-timed/v1\",\"workload\":\"" << workload << "\",\"mode\":\"" << mode_name
            << "\",\"labels\":[\"tv_direct\",\"call_timed\"],\"warmup_calls\":" << warmup
            << ",\"calls\":" << made.found.calls << ",\"crc_failed\":" << made.found.crc_failed
            << ",\"samples\":" << made.found.samples() << ",\"late\":" << made.found.late
            << ",\"payload_bytes\":" << made.payload_bytes
            << ",\"first_payload_equal\":" << (made.first_payload_equal ? "true" : "false")
            << ",\"last_payload_equal\":" << (made.last_payload_equal ? "true" : "false") << ",\"engine\":\""
            << made.engine << "\",\"boundary\":\"execute and the synchronization of its stream, from the grid on "
            << "the device to the CRC and the payload on the device\"}\n";
    std::cout << "ws_pusch_runner: " << made.found.calls << " calls, " << made.found.crc_failed
              << " with a failed CRC, " << made.found.late << " late\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ws_pusch_runner: " << error.what() << "\n";
    return 1;
  }
}
