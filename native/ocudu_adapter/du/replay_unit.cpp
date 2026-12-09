// The O-DU application unit of the adapter (Sprint 5.1, selector du_grants).
//
// The applications of the pinned source ask one free function for their DU,
// ocudu::create_flexible_o_du_application_unit, and each functional split of the pinned source
// is a library that defines it: the same gnb.cpp is linked against another library for another
// split. The executable of the adapter, du_gnb, is that gnb.cpp, compiled from the pinned source
// as it is, linked against this file in place of the library of the dynamic split.
//
// This unit is the dynamic unit of the pinned source in everything a configuration file can
// name: it registers the same schema with the same functions, validates with the same function
// and builds its DU with the same factory. It differs in one place. When the environment names
// a plan (ISAC_DU_PLAN), the radio unit it makes is the dummy radio unit of the pinned source
// with the ingress of the adapter between it and the upper PHY, and the two parts of the grant
// binding enter where the DU-high and the DU low are made (du_high_wrap.cpp, phy_handoff.cpp).
// Without a plan it makes what the dynamic unit makes, and du_gnb is the gNB of the pinned source.
// With or without a plan the scheduler of du_gnb holds one correction, which the build compiles
// into it from pin/: without it the test UE of a launch is served or is not, by the slot in
// which it was created.
//
// It prints two lines, which a launcher reads: at its start, which split it serves, which
// ingress stands where, and which plan it runs; at its end, where the records of the run are.
//
// ASCII only.

#include "apps/services/worker_manager/worker_manager.h"
#include "apps/units/flexible_o_du/flexible_o_du_application_unit.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_factory.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_translators.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_unit_cli11_schema.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_unit_config.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_unit_config_validator.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_unit_config_yaml_writer.h"
#include "apps/units/flexible_o_du/split_dynamic/dynamic_o_du_unit_logger_registrator.h"
#include "apps/units/flexible_o_du/split_helpers/flexible_o_du_factory.h"
#include "du_runtime.h"
#include "ingress_core.h"
#include "ocudu/ru/dummy/ru_dummy_configuration.h"
#include "ocudu/ru/dummy/ru_dummy_factory.h"
#include "ocudu/support/error_handling.h"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <variant>

namespace isac_du {

namespace {

constexpr const char* SPLIT_MONOLITHIC = "monolithic";

/// The factory of the flexible O-DU with the ingress in front of the dummy radio unit.
class replay_o_du_factory final : public ocudu::flexible_o_du_factory
{
public:
  explicit replay_o_du_factory(const ocudu::dynamic_o_du_unit_config& config_) :
    ocudu::flexible_o_du_factory(ocudu::flexible_o_du_unit_config{
        config_.odu_high_cfg,
        config_.du_low_cfg,
        {std::get<ocudu::ru_dummy_unit_config>(config_.ru_cfg).metrics_cfg.metrics_cfg,
         std::get<ocudu::ru_dummy_unit_config>(config_.ru_cfg).metrics_cfg.enable_ru_metrics,
         0.F}}),
    unit_config(config_)
  {
  }

private:
  std::unique_ptr<ocudu::radio_unit> create_radio_unit(const ocudu::flexible_o_du_ru_config&       ru_config,
                                                       const ocudu::flexible_o_du_ru_dependencies& ru_dependencies) override
  {
    ocudu::ru_dummy_dependencies dependencies{
        ocudulog::fetch_basic_logger("RU", true),
        &ru_dependencies.workers.get_dummy_ru_executor_mapper().common_executor(),
        bind_ingress(ru_dependencies.symbol_notifier),
        ru_dependencies.timing_notifier,
        ru_dependencies.error_notifier,
    };
    return ocudu::create_dummy_ru(
        ocudu::generate_ru_dummy_config(std::get<ocudu::ru_dummy_unit_config>(unit_config.ru_cfg), ru_config.cells,
                                        ru_config.max_processing_delay),
        dependencies);
  }

  const ocudu::dynamic_o_du_unit_config& unit_config;
};

class replay_o_du_application_unit final : public ocudu::flexible_o_du_application_unit
{
public:
  explicit replay_o_du_application_unit(std::string_view app_name)
  {
    unit_cfg.odu_high_cfg.du_high_cfg.config.pcaps.f1ap.filename = fmt::format("/tmp/{}_f1ap.pcap", app_name);
    unit_cfg.odu_high_cfg.du_high_cfg.config.pcaps.f1u.filename  = fmt::format("/tmp/{}_f1u.pcap", app_name);
    unit_cfg.odu_high_cfg.du_high_cfg.config.pcaps.rlc.filename  = fmt::format("/tmp/{}_rlc.pcap", app_name);
    unit_cfg.odu_high_cfg.du_high_cfg.config.pcaps.mac.filename  = fmt::format("/tmp/{}_mac.pcap", app_name);
    try {
      planned = start_runtime();
    } catch (const std::exception& error) {
      // A plan that is refused starts no DU.
      std::cerr << "du_gnb: " << error.what() << std::endl;
      std::exit(2);
    }
    if (planned) {
      const session& run = *active_session();
      std::cout << "du_gnb: split " << SPLIT_MONOLITHIC << ", ingress " << isac_ingress::ADAPTER_UPPER_PHY_GRID
                << " at " << isac_ingress::SEAM_RU_UPLINK_SYMBOLS << ", plan " << run.plan().run_id << ", arm "
                << run.plan().arm << ", tap " << run.plan().tap.mode << std::endl;
    } else {
      std::cout << "du_gnb: split " << SPLIT_MONOLITHIC << ", no plan (" << PLAN_VARIABLE
                << " is not set): the gNB of the pinned source, nothing of the adapter between its parts, and its "
                   "scheduler with the one correction of the DU build"
                << std::endl;
    }
  }

  ~replay_o_du_application_unit() override
  {
    if (!planned) {
      return;
    }
    // The DU of this process is stopped and gone: the unit outlives it in the application.
    const std::string directory = active_session() != nullptr ? active_session()->plan().output_dir : std::string();
    try {
      finish_runtime();
      std::cout << "du_gnb: records written to " << directory << std::endl;
    } catch (const std::exception& error) {
      std::cerr << "du_gnb: the records of the run were not written: " << error.what() << std::endl;
    }
  }

  void on_parsing_configuration_registration(CLI::App& app) override
  {
    ocudu::configure_cli11_with_dynamic_o_du_unit_config_schema(app, unit_cfg);
  }

  void on_configuration_parameters_autoderivation(CLI::App& app) override
  {
    ocudu::autoderive_dynamic_o_du_parameters_after_parsing(app, unit_cfg);
  }

  bool on_configuration_validation() const override
  {
    if (planned && !std::holds_alternative<ocudu::ru_dummy_unit_config>(unit_cfg.ru_cfg)) {
      std::cerr << "du_gnb: a run with a plan needs the dummy radio unit: the ingress " << isac_ingress::ADAPTER_UPPER_PHY_GRID
                << " stands behind it. Name ru_dummy in the configuration." << std::endl;
      return false;
    }
    return ocudu::validate_dynamic_o_du_unit_config(unit_cfg);
  }

  void on_loggers_registration() override { ocudu::register_dynamic_o_du_loggers(unit_cfg); }

  bool are_metrics_enabled() const override
  {
    if (unit_cfg.odu_high_cfg.du_high_cfg.config.metrics.layers_cfg.are_metrics_enabled() ||
        unit_cfg.du_low_cfg.metrics_cfg.enable_du_low) {
      return true;
    }
    if (const auto* ru = std::get_if<ocudu::ru_sdr_unit_config>(&unit_cfg.ru_cfg)) {
      return ru->metrics_cfg.enable_ru_metrics;
    }
    if (const auto* ru = std::get_if<ocudu::ru_ofh_unit_parsed_config>(&unit_cfg.ru_cfg)) {
      return ru->config.metrics_cfg.enable_ru_metrics;
    }
    if (const auto* ru = std::get_if<ocudu::ru_dummy_unit_config>(&unit_cfg.ru_cfg)) {
      return ru->metrics_cfg.enable_ru_metrics;
    }
    return false;
  }

  ocudu::o_du_unit create_flexible_o_du_unit(const ocudu::o_du_unit_dependencies& dependencies) override
  {
    if (!planned) {
      return ocudu::dynamic_o_du_factory(unit_cfg).create_flexible_o_du(dependencies);
    }
    return replay_o_du_factory(unit_cfg).create_flexible_o_du(dependencies);
  }

  ocudu::o_du_high_unit_config&       get_o_du_high_unit_config() override { return unit_cfg.odu_high_cfg; }
  const ocudu::o_du_high_unit_config& get_o_du_high_unit_config() const override { return unit_cfg.odu_high_cfg; }

  void dump_config(YAML::Node& node) const override { ocudu::fill_dynamic_o_du_unit_config_in_yaml_schema(node, unit_cfg); }

  void fill_worker_manager_config(ocudu::worker_manager_config& config) override
  {
    ocudu::fill_dynamic_du_worker_manager_config(config, unit_cfg);
  }

private:
  ocudu::dynamic_o_du_unit_config unit_cfg;
  bool                            planned = false;
};

} // namespace

} // namespace isac_du

std::unique_ptr<ocudu::flexible_o_du_application_unit> ocudu::create_flexible_o_du_application_unit(std::string_view app_name)
{
  return std::make_unique<isac_du::replay_o_du_application_unit>(app_name);
}
