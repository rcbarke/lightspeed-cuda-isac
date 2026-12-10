// Reader of a du-observer/v1 file (workshop step I-04, selector du_soak).
//
// The plan of a run of the DU, du-plan/v1, is unchanged: an arm that publishes to a ring names a
// second file beside it, in the variable ISAC_DU_OBSERVER. It is written offline by
// ocudu_cuda_isac.episodes.du_sensing. The rules are in the pool and in the ring, so that a
// harness that builds a pool another way meets the same refusals. Header only. It uses the JSON
// library of the locked OCUDU source, through the helpers of the plan reader. ASCII only.

#pragma once

#include "../du_plan.h"
#include "ring_handoff.h"
#include <string>

namespace isac_du {

constexpr const char* OBSERVER_PLAN_SCHEMA = "du-observer/v1";
constexpr const char* COPY_PRODUCER     = "producer";
/// What the decisions of a sensor beside the DU are: a measured load, in no sensing count.
constexpr const char* LABEL_LOAD_ONLY = "load_only";

struct observer_plan {
  std::string run_id;
  std::string arm;
  std::string label;       ///< "load_only": the DU replays stimulus classes and no episode.
  std::string socket;      ///< Where the control channel of the ring listens.
  std::size_t credits      = 8;      ///< Slots of the ring and captures that may be open at once. A power of two.
  unsigned    attach_ms    = 120000; ///< How long the DU waits for its consumer before it starts.
  unsigned    drain_ms     = 5000;   ///< How long it waits for the consumer to release the last records.
  unsigned    timeout_us   = 2000;   ///< How long a completion asks for the end of its copy.
  unsigned    expire_slots = 64;     ///< Slots after which a capture without a result ends as failed.
  unsigned    service_us   = 5000;   ///< The control channel of the ring is read at most this often.
  std::string copy_stream  = COPY_PRODUCER;
};

/// Reads an observer plan. Throws input_error for a file that cannot be read or parsed, for
/// another schema and for a field that is missing, unknown or out of its range.
inline observer_plan read_observer_plan(const std::string& path)
{
  using namespace plan_detail;
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw input_error("cannot read the observer plan " + path);
  }
  json root;
  try {
    root = json::parse(std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()));
  } catch (const json::exception& error) {
    throw input_error("the observer plan " + path + " is no JSON document: " + error.what());
  }
  const std::string where = "the observer plan";
  keys(root, where,
       {"schema", "run_id", "arm", "label", "socket", "credits", "attach_ms", "drain_ms", "timeout_us", "expire_slots",
        "service_us", "copy_stream"});
  if (text(root, "schema", where) != OBSERVER_PLAN_SCHEMA) {
    throw input_error("the observer plan " + path + " is no " + OBSERVER_PLAN_SCHEMA + " file");
  }
  observer_plan plan;
  plan.run_id       = text(root, "run_id", where);
  plan.arm          = text(root, "arm", where);
  plan.label        = text(root, "label", where);
  plan.socket       = text(root, "socket", where);
  plan.credits      = count(root, "credits", where, 64);
  plan.attach_ms    = static_cast<unsigned>(count(root, "attach_ms", where, 3600000));
  plan.drain_ms     = static_cast<unsigned>(count(root, "drain_ms", where, 600000));
  plan.timeout_us   = static_cast<unsigned>(count(root, "timeout_us", where, 1000000));
  plan.expire_slots = static_cast<unsigned>(count(root, "expire_slots", where, 1U << 15));
  plan.service_us   = static_cast<unsigned>(count(root, "service_us", where, 1000000));
  plan.copy_stream  = text(root, "copy_stream", where);
  if (plan.credits < 2 || (plan.credits & (plan.credits - 1)) != 0) {
    throw input_error("the observer plan names 2 to 64 credits, a power of two: the slot count of its ring");
  }
  if (plan.expire_slots == 0) {
    throw input_error("a capture of the observer plan expires after at least one slot");
  }
  if (plan.copy_stream != COPY_PRODUCER) {
    throw input_error("the observer plan names the copy stream producer: a DU decodes PDUs back to back, and only a "
                      "copy on the producer's own stream is ordered before the next one");
  }
  if (plan.label != LABEL_LOAD_ONLY) {
    throw input_error("the observer plan carries the label load_only: the DU replays stimulus classes and no episode, "
                      "so a decision beside it is a measured load and is in no sensing count");
  }
  return plan;
}

} // namespace isac_du
