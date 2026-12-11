"""Sprint 5.1 unit gate (selector du_grants): python tests/unit/test_du_grants.py

Live allocations of the DU, bound to received grids. This gate checks, without an OCUDU build and
without a CUDA device:

  * the host-free cores of native/ocudu_adapter/du/ and native/ocudu_adapter/ingress/, built on
    their own: the final slot of frame 1023 and frame 0 at numerology 1 are one absolute slot
    apart, two UE grants of one slot resolve to their own payloads, and an out-of-order result, a
    canceled allocation, a reused generation and a restart never attach an old result to a newer
    allocation and dispatch no stale read;
  * the declared grant set: two allocations, blocks 0 to 50 and blocks 10 to 33, over the uplink
    slots 7, 8 and 9 bind six transmit grids, and a grant of blocks 0 to 24 ends as no_stimulus,
    is listed once and is counted in no window;
  * that the native core and the Python reference agree: the records the core writes are counted
    again in Python without a violation, and the plan the Python side writes holds the fields the
    native reader requires;
  * the launch profile of experiments/splits/: it names its binary, its split, its ingress adapter
    and its build options; a build without a required option is rejected with the option's name;
    a profile whose split differs from the one the binary names at startup fails;
  * what the profile rests on in the scheduler and the MAC of the pinned source: the block limits
    of a gNB configuration are read as its scheduler reads them, so that a configuration under
    which it issues no grant is refused before a launch, and a known payload is one its MAC takes
    nothing from; where the pinned source is present, the lines of it that both rest on are read;
  * the two parts of the binding: where the pinned source is present, the scheduler's side compiles
    with the headers of the PHY removed from its include path, and a file that includes one does not;
  * the one connection of the upper PHY's results: the receiver's side connects nothing itself and
    stands in the connection the pinned source makes, and where the pinned source is present, that
    is run against the class of the pinned source that refuses a second connection;
  * the correction of the scheduler that du_gnb is built with: the hunk is one call in one
    function, the build compiles it into one object of the DU and the runtime reports it; where
    the pinned source is present, the lines of it that the correction rests on are read, the
    hunk is applied to it and the corrected source is compiled as the DU compiles it;
  * the tree: the files are ASCII, the build lists run every unit case, and both sides share
    their strings.
"""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes import grid_apply as replay  # noqa: E402
from ocudu_cuda_isac.replay import load_json  # noqa: E402
import native_du  # noqa: E402

ADAPTER = ROOT / "native/ocudu_adapter"
DU, INGRESS = ADAPTER / "du", ADAPTER / "ingress"
PROFILE = ROOT / "experiments/splits/gnb_monolithic.json"
GRANT_CASES = ("sfn_wrap", "wrap_keys", "two_ues", "out_of_order", "canceled", "reused_generation", "restart",
               "declared_set", "reasons", "late_and_missing", "stimulus_order", "accounting", "refusals", "threads")
SESSION_CASES = ("refusals", "run", "stopped_early")
INGRESS_CASES = ("store", "rows", "two_grants", "feed", "two_sectors")
SCHEDULER_SIDE = ("sched_binding.h", "sched_binding.cpp", "du_high_wrap.cpp")
RECEIVER_SIDE = ("phy_handoff.cpp", "du_low_tap.h")
TAP_CASES = ("connects_once", "forwards_everything", "second_connection_is_fatal")
STAND_CASES = ("no_session", "session", "tap_without_route")
# The class of the pinned source that takes the results of an upper PHY, and what it says to a second connection.
PIN_WRAPPER = "lib/phy/upper/upper_phy_rx_results_notifier_wrapper"
PIN_REFUSAL = "Results notifier already configured."
# The lines of the pinned source that the correction of the scheduler rests on, by file: why a UE
# of the pinned scheduler is served no more when its configuration is confirmed before its
# contention resolution is acknowledged, and why the test mode of the DU-high confirms it so.
ATTACH_LINES = {
    # A UE is in fallback until both have happened, in either order.
    "lib/scheduler/ue_context/ue_fsm_states.h": (
        "return cfg_st != ue_config_state::config_applied or conres_st != ue_conres_state::conres_completed;",),
    # The confirmation of the configuration adds the UE to its slices only where it is out of fallback then ...
    "lib/scheduler/ue_scheduling/ue_event_manager.cpp": (
        "ue_db.ue_config_applied(ue_idx); // Notify slice scheduler only when the UE fully exits fallback (conres also "
        "done). if (not ue_db[ue_idx].get_pcell().is_in_fallback_mode()) { slice_sched.config_applied(ue_idx); }",
        # ... and the acknowledgement of the contention resolution, which takes it out of fallback otherwise, adds it to none.
        "ue_cc.get_pcell_state().conres_st == ue_conres_state::pending_conres_ce) { "
        "ue_db.handle_conres_ce_outcome(ue_cc.ue_index, true); } // Notify metrics handler with HARQ outcome."),
    # A UE in fallback is added to no slice, so the first of the two calls did nothing.
    "lib/scheduler/slicing/inter_slice_scheduler.cpp": (
        "if (ue_cc->is_in_fallback_mode()) { // Do not include yet the UE in the slice scheduler. return nullptr; }",),
    # The test mode injects the rrcSetupComplete in the slot in which the SDU of the RRC setup is scheduled ...
    "lib/du/du_high/test_mode/mac_test_mode_adapter.cpp": (
        "// Push an UL PDU that will serve as rrcSetupComplete and get the UE out of fallback mode. auto rx_pdu = "
        "create_test_pdu_with_rrc_setup_complete(cell_index, dl_res.slot, crnti, to_harq_id(0)); "
        "pdu_handler.handle_rx_data_indication(std::move(rx_pdu.value()));",),
    # ... and the first uplink RRC message of a UE is the confirmation of its configuration.
    "lib/f1ap/du/ue_context/f1c_du_bearer_impl.cpp": (
        "if (ue_ctxt.rrc_state == f1ap_ue_context::ue_rrc_state::config_pending) { ue_ctxt.rrc_state = "
        "f1ap_ue_context::ue_rrc_state::config_applied; du_configurator.on_ue_config_applied(ue_ctxt.ue_index); }",),
}
# The lines of the pinned source that scheduled_blocks() and mac_reading() of the reader mirror, by file.
PIN_LINES = {
    # The two pairs of limits become two intervals, and both are half-open: an interval of two equal ends is empty.
    "apps/units/flexible_o_du/o_du_high/du_high/du_high_config_translators.cpp": (
        "out_cfg.ue.pusch_nof_rbs = {pusch.min_rb_size, pusch.max_rb_size};",
        "out_cfg.ue.pusch_crb_limits = {pusch.start_rb, pusch.end_rb};"),
    "include/ocudu/scheduler/config/scheduler_expert_config.h": (
        "interval<unsigned> pusch_nof_rbs{1, MAX_NOF_PRBS};", "crb_interval pusch_crb_limits{0, MAX_NOF_PRBS};"),
    "include/ocudu/ran/resource_block.h": ("constexpr std::size_t MAX_NOF_PRBS = 275;",),
    "include/ocudu/adt/interval.h": (
        "bool empty() const { return not RightClosed and stop_ == start_; }",
        ": start_ < other.stop_ and other.start_ < stop_;",
        "return interval{std::max(start(), other.start()), std::min(stop(), other.stop())};"),
    # The number of blocks is cut with the region, an empty cut ends the grant without a word, and
    # the upper end of the cut is the largest number of blocks: it is used inclusively.
    "lib/scheduler/ue_scheduling/grant_params_selector.cpp": (
        "const auto crb_lims = cell_cfg.expert_cfg.ue.pusch_crb_limits & ss.ul_crb_lims;",
        "nof_rb_lims = nof_rb_lims & interval<unsigned>{0, vrb_lims.length()}; if (nof_rb_lims.empty()) { // Invalid RB "
        "allocation range. return std::nullopt; }",
        "pusch_cfg.nof_layers}, nof_rb_lims.stop());",
        "unsigned nof_prbs = std::max(prbs_tbs.nof_prbs, nof_rb_lims.start());",
        "nof_rbs = sched_ctxt.nof_rb_lims.clamp(nof_rbs);"),
    # The application accepts two equal sizes.
    "apps/units/flexible_o_du/o_du_high/du_high/du_high_config_validator.cpp": (
        "if (config.max_rb_size < config.min_rb_size) { fmt::print(\"Invalid UE PUSCH RB range",),
    # A decoded block of a test UE reaches the MAC, which discards a PDU with one malformed subPDU whole.
    "lib/du/du_high/test_mode/mac_test_mode_adapter.cpp": (
        "mac_pdu_handler& get_pdu_handler() override { // bypasses MAC adapter. return "
        "parent.mac_adapted->get_pdu_handler(); }",),
    "lib/mac/mac_ul/mac_ul_sch_pdu.cpp": (
        "F_bit = (*subpdu_reader & 0x40U) > 0; lcid_val = *subpdu_reader & 0x3fU;",
        "if (subpdu_len < (F_bit ? 3 : 2)) {",
        "if (not ret.has_value()) { // Discard all decoded subPDUs. clear(); return ret; }"),
    "lib/mac/mac_ul/mac_ul_sch_pdu.h": ("static constexpr size_t MAX_SUBPDUS_PER_PDU = 4096;",),
    "lib/mac/mac_ul/lcid_ul_sch.h": (
        "MIN_RESERVED = 33, MAX_RESERVED = 51,", "CCCH_SIZE_48 = 0b110100,", "SE_PHR = 0b111001,", "CRNTI = 0b111010,",
        "SHORT_TRUNC_BSR = 0b111011,", "LONG_TRUNC_BSR = 0b111100,", "SHORT_BSR = 0b111101,", "LONG_BSR = 0b111110,",
        "PADDING = 0b111111", "case CCCH_SIZE_48: return 6; case CCCH_SIZE_64: return 8; case CRNTI: return 2; case "
        "SHORT_BSR: case SHORT_TRUNC_BSR: return 1; case SE_PHR: return 2;",
        "return (is_sdu() || is_var_len_ce());"),
    "lib/mac/mac_ul/pdu_rx_handler.cpp": (
        "if (not ret.has_value()) { logger.info(\"{}: Failed to decode MAC UL PDU. Cause: {}\", create_prefix(ctx), "
        "ret.error()); return false; }", "case lcid_ul_sch_t::PADDING: break;"),
}


def profile():
    return json.loads(PROFILE.read_text())


def card_profile():
    """The set of the card's vector: blocks 0 to 50 and blocks 10 to 33 over the uplink slots 7, 8 and 9."""
    made = profile()
    made["grant_set"]["slots"] = [7, 8, 9]
    made["grant_set"]["allocations"] = [{"name": "full", "prb_start": 0, "prb_count": 51},
                                        {"name": "mid", "prb_start": 10, "prb_count": 24}]
    return made


def base_record():
    return load_json(ROOT / profile()["grant_set"]["base_grant"])


def transmit_grid(grant):
    """A transmit grid a store entry accepts: the reference symbols on the pilots, one symbol per data element."""
    width = grant.grid_subcarriers
    x = [0j] * (grants.SYMBOLS_PER_SLOT * width)
    for (symbol, subcarrier), value in zip(grant.pilot_index, grant.pilot_reference[0]):
        x[symbol * width + subcarrier] = complex(grants.bf16(value.real), grants.bf16(value.imag))
    bits = grant.tb_bits()
    for number, (symbol, subcarrier) in enumerate(grant.data_index):
        value = complex(1 - 2 * bits[2 * number % len(bits)], 1 - 2 * bits[(2 * number + 1) % len(bits)]) / 2 ** 0.5
        x[symbol * width + subcarrier] = complex(grants.bf16(value.real), grants.bf16(value.imag))
    return x


def descriptor(member, **changes):
    fields = member.fields()
    found = {key: fields[key] for key in fields if key not in ("member_id", "grant_id", "record_sha256", "tb")}
    found.update(contiguous=True, new_data=True, uci=False, transform_precoding=False, frequency_hopping=False,
                 tbs_bytes=len(member.grant.tb))
    found.update(changes)
    return found


class ReferenceTests(unittest.TestCase):
    def test_the_final_slot_of_frame_1023_and_frame_0_are_one_absolute_slot_apart(self):
        clock = dg.SlotClock(1)
        last = clock.advance(1023, 19)
        self.assertEqual((last, clock.advance(0, 0), clock.wraps), (20479, 20480, 1))
        # A slot behind the newest one is located and moves nothing.
        self.assertEqual((clock.locate(1023, 18), clock.advance(1023, 18), clock.newest), (20478, 20478, 20480))
        self.assertEqual(clock.advance(0, 7), 20487)
        other = dg.SlotClock(0)
        self.assertEqual((other.advance(1023, 9), other.advance(0, 0)), (10239, 10240))

    def test_the_card_set_has_six_members_and_a_grant_of_blocks_0_to_24_is_the_grant_of_none(self):
        members = dg.expand(card_profile(), base_record())
        self.assertEqual([member.member_id for member in members],
                         ["full-s07", "mid-s07", "full-s08", "mid-s08", "full-s09", "mid-s09"])
        self.assertEqual({(member.grant.prb_start, member.grant.prb_count, len(member.grant.tb)) for member in members},
                         {(0, 51, 1217), (10, 24, 576)})
        self.assertEqual(len({member.record_sha256 for member in members}), 6)
        self.assertEqual(len({member.tb_sha256 for member in members}), 6)
        fields = [(member.fields(), len(member.grant.tb)) for member in members]
        for member in members:
            self.assertEqual(dg.admit(fields, descriptor(member)), (member.index, None))
        self.assertEqual(dg.admit(fields, descriptor(members[0], prb_start=0, prb_count=25, tbs_bytes=600)), (None, "prb"))
        self.assertEqual(dg.admit([], descriptor(members[0])), (None, "empty_set"))

    def test_six_transmit_grids_are_bound_by_hash_and_a_plan_names_each(self):
        made = card_profile()
        members = dg.expand(made, base_record())
        with tempfile.TemporaryDirectory() as temp:
            stores = []
            for member in members:
                grants.export(member.grant, Path(temp) / member.member_id,
                              {"x": {"values": transmit_grid(member.grant), "provenance": {"reference": "unit"}}})
                stores.append(grants.open_store(Path(temp) / member.member_id))
            hashes = {store.manifest["files"]["x.npy"]["sha256"] for store in stores}
            self.assertEqual(len(hashes), 6)
            kinds = ["flat", "crc_failure"]
            plan = dg.stimulus_plan("unit-stimulus", Path(temp) / "stimulus", stores, kinds, 30)
            replay.check_plan(plan)
            self.assertEqual(len(plan["opportunities"]), 12)
            self.assertEqual({item["x"]["sha256"] for item in plan["grants"]}, hashes)
            self.assertEqual((plan["gain"]["value"], plan["gain"]["source"]), (1.0, "override"))
            self.assertEqual(dg.stimulus_index(kinds, "crc_failure", 2, 6), 8)
            self.assertEqual(plan["opportunities"][8]["grant_id"], members[2].grant.grant_id)
            self.assertEqual(plan["opportunities"][8]["realization_id"], "crc_failure")
            stimuli = [{"stimulus_id": kind, "kind": kind, "expect": dg.STIMULI[kind]["expect"],
                        "grids": [{"path": f"/store/{kind}/{member.index:04d}.c64", "sha256": "ab" * 32}
                                  for member in members]} for kind in kinds]
            limits = {"max_grants": 64, "stop_after_grants": 32, "window_slots": 64, "completion_slots": 16,
                      "keep_blocks": 4}
            tap = {"mode": "none", "copy_stream": "producer", "timeout_us": 2000, "keep": 0}
            written = dg.du_plan("unit", "arm", "/out", made, members, [Path(store.directory) / "tb.bin"
                                                                         for store in stores],
                                 stimuli, ["flat", "flat", "crc_failure"], limits, tap)
            self.assertEqual((written["schema"], len(written["members"]), written["cell"]["subcarriers"]),
                             ("du-plan/v1", 6, 612))
            self.assertEqual(written["members"][1]["dmrs_symbol_mask"], (1 << 2) | (1 << 11))
            self.assertEqual(written["members"][1]["tb"]["sha256"], members[1].tb_sha256)
            with self.assertRaisesRegex(dg.DuGrantsError, "every member has one grid of every entry"):
                dg.du_plan("unit", "arm", "/out", made, members, [None] * 6, [dict(stimuli[0], grids=[])], ["flat"],
                           limits, tap)
            with self.assertRaisesRegex(dg.DuGrantsError, "the order names stimulus entries"):
                dg.du_plan("unit", "arm", "/out", made, members, [None] * 6, stimuli, ["noisy"], limits, tap)

    def test_the_reasons_are_tested_in_one_order_and_the_longest_agreement_gives_the_reason(self):
        members = dg.expand(card_profile(), base_record())
        fields = [(member.fields(), len(member.grant.tb)) for member in members]
        first = members[1]  # blocks 10 to 33 in slot 7
        cases = (("uci", {"uci": True}), ("transform_precoding", {"transform_precoding": True}),
                 ("frequency_hopping", {"frequency_hopping": True}), ("not_contiguous", {"contiguous": False}),
                 ("layers", {"layers": 2}), ("retransmission", {"new_data": False}), ("rv", {"rv": 2}),
                 ("cell", {"cell": 1}), ("rnti", {"rnti": 17}), ("slot", {"slot": 12}), ("bwp", {"bwp_size": 50}),
                 ("symbols", {"symbol_count": 13}), ("dmrs", {"dmrs_symbol_mask": 4}), ("n_id", {"n_id": 9}),
                 ("mcs", {"mcs_index": 11}), ("prb", {"prb_start": 11}), ("tbs", {"tbs_bytes": 575}))
        self.assertEqual(tuple(name for name, _ in cases), dg.REASONS)
        for reason, change in cases:
            self.assertEqual(dg.admit(fields, descriptor(first, **change)), (None, reason), reason)
        # Two differences: the one that is tested first is the reason.
        self.assertEqual(dg.admit(fields, descriptor(first, mcs_index=11, uci=True)), (None, "uci"))
        # A retransmission is a grant outside the set unless the profile declares it, and it declares none.
        self.assertEqual(dg.admit(fields, descriptor(first, new_data=False, rv=2)), (None, "retransmission"))

    def test_a_terminal_state_follows_from_the_result(self):
        self.assertEqual([dg.classify(*case) for case in ((False, True, True), (False, True, False), (False, False, False),
                                                           (True, False, False))],
                         ["decoded", "payload_mismatch", "crc_fail", "discarded"])

    def test_the_stimulus_classes_hold_a_known_payload_the_three_parity_classes_and_a_crc_failure_fixture(self):
        self.assertEqual({item["expect"] for item in dg.STIMULI.values()}, {"decoded", "crc_fail"})
        self.assertEqual({item["parity"] for item in dg.STIMULI.values()} - {None}, {"flat", "varying", "noisy"})
        self.assertEqual(set(dg.channel("flat", 2, 14, 24, 30)), {1 + 0j})
        varying = dg.channel("varying", 2, 14, 24, 30)
        self.assertEqual(len(varying), 2 * 14 * 24)
        self.assertEqual(varying[:24], varying[24:48])          # constant in time
        self.assertNotEqual(varying[:24], varying[14 * 24:14 * 24 + 24])  # another channel on the second port
        self.assertGreater(len({round(abs(value), 6) for value in varying[:24]}), 4)
        self.assertEqual(set(dg.noise("flat", "seed", 2, 14, 24)), {0j})
        for kind in ("noisy", "crc_failure"):
            noise = dg.noise(kind, "seed", 4, 14, 612)
            power = sum(abs(value) ** 2 for value in noise) / len(noise)
            self.assertAlmostEqual(power / dg.STIMULI[kind]["noise_power"], 1.0, delta=0.03)
            self.assertEqual(noise, dg.noise(kind, "seed", 4, 14, 612))
            self.assertNotEqual(noise, dg.noise(kind, "another", 4, 14, 612))


class ProfileTests(unittest.TestCase):
    def receipt(self, **options):
        built = {"ENABLE_CUDA": True, "ISAC_O3_ROUTE": True, "receiver_patch": True}
        built.update(options)
        return {"du_build": "build/ocudu-du-o3", "binary": "du_gnb", "split": "monolithic", "build_options": built,
                "ingress": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols"},
                "executables": {"du_gnb": {"path": "/build/du/du_gnb", "sha256": "ab" * 32}}}

    def test_the_shipped_profile_names_its_binary_split_ingress_adapter_and_build_options(self):
        made = dg.load_profile(PROFILE)
        self.assertEqual((made["binary"]["name"], made["split"], made["ingress"]["adapter"], made["cell"]),
                         ("du_gnb", "monolithic", "upper_phy_grid", "demo_20mhz"))
        self.assertEqual(made["build_options"], {"ENABLE_CUDA": True, "ISAC_O3_ROUTE": True, "receiver_patch": True})
        self.assertEqual(made["ingress"]["store"], replay.INGRESS_SCHEMA)
        self.assertEqual((native_du.SPLIT, native_du.INGRESS_ADAPTER, native_du.INGRESS_SEAM),
                         (made["split"], made["ingress"]["adapter"], made["ingress"]["seam"]))
        facts = dg.check_build(made, self.receipt())
        self.assertEqual((facts["binary"], facts["split"], facts["path"]), ("du_gnb", "monolithic", "/build/du/du_gnb"))
        members = dg.expand(made, base_record())
        self.assertEqual(len(members), 12)
        self.assertEqual(sorted({member.grant.slot for member in members}), made["carrier"]["uplink_slots"])
        for member in members:  # every member lies inside the band, clear of its two edges
            self.assertGreaterEqual(member.grant.prb_start, 8)
            self.assertLessEqual(member.grant.prb_start + member.grant.prb_count, 43)

    def test_a_build_without_a_required_option_is_rejected_with_the_name_of_the_option(self):
        made = profile()
        with self.assertRaisesRegex(dg.DuGrantsError, "requires the build option ISAC_O3_ROUTE, and the build "
                                                      "build/ocudu-du-o3 was made without it"):
            dg.check_build(made, self.receipt(ISAC_O3_ROUTE=False))
        # The vector of the card of the splits: a split-8 profile on a build without ZeroMQ.
        split8 = dict(made, split="split_8", ingress={"adapter": "split8_baseband", "seam": "zmq_radio",
                                                      "store": replay.INGRESS_SCHEMA})
        with self.assertRaisesRegex(dg.DuGrantsError, "a profile of the split split_8 requires the build option "
                                                      "ENABLE_ZEROMQ"):
            dg.check_profile(split8)
        split8["build_options"] = dict(made["build_options"], ENABLE_ZEROMQ=True)
        dg.check_profile(split8)
        with self.assertRaisesRegex(dg.DuGrantsError, "requires the build option ENABLE_ZEROMQ, and the build"):
            dg.check_build(split8, dict(self.receipt(), split="split_8", ingress={"adapter": "split8_baseband",
                                                                                 "seam": "zmq_radio"}))
        with self.assertRaisesRegex(dg.DuGrantsError, "names the split monolithic, and the build is of the split split_8"):
            dg.check_build(made, dict(self.receipt(), split="split_8"))
        with self.assertRaisesRegex(dg.DuGrantsError, "names the binary du_gnb, and the build holds gnb"):
            dg.check_build(made, dict(self.receipt(), binary="gnb"))

    def test_a_profile_whose_split_differs_from_the_startup_log_fails(self):
        made = profile()
        line = "du_gnb: split {}, ingress upper_phy_grid at ru_uplink_symbols, plan run-1, arm inner_off, tap none"
        said = dg.check_startup(made, "Lower PHY in dummy mode\n" + line.format("monolithic") + "\n==== gNB started ===\n")
        self.assertEqual(said, {"split": "monolithic", "adapter": "upper_phy_grid", "seam": "ru_uplink_symbols",
                                "run_id": "run-1", "arm": "inner_off", "tap": "none"})
        with self.assertRaisesRegex(dg.DuGrantsError, "names the split monolithic, and the binary started as the split "
                                                      "split_8"):
            dg.check_startup(made, line.format("split_8"))
        with self.assertRaisesRegex(dg.DuGrantsError, "printed no startup line of a run with a plan"):
            dg.check_startup(made, "du_gnb: split monolithic, no plan (ISAC_DU_PLAN is not set)")

    def test_every_rule_of_a_profile_is_refused(self):
        made = profile()
        cases = ((lambda p: p.pop("binary"), "requires exactly"),
                 (lambda p: p.update(split="split_6"), "split must be one of"),
                 (lambda p: p["ingress"].update(adapter="ofh_uplane_iq"), "is fed by the ingress adapter upper_phy_grid"),
                 (lambda p: p["ingress"].update(store="grid/v0"), "every adapter reads the same store"),
                 (lambda p: p.update(build_options={}), "build_options maps each required option"),
                 (lambda p: p["grant_set"].update(slots=[6]), "slot 6, which is no uplink slot"),
                 (lambda p: p["grant_set"].update(rv=[0, 2]), "a retransmission is a grant outside the set"),
                 (lambda p: p["grant_set"].update(mcs=[]), "exactly one modulation and coding scheme"),
                 (lambda p: p["grant_set"]["allocations"].append({"name": "inner", "prb_start": 0, "prb_count": 4}),
                  "an allocation name is used twice"),
                 (lambda p: p["carrier"].update(slots_per_frame=10), "ten times the subcarrier spacing"),
                 (lambda p: p.update(configuration={}), "with its cell_cfg"))
        for change, message in cases:
            changed = json.loads(json.dumps(made))
            change(changed)
            with self.assertRaisesRegex(dg.DuGrantsError, message):
                dg.check_profile(changed)
        outside = json.loads(json.dumps(made))
        outside["grant_set"]["allocations"][0].update(prb_start=40, prb_count=24)
        with self.assertRaisesRegex(dg.DuGrantsError, "the member inner-s07 of the declared set is no legal grant: "
                                                      "out-of-BWP PRB"):
            dg.expand(outside, base_record())

    def test_an_arm_holds_the_scheduler_to_the_blocks_of_one_allocation(self):
        made = profile()
        text = dg.arm_configuration(made, "inner", "/run/arms/inner_off/gnb.log", 2)
        self.assertTrue(text.isascii())
        for line in ("cell_cfg:", "  pusch:", "    start_rb: 10", "    end_rb: 34", "    min_ue_mcs: 10",
                     "    max_ue_mcs: 10", '    mcs_table: "qam64"',
                     "    dmrs_additional_position: 1", "  nof_antennas_ul: 4", "ru_dummy:", "  time_scaling: 2.0",
                     "test_mode:", "  test_ue:", "    rnti: 4660", "    pusch_active: true", "    pdsch_active: false",
                     "cu_cp:", "  amf:", "    no_core: true", '  filename: "/run/arms/inner_off/gnb.log"',
                     '  plmn: "00101"', '  pusch_acceleration_mode: "enabled"', '  all_level: "warning"',
                     '  du_level: "info"'):
            self.assertIn("\n" + line + "\n", "\n" + text)
        self.assertIn("    end_rb: 42\n", dg.arm_configuration(made, "wide", "/log"))
        # The number of blocks is left to the region. Two equal sizes, which the configuration of
        # the second run on the DU held, leave the scheduler of the pin no grant it may issue.
        for name in ("inner", "wide"):
            self.assertNotIn("rb_size", dg.arm_configuration(made, name, "/log"))
        self.assertEqual(made, profile())  # the profile itself is not changed
        with self.assertRaisesRegex(dg.DuGrantsError, "declares no allocation 'full'"):
            dg.arm_configuration(made, "full", "/log")
        with self.assertRaisesRegex(dg.DuGrantsError, "cannot be written into the gNB configuration"):
            dg.yaml_text({"log": {"filename": 'a"b'}})


class PinRuleTests(unittest.TestCase):
    """What the profile and the declared set rest on in the scheduler and the MAC of the pinned source."""

    def test_the_block_limits_are_read_as_the_scheduler_of_the_pin_reads_them(self):
        # On a carrier of 51 blocks: the limits of a gNB configuration, and the blocks of a new
        # grant of a UE with a full buffer, or None where the scheduler issues no grant.
        vectors = (
            ({"start_rb": 10, "end_rb": 34}, (10, 24)),  # the arm of the allocation inner
            ({"start_rb": 10, "end_rb": 42}, (10, 32)),  # the arm of the allocation wide
            ({}, (0, 51)),  # the defaults of the pin: the whole carrier
            # What the second run on the DU was given: sizes equal to the blocks of the region.
            ({"start_rb": 10, "end_rb": 34, "min_rb_size": 24, "max_rb_size": 24}, None),
            ({"start_rb": 10, "end_rb": 42, "min_rb_size": 32, "max_rb_size": 32}, None),
            ({"min_rb_size": 5, "max_rb_size": 5}, None),  # two equal sizes are an empty interval anywhere
            ({"start_rb": 10, "end_rb": 34, "min_rb_size": 24}, None),  # the smallest size is the region: no overlap
            ({"start_rb": 10, "end_rb": 34, "min_rb_size": 23}, (10, 24)),
            ({"start_rb": 10, "end_rb": 34, "min_rb_size": 0, "max_rb_size": 10}, (10, 10)),
            ({"start_rb": 10, "end_rb": 34, "max_rb_size": 20}, (10, 20)),  # the upper end is inclusive
            ({"start_rb": 10, "end_rb": 34, "max_rb_size": 24}, (10, 24)),
            ({"start_rb": 10, "end_rb": 34, "max_rb_size": 400}, (10, 24)),
            ({"start_rb": 40, "end_rb": 64}, (40, 11)),  # the region is cut with the carrier
            ({"start_rb": 51, "end_rb": 60}, None),
            ({"start_rb": 20, "end_rb": 20}, None),
            ({"min_rb_size": 300, "max_rb_size": 310}, None),
            ({"min_rb_size": 0, "max_rb_size": 0}, None),
            ({"min_rb_size": 9, "max_rb_size": 4}, None))
        for limits, issued in vectors:
            self.assertEqual(dg.scheduled_blocks(limits, 51), issued, limits)
        self.assertEqual(dg.scheduled_blocks({"dmrs_additional_position": 1, "max_rank": 1}, 273), (0, 273))
        with self.assertRaisesRegex(dg.DuGrantsError, "whole numbers"):
            dg.scheduled_blocks({"min_rb_size": "many"}, 51)

    def test_a_configuration_under_which_the_scheduler_issues_no_grant_is_refused_before_a_launch(self):
        made = profile()
        for allocation in made["grant_set"]["allocations"]:
            # Every arm of the shipped profile gives a UE with a full buffer exactly its allocation.
            text = dg.arm_configuration(made, allocation["name"], "/log")
            limits = {key: int(re.search(rf"^    {key}: (\d+)$", text, re.M)[1]) for key in ("start_rb", "end_rb")}
            self.assertEqual(dg.scheduled_blocks(limits, made["carrier"]["grid_size_rb"]),
                             (allocation["prb_start"], allocation["prb_count"]))
        # The profile of the second run on the DU, had it named the sizes itself.
        for count in (24, 32):
            equal = profile()
            equal["configuration"]["cell_cfg"]["pusch"].update(min_rb_size=count, max_rb_size=count)
            with self.assertRaisesRegex(dg.DuGrantsError, "would not issue the allocation inner, blocks 10 to 33: it "
                                                          "would issue no grant at all. min_rb_size and max_rb_size "
                                                          "are a half-open interval"):
                dg.check_profile(equal)
            with self.assertRaisesRegex(dg.DuGrantsError, "no grant at all"):
                dg.arm_configuration(equal, "wide", "/log")
        capped = profile()
        capped["configuration"]["cell_cfg"]["pusch"]["max_rb_size"] = 30
        with self.assertRaisesRegex(dg.DuGrantsError, "the allocation wide, blocks 10 to 41: it would issue 30 blocks "
                                                      "from block 10"):
            dg.check_profile(capped)
        lower = profile()
        lower["configuration"]["cell_cfg"]["pusch"]["min_rb_size"] = 23
        dg.check_profile(lower)
        lower["configuration"]["cell_cfg"]["pusch"] = "wide"
        with self.assertRaisesRegex(dg.DuGrantsError, "cell_cfg.pusch of the configuration is a block of keys"):
            dg.check_profile(lower)

    def test_an_uplink_pdu_is_read_as_the_mac_of_the_pin_reads_it(self):
        vectors = (
            (b"", []),
            (bytes([63]), [(63, 0)]),
            (bytes([63, 1, 2]), [(63, 2)]),  # padding takes the rest of the PDU
            (bytes([0x80 | 63, 9]), [(63, 1)]),  # the reserved bit is skipped
            (bytes([1, 2, 0xAA, 0xBB]), [(1, 2)]),  # an SDU of a signalling bearer with a length of one byte
            (bytes([0x41, 0, 2, 0xAA, 0xBB, 63]), [(1, 2), (63, 0)]),  # and with a length of two bytes
            (bytes([32, 0]), [(32, 0)]),
            (bytes([1, 5, 0xAA]), "discarded"),  # the SDU is longer than the PDU
            (bytes([1]), "discarded"),  # no length
            (bytes([0x41, 0]), "discarded"),
            (bytes([33]), "discarded"),  # a reserved identity
            (bytes([51, 0, 0]), "discarded"),
            (bytes([63 - 2, 0x1F]), [(61, 1)]),  # a short buffer status report
            (bytes([61]), "discarded"),
            (bytes([59, 7, 63]), [(59, 1), (63, 0)]),
            (bytes([62, 3, 1, 2, 3]), [(62, 3)]),  # a long buffer status report has a length
            (bytes([60, 1]), "discarded"),
            (bytes([57, 1, 2]), [(57, 2)]),  # a power headroom report
            (bytes([58, 0x12, 0x34]), [(58, 2)]),  # a C-RNTI
            (bytes([58, 0x12]), "discarded"),
            (bytes([0] + [7] * 8), [(0, 8)]),  # a CCCH message of 64 bits has no length
            (bytes([52] + [7] * 6), [(52, 6)]),
            (bytes([52] + [7] * 5), "discarded"),
            (bytes([53, 63]), [(53, 0), (63, 0)]),
            (bytes([1, 1, 9, 33]), "discarded"))  # one malformed subPDU discards the whole PDU
        for pdu, reading in vectors:
            self.assertEqual(dg.mac_reading(pdu), reading, pdu.hex())
        self.assertEqual(len(dg.mac_reading(bytes([53]) * 5000)), dg.MAC_MAX_SUBPDUS)
        for pdu, nothing in ((b"", True), (bytes([63, 1, 2]), True), (bytes([33, 1]), True), (bytes([1, 1, 9]), False),
                             (bytes([61, 0x1F]), False), (bytes([57, 1, 2, 63]), False), (bytes([53]), False)):
            self.assertEqual(dg.mac_takes_nothing(pdu), nothing, pdu.hex())

    def test_every_known_payload_is_one_the_mac_takes_nothing_from(self):
        members = dg.expand(profile(), base_record())
        for member in members:
            self.assertTrue(dg.mac_takes_nothing(member.grant.tb), member.member_id)
            # The block of the member's own name is such a block for every member of the shipped set.
            self.assertEqual(member.record["tb"]["seed"], member.record["grant_id"])
        # Where the block of a name is one the MAC would act on, the name is tried with a counter.
        refused = {members[0].grant.tb, members[3].grant.tb}
        with mock.patch.object(dg, "mac_takes_nothing", lambda tb: tb not in refused):
            again = dg.expand(profile(), base_record())
        for index, (before, after) in enumerate(zip(members, again)):
            if index in (0, 3):
                self.assertEqual(after.record["tb"]["seed"], after.record["grant_id"] + "#1")
                self.assertNotEqual(after.grant.tb, before.grant.tb)
                self.assertEqual(len(after.grant.tb), len(before.grant.tb))
            else:
                self.assertEqual((after.record, after.grant.tb), (before.record, before.grant.tb))
        with mock.patch.object(dg, "mac_takes_nothing", lambda tb: False), \
                self.assertRaisesRegex(dg.DuGrantsError, "no transport block of the member inner-s07 is one the MAC"):
            dg.expand(profile(), base_record())

    def test_where_the_pinned_source_is_present_it_holds_the_lines_both_readings_mirror(self):
        try:
            source = native_du.native_adapter.locked_source()
        except (OSError, ValueError, KeyError):
            self.skipTest("ext/lock.json names no OCUDU source")
        if not all((source / name).is_file() for name in PIN_LINES):
            self.skipTest("the pinned OCUDU source is not hydrated on this host")
        for name, lines in PIN_LINES.items():
            text = " ".join((source / name).read_text(encoding="utf-8", errors="replace").split())
            for line in lines:
                self.assertIn(line, text, f"{name} no longer holds: {line}")
        self.assertEqual(dg.PIN_MAX_BLOCKS, 275)
        self.assertEqual((dg.MAC_MAX_SUBPDUS, dg.MAC_PADDING, dg.MAC_LENGTH_CES), (4096, 0b111111, (0b111100, 0b111110)))
        self.assertEqual(dg.MAC_CE_BYTES, {0: 8, 0b110100: 6, 0b111001: 2, 0b111010: 2, 0b111011: 1, 0b111101: 1})
        self.assertEqual((dg.MAC_SDU_LCIDS, dg.MAC_RESERVED_LCIDS), (range(1, 33), range(33, 52)))


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.missing = [tool for tool in ("cmake", "ctest", "c++") if shutil.which(tool) is None]
        if cls.missing:
            return
        cls.temporary = tempfile.TemporaryDirectory()
        cls.build = Path(cls.temporary.name) / "build"
        steps = (["cmake", "-S", str(DU), "-B", str(cls.build)], ["cmake", "--build", str(cls.build), "-j2"])
        cls.log = ""
        for step in steps:
            done = subprocess.run(step, capture_output=True, text=True, check=False)
            cls.log += done.stdout + done.stderr
            if done.returncode != 0:
                cls.missing = None
                break

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "temporary", None):
            cls.temporary.cleanup()

    def setUp(self):
        if self.missing:
            self.skipTest("the native cores need " + ", ".join(self.missing))
        if self.missing is None:
            self.fail("the native cores did not build on their own:\n" + self.log[-3000:])

    def test_the_cores_build_on_their_own_without_a_warning_and_without_an_upstream_header(self):
        self.assertNotIn("warning:", self.log)
        for name in ("grant_core.h", "grant_core.cpp", "du_session.h", "du_session.cpp"):
            self.assertNotRegex((DU / name).read_text(), r'#include\s+[<"](ocudu|cuda|nlohmann)', name)
        for name in ("ingress_core.h", "ingress_core.cpp"):
            self.assertNotRegex((INGRESS / name).read_text(), r'#include\s+[<"](ocudu|cuda|nlohmann)', name)

    def test_every_native_unit_case_passes(self):
        result = subprocess.run(["ctest", "--output-on-failure"], cwd=self.build, capture_output=True, text=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr)
        passed = set(re.findall(r"Test +#\d+: (\S+) \.+ +Passed", result.stdout))
        wanted = {f"grant_core_{case}" for case in GRANT_CASES} | {f"du_session_{case}" for case in SESSION_CASES} \
            | {f"ingress_core_{case}" for case in INGRESS_CASES}
        self.assertEqual(passed, wanted)
        self.assertIn(f"100% tests passed, 0 tests failed out of {len(wanted)}", result.stdout)

    def test_the_records_of_the_native_core_are_counted_again_in_python_without_a_violation(self):
        with tempfile.TemporaryDirectory() as temp:
            done = subprocess.run([str(self.build / "grant_core_test"), "--records", temp], capture_output=True, text=True,
                                  check=False)
            self.assertEqual(done.returncode, 0, done.stderr)
            lines = dg.read_lines(Path(temp) / "grants.jsonl", dg.GRANT_SCHEMA)
            radio = dg.read_lines(Path(temp) / "radio.jsonl", dg.RADIO_SCHEMA)
        # The set of that scripted run: blocks 0 to 50 and blocks 10 to 33 over the uplink slots 7, 8 and 9.
        members, sizes = [], []
        for slot in (7, 8, 9):
            for name, start, count in (("full", 0, 51), ("mid", 10, 24)):
                members.append({"member_id": f"{name}-s{slot}", "cell": 0, "rnti": 4660, "slot": slot, "bwp_start": 0,
                                "bwp_size": 51, "prb_start": start, "prb_count": count, "symbol_start": 0,
                                "symbol_count": 14, "mcs_table": "qam64", "mcs_index": 10, "rv": 0, "layers": 1,
                                "dmrs_type": 1, "dmrs_symbol_mask": 2052, "dmrs_cdm_groups": 2, "dmrs_scrambling_id": 1,
                                "n_scid": 0, "n_id": 1})
                sizes.append(8 + 3 * count)
        plan = {"members": members, "order": ["good", "good", "bad"],
                "stimuli": [{"stimulus_id": "good"}, {"stimulus_id": "bad"}]}
        found = dg.account(lines, radio, plan, sizes)
        self.assertEqual(found["violations"], [])
        self.assertEqual((found["offered"], found["keys"], found["epochs"], found["sfn_wraps"]), (9, 9, 2, 1))
        self.assertEqual(found["admissions"], {"admitted": 8, "no_stimulus": 1, "late": 0})
        self.assertEqual({name: count for name, count in found["outcomes"].items() if count},
                         {"decoded": 5, "crc_fail": 2, "no_stimulus": 1, "canceled": 1})
        # Frame 1023 and frame 0: the absolute slot goes on, and no key is used twice.
        self.assertEqual([line["sfn"] for line in lines[:6]], [1023] * 3 + [0] * 3)
        self.assertEqual([line["absolute_slot"] for line in lines[:6]], [20467, 20468, 20469, 20487, 20488, 20489])
        # The grant of blocks 0 to 24: listed once, as no_stimulus, compared with no block and in no window.
        outside = [line for line in lines if line["allocation"]["prb_count"] == 25]
        self.assertEqual(len(outside), 1)
        result = radio[outside[0]["sequence"]]
        self.assertEqual((outside[0]["admission"], outside[0]["reason"], outside[0]["member"], result["outcome"]),
                         ("no_stimulus", "prb", None, "no_stimulus"))
        self.assertEqual((result["bytes_equal"], result["kept"], result["grid_generation"], result["stage"]),
                         (None, None, None, "offered"))
        self.assertNotIn("no_stimulus", {name for item in found["classes"] for name in item["outcomes"]})
        # The account sees what it is there to see.
        for change, message in ((lambda g, r: g[1].update(key=g[0]["key"]), "a join collision"),
                                (lambda g, r: g[3].update(absolute_slot=7), "is the absolute slot 20487 of its epoch"),
                                (lambda g, r: g[outside[0]["sequence"]].update(admission="admitted"),
                                 "a grant outside the declared set"),
                                (lambda g, r: r[0].update(outcome="crc_fail"), "do not end as crc_fail"),
                                (lambda g, r: g[2].update(stimulus=0), "the order gives it the stimulus bad"),
                                (lambda g, r: r.pop(), "grants.jsonl holds 9 lines and radio.jsonl 8")):
            changed_lines, changed_radio = json.loads(json.dumps(lines)), json.loads(json.dumps(radio))
            change(changed_lines, changed_radio)
            violations = dg.account(changed_lines, changed_radio, plan, sizes)["violations"]
            self.assertTrue(any(message in text for text in violations), (message, violations[:2]))

    def test_the_plan_the_python_side_writes_holds_the_fields_the_native_reader_requires(self):
        reader = (DU / "du_plan.h").read_text()

        def required(where):
            match = re.search(r'keys\(\s*' + where + r'[^{]*\{([^}]*)\}', reader)
            return set(re.findall(r'"([a-z_0-9]+)"', match[1]))

        made = profile()
        members = dg.expand(made, base_record())
        stimuli = [{"stimulus_id": "flat", "kind": "flat", "expect": "decoded",
                    "grids": [{"path": "/g", "sha256": "ab" * 32}] * len(members)}]
        plan = dg.du_plan("run", "arm", "/out", made, members, ["/tb"] * len(members), stimuli, ["flat"],
                          {"max_grants": 8, "stop_after_grants": 4, "window_slots": 64, "completion_slots": 16,
                           "keep_blocks": 0}, {"mode": "o3", "copy_stream": "producer", "timeout_us": 2000, "keep": 2})
        self.assertEqual(set(plan), required(r'root, "the plan",'))
        self.assertEqual(set(plan["cell"]), required(r'cell, "cell",'))
        self.assertEqual(set(plan["limits"]), required(r'limits, "limits",'))
        self.assertEqual(set(plan["tap"]), required(r'tap, "tap",'))
        self.assertEqual(set(plan["members"][0]), required(r'entry, where,\s*'))
        self.assertEqual(set(plan["members"][0]), set(dg.MEMBER_FIELDS))
        self.assertEqual(set(plan["stimuli"][0]), {"stimulus_id", "kind", "expect", "grids"})
        self.assertIn('keys(entry, where, {"stimulus_id", "kind", "expect", "grids"});', reader)
        self.assertRegex((DU / "du_session.h").read_text(), rf'PLAN_SCHEMA\s+= "{dg.PLAN_SCHEMA}"')
        self.assertRegex((DU / "du_runtime.h").read_text(), rf'PLAN_VARIABLE\s+= "{dg.PLAN_VARIABLE}"')


class TwoPartsTests(unittest.TestCase):
    """The binding is written in two parts. The first reads the scheduler's result and moves with the L2."""

    def test_the_scheduler_side_names_no_header_of_a_phy_and_the_receiver_side_names_them(self):
        for name in SCHEDULER_SIDE + ("du_runtime.h", "du_runtime.cpp", "du_plan.h", "du_session.h", "grant_core.h"):
            text = (DU / name).read_text()
            self.assertNotRegex(text, r'#include\s+"ocudu/phy/', name)
            self.assertNotRegex(text, r'#include\s+"(estimate_|pusch_)', name)
        self.assertRegex((DU / "phy_handoff.cpp").read_text(), r'#include "ocudu/phy/upper/upper_phy_rx_results_notifier.h"')
        self.assertRegex((INGRESS / "upper_phy_grid.cpp").read_text(), r'#include "ocudu/phy/')
        # One interface between the parts: the receiver's side is reached through the runtime header alone.
        self.assertNotRegex((DU / "phy_handoff.cpp").read_text(), r'#include "sched_binding.h"')
        self.assertNotRegex((DU / "sched_binding.cpp").read_text(), r"upper_phy|pusch_processor|resource_grid")

    def test_the_build_compiles_the_scheduler_side_without_the_phy_headers_and_wraps_two_functions(self):
        cmake = (DU / "CMakeLists.txt").read_text()
        self.assertIn("add_library(du_scheduler_side OBJECT sched_binding.cpp du_high_wrap.cpp du_runtime.cpp)", cmake)
        self.assertIn('if(NOT entry STREQUAL "phy")', cmake)
        self.assertIn("add_test(NAME du_scheduler_side_without_phy_headers", cmake)
        self.assertIn("add_test(NAME du_scheduler_side_dependencies", cmake)
        self.assertIn('"-Wl,--wrap=${OCUDU_GNB_SYMBOL_MAKE_DU_HIGH}" "-Wl,--wrap=${OCUDU_GNB_SYMBOL_MAKE_DU_LOW}"', cmake)
        self.assertEqual(len(re.findall(r"-Wl,--wrap=", cmake)), 3)  # the DU twice, the list of the scheduler's side once
        self.assertIn('add_executable(du_gnb "${OCUDU_GNB_SOURCE}" replay_unit.cpp phy_handoff.cpp', cmake)
        tap_cases = re.search(r"set\(DU_LOW_TAP_CASES ([^)]*)\)", cmake)[1].split()
        self.assertIn("add_test(NAME du_low_tap_${case} COMMAND du_low_tap_test ${case})", cmake)
        for case in native_du.CTEST_REQUIRED:
            if case.startswith("du_low_tap_"):  # registered by the loop over the cases of that target
                self.assertIn(case[len("du_low_tap_"):], tap_cases)
            else:
                self.assertIn(f"add_test(NAME {case}", cmake)
        for name, entry in native_du.ENTRIES.items():
            self.assertIn(f"ISAC_SYMBOL_{name}", (DU / ("du_high_wrap.cpp" if name == "MAKE_DU_HIGH"
                                                        else "phy_handoff.cpp")).read_text())
            self.assertRegex(entry["symbol"], r"^_ZN5ocudu3odu\d+make_")
        listed = re.findall(r'\{"(ocudu::[A-Za-z_:0-9]+)", "(include/ocudu/[a-z_/0-9]+\.h)"\}',
                            (DU / "sched_binding.cpp").read_text())
        self.assertGreaterEqual(len(listed), 12)
        self.assertFalse([path for _, path in listed if "/phy/" in path])

    def pinned_source(self):
        """The pinned OCUDU source and a C++ compiler, or a skip where one of them is absent."""
        try:
            source = native_du.native_adapter.locked_source()
        except (OSError, ValueError, KeyError):
            self.skipTest("ext/lock.json names no OCUDU source")
        compiler = shutil.which("c++")
        if not (source / "include/ocudu/phy").is_dir() or not (source / "external/fmt/include").is_dir() or not compiler:
            self.skipTest("the pinned OCUDU source is not hydrated on this host, or it has no C++ compiler")
        return source, compiler

    def test_the_receiver_side_stands_in_the_one_connection_and_connects_nothing_itself(self):
        handoff, tap = (DU / "phy_handoff.cpp").read_text(), (DU / "du_low_tap.h").read_text()
        # The upper PHY of the pinned source accepts one connection of its results. The only call
        # of the adapter that connects one is the forwarding call of the DU low it hands on.
        code = "\n".join(line for line in handoff.splitlines() if not line.lstrip().startswith("//"))
        self.assertNotIn("set_rx_results_notifier", code)
        self.assertNotRegex(handoff, r"make_o_du_low|o_du_low_factory\.h|fapi_adaptor")
        self.assertEqual(re.findall(r"\w+\.set_rx_results_notifier\(([^;]*)\);", tap), ["bind(cell, notifier)"])
        self.assertIn('#include "du_low_tap.h"', handoff)
        self.assertIn("new tapped_du_low(std::move(low), nof_cells, &bind_receiver)", handoff)
        self.assertIn("real_make_du_low(config, std::move(deps))", handoff)
        self.assertRegex(tap, r"class tapped_upper_phy final : public ocudu::upper_phy\b")
        self.assertRegex(tap, r"class tapped_du_low final : public ocudu::odu::du_low\b")
        self.assertNotRegex(tap, r'#include\s+"(?!ocudu/du/du_low/du_low\.h|ocudu/phy/upper/upper_phy\.h)')
        for other in (DU / "replay_unit.cpp", DU / "du_runtime.cpp", DU / "sched_binding.cpp", DU / "du_high_wrap.cpp",
                      INGRESS / "upper_phy_grid.cpp"):
            self.assertNotIn("set_rx_results_notifier", other.read_text(), other.name)
        entry = native_du.ENTRIES["MAKE_DU_LOW"]
        self.assertEqual((entry["function"], entry["header"]),
                         ("ocudu::odu::make_du_low", "include/ocudu/du/du_low/du_low_factory.h"))
        self.assertIn('"ocudu::odu::make_du_low"', handoff)
        self.assertIn('current->seam(SEAM_RECEIVER, "ocudu::odu::make_du_low");', (DU / "du_runtime.cpp").read_text())
        cmake = (DU / "CMakeLists.txt").read_text()
        self.assertEqual(tuple(re.search(r"set\(DU_LOW_TAP_CASES ([^)]*)\)", cmake)[1].split()), TAP_CASES)
        self.assertIn("add_executable(du_low_tap_test tests/du_low_tap_test.cpp)", cmake)
        self.assertIn('PASS_REGULAR_EXPRESSION "du_low_tap_test: ${case}: passed"', cmake)
        for case in TAP_CASES:
            self.assertIn(f"du_low_tap_{case}", native_du.CTEST_REQUIRED)
            self.assertIn(f'name == "{case}"', (DU / "tests/du_low_tap_test.cpp").read_text())
        self.assertIn(f'"{PIN_REFUSAL}"', (DU / "tests/du_low_tap_test.cpp").read_text())
        self.assertIn(f'#include "{PIN_WRAPPER}.h"', (DU / "tests/du_low_tap_test.cpp").read_text())
        for case in STAND_CASES:
            self.assertIn(f'name == "{case}"', (DU / "tests/du_handoff_stand.cpp").read_text())

    def test_where_the_pinned_source_is_present_the_one_connection_holds_against_its_notifier(self):
        source, compiler = self.pinned_source()
        if shutil.which("nm") is None:
            self.skipTest("the stand of the receiver's side needs nm")

        def text(path):
            return re.sub(r"\s+", " ", (source / path).read_text(errors="replace"))

        # What the binding relies on, read from the pinned source itself: the upper PHY hands the
        # notifier of its results to a wrapper that takes one and refuses a second, the O-DU low
        # makes that one connection, and it reaches the upper PHY through the DU low that
        # make_du_low returned, from another file than the one that defines make_du_low.
        self.assertIn(f'report_fatal_error_if_not(!rx_results_notifier, "{PIN_REFUSAL}"); rx_results_notifier = &n;',
                      text(PIN_WRAPPER + ".cpp"))
        self.assertIn("void upper_phy_impl::set_rx_results_notifier(upper_phy_rx_results_notifier& notifier) "
                      "{ rx_results_notifier->connect(notifier); }", text("lib/phy/upper/upper_phy_impl.cpp"))
        low = text("lib/du/du_low/o_du_low_impl.cpp")
        self.assertEqual(low.count("set_rx_results_notifier("), 1)
        self.assertIn("du_lo->get_upper_phy(i)", low)
        factory = text("lib/du/du_low/o_du_low_factory.cpp")
        self.assertEqual(factory.count("make_du_low("), 1)
        self.assertIn("auto du_lo = make_du_low(config.du_low_cfg, std::move(du_low_deps));", factory)
        self.assertIn("std::make_unique<o_du_low_impl>(std::move(du_lo),", factory)
        self.assertIn("ocudu::odu::make_du_low(const du_low_config& config, du_low_dependencies&& deps)",
                      text("lib/du/du_low/du_low_factory.cpp"))
        # Every function of the two interfaces is one the DU low of the adapter hands on.
        tap = (DU / "du_low_tap.h").read_text()
        for header in ("include/ocudu/phy/upper/upper_phy.h", "include/ocudu/du/du_low/du_low.h"):
            declared = re.findall(r"virtual [^;~]*?(\w+)\([^;]*\)(?: const)? = 0;", text(header))
            self.assertGreaterEqual(len(declared), 3, header)
            for name in declared:
                self.assertRegex(tap, rf"\b{name}\([^;{{]*\)(?: const)? override", f"{header}: {name}")

        symbol = native_du.ENTRIES["MAKE_DU_LOW"]["symbol"]
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            flags = [compiler, "-std=gnu++17", "-O1", "-Wall", "-Wshadow", "-fno-rtti", "-DFMT_HEADER_ONLY",
                     "-I", str(DU), "-I", str(INGRESS), "-I", str(ADAPTER / "replay"), "-I", str(source / "include"),
                     "-I", str(source / "external/fmt/include"), "-I", str(source / "external"), "-I", str(source)]

            def compile_to(name, path, *more):
                done = subprocess.run(flags + list(more) + ["-c", str(path), "-o", str(temp / name)], capture_output=True,
                                      text=True, check=False)
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])
                # A warning in a file of the binding fails this test. Those of the pinned headers are
                # not ours, and the accepted cores are compiled by their own build with their own flags.
                self.assertNotRegex(done.stderr, r"native/ocudu_adapter/du/[^\n]*warning:", done.stderr[-3000:])
                return str(temp / name)

            def link(name, objects, *more):
                done = subprocess.run([compiler] + objects + list(more) + ["-lpthread", "-o", str(temp / name)],
                                      capture_output=True, text=True, check=False)
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])
                return str(temp / name)

            wrapper = compile_to("wrapper.o", source / (PIN_WRAPPER + ".cpp"))
            # 1. The DU low of the adapter against the wrapper of the pinned source.
            tool = link("du_low_tap_test", [compile_to("tap.o", DU / "tests/du_low_tap_test.cpp"), wrapper])
            for case in TAP_CASES:
                done = subprocess.run([tool, case], capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn(f"du_low_tap_test: {case}: passed", done.stdout)
            self.assertIn(f'the pinned source said "OCUDU FATAL ERROR: {PIN_REFUSAL}"', done.stdout)

            # 2. The receiver's side as the DU compiles it, entered through --wrap as in the DU.
            objects = [compile_to(f"part{part}.o", DU / "tests/du_handoff_stand.cpp", f"-DISAC_STAND_PART={part}")
                       for part in (1, 2, 3)]
            objects.append(compile_to("phy_handoff.o", DU / "phy_handoff.cpp", f"-DISAC_SYMBOL_MAKE_DU_LOW={symbol}"))
            objects += [compile_to(path.stem + ".o", path) for path in
                        (DU / "du_session.cpp", DU / "grant_core.cpp", INGRESS / "ingress_core.cpp",
                         ADAPTER / "replay/replay_core.cpp")]
            # The object that plays the DU low factory defines the symbol the build script names,
            # the object that plays the O-DU low refers to it, and the receiver's side wraps it.
            names = {name: subprocess.run(["nm", "-g", str(temp / name)], capture_output=True, text=True, check=True).stdout
                     for name in ("part1.o", "part2.o", "phy_handoff.o")}
            self.assertRegex(names["part1.o"], rf"\bT {symbol}\b")
            self.assertRegex(names["part2.o"], rf"\bU {symbol}\b")
            self.assertRegex(names["phy_handoff.o"], rf"\bT __wrap_{symbol}\b")
            self.assertRegex(names["phy_handoff.o"], rf"\bU __real_{symbol}\b")
            stand = link("du_handoff_stand", objects + [wrapper], f"-Wl,--wrap={symbol}")
            for case in STAND_CASES:
                scratch = temp / f"stand-{case}"
                scratch.mkdir()
                done = subprocess.run([stand, case, str(scratch)], capture_output=True, text=True, timeout=60, check=False)
                if case == "tap_without_route":
                    self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                    self.assertIn("du_gnb: the plan asks for the tap 'o3', and this executable was built without the "
                                  "route", done.stderr)
                    continue
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn(f"du_handoff_stand: {case}: passed", done.stdout)
            report = json.loads((temp / "stand-session/du/du_run.json").read_text())
            seams = {item["name"]: item for item in report["seams"]}
            self.assertEqual((seams["receiver"]["symbol"], seams["receiver"]["installed"], seams["receiver"]["calls"]),
                             ("ocudu::odu::make_du_low", True, 7))
            radio = dg.read_lines(temp / "stand-session/du/radio.jsonl", dg.RADIO_SCHEMA)
            self.assertEqual([line["outcome"] for line in radio],
                             ["decoded", "decoded", "crc_fail", "decoded", "decoded", "crc_fail"])
            # The control: the same objects without the option. Nothing stands in the connection,
            # the DU low is the one of the pinned source, and the case with a session says so.
            plain = link("du_handoff_plain", objects + [wrapper], f"-Wl,--defsym=__real_{symbol}={symbol}")
            scratch = temp / "plain"
            scratch.mkdir()
            done = subprocess.run([plain, "session", str(scratch)], capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertIn("low.get() != static_cast<ocudu::odu::du_low*>(stand::made)", done.stderr)

    def test_where_the_pinned_source_is_present_the_scheduler_side_compiles_without_the_phy_headers(self):
        source, compiler = self.pinned_source()
        with tempfile.TemporaryDirectory() as temp:
            mirror = Path(temp) / "include/ocudu"
            mirror.mkdir(parents=True)
            for entry in (source / "include/ocudu").iterdir():
                if entry.name != "phy":
                    (mirror / entry.name).symlink_to(entry)
            command = [compiler, "-std=gnu++17", "-fsyntax-only", "-I", str(DU), "-I", str(INGRESS),
                       "-I", str(ADAPTER / "replay"), "-I", str(mirror.parent), "-I", str(source / "external/fmt/include"),
                       "-I", str(source / "external"), "-DISAC_SYMBOL_MAKE_DU_HIGH=isac_unit_symbol"]
            for name in ("sched_binding.cpp", "du_high_wrap.cpp"):
                done = subprocess.run(command + ["-MMD", "-MF", str(Path(temp) / (name + ".d")), str(DU / name)],
                                      capture_output=True, text=True, check=False)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                dependencies = (Path(temp) / (name + ".d")).read_text()
                self.assertIn("/ocudu/scheduler/" if name == "sched_binding.cpp" else "/ocudu/du/", dependencies)
                self.assertNotIn("/ocudu/phy/", dependencies)
            # The control: the same compilation of a file that reads a header of the PHY fails.
            (Path(temp) / "reads_phy.cpp").write_text('#include "sched_binding.h"\n'
                                                      '#include "ocudu/phy/upper/upper_phy_rx_results_notifier.h"\n')
            control = subprocess.run(command + [str(Path(temp) / "reads_phy.cpp")], capture_output=True, text=True,
                                     check=False)
            self.assertNotEqual(control.returncode, 0)
            self.assertIn("ocudu/phy/upper/upper_phy_rx_results_notifier.h", control.stderr)


class AttachOrderTests(unittest.TestCase):
    """du_gnb holds the scheduler of the pinned source with one correction, compiled into it by its build."""

    def test_the_correction_is_one_call_in_one_function_and_the_build_links_it_in_front_of_the_archive(self):
        patch = native_du.SCHED_PATCH.read_text(encoding="ascii")
        hunk = patch[patch.index("--- a/"):]
        self.assertEqual((hunk.count("\n@@ "), hunk.count("\n--- a/")), (1, 0))
        self.assertIn(f"--- a/{native_du.SCHED_SOURCE}\n+++ b/{native_du.SCHED_SOURCE}\n", hunk)
        added = [line[1:].strip() for line in hunk.splitlines() if line.startswith("+") and not line.startswith("+++")]
        removed = [line for line in hunk.splitlines() if line.startswith("-") and not line.startswith("---")]
        self.assertFalse(removed)   # the correction adds, and changes no line of the pinned source
        code = [line for line in added if line and not line.startswith("//")]
        self.assertEqual(code, ["if (not ue_cc.is_in_fallback_mode()) {", native_du.SCHED_CALL,
                                "#ifdef ISAC_DU_SCHEDULER_ATTACH", "ISAC_DU_SCHEDULER_ATTACH();", "#endif", "}"])
        self.assertIn(native_du.SCHED_SOURCE_SHA256, patch.replace("\n", " "))
        # The hook: one header, read by the one corrected translation unit, defines the marker once.
        hook = native_du.SCHED_HOOK.read_text(encoding="ascii")
        self.assertNotRegex(hook, r"#include")
        self.assertIn("const unsigned isac_du_scheduler_correction = 1;", hook)
        self.assertIn("#define ISAC_DU_SCHEDULER_ATTACH() isac_du_scheduler_attach()", hook)
        for path in list(DU.glob("*.cpp")) + list(DU.glob("*.h")) + list(INGRESS.glob("*.cpp")) + list(DU.glob("tests/*.cpp")):
            self.assertNotIn('#include "sched_attach_hook.h"', path.read_text(), path.name)
        # The runtime: the reference to the marker is weak, the seam is registered before the DU is
        # built, and the hook counts without a lock and without a session.
        runtime = (DU / "du_runtime.cpp").read_text()
        self.assertIn("extern const unsigned isac_du_scheduler_correction __attribute__((weak));", runtime)
        self.assertIn('current->seam(SEAM_ATTACH, "ocudu::ue_cell_event_manager::handle_harq_ind")', runtime)
        self.assertIn("current->installed(SEAM_ATTACH);", runtime)
        self.assertRegex((DU / "du_runtime.h").read_text(), r'SEAM_ATTACH\s+= "scheduler_attach"')
        self.assertIn('ATTACH_SEAM = "scheduler_attach"', (ROOT / "tests/integration/du_grants.py").read_text())
        # The build: the corrected copy is one object, compiled with the recipe of its own target and
        # the hook, and linked into du_gnb alone. A test of the build reads the link map.
        cmake = (DU / "CMakeLists.txt").read_text()
        self.assertIn('add_library(du_scheduler_attach OBJECT "${OCUDU_SCHED_SOURCE}")', cmake)
        self.assertIn('"SHELL:-include \\"${CMAKE_CURRENT_SOURCE_DIR}/sched_attach_hook.h\\""', cmake)
        self.assertIn('target_include_directories(du_scheduler_attach PRIVATE "${OCUDU_SCHED_ORIGIN_DIR}" '
                      "${OCUDU_SCHED_INCLUDES})", cmake)
        self.assertEqual(cmake.count("$<TARGET_OBJECTS:du_scheduler_attach>"), 2)   # du_gnb, and the test of its map
        self.assertRegex(cmake, r"add_executable\(du_gnb [^)]*\$<TARGET_OBJECTS:du_scheduler_attach>\)")
        self.assertIn('"-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/du_gnb.map"', cmake)
        self.assertIn(f"add_test(NAME {native_du.SCHED_TEST} COMMAND", cmake)
        self.assertIn(native_du.SCHED_TEST, native_du.CTEST_REQUIRED)
        self.assertIn("tools/linked_member.cmake", cmake)
        self.assertEqual((native_du.SCHED_ARCHIVE, native_du.SCHED_MEMBER, native_du.SCHED_TARGET),
                         ("libocudu_sched.a", "ue_event_manager.cpp.o", "ue_sched"))
        # Neither the patch series of the receiver nor a frozen file holds it: it is a file of the DU.
        self.assertEqual(native_du.SCHED_PATCH.parent, DU / "pin")
        self.assertFalse([path.name for path in (ROOT / "patches/ocudu").iterdir() if "sched" in path.name])

    def test_the_check_of_the_link_map_passes_on_the_corrected_object_alone(self):
        if shutil.which("cmake") is None:
            self.skipTest("the check of the link map is a CMake script")
        script = DU / "tools/linked_member.cmake"
        archive, member = "/receiver/lib/scheduler/" + native_du.SCHED_ARCHIVE, native_du.SCHED_MEMBER
        ours = "/du/CMakeFiles/du_scheduler_attach.dir/__/pin-scheduler/ue_event_manager.cpp.o"
        other = f"{archive}(ue_fallback_scheduler.cpp.o)\n                              gnb.cpp.o (symbol)\n"
        cases = (("corrected", other + f" .text 0x0 0x10 CMakeFiles/du_scheduler_attach.dir/__/pin-scheduler/{member}\n", 0,
                  f"linked_member: the link holds the corrected object and not the member {member} of "
                  f"{native_du.SCHED_ARCHIVE}"),
                 ("both", other + f"{archive}({member})\n .text 0x0 0x10 CMakeFiles/du_scheduler_attach.dir/__/"
                  f"pin-scheduler/{member}\n", 1, f"the linker pulled {member} out of {native_du.SCHED_ARCHIVE}"),
                 ("pinned", other + f"{archive}({member})\n", 1, f"the linker pulled {member} out of"),
                 ("neither", other, 1, "the map does not name the corrected object"),
                 ("no scheduler", " .text 0x0 0x10 something.o\n", 1, "the check read nothing"))
        with tempfile.TemporaryDirectory() as temp:
            for name, text, status, said in cases:
                with self.subTest(map=name):
                    path = Path(temp) / f"{name.replace(' ', '_')}.map"
                    path.write_text(text)
                    done = subprocess.run(["cmake", f"-DMAP={path}", f"-DARCHIVE={archive}", f"-DMEMBER={member}",
                                           f"-DOBJECTS={ours}", "-P", str(script)], capture_output=True, text=True,
                                          check=False)
                    self.assertEqual(done.returncode != 0, bool(status), done.stdout + done.stderr)
                    self.assertIn(said, re.sub(r"\s+", " ", done.stdout + done.stderr))
            done = subprocess.run(["cmake", f"-DMAP={temp}/absent.map", f"-DARCHIVE={archive}", f"-DMEMBER={member}",
                                   f"-DOBJECTS={ours}", "-P", str(script)], capture_output=True, text=True, check=False)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("the linker wrote no map", done.stderr)

    def test_where_the_pinned_source_is_present_the_correction_applies_to_it_and_compiles_as_the_du_compiles_it(self):
        try:
            source = native_du.native_adapter.locked_source()
        except (OSError, ValueError, KeyError):
            self.skipTest("ext/lock.json names no OCUDU source")
        compiler = shutil.which("c++")
        if not (source / native_du.SCHED_SOURCE).is_file() or not (source / "external/fmt/include").is_dir() \
                or not compiler or shutil.which("nm") is None:
            self.skipTest("the pinned OCUDU source is not hydrated on this host, or it has no C++ compiler or no nm")
        # What the correction rests on, read from the pinned source itself.
        for name, lines in ATTACH_LINES.items():
            text = re.sub(r"\s+", " ", (source / name).read_text(errors="replace"))
            for line in lines:
                self.assertIn(line, text, name)
        pinned = (source / native_du.SCHED_SOURCE).read_text(encoding="utf-8")
        self.assertEqual(native_du.native_adapter.digest(source / native_du.SCHED_SOURCE), native_du.SCHED_SOURCE_SHA256)
        # Three places of the pinned source add a UE to its slices when it leaves fallback. The
        # acknowledgement of the contention resolution is the fourth way out, and the correction is its call.
        self.assertEqual(pinned.count("slice_sched.config_applied("), 3)
        corrected = native_du.apply_hunks(pinned, native_du.SCHED_PATCH.read_text(encoding="ascii"), native_du.SCHED_SOURCE)
        self.assertEqual(corrected.count("slice_sched.config_applied("), 4)
        self.assertEqual(len(corrected.splitlines()) - len(pinned.splitlines()), 10)
        at = corrected.index("ue_db.handle_conres_ce_outcome(ue_cc.ue_index, true);")
        self.assertLess(at, corrected.index(native_du.SCHED_CALL, at))
        self.assertLess(corrected.index(native_du.SCHED_CALL, at), corrected.index("// Notify metrics handler with HARQ", at))
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / "copy").mkdir()
            copy = temp / "copy" / native_du.SCHED_SOURCE.name
            copy.write_text(corrected, encoding="utf-8")
            flags = [compiler, "-std=gnu++17", "-O0", "-Wall", "-Wshadow", "-fno-rtti", "-I", str(DU), "-I", str(INGRESS),
                     "-I", str(ADAPTER / "replay"), "-I", str(source / "include"), "-I", str(source / "external/fmt/include"),
                     "-I", str(source / "external"), "-I", str(source)]

            def compile_to(name, path, *more):
                done = subprocess.run(flags + list(more) + ["-c", str(path), "-o", str(temp / name)], capture_output=True,
                                      text=True, check=False)
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])
                self.assertNotRegex(done.stderr, r"(native/ocudu_adapter/du|sched_attach_hook)[^\n]*warning:", done.stderr[-3000:])
                return subprocess.run(["nm", "-g", str(temp / name)], capture_output=True, text=True, check=True).stdout

            # The copy lies outside the source: the headers it names beside itself are found in the
            # directory it was copied from, as the build finds them. The hook is read by -include.
            origin = ["-I", str((source / native_du.SCHED_SOURCE).parent)]
            with_hook = compile_to("corrected.o", copy, *origin, "-include", str(native_du.SCHED_HOOK))
            self.assertRegex(with_hook, r"\b[DRBG] isac_du_scheduler_correction\b")
            self.assertRegex(with_hook, r"\bU isac_du_scheduler_attach\b")
            self.assertRegex(with_hook, r"\bT _ZN5ocudu21ue_cell_event_manager\w*handle_ue_config_applied")
            # Without the hook the corrected source is the correction and nothing of the adapter.
            plain = compile_to("plain.o", copy, *origin)
            self.assertNotIn("isac_du", plain)
            # The runtime defines the hook and refers to the marker weakly, so an executable without
            # the corrected object links, and reports the seam as not installed.
            runtime = compile_to("runtime.o", DU / "du_runtime.cpp", "-DFMT_HEADER_ONLY")
            self.assertRegex(runtime, r"\bT isac_du_scheduler_attach\b")
            self.assertRegex(runtime, r"\bw isac_du_scheduler_correction\b")
            (temp / "stand.cpp").write_text(
                '#include <cstdio>\nextern "C" { extern const unsigned isac_du_scheduler_correction __attribute__((weak));\n'
                "void isac_du_scheduler_attach() noexcept; }\n"
                "int main() { isac_du_scheduler_attach();  // no session: the hook counts nothing and returns\n"
                '  std::printf("correction %u\\n", &isac_du_scheduler_correction != nullptr ? isac_du_scheduler_correction : 0U);\n'
                "  return 0; }\n")
            (temp / "marker.cpp").write_text("// stands for the corrected source: it reads the hook, and nothing else does\n")
            compile_to("stand.o", temp / "stand.cpp")
            compile_to("marker.o", temp / "marker.cpp", "-include", str(native_du.SCHED_HOOK))
            others = [str(temp / name) for name in ("stand.o", "runtime.o")]
            for name, path in (("session.o", DU / "du_session.cpp"), ("grant.o", DU / "grant_core.cpp"),
                               ("ingress.o", INGRESS / "ingress_core.cpp"), ("replay.o", ADAPTER / "replay/replay_core.cpp")):
                compile_to(name, path)
                others.append(str(temp / name))
            for objects, wanted in ((others, "correction 0"), (others + [str(temp / "marker.o")], "correction 1")):
                done = subprocess.run([compiler] + objects + ["-Wl,--defsym=_ZN7isac_du15finish_receiverEv=0", "-lpthread",
                                                               "-o", str(temp / "stand")], capture_output=True, text=True,
                                      check=False)
                self.assertEqual(done.returncode, 0, done.stderr[-3000:])
                said = subprocess.run([str(temp / "stand")], capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual((said.returncode, said.stdout.strip()), (0, wanted))


class TreeTests(unittest.TestCase):
    def test_files_are_ascii_and_do_not_name_the_project(self):
        files = [path for tree in (DU, INGRESS) for path in sorted(tree.rglob("*")) if path.is_file()]
        files += [ROOT / "src/ocudu_cuda_isac/episodes/du_grants.py", ROOT / "tests/integration/du_grants.py",
                  ROOT / "tests/unit/du_grants_double.py", ROOT / "scripts/native_du.py", ROOT / "scripts/accept_s5_1.sh",
                  ROOT / "configs/integration/du_grants.json", PROFILE, ROOT / profile()["grant_set"]["base_grant"],
                  ROOT / "experiments/splits/README.md", ROOT / "docs/interfaces/DU_GRANTS.md",
                  ROOT / "docs/interfaces/HOST_TUNING.md", ROOT / "scripts/host_state.py", ROOT / "scripts/tuning_ledger.py",
                  ROOT / "tests/unit/test_du_grants_driver.py", ROOT / "tests/unit/test_host_state.py",
                  ROOT / "tests/unit/test_tuning_ledger.py", ROOT / "tests/test_native_du.py",
                  ROOT / "tests/test_accept_s5_1.py", Path(__file__)]
        self.assertGreaterEqual(len(files), 30)
        # The working name lives on line 1 of the top-level README and nowhere else.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for path in files:
            data = path.read_bytes()
            self.assertTrue(data.isascii(), path)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), path)

    def test_the_build_lists_run_every_unit_case(self):
        cmake = (DU / "CMakeLists.txt").read_text()
        self.assertEqual(tuple(re.search(r"set\(GRANT_CORE_CASES ([^)]*)\)", cmake)[1].split()), GRANT_CASES)
        self.assertEqual(tuple(re.search(r"set\(DU_SESSION_CASES ([^)]*)\)", cmake)[1].split()), SESSION_CASES)
        self.assertEqual(tuple(re.search(r"set\(INGRESS_CORE_CASES ([^)]*)\)",
                                         (INGRESS / "CMakeLists.txt").read_text())[1].split()), INGRESS_CASES)
        top = (ADAPTER / "CMakeLists.txt").read_text()
        # The ingress is listed directly before the DU, which reads it. A later step may list a directory of
        # its own below the two, so the rule is held and not the end of the file.
        self.assertEqual(top.count("\nadd_subdirectory(ingress)\nadd_subdirectory(du)\n"), 1)
        self.assertEqual((top.count("add_subdirectory(ingress)"), top.count("add_subdirectory(du)")), (1, 1))
        for case in GRANT_CASES:
            self.assertIn(f'"{case}"', (DU / "tests/grant_core_test.cpp").read_text())

    def test_both_sides_share_their_strings(self):
        core = (DU / "grant_core.cpp").read_text() + (DU / "grant_core.h").read_text()
        session = (DU / "du_session.h").read_text() + (DU / "du_session.cpp").read_text()
        handoff = (DU / "phy_handoff.cpp").read_text()
        ingress = (INGRESS / "ingress_core.h").read_text()
        for schema in (dg.GRANT_SCHEMA, dg.RADIO_SCHEMA):
            self.assertIn(f'"{schema}"', core)
        self.assertIn(f'"{dg.RUN_SCHEMA}"', session + core)
        self.assertIn(f'"{dg.ESTIMATE_SCHEMA}"', handoff)
        for name in dg.OUTCOMES + dg.REASONS:
            self.assertIn(f'"{name}"', core, name)
        self.assertIn(f'"{native_du.INGRESS_ADAPTER}"', ingress)
        self.assertIn(f'"{native_du.INGRESS_SEAM}"', ingress)
        unit = (DU / "replay_unit.cpp").read_text()
        self.assertIn('"du_gnb: split "', unit)
        self.assertIn('", ingress "', unit)
        self.assertRegex(unit, rf'SPLIT_MONOLITHIC\s+= "{native_du.SPLIT}"')
        startup = "du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols, plan r, arm a, tap o3"
        self.assertEqual(dg.startup(startup)["tap"], "o3")
        self.assertRegex("du_gnb: split monolithic, no plan (ISAC_DU_PLAN is not set): the gNB", native_du.STARTUP)

    def test_the_gate_and_the_makefile_run_this_ticket(self):
        makefile = (ROOT / "Makefile").read_text()
        self.assertIn("accept-s5.1:\n\tbash scripts/accept_s5_1.sh", makefile)
        gate = (ROOT / "scripts/accept_s5_1.sh").read_text()
        for needed in ('scripts/demo_guard.py "$check"', "guard static static.txt", "guard built built.txt",
                       "guard deployed deployed.txt", "scripts/demo_guard.py lock --hold", "scripts/demo_guard.py lock --release",
                       "scripts/native_adapter.py build --o3", "scripts/native_du.py build", "scripts/native_du.py verify",
                       "tests/unit/test_du_grants.py", "tests/unit/test_du_grants_driver.py", "tests/unit/test_host_state.py",
                       "tests/unit/test_tuning_ledger.py", "tests/integration/du_grants.py", "scripts/host_state.py record",
                       "scripts/tuning_ledger.py check", "configs/integration/du_grants.json", "--suite twin",
                       '"$run_dir/static.json" experiments/demo/baseline.json'):
            self.assertIn(needed, gate, needed)
        # The guard runs static first, built after the builds and deployed last, behind the release of the host.
        places = [gate.index(text) for text in ("guard static static.txt", "scripts/native_du.py build", "guard built built.txt",
                                                "tests/integration/du_grants.py --config", "\nrelease\nif (( quick ))",
                                                "guard deployed deployed.txt")]
        self.assertEqual(places, sorted(places))
        # The quick check of the DU is the same script, and it can end in no acceptance.
        self.assertIn("du-check:\n\tbash scripts/accept_s5_1.sh --quick", makefile)
        closing = gate[gate.index('note "Evidence: $run_dir"'):]
        quick = closing[closing.index("if (( quick )); then"):closing.index("\nfi\n")]
        self.assertIn("exit 1", quick)
        self.assertIn("exit 0", quick)
        self.assertIn("NOT AN", quick)
        self.assertNotIn("BUILD ACCEPTED", quick)
        self.assertLess(closing.index("\nfi\n"), closing.index("BUILD ACCEPTED"))
        config = json.loads((ROOT / "configs/integration/du_grants.json").read_text())
        self.assertEqual((config["profile"], config["du_build"]),
                         ("experiments/splits/gnb_monolithic.json", "build/ocudu-du-o3"))
        self.assertEqual(native_du.DEFAULT_BUILD, ROOT / config["du_build"])


if __name__ == "__main__":
    unittest.main()
