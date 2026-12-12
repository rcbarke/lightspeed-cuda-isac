#!/usr/bin/env python3
"""Check the GPU instances of the station and their controls (workshop step I-13, selector mig_bridge), without a GPU.

    python tests/unit/test_mig_bridge.py -v

The unit vectors of the card, on saved inventories and on doubles (tests/unit/mig_bridge_double.py):

  * a saved inventory with two compute instances on one GPU instance, with reversed roles, with a
    wrong parent GPU, with a duplicate UUID and with too little memory is refused before a worker
    starts, each with its own reason, and a session that meets one starts no worker;
  * a valid inventory of two instances launches exactly two workers with disjoint bindings,
    through scripts/run_sharing.py and both accepted launchers, as real processes;
  * the pair checker refuses an isolated run on an instance of another size, and a measurement
    of the Spark offered as the control of a cell of the station;
  * a service time of 4 ms alone and 6 ms concurrent is a slowdown of 1.5 at the stated boundary.

Beside them: the readers of what nvidia-smi prints, the proof of a binding from a probe and from
the process table, the daemon of a cell of the station, the records of a session and its resume.

Every record that a case reads is its own (docs/dev/TESTING.md, rule 43): the study, the profile
of a host, the cell list and the protocol are those of the double, and the saved inventories lie
beside this module. The frozen configurations of I-05 and of I-11 and the list of the short chain
are read from the tree, as the accepted steps left them.

What the doubles switch off is run by nobody before the station, and is named in the page of the
step: nvidia-smi of the driver 595, the CUDA runtime in a GPU instance, the build of an engine in
an instance, and the receivers themselves.
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import mig_bridge as mb  # noqa: E402
from ocudu_cuda_isac.episodes.mig_bridge import MigError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
import host_chain as chain_tool  # noqa: E402
import mig_bridge_double as double  # noqa: E402
import run_du  # noqa: E402
import run_m1  # noqa: E402
import run_m3 as tool  # noqa: E402
import run_sharing  # noqa: E402


def module(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


# The double of the MPS control interface is the one of the unit module of I-05.
Control = module("tests/unit/test_memory_paths.py", "memory_paths_unit_double_for_mig_bridge").Control
SAVED = double.load_saved()["inventories"]
STUDY = double.own_study()


def inventory(name, host=double.STATION):
    return mb.inventory_of(SAVED[name]["answers"], host, "2026-12-12T20:00:00Z")


def layout(name):
    return double.layout_of(STUDY, SAVED[name]["layout"])


def refused(case, action, *words):
    with case.assertRaises(MigError) as caught:
        action()
    for word in words:
        case.assertIn(word, str(caught.exception))
    return str(caught.exception)


class Readers(unittest.TestCase):
    """What nvidia-smi prints, read into an inventory. What cannot be read is a problem, and nothing stands in."""

    def test_the_instances_of_a_layout_are_read_with_their_identifiers_their_profile_and_their_memory(self):
        found = inventory("two_instances")
        self.assertEqual((found["state"], found["problems"]), ("mig_on", []))
        self.assertEqual([gpu["mig"] for gpu in found["gpus"]], [{"current": "Enabled", "pending": "Enabled"}])
        self.assertEqual([(item["device"], item["name"], item["uuid"], item["gpu_instance"], item["compute_instance"],
                           item["multiprocessors"], item["memory_mib"]) for item in found["devices"]],
                         [(0, "3g.126gb", double.RECEIVER, 1, 0, 60, 124416), (1, "3g.126gb", double.SENSOR, 2, 0, 60, 124416)])
        self.assertEqual(found["read"], {"modes": "query-gpu", "devices": "nvidia-smi -L", "instances": "nvidia-smi -q",
                                         "memory": "nvidia-smi -q", "tables": "nvidia-smi mig -lgi and -lci"})
        self.assertEqual([(item["gpu_instance"], item["name"], item["placement"]) for item in found["gpu_instances"]],
                         [(1, "3g.126gb", {"start": 0, "size": 3}), (2, "3g.126gb", {"start": 4, "size": 3})])
        self.assertEqual([(item["gpu_instance"], item["compute_instance"]) for item in found["compute_instances"]],
                         [(1, 0), (2, 0)])
        # The record keeps what was printed, and its hash names what it is and not when it was read.
        self.assertIn("MIG 3g.126gb", found["raw"]["listing"]["text"])
        again = mb.inventory_of(SAVED["two_instances"]["answers"], double.STATION, "another time")
        self.assertEqual(again["identity_sha256"], found["identity_sha256"])
        self.assertIn("state MIG on", mb.inventory_said(found))
        self.assertIn("GPU instance 2 compute instance 0", mb.inventory_said(found))

    def test_the_two_states_of_the_station_and_a_host_without_the_capability_are_told_apart(self):
        self.assertEqual((inventory("mig_off")["state"], inventory("mig_off")["devices"]), ("mig_off", []))
        spark = inventory("not_capable")
        self.assertEqual((spark["state"], spark["problems"], spark["gpus"][0]["memory_mib"]), (mb.NOT_CAPABLE, [], None))
        self.assertIn("no MIG capability", mb.inventory_said(spark))

    def test_what_was_not_read_is_a_problem_of_the_record_and_nothing_takes_its_place(self):
        self.assertIn("a change of state is pending", " ".join(inventory("pending_change")["problems"]))
        self.assertIn("lists no instance", " ".join(inventory("enabled_without_an_instance")["problems"]))
        answers = dict(SAVED["two_instances"]["answers"], listing={"status": 127, "text": "No such file: nvidia-smi"})
        found = mb.inventory_of(answers, "host")
        self.assertTrue(any("nvidia-smi -L ended with status 127" in problem for problem in found["problems"]))
        nothing = mb.inventory_of({}, "host")
        self.assertIsNone(nothing["state"])
        self.assertEqual(len([problem for problem in nothing["problems"] if "was not asked" in problem]), 3)
        mixed = mb.state_of([{"gpu": 0, "current": "Enabled", "pending": "Enabled"},
                             {"gpu": 1, "current": "Disabled", "pending": "Disabled"}])
        self.assertIn("a session runs in one state", mixed[1][0])
        # An instance that is listed where no mode is enabled is said, and so is a table that counts otherwise.
        odd = mb.inventory_of(dict(SAVED["mig_off"]["answers"], listing=SAVED["two_instances"]["answers"]["listing"]), "h")
        self.assertIn("reports no enabled MIG mode", " ".join(odd["problems"]))

    def test_a_release_that_does_not_list_its_instances_leaves_the_tables_and_the_name_of_the_profile(self):
        found = inventory("two_instances_without_the_listing_of_instances")
        self.assertEqual(found["problems"], [])
        self.assertEqual([item["gpu_instance"] for item in found["devices"]], [None, None])
        self.assertEqual(found["read"]["instances"], "nvidia-smi mig -lgi and -lci, without the UUID of an instance")
        self.assertEqual(found["read"]["memory"], "the name of the profile")
        self.assertEqual(mb.profile_of("3g.126gb"), {"compute_slices": 3, "gpu_slices": 3, "nominal_memory_mib": 129024,
                                                     "spans": True, "suffix": None})
        self.assertFalse(mb.profile_of("1c.3g.126gb")["spans"])
        self.assertEqual(mb.profile_of("1g.31gb+me")["suffix"], "+me")
        self.assertIsNone(mb.profile_of("NVIDIA GB300"))

    def test_the_mode_is_read_from_the_listing_where_the_query_has_no_such_field(self):
        answers = dict(SAVED["two_instances"]["answers"], modes={"status": 0, "text": "Field is not a valid field\n"})
        found = mb.inventory_of(answers, "host")
        self.assertEqual((found["state"], found["read"]["modes"]), ("mig_on", "nvidia-smi -q"))

    def test_the_processes_of_the_driver_are_read_with_the_instance_each_runs_in(self):
        rows = [{"pid": 58866, "gi": 2, "ci": 0}, {"pid": 58867, "gi": None, "ci": None, "name": "python"}]
        for form in ("before", "after"):
            found, where = mb.processes_of(double.query(double.TWO, processes=rows, form=form))
            self.assertEqual(where, "nvidia-smi -q", form)
            self.assertEqual([(row["pid"], row["gpu_instance"], row["compute_instance"], row["name"]) for row in found],
                             [(58866, 2, 0, "sense_probe"), (58867, None, None, "python")], form)
        # The table of the guide: a row of a process is read in the box that is named "Processes", and nowhere else.
        row = "|    0    1    0      58866      C   ./BlackScholes                   253MiB |"
        guide = "\n".join(["+-----------------------------------------------------------------------------+",
                           "| Processes:                                                                  |",
                           "|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |",
                           "|        ID   ID                                                   Usage      |",
                           "|=============================================================================|", row])
        self.assertEqual(mb.parse_process_table(guide), [{"gpu": 0, "gpu_instance": 1, "compute_instance": 0, "pid": 58866,
                                                          "type": "C", "name": "./BlackScholes", "memory_mib": 253}])
        self.assertEqual(mb.parse_process_table(row), [])
        found, where = mb.processes_of(double.query(double.TWO), double.process_table(rows))
        self.assertEqual((where, [row["pid"] for row in found]), ("nvidia-smi", [58866, 58867]))
        self.assertEqual(mb.processes_of(None, None), ([], None))

    def test_the_forms_of_the_guide_are_read_as_the_guide_prints_them(self):
        gpus, devices = mb.parse_listing("GPU 0: A100-SXM4-40GB (UUID: GPU-e86cb44c-6756-fd30-cd4a-1e6da3caf9b0)\n"
                                         "  MIG 3g.20gb Device 0: (UUID: MIG-c7384736-a75d-5afc-978f-d2f1294409fd)\n"
                                         "  MIG 1c.3g.40gb  Device  1: (UUID: MIG-a28ad590-3fda-56dd-84fc-0a0b96edc58d)\n")
        self.assertEqual(gpus, [{"index": 0, "name": "A100-SXM4-40GB", "uuid": "GPU-e86cb44c-6756-fd30-cd4a-1e6da3caf9b0"}])
        self.assertEqual([(item["name"], item["device"]) for item in devices], [("3g.20gb", 0), ("1c.3g.40gb", 1)])
        self.assertEqual(mb.parse_gpu_instances("|   0  MIG 3g.20gb       9        1          4:4     |"),
                         [{"gpu": 0, "name": "3g.20gb", "profile_id": 9, "gpu_instance": 1,
                           "placement": {"start": 4, "size": 4}}])
        self.assertEqual(mb.parse_compute_instances("|   0      1       MIG 1c.3g.20gb       0         0     |"),
                         [{"gpu": 0, "gpu_instance": 1, "name": "1c.3g.20gb", "profile_id": 0, "compute_instance": 0}])
        self.assertEqual(mb.uuid_hex("MIG-c7384736-a75d-5afc-978f-d2f1294409fd"), "c7384736a75d5afc978fd2f1294409fd")
        self.assertEqual(mb.uuid_hex("C7384736A75D5AFC978FD2F1294409FD"), "c7384736a75d5afc978fd2f1294409fd")
        self.assertIsNone(mb.uuid_hex("MIG-GPU-e86cb44c/1/0"))

    def test_the_listing_of_the_station_names_the_instance_of_every_device_where_its_tables_are_not_answered(self):
        held, _ = double.load_station()
        found = mb.inventory_of(held["answers"], double.STATION, held["read_utc"])
        self.assertEqual((found["state"], found["problems"]), ("mig_on", []))
        self.assertEqual([(item["device"], item["gpu_instance"], item["compute_instance"], item["multiprocessors"],
                           item["memory_mib"]) for item in found["devices"]],
                         [(0, 1, 0, 72, 126976), (1, 2, 0, 72, 126976)])
        self.assertEqual((found["read"]["instances"], found["read"]["memory"]), ("nvidia-smi -q", "nvidia-smi -q"))
        self.assertIn("GPU instance 2 compute instance 0, 126976 MiB, 72 multiprocessors", mb.inventory_said(found))
        # The driver of the station prints the block of a device under its GPU, with no line above the blocks, and
        # its memory under another name than the listing of the saved inventories.
        text = held["answers"]["query"]["text"]
        self.assertEqual((text.count("\n    MIG Device\n"), "MIG devices" in text), (2, False))
        self.assertIn("        Shared FB Memory Usage\n            Total                                      : 126976 MiB",
                      text)
        # A user of the station is not answered by the two tables. The record keeps their words and needs neither.
        self.assertEqual([held["answers"][name]["status"] for name in ("gpu_instances", "compute_instances")], [4, 4])
        self.assertEqual((found["gpu_instances"], found["compute_instances"]), ([], []))
        self.assertTrue(found["read"]["tables"].startswith("not answered: nvidia-smi mig -lgi ended with status 4: "
                                                           "Failed to display GPU instances: Insufficient Permissions"))
        made = mb.bind(found, layout("two_instances"))
        self.assertEqual([(made[role]["device"], made[role]["gpu_instance"], made[role]["compute_instance"],
                           made[role]["memory_mib"], made[role]["memory_read_from"]) for role in mb.ROLES],
                         [(0, 1, 0, 126976, "nvidia-smi -q"), (1, 2, 0, 126976, "nvidia-smi -q")])
        self.assertIn("as nvidia-smi -q names them", made["isolation"])
        # Without that listing nothing shows two GPU instances: the binding is refused, and the refusal says what the
        # tables answered. Nothing is assumed from the names of the devices.
        blind = mb.inventory_of(dict(held["answers"], query={"status": 0, "text": ""}), double.STATION)
        refused(self, lambda: mb.bind(blind, layout("two_instances")), "does not show that the two instances",
                "not answered", "Insufficient Permissions")
        # The saved inventories keep the other form of the listing, and both are read alike.
        other = inventory("two_instances")
        self.assertIn("    MIG devices\n        MIG device\n", SAVED["two_instances"]["answers"]["query"]["text"])
        self.assertEqual((other["read"]["instances"], other["read"]["tables"]),
                         ("nvidia-smi -q", "nvidia-smi mig -lgi and -lci"))

    def test_the_tables_of_the_station_are_read_and_the_row_of_a_device_is_no_process(self):
        held, devices = double.load_station()
        self.assertEqual([(item["gpu_instance"], item["name"], item["placement"])
                          for item in mb.parse_gpu_instances(held["administrator"]["gpu_instances"])],
                         [(1, "3g.126gb", {"start": 0, "size": 4}), (2, "3g.126gb", {"start": 4, "size": 4})])
        self.assertEqual([(item["gpu_instance"], item["compute_instance"], item["name"])
                          for item in mb.parse_compute_instances(held["administrator"]["compute_instances"])],
                         [(1, 0, "3g.126gb"), (2, 0, "3g.126gb")])
        # nvidia-smi without an option prints a box of the devices above the box of the processes. A row of a device
        # begins as a row of a process does, with a GPU, a GPU instance, a compute instance and a number.
        self.assertIn("|  0    1   0   0  |              46MiB / 126976MiB   | 72      0 |", held["table"])
        self.assertIn("|  No running processes found  ", held["table"])
        self.assertEqual(mb.parse_process_table(held["table"]), [])
        self.assertEqual(mb.processes_of(held["answers"]["query"]["text"], held["table"]), ([], None))
        # The double prints both boxes with the lines of the station, and a process under the header of its box.
        self.assertTrue(held["table"].endswith(double.process_table([], devices)))
        listed = double.process_table([{"pid": 4242, "gpu": 0, "gi": 2, "ci": 0},
                                       {"pid": 4243, "gpu": 0, "gi": None, "ci": None}], devices)
        self.assertEqual([(row["pid"], row["gpu_instance"], row["compute_instance"], row["type"], row["name"])
                          for row in mb.parse_process_table(listed)],
                         [(4242, 2, 0, "C", "./sense_probe"), (4243, None, None, "C", "./sense_probe")])

    def test_an_inventory_that_was_changed_after_it_was_read_is_refused(self):
        found = json.loads(json.dumps(inventory("two_instances")))
        self.assertIs(mb.check_inventory(found), found)
        found["devices"][1]["gpu_instance"] = 1
        refused(self, lambda: mb.check_inventory(found), "changed after it was read")
        refused(self, lambda: mb.check_inventory({"schema": "other"}), mb.INVENTORY_SCHEMA)


class Binding(unittest.TestCase):
    """The unit vectors of the card: each saved inventory is refused before a worker starts, with its own reason."""

    def test_a_valid_inventory_of_two_instances_binds_each_role_to_its_own_instance(self):
        for name in ("two_instances", "two_instances_without_the_listing_of_instances"):
            made = mb.bind(inventory(name), layout(name))
            self.assertEqual((made["receiver"]["uuid"], made["sensor"]["uuid"]), (double.RECEIVER, double.SENSOR), name)
            self.assertEqual(made["variable"], "CUDA_VISIBLE_DEVICES")
            self.assertIn("two", made["isolation"] + " two")
        whole = mb.bind(inventory("two_instances"), layout("two_instances"))
        self.assertEqual((whole["receiver"]["gpu_instance"], whole["sensor"]["gpu_instance"]), (1, 2))
        self.assertEqual(whole["receiver"]["memory_read_from"], "nvidia-smi -q")
        self.assertIn("receiver 3g.126gb " + double.RECEIVER, mb.binding_said(whole))
        nominal = mb.bind(inventory("two_instances_without_the_listing_of_instances"), layout("two_instances"))
        self.assertEqual((nominal["receiver"]["memory_mib"], nominal["receiver"]["memory_read_from"]),
                         (129024, "the name of the profile"))
        self.assertIn("one compute instance each", nominal["isolation"])

    def test_every_saved_inventory_of_the_card_is_refused_with_its_own_reason(self):
        for name in ("two_compute_instances_on_one_gpu_instance", "two_compute_instances_on_one_gpu_instance_in_the_tables",
                     "reversed_roles", "wrong_parent_gpu", "duplicate_uuid", "too_little_memory", "another_profile"):
            with self.subTest(name):
                said = refused(self, lambda name=name: mb.bind(inventory(name), layout(name)), SAVED[name]["expect"])
                self.assertEqual(said, mb.printable(said), "a reason is one line of printable text")
        # Each of the five of the card, by the words of its own rule.
        self.assertIn("share its memory", refused(self, lambda: mb.bind(
            inventory("two_compute_instances_on_one_gpu_instance"), layout("two_instances"))))
        self.assertIn("device 0 holds the profile of the sensor", refused(self, lambda: mb.bind(
            inventory("reversed_roles"), layout("reversed_roles"))))
        self.assertIn("lies on GPU 1 and the layout names GPU 0", refused(self, lambda: mb.bind(
            inventory("wrong_parent_gpu"), layout("wrong_parent_gpu"))))
        self.assertIn("names one instance", refused(self, lambda: mb.bind(
            inventory("duplicate_uuid"), layout("duplicate_uuid"))))
        self.assertIn("has 9856 MiB, and the receiver needs 16384 MiB", refused(self, lambda: mb.bind(
            inventory("too_little_memory"), layout("too_little_memory"))))

    def test_a_state_that_is_not_mig_on_and_an_inventory_that_is_not_whole_bind_nothing(self):
        refused(self, lambda: mb.bind(inventory("mig_off"), layout("mig_off")), "MIG off", "where MIG is enabled")
        refused(self, lambda: mb.bind(inventory("not_capable"), layout("mig_off")), "no MIG capability")
        refused(self, lambda: mb.bind(inventory("enabled_without_an_instance"), layout("mig_off")), "is not whole")
        other = double.layout_of(STUDY)
        other["gpu"] = 3
        refused(self, lambda: mb.bind(inventory("two_instances"), other), "the layout names GPU 3")
        gone = double.layout_of(STUDY)
        gone["roles"]["sensor"]["device"] = 5
        refused(self, lambda: mb.bind(inventory("two_instances"), gone), "binds the sensor to device 5")

    def test_an_inventory_that_shows_no_two_gpu_instances_is_refused_and_not_assumed(self):
        answers = dict(SAVED["two_instances_without_the_listing_of_instances"]["answers"])
        answers.pop("gpu_instances")
        answers.pop("compute_instances")
        found = mb.inventory_of(answers, "host")
        refused(self, lambda: mb.bind(found, layout("two_instances")), "does not show that the two instances")

    def test_a_launch_that_states_reversed_roles_or_one_uuid_for_both_is_refused(self):
        found, declared = inventory("two_instances"), layout("two_instances")
        made = mb.check_binding({"receiver": double.RECEIVER, "sensor": double.SENSOR}, found, declared)
        self.assertEqual(made, mb.bind(found, declared))
        refused(self, lambda: mb.check_binding({"receiver": double.SENSOR, "sensor": double.RECEIVER}, found, declared),
                "the roles are reversed")
        refused(self, lambda: mb.check_binding({"receiver": double.RECEIVER, "sensor": double.RECEIVER}, found, declared),
                "a duplicate UUID")
        refused(self, lambda: mb.check_binding({"receiver": double.RECEIVER, "sensor": None}, found, declared),
                "the sensor is bound to None")
        refused(self, lambda: mb.check_binding({}, found, declared), "states the UUID")

    def test_a_layout_names_two_instances_that_span_their_gpu_instance(self):
        good = double.layout_of(STUDY)
        self.assertIs(mb.check_layout(good), good)
        for change, words in ((lambda item: item["roles"]["sensor"].update(device=0), "one instance"),
                              (lambda item: item["roles"]["sensor"].update(profile="1c.3g.126gb"), "spans it"),
                              (lambda item: item["roles"]["receiver"].update(min_memory_mib=0), "names exactly"),
                              (lambda item: item.update(create=[]), "creates it and removes it"),
                              (lambda item: item.pop("basis"), "names exactly"),
                              (lambda item: item.update(roles={"sensor": {}, "receiver": {}}), "in that order")):
            item = double.layout_of(STUDY)
            change(item)
            refused(self, lambda item=item: mb.check_layout(item), words)


class Proof(unittest.TestCase):
    """The binding of a worker, proven from its own device: by the CUDA runtime, by the process table, or not."""

    def setUp(self):
        self.inventory = inventory("two_instances")
        self.binding = mb.bind(self.inventory, layout("two_instances"))

    def report(self, uuid, devices=1):
        return {"device": {"name": double.NAME, "uuid": mb.uuid_hex(uuid) or "", "capability": "10.3", "devices": devices}}

    def test_the_uuid_that_the_cuda_runtime_gives_proves_the_instance(self):
        made = mb.judge_probe("sensor", self.binding["sensor"], double.GPU, [double.RECEIVER], self.report(double.SENSOR))
        self.assertTrue(made["proven"])
        self.assertEqual(made["contradictions"], [])
        self.assertIn("gave the UUID of the instance", made["basis"][0])
        self.assertIn("was not read while a probe ran", " ".join(made["notes"]))

    def test_the_process_table_proves_the_instance_where_the_runtime_names_the_parent_gpu(self):
        rows = [{"pid": 7001, "gpu_instance": 2, "compute_instance": 0}]
        made = mb.judge_probe("sensor", self.binding["sensor"], double.GPU, [double.RECEIVER], self.report(double.GPU),
                              rows, 7001)
        self.assertTrue(made["proven"])
        self.assertIn("the driver lists the probe 7001 in the GPU instance 2", made["basis"][0])
        self.assertIn("the UUID of the parent GPU", " ".join(made["notes"]))

    def test_a_reading_that_names_another_instance_is_a_contradiction(self):
        other = mb.judge_probe("sensor", self.binding["sensor"], double.GPU, [double.RECEIVER], self.report(double.RECEIVER))
        self.assertFalse(other["proven"])
        self.assertIn("of another instance", other["contradictions"][0])
        table = mb.judge_probe("sensor", self.binding["sensor"], double.GPU, [double.RECEIVER], self.report(double.SENSOR),
                               [{"pid": 7001, "gpu_instance": 1, "compute_instance": 0}], 7001)
        self.assertFalse(table["proven"], "one reading against the binding outweighs one for it")
        self.assertIn("in the GPU instance 1", table["contradictions"][0])
        many = mb.judge_probe("receiver", self.binding["receiver"], double.GPU, [double.SENSOR],
                              self.report(double.RECEIVER, devices=2))
        self.assertFalse(many["proven"])
        self.assertIn("saw 2 devices", many["contradictions"][0])

    def test_a_binding_that_no_reading_names_is_not_proven_and_says_what_was_read(self):
        parts = [mb.judge_probe(role, self.binding[role], double.GPU, [], self.report(double.GPU), [], 7001 + place)
                 for place, role in enumerate(mb.ROLES)]
        proof = mb.proof_of(self.binding, parts)
        self.assertFalse(proof["proven"])
        self.assertIn("no reading names the instance of the receiver and of the sensor", proof["reason"])
        self.assertIn("did not list the probe 7001", proof["reason"])
        self.assertIn("is not proven", mb.proof_said(proof))
        silent = mb.judge_probe("sensor", self.binding["sensor"], double.GPU, [], None)
        self.assertEqual((silent["proven"], silent["device_seen"]), (False, None))
        unnamed = mb.judge_probe("sensor", self.binding["sensor"], double.GPU, [], self.report(double.GPU),
                                 [{"pid": 9, "gpu_instance": None, "compute_instance": None}], 9)
        self.assertIn("without an instance", " ".join(unnamed["notes"]))

    def test_a_proof_needs_both_workers_and_two_devices(self):
        both = [mb.judge_probe(role, self.binding[role], double.GPU, [], self.report(self.binding[role]["uuid"]))
                for role in mb.ROLES]
        proof = mb.proof_of(self.binding, both)
        self.assertTrue(proof["proven"])
        self.assertEqual(proof["inventory_sha256"], self.inventory["identity_sha256"])
        self.assertIn("proven from a probe in the environment of each worker", mb.proof_said(proof))
        refused(self, lambda: mb.proof_of(self.binding, both[::-1]), "in that order")
        one = [both[0], dict(both[1], basis=[], proven=False)]
        self.assertFalse(mb.proof_of(self.binding, one)["proven"])

    def test_the_tool_runs_a_probe_in_the_environment_of_each_role_and_reads_the_table_while_one_holds_its_context(self):
        for switches, proven, words in (
                ({}, True, "gave the UUID of the instance"),
                ({"cuda": "parent"}, True, "the driver lists the probe"),
                ({"cuda": "parent", "form": "after"}, True, "the driver lists the probe"),
                ({"cuda": "parent", "in_table_only": True}, True, "the driver lists the probe"),
                ({"cuda": "parent", "table": "absent"}, False, "no reading names the instance"),
                ({"cuda": "parent", "table": "unnamed"}, False, "without an instance"),
                ({"cuda": "other"}, False, "of another instance"),
                ({"table": "wrong"}, False, "in the GPU instance"),
                ({"seen": 2}, False, "saw 2 devices"),
                ({"cuda": "none", "table": "absent"}, False, "gave no UUID that can be read")):
            with self.subTest(switches), tempfile.TemporaryDirectory() as temporary:
                machine = double.Machine(SAVED["two_instances"]["answers"], double.TWO, **switches)
                base = {"PATH": "/usr/bin", "CUDA_MPS_PIPE_DIRECTORY": "/somewhere", "PYTHONPATH": "src"}
                proof = tool.prove(machine, self.binding, self.inventory, "sense_probe", Path(temporary), base, wait_s=6.0)
                self.assertEqual(proof["proven"], proven, proof["reason"])
                self.assertIn(words, mb.proof_said(proof))
                # One probe per role in its environment, without a daemon, and one that held its context and was ended.
                self.assertEqual([item[mb.VARIABLE] for item in machine.probes], [double.RECEIVER, double.SENSOR])
                self.assertEqual([item[mb.VARIABLE] for item in machine.started], [double.RECEIVER, double.SENSOR])
                self.assertEqual([item["mps"] for item in machine.probes], [[], []])
                self.assertEqual(machine.held, {}, "a probe that held its context is ended")
                self.assertTrue((Path(temporary) / "probe-sensor.log").is_file())
                self.assertTrue((Path(temporary) / "process-table-receiver.txt").is_file())

    def test_the_binding_of_the_station_is_proven_by_either_reading_in_the_forms_that_its_driver_prints(self):
        held, devices = double.load_station()
        found = mb.inventory_of(held["answers"], double.STATION, held["read_utc"])
        binding = mb.bind(found, layout("two_instances"))
        # in_table_only: the listing is the one of the station, which named no process, and the probe is in the table.
        for switches, proven, words in (
                ({}, True, "gave the UUID of the instance"),
                ({"cuda": "parent", "in_table_only": True}, True, "the driver lists the probe"),
                ({"cuda": "parent", "in_table_only": True, "status": 3}, True, "the driver lists the probe"),
                ({"cuda": "parent", "in_table_only": True, "table": "absent"}, False, "no reading names the instance"),
                ({"cuda": "parent", "in_table_only": True, "table": "wrong"}, False, "in the GPU instance")):
            with self.subTest(switches), tempfile.TemporaryDirectory() as temporary:
                machine = double.Machine(held["answers"], devices, **switches)
                proof = tool.prove(machine, binding, found, "sense_probe", Path(temporary), {"PATH": "/usr/bin"},
                                   wait_s=6.0)
                self.assertEqual(proof["proven"], proven, proof["reason"])
                self.assertIn(words, mb.proof_said(proof))
                # The record keeps the status of the probe, whatever was asked of nvidia-smi behind it.
                self.assertEqual([proof["roles"][role]["probe_status"] for role in mb.ROLES],
                                 [switches.get("status", 0)] * 2)
                # Where the table was read, the box of the devices stood above it, and no row of that box is a
                # process: the rows that a reading keeps are those of the probe that held its context, or none.
                if switches.get("in_table_only"):
                    self.assertIn("| MIG devices:", (Path(temporary) / "process-table-sensor.txt").read_text())
                self.assertEqual([row["pid"] for role in mb.ROLES for row in proof["roles"][role]["process_table"]["rows"]],
                                 [item["pid"] for item in machine.started] if switches.get("table") != "absent" else [])

    def test_the_full_device_is_read_once_so_that_the_two_forms_of_a_uuid_are_known_before_the_state_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            found = inventory("mig_off")
            same = tool.full_device_reading(double.Machine(SAVED["mig_off"]["answers"]), found, "sense_probe", temporary, {})
            self.assertTrue(same["cuda_names_the_gpu_as_nvidia_smi"])
            self.assertIn("the digits of the UUID that nvidia-smi prints", same["said"])
            other = tool.full_device_reading(double.Machine(SAVED["mig_off"]["answers"], cuda="none"), found, "sense_probe",
                                             Path(temporary) / "again", {})
            self.assertFalse(other["cuda_names_the_gpu_as_nvidia_smi"])
            self.assertIn("the two forms differ", other["said"])


class Study(unittest.TestCase):
    """The record ws-station/v1: the states, the entries, the layout, the receivers and what is launched."""

    def test_the_study_of_the_tree_verifies_and_launches_each_entry_in_the_mode_of_its_state(self):
        study = mb.load_study(ROOT / mb.STUDY_FILE)
        self.assertEqual((study["index"], study["family"], study["tickets"]), ("I-13", "F11", ["S8.1", "S8.2"]))
        for kind in mb.KINDS:
            off, on = mb.launch_of(study, kind, "mig_off"), mb.launch_of(study, kind, "mig_on")
            self.assertEqual({mode: item["entry"] for mode, item in off.items()},
                             {"mps_default": "mps_default", "time_slicing": "time_slicing"})
            self.assertEqual({mode: item["entry"] for mode, item in on.items()}, {"time_slicing": "mig"})
        # The workload of the baseline of the Spark is launched under MPS on the station, as the card asks.
        self.assertIn({"window_phase": "third", "sensor_load": 1}, mb.launch_of(study, "session", "mig_off")["mps_default"]["settings"])
        self.assertEqual(study["window_acquisition_ms"], 1.35)
        self.assertEqual(study["framework"]["status"], "blocked")
        self.assertIn("Target GPU SM 103 is not supported", study["framework"]["message"])
        self.assertEqual(study, json.loads(json.dumps(study)), "the record is plain JSON")
        (ROOT / mb.STUDY_FILE).read_text(encoding="ascii")

    def test_every_rule_of_the_study_is_refused(self):
        def changed(change):
            study = json.loads(json.dumps(STUDY))
            change(study)
            return study
        for change, words in (
                (lambda s: s.update(index="I-12"), "is of I-13"),
                (lambda s: s.pop("bridge"), "with exactly"),
                (lambda s: s["states"]["mig_on"].update(entries=["mig", "mps_default"]), "the state mig_on launches mig"),
                (lambda s: s["entries"]["mig"].update(launched_as="mps_default"), "is launched as time_slicing"),
                (lambda s: s["receivers"]["du_gnb"].update(split="staged_harness"), "on the split monolithic"),
                (lambda s: s["receivers"]["du_gnb"].update(control_arm="sensor_only"), "DSP-only control"),
                (lambda s: s["launch"]["session"].update(mig=[["first", 8]]), "which mps_default does not run"),
                (lambda s: s["launch"]["quick"].update(mig=[["ninth", 1]]), "an overlap setting is a pair"),
                (lambda s: s["launch"]["session"].update(mps_default=[["first", 1], ["first", 4]]),
                 "which mps_default does not run"),
                (lambda s: s.update(base={"gpu_sharing": "mig", "window_phase": "third", "sensor_load": 1}),
                 "the base of the family"),
                (lambda s: s.update(window_acquisition_ms=0), "acquisition time"),
                (lambda s: s["framework"].update(status="planned"), "blocked cells"),
                (lambda s: s["rules"].pop("binding"), "rules states exactly"),
                (lambda s: s["layout"]["roles"]["sensor"].update(device=0), "one instance")):
            refused(self, lambda change=change: mb.check_study(changed(change)), words)
        refused(self, lambda: mb.launch_of(STUDY, "session", mb.NOT_CAPABLE), "runs in one of the states")
        refused(self, lambda: mb.launch_of(STUDY, "long", "mig_off"), "a session is one of")
        refused(self, lambda: mb.load_study(ROOT / "no-such-file.json"), "cannot read the study")


class Cells(unittest.TestCase):
    """The cells of a session from the planned cells of the family, and their pairs through the pair checker."""

    def setUp(self):
        self.cells = double.own_cells()

    def test_a_cell_is_the_planned_cell_of_its_entry_with_its_overlap_setting_and_runs_in_the_mode_of_its_entry(self):
        made = mb.cells_of(self.cells, STUDY, "ota_100mhz", "du_gnb", "session")
        self.assertEqual(len(made), 8)
        self.assertEqual(made[0]["id"], "f11-100-station-monolithic-mps-third-x1")
        self.assertEqual(made[-1]["id"], "f11-100-station-monolithic-mig-first-x4")
        self.assertEqual((made[-1]["planned"], made[-1]["factors"]),
                         ("f11-100-station-monolithic-mig", {"window_phase": "first", "sensor_load": 4}))
        view = mb.launch_view(made[-1])
        self.assertEqual((view["id"], view["run"]["axes"]["gpu_sharing"]), (made[-1]["id"], "time_slicing"))
        self.assertEqual(made[-1]["run"]["axes"]["gpu_sharing"], "mig", "the cell keeps the entry of the family")
        staged = mb.cells_of(self.cells, STUDY, "demo_20mhz", "staged_harness", "quick")
        self.assertEqual([cell["id"] for cell in staged], ["f11-20-station-mps-first-x4",
                                                           "f11-20-station-time_slicing-first-x4",
                                                           "f11-20-station-mig-first-x4"])
        refused(self, lambda: mb.planned_cell(self.cells, "demo_20mhz", "du_gnb", "mig", "one_spark"), "holds 0 cells")
        refused(self, lambda: mb.planned_cell(self.cells + [self.cells[0]], "demo_20mhz", "staged_harness", "mps_default",
                                              "gb300_instances"), "holds 2 cells")

    def test_every_pair_differs_in_the_entry_or_in_the_load_alone_and_none_crosses_a_phase(self):
        made = mb.cells_of(self.cells, STUDY, "demo_20mhz", "staged_harness", "session")
        pairs = mb.check_pairs(made, STUDY["base"], workshop.check_pair)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(sorted({key for _, _, key in pairs}), ["factor.sensor_load", "gpu_sharing"])
        self.assertIn(("f11-20-station-mig-first-x4", "f11-20-station-mps-first-x4", "gpu_sharing"), pairs)
        self.assertIn(("f11-20-station-mps-first-x4", "f11-20-station-mps-first-x1", "factor.sensor_load"), pairs)
        by_id = {cell["id"]: cell for cell in made}
        # The base of each phase has no partner on the station: the pair of the placement is the Spark's, and no control.
        self.assertIsNone(mb.partner_of(by_id["f11-20-station-mps-third-x1"], made, STUDY["base"]))
        self.assertIsNone(mb.partner_of(by_id["f11-20-station-mps-first-x1"], made, STUDY["base"]))
        # A pair across two phases is refused by the family: it does not vary the window phase.
        with self.assertRaises(workshop.WorkshopError) as caught:
            workshop.check_pair(by_id["f11-20-station-mps-first-x1"], by_id["f11-20-station-mps-third-x1"], list(mb.VARY))
        self.assertIn("factor.window_phase", str(caught.exception))
        # A quick session runs one setting: its cell of MPS under a load has no cell of its phase, and no partner.
        quick = mb.cells_of(self.cells, STUDY, "demo_20mhz", "staged_harness", "quick")
        self.assertEqual(len(mb.check_pairs(quick, STUDY["base"], workshop.check_pair, quick=True)), 2)
        refused(self, lambda: mb.check_pairs(quick, STUDY["base"], workshop.check_pair), "has no cell to be compared with")


def station_part(state="mig_on", receiver="du_gnb", host=double.STATION, placement="gb300_instances", binding=None,
                 session="i13-session", attempt="du_gnb-demo_20mhz.1"):
    return {"host": host, "placement": placement, "state": state, "receiver": receiver, "cell": "demo_20mhz",
            "session": session, "attempt": attempt, "boundary": double.BOUNDARY, "control_arm": "tap_off",
            "binding": binding, "engine": None, "window_acquisition_ms": 1.35}


def source_row(cell, alone=4000.0, beside=6000.0, receiver="du_gnb", steps=(), sensor=None):
    service = {arm: {"service": double.times(alone if arm != "concurrent" else beside)}
               for arm in ("tap_off", "capture_only", "concurrent")}
    return {"id": cell["id"], "status": "executed", "reason": None, "radio": service,
            "sensor": {"times": {"cusense_boundary": double.times(150)}} if receiver == "du_gnb" else
            {"beside_receiver": {"times": {"cusense_boundary": double.times(150)}},
             "alone": {"times": {"cusense_boundary": double.times(140)}}},
            "overlap": {"submissions": 10, "overlapping": 3}, "contention_cell": True,
            "setting_read_back": {"steps": list(steps), "sensor_environment": {} if sensor is None else {mb.VARIABLE: sensor},
                                  "receiver_environment": {}},
            "sensor_client": {"pid": 1, "multiprocessors": 60, "environment": {mb.VARIABLE: sensor}},
            "launches": {"tap_off": "a/tap_off", "concurrent": "a/concurrent"}}


class Controls(unittest.TestCase):
    """The unit vectors of the card: the slowdown at a stated boundary, and what is refused as a control."""

    def setUp(self):
        cells = mb.cells_of(double.own_cells(), STUDY, "demo_20mhz", "du_gnb", "session")
        self.by_id = {cell["id"]: cell for cell in cells}
        self.binding = mb.bind(inventory("two_instances"), layout("two_instances"))
        self.cell = self.by_id["f11-20-station-monolithic-mig-first-x4"]
        self.row = mb.station_row(source_row(self.cell), self.cell, station_part(binding=self.binding))

    def test_four_milliseconds_alone_and_six_beside_the_sensor_are_a_slowdown_of_one_and_a_half(self):
        made = mb.slowdown(double.times(4000.0), double.times(6000.0), double.BOUNDARY, double.BOUNDARY)
        self.assertEqual(made["median"], {"alone_us": 4000.0, "concurrent_us": 6000.0, "ratio": 1.5})
        self.assertEqual((made["boundary"], made["samples"]), (double.BOUNDARY, {"alone": 200, "concurrent": 200}))
        self.assertEqual(made["p99"]["ratio"], 1.5)
        self.assertEqual(self.row["slowdown"]["median"]["ratio"], 1.5, "the row of a cell states it against its own control")
        # It is stated at one boundary, from two distributions that hold samples.
        refused(self, lambda: mb.slowdown(double.times(4000.0), double.times(6000.0), "the decode", "the whole slot"),
                "at one boundary")
        refused(self, lambda: mb.slowdown(double.times(4000.0, 0), double.times(6000.0), "b", "b"), "each with its samples")
        refused(self, lambda: mb.slowdown(None, double.times(6000.0), "b", "b"), "each with its samples")
        refused(self, lambda: mb.slowdown(double.times(0.0), double.times(6000.0), "b", "b"), "that is positive")

    def test_a_cell_carries_the_control_of_its_own_session_state_receiver_and_instance(self):
        control = self.row["control"]
        self.assertIs(mb.check_control(self.row, control), control)
        self.assertEqual((control["arm"], control["state"], control["host"], control["instance"]),
                         ("tap_off", "mig_on", double.STATION, {"kind": "gpu_instance", "profile": "3g.126gb",
                                                                "memory_mib": 124416}))
        self.assertEqual(self.row["instance"], control["instance"])
        self.assertEqual((self.row["gpu_sharing"], self.row["launched_as"]), ("mig", "time_slicing"))
        self.assertEqual(self.row["window_acquisition_ms"], 1.35)
        self.assertEqual(self.row["labels"], ["load_only"])

    def test_an_isolated_run_on_an_instance_of_another_size_is_no_control(self):
        other = dict(self.row["control"], instance={"kind": "gpu_instance", "profile": "4g.126gb", "memory_mib": 124416})
        refused(self, lambda: mb.check_control(self.row, other), "an instance of another size is no control", "4g.126gb")
        smaller = dict(self.row["control"], instance={"kind": "gpu_instance", "profile": "3g.126gb", "memory_mib": 62208})
        refused(self, lambda: mb.check_control(self.row, smaller), "another size")
        full = dict(self.row["control"], instance=mb.instance_of(None))
        refused(self, lambda: mb.check_control(self.row, full), "the full device")

    def test_a_measurement_of_the_spark_is_no_control_of_a_cell_of_the_station(self):
        spark = dict(self.row["control"], host=double.SPARK, placement="one_spark")
        refused(self, lambda: mb.check_control(self.row, spark), "never against another machine", double.SPARK)
        placed = dict(self.row["control"], placement="one_spark")
        refused(self, lambda: mb.check_control(self.row, placed), "never against another machine")

    def test_a_control_of_another_state_receiver_session_or_boundary_is_refused(self):
        control = self.row["control"]
        refused(self, lambda: mb.check_control(self.row, dict(control, state="mig_off")), "across a change of state")
        refused(self, lambda: mb.check_control(self.row, dict(control, receiver="staged_harness")), "its own control")
        refused(self, lambda: mb.check_control(self.row, dict(control, cell="ota_100mhz")), "its own control")
        refused(self, lambda: mb.check_control(self.row, dict(control, attempt="du_gnb-demo_20mhz.2")),
                "each session has its own DSP-only control")
        refused(self, lambda: mb.check_control(self.row, dict(control, boundary="another")), "another boundary")

    def test_a_pair_is_formed_on_one_station_for_one_receiver(self):
        other_cell = self.by_id["f11-20-station-monolithic-mps-first-x4"]
        other = mb.station_row(source_row(other_cell), other_cell, station_part("mig_off", attempt="du_gnb-demo_20mhz.3"))
        self.assertEqual(mb.check_isolation_pair(self.row, other, self.cell, other_cell, workshop.check_pair), "gpu_sharing")
        spark = dict(other, host=double.SPARK, placement="one_spark")
        refused(self, lambda: mb.check_isolation_pair(self.row, spark, self.cell, other_cell, workshop.check_pair),
                "never against the Spark")
        # A cell of the Framework's pipeline and a cell of DeepSig-OCUDU are two receivers, and no pair.
        framework = json.loads(json.dumps(other_cell))
        framework["run"]["axes"]["host"] = "aerial_framework"
        refused(self, lambda: mb.check_isolation_pair(self.row, dict(other, receiver="framework_pusch_pipeline"), self.cell,
                                                      framework, workshop.check_pair), "name two receivers")
        refused(self, lambda: mb.check_isolation_pair(self.row, other, self.cell, framework, workshop.check_pair),
                "name two receivers")
        refused(self, lambda: mb.check_isolation_pair(self.row, dict(other, cell="ota_100mhz"), self.cell, other_cell,
                                                      workshop.check_pair), "a pair is at one cell")
        phase = self.by_id["f11-20-station-monolithic-mps-third-x1"]
        with self.assertRaises(workshop.WorkshopError):
            mb.check_isolation_pair(self.row, other, self.cell, phase, workshop.check_pair)

    def test_a_blocked_row_keeps_its_reason_and_states_no_time(self):
        made = mb.station_row({"id": self.cell["id"], "status": "blocked", "reason": "the roles are reversed"}, self.cell,
                              station_part(binding=self.binding))
        self.assertEqual((made["status"], made["reason"], made["control"], made["slowdown"], made["service"]),
                         ("blocked", "the roles are reversed", None, None, None))
        refused(self, lambda: mb.station_row({"id": "x", "status": "planned"}, self.cell, station_part()), "has the status")
        # A row whose control holds no sample states no slowdown, and is refused as an executed row.
        empty = source_row(self.cell)
        empty["radio"]["tap_off"]["service"] = double.times(4000.0, 0)
        refused(self, lambda: mb.station_row(empty, self.cell, station_part(binding=self.binding)), "each with its samples")

    def test_a_row_keeps_what_its_launches_were_given_and_what_its_sensor_reported(self):
        steps = [{"step": "receiver_environment", "value": double.RECEIVER, "expect": double.RECEIVER, "ok": True},
                 {"step": "daemon_stopped", "value": False, "expect": False, "ok": True},
                 {"step": "partitions", "value": None, "expect": None, "ok": None}]
        row = mb.station_row(source_row(self.cell, steps=steps, sensor=double.SENSOR), self.cell,
                             station_part(binding=self.binding))
        self.assertEqual(mb.stated_binding(row), {"receiver": double.RECEIVER, "sensor": double.SENSOR})
        self.assertEqual(row["sensor_device"], {"multiprocessors_seen": 60, "multiprocessors_of_its_instance": 60,
                                                "agree": True, "told": double.SENSOR})
        self.assertEqual([step["step"] for step in row["environment"]["steps"]], ["receiver_environment", "daemon_stopped"])
        full_cell = self.by_id["f11-20-station-monolithic-mps-first-x4"]
        full = mb.station_row(source_row(full_cell), full_cell, station_part("mig_off"))
        self.assertIsNone(mb.stated_binding(full))
        self.assertEqual((full["instance"]["kind"], full["binding"], full["sensor_device"]["agree"]),
                         ("full_device", None, None))


class Matrix(unittest.TestCase):
    """station_matrix.json from the rows of both states: the pairs on one host, and the blocked cells."""

    def setUp(self):
        self.cells = mb.cells_of(double.own_cells(), STUDY, "demo_20mhz", "du_gnb", "session")
        self.binding = mb.bind(inventory("two_instances"), layout("two_instances"))
        self.framework = mb.framework_rows(STUDY, double.own_cells(), double.STATION)

    def rows(self, blocked=()):
        made = []
        for cell in self.cells:
            on = cell["run"]["axes"]["gpu_sharing"] == "mig"
            part = station_part("mig_on" if on else "mig_off", binding=self.binding if on else None,
                                attempt="du_gnb-demo_20mhz." + ("2" if on else "1"))
            source = {"id": cell["id"], "status": "blocked", "reason": "a reason"} if cell["id"] in blocked else \
                source_row(cell, 4000.0, 4100.0 if on else 6000.0)
            made.append(mb.station_row(source, cell, part))
        return made

    def test_the_matrix_holds_every_row_with_its_control_its_pairs_and_the_blocked_cells_of_the_framework(self):
        matrix = mb.matrix_of(STUDY, self.rows(), self.cells, workshop.check_pair, double.STATION, {}, self.framework)
        self.assertIs(mb.check_matrix(matrix), matrix)
        self.assertEqual(matrix["counts"]["cells"], 8)
        self.assertEqual((matrix["counts"]["pairs"], matrix["counts"]["pairs_formed"], matrix["pair_problems"]), (6, 6, []))
        self.assertEqual(matrix["graded"], False)
        pair = next(item for item in matrix["pairs"] if item["cell"] == "f11-20-station-monolithic-mig-first-x4")
        self.assertEqual((pair["against"], pair["varies"]), ("f11-20-station-monolithic-mps-first-x4", "gpu_sharing"))
        self.assertEqual((pair["slowdown"]["cell"]["median"]["ratio"], pair["slowdown"]["against"]["median"]["ratio"]),
                         (1.025, 1.5))
        self.assertEqual([item["id"] for item in matrix["blocked_cells"]], list(double.FRAMEWORK_CELLS))
        self.assertEqual(matrix["window_acquisition_ms"], 1.35)
        self.assertTrue(all(row["launched"] is False and "SM 103" in row["message"] for row in matrix["framework_cells"]))

    def test_a_pair_whose_cell_is_blocked_is_listed_and_not_formed(self):
        blocked = "f11-20-station-monolithic-mig-first-x4"
        matrix = mb.matrix_of(STUDY, self.rows([blocked]), self.cells, workshop.check_pair, double.STATION, {},
                              self.framework)
        pair = next(item for item in matrix["pairs"] if item["cell"] == blocked)
        self.assertEqual((pair["formed"], pair["reason"]), (False, f"{blocked} is blocked: a reason"))
        self.assertEqual((matrix["counts"]["blocked"], matrix["counts"]["pairs_formed"]), (1, 5))
        self.assertIn(blocked, [item["id"] for item in matrix["blocked_cells"]])
        # A state without a session: its pairs are listed with what is missing.
        off = [row for row in self.rows() if row["state"] == "mig_off"]
        partial = mb.matrix_of(STUDY, off, self.cells, workshop.check_pair, double.STATION, {}, self.framework)
        self.assertEqual(partial["counts"]["pairs_formed"], 3)
        self.assertIn("no session holds a row of", next(item["reason"] for item in partial["pairs"] if not item["formed"]))

    def test_a_row_of_another_host_and_a_row_of_no_cell_are_refused(self):
        rows = self.rows()
        refused(self, lambda: mb.matrix_of(STUDY, rows + [rows[0]], self.cells, workshop.check_pair, double.STATION, {},
                                           self.framework), "has two rows")
        refused(self, lambda: mb.matrix_of(STUDY, rows, self.cells[1:], workshop.check_pair, double.STATION, {},
                                           self.framework), "the row of no cell")
        spark = [dict(row, host=double.SPARK, placement="one_spark") if row["gpu_sharing"] == "mps_default" else row
                 for row in rows]
        mixed = mb.matrix_of(STUDY, spark, self.cells, workshop.check_pair, double.STATION, {}, self.framework)
        self.assertTrue(mixed["pair_problems"])
        self.assertIn("never against the Spark", mixed["pair_problems"][0])
        refused(self, lambda: mb.check_matrix(mixed), "is of unit-spark")

    def test_the_cells_of_the_framework_are_the_blocked_cells_that_the_study_names(self):
        self.assertEqual([(row["state"], row["gpu_sharing"], row["status"]) for row in self.framework],
                         [("mig_off", "mps_default", "blocked"), ("mig_off", "time_slicing", "blocked"),
                          ("mig_on", "mig", "blocked")])
        planned = [dict(cell, status="planned", reason=None) for cell in double.own_cells()]
        refused(self, lambda: mb.framework_rows(STUDY, planned, "host"), "holds no blocked cell")
        extra = double.own_cells() + [double.planned("f11-20-station-framework-mps", "demo_20mhz", "staged_harness",
                                                     "mps_default", host="aerial_framework", status="blocked")]
        refused(self, lambda: mb.framework_rows(STUDY, extra, "host"), "and the study names")


class BenchHost(run_m1.Host):
    """The host object of the accepted launchers with real processes, and the double of the MPS control interface."""

    def __init__(self, control):
        self.control = control

    def run(self, command, text="", env=None, timeout=30):
        return self.control.run(command, text, env, timeout)


def station(directory, name="two_instances", state="mig_on", host=None, **switches):
    """The daemon of a cell of the station on doubles: (the daemon, the double of its control, the machine)."""
    control = Control()
    found = inventory(name)
    devices = double.TWO if state == "mig_on" else ()
    machine = double.Machine(SAVED[name]["answers"], devices, **switches)
    binding = mb.bind(found, layout(name)) if state == "mig_on" else None
    daemon = tool.Station(host or control, Path(directory) / "pipe", Path(directory) / "log", machine=machine,
                          node=double.STATION, state=found["state"], binding=binding, layout=layout(name),
                          base_env={"PATH": os.environ.get("PATH", "")})
    return daemon, control, machine


class Daemon(unittest.TestCase):
    """The daemon of a cell of the station: the daemon of I-05, with the state of MIG read at every cell."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        patched = mock.patch.dict(os.environ, {}, clear=False)
        patched.start()
        self.addCleanup(patched.stop)
        os.environ.pop(mb.VARIABLE, None)

    def test_with_mig_off_it_is_the_daemon_of_i05_and_every_cell_keeps_the_state_that_was_read(self):
        daemon, control, machine = station(self.root, "mig_off", "mig_off")
        for entry in ("mps_default", "time_slicing"):
            self.assertIsNone(daemon.open_cell(entry, {}))
            step = next(item for item in daemon.cell_steps if item["step"] == "mig_state")
            self.assertEqual((step["value"], step["expect"], step["ok"]), ("mig_off", "mig_off", True))
            self.assertEqual(daemon.arm(entry, {}, True), ({}, {}))
            self.assertNotIn(mb.VARIABLE, os.environ)
        self.assertEqual(daemon.mode, "stopped")
        made = daemon.restore_default()
        self.assertTrue(made["ok"])
        self.assertIn("default state", made["left"])
        self.assertTrue(control.alive, "with MIG off a part leaves the daemon of the default state, as I-05 does")

    def test_with_mig_on_a_cell_gives_the_launcher_the_instance_of_the_receiver_and_the_sensor_its_own(self):
        os.environ[mb.VARIABLE] = "0"
        daemon, control, machine = station(self.root)
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        self.assertEqual(os.environ[mb.VARIABLE], double.RECEIVER)
        names = [item["step"] for item in daemon.cell_steps]
        self.assertEqual(names, ["daemon_stopped", "system_daemon", "mig_state", "instances"])
        self.assertTrue(all(item["ok"] for item in daemon.cell_steps))
        self.assertFalse(control.alive, "no MPS daemon serves a cell of two instances")
        sensor_env, receiver_env = daemon.arm("time_slicing", {}, True)
        self.assertEqual((sensor_env, receiver_env), ({mb.VARIABLE: double.SENSOR}, {}))
        said = {item["step"]: item for item in daemon.steps}
        self.assertEqual((said["receiver_environment"]["value"], said["receiver_environment"]["ok"]), (double.RECEIVER, True))
        self.assertEqual(said["sensor_environment"]["value"], double.SENSOR)
        # An arm without a sensor names no instance of a sensor.
        self.assertEqual(daemon.arm("time_slicing", {}, False), ({}, {}))
        self.assertNotIn("sensor_environment", [item["step"] for item in daemon.steps])
        daemon.release()
        self.assertEqual(os.environ[mb.VARIABLE], "0", "what the launcher held before is given back")
        daemon.release()
        made = daemon.restore_default()
        self.assertEqual((made["ok"], made["left"]), (True, "no MPS daemon of this checkout"))
        self.assertFalse(control.alive)

    def test_an_inventory_that_is_no_longer_the_binding_blocks_the_cell_before_a_worker_starts(self):
        daemon, control, machine = station(self.root)
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        daemon.release()
        for name, words in (("two_compute_instances_on_one_gpu_instance", "two compute instances on one GPU instance"),
                            ("duplicate_uuid", "for two instances"), ("mig_off", "mig_state")):
            machine.saved = SAVED[name]["answers"]
            refusal = daemon.open_cell("time_slicing", {})
            self.assertIsNotNone(refusal, name)
            self.assertIn(words, refusal + " " + " ".join(item["text"] for item in daemon.cell_steps), name)
            self.assertNotIn(mb.VARIABLE, os.environ, "a refused cell leaves the environment of the launcher alone")
        # The other instance order: the UUIDs of the session are no longer those of the layout.
        swapped = [double.device(0, double.SENSOR), double.device(1, double.RECEIVER)]
        machine.saved = double.answers(swapped)
        self.assertIn("the roles are reversed", daemon.open_cell("time_slicing", {}))

    def test_a_cell_of_two_instances_is_never_opened_under_a_daemon(self):
        daemon, _, _ = station(self.root)
        with self.assertRaises(run_sharing.LaunchError) as caught:
            daemon.open_cell("mps_default", {})
        self.assertIn("outside every MPS daemon", str(caught.exception))
        with self.assertRaises(tool.RunError):
            tool.Station(Control(), self.root / "p", self.root / "l", machine=double.Machine({}), state="mig_on")
        with self.assertRaises(tool.RunError):
            tool.Station(Control(), self.root / "p", self.root / "l", machine=double.Machine({}), state="mig_off",
                         binding={"receiver": {}})

    def test_a_launch_whose_environment_is_not_the_binding_starts_nothing(self):
        daemon, control, machine = station(self.root)
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        os.environ[mb.VARIABLE] = double.SENSOR    # something changed it between the cell and the launch
        asked = []
        spec = run_sharing.arm_spec("staged_harness", "time_slicing", {}, "tap_off", None,
                                    double.staged_inner("tap_off", "time_slicing", None))
        record = run_sharing.launch(spec, self.root, daemon, control, receivers=double.fake_receivers(asked))
        self.assertEqual((record["status"], asked), ("blocked", []))
        self.assertIn("receiver_environment", record["readback"]["reason"])


def script(path, body):
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="ascii")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class Workers(unittest.TestCase):
    """The unit vector of the card: a valid inventory of two instances launches exactly two workers, bound apart.

    The workers are real processes, started by scripts/run_sharing.py through the accepted
    launcher of each receiver, which is not edited. Each writes the device it was given.
    """

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        patched = mock.patch.dict(os.environ, {}, clear=False)
        patched.start()
        self.addCleanup(patched.stop)
        os.environ.pop(mb.VARIABLE, None)
        self.setting = {"window_phase": "first", "sensor_load": 4}
        self.tell = script(self.root / "tell", 'printf %s "$CUDA_VISIBLE_DEVICES" > "$1"\nif [ -n "$2" ]; then : > "$2"; fi')

    def bound(self):
        control = Control()
        daemon, _, machine = station(self.root, host=BenchHost(control))
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        self.addCleanup(daemon.release)
        return daemon, BenchHost(control)

    def test_the_staged_harness_and_its_sensor_are_two_workers_with_disjoint_bindings(self):
        daemon, host = self.bound()
        where = self.root / "staged"
        where.mkdir()
        ready = where / "sensor.ready"
        sensor = run_m1.process_spec("sensor", "sense_host", [
            "/bin/sh", self.tell, where / "sensor.device", ready, "--window-phase", "first", "--sensor-load", 4], True, None,
            None, ready)
        other = run_m1.process_spec("o2", "obs_tail", ["/bin/sh", self.tell, where / "o2.device"], False, None)
        receiver = run_m1.process_spec("producer", "pilot_ls", ["/bin/sh", self.tell, where / "receiver.device"], True, None)
        inner = run_m1.arm_spec("concurrent", "unit-concurrent", receiver, [sensor, other], "time_slicing",
                                timeouts={"ready_s": 20, "run_s": 20, "grace_s": 20})
        spec = run_sharing.arm_spec("staged_harness", "time_slicing", {}, "concurrent", self.setting, inner)
        with contextlib.redirect_stdout(io.StringIO()):
            record = run_sharing.launch(spec, where, daemon, host)
        self.assertEqual((record["status"], record["launch"]["problems"]), ("launched", []))
        workers = [item for item in record["launch"]["processes"] if item["cuda"]]
        self.assertEqual(sorted(item["role"] for item in workers), ["producer", "sensor"], "exactly two workers")
        given = {name: (where / f"{name}.device").read_text() for name in ("receiver", "sensor", "o2")}
        self.assertEqual((given["receiver"], given["sensor"]), (double.RECEIVER, double.SENSOR))
        self.assertNotEqual(given["receiver"], given["sensor"], "the two bindings are disjoint")
        self.assertEqual(given["o2"], double.RECEIVER, "a process without a device of its own is on the side of the receiver")
        self.assertEqual(record["sensor_environment"], {mb.VARIABLE: double.SENSOR})
        self.assertEqual(record["launch"]["sharing"]["label"], "time_slicing")
        mb.check_binding({"receiver": given["receiver"], "sensor": given["sensor"]}, inventory("two_instances"),
                         layout("two_instances"))

    def test_the_gnb_of_record_and_its_sensor_are_two_workers_with_disjoint_bindings(self):
        daemon, host = self.bound()
        where = self.root / "gnb"
        where.mkdir()
        binary = script(where / "du_gnb", 'printf %s "$CUDA_VISIBLE_DEVICES" > du.device')
        ready = where / "consumer.ready"
        consumer = run_du.consumer_spec("sense_host", ["/bin/sh", self.tell, where / "sensor.device", ready,
                                                       "--window-phase", "first", "--sensor-load", 4], True, ready)
        inner = run_du.arm_spec("concurrent", binary, where / "gnb.yml", where / "plan.json", where / "observer.json",
                                consumer, "none", {"ready_s": 20, "run_s": 20, "stop_s": 5, "grace_s": 20})
        spec = run_sharing.arm_spec("du_gnb", "time_slicing", {}, "concurrent", self.setting, inner)
        record = run_sharing.launch(spec, where, daemon, host)
        self.assertEqual((record["status"], record["launch"]["problems"]), ("launched", []))
        self.assertEqual(sorted(item["role"] for item in record["launch"]["processes"]), ["consumer", "du"])
        self.assertEqual(((where / "du.device").read_text(), (where / "sensor.device").read_text()),
                         (double.RECEIVER, double.SENSOR))
        self.assertEqual(record["launch"]["sharing"]["label"], "none")
        # The record of the launch holds what the gate reads again: the device of each worker.
        steps = {item["step"]: item["value"] for item in record["daemon"]["steps"]}
        self.assertEqual((steps["receiver_environment"], record["sensor_environment"][mb.VARIABLE]),
                         (double.RECEIVER, double.SENSOR))

    def test_with_mig_off_no_worker_is_given_an_instance(self):
        control = Control()
        daemon, _, _ = station(self.root, "mig_off", "mig_off", host=BenchHost(control))
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        where = self.root / "full"
        where.mkdir()
        receiver = run_m1.process_spec("producer", "pilot_ls", ["/bin/sh", self.tell, where / "receiver.device"], True, None)
        inner = run_m1.arm_spec("dsp_only", "unit-tap-off", receiver, [], "time_slicing",
                                timeouts={"ready_s": 20, "run_s": 20, "grace_s": 20})
        spec = run_sharing.arm_spec("staged_harness", "time_slicing", {}, "tap_off", None, inner)
        with contextlib.redirect_stdout(io.StringIO()):
            record = run_sharing.launch(spec, where, daemon, BenchHost(control))
        self.assertEqual(record["status"], "launched")
        self.assertEqual((where / "receiver.device").read_text(), "")
        self.assertNotIn("receiver_environment", [item["step"] for item in record["daemon"]["steps"]])


class Sessions(unittest.TestCase):
    """A session of the station on doubles: its record, its parts, its resume, and what starts no worker."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        patched = mock.patch.dict(os.environ, {}, clear=False)
        patched.start()
        self.addCleanup(patched.stop)
        os.environ.pop(mb.VARIABLE, None)
        self.study = double.own_tree(self.home)
        self.listing, _ = chain_tool.load_list(self.home, self.home / self.study["chain"]["list"])
        self.said, self.calls = [], []

    def context(self, name="two_instances", kind="quick", host=double.STATION, site=None, runner=None, probe=True,
                answers=None, devices=None, **switches):
        profile = double.own_profile(host)
        answers = SAVED[name]["answers"] if answers is None else answers
        if devices is None:
            devices = double.TWO if mb.inventory_of(answers)["state"] == "mig_on" else ()
        machine = double.Machine(answers, devices, **switches)
        inner = runner or double.runner(Control)

        def counted(ctx, part, attempt, lines):
            self.calls.append(part["name"])
            return inner(ctx, part, attempt, lines)
        path = self.home / "sense_probe"
        if probe:
            path.write_text("a double of the probe\n")
        elif path.exists():
            path.unlink()
        return tool.Context(ROOT, site or double.Site(host), machine, profile, self.study, self.listing,
                            double.own_cells(), double.own_protocol(), kind, say=self.said.append,
                            runners={"staged_harness": counted, "du_gnb": counted}, probe=path, home=self.home,
                            resolve=tool.resolver(ROOT, profile, self.listing, lenient=True),
                            study_path=self.home / mb.STUDY_FILE)

    def test_a_session_with_mig_off_runs_every_part_on_the_full_device_and_keeps_its_rows(self):
        ctx = self.context("mig_off")
        record, call = tool.run_session(ctx)
        self.assertEqual(self.calls, ["staged_harness-demo_20mhz", "du_gnb-demo_20mhz", "du_gnb-ota_100mhz"])
        self.assertEqual((record["session"], record["state"], record["kind"], record["placement"]),
                         (f"i13-quick-mig_off-{double.STATION}", "mig_off", "quick", "gb300_instances"))
        self.assertEqual(tool.whole(record, self.study), (True, []))
        self.assertEqual((call["binding"], call["refusal"], call["held"]), (None, None, True))
        self.assertIn("the digits of the UUID that nvidia-smi prints", call["full_device"]["said"])
        self.assertEqual((ctx.site.held, ctx.site.released), ([f"i13-quick-mig_off-{double.STATION}-call-1"], 1))
        directory = self.home / "results/runs" / record["session"]
        part = json.loads((directory / "parts/du_gnb-ota_100mhz.1/part.json").read_text())
        self.assertEqual((part["schema"], part["status"], part["counts"]), (mb.PART_SCHEMA, "executed",
                                                                            {"executed": 2, "blocked": 0, "failed": 0}))
        self.assertEqual([(row["id"], row["gpu_sharing"], row["launched_as"], row["binding"]) for row in part["rows"]],
                         [("f11-100-station-monolithic-mps-first-x4", "mps_default", "mps_default", None),
                          ("f11-100-station-monolithic-time_slicing-first-x4", "time_slicing", "time_slicing", None)])
        row = part["rows"][0]
        self.assertEqual((row["control"]["instance"]["kind"], row["slowdown"]["median"]["ratio"]), ("full_device", 1.5))
        self.assertEqual(row["environment"]["sensor"], {})
        self.assertTrue((directory / "calls/1/inventory.json").is_file())
        self.assertTrue((directory / "parts/du_gnb-ota_100mhz.1" / part["launch_root"]
                         / row["launches"]["concurrent"] / "launch.json").is_file())
        self.assertNotIn(mb.VARIABLE, os.environ)
        self.assertEqual(record["study"]["sha256"], tool.hc.digest(self.home / mb.STUDY_FILE))

    def test_a_session_on_the_answers_of_the_station_binds_its_two_instances_and_reads_them_again_at_every_cell(self):
        held, devices = double.load_station()
        receiver, sensor = (item["uuid"] for item in devices)
        # The listing of the station names no process, so the probe is read in the table: both readings are asked.
        ctx = self.context(answers=held["answers"], devices=devices, cuda="parent", in_table_only=True)
        record, call = tool.run_session(ctx)
        self.assertEqual((record["state"], tool.whole(record, self.study)), ("mig_on", (True, [])))
        self.assertTrue(call["proof"]["proven"], call["refusal"])
        self.assertEqual([(call["binding"][role]["uuid"], call["binding"][role]["gpu_instance"]) for role in mb.ROLES],
                         [(receiver, 1), (sensor, 2)])
        directory = self.home / "results/runs" / record["session"]
        kept = json.loads((directory / "calls/1/inventory.json").read_text())
        self.assertEqual((kept["read"]["instances"], kept["problems"]), ("nvidia-smi -q", []))
        self.assertIn("Insufficient Permissions", kept["read"]["tables"])
        for name in ("staged_harness-demo_20mhz", "du_gnb-ota_100mhz"):
            part = json.loads((directory / f"parts/{name}.1/part.json").read_text())
            row = part["rows"][0]
            self.assertEqual((row["gpu_sharing"], row["launched_as"], row["status"]), ("mig", "time_slicing", "executed"))
            self.assertEqual(mb.stated_binding(row), {"receiver": receiver, "sensor": sensor})
            self.assertEqual(row["control"]["instance"], {"kind": "gpu_instance", "profile": "3g.126gb",
                                                          "memory_mib": 126976})
            self.assertEqual(part["engine"]["built_in_instance"], sensor)
        # Every cell read the listing again, and none asked the administrator for a table.
        asked = [words for words in ctx.machine.asked if words == tuple(mb.QUESTIONS["query"])]
        self.assertGreaterEqual(len(asked), 1 + len(self.calls))
        self.assertFalse([words for words in ctx.machine.asked if "sudo" in words])

    def test_a_session_with_mig_on_proves_the_binding_and_launches_two_workers_bound_apart_in_every_arm(self):
        ctx = self.context("two_instances")
        record, call = tool.run_session(ctx)
        self.assertEqual((record["state"], tool.whole(record, self.study)[0]), ("mig_on", True))
        self.assertTrue(call["proof"]["proven"])
        self.assertEqual((call["binding"]["receiver"]["uuid"], call["binding"]["sensor"]["uuid"]),
                         (double.RECEIVER, double.SENSOR))
        self.assertEqual([item[mb.VARIABLE] for item in ctx.machine.probes], [double.RECEIVER, double.SENSOR])
        directory = self.home / "results/runs" / record["session"]
        for name in ("staged_harness-demo_20mhz", "du_gnb-demo_20mhz"):
            part = json.loads((directory / f"parts/{name}.1/part.json").read_text())
            row = part["rows"][0]
            self.assertEqual((row["gpu_sharing"], row["launched_as"], row["status"]), ("mig", "time_slicing", "executed"))
            self.assertEqual(mb.stated_binding(row), {"receiver": double.RECEIVER, "sensor": double.SENSOR})
            self.assertEqual((row["sensor_device"]["told"], row["sensor_device"]["agree"]), (double.SENSOR, True))
            self.assertEqual(row["control"]["instance"], {"kind": "gpu_instance", "profile": "3g.126gb",
                                                          "memory_mib": 124416})
            self.assertEqual(part["engine"]["built_in_instance"], double.SENSOR)
            # What every process of every arm would have been given, as the accepted launchers compute it.
            for arm, place in row["launches"].items():
                launch = json.loads((directory / f"parts/{name}.1" / part["launch_root"] / place / "launch.json").read_text())
                given = {item["role"]: item["given"][mb.VARIABLE] for item in launch["launch"]["processes"]}
                workers = [item for item in launch["launch"]["processes"] if item["cuda"]]
                self.assertLessEqual(len(workers), 2, arm)
                for role, device in given.items():
                    self.assertEqual(device, double.SENSOR if role in ("sensor", "consumer") and arm in gs.SENSOR_ARMS
                                     else double.RECEIVER, (name, arm, role))
        self.assertNotIn(mb.VARIABLE, os.environ, "the environment of the launcher is what it was")
        self.assertTrue(any("is launched in the mode time_slicing" in line for line in self.said))

    def test_every_saved_inventory_of_the_card_starts_no_worker_and_blocks_the_cells_with_its_reason(self):
        for name in ("two_compute_instances_on_one_gpu_instance", "wrong_parent_gpu", "duplicate_uuid", "another_profile"):
            with self.subTest(name):
                self.calls.clear()
                ctx = self.context(name)
                ctx.home = self.home / name
                record, call = tool.run_session(ctx)
                self.assertEqual(self.calls, [], "no runner, and so no worker, was started")
                self.assertEqual(ctx.machine.probes + ctx.machine.started, [], "and no probe")
                self.assertIn(SAVED[name]["expect"], call["refusal"])
                done, missing = tool.whole(record, self.study)
                self.assertFalse(done)
                self.assertEqual(len(missing), 3)
                part = json.loads((ctx.home / "results/runs" / record["session"]
                                   / "parts/staged_harness-demo_20mhz.1/part.json").read_text())
                self.assertEqual((part["status"], [row["status"] for row in part["rows"]]), ("blocked", ["blocked"]))
                self.assertIn(SAVED[name]["expect"], part["rows"][0]["reason"])
                self.assertEqual(part["rows"][0]["gpu_sharing"], "mig")

    def test_a_binding_that_is_not_proven_or_is_contradicted_starts_no_worker(self):
        for switches, words in (({"cuda": "parent", "table": "absent"}, "no reading names the instance"),
                                ({"cuda": "other"}, "of another instance"), ({"seen": 2}, "saw 2 devices")):
            with self.subTest(switches):
                self.calls.clear()
                ctx = self.context("two_instances", **switches)
                ctx.home = self.home / "-".join(str(value) for value in switches.values())
                record, call = tool.run_session(ctx)
                self.assertEqual(self.calls, [])
                self.assertIn(words, call["refusal"])
                self.assertFalse(call["proof"]["proven"])
        self.calls.clear()
        ctx = self.context("two_instances", probe=False)
        ctx.home = self.home / "no-probe"
        record, call = tool.run_session(ctx)
        self.assertEqual(self.calls, [])
        self.assertIn("make core-probe", call["refusal"])

    def test_a_launch_that_was_given_other_devices_than_the_binding_fails_its_cell(self):
        fault = "f11-20-station-monolithic-mig-first-x4"
        ctx = self.context("two_instances", runner=double.runner(Control, fault=fault))
        record, call = tool.run_session(ctx)
        last = tool.newest(record)["du_gnb-demo_20mhz"]
        self.assertEqual((last["status"], last["counts"]["failed"]), ("failed", 1))
        part = json.loads((self.home / last["directory"] / "part.json").read_text())
        self.assertEqual(part["rows"][0]["status"], "failed")
        self.assertIn("a duplicate UUID", part["rows"][0]["reason"])
        self.assertEqual(tool.newest(record)["du_gnb-ota_100mhz"]["status"], "executed", "the parts behind it still run")

    def test_a_later_call_resumes_the_session_and_runs_no_executed_part_again(self):
        broken = {"count": 0}
        good = double.runner(Control)

        def first_fails(ctx, part, attempt, lines):
            if part["name"] == "du_gnb-demo_20mhz" and not broken["count"]:
                broken["count"] += 1
                raise RuntimeError("a receiver that did not start")
            return good(ctx, part, attempt, lines)
        record, call = tool.run_session(self.context("mig_off", runner=first_fails))
        self.assertEqual(tool.whole(record, self.study), (False, ["du_gnb-demo_20mhz is failed in attempt 1"]))
        attempt = self.home / "results/runs" / record["session"] / "parts/du_gnb-demo_20mhz.1"
        self.assertIn("a receiver that did not start", (attempt / "driver-error.txt").read_text())
        self.assertIn("RuntimeError", json.loads((attempt / "part.json").read_text())["reason"])
        self.calls.clear()
        record, call = tool.run_session(self.context("mig_off", runner=first_fails))
        self.assertEqual(self.calls, ["du_gnb-demo_20mhz"], "only the part that was not executed runs again")
        self.assertEqual((call["number"], tool.whole(record, self.study)[0]), (2, True))
        self.assertEqual([item["number"] for item in record["parts"]["du_gnb-demo_20mhz"]["attempts"]], [1, 2])
        self.assertTrue((self.home / "results/runs" / record["session"] / "parts/du_gnb-demo_20mhz.2/part.json").is_file())
        # Asked again, and one part alone: a new attempt, and the earlier one is kept.
        self.calls.clear()
        ctx = self.context("mig_off")
        record, _ = tool.run_session(ctx, only="staged_harness-demo_20mhz", again=True)
        self.assertEqual(self.calls, ["staged_harness-demo_20mhz"])
        self.assertEqual(len(record["parts"]["staged_harness-demo_20mhz"]["attempts"]), 2)
        with self.assertRaises(tool.RunError) as caught:
            tool.run_session(self.context("mig_off"), only="no-such-part")
        self.assertIn("names no part", str(caught.exception))

    def test_a_host_that_is_not_free_and_an_inventory_that_is_not_whole_launch_nothing(self):
        busy = double.Site(double.STATION, free=False)
        with self.assertRaises(tool.RunError) as caught:
            tool.run_session(self.context("mig_off", site=busy))
        self.assertIn("the host is not free", str(caught.exception))
        self.assertEqual((self.calls, busy.released), ([], 0))
        kept = json.loads((self.home / "results/runs" / f"i13-quick-mig_off-{double.STATION}" / "session.json").read_text())
        self.assertEqual((len(kept["calls"]), kept["calls"][0]["held"], kept["parts"]), (1, False, {}))
        for name, words in (("pending_change", "a change of state is pending"),
                            ("enabled_without_an_instance", "lists no instance")):
            with self.assertRaises(tool.RunError) as caught:
                tool.run_session(self.context(name))
            self.assertIn(words, str(caught.exception))
            self.assertIn("python scripts/run_m3.py inventory", str(caught.exception))
        self.assertEqual(self.calls, [])

    def test_the_two_states_and_the_two_kinds_are_four_sessions_and_a_rehearsal_names_its_host(self):
        self.assertEqual({tool.session_directory(self.home, kind, state, "h").name for kind in mb.KINDS for state in mb.STATES},
                         {"i13-session-mig_off-h", "i13-session-mig_on-h", "i13-quick-mig_off-h", "i13-quick-mig_on-h"})
        record, call = tool.run_session(self.context("not_capable", host=double.SPARK))
        self.assertEqual((record["host"], record["role"], record["placement"], record["state"]),
                         (double.SPARK, "reference", "one_spark", "mig_off"))
        self.assertEqual(call["state"], mb.NOT_CAPABLE)
        part = json.loads((self.home / tool.newest(record)["staged_harness-demo_20mhz"]["directory"] / "part.json").read_text())
        self.assertEqual({(row["host"], row["placement"]) for row in part["rows"]}, {(double.SPARK, "one_spark")})
        # A session keeps the host and the state it was begun on.
        other = self.context("mig_off", host=double.SPARK)
        other.profile = dict(other.profile, host="another-host")
        (self.home / "results/runs/i13-quick-mig_off-another-host").mkdir(parents=True)
        (self.home / "results/runs/i13-quick-mig_off-another-host/session.json").write_text(json.dumps(record))
        with self.assertRaises(tool.RunError) as caught:
            tool.run_session(other)
        self.assertIn("holds the session of", str(caught.exception))

    def test_the_tool_gives_a_step_the_environment_of_the_gates_and_no_source_path(self):
        os.environ.update(PYTHONPATH="src", CUDA_MPS_PIPE_DIRECTORY="/somewhere", CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="50")
        ctx = self.context("mig_off")
        env = ctx.environment({mb.VARIABLE: double.SENSOR})
        self.assertNotIn("PYTHONPATH", env)
        self.assertFalse([name for name in env if name.startswith("CUDA_MPS")])
        self.assertEqual((env[mb.VARIABLE], env["VIRTUAL_ENV"]), (double.SENSOR, str(ROOT / "isac")))
        self.assertTrue(env["PATH"].startswith(str(ROOT / "isac" / "bin") + os.pathsep))


class Said(unittest.TestCase):
    """The lines of a part: the cases of an accepted driver under the names of this step."""

    def test_the_checks_of_an_accepted_case_are_checks_of_the_case_of_this_step_and_a_failed_one_is_never_folded(self):
        said = []
        lines = tool.Lines(say=said.append)
        view = tool.View(lines, "du_gnb-demo_20mhz", {"time_slicing": "mig"})
        with view.under("set", "the grant set and the stimulus of Sprint 5.1"):
            view.check("grant_set", "declared set", True, "36 members")
            view.check("stimulus", "known payload", True, "36 of 36")
            view.note("stimulus", "a note of an accepted case")
        self.assertEqual(said, ["PASS  I-13 du_gnb-demo_20mhz set accepted case: 2 of 2 checks of the grant set and the "
                                "stimulus of Sprint 5.1 passed, grant_set declared set, stimulus known payload"])
        self.assertTrue(view.passed("set"))
        self.assertFalse(view.passed("set", "sensor"), "a case that made no check has not passed")
        # A check that an accepted driver fails under its own case name fails the case of this step, in a line of its own.
        with view.under("build", "the build case of Sprint 5.1"):
            view.check("build", "receipt", True, "verifies")
            view.check("grant_set", "transmit grids", False, "a grid\x00 is\nmissing")
            view.note("grant_set", "the end of a log")
        self.assertFalse(view.passed("build"))
        self.assertIn("FAIL  I-13 du_gnb-demo_20mhz build grant_set transmit grids: a grid\\x00 is | missing", said)
        self.assertIn("NOTE  I-13 du_gnb-demo_20mhz build the end of a log", said)
        self.assertEqual([item["case"] for item in lines.failed()], ["du_gnb-demo_20mhz build"])
        # A launch mode is said under the entry of the family that it runs in the state of the session.
        view.check("time_slicing", "cell first-x4", True, "three arms")
        view.note("mps_default", "another entry")
        self.assertEqual(said[-2:], ["PASS  I-13 du_gnb-demo_20mhz mig cell first-x4: three arms",
                                     "NOTE  I-13 du_gnb-demo_20mhz mps_default another entry"])
        self.assertTrue(view.passed("time_slicing"))
        self.assertTrue(all(line.isascii() and "\n" not in line for line in said))

    def test_an_unexpected_fault_fails_its_case_and_a_case_without_a_check_has_failed(self):
        lines = tool.Lines(say=lambda text: None)
        view = tool.View(lines, "part")
        with tempfile.TemporaryDirectory() as temporary:
            def broken():
                raise KeyError("engine_dir")
            self.assertEqual(view.guarded("sensor", broken, temporary, "default"), "default")
            self.assertIn("KeyError", (Path(temporary) / "driver-error-sensor.txt").read_text())
            self.assertIsNone(view.guarded("silent", lambda: None, temporary))
            self.assertEqual(view.guarded("good", lambda: view.check("good", "one", True, "fine") and 7, temporary), 7)
        self.assertEqual([(item["case"], item["check"], item["passed"]) for item in lines.results],
                         [("part sensor", "driver", False), ("part silent", "driver", False), ("part good", "one", True)])
        self.assertIn("the case produced no check", lines.results[1]["detail"])
        self.assertEqual((view.passed("good"), view.passed("sensor")), (True, False))


class Tool(unittest.TestCase):
    """What the tool reads without a build, and its commands that change nothing."""

    def setUp(self):
        self.listing, _ = chain_tool.load_list(ROOT, ROOT / STUDY["chain"]["list"])

    def test_the_inputs_of_both_receivers_resolve_for_a_station_and_for_the_reference_host(self):
        for host in (double.STATION, double.SPARK):
            profile = double.own_profile(host)
            lenient = tool.resolver(ROOT, profile, self.listing, lenient=True)
            staged = tool.staged_inputs(STUDY, "session", "mig_on", profile, self.listing, double.own_cells(), lenient)
            self.assertEqual((staged["launch"], staged["names"]), (
                {"time_slicing": [{"window_phase": "third", "sensor_load": 1}, {"window_phase": "first", "sensor_load": 1},
                                  {"window_phase": "first", "sensor_load": 4}]}, {"time_slicing": "mig"}))
            self.assertEqual([cell["run"]["axes"]["gpu_sharing"] for cell in staged["views"]], ["time_slicing"] * 3)
            self.assertEqual([cell["run"]["axes"]["gpu_sharing"] for cell in staged["cells"]], ["mig"] * 3)
            self.assertEqual(len(staged["every"]), 8)
            changed = {item["key"]: item["host"] for item in staged["changes"]}
            self.assertEqual(changed, {"expect.cuda_architecture": 103} if host == double.STATION else {})
            gnb = tool.du_inputs(STUDY, "quick", "mig_off", profile, self.listing, double.own_cells(),
                                 double.own_protocol(), lenient, "ota_100mhz")
            self.assertEqual(list(gnb["item"]["launch"]), ["mps_default", "time_slicing"])
            self.assertEqual([cell["id"] for cell in gnb["item"]["planned"]],
                             ["f11-100-station-monolithic-mps-first-x4", "f11-100-station-monolithic-time_slicing-first-x4"])
            changed = {item["key"]: item["host"] for item in gnb["changes"]}
            self.assertEqual(changed, {"cells.0.sensor.run": "{passed:sense-core}", "sensor.engines_of": "station"}
                             if host == double.STATION else {})
            # The overlay of a driver keeps the order of its keys (rule 42): its launches are those of the registry.
            self.assertEqual(list(gnb["config"]["launch"]), [name for name in gs.ENTRIES if name in gnb["config"]["launch"]])

    def test_the_probe_is_found_in_the_build_of_the_core_that_the_configurations_name(self):
        frozen = json.loads((ROOT / STUDY["receivers"]["du_gnb"]["config"]).read_text())
        self.assertEqual(tool.probe_of(ROOT, STUDY), ROOT / frozen["core_build"] / "probe" / "sense_probe")
        with tempfile.TemporaryDirectory() as temporary:
            other = Path(temporary) / "other.json"
            other.write_text(json.dumps(dict(frozen, core_build="build/another-core")), encoding="ascii")
            study = copy.deepcopy(STUDY)
            study["receivers"]["du_gnb"]["config"] = str(other)
            with self.assertRaises(tool.RunError) as caught:
                tool.probe_of(ROOT, study)
            self.assertIn("other builds of the core", str(caught.exception))
            other.write_text(json.dumps({key: value for key, value in frozen.items() if key != "core_build"}),
                             encoding="ascii")
            with self.assertRaises(tool.RunError) as caught:
                tool.probe_of(ROOT, study)
            self.assertIn("names no build of the core", str(caught.exception))

    def test_a_station_without_its_chain_says_which_gate_it_waits_for(self):
        profile = double.own_profile()
        strict = tool.resolver(ROOT, profile, self.listing)
        with self.assertRaises(tool.RunError) as caught:
            tool.du_inputs(STUDY, "session", "mig_on", profile, self.listing, double.own_cells(), double.own_protocol(),
                           strict, "demo_20mhz")
        self.assertIn("holds no chain of I-12", str(caught.exception))
        with self.assertRaises(tool.RunError) as caught:
            tool.overlay_of(self.listing, {"gate": "no-such-gate", "name": "mps_pacing"})
        self.assertIn("holds no overlay", str(caught.exception))

    def test_the_commands_that_read_change_nothing_and_say_what_the_administrator_does(self):
        lines = tool.administrator_lines(STUDY, "mig_off")
        self.assertIn("    sudo nvidia-smi -i 0 -mig 1", lines)
        self.assertIn("    sudo nvidia-smi mig -i 0 -cgi 3g.126gb,3g.126gb -C", lines)
        self.assertIn("    sudo nvidia-smi -i 0 -mig 0", lines)
        self.assertIn("This tool changes no state.", " ".join(lines))
        self.assertIn("This host is now in the state MIG off.", lines)
        said = []
        machine = double.Machine(SAVED["two_instances"]["answers"], double.TWO)
        with tempfile.TemporaryDirectory() as temporary:
            args = type("Args", (), {"record": Path(temporary) / "inventory.json"})()
            self.assertEqual(tool.cmd_inventory(args, machine, said.append), 0)
            mb.check_inventory(json.loads(args.record.read_text()))
            with self.assertRaises(tool.RunError):
                tool.cmd_inventory(args, machine, said.append)
        self.assertIn("state MIG on", said[0])
        self.assertTrue(any("GPU instance 2 on GPU 0: 3g.126gb" in line for line in said))
        self.assertEqual(tool.cmd_inventory(type("Args", (), {"record": None})(), double.Machine({}), [].append), 1)
        # Nothing but questions was asked of nvidia-smi: no option that changes a mode or an instance.
        self.assertTrue(all(words in [tuple(question) for question in mb.QUESTIONS.values()] for words in machine.asked))
        for question in mb.QUESTIONS.values():
            self.assertFalse({"-mig", "-cgi", "-cci", "-dgi", "-dci", "-C"} & set(question))


if __name__ == "__main__":
    unittest.main()
