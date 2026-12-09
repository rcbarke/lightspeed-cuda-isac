"""Check the Sprint 5.1 gate runner against tool doubles. No compiler, source, build, NumPy or GPU is needed."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/accept_s5_1.sh"
BLOCK = b"the first kept decode of the first arm"
BLOCK_SHA256 = hashlib.sha256(BLOCK).hexdigest()
GUARD = {"static": "PASS  S4.7 static frozen: the 10 files that rule G2 freezes have the bytes of the baseline\n"
                   "PASS  S4.7 static native: added: native/ocudu_adapter/du/grant_core.cpp and 20 more; wired: "
                   "native/ocudu_adapter/CMakeLists.txt. Rebuild with make adapter-build-o3\n"
                   "NOTE  S4.7 static demonstration suite: owed",
         "built": "PASS  S4.7 built adapter: pilot_ls and obs_tail of the deployment have the bytes of the baseline",
         "deployed": "PASS  S4.7 deployed loop: eight of eight scenarios function"}
GRADE = """PASS  S5.1 build receipt: build/ocudu-du-o3 verifies against isac-du.json
PASS  S5.1 inner_off accounting: grants.jsonl and radio.jsonl hold 3 offered grants, each exactly once under 3 different keys
PASS  S5.1 tap inner bytes: the decoded bytes of 6 of 6 members that both arms kept are the same file in both
PASS  S5.1 parity inner_on flat: 8 estimates of the receiver on live allocations
NOTE  S5.1 fallbacks a fallback was seen. It is recorded and graded nowhere: see fallbacks.json
du_grants: 10 of 10 cases passed, 4 of 4 checks"""
GRADE_JSON = {"judgment": "pass", "hardware_gate": "closed", "cases": 10, "cases_passed": 10, "checks": 4,
              "checks_passed": 4, "checks_failed": 0}
# What the static check of the guard records of the demonstration suite, and the two groups of the
# record of the demonstration that the gate sorts the changed files by.
ADDED = ["native/ocudu_adapter/du/grant_core.cpp", "native/ocudu_adapter/du/pin/0001.patch"]
WIRED = "native/ocudu_adapter/README.md"
HELD = "native/ocudu_adapter/observer/pilot_ls.cpp"
BASELINE = {"native": {"files": [HELD, WIRED], "wirable": {WIRED: ["0123456789abcdef"]}}}


def static_record(owed=False, changed=()):
    return json.dumps({"findings": [{"name": "frozen", "state": "pass"},
                                    {"name": "demonstration suite", "state": "note" if owed else "pass", "owed": owed,
                                     "changed": list(changed), "documents": ["Makefile"], "detail": "said by the guard"}]})


DU_RECEIPT = {"executables": {"du_gnb": {"sha256": "0123456789abcdef" * 4}}, "split": "monolithic", "tests_run": 126,
              "compiler_warnings": 0, "ingress": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols"},
              "application": {"version": "0.1.0"}, "o3_route": {"compiled": True}, "patch": {"series_sha256": "23" * 32},
              "scheduler_correction": {"linked": True, "member": "ue_event_manager.cpp.o"},
              "scheduler_side": {"compiled_without_phy_headers": True,
                                 "upstream_symbols": [{"symbol": "ocudu::ul_sched_info", "file": "include/a.h"},
                                                      {"symbol": "ocudu::slot_point", "file": "include/b.h"}]}}
CTEST = "\n".join(f" {n + 1}/126 Test #{n + 1}: grant_core_case_{n} ..............   Passed    0.00 sec" for n in range(14)) \
    + "\n100% tests passed, 0 tests failed out of 126\n"
UNIT = "Ran 120 tests in 60.000s\n\nOK"
CARD = "Ran 22 tests in 9.500s\n\nOK"
# The interpreter double answers each gate from FAKE_* variables and logs the call. Inline programs
# of the gate are run by the real interpreter, and the builders leave what the real ones leave.
PYTHON_DOUBLE = """#!/bin/sh
root={root}
echo "$*" >> "$root/calls.log"
answer() {{ printf '%s\\n' "$1"; exit "${{2:-0}}"; }}
case "$*" in
    "-c "*) exec {real} "$@" ;;
    "-m pip freeze --all") answer "numpy==2.2.6" ;;
    "scripts/demo_guard.py static --record "*) printf '%s' "$FAKE_STATIC_RECORD" > "$4"
        answer "$FAKE_STATIC" "${{FAKE_STATIC_STATUS:-0}}" ;;
    "scripts/demo_guard.py built "*) answer "$FAKE_BUILT" "${{FAKE_BUILT_STATUS:-0}}" ;;
    "scripts/demo_guard.py deployed "*) answer "$FAKE_DEPLOYED" "${{FAKE_DEPLOYED_STATUS:-0}}" ;;
    "scripts/demo_guard.py lock --hold "*) answer "PASS  S4.7 lock host: no deployment, no client, no run of the study" \\
        "${{FAKE_LOCK_STATUS:-0}}" ;;
    "scripts/demo_guard.py lock --release "*) answer "demo_guard: the hold of the host was removed" ;;
    "scripts/run_tests.py --suite demo") answer "$FAKE_UNIT" ;;
    "scripts/run_tests.py --suite twin") answer "$FAKE_UNIT" ;;
    "tests/unit/test_du_grants.py -v") answer "$FAKE_CARD" ;;
    "scripts/host_state.py record --output "*) echo '{{}}' > "$4"
        answer "host state 0a259620854b4d04 of spark-ecf8, recorded 2026-12-09T05:00:00Z" ;;
    "scripts/host_state.py check "*) answer "host_state: not a quiet host: desktop_session: a desktop session runs" 1 ;;
    "scripts/tuning_ledger.py check") answer "tuning_ledger: the ledger holds 0 line(s) of tuning-ledger/v1, 0 open" ;;
    "scripts/native_adapter.py build --run-dir "*|"scripts/native_adapter.py build --o3 --run-dir "*)
        for word in "$@"; do last=$previous; previous=$word; if [ "$last" = "--run-dir" ]; then directory=$word; fi; done
        mkdir -p "$directory"; printf '%s' "$FAKE_CTEST" > "$directory/adapter-test.log"
        exit "${{FAKE_ADAPTER_STATUS:-0}}" ;;
    "scripts/native_adapter.py verify"*) answer '{{}}' ;;
    "scripts/native_du.py build "*) answer "DU build: build/ocudu-du-o3" "${{FAKE_DU_BUILD_STATUS:-0}}" ;;
    "scripts/native_du.py verify") answer "$FAKE_DU_RECEIPT" ;;
    "tests/integration/du_grants.py --config "*) cp -r "$root/driver-output" "$5"; exit "${{FAKE_DRIVER_STATUS:-0}}" ;;
    "scripts/check_pins.py --worktrees") answer "OK ocudu at the locked commit" ;;
    *) echo "python double: unexpected call: $*" >&2; exit 97 ;;
esac
"""


def line(sequence, key, **more):
    return json.dumps(dict({"key": key, "sequence": sequence, "member_id": "inner-s07", "kept": None}, **more))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        shutil.copy(SCRIPT, self.root / "scripts/accept_s5_1.sh")
        (self.root / "isac/bin").mkdir(parents=True)
        python = self.root / "isac/bin/python"
        python.write_text(PYTHON_DOUBLE.format(root=shlex.quote(str(self.root)), real=shlex.quote(sys.executable)))
        python.chmod(0o755)
        (self.root / "configs/integration").mkdir(parents=True)
        (self.root / "configs/integration/du_grants.json").write_text("{}")
        (self.root / "experiments/demo").mkdir(parents=True)
        (self.root / "experiments/demo/baseline.json").write_text(json.dumps(BASELINE))
        self.driver_output()
        self.environment = dict(os.environ, FAKE_STATIC=GUARD["static"], FAKE_STATIC_RECORD=static_record(),
                                FAKE_BUILT=GUARD["built"],
                                FAKE_DEPLOYED=GUARD["deployed"], FAKE_UNIT=UNIT, FAKE_CARD=CARD, FAKE_CTEST=CTEST,
                                FAKE_DU_RECEIPT=json.dumps(DU_RECEIPT))

    def driver_output(self, grade=GRADE, grade_json=None, keys=("du.1.20007.0.4660", "du.1.20008.0.4660",
                                                               "du.1.20009.0.4660"), block=BLOCK):
        out = self.root / "driver-output"
        if out.exists():
            shutil.rmtree(out)
        for arm in ("inner_off", "wide_off"):
            (out / "arms" / arm / "du/decoded").mkdir(parents=True)
            (out / "arms" / arm / "du/grants.jsonl").write_text("".join(line(n, key) + "\n" for n, key in enumerate(keys)))
            (out / "arms" / arm / "du/radio.jsonl").write_text(
                "".join(line(n, key, kept=0 if n == 1 else None) + "\n" for n, key in enumerate(keys)))
            (out / "arms" / arm / "du/decoded/0000.bin").write_bytes(block)
        (out / "grade.txt").write_text(grade + "\n")
        (out / "grade.json").write_text(json.dumps(grade_json or GRADE_JSON))
        (out / "grant_set.json").write_text(json.dumps({"members": [
            {"member_id": "inner-s07", "tb_sha256": BLOCK_SHA256, "prb_start": 10, "prb_count": 24, "slot": 7,
             "tbs_bytes": len(BLOCK)}]}))

    def run_gate(self, *arguments, **changes):
        environment = dict(self.environment, **changes)
        done = subprocess.run(["bash", str(self.root / "scripts/accept_s5_1.sh"), "--run-dir", str(self.root / "run"),
                               *arguments], capture_output=True, text=True, env=environment, check=False)
        summary = (self.root / "run/summary.txt").read_text() if (self.root / "run/summary.txt").is_file() else ""
        calls = (self.root / "calls.log").read_text().splitlines() if (self.root / "calls.log").is_file() else []
        return done, summary, calls

    def place(self, calls, start):
        return next(index for index, call in enumerate(calls) if call.startswith(start))

    def test_all_gates_pass_and_the_guard_runs_first_after_the_builds_and_last(self):
        done, summary, calls = self.run_gate()
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        self.assertNotIn("FAIL  ", summary)
        self.assertIn("Sprint 5.1: BUILD ACCEPTED on this DGX Spark", summary)
        self.assertIn("Latency was recorded and not graded", summary)
        for text in ("PASS  S4.7 static native: added: native/ocudu_adapter/du/grant_core.cpp",
                     "PASS  S5.1 demonstration suite: not owed",
                     "PASS  twin suite, which holds the unit gate of S5.1, the rehearsal of its driver and the unit gates "
                     "of S5.6: make test (120 ran, 0 skipped)",
                     "PASS  S5.6 host state: host state 0a259620854b4d04 of spark-ecf8",
                     "NOTE  S5.6 quiet-host check, recorded and not graded: not a quiet host: desktop_session",
                     "PASS  S5.6 the ledger holds 0 line(s) of tuning-ledger/v1",
                     "PASS  S5.1 host: free, and held by run while it builds and launches",
                     "PASS  S5.1 control adapter: rebuilt against the Sprint 1.1 build and verified; 14 cases of the new cores",
                     "PASS  S5.1 O3 adapter: rebuilt against the patched receiver and verified: make adapter-build-o3",
                     "PASS  S5.1 DU build: build/ocudu-du-o3 built against the patched receiver and verified: du_gnb "
                     "0123456789ab, the split monolithic with the ingress upper_phy_grid at ru_uplink_symbols, version 0.1.0, "
                     "2 upstream symbols of the scheduler side in 2 files, compiled without a header of a PHY, the "
                     "scheduler with the correction of the attach order linked in place of the member "
                     "ue_event_manager.cpp.o, 126 adapter tests",
                     "PASS  S4.7 built adapter",
                     "PASS  S5.1 tap inner bytes",
                     "NOTE  S5.1 fallbacks a fallback was seen",
                     "PASS  S5.1 integration grade: 10 of 10 cases, 4 of 4 checks, judgment pass, hardware gate closed",
                     "PASS  S5.1 account: lines of grants.jsonl, lines of radio.jsonl and different keys per arm: inner_off "
                     "3/3/3; wide_off 3/3/3; every offered grant is in both files exactly once",
                     "PASS  S5.1 a second reader recovers a decode: grant du.1.20008.0.4660 of the member inner-s07, blocks "
                     f"10 to 33 of slot 7, {len(BLOCK)} bytes; SHA-256 of decoded/0000.bin {BLOCK_SHA256[:16]} by sha256sum",
                     "PASS  S4.7 deployed loop", "PASS  S5.1 sources at the locked revisions after the runs"):
            self.assertIn(text, summary)
        order = [self.place(calls, start) for start in (
            "scripts/demo_guard.py static", "scripts/run_tests.py --suite twin",
            "scripts/host_state.py record", "scripts/demo_guard.py lock --hold run",
            "scripts/native_adapter.py build --run-dir", "scripts/native_adapter.py build --o3", "scripts/native_du.py build",
            "scripts/demo_guard.py built", "tests/integration/du_grants.py --config configs/integration/du_grants.json",
            "scripts/demo_guard.py lock --release", "scripts/demo_guard.py deployed", "scripts/check_pins.py")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("scripts/run_tests.py --suite demo", calls)  # not owed: the suite is not run again
        # The twin suite holds the unit gates of the cards: none of them is run a second time.
        self.assertFalse([call for call in calls if call.startswith("tests/unit/")])
        self.assertEqual(sum(call.startswith("scripts/run_tests.py") for call in calls), 1)
        self.assertFalse(any(call.startswith("python double: unexpected") for call in calls))
        self.assertTrue((self.root / "run/host_state.json").is_file())
        self.assertTrue((self.root / "run/du_grants/grade.json").is_file())

    def test_the_demonstration_suite_runs_for_a_file_a_deployment_runs_and_not_for_a_file_of_the_study(self):
        # Files that the study added under native/, and a README of a native tree that gained lines: no
        # deployment runs them, the rebuild and the guard's check of the tools hold them, and the gate
        # runs no test of the demonstration.
        done, summary, calls = self.run_gate(FAKE_STATIC_RECORD=static_record(True, ADDED + [WIRED]))
        self.assertEqual(done.returncode, 0, done.stdout[-2000:])
        self.assertNotIn("scripts/run_tests.py --suite demo", calls)
        self.assertIn("NOTE  S5.1 demonstration suite: not run by this gate: 3 file(s) changed since its last pass on "
                      "this host, each one added by the study under native/ or a build list or README that gained lines "
                      f"({ADDED[0]}, {ADDED[1]}, {WIRED})", summary)
        self.assertIn("runs at the end of the stage: make test-demo", summary)
        self.assertIn("PASS  S5.1 control adapter: rebuilt", summary)
        self.assertIn("PASS  S4.7 built adapter", summary)
        self.assertIn("Sprint 5.1: BUILD ACCEPTED on this DGX Spark", summary)
        # One file among them that a deployment runs, here a native source of the baseline or a shared
        # tool: the suite is owed before the patch is accepted, and the gate runs it.
        for changed in (ADDED + [HELD], ["scripts/run_demo.py"], ADDED + ["tests/test_accept_s4_5.py"]):
            shutil.rmtree(self.root / "run")
            (self.root / "calls.log").unlink()
            done, summary, calls = self.run_gate(FAKE_STATIC_RECORD=static_record(True, changed))
            self.assertEqual(done.returncode, 0, done.stdout[-2000:])
            self.assertIn("scripts/run_tests.py --suite demo", calls)
            self.assertIn(f"The demonstration suite is owed: {changed[-1]} has other bytes than at its last pass", summary)
            self.assertIn("PASS  S5.1 demonstration suite, owed and run here: make test-demo (120 ran, 0 skipped)", summary)
        shutil.rmtree(self.root / "run")
        done, summary, _ = self.run_gate("--no-demo-suite", FAKE_STATIC_RECORD=static_record(True, [HELD]))
        self.assertEqual(done.returncode, 1)
        self.assertIn(f"FAIL  S5.1 demonstration suite: owed: {HELD} has other bytes than at its last pass on this host, "
                      "and a deployment runs them or the suite tests them. Run it: make test-demo", summary)
        self.assertIn("Sprint 5.1: NOT ACCEPTED on this host", summary)
        # A host without a pass of the suite owes it, whatever changed.
        shutil.rmtree(self.root / "run")
        done, summary, _ = self.run_gate("--no-demo-suite", FAKE_STATIC_RECORD=static_record(True))
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 demonstration suite: owed: this host holds no pass of it. Run it: make test-demo", summary)
        # A record of the static check that cannot be read closes no gate.
        shutil.rmtree(self.root / "run")
        done, summary, _ = self.run_gate(FAKE_STATIC_RECORD="{}")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 demonstration suite: the record of the static check names no state of the "
                      "demonstration suite", summary)

    def test_a_quick_check_runs_the_du_alone_and_accepts_nothing(self):
        # The demonstration suite is owed here, as it is after every change of a native file: a quick check
        # does not run it and does not ask whether it is owed.
        done, summary, calls = self.run_gate("--quick", FAKE_STATIC_RECORD=static_record(True, [HELD]))
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        self.assertNotIn("FAIL  ", summary)
        self.assertIn("Sprint 5.1 quick check of the DU on ", summary.splitlines()[0])
        self.assertIn("NOTE  This is no acceptance", summary)
        self.assertIn("Sprint 5.1 quick check: the DU was built, launched on every arm and graded without a failure. NOT AN "
                      "ACCEPTANCE", summary)
        self.assertIn("Run: make accept-s5.1", summary)
        self.assertNotIn("BUILD ACCEPTED", summary)
        for text in ("PASS  S4.7 static native: added: native/ocudu_adapter/du/grant_core.cpp",
                     "SKIP  S5.1 demonstration suite and twin suite: not run by a quick check",
                     "PASS  S5.1 unit gate, run directly: python tests/unit/test_du_grants.py (22 ran, 0 skipped)",
                     "PASS  S5.1 host: free, and held by run while it builds and launches",
                     "SKIP  S5.1 control adapter, O3 adapter and the guard's check of the builds",
                     "PASS  S5.1 DU build: build/ocudu-du-o3 built against the patched receiver and verified",
                     "PASS  S5.1 integration grade: 10 of 10 cases, 4 of 4 checks, judgment pass, hardware gate closed",
                     "PASS  S5.1 account: lines of grants.jsonl, lines of radio.jsonl and different keys per arm",
                     "PASS  S5.1 a second reader recovers a decode",
                     "SKIP  S5.1 the guard's deployment of the demonstration",
                     "PASS  S5.1 sources at the locked revisions after the runs"):
            self.assertIn(text, summary)
        order = [self.place(calls, start) for start in (
            "scripts/demo_guard.py static", "tests/unit/test_du_grants.py", "scripts/demo_guard.py lock --hold run",
            "scripts/native_du.py build", "scripts/native_du.py verify",
            "tests/integration/du_grants.py --config configs/integration/du_grants.json",
            "scripts/demo_guard.py lock --release", "scripts/check_pins.py")]
        self.assertEqual(order, sorted(order))
        left_out = ("scripts/run_tests.py", "tests/unit/test_du_grants_driver.py", "tests/unit/test_host_state.py",
                    "tests/unit/test_tuning_ledger.py", "scripts/host_state.py", "scripts/tuning_ledger.py",
                    "scripts/native_adapter.py", "scripts/demo_guard.py built", "scripts/demo_guard.py deployed")
        self.assertFalse([call for call in calls if call.startswith(left_out)])
        for name in ("host_state.json", "built.txt", "deployed.txt", "twin-suite.log", "demo-suite.log"):
            self.assertFalse((self.root / "run" / name).exists(), name)

    def test_a_quick_check_fails_where_the_du_fails_and_names_its_evidence_apart(self):
        self.driver_output(grade=GRADE.replace("PASS  S5.1 inner_off accounting", "FAIL  S5.1 inner_off launch: exit status "
                                               "-6\nNOTE  S5.1 inner_off du.log: OCUDU FATAL ERROR: a reason\nPASS  S5.1 "
                                               "inner_off accounting"),
                           grade_json=dict(GRADE_JSON, judgment="fail", hardware_gate="open", checks_failed=1,
                                           checks_passed=3, cases_passed=9))
        done, summary, _ = self.run_gate("--quick", FAKE_DRIVER_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 inner_off launch: exit status -6", summary)
        self.assertIn("NOTE  S5.1 inner_off du.log: OCUDU FATAL ERROR: a reason", summary)   # the reason is in the summary
        self.assertIn("Sprint 5.1 quick check: FAILED.", summary)
        self.assertIn("du_grants/launch-<arm>.txt", summary)
        self.assertNotIn("NOT ACCEPTED", summary)
        shutil.rmtree(self.root / "run")
        self.driver_output()
        done, summary, calls = self.run_gate("--quick", FAKE_CARD="Ran 24 tests in 9.500s\n\nOK (skipped=2)")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 unit gate, run directly: python tests/unit/test_du_grants.py (24 ran, 2 skipped", summary)
        shutil.rmtree(self.root / "run")
        done, summary, calls = self.run_gate("--quick", FAKE_STATIC="FAIL  S4.7 static frozen: gui/index.html changed",
                                             FAKE_STATIC_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("Sprint 5.1 quick check: FAILED.", summary)
        # Without --run-dir the evidence of a quick check is named apart from that of an acceptance.
        plain = subprocess.run(["bash", str(self.root / "scripts/accept_s5_1.sh"), "--quick"], capture_output=True, text=True,
                               env=self.environment, check=False)
        self.assertEqual(plain.returncode, 0, plain.stdout[-2000:] + plain.stderr[-2000:])
        made = [path.name for path in (self.root / "results/runs").iterdir()]
        self.assertEqual(len(made), 1)
        self.assertTrue(made[0].startswith("s51-quick-"), made)

    def test_a_failed_guard_check_fails_the_gate_at_each_of_its_three_places(self):
        for name in ("STATIC", "BUILT", "DEPLOYED"):
            with self.subTest(check=name):
                if (self.root / "run").exists():
                    shutil.rmtree(self.root / "run")
                done, summary, _ = self.run_gate(**{f"FAKE_{name}": f"FAIL  S4.7 {name.lower()} frozen: gui/index.html changed",
                                                    f"FAKE_{name}_STATUS": "1"})
                self.assertEqual(done.returncode, 1)
                self.assertIn(f"FAIL  S4.7 {name.lower()} frozen: gui/index.html changed", summary)
                self.assertIn("Sprint 5.1: NOT ACCEPTED on this host", summary)

    def test_a_host_that_is_not_free_builds_and_launches_nothing(self):
        done, summary, calls = self.run_gate(FAKE_LOCK_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 host: not free", summary)
        self.assertIn("SKIP  S5.1 builds, integration driver, account and record recovery: the host is not free", summary)
        self.assertFalse(any(call.startswith(("scripts/native_", "tests/integration/")) for call in calls))
        self.assertFalse(any(call.startswith("scripts/demo_guard.py lock --release") for call in calls))

    def test_a_failed_du_build_launches_nothing_and_gives_the_host_back(self):
        done, summary, calls = self.run_gate(FAKE_DU_BUILD_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 DU build: build or verification failed", summary)
        self.assertIn("SKIP  S5.1 integration driver, account and record recovery: no DU build", summary)
        self.assertFalse(any(call.startswith("tests/integration/") for call in calls))
        self.assertTrue(any(call.startswith("scripts/demo_guard.py lock --release") for call in calls))
        shutil.rmtree(self.root / "run")
        without = dict(DU_RECEIPT, scheduler_side=dict(DU_RECEIPT["scheduler_side"], compiled_without_phy_headers=False))
        done, summary, _ = self.run_gate(FAKE_DU_RECEIPT=json.dumps(without))
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 DU build: the receipt is unusable", summary)
        # A DU whose scheduler is that of the pinned source serves its test UE or does not: it is no DU of this gate.
        for correction in (None, {"linked": False, "member": "ue_event_manager.cpp.o"}):
            shutil.rmtree(self.root / "run")
            done, summary, calls = self.run_gate(FAKE_DU_RECEIPT=json.dumps(dict(DU_RECEIPT, scheduler_correction=correction)))
            self.assertEqual(done.returncode, 1)
            self.assertIn("FAIL  S5.1 DU build: the receipt is unusable", summary)
            self.assertIn("the DU does not hold the scheduler with the correction of the attach order",
                          (self.root / "run/du-verify.log").read_text())

    def test_a_failed_check_a_joined_key_and_a_changed_decode_fail(self):
        self.driver_output(grade=GRADE.replace("PASS  S5.1 tap inner bytes", "FAIL  S5.1 tap inner bytes"),
                           grade_json=dict(GRADE_JSON, judgment="fail", hardware_gate="open", checks_failed=1,
                                           checks_passed=3, cases_passed=9))
        done, summary, _ = self.run_gate(FAKE_DRIVER_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 tap inner bytes", summary)
        self.assertIn("FAIL  S5.1 integration grade: 9 of 10 cases, 3 of 4 checks, judgment fail", summary)
        shutil.rmtree(self.root / "run")
        self.driver_output(keys=("du.1.20007.0.4660", "du.1.20008.0.4660", "du.1.20007.0.4660"))
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 account: lines of grants.jsonl, lines of radio.jsonl and different keys per arm: inner_off "
                      "3/3/2;", summary)
        shutil.rmtree(self.root / "run")
        self.driver_output(block=BLOCK + b"!")
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 a second reader recovers a decode: decoded/0000.bin of the first arm has the digest", summary)
        shutil.rmtree(self.root / "run")
        self.driver_output(grade="du_grants: 0 of 10 cases passed, 0 of 0 checks")
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S5.1 integration driver produced no graded checks", summary)

    def test_a_skipped_unit_case_cannot_close_the_gate_and_evidence_is_never_overwritten(self):
        done, summary, _ = self.run_gate(FAKE_UNIT="Ran 120 tests in 60.000s\n\nOK (skipped=1)")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  twin suite, which holds the unit gate of S5.1, the rehearsal of its driver and the unit gates "
                      "of S5.6: make test (120 ran, 1 skipped: the native unit cases need cmake, ctest, a C++17 compiler "
                      "and the hydrated source of the receiver", summary)
        again, _, _ = self.run_gate()
        self.assertEqual(again.returncode, 2)
        self.assertIn("already exists. Evidence is never overwritten.", again.stderr)
        usage = subprocess.run(["bash", str(self.root / "scripts/accept_s5_1.sh"), "--jobs", "none"], capture_output=True,
                               text=True, check=False)
        self.assertEqual(usage.returncode, 2)
        self.assertIn("Usage: bash scripts/accept_s5_1.sh", usage.stderr)
        shown = subprocess.run(["bash", str(self.root / "scripts/accept_s5_1.sh"), "--help"], capture_output=True, text=True,
                               check=False)
        self.assertEqual(shown.returncode, 0)
        self.assertIn("make accept-s5.2", shown.stdout)
        (self.root / "isac/bin/python").unlink()
        missing = subprocess.run(["bash", str(self.root / "scripts/accept_s5_1.sh")], capture_output=True, text=True,
                                 check=False)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("Run 'make env' first.", missing.stderr)


if __name__ == "__main__":
    unittest.main()
