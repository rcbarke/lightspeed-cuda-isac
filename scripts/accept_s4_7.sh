#!/usr/bin/env bash
# Run every Sprint 4.7 gate (demo_guard) on this host and keep the evidence in a new run directory.
# Sprint 4.7 is the first sprint of the digital twin study and the whole of its stage T0: it
# guards the demonstration that Sprints 0 to 4.5 and 5.2 accepted, which is shown to reviewers
# while the study is built. The gate runs the two unit suites: the twin suite, which runs with
# every patch from here on, and the demonstration suite, which this sprint split off and which
# runs at the end of a stage; where the receipt of that suite shows a pass without a skip on the
# bytes of this tree, it is not run again. It then verifies the builds that Sprint 4.1 accepted,
# builds nothing, and runs the driver of the guard. The driver deploys the demonstration three
# times with scripts/run_demo.py, each time one warm-up loop and one graded loop of the
# operation continuous with the KPI stream on and the page off: once to record, once as the
# control of the unchanged tree, and once behind three seeded faults. From the first deployment
# it keeps the O3 records of one capture-only visit with the logit and the location cell that
# sense_host gives for each of their windows, and writes the record demo-baseline/v1. The
# checks static, built and deployed then have to pass on the unchanged tree, and each seeded
# fault has to be caught by the check that names it. The two faults of the tree are seeded in a
# copy: the gate writes no tracked file. Where the tree holds no baseline and the gate ends
# ACCEPTED, it puts the record into experiments/demo/baseline.json, for a person to commit and
# tag. Where the tree holds one, that one is in force and is what the gate checks. No latency
# and no detection rate is graded: the service levels are proposed, and the medians of a
# deployment are recorded beside those of the record.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/accept_s4_7.sh [--run-dir DIR] [--core-build DIR]"
    echo "Run it on the DGX Spark that passed 'make accept-s4.5', at a committed tree. It needs what a"
    echo "deployment of the demonstration needs, as './build-demo.sh --check' reports it: the adapter in"
    echo "build/ocudu-adapter-o3 ('make adapter-build-o3') and the sensing core in build/sense-core"
    echo "('make core-build') as Sprint 4.1 accepted them, the accepted Sprint 3.6 run with its engine,"
    echo "the Sprint 3.5 run and the episode set that it names, NumPy and PyTorch in isac ('make env-full'),"
    echo "pybind11 ('make core-env'), TensorRT, nvidia-cuda-mps-control and nvidia-smi on PATH."
    echo "No deployment may be live ('./stop-demo.sh'): the gate deploys three times, about five minutes"
    echo "each, and holds the host meanwhile, so that './start-demo.sh' is refused until it has ended."
    echo "The demonstration suite takes about 15 minutes and runs once on the same bytes:"
    echo "'make test-demo PYTHON=isac/bin/python' beforehand leaves a receipt in build/demo/suite.json,"
    echo "and the gate does not run the suite again where that receipt shows a pass without a skip."
    echo "Where the tree holds no experiments/demo/baseline.json and the gate ends ACCEPTED, it writes"
    echo "that file and says how to commit and tag it. Where the tree holds one, it is in force."
}
run_dir=""
core_dir=""
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --core-build)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            core_dir=$2; shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/isac/bin/python"
if [[ ! -x "$python" ]]; then
    echo "accept_s4_7: $python is missing. Run 'make env' first." >&2
    exit 2
fi
if [[ -z "$run_dir" ]]; then
    run_dir="results/runs/s47-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [[ -e "$run_dir" ]]; then
    echo "accept_s4_7: $run_dir already exists. Evidence is never overwritten." >&2
    exit 2
fi
mkdir -p -- "$run_dir" || exit 2
run_dir=$(cd -- "$run_dir" && pwd)
core_dir=${core_dir:-$PWD/build/sense-core}
baseline="experiments/demo/baseline.json"
summary="$run_dir/summary.txt"
failed=0
note() { echo "$*" | tee -a "$summary"; }
pass() { note "PASS  $*"; }
fail() { note "FAIL  $*"; failed=1; }
# detail FILE: show the end of a failed gate's output under its FAIL line, on screen and in the summary.
detail() {
    [[ -s "$1" ]] || return 0
    grep -v '^[[:space:]]*$' "$1" | tail -n 5 | cut -c 1-300 | sed 's/^/      /' | tee -a "$summary"
}
# step LABEL LOG COMMAND...: run one gate, keep its output, record the result.
step() {
    local label=$1 log=$2
    shift 2
    if "$@" > "$run_dir/$log" 2>&1; then
        pass "$label"
    else
        fail "$label (see $log)"
        detail "$run_dir/$log"
    fi
}
# tests MODE LABEL LOG COMMAND...: run a unittest command. An empty run cannot close a gate, and
# with MODE "complete" neither can a run that skipped a test.
tests() {
    local mode=$1 label=$2 log=$3 status ran verdict skipped
    shift 3
    "$@" > "$run_dir/$log" 2>&1
    status=$?
    ran=$(grep -E '^Ran [0-9]+ tests? in ' "$run_dir/$log" | tail -n 1 | awk '{print $2}')
    verdict=$(grep -E '^(OK|FAILED)' "$run_dir/$log" | tail -n 1)
    skipped=$(echo "$verdict" | sed -n 's/.*skipped=\([0-9][0-9]*\).*/\1/p')
    ran=${ran:-0}
    skipped=${skipped:-0}
    if (( status != 0 )) || [[ "$verdict" != OK* ]]; then
        fail "$label ($ran ran; see $log)"
        grep -E '^(FAIL|ERROR): ' "$run_dir/$log" | head -n 10 | cut -c 1-300 | sed 's/^/      /' | tee -a "$summary"
        return 1
    elif (( ran == 0 )); then
        fail "$label (none ran)"
        return 1
    elif [[ "$mode" == complete ]] && (( skipped > 0 )); then
        fail "$label ($ran ran, $skipped skipped: the gate needs cmake, a C++17 compiler, NumPy and PyTorch in isac," \
            "'make env-full', and pybind11, 'make core-env'; see $log)"
        return 1
    fi
    pass "$label ($ran ran, $skipped skipped)"
}
venv_bin="$PWD/isac/bin"
export VIRTUAL_ENV="$PWD/isac"
export PATH="$venv_bin:$PATH"

note "Sprint 4.7 acceptance on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [[ -e .git ]]; then
    note "commit $(git rev-parse HEAD)"
    git status --short > "$run_dir/git-status.txt" 2>&1
    if [[ -s "$run_dir/git-status.txt" ]]; then
        fail "committed tree (uncommitted changes are listed in git-status.txt). A baseline that an earlier run of this" \
            "gate left in the tree is committed before the gate runs again: it is then the one in force"
    else
        pass "committed tree"
    fi
else
    note "source export without Git metadata"
fi
"$python" -m pip freeze --all > "$run_dir/python-packages.txt" 2>&1

# The two suites. The twin suite runs with every patch of the study: it holds the unit gate of
# the guard, the gate runner, the suites and the plan. The demonstration suite is what Sprints 0
# to 4.5 and 5.2 built, with the rehearsal of the driver of this gate: it may skip nothing here.
# A pass of it on the bytes of this tree is a pass, whenever it ran: the runner keeps the hash
# of every file that the suite reads, and the suite is not run a second time on the same bytes.
tests any "twin suite: python scripts/run_tests.py --suite twin" twin-suite.log \
    env PYTHONPATH=src "$python" scripts/run_tests.py --suite twin
suite_here=0
if env PYTHONPATH=src "$python" scripts/run_tests.py --suite demo --current --complete \
        > "$run_dir/demo-suite-receipt.txt" 2>&1; then
    cp -- build/demo/suite.json "$run_dir/demo-suite-receipt.json" 2>/dev/null
    pass "demonstration suite: $(sed -n 's/^run_tests: the demonstration suite is //p' "$run_dir/demo-suite-receipt.txt")"
else
    note "NOTE  S4.7 the demonstration suite runs now, about 15 minutes:" \
        "$(sed -n 's/^run_tests: the demonstration suite is owed: //p' "$run_dir/demo-suite-receipt.txt")"
    if tests complete "demonstration suite: python scripts/run_tests.py --suite demo" demo-suite.log \
            env PYTHONPATH=src "$python" scripts/run_tests.py --suite demo; then
        suite_here=1
        cp -- build/demo/suite.json "$run_dir/demo-suite-receipt.json" 2>/dev/null
    fi
fi
# The driver on stand-in controls is a module of the demonstration suite. Where the suite passed in this
# gate without a skip, its cases are counted in the log of the suite; otherwise it runs here, directly.
rehearsed=0
if (( suite_here )); then
    rehearsed=$(grep -cE '\(unit\.test_demo_guard_driver\.DriverTests\.[a-z_0-9]+\) \.\.\. ok$' "$run_dir/demo-suite.log")
fi
if (( ${rehearsed:-0} > 0 )); then
    pass "S4.7 driver on stand-in controls: its ${rehearsed} cases ran with the demonstration suite, none skipped" \
        "(demo-suite.log)"
else
    tests complete "S4.7 driver on stand-in controls, run directly: python tests/unit/test_demo_guard_driver.py" \
        demo-guard-driver.log "$python" tests/unit/test_demo_guard_driver.py -v
fi

# The adapter and the sensing core are those Sprint 4.1 accepted: this sprint changes no native
# source. Each is verified against its receipt and the tree, and neither is built here.
adapter_ok=0
if "$python" scripts/native_adapter.py verify --o3 > "$run_dir/adapter-receipt.json" 2> "$run_dir/adapter-verify.log"; then
    adapter_ok=1
    pass "S4.7 adapter: build/ocudu-adapter-o3 verifies against its receipt and the tree as it was built; nothing was" \
        "built (adapter-receipt.json)"
else
    fail "S4.7 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it as Sprint 4.1" \
        "did: make adapter-build-o3 (see adapter-verify.log)"
    detail "$run_dir/adapter-verify.log"
fi
core_ok=0
if "$python" scripts/native_core.py verify --build-dir "$core_dir" > "$run_dir/isac-core.json" 2> "$run_dir/core-verify.log"; then
    core_ok=1
    pass "S4.7 sensing core: $core_dir verifies against its receipt and the tree as it was built; nothing was built" \
        "(isac-core.json)"
else
    fail "S4.7 sensing core: $core_dir does not verify against its receipt and the tree. Build it as Sprint 3.6 did:" \
        "make core-build (see core-verify.log)"
    detail "$run_dir/core-verify.log"
fi
mps_ok=0
if command -v nvidia-cuda-mps-control > /dev/null 2>&1 && command -v nvidia-smi > /dev/null 2>&1; then
    mps_ok=1
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-before.json" 2> "$run_dir/mps-before.log"
    if grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.7 an MPS control daemon answers on build/mps/pipe already: the deployments use it and leave it running"
    fi
else
    fail "S4.7 clients of the GPU: nvidia-cuda-mps-control or nvidia-smi is not on PATH. Both ship with the NVIDIA driver:" \
        "without them no scenario can be labeled MPS and the lock cannot read the clients of the daemon"
fi

# The record in force: the one that the tree holds, or none. A gate that finds none writes the
# candidate into its run directory and puts it into the tree only when it ends ACCEPTED.
held=0
if [[ -f "$baseline" ]]; then
    held=1
    note "NOTE  S4.7 the tree holds a baseline, $baseline, $(sha256sum "$baseline" | cut -c 1-16): it is in force, the gate" \
        "writes none and checks the tree against it"
fi

grade_ok=0
record_ok=0
out="$run_dir/demo_guard"
if (( adapter_ok && core_ok && mps_ok )); then
    note "The guard on the tree it guards, with configs/integration/demo_guard.json: three deployments of two loops, the" \
        "checks static, built and deployed on the unchanged tree, three seeded faults, and deployed once more."
    # The lines that say what is deployed are shown as they come: the rest goes to the log of the driver.
    "$python" tests/integration/demo_guard.py --config configs/integration/demo_guard.json --core-build "$core_dir" \
        --output-dir "$out" 2>&1 \
        | tee "$run_dir/demo-guard.log" | grep --line-buffered -E '^(demo_guard: python|run_demo: deployment )'
    status=${PIPESTATUS[0]}
    graded=$(grep -cE '^(PASS|FAIL)  ' "$out/grade.txt" 2>/dev/null)
    graded=${graded:-0}
    grep -E '^(PASS|FAIL|NOTE)  ' "$out/grade.txt" 2>/dev/null | tee -a "$summary"
    if grep -qE '^FAIL  ' "$out/grade.txt" 2>/dev/null; then failed=1; fi
    counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] == 8 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed" and grade["rehearsal"] is False \
    and grade["baseline"] is not None
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s, baseline version %s %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"].split(":")[0], (grade["baseline"] or {}).get("version"),
         str((grade["baseline"] or {}).get("sha256"))[:16]))
sys.exit(0 if ok else 1)' "$out/grade.json" 2> "$run_dir/grade-read.log")
    counted=$?
    if (( status == 0 && counted == 0 && graded > 0 )); then
        grade_ok=1
        pass "S4.7 integration grade: $counts (demo_guard/grade.json)"
    elif (( graded == 0 )); then
        fail "S4.7 integration driver produced no graded checks (see demo-guard.log)"
        detail "$run_dir/demo-guard.log"
    else
        fail "S4.7 integration grade: ${counts:-unreadable}, driver exit status $status (demo_guard/grade.json)"
    fi

    # The record of the card, read here with the standard library alone. The gate requires that it
    # is no rehearsal, that the three checks passed on the unchanged tree and deployed once more
    # behind the faults, and that each seeded fault was caught by the check that the card names
    # for it. The medians are recorded and decide nothing.
    record=$("$python" -c 'import json, os, sys
if not os.path.isfile(sys.argv[1] + "/demo_guard.json"):
    sys.exit("demo_guard.json was not written. The driver writes it in its last case, records, which runs only behind "
             "the control of the unchanged tree: see the first FAIL line of the driver above")
record = json.load(open(sys.argv[1] + "/demo_guard.json", encoding="utf-8"))
if record["rehearsal"] is not False or record["graded"] is not False:
    sys.exit("the record is that of a rehearsal, or it says that something was graded")
checks = record["checks"]
for name in ("static", "built", "deployed", "again"):
    if name not in checks or checks[name]["passed"] is not True or not checks[name]["lines"]:
        sys.exit("the check %s did not pass on the unchanged tree, or left no line" % name)
caught = {item["fault"]: item["caught_by"] for item in record["faults"]}
wanted = {"source": ["static", "built"], "profile": ["static"], "client": ["lock"]}
for fault, by in wanted.items():
    if caught.get(fault) != by:
        sys.exit("the seeded fault %s was caught by %s, and the card names %s" % (fault, caught.get(fault), " and ".join(by)))
base, medians = record["baseline"], record["medians_us"]
def us(value):
    return "none" if value is None else "%.1f" % value
print("demo_guard.json holds the baseline, version %d, %s, %s; the lines of static, built and deployed on the unchanged "
      "tree and of deployed once more, %d lines, all passed; the three seeded faults, each caught by the check that the "
      "card names: a changed comment of a native source by static and built, another cadence in the profile by static, a "
      "second CUDA process by lock; the reference of %d files and %d windows of %s; medians of %s in us, recorded and not "
      "graded, baseline / deployed / again: PUSCH service %s / %s / %s, cuSense boundary %s / %s / %s, first sample to "
      "decision %s / %s / %s; the tree takes the tag %s once the record is committed"
      % (base["version"], base["sha256"][:16], "written by this gate" if base["written_by_this_gate"] else
         "in force before this gate", sum(len(checks[name]["lines"]) for name in checks),
         record["reference"]["files"], record["reference"]["windows"], record["reference"]["visit"],
         medians["scenario"],
         us(medians["baseline"]["pusch_service"]), us((medians["deployed"] or {}).get("pusch_service")),
         us((medians["again"] or {}).get("pusch_service")),
         us(medians["baseline"]["cusense_boundary"]), us((medians["deployed"] or {}).get("cusense_boundary")),
         us((medians["again"] or {}).get("cusense_boundary")),
         us(medians["baseline"]["first_sample_to_decision"]), us((medians["deployed"] or {}).get("first_sample_to_decision")),
         us((medians["again"] or {}).get("first_sample_to_decision")), record["tag"]["name"]))' "$out" \
        2> "$run_dir/record-read.log")
    if [[ -n "$record" ]]; then
        record_ok=1
        pass "S4.7 record: $record"
    else
        fail "S4.7 record: demo_guard.json is missing or that of a rehearsal, a check of the unchanged tree did not pass, or" \
            "a seeded fault was not caught by the check that the card names (see record-read.log)"
        detail "$run_dir/record-read.log"
    fi

    # A third reader, with tools that are neither the guard nor the driver: sha256sum, grep, find,
    # wc and cmp, on the record in force, on the reference and on the copy that held the faults.
    in_force="$out/baseline.json"
    (( held )) && in_force="$baseline"
    if [[ -f "$in_force" && -f "$out/demo_guard.json" ]]; then
        sum=$(sha256sum "$in_force" | awk '{print $1}')
        named=$(grep -cF "\"sha256\": \"$sum\"" "$out/demo_guard.json" 2> "$run_dir/recovered.log")
        windows=$(grep -c '"input_sha256": ' "$in_force" 2>> "$run_dir/recovered.log")
        said=$(sed -n 's/^    "windows": \([0-9][0-9]*\).*/\1/p' "$out/demo_guard.json" | head -n 1)
        reference=$(sed -n 's/^      "directory": "\(.*\)",$/\1/p' "$in_force" | tail -n 1)
        files=$(find "$reference" -type f 2>> "$run_dir/recovered.log" | wc -l)
        obs=$(find "$reference" -type f -name '*.obs' 2>> "$run_dir/recovered.log" | wc -l)
        same=1
        for name in native/sense_core/host/sense_host.cpp experiments/demo/profile.json; do
            cmp -s "$name" "$out/faults/tree/$name" || same=0
        done
        if (( ${named:-0} >= 1 && ${windows:-0} > 0 && ${windows:-0} == ${said:-0} && files > 0 && obs > 0 && same )); then
            pass "S4.7 a third reader, with sha256sum, grep, find, wc and cmp: the baseline in force has the hash" \
                "${sum:0:16}, which demo_guard.json names; it holds $windows reference windows with the digest of their" \
                "input, as the record says; the reference records lie under $reference, $files files, $obs of them" \
                "records of the ring; and the two files that held a seeded fault are, in the copy, the bytes of the tree" \
                "again"
        else
            fail "S4.7 a third reader: the hash of the baseline is named ${named:-0} time(s) by demo_guard.json, it holds" \
                "${windows:-0} reference windows where the record says ${said:-none}, the reference holds $files files" \
                "under '${reference:-no directory}', or a file that held a seeded fault was not reverted in the copy" \
                "(see recovered.log)"
            detail "$run_dir/recovered.log"
        fi
    else
        fail "S4.7 a third reader: the driver left no baseline in force or no demo_guard.json"
    fi

    # No tracked file is written by this gate: the faults were seeded in a copy.
    if [[ -e .git ]]; then
        git status --short > "$run_dir/git-status-after.txt" 2>&1
        if cmp -s "$run_dir/git-status.txt" "$run_dir/git-status-after.txt"; then
            pass "S4.7 no tracked file was written: git status says after the three deployments and the seeded faults what it" \
                "said before them (git-status.txt, git-status-after.txt)"
        else
            fail "S4.7 a file of the tree changed while the gate ran (diff git-status.txt git-status-after.txt)"
        fi
    fi
else
    note "SKIP  S4.7 integration driver, record and third reader: no adapter, no core or no MPS control interface"
fi

# A deployment ends the MPS daemon that it started. One that answered before the gate is left.
if (( mps_ok )); then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-after.json" 2> "$run_dir/mps-after.log"
    if grep -q '"alive": true' "$run_dir/mps-after.json" 2>/dev/null \
            && ! grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.7 an MPS control daemon still answers on build/mps/pipe: end it with 'make mps-stop'"
    fi
fi
step "S4.7 sources at the locked revisions after the runs (sources-after.txt)" sources-after.txt \
    "$python" scripts/check_pins.py --worktrees

# The record goes into the tree only behind everything above. The unit gate of the guard then
# reads it there as the hosted workflow will: the tree against the committed baseline.
installed=0
if (( ! failed && grade_ok && record_ok && ! held )); then
    # Written with noclobber: a record is never overwritten, here as in the guard.
    if (set -o noclobber; cat -- "$out/baseline.json" > "$baseline") 2> /dev/null \
            && cmp -s "$out/baseline.json" "$baseline"; then
        installed=1
        pass "S4.7 baseline in the tree: $baseline is the record of this gate, version 1," \
            "$(sha256sum "$baseline" | cut -c 1-16), written at this tree and to be committed with its acceptance"
    else
        fail "S4.7 baseline in the tree: $baseline could not be written"
    fi
fi
if (( ! failed && grade_ok && record_ok )); then
    tests complete "S4.7 unit gate, run directly on the baseline in the tree: python tests/unit/test_demo_guard.py" \
        demo-guard-unit.log "$python" tests/unit/test_demo_guard.py -v
    step "S4.7 static, as every later gate runs it first: python scripts/demo_guard.py static (static.txt)" static.txt \
        "$python" scripts/demo_guard.py static --record "$run_dir/static.json"
    if (( failed && installed )); then
        # The record does not hold for the tree it was written at: it is no baseline.
        rm -f -- "$baseline"
        note "NOTE  S4.7 $baseline was removed again: the checks on it did not pass"
    fi
fi

note "Evidence: $run_dir"
if (( failed || ! grade_ok || ! record_ok )); then
    note "Sprint 4.7: NOT ACCEPTED on this host"
    exit 1
fi
note "Sprint 4.7: ACCEPTED on this DGX Spark. The demonstration that Sprints 0 to 4.5 and 5.2 accepted is defined by one" \
    "record, $baseline (demo-baseline/v1): the hashes of the frozen files, of every file of the three native trees, of" \
    "the demonstration suite and of the shared tools, the Makefile recipes and the schema names of the demonstration, the" \
    "launch specification of each of the eight scenarios, and from this GPU the tools, the units of the cuSense plan, the" \
    "engine, the recorded inputs, the counts that the schedule fixes and the reference records with their logits. The" \
    "unchanged tree passed the checks static, built and deployed against it, a changed comment of a native source was" \
    "caught by static and built, another cadence in the profile by static and a second CUDA process by lock, each in a" \
    "copy or on the daemon and never in the tree, and the demonstration deployed once more behind them. The unit suite" \
    "is two suites: the twin suite runs with every patch and compares the tree with this record, and the demonstration" \
    "suite, which passed on these bytes without a skip, runs at the end of a stage and when the guard says that it is" \
    "owed. What is" \
    "graded is function: the tree deploys what was accepted, and the same input gives the same logit. No latency is" \
    "graded: the medians are recorded beside those of the record."
if (( installed )); then
    note "Next, by hand: commit the record with the acceptance of this sprint, and tag its tree, the fallback for a showing:"
    note "    git add $baseline && git commit -m \"Record the baseline of the accepted demonstration (Sprint 4.7)\""
    note "    git tag -a demo-baseline-1 -m \"Baseline 1 of the accepted demonstration\""
fi
note "From here on every gate of the study runs 'python scripts/demo_guard.py static' first, 'built' after its builds and" \
    "'deployed' last. Next: stage T1, S5.1."
