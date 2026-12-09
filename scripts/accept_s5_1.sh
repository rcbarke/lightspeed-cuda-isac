#!/usr/bin/env bash
# Run every Sprint 5.1 gate (du_grants) on this host and keep the evidence in a new run directory.
# The gate runs the DU of the pinned source: its scheduler issues the grants, its processors decode
# and the observer exports, with no UE and no core attached. It checks the tree against the record
# of the demonstration first, runs the unit gates of this ticket and of the two parts that are built
# with it (the launch profile of Sprint 5.4 and the first pass of Sprint 5.6), records the state of
# the host once as it is, rebuilds the two adapters whose receipts bind the new files, builds the DU
# against the patched receiver into its own directory, and launches it on the arms of
# configs/integration/du_grants.json: alternating legal allocations with the tap off and on.
# It is a build acceptance: latency is recorded and nothing of it is graded. The staged harness, its
# tools and its results stay as they are, and the guard of the demonstration checks the builds
# after they were made and one deployment at the end.
#
# With --quick it is a check of the DU alone and never an acceptance: the static check of the
# guard, the unit gate of this ticket, the hold of the host, the build of the DU, the launches
# with their grade and account, and the release of the host. The two suites, the record of the
# host, the rebuild of the two adapters of the demonstration and the guard's checks of the builds
# and of a deployment are left to the full run. It is for the loop between a change of the DU and
# its first launch.
#
# What the full run tests is what the patch can have changed, and nothing else (2026-12-09).
#   The twin suite runs once. It holds the unit gate of this ticket, the rehearsal of its driver
#   and the unit gates of the first pass of Sprint 5.6: none of them is run a second time.
#   The demonstration suite, 25 minutes of the tests of Sprints 0 to 4.5 and 5.2, runs in this
#   gate only where a file changed that a deployment runs or that one of its tests is: a frozen
#   file, a native source of the baseline, a shared tool, a module of the suite. Where the only
#   changed files are ones this study added under native/, or a build list or README that gained
#   lines, no tool of the demonstration links or reads them: the rebuild of the two adapters and
#   the guard's comparison of their tools with the baseline, both in this gate, are the test of
#   that interaction (rules G3 and G9). The suite then stays owed in the words of the guard and
#   runs at the end of the stage, where the plan puts it: make test-demo.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/accept_s5_1.sh [--quick] [--run-dir DIR] [--config FILE] [--jobs N] [--no-demo-suite]"
    echo "Run it on a DGX Spark that passed 'make accept-s5.2' and 'make accept-s4.7': it needs the build of"
    echo "the patched receiver in build/ocudu-spark-o3, the accepted Sprint 1.1 build behind isac/bin, the hydrated"
    echo "source of the receiver in ext/ and the record of the demonstration, experiments/demo/baseline.json."
    echo "The DU is built into build/ocudu-du-o3. The first build compiles the gNB application of the pin and"
    echo "links it, which takes a few minutes. A later run compiles only what changed. --jobs sets its jobs."
    echo "The demonstration suite runs here only where a file changed that a deployment runs or that its tests are:"
    echo "25 minutes, without a GPU. --no-demo-suite leaves that to 'make test-demo', and the gate then fails while it"
    echo "is owed for such a file. Files that the study added under native/ are held by the rebuild of the two adapters"
    echo "and the guard's check of their tools, and the suite then runs at the end of the stage."
    echo "--quick checks the DU alone: the static guard, the unit gate of the ticket, the DU build and the launches."
    echo "It runs neither suite, rebuilds no adapter of the demonstration and deploys nothing, and it accepts nothing:"
    echo "its evidence goes to results/runs/s51-quick-*, and the full run is still owed. make du-check runs it."
    echo "The driver has a rehearsal on doubles: python tests/unit/test_du_grants_driver.py"
}
run_dir=""
config="configs/integration/du_grants.json"
jobs=""
demo_suite=1
quick=0
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --quick) quick=1; shift ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --config)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            config=$2; shift 2 ;;
        --jobs)
            if (( $# < 2 )) || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
            jobs=$2; shift 2 ;;
        --no-demo-suite) demo_suite=0; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/isac/bin/python"
if [[ ! -x "$python" ]]; then
    echo "accept_s5_1: $python is missing. Run 'make env' first." >&2
    exit 2
fi
if [[ ! -f "$config" ]]; then
    echo "accept_s5_1: the configuration $config does not exist." >&2
    exit 2
fi
if [[ -z "$run_dir" ]]; then
    if (( quick )); then
        run_dir="results/runs/s51-quick-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
    else
        run_dir="results/runs/s51-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
    fi
fi
if [[ -e "$run_dir" ]]; then
    echo "accept_s5_1: $run_dir already exists. Evidence is never overwritten." >&2
    exit 2
fi
mkdir -p -- "$run_dir" || exit 2
run_dir=$(cd -- "$run_dir" && pwd)
run_id=$(basename -- "$run_dir")
summary="$run_dir/summary.txt"
failed=0
held=0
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
    elif (( ran == 0 )); then
        fail "$label (none ran)"
    elif [[ "$mode" == complete ]] && (( skipped > 0 )); then
        fail "$label ($ran ran, $skipped skipped: the native unit cases need cmake, ctest, a C++17 compiler and the" \
            "hydrated source of the receiver; see $log)"
    else
        pass "$label ($ran ran, $skipped skipped)"
    fi
}
# guard CHECK LOG ARGUMENTS...: one check of the guard of the demonstration. Its lines are copied here.
guard() {
    local check=$1 log=$2 status
    shift 2
    "$python" scripts/demo_guard.py "$check" "$@" > "$run_dir/$log" 2>&1
    status=$?
    grep -E '^(PASS|FAIL|NOTE)  ' "$run_dir/$log" | tee -a "$summary"
    if (( status != 0 )) || grep -qE '^FAIL  ' "$run_dir/$log"; then
        failed=1
        if ! grep -qE '^FAIL  ' "$run_dir/$log"; then
            fail "S5.1 guard of the demonstration: $check ended with status $status (see $log)"
            detail "$run_dir/$log"
        fi
        return 1
    fi
    return 0
}
release() {
    if (( held )); then
        "$python" scripts/demo_guard.py lock --release --pid $$ >> "$run_dir/lock.log" 2>&1
        held=0
    fi
}
trap release EXIT
# The native tools must be found the way an activated shell finds them.
venv_bin="$PWD/isac/bin"
export VIRTUAL_ENV="$PWD/isac"
export PATH="$venv_bin:$PATH"

if (( quick )); then
    note "Sprint 5.1 quick check of the DU on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    note "NOTE  This is no acceptance: neither suite runs, no adapter of the demonstration is rebuilt and nothing is" \
        "deployed. The full run is: make accept-s5.1"
else
    note "Sprint 5.1 acceptance on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi
if [[ -e .git ]]; then
    note "commit $(git rev-parse HEAD)"
    git status --short > "$run_dir/git-status.txt" 2>&1
    if [[ ! -s "$run_dir/git-status.txt" ]]; then
        pass "committed tree"
    elif (( quick )); then
        note "NOTE  the tree holds uncommitted changes (git-status.txt): a quick check runs on them, an acceptance does not"
    else
        fail "committed tree (uncommitted changes are listed in git-status.txt)"
    fi
else
    note "source export without Git metadata"
fi
"$python" -m pip freeze --all > "$run_dir/python-packages.txt" 2>&1

# The guard first: the tree against the record of the demonstration. A new native file is added and
# a build list that only gained lines is wired, and both pass with the rebuild this gate makes.
guard static static.txt --record "$run_dir/static.json"

# The demonstration suite. The static check above said which watched files have other bytes than
# at the last pass of the suite on this host. Those are sorted here: a file that the study added
# under native/, or a build list or README of a native tree that only gained lines (the static
# check failed above if it did anything else), is run by no deployment and read by no test of
# the suite, and the rebuild of the two adapters with the guard's check of their tools holds it.
# Every other changed file owes the suite before this patch is accepted. It needs no GPU and
# holds nothing of the host, so it runs before anything is built.
if (( quick )); then
    note "SKIP  S5.1 demonstration suite and twin suite: not run by a quick check"
else
    owed=$("$python" -c 'import json, sys
try:
    static = json.load(open(sys.argv[1], encoding="utf-8"))
    record = json.load(open(sys.argv[2], encoding="utf-8"))
    found = next(item for item in static["findings"] if item["name"] == "demonstration suite")
    held, wirable = set(record["native"]["files"]), set(record["native"]["wirable"])
except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
    print("the record of the static check names no state of the demonstration suite (%s: %s)"
          % (type(error).__name__, error))
    sys.exit(2)
changed = list(found.get("changed") or [])
if not found.get("owed"):
    print("not owed: this host holds a pass of it on the bytes this tree holds of the files that a deployment runs")
    sys.exit(0)
ours = [path for path in changed if path.startswith("native/") and (path not in held or path in wirable)]
other = [path for path in changed if path not in ours]
def some(paths, limit=4):
    return ", ".join(paths[:limit]) + (" and %d more" % (len(paths) - limit) if len(paths) > limit else "")
if other or not changed:
    print("owed: " + (some(other) + (" has" if len(other) == 1 else " have") + " other bytes than at its last pass on "
                      "this host, and a deployment runs them or the suite tests them" if other else
                      "this host holds no pass of it"))
    sys.exit(1)
print("not run by this gate: %d file(s) changed since its last pass on this host, each one added by the study under "
      "native/ or a build list or README that gained lines (%s). No deployment runs them and no test of the suite reads "
      "them: the rebuild of the two adapters and the guard'"'"'s check of their tools, below, hold them (rules G3 and "
      "G9). The suite stays owed in the words of the guard and runs at the end of the stage: make test-demo"
      % (len(ours), some(ours)))
sys.exit(3)' "$run_dir/static.json" experiments/demo/baseline.json 2> "$run_dir/demo-suite-state.log")
    owed_status=$?
    echo "$owed" >> "$run_dir/demo-suite-state.log"
    if (( owed_status == 0 )); then
        pass "S5.1 demonstration suite: $owed"
    elif (( owed_status == 3 )); then
        note "NOTE  S5.1 demonstration suite: $owed"
    elif (( owed_status == 1 && demo_suite )); then
        note "The demonstration suite is $owed. Running it: about 25 minutes, without a GPU."
        tests complete "S5.1 demonstration suite, owed and run here: make test-demo" demo-suite.log \
            env PYTHONPATH=src "$python" scripts/run_tests.py --suite demo
    elif (( owed_status == 1 )); then
        fail "S5.1 demonstration suite: $owed. Run it: make test-demo"
    else
        fail "S5.1 demonstration suite: ${owed:-its state could not be read} (see demo-suite-state.log)"
    fi
fi

# The twin suite, once. It holds the unit commands of the cards: the unit gate of this ticket
# (tests/unit/test_du_grants.py), the rehearsal of its driver on doubles
# (tests/unit/test_du_grants_driver.py) and the unit gates of the first pass of Sprint 5.6
# (tests/unit/test_host_state.py, tests/unit/test_tuning_ledger.py). The unit gate of this ticket
# builds the cores on their own and compiles the scheduler's side against the pinned source
# without the headers of the PHY, so no test of the suite may be skipped here. A quick check runs
# that one module alone: it also runs the receiver's side against the class of the pinned source
# that takes the results of an upper PHY, and fails before a DU is built or launched.
if (( quick )); then
    tests complete "S5.1 unit gate, run directly: python tests/unit/test_du_grants.py" du-grants-unit.log \
        "$python" tests/unit/test_du_grants.py -v
else
    tests complete "twin suite, which holds the unit gate of S5.1, the rehearsal of its driver and the unit gates of S5.6: make test" \
        twin-suite.log env PYTHONPATH=src "$python" scripts/run_tests.py --suite twin
fi

# The state of the host, once, as it is. Nothing is tuned here, and the quiet-host check is asked
# of an evidence run: a build acceptance writes its answer down and goes on.
if (( quick )); then
    :
elif "$python" scripts/host_state.py record --output "$run_dir/host_state.json" > "$run_dir/host-state.log" 2>&1; then
    pass "S5.6 host state: $(sed -n 1p "$run_dir/host-state.log") (host_state.json)"
    "$python" scripts/host_state.py check "$run_dir/host_state.json" > "$run_dir/quiet-host.log" 2>&1
    sed 's/^host_state: /NOTE  S5.6 quiet-host check, recorded and not graded: /' "$run_dir/quiet-host.log" | tee -a "$summary"
else
    fail "S5.6 host state: the record could not be written (see host-state.log)"
    detail "$run_dir/host-state.log"
fi
if (( quick )); then
    :
elif "$python" scripts/tuning_ledger.py check > "$run_dir/tuning-ledger.log" 2>&1; then
    pass "S5.6 $(sed -n 's/^tuning_ledger: //p' "$run_dir/tuning-ledger.log")"
else
    fail "S5.6 tuning ledger: experiments/conference/tuning_ledger.jsonl does not verify (see tuning-ledger.log)"
    detail "$run_dir/tuning-ledger.log"
fi

# The host is taken for this run, as rule G5 asks of every launcher of the study.
if "$python" scripts/demo_guard.py lock --hold "$run_id" --pid $$ > "$run_dir/lock.log" 2>&1; then
    held=1
    pass "S5.1 host: free, and held by $run_id while it builds and launches (lock.log)"
else
    grep -E '^(PASS|FAIL|NOTE)  ' "$run_dir/lock.log" | tee -a "$summary"
    fail "S5.1 host: not free: a deployment of the demonstration, an MPS client or another run of the study holds it"
fi

grade_ok=0
du_ok=0
build_args=()
if [[ -n "$jobs" ]]; then build_args=(--jobs "$jobs"); fi
if (( held )); then
    # The receipts of the two adapters bind every file of the adapter tree, which gained the two
    # directories of this ticket. Both are rebuilt. No tool of theirs links the new code, and the
    # guard compares the tools of the demonstration with the record below. A quick check leaves
    # both as they are: the DU has a build directory and a receipt of its own.
    if (( quick )); then
        note "SKIP  S5.1 control adapter, O3 adapter and the guard's check of the builds: not run by a quick check." \
            "Their receipts bind the adapter tree: the full run rebuilds both"
    elif "$python" scripts/native_adapter.py build --run-dir "$run_dir/adapter-build" ${build_args[@]+"${build_args[@]}"} \
            > "$run_dir/adapter-build.log" 2>&1 \
            && "$python" scripts/native_adapter.py verify > "$run_dir/adapter-receipt.json" 2> "$run_dir/adapter-verify.log"; then
        cases=$(grep -cE '(grant_core|du_session|ingress_core)_[a-z0-9_]+ \.+ +Passed' "$run_dir/adapter-build/adapter-test.log")
        pass "S5.1 control adapter: rebuilt against the Sprint 1.1 build and verified; ${cases:-0} cases of the new cores" \
            "passed in it (adapter-receipt.json)"
    else
        fail "S5.1 control adapter: build or verification failed (see adapter-build.log, adapter-verify.log)"
        detail "$run_dir/adapter-build.log"
        detail "$run_dir/adapter-verify.log"
    fi
    if (( quick )); then
        :
    elif "$python" scripts/native_adapter.py build --o3 --run-dir "$run_dir/o3-adapter-build" \
            ${build_args[@]+"${build_args[@]}"} > "$run_dir/o3-adapter-build.log" 2>&1 \
            && "$python" scripts/native_adapter.py verify --o3 > "$run_dir/o3-adapter-receipt.json" \
                2> "$run_dir/o3-adapter-verify.log"; then
        pass "S5.1 O3 adapter: rebuilt against the patched receiver and verified: make adapter-build-o3" \
            "(o3-adapter-receipt.json)"
    else
        fail "S5.1 O3 adapter: build or verification failed (see o3-adapter-build.log, o3-adapter-verify.log)"
        detail "$run_dir/o3-adapter-build.log"
        detail "$run_dir/o3-adapter-verify.log"
    fi

    # The DU: the gNB of the pinned source with the grant binding and the grid ingress, linked
    # against the patched receiver into its own directory. Its output is shown while it runs.
    note "Building the DU. The first build compiles the gNB application of the pin and links it."
    "$python" scripts/native_du.py build --run-dir "$run_dir/du-build" ${build_args[@]+"${build_args[@]}"} 2>&1 \
        | tee "$run_dir/du-build.log"
    built=${PIPESTATUS[0]}
    if (( built == 0 )) && "$python" scripts/native_du.py verify > "$run_dir/du-receipt.json" 2> "$run_dir/du-verify.log"; then
        facts=$("$python" -c 'import json, sys
receipt = json.load(open(sys.argv[1], encoding="utf-8"))
side, names = receipt["scheduler_side"], receipt["executables"]
if not side["compiled_without_phy_headers"] or not receipt["o3_route"]["compiled"] or not receipt["patch"]:
    sys.exit("the scheduler side was not compiled without the headers of the PHY, or the DU has no route")
fix = receipt.get("scheduler_correction") or {}
if not fix.get("linked"):
    sys.exit("the DU does not hold the scheduler with the correction of the attach order")
print("du_gnb %s, the split %s with the ingress %s at %s, version %s, %d upstream symbols of the scheduler side in %d "
      "files, compiled without a header of a PHY, the scheduler with the correction of the attach order linked in "
      "place of the member %s, %d adapter tests, %d compiler warnings"
      % (names["du_gnb"]["sha256"][:12], receipt["split"], receipt["ingress"]["adapter"], receipt["ingress"]["seam"],
         receipt["application"]["version"], len(side["upstream_symbols"]),
         len({item["file"] for item in side["upstream_symbols"]}), fix["member"], receipt["tests_run"],
         receipt["compiler_warnings"]))' \
            "$run_dir/du-receipt.json" 2>> "$run_dir/du-verify.log")
        if [[ -n "$facts" ]]; then
            du_ok=1
            pass "S5.1 DU build: build/ocudu-du-o3 built against the patched receiver and verified: $facts (du-receipt.json)"
        else
            fail "S5.1 DU build: the receipt is unusable (see du-verify.log)"
            detail "$run_dir/du-verify.log"
        fi
    else
        fail "S5.1 DU build: build or verification failed (see du-build.log, du-verify.log)"
        detail "$run_dir/du-build.log"
        detail "$run_dir/du-verify.log"
    fi

    # The guard after the builds: the tools of the demonstration have the bytes of the record.
    if (( ! quick )); then
        guard built built.txt --record "$run_dir/built.json"
    fi

    if (( du_ok )); then
        # Integration driver. It grades its own evidence, and its lines are copied here.
        note "Launching the DU on the arms of $config."
        "$python" tests/integration/du_grants.py --config "$config" --output-dir "$run_dir/du_grants" \
            > "$run_dir/du-grants.log" 2>&1
        status=$?
        grade="$run_dir/du_grants/grade.txt"
        graded=$(grep -cE '^(PASS|FAIL)  ' "$grade" 2>/dev/null)
        graded=${graded:-0}
        grep -E '^(PASS|FAIL|NOTE)  ' "$grade" 2>/dev/null | tee -a "$summary"
        if grep -qE '^FAIL  ' "$grade" 2>/dev/null; then failed=1; fi
        counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] >= 1 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed"
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"]))
sys.exit(0 if ok else 1)' "$run_dir/du_grants/grade.json" 2> "$run_dir/grade-read.log")
        counted=$?
        if (( status == 0 && counted == 0 && graded > 0 )); then
            grade_ok=1
            pass "S5.1 integration grade: $counts (du_grants/grade.json)"
        elif (( graded == 0 )); then
            fail "S5.1 integration driver produced no graded checks (see du-grants.log)"
            detail "$run_dir/du-grants.log"
        else
            fail "S5.1 integration grade: ${counts:-unreadable}, driver exit status $status (du_grants/grade.json)"
        fi

        # The account, as the acceptance names it, from the two files of every arm and with tools
        # that are not the driver's: line counts by wc, keys by sort, and the first kept decode of
        # the first arm against the transport block of its member by sha256sum.
        accounted=1
        words=""
        for arm in "$run_dir"/du_grants/arms/*/; do
            arm=${arm%/}
            grants=$(wc -l < "$arm/du/grants.jsonl" 2>/dev/null)
            radio=$(wc -l < "$arm/du/radio.jsonl" 2>/dev/null)
            keys=$(sed -n 's/.*"key": "\([^"]*\)".*/\1/p' "$arm/du/grants.jsonl" 2>/dev/null | sort -u | wc -l)
            joined=$(sed -n 's/.*"key": "\([^"]*\)".*/\1/p' "$arm/du/radio.jsonl" 2>/dev/null | sort -u | wc -l)
            words="$words $(basename -- "$arm") ${grants:-0}/${radio:-0}/${keys:-0};"
            if [[ -z "$grants" || "$grants" == 0 || "$grants" != "$radio" || "$grants" != "$keys" || "$keys" != "$joined" ]]; then
                accounted=0
            fi
        done
        if (( accounted )) && [[ -n "$words" ]]; then
            pass "S5.1 account: lines of grants.jsonl, lines of radio.jsonl and different keys per arm:$words every" \
                "offered grant is in both files exactly once, and no key joins two grants"
        else
            fail "S5.1 account: lines of grants.jsonl, lines of radio.jsonl and different keys per arm:${words:- none}"
        fi
        first=$(ls -d "$run_dir"/du_grants/arms/*/ 2>/dev/null | head -n 1)
        wanted=$("$python" -c 'import json, sys
arm, members = sys.argv[1], {item["member_id"]: item for item in json.load(open(sys.argv[2], encoding="utf-8"))["members"]}
grants = [json.loads(line) for line in open(arm + "du/grants.jsonl", encoding="ascii")]
radio = [json.loads(line) for line in open(arm + "du/radio.jsonl", encoding="ascii")]
line = next(item for item in radio if item["kept"] == 0)
member = members[grants[line["sequence"]]["member_id"]]
print(member["tb_sha256"])
print("grant %s of the member %s, blocks %d to %d of slot %d, %d bytes"
      % (line["key"], member["member_id"], member["prb_start"], member["prb_start"] + member["prb_count"] - 1,
         member["slot"], member["tbs_bytes"]))' "$first" "$run_dir/du_grants/grant_set.json" 2> "$run_dir/recovered.log")
        found=$(sha256sum "${first}du/decoded/0000.bin" 2>> "$run_dir/recovered.log" | cut -d ' ' -f 1)
        if [[ -n "$found" && "$found" == "$(echo "$wanted" | sed -n 1p)" ]]; then
            pass "S5.1 a second reader recovers a decode: $(echo "$wanted" | sed -n 2p); SHA-256 of decoded/0000.bin" \
                "${found:0:16} by sha256sum, the digest of the original transport block (grant_set.json)"
        else
            fail "S5.1 a second reader recovers a decode: decoded/0000.bin of the first arm has the digest" \
                "${found:-unreadable}, and its member names $(echo "$wanted" | sed -n 1p) (see recovered.log)"
        fi
    else
        note "SKIP  S5.1 integration driver, account and record recovery: no DU build"
    fi
else
    note "SKIP  S5.1 builds, integration driver, account and record recovery: the host is not free"
fi

# The host is given back, and the guard deploys the demonstration once: it is what it was.
release
if (( quick )); then
    note "SKIP  S5.1 the guard's deployment of the demonstration: not run by a quick check"
else
    guard deployed deployed.txt --run-dir "$run_dir/guard-deployed" --record "$run_dir/deployed.json"
fi

# The upstream sources stay at the locked commits with no edited file.
step "S5.1 sources at the locked revisions after the runs (sources-after.txt)" sources-after.txt \
    "$python" scripts/check_pins.py --worktrees

note "Evidence: $run_dir"
if (( quick )); then
    if (( failed || ! grade_ok )); then
        note "Sprint 5.1 quick check: FAILED. Where a launch failed, the end of its logs is in the NOTE lines above and" \
            "in du_grants/launch-<arm>.txt"
        exit 1
    fi
    note "Sprint 5.1 quick check: the DU was built, launched on every arm and graded without a failure. NOT AN" \
        "ACCEPTANCE: the suites, the adapters of the demonstration and its guard were left out. Run: make accept-s5.1"
    exit 0
fi
if (( failed || ! grade_ok )); then
    note "Sprint 5.1: NOT ACCEPTED on this host"
    exit 1
fi
note "Sprint 5.1: BUILD ACCEPTED on this DGX Spark. The DU of the pinned source scheduled PUSCH with no UE and no core" \
    "attached, every offered grant is in grants.jsonl and radio.jsonl exactly once under a key that no other grant has," \
    "through the wrap of the frame number, the known payloads decoded to their original bytes with the tap off and on," \
    "the CRC failure fixture failed apart from them, and the receiver's own estimate of the live allocations is the" \
    "matched estimator's within the declared tolerances. Latency was recorded and not graded. Next: S5.3 sustained" \
    "operation on this DU."
