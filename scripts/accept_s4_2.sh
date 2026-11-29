#!/usr/bin/env bash
# Run every Sprint 4.2 gate (demo_scorecard) on this host and keep the evidence in a new run directory.
# The gate is offline. It reduces the run that Sprint 4.1 accepted on this DGX Spark to the
# scorecard of the demonstration: releases, completions, decisions and evaluator-only truth,
# joined by opportunity. It runs the unit suite, the unit gate of the card and the driver on a
# stand-in control, then the integration driver on the accepted run, which reads every launch
# with the readers of the sprints that wrote it, reduces it with
# src/ocudu_cuda_isac/evaluation/demo.py, counts it a second time from its raw files with
# evaluation/recount.py in an interpreter of its own, and writes demo_scorecard.json. A third
# reader of this script counts one launch with grep and wc. Latencies, detection counts and
# position errors are recorded and not graded: the deadlines and the allowance are proposed until
# Sprint 4.6 calibrates them, and no held-out episode is read. The gate starts no receiver, no
# sensor, no MPS daemon and no CUDA work, builds nothing of OCUDU, and never edits the sources or
# an earlier run: the control is compared with itself, file by file, before and after.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/accept_s4_2.sh [--run-dir DIR] [--s41-run DIR]"
    echo "Run it on the DGX Spark that passed 'make accept-s4.1': it needs the accepted Sprint 4.1 run (default:"
    echo "the newest) with the Sprint 3.5 run and the episode set that run names where they were, and NumPy and"
    echo "PyTorch in isac ('make env-full') for the readers. The driver test builds the host twin of the sensing"
    echo "core: cmake, a C++17 compiler and pybind11 ('make core-env'). No GPU work is started."
}
run_dir=""
s41_arg=""
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --s41-run)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            s41_arg=$2; shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/isac/bin/python"
if [[ ! -x "$python" ]]; then
    echo "accept_s4_2: $python is missing. Run 'make env' first." >&2
    exit 2
fi
if [[ -z "$run_dir" ]]; then
    run_dir="results/runs/s42-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [[ -e "$run_dir" ]]; then
    echo "accept_s4_2: $run_dir already exists. Evidence is never overwritten." >&2
    exit 2
fi
mkdir -p -- "$run_dir" || exit 2
run_dir=$(cd -- "$run_dir" && pwd)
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
    elif (( ran == 0 )); then
        fail "$label (none ran)"
    elif [[ "$mode" == complete ]] && (( skipped > 0 )); then
        fail "$label ($ran ran, $skipped skipped: the gate needs cmake, a C++17 compiler, NumPy and PyTorch in isac," \
            "'make env-full', and pybind11, 'make core-env'; see $log)"
    else
        pass "$label ($ran ran, $skipped skipped)"
    fi
}
# accepted RUN SPRINT: true when RUN holds the verdict of that sprint on this DGX Spark, without a failed line.
accepted() {
    grep -qE "^Sprint $2: ACCEPTED on this DGX Spark" "$1/summary.txt" 2>/dev/null && ! grep -qE '^FAIL  ' "$1/summary.txt"
}
# listing DIR: every file under DIR with its size and its modification time, sorted. What a later
# listing has to equal when nothing was added, removed, resized or written again.
listing() {
    (cd -- "$1" && find . -type f -printf '%p %s %T@\n' | LC_ALL=C sort)
}
venv_bin="$PWD/isac/bin"
export VIRTUAL_ENV="$PWD/isac"
export PATH="$venv_bin:$PATH"

note "Sprint 4.2 acceptance on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [[ -e .git ]]; then
    note "commit $(git rev-parse HEAD)"
    git status --short > "$run_dir/git-status.txt" 2>&1
    if [[ -s "$run_dir/git-status.txt" ]]; then
        fail "committed tree (uncommitted changes are listed in git-status.txt)"
    else
        pass "committed tree"
    fi
else
    note "source export without Git metadata"
fi
"$python" -m pip freeze --all > "$run_dir/python-packages.txt" 2>&1

# The portable suite, then the card's unit command exactly as the plan names it, then the driver
# on a stand-in control. The unit gate needs the standard library only. The driver test reduces a
# rehearsed Sprint 4.1 run with the real readers and both reductions: neither may skip a test.
tests any "unit tests" unit-tests.log env PYTHONPATH=src "$python" -m unittest discover -s tests -v
tests complete "S4.2 unit gate, run directly: python tests/unit/test_demo_scorecard.py" demo-scorecard-unit.log \
    "$python" tests/unit/test_demo_scorecard.py -v
tests complete "S4.2 driver on a stand-in control, run directly: python tests/unit/test_demo_scorecard_driver.py" \
    demo-scorecard-driver.log "$python" tests/unit/test_demo_scorecard_driver.py -v

# The control is the run that Sprint 4.1 accepted on this DGX Spark: the newest one, or the one
# named. It holds every launch of the four arms, the two fault arms and the record mps_pacing.json.
s41_run=""
if [[ -n "$s41_arg" ]]; then
    candidates=("$s41_arg")
else
    candidates=(results/runs/s41-*/)
fi
for candidate in "${candidates[@]}"; do
    candidate=${candidate%/}
    if accepted "$candidate" '4\.1' && [[ -f "$candidate/mps_pacing/grade.json" \
            && -f "$candidate/mps_pacing/mps_pacing.json" && -d "$candidate/mps_pacing/arms" ]]; then
        s41_run=$candidate
    fi
done
if [[ -n "$s41_run" ]]; then
    s41_run=$(cd -- "$s41_run" && pwd)
    control="$s41_run/mps_pacing"
    listing "$control" > "$run_dir/control-before.txt"
    pass "S4.2 control: the Sprint 4.1 run $(basename -- "$s41_run") is ACCEPTED on this DGX Spark and holds its record" \
        "and its launches (mps_pacing/mps_pacing.json, $(wc -l < "$run_dir/control-before.txt") files under mps_pacing)"
else
    fail "S4.2 control: no Sprint 4.1 verdict ACCEPTED on this DGX Spark with its record in ${s41_arg:-results/runs/s41-*}"
    note "      Run 'make accept-s4.1' on this host first, or name its run with --s41-run."
fi

grade_ok=0
if [[ -n "$s41_run" ]]; then
    note "The scorecard of the demonstration, reduced offline from $(basename -- "$s41_run"), with" \
        "configs/integration/demo_scorecard.json."
    "$python" tests/integration/demo_scorecard.py --config configs/integration/demo_scorecard.json --s41-run "$s41_run" \
        --output-dir "$run_dir/demo_scorecard" > "$run_dir/demo-scorecard.log" 2>&1
    status=$?
    out="$run_dir/demo_scorecard"
    graded=$(grep -cE '^(PASS|FAIL)  ' "$out/grade.txt" 2>/dev/null)
    graded=${graded:-0}
    grep -E '^(PASS|FAIL|NOTE)  ' "$out/grade.txt" 2>/dev/null | tee -a "$summary"
    if grep -qE '^FAIL  ' "$out/grade.txt" 2>/dev/null; then failed=1; fi
    counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] >= 1 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed" and grade["rehearsal"] is False
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s, service levels %s, clock map %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"].split(":")[0], grade["levels_status"], grade["clock_map"]))
sys.exit(0 if ok else 1)' "$out/grade.json" 2> "$run_dir/grade-read.log")
    counted=$?
    if (( status == 0 && counted == 0 && graded > 0 )); then
        grade_ok=1
        pass "S4.2 integration grade: $counts (demo_scorecard/grade.json)"
    elif (( graded == 0 )); then
        fail "S4.2 integration driver produced no graded checks (see demo-scorecard.log)"
        detail "$run_dir/demo-scorecard.log"
    else
        fail "S4.2 integration grade: ${counts:-unreadable}, driver exit status $status (demo_scorecard/grade.json)"
    fi

    # The record of the card, read here with the standard library alone. The gate requires that it
    # exists, that nothing of it is graded, that it holds the four arms, that every opportunity
    # reconciles in every launch, that no block passed its CRC with other bytes and that the second
    # reduction agrees. What the figures are is recorded and decides nothing.
    record=$("$python" -c 'import json, os, sys
if not os.path.isfile(sys.argv[1] + "/demo_scorecard.json"):
    sys.exit("demo_scorecard.json was not written. The driver writes it in its last case, records, and that case "
             "runs only when the control holds and every launch was reduced: see the first FAIL line of the driver above")
record = json.load(open(sys.argv[1] + "/demo_scorecard.json", encoding="utf-8"))
if record["graded"] is not False or record["rehearsal"] is not False or record["load"]["scripted"] is not True:
    sys.exit("the record is graded, is that of a rehearsal, or names no scripted load")
levels, arms = record["levels"], record["arms"]
if levels["status"] not in ("proposed", "calibrated") or record["clock"]["map"] != levels["clock_map"]:
    sys.exit("the service levels of the record carry no status, or its clock map is not the one of its levels")
for name in ("dsp_only", "capture_only", "ai_only", "concurrent"):
    if name not in arms or arms[name]["graded"] is not False:
        sys.exit("the record lacks the arm %s, or grades it" % name)
cards = list(arms.values()) + list(record["launches"].values())
broken = [card["runs"][0] for card in cards if card["reconciliation"]["problems"]]
if broken:
    sys.exit("an opportunity does not reconcile once in %s" % ", ".join(broken[:3]))
wrong = sum(backend["correctness_failures"] + backend["inconsistent_records"] for card in cards if card["radio"]
            for backend in card["radio"]["backends"].values())
if wrong:
    sys.exit("%d transport block(s) passed their CRC with other bytes, or a radio record contradicts the bytes" % wrong)
again = record["independent"]
if again["differences"] or again["failed"] or again["names"] < 1 or again["launches"] != len(record["launches"]):
    sys.exit("the second reduction disagrees with the scorecard, or did not count every launch")
if arms["ai_only"]["acquisition"] != "standalone_replay" or arms["ai_only"]["radio"] is not None \
        or arms["concurrent"]["acquisition"] != "live":
    sys.exit("the standalone replay is not kept apart from the concurrent acquisition")
both = arms["concurrent"]
jobs, block = both["radio"]["jobs"], both["radio"]["backends"]["cuda"]
sensing = both["sensing"]["cusense_like"]
states, sides, whole = sensing["windows"]["states"], sensing["presence"]["windows"], sensing["latency"]["first_sample_to_decision"]


def said(found):
    return "undefined" if found["value"] is None else "%d of %d" % (found["numerator"], found["denominator"])


def us(value):
    return "none" if value is None else "%.1f" % value


cold = record["cold_start"]
apart = "no receiver arm" if cold is None else (
    "the cold start apart, labeled %s, from %d runs: %d decodes of a lead-in and %d releases that are the first use of "
    "their receiver" % (cold["label"], cold["runs"], cold["decodes"], cold["first_use_in_schedule"]))
print("demo_scorecard.json holds %d arms and %d launches under %s service levels, clock map %s; concurrent arm of %d "
      "runs: %s jobs within their release plus %d us, %d of %d blocks decoded to their original bytes with %d bytes "
      "checked, goodput %.0f bit/s over %.3f s of offered schedule; %d declared windows: %d timely, %d late, %d dropped, "
      "%d invalid, %d missing; timely presence %s, false alerts %s; first contributing sample to decision, median / "
      "95th / 99th percentile in us: %s / %s / %s over %d windows against %.0f us; %s; the second reduction agrees on "
      "%d integer counts of %d launches; \"graded\": false"
      % (len(arms), len(record["launches"]), levels["status"], levels["clock_map"], both["pooled"],
         said(jobs["within_allowance"]), both["radio"]["allowance_us"], block["outcomes"]["decoded"], block["scheduled"],
         block["bytes_checked"], block["goodput"]["goodput_bit_s"] or 0.0, both["radio"]["time_base"]["seconds"],
         sensing["windows"]["eligible"], states["timely"], states["late"], states["dropped"], states["invalid"],
         states["missing"], said(sides["target_present"]["timely_presence"]), said(sides["target_absent"]["false_alert"]),
         us(whole["p50_us"]), us(whole["p95_us"]), us(whole["p99_us"]), whole["count"], sensing["deadline"]["us"], apart,
         again["names"], again["launches"]))' "$out" 2> "$run_dir/records-read.log")
    if [[ -n "$record" ]]; then
        pass "S4.2 record, written and not graded: $record"
    else
        fail "S4.2 record: demo_scorecard.json is missing, graded, that of a rehearsal, lacks an arm, holds an" \
            "opportunity that does not reconcile or a block with other bytes, or the second reduction disagrees" \
            "(see records-read.log)"
        detail "$run_dir/records-read.log"
    fi

    # A third reader, with tools that are neither reduction: grep and wc on the raw files of one
    # concurrent launch of the control, against the flat counts of that launch in the record.
    arm=$(ls -d "$control"/arms/r0-concurrent 2>/dev/null | head -n 1)
    if [[ -n "$arm" && -f "$out/demo_scorecard.json" ]]; then
        releases=$(grep -cE '"schema": ?"pace-release/v1"' "$arm/native/pacing/releases.jsonl" 2> "$run_dir/recovered.log")
        skipped=$(grep -cE '"outcome": ?"skipped"' "$arm/native/pacing/releases.jsonl" 2>> "$run_dir/recovered.log")
        decoded=$(grep -cE '"outcome": ?"decoded"' "$arm/native/radio/radio.jsonl" 2>> "$run_dir/recovered.log")
        ahead=$(grep -cE '"schema": ?"pace-lead-in/v1"' "$arm/native/pacing/lead_in.jsonl" 2>/dev/null)
        lines=$(grep -c '' "$arm/sensor/decisions.jsonl" 2>> "$run_dir/recovered.log")
        scored=$(grep -cE '"status": ?"ok"' "$arm/sensor/decisions.jsonl" 2>> "$run_dir/recovered.log")
        # The decoded blocks are the files that the radio records name, whatever else lies beside them.
        bytes=$(cd "$arm/native/radio" 2>> "$run_dir/recovered.log" && grep -oE '"decoded_file": ?"[^"]+"' radio.jsonl \
            | sed -E 's/.*"([^"]+)"$/\1/' | xargs -r cat 2>> "$run_dir/recovered.log" | wc -c)
        shown=$("$python" -c 'import json, sys
counts = json.load(open(sys.argv[1], encoding="utf-8"))["launches"]["r0-concurrent"]["counts"]
names = ("radio.releases.offered", "radio.releases.skipped", "radio.tb.cuda.decoded", "radio.lead_in.decodes",
         "sensing.cusense_like.lines", "sensing.cusense_like.windows.scored", "radio.tb.cuda.bytes_matched")
found = dict(zip(names, (int(value or 0) for value in sys.argv[2:])))
wrong = ["%s: %d by grep and wc against %d in the record" % (name, found[name], counts[name]) for name in names
         if found[name] != counts[name]]
if wrong:
    sys.exit("; ".join(wrong))
print("%d releases in pacing/releases.jsonl, %d of them skipped, %d decoded radio records, %d decodes of a lead-in in a "
      "file of their own, %d decision lines of which %d are scored, and %d bytes in the decoded blocks"
      % tuple(found[name] for name in names))' "$out/demo_scorecard.json" "${releases:-0}" "${skipped:-0}" \
            "${decoded:-0}" "${ahead:-0}" "${lines:-0}" "${scored:-0}" "${bytes:-0}" 2>> "$run_dir/recovered.log")
        if [[ -n "$shown" ]] && (( ${releases:-0} > 0 )); then
            pass "S4.2 a third reader counts one concurrent launch with grep and wc and finds the counts of the record:" \
                "$shown (r0-concurrent)"
        else
            fail "S4.2 a third reader: the counts of grep and wc on r0-concurrent are not those of the record (see" \
                "recovered.log)"
            detail "$run_dir/recovered.log"
        fi
    else
        fail "S4.2 a third reader: the control holds no launch r0-concurrent, or no record was written"
    fi

    # The control is evidence of another sprint: this gate reads it and writes nothing into it.
    listing "$control" > "$run_dir/control-after.txt"
    if cmp -s "$run_dir/control-before.txt" "$run_dir/control-after.txt"; then
        pass "S4.2 control unchanged: the $(wc -l < "$run_dir/control-after.txt") files of the Sprint 4.1 run have the" \
            "names, sizes and modification times they had before the reduction (control-before.txt, control-after.txt)"
    else
        fail "S4.2 control unchanged: a file of the Sprint 4.1 run was added, removed or written (diff" \
            "control-before.txt control-after.txt)"
    fi
else
    note "SKIP  S4.2 integration driver, record and third reader: no control"
fi
step "S4.2 sources at the locked revisions after the runs (sources-after.txt)" sources-after.txt \
    "$python" scripts/check_pins.py --worktrees

note "Evidence: $run_dir"
if (( failed || ! grade_ok )); then
    note "Sprint 4.2: NOT ACCEPTED on this host"
    exit 1
fi
note "Sprint 4.2: ACCEPTED on this DGX Spark. The launches of the accepted Sprint 4.1 run are reduced to one scorecard:" \
    "every offered release, every scheduled transport block and every declared window is counted once, in exactly one" \
    "state, with its denominator. A radio job is graded against its scheduled release plus the configured allowance," \
    "a decoded block by the evaluator's own comparison of its bytes, and a window from its first contributing sample" \
    "to the publication of its decision, cut into parts that add up. The standalone replay is kept apart from the" \
    "concurrent acquisition, the cold start is a row of its own, a count without an eligible case is undefined, and a" \
    "second reduction from the raw files agrees on every integer count. Deadlines, detection counts, latencies and" \
    "position errors are recorded in demo_scorecard.json and are not graded: the service levels are proposed. Next:" \
    "S4.6, which calibrates them on these arms, and S4.3 after it."
