#!/usr/bin/env bash
# Run every Sprint 4.3 gate (advisor_demo) on this host and keep the evidence in a new run directory.
# The gate deploys the demonstration twice with scripts/run_demo.py, on the ordered list of
# scenarios of experiments/demo/profile.json: first in the operation test, which runs every
# scenario exactly once and says of each whether it functions, and then, only when that pass
# functions, in the operation continuous, which loops through the list and wraps from the last
# scenario to the first. Both operations are one runner, one loop and one visit. A visit is one
# launch by scripts/run_m1.py from the specification of the accepted Sprint 4.1 gate, reduced by
# the scorecard of Sprint 4.2 and counted again from its raw files. The controls are the run that
# Sprint 4.2 accepted on this DGX Spark, the Sprint 4.1 run it reduced, and the Sprint 3.6 and 3.5
# runs behind that one. The gate changes no native source and builds nothing: it verifies the
# adapter and the sensing core against their receipts, and every tool must have the bytes of the
# accepted Sprint 4.1 run. Latencies, detection counts and the three count gates are recorded and
# not graded: the service levels and the bounds of a deployment are proposed until Sprint 4.6
# calibrates them, and no held-out episode is read. The page of a deployment is built since
# Sprint 4.5 and is attached by the gate of that sprint, not by this one: the gate says so and
# never counts it as passed, and the ticket closes with the graded showing after
# Sprint 4.6. The KPI check of a visit is built since Sprint 4.4: it compares the counts that the
# KPI stream holds of the visit with its scorecard and decides like the other checks, and the
# feed of a deployment is graded by the gate of that sprint, make accept-s4.4. A deployment
# starts an MPS control daemon under build/mps when none answers, and ends the one it started.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/accept_s4_3.sh [--run-dir DIR] [--s42-run DIR] [--loops N] [--core-build DIR]"
    echo "Run it on the DGX Spark that passed 'make accept-s4.2': it needs the accepted Sprint 4.2 run (default:"
    echo "the newest) with the Sprint 4.1, 3.6 and 3.5 runs and the episode set it names where they were, the"
    echo "adapter in build/ocudu-adapter-o3 ('make adapter-build-o3') and the sensing core in build/sense-core"
    echo "('make core-build') as Sprint 4.1 accepted them, NumPy and PyTorch in isac ('make env-full'), pybind11"
    echo "('make core-env'), TensorRT, and nvidia-cuda-mps-control on PATH. --loops names the loops of the"
    echo "continuous deployment, the warm-up loop included (default: configs/integration/advisor_demo.json)."
}
run_dir=""
s42_arg=""
loops=""
core_dir=""
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --s42-run)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            s42_arg=$2; shift 2 ;;
        --loops)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            loops=$2; shift 2 ;;
        --core-build)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            core_dir=$2; shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -n "$loops" && ! "$loops" =~ ^[0-9]+$ ]]; then
    usage >&2
    exit 2
fi
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/isac/bin/python"
if [[ ! -x "$python" ]]; then
    echo "accept_s4_3: $python is missing. Run 'make env' first." >&2
    exit 2
fi
if [[ -z "$run_dir" ]]; then
    run_dir="results/runs/s43-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [[ -e "$run_dir" ]]; then
    echo "accept_s4_3: $run_dir already exists. Evidence is never overwritten." >&2
    exit 2
fi
mkdir -p -- "$run_dir" || exit 2
run_dir=$(cd -- "$run_dir" && pwd)
core_dir=${core_dir:-$PWD/build/sense-core}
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

note "Sprint 4.3 acceptance on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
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
# on stand-in controls. The unit gate needs the standard library only. The driver test runs the
# real runner on the launcher double with the real sense_host of the host twin: neither may skip.
tests any "unit tests" unit-tests.log env PYTHONPATH=src "$python" -m unittest discover -s tests -v
tests complete "S4.3 unit gate, run directly: python tests/unit/test_advisor_demo.py" advisor-demo-unit.log \
    "$python" tests/unit/test_advisor_demo.py -v
tests complete "S4.3 driver on stand-in controls, run directly: python tests/unit/test_advisor_demo_driver.py" \
    advisor-demo-driver.log "$python" tests/unit/test_advisor_demo_driver.py -v

# The adapter and the sensing core are those Sprint 4.1 accepted: this sprint changes no native
# source. Each is verified against its receipt and the tree, and neither is built here.
adapter_ok=0
if "$python" scripts/native_adapter.py verify --o3 > "$run_dir/adapter-receipt.json" 2> "$run_dir/adapter-verify.log"; then
    facts=$("$python" -c 'import json, sys
receipt = json.load(open(sys.argv[1], encoding="utf-8"))
names, route, patch = receipt["executables"], receipt.get("o3_route") or {}, receipt.get("patch") or {}
pacing = [path for path in receipt["sources"] if "/pacing/" in path]
if not receipt["pin"]["cuda"] or route.get("compiled") is not True or not patch.get("series_sha256") or len(pacing) < 4:
    sys.exit("the receipt names no route, no patch, no CUDA or no pacing core")
print("pilot_ls %s with the route and the pacing core, obs_tail %s, series %s, with ENABLE_CUDA"
      % (names["pilot_ls"]["sha256"][:12], names["obs_tail"]["sha256"][:12], patch["series_sha256"][:16]))' \
        "$run_dir/adapter-receipt.json" 2>> "$run_dir/adapter-verify.log")
    said=$(build/ocudu-adapter-o3/observer/pilot_ls --pacing 2>> "$run_dir/adapter-verify.log" | head -n 1)
    if [[ -n "$facts" && "$said" == "pilot_ls pacing: pilot-ls-plan/v4"*"lead-in ahead of the schedule"* ]]; then
        adapter_ok=1
        pass "S4.3 adapter: build/ocudu-adapter-o3 verifies against its receipt and the tree as it was built, $facts;" \
            "nothing was built (adapter-receipt.json)"
    else
        fail "S4.3 adapter: the receipt names no route, no patch, no CUDA or no pacing core, or pilot_ls does not read" \
            "a plan of version 4 with a lead-in (see adapter-verify.log)"
        detail "$run_dir/adapter-verify.log"
    fi
else
    fail "S4.3 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it as Sprint 4.1" \
        "did: make adapter-build-o3 (see adapter-verify.log)"
    detail "$run_dir/adapter-verify.log"
fi

core_ok=0
if "$python" scripts/native_core.py verify --build-dir "$core_dir" > "$run_dir/isac-core.json" 2> "$run_dir/core-verify.log"; then
    facts=$("$python" -c 'import json, sys
receipt = json.load(open(sys.argv[1], encoding="utf-8"))
tools = receipt["executables"]
if receipt["device"] != "cuda" or not receipt["tensorrt"] or "sense_host" not in tools or "sense_feed" not in tools:
    sys.exit("the receipt names no CUDA device, no TensorRT, no sense_host or no sense_feed")
print("sources %s, CUDA architecture %s, TensorRT %s, sense_host %s, sense_feed %s"
      % (receipt["sources_sha256"][:16], receipt["cuda_architectures"], receipt["tensorrt"]["version"],
         tools["sense_host"]["sha256"][:12], tools["sense_feed"]["sha256"][:12]))' "$run_dir/isac-core.json" \
        2>> "$run_dir/core-verify.log")
    if [[ -n "$facts" ]]; then
        core_ok=1
        pass "S4.3 sensing core: $core_dir verifies against its receipt and the tree as it was built: $facts;" \
            "nothing was built (isac-core.json)"
    else
        fail "S4.3 sensing core: $core_dir is no build for this GPU with TensorRT (see core-verify.log)"
        detail "$run_dir/core-verify.log"
    fi
else
    fail "S4.3 sensing core: $core_dir does not verify against its receipt and the tree. Build it as Sprint 3.6 did:" \
        "make core-build (see core-verify.log)"
    detail "$run_dir/core-verify.log"
fi

# The MPS control interface of this host. A deployment starts a daemon of its own under build/mps
# when none answers there, and ends the one it started.
mps_ok=0
if command -v nvidia-cuda-mps-control > /dev/null 2>&1; then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-before.json" 2> "$run_dir/mps-before.log"
    if grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.3 an MPS control daemon answers on build/mps/pipe already: the deployments use it and leave it running"
    fi
    mps_ok=1
    pass "S4.3 MPS: nvidia-cuda-mps-control is $(command -v nvidia-cuda-mps-control); a deployment keeps the pipe and" \
        "the log of its daemon under build/mps, apart from any daemon of the system"
else
    fail "S4.3 MPS: nvidia-cuda-mps-control is not on PATH. It ships with the NVIDIA driver: without it no scenario can" \
        "be labeled MPS"
fi

# The control is the run that Sprint 4.2 accepted on this DGX Spark: the newest one, or the one
# named. It names the Sprint 4.1 run whose launches it reduced, and that one the runs behind it.
s42_run=""
if [[ -n "$s42_arg" ]]; then
    candidates=("$s42_arg")
else
    candidates=(results/runs/s42-*/)
fi
for candidate in "${candidates[@]}"; do
    candidate=${candidate%/}
    if accepted "$candidate" '4\.2' && [[ -f "$candidate/demo_scorecard/grade.json" \
            && -f "$candidate/demo_scorecard/demo_scorecard.json" && -f "$candidate/demo_scorecard/manifest.json" ]]; then
        s42_run=$candidate
    fi
done
if [[ -n "$s42_run" ]]; then
    s42_run=$(cd -- "$s42_run" && pwd)
    control="$s42_run/demo_scorecard"
    listing "$control" > "$run_dir/control-before.txt"
    pass "S4.3 control: the Sprint 4.2 run $(basename -- "$s42_run") is ACCEPTED on this DGX Spark and holds its" \
        "scorecard and its manifest (demo_scorecard/demo_scorecard.json, $(wc -l < "$run_dir/control-before.txt") files" \
        "under demo_scorecard)"
else
    fail "S4.3 control: no Sprint 4.2 verdict ACCEPTED on this DGX Spark with its scorecard in ${s42_arg:-results/runs/s42-*}"
    note "      Run 'make accept-s4.2' on this host first, or name its run with --s42-run."
fi

grade_ok=0
if (( adapter_ok && core_ok && mps_ok )) && [[ -n "$s42_run" ]]; then
    note "The demonstration in two operations, on the controls of $(basename -- "$s42_run"), with" \
        "configs/integration/advisor_demo.json: the pass in the operation test first, then the loops of the operation" \
        "continuous."
    "$python" tests/integration/advisor_demo.py --config configs/integration/advisor_demo.json --s42-run "$s42_run" \
        --core-build "$core_dir" ${loops:+--loops "$loops"} --output-dir "$run_dir/advisor_demo" \
        > "$run_dir/advisor-demo.log" 2>&1
    status=$?
    out="$run_dir/advisor_demo"
    graded=$(grep -cE '^(PASS|FAIL)  ' "$out/grade.txt" 2>/dev/null)
    graded=${graded:-0}
    grep -E '^(PASS|FAIL|NOTE)  ' "$out/grade.txt" 2>/dev/null | tee -a "$summary"
    if grep -qE '^FAIL  ' "$out/grade.txt" 2>/dev/null; then failed=1; fi
    counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] >= 1 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed" and grade["rehearsal"] is False \
    and grade["operations"] == ["test", "continuous"] and grade["exit_statuses"] == {"test": 0, "continuous": 0}
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s, operations %s, service levels %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"].split(":")[0], " then ".join(grade["operations"]) or "none", grade["levels_status"]))
sys.exit(0 if ok else 1)' "$out/grade.json" 2> "$run_dir/grade-read.log")
    counted=$?
    if (( status == 0 && counted == 0 && graded > 0 )); then
        grade_ok=1
        pass "S4.3 integration grade: $counts (advisor_demo/grade.json)"
    elif (( graded == 0 )); then
        fail "S4.3 integration driver produced no graded checks (see advisor-demo.log)"
        detail "$run_dir/advisor-demo.log"
    else
        fail "S4.3 integration grade: ${counts:-unreadable}, driver exit status $status (advisor_demo/grade.json)"
    fi

    # The record of the card, read here with the standard library alone. The gate requires that it
    # exists, that nothing of it is graded, that the pass ran every scenario once and each
    # functions, that the loops wrapped, that no visit failed or was interrupted, that every graded
    # visit was read beside its controls, and that the record does not call the ticket closed.
    # What the figures are is recorded and decides nothing.
    record=$("$python" -c 'import json, os, sys
if not os.path.isfile(sys.argv[1] + "/advisor_demo.json"):
    sys.exit("advisor_demo.json was not written. The driver writes it in its last case, records, and that case runs "
             "only when the pass functions and the continuous deployment left its manifest: see the first FAIL line "
             "of the driver above")
record = json.load(open(sys.argv[1] + "/advisor_demo.json", encoding="utf-8"))
if record["graded"] is not False or record["rehearsal"] is not False or record["load"]["scripted"] is not True:
    sys.exit("the record is graded, is that of a rehearsal, or names no scripted load")
if record["closes_ticket"] is not False or not record["open"]:
    sys.exit("the record calls the ticket closed: the page and the calibrated levels are not built")
runs = record["deployments"]
if set(runs) != {"test", "continuous"}:
    sys.exit("the record does not hold the pass and the loops")
names = [entry["name"] for entry in record["scenarios"]["list"]]
once, loop = runs["test"], runs["continuous"]
if once["operation"] != "test" or [item["scenario"] for item in once["visits"]] != names \
        or any(row["verdict"] != "functions" for row in once["scenarios"]) or once["exit_status"] != 0:
    sys.exit("the pass did not run every scenario once in list order, or a scenario does not function")
visits = loop["visits"]
if loop["operation"] != "continuous" or loop["exit_status"] != 0 or loop["loops"]["wraps"] < 2 \
        or any(item["state"] != "ended" or item["verdict"] != "functions" for item in visits):
    sys.exit("the continuous deployment wrapped less than twice, or a visit failed or was interrupted")
if any(item["not_built"] for item in visits + once["visits"]) or loop["not_built"] or once["not_built"]:
    sys.exit("a visit reports a check as not built: every check of a verdict is built since Sprint 4.4, and the check "
             "kpi passes or fails")
graded = [item for item in visits if item["role"] == "graded" and item["graded_loop"]]
if not graded or any(item["gates"] is None or item["gates"]["verdict"] == "refused" for item in graded):
    sys.exit("a graded loop holds no concurrent visit whose gates were read beside its controls")
if record["levels_status"] != "calibrated" and any(item["gates"]["graded"] for item in graded):
    sys.exit("a gate was graded under proposed service levels")
moved = loop["transitions"]
card = record["graded_loops"]["pooled_by_scenario"]["concurrent"]
jobs, block = card["radio"]["jobs"], card["radio"]["backends"]["cuda"]
sensing = card["sensing"]["cusense_like"]
sides, whole = sensing["presence"]["windows"], sensing["latency"]["first_sample_to_decision"]


def said(found):
    return "undefined" if found["value"] is None else "%d of %d" % (found["numerator"], found["denominator"])


def us(value):
    return "none" if value is None else "%.1f" % value


print("advisor_demo.json holds the pass and the loops of one runner: %d of %d scenarios function in the operation test; "
      "the operation continuous ran %d visits in %d loops with %d wraps, %d of them in the %d graded loops, none failed "
      "and none interrupted; transitions %.1f s at most and %.1f s at most across a wrap against %.0f s (%s), %d beyond "
      "it; concurrent visits of the graded loops, pooled for this line only, %s levels: %s jobs within their release plus "
      "%d us, %d of %d blocks decoded to their original bytes, timely presence %s and false alerts %s by window, first "
      "contributing sample to decision, median / 99th percentile in us: %s / %s over %d windows against %.0f us; the "
      "three gates of %d graded visits are %s; the check kpi passed in every visit; \"graded\": false, "
      "\"closes_ticket\": false"
      % (sum(row["verdict"] == "functions" for row in once["scenarios"]), len(names), len(visits),
         loop["loops"]["complete"], loop["loops"]["wraps"], sum(item["graded_loop"] for item in visits),
         len(loop["loops"]["graded"]), moved["largest_ms"] / 1000.0, (moved["largest_wrap_ms"] or 0.0) / 1000.0,
         moved["bound_ms"] / 1000.0, moved["status"], moved["beyond_the_bound"], record["levels_status"],
         said(jobs["within_allowance"]), card["radio"]["allowance_us"], block["outcomes"]["decoded"], block["scheduled"],
         said(sides["target_present"]["timely_presence"]), said(sides["target_absent"]["false_alert"]),
         us(whole["p50_us"]), us(whole["p99_us"]), whole["count"], sensing["deadline"]["us"], len(graded),
         " and ".join(sorted(set(item["gates"]["verdict"] for item in graded)))))' "$out" 2> "$run_dir/records-read.log")
    if [[ -n "$record" ]]; then
        pass "S4.3 record, written and not graded: $record"
    else
        fail "S4.3 record: advisor_demo.json is missing, graded, that of a rehearsal, calls the ticket closed, holds a" \
            "scenario that does not function or a visit that failed, or a gate that was graded or refused (see" \
            "records-read.log)"
        detail "$run_dir/records-read.log"
    fi

    # A third reader, with tools that are neither reduction: grep and wc on the raw files of the
    # concurrent visit of the first graded loop, against the flat counts that the visit archived,
    # and the lines of the live file of its sensor against its scored windows.
    visit=$(ls -d "$out"/continuous/loops/0001/concurrent 2>/dev/null | head -n 1)
    if [[ -n "$visit" && -f "$visit/visit.json" ]]; then
        releases=$(grep -cE '"schema": ?"pace-release/v1"' "$visit/native/pacing/releases.jsonl" 2> "$run_dir/recovered.log")
        skipped=$(grep -cE '"outcome": ?"skipped"' "$visit/native/pacing/releases.jsonl" 2>> "$run_dir/recovered.log")
        decoded=$(grep -cE '"outcome": ?"decoded"' "$visit/native/radio/radio.jsonl" 2>> "$run_dir/recovered.log")
        ahead=$(grep -cE '"schema": ?"pace-lead-in/v1"' "$visit/native/pacing/lead_in.jsonl" 2>/dev/null)
        lines=$(grep -c '' "$visit/sensor/decisions.jsonl" 2>> "$run_dir/recovered.log")
        scored=$(grep -cE '"status": ?"ok"' "$visit/sensor/decisions.jsonl" 2>> "$run_dir/recovered.log")
        live=$(grep -c '' "$visit/live/sensor.jsonl" 2>/dev/null)
        # The decoded blocks are the files that the radio records name, whatever else lies beside them.
        bytes=$(cd "$visit/native/radio" 2>> "$run_dir/recovered.log" && grep -oE '"decoded_file": ?"[^"]+"' radio.jsonl \
            | sed -E 's/.*"([^"]+)"$/\1/' | xargs -r cat 2>> "$run_dir/recovered.log" | wc -c)
        shown=$("$python" -c 'import json, sys
visit = json.load(open(sys.argv[1], encoding="utf-8"))
counts = visit["counts"]
names = ("radio.releases.offered", "radio.releases.skipped", "radio.tb.cuda.decoded", "radio.lead_in.decodes",
         "sensing.cusense_like.lines", "sensing.cusense_like.windows.scored", "radio.tb.cuda.bytes_matched")
found = dict(zip(names, (int(value or 0) for value in sys.argv[2:9])))
wrong = ["%s: %d by grep and wc against %d in the visit" % (name, found[name], counts[name]) for name in names
         if found[name] != counts[name]]
live = sys.argv[9]
if live != "" and int(live) != counts["sensing.cusense_like.windows.scored"]:
    wrong.append("the live file holds %s lines and the sensor scored %d windows"
                 % (live, counts["sensing.cusense_like.windows.scored"]))
if wrong:
    sys.exit("; ".join(wrong))
print("%d releases in pacing/releases.jsonl, %d of them skipped, %d decoded radio records, %d decodes of a lead-in in a "
      "file of their own, %d decision lines of which %d are scored, and %d bytes in the decoded blocks"
      % tuple(found[name] for name in names)
      + ("" if live == "" else "; the live file of the sensor holds %d lines, one per scored window" % int(live)))' \
            "$visit/visit.json" "${releases:-0}" "${skipped:-0}" "${decoded:-0}" "${ahead:-0}" "${lines:-0}" "${scored:-0}" \
            "${bytes:-0}" "${live:-}" 2>> "$run_dir/recovered.log")
        if [[ -n "$shown" ]] && (( ${releases:-0} > 0 )); then
            pass "S4.3 a third reader counts one concurrent visit of a graded loop with grep and wc and finds the counts" \
                "that the visit archived: $shown (continuous/loops/0001/concurrent)"
        else
            fail "S4.3 a third reader: the counts of grep and wc on continuous/loops/0001/concurrent are not those of" \
                "its visit (see recovered.log)"
            detail "$run_dir/recovered.log"
        fi
    else
        fail "S4.3 a third reader: the continuous deployment holds no visit loops/0001/concurrent"
    fi

    # The report of a finished deployment, as a user runs it: it starts nothing, and its replay
    # reduces every visit again to the scorecard that the visit archived.
    if [[ -f "$out/continuous/manifest.json" ]] \
            && "$python" scripts/show_demo.py "$out/continuous" --verify scorecard > "$run_dir/show-demo.txt" \
                2> "$run_dir/show-demo.log"; then
        pass "S4.3 replay: python scripts/show_demo.py --verify scorecard reproduces the continuous deployment without" \
            "hardware: $(grep -E '^Replay ' "$run_dir/show-demo.txt" | tail -n 1) (show-demo.txt)"
    else
        fail "S4.3 replay: python scripts/show_demo.py --verify scorecard did not reproduce the continuous deployment" \
            "(see show-demo.txt, show-demo.log)"
        detail "$run_dir/show-demo.txt"
        detail "$run_dir/show-demo.log"
    fi

    # The control is evidence of another sprint: this gate reads it and writes nothing into it.
    listing "$control" > "$run_dir/control-after.txt"
    if cmp -s "$run_dir/control-before.txt" "$run_dir/control-after.txt"; then
        pass "S4.3 control unchanged: the $(wc -l < "$run_dir/control-after.txt") files of the Sprint 4.2 run have the" \
            "names, sizes and modification times they had before the deployments (control-before.txt, control-after.txt)"
    else
        fail "S4.3 control unchanged: a file of the Sprint 4.2 run was added, removed or written (diff" \
            "control-before.txt control-after.txt)"
    fi
else
    note "SKIP  S4.3 integration driver, record, third reader and replay: no adapter, no core, no MPS or no control"
fi

# A deployment ends the MPS daemon that it started. One that answered before the gate is left.
if (( mps_ok )); then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-after.json" 2> "$run_dir/mps-after.log"
    if grep -q '"alive": true' "$run_dir/mps-after.json" 2>/dev/null \
            && ! grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.3 an MPS control daemon still answers on build/mps/pipe: end it with 'make mps-stop'"
    fi
fi
step "S4.3 sources at the locked revisions after the runs (sources-after.txt)" sources-after.txt \
    "$python" scripts/check_pins.py --worktrees

note "Evidence: $run_dir"
if (( failed || ! grade_ok )); then
    note "Sprint 4.3: NOT ACCEPTED on this host"
    exit 1
fi
note "Sprint 4.3: ACCEPTED on this DGX Spark. The demonstration is deployed by one runner on one ordered list of" \
    "scenarios in two operations that are one loop and one visit: the operation test ran every scenario exactly once" \
    "and each functions, and the operation continuous then looped through the list and wrapped from the last scenario" \
    "to the first. Every visit is one launch from the specification of the accepted Sprint 4.1 gate in a directory of" \
    "its own, reduced by the scorecard of Sprint 4.2 and counted again from its raw files, and both deployments are" \
    "replayed without hardware. What is accepted is the build of the ticket, on validation entries: latencies," \
    "detection counts and the three count gates are recorded in advisor_demo.json and are not graded, because the" \
    "service levels and the bounds of a deployment are proposed, and no held-out episode was read. The check kpi of" \
    "every visit compared its KPI stream with its scorecard; the feed itself is graded by make accept-s4.4. Next:" \
    "S4.5, the page of a deployment; S4.6, which calibrates on this deployment;" \
    "and then the graded showing on the held-out episodes, which closes S4.3."
