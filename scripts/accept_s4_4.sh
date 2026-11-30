#!/usr/bin/env bash
# Run every Sprint 4.4 gate (kpi_stream) on this host and keep the evidence in a new run directory.
# The gate deploys the demonstration as Sprint 4.3 does, with scripts/run_demo.py on the ordered
# list of scenarios of experiments/demo/profile.json, first in the operation test and then in the
# operation continuous, and this time the aggregator of the KPI stream runs beside every visit:
# python -m ocudu_cuda_isac.telemetry, a process of its own that the runner starts off the GPU and
# outside the PHY CPU set, and that appends one kpi/v1 record per half second to kpi.jsonl of the
# deployment. The check kpi of a visit compares the counts that the stream holds of the visit with
# its scorecard. The gate then derives the stream of every finished deployment again in replay,
# of the two it ran and of the two that the accepted Sprint 4.3 run archived, and compares three
# counts of every visit that share no code: the live stream, the replayed stream and the
# scorecard of Sprint 4.2 (kpi_parity.json). It requires that the feed of the continuous
# deployment has no stale record and no record without a radio and a sensing value after the
# first visit that produced it, and it shows from the inventories of the launches that the
# aggregator is no MPS client and no GPU compute process. The control is the run that Sprint 4.3
# accepted on this DGX Spark. The gate changes no native source and builds nothing: it verifies
# the adapter and the sensing core against their receipts. The stream is derived: no latency and
# no detection rate is graded from it, and the settings of the feed are proposed until Sprint 4.6
# calibrates them. A deployment starts an MPS control daemon under build/mps when none answers,
# and ends the one it started.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/accept_s4_4.sh [--run-dir DIR] [--s43-run DIR] [--loops N] [--core-build DIR]"
    echo "Run it on the DGX Spark that passed 'make accept-s4.3': it needs the accepted Sprint 4.3 run (default:"
    echo "the newest) with its two deployments and the runs and the episode set it names where they were, the"
    echo "adapter in build/ocudu-adapter-o3 ('make adapter-build-o3') and the sensing core in build/sense-core"
    echo "('make core-build') as Sprint 4.1 accepted them, NumPy and PyTorch in isac ('make env-full'), pybind11"
    echo "('make core-env'), TensorRT, and nvidia-cuda-mps-control and nvidia-smi on PATH. --loops names the loops"
    echo "of the continuous deployment, the warm-up loop included (default: configs/integration/kpi_stream.json)."
}
run_dir=""
s43_arg=""
loops=""
core_dir=""
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --s43-run)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            s43_arg=$2; shift 2 ;;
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
    echo "accept_s4_4: $python is missing. Run 'make env' first." >&2
    exit 2
fi
if [[ -z "$run_dir" ]]; then
    run_dir="results/runs/s44-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [[ -e "$run_dir" ]]; then
    echo "accept_s4_4: $run_dir already exists. Evidence is never overwritten." >&2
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

note "Sprint 4.4 acceptance on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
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
# real runner and the real aggregator on the launcher double with the real sense_host of the host
# twin: neither may skip.
tests any "unit tests" unit-tests.log env PYTHONPATH=src "$python" -m unittest discover -s tests -v
tests complete "S4.4 unit gate, run directly: python tests/unit/test_kpi_stream.py" kpi-stream-unit.log \
    "$python" tests/unit/test_kpi_stream.py -v
tests complete "S4.4 driver on stand-in controls, run directly: python tests/unit/test_kpi_stream_driver.py" \
    kpi-stream-driver.log "$python" tests/unit/test_kpi_stream_driver.py -v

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
    if [[ -n "$facts" ]]; then
        adapter_ok=1
        pass "S4.4 adapter: build/ocudu-adapter-o3 verifies against its receipt and the tree as it was built, $facts;" \
            "nothing was built (adapter-receipt.json)"
    else
        fail "S4.4 adapter: the receipt names no route, no patch, no CUDA or no pacing core (see adapter-verify.log)"
        detail "$run_dir/adapter-verify.log"
    fi
else
    fail "S4.4 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it as Sprint 4.1" \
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
        pass "S4.4 sensing core: $core_dir verifies against its receipt and the tree as it was built: $facts;" \
            "nothing was built (isac-core.json)"
    else
        fail "S4.4 sensing core: $core_dir is no build for this GPU with TensorRT (see core-verify.log)"
        detail "$run_dir/core-verify.log"
    fi
else
    fail "S4.4 sensing core: $core_dir does not verify against its receipt and the tree. Build it as Sprint 3.6 did:" \
        "make core-build (see core-verify.log)"
    detail "$run_dir/core-verify.log"
fi

# What the samplers of the aggregator ask of this host: the MPS control interface and the driver.
# A deployment starts a daemon of its own under build/mps when none answers there, and ends the
# one it started.
mps_ok=0
if command -v nvidia-cuda-mps-control > /dev/null 2>&1 && command -v nvidia-smi > /dev/null 2>&1; then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-before.json" 2> "$run_dir/mps-before.log"
    if grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.4 an MPS control daemon answers on build/mps/pipe already: the deployments use it and leave it running"
    fi
    sample=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
        --format=csv,noheader,nounits 2> "$run_dir/gpu-sample.log" | head -n 1)
    if [[ -n "$sample" ]]; then
        mps_ok=1
        pass "S4.4 samplers: nvidia-cuda-mps-control is $(command -v nvidia-cuda-mps-control) and nvidia-smi answers the" \
            "query of the aggregator, utilization, memory used and total, power and temperature: $sample. A field that" \
            "this driver does not report is null in a record and is named there"
    else
        fail "S4.4 samplers: nvidia-smi does not answer the query of the aggregator (see gpu-sample.log)"
        detail "$run_dir/gpu-sample.log"
    fi
else
    fail "S4.4 samplers: nvidia-cuda-mps-control or nvidia-smi is not on PATH. Both ship with the NVIDIA driver: without" \
        "them no scenario can be labeled MPS and no record holds a sample of the GPU"
fi

# The control is the run that Sprint 4.3 accepted on this DGX Spark: the newest one, or the one
# named. It holds the pass and the loops of that gate, which ran before the stream existed.
s43_run=""
if [[ -n "$s43_arg" ]]; then
    candidates=("$s43_arg")
else
    candidates=(results/runs/s43-*/)
fi
for candidate in "${candidates[@]}"; do
    candidate=${candidate%/}
    if accepted "$candidate" '4\.3' && [[ -f "$candidate/advisor_demo/grade.json" \
            && -f "$candidate/advisor_demo/manifest.json" && -f "$candidate/advisor_demo/test/manifest.json" \
            && -f "$candidate/advisor_demo/continuous/manifest.json" ]]; then
        s43_run=$candidate
    fi
done
replay_ok=0
if [[ -n "$s43_run" ]]; then
    s43_run=$(cd -- "$s43_run" && pwd)
    control="$s43_run/advisor_demo"
    listing "$control" > "$run_dir/control-before.txt"
    pass "S4.4 control: the Sprint 4.3 run $(basename -- "$s43_run") is ACCEPTED on this DGX Spark and holds its two" \
        "deployments with their manifests (advisor_demo/test, advisor_demo/continuous," \
        "$(wc -l < "$run_dir/control-before.txt") files under advisor_demo)"

    # Before anything is deployed, and without hardware: the stream of the accepted deployment, as
    # a user derives it. It ran before the stream existed, and the stream has to count it as its
    # scorecards do. A stream that cannot count an accepted deployment is deployed beside nothing.
    if PYTHONPATH=src "$python" -m ocudu_cuda_isac.telemetry --run-dir "$control/continuous" --replay \
            --output "$run_dir/s43-continuous.jsonl" > "$run_dir/s43-replay.log" 2>&1 \
        && PYTHONPATH=src "$python" -m ocudu_cuda_isac.telemetry --run-dir "$control/continuous" --verify \
            --stream "$run_dir/s43-continuous.jsonl" > "$run_dir/s43-verify.txt" 2>> "$run_dir/s43-replay.log"; then
        replay_ok=1
        pass "S4.4 the accepted deployment, replayed without hardware: python -m ocudu_cuda_isac.telemetry --replay" \
            "derived the stream of advisor_demo/continuous of $(basename -- "$s43_run"), and --verify finds the counts" \
            "of its scorecards in it: $(sed -n '2p' "$run_dir/s43-verify.txt") (s43-continuous.jsonl, s43-verify.txt)"
    else
        fail "S4.4 the accepted deployment, replayed without hardware: the stream of advisor_demo/continuous could not" \
            "be derived, or it does not hold the counts of its scorecards (see s43-verify.txt, s43-replay.log)"
        detail "$run_dir/s43-verify.txt"
        detail "$run_dir/s43-replay.log"
    fi
else
    fail "S4.4 control: no Sprint 4.3 verdict ACCEPTED on this DGX Spark with its two deployments in ${s43_arg:-results/runs/s43-*}"
    note "      Run 'make accept-s4.3' on this host first, or name its run with --s43-run."
fi

grade_ok=0
if (( adapter_ok && core_ok && mps_ok && replay_ok )) && [[ -n "$s43_run" ]]; then
    note "The demonstration in two operations beside the aggregator, on the controls of $(basename -- "$s43_run"), with" \
        "configs/integration/kpi_stream.json: the pass in the operation test first, then the loops of the operation" \
        "continuous, the replays, and the short passes of the impact case."
    "$python" tests/integration/kpi_stream.py --config configs/integration/kpi_stream.json --s43-run "$s43_run" \
        --core-build "$core_dir" ${loops:+--loops "$loops"} --output-dir "$run_dir/kpi_stream" \
        > "$run_dir/kpi-stream.log" 2>&1
    status=$?
    out="$run_dir/kpi_stream"
    graded=$(grep -cE '^(PASS|FAIL)  ' "$out/grade.txt" 2>/dev/null)
    graded=${graded:-0}
    grep -E '^(PASS|FAIL|NOTE)  ' "$out/grade.txt" 2>/dev/null | tee -a "$summary"
    if grep -qE '^FAIL  ' "$out/grade.txt" 2>/dev/null; then failed=1; fi
    counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] >= 1 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed" and grade["rehearsal"] is False \
    and grade["operations"] == ["test", "continuous"] and all(status == 0 for status in grade["exit_statuses"].values())
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s, operations %s, settings of the feed %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"].split(":")[0], " then ".join(grade["operations"]) or "none", grade["feed_status"]))
sys.exit(0 if ok else 1)' "$out/grade.json" 2> "$run_dir/grade-read.log")
    counted=$?
    if (( status == 0 && counted == 0 && graded > 0 )); then
        grade_ok=1
        pass "S4.4 integration grade: $counts (kpi_stream/grade.json)"
    elif (( graded == 0 )); then
        fail "S4.4 integration driver produced no graded checks (see kpi-stream.log)"
        detail "$run_dir/kpi-stream.log"
    else
        fail "S4.4 integration grade: ${counts:-unreadable}, driver exit status $status (kpi_stream/grade.json)"
    fi

    # The records of the card, read here with the standard library alone. The gate requires that
    # both exist, that they are no rehearsal, that every visit of both deployments has an entry
    # whose three counts are equal, that the feed of the continuous deployment counted no fault and
    # holds no stale record, and that no record behind the first complete one lacks a value. What
    # the figures are is recorded and decides nothing.
    record=$("$python" -c 'import json, os, sys
for name in ("kpi_stream.json", "kpi_parity.json"):
    if not os.path.isfile(sys.argv[1] + "/" + name):
        sys.exit(name + " was not written. The driver writes kpi_parity.json in its case replay and kpi_stream.json in "
                 "its last case, records, and both run only when the pass and the loops left their streams: see the "
                 "first FAIL line of the driver above")
record = json.load(open(sys.argv[1] + "/kpi_stream.json", encoding="utf-8"))
parity = json.load(open(sys.argv[1] + "/kpi_parity.json", encoding="utf-8"))
if record["rehearsal"] is not False or parity["rehearsal"] is not False or record["load"]["scripted"] is not True:
    sys.exit("a record is that of a rehearsal, or names no scripted load")
if set(record["streams"]) != {"test", "continuous"}:
    sys.exit("the record does not hold the stream of the pass and the stream of the loops")
once, loop = record["streams"]["test"], record["streams"]["continuous"]
if once["exit_status"] != 0 or loop["exit_status"] != 0 or once["visits"]["fails"] or loop["visits"]["fails"] \
        or once["visits"]["interrupted"] or loop["visits"]["interrupted"] or loop["visits"]["not_reduced"]:
    sys.exit("a deployment did not end with status 0, or a visit failed, was interrupted or was not counted")
entries = parity["entries"]
mine = [item for item in entries if item["deployment"] in ("test", "continuous")]
if parity["equal"] is not True or not mine or any(item["equal"] is False for item in entries) \
        or any(item["equal"] is not True or item["live"] is None for item in mine) \
        or len(mine) != once["visits"]["counted"] + loop["visits"]["counted"] \
        or any(item["live_equals_replay"] is not True or item["live"]["names"] != item["scorecard"] for item in mine):
    sys.exit("a count of a stream disagrees with a scorecard, or a visit of this gate has no entry with a live stream")
feed, found = loop["feed"], record["continuous"]["measurements"]
if feed["faults"] != 0 or feed["stale_records"] != 0 or feed["ended"] != "manifest" or once["feed"]["faults"] != 0:
    sys.exit("the feed counted a fault, holds a stale record, or did not end with the manifest of its deployment")
if found["lacking"] or found["complete_from_seq"] is None or found["complete_from_seq"] > found["end_of_warmup_seq"]:
    sys.exit("a record behind the first visit lacks a radio or a sensing value")
cost, process = record["inventory"]["cost"]["continuous"], record["inventory"]["processes"]["continuous"]
if cost["cuda_visible_devices"] != "" or cost["maps_cuda"] is not False \
        or process["pid"] in process["clients"] + process["compute"] + process["launched"]:
    sys.exit("the aggregator had a visible device, maps a CUDA library, or is in an inventory of a launch")
samples = record["continuous"]["samplers"]
print("kpi_stream.json and kpi_parity.json hold the feed of the pass and of the loops: %d and %d records; %d visits "
      "counted in %d loops with %d wraps, none failed, none interrupted and none twice; %d entries of three counts, %d of "
      "them of this gate with its live stream, every one equal; 0 faults of the feed and 0 stale records; the oldest held value %.1f s "
      "against %g s, the longest transition %.1f s against %g s, the longest visit %.1f s against %g s; every record "
      "from record %d on holds a radio and a sensing value, %d records through %d wraps; samples of the GPU in %d of "
      "%d records, of the MPS client list in %d and of the PHY CPU set in %d; the aggregator %d used %.2f s of CPU in "
      "%.1f s, %.2f percent of one CPU, on the CPUs %s, with no visible device"
      % (once["records"], loop["records"], loop["visits"]["counted"], record["continuous"]["loops"],
         record["continuous"]["wraps"], len(entries), len(mine), feed["largest_age_s"], feed["feed_max_age_s"],
         feed["largest_transition_s"], feed["transition_max_s"], feed["largest_visit_s"], feed["visit_max_s"],
         found["complete_from_seq"], found["records_behind"], found["wraps_behind"], samples["gpu"]["records"],
         samples["gpu"]["of"], samples["mps"]["records"], samples["cpu"]["records"], cost["pid"], cost["cpu_s"],
         cost["wall_s"], 100.0 * cost["cpu_share"], ",".join(str(cpu) for cpu in cost["cpus"])))' "$out" \
        2> "$run_dir/records-read.log")
    if [[ -n "$record" ]]; then
        pass "S4.4 records: $record"
    else
        fail "S4.4 records: kpi_stream.json or kpi_parity.json is missing, that of a rehearsal, holds a count that" \
            "disagrees with a scorecard, a fault of the feed, a stale record or a record without a measurement, or an" \
            "aggregator on the GPU (see records-read.log)"
        detail "$run_dir/records-read.log"
    fi

    # A third reader, with tools that are neither reduction: grep and wc on the raw files of the
    # concurrent visit of the first graded loop, against the counts that the live stream holds of
    # that visit in the record of kpi.jsonl that reduced it, and on the stream itself.
    visit=$(ls -d "$out"/continuous/loops/0001/concurrent 2>/dev/null | head -n 1)
    stream="$out/continuous/kpi.jsonl"
    if [[ -n "$visit" && -f "$stream" ]]; then
        releases=$(grep -cE '"schema": ?"pace-release/v1"' "$visit/native/pacing/releases.jsonl" 2> "$run_dir/recovered.log")
        skipped=$(grep -cE '"outcome": ?"skipped"' "$visit/native/pacing/releases.jsonl" 2>> "$run_dir/recovered.log")
        decoded=$(grep -cE '"outcome": ?"decoded"' "$visit/native/radio/radio.jsonl" 2>> "$run_dir/recovered.log")
        ahead=$(grep -cE '"schema": ?"pace-lead-in/v1"' "$visit/native/pacing/lead_in.jsonl" 2>/dev/null)
        lines=$(grep -c '' "$visit/sensor/decisions.jsonl" 2>> "$run_dir/recovered.log")
        scored=$(grep -cE '"status": ?"ok"' "$visit/sensor/decisions.jsonl" 2>> "$run_dir/recovered.log")
        live=$(grep -c '' "$visit/live/sensor.jsonl" 2>/dev/null)
        records=$(grep -c '' "$stream" 2>> "$run_dir/recovered.log")
        stale=$(grep -cE '"state": ?"stale"' "$stream" 2>> "$run_dir/recovered.log")
        ended=$(grep -cE '"phase": ?"ended"' "$stream" 2>> "$run_dir/recovered.log")
        shown=$("$python" -c 'import json, sys
found = live = None
for text in open(sys.argv[1], encoding="ascii"):
    record = json.loads(text)
    for item in record.get("reduced") or []:
        if item["visit"] == "0001/concurrent":
            found = (record["seq"], item["counts"])
    for item in record.get("visit_ended") or []:
        if item["visit"] == "0001/concurrent":
            live = item["live_decisions"]
if found is None:
    sys.exit("the stream holds no record that reduced the visit 0001/concurrent")
seq, counts = found
names = ("radio.releases.offered", "radio.releases.skipped", "radio.tb.cuda.decoded", "radio.lead_in.decodes",
         "sensing.cusense_like.lines", "sensing.cusense_like.windows.scored")
read = dict(zip(names, (int(value or 0) for value in sys.argv[2:8])))
wrong = ["%s: %d by grep and wc against %d in the stream" % (name, read[name], counts[name]) for name in names
         if read[name] != counts[name]]
if sys.argv[8] != "" and int(sys.argv[8]) != live:
    wrong.append("the live file holds %s lines and the stream read %s decisions of it" % (sys.argv[8], live))
records, stale, ended = (int(value or 0) for value in sys.argv[9:12])
if stale != 0 or ended != 1 or records < 2:
    wrong.append("the stream holds %d lines, %d of them stale and %d of the phase ended" % (records, stale, ended))
if wrong:
    sys.exit("; ".join(wrong))
print("%d releases in pacing/releases.jsonl, %d of them skipped, %d decoded radio records, %d decodes of a lead-in in a "
      "file of their own, %d decision lines of which %d are scored: the counts of record %d of kpi.jsonl"
      % (tuple(read[name] for name in names) + (seq,))
      + ("" if sys.argv[8] == "" else "; the live file of the sensor holds %d lines, and the stream read %d decisions "
         "of it while the visit ran" % (int(sys.argv[8]), live))
      + "; kpi.jsonl holds %d lines, none with the state stale and one of the phase ended, the last" % records)' \
            "$stream" "${releases:-0}" "${skipped:-0}" "${decoded:-0}" "${ahead:-0}" "${lines:-0}" "${scored:-0}" \
            "${live:-}" "${records:-0}" "${stale:-0}" "${ended:-0}" 2>> "$run_dir/recovered.log")
        if [[ -n "$shown" ]] && (( ${releases:-0} > 0 )); then
            pass "S4.4 a third reader counts one concurrent visit of a graded loop with grep and wc and finds the counts" \
                "that the live stream holds of it: $shown (continuous/loops/0001/concurrent, continuous/kpi.jsonl)"
        else
            fail "S4.4 a third reader: the counts of grep and wc on continuous/loops/0001/concurrent are not those of" \
                "the live stream, or the stream holds a stale record (see recovered.log)"
            detail "$run_dir/recovered.log"
        fi
    else
        fail "S4.4 a third reader: the continuous deployment holds no visit loops/0001/concurrent or no kpi.jsonl"
    fi

    # The stream of a finished deployment, as a user checks it: it starts nothing and reads the
    # deployment, and its exit status says whether every count of every scorecard is in the stream.
    if [[ -f "$stream" ]] && PYTHONPATH=src "$python" -m ocudu_cuda_isac.telemetry --run-dir "$out/continuous" --verify \
            > "$run_dir/verify.txt" 2> "$run_dir/verify.log"; then
        pass "S4.4 verify: python -m ocudu_cuda_isac.telemetry --run-dir DIR --verify finds every count of every" \
            "scorecard in the live stream of the continuous deployment: $(sed -n '2p' "$run_dir/verify.txt")" \
            "$(sed -n '3p' "$run_dir/verify.txt") (verify.txt)"
    else
        fail "S4.4 verify: python -m ocudu_cuda_isac.telemetry --verify did not find the counts of the scorecards in the" \
            "live stream of the continuous deployment (see verify.txt, verify.log)"
        detail "$run_dir/verify.txt"
        detail "$run_dir/verify.log"
    fi

    # The control is evidence of another sprint: this gate reads it and writes nothing into it.
    listing "$control" > "$run_dir/control-after.txt"
    if cmp -s "$run_dir/control-before.txt" "$run_dir/control-after.txt"; then
        pass "S4.4 control unchanged: the $(wc -l < "$run_dir/control-after.txt") files of the Sprint 4.3 run have the" \
            "names, sizes and modification times they had before the replays (control-before.txt, control-after.txt)"
    else
        fail "S4.4 control unchanged: a file of the Sprint 4.3 run was added, removed or written (diff" \
            "control-before.txt control-after.txt)"
    fi
else
    note "SKIP  S4.4 integration driver, records, third reader and verify: no adapter, no core, no samplers, no control" \
        "or no stream of the accepted deployment"
fi

# A deployment ends the MPS daemon that it started. One that answered before the gate is left.
if (( mps_ok )); then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-after.json" 2> "$run_dir/mps-after.log"
    if grep -q '"alive": true' "$run_dir/mps-after.json" 2>/dev/null \
            && ! grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.4 an MPS control daemon still answers on build/mps/pipe: end it with 'make mps-stop'"
    fi
fi
step "S4.4 sources at the locked revisions after the runs (sources-after.txt)" sources-after.txt \
    "$python" scripts/check_pins.py --worktrees

note "Evidence: $run_dir"
if (( failed || ! grade_ok )); then
    note "Sprint 4.4: NOT ACCEPTED on this host"
    exit 1
fi
note "Sprint 4.4: ACCEPTED on this DGX Spark. One aggregator follows a deployment in both operations, as a process of" \
    "its own that is no MPS client and no GPU compute process and runs outside the PHY CPU set: it appended one kpi/v1" \
    "record per half second to kpi.jsonl of the pass and of the loops, each with its operation, its loop, its scenario," \
    "its visit and its phase, and the kind of every value. The check kpi of every visit found the counts of its" \
    "scorecard in the live stream. The live stream, the stream derived again in replay and the scorecard of Sprint 4.2" \
    "hold the same integer counts for every visit, and the replayed stream of the accepted Sprint 4.3 run holds those" \
    "of its scorecards (kpi_parity.json). In the continuous deployment no record of the feed is stale, and from the" \
    "first visit that produced it on every record holds a radio and a sensing value, across every wrap." \
    "What is graded is that the stream counts what the scorecard counts and that the feed has no fault:" \
    "the stream is derived, no latency and no detection rate is graded from it, and the settings of the feed are" \
    "proposed. Next: S4.5, the page that reads this stream; S4.6, which calibrates on this deployment;" \
    "and then the graded showing on the held-out episodes, which closes S4.3."
