#!/usr/bin/env bash
# Run every Sprint 4.5 gate (live_gui) on this host and keep the evidence in a new run directory.
# The gate deploys the demonstration as Sprint 4.4 does, with scripts/run_demo.py on the ordered
# list of scenarios of experiments/demo/profile.json, first in the operation test and then in the
# operation continuous, and this time the server of the live page runs beside every visit:
# python -m ocudu_cuda_isac.page, a process of its own that the runner starts off the GPU and
# outside the PHY CPU set. It reads kpi.jsonl of the deployment, which the aggregator writes and
# no timed process does, and sends one gui-frame/v1 object per record to the browsers that are
# attached to gui/index.html. A person opens two browsers while the gate runs: one on a second
# machine, through an SSH tunnel, for the pass, the loops and one arm of the impact case, and one
# on this host for another arm. The gate says when, in lines that begin with HAND. It requires
# that the frames a server sent are those that the stream gives again, that after the first visit
# the page prints no n/a and holds no empty panel, that the manifest of each deployment records
# who was attached and from where, and that the server is no MPS client, no GPU compute process
# and writes no file. It archives the page of every scenario, of a wrap and of the table of
# verdicts with a picture of each, and gui_impact.json with the page off, remote and local. The
# control is the run that Sprint 4.4 accepted on this DGX Spark. The gate changes no native source
# and builds nothing. The page is derived from a derived stream: no latency and no detection rate
# is graded from it, and the settings of the page server are proposed.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/accept_s4_5.sh [--run-dir DIR] [--s44-run DIR] [--loops N] [--png required|off]"
    echo "           [--viewers browser|stand-in] [--viewer-wait SECONDS] [--local-browser COMMAND] [--port N]"
    echo "           [--core-build DIR]"
    echo "Run it on the DGX Spark that passed 'make accept-s4.4': it needs the accepted Sprint 4.4 run (default:"
    echo "the newest) with its two deployments and their streams and the runs it names where they were, the"
    echo "adapter in build/ocudu-adapter-o3 ('make adapter-build-o3') and the sensing core in build/sense-core"
    echo "('make core-build') as Sprint 4.1 accepted them, NumPy and PyTorch in isac ('make env-full'), pybind11"
    echo "('make core-env'), TensorRT, nvidia-cuda-mps-control and nvidia-smi on PATH, and chromium or firefox"
    echo "on PATH for the pictures (GUI_BROWSER names another one). Two browsers are opened by hand, each when"
    echo "the gate says so: one on a second machine through 'ssh -N -L 8765:127.0.0.1:8765 HOST', on"
    echo "http://127.0.0.1:8765/?viewer=remote, which then stays open until the gate ends; and one on this host,"
    echo "on http://127.0.0.1:8765/?viewer=local, for two arms. --loops names the loops of the continuous"
    echo "deployment, the warm-up loop included (default: configs/integration/live_gui.json)."
    echo "--viewer-wait names how long a deployment waits for its browser (default: 600 s). --local-browser"
    echo "names a command that the gate starts with the address of the page for the arm on this host and ends"
    echo "afterwards. --viewers stand-in puts a reader in place of each browser and --png off draws no"
    echo "picture: either leaves the gate open, for a run without a person or without a browser."
}
run_dir=""
s44_arg=""
loops=""
core_dir=""
png="required"
viewers="browser"
viewer_wait=""
local_browser=""
port=""
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --s44-run)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            s44_arg=$2; shift 2 ;;
        --loops)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            loops=$2; shift 2 ;;
        --png)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            png=$2; shift 2 ;;
        --viewers)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            viewers=$2; shift 2 ;;
        --viewer-wait)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            viewer_wait=$2; shift 2 ;;
        --local-browser)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            local_browser=$2; shift 2 ;;
        --port)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            port=$2; shift 2 ;;
        --core-build)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            core_dir=$2; shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -n "$loops" && ! "$loops" =~ ^[0-9]+$ ]] || [[ -n "$viewer_wait" && ! "$viewer_wait" =~ ^[0-9]+$ ]] \
        || [[ -n "$port" && ! "$port" =~ ^[0-9]+$ ]] || [[ "$png" != required && "$png" != off ]] \
        || [[ "$viewers" != browser && "$viewers" != stand-in ]]; then
    usage >&2
    exit 2
fi
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/isac/bin/python"
if [[ ! -x "$python" ]]; then
    echo "accept_s4_5: $python is missing. Run 'make env' first." >&2
    exit 2
fi
if [[ -z "$run_dir" ]]; then
    run_dir="results/runs/s45-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
fi
if [[ -e "$run_dir" ]]; then
    echo "accept_s4_5: $run_dir already exists. Evidence is never overwritten." >&2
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

note "Sprint 4.5 acceptance on $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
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
# real runner, the real aggregator and the real page server on the launcher double with the real
# sense_host of the host twin: neither may skip.
tests any "unit tests" unit-tests.log env PYTHONPATH=src "$python" -m unittest discover -s tests -v
tests complete "S4.5 unit gate, run directly: python tests/unit/test_live_gui.py" live-gui-unit.log \
    "$python" tests/unit/test_live_gui.py -v
tests complete "S4.5 driver on stand-in controls, run directly: python tests/unit/test_live_gui_driver.py" \
    live-gui-driver.log "$python" tests/unit/test_live_gui_driver.py -v

# The page is one static file: no build step made it, and it names no resource outside the host.
# What it shows of the smoke outputs of Sprint 0.3 is made here without hardware and without a
# stream, as --fixture plays it.
page="gui/index.html"
# The one address in the page is the name of the SVG namespace, which nothing fetches.
outside=$(grep -E '(https?:)?//[A-Za-z0-9]|<link[[:space:]]|@import|<script[[:space:]][^>]*src=|<img[[:space:]]|<iframe' \
    "$page" 2>/dev/null | grep -cvF 'var NS = "http://www.w3.org/2000/svg";')
if [[ -f "$page" ]] && (( ${outside:-1} == 0 )) && ! LC_ALL=C grep -q '[^[:print:][:space:]]' "$page" \
        && "$python" scripts/serve_gui.py --fixture --operation test --frames --output "$run_dir/fixture-frames.jsonl" \
            > "$run_dir/fixture.log" 2>&1; then
    pass "S4.5 page: $page is one file of $(wc -c < "$page") bytes, ASCII, with its styles and its script inside it: no" \
        "address of another host, no linked sheet and no script, picture or frame from elsewhere; python" \
        "scripts/serve_gui.py --fixture made $(grep -c '' "$run_dir/fixture-frames.jsonl") frames of the smoke outputs" \
        "of Sprint 0.3 without a stream (fixture-frames.jsonl)"
else
    fail "S4.5 page: $page is missing, is not ASCII, names a resource outside the host, or the fixture made no frame" \
        "(see fixture.log)"
    detail "$run_dir/fixture.log"
fi

# The pictures of the screens are drawn by a browser of this host without a display, behind the
# deployments. Whether one draws is found here, on the page of the fixture, before anything is
# deployed: a gate that can archive no picture is not started with --png required.
browser_ok=0
if [[ "$png" == off ]]; then
    browser_ok=1
    note "NOTE  S4.5 pictures: --png off. The pages of the screens are archived and no picture of them is drawn: the gate" \
        "stays open"
elif "$python" scripts/serve_gui.py --fixture --operation test --screens "$run_dir/fixture-screens" \
        > "$run_dir/fixture-screens.log" 2>&1 \
    && drawn=$("$python" -c 'import json, sys
index = json.load(open(sys.argv[1] + "/screens.json", encoding="ascii"))
if not index["screens"] or index["pictures"] != len(index["screens"]):
    sys.exit(str(index["screens"][0]["png_reason"] if index["screens"] else "the fixture has no screen"))
print("%d of %d pages of the fixture as pictures, drawn by %s" % (index["pictures"], len(index["screens"]), index["browser"]))' \
        "$run_dir/fixture-screens" 2>> "$run_dir/fixture-screens.log") && [[ -n "$drawn" ]]; then
    browser_ok=1
    pass "S4.5 pictures: a browser of this host draws a page without a display and without the GPU: $drawn" \
        "(fixture-screens)"
else
    fail "S4.5 pictures: no browser of this host drew the page of the fixture. Install chromium or firefox, or name one" \
        "with GUI_BROWSER; --png off archives the pages alone and leaves the gate open (see fixture-screens.log)"
    detail "$run_dir/fixture-screens.log"
fi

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
        pass "S4.5 adapter: build/ocudu-adapter-o3 verifies against its receipt and the tree as it was built, $facts;" \
            "nothing was built (adapter-receipt.json)"
    else
        fail "S4.5 adapter: the receipt names no route, no patch, no CUDA or no pacing core (see adapter-verify.log)"
        detail "$run_dir/adapter-verify.log"
    fi
else
    fail "S4.5 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it as Sprint 4.1" \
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
        pass "S4.5 sensing core: $core_dir verifies against its receipt and the tree as it was built: $facts;" \
            "nothing was built (isac-core.json)"
    else
        fail "S4.5 sensing core: $core_dir is no build for this GPU with TensorRT (see core-verify.log)"
        detail "$run_dir/core-verify.log"
    fi
else
    fail "S4.5 sensing core: $core_dir does not verify against its receipt and the tree. Build it as Sprint 3.6 did:" \
        "make core-build (see core-verify.log)"
    detail "$run_dir/core-verify.log"
fi

# What a deployment and the impact case ask of this host: the MPS control interface, and the
# listing of the driver with its graphics and its compute clients, read here before any browser
# of this gate is open on this host.
mps_ok=0
if command -v nvidia-cuda-mps-control > /dev/null 2>&1 && command -v nvidia-smi > /dev/null 2>&1; then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-before.json" 2> "$run_dir/mps-before.log"
    if grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.5 an MPS control daemon answers on build/mps/pipe already: the deployments use it and leave it running"
    fi
    if nvidia-smi -q > "$run_dir/nvidia-smi-before.txt" 2> "$run_dir/gpu-clients.log"; then
        mps_ok=1
        clients=$(grep -cE '^[[:space:]]*Process ID' "$run_dir/nvidia-smi-before.txt")
        graphics=$(grep -A 1 -E '^[[:space:]]*Process ID' "$run_dir/nvidia-smi-before.txt" | grep -cE 'Type[[:space:]]*:.*G')
        pass "S4.5 clients of the GPU before the gate: nvidia-cuda-mps-control is $(command -v nvidia-cuda-mps-control)" \
            "and nvidia-smi -q lists ${clients:-0} client(s) of the GPU, ${graphics:-0} of them graphics clients, before" \
            "a browser of this gate is open on this host (nvidia-smi-before.txt)"
    else
        fail "S4.5 clients of the GPU: nvidia-smi -q does not answer (see gpu-clients.log)"
        detail "$run_dir/gpu-clients.log"
    fi
else
    fail "S4.5 clients of the GPU: nvidia-cuda-mps-control or nvidia-smi is not on PATH. Both ship with the NVIDIA driver:" \
        "without them no scenario can be labeled MPS and no arm lists the clients of the GPU"
fi

# The control is the run that Sprint 4.4 accepted on this DGX Spark: the newest one, or the one
# named. It holds the pass and the loops of that gate, each with the stream of its aggregator.
s44_run=""
if [[ -n "$s44_arg" ]]; then
    candidates=("$s44_arg")
else
    candidates=(results/runs/s44-*/)
fi
for candidate in "${candidates[@]}"; do
    candidate=${candidate%/}
    if accepted "$candidate" '4\.4' && [[ -f "$candidate/kpi_stream/grade.json" \
            && -f "$candidate/kpi_stream/manifest.json" && -f "$candidate/kpi_stream/test/kpi.jsonl" \
            && -f "$candidate/kpi_stream/continuous/kpi.jsonl" ]]; then
        s44_run=$candidate
    fi
done
replay_ok=0
if [[ -n "$s44_run" ]]; then
    s44_run=$(cd -- "$s44_run" && pwd)
    control="$s44_run/kpi_stream"
    listing "$control" > "$run_dir/control-before.txt"
    pass "S4.5 control: the Sprint 4.4 run $(basename -- "$s44_run") is ACCEPTED on this DGX Spark and holds its two" \
        "deployments with their streams (kpi_stream/test/kpi.jsonl, kpi_stream/continuous/kpi.jsonl," \
        "$(wc -l < "$run_dir/control-before.txt") files under kpi_stream)"

    # Before anything is deployed, and without hardware: the frames of the accepted stream, as a
    # user prints them. A page that cannot show an accepted stream is attached to no deployment.
    if "$python" scripts/serve_gui.py --replay "$control/continuous" --operation test --frames \
            --output "$run_dir/s44-frames.jsonl" > "$run_dir/s44-frames.log" 2>&1 \
        && (( $(grep -c '' "$run_dir/s44-frames.jsonl") == $(grep -c '' "$control/continuous/kpi.jsonl") )); then
        replay_ok=1
        pass "S4.5 the accepted stream, shown without hardware: python scripts/serve_gui.py --replay DIR --frames made" \
            "one gui-frame/v1 object of each of the $(grep -c '' "$control/continuous/kpi.jsonl") records of" \
            "kpi_stream/continuous/kpi.jsonl of $(basename -- "$s44_run") (s44-frames.jsonl)"
    else
        fail "S4.5 the accepted stream, shown without hardware: the frames of kpi_stream/continuous/kpi.jsonl could not" \
            "be made, or there is not one per record (see s44-frames.log)"
        detail "$run_dir/s44-frames.log"
    fi
else
    fail "S4.5 control: no Sprint 4.4 verdict ACCEPTED on this DGX Spark with its two streams in ${s44_arg:-results/runs/s44-*}"
    note "      Run 'make accept-s4.4' on this host first, or name its run with --s44-run."
fi

grade_ok=0
if (( adapter_ok && core_ok && mps_ok && replay_ok && browser_ok )) && [[ -n "$s44_run" ]]; then
    shown_port=${port:-$("$python" -c 'import json, sys
print(json.load(open(sys.argv[1], encoding="ascii"))["viewer"]["port"])' configs/integration/live_gui.json 2>/dev/null)}
    note "The demonstration in two operations with the page attached, on the controls of $(basename -- "$s44_run"), with" \
        "configs/integration/live_gui.json: the recorded streams through the page server first, then the pass in the" \
        "operation test, the loops of the operation continuous, the arms of the impact case and the screens."
    if [[ "$viewers" == browser ]]; then
        note "HAND  Now, on a second machine: start 'ssh -N -L $shown_port:127.0.0.1:$shown_port $(hostname)' and keep it" \
            "running. The gate plays two recorded streams first. When a line below says that a deployment waits for a" \
            "page, open http://127.0.0.1:$shown_port/?viewer=remote in a browser on that machine, once, and leave it open" \
            "until the gate ends: it attaches by itself to every later deployment. Close every page of this gate on" \
            "this host, and quit its browser if nothing else needs it: a browser that is open on this host is a graphics" \
            "client of the GPU in every arm, and the arms then cannot show what the one on this host adds. The gate says" \
            "when to open a page here, and when to close it. A deployment waits ${viewer_wait:-600} s for its browser" \
            "and deploys nothing without one."
    fi
    # The lines that ask for a hand and the lines of a deployment that waits are shown as they come.
    "$python" tests/integration/live_gui.py --config configs/integration/live_gui.json --s44-run "$s44_run" \
        --core-build "$core_dir" ${loops:+--loops "$loops"} --png "$png" --viewers "$viewers" \
        ${viewer_wait:+--viewer-wait "$viewer_wait"} ${local_browser:+--local-browser "$local_browser"} \
        ${port:+--port "$port"} --output-dir "$run_dir/live_gui" 2>&1 \
        | tee "$run_dir/live-gui.log" | grep --line-buffered -E '^(live_gui: HAND|run_demo: page: )'
    status=${PIPESTATUS[0]}
    out="$run_dir/live_gui"
    graded=$(grep -cE '^(PASS|FAIL)  ' "$out/grade.txt" 2>/dev/null)
    graded=${graded:-0}
    grep -E '^(PASS|FAIL|NOTE)  ' "$out/grade.txt" 2>/dev/null | tee -a "$summary"
    if grep -qE '^FAIL  ' "$out/grade.txt" 2>/dev/null; then failed=1; fi
    counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] >= 1 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed" and grade["rehearsal"] is False \
    and grade["viewers"] == "browser" and grade["pictures"] == "required" \
    and grade["operations"] == ["test", "continuous"] and all(status == 0 for status in grade["exit_statuses"].values())
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s, operations %s, viewers %s, pictures %s, settings "
      "of the page server %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"].split(":")[0], " then ".join(grade["operations"]) or "none", grade["viewers"],
         grade["pictures"], grade["page_status"]))
sys.exit(0 if ok else 1)' "$out/grade.json" 2> "$run_dir/grade-read.log")
    counted=$?
    if (( status == 0 && counted == 0 && graded > 0 )); then
        grade_ok=1
        pass "S4.5 integration grade: $counts (live_gui/grade.json)"
    elif (( graded == 0 )); then
        fail "S4.5 integration driver produced no graded checks (see live-gui.log)"
        detail "$run_dir/live-gui.log"
    else
        fail "S4.5 integration grade: ${counts:-unreadable}, driver exit status $status (live_gui/grade.json)"
    fi

    # The records of the card, read here with the standard library alone. The gate requires that
    # both exist, that they are no rehearsal, that a browser on the second machine was attached to
    # the pass and to the loops and none on this host, that the frames each server sent are those
    # of its stream, that the server had no device, mapped no CUDA library and wrote no file, that
    # every arm of the impact case ran with the viewer it names, and that the screens hold every
    # scenario, a wrap and the table of verdicts. What the figures of the arms are is recorded and
    # decides nothing.
    record=$("$python" -c 'import json, os, sys
for name in ("live_gui.json", "gui_impact.json"):
    if not os.path.isfile(sys.argv[1] + "/" + name):
        sys.exit(name + " was not written. The driver writes gui_impact.json in its case impact and live_gui.json in its "
                 "last case, records, and both run only when the pass and the loops ran with their page attached: see "
                 "the first FAIL line of the driver above")
record = json.load(open(sys.argv[1] + "/live_gui.json", encoding="utf-8"))
impact = json.load(open(sys.argv[1] + "/gui_impact.json", encoding="utf-8"))
if record["rehearsal"] is not False or impact["rehearsal"] is not False or record["load"]["scripted"] is not True:
    sys.exit("a record is that of a rehearsal, or names no scripted load")
if record["viewers"]["kind"] != "browser" or impact["viewers"]["kind"] != "browser":
    sys.exit("the viewers of a record are stand-ins and no browser")
if set(record["deployments"]) != {"test", "continuous"}:
    sys.exit("the record does not hold the pass and the loops")
for key, item in sorted(record["deployments"].items()):
    page, server, shown = item["page"], item["server"], item["shown"]
    if item["exit_status"] != 0:
        sys.exit("the deployment %s did not end with status 0" % key)
    if page["server"] is not True or page["attached"] is not True or page["viewers"] != ["remote"] \
            or page["loopback"] is not True:
        sys.exit("the manifest of %s does not record a page that was attached from the second machine alone, on a "
                 "server bound to this host" % key)
    if shown["chain"]["equal"] is not True or server["ended"] is not True:
        sys.exit("the frames that the server of %s sent are not those that its stream gives, or it did not send the "
                 "last one" % key)
    if shown["null_frames"] or shown["empty_frames"] or shown["unmarked"]:
        sys.exit("a frame of %s behind the first visit prints n/a or holds an empty panel, or a wrap is not marked" % key)
    process = server["process"]
    if process["cuda_visible_devices"] != "" or process["maps_cuda"] is not False or server["files_written"] != []:
        sys.exit("the page server of %s had a visible device, maps a CUDA library or wrote a file" % key)
found = record["inventory"]["processes"]
for key, item in sorted(found.items()):
    if item["pid"] in item["clients"] + item["compute"] + item["launched"] + item["sampled_clients"]:
        sys.exit("the page server of %s is in an inventory of a launch" % key)
arms = impact["arms"]
if set(arms) != {"page_off", "page_remote", "page_local"} or any(not arm["runs"] for arm in arms.values()) \
        or impact["operation"] != "continuous" or impact["graded"] is not False:
    sys.exit("gui_impact.json does not hold the three arms under the operation continuous, recorded and not graded")
for run in impact["runs"]:
    viewers = run["page"]["viewers"] or []
    wanted = {"page_off": [], "page_remote": ["remote"], "page_local": ["local"]}[run["arm"]]
    if viewers != wanted or (run["arm"] == "page_off") != (run["page"]["server"] is False):
        sys.exit("%s ran with the viewers %s and not as its arm names" % (run["directory"], viewers))
screens = record["screens"]
loops, once = screens["continuous"], screens["test"]
if "wrap" not in loops["names"] or "verdicts" not in once["names"] or loops["pictures"] != len(loops["names"]) \
        or once["pictures"] != len(once["names"]) or len(loops["names"]) < 3:
    sys.exit("the screens do not hold every scenario, a wrap and the table of verdicts, each with its picture")
loop = record["deployments"]["continuous"]
cost = loop["server"]["process"]
tails = ", ".join("%s %d of %d windows over %g us and %d late" % (name, arms[name]["gap_windows"], arms[name]["windows"],
                                                                 impact["gap_us"], arms[name]["late_windows"])
                  for name in ("page_off", "page_remote", "page_local"))
print("live_gui.json and gui_impact.json hold the page of the pass and of the loops: %d and %d frames sent, each with "
      "the digest that its stream gives again; a browser on the second machine was attached to both, %d and %d "
      "attachment(s), and none on this host; behind the first visit none of %d frames of the loops prints n/a or holds "
      "an empty panel, through %d wrap(s); the page server %d used %.2f s of CPU in %.1f s, %.2f percent of one CPU, on "
      "the CPUs %s, with no visible device, and wrote no file; %d deployments of the three arms under the operation "
      "continuous, recorded and not graded: %s; %d and %d screens, each with its picture"
      % (record["deployments"]["test"]["shown"]["chain"]["emitted"], loop["shown"]["chain"]["emitted"],
         len(record["deployments"]["test"]["page"]["attachments"]), len(loop["page"]["attachments"]),
         loop["shown"]["behind_first_visit"], loop["shown"]["wraps"], loop["server"]["pid"], cost["cpu_s"],
         cost["wall_s"], 100.0 * cost["cpu_share"], ",".join(str(cpu) for cpu in cost["cpus"]), len(impact["runs"]),
         tails, len(loops["names"]), len(once["names"])))' "$out" \
        2> "$run_dir/records-read.log")
    if [[ -n "$record" ]]; then
        pass "S4.5 records: $record"
    else
        fail "S4.5 records: live_gui.json or gui_impact.json is missing, that of a rehearsal or of stand-ins, names a" \
            "viewer that was not where its deployment says, frames that are not those of their stream, a page server on" \
            "the GPU or one that wrote a file, an arm that did not run as it is named, or a screen without its picture" \
            "(see records-read.log)"
        detail "$run_dir/records-read.log"
    fi

    # A third reader, with tools that are neither the page nor the driver: wc, grep, sha256sum, cmp
    # and od, on the stream and the server log of the continuous deployment and on its screens.
    stream="$out/continuous/kpi.jsonl"
    log="$out/continuous/gui.log"
    index="$out/screens/continuous/screens.json"
    if [[ -f "$stream" && -f "$log" && -f "$index" ]]; then
        lines=$(grep -c '' "$stream" 2> "$run_dir/recovered.log")
        read_by=$(grep -E '"event": ?"ended"' "$log" | tail -n 1 | sed -n 's/.*"read": \([0-9][0-9]*\).*/\1/p')
        attached=$(grep -cE '"event": ?"attached"' "$log" 2>> "$run_dir/recovered.log")
        sum=$(sha256sum "$stream" | awk '{print $1}')
        named=$(grep -cF "\"stream_sha256\": \"$sum\"" "$index" 2>> "$run_dir/recovered.log")
        pages=$(ls "$out"/screens/continuous/*.html 2>/dev/null | wc -l)
        pictures=0
        for picture in "$out"/screens/continuous/*.png; do
            [[ -f "$picture" ]] || continue
            if [[ "$(head -c 8 "$picture" | od -An -tx1 | tr -d ' \n')" == 89504e470d0a1a0a ]]; then
                pictures=$((pictures + 1))
            fi
        done
        # One page is written again from the stream, as a user writes it, and compared byte by byte.
        # The index is written with sorted names: the record of a screen stands a few lines behind its name.
        seq=$(grep -A 10 -F '"name": "wrap"' "$index" | sed -n 's/.*"seq": \([0-9][0-9]*\).*/\1/p' | head -n 1)
        again=1
        if [[ -n "$seq" ]] && "$python" scripts/serve_gui.py --live "$out/continuous" --snapshot "$seq" \
                --output "$run_dir/wrap-again.html" >> "$run_dir/recovered.log" 2>&1 \
            && cmp -s "$run_dir/wrap-again.html" "$out/screens/continuous/wrap.html"; then
            again=0
        fi
        if (( ${lines:-0} > 1 && ${read_by:-0} == lines && ${attached:-0} >= 1 && ${named:-0} == 1 && pages >= 3 \
                && pictures == pages && again == 0 )); then
            pass "S4.5 a third reader, with wc, grep, sha256sum, od and cmp: continuous/kpi.jsonl holds $lines lines and" \
                "the last word of the page server in gui.log says that it read $read_by records; $attached line(s) of" \
                "gui.log record a viewer that attached; the SHA-256 of the stream is the one that screens.json names;" \
                "$pages pages of the screens each have a picture that begins as a PNG file does; and python" \
                "scripts/serve_gui.py --live DIR --snapshot $seq wrote the page of the wrap again with the same bytes" \
                "(wrap-again.html)"
        else
            fail "S4.5 a third reader: the stream holds ${lines:-0} lines and the server read ${read_by:-none}, ${attached:-0}" \
                "viewer(s) attached, the index names the stream ${named:-0} time(s), $pictures of $pages pages have a" \
                "picture, or the page of the wrap is not written again with the same bytes (see recovered.log)"
            detail "$run_dir/recovered.log"
        fi
    else
        fail "S4.5 a third reader: the continuous deployment holds no kpi.jsonl, no gui.log or no screens"
    fi

    # Every count on the page is in the stream, and every count of the stream is in the raw events:
    # the check of Sprint 4.4, on the stream that the page of this gate showed.
    if [[ -f "$stream" ]] && PYTHONPATH=src "$python" -m ocudu_cuda_isac.telemetry --run-dir "$out/continuous" --verify \
            > "$run_dir/verify.txt" 2> "$run_dir/verify.log"; then
        pass "S4.5 verify: python -m ocudu_cuda_isac.telemetry --run-dir DIR --verify finds every count of every" \
            "scorecard in the stream that the page showed: $(sed -n '2p' "$run_dir/verify.txt")" \
            "$(sed -n '3p' "$run_dir/verify.txt") (verify.txt)"
    else
        fail "S4.5 verify: python -m ocudu_cuda_isac.telemetry --verify did not find the counts of the scorecards in the" \
            "stream of the continuous deployment (see verify.txt, verify.log)"
        detail "$run_dir/verify.txt"
        detail "$run_dir/verify.log"
    fi

    # The control is evidence of another sprint: this gate reads it and writes nothing into it.
    listing "$control" > "$run_dir/control-after.txt"
    if cmp -s "$run_dir/control-before.txt" "$run_dir/control-after.txt"; then
        pass "S4.5 control unchanged: the $(wc -l < "$run_dir/control-after.txt") files of the Sprint 4.4 run have the" \
            "names, sizes and modification times they had before the gate (control-before.txt, control-after.txt)"
    else
        fail "S4.5 control unchanged: a file of the Sprint 4.4 run was added, removed or written (diff" \
            "control-before.txt control-after.txt)"
    fi
else
    note "SKIP  S4.5 integration driver, records, third reader and verify: no adapter, no core, no listing of the GPU, no" \
        "control, no frames of the accepted stream or no browser that draws a picture"
fi

# A deployment ends the MPS daemon that it started. One that answered before the gate is left.
if (( mps_ok )); then
    "$python" scripts/run_m1.py mps status > "$run_dir/mps-after.json" 2> "$run_dir/mps-after.log"
    if grep -q '"alive": true' "$run_dir/mps-after.json" 2>/dev/null \
            && ! grep -q '"alive": true' "$run_dir/mps-before.json" 2>/dev/null; then
        note "NOTE  S4.5 an MPS control daemon still answers on build/mps/pipe: end it with 'make mps-stop'"
    fi
fi
step "S4.5 sources at the locked revisions after the runs (sources-after.txt)" sources-after.txt \
    "$python" scripts/check_pins.py --worktrees

note "Evidence: $run_dir"
if (( failed || ! grade_ok )); then
    note "Sprint 4.5: NOT ACCEPTED on this host"
    exit 1
fi
note "Sprint 4.5: ACCEPTED on this DGX Spark. One static page, gui/index.html, shows a deployment in both operations" \
    "from a server that is a process of its own, no MPS client and no GPU compute process, outside the PHY CPU set, bound" \
    "to this host: it read kpi.jsonl of the pass and of the loops, which no timed process writes, sent one frame per" \
    "record at 10 per second at most, and wrote no file. The frames that it sent are those that the stream gives again," \
    "so every number on the page can be made again from kpi.jsonl, and every count of that stream is in the scorecards" \
    "of its visits. A browser on a second machine was attached to both deployments, and the manifest of each records" \
    "it. Behind the first visit no frame of the loops prints n/a or holds an empty panel, across every wrap, and the" \
    "pass ends on its table of verdicts. The page of every scenario, of a wrap and of the table of verdicts is archived" \
    "with a picture and with the stream that writes it again, and gui_impact.json holds the page off, remote and local" \
    "under the operation continuous. What is graded is that the page shows what the stream holds and that its server" \
    "stays off the GPU and out of the deployment: the page is derived, no latency and no detection rate is graded from" \
    "it, and the settings of its server are proposed. Next: S4.6, which calibrates on this deployment; and then the" \
    "graded showing on the held-out episodes, which closes S4.3."
