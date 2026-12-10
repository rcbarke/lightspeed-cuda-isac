#!/usr/bin/env bash
# The lean gate of one step of the workshop paper, I-01 to I-17 (docs/dev/DEVELOPMENT_INFOCOM_WS.md).
# Implementation index I-01 builds it once. Every later step calls it with its own unit modules,
# build and driver, which it names in one file: experiments/infocom_ws/gates/i<NN>.json.
#
# A gate tests what its patch can have changed, and nothing else (2026-12-09):
#   static    the tree against the record of the demonstration, and the sort of what the check
#             named, taken as the gate of Sprint 5.1 holds it: which changed files owe the tests
#             of the demonstration, and which do not. What is owed is said, and not run.
#   unit      the unit modules of the step alone, through scripts/run_tests.py --suite twin
#             --module, with tests/test_plan_documents.py where the patch touches a document.
#   build     only what the step added, with the tests of that build.
#   driver    on the hardware, with the smallest configuration that closes the step, into a new
#             directory. It refuses to overwrite a run.
#   built     the guard's check of the builds, only where a native tree gained a file.
#   deployed  the guard's deployment of the demonstration, only where the patch touched a native
#             tree, a build list, a shared tool or the host.
#   summary   summary.txt in the run directory, at most 80 lines: the verdict, every count with
#             its denominator, every refusal and every blocked cell. It is what is sent back.
#             gate.txt beside it holds every line in full, and gate.json the same for a program.
#
# It does not run the whole twin suite: that runs when a stage of the document ends, and in the
# hosted workflow on every push. It does not run the demonstration suite (decided 2026-12-10,
# after the gate of I-05 ran it for 26 minutes on a file of another patch): where the sort says
# that the suite is owed, the gate says so in a NOTE line and accepts the step on its own lines.
# The suite, 25 minutes without a GPU, is run where it is asked for: with --demo-check, which
# make accept-i<NN>-d passes, the gate runs it where the sort says it is owed and fails where it
# fails, and make test-demo runs it alone. It does not rehearse a driver on doubles: a driver
# has a mode --plan that resolves its configuration, its registry entries and its inputs by hash
# and launches nothing, and the unit gate of its step runs that mode.
#
# With --check it is the quick check beside the gate and never an acceptance: static, the unit
# modules, the build and the driver, first with --plan and then on its smallest launch. Neither
# suite, no sort, no check of the builds and no deployment. make check-i<NN> runs it.
set -uo pipefail
usage() {
    echo "Usage: bash scripts/ws_gate.sh --step i<NN> [--check] [--demo-check] [--run-dir DIR] [--jobs N]"
    echo "                               [--driver-args \"ARGUMENTS\"]"
    echo "The lean gate of a step of the workshop paper: make accept-i<NN>. The step names its unit modules, its"
    echo "build and its driver in experiments/infocom_ws/gates/i<NN>.json. Evidence goes to a new directory,"
    echo "results/runs/i<NN>-<host>-<time>, and summary.txt in it is what is sent back: at most 80 lines."
    echo "--check runs the quick check beside the gate: make check-i<NN>. It accepts nothing, and its evidence goes"
    echo "to results/runs/i<NN>-check-<host>-<time>."
    echo "The demonstration suite is not run by this gate: 25 minutes, without a GPU. Where the static check says"
    echo "that it is owed, the gate says so in a NOTE line and accepts the step on its own lines."
    echo "--demo-check runs it here where it is owed for a file that a deployment runs or that its tests are, and"
    echo "the gate then fails where the suite fails: make accept-i<NN>-d. 'make test-demo' runs the suite alone."
    echo "--driver-args passes further arguments to the driver of the step, as one quoted word."
}
step=""
check=0
run_dir=""
jobs=""
demo_check=0
driver_args=""
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --check) check=1; shift ;;
        --step)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            step=$2; shift 2 ;;
        --run-dir)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            run_dir=$2; shift 2 ;;
        --jobs)
            if (( $# < 2 )) || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
            jobs=$2; shift 2 ;;
        --driver-args)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            driver_args=$2; shift 2 ;;
        --demo-check) demo_check=1; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done
if (( check && demo_check )); then
    echo "ws_gate: --demo-check belongs to an acceptance: a quick check runs no suite. Run: make accept-i<NN>-d" >&2
    exit 2
fi
# A step is named i01 or I-01. Its files are named by the first form.
step=$(echo "$step" | tr 'A-Z' 'a-z' | tr -d '-')
if ! [[ "$step" =~ ^i[0-9][0-9]$ ]]; then
    echo "ws_gate: name the step with --step i<NN>, I-01 to I-17: make accept-i01" >&2
    exit 2
fi
index="I-${step:1}"
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/isac/bin/python"
if [[ ! -x "$python" ]]; then
    echo "ws_gate: $python is missing. Run 'make env' first." >&2
    exit 2
fi
manifest="experiments/infocom_ws/gates/$step.json"
if [[ ! -f "$manifest" ]]; then
    echo "ws_gate: the step $index has no gate: $manifest does not exist. A step is built with the file that names" \
        "its unit modules, its build and its driver." >&2
    exit 2
fi
# field NAME: one value of the gate file of the step, or nothing where it holds none. A list is one item per line.
field() {
    "$python" -c 'import json, sys
value = json.load(open(sys.argv[1], encoding="ascii"))
for key in sys.argv[2].split("."):
    value = value.get(key) if isinstance(value, dict) else None
if isinstance(value, bool):
    print(int(value))
elif isinstance(value, list):
    for item in value:
        print(json.dumps(item) if isinstance(item, (dict, list)) else str(item))
elif value is not None:
    print(value)' "$manifest" "$1"
}
# The gate file is read once, before anything is written: a file that names a module, a driver or a
# configuration that the tree does not hold closes nothing.
problem=$("$python" -c 'import json, os, re, sys
path, index = sys.argv[1], sys.argv[2]
try:
    gate = json.load(open(path, encoding="ascii"))
except (OSError, ValueError) as error:
    sys.exit("it cannot be read: %s" % error)
if not isinstance(gate, dict) or gate.get("schema") != "ws-gate/v1" or gate.get("index") != index:
    sys.exit("it is no ws-gate/v1 object of the step %s" % index)
for name in ("selector", "title", "accepts", "closes"):
    if not isinstance(gate.get(name), str) or not gate[name].strip():
        sys.exit("it names no %s" % name)
if gate["accepts"] not in ("ACCEPTED", "BUILD ACCEPTED"):
    sys.exit("a step is ACCEPTED or BUILD ACCEPTED")
for name in ("documents", "built", "deployed"):
    if not isinstance(gate.get(name), bool):
        sys.exit("%s is true or false" % name)
unit = gate.get("unit")
if not isinstance(unit, list) or not unit or any(not isinstance(item, str) for item in unit) or len(set(unit)) != len(unit):
    sys.exit("it names the unit modules of the step, each once")
missing = [item for item in unit if not os.path.isfile(item)]
if missing:
    sys.exit("the unit module %s is not in this tree" % missing[0])
builds = gate.get("build")
if not isinstance(builds, list):
    sys.exit("build is a list, empty where the step builds nothing")
for item in builds:
    if not isinstance(item, dict) or not isinstance(item.get("label"), str) or not isinstance(item.get("command"), list) \
            or not item["command"] or any(not isinstance(word, str) for word in item["command"]) \
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", str(item.get("log", ""))):
        sys.exit("a build names its label, its command as a list of words and a short name for its log")
driver = gate.get("driver")
if driver is not None:
    if not isinstance(driver, dict) or not isinstance(driver.get("holds_host"), bool):
        sys.exit("the driver says whether it holds the host")
    for name in ("script", "config"):
        if not isinstance(driver.get(name), str) or not os.path.isfile(driver[name]):
            sys.exit("the %s of the driver, %r, is not in this tree" % (name, driver.get(name)))
    if driver.get("check_config") is not None and not os.path.isfile(str(driver["check_config"])):
        sys.exit("the configuration of the quick check, %r, is not in this tree" % driver["check_config"])
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", str(driver.get("output", ""))):
        sys.exit("the driver names the directory of its output inside the run")
if (gate["built"] or gate["deployed"]) and not (driver or {}).get("holds_host") and not builds:
    sys.exit("a step that asks for the checks built or deployed builds or launches something")' "$manifest" "$index" 2>&1)
if [[ -n "$problem" ]]; then
    echo "ws_gate: the gate file $manifest is refused: $problem" >&2
    exit 2
fi
selector=$(field selector)
title=$(field title)
accepts=$(field accepts)
closes=$(field closes)
documents=$(field documents)
want_built=$(field built)
want_deployed=$(field deployed)
driver_script=$(field driver.script)
driver_config=$(field driver.config)
driver_check_config=$(field driver.check_config)
driver_output=$(field driver.output)
holds_host=$(field driver.holds_host)
holds_host=${holds_host:-0}
mapfile -t unit_modules < <(field unit)
mapfile -t builds < <(field build)
if (( documents )); then unit_modules+=("tests/test_plan_documents.py"); fi
if (( ${#builds[@]} )); then holds_host=1; fi
if [[ -z "$run_dir" ]]; then
    if (( check )); then
        run_dir="results/runs/$step-check-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
    else
        run_dir="results/runs/$step-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
    fi
fi
if [[ -e "$run_dir" ]]; then
    echo "ws_gate: $run_dir already exists. Evidence is never overwritten." >&2
    exit 2
fi
mkdir -p -- "$run_dir" || exit 2
run_dir=$(cd -- "$run_dir" && pwd)
run_id=$(basename -- "$run_dir")
lines="$run_dir/gate.txt"
summary="$run_dir/summary.txt"
failed=0
held=0
finished=0
verdict="the gate did not end"
began=$(date -u +%Y-%m-%dT%H:%M:%SZ)
note() { echo "$*" | tee -a "$lines"; }
pass() { note "PASS  $*"; }
fail() { note "FAIL  $*"; failed=1; }
# detail FILE: show the end of a failed gate's output under its FAIL line, on screen and in the lines of the gate.
detail() {
    [[ -s "$1" ]] || return 0
    grep -v '^[[:space:]]*$' "$1" | tail -n 5 | cut -c 1-300 | sed 's/^/      /' | tee -a "$lines"
}
# tests LABEL LOG COMMAND...: run a unittest command. An empty run cannot close a gate, and neither can a
# run that skipped a test: a unit module of a step skips nothing on the host that accepts it.
tests() {
    local label=$1 log=$2 status ran verdict_line skipped
    shift 2
    "$@" > "$run_dir/$log" 2>&1
    status=$?
    ran=$(grep -E '^Ran [0-9]+ tests? in ' "$run_dir/$log" | tail -n 1 | awk '{print $2}')
    verdict_line=$(grep -E '^(OK|FAILED)' "$run_dir/$log" | tail -n 1)
    skipped=$(echo "$verdict_line" | sed -n 's/.*skipped=\([0-9][0-9]*\).*/\1/p')
    ran=${ran:-0}
    skipped=${skipped:-0}
    if (( status != 0 )) || [[ "$verdict_line" != OK* ]]; then
        fail "$label ($ran ran; see $log)"
        grep -E '^(FAIL|ERROR): ' "$run_dir/$log" | head -n 10 | cut -c 1-300 | sed 's/^/      /' | tee -a "$lines"
    elif (( ran == 0 )); then
        fail "$label (none ran)"
    elif (( skipped > 0 )); then
        fail "$label ($ran ran, $skipped skipped: a unit module of a step skips nothing on the host that accepts it;" \
            "see $log)"
    else
        pass "$label ($ran ran, $skipped skipped)"
    fi
}
# guard CHECK LOG ARGUMENTS...: one check of the guard of the demonstration. Its lines are copied here.
guard() {
    local name=$1 log=$2 status
    shift 2
    "$python" scripts/demo_guard.py "$name" "$@" > "$run_dir/$log" 2>&1
    status=$?
    grep -E '^(PASS|FAIL|NOTE)  ' "$run_dir/$log" | tee -a "$lines"
    if (( status != 0 )) || grep -qE '^FAIL  ' "$run_dir/$log"; then
        failed=1
        if ! grep -qE '^FAIL  ' "$run_dir/$log"; then
            fail "$index guard of the demonstration: $name ended with status $status (see $log)"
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
# The summary is cut from the lines of the gate when it ends, however it ends: at most 80 lines. A FAIL
# line is kept before any other, and the lines that did not fit are counted and stay in gate.txt.
finish() {
    release
    "$python" -c 'import json, sys
lines_file, summary_file, record_file, step, mode, verdict, began, run = sys.argv[1:9]
try:
    lines = [line.rstrip("\n") for line in open(lines_file, encoding="utf-8", errors="replace")]
except OSError:
    lines = []
LIMIT, WIDTH = 80, 600
kinds = ("PASS", "FAIL", "NOTE", "SKIP")
def kind(line):
    return line[:4] if line[:4] in kinds and line[4:6] == "  " else None
def cut(line):
    return line if len(line) <= WIDTH else line[:WIDTH - 22] + " ... (whole: gate.txt)"
entries, other = [], []
for line in lines:
    if kind(line):
        entries.append([kind(line), len(entries), [line]])
    elif line.startswith("      ") and entries:
        entries[-1][2].append(line)
    else:
        other.append(line)
graded = [entry[2][0] for entry in entries]
head, tail = other[:2], other[2:][-3:]
room = LIMIT - len(head) - len(tail) - 1
kept, used, left = [], 0, 0
for wanted in ("FAIL", "NOTE", "SKIP", "PASS"):
    for entry in entries:
        if entry[0] == wanted:
            if used + len(entry[2]) <= room:
                kept.append(entry)
                used += len(entry[2])
            else:
                left += len(entry[2])
made = [cut(line) for line in head]
for entry in sorted(kept, key=lambda entry: entry[1]):
    made += [cut(line) for line in entry[2]]
if left:
    made.append("NOTE  %d more line(s) of this gate did not fit the %d lines of a summary: they are in gate.txt" % (left, LIMIT))
made += [cut(line) for line in tail]
open(summary_file, "w", encoding="ascii", errors="backslashreplace").write("\n".join(made[:LIMIT]) + "\n")
counts = {name: sum(kind(line) == name for line in graded) for name in kinds}
json.dump({"schema": "ws-gate-run/v1", "step": step, "mode": mode, "run_id": run, "began_utc": began, "verdict": verdict,
           "counts": counts, "lines": graded, "summary_lines": len(made[:LIMIT])},
          open(record_file, "w", encoding="ascii"), indent=2, sort_keys=True)' \
        "$lines" "$summary" "$run_dir/gate.json" "$index" "$( (( check )) && echo check || echo accept )" "$verdict" \
        "$began" "$run_id" 2> "$run_dir/summary-error.log" || echo "ws_gate: the summary could not be written (summary-error.log)" >&2
    [[ -s "$run_dir/summary-error.log" ]] || rm -f "$run_dir/summary-error.log"
    finished=1
}
trap 'if (( ! finished )); then finish; fi' EXIT
# The tools must be found the way an activated shell finds them.
venv_bin="$PWD/isac/bin"
export VIRTUAL_ENV="$PWD/isac"
export PATH="$venv_bin:$PATH"

if (( check )); then
    note "Workshop step $index quick check on $(hostname), $began: $title"
    note "NOTE  This is no acceptance: no suite runs, the demonstration is neither checked as built nor deployed. The gate" \
        "is: make accept-$step"
else
    note "Workshop step $index acceptance on $(hostname), $began: $title"
fi
if [[ -e .git ]]; then
    note "commit $(git rev-parse HEAD)"
    git status --short > "$run_dir/git-status.txt" 2>&1
    if [[ ! -s "$run_dir/git-status.txt" ]]; then
        pass "committed tree"
    elif (( check )); then
        note "NOTE  the tree holds uncommitted changes (git-status.txt): a quick check runs on them, an acceptance does not"
    else
        fail "committed tree (uncommitted changes are listed in git-status.txt)"
    fi
else
    note "source export without Git metadata"
fi

# The guard first: the tree against the record of the demonstration.
guard static static.txt --record "$run_dir/static.json"

# The demonstration suite. The static check above said which watched files have other bytes than
# at the last pass of the suite on this host. They are sorted by the step that the gate of Sprint
# 5.1 holds, taken as it is: tests/test_ws_gate.py compares the two.
if (( check )); then
    note "SKIP  $index demonstration suite: not run by a quick check"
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
        pass "$index demonstration suite: $owed"
    elif (( owed_status == 3 )); then
        note "NOTE  $index demonstration suite: $owed"
        if (( ! want_built )); then
            note "NOTE  $index adds no file to a native tree: the files named above were rebuilt and checked by the gate" \
                "of the step that added them, and this gate rebuilds nothing"
        fi
    elif (( owed_status == 1 && demo_check )); then
        note "The demonstration suite is $owed. Running it, as --demo-check asks: about 25 minutes, without a GPU."
        tests "$index demonstration suite, owed and run here: make test-demo" demo-suite.log \
            env PYTHONPATH=src "$python" scripts/run_tests.py --suite demo
    elif (( owed_status == 1 )); then
        # Owed, and not run: the suite is run where it is asked for, and this gate accepts the step on its own lines.
        note "NOTE  $index demonstration suite: $owed. This gate does not run it, and it stays owed in the words of" \
            "the guard: 25 minutes without a GPU, where it is asked for, with make accept-$step-d or make test-demo"
    else
        fail "$index demonstration suite: ${owed:-its state could not be read} (see demo-suite-state.log)"
    fi
fi

# The unit modules of the step alone, loaded as the twin suite loads them.
module_args=()
for module in "${unit_modules[@]}"; do module_args+=(--module "$module"); done
tests "$index unit modules, ${#unit_modules[@]} of the twin suite: ${unit_modules[*]}" unit.log \
    env PYTHONPATH=src "$python" scripts/run_tests.py --suite twin "${module_args[@]}"

# The host is taken where the step builds or launches on it, as rule G5 asks of every launcher of the study.
proceed=1
if (( holds_host )); then
    if "$python" scripts/demo_guard.py lock --hold "$run_id" --pid $$ > "$run_dir/lock.log" 2>&1; then
        held=1
        pass "$index host: free, and held by $run_id while it builds and launches (lock.log)"
    else
        grep -E '^(PASS|FAIL|NOTE)  ' "$run_dir/lock.log" | tee -a "$lines"
        fail "$index host: not free: a deployment of the demonstration, an MPS client or another run of the study holds it"
        proceed=0
    fi
fi

# Only what the step added, with the tests of that build.
if (( proceed )); then
    for build in ${builds[@]+"${builds[@]}"}; do
        label=$("$python" -c 'import json, sys; print(json.loads(sys.argv[1])["label"])' "$build")
        log=$("$python" -c 'import json, sys; print(json.loads(sys.argv[1])["log"])' "$build")
        mapfile -t words < <("$python" -c 'import json, sys
for word in json.loads(sys.argv[1])["command"]:
    print(word.replace("{python}", sys.argv[2]).replace("{run_dir}", sys.argv[3]).replace("{jobs}", sys.argv[4]))' \
            "$build" "$python" "$run_dir" "${jobs:-}")
        if "${words[@]}" > "$run_dir/$log.log" 2>&1; then
            pass "$index build: $label ($log.log)"
        else
            fail "$index build: $label (see $log.log)"
            detail "$run_dir/$log.log"
            proceed=0
            break
        fi
    done
elif (( ${#builds[@]} )); then
    note "SKIP  $index builds: the host is not free"
fi

# The guard after the builds: the tools of the demonstration have the bytes of the record.
if (( want_built && ! check && proceed )); then
    guard built built.txt --record "$run_dir/built.json"
elif (( want_built && check )); then
    note "SKIP  $index the guard's check of the builds: not run by a quick check"
fi

# The driver of the step. A quick check resolves its plan first and launches nothing in that mode.
grade_ok=0
if [[ -z "$driver_script" ]]; then
    grade_ok=1
    note "NOTE  $index has no driver: its unit modules and its builds close it"
elif (( ! proceed )); then
    note "SKIP  $index driver: a build failed or the host is not free"
else
    config=$driver_config
    if (( check )) && [[ -n "$driver_check_config" ]]; then config=$driver_check_config; fi
    extra=()
    if [[ -n "$driver_args" ]]; then read -r -a extra <<< "$driver_args"; fi
    planned=1
    if (( check )); then
        if "$python" "$driver_script" --config "$config" --plan ${extra[@]+"${extra[@]}"} > "$run_dir/plan.log" 2>&1; then
            pass "$index driver plan: $driver_script --plan resolved its configuration, its registry entries and its" \
                "inputs, and launched nothing (plan.log)"
        else
            fail "$index driver plan: $driver_script --plan did not resolve (see plan.log)"
            detail "$run_dir/plan.log"
            planned=0
        fi
    fi
    if (( planned )); then
        note "Running the driver of $index on $config."
        "$python" "$driver_script" --config "$config" --output-dir "$run_dir/$driver_output" ${extra[@]+"${extra[@]}"} \
            > "$run_dir/driver.log" 2>&1
        status=$?
        grade="$run_dir/$driver_output/grade.txt"
        # The lines of the grade are shown whatever bytes the file holds. A grade that held one NUL byte, in
        # what a tool of the vendor had printed, was a binary file to grep: its count was read and none of its
        # lines was shown (the gate of I-05, 2026-12-10). The file is read as text, and a byte that is no
        # printable text is left out of the lines and counted in a NOTE.
        graded=$(LC_ALL=C grep -acE '^(PASS|FAIL)  ' "$grade" 2>/dev/null)
        graded=${graded:-0}
        LC_ALL=C grep -aE '^(PASS|FAIL|NOTE)  ' "$grade" 2>/dev/null | LC_ALL=C tr -cd '\11\12\40-\176' | tee -a "$lines"
        odd=0
        if [[ -f "$grade" ]]; then odd=$(LC_ALL=C tr -d '\11\12\40-\176' < "$grade" | wc -c); fi
        if (( odd > 0 )); then
            note "NOTE  $index the grade of the driver holds $odd byte(s) that are no printable text: they are left out" \
                "of the lines above ($driver_output/grade.txt)"
        fi
        if LC_ALL=C grep -aqE '^FAIL  ' "$grade" 2>/dev/null; then failed=1; fi
        counts=$("$python" -c 'import json, sys
grade = json.load(open(sys.argv[1], encoding="utf-8"))
ok = grade["judgment"] == "pass" and grade["cases"] >= 1 and grade["cases_passed"] == grade["cases"] \
    and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed"
print("%d of %d cases, %d of %d checks, judgment %s, hardware gate %s"
      % (grade["cases_passed"], grade["cases"], grade["checks_passed"], grade["checks"], grade["judgment"],
         grade["hardware_gate"]))
sys.exit(0 if ok else 1)' "$run_dir/$driver_output/grade.json" 2> "$run_dir/grade-read.log")
        counted=$?
        if (( status == 0 && counted == 0 && graded > 0 )); then
            grade_ok=1
            pass "$index integration grade: $counts ($driver_output/grade.json)"
        elif (( graded == 0 )); then
            fail "$index integration driver produced no graded checks (see driver.log)"
            detail "$run_dir/driver.log"
        else
            fail "$index integration grade: ${counts:-unreadable}, driver exit status $status ($driver_output/grade.json)"
        fi
    fi
fi

# The host is given back. Where the patch touched a native tree, a build list, a shared tool or the
# host, the guard deploys the demonstration once: it is what it was.
release
if (( want_deployed && ! check )); then
    guard deployed deployed.txt --run-dir "$run_dir/guard-deployed" --record "$run_dir/deployed.json"
elif (( want_deployed )); then
    note "SKIP  $index the guard's deployment of the demonstration: not run by a quick check"
fi

note "Evidence: $run_dir"
note "Send back: $summary"
if (( check )); then
    if (( failed || ! grade_ok )); then
        verdict="quick check failed"
        note "Workshop step $index quick check: FAILED. The lines above name the file and the reason."
        finish
        exit 1
    fi
    verdict="quick check passed, no acceptance"
    note "Workshop step $index quick check: passed without a failure. NOT AN ACCEPTANCE: run make accept-$step"
    finish
    exit 0
fi
if (( failed || ! grade_ok )); then
    verdict="NOT ACCEPTED"
    note "Workshop step $index: NOT ACCEPTED on this host"
    finish
    exit 1
fi
verdict=$accepts
note "Workshop step $index: $accepts on this host. $closes"
finish
exit 0
