#!/usr/bin/env bash
# Build what the demonstration deploys on this host, once. Every step is a target of the Makefile,
# and a step whose product is already there is skipped. It runs no acceptance gate.
#   ./build-demo.sh --help
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")"

python=isac/bin/python
check=0
force=0
only_inputs=0
jobs=()
built=()
inputs=""
found_run=""
hint=""

usage() {
    cat <<'EOF'
Usage: ./build-demo.sh [--check] [--force] [--jobs N]
       ./build-demo.sh --inputs

Build what the demonstration deploys on this host, with the targets of the Makefile.
A step whose product is already there is skipped, so a second call builds nothing.

  step          target of the Makefile    product
  environment   make env                  isac/, the Python environment of the checkout
  sources       make hydrate              the pinned submodules under ext/
  torch         make env-full             NumPy, PyTorch and Sionna in isac (about 6 GB)
  onnx          make core-env             ONNX, ONNX Runtime and pybind11 in isac
  receiver      make native-build-o3      build/ocudu-spark-o3, the patched CUDA receiver
  adapter       make adapter-build-o3     build/ocudu-adapter-o3
  sensing core  make core-build           build/sense-core, with TensorRT

Options:
  --check    Build nothing. Say what is there, and end with status 0 only when
             ./start-demo.sh can deploy.
  --force    Build the adapter and the sensing core again although they verify.
             The receiver is built only when it is missing or its patch series changed.
  --jobs N   Parallel jobs of the three native builds (default: those of the builders).
  --inputs   Build and check nothing else. Print the directory of the Sprint 3.6 run
             that a deployment replays, or say which recorded input is missing.

A deployment also replays three recorded inputs that no build makes: the accepted
Sprint 3.6 run with its TensorRT engine, the Sprint 3.5 run that it names (the frozen
model and its split) and the episode set that the split names under data/episodes.
This script runs no gate: it says whether the inputs are on the host, and which gates
measure them when they are not.

The gates that measure them close on a DGX Spark alone. A further host is handed the
frozen model and builds its own engine in its host chain (make host-chain). Where a
host holds no run of the Sprint 3.6 gate, the newest attempt of the gate sense-core
of its chain that holds the same files and the same verdict line is the run that a
deployment replays, and ./start-demo.sh names it to the runner.

A checkout whose directory was renamed or moved after it was built is refused until
'make relink' links its former path to it: what was built and recorded names that path.

Status: 0 ready to deploy, 1 a step failed or is not built, 2 usage,
        3 everything is built and a recorded input is missing.
        With --inputs: 0 the run was printed, 3 a recorded input is missing.

Environment: PYTHON is the base interpreter of a new isac (Python 3.12 or newer for
the pinned packages). PIP_CONSTRAINT replaces the constraints of environments/, and
an empty one lets pip resolve newer releases.
EOF
}

say() { echo "build-demo: $*"; }
row() { printf 'build-demo:   %-8s %-13s %s\n' "$1" "$2" "$3"; }
fail() {
    say "$*" >&2
    exit 1
}

while (( $# )); do
    case "$1" in
        --check) check=1 ;;
        --force) force=1 ;;
        --inputs) only_inputs=1 ;;
        --jobs)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { usage >&2; exit 2; }
            jobs=("JOBS=$2")
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
if (( check + force + only_inputs > 1 )) || (( only_inputs && ${#jobs[@]} )); then usage >&2; exit 2; fi

# A checkout that was renamed or moved after it was built: isac, the builds and the recorded inputs
# name the path they were made at. Nothing is built again for that: one link makes them resolve.
if ! moved=$("${PYTHON:-python3}" scripts/checkout_path.py 2>&1); then
    while IFS= read -r line; do say "$line" >&2; done <<< "$moved"
    fail "nothing was checked or built. After 'make relink', run this script again."
fi

# ---------------------------------------------------------------- what is there
have_environment() { [[ -x $python && -f isac/pyvenv.cfg ]]; }
have_sources() {
    local with=$python
    have_environment || with=${PYTHON:-python3}
    "$with" scripts/check_pins.py --worktrees > /dev/null 2>&1
}
have_torch() { have_environment && "$python" -c "import numpy, torch" > /dev/null 2>&1; }
have_onnx() { have_environment && "$python" -c "import onnx, onnxruntime, pybind11" > /dev/null 2>&1; }
# The build of the patched receiver, with the patch series of patches/ocudu as it is now.
have_receiver() {
    have_environment && "$python" -c 'import sys
sys.path.insert(0, "scripts")
import native_adapter
native_adapter.patched_receiver(native_adapter.DEFAULT_OCUDU_O3)' > /dev/null 2>&1
}
have_adapter() { have_environment && "$python" scripts/native_adapter.py verify --o3 > /dev/null 2>&1; }
# The sensing core verifies, runs on the device and holds the TensorRT backend that loads the engine.
have_core() {
    have_environment && "$python" scripts/native_core.py verify --build-dir build/sense-core 2> /dev/null \
        | "$python" -c 'import json, sys
receipt = json.load(sys.stdin)
sys.exit(0 if receipt["device"] == "cuda" and receipt["backends"]["tensorrt"] else 1)' > /dev/null 2>&1
}
# A run of Sprint 3.6 that a deployment can replay: the files that scripts/run_demo.py reads of it, and the
# verdict line that it reads by its text.
replayable() {
    [[ -f $1/summary.txt && -f $1/sense_core/grade.json && -f $1/sense_core/engine/engine/engine.json ]] \
        || return 1
    grep -q "Sprint 3.6: ACCEPTED on this DGX Spark" "$1/summary.txt" || return 1
    ! grep -q "^FAIL  " "$1/summary.txt"
}
# The recorded inputs. Sets $inputs to what was found or what is missing, and $found_run to the Sprint 3.6 run.
# A run of the gate is found as scripts/run_demo.py finds it. A host that holds none is a further host: the gate
# does not close on its GPU, and its engine was built by the gate sense-core of its host chain, whose newest
# attempt with the same files and the same verdict line is taken. The copy of the reference host that a carry
# holds under reference/ is never taken: its engine is of another GPU.
have_inputs() {
    local run s36="" s35 split episodes named number newest=-1
    found_run=""
    for run in results/runs/s36-*; do
        replayable "$run" || continue
        s36=$run
    done
    if [[ -z $s36 ]]; then
        for run in results/runs/*-chain-*/gates/sense-core.*; do
            number=${run##*.}
            [[ $number =~ ^[0-9]+$ ]] || continue
            (( 10#$number > newest )) || continue
            replayable "$run" || continue
            s36=$run
            newest=$((10#$number))
        done
    fi
    if [[ -z $s36 ]]; then
        inputs="no accepted Sprint 3.6 run with its engine under results/runs"
        return 1
    fi
    named=${s36##*/}
    if [[ $named != s36-* ]]; then
        run=${s36%/gates/*}
        named="the attempt $named of the host chain ${run##*/}"
    fi
    s35=$(sed -n 's/.*"s35_run": *"\([^"]*\)".*/\1/p' "$s36/sense_core/manifest.json" 2> /dev/null | head -n 1) || true
    if [[ -z $s35 || ! -d $s35 ]]; then
        inputs="$named names the Sprint 3.5 run '${s35:-none}', which is not on this host"
        return 1
    fi
    # The split of that run names the directory of every episode that a deployment replays.
    split=$s35/cusense_frontend/split.json
    [[ -f $split ]] || split=$s35/split.json
    episodes=$(sed -n 's/.*"directory": *"\([^"]*\)".*/\1/p' "$split" 2> /dev/null | head -n 1) || true
    if [[ -z $episodes || ! -d $episodes ]]; then
        inputs="${s35##*/} names the episodes of '${episodes:-no set}', which are not on this host"
        return 1
    fi
    episodes=${episodes%/episodes/*}
    inputs="$named, ${s35##*/} and the episode set ${episodes##*/}"
    found_run=$s36
}

environment="isac/ (make env)"
sources="the pinned submodules under ext/ (make hydrate)"
torch="NumPy and PyTorch in isac (make env-full)"
onnx="ONNX, ONNX Runtime and pybind11 in isac (make core-env)"
receiver="build/ocudu-spark-o3, the patched CUDA receiver (make native-build-o3)"
adapter="build/ocudu-adapter-o3 (make adapter-build-o3)"
core="build/sense-core with TensorRT (make core-build)"

explain_inputs() {
    say "Everything that a build makes is there, and a deployment has nothing to replay yet. The recorded"
    say "inputs are measured on this host by the gates of the sprints, which this script does not run:"
    say "  make accept-s3.5   the frozen location model, its split and the episode set that it names"
    say "  make accept-s3.6   the TensorRT engine of that model"
    say "Each gate needs the accepted runs before it. docs/dev/DEVELOPMENT_DEMO.md has the order."
    say "Those two gates close on a DGX Spark alone. A further host is handed the frozen model and builds"
    say "its own engine in its host chain, which this script does not run either: make host-chain, as"
    say "docs/interfaces/HOST_CHAIN.md says. The attempt of its gate sense-core that passed is then the"
    say "run that a deployment replays here, and no gate of a sprint is asked of that host."
}

# ---------------------------------------------------------------- --inputs: nothing is built or checked
if (( only_inputs )); then
    if have_inputs; then
        echo "$found_run"
        exit 0
    fi
    say "$inputs" >&2
    exit 3
fi

# ---------------------------------------------------------------- --check: nothing changes
if (( check )); then
    say "checkout $PWD"
    missing=0
    report() {
        if "$2"; then row ok "$1" "$3"; else row missing "$1" "$3"; missing=1; fi
    }
    report environment have_environment "$environment"
    report sources have_sources "$sources"
    report torch have_torch "$torch"
    report onnx have_onnx "$onnx"
    report receiver have_receiver "$receiver"
    report adapter have_adapter "$adapter"
    report "sensing core" have_core "$core"
    replayed=0
    if have_inputs; then row ok inputs "$inputs"; else row missing inputs "$inputs"; replayed=1; fi
    if (( missing )); then
        say "not built. Build what is missing: ./build-demo.sh"
        exit 1
    fi
    if (( replayed )); then
        explain_inputs
        exit 3
    fi
    say "ready. Deploy: ./start-demo.sh remote   (or: ./start-demo.sh local)"
    exit 0
fi

# ---------------------------------------------------------------- the steps
# ensure ALWAYS NAME PROBE DETAIL COMMAND...: run COMMAND unless PROBE holds (or ALWAYS is 1), and
# require that PROBE holds afterwards. $hint is said after a COMMAND that failed.
ensure() {
    local always=$1 name=$2 probe=$3 detail=$4
    shift 4
    if (( always )); then
        row forced "$name" "$detail"
    elif "$probe"; then
        row ok "$name" "$detail"
        return 0
    else
        row missing "$name" "$detail"
    fi
    say "$*"
    if ! "$@"; then
        [[ -z $hint ]] || say "$hint" >&2
        fail "the step '$name' failed. Fix what it printed above and run ./build-demo.sh again:" \
             "the steps that are done are skipped."
    fi
    "$probe" || fail "the step '$name' ended with status 0 and its product does not verify. Look at what it" \
                     "printed above, and at: ./build-demo.sh --check"
    row built "$name" "$detail"
    built+=("$name")
}

for tool in make git; do
    command -v "$tool" > /dev/null || fail "$tool is not on PATH"
done
say "checkout $PWD"
ensure 0 environment have_environment "$environment" make env
if ! have_sources && [[ ! -e .git ]]; then
    fail "this checkout is no Git clone, and 'make hydrate' fetches the sources as its submodules." \
         "Clone the repository instead of unpacking an archive."
fi
ensure 0 sources have_sources "$sources" make hydrate "PYTHON=$PWD/$python"
ensure 0 torch have_torch "$torch" \
    env "PIP_CONSTRAINT=${PIP_CONSTRAINT-$PWD/environments/full-constraints.txt}" make env-full
ensure 0 onnx have_onnx "$onnx" \
    env "PIP_CONSTRAINT=${PIP_CONSTRAINT-$PWD/environments/sense-core-constraints.txt}" make core-env
# The builder of the receiver installs the development libraries that dpkg reports missing, and
# asks for sudo only then. --force leaves the receiver alone: the accepted runs name its bytes.
ensure 0 receiver have_receiver "$receiver" make native-build-o3 "PYTHON=$PWD/$python" ${jobs[@]+"${jobs[@]}"}
ensure "$force" adapter have_adapter "$adapter" make adapter-build-o3 "PYTHON=$PWD/$python"
hint="A host without a package installation of TensorRT installs the wheel and its headers first:
build-demo:   PIP_CONSTRAINT=$PWD/environments/sense-core-constraints.txt make core-env-tensorrt"
ensure "$force" "sensing core" have_core "$core" \
    make core-build "PYTHON=$PWD/$python" TENSORRT=on ${jobs[@]+"${jobs[@]}"}
hint=""

if ! have_inputs; then
    row missing inputs "$inputs"
    explain_inputs
    exit 3
fi
row ok inputs "$inputs"
if (( ${#built[@]} )); then
    say "ready. Built: $(IFS=,; echo "${built[*]}")."
else
    say "ready. Nothing was built."
fi
say "Deploy: ./start-demo.sh remote   (or: ./start-demo.sh local)"
