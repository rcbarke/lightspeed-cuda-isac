#!/usr/bin/env bash
# Deploy the demonstration in the background with its live page (make demo-page), and print the
# commands that open the page. ./stop-demo.sh ends the deployment.
#   ./start-demo.sh --help
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")"

state=build/demo/current
study=build/study/current
mode=remote
wait_s=300
ssh_target=${DEMO_SSH:-}
follow=0
options=()
extra=()

usage() {
    cat <<'EOF'
Usage: ./start-demo.sh [remote|local] [--test] [--loops N] [--wait SECONDS] [--port N]
                       [--ssh USER@ADDRESS] [--follow] [-- RUNNER OPTIONS]

Deploy the demonstration on this host with its live page (make demo-page), in the
background, and print the commands that open the page.

  remote   The browser runs on a second machine, through an SSH tunnel, and this
           host draws nothing. The default, and the one for a showing.
  local    The browser runs on the desktop of this host.

Options:
  --test              One pass through the scenarios, which ends by itself on the table
                      of verdicts (default: loop until ./stop-demo.sh).
  --loops N           End after N loops, the warm-up loop included.
  --wait SECONDS      How long the deployment waits for the page before its first visit
                      (default 300). Without a page in that time nothing is deployed.
                      0 deploys at once and takes the page when it comes.
  --port N            Port of the page server on 127.0.0.1 (default: that of the profile, 8765).
  --ssh USER@ADDRESS  What a second machine reaches this host as (default: this account at
                      the address of the default route). DEMO_SSH in the environment sets it too.
  --follow            Stay and print what the deployment prints. Ctrl-C ends the printing,
                      not the deployment.
  -- OPTIONS          Passed to scripts/run_demo.py as they are, as: -- --scenario concurrent

The deployment writes a new directory results/runs/demo-<host>-<UTC time> and its log
build/demo/<that name>.log. One deployment runs at a time, and none while a run of
the study holds this host: the two share the GPU, the MPS daemon and the PHY CPUs.

On a host that is no DGX Spark two options are added for the runner, and both are
said. --s36-run names the attempt of the host chain that ./build-demo.sh --inputs
prints, where the host holds no run of the Sprint 3.6 gate. --profile names a copy of
the profile, build/demo/<that name>.profile.json, whose launch configuration is the
frozen one with the CUDA architecture of the GPU of this host in place of the
expected one, where the sensing core was built for another architecture than the
frozen file expects. No frozen file is changed. An option that is given behind --
is left as it was given.

Status: 0 the deployment was started, 1 it was not, 2 usage.
EOF
}

say() { echo "start-demo: $*"; }
fail() {
    say "$*" >&2
    exit 1
}
number() { [[ ${1:-} =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }; }

while (( $# )); do
    case "$1" in
        remote|local) mode=$1 ;;
        --test) options+=(--operation test) ;;
        --loops) number "${2:-}"; options+=(--loops "$2"); shift ;;
        --wait) number "${2:-}"; wait_s=$2; shift ;;
        --port) number "${2:-}"; options+=(--gui-port "$2"); shift ;;
        --ssh) [[ -n ${2:-} ]] || { usage >&2; exit 2; }; ssh_target=$2; shift ;;
        --follow) follow=1 ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
for word in ${extra[@]+"${extra[@]}"}; do
    if [[ $word == --output-dir* ]]; then
        say "the directory of the deployment is chosen here: leave --output-dir out" >&2
        exit 2
    fi
done

# ---------------------------------------------------------------- the deployment that runs
value_of() { sed -n "s/^$1=//p" "$state" 2> /dev/null | tail -n 1 || true; }
value_of_study() { sed -n "s/^$1=//p" "$study" 2> /dev/null | tail -n 1 || true; }
# The process that start-demo.sh started is the make of the deployment and leads its session.
alive() { [[ -n ${1:-} && $(ps -o args= -p "$1" 2> /dev/null) == *make\ demo-page* ]]; }

# What a second machine reaches this host as: the source address of the default route, which
# needs no name service, and then the first address of the host.
address_of_host() {
    local found
    found=$(ip -4 route get 1.1.1.1 2> /dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n 1) || true
    [[ -n $found ]] || found=$(hostname -I 2> /dev/null | awk '{print $1}') || true
    echo "${found:-$(uname -n)}"
}

# how_to_open MODE URL SSH: the commands that open the page of a deployment.
how_to_open() {
    local kind=$1 url=$2 target=$3 port
    port=${url#http://127.0.0.1:}
    port=${port%%/*}
    echo
    if [[ $kind == remote ]]; then
        echo "  1. On the second machine, open a tunnel to this host and leave it open:"
        echo "         ssh -N -L $port:127.0.0.1:$port $target"
        echo "  2. In a browser on that machine, open:"
        echo "         $url"
    else
        echo "  In a browser on the desktop of this host, open:"
        echo "         $url"
        echo "     or, from a terminal of that desktop:  xdg-open '$url'"
    fi
    echo
}

if alive "$(value_of pid)"; then
    say "a deployment runs already: $(value_of run)"
    url=$(value_of url)
    [[ -z $url ]] || how_to_open "$(value_of mode)" "$url" "$(value_of ssh)"
    say "Follow it: tail -f $(value_of log)      End it: ./stop-demo.sh"
    exit 1
fi
# A runner of this checkout that these scripts did not start: make demo-page in another terminal, or a gate.
others=""
for other in $(pgrep -f 'python[^ ]* [^ ]*scripts/run_demo\.py' || true); do
    [[ $(readlink "/proc/$other/cwd" 2> /dev/null) != "$PWD" ]] || others+="$other "
done
if [[ -n $others ]]; then
    fail "a deployment of this checkout runs that these scripts did not start (process ${others% })." \
         "End it where it was started, with Ctrl-C, and start again."
fi
# A run of the study holds this host (rule G5 of docs/dev/DEVELOPMENT_DIGITAL_TWIN.md): the mirror of
# the refusal that a launcher of the study gets from 'scripts/demo_guard.py lock' while a deployment
# is live. The state names the process that holds the host and when it started, so that a later
# process with its number holds nothing.
if [[ -f $study ]]; then
    holder=$(value_of_study pid)
    began=$(value_of_study start)
    if [[ $holder =~ ^[0-9]+$ && -r /proc/$holder/stat ]] \
            && [[ $(sed 's/.*) //' "/proc/$holder/stat" 2> /dev/null | cut -d ' ' -f 20) == "$began" ]]; then
        fail "a run of the study holds this host: $(value_of_study run) (process $holder, since $(value_of_study since))." \
             "A deployment and a run of the study share the GPU: nothing was deployed. Start again when it has ended."
    fi
fi
rm -f "$state"

# ---------------------------------------------------------------- nothing is deployed on a host that is not ready
ready=0
checked=$(./build-demo.sh --check 2>&1) || ready=$?
if (( ready == 3 )) && [[ " ${extra[*]-} " == *" --s36-run "* ]]; then
    ready=0   # the recorded inputs are named on the command line
fi
if (( ready )); then
    echo "$checked" >&2
    fail "nothing was deployed. Build first: ./build-demo.sh"
fi

# ---------------------------------------------------------------- a host that is no DGX Spark
# given OPTION: was it given behind -- on the command line, as two words or as OPTION=VALUE?
given() {
    local word
    for word in ${extra[@]+"${extra[@]}"}; do
        [[ $word == "$1" || $word == "$1="* ]] && return 0
    done
    return 1
}
# The runner finds a run of the Sprint 3.6 gate by itself. The attempt of a host chain, which a further
# host replays in its place, is named to it.
replayed=""
if ! given --s36-run; then
    replayed=$(./build-demo.sh --inputs 2> /dev/null) || replayed=""
    if [[ -n $replayed && ${replayed##*/} != s36-* ]]; then
        options+=(--s36-run "$replayed")
    else
        replayed=""
    fi
fi
# launch_overlay STEM: where the frozen launch configuration expects another CUDA architecture than the
# sensing core of this host was built for, write STEM.launch.json, the frozen file with the architecture of
# the GPU that nvidia-smi names in place of the expected one, and STEM.profile.json, the profile with that
# file in place of the frozen one, and print: PROFILE FROZEN EXPECTED ARCHITECTURE. Where the expectation
# holds, as on a DGX Spark, nothing is written and nothing is printed. An overlay replaces one value and
# adds no key, and no frozen file is opened for writing.
launch_overlay() {
    local frozen=experiments/demo/profile.json python=isac/bin/python gpu
    [[ -f $frozen && -x $python ]] || return 0
    gpu=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -n 1 | tr -d ' .') || true
    "$python" scripts/native_core.py verify --build-dir build/sense-core 2> /dev/null \
        | "$python" -c 'import json, re, sys
from pathlib import Path
receipt, (source, stem, gpu) = json.load(sys.stdin), sys.argv[1:4]
profile = json.loads(Path(source).read_text(encoding="ascii"))
frozen = profile["deployment"]["launch_config"]
launch = json.loads(Path(frozen).read_text(encoding="ascii"))
expected = launch["expect"]["cuda_architecture"]
if str(expected) in str(receipt.get("cuda_architectures")) or not re.fullmatch("[0-9]+", gpu):
    sys.exit(0)
launch["expect"]["cuda_architecture"] = int(gpu)
profile["deployment"]["launch_config"] = stem + ".launch.json"
for name, made in ((stem + ".launch.json", launch), (stem + ".profile.json", profile)):
    Path(name).write_text(json.dumps(made, indent=2) + "\n", encoding="ascii")
print(stem + ".profile.json", frozen, expected, gpu)' "$frozen" "$1" "$gpu"
}

# ---------------------------------------------------------------- deploy
command -v setsid > /dev/null || fail "setsid is not on PATH (util-linux)"
run=results/runs/demo-$(uname -n)-$(date -u +%Y%m%dT%H%M%SZ)
[[ ! -e $run ]] || fail "$run exists already. Evidence is never overwritten: start again in a second."
account=$(id -un 2> /dev/null) || account=${USER:-USER}
[[ -n $ssh_target ]] || ssh_target=$account@$(address_of_host)
mkdir -p build/demo
log=build/demo/${run##*/}.log
overlay=()
if ! given --profile; then
    if made=$(launch_overlay "build/demo/${run##*/}"); then
        read -r -a overlay <<< "$made"
    else
        say "the launch configuration could not be read for the GPU of this host: the deployment reads the" \
            "frozen one, and its preparation says whether the sensing core fits it" >&2
    fi
    (( ${#overlay[@]} != 4 )) || options+=(--profile "${overlay[0]}")
fi
demo=$(printf '%q ' --gui-viewer "$mode" --gui-wait "$wait_s" --output-dir "$run" \
    ${options[@]+"${options[@]}"} ${extra[@]+"${extra[@]}"})
printf 'run=%s\nlog=%s\nmode=%s\nssh=%s\n' "$run" "$log" "$mode" "$ssh_target" > "$state"
# A session of its own: the deployment outlives this terminal, and ./stop-demo.sh finds its runner.
# setsid forks, so no job of this shell is left and the runner keeps the signals of a foreground make.
# shellcheck disable=SC2016
setsid --fork bash -c 'echo "pid=$$" >> "$1"; shift; exec "$@"' start-demo "$state" \
    make demo-page "DEMO=${demo% }" > "$log" 2>&1 < /dev/null

pid=""
url=""
deadline=$((SECONDS + 120))
while [[ -z $url ]]; do
    [[ -n $pid ]] || pid=$(value_of pid)
    url=$(grep -m 1 -o '^run_demo: page: http:[^ ]*' "$log") || true
    url=${url##* }
    [[ -z $url ]] || break
    if [[ -n $pid ]] && ! kill -0 "$pid" 2> /dev/null; then
        tail -n 15 "$log" >&2
        rm -f "$state"
        fail "the deployment ended before its page server listened: see the lines above and $log"
    fi
    if (( SECONDS >= deadline )); then
        say "no page server after 120 s. The deployment still runs: tail -f $log, ./stop-demo.sh" >&2
        exit 1
    fi
    sleep 0.2
done
echo "url=$url" >> "$state"

say "deploying $run"
say "with: make demo-page DEMO=\"${demo% }\"   (in the background, pid $pid, output in $log)"
if [[ -n $replayed ]]; then
    say "This host holds no run of the Sprint 3.6 gate. The deployment replays the attempt of its host chain"
    say "that holds its engine: $replayed"
fi
if (( ${#overlay[@]} == 4 )); then
    say "The GPU of this host has the CUDA architecture ${overlay[3]}, and ${overlay[1]} expects"
    say "${overlay[2]}. The deployment reads ${overlay[0]}, the profile with that one"
    say "value replaced in a copy of the launch configuration beside it. No frozen file was changed."
fi
# The runner prepares the deployment behind its page server: it checks the builds and the recorded
# inputs and starts the MPS daemon. A check that fails ends it, and nothing is deployed.
deadline=$((SECONDS + 180))
until grep -q '^run_demo: \(page: waiting up to\|deployment .*: operation\)' "$log"; do
    if ! kill -0 "$pid" 2> /dev/null; then
        tail -n 8 "$log" >&2
        rm -f "$state"
        # A preparation that fails after it started the MPS daemon leaves the daemon behind.
        if grep -q "MPS control daemon on .* was started and answers" "$log"; then
            make mps-stop "PYTHON=$PWD/isac/bin/python" > /dev/null 2>&1 || true
        fi
        fail "the preparation of the deployment failed and nothing was deployed: see the lines above and $log"
    fi
    (( SECONDS < deadline )) || break
    sleep 0.5
done
if [[ " ${options[*]-} " == *" --operation test "* ]]; then
    said="runs one pass through the scenarios and ends by itself"
else
    said="loops through the scenarios until ./stop-demo.sh"
fi
if (( wait_s )); then
    say "It waits up to $wait_s s for the page below, then $said."
    say "Without the page in that time nothing is deployed."
else
    say "It $said, and takes the page below when it comes."
fi
how_to_open "$mode" "$url" "$ssh_target"
say "Follow it: tail -f $log"
say "End it:    ./stop-demo.sh"
if (( follow )); then
    trap 'echo; say "the deployment still runs. End it: ./stop-demo.sh"; exit 0' INT
    tail -n +1 --pid="$pid" -f "$log"
fi
