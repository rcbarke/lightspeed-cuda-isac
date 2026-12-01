#!/usr/bin/env bash
# End the deployment that ./start-demo.sh started, as one Ctrl-C of 'make demo' does: the visit in
# flight ends, no other one starts, and the runner closes the deployment.
#   ./stop-demo.sh --help
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")"

state=build/demo/current
python=isac/bin/python
runner='python[^ ]* [^ ]*scripts/run_demo\.py'
now=0
timeout=120

usage() {
    cat <<'EOF'
Usage: ./stop-demo.sh [--now] [--timeout SECONDS]

End the deployment that ./start-demo.sh started. The visit in flight ends and no
other one starts, as after one Ctrl-C of 'make demo'. The runner then closes the
deployment: it writes the manifest, ends the page server, and ends the MPS control
daemon when the deployment started it.

Options:
  --now              Interrupt the visit in flight as well. It is in no count.
  --timeout SECONDS  How long the visit in flight may take before it is interrupted
                     (default 120).

A deployment that still waits for its page has deployed nothing and is ended at once.
Without a deployment nothing is done.

Status: 0 the deployment ended or none ran, 1 it could not be ended, 2 usage.
EOF
}

say() { echo "stop-demo: $*"; }

while (( $# )); do
    case "$1" in
        --now) now=1 ;;
        --timeout)
            [[ ${2:-} =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
            timeout=$2
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

value_of() { sed -n "s/^$1=//p" "$state" 2> /dev/null | tail -n 1 || true; }
# The process that start-demo.sh started is the make of the deployment and leads its session.
alive() { [[ -n ${1:-} && $(ps -o args= -p "$1" 2> /dev/null) == *make\ demo-page* ]]; }

pid=$(value_of pid)
run=$(value_of run)
log=$(value_of log)

if [[ ! -f $state ]]; then
    others=""
    for other in $(pgrep -f "$runner" || true); do
        [[ $(readlink "/proc/$other/cwd" 2> /dev/null) != "$PWD" ]] || others+="$other "
    done
    if [[ -n $others ]]; then
        say "no deployment of ./start-demo.sh runs. Process ${others% } is a deployment of this checkout that" \
            "was started elsewhere: end it there, with Ctrl-C."
    else
        say "no deployment runs."
    fi
    exit 0
fi

# What the deployment left, in the words of its runner.
report() {
    local ended
    [[ -n $run ]] || return 0
    ended=$(grep -a "^run_demo: deployment .* ended: " "$log" 2> /dev/null | tail -n 1) || true
    [[ -z $ended ]] || say "${ended#run_demo: }"
    if [[ -f $run/manifest.json ]]; then
        say "Evidence: $run"
        say "Read it:  make demo-show RUN=$run"
    elif [[ -d $run ]]; then
        say "It left $run without a manifest: nothing of it is counted. Its log: $log"
    else
        say "Nothing was deployed. Its log: $log"
    fi
}

if ! alive "$pid"; then
    say "the deployment has ended by itself."
    report
    rm -f "$state"
    exit 0
fi

# One stop signal to the runner of the deployment, as Ctrl-C gives it: the first lets the visit in
# flight end, the second interrupts it. Without a runner the signal goes to make, which passes it on.
signal_runner() {
    local found
    found=$(pgrep -s "$pid" -f "$runner" | head -n 1) || true
    kill -TERM "${found:-$pid}" 2> /dev/null || true
}
# Before its first visit a deployment waits for its page, and only a second signal ends that wait.
waiting() {
    grep -q "^run_demo: page: waiting up to" "$log" 2> /dev/null \
        && ! grep -q "^run_demo: page: .* viewer(s) attached" "$log" 2> /dev/null
}

say "ending $run"
signal_runner
interrupted=0
killed=0
deadline=$((SECONDS + timeout))
if (( now )); then
    deadline=$SECONDS
else
    waiting || say "The visit in flight ends and no other one starts (./stop-demo.sh --now interrupts it)."
fi
while alive "$pid"; do
    if (( ! interrupted )) && { waiting || (( SECONDS >= deadline )); }; then
        if waiting; then
            say "It still waited for its page: nothing was deployed."
        elif (( now )); then
            say "Interrupting the visit in flight."
        else
            say "The visit in flight did not end within $timeout s: interrupting it."
        fi
        sleep 1   # two signals that arrive together count as one
        signal_runner
        interrupted=1
        deadline=$((SECONDS + 30))
    elif (( interrupted && ! killed && SECONDS >= deadline )); then
        say "The runner did not end: killing it and the processes of its visit."
        pkill -KILL -s "$pid" 2> /dev/null || true
        pkill -KILL -f -- "results/runs/${run##*/}" 2> /dev/null || true
        killed=1
        deadline=$((SECONDS + 10))
    elif (( killed && SECONDS >= deadline )); then
        say "process $pid could not be ended. Look at: ps -s $pid" >&2
        exit 1
    fi
    sleep 0.5
done

# A runner that closes its deployment ends the MPS daemon that it started. One that was interrupted
# before its first visit, or killed, leaves the daemon behind.
if [[ ! -f $run/manifest.json ]] && grep -q "MPS control daemon on .* was started and answers" "$log" 2> /dev/null; then
    if make mps-stop "PYTHON=$PWD/$python" > /dev/null 2>&1; then
        say "Ended the MPS control daemon that the deployment had started."
    fi
fi
report
rm -f "$state"
