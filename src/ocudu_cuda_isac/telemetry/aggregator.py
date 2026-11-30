"""The aggregator process of a deployment (Sprint 4.4, selector kpi_stream).

    python -m ocudu_cuda_isac.telemetry --run-dir DIR                    follow a deployment as it runs
    python -m ocudu_cuda_isac.telemetry --run-dir DIR --replay --output FILE
                                                                         derive the stream of a finished one
    python -m ocudu_cuda_isac.telemetry --run-dir DIR --verify           compare a stream with the scorecards
    python -m ocudu_cuda_isac.telemetry --run-dir DIR --read             one line per record of a stream

Following, it waits for deployment.json, then appends one kpi/v1 record per aggregation window
to kpi.jsonl of the deployment, a new file, until the manifest of the deployment exists. The
record of the window in which that happens is the last one: its phase is "ended", it holds the
verdict of every scenario, and a reader waits for nothing behind it. A signal ends the stream
the same way, and so does the end of the process that started it (--parent).

It uses the CPU only. The process sets CUDA_VISIBLE_DEVICES to the empty string for itself
before it follows, so that no CUDA context can exist in it, and its last record says whether
it maps a CUDA library. The two tools of the driver that its samplers start get the
environment of the deployment instead. With --cpus the process places itself on those CPUs,
outside the PHY CPU set, and its last record reads the placement back. Both are acts of the
process, in isolate(), which main() calls and nothing else does: follow_deployment() changes
neither the environment nor the CPUs of the process that calls it. It opens every file of the
deployment for reading, and one file for writing: its stream, which it never overwrites.

A replay derives the stream of a finished deployment from the same files on their recorded
times, without sampling the host, into a file that the caller names. Its counts are those of
the live stream and of the scorecards. Standard library only.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import feed as feeds
from . import follow
from . import kpi
from . import samplers as host_samplers
from . import visit as reduction
from .kpi import KpiError

SCORECARD_FILE = "scorecard.json"
CUDA_LIBRARIES = ("libcuda", "libnvidia", "libcudart", "libnvinfer")


class Writer:
    """The stream of a feed: a new file, one line per record, each written by one call."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
        except FileExistsError:
            raise KpiError(f"{self.path} already exists. A stream is never overwritten.") from None
        except OSError as error:
            raise KpiError(f"cannot create {self.path}: {error}") from None
        self.records = 0

    def append(self, record):
        os.write(self.descriptor, (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii"))
        self.records += 1

    def close(self):
        if self.descriptor is not None:
            os.close(self.descriptor)
            self.descriptor = None


def start_beside(directory, cpus, parent, log, python=None):
    """Start the aggregator of one deployment as a process of its own: (process, command, environment given).

    The runner of a deployment calls this once, before its first visit, with the stream that
    takes what the process prints. The process gets no GPU: CUDA_VISIBLE_DEVICES is empty in its
    environment, so it can create no CUDA context and is no client of an MPS daemon. It leads a
    session of its own, so that a signal to the group of the runner, which ends a visit in
    flight, does not end the feed before its last record. It ends by itself when the manifest
    of the deployment exists, or when the process that started it is gone.
    """
    command = [python or sys.executable, "-m", "ocudu_cuda_isac.telemetry", "--run-dir", str(directory)]
    if cpus:
        command += ["--cpus", str(cpus)]
    if parent:
        command += ["--parent", str(parent)]
    source = str(Path(__file__).resolve().parents[2])
    given = {"CUDA_VISIBLE_DEVICES": "",
             "PYTHONPATH": os.pathsep.join(part for part in (source, os.environ.get("PYTHONPATH")) if part)}
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True, env=dict(os.environ, **given))
    return process, command, given


def maps_cuda(text=None):
    """Whether this process maps a CUDA library, from /proc/self/maps, or None where that cannot be read.

    text is the content of such a file, for a caller that has one.
    """
    if text is None:
        try:
            text = Path("/proc/self/maps").read_text()
        except OSError:
            return None
    names = {line.split(None, 5)[5] for line in text.splitlines() if len(line.split(None, 5)) == 6}
    return any(any(mark in Path(name).name for mark in CUDA_LIBRARIES) for name in names)


def evaluator_of(settings, evaluator):
    return settings["evaluator_view"] == "finished_visits" if evaluator is None else bool(evaluator)


def isolate(cpus=None):
    """Make the calling process an aggregator: without a GPU, and on the CPUs it is given.

    These are the two acts of the aggregator that change a process, and what a process is given
    its children inherit. main() calls this once, before it follows a deployment, and nothing
    else does. A caller that follows a deployment inside a process of its own, as a test does,
    keeps its environment and its CPUs.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if cpus:
        wanted = host_samplers.parse_cpus(cpus)
        try:
            os.sched_setaffinity(0, [cpu for cpu in wanted if cpu in os.sched_getaffinity(0)] or wanted)
        except (AttributeError, OSError, ValueError):
            pass


def follow_deployment(directory, output=None, settings=None, evaluator=None, phy_cpus=None, mps_pipe_dir=None,
                      mps_log_dir=None, wait_s=120.0, parent=None, clock=time.monotonic_ns, sleep=time.sleep,
                      samplers=None, say=None, stopped=None, overrides=None):
    """Follow one deployment until it ends and write its stream. Returns the summary of the last record.

    stopped is a callable that says whether the feed was asked to end, or None. Raises KpiError
    when no deployment appears in the directory within wait_s, or when the stream exists. It
    changes nothing of the process that calls it: the cost in its last record reads the CPUs,
    the CUDA_VISIBLE_DEVICES and the mapped libraries of that process as they are.
    """
    directory = Path(directory)
    try:
        applied = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        applied = None
    gone = (lambda: os.getppid() != parent) if parent else (lambda: False)
    began, start = clock(), None
    while start is None:
        start = follow.open_start(directory)
        if start is None:
            if (clock() - began) / 1e9 > wait_s or gone() or (stopped is not None and stopped()):
                raise KpiError(f"{directory} holds no deployment after {wait_s:g} s: the aggregator follows a directory "
                               "of scripts/run_demo.py")
            sleep(0.05)
    prepared = (start.get("prepared") or {}).get("kpi") or {}
    settings = kpi.check_settings(dict(feeds.settings_for(start, settings), **(overrides or {})))
    made = feeds.Feed(start, settings, "live")
    source = follow.Live(directory, start, reduction.Reducer(evaluator_of(settings, evaluator)))
    writer = Writer(output or directory / kpi.STREAM_FILE)
    own = samplers is None
    if own:
        samplers = host_samplers.Samplers(phy_cpus or prepared.get("phy_cpus") or "5-9,15-19",
                                          mps_pipe_dir or prepared.get("mps_pipe_dir"),
                                          mps_log_dir or prepared.get("mps_log_dir"), settings["gpu_period_s"],
                                          settings["mps_period_s"])
    window, t0, count, ticks, last = kpi.window_ns(settings), clock(), 0, [], None
    try:
        while True:
            count += 1
            now = clock()
            if now < t0 + count * window:
                sleep((t0 + count * window - now) / 1e9)
            else:
                count = (now - t0) // window  # late: the boundaries that passed are skipped, never made up for
            at = clock()
            source.advance(made, at)
            reason = "signal" if stopped is not None and stopped() else "parent" if gone() else None
            if reason is not None:
                made.deployment_ended(at, None, reason)
            record = made.tick(at, samplers.sample(at))
            ticks.append((clock() - at) / 1e6)
            if "ended" in record:
                wall = (clock() - began) / 1e9
                cpu = host_samplers.Host().times()
                record["ended"]["cost"] = {
                    "pid": os.getpid(), "cpu_s": cpu, "wall_s": wall, "cpu_share": cpu / wall if wall > 0 else None,
                    "records": writer.records + 1, "tick_ms": kpi.summary(ticks, "ms"), "cpus": applied,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "maps_cuda": maps_cuda(),
                    "unparsed_lines": source.lines.unparsed}
            writer.append(record)
            if say is not None:
                say(kpi.summary_line(record))
            samplers.tick = ticks[-1]
            last = record
            if "ended" in record:
                break
    finally:
        writer.close()
        if own:
            samplers.close()
    return dict(last["ended"], stream=str(writer.path), records=writer.records)


def replay_deployment(directory, output, settings=None, evaluator=None, say=None, overrides=None):
    """Derive the stream of a finished deployment on its recorded times. Returns the summary of the last record."""
    directory = Path(directory)
    start = follow.open_start(directory)
    if start is None:
        raise KpiError(f"{directory} holds no deployment: a replay reads a directory of scripts/run_demo.py")
    settings = kpi.check_settings(dict(feeds.settings_for(start, settings), **(overrides or {})))
    made = feeds.Feed(start, settings, "replay")
    source = follow.Recorded(directory, start, reduction.Reducer(evaluator_of(settings, evaluator)))
    writer = Writer(output)
    window, last = kpi.window_ns(settings), None
    at = source.t_begin
    try:
        while True:
            at = min(at + window, source.t_end) if at < source.t_end else source.t_end
            source.advance(made, at)
            record = made.tick(at)
            if "ended" in record:
                record["ended"]["cost"] = {"replay": True, "records": writer.records + 1}
            writer.append(record)
            if say is not None:
                say(kpi.summary_line(record))
            last = record
            if "ended" in record:
                break
    finally:
        writer.close()
    return dict(last["ended"], stream=str(writer.path), records=writer.records)


def scorecards_of(directory):
    """The counts of the scorecard of every visit of a deployment that ended with one: {visit: counts}, in order."""
    directory = Path(directory)
    path = directory / follow.VISITS_FILE
    made = {}
    for record in kpi.lines_of(path) if path.is_file() else []:
        where = directory / record.get("directory", f"{follow.LOOPS_DIR}/{record.get('visit')}") / SCORECARD_FILE
        if record.get("state") == "ended" and where.is_file():
            made[record["visit"]] = kpi.object_of(where)["counts"]
    return made


def parity(directory, stream):
    """One entry per visit of a deployment: the counts of the stream beside those of its scorecard.

    Returns (entries, problems). A visit whose stream names another integer than its scorecard,
    a visit of the stream without a scorecard and a visit with a scorecard that the stream did
    not reduce are problems, and so is a sum since the start of the deployment that is not the
    sum of the scorecards of the visits it reduced. A visit whose raw records the declared
    retention removed is counted by no replay: its entry says so, and it is no problem.
    """
    cards, entries, problems = scorecards_of(directory), [], []
    total = {}
    for visit, card in cards.items():
        found = stream.reduced.get(visit)
        labeled = stream.labeled(visit)
        if found is None or found.get("counts") is None:
            pruned = found is not None and str(found.get("problem") or "").startswith(follow.PRUNED)
            if not pruned:
                problems.append(f"{visit}: the stream holds no counts of the visit"
                                + ("" if found is None else f": {found.get('problem')}"))
            entries.append({"visit": visit, "equal": None if pruned else False, "names": 0, "scorecard": len(card),
                            "stream": None, "pruned": pruned})
            continue
        differing, compared = kpi.counts_problems(card, found["counts"], labeled)
        problems += [f"{visit}: {problem}" for problem in differing[:5]]
        judged = stream.judged.get(visit)
        if judged is not None and judged["counted"]:
            kpi.add_counts(total, kpi.split_counts(card)[0])
        entries.append({"visit": visit, "equal": not differing, "names": compared, "scorecard": len(card),
                        "stream": len(found["counts"]) + len(labeled or {}), "evaluator": labeled is not None,
                        "differences": differing[:5], "pruned": False})
    for visit in stream.reduced:
        if visit not in cards and stream.reduced[visit].get("counts") is not None:
            problems.append(f"{visit}: the stream reduced a visit that has no scorecard")
    ended = stream.ended
    if ended is not None and ended["counts"]["deployment"] != dict(sorted(total.items())):
        mine = ended["counts"]["deployment"]
        names = sorted(name for name in set(mine) | set(total) if mine.get(name) != total.get(name))
        problems.append(f"the counts since the start of the deployment are not the sum of the scorecards of its "
                        f"{len([item for item in stream.judged.values() if item['counted']])} counted visits: "
                        f"{names[0]} is {mine.get(names[0])} in the stream and {total.get(names[0])} in the sum")
    return entries, problems


def verify(directory, stream_path=None):
    """Compare a stream with the scorecards of its deployment. Returns (lines, problems)."""
    directory = Path(directory)
    stream = kpi.open_stream(stream_path or directory / kpi.STREAM_FILE)
    entries, problems = parity(directory, stream)
    problems = stream.problems + problems
    ended, stale = stream.ended, stream.stale()
    lines = [f"Stream {stream.path}: {len(stream.records)} record(s) of the deployment "
             f"{stream.records[0]['run_id'] if stream.records else 'none'}, source "
             f"{stream.records[0]['source'] if stream.records else 'none'}, "
             + ("ended" if ended is not None else "not ended: no record of the phase ended")
             + f", {len(stale)} stale record(s)",
             f"Visits: {len(entries)} with a scorecard, {sum(item['equal'] is True for item in entries)} of them with "
             f"every count of the scorecard in the stream, {sum(item['names'] for item in entries)} integers compared"
             + ("" if not entries else ", the evaluator view "
                + ("on" if any(item.get("evaluator") for item in entries) else "off"))
             + ("" if not any(item["pruned"] for item in entries) else
                f"; {sum(item['pruned'] for item in entries)} visit(s) kept no raw record under the declared retention "
                "and are counted by no replay")]
    if ended is not None:
        found = ended["feed"]
        lines.append(f"Feed: {found['faults']} fault(s); largest age of a held value "
                     f"{_seconds(found['largest_age_s'])} against {found['bounds']['feed_max_age_s']:g} s, longest "
                     f"transition {_seconds(found['largest_transition_s'])} against "
                     f"{found['bounds']['transition_max_ms'] / 1000.0:g} s, longest visit "
                     f"{_seconds(found['largest_visit_s'])} against {found['bounds']['visit_max_s']:g} s")
        lines.append("Verdicts: " + "; ".join(f"{row['scenario']} {row['verdict']}"
                                              + ("" if row["first_failed"] is None else f" at {row['first_failed']}")
                                              for row in ended["verdicts"]))
    lines += [f"Problem: {problem}" for problem in problems]
    return lines, problems


def _seconds(value):
    return "none" if value is None else f"{value:.1f} s"


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m ocudu_cuda_isac.telemetry", description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, type=Path, help="a deployment directory of scripts/run_demo.py")
    parser.add_argument("--output", type=Path, help=f"new file for the stream (default: {kpi.STREAM_FILE} of the "
                                                    "deployment; a replay names one)")
    parser.add_argument("--replay", action="store_true", help="derive the stream of a finished deployment")
    parser.add_argument("--verify", action="store_true", help="compare a stream with the scorecards of its deployment")
    parser.add_argument("--read", action="store_true", help="print one line per record of a stream")
    parser.add_argument("--stream", type=Path, help=f"the stream to verify or to read (default: {kpi.STREAM_FILE} of the "
                                                    "deployment)")
    parser.add_argument("--evaluator", choices=("on", "off"), help="join the truth of the entries for a finished visit "
                                                                   "(default: evaluator_view of the feed settings)")
    parser.add_argument("--cadence-hz", type=float, help="records per second (default: the feed settings)")
    parser.add_argument("--cpus", help="place the aggregator on these CPUs, outside the PHY CPU set")
    parser.add_argument("--phy-cpus", help="the PHY CPU set whose load is sampled (default: the deployment, or 5-9,15-19)")
    parser.add_argument("--mps-pipe-dir", type=Path, help="the pipe directory of the MPS daemon of the deployment")
    parser.add_argument("--mps-log-dir", type=Path)
    parser.add_argument("--wait-s", type=float, default=120.0, help="how long to wait for deployment.json")
    parser.add_argument("--parent", type=int, help="end the stream when this process is no longer the parent")
    parser.add_argument("--print", action="store_true", dest="say", help="print one line per record as it is written")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    say = (lambda line: print(line, flush=True)) if args.say else None
    try:
        if args.verify or args.read:
            if args.read:
                for record in kpi.open_stream(args.stream or args.run_dir / kpi.STREAM_FILE).records:
                    print(kpi.summary_line(record))
            if not args.verify:
                return 0
            lines, problems = verify(args.run_dir, args.stream)
            print("\n".join(lines))
            return 1 if problems else 0
        overrides = None if args.cadence_hz is None else {"cadence_hz": args.cadence_hz}
        evaluator = None if args.evaluator is None else args.evaluator == "on"
        if args.replay:
            if args.output is None:
                raise KpiError("a replay names the file of its stream with --output: it writes nothing into a finished "
                               "deployment unless it is told to")
            ended = replay_deployment(args.run_dir, args.output, None, evaluator, say, overrides)
        else:
            asked = []

            def stop(number, frame):
                asked.append(signal.Signals(number).name)

            for number in (signal.SIGINT, signal.SIGTERM):
                signal.signal(number, stop)
            isolate(args.cpus)
            ended = follow_deployment(args.run_dir, args.output, None, evaluator, args.phy_cpus, args.mps_pipe_dir,
                                      args.mps_log_dir, args.wait_s, args.parent, say=say,
                                      stopped=lambda: bool(asked), overrides=overrides)
    except KpiError as error:
        parser.exit(2, f"telemetry: {error}\n")
    found = ended["feed"]
    print(f"telemetry: {ended['records']} record(s) in {ended['stream']}; the stream ended by {ended['reason']}; "
          f"{ended['visits']['counted']} visit(s) counted, {ended['visits']['interrupted']} interrupted; "
          f"{found['faults']} fault(s) of the feed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
