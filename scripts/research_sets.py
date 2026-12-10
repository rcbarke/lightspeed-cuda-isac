#!/usr/bin/env python3
"""The research sets of the workshop paper: budget, approval, trace and verification (implementation index I-03).

A tool of the study, and no shared tool of the demonstration. It reads the sets that
configs/integration/paired_episodes.json names and works through
src/ocudu_cuda_isac/episodes/research_set.py.

    python scripts/research_sets.py budget                         what the six sets cost; nothing is traced
    python scripts/research_sets.py approve --budget FILE --by NAME
                                                                   record the approval of a reviewed budget
    python scripts/research_sets.py trace [--set NAME] [--jobs N]  trace the approved sets, one process per set
    python scripts/research_sets.py status                         which sets are traced, started or absent
    python scripts/research_sets.py verify [--set NAME]            compute every hash of a traced set again

The budget is reviewed before the trace: `trace` refuses to start without the recorded approval
of the budget that the tree holds, and a changed configuration is approved again. A trace can be
stopped and started again. It keeps the episodes that are complete, writes into
data/episodes/<set_id>.partial and names the set when its manifest is written. A set is never
overwritten and nothing under data/episodes is removed.

The budget that is approved is the one that `make check-i03` wrote into its run directory: it
holds the time that the probe measured on this host. The trace uses the CPU alone (Mitsuba variant
llvm_ad_mono_polarized) and needs the simulation environment of Sprint 0.2. ASCII only.
"""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.episodes import research_set as research  # noqa: E402
from ocudu_cuda_isac.episodes.research_set import ResearchError  # noqa: E402

CONFIG = "configs/integration/paired_episodes.json"
CONFIG_SCHEMA = "integration-config/paired_episodes/v1"
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "records", "sets", "demonstration_set", "data_root", "approval",
                 "variant", "bound", "declared_seconds_per_opportunity", "probe", "tolerance", "verify_workers", "expect"}
MODES = ("probe", "sets")


def load_config(path=None):
    """The configuration of the step. A file with a base names another file and the fields it replaces."""
    path = Path(path or ROOT / CONFIG)
    try:
        config = json.loads(path.read_text(encoding="ascii"))
        if isinstance(config, dict) and "base" in config:
            merged = json.loads((path.parent / config["base"]).read_text(encoding="ascii"))
            merged.update({key: value for key, value in config.items() if key != "base"})
            config = merged
    except (OSError, ValueError) as error:
        raise ResearchError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "paired_episodes" or config["index"] != "I-03" or config["mode"] not in MODES:
        raise ResearchError(f"{path} is no {CONFIG_SCHEMA} object of the selector paired_episodes")
    return config


def shown(path):
    """A path as a line shows it: relative to the checkout where it lies inside."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_sets(config, root=ROOT):
    return [research.load_set(Path(root) / name) for name in config["sets"]]


def bound_bytes(config):
    return int(config["bound"]["gigabytes"] * 10 ** 9)


def make_budget(config, research_sets, timing=None, root=ROOT):
    return research.budget(research_sets, bound_bytes(config), config["bound"]["hours"], timing,
                           config["declared_seconds_per_opportunity"], Path(root) / config["data_root"])


def read_approval(config, root=ROOT):
    """The recorded approval, or None where the tree holds none."""
    path = Path(root) / config["approval"]
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="ascii"))
    except ValueError as error:
        raise ResearchError(f"cannot read the approval {path}: {error}") from None


def state_of(config, research_set, root=ROOT):
    """traced, started or absent, with the directory."""
    directory = Path(root) / config["data_root"] / research_set.set_id
    if (directory / "manifest.json").is_file():
        return "traced", directory
    partial = directory.with_name(directory.name + research.PARTIAL)
    if partial.is_dir():
        return "started", partial
    return "absent", directory


def budget_lines(record):
    """The budget as a reader reviews it: one line per set, the totals and what each chain resolves."""
    lines = [f"{'set':<16}{'cell':<12}{'train':>6}{'valid':>6}{'held':>6}{'resv':>6}{'opportunities':>15}{'GB':>9}{'hours':>8}"]
    for row in record["sets"]:
        counts = row["episodes"]
        hours = f"{row['time']['seconds'] / 3600:.2f}" if "time" in row else "-"
        lines.append(f"{row['set_id']:<16}{row['cell']:<12}{counts['training']:>6}{counts['validation']:>6}"
                     f"{counts['held_out']:>6}{counts['reserve']:>6}{row['opportunities']:>15}{row['bytes'] / 1e9:>9.2f}"
                     f"{hours:>8}")
    total = record["total"]
    hours = "-" if total["hours_one_process"] is None else f"{total['hours_one_process']:.2f}"
    lines.append(f"{'total':<16}{'':<12}{'':>24}{total['opportunities']:>15}{total['bytes'] / 1e9:>9.2f}{hours:>8}")
    lines.append(f"bound: {record['bound']['bytes'] / 1e9:g} GB and {record['bound']['hours']:g} h; within the bytes: "
                 f"{total['within_bytes']}; trajectories cut to fit: {total['cut_trajectories']}")
    for row in record["sets"]:
        if row["excluded_trajectories"]:
            lines.append(f"cut from {row['set_id']}: {', '.join(row['excluded_trajectories'])}")
        for entry in row["negatives"]:
            point = entry["operating_point"]
            resolved = "no target" if point["resolved_target"] is None else f"the target {point['resolved_target']:.4g}"
            lines.append(f"{row['set_id']} {entry['label']}: {entry['eligible_validation_negatives']} eligible validation "
                         f"negatives per {entry['per']} ({entry['unit']}s) resolve {resolved}"
                         + ("" if point["meets"] else f"; rule 2 needs {point['needed']} for {point['target']:g}"))
    if "host" in record:
        lines.append(f"free at {record['host']['data_root']}: {record['host']['free_bytes'] / 1e9:.1f} GB; the sets fit: "
                     f"{record['host']['fits_free_disk']}")
    lines.append(f"plan {record['plan_sha256'][:16]}")
    return lines


def command_budget(args, config):
    record = make_budget(config, load_sets(config))
    if args.output:
        if args.output.exists():
            raise ResearchError(f"{args.output} already exists")
        args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("\n".join(budget_lines(record)))
    return 0


def command_approve(args, config):
    try:
        reviewed = json.loads(args.budget.read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ResearchError(f"cannot read the budget {args.budget}: {error}") from None
    current = make_budget(config, load_sets(config))
    if reviewed.get("plan_sha256") != current["plan_sha256"]:
        raise ResearchError(f"the budget {args.budget} is of the plan {str(reviewed.get('plan_sha256'))[:16]}, and the "
                            f"tree holds the plan {current['plan_sha256'][:16]}: write the budget of this tree first")
    approval = research.approve(reviewed, args.by, args.note)
    path = ROOT / config["approval"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(approval, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"approved by {approval['approved_by']} at {approval['utc']}: plan {approval['plan_sha256'][:16]}, "
          f"{approval['total']['episodes']} episodes, {approval['total']['bytes'] / 1e9:.2f} GB")
    print(f"recorded in {shown(path)}: commit it with the step, then trace")
    return 0


def approved(config, research_sets):
    approval = read_approval(config)
    if approval is None:
        raise ResearchError(f"the budget is not approved: {config['approval']} does not exist. Review set_budget.json of "
                            "make check-i03, then: python scripts/research_sets.py approve --budget FILE --by NAME")
    return research.check_approval(approval, make_budget(config, research_sets))


def command_trace(args, config):
    research_sets = load_sets(config)
    approval = approved(config, research_sets)
    names = args.set or [item.set_id for item in research_sets]
    unknown = sorted(set(names) - {item.set_id for item in research_sets})
    if unknown:
        raise ResearchError(f"{unknown[0]} is no set of {CONFIG}")
    chosen = [item for item in research_sets if item.set_id in names]
    waiting = [item for item in chosen if state_of(config, item)[0] != "traced"]
    for item in chosen:
        if item not in waiting:
            print(f"{item.set_id}: traced already, kept as it is")
    if len(waiting) > 1 and not args.worker:
        return trace_many(args, config, waiting)
    for item in waiting:
        directory = ROOT / config["data_root"] / item.set_id
        began = time.monotonic()

        def progress(done, total, entry, name=item.set_id, started=began):
            if done == total or done % args.every == 0:
                print(f"{name}: episode {done} of {total} ({entry['group']}, {entry['condition']['clutter']}, "
                      f"{entry['condition']['snr_db']:g} dB), {time.monotonic() - started:.0f} s", flush=True)

        manifest = research.trace_set(item, directory, args.variant or config["variant"],
                                      research.excluded_of(approval, item.set_id), progress)
        print(f"{item.set_id}: {manifest['counts']['episodes']} pairs, {manifest['counts']['opportunities']} opportunities, "
              f"{manifest['counts']['bytes'] / 1e9:.2f} GB in {manifest['trace']['seconds']:.0f} s ({directory})", flush=True)
    return 0


def trace_many(args, config, waiting):
    """One process per set, at most --jobs at a time. The output of each goes to its log beside the set."""
    logs = ROOT / config["data_root"]
    logs.mkdir(parents=True, exist_ok=True)
    queue, running, failed = list(waiting), [], []

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        return _trace_queue(args, config, logs, queue, running, failed)
    except KeyboardInterrupt:
        for item, process, stream, _ in running:
            process.terminate()
            print(f"{item.set_id}: stopped; its complete episodes are kept, and the trace continues when it is started "
                  "again", flush=True)
        for _, process, stream, _ in running:
            process.wait()
            stream.close()
        return 130


def _trace_queue(args, config, logs, queue, running, failed):
    while queue or running:
        while queue and len(running) < max(1, args.jobs):
            item = queue.pop(0)
            log = logs / f"{item.set_id}.trace.log"
            command = [sys.executable, str(Path(__file__).resolve()), "--config", str(args.config or ROOT / CONFIG),
                       "trace", "--worker", "--set", item.set_id, "--every", str(args.every)]
            if args.variant:
                command += ["--variant", args.variant]
            stream = log.open("a", encoding="ascii", errors="backslashreplace")
            running.append((item, subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT), stream, log))
            print(f"{item.set_id}: started, log {shown(log)}", flush=True)
        time.sleep(2)
        for entry in list(running):
            item, process, stream, log = entry
            if process.poll() is None:
                continue
            stream.close()
            running.remove(entry)
            if process.returncode:
                failed.append(item.set_id)
                print(f"{item.set_id}: ended with status {process.returncode} (see {shown(log)}); start the "
                      "trace again to continue it", flush=True)
            else:
                print(f"{item.set_id}: traced", flush=True)
    return 1 if failed else 0


def command_status(args, config):
    for item in load_sets(config):
        state, directory = state_of(config, item)
        detail = ""
        if state == "started":
            detail = f": {sum(1 for _ in (directory / 'episodes').glob('*/manifest.json'))} episode(s) written"
        elif state == "traced":
            manifest = research.load_manifest(directory)
            detail = f": {manifest['counts']['episodes']} pairs, {manifest['counts']['bytes'] / 1e9:.2f} GB"
        print(f"{item.set_id}: {state}{detail} ({shown(directory)})")
    approval = read_approval(config)
    print("approval: " + ("none" if approval is None else
                          f"plan {approval['plan_sha256'][:16]} by {approval['approved_by']} at {approval['utc']}"))
    return 0


def command_verify(args, config):
    status = 0
    for item in load_sets(config):
        if args.set and item.set_id not in args.set:
            continue
        state, directory = state_of(config, item)
        if state != "traced":
            print(f"{item.set_id}: {state}, nothing to verify")
            status = 1
            continue
        _, facts = research.verify_set(directory, config["verify_workers"])
        print(f"{item.set_id}: {facts['episodes']} episodes, {facts['files']} files and {facts['bytes'] / 1e9:.2f} GB have "
              f"the hashes of their manifests, in {facts['seconds']:.0f} s; set {facts['manifest_sha256'][:16]}")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help=f"default: {CONFIG}")
    commands = parser.add_subparsers(dest="command", required=True)
    budget = commands.add_parser("budget", help="what the sets cost; nothing is traced")
    budget.add_argument("--output", type=Path, help="write the record to a new file")
    approve = commands.add_parser("approve", help="record the approval of a reviewed budget")
    approve.add_argument("--budget", type=Path, required=True, help="set_budget.json of make check-i03")
    approve.add_argument("--by", required=True, help="who approves")
    approve.add_argument("--note")
    trace = commands.add_parser("trace", help="trace the approved sets")
    trace.add_argument("--set", action="append", help="one set; repeat for more; default: every set")
    trace.add_argument("--jobs", type=int, default=2, help="sets traced at a time, one process each (default 2)")
    trace.add_argument("--variant", choices=("llvm_ad_mono_polarized", "cuda_ad_mono_polarized"))
    trace.add_argument("--every", type=int, default=10, help="print every Nth episode (default 10)")
    trace.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    commands.add_parser("status", help="which sets are traced, started or absent")
    verify = commands.add_parser("verify", help="compute every hash of a traced set again")
    verify.add_argument("--set", action="append")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        return {"budget": command_budget, "approve": command_approve, "trace": command_trace,
                "status": command_status, "verify": command_verify}[args.command](args, config)
    except (ResearchError, ValueError) as error:
        parser.exit(2, f"research_sets: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
