#!/usr/bin/env python3
"""Terminal and replay report of a finished deployment of the demonstration (Sprint 4.3, selector advisor_demo).

    python scripts/show_demo.py DIR                       what ran, what each visit was, and what is open
    python scripts/show_demo.py DIR --json                the same as one JSON object
    python scripts/show_demo.py DIR --verify counts       count every visit again from its raw files
    python scripts/show_demo.py DIR --verify scorecard    reduce every visit again and compare its scorecard
    python scripts/show_demo.py                           the newest deployment under results/runs

It reads the files of a deployment that scripts/run_demo.py wrote and starts no receiver, no
sensor and no GPU work: the report is written from deployment.json, visits.jsonl, loops.jsonl and
manifest.json alone, with the frozen profile and levels they carry, and is the offline fallback
of the live page.

A replay reproduces a showing without hardware, at one of two depths. "counts" needs the
standard library only: evaluation/recount.py counts each visit from its raw files, in an
interpreter of its own, and every integer count must be the one of the archived scorecard.
"scorecard" reduces each visit again with the readers of the sprints that wrote its files and
the scorecard of Sprint 4.2, by the same call that reduced it when it ended, and the scorecard
of the replay must have the hash that the visit archived. It needs NumPy and PyTorch. A visit
whose raw records were removed by the declared retention keeps its scorecard and is not reduced
again. The exit status is 0 only when the bundle holds no problem and every replayed visit
agrees.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_demo  # noqa: E402
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402

DEPTHS = ("counts", "scorecard")


def newest():
    """The newest directory under results/runs that holds a deployment, or None."""
    found = sorted(path.parent for path in (ROOT / "results" / "runs").glob(f"*/{dep.START_FILE}"))
    return found[-1] if found else None


def verify_counts(bundle, visits=None):
    """Count the visits of a bundle again from their raw files. Returns what a replay returns."""
    replayed, pruned, problems = [], [], []
    for item in bundle.ended():
        if (visits and item["visit"] not in visits) or item["counts"] is None:
            continue
        where = bundle.directory / item["directory"]
        if item.get("retention") or (where / dep.REMOVED_FILE).is_file():
            pruned.append(item["visit"])
            continue
        found, text = run_demo.recount(where / run_demo.REQUEST_FILE)
        if found is None:
            problems.append(f"{item['visit']}: the second reduction ended with {text}")
            continue
        replayed.append(item["visit"])
        mine, theirs = item["counts"], found["counts"]
        differing = demo.compare_counts(mine, theirs, sorted(set(mine) | set(theirs)))
        problems += [f"{item['visit']}: {problem}" for problem in differing[:3]]
    return {"replayed": replayed, "pruned": pruned, "problems": problems}


def verify_scorecards(bundle, visits=None):
    """Reduce the visits of a bundle again, by the call that reduced them when they ended."""
    reducer = run_demo.Reducer.of(bundle.directory)

    def reduce(found, item):
        asked = dep.launch_arguments(found.entry(item["scenario"]))
        return reducer.card_of(found.directory / item["directory"], item["visit"], asked)

    return dep.replay_problems(bundle, reduce, visits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", nargs="?", type=Path, help="a deployment directory (default: the newest under "
                                                                "results/runs)")
    parser.add_argument("--verify", choices=DEPTHS, help="replay the deployment without hardware")
    parser.add_argument("--visit", action="append", metavar="LOOP/SCENARIO", help="replay this visit only; may be repeated")
    parser.add_argument("--json", action="store_true", help="print one JSON object in place of the text")
    args = parser.parse_args(argv)
    try:
        directory = args.directory or newest()
        if directory is None:
            raise DeploymentError("no deployment under results/runs: name a directory")
        bundle = dep.open_bundle(directory, run_demo.KNOWN_MODELS, strict=False)
        replay = None
        if args.verify == "counts":
            replay = verify_counts(bundle, args.visit)
        elif args.verify == "scorecard":
            replay = verify_scorecards(bundle, args.visit)
    except DeploymentError as error:
        parser.exit(2, f"show_demo: {error}\n")
    lines = dep.report_lines(bundle)
    if replay is not None:
        lines.append("")
        lines.append(f"Replay ({args.verify}), without hardware: {len(replay['replayed'])} visit(s) "
                     + ("counted again from their raw files" if args.verify == "counts" else
                        "reduced again, each to the scorecard it archived")
                     + f", {len(replay['pruned'])} kept by their scorecard alone after the declared retention, "
                     f"{len(replay['problems'])} problem(s)")
        lines += [f"  {problem}" for problem in replay["problems"]]
    if args.json:
        print(json.dumps({"deployment": bundle.start["run_id"], "operation": bundle.start["operation"],
                          "manifest": bundle.manifest, "problems": bundle.problems, "replay": replay, "report": lines},
                         indent=2, sort_keys=True))
    else:
        print("\n".join(lines))
    failed = bool(bundle.problems) or (replay is not None and (bool(replay["problems"]) or not replay["replayed"]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
