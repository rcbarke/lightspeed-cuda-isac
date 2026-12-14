#!/usr/bin/env python3
"""Implementation index I-17 integration driver (selector study_metrics). A command of the gate, not part of unit discovery.

The reduction of protocol W is commands of scripts/ws_reduce.py, outside every gate, as the
collection was sessions of the runner. This driver launches nothing: no unit of the lists, no
receiver, no sensor and no GPU client, and it takes no lock. It has two modes, each with its
configuration.

The quick check (configs/integration/study_metrics_check.json, make check-i17), on the host
that holds the dataset, before the reduction:

  tree       the ledger of the manuscript, the figure plan and the published figures as the step
             validates them; the frozen protocol by its seal, with the files that the freeze
             holds by hash as it holds them; the reduction named in its slot of the protocol by
             the hash of its files; the ledger as a commit holds it
  index      the index of the dataset in the tree: no pointer of Git LFS, and the bytes that the
             summary of the campaign names
  readers    every reader of the reduction on the records of this host, at a few resamples: the
             blocks that it reads, the entries that would end with a verdict and the comparisons
             that would be formed. It says shapes, files and reasons, and no count of a decision

The gate (configs/integration/study_metrics.json, make accept-i17), behind the reduction, the
recipes, the notes, the claim map and the rebuild:

  tree       as above, on the committed tree of the gate
  index      as above
  reduction  metrics.json, findings.json and verdicts.json of the tree under the ledger and the
             reduction that the tree holds; every entry of the ledger with one verdict and none
             without a record or a reason; no entry open but the owner's; the comparisons of the
             frozen record, 141 stated 178 times, and no other; every file that was read below a
             unit of the dataset with the hash that the index names
  figures    the figure plan with the budget of the manuscript; a record figure/v1 for every
             recipe, under the reduction of the tree; every file of the notes by its hash
  claims     the claim map, frozen, with an entry for every entry of the ledger, each bound; its
             hash in its slot of the protocol, whose seal holds; the list of what is not claimed
  rebuild    the record of make ws-evidence: every record of the tree formed again in a clean
             checkout with the same bytes, at this commit or at the one that only it follows

    python tests/integration/study_metrics.py --config configs/integration/study_metrics_check.json --plan
    python tests/integration/study_metrics.py --config configs/integration/study_metrics.json \\
        --output-dir results/runs/i17-spark-001/study_metrics

The output directory must be new. --plan resolves the configuration and the records of the
tree, launches nothing and writes nothing. The exit status is 0 only when every check of every
case passed.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import reduction as rd  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_records as rec  # noqa: E402
import ws_reduce as tool  # noqa: E402

INDEX = rd.INDEX
SELECTOR = rd.SELECTOR
CONFIG_SCHEMA = "integration-config/study_metrics/v1"
GRADE_SCHEMA = "integration-grade/v1"
MODES = {"ready": ("tree", "index", "readers"),
         "reduced": ("tree", "index", "reduction", "figures", "claims", "rebuild")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "records", "expect"}
EXPECT_FIELDS = {"entries", "open_items", "figures", "tables", "comparisons", "stated", "tag", "references"}
ERRORS = (cp.CampaignError, ws.WorkshopError, rd.ReductionError, rec.RecordError)


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii")


def some(items, most=4):
    items = [str(item) for item in items]
    return "; ".join(items[:most]) + (f"; and {len(items) - most} more" if len(items) > most else "")


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {cp.printable(detail, 900)}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {cp.printable(detail, 900)}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def load_config(path, root=ROOT):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES:
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of {INDEX} with the mode " + " or ".join(MODES))
    if not isinstance(config["expect"], dict) or set(config["expect"]) != EXPECT_FIELDS:
        raise DriverError(f"{path}: expect names " + ", ".join(sorted(EXPECT_FIELDS)))
    if not (Path(root) / config["records"] / ws.PROTOCOL_FILE).is_file():
        raise DriverError(f"{path}: {config['records']} holds no protocol record")
    return config


def context_of(setup, count=None):
    args = argparse.Namespace(results=setup.get("results"), runs=setup.get("runs"), data=setup.get("data"), into=None,
                              count=count)
    return tool.Context(args, setup["say"], setup["root"])


# ---------------------------------------------------------------- the tree
def run_tree(setup, grader):
    config, root, asks = setup["config"], setup["root"], setup["asks"]
    expect = config["expect"]
    ctx = setup["ctx"] = context_of(setup)
    facts = ctx.ledger_facts
    grader.check("tree", "ledger", facts["entries"] == expect["entries"] and facts["open_items"] == expect["open_items"],
                 f"the ledger of the manuscript holds {facts['entries']} entries with {facts['numbers']} numbers and "
                 f"{facts['open_items']} open items, each with the value that the draft states and its rounding; by kind "
                 f"{facts['by_kind']}; the draft is {ctx.ledger['draft']['sha256'][:16]} of {ctx.ledger['draft']['dated']}")
    unknown = sorted({entry["reader"] for entry in ctx.ledger["entries"]} - set(tool.READERS))
    tool.load_recipes(root)
    grader.check("tree", "readers and recipes", not unknown,
                 f"every entry names a reader of the reduction, {len({entry['reader'] for entry in ctx.ledger['entries']})} "
                 "in all, and the recipes open no file" if not unknown else f"no reader is named {some(unknown)}")
    plan = ctx.plan_facts
    grader.check("tree", "figure plan", plan["figures"] == expect["figures"] and plan["tables"] == expect["tables"],
                 f"{plan['figures']} figures and {plan['tables']} tables, the budget of the manuscript, {plan['drawn']} of "
                 f"them drawn by a recipe, approved by {plan['approved_by']} on {ctx.plan['approval']['decided']}")
    seal = setup["seal"] = ctx.site.seal()
    freeze = rec.load(ctx.site.records_dir / cp.FREEZE_FILE)
    moved = [name for name, held in freeze["records"].items() if rec.file_sha256(ctx.site.records_dir / name) != held]
    moved += [name for name, held in freeze["runner"]["files"].items() if rec.file_sha256(root / name) != held]
    lists_now = rec.file_sha256(ctx.site.records_dir / cp.LISTS_FILE)
    if lists_now != freeze["lists_sha256"]:
        moved.append(cp.LISTS_FILE)
    grader.check("tree", "frozen records", seal == freeze["seal"] and not moved,
                 f"protocol W version {ctx.site.protocol['version']} under the seal {seal[:16]}, tag "
                 f"{ctx.site.protocol['seal']['tag']}; the cell list, the levels, the lists and the four files of the "
                 "runner have the hashes of the freeze" if not moved else
                 f"a file that the freeze holds by hash was changed: {some(moved)}")
    slot, now = ctx.site.protocol["reduction"], tool.code_sha256(root)
    grader.check("tree", "slot of the reduction", slot.get("path") == tool.SLOT_PATH and slot.get("sha256") == now,
                 f"the protocol names the reduction, {tool.SLOT_PATH}, by the hash of its {len(tool.CODE)} files, "
                 f"{now[:16]}, and its seal holds" if slot.get("sha256") == now else
                 f"the slot holds {str(slot.get('sha256'))[:16]} and the files of the reduction have the hash {now[:16]}: "
                 "python scripts/ws_reduce.py slot --write, and commit it")
    ledger = (Path(rd.MANUSCRIPT_DIR) / rd.LEDGER_FILE).as_posix()
    reduced = setup["config"]["mode"] == "reduced"
    status, text = asks(root, "status", "--porcelain", "--", ledger)
    _, commit = asks(root, "log", "-1", "--format=%H", "--", ledger) if status == 0 else (1, "")
    held = status == 0 and not text.strip() and bool(commit.strip())
    said = f"the commit {commit.strip()[:12]} holds the ledger as the tree holds it, {rec.file_sha256(root / ledger)[:16]}" \
        if held else "this tree holds no Git metadata" if status != 0 else \
        f"the ledger is not as a commit holds it ({text.strip()[:60] or 'no commit holds it'})"
    if reduced or held:
        grader.check("tree", "ledger committed", held, said if held else
                     said + ": the ledger is held by a commit before a count on a held-out entry is formed")
    else:
        # A quick check runs on the applied patch, before its commit: it forms no count, and says what is owed.
        grader.note("tree", said + ": the reduction refuses until a commit holds it, and this check forms no count")
    status, changed = asks(root, "status", "--porcelain")
    if reduced:
        grader.check("tree", "committed tree", status == 0 and not changed.strip(),
                     "the tree of the gate is committed" if status == 0 and not changed.strip() else
                     f"uncommitted: {changed.strip()[:200] or 'no Git metadata'}")
    elif status == 0 and changed.strip():
        grader.note("tree", f"the tree holds uncommitted changes: {changed.strip()[:200]}")


# ---------------------------------------------------------------- the index
def run_index(setup, grader):
    ctx = setup["ctx"]
    path = ctx.site.records_dir / cp.DATASET_FILE
    first = rec.first_line(path)
    if not path.is_file() or rd.is_lfs_pointer(first):
        grader.check("index", "the index, and no pointer", False,
                     f"{ctx.site.shown(path)} is " + ("a pointer of Git LFS: git lfs install && git lfs pull"
                                                      if path.is_file() else "not there"))
        return
    held = (ctx.site.summary.get("dataset") or {}).get("sha256")
    found = rec.file_sha256(path)
    grader.check("index", "the index, and no pointer", held is None or held == found,
                 f"{ctx.site.shown(path)} is the index that the summary of the campaign names, {found[:16]}"
                 if held == found else f"the index has the hash {found[:16]}, and the summary of the campaign names "
                                       f"{str(held)[:16]}")
    setup["index"] = rec.index_table(path, rec.small_record)
    facts = setup["index"][1]
    wanted = (ctx.site.summary.get("dataset") or {}).get("lines")
    grader.check("index", "lines", wanted is None or wanted == facts["lines"],
                 f"{facts['lines']} lines of {facts['bytes'] / 1e9:.2f} GB, of which {facts['kept']} are records that a "
                 "reader of the reduction may open")
    publication = ctx.manuscript / rd.PUBLICATION_FILE
    if publication.is_file():
        told = rd.check_publication(rec.load(publication), found)
        grader.check("index", "publication", True,
                     f"the dataset is published at {told['address']}, version {told['version']} of {told['date']}, packed "
                     "from the index of this tree: footnote 1 is bound to its record")
    else:
        grader.note("index", f"{rd.PUBLICATION_FILE} is not written: the link of the dataset in footnote 1 stays the "
                             "owner's open item until the upload (python scripts/ws_reduce.py publication)")


# ---------------------------------------------------------------- the readers, on the records of this host
def run_readers(setup, grader):
    ctx = context_of(setup, count=8)
    said = []
    ctx.say = said.append
    args = argparse.Namespace(write=False)
    tool.cmd_probe(ctx, args)
    probe = ctx.probe
    unread = {name: state for name, state in probe["blocks"].items() if state != "read"}
    grader.check("readers", "blocks", not unread and not probe["problems"],
                 f"every block of the reduction reads its records on this host: {', '.join(sorted(probe['blocks']))}; "
                 f"{probe['rows']['read']} rows of scores in {len(probe['rows']['steps'])} decide steps, "
                 f"{probe['files_read']} files" if not unread and not probe["problems"] else
                 "not read: " + some([f"{name}: {state}" for name, state in unread.items()] + probe["problems"], 6))
    without = [item for item in probe["entries"] if not item["has_a_verdict"]]
    grader.check("readers", "entries", not without,
                 f"every one of the {len(probe['entries'])} entries of the ledger would end with a verdict"
                 if not without else "without a verdict: " + some([f"{item['id']}: {item['reason']}" for item in without], 8))
    short = [item for item in probe["entries"] if item["numbers_formed"] < item["numbers"]]
    grader.check("readers", "numbers", not short,
                 f"a record gave every number of every entry, {sum(item['numbers'] for item in probe['entries'])} in all"
                 if not short else "numbers that no record gave: "
                 + some([f"{item['id']} {item['numbers'] - item['numbers_formed']} of {item['numbers']}" for item in short], 12))
    expect = setup["config"]["expect"]
    formed, lost = probe["comparisons"]["formed"], probe["comparisons"]["not_formed"]
    grader.check("readers", "comparisons", formed == expect["comparisons"] and not lost,
                 f"every one of the {formed} comparisons of the frozen record would be formed or is blocked by what a run "
                 "showed" if formed == expect["comparisons"] and not lost else "not formed: " + some(lost, 6))
    for name, where in sorted(probe["conditions"].items()):
        grader.note("readers", f"the conditions of {name} are read from {where}")
    grader.note("readers", "this case stated no count of a decision: it ran every reader at 8 resamples and said shapes, "
                           "files and reasons")
    write_json(setup["out"] / "probe.json", probe)


# ---------------------------------------------------------------- the reduction of the tree
def run_reduction(setup, grader):
    ctx, expect = setup["ctx"], setup["config"]["expect"]
    metrics, findings, verdicts = (rec.load(ctx.manuscript / name) for name in (rd.METRICS_FILE, rd.FINDINGS_FILE,
                                                                               rd.VERDICTS_FILE))
    ledger_sha, now = rec.file_sha256(ctx.manuscript / rd.LEDGER_FILE), tool.code_sha256(setup["root"])
    setup.update(metrics=metrics, verdicts=verdicts, findings=findings)
    held = metrics["ledger_sha256"] == verdicts["ledger_sha256"] == ledger_sha and metrics["reduction_sha256"] == now \
        and metrics["protocol"]["seal"] == setup["seal"] == findings["protocol_seal"]
    grader.check("reduction", "records", held,
                 f"{rd.METRICS_FILE}, {rd.FINDINGS_FILE} and {rd.VERDICTS_FILE} are of the ledger {ledger_sha[:16]}, of the "
                 f"reduction {now[:16]} and of the seal {setup['seal'][:16]}, at {metrics['resampling']['count']} resamples "
                 f"of the seed {metrics['resampling']['seed']}" if held else
                 "a record of the reduction is of another ledger, of another reduction or of another seal than the tree "
                 "holds: make ws-reduce")
    sampling = ctx.site.protocol["resampling"]
    grader.check("reduction", "resampling", metrics["resampling"] == sampling,
                 f"the intervals are those of the protocol: {sampling['count']} resamples over episodes, seed "
                 f"{sampling['seed']}, confidence {sampling['confidence']}")
    found = rd.check_verdicts(ctx.ledger, verdicts)
    grader.check("reduction", "verdicts", not found["problems"] and not verdicts["without_a_verdict"],
                 "every entry of the ledger ends with one verdict, with a record or a reason: "
                 + ", ".join(f"{count} {name}" for name, count in found["counts"].items() if count)
                 if not found["problems"] else some(found["problems"], 8))
    declared, formed = findings["declared"], findings["formed"]
    lost = [item["id"] for item in findings["findings"] if item["decision"] == "not formed"]
    whole = declared["comparisons"] == formed["comparisons"] == expect["comparisons"] \
        and declared["stated"] == formed["stated"] == expect["stated"] and not lost
    grader.check("reduction", "comparisons", whole,
                 f"the {formed['comparisons']} comparisons of the frozen record, stated {formed['stated']} times, and no "
                 f"other: {formed['by_decision']}" if whole else
                 f"{formed['comparisons']} of {declared['comparisons']} comparisons, stated {formed['stated']} of "
                 f"{declared['stated']} times; not formed: {some(lost)}")
    binding = rec.load(ctx.manuscript / rd.BINDING_FILE)
    bound = binding.get("bound") or {}
    differ = bound.get("differ") or []
    grader.check("reduction", "bound by the index", bool(bound) and not differ,
                 f"{bound.get('same')} of {bound.get('in_the_index')} files that the reduction read below a unit of the "
                 f"dataset have the hash that the index names; {bound.get('not_in_the_index')} records of stages and "
                 f"summaries are read and are no line of it; {binding.get('files_read')} files in all" if bound and not differ
                 else f"another hash than the index names: {some(differ)}" if differ else "the reduction bound no file")
    grader.check("reduction", "nothing unread", not metrics["problems"],
                 "every record that a reader asked for was read" if not metrics["problems"] else some(metrics["problems"], 6))
    for item in verdicts["open_items"]:
        grader.note("reduction", f"{item['id']}: {item['state']}")
    grader.note("reduction", f"{metrics['rows']['held_out']} rows of held-out entries, {metrics['rows']['by_area_under_curve']} "
                             "of them stated by their area under the curve")


# ---------------------------------------------------------------- the figures, the tables and the notes
def run_figures(setup, grader):
    ctx = setup["ctx"]
    figures = rec.load(ctx.manuscript / rd.FIGURES_FILE)
    records = {item["id"]: item for item in figures["records"]}
    wanted = [item["id"] for item in ctx.plan["items"]]
    metrics_sha = rec.file_sha256(ctx.manuscript / rd.METRICS_FILE)
    stale = [name for name, item in records.items() if item["inputs"] and item["inputs"].get(rd.METRICS_FILE) != metrics_sha]
    missing = [name for name in wanted if name not in records]
    grader.check("figures", "a record for every recipe", not missing and not stale,
                 f"{len(records)} records figure/v1, one for each of the {len(wanted)} items of the plan and one for the "
                 f"table of what was published, each of the reduction {metrics_sha[:16]}" if not missing and not stale
                 else f"missing: {some(missing)}; of another reduction: {some(stale)}")
    out, lost, undrawn = ctx.site.stage / tool.NOTES_DIR, [], []
    for name, item in records.items():
        for file, sha256 in (item.get("outputs") or {}).items():
            path = out / file
            if sha256 is None:
                undrawn.append(file)
            elif not path.is_file() or rec.file_sha256(path) != sha256:
                lost.append(file)
    grader.check("figures", "vector file", not undrawn,
                 "every drawn figure has its vector file beside its data and its caption" if not undrawn else
                 f"not drawn on the host of the reduction: {some(undrawn)}: the reduction runs in isac, which holds "
                 "matplotlib (make env-full, then make ws-reduce)")
    notes = rec.load(ctx.manuscript / "notes.json")
    lost += [file for file, sha256 in notes["files"].items() if not (out / file).is_file()
             or rec.file_sha256(out / file) != sha256]
    grader.check("figures", "the notes for the manuscript", not lost,
                 f"every file of the notes has the hash of its record: {ctx.site.shown(out)}, with notes.md, numbers.tex, "
                 "not_claimed.md, the five tables and Figure 2 with its data" if not lost else
                 f"not there, or of another reduction: {some(lost)}: make ws-reduce")
    width = [item.get("width_in") for item in ctx.plan["items"] if item["kind"] == "figure" and item["drawn"]]
    grader.check("figures", "width", all(value in rd.WIDTHS_IN for value in width),
                 f"a drawn figure is {' or '.join(str(value) for value in rd.WIDTHS_IN)} inches wide: {width}")


# ---------------------------------------------------------------- the claim map
def run_claims(setup, grader):
    ctx = setup["ctx"]
    claims = rec.load(ctx.site.records_dir / ws.CLAIMS_FILE)
    facts = ws.check_claims(claims, ctx.site.protocol)
    names = {entry["id"] for entry in claims["entries"]}
    lost = [entry["id"] for entry in ctx.ledger["entries"] if rd.claim_id(entry["id"]) not in names]
    declared = [entry["id"] for entry in claims["entries"] if entry["state"] != "bound"]
    grader.check("claims", "an entry for every entry of the ledger", claims["status"] == "frozen" and not lost and not declared,
                 f"the claim map is frozen with {facts['entries']} entries, every one bound to its runs and to the hash of "
                 f"its inputs; {len(ctx.ledger['entries'])} of them are the entries of the ledger" if not lost and not declared
                 and claims["status"] == "frozen" else
                 f"the claim map is {claims['status']}; not in it: {some(lost)}; declared and not bound: {some(declared)}")
    held, found = ctx.site.protocol["records"]["claims"]["sha256"], rec.file_sha256(ctx.site.records_dir / ws.CLAIMS_FILE)
    ws.check_records(ws.Records(ctx.site.records_dir))
    grader.check("claims", "slot of the claim map", held == found and ws.frozen_sha256(ctx.site.protocol) == setup["seal"],
                 f"the protocol holds the hash of the claim map, {found[:16]}, and its seal holds: filling a declared slot "
                 "is no new version" if held == found else
                 f"the protocol holds {str(held)[:16]} for the claim map, which has the hash {found[:16]}")
    said = claims.get("not_claimed") or []
    grader.check("claims", "what is not claimed", all(line in said for line in rd.NOT_CLAIMED),
                 f"the list of what the paper does not claim holds its {len(rd.NOT_CLAIMED)} lines")


# ---------------------------------------------------------------- the rebuild
REBUILD_NAME = (Path(rd.MANUSCRIPT_DIR) / rd.REBUILD_FILE).as_posix()
HELD = ("src/", "scripts/", "figures/", "configs/", rec.RECORDS + "/")   # the code, its settings and the records
FREE = (REBUILD_NAME, rec.RECORDS + "/README.md")


def rests_on_the_reduction(changed, read):
    """The names of a list of changed files that a reduction rests on: a file that it read, by the binding, a file of
    its code or of a configuration, and a record of the study. A page that it did not read is none of them, so a
    commit of documents behind the rebuild leaves the rebuild standing; a file bound by one of its lines or by a seal
    is held by that line, which the reduction of the tree is checked against."""
    whole = {name for name in read if "#" not in name}
    return sorted(name for name in changed
                  if name not in FREE and (name in whole or name.startswith(HELD)))


def run_rebuild(setup, grader):
    ctx, asks, root = setup["ctx"], setup["asks"], setup["root"]
    path = ctx.manuscript / rd.REBUILD_FILE
    if not path.is_file():
        grader.check("rebuild", "the record of the rebuild", False, f"{rd.REBUILD_FILE} is not written: make ws-evidence")
        return
    record = rec.load(path)
    _, head = asks(root, "rev-parse", "HEAD")
    status, between = asks(root, "diff", "--name-only", record["commit"], "HEAD")
    changed = [name.strip() for name in between.splitlines() if name.strip()]
    binding = rec.load_or_none(ctx.manuscript / rd.BINDING_FILE) or {}
    moved = rests_on_the_reduction(changed, binding.get("files") or {})
    at_commit = status == 0 and not moved
    behind = len(changed) - (1 if REBUILD_NAME in changed else 0)
    grader.check("rebuild", "the record of the rebuild", record.get("same") is True and at_commit,
                 f"every record of the tree was formed again in a clean checkout of {record['commit'][:12]} with the same "
                 f"bytes: {', '.join(sorted(record['compared']))}; "
                 + ("this commit adds the record of the rebuild alone" if not behind else
                    ("1 file" if behind == 1 else f"{behind} files") + " changed behind it, and none is a file that the "
                    "reduction read, a file of its code or a record of the study")
                 if record.get("same") is True and at_commit else
                 f"the rebuild is of {record['commit'][:12]} and differs in {some(record.get('differ') or [])}; changed "
                 f"behind it: {some(moved or changed)}")


CASES = {"tree": run_tree, "index": run_index, "readers": run_readers, "reduction": run_reduction, "figures": run_figures,
         "claims": run_claims, "rebuild": run_rebuild}


def plan(config, root=ROOT, say=print):
    """What a run would read: the records of the tree, resolved. Nothing of a host is read and nothing is written."""
    status = tool.main(["plan"], say=say, root=root)
    say(f"study_metrics: the mode {config['mode']} runs the cases {', '.join(MODES[config['mode']])}")
    return status


def main(argv=None, root=ROOT, asks=tool.git, say=None, places=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the records, launch nothing")
    args = parser.parse_args(argv)
    root = Path(root)
    try:
        config = load_config(args.config, root)
    except DriverError as error:
        parser.exit(2, f"study_metrics: {error}\n")
    if args.plan:
        return plan(config, root)
    if args.output_dir is None:
        parser.exit(2, "study_metrics: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"study_metrics: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, cases = Grader(), MODES[config["mode"]]
    setup = dict(places or {}, config=config, out=out, root=root, asks=asks, say=lambda text: None,
                 utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    def guarded(case):
        before = len(grader.results)
        try:
            CASES[case](setup, grader)
        except ERRORS as error:
            grader.check(case, "driver", False, str(error))
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    guarded("tree")
    for case in cases[1:]:
        if "seal" not in setup:
            grader.check(case, "tree", False, "the records of the tree did not validate: the case reads nothing")
        else:
            guarded(case)
    failed = grader.failed()
    passed = [case for case in cases if not grader.failed(case)]
    complete = not failed
    ready = config["mode"] == "ready"
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "mode": config["mode"],
        "cases": len(cases), "cases_passed": len(passed), "cases_failed": len(cases) - len(passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a check of the reduction failed",
        "acceptance": "the quick check: it accepts nothing, and says what the reduction would read on this host" if ready
                      else "accepted: the reduction of protocol W, its findings, its figures and tables, the notes for the "
                           "manuscript and the claim map",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": setup["utc"], "commit": asks(root, "rev-parse", "HEAD")[1],
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": rec.file_sha256(args.config)},
        "launched": "nothing: no unit of the lists, no receiver, no sensor and no GPU client",
        "files": {path.name: rec.file_sha256(path) for path in files}})
    (say or print)("\n".join(grader.lines))
    (say or print)(f"study_metrics: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
