#!/usr/bin/env python3
"""Implementation index I-09 integration driver: the six further sensing sources (selector channel_sources).

A lean pass of Sprint 6.9 for ssb, pdsch_dmrs, pdcch_dmrs, pucch_dmrs, csi_rs and prs at both
cells. The job of the step is run by scripts/further_stage.py, outside the gate, and this driver
has two modes:

  probe     (make check-i09) the smallest instance of the job, inside the run directory: a few
            training and validation entries of each set, through source_fixture of the rebuilt
            adapter and the offline replay. Its records are checked as those of the job are, and
            the cost of the job is written from what it measured
  sources   (make accept-i09) reads the directory that the job left: every hash again, the
            replay of one part of each group formed again from the set, the rows and the two
            records against their checkers, and the rows copied into the run

Cases: study (the declared study, the figures and the masks of the card, the planned cells, the
sets and rule 1), job (the quick job, or the state of the job), records (each source at each
cell), family (the entries of F3 side by side, with the kept rows of I-06.5 and of I-08),
refusals (the seeded faults of the card, on the records of this run) and, in the mode probe,
cost.

Nothing is graded but the floor of rule 14, and a source under it is reported and fails nothing.
What is a condition is what the code must do: a mask that three implementations agree on, a
transmit grid that holds the values of the second implementation with none that differs, the
proof of the PUCCH reference by the receiver of the pin, a flat channel recovered within the
rounding of the stored grid, every occasion of both open groups replayed, a part of each group
formed again bit for bit, and rows that their checkers accept. The counts of the chain are
stated in NOTE lines: they are of validation entries and no result.

    python tests/integration/further_sources.py --config configs/integration/further_sources_check.json --plan
    python tests/integration/further_sources.py --config configs/integration/further_sources.json \\
        --output-dir results/runs/RUN/further_sources [--job results/runs/i09-sources-HASH]

The driver starts no demonstration, launches no receiver and reads no held-out entry.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import further_sources as fs  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing.sources import further  # noqa: E402
import further_stage as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/further_sources/v1"
GRADE_SCHEMA = "integration-grade/v1"
INDEX, SELECTOR = fs.INDEX, fs.SELECTOR
MODES = ("probe", "sources")
CASES = {"probe": ("study", "job", "records", "family", "refusals", "cost"),
         "sources": ("study", "job", "records", "family", "refusals")}
NEEDS = {"job": ("study",), "records": ("study", "job"), "family": ("study", "job"), "refusals": ("study", "job"),
         "cost": ("study", "job")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "expect"}
EXPECT_FIELDS = {"cells", "card", "both", "flat_channel_within", "sets_of_protocol", "occasions", "window_negatives",
                 "conditions"}
CARD_FIELDS = ("blocks", "occupied_mhz", "delay_bin_ns", "pilots")
FAMILY_FILE = "source_family.json"


class ConfigError(ValueError):
    pass


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def load_config(path):
    """The configuration of the step. A file with a base names another file and the fields it replaces."""
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding="ascii"))
        if isinstance(config, dict) and "base" in config:
            merged = json.loads((path.parent / config["base"]).read_text(encoding="ascii"))
            merged.update({key: value for key, value in config.items() if key != "base"})
            config = merged
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES:
        raise ConfigError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR}")
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != EXPECT_FIELDS or list(expect["cells"]) != list(fs.CELL_SHORT) \
            or set(expect["card"]) != set(fs.SOURCES) \
            or any(set(expect["card"][source]) != set(fs.CELL_SHORT) for source in fs.SOURCES) \
            or any(set(expect["card"][source][cell]) != set(CARD_FIELDS) for source in fs.SOURCES for cell in fs.CELL_SHORT):
        raise ConfigError("expect names both cells and, for each of the six sources at each cell, the figures of the card")
    return config


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        detail = tool.printable(detail, 1200)
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {tool.printable(detail, 1200)}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def refused(action):
    """The message of the refusal that an action raises, or None where it raises none."""
    try:
        action()
    except (fs.FurtherSourcesError, further.SourceError, ws.WorkshopError, tool.JobError, ValueError) as error:
        return str(error)
    return None


def planned_cells(records):
    cells = [json.loads(text) for text in (ROOT / records / ws.CELLS_FILE).read_text(encoding="ascii").splitlines()
             if text.strip()]
    return fs.planned_cells(cells)


# ---------------------------------------------------------------- study
def card_of(found):
    return {"blocks": found["band"]["blocks"], "occupied_mhz": round(found["band"]["occupied_hz"] / 1e6, 2),
            "delay_bin_ns": round(found["resolution"]["delay_bin_ns"], 1), "pilots": found["band"]["pilots_per_occasion"]}


def mask_vectors(profiles):
    """The masks of the card, each as (what, holds)."""
    from ocudu_cuda_isac.episodes import cell as cells

    made = []
    for name, profile in profiles.items():
        grid = profile["carrier"]["grid_size_rb"]
        entry = profile["sources"]["pdcch_dmrs"]
        found = further.mask("pdcch_dmrs", entry["configuration"], grid)
        made.append((f"{name}: PDCCH DM-RS lies on subcarriers 1, 5 and 9 of every block of its REGs",
                     sorted({subcarrier % 12 for _, subcarrier in found}) == [1, 5, 9]
                     and len(found) == 3 * entry["band"]["blocks"] * len({symbol for symbol, _ in found})))
        entry = profile["sources"]["pucch_dmrs"]
        found = further.mask("pucch_dmrs", entry["configuration"], grid)
        made.append((f"{name}: PUCCH format 2 DM-RS lies on subcarriers 1, 4, 7 and 10",
                     sorted({subcarrier % 12 for _, subcarrier in found}) == [1, 4, 7, 10]))
        first = dict(entry["configuration"], format=1, start_symbol_index=0, nof_symbols=14)
        found = further.pucch_mask(first, grid)
        made.append((f"{name}: PUCCH format 1 DM-RS fills all twelve subcarriers on alternate symbols from the first",
                     sorted({symbol for symbol, _ in found}) == list(range(0, 14, 2)) and len(found) == 7 * 12))
        zero = dict(entry["configuration"], format=0)
        said = refused(lambda zero=zero, grid=grid: further.pucch_mask(zero, grid))
        made.append((f"{name}: PUCCH format 0 carries no DM-RS and is refused ({said})", said is not None))
        pdsch = cells.source_elements(profile["sources"]["pdsch_dmrs"])
        made.append((f"{name}: PDSCH type-1 DM-RS matches the comb of PUSCH",
                     pdsch == cells.source_elements(profile["sources"]["pusch_dmrs"])))
        for source in fs.SOURCES:
            entry = profile["sources"][source]
            made.append((f"{name}: the mask of {source} in the source module is that of the cell profile",
                         further.mask_sha256(further.mask(source, entry["configuration"], grid)) == cells.mask_sha256(entry)))
    return made


def sets_not_of_protocol(plan, protocol):
    """The sets of a plan that are not those of the protocol, each with both hashes.

    A set is held by the hash of its manifest file, as the plan resolved it and as the protocol
    records it: the driver of I-07 compares the same two. The manifest itself carries no hash.
    """
    other = []
    for item in plan["cells"].values():
        held = (protocol["sets"].get(item["set"]) or {}).get("sha256")
        if item["set_manifest_sha256"] != held:
            other.append(f"{item['set']} is {str(item['set_manifest_sha256'])[:16]}, and the protocol holds "
                         f"{str(held)[:16]}")
    return other


def run_study(setup, grader):
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import research_set as research

    name, config = "study", setup["config"]
    expect = config["expect"]
    probe = config["mode"] == "probe"
    plan, study, protocol = tool.resolve(ROOT / config["study"], probe=probe)
    setup.update(plan=plan, study=study, protocol=protocol)
    grader.check(name, "declared", list(plan["cells"]) == expect["cells"] and plan["sources"] == list(fs.SOURCES),
                 f"the study {plan['study']['path']} {plan['study']['sha256'][:16]} names the six sources in the order of "
                 f"the card, {', '.join(plan['sources'])}, at {' and '.join(plan['cells'])}; plan {plan['sha256'][:16]} "
                 f"in the mode {plan['mode']}")
    wrong = []
    for source in fs.SOURCES:
        for cell in plan["cells"]:
            found, wanted = card_of(plan["cells"][cell]["sources"][source]), expect["card"][source][cell]
            if found != wanted:
                wrong.append(f"{source} at {cell}: {found}, and the card states {wanted}")
    both = plan["cells"][expect["cells"][0]]["sources"][fs.SOURCES[0]]
    figures = {"occasions_per_second": round(both["cadence"]["occasions_per_second"], 6),
               "window_span_ms": round(1e3 * both["cadence"]["window"]["span_s"], 6),
               "unambiguous_path_rate_m_s": round(both["resolution"]["unambiguous_path_rate_m_s"], 2)}
    if figures != expect["both"]:
        wrong.append(f"both cells: {figures}, and the card states {expect['both']}")
    grader.check(name, "card", not wrong,
                 "the figures of the card follow from the profiles: one block spans 0.36 MHz with 2,777.8 ns, a CORESET "
                 "of 24 blocks 8.64 MHz with 115.7 ns, the SSB 20 blocks and 7.2 MHz with 138.9 ns at both cells, and "
                 "the PDSCH DM-RS of ota_100mhz 98.28 MHz" if not wrong else "; ".join(wrong[:3]))
    vectors = mask_vectors({cell: cells.load(cell) for cell in plan["cells"]})
    failed = [what for what, holds in vectors if not holds]
    grader.check(name, "masks", not failed, f"{len(vectors)} mask vectors of the card hold at both cells" if not failed
                 else f"{len(failed)} of {len(vectors)} mask vectors fail, first: {failed[0]}")
    mine = planned_cells(config["records"])
    wanted = {fs.row_id(cell, source) for cell in plan["cells"] for source in fs.SOURCES}
    grader.check(name, "cells", set(mine) == wanted,
                 f"the cell list names {INDEX} in {len(mine)} planned cells of {fs.FAMILY}, one for each source at each "
                 "cell" if set(mine) == wanted else
                 f"the cell list names {sorted(mine)}, and the step builds {sorted(wanted)}")
    said = refused(lambda: ws.check_read("held_out", protocol))
    grader.check(name, "rule 1", said is not None,
                 f"a read of held_out under the draft protocol is refused ({said})" if said else
                 "a held-out entry can be read under a draft protocol")
    absent = [cell for cell, item in plan["cells"].items() if item["set_manifest_sha256"] is None]
    if absent:
        grader.check(name, "sets", False, f"the set of {absent[0]} is not traced on this host "
                                          f"({plan['cells'][absent[0]]['set_dir']})")
        return False
    if expect["sets_of_protocol"]:
        other = sets_not_of_protocol(plan, protocol)
        grader.check(name, "sets", not other, "both sets are those whose hashes the protocol holds" if not other
                     else "; ".join(other))
    else:
        grader.note(name, "the sets are read as this host holds them: the configuration does not ask for those of the "
                          "protocol")
    return not grader.failed(name)


# ---------------------------------------------------------------- job
def run_job(setup, grader):
    name, config, plan = "job", setup["config"], setup["plan"]
    if config["mode"] == "probe":
        job = setup["out"] / "job"
        lines = []
        status = tool.run(plan, setup["study"], setup["protocol"], job, host_held=setup["host_held"], say=lines.append)
        (setup["out"] / "job.log").write_text("\n".join(tool.printable(line, 2000) for line in lines) + "\n",
                                              encoding="ascii")
        setup["job"] = job
        return grader.check(name, "quick job", status == 0 and tool.complete(plan, job),
                            f"the quick job ran every stage of every source at both cells on "
                            f"{plan['take']['training']} training and {plan['take']['validation']} validation entries of "
                            "each set (job.log)" if status == 0 else "the quick job is not complete (job.log)")
    job = Path(setup["job_arg"]) if setup["job_arg"] else tool.default_job(plan)
    setup["job"] = job
    if not (job / "job.json").is_file():
        return grader.check(name, "job", False,
                            f"{tool.shown(job)} holds no job of the plan {plan['sha256'][:16]}: run the quick check, "
                            "commit, then python scripts/further_stage.py run --cost <check run>/further_sources/cost.json")
    known = tool.read_json(job / "job.json")
    same = (known.get("plan") or {}).get("sha256") == plan["sha256"]
    grader.check(name, "plan", same, f"the job in {tool.shown(job)} is that of the plan {plan['sha256'][:16]} of this tree"
                 if same else f"the job holds the plan {str((known.get('plan') or {}).get('sha256'))[:16]}, and the tree "
                              f"resolves {plan['sha256'][:16]}: the study or a set changed after the job ran")
    grader.check(name, "complete", tool.complete(plan, job),
                 "every stage of every source has its record at both cells, and the records of the step are written"
                 if tool.complete(plan, job) else "the job is not complete: python scripts/further_stage.py status")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=False).stdout.strip() or None
    if known.get("commit") != commit:
        grader.note(name, f"the job was created at the commit {str(known.get('commit'))[:7]} and the gate runs at "
                          f"{str(commit)[:7]}: what the gate forms again is formed at its own commit (rule 27)")
    return not grader.failed(name)


# ---------------------------------------------------------------- records
def run_records(setup, grader):
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    name, plan, job, out = "records", setup["plan"], setup["job"], setup["out"]
    expect, quick = setup["config"]["expect"], setup["config"]["mode"] == "probe"
    matrix, chains = tool.read_json(job / tool.MATRIX_FILE), tool.read_json(job / tool.CHAINS_FILE)
    said = refused(lambda: (fs.check_matrix(matrix), fs.check_chains(chains)))
    grader.check(name, "checker", said is None,
                 f"source_matrix.json holds {len(matrix['rows'])} rows and source_chains.json {len(chains['rows'])}, and "
                 "their checkers accept every one" if said is None else f"a record is refused: {said}")
    if said is not None:
        return False
    for file in (tool.MATRIX_FILE, tool.CHAINS_FILE, tool.REGISTRY_FILE):
        shutil.copy(job / file, out / file)
    by_row = {(row["source"], row["cell"]): row for row in matrix["rows"]}
    by_chain = {row["id"]: row for row in chains["rows"]}
    setup.update(matrix=matrix, chains=chains)
    for cell in plan["cells"]:
        profile = cells.load(cell)
        rows_of_set = tool.read_json(job / cell / tool.ENTRIES_FILE)["entries"]
        by_episode = {row["episode_id"]: row for row in rows_of_set}
        staged, problems, formed = [], [], {"parts": 0, "occasions": 0, "o1": 0, "o2": 0, "elements": 0}
        verified = 0
        for source in plan["sources"]:
            row = by_row[(source, cell)]
            if row["state"] == "blocked":
                grader.note(name, f"{cell} {source}: blocked, with the reason that the run showed: {row['reason']}")
                continue
            staged.append(source)
            found = tool.read_json(job / cell / tool.FIXTURE_FILE)["sources"][source]["fixture"]
            replay = tool.read_json(job / cell / source / tool.RECORDS["replay"])
            try:
                reference = evaluator.Reference(found, profile, verify=True)
                if found["values"]["values_that_differ"] != 0:
                    problems.append(f"{source}: {found['values']['values_that_differ']} values of the transmit grid differ "
                                    "from the source module")
                if (source in further.UPLINK) != (found["proof"] is not None):
                    problems.append(f"{source}: the proof of the receiver of the pin is " +
                                    ("missing" if found["proof"] is None else "stated for a generated source"))
                flat = replay["flat_channel"]["largest_relative_error"]
                if not flat <= expect["flat_channel_within"]:
                    problems.append(f"{source}: a flat channel is recovered within {flat:.3g}, beyond "
                                    f"{expect['flat_channel_within']:g}")
                gap = fs.whole(row)
                if gap:
                    problems.append(f"{source}: {gap}")
                if not quick:
                    counted = row["eligible"]
                    if {role: counted["occasions"][role]["of"] for role in ws.OPEN_GROUPS} != expect["occasions"] \
                            or counted["units"]["window"]["validation_negatives"] != expect["window_negatives"] \
                            or any(len(row["inputs"]["conditions"][role]) != expect["conditions"] for role in ws.OPEN_GROUPS):
                        problems.append(
                            f"{source}: the replay holds "
                            f"{ {role: counted['occasions'][role]['of'] for role in ws.OPEN_GROUPS} } occasions, "
                            f"{counted['units']['window']['validation_negatives']} validation negatives and "
                            f"{[len(row['inputs']['conditions'][role]) for role in ws.OPEN_GROUPS]} conditions, and the "
                            f"approved budget of I-03 gives {expect['occasions']}, {expect['window_negatives']} and "
                            f"{expect['conditions']} in each group")
                # Every hash of every part again, and one part of each group formed again from the set.
                first = {}
                for part in replay["parts"]:
                    opened = evaluator.Part(job / cell / source / "replay" / part["name"], verify=True)
                    verified += 1
                    if any(opened.record["files"][key]["sha256"] != part["files"][key]["sha256"]
                           for key in evaluator.OUTPUTS):
                        problems.append(f"{source} {part['name']}: the part is not the one that the replay binds")
                    if part["role"] not in first:
                        first[part["role"]] = True
                        again = evaluator.control(opened, by_episode, reference, row["processor"]["planes"])
                        formed["parts"] += 1
                        formed["occasions"] += again["occasions"]
                        formed["elements"] += again["o1"]["elements"] + again["o2"]["elements"]
                        formed["o1"] += again["o1"]["differ"]
                        formed["o2"] += again["o2"]["differ"] + again["o2"]["validity_differs"]
                    opened.close()
            except evaluator.SourceStageError as error:
                problems.append(f"{source}: {error}")
        grader.check(name, f"{cell} masks", len(staged) > 0 and all(
            len(set(by_row[(source, cell)]["mask"]["agree"].values())) == 1 for source in staged),
            f"{len(staged)} of {len(plan['sources'])} sources are staged, and the mask of each is one digest of three: the "
            "generator of the pin, the source module and the cell profile (" + ", ".join(
                f"{source} {by_row[(source, cell)]['mask']['elements']} {by_row[(source, cell)]['mask']['sha256'][:8]}"
                for source in staged) + ")")
        grader.check(name, f"{cell} replay", not problems,
                     f"the transmit grid of every staged source holds the values of the source module with none that "
                     f"differs, a flat channel is recovered within {expect['flat_channel_within']:g}, and every occasion "
                     f"of both open groups is replayed; {verified} parts have the hashes that the job bound"
                     if not problems else f"{len(problems)} problem(s), first: {problems[0]}")
        grader.check(name, f"{cell} formed again", formed["parts"] > 0 and formed["o1"] == 0 and formed["o2"] == 0,
                     f"{formed['parts']} parts, one of each group of each staged source, were formed again from the set: "
                     f"{formed['o1']} values of O1 and {formed['o2']} of O2 differ in {formed['occasions']} occasions and "
                     f"{formed['elements']} elements")
        proof = by_row[("pucch_dmrs", cell)]
        if proof["state"] == "staged":
            found = proof["processor"]["proof"]
            grader.check(name, f"{cell} pucch proof", found["passed"] is True,
                         f"on the unity channel the DM-RS estimator of the pin's PUCCH receiver returns one within "
                         f"{found['largest_difference_to_one']:.2g} on {found['rx_ports']} ports (tolerance "
                         f"{found['tolerance']:g}), with a time alignment of at most {found['largest_time_alignment_s']:.2g} s")
        wrong, same = [], True
        for source in staged:
            row = by_chain[fs.row_id(cell, source)]
            if row["state"] != "decided":
                wrong.append(f"{source}: the row of the chain is {row['state']}: {row['reason']}")
                continue
            point = row["operating_point"]
            if not quick and point["negatives"] != expect["window_negatives"]:
                wrong.append(f"{source}: the operating point is frozen on {point['negatives']} validation negatives, and "
                             f"the approved budget of I-03 gives {expect['window_negatives']}")
            same = same and point["allowed"] == point["common"]["allowed"]
        grader.check(name, f"{cell} chain", not wrong,
                     "the delay-Doppler chain is fitted and thresholded on every staged source, with an oracle row beside "
                     "it" + ("" if quick else f", each on {expect['window_negatives']} validation negatives"
                             + (": the target that they resolve allows what the common target of the family allows, so a "
                                "row has one threshold that is stated twice" if same else ""))
                     if not wrong else "; ".join(wrong[:3]))
        for source in staged:
            row, oracle = by_chain[fs.row_id(cell, source)], by_chain[fs.row_id(cell, source, True)]
            if row["state"] != "decided":
                continue
            found, levels, point = row["detection"], row["by_condition"]["snr_db"], row["operating_point"]
            fidelity = by_row[(source, cell)]["controls"]["o2_against_the_stored_channel"]
            grader.note(name, f"{cell} {source}" + (" (simulated reception)" if fs.DOWNLINK_LABEL in row["labels"] else "")
                        + f": {row['band']['occupied_hz'] / 1e6:.2f} MHz, the chain reads {row['view']['count']} pilots on "
                          f"{len(row['view']['symbols'])} symbol(s), acquisition {row['window']['acquisition_ms']:.2f} ms; "
                          f"on validation entries, no result: {found['target_present']['detected']} of "
                          f"{found['target_present']['of']} detected with {found['target_absent']['alerts']} alert(s) of "
                          f"{found['target_absent']['of']}, where its operating point allows {point['allowed']} ("
                        + ", ".join(f"{tally[0]} of {tally[1]} at {level} dB" for level, tally in levels.items())
                        + f"), area under the curve {row['area_under_curve']:.4f}"
                        + ("" if row["floor"]["holds"] else f", UNDER the floor {row['floor']['floor']} of rule 14: reported "
                                                            "as that, and no blocked row")
                        + f"; the oracle finds moving power in {oracle['detection']['target_present']['detected']} of "
                          f"{oracle['detection']['target_present']['of']} target-present and "
                          f"{oracle['detection']['target_absent']['alerts']} of {oracle['detection']['target_absent']['of']} "
                          "target-absent windows; O2 against the stored channel "
                        + ", ".join(f"{found['error_db']:.2f} dB at {level} dB" for level, found in fidelity.items()
                                    if found["error_db"] is not None))
    return not grader.failed(name)


# ---------------------------------------------------------------- family
def kept_row(study, source, cell):
    """The row of an entry that an earlier step built, from its kept job: (row or None, why it was not read or None)."""
    kept = study["control"][source]
    job = ROOT / kept["job"]
    path = job / cell / kept["record"]
    if not job.is_dir():
        return None, f"the kept job of {kept['index']}, {kept['job']}, is not on this host"
    if not path.is_file():
        raise fs.FurtherSourcesError(f"the kept job of {kept['index']} holds no {cell}/{kept['record']}")
    wanted = kept["row"].format(short=fs.CELL_SHORT[cell])
    rows = [row for row in tool.read_json(path).get("rows", []) if row.get("id") == wanted]
    if len(rows) != 1:
        raise fs.FurtherSourcesError(f"{tool.shown(path)} holds {len(rows)} rows {wanted}")
    return rows[0], None


def run_family(setup, grader):
    name, study, out = "family", setup["study"], setup["out"]
    quick = setup["config"]["mode"] == "probe"
    chains = setup.get("chains") or tool.read_json(setup["job"] / tool.CHAINS_FILE)
    tables, problems, read = [], [], 0
    for cell in setup["plan"]["cells"]:
        entries, not_read = {}, {}
        for source in (fs.CONTROL_SOURCE, fs.SRS_SOURCE):
            try:
                row, why = kept_row(study, source, cell)
                if row is None:
                    not_read[source] = why
                else:
                    entries[source] = fs.kept_entry(source, row, study["control"][source]["index"])
                    read += 1
            except (fs.FurtherSourcesError, ValueError, OSError) as error:
                problems.append(f"{source} at {cell}: {error}")
                not_read[source] = str(error)
        for row in chains["rows"]:
            if row["cell"] == cell and row["role"] == fs.FAMILY:
                entries[row["source"]] = fs.entry_of_chain_row(row)
        tables.append(fs.family_table(cell, entries, study["targets"]["common"], not_read))
    write_json(out / FAMILY_FILE, {"schema": "source-family-record/v1", "index": INDEX, "family": fs.FAMILY,
                                   "mode": setup["config"]["mode"], "tables": tables, "label": fs.LABEL, "graded": False})
    grader.check(name, "table", not problems,
                 f"{FAMILY_FILE}: the entries of {fs.FAMILY} side by side at each cell, the six of this step from its job "
                 f"and {read} kept row(s) of {fs.CONTROL_SOURCE} and {fs.SRS_SOURCE} read from the jobs of I-06.5 and of "
                 "I-08; the table pairs nothing and ranks nothing" if not problems else
                 f"a kept job is on this host and its row is not read: {problems[0]}")
    for table in tables:
        for entry in table["entries"]:
            if entry["state"] == "not_read":
                grader.note(name, f"{table['cell']} {entry['source']}: not read: {entry['reason']}")
        said = []
        for entry in table["entries"]:
            if entry["state"] != "decided":
                continue
            found = entry["at_the_common_target"]
            said.append(f"{entry['source']} {found['detected']} of {found['target_present']} with {found['alerts']} of "
                        f"{found['target_absent']}" + (" (under the floor)" if entry["under_floor"] else ""))
        grader.note(name, f"{table['cell']}, at the common target of {table['common_target']['alerts']} alerts of "
                          f"{table['common_target']['of']}, on validation entries, no result"
                    + (", and the six of this step on the few entries of the quick job" if quick else "") + ": "
                    + "; ".join(said))
    return not grader.failed(name)


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    name, job, out, plan = "refusals", setup["job"], setup["out"], setup["plan"]
    matrix, chains = tool.read_json(job / tool.MATRIX_FILE), tool.read_json(job / tool.CHAINS_FILE)
    staged = [row for row in matrix["rows"] if row["state"] == "staged"]
    decided = [row for row in chains["rows"] if row["state"] == "decided" and row["role"] == fs.FAMILY]
    if not staged or not decided:
        return grader.check(name, "seeded", False, "no source is staged: there is no row to seed a fault into")
    down = next((row for row in staged if row["link_direction"] == "downlink"), staged[0])

    def changed(row, **fields):
        made = copy.deepcopy(row)
        made.update(fields)
        return made

    faults = [
        ("a row of a source that carries a detection", lambda: fs.check_row(changed(staged[0], detection={}))),
        ("a mask whose digest of the pin differs from the cell profile",
         lambda: fs.check_row(changed(staged[0], mask=dict(staged[0]["mask"], agree=dict(staged[0]["mask"]["agree"],
                                                                                          pin="0" * 64))))),
        ("a downlink row without the label simulated_reception", lambda: fs.check_row(changed(down, labels=[]))),
        ("a staged row that names an executed estimate",
         lambda: fs.check_row(changed(staged[0], evidence=dict(staged[0]["evidence"], o3_executed={"yields": True})))),
        ("a matrix without one of the six sources",
         lambda: fs.check_matrix(dict(matrix, rows=[row for row in matrix["rows"] if row["source"] != fs.SOURCES[-1]]))),
        ("a row of the chain on held-out entries", lambda: fs.check_chain_row(changed(decided[0], group="held_out"))),
        ("a row of the chain with more alerts than its operating point allows",
         lambda: fs.check_chain_row(changed(decided[0], detection=dict(decided[0]["detection"], target_absent=dict(
             decided[0]["detection"]["target_absent"], alerts=decided[0]["operating_point"]["allowed"] + 1,
             quiet=decided[0]["detection"]["target_absent"]["eligible"] - decided[0]["operating_point"]["allowed"] - 1))))),
        ("a row of the chain without the acquisition time of its window",
         lambda: fs.check_chain_row(changed(decided[0], window={"occasions": 8}))),
        ("a source under the floor that is not reported as that",
         lambda: fs.check_chain_row(changed(decided[0], under_floor=not decided[0]["under_floor"]))),
        ("PUCCH format 0 as a pilot source",
         lambda: further.pucch_mask(dict(cells.load("demo_20mhz")["sources"]["pucch_dmrs"]["configuration"], format=0), 51)),
        ("two sources that claim one element of a slot",
         lambda: further.claims({"csi_rs": (3, [(4, 0)]), "prs": (3, [(4, 0)])})),
    ]
    missed = []
    for what, action in faults:
        said = refused(action)
        if said is None:
            missed.append(what)
    grader.check(name, "rows", not missed, f"{len(faults)} seeded faults of a row, a record or an entry are each refused"
                 if not missed else f"{len(missed)} seeded fault(s) pass, first: {missed[0]}")
    # A reference of zero power, a fixture with one changed value and a part with one changed byte, on copies.
    cell = staged[0]["cell"]
    profile, source = cells.load(cell), staged[0]["source"]
    zero = dict(profile["sources"]["pdsch_dmrs"]["configuration"], amplitude=0.0)
    said = refused(lambda: further.occasion("pdsch_dmrs", zero, profile["sources"]["pdsch_dmrs"]["slot"],
                                            profile["carrier"]["grid_size_rb"]))
    grader.check(name, "zero power", said is not None, f"a reference of zero power is refused ({said})" if said else
                 "a reference of zero power was built")
    scratch = out / "refusal-scratch"
    target = scratch / "fixture"
    shutil.copytree(job / cell / "fixture" / source, target)
    (target / "source.json").unlink()
    report = tool.read_json(target / evaluator.NATIVE_REPORT)
    item = report["sources"][0]["occasions"][0]
    data = bytearray((target / item["x"]["file"]).read_bytes())
    place = next(index for index in range(0, len(data), 8) if any(data[index:index + 8]))
    data[place + 3] ^= 0x80
    (target / item["x"]["file"]).write_bytes(bytes(data))
    byte = refused(lambda: _bind(evaluator, target, profile, source))
    item["x"]["sha256"] = tool.digest(target / item["x"]["file"])
    (target / evaluator.NATIVE_REPORT).write_text(json.dumps(report), encoding="ascii")
    value = refused(lambda: _bind(evaluator, target, profile, source))
    grader.check(name, "fixture", byte is not None and value is not None and "differ" in value,
                 f"a transmit grid with one changed value is refused by its hash ({byte}), and under a report that binds "
                 f"the changed file by its values ({value})" if byte and value else
                 "a changed transmit grid was bound")
    part = tool.read_json(job / cell / source / tool.RECORDS["replay"])["parts"][0]["name"]
    target = scratch / "part"
    shutil.copytree(job / cell / source / "replay" / part, target)
    data = bytearray((target / evaluator.O2_FILE).read_bytes())
    data[len(data) // 3] ^= 1
    (target / evaluator.O2_FILE).write_bytes(bytes(data))
    byte = refused(lambda: _open(evaluator, target))
    shutil.rmtree(scratch)
    grader.check(name, "archive", byte is not None,
                 f"a part with one changed byte of its least squares is refused by its hash ({byte})" if byte else
                 "a part with a changed archive was opened")
    return not grader.failed(name)


def _bind(evaluator, directory, profile, source):
    try:
        return evaluator.bind_fixture(directory, profile, source)
    except evaluator.SourceStageError as error:
        raise ValueError(str(error)) from None


def _open(evaluator, directory):
    try:
        return evaluator.Part(directory, verify=True)
    except evaluator.SourceStageError as error:
        raise ValueError(str(error)) from None


# ---------------------------------------------------------------- cost
def run_cost(setup, grader):
    name, out = "cost", setup["out"]
    whole, study, protocol = tool.resolve(ROOT / setup["config"]["study"], probe=False)
    cost = tool.cost_of(setup["plan"], setup["job"], whole, protocol, study)
    write_json(out / "cost.json", cost)
    grader.check(name, "written", cost["hours"] > 0 and cost["bytes"] > 0,
                 f"cost.json: the job of the plan {whole['sha256'][:16]} is estimated at {60 * cost['hours']:.1f} min and "
                 f"{cost['bytes'] / 1e9:.2f} GB on {cost['host']}, as one process on the CPU: " + "; ".join(
                     f"{cell}: {item['entries']} entries, {item['occasions_per_source']} occasions of each source, "
                     f"{60 * item['hours']:.1f} min" for cell, item in cost["cells"].items())
                 + ". An estimate, measured by the quick job of this run, and no expectation of the gate")
    grader.note(name, ("the cost lies above the bound of the study: review it, and start the job with --approved-by NAME; "
                       if cost["needs_approval"] else "the cost lies below the bound of the study and needs no approval; ")
                + "commit the step and run the job outside the gate: python scripts/further_stage.py run --cost "
                  "<this run>/further_sources/cost.json; then make accept-i09")
    return not grader.failed(name)


def plan_only(config, args):
    probe = config["mode"] == "probe"
    plan, study, _ = tool.resolve(ROOT / config["study"], probe=probe)
    job = Path(args.job) if args.job else tool.default_job(plan)
    absent = tool.describe(plan, job if not probe else Path("<the run directory>/job"))
    mine = planned_cells(config["records"])
    print(f"  cell list: {len(mine)} planned cells of {fs.FAMILY} name {INDEX}: {', '.join(sorted(mine))}")
    build = ROOT / study["replay"]["adapter_build"]
    print(f"  tool: {tool.shown(build / tool.TOOL)} " + ("exists" if (build / tool.TOOL).is_file() else
                                                         "is not built on this host: the gate rebuilds the adapter"))
    for source, kept in study["control"].items():
        print(f"  kept row of {source}: {kept['job']} " + ("is on this host" if (ROOT / kept["job"]).is_dir() else
                                                           "is not on this host: the table states it as not read"))
    if not probe:
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    if len(mine) != len(fs.CELL_SHORT) * len(fs.SOURCES):
        raise ConfigError(f"the cell list does not name {INDEX} once for each of the six sources at each cell")
    print(f"further_sources: the plan resolves in the mode {config['mode']}; {absent} set(s) are not traced on this host; "
          "nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode sources: the directory of the job (default: that of its plan)")
    parser.add_argument("--host-free", action="store_true",
                        help="mode probe outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, fs.FurtherSourcesError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"further_sources: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "further_sources: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"further_sources: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "job_arg": args.job, "host_held": not args.host_free}
    runners = {"study": run_study, "job": run_job, "records": run_records, "family": run_family,
               "refusals": run_refusals, "cost": run_cost}
    ran = {}
    for case in names:
        before = len(grader.results)
        lacking = [other for other in NEEDS.get(case, ()) if not ran.get(other)]
        if lacking:
            grader.check(case, "blocked", False, f"the case {lacking[0]} did not pass: the case was not run")
            ran[case] = False
            continue
        try:
            passed = runners[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            passed = False
        if len(grader.results) == before:
            grader.check(case, "driver", False, "the case produced no check")
        ran[case] = bool(passed)
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: the job of this host is not complete or a record is refused",
        "acceptance": "build accepted: the rows of the six further sources are written at both cells; nothing is graded "
                      "but the floor of rule 14" if mode == "sources" else
                      "no acceptance: the quick job closes the step's check, and the job itself runs outside the gate",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "job": tool.shown(setup["job"]) if setup.get("job") else None,
        "plan_sha256": setup["plan"]["sha256"] if setup.get("plan") else None, "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": tool.digest(args.config)},
        "launched": "the quick job: source_fixture of the rebuilt adapter on the CPU, and the offline replay"
                    if mode == "probe" else "nothing: the records of the job were read and verified",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"further_sources: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
