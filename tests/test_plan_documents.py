"""Check the plan of the project: four documents under docs/dev and the index that says where each sprint is.

Until 2026-12-07 the plan was one file, docs/dev/DEVELOPMENT.md. It is now the record of the demonstration, the
digital twin study and the over-the-air evaluation, and DEVELOPMENT.md is their index. A ticket keeps its ID
wherever it is scheduled, so three things can go wrong when a card moves and are checked here: a card is lost or
written twice, the index names another place than the one a card is in, and a link somewhere in the checkout
points at a file or an anchor that is gone. No environment, compiler or Git is needed.

Since 2026-12-08 two more things are checked. The twin document and the over-the-air document each hold an
implementation index, the order of their work: its steps count upward, each names tickets that have a card, none
starts from a later step, every card of the document is held by a step, and the index of the plan names the steps
of each ticket. And every card that the single plan held still opens with the lines it had on 2026-12-01: a
requirement is added to behind them, and is never rewritten or dropped.

Since 2026-12-09 the plan is four documents. The workshop paper was cut out of the twin document as a document of
its own, with an implementation index I-01 to I-17. It holds no card: each of its steps is a lean pass of tickets
whose cards stay in the twin document. Checked here: its steps count upward and each has a section, it starts only
from steps of the twin that are accepted, every ticket it names has its card in the twin document, and that card
says, in a bullet of that date, which steps hold its pass, so that what a pass leaves out stays a requirement.

Since 2026-12-11 the workshop document may hold a half step, as I-06.5: work that corrects or completes a step
and is closed by the gate of that step, run once more. It is no step of the count. Checked here: its row and its
section stand directly behind those of the step it completes, it starts from that step alone and names its gate,
every ticket it names has its card in the twin document, and that card says so in one dated bullet that links the
section. The index of the plan names the steps of a ticket and no half step.

Since 2026-12-16 the plan is five documents. The review of the draft of the workshop paper added three steps to
that paper, in a document of their own, the review addendum. It holds no card either, and its implementation index
continues that of the workshop document: its first step is the one behind the last step there, so that the gate
of a step and its run directory serve it as they are, and no index is used twice. Checked here: its steps count
upward from there and each has a section, it starts only from steps that are accepted and from its own earlier
ones, every ticket it names has its card in the twin document, and that card names the pass in one bullet of that
date, so that what the pass leaves out stays a requirement.

Since 2026-12-24 the workshop paper is submitted and the twin document is written on it. Three tickets and nine
steps were added to it, and the steps stand behind its last one, since an index is never renumbered: the documents,
the gates and the pages that the reduction of the workshop paper holds by hash name steps by their index. Some of
the nine are built before steps that were there, so the number of a step no longer says when it is built. Two things
are checked for it. A step that stood in the index before that day may start from a step that was added on it, and
no other row starts from a later step. And the twin document holds an order of resumption: a table that names every
step without a date of acceptance once, with no step before a step that it starts from, so that the first of its
rows whose step has no date is the step to build next, and the table is not edited when a step is accepted.
"""

import hashlib
import re
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "docs" / "dev"
INDEX = DEV / "DEVELOPMENT.md"
DEMO = DEV / "DEVELOPMENT_DEMO.md"
TWIN = DEV / "DEVELOPMENT_DIGITAL_TWIN.md"
OTA = DEV / "DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md"
WS = DEV / "DEVELOPMENT_INFOCOM_WS.md"
PEER = DEV / "DEVELOPMENT_PEER_REVIEW.md"
PLAN = (INDEX, DEMO, WS, PEER, TWIN, OTA)

# The cards that the demonstration built and accepted. They stay in its record.
BUILT = ("S0.1", "S0.2", "S0.3", "S1.1", "S1.2", "S2.1", "S2.2", "S2.3", "S2.4", "S3.1", "S3.2", "S3.3", "S3.4",
         "S3.5", "S3.6", "S4.1", "S4.2", "S4.3", "S4.4", "S4.5", "S5.2")
# Where a link is looked for. The run directories, the environment and the fetched sources are never read.
TREES = ("docs", "experiments", "native", "patches", "tests", "scripts", "src", "configs", "gui", "environments",
         ".github")
TEXT = (".md", ".py", ".sh", ".json", ".yml", ".yaml", ".txt", ".html", ".toml", ".cfg")

CARD = re.compile(r"^### (S\d+\.\d+) ", re.M)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
NAMED = re.compile(r"DEVELOPMENT[A-Z_]*\.md")
ROW = re.compile(r"^\| (S\d+\.\d+) \| \[[^\]]+\]\(([^)#]+)#([^)]+)\) \|", re.M)
# A step of an implementation index: its index, its stage, the tickets it holds, what it builds, the steps it
# starts from, what closes it and the date of its acceptance.
STEP = re.compile(r"^\| ((?:DT|OTA|I)-\d\d) \|")
STEP_NAME = re.compile(r"\b(?:DT|OTA|I)-\d\d\b")
# A half step of the workshop document: I-<nn>.5 stands behind I-<nn> and is closed by its gate. STEP does not
# match its row, so it is no step of the count, and STEP_NAME reads its name as that of the step it completes.
HALF = re.compile(r"^\| (I-\d\d\.5) \|")
# The first step that was added to the twin document on 2026-12-24, behind the last step that it held. A step of a
# lower index may start from it or from a later one: the order of resumption says when each is built.
ADDED = 52
# A row of the order of resumption of the twin document: its place, then the step.
RESUMED = re.compile(r"^\| (\d+) \| (DT-\d\d) \|")
TICKET = re.compile(r"S\d+\.\d+")
HELD = re.compile(r"^\| (S\d+\.\d+) \| \[[^\]]+\]\([^)]+\) \| [^|]+ \| [^|]+ \|([^|]*)\|", re.M)
# The tickets whose card is in the twin document and which the over-the-air document performs a second time.
AGAIN = ("S4.6", "S5.6", "S9.1", "S9.2", "S9.3", "S9.4", "S9.5", "S11.2")
# The bullet by which a card of the twin document names its pass in the workshop document.
PASS = "- **Pass in the workshop paper (2026-12-09).**"
# The bullet by which a card of the twin document names its pass in the review addendum of the workshop paper.
REVIEW = "- **Pass in the review addendum (2026-12-16).**"
# The lines that each card had in the single plan of 2026-12-01, docs/dev/DEVELOPMENT.md at commit 94af03b, as the
# split of 2026-12-07 carried them: how many, and the first sixteen digits of the SHA-256 of those lines joined by
# line feeds. They are the first lines of the card wherever it is now, 335 in all. One of them, in S5.5, differs
# from the single plan by the target of a link. Eight more, in S4.3, S4.4 and S4.6, differ by the name of one
# page alone: the owner renamed ADVISOR_DEMO.md to CUSENSE-LIKE_DEMO.md on 2026-12-11, in docs/demo and in
# docs/interfaces, and the links of those lines follow it. A card is amended by a dated bullet behind these lines.
SINGLE = {
    "S0.1": (3, "2a18108c6f3cfcd4"), "S0.2": (3, "03447bd25c459c01"), "S0.3": (3, "eef9b8a127bf05ee"),
    "S1.1": (9, "6c4f6dcefbb371fc"), "S1.2": (2, "e7f947a591a8dba1"), "S2.1": (6, "7eaf6588a7582c93"),
    "S2.2": (7, "8375063356fc4294"), "S2.3": (9, "6fe710e0093fdcd5"), "S2.4": (10, "6b23c7df347023ef"),
    "S3.1": (8, "6fc39bb3d883074d"), "S3.2": (9, "ef3a7bf6564b4597"), "S3.3": (7, "6efd55d8009cf077"),
    "S3.4": (7, "4008bdfd68d80150"), "S3.5": (8, "ff09d96e6669a5a1"), "S3.6": (9, "8042932fb44a0f18"),
    "S4.1": (13, "8aca5e996128bc0e"), "S4.2": (10, "67132bf8899216c3"), "S4.3": (16, "6b8c9884933da34f"),
    "S4.4": (13, "d1034b783e0f4728"), "S4.5": (11, "8f3a7d7398b780ad"), "S4.6": (16, "0908456d9396e108"),
    "S5.1": (5, "2e7f9e6be142ac65"), "S5.2": (7, "24e6aba1a7f8b047"), "S5.3": (4, "e6b9de10cfeb99f6"),
    "S5.4": (4, "a9c0030106b55a9c"), "S5.5": (8, "bc138539b0bc83b3"), "S5.6": (5, "3c215eb567e5e317"),
    "S6.1": (4, "ce0e9fed9825ff9e"), "S6.2": (5, "5c45af27d6e46710"), "S6.3": (5, "beffb6d4da1e65af"),
    "S6.4": (4, "5e3d86b56d912050"), "S6.5": (5, "fdf591d4bcf87d94"), "S6.6": (5, "4ebc8936c48af533"),
    "S6.7": (4, "31aa4a8e9e127c1b"), "S6.8": (4, "50b8de5dbcb0a27f"), "S6.9": (5, "cf0d27487539b9b2"),
    "S6.10": (4, "2754afee7f36a513"), "S6.11": (5, "3b560c12164e31e3"), "S6.12": (4, "0375803ac5775899"),
    "S6.13": (4, "08cc70ebfd02af76"), "S7.1": (4, "e2a83247506de102"), "S7.2": (4, "587f6b71b013e0a1"),
    "S7.3": (4, "47011ca6ed9059e2"), "S8.1": (4, "89605e6e49b28385"), "S8.2": (4, "7d8f047cb6130f23"),
    "S9.1": (5, "ff718ae3304c2fc6"), "S9.2": (4, "0c9ecb2890680380"), "S9.3": (4, "3d839148c80df113"),
    "S10.1": (5, "ef4206cc05d5a3fc"), "S10.2": (5, "f2e873a984b35916"), "S10.3": (4, "c80b71df76b6aeec"),
    "S11.1": (4, "0a107797fe4fd327"), "S11.2": (5, "fc668f9184e404b1"), "S11.3": (4, "d77e9997b39c70a6"),
    "S11.4": (5, "363f14626d3bd8aa"),
}


def prose(path):
    """The lines of a document that are not inside a fenced block."""
    inside = False
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.lstrip().startswith("```"):
            inside = not inside
            continue
        if not inside:
            yield line


def slug(title):
    """The anchor that a renderer gives a heading: lower case, letters, digits, hyphens and underscores."""
    title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title.strip().lower())
    return re.sub(r"[^\w\- ]", "", title).replace(" ", "-")


def anchors(path):
    """Every anchor of a document: the ones it writes out, and the ones of its headings."""
    found, seen = set(), {}
    for line in prose(path):
        found.update(re.findall(r'<a id="([^"]+)"></a>', line))
        made = re.match(r"#{1,6} (.+)$", line)
        if made:
            name = slug(made.group(1))
            count = seen.get(name, 0)
            seen[name] = count + 1
            found.add(name if count == 0 else f"{name}-{count}")
    return found


def links(path):
    for number, line in enumerate(prose(path), 1):
        for target in LINK.findall(line):
            yield number, target


def problem(source, target, known):
    """Why a link of a document does not resolve, or None."""
    if re.match(r"[a-z][a-z0-9+.-]*:", target):
        return None
    name, _, anchor = target.partition("#")
    file = (source.parent / name).resolve() if name else source
    try:
        inside = file.relative_to(ROOT)
    except ValueError:
        return "it leaves the checkout"
    if inside.parts[:1] == ("ext",) and inside.name != "README.md" and inside.name != "lock.json":
        return None    # a pinned source: fetched on a lab host, absent on a hosted runner
    if not file.exists():
        return f"{inside} does not exist"
    if anchor and file.suffix == ".md":
        if file not in known:
            known[file] = anchors(file)
        if anchor not in known[file]:
            return f"{inside} has no anchor #{anchor}"
    return None


def documents():
    """Every Markdown file of the checkout that a person reads, outside the fetched sources."""
    found = sorted(ROOT.glob("*.md")) + [ROOT / "ext" / "README.md"]
    for tree in TREES:
        found += sorted((ROOT / tree).rglob("*.md"))
    return [path for path in found if path.is_file()]


def steps(path):
    """The rows of the implementation index of a document, each as its seven cells."""
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in prose(path) if STEP.match(line)]


def half_steps(path):
    """The rows of the half steps of an implementation index, each as its seven cells."""
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in prose(path) if HALF.match(line)]


def card_lines(path):
    """Ticket -> the lines of its card that are not empty, from the line behind its heading to the next heading."""
    found, current = {}, None
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith(("## ", "### ", "<a id=")):
            card = CARD.match(line + "\n")
            current = card.group(1) if card else None
            if current:
                found[current] = []
        elif current and line.strip():
            found[current].append(line)
    return found


class PlanDocumentTests(unittest.TestCase):
    def cards(self, path):
        found = CARD.findall(path.read_text(encoding="utf-8"))
        self.assertEqual(len(found), len(set(found)), f"{path.name} holds a card twice")
        return set(found)

    def test_the_documents_exist_and_do_not_name_the_project(self):
        # The working name lives on line 1 of the top-level README and nowhere else.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for path in PLAN + (Path(__file__),):
            self.assertTrue(path.is_file(), path.name)
            text = path.read_text(encoding="utf-8")
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), text.lower(), path.name)
        for path in (INDEX, WS, PEER, Path(__file__)):
            self.assertTrue(path.read_bytes().isascii(), path.name)

    def test_every_ticket_has_one_card_and_the_index_says_where_it_is(self):
        held = {path: self.cards(path) for path in (DEMO, TWIN, OTA)}
        self.assertEqual(self.cards(INDEX), set(), "the index holds no card")
        self.assertEqual(self.cards(WS), set(), "the workshop document holds passes: a card stays where it is")
        self.assertEqual(self.cards(PEER), set(), "the review addendum holds passes: a card stays where it is")
        for first, second in ((DEMO, TWIN), (DEMO, OTA), (TWIN, OTA)):
            self.assertEqual(held[first] & held[second], set(), f"{first.name} and {second.name} share a card")
        everything = held[DEMO] | held[TWIN] | held[OTA]
        rows = {ticket: (name, anchor) for ticket, name, anchor in ROW.findall(INDEX.read_text(encoding="utf-8"))}
        self.assertEqual(set(rows), everything, "the index and the cards name other tickets")
        for ticket, (name, anchor) in rows.items():
            home = DEV / name
            self.assertIn(ticket, held[home], f"the index sends {ticket} to {name}, which holds no such card")
            self.assertIn(anchor, anchors(home), f"{name} has no anchor #{anchor} for {ticket}")
            if home != DEMO:
                self.assertEqual(anchor, ticket.lower().replace(".", "-"), ticket)
        # The plan of 2026-12-01 had 55 tickets. An ID is never dropped and never used a second time.
        self.assertGreaterEqual(len(everything), 55)

    def test_the_record_of_the_demonstration_holds_what_it_built_and_nothing_later(self):
        self.assertEqual(self.cards(DEMO), set(BUILT))
        text = DEMO.read_text(encoding="utf-8")
        for phase in range(6):
            self.assertIn(f'<a id="phase-s{phase}"></a>', text)
        # The rules that the two other documents point at are in this one.
        for name in ("how-to-implement-and-sign-off-one-ticket", "interfaces-shared-across-tickets",
                     "code-level-of-every-ticket", "added-by-the-process-layout-review-of-2026-11-21",
                     "where-to-start-when-a-gate-fails"):
            self.assertIn(name, anchors(DEMO), name)

    def test_the_deferred_calibration_keeps_every_bullet_it_had(self):
        text = TWIN.read_text(encoding="utf-8")
        start = text.index("### S4.6 Calibrate deadlines and service levels on the implementation")
        card = text[start:text.index("\n<a id=", start)]
        bullets = [line for line in card.split("\n") if line.startswith("- ")]
        before = []
        for line in bullets:
            if line.startswith("- **Re-sequenced (2026-12-07)"):
                break
            before.append(line)
        self.assertEqual(len(before), 16, "the card of S4.6 had sixteen bullets on 2026-12-01")
        self.assertEqual([re.match(r"- \*\*([A-Za-z]+)", line).group(1) for line in before[:4]],
                         ["Build", "Unit", "Integrate", "Accept"])
        self.assertLess(len(before), len(bullets), "the card says where it is scheduled now")
        # It is performed once for each paper, and each document says so.
        self.assertIn("DEVELOPMENT_DIGITAL_TWIN.md#s4-6", DEMO.read_text(encoding="utf-8"))
        self.assertIn("DEVELOPMENT_DIGITAL_TWIN.md#s4-6", OTA.read_text(encoding="utf-8"))
        self.assertIn("s4-6-again", anchors(OTA))

    def test_the_index_keeps_the_anchors_that_older_links_use(self):
        found = anchors(INDEX)
        for phase in range(12):
            self.assertIn(f"phase-s{phase}", found)
        self.assertIn("every-ticket", found)
        # A README under native/ is bound by a build receipt, so its links to the plan were left as they were:
        # each still has to land on a row of the index.
        for path in sorted((ROOT / "native").rglob("README.md")):
            for _, target in links(path):
                if "DEVELOPMENT" in target:
                    self.assertIsNone(problem(path, target, {}), f"{path.relative_to(ROOT)}: {target}")

    def test_every_link_into_the_plan_and_out_of_it_resolves(self):
        known, problems = {}, []
        for path in documents():
            mine = path in PLAN
            for number, target in links(path):
                if mine or "DEVELOPMENT" in target:
                    why = problem(path, target, known)
                    if why:
                        problems.append(f"{path.relative_to(ROOT)}:{number}: {target}: {why}")
        self.assertEqual(problems, [])

    def test_an_implementation_index_orders_the_work_of_each_document(self):
        everything = self.cards(DEMO) | self.cards(TWIN) | self.cards(OTA)
        # The documents in the order of the project, which is the order of the column Index of the plan. The review
        # addendum continues the index of the workshop document: its first step stands behind the last one there.
        continued = len(steps(WS)) + 1
        families = ((WS, "I", "W", 1), (PEER, "I", "R", continued), (TWIN, "DT", "T", 1), (OTA, "OTA", "H", 1))
        rows = {path: steps(path) for path, _, _, _ in families}
        known = {cells[0] for found in rows.values() for cells in found}
        accepted = {cells[0] for found in rows.values() for cells in found if len(cells) == 7 and cells[6]}
        held, named = {}, {}
        for path, family, letter, first in families:
            text, named[path] = path.read_text(encoding="utf-8"), set()
            self.assertIn("implementation-index", anchors(path), path.name)
            self.assertTrue(rows[path], f"{path.name} holds no implementation index")
            for place, cells in enumerate(rows[path], first):
                self.assertEqual(len(cells), 7, cells[0])
                index, stage, tickets, what, starts, closes, done = cells
                self.assertEqual(index, f"{family}-{place:02d}", "the indexes count upward without a gap")
                self.assertRegex(stage, rf"^{letter}\d$", index)
                self.assertIn(f'<a id="stage-{stage.lower()}"></a>', text, f"{index}: {stage} is no stage")
                found = TICKET.findall(tickets)
                self.assertEqual(tickets, ", ".join(found) if found else "none", index)
                self.assertEqual(len(found), len(set(found)), f"{index} names a ticket twice")
                self.assertLessEqual(set(found), everything, f"{index} names a ticket that has no card")
                for other in STEP_NAME.findall(starts):
                    if other.startswith(family + "-"):
                        if path == TWIN and place < ADDED <= int(other[-2:]):
                            # A step of 2026-12-24 that is built first: the order of resumption is checked for it.
                            continue
                        self.assertLess(int(other[-2:]), place, f"{index} starts from {other}, which is built later")
                        if int(other[-2:]) < first:
                            # A step of the workshop document, from which the review addendum starts.
                            self.assertIn(other, accepted, f"{index} starts from {other}, which is not accepted")
                        continue
                    self.assertIn(other, known, f"{index} starts from {other}, which is no step")
                    self.assertTrue(other.startswith("DT-") and path != TWIN, f"{index} starts from {other}")
                    if path in (WS, PEER):
                        # The workshop paper and its review addendum are built from the present tree.
                        self.assertIn(other, accepted, f"{index} starts from {other}, which is not accepted")
                self.assertTrue(what and starts and closes, f"{index} has an empty cell")
                self.assertRegex(done, r"^(\d{4}-\d\d-\d\d)?$", index)
                named[path] |= set(found)
                for ticket in found:
                    held.setdefault(ticket, []).append(index)
            if path not in (WS, PEER):
                self.assertEqual(self.cards(path) - named[path], set(),
                                 f"{path.name}: cards that no step of its index holds")
            if path == OTA:
                self.assertLessEqual(set(AGAIN), named[path], "a ticket that is performed a second time has no step")
        self.assertIn("DT-01", known)
        # A step that the prose of a document names exists.
        for path in PLAN:
            self.assertLessEqual(set(STEP_NAME.findall(path.read_text(encoding="utf-8"))), known, path.name)
        # The index of the plan names, for every ticket, the steps that hold it: by document, and in each by order.
        listed = dict(HELD.findall(INDEX.read_text(encoding="utf-8")))
        self.assertEqual(set(listed), everything)
        for ticket in sorted(everything):
            self.assertEqual(listed[ticket].strip(), ", ".join(held.get(ticket, [])), ticket)

    def test_the_twin_resumes_in_an_order_that_every_open_step_allows(self):
        found = steps(TWIN)
        known = [cells[0] for cells in found]
        accepted = {cells[0] for cells in found if cells[6]}
        starts = {cells[0]: set(STEP_NAME.findall(cells[4])) for cells in found}
        # The steps of 2026-12-24 stand behind the last step that the document held, and each holds a ticket.
        self.assertGreaterEqual(len(known), ADDED, "the twin document holds the steps that were added on 2026-12-24")
        for cells in found[ADDED - 1:]:
            self.assertNotEqual(cells[2], "none", f"{cells[0]} holds no ticket")
        for name in ("where-to-resume", "handed-over", "the-scenes"):
            self.assertIn(name, anchors(TWIN), name)
        order = [(int(place), step) for line in prose(TWIN) for place, step in RESUMED.findall(line)]
        self.assertTrue(order, "the twin document holds no order of resumption")
        self.assertEqual([place for place, _ in order], list(range(1, len(order) + 1)),
                         "the rows of the order of resumption count upward from 1")
        listed = [step for _, step in order]
        self.assertEqual(len(listed), len(set(listed)), "the order of resumption names a step twice")
        self.assertLessEqual(set(listed), set(known), "the order of resumption names a step that the index does not hold")
        # Every step without a date stands in it. A step that was accepted since may stay: the table is not edited.
        self.assertEqual(set(known) - accepted - set(listed), set(),
                         "a step without a date of acceptance that the order of resumption does not name")
        place = {step: number for number, step in order}
        for step in listed:
            for needed in sorted(starts[step]):
                if needed.startswith("DT-") and needed not in accepted:
                    self.assertIn(needed, place, f"{step} starts from {needed}, which is neither accepted nor in the order")
                    self.assertLess(place[needed], place[step],
                                    f"{step} stands before {needed} in the order of resumption and starts from it")
        # Where the work resumes is the first row whose step has no date. The index of the plan points there.
        self.assertIn("DEVELOPMENT_DIGITAL_TWIN.md#where-to-resume", INDEX.read_text(encoding="ascii"))

    def test_a_step_of_the_workshop_paper_is_a_pass_of_cards_that_stay_in_the_twin(self):
        text, found = WS.read_text(encoding="utf-8"), steps(WS)
        sections = re.findall(r"^### (I-\d\d) ", text, re.M)
        self.assertEqual(sections, [cells[0] for cells in found], "every step has one section, in the order of the index")
        for index in sections:
            self.assertIn(f'<a id="{index.lower()}"></a>', text, index)
        cards, passes = card_lines(TWIN), {}
        for cells in found:
            for ticket in TICKET.findall(cells[2]):
                passes.setdefault(ticket, set()).add(cells[0])
        self.assertTrue(passes)
        for ticket, held in sorted(passes.items()):
            self.assertIn(ticket, cards, f"{ticket} has a pass in the workshop document and no card in the twin")
            said = [line for line in cards[ticket] if line.startswith(PASS)]
            self.assertEqual(len(said), 1, f"the card of {ticket} names its pass in one bullet")
            self.assertIn(WS.name, said[0], ticket)
            self.assertLessEqual(held, set(STEP_NAME.findall(said[0])),
                                 f"the card of {ticket} does not name every step that holds its pass")
        # A card that names a pass has one.
        for ticket, lines in cards.items():
            if any(line.startswith(PASS) for line in lines):
                self.assertIn(ticket, passes, f"the card of {ticket} names a pass that no step holds")
        # What a pass leaves out is listed where a reader of either document looks for it.
        for name in ("scope", "left-to-the-twin", "the-lean-gate", "rules-of-the-study", "resolved-at-the-pins"):
            self.assertIn(name, anchors(WS), name)
        self.assertIn("workshop-passes", anchors(TWIN))

    def test_a_step_of_the_review_addendum_is_a_pass_of_cards_that_stay_in_the_twin(self):
        text, found, before = PEER.read_text(encoding="ascii"), steps(PEER), steps(WS)
        self.assertTrue(found, "the review addendum holds no implementation index")
        # Its index continues that of the workshop document, which it does not rewrite: no index is used twice.
        self.assertEqual(int(found[0][0][-2:]), int(before[-1][0][-2:]) + 1,
                         "the first step of the review addendum stands behind the last step of the workshop document")
        self.assertEqual({cells[0] for cells in found} & {cells[0] for cells in before}, set())
        self.assertEqual(half_steps(PEER), [], "the review addendum holds no half step")
        sections = re.findall(r"^### (I-\d\d) ", text, re.M)
        self.assertEqual(sections, [cells[0] for cells in found], "every step has one section, in the order of the index")
        for index in sections:
            self.assertIn(f'<a id="{index.lower()}"></a>', text, index)
            self.assertNotIn(f'<a id="{index.lower()}"></a>', WS.read_text(encoding="utf-8"), index)
        cards, passes = card_lines(TWIN), {}
        for cells in found:
            for ticket in TICKET.findall(cells[2]):
                passes.setdefault(ticket, set()).add(cells[0])
        self.assertTrue(passes)
        for ticket, held in sorted(passes.items()):
            self.assertIn(ticket, cards, f"{ticket} has a pass in the review addendum and no card in the twin")
            said = [line for line in cards[ticket] if line.startswith(REVIEW)]
            self.assertEqual(len(said), 1, f"the card of {ticket} names its pass in the review addendum in one bullet")
            self.assertIn(f"({PEER.name}#", said[0], ticket)
            self.assertLessEqual(held, set(STEP_NAME.findall(said[0])),
                                 f"the card of {ticket} does not name every step that holds its pass")
        # A card that names such a pass has one.
        for ticket, lines in cards.items():
            if any(line.startswith(REVIEW) for line in lines):
                self.assertIn(ticket, passes, f"the card of {ticket} names a pass that no step of the addendum holds")
        # What the addendum rests on is found where a reader of it looks: its rules, what stays as it is, what was
        # read at the pins, what the paper may state and what is left to the twin.
        for name in ("five-rules", "scope", "the-grading-group", "what-version-1-holds", "resolved-at-the-pins",
                     "what-gives", "what-the-paper-may-state", "left-to-the-twin"):
            self.assertIn(name, anchors(PEER), name)
        # The workshop document says where its index continues, and is not rewritten for it.
        self.assertIn(PEER.name, WS.read_text(encoding="utf-8"))
        self.assertEqual(len(before), 17, "the index of the workshop document ends where it ended on 2026-12-14")

    def test_a_half_step_stands_behind_its_step_and_its_tickets_say_so(self):
        text, halves = WS.read_text(encoding="utf-8"), half_steps(WS)
        self.assertIn("I-06.5", [cells[0] for cells in halves], "the workshop document holds the half step I-06.5")
        order = [(HALF.match(line) or STEP.match(line)).group(1) for line in prose(WS)
                 if HALF.match(line) or STEP.match(line)]
        self.assertEqual(len(order), len(set(order)), "an index names a step or a half step once")
        sections = re.findall(r"^### (I-\d\d(?:\.5)?) ", text, re.M)
        self.assertEqual(sections, order, "every step and every half step has one section, in the order of the index")
        cards = card_lines(TWIN)
        for cells in halves:
            self.assertEqual(len(cells), 7, cells[0])
            index, stage, tickets, what, starts, closes, done = cells
            behind, anchor = index[:-2], index.lower().replace(".", "-")
            # Its row and its section stand directly behind those of the step it completes.
            self.assertEqual(order[order.index(index) - 1], behind, f"{index} does not stand behind {behind}")
            self.assertIn(f'<a id="{anchor}"></a>', text, index)
            self.assertRegex(stage, r"^W\d$", index)
            self.assertIn(f'<a id="stage-{stage.lower()}"></a>', text, f"{index}: {stage} is no stage")
            # It starts from that step alone, and the gate of that step closes it.
            self.assertEqual(STEP_NAME.findall(starts), [behind], f"{index} starts from the step it completes")
            self.assertIn("accept-" + behind.lower().replace("-", ""), closes, f"{index} is closed by the gate of {behind}")
            self.assertTrue(what, index)
            self.assertRegex(done, r"^(\d{4}-\d\d-\d\d)?$", index)
            # Every ticket it names has its card in the twin, and the card says so in one dated bullet with the link.
            found = TICKET.findall(tickets)
            self.assertTrue(found, f"{index} names no ticket")
            self.assertEqual(tickets, ", ".join(found), index)
            self.assertEqual(len(found), len(set(found)), f"{index} names a ticket twice")
            link = f"({WS.name}#{anchor})"
            for ticket in found:
                self.assertIn(ticket, cards, f"{ticket} is named by {index} and has no card in the twin")
                said = [line for line in cards[ticket] if line.startswith("- **") and link in line]
                self.assertEqual(len(said), 1, f"the card of {ticket} names {index} in one bullet")
                self.assertRegex(said[0], r"^- \*\*[^*]+ \(\d{4}-\d\d-\d\d\)\.\*\*", ticket)
        # The index of the plan names the steps of a ticket: a half step is found through the step it stands behind.
        for ticket, listed in HELD.findall(INDEX.read_text(encoding="utf-8")):
            self.assertNotRegex(listed, r"\d\.5\b", ticket)

    def test_every_card_of_the_single_plan_keeps_the_lines_it_had(self):
        now = {}
        for path in (DEMO, TWIN, OTA):
            now.update(card_lines(path))
        self.assertEqual(len(SINGLE), 55, "the plan of 2026-12-01 had 55 tickets")
        self.assertEqual(sum(count for count, _ in SINGLE.values()), 335)
        for ticket, (count, digest) in SINGLE.items():
            self.assertIn(ticket, now, f"the card of {ticket} is gone")
            lines = now[ticket][:count]
            self.assertEqual(len(lines), count, f"{ticket} had {count} lines on 2026-12-01")
            self.assertEqual(hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16], digest,
                             f"a line that {ticket} had on 2026-12-01 was changed, moved or dropped: a card is "
                             "amended by a dated bullet behind the lines it had")

    def test_no_file_names_a_plan_document_that_does_not_exist(self):
        names = {path.name for path in PLAN}
        files = [path for path in ROOT.iterdir() if path.is_file()]
        for tree in TREES:
            files += [path for path in (ROOT / tree).rglob("*") if path.is_file() and "__pycache__" not in path.parts]
        unknown = []
        for path in sorted(files):
            if path.suffix not in TEXT and path.name != "Makefile":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            unknown += [f"{path.relative_to(ROOT)}: {name}" for name in set(NAMED.findall(text)) - names]
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
