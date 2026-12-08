"""Check the plan of the project: three documents under docs/dev and the index that says where each sprint is.

Until 2026-12-07 the plan was one file, docs/dev/DEVELOPMENT.md. It is now the record of the demonstration, the
digital twin study and the over-the-air evaluation, and DEVELOPMENT.md is their index. A ticket keeps its ID
wherever it is scheduled, so three things can go wrong when a card moves and are checked here: a card is lost or
written twice, the index names another place than the one a card is in, and a link somewhere in the checkout
points at a file or an anchor that is gone. No environment, compiler or Git is needed.
"""

import re
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "docs" / "dev"
INDEX = DEV / "DEVELOPMENT.md"
DEMO = DEV / "DEVELOPMENT_DEMO.md"
TWIN = DEV / "DEVELOPMENT_DIGITAL_TWIN.md"
OTA = DEV / "DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md"
PLAN = (INDEX, DEMO, TWIN, OTA)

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
        for path in (INDEX, Path(__file__)):
            self.assertTrue(path.read_bytes().isascii(), path.name)

    def test_every_ticket_has_one_card_and_the_index_says_where_it_is(self):
        held = {path: self.cards(path) for path in (DEMO, TWIN, OTA)}
        self.assertEqual(self.cards(INDEX), set(), "the index holds no card")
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
