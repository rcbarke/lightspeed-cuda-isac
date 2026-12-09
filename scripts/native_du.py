"""Build the DU of the grant binding, du_gnb, out of tree against a receiver build (Sprint 5.1, selector du_grants).

du_gnb is the gNB of the pinned source, apps/gnb/gnb.cpp compiled as it is, with the O-DU
application unit of native/ocudu_adapter/du/ in place of the library of the dynamic split. It must
compile and link exactly like the target gnb of the receiver build, so this script reads that
target's compile flags (flags.make) and link line (link.txt), finds the two functions of the pinned
source that the binding enters at in the archives of that link line, and writes all of it to a
second import file beside the one scripts/native_adapter.py writes. It then configures the adapter
tree with both imports into a build directory of its own, builds, runs the adapter's own tests and
leaves a receipt, isac-du.json.

du_gnb holds the scheduler of the pinned source with one correction. The pinned scheduler takes a UE
out of fallback mode without adding it to a slice when the configuration of the UE is confirmed
before the HARQ-ACK of its contention resolution arrives, and the test mode of the DU-high confirms
it in that order whenever the ConRes CE and the SDU of the RRC setup share a PDSCH: the test UE of a
launch is then served or never served, by the slot in which it was created. This script applies the
hunk of native/ocudu_adapter/du/pin/ to a copy of the one source in the DU build directory, reads
the compile recipe of the source's own target, and the adapter build links the object of the copy
into du_gnb in front of the scheduler's archive. The pinned source and the receiver builds are read
and never written, and the patch series of the receiver is not touched.

By default the DU is linked against the build of the patched receiver (build/ocudu-spark-o3) with
the route to the receiver's own channel estimate, into build/ocudu-du-o3. With --control it is
linked against the accepted Sprint 1.1 build without that route, into build/ocudu-du. Neither the
receiver builds nor the two adapter builds of the demonstration are written to: this script reads
the OCUDU source and build, imports scripts/native_adapter.py and changes none of them.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

try:  # imported as scripts.native_du by the tests, run as a file otherwise
    from scripts import native_adapter
except ImportError:
    import native_adapter

ROOT = native_adapter.ROOT
ADAPTER = native_adapter.ADAPTER
AdapterError = native_adapter.AdapterError
GNB_TARGET = "gnb"
GNB_TARGET_DIR = Path("apps/gnb")
GNB_SOURCE = GNB_TARGET_DIR / "gnb.cpp"
DEFAULT_BUILD = ROOT / "build/ocudu-du-o3"
DEFAULT_BUILD_CONTROL = ROOT / "build/ocudu-du"
RECEIPT = "isac-du.json"
RECEIPT_SCHEMA = "isac-du-build/v1"
SPLIT = "monolithic"
INGRESS_ADAPTER = "upper_phy_grid"
INGRESS_SEAM = "ru_uplink_symbols"
# The tools of this build that a run of the DU uses: the DU, the list of its scheduler's side, and
# the two accepted tools that prepare its stimulus offline.
EXECUTABLES = {"du_gnb": Path("du/du_gnb"), "du_scheduler_symbols": Path("du/du_scheduler_symbols"),
               "grant_fixture": Path("fixtures/grant_fixture"), "grid_apply": Path("replay/grid_apply")}
# The two functions of the pinned source that the binding enters at, by link-time interposition:
# the name of the function, the header that declares it, and the symbol of its definition in the
# Itanium C++ ABI. The build refuses a receiver build whose archives do not define the symbol.
# The receiver's side enters where the DU low is made, and not where the O-DU low around it is:
# the upper PHY of the pinned source accepts the notifier of its results once, and the O-DU low
# connects it in its constructor. The binding therefore has to be in that one connection, and
# make_du_low is the last place before it (native/ocudu_adapter/du/du_low_tap.h).
ENTRIES = {
    "MAKE_DU_HIGH": {"function": "ocudu::odu::make_du_high", "header": "include/ocudu/du/du_high/du_high_factory.h",
                     "declares": "make_du_high(const du_high_configuration&",
                     "symbol": "_ZN5ocudu3odu12make_du_highERKNS0_21du_high_configurationERKNS0_20du_high_dependenciesE"},
    "MAKE_DU_LOW": {"function": "ocudu::odu::make_du_low", "header": "include/ocudu/du/du_low/du_low_factory.h",
                    "declares": "make_du_low(const du_low_config&",
                    "symbol": "_ZN5ocudu3odu11make_du_lowERKNS0_13du_low_configEONS0_19du_low_dependenciesE"},
}
# The library of the dynamic split defines the O-DU application unit of the target gnb. Its archive
# stays on the link line; the DU defines that function itself, so the member is never pulled.
UNIT_FUNCTION = "ocudu::create_flexible_o_du_application_unit"
# The one source of the pinned scheduler that the DU compiles with a correction, the target of the
# receiver build that compiles it, the archive of the link line that holds its object, and the
# hunk. The hash is that of the file at the pin: the hunk was written against that text, and a
# source with another text is refused, because the function must then be read again.
SCHED_TARGET = "ue_sched"
SCHED_TARGET_DIR = Path("lib/scheduler/ue_scheduling")
SCHED_SOURCE = SCHED_TARGET_DIR / "ue_event_manager.cpp"
SCHED_SOURCE_SHA256 = "c7096eb099fb4e9ae41e2dd66d8a2df6c6273780cb9111790b79d3b4bb991f06"
SCHED_ARCHIVE = "libocudu_sched.a"
SCHED_MEMBER = "ue_event_manager.cpp.o"
SCHED_PATCH = ADAPTER / "du/pin/0001-sched-add-ue-to-slices-at-conres-ack.patch"
SCHED_HOOK = ADAPTER / "du/sched_attach_hook.h"
SCHED_COPY = Path("pin-scheduler") / SCHED_SOURCE.name
SCHED_CALL = "slice_sched.config_applied(ue_cc.ue_index);"
SCHED_TEST = "du_gnb_links_the_corrected_scheduler"
STARTUP = re.compile(r"^du_gnb: split (\S+), no plan \(ISAC_DU_PLAN is not set\)", re.M)
VERSION = re.compile(r"OCUDU 5G gNB version (\S+)")
CTEST_REQUIRED = ("du_scheduler_side_without_phy_headers", "du_scheduler_side_dependencies", "du_scheduler_symbols_list",
                  "du_low_tap_connects_once", "du_low_tap_forwards_everything", "du_low_tap_second_connection_is_fatal",
                  "du_gnb_version",
                  "du_gnb_without_plan", "du_gnb_refuses_a_missing_plan", SCHED_TEST)
GENERATOR = native_adapter.GENERATOR


def parse_gnb_link(text, target_dir):
    """Split the link line of the target gnb into the compiler, link options, archives and other items."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise AdapterError("link.txt of the target gnb does not hold exactly one link command")
    words = shlex.split(lines[0])
    if "-o" not in words or words.index("-o") + 1 >= len(words):
        raise AdapterError("link.txt of the target gnb has no output option")
    split = words.index("-o")
    if Path(words[split + 1]).name != GNB_TARGET:
        raise AdapterError(f"link.txt links {words[split + 1]!r}, expected {GNB_TARGET}")
    compiler, before, after = words[0], words[1:split], words[split + 2:]
    objects = [word for word in before if word.endswith(".o")]
    if [Path(word).name for word in objects] != ["gnb.cpp.o"]:
        raise AdapterError(f"the target gnb links the objects {objects}, and the DU compiles gnb.cpp alone: the pinned "
                           "application changed, and the DU must be looked at again")
    options = [word for word in before
               if not word.endswith(".o") and not word.startswith("-D")
               and not (word.startswith("-W") and not word.startswith("-Wl,"))]
    archives, items = [], []
    for word in after:
        if word.endswith(".o"):
            raise AdapterError(f"link.txt links the object {word!r} after the output; the import cannot reuse it")
        if word.endswith(".a"):
            path = Path(word) if os.path.isabs(word) else Path(os.path.normpath(target_dir / word))
            if not path.is_file():
                raise AdapterError(f"the receiver build has no {path}: its target gnb was not built. Build the whole "
                                   "receiver: make native-build-o3")
            if str(path) not in archives:
                archives.append(str(path))
        else:
            items.append(word)
    if not archives:
        raise AdapterError("link.txt of the target gnb names no static library of the receiver build")
    return {"compiler": compiler, "options": options, "archives": archives, "items": items}


def defined_symbols(archive, wanted, nm="nm"):
    """Which of the wanted symbols one archive defines as a function, by nm."""
    try:
        process = subprocess.Popen([nm, "-g", "--defined-only", str(archive)], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, errors="replace")
    except OSError as error:
        raise AdapterError(f"cannot run {nm}: {error}") from None
    found = set()
    with process.stdout:
        for line in process.stdout:
            words = line.split()
            if len(words) == 3 and words[1] in ("T", "W") and words[2] in wanted:
                found.add(words[2])
    process.wait()
    return found


def locate_entries(archives, nm="nm"):
    """The archive that defines each entry of the binding: the first one of the link line that does."""
    wanted = {entry["symbol"]: name for name, entry in ENTRIES.items()}
    # The two definitions live in the libraries of DU-high and DU-low: those archives are read first.
    order = sorted(archives, key=lambda path: (not re.search(r"du_(high|low)", Path(path).name), archives.index(path)))
    located = {}
    for archive in order:
        if len(located) == len(wanted):
            break
        for symbol in defined_symbols(archive, set(wanted), nm):
            located.setdefault(wanted[symbol], str(archive))
    missing = [ENTRIES[name]["function"] for name in ENTRIES if name not in located]
    if missing:
        raise AdapterError(f"no archive of the target gnb defines {' or '.join(missing)} under the symbol the binding "
                           "wraps: the pinned source changed its signature, and native/ocudu_adapter/du/ must follow it")
    return located


def gnb_import(ocudu_build, source, nm="nm"):
    """Read the compile and link recipe of the target gnb from a build and return (text, facts)."""
    ocudu_build, source = Path(ocudu_build).resolve(), Path(source).resolve()
    target_dir = ocudu_build / GNB_TARGET_DIR
    recipe = target_dir / "CMakeFiles" / f"{GNB_TARGET}.dir"
    for name in ("flags.make", "link.txt"):
        if not (recipe / name).is_file():
            raise AdapterError(f"the receiver build has no {recipe / name}: it does not hold the target gnb")
    flags = native_adapter.parse_flags((recipe / "flags.make").read_text())
    link = parse_gnb_link((recipe / "link.txt").read_text(), target_dir)
    gnb_source = source / GNB_SOURCE
    if not gnb_source.is_file():
        raise AdapterError(f"the source of the receiver has no {GNB_SOURCE}")
    if UNIT_FUNCTION.rsplit("::", 1)[1] + "(\"gnb\")" not in gnb_source.read_text(errors="replace"):
        raise AdapterError(f"{gnb_source} does not create its O-DU unit through {UNIT_FUNCTION}: the seam the DU "
                           "stands in is gone")
    for name, entry in ENTRIES.items():
        header = source / entry["header"]
        if not header.is_file() or entry["declares"] not in re.sub(r"\s+", " ", header.read_text(errors="replace")):
            raise AdapterError(f"{header} does not declare {entry['function']} as the binding wraps it")
    located = locate_entries(link["archives"], nm)
    text = ("# Written by scripts/native_du.py from the receiver build. Do not edit.\n"
            f"# OCUDU build: {ocudu_build}\n# Target: {GNB_TARGET}\n"
            + native_adapter.cmake_list("OCUDU_GNB_SOURCE", [gnb_source])
            + native_adapter.cmake_list("OCUDU_GNB_CXX_FLAGS", flags["options"])
            + native_adapter.cmake_list("OCUDU_GNB_CXX_DEFINES", flags["definitions"])
            + native_adapter.cmake_list("OCUDU_GNB_INCLUDES", flags["includes"])
            + native_adapter.cmake_list("OCUDU_GNB_SYSTEM_INCLUDES", flags["system_includes"])
            + native_adapter.cmake_list("OCUDU_GNB_LINK_OPTIONS", link["options"])
            + native_adapter.cmake_list("OCUDU_GNB_ARCHIVES", link["archives"])
            + native_adapter.cmake_list("OCUDU_GNB_LINK_ITEMS", link["items"])
            + "".join(native_adapter.cmake_list(f"OCUDU_GNB_SYMBOL_{name}", [entry["symbol"]])
                      for name, entry in ENTRIES.items()))
    binary = target_dir / GNB_TARGET
    facts = {"target": GNB_TARGET, "source": str(gnb_source), "source_sha256": native_adapter.digest(gnb_source),
             "cuda": "ENABLE_CUDA" in flags["definitions"], "definitions": flags["definitions"],
             "options": flags["options"], "archives": len(link["archives"]), "archive_paths": link["archives"],
             "link_items": link["items"],
             "flags_make_sha256": native_adapter.digest(recipe / "flags.make"),
             "link_txt_sha256": native_adapter.digest(recipe / "link.txt"),
             "pinned_gnb_sha256": native_adapter.digest(binary) if binary.is_file() else None,
             "entries": {name: {"function": entry["function"], "symbol": entry["symbol"], "header": entry["header"],
                                "header_sha256": native_adapter.digest(source / entry["header"]),
                                "archive": located[name]} for name, entry in ENTRIES.items()}}
    return text, facts


def apply_hunks(original, patch_text, expected_path):
    """Apply the hunks of a unified diff of one file to the text of that file, exactly.

    A hunk applies where its header says and nowhere else: every context line and every removed line
    must be the line of the original at that place. Text before the first file header is a comment.
    """
    lines = patch_text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.startswith("--- ")), None)
    if start is None or start + 1 >= len(lines) or not lines[start + 1].startswith("+++ "):
        raise AdapterError("the correction of the scheduler is no unified diff: it has no file header")
    named = {lines[start][4:].split("\t")[0].strip(), lines[start + 1][4:].split("\t")[0].strip()}
    if named != {"a/" + str(expected_path), "b/" + str(expected_path)}:
        raise AdapterError(f"the correction of the scheduler names {sorted(named)}, expected {expected_path}")
    source = original.split("\n")
    result, position, index, hunks = [], 0, start + 2, 0
    while index < len(lines):
        header = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[index])
        if not header:
            raise AdapterError(f"the correction of the scheduler holds a line outside a hunk: {lines[index][:60]!r}")
        first, old_count = int(header[1]), int(header[2] or 1)
        new_start, new_count = int(header[3]), int(header[4] or 1)
        index += 1
        if first - 1 < position:
            raise AdapterError("the hunks of the correction of the scheduler overlap or are out of order")
        result += source[position:first - 1]
        position = first - 1
        if len(result) + 1 != new_start:
            raise AdapterError(f"hunk {hunks + 1} of the correction of the scheduler names line {new_start} of the "
                               f"result, and the result has {len(result) + 1} there")
        seen_old = seen_new = 0
        while index < len(lines) and not lines[index].startswith("@@ "):
            line = lines[index]
            kind, body = line[:1], line[1:]
            if kind in (" ", "-") or line == "":
                if position >= len(source) or source[position] != body:
                    found = source[position] if position < len(source) else "the end of the file"
                    raise AdapterError(f"hunk {hunks + 1} of the correction of the scheduler does not apply at line "
                                       f"{position + 1}: it expects {body[:70]!r} and the source holds {found[:70]!r}")
                if kind != "-":
                    result.append(body)
                    seen_new += 1
                position += 1
                seen_old += 1
            elif kind == "+":
                result.append(body)
                seen_new += 1
            else:
                raise AdapterError(f"the correction of the scheduler holds the line {line[:60]!r}, which is no line of a hunk")
            index += 1
        if (seen_old, seen_new) != (old_count, new_count):
            raise AdapterError(f"hunk {hunks + 1} of the correction of the scheduler holds {seen_old} old and {seen_new} "
                               f"new lines, and its header names {old_count} and {new_count}")
        hunks += 1
    if not hunks:
        raise AdapterError("the correction of the scheduler holds no hunk")
    return "\n".join(result + source[position:])


def archive_members(archive, nm="nm"):
    """The names of the members of one static archive, as nm lists them."""
    try:
        said = subprocess.run([nm, "-g", "--defined-only", str(archive)], capture_output=True, text=True,
                              errors="replace", check=False)
    except OSError as error:
        raise AdapterError(f"cannot run {nm}: {error}") from None
    return set(re.findall(r"^(\S+\.o):$", said.stdout, re.M))


def scheduler_import(ocudu_build, source, build_dir, archives, nm="nm"):
    """Write the corrected copy of the one scheduler source and return (import text, facts).

    The copy is compiled with the recipe of the target that compiles the original in the receiver
    build, so its object defines what the member of the scheduler's archive defines, and du_gnb
    links it as an object in front of that archive.
    """
    ocudu_build, source, build_dir = Path(ocudu_build).resolve(), Path(source).resolve(), Path(build_dir).resolve()
    recipe = ocudu_build / SCHED_TARGET_DIR / "CMakeFiles" / f"{SCHED_TARGET}.dir" / "flags.make"
    if not recipe.is_file():
        raise AdapterError(f"the receiver build has no {recipe}: it does not hold the target {SCHED_TARGET}, which "
                           f"compiles {SCHED_SOURCE} at the pin, and the DU cannot compile that source as the receiver did")
    flags = native_adapter.parse_flags(recipe.read_text())
    pinned = source / SCHED_SOURCE
    if not pinned.is_file():
        raise AdapterError(f"the source of the receiver has no {SCHED_SOURCE}")
    found = native_adapter.digest(pinned)
    if found != SCHED_SOURCE_SHA256:
        raise AdapterError(f"{pinned} has the SHA-256 {found[:16]}, and the correction of the scheduler was written "
                           f"against {SCHED_SOURCE_SHA256[:16]}, the file at the pin. Read handle_harq_ind and "
                           "handle_ue_config_applied of the new source: where the first adds the UE to its slices "
                           "after the outcome of the contention resolution, the correction is no longer needed and "
                           f"{SCHED_PATCH.relative_to(ROOT)} is removed; otherwise the hunk moves with the source")
    for path in (SCHED_PATCH, SCHED_HOOK):
        if not path.is_file():
            raise AdapterError(f"the adapter tree has no {path.relative_to(ROOT)}")
    original = pinned.read_text(encoding="utf-8")
    corrected = apply_hunks(original, SCHED_PATCH.read_text(encoding="ascii"), SCHED_SOURCE)
    if corrected.count(SCHED_CALL) != original.count(SCHED_CALL) + 1:
        raise AdapterError(f"the correction of the scheduler does not add the one call {SCHED_CALL}")
    holders = [path for path in archives if Path(path).name == SCHED_ARCHIVE]
    if len(holders) != 1:
        raise AdapterError(f"the link line of the target gnb names {len(holders)} archives {SCHED_ARCHIVE}, expected one: "
                           "the scheduler of the pinned source is linked another way, and the DU must be looked at again")
    if SCHED_MEMBER not in archive_members(holders[0], nm):
        raise AdapterError(f"{holders[0]} has no member {SCHED_MEMBER}: the object of {SCHED_SOURCE} lies elsewhere, "
                           "and linking a corrected one would define its symbols twice")
    copy = build_dir / SCHED_COPY
    copy.parent.mkdir(parents=True, exist_ok=True)
    data = corrected.encode("utf-8")
    if not copy.is_file() or copy.read_bytes() != data:  # an unchanged copy keeps its time: nothing is recompiled
        copy.write_bytes(data)
    text = ("# The scheduler source that the DU compiles with its correction, and the recipe of its target.\n"
            f"# Target: {SCHED_TARGET}\n"
            + native_adapter.cmake_list("OCUDU_SCHED_SOURCE", [copy])
            + native_adapter.cmake_list("OCUDU_SCHED_ORIGIN_DIR", [pinned.parent])
            + native_adapter.cmake_list("OCUDU_SCHED_ARCHIVE", [holders[0]])
            + native_adapter.cmake_list("OCUDU_SCHED_MEMBER", [SCHED_MEMBER])
            + native_adapter.cmake_list("OCUDU_SCHED_CXX_FLAGS", flags["options"])
            + native_adapter.cmake_list("OCUDU_SCHED_CXX_DEFINES", flags["definitions"])
            + native_adapter.cmake_list("OCUDU_SCHED_INCLUDES", flags["includes"])
            + native_adapter.cmake_list("OCUDU_SCHED_SYSTEM_INCLUDES", flags["system_includes"]))
    facts = {"patch": str(SCHED_PATCH.relative_to(ROOT)), "patch_sha256": native_adapter.digest(SCHED_PATCH),
             "hook": str(SCHED_HOOK.relative_to(ROOT)), "function": "ocudu::ue_cell_event_manager::handle_harq_ind",
             "source": str(pinned), "source_sha256": found, "corrected": str(copy),
             "corrected_sha256": native_adapter.digest(copy), "target": SCHED_TARGET,
             "flags_make": str(recipe), "flags_make_sha256": native_adapter.digest(recipe),
             "options": flags["options"], "definitions": flags["definitions"],
             "archive": str(holders[0]), "member": SCHED_MEMBER}
    return text, facts


def scheduler_symbols(tool, source):
    """The upstream symbols of the scheduler's side, as the tool of the build prints them, each with its file.

    Every file must exist in the source the DU was built from and name the symbol's last component, so
    the list in the receipt is one that the L2 of another branch can be compared with.
    """
    said = subprocess.run([str(tool)], capture_output=True, text=True, timeout=120, check=False)
    if said.returncode != 0:
        raise AdapterError(f"{tool} exited with status {said.returncode}")
    listed = []
    for line in said.stdout.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            raise AdapterError(f"{tool} printed a line that is no JSON object: {line[:80]!r}") from None
        path = Path(source) / item["file"]
        name = re.sub(r"\(.*$", "", item["symbol"]).rsplit("::", 1)[-1]
        if not path.is_file():
            raise AdapterError(f"the scheduler's side names {item['symbol']} in {item['file']}, which the source of the "
                               "receiver does not hold")
        if not re.search(r"\b" + re.escape(name) + r"\b", path.read_text(errors="replace")):
            raise AdapterError(f"{item['file']} does not name {name}: the list of the scheduler's side is wrong")
        if "/phy/" in "/" + item["file"]:
            raise AdapterError(f"the scheduler's side names {item['file']}, a header of a PHY")
        listed.append({"symbol": item["symbol"], "file": item["file"], "sha256": native_adapter.digest(path)})
    if not listed:
        raise AdapterError(f"{tool} listed no symbol")
    return listed


def passed_cases(log_text):
    """The CTest cases that passed, by name."""
    return set(re.findall(r"Test +#\d+: (\S+) \.+ +Passed", log_text))


def build(args):
    control = bool(args.control)
    patch = None
    if control:
        source = native_adapter.locked_source()
        ocudu_build = Path(args.ocudu_build_dir).resolve() if args.ocudu_build_dir else native_adapter.accepted_build()
    else:
        ocudu_build = Path(args.ocudu_build_dir).resolve() if args.ocudu_build_dir else native_adapter.DEFAULT_OCUDU_O3
        source, patch = native_adapter.patched_receiver(ocudu_build)
    build_dir = Path(args.build_dir).resolve() if args.build_dir else (DEFAULT_BUILD_CONTROL if control else DEFAULT_BUILD)
    reserved = (native_adapter.DEFAULT_BUILD, native_adapter.DEFAULT_BUILD_O3)
    if build_dir in reserved:
        raise AdapterError(f"{build_dir} is an adapter build of the demonstration. The DU is built into its own directory.")
    for parent in (source.resolve(), native_adapter.locked_source().resolve(), ocudu_build):
        if build_dir == parent or parent in build_dir.parents:
            raise AdapterError(f"the DU build directory {build_dir} lies inside {parent}")
    ocudu_receipt = ocudu_build / native_adapter.OCUDU_RECEIPT
    if not ocudu_receipt.is_file():
        raise AdapterError(f"{ocudu_build} has no {native_adapter.OCUDU_RECEIPT}: it is no receiver build of this project")
    for tool in ("cmake", "ctest", args.nm):
        if not shutil.which(tool):
            raise AdapterError(f"{tool} is not on PATH")
    run_dir = Path(args.run_dir).resolve() if args.run_dir else build_dir / "evidence"
    run_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    pin_text, pin_facts = native_adapter.pin_import(ocudu_build, source)
    gnb_text, gnb_facts = gnb_import(ocudu_build, source, args.nm)
    # The one corrected source of the scheduler joins the import of the gNB: du_gnb is the only target that links it.
    sched_text, sched_facts = scheduler_import(ocudu_build, source, build_dir, gnb_facts.pop("archive_paths"), args.nm)
    pin_file, gnb_file = build_dir / "ocudu-pin.cmake", build_dir / "ocudu-gnb.cmake"
    pin_file.write_text(pin_text)
    gnb_file.write_text(gnb_text + sched_text)
    for path in (pin_file, gnb_file):
        shutil.copyfile(path, run_dir / path.name)
    receipt_path = build_dir / RECEIPT
    receipt_path.unlink(missing_ok=True)  # a failed build leaves no receipt of an earlier one

    stages = (("configure", ["cmake", "-S", ADAPTER, "-B", build_dir, f"-DOCUDU_PIN_IMPORT={pin_file}",
                             f"-DOCUDU_GNB_IMPORT={gnb_file}", f"-DISAC_O3_ROUTE={'OFF' if control else 'ON'}",
                             "-G", GENERATOR], None),
              ("build", ["cmake", "--build", build_dir, f"-j{args.jobs}"], None),
              ("test", ["ctest", "--output-on-failure"], build_dir))
    for stage, command, cwd in stages:
        status = native_adapter.record(command, run_dir, f"du-{stage}.log", cwd)
        if status:
            raise AdapterError(f"the DU {stage} step exited with status {status} (see {run_dir / ('du-' + stage + '.log')})")
    test_log = (run_dir / "du-test.log").read_text(errors="replace")
    tests = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", test_log)
    if not tests or int(tests[3]) == 0 or int(tests[2]) != 0:
        raise AdapterError("the adapter's own tests did not all run and pass (see du-test.log)")
    passed = passed_cases(test_log)
    absent = [name for name in CTEST_REQUIRED if name not in passed]
    if absent:
        raise AdapterError(f"the cases {', '.join(absent)} did not run and pass: the build holds no DU (see du-test.log)")
    executables = {}
    for name, relative in EXECUTABLES.items():
        path = build_dir / relative
        if not path.is_file():
            raise AdapterError(f"the build produced no {path}")
        executables[name] = {"path": str(path), "sha256": native_adapter.digest(path)}

    # The DU is asked itself what it is: the gNB of the pinned source, monolithic, with nothing of
    # the adapter between its parts while no plan is named. It starts no DU for that.
    environment = {key: value for key, value in os.environ.items() if key != "ISAC_DU_PLAN"}
    said = subprocess.run([executables["du_gnb"]["path"], "--version"], capture_output=True, text=True, timeout=120,
                          check=False, env=environment)
    (run_dir / "du-startup.log").write_text(said.stdout + said.stderr)
    startup, version = STARTUP.search(said.stdout), VERSION.search(said.stdout)
    if said.returncode != 0 or not startup or not version or startup[1] != SPLIT:
        raise AdapterError("du_gnb does not name itself as the monolithic gNB of the pinned source (see du-startup.log)")
    symbols = scheduler_symbols(executables["du_scheduler_symbols"]["path"], source)
    warnings = len(re.findall(r"\bwarning:", (run_dir / "du-build.log").read_text(errors="replace")))
    receipt = {
        "schema": RECEIPT_SCHEMA, "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "du_build": str(build_dir), "build_evidence": str(run_dir),
        "ocudu_build": str(ocudu_build), "ocudu_source": str(source.resolve()),
        "ocudu_receipt_sha256": native_adapter.digest(ocudu_receipt),
        "imports": {pin_file.name: native_adapter.digest(pin_file), gnb_file.name: native_adapter.digest(gnb_file)},
        "pin": pin_facts, "gnb": gnb_facts, "sources": native_adapter.sources(), "executables": executables,
        "split": SPLIT, "binary": "du_gnb", "ingress": {"adapter": INGRESS_ADAPTER, "seam": INGRESS_SEAM},
        "application": {"version": version[1], "startup_line": startup[0],
                        "unit": UNIT_FUNCTION + ", defined by native/ocudu_adapter/du/replay_unit.cpp"},
        "build_options": {"ENABLE_CUDA": gnb_facts["cuda"], "ISAC_O3_ROUTE": not control,
                          "receiver_patch": bool(patch)},
        "scheduler_side": {"sources": ["native/ocudu_adapter/du/sched_binding.h", "native/ocudu_adapter/du/sched_binding.cpp",
                                       "native/ocudu_adapter/du/du_high_wrap.cpp"],
                           "compiled_without_phy_headers": {"du_scheduler_side_without_phy_headers",
                                                            "du_scheduler_side_dependencies"} <= passed,
                           "upstream_symbols": symbols},
        "scheduler_correction": dict(sched_facts, linked=SCHED_TEST in passed),
        "tests_run": int(tests[3]), "tests_passed": sorted(passed), "compiler_warnings": warnings,
        "o3_route": {"compiled": not control}, "patch": patch,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(receipt_path, run_dir / RECEIPT)
    print(f"DU build: {build_dir}\nReceipt: {receipt_path}\nEvidence: {run_dir}")
    return 0


def verified_receipt(build_dir):
    """Read a receipt and require that the executables, the adapter sources and the receiver build still match it."""
    build_dir = Path(build_dir).resolve()
    path = build_dir / RECEIPT
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError):
        raise AdapterError(f"no DU receipt in {build_dir}. Run: python scripts/native_du.py build") from None
    if receipt.get("schema") != RECEIPT_SCHEMA:
        raise AdapterError(f"{path} is not a {RECEIPT_SCHEMA} receipt")
    for name, entry in receipt["executables"].items():
        if not Path(entry["path"]).is_file() or native_adapter.digest(entry["path"]) != entry["sha256"]:
            raise AdapterError(f"the executable {name} differs from the DU receipt. Rebuild: python scripts/native_du.py build")
    if native_adapter.sources() != receipt["sources"]:
        raise AdapterError("the adapter sources changed after the DU was built. Rebuild: python scripts/native_du.py build")
    ocudu_build = Path(receipt["ocudu_build"])
    ocudu_receipt = ocudu_build / native_adapter.OCUDU_RECEIPT
    if not ocudu_receipt.is_file() or native_adapter.digest(ocudu_receipt) != receipt["ocudu_receipt_sha256"]:
        raise AdapterError("the receiver was rebuilt after the DU. Rebuild: python scripts/native_du.py build")
    recipe = ocudu_build / GNB_TARGET_DIR / "CMakeFiles" / f"{GNB_TARGET}.dir"
    if not (recipe / "link.txt").is_file() or not (recipe / "flags.make").is_file() \
            or native_adapter.digest(recipe / "link.txt") != receipt["gnb"]["link_txt_sha256"] \
            or native_adapter.digest(recipe / "flags.make") != receipt["gnb"]["flags_make_sha256"]:
        raise AdapterError("the receiver build was reconfigured after the DU. Rebuild: python scripts/native_du.py build")
    source = Path(receipt["ocudu_source"])
    for item in receipt["scheduler_side"]["upstream_symbols"]:
        if not (source / item["file"]).is_file() or native_adapter.digest(source / item["file"]) != item["sha256"]:
            raise AdapterError(f"{item['file']} of the receiver source changed after the DU was built")
    correction = receipt.get("scheduler_correction")
    if not correction or not correction.get("linked"):
        raise AdapterError("this DU was built without the correction of the scheduler: its test UE is served or not, "
                           "by the slot in which it is created. Rebuild: python scripts/native_du.py build")
    for name in ("source", "corrected", "flags_make"):
        path = Path(correction[name])
        if not path.is_file() or native_adapter.digest(path) != correction[name + "_sha256"]:
            raise AdapterError(f"{path} changed after the DU was built with the corrected scheduler. Rebuild: "
                               "python scripts/native_du.py build")
    if receipt.get("patch"):
        _, current = native_adapter.patched_receiver(ocudu_build)
        if not native_adapter.receiver_patch.same_series(receipt["patch"], current):
            raise AdapterError("the patch series changed after the DU was built. Rebuild the patched receiver and the DU.")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="configure, build and test the adapter with the DU; write its receipt")
    make.add_argument("--ocudu-build-dir", help="receiver build to link against (default: build/ocudu-spark-o3, or the "
                      "one behind isac/bin with --control)")
    make.add_argument("--build-dir", help="DU build directory (default: build/ocudu-du-o3, or build/ocudu-du with --control)")
    make.add_argument("--control", action="store_true",
                      help="link the accepted Sprint 1.1 build, without the route to the receiver's estimate")
    make.add_argument("--run-dir", help="directory for the logs (default: <build-dir>/evidence)")
    make.add_argument("--jobs", type=int, default=4)
    make.add_argument("--nm", default="nm", help="the symbol lister of the toolchain (default: nm)")
    check = commands.add_parser("verify", help="check a build against its receipt and print the receipt")
    check.add_argument("--build-dir", help="DU build directory (default as for build)")
    check.add_argument("--control", action="store_true", help="the DU without the route")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return build(args)
        receipt = verified_receipt(args.build_dir or (DEFAULT_BUILD_CONTROL if args.control else DEFAULT_BUILD))
        if not args.control and not receipt["o3_route"]["compiled"]:
            raise AdapterError("this DU build has no O3 route. Build it with: python scripts/native_du.py build")
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0
    except AdapterError as error:
        print(f"native_du: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
