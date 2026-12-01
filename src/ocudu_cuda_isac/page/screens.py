"""Pages of single records, and pictures of them (Sprint 4.5, selector live_gui).

A screenshot is evidence only together with the recorded stream that reproduces it. So a screen
is made the other way round: from the stream. The page of one record is gui/index.html with the
frame of that record in it, one file that a browser opens by itself and that connects to
nothing. It is made of the stream and the page alone, so making it again gives the same bytes,
and a picture of it is that file drawn by a browser without a display.

  choose()         which records of a stream a set of screens shows: for every scenario the
                   record in which its newest visit got its verdict, so that its figures are the
                   newest on the page; the newest record at which the deployment wrapped from its
                   last scenario to its first; and the last record, which in the operation test
                   holds the table of verdicts
  write_screens()  the page of each into a new directory, with screens.json: the stream and its
                   SHA-256, and for every screen its record, the SHA-256 of its frame and of
                   its page, and its picture
  render_png()     one page drawn by a browser of this host without a display and without the
                   GPU. A host without a browser has no picture, and says why

This module is the one part of the package that writes a file. It writes new files where its
caller says, never over one that exists and never into the deployment that it reads. The server
of the page writes none. Standard library only.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import server
from ..telemetry.kpi import KpiError

SCHEMA = "gui-screens/v1"
INDEX_FILE = "screens.json"
BROWSERS = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "firefox")
BROWSER_VARIABLE = "GUI_BROWSER"
WIDTH, HEIGHT, RENDER_TIMEOUT_S = 1920, 3000, 90
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_new(path, data):
    """Write a new file. Evidence is never overwritten. Raises KpiError."""
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise KpiError(f"{path} already exists. Evidence is never overwritten.") from None
    except OSError as error:
        raise KpiError(f"cannot create {path}: {error}") from None
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)


def outside(path, stream_path):
    """Refuse a place inside the deployment that is read: a page tool adds nothing to evidence. Raises KpiError."""
    if stream_path is None:
        return
    target, home = Path(path).resolve(), Path(stream_path).resolve().parent
    # A stream beside the deployment.json of its runner lies in a deployment. A stream that was derived into a
    # file of its own does not.
    if (home / "deployment.json").is_file() and (target == home or home in target.parents):
        raise KpiError(f"{path} lies inside {home}, the deployment that is read: a tool of the page writes nothing "
                       "into a deployment")


def choose(records):
    """The records that a set of screens shows: [{"name", "seq", "why"}], in the order of the stream."""
    made, newest, wrap, before = [], {}, None, None
    for record in records:
        for item in record.get("visit_ended") or []:
            if item.get("counted"):
                newest[item["scenario"]] = (item["position"], record["seq"], item["visit"])
        if before is not None and record.get("loop") is not None and before.get("loop") is not None \
                and record["loop"] > before["loop"]:
            wrap = record
        before = record
    for scenario, (position, seq, visit) in sorted(newest.items(), key=lambda item: item[1][0]):
        made.append({"name": f"{position + 1:02d}-{scenario}", "seq": seq,
                     "why": f"the record in which {visit}, the newest counted visit of {scenario}, got its verdict: its "
                            "figures are the newest on the page"})
    if wrap is not None:
        made.append({"name": "wrap", "seq": wrap["seq"],
                     "why": f"the newest record at which the deployment wrapped from its last scenario to its first, "
                            f"into loop {wrap['loop']}"})
    if records and "ended" in records[-1]:
        last = records[-1]
        made.append({"name": "verdicts" if last["operation"] == "test" else "ended", "seq": last["seq"],
                     "why": "the last record of the stream: the verdict of every scenario"
                            + (", which the page of the operation test ends on as a table" if last["operation"] == "test"
                               else "")})
    return made


def pages_of(records, wanted, page, evaluator=False, mode="live"):
    """The page of every wanted record of a stream that is played once: {seq: (frame, page bytes)}."""
    wanted, made = set(wanted), {}
    for frame in server.frames_of(records, evaluator, mode):
        if frame["seq"] in wanted:
            made[frame["seq"]] = (frame, server.snapshot(page, frame).encode("ascii"))
    return made


def find_browser(environ=None, which=shutil.which):
    """A browser of this host that draws a page without a display: (path, family), or (None, reason)."""
    environ = os.environ if environ is None else environ
    named = environ.get(BROWSER_VARIABLE)
    for name in ([named] if named else list(BROWSERS)):
        path = which(name)
        if path:
            return path, "firefox" if "firefox" in Path(path).name.lower() else "chromium"
    if named:
        return None, f"{BROWSER_VARIABLE} names {named}, which is no program of this host"
    return None, ("this host has none of " + ", ".join(BROWSERS) + f" on PATH: name one with {BROWSER_VARIABLE}, or "
                  "open the page in any browser")


def browser_command(path, family, page_file, picture, profile, width=WIDTH, height=HEIGHT):
    """The command that draws one page into a picture. No display and no GPU: the picture is no client of either."""
    address = Path(page_file).resolve().as_uri() + "?theme=light"
    if family == "firefox":
        return [path, "--headless", "--no-remote", "--profile", str(profile), f"--window-size={width},{height}",
                "--screenshot", str(picture), address]
    made = [path, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
            "--force-device-scale-factor=1", f"--user-data-dir={profile}", f"--window-size={width},{height}",
            f"--screenshot={picture}"]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        made.append("--no-sandbox")
    return made + [address]


def render_png(page_file, picture, browser=None, run=subprocess.run):
    """Draw one page into a PNG with a browser of this host. Returns {"png", "browser", "reason"}."""
    path, family = browser if browser is not None else find_browser()
    if path is None:
        return {"png": None, "browser": None, "reason": family}
    picture = Path(picture)
    profile = picture.parent / f"browser-profile-{picture.stem}"
    profile.mkdir()
    command = browser_command(path, family, page_file, picture, profile)
    # A browser that draws a picture gets no GPU either: it is given no device, as the server is.
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", MOZ_HEADLESS="1")
    try:
        done = run(command, capture_output=True, text=True, timeout=RENDER_TIMEOUT_S, check=False, env=environment)
        said = f"status {done.returncode}: {(done.stderr or done.stdout or '').strip()[-240:]}"
    except (OSError, subprocess.TimeoutExpired) as error:
        said = f"{type(error).__name__}: {error}"
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    drawn = picture.is_file() and picture.read_bytes()[:8] == PNG_MAGIC
    # A browser that was installed as a snap sees its own /tmp and the home directory, and nothing else.
    return {"png": picture.name if drawn else None, "browser": path,
            "reason": None if drawn else f"{Path(path).name} drew no picture ({said}). A browser that was installed "
                                          "as a snap reads and writes under the home directory only"}


def write_screens(records, directory, page_file=server.PAGE_FILE, stream_path=None, evaluator=False, mode="live",
                  png=True, browser=None, run=subprocess.run):
    """Write the page of every chosen record into a new directory, with its index. Returns the index.

    png False writes no picture. browser is (path, family) or None for the one of this host.
    """
    directory = Path(directory)
    outside(directory, stream_path)
    try:
        page = Path(page_file).read_text(encoding="ascii")
    except (OSError, ValueError) as error:
        raise KpiError(f"cannot read the page {page_file}: {error}") from None
    chosen = choose(records)
    if not chosen:
        raise KpiError("the stream holds no visit with a verdict: there is no screen to write")
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        raise KpiError(f"{directory} already exists. Evidence is never overwritten.") from None
    pages = pages_of(records, [item["seq"] for item in chosen], page, evaluator, mode)
    found = (None, "no picture was asked for") if not png else browser if browser is not None else find_browser()
    screens = []
    for item in chosen:
        frame, data = pages[item["seq"]]
        name = f"{item['name']}.html"
        write_new(directory / name, data)
        picture = {"png": None, "browser": None, "reason": found[1]} if found[0] is None else \
            render_png(directory / name, directory / f"{item['name']}.png", found, run)
        screens.append({"name": item["name"], "seq": item["seq"], "id": frame["id"], "why": item["why"],
                        "scenario_in_effect": (frame["header"]["scenario"] or {}).get("name"), "phase": frame["phase"],
                        "loop": next(fact["text"] for fact in frame["header"]["facts"] if fact["label"] == "Loop"),
                        "frame_sha256": sha256(server.encode(frame)), "page": name, "page_sha256": sha256(data),
                        "png": picture["png"], "png_sha256": None if picture["png"] is None
                        else sha256((directory / picture["png"]).read_bytes()), "png_reason": picture["reason"]})
    index = {"schema": SCHEMA, "run_id": records[0]["run_id"], "mode": mode, "evaluator": bool(evaluator),
             "stream": None if stream_path is None else str(stream_path),
             "stream_sha256": None if stream_path is None else sha256(Path(stream_path).read_bytes()),
             "records": len(records), "page_file": str(page_file), "page_file_sha256": sha256(page.encode("ascii")),
             "browser": found[0], "pictures": sum(item["png"] is not None for item in screens),
             "rule": "the page of a record is the page file with the frame of that record in it, and a frame is a "
                     "function of the records of the stream up to its own: scripts/serve_gui.py "
                     + {"live": "--live STREAM", "replay": "--replay STREAM"}.get(mode, "--fixture")
                     + (" --evaluator on" if evaluator else "") + " --snapshot SEQ --output FILE writes the same bytes "
                     "again",
             "screens": screens}
    write_new(directory / INDEX_FILE, (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("ascii"))
    return index


def problems(index, records, page_file=None, directory=None):
    """Why the screens of an index are not those of a stream: a page that is made again must have the same bytes."""
    try:
        page = Path(page_file or index["page_file"]).read_text(encoding="ascii")
    except (OSError, ValueError) as error:
        return [f"cannot read the page: {error}"]
    made = pages_of(records, [item["seq"] for item in index["screens"]], page, index["evaluator"], index["mode"])
    found = []
    for item in index["screens"]:
        if item["seq"] not in made:
            found.append(f"{item['name']}: the stream holds no record {item['seq']}")
            continue
        frame, data = made[item["seq"]]
        if sha256(server.encode(frame)) != item["frame_sha256"] or sha256(data) != item["page_sha256"]:
            found.append(f"{item['name']}: the page of record {item['seq']}, made again from the stream, has other bytes")
        elif directory is not None and (Path(directory) / item["page"]).read_bytes() != data:
            found.append(f"{item['name']}: the archived page is not the one that the stream gives")
    return found


def offline(args, records, mode, stream_path=None):
    """--frames, --snapshot and --screens: the frames of a stream that is played once, without a server."""
    evaluator = args.evaluator == "on"
    if args.screens is not None:
        index = write_screens(records, args.screens, args.page, stream_path, evaluator, mode, png=args.png == "on")
        print(f"serve_gui: {len(index['screens'])} page(s) in {args.screens}, {index['pictures']} with a picture"
              + ("" if index["pictures"] == len(index["screens"]) or args.png == "off" else
                 f" ({index['screens'][0]['png_reason']})") + f"; {INDEX_FILE} names the record of each")
        return 0
    made = list(server.frames_of(records, evaluator, mode))
    if args.snapshot is not None:
        if args.output is None:
            raise KpiError("--snapshot names the file of its page with --output")
        outside(args.output, stream_path)
        found = [item for item in made if item["seq"] == args.snapshot]
        if not found:
            raise KpiError(f"the stream holds no record {args.snapshot}: it holds 0 to {len(made) - 1}")
        try:
            page = Path(args.page).read_text(encoding="ascii")
        except (OSError, ValueError) as error:
            raise KpiError(f"cannot read the page {args.page}: {error}") from None
        write_new(args.output, server.snapshot(page, found[0]).encode("ascii"))
        print(f"serve_gui: the page of record {args.snapshot} is {args.output}")
        return 0
    lines = b"".join(server.encode(item) + b"\n" for item in made)
    if args.output is None:
        print(lines.decode("ascii"), end="")
    else:
        outside(args.output, stream_path)
        write_new(args.output, lines)
        print(f"serve_gui: {len(made)} frame(s) in {args.output}")
    return 0
