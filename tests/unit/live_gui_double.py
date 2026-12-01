#!/usr/bin/env python3
"""Doubles for Sprint 4.5 (selector live_gui), on a host without a browser, a GPU or a receiver.

  recording()  the kpi/v1 records of a finished deployment of the bench double of Sprint 4.3, as
               python -m ocudu_cuda_isac.telemetry --replay derives them: two scenarios, one with
               a receiver and the native sensor and one with the tap off
  as_live()    those records as a deployment writes them while it runs
  Clock        a monotonic clock that the test moves, for a server whose tick the test calls
  Viewer       what a browser does on /events, as a test needs it: one connection that reads
               whole events and says which IDs and frames it was sent
  Silent       a viewer that asks for the events and then reads nothing
  Tab          a browser tab that is left open: it keeps asking for the events of one address
               with the ID of the last frame it holds, reads what it gets and asks again when
               the server is gone, refuses it or has ended its stream, as the page does
  browser()    a program that stands in for a browser without a display: it writes a picture
  Listing      what a driver reads of the clients of the GPU behind each arm, in place of the
               listing tool of the host: the same on a host with a GPU and on one without

It is not a test module: discovery skips it.
"""

import json
from pathlib import Path
import select
import socket
import stat
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kpi_stream_double as stream_double  # noqa: E402
from ocudu_cuda_isac.telemetry import aggregator  # noqa: E402
from ocudu_cuda_isac.telemetry import kpi  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def recording(scratch, operation="continuous", loops=3, name="demo", **options):
    """A recorded stream of the bench double: (records, path of the stream, directory of the deployment)."""
    scratch = Path(scratch)
    stream_double.deploy(scratch / name, operation=operation, loops=loops, **options)
    stream_double.add_live_files(scratch / name)
    path = scratch / f"{name}.jsonl"
    aggregator.replay_deployment(scratch / name, path)
    stream = kpi.open_stream(path)
    assert not stream.problems, stream.problems
    return stream.records, path, scratch / name


def as_live(records):
    """The same records as the aggregator of a deployment writes them while it runs: live, not derived."""
    for record in records:
        record.update(source="live", state="stale" if record["stale"] else "live")
    return records


class Clock:
    """Nanoseconds of a monotonic clock that only the test moves."""

    def __init__(self, start=1_000_000_000_000):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += int(round(seconds * 1e9))
        return self.now


def parse(block):
    """One server-sent event from its lines: {"id", "event", "frame"}, or None for a comment or a retry line."""
    made = {"id": None, "event": None, "frame": None}
    for line in block.split("\n"):
        name, _, text = line.partition(": ")
        if name == "id":
            made["id"] = text
        elif name == "event":
            made["event"] = text
        elif name == "data":
            made["frame"] = json.loads(text)
    return made if made["event"] is not None else None


class Viewer:
    """One connection to /events that reads whole events. A read that waits in vain leaves the connection usable."""

    def __init__(self, port, viewer=None, last_id=None, agent="live-gui-double", timeout=5.0, after=None):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        # A browser that reconnects by itself names the event it holds in a header (last_id). The page names it in
        # its address when it asks again (after).
        query = "&".join(([] if viewer is None else [f"viewer={viewer}"]) + ([] if after is None else [f"after={after}"]))
        lines = ["GET /events" + (f"?{query}" if query else "") + " HTTP/1.1", "Host: 127.0.0.1",
                 "Accept: text/event-stream", f"User-Agent: {agent}"]
        if last_id is not None:
            lines.append(f"Last-Event-ID: {last_id}")
        self.socket.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        self.data, self.events, self.ended = b"", [], False
        while b"\r\n\r\n" not in self.data and self._more(timeout):
            pass
        head, _, self.data = self.data.partition(b"\r\n\r\n")
        words = head.split(b"\r\n")[0].split()
        self.status = int(words[1]) if len(words) > 1 else None
        self.headers = dict(line.decode("ascii").split(": ", 1) for line in head.split(b"\r\n")[1:] if b": " in line)
        self.body = None
        if self.status != 200:
            length = int(self.headers.get("Content-Length", "0"))
            while len(self.data) < length and self._more(timeout):
                pass
            self.body, self.ended = self.data[:length], True
            self.close()

    def _more(self, timeout):
        """Take what the server sent within the time. False when nothing came or the connection ended."""
        if self.ended:
            return False
        ready, _, _ = select.select([self.socket], [], [], max(timeout, 0.0))
        if not ready:
            return False
        try:
            data = self.socket.recv(65536)
        except OSError:
            data = b""
        if not data:
            self.ended = True
            return False
        self.data += data
        return True

    def read(self, count=1, timeout=5.0):
        """Read until count more events arrived, the stream ended or the time passed. Returns the new events."""
        made, deadline = [], time.monotonic() + timeout
        while len(made) < count:
            while b"\n\n" in self.data and len(made) < count:
                block, _, self.data = self.data.partition(b"\n\n")
                event = parse(block.decode("ascii"))
                if event is not None:
                    made.append(event)
            if len(made) >= count or not self._more(deadline - time.monotonic()):
                break
        self.events += made
        return made

    def ids(self):
        return [event["id"] for event in self.events if event["id"] is not None]

    def numbers(self):
        """The record numbers of the events read, without the token of their stream."""
        return [int(text.rpartition("-")[2]) for text in self.ids()]

    def close(self):
        try:
            self.socket.close()
        except OSError:
            pass


class Silent:
    """A viewer that asks for the events and reads nothing: its buffers are as small as the host allows."""

    def __init__(self, port, viewer=None):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        self.socket.connect(("127.0.0.1", port))
        path = "/events" + ("" if viewer is None else f"?viewer={viewer}")
        self.socket.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: silent\r\n\r\n".encode("ascii"))

    def close(self):
        self.socket.close()


class Tab(threading.Thread):
    """A tab that is left open on one address: it attaches whenever a server takes it, and reads."""

    def __init__(self, port, viewer, retry_s=0.2):
        super().__init__(daemon=True)
        self.port, self.viewer, self.retry_s = port, viewer, retry_s
        self.frames, self.attached, self.refused, self.finals, self.stopped = 0, 0, 0, 0, threading.Event()
        self.last_id, self.runs, self.told_to_stop = None, set(), 0

    def run(self):
        while not self.stopped.is_set():
            try:
                viewer = Viewer(self.port, self.viewer, agent=f"tab-{self.viewer}", timeout=1.0, after=self.last_id)
            except OSError:
                self.stopped.wait(self.retry_s)
                continue
            if viewer.status != 200:
                # 409: this server takes viewers of another kind. 204: the tab holds the last frame of the stream
                # that this server ended. Either way the tab asks again, as the page does.
                self.refused += viewer.status == 409
                self.told_to_stop += viewer.status == 204
                viewer.close()
                self.stopped.wait(self.retry_s)
                continue
            self.attached += 1
            final = False
            while not self.stopped.is_set() and not viewer.ended and not final:
                for event in viewer.read(1, timeout=0.5):
                    self.frames += 1
                    self.last_id = event["id"] or self.last_id
                    self.runs.add(event["frame"].get("run_id"))
                    final = final or bool(event["frame"].get("final"))
            self.finals += final
            viewer.close()
            # The page closes its connection on the last frame of a stream and keeps that frame. It then asks now
            # and then, with the ID of that frame, whether its address serves another stream.
            self.stopped.wait(self.retry_s)

    def stop(self):
        self.stopped.set()
        self.join(timeout=5)


class Listing:
    """The clients of a GPU as a driver reads them behind each of its arms, in place of nvidia-smi -q.

    A rehearsal must be the same on every host. A development host has no listing tool, and the
    DGX Spark has one that names the graphics clients of its desktop: a case that reads the tool
    of its host passes on one of them. This double answers for both. The desktop holds two
    graphics clients throughout, and the browser of the host is a third one behind an arm that
    shows the page on the host. An arm named in silent gives no reading, as a tool that did not
    answer. calls counts the readings.
    """

    DESKTOP = (("3312", "G", "/usr/lib/xorg/Xorg", "172 MiB"), ("3540", "G", "/usr/bin/gnome-shell", "201 MiB"))
    BROWSER = ("4102", "G", "/snap/firefox/5187/usr/lib/firefox/firefox", "388 MiB")

    def __init__(self, arms, silent=()):
        self.arms, self.silent, self.calls = list(arms), set(silent), 0

    def __call__(self):
        arm = self.arms[min(self.calls, len(self.arms) - 1)] if self.arms else None
        self.calls += 1
        if arm in self.silent:
            return {"clients": None, "reason": "the double of the listing gave no reading behind this arm"}
        rows = self.DESKTOP + ((self.BROWSER,) if arm == "page_local" else ())
        return {"clients": [{"pid": pid, "type": kind, "name": name, "used_gpu_memory": memory}
                            for pid, kind, name, memory in rows], "reason": None}


def browser(directory, works=True):
    """A program that takes the command line of a browser without a display and writes the picture it is told to."""
    path = Path(directory) / "chromium"
    lines = ["#!/usr/bin/env python3", "import sys",
             "target = [item.split('=', 1)[1] for item in sys.argv if item.startswith('--screenshot=')]",
             "page = [item for item in sys.argv if item.startswith('file://')]",
             "if not target or not page: sys.exit('no picture or no page was named')"]
    lines += [f"open(target[0], 'wb').write({PNG!r})"] if works else ["sys.exit('this browser draws nothing')"]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path), "chromium"
