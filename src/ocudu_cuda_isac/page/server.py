"""The server of the page: one frame per record as a server-sent event (Sprint 4.5, selector live_gui).

    python scripts/serve_gui.py --live DIR                 a deployment as it runs: DIR/kpi.jsonl
    python scripts/serve_gui.py --replay DIR               a recorded stream, at its recorded pace
    python scripts/serve_gui.py --replay DIR --speed 4     the same, four times as fast
    python scripts/serve_gui.py --fixture                  the smoke outputs of Sprint 0.3
    python scripts/serve_gui.py --replay DIR --frames      print the frame of every record: what the
                                                           page shows of it, without a server
    python scripts/serve_gui.py --replay DIR --snapshot 216 --output FILE.html
                                                           one page with the frame of one record in it
    python scripts/serve_gui.py --replay DIR --screens OUT the page of every scenario, of a wrap and of
                                                           the last record, each with a picture

The process reads records from its source, makes one gui-frame/v1 object of each with the logic
of frame.py, and sends the newest frame to every attached viewer at each tick of its display
rate, 10 per second at most. A frame is complete by itself, so a viewer that falls behind loses
frames and nothing else: each viewer has a queue of a fixed number of frames, the oldest is
dropped and counted when it is full, and a viewer that takes nothing for the write timeout is
detached. No viewer can block the tick, and none can reach the aggregator, which this process
never talks to.

What a request can do:

    GET /          the page, gui/index.html, from memory
    GET /events    the frames as server-sent events. The ID of an event is that of its record,
                   behind a token of its stream. A viewer that reconnects with Last-Event-ID, or
                   with the same ID as ?after= in its address, gets the frames behind that ID that
                   the server still holds and none twice; one that holds the last frame of a stream
                   that ended gets nothing; and one that comes from another stream starts with the
                   newest frame. ?viewer=remote or ?viewer=local says where the viewer says it is
    GET /frame     the newest frame as JSON
    GET /status    what the server did: its source, its viewers with their frames sent and
                   dropped, and its own process

Nothing else is served, and no request names a file: no request can read outside the stream or
write anywhere. The process opens two files for reading, the page and the stream, and none for
writing: the three commands above that write a file serve nothing, and screens.py holds them. It
binds to localhost. It sets CUDA_VISIBLE_DEVICES to the empty string for itself and
places itself on the CPUs it is given, both in isolate(), which main() calls and nothing else
does. Standard library only.
"""

import argparse
import hashlib
import http.client
import http.server
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import frame as frames
from . import source as sources
from ..telemetry import kpi
from ..telemetry.kpi import KpiError

STATUS_SCHEMA = "gui-server/v1"
ROOT = Path(__file__).resolve().parents[3]
PAGE_FILE = ROOT / "gui" / "index.html"
LOG_FILE = "gui.log"
BIND, PORT, DISPLAY_HZ = "127.0.0.1", 8765, 10.0
QUEUE_FRAMES, BACKLOG_FRAMES, MAX_VIEWERS = 8, 64, 8
# The IDs of the first frames that a tick left unsent, kept so that the digest of the frames sent can be made again.
COALESCED_KEPT = 64
WRITE_TIMEOUT_S, KEEP_ALIVE_S, SEND_BUFFER = 10.0, 15.0, 65536
VIEWERS = ("remote", "local")
EXPECT = ("any", "remote", "local", "none")
FRAME_MARK = "<!--FRAME-->"
CUDA_LIBRARIES = ("libcuda", "libnvidia", "libcudart", "libnvinfer")
BROWSERS = ("firefox", "chrome", "chromium", "brave", "msedge", "vivaldi", "opera", "epiphany", "Web Content",
            "Isolated Web", "Socket Process", "WebKitNetwork", "GeckoMain")
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
       "img-src data:; base-uri 'none'; form-action 'none'")


SETTINGS_SCHEMA = "kpi-page/v1"
SETTINGS_FIELDS = ("schema", "status", "start", "bind", "port", "display_hz_max", "timeline_s", "evaluator_overlay",
                   "frame_schema")
DEFAULT_SETTINGS = {"schema": SETTINGS_SCHEMA, "status": "proposed", "start": False, "bind": BIND, "port": PORT,
                    "display_hz_max": 10, "timeline_s": 60, "evaluator_overlay": False, "frame_schema": frames.SCHEMA}


def settings_of(profile):
    """The settings of the page that the experiment profile declares under kpi_page.server. Raises KpiError."""
    try:
        settings = profile["kpi_page"]["server"]
    except (KeyError, TypeError) as error:
        raise KpiError(f"the profile names no {error}: a page reads kpi_page.server of it") from None
    if not isinstance(settings, dict) or set(settings) != set(SETTINGS_FIELDS) or settings["schema"] != SETTINGS_SCHEMA:
        raise KpiError(f"kpi_page.server is a {SETTINGS_SCHEMA} object with exactly: " + ", ".join(SETTINGS_FIELDS))
    if settings["status"] not in kpi.STATUSES:
        raise KpiError('the status of the settings of a page is "proposed" or "calibrated"')
    for name in ("start", "evaluator_overlay"):
        if type(settings[name]) is not bool:
            raise KpiError(f"kpi_page.server.{name} is true or false")
    if type(settings["port"]) is not int or not 0 <= settings["port"] <= 65535 or not isinstance(settings["bind"], str):
        raise KpiError("kpi_page.server names the address and the port that the server listens on")
    rate, span = settings["display_hz_max"], settings["timeline_s"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate <= DISPLAY_HZ:
        raise KpiError(f"display_hz_max is above zero and at most {DISPLAY_HZ:g}: the display rate of a page is bounded")
    if span != frames.TIMELINE_S or settings["frame_schema"] != frames.SCHEMA:
        raise KpiError(f"the page draws the last {frames.TIMELINE_S:g} s of a stream as {frames.SCHEMA} objects")
    return settings


def encode(frame):
    """A frame as the bytes that are sent and hashed: one ASCII line of JSON with sorted names."""
    return json.dumps(frame, sort_keys=True, separators=(",", ":")).encode("ascii")


def chain(digest, data):
    """The digest of the frames sent so far: SHA-256 of the digest before and the bytes of this frame."""
    return hashlib.sha256(bytes.fromhex(digest) + data).hexdigest()


def frames_of(records, evaluator=False, mode="live", operation=None):
    """The frames of a stream that is played once, in order: what a server of that mode sends of it.

    operation "continuous" marks no frame as final, as a recording that wraps does not.
    """
    page = frames.Page(evaluator, mode)
    for record in records:
        final = False if operation == "continuous" else None
        yield page.frame(record, record["seq"], 0 if operation == "continuous" else None, final)


def digest_of(records, evaluator=False, mode="live", operation=None, unsent=()):
    """The chained digest and the count of the frames of a stream, as the server that sent them holds them.

    unsent names the IDs of the frames that the server made and did not send, because a newer
    one was due at the same tick: they are in no digest.
    """
    digest, count, unsent = "00" * 32, 0, set(unsent)
    for made in frames_of(records, evaluator, mode, operation):
        if made["id"] not in unsent:
            digest, count = chain(digest, encode(made)), count + 1
    return digest, count


def snapshot(page, frame):
    """The page with one frame in it: a file that a browser opens by itself and that connects to nothing."""
    if FRAME_MARK not in page:
        raise KpiError(f"the page holds no {FRAME_MARK}: a frame has no place in it")
    text = encode(frame).decode("ascii").replace("</", "<\\/")
    return page.replace(FRAME_MARK, f"<script>window.FRAME = {text};</script>", 1)


def maps_cuda(text=None):
    """Whether this process maps a CUDA library, from /proc/self/maps, or None where that cannot be read."""
    if text is None:
        try:
            text = Path("/proc/self/maps").read_text()
        except OSError:
            return None
    names = {line.split(None, 5)[5] for line in text.splitlines() if len(line.split(None, 5)) == 6}
    return any(any(mark in Path(name).name for mark in CUDA_LIBRARIES) for name in names)


def parse_cpus(text):
    """The CPUs of a list such as "0-2,10-14"."""
    found = set()
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        first, _, last = part.partition("-")
        low, high = int(first), int(last or first)
        if low < 0 or high < low:
            raise ValueError(f"{text!r} is no list of CPUs")
        found.update(range(low, high + 1))
    return sorted(found)


def isolate(cpus=None):
    """Make the calling process a page server: without a GPU, and on the CPUs it is given.

    These are the two acts of the server that change a process, and what a process is given its
    children inherit. main() calls this once, before it serves, and nothing else does.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if cpus:
        wanted = parse_cpus(cpus)
        try:
            os.sched_setaffinity(0, [cpu for cpu in wanted if cpu in os.sched_getaffinity(0)] or wanted)
        except (AttributeError, OSError, ValueError):
            pass


def peer_of(address, port, proc=Path("/proc")):
    """The process at the other end of a connection from this host, read back from the kernel.

    Returns {"pid", "name", "uid", "kind", "reason"}. kind is "browser" for a process whose
    name is that of a browser, "forwarded" for an SSH daemon, "process" for another one of this
    user, and "unreadable" when the socket belongs to a process that this user cannot inspect,
    as a connection that an SSH daemon forwards usually does. A host without /proc/net/tcp gives
    "unknown" with its reason.
    """
    made = {"pid": None, "name": None, "uid": None, "kind": "unknown", "reason": None}
    try:
        packed = socket.inet_aton(address)
        wanted = "%08X:%04X" % (int.from_bytes(packed, "little"), port)
        inode = None
        for line in (proc / "net" / "tcp").read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) > 9 and fields[1].upper() == wanted:
                made["uid"], inode = int(fields[7]), fields[9]
                break
    except (OSError, ValueError) as error:
        made["reason"] = f"the kernel table of connections cannot be read: {error}"
        return made
    if inode is None or inode == "0":
        made["reason"] = "the kernel lists no socket for this end of the connection"
        return made
    link = f"socket:[{inode}]"
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            for descriptor in (entry / "fd").iterdir():
                try:
                    if os.readlink(descriptor) == link:
                        name = (entry / "comm").read_text().strip()
                        made.update(pid=int(entry.name), name=name,
                                    kind="forwarded" if name.startswith("sshd") else
                                    "browser" if any(mark.lower() in name.lower() for mark in BROWSERS) else "process")
                        return made
                except OSError:
                    continue
        except OSError:
            continue
    made.update(kind="unreadable", reason=f"the socket belongs to the user {made['uid']} and to no process that this "
                                           "user can inspect: a connection that an SSH daemon forwards looks like this")
    return made


# ---------------------------------------------------------------- viewers
class Viewer:
    """One attached viewer: a queue of a fixed number of frames between the tick and its connection."""

    def __init__(self, number, peer, declared, agent, limit, now):
        self.number, self.peer, self.declared, self.agent, self.limit = number, peer, declared, agent, limit
        self.queue, self.ready = [], threading.Condition()
        self.sent, self.dropped, self.first_id, self.last_id = 0, 0, None, None
        self.attached_ns, self.detached_ns, self.reason, self.observed = now, None, None, None

    def offer(self, event):
        """Give the viewer an event. A full queue loses its oldest frame, which is counted."""
        with self.ready:
            if len(self.queue) >= self.limit:
                self.queue.pop(0)
                self.dropped += 1
            self.queue.append(event)
            self.ready.notify()

    def take(self, timeout):
        with self.ready:
            if not self.queue:
                self.ready.wait(timeout)
            return self.queue.pop(0) if self.queue else None

    def record(self):
        return {"number": self.number, "peer": self.peer, "declared": self.declared, "agent": self.agent,
                "observed": self.observed, "state": "attached" if self.detached_ns is None else "detached",
                "attached_ns": self.attached_ns, "detached_ns": self.detached_ns, "reason": self.reason,
                "first_id": self.first_id, "last_id": self.last_id, "sent": self.sent, "dropped": self.dropped,
                "queued": len(self.queue)}


class Hub:
    """The frames of a server and its viewers. The tick publishes, a connection takes."""

    def __init__(self, expect="any", queue_frames=QUEUE_FRAMES, backlog_frames=BACKLOG_FRAMES, max_viewers=MAX_VIEWERS,
                 clock=time.monotonic_ns, say=None):
        if expect not in EXPECT:
            raise KpiError("a server expects viewers that are any, remote, local or none")
        self.expect, self.queue_frames, self.max_viewers, self.clock = expect, queue_frames, max_viewers, clock
        self.lock, self.backlog, self.limit = threading.Lock(), [], backlog_frames
        self.viewers, self.past, self.numbers = [], [], 0
        self.refused, self.last_refused_ns, self.say = {}, {}, say or (lambda event: None)
        self.emitted, self.digest, self.final_id, self.newest, self.placeholder = 0, "00" * 32, None, None, None
        self.closing, self.token = False, None

    # ---- the tick
    def publish(self, frame, final=False):
        """Send one frame to every viewer and keep it for one that reconnects."""
        data = encode(frame)
        event = {"id": frame["id"], "data": data, "final": bool(final)}
        with self.lock:
            if self.token is None:
                # The ID that a viewer sends back names its stream: one of another deployment resumes nothing.
                self.token = hashlib.sha256(str(frame.get("run_id")).encode("utf-8")).hexdigest()[:8]
            self.emitted += 1
            self.digest = chain(self.digest, data)
            self.newest = event
            self.backlog.append(event)
            del self.backlog[:-self.limit]
            if final:
                self.final_id = frame["id"]
            viewers = list(self.viewers)
        for viewer in viewers:
            viewer.offer(event)

    def hold(self, frame):
        """A frame for a viewer that attaches before the stream holds a record. It has no ID and is in no digest."""
        event = {"id": None, "data": encode(frame), "final": False}
        with self.lock:
            fresh = self.placeholder is None or self.placeholder["data"] != event["data"]
            self.placeholder = event
            viewers = list(self.viewers) if fresh and self.newest is None else []
        for viewer in viewers:
            viewer.offer(event)

    # ---- a connection
    def admit(self, declared):
        """Whether a viewer that says where it is may attach: (admitted, reason)."""
        with self.lock:
            if self.expect != "any" and declared != self.expect:
                self.refused[declared] = self.refused.get(declared, 0) + 1
                self.last_refused_ns[declared] = self.clock()
                reason = (f"this server takes viewers that say they are {self.expect}, and this one says "
                          f"{declared}" if self.expect != "none" else "this server takes no viewer")
            elif len(self.viewers) >= self.max_viewers:
                reason = f"{self.max_viewers} viewers are attached, which is the most this server takes"
            else:
                return True, None
        self.say({"event": "refused", "declared": declared, "reason": reason})
        return False, reason

    def attach(self, peer, declared, agent, last_id=None):
        """Attach a viewer. It is given the frames behind last_id that are still held, or the newest one."""
        with self.lock:
            self.numbers += 1
            viewer = Viewer(self.numbers, peer, declared, agent, self.queue_frames, self.clock())
            if last_id is not None:
                first = [event for event in self.backlog if event["id"] is not None and event["id"] > last_id]
            else:
                first = [self.newest] if self.newest is not None else \
                    [self.placeholder] if self.placeholder is not None else []
            for event in first[-self.queue_frames:]:
                viewer.queue.append(event)
            viewer.dropped += max(len(first) - self.queue_frames, 0)
            self.viewers.append(viewer)
        self.say({"event": "attached", "viewer": viewer.number, "peer": peer, "declared": declared, "agent": agent})
        return viewer

    def detach(self, viewer, reason):
        with self.lock:
            if viewer in self.viewers:
                self.viewers.remove(viewer)
                viewer.detached_ns, viewer.reason = self.clock(), reason
                self.past.append(viewer)
                del self.past[:-64]
        self.say({"event": "detached", "viewer": viewer.number, "reason": reason, "sent": viewer.sent,
                  "dropped": viewer.dropped, "first_id": viewer.first_id, "last_id": viewer.last_id})

    def close(self):
        """Wake every connection so that it ends."""
        self.closing = True
        with self.lock:
            viewers = list(self.viewers)
        for viewer in viewers:
            with viewer.ready:
                viewer.ready.notify_all()

    def status(self):
        with self.lock:
            viewers, past = list(self.viewers), list(self.past)
            made = {"attached": len(viewers), "ever": self.numbers, "refused": dict(self.refused),
                    "last_refused_ns": dict(self.last_refused_ns), "expect": self.expect, "max": self.max_viewers,
                    "queue_frames": self.queue_frames,
                    "frames": {"emitted": self.emitted, "sha256": self.digest, "final_id": self.final_id,
                               "last_id": None if self.newest is None else self.newest["id"],
                               "held_for_reconnect": len(self.backlog)}}
        made["attachments"] = [viewer.record() for viewer in sorted(past + viewers, key=lambda viewer: viewer.number)]
        made["declared"] = sorted({viewer.declared for viewer in viewers})
        made["dropped"] = sum(viewer.dropped for viewer in past + viewers)
        return made


# ---------------------------------------------------------------- requests
class Handler(http.server.BaseHTTPRequestHandler):
    """One request. The routes are fixed: no request names a file, and none writes."""

    server_version, protocol_version = "ocudu-cuda-isac-gui", "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002 - the name of the base class
        return

    def _send(self, status, kind, body, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    def _json(self, status, value):
        self._send(status, "application/json", json.dumps(value, sort_keys=True).encode("ascii") + b"\n")

    def _refuse(self):
        self._send(405, "text/plain; charset=ascii", b"this server answers GET and nothing else\n", (("Allow", "GET, HEAD"),))

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        served = self.server.served
        url = urllib.parse.urlsplit(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", served.page, (("Content-Security-Policy", CSP),))
        elif url.path == "/status":
            self._json(200, served.status())
        elif url.path == "/frame":
            event = served.hub.newest or served.hub.placeholder
            if event is None:
                self._json(404, {"problem": "the server holds no frame yet"})
            else:
                self._send(200, "application/json", event["data"] + b"\n")
        elif url.path == "/events" and self.command == "GET":
            self._events(urllib.parse.parse_qs(url.query))
        else:
            self._send(404, "text/plain; charset=ascii", b"no such page: this server holds /, /events, /frame and /status\n")

    def _events(self, query):
        hub = self.server.served.hub
        declared = (query.get("viewer") or ["unspecified"])[0]
        declared = declared if declared in VIEWERS else "unspecified"
        # The event that the viewer holds: a browser that reconnects by itself names it in a header, and the page
        # names it in its address when it asks again.
        held = self.headers.get("Last-Event-ID") or (query.get("after") or [""])[0]
        token, _, number = str(held).rpartition("-")
        last_id = int(number) if number.isdigit() and token == hub.token else None
        admitted, reason = hub.admit(declared)
        if not admitted:
            self._json(409, {"problem": reason, "expect": hub.expect})
            return
        if hub.final_id is not None and last_id is not None and last_id >= hub.final_id:
            # The viewer holds the last frame of a stream that ended: it is told to stop asking.
            self._send(204, "text/plain; charset=ascii", b"")
            return
        peer = "%s:%d" % self.client_address[:2]
        viewer = hub.attach(peer, declared, str(self.headers.get("User-Agent", ""))[:200], last_id)
        reason = "the connection ended"
        try:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self.server.served.send_buffer)
            self.connection.settimeout(self.server.served.write_timeout_s)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(b"retry: 2000\n\n")
            self.wfile.flush()
            viewer.observed = peer_of(*self.client_address[:2])
            idle = 0.0
            while not hub.closing:
                event = viewer.take(0.5)
                # A viewer sends nothing behind its request: a connection that can be read was closed at its end.
                if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                    reason = "the viewer closed its connection"
                    break
                if event is None:
                    idle += 0.5
                    if idle >= self.server.served.keep_alive_s:
                        idle = 0.0
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                    continue
                idle = 0.0
                head = b"" if event["id"] is None else b"id: %s-%d\n" % (hub.token.encode("ascii"), event["id"])
                self.wfile.write(head + b"event: frame\ndata: " + event["data"] + b"\n\n")
                self.wfile.flush()
                viewer.sent += 1
                if event["id"] is not None:
                    viewer.first_id = event["id"] if viewer.first_id is None else viewer.first_id
                    viewer.last_id = event["id"]
                if event["final"]:
                    reason = "the stream ended: the viewer holds its last frame"
                    break
            else:
                reason = "the server ended"
        except socket.timeout:
            reason = f"the viewer took nothing for {self.server.served.write_timeout_s:g} s"
        except OSError as error:
            reason = f"the connection ended: {type(error).__name__}"
        finally:
            hub.detach(viewer, reason)


class Quiet(http.server.ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, True

    def handle_error(self, request, client_address):  # a viewer that went away is no error of the server
        return


class Served:
    """One page server: its source, its page, its hub and its counters. serve() runs the tick."""

    def __init__(self, source, page_file=PAGE_FILE, bind=BIND, port=PORT, evaluator=False, expect="any",
                 display_hz=DISPLAY_HZ, queue_frames=QUEUE_FRAMES, backlog_frames=BACKLOG_FRAMES,
                 write_timeout_s=WRITE_TIMEOUT_S, keep_alive_s=KEEP_ALIVE_S, send_buffer=SEND_BUFFER, say=None,
                 clock=time.monotonic_ns):
        if not 0 < display_hz <= DISPLAY_HZ:
            raise KpiError(f"the display rate is above zero and at most {DISPLAY_HZ:g} frames per second")
        self.source, self.evaluator, self.display_hz, self.clock = source, bool(evaluator), float(display_hz), clock
        self.page_file = Path(page_file)
        try:
            self.page = self.page_file.read_bytes()
        except OSError as error:
            raise KpiError(f"cannot read the page {self.page_file}: {error}") from None
        if not self.page.isascii() or FRAME_MARK.encode() not in self.page:
            raise KpiError(f"{self.page_file} is no page of this server: it is ASCII and holds {FRAME_MARK}")
        self.say = say or (lambda event: None)
        self.hub = Hub(expect, queue_frames, backlog_frames, clock=clock, say=self.say)
        self.logic = frames.Page(self.evaluator, source.mode)
        self.write_timeout_s, self.keep_alive_s, self.send_buffer = write_timeout_s, keep_alive_s, send_buffer
        self.built, self.coalesced, self.unsent, self.loop, self.ended, self.began = 0, 0, [], None, False, clock()
        try:
            self.http = Quiet((bind, port), Handler)
        except OSError as error:
            raise KpiError(f"cannot listen on {bind}:{port}: {error}") from None
        self.http.served = self
        self.bind, self.port = self.http.server_address[:2]
        self.thread = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)

    def loopback(self):
        return str(self.bind).startswith("127.") or self.bind in ("localhost", "::1")

    def start(self):
        self.thread.start()
        self.say({"event": "listening", "bind": self.bind, "port": self.port, "loopback": self.loopback(),
                  "pid": os.getpid(), "source": self.source.describe(), "evaluator": self.evaluator,
                  "expect": self.hub.expect})
        return self

    def tick(self, now=None):
        """One tick of the display rate: read what is due, and send the newest frame. Returns the frames sent."""
        now = self.clock() if now is None else now
        pending = None
        for record, loop, event_id, final in self.source.poll(now):
            if loop != self.loop and self.loop is not None:
                self.logic.reset()
            self.loop = loop
            made = self.logic.frame(record, event_id, loop, final)
            self.built += 1
            if pending is not None:
                self.coalesced += 1
                if len(self.unsent) < COALESCED_KEPT:
                    self.unsent.append(pending[0]["id"])
            pending = (made, final)
        if pending is None:
            if self.hub.newest is None:
                self.hub.hold(frames.waiting(self.source.mode, self.source.waiting_for(), self.source.run_id))
            return 0
        self.hub.publish(*pending)
        if pending[1]:
            self.ended = True
        return 1

    def serve(self, stopped=None, parent=None, sleep=time.sleep, until_done=False):
        """Run the tick until the server is told to stop, its parent is gone, or (until_done) its source ended."""
        period = 1.0 / self.display_hz
        gone = (lambda: os.getppid() != parent) if parent else (lambda: False)
        reason = None
        while reason is None:
            self.tick()
            if stopped is not None and stopped():
                reason = "signal"
            elif gone():
                reason = "parent"
            elif until_done and self.source.done:
                reason = "source"
            else:
                sleep(period)
        return reason

    def close(self, reason=None):
        self.hub.close()
        self.http.shutdown()
        self.http.server_close()
        made = dict(self.status(), event="ended", reason=reason)
        self.say(made)
        return made

    def status(self):
        try:
            cpus = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = None
        times = os.times()
        wall = (self.clock() - self.began) / 1e9
        source = self.source
        return dict(self.hub.status(), schema=STATUS_SCHEMA, pid=os.getpid(), bind=self.bind, port=self.port,
                    loopback=self.loopback(), source=source.describe(), evaluator=self.evaluator,
                    display_hz_max=self.display_hz, ended=self.ended, run_id=source.run_id, now_ns=self.clock(),
                    records={"read": source.read, "rejected": source.rejected, "framed": self.built,
                             "coalesced": self.coalesced, "coalesced_first": list(self.unsent)},
                    files_read=[str(self.page_file)] + ([str(source.path)] if getattr(source, "path", None) else []),
                    files_written=[],
                    process={"cpus": cpus, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                             "maps_cuda": maps_cuda(), "cpu_s": times.user + times.system, "wall_s": wall,
                             "cpu_share": (times.user + times.system) / wall if wall > 0 else None})


# ---------------------------------------------------------------- beside a deployment
def start_beside(directory, cpus, parent, log, port=PORT, bind=BIND, evaluator=False, expect="any", python=None):
    """Start the page server of one deployment as a process of its own: (process, command, environment given).

    The runner of a deployment calls this once, before its first visit, with the stream that
    takes what the process prints: one JSON object per line, for its start, every viewer that
    attached, was refused or went away, and its end. The process gets no GPU and leads a session
    of its own. It ends when the process that started it is gone, or when it is signalled.
    """
    command = [python or sys.executable, "-m", "ocudu_cuda_isac.page", "--live", str(directory), "--bind", str(bind),
               "--port", str(port), "--evaluator", "on" if evaluator else "off", "--expect-viewer", expect]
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


def said_of(log_path, event):
    """The lines of one kind that a server printed so far, as objects. A line that is still being written is left."""
    made = []
    try:
        text = Path(log_path).read_text(encoding="ascii", errors="replace")
    except OSError:
        return made
    for line in text.split("\n")[:-1]:
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict) and found.get("event") == event:
            made.append(found)
    return made


def status_of(port, bind=BIND, timeout=2.0):
    """What a running server says of itself, or {"problem": ...}."""
    try:
        with urllib.request.urlopen(f"http://{bind}:{port}/status", timeout=timeout) as answer:
            return json.loads(answer.read().decode("ascii"))
    except (OSError, ValueError, urllib.error.URLError) as error:
        return {"problem": f"the page server on {bind}:{port} does not answer: {error}"}


def watch(port, bind=BIND, viewer=None, last_id=None, timeout_s=30.0):
    """Read the events of a server as a page does: yields (ID, frame) until the stream ends. Raises KpiError.

    The ID is the text that the server sent: the token of the stream and the number of the
    record. An event without one, the frame of a server that waits for its stream, has None.
    """
    connection = http.client.HTTPConnection(bind, port, timeout=timeout_s)
    try:
        headers = {"Accept": "text/event-stream", "User-Agent": "ocudu-cuda-isac-gui-watch"}
        if last_id is not None:
            headers["Last-Event-ID"] = str(last_id)
        connection.request("GET", "/events" + ("" if viewer is None else f"?viewer={viewer}"), headers=headers)
        answer = connection.getresponse()
        if answer.status != 200:
            raise KpiError(f"the page server on {bind}:{port} answered /events with status {answer.status}: "
                           + answer.read().decode("ascii", "replace").strip()[:200])
        event_id, data = None, None
        while True:
            line = answer.fp.readline()
            if not line:
                return
            line = line.decode("ascii").rstrip("\n")
            if line.startswith("id: "):
                event_id = line[4:]
            elif line.startswith("data: "):
                data = line[6:]
            elif not line and data is not None:
                frame = json.loads(data)
                yield event_id, frame
                if frame.get("final"):
                    return
                event_id, data = None, None
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise KpiError(f"the events of the page server on {bind}:{port} ended with {type(error).__name__}: {error}") from None
    finally:
        connection.close()


# ---------------------------------------------------------------- command line
def build_parser():
    parser = argparse.ArgumentParser(prog="python scripts/serve_gui.py", description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", type=Path, metavar="DIR", help="a deployment of scripts/run_demo.py as it runs")
    source.add_argument("--replay", type=Path, metavar="DIR", help="a finished deployment, or a kpi.jsonl file")
    source.add_argument("--fixture", action="store_true", help="the smoke outputs of Sprint 0.3")
    parser.add_argument("--operation", choices=sources.OPERATIONS, default="continuous",
                        help="replay and fixture: continuous wraps from the last record to the first, test plays once")
    parser.add_argument("--speed", type=float, default=1.0, help="replay and fixture: 1 is the recorded pace")
    parser.add_argument("--bind", default=BIND, help=f"address to listen on (default {BIND}: this host only)")
    parser.add_argument("--port", type=int, default=PORT, help=f"port to listen on (default {PORT}; 0 takes a free one)")
    parser.add_argument("--evaluator", choices=("on", "off"), default="off",
                        help="send the evaluator overlay, which holds what needs the truth of the entries")
    parser.add_argument("--expect-viewer", choices=EXPECT, default="any",
                        help="take only viewers that say they are remote or local, or none")
    parser.add_argument("--display-hz", type=float, default=DISPLAY_HZ, help=f"frames per second, {DISPLAY_HZ:g} at most")
    parser.add_argument("--cpus", help="place the server on these CPUs, outside the PHY CPU set")
    parser.add_argument("--parent", type=int, help="end when this process is no longer the parent")
    parser.add_argument("--page", type=Path, default=PAGE_FILE, help="the page to serve (default: gui/index.html)")
    parser.add_argument("--frames", action="store_true", help="print the frame of every record and serve nothing")
    parser.add_argument("--snapshot", type=int, metavar="SEQ", help="write the page with the frame of this record in it")
    parser.add_argument("--output", type=Path, help="new file for --frames or --snapshot (default for --frames: print)")
    parser.add_argument("--screens", type=Path, metavar="DIR",
                        help="write the page of every scenario, of the newest wrap and of the last record into this "
                             "new directory, with a picture of each where this host has a browser")
    parser.add_argument("--png", choices=("on", "off"), default="on", help="--screens: draw the pictures (default on)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.fixture:
            source = sources.fixture(ROOT, args.operation, args.speed)
        elif args.replay is not None:
            path = sources.stream_path(args.replay)
            source = sources.Recorded(sources.read_recording(path), args.operation, args.speed, path)
        else:
            source = sources.Live(args.live)
        if args.frames or args.snapshot is not None or args.screens is not None:
            # Without a server: the frames of a stream that is played once. The one module that writes does it.
            from . import screens
            if args.live is not None:
                path = sources.stream_path(args.live)
                return screens.offline(args, sources.read_recording(path), "live", path)
            return screens.offline(args, source.records, source.mode, source.path)
        asked = []

        def stop(number, frame):
            asked.append(signal.Signals(number).name)

        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, stop)
        isolate(args.cpus)

        def say(event):
            print(json.dumps(event, sort_keys=True), flush=True)

        served = Served(source, args.page, args.bind, args.port, args.evaluator == "on", args.expect_viewer,
                        args.display_hz, say=say).start()
    except KpiError as error:
        parser.exit(2, f"serve_gui: {error}\n")
    if not served.loopback():
        print(json.dumps({"event": "note", "note": f"the server listens on {served.bind}, which is not this host alone: "
                                                   "the page has no access control"}), flush=True)
    reason = served.serve(stopped=lambda: bool(asked), parent=args.parent)
    served.close(reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
