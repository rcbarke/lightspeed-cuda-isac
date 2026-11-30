"""The host samplers of a feed: GPU, MPS clients, load on the PHY CPU set, memory, temperature (Sprint 4.4, selector kpi_stream).

A sampler reads the host and creates no CUDA context. The figures of the GPU come from the
reporting interface of the driver, nvidia-smi, which runs for the lifetime of a feed and prints
one line per period, and is started again when it ends. The client list comes from the control interface of the MPS daemon
of the deployment, two short commands per period. The load of the PHY CPU set, the memory and
the temperature are files of /proc and /sys.

Every sampler returns {"value", "reason"}. A sampler that cannot read what it samples returns a
value of null with the reason, never zero: a host without a driver, without an MPS daemon or
without the CPUs of the receiver has no GPU figure, no client list and no PHY load. A sampler
whose source stopped returns null as well, and the feed makes of that what its rule says.

Everything a sampler asks of the machine goes through one object, so that a unit case replaces
it. Standard library only.
"""

import os
from pathlib import Path
import shutil
import subprocess
import time

try:
    import pty
except ImportError:  # a host without pseudo-terminals reads its tools through a pipe
    pty = None

GPU_FIELDS = ("utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu")
GPU_NAMES = ("utilization_pct", "memory_used_mib", "memory_total_mib", "power_w", "temperature_c")
SMI = "nvidia-smi"
MPS_CONTROL = "nvidia-cuda-mps-control"
NO_DAEMON = "Cannot find MPS control daemon"


def parse_cpus(text):
    """The CPUs of a list such as "5-9,15-19". An empty text names none."""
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


class Line:
    """A process that prints one line per period, read without waiting.

    Its output is a pseudo-terminal where the host has one. A tool that leaves the buffering of
    its output to the C library writes a terminal line by line and a pipe in blocks of
    kilobytes, and a sample that arrives minutes after it was taken is no sample.
    """

    def __init__(self, command, env):
        self.master, slave = None, None
        if pty is not None:
            try:
                self.master, slave = pty.openpty()
            except OSError:
                self.master = slave = None
        try:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE if slave is None else slave,
                                            stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env,
                                            start_new_session=True)
        except OSError:
            if self.master is not None:
                os.close(self.master)
            raise
        finally:
            if slave is not None:
                os.close(slave)
        self.reader = self.process.stdout.fileno() if self.master is None else self.master
        os.set_blocking(self.reader, False)
        self.rest = b""

    def lines(self):
        """The lines that became complete since the last call."""
        try:
            data = os.read(self.reader, 1 << 16)
        except (BlockingIOError, OSError):  # nothing to read, or a terminal whose process has ended
            data = b""
        self.rest += data or b""
        whole, _, self.rest = self.rest.rpartition(b"\n")
        return [text.decode("ascii", "replace").strip() for text in whole.split(b"\n") if text.strip()]

    def status(self):
        return self.process.poll()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        if self.master is not None:
            os.close(self.master)
            self.master = None
        elif self.process.stdout is not None:
            self.process.stdout.close()


class Host:
    """What the samplers ask of the machine. A unit case passes a double of this class."""

    def read(self, path):
        try:
            return Path(path).read_text(errors="replace")
        except OSError:
            return None

    def zones(self):
        root = Path("/sys/class/thermal")
        return sorted(root.glob("thermal_zone*/temp")) if root.is_dir() else []

    def which(self, name):
        return shutil.which(name)

    def run(self, command, text="", env=None, timeout=2.0):
        """One short command with its input: (status, output). 127 for a missing tool, 124 for no answer in time."""
        try:
            done = subprocess.run(command, input=text, capture_output=True, text=True, env=env, timeout=timeout,
                                  check=False)
            return done.returncode, done.stdout + done.stderr
        except FileNotFoundError as error:
            return 127, str(error)
        except subprocess.TimeoutExpired:
            return 124, f"no answer within {timeout:g} s"

    def stream(self, command, env=None):
        return Line(command, env)

    def times(self):
        """The CPU time of this process and of the children it waited for, in seconds."""
        found = os.times()
        return found.user + found.system + found.children_user + found.children_system

    def affinity(self):
        try:
            return sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return None


def _unavailable(reason):
    return {"value": None, "reason": reason}


def _number(text):
    """A figure of nvidia-smi as a number, or None for a field that the driver does not report."""
    try:
        return float(text.strip())
    except ValueError:
        return None


class Samplers:
    """The samplers of one feed. sample(now) returns {name: {"value", "reason"}} for every one of them."""

    def __init__(self, phy_cpus="5-9,15-19", mps_pipe_dir=None, mps_log_dir=None, gpu_period_s=1.0, mps_period_s=1.0,
                 host=None):
        self.host = host or Host()
        self.phy_text, self.phy = str(phy_cpus), parse_cpus(phy_cpus)
        self.gpu_period, self.mps_period = float(gpu_period_s), float(mps_period_s)
        self.pipe_dir, self.log_dir = mps_pipe_dir, mps_log_dir
        # The two tools of the driver are started as the launcher of Sprint 4.1 starts them: with the environment of
        # the deployment and without the empty CUDA_VISIBLE_DEVICES of the aggregator, which is its own. Neither
        # creates a CUDA context.
        self.env = {name: value for name, value in os.environ.items() if name != "CUDA_VISIBLE_DEVICES"}
        self.smi, self.smi_started, self.gpu_last, self.gpu_at, self.gpu_why = None, False, None, None, None
        self.smi_again, self.gpu_restarts = None, 0
        self.mps_last, self.mps_at, self.cpu_before, self.tick = None, None, None, None

    # ---- GPU: one nvidia-smi for the lifetime of the feed, started again when it ends
    def gpu(self, now):
        if self.smi_again is not None and now >= self.smi_again:
            self.smi_again, self.smi_started = None, False
            self.gpu_restarts += 1
        if not self.smi_started:
            self.smi_started = True
            if self.host.which(SMI) is None:
                self.gpu_why = f"{SMI} is not on PATH: no driver reports the GPU of this host"
            else:
                try:
                    self.smi = self.host.stream([SMI, "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits",
                                                 "-lms", str(int(round(1000 * self.gpu_period)))], self.env)
                except OSError as error:
                    self.gpu_why = f"{SMI} could not be started: {error}"
        if self.smi is None:
            return _unavailable(self.gpu_why)
        lines, fresh = self.smi.lines(), False
        for text in lines[-1:]:
            parts = text.split(",")
            if len(parts) != len(GPU_FIELDS):
                continue
            found = dict(zip(GPU_NAMES, (_number(part) for part in parts)))
            found["not_reported"] = [name for name in GPU_NAMES if found[name] is None]
            self.gpu_last, self.gpu_at, fresh = found, now, True
        if fresh:
            # A line that was read in this call is a sample of now, whatever became of the driver behind it.
            return {"value": dict(self.gpu_last, age_s=0.0, restarts=self.gpu_restarts), "reason": None}
        status = self.smi.status()
        if status is not None:
            # The tool ended. It is started again, a few periods later, and what it printed is not shown again.
            self.smi.close()
            self.smi, self.smi_again = None, now + int(max(2.0, 2 * self.gpu_period) * 1e9)
            self.gpu_why = (f"{SMI} ended with status {status}"
                            + (" and printed no sample" if self.gpu_last is None else
                               f": its last sample is {(now - self.gpu_at) / 1e9:.1f} s old") + "; it is started again")
            return _unavailable(self.gpu_why)
        if self.gpu_last is None:
            return _unavailable(f"{SMI} has printed no sample yet")
        age = (now - self.gpu_at) / 1e9
        if age > 3 * self.gpu_period + 1.0:
            return _unavailable(f"{SMI} prints no line: its last sample is {age:.1f} s old")
        return {"value": dict(self.gpu_last, age_s=age, restarts=self.gpu_restarts), "reason": None}

    # ---- MPS: the servers of the daemon and their clients
    def mps(self, now):
        if self.mps_at is not None and (now - self.mps_at) / 1e9 < self.mps_period:
            if self.mps_last["value"] is None:
                return self.mps_last
            return {"value": dict(self.mps_last["value"], age_s=(now - self.mps_at) / 1e9), "reason": None}
        self.mps_at = now
        self.mps_last = self._mps()
        return self.mps_last if self.mps_last["value"] is None else \
            {"value": dict(self.mps_last["value"], age_s=0.0), "reason": None}

    def _mps(self):
        if self.host.which(MPS_CONTROL) is None:
            return _unavailable(f"{MPS_CONTROL} is not on PATH: this host has no MPS control interface")
        env = dict(self.env)
        if self.pipe_dir is not None:
            env["CUDA_MPS_PIPE_DIRECTORY"] = str(self.pipe_dir)
        if self.log_dir is not None:
            env["CUDA_MPS_LOG_DIRECTORY"] = str(self.log_dir)
        status, text = self.host.run([MPS_CONTROL], "get_server_list\n", env)
        if status != 0 or NO_DAEMON in text:
            return _unavailable("no MPS control daemon answers"
                                + ("" if self.pipe_dir is None else f" on {self.pipe_dir}")
                                + (f" (status {status})" if status != 0 else ""))
        servers = [int(word) for word in (line.strip() for line in text.splitlines()) if word.isdigit()]
        clients = []
        for server in servers:
            status, text = self.host.run([MPS_CONTROL], f"get_client_list {server}\n", env)
            if status == 0:
                clients += [int(word) for word in (line.strip() for line in text.splitlines()) if word.isdigit()]
        return {"value": {"servers": servers, "clients": clients, "client_count": len(clients)}, "reason": None}

    # ---- CPU: the busy share of the PHY CPU set since the reading before
    def cpu(self, now):
        text = self.host.read("/proc/stat")
        if text is None:
            return _unavailable("/proc/stat cannot be read on this host")
        found = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 5 or not parts[0].startswith("cpu") or not parts[0][3:].isdigit():
                continue
            try:
                ticks = [int(part) for part in parts[1:]]
            except ValueError:
                continue
            found[int(parts[0][3:])] = (sum(ticks[:8]), ticks[3] + (ticks[4] if len(ticks) > 4 else 0))
        online = [cpu for cpu in self.phy if cpu in found]
        if not online:
            return _unavailable(f"none of the PHY CPUs {self.phy_text} is online on this host")
        before, self.cpu_before = self.cpu_before, (now, {cpu: found[cpu] for cpu in online})
        if before is None:
            return _unavailable("the first reading of /proc/stat gives no interval yet")
        shares = []
        for cpu in online:
            if cpu not in before[1]:
                continue
            total, idle = found[cpu][0] - before[1][cpu][0], found[cpu][1] - before[1][cpu][1]
            if total > 0:
                shares.append(max(0.0, min(1.0, (total - idle) / total)))
        if not shares:
            return _unavailable("no tick of the PHY CPU set passed since the reading before")
        return {"value": {"cpus": self.phy_text, "online": len(online), "load": sum(shares) / len(shares),
                          "busiest": max(shares), "interval_s": (now - before[0]) / 1e9}, "reason": None}

    def memory(self, now):
        text = self.host.read("/proc/meminfo")
        if text is None:
            return _unavailable("/proc/meminfo cannot be read on this host")
        found = {}
        for line in text.splitlines():
            name, _, rest = line.partition(":")
            parts = rest.split()
            if name in ("MemTotal", "MemAvailable") and parts and parts[0].isdigit():
                found[name] = int(parts[0]) / 1024.0
        if len(found) != 2:
            return _unavailable("/proc/meminfo names no MemTotal or no MemAvailable")
        return {"value": {"total_mib": found["MemTotal"], "available_mib": found["MemAvailable"]}, "reason": None}

    def thermal(self, now):
        found = []
        for zone in self.host.zones():
            text = self.host.read(zone)
            try:
                found.append(int(str(text).strip()) / 1000.0)
            except ValueError:
                continue
        if not found:
            return _unavailable("this host exposes no thermal zone")
        return {"value": {"zones": len(found), "max_c": max(found), "min_c": min(found)}, "reason": None}

    def aggregator(self, now):
        return {"value": {"pid": os.getpid(), "cpu_s": self.host.times(), "cpus": self.host.affinity(),
                          "tick_ms": self.tick}, "reason": None}

    def sample(self, now):
        made = {}
        for name in ("gpu", "mps", "cpu", "memory", "thermal", "aggregator"):
            try:
                made[name] = getattr(self, name)(now)
            except Exception as error:  # a sampler never stops a feed: what it could not read is its reason
                made[name] = _unavailable(f"the sampler failed: {type(error).__name__}: {error}")
        return made

    def close(self):
        if self.smi is not None:
            self.smi.close()
            self.smi = None


def monotonic_ns():
    return time.monotonic_ns()
