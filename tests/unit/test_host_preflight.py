"""Unit gate of the read-only preflight of a further host (implementation index I-01): python tests/unit/test_host_preflight.py

scripts/host_preflight.py is run by the owner of a host that holds no checkout. Here it reads a
host that is a scratch directory and a table of answers, so that every parser has a known
answer and nothing of this machine decides a case:

  * the record names the model, the OS, the kernel, the driver, the CUDA toolkit, TensorRT, the
    GPU with its MIG capability and state, the free disk, the container runtime and who holds
    the GPU, and lists every query it made;
  * a host without nvidia-smi gives a record with nulls and their reason, and asks nothing of it;
  * a report whose TensorRT differs from the reference host marks every engine for a rebuild
    and no artifact for a refit, and so does another GPU; an equal host rebuilds none;
  * the tool reads and never writes but its one record, which it never overwrites;
  * it is one file of the standard library that runs from an empty directory, and its syntax is
    that of Python 3.6, so that a host with an older interpreter can run it.
"""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/host_preflight.py"
sys.path.insert(0, str(ROOT / "scripts"))
import host_preflight as hp  # noqa: E402

TRIPLET = f"{platform.machine()}-linux-gnu"
LISTING = """==============NVSMI LOG==============

Timestamp                                 : Wed Dec  9 12:00:00 2026
Driver Version                            : 590.48.01
CUDA Version                              : 13.2

Attached GPUs                             : 1
GPU 0000000F:01:00.0
    Product Name                          : NVIDIA GB10
    GPU UUID                              : GPU-11111111-2222-3333-4444-555555555555
    MIG Mode
        Current                           : N/A
        Pending                           : N/A
    Processes
        GPU instance ID                   : N/A
        Process ID                        : 4242
            Type                          : C
            Name                          : /home/user/isac/bin/pilot_ls --plan plan.json
            Used GPU Memory               : 512 MiB
        Process ID                        : 77
            Type                          : G
            Name                          : /usr/bin/gnome-shell
            Used GPU Memory               : 90 MiB
"""
HEADER = "#define NV_TENSORRT_MAJOR 11\n#define NV_TENSORRT_MINOR 5\n#define NV_TENSORRT_PATCH 0\n#define NV_TENSORRT_BUILD 63\n"
SPARK = {
    ("nvidia-smi", "-q"): LISTING,
    ("nvidia-smi", "--query-gpu=index,name,uuid,memory.total,compute_cap", "--format=csv,noheader"):
        "0, NVIDIA GB10, GPU-11111111-2222-3333-4444-555555555555, [N/A], 12.1\n",
    ("nvidia-smi", "--query-gpu=index,mig.mode.current,mig.mode.pending", "--format=csv,noheader"): "0, [N/A], [N/A]\n",
    ("nvidia-smi", "-L"): "GPU 0: NVIDIA GB10 (UUID: GPU-11111111-2222-3333-4444-555555555555)\n",
    ("/opt/cuda/bin/nvcc", "--version"): "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.5, "
                                         "V13.5.37\n",
    ("dpkg-query", "-W", "-f", "${Package} ${Version}\\n", "libnvinfer*", "tensorrt*"): "libnvinfer11 11.5.0.63-1+cuda13.0\n",
    ("docker", "--version"): "Docker version 28.0.1, build 068a01e\n",
    ("nvidia-ctk", "--version"): "NVIDIA Container Toolkit CLI version 1.18.0\n",
}
STATION = dict(SPARK)
STATION.update({
    ("nvidia-smi", "--query-gpu=index,name,uuid,memory.total,compute_cap", "--format=csv,noheader"):
        "0, GPU of the station, GPU-99999999-2222-3333-4444-555555555555, 97887 MiB, 10.3\n",
    ("nvidia-smi", "--query-gpu=index,mig.mode.current,mig.mode.pending", "--format=csv,noheader"): "0, Enabled, Enabled\n",
    ("nvidia-smi", "-L"): "GPU 0: GPU of the station (UUID: GPU-99999999-2222-3333-4444-555555555555)\n"
                          "  MIG 3g.48gb     Device  0: (UUID: MIG-aaaaaaaa-0000-0000-0000-000000000001)\n"
                          "  MIG 3g.48gb     Device  1: (UUID: MIG-aaaaaaaa-0000-0000-0000-000000000002)\n",
})


class FakeHost:
    """A host of files in a scratch directory and of answers in a table. A query that the table lacks has no answer."""

    def __init__(self, root, answers, tools=("nvidia-smi", "dpkg-query", "docker", "nvidia-ctk"), tensorrt="11.5.0.63",
                 wheels=None):
        self.root, self.answers, self.tools, self.asked = Path(root), answers, tools, []
        # The wheels of the interpreter that runs this test are no fact of the host under test.
        self.wheels = dict(wheels or {})
        files = {"etc/os-release": 'NAME="Ubuntu"\nVERSION_ID="24.04"\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\nID=ubuntu\n',
                 "sys/devices/virtual/dmi/id/product_name": "NVIDIA_DGX_Spark\n",
                 "sys/devices/virtual/dmi/id/sys_vendor": "NVIDIA\n",
                 "proc/meminfo": "MemTotal:       125000000 kB\nMemFree:  1 kB\n",
                 "proc/cpuinfo": "processor\t: 0\nmodel name\t: a CPU\n",
                 "proc/driver/nvidia/version": "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  590.48.01  Release\n",
                 "proc/4242/comm": "pilot_ls\n", "proc/900/comm": "nvidia-cuda-mps-control\n",
                 "proc/901/comm": "nvidia-cuda-mps-server\n", "proc/1/comm": "systemd\n"}
        if tensorrt:
            parts = tensorrt.split(".")
            header = "".join(f"#define NV_TENSORRT_{name} {value}\n" for name, value in zip(
                ("MAJOR", "MINOR", "PATCH", "BUILD"), parts))
            files[f"usr/include/{TRIPLET}/NvInferVersion.h"] = header
            files[f"usr/lib/{TRIPLET}/libnvinfer.so.{tensorrt}"] = ""
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def tool(self, command, timeout):
        self.asked.append(tuple(command))
        if tuple(command) in self.answers:
            return 0, self.answers[tuple(command)], ""
        return 1, "", "no answer in the table"

    def which(self, name):
        return f"/usr/bin/{name}" if name in self.tools else None

    def host(self, environ=None):
        return hp.Host(str(self.root), self.tool, self.which, environ if environ is not None else {"CUDA_HOME": "/opt/cuda"},
                       wheels=lambda: dict(self.wheels))

    def listing(self):
        return sorted(str(path.relative_to(self.root)) for path in self.root.rglob("*"))


class PreflightTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def collect(self, name="spark", answers=SPARK, **options):
        fake = FakeHost(self.scratch / name, answers, **options)
        saved = hp.os.path.isfile
        # The toolkit root of the table is no directory of this machine: its compiler stands in for it.
        hp.os.path.isfile = lambda path: True if path == "/opt/cuda/bin/nvcc" else saved(path)
        try:
            report = hp.collect(fake.host())
        finally:
            hp.os.path.isfile = saved
        return fake, report

    def test_the_record_names_what_a_chain_needs_to_know_and_lists_every_query(self):
        fake, report = self.collect()
        before = fake.listing()
        self.assertEqual(report["schema"], "host-preflight/v1")
        self.assertEqual((report["host"]["model"], report["host"]["vendor"], report["host"]["memory_kib"]),
                         ("NVIDIA_DGX_Spark", "NVIDIA", 125000000))
        self.assertEqual((report["os"]["id"], report["os"]["version_id"], report["os"]["pretty_name"]),
                         ("ubuntu", "24.04", "Ubuntu 24.04.3 LTS"))
        self.assertEqual(report["os"]["kernel"], platform.release())
        self.assertEqual((report["driver"]["version"], report["cuda"]["served_by_driver"]), ("590.48.01", "13.2"))
        self.assertEqual((report["cuda"]["toolkit_version"], report["cuda"]["nvcc"]), ("13.5.37", "/opt/cuda/bin/nvcc"))
        tensorrt = report["tensorrt"]
        self.assertEqual((tensorrt["version"], tensorrt["version_from"]), ("11.5.0.63", "the headers"))
        self.assertEqual(tensorrt["header"], {"version": "11.5.0.63", "directory": f"/usr/include/{TRIPLET}"})
        self.assertEqual(tensorrt["libraries"], ["libnvinfer.so.11.5.0.63"])
        self.assertEqual(tensorrt["packages"], {"libnvinfer11": "11.5.0.63-1+cuda13.0"})
        self.assertEqual(report["gpus"], [{"index": 0, "name": "NVIDIA GB10", "memory_total": None,
                                           "uuid": "GPU-11111111-2222-3333-4444-555555555555", "compute_capability": "12.1"}])
        # A GPU for which the driver reports no MIG mode cannot be partitioned.
        self.assertEqual((report["mig"]["capable"], report["mig"]["enabled"], report["mig"]["instances"]), (False, False, []))
        self.assertEqual(report["mig"]["by_gpu"], [{"gpu": 0, "current": None, "pending": None}])
        holders = report["gpu_holders"]
        self.assertEqual([(item["pid"], item["type"], item["name"], item["memory"]) for item in holders["clients"]],
                         [(4242, "C", "/home/user/isac/bin/pilot_ls", "512 MiB"), (77, "G", "/usr/bin/gnome-shell", "90 MiB")])
        self.assertEqual((holders["compute_clients"], holders["graphics_clients"], holders["mps_daemon"]), (1, 1, True))
        self.assertEqual([item["name"] for item in holders["mps"]], ["nvidia-cuda-mps-control", "nvidia-cuda-mps-server"])
        self.assertIsNotNone(holders["clients"][0]["user"])   # the owner of /proc/4242 of the scratch host
        self.assertEqual(report["container"]["names"], ["docker"])
        self.assertEqual(report["container"]["runtimes"]["docker"]["version"], "Docker version 28.0.1, build 068a01e")
        self.assertEqual(sorted(report["container"]["nvidia_toolkit"]), ["nvidia-ctk"])
        self.assertTrue(all(item["free_bytes"] > 0 for item in report["disk"]))
        # Every query is listed with its status, and every one of them is a query of the table: nothing else ran.
        self.assertEqual([item["command"] for item in report["commands"]], [" ".join(command) for command in fake.asked])
        self.assertTrue(all(command in SPARK for command in fake.asked), fake.asked)
        self.assertTrue(all(item["status"] == 0 for item in report["commands"]))
        self.assertIn("nothing", report["changed"])
        # Nothing of the host was written, and the record is a JSON object of plain values.
        self.assertEqual(fake.listing(), before)
        self.assertEqual(json.loads(json.dumps(report))["facts_sha256"], report["facts_sha256"])
        self.assertEqual(report["facts"]["tensorrt"], "11.5.0.63")
        lines = hp.summary(report)
        self.assertIn("tensorrt     11.5.0.63, from the headers", lines)
        self.assertTrue(any(line.startswith("mig          capable: False") for line in lines))

    def test_a_partitioned_gpu_is_read_with_its_instances_and_a_host_without_a_gpu_with_its_reason(self):
        _, station = self.collect("station", STATION)
        self.assertEqual((station["mig"]["capable"], station["mig"]["enabled"], station["mig"]["modes"]),
                         (True, True, ["Enabled"]))
        self.assertEqual([(item["gpu"], item["profile"], item["device"]) for item in station["mig"]["instances"]],
                         [(0, "3g.48gb", 0), (0, "3g.48gb", 1)])
        self.assertEqual(station["gpus"][0]["memory_total"], "97887 MiB")
        fake, bare = self.collect("bare", {}, tools=(), tensorrt=None)
        self.assertEqual((bare["gpus"], bare["mig"]["capable"], bare["tensorrt"]["version"]), ([], None, None))
        self.assertEqual(bare["mig"]["capable_basis"], "nvidia-smi is not on the path or did not answer")
        self.assertFalse([command for command in fake.asked if command[0] == "nvidia-smi"])
        # The driver is still read where the kernel names its module.
        self.assertEqual(bare["driver"]["version"], "590.48.01")
        self.assertEqual(bare["gpu_holders"]["listing_read"], False)
        # Without a header the release is that of the wheel, and the record says where it was read.
        _, wheel = self.collect("wheel", {}, tools=(), tensorrt=None, wheels={"tensorrt": "10.9.0.34"})
        self.assertEqual((wheel["tensorrt"]["version"], wheel["tensorrt"]["version_from"], wheel["tensorrt"]["wheels"]),
                         ("10.9.0.34", "a wheel of this interpreter", {"tensorrt": "10.9.0.34"}))
        # A header is read before a wheel: the engines are built against the headers.
        _, both = self.collect("both", wheels={"tensorrt": "10.9.0.34"})
        self.assertEqual((both["tensorrt"]["version"], both["tensorrt"]["version_from"]), ("11.5.0.63", "the headers"))

    def test_another_tensorrt_marks_every_engine_for_a_rebuild_and_no_artifact_for_a_refit(self):
        _, reference = self.collect()
        _, same = self.collect("second")
        found = hp.compare(same, reference)
        self.assertEqual((found["differences"], found["engines"]["rebuild"], found["artifacts"]["refit"]), ([], "none", "none"))
        _, other = self.collect("third", tensorrt="10.3.0.26")
        found = hp.compare(other, reference)
        self.assertEqual(found["differences"], [{"fact": "tensorrt", "here": "10.3.0.26", "reference": "11.5.0.63"}])
        self.assertEqual((found["engines"]["rebuild"], found["artifacts"]["refit"]), ("all", "none"))
        self.assertIn('tensorrt is "10.3.0.26" here and "11.5.0.63" on the reference host', found["engines"]["because"])
        self.assertIn("copied and verified by hash", found["artifacts"]["because"])
        # Another GPU rebuilds every engine as well, and a host whose TensorRT is not found cannot build one yet.
        _, station = self.collect("station", STATION)
        found = hp.compare(station, reference)
        self.assertEqual([item["fact"] for item in found["differences"]],
                         ["gpu", "compute_capability", "mig_capable", "mig_mode"])
        self.assertEqual((found["engines"]["rebuild"], found["artifacts"]["refit"], found["mig"]["instances_here"]),
                         ("all", "none", 2))
        _, bare = self.collect("bare", SPARK, tensorrt=None)
        bare["tensorrt"]["version"] = None
        found = hp.compare(bare, reference)
        self.assertEqual((found["engines"]["rebuild"], found["engines"]["buildable_here"], found["artifacts"]["refit"]),
                         ("all", False, "none"))
        lines = hp.compared(hp.compare(other, reference))
        self.assertTrue(lines[-2].startswith("engines      rebuild all"))
        self.assertTrue(lines[-1].startswith("artifacts    refit none"))
        with self.assertRaises(hp.PreflightError):
            hp.compare({"schema": "another"}, reference)

    def test_the_parsers_have_known_answers(self):
        self.assertEqual(hp.header_version(HEADER), "11.5.0.63")
        self.assertEqual(hp.header_version(HEADER.replace("NV_TENSORRT_", "TRT_").replace(" 11\n", "_ENTERPRISE 11\n")
                                           .replace(" 5\n", "_ENTERPRISE 5\n").replace(" 0\n", "_ENTERPRISE 0\n")
                                           .replace(" 63\n", "_ENTERPRISE 63\n")), "11.5.0.63")
        self.assertIsNone(hp.header_version("#define NV_TENSORRT_MAJOR 11\n"))
        self.assertEqual(hp.toolkit_version(SPARK[("/opt/cuda/bin/nvcc", "--version")]), "13.5.37")
        self.assertEqual(hp.mig_section(LISTING), (None, None))
        self.assertEqual(hp.mig_section(LISTING.replace("N/A\n        Pending", "Enabled\n        Pending")), ("Enabled", None))
        self.assertEqual([hp.known(value) for value in ("[N/A]", "N/A", "", None, " 12.1 ")], [None, None, None, None, "12.1"])
        self.assertEqual(hp.csv_rows("0, a, b\n\nbroken line\n1, c, d\n", 3), [["0", "a", "b"], ["1", "c", "d"]])
        self.assertEqual(hp.os_release('ID=ubuntu\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\n')["PRETTY_NAME"], "Ubuntu 24.04.3 LTS")
        self.assertEqual(hp.key_values(LISTING)["Driver Version"], "590.48.01")

    def test_the_command_writes_one_record_never_overwrites_it_and_compares_two(self):
        _, reference = self.collect()
        _, other = self.collect("other", tensorrt="10.3.0.26")
        first, second = self.scratch / "reference.json", self.scratch / "other.json"
        hp.write(reference, str(first))
        hp.write(other, str(second))
        with self.assertRaises(hp.PreflightError) as refused:
            hp.write(other, str(first))
        self.assertIn("A record is never overwritten", str(refused.exception))
        self.assertEqual(hp.load(str(first))["facts_sha256"], reference["facts_sha256"])
        kept = self.scratch / "compare.json"
        with contextlib.redirect_stdout(io.StringIO()) as said:
            status = hp.main(["compare", "--reference", str(first), str(second), "--output", str(kept)])
        self.assertEqual(status, 0)
        self.assertIn("1 difference(s)", said.getvalue())
        self.assertIn("engines      rebuild all", said.getvalue())
        self.assertEqual(json.loads(kept.read_text())["schema"], "host-preflight-compare/v1")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(hp.main(["show", str(first)]), 0)
        self.assertIn("gpu          NVIDIA GB10", said.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(hp.main(["record", "--output", str(first)]), 2)
            self.assertEqual(hp.main(["show", str(self.scratch / "absent.json")]), 2)
        self.assertIn("already exists", errors.getvalue())
        self.assertEqual(hp.load(str(first))["facts_sha256"], reference["facts_sha256"])   # as it was

    def test_it_is_one_file_of_the_standard_library_that_runs_from_an_empty_directory(self):
        source = SCRIPT.read_text(encoding="ascii")
        tree = ast.parse(source, feature_version=(3, 6))
        allowed = {"argparse", "datetime", "getpass", "glob", "hashlib", "json", "os", "platform", "re", "shutil", "socket",
                   "subprocess", "sys", "importlib", "pwd", "grp"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertLessEqual({name.name.split(".")[0] for name in node.names}, allowed)
            elif isinstance(node, ast.ImportFrom):
                self.assertIn((node.module or "").split(".")[0], allowed)
        self.assertNotIn("ocudu_cuda_isac", source)
        # No command that it starts can change the host: each is a query of a known tool.
        commands = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "ask"]
        self.assertGreaterEqual(len(commands), 8)
        for word in ("install", "modprobe", "systemctl", "sudo", " -mig ", "--set", "rm "):
            self.assertNotIn(word, source, word)
        # Copied alone into an empty directory, it writes its record there and nothing else.
        empty = self.scratch / "empty"
        empty.mkdir()
        shutil.copy(SCRIPT, empty / "host_preflight.py")
        done = subprocess.run([sys.executable, "-I", "host_preflight.py"], cwd=empty, capture_output=True, text=True,
                              timeout=120, check=False, env={"PATH": os.environ.get("PATH", "")})
        self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
        self.assertEqual(sorted(path.name for path in empty.iterdir()), ["host_preflight.json", "host_preflight.py"])
        report = hp.load(str(empty / "host_preflight.json"))
        self.assertEqual(report["schema"], "host-preflight/v1")
        self.assertIn("nothing of this host was changed", done.stdout)
        again = subprocess.run([sys.executable, "-I", "host_preflight.py"], cwd=empty, capture_output=True, text=True,
                               timeout=120, check=False, env={"PATH": os.environ.get("PATH", "")})
        self.assertEqual(again.returncode, 2)
        self.assertIn("A record is never overwritten", again.stderr)


if __name__ == "__main__":
    unittest.main()
