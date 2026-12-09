"""Unit vectors of the host-state record (Sprint 5.6, selector host_tuning_slo, first pass; built with Sprint 5.1).

    python tests/unit/test_host_state.py

The first vector of the card's Unit step: a host report with a compute client, a desktop session or
a governor other than performance fails the quiet-host check and names the cause. The host is a
scratch tree of sysfs and procfs files and a listing of nvidia-smi, so the vectors run on any host.
The reduction of repeated runs and the rejection of a calibration by its host-state hash belong to
the second pass of the ticket. Standard library only.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import host_state  # noqa: E402

NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
LISTING = """==============NVSMI LOG==============
Driver Version                            : 580.95.05
GPU 0000000F:01:00.0
    Product Name                          : NVIDIA GB10
    Persistence Mode                      : Enabled
    Compute Mode                          : Default
    Temperature
        GPU Current Temp                  : 41 C
    Utilization
        GPU                               : 0 %
    Processes{processes}
"""
CLIENT = """
        GPU instance ID                   : N/A
        Compute instance ID               : N/A
        Process ID                        : {pid}
            Type                          : {kind}
            Name                          : {name}
            Used GPU Memory               : {memory} MiB"""


def host(directory, governor="performance", clients=(), desktop=(), mps=False, cpus=20, powersave=()):
    """A scratch host: sysfs and procfs trees and the tool that answers for nvidia-smi."""
    sysfs, proc = Path(directory) / "sys", Path(directory) / "proc"
    for cpu in range(cpus):
        base = sysfs / f"devices/system/cpu/cpu{cpu}"
        (base / "cpufreq").mkdir(parents=True)
        (base / "cpufreq/scaling_governor").write_text(("powersave" if cpu in powersave else governor) + "\n")
        (base / "cpufreq/scaling_cur_freq").write_text("2808000\n")
        (base / "cpu_capacity").write_text("1024\n" if cpu >= cpus // 2 else "718\n")
    (sysfs / "devices/system/cpu").mkdir(parents=True, exist_ok=True)
    (sysfs / "devices/system/cpu/online").write_text(f"0-{max(cpus, 1) - 1}\n")
    (sysfs / "devices/system/cpu/isolated").write_text("\n")
    (sysfs / "module/drm_kms_helper/parameters").mkdir(parents=True)
    (sysfs / "module/drm_kms_helper/parameters/poll").write_text("N\n")
    (sysfs / "class/thermal/thermal_zone0").mkdir(parents=True)
    (sysfs / "class/thermal/thermal_zone0/temp").write_text("43500\n")
    (sysfs / "class/thermal/thermal_zone0/type").write_text("cpu-thermal\n")
    (proc / "sys/net/core").mkdir(parents=True)
    for name in host_state.UPSTREAM_BUFFERS:
        (proc / "sys/net/core" / name).write_text("33554432\n")
    (proc / "cmdline").write_text("BOOT_IMAGE=/boot/vmlinuz root=/dev/nvme0n1p2 ro\n")
    names = list(desktop) + (["nvidia-cuda-mps-control", "nvidia-cuda-mps-server"] if mps else [])
    for number, name in enumerate(names):
        entry = proc / str(1000 + number)
        entry.mkdir()
        (entry / "comm").write_text(name + "\n")
        (entry / "environ").write_bytes(b"HOME=/root\0CUDA_MPS_PIPE_DIRECTORY=/work/build/mps/pipe\0" if "mps" in name
                                        else b"HOME=/root\0")
    listing = LISTING.format(processes="".join(CLIENT.format(pid=pid, kind=kind, name=name, memory=memory)
                                               for pid, kind, name, memory in clients) or "                         : None")
    asked = []

    def tool(command, environment=None, text=None, timeout=20):
        asked.append((command, text))
        if command[0] == "nvidia-smi":
            return listing
        return "100.0\n" if text and text.startswith("get_default_active_thread_percentage") else None

    return sysfs, proc, tool, asked


class QuietHostTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def record(self, **facts):
        sysfs, proc, tool, self.asked = host(self.temp.name, **facts)
        return host_state.collect(sysfs, proc, tool, now=NOW, affinity=range(20))

    def test_a_tuned_host_without_clients_and_without_a_desktop_is_quiet(self):
        report = self.record()
        self.assertEqual(report["schema"], "host-state/v1")
        self.assertEqual(report["quiet_host"], {"quiet": True, "causes": []})
        settings = report["settings"]
        self.assertEqual(settings["governors"], {"performance": "0-19"})
        # The PHY CPU set, where none is stated: the CPUs of the largest capacity.
        self.assertEqual(settings["phy_cpu_set"], {"cpus": "10-19", "origin": "the CPUs of the largest capacity"})
        upstream = settings["upstream_performance"]
        self.assertEqual((upstream["script"], upstream["governor_performance"], upstream["drm_kms_polling_disabled"],
                          upstream["network_buffers_set"]), ("scripts/ocudu_performance", True, True, True))
        self.assertEqual((settings["gpu"]["name"], settings["gpu"]["driver"]), ("NVIDIA GB10", "580.95.05"))
        self.assertEqual(settings["mps"]["daemon"], False)
        self.assertEqual(report["readings"]["thermal_zones"], [{"zone": "thermal_zone0", "type": "cpu-thermal",
                                                                "celsius": 43.5}])
        self.assertEqual(report["readings"]["gpu_temperature"], "41 C")

    def test_a_compute_client_fails_the_check_and_is_named(self):
        report = self.record(clients=[(4242, "C", "/work/build/ocudu-adapter-o3/observer/pilot_ls", 318)])
        found = report["quiet_host"]
        self.assertFalse(found["quiet"])
        self.assertEqual([item["cause"] for item in found["causes"]], ["compute_client"])
        self.assertIn("1 program(s) hold the GPU as a compute client: /work/build/ocudu-adapter-o3/observer/pilot_ls",
                      found["causes"][0]["detail"])

    def test_a_desktop_session_fails_the_check_and_is_named(self):
        report = self.record(desktop=["Xorg", "gnome-shell"],
                             clients=[(2101, "G", "/usr/lib/xorg/Xorg", 162), (2377, "G", "/usr/bin/gnome-shell", 44)])
        found = report["quiet_host"]
        self.assertEqual([item["cause"] for item in found["causes"]], ["desktop_session"])
        self.assertIn("processes Xorg, gnome-shell; 2 program(s) hold the GPU as a graphics client: /usr/bin/gnome-shell, "
                      "/usr/lib/xorg/Xorg", found["causes"][0]["detail"])
        # The tool names a client by its whole command line. The record keeps the executable: the
        # arguments hold the numbers of one process, and two processes of one program are one name.
        browser = "/opt/google/chrome/chrome --type=gpu-process --crashpad-handler-pid={} --enable-crash-reporter=bcc083a5"
        with tempfile.TemporaryDirectory() as other:
            sysfs, proc, tool, _ = host(other, clients=[(498100, "G", browser.format(498035), 71),
                                                        (498200, "G", browser.format(498036), 12)])
            said = host_state.collect(sysfs, proc, tool, now=NOW, affinity=[0])
            self.assertEqual(said["settings"]["graphics_clients"], ["/opt/google/chrome/chrome"])
            self.assertEqual(said["quiet_host"]["causes"][0]["detail"], "a desktop session runs: processes none by name; 1 "
                             "program(s) hold the GPU as a graphics client: /opt/google/chrome/chrome")
            self.assertEqual([item["name"] for item in said["readings"]["gpu_clients"]], ["/opt/google/chrome/chrome"] * 2)
            # The digest of the settings does not move with the numbers of a process.
            sysfs, proc, tool, _ = host(other + "/again", clients=[(7, "G", browser.format(11), 71)])
            self.assertEqual(host_state.collect(sysfs, proc, tool, now=NOW, affinity=[0])["settings"]["graphics_clients"],
                             said["settings"]["graphics_clients"])
            self.assertNotIn("crashpad", json.dumps(said))
        self.assertEqual(host_state.gpu_clients("Process ID : 7\n Name : \n Type : C\n")[0],
                         {"pid": "7", "type": "C", "name": None, "used_gpu_memory": None})
        # A session that holds no client of the GPU is a desktop session all the same, and so is a
        # graphics client whose process has another name.
        for facts in ({"desktop": ["gnome-shell"]}, {"clients": [(7, "G", "/opt/viewer", 9)]}):
            with tempfile.TemporaryDirectory() as other:
                sysfs, proc, tool, _ = host(other, **facts)
                causes = host_state.collect(sysfs, proc, tool, now=NOW, affinity=[0])["quiet_host"]["causes"]
                self.assertEqual([item["cause"] for item in causes], ["desktop_session"])

    def test_a_governor_other_than_performance_fails_the_check_and_is_named(self):
        report = self.record(governor="schedutil")
        found = report["quiet_host"]
        self.assertEqual([item["cause"] for item in found["causes"]], ["governor"])
        self.assertIn("the governor is not performance: schedutil on CPUs 0-19", found["causes"][0]["detail"])
        self.assertFalse(report["settings"]["upstream_performance"]["governor_performance"])
        with tempfile.TemporaryDirectory() as other:
            sysfs, proc, tool, _ = host(other, powersave=(3, 4, 9))
            mixed = host_state.collect(sysfs, proc, tool, now=NOW, affinity=[0])
            self.assertIn("powersave on CPUs 3-4,9", mixed["quiet_host"]["causes"][0]["detail"])
        with tempfile.TemporaryDirectory() as other:
            sysfs, proc, tool, _ = host(other, cpus=0)
            none = host_state.collect(sysfs, proc, tool, now=NOW, affinity=[0])
            self.assertIn("exposes no scaling governor", none["quiet_host"]["causes"][0]["detail"])

    def test_every_cause_that_holds_is_named_in_one_order(self):
        report = self.record(governor="ondemand", desktop=["Xorg"], clients=[(1, "C+G", "/opt/render", 12)])
        self.assertEqual([item["cause"] for item in report["quiet_host"]["causes"]], list(host_state.CAUSES))

    def test_the_mps_server_is_a_setting_and_no_compute_client(self):
        report = self.record(mps=True, clients=[(1001, "C", "nvidia-cuda-mps-server", 30)])
        self.assertTrue(report["quiet_host"]["quiet"])
        mps = report["settings"]["mps"]
        self.assertEqual((mps["daemon"], mps["server"], mps["default_active_thread_percentage"]), (True, True, "100.0"))
        self.assertEqual(mps["environment"], {"CUDA_MPS_PIPE_DIRECTORY": "/work/build/mps/pipe"})
        # The daemon was asked one question and given no command that changes it.
        asked = [text for command, text in self.asked if command[0] == host_state.MPS_CONTROL]
        self.assertEqual(asked, ["get_default_active_thread_percentage\n"])
        with tempfile.TemporaryDirectory() as other:
            sysfs, proc, tool, _ = host(other, mps=True, clients=[(1001, "C", "nvidia-cuda-mps-server", 30),
                                                                   (5, "M+C", "/work/sense_core", 200)])
            client = host_state.collect(sysfs, proc, tool, now=NOW, affinity=[0])
            self.assertEqual(client["settings"]["compute_clients"], ["/work/sense_core"])
            self.assertEqual([item["cause"] for item in client["quiet_host"]["causes"]], ["compute_client"])

    def test_the_hash_names_the_settings_and_no_reading(self):
        first = self.record()
        again = json.loads(json.dumps(first))
        again["recorded_utc"] = "2027-01-01T00:00:00Z"
        again["readings"]["thermal_zones"][0]["celsius"] = 71.0
        again["readings"]["load_average"] = [9.0, 9.0, 9.0]
        self.assertEqual(host_state.state_hash(again), first["state_sha256"])
        changed = json.loads(json.dumps(first))
        changed["settings"]["governors"] = {"schedutil": "0-19"}
        self.assertNotEqual(host_state.state_hash(changed), first["state_sha256"])
        sysfs, proc, tool, _ = host(Path(self.temp.name) / "second")  # a host with the same settings, read later
        later = host_state.collect(sysfs, proc, tool, now=datetime(2027, 1, 1, tzinfo=timezone.utc), affinity=range(4))
        self.assertEqual(later["state_sha256"], first["state_sha256"])

    def test_a_record_is_written_once_read_back_and_refused_when_its_settings_were_edited(self):
        report = self.record(governor="schedutil")
        path = Path(self.temp.name) / "run" / "host_state.json"
        host_state.write(report, path)
        self.assertEqual(host_state.load(path), report)
        self.assertTrue(path.read_text(encoding="ascii").isascii())
        with self.assertRaisesRegex(host_state.HostStateError, "never overwritten"):
            host_state.write(report, path)
        tool = [sys.executable, str(ROOT / "scripts/host_state.py")]
        checked = subprocess.run(tool + ["check", str(path)], capture_output=True, text=True, check=False)
        self.assertEqual(checked.returncode, 1)
        self.assertIn("not a quiet host: governor: the governor is not performance: schedutil on CPUs 0-19", checked.stdout)
        shown = subprocess.run(tool + ["show", str(path)], capture_output=True, text=True, check=False)
        self.assertEqual(shown.returncode, 0)
        self.assertIn("quiet host: no", shown.stdout)
        edited = json.loads(path.read_text())
        edited["settings"]["governors"] = {"performance": "0-19"}
        path.write_text(json.dumps(edited))
        refused = subprocess.run(tool + ["check", str(path)], capture_output=True, text=True, check=False)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("the settings do not have the hash the record names", refused.stderr)

    def test_the_cpu_lists_of_the_kernel_are_read_and_written(self):
        self.assertEqual(host_state.cpu_list("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(host_state.cpu_text([11, 0, 1, 2, 3, 8, 10]), "0-3,8,10-11")
        self.assertEqual(host_state.cpu_list(""), [])
        for bad in ("3-1", "a", "1,1"):
            with self.assertRaises(host_state.HostStateError):
                host_state.cpu_list(bad)
        report = self.record()
        sysfs, proc, tool, _ = host(Path(self.temp.name) / "second")
        stated = host_state.collect(sysfs, proc, tool, phy_cpus="12-15", now=NOW, affinity=[0])
        self.assertEqual(stated["settings"]["phy_cpu_set"], {"cpus": "12-15", "origin": "stated by the caller"})
        self.assertNotEqual(stated["state_sha256"], report["state_sha256"])

    def test_this_host_is_read_without_a_change_and_gives_a_record(self):
        report = host_state.collect(now=NOW)
        self.assertEqual(report["state_sha256"], host_state.state_hash(report))
        self.assertIn(report["quiet_host"]["quiet"], (True, False))
        self.assertTrue(json.dumps(report, sort_keys=True).isascii())


if __name__ == "__main__":
    unittest.main()
