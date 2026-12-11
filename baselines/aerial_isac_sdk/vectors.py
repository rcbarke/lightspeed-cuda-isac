#!/usr/bin/env python3
"""The unit vectors of the SDK side of implementation index I-08, on fixtures, with no GPU.

    isac-sdk/bin/python baselines/aerial_isac_sdk/vectors.py --request FILE --work DIR --output FILE

This file runs in the environment isac-sdk and never imports the package of this project. A
unit module of the twin suite, tests/unit/test_srs_baseline_sdk.py, writes the request in isac,
launches this file and reads what it wrote. The request holds the SRS resource of each cell as
the cell profiles declare it, and files of sequences to compare; nothing of a cell is written
here.

  sequence      the pilot that the SDK builds for the resource of a cell against a sequence of
                another implementation, pilot for pilot: the generator of the pinned OCUDU where
                its fixture is on disk, and the source module of this project
  round_trip    a known channel of magnitude at most 1 on the comb of a cell, written by
                to_trace.py and read back by the SDK's own reader, within the rounding of half
                precision
  closed_form   the SDK's own closed-form source, `aerial-isac generate-trace`, through
                `aerial-isac detect-measured`: an observation at the set range and velocity
                within the resolution cell that the SDK reports
  members       a trace of three members with a gap between them: the SDK decides on each
                member once, skips the one whose records are not on one grid, and refuses the
                interval of its own walkthrough, which no member holds. The results documents
                are handed back, and the unit module maps them in isac
  refusals      an export whose grid has one changed byte, and a resource that the SDK would
                despread on other subcarriers than the export declares

Every command of the SDK runs with --device cpu.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_trace  # noqa: E402

SPEED_OF_LIGHT_M_S = 299792458.0
SEQUENCE_TOLERANCE = 1e-6


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def command_of(*words):
    """A command of the SDK: the console script of this environment, as a deployment calls it."""
    return [str(Path(sys.executable).parent / "aerial-isac"), *[str(word) for word in words]]


def run(words, log):
    done = subprocess.run(words, capture_output=True, text=True, check=False, timeout=1800)
    Path(log).write_text(" ".join(words) + "\n" + done.stdout + done.stderr, encoding="utf-8", errors="backslashreplace")
    lines = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    return done.returncode, lines[-1] if lines else ""


def write_export(directory, resource, grid, times_ns, toa_s, members, occasions, scale=1.0, case="b"):
    """An srs-baseline-export/v1 directory from arrays: the fixture form of what the job writes in isac."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    grid = np.ascontiguousarray(grid, dtype="<c8")
    (directory / to_trace.GRID_FILE).write_bytes(grid.tobytes())
    lines = []
    for index in range(grid.shape[0]):
        lines.append(json.dumps({
            "record": index, "member": index // occasions, "index": index % occasions, "time_ns": int(times_ns[index]),
            "sfn": (index % occasions) // 2 % 1024, "slot": resource["srs"]["slot_offset"], "toa_s": float(toa_s[index]),
            "measured": {"wideband_snr_db": 30.0, "signal_energy": 1.0, "noise_energy": 1e-3},
            "o1_sha256": sha256(grid[index].tobytes()), "from": {"part": "fixture", "sequence": index}}, sort_keys=True))
    (directory / to_trace.OCCASIONS_FILE).write_text("\n".join(lines) + "\n", encoding="ascii")
    export = dict(resource, schema=to_trace.EXPORT_SCHEMA, set="fixture", group="validation", case=case, label=1,
                  ue={"imsi": "001010000000001", "rnti": 0x4601},
                  interval={"occasions": occasions}, scale={"value": scale, "rule": "fixture"},
                  time_of_arrival={"source": "fixture"}, round_trip_records=grid.shape[0],
                  members=[{"member": member, "episode_id": f"fixture-{member}", "case": case, "label": 1}
                           for member in range(members)],
                  grid={"file": to_trace.GRID_FILE, "bytes": grid.nbytes, "sha256": sha256(grid.tobytes()),
                        "shape": list(grid.shape), "dtype": "<c8"},
                  occasions={"file": to_trace.OCCASIONS_FILE, "bytes": (directory / to_trace.OCCASIONS_FILE).stat().st_size,
                             "sha256": to_trace.sha256_file(directory / to_trace.OCCASIONS_FILE), "lines": len(lines)})
    (directory / to_trace.EXPORT_FILE).write_text(json.dumps(export, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return export


def pilot(resource):
    from aerial_isac.pipeline import e3_trace
    from aerial_isac.sensing.srs_pilot import build_srs_sequence

    srs = resource["srs"]
    return build_srs_sequence(config_idx=srs["c_srs"], sequence_id=srs["sequence_id"], comb_size=srs["comb_size"],
                              comb_offset=srs["comb_offset"], cyclic_shift=srs["cyclic_shift"], band_start_sc=0,
                              grid_sc=e3_trace.GRID_SC)


def grid_of(resource, h):
    """A channel on the comb, [record, rx, pilot], as the grid of the SRS symbol with the SDK's pilot on it."""
    x, tones = pilot(resource)
    grid = np.zeros((h.shape[0], h.shape[1], resource["carrier"]["subcarriers"]), dtype=np.complex128)
    grid[:, :, tones] = h * x.astype(np.complex128)[None, None, :]
    return grid


def vector_sequence(request):
    made = []
    for item in request["sequences"]:
        x, _ = pilot(item["resource"])
        data = Path(item["file"]).read_bytes()
        other = np.frombuffer(data, dtype=item["dtype"])
        made.append({"cell": item["resource"]["cell"], "against": item["against"], "file_sha256": sha256(data),
                     "pilots": int(x.size), "pilots_of_the_file": int(other.size),
                     "largest_difference": float(np.max(np.abs(x.astype(np.complex128) - other.astype(np.complex128))))
                     if other.size == x.size else None, "tolerance": SEQUENCE_TOLERANCE})
    return made


def vector_round_trip(request, work):
    from aerial_isac.pipeline import e3_trace

    made = []
    for number, resource in enumerate(request["resources"]):
        generator = np.random.default_rng(20261211 + number)
        records, ports, pilots = 6, resource["antennas"], resource["srs"]["pilots"]
        h = generator.uniform(0.05, 1.0, (records, ports, pilots)) * np.exp(2j * np.pi * generator.random((records, ports, pilots)))
        directory = Path(work) / f"round-trip-{resource['cell']}"
        times = 1_000_000_000 + 5_000_000 * np.arange(records)
        write_export(directory / "export", resource, grid_of(resource, h), times, np.zeros(records), 2, 3)
        report = to_trace.write(directory / "export", directory / "trace")
        with e3_trace.SrsTrace(directory / "trace" / to_trace.TRACE_FILE) as trace:
            read, _ = trace.read_csi(trace.ues()[0])
        error = np.abs(read.transpose(1, 0, 2).astype(np.complex128) - h)
        made.append({"cell": resource["cell"], "records": records, "pilots": pilots,
                     "largest_magnitude": float(np.abs(h).max()), "largest_error": float(error.max()),
                     "rounding": to_trace.HALF_PRECISION, "bytes_per_record": report["trace"]["bytes_per_record"],
                     "report": report["round_trip"]})
    return made


def vector_closed_form(request, work):
    setting, directory = request["closed_form"], Path(work) / "closed-form"
    directory.mkdir(parents=True)
    trace = directory / "sim.trace"
    status, last = run(command_of("generate-trace", "-o", trace, "--num-slots", setting["slots"], "--target-range",
                                  setting["range_m"], "--target-velocity", setting["velocity_mps"], "--slot-rate-hz",
                                  setting["slot_rate_hz"], "--carrier-hz", setting["carrier_hz"], "--n-sym-buf", 1),
                       directory / "generate.log")
    if status != 0:
        return {"ran": False, "reason": f"aerial-isac generate-trace ended with status {status}: {last}"}
    (directory / "ue_map.csv").write_text("rnti,imsi,t_start,t_end\n4601,001010000000001,0.000000,\n", encoding="ascii")
    status, last = run(command_of("detect-measured", "--capture", trace, "--carrier-hz", setting["carrier_hz"],
                                  "--scs-hz", setting["scs_hz"], "--cpi-slots", setting["slots"], "--no-plot",
                                  "--device", "cpu", "-c", Path(request["sdk_root"]) / request["detection_file"], "-o",
                                  directory / "out"), directory / "detect.log")
    if status != 0:
        return {"ran": False, "reason": f"aerial-isac detect-measured ended with status {status}: {last}"}
    results = json.loads((directory / "out" / "observations.json").read_text())
    link = results["links"][0]
    found = [item for snapshot in link["snapshots"] for item in snapshot["observations"]]
    nearest = min(found, key=lambda item: abs(item["range_m"] - setting["range_m"]) / link["range_resolution_m"]
                  + abs(item["velocity_mps"] - setting["velocity_mps"]) / link["velocity_resolution_mps"]) if found else None
    return {"ran": True, "set": {"range_m": setting["range_m"], "velocity_mps": setting["velocity_mps"]},
            "observations": len(found), "nearest": nearest, "range_resolution_m": link["range_resolution_m"],
            "velocity_resolution_mps": link["velocity_resolution_mps"], "schema": results["schema"],
            "device": link["source"]["device"]}


def channel(times_s, ports, pilots, spacing_hz, paths, noise, generator):
    """A closed-form channel on the comb: paths of (amplitude, path time in s, Doppler in Hz), and noise."""
    tones = spacing_hz * np.arange(pilots)
    h = np.zeros((len(times_s), ports, pilots), dtype=np.complex128)
    for amplitude, delay_s, shift_hz in paths:
        steer = np.exp(2j * np.pi * generator.random(ports))
        h += amplitude * steer[None, :, None] * np.exp(-2j * np.pi * tones[None, None, :] * delay_s) \
            * np.exp(2j * np.pi * shift_hz * times_s[:, None, None])
    return h + noise * (generator.standard_normal(h.shape) + 1j * generator.standard_normal(h.shape)) / np.sqrt(2.0)


def vector_members(request, work):
    """Three members on the clock of the job: a mover, a mover on a broken grid of times, and no mover."""
    setting, resource = request["members"], request["members"]["resource"]
    occasions, period_ns = setting["occasions"], setting["occasion_period_ns"]
    member_ns = setting["member_period_ns"]
    generator = np.random.default_rng(20261212)
    spacing = resource["srs"]["comb_size"] * resource["carrier"]["scs_hz"]
    within = period_ns * np.arange(occasions)
    times, parts = [], []
    static = (1.0, setting["static_ns"] * 1e-9, 0.0)
    mover = (setting["mover_amplitude"], setting["mover_ns"] * 1e-9, setting["mover_hz"])
    for member, paths in enumerate(([static, mover], [static, mover], [static])):
        ticks = setting["first_ns"] + member * member_ns + within
        if member == 1:
            ticks = ticks.copy()
            ticks[occasions // 2:] += period_ns // 2  # a record that came half a period late: no uniform interval
        times.append(ticks)
        parts.append(channel((ticks - ticks[0]) * 1e-9, resource["antennas"], resource["srs"]["pilots"], spacing, paths,
                             setting["noise"], generator))
    times, h = np.concatenate(times), np.concatenate(parts)
    made = {"set": {"static_ns": setting["static_ns"], "mover_ns": setting["mover_ns"], "mover_hz": setting["mover_hz"]},
            "occasions": occasions, "runs": {}}
    detection = Path(request["sdk_root"]) / request["detection_file"]
    for name, toa_s in (("toa_zero", 0.0), ("toa_static", setting["static_ns"] * 1e-9)):
        directory = Path(work) / f"members-{name}"
        export = write_export(directory / "export", resource, grid_of(resource, h), times,
                              np.full(len(times), toa_s), 3, occasions)
        to_trace.write(directory / "export", directory / "trace")
        common = ["--capture", directory / "trace" / to_trace.TRACE_FILE, "--carrier-hz", resource["carrier"]["carrier_hz"],
                  "--scs-hz", resource["carrier"]["scs_hz"], "--no-plot", "--device", "cpu", "-c", detection]
        status, last = run(command_of("detect-measured", *common, "--cpi-slots", occasions, "--snapshot-interval-s",
                                      member_ns * 1e-9, "--pfa", setting["pfa"], "-o", directory / "out"),
                           directory / "detect.log")
        entry = {"status": status, "last_line": last, "toa_ns": 1e9 * toa_s, "members": export["members"],
                 "results": json.loads((directory / "out" / "observations.json").read_text()) if status == 0 else None}
        if name == "toa_zero":
            status, last = run(command_of("detect-measured", *common, *setting["as_shipped"], "-o", directory / "shipped"),
                               directory / "shipped.log")
            entry["as_shipped"] = {"status": status, "last_line": last,
                                   "wrote_results": (directory / "shipped" / "observations.json").is_file()}
        made["runs"][name] = entry
    return made


def vector_refusals(request, work):
    resource = request["resources"][0]
    generator = np.random.default_rng(7)
    h = np.exp(2j * np.pi * generator.random((2, resource["antennas"], resource["srs"]["pilots"])))
    times = 1_000_000_000 + 5_000_000 * np.arange(2)
    made = {}
    directory = Path(work) / "refused-byte"
    write_export(directory / "export", resource, grid_of(resource, h), times, np.zeros(2), 1, 2)
    path = directory / "export" / to_trace.GRID_FILE
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))
    for name, action in (("changed_byte", lambda: to_trace.write(directory / "export", directory / "trace")),
                         ("other_subcarriers", None)):
        if action is None:
            moved = json.loads(json.dumps(resource))
            moved["srs"]["first_subcarrier"] = 12
            other = Path(work) / "refused-band"
            write_export(other / "export", moved, grid_of(resource, h), times, np.zeros(2), 1, 2)
            action = lambda: to_trace.write(other / "export", other / "trace")  # noqa: E731
        try:
            action()
            made[name] = None
        except to_trace.TraceError as error:
            made[name] = str(error)
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="a directory for the fixtures of the vectors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="ascii"))
    import importlib.metadata

    import aerial_isac.sensing
    made = {"schema": "srs-baseline-vectors/v1",
            "software": {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__,
                         "python": sys.version.split()[0], "module": str(Path(aerial_isac.sensing.__file__).resolve()),
                         "imports_this_project": "ocudu_cuda_isac" in sys.modules},
            "sequence": vector_sequence(request), "round_trip": vector_round_trip(request, args.work),
            "closed_form": vector_closed_form(request, args.work), "members": vector_members(request, args.work),
            "refusals": vector_refusals(request, args.work)}
    args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"vectors: wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
