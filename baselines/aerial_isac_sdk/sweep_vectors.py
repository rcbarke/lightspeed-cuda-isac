#!/usr/bin/env python3
"""The unit vectors of the SDK side of implementation index I-08.5, on fixtures, with no GPU.

    isac-sdk/bin/python baselines/aerial_isac_sdk/sweep_vectors.py --request FILE --work DIR --output FILE

This file runs in the environment isac-sdk and never imports the package of this project. A
unit module of the twin suite, tests/unit/test_srs_sweep_sdk.py, writes the request in isac,
launches this file and reads what it wrote. It answers, with the pinned SDK itself, what the
card of the half step asks to be resolved at the pin before its study is declared: how the
SDK's own command places intervals of 4, 8, 16 and 32 records on the clock of the trace of
I-08, on which a member is 32 records followed by a gap, what it skips, whether it accepts its
shipped configuration on a map of that many slots, and what its results document names.

  members   a trace of three members on that clock for each cell: a mover, a mover whose
            records come half a period late from the middle of its first half on, and no mover.
            For each interval the SDK's command is run as the job runs it, with --cpi-slots at
            the interval and --snapshot-interval-s at its duration: its status and its last
            line, and where it decided its results document, are handed back, and the unit
            module maps them in isac
  config    the effective configuration that the SDK prints for the shipped detection file

Every command of the SDK runs with --device cpu.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_trace  # noqa: E402
import vectors  # noqa: E402


def vector_members(request, work, resource):
    """Three members on the clock of the job at one cell, and the SDK's command at every interval of the request."""
    setting = request["members"]
    occasions, period_ns, member_ns = setting["occasions"], setting["occasion_period_ns"], setting["member_period_ns"]
    generator = np.random.default_rng(20261211)
    spacing = resource["srs"]["comb_size"] * resource["carrier"]["scs_hz"]
    within = period_ns * np.arange(occasions)
    static = (1.0, setting["static_ns"] * 1e-9, 0.0)
    mover = (setting["mover_amplitude"], setting["mover_ns"] * 1e-9, setting["mover_hz"])
    times, parts = [], []
    for member, paths in enumerate(([static, mover], [static, mover], [static])):
        ticks = setting["first_ns"] + member * member_ns + within
        if member == 1:
            ticks = ticks.copy()
            ticks[setting["late_from"]:] += period_ns // 2  # no uniform window where these records begin
        times.append(ticks)
        parts.append(vectors.channel((ticks - ticks[0]) * 1e-9, resource["antennas"], resource["srs"]["pilots"], spacing,
                                     paths, setting["noise"], generator))
    times, h = np.concatenate(times), np.concatenate(parts)
    directory = Path(work) / f"members-{resource['cell']}"
    export = vectors.write_export(directory / "export", resource, vectors.grid_of(resource, h), times,
                                  np.zeros(len(times)), 3, occasions)
    to_trace.write(directory / "export", directory / "trace")
    common = ["--capture", directory / "trace" / to_trace.TRACE_FILE, "--carrier-hz", resource["carrier"]["carrier_hz"],
              "--scs-hz", resource["carrier"]["scs_hz"], "--no-plot", "-c",
              Path(request["sdk_root"]) / request["detection_file"]]
    made = {"cell": resource["cell"], "members": export["members"], "occasions": occasions, "runs": {}}
    for count in setting["intervals"]:
        interval_s = member_ns * 1e-9 if count == occasions else count * period_ns * 1e-9
        out = directory / f"out-{count}"
        status, last = vectors.run(vectors.command_of("detect-measured", *common, "--device", "cpu", "--cpi-slots", count,
                                                      "--snapshot-interval-s", repr(interval_s), "--pfa", setting["pfa"],
                                                      "-o", out), directory / f"detect-{count}.log")
        made["runs"][str(count)] = {
            "status": status, "last_line": last, "snapshot_interval_s": interval_s,
            "said": (directory / f"detect-{count}.log").read_text(encoding="utf-8", errors="replace")[-1500:],
            "results": json.loads((out / "observations.json").read_text()) if status == 0 else None}
    status, last = vectors.run(vectors.command_of("detect-measured", *common, "--cpi-slots", setting["intervals"][0],
                                                  "--print-config"), directory / "config.log")
    text = (directory / "config.log").read_text(encoding="utf-8", errors="replace")
    made["configuration"] = json.loads(text[text.index("{"):]) if status == 0 else None
    made["configuration_status"] = status
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="a directory for the fixtures of the vectors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="ascii"))
    import aerial_isac.sensing

    made = {"schema": "srs-sweep-vectors/v1",
            "software": {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__,
                         "python": sys.version.split()[0], "module": str(Path(aerial_isac.sensing.__file__).resolve()),
                         "imports_this_project": "ocudu_cuda_isac" in sys.modules},
            "members": [vector_members(request, args.work, resource) for resource in request["resources"]]}
    args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"sweep_vectors: wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
