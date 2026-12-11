#!/usr/bin/env python3
"""Hand the SRS occasions of an export to the SDK's own trace writer (implementation index I-08).

    isac-sdk/bin/python baselines/aerial_isac_sdk/to_trace.py --export DIR --output-dir DIR [--members N]

This file runs in the environment isac-sdk and nowhere else. It imports the pinned NVIDIA Aerial
ISAC SDK and numpy, and it never imports the package of this project: the two environments
exchange files. What it reads is an srs-baseline-export/v1 directory that the job of the step
wrote in isac:

  export.json       the carrier, the SRS resource, the clock of the trace, the scale, the members
  o1.c64            the stored grid of the SRS symbol of every record, [record, rx, subcarrier],
                    complex64, little-endian
  occasions.jsonl   one line per record: its member, its occasion, its time on the clock of the
                    trace, the time of arrival of the receiver and the digest of its grid

What it writes is what `aerial-isac detect-measured` reads, and nothing is computed on the way:

  srs_iq.trace      one SRS record per occasion, written by aerial_isac.pipeline.e3_trace.TraceWriter:
                    the grid at subcarrier 0 of the 3,276 subcarriers of the format, in a buffer
                    of the one SRS symbol, times the one scale of the export; the SRS resource
                    in the UE structure; the time of the record as both of its times; and the
                    time of arrival that the export holds for it
  ue_map.csv        the one UE of the trace with an IMSI, written by the SDK's UeMap: the SDK
                    names a link by its IMSI and decides on no UE without one
  trace.json        srs-baseline-trace/v1: the hashes, the pilot of the SDK against the comb of
                    the export, and the round trip of some records through the SDK's own reader

No sensing is done here. The pilot of the SDK is built once, to refuse a resource that it would
despread on other subcarriers than the export declares, and the round trip reads records back
with SrsTrace.read_csi, the function that the detection reads them with.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np

EXPORT_SCHEMA = "srs-baseline-export/v1"
TRACE_SCHEMA = "srs-baseline-trace/v1"
TRACE_FILE, REPORT_FILE = "srs_iq.trace", "trace.json"
GRID_FILE, OCCASIONS_FILE, EXPORT_FILE = "o1.c64", "occasions.jsonl", "export.json"
HALF_PRECISION = 4.9e-4
# Below its smallest normal number, 2 ** -14, the step of half precision is absolute: 2 ** -24.
SUBNORMAL_STEP = 2.0 ** -24


class TraceError(ValueError):
    """An export is refused, or the trace written from it does not read back as it was written."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_export(directory):
    """The export of a directory, with its lines: (export, occasions). Its files are held against their hashes."""
    directory = Path(directory)
    export = json.loads((directory / EXPORT_FILE).read_text(encoding="ascii"))
    if export.get("schema") != EXPORT_SCHEMA:
        raise TraceError(f"{directory / EXPORT_FILE} is no {EXPORT_SCHEMA} record")
    for key, name in (("grid", GRID_FILE), ("occasions", OCCASIONS_FILE)):
        entry = export[key]
        if entry["file"] != name or (directory / name).stat().st_size != entry["bytes"] \
                or sha256_file(directory / name) != entry["sha256"]:
            raise TraceError(f"{directory / name} does not have the size or the hash that the export binds")
    lines = [json.loads(text) for text in (directory / OCCASIONS_FILE).read_text(encoding="ascii").splitlines() if text]
    records, ports, subcarriers = export["grid"]["shape"]
    if len(lines) != records or any(line["record"] != index for index, line in enumerate(lines)) \
            or export["grid"]["bytes"] != 8 * records * ports * subcarriers:
        raise TraceError(f"{directory}: the export does not hold one line and one grid for each record")
    occasions = export["interval"]["occasions"]
    if records != occasions * len(export["members"]) or any(
            line["member"] != index // occasions or line["index"] != index % occasions for index, line in enumerate(lines)):
        raise TraceError(f"{directory}: the records are not the occasions of the members, member by member")
    return export, lines


def pilot_of(export):
    """The pilot that the SDK builds for the resource of an export: (x, subcarriers). Refused where it lies elsewhere."""
    from aerial_isac.pipeline import e3_trace
    from aerial_isac.sensing.srs_pilot import build_srs_sequence

    srs = export["srs"]
    if srs["b_srs"] != 0 or srs["group_or_sequence_hopping"] != "neither" or srs["frequency_shift"] != 0 \
            or srs["ports"] != 1 or srs["symbols"] != 1:
        raise TraceError("the SDK despreads the full band of one port on one symbol without hopping, from the first "
                         "block of the grid: this resource is another")
    x, tones = build_srs_sequence(config_idx=srs["c_srs"], sequence_id=srs["sequence_id"], comb_size=srs["comb_size"],
                                  comb_offset=srs["comb_offset"], cyclic_shift=srs["cyclic_shift"], band_start_sc=0,
                                  grid_sc=e3_trace.GRID_SC)
    wanted = srs["first_subcarrier"] + srs["comb_size"] * np.arange(srs["pilots"])
    if tones.shape != wanted.shape or not np.array_equal(tones, wanted):
        raise TraceError(f"the SDK places {tones.size} pilots from subcarrier {int(tones[0])}, and the export declares "
                         f"{srs['pilots']} from subcarrier {srs['first_subcarrier']} on a comb of {srs['comb_size']}")
    if export["carrier"]["subcarriers"] > e3_trace.GRID_SC:
        raise TraceError(f"the carrier holds {export['carrier']['subcarriers']} subcarriers, more than the "
                         f"{e3_trace.GRID_SC} of the trace format")
    return x, tones


def write(export_dir, output_dir, members=None):
    """Write the trace of an export, or of its first members, and read some of it back. Returns the trace record."""
    from aerial_isac.pipeline import e3_trace

    export_dir, output_dir = Path(export_dir), Path(output_dir)
    export, lines = read_export(export_dir)
    x, tones = pilot_of(export)
    occasions = export["interval"]["occasions"]
    total = len(export["members"]) if members is None else int(members)
    if not 1 <= total <= len(export["members"]):
        raise TraceError(f"the export holds {len(export['members'])} members, and {members} were asked for")
    records, (_, ports, subcarriers) = total * occasions, export["grid"]["shape"]
    carrier, srs, scale = export["carrier"], export["srs"], float(export["scale"]["value"])
    if not np.isfinite(scale) or not scale > 0:
        raise TraceError("the scale of the export is no positive number")
    output_dir.mkdir(parents=True)
    grid = np.memmap(export_dir / GRID_FILE, dtype="<c8", mode="r", shape=(len(lines), ports, subcarriers))
    ue = dict(rnti=export["ue"]["rnti"], n_ant_ports=1, n_syms=1, n_repetitions=1, comb_size=srs["comb_size"],
              comb_offset=srs["comb_offset"], start_sym=srs["start_symbol"], cyclic_shift=srs["cyclic_shift"],
              frequency_position=0, frequency_shift=0, frequency_hopping=0, resource_type=2, t_srs=srs["period_slots"],
              t_offset=srs["slot_offset"], n_valid_prg=srs["sounding_blocks"], prg_size=1,
              n_prb_grps=srs["sounding_blocks"], sequence_id=srs["sequence_id"], config_idx=srs["c_srs"],
              bandwidth_idx=0, group_seq_hopping=0)
    square, peak, count = 0.0, 0.0, 0
    with e3_trace.TraceWriter(str(output_dir / TRACE_FILE)) as writer:
        for index in range(records):
            line = lines[index]
            buffer = np.zeros((ports, 1, e3_trace.GRID_SC), dtype=np.complex64)
            buffer[:, 0, :subcarriers] = np.asarray(grid[index], dtype=np.complex128) * scale
            on_comb = np.abs(buffer[:, 0, tones])
            square, peak, count = square + float(np.sum(on_comb.astype(np.float64) ** 2)), max(peak, float(on_comb.max())), \
                count + on_comb.size
            measured = line["measured"]
            slot = e3_trace.SrsSlot(timestamp_ns=line["time_ns"], timestamp_tai_ns=line["time_ns"], sfn=line["sfn"],
                                    slot=line["slot"], n_rx_ant_srs=ports, srs_cell_start_sym=srs["start_symbol"],
                                    srs_cell_n_srs_sym=1, n_prb_ul_bwp=carrier["grid_size_rb"])
            writer.write_srs(slot, [e3_trace.SrsUe(toa_us=1e6 * line["toa_s"], wideband_snr=measured["wideband_snr_db"],
                                                   signal_energy=measured["signal_energy"] * scale * scale,
                                                   noise_energy=measured["noise_energy"] * scale * scale, **ue)],
                             e3_trace.pack_srs_iq(buffer))
    if peak >= float(np.finfo(np.float16).max):
        raise TraceError(f"a sample of magnitude {peak:.4g} does not fit half precision at the scale of the export")
    first_ns = lines[0]["time_ns"]
    e3_trace.UeMap([e3_trace.Attach(rnti=export["ue"]["rnti"], imsi=export["ue"]["imsi"],
                                    t_start_ns=first_ns - first_ns % 1_000_000_000, t_end_ns=None)]).write(
                                        output_dir / e3_trace.UE_MAP_NAME)
    # The round trip: the SDK's own reader, on the first and the last record and some between them.
    wanted = max(1, min(records, int(export["round_trip_records"])))
    chosen = sorted({int(value) for value in np.linspace(0, records - 1, wanted)})
    worst, compared = 0.0, 0
    with e3_trace.SrsTrace(output_dir / TRACE_FILE) as trace:
        streams = trace.ues()
        if trace.n_records != records or trace.n_symbols != 1 or trace.n_rx_ant != ports or len(streams) != 1 \
                or streams[0].imsi != export["ue"]["imsi"] or streams[0].n_records != records:
            raise TraceError("the SDK does not read the trace back as one UE with one record for each occasion")
        if not np.array_equal(trace.timestamp_ns, np.array([line["time_ns"] for line in lines[:records]], dtype=np.int64)):
            raise TraceError("the SDK reads other times of the records than the export holds")
        toa = np.asarray(streams[0].measurements.toa_us, dtype=np.float64)
        for index in chosen:
            read, _ = trace.read_csi(streams[0], start=index, stop=index + 1)
            sent = (np.asarray(grid[index], dtype=np.complex128)[:, tones] * scale) * np.conj(x.astype(np.complex128))
            error = np.abs(read[:, 0, :].astype(np.complex128) - sent)
            bound = HALF_PRECISION * np.abs(sent) + SUBNORMAL_STEP
            worst = max(worst, float(np.max(error / bound)))
            compared += 1
    if not worst <= 1.0:
        raise TraceError(f"a record read back by the SDK differs from the export by {worst:.3f} times the rounding of "
                         "half precision")
    trace_path = output_dir / TRACE_FILE
    report = {
        "schema": TRACE_SCHEMA, "export": {"path": str(export_dir), "sha256": sha256_file(export_dir / EXPORT_FILE)},
        "cell": export["cell"], "case": export["case"], "members": total, "of_members": len(export["members"]),
        "records": records, "occasions": occasions,
        "trace": {"file": TRACE_FILE, "bytes": trace_path.stat().st_size, "sha256": sha256_file(trace_path),
                  "format_version": f"{e3_trace.VERSION:#08x}", "grid_subcarriers": e3_trace.GRID_SC, "symbols": 1,
                  "bytes_per_record": trace_path.stat().st_size // records},
        "ue_map": {"file": e3_trace.UE_MAP_NAME, "sha256": sha256_file(output_dir / e3_trace.UE_MAP_NAME),
                   "imsi": export["ue"]["imsi"], "rnti": export["ue"]["rnti"]},
        "scale": scale, "rms_on_the_comb": (square / count) ** 0.5, "largest_magnitude": peak,
        "pilot": {"builder": "aerial_isac.sensing.srs_pilot.build_srs_sequence", "pilots": int(tones.size),
                  "first_subcarrier": int(tones[0]), "last_subcarrier": int(tones[-1]), "equals_the_comb_of_the_export": True},
        "round_trip": {"reader": "aerial_isac.pipeline.e3_trace.SrsTrace.read_csi", "records": compared,
                       "largest_error_over_the_rounding_of_half_precision": worst, "rounding": HALF_PRECISION},
        "time_of_arrival_us": {"source": export["time_of_arrival"]["source"], "min": float(toa.min()),
                               "median": float(np.median(toa)), "max": float(toa.max()),
                               "as_read_back_by_the_sdk": True},
        "clock": {"first_ns": first_ns, "last_ns": lines[records - 1]["time_ns"]},
        "software": {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__,
                     "python": platform.python_version(), "writer": "aerial_isac.pipeline.e3_trace.TraceWriter",
                     "module": str(Path(e3_trace.__file__).resolve())}}
    (output_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export", type=Path, required=True, help="the directory of an srs-baseline-export/v1 record")
    parser.add_argument("--output-dir", type=Path, required=True, help="a new directory for the trace")
    parser.add_argument("--members", type=int, help="write the first members of the export alone")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"to_trace: {args.output_dir} already exists. A trace is never overwritten.\n")
    try:
        report = write(args.export, args.output_dir, args.members)
    except (TraceError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"to_trace: {type(error).__name__}: {error}\n")
    print(f"to_trace: {report['records']} records of {report['members']} members, {report['trace']['bytes']} bytes, "
          f"round trip of {report['round_trip']['records']} records within "
          f"{report['round_trip']['largest_error_over_the_rounding_of_half_precision']:.3f} of the rounding of half "
          "precision")
    return 0


if __name__ == "__main__":
    sys.exit(main())
