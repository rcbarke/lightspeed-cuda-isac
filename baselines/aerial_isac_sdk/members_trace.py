#!/usr/bin/env python3
"""Hand the SRS occasions of an export to the SDK's own trace writer, each member as a UE of its own (index I-19).

    isac-sdk/bin/python baselines/aerial_isac_sdk/members_trace.py --export DIR --request FILE --output-dir DIR \\
        [--members N]

This file runs in the environment isac-sdk and nowhere else. It imports the pinned NVIDIA Aerial
ISAC SDK, NumPy and to_trace.py of this directory, which it does not edit, and it never imports
the package of this project: the two environments exchange files. It is the trace writer of the
review addendum of the workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md, I-19), for the
learned clutter suppressor of the pin, NeuralMTI.

What differs from to_trace.py, and why. The stage of the pin keeps the last eight intervals of
a link, whatever time lies between them, and the measured application names a link by the IMSI
of its UE. A trace of to_trace.py holds every member under one UE, so a member would read the
intervals of the member before it. Here a member is a UE of its own: its own RNTI and its own
IMSI in ue_map.csv, on records that no other member shares, so that the first interval of a
member has no predecessor. Read at the pin on 2026-12-17: e3_trace.SrsTrace.ues groups the
records of a trace by IMSI, run_measured_detection.UeJob.link_id is "<IMSI>->RU", and
measured_cpi.comb_occupants counts another UE only where it shares a record.

What it reads is an srs-baseline-export/v1 directory that the job of the step wrote in isac
with the export of I-08, in which the interval of the export is the whole member, and a request:

  condition         as_estimated: the estimates as the receiver formed them, written with the
                    arithmetic of to_trace.py, bit for bit. rx_drift: the same estimates under
                    the model of a receive chain that the pin ships and trained its checkpoint
                    with, applied by the function of the pin, impair_csi, with the values of the
                    file of the pin, to the occasions of each interval apart, as the simulated
                    application of the pin applies it. The adapter calls that function and
                    forms no impairment of its own
  cadence           the occasions of an interval and the occasions between two of them. A member
                    of fewer occasions than its intervals need is refused with the two numbers
  ue                the first IMSI and the first RNTI: member n has both plus n
  impairments       under rx_drift: the file of the pin with its hash, the values that the study
                    expects in it, and the seed from which the seed of each member and interval
                    is derived

What it writes: srs_iq.trace and ue_map.csv, by the SDK's own writers, and trace.json, the
record srs-suppressor-trace/v1. No sensing is done here.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_trace  # noqa: E402

REQUEST_SCHEMA = "srs-suppressor-trace-request/v1"
TRACE_SCHEMA = "srs-suppressor-trace/v1"
CONDITIONS = ("rx_drift", "as_estimated")
IMPAIRMENT_KEYS = ("ta_jitter_ns", "phase_random_walk_deg", "cfo_hz")
FUNCTION = "aerial_isac.pipeline.impairments.impair_csi"
TRACE_FILE, REPORT_FILE = to_trace.TRACE_FILE, to_trace.REPORT_FILE
TraceError = to_trace.TraceError


def sha256_file(path):
    return to_trace.sha256_file(path)


def identity_of(ue, member):
    """The UE of one member: (RNTI, IMSI). The first member has the declared pair, and member n has both plus n."""
    return int(ue["rnti_base"]) + member, f"{int(ue['imsi_base']) + member:015d}"


def intervals_of(occasions, interval, step):
    """How many intervals a member of some occasions holds at a cadence: one every step occasions, each of interval."""
    return 0 if occasions < interval else (occasions - interval) // step + 1


def needed_occasions(intervals, interval, step):
    return step * (intervals - 1) + interval


def seed_of(seed, episode_id, case, interval):
    """The seed of one interval of one member, derived from the seed that the study declares."""
    text = f"{int(seed)}:{episode_id}:{case}:{int(interval)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def check_request(request, export):
    """Refuse a request that names no condition, no cadence that the members hold, or two members on one link."""
    if not isinstance(request, dict) or request.get("schema") != REQUEST_SCHEMA:
        raise TraceError(f"the request is no {REQUEST_SCHEMA} object")
    if request.get("condition") not in CONDITIONS:
        raise TraceError(f"a trace says under which condition it was written: {' or '.join(CONDITIONS)}; the request "
                         f"names {request.get('condition')!r}")
    cadence = request.get("cadence") or {}
    interval, step, wanted = (cadence.get(key) for key in ("interval_occasions", "step_occasions", "intervals"))
    if any(type(value) is not int or value < 1 for value in (interval, step, wanted)) or step < interval:
        raise TraceError("the cadence names the occasions of an interval, the occasions between the starts of two, at "
                         "least an interval, and the intervals of a member")
    occasions = export["interval"]["occasions"]
    if intervals_of(occasions, interval, step) < wanted:
        raise TraceError(f"{wanted} intervals of {interval} occasions, one every {step} occasions, need "
                         f"{needed_occasions(wanted, interval, step)} occasions, and a member of this export holds "
                         f"{occasions}")
    ue = request.get("ue") or {}
    try:
        identities = [identity_of(ue, member) for member in range(len(export["members"]))]
    except (KeyError, TypeError, ValueError):
        raise TraceError("the request names the first IMSI and the first RNTI of the members") from None
    explicit = request.get("identities")
    if explicit is not None:
        identities = [(int(item["rnti"]), str(item["imsi"])) for item in explicit]
        if len(identities) != len(export["members"]):
            raise TraceError("the request names one identity for each member of the export")
    if len({imsi for _, imsi in identities}) != len(identities) or len({rnti for rnti, _ in identities}) != len(identities):
        first = next(index for index, pair in enumerate(identities)
                     if pair[1] in [other[1] for other in identities[:index]]
                     or pair[0] in [other[0] for other in identities[:index]])
        raise TraceError(f"two members share a link: the member {first} has the IMSI {identities[first][1]} or the RNTI "
                         f"{identities[first][0]} of a member before it. The stage of the pin keeps the last intervals "
                         "of a link whatever time lies between them, so a link holds one member")
    if any(not 0 < rnti <= 0xFFFF or len(imsi) != 15 or not imsi.isdigit() for rnti, imsi in identities):
        raise TraceError("an RNTI is a number of 16 bits above zero and an IMSI has 15 digits")
    return interval, step, wanted, identities


def impairments_of(request, export_period_ns, step):
    """The impairments of the file of the pin as its own configuration, held to what the study expects of the file."""
    from aerial_isac.pipeline.impairments import ImpairmentConfig

    declared = request.get("impairments") or {}
    for key in ("file", "sha256", "expected", "seed"):
        if key not in declared:
            raise TraceError(f"a trace under rx_drift names the file of the pin with its hash, the values that the study "
                             f"expects in it and its seed: the request holds no impairments.{key}")
    if type(declared["seed"]) is not int or declared["seed"] < 0:
        raise TraceError("the seed of the impairments is a whole number that the study declares")
    path = Path(declared["file"])
    if sha256_file(path) != declared["sha256"]:
        raise TraceError(f"{path} does not have the hash that the request names: the file of the pin is used by its hash")
    shipped = json.loads(path.read_text(encoding="utf-8"))
    values, expected = shipped.get("impairments") or {}, declared["expected"]
    if sorted(values) != sorted(expected) or any(float(values[key]) != float(expected[key]) for key in values):
        raise TraceError(f"the values of the impairments are those of the file of the pin and no others: the file holds "
                         f"{json.dumps(values, sort_keys=True)}, and the study expects "
                         f"{json.dumps(expected, sort_keys=True)}")
    cadence_s = float(shipped.get("snapshot_interval_s", 0.0))
    if abs(cadence_s * 1e9 - step * export_period_ns) > 1.0:
        raise TraceError(f"the file of the pin places an interval every {cadence_s:g} s, and the cadence of the request "
                         f"is {step} occasions of {export_period_ns / 1e6:g} ms")
    return ImpairmentConfig(**{key: float(value) for key, value in values.items()}), values, cadence_s


def write(export_dir, output_dir, request, members=None):
    """Write the trace of an export, or of its first members, each member a UE of its own. Returns the trace record."""
    from aerial_isac.pipeline import e3_trace

    export_dir, output_dir = Path(export_dir), Path(output_dir)
    export, lines = to_trace.read_export(export_dir)
    interval, step, wanted, identities = check_request(request, export)
    x, tones = to_trace.pilot_of(export)
    occasions = export["interval"]["occasions"]
    total = len(export["members"]) if members is None else int(members)
    if not 1 <= total <= len(export["members"]):
        raise TraceError(f"the export holds {len(export['members'])} members, and {members} were asked for")
    records, (_, ports, subcarriers) = total * occasions, export["grid"]["shape"]
    carrier, srs, scale = export["carrier"], export["srs"], float(export["scale"]["value"])
    if not np.isfinite(scale) or not scale > 0:
        raise TraceError("the scale of the export is no positive number")
    period_ns = int(export["interval"]["occasion_period_ns"]) if "occasion_period_ns" in export["interval"] \
        else int(lines[1]["time_ns"] - lines[0]["time_ns"])
    for member in range(total):
        mine = lines[member * occasions:(member + 1) * occasions]
        steps = {second["time_ns"] - first["time_ns"] for first, second in zip(mine, mine[1:])}
        if steps != {period_ns}:
            raise TraceError(f"the occasions of the member {member} are not one per period of {period_ns} ns: a member is "
                             "written uniform in time, and the cadence is a flag of the application")
    condition = request["condition"]
    drift = None
    if condition == "rx_drift":
        from aerial_isac.pipeline.impairments import impair_csi

        drift = impairments_of(request, period_ns, step)
    slot_rate_hz = 1e9 / period_ns
    comb_spacing_hz = float(srs["comb_size"]) * float(carrier["scs_hz"])
    output_dir.mkdir(parents=True)
    grid = np.memmap(export_dir / to_trace.GRID_FILE, dtype="<c8", mode="r", shape=(len(lines), ports, subcarriers))
    square, peak, count, impaired, left = 0.0, 0.0, 0, 0, 0
    digest, expected, seeds = hashlib.sha256(), {}, []
    wanted_records = max(1, min(records, int(request.get("round_trip_records", 8))))
    chosen = set(int(value) for value in np.linspace(0, records - 1, wanted_records))
    with e3_trace.TraceWriter(str(output_dir / TRACE_FILE)) as writer:
        for member in range(total):
            rnti, _ = identities[member]
            ue = dict(rnti=rnti, n_ant_ports=1, n_syms=1, n_repetitions=1, comb_size=srs["comb_size"],
                      comb_offset=srs["comb_offset"], start_sym=srs["start_symbol"], cyclic_shift=srs["cyclic_shift"],
                      frequency_position=0, frequency_shift=0, frequency_hopping=0, resource_type=2,
                      t_srs=srs["period_slots"], t_offset=srs["slot_offset"], n_valid_prg=srs["sounding_blocks"],
                      prg_size=1, n_prb_grps=srs["sounding_blocks"], sequence_id=srs["sequence_id"],
                      config_idx=srs["c_srs"], bandwidth_idx=0, group_seq_hopping=0)
            first = member * occasions
            # The buffer of every occasion of the member, by the arithmetic of to_trace.py: the grid times the one scale.
            buffers = np.zeros((occasions, ports, e3_trace.GRID_SC), dtype=np.complex64)
            buffers[:, :, :subcarriers] = np.asarray(grid[first:first + occasions], dtype=np.complex128) * scale
            if drift is not None:
                config = drift[0]
                item = export["members"][member]
                for number in range(intervals_of(occasions, interval, step)):
                    begin = number * step
                    seed = seed_of(request["impairments"]["seed"], item["episode_id"], item["case"], number)
                    # impair_csi reads [rx, slot, tone]: the comb of the occasions of one interval, and nothing else.
                    held = np.ascontiguousarray(buffers[begin:begin + interval][:, :, tones].transpose(1, 0, 2))
                    made = impair_csi(held, config, slot_rate_hz=slot_rate_hz, comb_spacing_hz=comb_spacing_hz, seed=seed)
                    buffers[begin:begin + interval][:, :, tones] = np.asarray(made).transpose(1, 0, 2)
                    impaired += interval
                    if len(seeds) < 4:
                        seeds.append({"member": member, "interval": number, "seed": seed})
                left += occasions - interval * intervals_of(occasions, interval, step)
            for index in range(occasions):
                line, buffer = lines[first + index], buffers[index][:, None, :]
                on_comb = np.abs(buffer[:, 0, tones])
                square += float(np.sum(on_comb.astype(np.float64) ** 2))
                peak, count = max(peak, float(on_comb.max())), count + on_comb.size
                measured = line["measured"]
                slot = e3_trace.SrsSlot(timestamp_ns=line["time_ns"], timestamp_tai_ns=line["time_ns"], sfn=line["sfn"],
                                        slot=line["slot"], n_rx_ant_srs=ports, srs_cell_start_sym=srs["start_symbol"],
                                        srs_cell_n_srs_sym=1, n_prb_ul_bwp=carrier["grid_size_rb"])
                packed = e3_trace.pack_srs_iq(buffer)
                digest.update(packed)
                writer.write_srs(slot, [e3_trace.SrsUe(toa_us=1e6 * line["toa_s"], wideband_snr=measured["wideband_snr_db"],
                                                       signal_energy=measured["signal_energy"] * scale * scale,
                                                       noise_energy=measured["noise_energy"] * scale * scale, **ue)],
                                 packed)
                if first + index in chosen:
                    expected[first + index] = buffer[:, 0, tones].astype(np.complex128) * np.conj(x.astype(np.complex128))
    if peak >= float(np.finfo(np.float16).max):
        raise TraceError(f"a sample of magnitude {peak:.4g} does not fit half precision at the scale of the export")
    attaches = []
    for member in range(total):
        rnti, imsi = identities[member]
        begins = lines[member * occasions]["time_ns"]
        attaches.append(e3_trace.Attach(rnti=rnti, imsi=imsi, t_start_ns=begins - begins % 1_000_000_000, t_end_ns=None))
    e3_trace.UeMap(attaches).write(output_dir / e3_trace.UE_MAP_NAME)
    # The round trip: the SDK's own reader. Every member is one UE with the records of its entry, and no other.
    worst, compared = 0.0, 0
    with e3_trace.SrsTrace(output_dir / TRACE_FILE) as trace:
        streams = {stream.imsi: stream for stream in trace.ues()}
        if trace.n_records != records or trace.n_symbols != 1 or trace.n_rx_ant != ports or len(streams) != total:
            raise TraceError(f"the SDK reads the trace back as {len(streams)} UEs on {trace.n_records} records, and it "
                             f"holds {total} members of {occasions} occasions")
        if not np.array_equal(trace.timestamp_ns, np.array([line["time_ns"] for line in lines[:records]], dtype=np.int64)):
            raise TraceError("the SDK reads other times of the records than the export holds")
        toa = []
        for member in range(total):
            stream = streams.get(identities[member][1])
            wanted_index = np.arange(member * occasions, (member + 1) * occasions)
            if stream is None or stream.n_records != occasions or not np.array_equal(stream.record_index, wanted_index):
                raise TraceError(f"the SDK does not read the member {member} back as one UE on the records of its entry")
            toa.append(np.asarray(stream.measurements.toa_us, dtype=np.float64))
            for index in sorted(key for key in expected if member * occasions <= key < (member + 1) * occasions):
                local = index - member * occasions
                read, _ = trace.read_csi(stream, start=local, stop=local + 1)
                sent = expected[index]
                error = np.abs(read[:, 0, :].astype(np.complex128) - sent)
                bound = to_trace.HALF_PRECISION * np.abs(sent) + to_trace.SUBNORMAL_STEP
                worst = max(worst, float(np.max(error / bound)))
                compared += 1
        toa = np.concatenate(toa)
    if not worst <= 1.0:
        raise TraceError(f"a record read back by the SDK differs from what was written by {worst:.3f} times the rounding "
                         "of half precision")
    trace_path = output_dir / TRACE_FILE
    held = intervals_of(occasions, interval, step)
    report = {
        "schema": TRACE_SCHEMA, "condition": condition,
        "export": {"path": str(export_dir), "sha256": sha256_file(export_dir / to_trace.EXPORT_FILE)},
        "cell": export["cell"], "case": export["case"], "members": total, "of_members": len(export["members"]),
        "records": records, "occasions_per_member": occasions,
        "cadence": {"interval_occasions": interval, "step_occasions": step, "intervals_per_member": held,
                    "intervals_of_the_request": wanted, "occasion_period_ns": period_ns,
                    "snapshot_interval_s": step * period_ns / 1e9, "slot_rate_hz": slot_rate_hz},
        "links": [{"member": member, "rnti": identities[member][0], "imsi": identities[member][1],
                   "episode_id": export["members"][member]["episode_id"], "case": export["members"][member]["case"],
                   "first_ns": lines[member * occasions]["time_ns"]} for member in range(total)],
        "one_member_per_link": True,
        "impairments": None if drift is None else {
            "function": FUNCTION, "file": str(request["impairments"]["file"]), "sha256": request["impairments"]["sha256"],
            "values": drift[1], "snapshot_interval_s": drift[2], "seed": request["impairments"]["seed"],
            "seed_rule": "the first eight bytes of SHA-256 over '<seed>:<entry>:<member of the pair>:<interval>'",
            "first_seeds": seeds, "slot_rate_hz": slot_rate_hz, "comb_spacing_hz": comb_spacing_hz,
            "applied_to": "the comb of the occasions of each interval apart, as run_rt_detection of the pin applies it",
            "occasions_impaired": impaired, "occasions_between_intervals_left_as_estimated": left,
            "time_of_arrival": "that of the estimator on the occasion as it was: the walk is what the chain is left with"},
        "trace": {"file": TRACE_FILE, "bytes": trace_path.stat().st_size, "sha256": sha256_file(trace_path),
                  "iq_sha256": digest.hexdigest(), "format_version": f"{e3_trace.VERSION:#08x}",
                  "grid_subcarriers": e3_trace.GRID_SC, "symbols": 1, "bytes_per_record": trace_path.stat().st_size // records},
        "ue_map": {"file": e3_trace.UE_MAP_NAME, "sha256": sha256_file(output_dir / e3_trace.UE_MAP_NAME), "ues": total},
        "scale": scale, "rms_on_the_comb": (square / count) ** 0.5, "largest_magnitude": peak,
        "pilot": {"builder": "aerial_isac.sensing.srs_pilot.build_srs_sequence", "pilots": int(tones.size),
                  "first_subcarrier": int(tones[0]), "last_subcarrier": int(tones[-1]), "equals_the_comb_of_the_export": True},
        "round_trip": {"reader": "aerial_isac.pipeline.e3_trace.SrsTrace.read_csi", "records": compared,
                       "largest_error_over_the_rounding_of_half_precision": worst, "rounding": to_trace.HALF_PRECISION},
        "time_of_arrival_us": {"source": export["time_of_arrival"]["source"], "min": float(toa.min()),
                               "median": float(np.median(toa)), "max": float(toa.max()), "as_read_back_by_the_sdk": True},
        "clock": {"first_ns": lines[0]["time_ns"], "last_ns": lines[records - 1]["time_ns"]},
        "software": {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__,
                     "python": platform.python_version(), "writer": "aerial_isac.pipeline.e3_trace.TraceWriter",
                     "module": str(Path(e3_trace.__file__).resolve()),
                     "to_trace_sha256": sha256_file(Path(to_trace.__file__).resolve())}}
    (output_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export", type=Path, required=True, help="the directory of an srs-baseline-export/v1 record")
    parser.add_argument("--request", type=Path, required=True, help="the condition, the cadence and the UE of the trace")
    parser.add_argument("--output-dir", type=Path, required=True, help="a new directory for the trace")
    parser.add_argument("--members", type=int, help="write the first members of the export alone")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"members_trace: {args.output_dir} already exists. A trace is never overwritten.\n")
    try:
        request = json.loads(args.request.read_text(encoding="ascii"))
        report = write(args.export, args.output_dir, request, args.members)
    except (TraceError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"members_trace: {type(error).__name__}: {error}\n")
    print(f"members_trace: {report['records']} records of {report['members']} members under {report['condition']}, each "
          f"member a UE of its own with {report['cadence']['intervals_per_member']} intervals, {report['trace']['bytes']} "
          f"bytes, round trip of {report['round_trip']['records']} records within "
          f"{report['round_trip']['largest_error_over_the_rounding_of_half_precision']:.3f} of the rounding of half "
          "precision")
    return 0


if __name__ == "__main__":
    sys.exit(main())
