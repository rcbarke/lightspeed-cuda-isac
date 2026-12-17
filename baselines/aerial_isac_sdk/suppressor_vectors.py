#!/usr/bin/env python3
"""The unit vectors of the SDK side of implementation index I-19, on fixtures, with no GPU.

    isac-sdk/bin/python baselines/aerial_isac_sdk/suppressor_vectors.py --request FILE --work DIR --output FILE

This file runs in the environment isac-sdk and never imports the package of this project. A
unit module of the twin suite, tests/unit/test_srs_suppressor_sdk.py, writes the request in
isac, launches this file and reads what it wrote. It imports to_trace.py, vectors.py and
members_trace.py of this directory and edits none.

  links        two members of a few intervals, each with a mover of its own, in one trace and
               each in a trace of its own: the observations of a member in the trace of two are
               those of the member in the trace of its own, without the network and with one.
               The results documents are handed back, and the unit module maps them in isac
  cadence      a member of the occasions of an entry of the set: the SDK's own command forms
               its intervals at the cadence of the study, one every step occasions
  conditions   a trace under as_estimated holds the bytes that to_trace.py writes of the same
               export; a trace under rx_drift is the same trace under the same seed and another
               under another; its comb is what impair_csi of the pin returns for the occasions
               of an interval, and the occasions between two intervals are as estimated
  refusals     two members on one link; an entry of fewer occasions than its intervals need;
               impairments that are not those of the file of the pin; a trace under rx_drift
               without a seed

The network of the vector links is a stand-in: a network of the SDK's own class with the
weights of its initialization under a seed, saved with the configuration that the page of the
pin states for v0.1.0. It is trained on nothing, it is a row of nothing, and it exists so that
the stage of the pin, with its history for each link, runs on a trace of this adapter without
the released weights, which are no file of a commit. Every command of the SDK runs with
--device cpu.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import members_trace  # noqa: E402
import to_trace  # noqa: E402
import vectors  # noqa: E402


def stand_in_checkpoint(path, resource, slot_rate_hz, interval):
    """A network of the SDK's own class, untrained, with the chain that the page of the pin states for v0.1.0."""
    import torch
    from aerial_isac.pipeline.neural_mti.config import DSPConfig
    from aerial_isac.pipeline.neural_mti.model import NeuralMTI

    torch.manual_seed(20261217)
    train = {"channels": 7, "base": 40, "attenuate_only": True, "temporal_span": 8, "temporal_fallback": "real"}
    model = NeuralMTI(in_ch=train["channels"], base=train["base"], attenuate_only=True)
    chain = DSPConfig(carrier_freq_hz=float(resource["carrier"]["carrier_hz"]), slot_rate_hz=float(slot_rate_hz),
                      subcarrier_spacing_hz=float(resource["carrier"]["scs_hz"]), window_size=int(interval),
                      window_stride=int(interval), fft_size_delay=4096, fft_size_doppler=128, svd_num_clutter=1,
                      range_max_m=65.0, srs_config_idx=resource["srs"]["c_srs"], srs_comb_size=resource["srs"]["comb_size"],
                      n_ant=resource["antennas"]).to_dict()
    torch.save({"model": model.state_dict(), "train_config": train, "dsp_config": chain}, path)
    return {"path": str(path), "sha256": to_trace.sha256_file(path), "train_config": train,
            "what": "a network of the SDK's own class with the weights of its initialization: a stand-in, trained on nothing"}


def member_channel(resource, occasions, period_ns, mover, noise, generator):
    """One member on the comb, [occasion, rx, pilot]: a direct path and a mover, from the closed form of the pin."""
    from aerial_isac.pipeline.channel_synth import Path as Scatterer
    from aerial_isac.pipeline.channel_synth import synth_channel

    _, tones = vectors.pilot(resource)
    carrier = resource["carrier"]
    paths = [Scatterer(mover["direct_path_m"], 0.0, 1.0)]
    if mover.get("target_amplitude"):
        paths.append(Scatterer(mover["target_path_m"], mover["target_rate_mps"], mover["target_amplitude"]))
    h = synth_channel(tones, occasions, resource["antennas"], paths=paths, carrier_hz=carrier["carrier_hz"],
                      scs_hz=carrier["scs_hz"], slot_rate_hz=1e9 / period_ns, amp_scale=1.0).astype(np.complex128)
    return h + noise * (generator.standard_normal(h.shape) + 1j * generator.standard_normal(h.shape)) / np.sqrt(2.0)


def export_of(directory, resource, parts, period_ns, member_ns, first_ns=1_000_000_000):
    occasions = parts[0].shape[0]
    times = np.concatenate([first_ns + member * member_ns + period_ns * np.arange(occasions)
                            for member in range(len(parts))])
    return vectors.write_export(directory, resource, vectors.grid_of(resource, np.concatenate(parts)), times,
                                np.zeros(len(times)), len(parts), occasions)


def request_of(setting, condition, intervals, **more):
    made = {"schema": members_trace.REQUEST_SCHEMA, "condition": condition,
            "cadence": {"interval_occasions": setting["interval_occasions"], "step_occasions": setting["step_occasions"],
                        "intervals": intervals},
            "ue": setting["ue"], "round_trip_records": 4}
    made.update(more)
    return made


def detect(request, setting, trace, out, log, flags):
    resource = setting["resource"]
    words = vectors.command_of(
        "detect-measured", "--capture", trace, "--carrier-hz", repr(float(resource["carrier"]["carrier_hz"])),
        "--scs-hz", repr(float(resource["carrier"]["scs_hz"])), "-c", Path(request["sdk_root"]) / request["detection_file"],
        "--cpi-slots", setting["interval_occasions"], "--snapshot-interval-s",
        repr(setting["step_occasions"] * setting["occasion_period_ns"] / 1e9), "--no-plot", "--pfa", setting["pfa"],
        "--device", "cpu", "-o", out, *flags)
    status, last = vectors.run(words, log)
    results = Path(out) / "observations.json"
    return {"status": status, "last_line": last,
            "results": json.loads(results.read_text()) if status == 0 and results.is_file() else None}


def observations_of(results, imsi):
    """What the SDK decided for one UE: [records, observations] of each of its intervals, in their order."""
    link = next(item for item in results["links"] if item["source"]["imsi"] == imsi)
    return [[snapshot["records"], [[item["range_m"], item["velocity_mps"], item["snr"]] for item in snapshot["observations"]]]
            for snapshot in link["snapshots"]]


def vector_links(request, work):
    setting, resource = request["links"], request["links"]["resource"]
    period_ns, generator = setting["occasion_period_ns"], np.random.default_rng(20261217)
    occasions = members_trace.needed_occasions(setting["intervals"], setting["interval_occasions"], setting["step_occasions"])
    parts = [member_channel(resource, occasions, period_ns, mover, setting["noise"], generator)
             for mover in setting["movers"]]
    directory = Path(work) / "links"
    network = stand_in_checkpoint(Path(work) / "stand-in.pt", resource, 1e9 / period_ns, setting["interval_occasions"])
    arms = {"svd": ["--no-neural-mti"], "stand_in": ["--neural-mti", network["path"]]}
    made = {"occasions": occasions, "network": network, "members": [], "runs": {}, "same": {}}
    export_of(directory / "both" / "export", resource, parts, period_ns, setting["member_period_ns"])
    report = members_trace.write(directory / "both" / "export", directory / "both" / "trace",
                                 request_of(setting, "as_estimated", setting["intervals"]))
    made["links"] = report["links"]
    made["trace"] = {key: report[key] for key in ("members", "records", "cadence", "one_member_per_link")}
    for arm, flags in arms.items():
        made["runs"][arm] = detect(request, setting, directory / "both" / "trace" / to_trace.TRACE_FILE,
                                   directory / "both" / arm, directory / "both" / f"{arm}.log", flags)
    for member, link in enumerate(report["links"]):
        alone = directory / f"alone-{member}"
        export_of(alone / "export", resource, parts[member:member + 1], period_ns, setting["member_period_ns"],
                  first_ns=link["first_ns"])
        members_trace.write(alone / "export", alone / "trace", request_of(
            setting, "as_estimated", setting["intervals"], identities=[{"rnti": link["rnti"], "imsi": link["imsi"]}]))
        for arm, flags in arms.items():
            own = detect(request, setting, alone / "trace" / to_trace.TRACE_FILE, alone / arm, alone / f"{arm}.log", flags)
            both = made["runs"][arm]
            same = own["status"] == 0 and both["status"] == 0 \
                and observations_of(own["results"], link["imsi"]) == observations_of(both["results"], link["imsi"])
            made["same"].setdefault(arm, []).append(
                {"member": member, "imsi": link["imsi"], "same": bool(same), "status": [own["status"], both["status"]],
                 "last_lines": [own["last_line"], both["last_line"]],
                 "intervals": len(observations_of(own["results"], link["imsi"])) if own["status"] == 0 else None})
        made["members"].append({"member": member, "imsi": link["imsi"], "rnti": link["rnti"],
                                "episode_id": link["episode_id"], "case": link["case"], "label": 1,
                                "mover": setting["movers"][member]})
    return made


def vector_cadence(request, work):
    setting, resource = request["cadence"], request["cadence"]["resource"]
    generator = np.random.default_rng(7)
    part = member_channel(resource, setting["occasions"], setting["occasion_period_ns"], setting["mover"], setting["noise"],
                          generator)
    directory = Path(work) / "cadence"
    export_of(directory / "export", resource, [part], setting["occasion_period_ns"], setting["member_period_ns"])
    report = members_trace.write(directory / "export", directory / "trace",
                                 request_of(setting, "as_estimated", setting["intervals"]))
    run = detect(request, setting, directory / "trace" / to_trace.TRACE_FILE, directory / "out", directory / "detect.log",
                 ["--no-neural-mti"])
    records = [snapshot["records"] for link in (run["results"] or {"links": []})["links"] for snapshot in link["snapshots"]]
    return {"occasions": setting["occasions"], "cadence": report["cadence"], "status": run["status"],
            "last_line": run["last_line"], "records": records, "results": run["results"], "links": report["links"]}


def iq_of(path):
    """The bytes of the IQ of every record of a trace, in its order, as the SDK's own record reader returns them."""
    from aerial_isac.pipeline import e3_trace

    with e3_trace.TraceReader(str(path)) as reader:
        return [bytes(blob) for _, _, blob in reader]


def vector_conditions(request, work):
    from aerial_isac.pipeline import e3_trace
    from aerial_isac.pipeline.impairments import ImpairmentConfig, impair_csi

    setting, resource = request["conditions"], request["conditions"]["resource"]
    period_ns, generator = setting["occasion_period_ns"], np.random.default_rng(11)
    interval, step = setting["interval_occasions"], setting["step_occasions"]
    occasions = members_trace.needed_occasions(setting["intervals"], interval, step)
    part = member_channel(resource, occasions, period_ns, setting["mover"], setting["noise"], generator)
    directory = Path(work) / "conditions"
    export = export_of(directory / "export", resource, [part], period_ns, setting["member_period_ns"])
    root = Path(request["sdk_root"])
    simulation = root / request["simulation_file"]
    shipped = json.loads(simulation.read_text(encoding="utf-8"))
    drift = {"file": str(simulation), "sha256": to_trace.sha256_file(simulation), "expected": shipped["impairments"],
             "seed": setting["seed"]}
    written = {"to_trace": to_trace.write(directory / "export", directory / "to-trace"),
               "as_estimated": members_trace.write(directory / "export", directory / "as-estimated",
                                                   request_of(setting, "as_estimated", setting["intervals"])),
               "rx_drift": members_trace.write(directory / "export", directory / "drift",
                                               request_of(setting, "rx_drift", setting["intervals"], impairments=drift)),
               "rx_drift_again": members_trace.write(directory / "export", directory / "drift-again",
                                                     request_of(setting, "rx_drift", setting["intervals"], impairments=drift)),
               "rx_drift_other_seed": members_trace.write(
                   directory / "export", directory / "drift-other",
                   request_of(setting, "rx_drift", setting["intervals"], impairments=dict(drift, seed=setting["seed"] + 1)))}
    plain, estimated = iq_of(directory / "to-trace" / to_trace.TRACE_FILE), iq_of(directory / "as-estimated" / to_trace.TRACE_FILE)
    drifted = iq_of(directory / "drift" / to_trace.TRACE_FILE)
    # What impair_csi of the pin returns for the occasions of the first interval, formed here by one call of it.
    x, tones = vectors.pilot(resource)
    grid = np.memmap(directory / "export" / to_trace.GRID_FILE, dtype="<c8", mode="r",
                     shape=tuple(export["grid"]["shape"]))
    buffers = np.zeros((occasions, resource["antennas"], e3_trace.GRID_SC), dtype=np.complex64)
    buffers[:, :, :resource["carrier"]["subcarriers"]] = np.asarray(grid, dtype=np.complex128) * float(export["scale"]["value"])
    member = export["members"][0]
    seed = members_trace.seed_of(setting["seed"], member["episode_id"], member["case"], 0)
    held = np.ascontiguousarray(buffers[:interval][:, :, tones].transpose(1, 0, 2))
    made = impair_csi(held, ImpairmentConfig(**{key: float(value) for key, value in shipped["impairments"].items()}),
                      slot_rate_hz=1e9 / period_ns, comb_spacing_hz=resource["srs"]["comb_size"] * resource["carrier"]["scs_hz"],
                      seed=seed)
    expected = buffers[:interval].copy()
    expected[:, :, tones] = np.asarray(made).transpose(1, 0, 2)
    first_interval = [e3_trace.pack_srs_iq(expected[index][:, None, :]) for index in range(interval)]
    between = list(range(interval, step))
    return {
        "occasions": occasions, "interval_occasions": interval, "step_occasions": step,
        "as_estimated_is_to_trace_bit_for_bit": plain == estimated, "records_compared": len(plain),
        "as_estimated_iq_sha256": written["as_estimated"]["trace"]["iq_sha256"],
        "rx_drift_differs_from_as_estimated": drifted != estimated,
        "same_seed_same_trace": written["rx_drift"]["trace"]["sha256"] == written["rx_drift_again"]["trace"]["sha256"],
        "other_seed_other_trace": written["rx_drift"]["trace"]["sha256"] != written["rx_drift_other_seed"]["trace"]["sha256"],
        "first_interval_is_impair_csi_of_the_pin": drifted[:interval] == first_interval,
        "occasions_between_intervals": between,
        "occasions_between_intervals_as_estimated": all(drifted[index] == estimated[index] for index in between),
        "impairments": written["rx_drift"]["impairments"],
        "reports": {name: {"condition": report.get("condition"), "sha256": report["trace"]["sha256"]}
                    for name, report in written.items()}}


def vector_refusals(request, work):
    setting, resource = request["conditions"], request["conditions"]["resource"]
    period_ns, generator = setting["occasion_period_ns"], np.random.default_rng(3)
    interval, step = setting["interval_occasions"], setting["step_occasions"]
    occasions = members_trace.needed_occasions(2, interval, step)
    parts = [member_channel(resource, occasions, period_ns, setting["mover"], setting["noise"], generator)
             for _ in range(2)]
    directory = Path(work) / "refusals"
    export_of(directory / "export", resource, parts, period_ns, setting["member_period_ns"])
    root = Path(request["sdk_root"])
    simulation = root / request["simulation_file"]
    shipped = json.loads(simulation.read_text(encoding="utf-8"))
    drift = {"file": str(simulation), "sha256": to_trace.sha256_file(simulation), "expected": shipped["impairments"],
             "seed": setting["seed"]}
    other = dict(shipped["impairments"])
    other[sorted(other)[0]] = float(other[sorted(other)[0]]) * 2.0 + 1.0
    without = {key: value for key, value in drift.items() if key != "seed"}
    asked = {
        "shared_link": request_of(setting, "as_estimated", 2, identities=[
            {"rnti": setting["ue"]["rnti_base"], "imsi": setting["ue"]["imsi_base"]},
            {"rnti": setting["ue"]["rnti_base"] + 1, "imsi": setting["ue"]["imsi_base"]}]),
        "short_entry": request_of(setting, "as_estimated", setting["intervals_of_the_study"]),
        "other_values": request_of(setting, "rx_drift", 2, impairments=dict(drift, expected=other)),
        "no_seed": request_of(setting, "rx_drift", 2, impairments=without),
        "no_condition": request_of(setting, "as_measured", 2)}
    made = {"occasions": occasions}
    for name, ask in asked.items():
        try:
            members_trace.write(directory / "export", directory / name, ask)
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
    import aerial_isac.sensing

    made = {"schema": "srs-suppressor-vectors/v1",
            "software": {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__,
                         "python": sys.version.split()[0], "module": str(Path(aerial_isac.sensing.__file__).resolve()),
                         "imports_this_project": "ocudu_cuda_isac" in sys.modules,
                         "members_trace_sha256": hashlib.sha256(Path(members_trace.__file__).read_bytes()).hexdigest()},
            "links": vector_links(request, args.work), "cadence": vector_cadence(request, args.work),
            "conditions": vector_conditions(request, args.work), "refusals": vector_refusals(request, args.work)}
    args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"suppressor_vectors: wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
