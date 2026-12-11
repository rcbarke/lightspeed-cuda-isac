# The adapter of the released SRS chain

Implementation index I-08 of [the workshop paper](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-08), selector
`srs_sdk_baseline`. [The interface page](../../docs/interfaces/SRS_BASELINE.md) holds the design, the records
and the order on the host.

The two files of this directory run in the environment `isac-sdk` and nowhere else. They import the pinned
NVIDIA Aerial ISAC SDK and NumPy, and they never import the package of this project: the two environments
exchange files. Nothing of the SDK is installed in `isac`.

| File | What it does |
| --- | --- |
| `to_trace.py` | Reads an `srs-baseline-export/v1` directory that the job wrote in `isac` and hands every occasion to the SDK's own writer, `aerial_isac.pipeline.e3_trace.TraceWriter`: one SRS record per occasion in a buffer of the one SRS symbol, the SRS resource in the UE structure, the time of the record and the time of arrival that the export holds for it. It writes `ue_map.csv` with the SDK's `UeMap`, reads some records back with the SDK's own reader and writes `trace.json`. |
| `vectors.py` | The unit vectors of the card that need the SDK itself, on fixtures, with `--device cpu`. `tests/unit/test_srs_baseline_sdk.py` launches it from `isac` and reads what it wrote. |
| `sweep_vectors.py` | The unit vectors of the half step I-08.5 that need the SDK itself: the SDK's own command at intervals of 4, 8, 16 and 32 records on a trace with the clock of I-08, with `--device cpu`. It imports `to_trace.py` and `vectors.py` and edits neither. `tests/unit/test_srs_sweep_sdk.py` launches it from `isac` and reads what it wrote. |

No sensing is done here. The adapter copies, scales by the one number that the export declares, and counts.
The pilot of the SDK is built once, to refuse a resource that the SDK would despread on other subcarriers
than the export declares, and for the round trip of a record.

The environment is made by `make baseline-env` and proven by `python scripts/run_srs_baseline.py verify`.
The detection itself is the SDK's own command, `aerial-isac detect-measured`, which the job of the step,
`scripts/run_srs_baseline.py`, calls with every argument recorded.
