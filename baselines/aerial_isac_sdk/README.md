# The adapter of the released SRS chain

Implementation index I-08 of [the workshop paper](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-08), selector
`srs_sdk_baseline`. [The interface page](../../docs/interfaces/SRS_BASELINE.md) holds the design, the records
and the order on the host. Three files below are of implementation index I-19 of
[the review addendum](../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-19), selector `srs_suppressor`, accepted on
2026-12-18: [the page of that step](../../experiments/infocom_ws/addendum/suppressor/README.md) holds its order
and its accepted run. They import the files of I-08 and edit none.

The files of this directory run in the environment `isac-sdk` and nowhere else. They import the pinned
NVIDIA Aerial ISAC SDK and NumPy, and they never import the package of this project: the two environments
exchange files. Nothing of the SDK is installed in `isac`.

| File | What it does |
| --- | --- |
| `to_trace.py` | Reads an `srs-baseline-export/v1` directory that the job wrote in `isac` and hands every occasion to the SDK's own writer, `aerial_isac.pipeline.e3_trace.TraceWriter`: one SRS record per occasion in a buffer of the one SRS symbol, the SRS resource in the UE structure, the time of the record and the time of arrival that the export holds for it. It writes `ue_map.csv` with the SDK's `UeMap`, reads some records back with the SDK's own reader and writes `trace.json`. |
| `vectors.py` | The unit vectors of the card that need the SDK itself, on fixtures, with `--device cpu`. `tests/unit/test_srs_baseline_sdk.py` launches it from `isac` and reads what it wrote. |
| `sweep_vectors.py` | The unit vectors of the half step I-08.5 that need the SDK itself: the SDK's own command at intervals of 4, 8, 16 and 32 records on a trace with the clock of I-08, with `--device cpu`. It imports `to_trace.py` and `vectors.py` and edits neither. `tests/unit/test_srs_sweep_sdk.py` launches it from `isac` and reads what it wrote. |
| `members_trace.py` | The trace writer of I-19. It reads the same export, in which the interval is the whole member, and writes each member as a UE of its own, with an RNTI and an IMSI of its own in `ue_map.csv`, so that no link holds two members: the learned stage of the pin keeps the last eight intervals of a link whatever time lies between them. Under the condition `rx_drift` it applies `aerial_isac.pipeline.impairments.impair_csi` of the pin, with the values of the file of the pin and under the declared seed, to the occasions of each interval apart, and forms no impairment of its own. Under `as_estimated` a trace holds the bytes that `to_trace.py` writes of the same export. |
| `suppressor_preflight.py` | The preflight of I-19, which `python scripts/run_srs_suppressor.py preflight` launches: the weights by `download_weights()` of the pin with their SHA-256, the chain that the checkpoint states it was trained on, the detection file and the simulation file of the pin by hash, the answer of the stage to a synthetic trace of the proposed cell with and without the network, and the message with which the SDK refuses each cell of protocol W. |
| `suppressor_vectors.py` | The unit vectors of I-19 that need the SDK itself, on fixtures, with no GPU: a member in a trace of two against the member in a trace of its own, the cadence of an entry, the two conditions and the refusals. `tests/unit/test_srs_suppressor_sdk.py` launches it from `isac` and reads what it wrote. |

No sensing is done here. The adapter copies, scales by the one number that the export declares, and counts.
The pilot of the SDK is built once, to refuse a resource that the SDK would despread on other subcarriers
than the export declares, and for the round trip of a record.

The environment is made by `make baseline-env` and proven by `python scripts/run_srs_baseline.py verify`.
The detection itself is the SDK's own command, `aerial-isac detect-measured`, which the job of the step,
`scripts/run_srs_baseline.py`, calls with every argument recorded.
