# The sharing controls of family F7

Implementation index I-05 of [the workshop plan](../../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-05), selector `memory_paths`: a pass of [Sprint 5.5](../../../docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-5). This directory holds the one record of the step. The design, the launcher, the records of a run and the gate are on [the interface page](../../../docs/interfaces/GPU_SHARING.md).

| File | Record | Holds |
|---|---|---|
| `sharing.json` | `ws-sharing/v1` | The five entries of the axis `gpu_sharing` with the setting each puts on the sensor's client, the two overlap factors with their values, the base of every pair, the arms, the receivers that the launcher takes by name, the rule of the labels and the rule of a blocked cell. |

## The entries

Each entry is set on the sensor's client and never on the receiver, and it is read back from the MPS control interface. An entry whose setting does not read back, or that the installed release or the device does not offer, is a blocked cell with what the control interface answered. Nothing runs under a default in its place.

| Entry | Parameters | The daemon its cells start from |
|---|---|---|
| `mps_default` | None | Started in the default state |
| `mps_priority` | `sensor_priority` 1, below normal, and `receiver_priority` 0, normal | Started in the default state |
| `mps_thread_pct` | `sensor_percent` 50 and `receiver_percent` 100 | Started in the default state |
| `mps_static_sm` | `sensor_share_percent` 50, and `receiver`: `unpartitioned` or `complement` | Started with static partitioning |
| `time_slicing` | None | Stopped, and none answers at the default location |

The parameters of an entry belong to the entry and are no factor of a pair. The two values 50 are those of the contention controls of Sprint 4.1, which no accepted run applied. The share of the static partition equals the thread percentage, so that the two entries differ in how a share is enforced and not in its size.

`receiver` of `mps_static_sm` is `unpartitioned` in the record: the receiver names no partition, as the rule of the step asks. `complement` gives the receiver the chunks that the partition of the sensor leaves. It is the declared alternative for a release that starts no client without a partition, and it is a setting on the receiver: choosing it is a decision of the study and not of a run. With `unpartitioned`, a release that does not run the receiver so makes the entry a blocked cell.

## The factors

| Factor | Values | What it changes |
|---|---|---|
| `window_phase` | `third`, `first`, `second` | The slot of an uplink burst at which a window of three consecutive uplink slots ends. `third` is the window of the demonstration. With `first` or `second` the submission of a window is followed by the decode of the next slot of the same burst. |
| `sensor_load` | 1, 2, 4, 8 | How often the plan is submitted per window, one submission behind the other. |

The base of every pair is `mps_default` with `third` and 1. A pair differs in one key: `gpu_sharing`, `factor.window_phase` or `factor.sensor_load`. A cell of another entry is compared with the cell of `mps_default` under its own overlap setting. A cell of `mps_default` is compared with the cell that differs in its load where its load is not 1, and otherwise in its phase. The pair checker of protocol W refuses every other comparison.

Only the first submission of a window in the phase `third` is the decision of that window and carries the label `window`. Every other submission carries the label `load_only` and is in no detection count.

## Validate

```sh
python tests/unit/test_memory_paths.py -v
python tests/integration/memory_paths.py --config configs/integration/memory_paths.json --plan
```

The reader of the record is `src/ocudu_cuda_isac/episodes/gpu_sharing.py`. A step that adds an entry of the MPS control interface adds it there, to the axis `gpu_sharing` of [the registry](../../../docs/architecture/ABLATIONS.md) and to this record. The entry `mig` of I-13 is none: it is a state of the host and no setting of a client, the registry holds it since I-01, and it is declared in [the study of the station](../station/README.md), which launches it in the mode of `time_slicing` with each worker bound to its GPU instance. This record and its reader are as I-05 left them.
