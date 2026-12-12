# The cells of the station, family F11

Implementation index I-13 of [the workshop plan](../../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-13), selector `mig_bridge`: a pass of [Sprint 8.1](../../../docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s8-1) and of [Sprint 8.2](../../../docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s8-2). This directory holds the one record of the step. The inventory, the binding, the launcher, the sessions and the gate are on [the interface page](../../../docs/interfaces/MIG_BRIDGE.md).

| File | Record | Holds |
|---|---|---|
| `station.json` | `ws-station/v1` | The two states of the station with the entries of `gpu_sharing` that each launches, the launch mode of each entry, the declared layout of the GPU instances with the commands of the administrator, the receivers with the boundary of their service time, what a session and a quick session launch, the blocked cells of the Framework's pipeline with the message of the station, and the rules of a control, a pair, a slowdown, a blocked cell and a binding. |

**A session keeps the hash of this file.** It is an input of both sessions of the gate, and the gate refuses a session that ran on other bytes: it is not edited once a session has run (rule 17 of [the testing page](../../../docs/dev/TESTING.md#the-rules)). What is decided behind a session is recorded in a document.

## The states and their entries

| State | Entry | Launched as | What it is |
|---|---|---|---|
| MIG off | `mps_default` | `mps_default` | The full device under one MPS server with its defaults |
| MIG off | `time_slicing` | `time_slicing` | The full device outside every MPS daemon |
| MIG on | `mig` | `time_slicing` | Two GPU instances: each process outside every daemon, with the MIG UUID of the compute instance of its role in `CUDA_VISIBLE_DEVICES` |

The launch mode is the entry of the accepted launcher of I-05 that runs the cell. It belongs to the entry and is no factor of a pair. `mig` is no entry of [the sharing record of I-05](../sharing/README.md): that record holds settings of the MPS control interface, and `mig` is a state of the host.

## The layout

Two instances of the profile `3g.126gb` on GPU 0: the receiver in device 0 and the sensor in device 1 of `nvidia-smi -L`, each with at least 16384 MiB. The administrator of the station creates it and removes it, with the commands that the record lists and that `python scripts/run_m3.py layout` prints. No tool of the tree changes the state of MIG.

## Validate

```sh
python tests/unit/test_mig_bridge.py -v
python tests/integration/mig_bridge.py --config configs/integration/mig_bridge.json --plan
python scripts/run_m3.py layout
```

The reader of the record is `src/ocudu_cuda_isac/episodes/mig_bridge.py`.
