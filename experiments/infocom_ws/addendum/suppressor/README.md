# The learned suppressor of the released SRS chain (implementation index I-19)

A step of the review addendum to protocol W version 1. Its card is
[I-19 of the plan](../../../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-19). This page is the handoff
of the step: what it added, the order in which it is run, and what the host that built it could
not show. It is written beside the study and not into the plan, because the patches of I-18,
which was in flight when this step was built, append to the plan.

Family F15, selector `srs_suppressor`, label `addendum` on every record, cell and row. The
released chain is the detection of the pinned NVIDIA Aerial ISAC SDK, and its one learned stage
is NeuralMTI, in early access. Nothing of it is fitted here, no chain of this project is fitted
on the set, and nothing is graded.

## What the step holds

| File | What it is |
| --- | --- |
| `suppressor.json` | the declared study `ws-srs-suppressor/v1`, an input of the plan hash of the job |
| `checkpoint.json` | the record `released-checkpoint/v1`, written by the preflight on the host |
| `set_approval.json` | the approval of the plan of the set, by the tool of I-03 |
| `approval.json` | the approval of the cost of the job |
| `configs/cells/sdk_100mhz.json` | the third cell profile, a cell of the addendum beside the axis `cell` |
| `configs/grants/sdk_273prb_4rx.json` | its default grant |
| `configs/episodes/ws_srs_sdk_100.json` | the set: 108 pairs, 52,920 opportunities, about 233 GB |
| `configs/integration/srs_suppressor_set.json` | the configuration that `scripts/research_sets.py --config` reads for it |
| `scripts/run_srs_suppressor.py` | the job: preflight, plan, approve, run, status |
| `src/ocudu_cuda_isac/evaluation/srs_suppressor.py` | the checker of the study, of a row and of a pair |
| `src/ocudu_cuda_isac/episodes/srs_suppressor.py` | the probe, the members, the floor and the truth |
| `baselines/aerial_isac_sdk/members_trace.py` | the trace writer in `isac-sdk`: each member a UE of its own |
| `baselines/aerial_isac_sdk/suppressor_preflight.py` | the preflight in `isac-sdk` |
| `baselines/aerial_isac_sdk/suppressor_vectors.py` | the unit vectors in `isac-sdk` |
| `tests/integration/srs_suppressor.py` | the driver of the gate, modes `probe` and `suppressor` |

The three files `checkpoint.json`, `set_approval.json` and `approval.json` are written on the
host and committed with the step. The weights lie below `build/aerial-isac-neural-mti/`, in no
commit.

One existing file is edited: `src/ocudu_cuda_isac/episodes/cell.py` gains the constant
`ADDENDUM_CELLS`, and a profile loads under a name of `CELLS` or of it. `CELLS`, the registry
and every loop over the two cells are what they were.

## The order

```
make baseline-env                                   # only where isac-sdk is not made on the host
python scripts/run_srs_suppressor.py preflight      # the checkpoint and the cell; writes checkpoint.json
make check-i19                                      # the quick check; writes cost.json and set_budget.json
python scripts/run_srs_suppressor.py approve --cost RUN/srs_suppressor/cost.json \
    --set-budget RUN/srs_suppressor/set_budget.json --by "NAME"
git add experiments/infocom_ws/addendum/suppressor && git commit
python scripts/run_srs_suppressor.py run --cost RUN/srs_suppressor/cost.json     # the job; resumes
make accept-i19
```

`RUN` is the directory that `make check-i19` names, `results/runs/i19-check-<host>-<time>`.

The preflight fetches the weights by `download_weights()` of the pin. Where the host does not
reach the repository of the weights, the file that the pinned source names is put at
`build/aerial-isac-neural-mti/neural_mti_v0.1.0.pt` by hand and the preflight is run again: its
SHA-256 is held either way. Where the checkpoint states another cell than the profile, the
preflight says so with both values and writes nothing into the tree: the checkpoint decides, and
the profile is written from it.

The first stage of the job is the trace of the set. It uses the CPU alone, holds no lock, and
can be stopped and started again. It is the same trace as
`python scripts/research_sets.py --config configs/integration/srs_suppressor_set.json trace`,
and a set that is traced already is kept as it is. Every later stage holds the host by rule G5.

## Beside a run of I-18

The plan hash of I-18 binds its own study, the pins, the protocol and the kept directory of its
set. This step edits none of them, and it adds no file that a tool of I-18 reads.

- A run of I-18 on this host that refuses a tree with changes that are in no commit is started
  after this step is committed, or before its patch is applied.
- The stages of this job that hold the lock of rule G5 wait for a run that holds it, and a run
  of I-18 on this host waits for them.
- The trace of the set takes no lock, and it uses every core. A timed pair of another step is
  not run beside it.

## Two things that differ from a first reading of the card

**The planned cells of F15 are no file of the tree.** The card names them, and the tool of the
addendum, `scripts/ws_addendum.py`, which I-18 builds, reserves the path
`experiments/infocom_ws/addendum/suppressor/cells.jsonl` for them. That tool hands every line of
a cell list to the sealed checker of a cell, which holds a cell to the two entries of the axis
`cell` and to the fourteen families of the protocol: a list of F15 at `sdk_100mhz` in that place
is refused there, and with it the plan of the addendum and the unit gate of I-18. The card says
that this step edits neither the lists nor the tool of the addendum. So the eight lines are
formed and checked by the module of this step, `srs_suppressor.cell_lines`, and written by the
job into its own directory, `cells.jsonl`, which the gate copies into its run. I-20 extends the
tool and sets them into the lists.

**The stage of I-07 is called with its group in a constant.** The card asks that a function
which is closed over the two cells gain an argument whose default is the present value. The
functions that this step calls, `source_stage.stage_fixture` and `source_stage.stage_replay`,
take the cell as an argument already. What they close over is the groups, in the constant
`ROLES` of their two modules, and the launches of a part, in `LAUNCHES`, which the collection of
the campaign set in the same way. This step sets both for the length of its stage and restores
them, so that no file of I-07 or of I-08 is edited while I-18 runs. A unit holds that the
constants are what they were when the stage has returned, and that the studies of I-07 and of
I-08 have the hashes that the tree names them by.

## What the host that built the step could not show

The step was built on a host without a GPU, without the simulation environment and without the
native tool of I-07. There:

- The real checkpoint was not read: the repository of the weights was not reachable. The
  preflight, the trace writer and the measured application of the pinned SDK were run on the
  CPU with a stand-in network of the SDK's own class, untrained. So the cell profile is written
  from the numerology that the pinned source states for v0.1.0, and the preflight on the host
  is the first comparison with what the checkpoint itself holds.
- The quick job was run end to end with the real SDK on the CPU, on a probe that the tracer
  double of I-03 traced and that the double of the native tool replayed. Its counts are those of
  doubles and of an untrained network and mean nothing.
- `aerial-isac detect-simulated` was not run: the environment is installed with the extra
  `measured`, as I-08 made it, and the example of the release is traced by the ray tracer of the
  SDK. On such an environment the stage `example` is a blocked cell with the message, as the
  card allows.
- No time of this page is a measurement of the Spark. The cost of the job is the one that
  `make check-i19` writes there.

## What to read first in the record

`srs_suppressor.json` of the job, copied into the run of `make accept-i19`:

- `pairs`: for each condition and point the table of exact counts on the two decided intervals
  of an entry. The pair of record is that of `rx_drift` at `at_point`.
- `not_paired`: a pair whose arm does not meet the rule of its operating point within the
  declared search is here, with the reason, and is no pair.
- `floor.truth`: how many decided intervals hold a target whose path length changes inside the
  first Doppler cell of an interval, 0.827 m/s at this carrier, where a rank-1 SVD takes a mover
  out with the room. It is stated beside every count of the family.
- `rows[].made_of.history`: the decisions on the intervals that fill the history of the stage,
  by the count of their predecessors. They are in no count of a row.
