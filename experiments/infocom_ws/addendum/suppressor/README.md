# The learned suppressor of the released SRS chain (implementation index I-19)

A step of the review addendum to protocol W version 1. Its card is
[I-19 of the plan](../../../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-19). This page is the handoff
of the step: what it added, the order in which it is run, and what the host that built it could
not show. It is written beside the study and not into the plan, because the patches of I-18,
which was in flight when this step was built, append to the plan.

**Accepted on the Spark on 2026-12-18 (UTC), as a build acceptance and ahead of I-18:**
[the accepted run](#the-accepted-run), with its rows, the two diagnostics behind it, the notes
for NVIDIA and what is not known. Until I-20 writes the page of the addendum under
`docs/interfaces/`, this page holds the tables of the step.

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
- No time of this section is a measurement of the Spark. The cost of the job is the one that
  `make check-i19` writes there.

Each of these was answered on the Spark:
[what it showed](#what-the-spark-showed-that-the-build-host-could-not).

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

## The accepted run

`make accept-i19` passed on `spark-ecf8` on 2026-12-18 (UTC) at commit `020b913`, run
`i19-spark-ecf8-20261218T022529Z`, as a build acceptance, in 29 s: 51 PASS, 28 NOTE and no FAIL,
99 unit cases of five modules with none skipped, 6 of 6 cases and 39 of 39 checks of the driver,
hardware gate closed. The gate launched one process of `isac-sdk`, read what the job left, formed
12,800 decisions again from the results documents of the SDK and ran neither suite. Nothing is
graded, and no count below is a result: the entries are validation entries, and the held-out
entries of the set are read once, by I-20, behind the freeze of the addendum.

The step was accepted ahead of I-18, whose fits were running on the station that night. The plan
builds the two side by side: each starts from accepted steps of the workshop paper and from
nothing of the other, and they share no file. Stage R1 ends when I-18 is accepted.

| Act | Run or commit | Result |
| --- | --- | --- |
| The preflight | `run_srs_suppressor.py preflight`, 2026-12-17T22:47:04Z | the weights fetched by the function of the pin and held to the SHA-256 that the pinned source names; the cell is the one that the checkpoint states; `checkpoint.json` `7dadacccf6f3a2e8` |
| The quick check | `i19-check-spark-ecf8-20261217T224725Z` | passed on its first start: 7 of 7 cases, 41 of 41 checks; a cost of 3.7 h and 256 GB, with 2,280 GB free |
| The first commit of the step | `91d9ff0` | the delivered patch and `checkpoint.json` |
| The approvals | by Ryan Barker, 2026-12-17T23:09:27Z | the plan of the set `5cf6bb43cdff4402` and the cost of the job under the binding `e68ab9af80297695` |
| The job | `results/runs/i19-suppressor-ca5b6a5a68c9104d`, at commit `7485742`, 2026-12-17T23:11:14Z to 2026-12-18T02:20:18Z | ran once, on a committed tree, in 3 h 9 min: the trace of the set 2 h 42 min on the CPU without a lock, the ten stages under the lock 26 min |
| The correction | commit `020b913` | [one fault of the delivered patch](#a-fault-of-the-delivered-patch-corrected-before-the-gate), in two files and in no input of the plan hash |
| The gate | `i19-spark-ecf8-20261218T022529Z`, at commit `020b913` | BUILD ACCEPTED |

The job was created one commit before the commit of the gate, and the gate says so in a NOTE
line (rule 27 of the testing page). What the gate formed again, it formed at its own commit, with
no decision that differs. Whether `7485742` and `020b913` differ by the correction alone is one
comparison that no gate makes and that is not recorded here:
`git diff --stat 7485742 020b913` names it.

### What the Spark showed that the build host could not

- **The real checkpoint.** `neural_mti.pt` of `nvidia/aerial-isac-neural-mti` at `v0.1.0`,
  5,433,589 bytes, SHA-256 `ada7014720d718f8a917bad3099cbcfd072a497d84c9a71979af9a54f89d9d4b`,
  which is the one that the pinned source names. It states 3.62499 GHz, 400 occasions a second,
  intervals of 40 occasions every 50th occasion, SRS configuration 61 on comb 2 and four
  antennas: the profile `sdk_100mhz` as it was written, with nothing to correct. It holds
  1,351,841 parameters and a map of 128 by 107 cells, a velocity bin of 0.1292 m/s and a range
  bin of 0.610 m, and it reads eight preceding intervals.
- **The refusals of the two cells of protocol W,** in the words of the SDK. `demo_20mhz`:
  `ValueError: RD chain differs from the one neural_mti_v0.1.0.pt was trained on:
  fft_size_delay=1024 (trained 4096)`. `ota_100mhz`: `ValueError: velocity bin [m/s] is 0.06692
  in the checkpoint's units, trained on 0.1292; the run's slot rate, carrier or FFT sizes differ
  from the network's`. No row of version 1 can hold the suppressor.
- **The ray tracer and the native tool of I-07 at the new cell,** the pattern `DDDSU` with an
  occasion in slot 4 of every period of five slots: 62,720 of 62,720 validation occasions
  replayed, none dropped by either backend in what was kept, and the offline control differs on
  0 of 821,882,880 elements of the grid and on 0 of 409,436,160 of the least squares.
- **A GPU.** Every run of the SDK was on `cuda`, the GB10, with torch 2.13.0+cu130 and CUDA
  13.0 on Python 3.12.3. The environment is the pin file for file, 76 imported files and 330
  files of the export with none that differs, and the SDK's own tests passed in it: 1,867 with
  none failed and 45 skipped.
- **`detect-simulated`.** The release on its own example is a blocked cell, as expected:
  `ModuleNotFoundError: No module named 'mitsuba'`. The package of the pin puts the ray tracer
  in its extra `rt`, and `isac-sdk` is installed with the extra `measured`, as I-08 made it.
- **The cost.** 3.7 h written by the quick check and 3 h 9 min measured. The trace ran at the
  0.184 s an opportunity that the probe had measured. The stages under the lock took 26 min
  where 1.04 h was written, which is the upper estimate that the check says it is.

### The set, the occasions and the traces

- **The set.** `ws_srs_sdk_100`, manifest `0da718df71cda90f`, in `data/episodes/ws_srs_sdk_100`:
  108 pairs, of which 64 are validation entries, 32 held-out, 10 training and 2 reserve; 52,920
  opportunities; 233.00 GB in 432 files, each verified by its hash in 56 s. Traced on the CPU of
  the Spark in 2 h 42 min under the approved plan `5cf6bb43cdff4402`. This step read its
  validation entries and no other.
- **The occasions.** By the stage of I-07, called as functions on the group `validation` alone:
  64 entries of 490 occasions, both members. One launch, the first of the part `validation-007`,
  ended with no estimate of the device, 1,960 occasions dropped by the backend `cuda` and none
  by `host`; it was set aside and made again, as the collection did, and is counted in the
  record (rules 33 and 49 of the testing page). No occasion of what was kept takes its time of
  arrival from the other backend.
- **The export.** By the adapter of I-08: 62,720 occasions of 128 members, each member the whole
  of its entry, uniform in time. The least squares formed again differs on 0 of 409,436,160
  elements. The one scale of the cell is 1.0015.
- **The traces.** Four, each 1.65 GB with 31,360 records of 64 members on 64 links: no link
  holds two members. The SDK's reader returned what its writer wrote within 0.87 of the rounding
  of half precision under `as_estimated` and within 0.98 under `rx_drift`. Under `rx_drift` the
  function `aerial_isac.pipeline.impairments.impair_csi` of the pin was applied to the 40
  occasions of each interval apart, with the values of `neural-mti-sim.json` of the pin, a
  timing walk of 0.295 ns a slot, a phase walk of 2 degrees a slot and an offset of 5 Hz, under
  the seed 20261217: 25,600 occasions of a trace impaired, and the 5,760 between two intervals
  left as estimated.

### The rows of F15

On 128 decided intervals of a class, two of each of 64 validation entries, each with eight
predecessors of its own walk. Every row carries the label `addendum`. The rule of an operating
point is at most 5 alerts on the 128 decided validation negatives of its condition, found by the
search of I-08 between `cfar.pfa` 1e-15 and 1e-1. The points were frozen as `23ca2bfde6a6b4c4`
at 2026-12-18T02:16:04Z on the target-absent members alone, and every run that read a
target-present member began behind that record.

| Row | Arm | Condition | Point | `cfar.pfa` | Detected | Alerts |
| --- | --- | --- | --- | --- | --- | --- |
| `f15-sdk-svd-est-shipped` | `svd` | `as_estimated` | as shipped | 1e-12 | 105 of 128 | 0 of 128 |
| `f15-sdk-svd-est-point` | `svd` | `as_estimated` | at its point, 12 runs | 1.41e-02 | 124 of 128 | 5 of 128 |
| `x-sdk-svd-est-phase_none` | `svd`, control | `as_estimated` | at that point, `--phase-mode none` | 1.41e-02 | 124 of 128 | 5 of 128 |
| `f15-sdk-nmti-est-shipped` | `svd_neural_mti` | `as_estimated` | as shipped | 1e-12 | 0 of 128 | 0 of 128 |
| `f15-sdk-nmti-est-point` | `svd_neural_mti` | `as_estimated` | at its point, 2 runs | 1.00e-01, the upper bound | 0 of 128 | 0 of 128 |
| `x-sdk-nmti-est-phase_none` | `svd_neural_mti`, control | `as_estimated` | at that point, `--phase-mode none` | 1.00e-01 | 0 of 128 | 0 of 128 |
| `f15-sdk-svd-drift-shipped` | `svd` | `rx_drift` | as shipped | 1e-12 | 115 of 128 | 111 of 128, the rule not met |
| `f15-sdk-svd-drift-point` | `svd` | `rx_drift` | blocked | none within the search | | 105 of 128 at 1e-15, the lower bound |
| `f15-sdk-nmti-drift-shipped` | `svd_neural_mti` | `rx_drift` | as shipped | 1e-12 | 0 of 128 | 0 of 128 |
| `f15-sdk-nmti-drift-point` | `svd_neural_mti` | `rx_drift` | at its point, 2 runs | 1.00e-01, the upper bound | 0 of 128 | 0 of 128 |
| `x-sdk-nmti-drift-phase_none` | `svd_neural_mti`, control | `rx_drift` | at that point, `--phase-mode none` | 1.00e-01 | 0 of 128 | 0 of 128 |
| `x-sdk-oracle` | the floor of the stored channel | | | | 128 of 128 | 0 of 128 |

No interval was skipped by the SDK in any row. Twelve rows, one of them blocked. A control runs
at a frozen point that is decided, so `svd` under `rx_drift` has none.

By noise level, detected and alerts of the decided intervals at 10, 20 and 30 dB:

| Row | 10 dB | 20 dB | 30 dB |
| --- | --- | --- | --- |
| `f15-sdk-svd-est-shipped` | 22 of 42, 0 of 42 | 41 of 44, 0 of 44 | 42 of 42, 0 of 42 |
| `f15-sdk-svd-est-point` | 41 of 42, 1 of 42 | 41 of 44, 1 of 44 | 42 of 42, 3 of 42 |
| `f15-sdk-svd-drift-shipped` | 39 of 42, 30 of 42 | 37 of 44, 41 of 44 | 39 of 42, 40 of 42 |
| every row of `svd_neural_mti` | 0 of 42, 0 of 42 | 0 of 44, 0 of 44 | 0 of 42, 0 of 42 |

The eight intervals of an entry that fill the history are in no count of a row and are stated
apart, by the count of their predecessors, 0 to 7, on 64 intervals of a class each. `svd` at its
point under `as_estimated` detects 62 to 64 of 64 and alerts on 0 to 4 of 64. Every row of
`svd_neural_mti` holds 0 of 64 and 0 of 64 at every count.

### The pairs

Exact counts on the decided intervals, the first arm `svd_neural_mti` and the second `svd`:

| Pair | Class | Both | Network only | `svd` only | Neither |
| --- | --- | --- | --- | --- | --- |
| `as_estimated`, as shipped | target present | 0 | 0 | 105 | 23 |
| | target absent | 0 | 0 | 0 | 128 |
| `as_estimated`, at point | target present | 0 | 0 | 124 | 4 |
| | target absent | 0 | 0 | 5 | 123 |
| `rx_drift`, as shipped | target present | 0 | 0 | 115 | 13 |
| | target absent | 0 | 0 | 111 | 17 |
| `rx_drift`, at point: the pair of record | refused | | | | |

Three pairs pass the pair checker. The pair of record is refused with its reason: the row
`f15-sdk-svd-drift-point` is blocked and is the arm of no pair, since at `cfar.pfa` 1e-15, the
lower bound of the declared search, 105 of 128 decided validation negatives alert and 5 are
allowed.

### The floor, and where the truth lies

The stored channel on the comb, with the window mean removed, holds moving power in 128 of 128
target-present decided intervals and in none of the target-absent ones. The path length of the
target changes inside the first Doppler cell of an interval, 0.827 m/s at this carrier, in 114 of
128 decided intervals and inside the second in 14: 0.18 cells in the median and 1.48 at most.
A rank-1 SVD was expected to take such a mover out with the room. On the Spark the chain without
the network detects 105 to 124 of them all the same.

### The time of an interval

As the SDK states it, `aerial-isac detect-realtime` without pacing on the trace of the negatives
under `rx_drift`, 640 intervals for each arm, on the GB10, beside no latency of this project:

| Arm | Median | 99th percentile | Largest |
| --- | --- | --- | --- |
| `svd` | 9.55 ms | 10.73 ms | 38.70 ms |
| `svd_neural_mti` | 13.39 ms | 17.23 ms | 20.18 ms |

### What the rows say, and what they do not

1. **On the estimates as they are, the released chain without the network detects the walkers
   of the room.** 105 of 128 with no alert at its shipped threshold, 20 of its 23 misses at
   10 dB, and 124 of 128 with 5 alerts at its own point. The control without the phase
   compensation decides as the arm does on every interval.
2. **Under the impairments of the file of the pin, that chain holds no operating point at this
   cell.** It alerts on 111 of 128 target-absent intervals as shipped and on 105 at the lowest
   threshold of the search.
3. **With the checkpoint, the released chain reports no observation at all.** No target-present
   and no target-absent interval holds one, under either condition, as shipped and at
   `cfar.pfa` 0.1, with and without the phase compensation, and at every length of the history.
   It removes the alerts of point 2 and every detection with them, so no threshold of the search
   trades one for the other.
4. **That is a statement about checkpoint v0.1.0 in the measured detection chain of the pin,**
   at the cell that it was trained for, on validation walkers of this room and, provisionally,
   on synthetic movers of the SDK's own generator ([below](#two-diagnostics-outside-the-tree-provisional)).
   It is no statement about the network on its training path, on its own example, on captures
   or at another numerology.

## A fault of the delivered patch, corrected before the gate

The preflight named its work directory by the second, below `build/suppressor-preflight/` of the
checkout. Two things followed. The driver unit module calls the preflight three times on
doubles, so every run of that module left three directories in the tree of the host, among those
of the real preflight. And two calls within one second met in one directory, where the second
raised `FileExistsError`: a unit case that fails by the clock. It did not fire in the runs of the
Spark. It was found when a diagnostic took the newest request below that directory and read one
of the doubles.

The correction, commit `020b913` on the Spark, gives every preflight a new directory by
`tempfile.mkdtemp`, beside the weights that the study names,
`build/aerial-isac-neural-mti/preflight/`, and a unit case now makes three preflights back to
back and holds that none wrote below the checkout. Two files changed,
`scripts/run_srs_suppressor.py` and `tests/unit/test_srs_suppressor_driver.py`. No input of the
plan hash changed, so the plan `ca5b6a5a68c9104d`, the cost and both approvals stood, and the
job, which had started before the correction, was not run again.

## Two diagnostics outside the tree, provisional

Both were run by the owner on the Spark on 2026-12-18 (UTC), by hand, with the real checkpoint
on the GPU, in `isac-sdk`. Neither is a tool of the tree, and no gate has produced their figures:
by rule 20 of the testing page they are provisional wherever they are named, until a step under
a gate forms them again. Each changed one thing against the preflight, whose own answer is a
line of the gate: on three intervals of a synthetic trace of the cell, written by the adapter of
this step through the SDK's writer, the chain holds 3 observations without the network and 0
with it, as written and under the impairments.

**The history.** The synthetic target of the preflight, a direct path of 12 m and a target path
of 30 m at -1.2 m/s, on ten intervals in place of three, so that the last two hold eight
predecessors. Observations in the intervals 0 to 9:

| Run | Observations |
| --- | --- |
| the network, as written | 0 0 0 0 0 0 0 0 0 0 |
| the network, under `rx_drift` | 0 0 0 0 0 0 0 0 0 0 |
| without the network | 1 1 1 1 1 1 1 1 1 1 |

A short history is not the reason for the zeros.

**The writer.** The SDK's own generator, `aerial-isac generate-trace --source synth`, at the
numerology of the checkpoint, with a UE map beside the trace, through `aerial-isac
detect-measured` with and without the network. No code of this step is in it. Three targets: one
like that of the preflight, the default of the generator, and a fast one.

| Target | Without the network, stage off | With the network, stage ran |
| --- | --- | --- |
| like that of the preflight | 1 1 1 1 1 1 1 1 1 1 | 0 0 0 0 0 0 0 0 0 0 |
| the default of the generator | 1 1 1 1 1 1 1 1 1 1 | 0 0 0 0 0 0 0 0 0 0 |
| fast | 1 1 1 1 1 1 1 1 1 1 | 0 0 0 0 0 0 0 0 0 0 |

The trace writer of this step is not the reason either. One thing was read at the pin for it and
is worth keeping: the measured application names the UE of a record through `ue_map.csv` beside
the trace, with the columns `rnti,imsi,t_start,t_end` and the RNTI in hexadecimal, so 17921 is
written `4601`. Without the map the application says that a record names no IMSI, and with a
decimal RNTI that no attach of its UE map held the RNTI then.

**What was not kept.** The first diagnostic was run while the job was in its stage `occasions`,
which holds the host by rule G5, and a tool outside the tree asks for no lock. In that stage one
launch ended with no estimate of the device and was made again. Whether the diagnostic caused it
is not known and cannot be told afterwards. Its first form also read the wrong request and
fetched the weights a second time into a directory of the unit doubles, which is no file of the
tree.

## Notes for NVIDIA

What is asked, in the order in which an answer would change the addendum:

1. **Is `aerial-isac detect-measured` with `--neural-mti` and checkpoint v0.1.0 expected to
   report observations?** At the numerology of the checkpoint, on a trace that
   `aerial-isac generate-trace --source synth` wrote, on ten intervals of 40 slots with the
   detection file that the pin ships for the suppressor, the chain reports one observation in
   every interval with `--no-neural-mti` and none with the checkpoint, on a GB10 with torch
   2.13.0+cu130, the results naming the stage as run. The same holds on 128 intervals of a
   class of a ray-traced room at `cfar.pfa` 1e-12 and 0.1.
2. **Which path do the reported results of v0.1.0 describe, and is a checkpoint for the
   detection chain planned?** The page of the suppressor says that the training export and the
   detection chain render maps differently, that `check_chain` does not flag the difference,
   that the reported results describe the training path and that a shared path is planned. The
   record of the checkpoint holds a trained chain with the antennas combined by the mean of
   their magnitudes, a timing alignment by the median of a window, a phase gate and a crop at
   65 m; a run of the measured application printed a timing correction per slot and no gate,
   and the page says that it combines the antennas by summed power.
3. **What does the release report on its own example,** the walk in the parking lot by
   `aerial-isac detect-simulated`, with and without the network, on a GB10? Here it is a
   blocked cell, and its numbers would say whether this host reproduces the reference of the
   page.
4. **Is there an output of the stage that shows the map behind the network** without a plot, so
   that a blank map, values that are no numbers and a level under the threshold can be told
   apart?
5. **Is the file `neural-mti-sim.json` meant for the measured application as well?** Its
   impairments, applied by `impair_csi` to the estimates of a ray-traced room at 0.295 ns,
   2 degrees and 5 Hz, leave the chain without the network with alerts on 105 of 128
   target-absent intervals at `cfar.pfa` 1e-15.

What can be handed over with the question: `srs_suppressor.json` of the accepted run, which holds
every command line in full, the effective configuration that the SDK printed for each run and
the hashes of the files of the pin; `checkpoint.json`; and the commands of the second diagnostic,
which use the SDK alone.

## Not known

- **Why the chain with the checkpoint reports nothing.** No run looked at the map behind the
  network: every run set `--no-plot`. A blank map, values that are no numbers and a level under
  the threshold would each give these counts.
- **Whether the release reports on its own example as its page states, on this host.** The
  example is a blocked cell. The package of the pin names its extra `rt` for the ray tracer. No
  environment with that extra was made, and whether it installs and traces on this host is not
  shown: the generator of the pin says of its ray-traced source that its dependencies are for
  x86 alone, while the environment `isac` of this project traces with Sionna RT on this host.
- **Whether the first diagnostic caused the launch that was set aside.**
- **Whether the commit of the job and the commit of the gate differ by the correction alone.**
- **Anything of the held-out entries.** None was read.

## What I-20 takes from this step

- **The planned cells.** `cells.jsonl` of the job, eight lines `ws-addendum-cell/v1`, SHA-256
  `2b2f6fd62496b740`, copied into the run of the gate. I-20 extends the tool of the addendum so
  that it checks a line of F15 at the third cell, and sets them into the lists.
- **The frozen points,** record `23ca2bfde6a6b4c4`: `svd` under `as_estimated` at 1.41e-02,
  `svd_neural_mti` at 1.00e-01 under both conditions, and `svd` under `rx_drift` blocked. They
  are frozen in the record of the addendum as they are, and nothing is searched again.
- **A comparison with a blocked arm.** The fourth comparison of the plan, `svd_neural_mti`
  against `svd` under `rx_drift` at the points of their own, has no second arm. It is frozen as
  blocked with what the run showed, and the pair as shipped under that condition stands beside
  it.
- **The held-out entries.** 32 entries, 64 decided intervals of a class. The module of this step
  refuses the group `held_out` without the frozen record
  `experiments/infocom_ws/addendum/addendum.json`, so the unit `neuralmti-100` calls the
  functions of this job behind that record and adds no second path.
- **Three decisions that are the owner's before the freeze,** and for none of which a step
  waits: whether the release is run on its own example in an environment with the extra `rt`,
  which is the one reference that is missing; whether the questions above go to NVIDIA first;
  and whether a checkpoint is adapted by the tools of the pin, as the card describes.
