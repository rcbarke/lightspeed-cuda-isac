# The stage matrix: four receiver stages on one pilot support, two chains, and their rows

Implementation index I-06 of the [workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06), a lean pass of Sprint 6.7 (`domain_matrix`) for the hypotheses H1 and H2, with the cuSense-like CNN of Sprint 6.5 as its reference entry at both [cells](CELL_PROFILE.md). The step is built and is not accepted: this page holds its design, its records, the order of its run on the Spark and the readings of its card that the owner confirms. It adds modules and edits no accepted file.

```
make check-i06                              # unit modules, the plan, then the quick job at both cells and its cost
python scripts/stage_matrix.py plan         # what the job would run; launches nothing
python scripts/stage_matrix.py run          # the job itself, outside any gate; stop it and start it again at will
python scripts/stage_matrix.py status
make accept-i06                             # reads what the job left: every hash, every count, the rows and the pairs
```

## What the step answers, and what it does not

A sensing chain can read the uplink channel at four stages of the receiver. The step fits each chain on each stage and tests it on each stage, at each cell, so that the stage is the one factor of a comparison (family F1) and so is the stage a model was fitted on (family F2).

| Stage | What it is | Who can read it |
|---|---|---|
| `o0_reference` | `g H` on the pilot elements: the stored channel of the episode with the grid gain of the replay, without noise, storage or an estimator | The evaluator alone |
| `o1_grid` | The least squares that a sensor computes from the grid exported at ingress | A sensor behind an ingress tap |
| `o2_pilot_ls` | The pilot least squares of the observer, as its record holds it | A sensor behind the pilot stage |
| `o3_executed` | The receiver's own estimate | A sensor behind the receiver's estimator |

The step is a build acceptance. It reads the groups `training` and `validation` of [the research sets](RESEARCH_SETS.md) and nothing else: the protocol is a draft, and a read of `held_out` is refused ([rule 1](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study)). Every count of its matrix is a count of the validation windows on which its thresholds were frozen. The matrix therefore describes the build and is no result, and no line of the gate grades a detection count.

## One support, five arms

The four stages do not lie on one set of elements: the receiver's estimate holds every subcarrier of the allocation, the pilot stage the comb. A comparison of two stages on two supports would change two things. Every arm of a pair therefore reads the **pilot support**, the pilot elements of the grant, on which all four stages exist. The receiver's estimate is restricted to its pilot subcarriers there, widened from FP16 once, with nothing interpolated and nothing averaged.

The native core ingests the receiver's estimate on every subcarrier. That is a fifth arm, the **deployed entry** (`o3-deployed`): the artifact that the step exports and builds an engine for. It is an arm of no pair, and its row carries the role `deployed_entry`.

| Arm | Stage | Support | In a pair | Exported |
|---|---|---|---|---|
| `o0`, `o1`, `o2`, `o3` | The four stages | Pilot support | Yes | No |
| `o3-deployed` | `o3_executed` | Every subcarrier | No | Yes: ONNX, a TensorRT engine, the native core against the reference |

`src/ocudu_cuda_isac/episodes/stage_views.py` forms the stages. A stage is handed to the accepted streams as records in the layout of the observer, `ocudu_o2_comb_c64`, one per opportunity, with the header of the O2 record of that opportunity. The streams of both chains bind their input entry to that layout and to the stage code of the observer, so a view carries both, whatever stage it holds. The stage of a view is the name it is kept under, and a view is published on no ring. That is how one code path, the accepted one, windows all four stages.

## The control: an ingress tap exposes on the pilots what the pilot stage exposes

`o1_grid` is formed offline from the stored H, X and W of the entry: the grid by the arithmetic of the channel application of Sprint 2.3, in its order and precision, stored as the receiver stores it, and the least squares by the kernel of the observer of Sprint 3.1. Both are written for whole arrays in `stage_views.py`, and `tests/unit/test_stage_views.py` holds each against its scalar reference bit for bit. No replay keeps a grid.

The job compares `o1_grid` with `o2_pilot_ls` on every opportunity it replays, and the gate checks that no element lies beyond the declared tolerance (`tolerance.o1_o2` of the study, absolute 1e-9 and relative 4e-6) and that no validity bit differs. It states how many elements are bit-identical. The grid at ingress is 137,088 bytes per opportunity at `demo_20mhz` and 733,824 at `ota_100mhz`, against 19,584 and 104,832 for the comb: seven times the bytes for the same values on the pilots.

## Chains, budget and operating point

| Chain | Fitted by | Arms | Seeds |
|---|---|---|---|
| `cusense_like`, the CNN of [Sprint 3.5](CUSENSE_FRONTEND.md) | `scripts/train_cusense.py`, as accepted | Five | Three, the same for every arm |
| `delay_doppler`, the linear head of [Sprint 3.4](PRESENCE_HEAD.md) | `scripts/train_presence.py`, as accepted | Four | None: its fit is deterministic |

One budget per chain, declared once in `experiments/infocom_ws/matrix/matrix.json` and named by its hash in every artifact and every row. A window of both chains is the uplink slots of one TDD period, as the research sets declare it. Each set gives 5,760 training and 2,304 validation windows, of which 1,152 are validation negatives: they resolve the false-alarm target 0.01 of [rule 2](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study).

A threshold is frozen on the validation negatives of its own arm, after the whole chain. A model fitted on one stage and tested on another has the threshold of the stage it reads, computed on that stage's validation negatives. On the diagonal the threshold computed by the job equals the one the fit froze, within `tolerance.diagonal_logit`.

## The matrix, its rows and its pairs

For each cell and chain the matrix of trained stage by tested stage is whole on the pilot support: 16 rows per chain, and one more for the deployed entry, 33 per cell.

| Role of a row | Which rows | Count per cell |
|---|---|---|
| `F1` | The diagonal: a chain fitted and thresholded on the stage it reads | 8 |
| `F2` | The executed column of the CNN, fitted on `o0_reference` (`ideal`) or on `o2_pilot_ls` (`observation_matched`) | 2 |
| `exploratory` | Every other cell | 22 |
| `deployed_entry` | The CNN on every subcarrier of `o3_executed` | 1 |

The control of both families is the executed diagonal row. A pair is a row and that control: 6 pairs of F1 and 2 of F2 per cell. The 30 planned cells of the cell list that name I-06 in the families F1, F2, F3, F5 and F10 are each realized by one position of the matrix; the deployed entry serves the two runtimes of F5.

`src/ocudu_cuda_isac/evaluation/domain_matrix.py` is the checker, standard library only. It refuses, each with the row and the rule:

| Refused | Why |
|---|---|
| A pair whose members name other inputs: another noise seed, another allocation, another channel | A pair shares H, X and W. The refusal names the episode and what differs |
| Windows joined by their slot alone, and two windows of one arm under one key | Two scene pairs hold the same slot numbers. A window is joined by set, episode, member and period |
| A deployed predictor with a field derived from `o0_reference`, or one that reads it | The truth never reaches a deployed predictor |
| A threshold chosen on anything but validation negatives | A held-out entry never selects a threshold |
| A row of `o3_executed` that does not name the backend that produced it | The estimate exists only where the receiver executed |
| A pair on two budgets, two sets of seeds or two operating points | One factor between the arms of a pair |
| A matrix that is not whole | It names the missing cell |

A comparison states its coverage with its denominator: the windows that both arms scored, of the windows that the set holds for the group. A window that one arm alone scored is counted for that arm and is in no difference.

## The job: four stages per cell, resumable

The replay of two sets and 38 fits takes hours, and a gate does not. The step therefore runs in three parts, as I-03 did: a quick check that runs the smallest instance and writes the cost, the job outside any gate, and the gate, which reads what the job left.

`scripts/stage_matrix.py` runs the job. A stage ends with one record, a stage whose record exists is not run again, and nothing is overwritten: what an interrupted stage left is renamed with the suffix `.interrupted-N` and stays. The job directory is `results/runs/i06-matrix-<the first 16 digits of the plan hash>`, so a changed study is another plan and another directory. The tool holds the host by rule G5 of the guard while it launches.

| Stage | What it launches | Record |
|---|---|---|
| `replay` | `pilot_ls` on plans of version 3 with a consumer on each ring, at most 25 entries per run, through the functions of the accepted driver of Sprint 3.5; then the stages and the windows of every arm | `replay.json`, `split.json`, `windows.json`, `samples/` |
| `fit` | `scripts/train_cusense.py` 15 times and `scripts/train_presence.py` 4 times | `fits.json`, `fits/` |
| `export` | `scripts/native_core.py engine` on the deployed entry of the seed of record, `sense_host` on every validation archive against the reference, `sense_feed` and `sense_host` for the latency of the sensor alone | `runtime_parity.json`, `export/` |
| `score` | Nothing: every artifact on the validation windows of every stage of its support, with the arithmetic of its deployment on the CPU | `domain_matrix.json`, `model_registry.json`, `scores/` |

The replay resumes at the run of the receiver that was interrupted, the fits at the fit. The transmit grid of each grant comes from an accepted reference entry of the cell, the directory `episode_pair/reference_pair/store` of an accepted run: the tool takes the newest one under `results/runs/` whose grant records are those of the set, or the one named with `--reference-entry CELL=DIR`.

## Records

| File, per cell | Schema | Holds |
|---|---|---|
| `domain_matrix.json` | `domain-matrix/v1` | The rows (`domain-row/v1`), the pairs with their coverage, the inputs of both groups (`domain-inputs/v1`) by hash, the operating point, the control, the bytes each stage exports, the PUSCH service time and the tap time |
| `model_registry.json` | `model-registry/v1` | Every artifact with its seed, its threshold, the hash of its budget, of its settings and of its samples, and the engine of the deployed entry |
| `runtime_parity.json` | `ws-runtime-parity/v1` | The engine, the native core against the reference on the validation archives with the tolerance the core declares, the latency of the sensor alone, and the PUSCH service time with the tap on |
| `scores/<chain>/<arm>/<seed>.json` | `domain-scores/v1` | The logit of every validation window of every tested stage, so that a paired analysis reads windows and never a summary |

The gate copies the first three into its run directory, under the name of the cell. The service time and the latency at `ota_100mhz` are what I-15 reads.

## Gate

`experiments/infocom_ws/gates/i06.json`: three unit modules, no build, the driver `tests/integration/domain_matrix.py`. The gate holds the host, because the quick job launches the receiver. It builds nothing, deploys nothing and does not run the demonstration suite.

| | `make check-i06` | `make accept-i06` |
|---|---|---|
| Mode of the driver | `probe` | `matrix` |
| Launches | The quick job in the run directory: 6 training and 4 validation entries of each set, one seed, 3 epochs, one engine per cell | Nothing |
| Cases | `study`, `job`, `records`, `refusals`, `cost` | `study`, `job`, `records`, `refusals` |
| Writes | The records of the quick job and `cost.json`: the hours and the bytes of the job, scaled from what was measured | The three records of each cell |

The case `records` reads each cell again: every decode, the control, the windows, every artifact by its hash and every sample file, the matrix against its checker, every count again from the logits, the coverage of every pair, the registry and its engine file, the parity and what was recorded. The case `refusals` seeds the faults of the card into the rows of the run. The plan of the quick job is another plan than that of the job, so the two never share a directory.

## What a development host showed

A host without the receiver, without a GPU and without the sets, with NumPy and PyTorch on the CPU:

- The 55 unit cases of the three modules pass with none skipped. Among them, the two kernels of `stage_views.py` equal their scalar references bit for bit, and the checker refuses every fault of the card with its rule.
- On a stand-in of the receiver (`tests/unit/domain_matrix_double.py`, a grid of 4 blocks whose O2 records come from the scalar references), the code of the step runs as it is from the records on: the windows of every arm through the accepted streams, `o1_grid` bit-identical to `o2_pilot_ls` on 8,064 elements of 84 opportunities, the nine fits as processes of the accepted tools, the whole matrix with its 8 pairs, and the ten checks of the driver on what the job left. A changed logit, a changed sample file, a changed artifact, a control beyond its tolerance and a missing latency each fail their own check and no other.
- The driver resolves with `--plan` in both modes, and `python scripts/demo_guard.py static` passes.

What it could not show: every launch of the stages `replay` and `export`, which is the patched receiver with its two rings at both cells, the engine and the native core; the reading of the traced sets and of the plans of a capture; the sizes at `ota_100mhz`; and every time. Each ends on the Spark as a passed check or as a failed one with its reason, or stops the job with the log it names.

## Readings of the card, to confirm

`experiments/infocom_ws/matrix/matrix.json` lists them under `readings`.

1. **Support.** Pairs on the pilot support, and the receiver's estimate on every subcarrier as a fifth arm that is exported and is in no pair. The alternative, the diagonal row of `o3_executed` on every subcarrier, would change the support with the stage.
2. **`o0_reference` is `g H`** on the pilot elements, in the units of the other stages.
3. **`o1_grid` is formed offline** from H, X and W, and no replay keeps a grid. The control is taken on every opportunity.
4. **The window of the delay-Doppler branch is one TDD period**, as the approved budget of I-03 counts it. Its six samples span about 1.4 ms, so the Doppler of a walker is not resolved inside a window and nothing moves in it: static removal by the window mean would leave noise alone, and nothing at all of a target-absent window of `o0_reference`. The static step is therefore `none`, and the head reads the delay profile of the window. A window of eight periods, as Sprint 3.4 accepted it, restores the Doppler axis, gives 144 validation negatives and resolves 0.035. This reading decides what the delay-Doppler rows can show, and is the one to look at first.
5. **A cell off the diagonal is thresholded on the stage it reads.**
6. **Budget.** The architecture, the loss and the optimizer of Sprint 3.5 with 100 epochs for every arm and seed. The quick check writes what that costs before the job is started.
7. **Export.** The deployed entry of the seed of record alone is exported and built. Parity and the latency are read on validation archives.
8. **Groups.** Training and validation alone, so the matrix is no result.

## Left to the twin, and to later steps

The Transformer, the FP16 export, the encoders fitted on SRS and the graded rows of the further chain families stay in the twin. The paired analysis of the rows on `held_out`, with its intervals, is read under the frozen protocol and is no part of this step: the logits of every window are kept so that it reads windows. I-07 and I-09 fit the other sources on the tool of this step.

## Where to start when the gate fails

| Line | Look at |
|---|---|
| `job probe` or a stopped job | `job.log` and the file the message names. A replay: `records/<run>/native.log` and `consumer-o2.log`, `consumer-o3.log`. A fit: `fits/<chain>/<arm>/<seed>.log`. The engine: `export/engine.log` |
| No reference entry binds the transmit grids | Name it: `--reference-entry CELL=DIR`, as `--driver-args` of the gate |
| `control` | `replay.json`, `control.found`: the count beyond the tolerance and the largest difference. A difference means the grid formed offline is not the grid the receiver stored |
| `windows` | `replay.json`, `accounts`: the realization without a window and the last answer of its stream |
| `recount` | A score file or a row changed after the job wrote it |
| `parity` | `runtime_parity.json`, `captures.<run>.problems` |
| `recorded` | `runtime_parity.json`, `latency.problem`, and `export/live/native.log` |
