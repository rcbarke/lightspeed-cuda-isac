# The stage matrix: four receiver stages on one pilot support, two chains, and their rows

Implementation index I-06 of the [workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06), a lean pass of Sprint 6.7 (`domain_matrix`) for the hypotheses H1 and H2, with the cuSense-like CNN of Sprint 6.5 as its reference entry at both [cells](CELL_PROFILE.md). The step was **accepted on 2026-12-11 (UTC) as a build acceptance**: [the accepted run](#accepted-run) holds its figures and [what the run found](#found-by-the-run-and-open) what stays open. This page holds its design, its records, the order of its run on the Spark and the readings of its card, which the owner confirmed. It adds modules and edits no accepted file.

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

The replay of two sets and 38 fits takes about two hours on the Spark, and a gate does not. The step therefore runs in three parts, as I-03 did: a quick check that runs the smallest instance and writes the cost, the job outside any gate, and the gate, which reads what the job left.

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
| Writes | The records of the quick job and `cost.json`: the hours and the bytes of the job, scaled from what was measured. [The hours are not to be used](#found-by-the-run-and-open) | The three records of each cell |
| Time on the Spark | 3 min | 23 s |

The case `records` reads each cell again: every decode, the control, the windows, every artifact by its hash and every sample file, the matrix against its checker, every count again from the logits, the coverage of every pair, the registry and its engine file, the parity and what was recorded. The case `refusals` seeds the faults of the card into the rows of the run. The plan of the quick job is another plan than that of the job, so the two never share a directory.

## Accepted run

Accepted on 2026-12-11 (UTC) as a build acceptance. `make accept-i06` passed on `spark-ecf8` at commit `f17adf4`, run `i06-spark-ecf8-20261211T010628Z`: 46 PASS, 5 NOTE and no FAIL, 65 unit cases with none skipped, 4 of 4 cases and 34 of 34 checks of the driver, hardware gate closed. The gate launched nothing. It read the job of the plan `dc4bc8fc82e64f67`, which the study file `5c624e35fa6e6a65` and the two set manifests fix, and it did not run the demonstration suite, which it named as owed in a `NOTE` line.

| Run | What ran | Began (UTC) | Took |
|---|---|---|---|
| Quick check `i06-check-spark-ecf8-20261210T222404Z` | 5 of 5 cases and 35 of 35 checks: the quick job at both cells, plan `b0450e27014faf4d`, on the applied patch | 2026-12-10 22:24:04 | 3 min |
| Job `results/runs/i06-matrix-dc4bc8fc82e64f67` | The four stages at both cells, at commit `f17adf4`, started once and never stopped | 2026-12-10 22:27:49 | About 2 h 2 min |
| Gate `i06-spark-ecf8-20261211T010628Z` | Every record of the job read again | 2026-12-11 01:06:28 | 23 s to the end of its driver, of which 17 s are the unit modules |

Nothing below is a result. Every count is a count of the validation windows on which the thresholds were frozen, and no line of the gate grades one.

### The job, stage by stage

| Stage | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| `replay`: 21 runs of the receiver, at most 25 entries and one grid gain each, then the windows of every arm | 5 min 16 s | 17 min 7 s |
| `fit`: 15 fits of the CNN and 4 linear heads | 13 min 35 s. A fit on the pilots took 44 to 58 s and one of the deployed entry 78 to 80 s | 67 min 23 s. A fit on the pilots took 3 min 38 s to 4 min 5 s and one of the deployed entry 6 min 52 s to 7 min 13 s |
| `export`: one engine, parity on six validation archives, the latency run | 24 s | 56 s |
| `score`: 117,504 windows of the CNN, one at a time on the CPU, and the 16 pairings of the linear head | 2 min 19 s | 14 min 31 s |
| The cell | 21.6 min | 100.0 min |

The end of a stage is taken from the records it left: the stage times of `replay` and `score`, the time each artifact was frozen and the time of the parity record. The size of the job directory was not measured.

### The replay and the control

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Set | `ws_pusch_20`, `ed72b1e43e01455e` | `ws_pusch_100`, `ec895c5121a75d77` |
| Entries read | 360 training and 144 validation | 360 training and 144 validation |
| Decodes that gave their bytes, host path and resident CUDA path | 48,384 of 48,384 | 48,384 of 48,384 |
| Transmit grids, found without an option | `results/runs/s22-spark-ecf8-20261121T202119Z/episode_pair/reference_pair/store` | `results/runs/i02-spark-ecf8-20261210T004933Z/cell_profiles/stages/episode_pair/reference_pair/store` |
| `o1_grid` against `o2_pilot_ls`, elements that are bit-identical | 59,222,016 of 59,222,016 on 24,192 opportunities | 317,011,968 of 317,011,968 on 24,192 opportunities |
| Validity bits that differ, largest difference | 0, 0 | 0, 0 |
| Windows, the same in every arm of both chains | 5,760 of 5,760 training, 2,304 of 2,304 validation | 5,760 of 5,760 training, 2,304 of 2,304 validation |
| Payload of a record of O2 and of O3, bytes | 19,584 and 19,584 | 104,832 and 104,832 |
| Steps the receiver reports for its estimate | `pilot_ls`, `frequency_interpolation`, `smoothing`, on the path `resident` of the backend `cuda` | The same |

The control holds without its tolerance: the grid that the step forms offline from H, X and W is the grid the receiver stored, and its least squares is the record of the observer, bit for bit, on 376 million elements.

### The fits and the registry

19 artifacts per cell, each verified by its hash at the gate. Every threshold was frozen on the 1,152 validation negatives of its own arm at the target 0.01, which they resolve: 11 negatives may lie above it. The draft of the protocol, `experiments/infocom_ws/protocol.json`, now holds the 38 artifacts with their thresholds and the two engines of the Spark, by hash.

| Deployed entry of the seed of record | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Artifact | `ws-20-cnn-o3-deployed-s20261213`, `4e021041bcc5b5a4` | `ws-100-cnn-o3-deployed-s20261213`, `353a0d14e1fe89ea` |
| Engine, TensorRT 11.5.0.63, FP32, on the NVIDIA GB10 | `2d4969666f806215`, input `[1, 4, 612]`, 9,703,236 bytes, built in 1.8 s | `b0238a7aab6d603f`, input `[1, 4, 3276]`, 9,717,948 bytes, built in 1.7 s |

### The matrix of the cuSense-like chain

Target-present validation windows above the threshold, of 1,152, as least, median and most of the three seeds. Every row but those tested on `o0_reference` lets 11 of 1,152 target-absent windows through, by its rule. The target-absent windows of `o0_reference` hold no noise and tie, so none lies above their threshold.

| Row | Role | `demo_20mhz`: detected | AUC, least | `ota_100mhz`: detected | AUC, least |
|---|---|---|---|---|---|
| `o0` on `o0` | F1 | 922, 1,152, 1,152 | 0.932 | 1,151, 1,152, 1,152 | 0.9997 |
| `o1` on `o1` | F1 | 1,116, 1,128, 1,128 | 0.995 | 1,152, 1,152, 1,152 | 1.000 |
| `o2` on `o2` | F1 | 1,109, 1,137, 1,145 | 0.995 | 1,150, 1,152, 1,152 | 0.9997 |
| `o3` on `o3` | F1, the control of both families | 1,103, 1,119, 1,120 | 0.991 | 1,146, 1,152, 1,152 | 0.9991 |
| `o0` on `o3`, `ideal` | F2 | 791, 1,025, 1,053 | 0.921 | 1,148, 1,149, 1,152 | 0.9997 |
| `o2` on `o3`, `observation_matched` | F2 | 1,072, 1,134, 1,135 | 0.992 | 1,149, 1,152, 1,152 | 0.9994 |
| `o3-deployed`, every subcarrier | Deployed entry | 1,137, 1,139, 1,139 | 0.998 | 1,151, 1,152, 1,152 | 1.000 |

The whole matrix, as the median seed, trained stage in rows and tested stage in columns:

| Trained on | `demo_20mhz`: `o0`, `o1`, `o2`, `o3` | `ota_100mhz`: `o0`, `o1`, `o2`, `o3` |
|---|---|---|
| `o0_reference` | 1,152, 541, 541, 1,025 | 1,152, 695, 695, 1,149 |
| `o1_grid` | 1,150, 1,128, 1,128, 1,100 | 1,152, 1,152, 1,152, 1,152 |
| `o2_pilot_ls` | 1,151, 1,137, 1,137, 1,134 | 1,152, 1,152, 1,152, 1,152 |
| `o3_executed` | 1,132, 346, 346, 1,119 | 1,152, 965, 965, 1,152 |

What the build shows, to be tested on held-out entries and not claimed from these:

- **Presence separates on every diagonal at both cells.** The position does not: the mean error of a target-present window is 2.4 to 2.5 m at `demo_20mhz` and 2.0 to 2.4 m at `ota_100mhz` in the median seed, and the median error of a seed lies between 1.4 and 2.2 m, on trajectories the model did not see. Sprint 3.5 found the same on the demonstration set.
- **A model fitted on a smooth input does not read the raw estimate.** Fitted on `o0_reference`, which holds no noise, or on `o3_executed`, which the receiver interpolates and smooths, a model detects 541 and 346 of the 1,152 windows of the pilot least squares at `demo_20mhz` and 695 and 965 at `ota_100mhz`, in the median seed. Fitted on the pilot least squares it reads all four stages.
- **The columns `o1` and `o2` are one column.** A model scores the two stages to the same logits, because the two are the same bytes.
- **One seed is weak on `o0_reference` at `demo_20mhz`.** The seed of record, 20261213, detects 922 of 1,152 there and 791 on `o3_executed`, where the two other seeds detect all and 1,025 to 1,053.

### The matrix of the delay-Doppler branch

| Diagonal row | `demo_20mhz`: detected of 1,152, AUC | `ota_100mhz`: detected of 1,152, AUC |
|---|---|---|
| `o0` on `o0`, no alert | 388, 0.547 | 293, 0.550 |
| `o1` on `o1` | 59, 0.481 | 198, 0.552 |
| `o2` on `o2` | 59, 0.481 | 198, 0.552 |
| `o3` on `o3` | 51, 0.481 | 198, 0.552 |

The branch is near chance on every stage at both cells, and the twelve rows off the diagonal are no different: an area under the curve of 0.45 to 0.55. [It is the first thing that stays open](#found-by-the-run-and-open). The heads of `o1` and `o2` have one threshold and the same counts, because the fit of a linear head is deterministic and the two stages are the same bytes.

### The native core against the reference

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Windows joined, on six validation archives | 2,304 | 2,304 |
| Decisions that agree | 2,304 | 2,303 |
| Largest difference of a logit | 3.6e-05 | 7.3e-06 |
| Largest difference of a probability | 3.8e-06 | 1.3e-06 |
| Largest difference of a map cell | 1.4e-08 | 1.6e-08 |
| Largest difference of an input, and its share of the bound | 9.5e-07, 0.083 | 9.5e-07, 0.098 |
| Cells of the map that moved | 0 | 0 |
| Problems within the tolerance the core declares | 0 | 0 |

The sensing core had not read a record of 273 blocks before this run. It ingested 108,404-byte records through a ring of 108,480-byte slots and scored them with an engine of input `[1, 4, 3276]`, as built. **One decision of 2,304 differs at `ota_100mhz`**, on the window `1/4740270676ff33c9/5`: its reference logit is the threshold itself, -7.62778378, and the native logit is 2.4e-06 above it. That is no problem by the rule of Sprint 3.6, which grades a flip against the tolerance of the logit, and the gate line says so without the count. [The tie is built in](#found-by-the-run-and-open).

### Recorded for I-15, and not graded

The service times are of the 21 runs of each replay and the latency is of one launch of the sensor per cell, on a host that is not tuned.

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| PUSCH service time on the host path with the tap on, 24,171 decodes: mean, median of the runs' medians, largest 99th percentile of a run | 569.0, 542.0, 1,412.8 us | 1,166.4, 1,184.7, 2,471.3 us |
| The same on the resident CUDA path | 237.3, 213.2, 804.5 us | 234.9, 222.9, 509.4 us |
| The pilot stage inside a decode, mean | 17.5 us | 65.4 us |
| The receiver's estimate from its tap to its record, mean | 165.1 us | 189.0 us |
| The sensor alone, from the last record of a window to its decision, 1,200 windows: median, mean, 99th percentile | 129.9, 130.8, 160.7 us | 234.6, 235.6, 257.2 us |
| The sensor alone, from the first sample of a window to its decision, median | 1,484.3 us | 1,589.0 us |
| Records offered at the pace of the slots, dropped, late | 3,600, 0, 0 | 3,600, 0, 0 |

The replay is not paced and decodes each grid on both paths in turn, so its service times are those of a receiver without a second client. The first decode of each run is left out. On the resident path the service time is the same at 51 and at 273 blocks, and on the host path it doubles.

## What the runs on the Spark showed

Three runs, and each passed on its first start: the quick check, the job and the gate. Everything that only the host could answer held as built.

- The receiver with both estimates on rings, through the functions of the accepted driver of Sprint 3.5 loaded as a module, with the consumer told the size of a record: 96,768 decodes at two cells, none lost.
- The plans of a capture name what the evaluator needs under the fields it reads, and the sets open from their manifests alone.
- The reference entry of each cell was found under `results/runs/` by its grant records, without `--reference-entry`.
- `scripts/train_cusense.py` and `scripts/train_presence.py` fit views of stages they were not written for, as they are.
- TensorRT builds the engine at an input of 3,276 subcarriers, and `sense_host` and `sense_feed` run at that width, which no accepted run had done.

Two things of the delivered patch were wrong or thin, and no check failed on either: the hours of `cost.json`, and a gate line on parity that passes without the count of its flips. Both are below.

## Found by the run, and open

1. **The delay-Doppler branch reads nothing in a window of one TDD period.** Reading 4 said that the six samples of such a window span about 1.4 ms and resolve no Doppler of a walker. The run measured it: an area under the curve of 0.48 to 0.55 on every stage at both cells. The rows of the branch in F1 and the cell `pusch_dmrs` of F3 can therefore show no effect of the stage or of the source as they stand, and a comparison of that cell with a source on a longer interval would compare windows and not sources. The decision is the owner's and is due before I-08 and before the freeze: a window of eight periods for this branch on PUSCH, as Sprint 3.4 accepted it, which restores the Doppler axis, leaves 144 validation negatives per set and resolves 0.035; or the rows as they are, reported as showing none. The first needs a change of the window of the branch in `src/ocudu_cuda_isac/episodes/domain_matrix.py`, a new plan and a second fit of four heads per cell from the archives that the job kept, and no second replay if the tool is given a way to read them.
2. **`o1_grid` and `o2_pilot_ls` are the same data, so their two rows measure the fit and not the stage.** The control is exact, and a model scores the two to the same logits. The two diagonal rows still differ, 1,128 against 1,137 detected at `demo_20mhz` in the seed of record and 1,128 against 1,145 in the second seed: the same seed on the same bytes, fitted twice on the GPU, which does not promise the last bit. A difference between two stages that is no larger than this is the noise of a fit. The linear head, whose fit is deterministic, gives the two stages one threshold and the same counts. For H1 the pair of `o1_grid` with the control and the pair of `o2_pilot_ls` with the control are one comparison made twice, and the claim that an ingress tap gains nothing on the pilots rests on the control, at seven times the bytes.
3. **Parity on the entries a threshold was frozen on holds one tie by construction.** The threshold of an artifact is the logit of one of its validation negatives, so one validation window lies on it with a margin of zero, and a difference in the last bits decides it. It flipped at `ota_100mhz` and not at `demo_20mhz`. A held-out archive holds no such window. The parity of the campaign is read there, and the line of the driver states the count of flips with the next patch that touches it.
4. **The hours of `cost.json` are 30 times too high.** The quick check wrote 61.6 h for the job, and the job took about 2 h. A fit of the quick job is three seconds of a process that starts, and the rule multiplied all of it by the windows, the epochs and the seeds of the job, 5,040 times. The replay was overstated more than four times at `demo_20mhz` and more than two times at `ota_100mhz`, and the scoring 2.7 and 1.6 times, for the same reason: what a run or a process costs once was scaled with its content. The line carried the words *upper estimate* and *not graded*, and it was of no use for the review it was written for. An estimate from the times of the accepted run of Sprint 3.5, made while the job ran, was 2.5 h. The tool of the job also asks for no recorded approval of its cost, which [rule 8 of the testing page](../dev/TESTING.md) requires of a long job: the cost was put to the owner in the conversation, on that number. Both are corrected with the next step that runs this tool: the rule scales the loop of a fit and adds the start of a process once, and the job starts under a recorded approval of what the rule then says.
5. **The study file is not edited by the acceptance.** `experiments/infocom_ws/matrix/matrix.json` is an input of the plan hash, and the plan names the job directory. An edit of it, even of the words of a reading, is another plan, and `make accept-i06` would then look for a job that does not exist. The confirmation of the readings is therefore recorded on this page and in the card.
6. **The suites.** The gate named the demonstration suite as owed, for `scripts/run_tests.py` of an earlier patch, and did not run it. It stays owed until the stage ends, and so does the twin suite: [which tests run where](../dev/TESTING.md#what-is-owed-when-a-stage-ends).

## What a development host showed

A host without the receiver, without a GPU and without the sets, with NumPy and PyTorch on the CPU:

- The 55 unit cases of the three modules pass with none skipped. Among them, the two kernels of `stage_views.py` equal their scalar references bit for bit, and the checker refuses every fault of the card with its rule.
- On a stand-in of the receiver (`tests/unit/domain_matrix_double.py`, a grid of 4 blocks whose O2 records come from the scalar references), the code of the step runs as it is from the records on: the windows of every arm through the accepted streams, `o1_grid` bit-identical to `o2_pilot_ls` on 8,064 elements of 84 opportunities, the nine fits as processes of the accepted tools, the whole matrix with its 8 pairs, and the ten checks of the driver on what the job left. A changed logit, a changed sample file, a changed artifact, a control beyond its tolerance and a missing latency each fail their own check and no other.
- The driver resolves with `--plan` in both modes, and `python scripts/demo_guard.py static` passes.

What it could not show, and [the Spark then showed](#what-the-runs-on-the-spark-showed): every launch of the stages `replay` and `export`, which is the patched receiver with its two rings at both cells, the engine and the native core; the reading of the traced sets and of the plans of a capture; the sizes at `ota_100mhz`; and every time. Each ends on the Spark as a passed check or as a failed one with its reason, or stops the job with the log it names.

## Readings of the card, confirmed

The owner confirmed all eight on 2026-12-10, before the job was started. `experiments/infocom_ws/matrix/matrix.json` lists them under `readings`, in the words in which they were put, and [is left as the job read it](#found-by-the-run-and-open).

1. **Support.** Pairs on the pilot support, and the receiver's estimate on every subcarrier as a fifth arm that is exported and is in no pair. The alternative, the diagonal row of `o3_executed` on every subcarrier, would change the support with the stage.
2. **`o0_reference` is `g H`** on the pilot elements, in the units of the other stages.
3. **`o1_grid` is formed offline** from H, X and W, and no replay keeps a grid. The control is taken on every opportunity.
4. **The window of the delay-Doppler branch is one TDD period**, as the approved budget of I-03 counts it. Its six samples span about 1.4 ms, so the Doppler of a walker is not resolved inside a window and nothing moves in it: static removal by the window mean would leave noise alone, and nothing at all of a target-absent window of `o0_reference`. The static step is therefore `none`, and the head reads the delay profile of the window. A window of eight periods, as Sprint 3.4 accepted it, restores the Doppler axis, gives 144 validation negatives and resolves 0.035. This reading decides what the delay-Doppler rows can show, and [the run measured that they show nothing](#found-by-the-run-and-open).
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
