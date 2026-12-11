# The stage matrix: four receiver stages on one pilot support, two chains, and their rows

Implementation index I-06 of the [workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06), a lean pass of Sprint 6.7 (`domain_matrix`) for the hypotheses H1 and H2, with the cuSense-like CNN of Sprint 6.5 as its reference entry at both [cells](CELL_PROFILE.md). The step was **accepted on 2026-12-11 (UTC) as a build acceptance**: [the accepted run](#accepted-run) holds its figures. A [diagnostic of the kept job](#diagnostic-of-the-kept-job) on the same day showed why its delay-Doppler rows are at chance and what its CNN rows rest on, and [what is established and what is open](#found-by-the-run-and-open) says which rows may be read: **the rows of the cuSense-like chain stand, and the rows of the delay-Doppler branch as this step built them are not reported: those of the half step replace them.** A second diagnostic measured what a statistic without a model detects on the input of the CNN, the owner took the four open decisions on it, and the half step [I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) built them and was **accepted on 2026-12-11 (UTC)** by the gate of this step: [its accepted run](#accepted-run-of-the-half-step) holds its rows, and it produced every figure of the two diagnostics again, with no difference. This page holds its design, its records, the order of its run on the Spark and the readings of its card, which the owner confirmed. It adds modules and edits no accepted file.

```
make check-i06                              # unit modules, the plan, then the quick job at both cells and its cost
python scripts/stage_matrix.py plan         # what the job would run; launches nothing
python scripts/stage_matrix.py run          # the job itself, outside any gate; stop it and start it again at will
python scripts/stage_matrix.py status
make accept-i06                             # reads what the job left: every hash, every count, the rows and the pairs
```

Since 2026-12-11 the same gate closes [the half step I-06.5](#the-half-step), which reads what the job kept, corrects the rows of the delay-Doppler chain and adds the families F13 and F14. It was **accepted on 2026-12-11 (UTC) as a build acceptance**, in one run of that gate with the matrix: [the accepted run of the half step](#accepted-run-of-the-half-step).

```
python scripts/stage_controls.py plan       # what the job of the half step would read and form; reads no archive
python scripts/stage_controls.py run        # that job: minutes on the CPU, no receiver, no fit of the CNN, no lock
python scripts/stage_controls.py status
python scripts/stage_matrix.py approve --cost FILE --by NAME   # record the approval of a reviewed cost of the job of I-06
```

## What the step answers, and what it does not

A sensing chain can read the uplink channel at four stages of the receiver. The step fits each chain on each stage and tests it on each stage, at each cell, so that the stage is the one factor of a comparison (family F1) and so is the stage a model was fitted on (family F2).

| Stage | What it is | Who can read it |
|---|---|---|
| `o0_reference` | `g H` on the pilot elements: the stored channel of the episode with the grid gain of the replay, without noise, storage or an estimator | The evaluator alone |
| `o1_grid` | The least squares that a sensor computes from the grid exported at ingress | A sensor behind an ingress tap |
| `o2_pilot_ls` | The pilot least squares of the observer, as its record holds it | A sensor behind the pilot stage |
| `o3_executed` | The receiver's own estimate | A sensor behind the receiver's estimator |

The step is a build acceptance. It reads the groups `training` and `validation` of [the research sets](RESEARCH_SETS.md) and nothing else: the protocol is a draft, and a read of `held_out` is refused ([rule 1](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study)). Every count of its matrix is a count of the validation windows on which its thresholds were frozen. The matrix therefore describes the build and is no result, and no line of the gate grades a detection count. Every figure of this page is of DeepSig-OCUDU's PUSCH upper PHY on the staged harness, on one DGX Spark, replayed without a second client on the GPU and untimed, with the latency of the sensor measured alone. Nothing here is a measurement on the GB300 or of the Framework's receiver, and the cells in which the sensor shares the GPU under MPS are those of I-05 and I-11.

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

One budget per chain, declared once in `experiments/infocom_ws/matrix/matrix.json` and named by its hash in every artifact and every row. A window of both chains is the uplink slots of one TDD period, as the research sets declare it. For the delay-Doppler branch that window was wrong: [it holds no motion](#how-much-of-the-channel-moves). Each set gives 5,760 training and 2,304 validation windows, of which 1,152 are validation negatives: they resolve the false-alarm target 0.01 of [rule 2](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study).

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

`experiments/infocom_ws/gates/i06.json`: three unit modules of this step and, since 2026-12-11, three of [the half step](#the-gate-of-the-half-step), no build, the driver `tests/integration/domain_matrix.py`. The gate holds the host, because the quick job launches the receiver. It builds nothing, deploys nothing and does not run the demonstration suite.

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

- **Presence separates on every diagonal at both cells.** The position does not: the mean error of a target-present window is 2.4 to 2.5 m at `demo_20mhz` and 2.0 to 2.4 m at `ota_100mhz` in the median seed, and the median error of a seed lies between 1.4 and 2.2 m, on trajectories the model did not see. Sprint 3.5 found the same on the demonstration set. [Beside the published figures](#beside-the-published-cusense).
- **A model fitted on a smooth input does not read the raw estimate.** Fitted on `o0_reference`, which holds no noise, or on `o3_executed`, which the receiver interpolates and smooths, a model detects 541 and 346 of the 1,152 windows of the pilot least squares at `demo_20mhz` and 695 and 965 at `ota_100mhz`, in the median seed. Fitted on the pilot least squares it reads all four stages. [The diagnostic measured the noise of each stage](#the-stages-in-one-unit) and [where these rows lose](#the-cusense-like-rows-by-condition).
- **The columns `o1` and `o2` are one column.** A model scores the two stages to the same logits, because the two are the same bytes. The rows `o1` and `o2` are two fits of one seed on those bytes, and [they are two models](#the-windows-the-labels-and-the-two-stages-that-are-one).
- **One seed is weak on `o0_reference` at `demo_20mhz`.** The seed of record, 20261213, detects 922 of 1,152 there and 791 on `o3_executed`, where the two other seeds detect all and 1,025 to 1,053.

### The matrix of the delay-Doppler branch

| Diagonal row | `demo_20mhz`: detected of 1,152, AUC | `ota_100mhz`: detected of 1,152, AUC |
|---|---|---|
| `o0` on `o0`, no alert | 388, 0.547 | 293, 0.550 |
| `o1` on `o1` | 59, 0.481 | 198, 0.552 |
| `o2` on `o2` | 59, 0.481 | 198, 0.552 |
| `o3` on `o3` | 51, 0.481 | 198, 0.552 |

The branch is near chance on every stage at both cells, and the twelve rows off the diagonal are no different: an area under the curve of 0.45 to 0.55. [The diagnostic showed why](#why-the-delay-doppler-rows-are-at-chance), and none of these rows is reported. The heads of `o1` and `o2` have one threshold and the same counts, because the fit of a linear head is deterministic and the two stages are the same bytes.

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

## Diagnostic of the kept job

The gate of this step grades no detection count, so it passed a chain that is at chance. On 2026-12-11 a read-only tool was therefore run on the job that the gate had read: run `results/runs/i06-diag-20261211T020412Z` on `spark-ecf8`, a few minutes on the CPU, of which the archives of the two cells took 48 s and 156 s to read. It read the records of the job, the kept archives of the replay and the entries of the two sets, training and validation alone. It formed the stages with the code of this step and ran the accepted feature stream and the accepted fit of the linear head in its own process. It launched no receiver, fitted no CNN, held no lock and changed nothing. A second run of the tool, `results/runs/i06-diag-20261211T023534Z`, with two parts more, read the sample sets and the scores of the CNN: [the input of the CNN without the CNN](#the-input-of-the-cnn-without-the-cnn) and [the position](#the-position-beside-a-predictor-that-knows-nothing). **The tool is no part of the tree, and its figures were provisional until a gate produced them. [I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) did so on 2026-12-11: [each figure of this section is that of its accepted run](#beside-the-two-diagnostics), and none of them is a result.** Where it formed the windows of the job again, as built, every vector and every label is the one that the job wrote: 8,064 of 8,064 windows on each of `o0_reference`, `o2_pilot_ls` and `o3_executed`, at both cells.

### The windows, the labels and the two stages that are one

| Checked | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Windows that both chains hold with one label, one pair and the entry of the index, on each of the four stages | 5,760 of 5,760 training and 2,304 of 2,304 validation, no disagreement | The same |
| Window tensors of the CNN on `o1_grid` and on `o2_pilot_ls` that are equal by hash | 8,064 of 8,064 | 8,064 of 8,064 |
| Two fits of one seed on those equal tensors: decisions of 2,304 that differ, over the three seeds and the tested stages `o2` and `o3` | 29 to 78 | 14 to 22 |
| The same two fits: the difference of a logit in the median, and at most | 1.1 to 1.8, and 13.7 | 1.2 to 1.8, and 14.7 |

The chance of the delay-Doppler branch is therefore no fault of a label or of a join. And a fit of the CNN on the GPU is not fixed by its seed: two fits of one seed on the same bytes are two models. [What follows from that](#found-by-the-run-and-open).

### The stages in one unit

Every cell off the diagonal, and with them the family F2, reads a model on a stage it was not fitted on. That is a comparison only if the stages are in one unit, and no check of the gate measured it. On all 24,192 opportunities of a cell, against `o0_reference` on the pilot support and as a share of its power:

| Noise level of the set | `o2_pilot_ls`: error | `o3_executed`: error | `o3_executed` minus `o2_pilot_ls` |
|---|---|---|---|
| 10 dB | -12.9 dB | -20.4 dB at `demo_20mhz`, -20.5 dB at `ota_100mhz` | -13.9 dB |
| 20 dB | -22.8 dB | -30.4 dB | -23.9 dB |
| 30 dB | -32.8 dB | -40.2 dB and -40.3 dB | -33.8 dB and -33.9 dB |

The best complex factor of a stage onto the reference is +0.010 dB for `o2_pilot_ls` and +0.011 to +0.012 dB for `o3_executed`, with a phase of 0.00 degrees, at both cells, at every noise level and in every clutter state. **The stages are in one unit.** The figures are those that the grant gives. Its DM-RS is boosted by 3 dB, so the pilot least squares lies 3 dB under the noise of the set. The factor is the one that follows if a pilot, 0.99881 on each part at an amplitude of 10^(3/20), is stored as 1 at the precision of the grid format: 1.00119, or +0.0103 dB. That reading was not checked in the store of a grant. The receiver's estimate, which reports the steps `frequency_interpolation` and `smoothing`, lies about 7.5 dB under the pilot least squares at every noise level, with no floor down to -40 dB. On the pilot support the two stages differ by that much noise, and by nothing else that was found.

### How much of the channel moves

Of the power of `o0_reference` on the pilot support, the share that is not its mean over time, for the 504 target-present members of a set:

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Inside one TDD period, six DM-RS symbols in about 1.4 ms: median, then least and most | -59.7 dB, -71.2 to -23.3 dB | -59.0 dB, -69.1 to -22.5 dB |
| Across the eight periods of an entry, about 36 ms | -33.1 dB, -44.9 to -10.4 dB | -32.3 dB, -42.9 to -10.3 dB |
| The 504 target-absent members, either way | Nothing: the channel holds one value at every sample | The same |

Inside one period a walker moves a millionth of the channel power. Across eight periods the share is about 27 dB higher.

### Why the delay-Doppler rows are at chance

The branch was built by [reading 4](#readings-of-the-card-confirmed): a window of one period and no static removal, because the window mean of such a window leaves nothing of a target-absent reference window. Its head then reads the peak and the strongest cell of each Doppler column of a delay profile that is the whole channel.

| On validation windows | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| `o0_reference`: distinct vectors among the 1,152 target-absent windows | 3, one for each clutter state | 3 |
| `o0_reference`: target-present vectors that equal a target-absent one | 0 of 1,152 | 0 of 1,152 |
| `o0_reference`: peak over median, target-present and target-absent | 44.93 +- 0.89 dB and 44.66 +- 0.16 dB | 38.25 +- 1.13 dB and 38.15 +- 0.64 dB |
| `o0_reference`: area under the curve of the best column read one-sided, and of the distance of a vector from the target-absent training windows of its noise level and clutter state | 0.547 and 1.000 | 0.552 and 1.000 |
| `o2_pilot_ls`: the same two | 0.518 and 0.701 | 0.552 and 0.834 |
| The fit of the head on `o2_pilot_ls`: loss at its start and at its end, norm of the gradient | 0.693147, 0.692854, 3.3e-08 | 0.693147, 0.684013, 6.5e-09 |

Without noise every target changes the vector, by a fraction of a decibel and in either direction: the return, 11 to 34 dB under the background, adds to the static paths of a delay bin or cancels against them. A statistic that knows the background of a window separates the classes completely. A linear head knows none and reads a sign, so it is at chance, with noise and without. The fit converged, so the optimizer is not the cause. The code is not the cause either: the same stream and the same fit detect [as soon as the window mean is removed](#the-branch-by-window). **The cause is the configuration of reading 4.** That reading said that the Doppler of a walker is not resolved in such a window. It did not say that the head would then have nothing to read, and it should have.

### The branch by window

The same records through the accepted stream with the window mean removed, and the accepted fit of the linear head on the columns of the budget, for windows of 1, 2, 4 and 8 periods without overlap. A window reads every DM-RS symbol of the three uplink slots of its periods, six a period, with the Doppler step `ndft` at their actual times. The last row is the window of the demonstration as Sprint 3.4 accepted it: one symbol a period, in slot 7, with the step `fft`. Each row is thresholded on its own validation negatives at the target they resolve by rule 2: eleven of them lie above a threshold of the two rows of one period and five above every other. Detected target-present validation windows, with those of the noise levels 10, 20 and 30 dB in brackets:

| Window | Validation negatives, target | `demo_20mhz`, `o2_pilot_ls`: AUC, detected | `demo_20mhz`, `o3_executed` | `ota_100mhz`, `o2_pilot_ls` | `ota_100mhz`, `o3_executed` |
|---|---|---|---|---|---|
| As built: 1 period, nothing removed | 1,152, 0.01 | 0.481, 59 of 1,152 (59, 0, 0) | 0.481, 51 (51, 0, 0) | 0.551, 198 (81, 53, 64) | 0.552, 198 (79, 54, 65) |
| 1 period | 1,152, 0.01 | 0.620, 213 of 1,152 (3, 50, 160) | 0.628, 223 (5, 50, 168) | 0.726, 420 (11, 91, 318) | 0.724, 420 (11, 91, 318) |
| 2 periods | 576, 0.01 | 0.882, 426 of 576 (63, 171, 192) | 0.893, 434 (69, 173, 192) | 0.959, 505 (122, 191, 192) | 0.958, 504 (121, 191, 192) |
| 4 periods | 288, 0.0174 | 0.972, 259 of 288 (68, 95, 96) | 0.970, 261 (70, 95, 96) | 1.000, 288 (96, 96, 96) | 1.000, 288 (96, 96, 96) |
| 8 periods | 144, 0.0347 | 1.000, 144 of 144 (48, 48, 48) | 1.000, 144 (48, 48, 48) | 1.000, 144 (48, 48, 48) | 1.000, 144 (48, 48, 48) |
| 8 periods, the window of Sprint 3.4 | 144, 0.0347 | 0.974, 133 of 144 (37, 48, 48) | 0.977, 136 (40, 48, 48) | 1.000, 143 (47, 48, 48) | 1.000, 143 (47, 48, 48) |

What the table shows, on validation windows and by a tool outside the tree:

- **With the window mean removed the branch detects, and what it detects is set by the time it observes.** At eight periods it detects every target at both cells and at every noise level. At four it misses 28 of 96 at 10 dB and one at 20 dB at `demo_20mhz`, and none at `ota_100mhz`. At one it detects 18 and 36 percent, three in four of them at 30 dB.
- **The two receiver stages give this branch the same counts.** `o3_executed` and `o2_pilot_ls` differ by at most 10 detections at `demo_20mhz` and by at most 1 at `ota_100mhz`, in any window. The receiver's estimator takes about 7.5 dB of noise out, and a detector that integrates over its window takes it out as well. Whether a difference is there is read on held-out entries, with its interval.
- **The reference stage is an oracle for this branch.** With the window mean removed, a target-absent window of `o0_reference` holds no power and gives no vector, at every window length, and every target-present window gives one. No head can be fitted there. A head fitted on `o2_pilot_ls` puts every target-present window of the reference above its threshold.
- **The window of the demonstration loses at 10 dB what the five other symbols of a period give**: 133 and 136 of 144 at `demo_20mhz`, against 144.

### The cuSense-like rows by condition

The rows of the accepted run, counted again by the noise level and by the clutter state of the entry: 384 target-present and 384 target-absent validation windows at each noise level, and as many in each clutter state.

- **Detection is level over the noise levels, and the alerts are not.** On the diagonal of `o2_pilot_ls` at `demo_20mhz` the seed of record detects 377, 376 and 384 at 10, 20 and 30 dB, and its 11 alerts all lie at 10 dB. Nearly every row at both cells is so. The threshold of an arm is one threshold over the set, and the target-absent windows at 10 dB set it: the operating point is 0.01 over the set, about 0.029 at 10 dB and 0 at the two other levels.
- **The alerts lie in the clutter states with a cabinet.** Of the 24 diagonal rows that let alerts through, 22 have none in the empty room, and `c1_cabinet` holds 9 to 11 of the 11 in every row of `o3_executed` and of the deployed entry. The template of the chain is one over the three states of the set.
- **A model fitted on a cleaner stage loses at every noise level alike.** Fitted on `o3_executed` and tested on `o2_pilot_ls` at `demo_20mhz`, the seed of record detects 252, 208 and 238 of 384, with all 11 alerts at 10 dB. A model that was fitted on an input with 7.5 dB less noise, or with none, scores a noisy target-absent window high, the one threshold moves up, and detection is lost at 20 and 30 dB as well. Fitted on the noisier stage, a model reads the cleaner ones. That is the reading that [the measured noise of each stage](#the-stages-in-one-unit) gives to the rows off the diagonal and to F2, and it is tested on held-out entries.
- **`ota_100mhz` is at its ceiling on the diagonal.** Every diagonal row there detects 378 to 384 of 384 at each noise level. At this operating point the cell can show no difference between two stages on its diagonal, and a row that shows none there shows that, and no equality of the stages.
- **The weak seed is weak at every noise level.** The seed of record on `o0_reference` at `demo_20mhz` detects 311, 288 and 323 of 384. The target-absent windows of that stage are three vectors, one for each clutter state, so a fit on it sees three negatives 960 times each.

### The input of the CNN without the CNN

The second run asked what the model of the cuSense-like chain adds to its input. It took the window tensors of the CNN, one period each, fitted the background on the target-absent training windows with the functions of the accepted front end, and formed three statistics that fit nothing else. Each is thresholded on the 1,152 validation negatives of its arm at 0.01, as the CNN is, and lets 11 through. Detected target-present validation windows of 1,152, with those of the noise levels 10, 20 and 30 dB in brackets:

| On one period, with the background of the training group | `demo_20mhz`, `o2_pilot_ls`: AUC, detected | `demo_20mhz`, `o3_executed` | `ota_100mhz`, `o2_pilot_ls` | `ota_100mhz`, `o3_executed` |
|---|---|---|---|---|
| Energy: the mean square of `|H_t| - |H_B|` with the one template that the CNN is given | 0.486, 157 (42, 61, 54) | 0.490, 177 (43, 71, 63) | 0.595, 287 (69, 112, 106) | 0.600, 319 (70, 126, 123) |
| Energy with one template for each clutter state, the least of the three taken | 0.892, 744 (361, 217, 166) | 0.973, 1,040 (384, 315, 341) | 0.906, 824 (384, 252, 188) | 0.997, 1,140 (384, 375, 381) |
| Delay ratio: of the difference to that nearest template, the power in the delay bins under 200 ns over the median of the others | 1.000, 1,151 (383, 384, 384) | 1.000, 1,150 (382, 384, 384) | 1.000, 1,152 (384, 384, 384) | 1.000, 1,152 (384, 384, 384) |
| The CNN, least and most of its three seeds | 0.995 to 1.000, 1,109 to 1,145 | 0.991 to 0.996, 1,103 to 1,120 | 1.000, 1,150 to 1,152 | 0.999 to 1.000, 1,146 to 1,152 |

- **The input of the CNN, summed as an energy, is at chance.** The template of the chain is one over the three clutter states of a set, and a state lies further from that common template than a target lies from the template of its own state. What the CNN is given does not separate the classes without a model.
- **With a template for each state, a statistic without a model detects what the CNN detects.** The delay ratio puts 1,151 and 1,150 of 1,152 above its threshold at `demo_20mhz` and every window at `ota_100mhz`: as many as the best seed of the CNN, and 6 to 47 more than its seeds at `demo_20mhz`. The nearest template is that of the window's own state on 2,161 and 2,160 of 2,304 validation windows at `demo_20mhz` and on 2,206 at `ota_100mhz`, without the state being given.
- **An energy that is not set against its noise loses where the noise is low.** With the nearest template the plain energy detects nearly every window at 10 dB and, on the pilot least squares, half of them at 30 dB, because one threshold over the set is set by the target-absent windows at 10 dB, whose energy is their noise. The ratio in the delay domain divides the noise out.
- **What that means.** On one period, with the calibration windows that both are given, the learned chain has no advantage in detection: how the background is formed decides it. The scope cites the card of NeuralMTI for the statement that the formation of the observation is part of the learning problem, and this is a measurement of that statement on PUSCH DM-RS. The statistic is given one thing that the CNN is not, the clutter state of each calibration window, which a system that stores a template holds, and the CNN learns the three states from the same windows. Whether the CNN with a template for each state would do better than this statistic was not measured.

### The position beside a predictor that knows nothing

The error of the position of each of the 1,152 target-present validation windows, per window and without smoothing, for the fifteen diagonal fits of a cell, beside two predictors that read no channel and beside the published figures:

| | Mean | Median | At 95 percent | Within 0.5 m | Within 1 m | Within 2 m |
|---|---|---|---|---|---|---|
| The CNN at `demo_20mhz`, least and most of 15 fits | 2.37 to 2.73 m | 1.73 to 2.12 m | 6.18 to 7.01 m | 8.1 to 14.0 percent | 24.3 to 31.7 percent | 47.5 to 55.6 percent |
| The CNN at `ota_100mhz` | 1.95 to 2.51 m | 1.45 to 2.10 m | 5.17 to 6.81 m | 9.8 to 17.4 percent | 25.4 to 38.5 percent | 48.9 to 64.5 percent |
| Always the centre of the area | 2.72 m | 2.69 m | 4.97 m | 2.1 percent | 12.5 percent | 30.5 percent |
| Always the mean position of the training group | 2.76 m | 2.62 m | 5.04 m | 2.1 percent | 10.4 percent | 31.2 percent |
| Published, per prediction on two unseen runs | not given | not given | 3.00 m | 33.0 percent | 65.3 percent | 87.9 percent |

The map of the CNN carries position: its median error is two thirds of that of a predictor that knows nothing, and it is within 1 m two to three times as often. It is weak: its mean error is close to that of the centre of the area, and its error at 95 percent is larger, so where it is wrong it is wrong by more than a guess would be. And it is far from the published figures, on 2,880 target-present training windows of 10 trajectories against 362,318 slot samples, and on trajectories that no training entry holds. The position is what the model adds to the statistic above, which has no map, and on these sets it adds this much.

### What the two chains read

The cuSense-like chain reads a window of one period and a **template**. Its step `background_magnitude` subtracts the magnitude of the mean of the target-absent training windows of the set, as the published system subtracts a template of a run without a target. [Inside one period a target moves a millionth of the channel power](#how-much-of-the-channel-moves), so what that chain detects in a period is the departure of a window from the template, and not motion. The delay-Doppler branch with the window mean removed reads motion and no template: it needs no calibration of the room, and it needs time.

The two chains therefore do not read the same information, and the rows above place them on two windows and, by rule 2, at two targets. **They are not ranked beside each other, and nothing here supports a statement that a learned chain needs a shorter window than a classical one.** [A statistic without a model detects on that window what the CNN detects](#the-input-of-the-cnn-without-the-cnn), so the window of one period is the gift of the template and not of the model. Such a statistic is no chain of the study, whose scope keeps the two chains of the demonstration and adds none. It is a control of the cuSense-like chain, and by the owner's decision of 2026-12-11 it is a row: [family F14](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5).

### Beside the published cuSense

[Villa et al.](https://arxiv.org/abs/2512.06493v3) is read as [the plan reads a published figure](../dev/DEVELOPMENT_INFOCOM_WS.md#measured-and-published): it is no target.

| | Published | This step |
|---|---|---|
| Window | The three uplink slots of a TDD period, 2 ms, averaged coherently | The same slots of a period |
| Background | A template of one run without a target, 54,400 samples, subtracted in the magnitude domain | A template of the target-absent training windows of the set, over its three clutter states, subtracted the same way |
| Input stage | The channel estimate of the receiver after its interpolation in frequency | Five arms: four stages on the pilot support, and the receiver's estimate on every subcarrier |
| Detection | None: a target is assumed, and missed detections and false alarms are not evaluated | A presence logit, thresholded on validation negatives at 0.01 |
| Position, per window and without smoothing | 33.0, 65.3 and 87.9 percent within 0.5, 1 and 2 m, and 3.00 m at 95 percent | 8 to 17, 24 to 39 and 48 to 65 percent, and 5.2 to 7.0 m at 95 percent, with a mean of 2.0 to 2.7 m and a median of 1.4 to 2.1 m, over the diagonal rows and their seeds at both cells. [The table](#the-position-beside-a-predictor-that-knows-nothing) |
| Position, after the mean of ten maps and a Kalman filter | 42.6, 78.6 and 94.4 percent within 0.5, 1 and 2 m, 73.3 cm in the mean, 54.9 cm in the median and 2.10 m at 95 percent, on 46,417 predictions of two unseen runs | Computed by I-06.5 for the last window of each member, over the 8 maps that a member holds, where the published system takes ten: within 1 m on 25.0 to 35.4 percent at `demo_20mhz` and on 28.5 to 38.2 at `ota_100mhz` after the mean of the maps, and on 24.3 to 31.9 and 25.7 to 38.2 with the Kalman filter of the artifact, with a mean of 2.18 to 2.69 m and 1.75 to 2.45 m. Smoothing over eight windows moves these figures by a few points: [the position](#accepted-run-of-the-half-step) |
| Data | Over the air at 100 MHz with three DM-RS symbols, 362,318 slot samples of five runs, with validation blocks inside the training runs | Traced, 2,880 target-present training windows of 10 trajectories at each cell, with validation on 4 trajectories of their own |

The detection counts of this step have no published counterpart, and [a statistic without a model reaches them](#the-input-of-the-cnn-without-the-cnn). Its position is not at the published accuracy: per window it is within 1 m on 24 to 39 percent of the windows where the published system is on 65.3 percent, on a small fraction of the training data and on trajectories that no training entry holds. **No claim of position at the published accuracy is made from these rows.** A predictor that always answers the centre of the area has 2.72 m in the mean on these sets and is within 1 m on 12.5 percent of the windows.

What this step and its half step add to the published design is therefore not a better number of its kind. It is three things that the publication leaves open: a detection stage with its false alarms; the separation of what the template detects from what the model adds; and the same chain read at four stages of a receiver, with the noise of each stage measured.

## Found by the run, and open

What the run and [the diagnostic](#diagnostic-of-the-kept-job) established, and what is open. The items 1, 2, 3, 7 and 8 bear on what the paper may say.

**State on 2026-12-11, after the acceptance of the half step.** The ten items stand below as they were written before I-06.5 was built, and this table says where each is now.

| Item | State |
|---|---|
| 1. The rows of the delay-Doppler branch | Closed. The rows of the half step replace them: three rows of F1 on the window of record and twelve of F13 at each cell, with an oracle row for each entry. The eight heads of I-06 stay in its job and in no table |
| 2. The two chains are not ranked, and the control is a row | Closed as decided. F14 holds the CNN and three statistics on one window and one background, twelve rows a cell. The statement stands and is now made from rows that passed a gate: no chain is ranked beside the other |
| 3. `o1_grid` and `o2_pilot_ls` are one data set, and a fit has a spread | Recorded for each cell in `fit_spread.json`, with the paired statistic of rule 5. Rule 15 makes it a condition of a claim. Open, and left to the twin: a fit of the CNN that its seed fixes |
| 4. Parity on the entries a threshold was frozen on | Closed for the line: it states 2,304 decisions compared and those that differ, none at `demo_20mhz` and one at `ota_100mhz`, at the threshold itself. The parity of the campaign is read on held-out archives, by I-16 |
| 5. The cost | The recorded approval is built and binds the study, its budget and its sets. The rule is rewritten and is still three times too high on the Spark: [the cost rule after the half step](#the-cost-rule-after-the-half-step). Open |
| 6. The study file is not edited | Held. `matrix.json` and `controls.json` have the bytes that their jobs hashed, and the readings are stated on this page |
| 7. One threshold over a set | Recorded: every row of the half step and the 67 cells of the matrix of I-06 state their counts by noise level and by clutter state. The reduction of I-17 reports them |
| 8. `ota_100mhz` at its ceiling | Stands, and one more cell joins it: on the window of record the delay-Doppler chain detects 144 of 144 on every stage at both cells, so its pairs of F1 rank no stage on validation entries either |
| 9. The gate had no floor | Closed. Rule 14 is declared in the study of the half step and checked by the gate: a condition of 12 rows a cell, none blocked |
| 10. The suites | Open by design until W2 ends. The gate of 2026-12-11 named the demonstration suite as owed and ran neither suite |

1. **The rows of the delay-Doppler branch are not reported as built, and [I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) replaces them.** [The cause is established](#why-the-delay-doppler-rows-are-at-chance): a window of one period without static removal gives a linear head nothing to read. A chain at chance beside a learned chain would be read as a baseline that was not built to work, and rightly. The rows of the branch in F1 and the cell `pusch_dmrs` of F3 have no rows until I-06.5 is accepted. **The owner decided on 2026-12-11:** (a) the window of record of the branch on PUSCH is eight periods with every DM-RS symbol, 144 validation negatives and the target 5 of 144, with the window of Sprint 3.4 beside it, which changes decision 1 of I-03; (b) the row on `o0_reference` is an oracle row without a fit, which changes the bullet of the card that fits both chains on every stage; (c) the windows of 1, 2 and 4 periods are rows, the family F13, stated with the acquisition time of each window. They are a characterization and no finding: that Doppler needs observation time is not new, and the released SRS chain observes for 0.64 s. I-06.5 launches no receiver: it reads the archives that the job kept, through a study record of its own, with no second replay, no second fit of a CNN and no edit of `matrix.json`.
2. **The two chains are not ranked, no statement about a shorter window is made, and the control is a row.** [They read different information](#what-the-two-chains-read), and [a statistic without a model detects on one period what the CNN detects](#the-input-of-the-cnn-without-the-cnn). **The owner decided on 2026-12-11**, on that result, that the control is measured under a gate and is a row: the family F14 of I-06.5, in which the detector is the one factor on one window and one set of calibration windows. It is one entry of the clutter comparison of S6.2 read ahead as a control, and no third chain. The paper says of the cuSense-like chain on one period that its detection rests on a template of the room, sets no learned chain above signal processing in detection, and states the position as what the model adds ([rule 13 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study)).
3. **`o1_grid` and `o2_pilot_ls` are the same data, so their two rows measure the fit and not the stage.** The control is exact, and [the window tensors are equal by hash](#the-windows-the-labels-and-the-two-stages-that-are-one). Two fits of one seed on them differ in 29 to 78 of 2,304 decisions at `demo_20mhz` and in 14 to 22 at `ota_100mhz`. That is the floor under a difference between any two rows of the CNN: a seed does not reproduce a fit on the GPU, and three seeds are three draws. [Rule 15 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) makes it a condition of a claim, and I-06.5 records it for each cell. For H1 the pair of `o1_grid` with the control and the pair of `o2_pilot_ls` with the control are one comparison made twice. The statement that an ingress tap gains nothing on the pilots rests on the control, at seven times the bytes: it is an identity of the arithmetic and no measured effect, and the paper says so. Whether `scripts/train_cusense.py` is made deterministic is a change of an accepted tool and no part of this step. The linear head, whose fit is deterministic, gives the two stages one threshold and the same counts.
4. **Parity on the entries a threshold was frozen on holds one tie by construction.** The threshold of an artifact is the logit of one of its validation negatives, so one validation window lies on it with a margin of zero, and a difference in the last bits decides it. It flipped at `ota_100mhz` and not at `demo_20mhz`. A held-out archive holds no such window. The parity of the campaign is read there, and the line of the driver states the count of flips with the next patch that touches it.
5. **The hours of `cost.json` are 30 times too high.** The quick check wrote 61.6 h for the job, and the job took about 2 h. A fit of the quick job is three seconds of a process that starts, and the rule multiplied all of it by the windows, the epochs and the seeds of the job, 5,040 times. The replay was overstated more than four times at `demo_20mhz` and more than two times at `ota_100mhz`, and the scoring 2.7 and 1.6 times, for the same reason: what a run or a process costs once was scaled with its content. The line carried the words *upper estimate* and *not graded*, and it was of no use for the review it was written for. An estimate from the times of the accepted run of Sprint 3.5, made while the job ran, was 2.5 h. The tool of the job also asks for no recorded approval of its cost, which [rule 8 of the testing page](../dev/TESTING.md) requires of a long job: the cost was put to the owner in the conversation, on that number. I-06.5 built both: the rule scales the loop of a fit and adds the start of a process once, and the job starts under a recorded approval of what the rule then says. On the Spark the new rule wrote 6.2 h, still three times what the job took: [the cost rule after the half step](#the-cost-rule-after-the-half-step).
6. **The study file is not edited by the acceptance.** `experiments/infocom_ws/matrix/matrix.json` is an input of the plan hash, and the plan names the job directory. An edit of it, even of the words of a reading, is another plan, and `make accept-i06` would then look for a job that does not exist. The confirmation of the readings is therefore recorded on this page and in the card.
7. **One threshold over a set is not one operating point in each condition.** [The alerts of an arm lie at 10 dB and in the clutter states with a cabinet](#the-cusense-like-rows-by-condition). Rule 2 freezes one threshold for an arm, and the paper states its operating point as that of the set. The reduction of I-17 reports every row by noise level and by clutter state beside it.
8. **`ota_100mhz` cannot rank the stages on its diagonal at this operating point.** Every diagonal row is at its ceiling there. The rows off the diagonal are not, and neither is `demo_20mhz`.
9. **The gate had no floor.** It graded no count, so it accepted a chain at chance, and the cause was found by a question and not by a check. [Rule 14 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) and [rule 19 of the testing page](../dev/TESTING.md) follow from it, and I-06.5 declares a floor for each chain on validation entries and amends the gate of this step to check it.
10. **The suites.** The gate named the demonstration suite as owed, for `scripts/run_tests.py` of an earlier patch, and did not run it. It stays owed until the stage ends, and so does the twin suite: [which tests run where](../dev/TESTING.md#what-is-owed-when-a-stage-ends).

<a id="the-half-step"></a>

## The half step I-06.5: the rows that correct and complete the matrix

[Implementation index I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) reads the archives, the sample sets, the artifacts and the scores that the job above kept. It launches no receiver, fits no CNN, traces no set, needs no GPU and holds no lock. **Accepted on 2026-12-11 (UTC) as a build acceptance**, by `make accept-i06` on the job of this step: [the accepted run](#accepted-run-of-the-half-step) holds its figures, each a count of validation windows, and [none differs from the diagnostic](#beside-the-two-diagnostics). The subsections before it state the design as it was built.

### What it adds

| Family | Factor | Rows of a cell | Control |
|---|---|---|---|
| F1, for the delay-Doppler chain | `stage` | The chain with the window mean removed on its window of record, eight TDD periods with every DM-RS symbol: fitted on `o1_grid`, `o2_pilot_ls` and `o3_executed` and tested on each, nine rows of which the three on the diagonal are F1. On `o0_reference` nothing is fitted: an oracle row | The diagonal row on `o3_executed` |
| F13, the observation time | `window_periods` | The diagonal rows of the same chain on windows of 1, 2 and 4 periods and on the window of the demonstration: twelve rows, each with the acquisition time of its window | The row of the window of record on the same stage. The two are joined by member and compared at 5 alerts of 144 |
| F14, the detector on one window and one background | `detector` | On `o2_pilot_ls`, on `o3_executed` and on the deployed entry: the CNN as I-06 fitted it, and three statistics on its window tensors that fit no model. Twelve rows | The CNN of the same arm: one window, one set of calibration windows, one operating point |

A cell has 38 rows, 3 of F1, 12 of F13, 12 of F14, 6 off the diagonal of the window of record and 5 oracle rows, and 23 pairs: 2 of F1, 12 of F13 and 9 of F14. No pair joins the delay-Doppler chain with the CNN or with a statistic: the two read different information, and [rule 13 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) ranks two chains only where they read the same. A row is a `domain-row/v1` row with three fields more: `acquisition`, the entry and the time of its window; `background`, none or a template with the calibration windows it was fitted on; and `by_condition`, its decisions at each target by noise level and by clutter state.

### The windows of F13

Windows do not overlap. The entries of 1 to 8 periods read every DM-RS symbol of the three uplink slots of their periods, with the step `window_mean` and the Doppler step `ndft` at the sample times of their records. The fifth entry is the window that Sprint 3.4 accepted.

| Entry of `window_periods` | Tag | Doppler step | Samples | Acquisition | Validation negatives of a set | Target of rule 2, alerts it allows | Alerts at 5 of 144 |
|---|---|---|---|---|---|---|---|
| `1` | `p1` | `ndft`, 5 bins of 360 Hz | 6 | 1.35 ms | 1,152 | 0.01, 11 | 40 |
| `2` | `p2` | `ndft`, 5 bins of 50 Hz | 12 | 6.35 ms | 576 | 0.01, 5 | 20 |
| `4` | `p4` | `ndft`, 5 bins of 50 Hz | 24 | 16.35 ms | 288 | 5 of 288, 5 | 10 |
| `8`, the window of record | `p8` | `ndft`, 9 bins of 25 Hz | 48 | 36.35 ms | 144 | 5 of 144, 5 | 5 |
| `8_one_symbol`, the window of the demonstration | `p8s1` | `fft`, one symbol of slot 7 | 8 | 35.03 ms | 144 | 5 of 144, 5 | 5 |

The acquisition time runs from the first sample of a window to the end of its last. A row states the time that the records of its windows carry, and the gate holds it against the figure of the numerology within a microsecond. The six samples of a period lie at 0, 0.321, 0.5, 0.821, 1.0 and 1.321 ms. Behind the window mean a return at 35.0 Hz, a path that changes by 3 m/s at 3.5 GHz, keeps 0.93 percent of its power on one period, 28.0 on two, 85.2 on four and 94.9 on eight; at 1 m/s it keeps 0.10, 3.4, 15.8 and 53.5 percent. The entries differ in their count of windows, so every row is thresholded twice on its own validation negatives: at the target they resolve by rule 2, and at 5 alerts of 144, where the alerts that the target allows are counted as `floor(5 n / 144)` in integers. The entries are compared at the second.

**The oracle row.** A target-absent window of the stored channel holds no power behind its window mean, and the accepted stream gives no vector for it. Nothing can be fitted there. The row of `o0_reference` counts the windows with moving power and those with none: a window without any is counted as quiet and never as missing. It has no threshold and no operating point and is an arm of no pair. Every entry has one, and that of the window of record realizes the cell of F1 on `o0_reference`.

### The control of the cuSense-like chain

`src/ocudu_cuda_isac/sensing/template_control.py` forms, with the functions of the accepted front end, the difference that the chain feeds its model, `d = |H_t| - |H_B|` averaged over the DM-RS symbols, and reduces it to one number per window.

| Entry of `detector` | Reads | Templates |
|---|---|---|
| `template_energy` | The mean of `d` squared over the valid positions | The one template that the artifact of the chain holds, over every clutter state. The job requires that it is that template, by its hash |
| `template_energy_nearest` | The least of that energy over the templates | One for each clutter state of the training group |
| `template_delay` | Of `d` against the template of that least energy: the mean power of its transform along frequency in the delay bins from zero to 200 ns over the median power of the other bins, with the power summed over the antennas first | The same |

The bound of 200 ns is rounded up to a whole bin: bin 4 of 54.47 ns on the 306 pilots of `demo_20mhz` and on its 612 subcarriers, and bin 20 of 10.18 ns on the 1,638 pilots of `ota_100mhz` and on its 3,276 subcarriers. A template is fitted on target-absent windows of the training group alone. The clutter state of a training entry is a label of its calibration, which a system that stores a template holds. The state of a window that is scored is never an input: the function that scores has no argument for it, and the template a window is set against is chosen from the window alone. `control.json` records, beside the statistics and read by the evaluator alone, on how many validation windows the nearest template was that of the window's own state. `o1_grid` is not an arm: its window tensors are those of `o2_pilot_ls`, which the job records by hash.

**What the control does not separate.** The statistics that detect read one template for each clutter state, and the CNN reads one template over all of them. A pair of F14 therefore changes the detector, and with `template_energy_nearest` and `template_delay` also how the background is formed. `template_energy` is the entry that shares the template of the CNN. The CNN with a template for each state is [left to the twin](#left-to-the-twin-and-to-later-steps).

### The job: six stages per cell

`scripts/stage_controls.py`, with the study `experiments/infocom_ws/matrix/controls.json` (`ws-stage-controls/v1`). The study names the accepted job of I-06 by the first 16 digits of the hash of its plan and `matrix.json` by its SHA-256: that file is not edited. The job directory is `results/runs/i06-controls-<the first 16 digits of the hash of its own plan>`. A stage whose record exists is not run again, and what an interrupted stage left is renamed and stays.

| Stage | Does | Record |
|---|---|---|
| `scan` | Verifies each kept capture against the record of its replay, then reads it once: the four stages on the pilot support; **the windows of I-06 formed again as that step built them, which must be those that the job wrote, by vector and by label, before a window of this step is kept**; the windows of every entry; the stages against the stored channel | `scan.json`, `stage_fidelity.json`, `windows.json` |
| `fit` | The linear head of Sprint 3.4 on each window and each fitted stage, by the function `train` of `scripts/train_presence.py`, called in the process of the job | `heads.json` |
| `score` | Every head on the validation windows of the stages it is tested on | `scores.json` |
| `control` | The templates of each arm and the three statistics of its validation windows | `control.json` |
| `position` | Every diagonal model of the CNN per window and, at the last window of each member, after the smoothing of its artifact, on the CPU | `position.json` |
| `rows` | The rows, their pairs with their coverage, the floors, the rows of I-06 by condition, the spread of two fits and the registry | `stage_controls.json`, `fit_spread.json`, `controls_registry.json` |

### Records of the half step

| File, per cell | Schema | Holds |
|---|---|---|
| `stage_controls.json` | `stage-controls/v1` | The rows, the pairs with their coverage, the floor of every row, the blocked rows, the operating point of every window, and every row of the matrix of I-06 by noise level and clutter state |
| `stage_fidelity.json` | `stage-fidelity/v1` | The error and the best complex factor of `o2_pilot_ls` and of `o3_executed` against `o0_reference`, over the set and for each noise level and clutter state, and the share of the stored channel that moves inside a period and across the periods of an entry, for both members of a pair |
| `fit_spread.json` | `fit-spread/v1` | For each seed, what the two fits of the CNN on the equal tensors of `o1_grid` and `o2_pilot_ls` differ by: detections, decisions that differ, and the paired statistic of rule 5. For the linear head, which is deterministic, that the two heads are one |
| `position.json` | `position-controls/v1` | For every diagonal model of the CNN the error of each target-present validation window, with its mean, its percentiles and the shares within 0.5, 1 and 2 m; the same at the last window of each member after the mean of the maps and the Kalman filter of the artifact; and two predictors that read no channel, the centre of the area and the mean training position |
| `controls_registry.json` | `controls-registry/v1` | The 15 heads, each with its window, its stage, its threshold and its hashes, and the templates of the three arms with their calibration windows and their delay bin |

The gate copies these five into its run directory, beside the three of I-06. The protocol draft holds a slot for each head and each template set. The acceptance of 2026-12-11 filled the 36 of them from `controls_registry.json` of the accepted run: each head with its hash, the hash of its budget and its frozen threshold, and each template set with its hash.

### The floors

[Rule 14 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study): an area under the curve of 0.75 on validation windows, declared in the study before the job runs. It is a condition of every row that is an arm of a pair which ranks a chain: every diagonal row of the CNN, including the two that the matrix of I-06 holds on `o0_reference` and `o1_grid`; the delay-Doppler chain on the window of record and on the window of the demonstration at `o2_pilot_ls` and `o3_executed`; and `template_delay`. A row of them under the floor is a blocked row with that reason: it is in no pair, and `make accept-i06` does not accept the step with it. For the entries of 1, 2 and 4 periods, the row of the window of record on `o1_grid` and the two energy statistics the figure is reported beside the row: they are entries of a factor and rank no chain. The floor says that a chain functions. It grades nothing and is never a margin over another arm.

### What I-06 owed its own tool

1. **The approval of a cost is a record.** `python scripts/stage_matrix.py run` launches no stage of the job without `experiments/infocom_ws/matrix/approval.json` (`ws-stage-job-approval/v1`), written by `approve --cost FILE --by NAME` from `cost.json` of `make check-i06`. The approval binds the study, its budget and its sets by their configurations, and nothing that a host measured. It is read before anything is written. A quick job asks for none, and a job whose every stage has its record launches nothing and asks for none: the accepted job ran before the rule and is not run again.
2. **The cost is scaled from what grows.** `cost.json` is now `domain-matrix-cost/v2`. A run of the receiver costs a start and a time per opportunity, taken by least squares from the runs of the quick job where they differ in size (`two_sizes`). A fit costs the time that its loop reports, scaled by the windows and the epochs of the job, and the rest of its process once (`loop`). Where neither separation was measured the whole is scaled and the figure is named an upper estimate (`proportional_upper`). Beside the estimate stands what the kept job of the same plan took, where the host holds it. On the Spark that was 6.2 h beside 2.0 h: [the cost rule after the half step](#the-cost-rule-after-the-half-step).
3. **The parity line states what it counted:** the decisions compared, those that differ between the two runtimes, and how many of those lie at the threshold itself.

### The gate of the half step

`make check-i06` and `make accept-i06` run six unit modules and seven cases of the driver, of which three are of the half step and carry its index in their lines. The quick check runs `cost` as an eighth.

| Case | `make check-i06` | `make accept-i06` |
|---|---|---|
| `controls_job` | Runs the quick job of the half step in the run directory, on the archives of the quick job of I-06 | Finds the job of the half step complete, `results/runs/i06-controls-<hash>` or `--controls-job` |
| `controls_records` | Each cell: the windows of I-06 reproduced; the windows of every entry closed, with one acquisition time; the heads, their samples and their scores by hash; the templates by hash, with the delay bin of the bound; the rows against their checker and the cell list; every count again from the scores, at both targets and by condition; the pairs; the floors; the registry; and what is recorded and not graded | The same |
| `controls_refusals` | The unit vectors of the card on the rows and the templates of the run: a pair of F13 on two stages, a pair of F14 on two windows, on two sets of calibration windows or at two operating points, the delay-Doppler chain beside the CNN, a blocked row or an oracle row as an arm, a template of a validation or a target-present window, a statistic handed a clutter state, a threshold on held-out entries, the common target in integers, and a window that is a template | The same |

The floors are a condition in the mode `matrix`. A quick check reads a few entries, so it writes their floors, holds no row to them and says how many would be blocked.

**Order on the Spark.** (1) `git apply --check`, then `git apply`. (2) `make check-i06`: the quick job of I-06 as before, about three minutes, then the quick job of this step on its archives, and `cost.json`. (3) Review the readings below, and commit. (4) `python scripts/stage_controls.py run`: it reads `results/runs/i06-matrix-dc4bc8fc82e64f67`, and nothing in that directory is removed before the gate has passed, since the gate hashes its files again. (5) `make accept-i06`. Neither target runs the demonstration suite.

<a id="accepted-run-of-the-half-step"></a>

### The accepted run of the half step

Accepted on 2026-12-11 (UTC) as a build acceptance, in one run with the matrix. `make accept-i06` passed on `spark-ecf8` at commit `a798264`, run `i06-spark-ecf8-20261211T045703Z`: 85 PASS, 8 NOTE and no FAIL, 125 unit cases of seven modules with none skipped, 7 of 7 cases and 73 of 73 checks of the driver, 39 of them of the half step, hardware gate closed. The gate launched nothing. It read two jobs: that of I-06, of the plan `dc4bc8fc82e64f67`, every hash and every count again as at its first acceptance, and that of this step, of the plan `971867f556664d11`, which the study file `496cbe7a433c5fdf` and the plan of the first job fix. It did not run the demonstration suite, which it named as owed in a `NOTE` line.

| Run | What ran | Began (UTC) | Took |
|---|---|---|---|
| Quick check `i06-check-spark-ecf8-20261211T042721Z` | 8 of 8 cases and 74 of 74 checks on the applied patch, at commit `8054d00`: the quick job of I-06 as before, the quick job of this step on its archives, and the cost | 2026-12-11 04:27:21 | 3 min 17 s, of which the quick job of this step took about 9 s |
| Job `results/runs/i06-controls-971867f556664d11` | The six stages at both cells, on the CPU, on the tree of the quick check before its commit. It was stopped once by hand during the scan of the second cell and started again by the same command: a scan writes nothing before every capture has passed, so that scan ran whole a second time, and no finished stage ran twice | 2026-12-11, about 04:41 | About 9 min of work |
| Gate `i06-spark-ecf8-20261211T045236Z` | At commit `5f03bb5`. One line failed, `committed tree`: three untracked files lay in the checkout, the archive of a returned run and two tools of the diagnostic. 73 of 73 checks of the driver passed | 2026-12-11 04:52:36 | |
| Gate `i06-spark-ecf8-20261211T045703Z` | The same gate on a clean tree, at commit `a798264`: accepted | 2026-12-11 04:57:03 | 43 s to the end of its driver, of which 36 s are the unit modules |

Nothing below is a result. Every count is a count of the validation windows on which its threshold was frozen, and no line of the gate grades one. The floors are the one condition, and a floor says that a chain functions.

**The job, stage by stage.**

| Stage | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| `scan`: 21 kept captures verified against the record of their replay and read once, the windows of I-06 formed again and compared, then the windows of the five entries | 104 s | 205 s |
| `fit` and `score`: 15 linear heads, each thresholded on the validation negatives of its own arm, and their scores | 4 s, and under 1 s | 4 s. The line of `score` was not kept |
| `control`: the templates of three arms and the three statistics on every window of one period | 3 s | 16 s |
| `position`: the maps of 15 diagonal models of the CNN formed again on the CPU | 62 s | 144 s |
| `rows`: the rows, the pairs and the floors through their checker | 2 s | 2 s |

The times of `scan`, `position` and `rows` are those of the records. The others are the lines that the job printed. The size of the job directory was not measured.

**The windows of I-06, formed again.** The windows that I-06 built were formed again from the 21 kept captures of each cell, with the code of that step, before a window of this step was kept. They are those that the job wrote, by their vector and their label: 5,760 of 5,760 training and 2,304 of 2,304 validation windows on each of `o0_reference`, `o1_grid`, `o2_pilot_ls` and `o3_executed`, 8,064 of 8,064 for each stage at both cells. The tensors of `o1_grid` and of `o2_pilot_ls` are equal by hash on every one of them.

**The entries and their operating points**, which are the same at both cells.

| Entry | Samples of a window | Acquisition time | Windows of a member | Validation negatives | Target of rule 2, alerts it allows | Alerts that 5 of 144 allow |
|---|---|---|---|---|---|---|
| `p1`, one period | 6 | 1.35 ms | 8 | 1,152 | 0.01: 11 | 40 |
| `p2`, two periods | 12 | 6.35 ms | 4 | 576 | 0.01: 5 | 20 |
| `p4`, four periods | 24 | 16.35 ms | 2 | 288 | 5 of 288, 0.0174: 5 | 10 |
| `p8`, eight periods, the window of record | 48 | 36.35 ms | 1 | 144 | 5 of 144, 0.0347: 5 | 5 |
| `p8s1`, the window of Sprint 3.4 | 8 | 35.03 ms | 1 | 144 | 5 of 144, 0.0347: 5 | 5 |

An entry with fewer than the 500 negatives that rule 2 needs is thresholded at 5 alerts of its own negatives and is ranked beside nothing at 0.01. The pairs of F13 are stated at 5 of 144, which every entry resolves, with the alerts counted in integers.

**The delay-Doppler chain by window: F1 on the window of record, and F13.** Each cell of the table holds the area under the curve, then the detected target-present validation windows at the target of the entry with those at 10, 20 and 30 dB in brackets, then the detected at 5 of 144. The row fitted on `o1_grid` has the counts of the row on `o2_pilot_ls` in every entry: the two heads have the same weights, the same normalizer and the same threshold.

| Entry | `demo_20mhz`, `o2_pilot_ls` | `demo_20mhz`, `o3_executed` | `ota_100mhz`, `o2_pilot_ls` | `ota_100mhz`, `o3_executed` |
|---|---|---|---|---|
| `p1` | 0.6201; 213 of 1,152 (3, 50, 160); 258 | 0.6284; 223 of 1,152 (5, 50, 168); 260 | 0.7255; 420 of 1,152 (11, 91, 318); 478 | 0.7242; 420 of 1,152 (11, 91, 318); 471 |
| `p2` | 0.8823; 426 of 576 (63, 171, 192); 439 | 0.8927; 434 of 576 (69, 173, 192); 437 | 0.9588; 505 of 576 (122, 191, 192); 511 | 0.9581; 504 of 576 (121, 191, 192); 511 |
| `p4` | 0.9717; 259 of 288 (68, 95, 96); 262 | 0.9703; 261 of 288 (70, 95, 96); 266 | 1.0000; 288 of 288 (96, 96, 96); 288 | 1.0000; 288 of 288 (96, 96, 96); 288 |
| `p8` | 1.0000; 144 of 144 (48, 48, 48); 144 | 1.0000; 144 of 144 (48, 48, 48); 144 | 1.0000; 144 of 144 (48, 48, 48); 144 | 1.0000; 144 of 144 (48, 48, 48); 144 |
| `p8s1` | 0.9737; 133 of 144 (37, 48, 48); 133 | 0.9768; 136 of 144 (40, 48, 48); 136 | 0.9996; 143 of 144 (47, 48, 48); 143 | 0.9996; 143 of 144 (47, 48, 48); 143 |

- **What the chain detects is set by the time it observes.** In 36.35 ms it detects every target at both cells and at every noise level, with 5 alerts of 144. In 16.35 ms it misses 28 and 26 of 96 at 10 dB and one at 20 dB at `demo_20mhz`, and none at `ota_100mhz`. In 6.35 ms it detects 74 and 75 percent at `demo_20mhz` and 88 percent at `ota_100mhz`. In 1.35 ms, the window of the CNN, it detects 18 and 19 percent and 36 percent, three in four of them at 30 dB, with an area under the curve of 0.62 to 0.63 and 0.72 to 0.73: under the floor, which is reported for this entry and is no condition of it.
- **The two receiver stages give this chain the same counts.** `o3_executed` and `o2_pilot_ls` differ by at most 10 detections at `demo_20mhz` and by at most 1 at `ota_100mhz` at the target of an entry, and by at most 4 and 7 at 5 of 144. The receiver's estimator takes about 7.5 dB of noise out, and a detector that integrates over its window takes it out as well. Whether a difference is there is read on held-out entries, with its interval.
- **The window of the demonstration loses at 10 dB what the five other symbols of a period give:** 133 and 136 of 144 at `demo_20mhz`, 37 and 40 of 48 at 10 dB, and 143 of 144 at `ota_100mhz`, where the window of record detects 144.
- **The window of record is at its ceiling off its diagonal as well.** The nine cells of trained stage by tested stage on `p8` have an area under the curve of 1.0000 and detect 144 of 144 with 5 alerts, at both cells: three rows of F1 and six exploratory rows a cell. The two pairs of F1 for this chain therefore rank no stage on validation entries.

**The oracle rows.** On `o0_reference` every target-present window of every entry holds moving power and every target-absent window holds none: 1,152, 576, 288, 144 and 144 detected of as many, no alert and no window missing, at both cells. Nothing is fitted on the stored channel, and the row is an arm of no pair.

**The detector on one window and one background: F14.** One TDD period, the 2,880 target-absent training windows of the set as the background, and 1,152 target-absent and 1,152 target-present validation windows for each arm. `template_energy` reads the one template that the artifact of the CNN holds, the mean over the three clutter states. The two other statistics read one template for each clutter state and take the nearest from the window alone.

| Cell and arm | Detector | Templates | AUC | Detected of 1,152 with 11 alerts (rule 2) | Of them at 10, 20 and 30 dB | The 11 alerts at 10, 20 and 30 dB | Detected with 40 alerts (5 of 144) |
|---|---|---|---|---|---|---|---|
| `demo_20mhz`, `o2` | The CNN, seeds 20261213, 20261214, 20261215 | 1 | 0.9982, 0.9996, 0.9947 | 1,137, 1,145, 1,109 | 377, 376, 384 (first seed) | 11, 0, 0 (first seed) | 1,141, 1,147, 1,120 |
| `demo_20mhz`, `o2` | `template_energy` | 1 | 0.4861 | 157 | 42, 61, 54 | 11, 0, 0 | 177 |
| `demo_20mhz`, `o2` | `template_energy_nearest` | 3 | 0.8918 | 744 | 361, 217, 166 | 11, 0, 0 | 763 |
| `demo_20mhz`, `o2` | `template_delay` | 3 | 0.9999 | 1,151 | 383, 384, 384 | 11, 0, 0 | 1,151 |
| `demo_20mhz`, `o3` | The CNN, seeds 20261213, 20261214, 20261215 | 1 | 0.9959, 0.9913, 0.9953 | 1,119, 1,103, 1,120 | 377, 363, 379 (first seed) | 11, 0, 0 (first seed) | 1,132, 1,117, 1,131 |
| `demo_20mhz`, `o3` | `template_energy` | 1 | 0.4896 | 177 | 43, 71, 63 | 11, 0, 0 | 191 |
| `demo_20mhz`, `o3` | `template_energy_nearest` | 3 | 0.9726 | 1,040 | 384, 315, 341 | 11, 0, 0 | 1,050 |
| `demo_20mhz`, `o3` | `template_delay` | 3 | 0.9997 | 1,150 | 382, 384, 384 | 5, 5, 1 | 1,151 |
| `demo_20mhz`, `o3-deployed` | The CNN, seeds 20261213, 20261214, 20261215 | 1 | 0.9984, 0.9991, 0.9993 | 1,139, 1,137, 1,139 | 381, 375, 383 (first seed) | 11, 0, 0 (first seed) | 1,142, 1,145, 1,146 |
| `demo_20mhz`, `o3-deployed` | `template_energy` | 1 | 0.4896 | 177 | 43, 71, 63 | 11, 0, 0 | 191 |
| `demo_20mhz`, `o3-deployed` | `template_energy_nearest` | 3 | 0.9728 | 1,043 | 384, 317, 342 | 11, 0, 0 | 1,050 |
| `demo_20mhz`, `o3-deployed` | `template_delay` | 3 | 0.9999 | 1,150 | 382, 384, 384 | 4, 6, 1 | 1,151 |
| `ota_100mhz`, `o2` | The CNN, seeds 20261213, 20261214, 20261215 | 1 | 0.9997, 1.0000, 1.0000 | 1,150, 1,152, 1,152 | 384, 384, 382 (first seed) | 11, 0, 0 (first seed) | 1,150, 1,152, 1,152 |
| `ota_100mhz`, `o2` | `template_energy` | 1 | 0.5950 | 287 | 69, 112, 106 | 11, 0, 0 | 296 |
| `ota_100mhz`, `o2` | `template_energy_nearest` | 3 | 0.9059 | 824 | 384, 252, 188 | 11, 0, 0 | 824 |
| `ota_100mhz`, `o2` | `template_delay` | 3 | 1.0000 | 1,152 | 384, 384, 384 | 11, 0, 0 | 1,152 |
| `ota_100mhz`, `o3` | The CNN, seeds 20261213, 20261214, 20261215 | 1 | 1.0000, 1.0000, 0.9991 | 1,152, 1,152, 1,146 | 384, 384, 384 (first seed) | 11, 0, 0 (first seed) | 1,152, 1,152, 1,147 |
| `ota_100mhz`, `o3` | `template_energy` | 1 | 0.6000 | 319 | 70, 126, 123 | 11, 0, 0 | 330 |
| `ota_100mhz`, `o3` | `template_energy_nearest` | 3 | 0.9971 | 1,140 | 384, 375, 381 | 11, 0, 0 | 1,140 |
| `ota_100mhz`, `o3` | `template_delay` | 3 | 1.0000 | 1,152 | 384, 384, 384 | 6, 5, 0 | 1,152 |
| `ota_100mhz`, `o3-deployed` | The CNN, seeds 20261213, 20261214, 20261215 | 1 | 1.0000, 1.0000, 1.0000 | 1,152, 1,151, 1,152 | 384, 384, 384 (first seed) | 11, 0, 0 (first seed) | 1,152, 1,152, 1,152 |
| `ota_100mhz`, `o3-deployed` | `template_energy` | 1 | 0.6000 | 319 | 70, 126, 123 | 11, 0, 0 | 330 |
| `ota_100mhz`, `o3-deployed` | `template_energy_nearest` | 3 | 0.9972 | 1,140 | 384, 375, 381 | 11, 0, 0 | 1,140 |
| `ota_100mhz`, `o3-deployed` | `template_delay` | 3 | 1.0000 | 1,152 | 384, 384, 384 | 7, 4, 0 | 1,152 |

- **A statistic without a model detects on one period what the CNN detects.** `template_delay` detects 1,151, 1,150 and 1,150 of 1,152 on the three arms at `demo_20mhz` and 1,152 on each at `ota_100mhz`. The CNN detects 1,103 to 1,145 and 1,146 to 1,152 over its arms and seeds. On no arm does a seed of the CNN detect more than the statistic, and at `ota_100mhz` six of nine detect as many.
- **With the one template of the CNN the energy of its input is at chance:** an area under the curve of 0.486 to 0.490 at `demo_20mhz` and of 0.595 to 0.600 at `ota_100mhz`. What it puts above its threshold follows the state of the room and not the target: 8, 145 and 4 of 384 target-present windows in the empty room, with the cabinet and with the cabinet and the panel, on `o2` at `demo_20mhz`.
- **With a template for each state the same energy detects, and it holds no operating point across noise levels.** `template_energy_nearest` detects 744 of 1,152 on `o2` and 1,040 on `o3` at `demo_20mhz`, 824 and 1,140 at `ota_100mhz`. On `o2` it detects more at 10 dB than at 30 dB, 361, 217 and 166 of 384: the energy is not normalized by a noise estimate, and its one threshold is set by the negatives of 10 dB. On the receiver's estimate, with about 7.5 dB less noise, the same statistic misses 112 and 12.
- **One threshold over a set is the operating point of the set and of no condition.** The 11 alerts of the CNN lie at 10 dB on 16 of the 18 pairs of arm and seed, and none lies at 30 dB. In the matrix of I-06, 421 of the 429 alerts of the 51 cells of the CNN at `demo_20mhz` lie at 10 dB and 427 of 429 at `ota_100mhz`. For an arm whose 11 alerts all lie at 10 dB that is 11 of 384 there, 2.9 percent, and none of 768 at 20 and 30 dB. The alerts of `template_delay` on the receiver's estimate are spread over the noise levels.

**The pairs and the floors.** 23 pairs a cell pass their checker with full coverage: 2 of F1 and 12 of F13, each joined by member on 288 of 288, and 9 of F14 on 2,304 of 2,304 windows. The floor of rule 14, an area under the curve of 0.75 on validation windows, is a condition of 12 rows a cell: the diagonal rows of the CNN, the delay-Doppler chain on `p8` and `p8s1` at `o2_pilot_ls` and `o3_executed`, and `template_delay`. The least of them is 0.9317 at `demo_20mhz`, the CNN fitted and tested on the stored channel, and 0.9991 at `ota_100mhz`. No row is blocked. Of the 23 rows for which the figure is reported and is no condition, six lie under it at each cell: the three rows of `p1` and the three of `template_energy`.

**The stages against the stored channel.** The error of a stage on the pilot support, as a share of the power of `o0_reference`, over 24,192 opportunities of the training and the validation entries of each cell.

| Noise level of the set | `demo_20mhz`: `o2_pilot_ls`, `o3_executed`, the difference | `ota_100mhz`: `o2_pilot_ls`, `o3_executed`, the difference |
|---|---|---|
| 10 dB | -12.87 dB, -20.41 dB, 7.54 dB over 8,064 opportunities | -12.89 dB, -20.46 dB, 7.57 dB over 8,064 opportunities |
| 20 dB | -22.82 dB, -30.35 dB, 7.54 dB over 8,064 opportunities | -22.84 dB, -30.40 dB, 7.56 dB over 8,064 opportunities |
| 30 dB | -32.79 dB, -40.16 dB, 7.36 dB over 8,064 opportunities | -32.81 dB, -40.29 dB, 7.48 dB over 8,064 opportunities |
| Every opportunity | -17.16 dB, -24.70 dB, 7.54 dB over 24,192 opportunities | -17.18 dB, -24.74 dB, 7.56 dB over 24,192 opportunities |

The pilot least squares lies 2.8 to 2.9 dB under the noise level of its set, and the receiver's estimate 7.4 to 7.6 dB under the pilot least squares, at every noise level and in every clutter state alike. The best complex factor of either stage against the reference is a gain of 0.010 to 0.012 dB with a phase under 0.004 degrees: the stages are in one unit, and a model that is fitted on one and tested on another meets another noise level and no other scale.

**How much of the channel moves.** The share of the power of the stored channel that is not its mean over time, over the 504 target-present members of a cell: in the median -59.72 dB inside one period and -33.06 dB across the eight periods of an entry at `demo_20mhz`, and -58.96 dB and -32.26 dB at `ota_100mhz`. It is exactly zero for every target-absent member, which is why the oracle rows are quiet and why a window of one period gives a chain without a template nothing to read.

**The spread of a fit.** Two fits of the CNN on one seed, one on the tensors of `o1_grid` and one on those of `o2_pilot_ls`, which are equal by hash. The interval is the paired statistic of rule 5 on the detected share, resampled 10,000 times over the 144 episodes with the seed 20261209.

| Cell | Seed | Tested on | Decisions that differ, of 2,304 | Detected by the fit on `o1_grid` and by the fit on `o2_pilot_ls`, of 1,152 | Detections that differ | Difference of the detected share, with its 95 percent interval | Interval excludes zero |
|---|---|---|---|---|---|---|---|
| `demo_20mhz` | 20261213 | `o2_pilot_ls` | 29 | 1,128 and 1,137 | 9 | -0.0078, [-0.0208, +0.0043] | no |
| `demo_20mhz` | 20261213 | `o3_executed` | 70 | 1,078 and 1,134 | 56 | -0.0486, [-0.0755, -0.0260] | yes |
| `demo_20mhz` | 20261214 | `o2_pilot_ls` | 31 | 1,128 and 1,145 | 17 | -0.0148, [-0.0339, -0.0009] | yes |
| `demo_20mhz` | 20261214 | `o3_executed` | 46 | 1,101 and 1,135 | 34 | -0.0295, [-0.0521, -0.0122] | yes |
| `demo_20mhz` | 20261215 | `o2_pilot_ls` | 51 | 1,116 and 1,109 | 7 | +0.0061, [-0.0087, +0.0226] | no |
| `demo_20mhz` | 20261215 | `o3_executed` | 78 | 1,100 and 1,072 | 28 | +0.0243, [+0.0035, +0.0469] | yes |
| `ota_100mhz` | 20261213 | `o2_pilot_ls` | 16 | 1,152 and 1,150 | 2 | +0.0017, [+0.0000, +0.0052] | no |
| `ota_100mhz` | 20261213 | `o3_executed` | 17 | 1,152 and 1,149 | 3 | +0.0026, [+0.0000, +0.0078] | no |
| `ota_100mhz` | 20261214 | `o2_pilot_ls` | 18 | 1,152 and 1,152 | 0 | +0.0000, [+0.0000, +0.0000] | no |
| `ota_100mhz` | 20261214 | `o3_executed` | 22 | 1,152 and 1,152 | 0 | +0.0000, [+0.0000, +0.0000] | no |
| `ota_100mhz` | 20261215 | `o2_pilot_ls` | 14 | 1,152 and 1,152 | 0 | +0.0000, [+0.0000, +0.0000] | no |
| `ota_100mhz` | 20261215 | `o3_executed` | 18 | 1,152 and 1,152 | 0 | +0.0000, [+0.0000, +0.0000] | no |

- **Two fits of one seed on the same bytes differ in 29 to 78 of 2,304 decisions at `demo_20mhz` and in 14 to 22 at `ota_100mhz`.** Their detections differ in 7 to 56 of 1,152 and in 0 to 3.
- **At `demo_20mhz` the paired interval of rule 5 excludes zero in four of the six comparisons, between two fits that read the same data.** A difference between two rows of the CNN that is of this size is therefore no effect of a stage, whatever its interval says. [Rule 15 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) asks a difference to exceed this spread before it is claimed, and this table is the number that it is held against. At `ota_100mhz` no interval excludes zero, at the ceiling of the cell.
- **The linear head has no spread.** Its fit is deterministic: on every entry the heads of `o1_grid` and of `o2_pilot_ls` have the same weights and the same normalizer, and their thresholds differ by 0.

**The position of the CNN.** The error of the position of the map on the target-present validation windows of the 15 diagonal models of a cell, each row over three seeds. The maps were formed again on the CPU, and the largest difference of a logit from the one that the job of I-06 wrote is 0 on 1,152 of 1,152 windows of every model, where 0.0001 is declared. The smoothing is that of the artifact, the mean of the maps of a member and then a Kalman filter. An artifact declares ten maps, and a member holds eight.

| Cell and arm | Per window, 1,152 of each model: mean, median and 95th percentile of the error, m | Within 0.5, 1 and 2 m, percent | Last window of a member after the mean of its 8 maps, 144: mean and median, m | Within 1 m, percent | With the Kalman filter: mean, m | Within 1 m, percent |
|---|---|---|---|---|---|---|
| `demo_20mhz`, `o0` | 2.41 to 2.73; 1.73 to 2.12; 6.23 to 6.80 | 8.1 to 13.3; 24.3 to 30.6; 48.2 to 55.1 | 2.18 to 2.69; 1.47 to 1.87 | 25.0 to 35.4 | 2.24 to 2.66 | 24.3 to 31.2 |
| `demo_20mhz`, `o1` | 2.42 to 2.57; 1.80 to 1.91; 6.29 to 7.01 | 11.5 to 12.2; 27.4 to 28.9; 51.5 to 54.7 | 2.25 to 2.44; 1.54 to 1.83 | 29.2 to 31.9 | 2.28 to 2.48 | 28.5 to 30.6 |
| `demo_20mhz`, `o2` | 2.45 to 2.53; 1.86 to 2.06; 6.18 to 6.67 | 9.5 to 14.0; 26.6 to 31.7; 47.5 to 53.1 | 2.26 to 2.46; 1.66 to 2.06 | 27.1 to 34.0 | 2.38 to 2.45 | 25.0 to 29.9 |
| `demo_20mhz`, `o3` | 2.41 to 2.46; 1.75 to 1.79; 6.21 to 6.53 | 11.5 to 12.8; 29.2 to 30.1; 53.6 to 54.6 | 2.26 to 2.31; 1.55 to 1.73 | 29.9 to 34.0 | 2.24 to 2.31 | 29.2 to 31.9 |
| `demo_20mhz`, `o3-deployed` | 2.37 to 2.55; 1.79 to 2.08; 6.26 to 6.51 | 10.2 to 12.9; 27.3 to 28.7; 48.3 to 55.6 | 2.18 to 2.44; 1.63 to 1.92 | 27.1 to 31.9 | 2.31 to 2.46 | 26.4 to 27.8 |
| `ota_100mhz`, `o0` | 2.30 to 2.51; 1.70 to 2.10; 6.00 to 6.58 | 10.1 to 11.3; 25.4 to 28.5; 48.9 to 55.0 | 2.19 to 2.45; 1.62 to 1.98 | 28.5 to 33.3 | 2.25 to 2.49 | 25.7 to 29.2 |
| `ota_100mhz`, `o1` | 1.95 to 2.26; 1.47 to 1.75; 5.34 to 6.81 | 10.9 to 17.4; 30.3 to 38.5; 56.6 to 62.8 | 1.83 to 2.19; 1.38 to 1.58 | 32.6 to 38.2 | 1.82 to 2.19 | 30.6 to 37.5 |
| `ota_100mhz`, `o2` | 1.97 to 2.25; 1.45 to 1.72; 5.32 to 5.67 | 9.8 to 14.9; 30.3 to 33.8; 54.3 to 64.5 | 1.75 to 2.03; 1.26 to 1.49 | 33.3 to 36.8 | 1.80 to 2.09 | 35.4 to 38.2 |
| `ota_100mhz`, `o3` | 1.97 to 2.18; 1.48 to 1.82; 5.23 to 5.36 | 12.6 to 15.5; 28.8 to 33.3; 52.7 to 62.8 | 1.78 to 2.06; 1.38 to 1.86 | 34.7 to 36.1 | 1.83 to 2.13 | 28.5 to 36.8 |
| `ota_100mhz`, `o3-deployed` | 2.00 to 2.15; 1.61 to 1.65; 5.17 to 5.73 | 11.4 to 15.7; 32.3 to 32.5; 57.5 to 61.3 | 1.84 to 2.03; 1.44 to 1.57 | 33.3 to 36.8 | 1.90 to 2.03 | 32.6 to 35.4 |
| A predictor that always answers the centre of the area, (4.00, 6.50) m | 2.72; 2.69; 4.97 | 2.1; 12.5; 30.5 | 2.72; 2.67 | 12.5 | | |
| A predictor that always answers the mean position of the training entries, (3.61, 6.09) m | 2.76; 2.62; 5.04 | 2.1; 10.4; 31.2 | 2.76; 2.62 | 10.4 | | |

- **Per window the map is within 1 m on 24.3 to 31.7 percent of the windows at `demo_20mhz` and on 25.4 to 38.5 percent at `ota_100mhz`,** where a predictor that reads no channel and always answers the centre of the area is on 12.5 percent. The published system is on 65.3 percent per prediction, and on 78.6 percent with a mean of 73.3 cm after the mean of ten maps and a Kalman filter.
- **In the mean the map gains little on the centre at `demo_20mhz`:** 2.37 to 2.73 m against 2.72 m, and the worst of its 15 models is no better. Its median is better, 1.73 to 2.12 m against 2.69 m, and its tail is worse, 6.18 to 7.01 m at the 95th percentile against 4.97 m: where the map is wrong it answers far away. At `ota_100mhz` the mean is 1.95 to 2.51 m and the median 1.45 to 2.10 m.
- **Smoothing over the eight windows of a member moves these figures by a few points:** within 1 m on 25.0 to 35.4 and 28.5 to 38.2 percent after the mean of the maps, and on 24.3 to 31.9 and 25.7 to 38.2 percent with the Kalman filter. The error of the map is therefore not noise that eight windows average out. The model was fitted on 2,880 target-present training windows of 10 trajectories at each cell, and a larger set is left to the twin.
- **No claim of position at the published accuracy is made from these rows.** The position is what the model adds to the statistic of F14, which gives none, and the paper states it with the predictor beside it.

<a id="beside-the-two-diagnostics"></a>

**Beside the two diagnostics.** The gate holds no figure of [the diagnostic](#diagnostic-of-the-kept-job) as an expectation, so the comparison is made here. Every figure that the two runs of the tool stated is that of the accepted run: the reproduction of 8,064 of 8,064 windows for each stage; the area under the curve and the detections of the delay-Doppler chain in each of its five windows on both stages and at both cells, with their counts by noise level; the three statistics on the input of the CNN, 1,151 and 1,152 of 1,152 for the delay statistic and 0.486 and 0.595 for the energy with the one template; the error of the two stages at each noise level; the share of the channel that moves; the 29 to 78 and 14 to 22 decisions between two fits; and the position per window, with the predictor of the centre. None differs. What the half step adds to them is the second target, the pairs and their coverage, the floors as a condition, the paired intervals of the spread, the smoothed position, the arm of the deployed entry, and the gate.

### What the runs of the half step showed on the Spark

Four runs. The quick check and the job passed on their first start, the first gate failed on one line that is no line of the code, and the second gate accepted.

- **Everything that a development host could not show held as built.** The job reads a kept capture from a disk as its stand-in had answered for it, and verifies each against the record of its replay. The windows of I-06 are reproduced on every stage at `ota_100mhz` as at `demo_20mhz`. The logits formed again on the CPU are those that the job of I-06 wrote on the GPU, with a largest difference of 0. Every floor that is a condition passes.
- **The job needs no approval and holds no lock,** and it was stopped and started again without a second run of a finished stage. It is about 9 min of work beside the 2 h 2 min of the job that it reads.
- **The first gate failed on `committed tree`.** An archive of a returned run and the two tools of the diagnostic lay untracked in the checkout. The gate named them in `git-status.txt`, ran every other line, and passed 73 of 73 checks of the driver. With the three files outside the checkout the same gate accepted five minutes later. [The testing page](../dev/TESTING.md#when-a-run-fails) holds the rule: evidence and the tools of a diagnostic stay outside the checkout.
- **One thing of the patch is still wrong, and no check fails on it:** the hours of `cost.json`, below.

<a id="the-cost-rule-after-the-half-step"></a>

### The cost rule after the half step

The quick check of 2026-12-11 wrote `cost.json` by the rule that this step rewrote, `domain-matrix-cost/v2`, and beside it what the kept job of the same plan took on the same host.

| | `demo_20mhz` | `ota_100mhz` | Both |
|---|---|---|---|
| Estimated by the rule | 2.5 h: replay 0.40 h, fits 1.99 h, scoring 0.06 h | 3.7 h: replay 0.62 h, fits 2.84 h, scoring 0.24 h | 6.2 h |
| Measured on the kept job | 0.35 h. [Its stages](#the-job-stage-by-stage): replay 5 min 16 s, fits 13 min 35 s | 1.65 h: replay 17 min 7 s, fits 67 min 23 s | 2.0 h |

The estimate is three times the job, where the rule of I-06 was 30 times. Two causes remain, and both are in what the quick job measures and not in the arithmetic of the rule.

1. **The three first steps of a fit are no rate.** A fit of the quick job is three steps of the optimizer, and its loop reports 0.20 to 0.41 s for them. The rule scales that by the windows and the epochs of the job (`loop`), as rule 16 of the testing page asks. The first steps of a fit on the GPU hold what is paid once inside the loop, so the scaled figure is 1.99 h for the fits of `demo_20mhz`, which took 13 min 35 s, and 2.84 h for those of `ota_100mhz`, which took 67 min 23 s: nine times and two and a half times.
2. **The runs of the quick job are of one size.** Its five runs of the receiver hold 96 opportunities each. The separation of a start from a time per opportunity needs two sizes (`two_sizes`), so the rule fell back to scaling the whole run (`proportional_upper`) and wrote 0.40 h and 0.62 h for replays that took 0.09 h and 0.29 h.

It is recorded and not corrected by this step, for three reasons. The job that the rule estimates is complete and is not run again, and the measured time stands beside the estimate in the same line, so no review is misled by it. The size of the quick job is a field of `matrix.json`, an input of a plan hash that is not edited once its job has run. And the correction is a change of what a quick job runs, two sizes and a longer fit, which only a run on the host shows to be right. **The next step whose job launches the receiver or fits a model declares, in a study of its own, a quick job with runs of two sizes and a fit long enough for its loop to reach its rate, and holds its cost against the measured stages of this job** ([rule 23 of the testing page](../dev/TESTING.md)).

### What a development host showed of the half step

A development host has no receiver, no archive and no set, so it showed mechanisms and no figure of the sets. **Shown:** 55 unit cases of the three new modules with none skipped, and the unit modules of I-06, of the protocol and of the plan documents as amended. The vectors of the card hold: the sample times, the acquisition times, the power behind the window mean, the alerts of 5 of 144 in integers, the delay bins at both cells, the energies of a window that is a template, the signs of a return in phase and against the background, and every refusal. On a stand-in of the kept job, for one cell on a small grid with three clutter states, two noise levels and a walker, built by the stages of `scripts/stage_matrix.py` behind a model of the receiver, the six stages of the job ran as they are: the windows of I-06 were reproduced, 288 of 288 on each stage; a changed sample time of one record failed that comparison and named the window; 38 rows and 23 pairs passed their checker; the three cases of the driver passed, 29 checks in all; and each seeded fault failed its own check and no other. A second stand-in with three validation entries, fewer than a target needs, ran the branch that a quick check on the Spark takes for the window of eight periods. `static` passes and the driver resolves with `--plan` in both modes. **Not shown:** the reading of a kept capture from a disk, since the stand-in answers that seam with records of its own; every size and every time at `ota_100mhz`; whether the logits formed again on the CPU are those that the job wrote; and every figure of the sets, the floors among them. The quick check was not started, and neither suite was run. The Spark answered each of these on its first run: [what the runs of the half step showed](#what-the-runs-of-the-half-step-showed-on-the-spark).

<a id="readings-of-the-card-of-the-half-step-to-confirm"></a>

### Readings of the card of the half step, as accepted

The study lists them under the words *to confirm* and keeps those words: the study file is an input of the plan hash and is not edited once its job has run. **The step was accepted on 2026-12-11 with every reading as built.** The owner changed none, and the run gave no reason to change one. A reading that is changed later is changed by the study record of a later step, and this page then says so.

1. **Windows.** Every entry reads every DM-RS symbol of the uplink slots of its periods, without overlap, with `window_mean` and `ndft` on the declared grid; the fifth is the window of Sprint 3.4, and its static step is `window_mean`, as that sprint accepted it.
2. **Reproduction in the same pass.** A kept capture is read once: the windows of I-06 are formed again from it and compared before the windows of this step from that capture are kept, and nothing is written before every capture has passed.
3. **The fit runs in the process of the job**, through the function `train` of the accepted tool, and not as a process of its own.
4. **An oracle row for every entry**, of which that of the window of record realizes the cell of F1.
5. **Two targets for every row**, and the pairs of F13 at 5 of 144. A pair of F1 and a pair of F14 are stated at the target of rule 2.
6. **The arms of the control** are `o2`, `o3` and the deployed entry, and `o1` is recorded as the bytes of `o2`. The energy statistic reads the pooled template of the artifact, and the two others one template for each clutter state.
7. **The floor** is a condition of the rows named above and a reported figure for the others.
8. **The spread of a fit** is read between the fits on `o1` and on `o2`, tested on `o2` and on `o3`.
9. **The position** is formed again on the CPU, and its logits are held against those of the job within a declared tolerance, as a line that is not graded.
10. **Training and validation entries alone.** Every count is that of the windows its threshold was frozen on.

Five more choices were made in the build and are no reading of the study. (a) The axis `window_periods` is named by the cells of F13 alone, and every other cell says under `not_named` which window its chain reads, so that no pair of another family changes. (b) A statistic is an entry of the axis `detector`, a cell that names one names no model and no head, and the pair checker does not compare those two axes between a statistic and a detector that has both. (c) The Framework's cells of both families are planned cells of I-10, 72 of them, each paired as F9 pairs a row: on the Spark with the row of DeepSig-OCUDU, and on the station with the row of the Spark. (d) The cells of the delay-Doppler chain in F1 and the cell `pusch_dmrs` of F3 name I-06.5 as the step that builds them, so the matrix of I-06 realizes 20 cells and the rows of this step 54. (e) The job of this step asks for no recorded approval: it is minutes on the CPU, about 9 on the Spark.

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
4. **The window of the delay-Doppler branch is one TDD period**, as the approved budget of I-03 counts it. Its six samples span about 1.4 ms, so the Doppler of a walker is not resolved inside a window and nothing moves in it: static removal by the window mean would leave noise alone, and nothing at all of a target-absent window of `o0_reference`. The static step is therefore `none`, and the head reads the delay profile of the window. A window of eight periods, as Sprint 3.4 accepted it, restores the Doppler axis, gives 144 validation negatives and resolves 0.035. This reading decides what the delay-Doppler rows can show, and [the run measured that they show nothing](#found-by-the-run-and-open). **Withdrawn on 2026-12-11**: [the diagnostic showed what it leaves the head to read](#why-the-delay-doppler-rows-are-at-chance), and I-06.5 removes the window mean on windows of 1, 2, 4 and 8 periods, of which eight is the window of record.
5. **A cell off the diagonal is thresholded on the stage it reads.**
6. **Budget.** The architecture, the loss and the optimizer of Sprint 3.5 with 100 epochs for every arm and seed. The quick check writes what that costs before the job is started.
7. **Export.** The deployed entry of the seed of record alone is exported and built. Parity and the latency are read on validation archives.
8. **Groups.** Training and validation alone, so the matrix is no result.

## Left to the twin, and to later steps

The Transformer, the FP16 export, the encoders fitted on SRS and the graded rows of the further chain families stay in the twin. The paired analysis of the rows on `held_out`, with its intervals, is read under the frozen protocol and is no part of this step: the logits of every window are kept so that it reads windows. I-07 and I-09 fit the other sources on the tool of this step, and I-08 and I-09 fit the delay-Doppler branch as I-06.5 leaves it. I-10, I-12, I-15 and I-16 carry the rows of I-06.5 to the Framework's receiver and to the station.

## Where to start when the gate fails

| Line | Look at |
|---|---|
| `job probe` or a stopped job | `job.log` and the file the message names. A replay: `records/<run>/native.log` and `consumer-o2.log`, `consumer-o3.log`. A fit: `fits/<chain>/<arm>/<seed>.log`. The engine: `export/engine.log` |
| No reference entry binds the transmit grids | Name it: `--reference-entry CELL=DIR`, as `--driver-args` of the gate |
| `control` | `replay.json`, `control.found`: the count beyond the tolerance and the largest difference. A difference means the grid formed offline is not the grid the receiver stored |
| `windows` | `replay.json`, `accounts`: the realization without a window and the last answer of its stream |
| `recount` | A score file or a row changed after the job wrote it |
| `controls_job probe` or a stopped job of the half step | `controls.log` and `controls-error.txt`, or the message of `scripts/stage_controls.py run`. The job is resumed by the same command |
| The windows of I-06 formed again are not those that the job wrote | The message names the capture, the stage and the first window. A file of the kept job changed, or the tree forms a window otherwise than the tree that ran the job |
| `controls_records` ... `heads`, `templates` or `rows` | A file of the job of the half step changed after it was written: the detail names it |
| `controls_records` ... `floors` | `stage_controls.json`, `floors` and `blocked`: the row, its area under the curve and the reason. A chain under its floor is repaired or its row is given up, and the study that declares the floor is not edited to pass |
| `stage_matrix.py run` refuses to start | `experiments/infocom_ws/matrix/approval.json` is absent or binds another study: review `cost.json` and record the approval |
| `parity` | `runtime_parity.json`, `captures.<run>.problems` |
| `recorded` | `runtime_parity.json`, `latency.problem`, and `export/live/native.log` |
