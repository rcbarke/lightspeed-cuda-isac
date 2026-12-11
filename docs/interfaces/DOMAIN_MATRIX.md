# The stage matrix: four receiver stages on one pilot support, two chains, and their rows

Implementation index I-06 of the [workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06), a lean pass of Sprint 6.7 (`domain_matrix`) for the hypotheses H1 and H2, with the cuSense-like CNN of Sprint 6.5 as its reference entry at both [cells](CELL_PROFILE.md). The step was **accepted on 2026-12-11 (UTC) as a build acceptance**: [the accepted run](#accepted-run) holds its figures. A [diagnostic of the kept job](#diagnostic-of-the-kept-job) on the same day showed why its delay-Doppler rows are at chance and what its CNN rows rest on, and [what is established and what is open](#found-by-the-run-and-open) says which rows may be read: **the rows of the cuSense-like chain stand, and the rows of the delay-Doppler branch are replaced before one of them is reported.** A second diagnostic measured what a statistic without a model detects on the input of the CNN, the owner took the four open decisions on it, and the half step [I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) builds them before I-07. This page holds its design, its records, the order of its run on the Spark and the readings of its card, which the owner confirmed. It adds modules and edits no accepted file.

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

The gate of this step grades no detection count, so it passed a chain that is at chance. On 2026-12-11 a read-only tool was therefore run on the job that the gate had read: run `results/runs/i06-diag-20261211T020412Z` on `spark-ecf8`, a few minutes on the CPU, of which the archives of the two cells took 48 s and 156 s to read. It read the records of the job, the kept archives of the replay and the entries of the two sets, training and validation alone. It formed the stages with the code of this step and ran the accepted feature stream and the accepted fit of the linear head in its own process. It launched no receiver, fitted no CNN, held no lock and changed nothing. A second run of the tool, `results/runs/i06-diag-20261211T023534Z`, with two parts more, read the sample sets and the scores of the CNN: [the input of the CNN without the CNN](#the-input-of-the-cnn-without-the-cnn) and [the position](#the-position-beside-a-predictor-that-knows-nothing). **The tool is no part of the tree and its figures are provisional: [I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) produces them again under its gate, and none of them is a result.** Where it formed the windows of the job again, as built, every vector and every label is the one that the job wrote: 8,064 of 8,064 windows on each of `o0_reference`, `o2_pilot_ls` and `o3_executed`, at both cells.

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
| Position, after the mean of ten maps and a Kalman filter | 42.6, 78.6 and 94.4 percent within 0.5, 1 and 2 m, 73.3 cm in the mean, 54.9 cm in the median and 2.10 m at 95 percent, on 46,417 predictions of two unseen runs | Not computed by this step. I-06.5 computes it for the last window of each entry, over the eight maps that an entry holds |
| Data | Over the air at 100 MHz with three DM-RS symbols, 362,318 slot samples of five runs, with validation blocks inside the training runs | Traced, 2,880 target-present training windows of 10 trajectories at each cell, with validation on 4 trajectories of their own |

The detection counts of this step have no published counterpart, and [a statistic without a model reaches them](#the-input-of-the-cnn-without-the-cnn). Its position is not at the published accuracy: per window it is within 1 m on 24 to 39 percent of the windows where the published system is on 65.3 percent, on a small fraction of the training data and on trajectories that no training entry holds. **No claim of position at the published accuracy is made from these rows.** A predictor that always answers the centre of the area has 2.72 m in the mean on these sets and is within 1 m on 12.5 percent of the windows.

What this step and its half step add to the published design is therefore not a better number of its kind. It is three things that the publication leaves open: a detection stage with its false alarms; the separation of what the template detects from what the model adds; and the same chain read at four stages of a receiver, with the noise of each stage measured.

## Found by the run, and open

What the run and [the diagnostic](#diagnostic-of-the-kept-job) established, and what is open. The items 1, 2, 3, 7 and 8 bear on what the paper may say.

1. **The rows of the delay-Doppler branch are not reported as built, and [I-06.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-06-5) replaces them.** [The cause is established](#why-the-delay-doppler-rows-are-at-chance): a window of one period without static removal gives a linear head nothing to read. A chain at chance beside a learned chain would be read as a baseline that was not built to work, and rightly. The rows of the branch in F1 and the cell `pusch_dmrs` of F3 have no rows until I-06.5 is accepted. **The owner decided on 2026-12-11:** (a) the window of record of the branch on PUSCH is eight periods with every DM-RS symbol, 144 validation negatives and the target 5 of 144, with the window of Sprint 3.4 beside it, which changes decision 1 of I-03; (b) the row on `o0_reference` is an oracle row without a fit, which changes the bullet of the card that fits both chains on every stage; (c) the windows of 1, 2 and 4 periods are rows, the family F13, stated with the acquisition time of each window. They are a characterization and no finding: that Doppler needs observation time is not new, and the released SRS chain observes for 0.64 s. I-06.5 launches no receiver: it reads the archives that the job kept, through a study record of its own, with no second replay, no second fit of a CNN and no edit of `matrix.json`.
2. **The two chains are not ranked, no statement about a shorter window is made, and the control is a row.** [They read different information](#what-the-two-chains-read), and [a statistic without a model detects on one period what the CNN detects](#the-input-of-the-cnn-without-the-cnn). **The owner decided on 2026-12-11**, on that result, that the control is measured under a gate and is a row: the family F14 of I-06.5, in which the detector is the one factor on one window and one set of calibration windows. It is one entry of the clutter comparison of S6.2 read ahead as a control, and no third chain. The paper says of the cuSense-like chain on one period that its detection rests on a template of the room, sets no learned chain above signal processing in detection, and states the position as what the model adds ([rule 13 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study)).
3. **`o1_grid` and `o2_pilot_ls` are the same data, so their two rows measure the fit and not the stage.** The control is exact, and [the window tensors are equal by hash](#the-windows-the-labels-and-the-two-stages-that-are-one). Two fits of one seed on them differ in 29 to 78 of 2,304 decisions at `demo_20mhz` and in 14 to 22 at `ota_100mhz`. That is the floor under a difference between any two rows of the CNN: a seed does not reproduce a fit on the GPU, and three seeds are three draws. [Rule 15 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) makes it a condition of a claim, and I-06.5 records it for each cell. For H1 the pair of `o1_grid` with the control and the pair of `o2_pilot_ls` with the control are one comparison made twice. The statement that an ingress tap gains nothing on the pilots rests on the control, at seven times the bytes: it is an identity of the arithmetic and no measured effect, and the paper says so. Whether `scripts/train_cusense.py` is made deterministic is a change of an accepted tool and no part of this step. The linear head, whose fit is deterministic, gives the two stages one threshold and the same counts.
4. **Parity on the entries a threshold was frozen on holds one tie by construction.** The threshold of an artifact is the logit of one of its validation negatives, so one validation window lies on it with a margin of zero, and a difference in the last bits decides it. It flipped at `ota_100mhz` and not at `demo_20mhz`. A held-out archive holds no such window. The parity of the campaign is read there, and the line of the driver states the count of flips with the next patch that touches it.
5. **The hours of `cost.json` are 30 times too high.** The quick check wrote 61.6 h for the job, and the job took about 2 h. A fit of the quick job is three seconds of a process that starts, and the rule multiplied all of it by the windows, the epochs and the seeds of the job, 5,040 times. The replay was overstated more than four times at `demo_20mhz` and more than two times at `ota_100mhz`, and the scoring 2.7 and 1.6 times, for the same reason: what a run or a process costs once was scaled with its content. The line carried the words *upper estimate* and *not graded*, and it was of no use for the review it was written for. An estimate from the times of the accepted run of Sprint 3.5, made while the job ran, was 2.5 h. The tool of the job also asks for no recorded approval of its cost, which [rule 8 of the testing page](../dev/TESTING.md) requires of a long job: the cost was put to the owner in the conversation, on that number. Both are corrected by I-06.5: the rule scales the loop of a fit and adds the start of a process once, and the job starts under a recorded approval of what the rule then says.
6. **The study file is not edited by the acceptance.** `experiments/infocom_ws/matrix/matrix.json` is an input of the plan hash, and the plan names the job directory. An edit of it, even of the words of a reading, is another plan, and `make accept-i06` would then look for a job that does not exist. The confirmation of the readings is therefore recorded on this page and in the card.
7. **One threshold over a set is not one operating point in each condition.** [The alerts of an arm lie at 10 dB and in the clutter states with a cabinet](#the-cusense-like-rows-by-condition). Rule 2 freezes one threshold for an arm, and the paper states its operating point as that of the set. The reduction of I-17 reports every row by noise level and by clutter state beside it.
8. **`ota_100mhz` cannot rank the stages on its diagonal at this operating point.** Every diagonal row is at its ceiling there. The rows off the diagonal are not, and neither is `demo_20mhz`.
9. **The gate had no floor.** It graded no count, so it accepted a chain at chance, and the cause was found by a question and not by a check. [Rule 14 of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) and [rule 19 of the testing page](../dev/TESTING.md) follow from it, and I-06.5 declares a floor for each chain on validation entries and amends the gate of this step to check it.
10. **The suites.** The gate named the demonstration suite as owed, for `scripts/run_tests.py` of an earlier patch, and did not run it. It stays owed until the stage ends, and so does the twin suite: [which tests run where](../dev/TESTING.md#what-is-owed-when-a-stage-ends).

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
| `parity` | `runtime_parity.json`, `captures.<run>.problems` |
| `recorded` | `runtime_parity.json`, `latency.problem`, and `export/live/native.log` |
