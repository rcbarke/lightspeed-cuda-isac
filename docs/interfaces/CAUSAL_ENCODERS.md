# The receiver's context

Implementation index [I-14](../dev/DEVELOPMENT_INFOCOM_WS.md#i-14) of the workshop paper, selector `causal_encoders`: a lean pass of [Sprint 6.5](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-5), of [Sprint 6.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-4) and of [Sprint 6.7](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-7) for hypothesis H3. Eight allocation patterns, four seen and four held out, one causal encoder, the entry `gru` on the head `presence`, fitted with the conditioning input off and on, and the rows of family F12 with the cuSense-like CNN of I-06 beside them as the reference row. No Transformer, no head beyond presence, no single input as an arm of its own and nothing under a RAN load. Built on 2026-12-12 on a development host and **accepted on the Spark on 2026-12-13 as a build acceptance**: [the accepted run](#accepted-run) holds every figure that the job measured, and [the state](#state) what is owed behind it.

**What this family says.** Whether a sensing method that is told what the receiver did can use it. A scheduler changes the allocation from slot to slot and leaves slots without a grant, and a sensing method meets the result as a mask, a set of time stamps and a receiver state. A pair of F12 varies the conditioning input and nothing else. Nothing is graded on a detection count: the rows of this step are rows of validation entries under the seen patterns, they describe the build, and H3 is read on held-out entries under the frozen protocol.

The step adds Python, configuration, records and documents. It adds no native file and edits no frozen file, no accepted launcher, no accepted driver, no gate script and no test of the demonstration. It registers one axis and one family, so it amends the validator of the draft, the three records of the draft and the unit module of the draft: [what the step changes](#what-the-step-changes-in-the-draft).

## What the step adds

| File | What it is |
|---|---|
| `src/ocudu_cuda_isac/evaluation/context_matrix.py` | What needs no device and no array: the block ranges, the patterns with their realization and their counts, the study, the rows, the pairs with their refusals, the floor, the matrix and the registry. Standard library only |
| `src/ocudu_cuda_isac/sensing/conditioning.py` | The conditioning input `conditioning-input/v1`, registered once for every encoder: what it reads of an observation record, the admission of a value by its time mark, and the two entries of the axis |
| `src/ocudu_cuda_isac/sensing/models/gru.py` | The entry `gru`: a frame encoder on every record of a history, a GRU cell over the records that are present, and the presence head. It writes its own ONNX graph from the weights |
| `src/ocudu_cuda_isac/sensing/causal.py` | The history stream on the ring, the sample sets `context-sample/v1` with the refusal of a held-out pattern, the frames of the accepted front end on one record, the fit, the artifact `context-artifact/v1` and the scorer |
| `scripts/train_context.py` | The fit of one arm: the procedure of `scripts/train_cusense.py`, step for step, on the entry `gru`. It writes the artifact, `fit.json` and `freeze.json` |
| `src/ocudu_cuda_isac/episodes/allocation.py` | The grant of a block range in a slot, realized by the fixture adapter, and the plan of an entry under a pattern |
| `src/ocudu_cuda_isac/episodes/context_matrix.py` | The evaluator: the histories of a capture, the check that a record lies at its offset, the scores of an arm and of the reference entry |
| `scripts/context_matrix.py` | The job and its tool: `plan`, `patterns`, `approve`, `run`, `status` |
| `experiments/infocom_ws/allocation/context.json` | The study, `ws-context-study/v1`: an input of the plan hash of the job |
| `experiments/infocom_ws/allocation/patterns/` | The eight records `allocation-pattern/v1`, written once from the study |
| `tests/integration/causal_encoders.py` with `configs/integration/causal_encoders.json` and `causal_encoders_check.json` | The driver of the gate, in the modes `context` and `probe` |
| `experiments/infocom_ws/gates/i14.json` | The gate file: `make accept-i14`, `make check-i14` |
| `tests/unit/test_context_matrix.py`, `test_causal_encoders.py`, `test_allocation_patterns.py`, `test_causal_encoders_driver.py`, `causal_encoders_double.py` | The unit modules and their stand-in |

## The block ranges and the patterns

A range is named and stated in blocks for each cell. `full` is the whole carrier and is the grant of the research sets.

| Range | `demo_20mhz`, 51 blocks | `ota_100mhz`, 273 blocks |
|---|---|---|
| `full` | 0 to 50 | 0 to 272 |
| `inner` | 10 to 33, the region of Sprint 5.1 | 10 to 137, the region of I-11 |
| `low` | 0 to 24 | 0 to 135 |
| `high` | 25 to 50 | 136 to 272 |
| `narrow` | 19 to 30 | 130 to 141 |

Blocks 10 to 33 at `demo_20mhz` are 288 subcarriers from subcarrier 120, with 144 pilots on the comb of a DM-RS symbol against 306 for `full`. `low` and `high` share no block and cover the carrier together.

A pattern, record `allocation-pattern/v1`, gives every opportunity of an episode a range or no grant. An episode is eight TDD periods of three uplink slots, 24 opportunities.

| Pattern | Rule | Granted of 24 | Held out |
|---|---|---|---|
| `full` | `full` on every slot | 24 | no |
| `inner` | `inner` on every slot | 24 | no |
| `full_inner` | `full` and `inner` in turn | 24 | no |
| `full_skip2` | `full`, the second slot of every burst not granted | 16 | no |
| `low_high` | `low` and `high` in turn | 24 | yes |
| `narrow` | `narrow` on every slot | 24 | yes |
| `inner_skip1` | `inner`, the first slot of every burst not granted | 16 | yes |
| `random` | a seeded draw of a range or no grant for every slot | 23 | yes |

The pattern `random` is one realization, drawn by SHA-256 from the seed 20261212 of the study, and every episode holds the same one. A record holds the realization of both cells, its counts and its digest. `python scripts/context_matrix.py patterns` writes the eight records from the study, and `patterns --check` compares them and writes nothing. A changed pattern is another record: its file is removed by hand first.

**The split.** Training and validation entries hold the four seen patterns. No training and no validation entry holds a held-out pattern: the loader of a sample set refuses one with the name of the pattern, and the eligible counts of a held-out pattern follow from the pattern and the index of I-03, with no entry opened.

## The replay

The entries of `ws_pusch_20` and `ws_pusch_100` are replayed as I-06 replayed them, with the plan of each entry rewritten under a pattern. Nothing is traced.

- **The grants.** The stage `grants` makes the grant of every range in every slot of the frame and has the fixture adapter of Sprint 2.1 write its transmit grid. The grant of a partial range carries a transport block of its own size, generated from the name of the grant. The grant of `full` is the grant of the entries, with the transmit grid of the reference pair of I-02.
- **The channel.** The channel application of Sprint 2.3 forms the received grid from the stored channel and the stored noise of the episode, which cover the whole carrier.
- **The records.** The staged harness with the patched receiver decodes every granted opportunity and keeps O2 and O3 with the radio outcome. A record of a partial-band grant lies at its block offset on the frame of the plan, with the rest of the frame invalid, as in I-04. A slot without a grant has no record.
- **The seen patterns.** Every training and every validation entry of both sets is replayed under each of the four seen patterns, each for real: 176 granted opportunities for an entry, where I-06 replayed 48, and 88,704 for a cell.
- **The held-out patterns.** The stage `function` replays the reference pair of I-02, which no model reads, under each of the four held-out patterns: every granted opportunity decodes, and its record lies at its offset. No held-out record of a research set is formed before the freeze.

## The history

The history of the cuSense-like window is the uplink slots of one TDD period, by the window specification of the deployed entry of I-06: both arms and the reference row read one history, by hash.

- The encoder takes the one to three records of a window in the order of the ring and decides once, when the window ends. Its state starts at zero with every window. Nothing is carried from one window to the next but the time of the record before, which the conditioning input reads as a gap.
- A period in which the pattern grants no slot holds no record. Nothing decides on it, and the eligible counts of the pattern state it as a window without a grant.
- Under `full_skip2` a window holds two records 1 ms apart, where the records of a whole burst are 0.5 ms apart, and the first record of a burst follows the last of the burst before it by 4 ms.
- **The frame.** A frame is the accepted front end of Sprint 3.5 on one record in place of the window average: the mean over the DM-RS symbols of |H_t| - |H_B|, then the z-score. The template and the statistics are fitted on the training records under the seen patterns. An invalid element is zero in both arms.

The stream that forms the histories is `causal.HistoryStream`. It rejects a record that the window specification refuses, with the reason, and it forms no history of a window whose records are of two arrays or of two chains of processing steps: both are counted.

## The conditioning input

Registered once, `conditioning-input/v1`, and formed from what an [observation record](OBSERVATION.md) already carries. No field is added to the record.

| Part | Groups of the record | What the model is handed |
|---|---|---|
| `mask` | `allocation`, `validity` | One value for each position of the frame, the share of its elements with a set validity bit, and three scalars: the share of the frame that is valid, and the first position and the width of the allocation |
| `time` | `time` | Whether a record came before, the gap to it, and the age of this opportunity at the decision, in TDD periods |
| `state` | `radio`, `host` | The place of the slot in the burst, one of three, the half of the frame, and whether the record carries a host block |

That is one mask row and eleven scalars for each record at these cells. Under `none` every tensor of this input is zero, whatever a record holds, and the model reads the frame alone. Under `mask_time_state` it reads all three parts.

**Admission.** A value is admitted by its time mark and not by its name: only what the receiver had completed when the last record of the window was ready is an input. No record carries a CRC, so none is an input in this pass. The rule is built and tested for the pass that adds one: the CRC of the last slot of a window is refused, and that of a slot before it is accepted where its mark precedes the last record.

**What is no input.** The join keys and the position of an opportunity in its plan name an episode. A duration of the host differs between two replays of one opportunity. Neither is read, and a field outside the registry cannot change the input.

## The model and the fit

The entry `gru` has one declared budget: a stem of 32 channels with a kernel of 7, three blocks of 32, 64 and 64 channels with a kernel of 3, 64 features for a frame, a hidden state of 64 and a dropout of 0.1. The frame encoder runs on the records that are present, the GRU cell steps over them in order, and the presence head reads the last state.

Both arms are fitted by `scripts/train_context.py` on the same histories of the training entries under the seen patterns, with one budget, Adam at 0.001, batches of 256, 100 epochs, and the three seeds of I-06: 20261213, 20261214 and 20261215. Each threshold is frozen on the validation negatives of its own arm under the four seen patterns together, 4,608 at a cell, at the target 0.01 of rule 2.

**Seven fits at a cell.** Two arms on three seeds, and the arm `mask_time_state` a second time on the seed of record, 20261213. The second fit is the spread of a fit of this model, and a difference between the conditioning off and on is claimed against it by rule 15 of [the testing page](../dev/TESTING.md#the-rules).

## The rows of F12

A row, `context-row/v1`, is one arm on the executed stage at one cell under one scope. The scopes of this step are `seen`, the four seen patterns together, and each seen pattern by itself.

| Arm | Role | Rows at a cell |
|---|---|---|
| `none` | `F12` | 5 |
| `mask_time_state` | `F12`, paired with `none` | 5 |
| `reference` | `reference`, an arm of no pair | 5 |

That is 15 rows and 5 pairs at a cell. The row of an arm under `seen` is the build of its planned cell `f12-<cell>-<arm>-seen`, and a row under one pattern states a part of it. Every row states its figures by noise level and clutter state.

- **The pair checker.** It refuses a pair whose arms differ in seed, budget, history or split, a pair that names the reference row, and a row under its floor.
- **The floor.** Rule 14: both arms reach an area under the curve of 0.75 on the validation windows of the seen patterns together, by the least of their three seeds, before they are paired. In the mode `context` the floor is a condition. A quick check reads a few entries and writes its figures in a `NOTE` line.
- **The reference row.** The cuSense-like CNN of I-06 as that job froze it, three seeds, at its own frozen thresholds, on the coherent mean of the records that each window holds. Beside it stands what its own window stream answers: a window that lacks a slot is a gap, and nothing is decided on it. It states what a model that was fitted on one allocation does when the scheduler changes it.
- **The background alone.** The model reads the template of the front end, as the CNN of I-06 does, so its rows are rows of a calibrated room. The matrix cites the statistic `template_delay` of the job of I-06.5 on the pattern `full` as the row that says what the background alone detects there.

The planned cells of F12 in `cells.jsonl` are twelve: at each cell the two arms and the reference row, tested on held-out trajectories under the held-out patterns and, as the control, under the seen ones. Their group is `held_out`, and I-16 collects them.

## The export and what the conditioning costs

Each arm of the seed of record is written as an ONNX graph, opset 17, from its weights: the GRU is unrolled over the three places of a history, the inputs are `frames`, `mask`, `context` and `present`, and the output is `presence_logit`. The graph is compared with the reference arithmetic on 16 validation histories through ONNX Runtime on the CPU.

The export is then tried once, by two routes, and a refusal is a fact of `export.json` and no fault of the stage.

| Route | What is expected | What the record keeps |
|---|---|---|
| `sense_engine` of Sprint 3.6 | A refusal by its interface. The tool builds the engine of a `cusense-artifact/v1` with one input, and the native core has no unit for a history of records | The status, the last words of the tool, its log and what refused: the parser of TensorRT with its operators, the interface of the native core, or the tool |
| The TensorRT binding of the interpreter | An engine where the binding is installed and its parser takes the graph | The engine by hash, or the words of the parser or of the builder |

**The timing.** An arm without an engine of the native core reports accuracy alone, and no latency of the native core is stated for it. Each arm is timed alone on the Python reference of the Spark, one history at a time, under the label `reference_runtime`. An engine that the binding built is timed alone on the device, on tensors that lie there. What the two arms differ by is what the conditioning input costs on that runtime.

## Records

| Record | File | Holds |
|---|---|---|
| `ws-context-study/v1` | `experiments/infocom_ws/allocation/context.json` | The study |
| `allocation-pattern/v1` | `experiments/infocom_ws/allocation/patterns/<name>.json` | One pattern at both cells, its counts and its digest |
| `ws-context-job-approval/v1` | `experiments/infocom_ws/allocation/approval.json` | The approval of a reviewed cost. The tree holds none until the owner writes one |
| `ws-context-job/v1` | `<job>/job.json` | The plan of the job by hash |
| `context-grants/v1` | `<job>/<cell>/grants.json` | The grant of every range and slot with its transmit grid |
| `context-replay/v1` | `<job>/<cell>/replay.json` | The captures, the decodes, the offsets, the histories and the sample sets of the seen patterns |
| `context-function-record/v1` | `<job>/<cell>/function.json` | The reference pair under the held-out patterns |
| `context-fits/v1` | `<job>/<cell>/fits.json` | The seven fits with their artifacts, their weights and their thresholds by hash |
| `context-export/v1` | `<job>/<cell>/export.json` | Both routes of each arm, the parity of the graph and the timing |
| `context-matrix/v1` | `<job>/<cell>/context_matrix.json` | The patterns with their digests, the eligible counts with their denominators, the rows and the pairs |
| `model-registry/v1`, the record of I-06 | `<job>/<cell>/model_registry.json` | Both arms with their seeds, their thresholds and, where one exists, their engine by hash |
| `context-matrix-cost/v1` | `<run>/causal_encoders/cost.json` | The cost of the job on this host, from what the quick job measured |

The job directory is `results/runs/i14-context-<the first 16 digits of the plan hash>`. A stage whose record exists is not run again, and nothing is overwritten: what an interrupted stage left is renamed with the suffix `.interrupted-N` and stays.

## The order on the Spark

The long job runs outside the gate, after the quick check and under a recorded approval of its cost, and the gate reads what it left (rules 8 and 32 of the testing page).

```sh
python scripts/context_matrix.py patterns --check   # the eight pattern records against the study; writes nothing
python scripts/context_matrix.py plan               # what the job would run; launches nothing
make check-i14                                      # static, the unit modules, the quick job; writes cost.json
python scripts/context_matrix.py approve --by "NAME" \
    --cost "$(ls -t results/runs/i14-check-*/causal_encoders/cost.json | head -1)"
git add -A && git commit                            # before the job: the step with the approval of its cost
python scripts/context_matrix.py run                # the job: six stages at each cell
python scripts/context_matrix.py status
make accept-i14                                     # reads what the job left
```

- `make check-i14` runs the smallest instance of the job inside its run directory: the grants of every range, four training and three validation entries of each set under the four seen patterns, the reference pair under the four held-out patterns, both arms on one seed and twelve epochs, both exports and every row. It checks its records as those of the job are checked and writes `cost.json`. It accepts nothing.
- The commit stands between the quick check and the job (rule 32): it holds the step and `allocation/approval.json`, the job names it, and the gate reads a committed tree.
- `run` launches no stage without the approval that binds the study of the tree. It holds the host by rule G5 of the guard while it launches. It resumes where it stopped.
- `make accept-i14` launches nothing of the job. It reads the job directory: every hash again, every count again from the scores, the rows, the pairs, the floors and the registry against their checker.
- Neither target runs the demonstration suite.

**The kept jobs.** The reference row reads the job of I-06, `results/runs/i06-matrix-dc4bc8fc82e64f67`, and the background row the job of I-06.5, `results/runs/i06-controls-971867f556664d11`. `--source DIR` and `--controls DIR` name them where they lie elsewhere.

## The cost

The quick check measures and the owner approves. What is known before it:

- The replay is 3.67 times the granted opportunities of the replay of I-06, which was the larger part of a job of about two hours on the Spark.
- A cell fits seven models, on four times the windows of a fit of I-06.
- The sample sets keep every record on every subcarrier. At `ota_100mhz` they are the larger part of the disk, in the order of tens of GB, and while they are written the parts of the captures lie beside them, about half as much again.

`cost.json` separates the start of a run from its time for an opportunity on runs of two sizes, and it scales a fit by the rate of a step over the later half of its epochs, by rule 23. Where the host holds the job of I-06, it states beside the estimate what this replay takes at the rate of that one.

## Unit

Six modules, 120 cases, none skipped where NumPy and PyTorch are installed.

| Module | Cases | Holds |
|---|---|---|
| `tests/unit/test_context_matrix.py` | 24 | The ranges, the patterns and their counts, the study, the rows, the pair checker with its four refusals, the floor and the matrix |
| `tests/unit/test_causal_encoders.py` | 30 | The import rule of the package in the source of the three modules of the step, with the names that are written out in place of an import. The conditioning input, the admission by time mark, the history stream, the refusal of a held-out pattern, the invariances of both arms, a tiny fit that moves the weights and repeats with its seed, the artifact and the ONNX graph |
| `tests/unit/test_allocation_patterns.py` | 12 | The real grants of every range at `demo_20mhz`, the plans under each pattern and the place of a record |
| `tests/unit/test_causal_encoders_driver.py` | 17 | The configurations, the gate file, the approval, the job on the stand-in from its fit to its matrix, the cost with and without a kept job to hold it against, the checks of the driver and a seeded alteration of each record |
| `tests/unit/test_ws_protocol.py` | 24 | Amended: the axis `conditioning`, the family F12 and one new case |
| `tests/unit/test_template_control.py` | 13 | A module of I-06.5, named here since 2026-12-13: it holds the import rule of the sensing package on every host, and this step adds three modules to that package |

**What the stand-in switches off.** `tests/unit/causal_encoders_double.py` replaces three things, and no unit case reaches behind them:

- the fixture adapter, which is a function that writes the transmit grid of a grant from the grant;
- the staged harness with the patched receiver, which is a model that writes one record of O3 at the offset of each grant, so the stages `grants`, `replay` and `function` of the tool do not run as they are;
- the kept jobs of I-06 and of I-06.5, which are two small directories made on the spot.

The stages `fit`, `export` and `score` run as they are, with `scripts/train_context.py` as a process.

No case depends on the job of the tree, on the kept job of an earlier step or on the approval: a case that needs one of them names a directory of its own, and the modules pass before the job ran and after it.

## What a development host could not show

The step was written on a host without an OCUDU build, without a GPU, without the research sets and without the kept jobs. It showed the unit modules, the validator of the draft, the mode `--plan` of the driver and of the tool, and the whole chain from the records of the stand-in to the matrix. It did not run the quick check, the gate or either suite.

It could not show, and the quick check on the Spark is the first to do so:

- every launch of the fixture adapter and of the patched receiver: the stages `grants`, `replay` and `function`;
- whether the grants of two ranges, and a burst with a slot left out, decode and are tapped in one run of the harness as the model of the stand-in assumes;
- the reading of the traced sets and of the kept jobs of I-06 and of I-06.5;
- the sizes and the times at `ota_100mhz`, and a fit on the GPU;
- `sense_engine` on the graph of an arm, and every call of the TensorRT binding, which no test here could exercise. A fault of either is caught and recorded, and the stage goes on.

A first run that stops is read from its records before anything is changed: `python scripts/context_matrix.py status`, the last lines of the stage that stopped, and the log beside it.

## What the Spark answered

The quick check ran on `spark-ecf8` on 2026-12-12 at 23:54 UTC, run `i14-check-spark-ecf8-20261212T235434Z`, on the tree of commit `4f9d293` with the first patch applied and not committed, in 8 min 11 s. Its driver passed 5 of 5 cases and 44 of 44 checks on its first start, and the check failed on one unit case of 116, which is [corrected](#the-unit-case-that-read-the-host). What the stand-in had replaced ran for the first time, at both cells:

| What a development host could not show | What the Spark showed |
|---|---|
| The fixture adapter on a partial range | 24 grants at each cell, the ranges `inner`, `low`, `high` and `narrow` in the six uplink slots of a frame, each written by the adapter and decoded by its host receiver: transport blocks of 4,608, 4,736, 4,992 and 2,280 bits at `demo_20mhz` and of 24,576, 26,120, 26,120 and 2,280 bits at `ota_100mhz` |
| Two ranges in one run, and a burst with a slot left out | 2,464 of 2,464 decodes of 1,232 granted opportunities in 20 runs at each cell, on both processors, under the four seen patterns. 1,232 of 1,232 records of O3 lie at the offset of their range, and a slot without a grant has no record |
| The held-out patterns on the reference pair | Every decode and every record at its offset: 96 of 96 and 48 of 48 under `low_high` and `narrow`, 64 of 64 and 32 of 32 under `inner_skip1`, 92 of 92 and 46 of 46 under `random` |
| The traced sets and the kept jobs | Both sets and the jobs of I-06 and of I-06.5 were read where the Spark keeps them |
| The fit as a process on the Spark | Three fits at each cell, 11 to 13 s each with the start of their process, each read back with the scores of its fit, and each threshold equal to the one computed again from its scores. The device of a fit is a field of its `fit.json`, and the timing below ran on the GB10 |
| `sense_engine` on the graph of an arm | Refused by its interface, in its own words: the file must take `input` [1, 4, K] and give `map` and `presence_logit`. No arm has an engine of the native core |
| The TensorRT binding | TensorRT 11.5.0.63 built an engine of each arm at each cell, four engines of 0.58 to 0.69 MB, in 1.7 to 2.5 s each. The graph gives the logits of the reference on 16 histories in ONNX Runtime, with a largest difference of 0.000000 |

**What the conditioning costs, on a quick fit.** One history, median and 99th percentile, on the GB10:

| Cell | Arm | Python reference, tensors to logit | Front end before it | Engine of the binding alone |
|---|---|---|---|---|
| `demo_20mhz` | `none` | 534 and 558 us | 162 us | 68 and 71 us |
| `demo_20mhz` | `mask_time_state` | 559 and 585 us | 167 us | 63 and 66 us |
| `ota_100mhz` | `none` | 614 and 772 us | 775 us | 68 and 168 us |
| `ota_100mhz` | `mask_time_state` | 627 and 667 us | 782 us | 65 and 69 us |

The figures are of the weights of a quick fit and are replaced by those of the job. They are no latency of the native core.

**The cost that the quick check wrote.** About 5.8 h and 53.3 GB on one process: 1.8 h and 9.3 GB at `demo_20mhz`, 3.9 h and 44.0 GB at `ota_100mhz`. The seven fits of a cell are the larger part, 1.30 h and 2.74 h. The replay is 0.30 h and 0.80 h by the runs of two sizes, where the rate of the kept replay of I-06 on the same host, 11.8 ms and 38.3 ms for an opportunity, gives 0.29 h and 0.94 h. The owner approves the cost of the check that passes, since the study was corrected behind this one: [below](#the-declared-run-sizes).

**What a quick fit says of the rows, which is nothing yet.** On four training entries and twelve steps of the optimizer both arms lie under the floor at both cells, between 0.574 and 0.745 on the seen patterns together, and no pair is formed. The reference row has an area under the curve of 1.0 on 48 windows under `full`, `full_inner` and `full_skip2` on every seed at both cells, and under `inner` 0.60, 1.0 and 1.0 on its three seeds at `demo_20mhz` and 0.60, 0.54 and 0.86 at `ota_100mhz`. The job fits on 360 entries and 100 epochs, and its gate holds both arms to the floor.

### The unit case that read the host

The case `test_the_cost_of_the_job_is_written_from_what_a_quick_job_measured_and_binds_its_approval` called the cost function of the driver without naming the kept job of I-06. The function then looks where a host keeps that job, `results/runs/i06-matrix-dc4bc8fc82e64f67`. A development host holds none, and the case expected none. The Spark holds it, the function returned what its replay took, 24,192 opportunities in 286.2 s, and the case failed on that line: the function did what it is written to do, and the case had pinned the state of a host. It is the fault of rules 24 and 43 of [the testing page](../dev/TESTING.md#the-rules), and it was reproduced on the development host with a stand-in of that directory before it was corrected.

The case now names the stand-in of the kept job, which holds no replay. A second case holds what the Spark had exercised and no case had: a named directory with a replay gives its rate, the figure of the job at that rate and its line of the cost. Both pass with and without a kept job at its default place. By the last sentence of rule 24, which the first patch had not followed, the five modules were then run on a copy of the tree that holds an approval, a complete job directory of this step and the kept jobs: 106 cases, none failed. The page of rules gains [rule 47](../dev/TESTING.md#the-rules).

### The declared run sizes

The study declared that the quick job replays its training entries as one run of three entries and one of one. A run holds the entries of one grid gain, so on the sets of I-03 the four training entries fell into runs of one, one and two entries and the three validation entries into runs of one and two. The cost was separated on two sizes as rule 23 asks, and the sentence was wrong. It is corrected in the study before the job runs, since the study is not edited behind it (rule 17). The study has another hash with it, so `approve` refuses the cost of the first check with the two hashes, and the cost of the next check is the one to approve.

## What the hosted checks answered

The second quick check passed on the Spark on 2026-12-13 at 00:22 UTC, run `i14-check-spark-ecf8-20261213T002257Z`: 117 unit cases with none skipped, 5 of 5 cases and 44 of 44 checks of the driver, and a cost of about 5.0 h and 53.3 GB. The owner approved that cost, committed the step and started the job, plan `a4f9efc71553cedb`. The push of that commit failed all six jobs of the hosted workflow: the twin suite and the demonstration suite, each on Python 3.11, 3.12 and 3.13.

**The cause is one rule, and three modules of this step broke it.** Every module of `ocudu_cuda_isac.sensing` outside the two reference chains imports on a host without NumPy, and on a host with NumPy and without PyTorch. The rule is that of `tests/unit/test_core_imports.py`, a frozen module of the demonstration suite, which imports every module of the package in a new interpreter and leaves out six modules by name on the first host and four on the second. Its lists do not grow. The first patch wrote `sensing/conditioning.py`, `sensing/causal.py` and `sensing/models/gru.py` with NumPy, PyTorch and the reference chains imported at the top of each file, and the class of the network at the top of the third.

| Job | Host | What fails there |
|---|---|---|
| The demonstration suite on 3.11 and 3.13 | No NumPy | The frozen case imports the three modules, and each ends with `No module named 'numpy'` |
| The demonstration suite on 3.12 | The pinned NumPy and no PyTorch | The same case, with `No module named 'torch'` |
| The twin suite on all three | The same hosts | `tests/unit/test_template_control.py`, which holds the same rule on every host by refusing the libraries in a new interpreter |

**Why no run before the push showed it.** The Spark holds both libraries, so the frozen case imports everything there and passes. The case of `test_template_control.py` fails on every host, in a quarter of a second, and it is a module of the twin suite that the gate file of this step did not name: the lean gate runs the unit modules of a step alone, and the agent had run those and no more. The twin suite takes 80 s on the Spark. It was first run on this tree by the hosted workflow, which is what that workflow is for, and it found the fault on its first run.

**How it was read.** Without the logs of the workflow. The twin suite was run in an environment made as the workflow makes it, `make env` on Python 3.13: 1,117 cases, 303 skipped, and one failure, the case above with the three modules by name. The same case fails on the delivered tree where both libraries are installed. The demonstration suite was not run by the agent: its rule was read in the frozen module and asked of both trees by a diagnostic on the three interpreters of the workflow, which found the three modules and no other on each, and none on the corrected tree. Whether a second case of that suite fails on those hosts is answered by the workflow alone.

**The correction (2026-12-13).** The three modules import their libraries and the reference chains in the functions that use them, as `template_control.py` and `windows.py` do, and the class of the network is made when a model is first built and then kept. Six names of the front end that `causal.py` read at its top, the four files of an artifact, the epsilon of the z-score and the settings of the optimizer, are written out, with a unit case that holds each equal to its source, as `template_control.py` writes out the runtime. Nothing of the arithmetic is touched: on one fixed problem the tree before and the tree after give the same sample tensors, the same weights of both arms from one seed on the CPU, the same template, normalizer and threshold, the same logits and the same bytes of the exported graph. `scripts/train_context.py` imports PyTorch itself, where it had read it through the module. The gate file of the step names `tests/unit/test_template_control.py`, so that the gate holds the rule, and [rule 48](../dev/TESTING.md#the-rules) says so for the steps behind this one.

**What was run on the corrected tree.** The steps of the hosted job that runs the twin suite, in an environment made by `make env` for each of its interpreters, on the commit of the owner with the approval in it: the verification of the core profile, the twin suite and the replay fixture. The twin suite passes on each, 1,118 cases: 304 skipped on 3.11 and on 3.13, which hold no NumPy, 208 on 3.12 with the pinned NumPy, and 22 where both libraries are installed. The check of the pins was not run, since the copy of the agent holds no commits of the pinned sources, and the patch touches no pin. The demonstration suite was not run: the workflow answers for its three jobs.

**The job is not disturbed by it.** The patch is applied when the job has finished. A fit is a process of its own that reads `scripts/train_context.py` and the three modules when it starts, and its `freeze.json` names the hash of each: a tree that changes between two fits gives one job two sets of hashes. The arithmetic of both is the same, and nothing compares those hashes, but a job is of one tree. The gate then runs on the corrected commit and reads the job of the commit before it, which it names.

<a id="accepted-run"></a>

## The accepted run

`make accept-i14` passed on `spark-ecf8` on 2026-12-13 at 05:08 UTC, run `i14-spark-ecf8-20261213T050859Z`, at commit `e042e41`, as a build acceptance: no FAIL in the summary of the gate, 131 unit cases of seven modules with none skipped, 4 of 4 cases and 45 of 45 checks of the driver, hardware gate closed. The gate launched nothing of the job and read `results/runs/i14-context-a4f9efc71553cedb`, which ran on the same host at commit `fa4d04f` under the approval of 2026-12-13, 00:37 UTC. Nothing below is graded: the rows are rows of validation entries under the seen patterns, and H3 is read on held-out entries under the frozen protocol.

**What the job replayed and kept, at each cell.**

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Grants of the partial ranges, realized by the adapter and decoded | 24 | 24 |
| Transport blocks of `inner`, `low`, `high`, `narrow`, in bits | 4,608, 4,736, 4,992, 2,280 | 24,576, 26,120, 26,120, 2,280 |
| Decodes under the four seen patterns, both processors | 177,408 of 177,408 | 177,408 of 177,408 |
| Granted opportunities, in 84 runs | 88,704 | 88,704 |
| Records of O3 at the offset of their range | 88,704 of 88,704 | 88,704 of 88,704 |
| Histories, training and validation | 23,040 and 9,216, of 360 and 144 pairs | 23,040 and 9,216 |
| Windows of two records under `full_skip2`, which the stream of S3.5 answers with a gap | 2,304 of 2,304 | 2,304 of 2,304 |
| Decodes on the reference pair under the four held-out patterns | 348 of 348 | 348 of 348 |
| Fits, each threshold on 4,608 validation negatives with 46 allowed above it | 7 | 7 |
| Largest difference of a frozen threshold from the one computed again | 0 | 0 |

No held-out entry of a research set was read.

**The rows under the seen patterns together.** 4,608 target-present and 4,608 target-absent validation windows for each seed, in the order of the seeds 20261213, 20261214 and 20261215. Each arm is at the threshold that its own fit froze, which allows 46 alerts, and the reference at the threshold that the job of I-06 froze on the pattern `full`.

| Cell | Row | Detected of 4,608 | Alerts of 4,608 | Area under the curve |
|---|---|---|---|---|
| `demo_20mhz` | `none` | 4,408, 4,474, 4,498 | 46, 46, 46 | 0.9921, 0.9968, 0.9979 |
| `demo_20mhz` | `mask_time_state` | 4,025, 4,368, 4,345 | 46, 46, 46 | 0.9738, 0.9861, 0.9920 |
| `demo_20mhz` | `reference` | 4,566, 4,563, 4,556 | 1,238, 1,243, 1,194 | 0.9110, 0.9650, 0.9875 |
| `ota_100mhz` | `none` | 4,592, 4,586, 4,572 | 46, 46, 46 | 0.9997, 0.9998, 0.9992 |
| `ota_100mhz` | `mask_time_state` | 4,600, 4,588, 4,533 | 46, 46, 46 | 0.9995, 0.9998, 0.9980 |
| `ota_100mhz` | `reference` | 4,608, 4,604, 4,608 | 1,290, 1,324, 1,301 | 0.8121, 0.7956, 0.8818 |

Both arms pass the floor of 0.75 at both cells, by the least of their seeds: 0.9921 and 0.9738 at `demo_20mhz`, 0.9992 and 0.9980 at `ota_100mhz`. Every cell has 15 rows, 5 pairs and no blocked row.

**The reference row, pattern by pattern.** 1,152 windows of each kind under each pattern. The CNN of I-06 was fitted on `full` alone, and it is scored on the mean of the records that a window holds.

| Cell | Pattern | Detected of 1,152 | Alerts of 1,152 | Area under the curve |
|---|---|---|---|---|
| `demo_20mhz` | `full` | 1,139, 1,137, 1,139 | 11, 11, 11 | 0.9984, 0.9991, 0.9993 |
| `demo_20mhz` | `inner` | 1,152, 1,152, 1,151 | 1,152, 1,152, 1,141 | 0.6872, 0.9131, 0.9414 |
| `demo_20mhz` | `full_inner` | 1,138, 1,137, 1,133 | 38, 45, 26 | 0.9973, 0.9981, 0.9983 |
| `demo_20mhz` | `full_skip2` | 1,137, 1,137, 1,133 | 37, 35, 16 | 0.9977, 0.9984, 0.9989 |
| `ota_100mhz` | `full` | 1,152, 1,151, 1,152 | 12, 11, 12 | 1.0000, 1.0000, 1.0000 |
| `ota_100mhz` | `inner` | 1,152, 1,152, 1,152 | 1,152, 1,152, 1,152 | 0.4065, 0.4755, 0.5933 |
| `ota_100mhz` | `full_inner` | 1,152, 1,150, 1,152 | 68, 97, 70 | 1.0000, 0.9996, 1.0000 |
| `ota_100mhz` | `full_skip2` | 1,152, 1,151, 1,152 | 58, 64, 67 | 1.0000, 0.9998, 1.0000 |

- On `full` the reference repeats the job of I-06: its scores lie within 0.027 logits of those it kept at `demo_20mhz` and within 0.012 at `ota_100mhz`, and it alerts on 11 or 12 of 1,152 windows, the 1 percent it was frozen at.
- Under `inner` it alerts on every target-absent window, or on all but 11. Its detected count there says nothing, and its area under the curve is at chance at `ota_100mhz`. A detected count of this row is read with its alerts beside it and never alone.
- Under `full_inner` and `full_skip2` it ranks as on `full` and alerts on 1.4 to 3.9 percent of the windows at `demo_20mhz` and on 5.0 to 8.4 percent at `ota_100mhz`, where it was frozen at 1 percent: the threshold of one allocation does not hold on another.
- Its own window stream decides on half of these windows alone: it answers a gap on the 2,304 windows of `full_skip2` and refuses the 2,304 of `inner` as invalid, at each cell.
- The arms under `inner`, for comparison: an area under the curve of 0.9693 to 0.9964 at `demo_20mhz` and of 0.9956 to 0.9997 at `ota_100mhz`.

This row differs from the arms in what it was fitted on and in its model. It states what a model that was fitted on one allocation does when the scheduler changes it, and nothing about the conditioning input.

**The pairs: `mask_time_state` less `none`, in the detected share at the frozen thresholds.** Resampled over the 144 validation pairs, 10,000 draws at 95 percent, one difference for each seed.

| Cell | Scope | Seed 20261213 | Seed 20261214 | Seed 20261215 | Spread of a fit | Larger than the spread in every seed |
|---|---|---|---|---|---|---|
| `demo_20mhz` | seen | -0.0831 | -0.0230 | -0.0332 | 0.0977 | no |
| `demo_20mhz` | `full` | -0.0616 | -0.0208 | -0.0260 | 0.0764 | no |
| `demo_20mhz` | `inner` | -0.1102 | -0.0252 | -0.0417 | 0.1224 | no |
| `demo_20mhz` | `full_inner` | -0.0807 | -0.0243 | -0.0321 | 0.1016 | no |
| `demo_20mhz` | `full_skip2` | -0.0799 | -0.0217 | -0.0330 | 0.0903 | no |
| `ota_100mhz` | seen | 0.0017 | 0.0004 | -0.0085 | 0.0009 | no |
| `ota_100mhz` | `full` | 0.0017 | -0.0035 | -0.0078 | 0.0017 | no |
| `ota_100mhz` | `inner` | 0.0035 | 0.0035 | -0.0104 | 0.0000 | yes, by a spread of zero |
| `ota_100mhz` | `full_inner` | 0.0009 | 0.0026 | -0.0087 | 0.0009 | no |
| `ota_100mhz` | `full_skip2` | 0.0009 | -0.0009 | -0.0069 | 0.0009 | no |

- At `demo_20mhz` the interval of a difference excludes zero in 14 of 15 cases, and no difference is larger than the spread of a fit: under rule 15 nothing is claimed.
- At `ota_100mhz` the interval includes zero in 14 of 15 cases and the signs are mixed: the two arms are level under the seen patterns, which is the control that the conditioning costs nothing where the allocation is one the model was fitted on.
- The one line that says yes is no finding. The two fits of one seed detected the same count under `inner`, so their spread is zero and any difference is larger than it, while all three intervals include zero. The reduction of I-17 asks for both, a difference beyond the spread and an interval that excludes zero, in every seed: [what W6 takes from this step](../dev/DEVELOPMENT_INFOCOM_WS.md#i-17).

**The spread of a fit: one arm, one seed, the same bytes, fitted twice on the GPU.**

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Detected of 4,608 by the two fits | 4,025 and 4,475 | 4,600 and 4,596 |
| Detections that differ | 450 | 4 |
| Decisions that differ, of 9,216 | 572 | 68 |
| Paired difference with its interval | -0.0977, from -0.1337 to -0.0653 | 0.0009, from -0.0009 to 0.0030 |
| Median and largest gap of a logit | 2.63 and 18.42 | 2.06 and 11.00 |

A fit on the GPU does not repeat from its seed: the two sets of weights differ at both cells. At `ota_100mhz` they decide alike, and at `demo_20mhz` they do not.

**What the fits of `demo_20mhz` show of that.** The loss of each fit at its last epoch, and the least validation loss with its epoch, read from `fit.json` by the owner on 2026-12-13. The weights of an artifact are those of the last epoch, by the procedure, and no sample selects another.

| Fit | Training loss | Validation loss | Least validation loss | At epoch |
|---|---|---|---|---|
| `none`, 20261213 | 0.0181 | 0.1040 | 0.0580 | 75 |
| `none`, 20261214 | 0.0143 | 0.0769 | 0.0595 | 77 |
| `none`, 20261215 | 0.0130 | 0.0619 | 0.0573 | 98 |
| `mask_time_state`, 20261213 | 0.0120 | 1.0092 | 0.0590 | 49 |
| `mask_time_state`, 20261213, the second fit | 0.0442 | 0.0738 | 0.0640 | 94 |
| `mask_time_state`, 20261214 | 0.0256 | 0.1175 | 0.0884 | 40 |
| `mask_time_state`, 20261215 | 0.0147 | 0.1119 | 0.0574 | 62 |

- Every fit ends above its least validation loss, with a training loss of 0.012 to 0.044: all seven fits over-fit behind their best epoch on this budget of 100 epochs at a constant rate.
- The arm fit of `mask_time_state` on the seed 20261213 ends on an epoch at which its validation loss is 1.0, seventeen times its least. Its second fit ends at 0.074. That one fit is the lowest row of its arm, and the spread of the cell is the distance between the two.
- At their best epochs the two arms are level on two seeds, 0.0590 against 0.0580 and 0.0574 against 0.0573, and apart on the third, 0.0884 against 0.0595. The arm with the conditioning input reaches its best epoch earlier, at 40 to 62 against 75 to 98.
- So the difference of the arms at `demo_20mhz` is read as an effect of where a fit stops, with a sign that the larger input over-fits sooner, and not as a statement about what the context carries. The fits of `ota_100mhz` were not read in this way, and whether the budget or the input is the cause at `demo_20mhz` is not separated by this job: a refit on the kept sample sets at a shorter budget would separate it, outside a gate, and it was not run. These figures are a diagnostic on validation entries and are labelled exploratory wherever they are cited.

**What the conditioning costs.** One history at a time on the GB10, the weights of the seed of record, 256 histories behind 16 that warm up, median and 99th percentile in microseconds.

| Cell | Arm | Python reference, tensors to logit | Front end before it | Engine of the TensorRT binding alone |
|---|---|---|---|---|
| `demo_20mhz` | `none` | 560 and 1,075 | 172 | 63 and 66 |
| `demo_20mhz` | `mask_time_state` | 551 and 572 | 167 | 63 and 169 |
| `ota_100mhz` | `none` | 623 and 810 | 771 | 65 and 355 |
| `ota_100mhz` | `mask_time_state` | 617 and 932 | 763 | 64 and 295 |

The medians of the two arms lie within 10 us of each other on the reference and within 1 us on the engine: no cost of the conditioning input is measured on either. Both are under the label `reference_runtime` or of an engine alone, with no receiver beside it, and neither is a latency of the native core. `sense_engine` refused both arms by its interface at both cells, as at the quick check, and the graph of each arm gives the logits of the reference within 0.000006 on 16 histories in ONNX Runtime. TensorRT 11.5.0.63 built the four engines, 572 to 685 KB, in 1.7 to 2.5 s each.

**The time of the job against its estimate.**

| Stage | `demo_20mhz`, measured | Estimated by the second quick check | `ota_100mhz`, measured | Estimated |
|---|---|---|---|---|
| Replay | 1,102 s, 12.4 ms for an opportunity | 0.23 h | 56 of 84 runs in 2,469 s behind a restart, 44 s for a run of 25 entries | 0.84 h |
| Held-out patterns on the reference pair | not read | 0.01 h | 29 s | 0.01 h |
| Seven fits | not read | 0.68 h | 1,157 s for the first, and the seven with both exports in 2 h 11 min at most, by the hour at which the job was complete | 2.73 h |
| Score | 438 s | 0.14 h | 937 s | 0.34 h |

The approval is of 00:37 UTC and the job was complete before 05:07 UTC, with one interruption of the replay of `ota_100mhz` that the owner's session shows at 01:58 UTC: under four and a half hours against an estimate of 5.0 h and an approval of the same. The replay record of `ota_100mhz` holds the time of the part behind the restart, since a stage that resumes starts its clock again. The 28 runs before it are in their own capture records, and the tool set aside the one run that was interrupted and formed it again. The PUSCH service time of the receiver under the seen patterns is in `context_matrix.json`, 88,620 opportunities on each processor at each cell, recorded and not graded.

**What the paper can take from this step, and what it cannot.** From validation entries, so as a description of a build until I-16 reads the held-out entries.

- A model that is fitted on one allocation does not keep its operating point when the scheduler changes the allocation. It is frozen at 1 percent and alerts on 1.4 to 8.4 percent of the target-absent windows when full and partial grants alternate or a slot is left out, and on all of them under a partial grant alone.
- One causal encoder that is fitted across four allocation patterns holds an area under the curve of 0.969 or more under each of them at both cells, with and without the conditioning input.
- Told what the receiver did, the encoder gains nothing under patterns it was fitted on. At `ota_100mhz` it loses nothing either. At `demo_20mhz` it detects 2 to 11 points less, within a spread of a fit of 8 to 12 points.
- The spread of a fit differs by two orders between the cells, 0.1 point against 10. A difference of F12 below 10 points cannot be claimed at `demo_20mhz` on this budget.
- Not from this step: that the conditioning input helps under an allocation the model was not fitted on, which is H3 and is read at I-16; that the reference row measures the conditioning; any latency of an arm on the native core; and anything under a RAN load.

## Decided with the step, to confirm

The card left these open and the study holds them as its readings. The owner approved the cost of the job on 2026-12-13 with the study as it stands, and the job ran on it: the twelve readings are those of the accepted rows. A changed study is another plan, another approval and another job, and is declared before the freeze of I-15 or not at all.

1. The arms read the receiver's estimate as it is exported, on every subcarrier, by the window specification of the deployed entry of I-06.
2. The history is the uplink slots of one TDD period. The encoder takes one to three records and decides once, at the end of the window, from a state of zero.
3. A frame is the accepted front end on one record in place of the window average.
4. The conditioning input is one mask row and eleven scalars. Durations of the host, the join keys and the position in the plan are no inputs. No CRC is an input in this pass.
5. Every open entry is replayed under each of the four seen patterns, and a threshold is frozen on the validation negatives of the four together.
6. The rows are stated under the seen patterns together and under each. The floor is a condition of the first.
7. The reference row is the CNN of I-06 at its own thresholds on the coherent mean of the records of a window, with the answer of its own stream beside it.
8. The training tool that I-06 used is read as its procedure: `scripts/train_cusense.py` fits one model entry and is an accepted tool, so `scripts/train_context.py` follows it step for step.
9. The pattern `random` is one realization.
10. The grant of a partial range carries a transport block of its own size.
11. The held-out patterns are replayed on the reference pair of I-02 alone.
12. An arm without an engine of the native core reports accuracy alone, and the cost of the conditioning is stated on the reference runtime and, where the binding builds one, on an engine alone.

## What the step changes in the draft

- `src/ocudu_cuda_isac/evaluation/workshop.py`: the axis `conditioning` with its two entries, the last axis of the module.
- `experiments/infocom_ws/protocol.json`: the axis in the registry, and the family F12, not required, on claim C1.
- `experiments/infocom_ws/cells.jsonl`: twelve cells of F12, and in every cell that was there the reason why it names no entry on the new axis. 247 cells.
- `experiments/infocom_ws/claims.json`: F12 among the families of C1, and a line that nothing is stated under a RAN load.
- `tests/unit/test_ws_protocol.py`: the family, the axis and one case. Its example of an axis that the registry page lists ahead of the draft was `conditioning` and is now `encoder_depth`.

The cut order of the protocol still names I-14 first among what is cut. It is left as it is: the freeze of I-15 states what was built.

## Where to start when something fails

| What is seen | Where to look |
|---|---|
| `run` says that no approval binds the study | The study changed behind the approval, or none was written: `plan` says which |
| The stage `grants` stops | The line of the tool names the grant and the log of the adapter. `grants.json` is not written |
| The replay of a capture does not finish clean, or the rings kept fewer records than the plan grants | The line of the tool names the cell, the capture and its directory, and the stage writes no record. The decode of the transport block of a partial range is the first thing to read there |
| A record does not lie at its offset | The line names the pattern and the first record that is misplaced, with the offset it has and the one of its grant |
| The floor fails in the gate | The row and the least of its seeds are in the line. Nothing is tuned behind it: the row is reported as it is, by rule 14 |
| An export is listed with a refusal | It is expected of `sense_engine`. `export.json` holds its words and its log |

## Left to the twin

The Transformer and the size sweep of each encoder, the heads beyond presence, the single inputs `mask`, `time` and `state` as arms of their own, H3 under a matched RAN load, a pattern that the scheduled DU issues by itself, a CRC as an admitted input, a unit of the native core for a history of records, and the context on SRS (DT-09, DT-16, DT-20).

## State

**Accepted on 2026-12-13 on the Spark, as a build acceptance**, at commit `e042e41`: [the accepted run](#accepted-run). Three patches stand behind the first, one for a unit case that read its host, one for the import rule of the sensing package, and the documents of the acceptance. Stage W5 has ended with this step, and the next is the rehearsal and the freeze of I-15.

Owed by the owner: the twin suite once on the tree of the acceptance, `make test`, because a stage ended; a copy of the job directory `results/runs/i14-context-a4f9efc71553cedb`, or at the least of its fits, away from the Spark, since a fit on the GPU does not repeat from its seed and the 14 artifacts cannot be made again; and the result of the hosted checks on the push of the import rule, which the agent has not seen. Nothing of this step is carried to the station: [I-16](../dev/DEVELOPMENT_INFOCOM_WS.md#i-16) collects F12 on the Spark.
