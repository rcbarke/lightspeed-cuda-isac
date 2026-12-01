# The deployment of the demonstration

The contract of Sprint 4.3 (`advisor_demo`): the ordered list of scenarios, the two operations of one runner, what a visit is and when its scenario functions, the loops with their transitions and bounds, the three count gates and when they are read, what a stop and an interrupt leave behind, the retention of a long deployment, the files of a deployment, and its report and replay. [Scorecard](DEMO_SCORECARD.md) | [paced clients under MPS](MPS_PACING.md) | [KPI stream](KPI.md) | [advisor walkthrough](../demo/ADVISOR_DEMO.md) | [experiment profile](../../experiments/demo/profile.json) | [sprint card](../dev/DEVELOPMENT.md#phase-s4)

**Status.** Accepted on the DGX Spark `spark-ecf8` on 2026-11-30 (UTC): `make accept-s4.3` passed on its first run at commit `6c18693`, run `s43-spark-ecf8-20261130T020053Z`, on the accepted Sprint 4.2 run `s42-spark-ecf8-20261129T223630Z`: 8 of 8 cases, 22 of 22 checks, hardware gate closed, 838 unit tests with none skipped. The pass in the operation `test` ran the eight scenarios once and each functions; the operation `continuous` then ran 32 visits in four loops with three wraps, and both deployments were replayed without hardware. What is accepted is the build of the ticket. [What the accepted run measured](#what-the-accepted-run-measured) | [final choices](#final-choices) | [the final choices of Sprint 4.1 in a deployment](#the-final-choices-of-sprint-41-in-a-deployment) | [gate](#gate)

**What this build is, by the sequence decided on 2026-11-29.** The runner, both operations, the unit gate, the rehearsal and the Integrate step on validation entries under the `proposed` service levels. Nothing is graded as a latency or a detection rate, the three count gates are computed and not graded, and no held-out episode is read. In the accepted run the KPI check of a scenario was reported as `not_built` and never as passed. Sprint 4.4 has built the stream since, and the check now passes or fails like the others ([the KPI stream of a deployment](KPI_STREAM.md)); Sprint 4.5 builds the page. Sprint 4.6 calibrates on this deployment, and the graded showing on the held-out episodes follows it and closes the ticket. The gate that printed `Sprint 4.3: ACCEPTED` accepted this build, and every record of it carries `"closes_ticket": false`.

## What the sprint adds

| Path | Holds |
|---|---|
| `src/ocudu_cuda_isac/evaluation/deployment.py` | The deployment: the rules of a scenario list, the two operations as rows of one table, the loop, the verdict of a visit, the transitions, the count gates, the retention, the manifest, and the reader and the replay of a finished deployment. It starts no process, reads no clock of its own and imports the standard library only |
| `scripts/run_demo.py` | The runner: `python scripts/run_demo.py [--operation continuous\|test] [--scenario NAME] [--loops N] [--duration SECONDS]`. It holds the one visit of both operations: launch, reduce, count again, judge |
| `scripts/show_demo.py` | The terminal report of a finished deployment and its replay without hardware, at two depths |
| `experiments/demo/profile.json` | Gains `operation`, `deployment` (the bounds), `scenarios` (the ordered list) and the machine fields of the three count gates. All three objects carry the status `proposed` |
| `tests/unit/test_advisor_demo.py`, `tests/unit/advisor_demo_double.py` | The unit gate of the card, 31 cases on a fake launcher with a fake clock. Standard library only |
| `tests/unit/test_advisor_demo_driver.py` | The driver as a rehearsal: the real runner, loop, readers and reductions on the launcher double of Sprint 4.1 with the real `sense_host` of the host twin |
| `tests/integration/advisor_demo.py`, `configs/integration/advisor_demo.json` | The driver of the gate and its configuration |
| `scripts/accept_s4_3.sh`, `tests/test_accept_s4_3.py` | The gate runner, `make accept-s4.3`, and the checks of what it decides before anything is deployed |
| `Makefile` | `accept-s4.3`, `demo`, `demo-test`, `demo-show` |

No native source changes and no tool is rebuilt. No file of an accepted sprint changes except the `Makefile`, the profile and the documents: `scripts/run_m1.py`, `tests/integration/mps_pacing.py`, `tests/integration/demo_scorecard.py`, `evaluation/demo.py` and `evaluation/recount.py` are read and run as they were accepted.

## Two operations, one code path

```
python scripts/run_demo.py                      continuous, the default: loops until a signal ends it
python scripts/run_demo.py --loops 4            continuous for four loops, the warm-up loop included
python scripts/run_demo.py --duration 3600      continuous until an hour has passed
python scripts/run_demo.py --operation test     every scenario exactly once, each with a verdict
python scripts/run_demo.py --operation test --scenario capture_only --scenario ai_only
```

The word mode is taken by the placement (`mode: one_spark_mps`) and by the deployment modes M1 to M3, so the field of the profile and the flag of the runner are `operation`. A deployment that names none runs `continuous`.

An operation is a row of `OPERATION_RULES` in `deployment.py`, and no other statement of the code compares the name of an operation. Both operations run the same loop, hand the bench the same ticket for a visit, and judge the result by the same calls:

| Field | `continuous` | `test` |
|---|---|---|
| `loops` when the caller names none | Until it is ended | 1; `--loops` and `--duration` are refused |
| `warmup` | The first `warmup_loops` loops warm the host, the next `graded_loops` are the graded loops | None: no loop of a pass is graded |
| `failure_limit` | `max_consecutive_failed_visits` failed visits in a row end it | None: a scenario that fails does not stop the pass |
| Exit status 0 | It ended by `--loops`, `--duration` or a stop, at least one visit is counted, and no counted visit failed and none was interrupted | Every scenario of the list in effect has a counted visit, each functions, and none was interrupted |

What `test` shows to function is therefore what `continuous` runs. The driver of the gate checks it on the evidence: both deployments froze the same list, levels, tools, model and schedule, and the launch specification of each scenario in the pass is the specification of each of its visits in the loops, apart from the directory of the visit.

`--scenario NAME`, which may be repeated, runs a part of the list in list order, in either operation. A graded scenario that is selected without its controls is run, and its gates are refused for that loop.

## Scenarios

A scenario is one replayable cell: an arm of Sprint 4.1 with the registry entries that label it, the episode entries it replays, the streams it produces and those it does not, and its role. `scenarios` of the profile is `demo-scenarios/v1`, an ordered list with a status. An entry has exactly these fields:

| Field | Values |
|---|---|
| `name` | Unique, `[a-z0-9][a-z0-9_]*`, at most 48 characters: it names the directory of a visit |
| `arm` | `dsp_only`, `capture_only`, `ai_only`, `concurrent`, `concurrent_reference`: the arms of Sprint 4.1 |
| `role` | `graded` (a gate reads it), `control` (it is read beside the graded one) or `diagnostic` (no gate reads it) |
| `axes.gpu_sharing` | `mps_default` or `time_slicing`. `mps_priority` and `mps_thread_pct` are entries of the registry that no launcher builds yet, and a list that names one is refused |
| `axes.sensor_release` | `immediate`. `after_radio` is a planned entry: the runner refuses it until S4.6 measures it |
| `axes.fault` | `none`, `consumer_exit`, `consumer_restart` |
| `axes.runtime`, `axes.input_stage` | Per branch, `cusense_like` and `delay_doppler`: `native`, `reference` or `off`, and `o3_executed`, `o2_pilot_ls` or `off` |
| `episodes` | `{"group", "pairs"}`: `validation` under proposed levels. `held_out` is refused until the levels are `calibrated` |
| `streams.produces`, `streams.off` | A partition of `radio`, `o2`, `o3`, `feed`, `decisions.cusense_like`, `decisions.delay_doppler`. It must be what the arm, the runtime and the fault of the entry imply: a stream that a fault ends is under `off` |
| `replays` | For `ai_only`: the scenario whose records of the O3 ring it replays, earlier in the list. `null` otherwise |
| `controls` | For a graded scenario: the scenarios read beside it, each earlier in the list and of the same loop |

A list is refused before a process starts when two entries have equal arm, axes and episodes (they are one scenario), when an entry has no name, an unknown field or an unknown value, when its streams are not those its arm implies, when a replayed or a control scenario is missing or later in the list, when the entries do not share one episode group and count, or when no entry or more than one is graded. All scenarios of a list replay the same entries, which is what makes a concurrent visit comparable with its controls.

The first list, with the status `proposed`, is what Sprint 4.1 accepted:

| Scenario | Arm | Role | What differs |
|---|---|---|---|
| `dsp_only` | `dsp_only` | control | The receiver alone, tap off |
| `capture_only` | `capture_only` | control | The receiver publishes O2 and O3 to recorders, no sensor |
| `ai_only` | `ai_only` | control | The sensor alone on the O3 records that `capture_only` kept in the same loop: a standalone replay, labeled and never pooled with a concurrent visit |
| `concurrent` | `concurrent` | graded | Receiver and native sensor as two MPS clients, the delay-Doppler head on the reference runtime beside them. Controls: the three above |
| `reference_runtime` | `concurrent_reference` | control | The cuSense-like branch on the reference runtime |
| `time_slicing` | `concurrent` | control | The same two processes outside the MPS daemon, labeled so |
| `consumer_exit` | `concurrent` | diagnostic | The sensor is ended while the receiver runs |
| `consumer_restart` | `concurrent` | diagnostic | The sensor is ended and started again |

The card names overload beside consumer restart as a diagnostic. The first list holds none: Sprint 4.1 accepted no overload arm, and `consumer_exit` is the scenario that shows bounded observer loss while radio jobs advance. An overload scenario is an entry to add with the launcher that offers it.

## A visit

A visit is one scenario in one loop, in a directory of its own, `loops/<loop>/<scenario>/`, with the loop as four digits from `0000`. A deployment directory that exists is refused, and so is a visit directory that exists, so a wrap overwrites nothing.

Everything that does not depend on the loop is prepared once, before the first visit, by the first four cases of the accepted Sprint 4.1 gate, called as functions: the builds against their receipts, the accepted Sprint 3.6 run with its engine and the Sprint 3.5 run with its artifact and its entries, the MPS control daemon with no client, and the plans of version 4 with their hashes. `prepare.txt` keeps their lines. The truth of the entries is written for the evaluator only (`evaluation/truth.json`) and is given to no process of a visit.

A visit then runs four steps, the same in both operations:

1. **Launched** by `run_m1.launch` from the specification that `build_spec` of the Sprint 4.1 driver returns for its arm, with a paced plan and its lead-in. A deployment adds one thing: `sense_host --live <visit>/live/sensor.jsonl`, so that a decision is on disk when it is published. `--live off`, or `live_decisions: false` in the profile, leaves the specification exactly as Sprint 4.1 accepted it.
2. **Reduced** by `open_launch` and `reduce_launch` of the Sprint 4.2 driver: the readers of the sprints that wrote each file, the evaluator's own comparison of the decoded bytes, and `evaluation/demo.py`.
3. **Counted again** from its raw files by `evaluation/recount.py`, in an interpreter of its own (`python -I`).
4. **Judged**, check by check.

The reduction runs between two visits, when no process of a visit exists, so no timed interval of a schedule contains it. It is a part of the transition, and every visit states its share under `phases` (`launch_s`, `reduce_s`, `recount_s` and, since Sprint 4.4, `kpi_s`: the wait for the record of the KPI stream that the check `kpi` reads, a tick of the feed at most).

| File of a visit | Holds |
|---|---|
| `spec.json`, `launch.json` | The specification as launched (`m1-arm/v1`) and the record of the launcher (`m1-launch/v1`) |
| `native/`, `sensor/`, `delay-doppler/`, `tail-*/` | The raw files of the launch, as Sprint 4.1 wrote them |
| `live/sensor.jsonl` | The decisions of the native sensor as it published them, one line per scored window |
| `rows.json`, `scorecard.json` | The rows (`demo-rows/v1`) and the card (`demo-scorecard-arm/v1`) of the visit |
| `recount.request.json`, `recount.json` | The request and the counts of the second reduction (`demo-recount/v1`) |
| `visit.json` | The record of the visit (`demo-visit/v1`): verdict, checks, counts, figures, gates, transition, duration, phases |
| `removed.json` | Only after a removal by the retention: what was removed, with its hashes |

## When a scenario functions

A scenario functions when no check of its visit failed. The checks are made in this order, and the first one that failed is named in the summary:

| Check | Passes when |
|---|---|
| `launch` | The launch reports no problem; every process ended with status 0, except a sensor that a fault ended; the processes are those the entry names; the label is the one the entry names, and the label MPS is proven by one reading of the client list of the server that names both clients; the sensor was warm and a client before the receiver started; a fault was applied as planned, with the receiver never signalled |
| `streams` | Every stream under `produces` verifies with the reader of the sprint that wrote it and holds at least one record, and no stream under `off` was written |
| `reconciled` | The relations between the counts of the scorecard hold; the offered releases are the opportunities of the plan; no block passed its CRC with other bytes than the original, and no radio record contradicts the evaluator's comparison |
| `recount` | The second reduction ended and agrees with the scorecard on every integer count |
| `kpi` | The KPI stream of the deployment holds every integer count of the scorecard of this visit with the same value (Sprint 4.4). The runner reads the record of `kpi.jsonl` that the aggregator wrote of the visit; without an aggregator it derives the counts with the reduction of the stream. [The check](KPI_STREAM.md#counts) |

A check that a later sprint builds is reported with the state `not_built`. It is listed under `not_built` of the visit and of the manifest, it is never counted as passed, and it does not make a scenario fail. Only a check of `BUILT_LATER` may carry that state: any other check that is not reported fails. The accepted run reported `kpi` that way. Sprint 4.4 built it and emptied `BUILT_LATER`: every check of a verdict now passes or fails, a visit that reports one as `not_built` is refused, and a deployment that was archived before is still read, reported and replayed as what it recorded.

A check after one that failed is not made and carries the state `not_run`.

## Loops, transitions and bounds

A pass over the list is a loop, numbered from 0. `deployment` of the profile is `demo-deployment-bounds/v1`:

| Field | Proposed value | Meaning |
|---|---|---|
| `warmup_loops` | 1 | The first loops of a continuous deployment warm the host and are labeled so |
| `graded_loops` | 3 | The loops behind them whose concurrent visits the gates read |
| `graded_span_min_s` | 60 | The graded loops span at least this long, from the first release of their first visit to the last release of their last |
| `transition_max_ms` | 30000 | From the last release of a visit to the first release of the next |
| `visit_max_s` | 120 | The duration of a visit, reduction included |
| `max_consecutive_failed_visits` | 3 | Ends a continuous deployment |
| `retention` | `raw_loops` 8, `removes` `decoded_blocks` and `record_archives` | Below |
| `live_decisions` | `true` | Whether the sensor writes its live file |
| `launch_config`, `levels_config` | The configurations of the Sprint 4.1 and 4.2 gates | Where the offered schedule and the service levels come from |

A launch of Sprint 4.1 offers seconds of schedule and not a minute. The 60 seconds that the card first asked of a repetition are therefore asked of the graded loops as a whole, and a repetition is one loop.

A transition is measured from release to release when both visits have a receiver, and from process to process otherwise (`basis`). A wrap is the transition from the last scenario of a loop to the first of the next, and the manifest reports the largest transition and the largest wrap apart.

**A proposed bound fails nothing.** `transition_max_ms` and `visit_max_s` carry the status of their object. Every transition and every duration is measured against them and reported with `within`, and the manifest counts those beyond the bound. While the status is `proposed` a value beyond its bound is a recorded fact and no failure: Sprint 4.6 measures both on this deployment and sets them.

`--loops N` counts the warm-up loop. The gate runs `warmup_loops + graded_loops`, four loops, which is three wraps.

## The three count gates

`illustrative_demo_gates` of the profile carries the machine fields of the gates, `demo-gates/v1` with a status: the branch `cusense_like`, the scope `episodes`, ten present and ten absent episodes with one prospectively selected window each, at least 8 timely positives, at most 2 false alerts, and at least 99 of 100 radio jobs within their release plus the allowance.

`count_gates` reads the card of one visit of the graded scenario, never of a pool: `jobs.within_allowance` of the radio side, and `timely_presence` and `false_alert` of the branch by episode. Fractions are compared as integers. Each gate ends in one of four verdicts:

| Verdict | When |
|---|---|
| `pass`, `fail` | The count is on its side of the limit, and no rule below applies |
| `inconclusive` | Absent decisions are missing and could change the false-alert verdict if they were alerts (`absent_missing`), or the bounds of a count whose windows lie in the band of the threshold lie on both sides of the limit (`band`) |
| `not_graded` | The service levels or the gates are `proposed`, or the visit is not in a graded loop. The counts are recorded |

A gate is read beside its controls: when a control of the graded scenario has no counted visit that functions in the same loop, the gates of that loop are `refused`.

Under `proposed` levels no gate is graded in either operation. The unit gate exercises the graded path on a synthetic bundle under `calibrated` levels: 8 of 10, 2 of 10 and 99 of 100 pass, and each flipped limiting outcome fails its gate.

## Stop, interrupt and failure limit

A first `SIGINT` or `SIGTERM` lets the visit in flight end, with its reduction, and starts no other one: the deployment ends with `ended: stop`, and its exit status is 0 when no counted visit failed. A second signal interrupts the visit in flight: its processes are ended, it is recorded with the state `interrupted`, and it is in no count. The deployment then ends with `ended: interrupt` and a status that is not 0.

The processes of a visit and its second reduction run in sessions of their own, so a Ctrl-C at the terminal reaches the runner alone. Under `make demo` GNU make receives the signal too: it waits until the runner has ended and then reports `Interrupt` with a status of its own. The status of a deployment is `exit_status` of its manifest; a caller that reads the exit status runs `isac/bin/python scripts/run_demo.py` directly.

A visit that fails is counted and shown, and the next scenario follows. A continuous deployment ends itself after `max_consecutive_failed_visits` failed visits in a row, with `ended: failure_limit`.

A deployment that was killed leaves no manifest. `show_demo.py` reads it from `deployment.json` and `visits.jsonl` and says so.

## Retention

The graded loops keep every raw record. Of a loop that lies `raw_loops` complete loops behind the newest one, the retention removes the decoded blocks (`native/radio/*.bin`) and the record archives (`tail-*/**/*.obs`) of every visit, after the rows, the scorecard and the counts of the visit are written. `removed.json` of the visit names every removed file with its size and its SHA-256, the manifest lists the removals, and nothing else of a visit is touched. A pruned visit keeps its scorecard: a replay reports it as kept by its scorecard alone and does not reduce it again. A removal is recorded and is no overwrite. The four loops of the gate remove nothing.

## The files of a deployment

| File | Holds |
|---|---|
| `deployment.json` | `demo-deployment/v1`, written before the first visit: the operation and its row of rules, the list with its hash, the bounds, the gates, the status of the levels, the loops in effect, and `prepared`: model, tools, plans, schedule, levels and code with their hashes |
| `prepare.txt` | The lines of the preparation |
| `plans/`, `evaluation/` | The plans of the deployment; the truth and the specifications for the evaluator |
| `loops/<loop>/<scenario>/` | One directory per visit |
| `visits.jsonl`, `loops.jsonl` | One line per visit and per loop, appended as each ended |
| `kpi.jsonl`, `kpi.log` | Since Sprint 4.4: the KPI stream that the aggregator of the deployment writes, one `kpi/v1` record per half second, and what that process printed. `--kpi off` leaves both out. [The stream](KPI_STREAM.md) |
| `gui.log` | Since Sprint 4.5, with `--gui on`: what the page server of the deployment printed, one JSON line for its start, for every viewer that attached, was refused or went away, and for its end. The server writes no file itself. `bench.page` of the manifest records whether a page was attached and where its viewer said it is. [The page](LIVE_GUI.md) |
| `manifest.json` | `demo-deployment-manifest/v1`: how it ended and why, the exit status with its rule, the loops with the graded ones and their span, every visit with its directory and its verdict, the table of scenarios, the transitions with the wraps apart, the durations, the retention with its removals, `not_built`, `open` and `"closes_ticket": false` |
| `report.txt` | The terminal report, as `show_demo.py` prints it |

The default directory is `results/runs/demo-<host>-<UTC time>`.

## Report and replay

```
python scripts/show_demo.py DIR                       what ran, what each visit was, and what is open
python scripts/show_demo.py DIR --verify counts       count every visit again from its raw files
python scripts/show_demo.py DIR --verify scorecard    reduce every visit again and compare its scorecard
python scripts/show_demo.py                           the newest deployment under results/runs
```

The report starts no receiver, no sensor and no GPU work, and is the offline fallback of the page of Sprint 4.5. A replay reproduces a showing without hardware. `counts` needs the standard library only: every integer count of the second reduction must be the one the visit archived. `scorecard` reduces each visit again by the call that reduced it when it ended, and the card must have the hash the visit archived. `--visit LOOP/SCENARIO` replays one visit. The exit status is 0 only when the bundle holds no problem and every replayed visit agrees.

A bundle is refused when a control of its graded scenario is missing from the list, when its model is not a known entry, or when a visit names another deployment than the one it lies in.

## Gate

```
make accept-s4.3                         on the DGX Spark that passed make accept-s4.2
make accept-s4.3 S42_RUN=results/runs/s42-... LOOPS=5
```

A deployment and the gate verify the two builds and build nothing. A receipt binds every file of its tree, a README included, so a build whose tree was edited after it no longer verifies, and the runner refuses to start with `the adapter sources changed after the build`. Check both first, and rebuild what does not verify:

```
isac/bin/python scripts/native_adapter.py verify --o3 > /dev/null && echo "adapter ok"
isac/bin/python scripts/native_core.py verify --build-dir build/sense-core > /dev/null && echo "core ok"
make adapter-build-o3        only when the adapter does not verify; the patched receiver is not rebuilt
```

The runner, `scripts/accept_s4_3.sh`, runs the unit suite, the unit gate and the rehearsal, verifies the adapter and the sensing core against their receipts without building either, requires `nvidia-cuda-mps-control`, and takes the newest run that Sprint 4.2 accepted as its control. Then `tests/integration/advisor_demo.py` deploys twice, the pass first and the loops only when the pass functions, and grades eight cases:

| Case | Checks |
|---|---|
| `control` | `run`: the Sprint 4.2 run is accepted with a closed hardware gate and names the runs behind it. `profile`: the list, the default operation, the bounds and the levels of that scorecard |
| `test` | `pass`: every scenario once, in list order. `verdicts`: each functions on every built check, with `kpi` not built. `decodes`: every released block decoded to its original bytes. `labels`: each launch labeled as its entry names. `known answers`: the counts that the schedule fixes are those of the accepted scorecard. `tools`: the bytes of the accepted Sprint 4.1 run |
| `continuous` | `loops`: the order, the warm-up and the wraps. `visits`: every visit reduced, counted again and reconciled, none interrupted. `transitions`: each measured against its bound. `graded loops`: the span and the raw records. `tools` |
| `one_path` | `frozen`, `specifications`, `counts`: both operations ran one code path |
| `replay` | `test`, `continuous`: each deployment replayed without hardware at both depths |
| `gates` | `count gates`: read per concurrent visit of a graded loop beside its controls, and not graded under proposed levels |
| `faults` | `consumer_exit`, `consumer_restart`: the receiver ended by itself, every released block decoded, the loss is counted, and the live file keeps what was published |
| `records` | `record`: `advisor_demo.json` |

That is 22 checks on the Spark and 20 in a rehearsal, which compares no tool bytes. The runner then reads `advisor_demo.json` with the standard library alone, counts one concurrent visit of a graded loop with `grep` and `wc` against the counts its visit archived, runs `show_demo.py --verify scorecard` on the continuous deployment, and requires that no file of the Sprint 4.2 run changed.

`advisor_demo.json` (`advisor-demo/v1`) holds both deployments with their visits, verdicts, transitions and retention, the scorecard of every scenario pooled over the graded loops for reporting only, the known answers that were compared, and what is open. It carries `"graded": false` and `"closes_ticket": false`.

## What the accepted run measured

`make accept-s4.3` on `spark-ecf8`, 2026-11-30 (UTC), commit `6c18693`, run `s43-spark-ecf8-20261130T020053Z`, first run: 37 gate lines, 36 PASS and one NOTE, no failure. The control is the accepted Sprint 4.2 run `s42-spark-ecf8-20261129T223630Z`, whose 54 files are as they were, with the Sprint 4.1 run `s41-spark-ecf8-20261123T222740Z`, the engine of `s36-spark-ecf8-20261122T194723Z` and the artifact of `s35-spark-ecf8-20261122T155753Z` behind it. The gate deployed twice: `advisor_demo/test`, 8 visits, and `advisor_demo/continuous`, 32 visits. Every entry is a validation entry, and the service levels, the bounds and the gates are `proposed`.

**Graded.** Each line is a check of the gate.

| Check | On the Spark |
|---|---|
| The pass | `run_demo.py --operation test` launched the eight scenarios exactly once, in list order, and ended with status 0. Each functions on `launch`, `streams`, `reconciled` and `recount`, and each reports `kpi` as `not_built` |
| True native decode | 6,714 of 6,714 released blocks of the seven scenarios with a receiver decoded to their original bytes on the resident CUDA path, by the evaluator's own comparison of 8,170,938 bytes. No block passed its CRC with other bytes |
| Labels | `dsp_only` and `capture_only` MPS on a reading that names the receiver; `ai_only` MPS with the sensor, native on TensorRT; `concurrent`, `consumer_exit` and `consumer_restart` MPS on one reading that names the receiver and the sensor; `reference_runtime` MPS with both, the reference on PyTorch; `time_slicing` as itself, outside the daemon |
| Known answers | The deployment offers the schedule of the accepted Sprint 4.1 run, 960 releases, `f1a16f85962e0311`. For all eight scenarios the 78 counts that the schedule and the entries fix are those of the accepted scorecard for the launch of the same arm |
| Tools | `pilot_ls` `844aa4be0802`, `obs_tail` `04cde6b49d21`, `sense_host` `167d62d180a5` and `sense_feed` `f1cc4422a926`: the bytes that the accepted Sprint 4.1 run froze, in both deployments |
| The loops | `run_demo.py --loops 4` launched 32 visits: every scenario in list order in each of four loops, three wraps. Loop 0 is the warm-up, loops 1 to 3 are the graded loops. 32 of 32 visits were reduced, counted again and reconciled; none failed and none was interrupted |
| Transitions | 31 between 32 visits, 23 of them from release to release: 1.3 s at least and 9.4 s at most, 7.5 s at most across a wrap, against the proposed 30 s. The reduction of a visit takes 0.3 s in the median and 0.4 s at most. The longest visit took 11.1 s against the proposed 120 s |
| Graded loops | 24 visits that span 215.2 s from the first release of the first to the last release of the last, 60 s at least. Every raw record is kept, and the retention removed nothing |
| One code path | Both deployments froze the list `e5372b64387f7ed5`, the levels `ef98896d55102cca`, the schedule, the artifact `f79cf8e924990703`, the tools and the code. The launch specification of each scenario in the pass is that of each of its four visits in the loops, argument by argument, apart from the directory of the visit. The 78 fixed counts are equal in every loop |
| Replay | Without hardware: 8 and 32 visits counted again from their raw files with every integer count that of the archived scorecard, and 8 and 32 reduced again, each to a scorecard with the hash its visit archived |
| Count gates | Read per concurrent visit of a graded loop, beside `dsp_only`, `capture_only` and `ai_only` of the same loop, and not graded: 20 of 20 timely positives, 0 of 20 false alerts and 960 of 960 jobs within the allowance in each of the three |
| Faults | Five visits of each diagnostic. The receiver was never signalled and decoded every released block. `consumer_exit`: 535 to 539 estimates found no credit and were dropped and counted, and the live file keeps the 137 to 138 decisions the sensor had published. `consumer_restart`: 79 to 85 dropped, 138 decisions kept |
| Record and third reader | `advisor_demo.json` with `"graded": false` and `"closes_ticket": false`. `grep` and `wc` on `continuous/loops/0001/concurrent` find the counts of its visit: 960 releases, none skipped, 960 decoded radio records, 6 decodes of a lead-in in a file of their own, 960 decision lines of which 320 are scored, 1,168,320 decoded bytes, and 320 lines in the live file |

**Recorded, not graded.** The 40 visits of the gate, five per scenario, as each visit states them: a count of 960 offered releases or of 320 declared windows, and a median with the 99th percentile in microseconds. A range is the least and the largest value over the five visits.

| Scenario | Jobs within the allowance | Releases skipped | PUSCH service, median | First sample to decision, median | 99th percentile | Windows timely, late, missing | Presence by window |
|---|---|---|---|---|---|---|---|
| `dsp_only` | 960 | 0 | 178.0 to 193.6 | | | | |
| `capture_only` | 960 | 0 | 178.9 to 192.7 | | | | |
| `ai_only` | | | | 1,499.5 to 1,501.0 | 1,558.9 to 1,575.2 | 320, 0, 0 | 160 of 160 timely, 6 of 160 false alerts |
| `concurrent` | 960 | 0 | 190.6 to 195.3 | 1,784.0 to 1,787.7 | 1,902.5 to 1,948.0 | 320, 0, 0 | 160 of 160, 6 of 160 |
| `reference_runtime` | 960 | 0 | 184.7 to 193.6 | 3,837.8 to 3,849.0 | 6,234.6 to 9,736.6 | 305 to 306, 6 to 7, 8 | 150 to 151 of 160, 7 of 160 |
| `time_slicing` | 959 to 960 | 0 | 183.1 to 187.2 | 1,848.3 to 1,855.5 | 1,976.9 to 2,034.0 | 320, 0, 0 | 160 of 160, 6 to 7 of 160 |
| `consumer_exit` | 952 to 958 | 1 to 3 | 186.4 to 190.0 | | | 0, 0, 320 | none: the killed sensor wrote no decision file |
| `consumer_restart` | 954 to 958 | 1 to 4 | 186.2 to 192.9 | | | 0, 0, 320 | none |

Pooled over the three graded loops for one line of the record only, the concurrent scenario has 2,880 of 2,880 jobs within their release plus 500 us, 2,880 of 2,880 blocks decoded, 480 of 480 timely presence and 18 of 480 false alerts by window, and 1,785.4 us in the median and 1,919.2 us at the 99th percentile from the first contributing sample over 960 windows, against the proposed 5,000 us. The delay-Doppler head beside it takes 36,509.0 to 36,710.4 us in the median and gives 20 of 20 and 0 of 20. On the reference runtime 23 of 960 estimates find no credit in every visit, and 8 of 320 windows are missing.

These figures repeat what Sprint 4.2 reduced from the launches of Sprint 4.1: the same six false alerts by window per visit, none by episode, the same eight windows lost on the reference runtime, and a standalone replay about 285 us faster than the concurrent visit, which has the rest of the last slot and the receiver's decode of that slot in its path.

**Two deployments by hand before the gate, same commit.** `make demo-test` (`demo-spark-ecf8-20261130T014603Z`) and `make demo DEMO="--loops 4"` (`demo-spark-ecf8-20261130T014741Z`) were the first two deployments on the GB10. Both ended with status 0, every visit functions, and the second replays by counts with no problem. Two things in them are not in the gate's deployments.

- **The first concurrent visit of the session was not clean.** In the pass, `0000/concurrent` skipped 23 of 960 releases, kept 893 jobs within the allowance, decoded 937 blocks, had a PUSCH service time of 1,493.3 us at the 99th percentile, and lost 17 of 320 windows, 16 dropped and one missing: 151 of 160 timely by window and 19 of 20 by episode. The warm-up visit of the next deployment, started within two minutes, skipped nothing and had 956 of 960 jobs within the allowance. Every concurrent visit after it, and all five of the gate, has 960 of 960. The visit functions, because a verdict asks whether a configuration runs and reconciles and grades no service level. The cause is not established. It was the first visit on the GB10 in which a receiver and the native sensor ran together after the adapter had been rebuilt, and the pass of the gate, which also started an MPS daemon of its own, did not repeat it. The lead-in covers the cold start of a receiver process and nothing that outlives one. The raw records of the visit are on the Spark, under `loops/0000/concurrent` of that deployment. A pass has no warm-up loop, and whether it needs a warm-up visit is a question for S4.6.
- **Two sessions differ by more than the live file could cost.** By hand the concurrent visits of the graded loops took 1,762.4 to 1,768.7 us in the median from the first contributing sample, with the live file on, against 1,760.5 us in the accepted Sprint 4.2 reduction without it. In the gate, half an hour later and behind 16 minutes of unit tests on the same host, they took 1,784.0 to 1,786.6 us, and the PUSCH service time of every scenario, `dsp_only` included, was 10 to 14 us longer in the median than by hand. Whether the load before it is the reason is not known. The difference between two sessions is larger than any cost of the live file that these runs could show. S4.4 measures that cost with the file on and off in one session.

## The final choices of Sprint 4.1 in a deployment

Sprint 4.1 ended with four choices that hold for every later ticket, and Sprint 4.2 added the clock map and the status of a level. A deployment applies each of them in every visit, and the accepted run shows each.

| Final choice | What a deployment does | In the accepted run |
|---|---|---|
| **The cold start is apart.** A paced plan carries a lead-in, and the first use of a receiver is never a release | Every visit with a receiver launches a new receiver process on a plan with the lead-in of the accepted gate, 6 decodes 10 ms ahead. The decodes of the lead-in are their own file and their own count, and a visit is compared with the accepted scorecard on that count | 6 decodes of a lead-in in each of the 35 visits with a receiver, equal to the known answer, and no release of a schedule is the first use of a processor |
| **Two decodes are compared by their input, never by equal decisions** | No check of a deployment asks two visits for equal decisions. Two visits of a scenario are compared by the 78 counts that the schedule and the entries fix. A count of positives carries the bounds of its windows in the band, and a gate whose bounds lie on both sides of its limit is inconclusive | The fixed counts are equal in every loop. The false alerts by window of one scenario are 6 of 160 in most visits and 7 in some, in `time_slicing` here and in `ai_only` by hand: two decodes of one grid do not decide alike in every window, and nothing of a deployment rests on it |
| **A fault is timed from the announced start of the schedule, and the placement of every process is read back** | The `launch` check of a fault scenario requires the clock `schedule_start`, a receiver that was alive after the fault and ended by itself, and the processes its entry names. A process on other CPUs than its specification asks for is a problem of the launch and fails the check | Ten fault visits: the sensor was ended at the configured time after the start of the offered schedule, the receiver was never signalled, and every released block decoded |
| **Two processes, the sensor first, MPS on a proof** | Each visit launches its own processes. The label MPS needs one reading of the client list that names every CUDA process of the visit, and the `launch` check requires that the sensor was warm and a client before the receiver started. Time slicing is a scenario of its own, labeled so | The labels of the eight scenarios above. No visit carries the label MPS without its proof |
| **Contention is handled on the sensor's side, in a fixed order** | The first list holds the baseline only, `mps_default` with the release `immediate`. `mps_priority`, `mps_thread_pct` and `after_radio` are entries that a list may not name until S4.6 has the rule and a launcher builds them | No control was applied. The concurrent visits of the graded loops have 2,880 of 2,880 jobs within the allowance |
| **The release of a slot is the end of that slot** (S4.2) | Every latency of a visit from a first contributing sample goes through `release_is_slot_end`, by the reduction of Sprint 4.2. A transition is measured from release to release on the host clock and needs no map | 1,785.4 us in the median over the graded loops, and no mark before its cause in 40 reductions |
| **A level carries a status, and a proposed one grades nothing** (S4.2) | The list, the bounds of a deployment and the three gates carry a status too. Under `proposed` a bound fails nothing, a gate is `not_graded`, and a list that names held-out entries is refused before a process starts | Nothing is graded, and the 40 realizations of a visit are validation entries |

## What a development host showed

On a host without a GPU, without MPS and without an OCUDU build, on the doubles of the earlier rehearsals with the real `sense_host` of the host twin:

- The unit gate, 31 cases, and the checks of the gate runner, 8 cases, on the standard library.
- The rehearsal of the driver: 8 of 8 cases and 20 of 20 checks with the hardware gate open. The pass launched the eight scenarios once in list order and each functions; the loops ran 24 visits in 3 loops with 2 wraps; both deployments replay at both depths; the launch specification of every scenario is the same in the pass and in every loop.
- A `SIGINT` through the handler of the runner: after the first one the visit in flight ends with its verdict and no other one starts, and after a second one the visit is `interrupted` and in no count.
- Each injected fault fails the check that names it, and a failed pass is not looped: a launch without its MPS label and a receiver that exits (`launch`), a sensor without decisions and a release that was not planned (`streams`), a block with other bytes (`reconciled`), a second reduction that counts otherwise (`recount`).
- The known answers of the doubles: 1,706.021 us from the first contributing sample to the decision of the cuSense-like branch, and 19,983 ms from release to release on a clock that steps 20 s per visit.

None of this is a measurement. The doubles run no receiver, no CUDA and no MPS daemon. On the Spark the same three commands pass: 31 cases, 8 cases, and the rehearsal of 6 cases in 172 s on the host twin built for aarch64.

## Final choices

Where the card left a choice, the build took one, and the delivery named each as a reading to confirm. The sprint was accepted on them on 2026-11-30, and they are final for the tickets that follow. Each is also a row or a card of the [development plan](../dev/DEVELOPMENT.md#phase-s4).

1. **One loop, two operations.** `test` and `continuous` are rows of one table of rules, and no statement compares the name of an operation. `continuous` is the default and is what is shown. A gate deploys the pass first and loops only a list in which every scenario functions.
2. **A visit is built from accepted code.** It is launched from the specification that the Sprint 4.1 gate builds for its arm, reduced through the Sprint 4.2 gate and counted again by the second reduction. `run_demo.py` loads `tests/integration/mps_pacing.py` and `tests/integration/demo_scorecard.py` by path and holds no second implementation of a launch or a reduction. The price is a script that depends on two files under `tests/`. Moving those functions into the package is a change for a later ticket, with its own gate.
3. **A verdict says that a scenario functions, and it grades no service level.** `launch`, `streams`, `reconciled`, `recount` and, from S4.4, `kpi`. A check that a later sprint builds is `not_built` and never passed, and the exit status of `test` says nothing about it; since S4.4 no check is left in that state. A visit that skipped releases functions when it reconciles: its skipped releases stay in their denominators and in its line.
4. **A status decides what may fail.** The list, the bounds and the gates are `proposed`. A proposed bound is measured against and reported and fails nothing. The gates read one concurrent visit of a graded loop beside its controls, never a pool, and are graded only under `calibrated` levels.
5. **A repetition is one loop.** `--loops N` includes the warm-up loop. The 60 seconds are asked of the graded loops as a whole. All scenarios of a list replay the same entries. The roles are `graded`, `control` and `diagnostic`.
6. **A stop is orderly, and evidence is never overwritten.** The first signal lets the visit in flight end, the second interrupts it and leaves it in no count. A deployment directory is new, a visit has a directory of its own, and the retention never touches a graded loop.
7. **The live file of the sensor is on by default.** `--live off` gives the specification of the accepted Sprint 4.1 gate unchanged.
8. **The first list holds no overload scenario.** Sprint 4.1 accepted none, and `consumer_exit` shows bounded observer loss while radio jobs advance.

## Limits

- The accepted run replays validation entries under proposed levels: no figure of it is a verdict, and no held-out episode was read.
- A pass has no warm-up loop. The first concurrent visit of a session skipped releases once in the three sessions of 2026-11-30, and the verdict of a scenario does not ask for timeliness.
- A build receipt binds every file of its tree. An edit of a README under `native/ocudu_adapter`, `native/obs_ring` or `native/sense_core` invalidates the build: the closing documents of Sprint 4.1 did that to the adapter, and the first deployment of this sprint refused to start until `make adapter-build-o3` had rebuilt it, to the same bytes.
- Calibrated levels and bounds (S4.6) are open, and so is the graded showing on the held-out episodes, which closes the ticket. The KPI check and the feed are built and accepted with S4.4. The page is built with S4.5 and waits for its gate, `make accept-s4.5`: a deployment starts its page server with `--gui on`, and this gate does not attach it.
- The loop interleaves the arms in time and does not randomize their position. The manifest names the scenario that precedes every visit (`transition.from`).
- The delay-Doppler head runs on the reference runtime, and the native latency of the showing is that of the cuSense-like branch.
