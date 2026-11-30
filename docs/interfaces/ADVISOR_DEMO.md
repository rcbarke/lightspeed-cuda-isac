# The deployment of the demonstration

The contract of Sprint 4.3 (`advisor_demo`): the ordered list of scenarios, the two operations of one runner, what a visit is and when its scenario functions, the loops with their transitions and bounds, the three count gates and when they are read, what a stop and an interrupt leave behind, the retention of a long deployment, the files of a deployment, and its report and replay. [Scorecard](DEMO_SCORECARD.md) | [paced clients under MPS](MPS_PACING.md) | [KPI stream](KPI.md) | [advisor walkthrough](../demo/ADVISOR_DEMO.md) | [experiment profile](../../experiments/demo/profile.json) | [sprint card](../dev/DEVELOPMENT.md#phase-s4)

**Status.** Built, and rehearsed on a development host without a GPU. The gate on the DGX Spark, `make accept-s4.3`, has not run: nothing on this page was measured on a GB10. [What a development host showed](#what-a-development-host-showed) | [gate](#gate)

**What this build is, by the sequence decided on 2026-11-29.** The runner, both operations, the unit gate, the rehearsal and the Integrate step on validation entries under the `proposed` service levels. Nothing is graded as a latency or a detection rate, the three count gates are computed and not graded, and no held-out episode is read. The KPI check of a scenario is reported as `not_built` and never as passed: Sprint 4.4 builds the stream and Sprint 4.5 the page. Sprint 4.6 calibrates on this deployment, and the graded showing on the held-out episodes follows it and closes the ticket. A gate that prints `Sprint 4.3: ACCEPTED` accepts this build, and every record of it carries `"closes_ticket": false`.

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

The reduction runs between two visits, when no process of a visit exists, so no timed interval of a schedule contains it. It is a part of the transition, and every visit states its share under `phases` (`launch_s`, `reduce_s`, `recount_s`).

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
| `kpi` | Not built. Sprint 4.4 builds the stream whose counts this check compares with the scorecard |

A check that a later sprint builds is reported with the state `not_built`. It is listed under `not_built` of the visit and of the manifest, it is never counted as passed, and it does not make a scenario fail. Only a check of `BUILT_LATER` may carry that state: any other check that is not reported fails. When Sprint 4.4 lands, the entry leaves `BUILT_LATER` and the check decides like the others.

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

## What a development host showed

On a host without a GPU, without MPS and without an OCUDU build, on the doubles of the earlier rehearsals with the real `sense_host` of the host twin:

- The unit gate, 31 cases, and the checks of the gate runner, 8 cases, on the standard library.
- The rehearsal of the driver: 8 of 8 cases and 20 of 20 checks with the hardware gate open. The pass launched the eight scenarios once in list order and each functions; the loops ran 24 visits in 3 loops with 2 wraps; both deployments replay at both depths; the launch specification of every scenario is the same in the pass and in every loop.
- A `SIGINT` through the handler of the runner: after the first one the visit in flight ends with its verdict and no other one starts, and after a second one the visit is `interrupted` and in no count.
- Each injected fault fails the check that names it, and a failed pass is not looped: a launch without its MPS label and a receiver that exits (`launch`), a sensor without decisions and a release that was not planned (`streams`), a block with other bytes (`reconciled`), a second reduction that counts otherwise (`recount`).
- The known answers of the doubles: 1,706.021 us from the first contributing sample to the decision of the cuSense-like branch, and 19,983 ms from release to release on a clock that steps 20 s per visit.

None of this is a measurement. The doubles run no receiver, no CUDA and no MPS daemon, and the rehearsal says nothing about the duration of a visit, the transitions or the cost of the live file on the GB10.

## Readings of the card

Where the card left a choice, this build took one. Each can be changed without touching the loop.

1. **The runner runs the code of the two accepted gates.** `run_demo.py` loads `tests/integration/mps_pacing.py` and `tests/integration/demo_scorecard.py` by path and calls their functions, so a visit is launched and reduced by statements that the Spark has accepted. The price is that a script depends on two files under `tests/`. Moving those functions into the package is a change for a later ticket, with its own gate.
2. **Roles are `graded`, `control` and `diagnostic`.** The card names two. The third keeps the visits a gate is read beside apart from those no gate reads.
3. **A proposed bound is reported and fails nothing**, as a proposed service level grades nothing.
4. **The exit status of `test` is 0 when every built check passed.** The KPI check is `not_built`, and the status says nothing about it.
5. **`--loops N` includes the warm-up loop.**
6. **The live file is on by default.** Sprint 4.4 reads it and measures its cost against `--live off`.
7. **All scenarios of a list replay the same entries.**

## Limits

- No measurement on the DGX Spark exists for this sprint.
- The KPI check and the feed (S4.4), the page (S4.5) and calibrated levels and bounds (S4.6) are open, and so is the graded showing on the held-out episodes, which closes the ticket.
- The loop interleaves the arms in time and does not randomize their position. The manifest names the scenario that precedes every visit (`transition.from`).
- The delay-Doppler head runs on the reference runtime, and the native latency of the showing is that of the cuSense-like branch.
