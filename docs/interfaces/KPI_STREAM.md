# The KPI stream of a deployment

The contract of Sprint 4.4 (`kpi_stream`): the record `kpi/v1`, the aggregator process that follows one deployment in either operation, the three kinds of a value, how a value that is held from a finished visit is told from a stale one, the counts that have to equal the scorecard, the settings of the feed, the check `kpi` of a visit, replay and verification without hardware, and the gate. [KPI catalog and page rules](KPI.md) | [deployment](CUSENSE-LIKE_DEMO.md) | [scorecard](DEMO_SCORECARD.md) | [paced clients under MPS](MPS_PACING.md) | [experiment profile](../../experiments/demo/profile.json) | [sprint card](../dev/DEVELOPMENT_DEMO.md#phase-s4)

**Status.** Accepted on the DGX Spark `spark-ecf8` on 2026-11-30 (UTC): `make accept-s4.4` passed at commit `e8facf3`, run `s44-spark-ecf8-20261130T192532Z`, with 33 gate lines passed, one note and none failed, 7 of 7 cases and 18 of 18 checks, hardware gate closed and 890 unit tests: [accepted on the Spark](#accepted-on-the-spark). The gate grades that the stream counts what the scorecard counts and that the feed has no fault. What the accepted records say beyond that is recorded and not graded: [where the time of a window goes](#where-the-time-of-a-window-goes), and [gaps of the consumer beside the aggregator](#consumer-gaps-beside-the-aggregator), which S4.6 has to explain. A first run of the gate failed in the unit suite on a fault of the unit gate of this sprint: [first run on the Spark](#first-run-on-the-spark). The choices of the build that go beyond the card are final with this acceptance: [choices](#choices-to-confirm).

**What this build is.** The stream is derived. The raw records of a visit stay the evidence, the scorecard of Sprint 4.2 stays the reduction that a gate grades from, and no latency and no detection rate is graded from the stream. What the gate of this sprint grades is that the stream counts what the scorecard counts, visit by visit, and that the feed of a deployment has no fault. The page that reads the stream is built with Sprint 4.5: [the live page of a deployment](LIVE_GUI.md).

## What the sprint adds

| Path | Holds |
|---|---|
| `src/ocudu_cuda_isac/telemetry/kpi.py` | The record contract: schema, states, phases, kinds, the faults of a feed, the settings of a feed, nearest-rank quantiles with their sample count, the reader of a growing file that never parses an unfinished line, the comparison of counts with a scorecard, and the reader of a stream that says what is wrong with it |
| `src/ocudu_cuda_isac/telemetry/visit.py` | The reduction of one visit from its raw files to the flat integer counts of its scorecard and to the values a page shows. It is a third count: it imports nothing of the scorecard (`evaluation/demo.py`) and nothing of the second reduction (`evaluation/recount.py`) |
| `src/ocudu_cuda_isac/telemetry/feed.py` | The feed of one deployment: what a source tells it (a visit started, its schedule started, decisions were published, its launch ended, it was reduced, it got its verdict, the deployment ended) and the record of each aggregation window |
| `src/ocudu_cuda_isac/telemetry/follow.py` | The two sources of a feed: a deployment directory as it grows, and a finished deployment on its recorded times |
| `src/ocudu_cuda_isac/telemetry/samplers.py` | The host samplers: GPU through one `nvidia-smi` for the lifetime of the feed, the MPS server and client lists through the control interface, the load of the PHY CPU set from `/proc/stat`, memory, thermal zones, and the cost of the aggregator itself |
| `src/ocudu_cuda_isac/telemetry/aggregator.py`, `__main__.py` | The process `python -m ocudu_cuda_isac.telemetry`: follow, replay, verify, read |
| `scripts/run_demo.py` | Starts the aggregator of a deployment before its first visit (`--kpi on\|off`, default: the profile) and makes the check `kpi` of every visit |
| `src/ocudu_cuda_isac/evaluation/deployment.py` | `BUILT_LATER` is empty: every check of a verdict passes or fails |
| `experiments/demo/profile.json` | The object `kpi_stream`: the settings of the feed, with the status `proposed` |
| `tests/unit/test_kpi_stream.py` | The unit gate: 36 cases on the standard library alone |
| `tests/integration/kpi_stream.py`, `configs/integration/kpi_stream.json` | The driver of the gate and its configuration: seven cases, 18 checks |
| `tests/unit/test_kpi_stream_driver.py` | The rehearsal of the driver on a host without a GPU |
| `scripts/accept_s4_4.sh`, `tests/test_accept_s4_4.py` | The gate runner `make accept-s4.4` and its checks |
| `Makefile` | `accept-s4.4` and `demo-kpi` |

The sprint changes no native source. The adapter and the sensing core are those that Sprint 4.1 accepted, and the gate verifies them against their receipts and builds nothing.

## Data path

| Step | Process | Reads | Writes |
|---|---|---|---|
| 1 | Receiver and sensor of a visit (the two MPS clients), started by `scripts/run_m1.py` | Plans, the ring | The files of a launch under `loops/<loop>/<scenario>/`, and `live/sensor.jsonl` as each decision is published |
| 2 | Runner, `scripts/run_demo.py` | The files of the launch | `launch.json`, `scorecard.json`, `recount.request.json`, the line of `visits.jsonl` |
| 3 | Aggregator, `python -m ocudu_cuda_isac.telemetry` | All of the above, and the host samplers | `kpi.jsonl` of the deployment, and nothing else |
| 4 | Page server and page (Sprint 4.5, [contract](LIVE_GUI.md)) | `kpi.jsonl` | The screen |

The receiver and the sensor never write to the aggregator. They append to their own files, so a stalled aggregator cannot slow a radio job. The aggregator finds what a visit wrote through `recount.request.json`, the object that names the raw files of the visit for the second reduction.

**What a feed has, and when.** The tools of the timed path write no file while a schedule runs: `pilot_ls` writes its records after its drain, and `sense_host` writes its decisions when it ends. `sense_host --live FILE` is the one exception: it appends the line of each decision after its publication time. So a value of the stream has one of three kinds, and every value names its kind.

| Kind | When it is measured | What it holds |
|---|---|---|
| `live` | Sampled in the window of the record | The host samplers, the MPS client list, and from the live file of the visit in flight: the decisions published so far, the latest score and decision with its age, and the latency by the cuSense boundary (notification of the last record to decision) |
| `visit` | Reduced when a visit has ended | Every radio count, the service times, the jobs against the allowance, goodput, the ring accounts, the windows of every sensing branch by state, and the latency from the first contributing sample with its parts |
| `off` | Not in this scenario | The scenario in effect does not produce the stream. The value shown is that of the newest visit that produced it, with that scenario named |

## Run it

```sh
# A deployment starts its aggregator by itself. The stream is kpi.jsonl of the deployment.
make demo-test
make demo DEMO="--loops 4"
python scripts/run_demo.py --kpi off                       # no aggregator: the check kpi derives the counts in the runner

# Follow a deployment by hand, from another terminal (the runner must then run with --kpi off).
PYTHONPATH=src isac/bin/python -m ocudu_cuda_isac.telemetry --run-dir results/runs/<deployment> --print

# A finished deployment, without hardware.
make demo-kpi RUN=results/runs/<deployment>                # compare the stream with the scorecards
make demo-kpi RUN=results/runs/<deployment> KPI="--read"   # one line per record
make demo-kpi RUN=results/runs/<deployment> KPI="--replay --output /tmp/replay.jsonl"
PYTHONPATH=src isac/bin/python -m ocudu_cuda_isac.telemetry --run-dir results/runs/<deployment> --verify --stream /tmp/replay.jsonl
```

| Flag | Meaning |
|---|---|
| `--run-dir DIR` | The deployment directory of `scripts/run_demo.py` |
| (none) | Follow: wait for `deployment.json`, then append one record per window to `DIR/kpi.jsonl` until the manifest exists. A stream is never overwritten |
| `--replay --output FILE` | Derive the stream of a finished deployment on its recorded times into a new file. The host is not sampled |
| `--verify [--stream FILE]` | Compare a stream with the scorecard of every visit. Exit status 0 only when every integer agrees |
| `--read [--stream FILE]` | Print one line per record |
| `--evaluator on\|off` | Join the counts that need the truth of the entries for finished visits (default: the settings of the deployment) |
| `--cadence-hz N` | Another cadence than the settings name |
| `--cpus LIST`, `--phy-cpus LIST` | Where the aggregator runs, and which CPUs it samples as the PHY set |
| `--mps-pipe-dir DIR`, `--mps-log-dir DIR` | The MPS daemon whose client list is sampled |
| `--parent PID` | End the stream when this process is gone |
| `--wait-s N` | How long to wait for `deployment.json` before giving up (default 120) |
| `--output FILE` | Another file for the stream than `kpi.jsonl` of the deployment |
| `--print` | Print the line of each record as it is written |

## The record `kpi/v1`

One JSON object per line, one line per aggregation window, 0.5 s by default. A record is appended with one write and is never changed.

| Field | Content |
|---|---|
| `schema`, `run_id`, `seq`, `t_host_ns`, `window_s` | `kpi/v1`, the deployment, the number of the record from 0 without a gap, the end of the window on the host monotonic clock, and its length |
| `state` | `live`, `stale` or `replay`. `stale` exactly when `stale` lists a fault |
| `source` | `live` for a stream that followed its deployment, `replay` for one that was derived afterwards. A replayed stream can be stale, and this field still says what it is |
| `stale` | The faults of the feed in this window: `fault`, `subject`, `detail` |
| `operation`, `loop`, `phase` | `continuous` or `test`, the loop of the newest visit, and `starting`, `running`, `transition` or `ended` |
| `scenario` | `name`, `position`, `of`, `role`, `arm` of the scenario in effect |
| `visit`, `in_flight`, `next` | The newest visit, whether it has no verdict yet, and the scenario that follows it |
| `radio` | One value: allowance, `jobs` (offered, released, states, within the allowance, misses, lateness, release to done), `backends` (scheduled, outcomes, CRC pass, payload match and mismatch, block error rate, resident fraction, within the allowance, service time, goodput), `cold_start`, `time_base` |
| `sensing.<branch>` | One value per branch of the list: deadline, clock map, band, `windows` (eligible, scored, states, in band, timely), `decisions`, `latency` (first sample to decision, acquisition, post-window, sensor boundary, device), and `last`, the last scored decision of the visit |
| `sensing.live` | The live file of the visit in flight: decisions so far and in this window, `boundary` and `device` with their counts, and `last` with its age |
| `system` | `gpu`, `mps`, `cpu`, `memory`, `thermal`, `aggregator`, each a value of the kind `live`, and `ring` with one value per stream `o2`, `o3`, `feed`: eligible, how each ended, what became of each after publication, the dropped share and the deepest the ring got |
| `visits` | The tally of the deployment: started, counted, functions, fails, interrupted, not reduced |
| `scenarios` | One row per scenario: visits, functions, fails, and the headline of its newest visit with its age |
| `feed` | Faults counted so far, by kind, and the largest age of a held value, the longest transition and the longest visit so far |
| `axes` | First record only: the list with what each scenario produces, the levels, the model, the runtime, the bounds of the deployment and the settings of the feed |
| `reduced` | In the record of the window in which a visit was counted: its integer counts by name |
| `visit_ended` | In the record of the window in which a visit got its verdict: state, verdict, first failed check, whether it is counted, the decisions read of its live file, and the counts of its loop and of the deployment behind it |
| `evaluator` | Present when the evaluator view is on and a visit was counted with truth: presence by label with its bounds and the position error of the newest visit per branch, and the counts that need the truth, apart from `reduced` |
| `ended` | Last record only: why the stream ended, how the deployment ended, the verdict of every scenario, the counts per loop and since the start, the faults and the largest figures of the feed beside their bounds, and the cost of the aggregator |

**A value.** Every measured thing of a record is an object `{kind, value, visit, scenario, age_s, reason}`. A value that is held from a finished visit names that visit, its scenario and its age: one without them is never written, and the writer refuses it. A value that does not exist is `null` with a reason and is never zero. A quantile is the nearest rank in integer arithmetic and carries `count` and `resolved`: five samples give a median and do not resolve a 95th percentile, and the record says so.

**Phases.** `starting` until the first visit of the deployment is counted: the radio and sensing values are `null` with that reason. `running` while a launch is in flight. `transition` between the end of a launch and the start of the next. `ended` in the last record, once: it holds the verdict of every scenario, and a reader waits for nothing behind it. A signal and the end of the runner end the stream the same way, with their reason.

**Not in a record.** `maps` of the [KPI contract](KPI.md) is optional and is not built: the stream carries no estimate magnitude, no location map, no delay-Doppler map and no parity of the two estimates. The page of Sprint 4.5 draws none of them and says so.

## In `continuous` the feed always shows measurements

Host samples are in every record from the first one. From the end of the first visit that produced it on, every record holds a measured value with its sample count for the radio and for every sensing branch, through every transition and through the wrap from the last scenario to the first.

A `visit` value is that of the newest counted visit that produced its stream, by the `streams.produces` of its scenario. It is shown again in every record and is counted once: `reduced` and `visit_ended` name a visit in one record each, and a reader that sums either sums every visit once. An interrupted visit is in no count and gives no value.

The list of the profile starts with `dsp_only`, then `capture_only`, then `ai_only`, then `concurrent`. So the radio is shown from the end of the first visit, the cuSense-like branch from the end of the third and the delay-Doppler branch from the end of the fourth, all inside the warm-up loop. The gate requires exactly that: every value from its first visit on, and all of them before the warm-up loop ends.

## When the feed is stale

`stale` is kept for what was not planned. The end of a visit and the start of the next are planned and are no stop.

| Fault | When | Bound |
|---|---|---|
| `feed_age` | A value that is held from a finished visit is older than the bound | `feed_max_age_s` of `kpi_stream` |
| `transition` | No schedule has started this long after the one before ended | `transition_max_ms` of `deployment` |
| `visit_duration` | A visit in flight has no verdict this long after it started | `visit_max_s` of `deployment` |
| `sampler` | A sampler that delivered before has delivered nothing for this long | `stale_timeout_s` of `kpi_stream` |

A fault is counted once, when it begins, and the record is stale for as long as it lasts. A stale record still holds every value with its visit and its age: it is drawn as held, not as empty. A sampler that never delivered on a host is no fault: it is `null` with its reason in every record. The decision of the live file follows the Unit rule about a producer that stops: a decision older than `stale_timeout_s` is not shown as the latest one, and no value is repeated in its place.

A live feed times everything on its own observations, with the resolution of its cadence: a transition runs from the tick at which a launch ended to the tick at which the next producer announced its schedule (`pilot_ls: schedule start ...` in `producer.log`). A replay uses the recorded times of the deployment. The age of a value counts from the end of the schedule of the visit that gave it.

## Counts

Counts are kept per visit, per loop and since the start of the deployment. The names are those of `counts` of a scorecard: flat, dotted, with integer values, such as `radio.releases.offered`, `radio.tb.cuda.decoded`, `observations.o3.dropped` and `sensing.cusense_like.windows.timely`.

**Three counts that share no code.** The scorecard (`evaluation/demo.py`), the second reduction (`evaluation/recount.py`) and the stream (`telemetry/visit.py`) each count a visit from its raw files. A unit case holds them against each other on a visit with a skipped release, an overrun, a late window, a gap, a missing window and a window in the band. A second one draws forty visits from one seed and puts a job one nanosecond before, on and behind its allowance, a decision one nanosecond before, on and behind its deadline a block on the limit of its job and a logit on and beside the band: whatever side of a rule a value falls on, the three put it on the same one. Each limit is inclusive. A tree test refuses an import between them.

**The evaluator view.** A count that needs the truth of an entry is kept apart: the presence counts by label and the eligible position errors, `sensing.<branch>.(windows|episodes).target_(present|absent).*` and `sensing.<branch>.position.eligible`. With `evaluator_view: finished_visits` they are joined after the decisions of a finished visit are logged and lie under `evaluator`; with `off` the truth is never opened, the stream holds none of them, and the check compares the names that need no truth. Nothing of the truth is in a `live` value.

**The check `kpi` of a visit.** The fifth check of a verdict, behind `launch`, `streams`, `reconciled` and `recount`. The runner waits for the record of `kpi.jsonl` that reduced the visit, `check_timeout_s` at most, and compares its counts with `counts` of the scorecard, name by name: a name that is missing on one side fails as a value that differs does, and a count is an integer. The check passes or fails; it is never `not_built`. With `--kpi off` no aggregator runs, and the check derives the counts in the runner with the reduction of the stream, as a replay derives them, and says so. A fault of the feed is not part of a verdict: the gate grades it.

## Settings

The object `kpi_stream` of `experiments/demo/profile.json`. The deployment freezes it in `deployment.json` under `prepared.kpi`, and the first record carries it.

| Field | Value | Meaning |
|---|---|---|
| `status` | `proposed` | As the bounds of a deployment: Sprint 4.6 calibrates |
| `aggregator` | `true` | The runner starts the aggregator of a deployment |
| `cadence_hz` | 2 | Records per second. It must be one period of `kpi_page.aggregation_window_s` |
| `feed_max_age_s` | 180 | The oldest a held value may be. A stream that one scenario of eight produces is one loop old before its next visit |
| `stale_timeout_s` | 5 | A sampler that stopped, and a live decision that is no longer the latest |
| `check_timeout_s` | 20 | How long the check of a visit waits for its record |
| `evaluator_view` | `finished_visits` | Or `off` |
| `gpu_period_s`, `mps_period_s` | 1.0 | How often the driver and the MPS control interface are read |

## The aggregator

1. It uses the CPU only. The runner starts it with `CUDA_VISIBLE_DEVICES` set to the empty string, the process sets the variable again for itself before it follows, and its last record says whether it maps a CUDA library. It is no MPS client and no GPU compute process. Setting the variable and taking its CPUs are acts of the process: they are in `isolate()`, which `main()` calls and nothing else does. `follow_deployment()` changes neither the environment nor the CPUs of a process that calls it, and its last record reads both as they are. The two tools of the driver that its samplers start, `nvidia-smi` and `nvidia-cuda-mps-control`, get the environment of the deployment as the launcher of Sprint 4.1 gives it to them, without that empty variable, and create no context either. GPU figures come from `nvidia-smi`: one for the lifetime of the feed, which prints a line per period and is read through a pseudo-terminal, so that no line waits in a buffer, and which is started again when it ends. The sample is that of the last GPU the driver lists: the Spark has one.
2. It runs on the CPUs of the tools of `configs/integration/mps_pacing.json` (`0-2,10-14`), outside the PHY CPU set (`5-9,15-19`), and reads its placement back.
3. It opens every file of the deployment for reading and one file for writing: `kpi.jsonl`, created new and never overwritten. `kpi.log` beside it is opened by the runner for what the aggregator prints.
4. It is a session of its own, so a signal to the runner at a terminal does not end the stream before its last record. It ends by itself when the manifest exists, or when its runner is gone.
5. A sampler never stops the feed. What it could not read is its reason.
6. Its last record holds its cost: CPU seconds, wall seconds, the share of one CPU, the records it wrote and the time of a tick.

A field that the driver does not report, as memory on a host with unified memory, is `null` in the sample and is named in `not_reported` beside the fields it does report.

## Replay and verify

A replay derives the stream of a finished deployment from the same files, on the recorded times of its visits, into a file that the caller names. It samples no host. Its counts are those of the live stream and of the scorecards. It reads a deployment that ran before the stream existed, as the two deployments of the accepted Sprint 4.3 run, and one that was copied or moved: a path of a request that is gone is looked for under the directory that is read. The original transport blocks stay where the replay plan names them.

A visit whose raw records the declared retention removed keeps its scorecard and is counted by no replay. Its entry says so, and that is no disagreement.

`--verify` prints the stream, the visits with a scorecard and how many agree on every count, the faults and the largest figures of the feed beside their bounds, the verdict of every scenario, and one line per problem. Its exit status is 0 only without a problem.

## Gate

```sh
make accept-s4.4                                   # S43_RUN=results/runs/s43-..., LOOPS=4
```

It needs the DGX Spark that passed `make accept-s4.3`, with that run and the runs behind it where they were, the adapter and the sensing core as Sprint 4.1 accepted them, and `nvidia-cuda-mps-control` and `nvidia-smi` on PATH. Before anything is deployed it derives the stream of the accepted Sprint 4.3 deployment without hardware and requires that it holds the counts of its scorecards. Then the driver runs seven cases.

| Case | Checks | What must hold |
|---|---|---|
| `control` | `run`, `profile` | The Sprint 4.3 run is ACCEPTED with a closed gate and holds its two deployments; the profile declares the settings of the feed, the aggregator on, 2 Hz, and three loops after the warm-up |
| `test` | `pass`, `stream`, `parity` | One pass beside the aggregator: every scenario once, each on all five checks with `kpi` from a record of the live stream; the stream ends with one record of the phase `ended` with the verdicts of the manifest; every count of every scorecard is in the stream |
| `continuous` | `loops`, `feed`, `measurements`, `counts`, `kinds` | The loops beside the aggregator, two wraps at least; no stale record and no counted fault; every value from its first visit on and all before the warm-up loop ends, across the wraps, and on the Spark every one of the samplers `gpu`, `mps`, `cpu`, `memory` delivered; the counts per visit, per loop and since the start are those of the scorecards and no visit is counted twice; a stream that the scenario in effect does not produce is marked `off` with the scenario it is held from, and every line of every live file was read |
| `replay` | `streams`, `parity`, `read_only` | Each of the four deployments is replayed and verified; `kpi_parity.json` has one entry per visit, with the live stream, the replayed stream and the scorecard equal; no file of a deployment was added, removed or written |
| `inventory` | `process`, `placement`, `cost` | The aggregator is in no MPS client list and no list of GPU compute processes of any launch; it ran on the CPUs of the tools, without a visible device and without a CUDA library; its cost is archived |
| `impact` | `arms` | Six short passes of `dsp_only` and `concurrent` in one session, in the order `feed_on`, `feed_off`, `live_off`, `live_off`, `feed_off`, `feed_on`, each functions. The figures are recorded and not graded |
| `records` | `record` | `kpi_stream.json` and `kpi_parity.json` |

The gate runner then reads both records with the standard library alone, counts one concurrent visit with `grep` and `wc` against the counts that the live stream holds of it, runs `--verify` on the live stream as a user does, and requires that the control is unchanged.

**A count that disagrees with the scorecard fails the gate, and so does a fault of the feed.** The settings of the feed and the bounds of a deployment are `proposed`, and for a transition and a visit a proposed bound fails nothing in the manifest of a deployment. In this gate a stale record fails: the card asks for a feed without one.

**The impact case.** `feed_on` runs the aggregator and the live file, `feed_off` the live file without the aggregator, and `live_off` neither, which is the specification that Sprint 4.1 accepted. Aggregator on against off compares the PUSCH service times; the live file on against off compares the cuSense boundary, the decodes of the receiver and the ring of the estimates. Every arm runs twice and mirrored, so that what a session moves by itself lies on both sides of a difference. The note of the case gives each difference of two arms in the mean beside the most that two passes of one arm differ by, and `kpi_stream.json` holds both under `impact.comparisons`: a difference that is no larger than that spread is not resolved by six passes. `dsp_only` starts no sensor, so its arms `feed_off` and `live_off` run one configuration, and what they differ by is what the session moved without any change. A decision line carries no time at which the records of its window were released, so the hold of the records after a decision is read where the ring counts it: the deepest it got, what it dropped for lack of a free record and what it reclaimed.

## What a development host showed

A host with two cores, no GPU, no MPS daemon and no receiver, on 2026-11-30.

| Gate | Result |
|---|---|
| `python tests/unit/test_kpi_stream.py -v` | 36 cases, standard library only, also under Python 3.11 and 3.12 |
| `python tests/unit/test_kpi_stream_driver.py -v` | The driver as a rehearsal: 7 of 7 cases, 18 of 18 checks, hardware gate open |
| `python -m unittest tests.test_accept_s4_4 -v` | 8 cases on the gate runner |

The rehearsal runs the real runner, the real aggregator as a process of its own and the real `sense_host` of the host twin on the launcher double, on a stand-in for the Sprint 4.3 run that the driver of that sprint produces in the same rehearsal. It ran the pass of eight scenarios and 24 visits in three loops with two wraps beside the aggregator. Every visit passed its check `kpi` on a record of the live stream. The four deployments were replayed, and `kpi_parity.json` has 56 entries, every one equal. The feed counted no fault. From record 6 on, inside the warm-up loop, every one of 36 records holds a radio value and a value of both sensing branches, through both wraps. The aggregator used 0.12 s of CPU in 21.5 s, half a percent of one CPU, with a tick of 1.8 ms in the median, was in no client list of the double and mapped no CUDA library.

**What that host cannot show.** It has no `nvidia-smi` and no `nvidia-cuda-mps-control`: the GPU and MPS samplers are `null` with their reason in every record, and the rehearsal asks nothing of them. The launcher double announces no schedule, so a live transition is timed from the end of a launch. A visit of the double takes a second, so no age and no transition comes near a bound. The inventory of a double names two client PIDs of its own. Service times are those of the double, so the impact case shows only that its arms run. All of this is what `make accept-s4.4` is for.

## Accepted on the Spark

`make accept-s4.4` passed on `spark-ecf8` on 2026-11-30 (UTC) at commit `e8facf3`, run `s44-spark-ecf8-20261130T192532Z`: 34 gate lines, 33 passed and one is the note of the impact case, none failed and none was skipped; 7 of 7 cases and 18 of 18 checks with the hardware gate closed; 890 unit tests with none skipped, the unit gate with 36 cases and the rehearsal of the driver with 7. The adapter and the sensing core verified against their receipts and nothing was built. The gate took 31 minutes, of which the driver on hardware took ten.

| Reading | Value |
|---|---|
| Control | The accepted Sprint 4.3 run `s43-spark-ecf8-20261130T020053Z`, 8 of 8 cases and 22 of 22 checks. Its 75,953 files are unchanged |
| The pass | 8 visits beside the aggregator, each functions on five checks, the check `kpi` on a record of the live stream. 152 records, 18 of the phase `starting`, the last the only one of the phase `ended` |
| The loops | 32 visits in 4 loops with 3 wraps, each functions. 611 records, no fault and no stale record |
| Largest figures against their bounds | A held value 77.0 s old against 180 s, a transition of 9.0 s against 30 s, a visit of 11.5 s against 120 s |
| Always measurements | From record 64 on, inside the warm-up loop, each of 546 records holds a radio value and a value of both sensing branches, through 3 wraps. In 578 records the scenario in effect does not produce a branch, and its value is marked `off` |
| Counts | 80 entries of `kpi_parity.json`, every one equal: the live stream, the replay and the scorecard for the 40 visits of the gate, the replay and the scorecard for the 40 visits of the Sprint 4.3 run. 29 to 145 names per visit, 3,220 integers in the continuous deployment, 26,880 offered releases among them |
| Live decisions | The stream read every line of the live file of 20 visits as it was appended, 4,925 decisions |
| Samplers | The GPU in 610 of 611 records, the MPS client list in 608, the PHY CPU set in 610. The GB10 reports no memory figure: it is `null` and named in `not_reported` |
| The aggregator | In none of the 136 and 538 inventories of the two deployments; on the CPUs 0-2 and 10-14 and on none of 5-9 and 15-19; no visible device and no CUDA library; 4.54 s of CPU in 305.5 s, 1.49 percent of one CPU |
| Replay | Four deployments in 0.4 s to 1.6 s each, without hardware. The 151,823 files of the four deployments are unchanged |
| A third reader | `grep` and `wc` on `0001/concurrent` find 960 releases, 960 decoded records and 960 decision lines of which 320 are scored: the counts of record 216 of the stream |

**The impact case, recorded and not graded.** Medians of one pass in us, two passes per arm, in the order `feed_on`, `feed_off`, `live_off`, `live_off`, `feed_off`, `feed_on`:

| Figure | `feed_on` | `feed_off` | `live_off` | On against off, in the mean | Two passes of one arm differ by up to |
|---|---|---|---|---|---|
| `dsp_only`, PUSCH service | 177.3 and 181.6 | 172.3 and 174.2 | 180.3 and 175.5 | +6.2 | 4.8 |
| `concurrent`, PUSCH service | 181.6 and 180.9 | 176.7 and 177.8 | 192.7 and 177.2 | +4.0 | 15.5 |
| `concurrent`, cuSense boundary | 148.2 and 146.2 | 146.9 and 148.1 | 248.0 and 142.8 | -0.3 | 105.2 |

In `dsp_only` the arm beside the aggregator lies 6.2 us above the arm without it, which is more than the 4.8 us that two passes of one arm differ by; the first run gave 8.3 us beside 8.2 us. `dsp_only` starts no sensor, so `feed_off` and `live_off` are one configuration there, and against its four passes the arm beside the aggregator lies 3.9 us higher in this run and 6.4 us in the first. The session moves more than that: every arm of `dsp_only` is about 12 us faster in this run than in the first, and the full visits of this run are 8.9 us faster than those of the Sprint 4.3 run in the mean of seven scenarios, where those of the first run were level with it. A cost of the aggregator of a few microseconds on the median of the PUSCH service is neither shown nor excluded by six passes in a fixed order. One pass without the aggregator and without the live file, `02-live_off`, was disturbed by itself: 39 of 960 jobs of its `concurrent` visit ended beyond the allowance, two windows closed as a gap of the ring, and the inference took 153.0 us in the median where the other passes took 98 us.

**Jobs beyond the allowance of 500 us, by session.** The pass and the loops of this run: 299 of 33,600 jobs, 0.89 percent, in each of the seven scenarios with a receiver. The same visits of the Sprint 4.3 run, without the aggregator: 52 of 33,600, 0.15 percent, all in the fault scenarios and in `time_slicing`. Within this run the short passes without the aggregator have more of them than those beside it: 88 of 7,680 against 26 of 3,840. The share follows the session and not the aggregator, and a level for it needs more than one session.

## Where the time of a window goes

A decision line carries the time of every stage of its window, and the release line of a slot carries the job of the receiver, so the latency of a window is the sum of steps that belong to four owners. This is the cuSense-like branch on the native runtime beside the receiver, `concurrent`, in the three graded loops of the accepted run: 960 windows in three visits, none late. The median is that of the three visits, and the last column is the largest 99th percentile among them.

| Owner | Step | Median, us | 99th percentile, us |
|---|---|---|---|
| Air time | First sample to last sample of the window, three uplink slots | 1,354.4 | 1,354.4 |
| Air time | Last sample to the end of its slot, where the job of the slot is released | 71.4 | 71.4 |
| RAN | Release to the start of the decode | 9.2 | 13.6 |
| RAN | PUSCH service: the CUDA PUSCH processor, from the start of the decode to its callback | 177.8 | 291.8 |
| Transport | Callback to the estimate record ready | 0.8 | 0.8 |
| Transport | Publication of the record on the ring | 4.2 | 4.7 |
| Transport | The consumer sees the record | 0.2 | 0.5 |
| Transport | The window is complete and is submitted | 5.2 | 7.0 |
| ISAC | Ingest of the window on the device | 20.3 | 174.6 |
| ISAC | The kernels of the window: mean, clutter, normalizer | 6.2 | 12.0 |
| ISAC | The model on the TensorRT engine | 98.2 | 209.8 |
| ISAC | Detector and publication of the decision | 16.0 | 25.6 |
| | First sample to decision | 1,764.2 | 2,086.0 |

| Owner | Median, us | Share of the latency | Share after the last sample |
|---|---|---|---|
| Air time, set by the frame structure | 1,425.8 | 80.8 percent | 17.4 percent |
| RAN, the PUSCH chain | 187.0 | 10.6 percent | 45.7 percent |
| Transport between the two | 10.4 | 0.6 percent | 2.5 percent |
| ISAC, the sensing chain | 140.7 | 8.0 percent | 34.4 percent |

The largest of the 960 windows took 2,315.5 us against a proposed deadline of 5,000 us. The steps are medians of their own, so their sum, 1,763.9 us, is not exactly the median of the latency.

**What the other scenarios add.** Without MPS, in `time_slicing`, the ingest takes 96.9 us where it takes 20.3 us under MPS, and the window 1,840.0 us. In `ai_only` the sensor reads archived estimates without a receiver: 1,498.1 us, the acquisition and 144 us behind it. The reference runtime does the work of the sensing chain in 1,839.5 us where the native core takes 140.7 us, after waiting 366.4 us for the window: 3,826.0 us in the median, and 7 to 9 of its 312 windows of a visit are late.

**What the records do not split.** The PUSCH service is one figure. The tap delivers the estimate after the receiver's `pusch_e2e_process_full_gpu_optimized` has returned, so the share of the channel estimator inside the 177.8 us is not timed, and a window starts its sensing after the whole decode although its estimate exists earlier. A mark inside the receiver would time it, and S4.6 decides whether to add one.

**Work beside a window, in no step above.**

| Work | Where it runs | What it takes |
|---|---|---|
| The live line of a decision | In the loop of the sensor, after the publication time of the decision: the line is formatted and appended to the live file with one `write` before the records are released and the ring is polled again | In no latency of its own window. It is the one file operation inside the loop of a timed process |
| The aggregator | A process of its own on the CPUs of the tools | A tick every 500 ms: 1.7 ms in the median while a schedule runs, 13.4 ms at its 99th percentile, and up to 104 ms in a transition, where it reduces the visit that ended. 1.49 percent of one CPU |
| A visit around its schedule | The runner and the launcher | A `concurrent` visit takes 11.1 s, of which the schedule of 960 releases takes 1.6 s: 10.3 s in the launch with the start of the processes, the engine, the warm-up, the lead-in and the drain, 0.38 s for the scorecard, 0.15 s for the second count, 0.29 s for the check `kpi`. 8.9 s pass from the end of one schedule to the start of the next |

## Consumer gaps beside the aggregator

The consumer of the estimate ring spins, and it sees a record 0.2 us after its publication in the median. A gap is a window whose last record waited more than 100 us for that. Counted over every visit with the native sensor of the accepted run, of the pass that was started by hand on the same day and of the accepted Sprint 4.3 run:

| | Visits | Scored windows | Visits with a gap over 1 ms | Largest wait of a record | Late windows |
|---|---|---|---|---|---|
| Beside the aggregator | 20 | 6,386 | 4 | 5,425.2 us | 2 |
| Without it | 19 | 6,078 | 0 | 35.2 us | 0 |

| Visit | Wait of the last record, us | Latency of the window, us | State | After the start of a tick, ms |
|---|---|---|---|---|
| The pass, `0000/time_slicing` | 5,425.2 | 7,449.6 | late | 8.6 |
| The pass by hand, `0000/concurrent` | 4,258.0 | 6,098.9 | late | 62.4 |
| The loops, `0002/time_slicing` | 2,579.6 | 4,444.3 | timely | 13.0 |
| The pass by hand, `0000/ai_only` | 1,343.5 | 2,877.3 | timely | 121.3 |
| The pass by hand, `0000/ai_only` | 690.7 | 2,231.4 | timely | 46.3 |

**What the records say.** In each of the five windows the PUSCH job, the ingest, the kernels and the model took what they take in the median: the time was lost before the sensor looked at the ring. No tick of the aggregator overlaps a gap, and each gap begins 8.6 to 121.3 ms after the start of one. Ticks are 500 ms apart, so five waits that had nothing to do with them would all begin that soon after one in 8 of 10,000 cases. A line of `nvidia-smi` arrived in the half second of the gap in two of the five cases and an MPS query ran in the tick before it in two, so neither sampler is common to them. Four visits of 20 against none of 19 is 0.06 in Fisher's exact test, one-sided. Both late windows of the native sensor are among them, and no window of that sensor was late without the aggregator.

**What is not established.** The cause. Between two records the loop of the sensor makes the device calls of a record that fills a window and, after a decision, the `write` of the live line; every tick of the aggregator reads that live file, reads `/proc` and the thermal zones, and appends its own record. Which of these stalls the loop, or whether the loop is taken off its CPU, is not in the records that were read. The lines of the records that fill a window carry their times as well, so the decision files of the five visits say whether the loop stopped before the first slot of the window or between its last two. S4.6 starts there and traces the thread of the sensor: [requirements](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s4-6).

**What it means for the stream.** The gate of this sprint grades counts and the faults of the feed, and both hold. The aim of the feed is that it leaves the timed processes alone, and for the tail of the sensing latency these records do not show that. Until S4.6 has explained the gaps, a late window of a deployment beside the aggregator is read with this section, and `--kpi off` runs a deployment without it.

**Counted again with the page (Sprint 4.5, 2026-12-01).** The accepted run of Sprint 4.5 holds four gaps in 8,607 windows and the pass by hand before it a fifth, 297.7 to 3,537.3 us, one of them a late window. They begin 121.9 to 424.3 ms after the start of the last tick, across the half second between two ticks: the relation above did not repeat. Read with the tool of that sprint, the steps behind the wait are slower than the median of their visit in all five, the model 103.4 to 103.5 us against 98.1 to 98.2 us. The same holds for the two gaps of the accepted run above: the ingest takes 117.2 and 127.9 us against 95.2 and 97.4 us, and the model once 206.6 us against 94.2 us. Those steps are small beside a wait of milliseconds, which is what the paragraph above weighs, and they are not at their median: a thread that was taken off its CPU looks like that. [The tail beside the page](LIVE_GUI.md#the-tail-beside-the-page)


## First run on the Spark

`make accept-s4.4` ran on `spark-ecf8` on 2026-11-30 (UTC) at commit `4f27a4c`, run `s44-spark-ecf8-20261130T164709Z`, and ended `NOT ACCEPTED`. Of its 34 gate lines 32 passed, one is the note of the impact case, and one failed: the unit suite, in 1 of 888 cases. A gate is accepted in one run of every line, so what follows is recorded and is no acceptance. The evidence directory of that run is no longer on the host: the figures of this section are from its `summary.txt`, its gate log and the records of its driver, as they were read on the day.

**The failure.** `unit.test_presence_head` starts the reference sensor of Sprint 3.4 as a process and compares the device it warmed up on with the device of the test. The process reported `cpu`, the test `cuda`.

**Its cause was in this sprint.** `follow_deployment()` set `CUDA_VISIBLE_DEVICES` to the empty string in the process that called it. The unit gate of this sprint called it inside the process of the suite and put the variable back after the first of four calls only. The suite runs its files in one process and in the order of their names, `test_kpi_stream` before `test_presence_head`, and a child inherits the environment of its process: every process that a later case started saw a host without a GPU. A development host has no GPU to lose, so the unit gate, the rehearsal and the suite passed there. The aggregator of a deployment was not involved: it is a process of its own, and `start_beside()` gives the variable to that process alone.

**The correction.** The two acts that change a process, the variable and the placement on CPUs, are in `isolate()`, which `main()` calls before it follows and nothing else calls. `follow_deployment()` changes nothing of its caller. Every case of the unit gate ends by comparing the environment and the CPUs of its process with what it found. One case starts the aggregator as a process with a device named in the variable and reads the empty string, no CUDA library and its one CPU from its last record. The tree case allows a change of the process in `isolate()` alone. The earlier behavior fails two cases of the unit gate.

**What the hardware part recorded.** The driver runs in a process of its own, after the unit suite, and the failure did not reach it.

| Reading | Value |
|---|---|
| Driver | 7 of 7 cases, 18 of 18 checks, hardware gate closed |
| Stream of the pass | 153 records over 8 visits, 18 of them of the phase `starting` |
| Stream of the loops | 609 records over 32 visits and 3 wraps, no fault and no stale record. From record 64 on, inside the warm-up loop, each of 544 records holds a radio value and a value of both sensing branches |
| Largest figures against their bounds | A held value 77.0 s old against 180 s, a transition of 9.0 s against 30 s, a visit of 11.5 s against 120 s |
| Counts | 80 entries of `kpi_parity.json`, every one equal: the live stream, the replay and the scorecard for the 40 visits of the gate, the replay and the scorecard for the 40 visits of the accepted Sprint 4.3 run. 3,220 integers compared in the continuous deployment |
| Samplers | `nvidia-smi` and `nvidia-cuda-mps-control` answered the aggregator. The GB10 reports no memory figure: it is `null` and named in `not_reported` |
| The aggregator | In none of the 136 and 538 inventories of the two deployments; on the CPUs 0-2 and 10-14 and on none of 5-9 and 15-19; 4.53 s of CPU in 304.5 s, 1.49 percent of one CPU; a tick of 1.92 ms in the median and 105.7 ms at most |
| Replay | Four deployments in 0.4 s to 1.6 s each, without hardware. The 75,953 files of the control are unchanged |

**What the impact case of that run resolves.** Medians of one pass in us, two passes per arm:

| Figure | `feed_on` | `feed_off` | `live_off` | On against off, in the mean | Two passes of one arm differ by up to |
|---|---|---|---|---|---|
| `dsp_only`, PUSCH service | 192.6 and 193.9 | 185.2 and 184.6 | 184.6 and 192.8 | +8.3 | 8.2 |
| `concurrent`, PUSCH service | 193.1 and 190.3 | 190.2 and 191.6 | 192.6 and 192.6 | +0.8 | 2.7 |
| `concurrent`, cuSense boundary | 151.3 and 152.0 | 152.5 and 156.2 | 154.1 and 153.5 | -2.7 | 3.7 |

`dsp_only` starts no sensor, so `feed_off` and `live_off` ran one configuration there, and its two passes without the live file lie 8.2 us apart: as far as the arm beside the aggregator lies from the arm without it. No difference of the case is larger than what one arm differs from itself by, so six passes resolve none. The note of that run printed the medians alone, which reads as a cost of 8 us; the note now prints both figures.

**The same question on the full visits of two runs.** The pass and the four loops of this run ran beside the aggregator. Those of the accepted Sprint 4.3 run, `s43-spark-ecf8-20261130T020053Z`, ran without it on the same day, with the same `pilot_ls` (`844aa4be0802`) and the same `sense_host` (`167d62d180a5`). The median of the PUSCH service time of a visit, as the visit lines of `kpi-stream.log` and `advisor-demo.log` print it, over the five visits of a scenario in each run, in us:

| Scenario | Beside the aggregator, median (lowest to highest) | Without it, median (lowest to highest) | Difference |
|---|---|---|---|
| `dsp_only` | 184.5 (181.2 to 189.2) | 185.9 (178.0 to 193.6) | -1.4 |
| `capture_only` | 190.1 (184.9 to 190.8) | 190.3 (178.9 to 192.7) | -0.2 |
| `concurrent` | 192.0 (189.7 to 192.9) | 190.8 (190.6 to 195.3) | +1.2 |
| `reference_runtime` | 192.0 (185.3 to 194.8) | 188.6 (184.7 to 193.6) | +3.4 |
| `time_slicing` | 184.0 (180.6 to 185.8) | 184.8 (183.1 to 187.2) | -0.8 |
| `consumer_exit` | 185.8 (185.4 to 191.1) | 187.3 (186.4 to 190.0) | -1.5 |
| `consumer_restart` | 189.7 (185.0 to 192.8) | 190.6 (186.2 to 192.9) | -0.9 |

The seven differences have a mean of -0.03 us and lie between -1.5 and +3.4 us. The five visits of one scenario span 3 to 16 us within one run. Counting the short passes as well, 47 of 37,440 jobs ended beyond the allowance of 500 us beside the aggregator and 53 of 41,280 without it, 0.13 percent each. Two runs are two sessions, so this is an observation on archived records and no graded comparison: at the resolution of these runs the aggregator moves neither the service time nor the share of jobs within the allowance.

**One late window.** `0000/concurrent` of the pass of that run counted 319 timely windows of 320 and one late one, and a pass started by hand before it, `demo-spark-ecf8-20261130T164422Z`, one in the same visit. The accepted run and its records say where that time went: [gaps of the consumer beside the aggregator](#consumer-gaps-beside-the-aggregator).

## Choices to confirm

These go beyond the card or read it one way where it allows two. They are final with the acceptance of 2026-11-30.

1. **The stream counts a visit with code of its own.** It reads the raw files that `recount.request.json` names and shares no code with the scorecard or the second reduction. The alternative, reading the counts out of `scorecard.json`, would make the parity of the gate a comparison of a file with itself.
2. **The evaluator view is on for finished visits, and apart.** Counts that need the truth are joined only after a visit has ended and lie under `evaluator`. `--evaluator off` leaves the truth unopened.
3. **`state` keeps the three values of the KPI contract, and `source` is new.** `live`, `stale` and `replay` say how to draw a record; `source` says whether the stream followed its deployment, so that a replayed stream can be stale.
4. **The runner starts the aggregator.** `kpi_stream.aggregator` and `--kpi on|off` decide. With it off the check derives the counts in the runner, which is the off arm of the impact case.
5. **A live feed times on its own observations.** Its transition and its ages have the resolution of the cadence and can differ from the manifest of the deployment by a tick. A replay uses the recorded times.
6. **"After the first visit" is read per stream.** The list starts with a scenario without a sensor, so no sensing value exists after the first visit. Every value is required from the first visit that produced it, and all of them before the warm-up loop ends.
7. **The verdict of a visit is counts only.** A fault of the feed fails the gate and no visit.
8. **A stale record fails the gate under proposed settings.** The card asks for it. `feed_max_age_s` is 180 s so that a value that one scenario of eight produces has room for two loops of the accepted run.
9. **No maps and no parity of the two estimates.** `maps` is optional in the contract. The strongest delay-Doppler cell is in no decision line and is not in the stream either.
10. **The hold of the records after a decision is read from the ring.** The accepted `sense_host` marks no release time, and this sprint changes no native source.
11. **The aggregator is started by its own package.** `telemetry/aggregator.py` holds the one `Popen` of the feed, so that the runner still starts no process by itself.

## Limits

- The radio figures of a visit are in the stream when the visit has ended, about 11 s after its launch on the accepted run. A feed of the radio side inside a visit needs a writer beside the paced loop: that changes an accepted tool and belongs to the sustained run of Sprint 5.3.
- The live file belongs to the native sensor. The reference runtime writes none, and its visit shows no `live` decision.
- A replay of a visit needs its raw records and the original transport blocks of its replay plan where they were.
- The settings of the feed are first values. Sprint 4.6 calibrates them with the bounds of a deployment.
- The stream is one file per deployment and grows by about 15 KB per record with eight scenarios. A deployment of hours is the sustained run of Sprint 5.3, which decides its retention.
