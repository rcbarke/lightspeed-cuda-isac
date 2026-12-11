# The scorecard of the demonstration

The contract of Sprint 4.2 (`demo_scorecard`): what an opportunity is on the radio side and on the sensing side, the states it ends in, the deadlines with their status, the map between the radio clock and the host clock, the parts of a latency, how a count treats a window at the threshold, the cold start as its own row, the second reduction, and the record `demo_scorecard.json`. [Paced clients under MPS](MPS_PACING.md) | [observation contract](OBSERVATION.md) | [KPI stream](KPI.md) | [measurement protocol](../research/EVALUATION.md) | [sprint card](../dev/DEVELOPMENT_DEMO.md#phase-s4)

**Status.** Accepted on the DGX Spark `spark-ecf8` on 2026-11-29 (UTC): `make accept-s4.2` passed on its first run at commit `fc713c3`, run `s42-spark-ecf8-20261129T223630Z`, on the accepted Sprint 4.1 run `s41-spark-ecf8-20261123T222740Z`: 11 of 11 cases, 39 of 39 checks, hardware gate closed, 793 unit tests with none skipped. Every count that the Sprint 4.1 run fixes was found, by two reductions that share no code. The sprint needs no GPU: it reduces what the GB10 wrote. [What the accepted run measured](#what-the-accepted-run-measured) | [what a development host showed](#what-a-development-host-showed)

**Two choices of this sprint, confirmed on 2026-11-29.** The release of a slot is the end of that slot, not its start as Sprint 4.1 wrote: [the two clocks](#the-two-clocks). And a service level carries a status: the deadlines, the allowance and the band of the threshold are `proposed` values taken from the profile and from Sprint 4.1, and they grade nothing until S4.6 replaces them: [service levels](#service-levels). Both are final for the tickets that follow.

## What the sprint adds

| Path | Holds |
|---|---|
| `src/ocudu_cuda_isac/evaluation/demo.py` | The scorecard: the reductions of the radio side and of a sensing branch, the rows of one launch, the pooling rule, the card of an arm, the relations that make every opportunity count once, the flat integer counts. It reads no file and no clock. Standard library only |
| `src/ocudu_cuda_isac/evaluation/recount.py` | The second reduction: the same integer counts from the raw files of one launch. It imports nothing of this package and is run in an interpreter of its own |
| `tests/unit/test_demo_scorecard.py` | The unit gate of the card: 35 cases on records that the test writes itself. Standard library only |
| `tests/unit/test_demo_scorecard_driver.py`, `tests/unit/demo_scorecard_double.py` | The driver as a rehearsal on a stand-in Sprint 4.1 run whose decisions are put on the clock of its receiver, with a known answer for every latency |
| `tests/integration/demo_scorecard.py`, `configs/integration/demo_scorecard.json` | The driver of the gate and its configuration with the service levels |
| `scripts/accept_s4_2.sh`, `tests/test_accept_s4_2.py` | The gate runner, `make accept-s4.2`, and the checks of what it decides before anything is reduced |

No native source changes, no tool is rebuilt, and no file of Sprints 0 to 4.1 or 5.2 changes its bytes except the `Makefile` and the documents. The sensing package still imports nothing of `evaluation`.

## Opportunities

A count of the scorecard is a count of opportunities that were declared before the run. Three kinds exist.

**A radio job** is one offered release of `pacing/releases.jsonl`: the tap of one grid and its decodes. Its deadline is its scheduled release plus the allowance its run was configured with, and the deadline is inclusive. Every offered job ends in one state:

| State | When |
|---|---|
| `within_allowance` | The job was done at or before its release plus the allowance |
| `overrun` | It was done later |
| `skipped` | It could not start within its latest start. It keeps its key and its radio record |
| `unfinished` | It started and has no end |

**A transport block** is one decode of one job on one backend, under the key `<opportunity_id>/<backend>` of `radio/radio.jsonl`. The evaluator compares the decoded bytes of every CRC pass with the original block itself. The outcome of the scorecard follows from the decoder's CRC flag and from that comparison, not from the outcome the receiver wrote: `decoded` (CRC pass, every byte equal), `payload_mismatch` (CRC pass, other bytes: a correctness failure), `crc_fail`, `decoder_error`, `timeout`, `not_dispatched`. A record that says otherwise than the comparison is counted under `inconsistent_records`. A release that was skipped has a block that was never dispatched, and both stay in their denominators.

**A sensing window** is declared by the offered schedule and by the specification of its branch: one TDD period with every slot of the specification for the cuSense-like branch, one window of `periods` periods every `hop_periods` for the delay-Doppler branch, counted from the first period of a realization that the schedule offers a slot of the sequence in. A period of which the schedule offers too few slots declares no window. Every declared window ends in one state:

| State | Decision line | Meaning |
|---|---|---|
| `timely` | `ok` | Scored, and published at or before the deadline |
| `late` | `ok` | Scored, and published after it |
| `dropped` | `gap`, `stale`, `stale_skipped` | The sensor gave the window up: an observation never arrived, or the sensor was behind |
| `invalid` | `invalid` | The window was complete and not usable |
| `missing` | none | No terminal line exists: the sensor was not running, or no record of the window reached it |

A line that reports a window as filling (`insufficient_history`) ends no window, and a refused record (`rejected`) has no window. Two terminal lines for one window, a terminal line for a window that was not declared and a scored window that names other observations than its declaration are refused as errors, not counted.

One window per realization is selected before its outcome is known: the last declared one, whatever became of it. Counts by episode use that window only.

## Service levels

The configuration of the gate holds one object, `demo-service-levels/v1`:

```json
{
  "schema": "demo-service-levels/v1",
  "status": "proposed",
  "clock_map": "release_is_slot_end",
  "radio": {"allowance_us": 500},
  "sensing": {"cusense_like": {"deadline_us": 5000}, "delay_doppler": {"deadline_us": 50000}},
  "threshold_band": {"logit": 0.05, "rule": "as_published"}
}
```

`status` is `proposed` or `calibrated`, and it is repeated wherever a level is applied: `allowance_status` of a radio card, `deadline.status` and `band.status` of a sensing card. The allowance must be the one the run was paced with, or the control case fails. The two deadlines are the starting proposals of `experiments/demo/profile.json`, from the first contributing sample. The band is the tolerance that Sprint 4.1 declared for two decodes of one grid. While the status is `proposed` the gate grades no latency and no detection rate, and it refuses to read a held-out realization. The SHA-256 of the object is in every card, and two runs reduced with different levels are never pooled.

## The two clocks

A record carries the radio time of its first and its last contributing sample in T_c from slot 0 of its epoch. Releases, marks and publications are on the monotonic clock of the host. A latency "from the first contributing sample" needs a map between the two, and the paced receiver fixes it.

| Map | Rule | Used for |
|---|---|---|
| `release_is_slot_end` | The offered release of an opportunity is the instant its slot has ended on the air. A sample at radio time `t` of that slot lies at the release minus the time from `t` to the end of the slot | Every arm with a receiver |
| `release_is_slot_start` | The release is the instant the slot begins: the sentence of Sprint 4.1 | Named so that it can be refused |
| `ready_is_last_sample` | No receiver runs. The host time at which the last record of a window was ready stands for its last contributing sample (Sprint 3.6) | The standalone replay |

**Why the release is the end of the slot.** A receiver holds the whole grid of a slot when the slot is over, and the paced harness hands the grid to the decoder at the release. Sprint 4.1 wrote that the slot begins at its release, which was harmless for its figure, the interval from the release of the first slot to the decision, because that interval needs no map. For the first contributing sample it is not. The reference symbols of the grant are symbols 2 and 11: the first one starts 74.219 us into its slot and the last one ends 428.646 us into it. In the accepted run a decision was published 1,335.4 us after the release of the first slot in the median, which is 335.4 us after the release of the last slot. Read as the start of the slot, the last contributing sample of that window would lie 428.6 us after the same release, 93 us after the decision that used it. The reduction refuses that as a negative latency.

```text
slot:        |---- first ----|---- second ---|---- last -----|
samples:        ^ first sample (74.2 us in)           ^ last sample (428.6 us in)
releases:                    ^ r1            ^ r2            ^ r3 ............ ^ decision
host time:   r1 - 500 us     r1              r1 + 500        r1 + 1,000        r1 + 1,335.4 (median, accepted run)
```

Under `release_is_slot_end` the first sample lies 425.781 us before the first release and the last one 71.354 us before the last release. The latency of a window from its first contributing sample is therefore the interval that Sprint 4.1 reported plus 425.8 us: 1,760.5 us in the median of the accepted run, of which 1,354.427 us are the acquisition. The interval from the release of the first slot is still in every card, as `release_of_first_slot_to_decision`, and the gate reads it back against `runtime.end_to_end` of `mps_pacing.json`: the two agree in each of the three repetitions. The page of Sprint 4.1 carries the correction with a pointer to this section. `src/ocudu_cuda_isac/episodes/mps_pacing.py` is not changed, so the field `clock_map` of an `mps_pacing.json` keeps the earlier sentence: read it as superseded by the `clock_map` of the scorecard.

T_c becomes nanoseconds as `tc * 3125 / 6144`, rounded half up, in integers. A row keeps `clock_residual_ns`, the acquisition by the host clock minus the acquisition by the radio clock: it is zero when the offered schedule is the schedule of the slots, and the gate allows 1,000 ns.

## The parts of a latency

A latency is cut at consecutive marks of one clock. The parts never overlap, and they add up to the latency of every window in whole nanoseconds. A mark that lies before the one ahead of it is a negative latency and an error.

| Part | Ends at | Source |
|---|---|---|
| `acquisition` | The last contributing sample | The radio times of the record, through the map. Fixed by the schedule |
| `slot_remainder` | The release of the last slot | `t_release_ns` of that job |
| `receiver` | The record was ready | `t_ready_ns` of the decision line |
| `publication` | The record was published to the ring | `t_publish_ns` |
| `ring` | The sensor was notified | `marks.t_notify_ns` |
| `hold` | The window was submitted | `marks.t_submit_ns` |
| `ingest`, `kernels`, `engine` | The stages of the native core | `marks.t_ingest_ns`, `t_kernels_ns`, `t_engine_ns` |
| `collect` | The decision was published | `t_decision_ns` |

A sensor on the reference runtime marks no stage of a device: behind `publication` its parts are `front_end` (to `t_window_ns` or `t_features_ns`) and `model`. A standalone replay has no `slot_remainder` and no `receiver`.

The PUSCH service time of the last slot lies inside the part `receiver`: it runs on the same stretch of the host clock, so it is no part of its own and is never added to the parts. On the accepted run the record of the last slot is ready 187.5 us after its release in the median, where the decode of that slot takes 178.1 us: the estimate is ready when the decode ends. `after_radio_job_of_last_slot`, the decision minus the end of that job, is reported as it is, 142 us in the median there, and it is negative for a receiver that publishes its estimate before its decode is done. `post_window` is the latency minus the acquisition, and `sensor_boundary` is the cuSense boundary of Sprint 3.6, from the notification to the decision.

Every statistic is `{count, mean_us, min_us, max_us, p50_us, p95_us, p99_us, p999_us, resolved, undefined}` with nearest-rank quantiles in integer arithmetic. `resolved` says for each quantile whether one sample at least lies beyond it, and `p999_us` is stated only then. No sample is left out, except the first use of a processor inside a schedule, which only a cold run has and which `service_left_out` counts.

## Presence, false alerts and the band

Truth is evaluator-only: the label and the positions of a realization come from the episode set, are joined by the opaque episode key after every decision of the run was written, and are kept in `truth.json` of the gate's output. A card without truth has no presence count.

| Count | Numerator | Denominator |
|---|---|---|
| `timely_presence` | Target-present windows with a timely positive | Every eligible target-present window: late, dropped, invalid and missing ones included |
| `false_alert` | Target-absent windows with a published positive, timely or late | Every eligible target-absent window |
| `false_alert_among_observed` | The same | The scored target-absent windows |
| `not_observed` | Target-absent windows that were dropped, invalid or missing | Every eligible target-absent window |

A late positive is no success. A positive without a target is a false alert whenever it was published. A count is `{numerator, denominator, of, value, undefined}`, and without an eligible case `value` is `null` with the reason in `undefined`: the false-alert share of an arm whose sensor wrote nothing is undefined, not zero.

**A window at the threshold.** The frozen threshold is the logit of a validation window by its rule, and the receiver's estimate differs between two decodes of one grid. A window whose logit lies within the band of the threshold is counted by the decision that was published (`rule: as_published`). It is counted again under `in_band`, and every count of positives carries `as_published`, `at_least` and `at_most`: the values it takes if every window of the band had decided the other way. Two decodes of one grid are never asked for equal decisions. The gate compares the concurrent arm with the standalone replay by the scores of `decisions` in `mps_pacing.json`, and requires that the positives of each arm lie inside the bounds of the other and that every flip of the record lies inside the band.

**Position.** For scored windows of target-present realizations with a location: the distance in metres on the scene grid between the estimate and the true position at the last opportunity of the window, for the raw estimate, for the mean of the maps and for the Kalman filter, each with its eligible count, mean, median, 90th percentile and maximum. Windows without a location are counted.

## The cold start and what is never pooled

The first use of a receiver is a decode of the lead-in (Sprint 4.1). `pacing/lead_in.jsonl` is no file of releases: a line of it carries the key of the opportunity it repeats, and joined by key over both files that opportunity would count twice. `reduce_radio` refuses a `pace-lead-in/v1` line among the releases, refuses a second line under one key whatever its schema, and takes the decodes of the lead-in as an argument of their own. The card has one row for them, `cold_start`: the runs, the decodes, the service time by position, the time before the first release, the first release behind them, the number of releases that are the first use of their receiver, and what a schedule without a lead-in was measured to lose. No decode of the lead-in is a sample of a statistic of the schedule.

`scorecard()` pools the repetitions of one arm and refuses, by name: two arms or two acquisitions, a run without a lead-in with one that has it, two lead-ins, two schedules, two sets of service levels, and two runs that differ in the sharing label, the control, the fault, the runtime, the engine or the artifact. The standalone replay (`ai_only`, acquisition `standalone_replay`) has no receiver, uses the map `ready_is_last_sample` and is never a row of the concurrent acquisition (`live`).

## The second reduction

`evaluation/recount.py` counts one launch again from its raw files: `pacing/releases.jsonl`, `pacing/lead_in.jsonl`, `radio/radio.jsonl` with the decoded blocks, the logs of the rings, the log of `sense_feed`, the decision lines, the two plans and the truth file. It shares no code with the scorecard: it has its own line reader, its own closed form for the start of a slot, rational arithmetic for the clock, its own byte comparison and its own window declaration. The driver runs it as `python -I recount.py --request FILE` and compares its counts, by name, with `counts` of the card of the same launch. Both name the same integers, for example `radio.releases.offered`, `radio.tb.cuda.decoded`, `radio.tb.cuda.bytes_matched`, `observations.o3.dropped`, `sensing.cusense_like.windows.timely`, `sensing.cusense_like.windows.target_absent.positive`. A name that only one of them reduces is a difference.

```bash
out=results/runs/<s42 run>/demo_scorecard
python -I src/ocudu_cuda_isac/evaluation/recount.py --request "$out/recount/r0-concurrent.request.json" | python -m json.tool | head -40
```

`counts` is also what the KPI stream of S4.4 has to equal on the same bundle: the stream reduces the same names a third time, with code of its own, and the check `kpi` of a visit compares them. [Counts of the stream](KPI_STREAM.md#counts) The counts of Sprint 4.1 in `mps_pacing.json` are a further reduction, by the readers of that sprint, and the driver reads them back. The gate script adds a third reader of its own: `grep` and `wc` on the raw files of one concurrent launch.

## The record

`demo_scorecard.json` (`demo-scorecard/v1`, `"graded": false`) holds the service levels with their hash, the units, the clock maps, what an opportunity is, the pooled card of each of the four arms under `arms`, the card of every launch under `launches`, the fault arms by kind, the cold start, the agreement of the scores, the pairs of launches with the tap off and on, and the result of the second reduction. A card (`demo-scorecard-arm/v1`) holds `radio` (jobs, time base, per backend the outcomes, the bytes checked and matched, the goodput and the service time), `observations` (where the records of each stream ended), `sensing` per branch (windows, presence by window and by episode, band, latency with its parts, position), `cold_start`, `reconciliation` (every relation between the counts with both sides) and `counts`.

Goodput is correct payload bits over the offered schedule: per run from the first offered release to the last offered release plus the allowance, summed over the runs of a pool. A block counts once per opportunity, backend and run.

Beside the record the gate writes `rows/<launch>.json` (`demo-rows/v1`: one row per job, block and declared window, with every mark in nanoseconds), `recount/<launch>.request.json` and `recount/<launch>.json`, `truth.json`, `grade.json`, `grade.txt`, `comparison.json` and `manifest.json`.

## Gate

`make accept-s4.2` (`scripts/accept_s4_2.sh`) on the DGX Spark that passed `make accept-s4.1`. It needs the accepted Sprint 4.1 run, the newest or `S41_RUN=`, with the Sprint 3.5 run and the episode set that run names where they were, and NumPy and PyTorch in `isac` for the readers. It starts no receiver, no sensor, no MPS daemon and no CUDA work, and it compares the files of the control before and after. The driver reads every launch with the readers of the sprints that wrote it and grades eleven cases:

| Case | Checks | Grades |
|---|---|---|
| `control` | `run`, `plans`, `levels`, `truth` | The Sprint 4.1 run is accepted with a closed hardware gate, its plans have the hashes its record names, the allowance of the levels is the one of the plans, and the truth is joined without a held-out entry |
| `reduce` | `launches`, `every opportunity once` | Every launch that ran clean is reduced, and every relation between its counts holds |
| `dsp_only` | `counts`, `bytes`, `jobs`, `service`, `observer off` | The counts and the service time are those of the record, every CRC pass has its original bytes, every job is in one state |
| `capture_only` | `counts`, `bytes`, `jobs`, `service`, `observations` | The same, and the account of each ring |
| `concurrent` | `counts`, `bytes`, `jobs`, `service`, `observations`, `windows`, `presence`, `latency`, `read back`, `delay_doppler windows` | The same, every declared window in one state, presence with its denominators, the latency in parts that add up, and the figure of Sprint 4.1 read back |
| `standalone` | `windows`, `kept apart`, `scores`, `band` | The replay is labeled, refused as a row of the concurrent arm, compared by the scores of the record and covered by the band |
| `pairs` | `decoded bytes` | The tap off against the tap on: the same original and the same decoded bytes under every key |
| `faults` | `consumer_exit`, `consumer_restart` | A skipped release and a lost estimate stay in their denominators, and the windows of a killed sensor are missing |
| `cold_start` | `apart`, `one key, one release`, `never pooled` | The row of the lead-in, the refusal of a join over both files, the refusal of a cold run beside a warm one |
| `independent` | `counts` | The second reduction agrees on every integer count of every launch |
| `records` | `record`, `undefined` | `demo_scorecard.json` is written and not graded, and every count without an eligible case is undefined |

That is 39 checks. The hardware gate of the grade is `closed` only when every check passed on a run that Sprint 4.1 accepted on hardware. `python tests/unit/test_demo_scorecard_driver.py -v` runs the same driver with `--rehearsal` on a stand-in.

## What a development host showed

On an x86_64 host without a GPU, without MPS and without an OCUDU build, on 2026-11-29 (UTC):

- The unit gate passes 35 cases with NumPy and PyTorch blocked in the interpreter. Seven rules of the scorecard were changed one at a time (an exclusive deadline for a window, for a job and for a block, an empty band, a mismatch counted as decoded, a clock rounded down, two terminal lines accepted), and each change fails a case.
- The driver rehearses 11 of 11 cases and 39 of 39 checks on a stand-in Sprint 4.1 run of twelve launches, with its hardware gate open. Every latency has the answer of the model of the double: 1,706.021 us from the first contributing sample of a cuSense-like window to its decision, 1,354.427 us of acquisition, and 6,433.221 us for the delay-Doppler branch. The two reductions name the same 1,080 integer counts and agree on all of them.
- Fourteen injected faults each fail the check that names them, among them a block with another byte that the receiver calls decoded, a decision before its engine mark, the clock map of Sprint 4.1, a plan edited after the run, held-out entries under proposed levels and a latency of the record that is 1 ns off. A second reduction that counts one release more, and one that ends without a count, fail the case `independent`. A decision that is 6 ms late fails nothing and is counted as late by both reductions.
- On a second stand-in one window is scored 1e-03 above the threshold beside the receiver and 1e-03 below it alone. The gate passes with the flip listed and one positive more in the concurrent arm, inside the bounds, and with a band of zero the check `band` fails alone.
- The gate runner passes 8 tests against an interpreter that fails every command: the newest accepted run is chosen, a failed one and one without its record are passed over, and the record reader and the third reader are run as the gate runs them.
- The unit suite passes 793 tests on Python 3.13 with NumPy and PyTorch, 50 more than before the sprint. On Python 3.11 and 3.12 without NumPy the unit gate and the gate runner pass and the driver rehearsal is skipped, as on the hosted runner.
- The gate script itself ran end to end in a scratch checkout, on a stand-in run whose records were edited to read as accepted: it chose the control, ran the driver, read the record, counted one launch with `grep` and `wc` and found the control unchanged. Only its last line failed there, the check of the pinned sources, which that checkout does not hold.

## What the accepted run measured

`make accept-s4.2` passed on `spark-ecf8` on 2026-11-29 (UTC) at commit `fc713c3`, run `s42-spark-ecf8-20261129T223630Z`, on its first run: 51 gate lines, 49 PASS and 2 NOTE, and no failure; 11 of 11 cases and 39 of 39 checks of the driver with its hardware gate closed; 793 unit tests with none skipped. The control is the accepted Sprint 4.1 run `s41-spark-ecf8-20261123T222740Z`: 16 of its 17 launches were reduced, the warm-up was not, and its 28,849 files have the names, sizes and modification times they had before the reduction. The truth is that of 40 validation realizations of `demo-set-v1`, 20 with a target and 20 without. No held-out episode was read. The driver, the scorecard and the second reduction ran with the bytes of the delivered patch, by the hashes of the manifest.

**Graded.**

| What | Result |
|---|---|
| Every opportunity once | 12,480 offered releases, 12,480 scheduled transport blocks and 3,440 declared windows of 16 launches each end in exactly one state under a unique key. 250 relations between the counts hold. No key is listed twice, no decision belongs to a window that was not declared and no mark lies before its cause |
| Radio | In each of `dsp_only`, `capture_only` and `concurrent`: 2,880 offered releases, 2,880 jobs done within their release plus 500 us, none skipped, none overrun, none unfinished; 2,880 of 2,880 blocks decoded with 3,504,960 bytes compared and equal; no CRC pass with other bytes and no record that contradicts the comparison. The counts and the service times are those of `mps_pacing.json`. One release of `capture_only` and one of `concurrent` were late: their jobs started 17.9 and 2.3 us after the release time and kept the allowance |
| Observations | `capture_only` and `concurrent`: 2,880 records of each stage eligible for 2,880 released jobs, published and released, none dropped |
| Windows | `concurrent` and `ai_only`: 960 cuSense-like windows declared by the schedule and 960 scored. Delay-Doppler branch of `concurrent`: 120 declared and 120 scored. Each window is in one state |
| Clock | The parts of each of 960 latencies add up to it in whole nanoseconds, no decision precedes its last sample, and the acquisition by the host clock equals the acquisition by the radio clock within 0 ns |
| Read back | The interval from the release of the first slot of a window to its decision equals `runtime.end_to_end` of the record in each repetition: 1,332.4, 1,335.4 and 1,335.1 us in the median, 1,430.3, 1,449.6 and 1,471.4 us at the 99th percentile, 1,641.6 us at most |
| Standalone replay | Labeled `standalone_replay` and refused as a row of the concurrent acquisition. 960 windows scored in both arms: 647 on the same input bytes with the same logit bit for bit, 313 on two decodes that differ, 960 decide alike, no flip. 498 positives as published in each arm, between 492 and 504 by the band |
| Pairs | Six pairs of launches, the tap off against the tap on: 5,760 blocks offered the same original and decoded to the same bytes |
| Faults | `consumer_exit`: 958 of 960 releases released, the 2 skipped ones kept as blocks that were never dispatched, 954 jobs within the allowance and 4 overrun, 958 of 958 decoded; 419 estimates published, 539 dropped, 8 pending. `consumer_restart`: 959 released and 1 skipped, 955 within the allowance and 4 overrun, 959 of 959 decoded; 865 published, 94 dropped, 8 reclaimed. In both, all 320 cuSense-like windows are missing and the delay-Doppler branch, which was not killed, scored 40 of 40 |
| Cold start | Its own row, from nine runs: 54 of 54 decodes of the lead-in gave their original bytes, done 3,812.5 us or more before the first release; by decode, in the median, 1,282.7, 231.0, 189.1, 183.3, 180.8 and 178.8 us; the first release behind them 186.4 us. No release is the first use of its receiver |
| Second reduction | `recount.py` counted each of 16 launches again from its raw files: the two reductions name the same 1,355 integer counts and agree on all of them. The third reader found the counts of the record with `grep` and `wc`: 960 releases, none skipped, 960 decoded radio records, 6 decodes of a lead-in, 960 decision lines of which 320 are scored, 1,168,320 decoded bytes |
| Record | `demo_scorecard.json` with four arms and 16 launches and `"graded": false`. 59 counts and statistics have no eligible case, and each is undefined with its reason |

**Recorded, not graded.** The service levels are proposed, so nothing below is a verdict. The host state is the one of the Sprint 4.1 run that was reduced. No sample is left out of a statistic.

| Latency of a cuSense-like window from its first contributing sample | Median | 95th percentile | 99th percentile | Most | Samples |
|---|---|---|---|---|---|
| `sense_host` beside the receiver under MPS | 1,760.5 us | 1,769.7 us | 1,879.0 us | 2,067.3 us | 960 |
| Of it after the last sample, `post_window` | 406.0 us | 415.3 us | 524.6 us | 712.9 us | 960 |
| Of it the cuSense boundary | 142.3 us | 148.0 us | 207.9 us | 398.8 us | 960 |
| The same branch under time slicing | 1,831.9 us | 1,839.8 us | 1,930.8 us | 2,045.7 us | 320 |
| The same branch on the reference runtime | 3,791.2 us | 3,911.7 us | 6,478.1 us | 52,725.8 us | 312 |
| Standalone replay, map `ready_is_last_sample` | 1,495.0 us | 1,681.1 us | 1,698.6 us | 2,306.8 us | 960 |
| Delay-Doppler branch, reference runtime on the CPU | 36,639.6 us | 36,786.1 us | 37,735.8 us | 37,798.7 us | 120 |

By repetition the first line is 1,758.1, 1,761.1 and 1,760.9 us in the median, 1,856.1, 1,875.3 and 1,897.2 us at the 99th percentile and 1,942.1, 1,968.3 and 2,067.3 us at most. Every window of the concurrent arm is timely against the proposed 5,000 us, and every window of the delay-Doppler branch against the proposed 50,000 us, of which 35,033.3 us are its acquisition.

| Part of the latency beside the receiver | Median | 99th percentile | Share of the median latency |
|---|---|---|---|
| `acquisition` | 1,354.4 us | 1,354.4 us | 76.9 percent |
| `slot_remainder` | 71.4 us | 71.4 us | 4.1 percent |
| `receiver` | 187.5 us | 240.5 us | 10.7 percent |
| `publication` | 4.1 us | 4.5 us | 0.2 percent |
| `ring` | 0.2 us | 0.5 us | |
| `hold` | 5.2 us | 6.5 us | 0.3 percent |
| `ingest` | 17.4 us | 36.5 us | 1.0 percent |
| `kernels` | 6.1 us | 9.3 us | 0.3 percent |
| `engine` | 98.1 us | 135.2 us | 5.6 percent |
| `collect` | 15.4 us | 21.5 us | 0.9 percent |

| Presence against the truth, validation entries, frozen threshold | Timely presence | False alerts | In the band | By episode |
|---|---|---|---|---|
| cuSense-like, `concurrent` | 480 of 480 | 18 of 480, between 12 and 24 by the band | 12 of 960 windows | 60 of 60 detected in time, 0 of 60 false alerts |
| cuSense-like, `ai_only` | 480 of 480 | 18 of 480, between 12 and 24 | 12 of 960 | 60 of 60, 0 of 60 |
| cuSense-like, time slicing | 160 of 160 | 6 of 160, between 4 and 9 | 5 of 320 | 20 of 20, 0 of 20 |
| cuSense-like, reference runtime | 152 of 160: 1 late positive, 7 missing | 7 of 160, between 4 and 9, 1 not observed | 5 of 320 | 19 of 20 with 1 late, 0 of 20 with 1 not observed |
| Delay-Doppler, `concurrent` | 60 of 60 | 0 of 60, between 0 and 3 | 3 of 120 | 60 of 60, 0 of 60 |

The six target-absent windows above the threshold are the same six windows in every repetition of `concurrent` and of `ai_only` and under time slicing, in five of the twenty target-absent realizations, with margins of 0.003 to 0.21 above the threshold. The four windows of a repetition inside the band are the same four as well, two on each side, and the nearest lies 9e-05 below the threshold: the window that Sprint 4.1 met. Position error over the 480 scored target-present windows of the concurrent arm, on the scene grid: 1.97 m in the mean, 1.28 m in the median and 4.11 m at the 90th percentile for the raw estimate; 1.81, 1.26 and 4.06 m for the mean of the maps; 1.80, 1.19 and 4.01 m for the Kalman filter.

| PUSCH service time | Median | 95th percentile | 99th percentile | 99.9th percentile | Most | Samples |
|---|---|---|---|---|---|---|
| Tap off | 183.0 us | 194.5 us | 237.1 us | 314.2 us | 343.6 us | 2,880 |
| Capture only | 178.2 us | 186.1 us | 229.7 us | 310.0 us | 482.4 us | 2,880 |
| Concurrent | 178.1 us | 187.6 us | 231.0 us | 305.6 us | 408.2 us | 2,880 |
| Concurrent, time slicing | 177.3 us | 256.6 us | 261.8 us | | 433.6 us | 960 |
| Beside the reference sensor | 178.0 us | 195.8 us | 239.6 us | | 410.3 us | 960 |

A job of the concurrent arm is done 193.1 us after its release in the median and 424.4 us at most. Receiver goodput is 5,714,803 bit/s, all that was offered, over 4.9065 s of offered schedule: three runs of 1.6355 s. In the fault arms the slowest decode took 2,081.8 and 2,275.6 us and a job started 321.1 and 322.2 us after its release at most.

**What the figures say.**

- **Every known answer of the Sprint 4.1 run was found.** The counts follow from the raw files and not from the record of that sprint, by two reductions that share no code and by a third reader on one launch. The expectations written before the run held: 1,760.5 us for the 1,761 us that the figures of Sprint 4.1 predicted, 1,897.2 us at the 99th percentile of the slowest repetition and 2,067.3 us at most.
- **A window costs 1.76 ms from its first sample, and three quarters of it is waiting for the air.** The acquisition and the rest of the last slot are 81 percent and are fixed by the schedule. Behind them the largest part is the receiver's decode of the last slot, 187.5 us: the estimate is ready when that decode ends. The sensor then takes 142.3 us, of which the engine is 98.1 us. The proposed deadline of 5 ms leaves 3.1 ms unused at the 99th percentile. S4.6 derives the calibrated one.
- **The sensor follows the decode and does not overlap it.** The decision is published 142 us after the radio job of the last slot is done, in every repetition, which is the cuSense boundary within 0.2 us. On this schedule the two clients use the device one after the other, as Sprint 4.1 found from the overlap count.
- **The marks of `sense_host` and of the receiver lie on one clock.** No part is negative in 960 windows, and the offered schedule is the schedule of the slots to the nanosecond.
- **The threshold has a neighbourhood, and the count says so.** Twelve of 960 windows lie within 0.05 of the threshold, six on each side. As published the concurrent arm has 18 false alerts by window, and the band bounds that count between 12 and 24. By episode, on the prospectively selected window, no target-absent realization alarms.
- **Time slicing costs the receiver its 95th percentile.** The median of the PUSCH service time is the same, and the 95th percentile is 256.6 us against 187.6 us under MPS. The sensor pays 73 us in the median, as Sprint 4.1 measured.
- **The reference runtime loses windows beside a paced receiver.** 23 of 960 estimates found no credit, 8 windows have no decision and 7 are later than the proposed deadline. It supports no deadline, as before, and it is the arithmetic that the native core is compared with.
- **A fault of the sensor does not reach the other branch.** With `sense_host` killed, the delay-Doppler branch on the CPU scored 40 of 40 windows in both fault arms. The windows of the killed sensor are all missing, because `sense_host` writes its decisions when it ends. [Limits](#limits)
- **Position on the validation entries is 1.97 m in the mean and 1.28 m in the median**, with a tail of 4.11 m at the 90th percentile. The filter moves the median by 9 cm. The question that Sprint 3.5 handed on is open and nothing of it is graded.

## Limits

- **The service levels are proposed.** Nothing here is a verdict on a deadline. S4.6 declares its rules, calibrates on the same arms and moves `status` to `calibrated`. Only then may a gate read a held-out realization.
- **A killed sensor leaves no decision.** `sense_host` writes `decisions.jsonl` when it ends. The decisions that a killed sensor published before the signal are lost with the process, so every window of a fault arm is counted as missing, also the ones before the fault. `sense_host --live FILE` appends each decision after its publication time: the launcher of Sprint 4.1 does not pass it, and a deployment of S4.3 does, so that the KPI stream and a fault arm keep what was published. The runner of Sprint 4.3 writes `live/sensor.jsonl` in every visit; the scorecard still counts by `decisions.jsonl`. In its accepted run the live file of a sensor that was killed 700 ms into its schedule keeps 137 to 138 decisions, and all 320 windows of that visit are missing in its scorecard. [Deployment](CUSENSE-LIKE_DEMO.md#what-the-accepted-run-measured)
- **The tools of the timed path write their records when a launch ends.** `pilot_ls` writes `radio/` and `pacing/` after its drain, as the rule against a write in a timed path asks. The scorecard is therefore a reduction of finished launches, and a live figure of the radio side has the age of its launch. [KPI stream](KPI.md)
- **The delay-Doppler stream counts its windows from the first record that arrives.** The scorecard declares them from the first period the schedule offers. When the first record of a realization is lost the two differ, and the reduction refuses the launch, because a published decision would otherwise be left out of every count. The accepted run loses no O2 record. A sustained run (S5.3) needs the declaration of the stream in its decision line.
- **A window is keyed by its realization and its period, without the epoch of the ring.** A producer that publishes one realization twice in a launch gives two terminal lines under one key, which is refused. No arm of the demonstration does that.
- **The truth of a position is that of the last opportunity of a window.** A target moves 1.7 mm in a window of 1.4 ms at the 1.2 m/s of the demonstration set, far below a grid cell.
- **Goodput is that of the staged harness**: one fixed transport block of 1,217 bytes per uplink slot of a scripted schedule, with no UE and no core network attached.
