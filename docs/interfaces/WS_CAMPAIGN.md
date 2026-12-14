# The campaign of protocol W: the lists, the runner, the rehearsal and the freeze

Implementation index I-15 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-15), selector `ws_protocol`: a lean pass of the freeze of [S9.1](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-1) and of the runner of [S9.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-4). **Accepted on the Spark on 2026-12-13, with protocol W frozen as version 1**, seal `bbea9c4d8c3cad00`, tag `ws-protocol-1`: [the accepted run](#accepted-run) holds the gate, the freeze, the rehearsals of both hosts and every figure that they measured, and [the collection, as it starts](#the-collection-as-it-starts) holds the sessions of I-16. The step was built on that day in parts, each corrected behind a run on a host: [the first runs](#the-first-runs). All eighteen units of the lists are built and were rehearsed, and nothing is owed.

## Contents

- [What the step builds](#what-the-step-builds)
- [Where the data lies](#where-the-data-lies)
- [The lists](#the-lists)
- [The units](#the-units)
- [The record](#the-record)
- [A session](#a-session)
- [Entries and groups](#entries-and-groups)
- [The deciders](#the-deciders)
- [The levels that the rehearsal derives](#the-levels-that-the-rehearsal-derives)
- [The freeze](#the-freeze)
- [The gate](#the-gate)
- [The order on the hosts](#the-order-on-the-hosts)
- [The first runs](#the-first-runs)
- [The accepted run](#accepted-run)
- [The collection, as it starts](#the-collection-as-it-starts)
- [What is owed](#what-is-owed)
- [The released SRS chain](#the-released-srs-chain)
- [The runtime pair of F5](#the-runtime-pair-of-f5)
- [Decided with the step, to confirm](#decided-with-the-step-to-confirm)
- [What a development host could not show](#what-a-development-host-could-not-show)

## What the step builds

| File | What it holds |
| --- | --- |
| [src/ocudu_cuda_isac/evaluation/campaign.py](../../src/ocudu_cuda_isac/evaluation/campaign.py) | Everything that is decided without a process: the lists and their coverage of the cell list, the order of a session, the record `campaign/v1`, the inputs by hash, the derived levels, the ties, the comparisons and the freeze. Standard library only |
| [scripts/run_workshop.py](../../scripts/run_workshop.py) | The runner: `plan`, `block`, `preflight`, `run`, `status`, `record`, `derive`, `freeze`, `files`, `take` and `index` |
| [scripts/ws_stage.py](../../scripts/ws_stage.py) | One step of a unit in a process of its own: a stage of an accepted tool, called as it is with the groups of the run, or the frozen artifacts of a kept job deciding on the windows of the run |
| [experiments/infocom_ws/campaign/lists.json](../../experiments/infocom_ws/campaign/lists.json) | The two lists, `ws-campaign-lists/v1`: eighteen units, all built, the checks of the preflight, the kept jobs, the rules of the blocked and of the withdrawn cells, the readers of the levels and the scopes of the comparisons |
| [experiments/infocom_ws/protocol.json](../../experiments/infocom_ws/protocol.json) | Gains the field `campaign`: the lists, the results root, the rule of a derived level, the reading of a tie, the rule of the spread of a fit and the rule of the collection. Frozen on 2026-12-13 as version 1, with every hash filled but the two slots of I-17 |
| [experiments/infocom_ws/cells.jsonl](../../experiments/infocom_ws/cells.jsonl) | 44 planned cells are written as blocked with what a run showed, and 10 as withdrawn from version 1 with a dated decision: 247 cells, 190 planned, 47 blocked and 10 withdrawn |
| [src/ocudu_cuda_isac/evaluation/workshop.py](../../src/ocudu_cuda_isac/evaluation/workshop.py) | The validator of I-01, amended for the freeze: two slots may stay open with the step that fills them, neither deadline is the primary one, a process names the frozen protocol once, and `draft_of` gives a unit fixture the draft of a frozen record |
| [tests/integration/ws_campaign.py](../../tests/integration/ws_campaign.py) with its [check](../../configs/integration/ws_campaign_check.json) and [gate](../../configs/integration/ws_campaign.json) configurations, and [the gate file](../../experiments/infocom_ws/gates/i15.json) | The driver of `make check-i15` and of `make accept-i15`. It launches nothing |
| [tests/unit/test_ws_campaign.py](../../tests/unit/test_ws_campaign.py), [test_ws_campaign_runner.py](../../tests/unit/test_ws_campaign_runner.py), [test_ws_freeze.py](../../tests/unit/test_ws_freeze.py) and [ws_campaign_double.py](../../tests/unit/ws_campaign_double.py) | 155 unit cases and their stand-ins: a tree, a host and tools in temporary directories |
| [tests/unit/test_framework_rows.py](../../tests/unit/test_framework_rows.py) | 15 unit cases of what the command `research` of `scripts/framework_replay.py` forms its rows of F9 by: the windows that every arm holds, the share of the operating point, and the filtered estimate of a receiver as a view on its least squares: [the first runs](#the-first-runs) |

One accepted file of a build step is edited: [the evaluator of I-07](../../src/ocudu_cuda_isac/episodes/channel_sources.py) named the open groups in three places of one function and now names them once, as the constant `ROLES` of its module, which is what the other evaluators do. Its unit modules pass unchanged. Three unit fixtures of earlier steps formed a draft from the text of `protocol.json` or asserted that the tree holds a draft, and now form it from the record as an object, so that they hold behind the freeze: one case each of [test_ws_protocol.py](../../tests/unit/test_ws_protocol.py), [test_cell_profiles.py](../../tests/unit/test_cell_profiles.py) and [test_host_chain.py](../../tests/unit/test_host_chain.py). No file of the demonstration, no native file, no gate script and no accepted driver is edited.

The parts that followed the first one edit further accepted files of build steps, each so that the job of its own step runs as it was accepted, and each where its section of this page says: the tool of I-14 holds the allocation patterns of a group in the constant `PATTERNS_OF`, which is empty for its own job; `stage_views.o3_view` and `capture_windows` of `domain_matrix.py` are widened for the estimates of the second receiver; and since the second rehearsal of the Spark the job tools of I-07 and of I-08, `scripts/source_stage.py` and `scripts/run_srs_baseline.py`, each hold one constant that their own jobs leave at its accepted value, `LAUNCHES = 1` and `RUN_AGAIN = False`, and that the units of the campaign set. The command `research` of `scripts/framework_replay.py`, which no gate had run, is corrected as [the first runs](#the-first-runs) say.

## Where the data lies

The runs of the build steps I-01 to I-14 stay under `results/runs`. What the rehearsal and the campaign collect lies apart from them, under `results/infocom_ws`, which Git ignores:

```text
results/infocom_ws/
  quick/hosts/<host>/        run --quick: every step at its smallest size. No rehearsal, and read by nothing
  rehearsal/hosts/<host>/    the rehearsal on validation entries. Graded by nothing
  w1/                        the collection under the frozen protocol, version 1
    protocol/<seal16>/       protocol.json, cells.jsonl, levels.json, claims.json, lists.json and freeze.json, by hash
    hosts/<host>/            what one host collected
      campaign.jsonl         campaign/v1: one line per attempt of this host
      sessions/<n>/          one call of run: the preflight, the host state, the order
      units/<unit>/job/      a unit of the dataset: one directory, which a later start resumes
      units/<unit>/attempts/r<rep>-a<n>/   every attempt: its logs, and the output of a timed unit
      files.json             every file of the host by hash, written by the command files
    campaign.jsonl           the lines of every host, merged by the command take
    dataset_index.jsonl      ws-dataset/v1, written by the command index
```

The kept jobs of the build steps are read where they are and never written. What the tree holds of the campaign is small and is committed: the lists, the records of the rehearsals under `experiments/infocom_ws/campaign/rehearsal/`, `levels_derived.json`, `campaign/freeze.json` and, after the collection, `dataset_index.jsonl`.

## The lists

A protocol holds two lists, and the runner executes both into one record. A **unit** is one or more steps of tools that the build steps accepted, with the cells of the cell list that it realizes by selectors on the family, the axes, the labels and the factors of a cell. A cell is realized by one unit, by the cell whose run it shares, or it is blocked with its reason. Two units that select one cell are refused with both names. A unit that is not built names what it is owed, and its cells stop the freeze.

| List | What a unit is | Repetitions | Order |
| --- | --- | --- | --- |
| `dataset` | A replay and its decisions for one cell profile: not timed | One | The order of the list, since a unit reads what the units before it left |
| `timed` | The accepted driver of a step on its accepted configuration, or one session of the station | Three in the campaign, one in a rehearsal | The seeded order of the protocol, behind one warm-up that is no sample |

## The units

| Unit | Host | Built | What it runs | Cells it realizes |
| --- | --- | --- | --- | --- |
| `pusch-20`, `pusch-100` | Spark | yes | The stage `replay` of `scripts/stage_matrix.py` (I-06), then every frozen CNN of I-06 on every arm of its support | F1, F2, F10 and F14 of the CNN at one Spark |
| `controls-20`, `controls-100` | Spark | yes | The stage `scan` of `scripts/stage_controls.py` (I-06.5) on the captures of the PUSCH unit, then the frozen heads and the three statistics of the frozen templates | The delay-Doppler rows of F1, F13 and the statistics of F14 |
| `srs-20`, `srs-100` | Spark | yes | The stages `fixture` and `replay` of `scripts/source_stage.py` (I-07) | None of its own: the baseline units read what it leaves |
| `sources-20`, `sources-100` | Spark | yes | The fixture and the replay of `scripts/further_stage.py` (I-09), the windows of each source, then the frozen head of each | The six further sources of F3 |
| `spark-staged-20` | Spark | yes | The driver of I-05 on its accepted configuration | F6, F7 and F8 on the staged harness at `demo_20mhz` |
| `spark-gnb` | Spark | yes | The driver of I-11 on its accepted configuration | The cells of the gNB of record at both cells |
| `station-mig_off`, `station-mig_on` | Station | yes | One session of `scripts/run_m3.py` (I-13) in the state the station is in | F11 for DeepSig-OCUDU |
| `baseline-20`, `baseline-100` | Spark | yes | [The released SRS chain](#the-released-srs-chain): the stages `export`, `trace` and `shipped` of `scripts/run_srs_baseline.py` (I-08) on the occasions of the SRS unit, for each group that is decided on; the SDK's command at the values of `cfar.pfa` that the kept jobs of I-08 and I-08.5 froze, with nothing searched; then the frozen heads of this project's chain at 4, 8, 16 and 32 occasions | F4 and the SRS cell of F3 |
| `context-20`, `context-100` | Spark | yes | The stages `grants` and `replay` of `scripts/context_matrix.py` (I-14) under the allocation patterns of each group, then the seven frozen fits of I-14 and the three of the reference row of I-06 on the histories of every pattern | The twelve cells of F12 |
| `framework-100` | Spark | yes | Every capture of `pusch-100` of a group that is decided on, through the receiver of the pinned Aerial Framework under each of its three channel filters, as the command `research` of `scripts/framework_replay.py` replays one; the windows of both chains on its estimates; then the frozen CNN of I-06, the frozen heads and the statistics of the frozen templates of I-06.5 on them | F9 and the Framework's rows of F13 and F14 on the Spark |
| `spark-runtime` | Spark | yes | [The runtime pair](#the-runtime-pair-of-f5): the deployed sensor of I-06 alone on the device, through `sense_host` with the engine of the kept job and through the Python reference, on every capture of the PUSCH units of the run for the groups that are decided on, at both cells | The four cells of F5 |

`python scripts/run_workshop.py plan` prints the units with the count of the cells of each, and the order of a session on the host it runs on.

**Blocked cells.** Two rules of the lists write 44 cells as blocked, each with the run that showed the reason: the 40 cells of the Framework's pipeline on the station (4 of F9, 20 of F13 and 16 of F14), which the TensorRT of the station's container cannot build, as [I-10 and the finding of the station](../dev/DEVELOPMENT_INFOCOM_WS.md#i-12) record; and the four cells of the entry `mps_static_sm` of F7, which the control daemon of the Spark's driver does not offer. `python scripts/run_workshop.py block` lists what a rule would write, and `--write` writes it. A cell is never blocked for lack of time.

## The record

`campaign/v1` is one line per attempt, as [S9.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-4) defines it:

| Field | What it holds |
| --- | --- |
| `protocol`, `stage`, `entries`, `graded`, `sample` | The protocol by its hash and its status, `rehearsal` or `campaign`, the entries of the run, and whether a reduction reads the line. A line of a rehearsal and a warm-up are never graded |
| `host`, `protocol_host`, `state`, `session` | The host by its name, the host of the protocol, the state of its GPU (`full_device`, `mig_off` or `mig_on`) and the session |
| `list`, `unit`, `cells`, `repetition`, `attempt`, `order` | The unit with the cells it realizes, the repetition (0 is the warm-up), the attempt of that repetition and its place in the order |
| `outcome`, `reason` | `executed`, `failed`, `blocked`, `interrupted` or `refused`. An attempt that was not executed says why |
| `began_utc`, `ended_utc`, `seconds`, `commit`, `committed` | When it ran, how long, and at which commit of a tree with or without changes |
| `directory`, `inputs_sha256`, `steps` | Where its evidence lies, every input by hash, and each step with its status and its log |

An executed attempt is never run again and never overwritten. A failed attempt stays in the record, and its repetition is a line more. An attempt that was interrupted is found at the next start, from the file it wrote when it began, and is written as that.

## A session

One call of `run` is a session. Before its first unit it checks, and a failed check starts nothing:

1. the tree is committed (a rehearsal may be asked to run on a changed tree with `--uncommitted`, and every line says so);
2. the lock of rule G5 is free;
3. the receipts of the builds verify: the adapter with the route of the receiver's estimate, the sensing core, and for the timed list the DU;
4. the engines that the protocol holds for this host were built on its GPU, by the profile of the host;
5. the host state is recorded, and quiet. A host that is not quiet stops a timed session of the campaign. A rehearsal says so and goes on, and a level it derives says so too.

Then it runs what the record does not hold as executed: the units of the dataset, one warm-up, and the timed attempts in the order that the seed, the unit and the repetition give, which is the same on two hosts. A session that resumes the timed list warms the host up again first. The runner holds the lock of rule G5 while a unit launches, unless the tool of the unit holds it itself. An attempt that failed is run again at once, at most twice (`--retries`), each a line of its own. A unit that still fails is left, the session goes on to its next unit in a rehearsal and in the campaign alike, and it ends with the status 1 and with the words of the last attempt of every unit that remains. `--stop` ends it at the first attempt that is not executed. In a rehearsal a unit of the dataset that the record holds as executed is run once more where it is asked for by name, `--again UNIT`: a further attempt with a line of its own, in the job directory of the unit, whose stages keep the records they have and make again what they set aside. The record of the rehearsal reads the last executed attempt. A timed unit is not run once more, and a unit of the collection is collected once.

**A session of hours.** Three things keep one from ending at a single unit. A fault of the runner itself while it runs an attempt, an error of the file system for one, is a failed attempt with the fault as its reason and its trace in `runner-fault.txt` beside it, and the session goes on. A command that runs out of its time is asked to stop first, with the signal of an interrupt, and is given 90 s: an accepted driver then restores what it changed, the sharing state of the GPU above all. What is left of it after that, and of the processes it started, is killed, each only where it is still the process that was seen below the command. A session that is stopped by hand gives its command the same time before it asks again. And the preflight asks for the space: what the units of the dataset that have no job directory yet are taken to write, which is what the kept jobs of their build steps hold for their cells, once for a rehearsal and one and a half times for the campaign. A session whose host has less free than that, or less than 5 GB, does not start, and one that starts says both figures.

**What a failed attempt says.** Its reason is the `FAIL` lines of its step log, at most six, and not the last line of the log, where an accepted driver says where its artifacts lie. The same lines are in the step of its line of the record, as `failed_lines`. A tool of the study, and a fault of a tool, print no such line and end with their reason, and that last line is kept as before.

**An adverse result is no failed attempt.** An accepted driver holds a launch to bars that said, when its step was built, that the launch measured what it was built to measure. In a campaign a launch that ran to its end, wrote its grade record and missed such a bar is a result: [the plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-16) holds a cell that was executed and gave an adverse result to be complete, and a launch that is run again until it passes would select the launches that are kept. A step of a process may therefore declare `adverse`, the problems of a failed check that are results of its launch, each as a pattern with what it is. Where the driver ends with a status other than 0, the runner reads the grade record that the step expects. If every failed check holds declared problems alone, the attempt is `executed`, its step carries the checks under `adverse`, and its line says so in `note`. Any other failed check, a grade record without results, or no grade record fails the attempt. Two units declare one problem each, the same bar in both drivers: the share of its windows that the study sensor submitted beside the receiver (`expect.min_window_share`, 0.9), on `spark-staged-20` and on `spark-gnb`. The same share missed by the sensor alone stays a failure. To hold a unit to the bar again, its `adverse` is taken out of the lists.

A unit whose inputs no longer have the hashes of the protocol is refused: a set whose manifest changed, with the first entry that differs named; a kept job that is not on the host; or an input that changed since the executed attempt of the same unit.

## Entries and groups

| `--entries` | Stage | Groups a unit of the dataset replays | Protocol | Graded |
| --- | --- | --- | --- | --- |
| `validation` | `rehearsal` | `training` and `validation`, as the job of its build step did | The draft. Refused behind the freeze | Never |
| `held_out` | `campaign` | `training`, `validation` and `held_out` | The frozen protocol, named by `--protocol` with 16 digits or more of its seal | The lines of `held_out` samples |

Nothing reads the group `reserve` under version 1. The tools of the build steps hold the groups they replay as the constant `ROLES` of their module. `scripts/ws_stage.py` leaves it as it is for a rehearsal. For the campaign it names the frozen protocol once for its process, which the readers of a set then hold against the records of the tree, and sets the constant on the modules of its table `SEAMS` and on no other. A module of the table that no longer holds the constant stops the step before a file is read, and a unit case holds every module of the table to it.

## The deciders

A unit of the dataset decides with the frozen artifacts of the kept jobs and fits nothing. An artifact is opened by the hash that its job recorded and held to the hash that the protocol holds of it. A threshold is read and never computed:

| Decider | Artifacts | Threshold |
| --- | --- | --- |
| `cnn` | Every fit of the cuSense-like chain of I-06, on every arm of its support | On the arm it was fitted on, the threshold that the fit froze. On another arm, the threshold of that pairing in the scores of the kept job |
| `linear` | Every head of I-06.5, on the arms of its window | The threshold of its row in `stage_controls.json` of the kept job, at the target of rule 2, with the common target beside it |
| `statistics` | The frozen templates of each arm of the control, by `template_control.open_templates` | The threshold of the row of each statistic in the kept job |
| `linear_sources` | The head of each further source of I-09 | The threshold that its fit froze |
| `context` | The seven fits of I-14 at a cell, both arms on three seeds and the second fit of one seed, and the three fits of the reference row of I-06, on the histories of every pattern that the run replayed | For an arm, the threshold that its fit froze on the validation negatives of the seen patterns together, with the one that the stage `score` of the kept job formed again beside it. For the reference row, the threshold of its fit in I-06 |

On the group `training` nothing is decided. For every artifact, arm and group a decider writes one `ws-scores/v1` file with every score, the labels, the pairs, the threshold and where it was read, and one line of `summary.json` with the ties of the threshold.

**Ties.** A score that equals its threshold is no alert: the reading that the protocol states. The summary counts, for every row, the windows at the threshold and by how many windows the count of decisions would move under the other reading. A row that depends on the reading by more than one window is reported by its area under the curve, as [I-12 decided](../dev/DEVELOPMENT_INFOCOM_WS.md#i-12).

**Parity with the kept job.** On validation entries the windows of a run are those the artifact was frozen on, formed again. A decider joins its scores with those of the kept job by the name of the window. A row that holds a window the kept job does not, or the reverse, stops the step: the replay did not form the windows the thresholds were frozen on. How far the scores lie from the kept ones is recorded for every row and stops nothing in the unit: `record` writes the largest difference of every decide step into the record of the rehearsal, by arm, and the freeze is refused while one lies beyond the tolerance of the lists. The tolerance is of two kinds, by the arm of a row, and both were set from [the first rehearsal of the Spark](#the-parity-of-the-first-rehearsal). An arm that a replay forms again bit for bit, `o0`, `o1` or `o2`, is held to `tolerances.parity_logit`, 0.001, or to `tolerances.parity_logit_<decider>` where one is set. An arm of the estimate that the receiver executed is held against the spread of the scores of its row: the largest difference of a score is at most `tolerances.parity_share_of_spread`, 0.25, of their standard deviation. A row also says on how many windows a score is not the kept one and how many decisions at the frozen threshold change, which are reported and stop nothing.

**The allocation patterns of F12.** The tool of I-14 replays an entry under allocation patterns and replayed every group under the four seen ones. It now holds the patterns of a group in its constant `PATTERNS_OF`, which a job of I-14 leaves empty, and the stage adapter `context_matrix` names them there: `full`, `inner`, `full_inner` and `full_skip2` for `training` and `validation`, and those with `low_high`, `narrow`, `inner_skip1` and `random` for `held_out`. The evaluator of I-14 refuses a held-out pattern for an entry of an open group with the name of the pattern, and reads `held_out` under the seal alone, here as in its own job. So a rehearsal replays no entry under a held-out pattern, and the six cells of F12 under those patterns are formed in the campaign for the first time, as [the plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-16) says. The decider `context` writes one file of scores for every fit, pattern and group. In it the pattern stands where the other deciders name an arm, with the windows that the pattern makes eligible beside its histories: a period without a grant holds no history and decides nothing. The scores of a validation history under a seen pattern stand beside those of the kept job, by pattern.

**The rows of the second receiver.** The unit `framework-100` reads the estimates of the Aerial Framework with the code that reads those of DeepSig-OCUDU, so that a row of the two receivers differs in the estimate and in nothing else. Five things are decided with it, from the source of both receivers and from the runs of `research`.

1. *Which estimate is which stage.* The Framework's least squares at the pilots, its matched filter, is the stage `o2`, and its filtered estimate is the stage `o3`. The import writes both on the pilot support. The estimate of DeepSig-OCUDU covers every subcarrier and is read at the pilots of its O2 record, and `stage_views.o3_view` now reads an estimate that lies on those pilots already as it is (`viewed_estimate`). On the records of the run of 2026-12-13 that view is the imported estimate itself on 96 of 96 opportunities under each filter. The Framework holds no arm on every subcarrier, so the deployed entry has no row of it.
2. *One code for the windows.* `capture_windows` of I-06 and `scan_capture` of I-06.5 form the windows of both chains on the import of each filter, on the arms `o2` and `o3`, with the stored channel of the same capture for the oracle and the fidelity. The sample sets lie below the cell under `framework/<filter>`, named as those of the PUSCH unit are.
3. *Frozen on the first receiver.* The deciders `cnn`, `linear` and `statistics` decide on them with the artifacts, the templates and the thresholds that the kept jobs hold for DeepSig-OCUDU, each on the arm of the same name. Nothing is fitted or thresholded on an estimate of the Framework: a row says what a chain that was built on one receiver does on the other. A step of these deciders names where its samples lie (`below`), the arms it reads (`arms`) and whose estimates they are (`tags`, written into every file of scores), and its scores stand beside no kept score.
4. *What is replayed.* The captures of the groups that are decided on: validation in a rehearsal, validation and held_out in the campaign. No training entry goes through the Framework, since nothing is fitted there. The rows of DeepSig-OCUDU in F9 are those of `pusch-100`, on the same windows.
5. *What is kept.* The imports, as observation records by hash, with the comparison of each estimate with that of DeepSig-OCUDU and its fidelity for every capture. The grids of the stimulus and the estimates in the Framework's own files are removed once a capture is imported, about 1.4 GB a capture, unless the step says `keep_intermediate`. The step names its filters, and may name a `limit` of opportunities for each capture: the channel filters beyond the default are what [the plan](../dev/DEVELOPMENT_INFOCOM_WS.md#what-gives) lets give where the replay does not fit its day.

## The levels that the rehearsal derives

The rule is in the protocol since 2026-12-13, before a rehearsal started: the 99th percentile by nearest rank, times 1.25, from 100 samples or more. `python scripts/run_workshop.py derive` reads the raw records of the executed timed attempts of this host in one state by the readers of the lists, one for each level and receiver, and `--write` keeps the result in `experiments/infocom_ws/levels_derived.json`, a second `ws-levels/v1` file under the status `derived`. A derived level is reported beside the declared ones and grades and ranks nothing. Too few samples derive no level and say the count that is needed. A rule that was written behind the start of the rehearsal, and an input that names a held-out entry, are refused.

A level is attributed to a cell by the name of the run directory in which its record lies, and each line of `derive` says from how many files it was read. The state is the one the host is in, or the one that `--state` names, so that the levels of both states of the station are derived from their kept records without a change of state. A reader that finds no sample under the attempts of its units is said in a NOTE line. The radio allowance is read from the receiver's own records and the sensing deadline from `submissions.jsonl` of the study sensor that the sharing cells run, as the time from the mark `t_ready` of a window to the decision of its first submission. **Both are pooled over every launch of a unit**, its loaded arms and its warm-up launches among them: a level of the DSP-only control alone is not formed yet, and a pooled level is read as that.

## The freeze

`python scripts/run_workshop.py freeze --by NAME` is made once, on the Spark, on a committed tree. It refuses, each with its reason: a protocol that is no draft; a cell that a rule blocks and that is still planned; a cell that a rule withdraws and that is still planned; a planned cell without a unit, or with a unit that is not built; a unit that no rehearsal executed; an artifact that a registry and the draft hold under two hashes; a rule of a derived level that was written behind the start of a rehearsal; and a rehearsal that executed a timed unit on a host and state for which `levels_derived.json` holds no level.

What it fills:

- the seconds that a repetition of its unit took in the rehearsal, for every planned cell;
- every artifact that the registries of the kept jobs of I-08, I-08.5, I-09 and I-14 hold and the draft does not, by hash;
- the comparisons, each with its scopes and, where its cells report a latency, both deadlines, and their count. Neither deadline is the primary one;
- the hashes of the cell list, of the levels, of the lists and of the files of the runner;
- the hash of `levels_derived.json`, with the hosts, states and receivers whose levels it holds. A session of the campaign starts only where that file is the one the freeze bound: a level that is derived behind the freeze is of no version of the protocol;
- the status, and the seal: the hash of the protocol, with the time, the name and the tag `ws-protocol-1`.

Two slots stay open, each with the step that fills it, and neither is part of the seal: the reduction, which I-17 builds, and the hash of the claim map, whose entries I-17 binds to their runs.

The frozen records are held by both validators in a copy before a byte of the tree changes. Then the command writes them, archives them by hash under `results/infocom_ws/w1/protocol/<seal16>/`, writes `campaign/freeze.json`, and prints the two commands that commit and tag the tree. `--dry-run` validates and writes nothing. The freeze writes `protocol.json` again as a whole, in a uniform layout.

**Made on 2026-12-13**, once, as `bbea9c4d8c3cad00`: [the freeze, as it was made](#accepted-freeze). The seal that a dry run names is not the seal of the freeze that follows it, since a seal holds its time.

## The gate

| Command | What it does |
| --- | --- |
| `make check-i15` | Before the freeze: the unit modules, the plan of the driver, then its cases `records`, `refusals`, `plan` and `state`. The last one lists what stands between the tree and the freeze and grades none of it |
| `make accept-i15` | Behind the freeze: the unit modules and the cases `records`, `refusals`, `rehearsal`, `freeze` and `archive`. It holds the seal, the records of the rehearsals by the hashes of the protocol, the comparisons, the tag and the archive, and that no line of the collection began before the freeze |

Neither launches a unit, a receiver or a GPU client, and neither runs the demonstration suite. The rehearsal and the collection are sessions of the runner, outside every gate.

## The order on the hosts

On the Spark, after the patch is applied and committed:

```bash
make check-i15
python scripts/run_workshop.py plan
python scripts/run_workshop.py preflight
python scripts/run_workshop.py run --entries validation --quick     # minutes: shows that every unit launches
python scripts/run_workshop.py run --entries validation             # the rehearsal of the Spark
python scripts/run_workshop.py record
python scripts/run_workshop.py derive --write
```

On the station, at the commit that the Spark pushed, once in each state of MIG:

```bash
python scripts/run_workshop.py run --entries validation
python scripts/run_workshop.py record
python scripts/run_workshop.py derive --write
```

The station commits and pushes its records of the rehearsal and the derived levels. Then, on the Spark, with every unit built and rehearsed:

```bash
python scripts/run_workshop.py freeze --by "NAME"
```

followed by the two commands it prints, and `make accept-i15`. The collection of I-16 is `python scripts/run_workshop.py run --entries held_out --protocol SEAL` on each host, on the Spark once for each list: [the collection, as it starts](#the-collection-as-it-starts) holds the commands with the seal. The station then records its files with `files`, the directory is copied to the same place on the Spark with the command that `files` prints, and `take --host NAME` verifies the copy and merges the records.

**A quiet host for the collection.** The runner refuses a timed session of the campaign on a host that fails the quiet-host check of `scripts/host_state.py`: a compute client of the GPU, a desktop session or a graphics client, or a governor other than `performance`. In a rehearsal the same finding is a note. `make quiet-plan` says what keeps a host from being quiet and changes nothing. `make quiet` (`quiet_host.py` in the root of the checkout) removes the causes with the least that does it: it asks the browsers and the programs of this user that hold the GPU to end, stops the display manager and ends every graphical login session, a remote desktop among them, and sets the governor. It is asked from a login over SSH, which it never touches, and it is refused from inside the desktop session, whose end would end the shell that asked. It leaves the MPS daemon, the programs of another user and the shell it runs in, and names each. It ends with the verdict of the check, which it does not change. `make unquiet` starts again what it stopped. The check is not relaxed for a desktop that idles: a compositor and a display server hold the GPU beside the receiver and the sensor, which is the sharing that the timed families measure.

A step that fails names its log in the line of its attempt. The log holds the whole output of the tool, with the trace of a fault that the tool does not name.

## The first runs

Both hosts ran the first part on 2026-12-13, at commit `46e2d3d`.

**The Spark.** `make check-i15` passed, 162 unit cases with none skipped and 18 of 18 checks of the driver. The quick run executed 10 of its 11 attempts: every stage of the four accepted tools and every decider ran on real builds, sets and kept jobs for the first time. Its last attempt failed, `spark-staged-20`, by one check of the accepted driver of I-05 and by nothing of the runner: in the cell `time_slicing` at the overlap setting `first-x4` the study sensor submitted 50 of 56 windows beside the receiver, where the driver asks for a share of 0.9, which is 51. The other 29 checks of that run passed. The Spark was no quiet host in that run: a desktop session, with seven programs holding the GPU as graphics clients. Whether that is why six windows were not submitted is not shown, and no cause is written here: the attempt stays in its record, and the unit is run again. A session of the campaign stops at such an attempt and repeats it, as the protocol says.

**The station.** With MIG on, `plan` named the state that `run_m3.py inventory` read, the quick run executed both attempts in 106 s each and the rehearsal in 330 s each, and its record is in the tree. The session of I-13 runs under a home of its own. `derive` gave the radio allowance of both receivers and no sensing deadline.

**What the runs corrected**, each from its log or from the code it names:

| Found | Corrected |
| --- | --- |
| The validation scores of the CNN lay up to 0.0020 and 0.0026 from those of the kept job at the two cells, on 256 joined windows each; the heads, the templates and the sources lay at 0.0. A unit would have stopped at 0.001 behind a replay of hours | A difference of a score is recorded by arm and held at the freeze, against a tolerance that is set from the whole rehearsal. Windows that are not those of the kept job still stop the step |
| `derive` found no sensing deadline: the sharing cells run the study sensor `sense_overlap`, which writes `submissions.jsonl` with its times under `marks`, and the readers named `decisions.jsonl` | The readers name that file, the first submission of a window and the status `ok` |
| `derive` read the attempts of both states of the station under the state the host was in, and said nothing of a reader without a sample | It reads one state, named by `--state` or read from the host, and says which reader found nothing |
| An accepted driver names its run by the directory above its output, which the runner had named `out` for every attempt | Each attempt of a timed unit has a run name of its own, as `i15-r-spark-staged-20-r1a1`: the stage, the unit, the repetition and the attempt |
| The command `research` of `scripts/framework_replay.py` stopped in its frozen chain on 2026-12-12 with `the operating point allows fewer alerts than it has windows`. It kept the five alerts of the point 5 of 144 on a set with another count of target-absent windows, and with `--limit` it read DeepSig-OCUDU on the whole capture and the Framework on the limited part | The rows of a model are formed on the windows that all of its arms hold, at the same share of their target-absent windows, rounded down: 6 of 200, 0 of 16. A fault leaves no part of the rows. The command is run again into a new directory: [the Framework page](FRAMEWORK_PUSCH.md#the-run-on-a-kept-capture) |

**The second runs (2026-12-13), at the first correction.** Three things, each from a log or from the records that the owner sent.

| Found | Corrected |
| --- | --- |
| `research` of `scripts/framework_replay.py` formed 6 pairs and no row: `the arms of the two receivers hold no window in common`. Its samples say why: 400 windows of DeepSig-OCUDU on each stage, 32 of the Framework's least squares, and none of its filtered estimate under any of the three filters. An import holds the filtered estimate on the pilot support already, under the stage O3, and the specification of the frozen model reads the stage O2: the window stream refused 96 of 96 records. The estimate of DeepSig-OCUDU is handed to the model as a view on the O2 record of its opportunity, and that of the Framework was handed over as it was imported. The fault of 2026-12-12 had stopped the command before this arm was reached | The filtered estimate of the Framework is handed over the same way, as a view on its own least-squares record (`receivers.on_matched`). On the records of that run each filter then gives 32 windows, those of the Framework's least squares, and the six arms hold 32 in common. An arm without a window now stops the command with the count and the reason of its stream |
| `spark-staged-20` failed in one of two launches again, and the runner printed the last line of the log, where the driver says where its artifacts lie | A failed attempt says the `FAIL` lines of its driver. It is run again at once, at most twice. And a launch that missed the share of its windows beside the receiver, which is the one failed check that a log of this unit has shown, is kept as an adverse result: [a session](#a-session) |
| On the station `record` was called behind a quick run. It wrote a record in which no unit was executed, and that untracked file stopped the rehearsal, which starts on a committed tree | `record` writes nothing while a unit of the rehearsal of its host and state remains, and says what to run. The record of a part is asked for with `--partial` |

**The third runs (2026-12-13), at the second correction.** `research` formed its 18 rows on the Spark, three seeds of the frozen model on six arms, each on the 32 windows that every arm holds. The station rehearsed with MIG off as it had with MIG on, and both records and the levels of both states are in the tree. `spark-staged-20` executed its quick attempts. Its two failed launches had failed the same check, 49 and 50 of 56 windows beside the receiver in the cell `time_slicing`, and the counts of three launches say what kind of miss it is: between 0 and 7 of 56 from one launch to the next, in the cells under MPS as under time slicing (51, 53 and 54 of 56 there), on a host with a desktop session and browsers on the GPU. It is no fixed loss of a launch, and what a quiet host gives is not known yet. The Spark has run no rehearsal so far, quick runs alone, and the copy between the hosts has run on no host: the commands `files` and `take` read the files of a rehearsal with `--entries validation`, under the draft, and are run on them once before the freeze.

The levels that the station derived with MIG on, pooled as said above, are in `levels_derived.json`: for the gNB of record a 99th percentile of 673.6 us at `demo_20mhz` and 1,205.4 us at `ota_100mhz`, and for the staged harness 213.9 us. They are derived levels and rank nothing.

**The fourth runs (2026-12-13), beside the rehearsal of the Spark.** Two things were shown outside it. (1) `research --limit 384` on the kept capture formed its 18 rows again, and the engine of each channel filter took 197.5, 196.9 and 197.6 s for 384 opportunities, where 96 had taken 90.2 s. Two sizes separate the start from the rate (rule 23): about 54 s for a start of the container and its engine, and about 0.37 s for an opportunity, on a host that was not quiet. `ws_pusch_100` holds 3,456 opportunities of validation in six captures and 1,728 of `held_out` in three, so the three filters of `framework-100` take about 1.4 h of engine time in the rehearsal and about 2 h in the campaign, before the stimulus, the import and the windows. All three filters are kept: nothing of F9 gives. (2) The copy between the hosts was rehearsed: the directory of the station's rehearsal, 121,542 files and 5.91 GB, was copied to the Spark with `rsync` in 50 s, `take --host ai-ran-foundry --entries validation` verified every file against the record of the station by hash, and the merged record holds the four lines of the station.

**The quick run of the six new units (2026-12-13).** `context-20`, `context-100`, `baseline-20`, `baseline-100` and `spark-runtime` executed on their first contact with the host, and `framework-100` ran its stage and its first three deciders and failed at step 5: the CNN under the second channel filter read a file of samples that no quick stage writes, since a quick stage replays the default filter alone. The fault was in the quick size of the unit and in nothing that a rehearsal runs. A quick step now says that the quick stage formed no samples under its filter, and decides nothing there.

**The second rehearsal of the Spark (2026-12-13), and what the SRS unit had kept.** Sixteen of seventeen attempts executed: `baseline-20`, both context units, `framework-100` in 10,244 s and the runtime pair. `baseline-100` failed in 76 s at its export, on the occasion `rz-2e849688c012.0000`, of which the backend `cuda` had produced no estimate. A reading of the part records of the SRS units said how many: none at `demo_20mhz`, none in the kept job of I-07, and at `ota_100mhz` every occasion of two validation parts, 3,072 of 8,192. A first correction had taken the dropped occasion for a single one and filled it from the host estimator, up to one in a hundred of a group: on this record it would have stopped at its own bound. The corrections are those of [the released SRS chain](#the-released-srs-chain): the SRS unit launches such a part again and is run once more, and the baseline unit exports nothing from a record beyond the share. Why the device estimator was not made in those two processes is not established.

### The parity of the first rehearsal

The first rehearsal of the Spark ran its ten units whole on 2026-12-13, in 80 minutes, and `record` refused the freeze on six of eight parity lines. A diagnostic that reads the scores alone gave the pattern, and nothing was changed before it was read.

| Arms | Windows compared | Scores that are not the kept ones | Largest difference | Decisions that change |
| --- | --- | --- | --- | --- |
| `o0`, `o1`, `o2` and the six further sources, every decider, both cells | 203,904 | 0 | 0 | 0 |
| `o3` and `o3-deployed` at `demo_20mhz` | 53,568 | 10,501, 18 to 33 percent of a row | 0.107 of a logit; 0.083 of the spread of its row | 4 |
| `o3` and `o3-deployed` at `ota_100mhz` | 53,568 | 53,454, nearly all | 0.054 of a logit; 0.061 of the spread of its row | 20 |

- **The stages that a replay forms again are exact.** The reference, the grid at ingress and the least squares gave every kept score to the last bit, two days and several commits behind the kept jobs.
- **The estimate that the receiver executed does not repeat from one replay to the next.** The quick run and the rehearsal are two replays of one tree, and on the 64 windows that both hold their scores on `o3` differ on 28 at `demo_20mhz` and on 62 at `ota_100mhz`, by at most 0.0026, with every other arm exact. So the difference is no change since the kept jobs alone. Why the estimate does not repeat is not established: the paths of the receiver and its fallbacks are those of the kept job, and the record of a replay does not hold the hash of the adapter sources, which is a gap of that record.
- **The differences are small against the scores, and the decisions that change sit at the thresholds.** For the CNN the 99th percentile of a difference is under 0.005 of a logit, where the scores of a row spread over 8 to 11. Of the 24 decisions that change, 23 are on target-absent windows, and in every row that was listed a kept score lies on its frozen threshold: a frozen threshold is the score of a validation negative, as I-12 found, and a window that sits on it tips with any difference. Counts of detections are those of the kept jobs but for one window.
- **What follows for a number.** A count on an arm of the executed estimate carries a replay-to-replay difference of a few windows in a row, most of them alerts; a count on `o0`, `o1` or `o2` carries none. The collection is one replay, and a row whose count depends on the reading of a tie is reported by its area under the curve, as the protocol says.
- **The rule.** [Parity with the kept job](#the-deciders) is held by the kind of the arm since this rehearsal. `record` reads the spread of a row from its file of scores where a summary was written before the row held one, so the record of a rehearsal is written again and nothing is decided again.

<a id="accepted-run"></a>

## The accepted run

**Accepted on 2026-12-13 on the Spark, with protocol W frozen as version 1.** `make accept-i15` passed on `spark-ecf8` at commit `f4257ba`, run `i15-spark-ecf8-20261213T175603Z`: 45 PASS, 5 NOTE, no FAIL and no SKIP, 243 unit cases of seven modules with none skipped, 5 of 5 cases and 34 of 34 checks of the driver, hardware gate closed. The gate launched nothing. It read the frozen records, the three records of the rehearsals by the hashes that the protocol holds of them, the tag and the archive, and it held that the collection under `results/infocom_ws/w1` holds no line. Of its five NOTE lines, three hold the demonstration suite as owed on the bytes of `scripts/run_tests.py` and of the files of the DU, two of the guard and one of the gate, and no gate of a step runs that suite. The other two are those of the ties and of the derived levels below.

Every count of this section is of validation entries, under the draft, and nothing of it is graded. No held-out entry was read by a run of this step: the collection of I-16 reads them once, under the seal. A figure of this section is therefore no figure of the paper. It says that the units function at the size of a set, what the frozen artifacts count where their thresholds were frozen, and what a session costs.

<a id="accepted-freeze"></a>

### The freeze, as it was made

| What | As it was frozen |
| --- | --- |
| Seal | `bbea9c4d8c3cad0052913779a8f6fc62aeaae6e29117b28735a5b5784f3d6ec6`, named by its first sixteen digits, `bbea9c4d8c3cad00` |
| Made | 2026-12-13T17:55:11Z on `spark-ecf8`, by Ryan Barker, on the committed tree `4aba42a` |
| Commit and tag | `f4257ba`, three files: `protocol.json`, `cells.jsonl` and `campaign/freeze.json`. Tagged `ws-protocol-1` and pushed |
| Archive | `results/infocom_ws/w1/protocol/bbea9c4d8c3cad00/` on the Spark: `protocol.json` and `cells.jsonl` with the levels, the lists and the record of the freeze, each with the bytes of the tree |
| Cells | 247: 190 planned, 47 blocked with what a run showed and 10 withdrawn by a dated decision. 14 families and 191 pairs by the validator of the study |
| Units | 18, all built: 13 of the dataset list and 5 of the timed list. The 16 that realize a planned cell were each executed on validation entries; `srs-20` and `srs-100` realize none of their own |
| Artifacts | 102 by hash |
| Comparisons | 141, stated 178 times over their scopes and deadlines. The 21 that name a deadline are stated at `d_slot` and at `d_period`, and neither is the primary one |
| Cut | Nothing: the field `cut` is empty, and no day was lost |
| Derived levels | `levels_derived.json` by the hash `6e51096779840b94`, with the levels of six entries of host, state and receiver |
| Rehearsals | Three records by hash: `33e592b4368ee575` of the Spark, `d771da0af72b03ba` of the station with MIG off and `33e8d74a3203b21d` with MIG on |
| Lists and runner | The lists by `5c8e83a63deb36bb`. The runner by `efd278df68188e9b` over four files: `scripts/run_workshop.py` `bcb23066bb415bec`, `scripts/ws_stage.py` `03274c2b89b5a1f6`, `campaign.py` `d4d3208fb5ad7a8e` and `workshop.py` `554a80a3ac4cfd98` |
| Open slots | Two, neither a part of the seal: the reduction, and the hash of the claim map. I-17 fills both |

The comparisons by family, as the record of the freeze counts them. A comparison is stated once for each scope and deadline that it names. F12 states each of its four pairs, the seen and the held-out patterns at each cell, under its four patterns together and under each of them: twenty. The held-out patterns are `low_high`, `narrow`, `inner_skip1` and `random`. A comparison whose cells report a latency of the sensor is stated at both deadlines: the 21 of F5, F7, F8 and F11.

| Claim | Family | Comparisons | Stated |
| --- | --- | --- | --- |
| C1 | F1 receiver stage | 10 | 10 |
| C1 | F2 training domain | 4 | 4 |
| C1 | F3 sensing source | 14 | 14 |
| C1 | F4 sensing chain on SRS | 10 | 10 |
| C1 | F12 receiver context | 4 | 20 |
| C1 | F13 observation time | 36 | 36 |
| C1 | F14 detector on one window | 34 | 34 |
| C2 | F5 sensing runtime | 2 | 4 |
| C2 | F6 observation path | 3 | 3 |
| C2 | F7 GPU sharing on one Spark | 9 | 18 |
| C2 | F8 receiver alone and scheduled gNB | 1 | 2 |
| C2 | F11 placement and isolation | 9 | 18 |
| C3 | F9 receiver and host | 4 | 4 |
| C3 | F10 bandwidth | 1 | 1 |
| | All | 141 | 178 |

Claim C1 holds 112 comparisons stated 128 times, C2 holds 24 stated 45 times and C3 holds 5.

**The order of that hour.** `make check-i15` passed at `4aba42a`, run `i15-check-spark-ecf8-20261213T174825Z`: 243 unit cases with none skipped, 4 of 4 cases and 18 of 18 checks. The gate was then started before the protocol was frozen, runs `i15-spark-ecf8-20261213T174917Z` and `i15-spark-ecf8-20261213T175241Z`, and failed as it is built to: this mode reads a protocol that is frozen, and the tree held a draft. In between, a dry run of the freeze named the seal `044ddc98bb5dc5d8` and wrote nothing, and a first freeze was refused on a tree that held two archives of gate runs ([rule 34](../dev/TESTING.md#the-rules)). The seal of a dry run is not the seal of the freeze, since a seal holds its time. Nothing of this was a fault of the code. The freeze then ran once, and the gate passed 52 seconds behind it.

### The rehearsals

Three records, `experiments/infocom_ws/campaign/rehearsal/<host>-<state>.json`, each whole and each bound by the freeze.

| Host and state | Began (UTC) | Sessions | Commit of its attempts | Lines | Dataset list | Timed list, one repetition |
| --- | --- | --- | --- | --- | --- | --- |
| Station, MIG on | 07:07:18 | 1 | `46e2d3d` | 2 | none | 329.9 s, behind a warm-up of 330.3 s |
| Station, MIG off | 07:36:15 | 1 | `481d4f3` | 2 | none | 515.0 s, behind a warm-up of 512.7 s |
| Spark, full device | 09:31:50 | 3 | `75e100c`, `d8eb7e7`, `c564c46` | 22 | 19,510.3 s | 1,119.4 s |

The station ended its rehearsal with MIG off, which is the state in which its collection starts. The Spark was no quiet host in any of its sessions: a desktop session ran on it, and the preflight of the third session named `gnome-shell` and `Xorg` as graphics clients. A rehearsal says so and goes on, and the levels that it derived are read with that.

The units of the Spark, in the order in which they first ran. The seconds are those of the last executed attempt, which is what the record of a rehearsal reads and what the freeze wrote into every planned cell.

| Unit | List | Session | Seconds | Attempts | Cells |
| --- | --- | --- | --- | --- | --- |
| `pusch-20` | dataset | 1 | 494.6 | 1 | 11 |
| `controls-20` | dataset | 1 | 69.0 | 1 | 24 |
| `pusch-100` | dataset | 1 | 1,851.5 | 1 | 11 |
| `controls-100` | dataset | 1 | 254.4 | 1 | 24 |
| `srs-20` | dataset | 1 | 59.3 | 1 | none of its own |
| `sources-20` | dataset | 1 | 89.2 | 1 | 6 |
| `srs-100` | dataset | 1, then 3 | 267.4, then 41.6 for the two parts that were launched again | 2 | none of its own |
| `sources-100` | dataset | 1 | 164.1 | 1 | 6 |
| `spark-gnb` | timed | 1 | 637.2, behind the warm-up of the session, 643.5 | 2 | 14 |
| `spark-staged-20` | timed | 1 | 299.1 | 1 | 7 |
| `baseline-20` | dataset | 2 | 144.3 | 1 | 10 |
| `baseline-100` | dataset | 2, then 3 | 79.4, behind three failed attempts of 75.7, 2.0 and 2.0 s | 4 | 10 |
| `context-20` | dataset | 2 | 1,510.7 | 1 | 6 |
| `context-100` | dataset | 2 | 4,508.0 | 1 | 6 |
| `framework-100` | dataset | 2 | 10,244.3 | 1 | 42 |
| `spark-runtime` | timed | 2 | 183.2, behind the warm-up of the session, 187.1 | 2 | 4 |

The Spark realizes 181 planned cells and the station 9, six with MIG off and three with MIG on: 190.

- **The first session** ran the ten units that were built then, in 80 minutes, and its record was refused on parity: [the parity of the first rehearsal](#the-parity-of-the-first-rehearsal).
- **The second session** ran the six units that were built behind it and left 16 of the 17 attempts of the host executed. `baseline-100` failed three times at its export, on an occasion of which the device had produced no estimate.
- **The third session**, `run --entries validation --again srs-100`, launched the two parts of `srs-100` again in 41.6 s and executed `baseline-100` in 79.4 s on its fourth attempt: 17 of 17.

### The SRS unit, launched again

What the second session found, and what holds it, is in [the released SRS chain](#the-released-srs-chain). The figures of the record:

| | `srs-20` | `srs-100` |
| --- | --- | --- |
| Occasions replayed, training and validation | 11,520 and 8,192 | 11,520 and 8,192 |
| Estimated by the device and by the host, behind the third session | 19,712 and 19,712, none dropped | 19,712 and 19,712, none dropped |
| Launches set aside | none | two of fifteen: `launches/validation-000.launch-1` and `launches/validation-004.launch-1`, each with 0 of 1,536 occasions estimated on the device and 1,536 on the host |
| Record set aside | none | `replay.json.replaced-1`, which named the two parts as dropped |

- **What was measured.** In the first session two processes of `srs_stage` at `ota_100mhz` estimated nothing on the device: 3,072 of the 8,192 validation occasions of the cell, 37.5 percent. The first call of each was dropped already, at 10:21:43.556Z and at 10:22:59.817Z, and each log holds the reason that the pin gives where its device estimator was not made when the process started. The thirteen other launches of the unit, the launches at `demo_20mhz` and the kept job of I-07 dropped none.
- **What is established.** The estimator of the pin is made in its constructor, which returns without a result where a call of the CUDA runtime fails there and keeps no error. So the failure is one of a process at its start and of no occasion. The fault of this step was its own: the stage of I-07 took the tool status of a dropped launch for a result and wrote a part record once, and the runner runs no executed unit again.
- **What is not established.** Which call of the device failed in those two processes, and why. The kernel log of that minute is readable by an administrator of the host alone and was not read. A launch that is set aside from now on is kept with a snapshot of the host, `host.json`: its memory, the clients of the GPU and the kernel lines that the user may read. The two launches of the first session were set aside behind their time and hold none.
- **A first correction that did not hold.** It took the dropped occasion for a single one and filled its time of arrival from the host estimator, up to one occasion in a hundred of a group. A diagnostic that read the part records gave the count above before a rehearsal was run on that correction, which would have stopped at its own bound. The bound stays, and beyond it nothing is exported.
- **At the frozen size.** The export of `baseline-100` filled the time of arrival of 0 of 8,192 validation occasions from the host estimator. The export of `baseline-20` was written in the second session, before the count was kept, and states none; its SRS unit holds every occasion on both backends.

### Parity with the kept jobs

On validation entries a decider forms again the windows that its artifacts were frozen on and joins its scores with those of the kept job. The arms `o0`, `o1` and `o2` are held to 0.001 of a score, and an arm of the estimate that the receiver executed to a quarter of the spread of its row: [the rule](#the-deciders). Every line of the whole rehearsal holds.

| Unit and decider | Rows | Windows joined | Arms that are the kept scores, bit for bit | Largest difference on an arm of the executed estimate | Of the spread of its row |
| --- | --- | --- | --- | --- | --- |
| `pusch-20`, the CNN | 51 | 117,504 | `o0`, `o1`, `o2` | `o3` 0.1069 of a logit, `o3-deployed` 0.0271 | 0.0118 and 0.0027 |
| `pusch-100`, the CNN | 51 | 117,504 | `o0`, `o1`, `o2` | `o3` 0.0543, `o3-deployed` 0.0263 | 0.0054 and 0.0023 |
| `controls-20`, the heads | 21 | 15,552 | `o1`, `o2` | `o3` 0.0419 | 0.0403 |
| `controls-100`, the heads | 21 | 15,552 | `o1`, `o2` | `o3` 0.0174 | 0.0091 |
| `controls-20`, the statistics | 9 | 20,736 | `o2` | `o3` and `o3-deployed`, in the unit of each statistic | 0.0826 and 0.0712 |
| `controls-100`, the statistics | 9 | 20,736 | `o2` | `o3` and `o3-deployed`, in the unit of each statistic | 0.0610 and 0.0391 |
| `sources-20` and `sources-100`, the heads | 6 each | 1,728 each | `o2` | none: the unit reads no executed estimate | 0 |
| `baseline-20` and `baseline-100`, the heads on SRS | 5 each | 4,864 each | `o2` | none | 0 |
| `context-20`, the seven fits and the reference row | 40 | 92,160 | none: every row reads `o3` | 0.0657, under `full_skip2` | 0.0086 |
| `context-100`, the seven fits and the reference row | 40 | 92,160 | none | 0.0370, under `inner` | 0.0061 |
| `framework-100`, every decider | 0 | 0 | No kept job holds a score on the estimates of the second receiver at the size of a set, so nothing is joined | | |

- The largest share of a spread is 0.083, a third of what the rule admits.
- **Decisions that change.** The records of the context units count them by pattern: one at `demo_20mhz`, under `full_inner`, and three at `ota_100mhz`, one each under `full_inner`, `full_skip2` and `inner`, of 92,160 scores at each cell. The heads on SRS change none. The records of the other deciders hold no such count, and the diagnostic of the first rehearsal counted theirs: 24 of the decisions on the executed estimate, 23 of them on target-absent windows.
- **What follows for a number of the paper.** A count on `o0`, `o1` or `o2`, on a further source or on SRS repeats exactly from one replay to the next. A count on the estimate that the receiver executed carries a difference of a few windows of a row from replay to replay, nearly all of them alerts at a threshold. The collection is one replay, and the reduction states such a row with that.

### The ties

402 frozen thresholds were read against the scores of their rows. In 24 rows the count of decisions depends on the reading of a tie by more than the one window that the lists allow, and those rows are reported by their area under the curve and by no count: the rows of the CNN on the stage `o0`, twelve at each cell. Every other row is reported by its counts, under the reading that the protocol states: a score equal to its threshold is no alert.

### The levels that the rehearsals derived

By the rule that the protocol held before the first rehearsal began, written at 2026-12-13T06:00:00Z: the 99th percentile by nearest rank, times 1.25, from 100 samples or more. `levels_derived.json` was written at 2026-12-13T17:33:03Z and is bound by the freeze. A derived level is reported beside the declared ones, 500 us for the radio allowance and for `d_slot` and 5,000 us for `d_period`, and grades and ranks nothing. Each is pooled over every launch of its unit, the loaded arms and the warm-up among them, and neither host was held to the quiet-host check in a rehearsal.

| Host and state | Receiver | Cell | Level | 99th percentile, us | Derived, us | Samples | Files |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spark, full device | gNB of record | `demo_20mhz` | radio allowance | 698.3 | 872.8 | 69,000 | 22 |
| Spark, full device | gNB of record | `ota_100mhz` | radio allowance | 1,477.7 | 1,847.1 | 77,400 | 26 |
| Spark, full device | gNB of record | `ota_100mhz` | sensing deadline | 965.6 | 1,207.0 | 1,068 | 6 |
| Spark, full device | staged harness | `demo_20mhz` | radio allowance | 299.4 | 374.3 | 15,360 | 40 |
| Spark, full device | staged harness | `demo_20mhz` | sensing deadline | 223.0 | 278.8 | 2,400 | 20 |
| Station, MIG off | gNB of record | `demo_20mhz` | radio allowance | 720.1 | 900.1 | 45,000 | 15 |
| Station, MIG off | gNB of record | `ota_100mhz` | radio allowance | 1,242.8 | 1,553.5 | 45,000 | 15 |
| Station, MIG off | gNB of record | `ota_100mhz` | sensing deadline | 644.6 | 805.7 | 1,217 | 5 |
| Station, MIG off | staged harness | `demo_20mhz` | radio allowance | 634.0 | 792.4 | 7,680 | 20 |
| Station, MIG off | staged harness | `demo_20mhz` | sensing deadline | 435.4 | 544.2 | 1,184 | 10 |
| Station, MIG on | gNB of record | `demo_20mhz` | radio allowance | 673.6 | 842.0 | 27,000 | 9 |
| Station, MIG on | gNB of record | `ota_100mhz` | radio allowance | 1,205.4 | 1,506.8 | 27,000 | 9 |
| Station, MIG on | gNB of record | `ota_100mhz` | sensing deadline | 540.6 | 675.8 | 379 | 3 |
| Station, MIG on | staged harness | `demo_20mhz` | radio allowance | 213.9 | 267.4 | 4,608 | 12 |
| Station, MIG on | staged harness | `demo_20mhz` | sensing deadline | 170.9 | 213.6 | 704 | 6 |

Read beside the declared levels, and as pooled figures: on the gNB of record the 99th percentile of the receiver lies above one slot at both cells on both hosts, where the single launches of [the accepted run of I-11](SPLIT_PROFILES.md#accepted-run) gave 724 us and 1,499 us on the Spark, and on the staged harness it lies below one slot but for the station with MIG off. No cause is read from a pooled level. No row of the paper is taken from this table: the reduction of I-17 states every endpoint at `d_slot`, at `d_period` and at the derived level of its host and cell, from the records of the collection.

### What the frozen artifacts counted on validation entries

Detections of the target-present windows and alerts of the target-absent ones, each at the threshold that the kept job froze. A range runs over the artifacts of a row: the fits of the three seeds on each stage that an arm can read.

**The cuSense-like CNN of I-06**, twelve artifacts on each arm and the three deployed ones, of 1,152 windows of a class.

| Cell | Arm | Detected, least to most (median) | Alerts |
| --- | --- | --- | --- |
| `ota_100mhz` | `o0` | 1,148 to 1,152 (1,152) | reported by the area under the curve: [the ties](#the-ties) |
| `ota_100mhz` | `o1`, `o2` | 496 to 1,152 (1,150) | 11 |
| `ota_100mhz` | `o3` | 1,146 to 1,152 (1,152) | 11 to 12 |
| `ota_100mhz` | `o3-deployed` | 1,151 to 1,152 | 11 to 12 |
| `demo_20mhz` | `o0` | 922 to 1,152 (1,150) | reported by the area under the curve |
| `demo_20mhz` | `o1`, `o2` | 252 to 1,145 (1,109) | 11 |
| `demo_20mhz` | `o3` | 791 to 1,135 (1,101) | 11 to 12 |
| `demo_20mhz` | `o3-deployed` | 1,137 to 1,139 | 11 |

**The three statistics of the frozen templates of I-06.5**, of 1,152 windows of a class.

| Cell | Arm | Detected, least to most (median) | Alerts |
| --- | --- | --- | --- |
| `ota_100mhz` | `o2` | 287 to 1,152 (824) | 11 |
| `ota_100mhz` | `o3` and `o3-deployed` | 319 to 1,152 (1,140) | 11 to 13 |
| `demo_20mhz` | `o2` | 157 to 1,151 (744) | 11 |
| `demo_20mhz` | `o3` and `o3-deployed` | 177 to 1,150 (1,040 and 1,043) | 11 |

**The six further sources of I-09**, one head each, of 144 windows of a class: 67 to 142 detected at `ota_100mhz`, median 128, and 71 to 126 at `demo_20mhz`, median 99, each with 5 alerts, the target of that family.

**The heads of the delay-Doppler branch**, on the PUSCH sets and on SRS, hold windows of different lengths in one unit, so a range over their rows mixes denominators and is not written here. Their scores are the kept ones on every arm that a replay forms again, and their rows are those of the accepted runs of I-06.5, I-08 and I-08.5.

**The allocation patterns of F12**, the four seen ones, ten artifacts on each: the seven fits of I-14 and the three of the reference row of I-06, of 1,152 windows of a class.

| Cell | Pattern | Detected, least to most (median) | Alerts, least to most (median) |
| --- | --- | --- | --- |
| `ota_100mhz` | `full` | 1,135 to 1,152 (1,148) | 0 to 12 (5) |
| `ota_100mhz` | `full_inner` | 1,134 to 1,152 (1,149) | 5 to 97 (11) |
| `ota_100mhz` | `full_skip2` | 1,136 to 1,152 (1,149) | 5 to 67 (12) |
| `ota_100mhz` | `inner` | 1,128 to 1,152 (1,150) | 17 to 1,152 (35) |
| `demo_20mhz` | `full` | 1,039 to 1,139 (1,127) | 3 to 35 (11) |
| `demo_20mhz` | `full_inner` | 1,008 to 1,138 (1,124) | 9 to 45 (12) |
| `demo_20mhz` | `full_skip2` | 1,015 to 1,137 (1,120) | 2 to 37 (14) |
| `demo_20mhz` | `inner` | 963 to 1,152 (1,110) | 0 to 1,152 (18) |

The largest alert counts under `full_inner`, `full_skip2` and `inner` are the counts that [the accepted run of I-14](CAUSAL_ENCODERS.md#accepted-run) holds for its reference row, 97, 67 and 1,152 at `ota_100mhz` and 45, 37 and 1,152 at `demo_20mhz`: the rehearsal formed the rows of I-14 again, by a second replay, with at most one decision of a pattern changed. The held-out patterns are replayed on no validation entry. They are read on held-out entries alone, by the collection.

<a id="second-receiver-rows"></a>

### The rows of the second receiver, formed for the first time

`framework-100` put the six validation captures of `pusch-100`, 3,456 opportunities, through the receiver of the pinned Aerial Framework under each of its three channel filters, in 10,244 s for the unit, and the frozen artifacts of DeepSig-OCUDU decided on its estimates at the thresholds that were frozen on DeepSig-OCUDU. It is the first time that the frozen chain is scored on the estimates of the second receiver at the size of a set: [the fault of 2026-12-12](FRAMEWORK_PUSCH.md#the-run-on-a-kept-capture) had left those rows unformed. Of 1,152 windows of a class:

| Decider | Estimate | Channel filter | Detected, least to most (median) | Alerts, least to most (median) |
| --- | --- | --- | --- | --- |
| The CNN, twelve artifacts | The Framework's least squares, read as `o2` | each of the three | 496 to 1,152 (1,150) | 11 to 12 (11) |
| The CNN | Its filtered estimate, read as `o3` | `free_energy_filter` | 1,146 to 1,152 (1,152) | 2 to 39 (22) |
| The CNN | Its filtered estimate | `identity_filter` | 1,148 to 1,152 (1,152) | 0 to 497 (383) |
| The CNN | Its filtered estimate | `weighted_threshold_filter` | 1,146 to 1,152 (1,152) | 121 to 282 (254) |
| The statistics, three | The Framework's least squares | each of the three | 287 to 1,152 (824) | 11 to 12 (11) |
| The statistics | Its filtered estimate | `free_energy_filter` | 323 to 1,152 (1,152) | 11 to 384 (127) |
| The statistics | Its filtered estimate | `identity_filter` | 332 to 1,150 (683) | 0 to 384 (128) |
| The statistics | Its filtered estimate | `weighted_threshold_filter` | 329 to 1,152 (1,152) | 48 to 1,142 (512) |

Three things the rows show, on validation entries, none of them graded.

1. **On the least squares the two receivers agree.** The detections of the CNN and of the statistics on the Framework's least squares have the least, the most and the median of those on the stage `o2` of DeepSig-OCUDU, 496 to 1,152 with 1,150 and 287 to 1,152 with 824, and the alerts are 11 to 12 where those are 11. The control of I-10 had held the two least squares to its tolerance on common pilot support, 0 of 628,992 elements beyond it, and the frozen chain now counts the same on both.
2. **On the filtered estimate the detections hold and the operating point does not.** The CNN detects 1,146 or more of 1,152 under each filter, as it does on the stage `o3` of DeepSig-OCUDU. At the thresholds that were frozen there it alerts on a median of 22, 383 and 254 of 1,152 target-absent windows under the three filters, where DeepSig-OCUDU gives 11 to 12. A threshold that was frozen on the filtered estimate of one receiver is no operating point on that of another, though both start from one least squares.
3. **The channel filter decides by how much.** `free_energy_filter`, the default of the pin, stays nearest to the frozen operating point. Under `weighted_threshold_filter` every one of the seven heads of the delay-Doppler branch alerts on 142 target-absent windows or more, where no head alerts on more than 12 under the two other filters or on DeepSig-OCUDU. The rows of the heads hold windows of different lengths, so these are counts and no shares.

The rows keep the label `functional`: no latency of the Framework is stated by them. Whether they hold on held-out entries is read by the collection, and what the paper says of the transfer between receivers rests on those rows and on none of these.

### The released SRS chain at its frozen values

The SDK is `aerial-isac-sdk` at `c8c4f2ceaddd`, run unmodified at the values of `cfar.pfa` that the kept jobs of I-08 and I-08.5 froze. Every count below is the count of its kept job: no count differs at either cell.

| | `ota_100mhz` | `demo_20mhz` |
| --- | --- | --- |
| `at_point`, 32 occasions: detected, alerts | 128 of 128, 5 of 128 | 127 of 128, 4 of 128 |
| The shipped detection file at 32 occasions, `cfar.pfa` 1e-12 | 124 of 128, 0 of 128 | 108 of 128, 0 of 128 |
| Control `ta_none` | 128 of 128, 5 of 128 | 127 of 128, 5 of 128 |
| Control `ta_window_median` | 128 of 128, 5 of 128 | 127 of 128, 4 of 128 |
| 16 occasions at the common target | 252 of 256, 9 of 256, at 1.34e-2 | 230 of 256, 10 of 256, at 2.97e-2 |
| 16 occasions at the target of the entry | 252 of 256, 5 of 256, at 1.13e-2 | 228 of 256, 5 of 256, at 2.32e-2 |
| 16 occasions at the target of the entry, at 10, 20 and 30 dB | 80 of 84, 86 of 86, 86 of 86 | 57 of 84, 85 of 86, 86 of 86 |
| 4 and 8 occasions | blocked: the SDK's command decided on no window of the entry | blocked, for the same reason |
| `as_shipped` | blocked: the SDK's command asks for intervals of 128 occasions and found none in the trace | blocked, for the same reason |
| Windows of this project's chain at 4, 8, 16 and 32 occasions, and of F3 at 8 | 2,048, 1,024, 512, 256 and 1,024 | the same |

### The runtime pair on the captures of the research sets

`spark-runtime` fed the six validation captures of each PUSCH unit to the deployed sensor of I-06 alone on the device, through the native core and through the Python reference, each record three times on a ring of eight slots at the pace of the slots, 500 us, with a spinning wait. The figures are those of the repetition of the rehearsal, six captures at a cell; the warm-up launch before it lies in the same ranges. No receiver ran beside the sensor, and the host was not quiet.

| | `demo_20mhz`, native | `demo_20mhz`, reference | `ota_100mhz`, native | `ota_100mhz`, reference |
| --- | --- | --- | --- | --- |
| Windows of a capture | 1,200 or 1,104, every one | 1,197 or 1,101 to 1,102 | 1,200 or 1,104, every one | 1,197 or 1,101 |
| From the last record of a window to the decision, median, us | 128.8 to 131.2 | 620.6 to 666.6 | 243.9 to 249.4 | 1,271.5 to 1,488.4 |
| The same, 99th percentile, us | 134.2 to 328.8 | 997.0 to 1,251.4 | 258.5 to 331.3 | 1,876.3 to 2,278.3 |
| From the first sample to the decision, median, us | 1,483.4 to 1,485.8 | 1,980.9 to 2,027.7 | 1,598.4 to 1,604.0 | 2,637.1 to 2,854.4 |
| The same, 99th percentile, us | 1,488.8 to 1,683.4 | 2,499.2 to 2,656.3 | 1,613.0 to 1,685.9 | 3,276.8 to 3,835.2 |

- **The reference over the native core.** The median from the last record to the decision is 4.8 to 5.1 times that of the native core at `demo_20mhz` and 5.1 to 6.1 times at `ota_100mhz`. From the first sample it is 1.34 to 1.37 times and 1.64 to 1.78 times: the acquisition of a window, 1,354.4 us in every capture at both cells, is the same for both and is most of the time to a decision.
- **The reference formed all but three windows of a capture at `ota_100mhz`**, 1,197 of 1,200 and 1,101 of 1,104, with a median of two and a half to three slots, where it formed all but two or three at `demo_20mhz`. Whether it would take the records in time at that cell was not known before this run. The record holds no problem of either runtime.
- **Beside what the steps accepted.** Sprint 3.6 stated 130 us for the native core on the demonstration, and [the accepted run of I-06](DOMAIN_MATRIX.md#accepted-run) medians of 129.9 us and 234.6 us from the last record to the decision and of 1,484.3 us and 1,589.0 us from the first sample, on one capture at each cell. The pair gives 128.8 to 131.2 us and 243.9 to 249.4 us, and 1,483.4 to 1,485.8 us and 1,598.4 to 1,604.0 us, on six captures at each cell, two days later and on a host that was not quiet: the same at `demo_20mhz`, and 4 to 6 percent more at `ota_100mhz`.

### What the step established, in one list

1. **Every unit functions at the size of a set**, on real builds, sets and kept jobs: 16 units on the Spark and one session of the station in each of its states, with every decider at its frozen thresholds.
2. **A replay repeats exactly up to the pilot least squares, and the estimate that the receiver executed does not.** 203,904 validation scores of the arms `o0`, `o1` and `o2` and of the further sources were the kept ones to the last bit. A score on `o3` differs from replay to replay by at most 0.083 of the spread of its row, and a few decisions at a threshold change with it. Why the executed estimate does not repeat is not established.
3. **A frozen threshold is the score of a validation window**, and 24 rows of the stage `o0` are reported by their area under the curve for it.
4. **A device may fail to make its estimator in one process and make it in the next.** A launch that dropped an estimate is a failed launch, is kept apart with the state of the host, and is made again ([rule 33](../dev/TESTING.md#the-rules)).
5. **The released SRS chain repeats its kept counts exactly** at every frozen value, at both cells.
6. **The frozen chain transfers to the second receiver on the least squares and not on the filtered estimate**, where its detections hold and its alerts leave the operating point, by the channel filter.
7. **The native core and the reference stand as the demonstration stated them** on the captures of the research sets, and the acquisition of a window is most of the time to a decision at both cells.
8. **A launch of a sharing cell that ran to its end and missed the share of its windows is a result**, and is kept as an adverse one: [a session](#a-session).
9. **What a session costs**: 5.4 hours for the dataset list of the Spark and under 19 minutes for one repetition of its timed list, and 5.5 and 8.6 minutes for one repetition on the station with MIG on and off. The second receiver takes 2.8 hours of it, at about 54 s for a start of its container and engine and 0.37 s for an opportunity under each filter.
10. **The copy between the hosts holds**: 121,542 files and 5.91 GB of the station's rehearsal in 50 s, each verified by hash.

### What the step did not show

| Not shown | What first shows it |
| --- | --- |
| A stage of an accepted tool on the group `held_out`. A rehearsal cannot read that group, by rule 1. One unit case reads it under a seal through the evaluator of I-07, and the other tools loop over the same constant | The first units of the collection. A fault that this group alone shows leaves a failed attempt with its log and no graded line |
| The four held-out allocation patterns on entries of a set. The job of I-14 replayed them on the reference pair alone | `context-20` and `context-100` in the collection |
| Three repetitions of a timed unit in one session, and a timed session on a quiet host | The timed sessions of the collection |
| `make quiet` and `make unquiet` on a host. `make quiet-plan` changes nothing | Before the timed session of the Spark, from a login over SSH |
| The commands `files`, `take` and `index` on the collection. `files` and `take` ran on the rehearsal of the station | Behind the sessions of the station, and behind the collection |
| Which call of the device failed in the two SRS launches, and why | The kernel log of that minute, read by an administrator, or a `host.json` of a further launch that is set aside. **Read on 2026-12-14**, on the four launches that the collection set aside: the driver refused the memory of a new GPU context about five seconds before each, so no call of the estimator failed. Who held the memory is not established: [the page of the collection](WS_COLLECTION.md#the-srs-launches-that-made-no-estimator) |
| Why the estimate that the receiver executed does not repeat from one replay to the next | Not planned for this paper. The record of a replay does not hold the hash of the adapter sources |
| What the collection does with a part of an SRS unit that still holds dropped occasions beyond one in a hundred of a group behind its three launches | The baseline unit of that cell fails and says which parts. A unit of the collection is not run again by name, so its repair is a decision of the owner, recorded as one |
| A run of the SDK as shipped that fails on the device. It is read as the SDK's answer and written as a blocked arm, as before | Its log, which is kept beside the arm |

## The collection, as it starts

**Since 2026-12-14 the collection is accepted**: 190 of 190 planned cells under the seal, by one call on each host, with [every figure of it](WS_COLLECTION.md#the-accepted-run). **Since I-16 was built (2026-12-13)** the order on the hosts, the one command that runs every session of a host, `make collect`, the state of a host at the end of a session, the summary and the gate of the collection are on [the page of the collection](WS_COLLECTION.md#the-order-on-the-hosts). This section stays as the freeze left it, with the two commands of that step in the place of the ones it named by hand.

The collection of I-16 is sessions of this runner and no code. It starts from the tree at the tag `ws-protocol-1` or at a later commit that leaves the frozen records as they are. Before a unit starts, a session holds the seal and the cell list against the records of the tree, the lists against the hash that the protocol holds of them, the derived levels against the hash that the freeze bound, and every unit against its inputs. A commit of documents changes none of them. The freeze holds the hashes of the four files of the runner as well. No session compares those, so a change of one of them behind the freeze is a decision of the owner and is recorded as one.

**On the Spark**, on a committed tree with nothing beside it in the checkout ([rule 34](../dev/TESTING.md#the-rules)):

```bash
python scripts/run_workshop.py plan
python scripts/run_workshop.py preflight --entries held_out --list dataset
python scripts/run_workshop.py run --entries held_out --protocol bbea9c4d8c3cad00 --list dataset; python scripts/ws_collection.py end

# from a login over SSH, for the timed list: a quiet host
make quiet-plan
make quiet
python scripts/run_workshop.py preflight --entries held_out --list timed
python scripts/run_workshop.py run --entries held_out --protocol bbea9c4d8c3cad00 --list timed; python scripts/ws_collection.py end
make unquiet
python scripts/ws_collection.py status
```

The two lists are asked for by name. A session of the campaign that holds a timed unit does not start on a host that is no quiet one, and a call without `--list` holds both lists, so on a host with a desktop it would start nothing, the dataset included. The dataset list is not timed and runs beside a desktop.

**On the station**, with MIG off, the state in which its rehearsal ended, and then with MIG on:

```bash
git pull && git fetch --tags
make quiet-plan
python scripts/run_workshop.py plan
python scripts/run_workshop.py run --entries held_out --protocol bbea9c4d8c3cad00; python scripts/ws_collection.py end   # once in each state
python scripts/run_workshop.py files
```

`files` prints the command that copies the directory of the station to the same place on the Spark. There, `python scripts/run_workshop.py take --host ai-ran-foundry` verifies the copy by hash and merges the records, and `python scripts/run_workshop.py index` writes `dataset_index.jsonl`, which is committed with the summary that `python scripts/ws_collection.py summary --write` writes behind it.

**What a session of the collection differs in from the rehearsal.**

| | Rehearsal | Collection |
| --- | --- | --- |
| Groups a unit of the dataset replays | `training` and `validation` | `training`, `validation` and `held_out`, into a job directory of its own under `results/infocom_ws/w1` |
| Entries of a PUSCH set, of a source set and of an SRS set | 504, 126 and 308 | 576, 142 and 372: 72, 16 and 64 held-out entries, read for the first time |
| Allocation patterns of F12 | the four seen ones | the four seen ones on the open groups, and all eight on `held_out` |
| Captures through the second receiver and through the runtime pair | validation | validation and `held_out` |
| Repetitions of a timed unit | one, behind one warm-up | three, behind one warm-up, in the seeded order of the protocol |
| A host that is not quiet | a note | stops a session that holds a timed unit |
| A unit by name once more, `--again` | a further attempt | refused: a unit is collected once. A failed attempt is run again, at once and at most twice, and a later session runs what the record does not hold as executed |
| Lines | graded by nothing | the lines of `held_out` samples are graded |

**What it is taken to cost**, by the seconds of the rehearsal and the counts of the entries, as an estimate that no run has shown: seven to eight hours for the dataset list of the Spark, of which the second receiver takes more than four, since it replays validation and `held_out` and no training entry; a little over an hour for the timed list of the Spark, three repetitions and a warm-up; and about an hour on the station for both states together, without the change of state. The Spark holds the lock of rule G5 for the length of a session, so a showing of the demonstration is planned between two sessions.

**What a held-out row is counted on.** A count of the collection has the denominator of its group, which is smaller than that of validation by the share of the entries: half for the PUSCH sets and for the SRS sets, 72 of 144 and 64 of 128 entries, and four ninths for the source sets, 16 of 36. Where a row of validation holds 1,152 windows of a class, a held-out row of the same kind holds 576. The thresholds are those of validation, and nothing is frozen again on the smaller group: a row is stated with its denominator, and a difference between two rows of a fitted chain stands beside the spread of a fit.

**What a timed unit replays (decided by the owner on 2026-12-13: frozen as it is).** The timed units of the Spark and the sessions of the station launch the accepted drivers of I-05, I-11 and I-13 on their accepted configurations, and those replay what their steps accepted: eight validation pairs of the demonstration set on the staged harness, and the declared grant set on the gNB of record. The planned cells of F6, F7, F8 and F11 name the group `held_out` of a PUSCH set in the frozen cell list, and no timed driver reads it. The lists said so before the freeze, in their third reading, and the protocol was frozen with the cells and with that reading as they stood. A row of those four families is therefore a measurement of execution under the frozen protocol, three repetitions on a quiet host with its state recorded, on the workload that its driver replays, and the paper names that workload where it states the row. It is no statement about entries that a model has not seen, and none of those families fits or thresholds a model. The runtime pair of F5 is the one timed unit that reads the held-out captures, those of the PUSCH units of the run.

**Two things that the card of I-16 asks for and no command of the runner writes.** (1) The state of a host at the end of a session. The preflight records it at the start, with the thermal zones and the temperature of the GPU, into `host_state.json` of the session, and the runner reads it once. The line with `host_state.py` above writes it a second time behind a timed session, into the directory of that session, whose number the first line of the session says: a command that reads the host and changes nothing, and on the station it comes before `files`, so that the copy holds it by hash. (2) `campaign_summary.json`. `status` prints what it would hold, the executed attempts of every unit of each stage and what remains, and the records hold the rest. It is written from `campaign.jsonl` by the reduction of I-17 or by a tool beside the runner that reads and launches nothing, and by no change of a file that the freeze holds. **Both are written by `scripts/ws_collection.py` since I-16 (2026-12-13):** `end` takes the second record of the host, with the CPU set of the profile as the preflight took the first, and `summary --write` writes the summary. [The tool beside the runner](WS_COLLECTION.md#the-tool-beside-the-runner)

**What each part gives the manuscript** is in [the plan](../dev/DEVELOPMENT_INFOCOM_WS.md#w6-manuscript), with the tables and figures of the draft by family and unit.

## What is owed

Nothing: every one of the eighteen units is built, and each ran whole on validation entries on its host before the freeze. The six that were built behind the first rehearsals, `context-20`, `context-100`, `framework-100`, `baseline-20`, `baseline-100` and `spark-runtime`, ran in the second and third sessions of the Spark: [the accepted run](#accepted-run).

**Withdrawn cells.** Ten planned cells are withdrawn from version 1 and are no blocked cells: the families F6, F7, F8 and F11 on the staged harness at `ota_100mhz`, seven on the Spark and three on the station. No step built a driver that launches the paced staged harness at that cell. The driver of I-05 launches the pacing driver of Sprint 4.1, which takes its artifact, its engine, its front end, its head, its split and its episodes from the accepted runs of Sprints 3.4 to 3.6 of the demonstration at `demo_20mhz` and holds its control case to them. A driver of its own at 273 blocks is a build step with its own acceptance, and a timed driver that has run on no host is not built behind a rehearsal that must leave nothing to repair. Those families are reported at `ota_100mhz` on the gNB of record, which `spark-gnb` and the sessions of the station launch at that cell (rule 11). What version 1 does not form is the pair of F8 at `ota_100mhz`, the staged harness against the gNB of record, and the pair of F11 over the two platforms on the staged harness at that cell. A withdrawn cell is a state of its own in `cells.jsonl`: it carries the decision and its day, enters no comparison, and is counted apart from the blocked cells, which a run showed (rule 9). The rule is `withdrawn` in the lists, decided on 2026-12-13 under the owner's word of that day to make the call, and it is the owner's to reverse before the freeze: with the rule removed the ten cells are planned again and stop the freeze until a driver realizes them.

## The released SRS chain

`baseline-20` and `baseline-100` are units of the dataset with two steps, the adapters `baseline` and `linear_srs` of `scripts/ws_stage.py`.

- **What runs as it is.** For each group that is decided on, the stages `export`, `trace` and `shipped` of `scripts/run_srs_baseline.py`: the occasions of the group from the SRS unit of this run, the SDK's own writer, and the SDK's own command as shipped, in the environment `isac-sdk`, which is proven once into `verify.json` of the job.
- **What is frozen and read.** The record `at_point.json` of the kept job of I-08 gives the value of `cfar.pfa` of the arm `at_point` at 32 occasions, and the records `entries/<tag>/at_point.json` of the kept job of I-08.5 the two values of each further interval, at the target the entry resolves and at the common target. Each record is held to the hash it names. The decisions are formed by `both_cases` of I-08 and `decided_at` of I-08.5 on the traces of this run. **Nothing is searched**: the stages `point`, `detect`, `timing`, `chain` and `rows` of those tools are not called, and no negative of a group moves a value. An entry that its kept job holds as blocked, and a target that its search did not meet, stay so.
- **The SDK's configurations beside the arms.** What the kept job of I-08 describes beside its arms runs for each group as well, at the values that job holds: the shipped detection file at the interval of `at_point`, and the two controls of the SDK's timing correction, `ta_none` and `ta_window_median`, each with its added flags. None is an arm of a pair of F4. A control for which the kept job met its rule at no value is written as blocked. Every interval of the sweep states its counts by noise level and clutter state, as the arm at 32 occasions does, so that a row of one condition is read from the record of the unit.
- **An occasion that the device dropped.** The pin's SRS estimator in the mode `enabled` is the forced device path, which returns an empty result where the device produced none. The kept job of I-07 dropped none of 19,712 occasions at either cell. In the first rehearsal of the Spark the unit `srs-100` ended two of its fifteen launches of `srs_stage`, `validation-000` and `validation-004`, with 0 of 1,536 occasions estimated on the device and all 1,536 on the host: 3,072 of the 8,192 validation occasions of the cell, in a unit that the record held as executed, and the export of `baseline-100` refused the first of them. The log of both launches gives the reason that the pin gives where its device estimator was not made when the process started: `the CUDA SRS estimator is not available`. Which call of the device failed there is not established: the constructor of the pin keeps no error. It is the error of a device and no answer of the estimator ([rule 33](../dev/TESTING.md#the-rules)), and three things hold it. (1) The SRS unit allows a part three launches: a launch in which a backend dropped an estimate is moved below `launches/` of the cell with its log and a snapshot of the host, `host.json`, and is made again; a part of which a backend estimated nothing in the last launch stops the unit, and a part record names every launch that was set aside. The job of I-07 itself launches once, as it was accepted. (2) The baseline unit reads what the SRS unit holds before it exports: where more than one occasion in a hundred of a group has no estimate of the device, nothing is exported and the unit says which parts, and in a rehearsal the SRS unit is run once more with `--again`. (3) Below that share the export takes the time of arrival and the measurements of such a record from the pin's host estimator, which estimated the same grid beside the device and lay within the pin's tolerances of it on every occasion of the kept job, 5 ns for the time alignment, and counts and names those occasions in `export.json` and in `baseline.json`. A run of the SDK that the tool of I-08 made and that ended without its results document is set aside and made again at the next start of the unit, as the job of I-08.5 does; the runs as shipped are read as before. The job of I-08 itself refuses a dropped occasion as before, and the windows of this project's chain read the least squares, which the tool forms whatever the estimator returned.
- **This project's chain.** The windows of 4, 8, 16 and 32 occasions and of the F3 window of 8 are formed by `windows` of the evaluator with the specifications of both plans. The step `linear_srs` opens the heads of both kept jobs by hash: a head of I-08 decides at the threshold its fit froze, a head of the sweep at both of its thresholds, as two rows.
- **Beside the kept jobs.** On validation entries the counts of the SDK at every frozen value are laid beside those that the kept job counted, and a difference is written into the record and said in the log. It stops nothing: the freeze holds scores, and the SDK returns decisions. The scores of the heads are held to the kept ones as those of every decider are.
- **What it leaves**, below the job: `<group>/<cell>/` in the layout of a job of I-08 with `baseline.json`, record `ws-baseline-unit/v1`, the decisions of every arm and interval, and the sample sets of this project's chain; and `<cell>/decide/linear_srs/` with the scores.

## The runtime pair of F5

`spark-runtime` is a unit of the timed list with one step for each cell, the adapter `runtime` of `scripts/ws_stage.py`. It is the live case of Sprint 3.6, which stated the two runtimes on the demonstration at `demo_20mhz`, on the records of this run:

- **What is frozen.** The records are those of the stage `o3` that the PUSCH unit of the run left, one archive for each capture. The weights are the deployed artifact of the kept job of I-06 at the cell, held to the hash of the protocol, and the engine is the one that the stage `export` of that job built on this host. The offered schedule is the block `export.live` of `experiments/infocom_ws/matrix/matrix.json`, as the kept job used it: `sense_feed` publishes each record three times on a ring of eight slots at the pace of the slots of the cell.
- **What varies.** The runtime alone: `sense_host` with the TensorRT backend, then `python -m ocudu_cuda_isac.sensing.cusense follow` on the device, each started first and fed when it says that it is warm. No receiver runs beside the sensor.
- **What it reads.** Every capture of a group that is decided on: validation in a rehearsal, validation and `held_out` in the campaign. No training entry is fed. A quick step feeds the first capture.
- **What it leaves**, below the attempt: `<cell>/runtime.json`, record `ws-runtime-pair/v1`, with the three latency definitions of each runtime for each capture as `sense_core.latency` forms them, the report of each producer with its counted drops, and the comparison of the medians and the tails; and beside it the output of each sensor with its decisions. The record states each capture alone, and I-17 pools the decisions of a group.
- **A runtime that does not run.** The record is written with what the runtime said and the step fails, so that the attempt is in the campaign as failed with that line. Whether the Python reference keeps the slot pace at `ota_100mhz` is not known before it runs there: a record that it could not take in time is a counted drop of its producer and no failure, and its windows are gaps.

## Decided with the step, to confirm

1. **The staged harness at `ota_100mhz`.** Settled on 2026-12-13: its ten cells are [withdrawn from version 1](#what-is-owed), and their families are reported at that cell on the gNB of record.
2. **What a timed cell replays.** The timed drivers replay what their steps accepted: eight validation pairs of the demonstration set on the staged harness, and the declared grant set on the gNB of record. The planned cells of F6, F7, F8 and F11 name the group `held_out` of a PUSCH set, which no timed driver reads. The freeze restates what a timed cell replays, or the owner decides otherwise. **Decided by the owner on 2026-12-13: frozen as it is.** The cells and this reading are in the frozen records as they stood, and the paper names the workload that a timed unit replays: [the collection, as it starts](#the-collection-as-it-starts).
3. **The rule of a derived level:** the 99th percentile by nearest rank, a margin of 1.25 and 100 samples at least, the vector of the card and of S4.6.
4. **The reading of a tie:** a score equal to its threshold is no alert, with one window allowed before a row is reported by its area under the curve.
5. **The rule of the spread of a fit:** a difference is claimed where it is larger than the spread in every seed and its interval excludes zero in every seed, with one sign, and a spread of zero supports no claim.
6. **No validation entry is replayed under a held-out allocation pattern.** The card of I-15 names such a replay in the rehearsal, and the reader of I-14 refuses a held-out pattern on an open group. The replay under those patterns was shown on the reference pair by the job of I-14, and the held-out patterns are replayed on held-out entries alone.
7. **The parity tolerance of a decider,** 0.001 in the score, which stops a unit of the rehearsal whose windows are not those of the kept job.
8. **`cut_order` of the protocol** still names I-14 first. It is left as it is for the freeze, which records with `--cut` what gave when a day was lost. The freeze of 2026-12-13 recorded nothing there: no day was lost, and nothing was cut.

**At the freeze (2026-12-13).** The owner froze the protocol with these readings as they stand. The first was settled before it, the second was decided as written above, and the third to the seventh are in the frozen records, the seventh as [the first rehearsal](#the-parity-of-the-first-rehearsal) amended it, by the kind of an arm. A reading that changes from here is a new version of the protocol.

## What a development host could not show

The step was written on a host without an OCUDU build, a GPU, PyTorch, the traced sets or the kept jobs.

**Shown there.** The 112 unit cases of the four modules of the step, and the unit modules of the steps whose records the step changes. The driver in both modes: the quick check on the draft, where its one failing line is that the development host has no profile, and the gate on a copy of the tree that was frozen with stand-in units and rehearsals, 32 of 32 checks, with the tag. The frozen records under the validator of the study. The twin suite on the tree as delivered and on that frozen copy.

**Not shown, and what first shows it.**

| What | First shown by |
| --- | --- |
| Every step of `scripts/ws_stage.py` on real builds, sets and kept jobs, and the names it reads in the kept jobs | **Shown on the Spark on 2026-12-13** at the quick size: [the first runs](#the-first-runs) |
| The parity of a fresh replay with the kept scores at the full size, for every fit and arm | **Shown on the Spark on 2026-12-13** by the rehearsal, whose record holds it by arm: [parity with the kept jobs](#parity-with-the-kept-jobs) |
| The session of the station under a home of its own, and the state of MIG as `nvidia-smi` names it there | **Shown on the station on 2026-12-13** with MIG on |
| The reader of the sensing deadline on `submissions.jsonl`, and a level of the DSP-only control alone | The reader: **shown on both hosts on 2026-12-13**, [the levels that the rehearsals derived](#the-levels-that-the-rehearsals-derived). A level of the control alone is not formed: a derived level is pooled over the launches of its unit |
| The corrected command `research` on a real capture: its two rules are held by unit cases, and the command itself loads PyTorch | **Shown on the Spark on 2026-12-13**, on a kept capture and then at the size of a set by `framework-100`: [the rows of the second receiver](#second-receiver-rows) |
| The stages of the accepted tools with the group `held_out`. A rehearsal cannot read that group. One unit case reads it under a seal through the evaluator of I-07 on the sets of its double, and the other tools loop over the same constant | The first units of the collection |
| Every duration | **Shown on both hosts on 2026-12-13**: [the rehearsals](#the-rehearsals). The durations of the collection are an estimate from them |

The last line but one is a risk that the plan should know: a fault that only the group `held_out` shows would be found behind the freeze. It leaves a failed attempt with its log and no graded line, and the unit is repeated when it is repaired. Such a repair changes a file of the runner, whose hashes the freeze holds, so it is a decision of the owner and is recorded as one.
