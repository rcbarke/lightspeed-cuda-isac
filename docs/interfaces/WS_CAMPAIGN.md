# The campaign of protocol W: the lists, the runner, the rehearsal and the freeze

Implementation index I-15 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-15), selector `ws_protocol`: a lean pass of the freeze of [S9.1](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-1) and of the runner of [S9.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-4). **Built on 2026-12-13 in a first part, corrected the same day behind [the first runs on both hosts](#the-first-runs), and not accepted.** The runner, the record, the lists, the freeze and the gate are built. Twelve of the twenty units of the lists are built, and eight are declared with what each is owed: [what is owed](#what-is-owed). A freeze is refused while a planned cell has no unit that is built and rehearsed, so nothing can be frozen by mistake before the second part.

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
| [experiments/infocom_ws/protocol.json](../../experiments/infocom_ws/protocol.json) | Gains the field `campaign`: the lists, the results root, the rule of a derived level, the reading of a tie, the rule of the spread of a fit and the rule of the collection. Still a draft |
| [experiments/infocom_ws/cells.jsonl](../../experiments/infocom_ws/cells.jsonl) | 44 planned cells are written as blocked with what a run showed, and 10 as withdrawn from version 1 with a dated decision: 247 cells, 190 planned, 47 blocked and 10 withdrawn |
| [src/ocudu_cuda_isac/evaluation/workshop.py](../../src/ocudu_cuda_isac/evaluation/workshop.py) | The validator of I-01, amended for the freeze: two slots may stay open with the step that fills them, neither deadline is the primary one, a process names the frozen protocol once, and `draft_of` gives a unit fixture the draft of a frozen record |
| [tests/integration/ws_campaign.py](../../tests/integration/ws_campaign.py) with its [check](../../configs/integration/ws_campaign_check.json) and [gate](../../configs/integration/ws_campaign.json) configurations, and [the gate file](../../experiments/infocom_ws/gates/i15.json) | The driver of `make check-i15` and of `make accept-i15`. It launches nothing |
| [tests/unit/test_ws_campaign.py](../../tests/unit/test_ws_campaign.py), [test_ws_campaign_runner.py](../../tests/unit/test_ws_campaign_runner.py), [test_ws_freeze.py](../../tests/unit/test_ws_freeze.py) and [ws_campaign_double.py](../../tests/unit/ws_campaign_double.py) | 142 unit cases and their stand-ins: a tree, a host and tools in temporary directories |
| [tests/unit/test_framework_rows.py](../../tests/unit/test_framework_rows.py) | 15 unit cases of what the command `research` of `scripts/framework_replay.py` forms its rows of F9 by: the windows that every arm holds, the share of the operating point, and the filtered estimate of a receiver as a view on its least squares: [the first runs](#the-first-runs) |

One accepted file of a build step is edited: [the evaluator of I-07](../../src/ocudu_cuda_isac/episodes/channel_sources.py) named the open groups in three places of one function and now names them once, as the constant `ROLES` of its module, which is what the other evaluators do. Its unit modules pass unchanged. Three unit fixtures of earlier steps formed a draft from the text of `protocol.json` or asserted that the tree holds a draft, and now form it from the record as an object, so that they hold behind the freeze: one case each of [test_ws_protocol.py](../../tests/unit/test_ws_protocol.py), [test_cell_profiles.py](../../tests/unit/test_cell_profiles.py) and [test_host_chain.py](../../tests/unit/test_host_chain.py). No file of the demonstration, no native file, no gate script and no accepted driver is edited.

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

followed by the two commands it prints, and `make accept-i15`. The collection of I-16 is `python scripts/run_workshop.py run --entries held_out --protocol SEAL` on each host. The station then records its files with `files`, the directory is copied to the same place on the Spark with the command that `files` prints, and `take --host NAME` verifies the copy and merges the records.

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

## What is owed

Nothing: every one of the eighteen units is built. Six of them were built behind the first rehearsals and have run on no host yet, each beyond its unit cases with stand-ins: `context-20`, `context-100`, `framework-100`, `baseline-20`, `baseline-100` and `spark-runtime`. A quick run of each, then the rehearsal, is [the order on the hosts](#the-order-on-the-hosts).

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
2. **What a timed cell replays.** The timed drivers replay what their steps accepted: eight validation pairs of the demonstration set on the staged harness, and the declared grant set on the gNB of record. The planned cells of F6, F7, F8 and F11 name the group `held_out` of a PUSCH set, which no timed driver reads. The freeze restates what a timed cell replays, or the owner decides otherwise.
3. **The rule of a derived level:** the 99th percentile by nearest rank, a margin of 1.25 and 100 samples at least, the vector of the card and of S4.6.
4. **The reading of a tie:** a score equal to its threshold is no alert, with one window allowed before a row is reported by its area under the curve.
5. **The rule of the spread of a fit:** a difference is claimed where it is larger than the spread in every seed and its interval excludes zero in every seed, with one sign, and a spread of zero supports no claim.
6. **No validation entry is replayed under a held-out allocation pattern.** The card of I-15 names such a replay in the rehearsal, and the reader of I-14 refuses a held-out pattern on an open group. The replay under those patterns was shown on the reference pair by the job of I-14, and the held-out patterns are replayed on held-out entries alone.
7. **The parity tolerance of a decider,** 0.001 in the score, which stops a unit of the rehearsal whose windows are not those of the kept job.
8. **`cut_order` of the protocol** still names I-14 first. It is left as it is for the freeze, which records with `--cut` what gave when a day was lost.

## What a development host could not show

The step was written on a host without an OCUDU build, a GPU, PyTorch, the traced sets or the kept jobs.

**Shown there.** The 112 unit cases of the four modules of the step, and the unit modules of the steps whose records the step changes. The driver in both modes: the quick check on the draft, where its one failing line is that the development host has no profile, and the gate on a copy of the tree that was frozen with stand-in units and rehearsals, 32 of 32 checks, with the tag. The frozen records under the validator of the study. The twin suite on the tree as delivered and on that frozen copy.

**Not shown, and what first shows it.**

| What | First shown by |
| --- | --- |
| Every step of `scripts/ws_stage.py` on real builds, sets and kept jobs, and the names it reads in the kept jobs | **Shown on the Spark on 2026-12-13** at the quick size: [the first runs](#the-first-runs) |
| The parity of a fresh replay with the kept scores at the full size, for every fit and arm | The rehearsal of the PUSCH units, whose record holds it by arm |
| The session of the station under a home of its own, and the state of MIG as `nvidia-smi` names it there | **Shown on the station on 2026-12-13** with MIG on |
| The reader of the sensing deadline on `submissions.jsonl`, and a level of the DSP-only control alone | `derive` behind the correction, on the records that both hosts kept |
| The corrected command `research` on a real capture: its two rules are held by unit cases, and the command itself loads PyTorch | Its next run on the Spark, into a new directory |
| The stages of the accepted tools with the group `held_out`. A rehearsal cannot read that group. One unit case reads it under a seal through the evaluator of I-07 on the sets of its double, and the other tools loop over the same constant | The first units of the collection |
| Every duration | The rehearsal |

The last line but one is a risk that the plan should know: a fault that only the group `held_out` shows would be found behind the freeze. It leaves a failed attempt with its log and no graded line, and the unit is repeated when it is repaired. Such a repair changes a file of the runner, whose hashes the freeze holds, so it is a decision of the owner and is recorded as one.
