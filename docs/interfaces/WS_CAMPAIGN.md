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
- [Decided with the step, to confirm](#decided-with-the-step-to-confirm)
- [What a development host could not show](#what-a-development-host-could-not-show)

## What the step builds

| File | What it holds |
| --- | --- |
| [src/ocudu_cuda_isac/evaluation/campaign.py](../../src/ocudu_cuda_isac/evaluation/campaign.py) | Everything that is decided without a process: the lists and their coverage of the cell list, the order of a session, the record `campaign/v1`, the inputs by hash, the derived levels, the ties, the comparisons and the freeze. Standard library only |
| [scripts/run_workshop.py](../../scripts/run_workshop.py) | The runner: `plan`, `block`, `preflight`, `run`, `status`, `record`, `derive`, `freeze`, `files`, `take` and `index` |
| [scripts/ws_stage.py](../../scripts/ws_stage.py) | One step of a unit in a process of its own: a stage of an accepted tool, called as it is with the groups of the run, or the frozen artifacts of a kept job deciding on the windows of the run |
| [experiments/infocom_ws/campaign/lists.json](../../experiments/infocom_ws/campaign/lists.json) | The two lists, `ws-campaign-lists/v1`: twenty units, the checks of the preflight, the kept jobs, the rules of the blocked cells, the readers of the levels and the scopes of the comparisons |
| [experiments/infocom_ws/protocol.json](../../experiments/infocom_ws/protocol.json) | Gains the field `campaign`: the lists, the results root, the rule of a derived level, the reading of a tie, the rule of the spread of a fit and the rule of the collection. Still a draft |
| [experiments/infocom_ws/cells.jsonl](../../experiments/infocom_ws/cells.jsonl) | 44 planned cells are written as blocked with what a run showed: 247 cells, 200 planned and 47 blocked |
| [src/ocudu_cuda_isac/evaluation/workshop.py](../../src/ocudu_cuda_isac/evaluation/workshop.py) | The validator of I-01, amended for the freeze: two slots may stay open with the step that fills them, neither deadline is the primary one, a process names the frozen protocol once, and `draft_of` gives a unit fixture the draft of a frozen record |
| [tests/integration/ws_campaign.py](../../tests/integration/ws_campaign.py) with its [check](../../configs/integration/ws_campaign_check.json) and [gate](../../configs/integration/ws_campaign.json) configurations, and [the gate file](../../experiments/infocom_ws/gates/i15.json) | The driver of `make check-i15` and of `make accept-i15`. It launches nothing |
| [tests/unit/test_ws_campaign.py](../../tests/unit/test_ws_campaign.py), [test_ws_campaign_runner.py](../../tests/unit/test_ws_campaign_runner.py), [test_ws_freeze.py](../../tests/unit/test_ws_freeze.py) and [ws_campaign_double.py](../../tests/unit/ws_campaign_double.py) | 101 unit cases and their stand-ins: a tree, a host and tools in temporary directories |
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
| `baseline-20`, `baseline-100` | Spark | no | [owed](#what-is-owed) | F4 and the SRS cell of F3 |
| `context-20`, `context-100` | Spark | no | [owed](#what-is-owed) | F12 |
| `framework-100` | Spark | no | [owed](#what-is-owed) | F9 and the Framework's rows of F13 and F14 on the Spark |
| `spark-staged-100`, `station-staged-100` | Both | no | [owed](#what-is-owed), behind a decision of the owner | The staged harness at `ota_100mhz` |
| `spark-runtime` | Spark | no | [owed](#what-is-owed) | F5 |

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

Then it runs what the record does not hold as executed: the units of the dataset, one warm-up, and the timed attempts in the order that the seed, the unit and the repetition give, which is the same on two hosts. A session that resumes the timed list warms the host up again first. The runner holds the lock of rule G5 while a unit launches, unless the tool of the unit holds it itself. An attempt that failed is run again at once, at most twice (`--retries`), each a line of its own. A unit that still fails is left, the session goes on to its next unit in a rehearsal and in the campaign alike, and it ends with the status 1 and with the words of the last attempt of every unit that remains. `--stop` ends it at the first attempt that is not executed.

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

On the group `training` nothing is decided. For every artifact, arm and group a decider writes one `ws-scores/v1` file with every score, the labels, the pairs, the threshold and where it was read, and one line of `summary.json` with the ties of the threshold.

**Ties.** A score that equals its threshold is no alert: the reading that the protocol states. The summary counts, for every row, the windows at the threshold and by how many windows the count of decisions would move under the other reading. A row that depends on the reading by more than one window is reported by its area under the curve, as [I-12 decided](../dev/DEVELOPMENT_INFOCOM_WS.md#i-12).

**Parity with the kept job.** On validation entries the windows of a run are those the artifact was frozen on, formed again. A decider joins its scores with those of the kept job by the name of the window. A row that holds a window the kept job does not, or the reverse, stops the step: the replay did not form the windows the thresholds were frozen on. How far the scores lie from the kept ones is recorded for every row and stops nothing in the unit: `record` writes the largest difference of every decide step into the record of the rehearsal, by arm, and the freeze is refused while one lies beyond the tolerance of the lists. That tolerance is `tolerances.parity_logit`, 0.001, or `tolerances.parity_logit_<decider>` where one is set, and it is set once, before the freeze, from what the whole rehearsal showed and with its reason. [The first quick run](#the-first-runs) is why: the heads, the templates and the sources reproduced their kept scores exactly, and the CNN lay up to 0.0026 from them.

## The levels that the rehearsal derives

The rule is in the protocol since 2026-12-13, before a rehearsal started: the 99th percentile by nearest rank, times 1.25, from 100 samples or more. `python scripts/run_workshop.py derive` reads the raw records of the executed timed attempts of this host in one state by the readers of the lists, one for each level and receiver, and `--write` keeps the result in `experiments/infocom_ws/levels_derived.json`, a second `ws-levels/v1` file under the status `derived`. A derived level is reported beside the declared ones and grades and ranks nothing. Too few samples derive no level and say the count that is needed. A rule that was written behind the start of the rehearsal, and an input that names a held-out entry, are refused.

A level is attributed to a cell by the name of the run directory in which its record lies, and each line of `derive` says from how many files it was read. The state is the one the host is in, or the one that `--state` names, so that the levels of both states of the station are derived from their kept records without a change of state. A reader that finds no sample under the attempts of its units is said in a NOTE line. The radio allowance is read from the receiver's own records and the sensing deadline from `submissions.jsonl` of the study sensor that the sharing cells run, as the time from the mark `t_ready` of a window to the decision of its first submission. **Both are pooled over every launch of a unit**, its loaded arms and its warm-up launches among them: a level of the DSP-only control alone is not formed yet, and a pooled level is read as that.

## The freeze

`python scripts/run_workshop.py freeze --by NAME` is made once, on the Spark, on a committed tree. It refuses, each with its reason: a protocol that is no draft; a cell that a rule blocks and that is still planned; a planned cell without a unit, or with a unit that is not built; a unit that no rehearsal executed; an artifact that a registry and the draft hold under two hashes; and a rule of a derived level that was written behind the start of a rehearsal.

What it fills:

- the seconds that a repetition of its unit took in the rehearsal, for every planned cell;
- every artifact that the registries of the kept jobs of I-08, I-08.5, I-09 and I-14 hold and the draft does not, by hash;
- the comparisons, each with its scopes and, where its cells report a latency, both deadlines, and their count. Neither deadline is the primary one;
- the hashes of the cell list, of the levels, of the lists and of the files of the runner;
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

The levels that the station derived with MIG on, pooled as said above, are in `levels_derived.json`: for the gNB of record a 99th percentile of 673.6 us at `demo_20mhz` and 1,205.4 us at `ota_100mhz`, and for the staged harness 213.9 us. They are derived levels and rank nothing.

## What is owed

Eight units are declared and not built. Each stops the freeze until it is built and rehearsed, or until its cells are blocked with what a run showed.

| Unit | Why it is no call of an accepted tool | What it is owed |
| --- | --- | --- |
| `baseline-20`, `baseline-100` | The tools of I-08 and I-08.5 read one group, which their study fixes to `validation`, and search the operating point of the SDK on it | The export of the occasions of every group, the SDK's command at the frozen record of each interval with no search, and the frozen heads of the sweep |
| `context-20`, `context-100` | The stage `replay` of `scripts/context_matrix.py` loops over the seen patterns alone, and a held-out pattern is refused on an open group | The replay of every group under the patterns it may be replayed under, and the seven frozen fits of each cell with the three of the reference row |
| `framework-100` | The command `research` of `scripts/framework_replay.py` stopped in its part of the frozen chain at a fault of its own code, on 2026-12-12 | Its log, before a correction is written, and the deciders of this step on the records it imports |
| `spark-runtime` | The stage `export` of I-06 measures the native core alone, on validation archives | The timed sensor alone through both runtimes at both cells |
| `spark-staged-100`, `station-staged-100` | No step has launched the paced staged harness at 273 blocks | A decision of the owner first: see below |

## Decided with the step, to confirm

1. **The staged harness at `ota_100mhz`.** The cell list plans the families of execution on the staged harness at both cells. No step launched it at `ota_100mhz` under pacing, and rule 11 reports those families on the gNB of record, which `spark-gnb` launches at both cells. Either the two units are built, or their cells are blocked with that reason.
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
