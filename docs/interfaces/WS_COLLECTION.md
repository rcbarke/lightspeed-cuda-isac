# The collection of protocol W: its sessions, its gate and its summary

Implementation index I-16 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-16), selector `study_campaign`: the Integrate step of [S9.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-4) for protocol W. **Accepted on the Spark on 2026-12-14**, run of record `i16-spark-ecf8-20261214T144923Z` at commit `fc2478f`: [the accepted run](#the-accepted-run) holds every figure of the collection, 190 of 190 planned cells, 631,516 record files and 90.17 GB, with [what was read of the SRS launches that made no estimator](#the-srs-launches-that-made-no-estimator). The step was built on 2026-12-13. The collection is sessions of the runner that I-15 froze, under the seal `bbea9c4d8c3cad00`, and this step starts none of them from a gate. It adds what the card of I-16 asks for and no command of the runner writes: the state of a host at the end of a session, `campaign_summary.json`, and a gate that reads what the sessions left. And since the same day it adds one command that runs every session of a host and is left to run, `make collect`: [one command for a host](#one-command-for-a-host). No file that the freeze holds by hash is changed, and the page of the runner stays [the page of I-15](WS_CAMPAIGN.md).

## Contents

- [What the step builds](#what-the-step-builds)
- [The order on the hosts](#the-order-on-the-hosts)
- [One command for a host](#one-command-for-a-host)
- [The sessions by hand](#the-sessions-by-hand)
- [The tool beside the runner](#the-tool-beside-the-runner)
- [The summary](#the-summary)
- [The gate](#the-gate)
- [The first quick check](#the-first-quick-check)
- [The accepted run](#the-accepted-run)
- [The SRS launches that made no estimator](#the-srs-launches-that-made-no-estimator)
- [The index in the tree and the limit of the remote](#the-index-in-the-tree-and-the-limit-of-the-remote)
- [When a unit fails](#when-a-unit-fails)
- [What the reduction of I-17 reads](#what-the-reduction-of-i-17-reads)
- [What a development host could not show](#what-a-development-host-could-not-show)

## What the step builds

Python, configuration and documents. No native file, no change of an accepted tool, and nothing that a deployment of the demonstration runs.

| File | What it is |
|---|---|
| `src/ocudu_cuda_isac/evaluation/collection.py` | What is decided without a process or a clock: the completeness of the cell list against the record, the coverage of a family, what a session recorded of its host at its start and at its end, what a record of a stage and a decide step say of a unit, the index against the units, the files of the runner against the freeze, and the summary. Standard library only |
| `scripts/ws_collection.py` | The tool beside the runner, with three commands: `status`, `end` and `summary`. It launches no unit, no receiver and no GPU client, and takes no lock |
| `scripts/ws_collect.py`, with the targets `collect-plan`, `collect`, `collect-status` and `collect-close` of the Makefile | The one command that collects a host: it starts the sessions of the runner one behind the other until the record owes nothing. It changes no file of the runner and calls it as this page writes its commands |
| `quiet_host.py` | One option more, `--batch`: sudo is asked without a prompt, for a call that nobody watches |
| `tests/integration/study_campaign.py` | The driver of the gate, in two modes. It launches nothing |
| `configs/integration/study_campaign.json`, `configs/integration/study_campaign_check.json` | The configurations of the gate and of the quick check. They differ in their mode alone |
| `experiments/infocom_ws/gates/i16.json` | The gate file of the lean gate: `make check-i16` and `make accept-i16` are the pattern rules of the Makefile, as for every step |
| `tests/unit/test_ws_collection.py`, `tests/unit/test_study_campaign_driver.py`, `tests/unit/test_ws_collect.py`, with `tests/unit/ws_collection_double.py`, and the amended `tests/unit/test_quiet_host.py` | The unit modules of the step, 108 cases, and the double they run on |

Four records are added. `campaign_summary.json`, record `ws-campaign-summary/v1`, is written by `summary --write` under `results/infocom_ws/w1` and, once the collection is complete, into `experiments/infocom_ws`, where it is committed beside `dataset_index.jsonl`. `campaign/decisions.json`, record `ws-campaign-decisions/v1`, is written by hand and only where a file of the runner has to be repaired behind the freeze: [when a unit fails](#when-a-unit-fails). `quiet_relaxed.json`, record `ws-quiet-relaxed/v1`, lies beside a timed session that ran on a host which could not be made quiet, and `host_changes/<n>-<state>.json`, record `ws-host-change/v1`, holds a change of the state of MIG that the collection made on the station: [one command for a host](#one-command-for-a-host).

## The order on the hosts

Everything below is run by the owner, from the top level of the checkout. A patch is kept beside the checkout and not in it: a session of the collection starts on a committed tree with nothing beside it in the checkout ([rule 34](../dev/TESTING.md#the-rules)).

**1. On the Spark.** The quick check reads the tree and the host, and runs every reader of the step on the rehearsal that the host holds since I-15. It launches nothing. Then the commit.

```bash
git apply --check ../sprint-i16-fix.patch && git apply ../sprint-i16-fix.patch      # on the tree that holds sprint-i16.patch
make check-i16
git add -A && git commit -m "Workshop step I-16: the collection, its gate, its summary and one command that collects a host"
git push
```

**2. On the station.** The same check, at the commit that the Spark pushed.

```bash
git pull && git fetch --tags
make check-i16
```

**3. On each host, one command that is left to run.** From a login over SSH, in a terminal multiplexer. `collect-plan` says what the call would do on this host and changes nothing: the sessions in their order, what keeps the host from being quiet, and what `quiet_host.py` would close. `collect` then runs every session of the host. The two hosts run at the same time.

```bash
tmux new -s collect
make collect-plan
make collect
```

On the Spark that is about an hour to the timed list, a little over an hour of it, and then the rest of the dataset list, seven to eight hours in all by the seconds of the rehearsal, which no run has shown. On the station it is about an hour for both states. `make collect-status`, from a second login, says where a call stands.

**4. On the Spark, behind both hosts.** One command copies the directory of the station, verifies it by hash and merges its record, indexes the dataset and writes the summary. Then the commit of the two records, and the gate.

```bash
make collect-close COLLECT="--from USER@STATION:/path/of/its/checkout"
git add experiments/infocom_ws/dataset_index.jsonl experiments/infocom_ws/campaign_summary.json
git commit -m "Workshop step I-16: the index of the dataset and the summary of the campaign"
make accept-i16
```

Without `--from` the directory was copied by hand, with the command that the call of the station printed at its end.

<a id="one-command-for-a-host"></a>

## One command for a host

`python scripts/ws_collect.py run`, or `make collect`, with its options in `COLLECT`. Asked for by the owner on 2026-12-13, when the first quick check had run: the sessions of a night are not started by hand, and a host that is shared with other work must not hold up the dataset. The sessions are those of the frozen runner, started by the commands of [the next section](#the-sessions-by-hand) and changed in nothing. The tool is what a person did between them.

**Before the first unit, everything that can stop a session is asked**, while the person who started the call is still there. A committed tree; the seal, the lists and the derived levels against the freeze; the four files of the runner by hash, which no session compares; every input of every unit of this host, in every state; then the preflight of the runner for each list, with a lock that is held waited for up to fifteen minutes; sudo; and the quiet host. A call that cannot run ends here with status 2 and has started nothing.

**The record of the runner is the checkpoint.** It holds one line per attempt, an executed attempt is never run again, and a unit that was interrupted resumes in its job directory. So the same command goes on where the record stands, behind a dropped login, a reboot or an interrupt, and a second call of a host that owes nothing starts nothing. A terminal that goes away ends no call: the hangup is ignored, and what cannot be printed is in the log.

**What heals by itself.** The runner runs a failed attempt again at once, at most twice. Behind every session the tool asks the record what is still owed and starts the next session for it, a unit that was refused for what an earlier one had not left among them: at most four rounds for a state, with a minute between two, and no more where two rounds in a row execute nothing. A session that outruns the times that the lists allow its units is interrupted as a person would interrupt it, and is one failed round. A fault of the tool itself between two sessions is written with its trace, and the call goes on. At its end a call says every unit that is still owed with the reason of its last attempt, and ends with status 1.

**The order: the timed list early.** On the Spark a call runs the two units of the dataset that a timed unit reads, `pusch-20` and `pusch-100`, then the timed list, then the dataset list, which runs what the record does not hold. The timed list is the one part that asks something of the host, and it is an hour where the dataset is a night: it runs while the call may still be watched, and the desktop is put back behind it and not in the morning. No order inside a list changes by it: the timed attempts are ordered by the seed, the unit and the repetition alone, and their warm-up is the same attempt. `--order listed` is the order of the card, the dataset list and then the timed one.

**The quiet host, and a host that cannot be made quiet (the owner, 2026-12-13).** Rule 6 asks a quiet host of a timed session, and the runner starts none of the campaign on another. The Spark is a development host that is shared: in every session of its rehearsal a program of another project held the GPU, and a desktop ran. The call therefore has three modes.

| `--quiet` | What the call does before a timed list | On a host that still is not quiet |
|---|---|---|
| `relax`, the default | `quiet_host.py quiet --batch`, at the start of the call and again before the timed list: the browsers and the programs of this user that hold the GPU are asked to end, the display manager and the graphical sessions are stopped, the governor is set. The effort is repeated for two minutes | The timed list runs on the host as it is. A record `quiet_relaxed.json` beside the session names who decided, what kept the host from being quiet and what was tried |
| `strict` | The same effort | The call ends in its first minute, with status 3 and before a unit. Where the host loses its quiet later, the timed list is not started and the rest is collected |
| `leave` | Nothing: no program is closed and no desktop is stopped | The timed list runs on the host as it is, with the same record |

A session that ran so is no session on a quiet host, and nothing says that it was one. The record of the host state at its start and at its end is that of the host, with every client of the GPU by name. The runner is not changed: it asks its site whether the host is quiet, and the site of such a session answers what the owner decided and writes the record of it. `status`, the summary and the gate name each such session with its causes, and the reduction of I-17 states its rows with them. `make collect-plan` shows before a call what `quiet_host.py` would close: a program of this user that holds the GPU is asked to end, one of another project among them, and `--quiet leave` is the mode that touches nothing.

**sudo is asked for once.** Stopping a desktop, setting a governor and changing the state of MIG need it. Where it is not to be had without a prompt and a terminal is there, the call asks for the password at its start, and keeps what it was given for its length. Behind that no command prompts: each is run with `sudo -n`, and one that is refused is said and left. `--no-sudo` uses it for nothing.

**The two states of the station.** A call runs the timed unit of the state that it finds, changes the state of MIG by the commands of the declared layout in `experiments/infocom_ws/station/station.json`, runs the unit of the other state, and puts back the state that it found. Each change is a host change under rule G7 and is recorded in `host_changes/<n>-<state>.json` of the host, with every command and what it answered, the state that was reached and, for MIG on, whether the tool of I-13 binds the declared layout. A state that is not reached runs no unit, and a change to MIG on that does not take is taken back by the commands that remove it, so that no mode is left pending behind a call that nobody watches. Then `files` records the directory of the host by hash, as the last thing that is written below it, and the call prints the command that copies it. `--no-switch` collects the state that the host is in and changes none, and `--keep-state` leaves the state of the last session. Until this step the state was changed by the administrator by hand, and [the page of the station](../integration/STATION.md) says so: the commands are the same, and here the owner asks for them with the call.

**Where a call writes.** Sessions, attempts and jobs go where the runner puts them, below `results/infocom_ws/w1/hosts/<host>`. The log of a call and its events go beside that, to `results/infocom_ws/w1/collect/<host>`, outside the directory that a station records by hash. Nothing is written into the tree. One call collects a host at a time: a second one that is started while the first runs says so and ends.

| Status of `run` | What it says |
|---|---|
| 0 | Every attempt of this host is executed. On the station its files are recorded |
| 1 | Attempts are still owed, each named with its reason. The same command goes on |
| 2 | Nothing was started: the tree, the frozen records, an input or the preflight |
| 3 | Nothing was started: `--quiet strict` on a host that cannot be made quiet |
| 130 | Stopped by hand. The same command goes on, and `make unquiet` puts a desktop back |

<a id="the-sessions-by-hand"></a>

## The sessions by hand

What `make collect` starts, for a session that is run alone. Each command is that of the runner, and `end` behind it writes the state of the host at the end of the session.

```bash
# the Spark: the dataset list, which is not timed and runs beside a desktop
python scripts/run_workshop.py run --entries held_out --protocol bbea9c4d8c3cad00 --list dataset; python scripts/ws_collection.py end

# the Spark: the timed list, from a login over SSH on a quiet host
make quiet
python scripts/run_workshop.py run --entries held_out --protocol bbea9c4d8c3cad00 --list timed; python scripts/ws_collection.py end
make unquiet

# the station: once in each state of MIG, then its files
python scripts/run_workshop.py run --entries held_out --protocol bbea9c4d8c3cad00; python scripts/ws_collection.py end
python scripts/run_workshop.py files

# the Spark, behind every host
python scripts/run_workshop.py take --host ai-ran-foundry
python scripts/run_workshop.py index
python scripts/ws_collection.py summary --write
```

`index` and `summary --write` come behind the last session of the Spark and not between two of them: each writes a file into the tree, and a session does not start beside an untracked file. A summary of a part is therefore kept under `results/infocom_ws/w1` alone, and `status` is the command between two sessions. Where a session was killed before it wrote its record, the state at its end is written by number, `python scripts/ws_collection.py end --session N`.

## The tool beside the runner

| Command | What it reads | What it writes |
|---|---|---|
| `python scripts/ws_collection.py status` | The record of the collection on every host whose directory lies here, the sessions and what each unit left | Nothing. It prints the repetitions of every unit, the cells by family, each session with the state of its host at its start and at its end, and the command of the next session of this host, with the seal |
| `python scripts/ws_collection.py end [--session N]` | The host: `scripts/host_state.py record` with the CPU set of the profile, the command of the preflight a second time, and then `check` | `sessions/<n>/host_state_end.json` beside the `host_state.json` of the runner, once and never over another, with the two logs of its commands. It changes nothing of the host |
| `python scripts/ws_collection.py summary [--write]` | The same as `status`, with the index of the dataset | Without `--write`, nothing. With it, `results/infocom_ws/w1/campaign_summary.json` and, where every planned cell is complete, `experiments/infocom_ws/campaign_summary.json` |

`--entries validation` reads the rehearsal of a host in place of the collection and writes nothing. It is what the quick check uses: the readers of the step were written from the source of the tools whose records they read, and the rehearsal is the first place where a host shows them such a record (rule 46).

**The state at the end of a session.** The runner records the state of a host once, in its preflight, and a session that holds a timed unit does not start on a host that is no quiet one. The card asks for the temperature at the start and at the end. `end` takes the second record, with the thermal zones and the temperature of the GPU, and the summary states both with the seconds between the end of the session and the record. A record that was taken more than ten minutes behind its session is no reading at its end any more: it is accepted and said in a `NOTE` line with its delay. A timed session without one fails the gate until it is written, which loses nothing but the reading.

## The summary

`campaign_summary.json` holds a content with its hash, the commit and the host it was written on. The content is formed from `campaign.jsonl` of every host, from the session records, from the records that the stages and the decide steps of the units left, and from the index:

| Part | What it states |
|---|---|
| `protocol`, `record` | The seal, the tag and the time of the freeze; the lines of every host with its states; how many lines name another protocol, began before the freeze or are samples without a grade; whether the merged record holds the lines of every host as they are |
| `cells`, `families`, `by_cell` | For every one of the 247 cells its unit, its repetitions and whether it is complete, or the reason of its blocked or withdrawn status; the coverage of every family, complete of planned; the cells that are complete with an adverse result |
| `units` | For every unit its attempts by outcome, its executed repetitions with their directories, seconds and commits, the checks kept as adverse, the reason of its last attempt that was not executed, and what its steps left |
| `units.<unit>.records` | What the record of each stage says: entries, captures and windows by group, decodes, the occasions of each backend with those that were dropped, and the launches of the SRS replay that were set aside (rule 33) |
| `units.<unit>.decided` | For every decide step its rows by group and arm: the windows of each class, the windows without a score, the ties of the threshold, whether a row is reported by its count or by its area under the curve, the allocation patterns of F12, and the parity of the validation scores with the kept job |
| `sessions` | Each session with its list, its attempts, its commit and the state of its host at its start and at its end |
| `dataset` | The index: its hash, its lines and bytes by unit and by kind of record, and whether the copy in the tree has its bytes |
| `ties`, `units_that_remain`, `complete` | The rows that rest on the reading of a tie, by group; the units that still owe a repetition; and whether every planned cell has its declared repetitions |

**It states no count of decisions on a held-out entry.** The detections and the alerts of a row are in its file of scores, and the reduction of I-17 is the first to form them, as the comparisons that the freeze declared. The summary states what was collected: denominators, ties and parity. A unit case holds that no key of a count is in the record at any depth.

## The gate

`make check-i16` and `make accept-i16` run `static`, the two unit modules, the plan documents and the driver. Neither launches a unit or runs a suite.

**`make check-i16`, the quick check: is this host ready for its sessions?** Five cases, fourteen checks. It accepts nothing and can be run at any time, between two sessions as well.

| Case | What it holds |
|---|---|
| `records` | The validator of the study on the frozen records; 247 cells with 190 planned, 47 blocked and 10 withdrawn in 18 units; the seal against the cell list, the lists and the record of the freeze; the derived levels by the hash that the freeze bound; and the four files of the runner by the hashes of the freeze, which no session compares |
| `tree` | The tag `ws-protocol-1` names a commit whose protocol carries the seal, and this commit is the tag or lies behind it. A changed or untracked file is said in a `NOTE` |
| `inputs` | The units of this host; every set, kept job and file of each by the hash of the protocol, by the function that the preflight of a session calls; the engines of the host; and the free space. The counts of the groups in the manifest of each set are said, with the held-out entries beside what the plan states |
| `readers` | Every reader of the summary on the units that this host executed in its rehearsal: records of stages, decide steps and time marks. A record that a reader cannot read fails the check and stops no session. A unit that another host executed is said in a `NOTE` and graded on that host, and so is how the parity that the readers form stands beside the entries that the freeze bound in the tree. `rehearsal_inventory.json` in the run directory holds what was read |
| `plan` | The order of a session here, the lines of the collection so far, whether the host is quiet now, and the command of each session that this host still owes |

**`make accept-i16`, on the Spark, behind the commit of the index and the summary.** Six cases, twenty-four checks.

| Case | What it holds |
|---|---|
| `records`, `tree` | As above |
| `campaign` | The merged record holds the lines of both hosts as they are; every line is under the seal, began behind the freeze and is graded; every planned cell has its declared repetitions and every other cell its reason; the coverage of every family; the directory of every executed repetition holds the record of its attempt; every attempt ran on a committed tree whose files of the runner are those of the freeze; and every input has the hash that its line recorded. Adverse results and failed attempts are said in `NOTE` lines and fail nothing |
| `sessions` | Every session that executed a timed sample ran on a quiet host, or on the host as it was with the record of the decision beside it, with the state of the host and its temperatures at its start and at its end; the directory of the station verifies against its record of hashes; and the readers of the levels find the time marks of every timed repetition. A session of the second kind and every change of the state of MIG are said in `NOTE` lines |
| `dataset` | The index in the tree has the bytes of the one on the host; it holds files of every executed unit of the dataset and of the group `held_out`; every file of it is on the host with its size, and a seeded sample of 256 files or 8 GB is hashed again (the option `--hash-all` of the driver hashes every one); and what the units left: every group of the run, every decide step under the seal, the validation scores within the tolerances of the lists, and every allocation pattern of F12 |
| `summary` | The summary in the tree is what the gate forms again from the records, has the bytes of the one on the host, and says that the collection is complete |

A difference of a validation score from its kept job beyond the tolerance fails the gate, as the card asks: it is resolved before a held-out record is reduced. The step tool stops a unit whose validation windows are not those of its kept job, and a score that differs it records and does not judge. The gate judges it, by the function that held the rehearsals at the freeze: an arm that a replay forms again to 0.001 of a score, and an arm of the estimate that the receiver executed to a quarter of the spread of its row, where the rehearsals lay at 0.083 at most.

<a id="the-first-quick-check"></a>

## The first quick check

`make check-i16` on the Spark on 2026-12-13, run `i16-check-spark-ecf8-20261213T193942Z`, on the applied patch at commit `c754766`: 73 unit cases with none skipped, and 4 of 5 cases and 13 of 14 checks of the driver. It did what it is built for: the one check that failed was of a reader of this step, on records of the host, before a session depended on it.

**What held on the host at its first contact with it.** The frozen records and the four files of the runner by hash; the tag; every input of the sixteen units of the Spark, six sets with every entry of each, six kept jobs and 21 files; both engines; 2,439 GB free against 101 GB that the dataset units are taken to write; the held-out entries of every set as the plan states them, 72, 72, 16, 16, 64 and 64; and every reader of a stage record: the 17 records of a stage that the rehearsals of both hosts left, all 21 decide steps as records, and the time marks of every timed attempt.

**What failed, and why.** The case `readers` named six decide steps of the rehearsal: the CNN of `pusch-20` and `pusch-100`, and the heads and the statistics of `controls-20` and `controls-100`, each with an arm of the estimate that the receiver executed lying off its kept scores and "no spread of their rows to read that against". Those six are the decide steps of the first session of the rehearsal, at commit `75e100c`. A parity row holds the spread of its scores since the rule of the executed estimate was written, between the first and the second session, and the summaries of the first session hold none: `rehearsal_inventory.json` of the run shows `rows_with_a_spread` 0 for them and 5 to 40 for the units of the later sessions. The command `record` of the runner reads the spread of such a row from its file of scores, by its function `spreads_of`, and the freeze bound the entries that it formed: the record of the rehearsal in the tree holds all 51, 21 and 9 rows of those steps with a spread, and the largest share of one is 0.083 of the 0.25 that the lists allow. The reader of this step formed the entry from the summary alone. It was a fault of the reader, on a record of an older writer, and of nothing on the host or in the rehearsal.

**The correction.** The tool reads a summary whose rows hold no spread with its files of scores, by the function of the runner, so that a decide step is read here as the freeze read it. A row whose file of scores is not there is said as that, by its file. The quick check now sets the parity that it forms beside the entries of the record in the tree and says in a `NOTE` whether they are the same, entry for entry. A unit case holds the fault: a summary without a spread and with an executed arm that does not repeat fails as the host showed it where the files of scores are not read, and passes where they are.

**It could not have reached the collection.** Every decide step of the collection is written by the frozen step tool, whose rows hold their spread. The fault was of records that only a host held, from a tool of an earlier commit: the double of this step is written by the tool of the tree, and so it shared the assumption of the reader ([rule 52](../dev/TESTING.md#the-rules)).

<a id="the-accepted-run"></a>

## The accepted run

`make accept-i16` passed on `spark-ecf8` on 2026-12-14 at 14:00 UTC, run `i16-spark-ecf8-20261214T140004Z`: 35 PASS, 12 NOTE and no FAIL in the summary of the gate, 119 unit cases of five modules with none skipped, 6 of 6 cases and 24 of 24 checks of the driver, hardware gate closed. It launched nothing and ran neither suite. The collection of protocol W version 1 is complete under the seal `bbea9c4d8c3cad00`: 190 of 190 planned cells hold their declared repetitions, 47 cells are blocked with what a run showed and 10 are withdrawn by a dated decision. The held-out entries were read once. **Nothing below is a count of a decision on a held-out entry**: the summary holds none, and the reduction of I-17 is the first to form one.

**The commit of the acceptance, and the commit on the remote.** The gate ran at commit `4b0811e`, which held the index of the dataset as a plain file of 323.85 MB. The remote refuses a file over 100 MB, so that commit was made again as `15f1694`, with the index stored through Git LFS: [the index in the tree](#the-index-in-the-tree-and-the-limit-of-the-remote). The two commits hold the same bytes of the index and of the summary, and `15f1694` adds `.gitattributes`. `4b0811e` is on no remote. `make accept-i16` reads the index against a seeded sample of its files and takes seconds, so it was run once more at a commit that the remote holds.

**The run of record.** `i16-spark-ecf8-20261214T144923Z`, at commit `fc2478f`: ACCEPTED with 119 unit cases and 24 of 24 checks of the driver, and the hash of the index unchanged, `3964057cf779184d`. It replaces `i16-spark-ecf8-20261214T140004Z` as the run of record of the step. The gate launches nothing and read the same records at both commits, so every figure of this section holds of both runs; the counts of PASS and NOTE lines above are those of the first.

**Before it.** The first quick check on the Spark, [which corrected a reader](#the-first-quick-check). The second, `i16-check-spark-ecf8-20261213T204744Z` at commit `c754766`, passed with 5 of 5 cases and 14 of 14 checks, and so did the quick check of the station. `make collect` was then started on both hosts at commit `fe3089e`, at 20:54 UTC on the Spark and at 20:58 UTC on the station, and neither call was touched again until it ended.

**The sessions.** Five, with 31 attempts: 28 executed repetitions and three warm-ups. Every unit was executed in its first attempt, and no call went into a second round.

| Session | Host and state | List | Began and ended, UTC | Units | The host |
|---|---|---|---|---|---|
| `campaign-spark-ecf8-full_device-1` | Spark | dataset | 2026-12-13 20:56 to 21:41 | `pusch-20`, `pusch-100` | Not timed. GPU 38 C to 57 C |
| `campaign-spark-ecf8-full_device-2` | Spark | timed | 21:44 to 22:55 | `spark-staged-20`, `spark-gnb`, `spark-runtime`: 9 timed samples | **Not quiet, by the recorded decision of the owner.** GPU 45 C to 42 C, the hottest zone 47.8 C to 46.4 C |
| `campaign-spark-ecf8-full_device-3` | Spark | dataset | 22:55 to 06:01 of 2026-12-14 | The eleven other units of the dataset | Not timed. A desktop beside it. GPU 42 C to 57 C |
| `campaign-ai-ran-foundry-mig_off-1` | Station, MIG off | timed | 20:58 to 21:32 | `station-mig_off`: 3 timed samples | Quiet at its start and at its end. GPU 34 C to 40 C |
| `campaign-ai-ran-foundry-mig_on-2` | Station, MIG on | timed | 21:32 to 21:54 | `station-mig_on`: 3 timed samples | Quiet at its start and at its end. GPU 39 C to 37 C |

The settings of each host were the same at the end of a session as at its start, by the hash of its state record. The timed list ran early on the Spark, behind the two units that it reads, as the one command orders it.

**The timed session of the Spark was not quiet.** The program `/opt/mec-wasm-runtime/mec-native-host`, of another project of the laboratory, held the GPU as a compute client from the first session to the last, and the owner had said before the start that it would not be stopped. `quiet_host.py quiet --batch` was tried six times and ended with the status 1 each time, with that one cause left. The session then ran with the answer relaxed, and `sessions/2/quiet_relaxed.json` names who decided, the cause and the six tries. The desktop had been stopped before the call, by `make quiet`, and the call started it again behind the timed list. Every row of F5, F6, F7 and F8 is a row of a host that was not quiet, and the reduction states it with that cause.

**The station changed its state by itself.** Between its two sessions the call stopped the MPS daemon, enabled MIG, created the two instances of the declared layout, `3g.126gb,3g.126gb`, and read them back, at 21:32:46 UTC. Behind the second session it destroyed the compute instances and the GPU instances and disabled MIG, at 21:54:53 UTC, which is the state it had found. Every command ended with the status 0, and both changes are records `ws-host-change/v1` (rule G7). `files` then recorded 243,842 files and 11.82 GB.

**The units.** In the order in which they ran on each host.

| Unit | List | Session | Cells | Attempts | Seconds of each repetition | Record files | GB |
|---|---|---|---|---|---|---|---|
| `pusch-20` | dataset | Spark 1 | 11 | 1 | 544 | 55,528 | 2.42 |
| `pusch-100` | dataset | Spark 1 | 11 | 1 | 2,169 | 55,528 | 12.55 |
| `spark-staged-20` | timed | Spark 2 | 7 | 3 | 296, 295, 297 | none in the index | |
| `spark-gnb` | timed | Spark 2 | 14 | 4, one a warm-up | 639, 642, 638 | none in the index | |
| `spark-runtime` | timed | Spark 2 | 4 | 3 | 278, 272, 278 | none in the index | |
| `controls-20` | dataset | Spark 3 | 24 | 1 | 107 | 113 | 0.05 |
| `controls-100` | dataset | Spark 3 | 24 | 1 | 264 | 113 | 0.05 |
| `srs-20` | dataset | Spark 3 | 0 | 1 | 82 | 108 | 0.74 |
| `baseline-20` | dataset | Spark 3 | 10 | 1 | 213 | 69 | 0.66 |
| `sources-20` | dataset | Spark 3 | 6 | 1 | 92 | 271 | 0.31 |
| `srs-100` | dataset | Spark 3 | 0 | 1 | 341 | 108 | 3.92 |
| `baseline-100` | dataset | Spark 3 | 10 | 1 | 229 | 69 | 0.66 |
| `sources-100` | dataset | Spark 3 | 6 | 1 | 156 | 271 | 1.24 |
| `context-20` | dataset | Spark 3 | 6 | 1 | 2,011 | 228,349 | 9.35 |
| `context-100` | dataset | Spark 3 | 6 | 1 | 7,078 | 228,349 | 49.06 |
| `framework-100` | dataset | Spark 3 | 42 | 1 | 14,992 | 62,640 | 9.18 |
| `station-mig_off` | timed | Station 1 | 6 | 4, one a warm-up | 512, 513, 512 | none in the index | |
| `station-mig_on` | timed | Station 2 | 3 | 4, one a warm-up | 330, 331, 331 | none in the index | |

The thirteen units of the dataset took 28,277 s, 7.9 hours, where the card had written seven to eight; the timed session of the Spark took 71 minutes, and the station 56 minutes with the change of its state. The second receiver is more than half of the dataset list, 4.2 hours for nine captures under three filters. No unit holds an adverse result.

**The cells, by family.**

| Family | Cells | Planned and complete | Blocked | Withdrawn | Repetitions declared and executed |
|---|---|---|---|---|---|
| F1 | 16 | 16 | 0 | 0 | 16 |
| F2 | 6 | 6 | 0 | 0 | 6 |
| F3 | 16 | 16 | 0 | 0 | 16 |
| F4 | 18 | 18 | 0 | 0 | 18 |
| F5 | 4 | 4 | 0 | 0 | 12 |
| F6 | 4 | 3 | 0 | 1 | 9 |
| F7 | 20 | 12 | 4 | 4 | 36 |
| F8 | 4 | 3 | 0 | 1 | 9 |
| F9 | 10 | 6 | 4 | 0 | 6 |
| F10 | 2 | 2 | 0 | 0 | 2 |
| F11 | 19 | 12 | 3 | 4 | 36 |
| F12 | 12 | 12 | 0 | 0 | 12 |
| F13 | 60 | 40 | 20 | 0 | 40 |
| F14 | 56 | 40 | 16 | 0 | 40 |
| All | 247 | 190 | 47 | 10 | 258 |

The 47 blocked cells have two reasons, each read in a run before the freeze. 43 place the Framework's receiver on the station, where its pinned release builds no engine. Four are the entry `mps_static_sm` on the Spark, where the control daemon of the driver 580.178.04 answered `Unrecognized option`. The ten withdrawn cells are the staged harness at `ota_100mhz`, for which no step built a driver.

**The record.** `results/infocom_ws/w1/campaign.jsonl` holds 31 lines, 23 of the Spark and 8 of the station, as each host holds them. Every line names the seal, none began before the freeze, and every sample is a graded line of held-out entries. The executed attempts ran at one commit, `fe3089e`, with the four files of the runner at the hashes of the freeze. The copy of the station verified against its record of hashes, 243,842 files and 11.82 GB.

**The dataset.** `dataset_index.jsonl`, record `ws-dataset/v1`, `3964057cf779184d`: 631,516 record files of 13 units and 90.17 GB (90,170,108,897 bytes), every one on the Spark with its size, and a seeded sample of 256 with its hash.

| Kind of record | Files | GB | Units |
|---|---|---|---|
| Sample set of histories | 192 | 36.826 | The two context units |
| Observation archive | 628,998 | 35.277 | The PUSCH units, the context units and `framework-100` |
| Sample set | 356 | 10.435 | Every unit that decides |
| Occasion records | 660 | 6.194 | The SRS units and the source units |
| Trace of the SDK's writer | 8 | 1.291 | The baseline units |
| Scores | 905 | 0.113 | Every unit that decides |
| Capture record with the radio outcome | 264 | 0.022 | The PUSCH units and the context units |
| Oracle, decisions and results of the SDK, part records, fidelity, the comparison of the receivers | 133 | 0.011 | The controls, baseline, SRS and Framework units |

Every row of sensing quality of the paper is reduced from the 905 files of scores, 113 MB. The rest is what they were formed from.

**What the units left**, as the summary holds it.

- **The PUSCH sets.** At each cell 72 held-out, 360 training and 144 validation entries: 1,152, 5,760 and 2,304 windows of one period, 576 of a class on held-out entries. 55,296 of 55,296 decodes at each cell.
- **The allocation patterns.** At each cell 227,808 of 227,808 decodes, and 113,904 of 113,904 records at the offset of their block range. The held-out entries were replayed under all eight patterns, 1,152 histories of each, and ten artifacts decided on each pattern: the seven fits of I-14 and the three of the reference row.
- **The SRS sets.** At each cell 64 held-out, 180 training and 128 validation entries in 18 parts: 23,808 occasions estimated on each backend and none dropped, of 4,096, 11,520 and 8,192 occasions of the three groups. Four launches were set aside and made again: [below](#the-srs-launches-that-made-no-estimator).
- **The released SRS chain.** The arm `at_point` decided, the arm as shipped blocked; the interval of 16 occasions decided at both of its targets, and those of 4 and 8 occasions blocked; both controls of the timing correction decided. No occasion was filled from the other backend, of 4,096. No count on validation entries differs from that of the kept job.
- **The six further sources.** Each formed at both cells: 128 held-out, 720 training and 288 validation windows of a source.
- **The second receiver.** Nine captures of `pusch-100`, six of validation and three held out, under the three channel filters, on the arms `o2` and `o3`, with the labels `functional` and `tv_direct`. The record counts 3,456 held-out and 6,912 validation opportunities, twice what the plan states, and the reduction says what it counts.
- **The runtime pair.** Nine captures at each cell, 31,104 offered windows in each of three repetitions, and no problem of either runtime in the record.

**Ties.** 482 rows of held-out entries and 402 rows of validation entries were decided at their frozen thresholds. In each group 24 depend on the reading of a tie by more than the windows that the lists allow, and are reported by their area under the curve: the CNN on the stage `o0`, twelve at each cell.

**Parity of the open groups with the kept jobs.** The validation scores of the collection against those that the frozen artifacts were fitted and thresholded on. An arm that a replay forms again repeats to the last bit. An arm of the estimate that the receiver executed lies within the rule of the lists, a quarter of the spread of its row, with 0.128 as the largest share.

| Unit and decide step | Rows compared | Scores joined | Largest share of the spread of a row | Decisions that differ, by arm |
|---|---|---|---|---|
| `pusch-20`, `cnn` | 51 | 117,504 | 0.012 | 1 on `o3` |
| `pusch-100`, `cnn` | 51 | 117,504 | 0.001 | 4 on `o3`, 1 on `o3-deployed` |
| `controls-20`, `linear` | 21 | 15,552 | 0.012 | 1 on `o3` |
| `controls-20`, `statistics` | 9 | 20,736 | 0.076 | none |
| `controls-100`, `linear` | 21 | 15,552 | 0.009 | 5 on `o3` |
| `controls-100`, `statistics` | 9 | 20,736 | 0.128 | 2 on `o3`, 3 on `o3-deployed` |
| `baseline-20` and `baseline-100`, `linear_srs` | 5 each | 4,864 each | 0 | none |
| `sources-20` and `sources-100`, `linear_sources` | 6 each | 1,728 each | 0 | none |
| `context-20`, `context` | 40 | 92,160 | 0.005 | 1 under `full_inner` |
| `context-100`, `context` | 40 | 92,160 | 0.006 | 1 under `full_inner`, 2 under `full_skip2`, 2 under `inner` |

23 validation decisions are not those of the kept scores: 13 on `o3`, 4 on `o3-deployed`, and 2 each under `full_inner`, `full_skip2` and `inner`. Every arm that differs reads the estimate that the receiver executed. The rows of the second receiver have no kept job to be held to.

**The time marks of the timed repetitions**, as the readers of the levels count them below each attempt.

| Unit | Repetition | Service time of the receiver, samples | From the last record of a window to its decision, samples |
|---|---|---|---|
| `spark-staged-20` | each of 3 | staged 20: 15,360 | staged 20: 2,400 |
| `spark-gnb` | 1, 2, 3 | gNB 20: 69,000; gNB 100: 77,400 | gNB 20: none; gNB 100: 1,237, 1,233, 1,172 |
| `station-mig_off` | 1, 2, 3 | gNB 20: 45,000; gNB 100: 45,000; staged 20: 7,680 | gNB 20: none; gNB 100: 1,110, 1,120, 1,000; staged 20: 1,184 |
| `station-mig_on` | 1, 2, 3 | gNB 20: 27,000; gNB 100: 27,000; staged 20: 4,608 | gNB 20: none; gNB 100: 625, 733, 380; staged 20: 704 |

Two things of this table are for the reduction and are no fault of the collection. The reader of the sensing deadline finds no sample on the gNB at `demo_20mhz` on either host, as in the rehearsal, where the freeze holds no such level. And on the gNB at `ota_100mhz` the count of its samples differs between repetitions, most with MIG on. [The requirement of I-17](WS_MANUSCRIPT.md#what-the-reduction-settles-before-it-draws) holds both.

**The close.** `make collect-close COLLECT="--from USER@STATION:/path/of/its/checkout"` on the Spark, with the account of the station, its name on the network of the laboratory, `is-win-foundry-01`, and the path of its checkout. The name of the host in its records, `ai-ran-foundry`, is no name that the network resolves. Then the copy, the verification of 243,842 files, the merged record of 31 lines, the index and the summary, `1e0aefc6f73115d2`, written at 13:59 UTC. Two stretches of it print nothing: the copy, which `rsync` runs without a line of progress, and the index, which hashes 90 GB on one thread and took about twenty minutes. Both ran to their end. A call that is watched says where it is, and the command is left as it is for this protocol, since it is not run again: [what the twin takes over](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-4).

**What the acceptance does not say.** No count of a decision on a held-out entry, by its design. Nothing of a quiet Spark. Nothing of why an estimate that the receiver executed does not repeat. And neither suite: both are owed once when W6 ends, with I-17.

<a id="the-srs-launches-that-made-no-estimator"></a>

## The SRS launches that made no estimator

Read on 2026-12-14 from what the collection kept, with nothing launched. The rehearsal had left the cause open: two of fifteen launches at `ota_100mhz`. The collection met it four times, at both cells, and set each launch aside whole, by rule 33.

**What a launch that was set aside holds.** `tool.log` of each of the four, below `units/srs-<cell>/job/<profile>/launches/<part>.launch-1/`:

```text
build/ocudu-adapter/srs/srs_stage --plan .../replay/validation-000/plan.json --output-dir .../replay/validation-000/out
[PHY] [E] Accelerated SRS estimation failed on the forced GPU path (the CUDA SRS estimator is not available); the estimate was dropped (1 drops so far).
...
srs_stage: i07-20-validation-000, 1536 occasions, cuda 0 estimated and 1536 dropped, host 1536 estimated and 0 dropped
```

The line is of the log channel `PHY` of the pinned receiver, inside the staging tool of this project's adapter. The backend `cuda` estimated none of the 1,536 occasions of the part, from the first one on, and the backend `host` estimated every one in the same process. So the estimator was never made in that process, and no single occasion failed.

**What the kernel logged in the same seconds.** `sudo dmesg -T` on the Spark, in local time, five hours behind UTC:

```text
NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from _memdescAllocInternal(pMemDesc) @ mem_desc.c:1359
NVRM: nvAssertOkFailedNoLog: Assertion failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from status @ kernel_graphics_context.c:1178
NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from kgrctxAllocMainCtxBuffer(pGpu, pKernelGraphicsContext, pKernelGraphics, pKernelChannel) @ kernel_graphics_context.c:1387
NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from kgrctxAllocCtxBuffers(pGpu, pKernelGraphicsObject->pKernelGraphicsContext, pKernelGraphics, pKernelGraphicsObject) @ kernel_graphics_object.c:215
```

What was read is the last thirty lines of that kind, from 21:24 UTC of 2026-12-13 on. The four lines stand together five times in them, and four of the five lie about five seconds before the first dropped estimate of a launch that was set aside:

| Unit | Part | First dropped estimate, UTC | The four lines of the kernel, UTC | Between them |
|---|---|---|---|---|
| `srs-20` | `training-007` | 23:02:11.35 | 23:02:06 | 5.4 s |
| `srs-20` | `validation-000` | 23:02:21.90 | 23:02:17 | 4.9 s |
| `srs-20` | `validation-001` | 23:02:29.96 | 23:02:25 | 5.0 s |
| `srs-100` | `training-000` | 23:08:24.51 | 23:08:19 | 5.5 s |

**What is established.** The driver of the GPU refused the memory for the context buffers of a new GPU context, and the process that asked had no device. The receiver of the pin then reports its CUDA estimator as not available and falls to nothing on the forced GPU path. It is a fault of the host at the creation of a context, on a platform whose GPU shares the memory of the system. It is no fault of the estimator of the pin, of the adapter of this project or of an occasion, and the released SDK is no part of it: the baseline units read what these units kept and filled no occasion from the other backend. A launch made again seconds later had its device, which is why rule 33 held every one inside its unit.

**What is not established.**

- **Who held the memory.** The page cache of a dataset that was being written, the program of the other project, the launch before, or a region that was free and not contiguous: nothing that was kept tells them apart. `host.json` of each launch that was set aside holds what the host looked like and was not read here.
- **That the match is of one process.** A line of the kernel names no process. The match is by time alone, four of four within 4.9 to 5.5 s, and the clock of `dmesg -T` is exact to a second and may stand off the clock of the log by a constant.
- **The fifth group of lines**, at 00:20:10 UTC, while `context-100` ran. No launch of that unit failed and its record is whole, 227,808 of 227,808 decodes. Which process was refused there is not known.
- **The lines that stand alone.** The first line of the four, the refused allocation without a refused context, stands ten more times: twice at 21:24:41 UTC while `pusch-100` ran, and eight times from 00:34 to 01:06 UTC while `context-100` ran. None lies in the timed session of the Spark, and none behind 01:06 UTC, through the 4.2 hours of the second receiver. No unit failed beside one.
- **Why the SRS stage meets it and no other stage did.** It starts one process for each of its 18 parts, seconds apart. Whether that is the reason was not tested.

**What the paper may say, and what it may not.** In the kept data no estimate is dropped: 23,808 of 23,808 occasions on each backend at each cell. A launch in which the device made no estimator was set aside and made again, four times in the collection, and none of the four parts is of held-out entries. The paper does not say that the cause is known beyond the refused allocation, and it draws nothing from the count of such launches.

**Left to the twin**, with the directories of the four launches as its evidence: who holds the memory, by a diagnostic that records the memory of the host beside every launch and guesses nothing, and a staging tool that asks for its device before its first occasion and ends at once where there is none. [S6.9](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-9)

<a id="the-index-in-the-tree-and-the-limit-of-the-remote"></a>

## The index in the tree and the limit of the remote

The card asks that the index of the dataset is in the tree. It is one line for every record file, 631,516 lines and 323.85 MB, and the host of the repository refuses a file over 100 MB: the first push of the commit that held it was declined, and so was a second one behind `git lfs track "*.jsonl"`, since a rule of LFS changes no commit that is already made.

**What was done, on the Spark, on 2026-12-14.** The two commits that the remote did not hold were taken back with `git reset --soft origin/main`, which leaves every file as it is. `.gitattributes` was written with one line, for the one file, and the index and the summary were committed again as `15f1694`. The hash of the index was `3964057c...e50ac4` before and behind it, and `git lfs ls-files` names that one file.

```text
experiments/infocom_ws/dataset_index.jsonl filter=lfs diff=lfs merge=lfs -text
```

**What follows from it.**

- **One path, and no pattern.** A pattern such as `*.jsonl` would take `cells.jsonl`, which the freeze holds by hash, at its next commit.
- **A checkout without Git LFS holds a pointer**, three lines and 134 bytes, in place of the index. The gate of this step compares the index in the tree with the one on the host and so runs on the Spark, where LFS is installed. The station reads no index and needs none.
- **A reader of the index says so.** The reduction of I-17 refuses a pointer by its first line, `version https://git-lfs.github.com/spec/v1`, and names `git lfs pull`.
- **The index on the host is the same file.** `results/infocom_ws/w1/dataset_index.jsonl` is outside Git, and a host that holds the collection reads it there.
- **The remote has a new address.** The push answered that the repository had moved, and went through. `git remote set-url origin` with the address that the top-level README gives ends the notice, on each host.

## When a unit fails

A failed attempt stays in the record and is run again by the runner, at once and at most twice. A later session runs what the record does not hold as executed. `status` says the reason of the last attempt, and the line of the attempt names its log.

**The cause is read from the log before a correction is written.** Where the log does not show it, the next patch is a diagnostic.

**A fault in a file that the freeze holds.** No stage of an accepted tool had read the group `held_out` before the collection, and a rehearsal cannot. The paths of that group were read in the source of the step tool and of the five stage tools for this step, and no branch was found that the open groups do not take. A fault there would still leave a failed attempt with its log and no graded line. Its repair changes a file of the runner, which is a decision of the owner and no new version of the protocol where it changes no threshold, split, rule or unit. It is recorded in `experiments/infocom_ws/campaign/decisions.json`, and the gate accepts the changed file by the hash that the decision names:

```json
{"schema": "ws-campaign-decisions/v1", "decisions": [
 {"decided": "2026-12-14", "by": "NAME", "what": "one sentence on the fault and on the repair",
  "files": {"scripts/ws_stage.py": "the SHA-256 of the repaired file"}}]}
```

**A launch of the SRS replay in which the device made no estimator.** Two of fifteen launches of the rehearsal did so at `ota_100mhz`, and the cause is not established. Rule 33 holds it inside the unit: such a launch is set aside with the state of the host and made again, at most three times for a part, and a part that still holds dropped occasions beyond one in a hundred of a group fails the baseline unit of its cell. The summary names every launch that was set aside, and the gate says them in a `NOTE`. The collection does not wait for the cause: it is left to the twin, with the directories of the launches that were set aside as its evidence. **Since 2026-12-14** the proximate cause is read, from the four launches that the collection set aside and from the log of the kernel: the driver refused the memory of a new GPU context. [What is established of it and what is not](#the-srs-launches-that-made-no-estimator)

## What the reduction of I-17 reads

The reduction launches nothing. It reads the dataset by `experiments/infocom_ws/dataset_index.jsonl` and the timed sessions by `results/infocom_ws/w1/campaign.jsonl`, and the summary tells it what is there before it opens a record. A unit of the dataset keeps its job under `results/infocom_ws/w1/hosts/spark-ecf8/units/<unit>/job/`, and a repetition of a timed unit its evidence under `units/<unit>/attempts/r<n>-a<m>/out/`.

| What is reduced | Record | Where |
|---|---|---|
| Every row of sensing quality: the detections and the alerts of one frozen artifact on one arm and group at its frozen threshold, with its interval | `ws-scores/v1`: the windows, labels, pairs and scores of the row, its threshold and the decisions at it | `<cell>/decide/<adapter>[-<channel filter>]/`, one file for each artifact, arm and group, with the `summary.json` of the step, record `ws-decide/v1`, beside them |
| The rows of the released SRS chain | The decisions of the SDK at its frozen values, and its results documents | `*/<cell>/decisions/` and `*/<cell>/runs/` of the baseline units |
| The radio outcome beside a sensing row | The capture record of every replay, with the decodes | `<cell>/records/<capture>/capture.json` |
| The latency of the native core and of the reference (F5) | The record of the runtime pair on the captures of the run | `<cell>/runtime.json` of each repetition of `spark-runtime` |
| The timed rows of F6, F7, F8 and F11 | The raw records of the receiver and of the sensor, by the four readers that the lists declare: the service time of a decode and the time from the last record of a window to its decision | `**/radio/radio.jsonl`, `**/radio.jsonl` and `**/submissions.jsonl` below each repetition, each cell against the DSP-only control of its own session |
| The settings of the sharing table, each with its measured overlap (added 2026-12-14) | The matrices that the accepted drivers write in every repetition: `sharing-matrix/v1` of I-05 and of I-11, with `split-matrix/v1`, `du-sensing/v1` and the census `scheduled-sources/v1` beside the gNB, and the matrix of the station of I-13 | Below `units/<unit>/attempts/r<n>-a<m>/out/`, in the directory of the driver: `memory_paths/` and `split_profiles/` on the Spark, and the session of `scripts/run_m3.py` on the station |
| The state of a host beside a timed row | `host-state/v1`, at the start and at the end of its session | `sessions/<n>/host_state.json` and `host_state_end.json` |

[The plan](../dev/DEVELOPMENT_INFOCOM_WS.md#w6-manuscript) sets each table and figure of the manuscript beside its families and units, and [the card of I-17](../dev/DEVELOPMENT_INFOCOM_WS.md#i-17) holds what this step hands it. Since 2026-12-14 [a page of its own](WS_MANUSCRIPT.md) sets every number of the draft beside its record, and [the page of the dataset](WS_DATASET.md) says what is published of the records and how. The index in the tree is a file of Git LFS: [a checkout without it holds a pointer](#the-index-in-the-tree-and-the-limit-of-the-remote).

## What a development host could not show

The step was built on a host without a GPU, without the sets and without a kept job. Shown there: the 108 unit cases of the four modules, on Python 3.11, 3.12 and 3.13 and without NumPy; a whole stand-in collection through the runner itself, with both lists of a reference host, both states of a station, `files`, `take`, `index` and the summary, read by the gate with 24 of 24 checks; one seeded fault for each thing that the gate holds; whole collections of both hosts by the one command, with a case for every way a call ends; the unit modules of this step and of I-15 on a copy of the tree that holds a finished collection (line 9 of the split); `static`; and the plan of both configurations on the tree as it is. On a copy of the tree with a profile for the development host, the one command ran for real: its plan, its refusal before a unit for the sets that such a host does not hold, and two sessions of the frozen runner that it started as commands, one as the page writes it and one with the answer on the quiet host relaxed. The runner's own preflight refused both for a build receipt that a development host does not hold, behind the lock, the record of the host state and, in the second, the record of the decision.

Not shown, and first run by the quick check on a host:

- **The inputs by hash.** The double names the sets and the kept jobs of a unit by the hash of the protocol, since neither is on a development host. The function of the runner is run by one case on a host without a set, and by `make check-i16` on the real ones.
- **Git.** The driver asks its questions through one seam, which the cases replace. The seam itself is run on a directory without Git metadata and on a repository that one case makes, and on the checkout by the quick check.
- **The records of the stages.** The stand-in writers of the double were written from the source of the tools at this tree, and no host has shown them a record. The case `readers` of the quick check is the first read of real ones, on the rehearsal, before a session of the collection depends on it.
- **The state of a host.** The double answers `scripts/host_state.py` with a record of its fields. The command `end` is first run on a host behind the first session.
- **What the one command asks of a host.** sudo, `quiet_host.py` and `nvidia-smi` are answered by a double, and the sessions of its unit cases run in the process of the case. `make collect-plan` runs the check of the quiet host, the question to sudo and the plan of `quiet_host.py` on a host and changes nothing. The first minute of `make collect` runs the rest before a unit starts: the password of sudo, the quiet-host tool with sudo without a prompt, and the preflight of the runner. The change of the state of MIG is first run on the station between its two sessions, about half an hour into its call: where it does not take, it is taken back, the state it is in stays collected, and the same command goes on from there.

Not shown by any run before the collection itself: a stage of an accepted tool on the group `held_out`, the four held-out allocation patterns on the entries of a set, three repetitions of a timed unit, and a session on a quiet host. Neither suite was run for this step, and no criterion of its acceptance asks for one: the demonstration suite and the twin suite are owed once when W6 ends.

**What the collection then showed (2026-12-14).** Each of the four ran on its first start: every stage on the group `held_out`, the held-out patterns on the entries of both sets, three repetitions of each of five timed units, and two sessions of the station on a quiet host. sudo, the quiet-host tool and `nvidia-smi` answered as the tool calls them, and the change of the state of MIG took in both directions. One thing it did not show: a timed session of the Spark on a quiet host, which the host did not allow that night. [The accepted run](#the-accepted-run)
