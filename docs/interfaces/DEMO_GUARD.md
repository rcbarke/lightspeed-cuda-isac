# The guard of the accepted demonstration

The contract of Sprint 4.7 (`demo_guard`), the first sprint of the digital twin study and the whole of its stage T0: the record `demo-baseline/v1` that defines the demonstration, the checks that compare a tree, its builds and a deployment with that record, the rule by which a deployment and a run of the study exclude each other on a host, the two unit suites, and the gate. The plan is in [the card of S4.7](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s4-7), and the nine rules that the guard checks are in [The demonstration stays deployable](../dev/DEVELOPMENT_DIGITAL_TWIN.md#the-demonstration-stays-deployable).

**Status.** Accepted on the DGX Spark `spark-ecf8` on 2026-12-09 (UTC): `make accept-s4.7` passed at commit `61be9a3`, run `s47-spark-ecf8-20261209T020729Z`, on the first run of the gate, with 49 gate lines passed and four notes, 8 of 8 cases and 35 of 35 checks. The record is in the tree since commit `aeb4586`. [Accepted on the Spark](#accepted-on-the-spark) holds what the run recorded, and [What the first run taught](#what-the-first-run-taught) what it changed.

**What this build is.** The guard grades function and nothing else: the tree still deploys what Sprints 0 to 4.5 and 5.2 accepted, and the same input still gives the same logit. No latency and no detection rate is graded. The service levels stay `proposed` until stage T8, the medians of a deployment are recorded beside those of the record, and a median that moved beyond its tripwire is a note.

## What the sprint adds

| Path | Holds |
|---|---|
| `src/ocudu_cuda_isac/evaluation/baseline.py` | The record and every comparison with it, on the standard library alone: what a record lists of a tree, how a tree, a deployment and a replay are compared with it, the two suites, the receipt of the demonstration suite, and the states of rule G5. It runs no process and reads no clock |
| `scripts/demo_guard.py` | The command: `static`, `built`, `deployed`, `lock`, `write`, `amend`. It resolves the launch specification of each scenario with the runner's own `Bench` and deploys through the runner's own `main`, so it holds no second copy of either |
| `scripts/run_tests.py`, `tests/suites.json` | The two suites and their runner |
| `experiments/demo/baseline.json` | The record. Written by the gate on the DGX Spark, committed by a person |
| `start-demo.sh` | One refusal: no deployment while a run of the study holds the host |
| `tests/unit/test_demo_guard.py` | The unit gate: 35 cases on the standard library alone. Its last case compares this tree with the committed record, in the hosted workflow too |
| `tests/integration/demo_guard.py`, `configs/integration/demo_guard.json` | The driver of the gate and its configuration: eight cases |
| `tests/unit/test_demo_guard_driver.py` | The rehearsal of the driver on a host without a GPU |
| `scripts/accept_s4_7.sh`, `tests/test_accept_s4_7.py` | The gate runner `make accept-s4.7` and its checks |
| `tests/test_suites.py` | The checks of the suite list, of the runner and of how the Makefile, the gates and the workflow use them |
| `Makefile`, `.github/workflows/portable.yml` | `test`, `test-demo`, `test-all`, `accept-s4.7`, `demo-guard`; a second job of the workflow for the demonstration suite |

The sprint changes no native source, no file that rule G2 freezes and nothing that a deployment runs. One test module of the demonstration gains a case: `tests/test_demo_scripts.py`, for the refusal of `start-demo.sh`.

## The record

`experiments/demo/baseline.json` is one `demo-baseline/v1` object. It has a static part, which a tree gives on any host, and a hardware part, which one deployment on the DGX Spark gives.

| Field | Holds | Compared by |
|---|---|---|
| `version`, `previous`, `reason`, `written` | Version 1 has no record before it. A later version names the version, the hash and the tag of the one it replaced, and why | `static` prints them |
| `frozen` | The SHA-256 of each file that rule G2 freezes: the profile and the launch and level configurations that it names, `configs/episodes/demo_set.json`, every grant record in `configs/grants/`, `gui/index.html`, the receiver patch series | `static`: a file with other bytes, or gone, is `amended` and fails |
| `native` | The SHA-256 of every file of `native/ocudu_adapter`, `native/obs_ring` and `native/sense_core`, and a digest of each line of their build lists and READMEs | `static`: a new file is `added`, a build list or README that only gained lines is `wired`, and both pass with the rebuild they call for. Anything else is `amended` and fails |
| `suite` | The SHA-256 of every file under `tests/` that is not a module of the twin suite, and the test functions of each module of the demonstration suite | `static`: a file with other bytes, a module that is gone and a count that fell fail (rule G9) |
| `shared` | The SHA-256 of every other file that a deployment runs: `src/`, `scripts/`, `configs/`, `environments/`, `patches/`, `gui/`, the three top-level scripts, `pyproject.toml`, the source lock | `static`: a changed file is `touched`, which is a note. Rule G8 lets a shared tool gain entries and options, and what it resolves is compared below |
| `recipes` | The Makefile recipe of each of 36 targets: the six of the demonstration, the nine that the three top-level scripts call, and the 21 gates of Sprints 0 to 4.5 and 5.2 | `static`: a changed recipe or variable fails, a new target passes |
| `schemas` | Every schema name that the package and the scripts hold as a constant | `static`: a name that changed or is gone fails, a new one passes |
| `launch` | The launch specification of each of the eight scenarios as `scripts/run_demo.py` resolves it, on a bench double in which every host path is a name such as `@adapter` or `@visit` | `static`: a difference fails and names the scenario and the key |
| `hardware.tools`, `units`, `engine`, `model`, `inputs` | The hashes of the adapter tools of the O3 receipt and of the tools that were launched, the hash of each unit of the cuSense plan, the engine, the model, and where the Sprint 3.5 run, the Sprint 3.6 run, the episode set and the artifact lie, by their place in the checkout | `built` |
| `hardware.counts`, `schedule`, `schemas`, `launch` | The counts of each scenario that the schedule and the entries fix, the offered schedule, the schema that each file of a deployment names, and the launch specification of each visit of the graded loop with the visit, the loop and the deployment as names | `deployed` |
| `hardware.reference` | The kept O3 records of one `capture_only` visit of the graded loop, by place and by hash, and for each window that `sense_host` scored of them the digest of its input, its logit and its location cell | `deployed`: the same input gives the same logit within 1e-6 and the same cell |
| `hardware.medians` | The medians of the PUSCH service time, of the cuSense boundary and of the time from the first sample to the decision of `concurrent` in the graded loop, with the proposed tripwires of 30 us and 50 us | Recorded, not graded |

A record holds no path of a host and never names its checkout: a place is relative to the checkout, through any link that leads into it. `write` refuses a tree whose recorded inputs lie outside the checkout. A product of a host, such as the byte code of an interpreter or the metadata of an editable install, is no file of the tree and is in no group.

## The checks

```bash
python scripts/demo_guard.py static     # no hardware, no build: under one second
python scripts/demo_guard.py built      # the DGX Spark: the builds and the recorded inputs
python scripts/demo_guard.py deployed   # the DGX Spark: two loops and the replay of the reference, about three minutes
python scripts/demo_guard.py lock       # may a run of the study start on this host?
make demo-guard                         # static; CHECK=built, CHECK=deployed or CHECK=lock for the others
```

Each check prints lines as a gate does, `PASS`, `FAIL` or `NOTE` with the ticket, the check and the finding, and ends with status 0 only when no line failed. `--record FILE` writes the findings as one object. Status 2 says that the tree holds no baseline yet.

| Check | Passes when |
|---|---|
| `static` | The frozen files, the native file lists, the demonstration suite, the Makefile recipes, the schema names and the launch specifications are those of the record. It also says whether the demonstration suite is owed and whether the tag of the baseline holds it |
| `built` | `./build-demo.sh --check` reports every row ok, both receipts verify against the tree, the adapter tools have the bytes of the record, `sense_host --registry` names the units of the cuSense plan with their hashes, and the recorded inputs and the reference records are where the record names them, with its bytes |
| `deployed` | One warm-up loop and one graded loop of the operation `continuous` with the KPI stream on and the page off: every visit functions, every released block decodes to its original bytes on the resident CUDA path, the counts that the schedule fixes, the schemas and the launch specifications are those of the record, the adapter tools that were launched have its bytes, and the replay of the reference gives its logits and cells |
| `lock` | `build/demo/current` names no live deployment, no runner of the demonstration is a process of this host, the MPS control daemon of the checkout lists no client, and `build/study/current` names no run of the study |

`sense_host` names the hash of the core's sources, so its bytes change when the core grows. The record therefore holds it by behavior and not by hash: `built` passes a `sense_host` with other bytes and says so, and `deployed` replays the reference through it. A window whose input has another digest was given another input: it is counted and is no finding. A reference window that the replay did not score fails, and so does a replay in which no window has the input of the record.

`write` and `amend` deploy before they record. `write` refuses a tree that holds a baseline. `amend` needs the tag of the tree before the amendment, which has to hold the baseline in force, and a reason. It writes the next version with the hash of the one it replaces and lists what changed. The gate of this sprint calls neither command: its driver collects the same record and puts it into the tree only when the gate ends ACCEPTED.

## One deployment or one run of the study

Rule G5. A launcher of the study asks `lock` and holds the host while it runs:

```bash
python scripts/demo_guard.py lock --hold s51-campaign-001 --pid $$   # status 1 and the reason when the host is not free
python scripts/demo_guard.py lock --release --pid $$
```

The hold is `build/study/current`, the state `host-hold/v1`: lines `key=value`, as in `build/demo/current`, with the run, the process, its start time and the UTC time. A hold whose process is gone, or whose process ID was given to another process, holds nothing. `./start-demo.sh` reads the same file and deploys nothing while a run holds the host. The guard holds the host for each of its own deployments, so a deployment that is started beside the gate is refused.

## Two suites

One command ran every unit test until this sprint. It had reached 25 minutes on the DGX Spark, almost all of it in the rehearsals of the drivers of Sprints 3 and 4, and every ticket ran it. Those tests run code that no ticket of the study may change, so running them with each ticket proves again what the last ticket proved. Since this sprint the tests are two suites: a ticket runs the twin suite, and the tests of the demonstration are validated at the end of each stage, apart from the gate of a ticket.

| Suite | Modules | Runs | Command |
|---|---|---|---|
| Twin | Every test module that `tests/suites.json` does not list: the unit gate of the guard, the gate runner, the suite tests, the plan documents, and every test that a later sprint adds | With every patch, and in the hosted workflow with `make check` | `make test` |
| Demonstration | The 69 modules that `tests/suites.json` lists: the 68 that Sprints 0 to 4.5 and 5.2 left beside the test of the plan documents, and the rehearsal of the driver of this gate | At the end of a stage, in the gate of this sprint, in a job of its own in the hosted workflow, and in the gate of a ticket for a file that a deployment runs or that the suite tests | `make test-demo` |

`make test-all` runs both, as `make test` did. `python scripts/run_tests.py --list` prints the modules of each suite with their test functions, `--module FILE` runs one module of a suite, and a module is loaded as `python -m unittest discover -s tests` loads it. A module that is not listed is of the twin suite, so a new test needs no entry. `make` puts a `PYTHON` of its command line into the environment of the tests as it was typed, and a test of the demonstration starts that interpreter from a scratch directory: the runner therefore makes a relative name such as `isac/bin/python` absolute, and keeps its links. The gates of the earlier sprints keep their own lines and still run the whole suite when they are run again.

**Why the tests of the demonstration may wait.** The requirements of the study say that its features cannot break the demonstration: rules G1 to G9 keep what a deployment runs unchanged. The split holds only as far as that is checked, and this sprint is the check. What makes it safe to leave the demonstration suite out of a patch is the record and a receipt. Rule G9 freezes the files of the suite by hash, rules G2 and G3 freeze what it tests most closely, and `static` fails on any of them in the twin suite. A pass of the demonstration suite leaves `build/demo/suite.json`, a `demo-suite-receipt/v1` object with the hash of every file that the suite ran on. `static` then reports one of three states:

| State | Means | Line |
|---|---|---|
| Not owed | Every file that a deployment runs and the suite covers has the bytes of its last pass on this host | `PASS`. It runs again at the end of the stage |
| Not owed, documents changed | Only the Makefile, a document or the workflow changed, which tests of the suite read and no deployment runs | `PASS`, and the files are named |
| Owed | A shared tool was touched, a native file was added, or this host holds no receipt | `NOTE`, with the files. The gate of a ticket sorts them: see below |

**Who runs what.** A ticket runs `python scripts/demo_guard.py static` and `make test`, and its gate runs `static` first, `built` after its builds and `deployed` last. The end of a stage runs `make test-demo` on the DGX Spark with the interpreter of the environment and without a skip; it needs no GPU and holds nothing of the host, so it runs while other work goes on. A stage is not closed while `static` reports the suite as owed there. The steps are in [the index of the plan](../dev/DEVELOPMENT.md#two-unit-suites), and the rule is G9.

**What the gate of a ticket does with `owed` (since Sprint 5.1, 2026-12-09).** `static` says `owed` for every watched file with other bytes than at the last pass of the suite, and it counts every file of a native tree among them, the directories that the study adds included. No deployment runs such a file and no test of the suite reads it, so the gate of a ticket sorts what the note names. For a file that the study added under `native/`, and for a build list or a README of a native tree that gained lines, the gate rebuilds the adapters whose receipts bind the tree and has `built` compare the tools of the demonstration with the record, as rule G3 asks; it writes a `NOTE` and leaves the suite to the end of the stage. For any other file, and on a host without a receipt, the suite runs in the gate before the patch is accepted. The guard is unchanged and goes on saying `owed` until the suite has passed on the bytes of the tree. The gate of Sprint 5.1 was the first to sort: 13 files, the suite not run, 4 min 55 s where its first run took 31 min. The lean gate of a step of the workshop paper holds the same sort and, since 2026-12-10, does not act on it by itself: `make accept-i<NN>` says in a `NOTE` line that the suite is owed and for which file, and `make accept-i<NN>-d` runs it there. [What the gate of a ticket tests](../dev/DEVELOPMENT.md#what-the-gate-of-a-ticket-tests)

A gate that would otherwise run the suite reads the receipt strictly: `python scripts/run_tests.py --suite demo --current --complete` ends with status 0 only when the last pass ran on the bytes of every file of this tree, a document included, and skipped nothing.

**A deferred test (since 2026-12-10).** A test of a frozen module can fail on a later tree although no file that the record holds has changed. It is deferred, not edited, and the record is not amended for it. The list `deferred` of `tests/suites.json` holds one entry per test, with exactly these fields:

| Field | Holds |
|---|---|
| `test` | The name that discovery gives the test: its module below `tests/`, its class and its function, such as `unit.test_grant_fixture.GrantRecordTests.test_shipped_grants_load_with_their_known_sizes` |
| `module` | The file of that module, which the list `demonstration` names |
| `baseline` | The version of the record in force when the test was deferred |
| `decided`, `reason` | The day, and why the test fails on a later tree |

`scripts/run_tests.py` takes a deferred test out of a run of the suite before the run starts and names it on a line of its own, so it is no skip, which a gate refuses, and no failure. Every other test of its module runs, the count of rule G9 is that of the files and does not fall, and the receipt of a pass lists the deferred tests under `deferred`. A test that is deferred no longer has not run: `--current` then says that the suite is owed. The runner ends with status 2, before a test runs, on an entry that names no test function of a module of the demonstration suite, on an entry of a tree without a record, and on an entry under another version than the one in force. That last refusal is the requirement of the plan in code: the next amendment under rule G4, whichever ticket makes it, amends the test to the tree it then holds, removes the entry and runs the suite whole. The suite list is no file of the record, so an entry changes no state of the guard. `python tests/unit/test_grant_fixture.py -v` and a gate of Sprints 0 to 4.5 that is run again load the module without the runner and still run the test. The list holds two entries since 2026-12-10: that test of Sprint 2.1, and the test of the rehearsal of this sprint's driver that pins the count of frozen files of its own tree, `test_a_rehearsal_writes_the_record_and_passes_every_case_and_leaves_the_hardware_gate_open`. Both fail for the three grant records that I-02 added beside those of the demonstration, and neither for a file that the record holds. A third entry holds since 2026-12-14: `test_the_scripts_are_ascii_executable_and_name_no_gate_as_a_step` of `tests/test_demo_scripts.py` reads `summarize_all_results.py` at the top of the checkout, and the owner moved the readers of results into `summarizers/`. The reader is no file of the record, and `tests/unit/test_summarizers.py` of the twin suite holds for it, where it lies, what that test held.

## The gate

`make accept-s4.7` runs on the DGX Spark that passed `make accept-s4.5`, at a committed tree, with no deployment live. It builds nothing.

| Step | What it requires |
|---|---|
| Twin suite | `python scripts/run_tests.py --suite twin` passes |
| Demonstration suite | Its receipt shows a pass without a skip on the bytes of this tree, or it runs now, 25 to 26 minutes, and passes without a skip. `make test-demo PYTHON=isac/bin/python` beforehand leaves that receipt |
| Driver on stand-in controls | The rehearsal ran with the suite, or runs directly, without a skip |
| Builds | The O3 adapter and the sensing core verify against their receipts and the tree |
| Driver, `tests/integration/demo_guard.py` | Eight cases: `lock`, `write`, `static`, `built`, `deployed`, `faults`, `again`, `records` |
| Record of the card | `demo_guard.json` is no rehearsal, the three checks passed on the unchanged tree and `deployed` once more, and each seeded fault was caught by the check that the card names |
| A third reader | `sha256sum`, `grep`, `find`, `wc` and `cmp` find the hash of the baseline in the record, its reference windows, the reference records and an unchanged copy |
| Tree | `git status` says after the driver what it said before it |
| Baseline in the tree | Behind every line above, where the tree held none: the candidate is copied to `experiments/demo/baseline.json`, the unit gate passes on it without a skip and `static` passes |

The driver deploys three times, each time two loops: once to record, once as the control of the unchanged tree, and once behind the seeded faults. The three faults:

| Fault | Seeded in | Caught by |
|---|---|---|
| A changed comment in `native/sense_core/host/sense_host.cpp` | A copy of the tree under the output directory | `static`, as `amended`, and `built`: the receipt of the sensing core no longer verifies against the sources of the copy |
| `"cadence_hz": 4` in the profile | The same copy | `static`, which names the file |
| A second CUDA process on the GPU | `sense_host`, warm and a client of the MPS daemon, with no ring to read | `lock`, which names the process |

No tracked file is written by the gate: the two faults of the tree are seeded in a copy, each alone, and the copy passes `static` again behind each. A guard whose control failed has shown nothing of a fault, so a tree that does not pass `deployed` is seeded with none.

The evidence is `results/runs/s47-<host>-<UTC>/`: `summary.txt`, the logs of the suites, both receipts, and under `demo_guard/` the three deployments, the reference with its replay, the copy that held the faults, `baseline.json` where the gate wrote one, `demo_guard.json`, `grade.json`, `grade.txt`, `comparison.json` and `manifest.json`. The reference records stay there: the record names them by that place, and rule G6 keeps them.

## Accepted on the Spark

`make accept-s4.7` on `spark-ecf8` (aarch64, Python 3.12.3) at commit `61be9a3`, run `s47-spark-ecf8-20261209T020729Z`, 2026-12-09 from 02:07 to 02:42 UTC, on the first run of the gate. 53 gate lines: 49 passed, four are notes, none failed and none was skipped.

| Step | Recorded |
|---|---|
| Twin suite | 61 tests in 10.8 s, one skipped: the case that reads the record, which the tree did not hold yet |
| Demonstration suite | 976 tests in 1,572 s, none skipped. The host held no receipt, so the suite ran in the gate; its seven cases of the rehearsal of the driver were counted from its log |
| Builds | The O3 adapter and the sensing core verify against their receipts and the tree. Nothing was built |
| Driver | 8 of 8 cases, 35 of 35 checks, hardware gate closed |
| Readers | `grade.json` and `demo_guard.json` with the standard library; the third reader with `sha256sum`, `grep`, `find`, `wc` and `cmp` |
| Tree | `git status` unchanged behind the three deployments and the faults; the sources at the locked revisions |
| Record in the tree | Copied to `experiments/demo/baseline.json`. The unit gate ran 35 tests on it, none skipped, and `static` passed |

**The record.** Version 1, SHA-256 `84546392ec4da16a` (first 16 digits), written on `spark-ecf8` at 2026-12-09T02:36:38Z at commit `61be9a317db2`.

| Group | Holds |
|---|---|
| `frozen` | 10 files |
| `native` | 89 files of the three trees |
| `suite` | 108 files: 69 modules with 976 cases, and the 39 files beside them that they read |
| `shared` | 127 files |
| `recipes`, `schemas`, `launch` | 36 recipes with 3 variables, 104 schema names, 8 scenarios |
| `hardware.tools` | The six tools of the adapter: `grant_fixture` `e189817602e4`, `grid_apply` `363a28959e41`, `obs_feed` `a9969a58e431`, `obs_tail` `04cde6b49d21`, `pilot_ls` `844aa4be0802`, `replay_pusch` `758c1a015c75`; the sources of the sensing core `ba5547ff47905f85` |
| `hardware.units` | Nine: clutter `background_magnitude`, detector `frozen_threshold`, ingest `ocudu_o3_fp16`, input `o3_fp16`, model `cusense_cnn`, normalizer `zscore_global`, smoothing `map_mean_kalman`, symbols `dmrs_mean`, window `coherent_mean` |
| `hardware.inputs` | The runs `s36-spark-ecf8-20261122T194723Z` and `s35-spark-ecf8-20261122T155753Z`, the episode set `demo-set-20261122T022210Z`, the model `f79cf8e924990703`, the engine `fd836c2d5333b525` |
| `hardware.counts`, `schedule` | 78 counts over the eight scenarios; the offered schedule `f1a16f85962e0311` of 960 releases |
| `hardware.reference` | The 959 O3 records and the consumer record of `0001/capture_only`, `b8b6496cb3a2f0d1`, under `results/runs/s47-spark-ecf8-20261209T020729Z/demo_guard/write/reference/records`; 319 windows, logits from -8.867373 to 18.293373 |

**The checks on the unchanged tree.** `static`: every group has the bytes of the record, and the demonstration suite had passed on them at 02:33:53Z. `built`: the eight rows of `./build-demo.sh --check` are ok, both receipts verify, the tools and the nine units have the hashes of the record, and the inputs are where it names them. `deployed`, and once more behind the faults:

| | `deployed` | Behind the faults |
|---|---|---|
| Visits that function | 16 of 16 | 16 of 16 |
| Released blocks decoded to their original bytes | 13,401 of 13,401 | 13,388 of 13,388 |
| Counts that the schedule fixes | 78 of 78 | 78 of 78 |
| Launch specification of the graded visits | 8 of 8 | 8 of 8 |
| Windows of the reference given the input of the record | 319 of 319 | 319 of 319 |
| Largest difference of a logit | 0 | 0 |

**The faults.** The copy of the tree held 384 files and passed `static` unchanged. The changed comment in `native/sense_core/host/sense_host.cpp` was reported by `static` as amended under rule G3, and the receipt of the sensing core no longer verified against the sources of the copy. The changed cadence was reported by `static` under rule G2. The second CUDA process was `sense_host`, process 656834, warm on the GB10 as a client of the MPS daemon: `lock` refused and named it. Each was reverted or ended, and the check passed again.

## Performance validation

Recorded and not graded: the service levels are `proposed` until stage T8, and the guard grades function. The medians of the graded loop of each of the three deployments of the gate, in us:

| Figure | Record | `deployed` | Behind the faults |
|---|---|---|---|
| `concurrent`: PUSCH service | 178.4 | 180.7 | 180.6 |
| `concurrent`: cuSense boundary | 150.2 | 147.4 | 147.2 |
| `concurrent`: first sample to decision | 1,769.7 | 1,768.2 | 1,767.8 |
| `ai_only`: first sample to decision | 1,500.1 | 1,498.6 | 1,497.3 |
| `time_slicing`: first sample to decision | 1,838.6 | 1,839.6 | 1,862.0 |
| `dsp_only`: PUSCH service | 176.8 | 178.6 | 169.9 |
| `capture_only`: PUSCH service | 174.8 | 178.9 | 178.3 |
| `reference_runtime`: PUSCH service | 180.4 | 181.8 | 182.8 |
| `time_slicing`: PUSCH service | 177.9 | 177.0 | 181.1 |
| `consumer_exit`: PUSCH service | 175.3 | 177.3 | 176.9 |
| `consumer_restart`: PUSCH service | 181.1 | 178.5 | 179.9 |

The first three rows are those that the record keeps and that `deployed` prints beside its own. The largest move against the record is 2.3 us for the PUSCH service and 3.0 us for the cuSense boundary, against proposed tripwires of 30 and 50 us. The other rows are read from the lines of the runner in `demo-guard.log`. One visit is no sample: a designed comparison belongs to stage T8.

| Time on the Spark | |
|---|---|
| Twin suite | 11 s |
| Demonstration suite | 1,514 s by hand and 1,572 s in the gate |
| The driver: three deployments of two loops, the replays and the faults | About 8 min |
| The gate | 35 min |

## What the first run taught

- **The same input gives the same logit bit for bit.** Three replays of the 959 records through the TensorRT engine on the GB10, the one that wrote the record and two that were compared with it, gave 319 identical input digests and 319 identical logits. The tolerance stays the 1e-6 of the card.
- **An interpreter named by a relative path.** `make test-demo PYTHON=isac/bin/python`, run by hand before the gate, failed one of 976 tests, `test_replay.ReplayTest.test_shell_entry_point_is_reproducible`, with status 127. `make` puts a `PYTHON` of its command line into the environment as it was typed. That test starts `scripts/run_smoke.sh` in a scratch directory, and the script starts `${PYTHON:-python3}`: `isac/bin/python` names nothing there. Nothing of the guard or of the tested code was wrong, and the gate was not affected: it names the interpreter by its full path and passes no `PYTHON`. The runner now makes such a name absolute and keeps its links, and `tests/test_suites.py` holds the case. The fix was committed with the record, as `aeb4586`.
- **The times.** The suite takes 25 to 26 minutes on the Spark, where the documents of the build said about 15, and a deployment of two loops about two and a half minutes, where they said five. The NOTE of the gate still says about 15 minutes: the gate script is a shared file and was left as accepted.
- **The gate is silent while a suite runs.** It writes the output of a suite to `twin-suite.log` and `demo-suite.log` in its run directory and that of the driver to `demo-guard.log`, and prints one line per step. `tail -f` on the log shows the test in hand.
- **The suite is owed after the fix.** The fix changed `scripts/run_tests.py`, a shared file, after the pass of 02:33:53Z. `static` therefore prints two notes on the Spark until the suite passes there again: the file as touched, and the suite as owed. That pass is run before S5.1 is accepted.

## Run the gate again

```bash
./stop-demo.sh                                   # no deployment may be live
make test                                        # the twin suite
make test-demo PYTHON=isac/bin/python            # optional: the gate runs it otherwise, 25 to 26 minutes
make accept-s4.7                                 # three deployments, about two and a half minutes each
```

The tree holds the record, so the gate finds it in force, writes none, and checks the tree against it. After a host change rule G7 asks for the check `deployed`; this gate runs `static`, `built` and `deployed` and seeds the three faults again. A gate that finds no record writes one, puts it into the tree when it ends ACCEPTED, and prints the two commands that a person runs next: one commits `experiments/demo/baseline.json`, one tags its tree `demo-baseline-1`. The tag is the fallback for a showing. A gate that is run again before the record is committed is refused as an uncommitted tree.

## Choices of this build

- **Two suites.** Not in the card. Decided on 2026-12-08 with the sprint, because the suite had reached 25 minutes on the Spark and every ticket ran it: the split, the list, the receipt and the three states above. Rule G9 was rewritten for it.
- **Faults in a copy.** The card seeds the changed comment in the tree and reverts it. The gate seeds it in a copy, so that it writes no tracked file and an interrupted gate leaves nothing to revert. `built` is shown on the copy by the builder of the copy, which verifies the receipt of the real build against the copy's sources.
- **The record enters the tree at acceptance.** The card runs `write` first. The driver collects the same record into its output directory, checks the unchanged tree against it, and the gate copies it into the tree only when it ends ACCEPTED: a gate that fails leaves the tree as it was.
- **Two more groups.** The card lists the frozen files, the native trees, the recipes, the schemas and the launch specifications. The record also lists the demonstration suite, for rule G9, and the shared files, so that a touched tool is named and the suite is known to be owed.
- **Two more lines of `lock`.** A runner of the demonstration that the scripts did not start, and a run of the study that holds the host.
- **The replay plan is not recorded.** It names its run and the place of its files, so its hash is that of one deployment. The offered schedule, which is the same in every deployment of a tree, is recorded.
- **No rehearsal target.** `tests/unit/test_demo_guard_driver.py` rehearses the driver, and the gate takes no rehearsal mode.

## Open

- Closed on 2026-12-09: the tag `demo-baseline-1` is set on the Spark. The gate of Sprint 5.1 printed the line `tag` of `static` as a pass: the tag holds the record `84546392ec4da16a`.
- Closed on 2026-12-09: the demonstration suite passed on the Spark at 12:49:53 UTC, in the first run of the gate of Sprint 5.1, on the bytes of the runner behind its fix. Its receipt names that pass, and no shared tool has changed since. The suite is owed again for the files that Sprint 5.1 added under `native/`: it runs when stage T1 ends, and the stage is not closed before.
- The NOTE of the gate and its usage text say about 15 minutes for the suite. They are corrected with the next change of `scripts/accept_s4_7.sh`, which is a shared file.
- The tripwires are proposed. Stage T8 calibrates the service levels, and until then every median is recorded and not graded.
- Deferred under version 1 of the record since 2026-12-10: `test_shipped_grants_load_with_their_known_sizes` of `tests/unit/test_grant_fixture.py`. The next amendment brings it back: the test then names the three grant records of the demonstration and judges no file that lies beside them.
- To decide before the first amendment: `amend` collects the tree as `write` did, so version 2 would hold every file of the three native trees and every file under `tests/` beside the twin modules, those that a study added among them, and rules G3 and G9 would freeze them from then on. Whether a record of the demonstration holds files of a study is decided before an amendment is made.
