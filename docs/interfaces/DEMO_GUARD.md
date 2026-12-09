# The guard of the accepted demonstration

The contract of Sprint 4.7 (`demo_guard`), the first sprint of the digital twin study and the whole of its stage T0: the record `demo-baseline/v1` that defines the demonstration, the checks that compare a tree, its builds and a deployment with that record, the rule by which a deployment and a run of the study exclude each other on a host, the two unit suites, and the gate. The plan is in [the card of S4.7](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s4-7), and the nine rules that the guard checks are in [The demonstration stays deployable](../dev/DEVELOPMENT_DIGITAL_TWIN.md#the-demonstration-stays-deployable).

**Status.** Built on 2026-12-08 on a development host without a GPU. The unit gate, the gate runner tests, the suite tests and the rehearsal of the driver pass there, and both suites pass. The gate `make accept-s4.7` has not run on the DGX Spark yet: until it has, the tree holds no `experiments/demo/baseline.json`, the unit gate skips the one case that reads it, and every statement below about the hardware part of the record is what the code does on stand-in controls.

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
python scripts/demo_guard.py deployed   # the DGX Spark: two loops and the replay of the reference, about five minutes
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

The unit suite took about 15 minutes on the DGX Spark, almost all of it in the rehearsals of the drivers of Sprints 3 and 4. Since this sprint it is two suites.

| Suite | Modules | Runs | Command |
|---|---|---|---|
| Twin | Every test module that `tests/suites.json` does not list: the unit gate of the guard, the gate runner, the suite tests, the plan documents, and every test that a later sprint adds | With every patch, and in the hosted workflow with `make check` | `make test` |
| Demonstration | The 69 modules that `tests/suites.json` lists: the 68 that Sprints 0 to 4.5 and 5.2 left beside the test of the plan documents, and the rehearsal of the driver of this gate | At the end of a stage, in the gate of this sprint, in a job of its own in the hosted workflow, and when `static` says that it is owed | `make test-demo` |

`make test-all` runs both, as `make test` did. `python scripts/run_tests.py --list` prints the modules of each suite with their test functions, `--module FILE` runs one module of a suite, and a module is loaded as `python -m unittest discover -s tests` loads it. A module that is not listed is of the twin suite, so a new test needs no entry. `make` puts a `PYTHON` of its command line into the environment of the tests as it was typed, and a test of the demonstration starts that interpreter from a scratch directory: the runner therefore makes a relative name such as `isac/bin/python` absolute, and keeps its links. The gates of the earlier sprints keep their own lines and still run the whole suite when they are run again.

What makes it safe to leave the demonstration suite out of a patch is the record and a receipt. Rule G9 freezes the files of the suite by hash, rules G2 and G3 freeze what it tests most closely, and `static` fails on any of them in the twin suite. A pass of the demonstration suite leaves `build/demo/suite.json`, a `demo-suite-receipt/v1` object with the hash of every file that the suite ran on. `static` then reports one of three states:

| State | Means | Line |
|---|---|---|
| Not owed | Every file that a deployment runs and the suite covers has the bytes of its last pass on this host | `PASS`. It runs again at the end of the stage |
| Not owed, documents changed | Only the Makefile, a document or the workflow changed, which tests of the suite read and no deployment runs | `PASS`, and the files are named |
| Owed | A shared tool was touched, a native file was added, or this host holds no receipt | `NOTE`: run `make test-demo` before the patch is accepted |

A gate that would otherwise run the suite reads the receipt strictly: `python scripts/run_tests.py --suite demo --current --complete` ends with status 0 only when the last pass ran on the bytes of every file of this tree, a document included, and skipped nothing.

## The gate

`make accept-s4.7` runs on the DGX Spark that passed `make accept-s4.5`, at a committed tree, with no deployment live. It builds nothing.

| Step | What it requires |
|---|---|
| Twin suite | `python scripts/run_tests.py --suite twin` passes |
| Demonstration suite | Its receipt shows a pass without a skip on the bytes of this tree, or it runs now and passes without a skip. `make test-demo PYTHON=isac/bin/python` beforehand leaves that receipt |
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

## Accept on the DGX Spark

```bash
./stop-demo.sh                                   # no deployment may be live
make test                                        # the twin suite, under a minute
make test-demo PYTHON=isac/bin/python            # optional: the gate runs it otherwise, about 15 minutes
make accept-s4.7                                 # three deployments, about five minutes each
```

The gate ends with `Sprint 4.7: ACCEPTED on this DGX Spark` and, where it wrote the record, with the two commands that a person runs next: one commits `experiments/demo/baseline.json`, one tags its tree `demo-baseline-1`. The tag is the fallback for a showing. From then on `make test` fails on any host on a frozen file that changed, and every gate of the study runs `static` first, `built` after its builds and `deployed` last.

A gate that is run again before the record is committed is refused as an uncommitted tree. One that is run after it finds the record in force, writes none, and checks the tree against it.

## Choices of this build

- **Two suites.** Not in the card. Decided on 2026-12-08 with the sprint, because the suite had reached 15 minutes: the split, the list, the receipt and the three states above. Rule G9 was rewritten for it.
- **Faults in a copy.** The card seeds the changed comment in the tree and reverts it. The gate seeds it in a copy, so that it writes no tracked file and an interrupted gate leaves nothing to revert. `built` is shown on the copy by the builder of the copy, which verifies the receipt of the real build against the copy's sources.
- **The record enters the tree at acceptance.** The card runs `write` first. The driver collects the same record into its output directory, checks the unchanged tree against it, and the gate copies it into the tree only when it ends ACCEPTED: a gate that fails leaves the tree as it was.
- **Two more groups.** The card lists the frozen files, the native trees, the recipes, the schemas and the launch specifications. The record also lists the demonstration suite, for rule G9, and the shared files, so that a touched tool is named and the suite is known to be owed.
- **Two more lines of `lock`.** A runner of the demonstration that the scripts did not start, and a run of the study that holds the host.
- **The replay plan is not recorded.** It names its run and the place of its files, so its hash is that of one deployment. The offered schedule, which is the same in every deployment of a tree, is recorded.
- **No rehearsal target.** `tests/unit/test_demo_guard_driver.py` rehearses the driver, and the gate takes no rehearsal mode.

## Open

- The gate on the DGX Spark, the record in the tree and its tag.
- Whether the same input gives the same logit bit for bit from run to run on the GB10 with the TensorRT engine is what the first `deployed` shows. The tolerance of the card is 1e-6.
- The tripwires are proposed. Stage T8 calibrates the service levels, and until then every median is recorded and not graded.
