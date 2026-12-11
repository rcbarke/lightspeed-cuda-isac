# Development plan: where each sprint is

The plan is four documents: three since 2026-12-07, and a fourth since 2026-12-09, when the workshop paper was cut out of the twin document. Each is read top to bottom in the order of its work. The order of the project is the demonstration, the workshop paper, the rest of the twin, then over the air.

| Document | Builds | Status |
|---|---|---|
| [DEVELOPMENT_DEMO.md](DEVELOPMENT_DEMO.md) | The demonstration on one DGX Spark: Sprints 0 to 4.5 with Sprint 5.2. It also holds the rules that every ticket follows: how a ticket is implemented and signed off, the command contract and the interfaces between tickets. | Accepted on 2026-12-01. A record: its cards do not change. |
| [DEVELOPMENT_INFOCOM_WS.md](DEVELOPMENT_INFOCOM_WS.md) | The workshop paper, protocol W: a first, lean study cut out of paper 1 on 2026-12-09 for a six-page submission due on 2026-12-29. Receiver stages, reference signals, GPU sharing and one receiver comparison, on one Spark and the GB300, on DeepSig-OCUDU and on Aerial Framework. Its steps are lean passes of tickets whose cards stay in the twin document. | The work in hand. Nothing of it is built. Next: I-01. |
| [DEVELOPMENT_DIGITAL_TWIN.md](DEVELOPMENT_DIGITAL_TWIN.md) | Paper 1, protocol A: every simulated result, on DeepSig-OCUDU and on Aerial Framework, on one Spark, then the GB300, then two Sparks, ending with the analysis and the figures. | Paused for the workshop paper since 2026-12-09. Stage T0 is accepted: S4.7 passed its gate on the DGX Spark on 2026-12-09. Of stage T1, implementation index DT-02 is accepted: S5.1 passed its gate there the same day. It resumes at DT-03, which is S5.3, when the workshop paper is submitted, and its steps then extend what the passes of that paper built. |
| [DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md) | Paper 2, protocol B: the same sensing core beside Aerial's L1, on the bench, under emulated radios and UEs, and end to end over the air. | Starts as its equipment arrives. |

**A ticket keeps its ID.** An ID and a selector name a ticket and say nothing about when it is built. S5.2 was built in the demonstration and is S5.2. S4.6 is performed at the paper-writing stage of each paper and is S4.6. The order of work is the stage of each document: the checkpoints D0 to D4 of the demonstration, the stages W1 to W6 of the workshop paper, the stages T0 to T9 of the twin and H0 to H4 over the air. M1, M2 and M3 name the three placements, one Spark, two Sparks and the GB300, in every document.

**An implementation index is the order of work (added 2026-12-08).** Ticket IDs no longer count upward in the order they are built, and they are not renumbered: the accepted documents, the gates and the review deck name tickets by ID. The two documents that are still to be built therefore number their own work. [DT-01 to DT-51](DEVELOPMENT_DIGITAL_TWIN.md#implementation-index) is the order of the twin document, and [OTA-01 to OTA-20](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#implementation-index) that of the over-the-air document. An index is one instruction to a coding agent, with one patch and one acceptance. It is broader than a ticket ID: it can hold a ticket with the part of another ticket that is built in the same patch, one pass of a ticket that is accepted in several passes, or work that no ticket holds. A coding agent is given the next index of a document, and not a list of ticket IDs: *Build implementation index DT-02 of docs/dev/DEVELOPMENT_DIGITAL_TWIN.md.* The column Index of [the table of every ticket](#every-ticket) names the indexes that hold each ticket. Since 2026-12-09 the workshop document numbers its work the same way, [I-01 to I-17](DEVELOPMENT_INFOCOM_WS.md#implementation-index): *Build implementation index I-01 of docs/dev/DEVELOPMENT_INFOCOM_WS.md.* A step of it is a lean pass of tickets whose cards are in the twin document, so a ticket can have a step there and a step in the twin that completes it. The column names them by document, in the order of the project: the workshop's, the twin's, then those over the air.

**Why this page exists.** Two READMEs under `native/` link to this path, and a build receipt binds every file of those trees, so they are edited only together with a rebuild. This page keeps their links, and every older link to a phase of the plan, pointing at the document that now holds it.

## Phases

A phase is the first number of a ticket ID. The anchors of this table are those that the plan of 2026-12-01 used.

| Phase | In the demonstration | In the twin | Over the air |
|---|---|---|---|
| <a id="phase-s0"></a>S0: Install and verify | [S0.1, S0.2, S0.3](DEVELOPMENT_DEMO.md#phase-s0) | [S0.4](DEVELOPMENT_DIGITAL_TWIN.md#s0-4) |  |
| <a id="phase-s1"></a>S1: Prove the receiver | [S1.1, S1.2](DEVELOPMENT_DEMO.md#phase-s1) |  |  |
| <a id="phase-s2"></a>S2: Drive receiver ingress | [S2.1, S2.2, S2.3, S2.4](DEVELOPMENT_DEMO.md#phase-s2) |  |  |
| <a id="phase-s3"></a>S3: Produce a causal observation | [S3.1, S3.2, S3.3, S3.4, S3.5, S3.6](DEVELOPMENT_DEMO.md#phase-s3) |  |  |
| <a id="phase-s4"></a>S4: Show the demonstration on one Spark | [S4.1, S4.2, S4.3, S4.4, S4.5](DEVELOPMENT_DEMO.md#phase-s4) | [S4.6](DEVELOPMENT_DIGITAL_TWIN.md#s4-6), [S4.7](DEVELOPMENT_DIGITAL_TWIN.md#s4-7) |  |
| <a id="phase-s5"></a>S5: Operate the DU | [S5.2](DEVELOPMENT_DEMO.md#phase-s5) | [S5.1](DEVELOPMENT_DIGITAL_TWIN.md#s5-1), [S5.3](DEVELOPMENT_DIGITAL_TWIN.md#s5-3), [S5.4](DEVELOPMENT_DIGITAL_TWIN.md#s5-4), [S5.5](DEVELOPMENT_DIGITAL_TWIN.md#s5-5), [S5.6](DEVELOPMENT_DIGITAL_TWIN.md#s5-6) |  |
| <a id="phase-s6"></a>S6: Test the science |  | [S6.1](DEVELOPMENT_DIGITAL_TWIN.md#s6-1), [S6.2](DEVELOPMENT_DIGITAL_TWIN.md#s6-2), [S6.3](DEVELOPMENT_DIGITAL_TWIN.md#s6-3), [S6.4](DEVELOPMENT_DIGITAL_TWIN.md#s6-4), [S6.5](DEVELOPMENT_DIGITAL_TWIN.md#s6-5), [S6.6](DEVELOPMENT_DIGITAL_TWIN.md#s6-6), [S6.7](DEVELOPMENT_DIGITAL_TWIN.md#s6-7), [S6.8](DEVELOPMENT_DIGITAL_TWIN.md#s6-8), [S6.9](DEVELOPMENT_DIGITAL_TWIN.md#s6-9), [S6.11](DEVELOPMENT_DIGITAL_TWIN.md#s6-11), [S6.12](DEVELOPMENT_DIGITAL_TWIN.md#s6-12), [S6.13](DEVELOPMENT_DIGITAL_TWIN.md#s6-13), [S6.14](DEVELOPMENT_DIGITAL_TWIN.md#s6-14), [S6.15](DEVELOPMENT_DIGITAL_TWIN.md#s6-15) | [S6.10](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s6-10) |
| <a id="phase-s7"></a>S7: Split two Sparks |  | [S7.1](DEVELOPMENT_DIGITAL_TWIN.md#s7-1), [S7.2](DEVELOPMENT_DIGITAL_TWIN.md#s7-2), [S7.3](DEVELOPMENT_DIGITAL_TWIN.md#s7-3) |  |
| <a id="phase-s8"></a>S8: Partition the GB300 |  | [S8.1](DEVELOPMENT_DIGITAL_TWIN.md#s8-1), [S8.2](DEVELOPMENT_DIGITAL_TWIN.md#s8-2) |  |
| <a id="phase-s9"></a>S9: Freeze and reproduce |  | [S9.1](DEVELOPMENT_DIGITAL_TWIN.md#s9-1), [S9.2](DEVELOPMENT_DIGITAL_TWIN.md#s9-2), [S9.3](DEVELOPMENT_DIGITAL_TWIN.md#s9-3), [S9.4](DEVELOPMENT_DIGITAL_TWIN.md#s9-4), [S9.5](DEVELOPMENT_DIGITAL_TWIN.md#s9-5) |  |
| <a id="phase-s10"></a>S10: Port to Aerial Framework |  | [S10.1](DEVELOPMENT_DIGITAL_TWIN.md#s10-1), [S10.2](DEVELOPMENT_DIGITAL_TWIN.md#s10-2), [S10.3](DEVELOPMENT_DIGITAL_TWIN.md#s10-3), [S10.4](DEVELOPMENT_DIGITAL_TWIN.md#s10-4) |  |
| <a id="phase-s11"></a>S11: Go over the air |  | [S11.2](DEVELOPMENT_DIGITAL_TWIN.md#s11-2), [S11.5](DEVELOPMENT_DIGITAL_TWIN.md#s11-5) | [S11.1](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-1), [S11.3](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-3), [S11.4](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-4), [S11.6](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-6), [S11.7](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-7), [S11.8](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-8), [S11.9](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-9) |

## Two unit suites

Since Sprint 4.7 the unit tests are two suites, and a ticket does not run both. One command ran every test until then. It had reached 25 minutes on the DGX Spark, almost all of it in the rehearsals of the gates of Sprints 3 and 4, which run code that no later ticket may change.

| Suite | Holds | Runs | Command |
|---|---|---|---|
| Twin | Every test module that `tests/suites.json` does not list: the tests of the study, the unit gate of the guard, the tests of the plan documents. A new test module is of this suite without an entry | With every ticket and every patch, and in the hosted workflow. The gate of a ticket runs it once | `make test` |
| Demonstration | The 69 modules that `tests/suites.json` lists: the tests of Sprints 0 to 4.5 and 5.2 and the rehearsal of the guard's driver | At the end of each stage of a plan (T0 to T9, H0 to H4: a major sprint of the work), in the gate of an amendment, and in the gate of a ticket whose patch changed a file that a deployment runs or that the suite tests: [what the gate of a ticket tests](#what-the-gate-of-a-ticket-tests). The gate of a step of the workshop paper runs it only where it is asked to, as `make accept-i<NN>-d` (2026-12-10) | `make test-demo` |

`make test-all` runs both, as `make test` did before. The gates of Sprints 0 to 4.5 and 5.2 keep their own lines and still run every test when one of them is run again.

**Why the tests of the demonstration may wait.** The requirements say that no ticket of the study changes what the demonstration runs ([rules G1 to G9](DEVELOPMENT_DIGITAL_TWIN.md#the-demonstration-stays-deployable)), and the twin suite holds the check that proves it for each patch. Its unit gate of the guard compares the tree with the committed record, `experiments/demo/baseline.json`: a frozen file, a native source, a recipe of the demonstration, a launch specification or a test of the demonstration that changed fails `make test` on any host, in seconds. What that check cannot see is the behavior of a shared tool that a ticket extended, and for that the guard says when the suite is owed.

**What a ticket of the study runs.**

1. `python scripts/demo_guard.py static` first, or `make demo-guard`: the tree against the record. A `FAIL` line stops the ticket: the file is reverted, or the ticket follows the amendment of rule G4.
2. `make test`: the twin suite, with the ticket's own unit gate.
3. The ticket's own gate, `make accept-s<ticket>`. On the DGX Spark it runs `static` first, the twin suite once, the check `built` after its builds and the check `deployed` last. Step 2 is for the host that writes the patch: on the Spark the gate runs the twin suite, and it is not run by hand before the gate.
4. `make test-demo` only where a file changed that a deployment runs or that the suite tests. The gate decides that from what step 1 printed, as [the next section](#what-the-gate-of-a-ticket-tests) says, and runs the suite itself where it is owed. A ticket that only adds files, or that changes only documents, the Makefile or the hosted workflow, does not owe it.

### What the gate of a ticket tests

Decided on 2026-12-09 with the gate of S5.1, for it and for every later gate of the study. **A gate tests the code of its ticket and what that code meets in the rest of the tree. It does not prove again what an earlier gate proved on bytes that have not changed since.** The demonstration was validated by the gate of every sprint that built it and by the guard at every acceptance since. Its 976 tests, run with a ticket of the study, prove that once more and say nothing of the ticket: in the first run of the gate of S5.1 they took 24.6 of 31 minutes.

| Part of the tree | What the gate of a ticket runs for it |
|---|---|
| The code of the ticket | Its unit gate, its build with the tests of the build, and its driver on the hardware with the grade |
| What that code meets: the pinned source, the accepted builds and tools it links or calls, the records it reads | The unit gate reads the lines of the pinned source that the design rests on, where that source is present, and fails with the file and the line where one changed. The driver runs against the accepted builds and compares with their records |
| The other tests of the study | The twin suite, once. It holds the unit gate of the ticket, so no module of it is run a second time by a command of its own |
| The demonstration | The guard: `static` first, `built` after the builds, `deployed` last. The tests of the demonstration only by the table below |

**When the gate runs the demonstration suite.** `static` names the watched files that have other bytes than at the last pass of the suite on the host, and says `owed` for each of them. It counts a file that the study added under `native/` among them, although no deployment runs it and no test of the suite reads it. The gate therefore sorts what `static` names:

| What changed since the last pass of the suite on the host | In the gate of the ticket |
|---|---|
| Nothing, or only documents, the Makefile or the hosted workflow | `PASS`: the suite is not owed |
| A file that the study added under `native/`. A build list or a README of a native tree that gained lines | The adapters whose receipts bind the tree are rebuilt, and `built` compares the tools of the demonstration with the record, which rule G3 asks of the gate in any case. The gate writes a `NOTE` and does not run the suite. The guard goes on saying `owed`, and the suite runs at the end of the stage |
| Any other file: a shared tool, a native source that the record holds, a file of the suite | The suite runs in the gate before the patch is accepted, 25 to 26 min on the Spark. A gate that was told to leave it out fails |
| The host holds no receipt of a pass | The suite runs in the gate |

**The gate of a step of the workshop paper does not run the suite unless it is asked to (decided 2026-12-10).** `scripts/ws_gate.sh` holds the sort above, byte for byte, and until the gate of I-05 it acted on it as the table says. That gate ran the suite for 26 of its 34 minutes, because `scripts/run_tests.py` had changed in a patch of the same day that was no part of the step, and it ended `NOT ACCEPTED` on one test of the suite that reads no file of the step. Since then `make accept-i<NN>` runs the sort, says in a `NOTE` line what the third and the fourth row would have run, and accepts the step on its own lines. `make accept-i<NN>-d` passes `--demo-check`, with which the gate acts on the table as before. The suite is then run on purpose: by `make accept-i<NN>-d` at a step that changed a file which a deployment runs and at the last step of a stage, or by `make test-demo`. The guard is unchanged and goes on saying `owed` until the suite has passed on the bytes of the tree. The gate of a ticket of the twin, `scripts/accept_s5_1.sh` and the gates built on it, keeps the table as it stands. The gate of I-06, on 2026-12-11, was the first to run under this decision: `static` named 28 changed files of earlier patches, the gate sorted them, wrote one `NOTE` line that the suite is owed for `scripts/run_tests.py` with the two commands that run it, and accepted the step on its own lines in 23 s.

A frozen file that changed does not reach this table: `static` fails on it, and the ticket follows the amendment of rule G4, whose gate runs the suite. The sort is a step of the gate and not of the guard, because the guard is a shared tool and a change of it would owe the suite: `scripts/accept_s5_1.sh` holds the step, `tests/test_accept_s5_1.py` holds its cases, and the gate of a later ticket takes the step as it is.

**A quick check beside the gate.** A ticket whose code runs on the Spark has a quick check beside its gate, as S5.1 has `make du-check`: `static`, the unit gate of the ticket alone, its build and its driver with the grade. It runs neither suite, rebuilds nothing of the demonstration, deploys nothing and accepts nothing. It is run between a change and the gate, so that the gate is run on code that has already launched.

**The gate of a step of the workshop paper (decided 2026-12-09, to confirm at its first gate).** The steps I-01 to I-17 take the rule above one step further, because a week holds about fifteen gates. Two half steps stand among them since 2026-12-11. I-06.5 corrects and completes I-06 from what the job of I-06 kept and is accepted by the gate of I-06 run again. I-08.5 stands behind I-08 in the same way: it sweeps the interval of the released SRS chain and of this project's chain from what the jobs of I-07 and I-08 kept, and the gate of I-08 accepts it. The table of tickets below names no half step, since it holds the passes that the check of the plan documents reads. The gate of a step runs `static` with the sort, the unit modules of that step alone, its build and its driver, `built` where a native tree gained a file, and `deployed` only where the patch touched a native tree, a build list, a shared tool or the host. The whole twin suite runs when a stage of that document ends, and in the hosted workflow on every push. Since 2026-12-10 the demonstration suite is in none of these gates unless one is run as `make accept-i<NN>-d`. A driver is not rehearsed on doubles: it has a mode that resolves its plan and launches nothing. Confirmed at the gate of I-01 on 2026-12-09, in seconds, and at the gate of I-02 on 2026-12-10, the first that launches on the GPU: static, 52 unit cases and the accepted drivers of six sprints at the second cell in 4 min 47 s, with the lock of the host and without a build, a deployment or the demonstration suite. Confirmed a third time at the gate of I-03 on 2026-12-10, the first step whose input takes hours: the trace of 292 GB ran outside the gate, under a recorded approval, and the gate verified every hash of it in 67 s without a lock, a build, a deployment or the demonstration suite. Confirmed again at the half step I-06.5 on 2026-12-11: the gate of I-06, run again, closed it in 43 s on two kept jobs, and ran neither suite. With that step the owner stated once more who runs which tests: an agent tests the code that it wrote, the owner runs the gates and the suites on the Spark, and no acceptance criterion of a patch asks for the demonstration suite. It held again at I-07 on 2026-12-11, the first step of the study that executes a CUDA kernel of the receiver which no accepted step had run: the agent ran the host path of the pin in its sandbox and neither suite, the device answered on the first start of the quick check, and the one failure of the step was a unit case that held before the job and not after it, which is now the ninth line of the split. It held a further time at I-08 on the same day, the first step that runs a released product, the pinned Aerial ISAC SDK: the owner stated the split with the request, the agent ran the SDK on the CPU of its sandbox and neither suite, the environment, the quick check, the job and the gate each passed on the Spark on their first start, and the gate took 16 s. The tests of the SDK itself are the tenth line of the split: the proof of the SDK's environment runs them there, and no suite and no gate holds them. [The lean gate](DEVELOPMENT_INFOCOM_WS.md#the-lean-gate), [which tests run where](TESTING.md), [the split in short](TESTING.md#the-split-in-short)

**A launch is given the time its work needs.** A launch that does not do its work is stopped at a deadline that follows from the work it declares, and not at one limit for every launch. For S5.1 that is 20 s for the start and the time the declared grants need at 100 grants a second, a sixth of the 600 that the cell issues: 26 s for 600 grants and 86 s for 6,600, where every launch was given 120 s and three launches of the fourth run waited them out.

**What it costs, measured on the Spark with the accepted run of S5.1 (2026-12-09).**

| Step of `make accept-s5.1` | Time | What ran |
|---|---|---|
| `static`, and the sort of what it named | under 1 s | 13 files, each added by the study under `native/` or a README that gained lines: the demonstration suite was not run |
| Twin suite | 79 s | 143 tests, none skipped |
| Both adapters, the DU and `built` | 11 s | Nothing of the DU was compiled again: the quick check before it had built it |
| Driver | 41 s | Four launches, 10 cases, 50 checks |
| `deployed` | 2 min 43 s | Two loops of the demonstration, 16 visits, and the replay of the reference records |
| The gate | 4 min 55 s | |

The quick check before it took 1 min 21 s: `static` and the 32 tests of the unit gate 25 s, the build of the DU 13 s, the driver 42 s. The twin suite grows with every ticket: 62 of its 79 s are the unit gate of S5.1 and the rehearsal of its driver. Whether the modules of an accepted ticket of the study keep running with every later ticket is open.

**What the end of a stage runs.** `make test-demo` on the DGX Spark with the interpreter of the environment, without a skip, once the last ticket of the stage is accepted. It runs apart from the gate of a ticket: by hand, while other work goes on, since it needs no GPU and holds nothing of the host. A pass leaves the receipt `build/demo/suite.json` with the hash of every file that the suite ran on, which is what step 1 reads on that host. The hosted workflow also runs the demonstration suite, in a job of its own on every push to `main` and every pull request, with what a CPU runner can run of it.

**Where a new test goes.** A test of the study is a new module and is of the twin suite. The modules of the demonstration suite are frozen with what they test (rule G9): none is edited, except to follow a renamed document or under an amendment, and their count does not fall. The contract, the receipt and the three states that the guard reports are in [DEMO_GUARD.md](../interfaces/DEMO_GUARD.md#two-suites).

**A test of the demonstration that a later tree outgrows is deferred (decided 2026-12-10).** A test of a frozen module can fail on a later tree although no file that the baseline holds has changed, because it asserted something of the tree of its own sprint. The first is `test_shipped_grants_load_with_their_known_sizes` of Sprint 2.1, which lists `configs/grants/` and expects the three grant records of the demonstration and no other file. The second, deferred on the same day after the first run of the whole suite on the Spark since I-02, is `test_a_rehearsal_writes_the_record_and_passes_every_case_and_leaves_the_hardware_gate_open` of Sprint 4.7, which pins the line in which a record of its tree freezes 10 files: a record freezes every grant record of `configs/grants/`, so on a tree with three more the rehearsal says 13, prints no `FAIL` line, and the test fails on that one line of the 31 it pins. Such a test is not edited, and the baseline is not amended for it. The list `deferred` of `tests/suites.json` names it with its module, the version of the baseline in force, the day and the reason, and `scripts/run_tests.py` leaves it out of every run of the demonstration suite and names it: it is no skip and no failure, and every other test of its module runs. **Requirement:** the next amendment under rule G4, whichever ticket makes it, brings every deferred test back: it amends the test to the tree it then holds, removes the entry and runs the suite whole. The runner refuses an entry under another version of the baseline than the one in force, so an amendment cannot leave a deferred test behind. The list is the demonstration's and names no study, and a test of the twin suite is edited, not deferred.

## Every ticket

| Ticket | Card | Document | Stage | Index | Note |
|---|---|---|---|---|---|
| S0.1 | [Create the local environment](DEVELOPMENT_DEMO.md#phase-s0) | Demonstration | D | | |
| S0.2 | [Acquire the sources and exercise PHY and ray tracing](DEVELOPMENT_DEMO.md#phase-s0) | Demonstration | D | | |
| S0.3 | [Verify the portable replay and clock fixtures](DEVELOPMENT_DEMO.md#phase-s0) | Demonstration | D | | |
| S0.4 | [Carry the accepted chain to a further host, `host_chain`](DEVELOPMENT_DIGITAL_TWIN.md#s0-4) | Twin | T6 | I-01, I-12, DT-29, DT-30, DT-36, DT-46, DT-47, OTA-06 | Again in T7, and on each Aerial host |
| S1.1 | [Build the Release and expose the native test inside isac](DEVELOPMENT_DEMO.md#phase-s1) | Demonstration | D | | |
| S1.2 | [Reproduce one DeepSig receiver result](DEVELOPMENT_DEMO.md#phase-s1) | Demonstration | D | | |
| S2.1 | [Export one legal uplink grant and transmit reference, `grant_fixture`](DEVELOPMENT_DEMO.md#phase-s2) | Demonstration | D | | |
| S2.2 | [Generate a matched target-present/absent pair, `episode_pair`](DEVELOPMENT_DEMO.md#phase-s2) | Demonstration | D | | |
| S2.3 | [Implement native channel application, `grid_apply`](DEVELOPMENT_DEMO.md#phase-s2) | Demonstration | D | | |
| S2.4 | [Execute paired decodes through the real receiver, `replay_pusch`](DEVELOPMENT_DEMO.md#phase-s2) | Demonstration | D | | |
| S3.1 | [Estimate single-port DMRS on a sparse grid, `pilot_ls`](DEVELOPMENT_DEMO.md#phase-s3) | Demonstration | D | | |
| S3.2 | [Publish observations with bounded ownership, `snapshot_ring`](DEVELOPMENT_DEMO.md#phase-s3) | Demonstration | D | | |
| S3.3 | [Form the radar cube and causal features, and verify a known return, `pilot_features`](DEVELOPMENT_DEMO.md#phase-s3) | Demonstration | D | | |
| S3.4 | [Train and load one presence head, `presence_head`](DEVELOPMENT_DEMO.md#phase-s3) | Demonstration | D | | |
| S3.5 | [Run the cuSense front end and location model on the receiver's estimate, `cusense_frontend`](DEVELOPMENT_DEMO.md#phase-s3) | Demonstration | D | | |
| S3.6 | [Run the sensing pipeline in the native core, `sense_core`](DEVELOPMENT_DEMO.md#phase-s3) | Demonstration | D | | |
| S4.1 | [Pace two independent CUDA clients under MPS, `mps_pacing`](DEVELOPMENT_DEMO.md#phase-s4) | Demonstration | D | | |
| S4.2 | [Reconcile radio and sensing outcomes, `demo_scorecard`](DEVELOPMENT_DEMO.md#phase-s4) | Demonstration | D | | |
| S4.3 | [Run and replay the advisor showing, `advisor_demo`](DEVELOPMENT_DEMO.md#phase-s4) | Demonstration | D | DT-39 | Its graded showing closes it in T8 |
| S4.4 | [Derive a live KPI stream from the run records, `kpi_stream`](DEVELOPMENT_DEMO.md#phase-s4) | Demonstration | D | | |
| S4.5 | [Show the KPIs on a lightweight page, `live_gui`](DEVELOPMENT_DEMO.md#phase-s4) | Demonstration | D | | |
| S4.6 | [Calibrate deadlines and service levels on the implementation, `slo_calibration`](DEVELOPMENT_DIGITAL_TWIN.md#s4-6) | Twin | T8 | DT-38, DT-39, DT-40, DT-47, OTA-14 | Again in H4 of the over-the-air document |
| S4.7 | [Guard the accepted demonstration, `demo_guard`](DEVELOPMENT_DIGITAL_TWIN.md#s4-7) | Twin | T0 | DT-01, DT-39 | Accepted 2026-12-09 |
| S5.1 | [Bind live allocations to received grids, `du_grants`](DEVELOPMENT_DIGITAL_TWIN.md#s5-1) | Twin | T1 | DT-02, OTA-08 | Accepted 2026-12-09 |
| S5.2 | [Export the executed estimator, `native_estimate`](DEVELOPMENT_DEMO.md#phase-s5) | Demonstration | D | | Built in the demonstration |
| S5.3 | [Sustain the paced DU and recover from observer loss, `du_soak`](DEVELOPMENT_DIGITAL_TWIN.md#s5-3) | Twin | T1 | I-04, DT-03 | |
| S5.4 | [Run the same adapter as monolithic, split 8 and split 7.2x, `split_profiles`](DEVELOPMENT_DIGITAL_TWIN.md#s5-4) | Twin | T1 | I-11, DT-02, DT-04, DT-07, OTA-13 | Its ingress and its monolithic profile accepted with S5.1 on 2026-12-09. Second pass in T2, at the second cell |
| S5.5 | [Ablate memory paths and GPU-sharing controls, `memory_paths`](DEVELOPMENT_DIGITAL_TWIN.md#s5-5) | Twin | T4 | I-05, DT-19 | |
| S5.6 | [Tune the host and recalibrate service levels, `host_tuning_slo`](DEVELOPMENT_DIGITAL_TWIN.md#s5-6) | Twin | T8 | DT-02, DT-37, DT-40, DT-47, OTA-14 | First pass with S5.1, in T1, closed with it on 2026-12-09. Again in H4 of the over-the-air document |
| S6.1 | [Generate paired research episodes, `paired_episodes`](DEVELOPMENT_DIGITAL_TWIN.md#s6-1) | Twin | T2 | I-03, DT-08, OTA-12 | |
| S6.2 | [Build a mask-aware spectral detector, `spectral_detector`](DEVELOPMENT_DIGITAL_TWIN.md#s6-2) | Twin | T3 | DT-12 | |
| S6.3 | [Implement calibrated Bartlett and MUSIC, `angle_estimators`](DEVELOPMENT_DIGITAL_TWIN.md#s6-3) | Twin | T3 | DT-14 | |
| S6.4 | [Freeze causal windows and split definitions, `causal_windows`](DEVELOPMENT_DIGITAL_TWIN.md#s6-4) | Twin | T2 | I-03, I-14, DT-09 | |
| S6.5 | [Compare causal learned encoders, `causal_encoders`](DEVELOPMENT_DIGITAL_TWIN.md#s6-5) | Twin | T3 | I-06, I-14, DT-16 | |
| S6.6 | [Isolate angle-head structure, `covariance_heads`](DEVELOPMENT_DIGITAL_TWIN.md#s6-6) | Twin | T3 | DT-17 | |
| S6.7 | [Test paired receiver-domain hypotheses, `domain_matrix`](DEVELOPMENT_DIGITAL_TWIN.md#s6-7) | Twin | T4 | I-06, I-08, I-14, DT-20 | |
| S6.8 | [Evaluate measured channel-estimate data, `measured_capture`](DEVELOPMENT_DIGITAL_TWIN.md#s6-8) | Twin | T5 | DT-21 | |
| S6.9 | [Take receiver evidence from every PHY channel, `channel_sources`](DEVELOPMENT_DIGITAL_TWIN.md#s6-9) | Twin | T2 | I-07, I-09, DT-10, OTA-03 | Its downlink at split 8 is run in H1 of the over-the-air document |
| S6.10 | [Sense without a UE and with one, `ue_realization`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s6-10) | Over the air | H1 | OTA-02 | Optional for paper 1: pulled into T2 only if protocol A names a software-UE cell |
| S6.11 | [Train joint sensing and communication objectives, `joint_objectives`](DEVELOPMENT_DIGITAL_TWIN.md#s6-11) | Twin | T3 | DT-18, DT-26 | Second pass in T5, behind S10.2 |
| S6.12 | [Run the radar cube, clutter and CFAR chain as kernels, `native_spectral`](DEVELOPMENT_DIGITAL_TWIN.md#s6-12) | Twin | T3 | DT-13 | |
| S6.13 | [Run covariance, Bartlett and MUSIC as kernels, `native_angle`](DEVELOPMENT_DIGITAL_TWIN.md#s6-13) | Twin | T3 | DT-15 | |
| S6.14 | [Add the over-the-air cell beside the demonstration cell, `cell_profiles`](DEVELOPMENT_DIGITAL_TWIN.md#s6-14) | Twin | T2 | I-02, DT-06 | |
| S6.15 | [Run NVIDIA's released SRS chain unmodified as the baseline, `srs_sdk_baseline`](DEVELOPMENT_DIGITAL_TWIN.md#s6-15) | Twin | T3 | I-08, DT-11, DT-12, OTA-15 | Again in H4 of the over-the-air document, as arm E of S11.4 |
| S7.1 | [Frame the socket stream and bound credits, `socket_bridge`](DEVELOPMENT_DIGITAL_TWIN.md#s7-1) | Twin | T7 | DT-34, DT-47 | |
| S7.2 | [Stage the verbs path and establish timing, `verbs_clock`](DEVELOPMENT_DIGITAL_TWIN.md#s7-2) | Twin | T7 | DT-35, DT-47 | |
| S7.3 | [Run two-host deployment and core controls, `two_spark`](DEVELOPMENT_DIGITAL_TWIN.md#s7-3) | Twin | T7 | DT-36, DT-46, DT-47, OTA-04 | Its arm with a core is run in H1 of the over-the-air document |
| S8.1 | [Bind workloads to distinct GPU instances, `mig_bridge`](DEVELOPMENT_DIGITAL_TWIN.md#s8-1) | Twin | T6 | I-13, DT-31 | |
| S8.2 | [Compare isolation, capacity and shared-host effects, `gb300_controls`](DEVELOPMENT_DIGITAL_TWIN.md#s8-2) | Twin | T6 | I-13, DT-32 | |
| S9.1 | [Freeze the study before held-out execution, `study_protocol`](DEVELOPMENT_DIGITAL_TWIN.md#s9-1) | Twin | T9 | I-01, I-15, DT-41, DT-45, OTA-16 | Again in H4 of the over-the-air document |
| S9.2 | [Reduce events to service and quality outcomes, `study_metrics`](DEVELOPMENT_DIGITAL_TWIN.md#s9-2) | Twin | T9 | I-17, DT-42, DT-49, OTA-18 | Again in H4 of the over-the-air document |
| S9.3 | [Independently rebuild each claim, `release_evidence`](DEVELOPMENT_DIGITAL_TWIN.md#s9-3) | Twin | T9 | I-01, I-17, DT-43, DT-51, OTA-20 | Again in H4 of the over-the-air document |
| S9.4 | [Run the frozen campaign on the three placements, `study_campaign`](DEVELOPMENT_DIGITAL_TWIN.md#s9-4) | Twin | T9 | I-15, I-16, DT-44, DT-47, DT-48, OTA-16, OTA-17 | Again in H4 of the over-the-air document |
| S9.5 | [Analyze every run and draw the figures of the paper, `paper_figures`](DEVELOPMENT_DIGITAL_TWIN.md#s9-5) | Twin | T9 | I-17, DT-50, DT-51, OTA-20 | Again in H4 of the over-the-air document |
| S10.1 | [Export and lower the frozen pipeline, `core_export`](DEVELOPMENT_DIGITAL_TWIN.md#s10-1) | Twin | T5 | DT-24 | |
| S10.2 | [Run sensing as a module of the Framework PUSCH pipeline, `framework_pusch`](DEVELOPMENT_DIGITAL_TWIN.md#s10-2) | Twin | T5 | I-10, DT-25 | |
| S10.3 | [Compare the two receivers on the same episodes, `receiver_parity`](DEVELOPMENT_DIGITAL_TWIN.md#s10-3) | Twin | T5 | I-10, DT-27, DT-33, DT-47 | |
| S10.4 | [Carry the Framework host across the three placements, `framework_placements`](DEVELOPMENT_DIGITAL_TWIN.md#s10-4) | Twin | T5 | DT-28, DT-33, DT-36, DT-47 | Rows in T6 and T7 |
| S11.1 | [Swap the host and prove it without project code, `aerial_ocudu_baseline`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-1) | Over the air | H3 | OTA-08, OTA-09, OTA-13 | |
| S11.2 | [Consume the L1's estimates as a dApp, `e3_dapp`](DEVELOPMENT_DIGITAL_TWIN.md#s11-2) | Twin | T5 | DT-23, DT-33, OTA-11 | Live in H3 of the over-the-air document |
| S11.3 | [Capture labeled over-the-air episodes, `ota_capture`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-3) | Over the air | H3 | OTA-12 | |
| S11.4 | [Compare with cuSense and carry traffic, `cusense_comparison`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-4) | Over the air | H4 | OTA-15, OTA-19 | |
| S11.5 | [Declare what can move over the air, `ota_ledger`](DEVELOPMENT_DIGITAL_TWIN.md#s11-5) | Twin | T2 | DT-05 | |
| S11.6 | [Record the equipment and confirm the ledger, `ota_inventory`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-6) | Over the air | H0 | OTA-01 | |
| S11.7 | [Run Aerial's L1 on the bench and replay the twin through it, `acar_bench`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-7) | Over the air | H2 | OTA-07 | |
| S11.8 | [Load the L1 with emulated radios and UEs, `acar_rusim`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-8) | Over the air | H2 | OTA-08 | |
| S11.9 | [Attach each kind of UE and record what it lets the sensor see, `ota_ues`](DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#s11-9) | Over the air | H3 | OTA-10 | |

Added on 2026-12-07: S0.4, S4.7, S6.14, S6.15, S9.4, S9.5, S10.4 and S11.5 in the twin document, and S11.6 to S11.9 in the over-the-air document. S6.10, the software UE, is optional for paper 1 and its card is in the over-the-air document, where it is built by default. No ID of the plan of 2026-12-01 was changed or reused. Refined on 2026-12-08: the twin document and the over-the-air document each gained an implementation index, the order of their work, and the column Index above names the indexes that hold each ticket. No ID was changed. Split on 2026-12-09: the workshop paper was cut out of the twin document as a document of its own, with the implementation index I-01 to I-17. Its steps are lean passes of 20 tickets, whose cards stay where they were, each with a bullet of that date that names its pass and what the card keeps. No card moved, no line of a card was changed and no ID was reused. Refined the same day, on the answers to the decisions of that document: its two steps on the Framework became one, the scheduled gNB at both cells and the receiver's context of H3 became required steps of it, and the column Index above names them. The count of its steps and of its tickets is unchanged, and the bullets of that date on eleven cards were rewritten in place.
