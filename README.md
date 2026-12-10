# Lightspeed: An Inline CUDA PHY Ladder for Receiver-Conditioned ISAC from Ray-Traced Channels to Over-the-Air 5G

**Index terms:** OCUDU, Sionna RT, DeepSig, Aerial. **Repository:** `lightspeed-cuda-isac`.

Receiver-aware integrated sensing and communication on CUDA-accelerated OCUDU. The first lab result is a reproducible CPU/GPU PUSCH decode on DGX Spark. The first project demonstration adds a second MPS client that runs a cuSense-like pipeline on that receiver's own channel estimate, with a live KPI page. The publication study compares receiver stages, PHY channels, radar and AI estimators, functional splits, memory paths and three hardware deployments under matched communication load. The same sensing core is then run on Aerial Framework and, over the air, on Aerial-OCUDU.

![The live page of a deployment on one DGX Spark](docs/demo/live_gui_concurrent.png)

The page of the demonstration as the accepted deployment showed it on 2026-12-01: the CUDA PUSCH receiver and the native sensing core as two MPS clients on one GB10, a presence decision 1,764.6 us in the median after the first sample of its window, that latency split into air time, RAN and ISAC, and the directory of this repository behind every stage. [How to show it](#live-page-of-a-deployment-sprint-45-accepted) | [what the picture is](#sprint-45-accepted) | [the page](docs/interfaces/LIVE_GUI.md)

## Run the demonstration

Three scripts at the top of the checkout wrap the targets of the Makefile that build, deploy and end the demonstration on a DGX Spark. They are the shortest way from a clone to the page above.

```bash
git clone https://github.com/rcbarke/lightspeed-cuda-isac.git
cd lightspeed-cuda-isac
./build-demo.sh            # once per checkout: builds what is missing and skips what is there
./start-demo.sh remote     # deploys in the background, prints the SSH tunnel and the address of the page (or: local)
./stop-demo.sh             # the visit in flight ends, the deployment closes and names its evidence
```

`build-demo.sh` creates the `isac` environment, fetches the pinned sources and builds the patched CUDA receiver, its adapter and the native sensing core. On a checkout that is built it changes nothing, and `--force` builds the adapter and the core again. `start-demo.sh remote` is for a browser on a second machine, `start-demo.sh local` for one on the desktop of the Spark. A deployment also replays three recorded inputs that no build makes: the accepted Sprint 3.6 run with its TensorRT engine, the Sprint 3.5 run with the frozen model, and the episode set. The scripts run no gate: `build-demo.sh` says whether the inputs are on the host and which gates measure them. [Options, and what each script wraps](#build-start-and-stop-the-demonstration)

**Start with the plan, which is four documents.** [docs/dev/DEVELOPMENT_DEMO.md](docs/dev/DEVELOPMENT_DEMO.md) is the record of the demonstration, Sprints 0 to 4.5: every sprint's component contract, isolated test, integration prerequisites and acceptance evidence, and the rules that every ticket follows. [docs/dev/DEVELOPMENT_INFOCOM_WS.md](docs/dev/DEVELOPMENT_INFOCOM_WS.md) is the work in hand since 2026-12-09: a six-page workshop paper cut out of paper 1, protocol W, in the steps I-01 to I-17. Each step is a lean pass of tickets whose cards stay in the twin document, and each has one gate, `make accept-i<NN>`. [docs/dev/DEVELOPMENT_DIGITAL_TWIN.md](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md) is the digital twin study of paper 1, in the order of its work, on one Spark, then the GB300, then two Sparks: it is paused at DT-02 and resumes at DT-03 when the workshop paper is submitted. [docs/dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md](docs/dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md) carries the same sensing core to Aerial's L1 and over the air for paper 2. [Where every ticket is](docs/dev/DEVELOPMENT.md#every-ticket)

## CURRENT STATUS

As of 2026-12-01 (UTC), **Sprint 0 (install and verify), Sprint 1 (native Release build and the DeepSig Table II row) and Sprint 2 (a known uplink waveform through a traced channel and the native receiver, decoded by the host and the CUDA PUSCH processor to the original transport block) are accepted on one DGX Spark.** **Sprint 3.1 (the first observer: pilot least squares, the stage O2, exported from the grid that both PUSCH processors decode, with every decode unchanged) is accepted on the same Spark.** **Sprint 3.2 (the observation ring between the receiver and a sensor process, and the timed path without a checksum) is accepted on the same Spark: the tap takes 11.0 us in the mean, against 1,472 us with every digest.** **Sprint 3.3 (the radar cube, the delay-Doppler view and the causal features on the records of the ring, with the known return of the reference pair) is accepted on the same Spark: the return lies at delay bin 3 and Doppler bin -2, within one resolvable bin of its geometry and 22.3 dB above the median of its view, and the features agree bit for bit from the recorded ring and from a live ring.** **Sprint 3.4 (one linear presence head on those features, trained on receiver-derived records of the demonstration set, frozen as an artifact of two files and scored in a second process) is accepted on the same Spark: 32,640 decodes of 340 traced pairs gave 680 windows, the frozen head scores the 20 held-out windows on the GB10 and offline within 9.5e-07 of a logit, and every target-present window of the set scores above every target-absent one.** **Sprint 5.2 (the receiver's own CUDA channel estimate, the stage O3, exported through one receiver patch of 137 lines and no kernel) is accepted on the same Spark: 448 decodes of the patched receiver equal those of the unpatched build, and 128 exported estimates agree with the matched estimator on the stage O2 at an NMSE of 2.2e-09.** **Sprint 3.5 (the cuSense-like branch on that estimate: a background template and a z-score fitted on the training trajectories, a location map with a presence logit, one frozen artifact of four files per input entry) is accepted on the same Spark: both models separate presence on the held-out episodes, and the position of the target does not yet carry over to trajectories the model did not see.** **Sprint 3.6 (that branch lowered into the native sensing core: two CUDA kernels and a TensorRT engine in a sensor process without an interpreter) is accepted on the same Spark: on the 160 held-out windows it gives the decisions of the reference with a logit within 3.8e-06, and with the sensor alone on the GB10 a window takes 130 us in the median from its last record to its decision, against 624 us for the Python reference on the same records.** **Sprint 4.1 (the receiver and the sensor as two processes and two clients of one MPS server on one GPU, the receiver paced on absolute release times) is accepted on the same Spark: beside the receiver the native sensor takes 142.7 us in the median from the last record of a window to its decision, against 139.8 to 142.7 us alone, the PUSCH service time of the receiver does not move beyond the scatter between runs, and the cold first decode of a receiver is kept out of every schedule and every statistic.** **Sprint 4.2 (the scorecard of the demonstration: the releases, completions and decisions of that run joined offline to evaluator-only truth, every opportunity counted once with its denominator, and a second reduction from the raw files) is accepted on the same Spark: the 12,480 releases and the 3,440 declared windows of the 16 launches of that run each end in exactly one state, two reductions that share no code agree on 1,355 integer counts, and a window of the cuSense-like branch takes 1,760.5 us in the median from its first contributing sample to its decision, of which 1,354.4 us are its acquisition.** **Sprint 4.3 (the deployment of the demonstration: one runner on one ordered list of eight scenarios in two operations, `continuous`, the default, which loops and is what is shown, and `test`, which runs every scenario once and says of each whether it functions) is accepted on the same Spark: the pass ran the eight scenarios once and each functions, the loops then ran 32 visits in four loops with three wraps from the last scenario to the first, every visit was launched from the specification of the accepted Sprint 4.1 gate, reduced by the scorecard of Sprint 4.2 and counted again from its raw files, and both deployments are replayed without hardware.** What is accepted is the build of the ticket, on validation entries under the proposed service levels: nothing is graded, and in the accepted run the KPI check of a scenario was reported as not built. **Sprint 4.4 (the KPI stream of a deployment: an aggregator process off the GPU that follows a deployment in both operations and appends one `kpi/v1` record per half second, and the check `kpi` of every visit against its scorecard) is accepted on the same Spark: 7 of 7 cases and 18 of 18 checks, and the live stream, its replay and the scorecard hold the same counts for each of 80 visits. In the graded loops a cuSense-like window takes 1,764.2 us in the median from its first sample to its decision: 1,425.8 us of air time, 187.0 us in the PUSCH chain, 10.4 us of transport and 140.7 us of sensing.** **Sprint 4.5 (the live page of a deployment: one static page, labeled by what this repository built, and a page server off the GPU that reads the KPI stream and no file that a timed process writes) is accepted on the same Spark: 8 of 8 cases and 22 of 22 checks, with a browser on a second machine attached to the pass and to the loops. The frames that the server sent are those that the stream gives again, the server used 0.46 percent of one CPU outside the PHY CPU set, and with the page attached a cuSense-like window takes 1,764.6 us in the median from its first sample to its decision, against 1,764.2 us in the accepted Sprint 4.4 run without it.** Development paused here for peer review of what is built and restarts with the digital twin study. The plan was split into three documents on 2026-12-07. The tickets after S4.5 are specified and not yet implemented, and the first of them is S4.7, a guard that keeps this demonstration deployable while the study is built. S4.6 is performed at the paper-writing stage of each paper: until then the service levels of the demonstration keep the status `proposed`, nothing is graded, and S4.3 stays open for its graded showing on the held-out episodes. One requirement was added on 2026-11-21: no checksum runs in a timed path. The plan was audited on 2026-11-20 against the evaluation plan of that date, and again for the code level of every ticket: sensing that is timed runs in a native core of CUDA kernels and TensorRT engines, and the demonstration shows that latency. [Order of the work](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#choose-a-sprint) | [requirements table](docs/dev/DEVELOPMENT_DEMO.md#requirements-and-where-they-are-built) | [code level of every ticket](docs/dev/DEVELOPMENT_DEMO.md#code-level-of-every-ticket) | [where every ticket is](docs/dev/DEVELOPMENT.md#every-ticket)

As of 2026-12-09 (UTC), **Sprint 4.7 (the guard of the accepted demonstration, first sprint of the digital twin study) is accepted on the Spark, and with it stage T0.** `make accept-s4.7` passed on `spark-ecf8` at commit `61be9a3`. One record, `experiments/demo/baseline.json`, now defines what Sprints 0 to 4.5 and 5.2 accepted, and one command says whether a tree still deploys it. The unit suite is two suites: `make test` runs the twin suite with every patch, 11 s on the Spark, and `make test-demo` runs the tests of the demonstration, 25 min on the Spark, at the end of a stage and when the guard says that they are owed. Nothing that a deployment runs changed. The next sprint is S5.1, the first of stage T1. [Sprint 4.7, accepted](#sprint-47-accepted)

As of 2026-12-09 (UTC), **Sprint 5.1 (the DU of the pinned source in place of the staged harness, the first sprint of stage T1 and implementation index DT-02) is accepted on the Spark as a build acceptance.** `make accept-s5.1` passed on `spark-ecf8` at commit `c9f3881`, in 4 min 55 s. With no UE and no core attached, the scheduler of the DU issued 8,400 grants in four launches. Every one is in `grants.jsonl` and `radio.jsonl` exactly once under a key of its own, through the wrap of the frame number. 5,175 known payloads decoded to their original bytes with the tap off and on, the 862 grants of the CRC failure fixture failed apart from them, and 68 estimates of the receiver on live allocations are the matched estimator's within the declared tolerances. Latency was recorded and not graded, and the demonstration deployed behind it as its record says. Since this sprint the gate of a ticket tests what its patch can have changed: the twin suite once, and the tests of the demonstration only for a file that a deployment runs. The next step is DT-03, Sprint 5.3. [Sprint 5.1, accepted](#sprint-51-accepted)

As of 2026-12-09 (UTC), **implementation index I-01 (the scaffold of the workshop paper: the lean gate, the draft of protocol W, the tables of the accepted environment and the preflight of a further host) is accepted on the Spark.** `make accept-i01` passed on `spark-ecf8` at commit `a1f4703`, run `i01-spark-ecf8-20261209T231750Z`, in seconds and without a lock of the host, a build, a deployment or the demonstration suite. The draft of protocol W validates with 73 planned cells in eleven families and 50 pairs that each differ in one key. Six tables were read from the runs of record of Sprints 1.2, 3.2, 3.5, 3.6, 4.3 and 4.4, 200 numbers that each carry their run, their file and its hash, under the label `accepted demonstration, build acceptance`: they validate the environment of the paper and grade nothing. Every step of that paper now has one gate, `make accept-i<NN>`, and one quick check, `make check-i<NN>`. A coding agent runs the unit modules of its step alone, and both suites and every gate run on the Spark or in the hosted workflow: [which tests run where](docs/dev/TESTING.md). The next step is I-02, the second cell. [Plan](docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-01), [records](experiments/infocom_ws/README.md)

As of 2026-12-10 (UTC), **implementation index I-02 (the second cell on the staged harness: the record `cell-profile/v1` for both cells and `ota_100mhz`, 273 blocks at 30 kHz) is accepted on the Spark as a build acceptance.** `make accept-i02` passed on `spark-ecf8` at commit `51aebbf`, run `i02-spark-ecf8-20261210T004933Z`, in 4 min 47 s: 52 unit cases, 11 of 11 cases and 30 of 30 checks, hardware gate closed. The two cells differ in bandwidth and in nothing else. The gate wrote no stage of its own: it ran the accepted drivers of Sprints 2.1, 2.2, 2.3, 2.4, 3.1 and 5.2 at the new cell, and all six closed. 254 of 254 decodes returned the original bytes, 127 on the host path and 127 on the resident CUDA path, and the receiver patch of Sprint 5.2 exports the stage O3 at 273 blocks, which had been left open: flat, varying and noisy estimates agree with the matched estimator at an NMSE of 0, 5.72e-10 and 4.30e-9. Recorded and not graded, on a host that is not tuned: a PUSCH service time of 1,027 us in the mean on the host path and 230 us on the resident path at 273 blocks and four receive ports, and the Table II row at 100 MHz with 200 of 200 decodes on both paths, 964.8 us and 296.3 us against the 980.3 us and 245.2 us of the paper. Two quick checks failed first, in minutes and on one check each, on what an accepted binary does at a width it had never run at, and neither correction edited a frozen file: [which tests run where](docs/dev/TESTING.md). The next step is I-03, the research sets, whose budget is reviewed before a set is traced. [Plan](docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-02), [cell profile](docs/interfaces/CELL_PROFILE.md)

As of 2026-12-10 (UTC), **implementation index I-03 (the research sets of the workshop paper, their groups, their windows and the join of the stages) is accepted on the Spark as a build acceptance, and with it stage W1 ends.** `make accept-i03` passed on `spark-ecf8` at commit `1b150df`, run `i03-spark-ecf8-20261210T125139Z`, in about a minute and a half: 64 unit cases with none skipped, 5 of 5 cases and 20 of 20 checks, hardware gate closed. Six sets were traced with the exporter that Sprint 2.2 accepted, in the room of the demonstration, on one list of 20 trajectories and at both cells: on the PUSCH schedule, on the SRS occasion and on the slots of the six further sources. They hold 2,300 matched pairs and 111,808 opportunities in 292.13 GB, with the noise at 10, 20 and 30 dB, three clutter states and the groups `training`, `validation`, `held_out` and `reserve`. The step ran in three parts, because its input takes hours and a gate does not: a quick check that traced a probe of every set and wrote the budget, in under three minutes; the trace itself, outside any gate and under the recorded approval of that budget, about 4.2 h with three sets at a time on the CPU; and the gate, which computed the SHA-256 of all 9,200 files again in 67 s and wrote the index, the split, 33,152 windows of the two open groups and the coverage of each stage. Both chains on PUSCH have 1,152 eligible validation negatives and the delay-Doppler chain on SRS has 512, which resolve the false-alarm target of 0.01. The released SRS chain, with 128 intervals, and each further source, with 144 windows, resolve 0.039 and 0.035 and are reported at those targets. Nothing is graded. The patch added modules and edited no file of the accepted exporter, so the gate took no lock of the host, built nothing, deployed nothing and did not run the demonstration suite: [which tests run where](docs/dev/TESTING.md). The twin suite, `make test`, is owed once now that the stage has ended. The next steps are I-04 and I-05, and I-06, I-07 and I-09, which replay these sets. [Plan](docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-03), [research sets](docs/interfaces/RESEARCH_SETS.md)

As of 2026-12-10 (UTC), **implementation index I-04 (the sensor beside the scheduled gNB: the ring and the timed path on the DU of Sprint 5.1, a pass of Sprint 5.3) is accepted on the Spark as a build acceptance.** `make accept-i04` passed on `spark-ecf8` at commit `c0f19c9`, run `i04-spark-ecf8-20261210T162852Z`, in 3 min 36 s: 28 unit cases of the step with none skipped, 9 of 9 cases and 39 of 39 checks, hardware gate closed. `du_gnb`, the gNB of the pinned source as Sprint 5.1 accepted it, now publishes the receiver's estimate of every admitted grant to the observation ring while it runs, in the timed mode without a digest, through an observer pool that gives every open capture a credit. Three arms ran on 3,000 scheduled grants each at `demo_20mhz`, all under one MPS daemon: with the tap off, with `obs_tail` reading the ring, and with `sense_host` as the second MPS client. Every offered grant is in both record files exactly once in each arm, and the known payloads decode to their bytes with the tap off and on. **Every admitted member has its record**: 2,147 of 2,147 and 2,236 of 2,236, where the one capture at a time of Sprint 5.1 had left 3 and 5 percent without an estimate; at most two captures were open at once and three records held, of 8 credits, and every credit came back. `sense_host` left 249 decisions for 249 complete windows, one each. They carry the label `load_only` and are in no sensing count, because the DU replays stimulus classes and no episode; each ends as `invalid` by the valid share of the model, since the scheduled region covers 63 percent of the frame, with ingest, kernels and engine run and timed. Recorded and not graded, tap off, capture only and concurrent: from the grid of a slot to its result 236.3, 248.6 and 248.3 us in the median and 696.4, 717.5 and 712.9 us at the 99th percentile; the tap inside the decode 4.7 us and the publication 4.9 us in the median; the sensor 141.6 us in the median and 243.6 us at the 99th percentile from the notification of the last record of a window. The numbers are of one launch of about five seconds per arm and of a DU behind the dummy radio unit, whose lower PHY does not execute. The patch added files to a native tree, so the gate rebuilt both adapters and the DU and ran the guard's checks `built` and `deployed`, which found the tools and the 16 visits of the demonstration as the baseline holds them; it did not run the demonstration suite, which stays owed until stage W2 ends: [which tests run where](docs/dev/TESTING.md). The next steps are I-05, the sharing controls, and I-11, which launches these arms with them at both cells. [Plan](docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-04), [the sensor beside the scheduled gNB](docs/interfaces/DU_SENSING.md)

As of 2026-12-10 (UTC), **implementation index I-05 (the sharing controls with forced overlap on the staged harness, a pass of Sprint 5.5) is accepted on the Spark as a build acceptance, by decision, on a run whose own lines all passed.** `make accept-i05` ran on `spark-ecf8` at commit `33d3100`, run `i05-spark-ecf8-20261210T194045Z`: 63 unit cases of the step with none skipped, 12 of 12 cases and 34 of 34 checks, hardware gate closed, the sensing core rebuilt, and the guard's checks `built` and `deployed` with the demonstration as the baseline holds it. The last line of that gate reads `NOT ACCEPTED`, for one test of the demonstration suite, which the gate ran for a file of another patch. The test pins a count of its own tree, fails since I-02 added three grant records, and is deferred; and the gate of a step no longer runs that suite unless it is asked to, as `make accept-i<NN>-d`: [which tests run where](docs/dev/TESTING.md). The step sets five sharing entries on the sensor's client and never on the receiver, through the MPS control interface, and reads each back before the sensor and before the receiver start. An entry that does not read back is a blocked cell with what the control answered, and nothing runs under a default in its place. `sense_overlap`, the sensor process of the study, is `sense_host` with two factors that force the two clients to overlap, in new files of the sensing core: `window_phase`, by which a window ends at the first slot of an uplink burst in place of the last, and `sensor_load`, by which the plan is submitted more than once per window. Four entries ran, each cell from a daemon that was ended and started again: `mps_default`, `mps_priority`, `mps_thread_pct`, under which the context of the sensor saw 24 of 48 multiprocessors, and `time_slicing`. **`mps_static_sm` is blocked on this host**: the control of the driver 580.178.04 does not know the option of static partitioning. **The overlap is measured, and each factor alone gives none**: 0 of 112 submissions met a decode with a window at the first slot of a burst, and 0 of 512 with four submissions behind the burst. Together, 202 of 448 submissions met a decode under `mps_default`, 186 under `mps_priority`, 199 under `mps_thread_pct`, and 379 of 436 without a daemon, so four of the ten executed cells are contention cells. Every released grid of the 30 arms with a receiver decoded to the bytes of its transport block, 11,517 of 11,517. Recorded and not graded, in the contention cell, the PUSCH service time beside the sensor in the median and at the 99th percentile, against the arm with the tap off: 178.9 and 206.3 against 183.2 and 196.4 us under `mps_default`, and 287.8 and 808.0 against 180.6 and 462.0 us without a daemon, with 3 of 384 releases skipped. These are single launches of 384 releases and state no cost of an entry: the quick check of the same hour measured 15 of 56 submissions in a cell where the gate measured none. I-11 launches the same cells on the gNB of record, at both cells. The step's own part of the gate took 7 min 39 s, and the suite 26 min 5 s. [Plan](docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-05), [the sharing controls with forced overlap](docs/interfaces/GPU_SHARING.md#accepted-run)

### Sprint 0 acceptance

`make accept-s0 BACKENDS="cpu cuda"` ran every Sprint 0 gate on the Spark at commit `49b6092` and ended with `Sprint 0: ACCEPTED on this host, including simulation on cpu cuda`. The run ID is `s0-spark-ecf8-20261119T222041Z`. Later commits to the documentation and the hosted workflow do not change gated code.

| Gate | Result | What it showed |
|---|---|---|
| Committed tree | Pass | The evidence came from a clean checkout |
| S0.1 environment | Pass | Isolated `isac` venv, project installed editable from this checkout, `pip check` clean |
| S0.2 sources | Pass | Three Git submodules pristine at the commits in `ext/lock.json` |
| S0.2 simulation on CPU | Pass | Sionna PHY on the CPU and Sionna RT through LLVM 20.1 |
| S0.2 simulation on CUDA | Pass | Sionna PHY on the GB10 and Sionna RT through CUDA with OptiX |
| S0.3 replay | Pass | Four scheduled updates: one on time, one late, one dropped, one missing. Three output files byte-identical on repeat |
| Unit suite | Pass | 64 tests ran, none skipped |

Two numerical results back the simulation rows. The probe traces a 20 m line-of-sight link at 3.5 GHz and compares it with the free-space answer. On both backends the gain agreed within a relative 1.7e-7 (limit 1e-4). The delay agreed within 0.0022 ns on the CPU and 0.0020 ns on CUDA (limit 0.05 ns). Every installed Sionna file equals the pinned source tree: 205 files for Sionna and 10,439 for Sionna RT.

The replay fixture has the same SHA-256 digests on the Spark (aarch64) and on an x86_64 host. `tests/test_replay.py` records them, so `make check` proves the match on any host.

### Sprint 1.1 acceptance

`make accept-s1.1 BACKENDS="cpu cuda"` ran every Sprint 1.1 gate on the same Spark at commit `cb9451e` and ended with `Sprint 1.1: ACCEPTED on this DGX Spark.` The run ID is `s11-spark-ecf8-20261120T011024Z`. All 20 gate lines passed. Later commits to the documentation do not change gated code.

| Gate | Result | What it showed |
|---|---|---|
| Committed tree and unit suite | Pass | The evidence came from a clean checkout. 103 tests ran, none skipped |
| OCUDU source | Pass | Pristine at `27e84cb3` before the build. Still at the pin, with no new file, after it |
| Native build | Pass | Full Release build of the default target, out of tree in `build/ocudu-spark` |
| Reference platform and toolchain | Pass | aarch64, NVIDIA GB10, compute capability 12.1. `nvcc` emits `sm_121` and the host compiler accepts `-mcpu=neoverse-v2` |
| Build configuration | Pass | `CMAKE_BUILD_TYPE=Release`, `ENABLE_CUDA=ON`, `CUDA_ACCEL_FOUND=TRUE`, `BUILD_TESTING=ON`, `CMAKE_CUDA_ARCHITECTURES=121`, `MCPU=neoverse-v2` |
| CUDA compilation | Pass | 18 kernel sources of 30 CUDA sources compiled for `sm_121` by `nvcc` 13.5.37 with GCC 13.3.0. Device code is linked into `pusch_e2e_pipeline_test` and `gnb` |
| Executables | Pass | Both resolve inside `isac/bin`. `gnb --version` prints `OCUDU 5G gNB version 26.04.0 (27e84cb3da)`. The PUSCH test lists the resident, device-grid and output-buffer options |
| Environment reports | Pass | The build receipt matches both executables, alone and together with the Sionna CPU and CUDA probes from one interpreter |

The receipt identifies the build products by SHA-256. Their first twelve digits are `0815f3a2dfdc` for `gnb`, `e49b2b81e28a` for `pusch_e2e_pipeline_test` and `4b4a39e38a9c` for `libocudu_phy_cuda.a`.

The gate also compares the host with the environment DeepSig measured. CPU cores, the high-capacity CPU set 5-9,15-19, the `performance` governor, GCC 13.3 and Ubuntu 24.04 match. Three differences are recorded and do not fail the gate: CUDA toolkit 13.5.37 against 13.0.88, GPU driver 580.178.04 against 580.95.05, and OCUDU `nvcuda_accel_02` at `27e84cb3` against `wg/nvcuda_accel_01` at `3c89cdee`.

Two earlier runs on the same host, `s11-spark-ecf8-20261120T002657Z` and `s11-spark-ecf8-20261120T004837Z`, stopped in the configure step because OCUDU's development libraries were not installed. The builder now installs the missing ones before it configures. [Record](docs/dev/NATIVE_BASELINE.md)

### Sprint 1.2 acceptance

`make accept-s1.2` ran every Sprint 1.2 gate on the same Spark at commit `e770a28` (recorded by the run as `ea7bb43` before a message-only history rewrite, same tree) and ended with `Sprint 1.2: ACCEPTED on this DGX Spark.` and `Sprint 1: ACCEPTED on this DGX Spark`. The run ID is `s12-spark-ecf8-20261120T144154Z`. All 27 gate lines passed. The gate measured the executables that Sprint 1.1 accepted, with nothing rebuilt in between.

| Gate | Result | What it showed |
|---|---|---|
| Committed tree and unit suite | Pass | The evidence came from a clean checkout. 121 tests ran, none skipped |
| Build identity | Pass | Both executables in `isac/bin` match the receipt of the accepted run `s11-spark-ecf8-20261120T011024Z`. The source is still at `27e84cb3` after the runs |
| Device and CPU set | Pass | The process could see only the GB10, selected by UUID, and ran under `taskset -c 5-9,15-19` |
| Workload | Pass | The Table II 20 MHz one-layer row: 51 PRB, MCS 27 (qam256), 1 layer, 1 RX port, TBS 54296 bits, 200 measured frames after 5 warmup, direct-managed grid, pinned output |
| CPU and GPU decodes | Pass | 200 of 200 CRC passes on each path |
| Decoded bytes | Pass | 0 CRC disagreements, 0 byte mismatches, 0 output guard failures |
| Completed CUDA work | Pass | Resident timing, producer-owned device grid and immutable snapshot on 200 of 200 frames. The LDPC decode stage took 120.5 us by CUDA events |
| Service times | Pass | Measured and finite: CPU 397.2 us mean (123.0 to 997.0), GPU 239.6 us mean (213.0 to 327.0) |
| Four-RX smoke | Pass | 20 of 20 on each path with no differing byte. CPU 240.5 us mean, GPU 167.9 us mean |

Correctness equals the published row: a 54.3 kb transport block, 200 of 200 decoded frames on each path and no differing byte. The SINR the two paths report differs by less than 0.01 dB, where the paper states 0.02 dB or less.

Timing is recorded and not graded. The paper reports 334.0 us on the CPU, 183.9 us on the GPU and 1.82x. This run measured 397.2 us (+19 percent), 239.6 us (+30 percent) and 1.66x. The GPU value repeats: an attempt 14 minutes earlier measured 237.2 us. The CPU value does not: that attempt measured 448.9 us, and single frames range from 123 to 1177 us. Most of the GPU difference follows the SINR, which the paper does not state. At the 30 dB used here the decoders need about two LDPC iterations per frame. A hand-run probe at 40 dB, not archived, needed one and measured 198.9 us on the GPU. The run also differs from the paper's in the OCUDU revision, the CUDA toolkit and the driver, and a desktop session with a browser was open.

The timing was accepted on 2026-11-20 as comparable to the paper for bring-up. System tuning is deferred until the project features are implemented. The values are a record of this host and not a reproduction of the published latencies.

An earlier attempt, `s12-spark-ecf8-20261120T142736Z`, measured the same files on an uncommitted tree to test the gate before the commit. Its 26 other gates passed and it was not accepted for that reason alone. [Record](docs/dev/NATIVE_BASELINE.md)

### Sprint 2.1 acceptance

`make accept-s2.1` ran every Sprint 2.1 gate on the same Spark at commit `e092623` and ended with `Sprint 2.1: ACCEPTED on this DGX Spark.` The run ID is `s21-spark-ecf8-20261120T223232Z`. All 48 gate lines passed. The gate used the build that Sprint 1.1 accepted, with nothing of OCUDU rebuilt, and finished on the CPU in under half a minute.

Sprint 2.1 exports one legal uplink grant and its transmit reference. `src/ocudu_cuda_isac/episodes/grant.py` validates a `pusch-grant/v1` record, derives the transport block size, the resource elements in mapping order and the DM-RS reference symbols, and keeps them with the transmit grid in a checksummed store entry. The grant's DM-RS is registered as the first sensing source, `pusch_dmrs`. A thin native adapter builds the transmit grid with the transmit chain of the pinned `pusch_e2e_pipeline_test`, out of tree and against the build that Sprint 1.1 accepted. [Record, coordinates, store and alignment](docs/interfaces/GRANT.md)

`make accept-s2.1` feeds the same known transport block to both transmit references, the pinned OCUDU chain and Sionna NR, and compares them on three grants: the two-block unit fixture inside a larger carrier, the demonstration profile (51 blocks, four receive ports) and the PDU of the Table II row.

| Gate | Result | What it showed |
|---|---|---|
| Committed tree and unit suite | Pass | The evidence came from a clean checkout. 185 tests ran, none skipped. The card's unit command ran on its own: 36 tests |
| References | Pass | The pinned Sionna 2.2.0 on the CPU and the Sprint 1.1 build, verified from one interpreter. The OCUDU source is still at `27e84cb3` after the runs |
| Adapter | Pass | `grant_fixture` built out of tree with the compile flags and the link line of the accepted `pusch_e2e_pipeline_test`: GCC 13.3.0, `-mcpu=neoverse-v2`, `ENABLE_CUDA`, 50 OCUDU archives, no compiler warning. Its receipt binds the executable `7a0e1c8ec1a0` to its sources and to the OCUDU build |
| Transport block and coding | Pass | 384, 9,736 and 54,296 bits in the record, in OCUDU and in Sionna. The same modulation, base graph and code block count |
| Resource elements | Pass | 312, 7,956 and 7,956 occupied elements in both grids, exactly the grant's data and pilot elements |
| Pilots and data symbols | Pass | 1,248 pilots equal their reference symbols and 14,976 data symbols of the two references agree, within the storage tolerance of the pinned grid. Largest difference 0.000757 for 16QAM and 0.00284 for 256QAM |
| Scale and phase | Pass | Data gain 1.00056 (16QAM) and 0.99914 (256QAM), pilot gain 1.00119, phase below 3 microradians. The limits are 0.5 percent and 1 mrad |
| Receiver check | Pass | The host PUSCH processor decoded each grid, without noise, to the original 48, 1,217 and 6,787 bytes, on one, four and one receive ports |
| Record | Pass | Three records archived and verified on reading. From the first, a second reader recovered pilot 0 at symbol 2, subcarrier 180, data symbol 0 and the block hash `76dccd9e2ed1`, the hash also with `sha256sum`. The same two commands gave the same answers by hand after the run |

One disagreement between the pinned test fixture and a true PUSCH was found and fixed. The test places the DM-RS sequence from the first block of the bandwidth part. PUSCH DM-RS starts at CRB 0. They coincide only when the bandwidth part starts at CRB 0, which is the only case the pinned test runs. The adapter uses CRB 0. The accepted run archives the difference: with the test's setting 19 of 24 pilots of the offset grant differ and the receiver's CRC fails. On the Table II grant both settings give the identical grid, and that grid equals the Sionna PUSCH grid. The transmit chain behind the Sprint 1.2 row therefore builds a legal PUSCH grid for that PDU.

Three properties of the pinned receiver were established in this sprint and are now rules in the cards of S2.2 to S3.1, S5.2, S5.5 and S6.9. [Precision of the stored grid](docs/interfaces/GRANT.md#precision-of-the-stored-grid) | [findings in the pinned source](docs/integration/OCUDU.md#findings-of-sprint-21)

- **Storage.** The resource grid stores complex bf16 on the host and on the device: eight significant bits per component. Every one of the 14,976 data symbols of the OCUDU grids equals the Sionna value rounded to that format. The 256QAM grid has a signal-to-quantization ratio of 56.1 dB. The same rule applied to values of arbitrary amplitude gives 55.6 dB at any signal level, which is the ceiling of a noiseless fixture at the receiver ingress.
- **Pilot amplitude.** Both pinned estimators are configured with a DM-RS amplitude of `10**(3/20)`, 0.998815 per component. The grid stores the pilot rounded to magnitude one per component. A pilot LS against the reference therefore reads a unity channel as 1.00119, the same on every pilot.
- **Receive ports.** A PUSCH PDU must list its receive ports as 0 to N-1 in order, because the pinned host demodulator reads the grid by list position. The grant record refuses any other list.

The archived records are portable. A rehearsal on an x86_64 host, with a CPU-only build of the pinned OCUDU source, produced the same bytes as the Spark for all three grants: the grant, the transport block, the indices, the reference symbols and both grids. The gate prints that comparison and does not grade it.

### Sprint 2.2 acceptance

`make accept-s2.2` ran every Sprint 2.2 gate on the same Spark at commit `e1db1df` and ended with `Sprint 2.2: ACCEPTED on this DGX Spark.` The run ID is `s22-spark-ecf8-20261121T004433Z`. All 35 gate lines passed, none failed and none was skipped. The gate took the grant record from the accepted Sprint 2.1 run, used the build that Sprint 1.1 accepted with nothing of OCUDU rebuilt, and ran on the CPU.

Sprint 2.2 gives the receiver its channel. `src/ocudu_cuda_isac/episodes/schedule.py` is the uplink grant fixture of an episode: it places PUSCH opportunities on the uplink slots of the TDD pattern and gives every slot index one legal grant, the base grant for its own slot and the same record with another slot otherwise. `episode.py` stores a matched pair on that schedule: the channel without the target, the channel with it and one noise realization, on the subcarriers, symbol times and antenna order of the grant record. `rt_channel.py` traces both with the pinned Sionna RT, and `episode_set.py` cuts walking trajectories into the demonstration episode set. [Episodes, schedule, set and analytic check](docs/interfaces/EPISODE.md)

`make accept-s2.2` grades four cases: the diagnostic exporter, the grant fixture, the reference pair and a small episode set. The reference pair is a 1 m2 reflector 25 m off the midpoint of a 20 m link, moving outward at 2 m/s, on the demonstration grant over eight TDD periods.

| Gate | Result | What it showed |
|---|---|---|
| Committed tree and unit suite | Pass | The evidence came from a clean checkout. 223 tests ran, none skipped. The card's unit command ran on its own: 23 tests |
| References and adapter | Pass | The pinned Sionna and Sionna RT 2.2.0 on the CPU and the Sprint 1.1 build, verified from one interpreter. The fixture adapter was built again and is the executable `7a0e1c8ec1a0` that Sprint 2.1 accepted, with no compiler warning. All three sources are at their locked revisions after the runs |
| Diagnostic | Pass | The four-time, twelve-tone exporter wrote both cases. Its direct path has the free-space gain within 1.7e-07 and the delay within 0.002 ns of 66.900 ns. Its return has the excess delay and the Doppler shift of the geometry, 5.314 ns and -8.699 Hz. An axis test only |
| Grant schedule | Pass | 24 opportunities on the uplink slots 7 to 9 of `DDDDDDSUUU` over eight periods, six grants. From the record: subcarriers -9.18 to +9.15 MHz, DM-RS symbols 321.09 us apart, the next slot's first DM-RS 178.91 us later |
| Base grant | Pass | The grant of slot 7 equals the record that Sprint 2.1 archived, every file verified. Its transmit grid `a18b72ae9b9ea84f` is the waveform of slot 7 |
| Added slot grants | Pass | The adapter realized the grants of slots 8, 9, 17, 18 and 19. For each it echoed the PDU, the 7,956 occupied elements and the 612 pilots equal the record, the 7,344 data symbols equal those of slot 7 bit for bit, 442 to 461 pilots differ from slot 7, and the host PUSCH processor returned the original 1,217 bytes with a CRC pass. Five records archived |
| Stored pair | Pass | Read back with the standard library: complex64 `[24, 4, 1, 14, 612]`. The opportunities, symbol times and subcarrier offsets equal the grant schedule, and six of six grants are bound to an archived transmit grid |
| Solver agreement | Pass | Path phases evaluated at the real symbol times differ from `Paths.cfr` by 3.2e-05 at the snapshot and by 3.2e-05 on its uniform grid of 507 steps through the DM-RS symbol times |
| Direct path | Pass | Target absent: all 822,528 coefficients are within 1.7e-05 of the free-space path, gain 3.3986e-04 and delay 66.900 ns |
| Scattered path | Pass | Target present minus absent equals the bistatic radar return, computed from the geometry at each symbol time, within 9.3e-04 of its amplitude 2.6468e-06 at all 822,528 coordinates, receive order included |
| Phase at unequal intervals | Pass | The return advances by -0.08741 rad in 321.09 us, by -0.04853 rad in 178.91 us and by -1.36098 rad in 5 ms. Largest error 4.6e-04 rad over every port and pilot. The Doppler shift, -43.33 Hz, is negative for the receding target |
| Delay-Doppler on the pilot mask | Pass | Pilot LS of `Y = H X + W` on symbol 2 of eight slots 5 ms apart, static part removed: the peak is at 163.4 ns and -50.0 Hz, within one bin of 179.8 ns and -43.3 Hz, and 23.0 dB above the median of the map. Resolution 54.5 ns and 25.0 Hz |
| Power margins | Pass | Scattered to direct power per resource element -42.19 dB, radar equation -42.17 dB. That is 13.4 dB above the RMS rounding error of the receiver grid and 6.0 dB above its bound. Noise at -30 dB covers the rounding |
| Time evolution | Pass | The geometry is traced again at every slot start. Extrapolating the target's paths by their Doppler shift to the next opportunity, 0.5 and 4.0 ms ahead, differs from the paths traced there by at most 1.8e-03. 29.7 ms per snapshot |
| Refusals | Pass | The loader refused a copy of the accepted pair with one changed byte, with a missing array, with a partial write and with a swapped axis |
| Episode set | Pass | Five matched pairs in a room with the TR 38.901 human target, 30 opportunities, the set and every episode verified on reading. Whole trajectories were assigned before tracing: three training episodes, one validation and one held-out. 30 positions are labelled on the 50 by 34 grid. The shortest path of every target-absent case has the free-space delay, gain and per-element phase of the recorded array within 1.6e-07. Every opportunity of every target-present case has at least 13 scattered paths |
| Second reader | Pass | A separate process recovered H at opportunity 0, symbol 2, subcarrier 0, 1.7e-05 from the analytic value, and the two phase steps of the return. `sha256sum` gave the hash of `b_h.npy`, `744702180dddaea1`. Run by hand after the gate, the reader returned the coefficient of port 3 that the driver's reader had recovered, and `sha256sum` the same hash |

The receiver check of the five added grants was the open risk of this sprint, because the development host has no OCUDU build and rehearsed with a stand-in for the adapter. On the Spark the pinned transmit chain built each grid and the pinned host receiver decoded it. The five grids agree, on the first 16 digits of their SHA-256, with grids computed on the development host as the Sionna NR grid rounded to the storage format. The rounding rule of Sprint 2.1 therefore holds on 36,720 more data symbols and 3,060 more pilots.

The pair is portable. Its three arrays have the same SHA-256 on the Spark and on an x86_64 host with the same pinned packages: `a_h.npy` `8b7ef3971f4c7975`, `b_h.npy` `744702180dddaea1` and `w.npy` `2b5b46bb1051c23f`. The single-precision trace on the LLVM variant and the noise generator give the same bytes on both architectures. The gate prints that comparison as a NOTE and does not grade it. The room set was not compared byte for byte. Its agreement with `Paths.cfr` was 7.5e-05 on the Spark and 7.2e-05 on the x86_64 host, so some step of the room trace differs in its last bits between the two.

Three facts from this sprint are rules for the next tickets. [Details](docs/interfaces/EPISODE.md)

- **Slot grants.** Opportunities 5 ms apart alternate between slot 7 and slot 17 of the frame, and their DM-RS differ. One transmit grid per slot index is needed, and the accepted run archives all six.
- **Amplitude.** The stored channel is physical: the direct path of the reference pair has amplitude 3.4e-04 and the return 2.6e-06. The entry records the factor that gives the receiver grid unit signal power, 2,942.4 for the reference pair. Applying it is a requirement of S2.3 (decided 2026-11-20): `Y = g (sum(H X) + W)`. The pinned CUDA receiver keeps its estimates in 16-bit floats, whose normal range ends at 6.1e-05. Without the factor the return and the noise fall below that range and the return keeps about five significant bits. With it both keep ten or more.
- **Doppler across the band.** The return's phase advances by `2 pi nu (1 + f / f_c) dt`. Over 5 ms the band edges differ from the carrier by 3.6 mrad, which a check must allow for.

### Sprint 2.3 acceptance

`make accept-s2.3` ran every Sprint 2.3 gate on the same Spark at commit `d027aad` and ended with `Sprint 2.3: ACCEPTED on this DGX Spark.` The run ID is `s23-spark-ecf8-20261121T032401Z`. All 35 gate lines passed, none failed and none was skipped. The gate took the pair and the six grant grids from the accepted Sprint 2.2 run, used the build that Sprint 1.1 accepted with nothing of OCUDU rebuilt, and ran on the CPU in 52 s.

Sprint 2.3 puts the channel into the receiver's input. `native/ocudu_adapter/replay/` is the first native component of the project that touches the receiver grid: a host-free core with the arithmetic, the gain rules, the owned grids and the readback digest, and the tool `grid_apply`, which fills the pinned OCUDU resource grid through its writer and reads it back through its reader. For every opportunity it computes `Y = g (sum(H X) + W)` over the whole carrier grid in double precision, with the grid gain the entry records, 2,942.4 for the reference pair. `src/ocudu_cuda_isac/episodes/grid_apply.py` builds the plan the tool reads, binds every transmit grid by the hash the entry names and holds the reference of the arithmetic. [Channel application, plan, grid states and accepted run](docs/interfaces/GRID_APPLY.md)

`make accept-s2.3` grades five cases: the unit vectors, the six grant grids through a unity channel, the reference pair, a changed grant and the refusals.

| Gate | Result | What it showed |
|---|---|---|
| Committed tree and unit suite | Pass | The evidence came from a clean checkout. 274 tests ran, none skipped. The card's unit command ran on its own: 29 tests, which build the host-free core without OCUDU and compare its kernel with the Python reference by digest |
| References and adapter | Pass | The Sprint 1.1 build, verified from the project interpreter. The adapter was built again with `ENABLE_CUDA` and the flags of the pinned test: `grid_apply` `158644b5a177` beside `grant_fixture` `7a0e1c8ec1a0`, the executable Sprints 2.1 and 2.2 accepted. 19 adapter tests, no compiler warning. All three sources are at their locked revisions after the runs |
| Native unit cases | Pass | The 14 cases of the host-free core and the unit vectors through the pinned resource grid passed in the adapter build |
| Unit vectors | Pass | The two-transmit vector of Sprint 0.3 through the pinned grid gives `1+3j, 2-4j, 6.5, 14` with `g = 1` and exactly twice them with `g = 2`. A zero channel with the gain of the pair gives `g W`, rounded to the storage format |
| Unity | Pass | The six grant grids through a unity channel on four receive planes with zero noise and `g = 1`: every plane returns `x.npy` bit for bit, 8,568 values each, and storage changed none of 411,264 components. The gain is an override, recorded with its reason |
| Plan | Pass | Built from the verified entry: 48 opportunities of two realizations, six grants, each transmit grid bound by the hash the entry names. One gain, 1.1e-16 from `1 / sqrt(reference_power)` |
| Native run | Pass | 48 grids applied, written through the pinned writer, made ready, read back and released. Two owned grids, generations 1 to 24, and each grid kept its digest while the next one was filled. 22 input files verified against their hashes |
| Values before storage | Pass | Native against the complex128 reference in Python on all 1,645,056 elements of 48 opportunities: every one within `1e-6 + 1e-5 abs(reference)` after the gain, largest error 8.1e-08, and every one equal to the reference converted to single precision, bit for bit |
| Stored grids | Pass | Read back from the pinned grid: all 1,645,056 elements, the 1,527,552 occupied ones included, equal the reference rounded to the storage format. 48 of 48 readback digests equal the reference's. Storage moved a component by at most 0.00389 of its magnitude, against the bound `2**-8` |
| Gain | Pass | `g = 2,942.4244`. The mean power of `g H` of the target-absent case on opportunity 0, over four receive ports and 7,956 occupied elements, is `1 + 7.1e-08` in Python and in the native tool. Both cases carry this gain and one noise file. `g sigma = 0.031623` |
| Difference of the two cases | Pass | The stored grid of the target-present case minus that of the target-absent case equals `g (H_b - H_a) X` within the rounding bound on all 1,645,056 components, largest error 0.99 of the bound. On the occupied elements the return has an RMS of 8.06e-03 and the rounding of the two grids 2.35e-03. Before storage the two cases differ by the return alone |
| Noise after storage | Pass | The stored grid minus the signal part has a power of -29.989 dB relative to unit signal power, against -30.000 dB. The rounding of the grid lies 55.8 dB below the stored values, so the noise is held |
| Receive planes | Pass | Mean power on the occupied elements of planes 0 to 3: 1.07780, 1.07772, 1.07767 and 1.07740 with the target absent, 1.07793, 1.07774, 1.07774 and 1.07749 with it present |
| Grant of each opportunity | Pass | The transmit grid follows the grant of the slot. A reference that keeps the grid of slot 7 at every opportunity differs from the stored grid on 455, 461, 455, 460 and 442 pilots of slots 8, 9, 17, 18 and 19 and on no other element, the counts Sprint 2.2 recorded |
| Changed grant | Pass | On one channel that holds its own coordinates, `demo-51prb-4rx` occupies 7,956 elements on subcarriers 0 to 611 and `two-prb-offset` 312 elements on subcarriers 180 to 203. Each stored grid is nonzero on exactly those elements of all four planes and equals H at those coordinates times X of the grant. A transmit grid of 600 subcarriers on the 612-subcarrier carrier is refused |
| Refusals | Pass | Refused by the plan check and by the native tool, each naming its rule, with status 2 before a file is written: seven gain rules and six binding rules. The plan builder refused an entry that binds another hash than the stored grid and an entry that binds no grid to a grant |
| Access | Pass | `ingress/` holds the 48 stored grids and their 48 descriptors and nothing else. A descriptor has the 15 declared fields and opaque opportunity identifiers, and no hash or name of H, W or a transport block and no label |
| Second reader | Pass | A separate process verified the 48 stored grids against their digests and recovered Y at opportunity 0, symbol 2, subcarrier 0: `+0.750000-1.179688j` on port 3 and `+0.746094-1.171875j` on port 0. `sha256sum` gave the digest of the first grid, `6a0a3c28258f7c04` |

The Spark's own build was the open risk of this sprint, because the gate had been rehearsed on an x86_64 host against a CPU-only build of the pinned source. On the Spark the replay code compiled with `-mcpu=neoverse-v2` and no warning and linked against the 50 archives and the CUDA runtime of the accepted build.

The result is portable. The 48 stored grids and the 48 grids before storage have the same bytes on the Spark and on the x86_64 host, and the digest over the stored grids is `62f9e9d2dbe09615` on both. Every number the driver measured is the same on both hosts except the fill time. The order of the arithmetic is fixed (products in transmit-port order, then the noise, then the gain, then single precision, then storage), so the native kernel and the Python reference agree bit for bit. The gate prints the digest comparison as a NOTE and does not grade it.

Timing is recorded and not graded. Filling one grid of 4 by 14 by 612 elements took 1,436 us on average and 1,445 us at most on one core of the Spark, against 1,163 us on the x86_64 host. A slot lasts 0.5 ms.

Two facts from this sprint are rules for the next tickets. [Details](docs/interfaces/GRID_APPLY.md#for-sprint-24)

- **Owned grid and descriptor.** S2.4 takes each grid from `session::deliver` as a ticket on an owned pinned grid and hands the reader of that grid to the PUSCH processors. The `o1-grid/v1` descriptor carries the grant, the frame, the slot and the readback digest. It names no channel, no noise, no transport block and no label. The gain is applied once, before storage, and a stored grid is never rescaled.
- **Prepared ahead.** A grid takes longer to fill than a slot lasts. The channel application is stimulus and no claim is made about its speed, but a paced run (S4.1) has to prepare each grid ahead of its slot. The owned grids and their ready state are built for that.

### Sprint 2.4 and Sprint 2 acceptance

`make accept-s2.4` passed on the DGX Spark `spark-ecf8` on 2026-11-21 (UTC) at commit `542b72c`, run `s24-spark-ecf8-20261121T083424Z`: 48 gate lines, none failed and none skipped. `make accept-s2` then audited the four runs of the sprint as one chain, run `s2-spark-ecf8-20261121T083811Z`: 27 gate lines, 9 of 9 stages and 17 of 17 checks. [Accepted run](docs/interfaces/REPLAY_PUSCH.md#accepted-run) | [the audit](docs/interfaces/REPLAY_PUSCH.md#the-sprint-2-audit)

| Gate | Result | What it showed |
|---|---|---|
| Unit suite and unit gate | 342 tests and 21 tests, none skipped | The 12 cases of the host-free dispatch core, and the native outcome rule equal to the Python one on 64 of 64 inputs |
| Adapter | `replay_pusch` `d2bcc09539c3` beside the unchanged `grid_apply` and `grant_fixture`, 34 CTest cases, no warning | `receiver/` compiles on AArch64 with `ENABLE_CUDA` and links against the accepted build |
| Integration grade | 8 of 8 cases, 36 of 36 checks, judgment `pass`, hardware gate closed | 280 decodes planned in 7 runs, 280 records under unique keys: 256 `decoded` and the 24 decodes of bad input `crc_fail`, no other outcome and no anomaly |
| Executed path | 140 of 140 on the host path, 140 of 140 on the resident CUDA path | No decode requested from the CUDA processor fell back. Every resident decode read a host resource grid. |
| Pair | 48 of 48 grid digests equal the reference and the grids Sprint 2.3 stored | 96 of 96 decodes return the original 1,217 bytes in one LDPC iteration, both members and both processors alike. Reported SINR 36.50 dB on the host path and 36.44 dB on the resident path |
| Payload per opportunity | 24 distinct blocks | 96 of 96 decodes return the block of their own opportunity |
| Bad input | 24 of 24 `crc_fail` after 6 LDPC iterations | None acknowledged, no bytes kept. A reported SINR does not predict the CRC |
| Sprint 2 as one chain | 9 of 9 stages | From the grant record of Sprint 2.1 to 96 files of decoded bytes with the hash of its transport block, on one host and one build |

Service time on four receive ports, recorded and not graded: 660 us on the host path and 292 us on the resident path. Three findings go on: the resident path bounds the SINR it reports to -10 to 60 dB, the resident decodes read a host resource grid, and the loopback of the Sprint 2.1 fixture adapter destroys its processor before its workers are joined. [Findings](docs/interfaces/REPLAY_PUSCH.md#findings)

### Sprint 3.1 acceptance

`make accept-s3.1` passed on the DGX Spark `spark-ecf8` on 2026-11-21 (UTC) at commit `cf562d6`, run `s31-spark-ecf8-20261121T174511Z`: 35 gate lines, none failed and none skipped. The gate decodes the plans that the accepted Sprint 2.4 run archived once more, with the first observer attached. `native/ocudu_adapter/observer/` holds a host-free observer core and the tool `pilot_ls`. Before each decode the observer reads the ready grid and computes `H = Y conj(X) / |X|^2` on the pilots of the grant's sensing source, on every receive plane: the stage O2, 4 by 2 by 306 complex64 values at the demonstration profile, with an `obs-descriptor/v1` record that names the digest of the grid it was computed from. `replay_pusch` is not edited and stays the untapped control. [Accepted run](docs/interfaces/PILOT_LS.md#accepted-run) | [estimate, layout and record](docs/interfaces/PILOT_LS.md)

| Gate | Result | What it showed |
|---|---|---|
| Unit suite and unit gate | 404 tests and 31 tests, none skipped | The vectors of the card, the 11 cases of the host-free observer core, and the native estimate equal to the Python reference bit for bit on 4,616 of 4,616 vectors |
| Adapter | `pilot_ls` `c3a214c2869c`, 48 CTest cases, no warning | `observer/` compiles on AArch64 with `ENABLE_CUDA` and links against the accepted build. Its self-test taps the pinned grid and decodes it |
| Control executables | `replay_pusch` `d2bcc09539c3`, `grid_apply` `158644b5a177`, `grant_fixture` `7a0e1c8ec1a0` | This tree builds the three executables of Sprint 2 with the bytes of the accepted Sprint 2.4 run |
| Integration grade | 9 of 9 cases, 23 of 23 checks, judgment `pass`, hardware gate closed | 128 grids tapped in five runs, 352 decodes in six |
| Unity | 15,324 of 15,324 estimates are 1.0011865 | The stored pilot of magnitude one per component against the reference of 0.998815, on every pilot, port and symbol, at the coordinates of each grant |
| Direct path | 58,752 of 58,752 estimates within the rounding of the grid | The estimate is the archived channel times the gain and the pilot ratio on all four receive planes, largest relative error 0.0029 |
| Pair, ingress | 48 of 48 | Every observation names the grid digest that the accepted `replay_pusch` decoded: O2 is taken from the exact O1 grid passed to PUSCH |
| Pair, estimate | 48 of 48 payloads bit for bit | The native estimate on the pinned grid equals the reference, and a sparse oracle in double precision agrees within 5.8e-08. 117,504 estimates, all nonzero and valid. The plane order is shown against the oracle with reversed planes |
| Pair, decodes | 96 of 96 radio records and decoded files | With the observer attached every key, grid digest, CRC flag, outcome and decoded byte is the control's. The same holds for the same executable without the tap |
| Payload per opportunity | 48 of 48 grids differ, 48 of 48 estimates do not | Changing the data elements leaves O2 as it was, bit for bit |
| Executed path | 176 of 176 on the host path, 176 of 176 on the resident CUDA path | No decode fell back with the observer attached. All 352 ended as `decoded` |
| Refusals and rerun | 14 plan rules, one opportunity alone | Each rule is refused by the plan check and by the native tool before a file is written. A repeated opportunity gives the same grid, estimate and bytes |

Recorded and not graded: the estimates of the two members of the pair differ by -41.8 dB, where the episode states the return at -42.2 dB. One observation takes 1,471 us against a slot of 500 us. About nine tenths of that is a SHA-256 digest of the whole grid that the native observer takes after its read, and the harness of Sprints 2.3 to 3.1 hashes each grid seven more times per opportunity. These hashes prove bytes in the gates and are outside every PUSCH service time that was reported. They may not run in a timed path: S3.2 removes them from the observer and measures the tap against a ceiling of 150 us, S4.1 removes them from the paced harness. [Requirement and breakdown](docs/dev/DEVELOPMENT_DEMO.md#added-by-the-first-observer-run-of-2026-11-21)

A first run of the gate, `s31-spark-ecf8-20261121T171416Z`, built and ran the tool and failed on two checks of the gate itself: the configuration expected the observations of one member of the pair, and a check required a reversed plane order to fail on a direct channel that is the same on all four receive planes. Both were corrected. [First run](docs/interfaces/PILOT_LS.md#first-run-on-the-spark)

### Sprint 3.2, accepted

Sprint 3.2 builds the path by which an estimate leaves the receiver process, and removes every checksum from that path. `native/obs_ring/` holds the record `obs/v1` and the ring `obs-ring/v1`: one producer, one consumer, first in, first out, in host shared memory. `native/ocudu_adapter/transport/` joins the observer to the ring, and `pilot_ls` reads a second plan version that names the evidence mode and the ring. [What was built and how it is accepted](docs/interfaces/SNAPSHOT_RING.md) | [record, ring and view](docs/interfaces/OBSERVATION.md)

| | Built |
|---|---|
| The queue | Record `sequence` n lies in slot n modulo the slot count. Admission is two loads and a compare, publication is one store. Without a credit an observation is dropped and counted. The producer never waits, takes no lock and makes no system call between an admission and its publication. Eight slots of 20,288 bytes for the demonstration, 166,400 bytes with the header. |
| Ownership | The producer is the only writer of the segment and the consumer of its cursor page. Each maps the other's memory through a read-only descriptor. A slot carries a generation counter. Credits return through a released count, not through messages. |
| A consumer that leaves | A new consumer starts a new epoch. What the old one held is reclaimed then, and counted. A released count that moves backwards or passes the published count closes the channel and is counted. |
| The timed path | In the mode `timed` the observer writes its estimate straight into the slot. No SHA-256, no allocation and no text from the read of the grid to the publication. The join keys are hashed when the plan is bound. A grid and a decode are owned by the ticket of the fill. The hash of the core counts its own calls, so a run shows a count of zero between its first fill and its drain. |
| The audited path | The mode `audit` is the run of Sprint 3.1 with every digest, and publishes each observation on the ring as well. The same plan in both modes must give the same payload bytes and the same decoded bytes. |
| Two readers | `obs_tail`, the native consumer that keeps what it reads, and `ocudu_cuda_isac.sensing.obs`, the standard-library reader. Both read the same records from one producer. |

`make accept-s3.2` passed on the DGX Spark `spark-ecf8` on 2026-11-21 (UTC) at commit `9b96578`, run `s32-spark-ecf8-20261121T204425Z`: 52 gate lines, none failed and none skipped, 10 of 10 cases and 40 of 40 checks, hardware gate closed. The adapter was built with `ENABLE_CUDA` against the Sprint 1.1 build, with 75 adapter tests and no compiler warning. [Accepted run](docs/interfaces/SNAPSHOT_RING.md#accepted-run)

| Measured on the Spark, reference pair, 47 observations of 19,584 bytes per run, the first one excluded | Value |
|---|---|
| Tap in the mode `timed`, from the read of the grid to the publication store | Mean 11.0 us, largest 18.7 us. Ceiling 150 us. |
| Of it, the estimate | Mean 10.5 us, largest 17.5 us |
| Of it, the admission, the header and the publication | Mean 0.6 us, largest 1.2 us |
| The same observation in the mode `audit` | 1,472.2 us: 1,360.5 us the digest of the grid, 97.5 us the digest of the payload, 9.8 us the estimate |
| SHA-256 between the first fill and the drain | `timed`: 0 digests over 0 bytes. `audit`: 720 digests over 106,359,888 bytes. |
| System calls of the producer between an admission and its publication | 0 over 48 publications, in both wait modes |
| Delay of a spinning consumer, publication store to its read | Median 0.4 us, largest 0.8 us |
| Delay of a consumer asleep on its eventfd | Median 8.2 us, 99th percentile 17.5 us, largest 119.4 us. The producer's eventfd write after the store makes the publication step 5.3 us at the median. |
| A drop without a credit, consumer of 5 ms per record | 32 of 48 dropped and counted, the longest in 0.24 us. At most 8 of 8 slots held, nothing overwritten. |
| A consumer killed while it holds a credit | Two epochs. 33 published, 15 dropped, 25 released, 8 reclaimed, none pending. |
| Decodes in all 7 runs | 672 of 672 with every byte equal to the original, 336 on the resident CUDA path and 336 on the host path |

What the run says. Removing the checksums from the path takes the tap from 1,472 us to 11.0 us, and the estimate is then 95 percent of it: the ring adds 0.6 us. The 48 payloads of the timed run, hashed after the run, are those of the audited run and of the accepted Sprint 3.1 run `s31-spark-ecf8-20261121T174511Z`, and all 96 radio records of the pair equal those the accepted `replay_pusch` wrote without an observer. A sleeping consumer costs the producer one system call after each store and has a tail of 119 us on an untuned host, which is why a timed sensor spins. These are 47 values per run on a host that is not tuned and not paced: they bound the cost of the tap, and are no tail statement. The paced runs of S4.1 and the calibration of S4.6 give those.

Two host-free cores that Sprint 2 accepted, `replay_core` and `dispatch_core`, were amended for the hash count and the timed mode, so `replay_pusch`, `grid_apply` and `pilot_ls` have new bytes from this sprint on. The gate shows the equivalence by behavior, against the runs that were accepted before the amendment. Sprint 2 was then accepted again on the amended tree: `make accept-s2 RERUN=1` passed on 2026-11-21 at commit `7bad0f4`, chain run `s2-spark-ecf8-20261121T202119Z` with the runs `s21-`, `s22-`, `s23-` and `s24-spark-ecf8-20261121T202119Z`, 9 of 9 stages and 17 of 17 checks. Before the Spark run a development host passed the native cases under the thread and address sanitizers. [Checked on a development host](docs/interfaces/SNAPSHOT_RING.md#checked-on-a-development-host)

### Sprint 3.3, accepted

Sprint 3.3 is the first sensing code: the reference of what a sensor makes of the records on the ring. `src/ocudu_cuda_isac/sensing/features.py` forms a masked radar cube indexed by pilot frequency, slow time and array element, a delay-Doppler view of it after static removal, and a compact feature vector, one record at a time. It changes no native source. [Cube, view, vector, stream and gate](docs/interfaces/PILOT_FEATURES.md)

| | Built |
|---|---|
| The cube | `X[frequency, slow time, rx]` from `obs/v1` records of the stage O2, with a validity bit per element. A masked element is zero and is never read. Slow time is the start of the useful part of each selected symbol, from the slot of the record. |
| The window | The demonstration takes symbol 2 of the first uplink slot of each period: eight samples 5 ms apart, the homogeneous sequence of the card, transformed by FFT. A second Doppler step sums at the actual times of every slot and symbol. |
| The stream | Each record of the sequence is answered at once: `ok` with a view and a vector, `insufficient_history` while a window fills, `gap` for a window with a missing observation, `invalid`, or `rejected`. A history never spans two epochs or two episode keys. |
| The view | 32 delay bins of 54.47 ns by 8 Doppler bins of 25 Hz, signed: a later arrival at a higher delay bin, a receding target at a negative Doppler bin. Unambiguous to 16.67 us and from -100 to +75 Hz. |
| The vector | 13 named values: peak over median, moving over static power, the peak cell, Doppler centroid and spread, and the strongest cell of each Doppler bin over the median. The presence head of S3.4 reads it. |
| The registry | Every step is a named entry with its execution device. All of this sprint run in NumPy on the CPU with `runtime: reference`. S6.12 adds the native units. |
| The evaluator | `src/ocudu_cuda_isac/episodes/pilot_features.py` cuts the same windows offline from the files of the audited observer and computes the same view by explicit Fourier sums, and joins a window to the geometry of its episode. |
| The import rule | `tests/unit/test_core_imports.py`: the sensing package imports no episode module, no host and no simulator. |

**Accepted on the DGX Spark `spark-ecf8` on 2026-11-22 (UTC)**: `make accept-s3.3 S32_RUN=results/runs/s32-spark-ecf8-20261121T204425Z` passed at commit `0c4ad18`, run `s33-spark-ecf8-20261122T004801Z`: 43 gate lines, 8 of 8 cases and 28 of 28 checks, hardware gate closed, 490 unit tests, and every executable with the bytes of the accepted Sprint 3.2 run. [Accepted run](docs/interfaces/PILOT_FEATURES.md#accepted-run)

| Measured on the Spark, on the traced reference pair | Value |
|---|---|
| Strongest moving cell with the target | Delay bin 3 and Doppler bin -2: 163.4 ns and -50.0 Hz |
| Return from the geometry of the episode | 179.8 ns and -43.3 Hz: the peak is -16.4 ns and -6.7 Hz from it, inside one bin of 54.5 ns and 25.0 Hz |
| Peak over the median of the view | 22.3 dB with the target, 6.2 dB without (graded: at least 15.0 and at most 10.0) |
| Peak over the mirrored Doppler cell | 21.9 dB (graded: at least 10.0) |
| Stream against explicit Fourier sums | Largest cell difference 3.9e-15 of the peak, largest feature difference 1.8e-14 |
| Live ring, sensor in a second process | 48 published, 0 dropped, ring depth at most 1 of 8 slots. 16 answers equal to the recorded stream, 2 view hashes and 2 vectors bit for bit. |
| Receiver with the sensor attached | 96 decodes equal to the control, 48 on the resident CUDA path |
| Reference sensor, not graded | Read 20.9 us (median) after the publication store. Complete vector 756 and 871 us after it. Warm-up 6.41 ms before the attach. Python and NumPy on the CPU: no latency of the sensing core. |

What the run found:

- **The return is where the geometry puts it, through the whole chain.** Traced channel, pinned grid, native observer, ring and reference agree on one cell, and the sample times of the native records are those of the reference rule: no record was rejected.
- **Moving over static power does not see this target.** It reads -33.0 dB with the target and -33.6 dB without: the return is 42 dB under the direct path and the noise decides the value. The peak over the median and the Doppler profile carry the evidence. S3.4 selects its columns accordingly.
- **A first use belongs before the first slot.** A first run (`s33-spark-ecf8-20261121T223346Z`, not accepted) lost 6 of 48 observations in the live case: the reference sensor loaded its FFT at its first complete window and held the ring for 8.4 ms. The receiver was not delayed, dropped and counted, and the affected window was answered as a gap and not with a vector. The sensor now warms up before it attaches. The native core does the same with its plans and its engine.
- **The time of an answer is read when the answer is complete.** The first run stamped it before the view was computed.

Before the Spark run, a development host without an OCUDU build had passed the unit gate, among it the reference pair synthesized from its analytic model with the same peak cell, and the integration driver against a double of the native tool, where each of 17 injected faults fails the check that names it.

### Sprint 3.4, accepted

Sprint 3.4 turns the feature vector into a decision. `src/ocudu_cuda_isac/sensing/presence.py` holds one linear head with a frozen normalizer and a frozen threshold, and `scripts/train_presence.py` fits it. It changes no native source. [Artifact, fit, decisions and gate](docs/interfaces/PRESENCE_HEAD.md)

| | Built |
|---|---|
| The artifact | `presence-head/v1`: `head.json` with the input contract, the normalizer, the threshold and the hashes, and `weights.f32` with one float32 per column and the bias. No sample, no label, no split. An altered byte is refused. |
| The head | Bound to the names of the vector: it reads `peak_to_median_db` and the seven `profile_db@` values of the 13. Float32, one vector of shape `[1, 8]` at a time, on the CPU or on a CUDA device selected when it is loaded. Weights `[1, -1]` on the vector `[2, 1]` give the logit 1 and the probability 0.731059. |
| The fit | The split is that of the episode set, by trajectory. The normalizer and the weights read the training windows, the threshold the target-absent validation windows, and `freeze.json` names the hashes of the artifact and of both manifests before a held-out entry is replayed. |
| The decision | `presence-decision/v1`, one per answer of the feature stream: a complete window carries the logit, the probability, the decision, the digest of its input and the hashes of the model. Any other answer carries its status and no score. |
| The sensor | `python -m ocudu_cuda_isac.sensing.presence follow`: the reference sensor with the head, a second process that loads the artifact once and is warm before it attaches |
| The evaluator | `src/ocudu_cuda_isac/episodes/presence_head.py`: the split table of a set, the plans of its replay with the transmit grids of the reference pair, and the comparison of two decision sets by window and input digest |
| The gate | `make accept-s3.4`: ten cases on the accepted Sprint 3.3 run and a traced episode set |

**Accepted on the DGX Spark `spark-ecf8` on 2026-11-22 (UTC)**: `make accept-s3.4` passed at commit `b812d12`, run `s34-spark-ecf8-20261122T024432Z`, on the first attempt: 49 gate lines, 10 of 10 cases and 35 of 35 checks, hardware gate closed, 540 unit tests, and every executable with the bytes of the accepted Sprint 3.3 run. The stimulus is the demonstration set, traced on the Spark for the first time (`demo-set-20261122T022210Z`, 350 pairs). [Accepted run](docs/interfaces/PRESENCE_HEAD.md#accepted-run)

| | Accepted run |
|---|---|
| Receiver replay of the training and validation entries | 14 runs, 16,320 opportunities: 32,640 of 32,640 decodes original, 16,320 on the resident CUDA path, no observation dropped, 121 s |
| Windows | 600 training and 80 validation windows, one per realization, no gap and no rejected record |
| Head | `dd-linear-v1`, artifact `4b1444fa8b0deeeb`: 8 columns, 36 bytes of weights. Loss from 0.693 to 0.045 in 20 evaluations. |
| Threshold | Logit -3.675: 2 of the 40 target-absent validation windows above it, as a false-alarm target of 0.05 allows |
| Freeze | 2026-11-22T02:53:45Z, before the first plan of a held-out entry. No held-out key in a manifest. |
| Held-out run | 480 opportunities, 960 decodes original. The sensor loaded the artifact once on `cuda:0` (NVIDIA GB10), was warm 5.4 s before the first record and lost none: 20 scored windows. |
| Device against offline | The same features and input digests. Largest difference 9.5e-07 on a logit and 1.9e-08 on a probability, against 1e-04 and 1e-05. The same 20 decisions. |
| Recorded, not graded | Held-out: 10 of 10 target-present episodes detected, 1 of 10 target-absent alarmed. One inference on the GB10: 372 us in the median, `runtime: reference`. |

What the run found:

- **The two classes do not overlap on this set.** The peak over the median is at least 17.1 dB with the person and at most 7.7 dB without, and the area under the curve is 1.000 on the training, the validation and the held-out windows.
- **The threshold lies inside the target-absent windows, because its rule puts it there.** Two of forty validation negatives may exceed it, so 12 of 300 training and 1 of 10 held-out target-absent windows do. A threshold between the logits -3.38 and -0.44 would have given no alarm and no miss. The rule was fixed before the held-out windows were read and stays: the operating point is set in S4.6.
- **The target-absent windows of a set differ by their noise only**, so a false-alarm rate on them is that of the noise at 30 dB.
- **A set replays through the receiver.** No entry of a set had been decoded before. With the transmit grids of the reference pair every block of the 350 pairs came back, in runs without stored grids, which had not been exercised on hardware either.
- **A second CUDA process beside the receiver lost no observation**, without MPS, with the sensor started first.

Before the Spark run, a development host without an OCUDU build and without a CUDA device had passed the unit gate, and the integration driver against doubles of the native tool and of the ray tracer, where each of 22 injected faults fails the check that names it.

### Sprint 5.2, accepted

Sprint 5.2 sits inside phase S3 and is the first sprint that changes the receiver. It exports the channel estimate that the resident CUDA path computes for its own equalizer, the stage O3: after pilot least squares, frequency interpolation and frequency smoothing, per DM-RS symbol and before time interpolation, in the FP16 of the device. That is the stage cuSense reads from Aerial. [Layout, patch, capture, plan and parity](docs/interfaces/NATIVE_ESTIMATE.md)

| Part | Where |
|---|---|
| The receiver patch | `patches/ocudu/0001-pusch-resident-estimate-tap.patch`: one new header and 49 lines in `pusch_demodulator_gpu_impl.cpp`, no kernel. A read-only tap that costs one atomic load per PDU without an observer. `patches/ocudu/series.json` names its hashes, and `scripts/receiver_patch.py` reads it |
| The patched build | `python scripts/native_ocudu.py build --patched`: a separate worktree of the pinned commit in `build/ocudu-src-o3`, built into `build/ocudu-spark-o3`. The submodule stays pristine and `isac/bin` keeps naming the accepted Sprint 1.1 build, the hook-free control |
| The capture | `native/ocudu_adapter/estimate/`, host-free: expect before the decode, one asynchronous copy from the tap, ordered after the producer, and the completion event asked after the decode. Six outcomes, one account line per decode. The device calls are in `native/ocudu_adapter/observer/estimate_tap.h`, compiled only into the adapter build against the patched receiver (`python scripts/native_adapter.py build --o3`) |
| The plan | `pilot-ls-plan/v3`: version 2 with an `estimate` object. A build without the route refuses it. O3 is written to `estimate/` and published on a ring of its own |
| The reference | `src/ocudu_cuda_isac/sensing/native_estimate.py`: FP16, the layout, the matched estimator on the stage O2 and the parity rules. `src/ocudu_cuda_isac/episodes/native_estimate.py`: the plan, the reader and `o3_parity.json` |
| The gate | `make accept-s5.2`: the series, the patched build, both adapters and ten cases on the plans of the accepted Sprint 3.1 run |

**Accepted on the DGX Spark `spark-ecf8` on 2026-11-22 (UTC)**: `make accept-s5.2` passed on `spark-ecf8` on 2026-11-22 (UTC) at commit `2238d8c`, run `s52-spark-ecf8-20261122T045318Z`, on the first attempt: 69 gate lines, 10 of 10 cases and 44 of 44 checks, hardware gate closed, 583 unit tests with none skipped. The patched receiver built from a worktree of the pinned commit (18 kernel sources for `sm_121`, nvcc 13.5.37), and the accepted Sprint 1.1 build kept its receipt and its links. Over six audited runs and one timed run the patched receiver decoded 448 times, and every radio record equals the one the unpatched build wrote: key, CRC flag, decoded bytes and executed path. Every stage O2 payload has the digest of the accepted Sprint 3.1 run. Each of the 176 decodes on the resident CUDA path with an observer left exactly one estimate, with none absent, refused, failed or outside a capture, and every completion event was found complete at the first query. The flat estimates are exactly 1.0009765625 on every element. Against the matched estimator on the pilot support the 128 audited estimates give a numerator of 6.81e-04 over a denominator of 3.10e+05 on 309,084 samples, an NMSE of 2.2e-09: 4.4e-10 on the varying channel against a bound of 1.9e-06, and at most 6.7e-09 per estimate on the noisy pair against a bound of 9.7e-05. In the timed run both stages went to their rings, 48 of 48 estimates were published and released, with no digest between the first fill and the drain and no system call in a publication.

| | Accepted run |
|---|---|
| Patched receiver | built from a worktree of `27e84cb3` with the series `23cf49ee6a4b`; the unpatched build keeps its receipt `644193b58ba8` and its links |
| Adapters | `pilot_ls` `2fbd347e997d` without the route, `9f9680d43d2b` with it, 87 adapter tests each, no compiler warning |
| Decodes against the unpatched build | 448 of 448 radio records and files of decoded bytes equal, hook off and on |
| Flat channel | every element of 8 estimates is 1.0009765625+0j |
| Parity on the pilot support | 128 estimates, 309,084 samples, NMSE 2.2e-09; noisy pair at most 6.7e-09 against a bound of 9.7e-05 |
| Cost of the tap, not graded | 4.2 us inside the decode, 5.3 us after it; CUDA service time 201.2 us with the hook off and 210.0 us with it on, audited |
| Landing | the timed copy lands in its slot: `cudaHostRegister` accepts the ring segment on the GB10 |

One finding at the pin was confirmed by the run: the smoothing kernel filters its buffer in place and does not fix the order in which a block reads its neighbours, so the exported estimate is not the same in every decode of one grid. 45 of 48 timed payloads have the bytes of the audited run and 3 do not, all within the declared tolerance. [Accepted run](docs/interfaces/NATIVE_ESTIMATE.md#accepted-run)

### Sprint 3.5, accepted

Sprint 3.5 runs the cuSense-like branch on the stage O3 that Sprint 5.2 exports, with the pilot comb of the stage O2 as a second input entry. `src/ocudu_cuda_isac/sensing/cusense.py` holds the three stages, the artifact and the sensor, `src/ocudu_cuda_isac/sensing/models/cusense_cnn.py` the model entry, and `scripts/train_cusense.py` fits them. It changes no native source. [Stages, artifact, training, decisions and gate](docs/interfaces/CUSENSE_FRONTEND.md)

| Part | Where |
|---|---|
| Stage 1, the background | `H_B[a, k, s]`: the complex mean of the target-absent calibration records over their valid samples, fitted on the training split only and stored with its counts |
| Stage 2, the window | The three uplink slots of one TDD period, each placed at the offset of its allocation and averaged coherently, the template subtracted in the magnitude domain, the mean over the DM-RS symbols and one z-score. A causal stream answers once per period |
| Stage 3, the model | `cusense_cnn`: the published plain-block 1D CNN from `[1, A, K]` to a softmax map over the position grid, with a presence logit trained beside it. 2,384,933 parameters on the grid of the demonstration set |
| The artifact | `cusense-artifact/v1`: `model.json`, `template.c64`, `template.count.u4` and `weights.f32`. The template, the normalizer, the weights, the threshold and the grid geometry with its units each carry a hash |
| The input entries | `o3_fp16`, 4 by 612 by 2 at the demonstration profile, and `o2_comb`, 4 by 306 by 2. The same pipeline and the same model entry |
| The sensor | `python -m ocudu_cuda_isac.sensing.cusense follow`: a second process on the O3 ring, the artifact loaded once, one `cusense-decision/v1` line per answer of the stream, with the map, the cell and the position in metres |
| The evaluator | `src/ocudu_cuda_isac/episodes/cusense_frontend.py`: plans of version 3 for a set, the positions of the target, the oracle, the parity and the two records `cusense_eval.json` and `cusense_reference.json` |
| The gate | `make accept-s3.5`: twelve cases on the accepted Sprint 3.4 run, the accepted Sprint 5.2 build and the episode set of the Sprint 3.4 run |

**Accepted on 2026-11-22 (UTC).** `make accept-s3.5` passed on the Spark `spark-ecf8` at commit `2ef1def`, run `s35-spark-ecf8-20261122T155753Z`: 65 gate lines, twelve of twelve cases and 47 of 47 checks, hardware gate closed, 665 unit tests, and every tool with the bytes of the Sprint 5.2 run. The receiver replayed the 340 training and validation pairs on plans of version 3 with both stages on their rings: 32,640 of 32,640 decodes original, 16,320 records kept per stage, none dropped. Each fit ran 100 epochs on the GB10 and its loss fell from 1.635268, the expected first value, to 0.0713 on O3 and 0.0573 on O2. The sensor scored 160 held-out windows in a second CUDA process with no estimate dropped, and the CPU replay agrees with it: the same input digests, a logit within 1.70e-03 against a tolerance of 1e-3 plus 1e-4 of its magnitude, a map cell within 1.6e-06, the same 160 decisions and the same 160 cells.

**Recorded, not graded.** Presence separates fully on every split, with an area under the curve of 1.000 for both input entries: on the held-out episodes the lowest target-present logit of the O3 model is +5.63 and the highest target-absent one -7.57. At the frozen thresholds O3 detects 10 of 10 episodes with no alarm, and O2 and the linear head of Sprint 3.4 detect 10 of 10 with one alarm each. Position does not generalize yet: the mean error of the raw map is 0.56 m on the training windows, 1.73 m on the validation windows and 2.33 m on the 80 held-out windows (median 2.28 m, 90th percentile 4.02 m), against 3.04 m for the centre of the area, and 2.32 m for O2 (median 1.88 m). The mean of the maps and the Kalman filter change little on O3. The set has five training trajectories, and the published 73.3 cm was measured over the air at 100 MHz with 362,318 samples: `cusense_reference.json` lists the differences. One batch-one inference in the Python sensor takes 788 us in the median on the GB10, with the receiver on the same device, and is not compared with the published 241 us. [What the Spark run closed](docs/interfaces/CUSENSE_FRONTEND.md#what-the-spark-run-closed)

### Sprint 3.6, accepted

Sprint 3.6 lowers the cuSense-like branch of Sprint 3.5 into the native sensing core, `native/sense_core/`, so that the demonstration shows the latency of CUDA kernels and a TensorRT engine beside the Python reference. The implementation is cuSense-like and not cuSense: the PHY differs, and cuSense is not open source.

| Part | What it is |
|---|---|
| The units | The ingest of `ocudu_o3_fp16`, `ocudu_o2_comb_c64` and `aerial_hest_c64`, the coherent window mean with the placement of each allocation, the magnitude-domain template subtraction, the mean over the DM-RS symbols and the z-score: one function each in `src/kernels/units.h`, compiled into two CUDA kernels and into a host twin |
| The engine | The ONNX export of the frozen artifact, built node by node from `weights.f32` (`src/ocudu_cuda_isac/sensing/export.py`), and its TensorRT engine built on the GPU that runs it. The engine reads its input where the front-end kernel wrote it. The declared fallback is LibTorch |
| A window | One submission on one stream: one upload, two kernels, the engine, one download, one completion event. No device call while the window is open, nothing allocated after the plan was created |
| The sensor | `sense_host`: the only consumer of the O3 ring, in `spin` mode, without an interpreter. It writes the files of the reference sensor under the runtime entry `native`, and `cusense.open_output` verifies them |
| The gate | `make accept-s3.6`: checkpoint D0, the build with the kernels on the device, and eight cases on the accepted Sprint 3.5 run: `runtime_parity.json`, `runtime_latency.json` and `cusense_reference.json` |

**Accepted on 2026-11-22 (UTC).** `make accept-s3.6` passed on the Spark `spark-ecf8` at commit `58e29c7`, run `s36-spark-ecf8-20261122T194723Z`: 48 gate lines and no failure, eight of eight cases and 34 of 34 checks, hardware gate closed, 699 unit tests with none skipped. The gate passed on its first run, after two fixes that the first build on the Spark asked for: the Spark holds TensorRT 11.5.0.63, whose headers no longer name the builder flag of half precision, and one test of the build tool assumed a host without TensorRT. Checkpoint D0 passed with that TensorRT from the system packages. The core was built from 44 source files (`69d70fc2f9ef150b`) for `sm_121` with `nvcc` 13.5.37 without a warning, and its 43 unit cases ran with the kernels on the device. The engine was built on the GB10 from the ONNX export of the artifact `cusense-o3-v1` `f79cf8e924990703` as FP32 without TF32: 51 layers, 9,712,452 bytes, `fd836c2d5333b525`, in 2.1 s. It is launched as a captured CUDA graph, and it is refused for another GPU, another TensorRT version and another artifact. On the device the ingest unit gives the cube of the reference reader bit for bit on 48 of 48 records and the window mean bit for bit on 16 of 16 windows. On the 160 held-out windows of the Sprint 3.5 run the native core and the reference on the CPU agree: the input within 0.069 of its declared bound, the logit within 3.81e-06, the probability within 7.9e-08, a cell of the map within 6.1e-09, 160 of 160 decisions and every cell. On a live ring at the pace of the slots `sense_host` read 2,400 records in place and scored 800 windows with none dropped, skipped or late, one submission per window, no device call while a window was open and no Python library mapped. Against a producer of one record per 100 us and a sensor held 3,000 us on a window, a ring of four slots dropped and counted 800 of 960 records, the producer kept its pace and every credit came back.

**Recorded, not graded.** With the sensor alone on the GB10, from the notification of the last record of a window to its decision (the boundary of the published figure): 130.0 us in the median, 183.4 us at the 99th percentile and 267.0 us at most over 800 windows. The stages in the median: 13.2 us to collect the window, 13.3 us ingest, 6.0 us front-end kernel and 96.3 us engine, so the model is three quarters of the time. The Python reference on the same device and the same records takes 624 us in the median and 1,118 us at the 99th percentile, 4.8 and 6.1 times as long, and dropped 5 of 2,400 records at that pace. End to end the native window takes 1,485.5 us, of which 1,354.4 us is the acquisition of its three slots. `cusense_reference.json` puts the 130 us beside the published 241 us and lists seven differences: the published figure covers 273 resource blocks on three DM-RS symbols on a GH200 with MIG beside a live L1, and this one 51 resource blocks on two symbols, about a ninth of the samples, on a GB10 with no receiver beside the sensor. It is no like-for-like result until the timed arms of S4.1. During the run the driver's own Python process held a context on the GPU, without MPS. [What the Spark run closed](docs/interfaces/SENSE_CORE.md#what-the-spark-run-closed)

### Sprint 4.1, accepted

Sprint 4.1 runs the receiver and the sensor as two processes and two MPS clients on one GPU, on one offered schedule. It is the timed half of the Integrate step of Sprint 3.6, and the first run in which nothing between a ready grid and the decoder's callback belongs to the harness.

| Part | What it is |
|---|---|
| The paced plan | `pilot-ls-plan/v4`: the plan of Sprint 5.2 with an offered schedule, one absolute release per uplink slot on the host's monotonic clock, a processing allowance and a latest start |
| The release rule | A release time never moves. A job that could not start within its latest start is a skipped release: it keeps its key, has a radio record and stays in every denominator. A job that is done after its allowance is an overrun. One rule in C++ (`isac_pacing::pacer`) and in Python (`mps_pacing.Pacer`) |
| The paced book | The job records of the ledger of Sprint 2.4 with everything of a decode allocated before the first fill: nothing is allocated per decode and the book takes no mutex. Grids are filled ahead of their slot, without a digest |
| The launcher | `scripts/run_m1.py`: the MPS control daemon of this checkout under `build/mps`, and one arm: consumers first, each ready with its CUDA context and a warm engine, then the receiver. An arm is labeled MPS only when one reading of the client list names every CUDA process of the arm. A refusal carries the list |
| The arms | `dsp_only` (tap off), `capture_only` (O2 and O3 exported, read and released by `obs_tail`), `ai_only` (the buffered records to `sense_host`, no receiver), `concurrent`, the same branch on the reference runtime, two faults and time slicing as its own labeled control |
| Contention | The PUSCH service-time tail of capture only against concurrent, by a rule declared before the run. Controls on the sensor side only, in the order `mps_default`, `mps_priority`, `mps_thread_pct`, `release_after_radio` |
| The lead-in | The first six releases of a schedule are decoded once more, 10 ms ahead of their own release times, in a book of their own and with no observer registered: the first use of the receiver is then no release, and the cold start is recorded apart in `pacing/lead_in.jsonl` and under `cold_start` of the record |
| The scores | The sensor beside the receiver against the sensor alone, window by window, by the input each was given: the same input bytes give the same score, two decodes of one grid that differ give logits within a declared tolerance, and a decision that differs inside that bound is a flip at the threshold, listed with its margins. Under `decisions` of the record |
| The gate | `make accept-s4.1`: twelve cases on the accepted Sprint 3.6 and 3.5 runs, validation entries only, and `mps_pacing.json` with `"graded": false` |

**Accepted on 2026-11-23 (UTC).** `make accept-s4.1` passed on the Spark `spark-ecf8` at commit `ed0354d`, run `s41-spark-ecf8-20261123T222740Z`: 64 gate lines and no failure, twelve of twelve cases and 45 of 45 checks, hardware gate closed, 743 unit tests with none skipped. Every timed arm carries the label MPS on one reading of the client list of the server on the GB10, with both process identifiers in the concurrent arm, and `sense_host` had its context and a warm engine before the receiver was started. Every arm with a receiver was offered the same 960 releases in each of three repetitions and decoded 2,880 of 2,880 to the original bytes on the resident CUDA path: no release was skipped and none overran. No job started before its release, and a start lies 0.01 us after it in the median. Both stages were exported without a drop and 960 windows were scored in each arm with a sensor. The sensor gave the same logit and map, bit for bit, in all 647 windows that it was given the same input bytes beside the receiver and alone; the other 313 came from two decodes that differ and lie within 2.24e-03 in the logit; all 960 decide alike. A sensor that was killed 700 ms into the schedule left every released grid decoded and every lost estimate counted. [Contract and results](docs/interfaces/MPS_PACING.md#what-the-accepted-run-measured)

**Recorded, not graded.** The PUSCH service time is 183.0 us in the median and 237.1 us at the 99th percentile with the tap off, 178.2 and 229.7 us with both stages exported, and 178.1 and 231.0 us with the sensor beside the receiver, over 2,880 decodes each with no sample left out: the native sensor costs the receiver nothing that this run resolves, and no contention control was applied. `sense_host` takes 142.7 us in the median from the last record of a window to its decision beside the receiver, 139.8 to 142.7 us alone under MPS, and 215.3 us under time slicing. Sprint 3.6 measured 130.0 us without MPS. Its 99th percentile over the 320 windows of a repetition lies between 187 and 264 us beside the receiver and between 166 and 441 us alone, so three or four windows decide it. From the release of the first slot of a window to its decision it is 1,335.4 us in the median, of which 1,000 us is the span of its three slots. The Python reference sensor on the same schedule takes 2,151.8 us in the median and 4,334.1 us at the 99th percentile. The first decode of a receiver process takes 1,226 to 1,302 us and is a decode of the lead-in; the first release behind it takes 186.4 us in the median. [What the figures say](docs/interfaces/MPS_PACING.md#what-the-accepted-run-measured)

**Four choices are final.** The gate ran five times, and three of the runs changed the design. The fourth was settled with Sprint 4.2 on 2026-11-29.

- **The cold start is apart.** The first accepted run, at commit `3302329` without a lead-in, showed that the first decode of every receiver process takes 1.3 ms against 0.18 ms and costs its schedule two of 960 releases, one overrun and the first of 320 windows. A paced plan now names a lead-in: the first six releases are decoded once more, at their own offsets two periods early, in a book of their own, with no tap, no publication and no observer registered. A decode of the lead-in is no release, no radio record and no sample of a statistic. Every figure of the demonstration and of the paper is computed on the releases of a schedule, and the cold start is a figure of its own. A run without a lead-in is labeled cold and is never pooled with a warm one. [The lead-in](docs/interfaces/MPS_PACING.md#the-lead-in)
- **Two decodes are compared by their input, and never by equal decisions.** The receiver's estimate is not bit-reproducible between two decodes of one grid, as Sprint 5.2 recorded, and the frozen threshold is by its rule the logit of a validation window. In the fourth run one window of 960, which scores 9.2e-05 below the threshold in its usual decode, scored 2.7e-03 above it from another decode, and a check that asked for equal decisions failed. The rule is now the one in the table above. Over the five Spark runs the sensor gave the same score for the same input bytes in 3,687 of 3,687 windows, and 1,104 windows from two decodes lie within 3.68e-03. A decision within about 4e-03 of the threshold is not reproducible on this receiver, and every later statement about decisions carries that tolerance. [The scores of two decodes](docs/interfaces/MPS_PACING.md#the-scores-of-two-decodes)
- **A fault is timed from the announced start of the schedule, and placement is read back.** The first run timed a fault from the start of the receiver process, which prepares for seconds, and applied no CPU affinity. `pilot_ls` now announces the start of its schedule on the host's monotonic clock before the lead-in, the launcher times a fault from it, and every process is checked against the CPUs it was given. [What the first Spark run showed](docs/interfaces/MPS_PACING.md#what-the-first-spark-run-showed)
- **The release of a slot is the end of that slot.** The sprint wrote that the slot of an opportunity begins at its release. The receiver is handed the grid of a slot, so its release is the instant the slot has ended: with the other reading a decision of this run was published 93 us before the last sample it used. Every figure of this sprint is an interval between two times of the host clock, needs no map and stands, and `mps_pacing.py` keeps its bytes. A latency from the first contributing sample, which the demonstration grades, lies 425.8 us above the interval from the first release: 1,760.5 us where this sprint measured 1,335.4 us. [The record](docs/interfaces/MPS_PACING.md#the-record) | [the two clocks](docs/interfaces/DEMO_SCORECARD.md#the-two-clocks)

**What goes to the next tickets.** S4.2 joined releases from `pacing/releases.jsonl` and `radio/radio.jsonl` only and reports the cold start as its own row. S4.6 calibrates with that reduction and declares, before it measures: a tail rule with a sample count that separates a sensor from the scatter between runs, in which the proposed rule gave -13.2, +27.1, -11.6, +2.7 and +1.3 us; how a count of detections treats a window inside the band of the threshold; and what a restart of the sensor costs, about 115 ms in which the receiver's service time rose to 2.3 ms. [Cards](docs/dev/DEVELOPMENT_DEMO.md#phase-s4)

### Sprint 4.2, accepted

Sprint 4.2 reduces the launches of the accepted Sprint 4.1 run to one scorecard. It is offline: it starts no receiver, no sensor and no CUDA work, and it writes nothing into the run it reads.

| Part | What it is |
|---|---|
| The opportunities | A radio job is one offered release, graded against its release plus the configured allowance. A transport block is one decode under its key. A sensing window is declared by the offered schedule and the specification of its branch before the run. Each ends in exactly one state, and a skipped release, a job that never finished, a dropped estimate and a window without a decision stay in their denominators |
| True CRC | The evaluator compares the decoded bytes of every CRC pass with the original block itself. A CRC pass with other bytes is a correctness failure, whatever the receiver recorded |
| The clocks | A record carries its first and its last contributing sample on the radio clock, and releases and decisions are on the host clock. The map between them is `release_is_slot_end`: the release of a slot is the instant the slot has ended |
| The latency | From the first contributing sample of a window to the publication of its decision, cut at consecutive marks into parts that add up: the acquisition, the rest of the last slot, the receiver, the publication, the ring and the stages of the sensor. The PUSCH service time overlaps them and is never added |
| Presence | Only a timely positive of a target-present window is a success. A positive without a target is a false alert whenever it was published. A window within the band of the threshold is counted as published and carries the bounds it could take |
| The cold start | Its own row, from `pacing/lead_in.jsonl` alone. A line of the lead-in is refused as a release, and a run without a lead-in is never pooled with one that has it |
| The standalone replay | The AI-only arm is labeled `standalone_replay`, uses its own clock map and is never a row of the concurrent acquisition. The two are compared by the scores of `mps_pacing.json`, never by equal decisions |
| The second reduction | `evaluation/recount.py` counts every launch again from its raw files, in an interpreter of its own and with no code of the scorecard. The two agree on every integer count, by name |
| The gate | `make accept-s4.2`: eleven cases and 39 checks on the accepted Sprint 4.1 run, and `demo_scorecard.json` with `"graded": false` |

**Accepted on 2026-11-29 (UTC).** `make accept-s4.2` passed on the Spark `spark-ecf8` at commit `fc713c3`, run `s42-spark-ecf8-20261129T223630Z`, on its first run: 51 gate lines and no failure, eleven of eleven cases and 39 of 39 checks, hardware gate closed, 793 unit tests with none skipped. The gate started no receiver, no sensor and no CUDA work, and the 28,849 files of the Sprint 4.1 run that it reduced are as they were. Over the 16 launches of that run, 12,480 offered releases, 12,480 scheduled transport blocks and 3,440 declared windows each end in exactly one state under a unique key, and 250 relations between the counts hold. Every arm with a receiver has 2,880 of 2,880 jobs within its release plus the allowance and 2,880 of 2,880 blocks decoded, by the evaluator's own comparison of 3,504,960 bytes. The concurrent arm and the standalone replay each scored 960 of 960 windows, and the two are never pooled. The parts of every latency add up in whole nanoseconds, no mark lies before its cause, and the two clocks agree on every acquisition. The interval that Sprint 4.1 reported from the release of the first slot is read back in each repetition. The fault arms keep their 2 and 1 skipped releases and their 539 and 94 dropped estimates in their denominators, the cold start is a row of nine runs and 54 decodes, and the second reduction agrees on all 1,355 integer counts. [Contract and results](docs/interfaces/DEMO_SCORECARD.md#what-the-accepted-run-measured)

**Recorded, not graded.** The service levels are proposed, so no figure below is a verdict, and all of them are on validation entries. From the first contributing sample of a window to its decision the cuSense-like branch takes 1,760.5 us in the median, 1,879.0 us at the 99th percentile and 2,067.3 us at most over 960 windows beside the receiver. Of the median, 1,354.4 us are the acquisition and 71.4 us the rest of the last slot, both fixed by the schedule; 187.5 us are the receiver's decode of that slot, at whose end the estimate is ready; 4.1 us the publication; and 142.3 us the sensor, of which the engine takes 98.1 us. About four fifths of the median are fixed by the schedule before a receiver can have the last slot, and of what is left the receiver's decode is the largest part. Under time slicing the median is 1,831.9 us. On the reference runtime it is 3,791.2 us, with 52.7 ms at most, and 8 of 320 windows were not scored. The delay-Doppler branch takes 36,639.6 us, of which 35,033.3 us are the acquisition of its eight periods. With the frozen threshold the cuSense-like branch gives 480 of 480 timely presence and 18 of 480 false alerts by window, between 12 and 24 with the windows inside the band of the threshold, and 60 of 60 and 0 of 60 by episode. The 18 are six windows of five target-absent realizations, the same in every repetition: the operating point of Sprint 3.5 lies inside the target-absent group, and S4.6 sets the one of the demonstration. The position error is 1.97 m in the mean and 1.28 m in the median over 480 windows. [What the figures say](docs/interfaces/DEMO_SCORECARD.md#what-the-accepted-run-measured)

**Two choices, confirmed on 2026-11-29.** Both are final for the tickets that follow.

- **The release of a slot is the end of that slot.** Sprint 4.1 wrote that a slot begins at its release. Its figures are intervals between host times and stand. For a latency from the first contributing sample the sentence fails: the last reference symbol of a window ends 428.6 us into its slot, and a decision of the accepted run was published 335.4 us after the release of its last slot in the median, which would be 93 us before the sample it used. With the release as the end of the slot the first sample lies 425.8 us before the first release, and the Spark gave what that predicts: 1,760.5 us in the median from the first contributing sample, where 1,761 us were expected. The other map stays a named entry, and the reduction refuses it. [The two clocks](docs/interfaces/DEMO_SCORECARD.md#the-two-clocks)
- **A service level carries a status, and a proposed one grades nothing.** The deadlines of 5 ms and 50 ms from the first contributing sample, the allowance of 500 us and the band of 0.05 logit around the threshold are one object of `configs/integration/demo_scorecard.json` with the status `proposed`. Deadlines are inclusive. While the status is `proposed` no latency and no detection rate is graded and no held-out realization is read. S4.6 writes the calibrated object. [Service levels](docs/interfaces/DEMO_SCORECARD.md#service-levels)

**What goes to the next tickets.** S4.3 to S4.6 build the demonstration in two operations on one ordered list of scenarios, decided on 2026-11-29. `continuous` is the default and is what is shown: it loops through every scenario and wraps from the last to the first, and its KPI feed always shows measurements. `test` runs every scenario exactly once and says of each whether it functions. Both are built and both are tested. S4.3 is built first, with both operations, on validation entries under the proposed levels; S4.6 calibrates on that deployment; the graded showing on the held-out episodes follows. The tools of the timed path write their records when a launch ends, so the feed takes the radio figures of a scenario from its finished visit and the decisions as they are published. [Cards](docs/dev/DEVELOPMENT_DEMO.md#phase-s4)

### Sprint 4.3, accepted

Sprint 4.3 deploys the demonstration. One runner, `scripts/run_demo.py`, runs one ordered list of scenarios in one of two operations, and both are the same loop and the same visit.

| Part | What it is |
|---|---|
| The operations | `continuous`, the default: every scenario in list order, and after the last one the first again, until a signal, `--loops` or `--duration` ends it. `test`: every scenario exactly once, each with a verdict, and exit status 0 only when all function. An operation is a row of rules in `evaluation/deployment.py`, and no statement of the code compares its name |
| The scenarios | `scenarios` of `experiments/demo/profile.json`, eight entries that Sprint 4.1 accepted: `dsp_only`, `capture_only`, `ai_only`, `concurrent` (the graded one, read beside those three), `reference_runtime`, `time_slicing`, and the diagnostics `consumer_exit` and `consumer_restart`. Two entries with equal arm, axes and episodes are refused |
| A visit | One scenario in one loop, in `loops/<loop>/<scenario>/`: launched by `scripts/run_m1.py` from the specification of the accepted Sprint 4.1 gate, reduced by the scorecard of Sprint 4.2 through the code of its accepted gate, and counted again from its raw files. A wrap overwrites nothing |
| The verdict | A scenario functions when its launch, its streams, its reconciliation and its second count pass, in that order. The fifth check, `kpi`, belongs to S4.4: the accepted run reported it as `not_built` and never as passed, and since S4.4 it passes or fails |
| The loops | The first loop warms the host and the next three are the graded loops. Every transition and every duration is measured against a bound of the profile. The bounds are `proposed`, so a value beyond one is recorded and fails nothing |
| The gates | 8 of 10 timely positives, 2 of 10 false alerts and 99 of 100 jobs within the allowance, read from one concurrent visit of a graded loop beside its controls, never from a pool. Under proposed levels they are computed and not graded |
| Stop and retention | A first signal lets the visit in flight end, a second interrupts it and leaves it in no count. Three failed visits in a row end a continuous deployment. The graded loops keep every raw record; an older loop may lose its decoded blocks and record archives once their hashes are written |
| Report and replay | `scripts/show_demo.py` reports a finished deployment from its files and replays it without hardware, by counts or by scorecard |
| The gate | `make accept-s4.3`: the pass in `test` first, the loops of `continuous` only when every scenario functions, eight cases and 22 checks, and `advisor_demo.json` with `"graded": false` and `"closes_ticket": false` |

**Accepted on 2026-11-30 (UTC).** `make accept-s4.3` passed on the Spark `spark-ecf8` at commit `6c18693`, run `s43-spark-ecf8-20261130T020053Z`, on its first run: 37 gate lines and no failure, eight of eight cases and 22 of 22 checks, hardware gate closed, 838 unit tests with none skipped. The control is the accepted Sprint 4.2 run, whose 54 files are as they were. The pass in the operation `test` launched the eight scenarios exactly once, in list order, and each functions: 6,714 of 6,714 released blocks decoded to their original bytes, by the evaluator's own comparison of 8,170,938 bytes; every scenario carries the label its entry names, MPS only on one reading of the client list; and the 78 counts that the schedule fixes are those of the accepted scorecard, with the schedule of the accepted Sprint 4.1 run, 960 releases per visit. The operation `continuous` then launched 32 visits, every scenario in list order in each of four loops, with three wraps. All 32 were reduced, counted again and reconciled, and none failed or was interrupted. The launch specification of each scenario is the same in the pass and in each of its four visits of the loops, and both deployments were replayed without hardware, by counts and to the hash of every archived scorecard. Every tool has the bytes that the accepted Sprint 4.1 run froze. [Contract and results](docs/interfaces/ADVISOR_DEMO.md#what-the-accepted-run-measured)

**Recorded, not graded.** The levels, the bounds and the gates are proposed, so no figure below is a verdict, and all of them are on validation entries. A transition from one visit to the next takes 1.3 to 9.4 s, 7.5 s at most across a wrap, against the proposed 30 s, and a visit 11.1 s at most against 120 s; the reduction of a visit takes 0.3 s of it. The three graded loops span 215.2 s, about 72 s per loop. Over the concurrent visits of those loops the scorecard has 2,880 of 2,880 jobs within the allowance, 480 of 480 timely presence and 18 of 480 false alerts by window, and 1,785.4 us in the median and 1,919.2 us at the 99th percentile from the first contributing sample of a window to its decision. Each of those visits has 20 of 20 timely positives, 0 of 20 false alerts and 960 of 960 jobs, which the three gates read and do not grade. The standalone replay takes 1,500 us, time slicing 1,848 to 1,856 us, and the reference runtime 3,838 to 3,849 us with 8 of 320 windows lost in every visit. In the fault scenarios the receiver was never signalled and decoded every released block, 535 to 539 and 79 to 85 estimates were dropped and counted, and the live file keeps the 137 to 138 decisions that the killed sensor had published. These figures repeat what Sprint 4.2 reduced from the launches of Sprint 4.1. [What the figures say](docs/interfaces/ADVISOR_DEMO.md#what-the-accepted-run-measured)

**Two findings of the first hour on the GB10.** Neither failed a check, and both go to S4.6.

- **The first concurrent visit of a session was not clean.** Two deployments by hand preceded the gate. In the first, a pass, the concurrent visit skipped 23 of 960 releases, kept 893 jobs within the allowance and lost 17 of 320 windows. The warm-up visit of the next deployment had 956 of 960, and every concurrent visit after it, the five of the gate included, had 960 of 960. The visit functions, because a verdict grades no service level. A pass has no warm-up loop, and the cause is not established.
- **Two sessions differ by more than the live file could cost.** By hand the concurrent visits took 1,762 to 1,769 us in the median, with the live file on, against 1,760.5 us in the accepted Sprint 4.2 reduction without it. In the gate, half an hour later, they took 1,784 to 1,787 us, and the PUSCH service time of every scenario was 10 to 14 us longer in the median. S4.4 measures the cost of the live file on and off inside one session.

**The choices of the sprint, final with its acceptance.**

- **One loop, two operations.** An operation is a row of rules that one loop reads, and no statement compares its name. `continuous` is the default. A gate deploys the pass first and loops only a list in which every scenario functions.
- **A visit is built from accepted code.** The runner loads the two accepted gate drivers from `tests/integration/` by path and holds no second implementation of a launch or a reduction.
- **A verdict says that a scenario functions, and a status decides what may fail.** A verdict grades no service level, and a check that is not built is never passed. The list, the bounds and the gates carry a status: under `proposed` a bound fails nothing, a gate is not graded and no held-out entry is read.
- **A repetition is one loop.** `--loops N` includes the warm-up loop, the 60 seconds are asked of the graded loops, and a gate reads one concurrent visit beside its controls, never a pool.
- **A stop is orderly.** The first signal lets the visit in flight end, the second interrupts it and leaves it in no count. The sensor writes its live file by default. The first list holds no overload scenario.

**The final choices of Sprint 4.1, in every visit.** A deployment applies them and the accepted run shows each: a new receiver process per visit decodes its lead-in, 6 decodes in each of 35 visits, so the cold start is apart; no check asks two visits for equal decisions, and two visits of a scenario agree on the 78 fixed counts while their false alerts by window are 6 or 7 of 160; a fault is timed from the announced start of the schedule and the receiver is never signalled, in ten fault visits; and the label MPS is given only on one reading that names every CUDA process of the visit, with the sensor warm before the receiver starts. [The final choices of Sprint 4.1 in a deployment](docs/interfaces/ADVISOR_DEMO.md#the-final-choices-of-sprint-41-in-a-deployment)

**What goes to the next tickets.** S4.4 builds the KPI stream of a deployment and the `kpi` check of a scenario, which the runner of the accepted run reported as `not_built`. A feed has the radio figures of a visit when it has ended, about 11 s after its launch, and the decisions of the native sensor as they are published, one line of the live file per scored window. S4.5 attaches the page. S4.6 calibrates the levels, the bounds and the gates on this deployment and decides whether a pass runs a warm-up visit. [Cards](docs/dev/DEVELOPMENT_DEMO.md#phase-s4)

### Sprint 4.4, accepted

Sprint 4.4 derives the KPI stream of a deployment: one aggregator process beside a deployment, off the GPU, that appends a `kpi/v1` record every half second, and the check `kpi` of every visit against its scorecard.

| Part | What it is |
|---|---|
| The aggregator | `python -m ocudu_cuda_isac.telemetry`, a process of its own that the runner starts before the first visit of a deployment, in either operation. It uses the CPU only, with `CUDA_VISIBLE_DEVICES` empty, runs on the CPUs of the tools outside the PHY CPU set, opens the deployment for reading and writes one file, `kpi.jsonl` |
| The record | `kpi/v1`, one line per half second: `operation`, `loop`, the scenario with its position, the visit and its `phase` (`starting`, `running`, `transition`, `ended`), the radio and sensing values, the host samples, the tally of the deployment and the faults of the feed |
| The kinds of a value | `live`: sampled in the window, which holds the GPU, the MPS client list, the PHY CPU load and the decisions of the sensor in flight from its live file. `visit`: reduced when a visit has ended, with that visit and its age. `off`: a stream that the scenario in effect does not produce, shown from the newest visit that produced it. A value that does not exist is `null` with a reason, never zero |
| Always measurements | In `continuous` every record holds a radio and a sensing value from the first visit that produced it on, through every transition and every wrap. `stale` is kept for what was not planned: a held value older than `feed_max_age_s`, a transition or a visit beyond its bound, a sampler that stopped |
| The counts | Per visit, per loop and since the start, by the flat names of the scorecard. The stream counts a visit with code of its own, so the scorecard, the second reduction and the stream are three counts that share no code |
| The check `kpi` | The fifth check of a verdict: the counts that the stream holds of a visit against its scorecard, name by name. `BUILT_LATER` is empty, and no check may be reported as not built |
| The evaluator view | Counts that need the truth of the entries are joined for finished visits only and kept apart under `evaluator` |
| Replay and verify | `--replay` derives the stream of a finished deployment on its recorded times without hardware, also of one that ran before the stream existed; `--verify` compares a stream with the scorecard of every visit |
| The gate | `make accept-s4.4`: the pass and the loops beside the aggregator, the replay of those two and of the two deployments of the accepted Sprint 4.3 run, seven cases and 18 checks, `kpi_stream.json` and `kpi_parity.json` |

**What the gate grades.** That the stream counts what the scorecard counts: for every visit the live stream, the replayed stream and the scorecard hold the same integers. That the feed of the continuous deployment has no stale record and no record without a radio and a sensing value after the first visit that produced it. That the aggregator is no MPS client and no GPU compute process in any inventory of any launch. No latency and no detection rate is graded from the stream. Recorded and not graded: the CPU cost of the aggregator, and short passes of `dsp_only` and `concurrent` in one session with the aggregator on and off and with the live file on and off.

**Accepted on 2026-11-30 (UTC).** `make accept-s4.4` passed on the Spark `spark-ecf8` at commit `e8facf3`, run `s44-spark-ecf8-20261130T192532Z`: 34 gate lines, 33 passed and one is the note of the impact case, none failed; 7 of 7 cases and 18 of 18 checks, hardware gate closed, 890 unit tests with none skipped. The control is the accepted Sprint 4.3 run, whose 75,953 files are as they were. The pass launched the eight scenarios once beside the aggregator and each functions on five checks, the check `kpi` on a record of the live stream. The loops ran 32 visits in four loops with three wraps: 611 records, no fault of the feed and no stale record, the oldest held value 77.0 s against 180 s, the longest transition 9.0 s against 30 s, and from record 64 on, inside the warm-up loop, a radio value and a value of both sensing branches in every record. `kpi_parity.json` has 80 entries, every one equal: the live stream, its replay and the scorecard for the 40 visits of the gate, the replay and the scorecard for the 40 visits of the Sprint 4.3 run. The aggregator is in none of 674 inventories, ran on the CPUs of the tools and used 1.49 percent of one of them. A first run of the gate had passed the same hardware part and failed one case of the unit suite: the unit gate of this sprint left `CUDA_VISIBLE_DEVICES` empty in the process of the suite, and a later case started its sensor without the GPU. [Accepted on the Spark](docs/interfaces/KPI_STREAM.md#accepted-on-the-spark) | [first run](docs/interfaces/KPI_STREAM.md#first-run-on-the-spark)

**Where the time of a window goes.** The decision line of a window and the release line of its last slot carry every stage, so the latency has owners. The cuSense-like branch on the native runtime beside the receiver, three graded loops, 960 windows, none late:

| Owner | What | Median | Share |
|---|---|---|---|
| Air time | The three uplink slots of the window, 1,354.4 us, and the 71.4 us to the end of the last slot | 1,425.8 us | 80.8 percent |
| RAN | The PUSCH chain: 9.2 us from the release to the start of the decode and 177.8 us in the CUDA PUSCH processor | 187.0 us | 10.6 percent |
| Transport | The estimate record, its publication on the ring, the consumer and the submission of the window | 10.4 us | 0.6 percent |
| ISAC | The sensing chain: ingest 20.3 us, kernels 6.2 us, the model on the TensorRT engine 98.2 us, detector and decision 16.0 us | 140.7 us | 8.0 percent |
| | First sample to decision | 1,764.2 us | 2,086.0 us at the 99th percentile, 2,315.5 us at most, against 5,000 us |

After the last sample the window needs 409.5 us, of which the PUSCH chain takes 45.7 percent and the sensing chain 34.4 percent. The reference runtime needs 1,839.5 us for what the native sensing chain does in 140.7 us. The PUSCH service is one figure in these records: the tap delivers the estimate when the processor has returned, so the share of the channel estimator is not timed, and sensing starts after the whole decode. [Steps, percentiles and the work beside a window](docs/interfaces/KPI_STREAM.md#where-the-time-of-a-window-goes)

**Recorded, not graded: the feed is not yet shown to leave the tail alone.** The consumer of the estimate ring sees a record 0.2 us after its publication in the median. Beside the aggregator 4 of 20 visits with the native sensor hold a window whose last record waited more than a millisecond, 5.4 ms at most, and two of those windows are late; without the aggregator none of 19 visits does, and the longest wait is 35.2 us. In each of the five windows the PUSCH job and the sensing chain took their median time. No tick of the aggregator overlaps a gap, and each gap begins 9 to 121 ms after one. The cause is not established, and S4.6 has to find it before it calibrates a deadline. The medians do not move: the arms of the impact case with and without the aggregator differ by 6.2 us in `dsp_only` where two passes of one arm differ by 4.8 us, and the session itself moved by 12 us between two runs of the gate. [Gaps of the consumer](docs/interfaces/KPI_STREAM.md#consumer-gaps-beside-the-aggregator)

**What a development host showed (2026-11-30, two cores, no GPU).** The unit gate passes 36 cases on the standard library alone. The driver, as a rehearsal on the launcher double with the real runner, the real aggregator and the real `sense_host` of the host twin, passes 7 of 7 cases and 18 of 18 checks with its hardware gate open: the pass of eight scenarios and 24 visits in three loops beside the aggregator, every check `kpi` on a record of the live stream, 56 entries of `kpi_parity.json` all equal, no fault of the feed, and an aggregator that used half a percent of one CPU. That host has no `nvidia-smi` and no MPS daemon, so the GPU and MPS samplers are `null` with their reason, and its service times are those of a double. [What a development host showed](docs/interfaces/KPI_STREAM.md#what-a-development-host-showed)

**Choices, final with the acceptance.** The stream counts a visit with code of its own; the evaluator view is on for finished visits and apart; `state` keeps `live`, `stale` and `replay`, and `source` says whether a stream followed its deployment; the runner starts the aggregator; a stale record fails the gate although the settings of the feed are proposed; and the stream carries no maps. [All eleven](docs/interfaces/KPI_STREAM.md#choices-to-confirm) | [contract](docs/interfaces/KPI_STREAM.md) | [KPI catalog](docs/interfaces/KPI.md)

### Sprint 4.5, accepted

Sprint 4.5 shows a deployment on one page. A page server beside a deployment, off the GPU, reads the KPI stream of Sprint 4.4 and sends one frame per record to the browsers that are attached. The picture at the top of this file is that page in the accepted run, at record 524 of the loops, in which the fourth visit of `concurrent` got its verdict. It is `screens/continuous/04-concurrent.png` of that run as the gate archived it, drawn on the Spark by a headless Chromium without a display and without the GPU, SHA-256 `124a52e51d8e8ab83987587f222eeafb1140ab6ded18e5aafaf626c78556eb30`. `python scripts/serve_gui.py --live DIR --snapshot 524 --output FILE` writes its page again from the stream.

| Part | What it is |
|---|---|
| The page | `gui/index.html`: one static file with its styles and its script inside it, no build step, no library and no resource of another host. Its one request is for the events. Its title is "Receiver-conditioned ISAC on CUDA-OCUDU", with the repository name under it |
| What it shows | A rail with the run, the operation, the loop, the phase and the list of scenarios with their verdicts. Three tiles: blocks decoded to the original bytes, the presence decision with its latency against the deadline, and the PUSCH service time beside the sensor against the receiver alone. The latency of one sensing window split by owner. The path of one observation in eight stages, each with the directory of this repository that holds its code or the upstream it comes from. Five panels: radio, receiver estimate, sensing, system and timeline |
| The latency by owner | Air time, RAN and ISAC on one bar, from three values that the stream holds of a visit: the acquisition, the PUSCH service and the time from the notification of the last record to the decision. What is left is one remainder that the page names as not split, and it says that the PUSCH service is one figure |
| The page server | `python -m ocudu_cuda_isac.page`, which `scripts/serve_gui.py` calls: Python standard library, a process of its own with `CUDA_VISIBLE_DEVICES` empty, on the CPUs of the tools, bound to `127.0.0.1`. It opens the page and `kpi.jsonl` for reading and writes no file |
| The frame | `gui-frame/v1`: the server sends frames, not records. A frame is a function of the records of its stream up to its own, so the same stream gives the same frames byte for byte, and the server chains a SHA-256 over every frame it sent |
| A slow viewer | 10 frames per second at most, the newest per tick. Each viewer has a queue of 8 frames: a full one drops its oldest and counts it, and a viewer that takes nothing for 10 s is detached. A reconnect with the ID of the last event resumes with no duplicate |
| Both operations | In `continuous` no panel is empty and nothing prints `n/a` after the first visit, a panel is greyed only for a fault of the feed, and the timeline marks every scenario boundary and every wrap. In `test` the page ends on a table with one row per scenario. A page that is left open follows the next deployment at its address by itself |
| Sources | `--live DIR` beside a deployment, `--replay DIR` at the recorded or an accelerated pace, wrapping by default under the label `Replay`, and `--fixture`, the smoke outputs of Sprint 0.3 without a deployment |
| A deployment with its page | `scripts/run_demo.py --gui on` starts the server. `--gui-viewer remote` or `local` takes only pages that say where they are, `--gui-wait` waits for one and deploys nothing without it, and `bench.page` of the manifest records who was attached and from where |
| Screens | `--screens OUT`: the page of every scenario, of a wrap and of the table of verdicts, each as one file with its frame in it and as a picture, with the stream and the command that write the same bytes again |
| The gate | `make accept-s4.5`: the two streams of the accepted Sprint 4.4 run through the page server, then the pass and the loops with the page attached from a second machine, the inventory, the arms page off, remote and local, and the screens. Eight cases, `live_gui.json` and `gui_impact.json` |

**What the gate grades.** That the frames a server sent are those that the stream gives again, so that every number on the page can be made again from `kpi.jsonl`. That a viewer is recorded where it said it is, and that what the host sees of its connection does not contradict it. That the server is no MPS client and no GPU compute process, runs outside the PHY CPU set and writes no file. No latency and no detection rate is graded from the page. Recorded and not graded: the three arms under the operation `continuous`, with the PUSCH service times, the cuSense boundary, the late windows, the windows whose last record waited more than 100 us for the consumer, and the clients of the GPU.

**Accepted on 2026-12-01 (UTC).** `make accept-s4.5` passed on the Spark `spark-ecf8` at commit `37b2a68`, run `s45-spark-ecf8-20261201T181418Z`, on its first run: 40 gate lines, 39 passed and one is the note of the impact case, none failed; 8 of 8 cases and 22 of 22 checks, hardware gate closed, with browsers and with pictures, 948 unit tests with none skipped. The control is the accepted Sprint 4.4 run, whose 93,756 files are as they were; its two streams were played through the page server first, without hardware. The pass launched the eight scenarios once with a browser on a second machine attached through an SSH tunnel, and each functions on five checks: the server sent 154 frames for 154 records, and the page ended on the table of verdicts. The loops ran 32 visits in four loops with three wraps: 615 frames for 615 records, none left unsent and none lost by the viewer, 1.94 frames per second against 10 at most, and from record 19 on none of 596 frames prints `n/a` or holds an empty panel. For both deployments the digest that the server chained over the frames it sent is the one that the page logic gives again from `kpi.jsonl`, and `--verify` finds every count of the 32 scorecards of the loops in the stream that the page showed, 3,220 integers. The page server is in none of 674 inventories of 40 launches, ran on the CPUs of the tools with no visible device, read two files and wrote none. Nineteen screens are archived, each a page with its frame in it and a picture. [Accepted on the Spark](docs/interfaces/LIVE_GUI.md#accepted-on-the-spark)

**Performance validation: the page leaves the timed path where it was.** Recorded and not graded. One tool, `summarize_demo_results.py`, read both columns from the decision lines and the release lines of the two accepted runs.

| What | With the page, Sprint 4.5 | Without it, Sprint 4.4 |
|---|---|---|
| First sample to decision of a cuSense-like window in `concurrent`, median of the three graded visits | 1,764.6 us | 1,764.2 us |
| Its 99th percentile and its maximum, the largest of those visits, against 5,000 us | 2,240.3 us and 2,770.1 us | 2,086.0 us and 2,315.5 us |
| RAN: the release to the start of the decode, and the PUSCH service of the last slot of the window | 9.3 us and 175.6 us | 9.3 us and 177.8 us |
| Transport: the estimate record, the ring, the consumer and the submission | 10.8 us | 10.5 us |
| ISAC: ingest, kernels, the model on the TensorRT engine, detector and decision | 141.1 us | 140.7 us |
| Median PUSCH service of the seven scenarios with a receiver | 175.6 to 182.1 us | 178.0 to 180.0 us |
| Jobs beyond the allowance of 500 us in the loops | 270 of 26,880 | 198 of 26,880 |
| Late windows of the native sensor, loops and pass | 1 of 4,790 | 1 of 4,786 |
| Derived processes, share of one CPU of the tools | Aggregator 1.50 percent, page server 0.46 percent | Aggregator 1.49 percent |

No median moves: the latency of a window by 0.4 us, and the PUSCH service of a scenario by -4.1 to +3.2 us, -0.4 us in the mean of the seven. Of the 1,764.6 us, 1,425.8 us are air time, 184.9 us the PUSCH chain, 10.8 us transport and 141.1 us the sensing chain. The share of jobs beyond the allowance follows the session and not the page: in the six short deployments of the impact case it is 1.47 percent of 7,680 releases with the page off, 0.59 percent with the page on the second machine and 0.74 percent with it on the Spark. [Performance validation](docs/interfaces/LIVE_GUI.md#performance-validation)

**The three arms resolve no cost of the page.** Six deployments of `dsp_only` and `concurrent` in one session, mirrored: page off, remote, local, local, remote, off. The median PUSCH service differs from the arm without a page by -0.3 and +1.5 us with the page on the second machine and by +3.6 and +0.4 us with it on the Spark, where two deployments of one arm differ by 7.6 and 7.9 us. One thing these arms could not show: a browser was open on the desktop of the Spark through all six, so `nvidia-smi` lists the same five graphics clients behind every arm, and what a browser on the GB10 adds is not isolated. [The three arms](docs/interfaces/LIVE_GUI.md#the-three-arms)

**The tail is still open.** The consumer of the estimate ring sees a record 0.1 to 0.5 us after its publication in the median of a visit. In the gate 4 of 8,607 windows of the native sensor waited more than 100 us, 3.5 ms at most, and that one window is late: 5,090.0 us against 5,000 us. All four lie in deployments with the page on the second machine, 6,069 windows; the arms without a page hold none in 1,266 and those with the page on the Spark none in 1,272; and the accepted Sprint 4.4 run, which had no page, holds two in 6,704. These counts resolve nothing about the page. They say that the gaps of Sprint 4.4 are still there, and they take one lead away: the five gaps of this sprint begin 122 to 424 ms after the start of the last tick of the aggregator, across its half second, where those of Sprint 4.4 began 9 to 121 ms after one. S4.6 finds the cause before it calibrates. [The tail beside the page](docs/interfaces/LIVE_GUI.md#the-tail-beside-the-page)

**How the page is shown.** From a second machine through an SSH tunnel, or in a browser on the Spark: three commands or two, in [Live page of a deployment](#live-page-of-a-deployment-sprint-45-accepted). The gate needs a person twice, for the browser on the second machine and for the one on the Spark, and prints each step in a line that begins with `HAND`; `LOCAL_BROWSER=` lets it start and end the browser of the Spark itself, and `VIEWERS=stand-in` and `PNG=off` run it without a person or without a browser that draws and leave it open. [Steps of the gate](docs/interfaces/LIVE_GUI.md#the-gate)

**What the first showing with a person taught.** The Spark has a static address and no DNS entry, so the tunnel is `ssh -N -L 8765:127.0.0.1:8765 cuda-isac@130.127.199.11`, where the runner prints the host name. A page fills as the list is visited: in the pass by hand before the gate it was reloaded twice in its first 20 s, which the server records as three attachments and no refusal. And the page on the second machine did not ask for 205 s, which a tab that is not in front or a machine that sleeps explains and the record cannot tell apart, so the second remote arm of the gate waited 150 s: 76 s for the page on the Spark to be closed and 74 s for the other one to ask again. [What the first showing taught](docs/interfaces/LIVE_GUI.md#what-the-first-showing-taught)

**What a development host showed (2026-11-30, two cores, no GPU).** The unit gate passes 39 cases on the standard library alone, on Python 3.11, 3.12 and 3.13. The driver, as a rehearsal with the real runner, the real aggregator and the real page server as processes on the launcher double, a reader in place of each browser and a program that writes a picture in place of the one that draws, passes 8 of 8 cases and 22 of 22 checks with its hardware gate open. The server of the loops sent 32 frames for 32 records, its digest was made again from the stream, and it used about one percent of one CPU. A headless Chromium opened the served page, requested the page and its events and nothing else, and followed the next stream at its address without a reload. That host has no receiver, no GPU and no SSH tunnel: its service times are those of a double, and it says nothing of what a browser on the GB10 costs. [What a development host showed](docs/interfaces/LIVE_GUI.md#what-a-development-host-showed)

**First run of the rehearsal on the Spark (2026-12-01).** Before the gate, the builds verified, the unit gate passed its 39 cases and the tests of the gate runner their 9. The rehearsal passed 8 of its 9 cases: the driver graded 8 of 8 cases and 22 of 22 checks there, and the ninth case compared the note of the impact arms with what a host without `nvidia-smi` prints. The Spark has the tool, and the driver listed six graphics clients of its desktop behind each arm. The case was wrong and the record was right. The rehearsal now reads no listing tool of its host: a double answers behind each arm, and a tenth case words the readings for a host without a listing, for the Spark as it was, and for the gate. The desktop of the Spark held a browser before any page was open, so the gate now says to quit it between the arms. [First run of the rehearsal on the Spark](docs/interfaces/LIVE_GUI.md#first-run-of-the-rehearsal-on-the-spark)

**Choices, final with the acceptance.** The server sends frames and the page logic is in Python, where the card says that it pushes records; the maps, the magnitude of the estimate and the parity of the two estimates are left out, since the stream holds none; the page server is off unless a deployment is told `--gui on`; where a viewer is, is declared in the address and observed from the connection; the archived screens are drawings of recorded frames by a headless browser, tied to the showing by the digest; the page follows the next stream at its address; and the settings of the page server are proposed. [All eleven](docs/interfaces/LIVE_GUI.md#choices-to-confirm) | [contract](docs/interfaces/LIVE_GUI.md) | [KPI catalog](docs/interfaces/KPI.md)

### Sprint 4.7, accepted

**Accepted on 2026-12-09 (UTC).** `make accept-s4.7` passed on the Spark `spark-ecf8` at commit `61be9a3`, run `s47-spark-ecf8-20261209T020729Z`, on the first run of the gate, from 02:07 to 02:42 UTC: 53 gate lines, 49 passed and four are notes, none failed and none was skipped. The driver passed 8 of 8 cases and 35 of 35 checks with the hardware gate closed. The demonstration suite ran 976 tests in 26.2 min and skipped none, the twin suite 61, and the unit gate 35 on the record in the tree, none skipped. The three deployments with the seeded faults took about 8 min. [Contract](docs/interfaces/DEMO_GUARD.md), [card](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s4-7).

- **The record.** `experiments/demo/baseline.json` is version 1 of `demo-baseline/v1`, `84546392ec4da16a`, written at 02:36:38 UTC at the accepted tree: 10 frozen files, 89 files of the three native trees, 108 files of the demonstration suite with 976 cases in 69 modules, 127 shared files, 36 Makefile recipes, 104 schema names and the launch specification of the eight scenarios. From the GB10 it holds the six tools of the adapter, the nine units of the cuSense plan, the model `f79cf8e924990703` and the engine `fd836c2d5333b525`, the recorded inputs by their place in the checkout, the 78 counts that the schedule `f1a16f85962e0311` of 960 releases fixes, and the reference.
- **The reference.** The 959 O3 records that `obs_tail` kept of `capture_only` in the graded loop, `b8b6496cb3a2f0d1` with their consumer record, lie under the run of the gate. `sense_host`, native on TensorRT, scored 319 windows of them, with logits from -8.867373 to 18.293373, and the record keeps the digest of the input, the logit and the location cell of each.
- **What was graded: function.** Each of the three deployments ran 16 visits and every one functions. Behind the record, 13,401 of 13,401 released blocks decoded to their original bytes on the resident CUDA path, and 13,388 of 13,388 behind the faults. The 78 fixed counts, the schemas of the 12 files of a deployment and of a visit, the launch specification of each visit and the bytes of the launched adapter tools are those of the record. In both replays all 319 windows were given the input of the record, by its digest, and each has its logit with a largest difference of 0: on this GPU and engine the same input gives the same logit bit for bit, where the card allows 1e-6.
- **The checks.** `static` compares a tree with the record on any host in under a second. `built` verifies the builds and the recorded inputs of the Spark. `deployed` runs one warm-up loop and one graded loop and replays the reference records. `lock` says whether the host is free, and `./start-demo.sh` deploys nothing while a run of the study holds it.

| Seeded fault | Where | Caught by |
|---|---|---|
| A changed comment in `native/sense_core/host/sense_host.cpp` | A copy of the tree, 384 files | `static`, as amended under rule G3, and `built`: the receipt of the sensing core no longer verifies against the sources |
| `"cadence_hz": 4` in the profile | The same copy | `static`, which names the file under rule G2 |
| A second CUDA process, `sense_host` warm as a client of the MPS daemon | The GPU | `lock`, which names the process |

Each was reverted or ended and the check passed again, the demonstration deployed once more behind them, and `git status` said after the gate what it said before it.

**Two suites.** `tests/suites.json` lists the 69 test modules of the demonstration, and every other module is of the twin suite. A ticket runs the twin suite, and the tests of the demonstration are validated at the end of a stage, not with every ticket. That is safe because no ticket of the study may change what the demonstration runs, and the twin suite holds the check that proves it: `static` fails on a frozen file, a native source or a test of the demonstration that changed. A pass of the demonstration suite leaves a receipt with the hash of every file it ran on, and `static` says from it whether the suite is owed before its time: it is when a file that a deployment runs changed, and it is not for a patch that only adds files or changes documents. [How the two suites are used](docs/dev/DEVELOPMENT.md#two-unit-suites)

| Suite | Command | Modules | Tests | On the Spark | On a development host |
|---|---|---|---|---|---|
| Twin | `make test` | 4 | 62 | 11 s, with the 61 tests of the gate | 16 s |
| Demonstration | `make test-demo` | 69 | 976 | 25 to 26 min, none skipped | 30 min with PyTorch, on two cores |

**Performance validation (recorded, not graded).** No latency is graded by this sprint: the service levels stay `proposed` until stage T8. The medians of the graded loop of each of the three deployments, in us:

| Figure | Record | `deployed` | Behind the faults |
|---|---|---|---|
| `concurrent`: PUSCH service | 178.4 | 180.7 | 180.6 |
| `concurrent`: cuSense boundary | 150.2 | 147.4 | 147.2 |
| `concurrent`: first sample to decision | 1,769.7 | 1,768.2 | 1,767.8 |
| `ai_only`: first sample to decision | 1,500.1 | 1,498.6 | 1,497.3 |
| `time_slicing`: first sample to decision | 1,838.6 | 1,839.6 | 1,862.0 |
| PUSCH service over the seven scenarios with a receiver | 174.8 to 181.1 | 177.0 to 181.8 | 169.9 to 182.8 |

No median moved beyond its proposed tripwire, 30 us for the PUSCH service and 50 us for the cuSense boundary. For comparison, the accepted run of Sprint 4.5 recorded 175.6 to 182.1 for the PUSCH service, 1,764.6 for `concurrent` and 1,501.5 for `ai_only`.

**What the first run taught.**

- **An interpreter named by a relative path.** `make test-demo PYTHON=isac/bin/python`, run before the gate, failed one of 976 tests: `make` puts a `PYTHON` of its command line into the environment as it was typed, and the test of `scripts/run_smoke.sh` starts that interpreter from a scratch directory, where `isac/bin/python` names nothing (status 127). The gate was not affected, since it names the interpreter by its full path. The runner now makes such a name absolute and the twin suite holds the case.
- **The times.** The demonstration suite takes 25 to 26 min on the Spark with its eight rehearsals, where the documents said 15, and a deployment of two loops takes about two and a half minutes, where they said five. The gate took 35 min.
- **After the gate.** The record was committed as `aeb4586`, together with the fix of the runner. Since that fix changed `scripts/run_tests.py`, `static` names the file as touched and the demonstration suite as owed on the Spark until its next full pass. Both are notes.


### Sprint 5.1, accepted

**Accepted on 2026-12-09 (UTC), as a build acceptance.** `make accept-s5.1` passed on the Spark `spark-ecf8` at commit `c9f3881`, run `s51-spark-ecf8-20261209T190901Z`, from 19:09:01 to 19:13:56 UTC: 107 gate lines, 96 passed and 11 are notes, none failed and none was skipped. The driver passed 10 of 10 cases and 50 of 50 checks with the hardware gate closed. The quick check `make du-check` had passed at the same commit two minutes earlier, run `s51-quick-spark-ecf8-20261209T190639Z`, in 1 min 21 s. Sprint 5.1 is the first sprint of stage T1 of the digital twin study, implementation index DT-02. It runs the DU of the pinned source in place of the staged harness: the scheduler of the DU issues the grants, its processors decode, and the observer exports, with no UE and no core attached. The same index holds the upper-PHY grid ingress and the monolithic launch profile of Sprint 5.4, and the first pass of Sprint 5.6, the host-state record and the tuning ledger. Latency is recorded and not graded. [Contract](docs/interfaces/DU_GRANTS.md#accepted-on-the-spark), [card](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-1), [host state and tuning ledger](docs/interfaces/HOST_TUNING.md), [launch profiles](experiments/splits/README.md)

| Arm | Blocks, tap | Offered grants | Members of the set | Decoded to their bytes | Failed, CRC failure fixture | Outside the set |
|---|---|---|---|---|---|---|
| `inner_off` | 10 to 33, off | 600 | 443 | 380 | 63 | 157 |
| `wide_off` | 10 to 41, off | 6,600 | 4,725 | 4,050 | 675 | 1,875 |
| `inner_on` | 10 to 33, O3 | 600 | 425 | 364 | 61 | 175 |
| `wide_on` | 10 to 41, O3 | 600 | 444 | 381 | 63 | 156 |

- **What was graded: function.** Each launch started as the split `monolithic` with the ingress `upper_phy_grid`, closed itself at its declared grants and ended with status 0. `grants.jsonl` and `radio.jsonl` hold every offered grant exactly once under a key of its own, counted again in Python and with `wc` and `sort`, and `wide_off` passed frame 1023 while its absolute slot went on counting. Every admitted member ended as its stimulus says: a known payload as the bytes of its transport block, a grant of the CRC failure fixture as a failed CRC, read below the MAC, with the tap off and on. There was no stale read, no stale or duplicate result, no retransmission and no grant without a result at the close. A second reader recovered one decode with `sha256sum`.
- **The receiver's estimate on live allocations.** With the tap on, 411 and 422 decodes were expected and 411 and 422 estimates were captured on the copy stream `producer`, none absent and none refused. 14 of 425 and 22 of 444 admitted members were not captured, because the capture of the grant before them was still open, which the contract allows until S5.3. Against the matched estimator on the stored grid of the same grant, 68 estimates lie within the tolerances of Sprint 5.2: 24 of the class `flat` at an NMSE of 0, 21 of `varying` at 2.5e-09 at most and 23 of `noisy` at 1.3e-08 at most, under a bound of 1e-06.
- **The demonstration behind it.** The guard ran `static` first, `built` after the rebuild of both adapters, whose six tools came back with the bytes of the record, and `deployed` last: 16 visits function, 13,431 of 13,431 released blocks decoded to their original bytes on the resident CUDA path, and 319 of 319 windows of the reference records have the logit of the record with a largest difference of 0. Recorded and not graded, `concurrent`, now and in the record, in us: PUSCH service 178.2 and 178.4, cuSense boundary 146.2 and 150.2, first sample to decision 1,764.7 and 1,769.7. No tripwire was passed.

- **The binary.** `du_gnb` is `apps/gnb/gnb.cpp` of the pin, compiled as it is, with a project O-DU unit and with one function of the pinned scheduler corrected by one call. The pin's application takes a project radio unit through its factory, and the scheduler's result and the receiver's result are reached by interposition at link time. No source of the pin is edited, the patch series is unchanged, and the accepted builds are not written to: the correction is a hunk that the DU build applies to a copy of one source, whose object it links in front of the scheduler's archive.
- **The binding.** Every grant of the scheduler gets an identity: epoch, absolute slot, cell, UE, allocation, HARQ process and the generation of the grid it was dispatched with. The result of its decode is keyed to that identity below the MAC, where the CRC is the true one. An old result never attaches to a newer allocation, and a grant without a result has a counted terminal state.
- **The declared set.** The transmit grid of a grant must exist before its slot, so the launch profile declares the grants the scheduler may issue: two allocations over the six uplink slots of a frame, 12 members. The accepted tools of Sprints 2.1 and 2.3 prepare their stimulus offline: three classes that decode, which are the three parity classes of Sprint 5.2, and a CRC failure fixture. A grant outside the set ends as `no_stimulus`. The PRACH takes most of slot 19 and a PUSCH with UCI is no member, so five of the six uplink slots of a frame carry members and 71 to 74 percent of the grants of a launch were members.
- **Two parts.** The side that reads the scheduler's result includes no header of a PHY, and the build compiles it with those headers removed from its include path. It is the part that moves with the L2 to the over-the-air host, and the receipt lists every upstream symbol it uses.
- **The five runs before it.** The first, a full gate, ended in the pinned source at every launch: the receiver's side connected the results of the upper PHY a second time, and the pin takes one connection. The second showed a DU that starts, keeps real time and writes its records, and a scheduler that issues no grant: the configuration of an arm gave it two equal block sizes, which the scheduler of the pin reads as an empty range. The third lost its run directory to a deletion while its driver ran. In the fourth, three of four launches saw two grants of the fallback scheduler and then none, although one of the three ran the configuration of the launch that passed: the pinned scheduler serves a UE no more when its configuration is confirmed before its contention resolution is acknowledged, and the test mode confirms it in that order in some launches. Each was corrected the same day, and the fifth was the quick check that passed two minutes before the gate. The first, the second and the fourth had one shape: a property of the pin was taken from an interface or a configuration and not from the source that uses it. The unit gate now reads the lines of the pin that each correction rests on and fails with the file and the line where one changed. [The first](docs/interfaces/DU_GRANTS.md#the-first-run-on-the-spark), [the second](docs/interfaces/DU_GRANTS.md#the-second-run-on-the-spark), [the fourth](docs/interfaces/DU_GRANTS.md#the-fourth-run-on-the-spark)
- **The correction of the scheduler is linked, and has not yet acted on the Spark.** The DU build reads its own link map, and every report names the seam `scheduler_attach` as installed. In the eight launches of the quick check and of the gate the test UE was established 5.4 to 7.0 ms after its RRC setup, which is the order of a UE on the air, and the seam counted no call. In the fourth run three of four launches had taken the other order, at 1.5 ms. Why none of the eight did is not established. On a development host the correction acted in 7 of 17 launches of `du_gnb`, each of which was served, where the gNB of the pin as it is starved in 4 of 8. A launch on the Spark that takes that order writes a `NOTE` under its arm. [The corrected scheduler](docs/interfaces/DU_GRANTS.md#the-corrected-scheduler)
- **A gate tests what its patch can have changed.** The gate took 4 min 55 s. Its first run had taken 31 min, 24.6 of them in the demonstration suite, on tests of code that the patch could not reach. The gate now runs the twin suite once, 143 tests in 79 s with none skipped, and the tests of the demonstration only where a file changed that a deployment runs. For the 13 files that the guard named, each added by the study under `native/` or a README that gained lines, the rebuild of both adapters and the check `built` are the test, and the suite stays owed for the end of stage T1. A launch that does not serve its UE is stopped at a deadline of its own and no longer after two minutes. [What the gate of a ticket tests](docs/dev/DEVELOPMENT.md#what-the-gate-of-a-ticket-tests)
- **Recorded, not graded.** The time from the grid of a slot to its result has a median of 242 to 251 us in the four arms and a 99th percentile of 638 to 706 us in three of them. `inner_off` holds one stall: seven results among ten grants in a row took 2.9 to 7.7 ms, at the time the radio unit logged six late requests. The quiet-host check called the host not quiet, with a desktop session, two browsers and a second compute client on the GPU. The tuning ledger holds no line.

### Verified configuration

| Item | Value on the accepted host |
|---|---|
| Host | DGX Spark `spark-ecf8`, aarch64, Ubuntu 24.04.5 LTS, kernel 7.0.0-1025-nvidia |
| GPU | NVIDIA GB10, compute capability 12.1, driver 580.178.04, CUDA toolkit 13.5 |
| CPU | Cortex-X925 on CPUs 5-9 and 15-19, Cortex-A725 on CPUs 0-4 and 10-14, every governor `performance` |
| Native toolchain | GCC 13.3.0, CMake 3.28.3, `nvcc` 13.5.37 |
| OCUDU | 26.04.0 at `27e84cb3da` (`nvcuda_accel_02`), Release, CUDA architecture 121, `-mcpu=neoverse-v2` |
| Adapter | `grant_fixture` `7a0e1c8ec1a0`, `grid_apply` `158644b5a177`, `replay_pusch` `d2bcc09539c3` and `pilot_ls` `c3a214c2869c` in `build/ocudu-adapter`, compiled and linked like the accepted `pusch_e2e_pipeline_test` `e49b2b81e28a` |
| Python | 3.12.3 in the repository-local `isac` venv |
| PyTorch | 2.15.0+cu132, the PyPI aarch64 wheel, compiled for sm_80 through sm_120 |
| Sionna and Sionna RT | 2.2.0 and 2.2.0, built from `ext/` |
| Mitsuba and Dr.Jit | 3.9.1 and 1.5.0 |
| Episode trace | Sionna RT on the Mitsuba variant `llvm_ad_mono_polarized`, deterministic solvers, seed 42, on the CPU |
| NumPy and SciPy | 2.5.5 and 1.18.1 |

`environments/full-constraints.txt` records the complete third-party set. The unit suite, the replay fixture and the CPU simulation probe also pass on an x86_64 Ubuntu 24.04 host without a GPU. The core checks ran there on Python 3.11, 3.12 and 3.13. The Sprint 2.1 comparison ran there against a CPU-only build of the pinned OCUDU source and wrote the same record bytes as the Spark. The Sprint 2.2 driver ran there with a stand-in for the fixture adapter and wrote the same bytes for the reference pair as the Spark. The Sprint 2.3 driver ran there against a CPU-only build of the pinned OCUDU source: the Sprint 2.2 driver traced the pair again with the real adapter, the pair and the six grant grids have the hashes the Spark recorded, the native result equals the Python reference on all 1,645,056 elements, and the 48 stored grids have the bytes the Spark stored. [Accepted run](docs/interfaces/GRID_APPLY.md#accepted-run)

### What the gates reject

The gates were tested for what they refuse, in the unit suite or in an end-to-end negative run.

- **S0.1** refuses a system interpreter, packages that leak in through `PYTHONPATH` or the system site-packages, a project install that is not editable from this checkout, and a moved or incomplete venv.
- **S0.2** refuses a source tree that is off its pinned commit or has an edited tracked file, an installed Sionna file that differs from the pinned tree, a missing LLVM or CUDA backend, and a traced channel that deviates from free space. The file comparison matters because two Sionna RT commits both report version 2.2.0.
- **S0.3** refuses malformed or ambiguous fixtures, unknown or duplicate sequence IDs, a mismatched clock, and outputs that differ on repeat.
- **S1.1** refuses another platform under the Spark profile, an `nvcc` that cannot emit the GPU architecture, a cache value that differs from the recipe (including `CUDA_ACCEL_FOUND=FALSE`), a CUDA source compiled for another architecture, a PUSCH test compiled without `ENABLE_CUDA` or the CPU target, an executable without linked device code, binaries that differ from the build receipt, and an OCUDU source that is not pristine. A missing development library stopped two real runs in the configure step.
- **S1.2** refuses, in the unit suite and in a rehearsal against a stand-in for the native test: a workload other than the Table II row, fewer than 200 CRC passes on either path, a CRC disagreement, a byte mismatch, an output guard failure, a GPU path without resident timing or the producer-owned grid on every measured frame, a missing or non-finite service time, a transcript that is truncated, repeated or of zero iterations, a run that was not pinned to CPUs 5-9,15-19 or could see another GPU, and a build that Sprint 1.1 did not accept. A GPU path that is slower than the CPU path is recorded and not refused. An uncommitted tree stopped one real run.
- **S2.1** refuses, in the unit suite: a grant with an invalid DM-RS or receive port, an allocation outside the bandwidth part, a repeated pilot, DM-RS symbols the standard does not give for the allocation, and a payload that does not match the transport block size, each before a grid is allocated. A store entry is refused when a file differs from its hash, when a stored index or reference symbol is not the grant's own, when a grid occupies an element the grant does not, and when a pilot differs from its reference symbol. Against doubles of both transmit references the integration driver fails the check that names the fault: a differing transport block size or coding, a shifted or incomplete grid, a wrong pilot or data symbol, a failed receiver CRC, and a reference that cannot run, which is a failure and never a skip. The adapter builder refuses an OCUDU build without a Sprint 1.1 receipt, a build from another source or generator, and an adapter whose sources or OCUDU build changed after its receipt. The accepted run holds one real negative: the grid built with the pinned test's DM-RS reference point fails the receiver's CRC on the offset grant.
- **S2.2** refuses, in the unit suite: a schedule on a slot that is not an uplink slot, a pattern that does not repeat in a frame and a payload rule other than the fixed block. An episode entry is refused when a byte changed, when an array is missing, incomplete or has other axes, when its opportunities, grants or axes differ from what the embedded grant yields, when a value is not finite and when the present case equals the absent one. A set is refused when an episode is outside the group of its trajectory, when a trajectory is in two groups and when the assignment changed. Against doubles of the ray tracer and the adapter the integration driver fails the check that names the fault: a channel that moves the other way, a reversed receive order, a disagreement with the solver, a failed receiver CRC, pilots of another slot and a missing Sprint 2.1 record. On the Spark the loader refused four damaged copies of the accepted pair.
- **S2.3** refuses, in the plan check and in the native core, before a grid is touched: a run without a gain, a gain that is zero, negative or not finite, two gains in one run, a gain more than 1e-6 off `1 / sqrt(reference_power)`, an override on a run that reads an entry, a transmit grid whose hash is not the bound one, an opportunity without a bound grid, a grid on another carrier and a transmit grid that is nonzero off its grant's elements. An owned grid refuses a read before it is ready, a stale generation, a second release and a consumer of another allocation. The reader refuses a stored grid that differs from its digest and names any file or field the receiver side must not see. All 35 mutations of the native core fail a unit case. With the unit cases bypassed, eleven of twelve mutated tools fail the integration driver on the development host, and the twelfth fails its unit case. Against a double of the tool the driver fails the check that names the fault: a gain that misses the noise, a gain in single precision, reversed receive planes, an unrounded grid, the grid of another slot, another noise for the second case, a leaked file or field, a stale digest and a tool that refuses nothing. On the Spark the plan check and the native tool refused seven gain rules, six binding rules and a grid on another carrier, each with status 2 before a file was written.
- **S2.4** refuses, in the plan check and in the native tool, before a processor is created or a file is written: a transport block of another size than the record gives or with another hash, a grant record that was edited after its grid was bound, a grant without a record, an opportunity in another slot than its grant or listed twice, an unknown backend, an observer on the control run and a channel plan with another hash. The dispatch core refuses the same key twice, a grid that is not ready, a stale generation, another grant record and a grid whose values changed. The reader refuses a record with an unknown field, a repeated key, decoded bytes that differ from their hash and a record that names another grid than its opportunity. The driver fails a decode whose stated outcome its own comparison does not confirm, a fallback to the host path and a host rehearsal that claims a pass. These were shown in the unit suite and against doubles of the tools, and the refusals of the native tool in the rehearsal.
- **S3.1** refuses, in the plan check and in the native tool, before a processor is created or a file is written: a tap that does not exist, a replay plan that is not the control plan or has another hash, a grant without a sensing source or with two, a source bound to another grant record or with a pilot outside the allocation, a source record or an array with another hash, a configured pilot with zero reference power, a second port and an antenna map that does not fit the receive planes. The reader refuses an observation that names another grid than its opportunity was filled with, a payload or a validity mask that differs from its hash, a record with a field outside the observation contract and an observation in a run without a tap. The gate refuses a control that Sprint 2.4 did not accept, an accepted executable with other bytes, and a tapped CUDA decode that fell back to the host path.
- **S2** as a whole is refused by the audit when a verdict is missing or is a rehearsal, when a gate did not consume the run of the one before, when the adapters were not built against one CUDA build or a tool changed between the runs, when a plan binds other files than the entry, when a decoded grid is not the stored one, when a decoded byte differs from the archived block and when a decode did not run the path it was requested on.
- **The gate runner** refuses an uncommitted tree, an empty test run, a skipped test on a simulation host, and an evidence directory that already exists.

### Open items

- **Demonstration set.** `configs/episodes/demo_set.json` is the initial configuration: 350 matched pairs, about 7 GB, a grid of 50 by 34 cells over 6.78 by 10.06 m, nine trajectories. It was judged sufficient to start on 2026-11-20 and will be tuned once the remaining components are built, so it keeps the status `proposed`. `make episode-set` traced it on the Spark on 2026-11-22 (`data/episodes/demo-set-20261122T022210Z`), and Sprint 3.4 trained on it. The accepted Sprint 3.4 run names that directory by absolute path, so it must stay where it is. The target-absent runs of a set differ by their noise only.
- **Payload.** The stored episode entries carry the transport block of the base grant at every opportunity (`payload: fixed`). Sprint 2.4 builds a transport block per opportunity (`per_opportunity`) on the slot grants and records the rule of every run. It is accepted, and no stored episode set carries such blocks yet.
- **Fixture adapter teardown.** The loopback of `grant_fixture` destroys its processor before its workers are joined and can end in a segmentation fault on a loaded host. The fix is one moved line. It changes the hash of an accepted executable, so apply it together with `make accept-s2 RERUN=1`. Until then a Sprint 2.1 or 2.2 gate that reports `the fixture adapter exited with status -11` is run again on a quiet host.
- **Fill time.** One grid of 4 by 14 by 612 elements takes 1.44 ms to fill on one core of the Spark, and a slot lasts 0.5 ms. About nine tenths of that is the readback digest and not the arithmetic: on a development host the channel application takes 123 us and the digest 1,069 us. The value is recorded and not graded. S4.1 prepares each grid ahead of its slot and leaves the digest out.
- **Next step.** Development restarts with the digital twin study of paper 1, and what Sprints 0 to 4.5 built stays what is shown: `make demo-page` on the Spark, or `make gui-replay` on a recorded deployment without the hardware. The first sprint is S4.7, a guard that proves at every later acceptance that this demonstration still deploys: it is accepted ([Sprint 4.7, accepted](#sprint-47-accepted)), and with it stage T0. S5.1 `du_grants`, the first sprint of stage T1, is accepted as well ([Sprint 5.1, accepted](#sprint-51-accepted)). The next step is DT-03, S5.3 `du_soak`, on the DU of S5.1. S4.6 was deferred on 2026-12-07 to the paper-writing stage. There it finds the cause of the tail below, declares the rules, then calibrates the radio allowance, the sensing deadline, the tail rule and the bounds of a deployment, with the reduction that Sprint 4.2 reconciled, on the tuned host. The graded showing on the held-out episodes follows it and closes S4.3. Until then every item below that names S4.6 stays open, and the service levels stay `proposed`. Sprint 3.6 measured the sensor alone and Sprint 4.1 beside the receiver; both tickets close with checkpoint D4. [Order of the work](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#choose-a-sprint) | [the card of S4.6](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s4-6) | [cards of the demonstration](docs/dev/DEVELOPMENT_DEMO.md#phase-s4)
- **The demonstration suite is owed at the end of stage T1.** The gate of Sprint 5.1 did not run it, by [the rule of the gate](docs/dev/DEVELOPMENT.md#what-the-gate-of-a-ticket-tests), and the guard says `owed` on the Spark until `make test-demo` has passed there. Stage T1 is not closed while it is owed.
- **The attach order on the Spark.** The correction of the pinned scheduler in `du_gnb` has acted on a development host and in no launch on the Spark yet: every report carries the count of the seam `scheduler_attach`, and the first launch that takes the order writes a `NOTE`. Until one has, the evidence that the correction serves such a UE is that of the development host.
- **A PUSCH above its region in the PRACH slot.** In slot 19 the scheduler of the pin grants the region `inner`, blocks 10 to 33, the blocks 35 to 50: where the PRACH leaves fewer blocks than a grant asks for, its search moves beyond `pusch.end_rb`. The grant is outside the declared set and no check reads its blocks. A cell that needs the UE inside its region leaves slot 19 out or moves the PRACH. [The members of slot 19](docs/interfaces/DU_GRANTS.md#the-declared-grant-set-and-the-launch-profile)
- **Gaps of the consumer beside the aggregator.** In the accepted records of S4.4 a record waited 0.7 to 5.4 ms for the spinning consumer in 4 of 20 visits beside the aggregator and in none of 19 without it, and both late windows of the native sensor are among them. The cause is open: the loop of the sensor writes its live line with a file operation, and every tick of the aggregator reads that file. S4.6 reads the lines around the five gaps, traces the thread of the sensor and decides what leaves the loop. `--kpi off` runs a deployment without the aggregator. The accepted run of S4.5 holds four more gaps in 8,607 windows, 0.4 to 3.5 ms, one of them a late window, and its hand-run pass a fifth: they begin 122 to 424 ms after the last tick, so the relation to the tick did not repeat, and in each of the five the model step behind the wait takes 103.4 to 103.5 us against 98.1 to 98.2 us in the median of its visit, which is what a thread shows that was taken off its CPU. [Gaps of the consumer](docs/interfaces/KPI_STREAM.md#consumer-gaps-beside-the-aggregator) | [the tail beside the page](docs/interfaces/LIVE_GUI.md#the-tail-beside-the-page) | [requirements](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s4-6)
- **The share of the channel estimator is not timed.** The records time the PUSCH processor as one service of 177.8 us, and a window starts its sensing when the whole decode has returned. A mark inside the receiver would say how early the estimate exists; it changes the receiver patch, and S4.6 decides on it. [Where the time of a window goes](docs/interfaces/KPI_STREAM.md#where-the-time-of-a-window-goes)
- **The settings of the feed are proposed.** A held value of 180 s at most and a sampler timeout of 5 s are first values, and so are the 30 s of a transition and the 120 s of a visit that the feed reads from the deployment. In the gate of S4.4 a stale record fails although they are proposed, because the card asks for a feed without one. S4.6 calibrates them.
- **The stream carries no maps.** The estimate magnitude, the location map, the delay-Doppler map and the parity of the two estimates are optional in the KPI contract and are not in a record. The page of S4.5 draws none of them and says so.
- **The settings of the page server are proposed.** 10 frames per second at most, 60 s of timeline, the evaluator overlay off, and a server that starts only with `--gui on`. They are first values of `kpi_page.server` in the profile. The accepted run sent 1.9 frames per second and lost none, and they keep the status `proposed` until S4.6 sets the status of the profile.
- **What a browser on the Spark costs is not isolated.** The arms of the accepted gate of S4.5 moved no median beyond what two deployments of one arm differ by, with the page off, on a second machine and on the Spark. A browser was open on the desktop of the Spark in every arm, so the arm on the Spark lists no graphics client that the arm without a page does not. An arm with that browser quit, which `LOCAL_BROWSER=` of the gate starts and ends by itself, is a requirement of S4.6. Until it has run, show the page from a second machine: a browser on the Spark draws on the GB10.
- **The sensing chain of some visits is slow as a whole.** In 6 of 38 visits of `ai_only` and `concurrent` in the accepted runs of S4.4 and S4.5 the median of the sensing chain is 177 to 253 us, against 137 to 143 us in the other 32. The step that grows is the ingest or the model on the engine. It appears with and without the page, so the page does not explain it, and it is what moves the cuSense boundary of the impact arms by up to 69 us between two deployments of one arm. S4.6 explains it before it sets a level for the sensing chain.
- **Small things of the page for a person.** The runner prints the tunnel with the host name of the Spark, which resolves only where a name service or `~/.ssh/config` knows it. A page in a tab that is not in front can stop asking for the next stream until it is brought to the front. And for the first visits of a deployment most figures say `none yet`, which looked like a page that had not loaded. Each is a requirement of the S4.6 card, outside every timed path. [What the first showing taught](docs/interfaces/LIVE_GUI.md#what-the-first-showing-taught)
- **The bounds of a deployment are proposed.** A transition of 30 s and a visit of 120 s at most are first values. The accepted run measured 9.4 s and 11.1 s at most. They fail nothing until S4.6 sets them.
- **A pass has no warm-up loop.** The first concurrent visit of a session skipped 23 of 960 releases and lost 17 of 320 windows once, in the first deployment on the GB10, and no concurrent visit after it skipped one. Its scenario functions, since a verdict grades no service level. The raw records are on the Spark in `results/runs/demo-spark-ecf8-20261130T014603Z/loops/0000/concurrent`. S4.6 decides whether a pass runs a warm-up visit; until then run `make demo-test` once before a showing.
- **A build receipt binds every file of its tree.** The receipt of the adapter hashes every file under `native/ocudu_adapter` and `native/obs_ring`, and that of the sensing core every file under `native/sense_core`, a README included. The closing documents of Sprint 4.1 edited `native/ocudu_adapter/README.md` after the adapter was built, the offline gate of Sprint 4.2 never verified it, and the first deployment of Sprint 4.3 refused to start. `make adapter-build-o3` rebuilt the adapter to the bytes that the accepted Sprint 4.1 run froze. A file inside those trees is edited only together with a rebuild, and the acceptance documents of this sprint touch none.
- **The clock map of the scorecard.** Closed on 2026-11-29: the release of a slot is the end of that slot, in every ticket from Sprint 4.2 on. The figures of Sprint 4.1 need no map and stand. A deadline of S4.6 is derived from the first contributing sample under that map. [The two clocks](docs/interfaces/DEMO_SCORECARD.md#the-two-clocks)
- **A killed sensor leaves no decision.** `sense_host` writes its decisions when it ends, so the scorecard counts every window of a fault arm as missing, also those before the fault: 320 of 320 in both fault arms of the accepted run. `sense_host --live FILE` appends each decision after its publication time. The runner of Sprint 4.3 passes it in every visit, so a deployment keeps what a killed sensor had published in `live/sensor.jsonl`; the scorecard still counts by the file the sensor writes when it ends. A restart policy that is graded (S5.3) reads the live file.
- **The records of a launch appear when it ends.** `pilot_ls` writes its radio and pacing records after its drain. A live feed therefore has the radio figures of a scenario when its visit has ended, which S4.4 labels with their visit and their age. A feed of the radio side inside a visit needs a writer beside the paced loop and belongs to S5.3.
- **Service levels are proposed.** The deadlines of 5 ms and 50 ms, the allowance of 500 us and the band of 0.05 logit graded nothing in Sprint 4.2. The cuSense-like branch needs 1,760.5 us in the median and 2,067.3 us at most on the accepted run, and 12 of 960 windows lie inside the band. S4.6 replaces all four.
- **The native latency is that of the sensor alone.** The 130 us of Sprint 3.6 were measured with no receiver on the GPU and without MPS, on 51 resource blocks and two DM-RS symbols. The engine takes 96 us of them. Beside the published 241 us it is recorded with `"graded": false`. What the receiver costs the sensor and the sensor the receiver is S4.1's to measure.
- **TensorRT generation.** The Spark runs TensorRT 11.5.0.63 from its system packages, and `environments/sense-core-constraints.txt` now pins that release in place of 10.14.1.48.post1, which the pinned Aerial sample applications install. TensorRT 11 builds strongly typed networks only, so `sense_engine` refuses `--precision fp16` there: an FP16 engine needs a float16 ONNX export, which no ticket has built. The gate builds FP32.
- **Position on unseen trajectories.** The model of Sprint 3.5 places the target within 0.56 m in the mean on its training windows and within 2.33 m on held-out ones, where the centre of the area gives 3.04 m. Five training trajectories do not span the room. More trajectories, an earlier stop (the validation loss of the map was lowest near epoch 20 in the rehearsal) and the label width are the levers, and ten held-out pairs resolve little: the size of the set and of its held-out group are decisions for S4.6. Nothing of this is graded.
- **Parity of a saturated logit.** The largest difference between the GB10 and the CPU, 1.70e-03, lies above the absolute term of the tolerance and inside its relative one. No decision and no cell differs. S3.6 declares its FP32 tolerance against the CPU scores of this run, and its TensorRT engine without TF32 on the same GB10 lies within 3.81e-06 of them: the larger difference belongs to the PyTorch path on the device, not to FP32 on the GB10. The ONNX graph in ONNX Runtime on the CPU lies within 1.29e-03 of the device scores of Sprint 3.5, inside the same relative term.
- **O3 is not bit-reproducible.** The smoothing kernel of the pinned receiver filters in place. In the accepted Sprint 5.2 run 3 of 48 payloads differ between two decodes of the same grid, within the declared tolerance. Compare O3 runs by tolerance and never by digest.
- **Operating point of the presence head.** The frozen threshold follows a false-alarm target of 0.05 on forty validation negatives and lies inside the target-absent windows, although the classes of the demonstration set do not overlap. S4.6 sets the operating point of the demonstration. Until then the head alarms on about one target-absent window in twenty.
- **Set entries bind no transmit grid.** The exporter binds a grid per grant for the reference pair only. Sprint 3.4 replays the entries of a set with the grids that the pair recorded, under the same grant record (`entry_plan(bindings=...)`). A set on another grant needs its own stores first.
- **Two generations of Sprint 2 runs.** Sprint 3.2 amended two cores of Sprint 2, so `replay_pusch` and `grid_apply` have other bytes than the first accepted runs name. The Sprint 2 gates were run again on the amended tree and passed (`s2-spark-ecf8-20261121T202119Z`). The accepted Sprint 3.1 run `s31-spark-ecf8-20261121T174511Z` lies on the first generation and is the reference of the Sprint 3.2 gate, so the runs `s24-spark-ecf8-20261121T083424Z` and `s31-spark-ecf8-20261121T174511Z` must stay in `results/runs/`. A new `make accept-s3.1` takes the newest Sprint 2.4 run as its control.
- **Allocations in the staged harness.** Sprint 4.1 built the paced book: a paced run of `pilot_ls` allocates nothing per decode between a ready grid and the decoder's callback, and its book takes no mutex; a unit case counts the allocations of the book. The notifier of the wrapper keeps one uncontended mutex in the callback, as in the control. The loops of the plan versions 1 to 3 keep the ledger, so their recorded times keep their meaning. The accepted Sprint 4.1 run decoded 8,640 of 8,640 released grids of its timed arms that way.
- **Proposed pacing values.** The allowance of 500 us, the latest start of 250 us, the idle gap of ten slots between entries, core 4 for `sense_host` and the tail rule (99th percentile, 25 us or 10 percent) in `configs/integration/mps_pacing.json` are first values with the status `proposed`. The lead-in of six decodes 10 ms ahead is proposed as well. They held in every run on the Spark. The tail rule gave -13.2, +27.1, -11.6, +2.7 and +1.3 us for the same arms in five runs and decides inside that scatter, and the tap-off arm lay above the capture-only arm in two of them. S4.6 declares the rule of the profile, with a sample count that separates a sensor from the scatter, before it measures.
- **Windows end with the burst.** A window closes with the last uplink slot of its period, so `sense_host` submits into the slack after the burst. The number of decodes on the device during a submission can be zero by design. A stimulus that makes both clients collide needs windows that end inside a burst, or the sweep of S5.5.
- **A cold first decode on a schedule.** The first decode of a receiver process takes 1.26 to 1.51 ms on the Spark against 0.18 ms in the median, and the second and the third still 56 and 21 us more than that. In a paced run the first is an overrun, the two releases behind it are skipped and the first window of the run is a gap: 2 of 960 releases and 1 of 320 windows in every run of every arm of the first accepted Sprint 4.1 run. Closed in Sprint 4.1: a lead-in ahead of the schedule takes that cost out of every release and every statistic and records it apart. In the accepted run no release of nine runs was skipped or overran, every first window was scored, and the first decode took 1,226 to 1,302 us inside the lead-in. [The cold start](docs/interfaces/MPS_PACING.md#the-cold-start) | [the lead-in](docs/interfaces/MPS_PACING.md#the-lead-in)
- **The Python reference beside a paced receiver.** With the reference sensor as the second MPS client the receiver's 99th percentile was 491.4 us against 235.8 us, with 13 overruns of the allowance. The reference stays what it is, the arithmetic that the native core is compared with, and no arm of a deadline.
- **A kill of the sensor reaches the receiver's timing.** The process is gone about 110 ms after the signal, and in that time the receiver's service time rose to 2.3 ms and up to six releases were skipped. Every released grid decoded. A restart policy of the sensor has that cost.
- **Checksums in the loop.** Required to change, decided 2026-11-21. An observation takes 1,471 us on the Spark and a fill 1,444 us, and about nine tenths of each is a SHA-256 digest of the whole grid. `pilot_ls` takes eight such digests per opportunity. They are native code, they are what the gates of Sprints 2.3 to 3.1 prove bytes with, and they are outside the PUSCH service times of 618 us and 265 us. No latency of the observer or of a paced run may be reported before S3.2 and S4.1 run without them. Measured on the Spark on 2026-11-21 by a diagnostic on the two host-free cores: an observation without any hash takes 9.7 us, of which 6.7 us are the estimate, and 110.1 us with the digest of the payload alone. Sprint 3.2 built the path without a hash, and its gate measured the tap in the tool, on the pinned grid and with the publication: 11.0 us in the mean and 18.7 us at most over 47 observations, against the ceiling of 150 us (run `s32-spark-ecf8-20261121T204425Z`). The allocations of the staged harness remain until S4.1, so no latency of a paced run is reported yet. [Requirement](docs/dev/DEVELOPMENT_DEMO.md#added-by-the-first-observer-run-of-2026-11-21)
- **Observer placement.** The tap of Sprint 3.1 is synchronous: the estimate is complete in a host buffer before the first decode of its grid starts. Whether the tap moves to its own thread is open until S4.1 measures a paced run.
- **Plane order on the direct path.** The transmitter of the reference pair lies at broadside of the receive array, so its target-absent channel is the same on all four planes and cannot show a reversed plane order or an angle. The gate grades the plane order on the pair, where the noise differs per plane. An angle check of S3.3 or S6.3 needs a stimulus off broadside.
- **Noiseless fixtures.** The grid's storage leaves about 56 dB between a resource element's signal and its rounding error. A weak-target result needs the episode's noise above that floor, or its margin to the floor stated. The accepted reference pair states it: noise at -30 dB, the return at -42.2 dB and 13.4 dB above the RMS rounding error.
- **Grid payload.** The observation payload `grid_c64` of the memory ablation is a widened copy of a grid that the receiver stores in four bytes per value. Whether S5.5 adds the stored form as its own entry is open.
- **Timing.** The Sprint 1.2 latencies were taken with desktop applications open and are 19 to 30 percent above the paper's. Tuning is deferred until the project features are implemented. Before a latency or speedup claim, measure on a quiet host, repeat the run to bound the CPU spread and state the SINR.
- **Other hosts.** Sprints 0, 1, 2 and 3.1 are accepted on one Spark. The second Spark needs its own `make accept-s0`, `make accept-s1`, `make accept-s2.1`, `make accept-s2.2`, `make accept-s2.3`, `make accept-s2.4`, `make accept-s2` and `make accept-s3.1` runs. The GB300 needs `make accept-s0` and `bash scripts/accept_s1_1.sh --machine local` with its own CPU target. The Sprint 1.2 gate measures the Table II row, which is assigned to a GB10.
- **Evidence location.** The run directories are on the Spark under `results/runs/`, which Git ignores. They are not in this repository.
- **Hosted checks.** `.github/workflows/portable.yml` is in place. No hosted run is recorded here yet.
- **Fresh clone.** `make hydrate` has not been run end to end on a new clone. The Spark's sources were added in place at the same commits. [ext/README.md](ext/README.md) covers an interrupted fetch.
- **ZIP import.** The archive route for hosts without Git access was not exercised against the current lock.
- **Watch item.** The cuBLAS release that PyTorch 2.15.0 installs has a published issue on sm_120 and sm_121: batched matrix multiply with broadcast operands can read out of bounds. Results are unaffected and Sprint 0 does not use it. It matters for later GPU model work. The model of Sprint 3.5 uses convolutions and plain linear layers and no such product, and its unit gate checks the source for one.

## Set up a host

Use Linux with Python 3.11 or newer, `venv`, Git, GNU Make and Bash. The first install needs a package index or a local wheelhouse. See the [environment runbook](docs/dev/ENVIRONMENT.md) for OS packages and per-role detail.

### Core host

A core host runs the component tests and the replay fixture. It needs no GPU and no upstream source.

```bash
git clone https://github.com/rcbarke/lightspeed-cuda-isac.git
cd lightspeed-cuda-isac
make env
source isac/bin/activate
python scripts/verify_environment.py --profile core
make check
```

Clone without `--recursive`. `make check` verifies the source pins, runs the twin suite and replays the four-update fixture; `make test-demo` runs the tests of the demonstration, and `make test-all` both, as `make test` did before Sprint 4.7. The tests that need NumPy are skipped on a core host, among them the reference of the features and every integration driver test. Run `python -m pip install 'numpy>=2.2.6'` first to include them.

### Simulation host

A simulation host adds the three pinned sources, PyTorch, Sionna and Sionna RT. The install is roughly 6 GB. The constraints file needs Python 3.12 or newer.

```bash
make hydrate
export PIP_CONSTRAINT="$PWD/environments/full-constraints.txt"
make env-full
unset PIP_CONSTRAINT
make accept-s0 BACKENDS="cpu cuda"
```

`make hydrate` fetches the three submodules at their pinned commits and verifies them. `PIP_CONSTRAINT` reproduces the validated third-party set. Leave it unset to let pip resolve newer releases. `make accept-s0` runs every Sprint 0 gate, writes the evidence to a new directory under `results/runs/` and prints one verdict. Name only `cpu` on a host without an NVIDIA GPU. [Source details](ext/README.md)

### Native receiver (Sprint 1 accepted)

```bash
source isac/bin/activate
make accept-s1.1 BACKENDS="cpu cuda"
make accept-s1.2
```

`make accept-s1.1` is the Sprint 1.1 gate. It first installs the OCUDU development libraries that dpkg reports missing (`scripts/install_native_deps.sh`, safe to repeat, asks for sudo only when something is missing). It shows the CMake output while it runs, builds Release with CUDA architecture 121 and `neoverse-v2` on Spark, compares the host with the environment DeepSig measured, requires compiled CUDA kernels and linked device code, and starts `gnb` and `pusch_e2e_pipeline_test` from the environment. Name the simulation backends only on a host that passed them in Sprint 0. The evidence goes to a new directory under `results/runs/`. `make native-build` runs the build alone, with host-specific targets for other machines. `make accept-s1.2` is the Sprint 1.2 gate. It measures the build that Sprint 1.1 accepted and never builds. It runs the one-layer DeepSig Table II profile on CPUs 5-9,15-19, then the short four-RX smoke of the original advisor profile. It requires 200 CRC passes on the CPU and on the GPU path, agreement of the decoded bytes and resident GPU work on every measured frame, and it records the local timings next to the published ones without grading them. A passing run ends with the Sprint 1.2 and the Sprint 1 verdicts. `make accept-s1` runs both gates in order, and `make paper-baseline` runs the paper profile alone. The source, hardware and runtime dependencies for these commands are documented in the [native runbook](docs/dev/NATIVE_BASELINE.md). On split deployments run the full Sionna check on the scene host and the native build and receiver check on the DSP host.

### Grant fixture (Sprint 2.1 accepted)

```bash
source isac/bin/activate
python tests/unit/test_grant_fixture.py -v
make accept-s2.1

# Read an archived record back
run=$(ls -d results/runs/s21-* | tail -1)
python -m ocudu_cuda_isac.episodes.grant show "$run/grant_fixture/two-prb-offset/store" --pilot 0 --data 0
sha256sum "$run/grant_fixture/two-prb-offset/store/tb.bin"
```

The first command is the unit gate and needs only the core environment. `make accept-s2.1` is the integration gate. It builds the native fixture adapter into `build/ocudu-adapter` with the compile flags and the link line of the pinned `pusch_e2e_pipeline_test`, compares the pinned OCUDU transmit chain with Sionna NR on the three grants in `configs/grants/`, archives each record under a new directory in `results/runs/` and prints one verdict. It uses the CPU only and never rebuilds OCUDU. `make adapter-build` runs the adapter build alone. [Grant record](docs/interfaces/GRANT.md)

### Episode pair (Sprint 2.2 accepted)

```bash
source isac/bin/activate
python tests/unit/test_episode_pair.py -v
make accept-s2.2

# Read the stored pair back
run=$(ls -d results/runs/s22-* | tail -1)
python -m ocudu_cuda_isac.episodes.episode show "$run/episode_pair/reference_pair/store" --case b --opportunity 0 --rx 3
sha256sum "$run/episode_pair/reference_pair/store/b_h.npy"
```

The first command is the unit gate and needs only the core environment. `make accept-s2.2` is the integration gate. It needs the accepted Sprint 2.1 run under `results/runs/`, rebuilds the fixture adapter the way that gate did, realizes the grants of the schedule, traces the pair and the smoke set on the CPU and prints one verdict. The Spark accepted it on 2026-11-21 (UTC) in run `s22-spark-ecf8-20261121T004433Z`. `make episode-pair` and `make episode-set` trace alone, into a new directory under `data/episodes/`. [Episodes](docs/interfaces/EPISODE.md)

### Channel application (Sprint 2.3 accepted)

```bash
source isac/bin/activate
python tests/unit/test_grid_apply.py -v
make accept-s2.3

# Read one stored grid back
run=$(ls -d results/runs/s23-* | tail -1)
python -m ocudu_cuda_isac.episodes.grid_apply show "$run/grid_apply/reference_pair/native" --sequence 0 --rx 3 --symbol 2 --subcarrier 0
sha256sum "$run/grid_apply/reference_pair/native/ingress/0000.c64"
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the Python reference and builds the host-free native core on its own, without OCUDU. `make accept-s2.3` is the integration gate. It needs the accepted Sprint 2.2 run under `results/runs/`, rebuilds the adapter with `grid_apply`, applies `Y = g (sum(H X) + W)` with the grid gain of the entry to all opportunities of the pair, writes each grid through the pinned resource grid writer, reads it back, compares it with a complex128 reference in Python and prints one verdict. It uses the CPU only and links no decoder. The Spark accepted it on 2026-11-21 (UTC) in run `s23-spark-ecf8-20261121T032401Z`. [Channel application](docs/interfaces/GRID_APPLY.md)

### Receiver replay (Sprint 2.4 and Sprint 2 accepted)

```bash
source isac/bin/activate
python tests/unit/test_replay_pusch.py -v
make accept-s2.4
make accept-s2

# Read one decode back and compare its bytes with the archived block
run=$(ls -d results/runs/s24-* | tail -1)
python -m ocudu_cuda_isac.episodes.replay_pusch show "$run/replay_pusch/reference_pair/run/native" --sequence 0 --backend cuda
s21=$(ls -d results/runs/s21-* | tail -1)
cmp "$run/replay_pusch/reference_pair/run/native/radio/0000.cuda.bin" "$s21/grant_fixture/demo-51prb-4rx/store/tb.bin"
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the outcome rule, the payload, the plan and the reader, and builds the host-free dispatch core on its own, without OCUDU. `make accept-s2.4` is the integration gate. It needs the accepted Sprint 2.3 run and the Sprint 2.2 run that one applied under `results/runs/`, rebuilds the adapter with `replay_pusch`, decodes every grid of the stimulus on the host and on the CUDA PUSCH processor, compares the decoded bytes with the original transport block and prints one verdict. A decode that falls back to the host path fails it. `make accept-s2` then reads the four accepted runs of Sprint 2 as one chain, from the grant record to the decoded bytes, and prints `Sprint 2: ACCEPTED on this DGX Spark.` On a host without a CUDA build, `make accept-s2.4 REHEARSAL=1` grades the host path and ends REHEARSED, never ACCEPTED. [Receiver replay](docs/interfaces/REPLAY_PUSCH.md)

### Pilot least squares (Sprint 3.1 accepted)

```bash
source isac/bin/activate
python tests/unit/test_pilot_ls.py -v
make accept-s3.1

# Read one observation back: the first estimate of receive plane 0 of the first opportunity
run=$(ls -d results/runs/s31-* | tail -1)
python -m ocudu_cuda_isac.episodes.pilot_ls show "$run/pilot_ls/reference_pair/run/native" --sequence 0 --rx 0 --row 0 --pilot 0
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the reference estimate, the plan and the reader, and builds the host-free observer core on its own, without OCUDU. `make accept-s3.1` is the integration gate. It needs the accepted Sprint 2.4 run under `results/runs/`, with the runs its plans name still in place, rebuilds the adapter with `pilot_ls`, decodes the plans of that run again with the observer attached, compares every estimate with the reference and every radio record with that run, and ends with `Sprint 3.1: ACCEPTED on this DGX Spark.` [Pilot least squares](docs/interfaces/PILOT_LS.md)

### Observation ring (Sprint 3.2 accepted)

```bash
source isac/bin/activate
python tests/unit/test_snapshot_ring.py -v
make accept-s3.2

# Read one timed record back, and the account of the run it came from
run=$(ls -d results/runs/s32-* | tail -1)
python -m ocudu_cuda_isac.sensing.obs show "$run/snapshot_ring/timed/run/consumer-0" --sequence 0
python -m ocudu_cuda_isac.episodes.snapshot_ring show "$run/snapshot_ring/timed/run/native"

# The ring alone, without a receiver: a producer of known records and a consumer that keeps them
build/ocudu-adapter/obs_ring/obs_feed --socket /tmp/o2.sock --records 2000 --period-us 500 &
build/ocudu-adapter/obs_ring/obs_tail --socket /tmp/o2.sock --wait spin
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the record and the plan, builds the ring, the producer glue and the cores it joins on their own, without OCUDU, runs their cases and lets both readers read one native producer. `make accept-s3.2` is the integration gate. It needs the accepted Sprint 3.1 run under `results/runs/`, with the Sprint 2.4 run its plan lies in still in place, rebuilds the adapter with the ring, publishes the reference pair to a consumer in a second process in the modes `audit` and `timed`, compares every decode with the accepted Sprint 2.4 run and every estimate with the accepted Sprint 3.1 run, and ends with `Sprint 3.2: ACCEPTED on this DGX Spark.` The last two commands run the ring without a receiver. `obs_feed` prints what the ring counted and what one publication cost. [Observations on the ring](docs/interfaces/SNAPSHOT_RING.md)

### Radar cube and features (Sprint 3.3 accepted)

```bash
source isac/bin/activate
python tests/unit/test_pilot_features.py -v
python tests/unit/test_core_imports.py -v
make accept-s3.3

# Read the target-present window of the live sensor back
run=$(ls -d results/runs/s33-* | tail -1)
python -m ocudu_cuda_isac.sensing.features show "$run/pilot_features/live/run/sensor" --window 1

# The features of any consumer archive, by hand
python -m ocudu_cuda_isac.sensing.features spec --output build/features-001/spec.json
mkdir build/features-001/out
s32=$(ls -d results/runs/s32-* | tail -1)
python -m ocudu_cuda_isac.sensing.features replay --archive "$s32/snapshot_ring/timed/run/consumer-0" \
    --spec build/features-001/spec.json --output-dir build/features-001/out
```

The first two commands are the unit gate and the import rule. They need NumPy, and CMake with a C++17 compiler for the case that attaches the reference sensor to a native producer of the ring. `make accept-s3.3` is the integration gate. It needs the accepted Sprint 3.2 run under `results/runs/`, with the runs its plans name still in place, rebuilds the adapter, which must have the bytes of that run, computes the features of the reference pair from the recorded ring, from the files of the audited observer and from a live ring with the reference sensor in a second process, compares the three, checks the return against the geometry of the episode, and ends with `Sprint 3.3: ACCEPTED on this DGX Spark.` `S32_RUN=` names another control, and `REHEARSAL=1` rehearses on a host without CUDA. [Cube, view, vector and gate](docs/interfaces/PILOT_FEATURES.md)

### Presence head (Sprint 3.4 accepted)

```bash
source isac/bin/activate
python tests/unit/test_presence_head.py -v
python tests/unit/test_core_imports.py -v
make episode-set            # once: the demonstration set, about 7 GB under data/episodes (done on spark-ecf8)
make accept-s3.4

# Read the frozen head and a held-out decision back
run=$(ls -d results/runs/s34-* | tail -1)/presence_head
python -m ocudu_cuda_isac.sensing.presence inspect "$run/train/artifact"
python -m ocudu_cuda_isac.sensing.presence show "$run/live/held-out-00/sensor" --window 0
sha256sum "$run/train/artifact/weights.f32"
```

The first two commands are the unit gate and the import rule. They need NumPy and PyTorch, which the full profile installs (`make env-full`), and CMake with a C++17 compiler for the case that attaches the sensor to a native producer of the ring. `make accept-s3.4` is the integration gate. It needs the accepted Sprint 3.3 run under `results/runs/`, with the runs its plans name still in place, and a traced episode set under `data/episodes/`. It rebuilds the adapter, which must have the bytes of that run, replays the training and the validation entries through the tapped receiver, fits and freezes the head, replays the held-out entries with the presence sensor in a second process on the CUDA device, scores the same records offline, and ends with `Sprint 3.4: ACCEPTED on this DGX Spark.` `S33_RUN=` and `EPISODE_SET=` name another control and another set. [Presence head](docs/interfaces/PRESENCE_HEAD.md)

### The receiver's estimate (Sprint 5.2 accepted)

```bash
python tests/unit/test_native_estimate.py -v
python scripts/receiver_patch.py check
make accept-s5.2

run=$(ls -d results/runs/s52-* | tail -1)
cat "$run/summary.txt"
python -m ocudu_cuda_isac.episodes.native_estimate show "$run/native_estimate/noisy/run/native"
```

The first command is the unit gate. It needs CMake and a C++17 compiler and no OCUDU build. The second checks the patch series against its files and the lock. The gate needs the accepted Sprint 1.1 build behind `isac/bin` and the accepted Sprint 3.1 run, and runs only on the DGX Spark: its first run builds the patched receiver, and the accepted run took 18 minutes with that build and the unit tests. [The receiver's own estimate](docs/interfaces/NATIVE_ESTIMATE.md)

### cuSense front end and location model (Sprint 3.5 accepted)

```bash
source isac/bin/activate
python tests/unit/test_cusense_frontend.py -v
python tests/unit/test_core_imports.py -v
make accept-s3.5

# Read the frozen model, a held-out decision and the two records back
run=$(ls -d results/runs/s35-* | tail -1)/cusense_frontend
python -m ocudu_cuda_isac.sensing.cusense inspect "$run/train/o3/artifact"
python -m ocudu_cuda_isac.sensing.cusense show "$run/live/held-out-00/sensor" --window 0
sha256sum "$run/train/o3/artifact/weights.f32" "$run/train/o3/artifact/template.c64"
python -m json.tool "$run/cusense_reference.json" | head -60
```

The first two commands are the unit gate and the import rule. They need NumPy and PyTorch (`make env-full`), and CMake with a C++17 compiler for the case that attaches the sensor to a native producer of the ring. `make accept-s3.5` is the integration gate and runs only on the DGX Spark. It needs the accepted Sprint 3.4 run and the accepted Sprint 5.2 run under `results/runs/`, the patched receiver in `build/ocudu-spark-o3`, and the episode set that the Sprint 3.4 run names, still where it was. It rebuilds the adapter with the O3 route, which must have the bytes of the Sprint 5.2 run, and never rebuilds the receiver or traces an episode. It replays the training and the validation entries with both stages on their rings, fits and freezes one artifact per input entry, and only then replays the held-out entries with the sensor on the O3 ring. The accepted run took 17 minutes, ten of them in the unit suite, and keeps about 1.4 GB. [cuSense front end and location model](docs/interfaces/CUSENSE_FRONTEND.md)

### Paced clients under MPS (Sprint 4.1 accepted)

```bash
python tests/unit/test_mps_pacing.py -v
python tests/unit/test_mps_pacing_driver.py -v
make accept-s4.1

run=$(ls -d results/runs/s41-* | tail -1)
cat "$run/summary.txt"
python -m json.tool "$run/mps_pacing/mps_pacing.json" | head -80
head -3 "$run/mps_pacing/arms/r0-concurrent/native/pacing/releases.jsonl"
python -c 'import json, sys
for line in open(sys.argv[1]):
    decode = json.loads(line)["decodes"][0]
    print(decode["service_us"], (decode["path"] or {}).get("resident_us"))' \
    "$run/mps_pacing/arms/r0-concurrent/native/pacing/lead_in.jsonl"
python -c 'import json, sys
cold = json.load(open(sys.argv[1]))["cold_start"]
print(cold["lead_in"], [entry["p50_us"] for entry in cold["by_decode_us"]], cold["first_release_us"]["p50_us"])' \
    "$run/mps_pacing/mps_pacing.json"
python -c 'import json, sys
scores = json.load(open(sys.argv[1]))["decisions"]
print(scores["joined"], scores["same_input"], scores["same_input_same_logit"], scores["other_input"],
      scores["largest_logit_difference_other_input"], scores["agree"], scores["flips"], scores["problems"])' \
    "$run/mps_pacing/mps_pacing.json"
make mps-status
```

The first command is the unit gate: the release rule and the lead-in on a fake clock, the launcher on a fake host, and the pacing core built on its own and run in CTest, where one case runs a decoder with a cold first use on the real clock with and without a lead-in. It needs CMake and a C++17 compiler. The second runs the driver as a rehearsal with the real `sense_host` of the host twin and needs NumPy, PyTorch and pybind11. `make accept-s4.1` runs only on the DGX Spark that passed `make accept-s3.6`. It rebuilds the adapter against the patched receiver in `build/ocudu-spark-o3`, not OCUDU, starts an MPS control daemon of its own under `build/mps` and ends it. The two commands on `lead_in.jsonl` and `cold_start` print the cold start of one run and of all runs: it is in no other file. The command on `decisions` prints how the sensor scored beside the receiver against the sensor alone: the windows compared, those with the same input bytes in both arms and with the same logit bit for bit, those on two decodes that differ with their largest logit difference, how many decide alike, and every flip with its margins. [Paced clients under MPS](docs/interfaces/MPS_PACING.md)

### Demonstration scorecard (Sprint 4.2 accepted)

```bash
python tests/unit/test_demo_scorecard.py -v
python tests/unit/test_demo_scorecard_driver.py -v
make accept-s4.2

run=$(ls -d results/runs/s42-* | tail -1)
cat "$run/summary.txt"
python -c 'import json, sys
card = json.load(open(sys.argv[1]))["arms"]["concurrent"]
sensing = card["sensing"]["cusense_like"]
print(card["radio"]["jobs"]["states"], sensing["windows"]["states"])
print({part: found["p50_us"] for part, found in sensing["latency"]["parts"].items()})
print(sensing["latency"]["first_sample_to_decision"])' "$run/demo_scorecard/demo_scorecard.json"
python -I src/ocudu_cuda_isac/evaluation/recount.py \
    --request "$run/demo_scorecard/recount/r0-concurrent.request.json" | python -m json.tool | head -40
```

The first command is the unit gate and needs the standard library only. The second builds the stand-in Sprint 4.1 run with the real `sense_host` of the host twin and reduces it: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11. `make accept-s4.2` runs on the DGX Spark that passed `make accept-s4.1` and takes its newest accepted run, or `S41_RUN=`. It starts no GPU work. The Python command prints the states of the jobs and of the windows of the concurrent arm, the median of every part of a latency and the latency itself with its sample count. The last command counts one launch again from its raw files, without this package. [The scorecard of the demonstration](docs/interfaces/DEMO_SCORECARD.md)

### Deployment of the demonstration (Sprint 4.3 accepted)

```bash
python tests/unit/test_advisor_demo.py -v
python tests/unit/test_advisor_demo_driver.py -v
# Both builds must verify against their receipts. A deployment builds nothing.
isac/bin/python scripts/native_adapter.py verify --o3 > /dev/null && echo "adapter ok"
isac/bin/python scripts/native_core.py verify --build-dir build/sense-core > /dev/null && echo "core ok"
make demo-test
make demo DEMO="--loops 4"
make accept-s4.3

run=$(ls -d results/runs/demo-* | tail -1)
python scripts/show_demo.py "$run"
python scripts/show_demo.py "$run" --verify counts
python scripts/show_demo.py "$run" --verify scorecard --visit 0001/concurrent
```

The first command is the unit gate and needs the standard library only. The second runs the real runner on the launcher double with the real `sense_host` of the host twin: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11, and no GPU. The two `verify` commands check the adapter and the sensing core against their receipts. `make demo-test` runs every scenario once on the Spark and ends with status 0 only when each functions. `make demo` loops until Ctrl-C: the first signal lets the visit in flight end, the second interrupts it. GNU make then reports `Interrupt`, and the status of the deployment is `exit_status` of its `manifest.json`. `DEMO=` passes `--loops`, `--duration` or `--scenario`. A deployment needs what `make accept-s4.1` and `make accept-s4.2` left on the host: the adapter in `build/ocudu-adapter-o3`, the sensing core in `build/sense-core`, the accepted Sprint 3.6 and 3.5 runs and the episode set. It writes a new directory `results/runs/demo-<host>-<time>` and starts an MPS control daemon under `build/mps` when none answers there. A build that does not verify is rebuilt first: `make adapter-build-o3` for the adapter, which leaves the patched receiver as it is, and `make core-build` for the sensing core. `make accept-s4.3` runs both operations as a gate, on the newest accepted Sprint 4.2 run or `S42_RUN=`. On the Spark a pass takes less than 100 s and a loop about 72 s. The last three commands report a finished deployment and replay it without hardware. [The deployment of the demonstration](docs/interfaces/ADVISOR_DEMO.md)

### KPI stream of a deployment (Sprint 4.4)

```bash
python tests/unit/test_kpi_stream.py -v
python tests/unit/test_kpi_stream_driver.py -v
# A deployment starts its aggregator by itself and writes kpi.jsonl.
make demo-test
make demo DEMO="--loops 4"
make accept-s4.4

run=$(ls -d results/runs/demo-* | tail -1)
make demo-kpi RUN="$run"
make demo-kpi RUN="$run" KPI="--read"
make demo-kpi RUN="$run" KPI="--replay --output /tmp/replay.jsonl"
```

The first command is the unit gate and needs the standard library only. The second runs the driver of the gate as a rehearsal, with the real runner, the real aggregator and the real `sense_host` of the host twin on the launcher double: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11, and no GPU. `make demo-kpi` reads a finished deployment without hardware: by default it compares the stream with the scorecard of every visit and ends with status 0 only when every integer agrees, `--read` prints one line per record, and `--replay` derives the stream again on the recorded times into a new file. `python scripts/run_demo.py --kpi off` deploys without the aggregator; the check `kpi` then derives the counts in the runner. `make accept-s4.4` needs the accepted Sprint 4.3 run where it was (`S43_RUN=` names another one, `LOOPS=` the loops). [Contract](docs/interfaces/KPI_STREAM.md)

### Live page of a deployment (Sprint 4.5 accepted)

The page server always runs on the host of the deployment and binds to `127.0.0.1`. Remote and local say where the browser runs.

```bash
# Remote: the browser runs on a second machine. Use this for a showing: the Spark draws nothing.
make demo-page DEMO="--gui-viewer remote --gui-wait 300"      # 1. on the Spark
ssh -N -L 8765:127.0.0.1:8765 USER@ADDRESS                    # 2. on the second machine
#    3. in its browser, when the runner has printed the address:  http://127.0.0.1:8765/?viewer=remote

# Local: the browser runs on the desktop of the Spark and draws on the GB10.
make demo-page DEMO="--gui-viewer local --gui-wait 300"       # 1. on the Spark
#    2. in its browser, when the runner has printed the address:  http://127.0.0.1:8765/?viewer=local

# Without hardware, on any host with the checkout: a recorded deployment in a loop, under the label Replay.
make gui-replay RUN=results/runs/<deployment>                 # then steps 2 and 3 of Remote, or http://127.0.0.1:8765/ on that host
make gui-fixture                                              # the smoke outputs of Sprint 0.3, without a deployment
make gui-screens RUN=results/runs/<deployment> OUT=results/runs/<new directory>
```

- **The address of the Spark.** `USER@ADDRESS` is the account and the address of the host of the deployment. The Spark of this project has a static address and no DNS entry: `ssh -N -L 8765:127.0.0.1:8765 cuda-isac@130.127.199.11`. The runner prints the tunnel with the host name, `spark-ecf8`. That line works as printed once `~/.ssh/config` of the second machine holds an entry `Host spark-ecf8` with `HostName 130.127.199.11` and `User cuda-isac`.
- **What is deployed.** `make demo-page` loops through the eight scenarios until Ctrl-C, and `DEMO="--operation test ..."` runs one pass that ends on the table of verdicts. `--gui-viewer` takes only pages of that kind, and `--gui-wait` waits that many seconds for one before the first visit and deploys nothing without it; without the two flags the server takes any page and the deployment does not wait. A deployment that takes remote pages waits until every page on the Spark is closed. One that takes local pages refuses the page of the second machine and counts it.
- **Open the page once.** It can be loaded when a server listens, which the line `run_demo: page: http://127.0.0.1:8765/...` says. It then follows every later deployment at its address by itself. Keep its tab in front: a tab in the background can stop asking. For the first visits of a deployment most figures say `none yet`: the page fills as the list is visited, in about 75 s for the eight scenarios.
- **The lines of `ssh`.** `open failed: connect failed: Connection refused` is printed each time the page asks while no server listens on the Spark, between two deployments and after the last. It is no error. Ctrl-C ends the tunnel.

```bash
python tests/unit/test_live_gui.py -v
python tests/unit/test_live_gui_driver.py -v
make accept-s4.5
```

The first command is the unit gate and needs the standard library only. The second runs the driver of the gate as a rehearsal, with the real runner, the real aggregator and the real page server on the launcher double: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11, and no GPU and no browser. `make accept-s4.5` needs the accepted Sprint 4.4 run where it was and says when to open a browser and when to close one. The three `gui` targets serve `http://127.0.0.1:8765/` until Ctrl-C, and `gui-screens` writes a page per scenario with a picture of each where the host has `chromium` or `firefox`. A browser that was installed as a snap reads and writes under the home directory only, so `OUT` is a new directory there and not under `/tmp`. [The page](docs/interfaces/LIVE_GUI.md)

```bash
# What a run left on a host, in one small file to send: ~/results-summary.zip
isac/bin/python summarize_demo_results.py results/runs/<gate run or deployment> ...
# Everything the host holds, for a review: ~/all-results-summary.zip
isac/bin/python summarize_all_results.py
```

`summarize_demo_results.py` reads gate runs and deployments and changes nothing: the records of the gate, what each page server printed, the time of a window by owner for every visit, the waits of the consumer, the late windows, the stream by phase and the screens. The tables of the performance validation above were read with it. `summarize_all_results.py` takes no run: it finds every gate run, every demonstration and every episode set of the host, reads the run of record of each sprint and each deployment, and writes `digest.md` for a person and `summary.json` for a program into one file. It is what a review of the whole project is given.

### Guard of the demonstration and the two suites (Sprint 4.7)

```bash
make test                                # the twin suite: with every patch
make test-demo                           # the demonstration suite: at the end of a stage; a gate of the twin runs it where it is owed
make accept-i05-d                        # the gate of a workshop step with the suite: make accept-i<NN> never runs it
make test-all                            # both
python scripts/run_tests.py --list       # the modules of each suite, with their test functions
make demo-guard                          # the tree against the committed record: no hardware, no build
make demo-guard CHECK=built              # the Spark: the builds and the recorded inputs
make demo-guard CHECK=deployed           # the Spark: two loops and the replay of the reference records
make demo-guard CHECK=lock               # may a run of the study start on this host?
make accept-s4.7                         # the gate, on the Spark, at a committed tree with no deployment live
```

A ticket of the study runs `make test` and `make demo-guard`; `make test-demo` is run at the end of a stage. Before that, the gate of a ticket runs it for a file that a deployment runs or that the suite tests, and for nothing else: [what the gate of a ticket tests](docs/dev/DEVELOPMENT.md#what-the-gate-of-a-ticket-tests). The gate of a step of the workshop paper does not run it by itself (2026-12-10): `make accept-i<NN>` says where the suite is owed, and `make accept-i<NN>-d` runs it there. `make test-demo PYTHON=isac/bin/python` before a gate leaves the receipt that lets the gate skip the 25 minutes of the suite on the same bytes. The tree holds `experiments/demo/baseline.json` since 2026-12-09, so the gate of Sprint 4.7, run again, checks the tree against it and writes none. [Contract](docs/interfaces/DEMO_GUARD.md)

### The scheduled DU (Sprint 5.1)

```bash
make test                                      # the twin suite, with the unit gates of this sprint: the gate runs it once
python tests/unit/test_du_grants.py            # the unit gate: CMake and a C++17 compiler, no OCUDU build
python tests/unit/test_du_grants_driver.py     # the driver on doubles of the native tools
make du-build                                  # the Spark: du_gnb into build/ocudu-du-o3
make du-check                                  # the Spark: the DU alone, built, launched and graded in minutes; no acceptance
python scripts/host_state.py record --output results/runs/RUN/host_state.json
python scripts/tuning_ledger.py list           # what the build acceptances saw of performance
make accept-s5.1                               # the gate, on the Spark, at a committed tree with no deployment live
```

The gate needs the build of the patched receiver of Sprint 5.2 and the record of the demonstration of Sprint 4.7. It runs the guard `static` first, the demonstration suite where a file changed that a deployment runs, and the twin suite once. It then rebuilds the two adapters, whose receipts bind the new files, builds the DU, runs the guard `built`, launches the DU on four arms and ends with the guard `deployed`. The first build of the DU compiles the gNB application of the pin and links it. A later run compiles only what changed: the accepted run took 4 min 55 s, and `make du-check` before it 1 min 21 s.

### Build, start and stop the demonstration

```bash
./build-demo.sh                  # build what is missing; status 0 when a deployment can start
./build-demo.sh --check          # build nothing and list what is there
./build-demo.sh --force          # build the adapter and the sensing core again (--jobs N for the native builds)

./start-demo.sh remote           # the browser runs on a second machine: prints the tunnel and the address of the page
./start-demo.sh local            # the browser runs on the desktop of the Spark
./start-demo.sh remote --test    # one pass that ends by itself on the table of verdicts
./start-demo.sh remote --loops 4 --wait 600 --ssh cuda-isac@130.127.199.11 -- --scenario concurrent

./stop-demo.sh                   # as one Ctrl-C of make demo: the visit in flight ends and no other one starts
./stop-demo.sh --now             # interrupt the visit in flight as well

python tests/test_demo_scripts.py -v
```

The three scripts add no function: each wraps targets of the Makefile, in the order a host needs them, and looks before it acts. `--help` of each names its options and its statuses.

| Script | What it wraps | What it looks at first |
|---|---|---|
| `build-demo.sh` | `make env`, `make hydrate`, `make env-full` and `make core-env` under the constraints of `environments/`, `make native-build-o3`, `make adapter-build-o3`, `make core-build TENSORRT=on` | Each product: the environment, the pins of the sources, the imports, the receipt of the patched receiver against the patch series, `native_adapter.py verify --o3` and `native_core.py verify`. A step whose product is there is skipped, so a second call builds nothing |
| `start-demo.sh` | `make demo-page` with `--gui-viewer remote` or `local`, `--gui-wait 300` and a new directory `results/runs/demo-<host>-<time>`, in a session of its own with its output in `build/demo/<deployment>.log` | `build-demo.sh --check`, and a deployment of this checkout that runs already: one deployment at a time |
| `stop-demo.sh` | The signal that Ctrl-C gives the runner, and `make mps-stop` for a daemon that an interrupted deployment left | `build/demo/current`, which names the deployment that `start-demo.sh` started. Without one it does nothing |

- **What no build makes.** A deployment replays the accepted Sprint 3.6 run with its TensorRT engine, the Sprint 3.5 run it names with the frozen model and its split, and the episode set under `data/episodes`. Only the gates measure them (`make accept-s3.5`, `make accept-s3.6`, after the gates before them), and the three scripts run no gate. `build-demo.sh` ends with status 3 when everything is built and an input is missing, and names it. On the Spark of this project they are there.
- **What is never built here.** `--force` leaves the patched receiver in `build/ocudu-spark-o3` as it is: the accepted runs name the bytes of the tools that are built against it, and it is built only when it is missing or the series of `patches/ocudu` changed. The unpatched build `build/ocudu-spark` of `make native-build`, whose receipt the later gates read, is not touched.
- **The address of the tunnel.** `start-demo.sh remote` prints the tunnel with this account and the source address of the default route of the host, which needs no name service. The tunnel of the Spark of this project is `ssh -N -L 8765:127.0.0.1:8765 cuda-isac@130.127.199.11`, and `--ssh USER@ADDRESS` or `DEMO_SSH` in the environment names an address that the route does not give.
- **What a start waits for.** `start-demo.sh` returns when the runner has prepared the deployment, which takes its checks of the builds and of the recorded inputs, and prints the commands of the page then. A check that fails is printed with the last lines of the log, nothing is deployed and the status is 1. The deployment then waits up to 300 s for a page of the kind it was started for and deploys nothing without one. `--wait SECONDS` changes that, and `--wait 0` deploys at once. A second `start-demo.sh` starts nothing and prints the commands of the page again.
- **Ending.** `stop-demo.sh` sends the runner one signal, waits until the visit in flight has ended and the runner has written the manifest, and prints the directory of the deployment with the command that reads it. After 120 s (`--timeout`), or with `--now`, it sends the second signal, which interrupts the visit. A deployment that still waits for its page has deployed nothing: it is ended at once, with the MPS daemon that its preparation started.
- **The test.** `tests/test_demo_scripts.py` runs the three scripts with the Makefile of the checkout in a scratch checkout whose builders and runner are doubles: the order of the steps, the skips, `--force`, the refusals, the commands that are printed, and the two ways a deployment ends. It needs no compiler and no GPU and runs with the unit suite.

## Repository map

| Directory | Purpose |
|---|---|
| [docs/dev](docs/dev/DEVELOPMENT.md) | The plan in four documents, the [demonstration](docs/dev/DEVELOPMENT_DEMO.md), the [workshop paper](docs/dev/DEVELOPMENT_INFOCOM_WS.md), the [digital twin](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md) and [over the air](docs/dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md), with the index of every sprint card, [which tests run where](docs/dev/TESTING.md), and host setup, paper baseline and reproduction |
| [docs](docs/README.md) | System design, integration boundaries, interfaces, measurement, evidence and references |
| [ext](ext/README.md) | CUDA-OCUDU, Sionna and Sionna RT as pinned Git submodules, four NVIDIA Aerial repositories pinned as read-only reference sources, and the lock that owns their paths |
| [environments](environments/README.md) | Host environment notes and the validated third-party constraints |
| [src/ocudu_cuda_isac](src/ocudu_cuda_isac/) | Project-owned portable replay and accounting, the grant record, the grant schedule, the channel episodes, the episode set, the replay plan with the reference of the channel application, the receiver replay plan with the payload rules and the reader of the radio records, and the plan and the reader of the tapped replay (`episodes/`), the sensing-source registry (`sensing/sources/`), the reference of the pilot least squares (`sensing/pilot_ls.py`), the reference reader of the ring (`sensing/obs.py`), the reference of the radar cube, the delay-Doppler view and the causal features (`sensing/features.py`) with its evaluator side (`episodes/pilot_features.py`), the reference of the presence head (`sensing/presence.py`) with its evaluator side (`episodes/presence_head.py`), and the reference of the cuSense-like branch (`sensing/cusense.py`, `sensing/models/cusense_cnn.py`) with its evaluator side (`episodes/cusense_frontend.py`), and the offline scorecard of the demonstration (`evaluation/demo.py`) with its independent second reduction (`evaluation/recount.py`) and the deployment of the demonstration in its two operations (`evaluation/deployment.py`), and the KPI stream of a deployment with its aggregator process (`telemetry/`, S4.4), and the page logic, the page server and the screens of the live page (`page/`, S4.5) |
| [native/ocudu_adapter](native/ocudu_adapter/README.md) and [patches/ocudu](patches/ocudu/README.md) | Native adapter built against the accepted OCUDU build (the fixture adapter of S2.1, the channel application of S2.3, the receiver dispatch of S2.4, the observer of S3.1, the producer glue of the observation ring of S3.2 and the pacing core of S4.1; later adapters arrive with their tickets) and narrow upstream patches |
| [configs](configs/) and [experiments](experiments/README.md) | Working smoke inputs, grant records, integration configurations, advisor profile and publication matrix |
| [data](data/README.md) and [results](results/README.md) | Episode provenance and run evidence |
| [scripts](scripts/), [tests](tests/) and [CI](.github/workflows/portable.yml) | Environment, pin and acceptance gates, portable regressions and the hosted CPU checks |
| [experiments/demo/baseline.json](docs/interfaces/DEMO_GUARD.md) with [scripts/demo_guard.py](scripts/demo_guard.py) and [tests/suites.json](tests/suites.json) | The record of the accepted demonstration and its guard (S4.7): what a tree, its builds and a deployment are compared with, and the list that splits the unit suite into the twin suite and the demonstration suite. The record was written by `make accept-s4.7` on the Spark on 2026-12-09 |
| [experiments/splits](experiments/splits/README.md) with [scripts/native_du.py](scripts/native_du.py), [scripts/host_state.py](scripts/host_state.py) and [scripts/tuning_ledger.py](scripts/tuning_ledger.py) | The launch profiles of the pinned DU and the build of `du_gnb` (S5.1, with the monolithic profile of S5.4), the host-state record and the tuning ledger (S5.6, first pass). [DU contract](docs/interfaces/DU_GRANTS.md), [host contract](docs/interfaces/HOST_TUNING.md) |
| [experiments/infocom_ws](experiments/infocom_ws/README.md) with [scripts/ws_gate.sh](scripts/ws_gate.sh), [scripts/ws_tables.py](scripts/ws_tables.py) and [scripts/host_preflight.py](scripts/host_preflight.py) | The scaffold of the workshop paper (I-01): the draft records of protocol W, its planned cells, its declared levels and its claim map, with their validator and pair checker in `src/ocudu_cuda_isac/evaluation/workshop.py`; the lean gate of a step, `make accept-i<NN>`; the tables of the accepted environment, read from the runs of record with the hash of every file; and the read-only preflight of a further host. [Plan](docs/dev/DEVELOPMENT_INFOCOM_WS.md#i-01) |
| [configs/cells](configs/cells) with [src/ocudu_cuda_isac/episodes/cell.py](src/ocudu_cuda_isac/episodes/cell.py), [tests/integration/cell_profiles.py](tests/integration/cell_profiles.py) and [tests/integration/cell_stage.py](tests/integration/cell_stage.py) | The second cell (I-02): the record `cell-profile/v1` for `demo_20mhz` and `ota_100mhz` with the default entry of every source, the rule by which a grant, a set, an artifact and a plan name their cell and are refused on another, the grants and episode configurations of the new cell, the gate that runs the accepted drivers at 273 blocks, the launcher that names the record size of a ring, and `scripts/estimate_study.py`, the study behind the parity tolerances of a cell. [Cell profile](docs/interfaces/CELL_PROFILE.md) |
| [configs/episodes/ws_common.json](configs/episodes/ws_common.json) and the six `ws_<kind>_<cell>.json` beside it, with [src/ocudu_cuda_isac/episodes/research_set.py](src/ocudu_cuda_isac/episodes/research_set.py), [src/ocudu_cuda_isac/sensing/windows.py](src/ocudu_cuda_isac/sensing/windows.py), [scripts/research_sets.py](scripts/research_sets.py) and [tests/integration/paired_episodes.py](tests/integration/paired_episodes.py) | The research sets (I-03): one list of trajectories with its groups, three noise levels and three clutter states for six sets at both cells; the budget and its recorded approval, without which no set is traced; the trace through the accepted exporter, which can be stopped and started again; the reader that refuses `held_out` under a draft and `reserve` always; the split before a window is cut, the window index, the causal features and the join of the four stages. The sets themselves are under `data/episodes/`, which is not tracked. [Research sets](docs/interfaces/RESEARCH_SETS.md) |
| [native/ocudu_adapter/du/soak/](native/ocudu_adapter/du/soak/), with [src/ocudu_cuda_isac/episodes/du_sensing.py](src/ocudu_cuda_isac/episodes/du_sensing.py), [scripts/run_du.py](scripts/run_du.py), [tests/integration/du_soak.py](tests/integration/du_soak.py) and [configs/integration/du_soak.json](configs/integration/du_soak.json) | The sensor beside the scheduled gNB (I-04): the observer pool of the DU with its unit cases and its device side in `du_gnb`; the observer plan `du-observer/v1` that an arm names beside its plan; the reader that reconciles a launch, counts its windows and refuses a decision with the label `load_only` in a detection count; the launcher of the arms tap off, capture only and concurrent; and the driver of the gate with its configuration. [Interface page](docs/interfaces/DU_SENSING.md) |
| [native/sense_core/overlap/](native/sense_core/overlap/), with [src/ocudu_cuda_isac/episodes/gpu_sharing.py](src/ocudu_cuda_isac/episodes/gpu_sharing.py), [scripts/run_sharing.py](scripts/run_sharing.py), [experiments/infocom_ws/sharing](experiments/infocom_ws/sharing/README.md), [tests/integration/memory_paths.py](tests/integration/memory_paths.py) and [configs/integration/memory_paths.json](configs/integration/memory_paths.json) | The sharing controls with forced overlap (I-05): the two overlap factors as a host-free core with its unit cases, and `sense_overlap`, the sensor process of the study beside `sense_host`; the record `ws-sharing/v1` of the five entries and the two factors; the launcher that takes its receiver by name, sets an entry through the MPS control interface and reads it back, or records a blocked cell; the reader that measures the overlap of the two clients and refuses a line with the label `load_only` in a detection count; and the driver of the gate with its two configurations. [Interface page](docs/interfaces/GPU_SHARING.md) |
| [src/ocudu_cuda_isac/episodes/stage_views.py](src/ocudu_cuda_isac/episodes/stage_views.py), with [src/ocudu_cuda_isac/episodes/domain_matrix.py](src/ocudu_cuda_isac/episodes/domain_matrix.py), [src/ocudu_cuda_isac/evaluation/domain_matrix.py](src/ocudu_cuda_isac/evaluation/domain_matrix.py), [scripts/stage_matrix.py](scripts/stage_matrix.py), [experiments/infocom_ws/matrix/matrix.json](experiments/infocom_ws/matrix/matrix.json), [tests/integration/domain_matrix.py](tests/integration/domain_matrix.py) and [configs/integration/domain_matrix.json](configs/integration/domain_matrix.json) | The stage matrix (I-06, built and not accepted): the four receiver stages of an opportunity on one pilot support, formed from the records of a replay and from the stored channel; the evaluator that windows every arm through the accepted streams and scores a frozen artifact on any stage; the rows of the matrix with their checker; the resumable job that replays, fits, exports and scores at both cells; the declared study; and the driver of the gate with its two configurations. [Interface page](docs/interfaces/DOMAIN_MATRIX.md) |
| [gui](gui/index.html) | The live page of a deployment (S4.5): one static file that a page server of `src/ocudu_cuda_isac/page` serves and fills. [Page contract](docs/interfaces/LIVE_GUI.md) |
| [summarize_demo_results.py](summarize_demo_results.py) | A reader for the evidence of gate runs and deployments on a host: standard library, read-only, one small file to send. It imports nothing of the checkout |
| [summarize_all_results.py](summarize_all_results.py) | A reader for everything a host holds: the run of record of every sprint, every demonstration and the episode sets, without a run as an argument. Standard library, read-only, one small file to send. It loads `summarize_demo_results.py` from its own directory for the time of a window by owner |
| [build-demo.sh](build-demo.sh), [start-demo.sh](start-demo.sh) and [stop-demo.sh](stop-demo.sh) | The demonstration in three commands: wrappers of the Makefile targets that build what a deployment needs, deploy it in the background with its live page and the commands that open the page, and end it. They run no gate. [How](#build-start-and-stop-the-demonstration) |
| [native/obs_ring](native/obs_ring/README.md) | The observation record `obs/v1` and the ring `obs-ring/v1` between the receiver and a sensor on one host (S3.2): C++17 on the CPU with no OCUDU include, a producer, a consumer, the consumer tool `obs_tail` and the producer of known records `obs_feed`. [Observation contract](docs/interfaces/OBSERVATION.md) |
| [native/sense_core](native/sense_core/README.md) | The native sensing core that every timed sensing stage runs in (S3.6 built; S6.12 and S6.13 add to it): the cuSense front end as CUDA kernels with a host twin, a TensorRT engine host, the sensor process `sense_host` and the Python binding. [Contract](docs/interfaces/SENSE_CORE.md), [code levels](docs/architecture/RUNTIME.md) |

M1 shares one Spark under MPS, M2 uses two Sparks with a measured CX7 observation path, and M3 uses two GPU instances on one GB300 with a full-GPU control. They are built in the order M1, M3, M2. See [deployments](docs/architecture/DEPLOYMENTS.md), the [advisor demonstration](docs/demo/ADVISOR_DEMO.md) and the [upstream reuse ledger](docs/integration/UPSTREAM.md).
