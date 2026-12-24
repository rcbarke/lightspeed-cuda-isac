# Lightspeed: Receiver-Conditioned ISAC Across GPU-Accelerated RAN Architectures

**Index terms:** OCUDU, Sionna RT, DeepSig, Aerial. **Repository:** `lightspeed-cuda-isac`.

A reproducible testbed for receiver-conditioned integrated sensing and communication (ISAC) on GPU-accelerated radio access networks. Paired ray-traced channels from Sionna RT are replayed through the inline CUDA physical layer of DeepSig-OCUDU and, as a matched second receiver, through NVIDIA Aerial Framework, on an NVIDIA DGX Spark and on a Grace Blackwell Ultra 300 (GB300) station. One native sensing core of CUDA kernels and TensorRT engines reads what the receiver observes at four stages and from eight 5G NR reference signals, at 20 and 100 MHz, while it shares the GPU with the receiver under time slicing, MPS and MIG. The study measures how observation formation, allocation changes and GPU sharing condition sensing quality, radio correctness and decision timing.

**Submitted to the IEEE INFOCOM 2027 Workshop on Integrated Sensing and Communication with Cognition (ISAC^2).** This repository holds the code, the configurations, the frozen protocol and the recorded reduction of that paper. The data and the frozen models are [on Kaggle](#dataset-and-frozen-models). If you use, extend or build on this work, please [cite the paper](#citation).

![The live page of a deployment on one DGX Spark](docs/demo/live_gui_concurrent.png)

The live page of the demonstration: the CUDA PUSCH receiver and the native sensing core as two MPS clients on one GB10, a presence decision 1,764.6 us in the median after the first sample of its window, and that latency split into air time, RAN and ISAC. [Run it](#run-the-demonstration) | [what the page shows](docs/interfaces/LIVE_GUI.md)

[Dataset](#dataset-and-frozen-models) | [Status](#status) | [Reproducing the study](#reproducing-the-study) | [Quickstart](#quickstart) | [Demonstration](#run-the-demonstration) | [Repository layout](#repository-layout) | [Paper to code](#from-the-paper-to-the-code) | [Documentation](#documentation) | [Citation](#citation)

---

## Dataset and frozen models

The repository is the code distribution. The records of the study, its timed sessions, its frozen models and the stored channels are published as seven Kaggle datasets: the original protocol W version 1 and its three research-channel datasets, and the review addendum and its two dedicated SRS SDK channel datasets. [Kaggle collection](https://www.kaggle.com/work/collections/19845607).

| Dataset | Holds | Size |
|---|---|---|
| [Protocol W version 1: records, timed sessions and frozen models](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-protocol-1-publish) | The 631,516 record files of the thirteen dataset units with their index, the timed sessions of both hosts, the frozen protocol and the study's self-trained CNN and CNN–GRU sensing models, other frozen artifacts, and their evaluations | 131 GB |
| [Research channels, 20 MHz cell](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-research-cfrs-20-mhz) | The stored channels and noise of `ws_pusch_20`, `ws_srs_20` and `ws_sources_20` | 43 GiB |
| [Research channels, 100 MHz cell, PUSCH and SRS](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-research-cfrs-100-mhz-pusch-srs) | `ws_pusch_100` and `ws_srs_100`; the PUSCH channels are also used by the AI Tukey addendum | 112 GiB |
| [Research channels, 100 MHz cell, further sources](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-research-cfrs-100-mhz-misc) | `ws_sources_100` | 119 GiB |
| [Neural ISAC: NVIDIA learned-component evaluations](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-neural-isac) | Frozen review addendum: AI Tukey channel-estimation fits, NeuralMTI v0.1.0 evaluations, receiver/SDK traces, scores and diagnostics | 59.23 GB |
| [SRS SDK research channels, 100 MHz, training and validation](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-cfrs-100-mhz-srs-sdk-tv) | `ws_srs_sdk_100`: 74 matched pairs at 400 SRS occasions/s (10 training, 64 validation) | 159.69 GB |
| [SRS SDK research channels, 100 MHz, held-out](https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-cfrs-100-mhz-srs-sdk-held-out) | `ws_srs_sdk_100`: 32 matched pairs on four disjoint held-out trajectories | 69.05 GB |

The first four sizes are as the page of the first dataset states its version 1 and as the archives of the other three were packed. The addendum sizes are indexed payloads in decimal GB before archive overhead, excluding two SRS SDK reserve pairs from the stated split sizes. Together the seven datasets account for over 710 GB of data and models.

- **Which one to take.** The original protocol W version 1 underlies the manuscript's receiver-stage, sensing, allocation, portability and GPU-sharing results, including the evaluations of our self-trained CNN and CNN–GRU detectors. The Neural ISAC addendum supplies the NVIDIA learned-component results. The original three research-channel datasets contain six sets, 2,300 matched target-present and target-absent pairs, 292.13 GB; the two dedicated SRS SDK datasets supply the 400 Hz SRS inputs for NeuralMTI.
- **Start with the notebook.** [The walkthrough](https://www.kaggle.com/code/rcbarke/lightspeed-protocol-1-walkthrough) reads the first dataset in place, from the index to one file of scores and one frozen model.
- **Every file has a hash.** `experiments/infocom_ws/dataset_index.jsonl` names each record file with its unit, set, group, cell, source, stage and receiver, its size and its SHA-256. It is stored through Git LFS: run `git lfs pull` in a clone, or a pointer of three lines stands in its place.
- **Layout, verification and how the archives were packed** are on [the dataset page](docs/interfaces/WS_DATASET.md). How to put a download where the tools of this repository read it is in [Reproducing the study](docs/REPRODUCING.md#3-get-the-data).
- **The review addendum.** [AI Tukey](https://docs.nvidia.com/aerial/framework/latest/tutorials/generated/ai_tukey_filter_training_tutorial.html) is NVIDIA's channel-filter architecture with four fits trained by the study team; [NeuralMTI](https://huggingface.co/nvidia/aerial-isac-neural-mti) uses NVIDIA's released v0.1.0 checkpoint without retraining. The I-18–I-20 records are indexed under `experiments/infocom_ws/addendum/dataset/` and the later I-21 controls are documented separately in [the repository](experiments/infocom_ws/controls/README.md). See [the addendum](docs/interfaces/WS_ADDENDUM.md) and [the dataset page](docs/interfaces/WS_DATASET.md).

Please [cite the paper](#citation) when you use the data, the models or the code.

---

## Status

| Body of work | What it is | Status |
|---|---|---|
| Demonstration (Sprints 0 to 4.5 and 5.2) | A cuSense-like sensing pipeline on the receiver's own channel estimate, beside the CUDA PUSCH receiver as a second MPS client on one DGX Spark, with a live KPI page | Complete. Guarded by one record, `experiments/demo/baseline.json` (Sprint 4.7) |
| Scheduled gNB (Sprint 5.1) | The DU of the pinned source with its scheduler bound to the replayed grids, in place of the staged harness | Complete |
| Workshop study, protocol W version 1 (steps I-01 to I-17) | Four observation stages, eight reference-signal sources, two cells, allocation patterns, the receiver's context, 46 GPU-sharing settings on two hosts and a second receiver, frozen before any held-out entry was read | Complete. Frozen under the seal `bbea9c4d8c3cad00`, tag `ws-protocol-1`, collected once and reduced |
| Review addendum (steps I-18 to I-21) | The trained channel filter of Aerial Framework and the learned clutter suppressor of the Aerial ISAC SDK, each as released, behind protocol W version 1 | Complete. Frozen behind version 1, which is unchanged |
| Digital twin study | Scene geometry and algorithm selection at matched radio performance: every algorithm, compute and RAN ablation of the plan, built first in the room of the paper and then read in several scene geometries, on the DGX Spark and on the GB300 | Planned. Its plan is in [docs/dev](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md), and it says [where the work resumes](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#where-to-resume) |
| Over the air | The same sensing core on Aerial-OCUDU with radios and commercial UEs | Planned. Its plan is in [docs/dev](docs/dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md) |

**The scope of the first paper is closed.** Its models, its validation thresholds and its comparisons were frozen before a held-out entry was read. Protocol W version 1 was collected once on the DGX Spark and on the GB300 station, 631,516 record files and 90.17 GB, and reduced by a tool that launches nothing. The original protocol W version 1 claims are bound to their records in `experiments/infocom_ws/claims.json`, and `experiments/infocom_ws/manuscript/` holds its reduction of record. The NVIDIA neural-stage results follow the separately frozen [review addendum](docs/interfaces/WS_ADDENDUM.md) and its [subsequent controls](experiments/infocom_ws/controls/README.md).

**Findings as submitted.** The executed receiver estimate lowers the estimation error of pilot least squares by 7.5 to 7.6 dB, and a detector that is trained on the cleaner stage transfers poorly to the noisier one. A partial allocation raises the median false-alert rate of a full-band CNN at 100 MHz from 1.04 percent to 100 percent, and causal models that are trained across allocations recover discrimination on the patterns they have seen without holding their calibration on schedules they have not. Explicit receiver context shows no consistent gain. Native CUDA and TensorRT cut the median processing time of the sensing chain from 624 to 130 us on the GB10, while acquisition remains 81 percent of the latency from the first contributing sample. Under forced overlap on the GB300, the median 99th percentile from submission to engine completion falls from 763.5 us under time slicing to 170.0 us with GPU instances. Matched pilots alone do not carry a calibrated threshold from one receiver to the other. Of the two learned stages of the review addendum, the released configuration of NeuralMTI reports none of 64 positives in the room, where its detector evaluates path lengths of 57.3 to 72.0 m and the strongest returns lie within 19.5 m, which the paper states as no failure of the network; and four fits of the AI Tukey channel filter each return all 3,456 held-out transport blocks and establish no detection gain over the default filter. The paper holds the protocol and the full set of results, and [the reduction](docs/interfaces/WS_REDUCTION.md#what-the-reduction-states) states each number beside its record.

**What the results are.** Every result is a replay: stored ray-traced channels are applied to legal uplink grids that enter the upper PHY of the receiver, with no radio hardware and no attached UE. The room, the carrier and the cell profiles are fixed, and a row of a build acceptance is kept apart from a row on held-out trajectories. Comparisons across scene geometries are left to the study that follows. The rows of the second receiver carry the label `functional`, and the timed session of the DGX Spark ran on a host that was not quiet. [The claims and the cells that support each](docs/dev/DEVELOPMENT_INFOCOM_WS.md#what-the-paper-claims-and-which-cells-support-it)

---

## Reproducing the study

[docs/REPRODUCING.md](docs/REPRODUCING.md) is the guide. It has one section for each of these, with the hardware each needs and the commands in order.

| To | You need | Start at |
|---|---|---|
| Run the portable checks of the code | Any Linux host. No GPU, no download | [Quickstart](#quickstart) |
| Read the number behind a table, a figure or a sentence of the paper | The checkout alone | [The records in the tree](docs/REPRODUCING.md#4-read-the-records-in-the-tree) |
| Form the original protocol W version 1 tables, Figure 2 and the notes again from the published records | The first Kaggle dataset. No GPU | [Reduce the published records](docs/REPRODUCING.md#5-reduce-the-published-records) |
| Read the AI Tukey and NeuralMTI addendum results and controls | Neural ISAC records and the checkout | [The review addendum](docs/interfaces/WS_ADDENDUM.md) |
| Run a receiver or a detector of your own on the same scenes | The research channels | [The research sets](docs/REPRODUCING.md#6-use-the-research-sets) |
| Collect protocol W again on hardware | A DGX Spark, and a GB300 station for its rows | [Collect the protocol again](docs/REPRODUCING.md#7-collect-the-protocol-again) |
| Rebuild one step of the study from its inputs | A DGX Spark | [Rebuild a step](docs/REPRODUCING.md#8-rebuild-a-step) |
| Show the demonstration | A DGX Spark | [Run the demonstration](#run-the-demonstration) |

---

## Quickstart

A core host runs the component tests, the replay fixture and every reader of the records. It needs Linux with Python 3.11 or newer, `venv`, Git, GNU Make and Bash, and no GPU.

```bash
git clone https://github.com/rcbarke/lightspeed-cuda-isac.git
cd lightspeed-cuda-isac
make env                                              # the isac virtual environment
source isac/bin/activate
python scripts/verify_environment.py --profile core
make check                                            # the source pins, the twin suite and the replay fixture
```

Clone without `--recursive`: the pinned sources are fetched by `make hydrate` on a host that builds them. The tests that need NumPy are skipped until `python -m pip install 'numpy>=2.2.6'` has run. `make help` lists every command.

The study can be read from the checkout before anything is downloaded:

```bash
make ws-plan                                          # what the reduction holds: the ledger, the readers, the comparisons
make ws-status                                        # every record of the reduction by its hash
PYTHONPATH=src python -m ocudu_cuda_isac.evaluation.workshop validate experiments/infocom_ws
```

The last command validates the frozen protocol: its families, its cells and their pairs, its levels and the claim map. A simulation host, with Sionna and Sionna RT, and a native host, with the CUDA receiver, are set up in [Reproducing the study](docs/REPRODUCING.md#2-set-up-a-host).

---

## Run the demonstration

Three scripts at the top of the checkout wrap the targets of the Makefile that build, deploy and end the demonstration on a DGX Spark. They are the shortest way from a clone to the page above.

```bash
./build-demo.sh            # once per checkout: builds what is missing and skips what is there
./start-demo.sh remote     # deploys in the background, prints the SSH tunnel and the address of the page (or: local)
./stop-demo.sh             # the visit in flight ends, the deployment closes and names its evidence
```

`build-demo.sh` creates the `isac` environment, fetches the pinned sources and builds the patched CUDA receiver, its adapter and the native sensing core. `start-demo.sh remote` is for a browser on a second machine, and `start-demo.sh local` for one on the desktop of the Spark. A deployment loops through eight scenarios, among them the receiver alone, the sensor alone, both as MPS clients and both under time slicing, and the page shows the radio, the sensing and the system figures of each as it is measured. [The walkthrough](docs/demo/CUSENSE-LIKE_DEMO.md) | [the deployment](docs/interfaces/CUSENSE-LIKE_DEMO.md)

### Build, start and stop the demonstration

```bash
./build-demo.sh                  # build what is missing; status 0 when a deployment can start
./build-demo.sh --check          # build nothing and list what is there
./build-demo.sh --force          # build the adapter and the sensing core again (--jobs N for the native builds)
./build-demo.sh --inputs         # build nothing: print the recorded run that a deployment replays

./start-demo.sh remote           # the browser runs on a second machine: prints the tunnel and the address of the page
./start-demo.sh local            # the browser runs on the desktop of the Spark
./start-demo.sh remote --test    # one pass that ends by itself on the table of verdicts
./start-demo.sh remote --loops 4 --wait 600 --ssh USER@ADDRESS -- --scenario concurrent

./stop-demo.sh                   # as one Ctrl-C of make demo: the visit in flight ends and no other one starts
./stop-demo.sh --now             # interrupt the visit in flight as well
```

| Script | What it wraps | What it looks at first |
|---|---|---|
| `build-demo.sh` | `make env`, `make hydrate`, `make env-full` and `make core-env` under the constraints of `environments/`, `make native-build-o3`, `make adapter-build-o3`, `make core-build TENSORRT=on` | Each product. A step whose product is there is skipped, so a second call builds nothing |
| `start-demo.sh` | `make demo-page` with its viewer and a new directory `results/runs/demo-<host>-<time>`, in a session of its own | `build-demo.sh --check`, and a deployment of this checkout that runs already: one deployment at a time |
| `stop-demo.sh` | The signal that Ctrl-C gives the runner, and `make mps-stop` for a daemon that an interrupted deployment left | `build/demo/current`, which names the deployment that `start-demo.sh` started |

The scripts run no gate and measure nothing by themselves. A deployment replays three recorded inputs that no build makes: the frozen model, the run of the native core with its TensorRT engine, and the episode set. `build-demo.sh` says whether they are on the host and how they are made. Without the hardware, `make gui-replay RUN=<deployment>` plays a recorded deployment in a loop, and `make gui-fixture` needs no deployment at all. [Every option, a further host and the page from a second machine](docs/guides/RUNBOOK.md#build-start-and-stop-the-demonstration)

---

## Repository layout

Every directory of the checkout, with the files that a reader looks for first. [The code map](docs/guides/CODE_MAP.md) is the longer table: each tool beside the sprint or the step that built it.

```
lightspeed-cuda-isac/
|-- README.md                         This file
|-- NOTICE.md                         Attribution and distribution: what the pinned sources keep
|-- CITATION.cff                      How to cite the paper, in the Citation File Format
|-- Makefile                          Every command of the repository. make help lists them
|-- pyproject.toml                    The Python package ocudu_cuda_isac
|-- build-demo.sh                     Build what a deployment of the demonstration needs
|-- start-demo.sh                     Deploy the demonstration with its live page
|-- stop-demo.sh                      End the deployment
|-- quiet_host.py                     Make a host quiet for a timed session, and put it back
|-- .gitmodules                       The seven pinned sources under ext/
|-- .gitattributes                    The dataset index is a file of Git LFS
|-- .gitignore                        Host-local products: isac/, build/, results/runs/, data/episodes/
|-- .github/
|   `-- workflows/
|       `-- portable.yml              Hosted CPU checks: the pins, both unit suites and the replay fixture
|
|-- docs/
|   |-- README.md                     Documentation index: start here
|   |-- REPRODUCING.md                Reproduce the study: hosts, data, reduction, collection, troubleshooting
|   |-- architecture/                 SYSTEM, DEPLOYMENTS, ABLATIONS (the registry of the axes), RUNTIME
|   |-- demo/                         The walkthrough of the demonstration, the DGX Spark bring-up, the picture above
|   |-- guides/                       RUNBOOK (every component by hand), CODE_MAP (code by sprint and step)
|   |-- integration/                  OCUDU, AERIAL, STATION (the GB300), UPSTREAM (what is reused)
|   |-- interfaces/                   One contract page for each component and each step of the study
|   |-- research/                     EVALUATION (the measurement protocol), REFERENCES
|   |-- history/                      ACCEPTANCE: the record of every accepted sprint and step
|   `-- dev/                          The plan documents, the testing rules, the environment and the native baseline
|
|-- src/
|   `-- ocudu_cuda_isac/              The Python package: references, plans, readers and evaluators
|       |-- __init__.py, __main__.py, replay.py
|       |                             The replay contract and its smoke check
|       |-- episodes/                 Offline stimulus, plans and readers. Never called from a slot loop
|       |   |-- grant.py, schedule.py, episode.py, episode_set.py, rt_channel.py, sionna_pusch.py
|       |   |                         Grants, the grant schedule, the matched channel pair, sets, ray-traced channels
|       |   |-- cell.py, research_set.py, allocation.py
|       |   |                         The cell profile, the research sets and the allocation patterns
|       |   |-- grid_apply.py, replay_pusch.py, pilot_ls.py, snapshot_ring.py, native_estimate.py
|       |   |                         The staged replay: channel application, decode, pilot LS (O2), ring, O3
|       |   |-- pilot_features.py, presence_head.py, cusense_frontend.py, sense_core.py
|       |   |                         Evaluator sides of the sensing chains and of the native core
|       |   |-- mps_pacing.py, gpu_sharing.py, mig_bridge.py
|       |   |                         Paced clients under MPS, the sharing controls, the GPU instances of the station
|       |   |-- du_grants.py, du_sensing.py, split_profiles.py
|       |   |                         The scheduled gNB: live allocations, the sensor beside it, both cells
|       |   |-- stage_views.py, domain_matrix.py, stage_controls.py
|       |   |                         The four receiver stages on one pilot support, the stage matrix and its controls
|       |   |-- channel_sources.py, further_sources.py, srs_baseline.py, srs_sweep.py, srs_suppressor.py
|       |   |                         The sensing sources and the released SRS chain as a baseline
|       |   |-- context_matrix.py     The receiver's context under the allocation patterns
|       |   `-- aerial_stimulus.py, framework_pusch.py, filter_channels.py
|       |                             The second receiver: its stimulus, its estimates, the channels of its filter
|       |-- sensing/                  The host-free sensing reference. It imports no OCUDU binding and no simulator
|       |   |-- obs.py, pilot_ls.py, native_estimate.py
|       |   |                         The observation record and ring, the references of the stages O2 and O3
|       |   |-- features.py, presence.py, cusense.py, template_control.py, windows.py
|       |   |                         Radar cube and delay-Doppler, the presence head, the cuSense-like chain, windows
|       |   |-- causal.py, conditioning.py
|       |   |                         The causal encoder and what a model is told about the receiver
|       |   |-- export.py, runtime.py Export for the engine host, and the native core from Python
|       |   |-- models/               cusense_cnn.py, gru.py: the model entries
|       |   `-- sources/              pusch_dmrs.py, srs.py, further.py: the registry of the sensing sources
|       |-- evaluation/               Offline evaluation: records joined to truth after a run
|       |   |-- demo.py, recount.py, deployment.py, baseline.py
|       |   |                         The scorecard, its second reduction, the deployment and the guard
|       |   |-- workshop.py, campaign.py, collection.py, reduction.py
|       |   |                         Protocol W: its records, its campaign, its collection and its reduction
|       |   |-- domain_matrix.py, stage_controls.py, channel_sources.py, further_sources.py, context_matrix.py
|       |   |                         The rows and the checkers of the stage, source and context families
|       |   |-- srs_baseline.py, srs_sweep.py, srs_suppressor.py, controls.py, addendum.py
|       |   |                         The released SRS chain, its learned suppressor, its controls, the addendum
|       |   `-- receivers.py, framework_pusch.py, trained_filter.py, host_chain.py
|       |                             Two receivers on one stimulus, the trained filter, a further host
|       |-- telemetry/                The KPI stream of a deployment: aggregator, feed, follow, kpi, samplers, visit
|       `-- page/                     The live page: frame, server, source, screens
|
|-- native/
|   |-- obs_ring/                     The observation record and the shared-memory ring: C++17, no OCUDU include
|   |   `-- include/obs/, src/, tests/, tools/
|   |-- ocudu_adapter/                The native adapter, built out of tree against the pinned receiver
|   |   |-- fixtures/, replay/, receiver/
|   |   |                             The grant fixture, the channel application and the receiver dispatch
|   |   |-- observer/, transport/, estimate/, pacing/
|   |   |                             Pilot LS, the ring producer, the capture of the estimate, the pacer
|   |   |-- du/, ingress/             The scheduled gNB du_gnb with its grant binding and its observer pool
|   |   `-- srs/, sources/            SRS on the estimator of the pin, and the six further sources
|   `-- sense_core/                   The native sensing core: CUDA kernels and a TensorRT engine behind a C API
|       `-- include/sense_core/, src/, host/, overlap/, python/, tests/, tools/
|
|-- adapters/
|   `-- aerial_framework/             The tap on the receiver of Aerial Framework, its replay, its trained filter
|       `-- runner/                   The timed runner on its PUSCH pipeline
|-- baselines/
|   `-- aerial_isac_sdk/              The released SRS chain of the Aerial ISAC SDK, run unmodified
|-- patches/
|   `-- ocudu/                        One read-only patch of the receiver: the export of its estimate
|-- ext/
|   |-- README.md, lock.json          The lock of the seven pinned sources
|   `-- <source>/                     Git submodules, fetched by make hydrate: CUDA-OCUDU, Sionna, Sionna RT,
|                                     and four NVIDIA Aerial repositories as read-only references
|-- environments/                     Host notes and the validated third-party constraints
|
|-- configs/
|   |-- smoke_replay.json, smoke_timing.json
|   |-- cells/                        The cell profiles: demo_20mhz, ota_100mhz, sdk_100mhz
|   |-- episodes/                     Episode sets: the demonstration, and ws_<kind>_<cell> of the study
|   |-- grants/                       Uplink grant records
|   |-- hosts/                        The profile of each reference host
|   `-- integration/                  One configuration for each gate and each quick check
|
|-- experiments/
|   |-- README.md
|   |-- demo/                         The frozen profile of the demonstration and its baseline record
|   |-- splits/                       The launch profiles of the scheduled gNB
|   |   `-- grants/
|   |-- infocom_ws/                   Protocol W of the workshop study: every record of it
|   |   |-- protocol.json, cells.jsonl, levels.json, levels_derived.json, claims.json, tables.json
|   |   |-- dataset_index.jsonl, campaign_summary.json
|   |   |-- gates/                    What the gate of each step runs
|   |   |-- sets/, matrix/, sources/, baseline/, framework/, allocation/, sharing/, station/, hosts/
|   |   |                             The declared study of each step
|   |   |-- campaign/                 The lists of the protocol, the rehearsals and the freeze
|   |   |-- manuscript/               The ledger of the paper, the reduction of record and its binding
|   |   |-- addendum/                 The review addendum: filter/, suppressor/, reduction/, dataset/
|   |   `-- controls/                 The two controls of the learned suppressor
|   `-- conference/                   The matrix of the longer study, planned
|
|-- scripts/
|   |-- bootstrap_env.sh, verify_environment.py, check_pins.py, source_archives.py, checkout_path.py,
|   |   install_native_deps.sh        Environment and pinned sources
|   |-- build_ocudu.sh, native_ocudu.py, receiver_patch.py, native_adapter.py, native_core.py, native_du.py,
|   |   tap_timing.cpp                Native builds, each with a receipt
|   |-- run_smoke.sh, run_spark_baseline.sh, verify_pusch_log.py, verify_sprint2.py, estimate_study.py
|   |                                 The smoke, the published receiver baseline and its audits
|   |-- accept_s0.sh ... accept_s5_2.sh, ws_gate.sh
|   |                                 The gate of each sprint, and the lean gate of a step of the study
|   |-- run_tests.py, demo_guard.py   The two unit suites, and the guard of the demonstration
|   |-- export_rt_episode.py, research_sets.py, train_presence.py, train_cusense.py, train_context.py
|   |                                 Ray-traced episodes, the research sets and the fits
|   |-- run_m1.py, run_demo.py, show_demo.py, serve_gui.py, run_du.py, run_sharing.py, run_m3.py
|   |                                 Launchers: two clients on one GPU, the deployment, the gNB, sharing, MIG
|   |-- stage_matrix.py, stage_controls.py, source_stage.py, further_stage.py, run_srs_baseline.py,
|   |   run_srs_sweep.py, context_matrix.py, framework_replay.py, export_aerial_stimulus.py,
|   |   framework_filter_reading.py   The job of each step of the study
|   |-- trained_filter.py, run_srs_suppressor.py, ws_addendum.py, ws_addendum_reduce.py, ws_controls.py
|   |                                 The review addendum
|   |-- run_workshop.py, ws_stage.py, ws_collect.py, ws_collection.py, ws_reduce.py, ws_records.py,
|   |   ws_tables.py                  Protocol W: rehearsal, freeze, collection, reduction and tables
|   |-- host_preflight.py, host_chain.py, host_state.py, tuning_ledger.py
|   |                                 A further host, the host state and the tuning ledger
|   `-- du_real_time.py, i06_diag.py, i06_diag_v2.py, s51_collect.py
|                                     Read-only diagnostics
|-- figures/
|   `-- infocom_ws/                   recipes.py: the recipes of the five tables and of Figure 2
|-- summarizers/                      Read-only readers of what a host holds, each one small file to send
|-- gui/                              index.html: the one static file of the live page
|
|-- tests/
|   |-- suites.json                   Which module is of the demonstration suite. Every other one is of the twin suite
|   |-- test_*.py                     The gate scripts, the builders, the pins, the plan and the public documents
|   |-- unit/                         One module for each component and each driver, with their doubles
|   |-- integration/                  The driver of each gate: it runs on the hardware, and as a rehearsal without
|   |-- audit/                        The graders of the receiver transcripts
|   |   `-- transcripts/
|   `-- hardware/                     What only the reference hosts can run
|
|-- data/                             README and manifests/. Episodes go under data/episodes/, which Git ignores
|   `-- manifests/
`-- results/                          README. Runs are written under results/runs/ and results/infocom_ws/, ignored
```

---

## From the paper to the code

Each part of the paper beside the code that produces it and the page that states its contract. The sections, tables and equations are numbered as in the manuscript as submitted, and [the page of the submission](docs/interfaces/WS_SUBMISSION.md) sets each of them beside its record.

| In the paper | Code | Contract |
|---|---|---|
| Sec. III-A and Eq. 1, the observation stages O0 to O3 | `native/ocudu_adapter/observer/` and `estimate/`, `patches/ocudu/`, `src/ocudu_cuda_isac/sensing/pilot_ls.py` and `native_estimate.py`, `episodes/stage_views.py` | [Pilot least squares](docs/interfaces/PILOT_LS.md), [the receiver's own estimate](docs/interfaces/NATIVE_ESTIMATE.md), [the stage matrix](docs/interfaces/DOMAIN_MATRIX.md) |
| Sec. III-A, the eight signal sources | `src/ocudu_cuda_isac/sensing/sources/`, `native/ocudu_adapter/srs/` and `sources/`, `scripts/source_stage.py`, `scripts/further_stage.py` | [SRS](docs/interfaces/CHANNEL_SOURCES.md), [the six further sources](docs/interfaces/FURTHER_SOURCES.md) |
| Sec. III-B and Eq. 2, the cuSense-like chain and its CNN | `src/ocudu_cuda_isac/sensing/cusense.py`, `sensing/models/cusense_cnn.py`, `scripts/train_cusense.py` | [cuSense front end and location model](docs/interfaces/CUSENSE_FRONTEND.md) |
| Sec. III-B, the classical detectors | `src/ocudu_cuda_isac/sensing/features.py`, `presence.py`, `template_control.py` | [Radar cube and features](docs/interfaces/PILOT_FEATURES.md), [presence head](docs/interfaces/PRESENCE_HEAD.md) |
| Sec. III-B and Eq. 3, the causal GRU and its scheduling context | `src/ocudu_cuda_isac/sensing/causal.py`, `conditioning.py`, `sensing/models/gru.py`, `scripts/train_context.py` | [The receiver's context](docs/interfaces/CAUSAL_ENCODERS.md) |
| Sec. III-C, the observation ring | `native/obs_ring/`, `native/ocudu_adapter/transport/`, `src/ocudu_cuda_isac/sensing/obs.py` | [Observation contract](docs/interfaces/OBSERVATION.md), [observations on the ring](docs/interfaces/SNAPSHOT_RING.md) |
| Sec. III-C and Eq. 4, the parts of a decision time | `src/ocudu_cuda_isac/evaluation/demo.py`, `native/sense_core/` | [The scorecard](docs/interfaces/DEMO_SCORECARD.md), [native sensing core](docs/interfaces/SENSE_CORE.md) |
| Sec. IV-A, the propagation data and the radio configuration | `scripts/export_rt_episode.py`, `scripts/research_sets.py`, `configs/cells/`, `configs/episodes/ws_*.json` | [Research sets](docs/interfaces/RESEARCH_SETS.md), [cell profile](docs/interfaces/CELL_PROFILE.md), [channel episodes](docs/interfaces/EPISODE.md) |
| Sec. IV-B, splits, operating points and intervals | `src/ocudu_cuda_isac/sensing/windows.py`, `evaluation/workshop.py`, `evaluation/reduction.py` | [Evaluation protocol](docs/research/EVALUATION.md), [the campaign](docs/interfaces/WS_CAMPAIGN.md) |
| Sec. IV-C, the receiver and the runtime experiments | `scripts/native_ocudu.py`, `native/ocudu_adapter/receiver/`, `scripts/run_du.py`, `scripts/native_du.py` | [Receiver replay](docs/interfaces/REPLAY_PUSCH.md), [the scheduled gNB](docs/interfaces/DU_GRANTS.md), [OCUDU integration](docs/integration/OCUDU.md) |
| Sec. V-A and Table I, stage transfer | `scripts/stage_matrix.py`, `src/ocudu_cuda_isac/evaluation/domain_matrix.py` | [The stage matrix](docs/interfaces/DOMAIN_MATRIX.md) |
| Sec. V-B and Table II, the sources | `scripts/source_stage.py`, `scripts/further_stage.py`, `src/ocudu_cuda_isac/evaluation/channel_sources.py`, `further_sources.py` | [SRS](docs/interfaces/CHANNEL_SOURCES.md), [the six further sources](docs/interfaces/FURTHER_SOURCES.md) |
| Sec. V-C and Table III, acquisition, background and decision rule | `scripts/stage_controls.py`, `src/ocudu_cuda_isac/evaluation/stage_controls.py` | [The half step of the stage matrix](docs/interfaces/DOMAIN_MATRIX.md#the-half-step) |
| Sec. V-D and V-E, the released SRS chain and its learned suppressor, NeuralMTI | `baselines/aerial_isac_sdk/`, `scripts/run_srs_baseline.py`, `run_srs_sweep.py`, `run_srs_suppressor.py`, `ws_controls.py` | [The released SRS chain](docs/interfaces/SRS_BASELINE.md), [the review addendum](docs/interfaces/WS_ADDENDUM.md) |
| Sec. VI, Table IV and Fig. 2(a,b), allocation and context | `scripts/context_matrix.py`, `src/ocudu_cuda_isac/episodes/allocation.py`, `evaluation/context_matrix.py`, `experiments/infocom_ws/allocation/` | [The receiver's context](docs/interfaces/CAUSAL_ENCODERS.md) |
| Sec. VII-A, the native runtime | `native/sense_core/`, `scripts/native_core.py`, `src/ocudu_cuda_isac/sensing/export.py` | [Native sensing core](docs/interfaces/SENSE_CORE.md), [code levels](docs/architecture/RUNTIME.md) |
| Sec. VII-B, Table V and Fig. 2(c), GPU sharing | `scripts/run_m1.py`, `run_sharing.py`, `run_m3.py`, `native/sense_core/overlap/`, `src/ocudu_cuda_isac/episodes/gpu_sharing.py`, `mig_bridge.py`, `split_profiles.py` | [Paced clients under MPS](docs/interfaces/MPS_PACING.md), [sharing controls](docs/interfaces/GPU_SHARING.md), [the gNB at both cells](docs/interfaces/SPLIT_PROFILES.md), [GPU instances](docs/interfaces/MIG_BRIDGE.md) |
| Sec. VII-C and VII-D, the second receiver and its trained filter, AI Tukey | `adapters/aerial_framework/`, `scripts/framework_replay.py`, `scripts/trained_filter.py`, `src/ocudu_cuda_isac/evaluation/receivers.py` | [The Framework's receiver](docs/interfaces/FRAMEWORK_PUSCH.md), [Aerial ports](docs/integration/AERIAL.md), [the station](docs/integration/STATION.md) |
| Every number, table and figure | `experiments/infocom_ws/`, `scripts/run_workshop.py`, `ws_collect.py`, `ws_reduce.py`, `figures/infocom_ws/recipes.py` | [The collection](docs/interfaces/WS_COLLECTION.md), [the reduction](docs/interfaces/WS_REDUCTION.md), [the manuscript beside the collection](docs/interfaces/WS_MANUSCRIPT.md), [the manuscript as submitted](docs/interfaces/WS_SUBMISSION.md) |

---

## Documentation

[docs/README.md](docs/README.md) is the index. In short:

| Read | For |
|---|---|
| [Reproducing the study](docs/REPRODUCING.md) | Hosts, data, the reduction, the collection and what to do when a step fails |
| [System architecture](docs/architecture/SYSTEM.md) | The path of one observation, the stages, the two clocks, and what each host supplies |
| [Evaluation protocol](docs/research/EVALUATION.md) | Questions, controls, endpoints, denominators and uncertainty |
| [The dataset](docs/interfaces/WS_DATASET.md) | What is published, how it is laid out and how it is verified |
| [The demonstration](docs/demo/CUSENSE-LIKE_DEMO.md) and [the runbook](docs/guides/RUNBOOK.md) | A showing on one DGX Spark, and every component by hand |
| [The interface pages](docs/README.md#interface-reference) | The contract of each component and of each step of the study |
| [The acceptance record](docs/history/ACCEPTANCE.md) and [the plan](docs/dev/DEVELOPMENT.md) | What was accepted when, with its run, and the requirement it closed |

---

## Development history

The repository was built in numbered sprints and steps, each closed by one gate on the reference hosts and recorded as it was accepted. That record no longer leads this page: it is kept whole in [the acceptance record](docs/history/ACCEPTANCE.md), and the plans are in [docs/dev](docs/dev/DEVELOPMENT.md).

| Stage | Sprints or steps | Record | Plan |
|---|---|---|---|
| Install, native receiver and its published baseline | Sprints 0 and 1 | [Sprint 0](docs/history/ACCEPTANCE.md#sprint-0-acceptance) to [Sprint 1.2](docs/history/ACCEPTANCE.md#sprint-12-acceptance) | [Demonstration](docs/dev/DEVELOPMENT_DEMO.md) |
| A known waveform through a traced channel and the receiver | Sprint 2 | [Sprint 2.1](docs/history/ACCEPTANCE.md#sprint-21-acceptance) to [Sprint 2.4](docs/history/ACCEPTANCE.md#sprint-24-and-sprint-2-acceptance) | [Demonstration](docs/dev/DEVELOPMENT_DEMO.md) |
| Observation, features, models and the native core | Sprints 3.1 to 3.6 and 5.2 | [Sprint 3.1](docs/history/ACCEPTANCE.md#sprint-31-acceptance) to [Sprint 3.6](docs/history/ACCEPTANCE.md#sprint-36-accepted) | [Demonstration](docs/dev/DEVELOPMENT_DEMO.md) |
| Two clients on one GPU, the deployment and its page | Sprints 4.1 to 4.5 | [Sprint 4.1](docs/history/ACCEPTANCE.md#sprint-41-accepted) to [Sprint 4.5](docs/history/ACCEPTANCE.md#sprint-45-accepted) | [Demonstration](docs/dev/DEVELOPMENT_DEMO.md) |
| The guard of the demonstration and the scheduled gNB | Sprints 4.7 and 5.1 | [Sprint 4.7](docs/history/ACCEPTANCE.md#sprint-47-accepted), [Sprint 5.1](docs/history/ACCEPTANCE.md#sprint-51-accepted) | [Digital twin](docs/dev/DEVELOPMENT_DIGITAL_TWIN.md) |
| The workshop study | Steps I-01 to I-17 | [Status entries](docs/history/ACCEPTANCE.md#status-entries) | [Workshop paper](docs/dev/DEVELOPMENT_INFOCOM_WS.md) |
| The review addendum | Steps I-18 to I-21 | [Status entries](docs/history/ACCEPTANCE.md#status-entries) | [Review addendum](docs/dev/DEVELOPMENT_PEER_REVIEW.md) |

---

## Citation

If you use this repository, the dataset, the frozen models or any work derived from them, please cite the paper.

```bibtex
@unpublished{barker2026lightspeed,
  author = {Barker, Ryan and Seyfi, Tolunay and Irshad, Shazal and Ebrahimi Dorcheh, Alireza and Boone, Julia and Boccuzzi, Joseph and Dick, Chris and Hossain, Ekram and Afghah, Fatemeh},
  title  = {{Lightspeed: Receiver-Conditioned ISAC Across GPU-Accelerated RAN Architectures}},
  note   = {Submitted to the IEEE INFOCOM 2027 Workshop on Integrated Sensing and Communication with Cognition (ISAC$^2$)},
  year   = {2026}
}
```

## Acknowledgments

This research is supported by the NVIDIA Academic Grant Program, using Sionna RT, OCUDU and Aerial Framework. It is also supported in part by the State of South Carolina through the Battelle Savannah River Alliance Workforce Development Program, and by the National Science Foundation under Grants CNS-2202972, CNS-2318726 and CNS-2232048.

## License and attribution

See [NOTICE.md](NOTICE.md). The pinned sources under `ext/` keep their own license and notice files, and so do the datasets, the model weights and the paper. The terms of the original code of this repository are those of a `LICENSE` file at the top of the checkout: where the checkout holds none, no license is granted by this page.
