# Documentation

The documentation has three layers. **Guides** say how to run and reproduce things. **Reference** pages state how the system is built and what each component promises. **Records** keep what was accepted, when and on which run, and the plans that the work followed. A reader who is new to the repository needs the first layer and the top of the second.

## Start here

| To | Read |
|---|---|
| Understand what the repository is and what the paper found | [The top-level README](../README.md) |
| Reproduce the study, or a part of it | [Reproducing the study](REPRODUCING.md) |
| Download the data and check it | [The dataset as it is published](interfaces/WS_DATASET.md) |
| Follow one observation from the channel to a decision | [System architecture](architecture/SYSTEM.md) |
| See how a result is measured and what it is compared with | [Evaluation protocol](research/EVALUATION.md) |
| Show the demonstration on a DGX Spark | [The demonstration](demo/CUSENSE-LIKE_DEMO.md) |
| Find the code behind a section of the paper | [From the paper to the code](../README.md#from-the-paper-to-the-code) |
| Find the record behind a section, a table or a sentence of the paper as it was submitted | [The manuscript as submitted](interfaces/WS_SUBMISSION.md) |
| See what the study that follows the paper builds, and where its work resumes | [The digital twin plan](dev/DEVELOPMENT_DIGITAL_TWIN.md#where-to-resume) |
| Look up a word of these pages | [Conventions](#conventions) |

## Guides

| Page | Use it for |
|---|---|
| [Reproducing the study](REPRODUCING.md) | The reference hosts, the setup of a host, the published data, the records in the tree, the reduction, the research sets, the collection on hardware, one step alone, and what to do when something fails |
| [The demonstration](demo/CUSENSE-LIKE_DEMO.md) | What the demonstration shows, the sensing pipeline on its page, a three-minute walkthrough, and how a deployment is started and shown from a second machine |
| [DGX Spark receiver bring-up](demo/SPARK.md) | From a clean checkout to the published CPU and CUDA receiver baseline and a decoded replay, command by command |
| [Runbook](guides/RUNBOOK.md) | Every component of the demonstration by hand: its unit gate, its gate on the hardware, and the command that reads its evidence back |
| [Code map](guides/CODE_MAP.md) | Every directory and tool beside the sprint or the step that built it |
| [Environment](dev/ENVIRONMENT.md) | Operating system packages, the `isac` environment and each runtime, with the check of each |
| [Native baseline](dev/NATIVE_BASELINE.md) (*held*) | The build of the pinned receiver and the one-layer result of its paper, with grading and troubleshooting |
| [Evidence of a run](dev/REPRODUCE.md) | What a run directory must hold, how a gate is run again, and the two readers that summarize what a host holds |

## Architecture and method

| Page | Use it for |
|---|---|
| [System architecture](architecture/SYSTEM.md) | The path of one observation, the stages O0 to O3 and what a model may see of each, the two clocks, and the registries of source, UE realization and host |
| [Deployment modes](architecture/DEPLOYMENTS.md) | One GPU under MPS, two hosts over one link, and two GPU instances on the station; the functional splits; the memory paths and the sharing controls |
| [Ablation axes](architecture/ABLATIONS.md) | The registry: every factor that a study varies as an axis, every option as an entry with one module and one test. The validator of the protocol reads this page |
| [Code levels and the native core](architecture/RUNTIME.md) | Which code runs at which level, the process layout, the native sensing core that every timed stage runs in, the timing boundaries, and which run supports which claim |
| [Evaluation protocol](research/EVALUATION.md) | Questions and controls, endpoints and denominators, what keeps training and evaluation apart, external validity, and the comparison with cuSense |
| [References](research/REFERENCES.md) (*held*) | Primary papers, repositories, datasets and product documentation |
| [OCUDU integration](integration/OCUDU.md) | The receiver path in the pinned tree, where its estimate lives, its splits and reference signals, and what was found while it was integrated |
| [Aerial ports](integration/AERIAL.md) | Aerial Framework as the second receiver, what was shown on each host, and the swap to Aerial-OCUDU for work over the air |
| [The station](integration/STATION.md) (*held*) | What the GB300 station showed beside the reference host, and what it changes in the paper |
| [Upstream reuse](integration/UPSTREAM.md) | Which source supplies what, and the boundary between reused and original code |

## Interface reference

One page for each component and for each step of the study. A page states the record schemas of its component, its tools and their options, its gate and, where it was accepted on the hardware, the run that accepted it with what that run measured. The pages were written with the steps that built the components, so each speaks of its sprint (`S<n>.<m>`) or its step (`I-<nn>`), and [the acceptance record](history/ACCEPTANCE.md) holds the same runs in the order of time.

**Some pages are evidence.** The reduction of the paper read a value from eighteen of these pages, from [the station](integration/STATION.md), from [the references](research/REFERENCES.md) and from [the native baseline](dev/NATIVE_BASELINE.md), and holds each by its SHA-256 in `experiments/infocom_ws/manuscript/binding.json`. They are marked *held* on this page and are not edited: a change of one byte reopens the reduction, and `make accept-i17` says so. A correction to one of them is made with a new reduction, on the host that holds the dataset.

### Stimulus and replay

| Page | Contract |
|---|---|
| [Replay contract](interfaces/REPLAY.md) | The portable host fixture, its tensor conventions and its verification |
| [Grant record](interfaces/GRANT.md) | The uplink grant record, carrier coordinates, the sensing source and the two transmit references |
| [Cell profile](interfaces/CELL_PROFILE.md) (*held*) | The record `cell-profile/v1` for the 20 MHz and the 100 MHz cell, and how a grant, a set and a plan name their cell |
| [Channel episodes](interfaces/EPISODE.md) | The grant schedule of an episode and the matched target-absent and target-present pair, with its analytic check |
| [Research sets](interfaces/RESEARCH_SETS.md) (*held*) | The six sets of paired episodes, their groups, the split before a window is cut, the windows and the join of the stages |
| [Offline RT exporter](interfaces/RT_EXPORT.md) | A small diagnostic pair, kept as a regression of the axis order |
| [Channel application](interfaces/GRID_APPLY.md) | The native step that fills the receiver grid, `Y = g (sum(H X) + W)`, and its replay plan |
| [Receiver replay](interfaces/REPLAY_PUSCH.md) | The native step that hands each grid to the host and to the CUDA PUSCH processor, the outcomes of a decode and the `radio/v1` record |

### Observation

| Page | Contract |
|---|---|
| [Pilot least squares](interfaces/PILOT_LS.md) | The stage O2: the estimate on the pilots of the grant, its layout and validity bits, and the tapped replay |
| [The receiver's own estimate](interfaces/NATIVE_ESTIMATE.md) | The stage O3: the receiver patch, the capture, the matched estimator and the parity tolerances |
| [Observation contract](interfaces/OBSERVATION.md) | The observation record, the shared-memory ring between the receiver and the sensor, and the view that the native core consumes |
| [Observations on the ring](interfaces/SNAPSHOT_RING.md) (*held*) | What the ring and the timed path are built from, and the files and the account of a run |

### Sensing chains and the native core

| Page | Contract |
|---|---|
| [Radar cube and features](interfaces/PILOT_FEATURES.md) | The cube and its axes, the causal stream, the delay-Doppler view and the feature vector |
| [Presence head](interfaces/PRESENCE_HEAD.md) | The linear head, its artifact of two files, what its fit and its threshold may read, and the decision record |
| [cuSense front end and location model](interfaces/CUSENSE_FRONTEND.md) (*held*) | The three stages of the cuSense-like chain, the model and its losses, the artifact of four files and the evaluator side |
| [Native sensing core](interfaces/SENSE_CORE.md) (*held*) | The C API and the plan of `native/sense_core/`, its units and their tolerances, the sensor process `sense_host` and the latency definitions |
| [The receiver's context](interfaces/CAUSAL_ENCODERS.md) (*held*) | The allocation patterns, the history of a window, the conditioning input, the causal model `gru` and the rows of its family |

### Two clients on one GPU, and the demonstration

| Page | Contract |
|---|---|
| [Paced clients under MPS](interfaces/MPS_PACING.md) | The paced plan and its release rule, the launcher of the receiver and the sensor as two clients, and the contention controls |
| [The scorecard](interfaces/DEMO_SCORECARD.md) (*held*) | What an opportunity is on each side, the service levels, the map between the two clocks, the parts of a latency and the second reduction |
| [The deployment](interfaces/CUSENSE-LIKE_DEMO.md) (*held*) | The ordered scenarios, the two operations of one runner, a visit, the files of a deployment, its report and its replay |
| [KPI stream and live page](interfaces/KPI.md) | The KPI record and catalog, the page rules and the commands of the demonstration |
| [The KPI stream of a deployment](interfaces/KPI_STREAM.md) (*held*) | The record `kpi/v1`, the aggregator and what protects the measurement from it, replay and verification without hardware |
| [The live page](interfaces/LIVE_GUI.md) | The one static page, the frame of every record, the server, how the page is shown from a second machine, and what keeps it out of the measurement |
| [The guard of the demonstration](interfaces/DEMO_GUARD.md) | The record `demo-baseline/v1`, the checks `static`, `built`, `deployed` and `lock`, and the two unit suites |
| [Moved: the deployment](interfaces/ADVISOR_DEMO.md) | A pointer that one frozen test opens by name |

### The scheduled gNB, the hosts and GPU sharing

| Page | Contract |
|---|---|
| [Live allocations of the DU](interfaces/DU_GRANTS.md) | The binary `du_gnb` with its grant binding, the identity and the terminal states of a grant, and its records |
| [The sensor beside the scheduled gNB](interfaces/DU_SENSING.md) (*held*) | The observer pool with the ring on the DU, a credit per open capture, and the arms tap off, capture only and concurrent |
| [The scheduled gNB at both cells](interfaces/SPLIT_PROFILES.md) | The monolithic profile at 20 and 100 MHz, the sharing cells on the gNB, and the census of the sources that its scheduler places |
| [Host state and tuning ledger](interfaces/HOST_TUNING.md) | The record `host-state/v1` with its quiet-host check, and the ledger of what a build acceptance saw of performance |
| [The sharing controls with forced overlap](interfaces/GPU_SHARING.md) (*held*) | The five sharing entries of the sensor's client, the two overlap factors, the overlap as it is measured, and the blocked entry |
| [The short chain of a further host](interfaces/HOST_CHAIN.md) (*held*) | The profile of a host, the list of gates that carries the accepted builds to it, and the scores on two hosts |
| [The GPU instances of the station](interfaces/MIG_BRIDGE.md) (*held*) | The inventory of the station with MIG off and on, the binding of each role to an instance, and the cells of its family |

### The workshop study, family by family

| Page | Contract |
|---|---|
| [The stage matrix](interfaces/DOMAIN_MATRIX.md) (*held*) | The four receiver stages on one pilot support, the matrix of trained stage by tested stage, and [the half step](interfaces/DOMAIN_MATRIX.md#the-half-step) with the windows of acquisition and the template controls |
| [Sensing sources: SRS](interfaces/CHANNEL_SOURCES.md) (*held*) | The source `srs` on the estimator of the pinned receiver at both cells |
| [Sensing sources: the six further sources](interfaces/FURTHER_SOURCES.md) (*held*) | `ssb`, `pdsch_dmrs`, `pdcch_dmrs`, `pucch_dmrs`, `csi_rs` and `prs`, staged from the generators of the pinned source |
| [The released SRS chain as the baseline](interfaces/SRS_BASELINE.md) (*held*) | The pinned Aerial ISAC SDK in an environment of its own, its arms, and the interval sweep |
| [The Framework's receiver on the same grids](interfaces/FRAMEWORK_PUSCH.md) (*held*) | The stimulus, the tap on the receiver of Aerial Framework, the import of its estimates and their comparison on common pilot support |

### Protocol W: freeze, collection, reduction and publication

| Page | Contract |
|---|---|
| [The campaign](interfaces/WS_CAMPAIGN.md) | The two lists of the protocol with their units, the runner, where the data lies, the deciders, the rehearsal and the freeze |
| [The collection](interfaces/WS_COLLECTION.md) | The one command that collects a host, its checkpoint, the sessions by hand, the summary and the accepted run |
| [The manuscript beside the collection](interfaces/WS_MANUSCRIPT.md) | Every number, table, figure and open item of the draft with the record that confirms or corrects it |
| [The reduction](interfaces/WS_REDUCTION.md) | The ledger, the tool that reduces the dataset and launches nothing, the notes for the manuscript and the reduction of record |
| [The manuscript as submitted](interfaces/WS_SUBMISSION.md) | The six pages that were submitted, part by part beside their records: the authors, what changed behind the reduction, each section, table and figure, the two learned stages, and what the paper says it does not establish |
| [The dataset as it is published](interfaces/WS_DATASET.md) | What the hosts hold, what was published and where, how an archive is verified, and how Kaggle serves it |
| [The review addendum](interfaces/WS_ADDENDUM.md) | The two learned stages behind version 1: the frozen record, the expectations and their verdicts, the rows and the comparisons |

## Records and plans

| Page | Holds |
|---|---|
| [Acceptance record](history/ACCEPTANCE.md) | One entry for every accepted sprint and step, with its run and what it measured, the verified configuration, what the gates reject and the open items |
| [Development plan](dev/DEVELOPMENT.md) | The index of the plan documents: [every ticket](dev/DEVELOPMENT.md#every-ticket), its stage and the steps that build it |
| [Demonstration plan](dev/DEVELOPMENT_DEMO.md) | Sprints 0 to 4.5: component contracts, tests, gates and the rules that every ticket follows |
| [Workshop paper plan](dev/DEVELOPMENT_INFOCOM_WS.md) | The scope of the paper, its claims and cells, [the steps I-01 to I-17](dev/DEVELOPMENT_INFOCOM_WS.md#implementation-index) and the rules of the study |
| [Review addendum plan](dev/DEVELOPMENT_PEER_REVIEW.md) | The steps I-18 to I-21 and the rules that keep version 1 as it is |
| [Digital twin plan](dev/DEVELOPMENT_DIGITAL_TWIN.md) | The longer study that follows the workshop paper: every algorithm, compute and RAN ablation built first in the room of the paper, then read in [several scene geometries](dev/DEVELOPMENT_DIGITAL_TWIN.md#the-scenes) on both reference hosts, with [what the paper hands to it](dev/DEVELOPMENT_DIGITAL_TWIN.md#handed-over) and [where its work resumes](dev/DEVELOPMENT_DIGITAL_TWIN.md#where-to-resume) |
| [Over-the-air plan](dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md) | The same sensing core on Aerial's L1, on the bench and over the air |
| [Which tests run where](dev/TESTING.md) | The two unit suites and the gates, [in short](dev/TESTING.md#the-split-in-short) and in detail |
| [Call for papers](dev/INFOCOM_2027_ISAC2_Call_for_Papers.md) and [novelty assessment](dev/NOVELTY_ASSESSMENT_INFOCOM_ISAC_SQUARED_WS.md) | The venue of the first paper and the position of the work beside related work |

## Conventions

| Word | Means |
|---|---|
| `S<n>.<m>` | A sprint of the plan, as `S3.6`. A sprint has one card in a plan document and one gate, `make accept-s3.6` |
| `I-<nn>` | A step of the workshop study or of its review addendum, as `I-06`. Its gate is `make accept-i06` and its quick check `make check-i06` |
| `DT-<nn>`, `OTA-<nn>` | A step of the digital twin plan and of the over-the-air plan |
| Gate | One command that runs a component on the hardware, grades it and prints one verdict. It writes its evidence to a new directory under `results/runs/` |
| Run | That directory. Its name holds the sprint or step, the host and the time, as `i17-spark-ecf8-20261214T182409Z`, and it stays on the host that measured it |
| Build acceptance | A gate that proves a component works and records its figures without grading a claim of the paper. A graded number comes from the collection of the frozen protocol |
| The pin | The exact revision of an upstream source that `ext/lock.json` names. Nothing is built against another one |
| O0, O1, O2, O3 | The observation stages: the stored channel as offline truth, the received grid at ingress, pilot least squares, and the executed estimate of the receiver |
| F1 to F14 | The families of cells of protocol W. A family varies one axis and holds the rest |
| `demo_20mhz`, `ota_100mhz` | The two cell profiles: 51 and 273 resource blocks at 30 kHz |
| `training`, `validation`, `held_out`, `reserve` | The groups of a research set. A threshold is frozen on `validation`, a number of the paper is read on `held_out`, and nothing has read `reserve` |
| `spark-ecf8`, `ai-ran-foundry` | The two reference hosts as run names and records write them: the DGX Spark and the GB300 station |
| Staged harness, scheduled gNB | The two ways a grid reaches the receiver: replayed at the upper PHY on a fixed schedule, or bound to the grants of the scheduler of the DU |
| A name with a version, as `obs/v1` | The schema of a record. A page of the interface reference states its fields |
