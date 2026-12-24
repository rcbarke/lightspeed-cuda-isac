# Reproducing the study

How to check, read, reduce and collect again what the workshop paper reports. The study is protocol W version 1, frozen under the seal `bbea9c4d8c3cad00` and the tag `ws-protocol-1`, with a review addendum behind it. Its code, its configurations and the records of its reduction are in this repository. Its records, its timed sessions, its frozen models and its stored channels are published, and [the top-level README](../README.md#dataset-and-frozen-models) holds their addresses.

This page is written for a reader outside the laboratory. It says for each level what it needs, which commands run it, and what was and was not exercised. The engineering record behind every command is in [the interface reference](README.md#interface-reference) and in [the acceptance record](history/ACCEPTANCE.md).

## Contents

1. [What can be reproduced](#1-what-can-be-reproduced)
2. [Set up a host](#2-set-up-a-host)
3. [Get the data](#3-get-the-data)
4. [Read the records in the tree](#4-read-the-records-in-the-tree)
5. [Reduce the published records](#5-reduce-the-published-records)
6. [Use the research sets](#6-use-the-research-sets)
7. [Collect the protocol again](#7-collect-the-protocol-again)
8. [Rebuild a step](#8-rebuild-a-step)
9. [The review addendum](#9-the-review-addendum)
10. [The demonstration](#10-the-demonstration)
11. [Determinism and statistical reporting](#11-determinism-and-statistical-reporting)
12. [Where things live after a run](#12-where-things-live-after-a-run)
13. [Troubleshooting](#13-troubleshooting)

## 1. What can be reproduced

| Level | What it gives | Needs | Time |
|---|---|---|---|
| A. Portable checks | The unit suites, the pins and the replay fixture pass on your host | Linux, Python 3.11 or newer. No GPU, no download | Minutes |
| B. The records in the tree | Every number of the paper beside the record it was read from, the comparisons with their decisions, and the hash of every file that the reduction opened | The checkout | Minutes |
| C. The reduction | The five tables, Figure 2 and the notes, formed again from the published records by a tool that launches nothing. Table V of the notes holds all 46 sharing settings, of which the paper as submitted prints ten | The first published dataset, 131 GB. No GPU | See [section 5](#5-reduce-the-published-records) |
| D. Your own receiver or detector | Stages, detectors or models of your own on the same scenes, graded on the same groups | The research sets, 292 GB for all six | Yours |
| E. The collection | Every record of the protocol measured again on hardware | A DGX Spark for the dataset list and its timed list, a GB300 station for the rows of the station | A night on the Spark and about an hour on the station |
| F. One step alone | The job and the gate of one step, from its inputs | A DGX Spark, and for some steps the station | Minutes to hours, by step |

Levels A and B need no GPU and run on any host. Levels C, E and F were run on the two reference hosts, where the collection lies. **The path from a download of the published archives back into a checkout was not exercised end to end**: section 3 states the layout that makes it possible, and section 5 says what a reduction from the published records can and cannot bind.

## 2. Set up a host

### 2.1 The reference hosts

Every measured number of the paper comes from one of two hosts. A run names its host, and two hosts are never pooled.

| | DGX Spark, `spark-ecf8` | GB300 station, `ai-ran-foundry` |
|---|---|---|
| GPU | NVIDIA GB10, compute capability 12.1, not MIG capable | NVIDIA GB300, compute capability 10.3, 256,703 MiB, MIG capable |
| CPUs | 20, aarch64 | 72, aarch64 |
| System | Ubuntu 24.04.5 LTS | Ubuntu 24.04.4 LTS |
| Driver and CUDA toolkit | 580.178.04 and 13.5 | 595.58.03 and 13.2 |
| Native toolchain | GCC 13.3.0, CMake 3.28 | GCC 13.3.0, CMake 3.28 |
| Python | 3.12.3 in the `isac` environment of the checkout | The same |
| TensorRT of the sensing core | 11.5.0.63 | 11.5.0.63, as the wheel in `isac` |
| What ran there | Everything: the demonstration, every step, the dataset list, the timed list, both receivers | The short chain of the accepted builds, the execution rows with MIG off and on, and the fits of the trained channel filter |

[The verified configuration](history/ACCEPTANCE.md#verified-configuration) lists the whole software set of the Spark, and `environments/full-constraints.txt` pins the third-party packages. [The station](integration/STATION.md) says what that host needed before a build and what does not run there: the pinned Aerial Framework builds on it and builds no TensorRT engine on its GPU, so every row of the second receiver is a row of the Spark.

### 2.2 A core host

Any Linux host with Python 3.11 or newer, `venv`, Git, GNU Make and Bash. Clone the repository as [the top-level README](../README.md#quickstart) shows, without `--recursive`, then:

```bash
make env                                              # the isac virtual environment, in the checkout
source isac/bin/activate
python scripts/verify_environment.py --profile core
python -m pip install 'numpy>=2.2.6'                  # optional: without it the array tests are skipped
make check                                            # the source pins, the twin suite and the replay fixture
git lfs pull                                          # the index of the dataset, in place of its pointer
```

`make test` runs the twin suite alone, the tests of the study. `make test-demo` runs the demonstration suite, which takes longer and needs no GPU either. [Which tests run where](dev/TESTING.md#the-split-in-short)

### 2.3 A simulation host

Adds the pinned sources, PyTorch, Sionna and Sionna RT, about 6 GB. The constraints file needs Python 3.12 or newer. This is what the trace of a research set needs, on the CPU.

```bash
make hydrate                                          # the pinned sources under ext/, each verified against the lock
export PIP_CONSTRAINT="$PWD/environments/full-constraints.txt"
make env-full
unset PIP_CONSTRAINT
make accept-s0 BACKENDS="cpu cuda"                    # name only cpu on a host without an NVIDIA GPU
```

### 2.4 A native host

Adds the CUDA receiver, its adapter, the scheduled gNB and the native sensing core. On a DGX Spark the shortest way is the build script of the demonstration, which builds what is missing and skips what is there:

```bash
./build-demo.sh                                       # the environment, the sources, the patched receiver, the adapter, the core
./build-demo.sh --check                               # build nothing and list what is there
make du-build                                         # the scheduled gNB, du_gnb, for the steps that run it
```

Each build writes a receipt that binds every file of its tree, and a later command verifies the receipt before it runs. [The runbook](guides/RUNBOOK.md) has the builds one by one with the gate of each, [the environment page](dev/ENVIRONMENT.md) the packages of the operating system, and [the native baseline](dev/NATIVE_BASELINE.md) the build of the pinned receiver with its published comparison. On a host that is no DGX Spark, the accepted builds are carried over and proven by [the short chain of a further host](interfaces/HOST_CHAIN.md): `make host-carry` on the reference host, then `make host-chain` on the further one.

### 2.5 The environments of the released products

Two released products run unmodified, each in an environment of its own that changes nothing of `isac`.

```bash
make baseline-env                                     # isac-sdk: the pinned Aerial ISAC SDK, proven file for file against the pin
make framework-env                                    # the pinned Aerial Framework: its container image and its build, under build/
```

[The released SRS chain](interfaces/SRS_BASELINE.md) and [the Framework's receiver](interfaces/FRAMEWORK_PUSCH.md) say what each command checks and what each needs of the host.

## 3. Get the data

### 3.1 What is published

Four datasets, with their addresses in [the top-level README](../README.md#dataset-and-frozen-models) and their contents on [the dataset page](interfaces/WS_DATASET.md#what-was-published).

| Dataset | For level | Holds |
|---|---|---|
| The records of protocol W version 1 | C | Thirteen dataset units with a list of hashes each, the timed sessions of both hosts, the frozen models, the protocol, `campaign.jsonl`, `campaign_summary.json` and `dataset_index.jsonl` |
| The research sets of the 20 MHz cell | D, E, F | `ws_pusch_20`, `ws_srs_20`, `ws_sources_20` |
| The research sets of the 100 MHz cell, PUSCH and SRS | D, E, F | `ws_pusch_100`, `ws_srs_100` |
| The research sets of the 100 MHz cell, the further sources | D, E, F | `ws_sources_100` |

### 3.2 How a download is laid out

The archives were packed with the paths of the checkout, and the host of the datasets serves each archive as a directory of its name. Below that directory the paths are those that the tools of this repository read.

| In the download | Is, in a checkout |
|---|---|
| `unit-<unit>/results/infocom_ws/w1/hosts/spark-ecf8/units/<unit>/job/...` | `results/infocom_ws/w1/hosts/spark-ecf8/units/<unit>/job/...`, the path that a line of the index names |
| `timed-spark-ecf8/results/...`, `timed-ai-ran-foundry/results/...`, `srs-launches-set-aside/results/...`, `protocol/results/...` | The same paths below `results/infocom_ws/w1/` |
| `models/results/runs/<kept job>/...` | `results/runs/<kept job>/...` |
| `campaign.jsonl` and `dataset_index.jsonl`, at the top | `results/infocom_ws/w1/campaign.jsonl` and `results/infocom_ws/w1/dataset_index.jsonl` |
| `<set>/data/episodes/<set>/manifest.json` and `.../episodes/<episode>/` | `data/episodes/<set>/...` |

`results/runs/`, `results/infocom_ws/` and `data/episodes/` are ignored by Git, so a restored download leaves the tree clean. To restore, merge the `results/` directory of each downloaded directory into one `results/` and the `data/` directories into one `data/`, in the checkout or anywhere else:

```bash
D=/path/to/the/download                               # the directories as they were downloaded
T=/path/to/the/restored/tree                          # the checkout, or a directory outside it
mkdir -p "$T/results/infocom_ws/w1" "$T/data"
for d in "$D"/unit-* "$D"/timed-* "$D"/srs-launches-set-aside "$D"/protocol "$D"/models; do
  cp -a "$d/results/." "$T/results/"
done
cp "$D/campaign.jsonl" "$D/dataset_index.jsonl" "$T/results/infocom_ws/w1/"
for d in "$D"/ws_*; do cp -a "$d/data/." "$T/data/"; done    # the research sets, where they were downloaded
```

The layout of the first dataset was read on its page. That of the three datasets of research sets is taken to be the same and was not read there: [how the archives are served](interfaces/WS_DATASET.md#how-kaggle-serves-the-archives).

### 3.3 Verify what was downloaded

Every unit has a list of hashes beside it, the models have one, and every research set carries the hash and the size of each of its arrays in its own manifest.

```bash
cd "$D/unit-controls-20" && sha256sum --quiet -c ../unit-controls-20.sha256 && echo verified
cd "$D/models" && sha256sum --quiet -c ../models.sha256 && echo verified
sha256sum "$T/results/infocom_ws/w1/dataset_index.jsonl"     # 3964057cf779184d93148c926b6f6d7d69a20d523870c4568fe26047a8e50ac4
```

The last hash is that of `experiments/infocom_ws/dataset_index.jsonl` of the tree, after `git lfs pull`. A research set that lies below `data/episodes/` of the checkout is verified by `python scripts/research_sets.py verify --set <set>`, which computes every hash of the set again.

## 4. Read the records in the tree

Nothing is downloaded for this. `experiments/infocom_ws/` holds the frozen protocol and the reduction of record, and [its page](../experiments/infocom_ws/README.md) says what each file is.

```bash
make ws-plan                                          # the ledger, the readers and the comparisons of the frozen protocol
make ws-status                                        # every record of the reduction by its hash
PYTHONPATH=src python -m ocudu_cuda_isac.evaluation.workshop validate experiments/infocom_ws
PYTHONPATH=src python -m ocudu_cuda_isac.evaluation.campaign check
```

| To find | Open |
|---|---|
| What the paper states, entry by entry | `manuscript/ledger.json`: 81 entries, each with an identifier, what the draft stated, the records it is read from and its reader. `T1` is Table I, `X9` an entry of the section on timeliness, which is Section VI of the draft that the ledger read and Section VII of the paper as submitted: [the page of the submission](interfaces/WS_SUBMISSION.md) gives each section, table and figure of the submitted pages with its entries |
| The value that the records give | `manuscript/metrics.json`, under `numbers`, by key |
| Whether the draft was confirmed or corrected, and why | `manuscript/verdicts.json` |
| A comparison of two rows and its decision | `manuscript/findings.json`: the paired difference, its interval for every seed, and whether it is claimed |
| The files behind one entry | `manuscript/bound.json`, by entry, and `manuscript/binding.json`, every file that the reduction opened by its SHA-256 |
| Which claim a number serves, and which cells | `claims.json`: one entry for every number, table and figure |
| That the reduction gives the same bytes twice | `manuscript/rebuild.json`, written by `make ws-evidence` in a clean checkout |
| What the paper does not claim | `claims.json`, under `not_claimed` |

One number, as an example: the detections of the CNN that was trained on the executed estimate (O3) and tested on pilot least squares (O2) at the 20 MHz cell, the cell of Table I that the paper prints as 177.

```bash
python3 - <<'EOF'
import json
numbers = json.load(open("experiments/infocom_ws/manuscript/metrics.json"))["numbers"]
print(numbers["T1.20.o3.o2"]["detected"])             # the median of three seeds, with each seed
EOF
```

## 5. Reduce the published records

The reduction is `scripts/ws_reduce.py`. It launches no receiver, no sensor and no GPU client. It reads the dataset by its index and the timed sessions by the record of the campaign, forms every number of the ledger, the comparisons of the frozen protocol, the five tables and Figure 2 by their recipes in `figures/infocom_ws/recipes.py`, and the notes that the manuscript was written from. It needs the standard library, and matplotlib for the vector file of the figure, which the `isac` environment holds on a simulation host.

**On a host that holds the collection**, which is how the reduction of record was formed, [the order of the page of the reduction](interfaces/WS_REDUCTION.md#the-order-on-the-spark) applies as it is: `make ws-reduce`, then `make ws-evidence`, then `make accept-i17`.

**From a restored download**, read first and write outside the tree. The three roots of the tool take the directories of [section 3.2](#32-how-a-download-is-laid-out) where they do not lie in the checkout, and `--into` writes every output below a directory of your own, so that no record of the tree changes:

```bash
R="--results $T/results/infocom_ws --runs $T/results/runs --data $T/data/episodes"
make ws-probe REDUCE="$R"                             # every reader on the records: shapes, files and reasons, no count
isac/bin/python scripts/ws_reduce.py all --write --into /path/to/your/reduction $R
```

What to expect of it:

- **A reader that does not find its record says so and the rest is still reduced.** The probe prints `probe: block <name>: not read: <file> is not there`, the entry that the block serves ends without a verdict and with that reason, and one run names everything that a host does not hold. [When a reader does not find its record](interfaces/WS_REDUCTION.md#when-a-reader-does-not-find-its-record)
- **Some entries cannot be bound from the publication.** The reduction of record opened 1,021 files, and `experiments/infocom_ws/manuscript/binding.json` names each. Of those outside the tree, 969 lie below `results/infocom_ws/w1`, four are manifests of research sets and four are the job records of kept jobs: all of these are published. Seven are the summaries of gate runs that are not: five accepted runs of the demonstration, which the validation tables of the environment are read from, and the gates of the steps I-03 and I-10. An entry that rests on one of them ends without a verdict and with that reason, and the tool ends with the status 3 where the claim map stays a draft for it.
- **The number of resamples is that of the protocol**, 10,000 over episodes. `--count N` lowers it for a first pass and is accepted only with `--into`.
- **Compare with the tree.** `metrics.json`, `findings.json` and `verdicts.json` below your directory are the records that `experiments/infocom_ws/manuscript/` holds. They hold no time, no host and no commit, so two reductions of the same records are the same bytes.

This second path was written from the options of the tool and the layout of the archives. It was not run on a copy that was downloaded from the host of the datasets, so the first report of such a run is worth an issue, with `summary.txt` of the probe.

## 6. Use the research sets

The six sets are what a second laboratory needs to run a receiver, a stage or a detector of its own on the same scenes: one transmitter and a four-element receive array at 3.5 GHz in one room, twenty trajectories of one walking target, three clutter states and three noise levels, as matched target-present and target-absent pairs that share their noise, on the PUSCH schedule, on the SRS occasion and on the slots of six further reference signals, at the 20 MHz and the 100 MHz cell.

| To know | Read |
|---|---|
| What a set holds and how its groups are split | [Research sets](interfaces/RESEARCH_SETS.md) |
| The record of one pair, its arrays and their axes | [Channel episodes](interfaces/EPISODE.md) |
| The two cells | [Cell profile](interfaces/CELL_PROFILE.md) and `configs/cells/` |
| How a stored channel becomes the grid that a receiver decodes | [Channel application](interfaces/GRID_APPLY.md), `Y = g (sum(H X) + W)` |
| The reader of a set in Python | `src/ocudu_cuda_isac/episodes/research_set.py`: `load_set`, `rows_of`, `verify_set` |

**Keep the groups apart.** A set is split by trajectory, before a window is cut, into `training`, `validation`, `held_out` and `reserve`. Fit on `training`, freeze every threshold on `validation`, and read a result once on `held_out`. Version 1 of the protocol read `held_out` and never `reserve`. A study that changes a threshold, a split or a rule is a new version, and `reserve` is the group to grade it on. The whole of every set was published, `reserve` included, so a later study states what it was graded on.

**To trace the sets again** rather than download them, on a simulation host and on the CPU: `python scripts/research_sets.py budget` says what the six sets cost, and `python scripts/research_sets.py trace --jobs 3` traces them, about four hours on the reference host. The trace starts only under a recorded approval of the budget of its plan, which `python scripts/research_sets.py approve` writes. Its solvers and its seed are fixed, and [the page of the sets](interfaces/RESEARCH_SETS.md#accepted-run) holds the hash of every set as it was traced, which a set that is traced again is compared with.

## 7. Collect the protocol again

The collection replays every entry of every set but those of `reserve` through every stage, source and receiver that the study built, and then runs the timed sessions. It is one command for a host, left to run in a terminal multiplexer:

```bash
make collect-plan                                     # what the call would do on this host. It changes nothing
make collect                                          # every session of this host, with a checkpoint
make collect-status                                   # from a second login: where the call stands
```

Before it starts its first unit the call asks for everything that could stop a session: a committed tree, the frozen records against the freeze, every input of every unit of the host, the preflight of each list, and the quiet host. A call that cannot run ends there, with the status 2, and has started nothing: on a new host `make collect-plan` is therefore the list of what is still to be built. [The collection](interfaces/WS_COLLECTION.md#one-command-for-a-host) holds the checkpoint, what heals by itself, the modes of the quiet host and the two states of the station.

What a collection needs on its host:

- **The builds of section 2.4 and the environments of section 2.5.**
- **The research sets** below `data/episodes/`, downloaded or traced.
- **The frozen models.** A unit of the dataset fits nothing: it decides with the models of the kept jobs, which the protocol holds by hash and which the first dataset publishes below `models/`. The TensorRT engines are not published, since an engine is built for one device.
- **A quiet host for the timed list**: the governor `performance`, no desktop session and no other compute client. `make quiet` and `make unquiet` prepare a host and put it back, and a session on a host that could not be made quiet says so in its record.

**A frozen protocol is collected once.** The record of the runner holds one line for each attempt, and an executed attempt is not run again: a second collection starts in a clone of its own, whose `results/` is empty, and writes an index and a summary of its own. The lists of the protocol name two hosts, `spark` and `station`, and a host takes its place from its profile, `configs/hosts/<host name>.json`. A collection on a third host was not exercised: such a host gets a profile of its own and is proven by [its short chain](interfaces/HOST_CHAIN.md) first, and its rows are rows of that host.

## 8. Rebuild a step

Every step of the study has a quick check, `make check-i<NN>`, which runs its gate at the smallest size and accepts nothing, and one gate, `make accept-i<NN>`, which runs on a committed tree. A step with a long job runs it between the two, by its own tool. The page of a step holds its commands in order, what it needs and what its accepted run measured.

| Step | Builds | Job or launcher | Page |
|---|---|---|---|
| I-01 | The gate of a step, the draft of the protocol, the tables of the accepted environment | `scripts/ws_gate.sh`, `scripts/ws_tables.py` | [The records of the protocol](../experiments/infocom_ws/README.md) |
| I-02 | The second cell, 273 blocks | The accepted drivers at the new cell | [Cell profile](interfaces/CELL_PROFILE.md) |
| I-03 | The six research sets | `scripts/research_sets.py` | [Research sets](interfaces/RESEARCH_SETS.md) |
| I-04 | The sensor beside the scheduled gNB | `scripts/run_du.py` | [The sensor beside the scheduled gNB](interfaces/DU_SENSING.md) |
| I-05 | The sharing controls with forced overlap | `scripts/run_sharing.py` | [The sharing controls](interfaces/GPU_SHARING.md) |
| I-06, I-06.5 | The stage matrix, then the windows of acquisition and the template controls | `scripts/stage_matrix.py`, `scripts/stage_controls.py` | [The stage matrix](interfaces/DOMAIN_MATRIX.md) |
| I-07 | SRS as a source | `scripts/source_stage.py` | [Sensing sources: SRS](interfaces/CHANNEL_SOURCES.md) |
| I-08, I-08.5 | The released SRS chain as the baseline, and its interval sweep | `scripts/run_srs_baseline.py`, `scripts/run_srs_sweep.py` | [The released SRS chain](interfaces/SRS_BASELINE.md) |
| I-09 | The six further sources | `scripts/further_stage.py` | [The six further sources](interfaces/FURTHER_SOURCES.md) |
| I-10 | The second receiver on the same grids | `scripts/framework_replay.py` | [The Framework's receiver](interfaces/FRAMEWORK_PUSCH.md) |
| I-11 | The scheduled gNB at both cells | The driver `tests/integration/split_profiles.py` | [The scheduled gNB at both cells](interfaces/SPLIT_PROFILES.md) |
| I-12 | The accepted builds on the station | `scripts/host_chain.py` | [The short chain of a further host](interfaces/HOST_CHAIN.md) |
| I-13 | The GPU instances of the station | `scripts/run_m3.py` | [The GPU instances](interfaces/MIG_BRIDGE.md) |
| I-14 | The allocation patterns and the receiver's context | `scripts/context_matrix.py` | [The receiver's context](interfaces/CAUSAL_ENCODERS.md) |
| I-15 | The lists, the rehearsal and the freeze | `scripts/run_workshop.py` | [The campaign](interfaces/WS_CAMPAIGN.md) |
| I-16 | The collection | `scripts/ws_collect.py` | [The collection](interfaces/WS_COLLECTION.md) |
| I-17 | The reduction, the tables, Figure 2 and the claim map | `scripts/ws_reduce.py` | [The reduction](interfaces/WS_REDUCTION.md) |

A job directory is named by the hash of its plan, `results/runs/<step>-<job>-<hash>`, and a job that is complete is not launched again. A fit on the GPU is not fixed by its seed, so a rebuilt model is another model than the frozen one: the protocol holds the frozen models by hash, and a rebuilt step is compared with the accepted one by its rows, not by its bytes.

## 9. The review addendum

Two learned stages were added behind version 1 after the review of the draft, each as its release ships it: the trained channel filter of Aerial Framework, fitted by the trainer of the release on generated channels and on the channels of the room, and the learned clutter suppressor of the Aerial ISAC SDK with its released weights, on an SRS set that was traced at the cell that its checkpoint states. Version 1 is unchanged by them: no file that it holds by hash was edited, and every row of the addendum carries the label `addendum`.

| Step | Builds | Tool | Page |
|---|---|---|---|
| I-18 | The trained channel filter, four fits | `scripts/trained_filter.py` | [Its page](../experiments/infocom_ws/addendum/filter/README.md) |
| I-19 | The learned suppressor of the released SRS chain | `scripts/run_srs_suppressor.py` | [Its page](../experiments/infocom_ws/addendum/suppressor/README.md) |
| I-20 | The addendum frozen, read once on its held-out entries, and reduced | `scripts/ws_addendum.py`, `scripts/ws_addendum_reduce.py` | [The review addendum](interfaces/WS_ADDENDUM.md) |
| I-21 | Two controls of the learned suppressor | `scripts/ws_controls.py` | [Its page](../experiments/infocom_ws/controls/README.md) |

The reduction of the addendum is in `experiments/infocom_ws/addendum/reduction/`, and that of the controls in `experiments/infocom_ws/controls/reduction/`. `python scripts/ws_addendum_reduce.py check` holds both indexes of its records against the files of a host that holds them.

## 10. The demonstration

The demonstration is no part of the study and grades nothing of the paper. It is the first integrated system, a cuSense-like pipeline on the receiver's own estimate beside the CUDA receiver on one DGX Spark, and the validation tables of the environment are read from its accepted runs. [The top-level README](../README.md#run-the-demonstration) starts it in three commands, [the walkthrough](demo/CUSENSE-LIKE_DEMO.md) says what it shows, and [the runbook](guides/RUNBOOK.md) runs each of its components by hand.

A finished deployment is reproduced without hardware from its files: `python scripts/show_demo.py DIR --verify counts` counts every visit again from its raw files with the standard library alone, and `make gui-replay RUN=DIR` plays its recorded stream on the page.

## 11. Determinism and statistical reporting

- **Frozen before read.** Models, validation thresholds and the comparisons of the protocol were frozen under one seal before a held-out entry was read. The seal is the hash of everything that the protocol holds, and `python -m ocudu_cuda_isac.evaluation.workshop validate` refuses a protocol whose seal does not hold.
- **Operating points.** The threshold of an arm is frozen on its validation negatives, after its whole chain, at a target of 0.01 alerts per eligible target-absent opportunity, or at the finest target that leaves five expected alerts where an arm has fewer than 500 negatives. A row states its target and its denominators.
- **Intervals.** A paired difference is resampled over episodes, 10,000 times from the seed 20261209, and reported with its 95 percent interval. A difference is claimed where that interval excludes zero for every seed in one direction and the effect exceeds the spread of a repeated fit. Where it does not, the row shows none.
- **Seeds and repeated fits.** A fitted chain is reported over three seeds as a range, which is no confidence interval. Two fits on one seed and the same bytes differ, and that spread is recorded for each cell.
- **Timing.** A timed cell runs three repetitions, and a reported quantile is the median of the three and never a quantile of their pooled samples. A latency is stated from a run of the native core, from the first contributing sample where it includes acquisition, and its parts are intervals whose quantiles do not add.
- **Counts are reduced twice.** Every integer count of a figure is formed a second time from the raw files, and `make ws-evidence` forms every record of the reduction again in a clean checkout and compares it byte for byte.
- **What is not deterministic.** A timing, on any host. A fit on the GPU. A decision whose score lies at its threshold when two platforms compute it, which the protocol reads by a stated tie rule. [Evaluation protocol](research/EVALUATION.md)

## 12. Where things live after a run

```
results/
|-- runs/
|   |-- <step>-<host>-<time>/              The evidence of one gate or quick check, with its summary.txt
|   |-- <step>-<job>-<plan hash>/          The kept job of a build step: its models, exports and scores
|   `-- demo-<host>-<time>/                One deployment of the demonstration
`-- infocom_ws/
    |-- quick/, rehearsal/                 What the quick checks and the rehearsal of the campaign left
    |-- w1/                                Protocol W version 1
    |   |-- protocol/                      The archive of the protocol, by hash
    |   |-- campaign.jsonl                 The merged record of the campaign
    |   |-- dataset_index.jsonl            One line for every record file
    |   |-- hosts/<host>/sessions/         The state of the host at the start and at the end of every session
    |   |-- hosts/<host>/units/<unit>/job/         The records of a unit of the dataset
    |   |-- hosts/<host>/units/<unit>/attempts/    The repetitions of a timed unit
    |   |-- collect/<host>/                The log of make collect
    |   `-- manuscript/                    notes.md, numbers.tex, tables/, figure_2.*: what the paper was written from
    `-- a1/                                The review addendum: manuscript/ and dataset/
data/
`-- episodes/<set>/                        manifest.json and episodes/<episode>/
build/                                     The native builds with their receipts, and the released products
isac/, isac-sdk/                           The two virtual environments
```

Git ignores all of it. What a run proves is promoted into the tree as a record under `experiments/`, by the tool of its step, and never by hand.

## 13. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `experiments/infocom_ws/dataset_index.jsonl` has three lines | The file is a pointer of Git LFS | `git lfs install`, then `git lfs pull` |
| Many tests are skipped | NumPy, PyTorch or a compiler is absent | A core host skips them by design. `python -m pip install 'numpy>=2.2.6'` brings the array tests in |
| A command says that the environment or a build names another path | The checkout was renamed or moved after it was built | `make relink`, which links the former path to the checkout |
| The configure step of the receiver stops at `Could NOT find PkgConfig`, or that of the sensing core at `Could NOT find Python` | A host image without `pkg-config` or `python3-dev` | Install both from the package manager. [What the station needed](integration/STATION.md#what-the-host-needed-before-a-build) |
| TensorRT is not found by the build of the sensing core | No system package of TensorRT | `make core-env-tensorrt`, then `make core-probe`, which builds and runs a one-layer engine on the GPU |
| The second receiver builds no engine | The TensorRT that Aerial Framework pins does not support the GPU of the station | Run its rows on a DGX Spark. [The station](integration/STATION.md) |
| `./build-demo.sh` ends with the status 3 | Everything is built and a recorded input of the deployment is missing | It names the input and how it is made. On a host that is no DGX Spark: `make host-chain` |
| A gate or `make collect` ends at once and names an uncommitted or untracked file | A gate runs on a committed tree, and a session starts beside no untracked file | Commit, or keep a download and a patch outside the checkout or below a directory that Git ignores |
| `make ws-reduce` ends with the status 3 | The claim map stays a draft: an entry found no run of record | Expected on a host that does not hold the runs of the demonstration. The line that it prints names the entries |
| A reader of the reduction prints `not read: <file> is not there` | The record is not on this host | [Section 5](#5-reduce-the-published-records) says which records the publication holds |
| `make collect` ends with the status 2 | An input of a unit, a frozen record or the preflight | Nothing was started. Run `make collect-plan` and build what it names |
| `make demo-guard` says that the demonstration suite is owed | A file that a deployment runs changed since the suite last passed on this host | `make test-demo` |
| The SSH tunnel of the page prints `connect failed: Connection refused` | No page server listens yet, or the deployment has ended | It is no error. Open the page when the runner has printed its address |

Where a gate fails, start with `summary.txt` of its run directory: it holds every `PASS`, `NOTE` and `FAIL` line with the file that each read. [How a failed run is read](dev/TESTING.md#when-a-run-fails)
