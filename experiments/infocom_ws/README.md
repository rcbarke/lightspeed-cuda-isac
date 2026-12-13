# Protocol W: the records of the workshop paper

This directory holds the study of the workshop paper as records, in the draft that implementation index I-01 wrote. The plan is [DEVELOPMENT_INFOCOM_WS.md](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md): its [claims and families](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#what-the-paper-claims-and-which-cells-support-it), its [rules](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) and its [records](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#records-this-document-adds). Nothing here is frozen: I-15 freezes the protocol once, and a changed threshold, split or rule after that is a new version.

| File | Record | Holds |
|---|---|---|
| `protocol.json` | `ws-protocol/v1` | The families F1 to F11, since I-06.5 F13 and F14, and since I-14 F12 with the axis `conditioning`, with the claim each supports and the key each varies, the sets, the cell profiles, the runner and the reduction with a slot for the hash of each, the decision rule, the seed and the count of the resampling, the cut order, and a seal that is null until the freeze. Since the acceptance of I-06 it holds the 30 artifacts of the cuSense-like chain of that step with their thresholds and the two engines built on the Spark, by hash. The eight linear heads of the delay-Doppler branch as that step built them are not entered: [they are at chance for an established cause](../../docs/interfaces/DOMAIN_MATRIX.md#why-the-delay-doppler-rows-are-at-chance), and the half step I-06.5 enters the heads and the templates that replace them, with its study record `matrix/controls.json` beside `matrix/matrix.json`. **Since the build of I-06.5 (2026-12-11)** the draft holds F13, which varies `window_periods`, and F14, which varies `detector`, each with its `common_target` of 5 alerts of 144, and a slot for each of the 30 heads of that step, one per window and fitted stage at each cell, and for each of its 6 template sets. **Since the acceptance of I-06.5 (2026-12-11)** the 36 slots are filled from the registry of its accepted run, `i06-spark-ecf8-20261211T045703Z`: each head with its hash, the hash of its budget and its frozen threshold with the alerts it allows, and each template set with its hash. |
| `cells.jsonl` | `ws-cell/v1`, one per line | The planned cells: family and claim, one entry per axis as an `isac-run/v1` object, the cell profile, the set and the group, the arms, the repetitions and the duration, the cell it is paired with, its path over the air, and its status `planned` or `blocked` with a reason. |
| `levels.json` | `ws-levels/v1` | The radio allowance, the deadlines `d_slot` and `d_period` and the false-alarm target, each with its basis, under the status `declared`. They follow from the numerology that the record states, and the validator computes them again. |
| `claims.json` | `ws-claims/v1` | The claims C1 to C3 and E with their families, and one entry for every number, table and figure: its claim, its cells, its runs and the hash of its inputs. An entry is `declared` until its tool has bound it. |
| `tables.json` | `ws-tables-config/v1` | The run of record of each accepted sprint that a table of the environment reads, and the files it reads there. |
| `gates/i<NN>.json` | `ws-gate/v1` | What the lean gate runs for one step: its unit modules, its build, its driver, and whether it asks the guard to check the builds and to deploy. |
| `sharing/sharing.json` | `ws-sharing/v1` | The five entries of the axis `gpu_sharing` with the setting each puts on the sensor's client, and the overlap factors `window_phase` and `sensor_load` of family F7, written by implementation index I-05. [Its page](sharing/README.md) |
| `station/station.json` | `ws-station/v1` | The declared study of implementation index I-13: the two states of the station, MIG off and MIG on, with the entries of `gpu_sharing` that each launches and the launch mode of each, the declared layout of the two GPU instances, the receivers with the boundary of their service time, what a session and a quick session launch, the blocked cells of the Framework's pipeline and the rules of family F11. A session keeps its hash, so it is not edited behind one. [Its page](station/README.md) |
| `matrix/matrix.json` | `ws-stage-matrix/v1` | The declared study of implementation index I-06: both cells on their PUSCH sets, the two chains, the three seeds and the seed of record, one budget per chain, the operating point of rule 2, the tolerance of the control, the export, the replay, the quick check, and the readings of the card, which the owner confirmed on 2026-12-10 and of which the fourth, the window of the delay-Doppler branch, was withdrawn on 2026-12-11. The file is an input of the plan hash that names the accepted job, `results/runs/i06-matrix-dc4bc8fc82e64f67`, and is not edited: another study is another file. [Its page](../../docs/interfaces/DOMAIN_MATRIX.md#accepted-run) |
| `matrix/controls.json` | `ws-stage-controls/v1` | The declared study of the half step I-06.5: the accepted job of I-06 by the hash of its plan and `matrix.json` by its SHA-256, the five windows of F13 with their Doppler grids, the window of record, the stages that are fitted and the oracle stage, the target of rule 2 and the common target, the three statistics of F14 with their delay bound and their arms, the position with its shares, the floor of rule 14 with the rows it is a condition of, the fits whose spread is read, and ten readings of the card. It is an input of the plan hash of `scripts/stage_controls.py` and is not edited once that job has run. [Its section](../../docs/interfaces/DOMAIN_MATRIX.md#the-half-step) |
| `matrix/approval.json` | `ws-stage-job-approval/v1` | The recorded approval of the cost of the job of I-06, written by `python scripts/stage_matrix.py approve --cost FILE --by NAME` from `cost.json` of `make check-i06`. It binds the study, its budget and its sets by their configurations, and nothing that a host measured. The tree holds none until a cost is approved: the accepted job ran before the tool asked for one, is complete, and is not launched again. |
| `sources/sources.json` | `ws-sources/v1` | The declared study of implementation index I-07: the source `srs` at both cells on their SRS sets, the backends `cuda` and `host` with `cuda` as the executing processor, the tolerances of the sequence and of the wideband relation, the window of eight and the interval of 32 occasions, the quick job with runs of two sizes, the four entries that are registered beside the default entry of a cell, and the readings of the card. It is an input of the plan hash of the job, `scripts/source_stage.py`, and is not edited once that job has run. `sources/approval.json`, `ws-source-job-approval/v1`, exists only where the cost of that job lies above one hour or 50 GB. [The source page](../../docs/interfaces/CHANNEL_SOURCES.md) |
| `sources/further.json` | `ws-further-sources/v1` | The declared study of implementation index I-09: the six further sources in the order of the card at both cells on their sets, the plane that a downlink source is observed through, the quantization of the received grid, the comb that the chain reads of each source, the window of eight occasions, the chain with its budget, the two targets, the floor of the chain at `pusch_dmrs`, the kept rows of I-06.5 and of I-08 that the table of the family reads, the quick job, and the readings of the card. It is an input of the plan hash of the job, `scripts/further_stage.py`, and is not edited once that job has run. [The six further sources](../../docs/interfaces/FURTHER_SOURCES.md) |
| `framework/framework.json` | `ws-framework/v1` | The declared study of implementation index I-10: the cell and the uplink slot indices, the three channel filters with the default of the pin, the builder levels of the tap and of a timed engine, the declared tolerances of the control, of an engine against its reference and of two platforms, the pinned Aerial Framework with its build area, its image, its targets, its own tests and the recorded patch, the stimuli of the gate with the kept runs they are exported from, the two workloads of the timed runner, and the frozen chain of the comparison. The tolerances were set from the arithmetic before a run, and a change of one is a change of this record |
| `baseline/baseline.json` | `ws-srs-baseline/v1` | The declared study of implementation index I-08: the accepted job of I-07 by the hash of its plan and `sources/sources.json` by its SHA-256, the pinned SDK with its environment and its own tests, the arms `as_shipped` and `at_point` with the settings that `at_point` may change and the search of `cfar.pfa`, two controls that are arms of no pair, the source of the time of arrival of a trace record, the bound of the search region, the windows and the floor of this project's chain, the quick job with runs of two sizes, and ten readings of the card. It is an input of the plan hash of the job, `scripts/run_srs_baseline.py`, and is not edited once that job has run. [The interface page](../../docs/interfaces/SRS_BASELINE.md) |
| `allocation/context.json` | `ws-context-study/v1` | The declared study of implementation index I-14: both cells on their PUSCH sets, the five block ranges of each cell, the eight allocation patterns with the four that are held out, the history of the cuSense-like window, the entry `gru` with its budget, the two entries of the axis `conditioning`, the three seeds of I-06 with the seed of record and the fit whose spread is read, the operating point of rule 2, the floor of rule 14, the reference row with the accepted job of I-06 by the hash of its plan and the row of I-06.5 that is cited, the export, the replay, the quick job with runs of two sizes, and twelve readings of the card. It is an input of the plan hash of the job, `scripts/context_matrix.py`, and is not edited once that job has run. [Its page](../../docs/interfaces/CAUSAL_ENCODERS.md) |
| `allocation/patterns/<name>.json` | `allocation-pattern/v1` | One allocation pattern: its rule, whether it is held out, for each cell the block range or no grant of every opportunity of an episode, its counts and its digest. Eight records, written once from the study by `python scripts/context_matrix.py patterns`, which compares them with `--check`. A changed pattern is another record. |
| `allocation/approval.json` | `ws-context-job-approval/v1` | The recorded approval of the cost of the job of I-14, written by `python scripts/context_matrix.py approve --cost FILE --by NAME` from `cost.json` of `make check-i14`. It binds the study, and nothing that a host measured. The tree holds none until a cost is approved, and the job launches no stage without it. |

**The cell profiles (I-02).** The slots `cell_profiles` of the protocol hold the SHA-256 of `configs/cells/demo_20mhz.json` and `configs/cells/ota_100mhz.json`, the records `cell-profile/v1` that implementation index I-02 wrote. A profile does not change once a set is traced against it, so a change of one is made before I-03 traces and fills its slot again. [Cell profile](../../docs/interfaces/CELL_PROFILE.md)

**The research sets (I-03).** The slots `sets` of the protocol name the six sets that implementation index I-03 traces: `ws_pusch`, `ws_srs` and `ws_sources`, each at `demo_20mhz` and at `ota_100mhz`. Their budget is reviewed before the trace. `sets/approval.json`, a `research-set-approval/v1` record, is the recorded approval of one budget: it binds the hash of the plan, and `scripts/research_sets.py trace` refuses to start without it. The step was accepted on 2026-12-10, run `i03-spark-ecf8-20261210T125139Z`, and each slot now holds the SHA-256 of the manifest of its set on `spark-ecf8` and the hash of `splits.json` of that run, `781ba1fb13b127d8`. [Research sets](../../docs/interfaces/RESEARCH_SETS.md)

## Validate

```sh
PYTHONPATH=src python -m ocudu_cuda_isac.evaluation.workshop validate experiments/infocom_ws
PYTHONPATH=src python -m ocudu_cuda_isac.evaluation.workshop hash experiments/infocom_ws
python tests/unit/test_ws_protocol.py
```

The validator is `src/ocudu_cuda_isac/evaluation/workshop.py`. It resolves every entry against the axes of the [registry](../../docs/architecture/ABLATIONS.md), and its unit gate fails where that page lacks an axis or an entry that the module names. The page may run ahead of the draft: an axis that it lists and the draft does not name is a NOTE line of the gate, and the step that varies it adds it to the module, to the axis list of the protocol and to every cell. It refuses, each with the cell and the rule: an unknown axis or entry, a cell that names no entry on an axis and does not say why, a cell without a path over the air, the stage `o0_reference` on a path other than `twin_only`, a set that was traced against another cell profile, a blocked cell without a reason, a latency that is not stated from the native core, and a pair that differs in no key, in two, or in a key that its family does not vary.

## What a cell names

| Field | Rule |
|---|---|
| `run.axes` | One registered entry per axis of the axis list of the protocol. An axis that a cell does not name is listed under `not_named` with its reason. Since I-06.5 the axis `window_periods` is named by the cells of F13 alone, and every other cell says here which window its chain reads; a cell that names a statistic on the axis `detector` names no model and no head and says so here. Two more cases use that: the cells whose chain is fitted on the observation it reads, where the training domain is no factor, and the cells of the released SRS chain, whose clutter, detector, angle, model, heads and runtime are the SDK's own. |
| `cell_profile`, `set`, `group` | The profile is the entry on the axis `cell`. The set was traced against that profile. The group of a planned cell is `held_out`: the build acceptances of I-02 to I-14 read training and validation entries of the same set. A cell that replays no episode names its `stimulus`. |
| `paired_with` | The control of the cell. The pair differs in exactly one key, and that key is one its family varies. A further comparison between two cells is written into `comparisons` of the protocol at the freeze and passes the same check. |
| `factors`, `host_settings`, `chain_settings` | Keys of a pair that are no registered axis: a factor of a step, such as `sensor_load` of I-05, and a setting that belongs to one host or to one chain, such as the Framework's channel filter. A pair names them `factor.<name>`, `host.<name>` and `chain.<name>`. |
| `shares_run_with` | The cell whose run this cell reads. The two name the same entries, set and group, so the campaign executes one of them. |
| `reports` | `detection`, `radio`, `latency`. A latency needs the runtime `native` and a model with a native unit, or the label `reference_runtime`. |
| `ota_path`, `ota_reason` | Every path the cell could take over the air: `acar_replay`, `rusim`, `ota`, or `twin_only` alone with its reason. |
| `status`, `reason` | `planned`, or `blocked` with the reason. A cell that cannot run is never approximated from another host, entry or cell. |

**How the draft assigned the paths.** By the table of [what moves, by axis](../../docs/dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md#what-moves-by-axis), read for the entry that a cell varies and for its cell profile: a cell at `demo_20mhz`, truth, the pilot least squares of PUSCH, a downlink source, PUCCH DM-RS, the Python reference where it states a latency, the ring, the split and the comparison of the two receivers of paper 1 stay in the twin, each with its reason. Of the others an accuracy cell names `acar_replay` and `ota`, and an execution cell `rusim` as well. The ledger of S11.5 reads this field and confirms it.

**What the draft decided, to confirm before the freeze.** The resampling uses the seed 20261209 and 10,000 resamples. An accuracy cell has one repetition and an execution cell three. The control of F1 is the executed stage for both chains. The row of `srs` in F3 reads the least squares of the comb, so that it differs from its control in the source alone, and the project's arm of F4 reads the grid of the SRS symbol, as the released chain does.

## Modules of tickets that this step started

A step of the workshop paper is a lean pass of tickets whose cards stay in the [twin document](../../docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#workshop-passes). The step of the twin that completes a ticket extends these modules and records and rewrites none.

| Ticket | Started by I-01 | Left to the twin |
|---|---|---|
| S9.1 `study_protocol` | `src/ocudu_cuda_isac/evaluation/workshop.py`, with the records `ws-protocol/v1`, `ws-cell/v1` and `ws-levels/v1` in this directory, as a draft | Protocol A: its record with a slot per placement, its calibrated levels and its freeze behind the tuning stage |
| S9.3 `release_evidence` | The claim map `ws-claims/v1`, the check of a table number in the same module, and `scripts/ws_tables.py` | The release manifest, the recipes from raw records to figures and the independent rerun |
| S0.4 `host_chain` | `scripts/host_preflight.py`, with the record `host-preflight/v1` and its comparison. I-12: `scripts/host_chain.py` with `src/ocudu_cuda_isac/evaluation/host_chain.py`, the profiles `host-profile/v1` under `configs/hosts/`, the list `hosts/chain.json` in this directory, and the records `host-carry/v1`, `host-scores/v1` and `host-chain/v1` | The NIC of a unit with its firmware, ports and link state, the whole chain of gates with the gate scripts, the bundle, the session and the roles, and the amendment that lets a gate script close on a host that is no DGX Spark |

## The gate of a step

`make accept-i<NN>` runs `scripts/ws_gate.sh --step i<NN>`, and `make check-i<NN>` the quick check beside it. Neither runs the demonstration suite. `make accept-i<NN>-d` is the gate with `--demo-check`: it runs the suite where the guard holds it as owed for a file that a deployment runs or that its tests are, 25 to 26 minutes more, and is run on purpose. [The lean gate](../../docs/dev/DEVELOPMENT_INFOCOM_WS.md#the-lean-gate) A step adds one file, `gates/i<NN>.json`, and changes neither the script nor the Makefile:

```json
{
  "schema": "ws-gate/v1", "index": "I-04", "selector": "du_soak", "title": "the sensor beside the scheduled gNB",
  "unit": ["tests/unit/test_du_soak.py"],
  "documents": false,
  "build": [{"label": "the adapter with the O3 route, whose receipt binds its tree", "log": "adapter-build",
             "command": ["{python}", "scripts/native_adapter.py", "build", "--o3"]}],
  "driver": {"script": "tests/integration/du_soak.py", "config": "configs/integration/du_soak.json",
             "check_config": null, "output": "du_soak", "holds_host": true},
  "built": true, "deployed": true,
  "accepts": "BUILD ACCEPTED", "closes": "One sentence on what the run showed, and the next step."
}
```

| Field | The gate |
|---|---|
| `unit` | Runs these modules alone, through `scripts/run_tests.py --suite twin --module`. With `documents` it adds `tests/test_plan_documents.py`. A skipped case fails. |
| `build` | Runs each command in order and stops at the first that fails. `{python}`, `{run_dir}` and `{jobs}` are filled in. A step with a build holds the host. |
| `driver` | Runs `script --config config --output-dir <run>/<output>`, copies the lines of its `grade.txt`, read as text whatever bytes it holds, and reads its `grade.json`: every case passed, no check failed, hardware gate closed. The quick check runs `script --config ... --plan` first, on `check_config` where the step names one. `holds_host` takes the lock of rule G5. |
| `built`, `deployed` | Asks the guard to check the builds, behind the builds, and to deploy the demonstration, last. Only a step that touched a native tree, a build list, a shared tool or the host sets them. |
| `accepts`, `closes` | The verdict, `ACCEPTED` or `BUILD ACCEPTED`, and the sentence behind it. |

The gate writes `results/runs/i<NN>-<host>-<time>`. `summary.txt` in it is what is sent back: at most 80 lines, every FAIL line first in the cut. `gate.txt` holds every line in full and `gate.json` the same for a program.

## The tables of the accepted environment

```sh
python scripts/ws_tables.py --plan
python scripts/ws_tables.py --output-dir results/runs/tables-<time>
```

`scripts/ws_tables.py` makes the six tables that validate the environment, from the runs of record that `tables.json` names: the DeepSig Table II row (S1.2), the eight scenarios (S4.3, with the pass of S4.4), the time of a window by owner (S4.4), the native core against the Python reference (S3.6), the tap and the ring (S3.2), and what the cuSense-like implementation changes against the published design (S3.5, S3.6). Every number carries its run, its file, the SHA-256 of that file and its place in it. A table carries the label `accepted demonstration, build acceptance`: it grades nothing. A table whose run or field is not on the host is blocked with that reason and is never made from another run.

## The preflight of a further host

```sh
python3 host_preflight.py
python3 scripts/host_preflight.py compare --reference <spark>/host_preflight.json <station>/host_preflight.json
```

`scripts/host_preflight.py` is one file of the standard library. It is copied to a host without a checkout and run there without a privilege. It reads the model, the OS, the kernel, the driver, the CUDA toolkit, TensorRT, the GPU with its MIG capability and state, the free disk, the container runtime and who holds the GPU, changes nothing, and writes `host_preflight.json`. `compare` lists every difference from the reference host. Another TensorRT or another GPU marks every engine for a rebuild, and no difference marks an artifact for a refit.
