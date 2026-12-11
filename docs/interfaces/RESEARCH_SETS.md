# Research sets: paired episodes, their groups, their windows and the join of the stages

Implementation index I-03 of the [workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-03), a lean pass of Sprint 6.1 (`paired_episodes`) and of Sprint 6.4 (`causal_windows`), traces everything that the study replays, once. Six sets are traced with the exporter that Sprint 2.2 accepted, in the room of the demonstration, on one list of trajectories and at both [cells](CELL_PROFILE.md). `src/ocudu_cuda_isac/episodes/research_set.py` plans a set, states its budget before a ray is traced, drives the accepted exporter as it is and reads a set back. `src/ocudu_cuda_isac/sensing/windows.py` makes the split before a window is cut, the window index, the causal features and the join of the four stages. No file of the accepted exporter is edited, and an entry of a set is an entry of the [episode contract](EPISODE.md), which its accepted reader verifies.

Accepted on 2026-12-10 as a build acceptance: `make accept-i03` passed on `spark-ecf8` at commit `1b150df`, run `i03-spark-ecf8-20261210T125139Z`. The budget was reviewed before the trace, and its approval is recorded. [Accepted run](#accepted-run)

## Run it

```bash
# Unit gate: no simulator and no device
python tests/unit/test_paired_episodes.py -v
python tests/unit/test_causal_windows.py -v
python tests/unit/test_paired_episodes_driver.py -v

# 1. The quick check: a probe of every set on the CPU, the budget with the time that the probe measured
make check-i03
cat results/runs/i03-check-*/paired_episodes/set_budget.txt

# 2. Review the budget, then record its approval and commit it with the step
python scripts/research_sets.py approve --budget results/runs/i03-check-<host>-<time>/paired_episodes/set_budget.json --by "NAME"

# 3. The trace: one process per set, on the CPU. It can be stopped and started again
python scripts/research_sets.py trace --jobs 3
python scripts/research_sets.py status

# 4. The gate: every hash of the six sets, the index, the split, the windows and the coverage
make accept-i03
```

The commands use the interpreter of the environment, `isac/bin/python`, as every tool of the checkout does. The trace needs the simulation environment of Sprint 0.2 and no GPU: the Mitsuba variant is `llvm_ad_mono_polarized`, as in the accepted exporter.

## What is traced

| Set | Cell | Slots of a TDD period | Periods | Sources |
|---|---|---|---|---|
| `ws_pusch_20`, `ws_pusch_100` | `demo_20mhz`, `ota_100mhz` | 7, 8, 9 | 8 | `pusch_dmrs` |
| `ws_srs_20`, `ws_srs_100` | the same | 7 | 32 | `srs` |
| `ws_sources_20`, `ws_sources_100` | the same | 0, 1, 2, 3, 4, 8 | 32 | `ssb`, `pdcch_dmrs`, `pdsch_dmrs`, `csi_rs`, `prs`, `pucch_dmrs` |

A set is traced on the slots that the profile of its cell names for its sources, and its configuration is refused on others. The arrays of an opportunity cover every subcarrier of the carrier and the fourteen symbols of its slot, whatever grant the record carries, so that I-14 replays an episode under another allocation from the same channel and the same noise.

**One list.** `configs/episodes/ws_common.json`, a `research-common/v1` record, holds what the six sets share: the scene, the endpoints, the array, the target, the solver, the area and the position grid of the frozen demonstration set, value for value, and beside them what the demonstration set could not show.

| Declared | Value | Rule |
|---|---|---|
| Trajectories | 20: 10 of `training`, 4 of `validation`, 4 of `held_out`, 2 of `reserve` | A trajectory has one group, fixed in this file before a set is traced and before a window is cut. The demonstration had five training trajectories |
| Noise | 10, 20 and 30 dB | Against the mean power of the target-absent channel on the occupied elements of the first opportunity, as the exporter defines it. One realization for both members of a pair |
| Clutter | `c0_empty`, `c1_cabinet`, `c2_cabinet_panel` | A state is a list of metal boxes added to the room. Both members of a pair are traced in the same static scene. An object stands inside the room, outside the area in which the target walks and off the direct link. `c0_empty` adds nothing and has the scene hash of the demonstration |
| Condition | One of nine for each episode | (index of the episode + position of its trajectory in the list) modulo nine: a trajectory and a group see every condition |
| Pair key | `pk-...` | The same walk at the same times in the set of the other cell |

**The slots of a trace.** The accepted schedule record places opportunities on slots that its pattern marks as uplink. A set of the further sources is traced on slots of both directions, so its schedule record marks the traced slots (`UUUUUDSUUU`), and the labels of every episode state the duplex pattern of the cell (`DDDDDDSUUU`) and for each traced slot its direction and its sources. The grant of such a slot gives the grid and the symbol times and is transmitted by no one: H and W are what the set stores, and the reference signal of a source is written by the step that stages it.

**The clutter in the exporter.** The exporter builds both scenes of a configuration from one room. While a tracer is built, `research_set.clutter_room` lets the room that the exporter writes gain the meshes of one clutter state, and gives the function back when the tracer exists. With no object nothing is replaced.

## The budget and its approval

`research-set-budget/v1`, written as `set_budget.json` and `set_budget.txt` by `make check-i03`: for every set the trajectories and the episodes of each group, the opportunities, the exact bytes of its arrays, the time that the probe of this host measured, the cells of the position grid that its training trajectories visit, and for each chain its eligible validation negatives with the false-alarm target they resolve by [rule 2](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study). The plan as configured:

| Set | training | validation | held_out | reserve | Opportunities | GB |
|---|---|---|---|---|---|---|
| `ws_pusch_20` | 360 | 144 | 72 | 36 | 14,688 | 12.08 |
| `ws_pusch_100` | 360 | 144 | 72 | 36 | 14,688 | 64.67 |
| `ws_srs_20` | 180 | 128 | 64 | 16 | 12,416 | 10.21 |
| `ws_srs_100` | 180 | 128 | 64 | 16 | 12,416 | 54.67 |
| `ws_sources_20` | 90 | 36 | 16 | 8 | 28,800 | 23.69 |
| `ws_sources_100` | 90 | 36 | 16 | 8 | 28,800 | 126.80 |
| Total | | | | | 111,808 | 292.13 of 300 |

| Chain | Unit of a decision | Eligible validation negatives | Resolves |
|---|---|---|---|
| Delay-Doppler and cuSense-like on PUSCH | A window: the uplink slots of one period | 1,152 | 0.01 |
| Delay-Doppler on SRS | A window of eight occasions | 512 | 0.01 |
| Released SRS chain | One interval: the episode | 128 | 0.039, stated, and not ranked beside an arm at 0.01 |
| Delay-Doppler on a further source | A window of eight occasions, per source | 144 | 0.035, stated, and not ranked beside an arm at 0.01 |

A budget over its bound is cut by whole trajectories, at `ota_100mhz` first, from the largest set, and never by stages, by pairs or by the group `reserve`. `research-set-approval/v1`, `experiments/infocom_ws/sets/approval.json`, binds the hash of the plan: the configurations, the profiles, the bound and the cut. It binds nothing of a host, so a time measured again changes no approval. A trace without the approval of the plan that the tree holds is refused, and a changed plan is approved again.

## A traced set

`data/episodes/<set_id>/`, a `research-episode-set/v1` directory: `manifest.json` and one `channel-episode/v1` entry per pair under `episodes/`. The manifest holds the configuration and the common file with their hashes, the groups, the assignment hash, the conditions, and for every episode its group, its condition, its pair key, the hash of its manifest and of its three arrays, and the realization of each member. The trace writes into `<set_id>.partial`, keeps the episodes that are complete when it is started again, holds a lock so that one process traces a set, and names the directory when the manifest is written. A set is never overwritten.

| Function of `research_set.py` | Does |
|---|---|
| `load_set`, `plan`, `budget`, `approve`, `check_approval` | The configuration, the episodes of a set in order, the budget and its approval |
| `trace_set` | The trace, through `rt_channel.Tracer` and `episode.export` as they are |
| `verify_set` | Every hash of every file again, in parallel |
| `check_entry` | The analytic checks that Sprint 2.2 accepted for a room set, on one entry opened by the accepted reader |
| `rows_of(manifest, group, protocol, named_sha256)` | The episodes of a group for a run that may read it: `training` and `validation` always, `held_out` only under the frozen protocol named by its hash, `reserve` under no run of version 1 |
| `episode_index`, `parameters` | `episode_index.json` and the parameter table of the generator, which the paper prints |

## Split, windows, features and join

| Record or function of `windows.py` | Rule |
|---|---|
| `split`, `research-splits/v1` | By trajectory, before a window is cut. A trajectory that two groups name and a pair whose members lie in two groups are refused. The order of a manifest changes neither the membership nor the hash |
| `check_fit`, `fit_manifest`, `fit_scaler` | A scaler or a background is fitted on the training group. A training entry that names a trajectory of another group and a sample of another group are refused |
| `cut`, `research-window/v1` | A window is a number of consecutive TDD periods of one stream of one member of one episode, and it is complete when every slot of the stream arrived. A further source is a stream of its own slot. The index is an evaluator file: it holds the label of every window |
| `features` | The last observations up to the current one on a fixed pilot support, with one validity bit per value and the age of each observation. A later observation and a truth field cannot change a byte. A missing pilot has a false bit, a stored zero a true one |
| `join`, `stage-join/v1` | The stages of one opportunity by episode, grant and time, on the pilot support they share, with the coverage of each stage over one denominator and an exclusion for every row a stage did not produce. A runtime join refuses O0, and rows from different H, X or W are refused |
| `o0_reference` | O0: the stored channel of one member on the pilot elements, read in place. Evaluator only |

At the gate of I-03 the window index holds the groups `training` and `validation`: the protocol is a draft, and a reader refuses the other two. O0 covers every opportunity of those groups. O1, O2 and O3 are produced by the replay of a set, in I-06 for PUSCH, I-07 for SRS and I-09 for the further sources, and are 0 of the same denominator until then. I-06 replayed the two PUSCH sets on 2026-12-10 and formed all four stages on each of the 24,192 opportunities of the open groups at each cell, with every window of the index complete in every arm, 5,760 training and 2,304 validation. Its records hold that coverage, and the index that the gate of I-03 wrote is as it was ([the accepted run](DOMAIN_MATRIX.md#accepted-run)). A diagnostic of that replay measured two properties of the PUSCH sets on 2026-12-11, provisionally and outside a gate ([its tables](DOMAIN_MATRIX.md#diagnostic-of-the-kept-job)). The noise levels 10, 20 and 30 dB of a set are levels of the grid: the pilot least squares, on a DM-RS boosted by 3 dB, has an error of -12.9, -22.8 and -32.8 dB against the stored channel. And of the power of the stored channel a target moves -59.7 dB inside one TDD period and -33.1 dB across the eight periods of an entry, in the median of the 504 target-present members of `ws_pusch_20`, and -59.0 and -32.3 dB in `ws_pusch_100`; a target-absent member holds one value at every sample. A window of one period therefore holds no motion, whatever the chain.

## Decided with the step, and confirmed with the approval of the budget

1. **The episodes of each group**, as the table above states them, and with them what each chain resolves. The released SRS chain decides once per interval and the further sources once per window of eight occasions, and neither reaches 500 validation negatives inside the bound: they are reported at the target they resolve.
2. **The noise levels** 10, 20 and 30 dB, and **the clutter states**: one metal cabinet of 0.5 by 1.2 by 1.88 m against the wall x = 0, and the cabinet against the wall x = 8 with a metal panel of 2.0 by 1.2 m on the wall behind the UE.
3. **The windows on SRS and on the further sources**, eight occasions without overlap. The index is cut from a set and is no part of it: I-07 and I-09 may cut it again, and the sets keep their hashes.
4. **The schedule record of a set of the further sources** marks its traced slots as the slots of the record, with the pattern of the cell in the labels.
5. **Default entries of the sources.** A profile does not change once a set is traced against it. The slots of the further sources are those that [I-02 chose](../dev/DEVELOPMENT_INFOCOM_WS.md#i-02): approving the budget confirms them.

## Accepted run

`make accept-i03` on `spark-ecf8`, commit `1b150df`, run `i03-spark-ecf8-20261210T125139Z`, 2026-12-10: BUILD ACCEPTED, 31 PASS, 15 NOTE, no FAIL. 64 unit cases with none skipped, 5 of 5 cases and 20 of 20 checks of the driver, hardware gate closed. No lock of the host, no build, no deployment, and the demonstration suite was not run. Nothing is graded.

| Part | When (UTC) | Took | Result |
|---|---|---|---|
| Quick check, `make check-i03` | 01:45 | Under 3 min | Passed on its first run, 21 of 21 checks: six probes, 36 matched pairs, 240 opportunities, 0.156 to 0.186 s per opportunity for one process alone |
| Approval | 01:48 | | Plan `0d9b3bc43bd8d2c3`, by Ryan Barker, as proposed. 2,904 GB free at `data/episodes` |
| Trace, `research_sets.py trace --jobs 3` | From about 01:50 | About 4.2 h on the clock, 11.0 h summed over the six processes | Six sets, no restart, variant `llvm_ad_mono_polarized` on the CPU. Three processes at a time ran at 0.28 to 0.43 s per opportunity |
| Gate, `make accept-i03` | 12:51 | About 1 min 30 s | Every hash of 9,200 files and 292.13 GB again in 67 s, the counts of the approved budget, the index, the split, the windows and the coverage |

Software of the trace, as every entry records it: Sionna RT 2.2.0, Mitsuba 3.9.1, Dr.Jit 1.5.0, NumPy 2.5.5, Python 3.12.3, aarch64.

| Set | Pairs | Opportunities | GB | Trace | SHA-256 of `manifest.json` |
|---|---|---|---|---|---|
| `ws_pusch_20` | 612 | 14,688 | 12.08 | 5,495 s | `ed72b1e43e01455edf9393e2a02357507f53b70c332a2e76a85a119d15f54e4f` |
| `ws_pusch_100` | 612 | 14,688 | 64.67 | 6,355 s | `ec895c5121a75d7728183256ffe018e83b9a339d6ef81bacb99da950f11fa965` |
| `ws_srs_20` | 388 | 12,416 | 10.21 | 4,670 s | `41e120a5d92b30882146264fdee8104f46ce41474ed04434a4f414bccc6f37fa` |
| `ws_srs_100` | 388 | 12,416 | 54.67 | 5,294 s | `ce26b123c04701c404cbb532e3038aaeceaf843761b509c6c55fdbb1a9fe03bd` |
| `ws_sources_20` | 150 | 28,800 | 23.69 | 9,011 s | `3d82eafcc9565601f98d577b64a0eac17f3af9be12d3fae1e71815026a13f8df` |
| `ws_sources_100` | 150 | 28,800 | 126.80 | 8,943 s | `38c927482fba0ca068642f234310e32483d26852b4c0efbfa55a38273dd92c15` |
| Total | 2,300 | 111,808 | 292.13 | | `splits.json` `781ba1fb13b127d8c3e30a5a29d3b819e803586a96b219b516fcb87d4a03af3c` |

These hashes are in the slots `sets` of the draft of [protocol W](../../experiments/infocom_ws/README.md). They are of the sets on `spark-ecf8`: `data/episodes/` is not tracked, and the sets exist on that host alone.

| Checked | Result |
|---|---|
| Counts | Every set holds the episodes of its plan in order, with the counts by group, the opportunities and the bytes of the approved budget, traced from the configurations and the profiles of the tree |
| Analytic checks of Sprint 2.2, on one validation entry of each set, opened by the accepted reader | Direct path within 1.6e-07 of free space, agreement with `Paths.cfr` within 9.3e-05, 13 scattered paths at every opportunity |
| Conditions | The training and the validation group of every set hold the three noise levels in each of the three clutter states. The scattered power lies 34.0 to 10.8 dB under the background per resource element, over the episode medians of those groups |
| Cells of the position grid that the target visits, of 1,700 | PUSCH: 397 training, 162 validation, 81 held_out, 48 reserve. SRS: 320, 235, 127, 32. Further sources: 170, 72, 33, 15 |
| Split | `splits.json`, 10, 4, 4 and 2 trajectories, both members of every pair in one group. The manifests in another order give the same record |
| Window index | `window_index.jsonl` `6c2f790ccad93409`: 33,152 complete windows of `training` and `validation`, none incomplete |
| Eligible validation negatives | 1,152 for each PUSCH set, 512 for each SRS set, 144 for each further source of each sources set: the numbers of the approved budget |
| Coverage | O0 covers 24,192 opportunities of each PUSCH set, 19,712 of each SRS set and 48,384 of each sources set, 184,576 in all: both members of every training and validation episode. O1, O2 and O3 are 0 of the same denominators |
| Join | One validation entry of each set joins by episode, grant and time on its pilot support: 24 of 24, 32 of 32 and 192 of 192 opportunities, on 612 pilots at `demo_20mhz` and 3,276 at `ota_100mhz` |
| Refusals | 9 of 9 seeded faults refused, each with its reason |

**Not done by this run.** The windows of `held_out` and of `reserve` were not cut: the protocol is a draft, and the reader refuses both groups. The accepted reader opened one entry of each set and not all 2,300: the other entries are held by their hashes. No receiver stage was produced. That a second trace of a whole set gives the same bytes is the determinism that Sprint 2.2 accepted for its exporter, and this step did not trace a set twice to show it again.

**One line of the gate is mislabeled.** `I-03 budget bound` reports the sets as `traced in 10.7 h in one process`, and `set_budget.json` of the gate gives the basis of each time as the probe. In the gate the rate is that of the trace itself, three sets at a time, and 10.7 h is the six sets summed. The clock time was about 4.2 h, and the estimate of the probe for one process alone was 5.3 h. No check reads that line. It is corrected with the next patch that touches the driver.

## Left to the twin

The scene `lab_room`, the impairment entries, a transmitter off the broadside of the array, stop and start motion, the check against a denser temporal reference, capture sessions and the cross-domain design (DT-08, DT-09). The unseen-allocation split is built by I-14, on these sets.
