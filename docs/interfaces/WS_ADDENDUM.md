# The review addendum of protocol W: its record, its two units, its rows and its archives

Implementation indices I-18, I-19 and I-20 of [the plan of the addendum](../dev/DEVELOPMENT_PEER_REVIEW.md): two learned stages of the pinned Aerial releases as further rows of the workshop paper, the trained channel filter of Aerial Framework and the learned clutter suppressor of the Aerial ISAC SDK, each run as released, frozen behind protocol W version 1 and read once on its held-out entries. **Accepted on the Spark on 2026-12-19 (UTC)**, with [the accepted runs](#the-accepted-runs). Protocol W version 1 is as it was: its seal `bbea9c4d8c3cad00` holds, no file that it holds by hash was edited, every row of this page carries the label `addendum`, and none grades a claim of version 1.

This is the one page of the three steps that the plan gives to the acceptance of I-20. The pages of the steps stay where they were written and are edited by nothing behind the index: [the trained filter](../../experiments/infocom_ws/addendum/filter/README.md), [the suppressor](../../experiments/infocom_ws/addendum/suppressor/README.md) and [the freeze, the collection and the reduction](../../experiments/infocom_ws/addendum/README.md). They lie in a directory that the index of the records holds file by file, so [what came behind the index is written here](#what-is-edited-by-nothing-behind-the-index).

## Contents

- [The accepted runs](#the-accepted-runs)
- [The record of the addendum](#the-record-of-the-addendum)
- [The order as it was run](#the-order-as-it-was-run)
- [The expectations and their verdicts](#the-expectations-and-their-verdicts)
- [The rows of the trained filter](#the-rows-of-the-trained-filter)
- [The rows of the released chain](#the-rows-of-the-released-chain)
- [How the rows of the suppressor are read](#how-the-rows-of-the-suppressor-are-read)
- [The comparisons](#the-comparisons)
- [The notes, the indexes and the commands that pack](#the-notes-the-indexes-and-the-commands-that-pack)
- [What is edited by nothing behind the index](#what-is-edited-by-nothing-behind-the-index)
- [The fault of the first gate](#the-fault-of-the-first-gate)
- [What a development host could not show](#what-a-development-host-could-not-show)
- [What is owed and what follows](#what-is-owed-and-what-follows)

## The accepted runs

| Step | What it is | Gate of record | Commit | Kept job |
|---|---|---|---|---|
| I-19 | The learned suppressor of the released SRS chain, NeuralMTI v0.1.0 in early access, as two arms of the chain at a third cell | `i19-spark-ecf8-20261218T022529Z` | `020b913` | `results/runs/i19-suppressor-ca5b6a5a68c9104d` |
| I-18 | The trained channel filter of the Framework, `ai_tukey_filter`, fitted four times on the station | `i18-spark-ecf8-20261218T122608Z` | `d2886d6` | `results/runs/i18-fits-1a032800c89eca0f` and `results/runs/i18-filter-1a032800c89eca0f` |
| I-20 | The addendum frozen, both units read once on held-out entries, reduced and indexed | `i20-spark-ecf8-20261219T001852Z` | `e6c9958` | `results/infocom_ws/a1` |
| I-21 | Two controls of the learned suppressor behind the frozen addendum, under the label `control`: [its page](../../experiments/infocom_ws/controls/README.md#the-accepted-run) | `i21-spark-ecf8-20261219T003005Z` | `7cb349a` | `results/runs/i21-controls-a21d365b9cda1905` |

`make accept-i20` passed on `spark-ecf8` at 2026-12-19T00:18:52Z: 30 PASS, 6 NOTE and no FAIL; 94 unit cases of five modules with none skipped; 6 of 6 cases and 19 of 19 checks of the driver; hardware gate closed. The gate launched nothing and ran neither suite. It formed the reduction again and found `metrics.json` and `findings.json` of the tree byte for byte, and it held both indexes against the files of the host.

## The record of the addendum

`experiments/infocom_ws/addendum/addendum.json`, `ws-addendum/v1`, written once.

| Field | Value |
|---|---|
| Frozen | 2026-12-18T17:41:05Z, by Ryan Barker, commit `77c2959` |
| Seal | `89e612844232472d`, over every other field |
| Stands behind | the seal `bbea9c4d8c3cad00` of protocol W version 1 |
| Entries of the trained filter | `ai_tukey_filter` and `ai_tukey_filter_b` (the recipe of the package, two seeds), `ai_tukey_filter_site` and `ai_tukey_filter_site_b` (the channels of the room, two seeds), each with a point of its own on validation negatives; the points of the three filters of version 1 formed by the same rule |
| Suppressor | checkpoint `ada7014720d718f8`; the frozen points of I-19, record `23ca2bfde6a6b4c4` |
| Points of the released chain | `as_estimated`: `svd` at `cfar.pfa` 1.41e-02, `svd_neural_mti` at 1.00e-01, the upper bound of its search; `rx_drift`: `svd` blocked, `svd_neural_mti` at 1.00e-01 |
| Comparisons | 20, of which one is blocked |
| Blocked cells | 5: the comparison and the row of `svd` at a point of its own under `rx_drift`, the release on its own example, a model of NVIDIA for the fourth filter, and a checkpoint adapted by the tools of the pin |
| Tools | 17, by hash |
| Probe of the map | bound by hash: `results/runs/i20-probe-4d060fb8de90045b`, record `18c15b197592de33` |
| Declared study | 11 expectations, each with its criterion, and the question that is handed to the twin |

## The order as it was run

All times are of 2026-12-18 (UTC); the gate of record ran on 2026-12-19 at 00:18:52 UTC.

| Act | Run or commit | What it showed |
|---|---|---|
| The patch of the step | `9f0e981` | |
| Quick check | `i20-check-spark-ecf8-20261218T165222Z` | 85 unit cases, 2 of 2 cases, 9 of 9 checks |
| The probe of the map, on validation entries | `i20-probe-4d060fb8de90045b`, 16:53Z, 2 min 18 s, 8 launches | 512 of 512 decided intervals `outside_the_evaluated_band` |
| The study refined from the probe, before the freeze | `db1efec` | Three expectations more, and a fourth step of `neuralmti-100` that reads the map on held-out traces |
| Quick check | `i20-check-spark-ecf8-20261218T173704Z` | 92 unit cases, 9 of 9 checks, the dry freeze with the probe bound |
| The freeze | 17:41:05Z, `77c2959` | |
| `framework-tukey-100` | 17:41:19Z to 23:29:20Z | The replay of nine captures under four entries in 5 h 11 min, then twelve deciders, 8 min 42 s to 9 min 51 s for each entry. Parity with the job of I-18 on validation: the largest difference is 0 in all four entries |
| `neuralmti-100` | from 23:29:20Z, its last step from 23:41:36Z | 32 held-out entries, the rows at the frozen points, the map on the held-out traces |
| Reduction, notes, indexes | `6c1ee14` | 20 comparisons, 11 verdicts, 370 numbers, two indexes |
| First gate | `i20-spark-ecf8-20261218T235437Z` at `076db9a` | Every check of the records passed, 19 of 19; the unit modules failed, [a fault of their double](#the-fault-of-the-first-gate) |
| The double corrected | `e6c9958` | |
| Gate of record | `i20-spark-ecf8-20261219T001852Z` at `e6c9958` | Accepted |

The session was `a1-spark-ecf8-full_device-1`. The Spark is a shared host and was not quiet: a desktop session ran, and five programs held the GPU as graphics clients. The state is recorded at both ends of each unit and is no condition, since no unit of the addendum is timed. The patch of I-21 was committed as `076db9a` ahead of the gate; it edits no file that the freeze holds by hash, and the gate of record ran on a tree that holds it.

## The expectations and their verdicts

The declared study wrote a criterion for each before the freeze, from validation rows alone. Ten are confirmed on held-out entries and one is refined.

| Expectation | Verdict | Held-out |
|---|---|---|
| `e1-filter-radio` | confirmed | 3,456 of 3,456 transport blocks under each of four entries; SINR behind the equalizer within 0.51 dB of the default filter at every noise level, where 1.0 dB was declared |
| `e2-filter-cost` | confirmed | Stated from the timed pair of I-18 and measured by nothing here: 93 us more in the median in the mode `graph` and 113 us in `stream`, on 20 calls |
| `e3-filter-sensing` | confirmed | At a point of its own no trained configuration differs from the default filter by the rule of the protocol and the rule of two fits |
| `e4-filter-recipes` | confirmed | No comparison of the room's configuration with that of the package is claimed, at either point |
| `e5-filter-thresholds` | confirmed | At the carried threshold the alerts of two fits of a recipe lie 157 apart in the median over the seeds of the frozen chain, and those of two recipes under one seed of a fit 4. Stated and not explained |
| `e6-suppressor-null` | confirmed | 0 of 64 detected and 0 of 64 alerts in all six decided rows of the arm with the checkpoint |
| `e7-classical` | **refined** | Without the network, at the point frozen on validation, 64 of 64 detected with 8 of 64 alerts, a share of 0.125 where at most 0.1 was declared |
| `e8-suppressor-path` | confirmed | The probe ran before the freeze and gave every decided interval one reading |
| `e9-detector-window` | confirmed | 256 of 256 decided held-out intervals `outside_the_evaluated_band` in both runs; the detector evaluates path lengths of 57.3 to 72.0 m, and the strongest cell outside zero Doppler lies at 0.0 to 19.5 m |
| `e10-map-separability` | confirmed | With no detector: an area under the curve of 0.981 before the network and 0.869 behind it on the estimates as they are, a difference of -0.112 [-0.162, -0.056]; 0.629 and 0.578 under the drift, -0.051 [-0.122, +0.012] |
| `e11-classical-under-drift` | confirmed | Without the network and as shipped, under the drift: alerts on 53 of 64 intervals without a target, 62 of 64 detected; its row at a point of its own stays blocked |

## The rows of the trained filter

Unit `framework-tukey-100`, cell `ota_100mhz`, the three held-out captures of `pusch-100`: 3,456 grids and 576 windows of a class. The four trained entries stand beside the three filters of version 1, whose rows are read from the dataset of version 1 and not formed again: 24 rows that this step formed of version 1 for a comparison have the value that the reduction of record states (rule 56).

**The radio.** The blocks that came back are counted by their payload, since the two flags of the outer receiver of the pin cannot fail. The error is that of the filtered estimate against the stored channel, as a share of its power, in dB; the least squares that every filter starts from stands at -17.15 dB, and at -12.89, -22.82 and -32.76 dB by noise level.

| Filter | Blocks returned | SINR at 10 / 20 / 30 dB | Error, all levels | Error at 10 / 20 / 30 dB |
|---|---|---|---|---|
| `ai_tukey_filter` | 3,456 of 3,456 | 16.02 / 25.51 / 35.87 | -27.52 | -25.67 / -27.60 / -30.79 |
| `ai_tukey_filter_b` | 3,456 of 3,456 | 16.04 / 26.00 / 35.81 | -28.28 | -25.75 / -29.58 / -31.74 |
| `ai_tukey_filter_site` | 3,456 of 3,456 | 15.93 / 26.06 / 35.87 | -28.05 | -25.27 / -29.53 / -32.29 |
| `ai_tukey_filter_site_b` | 3,456 of 3,456 | 16.03 / 26.04 / 35.91 | -28.36 | -25.74 / -29.58 / -32.33 |
| `free_energy_filter`, the default of the pin | 3,456 of 3,456 | 16.09 / 26.02 / 35.78 | -27.30 | -24.15 / -29.68 / -32.10 |
| `weighted_threshold_filter` | 3,456 of 3,456 | 15.94 / 25.80 / 35.15 | -26.27 | -23.51 / -28.09 / -29.85 |
| `identity_filter` | 3,456 of 3,456 | 19.57 / 29.41 / 38.88 | -17.15 | -12.89 / -22.82 / -32.76 |

**The frozen detector behind them.** The frozen CNN of I-06 that the study of the Framework names, fitted on the pilot least squares of the other receiver and read on the filtered estimate of this one. Each cell holds the three seeds of the frozen chain, 20261213, 20261214 and 20261215, in that order. A point of its own is the threshold that was frozen on the validation negatives of the same filter, at 11 alerts of 1,152. The carried threshold is the one that the fit of the artifact froze on the other receiver.

| Filter | Detected of 576, at its own point | Alerts of 576, at its own point | Area under the curve | Alerts of 576, at the carried threshold |
|---|---|---|---|---|
| `ai_tukey_filter` | 567 / 551 / 566 | 4 / 4 / 4 | 0.9976 / 0.9946 / 0.9989 | 251 / 227 / 182 |
| `ai_tukey_filter_b` | 570 / 576 / 576 | 8 / 3 / 7 | 0.9996 / 1.0000 / 1.0000 | 94 / 17 / 23 |
| `ai_tukey_filter_site` | 565 / 539 / 574 | 4 / 7 / 4 | 0.9987 / 0.9962 / 0.9997 | 201 / 192 / 182 |
| `ai_tukey_filter_site_b` | 570 / 576 / 576 | 8 / 3 / 6 | 0.9997 / 1.0000 / 1.0000 | 92 / 28 / 27 |
| `free_energy_filter` | 572 / 576 / 576 | 7 / 5 / 7 | 0.9997 / 1.0000 / 1.0000 | 88 / 43 / 55 |
| `weighted_threshold_filter` | 487 / 567 / 568 | 3 / 3 / 7 | 0.9919 / 0.9983 / 0.9995 | 215 / 143 / 151 |
| `identity_filter` | 572 / 576 / 576 | 4 / 3 / 3 | 0.9992 / 1.0000 / 1.0000 | 4 / 3 / 3 |

At the carried threshold every filter but `identity_filter` detects 576 of 576 in every seed, and `identity_filter` 572, 576 and 576. The row of F9 as version 1 forms it, the CNN that was fitted on the executed estimate of the other receiver at the threshold of its fit, stands in `metrics.json` beside these for all seven filters, with the mirror rows of F13 and F14 for the four entries.

**The timed pair** is that of I-18, in one session, and is measured by nothing of this step: 369.7 us with the default filter and 462.5 us with `ai_tukey_filter_site` in the mode `graph`, 402.0 us and 514.9 us in the mode `stream`, medians of 20 calls with no failed CRC of the pipeline. It is the figure of a build acceptance: no slot timing of the Framework, and read against no deadline.

## The rows of the released chain

Unit `neuralmti-100`, cell `sdk_100mhz`, the 32 held-out entries of `ws_srs_sdk_100`: 64 decided intervals of a class, two for each member, of 100 ms each. Both arms run the documented command of the pin under the detection file that the pin ships with its parking-lot example; the arm without the network is the release's own `--no-neural-mti`.

| Row | Arm | Condition | Point | Detected of 64 | Alerts of 64 |
|---|---|---|---|---|---|
| `f15-sdk-svd-est-shipped` | `svd` | `as_estimated` | as shipped, 1e-12 | 59 | 0 |
| `f15-sdk-svd-est-point` | `svd` | `as_estimated` | 1.41e-02 | 64 | 8 |
| `x-sdk-svd-est-phase_none` | `svd`, control | `as_estimated` | 1.41e-02 | 63 | 8 |
| `f15-sdk-nmti-est-shipped` | `svd_neural_mti` | `as_estimated` | as shipped | 0 | 0 |
| `f15-sdk-nmti-est-point` | `svd_neural_mti` | `as_estimated` | 1.00e-01 | 0 | 0 |
| `x-sdk-nmti-est-phase_none` | `svd_neural_mti`, control | `as_estimated` | 1.00e-01 | 0 | 0 |
| `f15-sdk-svd-drift-shipped` | `svd` | `rx_drift` | as shipped | 62 | 53 |
| `f15-sdk-svd-drift-point` | `svd` | `rx_drift` | blocked | | |
| `f15-sdk-nmti-drift-shipped` | `svd_neural_mti` | `rx_drift` | as shipped | 0 | 0 |
| `f15-sdk-nmti-drift-point` | `svd_neural_mti` | `rx_drift` | 1.00e-01 | 0 | 0 |
| `x-sdk-nmti-drift-phase_none` | `svd_neural_mti`, control | `rx_drift` | 1.00e-01 | 0 | 0 |
| `x-sdk-oracle` | the floor of the stored channel | | | 64 | 0 |

The row of `svd` at a point of its own under `rx_drift` is blocked as validation left it: at the lower bound of its search, a probability of false alarm of 1e-15, 105 of 128 validation intervals without a target alert, where 5 are allowed. In 59 of the 64 decided held-out intervals with a target the path length changes by less than one Doppler cell of the interval, 0.827 m/s. The SDK reports 9.77 ms for an interval without the network and 12.71 ms with it on the GB10.

## How the rows of the suppressor are read

**The zero counts are the output of the released application, and they are no measurement of the network.** With the stage on, the pin crops the map to the span of its checkpoint, 128 by 107 cells over path lengths of 0 to 129.3 m, and its detector does not wrap over the range edges of the crop. Under the shipped detection file, a guard of 6 and a training window of 41 range cells to a side, the detector then evaluates the range cells 47 to 59 and no other: path lengths of 57.3 to 72.0 m, 12.1 percent of the cells, at any probability of false alarm. Without the stage the same file runs on the whole range axis, which wraps, and every cell is evaluated. The two arms of a pair therefore differ in what their detectors can see. The map behind the network was read on every decided held-out interval, as shipped and with the timing alignment of the training chain: 256 of 256 lie `outside_the_evaluated_band` in both runs, no map is blank or holds no numbers, and the strongest cell outside zero Doppler lies within 19.5 m.

**What follows for the three pairs that the reduction states as a difference.** They are stated exactly as frozen, and they are pairs of two released configurations. They carry the difference in what the detector evaluates, and none of them is an effect of the network: this page, the notes and the manuscript read them so. That the network removes false alerts, or that it removes detections, is stated by no row.

**With no detector.** The peak of the search region over the floor of the map separates the intervals with a target from those without one with an area under the curve of 0.981 [0.950, 1.000] before the network and 0.869 [0.810, 0.933] behind it on the estimates as they are, a difference of -0.112 [-0.162, -0.056] over 32 entries; under the drift of the file of the pin, 0.629 [0.589, 0.680] before and 0.578 [0.503, 0.658] behind, a difference of -0.051 [-0.122, +0.012], which claims nothing. With the timing alignment of the training chain no area moves by more than 0.013. In the median the peak of the search region stands 27.8 dB over the floor before the network and 10.6 dB behind it with a target, and 5.4 dB and 2.3 dB without one, on the estimates as they are. It is one statistic of the map and no detection. Its walkers are slow: the release names targets of 3 to 8.4 m/s and walks of 0.5 to 2 m/s in an outdoor scene of eight sites for the training of v0.1.0.

**How the band is read (the owner, 2026-12-18).** The page of the pin says that the two runs compare like with like, since both report from 0 to 125 m: the window that they report is the same, and the cells that their detectors evaluate are not. The detection file is the one that an early-access release ships with its example, and the release says that other trajectories, scenes and captures are untested, that interfaces and checkpoints may change, and that a shared path for training and detection is planned. The band is read as the starting configuration of a platform that is expanding: respected as shipped in every row of the released chain, not treated as universal, and not described as a fault. The planned shared path is named by the release for how its training export and its detection chain render maps, and the release says nothing of the window of its detector, so no intention is attributed to the band.

**What stands behind it: the two controls of I-21, accepted on 2026-12-19.** [I-21](../dev/DEVELOPMENT_PEER_REVIEW.md#i-21) ran two controls behind the frozen addendum, under the label `control`, and [its page](../../experiments/infocom_ws/controls/README.md#the-accepted-run) holds their tables. They add no arm and no row of F15. (1) **The control of a mover holds.** With the released checkpoint the measured application reports a synthetic mover that lies inside the band, in 2 of 2 decided intervals, and the same mover in none outside it; without the stage it reports both, and a member with no mover is reported by neither arm. It is the first run in which the chain with the released weights reported a target. The path length of that mover closes at 5 m/s, and the network attenuated its cell by about 1 dB and the rest of the map by more, so that it stood higher over the map behind the network than before it. (2) **One detector on both maps.** The CFAR of the shipped file with no window along range, which evaluates every cell, with a threshold for each map from its own validation negatives at 5 in 128, frozen before a held-out trace was read. On 64 decided held-out intervals of a class, in the search region with zero Doppler and on the estimates as they are, the map before the network detects 64 of 64 with 4 alerts and the map behind it 57 of 64 with 2: a detected share of -0.109 [-0.219, -0.031] and an alert share that does not differ. Under the drift it detects 12 and 13 of 64, neither map holding a point there. The area under the curve is lower behind the network in all four cells of region and condition, 1.000 against 0.975 and 0.861 against 0.619 in the primary region, and in no cell does the map behind the network detect more by more than its interval. **Read together:** the network keeps a mover at a rate of its training and attenuates the slow walkers of the room, of which 59 of 64 lie inside the first Doppler cell, among the returns of the room. The two targets differ in more than their speed, and which difference decides it is measured by neither control: [the twin study](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-15) takes targets inside the envelope of the release. The matched detector is not the detector of the release and ranks no released configuration.

## The comparisons

Twenty, each stated exactly as frozen, null and adverse beside the others.

| Kind | Count | Decision on held-out entries |
|---|---|---|
| 1: a trained entry against the row of the other receiver, at the thresholds of version 1 | 4 | none |
| 2: a trained entry against the default filter of the pin, at the thresholds of version 1 and at a point of its own | 8 | none |
| 3: the fit on the room against the fit of the package, under each seed of a fit, at both points | 4 | none |
| 4: the released chain with and without the network under `rx_drift`, the pair of record | 2 | as shipped: difference, 0 against 62 of 64 detected and 0 against 53 of 64 alerts; at point: blocked |
| 5: the same under `as_estimated` | 2 | as shipped: difference, 0 against 59 of 64 detected, alerts 0 in both; at point: difference, 0 against 64 of 64 detected and 0 against 8 of 64 alerts |

A comparison of a trained entry is claimed only where its difference is also larger than the spread of the two fits of its recipe in every seed of the frozen chain. At the thresholds of version 1 the alert share of `ai_tukey_filter` lies 0.19 above both of its controls and that of `ai_tukey_filter_site` 0.22, and that of the second fit of each recipe lies within 0.01 of the same controls: by that rule none is claimed, which is what `e5-filter-thresholds` states. The pairs of kinds 4 and 5 are read as [the section above](#how-the-rows-of-the-suppressor-are-read) says.

## The notes, the indexes and the commands that pack

| What | Where | Size |
|---|---|---|
| The reduction | `experiments/infocom_ws/addendum/reduction/metrics.json` and `findings.json`, SHA-256 `482a2727d8e4da0c` and `57fe00cfe186eb75` | |
| The notes for the manuscript | `results/infocom_ws/a1/manuscript/notes.md` and `numbers.json`, with their hashes in `reduction/notes.json` of the tree | 370 numbers, each with its file, its field, its denominator and its label |
| The index of the records | on the host and in its archive, with its hash in `experiments/infocom_ws/addendum/dataset/indexes.json`: at 87 MB it passes the 50 MB that the remote takes without a pointer (rule 54) | 143,501 files, 59.23 GB, 8 archives, the largest 23.90 GB |
| The index of the set `ws_srs_sdk_100` | `experiments/infocom_ws/addendum/dataset/set.index.jsonl` | 433 files, 233.06 GB, 21 archives, the largest 34.53 GB |

```bash
python scripts/ws_addendum_reduce.py check           # both indexes against the files of the host
bash results/infocom_ws/a1/dataset/pack.sh DIRECTORY  # writes the archives below DIRECTORY and changes no file of the tree
```

No archive passes 126.80 GB, the size of the largest archive that was published of version 1. The checkpoint of the suppressor and the engines are named by hash and are in no archive. **Nothing was packed or uploaded.** What is published, under which name and licence and when, is the owner's to decide, and [the page of the dataset](WS_DATASET.md) gains the addresses once he states them.

## What is edited by nothing behind the index

The index of the records holds every file below six directories by its path and its size, and the gate and `ws_addendum_reduce.py check` hold it against the host. One of the six is in the tree: `experiments/infocom_ws/addendum`. A file that is added there, or one whose size changes, fails the check of the archives. Behind the index, a patch therefore writes nothing below that directory, the pages of the three steps among it, and what an acceptance has to say is written on this page and in the plan. The same holds on the host for `results/infocom_ws/a1`, for the three kept jobs of I-18 and I-19 and for the directory of the probe. I-21 reads the held-out traces of `neuralmti-100` and writes below `results/runs/i21-controls-<hash>` and `experiments/infocom_ws/controls`, outside all six.

## The fault of the first gate

The first run of `make accept-i20`, `i20-spark-ecf8-20261218T235437Z`, passed every check of the records and failed in its unit modules: 54 cases ran, and the class set-up of three classes ended with the refusal of the tool of the addendum, `the addendum is frozen`. The double of those modules copies `experiments/infocom_ws` of the checkout into the tree of its test, and behind the freeze the checkout holds the frozen record. The copy was frozen before its own freeze, so the probe and the freeze of the double were refused. Nothing of the host and nothing of a record was at fault, and no row moved: the reduction of the tree is that of the gate of record, byte for byte.

The double now leaves out what the step itself writes into a checkout, the record, the reduction and the indexes, as the double of I-17 leaves out its own, and a unit case builds a checkout that holds a frozen record and takes the double through it. The flow of I-21 shares the double and starts from such a checkout in every run. The quick checks had passed because they ran before the freeze; the modules had never been run on a tree behind it, which [rule 51 of the testing page](../dev/TESTING.md) asks and [rule 68](../dev/TESTING.md) now says for a double.

## What a development host could not show

The host that built the step holds no GPU, no engine of the Framework, no kept job and no checkpoint. Shown there: the rules, the freeze and its refusals, the run, the reduction and the indexes on the doubles of the gate, with the SDK's own detector alone on a synthetic map for the band. Shown first on the Spark, each at its first contact: the dry and the real freeze on real records with the probe bound; the sealed stage tool on held-out captures under the entries of the addendum; the functions of the job of I-19 on the group `held_out` with the real SDK; the map on held-out traces; the reduction, the notes and the indexes on real records; and every duration. The release on its own example was not run on either host: it is a blocked cell, since the environment of the step holds no ray tracer.

## What is owed and what follows

- **The twin suite, once, on the tree of this acceptance**, since stage R2 has ended: `make test`. The demonstration suite stays owed in the words of the guard, for three shared files of earlier patches of which this step changed none.
- **The archives** are the owner's to pack and to publish.
- **I-21**, the two controls of the learned suppressor, was accepted behind it on 2026-12-19, and with it the addendum is closed.
- **The manuscript as submitted states the addendum in two places**, its Sections V-E and VII-D, and [the page of the submission](WS_SUBMISSION.md#the-two-learned-stages) names the row of this page behind each sentence (2026-12-24).
- **The question that the addendum hands on**, which learned stage is worth its cost in which scene and under which sensing architecture, is planned in [the scene part of the twin plan](../dev/DEVELOPMENT_DIGITAL_TWIN.md#the-scenes) since 2026-12-24: the registry of the scenes and of the architectures (S6.16), the rows (S6.17), and the released chain in every scene (S6.15).
- **The manuscript** takes its numbers from the notes of the addendum and from `experiments/infocom_ws/controls/reduction/notes.md`. `e7-classical` is stated as measured, the pairs of the suppressor with the reading of this page, and the two controls as controls.
