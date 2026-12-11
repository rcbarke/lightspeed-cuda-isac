# Sensing sources beyond PUSCH DM-RS and SRS: the six further sources, staged and offline

Implementation index I-09 of the [workshop paper plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-09), a lean pass of [Sprint 6.9](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-9), selector `channel_sources`, behind [the source `srs` of I-07](CHANNEL_SOURCES.md). **Accepted on 2026-12-11 as a build acceptance: [the accepted run](#accepted-run), and [what the paper can state of it](#what-the-paper-can-state).** This page holds the design, the records, the job and the gate of the sources `ssb`, `pdsch_dmrs`, `pdcch_dmrs`, `pucch_dmrs`, `csi_rs` and `prs`.

**What the step answers.** What a sensing chain can be given of each 3GPP pilot beyond the two that sensing work commonly reads, UL DM-RS and SRS, at each cell: for each source the row of `source_matrix.json`, and beside it the delay-Doppler chain of this project fitted on that source, as one entry of the factor of family F3. A source reports accuracy alone (rule 7 of the study): no row holds a latency. Nothing is graded but the floor of rule 14.

## Read at the pin before the first line

Each of these was read in the file that uses it, in the pinned DeepSig-OCUDU source, and the tool of this step was then built and run against that source on its host path, with and without its assertions.

| Fact | Where | What follows here |
|---|---|---|
| The pin generates five of the six sources: PSS, SSS and the DM-RS of the PBCH, the DM-RS of PDSCH and of PDCCH, NZP CSI-RS and PRS | `lib/phy/upper/signal_processors/ssb`, `pdsch`, `pdcch`, `nzp_csi_rs`, `prs` | The fixture calls each generator into a pinned resource grid of one port and reads the grid back |
| For PUCCH the pin holds estimators and no generator, for the formats 2, 3 and 4 | `lib/phy/upper/signal_processors/pucch` | The reference of format 2 is formed from the pseudo-random generator of the pin, with the initial state, the advance and the amplitude of `dmrs_pucch_estimator_format2`, and that estimator proves it on the unity channel. Format 1 is accepted as an entry with its mask and is not staged |
| Five of the six read the number of the slot in its frame into the initial state of their sequence: the DM-RS of PDSCH, PDCCH and PUCCH, CSI-RS and PRS | `config.slot.slot_index()` in each `c_init` | An entry with one occasion per TDD period of ten slots has two occasions in a frame of twenty. They share their mask and differ in their values. The fixture holds both, and an occasion is replayed with the grid of its slot |
| The SSB reads no slot. With `L_max` 8 the initial state of the DM-RS of the PBCH does not read the half-frame bit either | `dmrs_pbch_processor_impl.cpp` | Both occasions of a frame hold the same grid |
| The resource grid of the pin stores complex bf16 | `resource_grid_writer`, as for every grid of this project | A transmitted value is the stored one: 1 / sqrt(2) is stored as 0.70703125, and the DM-RS of PDSCH at the amplitude of two CDM groups without data, 0.9988, as 1. The reference of the least squares is the stored value |
| The SSS of the pin holds a negative zero in the imaginary part of some elements | The product of its two sequences | A transmit grid is held against the second implementation by value and not by bits |
| The generators map through the mapper of the pin with a precoding of one layer on one port | `precoding_configuration::make_wideband(make_identity(1))` | A downlink source of this step has one port |
| All six archives are on the link line that the adapter imports | `ocudu_upper_phy` links `ocudu_signal_processors`, which holds every generator and the PUCCH estimator | The tool links like `srs_stage`. The first rebuild on the Spark shows it |

## What an occasion yields

The default entry of each source is that of [the cell profile](CELL_PROFILE.md), which I-02 wrote and I-03 traced against. It is not edited.

| Source | Slot of a period | Symbols | Pilots, 20 and 100 MHz | Band, 20 and 100 MHz | Nominal delay bin | Observed |
|---|---|---|---|---|---|---|
| `ssb` | 0 | 2 to 5 | 398 and 398 | 20 blocks, 7.20 MHz at both | 138.9 ns at both | At the UE, one plane |
| `pdsch_dmrs` | 2 | 2 and 11 | 612 and 3,276 | 18.36 and 98.28 MHz | 54.5 and 10.2 ns | At the UE, one plane |
| `pdcch_dmrs` | 1 | 0 and 1 | 144 and 144 | 24 blocks, 8.64 MHz at both | 115.7 ns at both | At the UE, one plane |
| `pucch_dmrs` | 8 | 12 and 13 | 8 and 8 | 1 block, 0.36 MHz at both | 2,777.8 ns at both | At the gNB, four ports |
| `csi_rs` | 3 | 4 | 144 and 816 | 17.28 and 97.92 MHz | 57.9 and 10.2 ns | At the UE, one plane |
| `prs` | 4 | 2 and 3 | 576 and 3,264 | 17.28 and 97.92 MHz | 57.9 and 10.2 ns | At the UE, one plane |

Every source has one occasion per TDD period of 5 ms: 200 occasions per second, a rate of change of a path length that is unambiguous within 8.57 m/s either way, and a window of eight occasions that spans 40 ms with an acquisition time of about 35 ms, which the row states from the sample times.

| Stage | What it is for an occasion of a further source | File of a part |
|---|---|---|
| `o1_grid` | The received grid on the reference elements of the occasion, as the grid stores it: `Y = bf16(single(g (H X + W)))` | `o1.c64`, complex64 `[occasion, plane, pilot]` |
| `o2_pilot_ls` | `H = Y conj(X) / \|X\|^2` on those elements, in the order of arithmetic of the observer of Sprint 3.1 | `o2.c64`, with `o2_valid.u8` |
| `o3_executed` | Not yielded: no processor of the pin executes on a received occasion in this step | |
| Decode | Not yielded: the staged occasion carries its reference signal and no payload | |

`H` is the stored channel of the set on the plane, `X` the transmit grid that the generator of the pin wrote, `W` the noise of the set on that plane and `g` the grid gain of the entry. Both forms are the array forms of the accepted channel application and of the accepted pilot least squares, `ocudu_cuda_isac.episodes.stage_views`, which I-06 and I-07 held against the native tools bit for bit.

**A downlink source.** It is observed at the position of the UE through one receive plane: the stored channel of array element 0, by reciprocity, since the cells of the study have one antenna at the UE and each downlink entry has one port. No receiver of a UE ran, and no grid of a UE is modelled: the quantization of the received grid is declared as that of the pin, complex bf16. Every row of such a source carries the label `simulated_reception`.

**What the chain reads.** The feature stream of Sprint 3.3 reads a regular comb that is the same on each of its symbols. The study names one segment of each entry:

| Source | The chain reads | Pilots by symbols | Of the elements of an occasion |
|---|---|---|---|
| `ssb` | The DM-RS of the PBCH on the first and the third symbol of the block, at a step of four over its 240 subcarriers | 60 by 2 | 120 of 398 |
| `pdsch_dmrs` | Both DM-RS symbols on the comb of two | 306 or 1,638 by 2 | All |
| `pdcch_dmrs` | Both symbols of the CORESET on subcarriers 1, 5 and 9 | 72 by 2 | All |
| `pucch_dmrs` | Both symbols on subcarriers 1, 4, 7 and 10 of its block | 4 by 2 | All |
| `csi_rs` | Its one symbol on subcarriers 0, 4 and 8 | 144 or 816 by 1 | All |
| `prs` | The first of its two symbols on the comb of two | 288 or 1,632 by 1 | Half |

The PSS, the SSS, the DM-RS beside the SSS and the second symbol of the PRS are replayed and kept, and the chain does not read them: the second PRS symbol lies on the other offset of its comb, and the two are no one comb. The window is eight occasions without overlap with the window mean removed, as [I-06.5](DOMAIN_MATRIX.md#the-half-step) restored the chain; the Doppler transform is taken at the actual sample times on the grid of the window of record, nine bins of 25 Hz, and the delay view holds 32 bins or as many as the comb holds.

## Files

| File | Contents |
|---|---|
| [src/ocudu_cuda_isac/sensing/sources/further.py](../../src/ocudu_cuda_isac/sensing/sources/further.py) | The source module, standard library only: the sequence of every source a second time, the masks, the record `sensing-source/v1`, the facts of an entry and the refusals. It registers the six sources on import, and the registry of the demonstration is not edited |
| [native/ocudu_adapter/sources/](../../native/ocudu_adapter/sources/) | `source_fixture`, which links the pin: the six generators, the PUCCH reference and its proof, and the self-test. It applies no channel and computes no estimate |
| [src/ocudu_cuda_isac/episodes/further_sources.py](../../src/ocudu_cuda_isac/episodes/further_sources.py) | The evaluator: the bound fixture, the offline replay, the reader of a part, the control, the windows of the chain and the oracle |
| [src/ocudu_cuda_isac/evaluation/further_sources.py](../../src/ocudu_cuda_isac/evaluation/further_sources.py) | The study, the rows of a source and of the chain, the table of the family and their checkers, standard library only |
| [scripts/further_stage.py](../../scripts/further_stage.py) | The job, with its plan, its cost and its stages |
| [experiments/infocom_ws/sources/further.json](../../experiments/infocom_ws/sources/further.json) | The declared study, `ws-further-sources/v1`. It is an input of the plan hash of the job and is not edited once the job has run |
| [tests/integration/further_sources.py](../../tests/integration/further_sources.py) | The driver of the quick check and of the gate |

No accepted module is edited: neither of the demonstration, nor of I-07, nor of the fits. `sources.json` of I-07 has its bytes, and its job reads as it did. The build list of the adapter gains one directory, in four lines.

## Records

| Record | Written by | Holds |
|---|---|---|
| `source-fixture-native/v1` | `source_fixture` | For one source: every occasion of a frame with its transmit grid by hash and the mask that the generator filled, the generator, and for `pucch_dmrs` the proof of the estimator |
| `source-fixture/v1` | The stage `fixture` | The bound fixture: the mask with the two masks it equals, the values with the count that differ from the second implementation, zero, and the largest rounding of the grid, and the proof |
| `further-source-part/v1` | The stage `replay`, one per part | The entries, the occasions, the planes, the four files by hash and the sums of the fidelity |
| `source-row/v1` | The stage `row` | One source at one cell, as I-07 defines the record: the digest of its mask, its band, its pilots, its cadence, its nominal resolution and ambiguity in delay and Doppler, the processor that wrote it, the evidence each stage yields, its eligible counts, the comb that the chain reads, and the controls. A blocked source is a row with its reason |
| `source-chain-row/v1` | The stage `row` | The chain on one source: its window with the acquisition time, its operating point at the target that its validation negatives resolve and at the common target, its counts by noise level and clutter state, its area under the curve against the floor of the chain at `pusch_dmrs`, and the oracle row on the stored channel beside it |
| `source-matrix/v1`, `source-chains/v1` | The job | The twelve rows of the sources and the twenty-four rows of the chain |
| `source-family/v1` | The gate | The eight entries of F3 at one cell, side by side at the common target |

## The job

```bash
make check-i09                                  # static, unit modules, the three builds, the quick job; writes cost.json
git add -A && git commit                        # before the job: the job names the commit that the gate accepts (rule 27)
python scripts/further_stage.py plan            # what the job would run; launches nothing
python scripts/further_stage.py run --cost results/runs/<i09-check run>/further_sources/cost.json
python scripts/further_stage.py status
make accept-i09                                 # reads what the job left
```

The job writes `results/runs/i09-sources-<plan hash>/`. It launches `source_fixture` on the CPU, once for each source at each cell, and nothing else: no receiver and no work on a device.

| Stage | Does | Record |
|---|---|---|
| `fixture`, once a cell | The transmit grid of every occasion of each source. Each is bound: its mask against the source module and the cell profile, its values against the second implementation, and for `pucch_dmrs` the proof | `<cell>/fixture.json` |
| `replay` | The entries of both open groups in parts of 18. For every occasion O1 and O2 on the reference elements, and the fidelity of O2 against the stored channel | `<cell>/<source>/replay.json` |
| `chain` | The windows of both groups through the feature stream, the fit on the training windows, the threshold on the validation negatives, and the oracle on the stored channel | `<cell>/<source>/chain.json` |
| `row` | The row of the source, the row of the chain and the oracle row | `<cell>/<source>/row.json` |

**The order.** The sources are built in the order of the card, `ssb`, `pdsch_dmrs`, `pdcch_dmrs`, `pucch_dmrs`, `csi_rs`, `prs`, each at `demo_20mhz` and then at `ota_100mhz`, so that a day that is lost costs the last source at the second cell and no source whole. `--source` and `--cell` run a part of it. The job can be stopped and started again, and overwrites nothing: an interrupted part is set aside and replayed alone.

**A blocked source.** A source is blocked only where the generator of the pin or the default entry of a cell cannot supply it: the tool refuses the entry, the generator fails, or the bound fixture differs from the cell profile or from the second implementation. Its rows carry the reason that the run showed, and nothing of it is replayed (rule 9).

**The cost.** The quick check replays six training and six validation entries of each set and writes `cost.json` for this host: the occasions of the job times the time of an occasion, plus the time of a fit. The job starts with that file and holds the study by its hash. Below one hour and 50 GB it asks for no approval; above, it asks who approved, `--approved-by NAME`. A whole job keeps about 0.3 GB at `demo_20mhz` and 1.1 GB at `ota_100mhz`: 17 bytes for each pilot of each plane of each occasion. Rule 23 asks runs of two sizes where a job launches a receiver or an estimator for more than minutes: this job launches neither.

## The gate

| Condition | Why it is one |
|---|---|
| The figures and the masks of the card follow from the profiles | The unit vectors of the card |
| The mask of every staged source is one digest of three: the generator of the pin, the source module and the cell profile | A source whose mask differs is refused before anything is replayed |
| The transmit grid of every occasion holds the values of the second implementation, with none that differs | The reference of the least squares is the grid of the pin |
| For `pucch_dmrs`, the DM-RS estimator of the pin's PUCCH receiver returns a channel of one on the unity channel | The card asks the receiver of the pin to prove the reference that the pin does not generate |
| Least squares on a known flat channel recovers it within 0.004 | The unit vector of the card. What remains is the rounding of the stored grid |
| Every occasion of both open groups is replayed, and every part has the hashes that the job bound | The rows count what was replayed |
| One part of each group of each source, formed again from the set, differs on 0 values of O1 and O2 | The archive is what the arithmetic forms |
| In the mode `sources`: 5,760 and 2,304 occasions, 144 validation negatives and nine conditions in each group | The counts of the approved budget of I-03 |
| The rows and the two records pass their checkers, and the seeded faults are refused | |
| The kept rows of `pusch_dmrs` and of `srs` are read where their jobs are on the host | The table of the family |

**Stated and no condition.** The detection of the chain on each source, at its operating point and by noise level; its area under the curve, with the sources under the floor named; the oracle; the fidelity of the least squares; and the table of the family. They are of validation entries and no result, and no accepted run of this study holds a figure for any of them (rule 22). A blocked source is a NOTE with its reason.

**The floor.** The floor of rule 14 is that of the chain at `pusch_dmrs`, an area under the curve of 0.75 on validation entries. A source at which the chain falls under it is reported as that, with its band and its cadence, and is no blocked row: the factor of the family is the source and not the chain.

**The table of the family.** The entries of F3 lie on three sets, `ws_pusch`, `ws_srs` and `ws_sources`, so no two of them share an episode. The gate lays the eight entries of a cell side by side at the common target of 5 alerts of 144: the six of this step from its job, `pusch_dmrs` from the kept job of I-06.5, the row of the window of record on `o2_pilot_ls`, and `srs` from the kept job of I-08, its row of the window of eight occasions. It is no pair of rule 4 and ranks nothing. It is formed by the gate and not by the job, so that a reading of another step's record can be corrected without a second job.

<a id="accepted-run"></a>

## Accepted run

`make accept-i09` passed on `spark-ecf8` on 2026-12-11 at commit `decd5bc`, run `i09-spark-ecf8-20261211T192731Z`, as a build acceptance: 65 PASS, 20 NOTE and no FAIL, 48 unit cases with none skipped, 5 of 5 cases and 24 of 24 checks, hardware gate closed. The job is `results/runs/i09-sources-5a0b0d8f883e1c94`, plan `5a0b0d8f883e1c94`, study `127c068ba1a1ee01`, created at commit `f15ac05` with the two patches of the step applied and not committed. The sets are those of the protocol, `ws_sources_20` at `3d82eafcc9565601` and `ws_sources_100` at `38c927482fba0ca0`. Nothing is graded but the floor of rule 14, and no figure here is a result: every count is of the validation windows on which its threshold was frozen.

| Run | What it did | Time |
|---|---|---|
| `i09-check-spark-ecf8-20261211T191153Z` | Quick check: three rebuilds and the self-test of the tool passed; the driver failed on `study sets`, 5 of 11 checks, a fault of the driver | 34 s |
| `i09-check-spark-ecf8-20261211T192058Z` | Quick check on the corrected driver: the quick job on 6 training and 6 validation entries of each set, 6 of 6 cases, 24 of 24 checks, `cost.json` at 3.7 min and 1.36 GB | Under 1 min 30 s |
| `results/runs/i09-sources-5a0b0d8f883e1c94` | The job: the fixtures of both cells, then replay, chain and row of each source at each cell, in the order of the card | At most 4 min 22 s: started at 19:22:24 UTC, and the first gate was started at 19:26:46. A replay took 16 to 17 s at `demo_20mhz` and 32 to 38 s at `ota_100mhz` for the first two sources |
| `i09-spark-ecf8-20261211T192646Z` | Gate on the uncommitted tree: failed `committed tree` and was stopped by the owner; its directory was removed | Seconds |
| `i09-spark-ecf8-20261211T192731Z` | Gate at commit `decd5bc`: build accepted | 3 min 16 s |

**The sources, as staged.** One occasion per TDD period of 5 ms at every source; a window is eight occasions, 40 ms, with a Doppler bin of 25 Hz. A downlink source is observed through one plane, `pucch_dmrs` on four.

| Source | Slot, symbols | `demo_20mhz`: pilots, band, delay bin, mask | `ota_100mhz`: pilots, band, delay bin, mask | The chain reads |
|---|---|---|---|---|
| `ssb` | 0; 2 to 5 | 398, 20 of 51 blocks, 7.20 MHz, 138.9 ns, `e3c59f24` | 398, 20 of 273 blocks, 7.20 MHz, 138.9 ns, `a24a136b` | The DM-RS of the PBCH on symbols 3 and 5: 60 pilots at step 4 |
| `pdsch_dmrs` | 2; 2 and 11 | 612, 51 blocks, 18.36 MHz, 54.5 ns, `17a5aab9` | 3,276, 273 blocks, 98.28 MHz, 10.2 ns, `50eec22f` | Both symbols: 306 and 1,638 pilots at step 2 |
| `pdcch_dmrs` | 1; 0 and 1 | 144, 24 blocks, 8.64 MHz, 115.7 ns, `896d6eba` | The same entry and the same mask | Both symbols: 72 pilots at step 4 |
| `pucch_dmrs` | 8; 12 and 13 | 8, 1 block, 0.36 MHz, 2,777.8 ns, `03d607f7` | The same entry and the same mask | Both symbols: 4 pilots at step 3 |
| `csi_rs` | 3; 4 | 144, 48 blocks, 17.28 MHz, 57.9 ns, `edb65264` | 816, 272 blocks, 97.92 MHz, 10.2 ns, `c351f237` | Its symbol: 144 and 816 pilots at step 4 |
| `prs` | 4; 2 and 3 | 576, 48 blocks, 17.28 MHz, 57.9 ns, `bbb47f89` | 3,264, 272 blocks, 97.92 MHz, 10.2 ns, `458b945b` | Its first symbol: 288 and 1,632 pilots at step 2 |

**The controls, at each cell.**

| Control | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Sources staged, blocked | 6, 0 | 6, 0 |
| Mask of the generator, of the source module and of the cell profile | One digest for each source | One digest for each source |
| Values of a transmit grid that differ from the second implementation | 0 | 0 |
| DM-RS estimator of the pin's PUCCH receiver on the unity channel | One within 1.1e-08 on 4 ports, alignment 0 s | The same |
| Occasions replayed, of each source | 5,760 of 5,760 training, 2,304 of 2,304 validation | The same |
| Parts with the hashes that the job bound | 42 | 42 |
| Flat channel recovered (tolerance 0.004) | Within 0.0020 for `pucch_dmrs`, the largest; 0.0017 for four sources and 0 for `pdsch_dmrs` | The same figures |
| Formed again by the gate: 12 parts, 13,824 occasions | 0 of 8,782,848 elements differ, O1 and O2 | 0 of 36,541,440 |
| Windows of a source | 720 training, 288 validation, of which 144 target-absent | The same |
| Oracle on the stored channel, every source | 144 of 144 target-present, 0 of 144 target-absent | The same |
| Seeded faults refused | 11 of a row, a record or an entry; a reference of zero power; a changed grid by hash and by value; a changed part | Run once, at the gate |

**The rows of the chain.** Validation entries, the threshold of each row on its own 144 target-absent windows at 5 alerts of 144, which every row raises exactly. Detected of 144, then of 48 at 10, 20 and 30 dB, then the area under the curve.

| Source | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| `ssb` | 86: 11, 29, 46; 0.8517 | 91: 10, 33, 48; 0.8304 |
| `pdsch_dmrs` | 126: 32, 46, 48; 0.9595 | 142: 46, 48, 48; 0.9980 |
| `pdcch_dmrs` | 90: 11, 31, 48; 0.8192 | 93: 11, 34, 48; 0.8603 |
| `pucch_dmrs` | 71: 6, 20, 45; 0.7528 | 67: 4, 17, 46; 0.7819 |
| `csi_rs` | 99: 14, 37, 48; 0.8633 | 128: 32, 48, 48; 0.9642 |
| `prs` | 108: 19, 41, 48; 0.8834 | 135: 39, 48, 48; 0.9839 |

**The table of the family, as the gate formed it.** `source_family.json`: the eight entries of F3 at a cell, each thresholded on its own validation negatives. The entries lie on three sets and share no episode: the table is no pair of rule 4, ranks nothing and pools no two cells.

| Entry | Built in, set | `demo_20mhz`: detected, alerts, area | `ota_100mhz`: detected, alerts, area |
|---|---|---|---|
| `pusch_dmrs` | I-06.5, `ws_pusch` | 144 of 144, 5 of 144, 1.000 | 144 of 144, 5 of 144, 1.000 |
| `srs` | I-08, `ws_srs` | 454 of 512, 17 of 512, 0.962 | 506 of 512, 17 of 512, 0.997 |
| `ssb` | I-09, `ws_sources` | 86 of 144, 5 of 144, 0.852 | 91 of 144, 5 of 144, 0.830 |
| `pdsch_dmrs` | I-09 | 126, 5, 0.959 | 142, 5, 0.998 |
| `pdcch_dmrs` | I-09 | 90, 5, 0.819 | 93, 5, 0.860 |
| `pucch_dmrs` | I-09 | 71, 5, 0.753 | 67, 5, 0.782 |
| `csi_rs` | I-09 | 99, 5, 0.863 | 128, 5, 0.964 |
| `prs` | I-09 | 108, 5, 0.883 | 135, 5, 0.984 |

**The fidelity of the least squares, recorded and no condition.** The error of O2 against the stored channel, in dB, at 10, 20 and 30 dB of the noise convention of a set.

| Source | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| `ssb` | -11.13, -21.00, -31.03 | -11.80, -21.66, -31.68 |
| `pdsch_dmrs` | -14.13, -24.00, -34.01 | -14.31, -24.16, -34.19 |
| `pdcch_dmrs` | -10.70, -20.55, -30.62 | -7.57, -17.40, -27.53 |
| `pucch_dmrs` | -9.66, -19.50, -29.60 | -7.08, -16.93, -26.99 |
| `csi_rs` | -11.07, -20.95, -30.96 | -11.28, -21.15, -31.19 |
| `prs` | -11.07, -20.94, -30.98 | -11.29, -21.14, -31.19 |

**What the rows show, on validation entries.**

1. **Every further source is usable by the chain, and none is blocked.** The pin generates five of the six and receives the sixth, and the default entry of each cell supplies all of them.
2. **The detected count follows the occupied band of the source.** In the order of the band at `demo_20mhz`: 0.36 MHz 71, 7.2 MHz 86, 8.64 MHz 90, 17.28 MHz 99 and 108, 18.36 MHz 126. The order is the same at `ota_100mhz`: 67, 91, 93, 128, 135 and 142.
3. **The bandwidth of the cell is no factor for a source whose band does not grow with it.** `ssb`, `pdcch_dmrs` and `pucch_dmrs` hold the same entry at both cells and detect 86 and 91, 90 and 93, 71 and 67. The three sources that fill the carrier detect 99, 108 and 126 at 51 blocks and 128, 135 and 142 at 273. The two cells lie on two sets, so this is stated side by side and is no pair.
4. **At equal band the count grows with the pilots that the chain reads.** `csi_rs` and `prs` occupy the same 48 and 272 blocks on one symbol; the chain reads 144 and 816 pilots of the first and 288 and 1,632 of the second, and detects 99 and 108, 128 and 135.
5. **The misses are of the noise.** The oracle finds the mover in every target-present window of every source. At 30 dB every source detects 45 to 48 of 48; at 10 dB the six detect 6 to 32 of 48 at `demo_20mhz` and 4 to 46 at `ota_100mhz`.
6. **The floor holds for every source, and for one narrowly.** `pucch_dmrs` at `demo_20mhz` has an area under the curve of 0.7528, where the floor is 0.75. On the 24 windows of the quick job it lay under the floor at both cells, at 0.7413 and 0.6372. A row of the campaign may lie under it, and is then reported as that.

<a id="open-after-the-acceptance"></a>

**Open after the acceptance, each recorded and none a failed check.**

1. **The job ran before the commit.** Its record names `f15ac05`, and the gate ran at `decd5bc` and says so in a `NOTE`. The commit holds 25 files with 5,667 insertions and 8 deletions, which are the counts of the two delivered patches in order. The patch identity was not compared: `git diff f15ac05 decd5bc | git patch-id --stable` against the identity of the two patches on a clean copy of `f15ac05` settles it (rules 27 and 32 of [the testing page](../dev/TESTING.md#the-rules)).
2. **The fidelity of the two narrow sources differs between the cells.** For `pdcch_dmrs` and `pucch_dmrs` the error of O2 against the stored channel is 3.1 and 2.6 dB larger at `ota_100mhz` than at `demo_20mhz`, at every noise level, where the other four sources agree within 0.7 dB. Both sources hold the same entry at both cells. No check reads the figure, the detected counts of the two sources do not follow it, and it is not explained here: what it is measured against, the noise convention of the two sets on a band of 24 blocks and of one, is read in the records before a sentence is written about it.
3. **The window of `srs` in the table of the family has 512 negatives and the others 144.** The common target is 5 of 144 in exact arithmetic, 17 of 512: the table states both denominators and compares no two rows.
4. **The six sources share the episodes of one set at a cell.** Their rows may be paired with each other by episode, where no row of this step may be paired with `pusch_dmrs` or `srs`. No such pair is formed here: whether the reduction of I-17 forms one is the owner's to decide before the freeze of I-15.

<a id="what-the-paper-can-state"></a>

## What the paper can state

- **As method, now.** The pilot ablation covers eight 3GPP reference signals at two cells, six of them beyond UL DM-RS and SRS. Each transmit grid of the six is written by the generator of the pinned DeepSig-OCUDU receiver and held against a second implementation with no value that differs; the PUCCH reference is proven by the pin's own estimator. An occasion is the stored channel of a traced set times that grid plus the noise of the set, stored as the grid of the receiver stores a value, with least squares on the reference. One chain, the delay-Doppler chain of this project with the window mean removed over eight occasions, is fitted for each source on training windows and thresholded on its own target-absent validation windows at one target. A downlink source is a simulated reception at the position of the UE through one plane.
- **On held-out entries, once they confirm it.** That the detection of one chain at a fixed window follows the occupied band of the pilot and not the bandwidth of the carrier; that a pilot of the control channel or of the synchronization block, 7 to 9 MHz, detects at 30 dB and loses most targets at 10 dB; that the pilots which fill the carrier detect more at 100 MHz; and the count of each source by noise level.
- **Not stated.** A ranking of the sources against `pusch_dmrs` or `srs`, which lie on other sets. A latency, a deadline or a cost of any source. That a UE received anything, or that a processor of the receiver executed on an occasion of the six. An accuracy in range or velocity. Anything of a scheduled source, of its decode, of PUCCH format 1, or of two sources fused. Anything over the air. A cause for a miss beyond the noise level and the band.

## Readings of the card, to confirm

**Not confirmed with the acceptance of 2026-12-11.** The step was accepted on its gate, and the owner said nothing of these readings: they stay open until the freeze of I-15.

The study lists fourteen in `readings`. The ones that decide what a row can show:

1. **One receive plane is array element 0 of the stored channel**, by reciprocity, with the noise of that plane. The card does not say which plane.
2. **The reference of the least squares is the stored grid of the pin**, complex bf16, and the second implementation is held against it by value. A receiver that divided by the unrounded sequence would differ by the rounding of the grid: a stored element lies at most 1.1e-4 from its sequence value where its magnitude is one, and 1.7e-3 for the DM-RS of PDSCH, of magnitude 1.41, as the fixture records.
3. **O1 is the received grid on the reference elements** and on no other element of its symbols, as the card of Sprint 6.9 states it. A part keeps what the least squares read and no more.
4. **The chain reads one comb of each source.** Of the SSB the DM-RS of the PBCH on two symbols, and of the PRS its first symbol. A chain that reads the PSS and the SSS, or the two PRS symbols as one comb of step one, needs a stream that takes two combs, which is the twin's.
5. **The proof of the PUCCH reference is the DM-RS estimator of format 2**, with a tolerance of 0.02 on the channel and one sample of the largest FFT on its time alignment. The host build returned one exactly and an alignment of zero.
6. **`paired_with` of a planned cell names the control entry**, as I-01 wrote it. The two rows lie on different sets, so the reduction of I-17 states them side by side and resamples nothing over episodes of both.
7. **Six cells were added to the draft**, `f3-100-<source>`: I-01 had planned the six further sources at `demo_20mhz` alone, and the answers of 2026-12-09 widened every family to both cells. The cell list holds 195 cells.
8. **The protocol draft gains no slot for the twelve heads.** I-08 added none for its heads either: `registry.json` of the job holds them by hash for I-15.

## What a development host showed, and what it could not

**Showed.** `source_fixture` compiled without a warning and linked against the libraries of the pinned source, built for the host alone, once with the assertions of the pin off and once at their paranoid level: its self-test passed 42 of 42 checks in both. For the default entry of every source at both cells, in both slots of a frame, the mask of the generator, of the source module and of the cell profile are one digest, and the grid of the generator holds the values of the second implementation with none that differs, 24 grids in all. The PUCCH estimator of the pin returned a channel of one on four ports and failed the proof for a reference of another identity. The job, the quick check and the gate then ran with that tool on sets of the tracer double of I-03: every stage of every source at both cells, 12 rows and 24 chain rows, one part of each group formed again with 0 values that differ in 1,015,040 elements at `ota_100mhz`, and the double of the tool gives the rows that the tool gives. On a larger stand-in, 10 training and 4 validation trajectories, the job ran in its own mode and the gate passed every check but the count of conditions, which a stand-in of that size cannot hold. 36 unit cases with none skipped; `static` passes, and the driver resolves with `--plan` in both modes.

**Could not show.** The link of the tool inside the adapter build, on the import of the accepted OCUDU build and on aarch64. The reading of the traced sets from a disk, 150 GB of them, and every time. Every figure of the sets: which sources the chain detects on, and which fall under the floor. On the tracer double a source at `ota_100mhz` fell under the floor, which says nothing of the room. The kept jobs of I-06.5 and of I-08 are not on a development host: the reader of their rows was run on stand-ins in the shape of their records.

## Left to the twin

The same sources scheduled by the DU with their executed processors and decode outcomes, the fusion of sources, the downlink through the channel broker, PUCCH format 1 with its detector, a stream that reads two combs of one occasion, and a model of the grid of a UE (DT-10, OTA-03).
