# Sensing sources beyond PUSCH DM-RS: SRS, staged

Implementation index I-07 of the [workshop paper plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-07), a lean pass of [Sprint 6.9](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-9), selector `channel_sources`. **Built on 2026-12-11 and not yet accepted: the quick check, the job and the gate are run on the Spark.** This page holds the design, the records, the job and the gate of the source `srs`. I-09 adds the six further sources under the same records.

**What the step answers.** What a sensing chain can be given of an SRS occasion at each cell, by which processor, and in what number: the row `srs` of `source_matrix.json`. It fits no chain and grades nothing. I-08 fits the chain of this project on these occasions after it has frozen the arm `at_point` of the released SRS chain.

## Read at the pin before the first line

Each of these was read in the file that uses it, in the pinned DeepSig-OCUDU source, and the unit vectors below were then run against that source on its host path.

| Fact | Where | What follows here |
|---|---|---|
| The pin receives SRS and holds no SRS transmitter or mapper | `lib/phy/upper/signal_processors/srs/` holds an estimator and a validator | The fixture writes the transmit grid itself: the sequence of the pin's low-PAPR generator on the comb that `get_srs_information` of the pin derives, at unit amplitude |
| `get_srs_information` asserts that neither the band nor the sequence hops | `lib/ran/srs/srs_information.cpp` | An entry that hops is accepted as an entry and builds no record: the estimator of the pin does not execute it |
| The estimator returns one wideband coefficient for each port pair, an EPRE, an RSRP, a noise variance and a time alignment | `srs_estimator_result.h`, on both paths | The stage `o3_executed` of an occasion is those numbers. It holds no estimate per subcarrier |
| Each coefficient is divided by the larger of the noise deviation and one hundredth of the root of the summed coefficient power | `srs_estimator_generic_impl.cpp`, and the same line in `lib/phy/cuda/src/srs_estimator.cu` | A coefficient is a ratio to noise, capped at 40 dB. The RSRP and the noise variance of the same result give the deviation back, and with it the coefficient in the unit of the grid |
| The "noise" of the estimator is what a flat channel does not explain | The residual against `coefficient * sequence` after the time alignment is removed | In a room it holds the frequency selectivity of the channel. It is no measurement of the noise of a set |
| With the mode `auto` and a grid in host memory the CUDA path is used only from 4,096 observed pilots on | `srs_estimator_cuda_impl.cpp`, `OCUDU_SRS_ACCELERATION_MIN_PILOT_RE` | The default entry of `demo_20mhz` has 4 x 288 = 1,152 and would be estimated on the host. The step creates its device estimator with the mode `enabled` |
| With the mode `enabled` the factory creates the forced device path: an estimate that the device does not produce is returned empty and counted as dropped, and is not estimated on the host | `srs_estimator_factory.cpp`, `estimate_without_gpu` | The backend of a row is named by the mode its estimator was created with, and a dropped estimate is told from a produced one by its EPRE, without a private header of the pin |
| The CUDA estimator takes a sequence of at most 1,632 elements, four receive ports and a DFT of 4,096 | `lib/phy/cuda/include/srs_estimator.h` | The default entry of `ota_100mhz`, 1,632 pilots, is the largest it takes |
| The variables `OCUDU_SRS_ACCELERATION*` change which path executes and how the time alignment is searched | `srs_estimator_factory.cpp`, `srs_estimator_cuda_impl.cpp` | `srs_stage` refuses to run with one of them set, and the job removes them from the environment of the tool |
| A delay of +100 ns is reported as a time alignment of +100 ns | The self-test of `srs_stage`, on the host path | The sign of the executed time alignment is that of a delay |

## What an occasion yields

One occasion of the default entry is one symbol of one slot: symbol 13 of slot 7 of every TDD period, comb 2 from subcarrier 0, group 1 of the low-PAPR sequences, no cyclic shift, one transmit port and four receive ports.

| Cell | Sounding band | Pilots | Zadoff-Chu length | Band | Nominal delay bin | Stored grid of the symbol | Comb |
|---|---|---|---|---|---|---|---|
| `demo_20mhz` | 48 of 51 blocks (C_SRS 12) | 288 | 283 | 17.28 MHz | 57.9 ns | 9,792 bytes | 9,216 bytes |
| `ota_100mhz` | 272 of 273 blocks (C_SRS 61) | 1,632 | 1,627 | 97.92 MHz | 10.2 ns | 52,416 bytes | 52,224 bytes |

At both cells the comb gives an unambiguous delay of 16.67 us, one occasion per period of 5 ms is 200 occasions per second, and at 3.5 GHz the rate of change of a path length is unambiguous within 8.57 m/s either way. A path that shortens by 1 m/s has a Doppler of +11.67 Hz.

| Stage | What it is for an SRS occasion | File of a run |
|---|---|---|
| `o1_grid` | The grid of the SRS symbol as the receiver stores it, complex bf16, on every receive port over the whole carrier, read back through the reader of the grid before an estimator touches it | `o1_symbol.c64`, complex64 `[occasion, rx_port, srs_symbol, subcarrier]` |
| `o2_pilot_ls` | `H = Y conj(X) / \|X\|^2` on the comb of that stored grid, with the reference of the source record, in the order of arithmetic of the observer of Sprint 3.1 | `o2_comb.c64`, complex64 `[occasion, rx_port, srs_symbol, pilot]`, with `o2_valid.u8` |
| `o3_executed` | What `srs_estimator::estimate` of the pin returns, for each backend | `estimates.jsonl`, one line per occasion |

Every stage is in the unit of the grid, `g H`, as the stages of [the stage matrix](DOMAIN_MATRIX.md) are. The executed stage is in that unit once its coefficients are multiplied by the noise deviation: `noise_deviation` in `srs_core` and in the evaluator.

**What the executed stage is.** The estimator removes the phase of its time alignment across the comb and takes the mean: `c[rx] = mean over n of H[rx, n] exp(j (n p + p k0 / K))` with `p = 2 pi TA scs K`, `K` the comb and `k0` its first subcarrier. The gate holds the host estimator to that relation on every occasion, within the declared tolerance of 0.02 of the largest coefficient. The executed stage is therefore four numbers of the comb, and a delay-Doppler chain reads `o1_grid` or `o2_pilot_ls`.

## Files

| File | Contents |
|---|---|
| [src/ocudu_cuda_isac/sensing/sources/srs.py](../../src/ocudu_cuda_isac/sensing/sources/srs.py) | The source module, standard library only: what the pin derives of a resource, the sequence, the mask, the record `sensing-source/v1`, the facts of an entry and the refusals. It registers itself on import, and the registry of the demonstration is not edited |
| [native/ocudu_adapter/srs/](../../native/ocudu_adapter/srs/) | `srs_core`, host-free: the same derivation a second time, the least squares, the noise deviation and the verdict of the unity channel, with nine unit cases. `srs_stage`, which links the pin: the fixture, the staged run and the self-test |
| [src/ocudu_cuda_isac/episodes/channel_sources.py](../../src/ocudu_cuda_isac/episodes/channel_sources.py) | The evaluator: the bound fixture, the two plans, the reader of a run, the offline control, the evidence and the fidelity |
| [src/ocudu_cuda_isac/evaluation/channel_sources.py](../../src/ocudu_cuda_isac/evaluation/channel_sources.py) | The study, the rows and the matrix with their checker, standard library only |
| [scripts/source_stage.py](../../scripts/source_stage.py) | The job, with its plan, its cost and its three stages |
| [experiments/infocom_ws/sources/sources.json](../../experiments/infocom_ws/sources/sources.json) | The declared study, `ws-sources/v1`. It is an input of the plan hash of the job and is not edited once the job has run |
| [tests/integration/channel_sources.py](../../tests/integration/channel_sources.py) | The driver of the quick check and of the gate |

## Records

| Record | Written by | Holds |
|---|---|---|
| `sensing-source/v1` | The source module | The mask and the reference of an occasion, as the demonstration defines the record. The digest of the mask that the pin's mapping wrote is carried by the record that binds it, below, because the record of the demonstration takes no further field |
| `source-fixture/v1` | The stage `fixture` | The transmit grid by hash, as the tool wrote it and as the channel application reads it; the mask with its digest and the two masks it equals; the sequence with its largest difference to the source module; the unity channel on each backend |
| `srs-stage-plan/v1` | The stage `replay`, one per run | The channel plan by hash, the source record by hash, the carrier, the configuration, the receive ports, the backends and the tolerance of the sequence. The channel plan is a `grid-apply-plan/v1` of [Sprint 2.3](GRID_APPLY.md) whose one grant is the occasion |
| `srs-stage-native/v1` | `srs_stage` | The hashes of the plans and of the four files, the counts of each backend with its acceleration mode, the times of its calls, and the files that the channel application verified |
| `source-row/v1` | The stage `row` | One source at one cell: the mask, the band, the cadence, the processor with its backend, the evidence each stage yields, the eligible counts with the target they resolve, the entries beside the default, and the controls |
| `source-matrix/v1` | The job | The rows of one step |

**The entries beside the default.** The study registers four beside the default entry of each cell: a band that starts at the second block, a second occasion in a period, group hopping of the sequence, and frequency hopping. Each is accepted as an entry, and each states whether the estimator of the pin executes it and why the unmodified baseline cannot read it. None is replayed: the further SRS entries are the twin's (DT-10).

## The job

```bash
make check-i07                                  # static, unit modules, the three builds, the quick job; writes cost.json
python scripts/source_stage.py plan             # what the job would run; launches nothing
python scripts/source_stage.py run --cost results/runs/<i07-check run>/channel_sources/cost.json
python scripts/source_stage.py status
make accept-i07                                 # reads what the job left
```

The job writes `results/runs/i07-sources-<plan hash>/`, and for each cell three records, each of which ends a stage that is never run twice:

| Stage | Does | Record |
|---|---|---|
| `fixture` | `srs_stage --fixture --cuda` writes the grid of an occasion and runs the unity channel on the host and on the device. The evaluator binds it: the derivation, the mask by element and by digest against the source module and the cell profile, the sequence pilot for pilot within 1e-6 | `fixture.json` |
| `replay` | The entries of both open groups in runs of one grid gain, 24 entries each. For every run the two plans, `srs_stage --plan`, every hash again, the offline control of O1 and O2 on every occasion, and the evidence of each backend | `replay.json`, and `replay/<run>/` with the archives |
| `row` | The windows of eight occasions and the intervals of 32, cut from what was replayed, and the row | `source_row.json` |

It reads training and validation entries only, holds the host by rule G5 while it launches, removes the variables `OCUDU_SRS_ACCELERATION*` from the environment of the tool, can be stopped and started again, and overwrites nothing: a run that was interrupted is set aside and replayed alone.

**The cost.** The quick check replays six training and six validation entries of each set in runs of two and of four entries, so that a line through the runs separates what a run costs once from what an occasion costs ([rule 23](../dev/TESTING.md)). It writes `cost.json` for this host, and the job starts with that file. Below one hour and 50 GB the job asks for no recorded approval, as the job of I-06.5 did; above, it asks for `python scripts/source_stage.py approve --cost FILE --by NAME`. The archives of a whole job are about 2.1 GB of stored grids and 1.0 GB of comb at `ota_100mhz`, and a fifth of that at `demo_20mhz`.

## The gate

| Condition | Why it is one |
|---|---|
| The mask is one digest of three: the mapping of the pin, the source module and the segments of the cell profile | A source whose mask differs is refused before anything is replayed |
| The sequence of the pin's generator equals that of the source module within 1e-6, and the transmit grid holds it on the mask and zero elsewhere | I-08 compares the same sequence with the one that the SDK builds |
| On the unity channel every backend reports a time alignment of zero within its resolution and equal coefficients on the four ports | The unit vector of the card |
| Every occasion of both open groups is estimated on the backend `cuda`, with none dropped | The card stages the source on the CUDA estimator |
| O1 and O2, formed again offline from the stored H, X and W, differ on 0 elements | What the estimator executed on is what the accepted arithmetic forms |
| The wideband coefficient of the host estimator is the mean of the least squares after its time alignment, within 0.02 | It states what the executed stage is, and was held against the pinned source before delivery |
| In the mode `sources`: 512 target-absent validation windows and 128 intervals, and nine conditions in each group | The counts of the approved budget of I-03 |

**Stated and no condition.** How far the device path lies from the host path, by the quantities of the pin's own comparison of the two, with the tolerances that the pin declares for it at 45 dB on a flat channel; the same wideband relation on the device path; the least squares against the stored channel by noise level; and the time of a staged call of the estimator. No accepted run of this study holds a figure for any of them, so none is an expectation of the gate ([rule 22](../dev/TESTING.md)). The time of a call is that of one process without a schedule and without a second client: it is no latency of a deployment (rule 7 of the study).

**Eligible counts.** The window of this project's chain on SRS is eight occasions without overlap, 40 ms with an acquisition time of 35 ms: 512 validation negatives, which resolve 0.01. The interval of the released chain is the 32 occasions of an episode, 160 ms: 128 validation negatives, which resolve 0.039 and are reported at that target and not ranked beside an arm at 0.01 (rule 2).

## Readings of the card, to confirm

The study lists thirteen in `readings`. The ones that decide what a row can show:

1. **The transmit grid is written by the fixture.** The pin holds no SRS transmitter, so "the pin's own sequence generator" is its low-PAPR generator and the mapping is that of `get_srs_information`.
2. **The SRS occasion is the only signal of the replayed slot.** An entry of an SRS set carries a PUSCH grant that is transmitted by no one (I-03). A scheduled gNB shortens the PUSCH of a slot that holds SRS: that is the twin's.
3. **O2 is computed natively, by the host-free core, and the receiver exports none.** The export of the estimator's own least squares is left to the twin by the card.
4. **The row names the backend `cuda`, with the host estimator beside it on the same grid.** The host backend is the control of the device path and the one whose arithmetic was run before delivery.
5. **The digest of the mask is carried by `source-fixture/v1`**, because `sensing-source/v1` of the demonstration takes exactly its eleven fields and its module is not edited.
6. **No chain is fitted here.** The floor of rule 14 and the counts by noise level and clutter state belong to the rows of I-08.
7. **The cells of the draft are not rewritten.** `f3-20-srs` and `f3-100-srs` name I-07 and I-08 already, and their family is rewritten by I-09.

## What a development host showed, and what it could not

**Showed.** The three unit modules of the step, 73 cases with none skipped, among them the nine cases of `srs_core` built with GCC 13.3 without a warning. `srs_stage` compiled and linked against the SRS libraries of the pinned source, built for the host alone: its self-test passed 13 of 13 checks at both cells, with a delay of 100 ns reported as +100 ns and the gains of a flat channel recovered port by port. The job then ran with that tool on its host path, on small sets of the tracer double of I-03 at both cells: O1 and O2 formed again offline bit for bit on 6,709,248 and 3,342,336 elements at `ota_100mhz`, and the wideband relation within 5.0e-4 at `demo_20mhz` and 7.6e-5 at `ota_100mhz`. The reports of the double of the tool have the keys of the tool at every level. `static` passes, and the driver resolves with `--plan`.

**Could not show.** Anything of the device: that the forced path estimates a grid in host memory at 1,152 observed pilots, that it drops nothing, how far it lies from the host path, and its call times. That the link line which the adapter imports holds the SRS estimator of the pin, which the first rebuild shows. The reading of the traced sets, whose entries were stood in for by the tracer double. Every time.

## Left to the twin, and taken by I-08 and I-09

SRS scheduled by the DU with its executed processor, the export of the estimator's least squares, and every further SRS entry stay with DT-10. I-08 takes the archives of a run by the hashes of `replay.json`, `o2_comb.c64` for the comb and `o1_symbol.c64` for the grid, with the source record for the sequence. I-09 adds its rows under `source-row/v1` and `source-matrix/v1`.
