# Cell profile: the cell as a registered axis

Implementation index I-02 of the [workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-02), a pass of Sprint 6.14 (`cell_profiles`), makes the cell an entry of the [ablation axes](../architecture/ABLATIONS.md) with a record of its own. `src/ocudu_cuda_isac/episodes/cell.py` validates the record `cell-profile/v1` and derives every number that a grant, an episode set and a plan of the cell must reproduce. It is of the standard library: no device, no build and no simulator.

Accepted on 2026-12-10 as a build acceptance: `make accept-i02` passed on `spark-ecf8` at commit `51aebbf`, run `i02-spark-ecf8-20261210T004933Z`. [Accepted run](#accepted-run)

## Run it

```bash
# Unit gate: no OCUDU build, no Sionna, no NumPy needed
python tests/unit/test_cell_profiles.py -v
python tests/unit/test_cell_profiles_driver.py -v

# What follows from a profile, and the keys in which the two cells differ
PYTHONPATH=src python -m ocudu_cuda_isac.episodes.cell check
PYTHONPATH=src python -m ocudu_cuda_isac.episodes.cell show ota_100mhz

# The plan of the hardware gate: resolves every input by its hash and launches nothing
python tests/integration/cell_profiles.py --config configs/integration/cell_profiles.json --plan

# On the Spark: the quick check beside the gate, then the gate
make check-i02
make accept-i02
```

## The two cells

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Record | `configs/cells/demo_20mhz.json`, status `frozen_demonstration` | `configs/cells/ota_100mhz.json`, status `study` |
| Carrier | 51 blocks at 30 kHz, 3.5 GHz, 1,024-point FFT, 30.72 MS/s | 273 blocks at 30 kHz, 3.5 GHz, 4,096-point FFT, 122.88 MS/s |
| Subcarriers, occupied band | 612, 18.36 MHz | 3,276, 98.28 MHz |
| Nominal delay bin | 54.5 ns | 10.2 ns |
| Pilots per DM-RS symbol and port | 306 | 1,638 |
| Unambiguous delay of the comb | 16.67 us | 16.67 us |
| Estimate of the receiver, two DM-RS symbols | 4,896 values, 19,584 bytes in FP16 | 26,208 values, 104,832 bytes in FP16 |
| Stored grid, four RX | 137,088 bytes | 733,824 bytes |
| One window of three slots | 14,688 estimates | 78,624 estimates |
| One opportunity of a stored pair | 822,528 bytes | 4,402,944 bytes, 5.35 times as many |
| Base grant | `configs/grants/demo_51prb_4rx.json`, frozen | `configs/grants/ota_273prb_4rx.json`, 52,224 bits |

The two profiles differ in `carrier.grid_size_rb`, `carrier.fft_size` and `carrier.channel_bandwidth_mhz` and in nothing else of the carrier, the TDD pattern `DDDDDDSUUU`, the array of four RX at half a wavelength and the PUSCH layout: one layer, MCS 10, DM-RS type 1 on symbols 2 and 11. Bandwidth is the one factor between them. The entry of `ota_100mhz` with three DM-RS symbols is the twin's (DT-06): it is registered beside this default and edits no default.

The profile of `demo_20mhz` is a new record beside the grant record and the episode set that define that cell. Those are frozen, and the unit gate compares their bytes with the baseline of the demonstration.

## The record: `cell-profile/v1`

| Field | Holds |
|---|---|
| `cell`, `title`, `status` | An entry of the axis `cell`. The status is `frozen_demonstration` or `study`. |
| `carrier` | `scs_khz`, `cyclic_prefix`, `grid_size_rb`, `carrier_hz`, `n_cell_id`, `fft_size`, `channel_bandwidth_mhz`. The FFT size is the smallest that holds the occupied subcarriers, so the sample rate follows from the record. |
| `tdd` | The pattern and its uplink slots. |
| `antennas` | `rx_ports`, `rx_spacing_wavelengths`, `tx_ports`, `layers`. |
| `pusch` | The layout of the default grant: MCS, mapping type, symbols and the DM-RS configuration. |
| `sources` | The default entry of every source of the axis `source`, as below. |

**A profile does not change once an episode set is traced against it.** It therefore lists no grant and no set. The direction is the other one, as the next section says. The draft of protocol W holds the SHA-256 of each profile file in `cell_profiles`, and the freeze of I-15 seals it.

## How a record names its cell

| Record | Names its cell by |
|---|---|
| A record of the study: a plan, an engine manifest, a planned cell | Its key `cell`, or `cell_profile` |
| A grant record, `pusch-grant/v1` | Its carrier: numerology, block count and carrier frequency. The frozen record carries no further key and gains none |
| An episode entry and an episode set | Their grant |
| An artifact, a plan and an engine of the demonstration | The pilot support of the windows they read: `input.spec.support`, `support` or `input.support`, on the comb or on every subcarrier |

`cell.require(cell, record, what)` refuses a record on another cell than the one it was made for, and the refusal names both: *the artifact cusense-o3 was made for the cell demo_20mhz and is offered to the cell ota_100mhz*. A record that names no cell is refused. `cell.default_grant(profile, grant)` says in which properties a grant of a cell departs from the layout of its profile: the base grant of a cell departs in none.

## The default entry of every source

Each entry holds its slot in the TDD period, its band in blocks, its reference elements as segments `[symbols, first subcarrier, count, step]` in carrier coordinates, its cadence, the processor of the pin and the fields that processor's configuration structure is called with. I-07 and I-09 build their sources against these entries, and the mask that a generator writes must equal the segments, element for element. Every source has one occasion per TDD period of 5 ms, 200 per second, so that slow time is sampled uniformly.

| Source | Slot | Symbols | Band, blocks | Elements | Pilots per occasion, 20 / 100 MHz | Processor of the pin |
|---|---|---|---|---|---|---|
| `pusch_dmrs` | 7, 8, 9 | 2, 11 | All | Every second subcarrier | 612 / 3,276 | The PUSCH processor |
| `pucch_dmrs` | 8 | 12, 13 | 1 | Subcarriers 1, 4, 7 and 10: format 2 | 8 / 8 | `dmrs_pucch_estimator`, an estimator and no generator |
| `pdsch_dmrs` | 2 | 2, 11 | All | The comb of PUSCH | 612 / 3,276 | `dmrs_pdsch_processor` |
| `pdcch_dmrs` | 1 | 0, 1 | 24 | Subcarriers 1, 5 and 9 of each block | 144 / 144 | `dmrs_pdcch_processor` |
| `srs` | 7 | 13 | 48 / 272 | Comb 2 from the first block | 288 / 1,632 | `srs_estimator` |
| `csi_rs` | 3 | 4 | 48 / 272 | Subcarriers 0, 4 and 8: row 1, density 3 | 144 / 816 | `nzp_csi_rs_generator` |
| `prs` | 4 | 2, 3 | 48 / 272 | Comb 2, offsets 0 and 1 | 576 / 3,264 | `prs_generator` |
| `ssb` | 0 | 2 to 5 | 20, in the middle | PSS, SSS and the DM-RS of the PBCH with v = 1 | 398 / 398 | `ssb_processor` |

The default SRS entry is the one the card of Sprint 6.9 states: one port and one symbol per occasion, comb 2, the full sounding band (B_SRS 0) from the first block, no hopping, C_SRS 12 at `demo_20mhz` and C_SRS 61 at `ota_100mhz`. That is 48 blocks with 288 pilots and a Zadoff-Chu length of 283 on 17.28 MHz, and 272 blocks with 1,632 pilots and a length of 1,627 on 97.92 MHz. An entry that departs from it is accepted as an entry and refused as the input of the unmodified baseline, with the reason: `cell.srs_baseline_refusal`.

The validator refuses a source in a slot of the wrong direction, a segment that leaves its band or the grid, a pilot named twice and two sources that claim one element of a slot.

**Decided with this step, to confirm before I-03 traces a set.** The card fixes the SRS entry. The other entries are choices of this step, each on what the pin generates or schedules by default: where the SSB lies, the CORESET of 24 blocks with every resource element group occupied, PUCCH format 2 on one block as the scheduler of the pin builds it, CSI-RS on row 1 and PRS on comb 2 over two symbols, both on the widest band in multiples of four blocks. A change of any entry changes the hash of the profile, and it is free until a set is traced against the profile.

## The hardware gate

`tests/integration/cell_profiles.py` writes no stage of its own. It runs the accepted driver of each sprint as a process, on a configuration that it writes for the new cell from the profile, from the grant records and from what the stage before it stored, all inside one directory of its run:

| Case | Runs | Shows |
|---|---|---|
| `realize` | Sprint 2.1, `grant_fixture` | Each grant of the cell through the fixture adapter and through Sionna NR: both transmit references |
| `trace` | Sprint 2.2, `episode_pair` | The grant of every uplink slot, one reference pair and a smoke set, against the analytic model |
| `decode` | Sprint 2.3 and 2.4 | The channel application, then every grid on the host path and on the resident CUDA path, through unity first |
| `parity` | Sprint 3.1 and 5.2 | The stages O2 and O3 exported, and the three parity classes with the tolerances declared for the cell |
| `table2` | The pinned PUSCH test | The Table II row at 100 MHz, one layer: correctness graded, the service times recorded beside the paper |

Two things of a stage configuration cannot be known before the stages before it ran, and the driver takes both from the stage that stored them: the grid gain of the stored pair, and the LDPC iteration count of each host loopback of Sprint 2.1. The driver of Sprint 2.4 holds every unity decode of the host path to one count, 1, which is what the loopbacks of the demonstration grants recorded. The Table II grant at 273 blocks decodes correctly on both paths in 2 iterations, in its loopback, through unity and in the pinned test alike (quick check `i02-check-spark-ecf8-20261210T001833Z`). A shipped grant whose loopback recorded another count than the accepted one is therefore left out of the unity case of Sprint 2.4, with a NOTE and its count in `cell_profiles.json`: its host decode is the loopback, and the Table II row decodes its workload on both paths. The accepted value is not moved. **A ring record of the new cell is larger than the consumer's default.** The accepted drivers start the consumer `obs_tail` without `--record-bytes`, so it holds a record in 32,768 bytes. A record of `demo_20mhz` is 20,492 bytes and one of `ota_100mhz` 108,404: a header of 256, a host block of 40, 3,276 bytes of validity bits and a payload of 104,832. The stage that reads a ring, Sprint 5.2, is therefore run through `tests/integration/cell_stage.py`, which loads the accepted driver as it is and gives every native consumer `--record-bytes 131072`. Every later step that starts `obs_tail` at this cell names that size.

The grants and the episodes of the demonstration are not replayed, and no deployment is launched.

**The tolerances of the parity are declared for this cell.** `scripts/estimate_study.py --blocks 273 --seeds 12` runs the CPU model of the receiver's estimate on 1,200 calibration channels of 273 blocks. The filter of the receiver spans 15 pilots, so what an in-place order changes is local: the largest in-place deviation is 0.21 of the bound it is held to. The values of Sprint 5.2 are therefore declared again, with that study in the configuration.

**Accept.** `cell_profiles.json` in the run: both profiles with their hashes and what follows from them, the grant records, each stage with its grade, the executed paths of the decodes, the parity classes, the storage a set needs and the Table II row. Where a stage does not close at the cell, the record has the status `blocked`, says which path executed and why, and lists what of the paper waits for the repair. `--through <stage>` stops a run by hand after one stage for a first look: such a run is partial and closes nothing.

## Accepted run

`make accept-i02` on `spark-ecf8`, 2026-12-10, commit `51aebbf`, run `i02-spark-ecf8-20261210T004933Z`: BUILD ACCEPTED in 4 min 47 s, with 52 unit cases, 11 of 11 cases and 30 of 30 checks of the driver, hardware gate closed. Nothing is graded.

| Stage at `ota_100mhz` | Cases | Checks | Time | Shows |
|---|---|---|---|---|
| Sprint 2.1, `grant_fixture` | 3 of 3 | 38 of 38 | 6 s | Three grants, both transmit references |
| Sprint 2.2, `episode_pair` | 4 of 4 | 26 of 26 | 13 s | The grant of six slots, the reference pair and the smoke set, on the CPU variant |
| Sprint 2.3, `grid_apply` | 5 of 5 | 25 of 25 | 8 s | 48 grids of 733,824 stored bytes |
| Sprint 2.4, `replay_pusch` | 8 of 8 | 35 of 35 | 71 s | 254 of 254 decodes: 127 host, 127 resident, no fallback |
| Sprint 3.1, `pilot_ls` | 9 of 9 | 23 of 23 | 60 s | The stage O2, 104,832 bytes a record |
| Sprint 5.2, `native_estimate` | 10 of 10 | 44 of 44 | 121 s | The stage O3 at 273 blocks, the three parity classes and the timed rings |

| Parity class | Estimates | Samples on the pilot support | NMSE | Largest deviation |
|---|---|---|---|---|
| Flat | 7 of 7 | 78,648 | 0 | 0 FP16 spacings |
| Varying | 24 of 24 | 314,496 | 5.72e-10, bound 1e-6 | 1 FP16 spacing |
| Noisy | 48 of 48 | 628,992 | 4.30e-9; the largest of one estimate 1.53e-8 against 9.83e-5 | 4 FP16 spacings |

| Recorded, not graded, on a host that is not tuned | Here | Beside it |
|---|---|---|
| PUSCH service time, host path, 273 blocks on four RX, 122 decodes | 1,027 us mean, 942 us median | |
| PUSCH service time, resident path, the same decodes | 230 us mean, 228 us median | |
| Table II row, 100 MHz one layer, CPU mean | 964.8 us | 980.3 us in the paper |
| Table II row, GPU mean | 296.3 us | 245.2 us in the paper |
| Table II row, speedup | 3.26x | 4.0x in the paper |
| Stored pair, bytes per opportunity | 4,402,960 | 5.35 times `demo_20mhz` |
| Smoke set, bytes per opportunity with its manifests | 4,409,342 | The budget of I-03 is written from it |

Two quick checks failed before this run, each on one check, and both corrections are in the sections above: the grant of the Table II workload is left out of the unity case of Sprint 2.4, and Sprint 5.2 is run through the launcher that names the record size of the ring. On a unity channel the resident path reports an SINR of 60.00 dB where the host path reports 96.99 and 103.01 dB. Sprint 2.4 grades the host value alone: the difference is recorded and not explained here.
