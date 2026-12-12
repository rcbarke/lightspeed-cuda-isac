# The scheduled gNB of record at both cells

Implementation index [I-11](../dev/DEVELOPMENT_INFOCOM_WS.md#i-11) of the workshop paper, selector `split_profiles`: a lean pass of [Sprint 5.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-4), the monolithic profile at the second cell. No split-8 profile, no radio and no new ingress. Built on 2026-12-12 and not accepted yet: [the state](#state).

The gNB is the one that [Sprint 5.1](DU_GRANTS.md) built and [I-04](DU_SENSING.md) accepted, as it is: `du_gnb`, the monolithic gNB of the split-8 stack, behind the dummy radio unit of the pin, with the stored grid of each granted slot written at the upper-PHY grid. **Its lower PHY does not execute**, and no result of it is a measurement of the lower PHY. The families of execution of the paper, F6, F7 and F8, are reported on it at each cell at which it executed, with their rows on the staged harness beside it ([rule 11](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study)).

This step joins what I-04 and [I-05](GPU_SHARING.md) built and states it at both cells. It adds configuration and Python, and no native file: no arm, no control and no tool is written again, and no adapter is rebuilt by its gate.

## What the step adds

| File | What it is |
|---|---|
| `experiments/splits/gnb_monolithic_100.json` | The launch profile `split-profile/v1` at `ota_100mhz`, beside the accepted profile, which is not edited |
| `experiments/splits/grants/du_base_273prb_4rx.json` | The base grant of the declared set at that cell |
| `configs/integration/du_grants_100.json` | The accepted configuration of Sprint 5.1 on the second profile, with the parity tolerances that [I-02](CELL_PROFILE.md) declared for that cell |
| `src/ocudu_cuda_isac/episodes/split_profiles.py` | The reader of the step: a profile at its cell, a grant set at its cell, the sensor of a cell, the windows of a phase, the overlap on the gNB, the label, real time, the census and the two records |
| `tests/integration/split_profiles.py` | The driver, with `configs/integration/split_profiles.json` for the gate and `split_profiles_check.json` for the quick check |
| `experiments/infocom_ws/gates/i11.json` | The gate file: `make check-i11`, `make accept-i11` |
| `tests/unit/test_split_profiles.py`, `tests/unit/test_split_profiles_driver.py` | The unit cases of the card, and the driver on the doubles of Sprint 5.1 |

## The profile at the second cell

`gnb_monolithic_100.json` differs from the accepted profile in its cell and its carrier, and in two keys of what the gNB is told: `channel_bandwidth_MHz`, 100, and `dl_arfcn`, 637212, the downlink ARFCN of the 100 MHz configuration that the pin ships for band 78. The binary, the split, the ingress adapter with its seam, the build options, the test UE, the acceleration mode, the log levels and the timing label are those of the accepted profile, and the reader refuses a profile that names another.

| | `demo_20mhz` | `ota_100mhz` |
|---|---|---|
| Carrier | 51 blocks, 20 MHz | 273 blocks, 100 MHz |
| Allocation `inner` | blocks 10 to 33, 576 bytes | blocks 10 to 137, 3,072 bytes |
| Allocation `wide` | blocks 10 to 41, 768 bytes | blocks 10 to 257, 5,889 bytes |
| Share of the frame that a record of `wide` covers | 0.627 | 0.908 |
| Sensor beside the gNB | The engine of the accepted Sprint 3.6 run, as in I-04 and I-05 | The deployed chain of [I-06](DOMAIN_MATRIX.md) at this cell, from its kept job, by the hashes of the protocol draft |

The declared set is generated a second time, at that cell, by the tools of Sprint 5.1: twelve members, the slots 7, 8, 9, 17, 18 and 19 by the two allocations, at index 10 of the table `qam64`, each a legal grant of whole bytes whose transport block the MAC of the DU takes nothing from. The allocation `wide` covers more than the valid share of 0.9 that the model of the sensor asks of a window, so a window of it is scored by the engine and is not answered as `invalid`, as every window of `demo_20mhz` is. It stays a measured load: the label is the same.

**Three rules hold before a launch.**

1. *The rule of Sprint 5.1, as it is.* The scheduler is held to the region of one allocation by `start_rb` and `end_rb` alone. A region under which the scheduler of the pin would issue no member, as two equal values of `min_rb_size` and `max_rb_size` make one, is refused by `du_grants.check_profile`, which this step calls and does not change.
2. *A profile is launched at the cell it names.* `split_profiles.check_at_cell` compares the carrier of a profile with the registered cell, `configs/cells/<cell>.json`: the blocks, the bandwidth, the receive ports and the uplink slots of a frame. A profile that is offered another cell is refused with both names.
3. *A declared set is launched at the cell it was generated at.* `split_profiles.check_grant_set` reads what a generated set says of itself, `grant_set.json`, and refuses a profile of `ota_100mhz` that is offered the set of `demo_20mhz` with both names. One run of the driver holds the sets of both cells, and a gNB that is fed the grids of the other cell would decode nothing without a word of why.

**Read at the pin, and shown by no run before the first launch.** The PUCCH resources of the pin lie at the two edges of the band by block offsets that do not depend on its width, which leaves blocks 8 to 264 to a PUSCH at 273 blocks, as blocks 8 to 42 at 51. The PRACH of the default configuration takes blocks 8 to 25 of slot 19 with its guard at either width, so the two members of slot 19 are declared and are not issued, as at `demo_20mhz`. A test UE with a full buffer is given the whole region of a launch at either width. Where the scheduler issues other blocks than the profile declares, the case `s51` lists what it issued by slot and shape, and the allocations of the profile follow that list: the file is not frozen.

## What a run launches

At `demo_20mhz` first and then at `ota_100mhz`. Every launch is `du_gnb` on the declared set of its cell, on the allocation `wide`, with the audited tap of Sprint 5.1 off.

| Case | Launches | By |
|---|---|---|
| `<cell> set` | None: the declared set and its stimulus | The cases of Sprint 5.1, loaded as they are |
| `<cell> s51`, at `ota_100mhz` | Four: both allocations with the tap off and on, one through the wrap of the frame number, outside every daemon | The cases of Sprint 5.1: every offered grant once in both record files, the known payloads decoded with the tap off and on, and the three parity classes of Sprint 5.2 on live allocations |
| `<cell> tap_off`, `capture_only`, `concurrent`, `payloads` | Three, with `sense_host` as the second MPS client | The cases of I-04, loaded as they are |
| `<cell> <entry>`, one per entry of `gpu_sharing` | Three per sharing cell: `tap_off`, `capture_only`, `concurrent`, with `sense_overlap` under the overlap setting of the cell | `scripts/run_sharing.py`, receiver `du_gnb`, through `scripts/run_du.py`: neither is edited |
| `<cell> census` | One, with the slot decisions of the scheduler in the log | The same launcher |

The sharing cells are those of the smallest configuration of I-05: `mps_default` under `third-x1`, `first-x1` and `first-x4`, so that each factor is varied alone, and every other entry under `first-x4`, paired with `mps_default` under the same setting. Every sharing cell starts from its own state of the MPS daemon. An entry whose setting does not read back on the sensor's client, or that the release does not offer, is a blocked cell with what the control interface answered, and nothing runs under it: on the Spark that is `mps_static_sm`. The arm `sensor_only` of I-05 has no place beside a DU that publishes its own records and is not launched.

54 launches in the configuration of the gate: 25 at `demo_20mhz` and 29 at `ota_100mhz`, of 3,000 declared grants each, about five seconds, and 6,000 in the launch of a census.

### The windows of a phase on the DU

A frame of the DU holds the uplink slots 7, 8, 9, 17, 18 and 19, and slot 19 is given to a grant outside the set, beside the PRACH. So a window of the phase of the demonstration, `third`, is complete once a frame, in its first burst. A window that ends at the first slot of a burst, `first`, is slots 8, 9 and 17, once a frame, and the window 18, 19, 7 never is. `split_profiles.phase_windows` counts the complete windows of a phase on the ring of the DU, and for the phase `third` it is the census of I-04. The sensor is graded against that count: a window that it submitted and that is none of the complete ones is a fault, and a complete window that it did not submit is counted.

### The overlap on the gNB

The measurement is that of I-05. A submission overlaps where its interval on the device, from its submission to the completion of its engine, intersects the interval of a decode of the gNB, **from the dispatch of the grid of its slot to its result**, `t_dispatch_ns` to `t_complete_ns` of `radio.jsonl`, on the host's monotonic clock. A PUSCH with UCI is decoded without the accelerated path of the receiver, by the receiver's own flag, and is no decode on the device. A grant outside the set that was decoded on the accelerated path is one. A cell is called a contention cell only where its measured overlap is not zero.

### The label

Every line of a sensor beside the gNB carries the label `load_only`: the DU replays the stimulus classes of Sprint 5.1 and no episode. `sense_overlap` calls the first submission of a window in the phase `third` the decision of that window, which it is on the staged harness; beside the gNB the reader relabels every line and keeps the label of the tool beside it, and a detection count refuses each of them.

### Service time and real time

The PUSCH service time of the gNB is the time from the grid of a slot, as the ingress wrote it, to the result of its decode, over the members of the declared set: `t_complete_ns` minus `t_deliver_ns`, as I-04 recorded it. A launch kept real time where no offered grant came after the grid of its slot was handed over and no admitted grant is without a result. A grant without a result is recorded with its row and held to a declared share, as [the section on them](#the-grants-without-a-result) says. Beside the counts stands what the pin said in its own log, at the level of the profile: its warnings and its errors, counted, with the first distinct ones. They decide nothing. Every time is recorded as its distribution with its sample count and none is graded. The arm `tap_off` is launched once in every sharing cell, and the spread of its median over those launches is recorded: a difference between two arms inside that spread states no cost.

<a id="the-grants-without-a-result"></a>
### The grants without a result

An admitted grant that did not end as its stimulus class says is one of two things, and the reader tells them apart from what the launch kept (`grant_events`):

| What the records show | It is | In the gate |
|---|---|---|
| A result came, and it is not the one that the stimulus gives: a known payload with a failed CRC, a CRC failure fixture that decoded, bytes that differ | A fault of a decode | Fails the launch, under every share |
| No decode came before the close of the run was near: `missing` with `no_result` or `not_dispatched`, `canceled` before the tail, or a result that the pin itself marked as discarded | An event of real time | Recorded with the row. Fails the launch where more grants are without a result than `expect.max_unanswered_share` of the admitted grants of the launch allows, by its ceiling |
| `missing` or `canceled` among the last `tail_grants` grants of the run | Open at the close, as Sprint 5.1 accepted it | Nothing |

For each event the row keeps what the launch holds of it: its class and member, its frame, slot and HARQ process, its reason and the stage it reached, the time between its marks, the decodes that were in flight when its grid was handed over, the grant before it on its HARQ process with the time between that result and this grid, and every warning and error of the log of the pin that names a slot from one before to four behind its own. A launch with an event did not keep real time, and its row says so: `real_time.kept` is false, the row of the cell counts the event under `missing` and lists it under `real_time.events`, and the line of the grade says `REAL TIME NOT KEPT`.

The counters of the ledger of the DU are said with every event and decide nothing: a stale result is one that came for a grant which was not waiting for it, too early, too late or of another grid, and which of those it was is read from the kept launch and assumed nowhere.

The accepted drivers of Sprint 5.1 and of I-04 fail an arm for one such grant. They are loaded as they are: their check `outcomes` is held while they run and said by this reading when the arm has returned, with the other conditions of that check, a decoded payload, a failed CRC of the fixture and the least count of members. The check `no stale read` of Sprint 5.1 is held alike: one stale result may stand for each grant without a result that the launch records, and a stale read, a duplicate result, an offer beyond the ledger, or a stale result without such a grant fails as accepted. A share of zero in the configuration is the accepted check.

**One limit.** A result that the pin itself marks as discarded behind the dispatch is a completed result of the DU. It is counted as an event here, and the comparisons of the accepted drivers between two arms, `tap` and `payloads`, still ask one outcome of every class of member and stimulus among the completed results: such a result fails them. The first acceptance held none. Where a run holds one, `scripts/du_real_time.py` names it, and the comparison is then read with it.

**Why.** The first acceptance on the Spark, run `i11-spark-ecf8-20261212T043326Z` at commit `cbfe98e`, ended with 29 of 31 cases: one admitted grant of one launch at `ota_100mhz`, grant 666 of the member `wide-s17` in `sharing/mps_default/third-x1/capture_only`, ended as `missing`, of about 63,000 admitted grants at that cell in that run and of about 25,000 in the quick check before it, which held none. The card asks the step to record whether the gNB kept real time, and the gate had failed on the first launch that did not. At that rate a gate of this size meets such a grant more often than not.

**The cause of that grant is not known.** The summary of a gate holds its outcome, and its cause is in what the launch kept on the Spark. `scripts/du_real_time.py` reads a kept run and prints every event with its neighbours, the counters of the ledger and the lines of the pin around its slot:

```
python scripts/du_real_time.py results/runs/i11-spark-ecf8-20261212T043326Z
```

The upper PHY of the pin refuses a PUSCH in four places, each with a warning under the slot of the PDU: a HARQ buffer that is still in use or a pool of code block buffers that is exhausted (`rx_buffer_pool_impl.cpp`), a discarded uplink slot (`uplink_processor_impl.cpp`), and a full PUSCH queue (`pusch_processor_pool.h`). Which of them it was, or none, is what the tool shows, and this page gains the answer with it.

### The census

One launch per cell with two options added to the log of the profile, `mac_level: debug` and `broadcast_enabled: true`, under which the scheduler of the pin logs one line per slot in which it decided something and one line behind it for every allocation of that slot. `split_profiles.census` counts those lines from the first to the last PUSCH of a UE, which leaves out the start of the cell and its end, and states for each of the eight sources of the registry the occasions per second, on which slots of a frame they fell and one entry as it was logged, beside the default entry that I-07 and I-09 stage.

| Source | Entries of the log that are an occasion |
|---|---|
| `pusch_dmrs` | `UE PUSCH` |
| `pucch_dmrs` | `PUCCH` of the formats 1 to 4. Format 0 is a sequence without a DM-RS and is counted apart |
| `pdsch_dmrs` | `UE PDSCH`, `SIB1 PDSCH`, `SI-n PDSCH`, `RAR PDSCH`, `MsgB PDSCH`, `PCCH` |
| `pdcch_dmrs` | `DL PDCCH`, `UL PDCCH` |
| `srs` | `SRS` |
| `csi_rs` | `CSI-RS` of the type `nzp`. A zero-power CSI-RS is no transmitted signal and is counted apart |
| `prs` | None: the scheduler of the pin places no PRS, so the source is recorded as not placed |
| `ssb` | `SSB` |

A source without an entry is recorded as not placed. A line of slot decisions in another form than the one the reader was written to is counted as not read and fails the case, and so does an entry that the logger of the pin dropped: a log that cannot be read is never taken for a scheduler that placed nothing. Nothing of the launch of a census is a time of the step, and no source is tapped on the DU by it.

## Records

All four are written into the run directory, with the label `load_only`, the timing label `wall_clock_du_pacing` and `graded: false`.

| File | Record | What it holds |
|---|---|---|
| `split_matrix.json` | `split-matrix/v1` | The monolithic row at each cell: `executed`, or `blocked` with what the run showed. Its profile and binary by hash, its sensor, the service time and real time of the arms, the counts of its sharing cells |
| `du_sensing.json` | `du-sensing/v1` | The rows of the arms of I-04 on the gNB at each cell, as the accepted driver forms them |
| `sharing_matrix.json` | `sharing-matrix/v1` | The sharing cells on the gNB at each cell, receiver `du_gnb`: the setting read back, the windows of the phase, the measured overlap, the service time of the three arms, the sensor's latency, and the blocked cells with their reasons |
| `scheduled_sources.json` | `scheduled-sources/v1` | The census at each cell: one row for each of the eight sources |

**A row is executed or blocked.** The row of a cell is `executed` where every check of that cell held. At `demo_20mhz`, where the gNB is accepted, a check that does not hold fails the gate. At `ota_100mhz` it fails the gate as well, unless the configuration names the cell under `accept_blocked`: then the check is kept with its detail in `grade.json`, the row is `blocked` with the first of them as its reason, and the gate accepts the step with that row. This is a decision of the owner and a line of a committed file. Where the gNB is blocked at a cell, the families of execution are reported at that cell on the staged harness, under its own name.

**The planned cells of the draft.** The step rewrites the planned cells of F6, F7 and F8 in `experiments/infocom_ws/cells.jsonl`, 224 cells where there were 211. On the gNB at each cell: `f6-<w>-monolithic`, `f8-<w>-monolithic`, and one cell of F7 per entry, `f7-<w>-monolithic-<entry>`, each paired with the cell of `mps_default` on that gNB. F8 is planned at both cells, with `f8-100-staged` beside the gNB. The cell `f7-20-mps_default`, which the driver of I-05 starts from, is what it was.

## Unit

`tests/unit/test_split_profiles.py`, 36 cases, and `tests/unit/test_split_profiles_driver.py`, 23 cases. The four cases of the card: a profile of `ota_100mhz` offered to the grant set of `demo_20mhz` is refused with both names; a region under which the scheduler would issue no member is refused before a launch, by the rule of Sprint 5.1; a sharing entry that does not read back on the sensor's client beside the gNB is a blocked cell and no run, through the launcher of I-05 on a double of the control interface; and a decision with the label `load_only` that reaches a detection count is refused.

The driver is rehearsed without an OCUDU build and without a GPU. On the doubles of Sprint 5.1, on a cell of 12 blocks: the cases of that sprint run under the name of a cell and fold into one line; one arm of the gNB is launched by `scripts/run_sharing.py` through `scripts/run_du.py` as they are, and what it wrote is verified; the launch of a census is given its two options and its log is counted; an entry that the release does not offer blocks its cells. With every launch stood in for, the run of the driver is checked from its first case to its grade: the order of the cases, an executed row, a blocked row with and without the decision of the configuration, a run at one cell, and that the four records are records its own readers accept.

The reading of the grants without a result has cases of its own: a grant without a result with everything the launch holds of it, a HARQ process that was still in use, the grants at the close, a decode against its class under every share, a result that the pin discarded, the ceiling of a share, and the counters of the ledger, which are said and decide nothing. `scripts/du_real_time.py` is run on kept records that the cases write. With every launch stood in for, a run in which one arm of I-04 or of Sprint 5.1 holds one such grant closes with an executed row that records it, and fails beyond the share, at a share of zero, and on a decode against its class; one stale result beside the one grant passes the held check of Sprint 5.1, and a second one, a stale read, or a stale result without such a grant fails it.

## The gate

```
make check-i11                                  # the quick check: 1,200 grants per launch
make check-i11 DRIVER="--only ota_100mhz"       # the quick check at one cell
make accept-i11                                 # the acceptance, on a committed tree
```

`--only` launches at one cell. Such a run says `PARTIAL` in a NOTE line, holds one row, and closes no step: the acceptance is made without it. Neither gate runs the demonstration suite.

## What a development host could not show

Everything below ran for the first time on the DGX Spark, in the first quick check.

1. **The gNB at 273 blocks.** That the pin starts the cell at this ARFCN and bandwidth behind its dummy radio unit, that its scheduler gives the test UE the declared regions, that the DU path of the adapter runs at this width, and whether the gNB keeps real time there. The step holds a place for a new file under `native/ocudu_adapter/du/` if the DU path needs a change, and none was written: no bound of 51 blocks was found in that path.
2. **`sense_overlap` beside the DU.** It ran beside the staged harness in I-05. Beside the DU it reads a ring on which slot 19 is never published, so its windows are those of [the table above](#the-windows-of-a-phase-on-the-du).
3. **The sharing entries with `du_gnb` as the receiver**: what the MPS control interface answers when the second client is the gNB.
4. **The log of the pin at the MAC level debug.** The reader of the census was written to the format strings of `lib/scheduler/logging/scheduler_result_logger.cpp` and of the text formatter of the pin, and to no log of a run.
5. **The kept job of I-06 on disk**: the sensor of `ota_100mhz` is found under `results/runs/i06-matrix-<plan>/ota_100mhz/`, by the record of its export stage.

## Decided with the step, to confirm

1. The allocations at `ota_100mhz`: `inner` blocks 10 to 137 and `wide` blocks 10 to 257.
2. The downlink ARFCN 637212, that of the pin's own 100 MHz configuration for band 78.
3. The sensor at `demo_20mhz` is the engine of Sprint 3.6, as in I-04 and I-05, so that the arms repeat what was accepted; at `ota_100mhz` it is the deployed chain of I-06. The configuration names the source of each, and `demo_20mhz` can be given the chain of I-06 by one line.
4. The sharing cells of the gate are the smallest configuration of I-05, seven per cell, with no warm-up launch.
5. `accept_blocked` as the way a blocked row at the second cell is accepted.
6. The decode interval of the overlap begins at the dispatch of a slot, `t_dispatch_ns`, and the service time at its grid, `t_deliver_ns`.
7. **A grant without a result is recorded and held to a share, and fails no launch under it** (2026-12-12, with the fix of the first acceptance). `expect.max_unanswered_share` is 0.001 in both configurations: one grant in a launch of the quick check and three in a launch of the gate, by its ceiling. Zero is the accepted check. The value is a decision of the owner, and so is whether a launch with such a grant may stand in a row of the paper: the row says that real time was not kept there, with the count.

<a id="state"></a>
## State

Built on 2026-12-12 on a development host. On the DGX Spark at commit `e68607e` with the patch applied, the quick check `i11-check-spark-ecf8-20261212T042421Z` passed: 31 of 31 cases, 147 of 147 checks, both rows executed, 12 sharing cells executed and 2 blocked (`mps_static_sm`, which this release does not start). The acceptance `i11-spark-ecf8-20261212T043326Z` at commit `cbfe98e` did not: 29 of 31 cases, on [one grant without a result](#the-grants-without-a-result). Everything else of that run held, at both cells.

The fix of 2026-12-12 was made on a development host: the unit modules pass, the plan of the driver resolves, and nothing was launched. Owed on the Spark, in this order: `python scripts/du_real_time.py` on the kept run, whose output names the cause; `make check-i11`; a commit; `make accept-i11`. This page gains its accepted run with them.
