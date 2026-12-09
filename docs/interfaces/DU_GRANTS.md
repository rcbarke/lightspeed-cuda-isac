# Live allocations of the DU, bound to received grids

Sprint 5.1, selector `du_grants`, built on 2026-12-09 and not yet accepted on the DGX Spark. It is the first sprint of stage T1 of [the digital twin plan](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-1), implementation index DT-02. The same patch holds the upper-PHY grid ingress and the monolithic launch profile of [S5.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-4), and the first pass of [S5.6](HOST_TUNING.md).

The demonstration drives the PUSCH processors from a staged harness on an offered schedule. This sprint runs the DU of the pinned source instead: its scheduler issues the grants, its processors decode, and the observer exports as before. No UE and no core is attached. The staged harness, its tools and its results are not changed, and they stay the reference of every parity check.

## What was resolved at the pin

The card asked three questions before the first line was written. All three were answered from the pinned source, branch `nvcuda_accel_02`.

| Question | Answer at the pin |
|---|---|
| Where is the uplink grid of a slot owned in the DU? | In the upper PHY. `uplink_processor_impl` owns the grid of its slot and lends it to the radio unit through `ru_uplink_plane_handler::handle_new_uplink_slot`. The radio unit gives it back symbol by symbol through `ru_uplink_plane_rx_symbol_notifier::on_new_uplink_symbol` |
| Which thread hands the PDU to the processor? | The thread of the radio unit. `upper_phy_ru_ul_adapter` and `upper_phy_rx_symbol_handler_impl::handle_rx_symbol` run inline on it, and `process_pusch` there defers the decode to the PUSCH executor. The decode itself runs on a thread of that executor |
| Does the test mode fix the RNTI, the MCS and the allocation? | It fixes the RNTI, from `test_mode.test_ue.rnti`. It leaves the MCS and the allocation to the scheduler, within the limits of `cell_cfg.pusch`. `mac_test_mode_cell_adapter` reports every CRC to the MAC as passed with an SINR of 100 dB, so the scheduler never retransmits, and it injects the buffer status reports that keep the test UE scheduled. The true CRC must therefore be read below the MAC |

Two more facts decided the design.

- **The application has a seam for a project radio unit.** `apps/gnb/gnb.cpp` creates its O-DU through `create_flexible_o_du_application_unit`, which each split library defines, and `flexible_o_du_factory::create_radio_unit` is a virtual function. A project unit and a derived factory therefore need no edit of the pinned source, and the second patch that the card of S5.4 allowed for is not needed.
- **The O-DU exposes neither its DU-high nor its DU-low.** `flexible_o_du_impl` has no accessor for them. The scheduler's result and the receiver's result are reached by link-time interposition on the two factory functions that build them, `ocudu::odu::make_du_high` and `ocudu::odu::make_o_du_low`, with the option `--wrap` of the GNU linker. Nothing of the receiver is recompiled.

Rule G4 was not needed: `estimate_core` and the receiver patch are unchanged.

## The binary

`du_gnb` is the gNB of the pinned source: `apps/gnb/gnb.cpp` is compiled as it is and linked with the libraries of the target `gnb` of the patched receiver build. The one difference is the O-DU application unit, which `native/ocudu_adapter/du/replay_unit.cpp` defines in place of the library of the dynamic split. Without a plan, `du_gnb` is the pinned gNB and says so at startup. With a plan, named by the variable `ISAC_DU_PLAN`, four seams are entered:

| Seam | Where | What the adapter does there |
|---|---|---|
| `scheduler` | `ocudu::odu::make_du_high`, wrapped. The adapter stands in front of the `mac_result_notifier` that DU-high is given | Reads every `mac_ul_sched_result` and offers each PUSCH of it to the ledger, then forwards the result unchanged |
| `ingress` | `flexible_o_du_factory::create_radio_unit`, overridden. The dummy radio unit of the pin is created with the adapter in front of its `ru_uplink_plane_rx_symbol_notifier` | At the first symbol of a slot, writes the stored grid of every admitted grant into the grid of the slot, marks the grants dispatched and opens the capture, then forwards every symbol |
| `receiver` | `ocudu::odu::make_o_du_low`, wrapped. The adapter stands in front of the `upper_phy_rx_results_notifier` of every cell | Reads every `ul_pusch_results_data`, keys it to its grant and forwards it unchanged. This is below the MAC, so the CRC is the true one |
| `estimate_tap` | The tap of the receiver patch of Sprint 5.2, through `observer/estimate_tap.h` | With the tap on: `expect` on the thread of the radio unit before the symbols of the slot are handed over, `resolve` when the result of the decode arrives |

The dummy radio unit supplies timing and load only. The channel is supplied by the adapter, from grids that were prepared before the run.

**Startup line.** A run with a plan prints `du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols, plan <run>, arm <arm>, tap <mode>`. The driver compares the split of that line with the launch profile.

**End of a run.** The plan names a number of grants. When the scheduler has issued them, the ledger closes and the process raises `SIGINT` to itself, so the application stops in its own order. The records are written when the application unit is destroyed.

## Two parts

Over the air the aim is OCUDU's L2 above Aerial's L1, from another branch than the one pinned here. The binding is therefore written in two parts with one interface between them, `du_runtime.h`.

| Part | Files in `native/ocudu_adapter/du/` | Includes |
|---|---|---|
| The scheduler's side: it moves with the L2 | `sched_binding.h`, `sched_binding.cpp`, `du_high_wrap.cpp` | Headers of the MAC, the scheduler, DU-high and `ran`. No header of a PHY |
| The receiver's side: it stays with OCUDU's PHY | `phy_handoff.cpp`, and `../ingress/upper_phy_grid.cpp` | Headers of the upper PHY, DU-low and the capture core |
| Host-free cores, no OCUDU header | `grant_core.*`, `du_session.*`, `../ingress/ingress_core.*` | The standard library and `replay_core` |

The build proves the first row. In the DU build the scheduler's side is compiled as an object library whose include path has every `ocudu/phy` directory removed, and the objects of that compilation are the ones `du_gnb` links. Two CTest cases check it: `du_scheduler_side_without_phy_headers` and `du_scheduler_side_dependencies`, which reads the dependency files the compiler wrote and fails on any header under `ocudu/phy`. The unit gate repeats the compilation where the pinned source is present, with a control file that includes a PHY header and must fail.

The acceptance record lists every upstream symbol the scheduler's side uses with its file, in `scheduler_symbols.json` of the run and in the receipt of the build. The list is printed by the tool `du_scheduler_symbols` of the build and checked against the source: 17 symbols in 14 files at the pin, among them `ocudu::mac_ul_sched_result`, `ocudu::ul_sched_info`, `ocudu::pusch_information`, `ocudu::dmrs_information` and `ocudu::slot_point`. S11.1 compares it with the FAPI branch when that branch is pinned.

## Identity of a grant

| Field | Meaning |
|---|---|
| `epoch` | Counts the starts of the scheduler in one process, from 1. A restart begins a new epoch and cancels what was open |
| `absolute_slot` | Slots from the first one of the epoch. The frame number wraps at 1023 and this count does not: the final slot of frame 1023 and slot 0 of frame 0 are one apart at every numerology |
| `key` | `du.<epoch>.<absolute_slot>.<cell>.<rnti>`. One grant, one key, in both record files |
| `harq_id`, `new_data`, `rv`, `nof_retxs` | The HARQ identity of the grant as the scheduler issued it |
| `grid_generation` | The fill of the slot's grid the grant was dispatched with. A result for another generation is stale and never attaches |
| `member`, `stimulus`, `admitted_ordinal` | The member of the declared set the grant is the grant of, the stimulus entry it was given, and its place among the admitted grants |

A grant ends in exactly one terminal state.

| State | When |
|---|---|
| `decoded` | Dispatched, CRC passed, and the decoded bytes are the original transport block |
| `payload_mismatch` | Dispatched, CRC passed, and the bytes differ. `first_differing_byte` says where |
| `crc_fail` | Dispatched and the receiver reported a failed CRC |
| `discarded` | The receiver discarded the PDU without decoding a code block |
| `no_stimulus` | The grant is outside the declared set. It is listed, compared with no transport block and in no sensing denominator |
| `late` | The grid of its slot was handed over before the grant was offered |
| `canceled` | Withdrawn, overtaken by a restart, or open when the run ended before its slot |
| `missing` | Dispatched, and no result arrived within `completion_slots` |

An out-of-order result, a result for a canceled allocation, a reused generation and a result of an earlier epoch are counted as `stale_completions`, `unknown_completions` or `duplicate_completions` and attach to nothing. A dispatch that names another generation than the fill is a `stale_read` and dispatches nothing.

## The declared grant set and the launch profile

The transmit grid of a grant must exist before its slot. The grants the scheduler may issue are therefore declared in the launch profile, a `split-profile/v1` file in [experiments/splits/](../../experiments/splits/README.md), and the accepted fixture adapter of Sprint 2.1 generates X offline for every member.

| Field of the profile | Contents |
|---|---|
| `binary`, `split`, `ingress` | `du_gnb`, `monolithic`, and the adapter `upper_phy_grid` at the seam `ru_uplink_symbols` reading the store `o1-grid/v1` |
| `build_options` | What the build must have: `ENABLE_CUDA`, `ISAC_O3_ROUTE`, `receiver_patch`. A build without a required option is rejected with the option's name |
| `carrier` | 30 kHz, 51 resource blocks, four receive ports, and the uplink slots of a frame: 7, 8, 9, 17, 18 and 19 |
| `grant_set` | The base grant, the slots, the allocations, one MCS and the redundancy version 0 |
| `configuration` | The gNB configuration as a tree: the cell, the test UE, the acceleration of the receiver. The driver writes it as YAML for each arm |

`gnb_monolithic.json` declares two allocations over the six uplink slots, at MCS 10 of the table `qam64`: `inner`, blocks 10 to 33 with a transport block of 576 bytes, and `wide`, blocks 10 to 41 with 768 bytes. That is 12 members. Each member is the base grant with its own slot and allocation and a generated transport block of the size its allocation carries.

**Why not blocks 0 to 50.** The unit vector of the card uses the allocations 0 to 50 and 10 to 33, and the unit gate checks exactly that set. The live profile cannot: the pin places its PUCCH resources at both edges of the band, and the scheduler never grants those blocks to a PUSCH. Both live allocations lie inside the band.

**How the scheduler is held to the set.** The scheduler is left to schedule. Each arm of a run gives it one MCS (`min_ue_mcs` equal to `max_ue_mcs`) and a region of exactly the blocks of one allocation (`start_rb`, `end_rb`, `min_rb_size` equal to `max_rb_size`). What it issues is then compared with the set field by field. The reason of a grant outside the set is the first difference, in this order: `uci`, `transform_precoding`, `frequency_hopping`, `not_contiguous`, `layers`, `retransmission`, `rv`, `cell`, `rnti`, `slot`, `bwp`, `symbols`, `dmrs`, `n_id`, `mcs`, `prb`, `tbs`. A retransmission is outside the set, because the profile declares none.

## Stimulus

The accepted channel application of Sprint 2.3 applies every stimulus class to the transmit grid of every member, with a grid gain of 1. The DU and the staged harness therefore read grids of one format from one tool.

| Class | Channel and noise | Expected state | Parity class |
|---|---|---|---|
| `flat` | H = 1 on every receive port, no noise | `decoded` | `flat` |
| `varying` | Two paths, the second at half the amplitude and 100 ns, a phase per receive port, no noise | `decoded` | `varying` |
| `noisy` | The two paths with noise 25 dB under a unit transmit power | `decoded` | `noisy` |
| `crc_failure` | H = 1 under noise 20 dB above a unit transmit power | `crc_fail` | none |

The admitted grants are given the classes in the cyclic order of the configuration: `flat`, `varying`, `noisy`, `flat`, `crc_failure`. Its length shares no factor with the six uplink slots of a frame, so every member meets every class. A slot without an admitted grant is handed over as zeros.

## Files of a run

`du_gnb` reads one `du-plan/v1` file and writes into the output directory the plan names.

| File | Schema | Contents |
|---|---|---|
| `plan.json` (input) | `du-plan/v1` | The cell, the limits, the members with their transport blocks by hash, the stimulus entries with one grid per member by hash, the order, and the tap |
| `grants.jsonl` | `du-grant/v1` | One line per offered grant: its identity, the scheduling descriptor as it was issued, its admission with the reason, its member and its stimulus |
| `radio.jsonl` | `du-radio/v1` | One line per offered grant, under the same key and sequence: its terminal state, the stage it reached, the true CRC, the byte comparison, the SINR, and four times of the monotonic clock |
| `du_run.json` | `du-run/v1` | The counters of the scheduler, the ledger and the ingress, the terminal states, the members, the seams with their call counts, the upstream symbols, and the account of the tap |
| `decoded/NNNN.bin` | bytes | The first `keep_blocks` decodes whose CRC passed, each under the number its radio line names. Every decode is compared in the DU, kept or not |
| `estimates.jsonl`, `estimates/NNNN.cfp16`, `.mask` | `du-estimate/v1` | With the tap on: the first `keep` estimates of the receiver, the stage O3 in the layout of Sprint 5.2, each with the key of its grant |

Reader and second implementation: `src/ocudu_cuda_isac/episodes/du_grants.py`. It holds the absolute slot, the admission and the terminal states a second time, on the standard library, and `account` counts the two record files again without the native core.

## O3 on the DU

The capture core of Sprint 5.2 takes its expectation from the PDU of the decode it is about to start. On the DU that PDU comes from the scheduler binding. `expect` is called on the thread of the radio unit, before the first symbol of the slot is handed to the upper PHY, which is the thread that hands the PDU to the processor. The copy stream is `producer`, because a DU decodes PDUs back to back. An estimate of a PDU that was not expected is counted as `unexpected` and never copied.

Three limits hold in this sprint and are for S5.3 to lift.

- **Audit only.** The estimates are kept in the DU and written at the end of the run. No ring is attached and nothing is published while the DU runs.
- **Handles are prepared before the run.** The capture core binds an opportunity before the run starts, so the DU prepares one handle per member and frame number.
- **One capture at a time.** A decode that finds the capture of the decode before it still open is counted as `skipped` and has no estimate.

The parity is taken by the driver, offline: the stage O2 that `sensing/pilot_ls.py` computes from the stored grid of the grant, through the matched estimator, against the estimate the receiver left, under the three tolerance classes of `configs/integration/native_estimate.json`.

## Build

```bash
make du-build                          # python scripts/native_du.py build
python scripts/native_du.py verify     # the build against its receipt
```

`scripts/native_du.py` reads the compile flags and the link line of the target `gnb` from the patched receiver build, finds the two wrapped functions in its archives with `nm`, and writes a second import file beside the one `scripts/native_adapter.py` writes. It configures `native/ocudu_adapter` with both into `build/ocudu-du-o3` and leaves the receipt `isac-du.json`, schema `isac-du-build/v1`. It writes into neither receiver build and into neither adapter build of the demonstration. `--control` links the accepted Sprint 1.1 build without the route, into `build/ocudu-du`.

The build refuses a receiver whose target `gnb` links another object than `gnb.cpp`, whose `gnb.cpp` no longer creates its unit through the seam, or whose archives do not define the two functions under the symbols the adapter wraps.

## Gate

```bash
python tests/unit/test_du_grants.py            # unit gate: CMake and a C++17 compiler, no OCUDU build
python tests/unit/test_du_grants_driver.py     # the driver on doubles of the native tools
make accept-s5.1                               # on the DGX Spark
```

| Step | What it checks |
|---|---|
| Unit gate | The cores built on their own with 22 cases, among them the wrap of the frame number, two UEs in one slot, an out-of-order result, a canceled allocation, a reused generation and a restart. The card's set of six grids and the grant of blocks 0 to 24. The records of the native core counted again in Python. The plan the Python side writes against the fields the native reader requires. The launch profile. The two parts |
| Driver, `tests/integration/du_grants.py` | `build`, `grant_set`, `stimulus`, one case per arm, `tap`, `parity`, `fallbacks` |
| Gate, `scripts/accept_s5_1.sh` | The guard `static` first. The demonstration suite where it is owed. The twin suite and the unit commands. The host state. A hold of the host. Both adapters rebuilt, the DU built. The guard `built`. The driver. The account with `wc` and `sort`, and one decode with `sha256sum`. The guard `deployed` last |

The arms of `configs/integration/du_grants.json` alternate the two allocations with the tap off and on: `inner_off`, `wide_off`, `inner_on`, `wide_on`. `wide_off` issues 6,600 grants, more than 1,024 frames, so it passes the wrap of the frame number wherever the DU starts.

**Accept.** `grants.jsonl` and `radio.jsonl` account for every offered grant exactly once. Known successful payloads match bit for bit across the two arms. Reused and wrapped identities produce no join collision. This is a build acceptance: latency is recorded and not graded, and an unexpected value is a line of [the tuning ledger](HOST_TUNING.md).

## The demonstration guard

Every file of this sprint in the three native trees is new, so `static` reports them as `added` and the build list of the adapter as `wired`. No accepted source changed. `scripts/native_adapter.py` is not edited: the DU has its own script.

Two things follow from the added files, and the gate does both.

- The receipts of the two adapter builds bind every file of the adapter tree. Both are rebuilt (`make adapter-build`, `make adapter-build-o3`), and `built` compares the tools of the demonstration with the record afterwards. No tool of the demonstration links the new code.
- The demonstration suite is owed on the new bytes. `make test-demo` is run before the patch is accepted, by the gate or before it.

## If the scheduler issues other grants

The allocations of the profile are a prediction from the pinned source, and the first run on the Spark tests it. If an arm fails its check `admitted grants`, the line names the shapes the scheduler issued, and `arms/<arm>/account.json` lists every one with its count: slot, blocks, MCS, transport block size, symbols and DM-RS mask, with the reasons. Change the allocations of `experiments/splits/gnb_monolithic.json` to what was issued, or the region the arm asks for, and run the gate again. The profile is a file of the study and is not frozen.

If the DU ends with decodes marked `late` or `missing`, the host did not keep the pace of the slot. `time_scaling` of the configuration slows the dummy radio unit: 2.0 doubles every slot. It is a build acceptance, so the factor is recorded and the run is not graded on it.

If an arm fails its check `launch` and `arms/<arm>/du.log` ends with `Could not stop application after 5 seconds. Forcing exit.`, the application of the pin did not stop within its own limit and was killed before the records were written: the records are written when the application unit is destroyed, behind the stop of the DU. Run the gate again on a host that is free; the hold of the gate keeps a deployment of the demonstration away, and the quiet-host note of the gate names what else runs.

If `du.log` ends in a refusal of the configuration, the line names the option. The configuration of an arm is `arms/<arm>/gnb.yml`, written from the tree `configuration` of the launch profile; the same file starts the gNB of the pin by hand: `ISAC_DU_PLAN=arms/<arm>/plan.json build/ocudu-du-o3/du/du_gnb -c arms/<arm>/gnb.yml`, with a new, empty `output_dir` in the plan.
