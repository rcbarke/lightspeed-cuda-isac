# Live allocations of the DU, bound to received grids

Sprint 5.1, selector `du_grants`, accepted on the DGX Spark on 2026-12-09 as a build acceptance: see [accepted on the Spark](#accepted-on-the-spark). Five runs came before the accepted one, and three of them corrected the DU: [the first](#the-first-run-on-the-spark), [the second](#the-second-run-on-the-spark) and [the fourth](#the-fourth-run-on-the-spark). It is the first sprint of stage T1 of [the digital twin plan](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-1), implementation index DT-02. The same index holds the upper-PHY grid ingress and the monolithic launch profile of [S5.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-4), and the first pass of [S5.6](HOST_TUNING.md).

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
- **The O-DU exposes neither its DU-high nor its DU-low.** `flexible_o_du_impl` has no accessor for them. The scheduler's result and the receiver's result are reached by link-time interposition on the two factory functions that build them, `ocudu::odu::make_du_high` and `ocudu::odu::make_du_low`, with the option `--wrap` of the GNU linker. Nothing of the receiver is recompiled.
- **The upper PHY takes the notifier of its results once.** `upper_phy_impl::set_rx_results_notifier` ends in `upper_phy_rx_results_notifier_wrapper::connect` (`lib/phy/upper/upper_phy_rx_results_notifier_wrapper.cpp`), which is a fatal error when a notifier is connected already. The pinned source makes that one connection itself, in the constructor of `o_du_low_impl`. The receiver's side therefore cannot connect anything after the O-DU low is made. It has to stand inside the connection the pinned source makes, which is why the wrapped function is the one that makes the DU low and not the one that makes the O-DU low around it.
- **The block limits of the scheduler are half-open intervals.** `cell_cfg.pusch` holds two pairs: `start_rb` and `end_rb`, the region, and `min_rb_size` and `max_rb_size`, the number of blocks of a grant. The application makes an `interval<unsigned>` of each (`du_high_config_translators.cpp`), and an interval of that class is half-open: one with two equal ends is empty (`include/ocudu/adt/interval.h`). `get_ul_sched_context` of `lib/scheduler/ue_scheduling/grant_params_selector.cpp` cuts the sizes with `[0, blocks of the region)` and returns without a grant, and without a line of log, where the cut is empty. The upper end of the cut is then used as the largest number of blocks, inclusively, and a UE with a full buffer is given it from the first free block of the region. So a region alone gives a grant of the whole region, and two equal sizes give no grant at all, although the validation of the application accepts them ("min_rb_size must be less or equal to the max_rb_size"). The limits of the MCS are a closed interval, and two equal values there are one MCS. [The second run on the Spark](#the-second-run-on-the-spark)
- **The test UE is established through the fallback scheduler.** The test mode injects a connection request for its UE in a slot whose count is a multiple of ten, answers it as a CU would, and takes the first PDSCH with a signalling bearer for message 4. It then injects a buffer status report and a PDU that stands for the completion of the RRC setup. Until the scheduler holds both the acknowledgement of message 4 and the confirmation of the configuration (`is_in_fallback` of `lib/scheduler/ue_context/ue_fsm_states.h`), the UE is served by the fallback scheduler, which grants PUSCH with DCI 0_0: the DM-RS of the common configuration (symbols 2, 7 and 11, mask 2180) over every block that is free of PUCCH, blocks 8 to 42 on this cell. It reads neither pair of limits of `cell_cfg.pusch`. A launch can therefore start with a few such grants, which are grants outside the set with the reason `dmrs`: two on two launches of the second run, none on the other two. After that the scheduler of the cell grants with DCI 0_1 and the dedicated configuration, which is what the set declares.
- **Every CRC keeps the test UE scheduled.** Without `test_ue.auto_ack_indication_delay` the test mode waits for the CRC and the UCI of the PHY, replaces their content (CRC passed, SINR 100 dB, acknowledged) and injects a new buffer status report with each CRC it forwards. A PUSCH whose CRC never comes back is therefore not followed by a new report.
- **A decoded block reaches the MAC of the DU.** The test mode stands in front of the MAC for the CRC and the UCI and not for the received data: `get_pdu_handler()` of its adapter hands on the handler of the MAC. A known payload that decodes is therefore unpacked as an uplink MAC PDU of the test UE. `mac_ul_sch_pdu::unpack` discards a PDU with one malformed subPDU whole and writes one line at the level info; a PDU it can read is acted on: an SDU goes to the RLC of a signalling bearer, a buffer status report and a power headroom report go to the scheduler. A known payload must be a block the MAC takes nothing from. [The declared grant set](#the-declared-grant-set-and-the-launch-profile)
- **The PRACH takes most of slot 19.** With the default `prach_config_index` of the pin for this band, 159, there is one PRACH slot per frame, slot 19. `msg1_frequency_start` is placed three blocks above the PUCCH, at block 11, the preamble format B4 is 12 blocks wide, and the PRACH scheduler reserves three more blocks on each side (`nof_prach_guardbands_rbs`): blocks 8 to 25 of slot 19 are taken in every frame. A PUSCH of slot 19 is given what is left of its region above block 25, or, for the region `inner`, blocks above its region: see below, under the members of slot 19.

Rule G4 was not needed: `estimate_core` and the receiver patch are unchanged.

## The binary

`du_gnb` is the gNB of the pinned source: `apps/gnb/gnb.cpp` is compiled as it is and linked with the libraries of the target `gnb` of the patched receiver build. One difference is the O-DU application unit, which `native/ocudu_adapter/du/replay_unit.cpp` defines in place of the library of the dynamic split. The other is one function of the scheduler, which `du_gnb` holds with [a correction](#the-corrected-scheduler): without it the test UE is served in some launches and never served in others. Without a plan, `du_gnb` is the pinned gNB with that correction and says so at startup. With a plan, named by the variable `ISAC_DU_PLAN`, four seams are entered:

| Seam | Where | What the adapter does there |
|---|---|---|
| `scheduler` | `ocudu::odu::make_du_high`, wrapped. The adapter stands in front of the `mac_result_notifier` that DU-high is given | Reads every `mac_ul_sched_result` and offers each PUSCH of it to the ledger, then forwards the result unchanged |
| `ingress` | `flexible_o_du_factory::create_radio_unit`, overridden. The dummy radio unit of the pin is created with the adapter in front of its `ru_uplink_plane_rx_symbol_notifier` | At the first symbol of a slot, writes the stored grid of every admitted grant into the grid of the slot, marks the grants dispatched and opens the capture, then forwards every symbol |
| `receiver` | `ocudu::odu::make_du_low`, wrapped. The adapter hands the DU low of the pin on behind its own interface (`du_low_tap.h`). When the O-DU low of the pin connects the results of a cell, once, the notifier that is connected is the adapter's, with the `upper_phy_rx_results_notifier` of the pin behind it | Reads every `ul_pusch_results_data`, keys it to its grant and forwards it unchanged. This is below the MAC, so the CRC is the true one |
| `estimate_tap` | The tap of the receiver patch of Sprint 5.2, through `observer/estimate_tap.h` | With the tap on: `expect` on the thread of the radio unit before the symbols of the slot are handed over, `resolve` when the result of the decode arrives |

The dummy radio unit supplies timing and load only. The channel is supplied by the adapter, from grids that were prepared before the run.

**The DU low the adapter hands on.** `tapped_du_low` and `tapped_upper_phy` of `du_low_tap.h` implement `ocudu::odu::du_low` and `ocudu::upper_phy` from the public headers of the pin and forward every call to the object of the pin. The one exception is `set_rx_results_notifier`: the notifier the pin wants connected is given to `bind_receiver`, and what that returns is connected in its place. The adapter calls `set_rx_results_notifier` nowhere else. A pure virtual function that the pin adds to either interface stops the build of the DU, which is the wanted outcome.

<a id="the-corrected-scheduler"></a>

**The corrected scheduler.** A UE that is created through the random access leaves fallback mode when two things have happened: the HARQ-ACK of the PDSCH with its contention resolution arrived, and its configuration was confirmed. The pinned scheduler adds a UE to its slices in `handle_ue_config_applied`, and only when the UE is out of fallback at that moment. Where the configuration is confirmed first, the UE leaves fallback later, in `handle_harq_ind`, which tells the slice scheduler nothing: the UE is then in no slice and not in fallback, the fallback scheduler and the slice scheduler both pass it by, and nothing is logged. A UE on the air confirms its configuration after that HARQ-ACK, so the pinned source is right for it. The test mode of the DU-high injects the `rrcSetupComplete` in the slot in which the SDU of the RRC setup is scheduled, about ten slots before the HARQ-ACK can arrive, so the order is the other one whenever the scheduler puts the ConRes CE and that SDU into one PDSCH. It does so or sends the ConRes CE alone first, by the slot in which the scheduler holds the UE and that SDU. [The accepted run](#accepted-on-the-spark) says what moves that slot on the DU and what was not measured there.

`native/ocudu_adapter/du/pin/0001-sched-add-ue-to-slices-at-conres-ack.patch` is the correction: one hunk that adds, behind the outcome of the contention resolution in `handle_harq_ind`, the call the handlers of the C-RNTI CE and of the CFRA Msg3 make at the same point of their own paths. `scripts/native_du.py` applies it to a copy of `lib/scheduler/ue_scheduling/ue_event_manager.cpp` in the DU build directory, exactly and without an offset, and refuses a source whose hash is not that of the file at the pin. The copy is compiled with the recipe of its own target of the receiver build, `ue_sched`, and its object is linked into `du_gnb` as an object. It defines everything the member `ue_event_manager.cpp.o` of `libocudu_sched.a` defines, so the linker never pulls that member, and a link that pulled it would stop on a second definition. The pinned source, the receiver builds, the adapter builds of the demonstration and the patch series of the receiver are read and not written: the correction is a file of the DU and exists in `du_gnb` alone.

The run says what happened. The report names a fifth seam, `scheduler_attach` at `ocudu::ue_cell_event_manager::handle_harq_ind`: `installed` is true where the corrected object is in the executable, which the runtime knows from a symbol that object alone defines, and `calls` counts how often the correction added a UE to its slices, which is how often the order that starves a UE of the pinned scheduler occurred in the launch. The driver requires `installed` in its check `scheduler path` and writes a note under an arm where `calls` is not zero.

**Startup line.** A run with a plan prints `du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols, plan <run>, arm <arm>, tap <mode>`. The driver compares the split of that line with the launch profile.

**End of a run.** The plan names a number of grants. When the scheduler has issued them, the ledger closes and the process raises `SIGINT` to itself, so the application stops in its own order. The records are written when the application unit is destroyed.

## Two parts

Over the air the aim is OCUDU's L2 above Aerial's L1, from another branch than the one pinned here. The binding is therefore written in two parts with one interface between them, `du_runtime.h`.

| Part | Files in `native/ocudu_adapter/du/` | Includes |
|---|---|---|
| The scheduler's side: it moves with the L2 | `sched_binding.h`, `sched_binding.cpp`, `du_high_wrap.cpp` | Headers of the MAC, the scheduler, DU-high and `ran`. No header of a PHY |
| The receiver's side: it stays with OCUDU's PHY | `phy_handoff.cpp`, `du_low_tap.h`, and `../ingress/upper_phy_grid.cpp` | Headers of the upper PHY, DU-low and the capture core |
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

**A known payload is a block the MAC takes nothing from.** The block of a member is generated from the member's name. `mac_reading` of the reader unpacks it as `mac_ul_sch_pdu::unpack` of the pin does, and `expand` keeps it where the MAC discards it or reads padding alone. Where it would not, the name is tried with a counter, `<name>#1`, `<name>#2`, until a block is such a block, and the seed that was used is in the record of the member. Of the 12 blocks of the shipped set, 11 are discarded and one is read as padding, so each has the bytes of its own name, and nothing that was generated before changed.

**The two members of slot 19 are declared and not issued.** The PRACH leaves a PUSCH of slot 19 blocks 26 to 41 of the region `wide`, and the scheduler issues them. Of the region `inner` it leaves blocks 26 to 33, and the scheduler issues blocks 35 to 50, above the region. Where the first free run inside the limits is shorter than the grant it looks for, the search of the pin moves its limits upward and keeps their length (`find_empty_interval_of_length` of `rb_helper.h` calls `displace_to`), and so looks beyond `pusch.end_rb`. That function, run by itself on a development host with blocks 0 to 25 taken, returns blocks 26 to 41 for the limits of `wide` and blocks 35 to 50 for the limits of `inner`, and every launch of `inner` on that host was issued the latter in slot 19 (2026-12-09). The accepted run on the Spark shows the same: all 100 grants of slot 19 lie at blocks 35 to 50 in each arm of `inner`, and at blocks 26 to 41 in each arm of `wide`. Either one is a grant outside the set with the reason `prb`, once per frame, and no check of this ticket reads its blocks: five of the six uplink slots of a frame carry members. A study that needs the UE to stay inside `inner` leaves slot 19 out, or moves the PRACH as below. The driver says so in a `NOTE` line of each arm. A member is a grant the scheduler may issue; the card asks for no member to be issued. `prach.prach_config_index: 145` in the configuration of the profile would leave one frame in 16 with a PRACH, in slots 18 and 19, and free slot 19 in the others. It lies in the range the pin supports for this band and is not the configuration the pin is tested with, so it is not the profile's: it is one line to try once the ticket is accepted.

**Why not blocks 0 to 50.** The unit vector of the card uses the allocations 0 to 50 and 10 to 33, and the unit gate checks exactly that set. The live profile cannot: the pin places its PUCCH resources at both edges of the band, and the scheduler never grants those blocks to a PUSCH. Both live allocations lie inside the band.

**How the scheduler is held to the set.** The scheduler is left to schedule. Each arm of a run gives it one MCS (`min_ue_mcs` equal to `max_ue_mcs`) and a region of exactly the blocks of one allocation (`start_rb` and `end_rb`, the second one exclusive). The number of blocks is left to the region: the test UE has a full buffer, and the scheduler of the pin gives it every block of its region. `min_rb_size` and `max_rb_size` are not written, because [they are a half-open interval](#what-was-resolved-at-the-pin) and two equal values leave the scheduler no grant. `scheduled_blocks` of the reader holds that rule of the pin, `check_profile` and `arm_configuration` refuse a configuration under which the scheduler would not issue an allocation of the set, with what it would issue instead, and the double of the rehearsal issues what the rule gives. What the scheduler issues is then compared with the set field by field. The reason of a grant outside the set is the first difference, in this order: `uci`, `transform_precoding`, `frequency_hopping`, `not_contiguous`, `layers`, `retransmission`, `rv`, `cell`, `rnti`, `slot`, `bwp`, `symbols`, `dmrs`, `n_id`, `mcs`, `prb`, `tbs`. A retransmission is outside the set, because the profile declares none.

## Stimulus

The accepted channel application of Sprint 2.3 applies every stimulus class to the transmit grid of every member, with a grid gain of 1. The DU and the staged harness therefore read grids of one format from one tool.

| Class | Channel and noise | Expected state | Parity class |
|---|---|---|---|
| `flat` | H = 1 on every receive port, no noise | `decoded` | `flat` |
| `varying` | Two paths, the second at half the amplitude and 100 ns, a phase per receive port, no noise | `decoded` | `varying` |
| `noisy` | The two paths with noise 25 dB under a unit transmit power | `decoded` | `noisy` |
| `crc_failure` | H = 1 under noise 20 dB above a unit transmit power | `crc_fail` | none |

The admitted grants are given the classes in the cyclic order of the configuration: `flat`, `varying`, `noisy`, `flat`, `crc_failure`, `varying`, `noisy`. Its length is seven. Seven shares no factor with any number of slots from one to six, so every member meets every class however many of the six uplink slots of a frame carry members: five on the DU, where the PRACH takes slot 19. An order of five, which the first two runs had, would have given each member one class for a whole run there. A slot without an admitted grant is handed over as zeros.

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

Three limits hold in this sprint and are for S5.3 to lift. The pass of S5.3 in the workshop paper, implementation index I-04, lifts them for a run that names an observer plan: [the sensor beside the scheduled gNB](DU_SENSING.md). A run without one is the run of this sprint, with these limits.

- **Audit only.** The estimates are kept in the DU and written at the end of the run. No ring is attached and nothing is published while the DU runs.
- **Handles are prepared before the run.** The capture core binds an opportunity before the run starts, so the DU prepares one handle per member and frame number.
- **One capture at a time.** A decode that finds the capture of the decode before it still open is counted as `skipped` and has no estimate.

The parity is taken by the driver, offline: the stage O2 that `sensing/pilot_ls.py` computes from the stored grid of the grant, through the matched estimator, against the estimate the receiver left, under the three tolerance classes of `configs/integration/native_estimate.json`.

## Build

```bash
make du-build                          # python scripts/native_du.py build
python scripts/native_du.py verify     # the build against its receipt
```

`scripts/native_du.py` reads the compile flags and the link line of the target `gnb` from the patched receiver build, finds the two wrapped functions in its archives with `nm`, writes [the corrected copy of the one scheduler source](#the-corrected-scheduler) with the compile flags of its target `ue_sched`, and writes a second import file beside the one `scripts/native_adapter.py` writes. It configures `native/ocudu_adapter` with both into `build/ocudu-du-o3` and leaves the receipt `isac-du.json`, schema `isac-du-build/v1`. It writes into neither receiver build and into neither adapter build of the demonstration. `--control` links the accepted Sprint 1.1 build without the route, into `build/ocudu-du`.

The build refuses a receiver whose target `gnb` links another object than `gnb.cpp`, whose `gnb.cpp` no longer creates its unit through the seam, or whose archives do not define the two functions under the symbols the adapter wraps. It refuses a scheduler source with another hash than the file at the pin, with what to read in the new source, and a receiver whose scheduler does not lie in one archive `libocudu_sched.a` with the member `ue_event_manager.cpp.o`. The receipt holds the correction with the hashes of the hunk, of the pinned file and of the corrected copy, and `verify` refuses a DU without it. An import file of a build made before the correction names another function for the receiver's side and is refused at the configure step; `scripts/native_du.py build` writes the import again on every run, so a rebuild needs nothing removed by hand.

The DU build runs the adapter's own tests: 127 at the first run on the Spark, and three more with the correction. Those three run the DU low the adapter hands on against the class of the pin that refuses a second connection, as the archive of the receiver build defines it:

| CTest case | What it shows |
|---|---|
| `du_low_tap_connects_once` | With the DU low of the adapter in between, the one connection per cell that the O-DU low makes holds the tap. A result reaches the tap first and the notifier of the pin second, and the upper PHY of the pin was connected once |
| `du_low_tap_forwards_everything` | Every other call on the DU low and on the upper PHY reaches the object of the pin. A binder that returns what it was given leaves the connection as it was |
| `du_low_tap_second_connection_is_fatal` | The control. A connection after the one of the O-DU low is made in a child process, and the pin ends that process by an abort with `Results notifier already configured.` If the pin ever accepts a second connection, this case fails and names the file to look at |
| `du_gnb_links_the_corrected_scheduler` | Reads the link map of `du_gnb`: the object of the corrected copy is in the link, and the member `ue_event_manager.cpp.o` of `libocudu_sched.a` is not |

## Gate

```bash
python tests/unit/test_du_grants.py            # unit gate: CMake and a C++17 compiler, no OCUDU build
python tests/unit/test_du_grants_driver.py     # the driver on doubles of the native tools
make du-check                                  # on the DGX Spark: the DU alone, in minutes, no acceptance
make accept-s5.1                               # on the DGX Spark
```

| Step | What it checks |
|---|---|
| Unit gate | The cores built on their own with 22 cases, among them the wrap of the frame number, two UEs in one slot, an out-of-order result, a canceled allocation, a reused generation and a restart. The card's set of six grids and the grant of blocks 0 to 24. The records of the native core counted again in Python. The plan the Python side writes against the fields the native reader requires. The launch profile. The two parts. The one connection: see below. The rules of the scheduler and of the MAC: see below |
| Driver, `tests/integration/du_grants.py` | `build`, `grant_set`, `stimulus`, one case per arm, `tap`, `parity`, `fallbacks` |
| Gate, `scripts/accept_s5_1.sh` | The guard `static` first. The demonstration suite where a file changed that a deployment runs: see below. The twin suite, once: it holds the unit commands. The host state. A hold of the host. Both adapters rebuilt, the DU built. The guard `built`. The driver. The account with `wc` and `sort`, and one decode with `sha256sum`. The guard `deployed` last |

**What the gate runs, and what it leaves to the end of the stage (2026-12-09).** The gate tests what a patch of this ticket can have changed. Its first full run on the Spark took 31 minutes, 24.6 of them in the demonstration suite, and the accepted run took 4 min 55 s. The rule holds for every gate of the study and is written down with its measured steps in [the index of the plan](../dev/DEVELOPMENT.md#what-the-gate-of-a-ticket-tests).

- *The twin suite runs once.* It holds `tests/unit/test_du_grants.py`, `tests/unit/test_du_grants_driver.py`, `tests/unit/test_host_state.py` and `tests/unit/test_tuning_ledger.py`. The gate ran each of them a second time by its own command, and no longer does. No test of the suite may be skipped on the Spark.
- *The demonstration suite runs for a file that a deployment runs.* The check `static` records which watched files have other bytes than at the last pass of the suite on the host, and the gate sorts them. A file that this study added under `native/`, and a build list or README of a native tree that gained lines, is run by no deployment and read by no test of the suite: what could reach the demonstration from it is the build of its adapters, and the gate rebuilds both and has the guard compare their tools with the baseline (rules G3 and G9 of the plan). For those files the gate writes a `NOTE`, the suite stays owed in the words of the guard, and it runs at the end of the stage, where the plan puts it. Any other changed file, a frozen file, a native source of the baseline, a shared tool or a module of the suite, owes the suite before the patch is accepted, and the gate runs it as before: 25 minutes, without a GPU.
- *A launch that does not serve its UE is stopped early.* A launch is given 20 s for its start and the time its declared grants need at 100 grants a second, a sixth of the 600 that the cell issues, and never more than `launch_timeout_s`: about 26 s for 600 grants and 86 s for 6,600, where every launch was given 120 s.

**The one connection, in the unit gate.** Where the pinned source is present, the unit gate reads the four places of the pin the design rests on and fails if one of them changed: the fatal check in `connect`, the call of `connect` in `upper_phy_impl`, the single call of `set_rx_results_notifier` in `o_du_low_impl.cpp`, and the single call of `make_du_low` in `o_du_low_factory.cpp`. It then builds two executables with the compiler of the host and no OCUDU build. The first is the target `du_low_tap_test` of the DU build, with the wrapper of the pin compiled from its source. The second is a stand, `du/tests/du_handoff_stand.cpp`: `phy_handoff.cpp` as the DU compiles it, linked with `--wrap` for the symbol the build script names, between an object that plays the DU low factory of the pin and an object that plays its O-DU low. With a session, every result of the upper PHY reaches the ledger under the key of its grant and then the notifier of the pin, the decodes of a known-good grid end as `decoded` with equal bytes, and the report names the seam `receiver` as installed with its calls. Without a session the DU low of the pin is handed on as it is. A plan that asks for the tap on an executable without the route ends the process with status 2. The same objects linked without `--wrap` fail the case with a session, which shows that the pass depends on the interposition. The stand is no target of the DU build: that build links the receiver's side with the route to the estimate, which needs the device.

**The rules of the scheduler and of the MAC, in the unit gate.** `scheduled_blocks` is checked on 18 vectors of limits, among them the two configurations of the second run, which give no grant. Every arm of the shipped profile is shown to give exactly its allocation, and a profile with two equal sizes, or with a largest size under an allocation, is refused with what the scheduler would issue. `mac_reading` is checked on 25 PDUs, and every block of the shipped set is shown to be one the MAC takes nothing from. Where the pinned source is present, the gate reads the lines both mirrors rest on, in eleven files of the pin, and fails with the file and the line where one of them changed: the two assignments of the translator, the two defaults, `empty()`, `overlaps` and the intersection of `interval.h`, the cut and its use in `grant_params_selector.cpp`, the unpacking of a subPDU and the sizes of the control elements.

**What every launch leaves beside the grade.** `launch-<arm>.txt`, for every arm, whether it passed or not: the first 40 and the last 60 lines of `arms/<arm>/gnb.log`, the last 60 lines of `arms/<arm>/du.log`, and the first 24 offered grants, one line each, with frame and slot, blocks, bytes, DM-RS mask, admission, member, class, terminal state, the stage reached and the time from the grid to the result. The log of the DU is at the level info (`log.du_level` of the profile), so the start of `gnb.log` holds what the test mode said of its UE: `Injected F1 Setup Response`, `Injected DL RRC Message (rrcSetup)`, `All 1 UE(s) established`. The passing line of `admitted grants` names the most frequent grants outside the set with slot, blocks and reason. A run handed on without the directories of its arms therefore still shows what the scheduler did.

**The quick check.** `make du-check` runs `scripts/accept_s5_1.sh --quick`: the guard `static`, the unit gate of this ticket, the hold of the host, the DU build, the driver with its grade, the account and the recovered decode, and the release of the host. It runs neither suite, rebuilds no adapter of the demonstration and deploys nothing. Its evidence goes to `results/runs/s51-quick-*`, its last line says that it is no acceptance, and the full gate is still owed. It exists for the loop between a change of the DU and its first launch. The fourth run took under seven minutes, six of them in three launches that waited for grants; with the UE of every arm served, the fifth took 1 min 21 s.

The arms of `configs/integration/du_grants.json` alternate the two allocations with the tap off and on: `inner_off`, `wide_off`, `inner_on`, `wide_on`. `wide_off` issues 6,600 grants, more than 1,024 frames, so it passes the wrap of the frame number wherever the DU starts.

**Accept.** `grants.jsonl` and `radio.jsonl` account for every offered grant exactly once. Known successful payloads match bit for bit across the two arms. Reused and wrapped identities produce no join collision. This is a build acceptance: latency is recorded and not graded, and an unexpected value is a line of [the tuning ledger](HOST_TUNING.md).

## The demonstration guard

Every file of this sprint in the three native trees is new, so `static` reports them as `added` and the build list of the adapter as `wired`. No accepted source changed. `scripts/native_adapter.py` is not edited: the DU has its own script.

Two things follow from the added files, and the gate does both.

- The receipts of the two adapter builds bind every file of the adapter tree. Both are rebuilt (`make adapter-build`, `make adapter-build-o3`), and `built` compares the tools of the demonstration with the record afterwards. No tool of the demonstration links the new code.
- The guard reports the demonstration suite as owed on the new bytes. No deployment runs a file that the study added under `native/`, so the gate of this ticket [does not run the suite for them](#gate): the rebuild and `built` are the test of what they can reach. `make test-demo` runs at the end of the stage, and in this gate where a file changed that a deployment runs.

## The first run on the Spark

**What happened (2026-12-09).** `make accept-s5.1` on the Spark built the DU: 127 adapter tests passed, no compiler warning, the scheduler's side compiled without a header of a PHY, and the guard passed `static`, `built` and `deployed`. The grant set bound 12 transmit grids and the stimulus 48 received grids. Every launch of the DU then ended with status -6 before a record was written. All four arms said the same: `OCUDU FATAL ERROR: Results notifier already configured.`

**Root cause.** The receiver's side wrapped `ocudu::odu::make_o_du_low`. It let the pin build its O-DU low and then called `upper_phy::set_rx_results_notifier` on every cell, to put its tap in front of the notifier of the pin. The constructor of `o_du_low_impl` had made that connection already, and the upper PHY of the pin takes one: `upper_phy_rx_results_notifier_wrapper::connect` calls `report_fatal_error_if_not(!rx_results_notifier, ...)`, a check that is compiled into a release build as well. The process aborted inside `make_o_du_low`, on the first launch, before the scheduler ran. The design had been checked against the header of that wrapper, which shows a pointer and a `connect`, and not against its source, which holds the check.

**Correction.** The wrapped function is now `ocudu::odu::make_du_low`, and the adapter makes no connection of its own: [the DU low it hands on](#the-binary) carries the tap in the one connection the pin makes. Three things were added so that this class of fault is found before a launch, and so that a launch that fails says why where it is read:

- the three `du_low_tap_*` cases of [the DU build](#build) and the stand of [the unit gate](#gate), which run against the class of the pin itself;
- the end of both logs of a failed launch, as `NOTE` lines of the grade and of the gate's summary and as `du_grants/launch-<arm>.txt`, beside the grade and outside the directories of the arms;
- [the quick check](#gate), `make du-check`.

**What the first run did show.** The interposition works on the link of the Spark: the wrapped function of the adapter ran, which is where the abort came from. The configuration of an arm is accepted by the pin, and its upper PHY with the CUDA acceleration is built with it, because the process came as far as the O-DU low. Everything behind that point is still to be shown by a run: the scheduler's side, the ingress, the grants the scheduler issues, and the capture on live allocations.

## The second run on the Spark

**What happened (2026-12-09).** `make du-check` with the correction of the first run. The unit gate ran its 24 tests with none skipped, and the DU build passed with 130 adapter tests and no warning. All four launches started, built their O-DU low with one connection, ran in real time until the driver stopped them at its limit of 120 s, about 232,000 slots in 116 s, ended with status 0 and wrote their records. The scheduler's seam was entered 69,630 times and the ingress 162,512 times, 14 symbols for one uplink slot per frame. The scheduler issued two PUSCH grants on each arm of the allocation `inner`, in slots 17 and 18, over blocks 8 to 42 with the DM-RS mask 2180, and none on the arms of `wide`. No grant was a member of the set. 4 of 10 cases and 19 of 50 checks passed: the build, the grant set, the stimulus and the record of the fallbacks.

**Root cause.** The configuration of an arm named the allocation twice: as a region, `start_rb` and `end_rb`, and as a number of blocks, `min_rb_size` equal to `max_rb_size` equal to the blocks of the allocation. [The scheduler of the pin reads the two sizes as a half-open interval](#what-was-resolved-at-the-pin). `[24, 24)` and `[32, 32)` are empty, `get_ul_sched_context` returned without a grant in every slot, and nothing was logged: the application had accepted the values, and the scheduler treats an empty range as a slot in which the UE cannot be served. The two grants of the arms `inner` were the fallback scheduler's, issued while the test UE was being established, and it reads neither pair of limits. The configuration therefore plays no part in the arms of `wide` having seen none. The likely cause is the place in the frame at which the UE is created: the dummy radio unit takes its first slot from the clock of the host (`lib/ru/dummy/ru_dummy_impl.cpp`), and the launches were 121 s apart. That is an inference from the source; the log of the second run was at the level warning and does not show it. The log of the DU is at info from here on.

**Why it was not found before the launch.** The pair of sizes was written from the name of the keys and from the validation of the application, and the scheduler that reads them was not read. The same had been true of the region, which was read and found half-open. The double of the rehearsal took the blocks of a grant from the region and ignored the sizes, so the rehearsal passed with a configuration the pin serves with nothing. That is the fault of the first run in another place: a property of the pin taken from an interface and not from the code behind it.

**Correction.** The configuration of an arm names the region and no size. Beside it:

- `scheduled_blocks` of the reader is the rule of the pin, and a configuration under which the scheduler would not issue an allocation is refused when the profile is loaded and when the configuration of an arm is written, before anything is launched;
- the double of the rehearsal issues what that rule gives, and none where it gives none: the configuration of the second run, rehearsed, now runs until it is stopped and fails the checks it failed on the Spark;
- the unit gate reads the lines of the pin that the rule rests on;
- the order of the stimulus classes has a length of seven, and a known payload is a block the MAC takes nothing from, both of which matter only once the scheduler grants: see [Stimulus](#stimulus) and [the declared set](#the-declared-grant-set-and-the-launch-profile);
- every launch leaves [its logs and its first grants](#gate) beside the grade, and the log of the DU holds the lines of the test mode.

**What the second run did show.** The correction of the first run holds: one connection, and a DU that runs. `du_gnb` keeps real time on the Spark with the dummy radio unit, stops on a signal with status 0 and writes its records behind the stop. The scheduler's seam, the receiver's seam and the ingress seam are entered on the live DU, and the binding lists grants of the scheduler with their shapes and reasons. The upper PHY takes the path `host grid copy` for the grid of a slot: `gnb.log` says `PUSCH GPU grid path selected: host grid copy; CUDA-visible reader prepare failed.` once, at the first PUSCH. Still to be shown by a run: that the scheduler of the cell issues the declared grants, that the stored grids decode on the DU, and the capture on live allocations.

## The fourth run on the Spark

**What happened (2026-12-09).** `make du-check` with the correction of the second run, at commit `a487ca9`, run `s51-quick-spark-ecf8-20261209T174312Z`. The third run had lost its directory to a deletion while its driver ran and showed nothing of the DU. In the fourth, `wide_off` passed every check: 6,600 grants in 11 s through the wrap of the frame number, 4,719 of them members of the set, 4,045 known payloads decoded to their bytes and 674 grants of the CRC failure fixture failed, no stale read and no join collision. The stored grids decode on the DU, and the scheduler of the cell issues the declared grants: blocks 10 to 41 with the DM-RS mask 2052 in the slots 7, 8, 9, 17 and 18, and blocks 26 to 41 in slot 19 above the PRACH. `inner_off`, `inner_on` and `wide_on` each saw two grants of the fallback scheduler, in the slots 17 and 18 over blocks 8 to 42 with the DM-RS mask 2180, and then none for 116 s, until the driver stopped them. One uplink slot per frame still carried the periodic PUCCH of the UE. 5 of 10 cases and 26 of 50 checks passed.

**Root cause.** A defect of the pinned scheduler that the test mode of the DU-high reaches in some launches and not in others: [the corrected scheduler](#the-corrected-scheduler) says how. `wide_on` and `wide_off` had the same gNB configuration, byte for byte but for the name of the log, so no key of the configuration separates a launch that passed from one that did not. What separates them is in `gnb.log`: the three launches that starved say `All 1 UE(s) established` 1.5 ms after `Injected DL RRC Message (rrcSetup)`, and the launch that passed says it 5.9 ms after. In the first case the ConRes CE and the SDU of the RRC setup went out in one PDSCH, the test mode confirmed the configuration in that slot, and the HARQ-ACK that completes the contention resolution arrived behind it. In the second the ConRes CE went out alone, the SDU waited for its HARQ-ACK, and the order was the one of a UE on the air. The second run on the Spark had shown the same split, two arms with the two grants of the fallback scheduler and two without, and it was put down to the place in the frame without being followed.

**How it was confirmed.** By running it, and not by reading alone. The scheduler of the pin was built on a development host and driven through its own test simulator with the events of the test mode, in their order, over 40 places of the TDD pattern at which the UE is created. In every run in which the ConRes CE and the SDU shared a PDSCH, 17 of the 40, the UE was given two grants of the fallback scheduler (one in one run, none in two) and no grant of the slice scheduler in 2,400 slots, while its PUCCH went on. In every other run it was given about 716. With the configuration confirmed 40 slots later, as a UE on the air confirms it, every run was served. With the object of the corrected source linked in front of the archive, all 40 runs were served, and the link map held the corrected object and not the member of the archive. The gNB of the pin, as it is and with no adapter, was then built on that host without a CUDA device and launched eight times on the gNB configuration of the fourth run. Four launches said `All 1 UE(s) established` 1.1 to 1.7 ms after the RRC setup, logged the confirmation of the configuration ahead of the acknowledgement, and issued two PUSCH grants in five seconds. The other four said it 5.4 to 8.0 ms after and issued about 2,100. So the starvation is the pin's own and needs no part of this study. `du_gnb` with the correction was served in ten launches of ten without a plan, three of them in the order that starves the pin, at 600 grants per second from the first grant to the stop. With the plans and the stored grids of `wide_off` and `inner_off` of the fourth run, shortened to 600 grants, the tap off and the receiver of the pin on the CPU, seven launches of seven closed at 600 grants: four in the order that starves the pin, each with one call of the seam `scheduler_attach` and the two grants of the fallback scheduler ahead of the declared ones. In all seven the reader of this ticket found no violation, and every admitted grant ended as its class of stimulus says: 364 to 370 known payloads decoded to their bytes and 60 or 61 grants of the CRC failure fixture failed, per launch. The arm `inner` was issued blocks 10 to 33 with 576 bytes and the DM-RS mask 2052 in the slots 7, 8, 9, 17 and 18, as its profile predicts. These launches ran without a device: they show the scheduler, the binding, the ingress and the account, and nothing of the tap.

**Why it was not found before.** Three launches of the second run and the launches of the first had failed for other reasons, each of which hid this one, and the second run's split of two arms against two was explained by a guess. The rehearsal double grants as the configuration says and knows nothing of an attach. The defect is not in an interface of the pin, and no reading of the configuration finds it: it shows in the order of two events of the scheduler's event queue.

**Correction.** `du_gnb` is built with the corrected source of the one function, and its report names the seam `scheduler_attach`. Beside it:

- the driver requires the correction in the binary, in its check `scheduler path`, and notes under an arm how often it acted;
- the unit gate reads the six places of the pin the correction rests on, applies the hunk to the pinned file and compiles the result as the DU does, and the DU build reads its own link map;
- a launch whose UE is not served is stopped after about half a minute;
- the gate runs the twin suite once and the demonstration suite for a file that a deployment runs: see [the gate](#gate).

**What is still to be shown by a run.** On the Spark, the arms of the allocation `inner` with grants: they were served on the development host, with the receiver of the pin on the CPU. And the capture of the receiver's estimate on live allocations with its parity, which is the two arms with the tap on: they need the device and have run nowhere with a UE that was served. Both were shown by the sixth run: [accepted on the Spark](#accepted-on-the-spark).

## Accepted on the Spark

`make accept-s5.1` on `spark-ecf8` at commit `c9f3881`, run `s51-spark-ecf8-20261209T190901Z`, 2026-12-09 from 19:09:01 to 19:13:56 UTC, in the sixth run of the ticket on the Spark: a build acceptance. 107 gate lines: 96 passed, 11 are notes, none failed and none was skipped. The quick check had passed at the same commit from 19:06:39 to 19:08:00 UTC, run `s51-quick-spark-ecf8-20261209T190639Z`: 66 lines passed, seven are notes and three steps were left out as a quick check leaves them out.

| Step | Recorded |
|---|---|
| Guard `static`, and the sort of what it named | Every group has the bytes of the record. The suite is owed for 13 files, each added by the study under `native/` or a README that gained lines: not run by this gate. Under a second |
| Twin suite | 143 tests in 78.7 s, none skipped |
| Host | State `a524f90f6c43a13a`. Not a quiet host: a desktop session with six graphics clients, two browsers among them, and one other compute client on the GPU. The tuning ledger holds no line. The host was free, and the run held it |
| Adapters | The control adapter and the O3 adapter rebuilt and verified; 22 cases of the new cores passed in the control build |
| DU build | `du_gnb` `d4d5752fd472` against the patched receiver: 131 adapter tests, no compiler warning, 17 upstream symbols of the scheduler's side in 14 files and none of a PHY. The corrected object of the scheduler, compiled with the recipe of the pin's own target (`-mcpu=neoverse-v2 -O3`), is linked in place of the member `ue_event_manager.cpp.o` |
| Guard `built` | The six tools of the O3 adapter have the bytes of the record, the sensing core verifies, and the nine units and the recorded inputs are those of the record |
| Driver | 10 of 10 cases, 50 of 50 checks, hardware gate closed, 41 s |
| Readers | The account with `wc` and `sort`. One decode with `sha256sum`: grant `du.1.2847.0.4660` of the member `inner-s07`, 576 bytes, with the digest of its original transport block |
| Guard `deployed` | 16 visits function. 13,431 of 13,431 released blocks decoded to their original bytes on the resident CUDA path. The 78 fixed counts, the schemas, the launch specifications and the tools are those of the record, and 319 of 319 windows have its logit at a largest difference of 0. 2 min 43 s |
| Sources | At the locked revisions after the runs |

**The four launches.** Each started as the split `monolithic` with the ingress `upper_phy_grid` at `ru_uplink_symbols`, closed itself at its declared grants and ended with status 0.

| Arm | Offered | Members admitted | Decoded to their bytes | CRC failure fixture, failed | Outside the set | Of those: slot 19, with UCI |
|---|---|---|---|---|---|---|
| `inner_off` | 600 | 443 | 380 | 63 | 157 | 100, 57 |
| `wide_off` | 6,600 | 4,725 | 4,050 | 675 | 1,875 | 1,100, 775 |
| `inner_on` | 600 | 425 | 364 | 61 | 175 | 100, 75 |
| `wide_on` | 600 | 444 | 381 | 63 | 156 | 100, 56 |

`grants.jsonl` and `radio.jsonl` of an arm each hold as many lines as grants were offered, under as many different keys, and `wide_off` passed frame 1023 while its absolute slot went on counting. In every arm five of the six members of its allocation were issued, in the slots 7, 8, 9, 17 and 18, at the MCS index 10 with the DM-RS mask 2052: blocks 10 to 33 with 576 bytes, or blocks 10 to 41 with 768 bytes. Every admitted member ended as its class of stimulus says, and the CRC that the receiver reported below the MAC is true for every known payload and false for every grant of the CRC failure fixture, with the tap off and on. No grant was offered too late and none was retransmitted. No read was stale, and no result was stale or doubled. 144 to 149 grants per launch were issued behind the close of the ledger, in the quarter second in which the application stops, and their results attach to nothing.

**The tap on live allocations.**

| | `inner_on` | `wide_on` |
|---|---|---|
| Members admitted | 425 | 444 |
| Decodes the capture expected | 411 | 422 |
| Estimates captured, copy stream `producer` | 411 | 422 |
| Absent, refused, failed | 0, 0, 0 | 0, 0, 0 |
| Members not captured: the capture of the grant before them was still open | 14 | 22 |
| Counter `skipped`: every grant that met an open capture, a member or not | 33 | 42 |
| Estimates of PDUs nobody expected, never copied | 332 | 321 |
| Estimates kept | 40 | 40 |

With the tap off no capture was opened and no estimate was written. The 20 pairs of member and class were admitted and decoded in both arms of an allocation, each with one outcome, one true CRC and the DM-RS mask of its member. The decoded bytes of the five members that both arms kept are the same file in both arms and have the SHA-256 of the original transport block.

**Parity on live allocations.** The estimate that the receiver left, against the matched estimator on the stage O2 of the stored grid of the same grant, under the tolerance classes of `configs/integration/native_estimate.json`: 68 estimates, all within their bound, at an NMSE of 4.0e-09 over their 91,392 samples.

| Class | `inner_on`: estimates, largest NMSE | `wide_on`: estimates, largest NMSE | Bound |
|---|---|---|---|
| `flat` | 12, 0 | 12, 0 | 1e-06 |
| `varying` | 10, 1.651e-10 | 11, 2.538e-09 | 1e-06, or 0.25 of the effect of smoothing |
| `noisy` | 12, 1.145e-08 | 11, 1.309e-08 | 1e-06, or 0.25 of the effect of smoothing |

**What the accepted run says beyond its grade.**

- *The correction of the scheduler is linked and did not act.* Every report names the seam `scheduler_attach` as installed, with no call. In the four launches of the quick check and the four of the gate, `gnb.log` says `All 1 UE(s) established` 5.4 to 7.0 ms after the RRC setup, the order of a UE on the air. In the fourth run three of four launches had said it after 1.5 ms. Why none of the eight took that order is not established: the binary differs from that of the fourth run by the corrected object and the seam that counts it, and a quick check records no host state, so the load of the host in the fourth run is not known. The correction has acted on a development host alone, where every launch that took the order was served. The first launch on the Spark that takes it writes a `NOTE` under its arm with the count.
- *What moves the order on the DU.* The test mode asks for its UE at a slot count that is a multiple of `ue_creation_stagger_slots`, ten by default, which is one period of the TDD pattern here. The request therefore falls at one place of the pattern in every launch, and what is left to differ between two launches of one configuration is the time the creation takes through the executors of the DU-high: the procedure `UE Create` took 0.4 to 1.4 ms in the twelve launches of the fourth, fifth and sixth run, against a slot of 0.5 ms. Which of those times end with the ConRes CE and the SDU in one PDSCH was not measured on the DU: its scheduler logs at the level warning there. The 40 places of [the fourth run](#the-fourth-run-on-the-spark) are the slots in which the scheduler itself is given the UE, in its own test simulator.
- *What the cell issues.* 600 grants a second, of which 71 to 74 percent were members. Of 600 grants, 100 are the PUSCH of slot 19 beside the PRACH and 56 to 75 carry UCI, most of them in slot 8. A PUSCH with UCI was decoded without the accelerated path of the receiver, by the receiver's own flag: `resident` is false in `radio.jsonl` for every such grant and true for every other. No member carries UCI, so every admitted member was decoded on the accelerated path.
- *Slot 19 of `inner` lies above its region,* as [the paragraph on slot 19](#the-declared-grant-set-and-the-launch-profile) says: blocks 35 to 50, in 100 of 100 frames of both arms.

**Recorded, not graded.** From the grid of a slot to its result, by `t_deliver_ns` and `t_complete_ns` of `radio.jsonl`, over every result of an arm, in us, with the 99th percentile by nearest rank:

| Arm | Results | Median | 99th percentile | Longest |
|---|---|---|---|---|
| `inner_off` | 600 | 251 | 2,916 | 7,655 |
| `wide_off` | 6,600 | 246 | 687 | 894 |
| `inner_on` | 600 | 242 | 638 | 696 |
| `wide_on` | 600 | 251 | 706 | 943 |

The scheduler offers a grant 2.5 ms, five slots, ahead of the grid of its slot. `inner_off` holds one stall: seven results among ten grants in a row took 2.9 to 7.7 ms, at the time the radio unit logged six late requests, and no other result of the run took 1 ms. The host was not quiet. No tripwire is declared for the DU, and the tuning ledger holds no line: the stall is a candidate line whose owner is the host, to be appended on the Spark, where a second launch can say whether it repeats. The medians of the deployment behind the gate, `concurrent`, now and in the record: PUSCH service 178.2 and 178.4, cuSense boundary 146.2 and 150.2, first sample to decision 1,764.7 and 1,769.7, and no tripwire was passed.

**Where the evidence is.** The run directories of the accepted run and of the quick check before it are on the Spark under `results/runs/`, which Git ignores. The directories of the first and of the third run were moved away on 2026-12-09, the third while its driver ran, which is how that run was lost: a run directory is not moved or removed while its gate runs.

**Open behind the acceptance.**

- The demonstration suite is owed on the Spark and runs when stage T1 ends: `make test-demo`.
- A launch on the Spark in which the correction of the scheduler acts. S5.3 launches the DU often and keeps the count.
- The ring and the timed mode on the DU, the handles prepared before the run and the one capture at a time: the three limits of [O3 on the DU](#o3-on-the-du), for S5.3.
- `prach.prach_config_index: 145`, which would free slot 19 in 15 frames of 16, was not tried.
- The gate does not yet say in one line that its run directory is gone, where one is removed under it.

## If the scheduler issues other grants

The allocations of the profile were a prediction from the pinned source. The accepted run confirmed it in the five member slots of both regions and showed one exception, in [slot 19](#the-declared-grant-set-and-the-launch-profile) of the region `inner`. A new profile or a second cell is a prediction again. If an arm fails its check `admitted grants`, the line names the shapes the scheduler issued, and `arms/<arm>/account.json` lists every one with its count: slot, blocks, MCS, transport block size, symbols and DM-RS mask, with the reasons. Change the allocations of `experiments/splits/gnb_monolithic.json` to what was issued, or the region the arm asks for, and run the gate again. The profile is a file of the study and is not frozen.

If the DU ends with decodes marked `late` or `missing`, the host did not keep the pace of the slot. `time_scaling` of the configuration slows the dummy radio unit: 2.0 doubles every slot. It is a build acceptance, so the factor is recorded and the run is not graded on it.

If an arm is stopped by the driver and its account holds no grant, the scheduler of the cell issued nothing. Read the start of `gnb.log` in `launch-<arm>.txt`: without `All 1 UE(s) established` the test UE was not set up, and with it the scheduler had a UE and no grant it may issue, which is what the limits of `cell_cfg.pusch` decide. If its account holds one or two grants with the DM-RS mask 2180 and nothing behind them, the UE was established and then served no more: that is [the attach order](#the-corrected-scheduler). Read the seam `scheduler_attach` in `arms/<arm>/du/du_run.json`. With `installed` false the binary is not the DU of this build: rebuild it with `make du-build`. With `installed` true and `calls` at 1 the correction acted and something else stopped the grants, and `launch-<arm>.txt` is what to hand on.

Where a launch does not end as declared, the driver prints the last six lines of `arms/<arm>/du.log` as `NOTE` lines under the failed check. [`launch-<arm>.txt`](#gate) is written for every launch. Hand the directory of the run on without `arms/` when it is too large: the grade, `du_account.json` and the four launch files say what the scheduler issued and how each grant ended. For a fault in the first decodes, add `arms/inner_off/du/` without its directory `decoded/`, and `arms/inner_off/gnb.log`.

If an arm fails its check `launch` and `arms/<arm>/du.log` ends with `Could not stop application after 5 seconds. Forcing exit.`, the application of the pin did not stop within its own limit and was killed before the records were written: the records are written when the application unit is destroyed, behind the stop of the DU. Run the gate again on a host that is free; the hold of the gate keeps a deployment of the demonstration away, and the quiet-host note of the gate names what else runs.

If `du.log` ends in a refusal of the configuration, the line names the option. The configuration of an arm is `arms/<arm>/gnb.yml`, written from the tree `configuration` of the launch profile; the same file starts the gNB of the pin by hand: `ISAC_DU_PLAN=arms/<arm>/plan.json build/ocudu-du-o3/du/du_gnb -c arms/<arm>/gnb.yml`, with a new, empty `output_dir` in the plan.
