# Launch profiles of the splits

A launch profile is a `split-profile/v1` file. It names one deployment of the pinned DU: its binary, its split, its ingress adapter, the build options it requires, its cell, the grant set its scheduler may issue, and its gNB configuration. [Sprint 5.4](../../docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-4) owns this directory. The reader is `src/ocudu_cuda_isac/episodes/du_grants.py`, and the contract is in [docs/interfaces/DU_GRANTS.md](../../docs/interfaces/DU_GRANTS.md).

| File | Split | Binary | Ingress adapter | Cell | Built with |
|---|---|---|---|---|---|
| `gnb_monolithic.json` | `monolithic`: CU and DU in one process | `du_gnb` of `build/ocudu-du-o3` | `upper_phy_grid` at `ru_uplink_symbols` | `demo_20mhz` | Sprint 5.1, DT-02 |
| `grants/du_base_51prb_4rx.json` | | | | | The base grant of the declared set. It is a record of the study: the grant records of the demonstration in `configs/grants/` are frozen and are not read here |

Split 8 and split 7.2x are added by DT-04, and each profile is stated at the second cell by DT-07.

## What a profile must say

- **Binary, split and ingress adapter.** The adapter must be the one of the split. A profile whose split differs from the split the binary names at startup fails.
- **Build options.** Every option set to `true` must be an option of the build the binary comes from. A build without it is rejected with the option's name.
- **Carrier.** The subcarrier spacing, the grid size, the receive ports and the uplink slots of a frame.
- **Grant set.** The base grant, the slot indexes, the allocations, one MCS and the redundancy version 0. The set is expanded into one grant record per slot and allocation, and the fixture adapter of Sprint 2.1 generates the transmit grid of each before a run. A grant of the scheduler outside the set ends as `no_stimulus`.
- **Configuration.** The gNB configuration as a tree. The driver writes it as YAML for each arm of a run and adds the region the scheduler is held to, the log file and the dummy radio unit.
- **PUSCH limits the scheduler of the pin can serve.** The region of an arm is `start_rb` and `end_rb` of `cell_cfg.pusch`, written by the driver. `min_rb_size` and `max_rb_size` are a half-open interval in the scheduler of the pin, `[min, max)`, which it cuts with `[0, blocks of the region)`: two equal values, or a smallest size that is the size of the region, leave it no grant to issue, and it says nothing. A profile leaves both out. The reader refuses a profile under whose limits the scheduler would not give a UE with a full buffer every allocation of the set, and names what it would give instead.

## The monolithic profile

The cell is that of the demonstration: 20 MHz at 30 kHz, 51 resource blocks, four receive ports, PCI 1. The TDD pattern is the default of the pin for a TDD band: six downlink slots, one special slot and three uplink slots in ten, so the uplink slots of a frame are 7, 8, 9, 17, 18 and 19. The test mode of the pin creates one test UE with the RNTI 4660 and PUSCH active. PDSCH is off, so no acknowledgement is multiplexed on a PUSCH.

The two allocations are blocks 10 to 33 and blocks 10 to 41. Both lie inside the band, clear of the PUCCH resources the pin places at its two edges. If the scheduler of the pin issues other blocks than a profile declares, the account of the run lists what it issued, and the allocations here are changed to it: this file is not frozen.

The PRACH of the pin's default configuration takes blocks 8 to 25 of slot 19 in every frame, with its guard. A PUSCH of slot 19 is given the blocks of its region above them, or blocks above the region `inner`, where the pin searches beyond `pusch.end_rb`, and is a grant outside the set, so the members of slot 19 are declared and not issued, and five uplink slots of a frame carry members. The log of the DU is kept at the level info, `log.du_level`, for the few lines the test mode writes about its UE; every other log stays at warning.

Timing label: `wall_clock_du_pacing`. The dummy radio unit of the pin supplies timing and load only, and cannot close a parity cell by itself: the stored grids come from the ingress adapter.
