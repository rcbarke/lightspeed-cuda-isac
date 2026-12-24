# Carrying the study to Aerial's L1 and over the air

**Where this starts.** The digital twin study has built the sensing core, its chains, the adapters, the calibration, the campaign and the reduction, on DeepSig-OCUDU and on Aerial Framework. [DEVELOPMENT_DIGITAL_TWIN.md](DEVELOPMENT_DIGITAL_TWIN.md) **What this document builds.** Paper 2, protocol B: a hardware-in-the-loop evaluation of the same core beside Aerial's L1. It climbs in four steps, and each keeps what the step before it could prove: a connected UE on the receiver of paper 1; Aerial's L1 on the bench, driven by its own emulators from the episodes of the twin; Aerial's L1 loaded by emulated radios and UEs; and Aerial end to end over the air, with an O-RU, a grandmaster, a core and commercial UEs, scored beside cuSense and beside NVIDIA's released SRS chain. **When it starts.** Stages H0 to H2 need no radio and start as their equipment is in the lab. Stage H3 starts when the WNC O-RU and the Fibrolan Falcon-RX grandmaster are received. Until then its Integrate steps are recorded as blocked on hardware. **How it ends.** As paper 1 does, and in its order: when everything is verified to work, tuning and the calibration of the service levels on each Aerial host (S4.6, performed a second time), the freeze of protocol B, a campaign, its reduction, and a last sprint that analyzes every run and draws the figures.

**Names used here.** ACAR is Aerial CUDA-Accelerated RAN: Aerial's L1 with its control plane, its Data Lake and its E3 Agent. Aerial-OCUDU is that L1 under OCUDU's L2 over FAPI. It is the aim of this document (confirmed 2026-12-07): the pairing is released in an OCUDU branch and is not yet documented, so its bring-up is written down here as it is made. The Aerial Testbed is the end-to-end system NVIDIA documents, with OAI's L2 and core. It is the labeled fallback. [Product description](https://docs.nvidia.com/aerial/testbed/latest/text/product_description/index.html) RuSIM is the lab's Keysight emulator of O-RUs and UEs on the open fronthaul. [Product page](https://www.keysight.com/us/en/product/P8822S/rusim-over-o-ran-fronthaul.html) The dApp is the adapter of S11.2 around the unchanged sensing core. The SDK is the pinned Aerial ISAC SDK, NVIDIA's SRS sensing library with its two dApps, which the twin runs unmodified as a baseline (S6.15).

**Ticket IDs are names, not positions,** as in the two other documents. S6.10, S11.1, S11.3 and S11.4 are carried here with every bullet they had. S11.2 is built in the twin, and its live half is here. Four tickets are new: S11.6 to S11.9. Seven are performed a second time on the Aerial hosts and keep their cards in the twin document: S5.6, S4.6 and S9.1 to S9.5. The order of work is the stage, H0 to H4. [Where every ticket is](DEVELOPMENT.md#every-ticket)

**An implementation index is the order of work (added 2026-12-08).** This document numbers its own work OTA-01 to OTA-20, as the twin document numbers its work DT-01 to DT-60. An index is one instruction to a coding agent, with one acceptance. It is broader than a ticket ID: it can hold a ticket, one pass of a ticket, the second performance of a ticket whose card is in the twin document, or work that no ticket holds. No ticket ID changed. [Implementation index](#implementation-index)

**Three rules hold in every stage.**

1. **The demonstration and the twin stay as they are.** The guard of S4.7 holds here too. An Aerial host is another machine or another state of a machine, and what it needs of a host is a host change under rule G7 of the twin document. [Rules](DEVELOPMENT_DIGITAL_TWIN.md#the-demonstration-stays-deployable)
2. **Nothing new in the core.** What this document adds is an adapter, a profile or a procedure of the lab. A change of the sensing core, of a record schema, of the calibration or of the reduction is a finding that goes back to the twin as its own patch, with its gate, and is then rebuilt here by S0.4.
3. **A result stays with the rung that produced it.** A paired, noise-identical claim is made on replayed episodes, in the twin or on the bench of H2. A claim about propagation is made on captures. A capture is never used for a paired receiver-stage claim, and a replay is never restated as an over-the-air result.

## Choose a sprint

| Stage | Needs | Index | Sprints, in build order | Exit |
|---|---|---|---|---|
| [H0 · Receive the equipment and confirm what moves](#stage-h0) | The equipment as it arrives | OTA-01 | S11.6 inventory | Every device is recorded with what it exposes, and the ledger of the twin is confirmed against it. |
| [H1 · Attach a UE to the receiver of paper 1](#stage-h1) | One Spark, and a second on loan for its last step | OTA-02 to OTA-04 | S6.10 software UE · the downlink of S6.9 at split 8 · the arm of S7.3 with a core, on a second loan | The replayed UE is checked against a UE that attaches, registers and is scheduled, on the receiver that produced paper 1. The two cells of the twin that waited for that UE are run. |
| [H2 · Run Aerial's L1 without a radio](#stage-h2) | The Aerial host and its NIC. The emulator. | OTA-05 to OTA-08 | The Aerial pins and the host chain of S0.4 · S11.7 bench · S11.8 emulated radios and UEs | The L1 is proven on this host with no project code. The episodes of the twin pass through it. OCUDU's L2 is brought up above it over FAPI, against emulated UEs. The dApp runs under emulated load. |
| [H3 · Run Aerial end to end over the air](#stage-h3) | The O-RU, the grandmaster, a core, UEs and the authority to transmit | OTA-09 to OTA-13 | S11.1 host baseline · S11.9 UEs · S11.2 live · S11.3 captures · the baseline cell on the radio | A registered UE carries traffic through the cell with no project code, then with the dApp, and labeled sessions are captured. |
| [H4 · Calibrate, freeze, measure and write](#stage-h4) | The hosts of H2 and H3 | OTA-14 to OTA-20 | S5.6 and S4.6 again · the arms of S11.4 · S9.1 protocol B · S9.4 · S9.2 · S11.4 · S9.5 · S9.3 | Paper 2: the comparison with cuSense and with the released SRS chain, and the figures, by the procedure of paper 1. |

The order is that of paper 1 (decided 2026-12-07): H0 to H3 verify that everything works, on training and validation data and under proposed levels, and H4 tunes, calibrates, grades and writes. The [implementation index](#implementation-index) gives that order one step at a time.

## Implementation index

Added on 2026-12-08. The index is the order of work of this document, OTA-01 to OTA-20. It is read and used as [the index of the twin document](DEVELOPMENT_DIGITAL_TWIN.md#implementation-index) is, which says what an index is, what a coding agent reads for one, and how a row closes. One index is one instruction: *Build implementation index OTA-02 of docs/dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md.* Three things differ here.

1. *Starts from* names indexes of this document and indexes of the twin document (DT), and never a later index of this one. An index of the twin that is named must be accepted there first.
2. Seven tickets are performed here a second time and keep their cards in the twin document. Their rows name the section of this document that says what an Aerial host changes, and the agent reads that section with the card.
3. A step whose equipment has not arrived is recorded as blocked on hardware, with its Unit work done on recorded data, and the next index that does not need that equipment is taken.

The demonstration suite runs after the last index of a stage, as [the two unit suites](DEVELOPMENT.md#two-unit-suites) say: after OTA-01, OTA-04, OTA-08, OTA-13 and OTA-20.

| Index | Stage | Tickets | What the step builds | Starts from | Closes when | Accepted |
|---|---|---|---|---|---|---|
| OTA-01 | H0 | S11.6 | [S11.6](#s11-6): its Build and its Unit, then the record filled as each device arrives and the ledger of the twin confirmed row by row. The step stays open until the last device is recorded, and a later step starts on the rows it needs. | DT-05 | `ota_inventory.json` with no `to_confirm` left in the ledger | |
| OTA-02 | H1 | S6.10 | [S6.10](#s6-10) whole: the UE registry, the channel broker, the attach and the comparison with the replayed UE, on one Spark. | DT-04, DT-09, DT-18 | `make accept-s6.10`, or the pairing recorded with its reason | |
| OTA-03 | H1 | S6.9 | [The downlink of S6.9 at split 8](#s6-9-downlink): PDSCH and PDCCH DM-RS through the broker of OTA-02, with the software UE's decode outcome. | DT-10, OTA-02 | The gate of S6.9 with the configuration of that path: `source_matrix.json` gains its rows | |
| OTA-04 | H1 | S7.3 | [The arm of S7.3 with a core](#s7-3-core), on two Sparks: the core deployed and idle, the core active, and the control that holds the core fixed. It needs a second loan. | DT-47, OTA-02 | The gate of S7.3 with the configuration of those arms, or the step recorded as blocked on the loan | |
| OTA-05 | H2 | none | The Aerial reference pins at the release that the lab's Aerial host runs, where [DT-22 of the twin](DEVELOPMENT_DIGITAL_TWIN.md#aerial-pins) did not already move them to it. | OTA-01 | The pin check and both unit suites pass at the pins of the lab's release, or the record that they already hold it | |
| OTA-06 | H2 | S0.4 | The host chain of S0.4 on the Aerial host, with the role it needs: the core and its engines are rebuilt and the artifacts copied by hash. | DT-29, OTA-05 | `host_chain.json` of the Aerial host | |
| OTA-07 | H2 | S11.7 | [S11.7](#s11-7) whole: the L1 alone, with its export on, and with the dApp, then the episodes of the twin through it and the parity of three receivers. | DT-23, DT-27, OTA-06 | `make accept-s11.7`, build accepted | |
| OTA-08 | H2 | S11.8, S11.1, S5.1 | [S11.8](#s11-8) whole, with the two things it pulls forward: the pin of OCUDU's FAPI branch that the Build step of S11.1 asks for, and the move of the DU-high part of the binding of S5.1 by its list of symbols. | OTA-07 | `make accept-s11.8`, build accepted, with the record of the bring-up | |
| OTA-09 | H3 | S11.1 | [S11.1](#s11-1): the radio, the grandmaster, a core and commercial UEs on the pairing of OTA-08, with no project code. | OTA-01, OTA-08 | `make accept-s11.1` | |
| OTA-10 | H3 | S11.9 | [S11.9](#s11-9) whole. | OTA-02, OTA-09 | `make accept-s11.9`, build accepted | |
| OTA-11 | H3 | S11.2 | [The live half of S11.2](#s11-2-live): the dApp beside the live L1. | DT-23, OTA-10 | `dapp_run.json` of the live run | |
| OTA-12 | H3 | S11.3, S6.1 | [S11.3](#s11-3) whole. The survey of the room goes to S6.1 as the scene `lab_room`, and the twin traces the trajectories of the sessions in it. | OTA-11 | The `capture_manifest.json` of every session | |
| OTA-13 | H3 | S11.1, S5.4 | [The baseline cell on the radio](#s11-1): DeepSig-OCUDU at split 7.2x on the same O-RU and UEs, captured by the procedure of OTA-12. It is time-boxed, and no later index waits for it. | DT-07, OTA-12 | Its sessions captured, or the cell recorded with its reason | |
| OTA-14 | H4 | S5.6, S4.6 | [The second performance of S5.6 and S4.6](#s4-6-again): on the bench, under emulated load and on the live cell. | OTA-12 | A `slo_calibration.json` for each host and sharing mode | |
| OTA-15 | H4 | S11.4, S6.15 | [S11.4](#s11-4): its Build and its Unit, and every arm trained and frozen: arm C named by hash from the findings of paper 1, arm D fitted in the twin's `lab_room`, arm E at its operating point. | DT-50, OTA-12 | Every arm frozen by hash | |
| OTA-16 | H4 | S9.1, S9.4 | [The freeze of protocol B](#second-performance-of-s91-to-s95): the list rehearsed on validation data, then S9.1 a second time. | OTA-14, OTA-15 | Protocol B archived by hash | |
| OTA-17 | H4 | S9.4 | The campaign of protocol B: the replayed cells of H2 and the sessions of H3. | OTA-16 | The record of the campaign | |
| OTA-18 | H4 | S9.2 | The reduction, with the radio outcome from the L1's CRC stream and from verified delivery. | OTA-17 | `outcomes.jsonl` and `metrics.json` | |
| OTA-19 | H4 | S11.4 | The Integrate and Accept steps of S11.4: the comparison with cuSense and with the released SRS chain. | OTA-18 | `cusense_comparison.json` | |
| OTA-20 | H4 | S9.5, S9.3 | The analysis, the approved figure plan, the figures, the claim map and the independent rerun. Paper 2 closes. | OTA-19 | `independent_rerun.json` | |

**Where a step is not printed as a card of its own.** OTA-03 and OTA-04 are [the two sections behind the card of S6.10](#s6-9-downlink). OTA-05 is the step of the twin document on [the Aerial reference pins](DEVELOPMENT_DIGITAL_TWIN.md#aerial-pins), at the release of the lab. OTA-06 is the card of [S0.4](DEVELOPMENT_DIGITAL_TWIN.md#s0-4). OTA-13 is the bullet of [S11.1](#s11-1) on the receiver of paper 1 on the radio. The steps that perform a ticket of the twin a second time, OTA-14, OTA-16 to OTA-18 and OTA-20, are described in [stage H4](#stage-h4).

## What is reused and what is new

The aim is that this document is short work. Every stage is written against that aim: what a ticket reuses is named first, and what is new is one adapter, one profile or one procedure.

| Ticket | Reused unchanged from the twin | Rebuilt per host | New here |
|---|---|---|---|
| S11.6 | The ledger of S11.5, the capability table of S6.8 | Nothing | The inventory record and the confirmation of the ledger |
| S6.10 | The ZeroMQ build of S5.4, the scheduler binding of S5.1, the scenes, the splits and the frozen models | Nothing | The UE registry, the channel broker, the attach and the comparison |
| S6.9, the downlink at split 8 | The sources and the records of S6.9, the broker of S6.10, the ZeroMQ build of S5.4 | Nothing | The path through the broker and the UE's decode outcome |
| S7.3, the arm with a core | The transports, the flow counters and the launch profiles of S7.1 to S7.3, the software UE and the core of S6.10 | Nothing | Three launch profiles, and a second loan |
| S11.7 | The stimulus of S10.2, the dApp adapter of S11.2, the core, the parity of S10.3, the host chain of S0.4 | The core and its engines | The launch profile of the L1 and a third receiver in the parity |
| S11.8 | The dApp adapter, the KPI stream, the states of the scorecard, the pair checkers, the grant binding of S5.1 by its list of symbols | Nothing | The pin of OCUDU's FAPI branch and the record of its bring-up, the run sheet and the load profiles |
| S11.1 | Everything, with the pairing that S11.8 brought up | Engines, the background template, the normalizer, the calibrated levels | The launch profiles of the radio and the L2 entries |
| S11.9 | The UE registry of S6.10 | Nothing | The UE entries and their capability table |
| S11.2, live | The adapter and the core | Nothing | The live run |
| S11.3 | The capability table of S6.8, the windows and splits of S6.4, the scene registry of S6.1 | Nothing | The procedure of the lab and the labels |
| The baseline cell of S11.1 | The receiver, the observer and the 7.2x profile of paper 1 (S5.4), the procedure of S11.3 | Nothing | The O-RU as the ingress of DeepSig-OCUDU |
| H4 | S5.6, S4.6, S9.1 to S9.5 with their tools, the tuning ledger, and the baseline of S6.15 with its environment | The calibrated levels | The content of protocol B and the arms of S11.4 |

## What moves, by axis

This table is the ledger of S11.5 in short. S11.6 confirms it against the received equipment and replaces every "to confirm".

| Axis | Aerial's L1 on the bench, `acar_replay` | Emulated radios and UEs, `rusim` | Over the air, `ota` | Stays in the twin |
|---|---|---|---|---|
| Sensing source | PUSCH DM-RS. SRS where the vector carries it. | PUSCH DM-RS, and SRS where the emulated UEs send it | PUSCH DM-RS, and SRS where the UE is configured for it | PUCCH DM-RS except inside the fronthaul I/Q stream. PDSCH and PDCCH DM-RS, which are observed at a UE. |
| Chain | `project`. The SDK's, unmodified, where the vector carries SRS. | Both, for false alarms and for load, where the emulated UEs send SRS | Both. The SDK's dApps beside the L1, and its pipeline on the captured SRS I/Q of a session. | Nothing |
| UE realization | The replayed channel, as a test vector | Emulated UEs | A software UE in H1. Commercial UEs in H3. | Nothing |
| Receiver stage | The L1's estimate at the stage of O3. O1 as fronthaul I/Q. | The same | The same | O0, which is truth. O2 unless a dApp computes it from the I/Q stream: a planned cell. |
| Clutter, detector, angle, model, heads | All: they run in the core | All, for false alarms and for load. No accuracy without a target. | All | Nothing |
| Training domain | The three of the twin | Not trained on | A fourth: captured sessions. A fifth: the twin's `lab_room` alone. | Nothing |
| Memory path | The L1's own: Data Lake, shared memory, one indication per slot | The same | The same | The ring and its variants |
| GPU sharing | MPS, MIG, time slicing, on the dApp's side | The same | The same | Nothing |
| Placement | The dApp on the L1's GPU, or in its own instance | The same | The same | Two hosts, because E3 shared memory is on one host. The in-process cell. |
| Functional split | 7.2x | 7.2x | 7.2x | The staged harness, monolithic and split 8 |
| Host | Aerial's L1 with its emulators | Aerial's L1 with OCUDU's L2 over FAPI and a core | Aerial-OCUDU, with the documented pairing as the labeled fallback | DeepSig-OCUDU and the Framework, which are paper 1 |
| Runtime | `native` as a dApp. `fused_trt` where the engine builds on the host. | `native` | `native` | `reference`, which supports no latency |
| Cell | `ota_100mhz` | `ota_100mhz` | `ota_100mhz`, as the lab's L2 schedules it | `demo_20mhz`, unless the L1 and the radio are configured for it |
| Truth and pairing | Exact truth, noise-identical pairs | No target. Repeatable load. | Labels from a survey or a camera. No pairing. | Nothing |
| Timing claim | Valid where the fronthaul counters are clean | Live | Live | Nothing |
| Scene geometry (S6.16, since 2026-12-24) | Any scene of the registry: an episode is a test vector | No scene: the emulated UEs carry no declared channel unless the equipment accepts one | The room of the lab alone, which the twin holds as `lab_room` | Every other scene: open ground, a street, the scenes of the released SDK |
| Sensing architecture (S6.16, since 2026-12-24) | An architecture of one UE on PUSCH DM-RS or SRS | The same, and several UEs where the emulator sends their source | The same, with the UEs that S11.9 attaches | An architecture that reads a stage before the L1's estimate, or a receiver of paper 1 |

Four consequences shape the stages. The bench of H2 is the only place where a paired claim of paper 1 can be repeated on Aerial's L1, so it comes before any radio. The emulator of H2 gives load, scheduling and target-absent statistics, and no sensing accuracy. It is also where OCUDU's L2 is first paired with Aerial's L1: an emulated UE attaches the same way every time, so a pairing that is not yet documented is brought up there and not over the air. And only H3 says anything about propagation, so it is kept for what only it can show.

## The equipment and what it limits

| Equipment | Role | What it limits | Handled by |
|---|---|---|---|
| The Aerial host | L1, the dApp, and from S11.8 on the L2 | Its GPU decides which sharing modes exist. Its NIC and its real-time setup decide which fronthaul layouts are timing-valid. | S11.6, S11.7, S0.4 |
| Keysight RuSIM | O-RUs and UEs on the fronthaul, with traffic | Few of its settings are exposed to a program. A setting that only its interface offers is entered by a person. | The run sheet of S11.8 |
| WNC 4T4R 100 MHz O-RU | The radio of H3 | One band, one bandwidth, its own fronthaul profile and compression. The lower PHY is in the radio, so no channel can be applied to the downlink. | S11.6, S11.1 |
| Fibrolan Falcon-RX | Grandmaster: G.8275.1 with SyncE | A profile is refused while the clock is not locked. | S11.1 |
| UEs | Illumination and traffic | Uplink bistatic sensing needs a UE that transmits. A window is eligible only when every slot it declares carried PUSCH of the sensed UE. | S11.9 |
| The core | Registration and user plane | A goodput statement needs verified delivery at the far end. | S11.1 |
| The room | Scene, target and labels | No two captures repeat a channel. A label has its own clock. | S11.3 |

## Rules that hold on a radio

1. **Authority to transmit.** No profile of H3 radiates before the record of S11.6 names the authority it radiates under, the band and power it allows and its expiry. A conducted or shielded run is labeled as that and is not an over-the-air run.
2. **One clock, stated.** On an Aerial host the radio clock is the L1's, through PTP, and an indication carries its frame, slot and a TAI timestamp. Every latency from a first contributing sample goes through a declared map from that timestamp to the host clock of the dApp. A mark before its cause is an error, as in the twin.
3. **People and cameras.** A session in which a person is the target, or in which a camera supplies the labels, is run only after the review and the consent that the institution requires are recorded. The record names what is stored and for how long.
4. **The L1 is not paced by this project.** The radio allowance on an Aerial host is the L1's own slot budget as its release reports it. This project reads the L1's timing and sets none of it.
5. **Published figures are a reference.** The room, the radio and the GPU differ from those of the published system. Comparable performance is the expectation, every difference is listed, and nothing is graded against a published number.

## Paper 2 and where each part is built

Protocol B is frozen by S9.1 in H4. These are the parts it is expected to hold. The questions are candidates until that freeze.

| Part of the paper | Built in | Graded in |
|---|---|---|
| Does the ranking of the twin survive a change of receiver? The same episodes through DeepSig-OCUDU, the Framework and Aerial's L1 | S10.3 (twin), S11.7 | S9.4 |
| What does a sensing dApp cost Aerial's L1 under load, per sharing mode? | S11.7, S11.8 | S9.4 |
| Does a replayed UE stand in for a connected one? Replayed channel, software UE, emulated UEs, commercial UEs | S6.10, S11.8, S11.9 | S9.4 |
| What paper 1 left to the software UE: the downlink sources through a connected UE at split 8, and a core beside the sensor on two Sparks | S6.9 and S7.3 (twin), S6.10 | S9.4 |
| Over the air, which arm is timely at a fixed false-alarm point, and how does position error read beside cuSense? | S11.1, S11.2, S11.3, S11.4 | S9.4 |
| Does this project's chain improve on NVIDIA's released SRS chain on the same captured SRS? | S6.15 (twin), S6.9 (twin), S11.3, S11.4 | S9.4 |
| What is the twin worth? A model trained in the twin's room alone, against one trained on captures | S6.1, S11.3, S11.4 | S9.4 |
| Latency by both boundaries, on the input of the published system | S6.14, S11.2, S11.4 | S9.4 |
| Service levels calibrated on each Aerial host | S5.6 and S4.6, again | H4 |
| Figures and every number in the text | S9.3, S9.5, again | H4 |

## Code level of the added tickets

| Ticket | Built in | Level, language and directory | Runs per slot or per observation |
|---|---|---|---|
| S11.6 | H0 | Offline Python and configuration (`experiments/aerial/inventory.json`) | Nothing |
| S11.7 | H2 | Launch profiles and tooling (`experiments/aerial/bench/`). The stimulus is that of S10.2 and the dApp that of S11.2. | Nothing new |
| S11.8 | H2 | Launch profiles, the run sheet and offline Python (`experiments/aerial/rusim/`) | Nothing new |
| S11.9 | H3 | Offline Python registry and a procedure of the lab (`episodes/`, `experiments/ota/`) | Nothing |

The levels of S11.1 to S11.4 are in the table of [DEVELOPMENT_DEMO.md](DEVELOPMENT_DEMO.md#code-level-of-every-ticket) and hold.

## Rules shared with the other documents

The sign-off procedure, the command contract and the shared interfaces are those of [DEVELOPMENT_DEMO.md](DEVELOPMENT_DEMO.md#how-to-implement-and-sign-off-one-ticket). The statuses of a ticket, build accepted, then tuned and calibrated, then graded, the records of the twin, the tuning ledger and the loaders that refuse a held-out entry under proposed levels are those of [DEVELOPMENT_DIGITAL_TWIN.md](DEVELOPMENT_DIGITAL_TWIN.md#build-accepted-then-graded). Records that this document adds:

| Crossing | Required record and invariant |
|---|---|
| Equipment to every profile (S11.6) | `ota-inventory/v1`: each device with its model, release and options, each function a profile uses with how it is reached (`program`, `interface_only`, `absent`), the authority to transmit, and the confirmed ledger. A profile that uses a function the inventory does not hold is refused. |
| A person's settings to a run (S11.8) | `rusim-run/v1`: the settings of the emulator for one run as they were entered, who entered them and when, the files the emulator exported, and the frame and slot at which the run is aligned with the L1's records. A run of the emulator without its sheet is no evidence. |
| UE to window (S11.9) | A UE entry with its capability table, and per run the share of TDD periods in which every declared slot carried PUSCH of the sensed UE. A window without that support is ineligible and is counted as that. |
| Session to split (S11.3) | `capture_manifest.json` per session, as its card defines it, with the map between the clock of the labels and the radio clock. |

## Handoff status

**Split of the plan, 2026-12-07.** This document was phase S11 of the plan of 2026-12-01. Nothing of it is built. The Framework left it for paper 1. Four tickets were added for the steps between the twin and the radio: the inventory, Aerial's L1 on the bench, the emulated radios and UEs, and the UE entries. S6.10, the software UE, came here from phase S6: it is optional for paper 1 and is built in H1. The first sprint is S11.6, as the equipment arrives, and H1 can start before it.

**Decisions of 2026-12-07.** (1) The aim over the air is Aerial's L1 under OCUDU's L2 over FAPI. The pairing is released and not yet documented, so it is brought up in H2 against emulated UEs, its bring-up is recorded as a deliverable, and the pairing that NVIDIA documents for OAI is entered only as a labeled fallback, by a recorded decision. (2) The pinned Aerial ISAC SDK, run unmodified, is a fifth arm of S11.4, and SRS I/Q is captured in every session so that one capture can be read by both chains. (3) The OAI software UE is built here, in H1. (4) The order is that of paper 1: verify that everything works, tune performance, then write.

**Refined on 2026-12-08, after an audit of the split.** No bullet of 2026-12-01 and no ticket ID changed. (1) This document has an [implementation index](#implementation-index), OTA-01 to OTA-20: the order of work, one instruction to a coding agent per index. (2) Two cells that the twin deferred to the software UE have a step here, behind S6.10: the downlink of S6.9 at split 8 (OTA-03) and the arm of S7.3 with a core on two Sparks (OTA-04). The second replaces the bullet that planned that arm only if protocol B named it. (3) The Aerial reference pins at the lab's release and the host chain on the Aerial host are steps before S11.7 (OTA-05, OTA-06). (4) DeepSig-OCUDU at split 7.2x on the O-RU is confirmed as deliberate: it is the over-the-air baseline that Aerial's L1 is read beside, a time-boxed step behind the captures (OTA-13). (5) The order within H4 is stated: the arms of S11.4 are frozen before protocol B.

**The scenes of the twin, 2026-12-24.** With the workshop paper submitted, the twin document reads its study in several scene geometries and registers two axes for it, the scene and the sensing architecture ([the scenes](DEVELOPMENT_DIGITAL_TWIN.md#the-scenes), S6.16 and S6.17). It is a docs patch here: no card of this document changed and no step was added. Two rows of [what moves, by axis](#what-moves-by-axis) say what of it can leave the twin. One scene can be captured, the room of the lab, so `lab_room` is the entry in which a chain that was fitted in the twin is read on a capture, and every other scene reaches Aerial's L1 only as a test vector on the bench. The Framework's second container pin of the twin ([S10.5](DEVELOPMENT_DIGITAL_TWIN.md#s10-5)) leaves a probe of a device and an image record that S11.6 runs on the Aerial host.

<a id="stage-h0"></a>

## H0 · Receive the equipment and confirm what moves

One sprint that runs as the equipment arrives and is never finished in one day. It turns the ledger of the twin, which was written from documents, into statements about the devices in the lab.

<a id="s11-6"></a>

### S11.6 Record the equipment and confirm the ledger · `ota_inventory`

- **Build.** In `experiments/aerial/inventory.json` and `src/ocudu_cuda_isac/evaluation/ota_inventory.py`, keep the record `ota-inventory/v1`. For the Aerial host: the GPU and whether it offers MIG, the NIC and its ports, the kernel and its real-time setup, the ACAR release and the releases it was validated with. For the O-RU: band and centre frequency, bandwidth, antennas, power, category, the fronthaul profile with its compression method and bit width, and the timing windows it needs. For the grandmaster: its profile, the topology and how its lock is read. For the emulator: its release, its licensed options and, for every function a profile will use (the number of UEs, their traffic, mobility, the channel models, a user-defined channel, playback of recorded I/Q, uplink MIMO, SRS, logs and exports), whether a program can reach it, only its interface, or nothing. For each UE: model, bands, the widest uplink carrier, uplink layers, SRS, and the SIM and PLMN it registers with. For the core: its release and where it runs. For the room: its dimensions, and what the survey of S11.3 will add. And the authority to transmit: who granted it, for which band, power and place, and until when. Then confirm the ledger of S11.5 row by row against the record: each `to_confirm` becomes a path, or `twin_only` with its reason.
- **Unit.** A profile that names a channel model which the record marks `absent` is refused with the name of the function. A function marked `interface_only` makes the run sheet of S11.8 mandatory for every profile that uses it. A ledger row that claims the path `rusim` for a target-present cell, while the record holds no user-defined channel, is refused. An authority that expired yesterday refuses every radiating profile and no conducted one. A UE whose bands do not hold the band of the O-RU is refused as the UE of a profile.
- **Integrate.** Fill the record as each device arrives, from the device and its release notes and not from a data sheet: the release that the lab runs decides. Put the questions that the ledger left open to the supplier of the emulator and record the answers with their date. Read the DM-RS configuration, the TDD pattern and the SRS configuration that the lab's L2 schedules, and give them to the twin as the default entries of the cell `ota_100mhz`.
- **Accept.** `ota_inventory.json` with no `to_confirm` left in the ledger, the count of cells per path after the confirmation beside the count before it, and the cells that left a path with the reason of each. A cell of protocol A that the confirmation moves to `twin_only` is reported to the twin and stays valid there.

<a id="stage-h1"></a>

## H1 · Attach a UE to the receiver of paper 1

Before any change of receiver, change only the UE. An OAI software UE with an OAI 5GC attaches through a channel broker at the split-8 ZeroMQ boundary of DeepSig-OCUDU, registers, holds a session and is scheduled, and the same scene and target are then run with the replayed UE and with the software UE. Paper 1 replays channels and attaches no UE, so this sprint is optional there and is built here by default (decided 2026-12-07). It needs one Spark and nothing of an Aerial host, so it can start while the equipment of H2 and H3 is awaited.

<a id="s6-10"></a>

### S6.10 Sense without a UE and with one · `ue_realization`

- **Build.** Add a UE-realization registry in `src/ocudu_cuda_isac/episodes/` and a channel broker in `native/ocudu_adapter/ingress/zmq_channel/`. `replayed_cfr` is the S2 path and the default of every simulated result. No UE, 5GC or PRACH procedure exists: a Sionna RT radar CFR applied to a legal grant at the receiver stands in for a connected UE. `oai_softue` attaches an OAI software UE with an OAI 5GC to the split-8 ZeroMQ boundary of S5.4. The broker sits between the two sample streams, applies the same Sionna RT channel to each direction as band-limited, time-varying taps at 23.04 MS/s and fans the UE's stream out to the four RX ports. The UE then performs PRACH, RRC setup, registration and session setup, and the scheduler issues the grants. `cots_ue` is a commercial UE over the air and belongs to S11. Verify first that OAI's ZeroMQ radio (`oai_zmqdevif`) interoperates with the pin's `lib/radio/zmq`. Both exchange IQ over request/reply sockets, and no source read for this plan confirms the pairing. Keep srsUE as the fallback, whose ZeroMQ pairing with this gNB lineage is documented upstream. ZeroMQ runs in lockstep and not in real time, so this mode supports correctness and sensing-quality comparisons and no latency claim.
- **Unit.** A broker with a unit tap returns its input sample for sample. A delay of 113 ns is 2.6 samples at 23.04 MS/s, and a tone passed through it shows the phase slope of 113 ns within the declared tolerance. One TX stream becomes four RX streams with the configured per-antenna phases. A tap update takes effect on a slot boundary and never inside a symbol. A broker that falls behind stalls both peers and drops no sample. A `replayed_cfr` record carries no core-assigned identity and an `oai_softue` record carries the RNTI the gNB assigned. An opportunity in which the scheduler issued no PUSCH is ineligible and is not counted as a miss.
- **Integrate.** On the collocated Spark attach the software UE through the broker with a static channel, confirm registration and a PDU session, and decode scheduled PUSCH. Then run the same scene and target trajectory with `replayed_cfr` and with `oai_softue`. Compare the observation records on common support. The UE's power control, timing advance and scheduler-chosen allocations are the expected differences. Compare the frozen model's detection at the fixed false-alarm point.
- **Accept.** `ue_matrix.json` holds the paired runs, the attach evidence, the differences in allocation, power and timing between the two realizations and the sensing outcomes. It states whether the replayed-UE shortcut reproduces the software-UE result within the declared tolerance. A software-UE pairing that cannot be made to work is recorded with its reason and leaves the replayed results valid.
- **Re-sequenced (2026-12-07).** From M1 of the plan of 2026-12-01 to this stage. Everything of the card is built here: the registry, the broker, the attach and the comparison. It starts from what the twin built: the ZeroMQ build of S5.4, the scheduler binding of S5.1, the scenes, the splits and the frozen models. If protocol A names a software-UE cell, the sprint is pulled into stage T2 of the twin as it is written. Until it is accepted, the downlink path of S6.9 at split 8, which uses this broker, is a planned cell of the twin. The step that follows this card runs it (OTA-03).
- **Why first.** It is the one step in which the receiver, the stages O1 to O3 and the episodes are those of paper 1 and only the UE changes. What it shows of power control, timing advance and allocations that a scheduler chose is what S11.9 then looks for in emulated and commercial UEs.
- **What it hands on.** `ue_matrix.json`, and the distribution of the grants that the scheduler issued to a connected UE. The declared grant set of S5.1 is extended to cover it, in the twin, so that scheduled runs there replay what a real scheduler issues.
- **Limits.** ZeroMQ runs in lockstep, so this stage supports correctness and sensing quality and no latency. The software UE and its core run in their own containers.
- **What follows this card (refined 2026-12-08).** Two cells of the twin waited for this ticket. Each is now a step of this document and is printed below: the downlink of S6.9 at split 8, through this broker (OTA-03), and the arm of S7.3 with a core on two Sparks (OTA-04), which needs a second loan. The bullet of 2026-12-07 that planned the second only if protocol B named it is replaced by that step: the arm is executed, or it is recorded as blocked.

<a id="s6-9-downlink"></a>

### The deferred half of S6.9: the downlink at split 8

This step is OTA-03. The card of S6.9 is in the twin document. [S6.9](DEVELOPMENT_DIGITAL_TWIN.md#s6-9) It gives the downlink sources two paths: the grid-level replay, which the twin builds, and the channel broker at the split-8 boundary. Its Build step also asks for the UE's decode outcome once a software UE is attached. Both waited for the broker of S6.10, and until 2026-12-08 no sprint was named that returns to them.

- **Build.** No new adapter: the broker and the ZeroMQ build are those of S6.10 and S5.4, and the sources, their masks and their records are those of S6.9. Add the path of the broker to the launch profiles of the source matrix, as the entry `split8_broker` beside the grid-level replay.
- **Integrate.** After S6.10 is accepted, on one Spark, with the software UE attached through the broker. The DU's PDSCH and PDCCH processors produce the downlink, and the broker applies the Sionna RT channel of the episodes that the twin replayed for S6.9. The observation of each source is formed as its record defines it, least squares on the known reference at the UE's position, from the stream that the broker hands to the UE, demodulated with the prefixes that the split-8 profile of S5.4 states. Record the UE's decode outcome for each opportunity, the transport block of the PDSCH and the DCI that scheduled it. Compare the observations of the two paths on common support for the same episodes, and the detection of the frozen model at the fixed false-alarm point.
- **Accept.** The gate of S6.9 with the configuration of this path, in a new run directory. `source_matrix.json` gains the rows of the downlink sources on the path `split8_broker`, with their eligible counts and the UE's decode outcomes, and those rows close the planned cell of the twin. ZeroMQ runs in lockstep, so the rows support correctness and sensing quality and no latency. A pairing that cannot be made to work leaves the cell planned with that reason and the rows of the grid-level replay valid.
- **Over the air.** The downlink sources stay `twin_only` in the ledger: they are observed at a UE, and no Aerial stream carries them. This step runs on the receiver of paper 1.
- **Where S6.10 was pulled into the twin.** The step follows it there, in T2, and its rows belong to protocol A.

<a id="s7-3-core"></a>

### The arm of S7.3 with a core, on two Sparks

This step is OTA-04. The card of S7.3 is in the twin document. [S7.3](DEVELOPMENT_DIGITAL_TWIN.md#s7-3) It places a CPU 5GC beside the sensor on the second Spark, and it asks for an idle-core and an active-core case, for separate counters of N2, N3 and the sensing flow, and for a control that holds the core fixed while the sensor moves. Paper 1 attaches no UE and no core, so protocol A runs that placement with the core absent and leaves the core-specific evidence pending. This step supplies it.

- **Needs.** S6.10 accepted, so that a UE registers and holds a session. The transports and the launch profiles of S7.1 to S7.3, as the loan of the twin accepted them. And a second Spark on loan a second time, by [the plan of the loan](DEVELOPMENT_DIGITAL_TWIN.md#the-loan-of-the-second-spark): the preflight, the bundle, a list that was rehearsed and timed on the lab's own Spark, and the return checklist. The core runs in its own containers on the borrowed unit, with the agreement of its owner. The bundle holds its images by digest, and the return checklist lists them.
- **Build.** No new code is expected: the flow counters, their vectors and the runner are those of S7.3, built before the first loan. Add three launch profiles to `experiments/conference/`. In the first the core is deployed and idle, with no UE attached. In the second it is active: the software UE is registered through the broker, holds a session and carries offered traffic. The third is the control: the core stays on the second Spark while the sensor runs once beside the receiver and once on the second Spark.
- **Integrate.** By the Integrate step of the card: the same episodes, weights, representation and cadence as the arm with the core absent; N2 setup, N3 payload and observer bytes counted apart; a goodput row only with verified delivery at the end host; and the power of both nodes over the same interval. The software UE attaches at the split-8 ZeroMQ boundary, which runs in lockstep. These arms therefore support the separation of the flows, delivery, the bytes and the transport of the observation stream beside core traffic. They support no latency that starts at a radio sample.
- **Accept.** The gate of S7.3 with the configuration of these arms, in a new run directory. `m2_comparison.json` gains the three cases beside the arm with the core absent, each executed or blocked. Where no second unit can be borrowed before protocol B is frozen, the step is recorded as blocked on the loan, S9.1 names the arm as a planned cell with that status, and the core-specific evidence stays pending, as the card allows.
- **Where S6.10 was pulled into the twin.** The arms are planned in the loan of the twin, and this step is closed by them.

<a id="stage-h2"></a>

## H2 · Run Aerial's L1 without a radio

Two sprints on the Aerial host, with no radio, no commercial UE and no authority to transmit. The first proves the L1 on this host and passes the episodes of the twin through it. The second loads it with emulated radios and UEs. Both use the dApp that the twin rehearsed against the standalone agent. The second is also where OCUDU's L2 is first paired with Aerial's L1 over FAPI, which is the aim of this document: an emulated UE attaches the same way every time, so a pairing that is not yet documented is brought up here and not over the air.

<a id="s11-7"></a>

### S11.7 Run Aerial's L1 on the bench and replay the twin through it · `acar_bench`

- **Build.** In `experiments/aerial/bench/`, launch profiles for Aerial's L1 with its own MAC emulator and RU emulator and no radio, in the fronthaul layouts of S10.4: `loopback` on the host's own NIC, or `two_node`. Record the ACAR release that the lab runs. The reference pin of this repository is 26.2.0. Where the lab's release differs, moving the pin is a step of its own, made before this ticket (OTA-05, refined 2026-12-08). The pinned SDK names 26-2.1 as the release it was validated with, and its dApps need the E3 Agent of that release or a later one, so that is the release to ask for. Three steps, each a profile: the L1 alone on NVIDIA's own test vectors, with the Data Lake and the E3 Agent off; the same with both on and a subscriber that reads every indication and discards it; and the dApp of S11.2 on. Record with the release the L1's settings for its export: the E3 Agent on, the core of the Data Lake, the data types it serves, SRS I/Q among them, and the rows of its rings, which must not wrap before a subscriber has read a row. The stimulus of the twin is that of S10.2: its episodes at the cell `ota_100mhz`, exported once and played by the same emulators. The host is entered by S0.4 with the role it needs.
- **Unit.** On recorded data. A run labeled `acar_replay` without the counters of the emulators is refused. At 200 SRS occasions per second a ring of 40 rows is overwritten after 0.2 s and one of 820 rows after 4.1 s, and a profile whose ring holds less than the declared reading interval of its subscriber is refused. An exported vector whose cell is not the configured cell of the L1 is refused with both names. The parity of three receivers refuses a pairing in which one receiver saw another noise realization. For one fabricated channel, the L1's estimate in the layout `aerial_hest_c64` and the estimate of DeepSig-OCUDU in `ocudu_o3_fp16` are equal after the layout conversion and a declared scale, and a shift of one subcarrier between them is reported as exactly that.
- **Integrate.** (1) The control: NVIDIA's vectors decode as the MAC emulator expects, with clean fronthaul counters and no project code in any process. (2) The twin through the L1: the exported validation pairs, target-absent and target-present, decode to their original transport blocks. Compare the L1's estimate with those of DeepSig-OCUDU and of the Framework for the same episode and noise, on common pilot support, and the decisions of one frozen model on all three, by the rules of S10.3. (3) The cost: the L1's own timing with the dApp off, with capture only and with the dApp on, under MPS, in a second instance where the GPU offers MIG, and under time slicing as the labeled control.
- **Accept.** `acar_bench.json` with the release, the layout and its label, the control, the paired radio results, the parity of the three receivers with coverage and denominators, the agreement of the decisions with every flip listed, and the L1's timing per arm and sharing mode. If the emulators cannot play a foreign vector, the ticket records that with what was tried, the path `acar_replay` is closed in the ledger, and the paired claims on Aerial rest on the standalone agent of S11.2 alone.
- **Why it is here.** It is the one place where a paired, noise-identical claim of paper 1 can be repeated on Aerial's L1. It needs no radio, so it does not wait for H3.
- **A first look at the pairing (planned 2026-12-07).** Where OCUDU's FAPI branch is already pinned, add one profile: OCUDU's DU-high above the L1 in place of the MAC emulator, in the test mode of the DU where the branch has it, with the RU emulator below. No UE answers, so nothing on the uplink decodes. The profile shows that the two exchange the FAPI messages of a slot, and nothing else, and is labeled so. It is no gate of this ticket, and S11.8 does not wait for it.

<a id="s11-8"></a>

### S11.8 Load the L1 with emulated radios and UEs · `acar_rusim`

- **Build.** In `experiments/aerial/rusim/`, profiles in which RuSIM is the O-RU and the UEs on the fronthaul of Aerial's L1, with an L2 and a core above it. The L2 is OCUDU's, over FAPI. The project automates its own side: the L1's records, the E3 streams, the dApp and the KPI stream. What the emulator is set to is a run sheet, `rusim-run/v1`: the cell, the number of UEs, their traffic, the channel model, mobility and power as they were entered, by whom and when, with the files the emulator exported and the frame and slot at which the two sides are aligned. A setting that the inventory marks as reachable by a program is set by the profile and read back. Every other one is entered by a person and written on the sheet. Windows are formed per sensed UE, by its RNTI.
- **The pairing is brought up here (aim confirmed 2026-12-07).** The L2 above the L1 is OCUDU's, from the branch that holds its FAPI integration with Aerial's L1. That integration is released and not yet documented: OCUDU's architecture guide describes FAPI as the point at which a third-party PHY replaces the built-in one, and names no Aerial pairing. [OCUDU interfaces](https://docs.ocudu.org/dev_guide/architecture_guide/realization/interfaces/) The first deliverable of this sprint is therefore the documentation that the pairing lacks, written into `docs/integration/AERIAL.md` as the bring-up is made: the repository, branch and commit, pinned in `ext/lock.json` as the first sentence of S11.1's Build asks; the L1 release and the FAPI transport between the two, with the bridge where one is needed; the configuration of each side, key by key; the order of start; every failure that was met, with its message and its cause; and the FAPI messages and vendor extensions that were seen. The second deliverable is the settings that sensing needs of an L2, which NVIDIA documents for OAI alone and which are found here in OCUDU's terms: a TDD pattern with its uplink slots declared; periodic SRS for every UE, once per TDD period; a PUSCH in every slot that carries SRS, because Aerial's L1 drops the SRS PDU of a slot without one; and a UE processing time that lets every uplink slot be scheduled. [NVIDIA's guide for OAI](../../ext/aerial-isac-sdk/docs/running-ota-with-oai.md) `aerial_oai`, the documented pairing, is entered only by a recorded decision that names what was tried and what failed, and every result on it carries that label. It is not entered because a date has passed.
- **What this sprint is for.** Three kinds of cell, and no other. *Load.* The number of emulated UEs, the share of occupied blocks, the MCS and the uplink duty, each varied alone, with the L1's timing read for the dApp off, capture only and the dApp on, per sharing mode. That is the cost of sensing to Aerial's L1, which the published system does not report. *False alarms.* An emulated channel holds no target, so every window is target-absent by construction: the false alerts per eligible window at the frozen threshold of each arm, under each channel model the emulator offers. *Scheduling.* Several UEs, and allocations that change, for the robustness that H3 of paper 1 asks about. A target-present cell exists only where the inventory holds a user-defined, time-varying channel, and is planned otherwise.
- **Unit.** A run without its sheet is refused. A field of the sheet that the inventory marks `interface_only` needs a name and a time. Two UEs that alternate over the uplink slots of four periods give two streams of windows. A period in which the sensed UE had no PUSCH in one of its three slots gives an ineligible window and no miss. A load cell in which two settings of the sheet changed against its baseline is refused by the pair checker. A window of an emulated channel that is counted as target-present is refused.
- **Integrate.** First the control: emulated UEs attach, hold a session and carry traffic with no project code. Then the three kinds of cell, each on one offered load, with the DSP-only control of every session. Align the two sides at a frame and slot that both record, and state the residual. Repeat one load cell on another day, to state the scatter between sessions before any shift is read.
- **Accept.** `rusim_matrix.json` with the sheets by hash, the control, the L1's timing per arm, sharing mode and load, the false alerts with their denominators and the bounds of their windows at the threshold, and the cells the equipment could not run with the reason of each. Nothing here states a detection rate or a position error.

<a id="stage-h3"></a>

## H3 · Run Aerial end to end over the air

This stage starts when the WNC O-RU and the Fibrolan Falcon-RX grandmaster are received and the inventory names the authority to transmit. It follows the order that every host of this project followed: the host with no project code, then the observation, then the evidence. The plan of 2026-12-01 opened this phase with the paragraph below. It holds, with one change since the split: simulated results now also come from Aerial Framework, in paper 1.

> Every simulated result is produced on DeepSig-OCUDU. Going over the air means swapping DeepSig-OCUDU for Aerial-OCUDU, the OCUDU branch that pairs OCUDU's L2 with Aerial's L1 over FAPI, and carrying the contribution code across. This phase starts when the WNC O-RU and the Fibrolan Falcon-RX grandmaster are received. Until then its Integrate steps are recorded as blocked on hardware, and its Unit work proceeds on recorded data.

<a id="s11-1"></a>

### S11.1 Swap the host and prove it without project code · `aerial_ocudu_baseline`

- **Build.** Add Aerial-OCUDU as a fourth dependency in `ext/lock.json`, with its repository, branch and commit, and record the Aerial L1 release and the FAPI bridge it needs. Add launch profiles in `experiments/aerial/` for the WNC O-RU on CX7 fronthaul with the Falcon-RX as the G.8275.1 grandmaster with SyncE, an OAI 5GC unless the testbed uses another core, and Pixel 7 UEs. Record which parts of the contribution move. The sensing core, the record schemas, the scorecard, the KPI stream and the page move unchanged. The scheduler binding of S5.1 moves with OCUDU's L2. The native PHY observer does not move, because Aerial's L1 replaces OCUDU's PHY, and S11.2 supplies the observation instead. [Aerial ports](../integration/AERIAL.md)
- **Unit.** The pin check covers the four dependencies and the two reference sources and refuses a build that mixes the two OCUDU trees. A launch profile is refused while the PTP state is not locked or the fronthaul link is not at its declared rate. The contribution's import test passes in the Aerial-OCUDU environment. A run without a registered UE is labeled load-only.
- **Integrate.** Bring the cell up with no project code attached. Register a Pixel 7, establish a session and carry uplink traffic. Record PUSCH CRC and block error rate, slot deadline misses, application goodput and the PTP offset. Run the S4.6 calibration on this host before any sensing run.
- **Accept.** `aerial_ocudu_baseline.json` names every revision, the O-RU, the timing source, the UE and the core, with the radio outcomes and the calibrated service levels. This is the hook-free control for the rest of S11, as the S1 build is for DeepSig-OCUDU. Expect performance comparable with the simulated baseline and record the differences. Do not expect a match.
- **Re-sequenced (2026-12-07).** First sprint of H3, on a host that S11.7 has proven on the bench. The calibration that this card asks for before any sensing run is the second performance of S4.6, in H4. Sensing runs before it are build acceptances under proposed levels.
- **The L2 is OCUDU's, and it is an entry (aim confirmed 2026-12-07).** `aerial_ocudu` is the host of this card and the aim: Aerial's L1 under OCUDU's L2 over FAPI. Its pin and the record of its bring-up were made in S11.8, against emulated UEs, so this sprint adds the radio, the grandmaster and commercial UEs to a pairing that has already carried traffic. `aerial_oai` is the pairing that the Aerial Testbed documents. It is read as the reference for what a working cell looks like, and it is a fallback only by the recorded decision of S11.8: S11.9, the live S11.2, S11.3 and S11.4 then proceed on it under that label. The sensing is in a dApp beside the L1 and does not depend on the L2, which is verified by reading the same E3 streams under both where both run. The scheduler binding of S5.1 moves only with OCUDU's L2, by the list of symbols that S5.1 recorded. Under `aerial_oai` the allocation of a slot comes from the E3 stream alone.
- **The cell is the twin's.** The cell on the air is `ota_100mhz` of S6.14. Record every difference between the lab's cell and the profile of the twin: the centre frequency, the DM-RS configuration, the SRS configuration, the TDD pattern, the uplink power. Where they differ, the twin gains an entry equal to the lab's, so that a model or a threshold is fitted at the cell it will be used on. For SRS the L2 is configured to the default entry of S6.9, one full-band occasion per UE and TDD period on comb 2 without hopping, which is the one that the SDK reads.
- **A planned cell: the receiver of paper 1 on the radio.** DeepSig-OCUDU at split 7.2x on the same O-RU, with the same UEs, is the one host that would give the stages O1, O2 and O3 from a real radio. It is planned with a time box and no ticket depends on it. If it is not run, that is recorded with its reason. **Confirmed 2026-12-08.** The cell is deliberate, and it belongs here and not in the twin: S5.4 of the twin closes split 7.2x on the RU emulator of the pin, and the O-RU that its Build step names as the other ingress is this cell. It is the baseline that Aerial's L1 is read beside over the air: the receiver of paper 1 on the same radio, with the same UEs, in the same room. It is OTA-13 of the implementation index. It uses the 7.2x profile of S5.4 at `ota_100mhz` with the compression of the O-RU. Its sessions are captured by the procedure of S11.3, on the days and in the arrangements of the room of the Aerial sessions. Where it ran, the second performance of S4.6 calibrates it as one more host, and S9.1 names its comparison with Aerial's L1 for protocol B. Two hosts on captures are never paired, and the comparison is reported as that. The time box stands.
- **Demonstration guard.** What Aerial's L1 needs of a host, its kernel, its driver and its NIC software, is a host change under rule G7 of the twin document. Where the Aerial host is a machine that also deploys the demonstration or the twin, the two states are recorded as S8.1 records the two states of the station, and the `deployed` check runs on the return to the first.

<a id="s11-9"></a>

### S11.9 Attach each kind of UE and record what it lets the sensor see · `ota_ues`

- **Build.** Extend the UE registry of S6.10 in `src/ocudu_cuda_isac/episodes/` with the entries of this document: `rusim_ue`, and one `cots_ue` entry per model, the Pixel 7 first. Each entry has a capability table in the form of S6.8: its bands, the widest uplink carrier, uplink layers, SRS, power class, and what the lab's L2 gives it, which is the DM-RS configuration, the MCS table and the allocations. Add to `experiments/ota/` the traffic profiles of a run. The first is that of the published system: uplink traffic that fills every uplink slot, so that each TDD period gives one window of three slots. Others, bursty or mostly downlink, are cells in which the sensor sees fewer eligible windows, and they are counted as that.
- **Unit.** A window is eligible when every slot it declares carried PUSCH of the sensed UE on the declared blocks. Of eight periods in which the UE was scheduled in all three uplink slots in six, 6 of 8 windows are eligible, and the two others are ineligible and no miss. An allocation of 100 of 273 blocks in one slot makes its window ineligible for a model that declares the full width, and eligible for one that declares those blocks. A UE entry without SRS refuses the source `srs`. A goodput row without verified delivery at the far end is refused, as S11.4 requires.
- **Integrate.** For each UE in turn, on the cell of S11.1: registration and a session, then each traffic profile for a stated time, with the UE fixed where the twin placed its transmitter. Record the share of eligible windows, the distribution of allocations and MCS, the SNR of the estimate as the L1 reports it, and the timing advance and the power control where a stream carries them. For SRS, record the share of TDD periods in which the UE's occasion arrived with a PUSCH in its slot, and the longest run of periods without a gap, which bounds the interval that an SRS chain can form. Then one cell with the UE held by a person who moves: the twin assumed a fixed UE, and this cell says what that assumption is worth.
- **Accept.** `ue_matrix_ota.json` with the attach evidence, the capability table and the eligibility of each UE and traffic profile, beside `ue_matrix.json` of S6.10, and a statement, with its tolerance, of whether the replayed UE of the twin stands in for each of them. A UE that cannot be made to attach is recorded with its reason and leaves the others valid.

<a id="s11-2-live"></a>

### The live half of S11.2: run the dApp beside the L1

The card of S11.2 is in the twin document, with its Build, its Unit and its rehearsal against the standalone agent. [S11.2](DEVELOPMENT_DIGITAL_TWIN.md#s11-2) Its two live fields are restated here as the card has them, and four bullets say what a live L1 adds.

- **Integrate.** Replay the public dataset through the dApp offline. Then run live against the E3 Agent, with the dApp sharing the GPU through MPS and, on hardware that supports it, in its own MIG instance. Record indication-to-publication latency and the copy cost reported by the framework. Compare CRC and deadline misses with the S11.1 control.
- **Accept.** `dapp_run.json` names the revisions, the subscribed streams, the GPU sharing mode and the latency distributions, with the observation counts reconciled against the indications received.
- **Three producers, one adapter.** The dApp has by now read the standalone agent on the Spark (the rehearsal), Aerial's L1 with its emulators (S11.7) and the L1 under emulated load (S11.8). The live run adds only the radio. A difference between the live run and the bench is therefore a statement about the radio, the UE or the room, and is looked for there first.
- **Three arms on every host.** The L1 with no subscriber, the L1 with the Data Lake and the E3 Agent on and a subscriber that reads and discards, and the dApp on. Every statement about the L1's timing is made on these three, under MPS, in a second instance where the GPU offers MIG, and under time slicing as the labeled control.
- **Windows and counts.** Windows are formed per sensed UE and are eligible by the rule of S11.9. The observations are reconciled against the indications received, and a slot the L1 reports with a failed CRC stays in the radio denominator.
- **The clock map.** The first contributing sample of a window is placed on the host clock of the dApp through the frame, the slot and the TAI timestamp of its indications and the offset of the host to the grandmaster. The map is declared, its residual is recorded in every run, and a decision that would precede a sample it used is refused, as the reduction of the twin refuses it.
- **The released dApps beside it.** `isac-dapp-001` and `isac-dapp-002` of the SDK run unmodified on the SRS of the same UEs, each in its own container, as arm E of S11.4 and as the twin rehearsed them. Whether one agent serves two subscribers at once is resolved on the host. Where it does not, the dApps run in turn, and the comparison of the two chains is made on the captured SRS I/Q of one session, which both read.

<a id="s11-3"></a>

### S11.3 Capture labeled over-the-air episodes · `ota_capture`

- **Build.** In `src/ocudu_cuda_isac/episodes/ota.py` and a lab protocol under `experiments/ota/`, define indoor captures with the WNC O-RU and Pixel 7 UEs: target-absent runs, target-present runs with an independent position label (surveyed track or camera), array and timing calibration, and whole runs assigned to training, validation and held-out sessions. Reuse the S6.8 capability table.
- **Unit.** A fabricated session with a label gap, a clock offset between label and radio time and one unlabeled run yields the eligible count, the applied offset and no negative example from the unlabeled run. A run that appears in two splits is rejected. Radio and label clocks without a recorded mapping make the capture ineligible for latency claims.
- **Integrate.** Collect at least the run structure cuSense used, with target-absent runs equal in number to target-present runs. Verify label alignment on a calibration walk. Archive raw estimates, I/Q where the stream is subscribed, labels and the room survey.
- **Accept.** `capture_manifest.json` per session with stack, RU, bandwidth, antennas, UE, labels, calibration, splits, hashes and limits. Consent and privacy handling for any camera data is recorded before collection.
- **Re-sequenced (2026-12-07).** H3, after S11.9 and the live S11.2. Its sessions are captured under proposed levels, and nothing is graded from them before the freeze of protocol B.
- **The room becomes a scene of the twin.** The survey of the room is given to S6.1 as the scene `lab_room`, with its materials and the positions of the O-RU and of the UE. The twin then traces the trajectories of the sessions in that room. This gives S11.4 a model that was fitted in the twin alone, and it lets every capture be read beside its simulation.
- **Two kinds of target.** A walking person, as in the published campaign, and a repeatable target, a reflector moved along a marked or motorized track, which gives repeated trajectories for the classical chains and for the calibration of the labels. Target-absent sessions are equal in number to target-present ones, and they include sessions in which the clutter of the room was changed.
- **Sessions, splits and storage.** Whole sessions are assigned to `training`, `validation`, `held_out` and `reserve` before any is read. A background template belongs to the sessions of one day and one arrangement of the room. State the storage before a session: at full allocation the estimates are about 189 MB/s as complex64, and the fronthaul I/Q about 440 MB/s as stored.
- **SRS I/Q is captured in every session (required 2026-12-07).** The Data Lake's SRS I/Q and SRS streams are stored beside the estimates, so that a session can be replayed to any SRS chain. Exported as a trace by the tool of the standalone agent, in the release that the lab runs, it is read by the unmodified SDK and, through the adapter, by this project's chains. One captured session read by two chains is a paired comparison of those chains, which two sessions never are. One SRS symbol of four antennas is 52,416 bytes as stored, so each symbol that the L1 buffers per occasion adds 10.5 MB/s at 200 occasions per second.
- **Before a person or a camera.** Rule 3 of this document holds: the review and the consent that the institution requires are recorded first.

<a id="stage-h4"></a>

## H4 · Calibrate, freeze, measure and write

Paper 2 is written by the procedure of paper 1, with its tools and in its order: H0 to H3 verified that everything works, and this stage tunes, calibrates, grades and writes. The cards of S5.6, S4.6 and S9.1 to S9.5 are in the twin document and are not repeated. What follows says, for each, what its second performance keeps and what an Aerial host changes. **Order within the stage (refined 2026-12-08).** The second performance of S5.6 and S4.6 (OTA-14); the Build and Unit steps of S11.4, with every arm trained and frozen (OTA-15); the rehearsal of the list and the freeze of protocol B by S9.1 (OTA-16); the campaign of S9.4 (OTA-17); the reduction of S9.2 (OTA-18); the Integrate and Accept steps of S11.4 (OTA-19); then S9.5 with the independent rerun of S9.3 (OTA-20). The card of S11.4 is printed last in this stage, and its first half is built before the freeze.

<a id="s4-6-again"></a>

### Second performance of S5.6 and S4.6

Every bullet of [S4.6](DEVELOPMENT_DIGITAL_TWIN.md#s4-6) and of [S5.6](DEVELOPMENT_DIGITAL_TWIN.md#s5-6) holds on an Aerial host unless this table changes it. The rule file is declared and hashed before a measurement, the levels are derived from training and validation sessions only, a second, independent run verifies them, and each host and sharing mode has its own `slo_calibration.json`. It is performed on the bench of S11.7, under the emulated load of S11.8 and on the live cell of S11.1.

| In the card | On an Aerial host |
|---|---|
| The scenarios dsp-only, capture-only, ai-only and concurrent of the deployment | The L1 with no subscriber; the L1 with the Data Lake and the E3 Agent on and a subscriber that discards; the dApp alone on a recorded trace through the standalone agent; the dApp beside the live L1 |
| The radio allowance, derived from the PUSCH service time of the paced harness | The L1's own slot budget and the timing it reports. It is read and recorded. This project paces nothing on an Aerial host. |
| The tail rule: the shift of the PUSCH service-time tail between capture only and concurrent | The shift of the L1's uplink processing-time tail between capture only and the dApp on, with the sample count and the pooling declared, and the scatter between two sessions measured first |
| A sensing deadline from the first contributing sample, through `release_is_slot_end` | The same deadline, through the declared map from the TAI timestamp of an indication. The acquisition is that of the three uplink slots, as in the twin. |
| The hand-off: the tap, the publication on the ring, the consumer | The Data Lake's copy, the shared memory and the indication, as the framework reports them, and the dApp's read |
| The threshold, its band and the operating point, on validation negatives | The same rule, on target-absent validation sessions. The band is the tolerance that two captures of one arrangement show, measured here. |
| The gaps of the consumer and the trace of the sensor thread | The same trace, of the dApp's thread, with the jitter of the indications reported beside it |
| A mark for the end of the estimator in the receiver patch | Does not apply: Aerial's L1 hands the estimate over after the slot |
| The contention controls on the sensor's client, in their fixed order | The same order on the dApp: client priority, a ceiling, a later release, and a second instance where the GPU offers MIG |
| The operations `continuous` and `test`, the transitions, the feed and the page | The KPI stream and the page move unchanged and follow a deployment of the dApp. Their bounds are calibrated here for it. |
| The tuning ledger, worked through before a rule file is declared | The lines that H0 to H3 wrote, by the same rule. A line whose owner is the L1 is recorded and is not tuned: this project sets none of the L1's timing. |
| Host tuning and the quiet-host check of S5.6 | The real-time setup that Aerial's installation asks for is the tuned state. It is recorded, and a calibration is valid for it alone. |

### Second performance of S9.1 to S9.5

| Ticket | Kept | Changed for protocol B |
|---|---|---|
| [S9.1](DEVELOPMENT_DIGITAL_TWIN.md#s9-1) | One protocol, frozen before a held-out session is read, with its hashes, its reserve, its confirmatory comparisons and a calibration slot per host | The hosts are those of H1 to H3. The opportunity is a window that is eligible by the rule of S11.9. The splits are sessions. The arms are those of S11.4, and the best chains of protocol A are named by hash from the findings of paper 1 before a capture is read. The configuration of the baseline's arm `at_point` is fixed on target-absent validation sessions and frozen with them. |
| [S9.4](DEVELOPMENT_DIGITAL_TWIN.md#s9-4) | The record of attempts, the frozen order, the rehearsal on validation data, the refusals | A cell of H2 is replayed and can be repeated. A cell of H3 is a session and cannot: an interrupted session is recorded and a new one is a new session. The run sheet of S11.8 is an input of a cell, by hash. |
| [S9.2](DEVELOPMENT_DIGITAL_TWIN.md#s9-2) | Every denominator, every state, the intervals by session | The radio outcome comes from the L1's CRC stream and, with a UE, from verified delivery at the far end. Position error is reported only over windows with a valid label, with the excluded count. |
| [S9.5](DEVELOPMENT_DIGITAL_TWIN.md#s9-5) | Inventory, findings, a figure plan that is approved before anything is drawn, recipes | A figure of paper 2 names the rung of each number in it. A replayed and a captured number share a figure only when the figure says which is which. |
| [S9.3](DEVELOPMENT_DIGITAL_TWIN.md#s9-3) | The claim map and the independent rerun | The rerun regenerates every figure from the raw records and repeats a preselected replayed subset. A captured session is verified by its hashes and is not repeated. |

<a id="s11-4"></a>

### S11.4 Compare with cuSense and carry traffic · `cusense_comparison`

- **Build.** In `experiments/aerial/`, define the comparison. Arm A is cuSense as published, reproduced from the paper unless NVIDIA supplies its checkpoint, and labeled accordingly. Arm B is the S3.5 pipeline retrained on the same training sessions. Arm C is the best classical chain and learned model from protocol A. Score all arms on cuSense's task (position error on present runs) and on this project's endpoints (presence at a fixed false-alarm point on present and absent runs, timely success from the first contributing sample). Sense on the scheduled PUSCH of registered Pixel 7 UEs that carry user-plane traffic.
- **Unit.** The pair checker rejects arms trained on different sessions, normalization fitted outside the training split for arms B and C, and a latency comparison whose arms use different start boundaries. A three-run toy set reports position error only over runs with valid labels and reports the excluded count. A goodput row without verified payload delivery at the far end is refused.
- **Integrate.** After S11.2 and S11.3, train and freeze every arm before the held-out sessions are read. Run each arm live as a dApp and in replay, with the dApp off and on. Report latency by cuSense's boundary and by this project's boundary side by side, with block error rate, application goodput and slot deadline misses.
- **Accept.** `cusense_comparison.json` holds the arms, training sessions, frozen hashes, both endpoint families with denominators and intervals, the two latency definitions and the joint radio outcome. Published cuSense figures are shown beside the measured ones as a comparison that is not graded. The room and the hardware differ, so comparable performance is the expectation and an exact match is not.
- **Runtime.** Every arm runs `native`. The pinned sample applications (v1.2.0) publish three PRB-power dApps and no cuSense dApp, checkpoint or native engine, so arm A stays a reproduction from the paper until one is published and pinned. Latency by cuSense's boundary is compared with the published figure of its native serving option.
- **Re-sequenced (2026-12-07).** H4. Its arms are trained and frozen before the freeze of protocol B, and its runs are cells of the campaign.
- **A fourth arm: the twin alone.** Arm D is arm B or arm C fitted in the twin's `lab_room` of S11.3 and S6.1 and never on a capture. Beside the arm that was fitted on captures it says what the twin is worth for this room, which is the question a digital twin is built to answer.
- **The input of the published system.** Every arm reads the estimate at 273 blocks, three DM-RS symbols and four RX, which is the input of cuSense. This is the comparison on equal input that the demonstration could not make at 51 blocks.
- **A fifth arm: NVIDIA's released SRS chain (accepted 2026-12-07).** Arm E is the pinned Aerial ISAC SDK, unmodified, by the rules of S6.15: its pipeline on the captured SRS I/Q of the sessions, in both of its arms, and its dApps beside the live L1. Two comparisons are made with it and are kept apart. Against arms A to D, which sense on PUSCH DM-RS, the source and the chain change together, and the row says so. Against this project's own chain on the source `srs`, read from the same captured SRS I/Q, only the chain changes: that is the paired comparison in which an improvement over the baseline is claimed or not, by the rule that S9.1 freezes for protocol B. The SDK reports a path length and a range rate per link and no position from one link. It is scored on cuSense's task only where three or more UEs sound and its own tracker gives a position, and that cell is planned with the UEs of S11.9.
- **Arm C is named before the captures.** The best classical chain and the best learned model of protocol A are those that the findings of S9.5 of paper 1 name, by hash. They are not chosen again on over-the-air data.
- **Traffic.** The first traffic profile is that of S11.9 which fills every uplink slot, as the published system does. A second profile is a cell of its own, with its eligible windows counted.

## Trace the plan of 2026-12-01 to the stages

| In the plan of 2026-12-01 | Now |
|---|---|
| S11.1 host swap and baseline | H3, after the bench of S11.7. The pin of OCUDU's FAPI branch and the bring-up of the pairing are pulled forward to S11.8, in H2. The aim is OCUDU's L2 over FAPI, with the documented pairing as a labeled fallback. |
| S11.2 E3 dApp adapter, with its rehearsal in M1 | Built and rehearsed in the twin, stage T5. Live in H3. |
| S11.3 over-the-air capture | H3. The room also becomes a scene of the twin. |
| S11.4 cuSense comparison | H4, with a fourth arm fitted in the twin alone and a fifth, NVIDIA's released SRS chain |
| S6.10 software UE, in M1 | Its card is here, in H1. Optional for paper 1, where it is pulled into T2 only if protocol A names a software-UE cell. |
| S10 Aerial Framework, in protocol B | In the twin and in protocol A. Its emulators and its stimulus are reused by S11.7. |
| The calibration as the first step of S11.1 | H4: S5.6 and S4.6, a second time, on each Aerial host |
| S9.1 to S9.3 for protocol B | H4, with S9.4 and S9.5 |

## Where to start when a gate of this document fails

The tables of the two other documents hold for what they name. [Demonstration](DEVELOPMENT_DEMO.md#where-to-start-when-a-gate-fails) | [twin](DEVELOPMENT_DIGITAL_TWIN.md#where-to-start-when-a-gate-of-this-document-fails)

| Observation | First discriminating check |
|---|---|
| The dApp decides differently on the bench than `sense_host` on the same episode | Compare the estimates first, on common pilot support, after the layout conversion and the scale. A difference there is the receiver's and is the result of S11.7. With equal inputs it is the engine of this host. |
| The L1's timing moves when the dApp starts | Read the three arms. If capture only moves it, the cost is the export path and not the sensing. Then the sharing mode: a dApp that is no client of the MPS server is time-sliced. |
| A run under emulated load cannot be repeated | Compare the run sheets by hash, then the frame and slot of the alignment. A setting that a person entered is the first suspect. |
| Windows are missing over the air while the UE is attached | Read the eligibility of S11.9 before the sensor: a period in which one uplink slot carried no PUSCH of the sensed UE gives no window. Then the traffic profile. |
| A latency over the air is negative or shorter than its acquisition | The clock map. Check the lock of the grandmaster, the offset of the host and the TAI timestamp of the indication. A mark before its cause is an error and never a small number. |
| A model of the twin fails on captures | That is a result, not a fault, if the inputs are sound. Check the cell first: the DM-RS configuration and the allocation that the lab's L2 schedules against the profile of the twin. Then the background template, which belongs to one arrangement of the room. |
| OCUDU's L2 and Aerial's L1 do not reach a running cell | Read the bring-up record for the last message that each side sent. Then run the same L1 with its MAC emulator (S11.7): if that runs, the fault is in the pairing and not in the host. Then compare the configuration of the L1 with the one that the documented pairing uses. |
| The SDK returns no observation on a capture | Check what its reader refuses before its chain: an SRS that hops or sounds part of the band, a band that does not start at subcarrier 0, a UE whose pilot changed during the run. Then the SRS in the slot: Aerial's L1 drops the SRS PDU of a slot without a PUSCH. Then the rows of the L1's SRS rings, which wrap when they are too few. |
| A profile is refused before it starts | It names its reason: a function the inventory does not hold, a clock that is not locked, an authority that expired, or a UE without the band. |
