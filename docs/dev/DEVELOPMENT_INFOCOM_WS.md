# Building the workshop paper: receiver observations and collocated execution

**Where this starts.** The tree of 2026-12-09. The demonstration is accepted on one DGX Spark: Sprints 0 to 4.5 with Sprint 5.2. Its guard is accepted (S4.7, DT-01), and the DU of the pin schedules, decodes and exports with no UE attached (S5.1, DT-02). [Record of the demonstration](DEVELOPMENT_DEMO.md), [twin document](DEVELOPMENT_DIGITAL_TWIN.md) **What this document builds.** One paper of six pages for the IEEE INFOCOM 2027 workshop ISAC^2, due on 2026-12-29: a controlled study of how the observation that a communications receiver exposes, and the GPU execution conditions under which it is processed, change the quality and the timeliness of sensing while the radio keeps decoding. Its scope was agreed with the advisor on 2026-12-09 and is [traced line by line below](#scope). [Call](INFOCOM_2027_ISAC2_Call_for_Papers.md), [novelty assessment](NOVELTY_ASSESSMENT_INFOCOM_ISAC_SQUARED_WS.md) **How it is cut out of the twin.** Every step here is a lean pass of tickets whose cards stay in the twin document: the part of a ticket that the paper needs, built so that the twin extends the same modules afterwards and rebuilds nothing. No card moved and no ticket ID changed. What a pass leaves out is named in its card here and in a dated bullet of the card there. [What is left to the twin](#left-to-the-twin) **Where it runs.** One DGX Spark, then the GB300 station. No second Spark. **How it ends.** The cells are build accepted on training and validation entries, the study is frozen once as protocol W, beside protocol A of the twin and protocol B over the air, one campaign reads the held-out entries, and the figures and tables are drawn from recipes with every number traced to its run. **What follows.** The twin document resumes at DT-03 and completes every ticket for the longer study, and the over-the-air document follows it in the spring. [Order of the three efforts](DEVELOPMENT.md)

**Ticket IDs are names, and this document numbers its own work.** The sprint IDs of the plan are kept: a step names the tickets it draws on, and [the index of the plan](DEVELOPMENT.md#every-ticket) lists the steps of every ticket. The order of work is the implementation index of this document, I-01 to I-17. One index is one instruction to a coding agent, with one patch and one acceptance: *Build implementation index I-01 of docs/dev/DEVELOPMENT_INFOCOM_WS.md.* [Implementation index](#implementation-index)

<a id="four-rules"></a>

**Four rules hold in every step.**

1. **The demonstration stays deployable.** Rules G1 to G9 of the twin document hold here unchanged, and the guard of S4.7 checks them. A step adds files. Where it must change a frozen file, it stops and follows the amendment of rule G4. [Rules](DEVELOPMENT_DIGITAL_TWIN.md#the-demonstration-stays-deployable)
2. **A pass is lean and loses nothing.** A step builds what its card here states and no more. The rest of each ticket is listed under *Left to the twin* and stays a requirement there. A pass keeps the selector, the module names and the record schemas of its ticket, so that the later pass adds vectors and cells and rewrites nothing.
3. **Build accepted, frozen once, graded once.** Steps I-01 to I-14 read training and validation entries only, record what they measure and grade nothing. I-15 freezes the study, I-16 reads the held-out entries once, and I-17 reduces them. A group `reserve` is read by no run of protocol version 1. [Rules of the study](#rules-of-the-study)
4. **A gate tests what its patch can have changed.** The gate of a step runs the guard's static check, the unit modules of that step, its build and its driver. It does not run a suite that proves again what an earlier gate proved on unchanged bytes. [The lean gate](#the-lean-gate)

<a id="scope"></a>

## Scope: what was agreed and where it is built

The left column is the scope of 2026-12-09, line by line. Nothing of it is dropped: a line is built here, taken from accepted evidence, or both, and what the twin keeps of the same tickets is in the last column.

| Agreed on 2026-12-09 | Built or measured here | Accepted evidence it rests on | Left to the twin |
|---|---|---|---|
| Cite CUDA-OCUDU, cuSense, the three-computer workflow, the Aerial ISAC SDK with the statement of its NeuralMTI card that observation formation is part of the learning problem, and related ISAC implementations | I-17: the claim map lists every citation with the statement it supports. [Reference ledger](../research/REFERENCES.md), [NeuralMTI card](https://huggingface.co/nvidia/aerial-isac-neural-mti) | | |
| OCUDU as the PUSCH upper PHY alone, for the comparison with Aerial Framework | Families F1, F2, F5 to F7, F9 and F10 run on the staged harness | S2.4, S5.2, S3.6, S4.1 | |
| OCUDU as the monolithic gNB of the split-8 stack, for testbed integration | I-04: the sensor beside the scheduled DU. I-14, a stretch: the lower PHY in the loop, on baseband samples | S5.1 with the monolithic profile of S5.4 (DT-02) | Split 7.2x, the DU at 100 MHz, sustained operation (DT-03, DT-04, DT-07) |
| Cells: 20 MHz as the starting point, and 100 MHz at identical numerology for the promotion to Aerial Framework | I-02: the cell `ota_100mhz` with the DM-RS layout of the demonstration, so that bandwidth is the one factor between the two cells | S2.1, S1.2 | The DM-RS entry with three symbols (DT-06) |
| Platforms: one DGX Spark and the GB300, no distributed Spark | I-12, I-13 | S4.1 | Two Sparks (T7), the Framework on the station (DT-33) |
| Collocated compute ablations: `mps_default`, `mps_thread_pct`, `mps_static_sm`, `mps_priority`, `time_slicing`, `mig` | I-05 on the Spark, I-13 for `mig` and its controls on the station | S4.1 and S4.3: the launcher, the proof of the label MPS, and `mps_default`, `mps_priority`, `mps_thread_pct` and the time-slicing control as entries. `mps_thread_pct` was applied in no accepted run | Memory paths, payloads, wait modes, the in-process cell, `mps_mem_limit`, the stream priority, the sensor's release (DT-19) |
| Tap pilots beyond PUSCH DM-RS: `pucch_dmrs`, `pdsch_dmrs`, `pdcch_dmrs`, `srs`, `csi_rs`, `prs`, `ssb` | I-07 for `srs` at both cells. I-09 for the six others at `demo_20mhz`, staged | S2.1, S3.1 | Sources scheduled by the DU, their executed processors, fusion, the downlink through the broker (DT-10, OTA-03) |
| SRS against NVIDIA's released Aerial ISAC SDK as a benchmark | I-08 | The SDK is pinned (v1.1.0) | The baseline paced beside the receiver, its dApps, learned candidates (DT-11, DT-23) |
| TensorRT and CUDA against the Python reference, to show what lowering the code buys | Family F5, measured again in the campaign at both cells | S3.6: 130 us against 624 us for one window, sensor alone | The fused engine of the Framework's route (DT-24) |
| Describe the observation ring as a path without a system call and without a microservice | Family F6, measured again in the campaign. The figures of other interfaces that the paper sets beside it are the published ones that [the runtime page](../architecture/RUNTIME.md#what-prior-systems-establish) records, each with its conditions: about 84 us per slot for the Aerial dApp framework on a GH200, and for the OCUDU dApp platform on a GB10 a publication of 1.97 us and a consumer wake of 99 us on a quiet host. They were measured with a cell on the air or on another host, so they are set beside the ring and are not compared as equal runs | S3.2: the tap takes 11.0 us in the mean, and the producer makes no system call between an admission and its publication, by the count of the library's own shim. S4.4: 10.4 us of transport per window | The E3 hand-off measured on this host (DT-23) |
| Summary of the eight scenarios of the demonstration and of the verification against the DeepSig PUSCH benchmark | I-01: tables from the runs of record | S1.2, S4.3, S4.4 | The graded showing (DT-39) |
| Tap ablations O0 to O3: ground truth, receiver ingress, pilot LS, the executed channel estimate | I-06, families F1 and F2 | S3.1, S5.2 | Conditioning on receiver context, further encoders (DT-16, DT-20) |
| Summarize the offline CFR generation with Sionna RT and its RCS targets, with its parameters | I-03: the set configurations and the parameter table | S2.2 | The lab's room, impairments (DT-08) |
| Summarize what the cuSense-like implementation changes against the published design | I-01: a table from the two contracts, each line with its run. [Front end](../interfaces/CUSENSE_FRONTEND.md), [native core](../interfaces/SENSE_CORE.md) | S3.5, S3.6 | The comparison over the air (OTA-19) |
| Keep the present delay-Doppler baseline. Angle of arrival, clutter suppression and deeper compute ablations wait | Nothing is built: the delay-Doppler branch of S3.3 and S3.4 and the cuSense-like branch of S3.5 and S3.6 are the two chains of every family | S3.3 to S3.6 | S6.2, S6.3, S6.6, S6.11, S6.12, S6.13 and the rest of S5.5, as their cards say |

**The hypotheses.** The framing of the paper names H1 to H3. H1, what the receiver does to the sensing observation, is family F1 and is required. H2, whether training on executed observations changes the result, is family F2: it reuses the cuSense-like model and the training tool of S3.5 on the records of F1 and costs no build, so it is included and is the first family cut if the schedule slips. H3, a sensing method conditioned on receiver context, needs a model that the agreed scope does not build: it stays a hypothesis of the twin (S6.5, S6.7) and the paper states it as future work.

## What the paper claims and which cells support it

Three claims and one table of validation. A claim is supported by families of cells, and a family freezes everything but one [axis](../architecture/ABLATIONS.md). None of the three is a claim of acceleration: the receivers and their kernels are the work of others and are cited as such. What the paper argues is what the receiver's observation and the execution conditions of one GPU do to sensing, which is the relation between sensing algorithms and computer architecture that the call asks about.

| Claim | States | Families |
|---|---|---|
| C1. Receiver observation architecture | The sensing result depends on which stage and which reference signal the receiver exposes | F1, F2, F3, F4 |
| C2. Execution architecture for collocated ISAC | Sharing and isolation of one GPU decide whether a sensing result is delivered in time and what it costs the radio | F5, F6, F7, F8, F11 |
| C3. Controlled transfer between receivers | A finding made on the research receiver is tested on a second receiver at a matched cell | F9, F10 |
| E. Validation of the environment | The receiver reproduces the published benchmark row, and the eight scenarios function | Tables of I-01 |

| Family | Freeze | Vary | Host and cell | Built in |
|---|---|---|---|---|
| F1 Receiver stage | Episode, grant, noise, pilot support, chain, budget | `stage`: `o0_reference`, `o1_grid`, `o2_pilot_ls`, `o3_executed`, each with the chain fitted and thresholded on that stage | Staged harness, both cells | I-06 |
| F2 Training domain | The held-out executed input and the rule of the operating point | `training_domain`: `ideal`, `observation_matched`, `receiver_executed`, tested on `o3_executed` | Staged harness, both cells | I-06 |
| F3 Sensing source | Scene, trajectories, noise convention, chain | `source`: the eight entries | Staged, `demo_20mhz`, with `srs` at both cells | I-07, I-09 |
| F4 Sensing chain on SRS | The SRS occasions, the interval, the search region, the antennas, the rule of the operating point | `chain`: `aerial_isac_sdk` in its two arms against `project` | Staged, both cells | I-08 |
| F5 Sensing runtime | Records, weights, plan, arms, offered schedule | `runtime`: `reference`, `native` | Staged harness, both cells | Accepted in S3.6, measured in I-16 |
| F6 Observation path | Offered schedule, receiver build | Tap off against capture only: the cost of the export and of the ring | Staged harness and monolithic gNB | Accepted in S3.2 and S5.2, measured in I-16 |
| F7 GPU sharing on one Spark | Offered schedule, chain, cell | `gpu_sharing`: five entries, each under the overlap settings of I-05 | Staged harness, both cells | I-05 |
| F8 Receiver alone and scheduled gNB | Cell, sharing entry | `split`: `staged_harness`, `monolithic` | `demo_20mhz` | I-04 |
| F9 Receiver and host | Episode, grant, noise, frozen chain | `host`: `deepsig_ocudu`, `aerial_framework`, with the Framework's channel filter as a second factor of its own rows | `ota_100mhz` | I-10, I-11 |
| F10 Bandwidth | Numerology, DM-RS layout, scene, chain | `cell`: `demo_20mhz`, `ota_100mhz`, reported side by side and never pooled | Staged harness | I-02, I-06 |
| F11 Placement and isolation | Offered schedule, chain, cell | `placement` and `gpu_sharing`: one Spark under MPS, the station under MPS, under time slicing and in two GPU instances | Staged harness | I-12, I-13 |

Every family reports the three sides together and never as one score: detection at the fixed false-alarm point with late and missing results in the denominator, the true CRC and the decoded bytes of the radio with its service-time distribution, and the latency of the sensor by the [boundaries of the runtime page](../architecture/RUNTIME.md#timing-boundaries). [Measurement protocol](../research/EVALUATION.md)

<a id="left-to-the-twin"></a>

## What is left to the twin

The workshop does not replace a ticket. This table is the other half of the scope table: what the paper does not need, and the step of the twin that still builds it. A dated bullet of each card in the twin document says the same from its side.

| Not in the workshop paper | Stays with |
|---|---|
| Sustained operation of the DU for 30 minutes, the consumer stall and the restart of the sensor, the live feed of the radio side | S5.3, DT-03 |
| Split 7.2x through the RU emulator, and every split at `ota_100mhz` | S5.4, DT-04 and DT-07 |
| The ledger of what can move over the air. Here a planned cell carries its path as one field | S11.5, DT-05 |
| The DM-RS entry with three symbols | S6.14, DT-06 |
| The scene `lab_room`, impairment entries, a transmitter off the broadside of the array, stop and start motion, the check against a denser temporal reference | S6.1, DT-08 |
| The unseen-allocation split and capture sessions | S6.4, DT-09 |
| PUCCH and SRS scheduled by the DU with their executed processors, fusion across sources, the downlink through the channel broker | S6.9, DT-10 and OTA-03 |
| The baseline paced as a second MPS client, the comparison with the SDK's library, the input-only candidate on an executed SRS estimate, the released dApps | S6.15, DT-11, DT-12, DT-23 |
| The clutter and CFAR family, angle estimation, their native kernels, angle heads, joint objectives. With them the ranking of two sensing methods at one deadline under shared execution, which needs a native unit for both: here one chain is native | S6.2, S6.12, S6.3, S6.13, S6.6, S6.11, DT-12 to DT-18 |
| GRU and Transformer encoders, the conditioning input of H3, FP16 engines | S6.5, DT-16 |
| Memory paths, payloads, wait modes, the in-process control cell, the further sharing controls | S5.5, DT-19 |
| The rows of H3 and the graded rows of every chain family | S6.7, DT-20 |
| Measured channel-estimate data, the Aerial reference pins, the dApp adapter and its rehearsal | S6.8, DT-22, S11.2 |
| The fused engine, the Framework's emulators, its fronthaul layouts, its layout as a pipeline module, the injection seam, its three placements | S10.1, S10.2, S10.4, DT-24 to DT-28 |
| The whole chain of gates on a further host, the bundle and the session of a loan | S0.4, DT-29, DT-30, DT-46 |
| The bridge under pressure, the load at which a cell fails, MPS inside one instance, energy | S8.1, S8.2, DT-31, DT-32 |
| Two Sparks | S7.1 to S7.3 |
| Host tuning and calibrated service levels. Here the levels are declared | S5.6, S4.6, T8 |
| Protocol A, its campaign on three placements, the independent rerun by a second person | S9.1 to S9.5, T9 |

## Choose a step

The stages are the order of work. Three lanes can be worked beside each other from the second day on, because their steps start from different accepted steps: the lane of the Spark (I-04 to I-09), the lane of the Framework (I-10, I-11) and the lane of the station (I-12, I-13). Their hardware gates on one host run one at a time, under the lock of rule G5.

| Stage | Host | Index | Steps | Exit |
|---|---|---|---|---|
| [W1 - Prepare what is measured](#stage-w1) | Spark | I-01 to I-03 | The scaffold and the tables of the accepted environment, the second cell, the research sets | Every later step replays stored, split and labeled episodes at two cells, and has a gate, a cell list and a claim to attach to. |
| [W2 - Build the cells on one Spark](#stage-w2) | Spark | I-04 to I-09 | The sensor beside the scheduled gNB, the sharing controls with forced overlap, the stage matrix with its chains, SRS, the released baseline, the further sources | Every family but F9 and F11 launches on validation entries and reconciles. |
| [W3 - Carry the comparison to a second receiver](#stage-w3) | Where the Framework's container runs | I-10, I-11 | The Framework's receiver on the same grids, the parity of the two receivers | F9 has paired rows on validation entries. |
| [W4 - Carry the execution cells to the station](#stage-w4) | GB300 | I-12, I-13 | The short chain on the station, the GPU instances and their controls | F11 launches on the station, or is blocked with its reason. |
| [W5 - Stretch](#stage-w5) | Spark | I-14 | Baseband samples through the lower PHY of the monolithic gNB | The split-8 profile decodes with parity, or the step is not built. |
| [W6 - Freeze, measure, reduce and draw](#stage-w6) | Spark, GB300 | I-15 to I-17 | The rehearsal and the freeze, the campaign, the reduction with the figures | Every number of the paper is an entry of the claim map. |

<a id="calendar"></a>

**Target dates, set on 2026-12-09.** Results are due in under a week, and the manuscript has the two weeks behind them. The sections that need no new result, the introduction, the related work, the system and the method, are written from the first day, on the tables of I-01.

| Day | Target |
|---|---|
| Wed 9 Dec | This document applied. I-01 given out. The station powered and its preflight recorded. The demonstration suite, owed since S5.1, run once by hand. |
| Thu 10 Dec | I-01 and I-02 accepted. The budget of I-03 reviewed and its sets traced overnight. I-04, I-05, I-10 and I-12 given out. |
| Fri 11 Dec | I-03, I-04 and I-05 accepted. I-06 and I-07 given out. |
| Sat 12 Dec | I-06, I-07, I-10 and I-12 accepted. I-08, I-09, I-11 and I-13 given out. |
| Sun 13 Dec | **Decision day.** I-08 and I-11 accepted. I-09, I-13 and I-14 are accepted as far as they came: a cell of [the cut order](#rules-of-the-study) that is not accepted by the end of the day leaves the paper as a blocked cell with its reason. |
| Mon 14 Dec | I-15: the rehearsal in the morning, the freeze at noon. I-16 on the Spark. |
| Tue 15 Dec | I-16 on the station. I-17: reduction, findings, figures. |
| 16 to 22 Dec | The full draft. |
| 23 to 28 Dec | Review, and only reruns that a claim needs, under a new protocol version on the group `reserve`. Submission buffer. |
| Tue 29 Dec | Submission. |

## Implementation index

The index is the order of work of this document, I-01 to I-17. It is read as [the index of the twin document](DEVELOPMENT_DIGITAL_TWIN.md#implementation-index) is read: *Tickets* names every ticket a step draws on, *Starts from* names the steps that are accepted first, and *Closes when* is the acceptance. Three things differ here.

1. A step is a lean pass. Its card in this document is the whole instruction: what to build, the unit vectors, the run and the record. The cards of the tickets in the twin document are read for their interfaces and their vectors, and are not built beyond what the card here states.
2. *Starts from* may name a step of the twin document only where that step is accepted: this document starts from the present tree.
3. The gate of a step is `make accept-i<NN>`, the [lean gate](#the-lean-gate), and it writes a new run directory with the prefix `i<NN>`. The gate `make accept-s<ticket>` of a ticket is written by the twin, with the pass that completes the ticket.

**What a coding agent is given.** One index and what is accepted before it: *Build implementation index I-05 of docs/dev/DEVELOPMENT_INFOCOM_WS.md. I-01 and I-02 are accepted.* It reads, in this order: the row; the card of the step in this document; the cards that the row names in the twin document, for the interfaces and vectors the step's card points at; the [four rules](#four-rules) at the head of this document and the [rules of the study](#rules-of-the-study); the rules that every ticket follows, in the record of the demonstration: [how a ticket is implemented and signed off](DEVELOPMENT_DEMO.md#how-to-implement-and-sign-off-one-ticket) and [the interfaces between tickets](DEVELOPMENT_DEMO.md#interfaces-shared-across-tickets); and [the lean gate](#the-lean-gate). It delivers one patch for `git apply`, with the acceptance commands and with what a development host could not show.

| Index | Stage | Tickets | What the step builds | Starts from | Closes when | Accepted |
|---|---|---|---|---|---|---|
| I-01 | W1 | S9.1, S9.3, S0.4 | [The scaffold](#i-01): the lean gate, the draft of protocol W with its cell list, its declared levels and its claim map, the tables of the accepted environment, and the read-only preflight of a further host. | DT-01, DT-02 | `make accept-i01` | |
| I-02 | W1 | S6.14 | [The second cell](#i-02): the record `cell-profile/v1` for both cells, the grant of `ota_100mhz`, the default entry of every source, and the decode with the parity of O2 and O3 at that cell on the staged harness. | I-01 | `make accept-i02`, build accepted | |
| I-03 | W1 | S6.1, S6.4 | [The research sets](#i-03) at both cells with their groups, their budget reviewed before the trace, the windows and the join of the four stages. | I-02 | `make accept-i03`, build accepted | |
| I-04 | W2 | S5.3 | [The sensor beside the scheduled gNB](#i-04): the ring and the timed path on the DU of DT-02, with the arms tap off, capture only and concurrent. | I-01 | `make accept-i04`, build accepted | |
| I-05 | W2 | S5.5 | [The sharing controls with forced overlap](#i-05) on the staged harness: five entries, two overlap factors and the measured overlap. | I-02 | `make accept-i05`, build accepted | |
| I-06 | W2 | S6.7, S6.5 | [The stage matrix](#i-06): the records of O0 to O3 on the research sets, the two chains fitted per stage and cell, their engines, and the rows of F1 and F2. | I-03 | `make accept-i06`, build accepted | |
| I-07 | W2 | S6.9 | [SRS as a source](#i-07), staged on the pin's CUDA estimator at both cells. | I-03 | `make accept-i07`, build accepted | |
| I-08 | W2 | S6.15, S6.7 | [The released SRS chain as the baseline](#i-08), unmodified, with its arm `at_point` frozen before this project's chain is fitted on SRS, and the rows of F4. | I-07 | `make accept-i08`, build accepted | |
| I-09 | W2 | S6.9 | [The six further sources](#i-09), staged at `demo_20mhz` from the pin's own generators, in their cut order. | I-03 | `make accept-i09`, build accepted for the sources it holds | |
| I-10 | W3 | S10.2 | [The Framework's receiver on the same grids](#i-10): the stimulus, the tap on its estimator, its engines and the import of its estimates as observation records. | I-02 | `make accept-i10`, build accepted with the label `functional` | |
| I-11 | W3 | S10.3 | [The parity of the two receivers](#i-11) on the research set at `ota_100mhz`, with one frozen chain on both. | I-06, I-10 | `make accept-i11`, build accepted | |
| I-12 | W4 | S0.4 | [The short chain on the station](#i-12): its host profile, what is rebuilt and what is copied by hash. | I-01 | `host_chain.json` of the station | |
| I-13 | W4 | S8.1, S8.2 | [The GPU instances and their controls](#i-13): the inventory, the binding, and the cells MPS, time slicing and two instances on the station. | I-05, I-12 | `make accept-i13`, build accepted | |
| I-14 | W5 | S5.4 | [Baseband samples through the lower PHY](#i-14): the split-8 profile of the monolithic gNB at `demo_20mhz`. A stretch: no later step waits for it. | I-04 | `make accept-i14`, or not built | |
| I-15 | W6 | S9.1, S9.4 | [The rehearsal and the freeze](#i-15): the runner of the cell list, the whole list once on validation entries, then protocol W frozen by hash. | I-04, I-05, I-06, I-08, I-11 | `protocol.json` archived by hash and tagged | |
| I-16 | W6 | S9.4 | [The campaign](#i-16) on held-out entries, on the Spark and on the station. A session, no code. | I-15 | `campaign.jsonl` complete | |
| I-17 | W6 | S9.2, S9.5, S9.3 | [The reduction, the findings, the figures and the claim map](#i-17), rebuilt once from the raw records. | I-16 | The figures, the tables and `claim_map.json` | |

**A step that is cut.** I-09, I-13 and I-14 may be accepted in part or not at all. I-15 starts without them: their cells are then in the protocol as `blocked` with the reason, and the paper states the limit. I-08 and I-11 are required, and a pin that blocks one of them is recorded the same way.

**When the suites run.** The twin suite, `make test`, runs whole when a stage ends: after I-03, I-09, I-11, I-13 and I-17. The demonstration suite, `make test-demo`, is owed on the Spark since S5.1. It is run once by hand before I-04 is accepted, which is the first step here that adds native files, then when W2 ends and when W6 ends. It needs no GPU and runs while other work goes on.

## The lean gate

Decided with this document for its steps, on the rule of 2026-12-09 that [a gate tests the code of its ticket and what that code meets](DEVELOPMENT.md#what-the-gate-of-a-ticket-tests). I-01 builds it once, as `scripts/ws_gate.sh`, and every later step calls it with its own unit modules, build and driver.

| Step of `make accept-i<NN>` | Runs | Aim on the Spark |
|---|---|---|
| `static`, and the sort of what it named | `python scripts/demo_guard.py static`, then the sort that the gate of S5.1 holds, taken as it is | Under 1 s |
| Unit | The unit modules of the step alone, through `scripts/run_tests.py --suite twin --module`, and `tests/test_plan_documents.py` where the patch touches a document | Under 30 s |
| Build | Only what the step added, with the tests of that build | The step's own |
| Driver | On the hardware, with the smallest configuration that closes the step, on training and validation entries. It refuses to overwrite a run | The step's own |
| `built` | Only where a native tree gained a file | 11 s |
| `deployed` | Only where the patch touched a native tree, a build list, a shared tool or the host | 2 min 43 s |
| Summary | `summary.txt` in the run directory, at most 80 lines: the verdict, every count with its denominator, every refusal and every blocked cell. It is what is sent back | |

Four things a gate of this document does not do. It does not run the whole twin suite: 62 of its 79 s on the Spark are the modules of S5.1, and they run when a stage ends and in the hosted workflow on every push. It does not run the demonstration suite unless the sort says it is owed. It does not rehearse its driver on doubles: a driver has a mode `--plan` that resolves its configuration, its registry entries and its inputs by hash and launches nothing, and the unit gate runs that mode. And it does not run `deployed` behind a patch that only added Python, configuration or documents: `static` holds the frozen bytes.

**A quick check beside the gate.** `make check-i<NN>` runs `static`, the unit modules, the build and the driver, first with `--plan` and then on its smallest launch. It accepts nothing and is run between a change and the gate, as `make du-check` is.

**A patch stays small where it can.** A new module is preferred to a new option of a shared tool: a patch that changes `scripts/run_m1.py`, `scripts/run_demo.py`, the scorecard, the KPI stream or the page owes the demonstration suite in its gate, 25 to 26 min on the Spark. A tool of the study, such as `scripts/native_du.py`, is no shared tool. A patch names in its notes the modules of a ticket it started, so that the twin's pass finds them.

**What a failed run asks.** The cause is established from the logs and the records of the run before a correction is written. Where they do not show it, the next patch is a diagnostic and not a guess. The three corrections before the acceptance of S5.1 were each of a property of the pin that had been read from an interface or a configuration and not from the source that uses it, which is why a step here resolves at the pin first and holds the lines it rests on in its unit gate.

## Rules of the study

These hold for every cell of protocol W. Where they differ from the twin document they are the lean form that six pages and one week allow, and the twin's form replaces them for the longer study.

1. **Entries.** A set has the groups `training`, `validation`, `held_out` and `reserve`, split by trajectory before a window is cut. A loader refuses `held_out` unless the run names the frozen protocol by hash, and refuses `reserve` under version 1. The demonstration set grades nothing: its held-out entries were scored by the gates that built it.
2. **Operating point.** One rule for every arm of every family, declared before a set is traced: the target is 0.01 alerts per eligible target-absent opportunity, and the threshold of an arm is frozen on its validation negatives, after its whole chain. The rule needs 500 eligible validation negatives. An arm with fewer is reported at the finest target that leaves it five expected alerts, with that target stated, and is not ranked beside an arm at another target. A window inside the declared band of the threshold carries the bounds its count could take.
3. **Levels are declared, not calibrated.** The radio allowance is one slot from the release, 500 us at both cells: the grid of the next uplink slot of a burst arrives one slot later. A sensing decision has two deadlines after the last sample of its window, both fixed by the air interface: `d_slot`, the next slot boundary, and `d_period`, one TDD period, 5 ms. The levels file carries the status `declared`, which grades in protocol W and nowhere else. Which deadline the primary endpoint uses is fixed at the freeze, from validation runs, with its reason. A latency is always reported as its distribution with its sample count, so that a reader can apply another deadline. The calibrated levels of S4.6 stay the twin's.
4. **One factor, paired.** A comparison changes one axis, and the pair checker refuses another. Its arms share episode, grant and noise, run in one session, and follow the DSP-only control of that session. The warm-up loop is no sample, and the cold start of a receiver is reported apart.
5. **Uncertainty.** A paired difference is resampled over episodes, with the seed and the count in the protocol, and reported with its 95 percent interval. A difference is claimed where that interval excludes zero. Where it does not, the paper says that the row shows none. Every integer count of a figure is reduced a second time from the raw files.
6. **The host is prepared, not tuned.** A campaign session records its host state and passes the quiet-host check of `scripts/host_state.py`: the governor `performance`, no desktop session and no other compute client. Nothing else is tuned. A latency, a tail or a gap that a build acceptance did not expect is a line of the tuning ledger, as in the twin.
7. **Runtime.** A latency, a deadline or a contention effect is stated from a run of the native core. The delay-Doppler chain has no native unit, so it reports accuracy, and so does every source of I-09.
8. **Cells.** A result names its cell, and two cells are never pooled.
9. **A cell that cannot run is blocked with its reason.** It is never approximated from another host, entry or cell.
10. **The path over the air.** Every planned cell names the path it could take over the air, `acar_replay`, `rusim`, `ota` or `twin_only`, with the reason of a `twin_only`, as [the twin document defines them](DEVELOPMENT_DIGITAL_TWIN.md#what-can-move-over-the-air). The ledger of S11.5 later reads that field.

**The cut order.** If a step is not accepted by decision day, cells leave the paper in this order, first to last: I-14; of I-09 `prs`, `csi_rs`, `pucch_dmrs`, `pdcch_dmrs`, `pdsch_dmrs`, then `ssb`; family F2; of I-13 every cell but MPS and two instances at the common workload; of I-05 the entries `mps_static_sm` and `mps_thread_pct`. F1, the baseline of F7 with forced overlap, F4 and F9 are not cut: without one of them a claim has no cell, and the claim is then rewritten before the freeze.

<a id="resolved-at-the-pins"></a>

## Resolved at the pins on 2026-12-09

Read in the pinned sources before this document was written, each in the file that uses it. The two integration pages hold them with their files: [OCUDU](../integration/OCUDU.md#resolved-for-the-workshop-paper), [Aerial Framework](../integration/AERIAL.md#resolved-for-the-workshop-paper).

- **The pin's SRS estimator returns no estimate per subcarrier.** Its result is one wideband coefficient for each pair of receive and transmit port, an EPRE, an RSRP, a noise variance and a time alignment, on the host path and on the CUDA path alike. The least squares on the comb is formed inside it and does not leave it. On SRS the stage `o3_executed` is therefore that wideband result, and a delay-Doppler chain reads O1 or O2. The candidate of S6.15 that feeds the SDK the receiver's executed SRS estimate needs an export like that of S5.2 and is left to the twin.
- **The DU of the pin can schedule the default SRS entry.** Its SRS configuration takes a periodic resource with a period of 5 ms, comb 2, one symbol and a set `c_srs`. The workshop stages SRS, and the scheduled source is the twin's.
- **The pin generates five of the six further sources and receives the sixth.** It holds generators for the DM-RS of PDSCH and PDCCH, for NZP CSI-RS, for PRS and for the signals of the SSB. For PUCCH it holds estimators only. Its scheduler places CSI-RS by default and places no PRS, so `prs` is a staged source on any plan.
- **The pinned Framework is built on the grid of `ota_100mhz`.** Its PUSCH receiver takes a grid of 3,276 subcarriers with a type-1 DM-RS, and its tutorials run 273 blocks at 30 kHz with four receive antennas.
- **Its inner receiver returns no channel estimate.** It returns the soft bits and the post-equalization noise and SINR. Its channel estimator, a function of its own, forms three tensors: the matched filter on the comb for each DM-RS symbol, the filtered estimate on the comb for each DM-RS symbol, and one estimate per slot that is averaged over the DM-RS symbols and interpolated to every subcarrier. The first is the counterpart of O2. The second is the Framework's executed estimate: unlike O3 it is not interpolated in frequency. The channel filter is selected by name among four, one of which needs a trained configuration.
- **Its engines are compiled for one slot.** The slot number, the DM-RS identity, the allocation and the DM-RS symbols are constants at compile time, and the engines it ships are built for its own test vector and for GPU architectures that are not those of the Spark or of the station. A replay needs one engine for each uplink slot index of the schedule, lowered on the host that runs it.
- **The pin's CUDA PUSCH path is benchmarked at 273 blocks.** Whether the receiver patch of S5.2 exports O3 at that width is shown by I-02 on its first day and not assumed.

## Records this document adds

They join the [shared interfaces](DEVELOPMENT_DEMO.md#interfaces-shared-across-tickets) and those that [the twin document adds](DEVELOPMENT_DIGITAL_TWIN.md#rules-shared-with-the-demonstration). A record that the twin defined is built here in its lean form under the same name, so that the twin adds fields and breaks none.

| Crossing | Record and invariant |
|---|---|
| The study to every run of it (I-01, I-15) | `ws-protocol/v1`: the claims, the families, the planned cells, the hashes of the sets and their splits, of every artifact with its threshold, of the engines of each host, of the levels, of the runner and of the reduction, the comparisons with their decision rules, and the seed of the resampling. Frozen once. A changed threshold, split or rule is a new version. |
| A planned cell to its runs (I-01) | `ws-cell/v1`: the family and the claim, one entry per axis as an `isac-run/v1` object, the cell profile, the set and the group, the arms, the repetitions and the duration, the cell it is paired with, its path over the air, and its status `planned` or `blocked` with a reason. |
| The air interface to a grade (I-01) | `ws-levels/v1`: the allowance, the two deadlines and the false-alarm target, each with its basis, under the status `declared`. |
| A statement of the paper to its evidence (I-01, I-17) | `ws-claims/v1`: for every number, table and figure the claim it supports, its cells, its runs and the hash of its inputs. A number without an entry is not in the paper. |
| Cell profile to grant, episode and plan (I-02) | `cell-profile/v1`, as the twin defines it, with the default entry of every source. |
| Any reference signal to the observer (I-07, I-09) | `sensing-source/v1`, as the demonstration defines it, with the digest of the mask that the pin's generator wrote. |
| An external chain to the scorecard (I-08) | `baseline-run/v1`, as the twin defines it. |
| An episode to the Framework's receiver (I-10) | `aerial-stimulus/v1`, as the twin defines it, under the label `tv_direct`: no fronthaul was exercised. |
| A host to the accepted builds (I-12) | `host-chain/v1`, as the twin defines it, with the gates of the short chain. |
| Planned cells to executed runs (I-15, I-16) | `campaign/v1`, as the twin defines it: one line per attempt, and an executed cell is never overwritten. |
| Runs to figures (I-17) | `figure/v1`, as the twin defines it. |

<a id="stage-w1"></a>

## W1 - Prepare what is measured

Three steps, in order, and none needs a new native file. The first gives every later step its gate, its cell list and its claim, and turns the accepted runs into the tables of the paper that need no new measurement. The second is the earliest test of the largest risk on the Spark: whether the patched receiver decodes and exports its estimate at 273 blocks. The third traces everything that is replayed, once.

<a id="i-01"></a>

### I-01 The scaffold: gate, protocol draft and the accepted environment, `ws_protocol`

- **Tickets and pass.** The record, the validator and the planned cells of [S9.1](DEVELOPMENT_DIGITAL_TWIN.md#s9-1) as a draft, the claim map of [S9.3](DEVELOPMENT_DIGITAL_TWIN.md#s9-3), and the read-only preflight of [S0.4](DEVELOPMENT_DIGITAL_TWIN.md#s0-4).
- **Build.** (1) `scripts/ws_gate.sh` with the Makefile targets `accept-i<NN>` and `check-i<NN>`: [the lean gate](#the-lean-gate). It takes the sort of the gate of S5.1 as it is. (2) `experiments/infocom_ws/`: the draft `protocol.json`, `cells.jsonl`, `levels.json` and `claims.json` of the [records above](#records-this-document-adds), with the families F1 to F11 as planned cells. (3) `src/ocudu_cuda_isac/evaluation/workshop.py`: the validator and the pair checker of those records, on the registry of the [ablation axes](../architecture/ABLATIONS.md). (4) `scripts/ws_tables.py`: the tables of the accepted environment, read from the runs of record on the Spark, each number with its run and the hash of its file: the DeepSig Table II row of S1.2, the eight scenarios of S4.3 with what each launches and whether it functions, the time of a window by owner of S4.4, the native core against the Python reference of S3.6, the tap and the ring of S3.2, and the differences between the cuSense-like implementation and the published design, each line citing the contract and the run that shows it. A table carries the label `accepted demonstration, build acceptance`: it validates the environment and grades nothing. (5) `scripts/host_preflight.py`: one file of the standard library that reads the model, the OS, the kernel, the driver, the CUDA toolkit, TensorRT, the GPU with its MIG capability and state, the free disk, the container runtime and who holds the GPU, changes nothing and writes `host_preflight.json`. (6) The patch also brings the pages outside `docs/` in step: the sentence on the plan in the top-level `README.md` below its head, `experiments/README.md` and the conference matrix.
- **Unit.** Two cells that differ in `stage` and in `cell` are refused as a pair, and both keys are named. A cell with `stage: o0_reference` and a path other than `twin_only` is refused. A cell without a path is refused. A run that names `held_out` without the hash of a frozen protocol is refused, and one that names `reserve` under version 1 is refused. At 30 kHz `d_slot` is 500 us and `d_period` 5,000 us after the last sample. A level whose status is `proposed` grades nothing here. With a target of 0.01, 499 validation negatives are refused for that target with the count the rule needs, and 100 negatives resolve 0.05. A table number without a run is refused. A preflight report whose TensorRT differs from the reference host marks every engine for a rebuild and no artifact for a refit.
- **Run.** On the Spark, `make accept-i01`. It writes the tables from the runs of record and the draft records, and it launches no receiver. The preflight is run on the station on the same day, by hand, and its report is kept with the run when it exists: it is no condition of the acceptance.
- **Accept.** `ws_scaffold.json` with the hash of each draft record, the tables with their source runs, and the lines of the gate. The gate, the validator and the tables are what every later step uses.
- **Left to the twin.** The full protocol record of S9.1 with its slots per placement, the manifest and the recipes of S9.3, and the chain, the bundle and the session of S0.4.

<a id="i-02"></a>

### I-02 The second cell on the staged harness, `cell_profiles`

- **Tickets and pass.** [S6.14](DEVELOPMENT_DIGITAL_TWIN.md#s6-14) but for its DM-RS entry with three symbols.
- **Build.** In `src/ocudu_cuda_isac/episodes/cell.py`, the cell as a registered axis with the record `cell-profile/v1`. `demo_20mhz` is written beside the frozen grant record and episode set of the demonstration, which are not touched. `ota_100mhz` is 273 blocks at 30 kHz, a 4,096-point FFT, DDDDDDSUUU, one uplink layer, four RX at half a wavelength, MCS 10, and DM-RS type 1 on symbols 2 and 11: the layout of the demonstration, so that the two cells differ in bandwidth and in nothing else. Each profile holds the default entry of every source that I-07 and I-09 tap: for SRS the values that the card of [S6.9](DEVELOPMENT_DIGITAL_TWIN.md#s6-9) states, and for each further source its slot, its symbols, its band and the configuration its generator is called with. A profile does not change once a set is traced against it. The new cell gets its grant record beside the frozen ones, through the fixture adapter of S2.1, with both transmit references. A grant record, an episode set, an artifact, a plan and an engine name their cell and are refused on another.
- **Unit.** `ota_100mhz` has 3,276 subcarriers and occupies 98.28 MHz, with a nominal delay bin of 10.2 ns against 54.5 ns for the 18.36 MHz of `demo_20mhz`. The comb holds 1,638 pilots per DM-RS symbol and port, and the unambiguous delay is 16.67 us in both cells. The receiver's estimate with two DM-RS symbols is 26,208 values and 104,832 bytes in FP16, and the stored grid is 733,824 bytes. One window of three slots holds 78,624 estimates against 14,688 in the demonstration. An artifact of `demo_20mhz` offered to a plan of `ota_100mhz` is refused with both names, and a profile whose block count does not fit its FFT size is refused.
- **Run.** On the Spark: realize the grants of the new cell on the uplink slots, decode each on the host path and on the resident CUDA path of the accepted build, through unity first, export O2 and O3 and repeat the three parity classes of S5.2 with tolerances declared for this cell. Trace one reference pair and a smoke set at the cell. Record the bytes per opportunity and the PUSCH service time of the cell, not graded. Run the Table II row of the pin at 100 MHz where the paper has one, and record it beside the paper as S1.2 did.
- **Accept.** `cell_profiles.json` with both profiles, the grant records, the decode and parity results at the new cell and the storage a set needs. Where the resident path or the export does not run the profile, the record says which path executed and why, and the cells of the paper at `ota_100mhz` are blocked on that reason until it is repaired: that is found on the first day and not at the freeze.
- **Left to the twin.** The DM-RS entry with three symbols, which is the one the published system reads, and the scheduled DU at this cell (DT-06, DT-07).

<a id="i-03"></a>

### I-03 The research sets, their groups and the join of the stages, `paired_episodes`

- **Tickets and pass.** [S6.1](DEVELOPMENT_DIGITAL_TWIN.md#s6-1) in the room of the demonstration, and of [S6.4](DEVELOPMENT_DIGITAL_TWIN.md#s6-4) the split, the windows and the join.
- **Build.** With the accepted exporter of S2.2, five set configurations in the scene `demo_room`, on one list of trajectories: `ws_pusch_20` and `ws_pusch_100`, eight TDD periods with all three uplink slots, as the demonstration set; `ws_srs_20` and `ws_srs_100`, 32 periods on the slot of the SRS occasion; and `ws_sources_20`, 32 periods on the slots that the default entries of the further sources name. What the demonstration set could not show is varied here, by declaration: the noise at three levels, the static clutter in three states that change the target-absent and the target-present member of a pair alike, and more trajectories than five. A pair stays matched: one grant, one noise realization. Every trajectory has a group, and one group is `reserve`. In `src/ocudu_cuda_isac/sensing/windows.py`: the split before a window is cut, pairs kept together, the window index, and the join of the four stages of one opportunity by episode, grant and time on common pilot support. O0 is the stored channel on the pilot elements and is read by the evaluator and by offline oracle rows only. Scalers and backgrounds are fitted on the training group.
- **The budget is reviewed before the trace.** The step first writes `set_budget.json` and stops: for every set the trajectories and episodes of each group, the opportunities, the bytes, the estimated time of the trace, and for each chain its eligible validation negatives with the finest false-alarm target they resolve by rule 2. The trace starts when the budget is approved, and the approval is recorded. The default bound is 300 GB and one night for all five sets. A set that exceeds it is cut by trajectories at `ota_100mhz` first, and never by stages, by pairs or by the group `reserve`. Nothing under `data/episodes/` is removed to make room.
- **Unit.** A trajectory that two groups name and a pair whose members lie in two groups are each refused, and so is a training entry that names a held-out trajectory. Shuffling the order of a manifest keeps the membership and the hashes. Changing a future value or a truth field leaves the bytes of the current features unchanged. A missing pilot has a false validity bit, and a physical zero a true one. A reader without a frozen protocol cannot open `held_out`, and none can open `reserve`. The analytic checks of the exporter are those that S2.2 accepted and are run on one entry of each new set.
- **Run.** On the Spark, in the simulation environment of S0.2: trace, verify every hash, and count.
- **Accept.** `episode_index.json`, `splits.json`, `window_index.jsonl` and the coverage of each stage with its denominator. Beside them the parameter table of the generator, which the paper prints: the scene and its materials, the array, the target model with its RCS, the solver settings, the trajectories and the noise convention.
- **Left to the twin.** The scene `lab_room`, the impairment entries, the transmitter off the broadside of the array, stop and start motion, the check against a denser temporal reference, the unseen-allocation split and the further cases of both cards.

<a id="stage-w2"></a>

## W2 - Build the cells on one Spark

Six steps on the Spark, all behind W1. I-04 and I-05 are the native lane and need no research set. I-06 is on the critical path: the freeze waits for its chains. I-07 to I-09 are the sources. Every step is build accepted on training and validation entries.

<a id="i-04"></a>

### I-04 The sensor beside the scheduled gNB, `du_soak`

- **Tickets and pass.** Of [S5.3](DEVELOPMENT_DIGITAL_TWIN.md#s5-3) the ring and the timed path on the DU, and the ledger that reconciles a launch. No soak.
- **Build.** In new files under `native/ocudu_adapter/du/`, attach the fixed-capacity observer pool of S3.2 to the DU path of S5.1, in the timed mode without a digest, so that a capture no longer waits for the one before it. The opportunity ledger counts the grants that the scheduler issues behind its close and reconciles them at shutdown. `sense_host` runs as the second MPS client on the DU's records. A record of a partial-band grant is placed at its block offset in the frame of the cell's plan, and the rest of the frame is invalid. The launcher of the DU gains the arms tap off, capture only and concurrent. The decisions of the sensor beside the DU carry the label `load_only` and are in no sensing count: the DU replays the stimulus classes of S5.1 and not an episode, so this family states what sensing costs the scheduled gNB and how long the sensor takes there, and nothing about detection.
- **Unit.** With two observer credits and no release, three grants: the first two publish, the third drops observer work, and all three radio jobs dispatch. A completion of an old epoch never releases a slot of the new one. A record of blocks 10 to 41 lands at subcarrier 120 of the frame. A window of which one slot was not captured, or whose slot the scheduler gave to a grant outside the set, is ineligible and counted. A decision with the label `load_only` that reaches a detection count is refused.
- **Run.** On the Spark, at `demo_20mhz` with the allocation `wide`, one launch per arm on the declared grant set. Record the time from the grid of a slot to its result for each arm, the tap, the publication, the sensor's time from the last record of a window, and the high-water mark of the pool.
- **Accept.** `du_sensing.json`: every offered grant in both record files exactly once in each arm, the known payloads decoded to their bytes with the tap off and on, the credits reconciled at shutdown, and one decision for every complete window. The first launch on the Spark with a count of `scheduler_attach` above zero is recorded, as S5.1 asks.
- **Demonstration guard.** The patch adds native files: its gate rebuilds the adapters, runs `built` and `deployed`, and the demonstration suite is owed when W2 ends.
- **Left to the twin.** The 30-minute runs, the consumer stall, the kill and the restart of the sensor with its cost, the live feed of the radio side, the exported counters, and an episode replayed on the DU so that its decisions are scored (DT-03).

<a id="i-05"></a>

### I-05 The sharing controls with forced overlap, `memory_paths`

- **Tickets and pass.** Of [S5.5](DEVELOPMENT_DIGITAL_TWIN.md#s5-5) the sharing controls on the sensor's client and the bullet on forced overlap. No memory path and no in-process cell.
- **Build.** Configurations in `experiments/infocom_ws/sharing/` and a launcher of the study that drives the arms of S4.1 without editing `scripts/run_m1.py`. The entries are `mps_default`, `mps_priority`, `mps_thread_pct`, `mps_static_sm` and `time_slicing`, each set on the sensor's client and never on the receiver, each read back from the MPS control interface. An entry that the installed release or the GB10 does not offer is a blocked cell with that reason and never a silent default. Two factors force the two clients to overlap, each varied alone: `window_phase`, by which a window of three consecutive uplink slots ends at the first or the second slot of a burst in place of the third, so that its submission meets the decode of the next slot; and `sensor_load`, by which the plan is submitted 1, 2, 4 and 8 times per window. Resolve in the tree first how the accepted sensor host takes them. Where it cannot be configured so, they are built as new files of the native core under rule G3, the plan of the demonstration stays what it is, and the acceptance names `make core-build`. The overlap is measured and not assumed: the fraction of submissions whose interval on the device intersects a decode interval, from the marks that both processes already write.
- **Unit.** With decodes from 0 to 180 us and from 500 to 680 us, a submission from 150 to 290 us overlaps the first by 30 us, and one from 200 to 340 us overlaps none. Four submissions of which one overlaps give 0.25. A comparison in which two factors changed is refused. An entry whose setting does not read back is a blocked cell and not a run.
- **Run.** On the Spark, each entry against `mps_default` with the arms DSP only, capture only, sensor only and concurrent on one offered schedule, at `demo_20mhz` with the accepted engine. The cells at `ota_100mhz` use the engine of I-06 and are run in the rehearsal of I-15. Every cell starts from its own state of the daemon, and after the sweep the default state is read back.
- **Accept.** `sharing_matrix.json`: for each cell the setting read back, the measured overlap, the PUSCH service time and the sensor's latency with their sample counts, the true CRC and the bytes against the arm with the sensor off, and the blocked cells. A cell is called a contention cell only where its overlap is not zero. In the accepted arms of the demonstration no submission met a decode in 960 windows, so a sharing entry that is compared without these factors compares nothing.
- **Left to the twin.** The memory paths, the payloads, the wait modes, the in-process control cell, the captured graph, the weighted time slicing, the memory limit, the stream priority of the receiver and the sensor's release (DT-19).

<a id="i-06"></a>

### I-06 The stage matrix and its chains, `domain_matrix`

- **Tickets and pass.** Of [S6.7](DEVELOPMENT_DIGITAL_TWIN.md#s6-7) the rows of H1 and H2 with their checker. Of [S6.5](DEVELOPMENT_DIGITAL_TWIN.md#s6-5) its reference entry alone, the cuSense-like CNN, at both cells.
- **Build.** (1) Replay the training and validation entries of `ws_pusch_20` and `ws_pusch_100` through the staged harness with the patched receiver, and keep the records of O2 and O3 with the radio outcome of every opportunity. Form O1 and O0 offline on the same pilot support: O1 is the least squares that a sensor would compute from the grid exported at ingress, and O0 is the stored channel. (2) Fit the two chains for each cell and stage, with the tools that S3.4 and S3.5 accepted, on one budget and the same three seeds for every stage of a comparison: the delay-Doppler branch with its presence head, and the cuSense-like CNN. The CNN fitted on O0, on O2 and on O3 is the entry `ideal`, `observation_matched` and `receiver_executed` of the axis `training_domain`. (3) Freeze each threshold on the validation negatives of its own arm, by rule 2. (4) Export the cuSense-like artifacts of O3 at both cells by the route of S3.6, build their engines on the Spark, and compare the reference with the native core on the same records. (5) Write the rows of F1 and F2 into the cell list. F1 pairs a stage with the chain fitted on that stage. F2 tests the three training domains on the executed stage. Each row passes the pair checker. The artifacts are also tested on the stages they were not fitted on, each arm with its threshold frozen on the validation negatives of the stage it reads, so that the matrix of training stage by tested stage is whole: its diagonal is F1, its column of the executed stage is F2, and the rest is reported as exploratory. Beside the detection of each stage the matrix states what that stage exports: its bytes per opportunity, from the configuration, and its tap time where a run of the tap exists.
- **Unit.** A manifest with one changed noise seed or allocation in a purported pair fails. Two scene pairs with the same slot number never merge. A deployed predictor with a field derived from O0 is refused, and so are a threshold chosen on a held-out entry and an O3 row that does not name its producing backend. A toy comparison of three rows with two paired ones reports a coverage of 2 of 3. On common pilot support the least squares of O1 equals O2 within the declared tolerance of the arithmetic, which is the control of the row: an ingress tap exposes on the pilots what the pilot stage exposes, at seven times the bytes.
- **Run.** On the Spark, on training and validation entries. Every row launches and reconciles, and the decisions of the native core equal those of the reference or each flip is listed with its margin.
- **Accept.** `domain_matrix.json` with the rows and their paired runs, `model_registry.json` with every artifact, seed, threshold and engine by hash, and `runtime_parity.json` for each cell. Nothing is graded. The PUSCH service time and the latency of the sensor at `ota_100mhz` are recorded for I-15.
- **Left to the twin.** The GRU and the Transformer, the conditioning input and the rows of H3, the FP16 export, the encoders fitted on SRS, and the graded rows of the further chain families (DT-16, DT-20).

<a id="i-07"></a>

### I-07 SRS as a source, `channel_sources`

- **Tickets and pass.** Of [S6.9](DEVELOPMENT_DIGITAL_TWIN.md#s6-9) the source `srs`, staged.
- **Build.** Register `srs` in `src/ocudu_cuda_isac/sensing/sources/` with the default entry of the cell profile. A fixture in a new directory of the adapter writes the transmit grid of an occasion with the pin's own sequence generator and binds it by hash. The channel application of S2.3 forms the received grid on the SRS symbol, and the pin's CUDA estimator executes on it, staged. An occasion yields the O1 grid of its symbol on the four antennas, O2 as least squares on the comb, and the result of the estimator as [the pin returns it](#resolved-at-the-pins): the wideband coefficients and the time alignment, recorded as the executed evidence of the source.
- **Unit.** At `demo_20mhz` the sounding band is 48 of the 51 blocks: 288 pilots on the comb, a Zadoff-Chu length of 283, 17.28 MHz and a nominal delay bin of 57.9 ns. At `ota_100mhz` it is 272 of the 273 blocks: 1,632 pilots, a length of 1,627, 97.92 MHz and 10.2 ns. The unambiguous delay is 16.67 us at both. One occasion per period of 5 ms is 200 occasions per second: at 3.5 GHz the rate of change of the path length is unambiguous within 8.57 m/s either way, an interval of 32 occasions spans 160 ms with a Doppler bin of 6.25 Hz, and a path that shortens by 1 m/s has a Doppler of +11.67 Hz. Least squares on a flat channel recovers it. On the unity channel the pin's estimator reports a time alignment of zero within its resolution and equal coefficients on the four ports. A configuration with hopping, with a second occasion in a period or with a band that does not start at the first block is accepted as an entry and refused as the input of the baseline.
- **Run.** On the Spark, the training and validation entries of `ws_srs_20` and `ws_srs_100`.
- **Accept.** The row `srs` of `source_matrix.json` at both cells: the digest of the mask, the bandwidth, the cadence, the executing processor, the evidence it yields and the eligible counts.
- **Left to the twin.** SRS scheduled by the DU, the export of the estimator's least squares, and every further SRS entry (DT-10).

<a id="i-08"></a>

### I-08 The released SRS chain as the baseline, `srs_sdk_baseline`

- **Tickets and pass.** Steps 1 and 2 of the Integrate step of [S6.15](DEVELOPMENT_DIGITAL_TWIN.md#s6-15) with its Build, and the rows of that family in [S6.7](DEVELOPMENT_DIGITAL_TWIN.md#s6-7).
- **Build.** The four parts of the card, and no sensing in the adapter: the environment `isac-sdk/` from an export of the pinned commit; `verify`, which proves every installed file against the pin and runs the SDK's own tests; `export` and `to_trace`, which hand the SRS occasions of a run to the SDK's own writer; `run`, which calls `aerial-isac detect-measured`; and `import`, which maps its results to the decision record. Two arms of one code: `as_shipped`, with the SDK's flags and detection file, and `at_point`, which changes the interval and `cfar.pfa` through the SDK's own interface until the rule of the operating point is met on the validation negatives. **Order inside the step.** The configuration of `at_point` is frozen and hashed first. Only then is the delay-Doppler chain of this project fitted and thresholded on the same occasions, the same interval and the same search region, and its artifact names the hash of the baseline's record: the baseline is not chosen after a result. The rows of F4 pair an arm of the baseline with the chain of this project under the pair checker of the card.
- **Unit.** In `isac-sdk`, on fixtures, with no GPU. The SRS sequence of OCUDU's generator equals the one the SDK builds for the same parameters, pilot for pilot within 1e-6, at both cells. A trace written from a known channel returns it within the rounding of half precision, 4.9e-4 for a sample of magnitude 1. The trace of the SDK's own closed-form source gives an observation at the set range and velocity within the resolution cell that the SDK reports. A path length of 30 m maps to a bistatic path time of 100.07 ns. An interval with two observations inside the search region and one outside is one alert, with the stronger of the two, and a skipped interval is ineligible and no miss. Refused, each with its reason: an installed file that differs from the pin by one byte, a changed setting that `at_point` does not list, and a pairing whose arms differ in interval or in search region.
- **Run.** On the Spark, at both cells, on the validation entries of the SRS sets.
- **Accept.** `srs_baseline.json` with the commit and the result of `verify`, both arms with their denominators and skipped intervals, the frozen configuration of `at_point` with every setting that differs from the shipped one, and the time per interval of the baseline with its runtime named. That time is recorded beside no latency of this project: the delay-Doppler chain has no native unit.
- **Demonstration guard.** The environment brings its own CUDA libraries and changes no package of the host or of `isac` (rule G7). Its runs hold the lock of rule G5.
- **Left to the twin.** The baseline paced as a second MPS client beside the receiver, the comparison with the SDK's library that S6.2 carries out, the input-only candidate, which the pin [does not allow as it is](#resolved-at-the-pins), the learned candidates and the released dApps (DT-11, DT-12, DT-23).

<a id="i-09"></a>

### I-09 The six further sources, `channel_sources`

- **Tickets and pass.** Of [S6.9](DEVELOPMENT_DIGITAL_TWIN.md#s6-9) the sources `pdsch_dmrs`, `pdcch_dmrs`, `csi_rs`, `prs`, `ssb` and `pucch_dmrs` at `demo_20mhz`, staged and offline.
- **Build.** One native fixture tool that calls the pin's own generator for each downlink signal, under the default entry of the cell profile, and writes the transmit grid with the mask of the elements it filled, by hash. For `pucch_dmrs` the pin holds a receiver and no generator: the fixture forms the reference from the pin's sequence primitives, and the pin's own PUCCH receiver proves it on the unity channel. The replay is offline and in Python: the received elements are the stored channel times the reference plus the noise of the set, with the quantization of the stored grid declared, then least squares on the reference, then the delay-Doppler chain of S3.3 and S3.4 fitted and thresholded for that source. A downlink source is observed at the UE's position through one receive plane, and its rows carry the label `simulated_reception`. The step accepts the sources in the reverse of [the cut order](#rules-of-the-study), and a source it does not reach is a blocked cell.
- **Unit.** The mask that a generator wrote equals the mask of the cell profile, element for element, or the source is refused before anything is replayed. PDCCH DM-RS occupies subcarriers 1, 5 and 9 of every block of its REGs. PUCCH format 2 DM-RS occupies subcarriers 1, 4, 7 and 10, and format 1 all twelve on alternate symbols from the first. PDSCH type-1 DM-RS matches the comb of PUSCH. PUCCH format 0 carries no DM-RS and is refused. A source of one block spans 360 kHz and has a nominal delay resolution of 2.78 us, and a CORESET of 24 blocks spans 8.64 MHz and has 115.7 ns. Least squares on a known flat channel recovers it for every source. A reference of zero power and two sources that claim one element of a slot are refused.
- **Run.** On the Spark, the training and validation entries of `ws_sources_20`.
- **Accept.** The rows of `source_matrix.json`: for each source the digest of its mask, its occupied bandwidth, its pilots per occasion, its cadence, its nominal resolution and ambiguity in delay and Doppler, the processor that executed, the evidence it yields and its eligible counts. A source reports accuracy only.
- **Left to the twin.** The same sources scheduled by the DU with their executed processors and decode outcomes, the fusion of sources, and the downlink through the channel broker (DT-10, OTA-03).

<a id="stage-w3"></a>

## W3 - Carry the comparison to a second receiver

Two steps. They prove nothing about a real-time pipeline, and they do not need one: the claim is that an observation and a finding are tested on a second receiver from one stimulus. The Framework runs in its own container and never in `isac`, and the two exchange files. I-10 starts as soon as the second cell exists and can be built beside W2.

<a id="i-10"></a>

### I-10 The Framework's receiver on the same grids, `framework_pusch`

- **Tickets and pass.** Of [S10.2](DEVELOPMENT_DIGITAL_TWIN.md#s10-2) the stimulus and the mapping of the estimate to the observation record, with the pipeline fed at its input: the layout that the card names `tv_direct`. No emulator and no fronthaul.
- **Build.** In `adapters/aerial_framework/`. (1) `scripts/export_aerial_stimulus.py` writes, for each opportunity of an entry at `ota_100mhz`, the received grid of S2.3 in the layout of the Framework's input, with the parameters that its receiver takes from the grant, as a record `aerial-stimulus/v1` with the label `tv_direct`. (2) A tap, run in the Framework's container on the pinned tree with no file of it edited: it calls the Framework's own channel estimator and inner receiver and returns [the three estimates](#resolved-at-the-pins) beside the receiver's own outputs. It is lowered by the Framework's own route into one engine for each uplink slot index of the schedule, and the same function run without lowering is its reference arm. (3) An importer that maps the matched filter and the filtered estimate of each DM-RS symbol to observation records under the key `host`, with the antenna order, the pilot support and the slot time of the grant. The channel filter is an entry of the rows: the default of the pin, and the two others that need no trained configuration.
- **Unit.** A fabricated tensor in the Framework's layout maps to the observation record with the right antenna order, pilot support and slot time, and a swapped axis is caught by the encoded-index fixture of S2.2. A vector whose cell differs from the cell of an engine is refused with both names, and so is one whose slot index has no engine. The engine and its reference agree on a fixed input within the declared tolerance.
- **Run.** Where the Framework's container runs, the Spark first: the host and its GPU are recorded, and the estimates of a receiver do not depend on which of the lab's GPUs computed them beyond the declared tolerance. The proof of a vector is a decode: for the unity channel the Framework's receiver returns the original transport block. Then the control of the port, on the reference pair of I-02: its matched filter equals O2 of DeepSig-OCUDU on the comb within the declared tolerance. Two receivers that are handed one grid form one least squares, and a difference there is a fault of the stimulus or of an axis and not a finding.
- **Accept.** `framework_run.json` with the revision of the Framework, the engines by hash with the host they were built on, the decode of the unity vector, the control, and the label `functional`. A run of this step supports no latency statement.
- **Demonstration guard.** The Framework is built and run in its own container (rule G7), and its runs on the GPU hold the lock of rule G5.
- **Left to the twin.** The MAC and RU emulators with their test vectors, the fronthaul layouts and the label `timing_valid`, the core as a pipeline module, the estimate published through the ring to a live sensor, the fused engine, the injection seam, the filter that needs training, and the three placements (DT-24 to DT-28).

<a id="i-11"></a>

### I-11 The parity of the two receivers, `receiver_parity`

- **Tickets and pass.** [S10.3](DEVELOPMENT_DIGITAL_TWIN.md#s10-3) on the records of I-10.
- **Build.** In `src/ocudu_cuda_isac/evaluation/receivers.py`, pair the observations of the two receivers by episode, grant and noise realization, compare the estimates on common pilot support, and run one frozen chain on both: the cuSense-like chain that I-06 fitted on O2 at `ota_100mhz`, whose input is the comb that both receivers supply. It is not fitted again. The rows of F9 are the least squares of each receiver, the executed estimate of each on the comb, and the Framework's estimate under each channel filter.
- **Unit.** Two fabricated observation sets that differ by a known complex scale and a shift of one subcarrier are reported as exactly that. Records without common support are excluded and counted. A model that was fitted again on one receiver is refused as the frozen model of the comparison.
- **Run.** The validation entries of `ws_pusch_100` through both receivers.
- **Accept.** `receiver_parity.json` with the paired identifiers, the coverage with its denominators, the error between the estimates of each pair of rows, the decisions of the frozen chain on each, and the revision of each stack. Two receivers are not expected to give equal decisions: what moves between them is the result.
- **Left to the twin.** The comparison on each placement of the Framework and its third receiver, Aerial's L1 (DT-27, DT-33, OTA-07).

<a id="stage-w4"></a>

## W4 - Carry the execution cells to the station

Two steps on the GB300. They depend on the station being powered, on the network and able to change its MIG state, which no step of this document controls: the preflight of I-01 is run there on the first day so that every difference from the Spark is known before a build starts. If the station is not ready on decision day, family F11 is blocked with that reason and the paper reports one Spark.

<a id="i-12"></a>

### I-12 The short chain on the station, `host_chain`

- **Tickets and pass.** Of [S0.4](DEVELOPMENT_DIGITAL_TWIN.md#s0-4) the host profile and the gates that the cells of F11 execute. Not the whole chain.
- **Build.** A host profile under `configs/hosts/` names the PHY CPU set, the core of the sensor, the CPUs of the tools and the MPS pipe directory, and is given to the frozen configurations as an overlay that the launch specification records. `scripts/host_chain.py` runs an ordered list of existing gates, stops at the first that fails and resumes there: the environment of S0, the receiver build of S1.1 with the host's own CPU target and CUDA architecture, the patched receiver, the adapter, the core and its engines, the decode of S2.4 on the reference pair, the parity of S5.2, the core of S3.6 and the two clients of S4.1. It fits no model: the frozen artifacts of I-06 are copied, verified by hash and scored on the host's own replay of validation entries against the scores of the Spark.
- **Unit.** A chain of five gates in which the third fails stops there and names it, and a second call resumes at the third. An artifact that differs from the reference by one byte is refused before any replay. A host profile whose PHY CPU set holds the core of its sensor is refused, and one that names CPU 24 on a host of 20 is refused with the count. A reference logit of 8.8640 and a host logit of 8.8641 pass a tolerance of 1e-3 with their difference listed, and fail one of 1e-5.
- **Run.** On the station.
- **Accept.** `host_chain.json` of the station: the verdict of every gate of the list, what was rebuilt and what was copied, and every difference from the Spark. The station produces evidence only after its chain has passed.
- **Left to the twin.** The first run in a second checkout, the whole chain of gates, the bundle, the session and the roles (DT-29, DT-30, DT-46).

<a id="i-13"></a>

### I-13 The GPU instances and their controls, `mig_bridge`

- **Tickets and pass.** Of [S8.1](DEVELOPMENT_DIGITAL_TWIN.md#s8-1) the inventory, the binding and the launcher. Of [S8.2](DEVELOPMENT_DIGITAL_TWIN.md#s8-2) the cells at a common workload.
- **Build.** A reader of the station's inventory: the GPU, its instances with their identifiers and profiles, and the state of MIG. A launcher that binds the receiver and the sensor each to its own GPU instance by MIG UUID and proves the binding from each worker's own device. The bridge between two instances is the ring of S3.2, which is host memory. The cells are the full device under MPS, the full device under time slicing, and two GPU instances, each with the arms of I-05, at the workload of the Spark's baseline and under the factor `sensor_load`. The two states of the station, MIG off and MIG on, are two sessions, each with its own DSP-only control. A change of state is made by the administrator of the station and is a host change under rule G7.
- **Unit.** Saved inventories with two compute instances on one GPU instance, with reversed roles, with a wrong parent GPU, with a duplicate UUID and with too little memory are each refused before a worker starts. A valid inventory of two instances launches exactly two workers with disjoint bindings. The pair checker refuses an isolated run on an instance of another size, and a measurement of the Spark offered as the control of a cell of the station. A service time of 4 ms alone and 6 ms concurrent is a slowdown of 1.5 at the stated boundary.
- **Run.** On the station, on validation entries, each state in its own session.
- **Accept.** `mig_inventory.json` and `station_matrix.json`: the cells of the two states with their controls, the binding of each worker, the distributions with their sample counts and the blocked cells. Isolation is read on the station against MPS on the same station, and never against the Spark: the two machines differ in capacity.
- **Left to the twin.** The bridge under a slow consumer, the load at which a cell fails, both workloads as two MPS clients inside one instance, energy, and the rows of the Framework (DT-31 to DT-33).

<a id="stage-w5"></a>

## W5 - Stretch

One step, and no later step waits for it. It is given out only when I-04 is accepted and a lane is free.

<a id="i-14"></a>

### I-14 Baseband samples through the lower PHY, `split_profiles`

- **Tickets and pass.** Of [S5.4](DEVELOPMENT_DIGITAL_TWIN.md#s5-4) the split-8 profile at `demo_20mhz`.
- **Why it is here.** The scheduled gNB of DT-02 is fed at the grid of the upper PHY, so its lower PHY does not execute. Until this step is accepted the paper describes that host as the monolithic gNB fed at the upper-PHY grid, and does not call a result of it split 8.
- **Build.** A third receiver build with ZeroMQ on, in its own directory with its own receipt, a launch profile of the split, and an ingress adapter that modulates the stored grid of a slot to baseband samples and hands them to the ZeroMQ radio. The accepted builds are not reconfigured.
- **Unit.** A split-8 profile on a build without ZeroMQ is rejected with the option's name. At 20 MHz and 30 kHz the profile states a 768-point FFT at 23.04 MS/s. One slot is 11,520 samples: one symbol with a cyclic prefix of 66 samples and thirteen with 54. A known grid that is modulated with those prefixes and demodulated returns within the declared tolerance. A profile whose split differs from the split in the binary's startup log fails.
- **Run.** On the Spark: the true CRC, the decoded bytes, O2 and O3 against the staged reference within the declared tolerance.
- **Accept.** One row of `split_matrix.json`, executed or blocked with its reason. Timing label: none in ZeroMQ lockstep.
- **Left to the twin.** Split 7.2x through the RU emulator and every profile at the second cell (DT-04, DT-07).

<a id="stage-w6"></a>

## W6 - Freeze, measure, reduce and draw

Three steps. The study is frozen before a held-out entry is read, measured in one campaign, and reduced with full denominators. Nothing changes after the first held-out entry was read: a change that the analysis asks for is a new version of the protocol, graded on the group `reserve`, and the paper says which version a figure comes from.

<a id="i-15"></a>

### I-15 The rehearsal and the freeze, `ws_protocol`

- **Tickets and pass.** The freeze of [S9.1](DEVELOPMENT_DIGITAL_TWIN.md#s9-1) in its lean record, and the runner of [S9.4](DEVELOPMENT_DIGITAL_TWIN.md#s9-4) with its rehearsal.
- **Build.** `scripts/run_workshop.py` with `src/ocudu_cuda_isac/evaluation/campaign.py`: it executes the cell list of a protocol and keeps the record `campaign/v1`, one line per attempt. Before the first cell of a session it checks that the lock of rule G5 is free, that the receipts verify, that the engines are those of the host, and that the host state is recorded and quiet. It runs the cells of a session in the seeded order of the protocol, the DSP-only control first and one warm-up loop that is no sample, resumes after an interruption without running an executed cell again, never overwrites a run, and refuses a cell whose inputs no longer have the hashes of the protocol. With `--entries validation` it is a rehearsal.
- **Unit.** A protocol of six cells with three repetitions gives eighteen attempts, in the same order on two hosts for one seed. An interruption after seven executed attempts resumes with the remaining eleven. A failed attempt stays in the record, and its repetition is a nineteenth line. A cell whose episode hash changed is refused with the name of the entry. A held-out entry under a protocol that is not frozen is refused. A rehearsal writes no line that a graded run would read.
- **Run.** The whole list once on validation entries, on the Spark and on the station where I-13 is accepted. A cell that does not function is repaired before the freeze and never after it. The duration of the list is measured here: the campaign on the Spark is to fit one night, and a list that does not is cut by sweep points and never by arms or controls. Then the freeze: the primary endpoint and its deadline are fixed with their reason, every hash of the [protocol record](#records-this-document-adds) is filled, every step that was not accepted has its cells `blocked` with the reason, and the tree is tagged `ws-protocol-1`.
- **Accept.** `protocol.json` and `cells.jsonl`, archived by hash before a held-out entry is read, with the record of the rehearsal.
- **Left to the twin.** Protocol A with its slots per placement, its randomized order across three placements and its checks of the host chain and of the calibration (DT-41 to DT-45).

<a id="i-16"></a>

### I-16 The campaign, `study_campaign`

- **Tickets and pass.** The Integrate step of [S9.4](DEVELOPMENT_DIGITAL_TWIN.md#s9-4) for the cells of protocol W. A session on each host. No code is written.
- **Run.** On the Spark first, then on the station in each of its two states. Each session starts on a quiet host with its state recorded, keeps every raw record, and records the temperature at its start and at its end. The session holds the lock of rule G5, so a showing of the demonstration is planned between two sessions.
- **Accept.** `campaign.jsonl` and `campaign_summary.json`: every planned cell has its declared repetitions executed or is blocked with its reason, and no run outside the record is cited. A cell that was executed and gave an adverse result is complete.

<a id="i-17"></a>

### I-17 The reduction, the findings, the figures and the claim map, `study_metrics`

- **Tickets and pass.** The reduction of [S9.2](DEVELOPMENT_DIGITAL_TWIN.md#s9-2) for the endpoints of protocol W, the four steps of [S9.5](DEVELOPMENT_DIGITAL_TWIN.md#s9-5), and the claim map of [S9.3](DEVELOPMENT_DIGITAL_TWIN.md#s9-3).
- **Build.** (1) The reduction: every eligible sensing opportunity and every scheduled radio job is joined to its outcome and counted once, with the reduction that S4.2 accepted for the join, into `outcomes.jsonl` and `metrics.json`. (2) The findings: the comparisons of the protocol exactly as it froze them, each with its effect, its interval, its decision and its denominators, null and adverse results beside the others. Anything else that the data suggest is written as exploratory, under that label. (3) The figure plan: at most three figures and two tables for six pages, each with the finding it shows and the claim it supports, approved before anything is drawn. (4) The recipes: each figure and table is one recipe in `figures/` that reads the reduction and nothing else, is deterministic, and writes a vector file, its data and a record `figure/v1`. (5) `make ws-evidence` rebuilds every table and figure from the raw records in a clean checkout, and the claim map is checked against the result.
- **Unit.** Six eligible present windows that are one timely and correct positive, one late positive, one drop, one wrong estimate, one abstention and one missing result give a timely success of 1 of 6. Four eligible absent windows of which one alerts, two are valid negatives and one is missing give 1 of 4 alerts per eligible absent opportunity, 1 of 3 among the observed decisions and a missing coverage of 1 of 4. A job released at 10 ms with an allowance of 2 ms that completes at 12 ms meets an inclusive deadline, and an unfinished job misses. A recipe run twice writes the same data table byte for byte, and a recipe that opens a raw log is refused. A width that is not 3.5 inches or 7.16 inches is refused. A number of the text that differs from the regenerated table by more than its declared rounding fails.
- **Run.** The four steps on the campaign, then the rebuild.
- **Accept.** `findings.json`, the approved `figure_plan.json`, the figures and tables with their recipes and records, `claim_map.json` and the record of the rebuild. Beside them the list of what the paper does not claim: a simulated result is not an over-the-air result; a `functional` row carries no latency; the decisions beside the scheduled gNB are `load_only`; a source of I-09 reports accuracy alone; one chain is native, so no two sensing methods are ranked under shared execution; the levels are declared and not calibrated; a published figure of another system is recorded beside a measured one and is no target; and the hand-off of an E3 interface was not measured here.
- **Left to the twin.** The reduction of protocol A, energy, the release manifest and the independent rerun by a second person (DT-49 to DT-51).

## Handoff status

**Split out of the twin document on 2026-12-09.** Nothing of this document is built. It was written at the tree in which DT-01 and DT-02 are accepted, from the scope that was agreed with the advisor that day. No card was moved, no bullet of a card was changed and no ticket ID was reused: the cards of the tickets named here are in the twin document, each with a bullet dated 2026-12-09 that names its pass here and what it keeps. The first step is I-01.

**Decisions taken while this document was written, to confirm.** (1) The cell `ota_100mhz` of the paper carries the DM-RS layout of the demonstration, two symbols, so that bandwidth is the one factor of the promotion. (2) "Split 8" is read as the monolithic gNB of the split-8 stack. It is fed at the upper-PHY grid, as accepted, and the lower PHY in the loop is the stretch I-14. (3) Beside the scheduled gNB the sensor is a measured load and its decisions are not scored. (4) The levels of the paper are declared from the air interface, and S4.6 is not performed. (5) H2 is included at the cost of training runs, and H3 is not built. (6) The gate of a step runs the unit modules of that step, and the whole twin suite when a stage ends. (7) The figures that the paper sets beside the ring for other interfaces are cited and not measured. (8) The sources beyond PUSCH DM-RS are staged from the pin's own generators and estimators, and the scheduled DU is used for the family F8 alone: a source scheduled by the DU is the twin's.

## Where to start when a gate of this document fails

The tables of [the demonstration](DEVELOPMENT_DEMO.md#where-to-start-when-a-gate-fails) and of [the twin document](DEVELOPMENT_DIGITAL_TWIN.md#where-to-start-when-a-gate-of-this-document-fails) hold for everything they name. These rows are added by the steps above.

| Observation | First discriminating check |
|---|---|
| The decode at `ota_100mhz` falls back to the host path | Read the executed path and its reason in `radio.jsonl`, then the limits of the resident path in the pin's acceleration notes. It is a property of the pin at that width and no fault of the grant. |
| O3 at `ota_100mhz` is absent or refused | The capture expects the shape of the cell: compare the block count and the DM-RS symbols of the grant with what the capture was prepared for. |
| A sharing cell shows no effect | Read its measured overlap first. At zero it is no contention cell, whatever the entry. |
| A sharing entry does not read back | The installed MPS release or the GB10 does not offer it. The cell is blocked with that reason. |
| The baseline skips every interval | It reads uniform slow time: one occasion per TDD period and no gap. Then the SRS configuration against what its reader refuses. |
| The Framework's matched filter differs from O2 | The stimulus or an axis: decode the unity vector first, then check the antenna order, the DM-RS identity, the slot index of the engine and the scale. |
| A slot of the stimulus has no engine | The slot number is a constant of an engine at compile time: lower one for that uplink slot index. |
| A copied artifact scores differently on the station | Compare the input digests. Another GPU gives another estimate within its tolerance. With equal digests compare the engines and their TensorRT. |
| A worker on the station reports the wrong device | The binding is by MIG UUID, never by a device index. Read the inventory of that state. |
| An arm resolves only a coarser false-alarm target | Its validation negatives are fewer than rule 2 needs. It is reported at the target it resolves and is not ranked beside the others. |
| The campaign refuses a held-out entry | The protocol it names is not the frozen one, or an input left its hash. |
