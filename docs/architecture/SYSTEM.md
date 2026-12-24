# System architecture

One fixed UE illuminates an environment with zero or one moving target. A calibrated four-channel receiver at the DU observes the direct UE path, static multipath and the moving return. The initial experiment uses legal PUSCH data and DMRS from a scheduled grant. It measures how receiver processing and competing CUDA work affect an ISAC decision that has a deadline. No UE or core is attached in the simulated experiments: a Sionna RT radar CFR applied at the receiver stands in for the UE's transmission through the scene. The workshop study registers seven further reference signals beside PUSCH DMRS and runs a second receiver on the same grids. A software UE on the same path is planned. [Ablation axes](ABLATIONS.md)

**Beside the paper.** The stages O0 to O3 of this page are those of its Section III-A, and the registries of [sources, UE realization and hosts](#sources-ue-realization-and-hosts) say what the study built of each. The parts of a decision latency, its Eq. 4, are defined in [the scorecard](../interfaces/DEMO_SCORECARD.md#the-parts-of-a-latency) and in [the timing boundaries](RUNTIME.md#timing-boundaries). [From the paper to the code](../../README.md#from-the-paper-to-the-code)

## Follow one observation

| Step | Producer → consumer | Ownership, representation and clock |
|---|---|---|
| 1. Generate an episode | Offline Sionna RT → offline store | Evaluate complex CFR at the occupied baseband frequencies and actual symbol times. Store axes, dtype, calibration, units, reference, solver settings and hashes. Keep scene truth with the evaluator. |
| 2. Replay | Grant/stimulus + episode → project adapter | Use the existing legal transmit grid and matching DMRS. Form each RX grid as the sum of per-port channel times signal plus receiver-specific noise. H already includes Doppler phase. Put Y in an available OCUDU grid and signal its readiness. |
| 3. Execute | OCUDU grid → pinned PUSCH processor | Preserve the real scheduler or harness grant, allocator, grid ownership, CPU/CUDA selectors and decoder. Record true CRC and compare recovered bytes against the transmitted block. |
| 4. Observe | Owned ingress or estimator output → bounded queue | Release only a completed snapshot. Attach the actual pilot positions, sequence ID, array order, clock domain and first/last sample times. A full ring drops observer work. Move raw Y or CE only on the declared observation route. The receiver process alone writes the ring, and the sensor maps it read-only. |
| 5. Sense | Second CUDA process → publication | In M1 attach DSP and sensor as different MPS clients. Build one causal radar cube from the pilot history and publish a presence score, a location map where the model has one, and support metadata. Join each publication to its origin before assessing deadlines. The sensor is the native core in every timed run, the demonstration included. Its Python reference defines each stage and runs beside it for comparison. |
| 6. Evaluate | Publications and receiver events → offline evaluation | Join truth on opaque IDs. Keep first contributing sample, output publication and receiver-result availability distinct. Compare target-present and target-absent episodes plus matched DSP-only runs. |

### Data the model can see

| Stage | Material | Legitimate use |
|---|---|---|
| O0 | Simulator paths/CFR, target pose, scattering component | Generate input and score output offline. An oracle gives an upper reference. |
| O1 | Noisy received grid Y from the receiver ingress. The pinned receiver stores it as complex bf16, eight significant bits per component (S2.1). | Estimator checks, raw-grid comparisons and loss/copy accounting |
| O2 | LS channel estimate on the actual DMRS/pilot REs plus validity mask | Observer-side reference and fallback sensing input. Record whether estimated by a reference observer or a receiver estimator. |
| O3 | Executed receiver's processed estimate with producer-completion evidence | The demonstration's cuSense-like input (S5.2 is built in the demonstration) and the publication comparison of filtering, interpolation and regularization. Decode outcomes are separate events. |

O2 can be produced by extracting pilots from the owned input grid and using the pinned/reference estimator for the supported port configuration. It is a receiver-input-derived estimate. O3 must come from the actual producing implementation. In the inspected WG1 CUDA path, the host-facing estimator stub can return zeros. The executed estimate stays on the device in `d_estimates_fp16` after pilot LS, frequency interpolation and smoothing, and S5.2 exports it from there. A successful CRC alone cannot validate an estimate export. See the [source audit](../integration/OCUDU.md).

## Two clocks and two geometries

The radio clock labels slots and symbol times. A monotonic host clock measures wall-clock arrival, queueing and publication. Each log records both where applicable. For two hosts, include a calibrated map and uncertainty. GPU events give local durations. Define sensing latency from the first contributing sample, including acquisition. A fixed 0.5 ms slot interval does not itself specify the receiver processing deadline. On the paced path of one host the map between the two clocks is one rule (decided 2026-11-29, S4.2): the release of a slot on the host clock is the instant that slot has ended on the radio clock, because the receiver is handed the grid of a whole slot. The first contributing sample of a window therefore lies before its first release, 425.8 us in the profile of the demonstration, and a latency from that sample holds the acquisition before any host mark. A run names its map, `release_is_slot_end`, and the reduction refuses a map under which a decision would precede a sample it used. [The two clocks](../interfaces/DEMO_SCORECARD.md#the-two-clocks)

Use a monostatic single-reflector scene to validate the solver against an analytic answer. The study geometry is bistatic. Target path length is Tx-to-target plus target-to-Rx distance. For a delay relative to the direct path, subtract direct Tx-to-Rx distance before dividing by light speed. For fixed endpoints the target-return Doppler is minus the derivative of the bistatic path length divided by wavelength. Distinguish target echo and background. Physically remove the target and recompute the background for target-absent trials because the target can cast a shadow.

## Sources, UE realization and hosts

The path above does not depend on which reference signal is observed, how the UE is realized or which stack runs the receiver. Three registries carry those choices.

| Choice | Demonstration | Workshop study | Planned |
|---|---|---|---|
| Sensing source | PUSCH DMRS | SRS (I-07), and SSB, PDSCH, PDCCH and PUCCH DMRS, CSI-RS and PRS (I-09) | Further entries register beside these |
| UE realization | None attached. A Sionna RT radar CFR applied to a legal grant at the receiver replaces the 5GC, the UE and the PRACH connection. | The same | An OAI software UE with an OAI 5GC on the split-8 ZeroMQ boundary (S6.10), then Pixel 7 UEs over the air (S11) |
| Host | DeepSig-OCUDU staged harness | The staged harness, the scheduled gNB of the pinned DU as its monolithic profile at both cells (S5.1, I-11), and Aerial Framework as a second receiver on the same grids (I-10) | The DU as split 8 and split 7.2x (S5.4), Aerial-OCUDU over the air (S11) |

The sensing core sees only the observation record. Each host has one adapter that produces that record. Simulators are used offline to generate episodes and never run in a slot loop. [Port contract](ABLATIONS.md) · [Aerial ports](../integration/AERIAL.md) · [code levels](RUNTIME.md) · [observation contract](../interfaces/OBSERVATION.md)

## Code levels

The receiver is changed by one read-only patch, which exports its estimate. Project C++ adapts each host. Sensing runs in a native core of CUDA kernels and TensorRT engines whenever it is timed, and its Python reference defines and checks every stage. The core takes an observation view and has no host, so the same source runs beside DeepSig-OCUDU, as an Aerial Framework module and as an Aerial dApp. [Code levels and the native core](RUNTIME.md)

## KPI plane

A separate CPU-only aggregator reads the run's records and writes a derived KPI stream for a browser page. It holds no CUDA context, runs outside the PHY CPU set and cannot block a producer. The page is a view. The raw records remain the evidence. [KPI contract](../interfaces/KPI.md)

## Integration boundary

Keep channel generation offline for initial timed runs. The native replay code owns the pacing and grid handoff. For the first demonstration use a precomputed trace, one receiver, and one GPU agent on the Spark. Functional splits beyond the staged harness are launch profiles of the same adapter. Packetized RU, UE registration, core user traffic, and any closed-loop changes require separate endpoints and verification. Deployment-specific transfer paths are defined in [DEPLOYMENTS.md](DEPLOYMENTS.md). The source and native interfaces are linked in [UPSTREAM.md](../integration/UPSTREAM.md) and [OCUDU.md](../integration/OCUDU.md).
