# Aerial Framework and the Aerial-OCUDU swap

Every simulated result is developed on DeepSig-OCUDU on a DGX Spark. Two Aerial hosts follow. Aerial Framework simulates the same sensing core inside a real-time PUSCH pipeline. For over-the-air work, DeepSig-OCUDU is swapped for Aerial-OCUDU and the contribution code is carried across. This page states what moves, what each host supplies and what has to be verified on the lab systems. Tickets: [S10](../dev/DEVELOPMENT_DIGITAL_TWIN.md#stage-t5) in the twin document, where the Framework belongs to paper 1 and is carried across the three placements, and [S11](../dev/DEVELOPMENT_AERIAL_TESTBED_OVER_THE_AIR.md) in the over-the-air document.

## Three computers

| Step | Earlier ladder | Ladder used here | What it adds |
|---|---|---|---|
| Design and train | Sionna link-level models | DeepSig-OCUDU with Sionna RT channels, on one DGX Spark | The full PHY executes. No PHY abstraction. |
| Simulate | Aerial Omniverse Digital Twin | Aerial Framework, PUSCH over emulated 7.2x fronthaul | Real-time pipeline and fronthaul timing without the Omniverse front end |
| Deploy | Aerial Testbed | Aerial-OCUDU with a WNC O-RU, over the air | The same OCUDU L2 as development, on Aerial's L1 |

The ladder used here needs DGX systems. The earlier ladder stays valid on COTS hardware. The three-computer cycle is described by [Cohen-Arazi et al.](https://arxiv.org/abs/2510.01533v1)

## What moves and what does not

| Moves unchanged | Is rebuilt or refitted per host |
|---|---|
| The native sensing core in `native/sense_core/` and its Python reference in `src/ocudu_cuda_isac/sensing/` | The adapter that builds the observation view |
| The observation and decision record schemas | The background template, which belongs to one environment |
| The evaluation endpoints, denominators and pair checkers | Normalization statistics and model weights, when the receiver or scene changes |
| The KPI stream and page | TensorRT engines, which belong to one GPU and TensorRT version |
| The calibration procedure (S4.6) | The calibrated allowance and deadlines, which belong to one placement and host state |
| The unit vectors and the parity tests | The core's binary, which is built for the host's GPU architecture |

Weights trained on simulated scenes are not expected to work in a lab room. The change in performance when the receiver or the scene changes is a result this project measures (S10.3, S11.4), and nothing assumes it away. Published figures from other systems are recorded beside the measured ones and are not targets. The aim on each host is comparable performance.

## Aerial Framework (S10)

The Framework compiles Python, JAX or PyTorch algorithms and C++/CUDA kernels into pipelines of TensorRT engines, and its runtime executes them with real-time scheduling and inline GPU networking. It ships an example PUSCH pipeline and tutorials for the reference PUSCH receiver, MLIR-TensorRT lowering, an AI channel filter, the full PUSCH pipeline, fronthaul testing with an RU emulator, and PHY integration with MAC and RU emulators. [Framework documentation](https://docs.nvidia.com/aerial/framework/latest/index.html)

| Fact | Consequence for S10 |
|---|---|
| Development needs a recent GPU. Runtime testing needs a GPU, a NIC and a real-time kernel with MAC and RU emulation. | S10.1 and a functional S10.2 run fit one machine. Timing-valid runs do not. |
| Extending the Framework toward the full cuPHY stack met source dependencies on the RU emulator's signaling endpoint or a real O-RU, and a jitter-free standalone run needs two nodes joined by CX7 NICs. | S10.2 states its emulator placement and marks single-node runs as functional only. |
| In a native 7.2x deployment the lower PHY belongs to the O-RU, so a channel cannot be applied to the downlink inside the DU. | S10 runs the uplink only. Downlink channels stay on DeepSig-OCUDU split 8 (S5.4, S6.9). |
| The Framework has its own container and toolchain. | Keep it apart from the `isac` environment. Exchange artifacts and records, not Python environments. |

The adapter in `adapters/aerial_framework/` maps the PUSCH inner receiver's channel estimate to an observation view on the device and runs the native core as one pipeline module. In a second layout, `export`, the pipeline publishes that estimate as an observation record and `sense_host` consumes it as on every other host, and S10.4 runs both layouts on one Spark, on the GB300 and on two Sparks. S10.1 also lowers the pipeline through MLIR-TensorRT into one engine, the `fused_trt` runtime entry, and compares it with the kernels. The Framework's channel-filter design path is the seam for injecting a learned estimate (S6.11).

### Resolved for the workshop paper

Read in the pinned Framework on 2026-12-09 (v0.1.0, `ec862e6dc4a8`), for the step I-10 of [the workshop document](../dev/DEVELOPMENT_INFOCOM_WS.md#i-10). Nothing of it was executed here.

| Fact, with its file under `ext/aerial-framework` | Consequence |
|---|---|
| `ran/py/src/ran/phy/jax/pusch/pusch_inner_receiver.py`: the inner receiver takes the received grid as `(n_rxant, n_sym, n_sc, 2)` and returns the soft bits, the post-equalization noise variance and the SINR. It returns no channel estimate. | The paragraph above, that the adapter maps the inner receiver's estimate, holds for a wrapper and not for an output: a module that needs the estimate calls the Framework's own functions and is lowered with them. |
| `ran/py/src/ran/phy/jax/pusch/channel_estimation.py`: `channel_estimator` extracts a type-1 DM-RS, applies a matched filter on the comb for each DM-RS symbol, filters that estimate, averages it over the DM-RS symbols and interpolates the average to every subcarrier. It returns the interpolated estimate, one per slot, and the filtered estimate for each DM-RS symbol on the comb. | The matched filter is the counterpart of O2. The filtered estimate per symbol is the Framework's executed estimate. O3 of DeepSig-OCUDU is interpolated in frequency for each DM-RS symbol, so the two executed estimates are compared on the comb, their common support. |
| The same file: the channel filter is chosen by name, `free_energy_filter`, `weighted_threshold_filter`, `identity_filter` or `ai_tukey_filter`, and the last needs a trained configuration. | The filter is a factor of the receiver comparison, and the first three cost no build. |
| The DM-RS is generated for a grid of 3,276 subcarriers, and the tutorials lower the receiver at 273 blocks, 30 kHz and four receive antennas (`docs/tutorials/src/`). | The comparison runs at `ota_100mhz`, the numerology the Framework is built on. |
| The slot number, the DM-RS identity, the first block and the block count of the allocation, the DM-RS symbols and the modulation are static arguments, fixed when the function is compiled. | One engine for each uplink slot index of a schedule and for each allocation. |
| `ran/runtime/pusch/engine/`: the shipped engines and plugins are built for `aarch64.sm90` and for `x86_64` at `sm80` and `sm90`, with the parameters of the Framework's own test vector. | Engines are lowered on the host that runs them. Whether the Framework's container builds them on the GB10 is shown by I-10 and is not assumed. The receiver comparison does not depend on which GPU of the lab computes the Framework's estimate. |
| `ran/py/src/ran/phy/numpy/pusch/pusch_rx.py`: a reference receiver in NumPy, from the grid to the CRC. | The decode that proves an exported vector, and the reference arm of an engine. |

<a id="read-in-the-pinned-tree"></a>

Read again in the pinned tree on 2026-12-10, for the build of I-10 and for the timed rows of [I-13](../dev/DEVELOPMENT_INFOCOM_WS.md#i-13). The tree that was read hashes to the snapshot manifest of the pin in `ext/lock.json`. Nothing of it was built or executed here, and its large-file objects, the engines, the plugins and the test vectors, were not read.

| Fact, with its file under `ext/aerial-framework` | Consequence |
|---|---|
| `ran/runtime/pusch/lib/include/pusch/pusch_pipeline.hpp`, `ran/runtime/pusch/tests/pusch_pipeline_bench.cpp`: the runtime holds a PUSCH pipeline of four modules, the engine of the inner receiver, the LDPC derate matcher, the LDPC decoder and the CRC, with one input, the grid, and four outputs: the CRC, the payload, the post-equalization noise variance and the SINR. Its own benchmark configures it once, warms it up with ten calls, and times `execute` with the synchronization of the stream, in the modes `Stream` and `Graph`. | The timed receiver of I-13 is this pipeline, from the grid on the device to the CRC and the payload, at the boundary of that benchmark, and not a bare engine. `ran/runtime/message_adapter/config/config.yaml` sets `Stream` as the mode of the runtime's message adapter, and the cells run it. |
| `ran/runtime/ldpc/lib/src/`: the derate matcher, the decoder and the CRC wrap components of cuPHY. `cmake/Acar.cmake`, `cmake/Dependencies.cmake`: the configure fetches its dependencies into a cache under the home directory, among them the source of cuPHY at tag 25.3.0. On an Arm host it takes cuPHY's toolchain file `grace-cross` unless `CMAKE_TOOLCHAIN_FILE` is set. | The Framework builds a cuPHY of its own, and not the tag 26.2.0 pinned here for reference: the run record names what was fetched, and a host without that access is given the cache. In the tag pinned here that file tunes for the CPU of Grace. Whether the LDPC library then runs on the CPU of the Spark is shown by the first decode through the C++ pipeline there, and another toolchain file is given at configure where it does not. |
| `ran/runtime/common/ran_common.hpp`: the runtime is dimensioned by constants, for one cell, one user, one transport block, one layer, four antennas, 273 blocks and one DM-RS symbol. `ran/runtime/pusch/lib/src/inner_rx_module.cpp` declares the soft bits from them, for 13 data symbols. | `configs/grants/ota_273prb_4rx.json` fits in all but one: it has two DM-RS symbols and 12 data symbols. The JAX receiver takes the DM-RS symbols as an argument, so the untimed replay of I-10 is not concerned. That the C++ module carries an engine of that grant is shown by a decode and is not assumed. |
| `ran/runtime/pusch/lib/src/pusch_trt_utils.cpp`, `inner_rx_module.cpp`, `ran/runtime/pusch/tests/pusch_pipeline_runner.cpp`: the module reads the full path of one engine file from `RAN_TRT_ENGINE_PATH` when it is constructed, and the pipeline hands the inner receiver no parameter at run time. `docs/tutorials/src/pusch_channel_estimation_lowering_tutorial.py`: the runtime integrates a single TensorRT engine. | One pipeline object for each engine, so one for each uplink slot index, and a receiver that is to run in the C++ pipeline lowers into one engine. The tap of I-10 runs through the Python executor and is not bound by that. |
| `ran/py/tests/phy/jax/pusch/test_pusch_inner_receiver.py`, `ran/py/src/ran/mlir_trt_wrapper/compile.py`: the receiver is lowered by `jax.jit` with its static arguments, `jax.export` and `compile`, with the plugins `dmrs_3276`, `fft_2048`, `ifft_2048` and `cholesky_inv_4x4`. The fixture, the tutorials and the default of `compile` build at TensorRT builder level 0, which the comments of the pin call debug, beside 5 for release. The fixture then decodes the soft bits of the engine with the NumPy outer receiver, and it compares the soft bits themselves within a relative tolerance of 3 and an absolute one of 200. | The route of I-10 is this one, with plugins that are sized for 3,276 subcarriers and for a matrix of four by four. A timed engine is lowered at level 5 by a call of ours and names its level, and the engine that the build leaves is a proof of the build. The proof of an engine is its decode, and the tolerance of I-10 is declared on the estimates and on the post-equalization figures. |
| The same tests: the fixtures lower the inner receiver with `free_energy_filter` and `weighted_threshold_filter`, and the estimator alone also with `identity_filter` (`test_channel_estimation.py`). `ran/runtime/pusch/tests/CMakeLists.txt`: the engine that the C++ tests load is `pusch_inner_receiver_free_energy_filter`. | The default of the pin is `free_energy_filter`, and it is the filter of the timed rows. The inner receiver with `identity_filter` is lowered by no fixture of the pin: I-10 shows it, or records it as not lowered. |
| `inner_rx_module.cpp`, `ran/runtime/pusch/tests/pusch_test_utils.cpp`: the engine reads the grid in half precision, the real and the imaginary part interleaved, as `(n_rxant, 14, 12 n_prb, 2)`, and returns the soft bits in half precision. | The stimulus stores that cast, and the control against O2 of DeepSig-OCUDU holds within the half precision of the grid. |
| `ran/runtime/aerial_tv/lib/src/cuphy_pusch_tv.cpp`, `aerial_tv_utils.cpp`: the helper of the benchmark reads a test vector of cuPHY, with the compound records `gnb_pars`, `ueGrp_pars` and `tb_pars`, the grid `X_tf_fp16`, the reference soft bits and `tb_payload`. `aerial_tv_utils.hpp` names two, and the benchmark runs `TVnr_7204_PUSCH_gNB_CUPHY_s0p0.h5`. | The first workload of the timed runner is that vector, read by that helper. For a grant of the study the runner forms the parameters of the outer receiver itself, from the grant, and writes no vector of cuPHY. |
| `container/Dockerfile`, `scripts/setup_python_env.py`, `cmake/Python.cmake`, `cmake/Cuda.cmake`, `cmake/RanTrtPlugin.cmake`: the container is CUDA 12.9.1 on Ubuntu 24.04, for Arm and for x86-64, and the lowering is MLIR-TensorRT 0.4.2.dev20251112, as built for CUDA 12 and TensorRT 10.12. `ENABLE_MLIR_TRT` is on by default, and the build then lowers its engines on the host. The GPU is named from the compute capability that `nvidia-smi` reports, and with lowering off a GPU other than `sm80` and `sm90` stops the configure. | Lowering stays on. `docs/installation/index.rst` asks for a compute capability of 8.0 or more and names no platform, so that this toolchain builds and lowers for the GB10 and for the GPU of the station is shown by the first build on each. |
| `CMakeLists.txt` and the files under `cmake/` name `CMAKE_SOURCE_DIR`, and the top-level project packages none of its libraries. `ran/runtime/pusch/tests/CMakeLists.txt` builds the helper of the benchmark as the static library `pusch_test_utils`. The presets build under `out/` of the tree, the build runs `uv sync` in `ran/py` beside a tracked lock file and copies `.env.python` there, and `scripts/build_trt_engines.py` copies engines into `ran/runtime/pusch/engine/`. `.gitattributes`: the engines, the plugins and the test vectors are large-file objects. | The Framework is built in a copy of the pinned tree beside the checkout, with its large-file objects fetched, and the C++ code of I-10 is one directory that a recorded patch adds to the copy. Nothing is built in `ext/aerial-framework`, and that script is not run. |
| `container/compose.yaml`: the container uses the network of the host, and shares neither its IPC namespace nor a pipe directory of MPS. | The launcher of I-13 starts it with both for a cell under MPS, and the list of the daemon's clients is the proof. |

**Stated and decided on 2026-12-10.** The Framework is supported on the DGX Spark and on the GB300, and the workshop paper runs its receiver on both, each in a container of its own, from one stimulus. Engines are lowered on the host that runs them, and the first decode of I-10 on each platform records those it built. On the station the Framework is also the DSP workload of the sharing cells of [I-13](../dev/DEVELOPMENT_INFOCOM_WS.md#i-13), with MIG off and on: a runner calls its PUSCH pipeline at the slot cadence, under the label `call_timed`. That is a measurement of the compute of its receiver as a job on a shared GPU, from the grid to the decoded block. The first table of this section still holds for the Framework's runtime: a run without a fronthaul is `functional`, and its slot timing stays with S10.4.

## Aerial-OCUDU over the air (S11)

The Aerial-OCUDU FAPI integration was published recently in an OCUDU branch other than the WG1 branch pinned here. Going over the air swaps DeepSig-OCUDU for that branch. S11.1 adds it as a fourth dependency with its repository, branch and commit, and proves the host with no project code attached before anything is ported. This pairing is the aim of the over-the-air work (decided 2026-12-07). It is released and not yet documented, so its bring-up is recorded on this page as it is made: first against emulated UEs (S11.8), then on the radio (S11.1). The pairing that NVIDIA documents, with OAI's L2, is a labeled fallback.

| Contribution code | On Aerial-OCUDU |
|---|---|
| Native sensing core and its Python reference, record schemas, scorecard, KPI stream, page, calibration | Moves unchanged. The core and its engines are rebuilt on the host. |
| Scheduler binding of grants to observations (S5.1) | Moves with OCUDU's L2 |
| Native PHY observer for O1, O2 and O3 (S3.1, S5.2) | Does not move. Aerial's L1 replaces OCUDU's PHY. |
| Observation of the receiver's estimate | Supplied by Aerial's L1 through the dApp data path (S11.2) |

Aerial CUDA-Accelerated RAN exposes PHY data to co-located dApps. An E3 Agent in DU-low notifies subscribed dApps once per uplink slot and passes references into CPU shared memory, where selected data has been copied from the GPU into ping-pong buffers. On GPUs that support MIG the dApp and the RAN run in separate instances. [dApp framework](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/dapp_framework/index.html)

| E3 data stream | Observation-record field |
|---|---|
| PUSCH DMRS channel estimates (shared memory) | The complex cube, after frequency interpolation and before time interpolation. This is the stage cuSense consumes and the same stage as O3 on DeepSig-OCUDU. |
| SRS I/Q and estimates | The `srs` source |
| Fronthaul I/Q | O1 |
| SFN, slot, agent-side and TAI timestamps | Absolute opportunity and clock domain. TAI differs from UTC by the leap-second offset. |
| RB start, RB size, symbols, layers | Allocation and mask. Place each slot at its PRB offset. |
| TB CRC, code-block errors, HARQ process | The radio outcome joined to the observation |
| RX antennas, cell ID | Antenna map and cell |

The adapter in `adapters/aerial_ocudu/` is a dApp whose logic is the native core of S3.6, attached behind the `e3::InferenceEngine` interface of the pinned sample applications. It turns the shared-memory row that an indication references into an observation view. Its replay mode reads recorded data with original timestamps, and the public PUSCH H-estimate release is its first fixture.

| To establish on the lab system | Note |
|---|---|
| The exact Aerial-OCUDU repository, branch and commit | Pin it in `ext/lock.json` when the port starts. One public guide describes this pairing as Aerial's L1 exposing FAPI over shared memory, a bridge that translates it to OCUDU's FAPI, and OCUDU's DU-high on the same host, on a GB10 system with a CX7 and an O-RU under PTP timing. Confirm whether that is the branch intended. [Guide](https://tossi.org/docs/ran-integration/fapi-split/aerial-xfapi-ocudu/) |
| The E3 Agent's streams when the L2 is OCUDU | The inspected ACAR manual documents OAI as its example L2. The L1 streams should not depend on the L2. Verify. |
| The L2 settings that sensing needs, in OCUDU's terms | NVIDIA documents them for OAI alone: a TDD pattern with its uplink slots, periodic SRS for every UE once per TDD period, a PUSCH in every slot that carries SRS, because Aerial's L1 drops the SRS PDU of a slot without one, and a UE processing time that lets every uplink slot be scheduled. Find the keys of OCUDU's FAPI branch and record them here (S11.8). [Guide for OAI](../../ext/aerial-isac-sdk/docs/running-ota-with-oai.md) |
| WNC O-RU on CX7 fronthaul with the Fibrolan Falcon-RX as grandmaster (G.8275.1 with SyncE) | The phase starts when both are received. Record PTP state in every run. |
| Pixel 7 UEs and the core | An end-to-end claim needs a registered UE with verified traffic. OAI 5GC is the default, carried over from the software-UE phase. |
| cuSense on the same system | A published design. The pinned sample applications hold no cuSense dApp, checkpoint or native engine. Reproduce it from the paper until one is published and pinned, and label the arm (S11.4). |

## Pinned reference sources

The NVIDIA repositories below are pinned in `ext/lock.json` as reference sources and fetched as submodules. They are read. Nothing builds or installs them in the `isac` environment, and no gate of the DeepSig-OCUDU ladder depends on them. One of them is also to be executed (decided 2026-12-07): S6.15 runs the Aerial ISAC SDK unmodified, from its pin and in an environment of its own, as the baseline of the SRS cells. No file of it is copied or edited, and it is still never installed in `isac`. [Fetch and verify](../../ext/README.md#reference-sources)

| In `ext/aerial-cuda-accelerated-ran` (tag 26.2.0) | Content | Used by |
|---|---|---|
| `cuPHY-CP/data_lake/e3_agent.hpp` | `e3::StreamType`, the append-only wire IDs of every stream (`H_ESTIMATES` is telemetry ID 3), and `SharedMemoryHeader`, version 0x010100 | The S11.2 adapter |
| `cuPHY/src/cuphy_channels/pusch_rx.cpp`, `cuPHY-CP/cuphydriver/src/uplink/phypusch_aggr.cpp`, `cuPHY-CP/data_lake/data_lake.cpp` | The export path of the estimate: an asynchronous device-to-host copy, a pointer handoff after the slot, a worker's copy into ping-pong shared memory | The counterpart of S5.2 and S3.2, and the comparison for the memory paths of S5.5 |
| `cuPHY-CP/e3agent-standalone/` | The production E3 Agent compiled without an L1, fed by a synthetic generator or by a replayed trace (`docs/trace_format.md`) | The S11.2 rehearsal on the Spark |
| `pyaerial/` | pybind11 bindings over cuPHY, a Python package above them and `model_to_engine` with ONNX and TensorRT exporters | The layering that S3.6 follows for its binding and its export route |
| `testBenches/gpu3GPPChan/` | A TR 38.901 section 7.9 sensing channel with target and background components. Its notes list only monostatic scenarios as calibrated. | Not used. A possible later channel source beside Sionna RT. |

| In `ext/aerial-sample-apps` (v1.2.0) | Content | Used by |
|---|---|---|
| `dapps/common/e3_manager/` | The E3 Manager and `inference_engine.h`, the interface an inference backend implements | The seam where S11.2 attaches the native core |
| `dapps/docs/data_representation.md` | Element order and type of every shared-memory stream | The `aerial_hest_c64` and `aerial_iq_fp16` layouts of the [observation contract](../interfaces/OBSERVATION.md#payload-layouts) |
| `dapps/applications/` | Three PRB-power dApps: embedded Python, Triton C API and Triton gRPC | The dApp structure and its license notice. No cuSense dApp, checkpoint or native engine is in this release. |
| `dapps/applications/*/deps/` | The versions the dApps install, among them TensorRT 10.14.1.48.post1 for CUDA 13 and pybind11 2.13 or later | The starting point for the pins of S3.6. The Spark accepted S3.6 with TensorRT 11.5.0.63 from its system packages, and the pin follows that run |

| In `ext/aerial-isac-sdk` (v1.1.0) | Content | Used by |
|---|---|---|
| `src/aerial_isac/pipeline/e3_trace.py`, `gen_srs_trace.py`, `docs/generating-traces.md` | A writer of E3 replay traces and a generator that modulates a closed-form or Sionna RT channel onto the SRS comb. Trace version 0x010200, shared-memory layout 0x010100. SRS I/Q only, one cell and one UE | The counterpart of `scripts/export_e3_trace.py` in the S11.2 rehearsal, which writes the PUSCH metric and channel-estimate streams instead. S6.15 calls this writer, unmodified, to hand the SRS occasions of a run to the baseline |
| `docs/replaying-traces-with-e3agent-standalone.md`, `docs/running-ota-with-oai.md` | The procedure that replays a trace through the standalone E3 Agent into a dApp, and the same dApp over the air | The S11.2 rehearsal and its live run |
| `dapps/isac-dapp-001/`, `dapps/isac-dapp-002/` | Two C++ dApps on uplink SRS I/Q with an in-process Triton C API engine and a web visualizer: range-Doppler and power delay profile for one UE, and detections fused into multistatic tracks for every UE of the cell | The structure of a sensing dApp beside the three PRB-power dApps. No cuSense dApp or localization checkpoint is in this release, so arm A of S11.4 stays a reproduction from the paper. Both dApps, unmodified, are arm E of S11.4 beside the live L1, and are rehearsed behind the standalone agent in S11.2 |
| `src/aerial_isac/sensing/` | The sensing algorithms on plain arrays, in NumPy with a PyTorch mirror in `torch_ops.py`: the SRS pilot, timing and phase corrections, clutter suppression, range-Doppler, peak search, multilateration and tracking | The baseline of the SRS cells, run unmodified (S6.15). Also a second numerical reference beside Sionna's ISAC utilities for the transforms, the clutter step and the CFAR scale of S6.2 and S6.12, and a second reader of the SRS pilot that S6.9 generates |
| `src/aerial_isac/pipeline/` (`run_measured_detection.py`, `realtime_detection.py`, `measured_cpi.py`, `detection.py`) | The detection stage on a capture: one interval of a UE's SRS to observations of path length and range rate, offline and slot by slot with the time of each interval. Its reader takes a full-band SRS without hopping on a grid of 3,276 subcarriers | The commands that S6.15 runs, with the flags and the detection files that the SDK ships. Run by I-08, accepted on 2026-12-11: `detect-measured` and `detect-realtime` on traces of the SRS occasions of the study, on the GB10. Its measured path applies two corrections by default, which a results document names under `links[].source.corrections`: the timing correction per record and a phase compensation from slot to slot, `band_xcorr_common`. [The accepted run](../interfaces/SRS_BASELINE.md#accepted-run) |
| `examples/` | Notebooks and Sionna RT scenarios on Sionna and Sionna RT 2.2.0, the releases pinned here, among them angle of arrival by beamforming and MUSIC on one bistatic link | Conventions to compare with S6.3. The notebooks are not run in `isac` |
| `src/aerial_isac/pipeline/neural_mti/` | NeuralMTI, a learned clutter suppressor in early access, with its training tools. The v0.1.0 checkpoint is downloaded from Hugging Face on first use | Not used |

The SDK was released after the two trees above were pinned. Its release notes name Aerial CUDA-Accelerated RAN 26-2.1 and Sample Apps 1.2.1 as the versions it was validated with, and the pins here are 26.2.0 and v1.2.0. The standalone agent of the pinned 26.2.0 tree declares trace version 0x010100 in `cuPHY-CP/e3agent-standalone/include/replay_format.hpp`, and the SDK writes 0x010200. A trace of the SDK or of its dataset therefore needs the agent of 26-2.1 or later, and whether the pinned agent reads it is not verified. S11.2 writes its own trace in the format of the pinned tree, so the rehearsal does not depend on this. Moving the Aerial pin is a separate change. The pipeline that S6.15 runs reads the SDK's own traces and does not depend on it. The SDK's dApps behind the standalone agent do (S11.2), and so does a capture that a later release exports.

The Aerial tree tracks about 400 MB of test vectors and engines with Git LFS. `make hydrate` leaves them as pointer files. The standalone agent is built in its own container from the pinned tree, never in `isac`. The sample applications' changelog notes that the 26.2 standalone agent exits in synthetic mode when its example configuration names a replay file that does not exist.

## The port is rehearsed on the Spark

The dApp path does not wait for the O-RU. S11.2 exports the observation records of a DeepSig-OCUDU run as a trace for the standalone E3 Agent, replays it, and runs the dApp adapter with the native core against it on the Spark. Its decisions must equal those of the sensor that read the same records from the observation ring. That rehearsal is built in M1. It proves the adapter, the layout conversion and the core's independence from its host. It says nothing about over-the-air propagation, the live L1's timing or a registered UE, which stay with S11. [Code levels](../architecture/RUNTIME.md#one-core-on-every-host)

## The software-UE phase stays on DeepSig-OCUDU

Before any radio is attached, and by default as the first step of paper 2, since it is optional for paper 1, S6.10 connects an OAI software UE with an OAI 5GC to DeepSig-OCUDU at the split-8 ZeroMQ boundary, with the Sionna RT channel applied between them. That checks the replayed-UE shortcut against a UE that performs PRACH, registration and scheduled transmission, on the development host and in lockstep time. OAI's ZeroMQ radio and the pin's ZeroMQ radio both exchange IQ over request/reply sockets. Their pairing is verified in S6.10, with srsUE as the fallback. [OAI ZeroMQ radio notes](https://git.yigid.dev/yigid/openairinterface5g/src/branch/develop/radio/zmq/README.md)

## Evidence each rung can give

| Rung | Can show | Cannot show |
|---|---|---|
| DeepSig-OCUDU with Sionna RT | Receiver-stage effects, all ablations, GPU contention, payload correctness against known bytes, a software UE in lockstep time, the native core's latency beside the CUDA PHY, the dApp adapter against the standalone E3 Agent | Over-the-air propagation, hardware impairments |
| Aerial Framework | The lowered pipeline in a real-time PUSCH receiver with fronthaul timing | Downlink channels, user traffic |
| Aerial-OCUDU over the air | Over-the-air sensing with commercial UEs, comparison with cuSense, user traffic | Paired noise-identical ablations: no two captures repeat a channel |

Keep each result with the rung that produced it. A simulated result is not restated as an over-the-air result, and an over-the-air capture is not used to claim a paired receiver-stage effect.
