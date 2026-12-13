# The Framework's receiver on the same grids (I-10)

Implementation index I-10 of [the plan of the workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-10), selector `framework_pusch`: of [S10.2](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s10-2) the stimulus and the mapping of the estimate to the observation record, with the pipeline fed at its input, and [S10.3](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s10-3) on those records. **Accepted on 2026-12-12 on the Spark, as a build acceptance with the label `functional`:** [the accepted run](#accepted-run), [what the paper can state](#what-the-paper-can-state), [what is open](#open-after-the-acceptance) and [the readings of the card to confirm](#readings-of-the-card-to-confirm).

Its claim is narrow. An observation and a finding are tested on a second receiver from one stimulus: the receiver of the pinned Aerial Framework (v0.1.0, `ec862e6dc4a8`) is handed the grids that DeepSig-OCUDU was handed, and its estimates are compared with those of DeepSig-OCUDU on the pilot support that both hold. Nothing of a real-time pipeline is proven, the replay is untimed, and a run supports no latency statement. The rows of the timed runner, for the cells of I-13, carry `call_timed` beside `tv_direct` and are a part of their own.

## The parts

| Part | Where | Runs in |
|---|---|---|
| Stimulus `aerial-stimulus/v1` | `src/ocudu_cuda_isac/episodes/aerial_stimulus.py`, `scripts/export_aerial_stimulus.py` | `isac`, on the host that holds the set |
| Tap, lowering and replay | `adapters/aerial_framework/tap.py`, `replay.py` | The Framework's container, under the Python of the environment that its build made |
| Timed runner | `adapters/aerial_framework/runner/` | The Framework's container, built in the copy of the pinned tree |
| Importer | `src/ocudu_cuda_isac/episodes/framework_pusch.py` | `isac` |
| Pairing, parity, fidelity, frozen chain | `src/ocudu_cuda_isac/evaluation/receivers.py` | `isac` |
| Records and their checkers | `src/ocudu_cuda_isac/evaluation/framework_pusch.py` | Any host: the standard library alone |
| Tool | `scripts/framework_replay.py` | `isac`: it starts the container |
| Gate | `tests/integration/framework_pusch.py`, `experiments/infocom_ws/gates/i10.json` | `make check-i10`, `make accept-i10`; the timed runner beside it, `make framework-timed` |
| Study | `experiments/infocom_ws/framework/framework.json`, `ws-framework/v1` | |

The two stacks exchange files. Nothing under `adapters/aerial_framework/` imports this project, and nothing of this project imports the Framework.

## The stimulus

A directory: `stimulus.json`, one grid per opportunity under `grids/`, and for each grant its sensing source and its transport block under `sources/`. A grid is `Y = g (H X + W)` as the receiver grid of DeepSig-OCUDU stores it, complex bf16, formed by the arithmetic of the channel application (`stage_views.grid_values`) from the same `H`, `X`, `W` and gain, and written as IEEE half precision in the layout of the Framework's input, `(n_rxant, n_sym, n_sc, 2)`. A bf16 value is a half-precision value, so the cast changes no part, and the record counts the parts it would have changed.

For each grant the record holds what the Framework's receiver takes from it: `receiver.inner`, the static arguments of `ran.phy.jax.pusch.pusch_inner_rx`; `receiver.outer`, the fields of `OuterRxParams` of its NumPy outer receiver; `receiver.runtime`, what the C++ runtime forms its `PuschOuterRxParams` from; and `receiver.convention`. The LDPC parameters are computed from the transport block size and the rate by TS 38.212, and the lifting-size set index is handed over as the pin counts it, from one.

Three kinds, by `source.kind`: the opportunities of a channel plan that a replay of DeepSig-OCUDU read; the opportunities of episode entries; and the unity vector, the transmit grid of each grant on every receive antenna with a gain of one and no noise. The label of every stimulus is `tv_direct`: no emulator plays the vector and no fronthaul is exercised.

A stimulus is exported once, on the Spark, and is never overwritten. `python scripts/export_aerial_stimulus.py verify DIR` accepts a copy on another host by the hash of every file it names: both containers are handed the same bytes.

## The tap, its engines and its reference arm

`tap.pusch_tap` calls the receiver of the pin, `pusch_inner_rx`, as it is, then its `channel_estimator` on the layout that the receiver hands it, then the matched filter by the estimator's own calls in their order, since the estimator forms it and does not return it. Its outputs are the three outputs of the receiver and three estimates:

| Estimate | Shape at `ota_100mhz` | Becomes |
|---|---|---|
| `matched_filter` | `(2, 1, 2, 4, 1638)`: real and imaginary, port, DM-RS symbol, receive antenna, comb | The counterpart of O2: stage O2 of an imported record |
| `filtered` | the same | The executed estimate: stage O3 of an imported record |
| `interpolated` | `(2, 1, 4, 3276)`, one per slot | A file of the replay |

The channel filter is a static argument and an entry of the rows: `free_energy_filter`, the default of the pin, and `weighted_threshold_filter` and `identity_filter`, which need no trained configuration, each with the configuration of the fixtures of the pin. Under `identity_filter` the filtered estimate is the matched filter, which holds the tap's copy of the matched filter to the estimator's own.

The tap is lowered by the route of the pin: `jax.jit` with static arguments, `jax.export`, `ran.mlir_trt_wrapper.compile`, with the plugins and the flags of its fixture. The slot number is a constant of an engine: the DM-RS sequence is that of the slot number in the frame. So there is one engine for each uplink slot index of a frame, and the schedule of `ws_pusch_100` has six at 30 kHz, 7, 8, 9, 17, 18 and 19, as the grants of the reference pair of I-02 have them. The engines lie under `build/aerial-framework/<revision>/engines/<cell>/<kind>-<filter>-s<slot>-l<level>/` with `engine.json`: `framework-engine/v1`, the files by hash, the builder level, the GPU that lowered it, the versions, and the hash of the static arguments. An engine is never overwritten, and one of other static arguments is refused. A stimulus of another cell is refused with both names, and so is one whose slot index has no engine.

The same function called without lowering is the reference arm. A replay runs it on the first grid of each slot index, and the gate holds every engine against it under the declared tolerance of the study. The soft bits are not held to a tolerance: their proof is the decode, by the NumPy outer receiver of the pin, as in its own fixture.

`ran.mlir_trt_wrapper.compile` runs the compiler a second time as a process with a timeout of 180 s that it does not expose. The tap wraps that one call to carry its own timeout, and edits no file of the pin.

## The import

`episodes.framework_pusch.import_replay` maps the matched filter and the filtered estimate of each opportunity to observation records in the layout of the observer, `ocudu_o2_comb_c64`: `[receive plane, reference symbol, pilot]` complex64, with the keys that the staged harness writes for the opportunity (the realization, the opportunity, the record of the grant), the allocation and the antenna map of the sensing source of the grant, and the sample times of its reference symbols in its slot. The planes are put in the order of the record by their array elements. The host block of a record is of kind 2 and names the estimate and the channel filter, and `import.json`, `framework-import/v1`, names the host: `aerial_framework`.

An import is two archives that `obs.open_archive` verifies, `consumer-o2` and `consumer-o3`, the names of a capture of DeepSig-OCUDU, so that the readers of a capture read either receiver.

**The amplitude.** The grant boosts its DM-RS by the 3 dB of TS 38.214 Table 6.2.2-1, an amplitude of `10^(3/20)`, and the Framework divides its matched filter by `sqrt(energy)`, with `energy` 2. Its estimates are those of the observer times one real factor, the amplitude of the grant over `sqrt(2)`, about 0.99882. The receiver of the pin, run without lowering on a unity vector, returns that factor to six digits, and its half precision moves single elements by about one part in ten thousand, inside the tolerance of the control. The importer divides by that declared factor once, in double precision, and the import record names it. The control reports the best complex factor that it measures beside it.

## The comparison

`evaluation.receivers.parity` pairs the records of two receivers by episode, opportunity and grant, the episode key naming the noise realization; compares each pair on the pilot support that both hold, element by element, under a declared tolerance or by bit identity; and states the error of the first as a share of the power of the second, the best complex factor, and the shift along the support under which the pair agrees best. Two fabricated sets that differ by a known factor and a shift of one position are reported as exactly that. A pair without common support is excluded and counted, and every count carries its denominator.

`evaluation.receivers.fidelity` states a set of records against the stored channel `g H` on the pilot support, by noise level, as `stage_fidelity.json` of I-06.5 states the stages of DeepSig-OCUDU.

The frozen chain of the comparison is the cuSense-like model that I-06 fitted on the pilot least squares of DeepSig-OCUDU at `ota_100mhz`. `frozen_refusal` refuses any other model: one that was fitted again has another hash than the registry names.

## The copy of the pinned tree and the container

`make framework-env` (`python scripts/framework_replay.py env`), once on a host:

1. `check_pins.py` verifies the checkouts. Where the checkout holds pointers in place of the large-file objects of the pin, the objects are fetched through a clone of the pinned commit in the build area, and each is held to the hash that its pointer names. The checkout itself is left as it is: nothing is fetched, built or written in `ext/aerial-framework`.
2. The copy is made under `build/aerial-framework/<revision>/tree`, in no commit. The recorded patch adds the directory `ran/runtime/isac_ws`, the runner, and one `add_subdirectory` line, and changes no source file. `tree.json` names it by hash, and `isac_ws.patch` beside it is the patch as a diff.
3. The image is built from the pin's own `container/Dockerfile`, and the container is started as its compose file starts it, without the devices of a fronthaul.
4. `cmake --preset clang-release`, then the targets `py_ran_setup` and `sync_env_python` for the untimed part, then `pusch_all`, the pipeline of the pin, and after it `ws_pusch_runner` and `ws_schedule_test`, the runner of this step. `build.json` holds every part with its status and its log. Where the C++ pipeline of the pin does not build, the record holds the message and the untimed part stands without it. Where the pipeline builds and the runner does not, that is a fault of this step, and the gate fails on it.

**One container per command, and what outlives it.** The pin is built and used in one container that lives as long as the work, and its build keeps state in the home of that container. Its configure step sets the source cache of CPM to `$HOME/.cache/CPM` where none is given (`cmake/Dependencies.cmake`), downloads the script of CPM and the source of every dependency there, and writes build files that name them there. This tool starts a container for each command and removes it. The directories of the home that hold such state are therefore directories of the build area, `home/cache` and `home/share` under `build/aerial-framework/<revision>/`, mounted into every container at `/home/aerial/.cache` and `/home/aerial/.local/share`: what one command fetched, the next one finds, at the path that the pin chose. The first run on the Spark, on 2026-12-11, was made before this: its configure step passed, the container was removed with the cache, and the build that followed, in a second container, found the inputs of its build files gone, re-ran CMake and stopped. A re-run cannot recover: `cmake/Acar.cmake` records the source directory of cuPHY in the cache of the build directory and fetches nothing where that record exists, so it adds a directory that is no longer there. The same two commands on a project with the cache rule and the download function of the pin, with the cache removed between them, end the same way, with `add_subdirectory given source ... which is not an existing directory`, and pass with the cache kept. `build.json` now names its layout. A build directory that was configured before the caches were kept is removed once, the record of that attempt is set aside as `build-layout-1.json`, and the configure step runs again.

A command that fails is reported with the lines of its log that name an error, each with its line number, and with its last lines: the last line of a build is often the command that failed and not the reason. `python scripts/framework_replay.py status` shows the status of every part.

`python scripts/framework_replay.py verify` holds the copy against the pin, file by file, and runs the tests of the pin: the targets `py_ran_test_channel_estimation_fixture` and `py_ran_test_pusch_inner_receiver_fixture`, and `pusch_tests` for the pipeline, by ctest. A run of the product counts where its own tests passed.

**The names of those tests.** The pin registers its Python tests of the estimator and of the inner receiver through a macro, `add_trt_engine_python_test`, that appends `_fixture` to the name it is given, and its own script `build_trt_engines.py` builds them under that name. Each exists twice: as a build target, which runs the test every time, and as a test of ctest, which is a fixture of the C++ tests and is skipped where its engines exist. The tool builds the targets, with `RAN_ENV_PYTHON_FILE` as ctest sets it, so that the test runs. A test is proven where its target ends with status 0 and pytest reports at least one test that passed and none that failed: a run that only skipped proves nothing. `pusch_tests` is run by ctest, which runs the fixtures it requires before it, and the record names every test that ctest ran with its result. `verify` prints the status of each with the summary line of pytest or the tests of ctest, its log, and for a test that failed the lines of the log that say why. The first verification on the Spark, on 2026-12-11, asked for the two names without their suffix, which the pin does not define, and ended with status 1 for both while `pusch_tests` passed. Where the checkout of the pin is on the host, the unit gate of the step now holds every name that the study takes from the pin against the CMake files of the pin.

The host needs docker with the NVIDIA runtime, git-lfs, and the network once: the base image, the packages of the Dockerfile, the dependencies that the configure step fetches, the source of cuPHY at tag 25.3.0 among them, and the large-file objects.

## The gate

`make check-i10` and `make accept-i10`, by `tests/integration/framework_pusch.py`. The cases, in the order of the card:

| Case | What it holds |
|---|---|
| `environment` | The copy against the pin, the build record, the GPU that the container sees, the names that the adapter takes of the runtime bindings of MLIR-TensorRT, and the tests of the pin, read by the record of their run on this build |
| `unity` | The unity vector of every uplink slot index, without noise and with a declared noise floor, decodes through the NumPy reference receiver of the pin. With the noise floor it decodes through the engine of its slot, and each engine agrees with its reference within the declared tolerance. Without noise the result of the engines is stated and not graded |
| `control` | On the reference pair of I-02: the matched filter of the Framework equals O2 of DeepSig-OCUDU on the comb within the declared tolerance, after the declared factor |
| `comparison` | The estimates of the two receivers on the reference pair under each channel filter; on the smoke set, the matched filter against the least squares of the same grids, and both estimates against the stored channel |
| `timed` | The pipeline tests of the pin, the reference vector in both execution modes, and the decode of the grant of the study, which accepts nothing. Launched by `make framework-timed` alone: the gate and the quick check record it as not launched |
| `records` | `framework_run.json` and `receiver_parity.json` under their checkers, a record with a latency refused, and the cells of F9 |

**Three runs (decided 2026-12-11, after three quick checks on the Spark that each ended at its first fault).**

| Run | Cases | Size | Blocking |
|---|---|---|---|
| `make check-i10` | All six, the timed runner recorded as not launched | The first twelve opportunities of the pair and of the smoke set, into the evidence directory | It keeps going: a case waits for the environment alone, and for what an earlier case leaves it. One run shows every fault it can reach |
| `make accept-i10` | The same six | The whole pair and sixty opportunities of the smoke set, kept under `data/aerial_stimulus/` | A case waits for the cases it builds on to pass |
| `make framework-timed` | `environment`, `unity`, `timed` | Twenty releases of the reference vector in each execution mode, and the grant of the study on each slot index | It keeps going, and accepts nothing of the step |

The acceptance of the step is its untimed part: the decode of the unity vector through the engines, the control against O2, the comparison under the three channel filters, and the two records. That is what the card names under Accept. Three things left the gate on that day and none left the step. (1) The timed runner has a run of its own. Its card accepts the untimed part without it, the cells of I-13 wait for workload (a), and `make framework-timed` is run before I-13 is given out: it needs engines at builder level 5 and the C++ pipeline, which the untimed part does not. (2) The tests of the pin are run on a build once, by `python scripts/framework_replay.py verify`, and the gate reads `verify.json`: it holds the hash of the plugin library that the tests ran with, and a build whose library has another hash, or whose copy differed from the pin, is not proven and fails the environment of a gate. (3) The quick check ran three cases, so that the comparison and the records ran first in an acceptance, on a commit: it now runs the cases of the gate.

**The bindings before a lowering.** The description of the container names what the adapter takes of the runtime bindings of MLIR-TensorRT (`tap.BINDINGS`) and which of those names the installed bindings do not hold, and the environment fails on the first such name, before an engine is lowered. The names are those of the type stubs of the wheels of the pin, `mlir_tensorrt_runtime` 0.4.2.dev20251112, read from the release that `scripts/setup_python_env.py` of the pin downloads. An executable is made of the bytes of its file by the constructor of the runtime bindings, `runtime.Executable(bytes)`: the docstring of `ran/mlir_trt_wrapper/execute.py` names `Executable.from_bytes`, which those bindings do not hold, and the third quick check on the Spark stopped on that name.

**An estimate that holds a value that is no number** is beyond the tolerance of an engine and its reference, whatever its largest difference: the comparison counts such elements and takes its figures over the others. The check of an engine and its reference states the largest difference of every output, passed or failed, so that a tolerance is read against a measurement.

**The unity vector and its noise floor.** The proof of a vector is a decode on the unity channel. The gate holds two unity stimuli of the same transmit grids: one without noise, the same grid on every antenna, and one with independent complex Gaussian noise on every antenna at a declared level, 30 dB under the power of the occupied elements, from a declared seed. The NumPy reference receiver of the pin decodes both, which proves the stimulus and its receiver parameters. The decode through the engines is graded on the one with the noise floor. The reason is in the pin: its inner receiver estimates the noise covariance of its antennas for each block and hands it to its Cholesky plugin, and it forms the regularizer of that covariance in half precision, where the value of its fixture, `1e-8`, is zero (`noise_estimation.py`). A grid without noise leaves blocks whose covariance is zero. Run without lowering on CPU, with a single-precision Cholesky in the place of the plugin, the receiver of the pin returned soft bits that are no numbers for the unity vector without noise, and the transport block on all six slot indices with the noise floor, under each of the three channel filters. What the plugin of the pin does with such a block on the GPU is shown by the Spark: the gate replays the vector without noise through the engines as well and states the count of decodes and of soft bits that are not finite, and grades nothing on it. A line of a replay names its soft bits that are not finite, since the CRC of the outer receiver is no proof for them: the payload is.

**The types of the static arguments.** The tap hands the receiver its static arguments in the types of the fixture of the pin: the scrambling identities, the DM-RS symbols and the DM-RS ports as tuples of NumPy 64-bit integers, on whose elements the receiver calls array methods, the data symbols and the layer map as tuples of Python integers, and every scalar as a Python number. The first lowering on the Spark handed it Python integers and stopped in `transmitted_dmrs._get_focc_cfg`.

**The order of imports in a process that reads an engine.** A replay reads its engines from their files in a process of its own. The adapter reaches the bindings of MLIR-TensorRT by one function, `tap.pin_runtime`, which imports the package `ran` and the wrappers of the plugins before them: `ran` loads `libtvm_ffi.so`, which the bindings do not find by themselves, and the wrappers register the plugin library that an engine names. The first replay on the Spark, after six tap engines had lowered on the GB10 (69 s for the first, 20 s for each of the others at builder level 0), imported the bindings first and stopped with `ImportError: libtvm_ffi.so`.

**Where the records of DeepSig-OCUDU come from.** The reference pair was replayed by the gate of I-02: the kept run holds the plan of its tapped run and both archives, and the channel plan is read where that plan binds it. The stimulus of the pair is exported from that channel plan, and the unity vector from the stores of its grants. The records of DeepSig-OCUDU for the opportunities of the stimulus are written beside it, under `counterpart/`, so that a host that is handed the stimulus and no set reads the control from there. The smoke set of I-02 was traced and never replayed through DeepSig-OCUDU: its counterpart is the least squares of the same grid, formed offline by the arithmetic of the observer, which the control of I-06 holds equal to O2 on the pilot support.

**On both platforms.** The stimuli are kept under `data/aerial_stimulus/`, in no commit. The gate of a host exports a stimulus where it holds the source, and otherwise reads the copy by hash. Each host leaves its imports under `platforms/<host>/` of the stimulus, and a host that finds the imports of another compares its estimates with them under the tolerance of the study for two platforms: that pair is the pair of a station row of F9 with its row of the Spark.

## The timed runner

`ws_pusch_runner`, in the Framework's container, calls `ran::pusch::PuschPipeline` of the pin, composed as its own benchmark `pusch_pipeline_bench` composes it, at the release times of an offered schedule. The boundary of a call is that of the benchmark: `execute` with the synchronization of its stream, after `configure_io` and ten warm-up calls, which are no samples. For every call it writes one line, `framework-call/v1`: release, start and completion on the monotonic clock, the lateness and the service time. After the completion mark, and outside the sample, it reads the CRC of the block: a call whose CRC fails is counted and is no sample. A call that cannot start at its release starts late and is never dropped. The payload of the first and of the last call is compared with the bytes of the vector or of the grant.

The paced loop is host-free, `ws_schedule.hpp`, and its vectors are compiled by the unit gate of the step with the compiler of the host.

Its engine is the Framework's `pusch_inner_rx`, unchanged, with `free_energy_filter`, lowered by the route of this step at TensorRT builder level 5. A row whose engine names no level, or one below 5, is refused as a timed row, and so is a row that carries `timing_valid` or a fronthaul layout other than `tv_direct`.

Two workloads. (a) The reference vector of the pin, read by the helper of its benchmark: required. (b) The grant of the study, with one pipeline object for each uplink slot index, each constructed with `RAN_TRT_ENGINE_PATH` set to the engine file of its slot: not assumed, and since 2026-12-12 lowered in the layout of the module, as [the section below](#the-grant-of-the-study-on-the-pipeline) says. The inner-receiver module of the pin declares its soft bits as 13 data symbols of 8 bits, and an engine of the grant of the study returns 12 data symbols of 4 bits: whether the module carries that engine is shown by a decode and by nothing else, and the gate records it as passed or failed.

The run of workload (a) beside the sensor under MPS is not made by this gate: the compose file of the pin shares neither the IPC namespace of the host nor a pipe directory of MPS, and the launcher of I-13 starts the container with both. The gate records it as not run.

<a id="the-run-of-the-timed-runner"></a>

**The run of the timed runner (2026-12-12).** `make framework-timed` on `spark-ecf8` at commit `c992e65`, run `i10-timed-spark-ecf8-20261212T025252Z`, in under four minutes: 3 of 3 cases, 11 of 11 checks. It accepts nothing of the step. Its schedule is the smallest of a gate, twenty releases at the slot indices 7, 8, 9, 17, 18 and 19, and no figure of it is a row of the study: I-13 runs the cells.

| Part | What the run showed |
|---|---|
| The tests of the pin | ctest ran `ran_build_setup`, `ran_sync_env_python`, `py_ran_test_pusch_inner_receiver_fixture` and `pusch_tests`, and each passed |
| The engine of workload (a) | `receiver-free_energy_filter-tvnr_7204_cuphymax-l5`: the inner receiver of the pin, unchanged, with the static arguments of the vector of its fixture, lowered at builder level 5 in 69.5 s |
| Workload (a), `Stream` | 20 calls in the order of 20 releases, 20 samples, no failed CRC, and the payload of the first and of the last call equal to the 39,973 bytes of the vector. The service time of a call was 294 to 333 us, 298.5 us in the median. Every call started 21 to 61 ns after its release |
| Workload (a), `Graph` | The same counts. The service time was 228 to 253 us, 228.1 us in the median. The first two calls started 249 us and 42 us after their release, the others 31 to 61 ns |
| Workload (a) beside the sensor under MPS | Not run, as this section says of the gate: the launcher of I-13 binds the pipe directory and the IPC namespace that it needs |
| Workload (b), the grant of the study | The engine `receiver-free_energy_filter-s07-l5` was lowered at level 5 in 70.9 s, and 20 of 20 calls ended with a failed CRC on the slot index 7, after which no further slot index was tried. The log of the runner names no fault of a call. The module of the pin declares the soft bits of 13 data symbols of 8 bits and the engine of this grant returns 12 of 4: the two counts on which the card had left (b) open |

**What followed from it on that day.** The runner and workload (a) run on the Spark, so the cells of I-13 on the Framework's pipeline wait for nothing else of this step, and the station makes the same run after its own `make framework-env`. No file of the pinned tree is edited to obtain (b). The cells of (b) were left as planned cells to be struck at the freeze of I-15. [The section below](#the-grant-of-the-study-on-the-pipeline) reads the cause of (b) at the pin and lowers the engine that the module of the pin can carry, so that those cells are run and not struck.

<a id="the-grant-of-the-study-on-the-pipeline"></a>

### The grant of the study on the pipeline of the pin (2026-12-12, with the fix of I-11)

**The cause of the twenty failed CRCs, read at the pin and at the cuPHY that it builds.** Nothing here is a guess, and nothing here is a run: the decode on the Spark is what proves the fix.

| Where | What it holds |
|---|---|
| `ran/runtime/pusch/lib/src/inner_rx_module.cpp` of the pin | The module declares the soft bits of its engine, the tensor `result2`, from constants of its runtime: `{OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX - MAX_DMRS_OFDM_SYMBOLS, 12 * blocks, MAX_UL_LAYERS, MAX_QAM_BITS}`, that is 13 data symbols, one layer and 8 bits, for every grant. It hands that layout to the derate matcher |
| `framework/tensorrt/src/mlir_trt_engine.cpp` of the pin | The wrapper of the engine sets the address of each output and compares no shape: an engine writes its own tensor, packed, at the start of the buffer |
| `ran/py/src/ran/phy/jax/pusch/pusch_inner_receiver.py` and `soft_demapper.py` of the pin | The receiver forms 8 soft bits for every resource element and then cuts them to the bits of its grant: it returns `(data symbols, subcarriers, layers, qam_bits)` of the grant. For the grant of the study that is 12 data symbols of 4 bits, two DM-RS symbols and 16QAM |
| `cuPHY/src/cuphy/cuphy.h` and `rate_matching/rate_matching.cu` of `aerial-cuda-accelerated-ran` at `25.3.0`, the revision that `cmake/Acar.cmake` of the pin fetches | `#define QAM_STRIDE 8`, and the kernel reads the bit `k` of the resource element `j` at `j * QAM_STRIDE + k`, whatever the modulation. It reads as many resource elements as the rate matching length of the grant gives |

So the kernel reads the soft bits of a grant of 16QAM at a stride of 8 where its engine wrote them at a stride of 4: every resource element after the first is read at the wrong place, and the block cannot pass its CRC. The reference vector of the pin is 256QAM with one DM-RS symbol, 13 of 8, which is why (a) decodes: the pipeline of the pin at this revision carries the one shape that its fixture has. The count of data symbols alone would not fail a block, since the kernel stops at the rate matching length. The parameters of the outer receiver that the runner forms were read against `ldpc_params.cpp` of the pin as well, for the grant of the study: base graph 1, 7 code blocks, lifting size 352, 256 filler bits, 22,464 rate matched bits for each code block, no wrap of the circular buffer and a limited buffer that does not bind. They are those of the NumPy outer receiver, which decodes this grant in the untimed part.

**The engine of the kind `module`.** `tap.module_receiver` is the Framework's `pusch_inner_rx`, called as it is, with its soft bits filled up with zeros to the declared layout inside the engine: the bits of a resource element first in a row of 8, the data symbols in their order, and one row of zeros behind them. The kernel reads the first bits of every resource element and stops at the rate matching length, so it reads no zero that was added, and no soft bit of the receiver is changed. The layout is read from `ran/runtime/common/ran_common.hpp` of the tree that the engine is lowered in, and is carried nowhere in this repository. No file of the pin is edited, and the runner is not rebuilt: `make framework-env` is not run again for this.

The record of such an engine, `soft_bit_layout`, proves it on the grid it was lowered on: the shape it returned, the count of added values that are not zero, and the decode of the soft bits of the grant inside the layout by the NumPy outer receiver of the pin, without lowering. A timed row of the workload grant takes an engine of this kind with that proof, and a row of the reference vector does not. After the lowering the tensors of the engine file are read back by the API of TensorRT: the module binds them by name, `arg0` and `result2`, and an engine whose `result2` is not the declared tensor in half precision is refused there and never handed to the pipeline, since the module would write it past a buffer.

**Shown on the Spark (2026-12-12).** `make framework-timed` at commit `4e7fdc3`, run `i10-timed-spark-ecf8-20261212T055615Z`: 3 of 3 cases, 14 of 14 checks, with no `make framework-env` before it. The two things that a development host could not show both hold. MLIR-TensorRT keeps the added zeros inside the one TensorRT engine that the module loads, and names its tensors as it does for the receiver alone: read back from the engine file, `arg0` [4, 14, 3276, 2], `result0` [1], `result1` [1] and `result2` [13, 3276, 1, 8]. And the C++ pipeline of the pin decodes the grant of the study.

| Part | What the run showed |
|---|---|
| The engine `module-free_energy_filter-s07-l5` | The receiver returns 12 data symbols of 4 bits for this grant and the engine returns [13, 3276, 1, 8], the layout that `ran_common.hpp` of the pin declares; no value that was added is other than zero; without lowering, the soft bits of the grant inside that layout decode to its transport block by the outer receiver of the pin |
| Workload (b) on the slot index 7, `Stream` | 20 calls in the order of 20 releases, 20 samples, no failed CRC, and the payload of the first and of the last call equal to the 6,528 bytes of the transport block of the grant. Service time 341.2 to 416.8 us, 343.0 us in the median |
| Workload (b) on the slot indices 7, 8, 9, 17, 18 and 19, `Stream` | One pipeline object for each slot index with the engine of its slot, five more engines of the kind `module` at builder level 5: the same counts and the same payload. Service time 388.5 to 481.6 us, 399.1 us in the median |
| The same schedule, `Graph` | The same counts and the same payload. Service time 359.5 to 396.8 us, 363.2 us in the median |
| Workload (a), as accepted | `Stream`: 20 of 20, 291.3 to 399.5 us, 295.1 us in the median. `Graph`: 20 of 20, 226.5 to 257.7 us, 227.4 us in the median |

The six slot indices of the unity vector hold one transport block, so the schedule over all of them is one run in each mode. These are twenty calls of a gate on the unity vector with its noise floor, and no figure of them is a row of the study. Two things are recorded and not explained: the median of (b) in `Stream` is 56 us higher with six pipeline objects in turn than with one, and in `Graph` the schedule over six lies 36 us under `Stream`. The grant of the study, 273 blocks of 16QAM with a block of 6,528 bytes, and the vector of the pin, 273 blocks of 256QAM with one of 39,973 bytes, are two workloads: their service times are not set beside each other as one comparison.

**The run.** `make framework-timed` now starts `tests/integration/framework_timed.py`: the accepted driver of this step, loaded as it is, with its timed case replaced.

| Check | What it holds |
|---|---|
| `tests of the pin` | `pusch_tests` by ctest, as before |
| `vector stream`, `vector graph` | Workload (a) as accepted, read against the declared threshold of lateness |
| `grant slot 7` | One engine of the kind `module` at builder level 5, and twenty releases of the unity vector with the noise floor through the C++ pipeline on that slot index: no failed CRC, and the payload of the first and of the last call is the transport block of the grant. Where it fails, the other engines are not lowered, and the note of the engine says whether its function decoded without lowering |
| `grant stream`, `grant graph` | The offered schedule over the slot indices 7, 8, 9, 17, 18 and 19, one pipeline object for each with the engine of its slot, in each execution mode. Where the slot indices do not hold one transport block, every slot index is a run of its own |

It writes `framework_timed.json`, record `framework-timed-run/v1`: the rows of both workloads with their engines by hash, their calls and the threshold. It accepts nothing of a step, and its schedule is the smallest of a gate. Five lowerings at level 5 follow the first, about 70 s each on the Spark.

**What follows from it.** The run passed on the Spark, so the grant of `ota_100mhz` is a workload of the Framework's pipeline there, beside the reference vector: the same grant, on the same grid, that DeepSig-OCUDU decodes on the staged harness, each under its own boundary. The cells of (b) stay planned cells and are run by I-13 and by the rehearsal of I-15, and are struck only on a host where this run does not pass. The station makes the same run after its own `make framework-env` and its own `verify`: its engines are lowered there, for its GPU.

**The count `late`.** The runner counts every call whose start lies after its release, by any time, and a call that waits for its release starts some tens of nanoseconds after it: 20 of 20 in each of the three runs of 2026-12-12. No row reads that count. A row reads the lateness of each call from `calls.jsonl` against a threshold that its configuration declares, `late_ns`, 10,000 ns in `configs/integration/framework_timed.json`: the calls beyond it, the first of them, and the lateness as a distribution, beside the count of the runner under its own name. Under that reading the first run of 2026-12-12 holds no late call in the mode `Stream` and two in the mode `Graph`, its first two, 249 us and 42 us behind their release. The run with both workloads reads it so: under `Stream`, no late call of (a) and of (b) on one slot index, each with a largest lateness of 61 ns, and one of twenty of (b) over six slot indices, its second call, 39.9 us behind its release; under `Graph`, one of twenty of (a), its first call, 200.3 us behind, and three of twenty of (b), the first of them its first call, 202.8 us behind. In every run the runner itself counts 20 of 20. A call beyond the threshold is recorded and fails nothing. The first call of a schedule in the mode `Graph` started about 0.2 ms late in each of the three runs that used it: recorded, and a cell of I-13 runs its warm-up loop before its first sample. The value is a declaration to confirm, and a cell of I-13 declares its own. The runner is not rebuilt to change its counter: that would change a file of the copy for a figure that no row reads.

## Records

| Record | Schema | Holds |
|---|---|---|
| `framework_run.json` | `framework-run/v1` | The revision of the Framework, the patch by hash, what was fetched, the engines by hash with the GPU that lowered them, the decode of the unity vector on every slot index, the control, the timed runner, the label `functional` |
| `receiver_parity.json` | `receiver-parity/v1` | The pairs of rows by name, the coverage with its denominators, the element comparison, the error between the estimates, the fidelity of each receiver against the stored channel by noise level, and the revision of each stack |

A record of the replay that carries a latency, or the label `timing_valid`, is refused by its checker.

## The rows on the research set

Planned cells, launched in the rehearsal of I-15. The cell list holds eight cells of F9 for the Framework, four on each platform: the matched filter, and the filtered estimate under each channel filter. A row of the Spark is paired with the row of DeepSig-OCUDU, where the receiver is the one factor, and a row of the station with the row of the Spark, where the platform is.

By hand, and accepting nothing, one kept capture of the matrix of I-06 runs through the Framework with the frozen chain of that job:

```bash
python scripts/framework_replay.py research --capture results/runs/<job of I-06>/ota_100mhz/records/<capture> --output results/runs/<new directory>
```

`research.json` holds the pairs of the capture, with the fidelity of the Framework's estimates, and the rows of F9 of the frozen models on the windows of both receivers. The mirror rows of F13 and F14 on the Framework's estimates, the heads of the delay-Doppler chain and the templates, are planned cells and are not formed by this command.

<a id="the-run-on-a-kept-capture"></a>

### The run on a kept capture (2026-12-12)

The command ran for the first time on the Spark on 2026-12-12, behind the acceptance of I-11, on the first 96 opportunities of the capture `validation-00` of the job `i06-matrix-dc4bc8fc82e64f67` at `ota_100mhz`, into `results/runs/i10-research-check`:

```bash
python scripts/framework_replay.py research --limit 96 \
    --capture results/runs/i06-matrix-dc4bc8fc82e64f67/ota_100mhz/records/validation-00 \
    --output results/runs/i10-research-check
```

It accepts nothing and nothing of it is timed. **Its comparison of the estimates is whole, and its rows of the frozen chain are not formed.**

**The control holds on the research set.** The 96 opportunities are paired with 96 of the 1,200 that the capture holds of DeepSig-OCUDU. The matched filter of the Framework against O2 of DeepSig-OCUDU, after the declared factor: 0 of 1,257,984 elements beyond the tolerance (1e-6 absolute and 0.004 relative), the largest relative difference 9.5e-4, an error 70.7 dB under the estimate, a best factor of 0.999998 and no shift in any pair. It is the figure of the reference pair of I-02, on a capture of the research set and at two other noise levels.

**The fidelity of each estimate against the stored channel, by noise level.** In dB under the power of the reference, 48 opportunities and 628,992 elements at each level:

| Estimate of the Framework | 10 dB | 20 dB | Both |
|---|---|---|---|
| Least squares: its matched filter, and its filtered estimate under `identity_filter` | 12.3 | 23.1 | 15.3 |
| Filtered, `free_energy_filter`, the default of the pin | 23.9, 11.6 dB under the least squares | 30.0, 7.0 dB under | 26.2 |
| Filtered, `weighted_threshold_filter` | 23.6, 11.3 dB under | 28.6, 5.5 dB under | 25.6 |

So at 10 and at 20 dB both filters of the pin lie under its least squares, by 11 dB and by 6 to 7 dB, where at 30 dB on the pair of I-02 they lay 1.6 and 3.8 dB above it. It is the direction that [the reading of the filters](#followed-up-with-i-11) gave before the run: 11.0 and 10.1 dB under at 10 dB, and 6.1 and 4.5 dB under at 20 dB. The measured figures lie 0.6 to 1.2 dB further under than that reading, which was made on a synthetic channel. Finding 5 of the accepted run is therefore the floor of a delay-domain filter at a high noise level, with the configurations of the fixtures of the pin, and no property of the Framework's estimate at the levels of the research set. It is 96 opportunities of one capture at two levels: the rows by level over the whole set are formed by the collection.

**Between the executed estimates of the two receivers**, on the comb, the error of the Framework's filtered estimate against O3 of DeepSig-OCUDU is 23.8 dB under the estimate with `free_energy_filter`, 22.0 dB with `weighted_threshold_filter` and 16.4 dB with `identity_filter`, which is its least squares. Recorded and not explained: for both filters the shift along the support with the least residual is not zero in any pair, and lies at the edge of the range that is searched, two positions, in 50 of 96 pairs with `free_energy_filter` and in 96 of 96 with `weighted_threshold_filter`, where the least squares of the two receivers show no shift. Nothing is graded between the receivers.

**The rows of the frozen chain were not formed: a fault of this command, and no finding.** The part that scores the frozen model stopped with `ReceiversError: the operating point allows fewer alerts than it has windows` and wrote its trace to `frozen-error.txt`. It had written three rows, and none of them is a row of F9:

| What the three rows show | Why it is no row |
|---|---|
| The rows of DeepSig-OCUDU hold 400 windows, 200 of them target-absent, and the row of the Framework 32 windows, 16 target-absent | Under `--limit` the command scores DeepSig-OCUDU on the whole capture and the Framework on the opportunities that were replayed: the two rows are not on the same windows |
| Each row carries the operating point as 5 alerts of the target-absent windows that it holds: 5 of 200, and 5 of 16 | The operating point of the study is 5 of 144. The command rewrites its count of windows and keeps its count of alerts, where its own note says that a row takes the threshold of the same share. Five of 16 is an alert rate of 0.31 |
| The fourth arm raised | The threshold of a stage refuses a point whose alerts are not fewer than its target-absent windows: that arm held at most 5 of them. Which arm it was and why it held so few is in `frozen-error.txt` and in the samples of the run, and is not guessed here |

What the frozen chain detects on the estimates of each receiver is therefore still not measured, on any set. The command is corrected by a patch of its own before the rehearsal of I-15, with a unit case for what it does under `--limit` and for an operating point on a part of a group, and the trace of this run is what that patch is written from.

**On the host, and in the campaign (2026-12-13).** The run `i10-research-check-3` formed 6 pairs and 18 rows of F9, three seeds of the frozen model on six arms, each on the 32 windows that every arm holds. The replay of one capture is now a function of the tool, `replay_capture`, which the command `research` and the unit `framework-100` of [the campaign](WS_CAMPAIGN.md#the-deciders) both call.

**At the size of a set (2026-12-13).** The rehearsal of I-15 put the six validation captures of the PUSCH set at `ota_100mhz`, 3,456 opportunities, through the Framework under each channel filter, and the frozen chain of DeepSig-OCUDU decided on its estimates at its frozen thresholds, on 1,152 windows of a class: [the rows of the second receiver](WS_CAMPAIGN.md#second-receiver-rows). On the Framework's least squares the CNN counts as on that of DeepSig-OCUDU, 496 to 1,152 detected over its twelve artifacts with 11 to 12 alerts. On its filtered estimate it detects 1,146 or more under each filter and alerts on a median of 22 windows under `free_energy_filter`, 383 under `identity_filter` and 254 under `weighted_threshold_filter`, where it alerts on 11 to 12 on the executed estimate of DeepSig-OCUDU. The rows are of validation entries, they keep the label `functional`, and nothing of them is graded: the collection of I-16 forms them on held-out entries.

**Run again on 2026-12-13, and corrected once more.** The run `i10-research-check-2` scored every arm and formed no row: the Framework's filtered estimate gave no window under any filter, 96 of 96 records refused by the window stream, since an import holds that estimate under the stage O3 and the frozen model reads the stage of its specification, O2. The arm is now handed to the model as that of DeepSig-OCUDU is, as a view on the least-squares record of the same opportunity with its own values and producer steps (`receivers.on_matched`), and an arm without a window stops the command with the reason of its stream (`receivers.no_window`). The window stream of the tree, run on the import of that run, gives 32 windows for each filter, the same 32 as the Framework's least squares, and the six arms hold 32 in common. What is still to be shown on the host is the model on those windows and the rows: the same command, into a new directory.

**Corrected on 2026-12-13, with the first runs of I-15, and not run again yet.** The trace names the place: `receivers.threshold_of`, called for a row under `frozen_rows`, with the point that the command had rewritten. It does not say which arm raised. Three things are changed, and nothing else of the command. Every arm is scored on what it holds, and the rows of a model are then formed on the windows that all of its arms hold (`receivers.on_common`), so that the two receivers are read on the same windows under `--limit` as without it. The operating point of a row is that of the study at the same share of its target-absent windows, rounded down (`receivers.point_at`): 5 of 144 is 6 of 200 and 0 of 16, and the row names the point of the study it is a share of. And the rows are handed on when every model has its own, so that a fault leaves no part of them. [tests/unit/test_framework_rows.py](../../tests/unit/test_framework_rows.py) holds the two rules on hand-checkable vectors, 11 cases; the command itself loads PyTorch and a capture, and its next run is the first to show it whole:

```bash
python scripts/framework_replay.py research --limit 96 \
    --capture results/runs/i06-matrix-dc4bc8fc82e64f67/ota_100mhz/records/validation-00 \
    --output results/runs/i10-research-check-2
```

It holds the host under rule G5, so it waits for a session of the rehearsal to end. Under `--limit 96` its rows stand on 32 windows, 16 of them target-absent, at which the share of the study allows no alert: that run shows that the rows are formed, and it is no measurement of F9. A row that the paper reads is formed without `--limit`, on a whole capture.

<a id="accepted-run"></a>

## Accepted run

`make accept-i10` passed on `spark-ecf8` on 2026-12-12 (UTC) at commit `c992e65`, run `i10-spark-ecf8-20261212T024328Z`, as a build acceptance with the label `functional`: 32 PASS, 18 NOTE and no FAIL, 105 unit cases of four modules with none skipped, 6 of 6 cases and 20 of 20 checks, hardware gate closed. `framework_run.json` is `9655b320ace7b32f` and `receiver_parity.json` is `5017592f63d3dcad`, both in the run directory. The Framework is v0.1.0 at `ec862e6dc4a8` with the recorded patch `c8fb329e57336678`, DeepSig-OCUDU is at `27e84cb3da65`, and its records are those of the kept run `i02-spark-ecf8-20261210T004933Z`. The host is a DGX Spark with one NVIDIA GB10, compute capability 12.1, driver 580.178.04; the container holds jax 0.5.3, MLIR-TensorRT 0.4.2.dev20251112 for CUDA 12, and TensorRT 10.12.0.36. The replay is untimed and supports no latency statement, nothing is graded between the receivers, and no figure of the comparison is a result.

| Run | What it did | Time |
|---|---|---|
| `make framework-env`, first start | The copy of the tree, the image and the configure step passed. The build stopped at a re-run of CMake: one container for each command had lost the source cache of the configure step | Not kept |
| `make framework-env`, second start | The environment in full: configure, the untimed build, the C++ pipeline and the runner, each with status 0 | Not kept |
| `framework_replay.py verify`, first start | Status 1 for two test targets that the pin does not define: the study named them without `_fixture` | Not kept |
| `framework_replay.py verify`, second start | The environment proven by the tests of the pin, `verify.json` of 2026-12-12T01:11:10Z: both Python tests passed, and ctest ran the fixture of the inner receiver and `pusch_tests` | Not kept |
| `i10-check-spark-ecf8-20261212T011127Z` | Quick check: the unity stimulus held six slot indices where the study named three, and the first lowering stopped in `_get_focc_cfg` on a Python integer | 53 s |
| `i10-check-spark-ecf8-20261212T014244Z` | Quick check: six tap engines lowered, 68.9 s for the first and 19.4 to 19.9 s for each of the others. The replay stopped at `ImportError: libtvm_ffi.so` | 3 min 5 s |
| `i10-check-spark-ecf8-20261212T020132Z` | Quick check: the replay stopped at `Executable.from_bytes`, which the bindings do not hold | 16 s |
| `i10-check-spark-ecf8-20261212T022516Z` | Quick check with every case of the gate on 12 opportunities, on the tree of `f1b8fce` with the six patches applied and not committed: twelve more engines lowered, 6 of 6 cases, 19 of 19 checks | 13 min 14 s |
| `i10-spark-ecf8-20261212T024328Z` | Gate at commit `c992e65`: build accepted | 9 min 14 s |
| `i10-timed-spark-ecf8-20261212T025252Z` | [The timed runner](#the-run-of-the-timed-runner), a run of its own at the same commit: 3 of 3 cases, 11 of 11 checks | Under 4 min |

A time is from the start of a run to the manifest of its driver. The commit holds 30 files with 7,322 insertions and 3 deletions, the counts of the six delivered patches applied in order to `f1b8fce`.

**The environment.** 836 of 836 files of the pin are in the copy byte for byte, 38 of them large-file objects held to the hash of their pointer, 141 MB; one `add_subdirectory` line is added and the directory of the runner has the bytes of the commit. The configure step fetched twenty dependencies, among them `aerial_sdk`, the source of cuPHY for the LDPC decoder. The image is `isac-ws-aerial-framework:ec862e6dc4a8`, from the Dockerfile of the pin. The runtime bindings hold the 12 names that the adapter takes of them. The tests of the pin are read by `verify.json`, which names the plugin library `50212ba85d9706bd` that the container holds now: `py_ran_test_channel_estimation_fixture` and `py_ran_test_pusch_inner_receiver_fixture`, one test passed in each, and `pusch_tests` under ctest.

**The engines.** 18, each the tap at builder level 0, for six slot indices under three channel filters, lowered on the GB10 and named in the record by the hash of their executable and of their TensorRT engine. An engine took 18.5 to 19.9 s, with the run of the same function without lowering in it, and the first of a process 66.3 to 69.1 s.

**The unity vector.** `unity-ota-100mhz` (`f85f1113efc193ee`) without noise and `unity-floor-ota-100mhz` (`b7bc99cbd5bd9be1`) with independent noise on every antenna at 30 dB, seed 20261211. Each holds one grid for each of the slot indices 7, 8, 9, 17, 18 and 19, cast to half precision with 0 inexact parts of 2,201,472 for the first.

| Receiver | Without noise | With the noise floor |
|---|---|---|
| The NumPy reference receiver of the pin | 6 of 6 transport blocks | 6 of 6 |
| The engines, each grid through the engine of its slot | 0 of 6, with 141,072 of 157,248 soft bits of every grid that are no numbers. The CRC flag of the outer receiver was set on all six, which is why a decode is held to the payload. Stated and not graded | 6 of 6, CRC passed, the payload equal to the transport block of the grant. Graded |

Each engine against the same function without lowering, on the six grids with the noise floor:

| Output | Largest difference | Where the reference reaches | The declared bound there |
|---|---|---|---|
| Matched filter | 0.00098, one step of half precision at magnitude one | 1.07 | 0.0235 |
| Filtered estimate | 0.0176, 18 steps | 1.06 | 0.0232 |
| Interpolated estimate | 0.0098, 10 steps | 1.06 | 0.0231 |
| Noise variance after equalization | 0.0071 dB | 35.7 dB | 1.21 dB |
| SINR after equalization | 0.0071 dB | 35.7 dB | 1.21 dB |
| Soft bits | 1,204 | 8,136 | Not held: their proof is the decode |

No output held a value that is no number. The tolerance was declared before any engine ran and is no tighter on this vector than that of the pin's own tests; the filtered estimate uses three quarters of it.

**The control.** On `i02-reference-pair-100` (`5900de6aff42105f`), the 48 opportunities of the reference pair of I-02, with `free_energy_filter`: 48 of 48 O2 records of DeepSig-OCUDU are paired with the 48 imported records and compared on their whole pilot support, none under another grant key, none without common support, and the best shift along the comb is zero for all 48. After the declared factor 0.998814876, 0 of 628,992 elements lie beyond the tolerance of the control, an absolute part of 1e-06 and a relative part of 0.004 of complex magnitude, 220,333 are bit identical, the largest relative difference is 9.5e-4 and the largest absolute one 9.8e-4, no validity bit differs, the error lies 70.7 dB under the power of O2, and the best complex factor that remains is 0.99999 at a phase of zero. The factor that the two stacks differ by is the one that was read at the pin. The Framework decoded 48 of 48 grids of the pair.

**The comparison, which grades nothing.** All figures in dB under the power of the second estimate, on 628,992 elements of the pair and 786,240 of the smoke set, `i02-smoke-set-100-first60` (`fe297bbc460431cc`). The one noise level of both stimuli is 30 dB.

| Channel filter of the Framework | Its matched filter against O2 of DeepSig-OCUDU | Its filtered estimate against the executed estimate of DeepSig-OCUDU on the comb | Its filtered estimate against the stored channel, pair | The same, smoke set |
|---|---|---|---|---|
| `free_energy_filter`, the default of the pin | 70.7, within the tolerance | 31.5, best factor 0.99841 | 31.4 | 32.5 |
| `weighted_threshold_filter` | 70.7, within | 29.1, best factor 0.99751 | 29.2 | 30.3 |
| `identity_filter` | 70.7, within | 34.0, best factor 0.99974 | 33.0 | 33.1 |

Beside them, against the stored channel: the least squares of either receiver lies 33.0 dB under the power of the channel on the pair and 33.1 dB on the smoke set, and the executed estimate of DeepSig-OCUDU 40.4 dB on the pair. On the smoke set the matched filter of the Framework equals the least squares of the same grid under each filter, 0 of 786,240 elements beyond the tolerance of the control and an error 70.9 dB under it, and the Framework decoded 60 of 60 grids under each filter and 48 of 48 of the pair. `receiver_parity.json` holds nine pairs of rows, six of the pair and three of the smoke set, each with its coverage, its error, its best factor and its fidelity, and the revision of each stack.

**What the run establishes.**

1. **The pinned Framework builds, lowers and runs on a DGX Spark, unmodified.** Its documents ask for a compute capability of 8.0 or more and name no platform; the GB10 reports 12.1. Its own Python tests lower its estimator and its inner receiver there, and its C++ pipeline passes `pusch_tests`.
2. **A tap that returns the estimates lowers by the route of the pin.** The inner receiver of the pin returns no channel estimate. A function that calls its channel estimator and its inner receiver, with the three estimates as outputs, lowers as the receiver does, and a session of the runtime runs an engine that a new process read from its file.
3. **One engine for each slot number of a frame.** A schedule with the uplink slots 7, 8 and 9 of a period of ten has six engines, and each decoded its own grid.
4. **The two receivers form one least squares from one grid.** After one real factor that is read at the pin, their estimates on the comb agree to 70.7 dB, on every element, with no shift and no antenna out of order. A difference between the two receivers above that is of their processing, and of no axis, stimulus or scale.
5. **The executed estimates of the two receivers differ, and in opposite directions from the least squares.** On the pair at 30 dB the executed estimate of DeepSig-OCUDU lies 7.4 dB under its least squares against the stored channel, where [I-06.5](DOMAIN_MATRIX.md#the-half-step) had measured about 7.5 dB on the research set. The filtered estimate of the Framework lies 1.5 dB above its own with `free_energy_filter` and 3.8 dB above with `weighted_threshold_filter`, and 0.6 and 2.9 dB above on the smoke set. `identity_filter` returns the least squares. The filters ran with the configurations of the fixtures of the pin.
6. **Without noise the engines of the inner receiver return no numbers.** It is read in the arithmetic of the pin and is not taken for a fault of a lowering: the same source without lowering, on a CPU with a stand-in for the Cholesky plugin, returned values that are no numbers on these grids before an engine ran on the device. The function without lowering was not run on the device for this vector. The reason is in [the gate](#the-gate).

<a id="open-after-the-acceptance"></a>

**Open after the acceptance, each recorded and none a failed check.**

1. **Finding 5 is one pair and sixty grids at one noise level, and was measured at two more on 2026-12-12**: at 10 and at 20 dB both filters lie under the least squares, on [96 opportunities of a kept capture](#the-run-on-a-kept-capture). As this item first stood: finding 5 is one pair and sixty grids at one noise level. It is read at the pilots of the comb, on a scene of I-02, with filter configurations that nobody chose for this channel. No check reads it, and it is not explained here. Before a sentence of the paper rests on it: the rows of the frozen chain on the research set, at each of its noise levels, and a reading at the pin of what each filter assumes of the delay spread.
2. **The run by hand on a kept capture of I-06 was owed, and was made on 2026-12-12**: [the run on a kept capture](#the-run-on-a-kept-capture). Its comparison of the estimates is whole, and its rows of the frozen chain are not formed, by a fault of the command. As this item first stood: the run is owed. The card asks for it once I-06 is accepted, so that the rehearsal of I-15 is not the first run of the Framework at that size: `make check-i10 DRIVER="--capture <capture>"`. It was not made, and `python scripts/framework_replay.py research` was run by nobody: it needs PyTorch in `isac` and the registry of that job.
3. **Workload (b) of the timed runner did not decode, and decodes since 2026-12-12**, with an engine in the layout that the module of the pin declares: [the grant of the study on the pipeline of the pin](#the-grant-of-the-study-on-the-pipeline). Its cells are run and not struck.
4. **The count `late` of the runner** counts a start some tens of nanoseconds after a release: [the run of the timed runner](#the-run-of-the-timed-runner). Since 2026-12-12 a row reads the lateness of each call against a declared threshold, and no row reads that count.
5. **The filtered estimate uses three quarters of the tolerance of an engine against its reference** on the unity vector, 0.0176 of 0.0232. The check is made on that vector alone. A stimulus with a larger spread may exceed the bound, and it would then be read against the pin's own rule, an absolute and a relative part of 1e-2 on every element, before it is called a fault.
6. **The commit against the patches.** Its counts are those of the six patches in order. The patch identity was not compared: `git diff f1b8fce c992e65 | git patch-id --stable` against the same identity of the six patches on a clean copy of `f1b8fce`.
7. **The station.** The four station rows of F9 are planned cells. The station needs a copy of `data/aerial_stimulus/` of the Spark, which no commit holds, its own `make framework-env` and `verify`, and its own engines; the gate there compares its estimates with the imports that the Spark left under `platforms/spark-ecf8/` of the stimulus of the pair.
8. **Both suites are owed.** The gate named `scripts/run_tests.py` and 36 files with other bytes than at the last pass of the demonstration suite on the host, on 2026-12-09, and ran neither. The plan runs the suites when a stage ends, and W3 ends with I-11.

<a id="followed-up-with-i-11"></a>

**Followed up with the patch of I-11 (2026-12-12), on a development host: nothing below is a run of the Framework.** The owner asked that the open items which would trouble the collection be addressed with that step, and said of the rest: the items he had not commented on are open to him, provided they work and the results are comparable with those of DeepSig-OCUDU where the two overlap. That sentence is recorded here as it was given. It is taken as the confirmation of the readings of the card that the acceptance had left as "decided with the step, to confirm", the noise floor of the unity proof and the separate run of the timed runner among them, on that condition, and of nothing beyond them.

- **Item 1, the reading of the filters at the pin.** `scripts/framework_filter_reading.py` writes the arithmetic of `free_energy_filter` and of `weighted_threshold_filter` again in NumPy, from their source at the pin and with the configurations of its fixtures, and applies it to the least squares of a synthetic channel on the comb of `ota_100mhz`: 1,638 pilots at 60 kHz, a direct path and six scatterers within 60 ns. Both filters transform the comb, padded to 2,048 points, to the delay domain and keep what they take for the channel. A comb of 1,638 pilots in a transform of 2,048 is a truncated spectrum, so a path is no single delay there, and what a filter removes of its leakage is an error that does not fall with the noise: about 31 dB under the channel for `free_energy_filter` and about 29 dB for `weighted_threshold_filter`. The least squares of a pilot lies 3 dB under the noise of a data element, so at 30 dB it lies 33.0 dB under the channel, below both floors.

  | Noise level | Least squares | `free_energy_filter` | `weighted_threshold_filter` |
  |---|---|---|---|
  | 10 dB | 13.0 | 24.1, 11.0 dB under the least squares | 23.2, 10.1 dB under |
  | 20 dB | 23.0 | 29.1, 6.1 dB under | 27.5, 4.5 dB under |
  | 25 dB | 28.0 | 30.5, 2.5 dB under | 28.4, 0.4 dB under |
  | 30 dB | 33.0 | 31.1, 1.9 dB above | 28.7, 4.3 dB above |
  | Recorded by I-10 at 30 dB, pair | 33.0 | 31.4, 1.6 dB above | 29.2, 3.8 dB above |

  All figures in dB under the power of the channel. **This is a reading on a synthetic channel and no measurement**, and it grades nothing. It gives the figures of finding 5 at 30 dB within half a decibel, which says that the port runs the filters as the pin wrote them and that finding 5 is the floor of a delay-domain filter at high SNR, with fixture configurations, and no fault of a lowering. It predicts that the direction of finding 5 turns below about 25 dB: at the lower noise levels of the research set the filtered estimate of the Framework should lie under its least squares, by more than the executed estimate of DeepSig-OCUDU does. The run that measures it is the one of item 2.
- **Item 2, the owed run, as a command.** On the Spark, in `isac`, with the kept job of I-06 on disk, first on the first 96 opportunities of one validation capture and then on the whole of it:

  ```
  python scripts/framework_replay.py research --limit 96 \
      --capture results/runs/i06-matrix-dc4bc8fc82e64f67/ota_100mhz/records/validation-00 \
      --output results/runs/i10-research-check
  ```

  It accepts nothing and holds the host under rule G5. The command `research` has no unit case and was run by nobody, so its first run may end in a fault of its own code: its log is what is sent back then, and no cause is guessed. It is made before the rehearsal of I-15, so that the rows of F9 are formed by noise level before the protocol is frozen. **Made on 2026-12-12**, at this command: [the run on a kept capture](#the-run-on-a-kept-capture). Its comparison of the estimates is whole and measures the reading of item 1 at 10 and at 20 dB, and its part of the frozen chain ended in a fault of its own code, as this item said it might.
- **Item 4, the count `late`.** `framework_pusch.read_calls` takes a lateness threshold in nanoseconds, `late_ns`. With it the reduction holds, beside the count of the runner, the calls whose start lies more than the threshold behind their release, the first of them, and the lateness of every call as a distribution. Without it the reduction is the one that this step accepted, key for key, and the runner is not rebuilt: no file of the copy changes and `make framework-env` is not needed again. The unit vectors use 1,000 ns: the twenty calls of the Spark, 21 to 61 ns behind their release, are not late under it, and a call that was held back by 17.9 us, the largest lateness that the paced plan of the staged harness saw, is. **The value that a cell reads is declared by I-13** and is recorded with the row.
- **Workload (b), superseded on the same day.** This list first held that (b) stays planned until I-15 strikes it, since a file of the pinned tree would have to be edited to decode the grant of the study through the C++ pipeline. The owner then asked that the CRC failures of the timed run be fixed, and the cause was read at the pin: no file of the pin needs an edit. [The grant of the study on the pipeline of the pin](#the-grant-of-the-study-on-the-pipeline) holds the cause, the engine and the run. Items 5 to 8 stand as they are.

<a id="what-the-paper-can-state"></a>

## On the station (2026-12-12)

The card of the step places this receiver on both platforms. On the GB300 station `make framework-env` passed, and `python scripts/framework_replay.py verify` did not: the copy is the pin, the container reads the GPU, and the pin's own fixtures fail where they build an engine, because TensorRT 10.12 of the pin refuses a GPU of compute capability 10.3. The unity vector, the control against O2 and `make framework-timed` were therefore not run there, and no file of this step was changed for it. [The page of the station](../integration/STATION.md#the-framework-on-the-station) holds the logs, the versions and the notes for NVIDIA, and [the plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-10) the decision of the owner: this step is accepted on the Spark, the paper reports the Framework there, and its cells on the station are blocked cells.

## What the paper can state

- **As method, now.** A second receiver is tested from one stimulus: the grid that DeepSig-OCUDU received for an opportunity, in half precision, is handed to the receiver of the pinned Aerial Framework, v0.1.0, built unmodified in its own container, with the receiver parameters of the same grant. Its channel estimator and inner receiver are called by a tap that is lowered by the Framework's own route into one TensorRT engine for each uplink slot number of a frame, and its matched filter and filtered estimate are imported as the observation record that the sensing core reads. The port is controlled before anything is compared: for a unity channel with a declared noise floor the Framework returns the original transport block through every engine, and on a replayed pair its matched filter equals the pilot least squares of DeepSig-OCUDU, after one declared real factor, to 70.7 dB. The replay is untimed.
- **As a fact of the two stacks, now.** They differ in amplitude by one real factor, the DM-RS boost of the grant over the normalization of the Framework's matched filter, 0.99881. The Framework's inner receiver returns no estimate, takes the slot number as a constant of an engine, and forms the regularizer of its noise covariance in half precision.
- **As a fact of the Framework's filters, with its limits.** On 96 opportunities of one validation capture at `ota_100mhz`, its filtered estimate lies 11 dB under its own least squares against the stored channel at 10 dB and 6 to 7 dB under at 20 dB, with either filter of the pin in the configuration of its fixtures, and above it at 30 dB on the pair of I-02. Stated with those counts until the collection forms the rows by level.
- **On the research set, once its rows are formed and the protocol is frozen.** What the frozen chain detects on the estimates of each receiver, and under each channel filter of the Framework. How far each executed estimate lies from the stored channel by noise level, and whether the direction of finding 5 holds there.
- **Not stated.** That one receiver or one filter is better: nothing is graded between them, and two receivers are not expected to decide alike. A latency, a deadline or a slot timing of the Framework from the replay. A service time from the run of the timed runner, which is twenty calls of a gate and no cell. Anything of the Framework's real-time pipeline, of its driver, of its task scheduler, of a fronthaul or of an emulator, none of which executes. That the Framework's C++ pipeline decodes the grant of this study as the pin ships it: it does not, and it does with an engine whose soft bits are filled up with zeros to the layout that the module of the pin declares, which the paper names where it reports a cell of that workload. What the frozen chain detects on the Framework's estimates: no run has formed those rows. Anything on the station, or over the air.

## Readings of the card, to confirm

**Not confirmed with the acceptance of 2026-12-12.** The step was accepted on its gate. The agent asked for a word on the first of these with the third patch and on the second with the fifth, the owner ran the gate and then the timed runner, and a request for an acceptance is no confirmation: they stay open until the freeze of I-15.

1. **The proof of a vector through the engines is taken with a noise floor.** The card says that for the unity channel the Framework's receiver returns the original transport block. Without noise it does not, through its engines, on the device: 0 of 6, and 846,432 of 943,488 soft bits that are no numbers. The NumPy reference receiver of the pin decodes those grids. The gate grades the unity channel with independent noise on every antenna at 30 dB, from a declared seed, and states the result without noise in a note. The other way to keep the card to its letter is a regularizer above the smallest half-precision value in the receiver parameters of the stimulus, which departs from the fixture of the pin.
2. **The gate of the timed runner is a run of its own.** The card lists it under the step, in an order, and accepts the untimed part without it. `make accept-i10` records the runner as not launched, and `make framework-timed` is made before I-13 is given out and again on the station.
3. **The gate reads the tests of the pin by the record of `verify`** and does not run them: the record is held to the build by the hash of the plugin library.
4. **The quick check runs the cases of the gate and keeps going,** where the lean gate says that a quick check closes the smallest launch of a step.
5. **The counterpart of the smoke set is the least squares of the same grids,** formed offline by the arithmetic of the observer: the smoke set of I-02 was traced and never replayed through DeepSig-OCUDU.
6. **The channel filters run with the configurations of the fixtures of the pin,** and the fourth filter of the pin, which needs a trained configuration, is no entry.
7. **The amplitude factor is declared and divided out by the importer,** and the control reports what it measures after it.
8. **Four station cells were added to the draft of the cell list,** which holds 211 cells, and family F9 varies `placement` beside `host`.

## What a development host could not show

The stimulus, the importer, the comparison, the checkers and the paced loop of the runner are shown by the unit modules of the step. The receiver parameters were shown by a decode: the NumPy reference receiver of the pin returned the transport block of a unity stimulus. Nothing of the tap, of the lowering, of the container or of the C++ runner ran before the step was delivered: no development host holds JAX with CUDA, MLIR-TensorRT or a GPU. The first build on the Spark showed that the toolchain of the pin builds and lowers for the GB10, by its own tests.

After the first quick check on the Spark the tap was run on a development host as far as that goes: without lowering, on CPU JAX at the version of the pin, with stand-ins for the three TensorRT plugins, the DM-RS from the NumPy generator of the pin, the FFT of JAX, and a Cholesky inverse in single precision, on the unity stimulus that the Spark exported and on the one with the noise floor. That run reproduced the fault of the first lowering at its line, and after the correction showed: the shapes of the six outputs, the matched filter within the tolerance of the control of the least squares of the same grid under each filter, the filtered estimate equal to the matched filter under `identity_filter`, the decode of the soft bits by the NumPy outer receiver on all six slot indices, and that the tap and the receiver trace under `jax.jit` with static arguments and export. It cannot show the plugins, the lowering, an engine, or how far an engine lies from its reference.

After the second quick check the two commands of the adapter, `lower` and `replay`, were run on a development host, each in a process of its own, on the two unity stimuli that the Spark exported and on a fabricated pair: with the same stand-ins for the plugins, a stand-in for `ran.mlir_trt_wrapper` whose compile step leaves the executable file, and a stand-in package for the bindings of MLIR-TensorRT that refuses to import before the package `ran`, as the bindings of the pin do, and whose runtime has the calls that `ran/mlir_trt_wrapper/execute.py` makes. That run reproduced the fault of the first replay at its line, and after the correction ran the replay to its end: every line and file of a replay, the session of the adapter against those calls, the decode on six of six slot indices with the noise floor, the lines without noise as strict JSON with their count of soft bits that are not finite, and the importer and the comparison of the repository on what the replay wrote. It shows the code of the adapter around the runtime, and nothing of the runtime itself: whether a session of the real runtime runs an engine that was read from its file is shown on the Spark. That stand-in was written from a docstring of the pin and held `Executable.from_bytes`, so the rehearsal passed where the Spark then failed; it is now written from the type stubs of the wheels of the pin, and with them it fails the adapter of that day at the same name.
