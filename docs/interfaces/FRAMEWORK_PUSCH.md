# The Framework's receiver on the same grids (I-10)

Implementation index I-10 of [the plan of the workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-10), selector `framework_pusch`: of [S10.2](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s10-2) the stimulus and the mapping of the estimate to the observation record, with the pipeline fed at its input, and [S10.3](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s10-3) on those records. **Built on 2026-12-11, not yet accepted.** The step is accepted by `make accept-i10` on the Spark, as a build acceptance with the label `functional`.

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

Two workloads. (a) The reference vector of the pin, read by the helper of its benchmark: required. (b) The grant of the study, with one pipeline object for each uplink slot index, each constructed with `RAN_TRT_ENGINE_PATH` set to the engine file of its slot: not assumed. The inner-receiver module of the pin declares its soft bits as 13 data symbols of 8 bits, and an engine of the grant of the study returns 12 data symbols of 4 bits: whether the module carries that engine is shown by a decode and by nothing else, and the gate records it as passed or failed.

The run of workload (a) beside the sensor under MPS is not made by this gate: the compose file of the pin shares neither the IPC namespace of the host nor a pipe directory of MPS, and the launcher of I-13 starts the container with both. The gate records it as not run.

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

## What a development host could not show

The stimulus, the importer, the comparison, the checkers and the paced loop of the runner are shown by the unit modules of the step. The receiver parameters were shown by a decode: the NumPy reference receiver of the pin returned the transport block of a unity stimulus. Nothing of the tap, of the lowering, of the container or of the C++ runner ran before the step was delivered: no development host holds JAX with CUDA, MLIR-TensorRT or a GPU. The first build on the Spark showed that the toolchain of the pin builds and lowers for the GB10, by its own tests.

After the first quick check on the Spark the tap was run on a development host as far as that goes: without lowering, on CPU JAX at the version of the pin, with stand-ins for the three TensorRT plugins, the DM-RS from the NumPy generator of the pin, the FFT of JAX, and a Cholesky inverse in single precision, on the unity stimulus that the Spark exported and on the one with the noise floor. That run reproduced the fault of the first lowering at its line, and after the correction showed: the shapes of the six outputs, the matched filter within the tolerance of the control of the least squares of the same grid under each filter, the filtered estimate equal to the matched filter under `identity_filter`, the decode of the soft bits by the NumPy outer receiver on all six slot indices, and that the tap and the receiver trace under `jax.jit` with static arguments and export. It cannot show the plugins, the lowering, an engine, or how far an engine lies from its reference.

After the second quick check the two commands of the adapter, `lower` and `replay`, were run on a development host, each in a process of its own, on the two unity stimuli that the Spark exported and on a fabricated pair: with the same stand-ins for the plugins, a stand-in for `ran.mlir_trt_wrapper` whose compile step leaves the executable file, and a stand-in package for the bindings of MLIR-TensorRT that refuses to import before the package `ran`, as the bindings of the pin do, and whose runtime has the calls that `ran/mlir_trt_wrapper/execute.py` makes. That run reproduced the fault of the first replay at its line, and after the correction ran the replay to its end: every line and file of a replay, the session of the adapter against those calls, the decode on six of six slot indices with the noise floor, the lines without noise as strict JSON with their count of soft bits that are not finite, and the importer and the comparison of the repository on what the replay wrote. It shows the code of the adapter around the runtime, and nothing of the runtime itself: whether a session of the real runtime runs an engine that was read from its file is shown on the Spark. That stand-in was written from a docstring of the pin and held `Executable.from_bytes`, so the rehearsal passed where the Spark then failed; it is now written from the type stubs of the wheels of the pin, and with them it fails the adapter of that day at the same name.
