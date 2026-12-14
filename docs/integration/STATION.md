# The station: what the GB300 showed

The second evaluation platform of [the workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md) is a GB300 station, `ai-ran-foundry`. This page holds what was found on it on 2026-12-12 (UTC), when [implementation index I-12](../dev/DEVELOPMENT_INFOCOM_WS.md#i-12) carried the accepted builds to it: the platform as it was read, what it needed before a build, what runs there, and what does not. The last part is written to be taken to NVIDIA: the pinned Aerial Framework builds on this host and cannot build an engine on its GPU.

Everything here was read from a log or a record of that day. Nothing is graded, and where a cause was not read the page says so.

## The platform

| | Station, `ai-ran-foundry` | Reference host, `spark-ecf8` |
|---|---|---|
| Model | `XpertStation WS300 - Station GB300` | `NVIDIA_DGX_Spark` |
| GPU | NVIDIA GB300, compute capability 10.3, 256,703 MiB, MIG capable and disabled | NVIDIA GB10, compute capability 12.1, not MIG capable |
| CPUs | 72, aarch64 | 20, aarch64 |
| System | Ubuntu 24.04.4 LTS, kernel `6.17.0-1018-nvidia-64k`, pages of 64 KiB | Ubuntu 24.04.5 LTS, kernel `7.0.0-1025-nvidia` |
| Driver | 595.58.03 | 580.178.04 |
| CUDA toolkit | 13.2.51, under `/usr/local/cuda-13.2` | 13.5.37 |
| Compilers | GCC 13.3.0, CMake 3.28 | As recorded with Sprint 1.1 |
| TensorRT of the sensing core | 11.5.0.63, the wheel in `isac`: no system package | 11.5.0.63, system packages |
| Containers | Docker with the runtime `nvidia` and CDI devices; the GPU is listed inside a container | The same route, as I-10 used it |

The record of the comparison is `host_chain.json` of the accepted chain, [whose page](../interfaces/HOST_CHAIN.md#accepted-run) holds the tables.

## What the host needed before a build

The image of the reference host ships these and that of the station does not. None is a change of this repository.

| Needed | Why, as a log showed it |
|---|---|
| `pkg-config`, from the package manager | The configure step of the pinned receiver stops in its `FindROHC.cmake` at `Could NOT find PkgConfig`. `scripts/install_native_deps.sh` leaves the compiler, CMake and pkg-config to the host |
| `python3-dev`, from the package manager | The configure step of the sensing core stops at `Could NOT find Python (missing: Python_INCLUDE_DIRS Development.Module)`: its binding needs the headers of the interpreter |
| `make native-deps`, once by hand | The five development libraries of the receiver; it asks for a password |
| `make core-env-tensorrt` | The TensorRT wheel for CUDA 13 and the headers of its release, since the host has no package installation of TensorRT |
| Two links under `/home/cuda-isac` | The records that the reference host hands on name its checkout by absolute path, under its present name and the one before it was renamed. The first gate of the chain prints both lines |
| An identity for git, and a way to push | The engines of the station are committed there |
| `docker login nvcr.io` | Made before the image of the Framework was built; whether the build needs it was not tested |

## What runs there

Every gate of [the short chain](../interfaces/HOST_CHAIN.md) passed, and `make accept-i12` accepted the build at commit `1f2c7ab`.

- **The receiver of the pin and the patched receiver** build in about four minutes each, with `-mcpu=neoverse-v2` and the CUDA architecture 103, and decode every grid of the reference pair on the host path and on the resident CUDA path.
- **The sensing core** builds with its CUDA device and TensorRT 11.5.0.63, runs its unit cases on the device, and builds its engines there: that of Sprint 3.5 and the deployed chain of I-06 at both cells.
- **MPS** starts in its default state and serves the receiver and the sensor as two clients; the control daemon ends cleanly.
- **The DU and the gNB of record** schedule, decode and export at both cells, with the sensor beside them and every sharing entry of I-05 that the driver of I-11 launches: 31 of 31 cases and 147 of 147 checks.
- **The Python environment** holds the versions of the reference host, 80 packages in common with none that differs, and the check of Sionna and Sionna RT on the GPU passes. No channel was traced there.
- **The frozen artifacts** of Sprint 3.5, of I-06 and of I-06.5 decide on the replay of the station as on the reference host: within 8e-6 on equal bytes, and within the declared tolerances on the windows that the receiver of the station formed.

Not run there on that day: either suite, a GPU instance, and the cells of I-13. [The two states of the station](#the-two-states-of-the-station) says how those cells are run.

<a id="the-two-states-of-the-station"></a>

## The two states of the station

Written on 2026-12-12 with the build of [I-13](../dev/DEVELOPMENT_INFOCOM_WS.md#i-13), from the preflight of that day and from the tree, and run on the station on the same day: [what the station showed](#what-the-station-showed-of-its-two-states).

The cells of family F11 need the GPU in two states. With MIG off the receiver and the sensor share the full device, under MPS and outside every daemon. With MIG on each runs in a GPU instance of its own. The preflight read the GPU as MIG capable and disabled, and the profile `3g.126gb` with two instances: the study of I-13 declares those two, the receiver in device 0 and the sensor in device 1 of `nvidia-smi -L`.

**The state is changed by the administrator of the station**, with no client on the GPU, and no tool of the tree changes it. (Since I-16, 2026-12-13: where the owner starts the collection of the station with `make collect`, that call runs the same commands between its two sessions, with sudo without a prompt, and records each change with what every command answered: [one command for a host](../interfaces/WS_COLLECTION.md#one-command-for-a-host). `scripts/run_m3.py` still changes none. On 2026-12-13 it did so for the first time, in the collection: MIG was enabled with the two instances of the declared layout at 21:32 UTC and disabled again at 21:54 UTC, with every command at the status 0, and the station was left with MIG off, the state in which the call had found it: [the accepted run](../interfaces/WS_COLLECTION.md#the-accepted-run).) `python scripts/run_m3.py layout` prints the commands, which are those of the study record:

| To | Commands |
|---|---|
| MIG on, with the declared layout | `make mps-stop`, `sudo nvidia-smi -i 0 -mig 1`, `sudo nvidia-smi mig -i 0 -cgi 3g.126gb,3g.126gb -C`, `nvidia-smi -L` |
| MIG off | `sudo nvidia-smi mig -i 0 -dci`, `sudo nvidia-smi mig -i 0 -dgi`, `sudo nvidia-smi -i 0 -mig 0`, `nvidia-smi -L` |

It is a host change under rule G7. Its record is what the sessions of I-13 keep: the inventory of every call, as `nvidia-smi` answered, and the host state where `scripts/host_state.py` reads it. Each state is one session with the DSP-only control of each of its cells, and nothing is compared across the change without those controls. A mode that is pending, enabled and not yet in force, is a problem of the inventory, and a session refuses it.

<a id="what-the-station-showed-of-its-two-states"></a>

**What the station showed of its two states (2026-12-12).** Read on the day of the acceptance of I-13, by the owner as the administrator and by the tools of that step as a user. [The page of the step](../interfaces/MIG_BRIDGE.md#accepted-run) holds the run.

| Asked | Answer of the station |
|---|---|
| `sudo nvidia-smi -i 0 -mig 1`, with no client on the GPU | `Enabled MIG Mode for GPU 00000009:06:00.0`, at once and with no pending state |
| `sudo nvidia-smi mig -i 0 -cgi 3g.126gb,3g.126gb -C` | Two GPU instances of the profile 9, with the identifiers 2 and 1 in the order of their creation, each with the compute instance 0. `nvidia-smi -L` lists the GPU instance 1 as device 0 and the GPU instance 2 as device 1 |
| The size of an instance | 126976 MiB and 72 multiprocessors each, at the placements 0:4 and 4:4. The full device holds 256703 MiB, and a process on it sees 152 multiprocessors |
| `nvidia-smi -q` as a user | Each device as a block `MIG Device` under its GPU, with its GPU instance, its compute instance, its multiprocessors and its memory |
| `nvidia-smi mig -lgi` and `-lci` as a user | `Insufficient Permissions`, status 4. The administrator reads both tables |
| The identifier of the device of a process in an instance, from the CUDA runtime | The UUID of the parent GPU. It names no instance |
| The process table of the driver, as a user | A process under the GPU instance and the compute instance it runs in |
| TensorRT of the sensing core in an instance | The engine of each of two artifacts builds and loads there |
| The cells of family F11 | 15 with MIG off and 9 with MIG on, each executed |

`python scripts/run_m3.py inventory` shows in seconds which state the station is in and from where each fact was read. The MIG User Guide of NVIDIA says of the GPUs from the Hopper generation on that neither the mode nor an instance outlasts a restart of the system, which was not tried here.

**The station was left with MIG enabled at that acceptance**, with the two instances of the declared layout. What needs the full device runs behind the commands that return the station to MIG off, in the first table of this part: the short chain of I-12, a session of I-13 with MIG off, and the Framework's container.

<a id="the-framework-on-the-station"></a>

## The Framework on the station

The pin is the one of I-10, Aerial Framework at the commit that `ext/lock.json` names, built unmodified but for the recorded patch `c8fb329e57336678` in a copy of its tree, in the container of its own Dockerfile. On the reference host this route is accepted.

**What passed.** `make framework-env`: the copy of the tree with its large-file objects, the image `isac-ws-aerial-framework:ec862e6dc4a8`, the configure step, and the builds `build-untimed`, `build-timed` and `build-runner`, each with status 0. The kernel of 64 KiB pages and the arm64 base are no obstacle to the build. `python scripts/framework_replay.py verify` then found the 836 files of the pin in the copy byte for byte, read `NVIDIA GB300 (compute capability 10.3)` from inside the container, and loaded the plugin library of the pin, `libran_trt_plugin.so`.

**What failed.** The pin's own fixtures, at the first engine they build:

| Target of the pin | Result |
|---|---|
| `py_ran_test_channel_estimation_fixture` | 1 failed in 179 s: `RuntimeError: Failed to build TensorRT engine`, `src/ran/trt_plugins/dmrs/dmrs_trt_plugin.py:312` |
| `py_ran_test_pusch_inner_receiver_fixture` | 1 failed in 170 s, at the same line |
| `pusch_tests` | `ran_build_setup` and `ran_sync_env_python` passed, test 45 failed on the fixture above |

The line of TensorRT above the Python error, in `own-py_ran_test_channel_estimation_fixture.log`:

```
[TRT] [E] IBuilder::buildSerializedNetwork: Error Code 9: API Usage Error
(Target GPU SM 103 is not supported by this TensorRT release.)
```

The engine is that of the DM-RS plugin: one plugin layer, an input of two integers, two outputs. The builder refuses the device before the network matters.

**The versions.** `scripts/setup_python_env.py` of the pin fixes them, at its lines 59 to 66: MLIR-TensorRT `0.4.2.dev20251112`, CUDA 12.9, TensorRT 10.12, the wheels `+cuda12.trt1012`, from the releases of `NVIDIA/TensorRT-Incubator`. The log of the fixture prints the same three. JAX in the same environment does not refuse the device: XLA warns `Unknown compute capability 10.3. Defaulting to telling LLVM that we're compiling for sm_101` and goes on.

**Reproduced outside the container.** A network of one identity layer, built by the Python API in a new environment on the station:

| Wheel | Result on the GB300 |
|---|---|
| `tensorrt-cu12` 10.12.0.36 | Refused, with the same message |
| `tensorrt-cu13` 10.13.3.9.post1 | Accepted |
| `tensorrt-cu12` 10.13.3.9, 10.14.1.48, 10.15.1.29 and 10.16.1.11 | Not tested: pip could not install them on this host, `metadata-generation-failed` in `tensorrt_cu12_libs`. The cause below that line was not read |
| `tensorrt-cu13` 11.5.0.63 | Accepted: it is the wheel of the sensing core, which built every engine of the chain |

**What the releases of MLIR-TensorRT offer for arm64**, read from the release list on the same day: the releases `0.4.6.dev20260130`, `0.4.7.dev20260218` and `0.4.9.dev20260218` each hold wheels of the compiler, of the runtime and of the JAX package for two pairs and no other, `cuda12.trt1012` and `cuda13.trt1013`. The release `mlir-tensorrt-v0.4.9` lists no file that is not a wheel, and the pin downloads a compiler tarball beside its wheels.

**The reading.** No setting of this repository makes the pin run its engines on this GPU. The release of TensorRT that the pin fixes does not support the device, no build of MLIR-TensorRT for CUDA 12 names a newer one, and the one other pair that is published, CUDA 13 with TensorRT 10.13, is another CUDA major than the image, the JAX stack, the plugin library and the C++ pipeline of the pin are built for, behind a release of MLIR-TensorRT three months newer than the one the pin was written against. That is a port of the pin and no patch of this study, and a Framework so changed would be another receiver than the one that the reference host ran. It was not attempted.

**Decided by the owner on 2026-12-12.** No pin of the official distribution is changed for the workshop paper. The Framework is a commercial validation platform, and the paper keeps to what it supports today: its receiver is reported on the reference host, where I-10 and the timed runner are accepted, and every cell that places it on the station is a blocked cell with the message above. [The plan](../dev/DEVELOPMENT_INFOCOM_WS.md#choose-a-step) says which cells those are.

## Notes for NVIDIA

What is asked, in the order in which an answer would change the work:

1. **Is there a release, a branch or a build of Aerial Framework that is supported on a GB300 station**, that is, on a GPU of compute capability 10.3? The public documentation of the Framework that was read on this day, version 0.1.0-rc.6, names CUDA 12.9 and a GPU of compute capability 8 or higher, and names no TensorRT version and no Blackwell platform.
2. **Is CUDA 13 with TensorRT 10.13 the intended route for this GPU?** It is the one pair beside the pin's that MLIR-TensorRT publishes, and TensorRT 10.13.3.9 for CUDA 13 accepts the device. If it is: which commit of the Framework is built for it, and does its container move to CUDA 13 with it?
3. **Which release of TensorRT is the first that supports SM 103**, and is there one for CUDA 12 on arm64? On this host no `tensorrt-cu12` wheel above 10.12 installs.
4. **Does a release of MLIR-TensorRT above 0.4.2 still publish the compiler tarball** that `setup_python_env.py` downloads, for arm64? The newest release lists wheels alone.
5. **Is the fallback of XLA to `sm_101` on compute capability 10.3 a supported configuration of the Framework's JAX stage**, or a coincidence that it runs?
6. **MIG.** The study times a receiver and a sensor in two GPU instances of this station. Is the Framework's PUSCH pipeline supported inside a MIG instance, and under MPS beside a second client, once it builds its engines there?

What can be handed over with the question: the five logs of `build/aerial-framework/ec862e6dc4a8/logs` that the build wrote and the three of the failed targets, `build.json` of the environment, the one-layer probe with its four results, and the record of the host from `host_chain.json`. What the Framework's own build showed in passing may be of use to its maintainers: the image, the configure step and every build of the pin pass on this platform as they are, and the first thing that fails is an engine.

## What it changes in the paper

| Before, decided on 2026-12-10 | Since 2026-12-12 |
|---|---|
| The Framework's receiver runs on both platforms, and the platform is one factor of family F9 | Its rows are formed on the reference host. The pair of the two platforms is a blocked cell |
| On the station each cell of family F11 is launched for both receivers, with MIG off and on | Launched for DeepSig-OCUDU. The cells of the Framework's pipeline are blocked cells |
| The collection replays `ws_pusch_100` through the Framework on both platforms | On the reference host alone |

Nothing that is accepted is taken back: the parity of the two receivers, the engines of the tap, the timed runner and the grant of the study on the pipeline are those of the reference host. The comparison of the two receivers stays a comparison on one platform, which is what family F9 pairs.

## Not known

- Whether a Framework built for CUDA 13 passes its own fixtures on this GPU. Nothing of it was built.
- Why the wheels of `tensorrt-cu12` above 10.12 do not install on this host.
- Whether the plugin library of the pin, compiled against the headers of TensorRT 10.12, loads into a later release.
- Whether the image of the Framework can be built on this host without a login at the registry.
- How the estimates of the two hosts differ on one entry, element by element: the scores of the copied artifacts show that they differ, most on one window of `demo_20mhz`, and the estimates were not laid side by side.
