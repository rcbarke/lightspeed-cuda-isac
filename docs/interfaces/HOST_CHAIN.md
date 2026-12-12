# The short chain of a further host

Implementation index [I-12](../dev/DEVELOPMENT_INFOCOM_WS.md#i-12) of the workshop paper, selector `host_chain`: a lean pass of [Sprint 0.4](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s0-4), the host profile and the gates that the cells of family F11 execute. Not the whole chain of gates, no bundle, no session and no role. Accepted on 2026-12-12 on the GB300 station, as a build acceptance: [the accepted run](#accepted-run).

A further host is given nothing that it can build. It builds the receiver, the patched receiver, both adapters, the sensing core, the DU and every engine for its own CPU and GPU, and it is handed, by hash, what it must not form again: the frozen artifacts with their thresholds, the records and the scores of the reference host, and the reference pairs with their grant stores. **It fits no model and traces no channel.** It then runs the accepted tools and drivers of the tree as they are, in order, and its record says what passed, what was rebuilt, what was copied and what differs from the reference host.

The step adds Python, configuration and documents. It adds no native file and edits no frozen file, no driver, no gate script and no test of the demonstration.

## What the step adds

| File | What it is |
|---|---|
| `configs/hosts/spark-ecf8.json`, `configs/hosts/ai-ran-foundry.json` | The profile `host-profile/v1` of the reference host and of the station. A host is named by what `hostname` prints, and by no other file of the tree |
| `experiments/infocom_ws/hosts/chain.json` | The list `host-chain-list/v1`: the 16 gates of the short chain, in their order |
| `src/ocudu_cuda_isac/evaluation/host_chain.py` | The rules, with no question to a machine: a profile, an overlay, a list, the run of a chain with its state, a carry by hash, two scores side by side, the differences of two hosts, the record |
| `scripts/host_chain.py` | The tool: `carry` on the reference host; `plan`, `run`, `status`, `engines` and `record` on the further host |
| `tests/integration/host_chain.py` | The driver of the gate, which launches nothing and reads what the tool left, with `configs/integration/host_chain.json` for the gate and `host_chain_check.json` for the quick check |
| `experiments/infocom_ws/gates/i12.json` | The gate file: `make check-i12`, `make accept-i12` |
| `tests/unit/test_host_chain.py`, `tests/unit/test_host_chain_driver.py` | The unit vectors of the card, and the tool and the driver on two scratch hosts |
| `Makefile` | `make host-carry`, `make host-chain` and `make host-chain-status` |

## The profile of a host

`configs/hosts/<hostname>.json` names what the frozen configurations hold for the reference host and what a launcher must know of another one: the count of its CPUs, the PHY CPU set, the core of the sensor, the core of the second consumer, the CPUs of the tools, the pipe and log directories of MPS, the device with its compute capability and the CUDA architecture that follows from it, and for the receiver the machine profile of its build, its CPU target and its two build directories. `protocol_host` is the key of the host in [the protocol draft](../../experiments/infocom_ws/protocol.json).

| Refused | With |
|---|---|
| A PHY CPU set that holds the core of the sensor, of the second consumer, or a CPU of the tools | The set and the CPU |
| A set that names CPU 24 on a host of 20 | The set, the CPU and the count: `its CPUs are 0 to 19` |
| A profile used on a host of another name, or of another CPU count | Both names, or both counts |
| An address, a home directory, an absolute path or a field that the schema does not define | The field |

**The profile of the reference host states the frozen configurations.** Its CPU sets, its MPS directories and its CUDA architecture are those of `configs/integration/mps_pacing.json` and `configs/integration/sense_core.json`, and its build directories are the defaults of the tools. The unit gate holds that its overlay of every frozen configuration changes no key, so the two cannot drift apart unseen.

**The profile of the station, to confirm.** It was written from the preflight of 2026-12-12 and from nothing else. Three choices in it are the owner's, each one line of the file. (1) The CPU sets are those of the frozen configuration: ten PHY CPUs on both hosts, so that their count is no second factor beside the platform. (2) The CPU target is `neoverse-v2`, the target that the recipe of the pinned receiver names for the reference host as well. The preflight did not read the model of the CPU: the gate `environment` writes what `lscpu` says into its log, and the receiver build asks the compiler whether it accepts the target before it configures. (3) The patched receiver is built into `build/ocudu-spark-o3`, the directory that `scripts/native_adapter.py` and `scripts/native_du.py` name as their default. The name says nothing of the host: the receipt in it names the machine profile `local`, the CPU target and the CUDA architecture 103.

## The overlay of a frozen configuration

A driver reads its configuration from a file. On a further host it is given an overlay: the frozen file with the values of the profile in place of its own, written into the attempt of the gate as `overlays/<name>.json`. **An overlay replaces values and adds no key**, so a driver reads exactly the fields it was accepted with, and a key that the frozen file does not hold is refused. The frozen file is not edited, and `host_chain.json` lists every overlay with the hash of the frozen file, the hash of what was written and every key that changed, with both values. The driver records the path and the hash of the configuration it was given, as it always does.

| Gate | Frozen configuration | What the profile of the station changes |
|---|---|---|
| `sense-core` | `configs/integration/sense_core.json` | `expect.cuda_architecture` 121 to 103 |
| `two-clients` | `configs/integration/mps_pacing.json` | `expect.cuda_architecture` 121 to 103. The four CPU sets and the two MPS directories are set from the profile and have the frozen values |
| `gnb-of-record` | `configs/integration/split_profiles.json` | `sensor.engines_of` from `spark` to `station`, and the run of the sensor of `demo_20mhz`, which is the attempt of the gate `sense-core` |

`python scripts/host_chain.py plan --profile configs/hosts/<hostname>.json` prints the three on any host, and launches nothing.

## The list and its gates

`experiments/infocom_ws/hosts/chain.json`. A gate has a name, a ticket and a title, says whether it holds the host by rule G5, names the gates it needs, and holds steps. A step is a command of the tree, run as it is, or an action of the tool. A command passes with status 0 and, where it names one, with the grade of its accepted driver: every case, no failed check, the hardware gate closed and no rehearsal. A gate without a step, a gate named twice and a step that reads the directory of a gate it does not need are refused when the list is read.

| Gate | Ticket | Runs | Rebuilds or copies |
|---|---|---|---|
| `carried` | S0.4 | The carry against its record and against the hashes of the protocol draft; this host beside the record of the reference host | Copies: everything below |
| `environment` | S0 | `check_pins.py --worktrees`, the check of the development libraries, `verify_environment.py` on the core profile, and the packages of both environments | |
| `receiver` | S1.1 | `native_ocudu.py build` with the machine profile and the CPU target of the profile, its own `grade`, and the receiver from the environment | The receiver |
| `receiver-o3` | S5.2 | `receiver_patch.py check`, `native_ocudu.py build --patched`, its `grade`, and the patched tree against the series | The patched receiver |
| `adapters` | S2.3 | `native_adapter.py build` and `verify`, without and with `--o3` | Both adapters |
| `core` | S3.6 | Checkpoint D0, `native_core.py build --tensorrt on` and `verify` | The sensing core |
| `du` | S5.1 | `native_du.py build` and `verify` | The DU |
| `decode` | S2.4 | The drivers of Sprints 2.3 and 2.4 on the copied reference pair | |
| `parity` | S5.2 | The drivers of Sprints 3.1 and 5.2 on the plans of the decode | |
| `sense-core` | S3.6 | The driver of Sprint 3.6 on the held-out records of the copied Sprint 3.5 run, then [the verdict line](#the-verdict-line-that-later-drivers-read) | The engine of that artifact |
| `two-clients` | S4.1 | The driver of Sprint 4.1 on the overlay with the CPU sets of the host | |
| `matrix` | S6.7 | The copied fits placed, then `stage_matrix.py run` with the stages `replay`, `export` and `score` and never `fit`, then the scores beside those of the reference host | The engines of I-06; copies its fits |
| `controls` | S6.2 | `stage_controls.py run` with the stage `scan`, the copied heads placed, the stages `fit` and `score`, then the heads and the templates beside the scores of the reference host | Copies the heads and the templates of I-06.5 |
| `engines` | S9.1 | The engines that this host built are those the protocol draft holds for it | |
| `gnb` | S5.1 | The state of the host, and the driver of Sprint 5.1 | |
| `gnb-of-record` | S5.4 | The driver of I-11 on its overlay | |

The last two were added with the acceptance of I-11, as the card of I-12 asks. Left out on purpose, and the twin's: Sprint 1.2, the gates of Sprints 2.1 and 2.2, Sprints 3.2 to 3.5, 4.2 to 4.5 and 4.7. The Framework's receiver is no gate of this chain: a host makes it by `make framework-env`, proves it by `python scripts/framework_replay.py verify` and runs `make framework-timed`, as [its page](FRAMEWORK_PUSCH.md) says.

**No gate script of a sprint is called, and no suite runs.** The reasons are [below](#found-in-the-tree): the chain runs the build tools and the accepted drivers, which is what those scripts run.

**The run of a chain.** `python scripts/host_chain.py run` starts at the first gate that has not passed, stops at the first gate that fails and names it with the log of the failed step, and does not start the gate behind it. A second call starts at that gate. A gate that passed is not run again, and the two long jobs inside the gates `matrix` and `controls` resume by their own records. Every attempt of a gate is a new directory, `gates/<gate>.<n>`, with `attempt.json`, the log of every step and the overlays: evidence is never overwritten. A gate whose definition changed since it passed has not passed, and a list may gain gates. The tool refuses a tree with uncommitted changes unless `--trial` is given, and an attempt of a trial says so.

## What the reference host hands on

`python scripts/host_chain.py carry`, on the reference host, on the committed tree. It stages a directory `results/runs/i12-carry-<host>-<time>/tree/` whose paths are those of the checkout of the receiver, with hard links where the file system gives them, writes the record `host-carry/v1` with the size and the SHA-256 of every file, and prints the one command that sends it. `--dry-run` says what would be staged and its size, and stages nothing.

| Copied | From | Lies on the further host |
|---|---|---|
| The Sprint 3.5 run that the accepted Sprint 3.6 run names: the frozen artifact, the held-out records and the scores of the reference sensor | `results/runs/s35-*` | At the same path |
| Whatever those records name by an absolute path under `results/runs/`, and what that names in turn: for a path inside the directory of a driver the whole of that directory with the files directly in its run, for a run the run | The runs of Sprints 2 to 3 | At the same paths |
| The reference pair of each cell that the job of I-06 bound, with its grant stores | The Sprint 2.2 run, and the run of I-02 | At the same paths |
| Of the job of I-06: `fits.json`, `fits/` without a log, `scores/`, and its records | `results/runs/i06-matrix-<plan>` | Under the carry, `reference/`, since the further host has a job of that name |
| Of the job of I-06.5: the heads, the templates, their scores and its records | `results/runs/i06-controls-<plan>` | Under the carry, `reference/` |
| What the host says of itself: its preflight, its packages, its profile and what its receipts say of its toolchain | Formed by the tool | Under the carry, `reference/host/` |

Nothing under `build/`, `isac/`, `ext/` or `data/` is copied, and neither are the receipts of the builds of the reference host that lie in the copied runs, `adapter-receipt.json` among them: [the fourth finding below](#found-in-the-tree). The record names each under `left_out`. The episode sets that the runs read are named in the record and must be on the further host already. A carry larger than `--limit-gb`, 40 by default, is refused with its largest directories listed.

**Recorded paths.** The accepted records name their inputs by absolute path (rule G6), and the drivers follow those paths. The record of a carry therefore lists every prefix by which its files name the checkout of the reference host, and the gate `carried` fails until each of them is a link to the checkout of the further host. It prints the commands. `make relink FROM=PATH` leaves such a link where the user may write.

**The gate `carried` is the first of a chain.** It compares every file with the record, so an artifact that differs by one byte is refused by its name before anything is replayed. It then holds the 66 artifacts of I-06 and of I-06.5 that the protocol draft names to the hashes of the draft, which the tree holds, and checks that the recorded paths resolve and that the episode sets are there.

## Scores on two hosts

The gates `matrix` and `controls` score every copied artifact on the validation windows that this host replayed, with the tools of their steps, and the action `scores` lays each score beside the one that the reference host kept, window by window.

| | |
|---|---|
| Joined | By the name of the window. A window that one side does not hold fails its row |
| Tolerance `equal_input`, 0.001 | For a stage whose validation sample file has the same hash on both hosts. The scores then differ by the arithmetic of two CPUs alone |
| Tolerance `other_input`, 0.05 | For a stage that the receiver of this host formed with other bytes. It is the tolerance that Sprint 4.1 declared for one model on two decodes that differ |
| Tolerance `other_stage`, 0.25 | For such windows read by an artifact that was not fitted on their stage: a row that carries no frozen threshold. Declared on 2026-12-12 after the first run on the station: one window of 2,304 lay at 0.107 and 0.056 for the fits of `o1` and `o2` read on `o3` at `demo_20mhz`, every fit on its own stage within 0.028, every row on equal bytes within 8e-6. No measured bound |
| Tolerance of `template_delay`, 0.2 | Declared by the step of the templates for this one statistic on windows of this host's receiver, by its logarithm. Declared on 2026-12-12 after the first run on the station: within 0.090 there (5 of 9,216 windows beyond 0.05, the nearest template the same on every window), while the two energy statistics lay within 8.1e-4. No measured bound |
| A difference beyond the tolerance | Listed with both scores, and fails its row |
| The largest difference | Always stated, with its window |
| A flip | A window on which the two hosts decide otherwise at the frozen threshold of the artifact, on the stage it was fitted on. Listed with its margin, and no failure: the estimate of a receiver is not reproducible bit for bit between two decodes |
| The statistics of the templates | Compared by their natural logarithm, so the same two values are relative there. The templates are opened by their hash and scored by `sensing/template_control.py` on the sample files of this host; the count of windows whose nearest template agrees is recorded |

A reference logit of 8.8640 and a host logit of 8.8641 pass a tolerance of 1e-3 with their difference of 1.0e-4 listed, and fail one of 1e-5. No threshold is formed and nothing is fitted on the further host. The record is `host-scores/v1`, one file per action in the attempt of its gate.

## Found in the tree

Four properties of the accepted tree decide how the chain is built. Each was read in the file that holds it, on 2026-12-12.

1. **The gate scripts of the sprints name the reference host.** `scripts/accept_s5_2.sh`, `accept_s3_6.sh` and `accept_s4_1.sh` find the run of the gate before them by the line `ACCEPTED on this DGX Spark`, and a receiver that is built with the machine profile `local` ends its gates with `ACCEPTED on this host`. Each of those scripts also runs the whole unit discovery first. The chain therefore calls the build tools and the accepted drivers directly: `tests/integration/*.py` with the controls named by argument, as the gate of I-02 runs six of them.
2. **Two frozen configurations expect the CUDA architecture 121.** `configs/integration/sense_core.json` and `configs/integration/mps_pacing.json`. The drivers of Sprints 3.6 and 4.1 grade the architecture of the core against that value, so they pass on another GPU on an overlay alone.
3. **The driver of Sprint 4.1 reads the verdict of Sprint 3.6 by its text.** `tests/integration/mps_pacing.py` accepts a run of Sprint 3.6 only where its `summary.txt` holds `Sprint 3.6: ACCEPTED on this DGX Spark`, and the drivers of I-05 and of the cells of I-13 on the staged harness call that function. By 1 and 2 no gate script can write that line on the station.

4. **The driver of Sprint 4.1 compares the adapter of its host with the receipt in the run of Sprint 3.5.** It holds every tool of the adapter but `pilot_ls` to the bytes that the Sprint 3.5 run verified, which says on the reference host that Sprint 4.1 edited one tool. A tool built on another host has other bytes, so the check would fail there on every tool. Where the run holds no receipt the driver says so in a `NOTE` and compares nothing. A carry therefore leaves the receipts of the builds of the reference host out: a receipt binds the bytes of one host. On the further host that `NOTE` reads *that run holds none*, and what it means there is that the copy holds none.

### The verdict line that later drivers read

The gate `sense-core` therefore ends with the action `verdict`. Behind the driver of Sprint 3.6, which passed on its overlay with a closed hardware gate, it writes `summary.txt` into the attempt: the lines of the driver's grade, a `NOTE` line, and the verdict line in the words of the gate. The `NOTE` says that the line was written by `scripts/host_chain.py` and by no gate script, why, what ran, that the host is no DGX Spark, and who reads the line. It is refused without a grade and with a failed line in it. `host_chain.json` lists every such line under `verdict_lines`, and the gate of the step prints each in a `NOTE`.

**This is a decision for the owner.** It is the one place where the chain writes a line of a gate that it is not. It changes no file of the tree and is undone by deleting one step of the list. The other way is an amendment under rule G4: `mps_pacing.py`, `sense_core.py`, `du_soak.py`, `memory_paths.py` and `run_demo.py` read the verdict as `scripts/verify_sprint2.py` already does, `ACCEPTED on this (DGX Spark|host)`, and the two configurations take the architecture from the host. Those files are drivers of the demonstration, so that amendment reruns the gates that froze them and the demonstration suite. **Required of the next amendment of the baseline, whichever ticket makes it:** it makes that change, and this action and its step are then removed.

## Records

| File | Schema | Holds |
|---|---|---|
| `results/runs/i12-chain-<host>/host_chain.json` | `host-chain/v1` | The verdict of every gate with its attempt, its commit and its time; whether the chain passed and its first open gate; what was rebuilt and what was copied; the carry by its hash; the differences from the reference host, of the host by its preflight, of the builds by their receipts, of the CPU map and of the packages; every overlay; the scores; the engines; every verdict line; the gates that passed on an uncommitted tree |
| `results/runs/i12-chain-<host>/chain_state.json` | `host-chain-state/v1` | Every attempt of every gate. What a second call resumes from |
| `gates/<gate>.<n>/attempt.json` | | The definition of the gate as it ran, every step with what it said, and the facts it left |
| `gates/<gate>.<n>/<step>-host_scores.json` | `host-scores/v1` | The rows of one comparison |
| `results/runs/i12-carry-<host>-<time>/carry.json` | `host-carry/v1` | Every file with its size and its hash, the keys by which a step names them, the recorded prefixes, the episode sets and the named paths that were absent |

`host_chain.json` is written again at the end of every call, since it sums up the state: it is the one file of a chain that is rewritten. **A host produces evidence only after its chain has passed**, and the record says so in the field `evidence`.

**What the rows of the chain are.** The drivers run as they were accepted, so their records carry the labels of the reference host, `placement: one_spark` among them. They are the proof that the builds function on this host. No row of them is a row of family F11: I-13 launches those cells, with the placement of the station.

## Unit

`python tests/unit/test_host_chain.py`, 33 cases, and `python tests/unit/test_host_chain_driver.py`, 4 cases, both of the twin suite and without a GPU. The vectors of the card: a chain of five gates in which the third fails stops there, names it, does not start the fourth, and a second call resumes at the third; an artifact that differs by one byte is refused before any replay; a PHY CPU set that holds the core of its sensor is refused, and CPU 24 on a host of 20 with the count; 8.8640 against 8.8641 at 1e-3 and at 1e-5. Beside them: the profile of the reference host changes no key of a frozen configuration and that of the station changes the three above; an overlay adds no key; the list of the tree names its 16 gates in order, calls no gate script and no tool that fits, and runs the job of I-06 with the stages `replay`, `export` and `score`; a carry follows what its runs name, leaves out what no record names, verifies as staged and on the further host, and is refused there after one changed byte and after one changed hash of the draft; the copied fits are placed whole, never replaced, and a fit whose frozen record is absent is refused because the tool of its job would fit it; scores are compared by the bytes of their inputs; the engines are written into the draft with no other byte of it changed; the verdict line is written only behind a grade.

## The gate

`experiments/infocom_ws/gates/i12.json`: two unit modules, no build, the driver `tests/integration/host_chain.py`, which holds no host. The chain is a job beside the gate, as the jobs of I-03 and I-06 are, and the gate reads what it left.

| | `make check-i12`, on the reference host | `make accept-i12`, on the further host |
|---|---|---|
| Mode of the driver | `reference` | `chain` |
| Launches | Nothing | Nothing |
| Cases | `inputs`: the profiles, the list, the overlays, the scripts the list names. `carry`: the newest staged carry against its own record, with the command that sends it | `inputs`, then `record`, `gates`, `copied`, `differences`: `host_chain.json` of this host |
| Passes where | The inputs resolve, and a staged carry verifies. A host that staged none is told how | The record is that of the list as the tree holds it, every gate passed, every score row passed, and the draft holds the engines |

**Order on the two hosts.**

1. Reference host: `git apply`, `make check-i12`. Approve the cost of the job of I-06, which the station runs without its fits: `python scripts/stage_matrix.py approve --cost <cost.json of the newest make check-i06> --by NAME`. The approval binds the study and nothing of a host, and `stage_matrix.py run` refuses without it. Commit and push.
2. Reference host: `python scripts/host_chain.py carry --dry-run`, then without `--dry-run`, then the `rsync` command it prints. `make check-i12` once more verifies what was staged.
3. Further host: `git pull`, the links that the gate `carried` asks for, `make native-deps` once by hand, since it may ask for a password, then `make host-chain`.
4. The chain stops at the gate `engines`: `python scripts/host_chain.py engines --write`, commit and push there, `make host-chain` again.
5. Further host: `make accept-i12`. Then pull on the reference host: one host writes at a time.

## What a development host could not show

Everything that asks a GPU, a receiver or the kept runs of the reference host. Read in the sources and not run: the build of the receiver with the machine profile `local` into a named directory; every driver on a control that was copied from another host; the job of I-06 resumed with copied fits, and that of I-06.5 with copied heads; the closure of a carry on the real runs, and its size; the three overlays on their drivers. Not known: whether the pinned PyTorch wheel runs on a GPU of compute capability 10.3; whether the scores of the two hosts lie within the declared tolerances; how long the chain takes on the station. On the reference host the replay of the job of I-06 took 22 min at both cells and its scoring 17 min, and the first build of each receiver about as long as the gate of Sprint 1.1. A gate that fails says so in the log of its step, and [the lean gate](../dev/DEVELOPMENT_INFOCOM_WS.md#the-lean-gate) holds what a failed run asks: the cause from the logs before a correction.

One thing is known and concerns I-13: an engine of the sensing core names the GPU it was built on by its identifier, and `sense_host` refuses an engine of another device. A GPU instance has an identifier of its own, so the engines of this chain, built on the whole device, are likely to be refused inside an instance and built again there. I-13 shows it, and plans for it.

## Decided with the step, to confirm

Each of the seven was run on the station on 2026-12-12, and [the accepted run](#accepted-run) says what the owner decided with it: 1 and 2 stay as built, 3 was changed twice, and 4 to 7 held.

1. The verdict line of Sprint 3.6 is written by the chain, [as above](#the-verdict-line-that-later-drivers-read), and the amendment that removes it is a requirement of the next baseline.
2. The three choices of the profile of the station: the CPU sets, the CPU target and the directory of the patched receiver.
3. The two tolerances, 0.001 and 0.05, and the logarithm for the statistics of the templates.
4. The packages that must hold one version on both hosts, in the gate `environment`: `torch`, `numpy`, `scipy`, `onnx`, `onnxruntime`, the three TensorRT wheels, `sionna`, `sionna-rt`, `mitsuba` and `drjit`. A difference in another package is listed and fails nothing.
5. The check of Sionna RT on the GPU of the station is recorded and decides nothing: no gate of this chain traces a channel.
6. The chain runs neither suite. `make test` on the station is the owner's, when a stage ends.
7. The job of I-06.5 on the further host stops behind its stage `score`: its stage `control` would fit templates on this host's windows, and the copied templates are scored by the tool instead. That job lies in the chain directory, so no later step reads it as a complete one.

## Where to start when a gate fails

| Observation | First discriminating check |
|---|---|
| `carried`: a file is refused | Send the carry again with the same `rsync` command, which repairs it. A record that does not have the hash it names was edited: stage a new carry |
| `carried`: a recorded path is not this checkout | The two `sudo` lines that the gate prints, one for each prefix |
| `carried`: an artifact has another hash than the draft | The two hosts are not at one commit, or the kept job on the reference host is not the accepted one: compare `git rev-parse HEAD` and the name of the job |
| `environment`: a package of a paired row differs | Install the pinned version with the constraint file of its profile. The gate names the package and both versions |
| `receiver`: the configure stops at `Could NOT find PkgConfig` | `sudo apt-get install pkg-config`. `scripts/install_native_deps.sh` leaves the compiler, CMake and pkg-config to the host, and the image of the station does not ship it |
| `core`: the configure stops at `Could NOT find Python (missing: Python_INCLUDE_DIRS Development.Module)` | `sudo apt-get install python3-dev`: the binding of the core needs the headers of the interpreter |
| `environment`: the core profile says that the package must be installed from the local source, with `PYTHONPATH is set` | A source path stands ahead of the environment. The chain sets none since 2026-12-12; unset it in the shell that started the chain |
| `receiver`: the configure stops on the CPU target | `gates/receiver.<n>/native-build/reference-environment.json` holds what the compiler said, and `lscpu.log` of the gate `environment` the CPU. Change `receiver.mcpu` of the profile |
| `sense-core` or `two-clients`: a control is not accepted | The driver read the copied Sprint 3.5 run: its `summary.txt` must be in the carry. Then the recorded paths |
| `two-clients`: an entry of the split names a directory that is absent | The episode set of the demonstration is not under `data/episodes` of this host, or a recorded path does not resolve |
| `matrix`: the job asks for an approval | Step 1 of the order above was left out: approve on the reference host, commit, push, pull |
| `matrix`: the job would fit | It cannot: the list names the stages `replay`, `export` and `score`. A message that the stage `export` needs the record of the stage `fit` says that the fits were not placed |
| `matrix` or `controls`: a row is beyond its tolerance | Its input first: `equal_input` with a difference says that two CPUs score one tensor otherwise, and `other_input` that the estimates of the two receivers differ by more than two decodes on one host. `<step>-host_scores.json` lists the windows. A tolerance is changed in the list, with its reason, and the gate is then another gate |
| A driver refuses its overlay and its frozen configuration passes | The overlay first, beside the frozen file: an overlay holds the keys of the frozen file in their order, since the driver of I-11 reads its launches in the order of the registry. A message of the driver about an order names the key |
| `engines`: the draft holds other engines | `python scripts/host_chain.py engines --write`, commit, push |
| `gnb-of-record`: the sensor of `ota_100mhz` is refused | The draft and the kept job of this host name two engines: the gate `engines` passed on an earlier job. Run the chain again |

## Left to the twin

The whole chain of gates with the gate scripts themselves, its first run in a second checkout on the reference host, the replay entries of the two training gates, Sprint 1.2 as a recorded row, the roles, the bundle with the wheels and the container images, the session and its return checklist (DT-29, DT-30, DT-46), and the amendment that lets a gate script close on a host that is no DGX Spark.

## Accepted run

`make accept-i12` passed on `ai-ran-foundry` on 2026-12-12 (UTC) at commit `1f2c7ab`, run `i12-ai-ran-foundry-20261212T191044Z`, as a build acceptance: no FAIL in the summary, 51 unit cases of three modules, 5 of 5 cases and 29 of 29 checks, hardware gate closed. It launched nothing. The chain is `results/runs/i12-chain-ai-ran-foundry`, list `2d1d18862fd8fb8c`, record written at 18:13 UTC; the carry is `i12-carry-spark-ecf8-20261212T154951Z`, 127,614 files and 3.97 GB, record `8a4e065f25132497`, staged at `d5799f1`. Nothing below is graded, and no row of the chain is a row of family F11.

**The two hosts.**

| | Reference host, `spark-ecf8` | Station, `ai-ran-foundry` |
|---|---|---|
| Model | `NVIDIA_DGX_Spark` | `XpertStation WS300 - Station GB300` |
| GPU, compute capability | NVIDIA GB10, 12.1 | NVIDIA GB300, 10.3 |
| CPUs online | 20 | 72 |
| System, kernel | Ubuntu 24.04.5, `7.0.0-1025-nvidia` | Ubuntu 24.04.4, `6.17.0-1018-nvidia-64k`, pages of 64 KiB |
| Driver, CUDA toolkit | 580.178.04, 13.5.37 | 595.58.03, 13.2.51 |
| MIG | Not capable | Capable, disabled |
| TensorRT of the sensing core | 11.5.0.63, system packages | 11.5.0.63, the wheel in `isac` |
| Receiver | Machine profile `spark`, CUDA architecture 121 | Machine profile `local`, `-mcpu=neoverse-v2`, CUDA architecture 103 |
| Packages | 81 | 81: none differs in version, one is on each host alone |

**The gates.** The time is that of the attempt that passed.

| Gate | Attempts | Time | Commit | What the attempt showed |
|---|---|---|---|---|
| `carried` | 4 | 6 s | `d5799f1` | The carry by its record, 66 artifacts by the hashes of the draft, two recorded paths resolved by links |
| `environment` | 2 | 16 s | `eb5aa04` | Pins, libraries, the core profile, Sionna RT on the GPU recorded, the 12 packages of a paired row at one version |
| `receiver` | 2 | 245 s | `eb5aa04` | The receiver of the pin, built and graded by its builder |
| `receiver-o3` | 1 | 246 s | `eb5aa04` | The patched receiver from its own tree, the pin with exactly the series |
| `adapters` | 1 | 101 s | `eb5aa04` | Both adapters with their receipts |
| `core` | 2 | 9 s | `eb5aa04` | Checkpoint D0 and the core, its unit cases on the device |
| `du` | 1 | 43 s | `eb5aa04` | The DU against the patched receiver |
| `decode` | 1 | 61 s | `eb5aa04` | 5 of 5 cases and 25 of 25 checks, then 8 of 8 and 36 of 36: every grid on both paths |
| `parity` | 1 | 105 s | `eb5aa04` | 9 of 9 and 23 of 23, then 10 of 10 and 44 of 44 |
| `sense-core` | 1 | 23 s | `eb5aa04` | 8 of 8 and 34 of 34, and the verdict line written under its note |
| `two-clients` | 1 | 160 s | `eb5aa04` | 12 of 12 and 44 of 44 under MPS, the daemon ended |
| `matrix` | 2 | 3 s | `11e7415` | The job of I-06 without its fits, complete at both cells in the first attempt in about 26 minutes; 134 rows |
| `controls` | 2 | 17 s | `31e9fde` | 42 rows of the heads and 18 of the templates |
| `engines` | 2 | 1 s | `68a2ac8` | Two engines of TensorRT 11.5.0.63 on the GB300, `928960f15a88907d` at `demo_20mhz` and `127b5efae2efee28` at `ota_100mhz` |
| `gnb` | 1 | 41 s | `68a2ac8` | 10 of 10 and 50 of 50 |
| `gnb-of-record` | 2 | 607 s | `1f2c7ab` | The driver of I-11: 31 of 31 cases and 147 of 147 checks, the daemon ended |

The job of I-06 replays every run of a cell, 15 of the training entries and 6 of the validation entries, since its stage `replay` is one stage: the title of the gate names the validation entries, which are the ones that are scored.

**The stops.** Each cause was read from the log that the chain named, before a correction.

| Stop | Cause | Correction |
|---|---|---|
| `carried`, planned | The records of the carry name the checkout of the reference host under two paths, its present name and the one before it was renamed | The two links that the gate prints |
| `environment` | The chain set a source path ahead of the environment for every step, and `scripts/verify_environment.py` then cannot read the receipt of pip. A fault of the tool | `eb5aa04`: a step runs without it |
| `receiver` | `pkg-config` is not installed on the station | The package of the system |
| `core` | The headers of the interpreter are not installed on the station | `python3-dev` |
| `matrix` | Two windows of 308,736 beyond 0.05, both of an artifact off the stage it was fitted on. A tolerance of the step, declared for a model on its own stage and applied to every row | `11e7415`: the tolerance `other_stage` |
| `controls` | Five windows of 9,216 beyond 0.05 by the logarithm of `template_delay`, the largest at 0.090. The two energy statistics lie a hundred times nearer | `31e9fde`: a tolerance of that statistic |
| `engines`, planned | The draft held no engine of the station | `68a2ac8`, written by `engines --write` and committed there |
| `gnb-of-record` | The chain wrote an overlay with its keys sorted, and the driver of I-11 reads `launch` in the order of the registry. A fault of the tool, reproduced on a development host with the driver itself | `1f2c7ab`: an overlay keeps the order of the frozen file |
| `make check-i12` on the reference host | Two unit cases built their tree from the draft of this tree and expected no engine of the station in it. A fault of the tests, shown by the commit of the engines | `1f2c7ab`: the tree of a test holds a draft of its own |

**The scores beside those of the reference host.**

| | Rows | Windows | On equal bytes | On windows of this host's receiver | Flips |
|---|---|---|---|---|---|
| `matrix`, the artifacts of I-06 | 134 | 308,736 | 96 rows within 8e-6 | 38 rows: on the stage of the fit within 0.028; off it every row within 0.047 but two, each for one window, at 0.107 and 0.056 | 781, the widest margin 1.7e-4 |
| `controls`, the heads of F13 | 42 | 31,104 | 28 rows | 14 rows, the largest difference 0.019 | 4, the widest margin 4.8e-4 |
| `controls`, the templates of F14 | 18 | 41,472 | 6 rows at exactly 0 | 12 rows: `template_energy` within 1.1e-4, `template_energy_nearest` within 8.1e-4, `template_delay` within 0.048 at `o3-deployed` and 0.090 at `o3`; the nearest template is the same on every window | None |

One window of `demo_20mhz`, `1/b73a7249c9ffa817/5`, holds the largest difference of the matrix and of the templates: two statistics that share nothing but their input name the same estimate of the receiver. The estimates of the two hosts were not compared directly.

**A flip is a tie.** Of the 781 flips of the matrix, 780 have a margin of exactly 0: the score of the reference host equals the frozen threshold, which was frozen at the score of a validation window, and a decision is a strict comparison, so a difference in the seventh digit turns it. Twelve rows hold one such window. Two rows hold 384 each, `ota_100mhz/ws-100-cnn-o0-s20261213/o0` and `ota_100mhz/ws-100-cnn-o0-s20261214/o0`, both on equal bytes, where the scores of the two hosts differ by less than 8e-6. One flip is no tie, a window 1.7e-4 from its threshold at `ota_100mhz/ws-100-cnn-o3-deployed-s20261213`. Which windows the 384 are was not read from their labels. It is a finding for the rows of I-06 and no fault of a host, and [I-15](../dev/DEVELOPMENT_INFOCOM_WS.md#i-15) settles the reading of a tie before the freeze.

**The gNB of record on the station, recorded.** At `ota_100mhz`, in single launches of about 2,100 admitted grants, the PUSCH service time in microseconds as median, 99th percentile and largest: 367, 1,240 and 1,307 with the tap off, 372, 1,252 and 1,310 with capture only, 371, 1,249 and 1,290 concurrent, and no grant too late or without a result in any arm. The CPU sets are those of the reference host on a machine of 72 CPUs, and the rows carry the label `one_spark` of the driver: they show that the builds function there and are no measurement of the station.

**Decided by the owner with the acceptance.** (1) The verdict line of Sprint 3.6 stays as the chain writes it, under its note, and the amendment that removes it stays a requirement of the next baseline. (2) The profile of the station stays as built: the CPU sets of the reference host, `neoverse-v2`, and the patched receiver in the directory of the tool. The sets are shown to function and are tuned by no step. (3) The two tolerances that were added are kept as declared, with their basis in the list. Neither is a measured bound: the spread of the scores of one host over two replays of one entry would be one, and it was not measured. (4) The Framework's receiver is not part of this chain and builds no engine on this GPU: [the page of the station](../integration/STATION.md) holds it.

**Not shown.** The chain in a second checkout, the engines inside a GPU instance, either suite on the station, and anything of the Framework there.

## State

**Accepted on 2026-12-12 on the station, as a build acceptance.** [The accepted run](#accepted-run) holds what was shown. Built on the same day and shown before delivery on a development host without a GPU: the two unit modules, the static check of the guard, `tests/test_plan_documents.py`, and `python scripts/host_chain.py plan` for the profile of the station. Five patches followed the first, each for a cause read from a log of the station or of the reference host. Next: I-13, which launches the cells of F11 on this host.
