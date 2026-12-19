# Runbook: every component by hand

How to set up a host and run each component of the demonstration by its own commands: the gate that accepted it,
the command that reads its evidence back, the deployment, its KPI stream and its live page. One section for each
sprint, in the order in which a host is built up. The commands are those of the accepted sprints and were moved
here from the top-level README when the repository was prepared for release.

| To | Read |
|---|---|
| Reproduce the workshop study, from the published records or on hardware | [Reproducing the study](../REPRODUCING.md) |
| Install the operating system packages and each runtime | [Environment](../dev/ENVIRONMENT.md) |
| See what each gate measured when it was accepted | [The acceptance record](../history/ACCEPTANCE.md) |
| Run the steps of the workshop study, I-01 to I-21 | The page of each step in [the interface reference](../README.md#interface-reference), each with its section "Run it" or its order of commands |

**What a command needs.** A section says in its heading which sprint built it. The unit gates need the standard
library, and some of them NumPy. A gate `make accept-s<N>` runs on a DGX Spark with the builds of the sprints before
it, writes its evidence to a new directory under `results/runs/` and prints one verdict. `REHEARSAL=1` runs the
same driver on a host without CUDA where a section says so, and accepts nothing.

## Set up a host

Use Linux with Python 3.11 or newer, `venv`, Git, GNU Make and Bash. The first install needs a package index or a local wheelhouse. See the [environment runbook](../dev/ENVIRONMENT.md) for OS packages and per-role detail.

### Core host

A core host runs the component tests and the replay fixture. It needs no GPU and no upstream source.

```bash
# in a clone of the repository: the top-level README gives its address
make env
source isac/bin/activate
python scripts/verify_environment.py --profile core
make check
```

Clone without `--recursive`. `make check` verifies the source pins, runs the twin suite and replays the four-update fixture; `make test-demo` runs the tests of the demonstration, and `make test-all` both, as `make test` did before Sprint 4.7. The tests that need NumPy are skipped on a core host, among them the reference of the features and every integration driver test. Run `python -m pip install 'numpy>=2.2.6'` first to include them.

### Simulation host

A simulation host adds the three pinned sources, PyTorch, Sionna and Sionna RT. The install is roughly 6 GB. The constraints file needs Python 3.12 or newer.

```bash
make hydrate
export PIP_CONSTRAINT="$PWD/environments/full-constraints.txt"
make env-full
unset PIP_CONSTRAINT
make accept-s0 BACKENDS="cpu cuda"
```

`make hydrate` fetches the three submodules at their pinned commits and verifies them. `PIP_CONSTRAINT` reproduces the validated third-party set. Leave it unset to let pip resolve newer releases. `make accept-s0` runs every Sprint 0 gate, writes the evidence to a new directory under `results/runs/` and prints one verdict. Name only `cpu` on a host without an NVIDIA GPU. [Source details](../../ext/README.md)

### Native receiver (Sprint 1 accepted)

```bash
source isac/bin/activate
make accept-s1.1 BACKENDS="cpu cuda"
make accept-s1.2
```

`make accept-s1.1` is the Sprint 1.1 gate. It first installs the OCUDU development libraries that dpkg reports missing (`scripts/install_native_deps.sh`, safe to repeat, asks for sudo only when something is missing). It shows the CMake output while it runs, builds Release with CUDA architecture 121 and `neoverse-v2` on Spark, compares the host with the environment DeepSig measured, requires compiled CUDA kernels and linked device code, and starts `gnb` and `pusch_e2e_pipeline_test` from the environment. Name the simulation backends only on a host that passed them in Sprint 0. The evidence goes to a new directory under `results/runs/`. `make native-build` runs the build alone, with host-specific targets for other machines. `make accept-s1.2` is the Sprint 1.2 gate. It measures the build that Sprint 1.1 accepted and never builds. It runs the one-layer DeepSig Table II profile on CPUs 5-9,15-19, then the short four-RX smoke of the original advisor profile. It requires 200 CRC passes on the CPU and on the GPU path, agreement of the decoded bytes and resident GPU work on every measured frame, and it records the local timings next to the published ones without grading them. A passing run ends with the Sprint 1.2 and the Sprint 1 verdicts. `make accept-s1` runs both gates in order, and `make paper-baseline` runs the paper profile alone. The source, hardware and runtime dependencies for these commands are documented in the [native runbook](../dev/NATIVE_BASELINE.md). On split deployments run the full Sionna check on the scene host and the native build and receiver check on the DSP host.

### Grant fixture (Sprint 2.1 accepted)

```bash
source isac/bin/activate
python tests/unit/test_grant_fixture.py -v
make accept-s2.1

# Read an archived record back
run=$(ls -d results/runs/s21-* | tail -1)
python -m ocudu_cuda_isac.episodes.grant show "$run/grant_fixture/two-prb-offset/store" --pilot 0 --data 0
sha256sum "$run/grant_fixture/two-prb-offset/store/tb.bin"
```

The first command is the unit gate and needs only the core environment. `make accept-s2.1` is the integration gate. It builds the native fixture adapter into `build/ocudu-adapter` with the compile flags and the link line of the pinned `pusch_e2e_pipeline_test`, compares the pinned OCUDU transmit chain with Sionna NR on the three grants in `configs/grants/`, archives each record under a new directory in `results/runs/` and prints one verdict. It uses the CPU only and never rebuilds OCUDU. `make adapter-build` runs the adapter build alone. [Grant record](../interfaces/GRANT.md)

### Episode pair (Sprint 2.2 accepted)

```bash
source isac/bin/activate
python tests/unit/test_episode_pair.py -v
make accept-s2.2

# Read the stored pair back
run=$(ls -d results/runs/s22-* | tail -1)
python -m ocudu_cuda_isac.episodes.episode show "$run/episode_pair/reference_pair/store" --case b --opportunity 0 --rx 3
sha256sum "$run/episode_pair/reference_pair/store/b_h.npy"
```

The first command is the unit gate and needs only the core environment. `make accept-s2.2` is the integration gate. It needs the accepted Sprint 2.1 run under `results/runs/`, rebuilds the fixture adapter the way that gate did, realizes the grants of the schedule, traces the pair and the smoke set on the CPU and prints one verdict. The Spark accepted it on 2026-11-21 (UTC) in run `s22-spark-ecf8-20261121T004433Z`. `make episode-pair` and `make episode-set` trace alone, into a new directory under `data/episodes/`. [Episodes](../interfaces/EPISODE.md)

### Channel application (Sprint 2.3 accepted)

```bash
source isac/bin/activate
python tests/unit/test_grid_apply.py -v
make accept-s2.3

# Read one stored grid back
run=$(ls -d results/runs/s23-* | tail -1)
python -m ocudu_cuda_isac.episodes.grid_apply show "$run/grid_apply/reference_pair/native" --sequence 0 --rx 3 --symbol 2 --subcarrier 0
sha256sum "$run/grid_apply/reference_pair/native/ingress/0000.c64"
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the Python reference and builds the host-free native core on its own, without OCUDU. `make accept-s2.3` is the integration gate. It needs the accepted Sprint 2.2 run under `results/runs/`, rebuilds the adapter with `grid_apply`, applies `Y = g (sum(H X) + W)` with the grid gain of the entry to all opportunities of the pair, writes each grid through the pinned resource grid writer, reads it back, compares it with a complex128 reference in Python and prints one verdict. It uses the CPU only and links no decoder. The Spark accepted it on 2026-11-21 (UTC) in run `s23-spark-ecf8-20261121T032401Z`. [Channel application](../interfaces/GRID_APPLY.md)

### Receiver replay (Sprint 2.4 and Sprint 2 accepted)

```bash
source isac/bin/activate
python tests/unit/test_replay_pusch.py -v
make accept-s2.4
make accept-s2

# Read one decode back and compare its bytes with the archived block
run=$(ls -d results/runs/s24-* | tail -1)
python -m ocudu_cuda_isac.episodes.replay_pusch show "$run/replay_pusch/reference_pair/run/native" --sequence 0 --backend cuda
s21=$(ls -d results/runs/s21-* | tail -1)
cmp "$run/replay_pusch/reference_pair/run/native/radio/0000.cuda.bin" "$s21/grant_fixture/demo-51prb-4rx/store/tb.bin"
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the outcome rule, the payload, the plan and the reader, and builds the host-free dispatch core on its own, without OCUDU. `make accept-s2.4` is the integration gate. It needs the accepted Sprint 2.3 run and the Sprint 2.2 run that one applied under `results/runs/`, rebuilds the adapter with `replay_pusch`, decodes every grid of the stimulus on the host and on the CUDA PUSCH processor, compares the decoded bytes with the original transport block and prints one verdict. A decode that falls back to the host path fails it. `make accept-s2` then reads the four accepted runs of Sprint 2 as one chain, from the grant record to the decoded bytes, and prints `Sprint 2: ACCEPTED on this DGX Spark.` On a host without a CUDA build, `make accept-s2.4 REHEARSAL=1` grades the host path and ends REHEARSED, never ACCEPTED. [Receiver replay](../interfaces/REPLAY_PUSCH.md)

### Pilot least squares (Sprint 3.1 accepted)

```bash
source isac/bin/activate
python tests/unit/test_pilot_ls.py -v
make accept-s3.1

# Read one observation back: the first estimate of receive plane 0 of the first opportunity
run=$(ls -d results/runs/s31-* | tail -1)
python -m ocudu_cuda_isac.episodes.pilot_ls show "$run/pilot_ls/reference_pair/run/native" --sequence 0 --rx 0 --row 0 --pilot 0
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the reference estimate, the plan and the reader, and builds the host-free observer core on its own, without OCUDU. `make accept-s3.1` is the integration gate. It needs the accepted Sprint 2.4 run under `results/runs/`, with the runs its plans name still in place, rebuilds the adapter with `pilot_ls`, decodes the plans of that run again with the observer attached, compares every estimate with the reference and every radio record with that run, and ends with `Sprint 3.1: ACCEPTED on this DGX Spark.` [Pilot least squares](../interfaces/PILOT_LS.md)

### Observation ring (Sprint 3.2 accepted)

```bash
source isac/bin/activate
python tests/unit/test_snapshot_ring.py -v
make accept-s3.2

# Read one timed record back, and the account of the run it came from
run=$(ls -d results/runs/s32-* | tail -1)
python -m ocudu_cuda_isac.sensing.obs show "$run/snapshot_ring/timed/run/consumer-0" --sequence 0
python -m ocudu_cuda_isac.episodes.snapshot_ring show "$run/snapshot_ring/timed/run/native"

# The ring alone, without a receiver: a producer of known records and a consumer that keeps them
build/ocudu-adapter/obs_ring/obs_feed --socket /tmp/o2.sock --records 2000 --period-us 500 &
build/ocudu-adapter/obs_ring/obs_tail --socket /tmp/o2.sock --wait spin
```

The first command is the unit gate. It needs the core environment, CMake and a C++17 compiler: it checks the record and the plan, builds the ring, the producer glue and the cores it joins on their own, without OCUDU, runs their cases and lets both readers read one native producer. `make accept-s3.2` is the integration gate. It needs the accepted Sprint 3.1 run under `results/runs/`, with the Sprint 2.4 run its plan lies in still in place, rebuilds the adapter with the ring, publishes the reference pair to a consumer in a second process in the modes `audit` and `timed`, compares every decode with the accepted Sprint 2.4 run and every estimate with the accepted Sprint 3.1 run, and ends with `Sprint 3.2: ACCEPTED on this DGX Spark.` The last two commands run the ring without a receiver. `obs_feed` prints what the ring counted and what one publication cost. [Observations on the ring](../interfaces/SNAPSHOT_RING.md)

### Radar cube and features (Sprint 3.3 accepted)

```bash
source isac/bin/activate
python tests/unit/test_pilot_features.py -v
python tests/unit/test_core_imports.py -v
make accept-s3.3

# Read the target-present window of the live sensor back
run=$(ls -d results/runs/s33-* | tail -1)
python -m ocudu_cuda_isac.sensing.features show "$run/pilot_features/live/run/sensor" --window 1

# The features of any consumer archive, by hand
python -m ocudu_cuda_isac.sensing.features spec --output build/features-001/spec.json
mkdir build/features-001/out
s32=$(ls -d results/runs/s32-* | tail -1)
python -m ocudu_cuda_isac.sensing.features replay --archive "$s32/snapshot_ring/timed/run/consumer-0" \
    --spec build/features-001/spec.json --output-dir build/features-001/out
```

The first two commands are the unit gate and the import rule. They need NumPy, and CMake with a C++17 compiler for the case that attaches the reference sensor to a native producer of the ring. `make accept-s3.3` is the integration gate. It needs the accepted Sprint 3.2 run under `results/runs/`, with the runs its plans name still in place, rebuilds the adapter, which must have the bytes of that run, computes the features of the reference pair from the recorded ring, from the files of the audited observer and from a live ring with the reference sensor in a second process, compares the three, checks the return against the geometry of the episode, and ends with `Sprint 3.3: ACCEPTED on this DGX Spark.` `S32_RUN=` names another control, and `REHEARSAL=1` rehearses on a host without CUDA. [Cube, view, vector and gate](../interfaces/PILOT_FEATURES.md)

### Presence head (Sprint 3.4 accepted)

```bash
source isac/bin/activate
python tests/unit/test_presence_head.py -v
python tests/unit/test_core_imports.py -v
make episode-set            # once: the demonstration set, about 7 GB under data/episodes (done on spark-ecf8)
make accept-s3.4

# Read the frozen head and a held-out decision back
run=$(ls -d results/runs/s34-* | tail -1)/presence_head
python -m ocudu_cuda_isac.sensing.presence inspect "$run/train/artifact"
python -m ocudu_cuda_isac.sensing.presence show "$run/live/held-out-00/sensor" --window 0
sha256sum "$run/train/artifact/weights.f32"
```

The first two commands are the unit gate and the import rule. They need NumPy and PyTorch, which the full profile installs (`make env-full`), and CMake with a C++17 compiler for the case that attaches the sensor to a native producer of the ring. `make accept-s3.4` is the integration gate. It needs the accepted Sprint 3.3 run under `results/runs/`, with the runs its plans name still in place, and a traced episode set under `data/episodes/`. It rebuilds the adapter, which must have the bytes of that run, replays the training and the validation entries through the tapped receiver, fits and freezes the head, replays the held-out entries with the presence sensor in a second process on the CUDA device, scores the same records offline, and ends with `Sprint 3.4: ACCEPTED on this DGX Spark.` `S33_RUN=` and `EPISODE_SET=` name another control and another set. [Presence head](../interfaces/PRESENCE_HEAD.md)

### The receiver's estimate (Sprint 5.2 accepted)

```bash
python tests/unit/test_native_estimate.py -v
python scripts/receiver_patch.py check
make accept-s5.2

run=$(ls -d results/runs/s52-* | tail -1)
cat "$run/summary.txt"
python -m ocudu_cuda_isac.episodes.native_estimate show "$run/native_estimate/noisy/run/native"
```

The first command is the unit gate. It needs CMake and a C++17 compiler and no OCUDU build. The second checks the patch series against its files and the lock. The gate needs the accepted Sprint 1.1 build behind `isac/bin` and the accepted Sprint 3.1 run, and runs only on the DGX Spark: its first run builds the patched receiver, and the accepted run took 18 minutes with that build and the unit tests. [The receiver's own estimate](../interfaces/NATIVE_ESTIMATE.md)

### cuSense front end and location model (Sprint 3.5 accepted)

```bash
source isac/bin/activate
python tests/unit/test_cusense_frontend.py -v
python tests/unit/test_core_imports.py -v
make accept-s3.5

# Read the frozen model, a held-out decision and the two records back
run=$(ls -d results/runs/s35-* | tail -1)/cusense_frontend
python -m ocudu_cuda_isac.sensing.cusense inspect "$run/train/o3/artifact"
python -m ocudu_cuda_isac.sensing.cusense show "$run/live/held-out-00/sensor" --window 0
sha256sum "$run/train/o3/artifact/weights.f32" "$run/train/o3/artifact/template.c64"
python -m json.tool "$run/cusense_reference.json" | head -60
```

The first two commands are the unit gate and the import rule. They need NumPy and PyTorch (`make env-full`), and CMake with a C++17 compiler for the case that attaches the sensor to a native producer of the ring. `make accept-s3.5` is the integration gate and runs only on the DGX Spark. It needs the accepted Sprint 3.4 run and the accepted Sprint 5.2 run under `results/runs/`, the patched receiver in `build/ocudu-spark-o3`, and the episode set that the Sprint 3.4 run names, still where it was. It rebuilds the adapter with the O3 route, which must have the bytes of the Sprint 5.2 run, and never rebuilds the receiver or traces an episode. It replays the training and the validation entries with both stages on their rings, fits and freezes one artifact per input entry, and only then replays the held-out entries with the sensor on the O3 ring. The accepted run took 17 minutes, ten of them in the unit suite, and keeps about 1.4 GB. [cuSense front end and location model](../interfaces/CUSENSE_FRONTEND.md)

### Paced clients under MPS (Sprint 4.1 accepted)

```bash
python tests/unit/test_mps_pacing.py -v
python tests/unit/test_mps_pacing_driver.py -v
make accept-s4.1

run=$(ls -d results/runs/s41-* | tail -1)
cat "$run/summary.txt"
python -m json.tool "$run/mps_pacing/mps_pacing.json" | head -80
head -3 "$run/mps_pacing/arms/r0-concurrent/native/pacing/releases.jsonl"
python -c 'import json, sys
for line in open(sys.argv[1]):
    decode = json.loads(line)["decodes"][0]
    print(decode["service_us"], (decode["path"] or {}).get("resident_us"))' \
    "$run/mps_pacing/arms/r0-concurrent/native/pacing/lead_in.jsonl"
python -c 'import json, sys
cold = json.load(open(sys.argv[1]))["cold_start"]
print(cold["lead_in"], [entry["p50_us"] for entry in cold["by_decode_us"]], cold["first_release_us"]["p50_us"])' \
    "$run/mps_pacing/mps_pacing.json"
python -c 'import json, sys
scores = json.load(open(sys.argv[1]))["decisions"]
print(scores["joined"], scores["same_input"], scores["same_input_same_logit"], scores["other_input"],
      scores["largest_logit_difference_other_input"], scores["agree"], scores["flips"], scores["problems"])' \
    "$run/mps_pacing/mps_pacing.json"
make mps-status
```

The first command is the unit gate: the release rule and the lead-in on a fake clock, the launcher on a fake host, and the pacing core built on its own and run in CTest, where one case runs a decoder with a cold first use on the real clock with and without a lead-in. It needs CMake and a C++17 compiler. The second runs the driver as a rehearsal with the real `sense_host` of the host twin and needs NumPy, PyTorch and pybind11. `make accept-s4.1` runs only on the DGX Spark that passed `make accept-s3.6`. It rebuilds the adapter against the patched receiver in `build/ocudu-spark-o3`, not OCUDU, starts an MPS control daemon of its own under `build/mps` and ends it. The two commands on `lead_in.jsonl` and `cold_start` print the cold start of one run and of all runs: it is in no other file. The command on `decisions` prints how the sensor scored beside the receiver against the sensor alone: the windows compared, those with the same input bytes in both arms and with the same logit bit for bit, those on two decodes that differ with their largest logit difference, how many decide alike, and every flip with its margins. [Paced clients under MPS](../interfaces/MPS_PACING.md)

### Demonstration scorecard (Sprint 4.2 accepted)

```bash
python tests/unit/test_demo_scorecard.py -v
python tests/unit/test_demo_scorecard_driver.py -v
make accept-s4.2

run=$(ls -d results/runs/s42-* | tail -1)
cat "$run/summary.txt"
python -c 'import json, sys
card = json.load(open(sys.argv[1]))["arms"]["concurrent"]
sensing = card["sensing"]["cusense_like"]
print(card["radio"]["jobs"]["states"], sensing["windows"]["states"])
print({part: found["p50_us"] for part, found in sensing["latency"]["parts"].items()})
print(sensing["latency"]["first_sample_to_decision"])' "$run/demo_scorecard/demo_scorecard.json"
python -I src/ocudu_cuda_isac/evaluation/recount.py \
    --request "$run/demo_scorecard/recount/r0-concurrent.request.json" | python -m json.tool | head -40
```

The first command is the unit gate and needs the standard library only. The second builds the stand-in Sprint 4.1 run with the real `sense_host` of the host twin and reduces it: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11. `make accept-s4.2` runs on the DGX Spark that passed `make accept-s4.1` and takes its newest accepted run, or `S41_RUN=`. It starts no GPU work. The Python command prints the states of the jobs and of the windows of the concurrent arm, the median of every part of a latency and the latency itself with its sample count. The last command counts one launch again from its raw files, without this package. [The scorecard of the demonstration](../interfaces/DEMO_SCORECARD.md)

### Deployment of the demonstration (Sprint 4.3 accepted)

```bash
python tests/unit/test_advisor_demo.py -v
python tests/unit/test_advisor_demo_driver.py -v
# Both builds must verify against their receipts. A deployment builds nothing.
isac/bin/python scripts/native_adapter.py verify --o3 > /dev/null && echo "adapter ok"
isac/bin/python scripts/native_core.py verify --build-dir build/sense-core > /dev/null && echo "core ok"
make demo-test
make demo DEMO="--loops 4"
make accept-s4.3

run=$(ls -d results/runs/demo-* | tail -1)
python scripts/show_demo.py "$run"
python scripts/show_demo.py "$run" --verify counts
python scripts/show_demo.py "$run" --verify scorecard --visit 0001/concurrent
```

The first command is the unit gate and needs the standard library only. The second runs the real runner on the launcher double with the real `sense_host` of the host twin: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11, and no GPU. The two `verify` commands check the adapter and the sensing core against their receipts. `make demo-test` runs every scenario once on the Spark and ends with status 0 only when each functions. `make demo` loops until Ctrl-C: the first signal lets the visit in flight end, the second interrupts it. GNU make then reports `Interrupt`, and the status of the deployment is `exit_status` of its `manifest.json`. `DEMO=` passes `--loops`, `--duration` or `--scenario`. A deployment needs what `make accept-s4.1` and `make accept-s4.2` left on the host: the adapter in `build/ocudu-adapter-o3`, the sensing core in `build/sense-core`, the accepted Sprint 3.6 and 3.5 runs and the episode set. It writes a new directory `results/runs/demo-<host>-<time>` and starts an MPS control daemon under `build/mps` when none answers there. A build that does not verify is rebuilt first: `make adapter-build-o3` for the adapter, which leaves the patched receiver as it is, and `make core-build` for the sensing core. `make accept-s4.3` runs both operations as a gate, on the newest accepted Sprint 4.2 run or `S42_RUN=`. On the Spark a pass takes less than 100 s and a loop about 72 s. The last three commands report a finished deployment and replay it without hardware. [The deployment of the demonstration](../interfaces/CUSENSE-LIKE_DEMO.md)

### KPI stream of a deployment (Sprint 4.4)

```bash
python tests/unit/test_kpi_stream.py -v
python tests/unit/test_kpi_stream_driver.py -v
# A deployment starts its aggregator by itself and writes kpi.jsonl.
make demo-test
make demo DEMO="--loops 4"
make accept-s4.4

run=$(ls -d results/runs/demo-* | tail -1)
make demo-kpi RUN="$run"
make demo-kpi RUN="$run" KPI="--read"
make demo-kpi RUN="$run" KPI="--replay --output /tmp/replay.jsonl"
```

The first command is the unit gate and needs the standard library only. The second runs the driver of the gate as a rehearsal, with the real runner, the real aggregator and the real `sense_host` of the host twin on the launcher double: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11, and no GPU. `make demo-kpi` reads a finished deployment without hardware: by default it compares the stream with the scorecard of every visit and ends with status 0 only when every integer agrees, `--read` prints one line per record, and `--replay` derives the stream again on the recorded times into a new file. `python scripts/run_demo.py --kpi off` deploys without the aggregator; the check `kpi` then derives the counts in the runner. `make accept-s4.4` needs the accepted Sprint 4.3 run where it was (`S43_RUN=` names another one, `LOOPS=` the loops). [Contract](../interfaces/KPI_STREAM.md)

### Live page of a deployment (Sprint 4.5 accepted)

The page server always runs on the host of the deployment and binds to `127.0.0.1`. Remote and local say where the browser runs.

```bash
# Remote: the browser runs on a second machine. Use this for a showing: the Spark draws nothing.
make demo-page DEMO="--gui-viewer remote --gui-wait 300"      # 1. on the Spark
ssh -N -L 8765:127.0.0.1:8765 USER@ADDRESS                    # 2. on the second machine
#    3. in its browser, when the runner has printed the address:  http://127.0.0.1:8765/?viewer=remote

# Local: the browser runs on the desktop of the Spark and draws on the GB10.
make demo-page DEMO="--gui-viewer local --gui-wait 300"       # 1. on the Spark
#    2. in its browser, when the runner has printed the address:  http://127.0.0.1:8765/?viewer=local

# Without hardware, on any host with the checkout: a recorded deployment in a loop, under the label Replay.
make gui-replay RUN=results/runs/<deployment>                 # then steps 2 and 3 of Remote, or http://127.0.0.1:8765/ on that host
make gui-fixture                                              # the smoke outputs of Sprint 0.3, without a deployment
make gui-screens RUN=results/runs/<deployment> OUT=results/runs/<new directory>
```

- **The address of the Spark.** `USER@ADDRESS` is the account and the address of the host of the deployment. The Spark of this project has a static address and no DNS entry, so its tunnel is written with both. The runner prints the tunnel with the host name, `spark-ecf8`. That line works as printed once `~/.ssh/config` of the second machine holds an entry `Host spark-ecf8` with the `HostName` and the `User` of that host.
- **What is deployed.** `make demo-page` loops through the eight scenarios until Ctrl-C, and `DEMO="--operation test ..."` runs one pass that ends on the table of verdicts. `--gui-viewer` takes only pages of that kind, and `--gui-wait` waits that many seconds for one before the first visit and deploys nothing without it; without the two flags the server takes any page and the deployment does not wait. A deployment that takes remote pages waits until every page on the Spark is closed. One that takes local pages refuses the page of the second machine and counts it.
- **Open the page once.** It can be loaded when a server listens, which the line `run_demo: page: http://127.0.0.1:8765/...` says. It then follows every later deployment at its address by itself. Keep its tab in front: a tab in the background can stop asking. For the first visits of a deployment most figures say `none yet`: the page fills as the list is visited, in about 75 s for the eight scenarios.
- **The lines of `ssh`.** `open failed: connect failed: Connection refused` is printed each time the page asks while no server listens on the Spark, between two deployments and after the last. It is no error. Ctrl-C ends the tunnel.

```bash
python tests/unit/test_live_gui.py -v
python tests/unit/test_live_gui_driver.py -v
make accept-s4.5
```

The first command is the unit gate and needs the standard library only. The second runs the driver of the gate as a rehearsal, with the real runner, the real aggregator and the real page server on the launcher double: it needs CMake, a C++17 compiler, NumPy, PyTorch and pybind11, and no GPU and no browser. `make accept-s4.5` needs the accepted Sprint 4.4 run where it was and says when to open a browser and when to close one. The three `gui` targets serve `http://127.0.0.1:8765/` until Ctrl-C, and `gui-screens` writes a page per scenario with a picture of each where the host has `chromium` or `firefox`. A browser that was installed as a snap reads and writes under the home directory only, so `OUT` is a new directory there and not under `/tmp`. [The page](../interfaces/LIVE_GUI.md)

```bash
# What a run left on a host, in one small file to send: ~/results-summary.zip
isac/bin/python summarizers/summarize_demo_results.py results/runs/<gate run or deployment> ...
# Everything the host holds, for a review: ~/all-results-summary.zip
isac/bin/python summarizers/summarize_all_results.py
```

Both readers lie in `summarizers/` since 2026-12-14 and are run from the top of the checkout. `summarize_demo_results.py` reads gate runs and deployments and changes nothing: the records of the gate, what each page server printed, the time of a window by owner for every visit, the waits of the consumer, the late windows, the stream by phase and the screens. The tables of the performance validation above were read with it. `summarize_all_results.py` takes no run: it finds every gate run, every demonstration and every episode set of the host, reads the run of record of each sprint and each deployment, and writes `digest.md` for a person and `summary.json` for a program into one file. It is what a review of the whole project is given.

### Guard of the demonstration and the two suites (Sprint 4.7)

```bash
make test                                # the twin suite: with every patch
make test-demo                           # the demonstration suite: at the end of a stage; a gate of the twin runs it where it is owed
make accept-i05-d                        # the gate of a workshop step with the suite: make accept-i<NN> never runs it
make test-all                            # both
python scripts/run_tests.py --list       # the modules of each suite, with their test functions
make demo-guard                          # the tree against the committed record: no hardware, no build
make demo-guard CHECK=built              # the Spark: the builds and the recorded inputs
make demo-guard CHECK=deployed           # the Spark: two loops and the replay of the reference records
make demo-guard CHECK=lock               # may a run of the study start on this host?
make accept-s4.7                         # the gate, on the Spark, at a committed tree with no deployment live
```

A ticket of the study runs `make test` and `make demo-guard`; `make test-demo` is run at the end of a stage. Before that, the gate of a ticket runs it for a file that a deployment runs or that the suite tests, and for nothing else: [what the gate of a ticket tests](../dev/DEVELOPMENT.md#what-the-gate-of-a-ticket-tests). The gate of a step of the workshop paper does not run it by itself (2026-12-10): `make accept-i<NN>` says where the suite is owed, and `make accept-i<NN>-d` runs it there. `make test-demo PYTHON=isac/bin/python` before a gate leaves the receipt that lets the gate skip the 25 minutes of the suite on the same bytes. The tree holds `experiments/demo/baseline.json` since 2026-12-09, so the gate of Sprint 4.7, run again, checks the tree against it and writes none. [Contract](../interfaces/DEMO_GUARD.md)

### The scheduled DU (Sprint 5.1)

```bash
make test                                      # the twin suite, with the unit gates of this sprint: the gate runs it once
python tests/unit/test_du_grants.py            # the unit gate: CMake and a C++17 compiler, no OCUDU build
python tests/unit/test_du_grants_driver.py     # the driver on doubles of the native tools
make du-build                                  # the Spark: du_gnb into build/ocudu-du-o3
make du-check                                  # the Spark: the DU alone, built, launched and graded in minutes; no acceptance
python scripts/host_state.py record --output results/runs/RUN/host_state.json
python scripts/tuning_ledger.py list           # what the build acceptances saw of performance
make accept-s5.1                               # the gate, on the Spark, at a committed tree with no deployment live
```

The gate needs the build of the patched receiver of Sprint 5.2 and the record of the demonstration of Sprint 4.7. It runs the guard `static` first, the demonstration suite where a file changed that a deployment runs, and the twin suite once. It then rebuilds the two adapters, whose receipts bind the new files, builds the DU, runs the guard `built`, launches the DU on four arms and ends with the guard `deployed`. The first build of the DU compiles the gNB application of the pin and links it. A later run compiles only what changed: the accepted run took 4 min 55 s, and `make du-check` before it 1 min 21 s.

### Build, start and stop the demonstration

```bash
./build-demo.sh                  # build what is missing; status 0 when a deployment can start
./build-demo.sh --check          # build nothing and list what is there
./build-demo.sh --force          # build the adapter and the sensing core again (--jobs N for the native builds)
./build-demo.sh --inputs         # build nothing: print the Sprint 3.6 run that a deployment replays

./start-demo.sh remote           # the browser runs on a second machine: prints the tunnel and the address of the page
./start-demo.sh local            # the browser runs on the desktop of the Spark
./start-demo.sh remote --test    # one pass that ends by itself on the table of verdicts
./start-demo.sh remote --loops 4 --wait 600 --ssh USER@ADDRESS -- --scenario concurrent

./stop-demo.sh                   # as one Ctrl-C of make demo: the visit in flight ends and no other one starts
./stop-demo.sh --now             # interrupt the visit in flight as well

python tests/test_demo_scripts.py -v
python tests/unit/test_demo_further_host.py -v
```

The three scripts add no function: each wraps targets of the Makefile, in the order a host needs them, and looks before it acts. `--help` of each names its options and its statuses.

| Script | What it wraps | What it looks at first |
|---|---|---|
| `build-demo.sh` | `make env`, `make hydrate`, `make env-full` and `make core-env` under the constraints of `environments/`, `make native-build-o3`, `make adapter-build-o3`, `make core-build TENSORRT=on` | Each product: the environment, the pins of the sources, the imports, the receipt of the patched receiver against the patch series, `native_adapter.py verify --o3` and `native_core.py verify`. A step whose product is there is skipped, so a second call builds nothing |
| `start-demo.sh` | `make demo-page` with `--gui-viewer remote` or `local`, `--gui-wait 300` and a new directory `results/runs/demo-<host>-<time>`, in a session of its own with its output in `build/demo/<deployment>.log` | `build-demo.sh --check`, and a deployment of this checkout that runs already: one deployment at a time |
| `stop-demo.sh` | The signal that Ctrl-C gives the runner, and `make mps-stop` for a daemon that an interrupted deployment left | `build/demo/current`, which names the deployment that `start-demo.sh` started. Without one it does nothing |

- **What no build makes.** A deployment replays the accepted Sprint 3.6 run with its TensorRT engine, the Sprint 3.5 run it names with the frozen model and its split, and the episode set under `data/episodes`. Only the gates measure them (`make accept-s3.5`, `make accept-s3.6`, after the gates before them), and the three scripts run no gate. `build-demo.sh` ends with status 3 when everything is built and an input is missing, and names it. On the Spark of this project they are there.
- **A host that is no DGX Spark.** Those two gates close on a DGX Spark alone: the frozen configuration of Sprint 3.6 expects the CUDA architecture 121 of its GPU, and the runner reads the verdict of that gate by its words. A further host is handed the frozen model and builds its own engine in [its host chain](../interfaces/HOST_CHAIN.md), `make host-chain`, whose gate `sense-core` leaves the files of a Sprint 3.6 run and that verdict line in the directory of its attempt. Until 2026-12-14 the scripts looked under `results/runs/s36-*` alone, so on the station they reported a missing input and named two gates that cannot close there. They now read what such a host holds. Where no run of the gate is on the host, `build-demo.sh` takes the newest attempt `results/runs/i12-chain-<host>/gates/sense-core.<n>` that holds the same files and the same line, `./build-demo.sh --inputs` prints it, and `start-demo.sh` names it to the runner with `--s36-run`. Where the sensing core of the host was built for another CUDA architecture than `configs/integration/mps_pacing.json` expects, `start-demo.sh` writes `build/demo/<deployment>.launch.json`, that file with the architecture of the GPU that `nvidia-smi` names in place of the expected one, and `build/demo/<deployment>.profile.json`, the profile that names it, and gives the second to the runner with `--profile`. Each copy differs from its frozen file in one value, no key is added, no frozen file is changed, and the manifest of the deployment holds both paths with their hashes: it is the overlay that the chain gives its own gates. The script says both when it does them, and an option that is given behind `--` is left as it was given. On a DGX Spark neither happens: a run of the gate is found first, the frozen expectation holds for its core, and the runner gets the command line it always got. **Not shown on a host:** a deployment on the station. Its chain ran the driver of Sprint 4.1 on the same overlay, and nothing of Sprints 4.2 to 4.5, the scenarios, the stream and the page, has run there; the guard holds the record of the Spark alone.
- **What is never built here.** `--force` leaves the patched receiver in `build/ocudu-spark-o3` as it is: the accepted runs name the bytes of the tools that are built against it, and it is built only when it is missing or the series of `patches/ocudu` changed. The unpatched build `build/ocudu-spark` of `make native-build`, whose receipt the later gates read, is not touched.
- **The address of the tunnel.** `start-demo.sh remote` prints the tunnel with this account and the source address of the default route of the host, which needs no name service. `--ssh USER@ADDRESS`, or `DEMO_SSH` in the environment, names an address that the route does not give.
- **What a start waits for.** `start-demo.sh` returns when the runner has prepared the deployment, which takes its checks of the builds and of the recorded inputs, and prints the commands of the page then. A check that fails is printed with the last lines of the log, nothing is deployed and the status is 1. The deployment then waits up to 300 s for a page of the kind it was started for and deploys nothing without one. `--wait SECONDS` changes that, and `--wait 0` deploys at once. A second `start-demo.sh` starts nothing and prints the commands of the page again.
- **Ending.** `stop-demo.sh` sends the runner one signal, waits until the visit in flight has ended and the runner has written the manifest, and prints the directory of the deployment with the command that reads it. After 120 s (`--timeout`), or with `--now`, it sends the second signal, which interrupts the visit. A deployment that still waits for its page has deployed nothing: it is ended at once, with the MPS daemon that its preparation started.
- **The test.** `tests/test_demo_scripts.py` runs the three scripts with the Makefile of the checkout in a scratch checkout whose builders and runner are doubles: the order of the steps, the skips, `--force`, the refusals, the commands that are printed, and the two ways a deployment ends. It needs no compiler and no GPU and runs with the unit suite. `tests/unit/test_demo_further_host.py`, of the twin suite, runs the same scripts on the same doubles on a host that holds the attempt of a chain in place of a run of the gate: which attempt is taken, the two options that are added and the two copies that are written, and that a host which holds a run of the gate gets none of them.
