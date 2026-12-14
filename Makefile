PYTHON ?= python3
.PHONY: help env relink pins hydrate test test-demo test-all smoke check env-full accept-s0 accept-s1 accept-s1.1 accept-s1.2 accept-s2 accept-s2.1 accept-s2.2 accept-s2.3 accept-s2.4 accept-s3.1 accept-s3.2 accept-s3.3 accept-s3.4 accept-s3.5 accept-s3.6 accept-s4.1 accept-s4.2 accept-s4.3 accept-s4.4 accept-s4.5 accept-s4.7 accept-s5.1 accept-s5.2 demo-guard demo demo-test demo-page demo-show demo-kpi gui gui-replay gui-fixture gui-screens mps-start mps-status mps-stop native-deps native-build native-build-o3 adapter-build adapter-build-o3 du-build du-check host-carry host-chain host-chain-status baseline-env framework-env framework-timed core-env core-env-tensorrt core-probe core-build core-build-host episode-pair episode-set paper-baseline spark-baseline

help:
	@echo "make env             Create the local isac virtual environment"
	@echo "make relink          After the checkout directory was renamed or moved: link its former path to it, so that isac, the builds and the runs made there are used as they are (FROM=)"
	@echo "make check           Check the source pins, run the twin suite and the four-opportunity replay"
	@echo "make test            Run the twin suite: the tests of the study, with the guard that compares the tree with the committed baseline of the demonstration. It runs with every patch"
	@echo "make test-demo       Run the demonstration suite: the tests of Sprints 0 to 4.5 and 5.2 that tests/suites.json lists, about 15 minutes on the DGX Spark. It runs at the end of a stage, and when make demo-guard says that it is owed"
	@echo "make test-all        Run both suites, as make test did before Sprint 4.7"
	@echo "make hydrate         Fetch the locked external Git worktrees: three dependencies, four reference sources"
	@echo "make env-full        Install the pinned Sionna and RT sources in isac"
	@echo "make accept-s0       Run every Sprint 0 gate and archive the evidence (BACKENDS=\"cpu cuda\")"
	@echo "make native-deps     Install the missing OCUDU development libraries with apt-get (safe to repeat)"
	@echo "make native-build    Build the native Spark Release and correctness targets"
	@echo "make accept-s1.1     Build, then run every Sprint 1.1 gate and archive the evidence (BACKENDS=\"cpu cuda\", JOBS=8)"
	@echo "make accept-s1.2     Measure the DeepSig Table II row and the four-RX smoke on the S1.1 build, grade and archive"
	@echo "make accept-s1       Run the Sprint 1.1 gate, then the Sprint 1.2 gate (BACKENDS=\"cpu cuda\", JOBS=8)"
	@echo "make adapter-build   Build the project's native adapter out of tree against the accepted OCUDU build"
	@echo "make accept-s2.1     Build the adapter, compare both transmit references of each grant, archive the records"
	@echo "make accept-s2.2     Build the grant fixture of an episode, trace the matched pair and a small set, grade and archive"
	@echo "make accept-s2.3     Build the native channel application, apply the archived pair with its grid gain, grade and archive"
	@echo "make accept-s2.4     Build the receiver dispatch, decode the replayed grids on the host and the CUDA path, grade and archive (REHEARSAL=1 on a host without CUDA)"
	@echo "make accept-s2       Audit the four accepted Sprint 2 runs as one chain and close Sprint 2 (RERUN=1 runs the four gates again first)"
	@echo "make accept-s3.1     Build the tapped receiver replay, export the pilot LS (O2) from the grids of the accepted Sprint 2.4 run, compare the decodes, grade and archive (REHEARSAL=1 on a host without CUDA)"
	@echo "make accept-s3.2     Build the observation ring and the timed path, publish the pair of the accepted Sprint 3.1 run to a consumer in the modes audit and timed, grade and archive (REHEARSAL=1 on a host without CUDA)"
	@echo "make accept-s3.3     Form the radar cube, the delay-Doppler view and the causal features of the pair from the ring of the accepted Sprint 3.2 run, from the files of its observer and from a live ring, verify the known return, grade and archive (REHEARSAL=1 on a host without CUDA)"
	@echo "make accept-s3.4     Train one linear presence head on receiver-derived records of an episode set, freeze its artifact, score held-out records in a second CUDA process and offline, grade and archive (S33_RUN=, EPISODE_SET=, REHEARSAL=1 on a host without CUDA)"
	@echo "make accept-s5.2     Build the patched receiver from its own tree and the adapter with the O3 route, export the receiver's CUDA channel estimate on the plans of the accepted Sprint 3.1 run, compare it with the matched estimator and the decodes with the unpatched build, grade and archive (S31_RUN=, JOBS=8)"
	@echo "make accept-s5.1     Run the DU of the pin with no UE attached: rebuild the two adapters, build the DU with the grant binding, the upper-PHY grid ingress and the corrected scheduler source into build/ocudu-du-o3, launch it on alternating legal allocations with the tap off and on, account for every offered grant, record the host state, grade and archive; a build acceptance expected to take about seven minutes, which runs the twin suite once and the demonstration suite only for a file that a deployment runs (CONFIG=, JOBS=8)"
	@echo "make accept-s3.5     Run the cuSense-like branch on the receiver's own estimate: fit the background template and the z-score on the training trajectories of the episode set of the accepted Sprint 3.4 run, train the location map and the presence logit, freeze one artifact per input entry, score held-out records in a second CUDA process and offline, grade and archive (S34_RUN=, S52_RUN=, EPISODE_SET=)"
	@echo "make accept-s3.6     Build the native sensing core with its CUDA kernels and its TensorRT engine, run it beside the reference on the held-out records of the accepted Sprint 3.5 run, record parity and latency, grade and archive (S35_RUN=)"
	@echo "make accept-s4.1     Run the receiver and the sensor as two MPS clients on one GPU: rebuild the adapter with the pacing core, pace the staged harness on absolute release times, launch the arms tap off, capture only, buffered records and concurrent with scripts/run_m1.py on validation entries, record service times and tails, grade and archive (S36_RUN=, S35_RUN=)"
	@echo "make accept-s4.2     Reduce the accepted Sprint 4.1 run to the scorecard of the demonstration, offline: join releases, completions, decisions and evaluator-only truth by opportunity, count every launch a second time from its raw files, write demo_scorecard.json, grade and archive (S41_RUN=)"
	@echo "make accept-s4.3     Deploy the demonstration with scripts/run_demo.py on the scenarios of experiments/demo/profile.json: first the operation test, every scenario once with its verdict, then the operation continuous, loops through the list with the wrap, each visit reduced by the scorecard and counted again, replay both without hardware, grade and archive (S42_RUN=, LOOPS=)"
	@echo "make accept-s4.4     Deploy the demonstration in both operations beside the aggregator of the KPI stream (python -m ocudu_cuda_isac.telemetry), compare the live stream, the stream derived again in replay and the scorecard of every visit, require a feed without a stale record, show that the aggregator is off the GPU, grade and archive (S43_RUN=, LOOPS=)"
	@echo "make accept-s4.5     Deploy the demonstration in both operations with the live page attached from a second machine, replay the streams of the accepted Sprint 4.4 run through the page server, regenerate every frame from kpi.jsonl, archive a page of every scenario, of a wrap and of the table of verdicts, measure the arms page off, remote and local, grade and archive. Two browsers are opened by hand when the gate says so (S44_RUN=, LOOPS=, WAIT=seconds, PORT=, LOCAL_BROWSER=command; VIEWERS=stand-in and PNG=off run it without a person or a browser and leave the gate open)"
	@echo "make accept-s4.7     Guard the accepted demonstration: run both suites, deploy one warm-up loop and one graded loop, keep the reference records with their logits, write the baseline of the demonstration where the tree holds none, check the tree, the builds and a second deployment against it, seed three faults in a copy of the tree and on the MPS daemon, deploy once more, grade and archive"
	@echo "make demo-guard      Compare the tree with the baseline of the demonstration, without hardware (CHECK=built: the builds and the recorded inputs; CHECK=deployed: two loops and the replay of the reference; CHECK=lock: may a run of the study start?)"
	@echo "make demo-page       Deploy the demonstration in the operation continuous with the server of the live page beside it: open http://127.0.0.1:8765/ (DEMO=\"--loops 4 --gui-viewer remote\")"
	@echo "make gui             Serve the live page of a deployment that runs, by hand (RUN=results/runs/demo-..., GUI=\"--port 8766\")"
	@echo "make gui-replay      Serve the page on the recorded stream of a finished deployment, without hardware (RUN=results/runs/demo-..., GUI=\"--speed 4 --operation test\")"
	@echo "make gui-fixture     Serve the page on the smoke outputs of Sprint 0.3, without a deployment"
	@echo "make gui-screens     Write one page per scenario of a finished deployment, with a picture of each where this host has a browser (RUN=results/runs/demo-..., OUT=DIR)"
	@echo "make demo            Deploy the demonstration in the operation continuous: loop through the scenarios until Ctrl-C (DEMO=\"--loops 4\", DEMO=\"--scenario concurrent --duration 600\")"
	@echo "make demo-test       Deploy the demonstration in the operation test: every scenario once, exit status 0 only when each functions (DEMO=\"--scenario concurrent\")"
	@echo "make demo-show       Report a finished deployment from its files, without hardware (RUN=results/runs/demo-..., SHOW=\"--verify counts\")"
	@echo "make demo-kpi        Read the KPI stream of a deployment from its files, without hardware: compare it with the scorecards (RUN=results/runs/demo-..., KPI=\"--read\", KPI=\"--replay --output FILE\")"
	@echo "make mps-start       Start the MPS control daemon of this checkout under build/mps (mps-status reads it, mps-stop ends it)"
	@echo "make core-env        Install ONNX, ONNX Runtime and pybind11 in isac for the export and the binding of the sensing core (pins: environments/sense-core-constraints.txt)"
	@echo "make core-env-tensorrt Install the TensorRT wheel for CUDA 13 in isac and fetch the headers of its release: for a host without a package installation of TensorRT"
	@echo "make core-probe      Checkpoint D0: find TensorRT and build and run a one-layer engine on this GPU"
	@echo "make core-build      Build and test the native sensing core into build/sense-core and write isac-core.json (TENSORRT=auto|on|off, JOBS=)"
	@echo "make core-build-host Build and test the host twin of the sensing core into build/sense-core-host: no CUDA"
	@echo "make native-build-o3 Build the pinned receiver with the patch series of patches/ocudu, from a separate tree, into build/ocudu-spark-o3"
	@echo "make adapter-build-o3 Build the adapter against the patched receiver, with the O3 route, into build/ocudu-adapter-o3"
	@echo "make du-build        Build the DU of the grant binding, du_gnb, against the patched receiver into build/ocudu-du-o3, with the one corrected source of the pinned scheduler (JOBS=8)"
	@echo "make du-check        Check the DU alone, in minutes and without an acceptance: the static guard, the unit gate of Sprint 5.1, the DU build and its launches with their grade; neither suite, no adapter of the demonstration and no deployment (CONFIG=, JOBS=8). The acceptance stays make accept-s5.1"
	@echo "make accept-i<NN>    Run the lean gate of one step of the workshop paper, I-01 to I-17: the static guard with the sort of what it named, the unit modules of the step alone, its build and its driver; the guard's checks of the builds and of a deployment only where the step touched a native tree; summary.txt of at most 80 lines in results/runs/i<NN>-* is what is sent back. It never runs the demonstration suite (make accept-i01; JOBS=8, DRIVER=\"--station-preflight FILE\")"
	@echo "make accept-i<NN>-d  The same gate with the demonstration suite: where the static guard says that the suite is owed for a file that a deployment runs or that its tests are, the gate runs it, about 25 minutes without a GPU, and fails where it fails. make accept-i<NN> never runs the suite: it says in a NOTE line that it is owed (make accept-i05-d)"
	@echo "make check-i<NN>     Check one step of the workshop paper beside its gate, without an acceptance: the static guard, the unit modules of the step, its build and its driver, first with --plan and then on its smallest launch (make check-i01)"
	@echo "make ws-reduce       On the host that holds the dataset, workshop step I-17: reduce protocol W from the dataset and the timed sessions, write the five tables and Figure 2 by their recipes, the notes for the manuscript under results/infocom_ws/w1/manuscript and the claim map; launches nothing, and refuses a ledger that no commit holds (make ws-plan and make ws-probe before it, make ws-status behind it; REDUCE= further arguments)"
	@echo "make ws-evidence     Form every record of the reduction again in a clean checkout of this commit and compare it byte for byte with the tree: writes experiments/infocom_ws/manuscript/rebuild.json, which make accept-i17 reads"
	@echo "make baseline-env    Make isac-sdk, the environment of the released SRS chain of workshop step I-08: an export of the pinned Aerial ISAC SDK under build/, installed as its README says at its own pins, beside isac and never in it (BASE= another base interpreter, PIP= further arguments of pip install). Prove it with: python scripts/run_srs_baseline.py verify"
	@echo "make framework-env   Make the environment of the Framework's receiver of workshop step I-10: a copy of the pinned Aerial Framework under build/ with its large-file objects and the recorded patch, the image of the pin's own Dockerfile, the configure step and the build, in its own container and never in isac (UNTIMED=1 leaves the C++ pipeline out). Prove it with: python scripts/framework_replay.py verify"
	@echo "make framework-timed Run the timed runner of workshop step I-10 on the PUSCH pipeline of the pin, for the cells of I-13: the pipeline tests of the pin, its reference vector in both execution modes and the decode of the grant of the study, with its evidence in a new directory under results/runs. A run of its own beside the gate: it accepts nothing of I-10"
	@echo "make host-carry      On the reference host, workshop step I-12: stage what a further host cannot build for itself, by hash, in a new directory under results/runs, and print the one command that sends it: the frozen artifacts of Sprint 3.5, of I-06 and of I-06.5 with the scores of this host, and the runs that they name (CARRY= further arguments, for example CARRY=--dry-run)"
	@echo "make host-chain      On a further host, workshop step I-12: run the short chain of experiments/infocom_ws/hosts/chain.json from its first gate that has not passed, stop at the first that fails, and write host_chain.json. A host is the profile configs/hosts/<hostname>.json (CHAIN= further arguments, for example CHAIN=\"--through adapters\"). make accept-i12 then reads what it left"
	@echo "make host-chain-status  The verdict of every gate of the chain of this host so far, with every overlay of a frozen configuration; launches nothing"
	@echo "make episode-pair    Trace the reference pair alone into a new directory under data/episodes (CONFIG=, OUT=)"
	@echo "make episode-set     Trace an episode set into a new directory under data/episodes (CONFIG=, OUT=, VARIANT=)"
	@echo "make paper-baseline  Execute the DeepSig one-layer comparison alone on Spark"
	@echo "make spark-baseline  Execute the short four-RX smoke alone on Spark"

env:
	bash scripts/bootstrap_env.sh core

# Builds, isac and the records of a run name the absolute path they were made at. Nothing here names it.
relink:
	$(PYTHON) scripts/checkout_path.py --link $(if $(FROM),--from $(FROM))

env-full:
	bash scripts/bootstrap_env.sh full

pins:
	$(PYTHON) scripts/check_pins.py

# The Aerial reference source tracks about 400 MB of test vectors and engines with Git LFS. Nothing here
# reads them, so they stay pointer files. No dependency uses Git LFS.
hydrate: pins
	GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --checkout
	$(PYTHON) scripts/check_pins.py --worktrees --references

# The unit suite is two suites since Sprint 4.7. tests/suites.json lists the modules of the demonstration
# suite: what Sprints 0 to 4.5 and 5.2 built, which rule G9 of docs/dev/DEVELOPMENT_DIGITAL_TWIN.md freezes,
# and the rehearsal of its guard. Every other test module is of the twin suite. "test" runs the twin suite,
# with every patch: its unit gate of the guard compares the tree with the committed baseline, so a patch that
# changed a frozen file of the demonstration fails here. "test-demo" runs the demonstration suite at the end
# of a stage, and before that when "make demo-guard" says that a file it reads has other bytes than at its
# last pass on this host. "test-all" runs both, as "test" did. Each loads a module as
# "python -m unittest discover -s tests" loads it.
test:
	PYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite twin

test-demo:
	PYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite demo

test-all:
	PYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite all

smoke:
	PYTHON="$(PYTHON)" bash scripts/run_smoke.sh

check: pins test smoke

accept-s0:
	bash scripts/accept_s0.sh $(BACKENDS)

native-deps:
	bash scripts/install_native_deps.sh

native-build:
	bash scripts/build_ocudu.sh

accept-s1.1:
	bash scripts/accept_s1_1.sh $(if $(JOBS),--jobs $(JOBS)) $(BACKENDS)

accept-s1.2:
	bash scripts/accept_s1_2.sh

# Command-line variables such as BACKENDS and JOBS reach both gates. The second runs only if the first passed.
accept-s1:
	$(MAKE) accept-s1.1
	$(MAKE) accept-s1.2

adapter-build:
	$(PYTHON) scripts/native_adapter.py build

accept-s2.1:
	bash scripts/accept_s2_1.sh

accept-s2.2:
	bash scripts/accept_s2_2.sh

accept-s2.3:
	bash scripts/accept_s2_3.sh

# REHEARSAL=1 grades the host path on a build without CUDA. It ends REHEARSED and never ACCEPTED.
accept-s2.4:
	bash scripts/accept_s2_4.sh $(if $(REHEARSAL),--host-rehearsal)

# The four accepted runs as one chain, read from their archives. RERUN=1 first runs the four gates
# again, in order, each on the run of the one before.
accept-s2:
	bash scripts/accept_s2.sh $(if $(RERUN),--rerun)

# The control is the accepted Sprint 2.4 run: the newest one, or S24_RUN. REHEARSAL=1 grades the
# host path against a rehearsed Sprint 2.4 run. It ends REHEARSED and never ACCEPTED.
accept-s3.1:
	bash scripts/accept_s3_1.sh $(if $(S24_RUN),--s24-run $(S24_RUN)) $(if $(REHEARSAL),--host-rehearsal)

# The control is the accepted Sprint 3.1 run: the newest one, or S31_RUN. It names the plan of the
# pair and the Sprint 2.4 run with the untapped decodes. REHEARSAL=1 grades the host path against
# a rehearsed Sprint 3.1 run. It ends REHEARSED and never ACCEPTED.
accept-s3.2:
	bash scripts/accept_s3_2.sh $(if $(S31_RUN),--s31-run $(S31_RUN)) $(if $(REHEARSAL),--host-rehearsal)

# The control is the accepted Sprint 3.2 run: the newest one, or S32_RUN. It holds the records its
# consumer kept from the ring and the files of its audited observer. This gate changes no native
# source and runs the reference of the sensing core, NumPy on the CPU. REHEARSAL=1 grades the host
# path against a rehearsed Sprint 3.2 run. It ends REHEARSED and never ACCEPTED.
accept-s3.3:
	bash scripts/accept_s3_3.sh $(if $(S32_RUN),--s32-run $(S32_RUN)) $(if $(REHEARSAL),--host-rehearsal)

# The control is the accepted Sprint 3.3 run: the newest one, or S33_RUN. The stimulus is an episode
# set under data/episodes: the newest demo-set-*, or EPISODE_SET. "make episode-set" traces one.
# This gate changes no native source. It trains and scores the reference of the head, PyTorch in
# the interpreter of isac, which needs the full profile. REHEARSAL=1 grades the host path against
# a rehearsed Sprint 3.3 run and scores on the CPU. It ends REHEARSED and never ACCEPTED.
accept-s3.4:
	bash scripts/accept_s3_4.sh $(if $(S33_RUN),--s33-run $(S33_RUN)) $(if $(EPISODE_SET),--episode-set $(EPISODE_SET)) $(if $(REHEARSAL),--host-rehearsal)

# Sprint 5.2 sits inside phase S3. The control is the accepted Sprint 3.1 run: the newest one, or
# S31_RUN. The gate builds the patched receiver from a separate tree into build/ocudu-spark-o3 and
# the adapter with the O3 route into build/ocudu-adapter-o3. The submodule and the accepted build
# are not touched. There is no rehearsal: the estimate exists only on a CUDA device.
accept-s5.2:
	bash scripts/accept_s5_2.sh $(if $(S31_RUN),--s31-run $(S31_RUN)) $(if $(JOBS),--jobs $(JOBS))

# Sprint 5.1 is the first sprint of the stage T1 and follows Sprint 4.7: the DU of the pin schedules,
# decodes and exports with no UE attached. The gate rebuilds the two adapters, whose receipts bind
# the new files of native/ocudu_adapter, builds the DU into build/ocudu-du-o3 and launches it on the
# arms of CONFIG. It is a build acceptance. The driver has a rehearsal on doubles:
# python tests/unit/test_du_grants_driver.py
accept-s5.1:
	bash scripts/accept_s5_1.sh $(if $(CONFIG),--config $(CONFIG)) $(if $(JOBS),--jobs $(JOBS))

# Sprint 3.5 follows Sprint 5.2: its input is the receiver's own estimate. The controls are the
# accepted Sprint 3.4 run and the accepted Sprint 5.2 run: the newest of each, or S34_RUN and
# S52_RUN. The stimulus is the episode set that the Sprint 3.4 run was graded on, or EPISODE_SET.
# The gate changes no native source: it rebuilds the adapter with the O3 route against the patched
# receiver in build/ocudu-spark-o3, which must have the bytes of the Sprint 5.2 run, and never
# rebuilds the receiver. It trains and scores the reference of the branch, NumPy and PyTorch in
# the interpreter of isac, which needs the full profile. There is no rehearsal: the estimate
# exists only on a CUDA device.
accept-s3.5:
	bash scripts/accept_s3_5.sh $(if $(S34_RUN),--s34-run $(S34_RUN)) $(if $(S52_RUN),--s52-run $(S52_RUN)) $(if $(EPISODE_SET),--episode-set $(EPISODE_SET))

# Sprint 3.6 gate: the native sensing core beside the reference of Sprint 3.5. It probes TensorRT
# first, builds the core with its CUDA device, and replays the held-out records of the accepted
# Sprint 3.5 run. No receiver runs and nothing of OCUDU is built. A host without a GPU builds the
# twin with core-build-host and rehearses the driver: docs/interfaces/SENSE_CORE.md.
accept-s3.6:
	bash scripts/accept_s3_6.sh $(if $(S35_RUN),--s35-run $(S35_RUN))

# Sprint 4.1 gate: the receiver and the sensor as two processes and two MPS clients on one GPU. It
# rebuilds the adapter with the O3 route and the pacing core against the patched receiver in
# build/ocudu-spark-o3, which it never rebuilds, verifies the sensing core of Sprint 3.6, starts
# an MPS control daemon of its own under build/mps and ends it again. The controls are the
# accepted Sprint 3.6 run, the newest or S36_RUN, and the Sprint 3.5 run it names, or S35_RUN.
# There is no rehearsal target: tests/unit/test_mps_pacing_driver.py rehearses the driver on a
# host without a GPU.
accept-s4.1:
	bash scripts/accept_s4_1.sh $(if $(S36_RUN),--s36-run $(S36_RUN)) $(if $(S35_RUN),--s35-run $(S35_RUN))

# Sprint 4.2 gate: the scorecard of the demonstration, reduced offline from the accepted Sprint 4.1
# run, the newest or S41_RUN. It starts no receiver, no sensor, no MPS daemon and no CUDA work,
# builds nothing and writes nothing into the run it reads. Latencies and detection counts are
# recorded and not graded: the service levels are proposed until Sprint 4.6. There is no rehearsal
# target: tests/unit/test_demo_scorecard_driver.py rehearses the driver on a host without a GPU.
accept-s4.2:
	bash scripts/accept_s4_2.sh $(if $(S41_RUN),--s41-run $(S41_RUN))

# Sprint 4.3 gate: the demonstration, deployed by scripts/run_demo.py on the ordered scenarios of
# experiments/demo/profile.json. The gate verifies the adapter and the sensing core that Sprint
# 4.1 accepted and builds nothing. It deploys twice: the operation test, every scenario once, and
# then, only when each functions, the operation continuous, LOOPS loops with the warm-up loop
# included. The control is the accepted Sprint 4.2 run, the newest or S42_RUN. Nothing is graded
# and no held-out episode is read while the service levels are proposed. There is no rehearsal
# target: tests/unit/test_advisor_demo_driver.py rehearses the driver on a host without a GPU.
accept-s4.3:
	bash scripts/accept_s4_3.sh $(if $(S42_RUN),--s42-run $(S42_RUN)) $(if $(LOOPS),--loops $(LOOPS))

# Sprint 4.4 gate: the KPI stream of a deployment. The gate verifies the adapter and the sensing
# core that Sprint 4.1 accepted and builds nothing. It deploys the demonstration as Sprint 4.3
# does, the operation test and then the operation continuous with LOOPS loops, with the
# aggregator of the stream beside every visit, replays the deployments it ran and those of the
# accepted Sprint 4.3 run, the newest or S43_RUN, and compares the live stream, the replayed
# stream and the scorecard of every visit. A count that disagrees and a fault of the feed fail
# it. No latency is graded from the stream. There is no rehearsal target:
# tests/unit/test_kpi_stream_driver.py rehearses the driver on a host without a GPU.
accept-s4.4:
	bash scripts/accept_s4_4.sh $(if $(S43_RUN),--s43-run $(S43_RUN)) $(if $(LOOPS),--loops $(LOOPS))

# Sprint 4.5 gate: the live page of a deployment. The gate verifies the adapter and the sensing
# core that Sprint 4.1 accepted and builds nothing. It plays the streams of the accepted Sprint 4.4
# run, the newest or S44_RUN, through the page server without hardware, then deploys the
# demonstration in the operation test and in the operation continuous with LOOPS loops, each with
# the page server beside it and a page attached from a second machine, regenerates every frame
# that the server sent from kpi.jsonl, archives a page of every scenario, of a wrap and of the
# table of verdicts, and measures short deployments with the page off, remote and local. It asks
# for a browser at three points and waits WAIT seconds for each. PNG=off archives the pages
# without pictures. Nothing is graded from the page. There is no rehearsal target:
# tests/unit/test_live_gui_driver.py rehearses the driver on a host without a GPU.
accept-s4.5:
	bash scripts/accept_s4_5.sh $(if $(S44_RUN),--s44-run $(S44_RUN)) $(if $(LOOPS),--loops $(LOOPS)) \
	    $(if $(PNG),--png $(PNG)) $(if $(WAIT),--viewer-wait $(WAIT)) $(if $(VIEWERS),--viewers $(VIEWERS)) \
	    $(if $(PORT),--port $(PORT)) $(if $(LOCAL_BROWSER),--local-browser "$(LOCAL_BROWSER)")

# Sprint 4.7 gate: the guard of the accepted demonstration, first sprint of the digital twin study. It runs
# both suites, the demonstration suite only where its receipt does not show a pass without a skip on the
# bytes of this tree, verifies the builds that Sprint 4.1 accepted and builds nothing. Its driver deploys
# three times, each time one warm-up loop and one graded loop of the operation continuous with the KPI
# stream on and the page off: once to record, once as the control of the unchanged tree, and once after the
# seeded faults. It writes experiments/demo/baseline.json only where the tree holds none and the gate ends
# ACCEPTED; a tree that holds one is checked against it. No tracked file is written: a fault is seeded in a
# copy of the tree. There is no rehearsal target: tests/unit/test_demo_guard_driver.py rehearses the driver
# on a host without a GPU.
accept-s4.7:
	bash scripts/accept_s4_7.sh

# The guard outside its gate, from Sprint 4.7 on the first and the last step of every gate of the study.
# Without CHECK the tree is compared with the baseline: no hardware and no build. CHECK=built verifies the
# builds and the recorded inputs of this host, CHECK=deployed deploys two loops and replays the reference
# records, and CHECK=lock says whether a run of the study may start. GUARD passes further arguments, for
# example GUARD="--record FILE".
demo-guard:
	isac/bin/python scripts/demo_guard.py $(or $(CHECK),static) $(GUARD)

# The demonstration outside its gate. Both targets are one runner, one loop and one visit: the
# operation is the only difference, and continuous is the one a deployment runs when none is
# named. DEMO passes further arguments, for example DEMO="--loops 4" or DEMO="--scenario
# concurrent". A deployment writes a new directory under results/runs and never into an old one.
# demo-show reports a finished deployment from its files and starts nothing: RUN names the
# directory (default: the newest), SHOW a replay, "--verify counts" or "--verify scorecard".
demo:
	isac/bin/python scripts/run_demo.py $(DEMO)

demo-test:
	isac/bin/python scripts/run_demo.py --operation test $(DEMO)

demo-show:
	isac/bin/python scripts/show_demo.py $(RUN) $(SHOW)

# The live page. demo-page is the deployment that is shown, with the page server beside it: it
# prints the address to open, on this host or through an SSH tunnel. The other three serve the page
# by hand and deploy nothing: gui follows a deployment that runs, gui-replay plays the recorded
# stream of a finished one and wraps from its last record to its first, and gui-fixture plays the
# smoke outputs of Sprint 0.3. Each binds to localhost and ends with Ctrl-C. GUI passes further
# arguments, for example GUI="--speed 4" or GUI="--evaluator on". gui-screens writes the page of
# every scenario of a finished deployment into the new directory OUT, with a picture of each
# where this host has a browser.
demo-page:
	isac/bin/python scripts/run_demo.py --gui on $(DEMO)

gui:
	isac/bin/python scripts/serve_gui.py --live $(RUN) $(GUI)

gui-replay:
	isac/bin/python scripts/serve_gui.py --replay $(RUN) $(GUI)

gui-fixture:
	isac/bin/python scripts/serve_gui.py --fixture $(GUI)

gui-screens:
	isac/bin/python scripts/serve_gui.py --replay $(RUN) --screens $(OUT) $(GUI)

# The KPI stream of a deployment, read from its files: it starts no process of a visit and needs
# no GPU. RUN names the deployment directory. Without KPI the stream that the aggregator wrote is
# compared with the scorecards of the visits; KPI="--read" prints one line per record, and
# KPI="--replay --output FILE" derives the stream again on the recorded times into a new file.
demo-kpi:
	PYTHONPATH=src isac/bin/python -m ocudu_cuda_isac.telemetry --run-dir $(RUN) $(if $(KPI),$(KPI),--verify)

# The MPS control daemon that the launcher of Sprint 4.1 uses: its pipe and its log lie under
# build/mps, apart from any daemon of the system.
mps-start:
	$(PYTHON) scripts/run_m1.py mps start

mps-status:
	$(PYTHON) scripts/run_m1.py mps status

mps-stop:
	$(PYTHON) scripts/run_m1.py mps stop

# What the sensing core adds to isac. Both use the interpreter of isac, and both honour
# PIP_CONSTRAINT: environments/sense-core-constraints.txt names the versions that were exercised.
core-env:
	isac/bin/python -m pip install onnx onnxruntime pybind11

core-env-tensorrt:
	isac/bin/python -m pip install tensorrt-cu13
	isac/bin/python scripts/native_core.py headers

core-probe:
	$(PYTHON) scripts/native_core.py probe

core-build:
	$(PYTHON) scripts/native_core.py build $(if $(TENSORRT),--tensorrt $(TENSORRT)) $(if $(JOBS),--jobs $(JOBS))

core-build-host:
	$(PYTHON) scripts/native_core.py build --host-only $(if $(JOBS),--jobs $(JOBS))

native-build-o3:
	$(PYTHON) scripts/native_ocudu.py build --patched $(if $(JOBS),--jobs $(JOBS))

adapter-build-o3:
	$(PYTHON) scripts/native_adapter.py build --o3

# The DU of Sprint 5.1: the gNB of the pinned source with the grant binding of native/ocudu_adapter/du
# and the ingress of native/ocudu_adapter/ingress, in a build directory of its own.
du-build:
	$(PYTHON) scripts/native_du.py build $(if $(JOBS),--jobs $(JOBS))

# The quick check of the DU: the gate of Sprint 5.1 without the two suites, without the rebuild of
# the adapters of the demonstration and without the guard's deployment. It holds the host while it
# builds and launches, it writes its evidence to results/runs/s51-quick-*, and it accepts nothing.
du-check:
	bash scripts/accept_s5_1.sh --quick $(if $(CONFIG),--config $(CONFIG)) $(if $(JOBS),--jobs $(JOBS))

# The steps of the workshop paper, I-01 to I-17 (docs/dev/DEVELOPMENT_INFOCOM_WS.md). One gate serves every
# step: scripts/ws_gate.sh reads experiments/infocom_ws/gates/i<NN>.json, in which the step names its unit
# modules, its build and its driver. It runs the static check of the guard with the sort of the gate of
# Sprint 5.1, the unit modules of the step alone, its build and its driver, and the checks built and deployed
# only where the step touched a native tree. It writes results/runs/i<NN>-<host>-<time>, and summary.txt in
# it, at most 80 lines, is what is sent back. check-i<NN> is the quick check beside the gate: it resolves the
# plan of the driver first, runs neither suite and accepts nothing. DRIVER passes further arguments to the
# driver of the step and WS to the gate, for example WS="--run-dir results/runs/i05-again".
#
# The demonstration suite, 25 minutes without a GPU, is run by no gate of a step unless it is asked for
# (2026-12-10): accept-i<NN> says in a NOTE line where the guard holds it as owed, and accepts the step on
# its own lines. accept-i<NN>-d is the same gate with --demo-check: it runs the suite where the sort of the
# gate says it is owed for a file that a deployment runs or that its tests are, and fails where it fails.
# Of two pattern rules that match a target, make takes the one with the shorter stem: accept-i05-d is the
# second rule with the stem 05.
accept-i%:
	bash scripts/ws_gate.sh --step i$* $(if $(JOBS),--jobs $(JOBS)) $(if $(DRIVER),--driver-args "$(DRIVER)") $(WS)

accept-i%-d:
	bash scripts/ws_gate.sh --step i$* --demo-check $(if $(JOBS),--jobs $(JOBS)) $(if $(DRIVER),--driver-args "$(DRIVER)") $(WS)

check-i%:
	bash scripts/ws_gate.sh --step i$* --check $(if $(JOBS),--jobs $(JOBS)) $(if $(DRIVER),--driver-args "$(DRIVER)") $(WS)

# The quiet host of rule 6, before a timed session of the campaign of the workshop paper (quiet_host.py, a
# utility of the dataset generation in the root of the checkout). The runner refuses a timed session of the
# campaign on a host that fails the quiet-host check of scripts/host_state.py: a compute client of the GPU, a
# desktop session or a graphics client, or a governor other than performance. quiet-plan says what keeps the
# host from being quiet and changes nothing. quiet closes the browsers and the programs of this user that hold
# the GPU, stops the display manager and the graphical sessions, a remote desktop among them, and sets the
# governor: it is asked from a login over SSH, which it never touches, and is refused from inside the desktop
# session. unquiet starts again what quiet stopped. QUIET passes options, for example QUIET=--keep-desktop.
.PHONY: quiet-plan quiet unquiet
quiet-plan:
	$(PYTHON) quiet_host.py plan

quiet:
	$(PYTHON) quiet_host.py quiet $(QUIET)

unquiet:
	$(PYTHON) quiet_host.py restore

# The collection of protocol W on this host, as one command that is left to run (scripts/ws_collect.py, workshop
# step I-16). collect-plan says what a call would run, in which order, and what it would ask of the host: it
# changes nothing and asks for no password. collect starts the sessions of the frozen runner one behind the
# other, from where the record of this host stands, until nothing is owed: the same command goes on after
# anything at all. It asks sudo once, at its start, makes every effort for a quiet host before the timed list
# and runs that list on the host as it is where the host cannot be made quiet, with a record beside the session
# (COLLECT="--quiet strict" refuses that, COLLECT="--quiet leave" changes nothing of the host). On the station
# it changes the state of MIG between its two sessions and records its files behind them. collect-status says
# what the record holds. collect-close, on the host that holds the dataset and behind every host, takes the
# copy of the station, indexes the dataset and writes the summary (COLLECT="--from USER@HOST:CHECKOUT" copies
# the directory of the station first).
.PHONY: collect-plan collect collect-status collect-close
collect-plan:
	$(PYTHON) scripts/ws_collect.py plan $(COLLECT)

collect:
	$(PYTHON) scripts/ws_collect.py run $(COLLECT)

collect-status:
	$(PYTHON) scripts/ws_collect.py status

collect-close:
	$(PYTHON) scripts/ws_collect.py close $(COLLECT)

# The reduction of protocol W, on the host that holds the dataset (scripts/ws_reduce.py, workshop step I-17,
# docs/interfaces/WS_REDUCTION.md). It launches nothing: no receiver, no sensor and no GPU client. ws-plan says
# what the step holds in the tree. ws-probe runs every reader on the records of this host and says shapes, files
# and reasons, and no count of a decision: it is what make check-i17 runs. ws-reduce forms metrics.json,
# findings.json and verdicts.json from the dataset, the five tables and Figure 2 by their recipes, the notes for
# the manuscript under results/infocom_ws/w1/manuscript and the claim map, in that order, and refuses a ledger
# that no commit holds. ws-evidence does all of it again in a clean checkout of the commit and compares every
# record byte for byte. ws-status says what of the step is written. ws-slot names the reduction in its slot of
# the protocol by the hash of its files, behind a change to one of them and before a number is reduced.
# REDUCE passes options, for example REDUCE="--results /mnt/records/infocom_ws". The targets run in isac where
# the checkout holds it, since the vector file of the figure is drawn with its matplotlib.
WS_PYTHON := $(if $(wildcard isac/bin/python),isac/bin/python,$(PYTHON))
.PHONY: ws-plan ws-probe ws-slot ws-reduce ws-evidence ws-status
ws-plan:
	$(WS_PYTHON) scripts/ws_reduce.py plan

ws-probe:
	$(WS_PYTHON) scripts/ws_reduce.py probe $(REDUCE)

ws-slot:
	$(WS_PYTHON) scripts/ws_reduce.py slot --write

ws-reduce:
	$(WS_PYTHON) scripts/ws_reduce.py all --write $(REDUCE)

ws-evidence:
	$(WS_PYTHON) scripts/ws_reduce.py evidence --write $(REDUCE)

ws-status:
	$(WS_PYTHON) scripts/ws_reduce.py status

# The environment of the released SRS chain, implementation index I-08 (docs/interfaces/SRS_BASELINE.md).
# isac-sdk holds the pinned NVIDIA Aerial ISAC SDK and what it pins, with its own CUDA libraries. It changes no
# package of the host or of isac (rule G7), nothing of the SDK is installed in isac, and the package of this
# project is never imported there: the two environments exchange files. It is made before make check-i08,
# whose unit modules launch it, and it is proven by: python scripts/run_srs_baseline.py verify
baseline-env:
	$(PYTHON) scripts/run_srs_baseline.py env $(if $(BASE),--python $(BASE)) $(foreach arg,$(PIP),--pip-arg=$(arg))

# The environment of the Framework's receiver, implementation index I-10 (docs/interfaces/FRAMEWORK_PUSCH.md).
# The pinned Aerial Framework is built in a copy of its tree under build/, in the container of its own
# Dockerfile. Nothing of it is installed in isac and no package of the host changes (rule G7); the two stacks
# exchange files. It needs docker with the NVIDIA runtime and, once, the network: the image, the dependencies
# that the configure step fetches and the large-file objects of the pin. It is made before make check-i10 and
# proven by: python scripts/framework_replay.py verify
framework-env:
	$(PYTHON) scripts/framework_replay.py env $(if $(UNTIMED),--untimed)

# The timed runner of implementation index I-10 on the PUSCH pipeline of the pin, for the cells of I-13: the
# pipeline tests of the pin, its reference vector in both execution modes, and the grant of the study in both
# modes, with engines in the soft-bit layout that the module of the pin declares (tests/integration/
# framework_timed.py: the accepted driver as it is, with its timed case replaced). It is a run of its own beside
# the gate of the step, takes the host by rule G5, and accepts nothing of I-10: the untimed part of the step is
# accepted without it. Its evidence is a new directory under results/runs. It needs no make framework-env again.
framework-timed:
	$(PYTHON) tests/integration/framework_timed.py --config configs/integration/framework_timed.json --host-free \
		--output-dir results/runs/i10-timed-$$(hostname -s)-$$(date -u +%Y%m%dT%H%M%SZ)/framework_pusch

# The short chain of a further host, implementation index I-12 (docs/interfaces/HOST_CHAIN.md). A host is a
# profile, configs/hosts/<hostname>.json, and the chain is a list, experiments/infocom_ws/hosts/chain.json: no
# target here names a host. host-carry runs on the reference host and stages what is copied by hash. host-chain
# runs on the further host: it is a job beside the gate of the step, resumes at the first gate that has not
# passed, holds the host by rule G5 while a gate launches, and fits no model. Its evidence is
# results/runs/i12-chain-<host>, and make accept-i12 reads it and launches nothing.
host-carry:
	isac/bin/python scripts/host_chain.py carry $(CARRY)

host-chain:
	isac/bin/python scripts/host_chain.py run $(if $(JOBS),--jobs $(JOBS)) $(CHAIN)

host-chain-status:
	isac/bin/python scripts/host_chain.py status $(CHAIN)

# Offline channel generation. The output directory must be new. VARIANT selects the Mitsuba variant.
VARIANT ?= llvm_ad_mono_polarized
STAMP := $(shell date -u +%Y%m%dT%H%M%SZ)

episode-pair:
	$(PYTHON) scripts/export_rt_episode.py --pair $(or $(CONFIG),configs/episodes/reference_pair.json) \
	    --output-dir $(or $(OUT),data/episodes/reference-pair-$(STAMP)) --variant $(VARIANT)

episode-set:
	$(PYTHON) scripts/export_rt_episode.py --set $(or $(CONFIG),configs/episodes/demo_set.json) \
	    --output-dir $(or $(OUT),data/episodes/demo-set-$(STAMP)) --variant $(VARIANT)

paper-baseline:
	bash scripts/run_spark_baseline.sh --profile paper --skip-build

spark-baseline:
	bash scripts/run_spark_baseline.sh
