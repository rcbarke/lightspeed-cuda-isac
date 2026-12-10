# The sharing controls with forced overlap

Implementation index I-05 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-05), selector `memory_paths`: a pass of [Sprint 5.5](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-5). Accepted on 2026-12-10 as a build acceptance: [the accepted run](#accepted-run), with [what the run changed](#what-the-run-changed). It builds the five sharing entries of the sensor's client, each read back from the MPS control interface or blocked with its reason, the two factors that force the two clients to overlap, and the overlap as it is measured. No memory path and no in-process cell: those stay with DT-19.

The receiver here is the staged harness of [Sprint 4.1](MPS_PACING.md), `pilot_ls` on its paced plan. The launcher takes its receiver by name, and I-11 launches the same cells on `du_gnb`, the gNB of record.

**What this family says.** What a sharing entry of the sensor's client does to the receiver and to the sensor on one offered schedule. Nothing is graded: every time is a distribution with its sample count. A cell is called a contention cell only where its measured overlap is not zero, and a cell whose overlap is zero compares nothing about contention. Nothing is said about detection: only the first submission of a window of the demonstration is a decision, and every other submission carries the label `load_only`.

## Why the two clients do not meet by themselves

A slot of the cell is 500 us. The receiver decodes a grid in about 180 us from its release, and the estimate of a slot is published when its decode is done. A window of the demonstration is the three uplink slots of one period, so it closes with the last slot of a burst. Its one submission takes about 140 us and runs in the slack behind the burst: the next decode starts 3.5 ms later. In the accepted arms of the demonstration no submission met a decode in 960 windows. A sharing entry that is compared on that schedule compares nothing.

## Two factors

| Factor | Values of the record | What it does | How it is built |
|---|---|---|---|
| `window_phase` | `third`, `first`, `second` | The slot of a burst at which a window of three consecutive uplink slots ends. `third` is the window of the demonstration. With `first` the window is the last two slots of one burst and the first of the next, so its submission is followed 500 us after its last release by the decode of the second slot | The plan reads the slots of one period, as its artifact names them, and is not changed. The sensor shows it every record under the slot that a window of the asked phase gives it, on a copy of the record header with the two sample times of the shown slot. The record of the carrier is read and never written |
| `sensor_load` | 1, 2, 4, 8 | How often the plan is submitted per window | After the decision of a window is collected, the records of that window are offered to the plan again and submitted again, one submission behind the other. The credits of the carrier return when the last one has completed |

**Resolved in the tree first, as the card asks.** `sense_host` cannot be configured so. Its window is bound to the period and to the slots of the artifact, in `sensor_loop` and in the plan, and it submits a window once. The two factors are therefore new files of the native core under rule G3, in `native/sense_core/overlap/`. No file of the core changed, the plan of the demonstration is what it was, and the acceptance names the rebuild of the core.

**The label.** A line is the decision of a window, with the label `window`, only where the phase is `third` and the submission is the first of its window. Every other line carries `load_only`: a window of another phase is a window the model was not trained on, and a repeat is the same decision again. `gpu_sharing.detection_count` refuses a line with `load_only`, and the driver checks that it does.

**A repeat is cut where it would break a window.** A record that is offered again starts a new history of the plan. Where a record of a later window was already read when a repeat is due, that repeat is not submitted, and it is counted as `repeats_cut`. So a cell under a load of 8 may submit fewer than 8 times per window, and its line says how many. The loop keeps the rules of the sensor loop of Sprint 3.6 for everything else: it reads every published record before it submits, never works through a backlog, closes a window that can no longer complete, and allocates, formats and writes nothing while records arrive.

**What is expected, and not assumed.** A record arrives when its decode is done, about 190 us after its release, and a submission takes about 140 us. With `first` and one submission, the submission ends about 330 us after the release of its last slot, before the next decode starts at 500 us. With `third` and a load, every repeat runs in the slack behind the burst. So neither factor alone is expected to overlap under MPS, and `first` with a load of 4 is: its third and fourth submission run while the next slot decodes. Each factor is varied alone because protocol W refuses a pair that differs in two keys, and the gate measures all four cells of `mps_default`. Whatever these numbers suggest, the line of a cell holds the count that was measured.

## The sensor process of the study

`native/sense_core/overlap/` holds two things.

| Part | What it is |
|---|---|
| `overlap_core` (`overlap_core.h`, `overlap_core.cpp`) | The two factors and the loop, host-free: C++17 and the headers of the core, no library of it and no CUDA. The plan is behind an interface, which the unit target binds to a double that keeps the window rules of the core |
| `sense_overlap` (`sense_overlap.cpp`) | The sensor process. It is `sense_host` with the two factors: the only consumer of one ring, the artifact, the plan, its units and the engine loaded as `sense_host` loads them, warm before it attaches. It takes the command line of `sense_host`, and `--window-phase NAME` and `--sensor-load N` beside it |

`sense_overlap` is built inside a build of the core and lies beside `sense_host`. `sense_host`, `sense_feed` and the library of the core are built from the files they were built from. The receipt of the core binds every file of the tree, so the files of the directory are in it, and a rebuild is owed once the patch is applied: `make core-build`, which the gate runs. `sense_overlap --build` names the sources of its build, and the driver refuses a tool of other sources than the receipt.

The nine unit cases of `overlap_core_test` run in every build of the core and on their own (`tests/unit/test_memory_paths.py` builds them with a C++17 compiler alone): `phase_slots`, `phase_times`, `one_per_window`, `load_repeats`, `labels`, `backlog`, `stale`, `bounded`, `refusals`.

**Files of a sensor.** After the producer said that no record follows:

| File | Record | Holds |
|---|---|---|
| `submissions.jsonl` | `sense-overlap-submission/v1`, one line per submission of the plan | `window` and `repeat` of `of`, the `label`, the `window_phase`, the status, the episode, the three contributing records each with its true slot and the slot the plan was shown, the logit, and the marks `t_notify_ns`, `t_submit_ns`, `t_ingest_ns`, `t_kernels_ns`, `t_engine_ns` and `t_decision_ns` on the host's monotonic clock |
| `overlap.json` | `sense-overlap-report/v1` | The factors, the window with its shift, the artifact, the runtime with the engine, the counts (`windows`, `submissions`, `repeats`, `repeats_cut`, `gap`, `stale_skipped`, the labels), the counts of the plan, and `client`: the process identifier, the environment variables of an MPS client as this process saw them, and `multiprocessors`, which the CUDA runtime reports for the context of this process |

It writes no `decisions.jsonl`: a reader of a cuSense sensor does not take its output for one. `gpu_sharing.open_overlap` verifies the lines against the report: the counts, the labels, the order of windows and repeats, the shown slots against the true ones, and the order of the marks.

## Five entries, and what is read back

Each entry is set on the sensor's client and never on the receiver. Both launchers start the sensor first, wait until its context exists and its engine is warm, read the daemon once, and only then start the receiver. The daemon of a cell uses that order: what is set for the sensor is set and read back before the sensor starts, and what is restored for the receiver is restored and read back inside that one reading.

| Entry | The daemon each of its cells starts from | Before the sensor starts | Before the receiver starts | Blocked where |
|---|---|---|---|---|
| `mps_default` | Ended and started again | Nothing is set. The default active thread percentage is read and is 100. The default client priority is read | Nothing | The daemon does not answer. This entry is the base of every pair: blocked, it fails its case |
| `mps_priority` | Ended and started again; the default client priority reads 0 | `set_default_client_priority 1`, read back as 1. The sensor names `CUDA_MPS_CLIENT_PRIORITY=1` | `set_default_client_priority 0`, read back as 0 | The release does not answer `get_default_client_priority`, or a value does not read back |
| `mps_thread_pct` | Ended and started again | `set_default_active_thread_percentage 50`, and `set_active_thread_percentage <server> 50` for a server that exists, each read back. The sensor names `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50` | One server is listed and reads 50. It is set to 100 and read back, and so is the default. A client keeps the limit it was created with | A value does not read back, or the server cannot be raised again, which would limit the receiver as well |
| `mps_static_sm` | Ended, and started with `-S` | Once per cell: `lspart`, `sm_partition add <GPU UUID> <chunks>` for half of the chunks, and `lspart` again, which lists the partition with its chunks. The sensor names `CUDA_MPS_SM_PARTITION` | `lspart`, while the sensor is the one CUDA process of the launch: its partition is in use | The daemon does not start with `-S`, the table names no device, no partition is created, the partition is not in use while the sensor runs, or the receiver does not run without a partition. **On the Spark: blocked**, the control of the installed release does not know `-S` |
| `time_slicing` | Ended. No daemon answers on the pipe directory of this checkout, and none at the default location | Nothing: both processes start outside any daemon | Nothing | A daemon answers at the default location |

**Blocked, never a silent default.** Where a read does not give what was set before a process exists, the launcher starts nothing and its record has the status `blocked`. Where it does not read back between the sensor and the receiver, the launch ran and its record has the status `not_read_back`. In both cases the cell is a blocked cell of the matrix with what the control interface was asked and what it answered, none of its launches is a run of the entry, and the case of the entry passes with one line that begins `BLOCKED CELL`. The cells of the entry behind a blocked cell are blocked with its reason and not tried: what a release does not offer, it does not offer a second time. What was set for the sensor is taken back in every case.

**The receiver of `mps_static_sm`.** The entry is on the sensor's client alone, so the receiver names no partition (`"receiver": "unpartitioned"` in the record). The documentation of MPS does not say whether a client without a partition runs beside a daemon with static partitioning, and nothing is assumed: the first launch of a cell, which has no sensor, shows it. Where that launch does not run clean, the cells of the entry are blocked with what the launch said and the last lines of its log. A launch of this step is given three minutes in place of the fifteen of Sprint 4.1, so that a receiver that does not start costs minutes. The record declares `"receiver": "complement"` as the alternative: the receiver is given the chunks that the partition of the sensor leaves. That is a setting on the receiver, and choosing it is [a reading to confirm](#readings-of-the-card-to-confirm). The accepted run did not reach this question: the daemon of the Spark's release does not start with `-S`.

**Every cell starts from its own state.** `Daemon.open_cell` ends the daemon and starts it again for each cell, so that no server, no default and no partition of another cell is left, and every launch of a cell reads the state again before it starts. After the sweep, in a `finally` of the driver, `Daemon.restore_default` starts the daemon of the default state again and reads back the percentage 100, the priority and an empty client list: a deployment of the demonstration follows the gate.

What the control interface prints is read strictly: one number for a percentage, `0` or `1` for a priority, `<GPU UUID>/<partition>` for a new partition, and the rows of `lspart` by their columns. Anything else is no value, and an entry that expects one is blocked with the text that was printed. One column is read loosely, because the documentation of MPS shows it with a dash alone: the clients of a partition. A partition is in use where that column holds something else than a dash or a zero. Whether it names the process identifier of the sensor is recorded beside it and decides nothing.

## Launcher

`scripts/run_sharing.py` is a tool of the study and no shared tool of the demonstration. `scripts/run_m1.py` and `scripts/run_du.py` are not edited: each takes its MPS daemon as an object, and the launcher hands it the daemon of a sharing cell.

| Receiver | Launcher that is called as it is | Used by |
|---|---|---|
| `staged_harness` | `run_m1.launch` | This step |
| `du_gnb` | `run_du.launch` | I-11 |

A launch is a `sharing-arm/v1` specification: the receiver, the entry with its parameters, the arm, the overlap setting, and the specification of the inner launcher. It is refused before anything is asked or started where the arm with a sensor names no overlap setting, the sensor is not started with `--window-phase` and `--sensor-load` of its cell, a process names a variable of an MPS client itself, or another entry than `time_slicing` starts its processes outside the daemon. The record of a launch is `sharing-launch/v1`: the status `launched`, `blocked` or `not_read_back`, every exchange with the control interface as a step with its command, its answer, the value read and the value expected, the partitions, the environments that were added, and the record of the inner launcher.

```sh
python scripts/run_sharing.py state      # what the daemon of this checkout reads back now
python scripts/run_sharing.py restore    # the default state, started again and read back
python scripts/run_sharing.py arm --spec FILE --record FILE
```

The arms are those of the cell list of protocol W. On the staged harness `tap_off` is the arm `dsp_only` of Sprint 4.1, `capture_only` its arm of that name with `obs_tail` on both rings, `sensor_only` its arm `ai_only`, where `sense_feed` replays the records that the capture-only arm of the same cell kept, at the pace of their slots, and `concurrent` its arm of that name with `sense_overlap` on the O3 ring and `obs_tail` on the other.

## Cells and pairs

`experiments/infocom_ws/sharing/sharing.json` is the record `ws-sharing/v1`: [its page](../../experiments/infocom_ws/sharing/README.md). A cell of a launch is the planned cell `f7-20-mps_default` of the cell list with its entry and the two factors, and its name is `f7-20-<entry>-<phase>-x<load>`. Every pair goes through the pair checker of protocol W and differs in one of `gpu_sharing`, `factor.window_phase` and `factor.sensor_load`.

| Configuration | Schedule | `mps_default` | Each other entry | Cells, pairs, launches |
|---|---|---|---|---|
| `configs/integration/memory_paths.json`, the gate | 8 validation pairs: 384 releases and 128 windows per launch | `third-x1`, `first-x1`, `third-x4`, `first-x4` | `third-x1`, `first-x4` | 12, 11, 61 |
| `configs/integration/memory_paths_check.json`, the quick check | 4 validation pairs | `third-x1`, `first-x1`, `first-x4` | `first-x4` | 7, 6, 36 |

Every cell has one warm-up launch that is no sample, because the first client of a daemon that was just started pays for its server, and then its own four arms: `tap_off`, `capture_only`, `sensor_only` and `concurrent`. `sense_host` runs once more, on the records that the base cell kept. The pacing, the rings, the estimate, the receiver and the CPU sets are those of `configs/integration/mps_pacing.json`, which is not edited: the driver changes the episodes, the repetitions and the reader of the other ring of a copy, and the accepted driver checks that copy. The cell list of protocol W is not rewritten by this step. I-11 writes the cells of F7 that the campaign runs, at both cells.

## The overlap, measured

A decode is an interval from its start to its callback, as the release lines of the receiver hold it. A submission is an interval from `t_submit_ns` to `t_engine_ns`, as the lines of the sensor hold it. Both are on the host's monotonic clock. `gpu_sharing.measure_overlap` gives the fraction of submissions whose interval intersects a decode interval, with both counts, the number of decodes that were met, and the time an overlapping submission shared the device, as a distribution. Two intervals that only touch do not overlap. With decodes from 0 to 180 us and from 500 to 680 us, a submission from 150 to 290 us overlaps the first by 30 us and one from 200 to 340 us overlaps none, and four submissions of which one overlaps give 0.25.

## Files of a run

```text
results/runs/i05-<host>-<time>/memory_paths/
  sharing_matrix.json          the record of the step, sharing-matrix/v1
  grade.json  grade.txt  manifest.json
  pacing-config.json           the configuration that the accepted driver checked
  <run>/plans/                 the replay plan and the one offered schedule
  <run>/arms/<entry>/<phase>-x<load>/           one directory per cell
      warmup-0/ tap_off/ capture_only/ sensor_only/ concurrent/
          spec.json  launch.json   the specification and the record of the launch
          native/                  the output of the receiver
          sensor/                  submissions.jsonl and overlap.json
          tail-o2/ tail-o3/        the archives of obs_tail
  <run>/arms/mps_default/third-x1/reference-sense_host/
```

`sharing_matrix.json` holds for each cell: its entry and its factors, the cell it is paired with and the key they differ in, the status `executed` or `blocked` with the reason, the setting read back with every step, the environment and the multiprocessors of the sensor's client, the measured overlap and `contention_cell`, the radio side of the arms `tap_off`, `capture_only` and `concurrent` with the PUSCH service time as a distribution, the decodes against the arm with the tap off, and the sensor beside the receiver and alone with its counts and its times. Beside the cells: the state of the daemon that every cell started from, the pairs, the blocked cells, the contention cells, the parity with `sense_host` and the default state as it was read back.

## Gate

```sh
make check-i05       # the quick check, on the applied patch: under 3 min
make accept-i05      # the acceptance, on the commit: about 8 min. It never runs the demonstration suite
make accept-i05-d    # the same gate with the demonstration suite where it is owed: about 26 min more
```

Both run the unit modules of the step and `tests/test_plan_documents.py`, the guard's check `static`, and the rebuild of the sensing core, `scripts/native_core.py build`. Since the acceptance, the unit modules of the step are four: its own two, and `tests/test_ws_gate.py` and `tests/test_suites.py`, because the acceptance changed the lean gate and the list of deferred tests, and a gate tests what its step changed. Those two add about 25 s. The quick check then resolves the plan of the driver and runs it on `memory_paths_check.json`. The acceptance runs it on `memory_paths.json` and adds the guard's checks `built` and `deployed`, because the patch adds files to a native tree. `built` says that `sense_host` has other bytes than the baseline, as a core that grew has, and `deployed` replays the reference. Where the guard holds the demonstration suite as owed, `make accept-i05` says so in a `NOTE` line and does not run it; `make accept-i05-d` does ([decided with this step](#what-the-run-changed)).

| Case | What passes |
|---|---|
| `build` | The build case of the accepted driver, and: the receipt of the core binds the five files of `overlap/`, and `sense_overlap` lies beside `sense_host`, names the sources of that build and asks the CUDA runtime what its context sees |
| `control`, `schedule` | The cases of the accepted driver, as they are: the Sprint 3.6 run with its engine, the artifact, the validation entries, and one replay plan with one offered schedule |
| `cells` | The record, the cells of the launch and their pairs, each differing in one key |
| One per entry | `setting`: every cell from its own state of the daemon, everything that was set read back in every launch, and the label of the sharing proven by one reading of the client list. `arms`: every launch of every cell ended clean, every released grid gave the bytes of its transport block with a true CRC on the resident CUDA path, and the arms that skipped no release decoded the same opportunities with the tap off and on. `cell <phase>-x<load>`: the windows and submissions of the sensor, the labels, the measured overlap, and, recorded and not graded, the times. Or one line `blocked` that names its cells |
| `parity` | `sense_overlap` with the phase `third` and one submission per window gives the logit of `sense_host` on the same kept records, within 1e-6 |
| `restore` | The default state of the daemon, read back after the sweep |
| `record` | `sharing_matrix.json` holds every cell of the launch, executed or blocked |

A summary of a gate holds 80 lines. The grade of this driver is 30 lines for the gate and 25 for the quick check, and fewer where an entry is blocked: the checks of an accepted case are kept one by one in `grade.json` and said in one line, a failed check is always printed whole, and a cell is one line of at most 600 characters. In the line of a cell, times are in microseconds as median, 99th percentile and largest value, each with its sample count. Every line is one line of printable ASCII, whatever a tool printed into its reason: a line break of an answer is written ` | ` and a byte that is no printable text as its escape, such as `\x00`.

## Accepted run

`i05-spark-ecf8-20261210T194045Z` on `spark-ecf8`, at commit `33d3100`, 2026-12-10. A build acceptance: nothing is graded.

**The verdict, as it is on record.** Every line of the step passed. The last line of the gate reads `NOT ACCEPTED`, for one line that is no line of this step: the gate ran the demonstration suite, because `scripts/run_tests.py` had other bytes than at the suite's last pass on the host, from a patch of the same day, and one of its 975 tests failed. That test, of Sprint 4.7, pins a count of its own tree and fails since I-02 added three grant records. The step was accepted on 2026-12-10 on that evidence, by decision and not by the last line of the gate. [What the run changed](#what-the-run-changed) says what was corrected with the acceptance.

| Part of the gate | What it showed |
|---|---|
| Unit | 63 cases, none skipped: 53 of the step and the 10 of the plan documents |
| Core rebuild | 54 unit cases with the device vectors, none skipped, no warning: sources `f9d6538a3fa67393`, TensorRT 11.5.0.63, CUDA architecture 121 |
| `built` | The six tools of the adapter have the bytes of the baseline. `sense_host` and `sense_engine` have other bytes, as a core that grew has, and `sense_host --registry` names the nine units of the cuSense plan with the hashes of the baseline |
| Driver | 12 of 12 cases, 34 of 34 checks, hardware gate closed: 10 cells executed, 2 blocked, 4 contention cells. 61 launches and the reference in 4 min 49 s |
| `deployed` | 16 visits, 13,406 of 13,406 released blocks decoded to their bytes, the 78 counts of the baseline, and `sense_host` of this tree gave each of the 319 reference windows the logit of the baseline, largest difference 0. 2 min 44 s |
| Demonstration suite | 975 ran and 1 was deferred: 1 failed, in 26 min 5 s of the 33 min 45 s of the gate. The step's own part of the gate took 7 min 39 s |

The quick check before it, `i05-check-spark-ecf8-20261210T193745Z`, passed on the applied patch in 2 min 47 s: 12 of 12 cases, 30 of 30 checks, 36 launches of 4 validation pairs.

**What each entry read back.**

| Entry | Read back from the MPS control interface | The sensor's own context |
|---|---|---|
| `mps_default` | The default active thread percentage 100.0, and the server at 100.0 | 48 multiprocessors, and no variable of an MPS client |
| `mps_priority` | The default client priority 0 when the cell opened, 1 before the sensor started and 0 before the receiver started | `CUDA_MPS_CLIENT_PRIORITY=1`, 48 multiprocessors |
| `mps_thread_pct` | The server and the default at 50.0 before the sensor started; one server, at 50.0, when the context of the sensor existed; the server and the default at 100.0 before the receiver started | `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`, and **24 of the 48 multiprocessors**: the limit reached the context of the sensor |
| `mps_static_sm` | **Blocked.** `nvidia-cuda-mps-control -d -S` of the driver 580.178.04 ended with the status 0, printed `Unrecognized option` with its usage text, and started no daemon: the installed release has no static partitioning. Both cells are blocked cells of the matrix with that answer, and nothing ran in their place | |
| `time_slicing` | No daemon on the pipe directory of the checkout, and none at the default location | 48 multiprocessors, and no variable of an MPS client |

After the sweep the daemon was started again and read 100.0, 0 and an empty client list. Whether the server honours a client priority is not shown by a read-back, and one launch per arm does not separate it from the scatter between launches.

**The overlap, measured.** 8 validation pairs: 384 releases and 128 windows per launch, 112 where a window ends at the first slot of a burst. One launch per arm.

| Cell | Windows of the sensor beside the receiver | Submissions | That met a decode | Decodes met | Time shared by an overlapping submission, us: median, p99, largest |
|---|---|---|---|---|---|
| `mps_default`, `third-x1` | 128 of 128 | 128 | 0 of 128, 0.000 | 0 of 384 | - |
| `mps_default`, `first-x1` | 112 of 112 | 112 | 0 of 112, 0.000 | 0 of 384 | - |
| `mps_default`, `third-x4` | 128 of 128 | 512 | 0 of 512, 0.000 | 0 of 384 | - |
| `mps_default`, `first-x4` | 112 of 112 | 448 | **202 of 448, 0.451** | 113 of 384 | 87.8, 191.1, 194.5 |
| `mps_priority`, `third-x1` | 128 of 128 | 128 | 0 of 128, 0.000 | 0 of 384 | - |
| `mps_priority`, `first-x4` | 112 of 112 | 448 | **186 of 448, 0.415** | 113 of 384 | 91.2, 198.1, 268.4 |
| `mps_thread_pct`, `third-x1` | 128 of 128 | 128 | 0 of 128, 0.000 | 0 of 384 | - |
| `mps_thread_pct`, `first-x4` | 112 of 112 | 448 | **199 of 448, 0.444** | 112 of 384 | 125.1, 186.9, 186.9 |
| `mps_static_sm`, `third-x1` | Blocked | | | | |
| `mps_static_sm`, `first-x4` | Blocked | | | | |
| `time_slicing`, `third-x1` | 128 of 128 | 128 | 0 of 128, 0.000 | 0 of 384 | - |
| `time_slicing`, `first-x4` | 109 of 112 | 436 | **379 of 436, 0.869** | 215 of 381 | 74.0, 405.4, 624.8 |

Each factor alone gave no overlap, in every entry that ran: neither a window that ends at the first slot of a burst with one submission, nor four submissions behind the burst. Together they did, as the times had suggested: under MPS 41.5 to 45.1 percent of the submissions met a decode, and without a daemon 86.9 percent. In `first-x1` of `mps_default` a submission began a median of 10.8 us after the decode of the last slot of its window had finished, 14.3 us at most, and it ended a median of 189 us before the next decode began, 16.6 us at the least; in `third-x1`, 3.69 ms before. So `first-x1` is no contention cell here, and it lies near the edge: the quick check of the same hour, on half the schedule and a busier host, measured 15 of its 56 submissions inside the next decode. The line of a cell holds what its launch measured, and a cell is a contention cell by that count alone.

**Times, recorded and not graded.** In us, as median and 99th percentile, of one launch per arm.

| Cell | Sensor latency beside the receiver | Sensor latency alone | One submission on the device, beside | PUSCH service beside the sensor | PUSCH service, capture only | PUSCH service, tap off | Releases skipped, late starts, overruns beside the sensor |
|---|---|---|---|---|---|---|---|
| `mps_default`, `third-x1` | 140.9, 158.9 | 139.1, 174.6 | 121.5, 139.5 | 179.1, 196.7 | 179.0, 197.8 | 179.6, 192.9 | 0 of 384, 0, 0 |
| `mps_default`, `first-x1` | 142.0, 151.3 | 140.5, 206.7 | 121.4, 130.3 | 176.0, 189.1 | 176.5, 264.8 | 176.5, 227.9 | 0 of 384, 0, 0 |
| `mps_default`, `third-x4` | 141.4, 167.8 | 138.6, 150.5 | 119.3, 124.9 | 180.3, 198.2 | 176.6, 238.0 | 184.8, 196.3 | 0 of 384, 0, 0 |
| `mps_default`, `first-x4` | 141.4, 322.9 | 139.2, 149.6 | 121.7, 271.3 | 178.9, 206.3 | 177.7, 195.3 | 183.2, 196.4 | 0 of 384, 0, 0 |
| `mps_priority`, `third-x1` | 141.6, 167.4 | 139.2, 176.8 | 121.7, 140.6 | 179.3, 191.9 | 180.7, 198.3 | 184.1, 251.2 | 0 of 384, 0, 0 |
| `mps_priority`, `first-x4` | 142.0, 183.8 | 138.6, 162.7 | 121.8, 271.3 | 180.4, 258.1 | 179.5, 261.3 | 181.8, 199.9 | 0 of 384, 0, 0 |
| `mps_thread_pct`, `third-x1` | 153.1, 236.5 | 151.4, 174.8 | 132.1, 211.4 | 177.1, 251.6 | 176.6, 191.9 | 176.0, 185.7 | 0 of 384, 0, 0 |
| `mps_thread_pct`, `first-x4` | 153.3, 161.4 | 151.0, 165.8 | 132.6, 274.4 | 183.5, 200.6 | 180.6, 197.7 | 180.6, 192.6 | 0 of 384, 0, 0 |
| `time_slicing`, `third-x1` | 216.5, 389.7 | 141.1, 350.3 | 192.8, 349.6 | 173.6, 559.0 | 176.5, 355.1 | 181.4, 392.5 | 0 of 384, 10, 10 |
| `time_slicing`, `first-x4` | 437.4, 545.5 | 334.2, 401.7 | 227.9, 502.0 | 287.8, 808.0 | 180.7, 422.3 | 180.6, 462.0 | 3 of 384, 18, 37 |

In the contention cell under MPS the PUSCH service time beside the sensor is 178.9 to 183.5 us in the median, against 180.6 to 183.2 us with the tap off, and its 99th percentile is 200.6 to 258.1 us against 192.6 to 199.9 us. Without a daemon it is 287.8 us in the median and 808.0 us at the 99th percentile, against 180.6 and 462.0 us, with 3 of 384 releases skipped, 18 late starts and 37 overruns. Under `mps_thread_pct` the sensor's median is 151.0 to 153.3 us in its four launches, where the four of `mps_priority` and the eight of `mps_default` give 138.6 to 142.0 us. These are single launches of 384 releases. They state that each control ran and what was measured once, and no cost of an entry: the 99th percentile of the arm with the tap off alone runs from 185.7 to 251.2 us across the cells under MPS. I-11 repeats the cells on the gNB of record.

Over the 30 arms with a receiver, 11,517 of 11,517 released grids gave the bytes of their transport block with a true CRC on the resident CUDA path, 3 of 11,520 offered releases were skipped, and every arm that skipped none decoded the opportunities of its arm with the tap off.

**Parity.** `sense_overlap` with the phase `third` and one submission per window scored the 128 windows that `sense_host` scored on the same kept records, with logits 5.0e-08 apart at most, 1e-06 allowed, and no decision that differs.

**What a development host could not show, and what the Spark answered.** `sense_overlap` links with CUDA and TensorRT, and its context reports its multiprocessors under MPS, 48 or the 24 of the limit. The release takes `set_default_client_priority` and reads it back. A server can be limited and raised again, and the default with it. The daemon does not start with `-S`, so what `lspart` prints and whether a receiver runs without a partition stay unanswered on this release. Every arm ran under the four entries that the release offers, and the overlap was measured in each.

<a id="what-the-run-changed"></a>

**What the run changed.** Three things, each with this acceptance.

1. **No line of the driver reached the summary.** The answer of `nvidia-cuda-mps-control` to `-S` holds a NUL byte and line breaks, and the launcher put it into the reason of the blocked cells as it came. One line of `grade.txt` therefore held a NUL byte, `grep` read the file as binary, and the gate counted 27 graded lines, passed the grade from `grade.json` and showed none of them: the summary of both runs holds the line of the grade and no line of a cell. The cause was read from the returned `grade.txt`. Corrected in three places: `gpu_sharing.printable` makes what a tool printed one line of printable ASCII before it enters a step or a reason; the driver writes every line of its grade through it; and the gate reads a grade as text, leaves out a byte that is no printable text and counts it in a `NOTE`. Replayed on the returned grade: the gate of that day shows 0 of its 27 lines, the corrected writer gives 27 lines that the same gate shows, and the corrected gate shows 27 of 27 on the returned file as it is.
2. **The gate ran the demonstration suite, 26 minutes, for a file of another patch.** Decided on 2026-12-10: the gate of a step never runs the suite. `make accept-i<NN>` says in a `NOTE` line where the guard holds it as owed, and `make accept-i<NN>-d` runs it there, with `--demo-check`. [Which tests run where](../dev/TESTING.md)
3. **The one failure of the suite is no fault of the demonstration.** `test_a_rehearsal_writes_the_record_and_passes_every_case_and_leaves_the_hardware_gate_open` of `tests/unit/test_demo_guard_driver.py` pins the line in which a record of its tree freezes 10 files. A record freezes every grant record of `configs/grants/`, and the tree holds three more since I-02, so the rehearsal says 13, as it should. It printed no `FAIL` line, and the 30 other lines that the test pins are in its output. The module is frozen by rule G9, so the test is deferred in `tests/suites.json`, as the first test of that kind was on the same day, until the next amendment of the baseline. The suite has therefore not passed on this tree and stays owed: `python scripts/run_tests.py --suite demo --module tests/unit/test_demo_guard_driver.py` runs the six other tests of the module alone.

## What a development host showed

On an x86-64 host without a GPU, without MPS and without the builds of the Spark:

- `native/sense_core/overlap/` builds on its own with a C++17 compiler without a warning and passes its nine cases. The host twin of the whole core builds with the directory in it: 51 cases, none skipped, no warning, and `sense_overlap` links.
- With the real plan of the host twin on synthetic records: `sense_overlap` with `third` and one submission scores the same 12 windows as `sense_host`, with logits 4.1e-11 apart at most. With `first` and `second` the plan accepts every shown header, and 10 of 12 windows are submitted, the first window of each episode being a gap. A load of 4 gives 48 submissions of 12 windows with one logit per window. On a live ring fed by `sense_feed`, `first` with a load of 8 closed cleanly. The plan made no device call while a window was open in any of them.
- The branch of `sense_overlap` that asks the CUDA runtime passes the compiler's syntax check against the runtime header, with the warnings of the build.
- The launcher on a double of the MPS control interface: each of the five entries sets, reads back and restores in the stated order, and every refusal makes a blocked record. The two unit modules of the step pass, none skipped: 53 cases as built, and 54 with the acceptance.
- The parity case joins real lines of both tools. The driver resolves with `--plan` on both configurations. The guard's check `static` passes.

**What it could not show.** The link of `sense_overlap` with CUDA and TensorRT, and what its context reports under MPS. Every answer of the MPS control interface on the GB10: whether the installed release takes `set_default_client_priority`, whether a server can be limited and raised again, whether the daemon starts with `-S`, what `lspart` prints there for a partition in use, and whether a receiver without a partition runs beside it. The accepted run of Sprint 4.1 read `100.0` and `0` for the two defaults on this release, and the accepted records hold no other answer of these. The arms under each entry, and every measured overlap. Each of these ends as a passed check, as a blocked cell with what was answered, or as a failed check with the reason in its line.

## Readings of the card, to confirm

The step was accepted with these readings as they were built. The third was not reached on the Spark, whose release starts no daemon with `-S`.

1. **The factors are a process of their own.** `sense_overlap` is built beside `sense_host` from new files, and `sense_host` is not changed. In a launch specification of `scripts/run_m1.py` it carries the kind `sense_host`, because that launcher has a fixed list of kinds and is not edited.
2. **An entry is set through the daemon and named by the sensor.** For `mps_priority` and `mps_thread_pct` the default of the daemon is set before the sensor starts and restored before the receiver starts, each read back, and the sensor names the same value in its environment. The read-back that the card asks for is the one of the daemon: the control interface reports no value per client.
3. **The receiver of `mps_static_sm` names no partition.** Where the release does not run it so, the entry is blocked and not run with `complement`.
4. **The shares are 50 percent**, the value of the contention controls of Sprint 4.1, for the thread percentage and for the partition alike.
5. **The other entries run two cells each in the gate**, `third-x1` and `first-x4`, and `mps_default` four. `second` and the loads 2 and 8 are in the record and in no launch of this gate: I-11 and the rehearsal of I-15 take them from the record.
6. **A repeat that would break a later window is cut and counted**, so a load is an upper bound of the submissions per window.
7. **One launch per arm.** An arm of a cell is one launch of about 128 windows. A cell states that its control runs and what was measured once, and no cost of an entry: I-11 repeats the cells.
8. **The daemon is left running in the default state.** After the sweep it is ended, started again and read back, and it is not ended a second time: the deployment of the guard and the next gate find it as a deployment starts it.

## Left to the twin, and to later steps

The memory paths, the payloads, the wait modes, the in-process control cell, the captured graph, the weighted time slicing, the memory limit, the stream priority of the receiver and the sensor's release stay with DT-19. The cells on the gNB of record and at `ota_100mhz` are I-11 and the rehearsal of I-15, and `mig` is I-13.

## Where to start when the gate fails

| What the summary says | Where to look |
|---|---|
| The build fails, or `build study sensor` | `core-build.log` of the run. `sense_overlap` is built by `native/sense_core/overlap/CMakeLists.txt` inside the core |
| A line `BLOCKED CELL` | No failure. The reason holds the command and the answer. The steps are under `daemon_states` and in the row of the cell in `sharing_matrix.json` |
| The summary holds the line of the grade and no line of a case | `memory_paths/grade.txt` of the run holds them. The gate says in a `NOTE` how many bytes of it are no printable text; a driver writes none |
| `mps_default blocked`, as a FAIL | The daemon of this checkout did not answer in the default state: `python scripts/run_sharing.py state` |
| `<entry> arms`, launches that did not run clean | The line names the launch by its place, and the NOTE lines under it hold the last lines of the log of the process. Then `arms/<entry>/<cell>/<arm>/launch.json` and the logs beside it |
| `<entry> setting`, a label that is not proven | `launch.json` of the launch, part `launch.sharing`: the reading of the client list and why it names no client |
| `cell ...`, fewer windows than expected | `sensor/overlap.json` of the launch: `counts.gap`, `counts.stale_skipped` and `counts.rejected`. A rejected record is a shown header that the plan refused |
| `parity same score` | `arms/mps_default/third-x1/reference-sense_host/` against `arms/mps_default/third-x1/sensor_only/` |
| `restore default state` | `python scripts/run_sharing.py restore`, then `state` |
| `driver`, with a file `driver-error-<case>.txt` | The traceback in that file of the run directory |
