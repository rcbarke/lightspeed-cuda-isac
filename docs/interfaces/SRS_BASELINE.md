# The released SRS chain as the baseline

Implementation index I-08 of [the workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-08), selector
`srs_sdk_baseline`: a lean pass of [S6.15](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-15) with the rows of that
family in [S6.7](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-7). **Accepted on 2026-12-11 as a build acceptance:
[the accepted run](#accepted-run).** Nothing on this page is a result: the step runs on validation entries, and
it grades nothing. [What the paper can state of it](#what-the-paper-can-state), and what it cannot, is listed
with the run. A half step behind it, I-08.5, states the pair at four intervals and the alerts of
the released chain at the target: [the half step](#the-half-step). **It was accepted on 2026-12-11
as a build acceptance, on its second run: [the accepted run of the half step](#accepted-run-of-the-half-step).**

The released chain is the detection of the NVIDIA Aerial ISAC SDK, pinned at v1.1.0,
`c8c4f2ceadddccd744165030de7ed379a9ad0db8`. It is the arm that the chain of this project is compared with in
family F4, so the step is built to one rule: **the baseline is run as it was released, and it is frozen before
this project's chain is fitted.** The SDK runs in an environment of its own, from its own command, on a trace
that its own writer wrote. Nothing of it is installed in `isac`, the package of this project is never imported
in its environment, and no sensing is done in the adapter between the two.

## What was read at the pin

Read in the source of the pinned commit, and exercised on a development host with the SDK on the CPU.

| Question | Answer at v1.1.0 |
| --- | --- |
| How is it installed | `pip install -e ".[measured]"`, with the versions of its `requirements.txt`: torch 2.13.0, NumPy 2.4.6, SciPy 1.17.1, array-api-compat 1.15.0, matplotlib 3.11.1, msgpack 1.2.3, tqdm 4.69.0, pytest 9.1.1. One of its own packaging tests asks for the editable form. Validated by NVIDIA on Python 3.12 with CUDA 13.0, on the GH200 and on the DGX Spark. |
| What reads a capture | `aerial-isac detect-measured --capture FILE`, with `--carrier-hz` and `--scs-hz` where no network file is given. It names a link by the IMSI of its UE, which `ue_map.csv` beside the trace holds: without one it decides on no UE. |
| The trace | E3 replay trace 1.2.0. One SRS record holds a slot header, the SRS resource and the receiver's measurements of each UE, and the grid of the cell's SRS symbols on 3,276 subcarriers as interleaved I and Q in half precision. The reader refuses B_SRS other than 0, hopping and a frequency shift, and despreads with the pilot it builds itself from C_SRS, the sequence identity, the comb and the cyclic shift. |
| The interval | `--cpi-slots` records, default 128. Intervals are placed by the times of the records, every `--snapshot-interval-s`. One whose records are not on one grid of times is skipped and counted, and a run that finds none ends with `no uniformly sampled CPI of N slots in the selection`. Each interval is processed alone: no state passes from one to the next. |
| What a record must hold beside the grid | The time of arrival of the UE, `toa_us`. The default timing correction, `per_slot`, removes the value of each record from the delay axis of that record; `window_median` removes one median per interval; `none` removes nothing. The SDK's own generator of simulated traces writes zero. No other measurement is read by the detection. |
| What the measured path does to slow time beside that | It compensates the phase from slot to slot, by default: `--phase-mode band_xcorr_common`, one scalar for each slot from the correlation of consecutive slots over the band and the antennas, with the static path anchored at zero Doppler. It is made for the oscillator drift of a measured capture, and `none` turns it off. A results document names both corrections under `links[].source.corrections`. **Read at the acceptance on 2026-12-11, and not when the step was built:** [what follows from it](#the-phase-compensation). |
| The detector | A range-Doppler map with a Blackman taper in slow time and a Hann taper in range, zero Doppler removed, a cell-averaging CFAR at `cfar.pfa`, detections grouped into observations. The shipped file for replayed channels, `examples/simulation/detection.json`, sets `cfar.pfa` to 1e-12. Every setting has one flag, `--print-config` prints the configuration that a run would use, and `--pfa` sets `cfar.pfa`. |
| What comes out | `observations.json`, schema `aerial-isac-detection-results/4`: for each interval its records, the path length of the direct path, and observations with `range_m`, a bistatic path length on the scale that the timing correction left, `velocity_mps`, the rate of that length, positive where it grows, and `snr`. |
| The time of an interval | `aerial-isac detect-realtime` replays the same capture slot by slot and prints the median, the 99th percentile and the largest time of an interval, after a warm-up of its own. |
| NeuralMTI | A learned clutter suppressor in early access, off unless a configuration names its checkpoint. Not used by this step, which downloads nothing. |

## The four parts

| Part | Where | What it does |
| --- | --- | --- |
| The environment | `make baseline-env` | Checks the pin, copies the files that the pinned commit tracks to `build/aerial-isac-sdk-<commit>/`, creates `isac-sdk/` and installs the export there as the SDK's README says, editable with the extra `measured`, constrained to its `requirements.txt`. The environment brings its own CUDA libraries and changes no package of the host or of `isac` (rule G7). |
| `verify` | `python scripts/run_srs_baseline.py verify`, and the first act of every job | `scripts/check_pins.py --worktrees --only aerial-isac-sdk`; every file that the environment imports as `aerial_isac.pipeline` and `aerial_isac.sensing`, and every file of the export, against the pinned worktree by SHA-256, with none missing and none extra; the installed versions against the SDK's own pins; that the environment does not import this project; and the SDK's own tests, `python -m pytest tests -q`. A test that fails and that the study did not declare beforehand fails the proof. Record `baseline-verify/v1`. |
| `export` and `to_trace` | the job, in `isac`; `baselines/aerial_isac_sdk/to_trace.py`, in `isac-sdk` | `export` reads the validation occasions that the job of I-07 kept and writes, for each member of the pair, the grid of every record, one line per record, and one scale for the cell. `to_trace` hands them to the SDK's own `TraceWriter` and reads some back with the SDK's own reader. |
| `run` and `import` | the job | `run` is `aerial-isac detect-measured`, every argument recorded. `import` maps `observations.json` to one decision per member by two changes of unit and the search region. |

## The occasions, the trace and the clock

The step replays nothing. It reads `results/runs/i07-sources-a95a203c08afbed5`, the accepted job of
[I-07](CHANNEL_SOURCES.md), through the reader of that step, which computes every hash again. **Before it
keeps one record it shows that it reads what that job wrote** (rule 21 of [the testing
page](../dev/TESTING.md#the-rules)): the least squares on the comb is formed again from every grid that the
export writes, with the reference of the fixture, and held against the kept `o2_comb.c64` bit for bit. One
element that differs stops the export. So the trace of the SDK and the windows of this project's chain rest on
the same occasions, and `export.json` names them by one digest: SHA-256 over the sorted list of entry, member,
occasion and the SHA-256 of its grid.

- **One trace per member of the pair.** The target-absent members of the validation entries of a cell are one
  trace, `negatives`, and the target-present members another, `positives`. The search of the operating point
  is given the first alone.
- **One interval per member.** An entry holds 32 occasions, one per TDD period of 5 ms: 160 ms. On the clock
  of the trace a member begins every 0.32 s, so that between two members lie 160 ms without a record. The
  SDK then forms exactly one interval on each member and none across two, and a member is found again by the
  records of its interval.
- **One record per occasion.** The grid of the SRS symbol on four antennas, at subcarrier 0 of the 3,276
  subcarriers of the format, in a buffer of the one SRS symbol, 52,542 bytes a record. At `demo_20mhz` the
  grid holds 612 subcarriers and the rest is zero. The SRS resource of the cell profile stands in the UE
  structure, and the adapter refuses a resource for which the SDK would place its pilot on other subcarriers.
- **One scale per cell.** Half precision holds a sample of magnitude 1 to 4.9e-4. The export declares one
  number for the cell that puts the root mean square of a sample on the comb at 1, over both traces.
- **The time of arrival.** A record holds the time alignment that the pin's SRS estimator reported for its
  occasion on the executing backend, as the card of S6.15 asks. The study declares this,
  `trace.time_of_arrival: "pin"`, and [the fourth reading](#readings-to-confirm) says what it means.

## The two arms, and the order

| Arm | Command | State |
| --- | --- | --- |
| `as_shipped` | The command of the SDK's own walkthrough of a measured capture, `--cpi-slots 128 --snapshot-interval-s 0.32 --no-plot`, with `-c examples/simulation/detection.json`. | An entry holds 32 occasions, so no member holds an interval of 128. The job runs the command and records what the SDK answers. Where it decides on no interval the arm is a **blocked cell** with the SDK's own message as the reason that a run showed (rule 9). |
| `at_point` | The same command with three settings changed: `--cpi-slots 32`, `--snapshot-interval-s` at the period of a member, and `--pfa`. | Frozen and hashed by the stage `point`, on the validation negatives. |

**The search.** `cfar.pfa` is searched in its exponent, from 1e-15 to 1e-1, by a rule that the study declares
before a run. It starts at the shipped value. Where that lets at most the allowed negatives alert it looks
upward, and otherwise downward, and between a value that meets the rule and one that does not it bisects ten
times. The value it freezes is the largest it ran at which at most 5 of the 128 validation negatives of a cell
alert: the target that an interval resolves by rule 2, never ranked beside a row at 0.01. Every step is one
run of the SDK's command on the trace `negatives`, and every command line is in the record.

**What may change.** The arguments of the two arms are compared setting by setting, and so are the two
configurations that the SDK prints with `--print-config`. A setting that differs and that the arm does not
list is refused, in the job and again in the gate. The detection file is the shipped one by its hash.

**The order.** `at_point.json` holds the frozen flags, the search, the effective configuration, every setting
that differs from the shipped one, and its own SHA-256. Only then does the stage `detect` read the positives,
and only then does the stage `chain` fit this project's chain. The name of each artifact of that chain holds
the first 16 digits of that hash, every row carries the whole hash, and the pair checker refuses a chain that
names another record: the baseline is not chosen after a result.

**Beside the arms.** Two things are recorded and are arms of no pair. The point `shipped_file` is the shipped
detection file at the interval of `at_point`: the first run of the search, evaluated on the positives after
the freeze. The controls `ta_none` and `ta_window_median` run the SDK with another timing correction, each
with a search of its own.

## The search region and the two changes of unit

Both arms of a pair are held to one search region, computed from the cell profile.

| | `demo_20mhz` | `ota_100mhz` |
| --- | --- | --- |
| Pilots on the comb, comb 2 at 30 kHz | 288 | 1,632 |
| Delay resolution | 57.87 ns | 10.21 ns |
| Delay bins of the view, from bin 0 to the last bin at or below 200 ns | 4 | 20 |
| Region in delay, half a cell on either side of its bins | -28.9 to 202.5 ns | -5.1 to 199.1 ns |
| Region in Doppler, one occasion per 5 ms | -100 to 100 Hz | -100 to 100 Hz |

Delay is the bistatic path time from the transmission, as the stored grid holds it: no timing reference is
removed. The bound of 200 ns is that of [I-06.5](DOMAIN_MATRIX.md#the-half-step). Both chains remove zero
Doppler, the window mean here and the zero-Doppler band of the SDK there.

An observation of the SDK is placed by two changes of unit and nothing else: its path length over c, so that
30 m is 100.07 ns, and its range rate over the wavelength with the sign changed, so that -1 m/s at 3.5 GHz is
+11.67 Hz. Where the SDK's timing correction removed a time of arrival, the median of what it removed in the
interval is added back. An interval alerts where an observation lies inside the region; two inside and one
outside are one alert, with the stronger of the two. An interval that the SDK skipped is ineligible: it is no
miss and no quiet interval, and it stays in its denominator as skipped.

## The chain of this project

The delay-Doppler chain in the form that I-06.5 restores: the window mean removed, the steps `ifft` and `fft`
on one occasion per period, the compact vector and the linear head of the study of I-06 on its budget,
fitted by the trainer that Sprint 3.4 accepted. It reads the least squares on the comb of the same occasions,
which is the bytes of the kept O2 of I-07. Its row of F4 names the stage `o1_grid`, as the planned cells of
that family do, and its row of F3 names `o2_pilot_ls`; each says what it reads.

| Window | Occasions | Row | Operating point |
| --- | --- | --- | --- |
| `i32` | 32, the interval of the pair | `f4-<cell>-project`, family F4 | 5 alerts of 128 validation negatives, as `at_point` |
| `w8` | 8, four windows in a member | `f3-<cell>-srs`, the cell `srs` of family F3 | 0.01, which its 512 negatives resolve, with the common target 5 of 144 beside it |

The record definition of the observer holds one source code, that of the PUSCH DM-RS. A view record of this
step carries it, as the layout of O2 asks, and the specification and the row name SRS. A code for SRS belongs
to the native unit of the source, which this step does not have.

**The floor (rule 14).** A row of this chain is the arm of a pair where its area under the curve on the
validation entries is at least 0.75. Under the floor the row is blocked with that reason and forms no pair,
and the gate fails a row under its floor that is not blocked. **The oracle.** The same windows on the stored
channel g H on the comb: nothing is fitted, and a window with moving power is an alert.

## Records

| Record | Schema | Holds |
| --- | --- | --- |
| `experiments/infocom_ws/baseline/baseline.json` | `ws-srs-baseline/v1` | The declared study. An input of the plan hash: it is not edited once the job has run (rule 17). |
| `verify.json` | `baseline-verify/v1` | The proof of the environment, once in a job. A resumed job and the gate hold the environment against its digest. |
| `<cell>/export.json`, `export/<member>/` | `srs-baseline-export/v1` | The grid of every record, one line per record, the scale, the clock, the digest of the occasions, and the count of the least squares formed again. |
| `<cell>/trace.json`, `trace/<member>/` | `srs-baseline-trace/v1` | The trace, `ue_map.csv`, and what the SDK's reader returned of it. |
| `<cell>/as_shipped.json`, `at_point.json` | `baseline-run/v1` | One arm: every command line in full, the effective configuration, and for `at_point` the search, the changed settings and the hash. |
| `<cell>/detect.json`, `decisions/*.jsonl` | `baseline-decision/v1` | One line per member of an arm, a point or a control: eligible or skipped, the alert, the strongest observation inside the region. |
| `<cell>/timing.json` | | The time of an interval as the SDK states it, with the runtime, and the wall time of a run beside it. |
| `<cell>/chain.json`, `chain/` | | The samples, the heads with their thresholds, the scores, the answers of the oracle. |
| `<cell>/rows.json` | `baseline-row/v1` | The rows, the floors, the pairs with their tables, and the pairings that were refused with the reason. |
| `srs_baseline.json`, `registry.json` | `srs-baseline/v1` | The record of the step: the commit and the result of `verify`, both arms with their denominators and skipped intervals, the frozen configuration with every changed setting, the time of an interval with its runtime, and what differs from the SDK's own examples. |

The time of an interval is recorded beside no latency of this project: its delay-Doppler chain has no native
unit, and the staged call of the pin's SRS estimator is a call in one process. A pair holds a table of exact
counts, both arms, the first alone, the second alone and neither, and no statistic: a row is the validation
build of a held-out cell, and the ranking waits for the frozen protocol.

## The job, the quick check and the gate

```
make baseline-env                                              # once: the environment isac-sdk
python scripts/run_srs_baseline.py verify                      # optional here: every job proves it first
make check-i08                                                 # the quick job; writes cost.json
git add -A && git commit                                       # the gate reads a committed tree
python scripts/run_srs_baseline.py run --cost results/runs/<i08 check run>/srs_sdk_baseline/cost.json
make accept-i08                                                # reads what the job left
```

`make baseline-env` comes first: a unit module of the step launches the environment, and on the host that
accepts a step a unit module skips nothing. The quick job reads 12 training and 12 validation entries of each
cell from the same kept job, with runs of the SDK on 6 and on 12 members, so that the start of a run is
separated from the time of an interval (rule 23), and with three bisections of a search where the job has ten. The job holds the host by rule G5 while it runs. It is
resumable: a stage that has its record, and a run of the SDK that has its record, is never run twice.

**Conditions of the gate.** The environment is the pin, file for file, and is now what the job verified. The
least squares formed again differs from the kept one on 0 elements. The SDK reads the trace back within the
rounding of half precision. `at_point` changed what it lists and nothing else, was frozen on negatives alone,
and has the hash it names. Every artifact of this project's chain was frozen at or after that freeze and
names it. The decisions of `at_point` formed again from the results that the SDK wrote are those of the
record. Every row adds up, a chain under its floor is blocked, and a pair varies the chain alone. Each seeded
fault of the card is refused with its reason. **Stated and no condition.** How many members an arm detected,
the value of `cfar.pfa` that the search froze, and the time of an interval.

## Readings to confirm

The study lists ten readings of the card for the owner, in full. Four of them decide what the paper will say,
and the first two are decided before the job runs, since the study is an input of its plan hash.

1. **`as_shipped` is the walkthrough's command, literally, and is expected to be a blocked cell.** The other
   reading, the shipped detection file at the interval that the data holds, is the point `shipped_file`,
   whose counts the record holds. If that point is to be the arm, the study says so before the job.
2. **The time of arrival is the pin's, and the SDK's default correction removes it.** A replayed channel has
   no timing drift, so `per_slot` removes the estimator's own noise from occasion to occasion, and that noise
   enters slow time. The controls show the effect. To give the SDK what its own simulated traces give it, set
   `trace.time_of_arrival` to `zero` before the job; the controls then differ from the arm by nothing.
3. **The search region is absolute path time to the delay bins at or below 200 ns.** The direct path of the
   room lies near 39 ns, inside it at both cells.
4. **The row of this project's chain in F4 is named `o1_grid`**, the stage of the planned cells of F4, and
   says that it reads the least squares on the comb.

## What a development host showed, and what it could not

The step was built without the Spark, the sets or the kept job (rule 25). What ran there:

- **The pinned SDK itself, on the CPU**, installed from an export of the pin as this tool installs it. The
  unit vectors of the card held against it: its pilot equals the sequence of the source module at both cells
  within 1e-6; a trace returns a known channel within 4.9e-4; its own closed-form source gives an observation
  at the set range and velocity within its resolution cell; a mover at 80 ns and +25 Hz is placed there by the
  two changes of unit, with a time of arrival of zero and with one for the SDK to remove; a member on a broken
  grid of times is skipped; and the walkthrough's command finds no interval.
- **The whole order**, quick check, job and gate, on a stand-in of the kept job that the doubles of I-07
  wrote, with the real SDK. Those entries are no entries of the sets, and no figure of that run is a figure of
  the study.
- **The SDK's own tests** in a stand-in of the environment on Python 3.13: one of them fails there, a
  comparison of two dataclasses that Python 3.13 evaluates field by field. NVIDIA validated the SDK on Python
  3.12, the interpreter of `isac` on the Spark.

What only the Spark can answer, each by the first quick check:

- `scripts/check_pins.py --worktrees --only aerial-isac-sdk` on the submodule, and the export of its tracked
  files.
- That pip resolves torch 2.13.0 with CUDA 13 for the GB10 from the index of the host. `make baseline-env
  PIP="--extra-index-url URL"` passes an index where it does not.
- The SDK's own tests on Python 3.12 with the device, and every run of the SDK on `cuda`.
- The kept job of I-07: the sequence of the pin's generator against the SDK's pilot, and every figure of the
  sets.

<a id="accepted-run"></a>

## Accepted run

`make accept-i08` passed on `spark-ecf8` on 2026-12-11 at commit `c760b54`, run
`i08-spark-ecf8-20261211T163755Z`, as a build acceptance, in 16 s: 48 PASS, 26 NOTE and no FAIL, 66 unit cases
of four modules with none skipped, 5 of 5 cases and 36 of 36 checks of the driver, hardware gate closed. The
gate launched one process of `isac-sdk`, which named the files that the environment imports, read the records
of the job, formed the decisions of `at_point` again and ran neither suite. The job is
`results/runs/i08-baseline-04dd661ae1d3a2a9`, plan `04dd661ae1d3a2a9`, study `1fbf7bb95377c77e`. Nothing is
graded: every count below is a count of validation entries and no result.

| Run | What it did | Time |
| --- | --- | --- |
| `make baseline-env` | The pin verified as a Git worktree, 330 files exported to `build/aerial-isac-sdk-c8c4f2ceaddd`, the environment `isac-sdk` made with torch 2.13.0+cu130 from the index of the host | Once |
| `i08-check-spark-ecf8-20261211T162210Z` | Quick check: the proof of the environment, the quick job on 12 training and 12 validation entries of each cell, 6 of 6 cases and 35 of 35 checks, `cost.json` at 11.8 min and 1.88 GB, an upper estimate from at most 43 runs of the SDK for a cell | 3 min 47 s |
| `results/runs/i08-baseline-04dd661ae1d3a2a9` | The job: the proof, then eight stages for each cell | 8 min 31 s, of which 80 s are the proof with the SDK's own tests, 3 min 28 s `demo_20mhz` and 3 min 43 s `ota_100mhz` |
| `i08-spark-ecf8-20261211T163755Z` | Gate at commit `c760b54`: build accepted | 16 s |

Each of the four passed on its first start.

**The commit of the job.** The job ran on the tree to which the patch of the step had been applied and that
was not yet committed: `job.json` names `891b5e8`, the parent, where [the order of this
page](#the-job-the-quick-check-and-the-gate) places the commit before the job. The gate ran at `c760b54`,
printed the commit of the job in a line that passed, and compared the two with nothing. What holds them
together: the plan hash binds the study, the profiles and the kept job of I-07, and no code; and at `c760b54`
the gate formed the 256 decisions of `at_point` of each cell again from the results documents of the SDK, by
their hashes, with none that differs, counted every row again, and found the environment at the digest that
the job had verified. What no gate asks is whether `c760b54` is `891b5e8` with the delivered patch and nothing
else. **It is.** [The diagnostic](#the-diagnostic) made the comparison on the Spark on the same day: from the
commit of the job to the accepted one 25 files changed, with 5,703 insertions and 2 deletions, and `git
patch-id --stable` of that difference is `4ee488de197969aa68732e5dff88cf435140d98d`, the identity of the
delivered patch. [Rule 27 of the testing page](../dev/TESTING.md#the-rules) says what the tool and the driver
still owe.

**The proof of the environment.** `scripts/check_pins.py --worktrees --only aerial-isac-sdk` names
`ext/aerial-isac-sdk` at `c8c4f2ceadddccd744165030de7ed379a9ad0db8`. 76 files that the environment imports as
`aerial_isac.pipeline` and `aerial_isac.sensing` and 330 files of the export were compared with the pin by
SHA-256: 0 differ, 0 are missing and 0 are extra, and one digest over the 76 is `4965d9616152e286`. The eight
packages that the SDK pins and that the extra `measured` installs are at its versions. The environment is
Python 3.12.3 with torch 2.13.0+cu130 and CUDA 13.0 on the NVIDIA GB10, and it does not import this project.
The SDK's own tests: 1,867 passed, 0 failed and 45 skipped, with none declared to fail, in 79 s. The shipped
detection file is `eac26a377877bf98`.

**The occasions.** 128 validation entries of a cell are 256 members and 8,192 occasions. The least squares
formed again from every stored grid differs from the kept one of I-07 on 0 of 9,437,184 elements at
`demo_20mhz` and on 0 of 53,477,376 at `ota_100mhz`, after six parts of that job were read with every hash
computed again. Each of the four traces holds 4,096 records in 215,212,048 bytes, and the SDK's reader
returned 8 records of each within 0.678 and 0.767 of the rounding of half precision. Within one interval the
time of arrival of a record moves by 0.163 ns in the median and 0.679 ns at most on the target-absent members
of `demo_20mhz` and by 0.42 ns and 18.7 ns on the target-present ones, against a delay cell of 57.87 ns; at
`ota_100mhz` by 0.0285 ns and 0.134 ns, and by 0.179 ns and 5.77 ns, against 10.21 ns.

**The rows.** An entry holds one target-absent and one target-present member, so each count has 128 below it,
and the windows of eight occasions 512. `at_point` and the chain of this project are thresholded at 5 alerts
of 128, the target that an interval resolves (rule 2).

| Row | `demo_20mhz` | `ota_100mhz` |
| --- | --- | --- |
| `as_shipped`, the walkthrough's command | Blocked: `no uniformly sampled CPI of 128 slots in the selection`, status 1 | Blocked, with the same message |
| `at_point`: the value of `cfar.pfa`, shipped at 1e-12 | 2.69e-02 | 1.19e-02 |
| `at_point`: frozen, and its record | 16:28:46Z, `578bb3cf0858f2a0` | 16:32:17Z, `ac29ba8571e802da` |
| `at_point`: alerts of 128 target-absent | 4 | 5 |
| `at_point`: detected of 128 target-present | 127 | 128 |
| `at_point` at 10, 20 and 30 dB | 41 of 42, 43 of 43, 43 of 43 | 42 of 42, 43 of 43, 43 of 43 |
| Point `shipped_file`, 1e-12 at this interval | 0 alerts, 108 detected: 22 of 42 at 10 dB and all at 20 and 30 dB | 0 alerts, 124 detected: 38 of 42 at 10 dB and all at 20 and 30 dB |
| Control `ta_none` | 2.69e-02: 5 alerts, 127 detected | 1.38e-02: 5 alerts, 128 detected |
| Control `ta_window_median` | 2.69e-02: 4 alerts, 127 detected | 1.31e-02: 5 alerts, 128 detected |
| This project's chain, `i32`: area under the curve | 1.000 | 1.000 |
| This project's chain, `i32`: alerts and detected | 5 and 128 | 5 and 128 |
| Oracle on the stored channel, `i32` | 128 of 128 with moving power, 0 of 128 without a target | The same |
| The pair on target-present members: both, the SDK alone, this project alone, neither | 127, 0, 1, 0 | 128, 0, 0, 0 |
| The pair on target-absent members, in the same order | 0, 4, 5, 119 | 0, 5, 5, 118 |
| Cell `srs` of F3, `w8`, this project's chain at 0.01: area under the curve | 0.962 | 0.997 |
| `w8`: alerts of 512 and detected of 512 | 5 and 447: 104 of 168 at 10 dB, 171 of 172 and 172 of 172 | 5 and 499: 155 of 168 at 10 dB, 172 of 172 twice |
| Oracle, `w8` | 512 of 512, and 0 of 512 | The same |
| Artifacts of this project's chain, frozen after `at_point` | `ws-20-dd-srs-i32-578bb3cf0858f2a0` and `-w8-`, 16:31:09Z | `ws-100-dd-srs-i32-ac29ba8571e802da` and `-w8-`, 16:34:52Z |
| The time of an interval in the SDK's own replay, 128 intervals: median, 99th percentile, largest | 1.84, 2.16 and 2.30 ms | 1.93, 2.39 and 2.73 ms |

The time is that of `aerial-isac detect-realtime` for aerial-isac-sdk 1.1.0 with torch 2.13.0+cu130 on the
GB10: the detection of one interval of one link after the SDK's own warm-up, without the reading of the trace.
It stands beside no latency of this project.

**The search.** Twelve runs of the SDK's command on the target-absent trace of a cell, and no target-present
record before the freeze.

| `cfar.pfa` at `demo_20mhz` | 1e-12 | 3.16e-07 | 1.78e-04 | 4.22e-03 | 2.05e-02 | 2.50e-02 | 2.63e-02 | **2.69e-02** | 2.76e-02 | 3.05e-02 | 4.53e-02 | 1e-01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Alerts of 128 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | **4** | 6 | 7 | 38 | 111 |

| `cfar.pfa` at `ota_100mhz` | 1e-12 | 3.16e-07 | 1.78e-04 | 4.22e-03 | 9.30e-03 | 1.13e-02 | **1.19e-02** | 1.22e-02 | 1.25e-02 | 1.38e-02 | 2.05e-02 | 1e-01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Alerts of 128 | 0 | 0 | 0 | 0 | 1 | 3 | **5** | 6 | 6 | 9 | 22 | 128 |

No target-absent interval alerts at the four values that the search ran from the shipped one up to 4.22e-03,
at either cell: more than nine decades. From there to 1e-01, a decade and a half, the count rises from none to
most of the intervals. The frozen point lies on that edge, and the alerts that the rule allows there are
alerts on noise.

**What the run says of the readings.** (1) `as_shipped` is a blocked cell at both cells, with the SDK's own
message: its walkthrough asks for an interval of 128 records, and a member holds 32. (2) The time of arrival:
the arm and both controls decide alike at both cells, and they report nearly the same observations, so what
the pin's time alignment puts into slow time changes no count here, and the reading stands as declared. (3)
The search region decides nothing at the shipped value of `cfar.pfa` and most of the noise at the frozen one:
it is a part of the operating point, as [the diagnostic](#the-operating-point-and-the-region) counts. (4) The
row of this project's chain in F4 names `o1_grid` and says what it reads. The owner accepted the step with the
ten readings as the study declares them. They are not marked in `baseline.json`, which is an input of the plan
hash (rule 17).

<a id="the-phase-compensation"></a>

**Found at the acceptance: the SDK compensates the phase from slot to slot.** The step read the timing
correction at the pin and gave it two controls. It did not read that the measured path applies a second
correction to slow time by default, [the phase compensation](#what-was-read-at-the-pin) `band_xcorr_common`
with its zero-Doppler anchor. Every run of the job applied it: the results documents name it beside the timing
correction, and no arm passes `--phase-mode`. It is therefore no changed setting of `at_point`, and both arms
are the SDK with its defaults, which is what the card asks. What it does on a replayed channel: there is no
drift to remove, so the estimate follows whatever dominates the band. Where the static channel dominates, the
estimate is zero and nothing moves. On the stand-in of the development host, whose moving path is as strong as
its static one, it took half of the Doppler of the moving path and gave it to the static path with the other
sign: a path that turns at +50 Hz at 999 ns was reported at +25.0 Hz, and the static path at 40 ns at -25.0 Hz.
On the 128 validation entries of a cell, a map that applies neither correction places the mover where the SDK
places it, without a bias and within about the resolution that the SDK states for itself: [the
diagnostic](#where-the-observations-lie) has the distances. **No control with `--phase-mode none` was run.**
The study gains none after its job (rule 17); it is a control of the next study that runs the SDK, and [rule
28 of the testing page](../dev/TESTING.md#the-rules) says what a step reads before it declares one.

<a id="the-diagnostic"></a>

**A diagnostic of the kept job (rule 20).** `aerial_isac_sdk_comparison.py` is a read-only tool that reads the job
of this step and changes nothing. It was written outside the tree, and the owner keeps it in the checkout
since 2026-12-11, in its second version: at the root until 2026-12-14, and as
`summarizers/aerial_isac_sdk_comparison.py` since. It writes outside the checkout alone, and no gate runs it. It compares the two commits; forms the decisions of every arm, point and
control again with the functions of the tree and holds them against the kept ones; counts the observations of
the SDK inside and outside the search region; and sets them beside a control that shares no code with the SDK
or with the chain of this project: a delay-Doppler map of each interval, formed from the exported grid with
the window mean removed, without a taper and without a correction. It also states the margins of this
project's scores. The owner ran it on the Spark on 2026-12-11, on the kept job of 367 files and 1.91 GB, and
every reproduction held. **Its figures are provisional** until a step under a gate has produced them again.
Before that run the agent had run it in its sandbox on the files of the quick check, 12 entries of a cell with
`at_point` at 4.22e-03. Two readings of that sample did not hold on the job, and neither is kept here: [rule
29 of the testing page](../dev/TESTING.md#the-rules).

| On the 128 validation entries of a cell, `at_point` at its frozen value unless a row says otherwise | `demo_20mhz` | `ota_100mhz` |
| --- | --- | --- |
| Decisions formed again that are the kept ones, for the arm, the point and each control | 256 of 256 | 256 of 256 |
| The peak of the map over its median, target present: smallest, median, largest | 11.1, 28.6, 41.1 dB | 18.6, 37.4, 54.5 dB |
| The peak of the map over its median, target absent: smallest, median, largest | 4.4, 5.8, 7.3 dB | 5.5, 6.3, 7.3 dB |
| Observations of the SDK on the 128 target-absent members: inside the region, outside | 4, 49 | 5, 18 |
| Target-absent members with an observation outside the region | 41 of 128 | 16 of 128 |
| Observations on the 128 target-present members: inside the region, outside | 245, 37 | 336, 21 |
| At the shipped value, observations outside the region, on either member | 0 of 142 | 0 of 199 |
| The strength that the SDK states for the observation of a target-absent alert | 6.0 to 6.3 dB | 6.5 to 6.9 dB |
| The strength of its strongest observation, target present: smallest, median, largest | 6.6, 21.6, 37.3 dB | 10.8, 27.5, 43.0 dB |
| Target-present alerts with an observation within one cell of the peak of the map | 123 of 127 | 116 of 128 |
| Target-present alerts whose strongest observation lies within one cell of the peak | 109 of 127 | 104 of 128 |
| The nearest observation minus the peak, in delay: smallest, median, largest | -6.3, +1.0, +17.5 ns in 126, and +104.9 ns in one | -17.4, +0.1, +15.7 ns |
| The nearest observation minus the peak, in Doppler: smallest, median, largest | -7.0, +0.1, +12.6 Hz in 126, and +19.2 Hz in the same one | -12.0, 0.0, +11.2 Hz |
| The resolution that the SDK states for itself, with its tapers | 94.5 ns by 12.0 Hz | 16.6 ns by 12.0 Hz |
| This project's chain, `i32`: the largest target-absent and the smallest target-present logit, and the threshold | -2.094 and -0.966; -2.700 | -3.144 and 0.224; -3.310 |
| This project's chain, `i32`: target-present scores above every target-absent one | 128 of 128 | 128 of 128 |
| This project's chain, `w8`: target-present scores above every target-absent one | 420 of 512 | 494 of 512 |
| Members on which the two chains of the pair decide differently | 10 of 256: 9 without a target, 1 with | 10 of 256, all without a target |

A cell of the map is 57.87 ns by 6.25 Hz at `demo_20mhz` and 10.21 ns by 6.25 Hz at `ota_100mhz`, the
resolution without a taper. The resolution that the SDK states is that of its results documents, as read in
those of the quick check: the interval and the band are those of the job.

<a id="the-operating-point-and-the-region"></a>

**The operating point of the baseline is `cfar.pfa` and the search region together.** At the shipped value no
observation of the SDK lies outside the region. At the frozen value the SDK reports noise over the whole of
its own window, and the region keeps a small part of it: 4 of 53 observations on the target-absent members of
`demo_20mhz` and 5 of 23 at `ota_100mhz`. Without the region at least 41 and 16 of the 128 target-absent
members of a cell would hold an observation, where 4 and 5 alert. So 2.69e-02 and 1.19e-02 are the values of
the SDK's setting at which its alerts inside the region meet the rule. They are no setting at which the SDK
would be run over its own window, and the smaller region of `demo_20mhz`, 4 delay bins where `ota_100mhz` has
20, takes the larger value. The chain of this project reads the delay bins of the region and no others, so
both arms of a pair search the same cells, which is what the pair checker holds them to. A sentence that gives
an alert rate of the baseline names the region.

<a id="where-the-observations-lie"></a>

**The observations of the SDK lie on the mover, without a bias.** The nearest observation of the SDK inside
the region lies +1.0 ns and +0.1 Hz from the peak of the map in the median at `demo_20mhz`, and +0.1 ns and
0.0 Hz at `ota_100mhz`. It lies within 17.5 ns and 12.7 Hz of the peak in 126 of the 127 target-present alerts
of `demo_20mhz`, and within 17.4 ns and 12.1 Hz in all 128 of `ota_100mhz`, against a resolution that the SDK
states as 94.5 ns and 16.6 ns by 12.0 Hz. So the two changes of unit of this page, and the reference that is
added back, hold on the entries of the sets and not on the closed-form source alone; and the two corrections
of the SDK, of timing and of phase, move no observation by more than about its own resolution. By the narrower
cell of the map without a taper the counts are 123 of 127 and 116 of 128. The sign of the Doppler is not among
what agrees everywhere: in three of the ten intervals that the tool listed as apart, the strongest observation
of the SDK has the other sign than the peak of the map. In each of the three that peak lies at 4.7 or 5.5 Hz,
the first lobe beside the notch that removing the window mean leaves, which is where a mover slower than about
half a Doppler cell appears. The tool resolves no sign there, and this is no finding about the SDK.

<a id="the-shared-noise"></a>

**One alert of the SDK on a target-present interval is an alert on noise.** The two members of an entry hold
one noise realization, by [the design of the sets](RESEARCH_SETS.md): on the entries of the quick check their
residuals at delays that no path reaches correlate at 0.999 in the median. An observation on noise in the
target-absent member therefore returns in the target-present one. At `demo_20mhz` the entry `ep-349602c7d898`,
with the cabinet at 10 dB, alerts without a target at 174.8 ns and +25.3 Hz, at 6.3 dB. With the target, no
observation inside the region lies nearer to the mover than one at 155.5 ns and +25.5 Hz, 104.9 ns away; the
peak of that mover in the map is the weakest of the cell, 11.1 dB over the median; and at the shipped value
the SDK makes no observation in that interval. By the rule of the card an alert in a target-present interval
is a detection, and the count of 127 stands. Beside it stands what the count holds: 126 intervals with an
observation at the mover and one with the noise of its partner. The other mover that the SDK does not observe
is its one miss, `ep-41b2acc6216c`, in the empty room at 10 dB, 13.0 dB over the median, which this project's
chain detects at a logit of 0.188 against a threshold of -2.700. At `ota_100mhz` every one of the 128 holds an
observation at the mover. An arm that is allowed five alerts can owe up to five detections to them where the
noise is shared. Of this project's chain none is owed: every target-present score lies above every
target-absent one.

<a id="the-ceiling"></a>

**Why the pair is at its ceiling.** On an interval of 160 ms the peak of the map is at least 11.1 dB over its
median with a target and at most 7.3 dB without one at `demo_20mhz`, and 18.6 dB against 7.3 dB at
`ota_100mhz`: a statistic that fits no model separates the two labels on every validation entry. The peak over
the median is also the leading column that the head of this project's chain reads, and that chain separates
the labels by 1.13 and 3.37 in the logit. The condition is saturated at 10 to 30 dB, and a pair on it ranks
nothing, whatever the chains. What it does show lies at 10 dB. At its shipped value the SDK misses 20 and 4
intervals, all at 10 dB: the four of `ota_100mhz` have a peak of 18.6 to 22.9 dB over the median, and the
eight of `demo_20mhz` that the tool listed 11.1 to 19.8 dB. The released chain tapers both axes, Hann in range
and Blackman in slow time, and thresholds a cell against its neighbours. The map and this project's chain use
a rectangular taper and a statistic of the whole map. What part of the difference at 10 dB each of these
accounts for was not measured.

**Where the two chains of the pair differ.** On 10 of 256 members at each cell, and on one of them with a
target, the miss above. The alerts on target-absent members never fall on the same entry: 4 of the SDK and 5
of this project's chain at `demo_20mhz`, 5 and 5 at `ota_100mhz`. The observations behind the alerts of the
SDK lie between 26 and 189 ns and between 25 and 96 Hz of either sign, at 6.0 to 6.9 dB, in intervals whose
map peak is 5.3 to 7.1 dB over the median: noise, as the search had suggested.

<a id="what-the-paper-can-state"></a>

### What the paper can state

**Stated as method, from the records of the accepted run.**

1. The baseline is the detection of NVIDIA's released Aerial ISAC SDK, v1.1.0 at
   `c8c4f2ceadddccd744165030de7ed379a9ad0db8`, run unmodified: every file that its environment imports and
   every file of its export equals the pinned commit by SHA-256, it runs in an environment of its own at the
   versions that it pins, and its own tests passed there, 1,867 with none failed and 45 skipped.
2. It was handed the SRS occasions of this study through its own trace writer and read them with its own
   reader. The adapter does no sensing. The SRS sequence of DeepSig-OCUDU's generator equals the pilot that
   the SDK builds for the same resource within 1e-6 at both cells, and a record carries the time alignment
   that the CUDA SRS estimator of DeepSig-OCUDU reported for its occasion.
3. Both chains start from the same received samples, named by one digest: the SDK despreads the stored grid
   of the SRS symbol itself, and this project's chain reads the least squares of that grid, bit for bit the
   one that the job of I-07 kept. Both remove the slow-time mean, and neither reads a background.
4. One factor differs in a pair, the chain. The occasions, the interval of 32 occasions and 160 ms, the four
   antennas, the search region and the rule of the operating point are the same, and a pair checker refuses a
   pair in which one of them differs.
5. The operating point of the baseline was set through its own interface, on target-absent validation
   intervals alone, and frozen by hash before a target-present interval was read and before this project's
   chain was fitted. Two settings differ from the shipped command, the length of the interval and `cfar.pfa`.
   The point is that value together with the search region that both arms share: an alert is an observation
   inside the region, and the SDK reports further observations outside it that the rule does not count.
6. The command of the SDK's own walkthrough decides on no interval of this study, by the SDK's own message:
   it asks for 128 records, and the TDD pattern and the entries of the study give 32.
7. On a DGX Spark the SDK states 1.84 ms and 1.93 ms in the median for the detection of one interval of one
   link, at 20 and at 100 MHz, in its own replay. That is a figure of the SDK on this host, and it is set
   beside no time of this project.

**Seen on validation entries, and stated only once the held-out entries of the frozen protocol confirm it.**

1. At one operating point, 5 alerts of 128 inside the search region, the released chain and this project's
   chain decide alike on the target-present intervals: 128 and 128 of 128 at `ota_100mhz`, the stated cell,
   and 127 and 128 at `demo_20mhz`, and no interval that the released chain detects is missed by this
   project's chain. Both rows are at their ceiling. By rule 15 such a row shows no difference and no equality.
   The sentence that the pair supports is that the delay-Doppler chain of this project, which the other
   families read, was checked against a released reference and detects what that reference detects at this
   interval. It is no ranking.
2. At its shipped threshold and the interval of the data, the released chain raises no alert and detects 124
   of 128 at `ota_100mhz` and 108 of 128 at `demo_20mhz`, with every miss at 10 dB. With the chain held fixed,
   the wider band detects more at the lowest signal-to-noise ratio. The two cells stand side by side and are
   not pooled.
3. The timing correction of the SDK changes no count, with the pin's time alignment in the record or without.
4. In a window of eight occasions, 40 ms, this project's chain detects 499 of 512 at `ota_100mhz` and 447 of
   512 at `demo_20mhz` at 0.01. The SDK was not run at that window, so this is a row of F3 and no row of F4.

**Seen by the diagnostic, provisional, and stated only once a step under a gate has produced it again.**

1. The observations of the released chain lie where a map without a taper and without a correction places
   the mover, with no bias in the median and within about the resolution that the SDK states, in every
   target-present alert but one. The units of the comparison are therefore checked on the entries of the
   study.
2. Of the 127 target-present alerts of the released chain at `demo_20mhz`, 126 hold an observation at the
   mover, and one is the noise of its target-absent partner. At `ota_100mhz` all 128 are at the mover.
3. This project's chain places every target-present score above every target-absent one at both cells, so
   none of its detections is owed to an allowed alert.
4. An interval of 160 ms is a saturated condition in this scene at 10 to 30 dB: a statistic without a model
   separates the labels. The pair of F4 is a check of the reference at that interval and cannot rank.

**Not stated.**

- That either chain is the better detector. 128 intervals at a ceiling rank nothing, and nothing here is
  graded.
- An accuracy of the SDK. The scene is one traced room, the link is one, the cadence is one occasion per 5 ms
  and the interval 160 ms, where the SDK's own examples sound every 2.5 ms over 256 slots, and the SDK is
  built to localize and to track over several links, which this step does not run.
- A figure of the SDK as shipped: that arm is a blocked cell. The point `shipped_file` is the shipped
  detection file at another interval than the shipped command names, and it is described as that.
- An alert rate of the SDK without the search region, or the frozen values of `cfar.pfa` as settings of the
  SDK. Over its own window the SDK reports observations in at least 41 and 16 of 128 target-absent intervals
  at those values.
- A latency of this project beside the SDK's time of an interval. The delay-Doppler chain has no native unit
  (rule 7).
- That the SDK ran beside the receiver, or on an executed estimate of it. It read files, offline. The executed
  SRS stage of the pin is a wideband result without a delay axis, and the paced client, the E3 agent and the
  dApps are the twin's.
- A range or a velocity accuracy. The diagnostic compares positions as a control of the units, against a map
  of its own and no truth of the scene.
- Why the released chain misses at 10 dB what the map shows: its tapers and its threshold against
  neighbouring cells are named, and neither was varied.
- Anything over the air, anything of NeuralMTI, which is not run, and anything at a target of 0.01 for an
  interval, which 128 target-absent intervals do not resolve.
- The effect of the SDK's phase compensation on these sets beyond what the diagnostic bounds: no control ran
  without it.

**Decided by the owner on 2026-12-11.** Three questions stood here, and each was answered on the day of the
acceptance. (1) Yes: the reduction of I-17 states, beside the detected count of the baseline, how many of its
target-present alerts lie at the target. (2) Yes: F4 gains entries that are not at their ceiling, as a sweep
over intervals of 4, 8, 16 and 32 occasions that characterizes an operating regime. (3) Yes to a control with
`--phase-mode none`, in the twin, DT-11, after a check that no claim of the workshop paper rests on it. The
half step [I-08.5](../dev/DEVELOPMENT_INFOCOM_WS.md#i-08-5) builds the first two and gives the reasons of the
third.

**What the run hands on.** I-09 forms the pair of the cell `srs` of F3 with `pusch_dmrs`, from the rows `w8`
above. `registry.json` of the job holds the four artifacts and the two frozen records of the baseline by hash
for the freeze of I-15; this step does not edit the draft of protocol W. By rule 2 the held-out rows of F4 are
formed with the thresholds that were frozen here, each with its search region, and with no new search. I-10,
the Framework's receiver, takes no file of this step. It takes four things of its run: a released product is
proven by its own tests in its own environment before its first run counts (rule 26), a job that will be
cited runs on a committed tree (rule 27), what a product applies by default is read in what it writes before
a study is declared (rule 28), and a figure of a quick job is no figure of the job (rule 29).

<a id="the-half-step"></a>

## The half step I-08.5: the interval sweep and the alerts at the target

Implementation index I-08.5 of [the workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-08-5), selector
`srs_sdk_baseline`: of [S6.15](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-15) the arm `at_point` at further
intervals, and of [S6.7](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-7) the rows. **Accepted on 2026-12-11 as a build
acceptance: [the accepted run](#accepted-run-of-the-half-step).** A [first run](#the-first-run-of-the-half-step)
the same day recorded a failed run of the SDK as a blocked cell and was not accepted; the job of record ran
under the corrected plan. It launches no receiver and traces no set. It reads what the
jobs of I-07 and I-08 kept, and it edits no byte of `baseline.json`, of the tool of I-08 or of its checker.

### What it adds

The pair of I-08 is at its ceiling at 160 ms, so it checks the reference chain and ranks nothing. The half step
states the same pair at four intervals and says of every alert of the released chain whether it lies at the
target:

- **The entries.** Windows of 4, 8, 16 and 32 occasions without overlap inside a member of 32, each at the
  target that its windows resolve and at one common target.
- **The alerts at the target.** A function of the tree places the target in every target-present window from
  the stored channel, and an alert of the released chain is held to that place within the resolution that
  the SDK states of itself.
- **Nothing of I-08 again.** The entry of 32 occasions is the pair of I-08. It is read from the kept job by
  hash, its decisions are formed again and held against the kept ones (rule 21), and its rows are held
  against the kept rows.

| Entry | Occasions | Window | Windows of a member | Target-absent windows of a cell | Allowed at its own target | Allowed at 5 of 128 | Doppler cell |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `i4` | 4 | 20 ms | 8 | 1,024 | 10 | 40 | 50 Hz |
| `i8` | 8 | 40 ms | 4 | 512 | 5 | 20 | 25 Hz |
| `i16` | 16 | 80 ms | 2 | 256 | 5 | 10 | 12.5 Hz |
| `i32` | 32 | 160 ms | 1 | 128 | 5 | 5 | 6.25 Hz |

### Resolved at the pin and on a first run

The card asks three things before the study is declared (rule 28). Each was read in the source of the pin and
then shown by a run of the pinned SDK on a development host, on the CPU, on traces with the clock of I-08.

| Records of an interval | Doppler bins of the SDK | Guard, a side | Training, a side | Its cyclic window needs | The SDK's own command |
| --- | --- | --- | --- | --- | --- |
| 4 | 8 | 6 | 2 | 17 | refuses, status 1 |
| 8 | 16 | 6 | 3 | 19 | refuses, status 1 |
| 16 | 32 | 6 | 6 | 25 | decides |
| 32 | 64 | 6 | 12 | 37 | decides, as in I-08 |

- **The SDK refuses 4 and 8 records with its shipped detection file.** Its last line at 8 records is
  `ValueError: wrapped axis 0 has length 16, but the training window needs at least 19 samples (2 *
  (guard_cells + training_cells) + 1); the cyclic window would overlap itself and the effective Pfa would not
  match the requested one`, and at 4 records the same with a length of 8 and 17 samples. By the card such an
  entry is a blocked cell with the SDK's message as the reason that a run showed (rule 9), and the row of
  this project's chain at that entry is the arm of no pair. No setting is changed to make the window fit:
  `--guard-width` is no setting that `at_point` lists, and a chain with another guard is not the released
  chain. The job runs the command at every entry on the host and records what the SDK answers, so an entry
  is blocked by a run and by no expectation. A run that fails in another way is no answer and blocks nothing
  ([rule 33](../dev/TESTING.md#the-rules)): the first job on the Spark showed why that has to be said.
- **How it places shorter intervals on the clock of I-08.** A member is 32 records followed by 160 ms without
  a record. At 16 records the SDK forms the windows of a member one after the other, 2 for each member, none
  across two members and none skipped.
- **What its results document names.** Two corrections of the measured path, `timing_advance` in the mode
  `per_slot` and `phase` in the mode `band_xcorr_common`; the study declares both, and a run that names
  another stops the job. The resolution that it states is 94.5 ns at `demo_20mhz` and 16.6 ns at
  `ota_100mhz` in delay, and 24.7 Hz at 16 records and 12.0 Hz at 32 in Doppler, about twice the Doppler cell
  of the window.

So, unless a run on the Spark answers otherwise, **F4 gains one pair that is new, at 80 ms, and this
project's chain alone at 20 and 40 ms.** That is the first reading for the owner, [below](#readings-of-the-half-step-to-confirm).

### The two targets and the order

Rule 2 holds at every entry. The released chain has two frozen values of `cfar.pfa` at an entry, each found by
the declared search of I-08 on the target-absent trace alone: one at the target that the windows of the entry
resolve and one at the common target, 5 alerts of 128, counted in whole numbers. This project's chain has two
thresholds of one head. A pair is formed at each target. The search region is that of I-08 at every entry and
is a part of the operating point. At 32 occasions the two targets are one.

For each entry the record of the released chain is frozen and hashed before a target-present record of that
entry is read, and the head of this project's chain is fitted after it and named by it:
`ws-<cell>-dd-srs-i<occasions>-<16 digits of the hash>`. A head at an entry that the SDK refuses names the
record that holds the refusal. The heads `i32` and `w8` of I-08 are kept as they are.

### The place of the target

`place_of` in `src/ocudu_cuda_isac/episodes/srs_sweep.py` forms the delay-Doppler map of a window from the
stored channel g H on the comb, the oracle stage `o0_reference` of I-08, with the window mean removed: an
inverse transform over the comb and a transform over the occasions, with no taper and no correction, sampled
8 times finer than its cell. Its peak inside the search region is the place of the target. A window whose
moving power lies more than 120 dB under its whole power has no place.

An alert of the released chain lies at the target where an observation of it inside the search region lies
within the stated resolution of that place, in delay and in Doppler, the shorter way round the Doppler span.
A row of the released chain states its detected count, how many of those alerts lie at the target, how many
lie off it, how many have no place, how far the nearest observation lies from the place, and how many have a
target-absent partner that alerts as well, since both members of an entry hold one noise realization. A row
of this project's chain places nothing: it states how many target-present scores lie above every
target-absent one, and the same count of partners. These distances at every entry are what stands in for the
control without the phase compensation of the SDK, which stays with DT-11.

### The job: six stages per cell

`scripts/run_srs_sweep.py`, with the commands `plan`, `run --cost FILE` and `status`, in
`results/runs/i08-sweep-<16 digits of its plan hash>`, which is `i08-sweep-b8532c5ac60ddad0` for the tree. It
first holds the files that `isac-sdk` imports
against the digest of the proof that the job of I-08 kept, and runs the SDK's own tests no second time: every
entry is then run by the environment that decided the entry of 32. Each stage ends in one record, is never
run twice and overwrites nothing.

A run of the SDK returns to the job in two ways: it wrote its results document, or its last line is an
answer of the SDK about its configuration or its intervals. Any other end is a failed run, an error of the
device, a timeout or a status of 0 without a document among them. The job then stops with the end of the
log, the directory of the run is set aside as `<name>.failed-<n>` with its log and its record, nothing is
frozen, and the next start makes the run once more. Where a run fails the same way twice, its log decides
what it is.

| Stage | Does | Record |
| --- | --- | --- |
| `read` | Every file of the job of I-08 that this step reads, against the hash that job binds it by, and the decisions of the entry of 32 formed again | `read.json` |
| `point` | The released chain at each further entry: `at_point` with `--cpi-slots`, `--snapshot-interval-s` and `--pfa`, searched at both targets on the target-absent trace. One frozen record for each entry, decided or blocked | `point.json`, `entries/<tag>/at_point.json` |
| `detect` | After the freeze: every decided entry on the target-present trace at both values, with every observation inside the region | `detect.json`, `decisions/<tag>-<target>.jsonl` |
| `chain` | One head of this project's chain for each further entry, fitted after the record of that entry | `chain.json`, `chain/` |
| `place` | The place of the target in every target-present window of every entry | `place.json`, `places/<tag>.jsonl` |
| `rows` | The rows of F4 at each entry and both targets, the alerts at the target, the pairs, the floors as a report, and the entry of 32 against the kept rows | `rows.json` |

The job needs the GPU for the runs of the SDK and holds the host by rule G5. It starts on a committed tree
(rule 27): where Git names a change or an untracked file, the job names it and does not start, and
`--uncommitted` records the start as it is, with what Git named. A quick job runs on the applied patch.

### Records of the half step

| Record | Schema | Holds |
| --- | --- | --- |
| `experiments/infocom_ws/baseline/sweep.json` | `ws-srs-sweep/v1` | The declared study. It names the study and the plan of I-08 by hash. An input of the plan hash: not edited once the job has run (rule 17). |
| `environment.json` | | The digest of the files that `isac-sdk` imports, at the start of the job, beside that of the proof. |
| `<cell>/entries/<tag>/at_point.json` | `sweep-entry/v1` | One entry of the released chain: decided, with every command line, the configuration, both searches and its hash; or blocked, with the SDK's last line, what was read at the pin, and `blocked_by`, which of the two answers of the SDK it is. |
| `<cell>/runs/<tag>/<name>/`, `<name>.failed-<n>/`, `<name>.interrupted-<n>/` | | One run of the SDK with its log and its record. A failed and an interrupted attempt stay beside the run that replaced them and are records of nothing. |
| `<cell>/decisions/*.jsonl` | `sweep-decision/v1` | One line per window: eligible or skipped, the alert, and every observation inside the region. |
| `<cell>/rows.json` | `sweep-row/v1` | The rows, the pairs with their tables, the refused pairings with the reason, the floors, and the shortest entry at which a chain detects. |
| `srs_sweep.json`, `registry.json` | `srs-sweep/v1` | The record of the step: for each cell and entry the frozen record with its two values of `cfar.pfa`, both arms at both targets with their denominators and skipped windows, the pair tables, the alerts at the target, the acquisition time, and the counts by noise level and clutter state. |
| `sweep_cost.json`, of the quick check | `srs-sweep-cost/v1` | What the job costs on the host, from a quick job with a run of the SDK on two sizes (rule 23). The job starts with it. |

The draft of the cell list gains 12 planned cells of F4, `f4-<cell>-i<occasions>-sdk-at_point` and
`f4-<cell>-i<occasions>-project` at 4, 8 and 16 occasions, with the factor `interval_occasions`; a cell holds
both targets of its entry, as a cell of F13 does. The family states the common target of 5 alerts of 128. The
cell list holds 207 cells. The four cells of the released chain at the entries that the SDK refuses are marked blocked,
with the reason of the run, by the freeze of I-15, which takes it from the registry of the job: the draft of
the cell list is not edited behind a gate that read it.

### The gate of the half step

The driver of I-08 has three more cases, and the quick check a fourth, each with the index I-08.5 on its
lines: `sweep_job`, `sweep_records`, `sweep_refusals` and `sweep_cost`. `make check-i08` then runs 10 cases
and `make accept-i08` 8.

**Conditions.** The study reads the complete job of I-08 of the plan it names. The 12 planned cells are those
that its entries realize. Every file read of the job of I-08 has the hash that job binds it by, and the
decisions of the entry of 32 formed again are the kept ones, in the job and at the commit of the gate. Every
entry was run by the environment that the job of I-08 proved. A decided entry changed the three settings that
it lists and no other, was frozen on target-absent windows alone, names the corrections that the study
declares, and has the hash it names; a blocked entry holds an answer of the SDK, the refusal of its
configuration or the statement that it formed no interval, and a refusal names the window that was read at
the pin. An entry that is blocked by any other message fails the gate (rule 33), and so does a decided entry
whose results document states another CFAR window than was read at the pin. Each head was frozen at or after the record of its entry and names it. The
decisions formed again from the results documents are those of the record. Every row adds up, the alerts at
the target counted again from the decisions and the places are those of the row, and a pair varies the chain
alone at one interval and one target. The rows of the entry of 32 hold the counts of the rows that the job of
I-08 kept, by noise level and clutter state as well, and its pair the table of the kept pair. The floor is
that of the entry of 32. Each of the four seeded faults of the card is refused with its reason.

**Stated and no condition.** The detected counts, the values of `cfar.pfa`, the distances of the observations
from the place of the target, the floor of a further entry, and the shortest entry at which a chain detects.
No figure of the diagnostic of I-08 is an expectation (rule 22).

### The order on the Spark

```
make check-i08                                                 # both quick jobs; writes cost.json and sweep_cost.json
git add -A && git commit                                       # the job and the gate read a committed tree
python scripts/run_srs_sweep.py run --cost results/runs/<i08 check run>/srs_sdk_baseline/sweep_cost.json
make accept-i08                                                # reads the job of I-08 and the job of I-08.5
```

The environment `isac-sdk` exists since `make baseline-env` of I-08. The job of I-08 is kept and is not run
again. A quick job is not at the operating point of the job, and no sentence about the sets is taken from it
(rule 29). Nothing that is no part of the commit lies in the checkout when the job starts: a patch file, an
archive of a run directory and a diagnostic tool are kept beside it. The job is left to end, or to stop by
itself. A job that stops names the log that says why, and that log is what is sent back.

<a id="the-first-run-of-the-half-step"></a>

### The first run on the Spark, and why it is not the acceptance

On 2026-12-11, on `spark-ecf8`, in the order of the card. **The gate passed, and the step is not accepted on
that run: one cell of the job is wrong, and the gate did not fail on it.**

| Part | When (UTC) | What it showed |
| --- | --- | --- |
| `make check-i08` | 21:40:59, under six minutes | Passed on its first start: 141 unit cases with none skipped, 10 of 10 cases and 67 of 67 checks. Both quick jobs ran on `cuda`. At both cells the SDK refused 4 and 8 records with the message and the numbers read at the pin, and decided at 16. |
| The commit | | `5029577`, 19 files, 5,075 insertions and 47 deletions: the delivered patch. |
| The job, first start | 21:51:54 | Started beside one untracked file, an archive of the quick check, and recorded that. Stopped by hand during the first run of the SDK at 16 occasions at `demo_20mhz`. |
| The job, second start | 21:52:41, about two minutes | Completed, in `results/runs/i08-sweep-222c1a6f0868f643`. |
| `make accept-i08` | 21:56:55, under a minute | `BUILD ACCEPTED` at `5029577`, run `i08-spark-ecf8-20261211T215655Z`: 77 PASS, 40 NOTE and no FAIL, 8 of 8 cases and 65 of 65 checks. |

**What is wrong.** At the second start the job set the stopped attempt aside and made the run again: the
SDK's command at 16 occasions on the target-absent trace of `demo_20mhz`. It ended with status 1 and the last
line `For more detailed error information, run with CUDA_LOG_FILE=stderr`. That is an error of the device.
The job froze the entry as a blocked cell with that line as its reason, record `dfe84293c40bf651`, as if the
SDK had refused its configuration, and the row of this project's chain there became the arm of no pair. The
gate printed the line as a blocked cell *with the reason that a run showed*, added that the message *names
something else or nothing* of what was read at the pin, and passed.

The SDK does not refuse that entry. Read at the pin, its window needs 25 of 32 Doppler bins. In the quick
check of the same hour the same command decided at that entry of that cell, on 24 target-absent windows, and
at `ota_100mhz` the job itself decided on 256. Why the device failed is not known here: the log of that run
is on the Spark, `results/runs/i08-sweep-222c1a6f0868f643/demo_20mhz/runs/i16/search-1.00e-12/sdk.log`, and
was not sent. What is known is its place. The SDK runs its windows on worker processes on the device: a log
of the quick job reads `24 snapshots on 3 worker processes, processing on cuda`. And the failed run started
less than 40 s after a run of the same command had been stopped by hand. Whether workers of the stopped run
still held the device is what that log and the host can say, and nothing here asserts it.

**What was wrong in the build, twice.** The job read the card's words *an entry at which the SDK's own
command forms no interval, or refuses its configuration, is a blocked cell* as: any run that ends without a
results document. And the gate held a blocked entry to having a reason, and stated beside it whether that
reason was the one read at the pin, where it should have failed. Neither unit module had a run that failed in
a third way: the double of the SDK answered or refused, as the SDK did on the CPU of the development host.

**The correction, [rule 33 of the testing page](../dev/TESTING.md#the-rules).** An entry of the released
chain is blocked by an answer of the SDK and by nothing else: the refusal of its configuration, in the words
that were read at the pin, or the statement that it formed no interval of the asked length. A run that ends
in any other way is a failed run. The job stops on it, prints the end of its log, sets its directory aside
as `<name>.failed-<n>` and freezes nothing; the next start makes the run once more. The checker refuses a
blocked record whose message is no such answer, and a refusal that names another window than the one read at
the pin, so the gate fails on either. The same check now holds the arm `as_shipped` of I-08, whose accepted
reason is the SDK's own statement that it formed no interval of 128 records. The rule is a field of the plan,
`blocked_by`. The plan of the tree is therefore another, `b8532c5ac60ddad0`, and its job runs in a directory
of its own. `sweep.json` has the bytes of the first job (rule 17), which a unit case holds, and when the
correction was built the plan of the tree without that one field hashed to `222c1a6f0868f643`: the two plans
differ by the rule and by nothing else. The directory of the first job stays where it is and is cited by
nothing.

Two smaller things of the same run are corrected with it. The job of record does not start on a tree that
holds a change or an untracked file: it names them and stops, and `--uncommitted` records such a start as it
is. And the cost counts an entry that the SDK refused in the quick job as the one run that asks it again:
the quick check had written 53.2 min for a job of about three.

**What the first job counted, for the reader who plans.** Counts of validation windows of a job that is not
the job of record. They are provisional until the job of the plan of the tree has produced them again, and
they grade nothing.

| Entry | Chain | `ota_100mhz`: detected, alerts | `demo_20mhz`: detected, alerts |
| --- | --- | --- | --- |
| `i4`, 20 ms, own target | released | blocked, refused by the SDK | blocked, refused by the SDK |
| | this project | 836 of 1,024, 10 of 1,024 | 599 of 1,024, 10 of 1,024 |
| `i8`, 40 ms, own target | released | blocked, refused by the SDK | blocked, refused by the SDK |
| | this project | 499 of 512, 5 of 512 | 447 of 512, 5 of 512 |
| `i16`, 80 ms, own target | released | 252 of 256, 5 of 256, at `cfar.pfa` 1.13e-02 | **not counted: the failed run** |
| | this project | 256 of 256, 5 of 256 | 253 of 256, 5 of 256 |
| `i32`, 160 ms, the pair of I-08 | released | 128 of 128, 5 of 128 | 127 of 128, 4 of 128 |
| | this project | 128 of 128, 5 of 128 | 128 of 128, 5 of 128 |

At `ota_100mhz` and 80 ms the pair holds 252 windows that both chains detect, 4 that this project's chain
detects alone and none that the released chain detects alone, and of the 252 alerts of the released chain 246
lie at the target within the 16.6 ns and 24.7 Hz that it states, with the nearest observation +0.3 ns and
-0.3 Hz from the place in the median. At 160 ms 127 of its 128 alerts lie at the target at `ota_100mhz` and
125 of 127 at `demo_20mhz`. The entry of 32 occasions equals the rows that the job of I-08 kept, at both
cells, by noise level and clutter state. By noise level this project's chain is not at its ceiling at 20 ms:
at 10 dB it detects 158 of 336 windows at `ota_100mhz` and 49 of 336 at `demo_20mhz`, at the target of the
entry.

**What that says of the second decision of the owner.** F4 was to gain entries that are not at their
ceiling. For this project's chain it does, at 20 and 40 ms. For the pair it gains one entry, 80 ms, and at
`ota_100mhz` that entry is close to its ceiling as well: 252 and 256 of 256. The released chain has no row
under 80 ms, because its shipped configuration does not fit a Doppler axis that short. A pair under 80 ms
needs the arm with a narrower guard that [the first reading](#readings-of-the-half-step-to-confirm) leaves
to a study of its own.

<a id="accepted-run-of-the-half-step"></a>

### The accepted run of the half step

**Accepted on 2026-12-11 as a build acceptance.** `make accept-i08` passed on `spark-ecf8` at commit `545cc7d`,
run `i08-spark-ecf8-20261211T224845Z`, in under a minute: 79 PASS, 39 NOTE and no FAIL, 149 unit cases of seven
modules with none skipped, 8 of 8 cases and 67 of 67 checks of the driver, hardware
gate closed. The gate launched nothing, read the job of I-08 and the job of this step, and ran neither suite.
Nothing below is a result: every count is of the validation windows on which its threshold was frozen, and
the gate grades none of them.

| Part | When (UTC) | What it showed |
| --- | --- | --- |
| `make check-i08` | 22:36:38 | Passed on its first start: 149 unit cases with none skipped, 10 of 10 cases and 67 of 67 checks. It wrote 10.1 min and 0.02 GB for the job. |
| The commit | | `545cc7d`, 11 files, 546 insertions and 61 deletions: the correction, on `5029577`. |
| The job | 22:44:33, 3 min 50 s | `results/runs/i08-sweep-b8532c5ac60ddad0`, on its first start, on a committed tree, left to end. No run failed and none was set aside. |
| `make accept-i08` | 22:48:45 | `BUILD ACCEPTED`. |

**The released chain at each entry.** At 4 and at 8 occasions the SDK's own command refuses its shipped
configuration at both cells, with the message and the numbers that were read at the pin, 17 of 8 and 19 of
16 Doppler bins: four blocked cells, each by an answer of the SDK. At 16 occasions it decides at both cells,
with the corrections `timing_advance: per_slot` and `phase: band_xcorr_common` and a CFAR window along
Doppler of 6 guard and 6 training bins a side, as read. Each search ran 12 times on 256 target-absent windows
and on no target-present one. The entry of 32 occasions is the record of I-08, read by its hash; its 256
decisions formed again are the kept ones, and its rows and its pair table are those of the kept job at both
cells, by noise level and clutter state as well.

| Cell | Entry | `cfar.pfa`, own target and common | Alerts, of allowed | Stated resolution |
| --- | --- | --- | --- | --- |
| `ota_100mhz` | `i16` | 1.13e-02 and 1.34e-02 | 5 of 5 and 9 of 10, among 256 | 16.6 ns, 24.7 Hz |
| `ota_100mhz` | `i32`, kept | 1.19e-02 | 5 of 5, among 128 | 16.6 ns, 12.0 Hz |
| `demo_20mhz` | `i16` | 2.32e-02 and 2.97e-02 | 5 of 5 and 10 of 10, among 256 | 94.5 ns, 24.7 Hz |
| `demo_20mhz` | `i32`, kept | 2.69e-02 | 4 of 5, among 128 | 94.5 ns, 12.0 Hz |

**The rows, at the target of each entry.** Detected target-present windows, with the alerts among the
target-absent ones in brackets.

| Entry | Window | `ota_100mhz`, released | `ota_100mhz`, this project | `demo_20mhz`, released | `demo_20mhz`, this project |
| --- | --- | --- | --- | --- | --- |
| `i4` | 20 ms | blocked | 836 of 1,024 (10) | blocked | 599 of 1,024 (10) |
| `i8` | 40 ms | blocked | 499 of 512 (5) | blocked | 447 of 512 (5) |
| `i16` | 80 ms | 252 of 256 (5) | 256 of 256 (5) | 228 of 256 (5) | 253 of 256 (5) |
| `i32` | 160 ms | 128 of 128 (5) | 128 of 128 (5) | 127 of 128 (4) | 128 of 128 (5) |

At the common target, 5 alerts of 128, which allows 40, 20, 10 and 5: this project's chain detects 865, 506,
256 and 128 at `ota_100mhz` and 655, 454, 254 and 128 at `demo_20mhz`, and the released chain 252 with 9
alerts and 230 with 10 at 80 ms. No window was skipped by either chain at any entry.

**The pairs.** Target-present windows that both chains detect, the released chain alone, this project's
chain alone, and neither. A table of counts and no statistic: nothing is ranked on validation entries.

| Pair | Both | Released alone | This project alone | Neither |
| --- | --- | --- | --- | --- |
| `ota_100mhz`, 80 ms, own target | 252 | 0 | 4 | 0 |
| `ota_100mhz`, 80 ms, common target | 252 | 0 | 4 | 0 |
| `ota_100mhz`, 160 ms | 128 | 0 | 0 | 0 |
| `demo_20mhz`, 80 ms, own target | 228 | 0 | 25 | 3 |
| `demo_20mhz`, 80 ms, common target | 230 | 0 | 24 | 2 |
| `demo_20mhz`, 160 ms | 127 | 0 | 1 | 0 |

**By noise level, at the target of each entry.** Detected of the target-present windows of a level.

| Cell and chain | Level | `i4` | `i8` | `i16` | `i32` |
| --- | --- | --- | --- | --- | --- |
| `ota_100mhz`, released | 10 dB | blocked | blocked | 80 of 84 | 42 of 42 |
| | 20 dB | | | 86 of 86 | 43 of 43 |
| | 30 dB | | | 86 of 86 | 43 of 43 |
| `ota_100mhz`, this project | 10 dB | 158 of 336 | 155 of 168 | 84 of 84 | 42 of 42 |
| | 20 dB | 334 of 344 | 172 of 172 | 86 of 86 | 43 of 43 |
| | 30 dB | 344 of 344 | 172 of 172 | 86 of 86 | 43 of 43 |
| `demo_20mhz`, released | 10 dB | blocked | blocked | 57 of 84 | 41 of 42 |
| | 20 dB | | | 85 of 86 | 43 of 43 |
| | 30 dB | | | 86 of 86 | 43 of 43 |
| `demo_20mhz`, this project | 10 dB | 49 of 336 | 104 of 168 | 81 of 84 | 42 of 42 |
| | 20 dB | 214 of 344 | 171 of 172 | 86 of 86 | 43 of 43 |
| | 30 dB | 336 of 344 | 172 of 172 | 86 of 86 | 43 of 43 |

The shortest entry at which a chain detects at least a half and at least nine tenths of the windows of a
level, at the target of the entry: for the released chain 80 ms at every level at `ota_100mhz`, and at
`demo_20mhz` 80 ms but for nine tenths at 10 dB, which it reaches at 160 ms; for this project's chain 20 ms
at 20 and 30 dB at `ota_100mhz` and 40 ms at 10 dB, and at `demo_20mhz` 20 ms at 30 dB, 20 and 40 ms at 20
dB, and 40 and 80 ms at 10 dB. The released chain has no entry under 80 ms, so its shortest entry is the
shortest that its configuration admits and no measure of where it would begin to detect.

**The alerts at the target.** Held to the resolution that the SDK states, against the place of the target on
the stored channel. Every target-present window of every entry has a place.

| Cell and entry | Detected | At the target | Off it | With a target-absent partner that alerts | Nearest observation from the place, median and range |
| --- | --- | --- | --- | --- | --- |
| `ota_100mhz`, `i16` | 252 | 246 | 6 | 5 | +0.3 ns, -0.3 Hz; -13.6 to +24.8 ns, -24.8 to +23.7 Hz |
| `ota_100mhz`, `i32` | 128 | 127 | 1 | 5 | +0.1 ns, 0.0 Hz; -17.4 to +15.7 ns, -12.0 to +11.2 Hz |
| `demo_20mhz`, `i16` | 228 | 225 | 3 | 4 | +1.9 ns, +0.1 Hz; -17.9 to +79.5 ns, -22.6 to +71.2 Hz |
| `demo_20mhz`, `i32` | 127 | 125 | 2 | 4 | +1.1 ns, +0.2 Hz; -6.3 to +104.9 ns, -6.9 to +20.0 Hz |

In the median the observations of the SDK lie within 2 ns and 0.3 Hz of the peak of a map without a
correction, at 80 ms as at 160 ms, and 12 of 735 alerts lie beyond the stated resolution. That is the bound
that keeps the control without the phase compensation of the SDK out of the conditions of this paper, now
counted at both entries at which the SDK decides.

**The floors.** The area under the curve of this project's chain is 0.939, 0.997, 1.000 and 1.000 at 4, 8,
16 and 32 occasions at `ota_100mhz` and 0.841, 0.962, 0.998 and 1.000 at `demo_20mhz`: every entry lies
above the floor of 0.75 of the control entry, and none is only reported.

**Beside the first job.** Every count that the first job stated and that was provisional is the count of
this job: nothing differs. What this job adds is the cell that the first one had lost, the released chain at
80 ms at `demo_20mhz`, with its two pairs.

**What the paper can state of the sweep, each from its rows and each to be confirmed on held-out entries.**
(1) The released chain, with the detection file it ships, decides on intervals of 80 ms and longer on these
occasions and refuses 20 and 40 ms by its own check of its CFAR window: F4 holds the pair at 80 and at 160
ms, and this project's chain alone under that. (2) At 80 ms the pair is no longer at its ceiling at
`demo_20mhz`: this project's chain detects 253 of 256 and the released chain 228, with 25 windows that this
project's chain detects alone and none the other way, and the difference lies at 10 dB, 81 and 57 of 84. At
`ota_100mhz` both are close to their ceiling, 256 and 252. On validation entries that ranks nothing, and it
says where a held-out comparison is informative: at the narrower cell, at the shorter interval, at the
lowest noise level. (3) This project's chain has an operating regime under its ceiling at 20 ms, down to 49
of 336 at 10 dB at `demo_20mhz`, which is the observation-time curve that F13 holds for PUSCH DM-RS. (4) Of
the alerts of the released chain 97 to 99 percent lie at the target within the resolution it states. It may
not state: that the released chain cannot detect under 80 ms, since a configuration with another guard was
not run and would not be the released one; an accuracy of the SDK; or a ranking of the chains before the
frozen protocol.

**The first job and its gate run were removed by the owner after this acceptance**,
`results/runs/i08-sweep-222c1a6f0868f643` and `results/runs/i08-spark-ecf8-20261211T215655Z`: one held the
record of the failed run and the other had accepted it. [The section above](#the-first-run-of-the-half-step)
is what remains of them. The log of the failed run was not read before, so what the device reported stays
unknown; rule 33 does not depend on it.

### What a development host showed of the half step

Built without the Spark, the sets or the kept jobs (rule 25). What ran there:

- **The pinned SDK itself, on the CPU**, at 4, 8, 16 and 32 records at both cells: everything of [the
  section above](#resolved-at-the-pin-and-on-a-first-run). `tests/unit/test_srs_sweep_sdk.py` launches it and
  holds the double of the driver against it: the configuration that the SDK prints, the words and the numbers
  of its refusal, its windows on the clock of I-08, its corrections and its stated resolution. A mover on a
  fabricated channel is observed by the SDK at the place that `place_of` gives, within the stated resolution.
- **The unit vectors of the card**, in `tests/unit/test_srs_sweep.py`: the Doppler cells, the alerts that each
  target allows, the windows of a member, the place of one moving path within a cell, an observation inside
  and outside the stated resolution, an alert whose partner alerts, and the four refusals.
- **The whole order behind the doubles**, quick check, job and gate, on a stand-in of the kept jobs with a
  member of 32 occasions: 10 of 10 and 8 of 8 cases, the entries of 4 and 8 blocked with the SDK's message,
  the entry of 16 decided, and the entry of 32 equal to the rows of the stand-in job of I-08. Seeded faults
  each fail their own check. No figure of that run is a figure of the study.
- **138 unit cases of the six modules of the gate file, none skipped**, with and without a stand-in of the
  job directories in the tree (the ninth line of the split). Eight of them came with the correction after the
  first run: a run that fails on the device stops the job, freezes nothing, is set aside and is made again;
  the record that the first job froze fails the checker and, seeded into a whole job, the gate; the plan of
  the tree is that of the first job with the rule added; and a job of record does not start on a tree that
  holds an untracked file.

What only the Spark can answer, each by the first quick check: every run of the SDK on `cuda`; that the
environment has the digest of the proof of the kept job; the reading of the kept jobs of I-07 and I-08 from
the disk; whether the pinned SDK answers at 4 and 8 records on the host as it did on the CPU; the cost; and
every figure of the sets.

No switch of the driver's configuration is turned off by a unit case. The unit configuration puts the counts
of the stand-in in the place of those of the sets, `expect.sweep.negatives` and `expect.sweep.allowed`, and
the study of a unit case names a common target of 5 alerts of its own target-absent members. The numbers of
the tree behind them are held by `TreeTests.test_the_configuration_of_the_driver_names_the_study_and_the_counts_of_the_half_step`
of `tests/unit/test_srs_sweep_driver.py`, against the checker, and by the vectors of `tests/unit/test_srs_sweep.py`.
What the doubles replace, the programs of `isac-sdk`, is held against the real SDK by `tests/unit/test_srs_sweep_sdk.py`.
One answer of the double is held against nothing but the Spark: the line of the failed run, which the double
repeats word for word and to which it adds nothing that the host did not show.

<a id="readings-of-the-half-step-to-confirm"></a>

### Readings of the card of the half step, as accepted

The owner ran the job on the study as declared and accepted the step on it (2026-12-11). The study lists eleven readings in full. Five decide what the paper will say. The study is an input of the
plan hash, so the first three are decided before the job runs.

1. **The released chain is blocked at 4 and at 8 occasions, and nothing is changed to unblock it.** F4 then
   holds a pair at 16 and at 32 occasions, and this project's chain alone at 4 and 8. The other reading, an
   arm with a narrower guard at those entries, is a control of a study of its own and is not built: it would
   be a chain that NVIDIA did not release, at a setting that this project chose.
2. **"The shortest interval at which it detects" is stated at two fractions**, at least a half and at least
   nine tenths of the target-present windows of a noise level. The card names no fraction.
3. **The place of the target is the peak of the map without a taper, sampled 8 times finer than its cell**,
   as the diagnostic of I-08 sampled its own, and a window that moves less than -120 dB has no place.
4. **A cell of the cell list holds both targets of its entry**, as a cell of F13 does, so 12 cells are
   planned and not 24.
5. **The environment is held against the proof of the job of I-08, and the SDK's tests are not run again.**
   Where the files that `isac-sdk` imports differ from that proof, the job does not start.

## Left to the twin

The baseline paced as a second MPS client, the comparison with the SDK's library of S6.2, the learned
candidates and NeuralMTI, and the released dApps (DT-11, DT-12, DT-23). The text of the role of the SDK in
`ext/lock.json`, a reference that is never built or installed in `isac`, stays true and is not edited by this
step: the lock is a shared file of the demonstration guard, and the twin's ticket amends it with the others.
The pair of the cell `srs` of F3 with the cell `pusch_dmrs` is formed by I-09, which holds both rows.
