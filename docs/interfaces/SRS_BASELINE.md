# The released SRS chain as the baseline

Implementation index I-08 of [the workshop paper](../dev/DEVELOPMENT_INFOCOM_WS.md#i-08), selector
`srs_sdk_baseline`: a lean pass of [S6.15](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-15) with the rows of that
family in [S6.7](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-7). **Built on 2026-12-11 and not accepted.** Nothing on
this page is a result: the step runs on validation entries, and it grades nothing.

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

## Left to the twin

The baseline paced as a second MPS client, the comparison with the SDK's library of S6.2, the learned
candidates and NeuralMTI, and the released dApps (DT-11, DT-12, DT-23). The text of the role of the SDK in
`ext/lock.json`, a reference that is never built or installed in `isac`, stays true and is not edited by this
step: the lock is a shared file of the demonstration guard, and the twin's ticket amends it with the others.
The pair of the cell `srs` of F3 with the cell `pusch_dmrs` is formed by I-09, which holds both rows.
