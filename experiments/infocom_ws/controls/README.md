# The two controls of the learned suppressor (implementation index I-21)

A step behind the frozen addendum of I-20. Its card is
[I-21 of the plan](../../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-21). This page is the handoff of
the step: why it exists, the order in which it is run on the Spark, what each command reads and
writes, how the build read the card, and what a development host showed and could not show.

Selector `srs_sdk_baseline`, label `control` on every record. **Nothing here is an arm or a row
of F15, and nothing here is a statement about the released chain:** the rows of F15 stand as the
addendum froze them.

**Built on 2026-12-18 and accepted on the Spark on 2026-12-19 (UTC):**
[the accepted run](#the-accepted-run).

## Why the step exists

The rows of I-19 state that the released chain with checkpoint v0.1.0 reports no detection and
no false alarm in the room. The probe of I-20 showed what those zero counts are:

- **They are no counting error.** Both arms run the command that the release documents for the
  checkpoint, with the same detection file, `examples/simulation/parking-lot/neural-mti.json`;
  the arm without the stage is the release's own `--no-neural-mti`. The application returned
  zero observations.
- **They are no measurement of the network.** With the stage on, the pin crops the map to the
  span of the checkpoint, 107 range bins, and its detector does not wrap over the range edges.
  Under the shipped file, a guard of 6 and a training window of 41 range bins a side, it can
  flag range bins 47 to 59 alone: path lengths of 57.3 to 72.0 m. The strongest returns of the
  room lie within 18.3 m. The arm without the stage evaluates every cell.
- **So the pair is no like-for-like comparison.** One arm can see the room and the other cannot.

The page of the pin says that the two runs compare like with like, since both report from 0 to
125 m. The window that they report is the same; the cells that their detectors evaluate are not.

The configuration is the one that an early-access release ships with its parking-lot example,
with a shared path for training and detection planned. By the owner's decision of 2026-12-18 it
is the starting point of a platform that is expanding, and no universal setting. It is respected
as shipped. This step stands two controls behind the finding, so that what is said of the
suppressor is said of the right thing.

| Control | What it asks | What it reads |
| --- | --- | --- |
| The control of a mover | Does the chain with the released weights report a target at all, and is the band what decides it | Three synthetic members from the closed form of the pin. No entry of a set |
| The matched detector | What do the map before the network and the map behind it give one and the same detector | The validation traces of the kept job of I-19, and, behind a freeze, the held-out traces of the unit `neuralmti-100` |

## The order on the Spark

Apply the patch **after** `make accept-i20` has ended: the run of I-20 holds the host and asks
for a committed tree. Each command says what it wrote. `mover`, `validate` and `run` hold the
host by rule G5 while they launch; nothing else launches anything.

```bash
make check-i21                                     # static, the unit modules, the driver: what the step finds here
python scripts/ws_controls.py mover                # the synthetic mover, with the checkpoint and without the stage
python scripts/ws_controls.py validate             # the matched detector on the validation traces; every threshold
python scripts/ws_controls.py freeze --by "NAME"   # writes experiments/infocom_ws/controls/controls.json, once
git add experiments/infocom_ws/controls/controls.json && git commit -m "I-21: the controls frozen"
python scripts/ws_controls.py run                  # the matched detector on the held-out traces, once
python scripts/ws_controls.py reduce               # metrics.json, findings.json and notes.md of the controls
git add experiments/infocom_ws/controls && git commit -m "I-21: the controls reduced"
make accept-i21
```

- **How long it takes, as far as the probe of I-20 says.** That probe took 2 min 18 s for eight
  launches of the measured application on the validation traces. `mover` is two launches on a
  trace of three members: under a minute. `validate` is four launches on those validation
  traces: about a minute. `run` is four launches on the held-out traces, which are half the
  size. `reduce` resamples 10,000 times over 64 and 32 entries: well under a minute. The two
  gates take about a minute each. **About ten minutes in all**, none of it a fit or a trace.
  These are extrapolations and no measurement of this step.
- **Where `mover` does not say HOLDS,** stop and send back the record that it names. `freeze`
  refuses behind such a record. The cause is established before anything else is run.
- **Nothing is written below a directory that the addendum holds in an archive.** The records
  of the host go to `results/runs/i21-controls-<hash>`, those of the tree to this directory. The
  traces of both jobs are read where they are. The indexes of I-20 stand.

## What each control is

**The control of a mover.** Each member is a direct path at 12 m in white noise. One holds a
mover that starts at 69.0 m and closes at 5 m/s, so that its path stays inside the band over the
ten intervals of the cadence; one holds the same mover from 33.0 m, which stays outside it; one
holds none. 5 m/s is the rate of the path length. The release names 3 to 8.4 m/s for the speed
of the targets of its training, and a path length changes at up to twice the speed of a target,
so the rate is one that those targets produce. The application runs at the false-alarm setting
of the shipped file. The control
holds where, with the checkpoint, the first mover is reported in every decided interval and the
probe reads it as `above_the_threshold`, the second is reported in none and the probe reads it
as `outside_the_evaluated_band`, both are reported without the stage, and the empty member is
reported by neither arm.

**The matched detector.** The CFAR of the shipped file as the application resolves it with the
stage on, with its guard and its training extent along range set to zero, by the pin's own
`cfar_stage`. The noise estimate of a cell is then the average of 24 cells of its own range
column, beyond the guard along Doppler, which wraps; every cell of the cropped map is evaluated.
The score of a decided interval is the largest ratio of a cell to its noise estimate inside a
region, in dB. Two regions: `whole`, the search region as the study of I-19 holds it, zero
Doppler included, which is the primary one because the rows of F15 count an observation there;
and `outside_the_notch`, the same without the rows within one resolution cell of zero Doppler.
A threshold is the score of the validation negative that the count of I-19 names, 5 in 128, for
each map, each condition and each region. A decision is a score above its threshold.

`reduce` states, for each region and condition and on both groups: the counts of the map before
the network and of the map behind it at their frozen thresholds; the paired difference over
entries, behind minus before, of the detected share and of the alert share, with the interval of
the protocol; and the area under the curve of the score, which asks for no threshold. A
difference is claimed where its interval excludes zero. No expectation is declared: the control
is a measurement, and both signs are stated as they fall.

## How the build read the card, for the owner to confirm

Each reading is in `study.json`, and each is undone by a small patch before the freeze of this
step and by nothing after it.

1. **The band is read as the configuration that the release ships** with its parking-lot
   example, in early access, with a shared path planned. It is not treated as universal and
   not as a fault. The rows of F15 are not changed, and the control of a mover places a target
   where that configuration looks. The planned shared path is named by the release for the
   maps of its training export against those of its detection chain; the release says nothing
   of the window of its detector, so this page calls the band the configuration of the pin and
   no intention of its authors.
2. **The matched detector changes one thing of the shipped CFAR,** its window along range. A
   window along range cannot evaluate the first cells of a map whose range axis does not wrap,
   and the returns of the room lie there: in 85 of 128 validation intervals with a target the
   strongest cell behind the network lies within 8.5 m.
3. **The primary region includes zero Doppler,** as the decision region of F15 does. In 114 of
   128 validation intervals with a target the true range rate lies inside the first Doppler
   cell, so a region without the notch of the stage hides most of a walker from both maps. It
   is stated beside the primary one.
4. **The control is read on the held-out entries that I-20 read,** behind a freeze of its own:
   what keeps it honest is the order. Name the group `reserve` in the study before the freeze
   if it is to be opened in their place; the tool as built reads nothing of it.
5. **No expectation is declared for the matched detector.** The probe of I-20 gave an area under
   the curve for another statistic, outside the notch and over the floor of the map; it is no
   forecast of these counts.
6. **Targets inside the envelope of the release are scope of the twin,** card S6.15, by the
   owner's decision of 2026-12-18: the trained speeds, a scene of the kind that the checkpoint
   was trained in, and a matched detector in every scene.

## What a development host showed

- **The detector of the pin alone,** with no network and no trace: under the shipped file on a
  synthetic 128 by 107 map, at the oversampling of the chain, the pin's own `cfar_stage` flags a
  cell 60 dB over the floor at range bins 47 to 59 and at no other. On the full axis of 4,096
  bins, as without the stage, every bin is evaluated.
- **Both controls on the CPU, with a stand-in network** of the SDK's own class at the weights of
  its initialization (`tests/unit/test_ws_controls_sdk.py`): the control of a mover holds at the
  cadence of the study and at the false-alarm setting of the shipped file; the matched detector
  evaluates every cell, its noise estimate equals the average of its declared window formed by
  hand within 1e-9, and it scores the mover at the path of a room about 30 dB over the empty
  member, where the shipped detector cannot flag it. **This is no statement about the released
  checkpoint.**
- **The step through its act on a copy** (rule 51), by the tool itself on the tree of
  `tests/unit/ws_addendum_double.py` with the addendum frozen and collected there, and the
  process of `isac-sdk` answered by notes of the shape that the SDK-side file writes.

## What a development host could not show

The Spark is the first to read (rule 46):

- **Whether the released checkpoint reports a target at all.** No run has shown it: every arm
  with the checkpoint has reported nothing so far, and the control of a mover is the first to
  place a target where its detector looks.
- The matched detector on the maps of the released checkpoint, on the GPU, and its scores on the
  traces of the room.
- The job of the unit `neuralmti-100` as the run of I-20 left it on the Spark.

## Acceptance

`make check-i21` before the freeze of the step, and `make accept-i21` behind its reduction.
Stated and no condition: every number of a control. The gate holds the seal of version 1, the
addendum untouched, the record of the controls with its seal, the control of a mover holding,
the validation and the held-out records under their checkers, and the reduction of the tree as a
reduction of the host forms it again, byte for byte.

## The accepted run

`make accept-i21` passed on `spark-ecf8` at commit `7cb349a`, run
`i21-spark-ecf8-20261219T003005Z`, on 2026-12-19 at 00:30:05 UTC: 20 PASS, 9 NOTE and no FAIL; 34
unit cases of three modules with none skipped; 4 of 4 cases and 9 of 9 checks of the driver;
hardware gate closed. Every command passed on its first start, and the step took four minutes
from its quick check to its gate, where ten had been estimated.

| Act | Run or commit | When (UTC, 2026-12-19) |
|---|---|---|
| Quick check | `i21-check-spark-ecf8-20261219T002559Z`: 34 unit cases, 2 of 2 cases, 6 of 6 checks | 00:25:59 |
| The control of a mover | `results/runs/i21-controls-a21d365b9cda1905/mover.json`, `ef382a8eb31e83d7` | 00:26:14 |
| The matched detector on validation traces | `validation.json`, `9c7223671cfb8a28`, 512 decided intervals | 00:27:28 |
| The freeze | `controls.json`, seal `ba46ec328f82e7a1`, by Ryan Barker, commit `ce3c5a6` | 00:27:55 |
| The matched detector on held-out traces, once | `held_out.json`, `2243f3f87816c850`, 256 decided intervals | 00:29:24 |
| The reduction | commit `7cb349a` | |
| The gate | `i21-spark-ecf8-20261219T003005Z` | 00:30:05 |
| The indexes of the addendum, read again behind the step | both held against the files of the host | |

The plan of the kept job is `ca5b6a5a68c9104d`, the checkpoint `ada7014720d718f8`, and the
records stand behind the seal `89e612844232472d` of the addendum and `bbea9c4d8c3cad00` of
version 1. Every record carries the label `control` and grades nothing.

### The control of a mover holds

One synthetic trace of the closed form of the pin, three members, two decided intervals each,
read by the measured application under the shipped detection file at its own false-alarm
setting, 1e-12, with the released checkpoint and with `--no-neural-mti`.

| Member | Strongest cell behind the network | Reported with the checkpoint | Reading | Reported without the stage |
|---|---|---|---|---|
| `inside_the_band`, a mover from 69 m | 63.4 m | 2 of 2 | `above_the_threshold` | 2 of 2 |
| `outside_the_band`, the same mover from 33 m | 26.8 to 28.1 m | 0 of 2 | `outside_the_evaluated_band` | 2 of 2 |
| `no_mover` | | 0 of 2 | `outside_the_evaluated_band` | 0 of 2 |

With the stage on the detector evaluates path lengths of 57.3 to 72.0 m, as the probe of I-20
read it. **It is the first run in which the chain with the released weights reported a target,**
and the band decided whether it did: the same mover is reported inside the band and in no
interval outside it, and without the stage it is reported at both places.

**What the network did to the mover.** The record of the control holds the map before the network
and behind it. The path length of the mover closes at 5 m/s, a rate that targets at the speeds
of the release's training produce. In the four decided intervals of the two members with a
mover the network attenuated the cell of the mover by 0.7 to 1.2 dB and the rest of the map by
more: the mover stood 40.7 to 40.8 dB over the floor of the map before the network and 44.4 to
44.8 dB behind it, and under the matched detector its score rose from 37.2 to 37.8 dB before the
network to 42.1 to 43.4 dB behind it. In the member with no mover the strongest cell was
attenuated by about 10 dB. It is one synthetic trace, a direct path and a mover in white noise
with no clutter of a room, and four decided intervals: a control, and no row.

### The matched detector

The CFAR of the shipped file with no window along range: guard 10 and training 12 cells along
Doppler, 24 training cells, every cell of the 128 by 107 map evaluated in every decided
interval. At the cell of each score the noise estimate of the pin equals the average of the
declared window formed by hand within 1.2e-12 on validation and 2.0e-12 on held-out traces. A
threshold is the score of the validation negative that the rule of 5 in 128 names, for each map
by itself, and the freeze holds the eight.

| Region | Condition | Threshold before / behind, dB | Validation, detected of 128 before / behind |
|---|---|---|---|
| `whole`, the primary | `as_estimated` | 8.37 / 5.05 | 128 / 123 |
| `whole` | `rx_drift` | 20.25 / 17.30 | 17 / 27 |
| `outside_the_notch` | `as_estimated` | 8.37 / 3.81 | 104 / 93 |
| `outside_the_notch` | `rx_drift` | 7.83 / 13.85 | 83 / 33 |

On the held-out traces of `neuralmti-100`, 64 decided intervals of a class from 32 entries, read
once behind the freeze. A difference is that of the map behind the network minus the map before
it, paired over entries, with the resampling of the protocol, 10,000 draws.

| Region | Condition | Detected of 64, before / behind | Alerts of 64, before / behind | Detected share | Alert share |
|---|---|---|---|---|---|
| `whole` | `as_estimated` | 64 / 57 | 4 / 2 | -0.109 [-0.219, -0.031], difference | -0.031 [-0.109, +0.047], none |
| `whole` | `rx_drift` | 12 / 13 | 1 / 3 | +0.016 [-0.141, +0.156], none | +0.031 [-0.031, +0.094], none |
| `outside_the_notch` | `as_estimated` | 54 / 47 | 4 / 6 | -0.109 [-0.234, +0.000], none | +0.031 [-0.078, +0.141], none |
| `outside_the_notch` | `rx_drift` | 47 / 19 | 3 / 4 | -0.438 [-0.578, -0.297], difference | +0.016 [-0.062, +0.094], none |

| Region | Condition | Area under the curve before | Behind | Behind minus before | Median score with a target / without, dB, before | Behind |
|---|---|---|---|---|---|---|
| `whole` | `as_estimated` | 1.000 [1.000, 1.000] | 0.975 [0.952, 0.994] | -0.025 [-0.048, -0.006], difference | 26.1 / 6.5 | 10.6 / 3.6 |
| `whole` | `rx_drift` | 0.861 [0.790, 0.922] | 0.619 [0.550, 0.690] | -0.242 [-0.317, -0.163], difference | 17.0 / 9.1 | 11.4 / 8.1 |
| `outside_the_notch` | `as_estimated` | 0.920 [0.863, 0.972] | 0.835 [0.762, 0.911] | -0.085 [-0.151, -0.021], difference | 16.2 / 6.5 | 8.3 / 2.5 |
| `outside_the_notch` | `rx_drift` | 0.901 [0.837, 0.956] | 0.612 [0.531, 0.696] | -0.289 [-0.367, -0.214], difference | 10.1 / 6.3 | 9.5 / 6.7 |

### What the two controls say together, and what they do not

- **The chain with the released weights reports a target.** A mover whose path length closes at
  5 m/s passes the network with about 1 dB of attenuation and stands higher over the rest of the
  map behind it than before it. The zero counts of F15 are therefore counts of where the shipped
  detector looks, as the probe of I-20 read them, and no sign that the network passes nothing.
- **On the walkers of the room the map behind the network separates no better than the map before
  it, under one detector on both.** In the primary region on the estimates as they are, the map
  before the network detects 64 of 64 held-out intervals and the map behind it 57 of 64, at
  thresholds that allow each map the same alerts on validation; the alert shares do not differ.
  The area under the curve is lower behind the network in all four cells of region and
  condition, with every interval below zero. In no cell is a detected share or an area higher
  behind the network by more than its interval.
- **Under the drift of the file of the pin** neither map holds a useful point where zero Doppler
  is read, 12 and 13 of 64, which is what the blocked row of F15 said of the chain without the
  network. Outside the notch the map before the network detects 47 of 64 and the map behind it 19.
- **The two targets differ in more than their speed.** In 59 of the 64 held-out intervals with a
  target the path length of the walker changes by less than one Doppler cell of the interval,
  0.827 m/s, and the walker moves among the returns of a room; the mover of the control closes
  at 5 m/s in white noise. That the network keeps the one and attenuates the other is what both
  controls measured. Which of the differences decides it, the rate of the target, the clutter of
  the scene or its extent, is measured by neither: it is the question that
  [the twin study](../../../docs/dev/DEVELOPMENT_DIGITAL_TWIN.md#s6-15) takes, with targets
  inside the envelope of the release.
- **Not said.** That NeuralMTI is better or worse than a classical chain in general. Anything of
  the detector of the release: the matched detector is not it, it ranks no released
  configuration, and the rows of F15 stand as the addendum froze them. Anything of a scene, a
  trajectory or a checkpoint that was not read. The release is in early access, its interfaces
  and checkpoints may change, and a later release is an entry of its own.
