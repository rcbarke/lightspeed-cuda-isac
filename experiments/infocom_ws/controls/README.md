# The two controls of the learned suppressor (implementation index I-21)

A step behind the frozen addendum of I-20. Its card is
[I-21 of the plan](../../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-21). This page is the handoff of
the step: why it exists, the order in which it is run on the Spark, what each command reads and
writes, how the build read the card, and what a development host showed and could not show.

Selector `srs_sdk_baseline`, label `control` on every record. **Nothing here is an arm or a row
of F15, and nothing here is a statement about the released chain:** the rows of F15 stand as the
addendum froze them.

**Built on 2026-12-18 and not run on a host yet.**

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
