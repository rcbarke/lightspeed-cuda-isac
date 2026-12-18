# The addendum frozen, collected, reduced and packed (implementation index I-20)

The last step of the review addendum to protocol W version 1. Its card is
[I-20 of the plan](../../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-20). This page is the handoff of
the step: what it added, the order in which it is run on the Spark, how the build read the card
where the card left a choice, what a development host showed and what it could not show. The
page of the addendum under `docs/interfaces/`, one page for the three steps, is written by the
patch that records the acceptance.

Selector `study_metrics`, label `addendum` on every record and row. Nothing here is a claim that
a learned stage is better or worse than a classical one: each is a stage of another party, run
as released, and what is stated is what it does to the rows that the paper holds.

**Built on 2026-12-18. The quick check and the probe ran on the Spark that day, and the study was
refined from the probe before the freeze.** Nothing of this step has been frozen, collected or
reduced: every figure that this page names is a figure of I-18 or I-19 or of the probe on
validation entries, or of a development host, and says which.

## What the step holds

| File | What it is |
| --- | --- |
| `study.json` | the declared study `ws-addendum-study/v1`: what is compared and by which rule, eleven expectations that the validation rows of I-18 and I-19 and the probe led to, each with the criterion that a held-out row is read against, the question that is handed to the longer study with a measured starting point on each of its axes, and the archives. The freeze holds it by hash, so no criterion follows a result |
| `lists.json` | the lists of the addendum, extended: the unit `neuralmti-100` beside `framework-tukey-100`, and the kept jobs of I-18 and I-19. The fourth step of `neuralmti-100`, the stage `map`, reads the map behind the network on the held-out traces by the launches of the probe |
| `suppressor/cells.jsonl` | the eight planned cells of F15, the lines that the module of I-19 forms, SHA-256 `2b2f6fd62496b740` |
| `addendum.json` | the frozen record `ws-addendum/v1`. **Not in the tree yet:** `freeze` writes it once, on the Spark |
| `reduction/`, `dataset/` | `metrics.json`, `findings.json`, `notes.json` and the two indexes with `indexes.json`. Written by the reduction, on the Spark |
| `scripts/ws_addendum.py` | the tool of the addendum of I-18, extended: `probe`, `freeze`, `run`, `block`, and the stage command that `run` starts for the unit of the suppressor |
| `scripts/ws_addendum_reduce.py` | the reduction, the notes and the indexes. It launches nothing |
| `src/ocudu_cuda_isac/evaluation/addendum.py` | the rules of the step, with no file, process or clock: the record and its seal, the comparisons, the rule of two fits, the rows of F15 on held-out entries, the readings of the probe, the separation of the map with no detector, the verdict of each expectation and the archives |
| `baselines/aerial_isac_sdk/map_probe.py` | the probe of the map behind the network. It runs in `isac-sdk` and never imports this project |
| `tests/integration/study_addendum.py` | the driver of the gate, with `configs/integration/study_addendum.json` and `study_addendum_check.json`. It launches nothing |
| `tests/unit/test_ws_addendum_study.py`, `test_study_addendum_driver.py`, `test_ws_addendum_sdk.py`, `ws_addendum_double.py` | the unit gate and its doubles |

No file that version 1 holds by hash is edited: the protocol, its cell list, its lists, the four
files of its runner, the readers and the reduction of I-17 are read as they are. The step edits
three files of I-18, the lists, the tool, and one case of `tests/unit/test_ws_addendum.py`, which
named a line of the plan by its position, and one case of I-19 in
`tests/unit/test_srs_suppressor.py`, which held that the planned cells of F15 were in no file of
the tree until this step set them there: it now holds that they are the lines that the module of
I-19 forms.

## The order on the Spark

Each command says what it wrote. Nothing but `probe` and `run` launches anything, and both hold
the host by rule G5 while they launch.

```bash
make check-i20                                   # static, the unit modules, the driver: what a freeze would hold
python scripts/ws_addendum.py probe              # before the freeze: the map behind the network, on validation traces
#   (ran on 2026-12-18: results/runs/i20-probe-4d060fb8de90045b. Its record is the declared probe, and it is not run again)
# read study.json once more: every criterion and the size of one archive are yours until the freeze
python scripts/ws_addendum.py freeze --by "NAME" # writes addendum.json, once
git add experiments/infocom_ws/addendum/addendum.json && git commit -m "I-20: the addendum frozen"
python scripts/ws_addendum.py run                # both units, each once; start it again to resume
python scripts/ws_addendum_reduce.py reduce      # metrics.json and findings.json of the addendum
python scripts/ws_addendum_reduce.py notes       # results/infocom_ws/a1/manuscript
python scripts/ws_addendum_reduce.py index       # the two indexes and the lists of every archive
git add experiments/infocom_ws/addendum && git commit -m "I-20: the addendum reduced"
make accept-i20
```

- **`run` asks for a committed tree,** as the runner of version 1 does (rules 27 and 34), so the
  frozen record is committed before it. It starts `framework-tukey-100` first and stops behind it
  where the pass of an entry is not of record; `--unit neuralmti-100` then runs the other unit by
  its name.
- **How long it takes, as far as the kept jobs say.** These are extrapolations and no
  measurement of this step. The probe took 2 min 18 s on the Spark, for eight launches of the
  measured application. `framework-tukey-100` replays the validation and the held-out captures
  of `pusch-100`, 10,368 opportunities, through four engines: at the rate of the job of I-18,
  about 0.37 s an opportunity, that is somewhat over an hour an entry and five to six hours for
  the unit with its twelve deciders. `neuralmti-100` forms the occasions of 32 held-out entries
  and runs the commands of the SDK on them with no search: the locked stages of I-19 took 26
  minutes on 64 validation entries with a search, so a quarter to half an hour with the check of
  the set by hash, and its fourth step is eight launches of the probe on traces of half the
  size. The reduction takes a minute or two, the notes seconds, and the indexes as long as the
  hashing of the kept jobs and the set takes, ten minutes to half an hour.
- **The probe is optional and cannot be made up later.** `freeze` asks for it, or for the word
  `--without-probe`, which leaves the cause of the null of the suppressor not established and
  says so in the record. Behind the freeze the probe is refused.

## How the build read the card, for the owner to confirm

Fourteen readings. Each is in `study.json` or in a docstring where it acts, and each is undone by
a small patch before the freeze and by nothing after it.

1. **The thresholds of the paper and the two other points.** A row of F9 of the second receiver
   in version 1 is the frozen CNN that was fitted on the executed estimate of DeepSig-OCUDU, on
   the filtered estimate, at the threshold of its fit: the reduction of I-17 forms it so. The rows
   of the trained filter *at the thresholds of the paper* (`version_1`) are that. The point of a
   filter of its own (`own_point`) is the one that I-18 froze, for the CNN that the study of the
   Framework names, fitted on the pilot least squares. The same artifact at the threshold of its
   own fit is what I-18 called the thresholds of version 1 and found 35 to 520 alerts at: it is
   stated as the *carried* threshold, and the expectation on threshold sensitivity reads it. No
   pair mixes two points.
2. **The points of the three filters of version 1 are formed by the freeze,** from their
   validation scores in the dataset of version 1, by the rule of I-18, so that nothing is
   thresholded behind the freeze. The card allows the reduction to form them; the freeze is
   earlier and reads no held-out score.
3. **The validation half of `neuralmti-100` is the kept job of I-19.** The unit launches the SDK
   on the held-out entries alone, and copies the frozen record of the points byte for byte. A run
   of the SDK that has its record is not made twice, and the environment is held against the
   proof of the kept job, so the tests of the SDK are not run a second time.
4. **A held-out row of F15 carries the operating point of its validation row.** The checker of
   I-19 holds the alerts of a row against the count that the rule allowed among validation
   negatives. On held-out negatives that count is a measurement, so the checker reads the row
   with its alerts capped there, and the row keeps its own count with the excess beside it.
5. **The timed pair is that of I-18 and is not measured again.** It is the figure of a build
   acceptance: one session, 20 calls, no slot timing of the Framework, against no deadline.
6. **A line of the campaign of the addendum is not graded.** Its rows are stated beside those of
   the paper and grade no claim of version 1, so a line says `graded: false`.
7. **A changed tool behind the freeze is a NOTE and refuses nothing.** The study, the lists and
   the cells are refused where their hash moved; a tool is repaired where a run shows a fault,
   and the session and the gate say which tool changed.
8. **The rule of two fits is applied to every comparison of a trained configuration,** the one
   with DeepSig-OCUDU among them, and for the two recipes under one seed with the larger of
   their two spreads.
9. **Parity is formed on the windows that both hold.** The job of I-18 formed its rows on the
   windows that every arm of a capture held, which may be fewer than the unit holds; the counts
   of both are in `parity.json`.
10. **The size of one archive stands in for the owner's.** `archives.limit_bytes` is 126.80 GB,
    the largest archive that was published of version 1. State another in that field before the
    freeze. An index above 50 MB stays on the host and in its archive, and the tree holds its
    hash, so that this step adds no pointer of Git LFS.
11. **The criteria of the expectations are the build's.** They were written from the validation
    rows and the words of the owner on 2026-12-18: within 1.0 dB of the default filter, 50 to
    200 us of added median service time, no claimed difference at a point of its own, at least
    0.9 detected and at most 0.1 alerts for the chain without the network. A verdict is
    `confirmed`, `refined`, `not confirmed` or `not measured`. **The quick check and the probe
    moved none of these:** they gave no figure of the trained filter or of the chain without the
    network that the validation rows had not given.
12. **Three expectations were added from the probe, before the freeze.** `e9-detector-window`: at
    least 0.95 of the decided held-out intervals read `outside_the_evaluated_band`, with no
    observation. `e10-map-separability`: with no detector, on the estimates as they are, the area
    under the curve before the network is at least 0.95 and the interval of its difference behind
    the network lies below zero, and under the drift both areas are at most 0.7 with an interval
    that holds zero; **it is not confirmed where the network raises the area under either
    condition**, and on validation entries the difference under the drift was +0.034 with an
    interval from -0.018 to +0.087, so this is the one verdict that the validation entries do not
    settle. `e11-classical-under-drift`: the chain without the network, as shipped under the
    drift, alerts on at least half of the held-out intervals without a target. The bounds were
    set from validation entries alone.
13. **The map is read again on the held-out traces, behind the freeze,** by a fourth step of
    `neuralmti-100`, so that the cause of a count of zero is stated on the group that the count
    is of. It is eight launches of the probe as it was declared, it searches and thresholds
    nothing, and it is no arm and no row of F15. The intervals are formed by the reduction, with
    the resampling of the protocol over entries, and the freeze forms those of the validation
    probe from the lines that the probe left, so that both stand in one table of the notes.
14. **No detection file of this study's own is run.** A detector with a guard and a training
    extent that were fitted to the room would be a changed product, and the probe showed what it
    would meet: in 85 of 128 validation intervals with a target the strongest cell behind the
    network lies within 8.5 m of path length, the guard of the shipped detector and one training
    cell from the edge that does not wrap. It is the first starting point of the question that
    is handed on, and it is offered as a diagnostic outside the addendum, not as a row.

## What a development host showed: the detector of the pin with the stage on

Read at the pin, v1.1.0 `c8c4f2c`, and then run there on a CPU, with a stand-in network of the
SDK's own class at the weights of its initialization and synthetic traces by the writer of I-19.
**It is no result of the released checkpoint and none of the room.** The probe stated the same
cells on the Spark on 2026-12-18, with the released checkpoint on validation traces of the room:
see the next section.

- With the stage on, `neural_mti_cfar` hands the detector a crop of the map on the span of the
  checkpoint, 107 range bins from path length zero to about 129 m, and sets the range axis of the
  detector to not wrap. `ca_cfar` leaves a cell within the guard and the training window of an
  edge that does not wrap unevaluated, with no detection and a noise estimate of zero.
- The detection file that the pin ships for the suppressor,
  `examples/simulation/parking-lot/neural-mti.json`, sets a training extent of 48.9 m of path
  length. With its guard that is 46 range bins on either side, so **the detector evaluates path
  lengths of about 57 to 72 m and no other, 12 percent of the cells of the map.** No value of
  `cfar.pfa` changes which cells are evaluated.
- The unit vector of `tests/unit/test_ws_addendum_sdk.py` holds it: with the stage on a mover at
  65 m is reported in every interval and a mover at 30 m in none, about 40 dB over the median of
  the map behind the stand-in network, in a cell that the detector does not evaluate; without the
  stage both are reported; and the probe and the SDK's own command decide alike on every
  interval, so the observer changes nothing.
- The search region of the study ends at a delay of 200 ns, a path of 60 m, and a path by way of
  a walker of the 8 by 13 m room is shorter than 57 m. The target of the preflight of I-19 and of
  its first diagnostic lay at a path of 30 m; the page of I-19 does not record the paths of the
  two other targets of its second diagnostic.

The probe gives every decided interval one reading, in this order: a map of no numbers, a blank
map, an observation above the threshold, a strongest cell that the detector does not evaluate, a
level under the threshold. A second run sets the timing alignment that the checkpoint was
trained with. What it does not vary is listed in the study, the window of the detector first: a
detection file of this study's own would be a changed product.

## What the probe showed on the Spark (2026-12-18, validation entries)

`results/runs/i20-probe-4d060fb8de90045b/probe.json`, SHA-256 `18c15b197592de33`, at commit
`9f0e981`: the released checkpoint v0.1.0 on the GB10, on the four validation traces of the kept
job of I-19, 64 entries and 128 decided intervals of a class under each condition. **A
diagnostic on validation entries: no arm, no row and no result.**

| | `as_shipped` | `ta_window_median` |
| --- | --- | --- |
| Readings of 512 decided intervals | 512 `outside_the_evaluated_band` | 512 `outside_the_evaluated_band` |
| Observations on the whole map | 0 | 0 |
| Path lengths that the detector evaluates | 57.3 to 72.0 m of 0 to 129.3 m, 12.1 percent of the cells | the same |
| Strongest cell outside zero Doppler | 0.0 to 18.3 m, median 4.9 m; evaluated in 0 of 512 | the same |
| Maps of no numbers, blank maps | 0, 0 | 0, 0 |

With no detector, the peak of the search region over the floor of the map, as the area under the
curve between the intervals with a target and those without one, run `as_shipped`, with the
resampling of the protocol over the 64 entries:

| Condition | Before the network | Behind the network | Behind minus before |
| --- | --- | --- | --- |
| `as_estimated` | 0.997 [0.991, 1.000] | 0.893 [0.847, 0.939] | -0.103 [-0.148, -0.060] |
| `rx_drift` | 0.564 [0.532, 0.601] | 0.598 [0.552, 0.649] | +0.034 [-0.018, +0.087] |

The median peak over the floor, with a target and without one: 21.4 and 5.4 dB before the
network and 9.9 and 2.4 dB behind it on the estimates as they are; 28.0 and 26.0 dB before and
16.0 and 13.7 dB behind under the drift. With the timing alignment of the training chain no
area moves by more than 0.011.

What it says, and what it does not:

1. **The count of zero of the arm with the checkpoint is a count of the detector,** under the
   detection file that the pin ships: it evaluates no cell within 57 m of path length, and the
   strongest return of the room lies within 19 m in every decided interval. No value of
   `cfar.pfa` changes that, which is why the search of I-19 ended at its upper bound.
2. **The timing alignment is not the cause.** The one difference of the training path and the
   detection path that the application offers as a setting moved no reading. The antenna
   combination, the phase gate, the crop and the impairments of the training export were not
   varied, and the release says that its results describe the training path.
3. **By this statistic the network gives the room no separability that the chain without it
   lacks.** On the estimates as they are the map before the network already separates the two
   classes, and the network lowers the cell of a walker by about 16 dB and the separation with
   it. Under the drift of the file of the pin neither map separates them: the residue of the
   drift lies at short path lengths in both classes, a median of 3.7 m for the strongest cell,
   and behind the network the peak of the search region is about 12 dB lower in both, with a
   target and without one.
4. **The classical chain is competitive on the estimates as they are and under no drift.** At
   its frozen point it detected 124 of 128 with 5 alerts in 128 (I-19), and under the drift it
   has no operating point: 111 of 128 intervals without a target alert as shipped.
5. It is a diagnostic on validation entries; the area under the curve is that of one statistic of
   the map that this step chose, and it is no detection. It says nothing of the propagation of
   the room, of another scene, or of what the network would report under a detection file that
   was fitted to the room. The unit reads the map again on the held-out traces, and the
   expectations e9 and e10 are held to those.

## What a development host could not show

The host that built the step holds no GPU, no kept job, no dataset of version 1 and no set. The
freeze, the run, the reduction, the notes and the indexes were taken through their act on a copy
(rule 51), by the tools themselves, on the tree of `tests/unit/ws_addendum_double.py`, which
names what it stands in for. The Spark is the first to read (rule 46):

- `filter_run.json` and the scores of the captures of I-18 as that job wrote them: the fields of
  the timed pair, the rows and the points were read in the source of `scripts/trained_filter.py`.
- The validation scores of the three filters in the dataset of version 1, for their points.
- Whether the names of the windows of the job of I-18 join those of the unit. Both form them by
  the window stream of the frozen chain, and no host has laid them side by side. Where they do
  not join, no row is formed at a point of its own and `parity.json` says so with both counts.
- The sealed stage tool on held-out captures under the four entries, the lines of its replays
  for the radio side, and the channel plans of `pusch-100` for the noise level of a line.
- The stages of the job of I-19 on the group `held_out`, behind the frozen record, with the
  real SDK. The doubles of I-19 ran them here, and the launches of the stage `map` were answered
  by notes of the shape that the probe writes.

## Acceptance

`make check-i20` before the freeze, and `make accept-i20` behind the reduction and the indexes.
Stated and no condition: every number of a row. The gate holds:

- the seal of version 1, formed again, and every file that version 1 holds by hash, each a line;
- the record of the addendum with its seal, and the study, the lists and the cells by the hashes
  that it holds;
- `campaign.jsonl` of the addendum with both units executed once or blocked with their reason,
  the summary of each with its denominators, the map behind the network read on the held-out
  traces in every declared run, and the pass of every entry of the trained filter of record;
- `metrics.json` and `findings.json` of the tree as a reduction of the host forms them again,
  byte for byte, with every frozen comparison stated and every expectation with a verdict;
- the notes by the hashes that the tree holds, and the two indexes against the files on the host.

## The archives

`index` writes the two indexes `ws-dataset/v1`, `records.index.jsonl` and `set.index.jsonl`, with
the list of the files and the list of the hashes of every archive, below
`results/infocom_ws/a1/dataset`, and `pack.sh` beside them. No archive holds an engine or the
checkpoint of the suppressor, which are named by hash, and none passes the size of one archive:
the set is packed by group and by trajectory, with its group `reserve`.

```bash
bash results/infocom_ws/a1/dataset/pack.sh /path/to/a/packing/directory
python scripts/ws_addendum_reduce.py check       # both indexes against the files on the host
```

It changes no file of the tree. **No command of the tree uploads anything:** what is published,
under which name and licence and when, is the owner's to decide.
