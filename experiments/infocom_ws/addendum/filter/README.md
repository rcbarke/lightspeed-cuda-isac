# The trained channel filter of the Framework (implementation index I-18)

A step of the review addendum to protocol W version 1. Its card is
[I-18 of the plan](../../../../docs/dev/DEVELOPMENT_PEER_REVIEW.md#i-18), and the handoff of the
plan holds, paragraph by paragraph, what each run of 2026-12-17 changed. This page is written at
the acceptance of the step: what it holds, the order in which it is run on two hosts, the
accepted run with its tables, the corrections behind the delivered patch, what was read at the
pin on the way, and what I-20 takes.

**Accepted on the Spark on 2026-12-18 (UTC), as a build acceptance with the label `functional`.
With it stage R1 of the addendum ends:** [the accepted run](#the-accepted-run). Until I-20 writes
the page of the addendum under `docs/interfaces/`, this page holds the tables of the step.

Family F9, selector `framework_pusch`, label `addendum` on every record, cell and row. The filter
is `ai_tukey_filter` of the pinned NVIDIA Aerial Framework, v0.1.0 at `ec862e6`, the fourth of
its channel filters and the one that needs a trained model. The release names a model and ships
none, so the model is fitted here, by the trainer of the pin as it is. Nothing is graded.

## What the step holds

| File | What it is |
| --- | --- |
| `filter.json` | the declared study `ws-addendum-filter/v1`, an input of the plan hash of the job: the recipes, the four fits, the channels, the rule of convergence, the rule of the platform of JAX, the gain, the proof and its tolerances |
| `cells.jsonl` | 40 planned cells `ws-addendum-cell/v1` of the four trained configurations, each under the sealed checker of a cell |
| `approval.json` | the approval `filter-approval/v1` of the cost of the job, with the host of the fits, the route of the DM-RS of the trainer and the platform of JAX |
| `../lists.json` | the unit `framework-tukey-100` of the addendum, 13 steps, written here and launched by I-20 |
| `../../gates/i18.json` | the gate file of the step |
| `adapters/aerial_framework/filter_entries.py` | an entry of the adapter: one model by the hash of its two files, with a gain; `tap.py` and `replay.py` take the name of an entry where they took one of three filters |
| `adapters/aerial_framework/filter_fit.py` | the commands that run in the container of the pin: `describe`, `dmrs`, `generate`, `fit`, `features`, `channels` and `predict` |
| `src/ocudu_cuda_isac/evaluation/trained_filter.py` | the record `trained-filter/v1` and the checkers of the study, of a record, of an entry, of a row, of a point, of the timed pair and of the approval |
| `src/ocudu_cuda_isac/episodes/filter_channels.py` | the channels of the room as the trainer reads them, each at the level of its own entry, and the noise power that an entry holds on its grid |
| `scripts/trained_filter.py` | the tool of both hosts: `plan`, `status`, `dmrs`, `approve`, `fits`, `take` and `run` |
| `scripts/ws_addendum.py` | the plan and the status of the lists of the addendum; it launches nothing |
| `configs/integration/trained_filter.json`, `trained_filter_check.json` | the configurations of the gate and of the quick check |
| `tests/integration/trained_filter.py` | the driver, in two halves: `fits` on the host of the fits and `rows` on the Spark |
| `tests/unit/test_trained_filter.py`, `test_trained_filter_entries.py`, `test_trained_filter_driver.py`, `test_ws_addendum.py` | the unit modules of the step, 110 cases; the gate runs them with three modules of I-10 and the check of the plan documents, 183 cases |

No file that version 1 holds by hash was edited, and the seal `bbea9c4d8c3cad00` forms again from
the tree. The study of I-10, `experiments/infocom_ws/framework/framework.json`, is read and not
edited.

## The order

Two hosts and one hand-over in each direction. The station fits and lowers nothing; the Spark
lowers, proves and replays. A study that is edited changes the plan hash, and a fit of another
plan is refused, so every definition of the proof is settled before the fits are approved.

| On | Command | What it does |
| --- | --- | --- |
| Spark | `python scripts/trained_filter.py dmrs` | forms the two tensors of the one DM-RS call of the trainer by the plugin of the pin, for a host whose GPU the TensorRT of the pin builds no engine for |
| Spark | the first `rsync` that `plan` prints | carries them to the station |
| station | `make check-i18` | the half `fits` of the quick check: the platform of JAX by the rule of the study, the route of the DM-RS, the fit of the probe, the cost of the fits |
| Spark | the second `rsync` that `plan` prints, then `make check-i18` | the half `rows`: the probe of both hosts, the level of the grids against that of a fit, the model of the probe as an entry, lowered and replayed, the unit, and the cost of both hosts |
| Spark | `python scripts/trained_filter.py approve --by <name> --cost <check run>/trained_filter/cost.json`, commit, push | the approval. It is refused where the level case did not hold |
| station | `git pull`, `python scripts/trained_filter.py fits` | the channels of both recipes and the four fits, one behind the other, then the window of every model on fixed inputs and the list of the files |
| Spark | `python scripts/trained_filter.py take --source <station>/results/runs/i18-fits-<plan>` | 21 files, held to the list by hash; the channels and the checkpoints stay on the station |
| Spark | `python scripts/trained_filter.py run` | the entries, the engines and the proof of each, the validation rows, the points, the timed pair, `filter_run.json` |
| Spark | `make accept-i18` | the gate. It launches nothing and reads what the two halves left |

Each long command keeps every stage that ended and is started again as it was. What an attempt
that did not end left is removed or set aside by the tool, with a line that says so.

## The accepted run

`make accept-i18` passed on `spark-ecf8` on 2026-12-18 at 12:26 UTC, at commit `d2886d6`, run
`i18-spark-ecf8-20261218T122608Z`, as a build acceptance with the label `functional`, in 6 s:
28 PASS, 55 NOTE and no FAIL, 183 unit cases of eight modules with none skipped, 7 of 7 cases and
16 of 16 checks of the driver, hardware gate closed. The gate launched nothing, read what the
fits and the job left, and ran neither suite. Nothing is graded, and no count below is a result:
the captures are validation captures, and the held-out entries are read once, by I-20, behind
the freeze of the addendum.

I-19 was accepted earlier on the same day, so both steps of stage R1 are accepted, and the twin
suite is owed once on the tree of this acceptance: `make test`.

| Act | Run or commit | Result |
| --- | --- | --- |
| The delivered patch | commit `51556f7`, 2026-12-17 | 22 files |
| The first quick check on the station | `i18-check-ai-ran-foundry-20261217T171527Z`, plan `88f6c8b97998c764` | failed at the fit of the probe, status 133: [the platform of JAX](#1-the-platform-of-jax-on-the-station) |
| A diagnostic outside the tree | `i18-diag-ai-ran-foundry-20261217T180117Z` | the cause, read from the log and from seven operations under seven settings |
| The first correction | commit `75f96aa` | the platform of JAX is a rule of the study and a field of every record |
| The second quick check on the station | plan `8406a9daae6440c8` | passed, 4 of 4 cases: JAX on `cpu`, the DM-RS by the route `handed_over`, a cost of 4.2 h |
| The first quick check on the Spark | `i18-check-spark-ecf8-20261217T190215Z` | 6 of 7 cases, 18 of 19 checks: [two noise levels and a gain](#2-two-noise-levels-and-a-gain-in-the-sixth-point-of-the-proof), and the decode of the probe |
| The second correction, with the approval | commit `5670bb3` | the study declares the noise power that the trainer is given; the level case is graded |
| The second quick check on the Spark | `i18-check-spark-ecf8-20261217T195307Z`, plan `1a032800c89eca0f` | passed, 7 of 7 cases, 20 of 20 checks; the inputs of the two sides at most 0.45 dB apart in their noise |
| The approval | by Ryan Barker, 2026-12-17T20:01:36Z | the fits on the station by JAX on `cpu`, one at a time, the DM-RS by the route `handed_over` |
| The fits, first start | `results/runs/i18-fits-1a032800c89eca0f` at `5670bb3`, 20:06 UTC | stopped at the channels of the room: [the level of an entry](#3-the-level-of-an-entry) |
| The third correction | commit `a49077f` | every channel at the level of its own entry; unfinished bodies removed by the tool; the last stage rehearsed first |
| The fits, second start | about 20:35 UTC | stopped by that rehearsal, five minutes in: [the platform of a prediction](#4-the-platform-of-a-prediction) |
| The fourth correction | commit `23a84cf` | `predict` sets the platform of JAX before it imports JAX |
| The fits, third start | from about 20:45 UTC, into 2026-12-18 | ran through: four fits in 4.2 h, each converged by the declared rule; 21 files in the list `9544575bcb5b9810` |
| The job on the Spark | `results/runs/i18-filter-1a032800c89eca0f`, at commit `020b913`, from 02:31 UTC | 4 of 4 entries passed their proof; 12 rows on six validation captures; the timed pair executed; `filter_run.json` `6126cabe14fe3e3e` |
| The hosted checks | commit `d2886d6` | the three unit modules of the step load and run on a host without NumPy; 97 cases of them, with 20 skipped there and none on the Spark |
| The gate | `i18-spark-ecf8-20261218T122608Z`, at commit `d2886d6` | BUILD ACCEPTED |

The job of the fits began on one commit and continued on two later ones, and its record names
each. The job on the Spark ran at `020b913`, behind the commits of I-19, and the gate at
`d2886d6`: the plan binds the study and the inputs, and no code, and the gate says so in a NOTE
line (rule 27 of the testing page). The job on the Spark was interrupted once by the hand of the
owner, during the lowering of the second entry, and started again: the proof of the first entry
was read from its record and nothing was lost.

### The fits

On `ai-ran-foundry`, by the trainer of the pin as it is, in the container of the pin, by JAX
0.5.3 on the platform `cpu`, the DM-RS of the trainer by the route `handed_over`.

| Fit | Entry | Recipe and channels | Epochs and steps | Model of epoch | Validation loss | Time | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `package-a` | `ai_tukey_filter` | the package: 65,536 channels of the generator of the pin, 55,706 of them for training, seed 42 | 10 and 8,710 | 9 | 0.33383 | 0.97 h | 3.2885 |
| `package-b` | `ai_tukey_filter_b` | the same, seed 43 | 10 and 8,710 | 7 | 0.33326 | 0.98 h | 3.2885 |
| `site-a` | `ai_tukey_filter_site` | the room: 8,640 stored channels of the training entries of `ws_pusch_100`, 3,456 of its validation entries, seed 42 | 65 and 8,775 | 52 | 0.30654 | 1.13 h | 1 |
| `site-b` | `ai_tukey_filter_site_b` | the same, seed 43 | 65 and 8,775 | 42 | 0.35043 | 1.12 h | 1 |

- **Converged, each by the declared rule:** the epoch of the model is not among the last tenth
  of its epochs. For `package-a` that is by one epoch, 9 of 10.
- **A fit differs from the file of the package** in its two paths, in its seed where that is not
  the seed of the file, and a fit of the room in its epochs, its warm-up and the upper end of its
  noise range as well, 35 dB where the package has 25. Every record names the keys.
- **The gain of 3.2885,** 10.3 dB, is the amplitude ratio that puts the mean power of the
  training channels of the room, as the tap presents them, at that of the generated channels of
  the fit. It lies ahead of the engine and is removed from the three estimates behind it. A fit
  on the channels of the room has a gain of one.
- **The loss is no figure of the noise levels of the study.** It is the mean, in linear units,
  of the normalized error of the filtered estimate over channels whose noise level the trainer
  draws uniformly in dB from -25 to 25, and the channels at the low end set it: there the noise
  behind the matched filter lies 20 dB above the channel, and no window brings the error under
  about one. A search for the best window of each channel on a profile like CDL-C at 100 ns, a
  reading of a sandbox and no measurement, puts the floor of that mean between 0.2 and 0.4.
- **A fit there is a fit here.** The fit of the probe on the CPU of the station and on the GPU
  of the Spark, on the same channels by hash and under one seed, differs by at most 5.7e-4 in
  the loss of an epoch, inside the declared 0.002 and 5 percent.
- **The cost held.** The quick check had written 1.0 h and 1.2 h for a fit of each recipe and
  4.2 h for the four, which is what the four took, and 0.10 h at a peak of 337 GiB for the
  66,048 channels of the generator.

### The proof

On `spark-ecf8`, on the uplink slot indices 7, 8, 9, 17, 18 and 19. All four entries passed all
seven points, and an entry that fails one has no row.

| Point | `ai_tukey_filter` | `ai_tukey_filter_b` | `ai_tukey_filter_site` | `ai_tukey_filter_site_b` |
| --- | --- | --- | --- | --- |
| 1. It lowers by the route of the pin | 6 of 6, one engine each | 6 of 6 | 6 of 6 | 6 of 6 |
| 2. The engine against the function without lowering, largest difference of the filtered estimate | 0.0059 where the reference reaches 3.41 | 0.0059 at 3.46 | 0.0020 at 1.07 | 0.0020 at 1.07 |
| 3. The transport block of the unity vector, through the engine of each slot index | 6 of 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| 4. The matched filter against O2 of DeepSig-OCUDU, elements beyond the tolerance of I-10 | 0 of 628,992 | 0 of 628,992 | 0 of 628,992 | 0 of 628,992 |
| 5. Decoded on the reference pair and on the smoke set | 48 of 48, 60 of 60 | 48 of 48, 60 of 60 | 48 of 48, 60 of 60 | 48 of 48, 60 of 60 |
| 6. The inputs of the model at inference against those of its fit, at the entry of 10 dB: largest difference of the total energy, of the noise and of the profile | 0.14 dB, 0.46 dB, 0.009 | 0.14 dB, 0.46 dB, 0.009 | 0.14 dB, 0.45 dB, 0.009 | 0.14 dB, 0.45 dB, 0.009 |
| 7. The window on fixed inputs, here on `cuda` and there on `cpu`, largest difference of its length and of its taper | 0.016, 0.0002 | 0.011, 0.0001 | 0.032, 0.0001 | 0.015, 0.0001 |

- **The declared tolerances:** 0.004 absolute with 3 percent of the largest reference for an
  estimate; 1.0 dB, 1.5 dB and 0.05 for the three inputs; 0.5 and 0.005 for the window.
- **Under its gain an entry of the package sees the room at the level of its fit:** the total
  energy at the 10 dB entry is 73.0 dB on both sides, the 62.6 dB of the room raised by the
  gain, where the generated channels of a fit read 73.2 dB.
- **The soft bits are stated and held to nothing in the second point,** as in I-10: their
  largest difference is 124 to 1,136 where the reference reaches about 8,000 to 8,700, at an
  SINR of 35.8 dB behind the equalizer. The decode of the third point judges them.
- **30 engines** of the entries by hash on the GB10: six of the kind `tap` for each entry at
  builder level 0, and six of the kind `module` at level 5 for the timed pair. The first engine
  of an entry lowered in 85.6 s and each further one in about 22 s.

### The rows of the detector

The frozen CNN of the kept job of I-06, which was fitted on the pilot least squares of
DeepSig-OCUDU, on the filtered estimate of the Framework under each entry: its three seeds, on
1,152 windows of a class of six validation captures, 6,912 grids. Each row at two points: the
threshold that version 1 froze on the other receiver, and a point of its own, frozen on the
validation negatives of the same filter.

| Entry | Seed of the CNN | Detected at the threshold of version 1 | Alerts there | Detected at its own point | Alerts there | Area under the curve |
| --- | --- | --- | --- | --- | --- | --- |
| `ai_tukey_filter` | 20261213 | 1,150 | 520 | 1,140 | 11 | 0.9978 |
| `ai_tukey_filter` | 20261214 | 1,152 | 452 | 1,112 | 11 | 0.9967 |
| `ai_tukey_filter` | 20261215 | 1,152 | 381 | 1,140 | 11 | 0.9993 |
| `ai_tukey_filter_b` | 20261213 | 1,150 | 200 | 1,149 | 11 | 0.9993 |
| `ai_tukey_filter_b` | 20261214 | 1,152 | 41 | 1,152 | 11 | 1.0000 |
| `ai_tukey_filter_b` | 20261215 | 1,152 | 35 | 1,152 | 11 | 1.0000 |
| `ai_tukey_filter_site` | 20261213 | 1,150 | 407 | 1,141 | 11 | 0.9984 |
| `ai_tukey_filter_site` | 20261214 | 1,152 | 381 | 1,094 | 11 | 0.9974 |
| `ai_tukey_filter_site` | 20261215 | 1,152 | 363 | 1,149 | 11 | 0.9999 |
| `ai_tukey_filter_site_b` | 20261213 | 1,150 | 190 | 1,149 | 11 | 0.9993 |
| `ai_tukey_filter_site_b` | 20261214 | 1,152 | 58 | 1,152 | 11 | 1.0000 |
| `ai_tukey_filter_site_b` | 20261215 | 1,152 | 45 | 1,152 | 11 | 1.0000 |

Every count is of 1,152. The cells are `f9-100-framework-o3-ai_tukey`, `-ai_tukey_b`,
`-ai_tukey_site` and `-ai_tukey_site_b`.

### The radio, by noise level

Every grid of the six captures through the engine of each entry. A transport block is counted by
its payload against the block that was sent. The three filters of version 1 stand beside the
entries as the dataset of version 1 holds them, on the same captures, and nothing of them was
replayed.

| Filter | Blocks returned | SINR behind the equalizer, all | at 10 dB | at 20 dB | at 30 dB |
| --- | --- | --- | --- | --- | --- |
| `ai_tukey_filter` | 6,912 of 6,912 | 25.80 dB | 15.98 | 25.48 | 35.93 |
| `ai_tukey_filter_b` | 6,912 of 6,912 | 25.95 dB | 15.99 | 25.97 | 35.87 |
| `ai_tukey_filter_site` | 6,912 of 6,912 | 25.95 dB | 15.88 | 26.04 | 35.94 |
| `ai_tukey_filter_site_b` | 6,912 of 6,912 | 25.99 dB | 15.99 | 26.02 | 35.97 |
| `free_energy_filter`, version 1 | 6,912 of 6,912 | 25.96 dB | 16.05 | 25.99 | 35.84 |
| `weighted_threshold_filter`, version 1 | 6,912 of 6,912 | 25.62 dB | 15.89 | 25.78 | 35.20 |
| `identity_filter`, version 1 | 6,912 of 6,912 | 29.28 dB | 19.53 | 29.39 | 38.93 |

The six captures took 3 h 23 min of replay and 5 min of scores, where the quick check had
written 3.3 h.

### The timed pair

The default filter of the pin and the entry `ai_tukey_filter_site` in one session, each with
engines of the kind `module` at builder level 5, in both execution modes of the pipeline of the
pin: 20 calls each, a sample of every call, with no failed CRC of the pipeline.

| Filter | Mode | Service time, median | 99th percentile |
| --- | --- | --- | --- |
| `free_energy_filter` | `stream` | 402.0 us | 560.6 us |
| `free_energy_filter` | `graph` | 369.7 us | 414.2 us |
| `ai_tukey_filter_site` | `stream` | 514.9 us | 536.4 us |
| `ai_tukey_filter_site` | `graph` | 462.5 us | 478.8 us |

It is the figure of a build acceptance, under the label `call_timed` beside `tv_direct`: no cell
of a timed list, no slot timing of the Framework, and read against no deadline.

### What the rows say, and what they do not

- **The trained filter is a working filter of the receiver.** Under each of the four models the
  pipeline returns every transport block of the validation captures, and the SINR behind the
  equalizer lies within 0.6 dB of the default filter of the pin at every noise level, where the
  third filter of version 1, which does not filter, reads about 3 dB above all of them.
- **The detector separates the classes on it.** At a point of its own, with 11 alerts of 1,152,
  the frozen CNN detects 1,094 to 1,152 of 1,152 windows, and its area under the curve is 0.997
  to 1.000.
- **A threshold of the other receiver does not carry over,** which is what version 1 found for
  the three filters: at the thresholds of version 1 the alerts are 35 to 520 of 1,152.
- **The seed of a fit moves those alerts more than its recipe does.** The two fits under seed 43
  leave 35 to 200 alerts and the two under seed 42 leave 363 to 520, in the recipe of the
  package as in that of the room. It is stated and not explained, and it is why a comparison of
  filters is that of one fit, where one was made.
- **The pipeline with the filter is slower in the median,** by 113 us in the mode `stream` and
  by 93 us in the mode `graph`, on 20 calls, and its 99th percentile in `stream` is the lower of
  the two. No latency follows from it.
- **Not said by these rows:** anything of held-out entries; that a learned filter is better or
  worse than a classical one; that the fit of the room carries to another room; the error of an
  estimate against the stored channel by noise level, which lies in the imports of the job and
  is formed by the reduction of I-20; and the code blocks in error, which
  [the receiver of the pin does not report](#the-two-flags-of-the-outer-receiver-of-the-pin).

## Four corrections of the delivered patch, before a fit was made

Each stopped a run in its first minutes, each was read from what the run kept before its cause
was named, and none cost a fit. The handoff of the plan holds each in full.

### 1. The platform of JAX on the station

The first fit of the probe ended with status 133. The cause was in JAX and not in TensorRT: JAX
0.5.3 of the pin, with `nvidia-cuda-nvcc-cu12` 12.9.86, does not know compute capability 10.3
and names the target `sm_101`; XLA compiles a matrix product through Triton into `tcgen05`
instructions, which `ptxas` refuses under that target, and XLA ends the process. Elementwise
operations, an FFT and a step of Adam pass on that GPU; an eager and a compiled matrix product,
a dense layer and attention end the process there, under six of the seven settings of the
diagnostic, and under the seventh the products differ from NumPy. Every operation passes on the
CPU of the station. So the platform of JAX is a rule of the study, `hosts.platform`: the first
of `cuda` and `cpu` on which seven operations of the trainer pass, each in a process of its own
and within 0.02 of NumPy. The quick check asks, the approval names the platform, the job of the
fits asks again and refuses another answer, and every fit, prediction, entry and row records it.

### 2. Two noise levels and a gain in the sixth point of the proof

The level case of the Spark stated that the declared tolerance would not hold: at 10 dB the
noise that the trainer formed lay up to 2.21 dB from that of the wrapper, against 1.5 dB. A set
names a noise level against the target-absent case of the first opportunity of its entry, and
the trainer of the pin against the realization that it reads, with its DM-RS applied. For the
entry at 10 dB the second power is about 0.662 of the first, which is -1.79 dB, and -1.81 dB was
read. The study declares the conversion, `proof.inputs_noise`: the trainer is asked for the
level of its own definition at which it adds the noise power that the entry holds on a resource
element of its grid. No tolerance was changed, and the next run read at most 0.45 dB. The same
reading found that the trainer's side was formed without the gain of an entry, which would have
failed the point for both entries of the package by the gain itself, 10.3 dB. Both sides are
formed under it. The level case is graded since, and a cost is approved only where it held.

The check `decode` of the same quick check had asked the engine and the function without
lowering for the same bytes, and neither returned the block: the model of the tutorial is fitted
without a delay compensation, and the window of the pin holds no delay below zero and rises from
zero at its first tap, where a unity channel has its energy. The check grades the outcome since.

### 3. The level of an entry

The writer of the channels of the room held a fit to one grid gain and refused the entry
`ep-55b12dba275d`, at 1039.19 where the first entries of the set have 1264.02. The gain of a
grid is that of its entry, one over the root of the power of its own target-absent case, and the
set holds more than one. Every channel is written at the level of its own entry, which is what
the tap presents of that entry's grid. The quick check had written the first entry of each group
alone; it forms the level of every training and validation entry from the manifests since.

### 4. The platform of a prediction

`predict`, the last stage of the fits, imported JAX before it set the platform, alone among the
commands of its file, so it computed on the GPU whatever it was given, and on the station it
ended there. It would have stopped the job behind the four fits. The third correction had added
a rehearsal of that stage on the model of the probe before the first fit, and the rehearsal met
it five minutes into the second start. The command sets the platform first and holds the devices
that JAX names against it, and a unit case reads the order of every command of the file.

### The hosted checks

The three unit modules of the step imported NumPy when they were loaded, and the hosted workflow
installs it on one of its three interpreters. Commit `d2886d6` guards the import and skips 20 of
their cases on a host without it. Nothing skips on the Spark.

## Read at the pin and on the two hosts

Facts of Aerial Framework v0.1.0, `ec862e6`, and of its container on two GPUs, each read in a
file or shown by a run of 2026-12-17 and 2026-12-18. The owner decided on 2026-12-17 to leave
the fourth as it is and to report none of them for now.

1. **The trainer builds a TensorRT engine.** It calls `dmrs_3276(slot_number=0, n_dmrs_id=0)`
   once before its first epoch, and a plugin wrapper of the pin computes outside a lowered
   engine by building an engine of one layer (`ran/trt_plugins/dmrs/dmrs_trt_plugin.py`). On
   the GB300 that call fails as every engine of the pin does, `Target GPU SM 103 is not
   supported by this TensorRT release`. The two tensors of the call were formed on the Spark and
   handed over by hash.
2. **JAX 0.5.3 of the pin computes no matrix product on the GB300,** as the first correction
   above says, with `tcgen05.alloc` refused under `.target sm_101`. With
   `--xla_gpu_autotune_level=0` the process lives and its products differ from NumPy, so no flag
   of XLA is used. TensorFlow of the same environment finds no GPU there.
3. **The tutorial model returns no block of a zero-delay channel.** Its configuration has
   `delay_compensation_samples` 0.0, and `tukey_window_impl` rises from zero at its first tap.
   On the unity vector at 30 dB the SINR behind the equalizer is -16.3 dB under it. The file of
   the package compensates 50 samples, under which all four fits return that block.
4. <a id="the-two-flags-of-the-outer-receiver-of-the-pin"></a>**The two flags of the NumPy outer
   receiver cannot fail.** `crc_decode` of `ran/phy/numpy/pusch/crc_decoder.py` reads a bit as
   one where a value is negative; `ldpc_decode` hands it hard bits of zero and one; and the CRC
   of a block of zeros is zero. On random hard bits the functions of the pin flag no error, run
   in a sandbox on 2026-12-17, and on the Spark a block that was not the block came back with
   its CRC flagged as passed and no code block in error, through the engine and without it. A
   replay counts a decode by the payload, in version 1 as here, so no row changes. The fields
   `crc_ok` and `code_block_errors` of a replay line stay as the pin returned them, in the
   published lines of version 1 as well, and are summed by nothing in this step. The timed
   runner takes its flag from a check of its own, which was not examined.
5. **A set and the trainer name a noise level against two powers,** as the second correction
   says. It is no fault of either.
6. **The release names a model, `ai_tukey_filter_20251201`, and ships none.** A model that
   arrives before the freeze of I-20 is a further entry, `ai_tukey_filter_release`.

## Not known

- **Why the seed of a fit moves the alerts at a carried threshold,** in both recipes.
- **The error of an estimate against the stored channel under each entry, by noise level.** It
  lies in the imports of the job and no line of the gate states it.
- **Anything of the held-out entries.** None was read, for a fit, for a point or for a row.
- **Whether the flag of the timed pipeline of the pin is a check that can fail.**
- **Whether the fits of the package on a GPU of the station would differ.** No GPU of the
  station computed one. The probe on two hosts is the evidence that a device does not move a
  fit.
- **The hour at which either job ended.** The records of the two jobs hold the times of their
  stages, and this page was written from the lines of the gate.

## What I-20 takes from this step

- **The four entries,** each by the hash of its model and its record `trained-filter/v1`, with
  their 30 engines on the Spark. Nothing is fitted or lowered again.
- **The unit `framework-tukey-100`** of `../lists.json`, 13 steps: the replay of the held-out
  captures of `pusch-100` under the four entries, and the decisions of the CNN of I-06 and of
  the heads and the statistics of I-06.5 on each. A launch is refused until
  `experiments/infocom_ws/addendum/addendum.json` is frozen, and it is run once.
- **The points of their own,** frozen in `filter_run.json` `6126cabe14fe3e3e` on validation
  negatives. They are frozen in the record of the addendum as they are, and nothing is searched
  again.
- **The 40 planned cells** of `cells.jsonl`, under the sealed checker of a cell.
- **The radio side as this step reports it:** the transport blocks by their payload and the SINR
  behind the equalizer, by noise level, with the error of the estimate against the stored
  channel formed from the imports. No count of code blocks is formed from the flags of the pin.
- **The comparisons of the plan,** each of one fit: a trained configuration against
  `f9-100-deepsig-o3`, against the default filter of the pin, and the fit of the room against
  that of the package, with both seeds stated beside each other.
- **Three things that are the owner's before the freeze,** and for none of which a step waits:
  whether the page of the dataset of version 1 gains a note on the two flags; whether the model
  of NVIDIA arrived; and the twin suite, which is owed once on the tree of this acceptance.
- **One line of the tool to correct, in no record:** `python scripts/trained_filter.py status`
  lists a stage `lower` that has no record of its own, since an entry is lowered inside its
  proof, and says of it that it is not done behind a finished job.
