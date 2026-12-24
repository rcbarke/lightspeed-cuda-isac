# The manuscript beside the collection: every figure of the draft, its record, and what the reduction does with it

A requirement of implementation index I-17 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-17), written on 2026-12-14 with the acceptance of I-16. **It is scope and no result: nothing on this page was computed from a held-out decision, and the step that builds I-17 forms every value.** The draft of the manuscript of 2026-12-14 holds six pages, two figures, five tables, four equations, 22 references and eight open items. It was written from the build acceptances, on validation entries and on single timed launches. The collection of I-16 is complete, and this page sets every number of that draft beside the record that confirms it, corrects it or keeps it as what it is. **The step was accepted on 2026-12-14**, and what it formed is on [its page](WS_REDUCTION.md#the-accepted-run): this page stays the requirement as it was written, and holds no result. **The manuscript was submitted behind it**, with eight sections where this page counts seven, and [the page of the submission](WS_SUBMISSION.md), written on 2026-12-24, gives each part of the submitted pages with the entries of this ledger.

**The owner's word of 2026-12-14.** The manuscript changes as little as it can beyond its rebase on the dataset. Every table, number and equation of the draft is retained. Figure 1 is drawn outside the tree. Figure 2 must say everything that it shows today, and how it is drawn is free. The reduction writes a file of notes, exported from the checkout, that says what changes in the text. I-17 is the last step that writes code before the manuscript is finished.

## Contents

- [The rules of the rebase](#the-rules-of-the-rebase)
- [What changes in every row](#what-changes-in-every-row)
- [The open items of the draft](#the-open-items-of-the-draft)
- [The ledger](#the-ledger)
- [Figure 2: what it must say](#figure-2-what-it-must-say)
- [The notes for the manuscript](#the-notes-for-the-manuscript)
- [What the reduction settles before it draws](#what-the-reduction-settles-before-it-draws)
- [To confirm with the owner](#to-confirm-with-the-owner)
- [Decided by the owner behind this page](#decided-by-the-owner-behind-this-page)

## The rules of the rebase

1. **An entry for every number.** Each row of [the ledger](#the-ledger) is one statement of the draft with an identifier. The step writes them into `experiments/infocom_ws/manuscript/ledger.json`, record `ws-manuscript/v1`, with the value that the draft states and its rounding, **before it forms a count on a held-out entry**: a correction is then seen as one, and no value of the draft is adjusted to a result. An entry of the ledger is an entry of the claim map, and a number without one is not in the paper.
2. **A kind for every entry.** The kind says where the value comes from, and so what the reduction may do with it.

| Kind | The value is | What the reduction does |
|---|---|---|
| `held-out` | A row of sensing quality that a unit of the dataset list formed | States it on the held-out entries, as the comparison that the freeze declared, with its interval and its denominators. Beside it, the same row on the validation entries that the collection formed again, which is the like-for-like check of the figure of the draft |
| `timed` | A row of execution that a timed unit measured | States it over the three repetitions of the collection, each cell against the control of its own session, with the state of the host beside it |
| `acceptance` | The figure of a build acceptance that no unit of the lists measures again | Binds it to its run by hash, reads the figure of the draft against the record of that run, and labels it as a build acceptance. It enters no finding |
| `constant` | A constant of a configuration, of a set or of a frozen artifact | Reads it from the file that the freeze holds by hash |
| `published` | A figure of another publication | Reads it again in the publication, record `ws-published/v1`. It enters no finding |
| `derived` | Arithmetic on other entries: a ratio, a difference, a count of rows | Forms it again from the entries it names |
| `text` | A sentence without a number that a record can still contradict | Says whether the rows it rests on still support it |

3. **A verdict for every entry.** `confirmed`: the record gives the value of the draft within its rounding. `corrected`: it gives another, and the notes state it. `rebased`: the quantity is stated on held-out entries, whose denominators are not those of the draft, with the validation row beside it. `qualified`: the value stands with a condition that the text must name. `kept`: a build acceptance, bound to its run. `withdrawn`: no record supports it, and the text drops it. `closed`: an open item that the collection closes. `open`: an open item that stays the owner's.
4. **The shape of a table stays.** A table of the draft keeps its number, its rows and its columns. A cell takes a new value, a caption takes the denominators of the collection, and a block is added where an open item asks for one, as a part of that table. The budget is unchanged: two figures and five tables.
5. **An equation stays as it is.** The four equations measure nothing. The reduction checks the constants that their text names and changes no symbol.
6. **Nothing is added to the study.** A comparison that the data suggest beside the 141 of the frozen record is exploratory and is labelled so. A value that would need a unit that the lists do not hold is `kept` or `withdrawn`, and never measured by a new run.

## What changes in every row

**Rows of sensing quality.** The draft counts on validation entries and the paper counts on held-out ones. By [the summary of the campaign](WS_COLLECTION.md#the-accepted-run), which holds denominators and no count of decisions:

| Where | Windows of a class in the draft | On held-out entries |
|---|---|---|
| The PUSCH sets at one period: Tables I and III(B), Figure 2(a,b) for one pattern | 1,152 | 576 |
| The windows of 2, 4 and 8 periods and the window of the demonstration: Table III(A) | 576, 288, 144 and 144 | 288, 144, 72 and 72 |
| The four seen patterns together: Table IV | 4,608 | 2,304, and 2,304 more under the four held-out patterns |
| SRS at 8 occasions: Table II | 512 | 256 |
| The released chain at 32 and at 16 occasions | 128 and 256 | 64 and 128 |
| The six further sources: Table II | 144 | 64 |
| PUSCH DM-RS at the long window: Table II | 144 | 72 |

Four things follow, and the caption of every such table says the first two.

1. **A threshold is the one that was frozen on validation.** The draft recalibrates at a target and so states the alerts as a constant, 11 of 1,152 or 5 of 144. On a held-out entry the alerts are measured, and every row states them beside its detections.
2. **A row that rests on a tie is stated by its area under the curve.** That is 24 rows on held-out entries, the CNN on the stage `o0`, twelve at each cell. The draft prints counts there.
3. **An arm of the estimate that the receiver executed does not repeat to the window.** The collection is one replay. Against the kept jobs, 23 validation decisions of its rows differ: 13 on `o3`, 4 on `o3-deployed`, and 2 each under `full_inner`, `full_skip2` and `inner`. A figure of the draft on such an arm is `confirmed` where the validation row of the collection lies within the windows that a replay moves.
4. **Every count has its interval and stands beside the spread of a fit**, by rule 15 of the plan, and is stated by noise level and by clutter state beside its count over the set.

**Rows of execution.** The draft holds single launches. The collection holds three repetitions of every launch, each cell with the control of its own session.

1. **The rows of the station were measured on a quiet host**, in both of its states, with the state of MIG changed by recorded commands between them.
2. **The rows of the Spark were measured on a host that was not quiet**, by the owner's recorded decision: a program of another project held the GPU as a compute client through the whole session. Every row of Table V(A) and of the runtime pair is `qualified` and is stated with that cause. No such row is set beside a row of the station as if the two were one kind. **Changed by the owner on 2026-12-14**: the paper does not discuss this, and such a row is `confirmed` or `corrected` by its value, [as decided behind this page](#decided-by-the-owner-behind-this-page).
3. **A timed row names the workload that its driver replays**, eight validation pairs of the demonstration set on the staged harness and the declared grant set on the gNB of record. It is no statement on entries that a model has not seen.
4. **No row of the station is paired with a row of the Spark.**

## The open items of the draft

| Id | The draft says | What closes it | State |
|---|---|---|---|
| TD1 | Introduction: the text rests on preliminary findings, the introduction and the abstract will be written again, "the frozen held-out evaluation has not run" | The collection ran under the seal `bbea9c4d8c3cad00`. The notes give the measured value of every number that the abstract and the introduction state (A1 to A6), and the sentence on the evaluation is replaced by the name of the protocol, its tag and the dataset | The numbers: `closed` by I-17. The prose: `open`, the owner's |
| TD2 | Footnote 1: the link of the dataset | [The page of the dataset](WS_DATASET.md): the owner packs and uploads, and the claim map binds the address and the version to the hash of the index | `open` until the upload |
| TD3 | Figure 1: finalize the architecture | Nothing of the tree. The reduction checks its caption against the protocol: the four stages, the two receivers, the three sharing policies of the station | `open`, the owner's, outside Git |
| TD4 | Section III: "Add Aerial SDK cell config ablations" | Family F4, `baseline-20` and `baseline-100`: the released chain at the values that were frozen, at both cells. The arm `at_point` at 32 occasions, 16 occasions at the common target and at the target of the entry, the shipped detection file, the two controls of the timing correction, and the three configurations that the SDK's own command refused, each with its message: 4 and 8 occasions and the arm as shipped. Where the item means the second receiver, the collection holds that as well: `framework-100`, the Aerial Framework under each of its three channel filters, which TD7 states | `closed` by I-17 under either reading, [which the owner confirms](#to-confirm-with-the-owner) |
| TD5 | Section V: "four unseen patterns remain unmeasured" | Family F12, `context-20` and `context-100`: the held-out entries under the four held-out patterns `low_high`, `narrow`, `inner_skip1` and `random`, with both arms on three seeds, the second fit of one seed and the reference row. Table IV gains them as a block | `closed` by I-17. The individual ablations of the mask, the time and the state stay unmeasured and stay in the sentence |
| TD6 | Figure 2: "Refining this visualization" | [What it must say](#figure-2-what-it-must-say) | `closed` by I-17 |
| TD7 | Section VI: the scoring across the receivers, "code fixed, replace with result" | Family F9, `framework-100`: the frozen chain of DeepSig-OCUDU on the estimates of the second receiver, on the three held-out captures of `pusch-100` under each of its three channel filters, at the thresholds that were frozen on DeepSig-OCUDU, with the alerts beside the detections and under the label `functional` | `closed` by I-17 |
| TD8 | Section VII: "A few will be added" | The notes list every finding with its claim and its decision, and what the collection moves in the sentence on the limits (C1) | `open`, the owner's |

## The ledger

A row names what the draft states, its kind, and where the reduction reads it: the family, the unit of the collection, and the kind of record as [the page of the collection](WS_COLLECTION.md#what-the-reduction-of-i-17-reads) names it. **The first act of the step is to bind every row to its files by the index**, and a row that finds no record is said as that in the notes before anything is drawn.

### Abstract and introduction

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| A1 | A ladder of four receiver stages; eight reference-signal sources at 20 and 100 MHz | `constant` | The frozen protocol: the stages of F1, the sources of F3, the two cells |
| A2 | A partial allocation raises the false-alert rate of a full-band CNN at 100 MHz "from about 1% to 100%" | `held-out` | F12, the reference row under `full` and `inner`, `context-100`. One entry with G2(a) |
| A3 | Alternating allocations and missing slots keep the ranking and shift the operating point | `text` | F12, the reference row under `full_inner` and `full_skip2`: L3 |
| A4 | On the GB300 the 99th percentile of a submission is 764 us under time slicing and 170 us in an instance | `timed` | F11, `station-mig_off` and `station-mig_on`, the gNB of record at `ota_100mhz`, the setting `first-x4`. One entry with G2(c) |
| A5 | Forty-six sharing settings | `derived` | The executed settings of T5 |
| A6 | "The frozen held-out evaluation has not run"; "preliminary validation" in the abstract | `text` | The record of the campaign: TD1 |
| A7 | Footnote 2, the address of the repository | `constant` | The top-level README, which holds the same address. The checkouts of both hosts still name the address before it, which the host of the repository forwards |

### Section II: the method

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| E1 | Equation 1, the measurement and the observation of a stage | `text` | [The observation record](OBSERVATION.md) and [the replay](REPLAY.md). Retained |
| E2 | Equation 2, the objective: unit weights, a Gaussian target of 8 cells, a map of 50 by 34 | `constant` | The training configuration of the artifacts of I-06 |
| E3 | Equation 3, the causal model: eleven scalars of context, a recurrent state of 64, dropout 0.1 | `constant` | The configuration of the artifacts of I-14, [the page](CAUSAL_ENCODERS.md) |
| E4 | Equation 4, the time to a decision in four terms | `text` | [The timing boundaries](../architecture/RUNTIME.md#timing-boundaries). Retained |
| M1 | The CNN: 2.385 million parameters, a stem of 4 to 64 with kernel 7, blocks of 128, 256 and 512, a trunk of 512, 512 and 256, dropout 0.30 and 0.15 | `constant` | A frozen artifact of I-06. [The page of the front end](CUSENSE_FRONTEND.md) states 2,384,933 parameters |
| M2 | The causal extension: one to three uplink records of a period, a stem of width 32, blocks of 32, 64 and 64, 64 features | `constant` | A frozen artifact of I-14 |
| M3 | Adam at 1e-3, batches of 256, 100 epochs, three common seeds, the weights of the last epoch | `constant` | The training records of the kept jobs of I-06 and I-14 |
| M4 | The ring: observations of 19,584 bytes, medians of 0.6 and 0.4 us for the publication and from the store to the read, a tap of 11.0 us in the mean over 47 samples, a consumer of 5 ms that admits 16 of 48 records and drops 32 at a cost of at most 0.24 us | `acceptance` | Sprint 3.2, run `s32-spark-ecf8-20261121T204425Z`, the entry `table.e.tap_and_ring`. The ring alone is not measured again. F6 states the tap beside a receiver, and the notes offer its sentence |

### Section III: the experimental basis

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| B1 | Sionna RT 2.2.0, the human target of TR 38.901, one UE and an array of four elements at 3.5 GHz in a room of 8 by 13 by 3.2 m | `constant` | The configurations of the six sets, [the page](RESEARCH_SETS.md) |
| B2 | Twenty trajectories of 0.8 to 1.5 m/s, three clutter states, 10, 20 and 30 dB | `constant` | The manifests of the sets |
| B3 | Six sets with 2,300 pairs, 111,808 opportunities and 292.13 GB | `constant` | The manifests: 612, 388 and 150 entries at a cell, 14,688, 12,416 and 28,800 opportunities, and 12.08, 64.67, 10.21, 54.67, 23.69 and 126.80 GB |
| B4 | 51 and 273 blocks, 612 and 3,276 subcarriers, 30 kHz, four receive ports, one layer, slots of 0.5 ms, the pattern `DDDDDDSUUU`, DM-RS in the symbols 2 and 11 | `constant` | The two records `cell-profile/v1` and `levels.json` |
| B5 | The split into 10 training, four validation, four held-out and two reserve groups; 5,760 training and 2,304 validation windows at a bandwidth; 1,152 negatives; 4,608 negatives over four seen patterns; the common rate 5 of 144; "development-validation results" | `constant`, and `text` | The manifests and the summary: 5,760, 2,304 and 1,152 windows of training, validation and held-out at a cell. The paragraph gains the held-out group, and the sentence on development validation is replaced |
| B6 | DeepSig-OCUDU at `27e84cb3` | `constant` | The dependency lock |
| B7 | The benchmark of one layer: means of 397.2 and 964.8 us on the CPU and of 239.6 and 296.3 us on CUDA at 20 and 100 MHz, beside the published 334.0, 980.3, 183.9 and 245.2 us; 1.66 and 3.26 times | `acceptance`, `published`, `derived` | Sprint 1.2, the entry `table.e.table_ii`, and I-02 for the second cell: [the native baseline](../dev/NATIVE_BASELINE.md). Not measured again |
| B8 | The replay of four receive ports: means of 569.0 and 237.3 us, and of 1,166.4 and 234.9 us, over 24,171 timed decodes of a backend and bandwidth | `acceptance` | The kept job of I-06, [the page](DOMAIN_MATRIX.md). The capture records of `pusch-20` and `pusch-100` hold 55,296 decodes at a cell: where they hold the service time of both backends the notes state it beside, and the owner chooses |
| B9 | A GB10 of 48 multiprocessors, a GB300 of 152; two instances of `3g.126gb`, 72 multiprocessors and 126,976 MiB each, with a bridge in host memory | `constant` | The inventory of the sessions of the station and the two records of its change of state |
| B10 | 6,714 of 6,714 blocks decoded in the functional validation; 2,236 of 2,236 observations of the scheduled capture | `acceptance` | The demonstration: the entry `table.e.scenarios` and Sprint 5.1 |

### Section IV: observation and sensing quality

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| Q1 | The least squares formed from the ingress grid and the stage O2 agree bit for bit on 59.2 and 317.0 million elements; one seventh of the bytes of the ingress grid | `held-out` | The fidelity records of `controls-20` and `controls-100`, and the capture records. The counts grow with the held-out entries. The record pools every group that was replayed, and its field `group` names the open ones: the notes say so |
| Q2 | O3 lowers the error of O2 by 7.4 to 7.6 dB; the fitted gain differs by 0.010 to 0.012 dB and the phase by less than 0.004 degrees | `held-out` | The same fidelity records |
| T1 | Table I, at each cell: the detections of the CNN trained on O0, O2 and O3 and tested on O0, O2 and O3, of 1,152, as the median of three seeds. 20 MHz: 1,152, 541, 1,025; 1,151, 1,137, 1,134; 1,132, 346, 1,119. 100 MHz: 1,152, 695, 1,149; 1,152, 1,152, 1,152; 1,152, 965, 1,152. Alerts: none on O0 by the ties, 11 on O2 and O3 | `held-out` | F1, F2 and F10: the files of scores of the decide step `cnn` of `pusch-20` and `pusch-100`, twelve artifacts on each arm. Of 576. The column of the test stage O0 is stated by its area under the curve |
| Q3 | At 20 MHz the model trained on O3 falls from 1,119 to 346 on O2, the model trained on O2 keeps 1,134 on O3, training on O0 transfers poorly, and the cell of 100 MHz is near saturation | `derived`, `text` | T1 |
| T2 | Table II, eight sources at a nominal 40 ms, with the span in MHz at each cell, the detections and the alerts: PUSCH 144, 144, 5 of 144; SRS 454, 506, 17 of 512; PUCCH 71, 67; SSB 86, 91; PDCCH 90, 93; CSI-RS 99, 128; PRS 108, 135; PDSCH 126, 142, each with 5 of 144. Spans: 18.36 and 98.28; 17.28 and 97.92; 0.36; 7.20; 8.64 | `held-out`; the spans `constant` | F3: `controls-20/100` for PUSCH, the head of 8 occasions of `baseline-20/100` for SRS, `sources-20/100` for the six others. Of 72, 256 and 64. A source of I-09 reports accuracy alone |
| Q4 | PUCCH, SSB and PDCCH keep their bandwidth and improve little; CSI-RS, PRS and PDSCH gain support | `text` | T2. The sets are unpaired and separately calibrated, and the sentence stays descriptive |
| Q5 | The oracle of the six further sources detects 144 of 144 with no alert | `held-out` | The oracle rows of the source sets, where the files of scores of `sources-20/100` hold them: of 64. Where they do not, the figure is `kept` from the accepted run of I-09 |
| Q6 | The scheduled profile gives 600 occasions of PUSCH DM-RS and 250 of CSI-RS in a second, and no SRS, PRS or PUCCH DM-RS | `timed` | The census of `spark-gnb`, which launches the accepted driver of I-11 whole: the record `scheduled-sources/v1` of each repetition. The accepted run of I-11 gave 600.2 and 250.0 at 20 MHz |
| Q7 | The first motion baseline is near chance, an area of 0.48 to 0.55 | `acceptance` | The accepted run of I-06, before I-06.5 corrected the branch. The notes say that it is a figure of the build and of no collected row |
| Q8 | The share of the stored channel that moves grows from about -60 dB in one period to -33 dB over eight | `held-out` | The fidelity records of the controls units. I-06.5 gave -59.72 and -33.06 dB at 20 MHz and -58.96 and -32.26 dB at 100 MHz |
| T3A | Table III(A), the observation time, at the rate 5 of 144, with the detections on O2 and on O3 at each cell. 1.35 ms, 6 samples, 1,152 windows and 40 alerts: 258, 260, 478, 471. 6.35 ms, 12, 576 and 20: 439, 437, 511, 511. 16.35 ms, 24, 288 and 10: 262, 266, 288, 288. 36.35 ms, 48, 144 and 5: 144 in all four. 35.03 ms, 8, 144 and 5: 133, 136, 143, 143 | `held-out`; the times and the samples `constant` | F13: the decide step `linear` of `controls-20/100`, the entries of 1, 2, 4 and 8 periods and the window of the demonstration, on the arms `o2` and `o3`. Of 576, 288, 144, 72 and 72, each row with its measured alerts |
| Q9 | 48 against eight samples at a like dwell shows a loss of sampling at 20 MHz; O2 and O3 differ little behind the integration; the long window saturates all nine pairs of stages at both cells | `derived`, `text` | T3A, and the rows of the long window of F1 for the nine pairs |
| T3B | Table III(B), one period on O3, 1,152 windows of a class and 11 alerts: energy with one template 177 and 319; nearest energy with three 1,040 and 1,140; the delay ratio with three 1,150 and 1,152; the CNN 1,103 to 1,120 and 1,146 to 1,152 over three seeds | `held-out` | F14: the decide step `statistics` of the controls units, and the diagonal arm `o3` of the PUSCH units for the CNN. Of 576 |
| Q10 | Areas under the curve: 0.4896 and 0.6000 for the energy against the shared background, 0.9726 and 0.9971 with the nearest of three, 0.9997 and 1.0000 for the ratio of the delay power inside 0 to 200 ns | `held-out` | The same files of scores |
| Q11 | On 16 of 18 arms of the CNN all 11 alerts lie among the 384 negatives at 10 dB, 2.9 percent, and none at 20 or 30 dB | `held-out` | The files of scores by noise level: of 192 negatives at a level |
| Q12 | 24 to 39 percent of the positions of the CNN lie within 1 m, against 12.5 percent for a fixed centre; neither the mean of the maps nor a Kalman filter recovers it | `held-out` | The position of the CNN by window and by entry, which the collection formed |
| Q13 | The released chain reads the same SRS; its least squares and this project's agree on 9.44 and 53.48 million elements (the draft prints 9.44; this row held 54.94 until the step that built the ledger read the draft again) | `held-out` | The records of the baseline units. The counts change with the held-out entries |
| Q14 | At 160 ms, 128 of 128 at both cells, and 127 of 128 and 128 of 128 for the SDK | `held-out` | F4 at 32 occasions, the arm `at_point`, and this project's chain. Of 64 |
| Q15 | At 20 MHz, 10 dB and 80 ms, 81 of 84 against 57 of 84; 24 more detections over the whole cell at the common rate | `held-out` | F4 at 16 occasions, at the target of the entry by noise level, and at the common target. Of 128 at a cell |
| Q16 | The shipped CFAR configuration refuses 20 and 40 ms for too few Doppler bins | `text` | The blocked intervals of 4 and 8 occasions, each with the message of the SDK: TD4 |
| Q17 | What the card of NeuralMTI binds its validity to | `published` | Its model card, read again. The word "coorelation" of that sentence is a misprint |

### Section V: allocation and the receiver's context

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| L1 | The four patterns; the inner ranges of blocks 10 to 33 of 51 and 10 to 137 of 273 | `constant` | The records `allocation-pattern/v1` |
| L2 | 354,816 successful decodes on the CPU and the GPU over both cells | `held-out` | The record of the stage of `context-20` and `context-100`. **Known today, since it is no count of a decision:** 227,808 of 227,808 at each cell, 455,616 over both, under all eight patterns and with the held-out entries. The figure of the draft is that of the job of I-14, 177,408 at a cell under the four seen patterns |
| L3 | Under the alternating and the missing-slot patterns the area stays at 0.9973 to 1.0000 and the alerts rise to 1.4 to 3.9 percent at 20 MHz and 5.0 to 8.4 percent at 100 MHz. Inner alone alerts on 99 to 100 percent of the negatives, with areas of 0.4065, 0.4755 and 0.5933 at 100 MHz and of 0.6872 to 0.9414 at 20 MHz | `held-out` | F12, the reference row: the three artifacts of I-06 on every pattern, `context-20/100`. Of 576 negatives of a pattern. One entry with G2(a,b) |
| L4 | The temporal models recover the seen patterns: inner alone at an area of 0.9693 to 0.9964 and of 0.9956 to 0.9997; the conditioned seed at 100 MHz detects 4,600 of 4,608 at 46 alerts | `held-out` | F12, both arms on three seeds. Of 2,304 |
| L5 | The context changes the detection by -8.31, -2.30 and -3.32 points at 20 MHz and by +0.17, +0.04 and -0.85 at 100 MHz | `held-out`, `derived` | F12: the pair `mask_time_state` against `none` by seed, at the frozen thresholds, under the seen patterns and, for H3, under the held-out ones |
| L6 | A second fit of one seed moves the detection at 20 MHz from 4,025 to 4,475, 9.77 points, and by four detections, 0.09 points, at 100 MHz | `held-out` | F12: the second fit of one seed, which decides in the collection. It is the spread of a fit that every difference stands beside |
| L7 | All seven fits end behind their least validation loss; the weak fit rises from 0.059 at epoch 49 to 1.009 at epoch 100, and its repeat ends at 0.074 | `acceptance` | The training records of the kept job `i14-context-a4f9efc71553cedb`. Exploratory, and labelled so |
| T4 | Table IV, 4,608 windows of a class over the four patterns, as ranges of three seeds, with detections, alerts and the area. The CNN of one allocation: 4,556 to 4,566, 1,194 to 1,243, .9110 to .9875; and 4,604 to 4,608, 1,290 to 1,324, .7956 to .8818. The GRU with the context zeroed: 4,408 to 4,498, 46, .9921 to .9979; and 4,572 to 4,592, 46, .9992 to .9998. The GRU with mask, time and state: 4,025 to 4,368, 46, .9738 to .9920; and 4,533 to 4,600, 46, .9980 to .9998 | `held-out` | F12, `context-20/100`. Of 2,304 under the seen patterns, with the measured alerts in place of the constant 46, and a second block of 2,304 under the held-out patterns: TD5 |
| L8 | "Individual mask/time/state ablations and four unseen patterns remain unmeasured" | `text` | TD5. The first half stays |
| L9 | The engines of the temporal model alone: medians of 63 and 63 us at 20 MHz and of 65 and 64 us at 100 MHz without and with the context, 99th percentiles of 66 and 169 and of 355 and 295 us over 256 histories; the reference front end adds medians of 172 and 167 and of 771 and 763 us | `acceptance` | The accepted run of I-14. No arm of F12 has an engine of the native core, and no unit measures these again |

### Section VI: timeliness and portability

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| X1 | The native core lowers the median and the 99th percentile of the CNN from 624 and 1,118 us to 130 and 183.4 us, with all 160 held-out decisions the same | `acceptance` | Sprint 3.6, the entry `table.e.sensing_runtime`. The 160 are held-out windows of the demonstration set and of no research set, and the notes say so |
| X2 | On the corpus of 350 pairs the median from the first sample improves from 1.985 to 1.486 ms, 1.34 times against 4.8 times for the processing | `acceptance`, `derived` | Sprint 3.6, [the native core](SENSE_CORE.md) |
| X3 | A concurrent run: 1.764 ms from the first sample to the decision, of which about 1.426 ms acquisition, 187 us the receiver, 10.4 us transport and 140.7 us sensing; about 81 percent lies before the receiver | `acceptance`, `derived` | Sprint 4.4, the entry `table.e.window_by_owner`. Not measured again |
| X4 | The engines of the study alone: medians and 99th percentiles of 129.9 and 160.7 us and of 234.6 and 257.2 us; medians from the first sample of 1.484 and 1.589 ms; the native core and the reference agree on 2,304 of 2,304 and on 2,303 of 2,304, the one difference a tie with 2.4e-6 between the logits | `timed` | F5, `spark-runtime`: `runtime.json` of each of three repetitions, nine captures at a cell, six of validation and three held out, 31,104 offered windows. `qualified`: the host was not quiet. The figures of the draft are those of the accepted run of I-06 on one capture |
| T5A | Table V(A), the Spark: for each setting the 99th percentile of the receiver and of the sensor in us, and the overlap in percent. Ten settings on the staged harness at 20 MHz and six on the gNB at each cell. Every cell of the draft, [as listed below](#section-vi-timeliness-and-portability), is an entry of its own in the record of the ledger | `timed` | F6, F7 and F8: the sharing matrix of each repetition, which the accepted drivers of I-05 and of I-11 write below the attempt of `spark-staged-20` and of `spark-gnb`, record `sharing-matrix/v1`. `qualified`: the host was not quiet |
| T5B | Table V(B), the station: for each setting the ratio of the 99th percentile of the receiver to its control, and the overlap. Eight settings on the staged harness at 20 MHz and on the gNB at each cell | `timed` | F11: the matrix of the station in each repetition of `station-mig_off` and `station-mig_on`. A quiet host |
| X5 | 46 executed settings, 27 with an overlap that is not zero; four settings of the static assignment are blocked by the host | `derived`, `constant` | T5. The four blocked cells of F7 hold the answer of the control daemon |
| X6 | On the staged harness of the Spark an earlier phase or four submissions alone give no overlap, and both together 45.1 percent under MPS; a scheduled receiver at 100 MHz overlaps 88.7 percent with one early submission | `timed` | T5A |
| X7 | The priority and the cap of 50 percent of the threads give other tails, and single launches rank no policy | `text` | T5A. "Single launches" becomes three repetitions on a host that was not quiet, and the sentence still ranks nothing |
| X8 | Under time slicing the staged harness at `first-x4` skips three of 384 releases while every processed block decodes; 11,517 of 11,517 processed releases succeed over those arms | `timed` | The radio records of `spark-staged-20`, 15,360 samples of the service time in a repetition |
| X9 | On the station time slicing raises the 99th percentile of the receiver at `first-x4` by 23.4 and 30.2 percent at 20 and 100 MHz, and to 2.971 times its control on the staged harness; MPS and two instances hold it within 2.3 and 1.8 percent | `timed`, `derived` | T5B |
| X10 | At 100 MHz and `first-x4` under time slicing the 99th percentile is 1,247 us with capture only and 1,617 us concurrent | `timed` | The arms `capture_only` and `concurrent` of that cell |
| X11 | One submission at the 99th percentile: 170 to 172 us in an instance at all three loads, 334 us under MPS and 764 us under time slicing at `first-x4`, of 996, 996 and 960 submissions; the decision of a window at 219, 238 and 464 us | `timed` | The sensor's records beside the gNB at `ota_100mhz`. One entry with G2(c) |
| X12 | The second receiver, Aerial Framework 0.1.0 on the Spark: a normalization of 0.99881, 628,992 elements of common pilots and 48 paired records within the tolerance; 48 reference and 60 smoke-test grids decode under the three filters | `acceptance` | The accepted run of I-10, [the page](FRAMEWORK_PUSCH.md). The nine capture records of `framework-100` hold the comparison of the receivers again, and the notes state it beside |
| X13 | At 30 dB, errors of -33.0 dB for the common least squares, -40.4 dB for O3 of DeepSig-OCUDU, and -33.0, -31.4 and -29.2 dB for the three filters | `acceptance`, and `held-out` | I-10, and the fidelity of each receiver against the stored channel on the held-out entries, which the collection formed |
| X14 | The service of the CUDA graph has a median of 363.2 us for a call, over 20 calls on six slot indices | `acceptance` | I-10. The service time of the Framework's own pipeline is not measured again, and the row carries no latency of a `functional` row |
| X15 | The scoring across the receivers | `held-out` | TD7 |
| X16 | The pinned TensorRT 10.12 builds no engine for the capability 10.3 of the GB300 | `constant` | The reason of the 43 blocked cells, [the page of the station](../integration/STATION.md) |
| X17 | Of 781 neural decisions that differ between the platforms, 780 are exact ties at a threshold | `acceptance` | The carry of I-12 to the station. Not measured again |

**The cells of Table V, as the draft holds them.** T is the third uplink slot of a burst and F the first, and 1 or 4 the submissions in a window. A dash is a setting that the draft does not hold.

*Table V(A), the Spark: the 99th percentile of the receiver and of the sensor in us, then the overlap in percent.*

| Policy and load | Staged, 20 MHz | gNB, 20 MHz | gNB, 100 MHz |
|---|---|---|---|
| MPS T1 | 196.7 / 158.9; 0 | 724 / 261; 0 | 1499 / 413; 0 |
| MPS F1 | 189.1 / 151.3; 0 | 716 / 293; 15.2 | 1506 / 715; 88.7 |
| MPS T4 | 198.2 / 167.8; 0 | - | - |
| MPS F4 | 206.3 / 322.9; 45.1 | 713 / 286; 59.9 | 1505 / 503; 85.1 |
| Priority T1 | 191.9 / 167.4; 0 | - | - |
| Priority F4 | 258.1 / 183.8; 41.5 | 715 / 301; 60.3 | 1513 / 407; 85.8 |
| 50 percent T1 | 251.6 / 236.5; 0 | - | - |
| 50 percent F4 | 200.6 / 161.4; 44.4 | 719 / 287; 62.3 | 1507 / 442; 77.0 |
| Slice T1 | 559.0 / 389.7; 0 | - | - |
| Slice F4 | 808.0 / 545.5; 86.9 | 783 / 339; 76.6 | 1517 / 657; 82.5 |

*Table V(B), the station: the 99th percentile of the receiver over that of its control, then the overlap in percent.*

| Policy and load | Staged, 20 MHz | gNB, 20 MHz | gNB, 100 MHz |
|---|---|---|---|
| MPS T1 | 1.058; 0 | 1.011; 0 | 1.005; 0 |
| MPS F1 | 0.946; 0 | 1.017; 15.0 | 1.001; 30.5 |
| MPS F4 | 1.061; 50.0 | 1.023; 61.0 | 1.016; 66.3 |
| Slice T1 | 1.469; 0 | 1.012; 0 | 1.000; 0 |
| Slice F4 | 2.971; 76.6 | 1.234; 85.6 | 1.302; 86.9 |
| MIG T1 | 1.017; 0 | 1.012; 0 | 1.003; 0 |
| MIG F1 | 1.031; 0 | 1.002; 14.2 | 0.995; 23.8 |
| MIG F4 | 1.062; 72.3 | 1.018; 68.3 | 1.005; 68.1 |

That is 22 settings of the Spark and 24 of the station, 46, of which 27 hold an overlap that is not zero. The gNB rows of (A) are those of [the accepted run of I-11](SPLIT_PROFILES.md#accepted-run) and the rows of (B) those of [the accepted run of I-13](MIG_BRIDGE.md#accepted-run), each a single launch.

### The two figures

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| G1 | Figure 1, the boundary of the comparison: the paired scene, the replay, the two receivers with the stages O1 to O3, the interpretation, and the three sharing policies of the station | `text` | Nothing is measured. Its caption is read against the frozen protocol: TD3 |
| G2A | Figure 2(a): the false-alert rate of the frozen CNN under four patterns at two cells, as the median of three seeds with the least and the most, of 1,152 windows of a class and pattern. Medians of 0.95 and 1.04, 3.30 and 6.08, 3.04 and 5.56, and 100 and 100 percent | `held-out` | F12, the reference row, `context-20/100`. Of 576. [What it must say](#figure-2-what-it-must-say) |
| G2B | Figure 2(b): the area under the curve of each seed under the same patterns and cells, with the line of chance | `held-out` | The same files of scores |
| G2C | Figure 2(c): the median and the 99th percentile of one submission beside the scheduled gNB of the station at 100 MHz, at `first-x4`: 358 and 764 us under time slicing, 162 and 334 us under MPS, 160 and 170 us in two instances, of 960, 996 and 996 submissions in one launch of each | `timed` | F11: the sensor's records of that cell in each of three repetitions of `station-mig_off` and `station-mig_on`. A quiet host |

### Section VII and the references

| Id | The draft states | Kind | Read from |
|---|---|---|---|
| C1 | "One simulated room family, development validation, and single timing launches bound the evidence. Held-out trajectories/allocations, stable recurrent fits, receiver-transfer scoring, repeated tails, and OTA remain necessary." | `text` | The collection moves four of these: the held-out trajectories and allocations, the scoring across the receivers and the repeated tails are measured, and "development validation" and "single timing launches" no longer bound the evidence. What stays: one room, a fit that does not repeat from its seed, the individual ablations of the context, a Spark that was not quiet in its timed session, and no radio on the air |
| R1 | 22 references | `published` | [The reference ledger](../research/REFERENCES.md) holds those of the receivers, of cuSense, of the SDK and of the Framework. The step adds the others, the surveys and the works of the paragraph on positioning among them, each with the sentence that it supports and the date on which it was read in its publication |

## Figure 2: what it must say

Three panels in one figure, in a width of 7.16 inches. The form of each is free. What a reader must be able to take from it is not.

**(a) The drift of the operating point.** For the frozen CNN of one allocation, under each of the four seen patterns and at each cell: the false-alert rate as the median of the three seeds with the least and the most, and the value of each median in the panel. The draft shows 0.95 and 1.04 percent under the full allocation, 3.30 and 6.08 percent under the alternating one, 3.04 and 5.56 percent with a missing slot, and 100 and 100 percent under the inner one, at 20 and 100 MHz.

**(b) The discrimination.** For the same patterns and cells: the area under the curve of each of the three seeds, the range that they span, and the line of chance at 0.5.

**(c) The tail of the sensor by isolation.** For the sensor beside the scheduled gNB of the station at `ota_100mhz`, with the first slot of a burst aligned and four submissions in a window: the median and the 99th percentile of one submission under time slicing, MPS and two instances, with each value in the panel and the count of submissions of each. The draft shows 358 and 764 us, 162 and 334 us, and 160 and 170 us, of 960, 996 and 996.

**The caption keeps what it says today**: that the scores of (a) and (b) are formed offline, and that the live front end rejects histories of the inner pattern and reports the gaps of a missing slot; that (c) is the latency of a submission and neither a time from end to end nor a timing of the recurrent model. It changes in three places. The windows of a class and pattern are 576. Panel (c) holds three repetitions of each placement on a quiet host, and no longer one launch. And the workload of (c) is named.

**What the collection adds, and the owner may or may not draw.** The reference row under the four held-out patterns, on the same entries. It is a description beside the arms of F12, by the card. A third figure for it is a decision of the owner.

## The notes for the manuscript

The step writes one directory that leaves the checkout, `results/infocom_ws/w1/manuscript/`, by one command, and everything in it is formed from the reduction and from the ledger alone.

| File | What it holds |
|---|---|
| `notes.md` | One paragraph for every id of the ledger, in the order of the draft: what the draft states, what the record gives, the verdict, and the cell or the words to change. A summary at its head: how many entries are confirmed, corrected, rebased, qualified, kept, withdrawn, closed and open |
| `tables/table_1.tex` to `table_5.tex` | The rows of each table in the column order of the draft, with its caption |
| `figure_2.pdf`, `figure_2.csv` | The figure as a vector file, and every value that it draws |
| `numbers.tex` | Every number of the ledger as a macro named by its id. The owner may use it or not |
| `not_claimed.md` | The list of what the paper does not claim, as the card holds it |
| `manifest.json` | Every file above by hash, with the commit, the seal, the hash of the index and the hash of the ledger |

The directory is formed again by `make ws-evidence` in a clean checkout, and the claim map is checked against it. A number of the text that differs from the regenerated table by more than the rounding that its entry declares fails.

## What the reduction settles before it draws

Eight things that the records of the collection show and this page does not resolve. Each is read from a record and stated, and none is repaired.

1. **No sample of the sensing deadline on the gNB at `demo_20mhz`.** The reader of that level finds six files and no sample in every repetition, on the Spark and on the station, as in the rehearsal: `levels_derived.json` holds no such level. Table V reads the sensor's latency from the sharing matrix, which the accepted run of I-11 filled at that cell. The reduction says what the reader of the level asks for and the records at that cell do not hold, and leaves that one endpoint unstated there.
2. **The count of samples of the sensing deadline differs between repetitions.** On the gNB at `ota_100mhz`: 625, 733 and 380 with MIG on, 1,110, 1,120 and 1,000 with MIG off, and 1,237, 1,233 and 1,172 on the Spark. A row states its count in each repetition, and the reduction says what a window without a sample was.
3. **The column of the stage O0 in Table I.** By the frozen rule its rows are stated by their area under the curve. The count under the reading of the protocol, a score at its threshold is no alert, may stand beside it as exploratory. Which the table prints is the owner's.
4. **The opportunities of the second receiver.** The record of `framework-100` counts 3,456 held-out and 6,912 validation opportunities, twice the 1,728 and 3,456 that the plan states. The reduction says what the record counts.
5. **Which settings of Table V the repetitions hold.** The draft holds 22 settings of the Spark and 24 of the station. A setting that a repetition does not hold is `kept` from its build acceptance and labelled, and a setting that the collection holds and the draft does not is offered in the notes.
6. **The set-aside launches of the SRS replay.** Four, with no estimate dropped in what was kept. The paper may say that a launch in which the device made no estimator was made again, and that its proximate cause was read: [the page of the collection](WS_COLLECTION.md#the-srs-launches-that-made-no-estimator).
7. **The index is a file of Git LFS.** A clean checkout holds a pointer of 134 bytes until `git lfs pull` has run, and `make ws-evidence` refuses a pointer by its first line.
8. **The like-for-like check of an executed arm.** A figure of the draft on `o3` is compared with the validation row of the collection, whose decisions differ from the kept job by the 23 that the gate named.

## To confirm with the owner

1. **The reading of TD4.** "Aerial SDK cell config ablations" stands in the paragraph on the validation of the receiver. It is read here as the configurations of the released SRS chain of family F4, and it may mean the configurations of the second receiver, its three channel filters, which the collection holds as well. If it means something that no unit of the lists ran, it is no part of protocol W version 1, and the notes say so.
2. **The reading of TD8.** "A few will be added" stands above the references and may mean sentences of the conclusion or references. The notes serve both.
3. **Held-out rows in the tables, validation rows in the notes.** By the plan the paper prints the held-out row. The notes hold the validation row beside it.
4. **Table IV as two blocks**, the seen and the held-out patterns, under one number.

## Decided by the owner behind this page

On 2026-12-14, with the request to build the step. [The page of the step](WS_REDUCTION.md#decided-by-the-owner-on-2026-12-14) holds the same three decisions with what the tool does about each.

1. **Both readings above are confirmed.** TD4 is the configurations of the released SRS chain, family F4, and TD8 is sentences of the conclusion or references.
2. **The paper does not discuss the state of the Spark in its timed session.** No sentence, caption, table or note for the manuscript says that the timed rows of the Spark were measured on a host that was not quiet, or names the process that ran beside them: a light process that does not colour the result, and no part of the study. Where this page says that a row of Table V(A), of the runtime pair or of the sentence on single launches is `qualified` for that cause, in the rows X4, T5A and X7 and in the second item on the timed sessions, the row is `confirmed` or `corrected` by its value instead. The records of the collection keep what they hold, and the claim map keeps its line among what is not claimed; the list that leaves the checkout leaves it out.
3. **The verdicts are a record of their own.** Rule 1 says that the step writes the entries into `ledger.json`, and rule 3 that every entry ends with a verdict. The ledger holds the draft and no verdict, so that the commit that holds it before the reduction is the registration and the file is never written again; `verdicts.json` beside it holds the verdict of every entry.
