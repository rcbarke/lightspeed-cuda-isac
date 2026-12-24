# The manuscript as submitted: each part of it beside its record

Written on 2026-12-24, from the six pages that were submitted to the workshop: the build of 2026-12-23 of the manuscript, which is kept outside the tree. **This page forms no value.** Everything on it is read from the reduction of record of [I-17](WS_REDUCTION.md#the-accepted-run), from the page of [the review addendum](WS_ADDENDUM.md) and from the controls behind it, and nothing was launched for it. It says where a reader finds the record behind a section, a table, a figure or a sentence of the paper as it was submitted, what changed between the draft that the reduction read and the pages that went out, and what the paper says it does not establish.

[The page of the draft](WS_MANUSCRIPT.md) stays the requirement of I-17 as it was written on 2026-12-14, with the identifiers of the ledger, and [the page of the reduction](WS_REDUCTION.md) holds what that step formed. Both speak of the sections of the draft. This page is the one that follows the numbering of the submission.

## Contents

- [The head of the paper](#the-head-of-the-paper)
- [What changed behind the reduction](#what-changed-behind-the-reduction)
- [Section by section](#section-by-section)
- [The tables and the figures as printed](#the-tables-and-the-figures-as-printed)
- [The two learned stages](#the-two-learned-stages)
- [What was compared for this page](#what-was-compared-for-this-page)
- [What the paper says it does not establish](#what-the-paper-says-it-does-not-establish)

## The head of the paper

| Part | As submitted | Held by |
|---|---|---|
| Title | The title on line 1 of [the top-level README](../../README.md), unchanged since 2026-12-14 | Line 1 of the README, the BibTeX entry of its section Citation, and `CITATION.cff` at the top of the checkout |
| Authors, in the order of the paper | Ryan Barker, Tolunay Seyfi, Shazal Irshad, Alireza Ebrahimi Dorcheh, Julia Boone, Joseph Boccuzzi, Chris Dick, Ekram Hossain, Fatemeh Afghah | The same two places. Nine authors, where the reduced draft held seven: Chris Dick and Ekram Hossain joined, and Fatemeh Afghah stands last |
| Affiliations | Clemson University, Clemson, SC, USA: Barker, Seyfi, Irshad, Ebrahimi Dorcheh, Boone and Afghah. NVIDIA Corporation, Santa Clara, CA, USA: Boccuzzi and Dick. University of Manitoba, Winnipeg, MB, Canada: Hossain | `CITATION.cff` |
| Index terms | Integrated Sensing and Communication (ISAC), Inline CUDA-accelerated RAN, OCUDU, Cognitive Sensing, GPU Resource Isolation | The paper alone. The line of index terms under line 1 of the README is another line: the reduction bound its bytes as `README.md#repository`, and it stays as it is |
| Funding note | The NVIDIA Academic Grant Program, the State of South Carolina through the Battelle Savannah River Alliance Workforce Development Program, and the National Science Foundation under Grants CNS-2202972, CNS-2318726 and CNS-2232048 | The section Acknowledgments of the README |
| Footnote 1 | The address of the repository | The head of the README. Entry `A7` of the ledger |
| Footnote 2 | The address of the first dataset, protocol W version 1 | [The page of the dataset](WS_DATASET.md), which holds the address of each of the seven datasets |
| Venue | The IEEE INFOCOM 2027 Workshop on Integrated Sensing and Communication with Cognition. Six pages with the references, in the IEEE conference format | [The call](../dev/INFOCOM_2027_ISAC2_Call_for_Papers.md) |

## What changed behind the reduction

The reduction of record read the draft of 2026-12-14 and wrote the notes that the manuscript was rebased on. The owner then edited the manuscript outside the tree. What follows is what a reader of the two earlier pages has to know. No number of a table or of a figure changed in it.

| Part | The reduced draft | As submitted |
|---|---|---|
| Sections | Seven: introduction, method, experimental basis, observation and sensing quality, allocation, timeliness and portability, conclusion | Eight. A section of related work is new as Section II, in three parts, and every later section moved by one: the method is III, the experimental basis IV, receiver processing and signal selection V, allocation VI, timeliness and portability VII, the conclusion VIII |
| Contributions | Three | Four: receiver-dependent sensing, robustness to dynamic scheduling, joint communication and sensing execution, and the public dataset with its reproducibility |
| Abstract and introduction | Written from the draft, with the headline numbers | Written again. The abstract states no measured result as a number: it names the four stages, the eight sources and the 2,300 matched pairs of the release. The introduction names the three ways in which the operation of the RAN reaches a sensing observation: the receiver's processing, the scheduler, and the shared compute |
| Equations | Four | Four. Eq. 1 now writes the stage O0 beside the three executed stages. Eq. 3 writes the availability of a record as its own case. Eq. 2 and Eq. 4 are as they were |
| Table V | Two blocks, (A) and (B), with all 46 sharing settings | One table of ten cells: the scheduled gNB with four submissions in a window aligned to the first uplink slot, at both cells, under time slicing and MPS on the GB10 and under time slicing, MPS and MIG on the GB300. Each printed cell is a cell of the blocks of the reduction, [named below](#the-tables-and-the-figures-as-printed). The 36 other settings are in `tables/table_5.tex` of the notes and in the entries `T5A` and `T5B` |
| The two learned stages | Not in the reduced draft: the review addendum was frozen behind it | Section V-E, NeuralMTI and detector coverage, and Section VII-D, learned channel estimation and recalibration: [below](#the-two-learned-stages) |
| Figures of a build acceptance | In the text, each with its label: the ring and its tap, the benchmark of the receiver beside the published one, the counts of bitwise agreement, the oracle of the further sources, the census of the scheduled profile, the engines of the temporal model, the runtime pair of the study, the normalization and the errors of the second receiver, the pinned TensorRT on the station | Left out of the six pages. Each stays an entry of the ledger with its verdict and its run: `M4`, `B7`, `B8`, `B10`, `Q5` to `Q8`, `Q10`, `Q11`, `Q13`, `Q16`, `L7`, `L9`, `X4`, `X6` to `X8`, `X10`, `X12` to `X14`, `X16` and `X17`, with the counts of `Q1`, the counts of multiprocessors of `B9` and the window decisions of `X11`. The paper keeps of them the 7.5 dB by which the executed estimate lowers the error of pilot least squares (`Q2`), and Section VII-A, which is `X1` to `X3` |
| References | 22 (entry `R1`) | 27. Six were added with the section of related work, and one of the draft is no longer cited: [below](#section-by-section) |
| Conclusion | With a sentence on future work | States the findings and the release. What is left to a later study is said where it arises, in Sections V and VII |

## Section by section

An entry is named as [the ledger](WS_MANUSCRIPT.md#the-ledger) names it, and `experiments/infocom_ws/manuscript/verdicts.json` holds its verdict.

| In the paper | States | Read from |
|---|---|---|
| Sec. I | A communication-centric, bistatic system: one UE transmits uplink data to the gNB, and a moving human is a passive target. A fixed room geometry after the published system. Two hosts and two receivers | Entries `A1`, `B1`, `B9`. [System architecture](../architecture/SYSTEM.md) |
| Sec. II | Related work in three parts: cellular sensing and resource allocation, receiver effects and transfer, GPU-accelerated sensing and RAN execution | [The reference ledger](../research/REFERENCES.md) holds 21 of the 27 references with the sentence that each supports. The six that the section added are in no record of the tree: Peng et al., IEEE VTC-Spring 2024, on sensing with opportunistic 5G NR signals; Wypich and Zielinski, Sensors 26(4), 2026, on passive radar with reference, control and user data; Zhu et al., CSI-Bench, NeurIPS 2025; and three preprints on a shared GPU in an AI-RAN, Eunoia (arXiv:2610.15404), Beaver (arXiv:2610.02522) and PULSE (arXiv:2612.23636). The reference ledger is a page that the reduction holds by hash, so it is not edited for them. The reference on predictable inference serving that the draft cited is not in the submission |
| Sec. III-A, Eq. 1 | The eight sources, the received grid and the four observation stages | `E1`, `A1`. [Pilot least squares](PILOT_LS.md), [the receiver's own estimate](NATIVE_ESTIMATE.md), [the further sources](FURTHER_SOURCES.md) |
| Sec. III-B, Eq. 2 and 3 | The window preprocessing after the published system, the CNN and its objective, the classical detectors, the causal GRU with and without the scheduling context | `E2`, `E3`, `M1` to `M3`. [The front end and the location model](CUSENSE_FRONTEND.md), [the receiver's context](CAUSAL_ENCODERS.md) |
| Sec. III-C, Eq. 4 | The observer and the ring, and the four intervals of a decision time, with percentiles formed from totals of a decision | `E4`. [Observations on the ring](SNAPSHOT_RING.md), [the timing boundaries](../architecture/RUNTIME.md#timing-boundaries) |
| Sec. IV-A | Sionna RT 2.2.0, the room of 8 by 13 by 3.2 m, one UE and four receive elements at 3.5 GHz, 20 trajectories, three clutter states, three noise levels, six sets with 2,300 pairs, 111,808 opportunities and 292.13 GB, the two cells | `B1` to `B4`. [Research sets](RESEARCH_SETS.md), [cell profile](CELL_PROFILE.md) |
| Sec. IV-B | The split of the trajectories 10/4/4/2, the windows of a bandwidth, thresholds frozen on validation, the intervals and the rule of a paired effect | `B5`. [Evaluation protocol](../research/EVALUATION.md), [the rules of the study](../dev/DEVELOPMENT_INFOCOM_WS.md#rules-of-the-study) |
| Sec. IV-C | The receiver at its pinned revision, grids injected at the upper PHY with no radio and no UE, staged replay and the scheduled gNB, the sharing policies of each host, the two instances of `3g.126gb`, and what an overlap is | `B6`, `B9`. [The scheduled gNB](DU_GRANTS.md), [sharing controls](GPU_SHARING.md), [GPU instances](MIG_BRIDGE.md) |
| Sec. V-A, Table I | Stage transfer of the CNN, and that the comparison does not isolate its cause | `T1`, `Q2`, `Q3`. [The stage matrix](DOMAIN_MATRIX.md) |
| Sec. V-B, Table II | The eight sources at a nominal 40 ms, as descriptive and unpaired comparisons | `T2`, `Q4`. [SRS](CHANNEL_SOURCES.md), [the further sources](FURTHER_SOURCES.md) |
| Sec. V-C, Table III | Acquisition and sample density, background information and the decision rule, and the localization of the CNN | `T3A`, `T3B`, `Q9`, `Q12`. [The half step of the stage matrix](DOMAIN_MATRIX.md#the-half-step) |
| Sec. V-D | This project's statistical pipeline beside the released SRS chain on the same observations, at 80 ms and at 160 ms | `Q14`, `Q15`. [The released SRS chain](SRS_BASELINE.md) |
| Sec. V-E | The released learned suppressor on the SRS set of its own cadence | The review addendum and its controls: [below](#the-two-learned-stages) |
| Sec. VI-A, Fig. 2(a,b) | The CNN of one allocation under four patterns: a shift of the operating point apart from a loss of discrimination | `A2`, `A3`, `L1` to `L3`, `G2A`, `G2B`. [The receiver's context](CAUSAL_ENCODERS.md) |
| Sec. VI-B, Table IV | The two GRUs on seen and on unseen schedules, and the refit of one seed | `L4` to `L6`, `L8`, `T4`. The same page |
| Sec. VII-A | The native core against the reference, and the share of acquisition in a decision time | `X1` to `X3`, each a build acceptance of the demonstration with its run. [Native sensing core](SENSE_CORE.md), [the scorecard](DEMO_SCORECARD.md) |
| Sec. VII-B, Table V, Fig. 2(c) | 46 settings of which 27 overlap, the receiver's tail under each policy, and one submission of the sensor under time slicing, MPS and MIG | `A4`, `A5`, `X5`, `X9`, `X11`, `T5A`, `T5B`, `G2C`. [Sharing controls](GPU_SHARING.md), [the gNB at both cells](SPLIT_PROFILES.md), [GPU instances](MIG_BRIDGE.md) |
| Sec. VII-C | The frozen chain of the first receiver on the observations of the second, at its frozen thresholds | `X15`, which closed the open item `TD7`. [The Framework's receiver](FRAMEWORK_PUSCH.md) |
| Sec. VII-D | The trained channel filter of the second receiver | The review addendum: [below](#the-two-learned-stages) |
| Sec. VIII | The findings, and the release of the dataset, the models and the software | [The page of the dataset](WS_DATASET.md), [Reproducing the study](../REPRODUCING.md) |

## The tables and the figures as printed

| Printed | What a cell is | Record |
|---|---|---|
| Table I | Detections with the alerts in parentheses, of 576 held-out windows of a class, as the median of three seeds. The column of the test stage O0 is an area under the curve | The block `table_1` of `experiments/infocom_ws/manuscript/metrics.json`, and `tables/table_1.tex` of the notes |
| Table II | Detections and alerts of each source at each cell, with the count of a class | The entries `T2.*` |
| Table III | (A) detections and alerts on O2 and on O3 by observation time. (B) detections and alerts of three statistics and of the CNN on one period | The entries `T3A.*` and `T3B.*`, and the blocks `linear` and `statistics` |
| Table IV | Ranges of three seeds under the four seen and under the four held-out patterns | The block `table_4`, which holds both blocks of the table |
| Table V, the two rows of the GB10 | The receiver's 99th percentile in us with the overlap: 842 and 1,496 under time slicing, 701 and 1,492 under MPS | The entries `T5A.g20.slice.F4`, `T5A.g100.slice.F4`, `T5A.g20.mps.F4` and `T5A.g100.mps.F4`, each with its `rx` and its `ov` |
| Table V, the three rows of the GB300 | The receiver's 99th percentile over that of its own control, with the overlap | The entries `T5B.g20.*.F4` and `T5B.g100.*.F4` for `slice`, `mps` and `mig`, each with its `ratio` and its `ov` |
| Fig. 1 | The architecture. It measures nothing, and it is drawn outside the tree | Its caption was read against the frozen protocol: entry `G1` |
| Fig. 2 | (a) the false-alert rate and (b) the area under the curve of the frozen CNN under four patterns, (c) the median and the 99th percentile of one submission on the station | The entries `G2A.*`, `G2B` and `G2C.*`, and `figure_2.csv` of the notes. `figures/infocom_ws/recipes.py` draws it |

A value of a timed row is the lower middle of its three repetitions, as [the reduction](WS_REDUCTION.md) forms it, so a printed 842 us is a measured 841.5 us and a printed ratio of 1.016 a measured 1.0165.

## The two learned stages

Both sections state rows of [the review addendum](WS_ADDENDUM.md), which was frozen behind protocol W version 1 on 2026-12-18 and read once on held-out entries, and of [the two controls](../../experiments/infocom_ws/controls/README.md) that were accepted behind it on 2026-12-19. The reduction of record does not hold them, and no entry of the ledger names them.

| In the paper | States | Row |
|---|---|---|
| Sec. V-E | With the released configuration the SDK detects none of 64 positives | Expectation `e6-suppressor-null`: 0 of 64 detected and 0 of 64 alerts in all six decided rows of the arm with the checkpoint |
| Sec. V-E | The detector searches path lengths of 57.3 to 72.0 m, and the strongest returns outside zero Doppler lie within 19.5 m, so the zero is no failure of the network | Expectation `e9-detector-window`, and [how the rows of the suppressor are read](WS_ADDENDUM.md#how-the-rows-of-the-suppressor-are-read) |
| Sec. V-E | Without added drift, a detector that evaluates every cell finds 57 of 64 positives behind the network and 64 of 64 with the SVD alone, with 2 and 4 alerts of 64, at thresholds that were calibrated apart | The second control of I-21, one detector on both maps, on the estimates as they are |
| Sec. V-E | The checkpoint was trained on an outdoor ray-traced scene | The model card of the release, as [the plan of the addendum](../dev/DEVELOPMENT_PEER_REVIEW.md) read it at the pin |
| Sec. VII-D | Four filters, fitted on generated channels of the package or on stored channels of the room, two fits of each, return all 3,456 held-out transport blocks | Expectation `e1-filter-radio`, and the table of the radio in [the rows of the trained filter](WS_ADDENDUM.md#the-rows-of-the-trained-filter) |
| Sec. VII-D | At the thresholds that were frozen on the other receiver, 17 to 251 alerts of 576 negatives | The last column of the table of the frozen detector, over the four trained entries and three seeds |
| Sec. VII-D | At a threshold of each filter's own, frozen on validation: 3 to 8 alerts and 539 to 576 detections of 576 | The second and the third column of the same table |
| Sec. VII-D | No detection gain over the default filter is established | Expectation `e3-filter-sensing` |

## What was compared for this page

Read on 2026-12-24, by a comparison that launches nothing.

1. **179 printed values against the reduction of record.** Every cell of Tables I to V, with the alerts of Table I and both blocks of Table IV, the eight medians of Fig. 2(a) and the six values of Fig. 2(c), and of the text the count of decodes, the counts of the sharing settings, the areas under the curve of Section VI-A, the refit of Section VI-B, the share of positions within 1 m, the counts of the two SRS chains at 160 ms and their counts at 10 dB, and the two false-alert rates of the full and the inner allocation. Each equals the value of `metrics.json` at the rounding that the paper prints: 179 of 179.
2. **Twelve values of Sections V-E and VII-D** against the rows of the addendum and of its controls that the table above names, by reading. Each is the value of its row.
3. **The statements of Sections V-D, VII-A and VII-C** against the reduced manuscript that the notes of the reduction produced, by reading: the counts and the interval at 80 ms, the build acceptances of the native core, and the alerts of the second receiver under its filters. They are as the notes gave them.

**Not compared.** The caption and the drawing of Fig. 1, which is outside the tree. The six references that Section II added, which were read in no publication for this page. And the figure of Fig. 2 as an image: its values were compared, and its drawing was not.

## What the paper says it does not establish

The submission states its own limits where they arise. Each is a requirement of the study that follows, and [the plan of that study](../dev/DEVELOPMENT_DIGITAL_TWIN.md#handed-over) names the ticket and the step that holds each.

| In the paper | Not established |
|---|---|
| Sec. I and IV-A | Anything outside one room: the geometry is fixed |
| Sec. V-A | The cause of the asymmetric transfer between the stages |
| Sec. V-B | That the occupied span alone explains the difference between two sources: the comparisons are unpaired |
| Sec. V-C | A ranking of classical and learned methods, since they are given different background information. An advantage of denser sampling at a like dwell. A localization that follows from a strong detection |
| Sec. V-D | A ranking of the two SRS chains across operating conditions |
| Sec. V-E | A failure of the learned suppressor, and any comparison of it across scene geometries or at matched false-alert rates |
| Sec. VI-A | That a calibration can be restored where the discrimination is lost |
| Sec. VI-B | A gain from the explicit scheduling context, and a calibration that holds on unseen schedules |
| Sec. VII-B | An optimal size of a GPU instance, and a guaranteed deadline |
| Sec. VII-C | That matched pilots carry a calibration through the processing of another receiver |
| Sec. VII-D | A detection gain of the trained channel filter |
