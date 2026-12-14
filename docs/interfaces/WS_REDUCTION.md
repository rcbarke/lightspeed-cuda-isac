# The reduction of protocol W: its ledger, its tool, its notes and its gate

Implementation index I-17 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-17), selector `study_metrics`: the reduction of [S9.2](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-2), the steps of [S9.5](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-5) and the claim map of [S9.3](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s9-3) for protocol W. **Accepted on the Spark on 2026-12-14**, with [the accepted runs](#the-accepted-run), and corrected on the same day by [two readings of its notes](#what-a-reading-of-the-notes-corrected): [the reduction of record](#the-reduction-of-record) is the third, of commit `6c9d9cb`, accepted at commit `0cfc2c4` by the run `i17-spark-ecf8-20261214T182409Z`, and `rebuild.json` names its commit. The page is otherwise as the step was built, when the records were on the Spark alone and [the quick check](#the-quick-check-on-the-spark) was their first reading. The step confirms, corrects or re-bases every number of the draft manuscript of 2026-12-14 from [the dataset that I-16 collected](WS_COLLECTION.md), states the comparisons that the protocol froze and no other, and writes what the person who edits the paper needs in one directory. It launches nothing: no receiver, no sensor and no GPU client.

[The requirement on the manuscript](WS_MANUSCRIPT.md) says what every statement of the draft is and what the step owes it. This page says how the tool pays it.

## Contents

- [What the step builds](#what-the-step-builds)
- [The order on the Spark](#the-order-on-the-spark)
- [The ledger and its verdicts](#the-ledger-and-its-verdicts)
- [How a row is stated](#how-a-row-is-stated)
- [The findings](#the-findings)
- [The records of the tree](#the-records-of-the-tree)
- [The notes for the manuscript](#the-notes-for-the-manuscript)
- [The open items of the draft](#the-open-items-of-the-draft)
- [Decided by the owner on 2026-12-14](#decided-by-the-owner-on-2026-12-14)
- [Left for the owner to confirm](#left-for-the-owner-to-confirm)
- [The published figures and the references](#the-published-figures-and-the-references)
- [The publication of the dataset](#the-publication-of-the-dataset)
- [The quick check on the Spark](#the-quick-check-on-the-spark)
- [The gate](#the-gate)
- [The accepted run](#the-accepted-run)
- [What a reading of the notes corrected](#what-a-reading-of-the-notes-corrected)
- [The second reading, like for like](#the-second-reading-like-for-like)
- [The reduction of record](#the-reduction-of-record)
- [What the reduction states](#what-the-reduction-states)
- [When a reader does not find its record](#when-a-reader-does-not-find-its-record)
- [What a development host could not show](#what-a-development-host-could-not-show)

## What the step builds

Python, records and documents. No native file, no change of an accepted tool, nothing that a deployment of the demonstration runs, and no file that the freeze holds by hash.

| File | What it is |
|---|---|
| `src/ocudu_cuda_isac/evaluation/reduction.py` | What is decided without a file of a host: the outcomes of a window counted once, the inclusive deadline, the area under the curve, the resampling of the protocol over episodes, a paired difference and its decision, the verdict of a number of the ledger by its kind, the validators of the ledger, of the figure plan, of the published figures and of the record of the publication, and the entries that the ledger gives the claim map. Standard library only |
| `scripts/ws_records.py` | The readers of the records of the collection: the index, the rows of scores of every decide step, the conditions of an episode, the records of the stages, the sharing settings of every repetition of a timed unit, and the time marks. A reader that does not find a file or a field names both. It writes nothing |
| `scripts/ws_reduce.py`, with the targets `ws-plan`, `ws-probe`, `ws-slot`, `ws-reduce`, `ws-evidence` and `ws-status` of the Makefile | The tool: `plan`, `probe`, `slot`, `reduce`, `draw`, `notes`, `claims`, `all`, `evidence`, `status` and `publication` |
| `figures/infocom_ws/recipes.py` | One recipe for each of the five tables, for Figure 2 and for the table of what was published. A recipe is handed the reduction and opens no file: the tool refuses a recipe whose source could |
| `experiments/infocom_ws/manuscript/ledger.json` | The ledger of the manuscript, record `ws-manuscript/v1`: 81 entries with the value of every number of the draft and its rounding, and the 8 open items. It holds no verdict |
| `experiments/infocom_ws/manuscript/figure_plan.json` | The figure plan, record `ws-figure-plan/v1`: two figures and five tables, the budget of the manuscript, each with what it shows and the entries it holds, approved before anything is drawn |
| `experiments/infocom_ws/manuscript/published.json` | The published figures, record `ws-published/v1`: each with its source, the day on which it was read there and what that reading found |
| `tests/integration/study_metrics.py` with `configs/integration/study_metrics.json`, `study_metrics_check.json` and `experiments/infocom_ws/gates/i17.json` | The driver of `make check-i17` and of `make accept-i17`. It launches nothing |
| `tests/unit/test_ws_reduction.py`, `tests/unit/test_study_metrics_driver.py`, `tests/unit/ws_reduction_double.py` | The unit gate: 64 cases, on a stand-in collection of the shapes that the writers of the real one leave |

The slot `reduction` of `experiments/infocom_ws/protocol.json` names the reduction by one hash over its four files: the tool, the readers, `reduction.py` and the recipes. Filling it moved no seal: the protocol declared the slot open, and its seal is `bbea9c4d8c3cad00`, tag `ws-protocol-1`, as before. A later change to one of the four files is followed by `make ws-slot` and a commit, before a number is reduced.

## The order on the Spark

The tool holds the order, and each command says what is owed where it refuses.

```bash
git lfs pull                 # the index of the dataset, and no pointer
make check-i17               # the quick check, on the applied patch: every reader on the records of this host, and no count
git commit                   # the patch: the ledger is held by a commit before a count is formed
make ws-reduce               # the reduction, the tables and Figure 2, the notes, the claim map
git add experiments/infocom_ws && git commit -m "I-17: the reduction of record"
make ws-evidence             # all of it again in a clean checkout, compared byte for byte
git add experiments/infocom_ws/manuscript/rebuild.json && git commit -m "I-17: the record of the rebuild"
make accept-i17              # the gate
```

1. **The ledger is committed before a count is formed.** `reduce` refuses a ledger that Git does not hold as it is, and a tree without Git metadata. The commit that holds the ledger is the registration of the draft: its hash is in every record of the reduction.
2. **The reduction is named before a number is reduced.** `reduce` refuses where the slot of the protocol holds another hash than the four files have.
3. **One reduction of record.** `make ws-reduce` takes the resampling of the protocol, 10,000 resamples over episodes from the seed 20261209 at a confidence of 0.95. `--count` lowers it for a rehearsal and is refused without `--into DIR`, which writes every output below a directory and changes nothing of the tree.
4. **What is reduced twice is the same bytes.** No record that `make ws-evidence` compares holds a time, a host or a commit.

**Behind a correction of the reduction the order is run again, from the quick check.** A change of one of the four files that the slot names is followed by `python scripts/ws_reduce.py slot --write`, and a patch that corrects a reader carries the slot. Then, on the Spark:

```bash
make check-i17               # on the applied patch: the readers on the records of this host, and no count
git commit                   # the correction, with the slot that names it
make ws-reduce               # the reduction of record, formed again
git add experiments/infocom_ws && git commit -m "I-17: the reduction of record, behind the correction"
make ws-evidence
git add experiments/infocom_ws/manuscript/rebuild.json && git commit -m "I-17: the record of the rebuild"
make accept-i17
```

The ledger is not written again, and the commit that holds it stays the registration of the draft. The reduction of record is the one whose commit `rebuild.json` names, and the notes are exported from it.

`make ws-reduce` ends with the status 3 where the claim map stays a draft: an entry of the tables of the accepted environment found no run of record under `results/runs`. Every record is written, and the line that it prints names the entries.

## The ledger and its verdicts

The ledger is the draft, number by number. An entry has one or more kinds, and its kind says how its numbers are read.

| Kind | What the step reads | What a number becomes |
|---|---|---|
| `held-out` | The rows of scores of the collection, on held-out trajectories at the threshold that validation froze, with the same row on the validation entries of the collection beside it | `rebased`: the value to write is the held-out one. The reason says whether the validation row of the collection gives the value of the draft, which is the like-for-like check of the figure that the draft printed |
| `timed` | The matrices that the accepted drivers wrote in every repetition of a timed unit | `confirmed` within the rounding of the draft, `corrected` beyond it. The value is the median of three repetitions, with each repetition and its count of samples beside it |
| `acceptance` | The page of the accepted sprint and its run of record | `kept`: a build acceptance is not measured again, and the reason says whether the page states the value |
| `constant` | A configuration, a set or a frozen artifact of the tree | `confirmed` or `corrected` |
| `published` | `published.json` | `confirmed` or `qualified` by what the reading of the publication found |
| `derived` | Arithmetic on numbers of the kinds above | The verdict of what it was derived from |
| `text` | A sentence without a number | `confirmed`, `corrected`, `closed` or `open`, with its reason. The tool reads no prose: a sentence that rests on the rows of another entry, A3 on L3 and Q4 on T2, takes the verdict of that entry and is read again against its rows |

An entry takes the gravest verdict of its numbers, and `open` only where the requirement names the item as the owner's: TD2, TD3 and TD8. The verdicts are a record of their own, `verdicts.json`, so that the ledger that a commit holds before the reduction is never written again. An entry whose reader found no record ends without a verdict and with the file and the field that were not found, and the gate fails on it.

## How a row is stated

- **Sensing quality.** A cell of Tables I to IV is a count of decisions on the held-out entries of its set, at the threshold that was frozen on validation, with its denominator. Beside it stand the alerts on target-absent windows, the area under the curve, the counts by noise level and by clutter state, and an interval resampled over episodes.
- **The test stage O0.** Its column of Table I is stated by the area under the curve, since its count rests on the reading of a tie, and the tables print it so with a footnote.
- **A timed row.** The value of a setting is the lower middle of its three repetitions, so that it is a value that was measured, with the least and the most beside it. Table V(A) is the 99th percentile of the receiver over that of the sensor by the cuSense boundary, with the overlap; Table V(B) is the ratio of the concurrent 99th percentile to that of the tap off.
- **One submission of the sensor.** The sensor's times of a setting hold four marks, and the draft uses two. The time of a window is `cusense_boundary`, from the notification of the last record of a window to the decision of its first submission: the sensor column of Table V(A) and the window figures of entry X11. The time of one submission is `on_device`, from its submission to the completion of its engine: panel (c) of Figure 2 and the entries G2C, A4 and X11, as the accepted drivers of I-05 and of I-11 print it and as the column "One submission" of [the page of I-13](MIG_BRIDGE.md) holds it. The mark `submission` runs on to the decision and is some tens of microseconds longer; the notes print it beside the other, and it is no figure of the draft.
- **A deadline.** An endpoint that names a deadline is stated three times from the same records, at `d_slot`, at `d_period` and at the derived level of its host and cell. No endpoint of the sensing deadline is stated beside the gNB at `demo_20mhz`, where its reader finds no sample, and the notes say so.
- **A constant.** It is read from the file of the tree that holds it, and the entry names the file.

## The findings

`findings.json` holds the 141 comparisons of the frozen protocol, stated 178 times, each with its effect, its interval by seed, its decision and its denominators. Nothing exploratory is in the file.

| Decision | When |
|---|---|
| `difference` or `none` | The rule of the protocol: the interval of the paired difference excludes zero. For the CNN, whose fit does not repeat from its seed, the difference is also larger than the spread of a fit in every seed, with one sign: the spread is the largest difference of the detected share between two fits of one seed on the same arm |
| `descriptive` | The two rows are of two sets, separately calibrated and unpaired (F3 and F10) |
| `described` | A timed family: the distributions are stated side by side, and no policy is ranked |
| `stated by the area under the curve` | The count of a row of the pair rests on ties |
| `blocked` | The released chain refused the configuration, with its message |
| `not formed` | The collection does not hold a row of the pair. The gate fails on it |

## The records of the tree

All under `experiments/infocom_ws/manuscript/`, written by `make ws-reduce` and committed.

| Record | Schema | What it holds |
|---|---|---|
| `metrics.json` | `ws-metrics/v1` | Every number of the ledger with the value of the draft, what the record gives, the validation value and its verdict; the blocks that the recipes read; the sessions; and what was not read |
| `findings.json` | `ws-findings/v1` | The comparisons of the protocol |
| `verdicts.json` | `ws-manuscript-verdicts/v1` | One verdict for every entry, with its reason, what the notes say of it and the files it rests on |
| `binding.json` | `ws-manuscript-binding/v1` | Every file that the reduction opened, by hash, and each file of a unit of the dataset against the line of the index that names it |
| `bound.json` | | The runs and the inputs of every entry, which the claim map binds |
| `figures.json` | `figure/v1` | One record for every recipe: what it read and what it wrote, each by hash |
| `notes.json` | `ws-manuscript-notes/v1` | The hashes of the notes |
| `rebuild.json` | `ws-evidence/v1` | Written by `make ws-evidence`: the commit, and every record above with its hash in the tree and in the clean checkout |

A file is bound by the hash of what a number rests on. That is the whole file for a record, the seal for the protocol, whose open slots are filled behind a reduction that read it (`protocol.json#seal`), and the line for a page of which one line is read: the top-level README, whose head names the repository for entry A7 (`README.md#repository`). The page is edited around that line and stays the input that it was.

`experiments/infocom_ws/claims.json` is bound and frozen by the same command: an entry `ms.<id>` for every entry of the ledger, with its units, its runs and the hash of its inputs, beside the six entries of the tables of the accepted environment. Its hash goes into its slot of the protocol. `results/infocom_ws/w1/reduction/outcomes.jsonl` holds one line for every eligible window of every held-out row and stays on the Spark with the dataset.

## The notes for the manuscript

`results/infocom_ws/w1/manuscript/` is the one directory that leaves the checkout for the person who edits the paper.

| File | How it is used |
|---|---|
| `notes.md` | Read from the top. **What changes in the text** is one table of every number whose verdict is corrected, rebased, qualified or withdrawn, with the value of the draft and the value to write, in the order of the draft. **The sentences, cells and captions to change** is one list, by entry. Behind them every entry has its own section with the draft, the record and the reason, and the last section holds the findings |
| `numbers.tex` | Every number as a macro by its key: `\input{numbers}` once, then `\ws{T1.20.o3.o2}`. A key that the reduction did not form prints in bold with question marks, so that a missing number cannot pass for a value |
| `tables/table_1.tex` to `tables/table_5.tex`, each with a `.csv` | The five tables whole, in the column order of the draft. A table is replaced as a whole and no cell is typed by hand |
| `figure_2.pdf`, `figure_2.tex`, `figure_2.csv` | Figure 2 at 7.16 inches, its caption and every value that it shows |
| `published.tex`, `published.csv` | What was published beside what this study measured. It is no table of the paper: the budget is five |
| `not_claimed.md` | What the paper does not claim |
| `manifest.json` | The commit, the seal, the hash of the ledger and of the index, and every file above by hash |

Figure 1 is the owner's, drawn outside Git, and the notes hold what its caption must agree with.

## The open items of the draft

| Item | Where | Closed by |
|---|---|---|
| TD1 | I | The numbers: this step, entries A1 to A6. The prose of the abstract and of the introduction: the owner |
| TD2 | Footnote 1 | The owner, behind the upload: [the publication of the dataset](#the-publication-of-the-dataset) |
| TD3 | Figure 1 | The owner, outside Git |
| TD4 | III | This step: family F4, the configurations of the released SRS chain, entries Q14 to Q16 |
| TD5 | V | This step: family F12 on the four held-out patterns, entries T4 and L8. The individual ablations of the mask, the time and the state stay unmeasured and stay in the sentence |
| TD6 | Figure 2 | This step: the recipe of Figure 2 |
| TD7 | VI | This step: family F9, entry X15 |
| TD8 | VII | The owner. The notes list every finding and what the collection moves in the sentence on the limits |

## Decided by the owner on 2026-12-14

1. **TD4 is read as the configurations of the released SRS chain**, family F4, and **TD8 as sentences of the conclusion or references**. Both readings of the requirement are confirmed.
2. **The paper does not discuss the state of the Spark in its timed session.** No sentence, caption, table or note for the manuscript says that the timed rows of the Spark were measured on a host that was not quiet, or names the process that was running beside them: it is a light process that does not colour the result. A timed row of the Spark is therefore `confirmed` or `corrected` by its value, and not `qualified`. The records keep what they hold: the session of [the collection](WS_COLLECTION.md) names the state of its host, and the claim map keeps the line among what is not claimed. `not_claimed.md`, which leaves the checkout, leaves it out.
3. **The run of record of I-16** is `i16-spark-ecf8-20261214T144923Z` at commit `fc2478f`.

## Left for the owner to confirm

- **The decision of a chain whose fit is deterministic.** The linear head and the statistics that fit no model repeat exactly, so the rule of the spread of a fit does not apply to them, and their decision is that of the interval alone. `findings.json` says so in each such finding.
- **The form of Figure 2.** Three panels at 7.16 inches. Panels (a) and (b) are the frozen CNN of one allocation under the allocation patterns at both cells, the reference row of F12: (a) its alerts on target-absent windows as a dot with the range of its seeds, on a logarithmic axis where the draft draws bars on a linear one, and (b) its area under the curve with the seeds as points and the line of chance. Panel (c) is the time of one submission of the sensor beside the scheduled gNB of the station at `ota_100mhz` under time slicing, MPS and two instances, as the median and the 99th percentile with the range of the repetitions and the count of samples. The requirement leaves the form free and asks that everything the figure shows today is communicated: `figure_2.csv` is that list, and `figure_plan.json` holds the form as the one thing of the plan that is to be confirmed.
- **The words of the sentence on the model card.** Entry Q17 is `qualified`: the card binds validity to the transforms, the length of the coherent interval, the SVD rank, the bin spacings, the antenna combination, the units and the timing and phase correction. "pilot support" and "normalization" are not its words.

## The published figures and the references

`published.json` holds 13 published figures. Two are statements of the draft: the one-layer row of Table II of the paper on the receiver (entry B7) and the sentence on the model card (entry Q17). The others are those of [the table of the plan](../dev/DEVELOPMENT_INFOCOM_WS.md#measured-and-published) and feed `published.tex`. A published figure is no target, is the input of no grade and enters no finding.

Twelve were read again on 2026-12-14, through a tool that fetches a page and answers questions on it, from the copies that the record names; the examples of the SDK stand as read in the pinned source on 2026-12-09. Table II gave 334.0 and 980.3 us on the CPU and 183.9 and 245.2 us on the GPU for one layer, as the draft prints them. **The owner reads Table II once more against the proof of the paper**, since the reading of this step was not made by eye.

[The reference ledger](../research/REFERENCES.md#references-of-the-workshop-manuscript) holds the 22 references of the draft, each with the sentence that it supports and the day on which it was read, and says for each whether the text, the abstract or only the record under its title was read. Entry R1 counts the rows. Two pages did not answer on 2026-12-14, the repository of the SDK and the page on the radar cross-section, and stand with the day of access that the draft states. The volume and the pages of reference [8] were not read in the issue of its journal.

## The publication of the dataset

[What is published of the dataset](WS_DATASET.md) is packed and uploaded by the owner, by hand. Behind the upload one command writes the record and says the footnote:

```bash
python scripts/ws_reduce.py publication --address https://... --version 1 --licence "CC BY 4.0" \
    --manifest MANIFEST.sha256 --write
```

It writes `experiments/infocom_ws/manuscript/publication.json`, record `ws-publication/v1`, with the hash of the index of this tree, and refuses a record whose hash of the index is another: the footnote would name another dataset than the reduction read. The next `make ws-reduce` binds the footnote in the claim map as the entry `ms.footnote_1`. Until then TD2 stays open and the gate says so in a NOTE line: it is the owner's and holds no acceptance back.

## The quick check on the Spark

`make check-i17` is the first reading of real records. It runs the cases `tree`, `index` and `readers`, forms every block and every comparison at 8 resamples, and states no count of a decision: it says the blocks that were read, the entries that would end with a verdict, the numbers that no record gave and the comparisons that would be formed, each with its file and its reason. `probe.json` in its run directory holds all of it.

It passes where every block is read, every one of the 81 entries would end with a verdict, a record gave every number, and the 141 comparisons would be formed or are blocked by what a run showed. It runs on the applied patch, before its commit: a ledger that no commit holds yet is said in a NOTE line there, and fails the gate. Where it fails, [the next section](#when-a-reader-does-not-find-its-record) says what to send back.

## The gate

`make accept-i17` runs the static guard, the two unit modules and the driver in the mode `reduced`, on a committed tree.

| Case | What it holds |
|---|---|
| `tree` | The ledger, the figure plan and the published figures as the step validates them; the frozen protocol by its seal, with the cell list, the levels, the lists and the four files of the runner at the hashes of the freeze; the reduction named in its slot; the ledger as a commit holds it |
| `index` | The index of the dataset: no pointer, and the bytes and the lines that the summary of the campaign names. Where the owner wrote `publication.json`, its hash of the index against the tree |
| `reduction` | The three records under the ledger, the reduction and the seal of the tree, at the resampling of the protocol; every entry with one verdict and none without a record or a reason; none open but the owner's; 141 comparisons stated 178 times and none that was not formed; every file read below a unit of the dataset at the hash of the index; nothing unread |
| `figures` | A record `figure/v1` for every recipe, of the reduction of the tree; the vector file of the drawn figure; every file of the notes by its hash; the width |
| `claims` | The claim map frozen, with a bound entry for every entry of the ledger; its hash in its slot of the protocol, whose seal holds; the list of what is not claimed |
| `rebuild` | `rebuild.json`: every record formed again in a clean checkout with the same bytes, at this commit or at an earlier one behind which no file that the reduction read, no file of its code or of a configuration and no record of the study has changed |

**The gate holds behind the documents of its acceptance (2026-12-14).** Until the correction of that day the case `rebuild` held the tree to the commit of the rebuild or to the one that adds its record, so a commit of documents behind an acceptance reopened it. It now reads the names that changed between the commit of the rebuild and the tree and fails on a file that the binding holds whole, on a file below `src/`, `scripts/`, `figures/` or `configs/`, and on a record below `experiments/infocom_ws/` other than `rebuild.json` and the README of that directory. A page that no number rests on changes behind it, and the line says how many did.

The unit modules of the gate are `tests/unit/test_ws_reduction.py` and `tests/unit/test_study_metrics_driver.py`, 74 cases since the second correction, 56 and 18, beside the 11 of the plan documents.

The gate launched nothing, so it holds no host and deploys nothing. Both suites are owed once when the step ends W6, `make test` and `make test-demo`, by the owner and in no gate.

## The accepted run

`make accept-i17` passed on `spark-ecf8` on 2026-12-14 at 16:37 UTC, at commit `fd5ff5d`, run `i17-spark-ecf8-20261214T163721Z`: 34 PASS, 13 NOTE and no FAIL in the summary of the gate, 75 unit cases of three modules with none skipped, 6 of 6 cases and 23 of 23 checks. It launched nothing and ran neither suite. The acts of the step on the host, each made once and with no patch between them:

| Act | Run or commit | What it left |
|---|---|---|
| `make check-i17` at 16:32 UTC, on the applied patch | `i17-check-spark-ecf8-20261214T163224Z`, on commit `7acb856` | 22 PASS, 14 NOTE, one SKIP and no FAIL; 3 of 3 cases and 11 of 11 checks. The first reading of the collection: all 16 blocks read, 884 rows of scores of 21 decide steps in 1,019 files; every one of the 81 entries would end with a verdict; a record gave each of the 518 numbers; each of the 141 comparisons would be formed or is blocked by what a run showed. It stated no count |
| The commit of the patch | `f2278d4` | The ledger held by a commit, `553ffde1aef5f020`, before a count on a held-out entry was formed |
| `make ws-reduce` | `3f4b2d6`, nine files | `metrics.json`, `a3eea4ebd42f5b9a`, at 10,000 resamples of the seed 20261209, with the findings, the verdicts and the binding; 467,592 outcome lines on the host; 14 files of the recipes, and the notes. The claim map frozen with 87 entries bound, `9533241cc02e0720` in its slot, under the seal `bbea9c4d8c3cad00` |
| `make ws-evidence` | `fd5ff5d` | Every record formed again in a clean checkout of `3f4b2d6` with the same bytes: `metrics.json`, `findings.json`, `verdicts.json`, `binding.json`, `figures.json`, `notes.json` and `claims.json` |
| `make accept-i17` at 16:37 UTC | `i17-spark-ecf8-20261214T163721Z`, at `fd5ff5d` | ACCEPTED |

What the gate read of the reduction:

- **The verdicts.** 81 entries of the ledger, each with one verdict and with a record or a reason: 20 confirmed, 23 corrected, 16 rebased, 18 kept, one qualified, one closed, two open and none withdrawn. The two open entries are G1, Figure 1, and C1, the sentences of the conclusion. Of the eight open items of the draft five are closed, TD1 in its numbers and TD4 to TD7, and three stay the owner's: TD2, TD3 and TD8.
- **The comparisons.** 141 of 141 of the frozen record and no other, stated 178 times. The table of the findings holds 157 rows, one for each scope of a comparison, and a row that names a deadline is stated at each of its deadlines, which gives the 178. By the decision of a row: 88 none, 22 a difference, 15 descriptive, 24 described, 6 blocked by what a run showed and 2 stated by the area under the curve.
- **The binding.** 1,019 files read. 919 lie below a unit of the dataset, and each has the hash that the index names; 5 records of stages and summaries are read and are no line of it; no record that a reader asked for went unread.
- **The held-out rows.** 482 rows of scores on held-out entries at the thresholds that validation froze, 24 of them stated by their area under the curve, as the summary of the collection counted them.
- **The figures and the notes.** Eight records `figure/v1`, one for each of the seven items of the plan and one for the table of what was published, each of the reduction of the tree. Figure 2 is 7.16 inches wide, with its vector file beside its data and its caption, and every file of the notes has the hash of its record.

Three things that [a development host could not show](#what-a-development-host-could-not-show) are shown by it. Every reader met its record: the stand-in collection had been written from the source of the tools that wrote the collection, and the host changed no reader for a file or a field. The rebuild holds on a host with the large file store, where the clean checkout holds the pointer of the index. And the reduction of record takes under three minutes on 90.17 GB of records, since it opens a thousand small files and the index.

**It is not the reduction of record of the paper.** The gate passed on it, and a reading of its notes then found two readers that formed another number than the draft states: the next section. The reduction was formed again behind that correction, by [the order above](#the-order-on-the-spark), and the gate passed on it once more.

**The run behind the first correction.** `make accept-i17` passed again on 2026-12-14 at 17:25 UTC, at commit `7abb2db`, run `i17-spark-ecf8-20261214T172548Z`: 34 PASS, 13 NOTE and no FAIL, 81 unit cases of three modules with none skipped, 6 of 6 cases and 23 of 23 checks. The quick check before it, run `i17-check-spark-ecf8-20261214T172145Z` on the applied patch, passed with 3 of 3 cases and 12 of 12 checks, and it was the first contact of the corrected reader with the records of the station: a record gave each of the 518 numbers. The correction and the reduction are one commit, `122651e`, of 24 files, since the commit of the patch alone was not made; the ledger was held by its commit `f2278d4` as before, the slot named the files of the reduction, `7f147a8e8ee59501`, and the rebuild in a clean checkout of `122651e` gave the same bytes for the seven records. `metrics.json` is `1ff27e9e7ef29acb` and the claim map `2d1b811d1bfc3199`.

| What the first correction moved | The draft | The first reduction | The second reduction |
|---|---|---|---|
| One submission with two instances, median and 99th percentile | 160 and 170 us | 194.2 and 207.0 us | 161.4 and 170.0 us |
| One submission under MPS | 162 and 334 us | 193.9 and 356.8 us | 161.5 and 322.5 us |
| One submission under time slicing | 358 and 764 us | 397.8 and 795.5 us | 357.5 and 763.5 us |
| The 99th percentile with two instances over the three loads, entry X11 | 170 to 172 us | 207.0 to 208.6 us | 169.9 to 172.3 us |
| The executed sharing settings, and those with overlap | 46 and 27 | 33 and 19 | 46 and 27 |

The time to the decision stands beside each of the first three in the notes and repeats the first reduction to the digit, as it must. The verdicts of the second reduction are 22 confirmed, 21 corrected, 16 rebased, 18 kept, one qualified, one closed and two open, and the comparisons are those of the first. Of the 297 numbers that the first notes asked the text to change, ten have another value or another print in the second, the ten of this correction, and seven left the table because the record now gives the value of the draft; no count on a held-out entry moved. **A second reading of those notes found three more rows**: [the section behind the next](#the-second-reading-like-for-like).

## What a reading of the notes corrected

The notes of the accepted run were read on 2026-12-14, number by number, against the draft and against the accepted page of the step that first measured each value. No case of the gate makes that reading. The gate holds that a number was formed from the files that the index names, under the ledger, the reduction and the seal of the tree, and that it is formed again with the same bytes. It does not hold that a reader formed the number that the draft means, and two had not.

1. **One submission of the sensor on the station: entries G2C, A4 and X11, and panel (c) of Figure 2.** The reader took the mark `submission` of the sensor's times, from a submission to its decision. The draft states the mark `on_device`, from a submission to the completion of its engine, which [a row is now stated by](#how-a-row-is-stated). The accepted run gave 194.2 and 207.0 us in the median and at the 99th percentile with two instances, 193.9 and 356.8 us under MPS and 397.8 and 795.5 us under time slicing, where the draft states 160 and 170, 162 and 334, and 358 and 764. All six stand 23 to 40 us above the draft, while the 99th percentile of a window by the cuSense boundary, 212.9, 260.0 and 467.1 us, lies by the 219, 238 and 464 us of I-13. A like distance under three policies is a second quantity and no effect of a policy: it is the time between the completion of the engine and the decision. The reader now states `on_device`, and the notes print the time to the decision beside it.
2. **The executed sharing settings: entries A5 and X5, and the caption of Table V.** The reader merged the settings of the two hosts by their names, and 13 names are those of a setting on each host. It counted 33 settings, and 19 with overlap. The Spark holds 22 executed settings and the station 24, the 46 of the draft, and the reader now counts each host its own.
3. **Four faults of print, none of a value.** A range with a negative end was joined by the dash of TeX, which took the minus of its second end, `-59.56---58.77`; it is joined by a word. The column of the draft was printed at the places of the measured form and lost what the draft prints, 1.484 ms as 1.5 and 0.010 to 0.012 dB as 0.0 to 0.0; a value of the draft is printed at the places of its own rounding, and the measured value beside it at no fewer. A denominator stood behind values that are no count, an area under the curve of 2,304; it stands behind a count alone. And three entries of the tables of the accepted environment named their run of record by the index of its step, so the notes said that a run `i10` is not on the host; they are bound to their runs by name. The ledger is unchanged: it was committed before a count was formed and is never written again.
4. **Lines of the notes in words.** Five lines printed a record as the interpreter prints it, and the line that tallies the findings set 157 decisions beside 178 statements without saying that a row which names a deadline is stated at each.
5. **Two things for the commits behind an acceptance.** The top-level README was bound by the hash of the whole file for the one line that entry A7 reads, so every later paragraph of it would have been a change of the reduction; [it is bound by that line](#the-records-of-the-tree). And the case `rebuild` held the tree to the commit of the rebuild: [it now holds the files that the reduction rests on](#the-gate), and the documents of an acceptance follow their gate.

**What moves, and what does not.** No reader of the dataset was changed. Every count on a held-out entry is formed from the same files by the same code, and the resampling repeats from its seed, as the rebuild showed. What moves is the entries G2C, A4 and X11 with panel (c) of Figure 2, the entries A5 and X5 with the caption of Table V, the print of the notes, and with them the hash of every record and of the claim map. The four files that the slot of the protocol names have changed, so the slot holds a new hash under the same seal, and nothing of those five entries is taken from the notes of the accepted run. Where the corrected reader does not give the figures of the draft within what three repetitions allow, the notes hold both marks side by side, and the next reading starts there and changes nothing on a guess.

**Why no unit case found it.** The stand-in collection gave both marks a value, and the case of the reader held what the reader formed. A case of a timed entry now states the value by the definition of the page that first measured it: one case for the mark, one for two hosts that hold settings of one name, one for each fault of print, and one for a run of record that is named by its step. [Rule 56](../dev/TESTING.md) is what the step leaves the twin.

## The second reading, like for like

The first reading went through the timed entries. The second, on the notes of the second reduction, took the check that the notes themselves offer. A row of sensing quality is stated on held-out entries, and beside it the notes hold the same row on the validation entries of the collection, which is the figure of the draft formed again. Where that value is not the value of the draft, either the estimate that the receiver executed moved a few decisions between two replays, or the reader formed another row than the draft states. Of 158 such numbers 143 are the value of the draft. Ten of the other fifteen are its rounding or a movement of one decision or of one arm. Five are of two rows that the draft does not state, the first and the third below. The same pass took every corrected number that lies far from the draft and every confirmed number that does not lie near it, and found the second.

1. **The SRS row of Table II, entry T2.** The reader took the head of 8 occasions at the target of its entry: 447 and 499 of 512 validation windows with 5 alerts, where the draft prints 454 and 506 with 17. The draft's row is the same head at the common target, as [the page of I-08.5](SRS_BASELINE.md) states both, and the common target is the alert allowance of every other row of the table. The reader now takes the common target, the comparisons of family F3 with it, and the notes say the row at the target of the entry beside it.
2. **The fitted gain and its phase, entry Q2.** The reader formed the distance between the factors of the two stages, 0.001 dB, where the draft states the best complex factor of either stage against the reference, 0.010 to 0.012 dB with a phase under 0.004 degrees, as [the page of I-06.5](DOMAIN_MATRIX.md) holds it. The first notes printed that value as 0.00, which hid it; the print that the first correction gave the column showed it. The phase was confirmed as a bound by a number that was not the one meant.
3. **The share of positions within 1 m, entry Q12.** The reader took nine of the fifteen diagonal models of a cell, the stages O1 to O3, and gave 26.65 to 38.54 percent on validation entries for the 24 to 39 of the draft. The lower end of the draft is of the stage O0, and the page counts the model of the deployed support of O3 as well. The reader now takes the fifteen.

**The notes carry the list themselves.** Behind the table of what changes, `notes.md` now holds the section "Like for like": how many numbers have a validation value that is the value of the draft at its rounding, and every other one with the draft, the validation value and the held-out value side by side. It is the reading that no gate makes, set before the person who writes a number into the text. A unit case holds it, and one case each holds the three rows by the definition of the page that first measured them.

**What moves, and what does not.** The SRS row of Table II at both cells with the comparisons of F3 that name it, the two numbers of entry Q2 and the range of entry Q12, with the hash of every record and of the claim map. Nothing else: no other reader was changed. The files that the slot names have changed again, so the order on the Spark is run once more, and the reduction of record of the paper is that third one. Until its gate has passed, nothing of those three is taken from the notes.

**Not resolved by a reading, and left as measured.** Table V(A) on the staged harness under time slicing: the receiver's 99th percentile is 264.1 and 504.0 us at first-x1 and first-x4 for the 559.0 and 808.0 us of the single launches of the draft, and no release is skipped where the draft counts three. The same reader gives the receiver's 99th percentile on the gNB within 8 percent of the draft at each of its twelve settings, the ratios of the station on the same harness repeat, and the three repetitions are in `metrics.json`: the rows are read there before the sentence on the skipped releases is written.

## The reduction of record

`make accept-i17` passed a third time at commit `0cfc2c4`, run `i17-spark-ecf8-20261214T182409Z`: 34 PASS, 13 NOTE and no FAIL, 85 unit cases, 6 of 6 cases and 23 of 23 checks, on the reduction of commit `6c9d9cb`, which `rebuild.json` names. The quick check before it, run `i17-check-spark-ecf8-20261214T182047Z` on the applied patch, passed with 3 of 3 cases and 12 of 12 checks: the three corrected readers met the records of the Spark, and a record gave each of the 518 numbers. The commits: `eeb33c1` the second correction with its documents, `6c9d9cb` the reduction, `0cfc2c4` the record of the rebuild, which gave the same bytes for the seven records in a clean checkout of `6c9d9cb`. The slot of the protocol names the reduction by `2c2ded5c2e9890b3` and the claim map by `32c78c0a03442934`, under the seal `bbea9c4d8c3cad00`. The verdicts are 22 confirmed, 21 corrected, 16 rebased, 18 kept, one qualified, one closed and two open, and the comparisons are those of both earlier reductions.

| What the second correction moved | The draft | The second reduction | The reduction of record |
|---|---|---|---|
| Table II, SRS at `demo_20mhz`: detections, on validation entries | 454 | 447 | 454 |
| Table II, SRS at `ota_100mhz`: detections, on validation entries | 506 | 499 | 506 |
| The same row on held-out entries, detections of 256 | | 234 and 254 | 238 and 255 |
| The same row on held-out entries, alerts of 256 | | 6 and 4 | 14 and 17 |
| Entry Q2, the fitted gain | 0.010 to 0.012 dB | 0.001 dB | 0.010 to 0.012 dB |
| Entry Q2, the phase | under 0.004 degrees | 0.0002 degrees, of another quantity | 0.0016 degrees |
| Entry Q12, within 1 m on validation entries | 24 to 39 percent | 26.65 to 38.54 | 24.31 to 38.54 |
| Entry Q12, within 1 m on held-out entries | | 21.18 to 36.11 | 20.66 to 36.11 |

Of the 290 numbers that the second notes asked the text to change, these five rows have another value in the third, and the fitted gain left the table because the record gives the value of the draft. Nothing else moved, and one submission of the sensor and the 46 settings stand as the second reduction gave them.

**Like for like, as the notes of record state it.** 149 of 158 validation values are the value of the draft at its rounding. The nine others: the alerts of the SRS row, 20 at each cell where the draft prints 17, the allowance of the common target against a count of the draft; the area of the delay ratio at `demo_20mhz`, 0.9998 for 0.9997; 15 arms for 16 in entry Q11; and the alerts of the temporal model, 46 to 47 for 46, in five numbers of entries L4 and T4, two of which print as 46 and are listed because a range over seeds stands for one value of the draft. Each is a decision or two of an estimate that the receiver executed or of a count at its allowance, and none is a row that the draft does not state.

**It is what the manuscript is written from.** `results/infocom_ws/w1/manuscript` of the Spark as `make ws-reduce` left it at `6c9d9cb`: `notes.md`, `numbers.tex`, the five tables and Figure 2. The notes of the two earlier reductions were written over by it. Table V is replaced whole by `tables/table_5.tex`, with the staged harness under time slicing as the three repetitions measured it, by the owner's word of 2026-12-14. `make accept-i17` holds at a later commit for as long as no file that the reduction read, no file of its code or of a configuration and no record of the study has changed.

## What the reduction states

In short, for a reader of the plan. The notes are the authority, `results/infocom_ws/w1/manuscript/notes.md`, with the value of the draft, the value to write and the like-for-like value on validation entries for every number. Nothing below is of an entry that either correction moves, and every value below is the same in all three reductions. A count of sensing quality is of held-out trajectories at the threshold that validation froze, and the draft stated it on validation entries, with twice the windows.

| Where | The draft | The reduction |
|---|---|---|
| Table I at `demo_20mhz`: the CNN trained and scored on the executed estimate | 1,119 | 563 of 576 |
| The same CNN scored on the pilot least squares | 346 | 177 of 576 |
| The CNN of the pilot least squares scored on the executed estimate | 1,134 | 565 of 576 |
| Table I at `ota_100mhz`: the CNN of the executed estimate scored on the pilot least squares | 965 | 483 of 576 |
| Table III(B), the energy with one template, at the two cells | 177 and 319 | 79 and 154 of 576 |
| Table III(B), the nearest energy with three templates | 1,040 and 1,140 | 522 and 576 of 576 |
| Table III(B), the delay ratio with three templates | 1,150 and 1,152 | 575 and 576 of 576 |
| Table III(B), the CNN over its seeds | 1,103 to 1,120 and 1,146 to 1,152 | 562 to 567 and 567 to 576 of 576 |
| Entry Q14, the two SRS chains at 160 ms | 128 of 128 at both cells, and 127 and 128 of 128 for the released chain | 64 of 64 for both chains at both cells |
| Entry Q15, at 20 MHz, 10 dB and 80 ms | 81 of 84 against 57 of 84 | 42 of 42 against 32 of 42 |
| Entry L5, what the context changes by seed, in points | -8.31, -2.30 and -3.32 at 20 MHz; +0.17, +0.04 and -0.85 at 100 MHz | -10.20, -2.26 and -3.65; -0.74, -0.22 and -1.04 |
| Entry L2, the decodes under the allocation patterns | 354,816 | 455,616 |
| Entry X4, the native core alone, median and 99th percentile | 129.9 and 160.7 us; 234.6 and 257.2 us | 129.6 and 137.9 us; 245.1 and 256.3 us, with 3,456 of 3,456 decisions as the reference at each cell |
| Entry X8, the staged harness under time slicing | three of 384 releases skipped, 11,517 decoded | none of 384 skipped, 11,520 of 11,520 decoded |
| Entry X9, what time slicing costs the receiver on the station at first-x4 | 23.4 and 30.2 percent on the gNB, 2.971 times on the staged harness; MPS within 2.3 and two instances within 1.8 percent | 22.29 and 29.59 percent, 2.998 times; within 1.95 and 1.37 percent |
| Entry X10, the receiver on the station at 100 MHz and first-x4 under time slicing, with capture only and concurrent | 1,247 and 1,617 us | 1,246.0 and 1,615.1 us |

Three things stand out for the text. **The context states no difference.** None of the 20 comparisons of family F12 is decided as a difference, and at `ota_100mhz` two of the three seeds change their sign against the draft. **The scoring across the receivers is formed**, entry X15, which closes the open item TD7. **Table V(A) moved most on the staged harness under time slicing**, where the receiver's 99th percentile is 264.1 and 504.0 us at first-x1 and first-x4 for the 559.0 and 808.0 us of the single launches of the draft; each is the middle of three repetitions, and the repetitions are in `metrics.json`.

The findings by family: F1, eight none and two by the area under the curve; F2, three none and one difference, the ideal estimate against the executed one at `demo_20mhz`; F3, fourteen descriptive; F4, three none, six blocked and one difference; F5 to F8 and F11, 24 described; F9, four none; F10, one descriptive; F12, twenty none; F13, nine differences and 27 none; F14, eleven differences and 23 none.

## When a reader does not find its record

The readers were written from the source of the tools that wrote the collection, and no development host held a record to try them on. A record of the Spark that is not what the source of its writer promised is named and guessed at nowhere:

- a block that was not read prints `probe: block <name>: not read: <file> holds no field <path>`, or `<file> is not there`;
- an entry that it serves ends without a verdict, with the same reason, and the rest of the ledger is still reduced, so that one run names everything;
- a comparison that was not formed prints its identifier and the row that the collection does not hold.

What to send back is `summary.txt` of the run of `make check-i17` and `study_metrics/probe.json` beside it. Where a line names a file, the first 40 lines of that file settle the shape. Nothing of a reader is changed on a guess, and a reader that changes is followed by `make ws-slot`.

## What a development host could not show

- No record of the collection was read: every reader ran on the stand-in collection of the unit gate alone. The quick check is the first reading.
- The six entries of the tables of the accepted environment are bound to runs of record under `results/runs`, which the Spark holds. Where one is not there, the claim map stays a draft and the tool names it.
- Several figures of build acceptances of the draft are not stated in a page of the tree as the draft prints them: the acceptance reader says for each whether its page states it, and the entry stays `kept` either way. The notes list them.
- `make ws-evidence` was run on repositories without the large file store. The tool asks Git not to fill the clean checkout from the store, so that checkout holds the pointer of the index, and the tool puts the index of the tree in its place after it has compared the hash that the pointer names. A unit case holds that step on a stand-in checkout; the Spark is the first host on which the store is there.
- The time of the reduction of record on 90 GB of records is not known. The tool reads about a thousand small files and the index, and resamples in the standard library: the stand-in collection takes 14 seconds.
