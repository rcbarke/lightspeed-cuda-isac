# The dataset of protocol W as it is published

**For a reader of the dataset.** [What was published](#what-was-published) holds the seven datasets with their addresses and sizes, and [how Kaggle serves the archives](#how-kaggle-serves-the-archives) the layout of a download and the check of a unit against its list of hashes. [Reproducing the study](../REPRODUCING.md#3-get-the-data) says how a download is put where the tools of this repository read it. The rest of this page preserves the original protocol W version 1 publication record and identifies the later review-addendum archives.

Written on 2026-12-14 with the acceptance of [I-16](../dev/DEVELOPMENT_INFOCOM_WS.md#i-16), and amended the same day with what the owner then packed and uploaded. The manuscript says that its dataset is posted to Kaggle, and its first footnote prints the address. The collection is complete and stays whole on the Spark. This page says what there is, what was published of it, and the commands that packed and verified it. **No command of the tree uploads anything, and what is published, under which licence and when, is the owner's to decide.** The commands below were run by hand, on the Spark, from the top of the checkout, and change no file of it. They are run on the Spark and on no other host: the station holds its own two timed sessions and nothing else of the collection.

**Original publication, 2026-12-14.** Four datasets below one Kaggle account, each uploaded through the web page of Kaggle from a directory of archives. The three subsequent review-addendum datasets are also listed below; the original publication record and its commands are unchanged. [What was published](#what-was-published) states each with its size, [the frozen models](#the-frozen-models) and [the research sets](#the-research-sets) are the two additions to the proposal of the morning, and [how Kaggle serves the archives](#how-kaggle-serves-the-archives) says what a reader finds, which is not what was uploaded.

## Contents

- [What the hosts hold](#what-the-hosts-hold)
- [What was published](#what-was-published)
- [What is proposed](#what-is-proposed)
- [Before the upload](#before-the-upload)
- [Pack](#pack)
- [The frozen models](#the-frozen-models)
- [Verify](#verify)
- [Upload](#upload)
- [How Kaggle serves the archives](#how-kaggle-serves-the-archives)
- [Behind the upload](#behind-the-upload)
- [The research sets](#the-research-sets)

## What the hosts hold

The four bodies of data of the original protocol W version 1 publication.

| Body | Where | Size | What it is |
|---|---|---|---|
| The records of the dataset list | `results/infocom_ws/w1/hosts/spark-ecf8/units/<unit>/job/`, by `dataset_index.jsonl` | 631,516 files, 90.17 GB | Every record that the thirteen units of the dataset declare, each with its unit, set, group, cell, source, stage, receiver, pattern and kind, its bytes and its SHA-256. [By unit and by kind](WS_COLLECTION.md#the-accepted-run) |
| The timed sessions | `units/<unit>/attempts/` of the three timed units of the Spark with its `sessions/`, and the copied directory of the station, `hosts/ai-ran-foundry/` | The station: 243,842 files, 11.82 GB, with its own record of hashes, `files.json`. The Spark, by `du` on 2026-12-14: `spark-gnb` 8.9 GiB, `spark-runtime` 18 GiB, `spark-staged-20` 1.2 GiB, `sessions/` 264 KiB | Every raw record and time mark of the three repetitions, the matrices of the drivers, and the state of each host at the start and at the end of its session |
| The research sets | `data/episodes/ws_<kind>_<cell>/` | 292.13 GB in six sets | The stored channels and noise that every original protocol W version 1 replay starts from, with the group `reserve`, which nothing read in that protocol |
| The frozen models | The kept jobs of the build steps, `results/runs/i06-*`, `i07-*`, `i08-*`, `i09-*` and `i14-*`, by [the lists](../../experiments/infocom_ws/campaign/lists.json) | 70 GB in seven directories, of which the models are 305 MB | What the units of the dataset decided with. The index holds none of it: a unit of the dataset fits nothing, and the protocol holds each model by hash |

A job directory holds more than its unit declares: fixtures, logs and the launches that were set aside. Those are in no index, so the directories on the Spark weigh more than the index counts.

## What was published

Seven datasets of the account `rcbarke`: four from the original publication and three from the review addendum. [The collection of the study on Kaggle](https://www.kaggle.com/work/collections/19845607).

| Dataset | Address | Archives and contents | Size |
|---|---|---|---|
| The records of protocol W version 1, with the timed sessions and the study's self-trained CNN/CNN–GRU models and other frozen sensing artifacts | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-protocol-1-publish> | Thirteen archives of units with a list of hashes each, `models.tar` with `models.sha256`, `timed-spark-ecf8.tar`, `timed-ai-ran-foundry.tar`, `srs-launches-set-aside.tar`, `protocol.tar`, `campaign.jsonl`, `campaign_summary.json`, `dataset_index.jsonl` and `MANIFEST.sha256` | 124 GiB of archives by `du`. Kaggle states version 1 at 131.03 GB |
| The research sets of the cell `demo_20mhz` | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-research-cfrs-20-mhz> | `ws_pusch_20.tar`, `ws_srs_20.tar`, `ws_sources_20.tar`, `set-manifests.sha256`, `MANIFEST.sha256` | 43 GiB |
| The research sets of the cell `ota_100mhz`, PUSCH and SRS | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-research-cfrs-100-mhz-pusch-srs> | `ws_pusch_100.tar`, `ws_srs_100.tar`, `set-manifests.sha256`, `MANIFEST.sha256` | 112 GiB |
| The research set of the cell `ota_100mhz`, the further sources | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-research-cfrs-100-mhz-misc> | `ws_sources_100.tar`, `set-manifests.sha256`, `MANIFEST.sha256` | 119 GiB |
| Neural ISAC: evaluations of NVIDIA's learned components | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-neural-isac> | Eight I-18–I-20 record archives, 143,501 indexed files, `records.index.jsonl`, fit records, receiver and SDK traces, scores, map diagnostics, frozen study and reduction | 59.23 GB indexed |
| The dedicated SRS SDK research set, training and validation | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-cfrs-100-mhz-srs-sdk-tv> | `ws_srs_sdk_100` archives grouped by trajectory: 10 training and 64 validation matched pairs | 159.69 GB indexed |
| The dedicated SRS SDK research set, held-out | <https://www.kaggle.com/datasets/rcbarke/lightspeed-isac-ws-cfrs-100-mhz-srs-sdk-held-out> | `ws_srs_sdk_100` archives grouped by held-out trajectory: 32 matched pairs | 69.05 GB indexed |

The first four sizes are the original publication's packed archive sizes and reported first-dataset total. The three addendum sizes are decimal GB of indexed payloads (`experiments/infocom_ws/addendum/dataset/indexes.json` and `set.index.jsonl`), before archive overhead, not Kaggle's displayed totals. The two SRS SDK split sizes exclude the two reserve pairs. The seven datasets account for over 710 GB of data and models.

The first footnote of the manuscript prints the address of the original protocol W version 1 dataset, and the descriptions link all seven datasets. Each page carries a description, a subtitle and its provenance. One notebook reads the first dataset in place, from the index to one file of scores and one model: <https://www.kaggle.com/code/rcbarke/lightspeed-protocol-1-walkthrough>. The slug of the first dataset ends in `publish` because Kaggle formed it from the name of the directory that was uploaded: the title of a dataset can be changed on its page, and its address is the one that it was created with.

**Relationship to the manuscript.** Protocol W version 1 supplies the original receiver-stage, sensing, allocation, receiver-portability and GPU-sharing results and the study's own trained CNN and CNN–GRU detector evaluations. The separate review addendum supplies the evaluations of NVIDIA's [AI Tukey filter](https://docs.nvidia.com/aerial/framework/latest/tutorials/generated/ai_tukey_filter_training_tutorial.html) (four experimental fits of its tutorial architecture trained by the study team) and [released NeuralMTI v0.1.0 checkpoint](https://huggingface.co/nvidia/aerial-isac-neural-mti) (evaluated without retraining). The AI Tukey comparison reuses the original 100 MHz PUSCH channels; NeuralMTI uses the new `sdk_100mhz` cell at 3.62499 GHz and 400 SRS occasions/s. The addendum was frozen separately under seal `89e612844232472d`; the original protocol seal and archives remain unchanged. The subsequent I-21 detector controls are documented in [the repository](../../experiments/infocom_ws/controls/README.md), outside the frozen I-18–I-20 record index. See [the addendum](WS_ADDENDUM.md) for its comparisons, reduction and packing procedure.

**The name of the project on this page.** The addresses hold it, and the owner allowed it here on 2026-12-14, as an exception to the rule that keeps it in the first line of the top-level README. It stands in the addresses of this section and nowhere else on the page.

**Decided by the owner with the upload.** Nothing of the index was left out: the sample sets of histories are in. The frozen models were added. The research sets were published the same day, whole, with the group `reserve`. **Not stated on this page**, because the owner has not said it here: the licence of each dataset, and whether each is public.

## What is proposed

The proposal of the morning of 2026-12-14, as it was written before the upload. One dataset for the paper, in three tiers that a reader can take apart, and the research sets beside it as a later and separate decision.

| Tier | Archives | About | Why |
|---|---|---|---|
| The evidence | `dataset_index.jsonl`, `campaign.jsonl`, `campaign_summary.json`, `protocol.tar`, and of every unit its files of scores, which are inside the archive of the unit | Under 1 GB outside the archives of the units | Every row of sensing quality of the paper is reduced from the 905 files of scores, 113 MB. With the index and the frozen protocol a reader forms every table again and launches nothing |
| The records | One archive for each of the thirteen units, `unit-<unit>.tar`, with the paths of the index, and a list of hashes beside each | 90.17 GB | What the scores were formed from: the observation archives of every stage and receiver, the sample sets, the occasion records and the traces of the SDK |
| The timed sessions | `timed-spark-ecf8.tar`, `timed-ai-ran-foundry.tar` and `srs-launches-set-aside.tar` | 11.82 GB for the station, and the Spark beside it | The rows of F5 to F8 and of F11, with the state of each host, and the four launches of [the SRS finding](WS_COLLECTION.md#the-srs-launches-that-made-no-estimator) |

That was estimated as a little over 100 GB in about twenty files, before the timed units of the Spark were weighed. They are 28 GiB, and with the models the archives are 124 GiB. The files are archives because Kaggle is not built for 631,516 small files, and an archive of a unit keeps the paths that the index names. [Kaggle unpacks them all the same](#how-kaggle-serves-the-archives).

**What can be left out to make it smaller.** The sample sets of histories of the two context units are 36.8 GB and are formed by the frozen code from the observation archives of the same units. Without them the dataset is about 65 GB, and the index says which lines are absent. That is a decision of the owner, and the page of the dataset states it. They were not left out.

## Before the upload

1. **The limit of Kaggle, read on the day.** Its documentation of datasets states the largest size of one dataset and how much may be private. It was not readable from the host on which this page was written, and the figure that is remembered, 200 GB for a dataset, is confirmed there before the first archive is packed. Under a smaller limit the tiers above are two datasets, the records apart from the rest.
2. **The licence.** Of the records, by the owner and the laboratory. Three things enter it. The stored channels come from Sionna RT. The records hold estimates and decisions that the pinned receivers and the released SDK computed, and no source of either: that is checked on the listing of an archive before the upload, with `tar -tf`. And the traces and results documents of the released SRS chain are the output of the SDK run unmodified.
3. **What a record names.** Paths below the home directories of two accounts, the names of both hosts, and, in the host state of every session of the Spark, the path of the program of another project of the laboratory that held the GPU. Nothing of it is a secret of this study. Whether the other project minds its path in a public record is asked before the upload, and not behind it.
4. **The account and its token.** The upload runs under one Kaggle account, whose name is part of the address that the footnote prints. The token of its API lies in `~/.kaggle/kaggle.json` with mode 600, in no checkout.
5. **Space.** The archives are a second copy: 124 GiB for the records, the timed sessions and the models, and 274 GiB more for the six research sets, outside the checkout. The Spark had 2.0 TB free. An untracked file in the tree stops a gate.

## Pack

On the Spark, from the top of the checkout. Nothing is compressed: the records are binary and the time goes to reading them. The line of `du` is the first check that the host is the Spark: on the station it finds the directory of the station and neither `sessions/` nor a unit of the Spark.

```bash
W=results/infocom_ws/w1
H=$W/hosts
P=$HOME/ws-protocol-1-publish            # outside the checkout
mkdir -p "$P"

# what the timed sessions weigh, before anything is packed
du -sh $H/ai-ran-foundry $H/spark-ecf8/sessions $H/spark-ecf8/units/spark-*

# 1. for each unit of the dataset: the list of its files and of their hashes, from the index
python3 - "$P" <<'EOF'
import collections, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
rows = collections.defaultdict(list)
with open("results/infocom_ws/w1/dataset_index.jsonl") as index:
    for line in index:
        row = json.loads(line)
        rows[row["unit"]].append(row)
total = 0
for unit, found in sorted(rows.items()):
    (out / f"unit-{unit}.files").write_text("".join(row["file"] + "\n" for row in found))
    (out / f"unit-{unit}.sha256").write_text("".join(f"{row['sha256']}  {row['file']}\n" for row in found))
    size = sum(row["bytes"] for row in found)
    total += size
    print(f"{unit:16s} {len(found):7d} files {size / 1e9:8.2f} GB")
print(f"{'all':16s} {sum(map(len, rows.values())):7d} files {total / 1e9:8.2f} GB")
EOF

# 2. one archive for each unit, with the paths of the index
for f in "$P"/unit-*.files; do
  u=$(basename "$f" .files)
  tar -cf "$P/$u.tar" --files-from="$f" && echo "$u packed"
done
rm "$P"/unit-*.files

# 3. the timed sessions of both hosts, and the SRS launches that were set aside
tar -cf "$P/timed-spark-ecf8.tar" $H/spark-ecf8/campaign.jsonl $H/spark-ecf8/sessions $H/spark-ecf8/units/spark-*
tar -cf "$P/timed-ai-ran-foundry.tar" $H/ai-ran-foundry
tar -cf "$P/srs-launches-set-aside.tar" $H/spark-ecf8/units/srs-*/job/*/launches

# 4. the records that say what all of it is
tar -cf "$P/protocol.tar" $W/protocol
cp $W/campaign.jsonl $W/dataset_index.jsonl experiments/infocom_ws/campaign_summary.json "$P"/

# 5. every file of the upload by hash
( cd "$P" && sha256sum *.tar *.jsonl *.json > MANIFEST.sha256 && du -ch *.tar | tail -1 )
```

The first step must print 631,516 files and 90.17 GB in its last line, the counts of [the accepted run](WS_COLLECTION.md#the-accepted-run). The second fails by name where a file of the index is not on the host. The index that is read is the one on the host, which has the bytes of the one in the tree, `3964057cf779184d`. On 2026-12-14 the first step printed those counts, the thirteen archives were packed with no file missing, and the last line of the fifth step was 124 GiB with [the archive of the models](#the-frozen-models) among them.

## The frozen models

Added on 2026-12-14 between the third and the fifth step, so that the manifest of the fifth holds it. The seven kept jobs are 70 GB, and almost all of it is what they were trained on: the stored channels and the observation archives, which the frozen code forms again from the research sets. A model is a directory of fixed files. One of the cuSense-like chain or of the chain with a history is `model.json`, `weights.f32`, `template.c64` and `template.count.u4`, and a linear head is `head.json` and `weights.f32`. The archive takes those files from every directory that holds a `weights.f32`, the two ONNX exports, the record of each job and its registries. It leaves out the TensorRT engines, which are built for one device.

```bash
# 3b. the frozen models of the kept jobs, with the records that name them
K="results/runs/i06-matrix-dc4bc8fc82e64f67 results/runs/i06-controls-971867f556664d11 \
   results/runs/i07-sources-a95a203c08afbed5 results/runs/i08-baseline-04dd661ae1d3a2a9 \
   results/runs/i08-sweep-b8532c5ac60ddad0 results/runs/i09-sources-5a0b0d8f883e1c94 \
   results/runs/i14-context-a4f9efc71553cedb"
{
  find $K -name weights.f32 -printf '%h\n' | while read -r d; do
    for n in model.json head.json weights.f32 template.c64 template.count.u4; do
      [ -f "$d/$n" ] && echo "$d/$n"
    done
  done
  find $K \( -name model.onnx -o -name registry.json -o -name model_registry.json \)
  for d in $K; do echo "$d/job.json"; done
} | sort -u > "$P/models.files"
wc -l < "$P/models.files"; du -ch $(cat "$P/models.files") | tail -1
xargs -a "$P/models.files" sha256sum > "$P/models.sha256"
tar -cf "$P/models.tar" --files-from="$P/models.files" && rm "$P/models.files" && echo "models packed"

# every weights hash that the protocol pins must be among them
python3 - "$P/models.sha256" <<'EOF'
import re, sys
have = {line.split()[0] for line in open(sys.argv[1]) if line.split()[1].endswith("weights.f32")}
want = set(re.findall(r'"weights_sha256": "([0-9a-f]{64})"', open("experiments/infocom_ws/protocol.json").read()))
print(f"protocol pins {len(want)} weights, archive holds {len(have)}, missing {len(want - have)}")
for h in sorted(want - have): print("  missing", h)
EOF
```

It printed 316 files and 305 MB, and `protocol pins 14 weights, archive holds 90, missing 0`. The archive holds every fit of the kept jobs, each seed, arm and head, and the protocol names fourteen of them by the hash of their weights. The others are named by the registries and the job records, which are in the archive. The check reads `weights_sha256` alone: the hash of an artifact is the hash of its manifest over its parts, and the reader of the tree forms it when it opens a model.

## Verify

One archive is unpacked into an empty directory and held to its list of hashes, and the manifest is read once more. The smallest unit takes seconds, and the largest, `context-100`, some minutes.

```bash
C=$(mktemp -d)
tar -xf "$P/unit-controls-20.tar" -C "$C"
( cd "$C" && sha256sum --quiet -c "$P/unit-controls-20.sha256" ) && echo "controls-20 verified"
rm -rf "$C"
( cd "$P" && sha256sum --quiet -c MANIFEST.sha256 ) && echo "manifest verified"
sha256sum "$P/dataset_index.jsonl"       # 3964057cf779184d93148c926b6f6d7d69a20d523870c4568fe26047a8e50ac4

C=$(mktemp -d)
tar -xf "$P/models.tar" -C "$C"
( cd "$C" && sha256sum --quiet -c "$P/models.sha256" ) && echo "models verified"
rm -rf "$C"
```

All four lines were read on 2026-12-14: `controls-20 verified`, `manifest verified`, the hash of the index, and `models verified`. A reader of the dataset holds a unit to its list [in the directory that Kaggle made of it](#how-kaggle-serves-the-archives).

## Upload

**As it was done on 2026-12-14:** through the web page of Kaggle, each dataset from its directory of archives, and the tool below was not used. The tool is the way that outlives a browser, and it sets the slug, which the web page forms from the name of the directory.

With the command-line tool of Kaggle, in a session that outlives a login, `tmux` or `nohup`: a hundred gigabytes take hours.

```bash
pip install --upgrade kaggle
kaggle datasets init -p "$P"                 # writes dataset-metadata.json
```

`dataset-metadata.json` is then edited by hand: the title, the id as `ACCOUNT/SLUG`, and the licence by one of the names that Kaggle's page on the metadata lists. Kaggle bounds the length of a title and of a slug, and its tool says where one is outside. The files lie flat in one directory, since the tool leaves out subdirectories unless it is told otherwise.

```bash
kaggle datasets create -p "$P"               # private. With -u it is public at once
kaggle datasets status ACCOUNT/SLUG          # until it says that the dataset is ready
```

It is created private, read once on its page, and made public by the owner when the manuscript is submitted, or before. A later change is a new version, and the address stays:

```bash
kaggle datasets version -p "$P" -m "what changed, in one sentence"
```

**The text of its page**, which the owner writes, states at least: protocol W version 1 with the seal `bbea9c4d8c3cad00` and the tag `ws-protocol-1`; the address and the commit of the repository; the two hosts and the dates of the collection; the hash of the index; what each archive holds; how an archive is verified; that the timed session of the Spark ran on a host that was not quiet; that the rows of the second receiver carry the label `functional`; and what was left out.

## How Kaggle serves the archives

Kaggle unpacked every archive of the upload. A reader finds no `.tar`: each is a directory of its name at the top of the dataset, with the paths of the archive below it, and the small files lie beside them as they were uploaded.

| Uploaded | A reader finds |
|---|---|
| `unit-<unit>.tar` | `unit-<unit>/results/infocom_ws/w1/hosts/spark-ecf8/units/<unit>/job/...`, which is `unit-<unit>/` and the path of a line of the index |
| `models.tar` | `models/results/runs/<kept job>/...` |
| `timed-spark-ecf8.tar`, `timed-ai-ran-foundry.tar`, `srs-launches-set-aside.tar`, `protocol.tar` | A directory of each name, with `results/infocom_ws/w1/...` below it |
| `<set>.tar` of a research set | `<set>/data/episodes/<set>/manifest.json` and `<set>/data/episodes/<set>/episodes/<episode_id>/`. The top level was seen on the dataset of the records and is taken to hold for the three datasets of the sets, whose pages were not read for this |

Three things follow.

1. **The reason for the archives is gone on Kaggle and not at the upload.** The page of the first dataset lists the record files in directories. What the archives kept is the paths of the index, and those hold.
2. **`MANIFEST.sha256` names files that a reader does not have.** Its lines for the archives are the hashes of what was uploaded, and they are what [the record of the publication](#behind-the-upload) holds. A reader checks a unit, or the models, from inside its directory, against the list that lies one level up:

```bash
cd unit-controls-20 && sha256sum --quiet -c ../unit-controls-20.sha256 && echo verified
cd ../models && sha256sum --quiet -c ../models.sha256 && echo verified
```

3. **A research set is checked by its own manifest.** `set-manifests.sha256` holds the hash of each `manifest.json`, and a set manifest holds the hash and the size of every array of every episode.

Neither check was run on a copy that was downloaded from Kaggle. It is the one step of [the copy](#behind-the-upload) below that is owed.

## Behind the upload

1. **The footnote.** The address of the dataset, `https://www.kaggle.com/datasets/ACCOUNT/SLUG`, is the first footnote of the manuscript: the draft of 2026-12-14 prints that of the first dataset of [the table](#what-was-published). A DOI, where the owner asks Kaggle for one on the page of a public dataset, stands beside it.
2. **The record.** The owner writes `experiments/infocom_ws/manuscript/publication.json`, record `ws-publication/v1`, by hand: the address, the version, the date, the licence, the hash of the index, and every line of `MANIFEST.sha256`, with the addresses of the three datasets of the research sets and the lines of their manifests beside them. It is not written yet. [The reduction of I-17](WS_MANUSCRIPT.md#the-open-items-of-the-draft) binds the footnote to it in the claim map and checks the hash of the index against the tree. Until it is there the open item of the footnote stays open.
3. **The copy.** `$P`, and `$R` of the research sets, may be removed once each dataset reads as ready and one directory of it was downloaded and verified. The records and the sets on the Spark stay. On 2026-12-14 both directories were still on the Spark.

## The research sets

The six sets are 292.13 GB and were no part of the proposal above. They are what a second laboratory needs to run a receiver of its own on the same scenes, and nothing that the tables of the paper are formed from. They are datasets of their own, since no single one holds them under the limit that is remembered. **The owner published them on 2026-12-14, in the three datasets of this table, whole.**

| Dataset | Sets | GB | Packed, by `du` |
|---|---|---|---|
| The cell `demo_20mhz` | `ws_pusch_20`, `ws_srs_20`, `ws_sources_20` | 12.08, 10.21 and 23.69: 45.98 | 43 GiB |
| The cell `ota_100mhz`, PUSCH and SRS | `ws_pusch_100`, `ws_srs_100` | 64.67 and 54.67: 119.34 | 112 GiB |
| The cell `ota_100mhz`, the further sources | `ws_sources_100` | 126.80 | 119 GiB |

Each set is one archive with its manifest inside, whose hash [the page of the sets](RESEARCH_SETS.md#accepted-run) states, and each dataset is one directory, since a directory is what is uploaded.

```bash
df -h $HOME                                  # a second copy of 292 GB
R=$HOME/ws-research-sets
mkdir -p $R/demo-20mhz $R/ota-100mhz-pusch-srs $R/ota-100mhz-sources

pack() {                                     # pack <directory> <set>...
  d=$1; shift
  for s in "$@"; do
    tar -cf "$d/$s.tar" data/episodes/$s && echo "$s packed"
    sha256sum data/episodes/$s/manifest.json >> "$d/set-manifests.sha256"
  done
  ( cd "$d" && sha256sum *.tar > MANIFEST.sha256 && du -ch *.tar | tail -1 )
}

pack $R/demo-20mhz            ws_pusch_20 ws_srs_20 ws_sources_20
pack $R/ota-100mhz-pusch-srs  ws_pusch_100 ws_srs_100
pack $R/ota-100mhz-sources    ws_sources_100

cat $R/*/set-manifests.sha256                # the six hashes of the accepted run of I-03

# the files of the six archives, and those that are no file of an episode
for t in $R/*/*.tar; do tar -tf "$t" | grep -vc '/$'; done | paste -sd+ | bc
for t in $R/*/*.tar; do tar -tf "$t" | grep -v '/$' | grep -v '^data/episodes/[^/]*/episodes/'; done
```

On 2026-12-14 the six hashes were those of the accepted run of I-03, value for value. The archives hold 9,206 files: the 9,200 that the gate of I-03 hashed, four of each of the 2,300 pairs, and the manifest of each of the six sets, which the last line lists and nothing else.

Two things were decided with the upload. The group `reserve` of every set is the one that a second version of the protocol would be graded on: it was published with the rest, so a later version states what it is graded on in the knowledge that those entries are public. And the upload is three times that of the records: it ran the same day, beside that of the records.

**The six further sources**, where a page of a dataset names them: `ssb`, `pdcch_dmrs`, `pdsch_dmrs`, `csi_rs`, `prs` and `pucch_dmrs`, on the slots 0, 1, 2, 3, 4 and 8 of 32 TDD periods. A set holds the channel and the noise on the whole grid of each traced slot and no reference signal: the step that stages a source writes it.
