# The dataset of protocol W as it is published

Written on 2026-12-14 with the acceptance of [I-16](../dev/DEVELOPMENT_INFOCOM_WS.md#i-16). The manuscript says that its dataset is posted to Kaggle, and its first footnote waits for the address. The collection is complete and stays whole on the Spark. This page says what there is, what is proposed to be published of it, and the commands that pack, verify and upload it. **No command of the tree uploads anything, and what is published, under which licence and when, is the owner's to decide.** The commands below are run by hand, on the Spark, from the top of the checkout, and change no file of it.

## Contents

- [What the hosts hold](#what-the-hosts-hold)
- [What is proposed](#what-is-proposed)
- [Before the upload](#before-the-upload)
- [Pack](#pack)
- [Verify](#verify)
- [Upload](#upload)
- [Behind the upload](#behind-the-upload)
- [The research sets](#the-research-sets)

## What the hosts hold

Three bodies of data, each of another kind.

| Body | Where | Size | What it is |
|---|---|---|---|
| The records of the dataset list | `results/infocom_ws/w1/hosts/spark-ecf8/units/<unit>/job/`, by `dataset_index.jsonl` | 631,516 files, 90.17 GB | Every record that the thirteen units of the dataset declare, each with its unit, set, group, cell, source, stage, receiver, pattern and kind, its bytes and its SHA-256. [By unit and by kind](WS_COLLECTION.md#the-accepted-run) |
| The timed sessions | `units/<unit>/attempts/` of the three timed units of the Spark with its `sessions/`, and the copied directory of the station, `hosts/ai-ran-foundry/` | The station: 243,842 files, 11.82 GB, with its own record of hashes, `files.json`. The Spark: read by `du` before packing | Every raw record and time mark of the three repetitions, the matrices of the drivers, and the state of each host at the start and at the end of its session |
| The research sets | `data/episodes/ws_<kind>_<cell>/` | 292.13 GB in six sets | The stored channels and the noise that every replay starts from, with the group `reserve`, which nothing has read |

A job directory holds more than its unit declares: fixtures, logs and the launches that were set aside. Those are in no index, so the directories on the Spark weigh more than the index counts.

## What is proposed

One dataset for the paper, in three tiers that a reader can take apart, and the research sets beside it as a later and separate decision.

| Tier | Archives | About | Why |
|---|---|---|---|
| The evidence | `dataset_index.jsonl`, `campaign.jsonl`, `campaign_summary.json`, `protocol.tar`, and of every unit its files of scores, which are inside the archive of the unit | Under 1 GB outside the archives of the units | Every row of sensing quality of the paper is reduced from the 905 files of scores, 113 MB. With the index and the frozen protocol a reader forms every table again and launches nothing |
| The records | One archive for each of the thirteen units, `unit-<unit>.tar`, with the paths of the index, and a list of hashes beside each | 90.17 GB | What the scores were formed from: the observation archives of every stage and receiver, the sample sets, the occasion records and the traces of the SDK |
| The timed sessions | `timed-spark-ecf8.tar`, `timed-ai-ran-foundry.tar` and `srs-launches-set-aside.tar` | 11.82 GB for the station, and the Spark beside it | The rows of F5 to F8 and of F11, with the state of each host, and the four launches of [the SRS finding](WS_COLLECTION.md#the-srs-launches-that-made-no-estimator) |

That is a little over 100 GB in about twenty files. The files are archives because Kaggle is not built for 631,516 small files, and an archive of a unit keeps the paths that the index names.

**What can be left out to make it smaller.** The sample sets of histories of the two context units are 36.8 GB and are formed by the frozen code from the observation archives of the same units. Without them the dataset is about 65 GB, and the index says which lines are absent. That is a decision of the owner, and the page of the dataset states it.

## Before the upload

1. **The limit of Kaggle, read on the day.** Its documentation of datasets states the largest size of one dataset and how much may be private. It was not readable from the host on which this page was written, and the figure that is remembered, 200 GB for a dataset, is confirmed there before the first archive is packed. Under a smaller limit the tiers above are two datasets, the records apart from the rest.
2. **The licence.** Of the records, by the owner and the laboratory. Three things enter it. The stored channels come from Sionna RT. The records hold estimates and decisions that the pinned receivers and the released SDK computed, and no source of either: that is checked on the listing of an archive before the upload, with `tar -tf`. And the traces and results documents of the released SRS chain are the output of the SDK run unmodified.
3. **What a record names.** Paths below the home directories of two accounts, the names of both hosts, and, in the host state of every session of the Spark, the path of the program of another project of the laboratory that held the GPU. Nothing of it is a secret of this study. Whether the other project minds its path in a public record is asked before the upload, and not behind it.
4. **The account and its token.** The upload runs under one Kaggle account, whose name is part of the address that the footnote prints. The token of its API lies in `~/.kaggle/kaggle.json` with mode 600, in no checkout.
5. **Space.** The archives are a second copy: 110 GB free outside the checkout. An untracked file in the tree stops a gate.

## Pack

On the Spark, from the top of the checkout. Nothing is compressed: the records are binary and the time goes to reading them.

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

The first step must print 631,516 files and 90.17 GB in its last line, the counts of [the accepted run](WS_COLLECTION.md#the-accepted-run). The second fails by name where a file of the index is not on the host. The index that is read is the one on the host, which has the bytes of the one in the tree, `3964057cf779184d`.

## Verify

One archive is unpacked into an empty directory and held to its list of hashes, and the manifest is read once more. The smallest unit takes seconds, and the largest, `context-100`, some minutes.

```bash
C=$(mktemp -d)
tar -xf "$P/unit-controls-20.tar" -C "$C"
( cd "$C" && sha256sum --quiet -c "$P/unit-controls-20.sha256" ) && echo "controls-20 verified"
rm -rf "$C"
( cd "$P" && sha256sum --quiet -c MANIFEST.sha256 ) && echo "manifest verified"
sha256sum "$P/dataset_index.jsonl"       # 3964057cf779184d93148c926b6f6d7d69a20d523870c4568fe26047a8e50ac4
```

A reader of the dataset does the same: unpack an archive anywhere, and `sha256sum -c unit-<unit>.sha256` in that directory.

## Upload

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

## Behind the upload

1. **The footnote.** The address of the dataset, `https://www.kaggle.com/datasets/ACCOUNT/SLUG`, is the first footnote of the manuscript. A DOI, where the owner asks Kaggle for one on the page of a public dataset, stands beside it.
2. **The record.** The owner writes `experiments/infocom_ws/manuscript/publication.json`, record `ws-publication/v1`, by hand: the address, the version, the date, the licence, the hash of the index, and every line of `MANIFEST.sha256`. [The reduction of I-17](WS_MANUSCRIPT.md#the-open-items-of-the-draft) binds the footnote to it in the claim map and checks the hash of the index against the tree. Until it is there the open item of the footnote stays open.
3. **The copy.** `$P` may be removed once the dataset reads as ready and one archive was downloaded and verified. The records on the Spark stay.

## The research sets

The six sets are 292.13 GB and are no part of the proposal above. They are what a second laboratory needs to run a receiver of its own on the same scenes, and nothing that the tables of the paper are formed from. Where the owner publishes them, they are datasets of their own, since no single one holds them under the limit that is remembered:

| Dataset | Sets | GB |
|---|---|---|
| The cell `demo_20mhz` | `ws_pusch_20`, `ws_srs_20`, `ws_sources_20` | 12.08, 10.21 and 23.69: 45.98 |
| The cell `ota_100mhz`, PUSCH and SRS | `ws_pusch_100`, `ws_srs_100` | 64.67 and 54.67: 119.34 |
| The cell `ota_100mhz`, the further sources | `ws_sources_100` | 126.80 |

Each set is one archive, `tar -cf "$P2/<set>.tar" data/episodes/<set>`, with its manifest inside, whose hash [the page of the sets](RESEARCH_SETS.md) states. Two things are decided first. The group `reserve` of every set is the one that a second version of the protocol would be graded on, and it is published with the rest or held back until the paper is final. And the upload is three times that of the records, so it does not wait in front of the submission.
