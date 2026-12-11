# KPI stream and live page

The demonstration shows its radio, sensing and system KPIs on one browser page. The page reads a derived stream. The run's raw records remain the evidence, and no gate grades from the page. Tickets: [S4.4 `kpi_stream` and S4.5 `live_gui`](../dev/DEVELOPMENT_DEMO.md#phase-s4). The stream is built with S4.4 and its contract is [the KPI stream of a deployment](KPI_STREAM.md): the record as it is written, the kinds of a value, the faults of a feed, the counts and the gate. The page and its server are built with S4.5 and their contract is [the live page of a deployment](LIVE_GUI.md): what the page shows, the frame it is sent, the server, the screens and the gate. This page keeps the catalog and the rules of the page.

## Data path

| Step | Process | Reads | Writes |
|---|---|---|---|
| 1 | Receiver and sensor (the two MPS clients) of each visit | Episodes, grants | `radio.jsonl`, `events.jsonl`, `decisions.jsonl`, and the live file of the sensor |
| 2 | Aggregator, `python -m ocudu_cuda_isac.telemetry` | Those files of every visit of one deployment, host samplers | `kpi.jsonl` of the deployment |
| 3 | Server, `scripts/serve_gui.py` | `kpi.jsonl` | Server-sent events on localhost |
| 4 | Page, `gui/index.html` | The event stream | The screen |

The receiver and sensor never write to the aggregator, the server or the page. They only append to their own files, so a stalled page cannot slow a radio job.

```sh
python -m ocudu_cuda_isac.telemetry --run-dir results/runs/<run-id>      # a deployment starts it by itself
python -m ocudu_cuda_isac.telemetry --run-dir results/runs/<run-id> --verify
python scripts/serve_gui.py --live results/runs/<run-id>      # during a run
python scripts/serve_gui.py --replay results/runs/<run-id>    # afterwards, recorded pace
python scripts/serve_gui.py --fixture                         # S0.3 smoke outputs, before S2 exists
```

The two commands of the aggregator are built with S4.4: a deployment of `scripts/run_demo.py` starts its aggregator by itself, and `--verify`, `--replay` and `--read` read a finished deployment without hardware. [Run it](KPI_STREAM.md#run-it) The commands of the server are built with S4.5: a deployment starts its page server with `--gui on`, and `--replay` and `--fixture` serve the page without hardware. [Show the page](LIVE_GUI.md#show-the-page)

**What exists (S4.1 and S4.2).** The three file names of the table are the names of this contract. A launch of `scripts/run_m1.py` writes them as follows: `radio.jsonl` is `native/radio/radio.jsonl`; `events.jsonl` stands for the releases of `native/pacing/releases.jsonl`, the lead-in of `native/pacing/lead_in.jsonl` and the accounts of the two rings, `native/ring/publications.jsonl` and `native/estimate/captures.jsonl` with their `ring.json`; and `decisions.jsonl` is `sensor/decisions.jsonl` of the cuSense-like branch and `delay-doppler/decisions.jsonl` of the reference branch. The tools of the timed path write these files when a launch ends, `pilot_ls` after its drain and `sense_host` when it exits, so that no write lies in a timed loop. `sense_host --live FILE` appends each decision after its publication time. The counts that the stream must equal, by name, are those of the accepted scorecard. [Paced clients under MPS](MPS_PACING.md) | [the scorecard](DEMO_SCORECARD.md)

**Operations (decided 2026-11-29, built with S4.4).** The demonstration is deployed in two operations on one list of scenarios: `continuous`, the default, which loops, and `test`, which runs every scenario once. The stream and the page follow a deployment and not one run: where this page says a run, it means a deployment, and a KPI of the catalog is that of a visit of a scenario. One aggregator serves both operations. Every record carries `operation`, `loop`, `scenario` with its position, the visit and its `phase`, and every value its kind: `live`, sampled in the window; `visit`, reduced when a visit has ended and shown with that visit and its age; `off`, a stream that the scenario in effect does not produce, shown from the newest visit that produced it. In `continuous` every record holds a value for the radio and for every sensing branch from the first visit that produced it on, through every transition and every wrap, and `stale` is kept for what was not planned. In `test` the stream ends with one record of the phase `ended` that holds the verdict of every scenario. The check `kpi` of a visit compares the counts of the stream with its scorecard and passes or fails. On the accepted Sprint 4.3 run a visit lasts 11.1 s at most and its scorecard exists 0.3 s after its processes have ended; the transition into a visit with a receiver takes 7.0 to 9.4 s; the live file holds one line per scored window, 320 for a concurrent visit, and the 137 to 138 decisions of a sensor that was killed, which has no decision file. Two visits of one scenario agree on the counts that the schedule fixes and not on their decisions, so a visit is compared with its own scorecard. [The stream](KPI_STREAM.md) | [the deployment](CUSENSE-LIKE_DEMO.md#a-visit) | [what the accepted run measured](CUSENSE-LIKE_DEMO.md#what-the-accepted-run-measured) | [cards](../dev/DEVELOPMENT_DEMO.md#phase-s4)

## Rules that protect the measurement

1. The aggregator and the server hold no CUDA context. They are neither MPS clients nor GPU compute processes. GPU figures come from the driver's reporting interface.
2. Both run outside the PHY CPU set (5 to 9 and 15 to 19 on the Spark).
3. Both open the run directory read-only, apart from `kpi.jsonl`.
4. The page is one static file. It fetches nothing from outside the host, so it works on an isolated lab network.
5. The server binds to localhost. View it from a second machine through an SSH tunnel. A browser on the Spark adds graphics clients to the GB10, so the manifest records page attachment and viewer location, and S4.5 measures the page-off, remote and local arms.
6. Truth appears only in the evaluator view, which reads the offline join after the decisions are logged.
7. A sampler that is unavailable reports `null` with a reason. A producer that stops makes its panel `stale`. Neither is shown as zero. In a deployment the end of a visit and the start of the next are planned and are no stop: a value that is held from a finished visit names its visit and its age and is drawn as held. [When the feed is stale](KPI_STREAM.md#when-the-feed-is-stale)

## The `kpi/v1` record

One JSON object per line, one line per aggregation window (0.5 s by default). The table names the groups; the fields of each as S4.4 writes them are in [the record](KPI_STREAM.md#the-record-kpiv1).

| Field | Content |
|---|---|
| `schema`, `run_id`, `seq`, `t_host_ns`, `window_s` | Identity, order and the host-clock end of the window |
| `state`, `source`, `stale` | `live`, `stale` or `replay`; whether the stream followed its deployment or was derived afterwards; and the faults of the feed in this window |
| `operation`, `loop`, `phase`, `scenario`, `visit`, `in_flight`, `next` | Where the deployment is: `starting`, `running`, `transition` or `ended` |
| `axes` | The resolved registry entries, the list, the bounds and the settings of the feed, sent once in the first record |
| `radio` | The radio KPIs below as one value of the newest visit that produced them |
| `sensing` | One value per sensing branch, and `live`: the decisions of the visit in flight with the latest score and decision |
| `system` | Host and GPU samples, each a `live` value, and the ring accounts |
| `visits`, `scenarios`, `feed` | The tally of the deployment, a row per scenario, and the faults and largest figures of the feed |
| `reduced`, `visit_ended` | The integer counts of a visit, once, and its verdict with the counts of its loop and of the deployment, once |
| `maps` | Optional delay-Doppler map, location map and receiver-estimate magnitude, each downsampled to at most 64 by 64 values, at most twice per second. Not built with S4.4, and the page of S4.5 draws none |
| `evaluator` | Present with the evaluator view on, for finished visits only: presence by label, position error, and the counts that need the truth |
| `ended` | Last record only: the verdict of every scenario, the counts, the feed beside its bounds and the cost of the aggregator |

Quantiles use the nearest-rank rule and always carry their sample count. The counts of a visit must equal the S4.2 scorecard of that visit, and the counts since the start the sum of the scorecards: the scorecard states them as flat integer names under `counts` of each card, `evaluation/recount.py` reduces the same names from the raw files, and the stream reduces them a third time with code of its own. [The second reduction](DEMO_SCORECARD.md#the-second-reduction) | [counts of the stream](KPI_STREAM.md#counts)

## KPI catalog

| Panel | KPI | Definition | Source |
|---|---|---|---|
| Header | Run, commit, profile, arm | Run ID, parent commit, radio profile, `dsp-only`, `ai-only` or `concurrent` | Manifest |
| Header | Model and threshold | Artifact hash, the frozen threshold, and the sensing runtime with its engine backend | Manifest |
| Header | Service levels | The calibrated radio allowance and sensing deadlines, their calibration run and the proposals they replaced | `slo_calibration.json` |
| Radio | CRC pass | Transport blocks with a true CRC pass over scheduled blocks | `radio.jsonl` |
| Radio | Payload match | Decoded bytes equal to the known transmitted bytes, and the mismatch count | `radio.jsonl` |
| Radio | Receiver goodput | Unique correct payload bits per wall second, with the time base stated | `radio.jsonl` |
| Radio | PUSCH service time | p50, p95 and p99 with count, per backend | `radio.jsonl` |
| Radio | Allowance misses | Jobs that finished after scheduled release plus the configured allowance, with skipped releases and unfinished jobs included. The deadline is inclusive (S4.1, S4.2) | `radio.jsonl`, `events.jsonl` |
| Radio | Cold start | The decodes of the lead-in of each receiver process: no release, no radio record and no sample of another KPI (S4.1) | `events.jsonl` |
| Radio | Resident fraction | Measured frames on the GPU-resident path | `radio.jsonl` |
| Receiver estimate | Estimate magnitude | The CUDA receiver's own estimate (O3) on each RX across the allocated subcarriers, latest slot, with the observer's pilots overlaid | `events.jsonl` |
| Receiver estimate | Parity with the observer | NMSE between O3 and the observer's pilot LS (O2) on the pilot support, per window | `events.jsonl` |
| Sensing | Presence score | Latest score against the frozen threshold, and the decision | `decisions.jsonl` |
| Sensing | Timely, late, dropped, missing | Counts over eligible opportunities | `decisions.jsonl`, `events.jsonl` |
| Sensing | Sensing latency | First contributing sample to publication: acquisition, post-window time and their sum, against the calibrated deadline (S4.6). Through the clock map `release_is_slot_end`, so it needs the release of the slot as well (S4.2) | `decisions.jsonl`, `events.jsonl` |
| Sensing | Native latency | The cuSense-like branch in the native core: last notification to decision, which is cuSense's boundary, and end to end, with the engine backend named and the same pipeline on the reference runtime beside it | `decisions.jsonl` |
| Sensing | Delay-Doppler map | Power over the declared grid with the strongest cell in ns of excess bistatic delay and signed Hz | `decisions.jsonl` |
| Sensing | Location map | The cuSense-like grid, with its peak in metres | `decisions.jsonl` |
| Sensing | Detections and false alarms | Shown only in the evaluator view, with denominators | Offline join |
| System | MPS clients | Attached client count and PIDs | Host sampler |
| System | GPU | Utilization, memory in use, power and temperature | Host sampler |
| System | Observer ring | Depth, credits, drops and the copy time | `events.jsonl` |
| System | Inference time | p50 and p99 of the sensor's device time, with count | `decisions.jsonl` |
| System | PHY CPU load | Load on the PHY CPU set | Host sampler |
| Timeline | Score, service time and drops | The last 60 s, with arm changes and overload marked | `kpi.jsonl` |

**Where the stream of S4.4 holds a KPI.** `visit`: CRC pass, payload match, goodput, PUSCH service time, allowance misses, cold start and resident fraction under `radio`; timely, late, dropped and missing, the sensing latency with its parts, the native latency by the cuSense boundary and the inference time under `sensing.<branch>`; drops and what became of a record after its publication under `system.ring`. `live`: the presence score with its decision and the cuSense boundary of the visit in flight under `sensing.live`, and the MPS clients, the GPU and the PHY CPU load under `system`. Evaluator view: detections and false alarms. Not in the stream: the estimate magnitude, the parity with the observer, the two maps and the copy time of the ring. The header comes from `axes` and the timeline from the records themselves.

**What the page of S4.5 shows of the catalog.** Every row whose KPI the stream holds: the radio panel, the sensing panel with a card per branch and the decisions of the visit in flight, the system panel and the timeline. The header comes from `axes` of the first record: it shows the service levels with the status that the profile declares, `proposed` until S4.6, and no commit and no calibration run, which the stream does not carry. The panel of the receiver estimate shows the account of the estimate ring and says that the magnitude, the parity and the two maps are not drawn. Two parts of the page are not rows of this catalog and are made of values that the stream holds: the latency of one sensing window split by owner (air time, RAN, ISAC and what is not split), and the path of one observation with the directory of this repository that holds the code of each stage. The page prints `n/a` for a value that nothing has measured before the first visit, and never after it. [What the page shows](LIVE_GUI.md#what-the-page-shows)

Three tiles at the top summarize the page for a first-time viewer: the radio is decoding correctly, the sensing decision and its latency against the deadline, and the change in PUSCH service time between the DSP-only and the concurrent arm.

## What the page is not

It is a view of one deployment. It does not grade a gate, compute a confidence interval or replace the scorecard. A screenshot is evidence only together with the recorded stream that reproduces it and the raw records that reproduce the stream.
