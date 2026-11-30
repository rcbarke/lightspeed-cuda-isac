# KPI stream and live page

The demonstration shows its radio, sensing and system KPIs on one browser page. The page reads a derived stream. The run's raw records remain the evidence, and no gate grades from the page. Tickets: [S4.4 `kpi_stream` and S4.5 `live_gui`](../dev/DEVELOPMENT.md#phase-s4).

## Data path

| Step | Process | Reads | Writes |
|---|---|---|---|
| 1 | Receiver and sensor (the two MPS clients) | Episodes, grants | `radio.jsonl`, `events.jsonl`, `decisions.jsonl` |
| 2 | Aggregator, `python -m ocudu_cuda_isac.telemetry` | Those three files, host samplers | `kpi.jsonl` |
| 3 | Server, `scripts/serve_gui.py` | `kpi.jsonl` | Server-sent events on localhost |
| 4 | Page, `gui/index.html` | The event stream | The screen |

The receiver and sensor never write to the aggregator, the server or the page. They only append to their own files, so a stalled page cannot slow a radio job.

```sh
python -m ocudu_cuda_isac.telemetry --run-dir results/runs/<run-id>
python scripts/serve_gui.py --live results/runs/<run-id>      # during a run
python scripts/serve_gui.py --replay results/runs/<run-id>    # afterwards, recorded pace
python scripts/serve_gui.py --fixture                         # S0.3 smoke outputs, before S2 exists
```

These commands are build contracts of S4.4 and S4.5 and become runnable when those patches land.

**What exists (S4.1 and S4.2).** The three file names of the table are the names of this contract. A launch of `scripts/run_m1.py` writes them as follows: `radio.jsonl` is `native/radio/radio.jsonl`; `events.jsonl` stands for the releases of `native/pacing/releases.jsonl`, the lead-in of `native/pacing/lead_in.jsonl` and the accounts of the two rings, `native/ring/publications.jsonl` and `native/estimate/captures.jsonl` with their `ring.json`; and `decisions.jsonl` is `sensor/decisions.jsonl` of the cuSense-like branch and `delay-doppler/decisions.jsonl` of the reference branch. The tools of the timed path write these files when a launch ends, `pilot_ls` after its drain and `sense_host` when it exits, so that no write lies in a timed loop. `sense_host --live FILE` appends each decision after its publication time. The counts that the stream must equal, by name, are those of the accepted scorecard. [Paced clients under MPS](MPS_PACING.md) | [the scorecard](DEMO_SCORECARD.md)

**Operations (decided 2026-11-29).** The demonstration is deployed in two operations on one list of scenarios: `continuous`, the default, which loops, and `test`, which runs every scenario once. The stream and the page follow a deployment and not one run, and in `continuous` they always show measurements. What a record carries for that, and how a value that is held from a finished visit is told from a stale one, is specified in the cards of S4.4 and S4.5. Those cards govern where this page says a run, and S4.4 brings this page in line when it is built. The deployment that the stream follows is built and accepted with S4.3: its directory, the files of a visit and the live file of the sensor are in the [deployment contract](ADVISOR_DEMO.md#a-visit), and the KPI check of a scenario is reported as `not_built` until the stream exists. On the accepted run a visit lasts 11.1 s at most and its scorecard exists 0.3 s after its processes have ended; the transition into a visit with a receiver takes 7.0 to 9.4 s; the live file holds one line per scored window, 320 for a concurrent visit, and the 137 to 138 decisions of a sensor that was killed, which has no decision file. Two visits of one scenario agree on the counts that the schedule fixes and not on their decisions, so a visit is compared with its own scorecard. [What the accepted run measured](ADVISOR_DEMO.md#what-the-accepted-run-measured) [Cards](../dev/DEVELOPMENT.md#phase-s4)

## Rules that protect the measurement

1. The aggregator and the server hold no CUDA context. They are neither MPS clients nor GPU compute processes. GPU figures come from the driver's reporting interface.
2. Both run outside the PHY CPU set (5–9 and 15–19 on the Spark).
3. Both open the run directory read-only, apart from `kpi.jsonl`.
4. The page is one static file. It fetches nothing from outside the host, so it works on an isolated lab network.
5. The server binds to localhost. View it from a second machine through an SSH tunnel. A browser on the Spark adds graphics clients to the GB10, so the manifest records page attachment and viewer location, and S4.5 measures the page-off, remote and local arms.
6. Truth appears only in the evaluator view, which reads the offline join after the decisions are logged.
7. A sampler that is unavailable reports `null` with a reason. A producer that stops makes its panel `stale`. Neither is shown as zero.

## The `kpi/v1` record

One JSON object per line, one line per aggregation window (0.5 s by default).

| Field | Content |
|---|---|
| `schema`, `run_id`, `seq`, `t_host_ns`, `window_s` | Identity, order and the host-clock end of the window |
| `state` | `live`, `stale` or `replay` |
| `axes` | The run's resolved registry entries, sent once in the first record |
| `radio` | Window and cumulative values of the radio KPIs below |
| `sensing` | Window and cumulative values of the sensing KPIs below, the latest score and decision |
| `system` | Host and GPU samples, ring state |
| `maps` | Optional delay–Doppler map, location map and receiver-estimate magnitude, each downsampled to at most 64 × 64 values, at most twice per second |
| `evaluator` | Present only in replay with the evaluator view enabled: label and position error |

Quantiles use the nearest-rank rule and always carry their sample count. Cumulative counts must equal the S4.2 scorecard on the same bundle: the scorecard states them as flat integer names under `counts` of each card, and `evaluation/recount.py` reduces the same names from the raw files. [The second reduction](DEMO_SCORECARD.md#the-second-reduction)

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
| Sensing | Delay–Doppler map | Power over the declared grid with the strongest cell in ns of excess bistatic delay and signed Hz | `decisions.jsonl` |
| Sensing | Location map | The cuSense-like grid, with its peak in metres | `decisions.jsonl` |
| Sensing | Detections and false alarms | Shown only in the evaluator view, with denominators | Offline join |
| System | MPS clients | Attached client count and PIDs | Host sampler |
| System | GPU | Utilization, memory in use, power and temperature | Host sampler |
| System | Observer ring | Depth, credits, drops and the copy time | `events.jsonl` |
| System | Inference time | p50 and p99 of the sensor's device time, with count | `decisions.jsonl` |
| System | PHY CPU load | Load on the PHY CPU set | Host sampler |
| Timeline | Score, service time and drops | The last 60 s, with arm changes and overload marked | `kpi.jsonl` |

Three tiles at the top summarize the page for a first-time viewer: the radio is decoding correctly, the sensing decision and its latency against the deadline, and the change in PUSCH service time between the DSP-only and the concurrent arm.

## What the page is not

It is a view of one run. It does not grade a gate, compute a confidence interval or replace the scorecard. A screenshot is evidence only together with the recorded stream that reproduces it and the raw records that reproduce the stream.
