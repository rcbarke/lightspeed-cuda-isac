# The live page of a deployment

Sprint 4.5, selector `live_gui`. [Ticket](../dev/DEVELOPMENT.md#phase-s4) | [KPI catalog and the rules of the page](KPI.md) | [the stream it reads](KPI_STREAM.md)

**Status.** Built on 2026-11-30 (UTC) and not yet accepted. The unit gate and the driver as a rehearsal pass on a development host. On 2026-12-01 the unit gate, the tests of the gate runner and eight of the nine cases of the rehearsal passed on the Spark; the ninth failed on an expectation of the case and not of the driver, and is corrected: [first run of the rehearsal on the Spark](#first-run-of-the-rehearsal-on-the-spark). `make accept-s4.5` has not run on the DGX Spark: nothing below is a figure of that host unless it says so, and the screenshots of the gate do not exist yet.

**What this build is.** One static page and one small server. The page shows a deployment of `scripts/run_demo.py` while it runs, in either operation, and a recorded stream afterwards. The server reads `kpi.jsonl`, the stream of Sprint 4.4, and nothing that a timed process writes. Everything on the page is derived from that stream: the raw records of a visit stay the evidence, the scorecard of Sprint 4.2 stays the reduction that a gate grades from, and no latency and no detection rate is graded from the page.

## What exists

| Path | What it is |
|---|---|
| `gui/index.html` | The page: one file, ASCII, with its styles and its script inside it. No build step, no library and no resource of another host. Its one request is for the events |
| `src/ocudu_cuda_isac/page/frame.py` | The page logic: one `gui-frame/v1` object from one `kpi/v1` record and what the records before it left. Every label and every number of the page is made here |
| `src/ocudu_cuda_isac/page/source.py` | Where records come from: a growing `kpi.jsonl`, a recorded one on its own times, or the smoke outputs of Sprint 0.3 |
| `src/ocudu_cuda_isac/page/server.py` | The server: one frame per record as a server-sent event, the viewers with their bounded queues, and what it says of itself |
| `src/ocudu_cuda_isac/page/screens.py` | The one module that writes files, and it serves nothing: the frames of a stream, one page with a frame in it, and the screens of a deployment with a picture of each |
| `scripts/serve_gui.py` | The command of the card. It calls the server |
| `scripts/run_demo.py` | Starts the page server of a deployment with `--gui on`, waits for a viewer when told to, and records the attachment in the manifest |
| `experiments/demo/profile.json` | `kpi_page.server`: the settings of the page server, `proposed` |
| `tests/unit/test_live_gui.py`, `tests/unit/live_gui_double.py` | The unit gate, 39 cases on the standard library, and its doubles |
| `tests/integration/live_gui.py`, `configs/integration/live_gui.json` | The driver of the hardware gate and its configuration |
| `tests/unit/test_live_gui_driver.py` | The same driver as a rehearsal on stand-in controls, 10 cases. Nothing of it is read from a tool of its host: the launcher, the browser that draws and the listing of the GPU are doubles |
| `scripts/accept_s4_5.sh`, `tests/test_accept_s4_5.py` | The gate runner `make accept-s4.5` and its checks |
| `Makefile` | `accept-s4.5`, `demo-page`, `gui`, `gui-replay`, `gui-fixture`, `gui-screens` |

## Data path

| Step | Process | Reads | Writes |
|---|---|---|---|
| 1 | Receiver and sensor of each visit, the two MPS clients | Episodes, plans | Their own records, and the live file of the sensor |
| 2 | Aggregator, `python -m ocudu_cuda_isac.telemetry` | Those files, host samplers | `kpi.jsonl` of the deployment |
| 3 | Page server, `python -m ocudu_cuda_isac.page` | `kpi.jsonl` and `gui/index.html` | Nothing. It sends frames to the viewers that are attached |
| 4 | Page, in a browser | The frames | The screen |

Nothing flows backwards. The server never talks to the aggregator, the aggregator never to a timed process, and a browser can reach the server alone.

## Run it

```sh
make demo-page                                   # a deployment in the operation continuous with its page: http://127.0.0.1:8765/
make demo-page DEMO="--operation test"           # one pass, which ends on the table of verdicts
make gui-replay RUN=results/runs/<deployment>    # a finished deployment again, without hardware, wrapping
make gui-replay RUN=results/runs/<deployment> GUI="--operation test --speed 4"
make gui-fixture                                 # the smoke outputs of Sprint 0.3, without a deployment
make gui RUN=results/runs/<deployment>           # a server by hand beside a deployment that runs
make gui-screens RUN=results/runs/<deployment> OUT=results/runs/<new directory>

python scripts/serve_gui.py --replay DIR --frames                         # the frame of every record, as JSON lines
python scripts/serve_gui.py --replay DIR --snapshot 216 --output one.html  # one page with the frame of record 216 in it
```

`--replay` takes a deployment directory or a `kpi.jsonl` file. A deployment that ran before the stream existed has none: `python -m ocudu_cuda_isac.telemetry --run-dir DIR --replay --output FILE` derives it, and that file is replayed.

**From a second machine.** The server binds to `127.0.0.1`. On the second machine run `ssh -N -L 8765:127.0.0.1:8765 <spark>` and open `http://127.0.0.1:8765/?viewer=remote`. A browser on the Spark opens `http://127.0.0.1:8765/?viewer=local`: it draws on the GB10, so it is a different arm of the measurement, and the address says which one it is.

| Option of `serve_gui.py` | Meaning |
|---|---|
| `--live DIR`, `--replay DIR`, `--fixture` | The source, exactly one |
| `--operation continuous\|test` | Replay and fixture. `continuous`, the default, wraps from the last record to the first under the label `Replay` with a loop counter of its own. `test` plays once and ends |
| `--speed N` | Replay and fixture: N times the recorded pace |
| `--bind`, `--port` | Default `127.0.0.1:8765`. Port 0 takes a free one |
| `--evaluator on\|off` | Send the evaluator overlay. Default off |
| `--expect-viewer any\|remote\|local\|none` | Take only viewers that say where they are |
| `--display-hz N` | Frames per second, 10 at most |
| `--cpus LIST`, `--parent PID` | Place the server on these CPUs; end when that process is no longer the parent |
| `--frames`, `--snapshot SEQ`, `--screens DIR`, `--output FILE`, `--png on\|off` | The commands that write a file and serve nothing |

| Option of `run_demo.py` | Meaning |
|---|---|
| `--gui on\|off` | Start the page server beside the visits. Default: `start` of `kpi_page.server`, which is off. Needs the KPI stream |
| `--gui-port N` | Default: the profile |
| `--gui-viewer any\|remote\|local` | Take only pages that say where they are |
| `--gui-wait SECONDS` | Wait this long for such a page before the first visit, and deploy nothing without one |
| `--gui-quiet SECONDS` | With `--gui-wait`: how long no page of another kind may have asked. Default 8 |
| `--gui-evaluator on\|off` | Send the evaluator overlay. Default: the profile |

## What the page shows

The page is labeled by what this repository built. Its title is "Receiver-conditioned ISAC on CUDA-OCUDU", with the repository name under it, and the working name of the project appears nowhere on it.

| Part | Content |
|---|---|
| Rail, left | The title; a state badge with a shape and a word (`Live`, `Replay`, `Fixture`, `Stale`, `Waiting`); run, operation, loop, phase and record; the service levels with their status; the model with its frozen threshold; the sensing runtime; and the list of scenarios in order, each with its verdict and the medians of its newest visit. A rehearsal says that it is one |
| Scenario in effect | Its position in the list, what it runs, the entries in which it differs from the first scenario, the phase and the scenario that follows |
| Table of verdicts | When a stream has ended: one row per scenario with its verdict, its counts and the first check that failed. The page of the operation `test` ends on it |
| Three tiles | Transport blocks decoded to the original bytes; the presence decision with its score against the frozen threshold and its latency against the deadline; the PUSCH service time beside the sensor against the receiver alone. Each keeps the value of the newest visit that measured it |
| One sensing window | The latency of a window from its first contributing sample to its decision, split by owner on one bar: air time, RAN, ISAC, and what the stream does not split. A table gives each part with its share of the latency and its share after the last sample, and one row per scenario draws the same split to the scale of the deadline |
| Path of one observation | Eight stages from the ray-traced episode to the presence decision, each with the directory of this repository that holds its code, or the upstream it comes from, and one figure of the newest visit |
| Radio | Blocks decoded with CRC and payload match, PUSCH service time, goodput, frames on the GPU-resident path, jobs within the allowance, cold start |
| Receiver estimate | The account of the estimate ring (O3): published, dropped, released, reclaimed, depth. A note says what the page does not draw |
| Sensing | One card per branch: windows in time, late, dropped and missing, the latency with its parts, the latency by the cuSense boundary, the last decision. The decisions of the visit in flight. With the evaluator overlay, the counts that need the truth |
| System | MPS clients, GPU, PHY CPU set, host memory, temperature, the aggregator, the observer ring (O2), the kept estimates, the inference time of each branch |
| Timeline | The last 60 s in three strips on one time axis: the presence score with its threshold, the PUSCH service time, and the estimates dropped. Marks for every scenario boundary, every wrap, every threshold crossing, a stale feed and a visit that lost jobs or records. A table view holds the same points |

**The latency of a window by owner.** The stream holds three things of a visit: the acquisition (first to last contributing sample), the median PUSCH service of the same visit, and the time from the notification of the last record to the decision. The page draws them as air time, RAN and ISAC. What is left after the last sample is one remainder, drawn in a neutral color and named: the rest of the last slot, the release to the start of the decode, and the transport between the two processes. The page also says that the PUSCH service is one figure, so the share of the channel estimator inside it is not timed, and that each part is a median of its own, so the parts do not add up exactly to the median of the whole. The steps of the remainder are in the raw records: [where the time of a window goes](KPI_STREAM.md#where-the-time-of-a-window-goes).

**Kinds of a value.** Every value shows its kind, as the stream gives it. `live` is drawn as it is. `visit` is drawn as held, with the visit it was reduced from and its age. `off` is greyed, with the scenario it is held from. A value that does not exist prints `n/a` before the first visit is counted, with its reason under it. After the first visit `n/a` is never printed: a missing value prints its reason in a word, such as `not sampled`, `none yet` or `no value`.

**Stale.** A panel is greyed for a fault of the feed, and for nothing else: a held value older than its bound greys the panel of that value, a transition or a visit beyond its bound greys the panels of the visit values and the timeline, and a sampler that stopped greys the system panel. A transition and a wrap are planned and grey nothing.

**Truth.** A server sends the evaluator overlay only when it was started with `--evaluator on`. The page then offers a button for it and shows it when that button is pressed or when the page was opened with `?evaluator=1`. A server without the flag sends no label, whatever the page asks.

**Not drawn.** The magnitude of the estimate across the band, the parity of the two estimates, the location map and the delay-Doppler map. The `kpi/v1` stream holds none of them, and the page reads nothing else. The panel says so.

**Theme and access.** Light and dark follow the system setting, and `?theme=light` or `?theme=dark` fixes one. A state is never shown by color alone: it has a shape and a word. The two series colors are separated for the common color vision deficiencies in both themes, and the timeline has a table view.

## The frame `gui-frame/v1`

The server sends frames and not records. A frame is a pure function of the records of its stream up to its own, so the same stream always gives the same frames, byte for byte. That is what lets a gate say that a page showed what the stream holds.

| Field | Content |
|---|---|
| `schema`, `id`, `seq`, `run_id`, `t_host_ns` | `gui-frame/v1`, the event number, and the record it was made of |
| `mode`, `replay_loop` | `live`, `replay` or `fixture`, and the loop counter of a recording that wraps |
| `state`, `source`, `phase`, `operation` | As the record has them |
| `final`, `waiting` | The last frame of a stream; a frame of a server whose stream holds no record yet |
| `header` | Title, repository, badge, facts, setup lines, notes, the scenario in effect |
| `program` | A row per scenario, and `table_final` on the last frame |
| `tiles` | The three tiles, each with `value`, `sub`, `tone` and `held` |
| `window` | The split of a window by owner: `showcase`, `rows` per scenario, `legend`, `deadline_us`, `not_split` |
| `path` | A figure for each stage of the path |
| `panels` | `radio`, `estimate`, `sensing`, `system`, `timeline`, each with `stale` and `stale_detail` |
| `feed` | The faults of the feed and the totals since the start |
| `evaluator_view` | Whether the frame holds the overlay |

A frame of a deployment with eight scenarios is about 25 KB.

## The server

| Request | Answer |
|---|---|
| `GET /` | The page, from memory, with a content security policy: its own inline script and style, connections to this server, and no other source |
| `GET /events` | The frames as server-sent events. `?viewer=remote` or `?viewer=local` says where the viewer is |
| `GET /frame` | The newest frame as JSON |
| `GET /status` | What the server did: its source, its viewers with frames sent and dropped, the files it opened, its CPUs and its CPU time |
| Anything else | 404, and 405 for every method but GET and HEAD. No request names a file, and none writes |

**Event IDs.** The ID of an event is `<token>-<seq>`: a token of the stream, eight hex digits of the SHA-256 of its run ID, and the number of the record. A viewer that reconnects with `Last-Event-ID`, or with the same ID as `?after=` in its address, gets the frames behind that ID that the server still holds, 64 at most, and none twice. A viewer whose ID is of another stream starts with the newest frame. A viewer that holds the last frame of a stream that ended gets 204 and nothing else.

**Display rate.** The server ticks 10 times per second at most and sends at most one frame per tick, the newest. The stream has two records per second, so a deployment loses nothing. A replay at 50 times its pace does: the frames in between are counted as `coalesced` and the first 64 of them are named, so that the digest below can still be made again.

**A slow viewer loses frames and blocks nothing.** Each viewer has a queue of 8 frames. When it is full the oldest frame is dropped and counted. A viewer that takes nothing for 10 s is detached. The server takes 8 viewers at most. The tick never waits for a viewer, and nothing waits for the tick but the viewers.

**The digest.** The server chains a SHA-256 over the bytes of every frame it sent. Its last word, one JSON line in `gui.log`, holds that digest. `serve_gui.py --live DIR --frames` makes the same frames from `kpi.jsonl`, and the driver of the gate compares the two: every number that a viewer was sent can be made again from the stream.

**The page follows the next stream.** The last frame of a stream stays on the screen, and the page waits for no further event of that stream. It then asks every 3 s, with the ID of the frame it holds, whether its address serves another stream. The server of the stream that ended answers 204 and attaches nothing. The server of the next deployment attaches it. A page that is left open through a session of several deployments therefore shows each of them, and a person opens it once.

## What protects the measurement

1. The page server is a process of its own. The runner starts it with `CUDA_VISIBLE_DEVICES` set to the empty string, so no CUDA context can exist in it, and it maps no CUDA library: its last word says so. It is no client of the MPS daemon and no compute process of the GPU.
2. It runs on the CPUs of the tools, outside the PHY CPU set, as the aggregator does.
3. It opens two files, both for reading: the page and `kpi.jsonl`. It opens no file that a timed process writes, and it writes none. What it prints goes to `gui.log`, which the runner opens.
4. It binds to this host alone. A server that is bound elsewhere says in its log that the page has no access control.
5. The modules that serve import the standard library, the record contract of the stream and each other. `frame.py` knows no file. Only `screens.py` writes, and it serves nothing.
6. The two acts that change a process, the variable and the placement on CPUs, are in `isolate()`, which `main()` calls and nothing else does. A unit case leaves the environment and the CPUs of its process as it found them.
7. The server is off unless a deployment is told `--gui on`. A deployment without it is the deployment that Sprint 4.4 accepted.

The page draws in a browser, and where that browser runs is the one thing the server cannot isolate. That is why the address says where the viewer is, why a deployment can refuse the other kind, and why the gate measures three arms.

## A deployment with its page

`--gui on` starts the server before the deployment is prepared, so that a page can attach while the preparation runs. With `--gui-wait` the deployment waits before its first visit until a page of the kind it takes is attached and no page of another kind has asked for `--gui-quiet` seconds. Without one it deploys nothing: it ends the page server and the MPS daemon that its preparation started, and exits with status 2.

A page on the second machine that asks a server which takes pages of this host is refused and counted, and holds nothing up: it draws nothing here. A page on this host that asks a server which takes remote pages holds the deployment up until it is closed, because it would make the arm something other than what it says.

**Where a viewer is.** The page says it in its address. The server also records what this host can see of the connection: the process that holds the other end of the socket, from `/proc`. A connection through an SSH tunnel ends in the SSH daemon; one from a browser of this host ends in that browser. The gate fails a viewer that said `remote` and came from a browser of this host, and one that said `local` and came through the SSH daemon. Everything else is recorded.

**In the manifest.** `bench.page` of `manifest.json`: whether a server ran, whether a page was attached, `viewers` and `viewer` (`remote`, `local`, `local+remote` or `none`), what it took and refused, every attachment with its peer, its user agent and its frames, and the files the server opened. It is read when the last visit has ended. `prepared.page` of `deployment.json` holds the settings, the command of the server, its address and how long the deployment waited.

**Files of a deployment.** One more than Sprint 4.4 left: `gui.log`, one JSON line for the start of the server, for every viewer that attached, was refused or went away, and for its end.

## Screens

```sh
python scripts/serve_gui.py --live DIR --screens OUT      # the pages as the deployment showed them
python scripts/serve_gui.py --replay DIR --screens OUT    # the same figures under the label Replay
```

`OUT` gets one page for every scenario, at the record in which its newest counted visit got its verdict; one at the newest wrap from the last scenario to the first; and one at the last record, which is the table of verdicts for the operation `test`. A page is the page file with the frame of its record in it: it opens in any browser, without a server, and connects to nothing. `screens.json` names the stream with its SHA-256, the record of every page, and the command that writes the same bytes again.

Each page also gets a picture, 1920 by 3000 pixels in the light theme, drawn by `chromium` or `firefox` of the host without a display and without the GPU. `GUI_BROWSER` names another browser. `--png off` writes the pages alone. The tool refuses to write into the deployment it reads. A browser that was installed as a snap, as Firefox is on Ubuntu, reads and writes under the home directory only: `OUT` has to lie there, and not under `/tmp`.

These pictures are drawings of recorded frames, made after the deployment. They are not photographs of the browser of a person. What ties them to the showing is the digest: the frames in them are the frames that the server sent.

## The fixture

`--fixture` plays the smoke outputs of Sprint 0.3 as seven `kpi/v1` records of one scenario, `smoke_replay`, with one sensing branch, `fixture_trace`. It needs no deployment and no build. A figure that those outputs do not hold is `null` with the reason `fixture: the smoke outputs of Sprint 0.3 hold no such figure`, and the badge says `Fixture`.

## The gate

`make accept-s4.5` runs on the Spark that passed `make accept-s4.4`. It changes no native source and builds nothing. `S44_RUN=`, `LOOPS=`, `WAIT=`, `PORT=` and `LOCAL_BROWSER=` are passed on; `VIEWERS=stand-in` and `PNG=off` run it without a person or without a browser and leave the gate open.

**By hand.** Two browsers, each opened when the gate says so, in lines that begin with `HAND`:

1. Before the gate: on the second machine, `ssh -N -L 8765:127.0.0.1:8765 <spark>`. Close every page of the gate on the Spark, and quit its browser if nothing else needs it. A browser that is open on the Spark is a graphics client of the GB10 in every arm, and the arms then cannot show what the arm on the Spark adds.
2. When the first deployment says that it waits for a page: open `http://127.0.0.1:8765/?viewer=remote` on the second machine, once. Leave it open until the gate ends. It attaches by itself to every later deployment that takes it.
3. When an arm on this host says that it waits: open `http://127.0.0.1:8765/?viewer=local` in a browser on the Spark. Leave it open for the second arm on this host.
4. When the gate says so: close that page, and quit the browser again. The next deployment waits until the page has stopped asking.

A deployment waits 600 s for its browser. `LOCAL_BROWSER="<command>"` lets the gate start and end the browser of step 3 and 4: the command gets the address as its last argument and has to stay in the foreground until it is ended.

| Case | What it grades |
|---|---|
| `control` | The Sprint 4.4 run is ACCEPTED with a closed gate and holds its two deployments with their streams. The profile declares the page server |
| `replay` | Without hardware: each stream of that run through a page server, read as a browser reads it, across one reconnect. IDs in order and none twice, every frame that of its record, the digest of the server made again. No `n/a` and no empty panel behind the first visit, every wrap marked. A recording without `--operation` wraps with a new event ID. No file of the control changed |
| `test` | One pass with the page attached from the second machine. Every scenario functions; the manifest records the attachment; the frames sent are those of `kpi.jsonl`; the last one is the table of verdicts |
| `continuous` | The loops with the page attached. Behind the first visit no frame prints `n/a` and none holds an empty panel; a panel is greyed only where the stream is stale; every scenario boundary and every wrap is on the timeline; 10 frames per second at most |
| `inventory` | The server is in no inventory of a launch and in no client list that the aggregator sampled; CPUs of the tools; no device, no CUDA library; bound to this host; two files read, none written; its CPU cost |
| `impact` | Short deployments of `dsp_only` and `concurrent` in the operation `continuous`, in the order page off, remote, local, local, remote, off. Recorded and not graded |
| `screens` | The pages of every scenario, of a wrap and of the table of verdicts, made again from the stream with the same bytes, each with a picture |
| `records` | `live_gui.json` and `gui_impact.json` |

Behind the driver the gate runner reads the records with the standard library alone; counts the stream, the server log and the pictures with `wc`, `grep`, `sha256sum`, `od` and `cmp`, and writes the page of the wrap again; runs `python -m ocudu_cuda_isac.telemetry --verify` on the stream that the page showed, which finds every count of every scorecard in it; and compares the listing of the control before and after.

**What the gate grades.** That the frames a server sent are those that the stream gives. That a viewer is recorded where it said it is. That the server stays off the GPU, off the PHY CPU set and out of the deployment. Nothing else.

## The three arms

`gui_impact.json`, schema `gui-impact/v1`, recorded and not graded.

| Arm | The deployment runs with | Viewer |
|---|---|---|
| `page_off` | `--gui off` | None. No server |
| `page_remote` | `--gui on --gui-viewer remote` | The browser on the second machine, through the tunnel |
| `page_local` | `--gui on --gui-viewer local` | A browser on the Spark. The page of the second machine is refused and counted |

For every visit of every arm: the median and the 99th percentile of the PUSCH service time; the cuSense boundary; the late windows as the scorecard counts them; and the waits. A wait is the time from the publication of the last record of a scored window on the ring to the moment the sensor saw it, `marks.t_notify_ns - t_publish_ns` of its decision line. A gap window is one that waited more than 100 us, and those over 1 ms are counted apart. Medians are compared over the visits behind the warm-up loop, the tail over every visit. Each difference of two arms stands beside the most that two visits of one arm differ by: a difference that is no larger is not resolved.

Behind each deployment the driver reads `nvidia-smi -q` once, while the browser of the arm is still open, and records the clients of the GPU with their type. The note names the graphics clients that the arm on the Spark lists and the arm without a page does not, and `graphics_clients_added_on_this_host` of the file holds them. A browser on the Spark is expected to be one. On 2026-12-01 the desktop of the Spark listed six graphics clients before any page was open, a browser among them: with that browser left open, the arm on the Spark adds none.

## What a development host showed

On 2026-11-30, on two cores without a GPU. None of it is a showing.

- The unit gate passes 39 cases in 14 s on Python 3.11, 3.12 and 3.13, on the standard library alone.
- The driver as a rehearsal passes 8 of 8 cases and 22 of 22 checks with its hardware gate open, in about one minute behind its controls: the real runner, the real aggregator and the real page server as processes, the real `sense_host` of the host twin, the launcher double in place of the receiver, a reader in a thread in place of each browser, and a program that writes a picture in place of the browser that draws.
- In that rehearsal the server of the loops sent 32 frames for 32 records with none left unsent, its digest was made again from the stream, and it used about one percent of one CPU.
- A headless Chromium opened the served page and requested `/` and `/events` and nothing else. Left open, it followed the next stream that its address served, without a reload. A page that said `local` at a server that took remote pages was refused and counted.
- The screens of the rehearsed loops were drawn by that Chromium: ten pages, ten pictures.

What that host cannot show: a browser through an SSH tunnel, what the process lookup sees of one, a browser on the GB10 with its graphics clients, a service time of the receiver, and whether a page moves the tail of the sensing latency.

## First run of the rehearsal on the Spark

On 2026-12-01, on the commit of the build, before the gate. `make accept-s4.5` has not run.

| Command | Result on the Spark |
|---|---|
| `scripts/native_adapter.py verify --o3`, `scripts/native_core.py verify --build-dir build/sense-core` | Both verify. The patch changed no build |
| `tests/unit/test_live_gui.py -v` | 39 cases, OK, 13.3 s |
| `tests/test_accept_s4_5.py` | 9 cases, OK |
| `tests/unit/test_live_gui_driver.py -v` | 9 cases in 219 s: 8 OK, 1 FAIL |

**What failed.** `test_a_rehearsal_grades_every_case_and_leaves_the_hardware_gate_open`. The driver passed its rehearsal there, 8 of 8 cases and 22 of 22 checks. The case then compared the note of the impact arms with the sentence `this host gave no reading, nvidia-smi -q did not run`.

**Root cause.** The case asserted what the development host is. The driver reads the clients of the GPU behind each arm with `nvidia-smi -q`. A development host has no such tool, so there the note says that no reading was taken, and the case expected exactly that sentence; a second assertion of the same case expected `graphics_clients` to be null. The Spark has the tool. The driver read it, parsed it and listed six graphics clients behind each arm: Xorg, firefox, gnome-shell, gnome-text-editor, nautilus and xdg-desktop-portal-gnome. The record was right and the expectation was wrong. It is the fault of the first run of Sprint 4.4 in another place: a unit case that depends on its host, which a host without a GPU cannot show.

**Reproduced.** On the development host, with a program named `nvidia-smi` on the search path of the driver that prints such a listing, the case of the build fails with the same sentence. With the fix it passes with and without that program.

**The fix.**

- A rehearsal reads no listing tool of its host. `drive()` of the test replaces `gpu_clients` of the driver with a double, `Listing` of `tests/unit/live_gui_double.py`, as it replaces the launcher and the browser that draws. The double answers behind each arm: the two graphics clients of a desktop, and a browser as a third one behind the arm on the host. The case counts the readings, three.
- What the readings say is a function of the driver now, `clients_said()` with `clients_added()`. A new case words it for a host without a listing, for the Spark as it was on this day, for the gate with a browser behind its arms on the host only, and for a tool that did not answer behind one arm.
- Three more expectations of the failed case depended on the timing or the paths of a host. They are loosened to what is fixed: every frame is sent or named as unsent, where the case required that none was left unsent; the first visit is counted in one of the first three records, where it required record 1; and the files of the server are compared as resolved paths.
- The note of a run with stand-ins says that a reader stood in place of the browser of each arm, where it said that the browser was still open.

**What the Spark added.** `nvidia-smi -q` answers on the GB10 and the driver parses it as it is. The desktop of the Spark held a browser as a graphics client before any page of the gate was open. With that browser left open the three arms list the same clients and cannot show what a page on the Spark adds. The gate therefore tells the person to quit it between the arms, the note names the clients that the arm on the host lists and the arm without a page does not, and `gui_impact.json` holds them as `graphics_clients_added_on_this_host`.

## Choices to confirm

These are choices of this ticket. They are open until its acceptance.

1. **The server sends frames, not records.** The card says that the server pushes `kpi/v1` records. It sends one `gui-frame/v1` object per record instead, and the page logic lives in Python. The page then holds no logic that a gate cannot run, and the unit vectors of the card are checked on the same code that a viewer is sent. `--frames` prints them, and `kpi.jsonl` is unchanged.
2. **Maps, the magnitude of the estimate and the parity are left out.** The stream holds none, and the page reads nothing else.
3. **The page server is off by default.** `kpi_page.server.start` is false, and `--gui on` or `make demo-page` starts it.
4. **Where a viewer is, is declared and observed.** The address declares it, the process lookup observes it, and the gate fails a contradiction.
5. **A deployment can wait for its viewer, and deploys nothing without one.**
6. **The archived screens are drawings of recorded frames.** A headless browser draws them behind the deployments, and the digest ties them to what was sent.
7. **The impact arms run in the operation `continuous`**, two loops of two scenarios each, mirrored.
8. **The page follows the next stream at its address.** After the last frame it asks every 3 s. The card says that the page of the operation `test` waits for no further event: it waits for none of that stream.
9. **The settings of `kpi_page.server` are proposed**: 10 frames per second, 60 s of timeline, the overlay off.
10. **The gate needs a person twice**, or `LOCAL_BROWSER`. `VIEWERS=stand-in` is for a run without one and cannot close the gate.
11. **The earlier gates say that the page is built.** The drivers of Sprint 4.3 and 4.4 no longer list it under `not_built`, and still do not attach it.

## Open

- The magnitude of the estimate, the two maps and the parity of the two estimates.
- The share of the channel estimator inside the PUSCH service, which the records do not time. Sprint 4.6 decides whether a mark inside the receiver times it.
- Calibrated bounds and service levels. Until Sprint 4.6 the page prints each with the status that the profile declares.
- The cause of the gaps of the consumer. The arms of this gate count them per visit.
- The graded showing on the held-out episodes, which closes Sprint 4.3.
