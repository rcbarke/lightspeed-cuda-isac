# The live page of a deployment

Sprint 4.5, selector `live_gui`. [Ticket](../dev/DEVELOPMENT_DEMO.md#phase-s4) | [KPI catalog and the rules of the page](KPI.md) | [the stream it reads](KPI_STREAM.md)

**Status.** Accepted on the DGX Spark `spark-ecf8` on 2026-12-01 (UTC): `make accept-s4.5` passed at commit `37b2a68`, run `s45-spark-ecf8-20261201T181418Z`, on its first run, 8 of 8 cases and 22 of 22 checks with its hardware gate closed. [Accepted on the Spark](#accepted-on-the-spark) | [performance validation](#performance-validation) | [the tail beside the page](#the-tail-beside-the-page) | [how the page is shown](#show-the-page). The sprint was built on 2026-11-30. Before the gate one case of the rehearsal failed on the Spark, on an expectation of the case and not of the driver, and was corrected: [first run of the rehearsal on the Spark](#first-run-of-the-rehearsal-on-the-spark). The choices of the ticket are final with the acceptance. The settings of the page server keep the status `proposed`.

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
| `docs/demo/live_gui_concurrent.png` | The page of the accepted run at record 524 of its loops, as the gate archived it: [the picture](#the-picture) |
| `summarizers/summarize_demo_results.py` | Apart from the sprint, in `summarizers/` since 2026-12-14 and at the top of the checkout before: it reads gate runs and deployments on a host and writes one small file to send. The tables of the [performance validation](#performance-validation) were read with it |

## Data path

| Step | Process | Reads | Writes |
|---|---|---|---|
| 1 | Receiver and sensor of each visit, the two MPS clients | Episodes, plans | Their own records, and the live file of the sensor |
| 2 | Aggregator, `python -m ocudu_cuda_isac.telemetry` | Those files, host samplers | `kpi.jsonl` of the deployment |
| 3 | Page server, `python -m ocudu_cuda_isac.page` | `kpi.jsonl` and `gui/index.html` | Nothing. It sends frames to the viewers that are attached |
| 4 | Page, in a browser | The frames | The screen |

Nothing flows backwards. The server never talks to the aggregator, the aggregator never to a timed process, and a browser can reach the server alone.

## Show the page

The page server always runs on the host of the deployment and binds to `127.0.0.1`. A browser reaches it on that host or through an SSH tunnel. Remote and local say where the browser runs, and the address of the page says which of the two it is. `./start-demo.sh remote` and `./start-demo.sh local`, at the top of the checkout, wrap the two commands below: they deploy in the background, print the tunnel with the address of the host and the address of the page, and `./stop-demo.sh` ends the deployment. [The three scripts](../../README.md#build-start-and-stop-the-demonstration)

| | Remote | Local |
|---|---|---|
| The browser runs | On a second machine | On the desktop of the Spark |
| The Spark draws | Nothing | The page, on the GB10 |
| Use it for | A showing, and every run whose figures are kept | A look at the desk of the Spark |
| The page | `http://127.0.0.1:8765/?viewer=remote` | `http://127.0.0.1:8765/?viewer=local` |
| In the accepted run | The pass, the loops and two arms | Two arms |

**Remote.**

```sh
make demo-page DEMO="--gui-viewer remote --gui-wait 300"     # 1. on the Spark
ssh -N -L 8765:127.0.0.1:8765 USER@ADDRESS                   # 2. on the second machine
# 3. in the browser of the second machine:  http://127.0.0.1:8765/?viewer=remote
```

**Local.**

```sh
make demo-page DEMO="--gui-viewer local --gui-wait 300"      # 1. on the Spark
# 2. in a browser on the Spark:  http://127.0.0.1:8765/?viewer=local
```

**Without hardware.** A recorded deployment, on any host with the checkout. The server takes any page: open `http://127.0.0.1:8765/` on that host, or take steps 2 and 3 of Remote from another one.

```sh
make gui-replay RUN=results/runs/<deployment>                # in a loop, under the label Replay
make gui-replay RUN=results/runs/<deployment> GUI="--operation test --speed 4"   # once, four times as fast
make gui-fixture                                             # the smoke outputs of Sprint 0.3, without a deployment
```

What to know:

1. **The address of the Spark.** `USER@ADDRESS` is the account and the address of the host of the deployment. The Spark of this project has a static address and no DNS entry, so its tunnel is written with both: `ssh -N -L 8765:127.0.0.1:8765 USER@ADDRESS`. The runner prints the tunnel with the host name, `spark-ecf8`, which resolves only where a name service knows it. With an entry `Host spark-ecf8` that holds the `HostName` and the `User` of that host in `~/.ssh/config` of the second machine the printed line works as it is.
2. **When to open the page.** A page can be loaded when a server listens. The runner says so with the line `run_demo: page: http://127.0.0.1:8765/...`, which it prints before it prepares the deployment. The tunnel can be started at any time before.
3. **What the two flags do.** `--gui-viewer` takes only pages of that kind. `--gui-wait 300` waits up to 300 s before the first visit for one, and deploys nothing without it. A deployment that takes remote pages also waits until every page on the Spark is closed; one that takes local pages refuses the page of the second machine, counts it and waits for nothing. Without the two flags, `make demo-page` takes any page and waits for none.
4. **What is deployed.** `make demo-page` loops through the list until Ctrl-C, and the first signal lets the visit in flight end. `DEMO="--operation test --gui-viewer remote --gui-wait 300"` runs one pass, which ends on the table of verdicts.
5. **Open the page once.** It follows every later deployment at its address by itself. Keep its tab in front: a tab in the background can stop asking until it is brought to the front or reloaded. A reload loses nothing: the page starts at the newest frame.
6. **The first visits.** For the first visits of a deployment most figures say `none yet`. The page fills as the list is visited, in about 75 s for the eight scenarios, and from then on every panel holds a measurement.
7. **The lines of `ssh`.** `open failed: connect failed: Connection refused` is printed each time the page asks while no server listens on the Spark: between two deployments, and after the last one until the page or the tunnel is closed. It is no error.

**Other commands.**

```sh
make demo-page                                   # a deployment with its page that takes any viewer and waits for none
make gui RUN=results/runs/<deployment>           # a server by hand beside a deployment that runs
make gui-screens RUN=results/runs/<deployment> OUT=results/runs/<new directory>

python scripts/serve_gui.py --replay DIR --frames                         # the frame of every record, as JSON lines
python scripts/serve_gui.py --replay DIR --snapshot 216 --output one.html  # one page with the frame of record 216 in it
```

`--replay` takes a deployment directory or a `kpi.jsonl` file. A deployment that ran before the stream existed has none: `python -m ocudu_cuda_isac.telemetry --run-dir DIR --replay --output FILE` derives it, and that file is replayed.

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

The page is labeled by what this repository built. Its title is "Receiver-conditioned ISAC on CUDA-OCUDU", with the repository name under it. No file of the page holds that name: `frame.py` reads it once from the `Repository:` field at the head of the top-level `README.md`, so a repository that is renamed changes that one line. The working name of the project is in no file of the page.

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

1. Before the gate: on the second machine, `ssh -N -L 8765:127.0.0.1:8765 USER@ADDRESS`, with [the address of the Spark](#show-the-page). Close every page of the gate on the Spark, and quit its browser if nothing else needs it. A browser that is open on the Spark is a graphics client of the GB10 in every arm, and the arms then cannot show what the arm on the Spark adds.
2. When the first deployment says that it waits for a page: open `http://127.0.0.1:8765/?viewer=remote` on the second machine, once. Leave it open until the gate ends. It attaches by itself to every later deployment that takes it.
3. When an arm on this host says that it waits: open `http://127.0.0.1:8765/?viewer=local` in a browser on the Spark. Leave it open for the second arm on this host.
4. When the gate says so: close that page, and quit the browser again. The next deployment waits until the page has stopped asking.
5. Then bring the page of the second machine to the front, or reload it: the next deployment takes that page, and a tab that is not in front may not ask. In the accepted run it asked again 74 s after the page of the Spark was closed.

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

**What the accepted run recorded.** Six deployments in one session, two loops of `dsp_only` and `concurrent` each, in the order off, remote, local, local, remote, off. Every visit functions. The two values of a cell are the two deployments of the arm in the order of the session, each the median of its visit behind the warm-up loop.

| Figure | `page_off` | `page_remote` | `page_local` |
|---|---|---|---|
| PUSCH service, `dsp_only` | 181.1 and 180.1 us | 181.9 and 178.7 us | 180.4 and 188.0 us |
| PUSCH service, `concurrent` | 181.4 and 176.8 us | 181.0 and 180.2 us | 175.6 and 183.5 us |
| cuSense boundary, `concurrent` | 146.4 and 183.7 us | 145.8 and 147.1 us | 145.6 and 214.8 us |
| Windows whose last record waited more than 100 us | 0 of 1,266 | 1 of 1,279: 469.2 us | 0 of 1,272 |
| Of them over 1 ms, and late windows | 0 and 0 | 0 and 0 | 0 and 0 |
| Releases beyond the allowance of 500 us | 113 of 7,680 | 45 of 7,680 | 57 of 7,680 |
| Graphics clients that `nvidia-smi -q` lists behind the deployment | 5 and 5 | 5 and 5 | 5 and 5 |

| Comparison with `page_off` | `page_remote` | `page_local` | Two deployments of one arm differ by up to |
|---|---|---|---|
| PUSCH service, `dsp_only` | -0.3 us | +3.6 us | 7.6 us |
| PUSCH service, `concurrent` | +1.5 us | +0.4 us | 7.9 us |
| cuSense boundary, `concurrent` | -18.6 us | +15.2 us | 69.2 us |

No difference of two arms is larger than what two deployments of one arm differ by, so these deployments resolve no cost of the page, on the second machine or on the Spark. The cuSense boundary shows why a spread matters: it is 145.6 to 147.1 us in four of the six deployments and 183.7 and 214.8 us in the last one without a page and in the second one on the Spark. That is a visit whose sensing chain is slow as a whole, which the accepted run of Sprint 4.4 holds as well: [performance validation](#performance-validation). The arm without a page has the most releases beyond the allowance, so that share follows the session and not the page.

**What these arms could not show.** The five graphics clients are the same behind every deployment: Xorg, firefox, gnome-shell, nautilus and xdg-desktop-portal-gnome. The browser of the Spark was open before the gate and through all six deployments. The page of the two local arms was opened in it: the server saw both connections come from `firefox`, process 1659896, which `nvidia-smi -q` had listed before the gate with 447 MiB. Closing that page does not end the process, and `graphics_clients_added_on_this_host` is empty. What a browser adds to the GB10 is therefore not isolated by this run. `LOCAL_BROWSER="<command>"` lets the gate start a browser for the two local arms and end it behind them, which gives the listing its difference; that arm is a requirement of the S4.6 card.

## Accepted on the Spark

| Item | The accepted run |
|---|---|
| Run and commit | `s45-spark-ecf8-20261201T181418Z` at `37b2a68`, on 2026-12-01 from 18:14 to 18:57 UTC, the first run of the gate |
| Gate lines | 40: 39 passed, one is the note of the impact case, none failed and none was skipped |
| Driver | 8 of 8 cases, 22 of 22 checks, judgment `pass`, hardware gate closed, viewers `browser`, pictures `required` |
| Unit suite | 948 tests with none skipped, in 22.5 min; the unit gate 39 cases; the rehearsal 10 cases in 3.6 min |
| Control | The accepted Sprint 4.4 run `s44-spark-ecf8-20261130T192532Z`: its 93,756 files have the names, sizes and times they had |
| Builds | The adapter and the sensing core verify against their receipts. Nothing was built |
| Duration | 43 min, of them 16.4 min for the driver on the hardware and 2.7 min of those waiting for a page |

| Case | What the run showed |
|---|---|
| `control` | The Sprint 4.4 run is ACCEPTED with 7 of 7 cases and 18 of 18 checks and holds its two deployments with their streams, 763 records. The profile declares the page server |
| `replay` | Both streams of that run through a page server at four times their pace, without hardware: 611 records in 76.6 s and 152 in 19.1 s, each read from record 0 on with one reconnect behind 6 events, which resumed with `Last-Event-ID`. IDs in order and none twice, every frame that of its record, both digests made again. Behind the first visit none of 593 and 134 frames prints `n/a` or holds an empty panel; 31 and 7 scenario boundaries and 3 wraps are on the timeline. Without `--operation` the recording of the pass wrapped at 25 times its pace: record 1 came again with the event ID 153 and a replay loop of 1. No file of the control changed |
| `test` | One pass of eight visits beside the page server, each scenario once and in order, each functions on five checks. One viewer said `remote`, came from `127.0.0.1:38022` and took every frame. 154 records and 154 frames, none left unsent, digest `93046241e9bb8dee`, 1.80 frames per second, the largest 28,398 bytes. The page ended on the table of verdicts with eight rows. Before the first visit was counted 18 of 18 frames print `n/a`, and none of the 136 behind it does |
| `continuous` | 32 visits in four loops, three behind the warm-up, with three wraps, every visit functions. One viewer said `remote` and came from `127.0.0.1:41776`. 615 records and 615 frames, none left unsent and none lost, digest `709187fd36ced944`, 1.94 frames per second against 10 at most, the largest 28,893 bytes. From record 19 on none of 596 frames prints `n/a` or holds an empty panel; no record is stale and no panel greyed; 31 scenario boundaries and 3 wraps are on the timeline in the frame in which they happen |
| `inventory` | The page servers, processes 2675807 and 2677270, are in none of 136 and 538 inventories of 8 and 32 launches, which hold 11 and 44 clients of the daemon and 6 and 21 compute processes, in no client list that the aggregator sampled, and no process of a launch. Both ran on the CPUs 0-2 and 10-14 and on none of the PHY CPU set, with `CUDA_VISIBLE_DEVICES` empty and no CUDA library mapped, bound to this host. Each read two files and wrote none. Cost: 0.39 s of CPU in 85.8 s and 1.45 s in 316.4 s, 0.45 and 0.46 percent of one CPU |
| `impact` | Six deployments, every visit functions, the manifest of each records who was attached. [What the accepted run recorded](#the-three-arms) |
| `screens` | 10 pages of the loops and 9 of the pass, each made again from its stream with the same bytes, and 19 pictures of 1920 by 3000 pixels, drawn by `/snap/bin/chromium` without a display and without the GPU |
| `records` | `live_gui.json` and `gui_impact.json` |

Behind the driver the gate runner counted 615 lines in the stream of the loops and the same number in the last word of its server, found one attachment in `gui.log`, compared the SHA-256 of the stream with the one that `screens.json` names, and wrote the page of the wrap, record 459, again with the same bytes. `python -m ocudu_cuda_isac.telemetry --verify` found every count of the 32 scorecards in the stream that the page showed, 3,220 integers, with no fault of the feed: the oldest held value 77.5 s against 180 s, the longest transition 9.0 s against 30 s and the longest visit 11.5 s against 120 s.

**Who was attached.** The viewer of the pass, of the loops and of the two remote arms is a Chromium-family browser on Linux on the second machine, by its user agent. What the Spark sees of its connection is a socket of the user of the deployment that no process this user can inspect holds, which is what a connection that the SSH daemon forwards looks like, so the declared place is not contradicted. The viewer of the two local arms is a Firefox on the Spark, and the server saw its connections come from the process `firefox`. No viewer lost a frame in any of the six deployments with a page.

### The picture

`docs/demo/live_gui_concurrent.png` is `live_gui/screens/continuous/04-concurrent.png` of the accepted run, as the gate archived it: 909,272 bytes, SHA-256 `124a52e51d8e8ab83987587f222eeafb1140ab6ded18e5aafaf626c78556eb30`, which `screens.json` of that directory names. It is the page at record 524 of the loops, in loop 3, the record in which `0003/concurrent` got its verdict: 960 of 960 blocks decoded to the original bytes, the decision `Present`, and 1,764.6 us in the median of 320 windows from the first sample to the decision. The Spark drew it with a headless Chromium, without a display and without the GPU, behind the deployments. `python scripts/serve_gui.py --live DIR --snapshot 524 --output FILE` writes its page again from `kpi.jsonl` of the deployment, with the same bytes.

## Performance validation

Recorded and not graded. The gate grades that the page shows what the stream holds and that its server stays out of the deployment. This section reads the raw records of the accepted run for what a page beside a deployment must leave alone: the time of a sensing window and of a PUSCH job.

The control is the accepted Sprint 4.4 run: one day earlier, on the same Spark and the same builds, with the aggregator and without a page. Both runs were read with `summarize_demo_results.py`, from the decision line of every window and the release line of its last slot, so both columns have one method. Two values of the Sprint 4.4 column differ by 0.1 us from those that its documents print, 9.2 and 10.4 us, which add the medians of the steps.

**The time of a window by owner.** The cuSense-like branch on the native runtime beside the receiver, two MPS clients, scenario `concurrent`: the three graded loops, 960 windows, none late. A value is the median of the three visit medians, in microseconds.

| Owner | Step | With the page | Without it |
|---|---|---|---|
| Air time | First to last contributing sample: three uplink slots | 1,354.4 | 1,354.4 |
| Air time | Last sample to the end of its slot, which is the release | 71.4 | 71.4 |
| RAN | Release to the start of the decode | 9.3 | 9.3 |
| RAN | PUSCH service of the last slot: the CUDA PUSCH processor, start to callback | 175.6 | 177.8 |
| Transport | Callback to the record 0.8, publication 4.2, the consumer 0.1, the window to its submission 5.6 | 10.8 | 10.5 |
| ISAC | Ingest 20.8, kernels 6.1, the model on the TensorRT engine 98.1, detector and decision 16.1 | 141.1 | 140.7 |
| | First sample to decision | 1,764.6 | 1,764.2 |
| | Its 99th percentile, the largest of the three visits | 2,240.3 | 2,086.0 |
| | Its maximum, against the deadline of 5,000 us (proposed) | 2,770.1 | 2,315.5 |

Of the latency with the page, air time is 80.8 percent, the PUSCH chain 10.5, transport 0.6 and the sensing chain 8.0. After the last sample a window needs 410.1 us, 409.8 us without the page: the rest of the slot takes 17.4 percent of it, the PUSCH chain 45.1, transport 2.6 and the sensing chain 34.4. The steps in the table are those with the page; without it they are 0.8, 4.2, 0.2 and 5.2 us of transport and 20.3, 6.1, 98.1 and 16.0 us of sensing.

| Scenario, median of the three graded visits | First sample to decision | Sensing chain |
|---|---|---|
| `ai_only`, the sensor alone on kept estimates | 1,501.5 us, and 1,498.1 us without the page | 142.1 us, and 140.3 us |
| `concurrent`, two MPS clients | 1,764.6 us, and 1,764.2 us | 141.1 us, and 140.7 us |
| `time_slicing`, the same two processes without MPS | 1,845.5 us, and 1,840.0 us | 219.6 us, and 217.1 us |

**The PUSCH service of every job.** The median of the 960 jobs of a visit, as the median of the three graded visits, in microseconds.

| Scenario | With the page | Without it | Difference |
|---|---|---|---|
| `dsp_only` | 175.7 | 179.3 | -3.6 |
| `capture_only` | 178.5 | 178.0 | +0.5 |
| `concurrent` | 177.4 | 178.8 | -1.4 |
| `reference_runtime` | 179.4 | 178.2 | +1.2 |
| `time_slicing` | 175.6 | 179.7 | -4.1 |
| `consumer_exit` | 182.1 | 178.9 | +3.2 |
| `consumer_restart` | 181.4 | 180.0 | +1.4 |

The seven differences have a mean of -0.4 us. In the loops 270 of 26,880 jobs ended beyond the allowance of 500 us and 33 releases were skipped, against 198 and 46 without the page; in the pass 42 of 6,720, against 46.

**What runs beside the timed processes.** Both derived processes run on the CPUs of the tools, 0-2 and 10-14, with no visible device.

| Process | Share of one CPU in the loops | What it did |
|---|---|---|
| Aggregator of the stream | 1.50 percent: 4.61 s of CPU in 307.5 s. 1.49 percent without the page | 615 records. A tick takes 1.8 ms in the median while a schedule runs and 8.9 ms at most, and up to 105 ms in a transition |
| Page server | 0.46 percent: 1.45 s of CPU in 316.4 s | 615 frames to one viewer through the tunnel, none left unsent, none lost |

While a schedule ran the GB10 drew 10.85 W in the median and 14.73 W at most as `nvidia-smi` reports it, at a utilization of 2 percent in the median and 20 percent at most, and the hottest zone of the host reached 60.2 C. Without the page: 10.66 W, 14.64 W, 1 and 19 percent, 58.9 C. A visit of `concurrent` takes 11.1 s in both runs, of which the schedule is 1.6 s.

**What this shows.** No median moves with the page: the latency of a window by 0.4 us, the sensing chain by 0.4 us, and the PUSCH service of a scenario by -4.1 to +3.2 us, which is what two visits of one scenario differ by.

**What it does not show.** The tails of this run are longer than those of the Sprint 4.4 run: the 99th percentile of the window latency by 154 us, its maximum by 455 us, and the share of jobs beyond the allowance is 1.00 percent against 0.74. One run with the page and one without are not a sample of sessions. The arms of this gate ran in one session, and there the share is largest without the page: 1.47 percent with the page off, 0.59 with it on the second machine and 0.74 with it on the Spark. A designed comparison is a requirement of the S4.6 card.

**A sensing chain that is slow as a whole.** In 6 of 38 visits of `ai_only` and `concurrent` in the two accepted runs the median of the sensing chain is 177 to 253 us, where the other 32 lie between 137 and 143 us. The step that grows is the ingest, 73 and 99 us against 20, or the model on the engine, 102 to 153 us against 98. Four of the six are in this run: the last `ai_only` of the loops, one visit of the second deployment with the page on the Spark and both visits of the last deployment without a page. Two are in the Sprint 4.4 run, which had no page. The page does not explain it. It is what moves the cuSense boundary of the arms, and S4.6 explains it before it sets a level for the sensing chain.

## The tail beside the page

A decision line carries the time at which the last record of its window was published on the ring and the time at which the spinning consumer saw it. That wait is 0.1 to 0.5 us in the median of a visit. A gap is a window whose last record waited more than 100 us. Sprint 4.4 found five and left their cause open: [gaps of the consumer](KPI_STREAM.md#consumer-gaps-beside-the-aggregator). This sprint counts them per visit and per arm.

| Where, with the native sensor beside the aggregator | Visits | Windows | Over 100 us | Over 1 ms | Late windows |
|---|---|---|---|---|---|
| Page on the second machine: the pass, the loops and two arms | 19 | 6,069 | 4, in 4 visits | 1 | 1 |
| Page on the Spark: two arms | 4 | 1,272 | 0 | 0 | 0 |
| No page: two arms | 4 | 1,266 | 0 | 0 | 0 |
| The accepted Sprint 4.4 run, no page | 21 | 6,704 | 2, in 2 visits | 2 | 1 |

| Gap | Wait of the last record | Latency of the window | The last tick of the aggregator began |
|---|---|---|---|
| Loops, `0002/ai_only` | 3,537.3 us | 5,090.0 us against 5,000 us: late | 197.8 ms before the gap |
| Loops, `0003/ai_only` | 759.1 us | 2,300.3 us | 346.1 ms |
| Loops, `0003/concurrent` | 429.9 us | 2,219.0 us | 121.9 ms |
| Arm `01-page_remote`, `0000/concurrent`, the warm-up loop | 469.2 us | 2,268.0 us | 287.2 ms |
| The pass by hand before the gate, `0000/concurrent` | 297.7 us | 2,104.6 us | 424.3 ms |

**What the counts say about the page.** Nothing. All four gaps of the gate lie in deployments with the page on the second machine, and those hold 71 percent of its windows: four gaps that fell on the windows at random would all lie there one time in four. The Sprint 4.4 run holds two gaps without any page. The late window is the one late window of the native sensor in the gate, 1 of 8,607, and its visit functions: the levels are proposed and grade nothing.

**What the five gaps say about the cause.** No tick of the aggregator overlaps one, as in Sprint 4.4. They begin 122 to 424 ms after the start of the last tick, across the half second between two ticks, where the five of Sprint 4.4 began 9 to 121 ms after one. The relation to the tick did not repeat, and nothing should be built on it. The PUSCH job of the window took its usual time in the three windows that have one, 171.5 to 185.2 us. What the five share lies behind the wait: every step of the sensing chain is slower than the median of its visit, the model 103.4 to 103.5 us in all five against 98.1 to 98.2 us, the detector and decision 19.1 to 21.2 us against 15.5 to 16.1 us, and the ingest 37.8 to 61.7 us against about 20 us in the four visits that are not slow as a whole. A thread that was taken off its CPU and comes back to cold caches looks like that. It is a lead and not a finding: S4.6 traces the thread of the sensor before it calibrates a deadline.

## What the first showing taught

The gate and the pass by hand before it were the first runs of the page with a person. Four things in their records are about the person and not about the measurement. Each is a requirement of the S4.6 card, and none touches a timed path.

1. **The Spark has an address and no name.** The runner prints `ssh -N -L 8765:127.0.0.1:8765 spark-ecf8`, built from the host name. The Spark of this project has a static address and no DNS entry, so the command that works is `ssh -N -L 8765:127.0.0.1:8765 USER@ADDRESS`, with the account and the address of that host, or the printed one with an entry in `~/.ssh/config`. The manifest of every deployment of the accepted run holds the printed form.
2. **A page fills as the list is visited.** In the pass by hand the page attached 5.7 s after its server had started and before the first visit. It was closed and loaded again 16.7 s and 19.1 s later, when one visit was counted and most figures still said `none yet`. The server recorded three attachments and no refusal, each from the newest frame: the third took 121 frames to the end. Nothing had failed to connect. In the gate the page was opened once and each deployment has one attachment.
3. **A page that is not in front may not ask.** A page whose stream has ended asks every 3 s for the next one. The page of the second machine did so through the first arm on the Spark, 19 refusals in 57 s, each counted and none holding anything up. It then asked twice more and not again for 205 s. The second remote arm therefore waited 149.8 s for its page: 76 s until the page of the Spark was closed, and 74 s until the page of the second machine asked again. A browser slows or stops the timers of a tab that is not in front, and a machine that sleeps stops them; the record cannot tell which it was. Bringing the tab to the front or reloading it attaches it at once.
4. **A browser that stays open on the Spark is in every arm.** [What these arms could not show](#the-three-arms).

Two things in the terminals of that day need no change. `ssh` prints `open failed: connect failed: Connection refused` each time the page asks while no server listens on the Spark. And the gate deploys eight times, the pass, the loops and six arms, each with a server of its own on port 8765, so the lines `run_demo: page:` repeat; the directory at the end of the line `its server ended` says which deployment it was.

## What a development host showed

On 2026-11-30, on two cores without a GPU. None of it is a showing.

- The unit gate passes 39 cases in 14 s on Python 3.11, 3.12 and 3.13, on the standard library alone.
- The driver as a rehearsal passes 8 of 8 cases and 22 of 22 checks with its hardware gate open, in about one minute behind its controls: the real runner, the real aggregator and the real page server as processes, the real `sense_host` of the host twin, the launcher double in place of the receiver, a reader in a thread in place of each browser, and a program that writes a picture in place of the browser that draws.
- In that rehearsal the server of the loops sent 32 frames for 32 records with none left unsent, its digest was made again from the stream, and it used about one percent of one CPU.
- A headless Chromium opened the served page and requested `/` and `/events` and nothing else. Left open, it followed the next stream that its address served, without a reload. A page that said `local` at a server that took remote pages was refused and counted.
- The screens of the rehearsed loops were drawn by that Chromium: ten pages, ten pictures.

What that host cannot show: a browser through an SSH tunnel, what the process lookup sees of one, a browser on the GB10 with its graphics clients, a service time of the receiver, and whether a page moves the tail of the sensing latency.

## First run of the rehearsal on the Spark

On 2026-12-01, on the commit of the build, before the gate. The gate ran on the corrected tree later that day: [accepted on the Spark](#accepted-on-the-spark).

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

These are choices of this ticket. They are final with the acceptance of 2026-12-01.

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
- Calibrated bounds and service levels. Until Sprint 4.6 the page prints each with the status that the profile declares, and the settings of the page server keep the status `proposed`.
- The cause of the gaps of the consumer. The accepted run counts four in 8,607 windows, one of them late, and does not tie them to the page or to the tick of the aggregator: [the tail beside the page](#the-tail-beside-the-page).
- A sensing chain that is slow as a whole in 6 of 38 visits, with and without the page: [performance validation](#performance-validation).
- What a browser on the Spark adds to the GB10: the arm ran with a browser open in every deployment. [The three arms](#the-three-arms)
- The four things of the first showing with a person: an address for the tunnel line, a page that says that it is filling, a page that asks again when its tab comes to the front, and a browser that the gate starts and ends on the Spark. [What the first showing taught](#what-the-first-showing-taught)
- The graded showing on the held-out episodes, which closes Sprint 4.3.
