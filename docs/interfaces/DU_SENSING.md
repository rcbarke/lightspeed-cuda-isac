# The sensor beside the scheduled gNB

Implementation index I-04 of [the workshop plan](../dev/DEVELOPMENT_INFOCOM_WS.md#i-04), selector `du_soak`: a pass of [Sprint 5.3](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-3). Accepted on 2026-12-10 as a build acceptance: [the accepted run](#accepted-run). It builds the ring and the timed path on the DU of [Sprint 5.1](DU_GRANTS.md), the ledger that reconciles a launch, and the arms tap off, capture only and concurrent. No soak: the 30-minute runs, the consumer stall, the kill and the restart of the sensor stay with DT-03.

Sprint 5.1 captured the receiver's estimate on the DU with the capture core of [Sprint 5.2](NATIVE_ESTIMATE.md), audited, one capture at a time, and wrote what it kept when the DU had stopped. That left 3 and 5 percent of the admitted members of its two arms without an estimate, because a DU decodes the slots of an uplink burst back to back. This step publishes every estimate to [the observation ring](SNAPSHOT_RING.md) while the DU runs, and `sense_host` reads it as the second MPS client.

**What this family says.** The DU replays the stimulus classes of Sprint 5.1 and no episode. A decision of the sensor beside it carries the label `load_only` and is in no sensing count. The family states what sensing costs the scheduled gNB and how long the sensor takes there, and nothing about detection. The host is the gNB as Sprint 5.1 built and accepted it: behind the dummy radio unit of the pin and fed at the upper-PHY grid. Its lower PHY does not execute.

## Three arms

| Arm | The DU | Reads the ring |
|---|---|---|
| `tap_off` | `du_gnb` on its plan, as Sprint 5.1 launched it. No observer, no ring | Nothing |
| `capture_only` | The same, with an observer plan: the estimate of every admitted grant is published | `obs_tail`, which reads and releases every record and infers nothing |
| `concurrent` | The same | `sense_host` with the engine of the accepted Sprint 3.6 run, as the second client of the MPS server |

The audited tap of Sprint 5.1 is off in all three: the receiver has one tap, and an arm with an observer holds it for the ring. A plan that asks for both is refused before the DU starts. All three arms run under the one MPS daemon, so that the arms differ in the observer and its consumer alone.

## The observer pool

`native/ocudu_adapter/du/soak/obs_pool.h`, host-free: the standard library, the ring and the capture core of Sprint 5.2 for its layout, its validity scan and the producer's view. No OCUDU and no CUDA.

| Step | Thread | What happens |
|---|---|---|
| Admission | The radio unit, before the grid of a slot is handed over | One credit or a counted drop. Without a credit no estimate is copied, and the grant is dispatched as before: nothing in the pool can hold a dispatch back |
| Tap | The thread that demodulates | Finds the open capture of its PDU by RNTI, frame and slot, compares what the receiver reports with the grant, and submits one asynchronous copy into the staging of that credit. No lock, no wait, no exception. An estimate of a PDU without a capture is counted and never copied |
| Completion | A thread of the receiver, when the result of the decode arrives | Asks the event of its copy for its state, without waiting for the device, sets the validity bits and publishes |

**Credits.** A credit is the page-locked staging of one estimate and a place in the order of publication. Their count is the slot count of the ring, 8 here: a window of three records held in place, one uplink burst and one more. A record the consumer has not released holds a slot, and a capture that is open will need one: the two together never exceed the ring.

**The admission probes the ring.** The producer of the ring gives one slot at a time and knows what the consumer released only when it is asked for a slot. The admission therefore acquires a slot, reads the depth the ring reports and gives the slot back. A full ring is then a drop at the admission, before the copy, and the ring counts it as its own. The probes are counted, and the report sets them beside the count of slots the ring took back.

**The copy lands in staging.** Sprint 5.2 lets a timed copy land in its slot. A DU has more than one capture open and the ring one slot at a time, so the copy of a credit lands in the staging of that credit and is copied into its slot at the publication: 12,288 bytes for the allocation `wide`, 104,832 at `ota_100mhz`. The copy stream is `producer`, because only a copy on the producer's own stream is ordered before the next PDU of the same demodulator. Each credit has its own completion event.

**Records are published in the order of their slots.** The sensor reads a window slot by slot, and a record of an earlier slot behind a later one begins a new history there. A completion that arrives ahead of an earlier one waits for nothing and publishes nothing: the earlier completion publishes both. A capture whose result never comes ends as `failed` with the reason `no_result` after `expire_slots`, 64 slots, so that it cannot hold the ones behind it.

**Epochs.** A consumer that attaches begins a new epoch of the ring, and the ring reclaims what the one before it held. Every capture that was open then is abandoned with the reason `epoch`, and its credit gets a new generation. A completion names the generation it was admitted under, so one of an old epoch is counted as stale and releases nothing. The thread of the radio unit reads the control channel of the ring at most every 5 ms, and never between a try_acquire and its publication store.

**The timed mode, and no other.** No digest, no text and no allocation between the admission and the publication store. The unit case `no_allocation` counts both over 200 grants.

**Locks.** The tap takes none. The admission and the publication take one spin lock for a few loads and stores and for the copy of one record into its slot. `lock_spins` of the report counts how often a thread found it taken.

## The record

One `obs/v1` record per published estimate, stage O3, layout `ocudu_o3_fp16`, as [the observation page](OBSERVATION.md) defines it. Evidence `timed`, digest kind none.

**A partial-band grant lies at its block offset in the frame of the cell.** The payload holds the blocks of the grant alone. The header places it: `first_subcarrier` is twelve times the first block of the grant in the carrier grid. A grant of blocks 10 to 41 lands at subcarrier 120 with 384 subcarriers. A sensing plan that reads the whole carrier, 612 subcarriers at `demo_20mhz`, places the record there and finds the rest of its frame invalid: this is the placement the sensing core has had since Sprint 3.6, so no reader changed.

- *What follows for the decisions.* The allocation `wide` covers 32 of 51 blocks, 63 percent of the frame the model reads. The specification of the cuSense-like model asks for a valid share of 0.9, so the decision of a complete window ends with the status `invalid`. Ingest, kernels and engine ran for it, with every time mark, which is what this arm measures. A decision with the status `ok` would say nothing more here: no episode is replayed.
- *Join keys.* `episode` is zero. `opportunity` is the sequence of the grant in the ledger, and `grant` the index of its member plus one. `absolute_slot` is the ledger's.
- *Sample times.* Those of the slot and its DM-RS symbols, by the rule of the sensing core, which refuses a record with other ones. The unit case `block_offset` compares the two functions.
- *Host block.* The layout of the staged harness, so that the readers of an archive read it: the sequence of the grant, the cell, the generation of the grid, frame and slot, and the time of the tap.

## The device side

`soak/ring_handoff.cpp`, in `du_gnb` alone and only in the build with the route to the receiver's estimate. It holds the ring, the staging, one event per credit, the pool and the tap. The receiver's side of Sprint 5.1, `phy_handoff.cpp`, hands over in four places and is otherwise as it was accepted:

| Where | Call |
|---|---|
| Before the O-DU low is built, once the DU low of the pin exists | `prepare_observer`: creates the ring, waits for its consumer, registers the tap |
| The radio unit, before the first symbol of a slot | `observe_grants`: one admission per dispatched grant |
| A result of the upper PHY | `observe_result`: the completion |
| After the DU has stopped | `finish_observer`: settles the pool, tells the consumer that no record follows, writes the records |

A run whose environment names no observer plan is the run of Sprint 5.1, and each call returns at once. The DU waits for its consumer before it starts: a timed record exists in a slot of the ring only. Where none attaches within `attach_ms`, the process ends with status 2 and says so. A build without the route refuses an observer plan the same way.

**The plan.** `du-plan/v1` is unchanged. An arm with a ring names a second file in `ISAC_DU_OBSERVER`:

| Field of `du-observer/v1` | Contents |
|---|---|
| `run_id`, `arm` | Those of the plan of the DU, or the run is refused |
| `label` | `load_only`. Another label is refused |
| `socket` | Where the control channel of the ring listens |
| `credits` | 2 to 64, a power of two |
| `attach_ms`, `drain_ms` | How long the DU waits for its consumer, and for it to release the last records |
| `timeout_us`, `expire_slots`, `service_us` | How long a completion asks for its copy, when a capture without a result ends, how often the control channel is read |
| `copy_stream` | `producer` |

## Files of a launch

Beside the files of [Sprint 5.1](DU_GRANTS.md#files-of-a-run), in the output directory of the plan:

| File | Schema | Contents |
|---|---|---|
| `observer.jsonl` | `du-observation/v1` | One line per dispatched member, under the key of its grant: its outcome with the reason, its credit and generation, how many captures were open and how many records the ring held at its admission, its ring epoch and sequence, the place of its record, and seven times of the monotonic clock |
| `du_observer.json` | `du-observer-run/v1` | The counts of the pool and of the ring, the consumer, the copier, what the ledger counted behind its close, and four reconciliations |

A line ends in one outcome: `published`, `dropped` (no credit), `absent` (the receiver reported no estimate), `refused` (an estimate of another allocation), `failed` (`submit`, `copy`, `timeout`, `no_result`) or `abandoned` (`epoch`, `run_ended`).

Reader and second implementation: `src/ocudu_cuda_isac/episodes/du_sensing.py`, on the standard library. `reconcile` counts the lines again and sets them beside the report, the ring and `grants.jsonl` with `radio.jsonl`:

- every dispatched member has one line, and no line is of another grant;
- the outcomes of the lines are the counts of the pool, and none is pending;
- every credit that was taken came back, and none is open at shutdown;
- the ring published as many records as lines are published, and took back as many slots as the admission probed;
- every published record lies at the blocks of its grant, holds no hole, and has its time marks in their order;
- the records of an epoch have consecutive ring sequences in the order of their slots.

**Behind the close.** The scheduler issues grants for about a quarter second behind the close of the ledger. The ledger counts them as `after_close`, the pool counts the estimates of their decodes apart from the other estimates without a capture, and their results attach to nothing. The driver writes the three counts under each arm.

## Windows

`windows` of the reader takes the window slots of every TDD period, 7, 8 and 9 of ten, from the first to the last period in which a member was admitted. A window is complete when every one of its slots has a published record, all in one epoch of the ring. Every other window is ineligible and counted under the reason of its first slot that is not published:

| Reason | The slot |
|---|---|
| `no_grant` | The scheduler issued nothing for it |
| `outside_set` | The scheduler gave it to a grant outside the set. The reasons of those grants are counted beside it |
| `late`, `not_dispatched` | Its grant came too late, or was admitted and never dispatched |
| `not_captured` | Its estimate has another outcome than `published` |
| `other_epoch` | Its records lie in two epochs of the ring |

On the DU, slot 19 of every frame lies beside the PRACH and is no member, so the window of the second half of a frame is ineligible as `outside_set` with the reason `prb`, and a slot with UCI is the same with the reason `uci`: [what the cell issues](DU_GRANTS.md#accepted-on-the-spark).

**One decision for every complete window.** `sensor_account` sets the lines of `decisions.jsonl` whose window ran on the device beside the complete windows, by the slot that triggered each: none without a decision, none decided twice, and no decision of a window that is not complete. `detection_count` refuses a line with the label `load_only`.

## Launcher

`scripts/run_du.py`, a tool of the study. It starts the consumer first and waits for a sensor to be warm, starts `du_gnb` with both plans in its environment, reads the client list of the MPS server until one reading names every CUDA process of the arm, stops a DU that does not close, and records every process. It reads the MPS control and the command lines of `scripts/run_m1.py` and changes neither. I-05 adds the sharing controls to these arms, and I-11 launches them at the second cell.

## Gate

```bash
python tests/unit/test_du_soak.py             # unit gate: CMake and a C++17 compiler, no OCUDU build
python tests/unit/test_du_soak_driver.py      # the driver with --plan, and its configuration
make check-i04                                # on the DGX Spark: minutes, no acceptance
make accept-i04                               # on the DGX Spark
```

| Step | What it checks |
|---|---|
| Unit gate | The pool built on its own, without a warning, with eight cases: `two_credits`, `old_epoch`, `block_offset`, `back_to_back`, `reconcile`, `no_allocation`, `threads`, `refusals`. The windows, the label, the reconciliation and the plan in Python. The four places of the hand-over, each inside the part that the build with the route compiles |
| Build | Both adapters and the DU, because their receipts bind every file of the adapter tree. The cases of the pool run in each |
| Driver, `tests/integration/du_soak.py` | `build`, `grant_set` and `stimulus` of the accepted driver of Sprint 5.1, loaded as it is. `sensor`. One case per arm. `payloads`. `record` |
| Guard | `static` first, `built` behind the builds and `deployed` last: the patch adds native files |

The demonstration suite is not run by this gate: it is owed when stage W2 ends.

**The three cases of the card, in the native unit target.** `two_credits` runs the ledger of the DU beside the pool: with two credits and a consumer that releases nothing, three grants are offered, delivered and dispatched, the first two publish, the third drops observer work without a copy, and the ledger counts three dispatches and three completions. `old_epoch` kills the consumer, attaches another, gives the credit of the abandoned capture to a grant of the new epoch and then injects the completion of the old one: it is counted as stale, the new capture stays open, and only its own completion publishes. `block_offset` reads the record of blocks 10 to 41 off the ring at subcarrier 120.

**What the driver records and does not grade.** Per arm, each as a distribution with its sample count: from the grid of a slot to its result, for the members and for every result; the tap inside the decode; the publication behind the result; from the tap to the publication store; the sensor's time from the last record of a window, by its notification, which is the cuSense boundary, and by its publication; and the high-water marks of the pool. `du_sensing.json`, schema `du-sensing/v1`, holds the three arms side by side with `"graded": false`. It also holds the first launch on the host with a count of the seam `scheduler_attach` above zero, as [Sprint 5.1 asks](DU_GRANTS.md#accepted-on-the-spark).

**The shipped configuration.** `configs/integration/du_soak.json`: `demo_20mhz`, the allocation `wide`, 3,000 declared grants per arm, about five seconds at the 600 grants a second of the cell, a ring of 8 credits, and the window 7, 8, 9 of ten. It expects 1,500 admitted members and 100 complete windows per arm with a ring: the accepted run of Sprint 5.1 admitted 71 to 74 percent of its grants.

## Accepted run

`make accept-i04` passed on `spark-ecf8` at commit `c0f19c9`, run `i04-spark-ecf8-20261210T162852Z`, on 2026-12-10 (UTC), in 3 min 36 s: 28 unit cases of the step with none skipped, 9 of 9 cases and 39 of 39 checks of the driver, hardware gate closed, 62 PASS, 13 NOTE and no FAIL. The control adapter and the O3 adapter were rebuilt with 129 tests each and the DU with 139, without a compiler warning; `du_gnb` is `e38fdfa37e58`.

| | `tap_off` | `capture_only` | `concurrent` |
|---|---|---|---|
| Offered grants, each once in both record files | 3,000 | 3,000 | 3,000 |
| Admitted members of `wide` | 2,210 | 2,147 | 2,236 |
| Decoded to their bytes, and failed their CRC as the fixture says | 1,894 and 316 | 1,840 and 307 | 1,917 and 319 |
| Too late, or without a result | 0 and 0 | 0 and 0 | 0 and 0 |
| Lines of the observer, all published | | 2,147 of 2,147 | 2,236 of 2,236 |
| Credits taken and returned, open at shutdown | | 2,147, 2,147, 0 | 2,236, 2,236, 0 |
| Most captures open, most records held, of 8 credits | | 2 and 1 | 2 and 3 |
| Windows, complete | | 1,000, 242 | 1,001, 249 |
| Ineligible: `outside_set`, `no_grant` | | 757 and 1 | 750 and 2 |
| Decisions, for the complete windows | | | 249 for 249, one each |
| Clients of the MPS server | `du_gnb` | `du_gnb` | `du_gnb`, `sense_host` |

**Recorded and not graded.** One launch of about five seconds per arm. Times in microseconds: median, 99th percentile, longest.

| Time | `tap_off` | `capture_only` | `concurrent` | Samples |
|---|---|---|---|---|
| Grid of a slot to its result, members | 236.3, 696.4, 1,024.7 | 248.6, 717.5, 779.5 | 248.3, 712.9, 993.3 | 2,210, 2,147, 2,236 |
| The tap inside the decode | | 4.8, 33.0, 69.6 | 4.7, 10.0, 62.1 | 2,147, 2,236 |
| The publication behind the result | | 5.1, 9.6, 26.0 | 4.9, 8.6, 45.0 | 2,147, 2,236 |
| From the tap to the publication store | | 129.4, 554.0, 602.5 | 129.9, 555.7, 854.7 | 2,147, 2,236 |
| The sensor, from the notification of the last record of a window | | | 141.6, 243.6, 303.2 | 249 |

- *How to read them.* The medians of the three arms lie within 13 us of each other, and the two quick checks of the same hour moved the median of one arm by 8 us: 244.7 and 246.1 us with the tap off, 247.3 and 255.4 us with capture only. One launch per arm states no cost of the observer. I-11 repeats the arms and grades nothing either; a difference between arms is claimed where the repeats bear it.
- *From the tap to the publication.* About 130 us in the median is the rest of the decode: a record is published when the result of its grant arrives, and the copy had ended by then on the first request in every case (`polls` is 1 for every record). The observer's own share is the tap and the publication, under 10 us together in the median.
- *The lock of the pool.* A thread found it taken once in the arm `concurrent` and never in `capture_only`.
- *Every decision is `invalid`, as the page says above.* 3,072 of 4,896 elements of a window hold a valid sample, 63 percent against the share 0.9 of the specification. The receiver of the DU reports the chain of steps the model was trained on, so no window was answered without device work.
- *The sensor's other answers* are those of a consumer that sees every record: 1,736 lines of a window that is filling, 737 gaps of one slot and 15 of two, which are the windows that the census counts as ineligible.
- *Behind the close.* 146 grants were issued behind the close of the ledger in each arm, and 143 to 145 results attached to no grant. The pool counted 143 and 145 estimates behind the close and copied none.
- *The correction of the attach order has acted on the Spark.* The seam `scheduler_attach` counted one call in the arm `concurrent` of the quick check `i04-check-spark-ecf8-20261210T162734Z`, the first count above zero on this host, as [Sprint 5.1 asks to be recorded](DU_GRANTS.md#accepted-on-the-spark). The launch closed and passed every check. The three arms of the accepted run counted none.
- *The demonstration.* `built` found the six tools of the O3 adapter with the bytes of the baseline, and `deployed` ran its 16 visits: 13,432 of 13,432 blocks decoded, and the medians of the scenario `concurrent` are 178.8 us for the PUSCH service and 146.2 us for the cuSense boundary, 178.4 and 150.2 in the baseline.

**The two quick checks before it.** The first failed on one check of 39, `concurrent decisions`, in about three minutes: the reader of this step matched a decision to its window by a field `slot` of the trigger, and `sense_host` names it `absolute_slot`. The fixture of the unit case had been written with the same wrong name, so the unit gate passed. The correction is two lines, was replayed on the records of the failed check before it was delivered, and the fixture now has the trigger as `sense_host` writes it. The second check passed. Nothing native changed between the two. [What the tests of this step taught](../dev/TESTING.md#the-parts)

## Readings of the card, to confirm

The gate passed with these five readings, and none was objected to before the acceptance. Each stays open to a later patch.

1. **New files, and four calls.** The card asks for new files under `native/ocudu_adapter/du/`. The pool, its device side, its plan reader and its cases are new, in `du/soak/`. `phy_handoff.cpp` gained four calls and one include, each inside the part of the build with the route, and `du/CMakeLists.txt` gained the directory. No other accepted source changed, and the build of `du/` on its own still holds the cases of Sprint 5.1 alone.
2. **The observer pool of S3.2 is the ring's credit rule.** Sprint 3.2 built the fixed-capacity ring with cumulative credits. What this step adds on top of it is the part a DU needs: more than one capture open, each with a credit.
3. **The frame is the frame of the sensing plan.** A record is placed by its header, and no payload of 51 blocks is written for a grant of 32.
4. **The window census is the reader's.** The native side writes one line per grant. Which windows are complete is counted in Python from those lines and the grants.
5. **Every arm runs under MPS,** the arm without an observer as well.

## Left to the twin

The 30-minute runs with their temperatures, the controlled consumer stall, the kill and the restart of the sensor with its cost, the live feed of the radio side, the exported counters, and an episode replayed on the DU by absolute slot, so that a decision beside the scheduled DU is scored: DT-03, on the files of this pass. A copy that lands in its slot, without the staging, needs a ring that gives more than one slot at a time.

## Where to start when the gate fails

| Observation | First check |
|---|---|
| The DU ends with status 2 before it starts | `arms/<arm>/du.log` names the reason: no consumer attached within `attach_ms`, a plan with the tap `o3` beside an observer plan, or a build without the route. Then `consumer.log` |
| `reconcile` names dispatched members without a line | The account of the pool was full: `max_grants` of the plan reserves both |
| Every window is ineligible as `outside_set` | The reasons beside it. `uci` in slot 8 and `prb` in slot 19 are the cell's. Another reason is the declared set against what the scheduler issued: [if the scheduler issues other grants](DU_GRANTS.md#if-the-scheduler-issues-other-grants) |
| The sensor left answers and no decision | The answers are in the line of the check. `the window was estimated on ... another chain of steps than the model was trained on` means the receiver of the DU smooths or interpolates otherwise than the staged harness did: compare `producer_steps` of a record in `arms/capture_only/consumer/` with the specification of the artifact. It is a property of the launch profile and no fault of the pool |
| Decisions are fewer than complete windows, with `stale_skipped` answers | The sensor was overtaken: it never works through a backlog. It is the measured cost of the arm, and the build acceptance still asks for one decision per window: lower the load or report it |
| `dropped (no_credit)` lines | The consumer did not release in time. `held` and `open` of the lines say which of the two filled the ring |
| `failed (timeout)` lines | The copy did not end within `timeout_us` of its result. `late_copies` counts those that ended later |
| The arm may not carry the label MPS | The reason holds the client list. `make mps-status`, then whether the DU inherited another pipe directory |
