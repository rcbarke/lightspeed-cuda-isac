# Native adapter for DeepSig-OCUDU

This directory holds the project's native code for the pinned OCUDU receiver and its build wiring. It is built out of tree against the OCUDU build that Sprint 1.1 accepted. Nothing here writes into the OCUDU source or its build directory. Sensing algorithms do not live here. They stay in the host-free core so that the Aerial adapters can reuse them. [Port contract](../../docs/architecture/ABLATIONS.md) | [sprint cards](../../docs/dev/DEVELOPMENT.md)

## Build

```bash
python scripts/native_adapter.py build      # or: make adapter-build
python scripts/native_adapter.py verify
```

The builder reads the compile flags (`flags.make`) and the link line (`link.txt`) of `pusch_e2e_pipeline_test` from the accepted build and writes them to `build/ocudu-adapter/ocudu-pin.cmake`. `CMakeLists.txt` includes that file and defines the interface target `ocudu_pin_fixture`. A target that links it compiles with the pinned test's flags, apart from `-Werror`, and links the same OCUDU archives, so it runs the objects the Sprint 1 gates accepted. The builder then runs the adapter's CTest cases and writes `isac-adapter.json`, a receipt with the hashes of the executables, of every file in this directory and of the OCUDU build's recipe. `verify` refuses a build whose executable, sources or OCUDU build changed after the receipt.

The adapter is built a second time against the patched receiver of Sprint 5.2, into `build/ocudu-adapter-o3`, with `python scripts/native_adapter.py build --o3` (or `make adapter-build-o3`), after `python scripts/native_ocudu.py build --patched` built that receiver into `build/ocudu-spark-o3`. Only that build defines `ISAC_O3_ROUTE`, compiles `observer/estimate_tap.h` into `pilot_ls` and carries the identity of the patch series in its receipt. `pilot_ls --route` prints which receiver a tool is linked against. The build against the accepted Sprint 1.1 build has no route and refuses a plan that names an estimate.

The import needs the `Unix Makefiles` generator of the accepted build, the default of `make native-build`. On a development host without a Sprint 1.1 receipt, pass `--ocudu-build-dir DIR --no-receipt`.

The Spark built the adapter inside the accepted Sprint 2.1 run `s21-spark-ecf8-20261120T223232Z`. The import carried 17 compile options, among them `-mcpu=neoverse-v2`, the definition `ENABLE_CUDA`, 50 OCUDU archives and the CUDA 13.5 runtime libraries of the pinned link line. A CPU-only build of the same source has 48 archives and no CUDA library. The executable therefore needs the CUDA runtime to start, although the fixture requests host processors only. GCC 13.3.0 compiled `grant_fixture` without a warning, both CTest cases passed, and the receipt names the executable `7a0e1c8ec1a0` and the pinned test `e49b2b81e28a`, the one Sprint 1.1 accepted. Configure, compile, link and test finished within 20 seconds of the gate's start. Later native targets reuse this route, so a new adapter never rebuilds OCUDU and the accepted Sprint 1 build stays the control.

## Contents

| Directory | Ticket | Contents |
|---|---|---|
| `fixtures/` | S2.1 | `grant_fixture`: reads a `pusch-grant/v1` record and its transport block, builds the transmit grid with the transmit chain of the pinned test and writes it in carrier coordinates. It can feed that grid, without noise, to the host PUSCH processor and compare the decoded bytes. [Grant record](../../docs/interfaces/GRANT.md) |
| `replay/` | S2.3 | `grid_apply`: reads a `grid-apply-plan/v1` file, applies `Y = g (sum(H X) + W)` with the grid gain of the episode into a pinned resource grid, reads each grid back and writes the stored grids with their descriptors. Its arithmetic, gain rules, owned grids and digest are in `replay_core`, which includes nothing of OCUDU. [Channel application](../../docs/interfaces/GRID_APPLY.md) |
| `receiver/` | S2.4 | `replay_pusch`: reads a `replay-pusch-plan/v1` file, fills each grid with the channel application of `replay/`, hands the same grid and the PDU of its grant to the host and to the CUDA PUSCH processor of the pinned source and compares the decoded bytes with the original transport block. Its outcome rule, its keys, its held grids and its owned output buffers are in `dispatch_core`, which includes `replay_core` and nothing of OCUDU. Accepted on the Spark, and the untapped control of the later sprints. [Receiver replay](../../docs/interfaces/REPLAY_PUSCH.md) |
| `observer/` | S3.1, S5.2 | `pilot_ls`: reads a `pilot-ls-plan/v1` file, or a `pilot-ls-plan/v2` file with the evidence mode and the ring of S3.2, decodes the receiver replay it names exactly as `replay_pusch` does, and before each decode hands a read-only view of the ready grid to the observer, which computes `H = Y conj(X) / |X|^2` on the pilots of the grant's sensing source: the stage O2. The estimate, the validated source, the validity bits and the observation record are in `observer_core`, which includes `replay_core` and nothing of OCUDU. Accepted on the Spark. The export of the receiver's own estimate follows in S5.2. [Pilot least squares](../../docs/interfaces/PILOT_LS.md) |
| `transport/` | S3.2, S7, S8 | `obs_publisher`: the producer glue of the observation ring. It sizes a ring for a plan, creates it with `native/obs_ring/`, lets the observer write a timed estimate straight into a slot and publishes it, or copies an audited observation in. It includes `observer_core` and `obs/ring.h` and nothing of OCUDU. `pilot_ls` links it. The transports of S7 and S8 arrive with their tickets. Accepted on the Spark, run `s32-spark-ecf8-20261121T204425Z`. [Observations on the ring](../../docs/interfaces/SNAPSHOT_RING.md) |
| `estimate/` | S5.2 | `estimate_core`: the capture of the receiver's own channel estimate, the stage O3, without the device. What a decode is expected to produce, which estimate is refused, where the copy lands, when a copy may be published and the account of every decode. It includes the cores above and nothing of OCUDU or CUDA, and its unit target uses a fake asynchronous producer. The device calls are in `observer/estimate_tap.h`, which is compiled only with `ISAC_O3_ROUTE`. [The receiver's own estimate](../../docs/interfaces/NATIVE_ESTIMATE.md) |
| `pacing/` | S4.1 | `pacing_core`: the pacer, which releases one job per scheduled uplink slot at an absolute time and never shifts a release, and the paced book, the job records of the ledger of `receiver/` with nothing allocated and no mutex taken per decode. It includes `dispatch_core` and `replay_core` and nothing of OCUDU. `pilot_ls` links it and runs it on a plan `pilot-ls-plan/v4` with a `pacing` object; `pilot_ls --pacing` prints that version. It also holds the rules of a lead-in and the first token of a paced book, so that `pilot_ls` decodes the first releases of a schedule once more ahead of it, in a book of its own, and the first use of the processor is no release; eleven unit cases in all. Accepted on the Spark on 2026-11-23 (UTC), run `s41-spark-ecf8-20261123T222740Z`: 8,640 of 8,640 releases of the timed arms released and decoded, none skipped and none overrun. [Paced clients under MPS](../../docs/interfaces/MPS_PACING.md) |
| `du/`, `ingress/` | S5.1, S5.4, S6.10 | Scheduler binding, split ingress adapters and the ZeroMQ channel broker |
| `srs/` | S6.9 (workshop step I-07) | `srs_stage`: writes the transmit grid of one SRS occasion with the low-PAPR sequence generator of the pinned source, forms the received grid of every opportunity of a `grid-apply-plan/v1` file with the channel application of `replay/`, and executes the SRS estimator of the pin on it, on the forced device path and on the host. The derivation of a resource, the least squares on the comb and the verdict of the unity channel are in `srs_core`, which includes `replay_core` and nothing of OCUDU. [SRS as a sensing source](../../docs/interfaces/CHANNEL_SOURCES.md) |
| `sources/` | S6.9 (workshop step I-09) | `source_fixture`: writes the transmit grid of every occasion of `ssb`, `pdsch_dmrs`, `pdcch_dmrs`, `csi_rs` and `prs` with the generators of the pinned source, forms the reference of `pucch_dmrs` from its pseudo-random generator, and proves that one with the DM-RS estimator of its PUCCH receiver on the unity channel. It applies no channel and computes no estimate: the replay of the step is offline. No tool of the demonstration links it. [The six further sources](../../docs/interfaces/FURTHER_SOURCES.md) |

`fixtures/`, `replay/`, `receiver/`, `observer/`, `transport/` and `estimate/` exist so far. The adapter also builds `native/obs_ring/`, which stands outside it because a sensor links the ring without the receiver build. A new subdirectory adds its targets with `add_subdirectory` in `CMakeLists.txt`. A target that needs OCUDU links `ocudu_pin_fixture`. A CPU-only unit target links only its module and its doubles: `replay/` builds that way on its own, with `cmake -S native/ocudu_adapter/replay`, and the unit gate `tests/unit/test_grid_apply.py` does so. `receiver/` builds its host-free core the same way, with `cmake -S native/ocudu_adapter/receiver`, and the unit gate `tests/unit/test_replay_pusch.py` does so. `observer/` does the same with `cmake -S native/ocudu_adapter/observer`, and the unit gate `tests/unit/test_pilot_ls.py` builds it that way. The receipt lists the four executables and every file of this directory, so a build from before Sprint 3.1 is refused and the gates rebuild. Sprint 3.1 adds files and edits none of `fixtures/`, `replay/` and `receiver/`: the three executables of Sprint 2 keep their bytes, and `make accept-s3.1` checks that against the receipt of the accepted Sprint 2.4 run.

## `pilot_ls`

```bash
build/ocudu-adapter/observer/pilot_ls --plan FILE --output-dir OUT [--only OPPORTUNITY_ID]... [--no-grids] [--phy-debug]
build/ocudu-adapter/observer/pilot_ls --self-test
```

`OUT` must exist and must not hold a result. The plan comes from `python -m ocudu_cuda_isac.episodes.pilot_ls plan` (version 1: mode `audit`, no ring) or from `python -m ocudu_cuda_isac.episodes.snapshot_ring plan` (version 2: the evidence mode `audit` or `timed` and the ring) and names a replay plan of `replay_pusch` by its hash. With a ring the tool creates the segment and its socket, waits for the consumer as the plan says, publishes one `obs/v1` record per observation and writes `OUT/ring/` with the account of the ring. In the mode `timed` it computes no checksum between its first fill and its drain and writes its files after the drain. The tool writes `OUT/ingress/` and `OUT/radio/` as `replay_pusch` does, `OUT/observer/` (one `obs-descriptor/v1` record, one payload and one validity mask per opportunity) and `OUT/native.json`. With the tap `none` it writes no observer directory: that run is the control of this executable. The exit statuses are those of `replay_pusch`. `--self-test` decodes a two-block grant on the host path with the tap off and on and starts no CUDA work. The adapter build runs it and the 11 cases of the host-free observer core as CTest cases, 48 with those of the other directories.

| File in `observer/` | Links OCUDU | Contents |
|---|---|---|
| `observer_core.h`, `observer_core.cpp` | No | The estimate and its order of arithmetic, the validated source and the rectangle of the payload, the validity bits, the slot times, the opaque keys, and the observer with its bound sources and its observations |
| `tests/observer_core_test.cpp` | No | Unit cases against the storage model of the grid |
| `observer_plan.h` | Headers only | Reader of the plan and of a sensing-source record with its arrays |
| `pilot_ls.cpp` | Yes | The dispatch loop and the pinned processors of `replay_pusch.cpp`, the tap, and with a plan of version 2 the timed loop and the ring |

| File in `transport/` | Links OCUDU | Contents |
|---|---|---|
| `obs_publisher.h`, `obs_publisher.cpp` | No | The ring a plan needs, the producer of one stream, the timed publication into a slot and the audited copy, the host block of the staged harness |
| `tests/obs_publisher_test.cpp`, `tests/alloc_count.cpp` | No | Six unit cases against a consumer in the same process, with a count of allocations and of hash calls in the timed path |

The observer only reads the grid, through the `o1_view` of a ready grid, and records an estimate only when the grid still has its readback digest afterwards. The estimate is compiled in the core with `-ffp-contract=off`, because its order of arithmetic is part of the interface. The tool computes none itself and is compiled like `replay_pusch`. `replay_pusch.cpp` is not edited: a later tap is added to `pilot_ls.cpp`. [Estimate, layout and record](../../docs/interfaces/PILOT_LS.md)

## `replay_pusch`

```bash
build/ocudu-adapter/receiver/replay_pusch --plan FILE --output-dir OUT [--only OPPORTUNITY_ID]... [--no-grids] [--phy-debug]
build/ocudu-adapter/receiver/replay_pusch --self-test
```

`OUT` must exist and must not hold a result. The plan comes from `python -m ocudu_cuda_isac.episodes.replay_pusch plan`. The tool writes `OUT/ingress/` (one `o1-grid/v1` descriptor and one stored grid per opportunity, as `grid_apply` does), `OUT/radio/` (one `radio/v1` record per planned decode and the decoded bytes of every CRC pass) and `OUT/native.json`. It exits with status 2 for a refused plan, before a processor is created or a file is written, and with status 1 when a decode did not complete or for any other error. A CRC failure is an outcome and not an error. `--only` decodes the named opportunities alone. `--self-test` decodes a two-block grant on the host path and starts no CUDA work. The adapter build runs it and the 12 cases of the host-free dispatch core as CTest cases, 34 with those of `fixtures/` and `replay/`.

| File in `receiver/` | Links OCUDU | Contents |
|---|---|---|
| `dispatch_core.h`, `dispatch_core.cpp` | No | The outcome rule, the byte comparison, the ledger of keys, held grids, owned output buffers and anomalies, and the dispatch of one grid to one decoder |
| `tests/dispatch_core_test.cpp` | No | Unit cases against doubles of a processor |
| `grant_pdu.h` | Headers only | Reader of a grant record, its hash, the coding of the pinned source and the PUSCH PDU |
| `receiver_plan.h` | Headers only | Reader of the plan |
| `replay_pusch.cpp` | Yes | The pinned processors behind the decoder interface, and the tool |

A processor is destroyed only after the workers are joined. A worker is still inside its task for a moment after the decoder's callback, and a processor that is destroyed in that moment is used after it is freed. `replay_pusch` declares a `joined_workers` guard after its processors for that reason. The loopback of `grant_fixture` does not, and a new target that owns a processor must. [Finding](../../docs/interfaces/REPLAY_PUSCH.md#findings)

## `grid_apply`

```bash
build/ocudu-adapter/replay/grid_apply --plan FILE --output-dir OUT [--no-prestore]
build/ocudu-adapter/replay/grid_apply --self-test
```

`OUT` must exist and must not hold a result. The plan comes from `python -m ocudu_cuda_isac.episodes.grid_apply plan`. The tool writes `OUT/ingress/` (one `o1-grid/v1` descriptor and one stored grid per opportunity), `OUT/prestore/` and `OUT/native.json`. It exits with status 2 for a refused plan, before a file is written, and with status 1 for any other error. `--self-test` runs the unit vectors through the pinned grid. The adapter build runs it and the 14 cases of the host-free core as CTest cases, 19 with those of `grant_fixture`.

| File in `replay/` | Links OCUDU | Contents |
|---|---|---|
| `replay_core.h`, `replay_core.cpp` | No | The kernel, the gain rules, the array reader, the owned grids and their states, the session, the readback digest |
| `tests/replay_core_test.cpp` | No | Unit cases against doubles |
| `pinned_grid.h` | Yes | The pinned resource grid behind the grid interface of the core |
| `replay_plan.h` | Headers only | Reader of the plan |
| `grid_apply.cpp` | Yes | The tool |

## `grant_fixture`

```bash
build/ocudu-adapter/fixtures/grant_fixture --grant DIR/grant.json --tb DIR/tb.bin --output-dir OUT \
    [--dmrs-reference crb0|prb0] [--no-loopback]
```

`OUT` must exist and must not hold a result. The adapter writes `x_native.c64`, the grid as little-endian complex64 `[tx_port, symbol, subcarrier]` over the whole carrier, and `native.json` with the PDU it used, the transport block size and coding that OCUDU derived, the grid statistics and the loopback result. It exits with status 2 for an invalid record and with status 1 for any other error. `--dmrs-reference prb0` reproduces the DM-RS reference point of the pinned test, which differs from PUSCH when the bandwidth part does not start at CRB 0. The integration driver `tests/integration/grant_fixture.py` runs the adapter and grades its output.

## `du_gnb` and the upper-PHY grid ingress (Sprint 5.1)

```bash
python scripts/native_du.py build      # or: make du-build
python scripts/native_du.py verify
ISAC_DU_PLAN=RUN/plan.json build/ocudu-du-o3/du/du_gnb -c RUN/gnb.yml
```

`du_gnb` is the gNB of the pinned source, `apps/gnb/gnb.cpp` compiled as it is, with the O-DU application unit of `du/` in place of the library of the dynamic split. It exists only in the build that `scripts/native_du.py` configures, `build/ocudu-du-o3`: that script reads the recipe of the target `gnb` of the patched receiver build and writes it to `ocudu-gnb.cmake`, beside `ocudu-pin.cmake`. The two adapter builds above hold the host-free cores of `du/` and `ingress/` and run their cases, and no tool of theirs links them. With a plan, `du_gnb` binds every grant of its scheduler to a stored grid and keys the result of its decode to that grant; without one it is the pinned gNB. [Contract](../../docs/interfaces/DU_GRANTS.md)

| File | Links OCUDU | Contents |
|---|---|---|
| `du/grant_core.h`, `du/grant_core.cpp` | No | The absolute slot of an epoch, the declared grant set, the ledger of offered grants with their terminal states, the records `du-grant/v1` and `du-radio/v1` |
| `du/du_session.h`, `du/du_session.cpp` | No | One run: the plan, the set, the stimulus store, the ledger, one feed per sector, the report `du-run/v1` |
| `du/tests/grant_core_test.cpp`, `du/tests/du_session_test.cpp` | No | Unit cases against doubles |
| `du/du_plan.h`, `du/du_runtime.h`, `du/du_runtime.cpp` | Headers only | Reader of `du-plan/v1`, and the one interface between the two sides of the binding |
| `du/sched_binding.h`, `du/sched_binding.cpp`, `du/du_high_wrap.cpp` | Yes | The scheduler's side: the uplink scheduling result of DU-high. It includes no header of a PHY, and the build compiles it with those headers removed from its include path |
| `du/phy_handoff.cpp`, `du/du_low_tap.h` | Yes | The receiver's side: the results of the upper PHY, and the capture of the receiver's own estimate. The upper PHY of the pin takes the notifier of its results once, so the DU low of the pin is handed on behind its own interface and the tap is in the one connection the pin makes |
| `du/tests/du_low_tap_test.cpp` | Yes | That DU low against the class of the pin that refuses a second connection: three cases of the DU build |
| `du/tests/du_handoff_stand.cpp` | Headers and one source of the pin | A stand for `phy_handoff.cpp`, linked with `--wrap` as the DU is. The unit gate builds it where the pinned source is present. No target of a build |
| `du/replay_unit.cpp` | Yes | The O-DU application unit and its factory, with the dummy radio unit of the pin behind the ingress |
| `du/tools/du_scheduler_symbols.cpp`, `du/tools/no_phy_headers.cmake` | Yes | The upstream symbols of the scheduler's side for the receipt, and the check of its dependency files |
| `du/pin/0001-sched-add-ue-to-slices-at-conres-ack.patch`, `du/sched_attach_hook.h` | The hunk is applied to one source of the pin | The correction of the pinned scheduler that `du_gnb` is built with, and what the corrected translation unit sees of the adapter: a marker it defines and a hook it calls. `scripts/native_du.py` applies the hunk to a copy of `ue_event_manager.cpp` in the build directory, and the object of the copy is linked into `du_gnb` in front of the scheduler's archive |
| `du/tools/linked_member.cmake` | No | Reads the link map of `du_gnb`: the corrected object is in the link, and the member of the archive that it stands for is not |
| `ingress/ingress_core.h`, `ingress/ingress_core.cpp` | No | The stimulus store, bound by hash, and the feed of one sector |
| `ingress/tests/ingress_core_test.cpp` | No | Unit cases against doubles |
| `ingress/upper_phy_grid.cpp` | Yes | The adapter at the upper-PHY grid: it stands in front of the symbol notifier of the radio unit |

**The scheduler of `du_gnb` holds one correction (2026-12-09).** The pinned scheduler takes a UE out of fallback mode without adding it to a slice when the configuration of the UE is confirmed before its contention resolution is acknowledged, and serves it no more. The test mode of the DU-high confirms in that order whenever the ConRes CE and the SDU of the RRC setup share a PDSCH, so a `du_gnb` without the correction serves its test UE or does not, by the slot in which the UE was created. The correction is one call in `ue_cell_event_manager::handle_harq_ind`. It is compiled into `du_gnb` and into nothing else: no file of the pinned source, no receiver build, no adapter build above and no patch of the receiver's series changes. The report of a run names the seam `scheduler_attach`, with `installed` where the corrected object is linked and the number of times the correction acted. [Contract](../../docs/interfaces/DU_GRANTS.md#the-corrected-scheduler)

**The observer pool of the DU (workshop step I-04, 2026-12-10).** `du/soak/` holds the pass of Sprint 5.3 that the workshop paper needs: `obs_pool`, a host-free core that gives every open capture of the DU a credit, publishes the receiver's estimate of every admitted grant to the observation ring in the timed mode and in the order of its slot, and reconciles its credits at shutdown, with the unit target `obs_pool_test` of eight cases; `ring_handoff.cpp`, its device side, which exists in `du_gnb` alone and only in the build with the route to the receiver's estimate; and `observer_plan.h`, the reader of the `du-observer/v1` file that a run names in `ISAC_DU_OBSERVER`. Every adapter build compiles the pool and runs its cases. No tool of the demonstration links it, and the build of `du/` on its own does not include it. [Interface page](../../docs/interfaces/DU_SENSING.md)

## `srs_stage` (workshop step I-07, 2026-12-11)

```bash
build/ocudu-adapter/srs/srs_stage --fixture --config FILE --output-dir OUT [--cuda]
build/ocudu-adapter/srs/srs_stage --plan FILE --output-dir OUT
build/ocudu-adapter/srs/srs_stage --self-test
build/ocudu-adapter/srs/srs_stage --backends
```

`OUT` must exist and must not hold a result. `--fixture` reads a `srs-fixture-config/v1` file and writes `x_native.c64`, the grid of one occasion as little-endian complex64 `[tx_port, symbol, subcarrier]` over the whole carrier, `sequence.c64` and `native.json`, with the unity channel on the host estimator and, with `--cuda`, on the device. `--plan` reads a `srs-stage-plan/v1` file, which names a `grid-apply-plan/v1` file whose one grant is the occasion, and writes `o1_symbol.c64`, `o2_comb.c64`, `o2_valid.u8`, `estimates.jsonl` and `native.json`. The plans come from `scripts/source_stage.py`. The tool exits with status 2 for a refused plan, before a grid exists or a file is written, with status 1 where a backend dropped an estimate, which its report states, and with status 1 for any other error. It refuses to run with a variable `OCUDU_SRS_ACCELERATION*` set. `--self-test` runs the unit vectors of the card on the host path at the default entry of both cells and starts no CUDA work. The adapter build runs it and the nine cases of the host-free SRS core as CTest cases.

| File in `srs/` | Links OCUDU | Contents |
|---|---|---|
| `srs_core.h`, `srs_core.cpp` | No | What the pin derives of an SRS resource, a second time; the mask and its digest; the least squares on the comb and its order of arithmetic; the noise deviation of an estimate; the verdict of the unity channel |
| `tests/srs_core_test.cpp` | No | Nine unit cases |
| `srs_stage.cpp` | Yes | The pinned grid, the pinned sequence generator and the pinned SRS estimator behind the plan, and the tool |

The backend `cuda` of the tool is the estimator that the factory of the pin creates with the acceleration mode `enabled`, the forced device path, and the backend `host` the one it creates with `disabled`. The tool includes no private header of the pin: an estimate that the forced path dropped is told from one it produced by its EPRE. No tool of the demonstration links anything of `srs/`, and the build of an accepted directory on its own is as it was accepted.
