# The GPU instances of the station and their controls

Implementation index [I-13](../dev/DEVELOPMENT_INFOCOM_WS.md#i-13) of the workshop paper, selector `mig_bridge`: a lean pass of [Sprint 8.1](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s8-1) and of [Sprint 8.2](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s8-2). The inventory of the station, the binding of the receiver and of the sensor each to a GPU instance of its own, and the cells of family F11 on the station: the full device under MPS, the full device outside every daemon, and two GPU instances. No bridge under a slow consumer, no rising load to a failing cell, no energy and no row of the Framework. Accepted on 2026-12-12 on the GB300 station, as a build acceptance: [the accepted run](#accepted-run).

**What this family says.** What the placement of the receiver and of the sensor on one station does to each of them, on one offered schedule. A cell is read against the DSP-only control of its own session, and a cell of two instances against the cell of MPS on the same station. Nothing is graded: every time is a distribution with its sample count. Nothing is read against the Spark: the two machines differ in capacity.

The step adds Python, configuration and documents. It adds no native file and edits no frozen file, no accepted launcher, no accepted driver, no gate script and no test of the demonstration. It amends one unit case of I-11, which pinned a count of the draft: [the unit modules](#unit).

## What the step adds

| File | What it is |
|---|---|
| `src/ocudu_cuda_isac/episodes/mig_bridge.py` | What needs no device: the readers of what `nvidia-smi` prints, the inventory, the binding with its refusals, the proof of a binding, the cells and their pairs, the controls, the slowdown and the matrix. Standard library only |
| `scripts/run_m3.py` | The launcher and the tool of a session: `inventory`, `layout`, `plan`, `bind`, `session`, `status`. It holds the daemon of a cell of the station, which is the daemon of I-05 with the state of MIG read at every cell |
| `experiments/infocom_ws/station/station.json` | The study, `ws-station/v1`: the two states, the three entries with the launch mode of each, the declared layout, the receivers with their boundaries, what a session and a quick session launch, the blocked cells of the Framework's pipeline and the rules |
| `tests/integration/mig_bridge.py` with `configs/integration/mig_bridge.json` and `mig_bridge_check.json` | The driver of the gate. It launches no worker and reads what the sessions left |
| `experiments/infocom_ws/gates/i13.json` | The gate file: `make accept-i13`, `make check-i13` |
| `tests/unit/test_mig_bridge.py`, `tests/unit/test_mig_bridge_driver.py`, `tests/unit/mig_bridge_double.py`, `tests/unit/mig_bridge_inventories.json` | The unit modules, the doubles and the saved inventories |
| `tests/unit/test_split_profiles.py` | Amended, one case of I-11: it counts the cells of the gNB of record in the families of its own step |

`experiments/infocom_ws/cells.jsonl` gains the cells of F11 that the step launches and writes: [the cells](#the-cells-and-their-pairs).

## Two states, two sessions

The station has two states, and no gate spans a change of state.

| State | Entries of `gpu_sharing` | What the two workers share |
|---|---|---|
| MIG off | `mps_default`, `time_slicing` | The full device: under one MPS server, and outside every daemon |
| MIG on | `mig` | Nothing of the device: each runs in a GPU instance of its own, and the ring between them is host memory |

**A change of state is made by the administrator** and is a host change under rule G7. `scripts/run_m3.py` changes no state. It reads the state, runs the cells of the state it finds, and `python scripts/run_m3.py layout` prints the commands of the declared layout:

```
make mps-stop
sudo nvidia-smi -i 0 -mig 1
sudo nvidia-smi mig -i 0 -cgi 3g.126gb,3g.126gb -C
nvidia-smi -L
```

and back: `sudo nvidia-smi mig -i 0 -dci`, `sudo nvidia-smi mig -i 0 -dgi`, `sudo nvidia-smi -i 0 -mig 0`. The daemon of this checkout is stopped first, because a part of the state MIG off leaves it in its default state, as I-05 does. The record of the change is what both sessions keep: the inventory of every call and, where `scripts/host_state.py` reads the host, its host state. The `deployed` check of the guard follows a host change on a host that deploys the demonstration; the station deploys none.

**Each state is one session**, a directory `results/runs/i13-session-<state>-<host>`, with the DSP-only control of each of its cells. A later call of the tool resumes the session: a part that was executed is not run again, and every attempt of a part is a new directory. A session holds three parts: the staged harness at `demo_20mhz`, and the gNB of record at `demo_20mhz` and at `ota_100mhz`.

## The inventory

`python scripts/run_m3.py inventory` asks `nvidia-smi` and writes nothing unless `--record FILE` names a new file. The record is `mig-inventory/v1`.

| Question | Asked | Gives |
|---|---|---|
| `--query-gpu=index,uuid,name,memory.total --format=csv,noheader,nounits` | Always | The GPUs |
| `--query-gpu=index,mig.mode.current,mig.mode.pending --format=csv,noheader` | Always | The state. `Disabled` is MIG off, `Enabled` is MIG on, no value is a host without the capability, and a pending mode that differs from the current one is a problem of the record |
| `-L` | Always | Every instance with the UUID that a process is bound by |
| `-q` | Where MIG is enabled | Per instance its GPU instance, its compute instance, its multiprocessors and its memory; and the processes with the instance each runs in |
| `mig -lgi`, `mig -lci` | Where MIG is enabled | The GPU instances and the compute instances, by table. On the station they are answered to the administrator alone. The tool asks as a user and never as the administrator: the record keeps what they said, and needs neither where `-q` names the instance of every device |

The first three are the questions that the accepted launcher and the preflight of the hosts ask. **What the driver 595.58.03 of the station prints with MIG enabled was read on 2026-12-12**, and `tests/unit/mig_bridge_station.json` holds it as it was printed, with the identifiers of the board replaced. `-L` has the form of the [MIG User Guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/). `-q` is a tree of `key : value` lines by indentation, in which each device is a block `MIG Device` directly under its GPU: `Index`, `GPU Instance ID`, `Compute Instance ID`, the `Multiprocessor count` under `Device Attributes` and `Shared`, and the memory as `Total` under `Shared FB Memory Usage`. The reader also takes the form with one line `MIG devices` above the blocks and the memory under `FB Memory Usage`, which the saved inventories of the unit module keep. The two tables have the form of the guide for the administrator, and for any other user they end with `Insufficient Permissions` and the status 4: the record says under `read.tables` what they answered. `nvidia-smi` without an option prints a box `MIG devices` above the box `Processes`, and a row of a device begins as a row of a process does: a process is read in the second box alone. Where `-q` names no instance and the tables were read, they say whether every GPU instance holds one compute instance, the memory of an instance is the nominal one of its profile, and the record says from where each fact was read. What could not be read is a problem of the record, and a session refuses an inventory with a problem. Nothing is assumed from the name of a device: an inventory that shows no two GPU instances binds nothing.

## The layout and the binding

The study declares the layout: on GPU 0, the receiver in device 0 and the sensor in device 1 of `nvidia-smi -L`, each of the profile `3g.126gb`, each with at least 16384 MiB. The binding of a session is that layout read against the inventory. It is refused, before a worker starts, with its own reason:

| Refused | Reason, in the words of the rule |
|---|---|
| The state is not MIG on, or the inventory has a problem | `a worker is bound to a GPU instance where MIG is enabled` |
| Two instances share a UUID | `a worker is bound by a UUID that names one instance` |
| An instance lies on another GPU than the layout names | `a wrong parent GPU` |
| Both UUIDs are compute instances of one GPU instance | `two compute instances on one GPU instance`: they share its memory and its multiprocessors |
| The inventory does not show two GPU instances | `the inventory does not show that the two instances are compute instances of two GPU instances` |
| Each instance holds the profile of the other role | `the roles are reversed` |
| A profile is not the declared one | `the instance of the <role> is ..., and the layout declares ...` |
| An instance has less memory than its role needs | `too little memory` |

A binding that a launch states is checked the same way, before the launch and from its record afterwards: a launch whose workers were given the UUIDs of each other ran with reversed roles, and one UUID for both is a duplicate.

## How a worker is bound

The entry `mig` is launched in the mode `time_slicing` of the accepted launcher: both processes outside every MPS daemon. What makes it the entry `mig` is the binding. A process of an arm is started with `CUDA_VISIBLE_DEVICES=MIG-<UUID>` of the compute instance of its role, so that it sees that instance as its one device, device 0.

No accepted launcher is edited for it. `scripts/run_sharing.py` takes the daemon of a cell as an object, and `scripts/run_m3.py` hands it one: `Station`, the daemon of I-05 with three additions.

| When | What the daemon of the station does |
|---|---|
| A cell opens | As I-05: the daemon of this checkout is stopped and none answers at the default location. Then the inventory is read again. The state must be the state of the session, and with MIG on the declared layout must still give the UUIDs of the session. Each is a step of the cell with what was read, and a step that does not hold makes the cell a blocked cell |
| A cell of MIG on has opened | The environment of the launcher names the instance of the receiver. Both accepted launchers build the environment of a process from that of the launcher and from what the process adds, so the receiver and every process without a device of its own are started with it |
| An arm starts | The step `receiver_environment` records what the launcher holds, and must read the instance of the receiver. An arm with a sensor adds the instance of the sensor to the sensor alone, in the place where an entry of I-05 adds a setting of an MPS client |
| A part ends | The environment of the launcher is what it was. With MIG off the daemon is left in its default state; with MIG on no daemon is started, since none serves an instance here |

So in every arm the receiver and the sensor are two workers with disjoint bindings, and a process that creates no CUDA context, such as `obs_tail`, is on the side of the receiver. The unit module shows this with real processes through `scripts/run_m1.py` and through `scripts/run_du.py`.

## The proof of a binding

A numerical device index says nothing of where a process runs: every bound process sees its instance as device 0. The binding is therefore proven before a launch, from a process that runs in the environment of each role and names its own device. `python scripts/run_m3.py bind` does it alone, and a session does it at the start of every call.

For each role the probe of the sensing core runs once. It is the one that `scripts/native_core.py probe` left in the build of the core that the frozen configurations of both receivers name, `build/sense-core/probe/sense_probe`. It runs with `CUDA_VISIBLE_DEVICES` set to the UUID of the role and prints what the CUDA runtime says: the count of devices and the 16 bytes of the identifier of device 0. It is then started a second time with many rounds, so that its context exists while the process table of the driver is read, and is ended when the table named it.

| Reading | Verdict |
|---|---|
| The process saw another count of devices than one | Contradiction |
| The CUDA runtime gave the UUID of the instance | Proves the role |
| The CUDA runtime gave the UUID of another instance | Contradiction |
| The CUDA runtime gave the UUID of the parent GPU, or one that the inventory does not hold | Said, and decides nothing |
| The driver lists the probe in the GPU instance and the compute instance of the role | Proves the role |
| The driver lists the probe in another instance | Contradiction |
| The driver does not list the probe, or lists it without an instance | Said, and decides nothing |

A binding is proven where each role has a reading that proves it and no reading contradicts it. **A session whose binding is not proven launches nothing**: every cell of the call is a blocked cell with what was read. Two readings are used because it was not known, when the step was built, which of them a host gives. **On the station the process table proves the binding.** With the driver 595.58.03 and the CUDA toolkit 13.2 a process that is bound to an instance is given the UUID of the parent GPU as the identifier of its device, which names no instance and decides nothing, and the driver lists the process under the GPU instance and the compute instance that it runs in, for a user who is not the administrator.

With MIG off the probe runs once on the full device, where nothing depends on it, and the call records whether the CUDA runtime names the GPU by the digits of the UUID that `nvidia-smi` prints. So the comparison that the proof rests on is known before the state is changed.

**What each worker says of its own device afterwards.** Every launch records the environment it gave: the step `receiver_environment` and the field `sensor_environment` of its `sharing-launch/v1` record, which the gate reads again from `launch.json`. The sensor, `sense_overlap`, reports the device it was told and the multiprocessors of the device its context is on, and the row of a cell keeps both beside what the inventory holds of its instance. **The receiver of the pin prints no identifier of its device**: neither `pilot_ls` nor `du_gnb` names more than an index. Its binding is the environment it was started with, which the probe named as the instance of the receiver in that same environment.

## The engine of a sensor in an instance

An engine names the device it was built on, and the core loads it on that device alone. The engines of the protocol draft, `928960f15a88907d` at `demo_20mhz` and `127b5efae2efee28` at `ota_100mhz`, were built by the chain of I-12 on the full device. The sensor of a GPU instance is therefore given an engine that was built in that instance, from the same frozen artifact: `scripts/native_core.py engine` with the UUID of the sensor in its environment, once per artifact in a session, kept under `engines/` of the session. The row of a cell names the engine, its artifact and the instance it was built in. A build that does not end with an engine fails its part with the end of its log; whether TensorRT refused the instance is read there and assumed nowhere. The engine fills no slot of the protocol draft: [to confirm](#decided-with-the-step-to-confirm). On the station the engine of each of the two artifacts was built in the instance of the sensor and loaded there, in the quick session `7af467d7301f9987` of the artifact `f79cf8e924990703` and `ca877207193e3f06` of `353a0d14e1fe89ea`, and a session builds its own. Such an engine names its device as `NVIDIA GB300 MIG 3g.126gb` with the digits of the UUID of the parent GPU, since that is what the CUDA runtime gives in an instance.

## The cells and their pairs

A cell of a session is the planned cell of its entry in family F11 with the two factors of an overlap setting of I-05, `window_phase` and `sensor_load`.

| Session | `mps_default` | `time_slicing` | `mig` |
|---|---|---|---|
| The session of the gate | `third-x1`, `first-x1`, `first-x4` | `third-x1`, `first-x4` | `third-x1`, `first-x1`, `first-x4` |
| The quick session | `first-x4` | `first-x4` | `first-x4` |

`third-x1` is the workload of the baseline of the Spark. `first-x4` is the setting under which a submission of the sensor meets a decode, [as I-05 measured](GPU_SHARING.md#two-factors): a cell is called a contention cell only where its measured overlap is not zero. F11 varies `sensor_load` and not `window_phase`, so no pair crosses a phase.

| Pair | Differs in |
|---|---|
| A cell of `time_slicing` or of `mig` against the cell of `mps_default` on the same station under its own setting | `gpu_sharing` |
| A cell of `mps_default` under a load against the cell of its phase with one submission per window | `factor.sensor_load` |
| A cell of `mps_default` with one submission per window | No partner on the station. The pair of the placement is the planned cell on the Spark, and it is no control |

Every pair passes the pair checker of protocol W, which refuses a pair that differs in no key, in two, or in a key that the family does not vary. In the session of the gate that is 6 pairs for each receiver at each cell, 18 in all, over 24 cells.

**The cells of the draft.** The step rewrites the planned cells of F11 in `experiments/infocom_ws/cells.jsonl`. It keeps the eight cells of I-01 and adds eleven:

| Cells | What they are |
|---|---|
| `f11-<20,100>-station-<mps,time_slicing,mig>` | The staged harness on the station, as I-01 planned them. Launched at `demo_20mhz`. Those at `ota_100mhz` carry a note: the staged harness is accepted at `demo_20mhz`, and the rehearsal of I-15 launches them or writes them as blocked |
| `f11-<20,100>-station-monolithic-<mps,time_slicing,mig>` | New: the same placements on the gNB of record, the rows that the paper reports by rule 11. Launched at both cells |
| `f11-<20,100>-spark-monolithic-mps` | New: the cell of the gNB of record on the Spark, which shares the run of the cell of F7 that I-11 executes. It is the partner of the placement and no control |
| `f11-100-station-framework-<mps,time_slicing,mig>` | New, and blocked: [the cells of the Framework's pipeline](#the-cells-of-the-frameworks-pipeline) |

## The controls and the slowdown

A cell is read against **the DSP-only control of its own launches**: the arm `tap_off`, the receiver alone, in the same session, on the same host, in the same state, at the same cell, and with MIG on in the instance of the receiver. The checker refuses as a control:

| Offered as a control | Refused with |
|---|---|
| A measurement of another host or placement, the Spark among them | `isolation is read on the station against the same station, and never against another machine` |
| A run of the other state | `nothing is compared across a change of state` |
| Another receiver, or another cell | `a receiver is read against its own control` |
| A run of another session or attempt | `each session has its own DSP-only control` |
| An isolated run on an instance of another profile or memory, or on the full device | `an isolated run on an instance of another size is no control` |
| A run stated at another boundary | `stated at another boundary than the cell` |

**The slowdown** of a cell is the service time of its receiver in the arm `concurrent` over the service time in its control, as the ratio of the two medians and of the two 99th percentiles, at the boundary of its receiver, with both sample counts. A service time of 4 ms alone and 6 ms beside the sensor is a slowdown of 1.5. It is recorded and never graded.

| Receiver | Boundary of the PUSCH service time |
|---|---|
| `staged_harness` | From the start of a decode on the resident CUDA path to its callback, without the first use of the processor |
| `du_gnb` | From the grid of a slot, as the ingress wrote it, to the result of its decode, over the members of the declared set |

A pair is formed on one station for one receiver. A row of another host is refused, and so is a pair of a cell of the Framework's pipeline with a cell of DeepSig-OCUDU: they are two receivers, and no service time of one is ranked against the other.

## The cells of the Framework's pipeline

By [the decision of 2026-12-12](../dev/DEVELOPMENT_INFOCOM_WS.md#i-13) DeepSig-OCUDU alone is launched on the station. The pinned Aerial Framework builds there and builds no engine on its GPU, so its timed runner has no workload: [the page of the station](../integration/STATION.md#the-framework-on-the-station) holds what was read. The three cells of F11 that name the Framework's pipeline are blocked cells in the draft and in `station_matrix.json`, each with the message of TensorRT and the versions of the pin:

```
[TRT] [E] IBuilder::buildSerializedNetwork: Error Code 9: API Usage Error
(Target GPU SM 103 is not supported by this TensorRT release.)
```

None is launched, no container is bound to a GPU instance, and the compose file of the pin is not touched. The cells are at `ota_100mhz`, the cell at which the runtime of the pin carries the grant of the study; the reference vector of the pin is no cell profile of the protocol and has no cell.

## Records

| Record | Schema | Where | Holds |
|---|---|---|---|
| The study | `ws-station/v1` | `experiments/infocom_ws/station/station.json` | The states, the entries, the layout, the receivers, the launches, the blocked cells and the rules. **A session keeps its hash: it is not edited behind a session** (rule 17) |
| An inventory | `mig-inventory/v1` | `calls/<n>/inventory.json` of a session | What `nvidia-smi` answered, read, with every answer as it was printed, from where each fact was read, what the two tables answered, and a hash of what the inventory is |
| A binding and its proof | `mig-binding/v1`, `mig-binding-proof/v1` | `calls/<n>/binding.json`, `proof.json`, with the logs of the probes | The instance of each role, and what each probe and the process table showed |
| A session | `station-session/v1` | `session.json` of a session | Its host, state and kind, every call, and every attempt of every part |
| A part | `station-part/v1` | `parts/<part>.<n>/part.json` | The rows of the cells of one receiver at one cell, with the binding, the engine and the checks that were made. `lines.txt` beside it holds its lines, and the directories of the accepted drivers lie under it |
| `mig_inventory.json` | `mig-inventory-record/v1` | The gate | The inventory of both states, the layout, the binding of each worker and its proof, and the host state of each call |
| `station_matrix.json` | `station-matrix/v1` | The gate | Every cell of both states with its control, its receiver, its binding, the service times as distributions with their sample counts, the slowdown, the sensor beside it and the measured overlap; the pairs; the blocked cells; and for each cell the acquisition time of the window that its engine reads, 1.35 ms |

A row of a cell names the entry of the family and, beside it, the mode it was launched in. Nothing of F13 or of F14 is timed here: [as the card says](../dev/DEVELOPMENT_INFOCOM_WS.md#i-13), their rows have no native unit.

## Unit

`tests/unit/test_mig_bridge.py` and `tests/unit/test_mig_bridge_driver.py`, 85 cases, without a GPU. The vectors of the card:

- A saved inventory with two compute instances on one GPU instance, with reversed roles, with a wrong parent GPU, with a duplicate UUID and with too little memory is refused with its own reason, and a session that meets one starts no worker and no probe.
- A valid inventory of two instances launches exactly two workers with disjoint bindings: real processes, started by `scripts/run_sharing.py` through `scripts/run_m1.py` and through `scripts/run_du.py`, each of which writes the device it was given.
- The checker refuses an isolated run on an instance of another size, and a measurement of the Spark offered as the control of a cell of the station.
- A service time of 4 ms alone and 6 ms concurrent is a slowdown of 1.5 at the stated boundary, and is refused across two boundaries.

Beside them: the readers on the forms of the guide and on the answers of the station, the proof under every switch of the double, the daemon of a cell in both states, a session with its resume, and the gate and the quick check on sessions that the tool made on doubles. Every record that a case reads is its own (rule 43): the study, the profiles, the cell list and the protocol are those of the double. The frozen configurations of I-05 and of I-11 and the list of the short chain are read from the tree, as the accepted steps left them.

**One case of I-11 is amended.** `test_the_planned_cells_of_f6_f7_and_f8_on_the_gnb_are_in_the_draft_at_both_cells` of `tests/unit/test_split_profiles.py` counted every cell of the draft whose axis `split` is `monolithic` and expected the 14 of F6, F7 and F8. This step plans eight cells of the gNB of record in F11, so the case failed on a draft in which no cell of I-11 had changed: a test that pins a count of the tree fails on the next tree (rule 15 of [the testing page](../dev/TESTING.md#the-rules)). The case now counts the cells of the families of its step, still 14, and asserts of them what it asserted. The module is of the twin suite and is named in the gate file of this step beside the protocol module, 144 cases in the four modules.

## The sessions and the gate

The order of the card: quick check, commit, sessions, gate. Everything below runs on the station unless it says otherwise. `python` is the interpreter of the environment of the checkout, `isac/bin/python`, which the targets of the Makefile name.

| Step | Command | What it does |
|---|---|---|
| Quick check | `make check-i13` | The guard's static check, the unit modules, the plan, and the driver in its mode `check`: the inputs, the state of this host as `nvidia-smi` answers now, and the quick sessions it holds. It launches no worker |
| Quick session, MIG off | `python scripts/run_m3.py session --quick` | Every part at its smallest size on the full device, in `results/runs/i13-quick-mig_off-<host>`. Then `make check-i13` reads its rows as the gate reads a session |
| Commit | | A session that will be cited runs on a committed tree (rule 27) |
| Session, MIG off | `python scripts/run_m3.py session` | 15 cells, 55 launches |
| Change of state | `python scripts/run_m3.py layout`, then the administrator | The commands of the declared layout |
| The state as read | `python scripts/run_m3.py inventory`, `python scripts/run_m3.py bind` | Seconds. The first shows what was read and from where; the second proves the binding with two probes and launches no worker |
| Quick session, MIG on | `python scripts/run_m3.py session --quick` | 3 cells, 11 launches, behind the proof of the binding and the build of two engines |
| Session, MIG on | `python scripts/run_m3.py session` | 9 cells, 33 launches |
| Gate | `make accept-i13` | It launches nothing and reads the two sessions |

`python scripts/run_m3.py status` says what the sessions of a host hold. `--only PART` runs one part, as `staged_harness-demo_20mhz`, and `--again` runs an executed part again in a new attempt. The tool holds the host by rule G5 while it launches. The counts are the launches of the arms with their warm-up, as `python scripts/run_m3.py plan` prints them. Beside them the part of the staged harness with MIG off makes one launch more, `sense_host` on the records that its first cell of `mps_default` kept, which is the control of the sensor of I-05; a session with MIG on builds the engine of the sensor once per artifact; and each call with MIG on runs one probe per role. The gate reads the launches of the arms again, without the warm-up: 50 of the session with MIG off and 30 of the session with MIG on. The durations of the accepted sessions are in [the accepted run](#accepted-run): about nine minutes with MIG off and under six with MIG on.

**On the reference host** the gate closes nothing and says so: the cells of F11 are those of the station. `make check-i13` passes there, and `python scripts/run_m3.py session --quick` is a rehearsal of the launcher on the full device, 6 cells and 22 launches: its rows carry the name and the placement of that host, the quick check reads them, and the checker refuses each as a control of a cell of the station.

**The gate**, seven cases:

| Case | Passes when |
|---|---|
| `inputs` | The study verifies, the profiles and the overlays of the chain resolve, the cells of both states are planned cells of F11, and every pair passes the pair checker |
| `sessions` | This host is the station of the study and holds one session in each state, each run on the study as the tree holds it, with every part executed in its newest attempt |
| `inventory` | MIG off read no instance; MIG on read the declared layout, and the binding of every call that ran a part was proven |
| `bindings` | Every launch of every executed cell, read again from `launch.json`: with MIG on the launcher held the instance of the receiver and the sensor was given its own, with MIG off no launch named an instance, and each cell read the state of its session before its launches |
| `matrix` | Every cell has a row and none failed; the cells of `mps_default` were executed; no pair was refused |
| `framework` | The cells of the Framework's pipeline are blocked cells, and none was launched |
| `record` | `mig_inventory.json` and `station_matrix.json` are written |

A cell that a session blocked with an answer of the station is listed and its pair is not formed; that fails no gate. A cell of `mps_default` cannot be blocked, as in I-05: it is what the others are read against.

## What a development host could not show

Nothing of the step was run on a GPU when it was built. The doubles of the unit modules switch off what follows, so it was run by nobody before the hosts, and each line names what shows it there. [What the hosts answered](#what-the-hosts-answered) holds what was read since.

| Switched off by a double | First shown on the station by |
|---|---|
| What `nvidia-smi` of the driver 595.58.03 prints with MIG enabled: `-L`, `-q`, the two tables, the process table | `python scripts/run_m3.py inventory`, in seconds. It prints from where each fact was read and what is not whole, and `--record` keeps every answer as it was printed |
| What the CUDA runtime names as the identifier of a device in a GPU instance, and whether the driver lists a process under its instance | `python scripts/run_m3.py bind`. With MIG off, the line `full device` of a session says whether the two forms of a UUID agree |
| The build of an engine by `scripts/native_core.py engine` in a GPU instance, and its load by the sensor there | The case `sensor` of the first part of the quick session with MIG on |
| The parts themselves. `run_staged` and `run_du` of `scripts/run_m3.py` call the cases of the accepted drivers of I-05 and of I-11 on real builds; the doubles stand in for both functions and for the receivers | The quick session of each state. The inputs of both functions, their configurations and their cells are resolved in the unit modules and by `--plan`; the launches are not |
| The accepted driver of I-05 on the station. The chain of I-12 ran the driver of Sprint 4.1 and the gate of I-11 there, and not the cells of I-05 on the staged harness | The part `staged_harness-demo_20mhz` of the quick session with MIG off |
| `scripts/host_state.py record` with MIG enabled | The field `host_state` of a call. A host that it cannot read is said and stops nothing |
| The lock of rule G5 with no MPS daemon | The first line of a session with MIG on |

A case of a part that raises fails that case with its traceback in `driver-error-<case>.txt`, and the cases and the parts behind it still run.

## What the hosts answered

Read on 2026-12-12, on the tree of the first patch at commit `8aafd9f`. Nothing here is an acceptance: the gate has not run.

| Host | Run | What it showed |
|---|---|---|
| The Spark | `make check-i13`, and `python scripts/run_m3.py session --quick` as a rehearsal on the full device | The quick check passed and every part was executed, 6 cells in 52 s, 49 s and 71 s. The two functions that call the accepted drivers of I-05 and of I-11 run on real builds, in both launch modes. The CUDA runtime names the GB10 by the digits of the UUID that `nvidia-smi` prints |
| The station, MIG off | `make check-i13`, the quick session, the session | The quick check passed. Every part of the quick session was executed, in 53 s, 44 s and 71 s, and every part of the session, of which the gNB of record at `ota_100mhz` took 211 s for its five cells. The overlays of the chain resolve, with the attempt `sense-core.1` as the run of Sprint 3.6, and the driver of I-05 runs on the GB300. The CUDA runtime names the GB300 by the digits of its UUID, and a sensor on the full device sees 152 multiprocessors |
| The station, MIG on | The commands of the layout, `inventory` and `bind`; then, behind the second patch at `eac36c2`, `bind`, the quick session, the session and the gate | The layout was created as declared: the GPU instances 1 and 2, each with the compute instance 0, 126976 MiB and 72 multiprocessors. The mode took effect at once, with no pending state. The first `bind` was refused before a probe ran. Behind the second patch the binding was proven, every part of the quick session was executed, in 33 s, 25 s and 44 s, every part of the session, and the gate passed |

**The refused binding was a fault of the reader of this step, and its cause was read from the record of that call.** The inventory named both devices with their UUIDs and no GPU instance for either, so nothing showed that they are two GPU instances, and the binding was refused as the rule says. Two things gave that inventory. The driver prints each device of `nvidia-smi -q` as a block `MIG Device` under its GPU, and the reader took a device only under a line `MIG devices`, which the form it was written from has and this driver does not print. And the two tables that stand in for the listing ended with `Insufficient Permissions` for the user who ran the tool. The configuration of the station was as declared. The reader now takes both forms, the record says what the tables answered, and the answers of the station are a vector of the unit module: on them the declared layout binds the receiver to the GPU instance 1 and the sensor to the GPU instance 2.

**Two more faults were found on the same answers and corrected with it, before either could act.** The reader of `nvidia-smi` without an option took the two rows of the box `MIG devices` for processes with the identifiers 0 and 1; it reads the box `Processes` alone now. And the record of a proof kept, as the status of a probe, the status of the last question to `nvidia-smi` behind it.

**What the station answered behind the second patch.** The CUDA runtime gives a process in a GPU instance the UUID of the parent GPU. The driver lists such a process under its GPU instance and its compute instance, for a user, and the binding is proven by that reading. The engine of each artifact builds in the instance of the sensor and loads there. A sensor in its instance sees 72 multiprocessors, in 9 of 9 cells, where one on the full device sees 152. The sessions with MIG on held the host by rule G5, and each part left no MPS daemon of the checkout, read back. [The accepted run](#accepted-run) holds the rest.

## Decided with the step, to confirm

Each is a reading of the card by the builder. The first three are values of `experiments/infocom_ws/station/station.json`. The accepted sessions ran on the study as it was built, so the first four hold for the accepted run. They stay the owner's to confirm: a change of one of the first three is another study, and its sessions are run again.

1. **The layout is two instances of `3g.126gb`**, the symmetric pair that the preflight of the station named, with the roles told apart by the device index of `nvidia-smi -L`. The card of S8.1 names 4g.126gb for the receiver and 3g.126gb for the sensor as a candidate: it is a change of two profiles in the study, and the unit module holds its reversed form.
2. **The floor of 16384 MiB per role** refuses a layout of the smallest profiles. It is no measured need.
3. **The overlap settings**: `third-x1`, `first-x1` and `first-x4` under MPS and in two instances, `third-x1` and `first-x4` outside every daemon. The card says the workload of the baseline of the Spark and the factor `sensor_load`; the load is varied at the phase `first`, because I-05 measured that a load at the phase `third` runs in the slack behind a burst and meets no decode.
4. **The staged harness is launched at `demo_20mhz` alone**, where I-05 accepted it. Its cells at `ota_100mhz` stay planned and say so.
5. **The engine of an instance fills no slot of the protocol draft.** The draft holds one engine per host and cell, and an instance is neither. The rehearsal of I-15 settles whether a frozen protocol names it.
6. **A build of an engine that fails in an instance fails its part** and is no blocked cell until its log was read: a failed run is no answer of a product (rule 33).
7. **The cells of the Framework's pipeline are three, at `ota_100mhz`.**
8. **The sharing record of I-05 is not edited.** Its page said that this step adds `mig` to it. The record holds settings of the MPS control interface and its reader takes exactly five entries; `mig` is a state of the host, so it is an entry of the study of the station, and the registry of the axes held it since I-01.

## Where to start when something fails

No cause is assumed from a summary. Send back what the run kept:

| What failed | What says why |
|---|---|
| `session` refuses to start | Its message. For an inventory that is not whole: `python scripts/run_m3.py inventory --record FILE`, and the file |
| The binding is not proven | `calls/<n>/proof.json` of the session, with `binding/probe-<role>.log` and `binding/process-table-<role>.txt` beside it: what the CUDA runtime gave and what the driver listed |
| A part is `failed` | `parts/<part>.<n>/lines.txt` and every `driver-error-*.txt` there. For a launch: the logs under the directory that the line names |
| An engine was not built | `parts/<part>.<n>/engine-*.log` and `engines/<name>/sense-engine.log` of the session |
| The gate fails | `summary.txt` of its run, and `mig_bridge/grade.txt` for the whole lines |

## Left to the twin

The bridge under a slow consumer until its credits exhaust, the load at which a cell fails, both workloads as two MPS clients inside one instance, the energy, the calibration of the station and the rows of the Framework (DT-31 to DT-33).

## Accepted run

`make accept-i13` passed on `ai-ran-foundry` on 2026-12-12 (UTC) at commit `eac36c2`, run `i13-ai-ran-foundry-20261212T215132Z`, as a build acceptance: no FAIL in the summary, 155 unit cases of five modules with none skipped, 7 of 7 cases and 18 of 18 checks, hardware gate closed. It launched nothing and read the two sessions of the station. The study is `be1610d6066daef0`, `mig_inventory.json` is `dd7f0dfc540c4697` and `station_matrix.json` is `dabec60aa8f039f9`: 24 cells executed and none blocked, 18 of 18 pairs, 15 in `gpu_sharing` and 3 in `factor.sensor_load`, and the three cells of the Framework's pipeline as blocked cells. The gate ran neither suite and names the demonstration suite as owed in a `NOTE` line. Nothing below is graded, nothing is ranked, and nothing is read against the Spark.

**The two sessions.**

| State | Session | Commit | Staged harness, `demo_20mhz` | gNB of record, `demo_20mhz` | gNB of record, `ota_100mhz` | Launches that the gate read again |
|---|---|---|---|---|---|---|
| MIG off | `i13-session-mig_off-ai-ran-foundry` | `8aafd9f` | 5 cells, 149 s | 5 cells, 150 s | 5 cells, 211 s | 50, of 15 cells |
| MIG on | `i13-session-mig_on-ai-ran-foundry` | `eac36c2` | 3 cells, 97 s | 3 cells, 94 s | 3 cells, 136 s | 30, of 9 cells |

Each session ran in one call, and every part was executed in its first attempt. The two sessions ran at two commits. Between them lies the second patch of the step, which corrects the readers of what `nvidia-smi` prints with MIG enabled: a session with MIG off asks none of those questions, and it was not run again. The quick sessions before them took 53 s, 44 s and 71 s with MIG off and 33 s, 25 s and 44 s with MIG on, and the rehearsal on the Spark 52 s, 49 s and 71 s.

**The inventory and the binding.**

| | MIG off | MIG on |
|---|---|---|
| Mode of the GPU | Disabled | Enabled |
| What a worker runs on | The NVIDIA GB300, 256703 MiB. A sensor sees 152 multiprocessors | Two instances of `3g.126gb`, each 126976 MiB and 72 multiprocessors |
| Receiver | The full device | Device 0 of `nvidia-smi -L`: GPU instance 1, compute instance 0 |
| Sensor | The full device | Device 1: GPU instance 2, compute instance 0 |
| Where the instances were read | No instance | `nvidia-smi -q`. The two tables of `nvidia-smi mig` ended with `Insufficient Permissions` for the user of the session |
| The probe | The CUDA runtime names the GPU by the digits of the UUID that `nvidia-smi` prints | The driver lists the probe of each role under the GPU instance and the compute instance of that role: the binding is proven. The CUDA runtime gives the UUID of the parent GPU, which names no instance |
| The launches, read again from their records | None named an instance, and each cell read the state MIG off before its launches | In each the launcher held the UUID of the instance of the receiver, every arm with a sensor gave the UUID of the instance of the sensor to the sensor alone, and the sensor reported the instance it was told. It saw 72 multiprocessors in 9 of 9 cells |

The receiver of the pin prints no identifier of its device. Its binding is the environment it was started with, which the probe in that same environment showed to be the instance of the receiver.

**The receiver beside the sensor.** The PUSCH service time in microseconds as median, 99th percentile and largest, at the boundary of each receiver, in one launch per arm. A slowdown is the ratio of the concurrent arm to the DSP-only control of the same cell, of the medians and of the 99th percentiles. The overlap is the share of the submissions of the sensor that meet a decode, as measured: a cell is a contention cell where it is not zero, 13 of the 24.

*The gNB of record at `demo_20mhz`.*

| Placement | Setting | Alone, the DSP-only control | n | Beside the sensor | n | Slowdown, median | Slowdown, 99th | Overlap |
|---|---|---|---|---|---|---|---|---|
| `mps_default`, full device | `third-x1` | 274 / 703 / 738 | 2146 | 276 / 711 / 734 | 2124 | 1.008 | 1.011 | 0.000 |
| `mps_default`, full device | `first-x1` | 274 / 705 / 728 | 2197 | 280 / 717 / 748 | 2125 | 1.020 | 1.017 | 0.150 |
| `mps_default`, full device | `first-x4` | 275 / 702 / 723 | 2152 | 284 / 718 / 774 | 2125 | 1.033 | 1.023 | 0.610 |
| `time_slicing`, full device | `third-x1` | 274 / 704 / 729 | 2236 | 280 / 712 / 748 | 2203 | 1.024 | 1.012 | 0.000 |
| `time_slicing`, full device | `first-x4` | 273 / 701 / 733 | 2125 | 284 / 865 / 1111 | 2129 | 1.040 | 1.234 | 0.856 |
| `mig`, two instances | `third-x1` | 260 / 674 / 704 | 2125 | 268 / 682 / 711 | 2125 | 1.030 | 1.012 | 0.000 |
| `mig`, two instances | `first-x1` | 261 / 678 / 701 | 2237 | 268 / 679 / 722 | 2195 | 1.029 | 1.002 | 0.142 |
| `mig`, two instances | `first-x4` | 258 / 674 / 705 | 2218 | 267 / 686 / 717 | 2128 | 1.036 | 1.018 | 0.683 |

*The gNB of record at `ota_100mhz`.*

| Placement | Setting | Alone, the DSP-only control | n | Beside the sensor | n | Slowdown, median | Slowdown, 99th | Overlap |
|---|---|---|---|---|---|---|---|---|
| `mps_default`, full device | `third-x1` | 366 / 1242 / 1302 | 2125 | 370 / 1248 / 1317 | 2244 | 1.012 | 1.005 | 0.000 |
| `mps_default`, full device | `first-x1` | 369 / 1253 / 1390 | 2125 | 375 / 1254 / 1289 | 2139 | 1.015 | 1.001 | 0.305 |
| `mps_default`, full device | `first-x4` | 366 / 1241 / 1531 | 2231 | 379 / 1261 / 1650 | 2242 | 1.034 | 1.016 | 0.663 |
| `time_slicing`, full device | `third-x1` | 370 / 1248 / 1480 | 2124 | 368 / 1248 / 1384 | 2238 | 0.995 | 1.000 | 0.000 |
| `time_slicing`, full device | `first-x4` | 366 / 1241 / 1299 | 2249 | 373 / 1617 / 1831 | 2131 | 1.020 | 1.302 | 0.869 |
| `mig`, two instances | `third-x1` | 356 / 1208 / 1502 | 2124 | 364 / 1212 / 1259 | 2125 | 1.024 | 1.003 | 0.000 |
| `mig`, two instances | `first-x1` | 356 / 1218 / 1286 | 2125 | 366 / 1212 / 1380 | 2231 | 1.026 | 0.995 | 0.238 |
| `mig`, two instances | `first-x4` | 356 / 1212 / 1244 | 2125 | 363 / 1218 / 1475 | 2125 | 1.020 | 1.005 | 0.681 |

*The staged harness at `demo_20mhz`.*

| Placement | Setting | Alone, the DSP-only control | n | Beside the sensor | n | Slowdown, median | Slowdown, 99th | Overlap |
|---|---|---|---|---|---|---|---|---|
| `mps_default`, full device | `third-x1` | 209 / 215 / 218 | 384 | 210 / 227 / 228 | 384 | 1.007 | 1.058 | 0.000 |
| `mps_default`, full device | `first-x1` | 208 / 240 / 254 | 384 | 210 / 227 / 231 | 384 | 1.008 | 0.946 | 0.000 |
| `mps_default`, full device | `first-x4` | 210 / 217 / 221 | 384 | 211 / 230 / 231 | 384 | 1.003 | 1.061 | 0.500 |
| `time_slicing`, full device | `third-x1` | 206 / 216 / 218 | 384 | 210 / 318 / 324 | 384 | 1.019 | 1.469 | 0.000 |
| `time_slicing`, full device | `first-x4` | 207 / 219 / 220 | 384 | 401 / 651 / 652 | 384 | 1.936 | 2.971 | 0.766 |
| `mig`, two instances | `third-x1` | 200 / 212 / 214 | 384 | 207 / 215 / 224 | 384 | 1.039 | 1.017 | 0.000 |
| `mig`, two instances | `first-x1` | 198 / 208 / 214 | 384 | 204 / 214 / 215 | 384 | 1.030 | 1.031 | 0.000 |
| `mig`, two instances | `first-x4` | 200 / 212 / 217 | 384 | 213 / 225 / 249 | 384 | 1.065 | 1.062 | 0.723 |

**The sensor beside the gNB of record at `ota_100mhz`.** In microseconds as median, 99th percentile and largest, for the six cells whose lines were read at the acceptance. `station_matrix.json` holds every cell, the two cells of `mps_default` that are missing here among them.

| Placement | Setting | Receiver, capture only | n | Receiver, concurrent | n | Sensor latency of a window | n | One submission | n |
|---|---|---|---|---|---|---|---|---|---|
| `mps_default`, full device | `first-x4` | 373 / 1253 / 1302 | 2249 | 379 / 1261 / 1650 | 2242 | 206 / 238 / 295 | 249 | 162 / 334 / 343 | 996 |
| `time_slicing`, full device | `third-x1` | 371 / 1251 / 1332 | 2238 | 368 / 1248 / 1384 | 2238 | 294 / 311 / 374 | 247 | 254 / 263 / 319 | 247 |
| `time_slicing`, full device | `first-x4` | 374 / 1247 / 1288 | 2127 | 373 / 1617 / 1831 | 2131 | 291 / 464 / 551 | 240 | 358 / 764 / 958 | 960 |
| `mig`, two instances | `third-x1` | 362 / 1208 / 1252 | 2232 | 364 / 1212 / 1259 | 2125 | 207 / 220 / 256 | 249 | 161 / 172 / 200 | 249 |
| `mig`, two instances | `first-x1` | 364 / 1216 / 1279 | 2203 | 366 / 1212 / 1380 | 2231 | 205 / 218 / 250 | 239 | 160 / 170 / 196 | 239 |
| `mig`, two instances | `first-x4` | 364 / 1214 / 1251 | 2124 | 363 / 1218 / 1475 | 2125 | 204 / 219 / 260 | 249 | 160 / 170 / 204 | 996 |

**What the rows show, each to be confirmed on held-out entries.**

1. **On the gNB of record the receiver keeps its service time beside the sensor under MPS and in two instances, and loses its tail under time slicing.** At both cells the median of the concurrent arm is at most 4 percent above the DSP-only control in all sixteen cells. The 99th percentile is within 2.3 percent of the control under MPS and within 1.8 percent in two instances. Under time slicing at `first-x4` it is 1.234 times the control at `demo_20mhz` and 1.302 times at `ota_100mhz`.
2. **On the staged harness the order is the same, and time slicing costs more.** At `first-x4` the median is 1.936 times the control and the 99th percentile 2.971 times under time slicing, against 1.003 and 1.061 under MPS and 1.065 and 1.062 in two instances. Under time slicing the 99th percentile is 1.469 times the control at `third-x1` as well, where no submission meets a decode. The row measures the overlap of a submission with a decode, and it does not explain a tail without one.
3. **Two instances do not serve the receiver better than MPS does in these cells.** Both hold the tail. The slowdown of the median is 1.020 to 1.065 in two instances and 1.003 to 1.034 under MPS. Where the arm `capture_only` was read, the gNB at `ota_100mhz`, that shift is in it already: its median is 362 to 374 microseconds and that of the concurrent arm 363 to 379, so the 2 to 3 percent against the control are the cost of the tap and of its rings, and not of the sensor. The tail under time slicing is the sensor's: at `first-x4` the 99th percentile is 1247 with capture only and 1617 concurrent.
4. **What two instances change is the sensor.** Beside the gNB at `ota_100mhz` one submission takes 160 to 161 microseconds in the median and 170 to 172 at the 99th percentile in the instance of the sensor, at all three settings. On the full device at `first-x4` it takes 162 and 334 under MPS and 358 and 764 under time slicing, and under time slicing 254 and 263 at `third-x1`, where no submission meets a decode.
5. **An instance of this layout holds 72 of the 152 multiprocessors and 126976 of the 256703 MiB, and neither worker was slower in it at this workload.** The DSP-only control of the gNB at `ota_100mhz` has a median of 356 microseconds in the instance of the receiver and of 366 to 370 on the full device. That comparison crosses the change of state, two sessions with the mode of the GPU changed between them, and the rule of the family reads nothing from it.

No row here is a row of the paper. The timed sessions of I-16 run on held-out entries under the frozen protocol, and the rehearsal of I-15 launches both lists once before it.

**The stop.** One, and its cause was read from the record of the call before a correction.

| Stop | Cause | Correction |
|---|---|---|
| `python scripts/run_m3.py bind` with MIG on, at `8aafd9f`: refused before a probe ran | The inventory named no GPU instance for either device. The reader took a device of `nvidia-smi -q` only under a line `MIG devices`, and the driver 595.58.03 prints each device as a block `MIG Device` under its GPU; the two tables that stand in for the listing are answered to the administrator alone. A fault of the step, reproduced on a development host on the bytes of the record, with the hash of the refused inventory | `eac36c2`: both forms are read, the record says what the tables answered, a process is read in the box `Processes` alone, and the answers of the station are a vector of the unit module |

**The state of the station behind the acceptance.** MIG is enabled, with the two instances of the declared layout. A step that needs the full device returns it first, with the commands that `python scripts/run_m3.py layout` prints: the chain of I-12, a session with MIG off, and the Framework's container among them. `python scripts/run_m3.py inventory` says in seconds which state the station is in.

**Not shown.** The bridge under a slow consumer, a load at which a cell fails, another layout than two instances of `3g.126gb`, the staged harness at `ota_100mhz`, whether an engine of the full device loads in an instance, either suite on the station, and anything of the Framework there.

## State

**Accepted on 2026-12-12 on the station, as a build acceptance.** [The accepted run](#accepted-run) holds what was shown. Built on the same day and shown before delivery on a development host without a GPU: the unit modules of the gate file with the plan documents, the static check of the guard, the driver with `--plan` on both configurations and the validator of the protocol draft. One patch followed the first, for a cause that was read from the record of a refused call on the station: [what the hosts answered](#what-the-hosts-answered). Neither suite was run on either host. Next: I-14 on the Spark, and the rehearsal of I-15, which launches the lists of both hosts once.
