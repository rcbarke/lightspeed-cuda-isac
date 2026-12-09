# Host state and tuning ledger

Sprint 5.6, selector `host_tuning_slo`, first pass, built on 2026-12-09 with [Sprint 5.1](DU_GRANTS.md) in implementation index DT-02. The first pass is two tools with their unit vectors. It records the state of the Spark once as it is and tunes nothing. It closed with DT-02 on 2026-12-09: the accepted gate of Sprint 5.1 ran the unit gates of both tools in its twin suite, recorded the state `a524f90f6c43a13a` of `spark-ecf8`, which the quiet-host check called not quiet, and checked the ledger, which holds no line. The second pass is in stage T8: the tuning itself, the repeated Table II row and the calibration. [Card](../dev/DEVELOPMENT_DIGITAL_TWIN.md#s5-6)

Every run from stage T1 on carries its host state, and every build acceptance can write down what it saw of performance.

## The host state, `host-state/v1`

```bash
python scripts/host_state.py record --output results/runs/RUN/host_state.json [--phy-cpus 10-19]
python scripts/host_state.py check results/runs/RUN/host_state.json    # the quiet-host check: status 1 names every cause
python scripts/host_state.py show results/runs/RUN/host_state.json
```

The tool reads the host and changes nothing of it. A record is written to a new file and never overwritten. It has two parts.

| Part | Contents | In the hash |
|---|---|---|
| `settings` | The kernel and its command line. The online, isolated and `nohz_full` CPUs. The scaling governor of every CPU. The CPU set of the PHY. What the upstream script `scripts/ocudu_performance` sets: the governor, the polling of DRM KMS, the four network buffer sizes. The GPU with its driver, persistence mode and compute mode. The compute and graphics clients of the GPU by the name of their executable: `nvidia-smi -q` lists a client by its whole command line, and the arguments of a browser hold numbers of one process, which would change the hash of an unchanged host. The desktop session. The MPS daemon with the variables of its environment and its default active thread percentage | Yes |
| `readings` | The load, the clock frequency of every CPU, the thermal zones, the temperature, power draw and utilization of the GPU, every client with its process number and memory, the affinity of the tool itself, the clock source | No |

`state_sha256` is the SHA-256 of the settings in canonical JSON, with the schema and the host name. It is the name of a host state: two records of an unchanged host have one hash whatever the temperatures were. S4.6 will reject a calibration whose hash differs from the evidence run that cites it; that vector belongs to the second pass.

**CPU set of the PHY.** Where the caller states none, it is the CPUs of the largest capacity the kernel exposes, which on a DGX Spark are its ten large cores. The record says which of the two it is.

**MPS.** The server of MPS is a setting and no compute client. The daemon is asked one question, its default active thread percentage, and given no command that changes it.

### The quiet-host check

The check is asked of an evidence run. It is not asked of a showing with its page, and a build acceptance records its answer and goes on.

| Cause | When it holds |
|---|---|
| `compute_client` | A process other than the MPS server holds a compute context on the GPU. Its program is named |
| `desktop_session` | A process of a desktop session or of its greeter runs, or the GPU has a graphics client. The processes and the programs are named |
| `governor` | A CPU has a scaling governor other than `performance`, or the host exposes none. The governor and its CPUs are named |

Every cause that holds is named, in that order.

## The tuning ledger, `tuning-ledger/v1`

```bash
python scripts/tuning_ledger.py append --ticket S5.1 --run RUN --placement one_spark --cell demo_20mhz \
    --quantity "completion after dispatch, p99" --owner ran --value 412 --unit us --against "the staged harness, 380 us"
python scripts/tuning_ledger.py close TL-0001 --tuned --patch COMMIT --gate accept-s5.3 --deployment RUN \
    --entries ENTRY_SET --before 177.5,178.1,177.8 --after 171.0,171.4,171.2
python scripts/tuning_ledger.py close TL-0002 --kept --reason "inside the budget of the slot"
python scripts/tuning_ledger.py close TL-0003 --not-reproduced --run RUN_A --run RUN_B
python scripts/tuning_ledger.py list [--open] [--placement one_spark] [--json]
python scripts/tuning_ledger.py check
```

Performance is tuned once, in stage T8, and not while the system is built. A build acceptance of stages T1 to T7 that sees a latency, a tail, a gap or a cost it did not expect appends one line and goes on. The ledger is `experiments/conference/tuning_ledger.jsonl`, one record per line of the file. The file appears with the first line that is appended.

A line names the ticket and the run, the placement and the cell, the quantity, its owner, the value with its unit, and what it was read against. The owner is one of `air_time`, `ran`, `transport`, `isac`, `surroundings` and `host`, by the split of S4.6. Lines whose owner is the host are worked through by S5.6, the others by S4.6.

| Closure | What it names |
|---|---|
| `tuned` | The patch, the gates that were run again, and a before and an after that were measured in one deployment, loop by loop, on equal entries. The record holds the two means, the gain and its spread over the loops |
| `kept` | The reason |
| `not_reproduced` | The runs that looked for it |

**Rules the tool enforces.**

- A line without a run is refused.
- A closure `tuned` whose before and after come from two deployments is refused, because two sessions of one build differ by 10 to 14 us in the median. So is one on unequal entries, on an unequal number of loops, or on a single loop, which has no spread.
- A before of 177.8 us and an after of 171.2 us over the loops of one deployment is recorded as a gain of 6.6 us with its spread.
- A line is closed and never removed. A closure is a further record, and the file is only appended to. Every record names the hash of the record before it, so a removed or edited record is seen by `check` and by every later command.

`open_lines(path, placement)` returns the lines of a placement that no record closes yet, and `list --open` ends with status 1 while there is one. S4.6 asks it before a rule file is declared on a placement; the refusal itself is wired in there.

## Unit gates

```bash
python tests/unit/test_host_state.py       # the quiet-host vectors on scratch trees of sysfs and procfs
python tests/unit/test_tuning_ledger.py    # the vectors of the ledger
```

Both need the standard library only. `make accept-s5.1` runs them, records `host_state.json` in its run directory, prints the answer of the quiet-host check as a note, and checks the ledger of the checkout.
