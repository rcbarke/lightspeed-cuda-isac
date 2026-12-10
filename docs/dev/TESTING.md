# Which tests run where

The tests of this repository are split, and each part has one place where it runs and one person or program that runs it. The split was decided on 2026-12-09 with the guard of the demonstration ([S4.7](../interfaces/DEMO_GUARD.md)) and with [the rule of what a gate tests](DEVELOPMENT.md#what-the-gate-of-a-ticket-tests), and it was confirmed at the first gate of the workshop paper, I-01, on the same day, and at the first gate that launches on the GPU, I-02, on 2026-12-10. This page states it once. [The lean gate](DEVELOPMENT_INFOCOM_WS.md#the-lean-gate) and the index of the plan hold the detail.

## The parts

| Part | Command | Holds | Time on the Spark |
|---|---|---|---|
| The unit modules of one step | `scripts/run_tests.py --suite twin --module FILE`, as the gate of the step calls it | The modules that the step added, with `tests/test_plan_documents.py` where its patch touches a document | Seconds: 8 s for the five modules of I-01, 4 s for the three of I-02 |
| The twin suite | `make test` | Every module that [tests/suites.json](../../tests/suites.json) does not list: the tests of the study | About 80 s |
| The demonstration suite | `make test-demo` | The 69 modules that `tests/suites.json` lists, 976 cases: the tests of the accepted demonstration, with their drivers rehearsed on doubles | 25 to 26 min |
| The quick check of a step | `make check-i<NN>` | `static`, the unit modules of the step, its build, and its driver first with `--plan` and then on its smallest launch. It accepts nothing | Seconds to minutes: 15 s for I-01, which launches nothing, and under 5 min for I-02, which runs six accepted drivers on the GPU |
| The gate of a step | `make accept-i<NN>` | The quick check on a committed tree, with the sort of what `static` named, and the guard's checks `built` and `deployed` only where the step touched what they hold | 15 s for I-01, 4 min 47 s for I-02 |

## Who runs what

| Where | Runs | Never runs |
|---|---|---|
| A coding agent that builds a step, in its own sandbox | The unit modules of the step. `scripts/demo_guard.py static`. The driver of the step with `--plan`. `git apply --check` of its patch on the tree it was given. Together these take seconds. Beside them it may run what its own new inputs need and no device does: the offline exporter on the CPU for a new episode configuration, the Sionna reference of a new grant, a study on the CPU model of a kernel. Each takes seconds to minutes, and the patch says what was run and what was not | The demonstration suite. The whole twin suite. A rehearsal of a driver on stand-in runs or on a stand-in device. A gate |
| The Spark, by the person who accepts the step | `make check-i<NN>` on the applied patch, then the commit, then `make accept-i<NN>`. `summary.txt` of the run, at most 80 lines, is what is sent back | The demonstration suite inside a gate, unless the sort of the gate says that a file changed which a deployment runs |
| The hosted workflow, on every push | The twin suite and the portable checks | Anything that needs the GPU |
| The Spark, when a stage of a plan document ends | `make test` and `make test-demo`, once each | |

Three rules follow, and a patch is refused in review where it breaks one.

1. **A sandbox is not the host.** A check that passes in a sandbox says that the code agrees with itself. Whether it agrees with the Spark is found on the Spark, in seconds, by the quick check. An agent therefore delivers its patch once its unit modules pass and does not spend an hour on a suite whose result the host owes in any case. The demonstration suite took 29 min in a sandbox for I-01, found nothing and delayed the patch.
2. **A step is built on the tree that the host holds.** The request names the commit of the host or carries its tree. Where a patch of the plan landed on the host after the tree was taken, the agent is told, or it finds out from the first quick check: the first check of I-01 failed because the registry page on the Spark had gained an axis that the uploaded tree did not have.
3. **A test double answers for every question that the code asks.** A unit case that reads the interpreter, the path, the environment or a file of the machine it runs on passes on one machine and fails on the next: the second failure of I-01 was a TensorRT wheel in the environment of the Spark, read around the double. A tool asks through one seam, and the double fills the whole seam.

Three more rules came with I-02, the first step whose driver launches on the GPU.

4. **A gate tests the new code and what it meets, not what was accepted before.** A step that needs an accepted driver at another cell or another operating point runs that driver as a process, on a configuration of its own, inside its own run directory. It does not run the gate of the earlier sprint again, it does not replay the grants and episodes of the demonstration, and it edits neither the driver nor its accepted configuration. The gate of I-02 ran the drivers of Sprints 2.1, 2.2, 2.3, 2.4, 3.1 and 5.2 at 273 blocks this way, in 4 min 47 s, where the six gates of those sprints with their suites would have taken hours.
5. **An expectation is not carried from one cell to another.** A value that follows from the profile is computed from it. A value that an earlier stage of the same run stored, such as the grid gain of a traced pair, is read from that stage. A tolerance is declared for the cell on a study of the cell. The first quick check of I-02 failed on a count that held at 51 blocks and not at 273: one LDPC iteration for a unity decode, where the largest grant of the new cell takes two. Where an accepted driver holds one value for every case, a case that the records of the run do not support is left out with a NOTE that names it, and the accepted value is not moved.
6. **A default of an accepted tool is a property of the cell it was accepted at.** The second quick check of I-02 failed because the consumer of the ring holds a record in 32,768 bytes by default, which a record of 20,492 bytes fits and one of 108,404 does not. The tool had the option, and the accepted driver never needed to pass it. A step at a new cell passes it through a launcher of its own and leaves the driver, the consumer and the ring as they are. Sizes, timeouts and capacities of a tool are read in its source for the new operating point before the first launch.

**What the three quick checks of I-02 showed.** The first two failed on one check each, in minutes, and each failure named its file and its reason in one line. Neither fault could have been found in a sandbox: both lay in what an accepted binary does at a width it had never been run at. That is the division of this page working as intended: the agent delivers once its unit modules pass, and the host says in minutes what only the host can know.

## What a patch owes the demonstration suite

The gate sorts what `static` named, by the step that the gate of S5.1 holds. A document, the Makefile and the hosted workflow owe nothing. A file that the study added under `native/`, or a build list or README of a native tree that gained lines, is held by the rebuild and by `built`: the gate writes a `NOTE` and the suite stays owed until the stage ends. Any other changed file that a deployment runs, or that is a module of the suite, runs the suite in the gate, 25 to 26 min. A step of the workshop paper is therefore written as new modules beside the shared tools, so that its gate stays in seconds. [The table of the sort](DEVELOPMENT.md#what-the-gate-of-a-ticket-tests)

## When a run fails

The cause is read from the run before a correction is written: `summary.txt`, then `unit.log`, `plan.log` or `driver.log` of the run directory. A reader of a record says in its refusal what the file holds where it looked, so that one line is enough. Where the run does not show the cause, the next patch is a diagnostic and not a guess. Evidence is zipped outside the checkout: an untracked file in the tree fails `committed tree`, and `git add -A` would commit it. What is sent back is small: `summary.txt` of the run and, for a stage that failed, its log and its `grade.txt`, a few kilobytes, and not the run, which holds the stored channels of the cell and is hundreds of megabytes. The run directory is named in the last lines of the gate, and the archive is checked to be of that run: the second failure of I-02 was diagnosed from the sources because the archive that came back held the run before it. An agent that needs more asks for the one file by its path, or writes a diagnostic to run, before it writes a correction.
