#!/usr/bin/env python3
"""Run one of the two unit suites of the checkout (Sprint 4.7, selector demo_guard).

Until Sprint 4.7 one command ran every test module under tests/: about 15 minutes on the DGX
Spark, most of it the rehearsals of the gates that Sprints 0 to 4.5 accepted, on code that no
patch of the study may change. The modules are now of two suites:

  demo   the demonstration suite: the modules that tests/suites.json lists. They test what
         Sprints 0 to 4.5 and 5.2 built and the rehearsal of its guard. Rule G9 freezes them.
         It runs at the end of a stage of the plan, and before that whenever the guard says
         that a file it reads has other bytes than at its last pass on this host.
  twin   every other test module that discovery finds: the tests of the study. It runs with
         every patch, and holds the unit gate of the guard, which compares the tree with the
         committed baseline.

    python scripts/run_tests.py                  the twin suite          (make test)
    python scripts/run_tests.py --suite demo     the demonstration suite (make test-demo)
    python scripts/run_tests.py --suite all      both, as before         (make test-all)
    python scripts/run_tests.py --list           which module is of which suite, and nothing runs
    python scripts/run_tests.py --suite demo --module tests/unit/test_live_gui.py
                                                 a part of a suite, loaded as the suite loads it
    python scripts/run_tests.py --suite demo --current [--complete]
                                                 run nothing: status 0 when the suite passed on these bytes

A module is found and loaded as python -m unittest discover -s tests finds and loads it, under
the same name, so a test runs here as it ran there. The output is that of unittest, with the
lines "Ran N tests" and "OK" or "FAILED" that the gates read. A run that loads no test ends
with status 1: an empty run closes nothing. A pass of the whole demonstration suite writes the
receipt build/demo/suite.json, the hash of every file it read, from which the guard says whether
the suite is owed. Standard library only. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("twin", "demo", "all")


def environment():
    """Make this process what python -m unittest discover -s tests is, started in the checkout with PYTHONPATH=src."""
    started = os.getcwd()
    os.chdir(ROOT)
    # With -m the first entry of the path is the working directory, and not the directory of a script.
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [entry for entry in sys.path if entry != here]
    for entry in (str(ROOT / "src"), str(ROOT)):
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    # A test that starts an interpreter of its own finds the package as this one does.
    paths = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    if "src" not in paths and str(ROOT / "src") not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join(["src"] + paths)
    # A test may start the interpreter that PYTHON names from another directory, as the test of
    # scripts/run_smoke.sh does. make puts a PYTHON of its command line into the environment of a recipe as
    # it was typed, so "make test-demo PYTHON=isac/bin/python" names a file that only the checkout holds. A
    # name with a directory in it is therefore made absolute, from the directory that this runner was started
    # in. Its links are kept, since the interpreter of an environment is a link to that of the host. A bare
    # name is looked up on PATH and stays as it is.
    named = os.environ.get("PYTHON", "")
    if os.path.dirname(named) and not os.path.isabs(named):
        os.environ["PYTHON"] = os.path.abspath(os.path.join(started, named))


class Loader(unittest.TestLoader):
    """Discovery that loads the modules of one suite and never imports another one."""

    def __init__(self, wanted):
        super().__init__()
        self.wanted = set(wanted)

    def _match_path(self, path, full_path, pattern):
        return super()._match_path(path, full_path, pattern) \
            and Path(full_path).resolve().relative_to(ROOT).as_posix() in self.wanted


def cases_of(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases_of(item)
        else:
            yield item


def module_of(case):
    """The file of the module that a loaded case is of, relative to the checkout, or None for a module that failed to load."""
    module = sys.modules.get(type(case).__module__)
    try:
        return Path(module.__file__).resolve().relative_to(ROOT).as_posix()
    except (AttributeError, TypeError, ValueError):
        return None


class Result(unittest.TextTestResult):
    """The result of unittest, with the time that each module took: its fixtures count for the test behind them."""

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        self.seconds, self.mark = {}, time.perf_counter()

    def stopTest(self, test):
        super().stopTest(test)
        now, name = time.perf_counter(), module_of(test) or "a module that did not load"
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self.mark
        self.mark = now


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=SUITES, default="twin", help="default: twin")
    parser.add_argument("--list", action="store_true", help="print the modules of each suite and run nothing")
    parser.add_argument("--module", action="append", metavar="FILE",
                        help="run this test module of the suite alone; may be repeated; a part writes no receipt")
    parser.add_argument("--quiet", action="store_true", help="one character per test, as unittest without -v")
    parser.add_argument("--slowest", type=int, default=8, metavar="N", help="name the N modules that took longest")
    parser.add_argument("--current", action="store_true",
                        help="demo: run nothing, and end with status 0 only when the receipt shows a pass of the suite on "
                             "the bytes of this tree")
    parser.add_argument("--complete", action="store_true", help="with --current: a pass that skipped a test is none")
    parser.add_argument("--no-receipt", action="store_true",
                        help="demo and all: write no receipt of a pass (a run of a part of the suite)")
    args = parser.parse_args(argv)
    environment()
    from ocudu_cuda_isac.evaluation import baseline
    try:
        split = baseline.suites_of(ROOT)
    except baseline.BaselineError as error:
        parser.exit(2, f"run_tests: {error}\n")
    if args.list:
        for name in ("demo", "twin"):
            cases = {module: baseline.count_cases(ROOT / module) for module in split[name]}
            print(f"run_tests: suite {name}: {len(cases)} modules, {sum(cases.values())} test functions")
            for module in split[name]:
                print(f"  {cases[module]:4d}  {module}")
        return 0
    if args.current:
        if args.suite != "demo" or args.module:
            parser.exit(2, "run_tests: --current reads the receipt of the whole demonstration suite: --suite demo\n")
        record = None
        if (ROOT / baseline.BASELINE_FILE).is_file():
            try:
                record = baseline.load_record(ROOT / baseline.BASELINE_FILE)[0]
            except baseline.BaselineError as error:
                parser.exit(2, f"run_tests: {error}\n")
        current, said = baseline.receipt_state(ROOT, baseline.load_receipt(ROOT), record, args.complete)
        print("run_tests: the demonstration suite is " + ("not run again: " if current else "owed: ") + said)
        return 0 if current else 1
    wanted = split["demo"] + split["twin"] if args.suite == "all" else split[args.suite]
    if args.module:
        named = [Path(os.path.abspath(name)).relative_to(ROOT).as_posix() if os.path.isabs(name) else
                 Path(name).as_posix() for name in args.module]
        other = [name for name in named if name not in wanted]
        if other:
            parser.exit(2, f"run_tests: {other[0]} is no test module of the suite {args.suite}: python "
                           "scripts/run_tests.py --list names the modules of each\n")
        wanted = [name for name in wanted if name in named]
    loaded = Loader(wanted).discover(str(ROOT / "tests"))
    # A loader that did not ask this class which file to load is caught here: no module of another suite ran.
    foreign = sorted({module_of(case) for case in cases_of(loaded)} - set(wanted) - {None})
    if foreign:
        parser.exit(2, f"run_tests: discovery loaded {foreign[0]}, which is not of the suite {args.suite}\n")
    print(f"run_tests: suite {args.suite}: {len(wanted)} modules, {loaded.countTestCases()} tests "
          f"({sys.executable}, Python {platform.python_version()})", file=sys.stderr, flush=True)
    # Counted before the run, which lets go of each case behind it: the cases of the twin in a run of both suites.
    twin = set(split["twin"])
    beside = sum(1 for case in cases_of(loaded) if module_of(case) in twin)
    began = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=1 if args.quiet else 2, resultclass=Result).run(loaded)
    seconds = time.perf_counter() - began
    slowest = sorted(result.seconds.items(), key=lambda item: -item[1])[:max(args.slowest, 0)]
    if slowest:
        print("run_tests: the modules that took longest: "
              + ", ".join(f"{name.rsplit('/', 1)[-1]} {took:.1f} s" for name, took in slowest), file=sys.stderr)
    if result.testsRun == 0:
        print(f"run_tests: the suite {args.suite} ran no test: an empty run closes nothing", file=sys.stderr)
        return 1
    if not result.wasSuccessful():
        return 1
    if args.suite in ("demo", "all") and not args.no_receipt and not args.module:
        # The receipt is that of the demonstration suite: in a run of both suites a test of the twin is not
        # counted, and neither is one that the twin skipped. A skip that names no module counts.
        ran = result.testsRun - beside
        skipped = sum(1 for case, _ in result.skipped if module_of(case) not in twin)
        made = baseline.receipt(ROOT, ran, skipped, round(seconds, 1), {
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "host": platform.node(),
            "python": platform.python_version(), "modules": len(split["demo"]),
            "slowest": [{"module": name, "seconds": round(took, 1)} for name, took in slowest]})
        path = ROOT / baseline.RECEIPT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(made, indent=2, sort_keys=True) + "\n", encoding="ascii")
        print(f"run_tests: the demonstration suite passed on the bytes of this tree: {ran} tests, {skipped} skipped, "
              f"{seconds:.0f} s ({baseline.RECEIPT_FILE})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
