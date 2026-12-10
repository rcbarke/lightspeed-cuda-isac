#!/usr/bin/env python3
"""Run an accepted integration driver at a cell whose ring records are larger than the consumer's default.

A command of the gate of implementation index I-02, not part of unit discovery. The accepted
drivers that read a ring start the consumer obs_tail without the option --record-bytes, so it
holds each record in its default of 32,768 bytes. A record of the demonstration cell is 20,492
bytes. A record of ota_100mhz is 108,404 bytes: the header of 256, the host block of 40, 3,276
bytes of validity bits and a payload of 104,832. obs_tail then ends with status 2 and says:
"a record of this ring holds up to 108404 bytes. Name it with --record-bytes".

This launcher loads the accepted driver as it is, wraps the one function that writes the command
of a consumer so that a native consumer is also given --record-bytes, and calls the driver's
main. No file of the driver, of the consumer or of the ring is edited, and the driver hashes and
names its own file as before.

    python tests/integration/cell_stage.py --driver tests/integration/native_estimate.py \\
        --record-bytes 131072 -- --config CONFIG --s31-run RUN --output-dir DIR
"""

import argparse
import importlib.util
from pathlib import Path
import sys

OPTION = "--record-bytes"


class StageError(ValueError):
    """The launcher cannot run the driver it was given. The message says why."""


def load_driver(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise StageError(f"the driver {path} is not a file")
    spec = importlib.util.spec_from_file_location(path.stem + "_accepted_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def widen(module, record_bytes):
    """Wrap the consumer command of a loaded driver. Returns the function it replaced."""
    if type(record_bytes) is not int or record_bytes < 32768:
        raise StageError("--record-bytes is an integer from the default of the consumer, 32768")
    inner = getattr(module, "consumer_command", None)
    if not callable(inner) or not callable(getattr(module, "main", None)):
        raise StageError("the driver has no consumer_command and main: it starts no consumer of a ring")

    def consumer_command(tools, consumer, socket, after_pid):
        command = list(inner(tools, consumer, socket, after_pid))
        # The reference reader is Python and sizes a record from the header of the ring.
        if consumer.get("reader") != "reference" and OPTION not in command:
            command += [OPTION, str(record_bytes)]
        return command

    module.consumer_command = consumer_command
    return inner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--driver", required=True, type=Path, help="the accepted driver to run")
    parser.add_argument("--record-bytes", required=True, type=int, help="the largest record of a ring of the cell")
    parser.add_argument("rest", nargs=argparse.REMAINDER, help="after --, the arguments of the driver")
    args = parser.parse_args(argv)
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    try:
        module = load_driver(args.driver)
        widen(module, args.record_bytes)
    except StageError as error:
        parser.exit(2, f"cell_stage: {error}\n")
    print(f"cell_stage: {args.driver} with {OPTION} {args.record_bytes} for every native consumer", flush=True)
    return module.main(rest)


if __name__ == "__main__":
    sys.exit(main())
