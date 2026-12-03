#!/usr/bin/env python3
"""Say whether this checkout was renamed or moved after it was built, and link its former path to it.

The environment isac/, a CMake build directory, a Git worktree under build/ and the records of a
run hold the absolute path of the checkout they were made in: Python, CMake and Git write it, and
the records of a run bind it with their hashes. After the directory of the checkout is renamed or
moved, all of them still name the former path. No file of the repository names a path or the
directory of the checkout: the former path is read here from the products themselves.

A build is not relocated and a record is never rewritten. A symbolic link at the former path makes
every path that was recorded resolve into this checkout again, so that what was built and what was
accepted is used as it is.

    python scripts/checkout_path.py                      status 0: nothing to do. 1: a link is missing
    python scripts/checkout_path.py --link               leave a link to this checkout at each former path
    python scripts/checkout_path.py --link --from PATH   and at PATH, for runs that were recorded there

Standard library only: it runs with the base interpreter, before isac/ is usable.
"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VENV, BUILD = "isac", "build"
CACHE, CACHE_KEY = "CMakeCache.txt", "CMAKE_CACHEFILE_DIR:INTERNAL="


def venv_home(root):
    """The checkout in which isac/ was created, from the command that pyvenv.cfg records. None if it says none."""
    try:
        lines = (root / VENV / "pyvenv.cfg").read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, command = line.partition("=")
        if key.strip().lower() != "command":
            continue
        command = command.strip()
        # venv writes the absolute target last and unquoted: take the shortest suffix that is one, so that a
        # path with spaces stays whole.
        for start in reversed([index + 1 for index, char in enumerate(command) if char == " "]):
            target = Path(command[start:])
            if target.is_absolute() and target.name == VENV:
                return target.parent
    return None


def build_homes(root):
    """The checkouts in which the build directories under build/ were configured, from their CMake caches."""
    found = []
    for cache in sorted((root / BUILD).glob(f"*/{CACHE}")):
        tail = cache.parent.relative_to(root).parts
        try:
            lines = cache.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if line.startswith(CACHE_KEY):
                made = Path(line[len(CACHE_KEY):].strip())
                if made.is_absolute() and made.parts[-len(tail):] == tail:
                    found.append(made.parents[len(tail) - 1])
                break
    return found


def former(root=ROOT, named=()):
    """Every path other than root that the products of this checkout, or the caller, name as its place."""
    root, paths = Path(root), []
    for path in [venv_home(root), *build_homes(root), *named]:
        if path is None:
            continue
        path = Path(os.path.normpath(Path(path).expanduser().absolute()))
        if path != root and path not in paths:
            paths.append(path)
    return paths


def state_of(path, root=ROOT):
    """What lies at a former path: 'linked', 'missing', 'stale' (a link to nothing) or 'taken'."""
    root = Path(root)
    if path in root.parents or root in path.parents:
        return "taken"
    if path.is_symlink() and not path.exists():
        return "stale"
    if not path.exists():
        return "missing"
    return "linked" if path.resolve() == root.resolve() else "taken"


def link(path, root=ROOT):
    """Leave a symbolic link to root at a former path that is free. Nothing that exists is replaced."""
    if path.is_symlink() and not path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(root, target_is_directory=True)


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--link", action="store_true", help="leave a link to this checkout at each former path")
    parser.add_argument("--from", dest="named", type=Path, action="append", default=[], metavar="PATH",
                        help="a former path of this checkout that isac/ and build/ do not name (repeatable)")
    args = parser.parse_args(argv)
    root = Path(root)

    def say(text):
        print(f"checkout_path: {text}")

    paths = former(root, args.named)
    if not paths:
        say(f"{root} is where its environment and its builds were made")
        return 0
    status = 0
    for path in paths:
        state = state_of(path, root)
        if state in ("missing", "stale") and args.link:
            try:
                link(path, root)
            except OSError as error:
                say(f"cannot leave a link at {path}: {error}")
                status = max(status, 1)
                continue
            say(f"{path} is now a link to {root}")
        elif state == "linked":
            say(f"{path} is a link to {root}")
        elif state == "taken":
            say(f"{path} exists and is not this checkout. What was built and recorded in {root} names that path, so "
                "it would be read from there. Move one of the two away, or build this checkout again")
            status = 3
        else:
            say(f"this checkout was made at {path} and is now at {root}. Its environment, its builds and its "
                "runs name the former path. Leave a link there with: make relink")
            status = max(status, 1)
    return status


if __name__ == "__main__":
    sys.exit(main())
