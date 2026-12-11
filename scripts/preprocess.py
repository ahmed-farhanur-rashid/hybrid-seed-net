"""Freeze, build or verify native offline representations."""

import sys

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["offline", *sys.argv[1:]]))
