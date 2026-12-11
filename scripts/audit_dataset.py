"""Audit the source inventory."""

import sys

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["data", "audit", *sys.argv[1:]]))
