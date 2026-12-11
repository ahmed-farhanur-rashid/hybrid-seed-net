"""Run a train, matrix, evaluate, resume or status command."""

import sys

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main([*sys.argv[1:]]))
