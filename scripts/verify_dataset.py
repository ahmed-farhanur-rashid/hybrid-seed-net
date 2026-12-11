"""Verify the immutable native cache and its complete sample coverage."""

import sys

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["offline", "verify", *sys.argv[1:]]))
