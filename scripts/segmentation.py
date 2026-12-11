"""Run segmentation preparation, annotation and reviewed comparisons."""

import sys

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["segment", *sys.argv[1:]]))
