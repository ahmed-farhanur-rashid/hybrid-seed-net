"""Start the local seed-mask review workstation."""

import argparse
from pathlib import Path

from src.segmentation.review import serve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve(args.root.resolve(), args.port)
