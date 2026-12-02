#!/usr/bin/env python3
"""Execute the frozen Q0-B protocol on the server."""

import argparse
import os
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[2]
for root in (REPO / "src", REPO / "q0_w96_l1_medium_early20/src", REPO / "q0b/src"):
    sys.path.insert(0, str(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--pinned-archive", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from q0b.runner import run

    return run(args.run_dir.resolve(), args.source_run.resolve(), args.pinned_archive.resolve(), resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
