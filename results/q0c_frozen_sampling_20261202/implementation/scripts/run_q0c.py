#!/usr/bin/env python3
"""Run the frozen Q0-C four-arm experiment."""

import argparse
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
for path in ("src", "q0_w96_l1_medium_early20/src", "q0b/src", "q0c/src"):
    sys.path.insert(0, str(ROOT / path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--source-run", required=True, type=Path)
    p.add_argument("--pinned-archive", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from q0c.runner import run

    return run(args.run_dir.resolve(), args.source_run.resolve(), args.pinned_archive.resolve(), resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
