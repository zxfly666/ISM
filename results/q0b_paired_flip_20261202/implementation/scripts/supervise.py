#!/usr/bin/env python3
"""Detach Q0-B from SSH and enforce its original absolute wall-clock deadline."""

import argparse
import fcntl
import os
from pathlib import Path
import runpy
import sys
import time


REPO = Path(__file__).resolve().parents[2]
for root in (REPO / "src", REPO / "q0_w96_l1_medium_early20/src", REPO / "q0b/src"):
    sys.path.insert(0, str(root))
from q0.common import atomic_json, read_json
from q0b.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--pinned-archive", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    source = args.source_run.resolve()
    if run == source or run.is_relative_to(source) or source.is_relative_to(run):
        raise ValueError("The Q0-B run must be separate from the Q0-A source")
    run.parent.mkdir(parents=True, exist_ok=True)
    with (run.parent / (run.name + ".supervisor.lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return supervise(args, run)


def supervise(args, run):
    budget = load_config()["budget"]
    clock = run / "manifests/runtime_budget.json"
    if args.resume:
        if not clock.is_file():
            raise FileNotFoundError("The original Q0-B budget is required for resume")
        existing = read_json(clock)
        if existing["deadline_unix"] - existing["started_unix"] != budget["total_seconds"]:
            raise ValueError("Invalid Q0-B wall-clock duration")
        if (run / "status.json").exists() and read_json(run / "status.json")["state"] == "complete":
            raise ValueError("Q0-B run is already complete")
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"Run already exists: {run}")
        now = time.time()
        atomic_json(clock, {"started_unix": now, "deadline_unix": now + budget["total_seconds"],
                            "total_seconds": budget["total_seconds"],
                            "scope": "source verification, preflight, both arms and final evaluation"}, exclusive=True)
    execute = runpy.run_path(str(REPO / "q0_w96_l1_medium_early20/scripts/supervise.py"))["run_supervised"]
    cmd = [sys.executable, str(Path(__file__).with_name("run_q0b.py")), "--run-dir", str(run),
           "--source-run", str(args.source_run.resolve()), "--pinned-archive", str(args.pinned_archive.resolve())]
    if args.resume:
        cmd.append("--resume")
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    record = lambda suffix: run.parent / (run.name + suffix)
    code = execute(cmd, cwd=REPO, env=env, log_path=record(".console.log"), clock=clock,
                   control=record(".process.json"), hard_stop=record(".hard_stop.json"),
                   fallback_deadline=read_json(clock)["deadline_unix"],
                   deadline_warning_seconds=budget["hard_stop_grace_seconds"])
    if record(".hard_stop.json").exists():
        # The reused supervisor's fixed Q0-A label describes the same deadline
        # mechanism, but Q0-B uses its original 90-minute limit.
        hard_stop = read_json(record(".hard_stop.json"))
        hard_stop["reason"] = "absolute_q0b_90_minute_budget"
        atomic_json(record(".hard_stop.json"), hard_stop)
    atomic_json(record(".exit.json"), {"exit_code": code, "ended_unix": time.time()})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
