#!/usr/bin/env python3
"""Supervise Q0-C in a server process group, with a persistent absolute deadline."""

import argparse
import fcntl
import os
from pathlib import Path
import runpy
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
for path in ("src", "q0_w96_l1_medium_early20/src", "q0c/src"):
    sys.path.insert(0, str(ROOT / path))
from q0.common import atomic_json, read_json
from q0c.config import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--source-run", required=True, type=Path)
    p.add_argument("--pinned-archive", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    run, source = args.run_dir.resolve(), args.source_run.resolve()
    if run == source or run.is_relative_to(source) or source.is_relative_to(run):
        raise ValueError("Q0-C must use a separate experiment directory")
    run.parent.mkdir(parents=True, exist_ok=True)
    with run.with_name(run.name + ".supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return supervise(args, run, source)


def supervise(args, run, source):
    budget = load_config()["budget"]
    clock = run / "manifests/runtime_budget.json"
    if args.resume:
        if not clock.exists():
            raise FileNotFoundError("Original Q0-C runtime budget is missing")
        if (run / "status.json").exists() and read_json(run / "status.json")["state"] == "complete":
            raise ValueError("Q0-C is already complete")
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"Existing output requires --resume: {run}")
        now = time.time()
        atomic_json(clock, {"started_unix": now, "deadline_unix": now + budget["total_seconds"],
                            "total_seconds": budget["total_seconds"], "basis": budget["basis"],
                            "scope": "source verification, preflight, four arms, statistics and report"},
                    exclusive=True)
    saved = read_json(clock)
    if saved["deadline_unix"] - saved["started_unix"] != budget["total_seconds"]:
        raise ValueError("Persisted Q0-C wall-clock budget differs")
    execute = runpy.run_path(str(ROOT / "q0_w96_l1_medium_early20/scripts/supervise.py"))["run_supervised"]
    args_list = [sys.executable, str(Path(__file__).with_name("run_q0c.py")), "--run-dir", str(run),
                 "--source-run", str(source), "--pinned-archive", str(args.pinned_archive.resolve())]
    if args.resume:
        args_list.append("--resume")
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    record = lambda suffix: run.with_name(run.name + suffix)
    code = execute(args_list, cwd=ROOT, env=env, log_path=record(".console.log"), clock=clock,
                   control=record(".process.json"), hard_stop=record(".hard_stop.json"),
                   fallback_deadline=saved["deadline_unix"], deadline_warning_seconds=budget["hard_stop_grace_seconds"])
    if record(".hard_stop.json").exists():
        payload = read_json(record(".hard_stop.json"))
        payload["reason"] = "absolute_q0c_budget"
        atomic_json(record(".hard_stop.json"), payload)
    atomic_json(record(".exit.json"), {"exit_code": code, "ended_unix": time.time()})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
