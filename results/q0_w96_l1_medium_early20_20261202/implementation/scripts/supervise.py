#!/usr/bin/env python3
"""Run the experiment detached with a hard 10-hour process-group deadline."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _signal_group(pgid, signum):
    """The leader may already have exited while descendants remain alive."""
    try:
        os.killpg(pgid, signum)
        return True
    except ProcessLookupError:
        return False


def _runtime_deadline(clock, previous_deadline):
    if not clock.exists():
        return previous_deadline
    deadline = float(json.loads(clock.read_text())['deadline_unix'])
    if not math.isfinite(deadline):
        raise ValueError('Runtime deadline must be finite')
    # Neither resume nor an unexpected later clock value can extend this limit.
    return min(previous_deadline, deadline)


def _cleanup_group(child, deadline, grace_seconds):
    """Bound cleanup by both a short grace period and the original deadline."""
    pgid = child.pid
    if _signal_group(pgid, signal.SIGTERM):
        cutoff = min(deadline, time.time() + grace_seconds)
        while time.time() < cutoff:
            child.poll()  # Reap the leader, but still inspect its process group.
            if not _signal_group(pgid, 0):
                break
            time.sleep(min(.05, max(0., cutoff - time.time())))
        _signal_group(pgid, signal.SIGKILL)
    child.poll()
    remaining = deadline - time.time()
    if child.returncode is None and remaining > 0:
        try:
            child.wait(timeout=min(1., remaining))
        except subprocess.TimeoutExpired:
            pass  # Never wait beyond the original deadline after SIGKILL.


def run_supervised(command, *, cwd, env, log_path, clock, control,
                   hard_stop, fallback_deadline, poll_seconds=.25,
                   stop_grace_seconds=5., deadline_warning_seconds=90.):
    """Supervise one process group; also usable with tiny synthetic test jobs."""
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous_handlers = {sig:signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in previous_handlers:
        signal.signal(sig, request_stop)
    child = None
    deadline = fallback_deadline
    try:
        # Read a resumed clock before spawning, so an expired run cannot start.
        deadline = _runtime_deadline(clock, deadline)
        if time.time() >= deadline or stop_requested:
            return -signal.SIGTERM
        with log_path.open('a',buffering=1) as log:
            child=subprocess.Popen(command,cwd=cwd,env=env,stdout=log,
                                   stderr=subprocess.STDOUT,start_new_session=True)
            control.write_text(json.dumps({'supervisor_pid':os.getpid(),'child_pid':child.pid,
                'started_unix':time.time(),'command':command,'log':str(log_path)},indent=2))
            requested=False
            while child.poll() is None:
                deadline = _runtime_deadline(clock, deadline)
                now=time.time()
                if stop_requested:
                    _signal_group(child.pid,signal.SIGTERM)
                    break
                if now>=deadline:
                    _signal_group(child.pid,signal.SIGKILL)
                    hard_stop.write_text(json.dumps({'reason':'absolute_10h_budget',
                        'deadline_unix':deadline,'stopped_unix':now,'child_pid':child.pid},indent=2))
                    break
                if now>=deadline-deadline_warning_seconds and not requested:
                    _signal_group(child.pid,signal.SIGTERM); requested=True
                time.sleep(min(poll_seconds,max(0.,deadline-time.time())))
    finally:
        try:
            if child is not None:
                # Run even when the leader has exited, or supervision itself
                # failed. Descendants must never outlive their budget guardian.
                _cleanup_group(child,deadline,stop_grace_seconds)
        finally:
            for sig,handler in previous_handlers.items():
                signal.signal(sig,handler)
    return child.returncode if child.returncode is not None else -signal.SIGKILL


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if os.name!='posix': raise RuntimeError('The hard process-group supervisor runs on the Linux experiment server')
    run=args.run_dir.resolve(); run.parent.mkdir(parents=True,exist_ok=True)
    lock_path=run.parent/(run.name+'.supervisor.lock')
    import fcntl
    lock=lock_path.open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.seek(0); lock.truncate(); lock.write(str(os.getpid())); lock.flush()
    if run.exists() and any(run.iterdir()) and not args.resume:
        raise FileExistsError('Existing experiment requires --resume')
    root=Path(__file__).resolve().parents[2]
    cmd=[sys.executable,str(Path(__file__).with_name('run_q0.py')),'run','--run-dir',str(run)]
    if args.resume: cmd.append('--resume')
    env=os.environ.copy()
    env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    started=time.time(); fallback_deadline=started+36000
    log_path=run.parent/(run.name+'.console.log')
    result=run_supervised(cmd,cwd=root,env=env,log_path=log_path,
        clock=run/'manifests/runtime_budget.json',
        control=run.parent/(run.name+'.process.json'),
        hard_stop=run.parent/(run.name+'.hard_stop.json'),
        fallback_deadline=fallback_deadline)
    (run.parent/(run.name+'.exit.json')).write_text(json.dumps({'exit_code':result,'ended_unix':time.time()},indent=2))
    return result

if __name__=='__main__': raise SystemExit(main())
