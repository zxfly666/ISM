"""Real Linux signals against tiny idle processes; never launches Q0 itself."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


pytestmark=pytest.mark.skipif(sys.platform!='linux',reason='Linux process-group signal test')
SUPERVISOR=Path(__file__).resolve().parents[1]/'scripts/supervise.py'


def _executing(pid):
    try:
        # A dead adopted zombie cannot execute or consume experiment resources.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:
        return False


@pytest.mark.parametrize('target',['supervisor','runner'])
def test_signals_cleanup_runner_and_grandchild_within_budget(tmp_path,target):
    leaf=tmp_path/'leaf.py'
    leaf.write_text('import os,signal,sys,time\nfrom pathlib import Path\n'
                    'signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                    'Path(sys.argv[1]).write_text(str(os.getpid()))\n'
                    'while True: time.sleep(.01)\n')
    runner=tmp_path/'runner.py'
    runner.write_text('import json,os,signal,subprocess,sys,time\nfrom pathlib import Path\n'
                      'signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                      'root=Path(sys.argv[1])\n'
                      'child=subprocess.Popen([sys.executable,str(root/"leaf.py"),str(root/"leaf.pid")])\n'
                      'while not (root/"leaf.pid").exists(): time.sleep(.01)\n'
                      '(root/"ready.tmp").write_text(json.dumps([os.getpid(),child.pid]))\n'
                      '(root/"ready.tmp").rename(root/"ready.json")\n'
                      'while True: time.sleep(.01)\n')
    harness=tmp_path/'harness.py'
    harness.write_text('import ctypes,importlib.util,json,os,sys,time\nfrom pathlib import Path\n'
        '# Adopt and reap tiny grandchildren so this test leaves no zombies.\n'
        'assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0\n'
        'spec=importlib.util.spec_from_file_location("supervise",sys.argv[1])\n'
        'module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n'
        'root=Path(sys.argv[2]); started=time.time()\n'
        'result=module.run_supervised([sys.executable,str(root/"runner.py"),str(root)],\n'
        ' cwd=root,env=os.environ.copy(),log_path=root/"log",clock=root/"clock.json",\n'
        ' control=root/"control.json",hard_stop=root/"hard_stop.json",\n'
        ' fallback_deadline=started+30,poll_seconds=.01,stop_grace_seconds=.15,\n'
        ' deadline_warning_seconds=0)\n'
        'end=time.monotonic()+.3\n'
        'while time.monotonic()<end:\n'
        ' try:\n'
        '  pid,_=os.waitpid(-1,os.WNOHANG)\n'
        '  if pid==0: time.sleep(.01)\n'
        ' except ChildProcessError: break\n'
        '(root/"result.json").write_text(json.dumps({"result":result,"seconds":time.time()-started}))\n')
    supervisor=subprocess.Popen([sys.executable,str(harness),str(SUPERVISOR),str(tmp_path)])
    pids=[]
    try:
        until=time.monotonic()+2.
        while not (tmp_path/'ready.json').exists() and time.monotonic()<until:
            assert supervisor.poll() is None
            time.sleep(.01)
        assert (tmp_path/'ready.json').exists(),'Synthetic process tree failed to become ready'
        pids=json.loads((tmp_path/'ready.json').read_text())
        assert all(_executing(pid) for pid in pids)
        if target=='supervisor':
            supervisor.send_signal(signal.SIGTERM)
        else:
            os.kill(pids[0],signal.SIGKILL)
        assert supervisor.wait(timeout=2.)==0
        result=json.loads((tmp_path/'result.json').read_text())
        assert result['result']==-signal.SIGKILL
        assert result['seconds']<4.
        assert not any(_executing(pid) for pid in pids)
    finally:
        if supervisor.poll() is None:
            supervisor.send_signal(signal.SIGTERM)
            try: supervisor.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                supervisor.kill(); supervisor.wait(timeout=1.)
        if not pids and (tmp_path/'control.json').exists():
            pids=[json.loads((tmp_path/'control.json').read_text())['child_pid']]
        if pids:
            try: os.killpg(pids[0],signal.SIGKILL)
            except ProcessLookupError: pass
