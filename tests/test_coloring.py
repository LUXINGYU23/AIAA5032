import io
import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from research_loop.tasks.coloring import ColoringTask, method_files
from research_loop.tasks.coloring_execution import _read_colors
from research_loop.runner import run, evaluate_holdout


def task_config():
    return {'kind':'coloring','data_mode':'fixture','execution':'macos' if sys.platform=='darwin' else 'docker','seconds_per_graph':1}


@pytest.fixture
def admission_task(monkeypatch):
    monkeypatch.setattr('research_loop.tasks.coloring.runtime_identity',lambda _: {'backend':'admission-test'})
    return ColoringTask(task_config())


def test_archive_canonicalization_and_source_only_features(admission_task):
    task=admission_task
    original=task.initial(np.random.default_rng(0))[0]
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w') as archive:
        for name, source in reversed(list(original.payload['files'].items())):
            raw=source.encode(); info=tarfile.TarInfo(name)
            info.size,info.mtime=len(raw),123456789
            archive.addfile(info,io.BytesIO(raw))
    files=method_files(buffer.getvalue())
    assert task.admit({'files':files},'different rationale').id==original.id
    files['solver.py']+='\n# an irrelevant comment\n'
    assert task.admit({'files':files}).features==original.features
    assert task.admit({'files':files}).id!=original.id
    for bad in ['../solver.py','/solver.py','a/../../solver.py','a\\solver.py','a//solver.py','a.txt']:
        with pytest.raises(ValueError):task.admit({'files':{'solver.py':'def solve(data): pass',bad:'x=1'}})
    with pytest.raises(ValueError):task.admit({'files':{'solver.py':'not python !'}})
    with pytest.raises(ValueError):task.admit({'files':{'solver.py':'x=1'}})
    with pytest.raises(ValueError):task.admit({'files':{'solver.py':'#'*(1024*1024+1)}})
    assert all(g['name'] not in json.dumps(task.describe()) for g in task.holdout[0]['instances'])


def test_archive_links_duplicates_and_output_symlinks_rejected(tmp_path):
    for kind in ('link','duplicate','traversal'):
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w') as archive:
            info=tarfile.TarInfo('../solver.py' if kind=='traversal' else 'solver.py')
            if kind=='link':info.type=tarfile.SYMTYPE;info.linkname='/etc/passwd'
            archive.addfile(info,io.BytesIO())
            if kind=='duplicate':archive.addfile(info,io.BytesIO())
        with pytest.raises(ValueError):method_files(buffer.getvalue())
    target=tmp_path/'secret';target.write_text('{"colors":[1]}')
    link=tmp_path/'decision.json';link.symlink_to(target)
    with pytest.raises(OSError):_read_colors(link)


real_execution=pytest.mark.skipif(sys.platform!='darwin' and os.environ.get('RESEARCH_TEST_DOCKER')!='1',reason='real coloring execution needs macOS or explicit Docker image')


@real_execution
def test_full_method_scoring_isolation_failures_and_holdout(tmp_path):
    task=ColoringTask(task_config())
    source='def solve(data):\n return {"colorings":[[i%2 for i in range(g["n_vertices"])] for g in data["instances"]]}\n'
    c=task.admit({'files':{'solver.py':source}})
    score,metrics=task.evaluate(c,tmp_path/'valid')
    assert score==pytest.approx(round((6/7+10/11)/2,6))
    assert metrics['total_conflicts']==2
    partial=source.replace('return {','if data["instances"][0]["n_vertices"]==7: return {"colorings":[[]]}\n return {')
    score,metrics=task.evaluate(task.admit({'files':{'solver.py':partial}}),tmp_path/'partial')
    assert score==round((10/11)/2,6) and metrics['n_invalid_or_timed_out']==1
    for index,bad in enumerate(['def solve(data):\n while True: pass\n', 'def solve(data):\n return {"colorings":[[True]*data["instances"][0]["n_vertices"]]}']):
        with pytest.raises(RuntimeError,match='no valid measurement'):task.evaluate(task.admit({'files':{'solver.py':bad}}),tmp_path/f'bad-{index}')
    secret=tmp_path/'secret';secret.write_text('private')
    probe=f'''import os,socket

def solve(data):
 for action in (lambda:open({str(secret)!r}).read(), lambda:socket.create_connection(('127.0.0.1',9),timeout=.1)):
  try: action()
  except OSError: pass
  else: raise AssertionError('sandbox escaped')
 assert 'DEEPSEEK_API_KEY' not in os.environ
 return {{'colorings':[[i%2 for i in range(g['n_vertices'])] for g in data['instances']]}}
'''
    assert task.evaluate(task.admit({'files':{'solver.py':probe}}),tmp_path/'isolation')[0]>0
    cfg={'task':task_config(),'budget':4,'agent':{'backend':'heuristic'}}
    state=run(cfg,tmp_path/'run')
    assert state['status']=='completed'
    before=(tmp_path/'run/state.json').read_bytes()
    assert evaluate_holdout(tmp_path/'run')==evaluate_holdout(tmp_path/'run')
    assert (tmp_path/'run/state.json').read_bytes()==before


def test_native_inputs_remain_sealed_and_no_independent_holdout(admission_task):
    # No network/data dependency: the real pinned-source check is a separate smoke run.
    task=admission_task
    task.holdout=None
    with pytest.raises(ValueError,match='no independent holdout'):
        task.evaluate(task.initial(np.random.default_rng(0))[0],Path('unused'),holdout=True)
