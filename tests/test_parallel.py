"""Concurrency, reservation recovery, and frozen-batch feedback are observable behavior."""
from threading import Barrier, Lock
import time

import pytest

from research_loop import runner
from research_loop.storage import read_json, write_json
from research_loop.tasks.sequence import SequenceTask


def config():
    return {'task':{'kind':'coloring','data_mode':'fixture'},'method':'bo','seed':7,
            'budget':16,'batch_size':16,'pool_size':24,'agent':{'backend':'heuristic'}}


def test_parallel_evaluations_overlap_but_gp_waits_for_whole_batch(tmp_path,monkeypatch):
    task=SequenceTask({'kind':'sequence','oracle':'demo'})
    original=task.evaluate
    lock,barrier=Lock(),Barrier(4)
    active=maximum=0
    completion=[]
    def evaluate(candidate,workdir):
        nonlocal active,maximum
        index=int(workdir.name)
        state=read_json(tmp_path/'state.json')
        assert state['pending'][str(index)]['candidate']['id']==candidate.id
        assert len(state['observations'])+len(state['pending'])<=16
        if index>=4:
            assert len(state['gp']['training_ids'])==4
            assert 'gp_after' not in state['rounds'][-1]
        with lock:
            active+=1;maximum=max(maximum,active)
        barrier.wait(timeout=5)
        time.sleep(.01*(4-index%4))
        with lock:
            active-=1;completion.append(index)
        if index==8:
            raise RuntimeError('failed measured method')
        return original(candidate,workdir)
    monkeypatch.setattr(task,'evaluate',evaluate)
    monkeypatch.setattr(runner,'make_task',lambda _:task)
    state=runner.run(config(),tmp_path,evaluation_workers=4)
    assert maximum==4 and completion!=list(range(16))
    assert state['status']=='completed' and len(state['observations'])==16 and not state['pending']
    assert state['observations'][8]['status']=='failed' and state['observations'][8]['utility'] is None
    record=state['rounds'][0]
    assert len(record['gp_before']['training_ids'])==4
    assert len(record['gp_after']['training_ids'])==15
    assert [o['candidate']['id'] for o in state['observations'][4:]]==record['selected_ids']


@pytest.mark.parametrize('cut',[7,16])
def test_parallel_resume_uses_durable_receipts_without_repeating_calls(tmp_path,monkeypatch,cut):
    task=SequenceTask({'kind':'sequence','oracle':'demo'})
    original=task.evaluate
    measured=[];lock=Lock()
    def evaluate(candidate,workdir):
        with lock:measured.append(candidate.id)
        return original(candidate,workdir)
    monkeypatch.setattr(task,'evaluate',evaluate)
    monkeypatch.setattr(runner,'make_task',lambda _:task)
    state=runner.run(config(),tmp_path,stop_after=cut,evaluation_workers=4)
    # Simulate a controller crash after workers persisted receipts, before ordered commit.
    completed=state['observations']
    state['observations']=completed[:4]
    state['pending']={str(i):{'index':i,'candidate':o['candidate']} for i,o in enumerate(completed[4:],4)}
    record=state['rounds'][0]
    record.pop('gp_after',None);record.pop('predictions_after',None)
    state['status']='running'
    if cut==7:
        (tmp_path/'trials/0005/observation.json').unlink()
    write_json(tmp_path/'state.json',state)
    restored=runner.run(config(),tmp_path,resume=True)
    assert restored['status']=='completed' and len(restored['observations'])==16
    assert len(measured)==len(set(measured))==16
    assert restored['evaluation_workers']==4
    assert restored['observations'][4]==completed[4]
    if cut==7:
        assert restored['observations'][5]['status']=='interrupted'
        assert restored['observations'][5]['utility'] is None
    assert len(restored['rounds'][0]['gp_after']['training_ids'])==(15 if cut==7 else 16)
