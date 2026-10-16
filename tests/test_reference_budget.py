from collections import deque

import numpy as np
import pytest

from research_loop.runner import run
from research_loop.tasks.sequence import SequenceTask


def setup(monkeypatch, *, fail=False):
    task = SequenceTask({'kind':'sequence','oracle':'demo'})
    initial = task.initial(np.random.default_rng(7))
    issued = []
    class Process:
        def __init__(self, *args, **kwargs):
            self.index = 0
            self.queue = deque()
        def receive(self):
            if self.queue:
                return self.queue.popleft()
            candidate = initial[min(self.index,3)]
            return {'event':'evaluate','payload':candidate.payload,
                    'phase':'initial' if self.index<4 else 'optimizer','requires_grad':False}
        def send(self,message):
            issued.append(message['action'])
            if message['action']=='stop':
                self.queue.append({'event':'finished','reason':'evaluation_budget'})
                return
            if fail:
                raise RuntimeError('lost child after reservation')
            candidate = initial[min(self.index,3)]
            self.index += 1
            self.queue.append({'event':'result','evaluation_index':self.index-1,'candidate_id':candidate.id,'utility':-10.,'seconds':.1,
                               'metrics':{'oracle':'official','energy':10.}})
        def close(self):
            pass
    monkeypatch.setattr('research_loop.runner.make_task',lambda config:task)
    monkeypatch.setattr('research_loop.oracle_process.OracleProcess',Process)
    config={'task':{'kind':'sequence','oracle':'official','evaluator_image':'test-only'},'method':'official',
            'reference':{'name':'adabeam','parameters':{}},'seed':7,'budget':8,'pool_size':8,
            'agent':{'backend':'heuristic'}}
    return config,issued


def test_internal_and_duplicate_forwards_all_count_and_resume_is_free(tmp_path,monkeypatch):
    config,issued=setup(monkeypatch)
    state=run(config,tmp_path)
    assert state['status']=='completed' and len(state['observations'])==8
    assert issued==['evaluate']*8+['stop']
    assert len({o['candidate']['id'] for o in state['observations']})==4
    assert run(config,tmp_path,resume=True)==state
    assert issued==['evaluate']*8+['stop']


def test_unknown_official_forward_is_charged_and_partial_replay_rejected(tmp_path,monkeypatch):
    import json
    config,issued=setup(monkeypatch,fail=True)
    with pytest.raises(RuntimeError,match='lost child'):
        run(config,tmp_path)
    state=json.loads((tmp_path/'state.json').read_text())
    assert len(state['observations'])==1 and state['observations'][0]['status']=='interrupted'
    assert state['observations'][0]['utility'] is None
    with pytest.raises(ValueError,match='partial native optimizer'):
        run(config,tmp_path,resume=True)
    assert issued==['evaluate']


@pytest.mark.parametrize('flag', [True, None, 0])
def test_enformer_preparation_rejects_hidden_constructor_forwards(tmp_path, flag):
    import json
    from research_loop.tasks.sequence import BENCHMARK_REVISION
    manifest={'benchmark_source':{'revision':BENCHMARK_REVISION},
              'case_id':'enformer_muscle_not_liver', 'model_init_args':{}}
    if flag is not None:
        manifest['model_init_args']['run_sanity_checks']=flag
    (tmp_path/'prepared_manifest.json').write_text(json.dumps(manifest))
    # Fail before even reading weights or starting an oracle process.
    with pytest.raises(ValueError,match='constructor sanity forwards'):
        SequenceTask({'oracle':'official','prepared_dir':str(tmp_path)})


def test_preparation_disables_enformer_constructor_forwards():
    from research_loop.preparation.sequence import _model_init_args
    assert _model_init_args('enformer_muscle_not_liver',1.)['run_sanity_checks'] is False


@pytest.mark.parametrize('reference', [
    {'name':name,'parameters':{}} for name in ('gradabeam','fastseqprop','ledidi')
] + [
    {'name':'directed_evolution','parameters':{'use_tism':True}},
    {'name':'beam_search','parameters':{'init_order_method':'tism_fixed'}},
    {'name':'beam_search','parameters':{'init_order_method':'tism_reverse'}},
])
def test_white_box_configuration_rejected_before_oracle(tmp_path, monkeypatch, reference):
    config,issued=setup(monkeypatch)
    config['reference']=reference
    with pytest.raises(ValueError,match='black-box'):
        run(config,tmp_path)
    assert issued==[] and not (tmp_path/'state.json').exists()


def test_score_only_oracle_exposes_no_white_box_interfaces():
    from research_loop.reference_contract import ScoreOnlyOracle
    oracle=ScoreOnlyOracle(lambda sequences:np.zeros(len(sequences)),list('ACGT'))
    assert oracle(['ACGT']).tolist()==[0.]
    for name in ('model','parameters','inference_on_tensor','tism','tism_torch','get_tism'):
        assert not hasattr(oracle,name)
