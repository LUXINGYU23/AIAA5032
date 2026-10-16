"""Numerical reconstruction and campaign invariants, never paid API calls."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from research_loop.contracts import Candidate
from research_loop.surrogate import GaussianProcess, empirical_tilt
from research_loop.runner import run
from research_loop.tasks.sequence import SequenceTask
from research_loop.pi_agent import PiResearchAgent
from research_loop.storage import write_json
from test_architecture import Result
from test_batch import configuration


def observations(count=25):
    return [{'status':'ok','utility':float(np.cos(i)*100+i),
             'candidate':Candidate({'number':i},[float(i%4),float(i//4)]).record()} for i in range(count)]


def test_grid_fit_matches_direct_likelihood_and_best_recent_working_set():
    history=observations(); history.insert(4,{'status':'failed','utility':None,'candidate':Candidate({'failed':1},[0.,0.]).record()})
    gp=GaussianProcess('hamming',fit_mode='grid_mll',noise=1e-4,max_observations=12,best_observations=3)
    gp.fit(history)
    successful=[o for o in history if o['status']=='ok']
    best=sorted(successful,key=lambda o:(-o['utility'],o['candidate']['id']))[:3]
    recent=[o for o in successful if o not in best][-9:]
    working=[o for o in successful if o in best+recent]
    assert gp.training_ids==[o['candidate']['id'] for o in working]
    values=np.array([o['utility'] for o in working]); y=(values-values.mean())/values.std()
    x=np.array([o['candidate']['features'] for o in working])
    expected=[]
    for length in (.02,.05,.1,.2,.4):
        k=np.exp(-np.mean(x[:,None]!=x[None,:],axis=2)/length)+(1e-4+1e-8)*np.eye(len(x))
        score=-.5*y@np.linalg.solve(k,y)-.5*np.linalg.slogdet(k)[1]-.5*len(x)*np.log(2*np.pi)
        expected.append((score,-length))
    assert gp.length_scale==-max(expected)[1]
    assert gp.center==pytest.approx(values.mean()) and gp.scale==pytest.approx(values.std())
    restored=GaussianProcess.from_snapshot({'state':gp.state(),'features':x.tolist()})
    assert np.allclose(restored.predict(x),gp.predict(x))
    assert len(gp.fit_diagnostics)==5


def test_tilt_retains_agreement_and_matches_frequency_law():
    class Neutral:
        def rank(self,candidates):return [{'id':c.id,'ucb':0.} for c in candidates]
    a,b,c=[Candidate({'i':i},[float(i)]) for i in range(3)]
    pool, selected, metadata=empirical_tilt(Neutral(),[a,a,a,b,b,c],3,pool_size=4,seed=7,history_size=4)
    by_id={row['id']:row for row in metadata['probabilities']}
    assert [by_id[v.id]['probability'] for v in (a,b,c)]==pytest.approx([9/14,4/14,1/14])
    assert len(selected)==len(set(selected))==3
    assert metadata['valid_occurrences']==6
    assert empirical_tilt(Neutral(),[c,b,a,b,a,a],3,pool_size=4,seed=7,history_size=4)[1:]==(selected,metadata)


def test_tilt_pool_cap_resume_and_unique_actual_evaluations(tmp_path):
    cfg=configuration();cfg.pop('bo_proposal')
    cfg.update(method='agent_bo',proposal_samples=72,batch_acquisition='empirical_tilt',gp={'fit_mode':'grid_mll'})
    full=run(cfg,tmp_path/'full')
    run(cfg,tmp_path/'resume',stop_after=7)
    resumed=run(cfg,tmp_path/'resume',resume=True)
    assert full['rounds']==resumed['rounds']
    assert [o['candidate']['id'] for o in full['observations']]==[o['candidate']['id'] for o in resumed['observations']]
    assert len({o['candidate']['id'] for o in full['observations']})==32
    for r in full['rounds']:
        assert len(r['proposal_occurrences'])==72 and len(r['candidates'])==48
        assert sum(x['count'] for x in r['acquisition']['reservoir'])==72


def test_three_pi_instances_keep_drafts_private_and_agreement_on_recovery(tmp_path,monkeypatch):
    task=SequenceTask({'kind':'sequence','oracle':'demo'});rng=np.random.default_rng(19)
    history=[{'candidate':c.record(),'utility':-1.,'status':'ok','seconds':0.,'metrics':{}} for c in task.initial(rng)]
    state={'identity':'test','config':{'seed':7,'batch_acquisition':'empirical_tilt'},'observations':history,'agent_usage':{'requests':0,'total_tokens':0,'seconds':0.}}
    worker=PiResearchAgent({'num_agents':3},task,state,lambda:None,tmp_path)
    panel=[];excluded={o['candidate']['id'] for o in history}
    while len(panel)<16:
        c=task.sample(rng)
        if c.id not in excluded:
            panel.append({'payload':c.payload,'rationale':'same independently chosen hypothesis'});excluded.add(c.id)
    calls=[]
    def client(instance):
        root=tmp_path/'pi'/instance;write_json(root/'sessions'/instance/'session-binding.json',{})
        def turn(t,submission_validator):
            message=json.loads(t.message);calls.append(message)
            assert message['already_proposed']==[]
            submission={'candidates':panel}
            assert not submission_validator(SimpleNamespace(submission=submission,artifacts=())).errors
            return Result(submission,{'providerCalls':1})
        return SimpleNamespace(config=SimpleNamespace(artifact_root=root),execution_state='ready',run_turn=turn)
    monkeypatch.setattr(worker,'_client',client)
    pool=worker.propose(48,{o['candidate']['id'] for o in history})
    assert len(pool)==48 and len({c.id for c in pool})==16
    assert [c.id for c in worker.propose(48,{o['candidate']['id'] for o in history})]==[c.id for c in pool]
    assert len(calls)==3


def test_insufficient_successful_measurements_use_neutral_prior():
    gp=GaussianProcess('hamming',fit_mode='grid_mll');rows=observations(3);gp.fit(rows)
    assert gp.x is None and gp.fit_diagnostics==[]
    frozen=GaussianProcess.from_snapshot({'state':gp.state(),'features':[r['candidate']['features'] for r in rows]})
    assert np.allclose(frozen.predict([[0.,0.]]),gp.predict([[0.,0.]]))


def test_invalid_thinking_rejected_before_state_or_api(tmp_path):
    cfg=configuration();cfg['agent']={'backend':'pi','thinking':'unlimited'}
    with pytest.raises(ValueError,match='thinking level'):
        run(cfg,tmp_path/'invalid')
    assert not (tmp_path/'invalid/state.json').exists()
