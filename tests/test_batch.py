import copy
import json

import numpy as np
import pytest

from research_loop.agents import ResearchAgent
from research_loop.runner import run, validate_config
from research_loop.surrogate import GaussianProcess
from research_loop.tasks.sequence import SequenceTask


def configuration():
    return {'task': {'kind': 'sequence', 'oracle': 'demo'}, 'method': 'bo', 'seed': 7,
            'budget': 32, 'batch_size': 16, 'pool_size': 48, 'bo_proposal': 'incumbent',
            'gp': {'length_scale': .05, 'noise': .001, 'beta': 2.}, 'agent': {'backend': 'heuristic'}}


def test_sealed_batch_resume_and_incumbent_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(ResearchAgent, 'propose', lambda *args: pytest.fail('pure BO called an agent'))
    config = configuration()
    full = run(config, tmp_path/'full')
    run(config, tmp_path/'resume', stop_after=7)
    recovered = run(config, tmp_path/'resume', resume=True)
    assert full['observations'] == recovered['observations'] or [
        (o['candidate'], o['utility']) for o in full['observations']] == [
        (o['candidate'], o['utility']) for o in recovered['observations']]
    assert [len(r['selected_ids']) for r in full['rounds']] == [12, 16]
    assert len({o['candidate']['id'] for o in full['observations']}) == 32
    assert full['agent_usage']['requests'] == 0
    for record in full['rounds']:
        before = full['observations'][:record['trial_index']]
        parent = max(before, key=lambda o: o['utility'])['candidate']
        assert record['parent_id'] == parent['id']
        for candidate in record['candidates']:
            assert np.sum(np.asarray(candidate['features']) != parent['features']) <= 5
        assert record['gp_before']['training_ids'] == [o['candidate']['id'] for o in before]
        assert len(record['gp_after']['training_ids']) == record['batch_end']
        for i, step in enumerate(record['acquisition']['steps']):
            assert step['pending_ids'] == record['selected_ids'][:i]
            assert step['selected'] == min(step['scores'], key=lambda r: (-r['qnei'], r['id']))['id']


def test_sampler_can_retain_more_than_five_start_relative_edits():
    task = SequenceTask(configuration()['task'])
    parent = task.admit({'mutations': [{'position': p, 'base': 'T' if task.start[p] != 'T' else 'A'}
                                     for p in task.positions[:12]]})
    proposal = task.sample(np.random.default_rng(9), parent.payload)
    assert len(proposal.payload['mutations']) > 5
    assert np.sum(np.asarray(proposal.features) != parent.features) <= 5


def test_joint_qnei_matches_direct_covariance_draws(tmp_path):
    state = run({**configuration(), 'budget': 16}, tmp_path)
    record = state['rounds'][0]
    gp = record['gp_before']
    x = np.asarray([o['candidate']['features'] for o in state['observations'][:4]])
    pool = sorted(record['candidates'], key=lambda c: c['id'])
    joint = np.concatenate([x, [c['features'] for c in pool]])
    def k(a, b):
        return np.exp(-np.mean(a[:, None] != b[None, :], axis=2)/gp['length_scale'])
    train = k(x,x) + (gp['noise_variance']+1e-10)*np.eye(4)
    cross = k(joint,x)
    y = (np.asarray([o['utility'] for o in state['observations'][:4]])-gp['center'])/gp['scale']
    mean = gp['center']+gp['scale']*cross@np.linalg.solve(train,y)
    cov = gp['scale']**2*(k(joint,joint)-cross@np.linalg.solve(train,cross.T))
    acq = record['acquisition']
    factor = np.linalg.cholesky((cov+cov.T)/2+acq['posterior_jitter']*np.eye(len(joint)))
    draws = mean[:,None]+factor@np.random.default_rng(acq['seed']).standard_normal((len(joint),acq['mc_samples']))
    best = draws[:4].max(axis=0)
    indices = {c['id']: i+4 for i,c in enumerate(pool)}
    for step in acq['steps']:
        for row in step['scores']:
            expected = np.maximum(draws[indices[row['id']]]-best,0).mean()
            assert row['qnei'] == pytest.approx(expected,abs=1e-7)
        best = np.maximum(best,draws[indices[step['selected']]])


def test_plain_batch_configuration_is_bounded():
    config = configuration()
    config.pop('bo_proposal')
    config.update(method='agent_only', pool_size=16, agent={'backend':'pi','context_mode':'plain','num_agents':1})
    validate_config(config)
    config['pool_size'] = 48
    with pytest.raises(ValueError,match='pool equal'):
        validate_config(config)


def test_failure_in_batch_charges_budget_and_never_enters_gp(tmp_path,monkeypatch):
    original = SequenceTask.evaluate
    count = 0
    def failing(self, candidate, workdir, **kwargs):
        nonlocal count
        count += 1
        if count == 9:
            raise RuntimeError('injected failure')
        return original(self,candidate,workdir,**kwargs)
    monkeypatch.setattr(SequenceTask,'evaluate',failing)
    state = run(configuration(),tmp_path)
    assert count == len(state['observations']) == 32
    assert state['observations'][8]['utility'] is None
    assert len(state['gp']['training_ids']) == 31
