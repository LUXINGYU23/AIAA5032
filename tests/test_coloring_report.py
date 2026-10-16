"""Publication audits must preserve failed slots and reject leaked/future GP targets."""
import json
from pathlib import Path

import pytest

from scripts.report_coloring import audit


def campaign(group):
    config = json.loads((Path(__file__).parents[1]/f'configs/coloring/{group}.json').read_text())
    observations = [{'candidate': {'id': str(i)}, 'status': 'failed' if i == 5 else 'ok',
                     'utility': None if i == 5 else i/320,
                     'metrics': {} if i == 5 else {'execution': [{'timed_out': False}]*7},
                     'seconds': 1.} for i in range(320)]
    rounds = []
    for start in [4, *range(16, 320, 16)]:
        end = (start//16+1)*16
        selected = [o['candidate']['id'] for o in observations[start:end]]
        pool = selected + ([f'pool-{start}-{i}' for i in range(48-len(selected))] if group == 'full' else [])
        r = {'trial_index': start, 'history_size': start, 'batch_end': end,
             'selected_ids': selected, 'candidates': [{'id': c} for c in pool], 'predictions': []}
        if group == 'full':
            for name, cut in [('gp_before', start), ('gp_after', end)]:
                r[name] = {'training_ids': [o['candidate']['id'] for o in observations[:cut] if o['status'] == 'ok'],
                           'length_scale': .4, 'noise_variance': .01, 'beta': 2.}
            r['predictions'] = [{'id': c, 'mean': 0., 'std': 1.} for c in pool]
            r['predictions_after'] = [{'id': c, 'mean': .1} for c in pool]
            for o in observations[start:end]:
                o['prediction_before_evaluation'] = {'id': o['candidate']['id'], 'mean': 0., 'std': 1.}
        else:
            r['selection'] = 'agent'
        rounds.append(r)
    return {'status': 'completed', 'pending': {}, 'config': config,
            'observations': observations, 'initial': [o['candidate'] for o in observations[:4]],
            'rounds': rounds, 'source': {'sha256': 'fixture'}, 'task': {}, 'identity': 'fixture',
            'seconds': 320., 'gp_seconds': 0., 'agent_usage': {}}


@pytest.mark.parametrize('group', ['full', 'pure-harness'])
def test_report_counts_failures_without_scores(group):
    result, rows, batches = audit(campaign(group), group)
    assert (result['evaluations'], result['valid'], result['failed']) == (320, 319, 1)
    assert rows[5]['evaluation'] == 6 and rows[5]['score'] is None
    assert rows[5]['best_score'] == rows[4]['best_score']
    assert len(batches) == 20 and batches[0]['selected'] == 12


@pytest.mark.parametrize('target', ['5', '200'])
def test_report_rejects_failed_or_future_gp_targets(target):
    state = campaign('full')
    state['rounds'][0]['gp_after']['training_ids'].append(target)
    with pytest.raises(ValueError, match='GP includes future/failed'):
        audit(state, 'full')


def test_report_rejects_incomplete_or_changed_decisions():
    state = campaign('full')
    state['status'] = 'running'
    with pytest.raises(ValueError, match='not complete'):
        audit(state, 'full')
    state['status'] = 'completed'
    state['rounds'][2]['selected_ids'].reverse()
    with pytest.raises(ValueError, match='sealed decision changed'):
        audit(state, 'full')


def test_report_rejects_prediction_updated_inside_batch():
    state = campaign('full')
    state['observations'][7]['prediction_before_evaluation']['mean'] = .1
    with pytest.raises(ValueError, match='prediction changed within batch'):
        audit(state, 'full')
