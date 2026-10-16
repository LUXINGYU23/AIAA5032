import copy
import json
from types import SimpleNamespace

import pytest

from research_loop.harness.protocol import file_sha256
from research_loop.pi_agent import PiResearchAgent
from research_loop.proposal_context import compact_message, research_context
from research_loop.runner import run, validate_config
from research_loop.tasks.sequence import SequenceTask
from tasks.sequence.tools.posterior import execute
from test_batch import configuration


def test_frozen_query_integrity_and_compact_history(tmp_path):
    cfg = {**configuration(), 'budget': 16, 'batch_acquisition': 'marginal_ucb'}
    state = run(cfg, tmp_path)
    task = SequenceTask(cfg['task'])
    context = research_context(task, state, [], 0)
    params = {'snapshot_id': context['snapshot_id'],
              'candidates': [state['observations'][0]['candidate']['payload']]}
    result = execute(context, 'query', params)
    assert result == execute(context, 'query', params)
    assert result['predictions'][0]['already_measured_or_proposed']
    with pytest.raises(ValueError, match='stale'):
        execute(context, 'query', {**params, 'snapshot_id': 'old'})
    with pytest.raises(ValueError, match='1 to 64'):
        execute(context, 'query', {**params, 'candidates': params['candidates'] * 65})
    tampered = copy.deepcopy(context)
    body = json.loads(tampered['payload_json'])
    body['posterior']['state']['alpha'][0] += 1
    tampered['payload_json'] = json.dumps(body)
    with pytest.raises(ValueError, match='integrity'):
        execute(tampered, 'query', params)
    message = compact_message({'task': task.describe(), 'already_proposed': [],
        'history_summary': [{'score': o['utility'], 'payload': o['candidate']['payload']}
                            for o in state['observations']]}, state, context)
    assert len(message['history_summary']) <= 16
    assert all('payload' not in row for row in message['history_summary'])
    assert 'holdout' not in json.dumps(context)


def test_panel_requires_verified_snapshot_and_measured_references(tmp_path):
    panel = tmp_path / 'panel.json'
    rows = [{'mutations': [], 'change_summary': 'test edits', 'rationale': 'hypothesis',
             'comparison_candidate_ids': ['unmeasured']}]
    client = SimpleNamespace(config=SimpleNamespace(artifact_root=tmp_path))
    worker = PiResearchAgent({'research_profile': 'comprehensive'},
                             SimpleNamespace(config={'kind':'sequence'}), {'observations': []}, lambda: None, tmp_path)
    def artifact():
        panel.write_text(json.dumps({'candidates': rows}))
        return SimpleNamespace(path_pointer='/artifact_path', snapshot_path='panel.json',
                               size_bytes=panel.stat().st_size, sha256=file_sha256(panel))
    receipt = artifact()
    with pytest.raises(ValueError, match='measured'):
        worker._submission_rows({'artifact_path': 'draft.json'}, [receipt], client)
    rows[0]['comparison_candidate_ids'] = []
    receipt = artifact()
    accepted = worker._submission_rows({'artifact_path': 'draft.json'}, [receipt], client)
    assert accepted[0]['payload'] == {'mutations': []}
    panel.write_text('{}')
    with pytest.raises(ValueError, match='integrity'):
        worker._submission_rows({'artifact_path': 'draft.json'}, [receipt], client)


def test_research_tools_require_guided_sequence_profile():
    cfg = configuration()
    cfg.pop('bo_proposal')
    cfg['method'] = 'agent_bo'
    cfg['agent'] = {'backend': 'pi',
                    'research_profile': 'comprehensive', 'history_mode': 'compact'}
    validate_config(cfg)
    cfg['agent']['context_mode'] = 'plain'
    with pytest.raises(ValueError):
        validate_config(cfg)
    cfg['agent'].pop('context_mode')
    cfg['task']['kind'] = 'coloring'
    with pytest.raises(ValueError):
        validate_config(cfg)
