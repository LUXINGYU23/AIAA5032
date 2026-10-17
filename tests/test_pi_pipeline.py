"""Three tasks traverse the real Pi runtime using a deterministic local model fixture.

Opt in with RESEARCH_TEST_PI=1. No paid service is contacted. Only model responses
are scripted; tools, validation, workspaces, GP, evaluations and recovery are real.
"""
import json
import base64
import zlib
import os
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from research_loop.runner import run
from research_loop.tasks import make_task

pytestmark = pytest.mark.skipif(
    os.environ.get('RESEARCH_TEST_PI') != '1' or sys.platform not in ('darwin', 'linux') or not shutil.which('node'),
    reason='explicit Pi integration requires macOS/Linux, Node 24 and RESEARCH_TEST_PI=1',
)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


@pytest.mark.parametrize('kind,num_agents,context_mode,batch_size,comprehensive',
    [(kind,n,mode,batch,False) for kind in ['sequence','training','coloring']
     for n,mode,batch in [(1,'task',1),(3,'task',1),(1,'plain',1),(3,'task',16),(1,'plain',16)]]
    + [('sequence',n,'task',16,True) for n in [1,3]])
def test_same_pi_pipeline(kind, num_agents, context_mode, batch_size, comprehensive, tmp_path, monkeypatch):
    plain = context_mode == 'plain'
    if kind == 'training':
        pytest.importorskip('torch')
        task_config = dict(json.loads(Path('fixtures/training.json').read_text())['task'])
        for i, split in enumerate(('train', 'validation', 'holdout')):
            path = tmp_path / f'{split}.txt'
            path.write_text((f'{split} controlled byte training corpus {i}. ' * 30))
            task_config[f'{split}_path'] = str(path)
    elif kind == 'sequence':
        task_config = {'kind': kind, 'oracle': 'demo'}
    else:
        task_config = {'kind':kind,'data_mode':'fixture','execution':'macos' if sys.platform == 'darwin' else 'docker','seconds_per_graph':2}
    task = make_task(task_config)
    rng = np.random.default_rng(900)
    generated = set()
    turns = {}
    requests = []
    fixture_lock = threading.Lock()
    first_turn_barrier = threading.Barrier(num_agents)
    expected_tools = {'read', 'write', 'bash', 'inspect_task', 'validate_candidate',
                      'get_trial_history', 'submit_candidates'}
    if plain:
        expected_tools = {'read', 'write', 'bash'}
    if kind == 'coloring' and not plain:
        expected_tools.add('get_method_source')
    if comprehensive:
        expected_tools |= {'query_surrogate','get_task_context','get_sequence_window','list_mutable_regions','validate_mutations','compile_candidate_panel','get_measured_history','search_literature','get_motif_matrix'}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with fixture_lock:
                requests.append(body)
                messages = []
                for text in strings(body.get('input', [])):
                    try:
                        value, _ = json.JSONDecoder().raw_decode(text)
                    except (ValueError, json.JSONDecodeError):
                        continue
                    if isinstance(value, dict) and value.get('role') == 'research_agent' and 'count' in value:
                        messages.append(value)
                assert messages, 'Pi provider request must contain the shared research prompt'
                message = messages[-1]
                if kind == 'coloring':
                    assert all(set(row['payload']) == {'file_names'} for row in message['history_summary'])
                    if plain:
                        assert len(message['measured_methods']) <= 3
                key = (message['instance'], message.get('observed_cut',len(message['history_summary'])))
                if key not in turns:
                    excluded = generated | {o['candidate_sha256'] for o in message['history_summary']}
                    rows = []
                    while len(rows) < message['count']:
                        c = task.sample(rng)
                        if c.id not in excluded:
                            rows.append({'payload': c.payload, 'rationale': 'Controlled fixture hypothesis'})
                            excluded.add(c.id)
                            generated.add(c.id)
                    turns[key] = {'rows': rows, 'stage': 0}
                turn = turns[key]
                stages = [
                    ('inspect_task', {}),
                    ('validate_candidate', {'payload': turn['rows'][0]['payload']}),
                    ('get_trial_history', {'kind': 'all', 'limit': 20}),
                    ('bash', {'command': "printf 'Measured history reviewed.\n' > research_notes.md"}),
                    ('submit_candidates', {'candidates': turn['rows']}),
                ]
                if plain:
                    stages = [('bash', {'command': "printf 'Measured history reviewed.\\n' > research_notes.md"}),
                              ('text', {'candidates': []}),  # Exercise task admission and repair without a tool.
                              ('text', {'candidates': turn['rows']})]
                if kind == 'coloring':
                    packed = base64.b64encode(zlib.compress(json.dumps(turn['rows']).encode())).decode()
                    script = ("import base64,zlib,json,tarfile,io\nfrom pathlib import Path\n"
                        + f"rows=json.loads(zlib.decompress(base64.b64decode('{packed}')))\n"
                        + "for i,row in enumerate(rows):\n p=Path('candidates')/str(i);p.mkdir(parents=True,exist_ok=True)\n"
                        + " with tarfile.open(p/'methods.tar','w') as archive:\n"
                        + "  for name,source in row['payload']['files'].items():\n"
                        + "   raw=source.encode();info=tarfile.TarInfo(name);info.size=len(raw);archive.addfile(info,io.BytesIO(raw))\n")
                    submission = {'candidates':[{'artifact_path':f'candidates/{i}/methods.tar','rationale':r['rationale']} for i,r in enumerate(turn['rows'])]}
                    staging = [('write',{'path':'make_methods.py','content':script}),
                               ('bash',{'command':"python make_methods.py && printf 'Measured history reviewed.\\n' > research_notes.md"})]
                    stages = (staging+[('text',{'candidates':[]}),('text',submission)] if plain else
                        [('inspect_task',{}),('validate_candidate',{'payload':turn['rows'][0]['payload']}),
                         ('get_trial_history',{'kind':'all','limit':20}),
                         ('get_method_source',{'candidate_id':message['history_summary'][0]['candidate_sha256'],'filename':'solver.py'})]
                        + staging + [('submit_candidates',submission)])
                if comprehensive:
                    designs=[{'placements':[{'start':m['position'],'bases':m['base']} for m in r['payload']['mutations']],
                              'change_summary':'test chosen edits','rationale':r['rationale']} for r in turn['rows']]
                    stages=[('get_task_context',{}),('get_measured_history',{}),
                            ('write',{'path':'designs.json','content':json.dumps({'designs':designs})}),
                            ('compile_candidate_panel',{'designs_path':'designs.json'}),
                            ('query_surrogate',{'snapshot_id':message['surrogate_snapshot_id'],'candidates_path':'candidates.json'}),
                            ('bash',{'command':"printf 'Measured history reviewed.\\n' > research_notes.md"}),
                            ('submit_candidates',{'artifact_path':'candidates.json'})]
                stage = turn['stage']
                assert stage < len(stages), 'unexpected retry: inspect persisted Pi artifacts'
                turn['stage'] += 1
                name, args = stages[stage]
                index = len(requests)
            if stage == 0 and key[1] == 4:
                first_turn_barrier.wait(timeout=30)
            item = {'type': 'function_call', 'id': f'fc_{index}', 'call_id': f'call_{index}',
                    'name': name, 'arguments': json.dumps(args), 'status': 'completed'}
            events = [
                {'type': 'response.created', 'response': {'id': f'resp_{index}', 'status': 'in_progress', 'output': []}},
                {'type': 'response.output_item.added', 'output_index': 0, 'item': {**item, 'arguments': ''}},
                {'type': 'response.function_call_arguments.done', 'output_index': 0, 'arguments': item['arguments']},
                {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
                {'type': 'response.completed', 'response': {'id': f'resp_{index}', 'status': 'completed',
                    'output': [item], 'usage': {'input_tokens': 10, 'output_tokens': 10, 'total_tokens': 20,
                    'input_tokens_details': {'cached_tokens': 0}, 'output_tokens_details': {'reasoning_tokens': 0}}}},
            ]
            if name == 'text':
                value = json.dumps(args)
                part = {'type': 'output_text', 'text': value, 'annotations': []}
                item = {'type': 'message', 'id': f'msg_{index}', 'role': 'assistant',
                        'status': 'completed', 'content': [part]}
                events[1:-1] = [
                    {'type': 'response.output_item.added', 'output_index': 0, 'item': {**item, 'content': []}},
                    {'type': 'response.content_part.added', 'output_index': 0, 'content_index': 0,
                     'item_id': item['id'], 'part': {**part, 'text': ''}},
                    {'type': 'response.output_text.delta', 'output_index': 0, 'content_index': 0,
                     'item_id': item['id'], 'delta': value},
                    {'type': 'response.output_text.done', 'output_index': 0, 'content_index': 0,
                     'item_id': item['id'], 'text': value},
                    {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
                ]
                events[-1]['response']['output'] = [item]
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write((''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n').encode())

    monkeypatch.setenv('DEEPSEEK_API_KEY', 'local-fixture-key')
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    budget = 32 if batch_size > 1 else 6
    pool_size = batch_size if plain else 48 if batch_size > 1 else 8
    config = {'task': task_config, 'budget': budget, 'pool_size': pool_size, 'batch_size': batch_size, 'seed': 7,
              'method': 'agent_only' if plain else 'agent_bo',
              'agent': {'backend': 'pi', 'num_agents': num_agents,
                        'context_mode': context_mode,
                        'isolation': 'macos' if sys.platform == 'darwin' else 'gondolin',
                        'model': 'fixture', 'base_url': f'http://127.0.0.1:{server.server_port}'}}
    if comprehensive:
        config['agent'].update(history_mode='compact')
        config.update(proposal_samples=72,batch_acquisition='empirical_tilt',gp={'fit_mode':'grid_mll'})
        config['agent']['research_profile']='comprehensive'
        config['agent']['thinking']='max'
    output = tmp_path / 'run'
    try:
        # Real sessions must also survive a process/controller restart between rounds.
        paused = run(config, output, stop_after=5,
                     evaluation_workers=16 if kind == 'coloring' and batch_size > 1 else 1)
        assert paused['status'] == 'paused', paused.get('error')
        state = run(config, output, resume=True)
        assert state['status'] == 'completed', state.get('error')
        assert len(state['observations']) == budget
        assert all(o['status'] == 'ok' for o in state['observations'])
        assert len(state['pi']['instances']) == num_agents
        for r in state['rounds']:
            expected_count = len(r['selected_ids']) if plain else pool_size
            assert len(r['candidates']) == len({c['id'] for c in r['candidates']}) == expected_count
            if plain:
                assert 'gp_before' not in r and 'gp_after' not in r and r['predictions'] == []
                assert r['selected_ids'] == [c['id'] for c in r['candidates']]
            else:
                assert len(r['gp_after']['training_ids']) == len(r['gp_before']['training_ids']) + len(r['selected_ids'])
        for request in requests:
            assert {t['name'] for t in request['tools']} == expected_tools
            if comprehensive:
                assert request['reasoning']['effort']=='max'
            if plain:
                transmitted = '\n'.join(strings(request))
                assert 'Follow the supplied role instructions' not in transmitted
                assert 'Read task.json, task skills' not in transmitted
                assert '<available_skills>' not in transmitted
        if plain:
            assert 'gp' not in state and state['gp_seconds'] == 0
            assert not (output / 'pi-seed').exists()
            manifest=json.loads((output/'pi/research_agent_001/manifest.json').read_text())
            assert manifest['contextMode']=='plain' and manifest['profile']['skills']==[]
            assert set(manifest['tools'])==expected_tools and not manifest['historyToolEnabled']
        for instance in state['pi']['instances']:
            workspace = output / 'pi' / instance / 'sessions' / instance / 'workspace'
            assert 'Measured history' in (workspace / 'research_notes.md').read_text()
        before = len(requests)
        run(config, output, resume=True)
        assert len(requests) == before  # Completed campaign never calls the model again.
        if comprehensive:
            config['agent']['thinking']='high'
            with pytest.raises(ValueError,match='configuration or task data changed'):
                run(config,output,resume=True)
            assert len(requests)==before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
