import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from threading import Barrier, Lock

import numpy as np
import pytest

from research_loop.pi_agent import PiResearchAgent
from research_loop.harness.client import HarnessError
from research_loop.runner import run, validate_config
from research_loop.storage import read_json, write_json
from research_loop.tasks.sequence import SequenceTask
from research_loop.tasks.training_reference import render_trainer


@dataclass
class Result:
    submission: dict
    usage: dict
    submission_status: str = "accepted"
    submitted_artifacts: tuple = ()


@pytest.mark.parametrize('disabled,requests,error', [
    (False, 0, 'token stopping threshold'),
    (True, 0, 'client reached'),
    (True, 2, 'request budget exhausted'),
])
def test_token_override_bypasses_only_total_token_threshold(tmp_path, monkeypatch, disabled, requests, error):
    state = {'config': {}, 'observations': [], 'token_limit_disabled': disabled,
             'agent_usage': {'requests': requests, 'total_tokens': 10}}
    worker = PiResearchAgent({'max_total_tokens': 10, 'max_requests': 2}, None, state, lambda: None, tmp_path)
    def client(_):
        raise RuntimeError('client reached')
    monkeypatch.setattr(worker, '_client', client)
    with pytest.raises((HarnessError, RuntimeError), match=error):
        worker.propose(1, set())


def test_one_role_with_variable_isolated_instances(tmp_path, monkeypatch):
    task = SequenceTask({"kind": "sequence", "oracle":"demo"})
    state = {"identity": "test", "config": {"seed": 7}, "observations": [{}] * 4,
             "agent_usage": {"requests": 0, "total_tokens": 0, "seconds": 0.}}
    state["observations"] = [{"candidate": c.record(), "utility": -1., "status": "ok",
                              "seconds": 0., "metrics": {}} for c in task.initial(np.random.default_rng(0))]
    worker = PiResearchAgent({"num_agents": 3}, task, state, lambda: None, tmp_path)
    calls = []
    rng = np.random.default_rng(190)
    generated = {o["candidate"]["id"] for o in state["observations"]}
    barrier, generation_lock = Barrier(3), Lock()

    def client(instance):
        root = tmp_path / "pi" / instance
        write_json(root / "sessions" / instance / "session-binding.json", {})

        def run_turn(turn, submission_validator):
            message = json.loads(turn.message)
            calls.append(message)
            barrier.wait(timeout=5)
            rows = []
            with generation_lock:
                while len(rows) < message['count']:
                    candidate = task.sample(rng)
                    if candidate.id not in generated:
                        rows.append({'payload':candidate.payload,'rationale':'test hypothesis'})
                        generated.add(candidate.id)
            submission = {"candidates": rows}
            validation = submission_validator(SimpleNamespace(submission=submission, artifacts=()))
            assert not validation.errors
            return Result(submission, {"providerCalls": 1})
        return SimpleNamespace(config=SimpleNamespace(artifact_root=root), execution_state="ready", run_turn=run_turn)

    monkeypatch.setattr(worker, "_client", client)
    excluded = {o["candidate"]["id"] for o in state["observations"]}
    pool = worker.propose(8, excluded)
    assert len(pool) == len({c.id for c in pool}) == 8
    assert sorted(m["count"] for m in calls) == [2, 3, 3]
    assert {m["role"] for m in calls} == {"research_agent"}
    assert len({m["instance"] for m in calls}) == 3
    assert [len(m["already_proposed"]) for m in calls] == [0, 0, 0]
    assert {len(m['history_summary']) for m in calls} == {4}
    assert [c.id for c in worker.propose(8, excluded)] == [c.id for c in pool]
    assert len(calls) == 3  # Completed instance batches are recovered without model replay.


def test_concurrent_proposals_repair_collisions_before_admission(tmp_path,monkeypatch):
    task=SequenceTask({'kind':'sequence','oracle':'demo'})
    initial=task.initial(np.random.default_rng(0))
    history=[{'candidate':c.record(),'utility':-1.,'status':'ok','seconds':0.,'metrics':{}} for c in initial]
    state={'identity':'test','config':{},'observations':history,
           'agent_usage':{'requests':0,'total_tokens':0,'seconds':0.}}
    worker=PiResearchAgent({'num_agents':3},task,state,lambda:write_json(tmp_path/'checkpoint.json',state),tmp_path)
    rng=np.random.default_rng(19);excluded={c.id for c in initial};unique=[]
    while len(unique)<12:
        c=task.sample(rng)
        if c.id not in excluded:
            unique.append(c);excluded.add(c.id)
    barrier=Barrier(3);repairs=[]
    def client(name):
        root=tmp_path/'pi'/name
        write_json(root/'sessions'/name/'session-binding.json',{})
        def turn(request,submission_validator):
            number=int(name[-3:])-1;needed=json.loads(request.message)['count']
            rows=[{'payload':c.payload,'rationale':'test'} for c in [unique[0],*unique[1+number*3:3+number*3]][:needed]]
            barrier.wait(timeout=5)
            submission={'candidates':rows}
            answer=submission_validator(SimpleNamespace(submission=submission,artifacts=()))
            if answer.errors:
                repairs.append(name);rows[0]={'payload':unique[9+number].payload,'rationale':'repaired duplicate'}
                assert not submission_validator(SimpleNamespace(submission=submission,artifacts=())).errors
            return Result(submission,{'providerCalls':1})
        return SimpleNamespace(config=SimpleNamespace(artifact_root=root),execution_state='ready',run_turn=turn)
    monkeypatch.setattr(worker,'_client',client)
    pool=worker.propose(8,{c.id for c in initial})
    assert len(pool)==len({c.id for c in pool})==8
    assert len(repairs)==2
    assert read_json(tmp_path/'checkpoint.json')['agent_usage']['requests']==3


@pytest.mark.parametrize("number", [0, 9, 1.5, True])
def test_invalid_agent_count_rejected(number):
    with pytest.raises(ValueError, match="num_agents"):
        validate_config({"agent": {"num_agents": number}, "pool_size": 8})


def test_research_configuration_rejects_alternate_roles():
    with pytest.raises(ValueError, match="research-agent"):
        validate_config({"agent": {"roles": ["other_role"]}})


def test_sequence_catalog_matches_supported_adapter_cases():
    from research_loop.preparation.cases import load_case_catalog
    assert {c.case_id for c in load_case_catalog()} == {"malinois_k562", "enformer_muscle_not_liver"}


def test_python_turn_matches_node_wire_golden():
    from research_loop.harness.protocol import HarnessTurn
    turn = HarnessTurn(profile_id="researcher", delivery_id="delivery-1", turn_attempt_id="attempt-1",
        round_index=2, history_from_seq=1, history_to_seq=3, history_digest="a" * 64,
        message="检查 source ✓", basis_continuation_sha256="b" * 64)
    assert turn.to_dict() == json.loads(Path("harnesses/pi/fixtures/turn-golden.json").read_text())


def test_reference_trainer_only_changes_four_constants():
    source = Path("tasks/training/reference/real_train.py").read_text()
    values = {"learning_rate": .02, "weight_decay": .1, "warmup_fraction": .2, "final_lr_ratio": .3}
    rendered = render_trainer(source, values)
    assert len([1 for a, b in zip(source.splitlines(), rendered.splitlines()) if a != b]) == 4
    assert "TIME_BUDGET = 300" in rendered and "DEPTH = 8" in rendered
    compile(rendered, "real_train.py", "exec")


def test_resume_rejects_code_changes(tmp_path, monkeypatch):
    import research_loop.runner as runner
    cfg = {"task": {"kind": "sequence", "oracle": "demo"}, "budget": 5}
    run(cfg, tmp_path, stop_after=4)
    monkeypatch.setattr(runner, "source_identity", lambda: {"sha256": "changed"})
    with pytest.raises(ValueError, match="source code"):
        run(cfg, tmp_path, resume=True)


def test_training_context_uses_actual_budget_without_exposing_split_paths(tmp_path):
    from research_loop.tasks.training import TrainingTask
    config = {"kind": "training", "dataset_label": "real corpus", "max_steps": 1000,
              "width": 128, "eval_bytes": 65536}
    for split in ("train", "validation", "holdout"):
        path = tmp_path / f"private-{split}.txt"
        path.write_text((split + " example text ") * 20)
        config[f"{split}_path"] = str(path)
    task = TrainingTask(config)
    context = task.describe()
    assert context["fixed_protocol"]["max_steps"] == 1000
    assert context["fixed_protocol"]["width"] == 128
    assert context["fixed_protocol"]["eval_bytes"] == 65536
    assert context["dataset"] == "real corpus"
    assert str(tmp_path) not in json.dumps(context)
    assert context["candidate"] == task.bounds


def test_reference_requires_single_gpu_and_reports_cuda_protocol():
    from research_loop.tasks.training_reference import ReferenceTrainingTask
    for invalid in ("all", "0,1", "", "GPU-invalid"):
        with pytest.raises(ValueError, match="gpu_device"):
            ReferenceTrainingTask({"gpu_device": invalid})
    task = ReferenceTrainingTask.__new__(ReferenceTrainingTask)
    task.config = {"dataset_label": "WikiText-103"}
    protocol = task.describe()["fixed_protocol"]
    assert protocol["layers"] == 8 and protocol["train_seconds"] == 300
    assert protocol["eval_tokens"] == 20971520 and protocol["device"] == "cuda"
    assert "max_steps" not in protocol


def test_cuda_evaluation_is_single_gpu_offline_with_writable_jit_cache(tmp_path, monkeypatch):
    import research_loop.tasks.training_reference as reference
    task = reference.ReferenceTrainingTask.__new__(reference.ReferenceTrainingTask)
    task.config = {}
    task.reference = Path('tasks/training/reference').resolve()
    task.cache = task.holdout_cache = tmp_path / 'data'
    task.gpu_device = 'GPU-bbfc103b-7211-599e-b77c-744cf7ce0a05'
    task.image_id = 'sha256:verified-test-image'
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps(
            {'checkpointSha256': 'test', 'val_bpb': 2.5})+'\n')
    monkeypatch.setattr(reference.subprocess, 'run', execute)
    utility, _ = task.evaluate(task.initial(np.random.default_rng(0))[0], tmp_path / 'trial')
    assert utility == -2.5 and len(calls) == 2
    for command in calls:
        assert command[command.index('--gpus')+1] == 'device='+task.gpu_device
        assert command[command.index('--network')+1] == 'none'
        assert '--read-only' in command and '/tmp:rw,exec,size=8g' in command
        assert 'TRITON_CACHE_DIR=/tmp/triton' in command
        assert 'TORCHINDUCTOR_CACHE_DIR=/tmp/inductor' in command


@pytest.mark.parametrize('case,device', [('malinois_k562','cpu'), ('enformer_muscle_not_liver','cuda'), ('enformer_muscle_not_liver','cpu')])
def test_official_sequence_container_preserves_resource_isolation(tmp_path, monkeypatch, case, device):
    import research_loop.tasks.sequence as sequence
    task = sequence.SequenceTask.__new__(sequence.SequenceTask)
    task.config = {'oracle': 'official', 'device': device, 'prepared_dir': str(tmp_path/'prepared'),
                   'source_dir': str(tmp_path/'official'), 'evaluator_image': 'test-image',
                   'gpu_device': 'GPU-bbfc103b-7211-599e-b77c-744cf7ce0a05'}
    task.case, task.image_id, task.artifact = case, 'sha256:test', tmp_path/'weights'
    workdir = tmp_path/'trial'
    calls = []
    def execute(command, **kwargs):
        calls.append(command)
        (workdir/'metrics.json').write_text(json.dumps({'utility': 1., 'metrics': {'oracle': 'official'}}))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(sequence.subprocess, 'run', execute)
    assert task._evaluate_container(SimpleNamespace(payload={'mutations': []}), workdir)[0] == 1.
    command = calls[0]
    assert '--read-only' in command and command[command.index('--network')+1] == 'none'
    assert '--user' in command and '--entrypoint' in command
    assert ('--gpus' in command) == (case.startswith('enformer') and device=='cuda')
    if '--gpus' in command:
        assert command[command.index('--gpus')+1] == 'device='+task.config['gpu_device']
        assert 'CUDA_VISIBLE_DEVICES=0' in command
    assert 'evaluator_image' not in json.loads((workdir/'request.json').read_text())['config']
