import copy
import json

import numpy as np
import pytest

from research_loop.contracts import Candidate
from research_loop.runner import evaluate_holdout, run
from research_loop.storage import read_json, write_json
from research_loop.surrogate import GaussianProcess
from research_loop.tasks.coloring import ColoringTask, solve_graph, validate_graph
from research_loop.tasks.sequence import SequenceTask


def config(method="agent_bo", budget=8):
    return {"task": {"kind": "sequence", "oracle": "demo"}, "method": method,
            "seed": 31, "budget": budget, "pool_size": 8, "agent": {"backend": "heuristic"}}


def test_exact_gp_matches_one_observation_and_updates_uncertainty():
    gp = GaussianProcess(kernel="rbf", noise=.1)
    observation = {"candidate": Candidate({"x": 0}, [0.]).record(), "status": "ok", "utility": 2.}
    gp.fit([observation])
    mu, sigma = gp.predict([[0.]])
    assert mu[0] == pytest.approx(2 / 1.1, abs=1e-8)
    assert sigma[0] ** 2 == pytest.approx(1 - 1 / 1.1, abs=1e-8)
    assert gp.predict([[10.]])[1][0] > sigma[0]


def test_hamming_is_invariant_under_relabeling():
    gp = GaussianProcess(kernel="hamming")
    x = [[0, 1, 2], [1, 1, 3]]
    assert np.allclose(gp.covariance(x, x), gp.covariance(np.array(x) + 5, np.array(x) + 5))


def test_agent_only_never_fits_gp_and_resumes(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("agent-only selection must not fit or rank a GP")
    monkeypatch.setattr(GaussianProcess, 'fit', forbidden)
    monkeypatch.setattr(GaussianProcess, 'rank', forbidden)
    cfg = {**config('agent_only', 6), 'pool_size': 1}
    run(cfg, tmp_path, stop_after=5)
    state = run(cfg, tmp_path, resume=True)
    assert state['status'] == 'completed'
    assert 'gp' not in state and state['gp_seconds'] == 0
    assert all(r['selected'] == r['candidates'][0]['id'] for r in state['rounds'])
    assert all('prediction_before_evaluation' not in o for o in state['observations'])


def test_resume_reproduces_uninterrupted_search(tmp_path):
    cfg = config()
    full = run(cfg, tmp_path / "full")
    partial = run(cfg, tmp_path / "resumed", stop_after=5)
    assert partial["status"] == "paused"
    resumed = run(cfg, tmp_path / "resumed", resume=True)
    assert [(o["candidate"]["id"], o["utility"]) for o in full["observations"]] == [
        (o["candidate"]["id"], o["utility"]) for o in resumed["observations"]]
    assert full["gp"] == resumed["gp"]
    changed = copy.deepcopy(cfg)
    changed["seed"] = 99
    with pytest.raises(ValueError, match="resume rejected"):
        run(changed, tmp_path / "resumed", resume=True)


def test_unknown_inflight_evaluation_is_charged_not_repeated(tmp_path):
    cfg = config()
    state = run(cfg, tmp_path, stop_after=4)
    candidate = SequenceTask(cfg["task"]).sample(np.random.default_rng(999))
    state["pending"] = {"index": 4, "candidate": candidate.record()}
    write_json(tmp_path / "state.json", state)
    resumed = run(cfg, tmp_path, resume=True)
    assert resumed["observations"][4]["status"] == "interrupted"
    assert candidate.id not in resumed["gp"]["training_ids"]
    assert len(resumed["observations"]) == 8
    assert sum(o["candidate"]["id"] == candidate.id for o in resumed["observations"]) == 1


def test_failed_trial_does_not_enter_gp(tmp_path, monkeypatch):
    original = SequenceTask.evaluate
    calls = 0

    def evaluate(self, candidate, workdir, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 5:
            return float("nan"), {}
        return original(self, candidate, workdir, **kwargs)

    monkeypatch.setattr(SequenceTask, "evaluate", evaluate)
    state = run(config(), tmp_path)
    failed = state["observations"][4]
    assert failed["status"] == "failed" and failed["utility"] is None
    assert failed["candidate"]["id"] not in state["gp"]["training_ids"]
    assert len(state["gp"]["training_ids"]) == 7


def test_sequence_mask_and_canonical_identity():
    task = SequenceTask({"kind": "sequence", "oracle": "demo"})
    edits = [{"position": 24, "base": "T"}, {"position": 25, "base": "G"}]
    assert task.admit({"mutations": edits}).id == task.admit({"mutations": edits[::-1]}).id
    for mutations in [[{"position": 0, "base": "T"}], [edits[0], edits[0]], [{"position": 24, "base": "A"}]]:
        with pytest.raises(ValueError):
            task.admit({"mutations": mutations})


def test_coloring_recounts_conflicts_and_keeps_color_budget():
    graph = validate_graph({"n_vertices": 3, "target_k": 2, "edges": [[0, 1], [1, 2], [0, 2]]})
    task = ColoringTask({"kind": "coloring"})
    p = task.initial(np.random.default_rng(0))[0].payload
    colors, _ = solve_graph(graph, p, 5, 100, 1.)
    assert len(colors) == 3 and set(colors) <= {0, 1}
    assert sum(colors[u] == colors[v] for u, v in graph["edges"]) == 1


def test_holdout_is_separate_and_idempotent(tmp_path):
    cfg = {**config(budget=4), "task": {"kind": "coloring", "max_steps": 5}}
    run(cfg, tmp_path)
    before = (tmp_path / "state.json").read_bytes()
    first = evaluate_holdout(tmp_path)
    assert evaluate_holdout(tmp_path) == first
    assert (tmp_path / "state.json").read_bytes() == before


def test_prediction_is_prequential_and_candidates_are_unique(tmp_path):
    state = run(config(), tmp_path)
    observed = state["observations"]
    assert len({o["candidate"]["id"] for o in observed}) == len(observed)
    for r in state["rounds"]:
        selected = observed[r["trial_index"]]
        assert selected["candidate"]["id"] not in r["gp_before"]["training_ids"]
        assert selected["candidate"]["id"] in r["gp_after"]["training_ids"]
        assert len(r["candidates"]) >= 8
        assert selected["prediction_before_evaluation"] == next(
            p for p in r["predictions"] if p["id"] == selected["candidate"]["id"])
