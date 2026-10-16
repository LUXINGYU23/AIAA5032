"""Own admission, batch selection, evaluation budgets and durable recovery."""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from .agents import ProposalError, ResearchAgent
from .contracts import Candidate, Observation, digest
from .storage import read_json, run_lock, write_json
from .surrogate import GaussianProcess, empirical_tilt
from .tasks import make_task
from .provenance import source_identity

METHODS = ("agent_bo", "agent_only", "bo", "official")


def validate_config(config):
    agent = config.get("agent", {})
    allowed = {"backend", "num_agents", "isolation", "node", "model", "base_url", "api_key_env",
               "turn_seconds", "max_requests_per_turn", "max_requests", "max_total_tokens", "max_output_tokens", "context_mode",
               "history_mode", "research_profile", "thinking"}
    if not isinstance(agent, dict) or set(agent) - allowed:
        raise ValueError("agent must contain only research-agent runtime settings")
    if agent.get("backend", "heuristic") not in {"pi", "heuristic"}:
        raise ValueError("agent backend must be pi or the explicit offline heuristic")
    if agent.get("isolation", "gondolin") not in {"gondolin", "macos"}:
        raise ValueError("unsupported researcher isolation")
    thinking = agent.get('thinking', 'off')
    if not isinstance(thinking, str) or thinking not in {'off','minimal','low','medium','high','xhigh','max'}:
        raise ValueError('unsupported researcher thinking level')
    if config.get("method", "agent_bo") not in METHODS:
        raise ValueError("unknown search method")
    if type(config.get("budget", 12)) is not int or config.get("budget", 12) < 4:
        raise ValueError("budget must include the four initial trials")
    minimum_pool = 1 if config.get("method") == "agent_only" else 8
    if type(config.get("pool_size", 8)) is not int or config.get("pool_size", 8) < minimum_pool:
        raise ValueError(f"proposal pool must contain at least {minimum_pool} candidates")
    batch_size = config.get("batch_size", 1)
    if type(batch_size) is not int or batch_size < 1 or batch_size > config.get("pool_size", 8):
        raise ValueError("batch_size must be positive and no larger than pool_size")
    if config.get("bo_proposal", "start") not in {"start", "incumbent"}:
        raise ValueError("unknown BO proposal generator")
    if "bo_proposal" in config and config.get("method") != "bo":
        raise ValueError("bo_proposal applies only to pure BO")
    wide = config.get('bo_wide_probability', 0.)
    if not isinstance(wide, (int,float)) or not math.isfinite(wide) or not 0 <= wide <= 1:
        raise ValueError('bo_wide_probability must be in [0,1]')
    if wide and (config.get('method') != 'bo' or config.get('bo_proposal') != 'incumbent'):
        raise ValueError('wide proposals require incumbent BO')
    if config.get('batch_acquisition', 'qnei') not in {'qnei', 'empirical_tilt', 'marginal_ucb'}:
        raise ValueError('unknown batch acquisition')
    if agent.get('research_profile', 'standard') not in {'standard','comprehensive'}:
        raise ValueError('unknown research profile')
    agents = config.get("agent", {}).get("num_agents", 1)
    if type(agents) is not int or not 1 <= agents <= config.get("pool_size", 8):
        raise ValueError("num_agents must be between 1 and pool_size")
    if config.get('batch_acquisition') == 'empirical_tilt':
        if config.get('method') != 'agent_bo' or batch_size < 2:
            raise ValueError('empirical tilt requires batched agent_bo')
        samples = config.get('proposal_samples',0)
        if type(samples) is not int or samples <= config.get('pool_size',8):
            raise ValueError('proposal_samples must exceed pool_size')
        if agent.get('research_profile') == 'comprehensive' and (samples + agent.get('num_agents',1) - 1) // agent.get('num_agents',1) > 128:
            raise ValueError('comprehensive panels support at most 128 candidates per instance')
        if samples // agent.get('num_agents',1) < batch_size:
            raise ValueError('each independent unique panel must cover a full batch')
        tilt = config.get('tilt',{})
        if set(tilt)-{'alpha','eta','z_clip'} or any(type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in tilt.values()) or tilt.get('z_clip',5) <= 0:
            raise ValueError('invalid fixed acquisition tilt')
    elif 'proposal_samples' in config or 'tilt' in config:
        raise ValueError('proposal_samples and tilt require empirical_tilt')
    if config.get('task',{}).get('kind') == 'coloring' and (config.get('proposal_samples',config.get('pool_size',8)) + agents - 1) // agents > 128:
        raise ValueError('coloring supports at most 128 method archives per instance')
    GaussianProcess(**config.get('gp',{}))  # Validate before creating any state.
    if agent.get('history_mode', 'full') not in {'full', 'compact'}:
        raise ValueError('unknown history mode')
    if agent.get('research_profile') == 'comprehensive' and (config['task']['kind'] != 'sequence' or
            config.get('method') != 'agent_bo' or agent.get('context_mode') == 'plain' or agent.get('backend') != 'pi'):
        raise ValueError('sequence research tools require guided Pi agent_bo')
    if agent.get('context_mode') == 'plain' and agent.get('history_mode', 'full') != 'full':
        raise ValueError('plain comparison preserves the full measured history')
    if type(config.get("mc_samples", 512)) is not int or config.get("mc_samples", 512) < 32:
        raise ValueError("mc_samples must be an integer >= 32")
    if config.get('method') == 'official':
        reference = config.get('reference', {})
        if config['task'].get('kind') != 'sequence' or config['task'].get('oracle') != 'official' or not config['task'].get('evaluator_image'):
            raise ValueError('official optimizers require an isolated official sequence oracle')
        from .reference_contract import validate_reference
        validate_reference(reference)
    if agent.get("context_mode", "task") not in {"task", "plain"}:
        raise ValueError("unknown research-agent context mode")
    if agent.get("context_mode") == "plain" and (config.get("method") != "agent_only"
            or config.get("pool_size") != batch_size or agent.get("num_agents", 1) != 1 or agent.get("backend") != "pi"):
        raise ValueError("plain Pi requires agent_only, one instance and a pool equal to batch_size")


def run(config, output, *, resume=False, stop_after=None, disable_token_limit=False):
    validate_config(config)
    output = Path(output).resolve()
    with run_lock(output):
        if config.get('method') == 'official':
            if disable_token_limit:
                raise ValueError('official optimizers do not use model token limits')
            if stop_after is not None:
                raise ValueError('official optimizers use the hard evaluation budget; partial pause is unsupported')
            return _run_reference(config, output, resume=resume)
        return _run(config, output, resume=resume, stop_after=stop_after,
                    disable_token_limit=disable_token_limit)


def _run_reference(config, output, *, resume):
    """Authoritative ledger for upstream algorithms, including internal forwards."""
    from .oracle_process import OracleProcess
    task = make_task(config['task'])
    source = source_identity()
    identity = digest({'config': config, 'task': task.identity(), 'schema': 1})
    path = output/'state.json'
    if path.exists():
        previous = read_json(path)
        if not resume or previous['identity'] != identity or previous['source']['sha256'] != source['sha256']:
            raise ValueError('official resume configuration/source mismatch or resume flag missing')
        if previous['status'] == 'completed':
            return previous
        raise ValueError('cannot replay a partial native optimizer without uncounted forwards; preserve this run and start a new bounded experiment')
    if resume:
        raise ValueError('cannot resume a nonexistent run')
    initial = task.initial(np.random.default_rng(config.get('seed', 0)))
    state = {'identity': identity, 'config': config, 'task': task.identity(), 'source': source,
             'initial': [c.record() for c in initial], 'observations': [], 'rounds': [], 'agent_traces': [],
             'pending': None, 'status': 'running', 'seconds': 0., 'gp_seconds': 0.,
             'agent_usage': dict(requests=0, total_tokens=0, prompt_tokens=0, completion_tokens=0, seconds=0.),
             'reference_events': [], 'backward_sequences': 0}
    started = time.monotonic()

    def save():
        state['seconds'] = time.monotonic()-started
        write_json(path, state)

    save()
    process = None
    try:
        process = OracleProcess(task, output, mode='reference', extra={'reference': config['reference'],
                                'seed': config.get('seed', 0), 'budget': config['budget']})
        while True:
            message = process.receive()
            event = message['event']
            if event == 'evaluate':
                if state['pending'] is not None:
                    raise ValueError('oracle requested a second reservation before reporting the first')
                if len(state['observations']) >= config['budget']:
                    process.send({'action': 'stop'})
                    continue
                if state['seconds'] >= config.get('wall_seconds', 10800):
                    process.send({'action': 'stop'})
                    state['status'] = 'wall_budget_exhausted'
                    continue
                candidate = task.admit(message['payload'])
                index = len(state['observations'])
                if index < 4 and candidate.id != initial[index].id:
                    raise ValueError('official optimizer did not use the shared initialization')
                state['pending'] = {'index': index, 'candidate': candidate.record(),
                                    'phase': message['phase'], 'requires_grad': message['requires_grad']}
                save()  # Reserve before permitting a real forward, including repeated DNA.
                process.send({'action': 'evaluate'})
            elif event == 'result':
                pending = state['pending']
                if pending is None or message.get('evaluation_index') != pending['index'] or message['candidate_id'] != pending['candidate']['id'] or not math.isfinite(message['utility']):
                    raise ValueError('invalid or unsolicited official oracle result')
                observation = Observation(pending['candidate'], 'ok', float(message['utility']), message['metrics'])
                observation.seconds = message['seconds']
                record = {**observation.record(), 'phase': pending['phase'], 'requires_grad': pending['requires_grad']}
                write_json(output/'trials'/f'{pending["index"]:04d}'/'observation.json', record)
                state['observations'].append(record)
                state['pending'] = None
                save()
                print(json.dumps({'trial': len(state['observations']), 'utility': observation.utility,
                                  'method': config['reference']['name']}), flush=True)
            elif event == 'backward':
                raise ValueError('gradient receipts are forbidden in black-box experiments')
            elif event == 'finished':
                state['reference_events'].append(message)
                if state['status'] == 'running':
                    state['status'] = 'completed' if len(state['observations']) == config['budget'] else 'optimizer_finished_early'
                break
            elif event in {'optimizer_initialized', 'optimizer_step'}:
                state['reference_events'].append(message)
                save()
            else:
                raise ValueError('unknown official optimizer event')
    except Exception as exc:
        state['status'] = 'failed'
        state['error'] = f'{type(exc).__name__}: {exc}'
        if state['pending'] is not None:
            pending = state['pending']
            record = Observation(pending['candidate'], 'interrupted', None, error='reserved forward outcome unknown; budget charged').record()
            write_json(output/'trials'/f'{pending["index"]:04d}'/'observation.json', record)
            state['observations'].append(record)
            state['pending'] = None
        raise
    finally:
        try:
            if process is not None:
                process.close()
        finally:
            save()
            export_run(output, state)
    return state


def _run(config, output, *, resume, stop_after, disable_token_limit):
    task = make_task(config["task"])
    source = source_identity()
    identity = digest({"config": config, "task": task.identity(), "schema": 1})
    path = output / "state.json"
    rng = np.random.default_rng(config.get("seed", 0))
    if path.exists():
        if not resume:
            raise ValueError("run exists; use --resume or a new output directory")
        state = read_json(path)
        if state["identity"] != identity:
            raise ValueError("configuration or task data changed; resume rejected")
        if state["source"]["sha256"] != source["sha256"]:
            raise ValueError("source code or task assets changed; use a new run directory")
        rng.bit_generator.state = state["rng"]
    else:
        if resume:
            raise ValueError("cannot resume a nonexistent run")
        state = {"identity": identity, "config": config, "task": task.identity(), "source": source,
                 "observations": [], "rounds": [], "initial": [c.record() for c in task.initial(rng)],
                 "agent_traces": [], "pending": None, "status": "running", "seconds": 0.,
                 "agent_usage": {"requests": 0, "total_tokens": 0, "prompt_tokens": 0,
                                 "completion_tokens": 0, "seconds": 0.}, "gp_seconds": 0.}
    started = time.monotonic()
    if disable_token_limit and not state.get('token_limit_disabled', False):
        state['token_limit_disabled'] = True
        state.setdefault('budget_changes', []).append({
            'change': 'disable_total_token_limit',
            'configured_limit': config.get('agent', {}).get('max_total_tokens', 1000000),
            'evaluations': len(state['observations']),
            'tokens': state['agent_usage']['total_tokens']})
    state["status"] = "running"
    state.pop("error", None)
    prior_seconds = state["seconds"]

    def save():
        state["rng"] = rng.bit_generator.state
        state["seconds"] = prior_seconds + time.monotonic() - started
        write_json(path, state)

    if state["pending"] is not None:
        pending = state["pending"]
        result_path = output / "trials" / f'{pending["index"]:04d}' / "observation.json"
        if result_path.exists():
            observation = read_json(result_path)
        else:
            observation = Observation(pending["candidate"], "interrupted", None,
                                      error="unknown evaluation outcome; budget charged, no automatic repeat").record()
            write_json(result_path, observation)
        state["observations"].append(observation)
        state["pending"] = None
    save()
    method = config.get("method", "agent_bo")
    batch_size = config.get("batch_size", 1)
    gp = GaussianProcess(kernel=task.kernel, **config.get("gp", {}))
    agent = ResearchAgent(config.get("agent", {}), task, state, save, output)
    limit = config.get("budget", 12)
    if stop_after is not None:
        if stop_after < 1:
            raise ValueError("stop_after must be positive")
        limit = min(limit, stop_after)

    def fitted_gp():
        gp.freeze_scaling(state["observations"][:4])
        gp.fit(state["observations"])
        return gp

    try:
        while len(state["observations"]) < limit:
            if state["seconds"] >= config.get("wall_seconds", 3600):
                state["status"] = "wall_budget_exhausted"
                break
            index = len(state["observations"])
            if index < 4:
                row = state["initial"][index]
                chosen = task.admit(row["payload"], row["rationale"])
                prediction = None
            else:
                if method != "agent_only" and not any(o["status"] == "ok" for o in state["observations"][:4]):
                    state["status"] = "initialization_failed"
                    state["error"] = "no valid initial evaluation; GP cannot be initialized"
                    break
                excluded = {o["candidate"]["id"] for o in state["observations"]}
                # Reuse a sealed decision after a clean pause before evaluator dispatch.
                if state["rounds"] and state["rounds"][-1]["trial_index"] <= index < state["rounds"][-1].get("batch_end", state["rounds"][-1]["trial_index"] + 1):
                    round_record = state["rounds"][-1]
                    selected_id = round_record.get("selected_ids", [round_record["selected"]])[index-round_record["trial_index"]]
                    row = next(c for c in round_record["candidates"] if c["id"] == selected_id)
                    chosen = task.admit(row["payload"], row["rationale"])
                    prediction = next((p for p in round_record["predictions"] if p["id"] == chosen.id), None)
                else:
                    count = min(batch_size - index % batch_size, config.get("budget", 12) - index)
                    parent = None
                    if method == "bo":
                        if config.get("bo_proposal") == "incumbent":
                            parent = max((o for o in state["observations"] if o["status"] == "ok"), key=lambda o: o["utility"])["candidate"]
                        pool = agent._sample(config.get("pool_size", 8), rng, excluded,
                                             None if parent is None else parent["payload"], incumbent_only=parent is not None,
                                             wide_probability=config.get('bo_wide_probability', 0.))
                    else:
                        pool = agent.propose(count if method == "agent_only" and batch_size > 1 else config.get("proposal_samples", config.get("pool_size", 8)), rng, excluded)
                    gp_started = time.monotonic()
                    if method == "agent_only":
                        rankings = []
                    else:
                        fitted_gp()
                        rankings = gp.rank(pool)
                    acquisition = None
                    occurrences = None
                    if batch_size > 1 and method != "agent_only":
                        if config.get('batch_acquisition') == 'empirical_tilt':
                            occurrences = [c.record() for c in pool]
                            pool, selected_ids, acquisition = empirical_tilt(gp, pool, count,
                                pool_size=config['pool_size'], seed=config.get('seed',0), history_size=index,
                                **config.get('tilt',{}))
                            count = len(selected_ids)
                            rankings = gp.rank(pool)
                        elif config.get('batch_acquisition') == 'marginal_ucb':
                            selected_ids = [r['id'] for r in rankings[:count]]
                            acquisition = {'kind':'marginal_gp_ucb'}
                        else:
                            selected_ids, acquisition = gp.select_batch(pool, count, seed=config.get("seed", 0) + index,
                                                                        mc_samples=config.get("mc_samples", 512))
                        chosen = next(c for c in pool if c.id == selected_ids[0])
                    elif method == "agent_only":
                        chosen = pool[0]
                    else:
                        chosen = next(c for c in pool if c.id == rankings[0]["id"])
                    if acquisition is None:
                        selected_ids = [c.id for c in pool[:count]] if method == "agent_only" else [chosen.id]
                    prediction = next((p for p in rankings if p["id"] == chosen.id), None)
                    if method != "agent_only":
                        state["gp_seconds"] += time.monotonic() - gp_started
                    state["rounds"].append({"trial_index": index, "history_size": index,
                        "candidates": [c.record() for c in pool], "predictions": rankings,
                        "selected": chosen.id, **({"gp_before": gp.state()} if method != "agent_only" else {"selection": "agent"})})
                    if occurrences is not None:
                        state['rounds'][-1]['proposal_occurrences'] = occurrences
                    if batch_size > 1:
                        state["rounds"][-1].update({"selected_ids": selected_ids, "batch_end": index + count,
                                                  "acquisition": acquisition, "parent_id": None if parent is None else parent["id"]})
                    save()
            workdir = output / "trials" / f"{index:04d}"
            workdir.mkdir(parents=True, exist_ok=True)
            state["pending"] = {"index": index, "candidate": chosen.record()}
            save()  # Reserve one evaluation before dispatch, including failure/timeout.
            evaluation_started = time.monotonic()
            try:
                utility, metrics = task.evaluate(chosen, workdir)
                if not math.isfinite(utility):
                    raise ValueError("evaluation returned nonfinite utility")
                observation = Observation(chosen.record(), "ok", float(utility), metrics)
            except Exception as exc:
                observation = Observation(chosen.record(), "failed", None,
                                          error=f"{type(exc).__name__}: {exc}")
            observation.seconds = time.monotonic() - evaluation_started
            record = observation.record()
            if index >= 4 and state['rounds'][-1].get('proposal_occurrences'):
                record['research_annotations'] = [(json.loads(c['rationale']) if config.get('agent',{}).get('research_profile') == 'comprehensive' else {'rationale':c['rationale']}) for c in state['rounds'][-1]['proposal_occurrences'] if c['id'] == chosen.id]
            if prediction is not None and observation.status == "ok":
                record["prediction_before_evaluation"] = prediction
                record["prediction_error"] = observation.utility - prediction["mean"]
            write_json(workdir / "observation.json", record)
            state["observations"].append(record)
            state["pending"] = None
            batch_finished = index < 4 or index + 1 == state["rounds"][-1].get("batch_end", index + 1)
            if method != "agent_only" and batch_finished and len(state["observations"]) >= 4 and any(o["status"] == "ok" for o in state["observations"][:4]):
                gp_started = time.monotonic()
                fitted_gp()
                state["gp_seconds"] += time.monotonic() - gp_started
                state["gp"] = gp.state()
                if index >= 4:
                    state["rounds"][-1]["gp_after"] = gp.state()
                    probe = [Candidate(c["payload"], c["features"], c["rationale"])
                             for c in state["rounds"][-1]["candidates"]]
                    state["rounds"][-1]["predictions_after"] = gp.rank(probe)
            save()
            print(json.dumps({"trial": index + 1, "status": observation.status,
                              "utility": observation.utility, "method": method}), flush=True)
        if len(state["observations"]) >= config.get("budget", 12):
            state["status"] = "completed"
        elif len(state["observations"]) >= limit:
            state["status"] = "paused"
    except ProposalError as exc:
        state["status"] = "proposal_stopped"
        state["error"] = str(exc)
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            agent.close()
        finally:
            if hasattr(task, "close"):
                task.close()
            save()
            export_run(output, state)
    return state


def export_run(output, state):
    valid = [o for o in state["observations"] if o["status"] == "ok"]
    best = max(valid, key=lambda o: o["utility"]) if valid else None
    errors = [o["prediction_error"] for o in valid if "prediction_error" in o]
    summary = {"status": state["status"], "method": state["config"].get("method", "agent_bo"),
               "backend": state["config"].get("agent", {}).get("backend", "heuristic"),
               "evaluations": len(state["observations"]), "valid": len(valid),
               "failed": len(state["observations"]) - len(valid), "best": best,
               "prediction_rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
               "agent_usage": state["agent_usage"], "gp_seconds": state["gp_seconds"],
               "wall_seconds": state["seconds"], "error": state.get("error")}
    summary['token_limit_disabled'] = state.get('token_limit_disabled', False)
    write_json(output / "summary.json", summary)
    with (output / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "status", "utility", "best_so_far", "evaluation_seconds", "prediction_error"])
        best_value = None
        for i, o in enumerate(state["observations"], 1):
            if o["status"] == "ok":
                best_value = max(best_value, o["utility"]) if best_value is not None else o["utility"]
            writer.writerow([i, o["status"], o["utility"], best_value, o["seconds"], o.get("prediction_error")])


def evaluate_holdout(output):
    output = Path(output).resolve()
    with run_lock(output):
        target = output / "holdout.json"
        if target.exists():
            return read_json(target)
        state = read_json(output / "state.json")
        if state["status"] != "completed":
            raise ValueError("finish the search before evaluating holdout")
        task = make_task(state["config"]["task"])
        if task.identity() != state["task"]:
            raise ValueError("task data or evaluator identity changed before final readout")
        best = read_json(output / "summary.json")["best"]
        if best is None:
            raise ValueError("no valid candidate to score")
        candidate = task.admit(best["candidate"]["payload"], best["candidate"]["rationale"])
        index = next(i for i, o in enumerate(state["observations"]) if o["candidate"]["id"] == candidate.id)
        utility, metrics = task.evaluate(candidate, output / "trials" / f"{index:04d}", holdout=True)
        record = {"candidate": candidate.record(), "utility": utility, "metrics": metrics,
                  "note": "Separate final readout; not fed back into research history"}
        write_json(target, record)
        return record
