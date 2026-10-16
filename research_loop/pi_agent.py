"""Course orchestration adapter around the migrated persistent Pi worker."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import RLock
from dataclasses import asdict, replace
from pathlib import Path

from .contracts import canonical, digest
from .harness.artifacts import ArtifactWriter
from .harness.client import HarnessClient, HarnessError
from .harness.pi import PiHarnessConfig
from .harness.pi_guest import load_pi_guest_runtime
from .harness.protocol import (HarnessLimits, HarnessProfile, HarnessSubmissionContract,
    HarnessSubmissionValidation, HarnessSubmissionError, HarnessToolExtension,
    HarnessTurn, HarnessArtifactRule, directory_sha256, file_sha256)
from .proposal_context import compact_message, research_context
from .storage import read_json, write_json
from .tasks.base import Task


class PiResearchAgent:
    def __init__(self, config, task: Task, state, save, output):
        self.config, self.task, self.state, self.save = config, task, state, save
        self.output = Path(output)
        self.root = Path(__file__).resolve().parents[1]
        self.clients = {}
        self.lock = RLock()
        self.writer = ArtifactWriter(self.output / "pi-artifacts")
        self.state.setdefault("pi", {"instances": {}, "turns": []})

    def _client(self, instance_id):
        if instance_id in self.clients:
            return self.clients[instance_id]
        config = self.config
        plain = config.get("context_mode", "task") == "plain"
        kind = self.task.config["kind"]
        package = self.root / "tasks" / kind
        seed = self.output / "pi-seed"
        if not plain and not seed.exists():
            shutil.copytree(package / "workspace", seed)
            write_json(seed / "task.json", self.task.describe())
            if kind == 'coloring':
                write_json(seed / 'data/visible.json', self.task.public)
            shutil.copyfile(Path(sys.modules[type(self.task).__module__].__file__), seed / "task_implementation.py")
        profiles = [] if plain else [self.root / "tasks/common/skills/research-method", *sorted((package / "skills").iterdir())]
        if kind == 'sequence' and not plain:
            profiles = [self.root/'tasks/common/skills/research-method',package/'skills/design-sequence']
        if config.get('research_profile') == 'comprehensive':
            profiles = [package/'skills'/name for name in ('biopython','experimental-design','scientific-critical-thinking','statsmodels')]
        instructions = self.root / "tasks/common/plain.txt" if plain else package / ("comprehensive/AGENTS.md" if config.get("research_profile") == "comprehensive" else "AGENTS.md")
        profile = HarnessProfile(instance_id, instructions, tuple(profiles),
                                 file_sha256(instructions), tuple(directory_sha256(p) for p in profiles))
        extension = package / "tools/task.mjs"
        research_tools = config.get('research_profile') == 'comprehensive'
        schema = {"type": "object", "additionalProperties": False, "properties": {"candidates": {
            "type": "array", "items": {"type": "object", "additionalProperties": False,
            "properties": {"payload": {"type": "object", "additionalProperties": True}, "rationale": {"type": "string"}},
            "required": ["payload", "rationale"]}}}, "required": ["candidates"]}
        if kind == 'coloring':
            schema = {'type':'object','additionalProperties':False,'required':['candidates'],
                      'properties':{'candidates':{'type':'array','maxItems':128,'items':{
                          'type':'object','additionalProperties':False,'required':['artifact_path','rationale'],
                          'properties':{'artifact_path':{'type':'string'},'rationale':{'type':'string','maxLength':1000}}}}}}
        if research_tools:
            schema = {'type':'object', 'additionalProperties':False,
                      'properties':{'artifact_path':{'type':'string', 'minLength':1}}, 'required':['artifact_path']}
        artifact_rules = (HarnessArtifactRule('/artifact_path', ('.json',), 2_000_000),) if research_tools else ()
        if kind == 'coloring':
            artifact_rules = tuple(HarnessArtifactRule(f'/candidates/{i}/artifact_path', ('.tar',), 2_000_000) for i in range(128))
        contract = HarnessSubmissionContract("course_candidates", "submit_candidates", schema,
            artifact_rules=artifact_rules,
            max_validation_attempts=4)
        extensions = () if plain else (HarnessToolExtension(extension, file_sha256(extension),
                                                           ("inspect_task", "validate_candidate", *(("get_method_source",) if kind == "coloring" else ()))),)
        if research_tools:
            research_extension = package / 'tools/comprehensive.mjs'
            extensions += (HarnessToolExtension(research_extension, file_sha256(research_extension),
                                               ('query_surrogate','get_task_context','get_sequence_window','list_mutable_regions','validate_mutations','compile_candidate_panel','get_measured_history','search_literature','get_motif_matrix')),)
        worker = PiHarnessConfig(
            artifact_root=self.output / "pi" / instance_id, profile=profile,
            campaign_id=self.state["identity"], scope_id="default", worker_id=instance_id,
            owner_epoch=1, runtime_epoch=1, task_id=kind, case_id=kind,
            seed=self.state["config"].get("seed", 0), submission_contract=contract,
            limits=HarnessLimits(wall_time_seconds=config.get("turn_seconds", 180),
                tool_call_budgets={"read": 32 if kind == "coloring" or research_tools else 12, "write": 32 if kind == "coloring" or research_tools else 8, "bash": 32 if kind == "coloring" or research_tools else 4, **({} if plain else {
                    "get_trial_history": 6, "inspect_task": 2, "validate_candidate": 8}),
                    **({"get_method_source":32} if kind == "coloring" and not plain else {}),
                    **({'query_surrogate':8, 'get_task_context':3, 'get_sequence_window':12, 'list_mutable_regions':3, 'validate_mutations':12, 'compile_candidate_panel':8, 'get_measured_history':8, 'search_literature':4, 'get_motif_matrix':6} if research_tools else {})}),
            workspace_seed_dir=None if plain else seed, workspace_seed_sha256=None if plain else directory_sha256(seed),
            test_suite_dir=None if plain else package / "tests",
            test_suite_sha256=None if plain else directory_sha256(package / "tests"),
            base_url=config.get("base_url", "https://api.deepseek.com"),
            model=config.get("model", "deepseek-flash"), thinking=config.get("thinking", "off"),
            guest_runtime=load_pi_guest_runtime(kind, package / "resources/harness/image"),
            tool_extensions=extensions,
            history_tool_enabled=not plain,
            context_mode="plain" if plain else "task",
            provider_request_body={"max_output_tokens": config.get("max_output_tokens", 4096)},
        )
        node = config.get("node") or os.environ.get("RESEARCH_NODE") or shutil.which("node")
        if not node:
            raise HarnessError("Node.js 24+ is required; set RESEARCH_NODE to its executable")
        script = self.root / "harnesses/pi/dist/main.js"
        if not script.exists():
            raise HarnessError("Pi worker is not built; run the setup script first")
        cache = (self.root / ".cache/harness").resolve()
        env = {"RESEARCH_ISOLATION": config.get("isolation", "gondolin"),
               "RESEARCH_HARNESS_CACHE_ROOT": str(cache), "GONDOLIN_IMAGE_STORE": str(cache / "images"),
               "GONDOLIN_SESSIONS_DIR": str(cache / "sessions"),
               "RESEARCH_GUEST_PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
               "RESEARCH_PYTHON_RUNTIME": str(Path(sys.base_prefix).resolve()),
               "RESEARCH_PYTHON_ENVIRONMENT": str(Path(sys.prefix).resolve()),
               "RESEARCH_PROVIDER_MAX_REQUESTS": str(config.get("max_requests_per_turn", 20))}
        client = HarnessClient([node, str(script)], api_key=os.environ.get(config.get("api_key_env", "DEEPSEEK_API_KEY"), ""),
                               config=worker, environment=env)
        client.start()
        self.clients[instance_id] = client
        return client

    def propose(self, count, excluded):
        if self.state["agent_usage"]["requests"] >= self.config.get("max_requests", 100):
            raise HarnessError("campaign model request budget exhausted")
        if (not self.state.get('token_limit_disabled', False)
                and self.state["agent_usage"]["total_tokens"] >= self.config.get("max_total_tokens", 1000000)):
            raise HarnessError("campaign model token stopping threshold reached")
        independent = self.state['config'].get('batch_acquisition') == 'empirical_tilt'
        agents = self.config.get('num_agents',1)
        if type(agents) is not int or not 1 <= agents <= count:
            raise HarnessError('num_agents must be between 1 and pool_size')
        round_id = str(len(self.state['observations']))
        panels,claims = {},{}
        for instance in range(agents):
            name = f'research_agent_{instance+1:03d}'
            state = self.state['pi']['instances'].setdefault(name,{'history_cursor':0,'completed':{}})
            state.setdefault('attempts',{})
            if round_id in state['completed']:
                panels[instance] = [self.task.admit(r['payload'],r['rationale']) for r in state['completed'][round_id]]
                claims[instance] = {c.id for c in panels[instance]}
        # Create the common immutable workspace seed before starting isolated workers.
        for instance in range(agents):
            if instance not in panels:
                self._client(f'research_agent_{instance+1:03d}')
        # Reconcile stopped writers before admitting fresh concurrent proposals.
        for instance in range(agents):
            if instance not in panels:
                recovered = self._propose_instance(count,excluded,instance,claims,independent,recover_only=True)
                if recovered is not None:
                    panels[instance] = recovered
        started = time.monotonic()
        errors = []
        try:
            with ThreadPoolExecutor(max_workers=agents) as executor:
                active = {executor.submit(self._propose_instance,count,excluded,i,claims,independent):i
                          for i in range(agents) if i not in panels}
                for future in as_completed(active):
                    try:
                        panels[active[future]] = future.result()
                    except Exception as exc:
                        errors.append(exc)
            if errors:
                raise errors[0]
            candidates = [candidate for i in range(agents) for candidate in panels[i]]
            if not independent and len({c.id for c in candidates}) != len(candidates):
                raise HarnessError('parallel proposal panels overlap')
            return candidates
        finally:
            with self.lock:
                self.state['agent_usage']['wall_seconds'] = self.state['agent_usage'].get('wall_seconds',0.)+time.monotonic()-started
                self._update_token_usage()
                self.save()

    def _propose_instance(self,count,excluded,instance,claims,independent,*,recover_only=False):
        instance_id = f"research_agent_{instance + 1:03d}"
        client = self._client(instance_id)
        agents = self.config.get("num_agents",1)
        needed = count // agents + (1 if instance < count % agents else 0)
        history = self.state["observations"]
        history_view = {"schema": "research_loop.trial-history-view.v1", "runId": self.state["identity"],
            "scopeId": "default", "contextId": self.task.config["kind"], "observedCut": len(history),
            "rows": [{"trialKey": f"trial-{i:04d}", "kind": "valid" if o["status"] == "ok" else "nonvalid",
                      "summary": {"score": o["utility"], "result_status": o["status"],
                                  "candidate_sha256": o["candidate"]["id"], "round_index": i,
                                  "payload": o["candidate"]["payload"]},
                      "detail": {"candidate": o["candidate"], "utility": o["utility"],
                                 "status": o["status"], "seconds": o["seconds"],
                                 "metrics": {k: v for k, v in o["metrics"].items() if k not in ("graphs", "per_instance")}}}
                     for i, o in enumerate(history)]}
        context = research_context(self.task, self.state, [], instance) if self.config.get('research_profile') == 'comprehensive' else None
        if self.task.config['kind'] == 'coloring':
            methods = []
            for row, observation in zip(history_view['rows'], history):
                candidate = observation['candidate']
                reference = self.writer.write_json(candidate['payload']['files'])
                row['summary']['payload'] = {'file_names': list(candidate['payload']['files'])}
                row['detail']['candidate'] = {k:v for k,v in candidate.items() if k not in ('payload','features')}
                methods.append({'candidate_id': candidate['id'], 'source': asdict(reference)})
            context = {'observed_cut':len(history), 'methods': methods}
        if context is not None:
            history_view['research_context'] = context
        view = None if self.config.get("context_mode") == "plain" else self.writer.write_json(history_view)
        instance_state = self.state["pi"]["instances"].setdefault(instance_id, {"history_cursor": 0, "completed": {}})
        round_id = str(len(history))
        attempt = instance_state.setdefault("attempts", {}).get(round_id, 0)
        turn_path = self.output / "pi" / instance_id / f"round-{round_id}-attempt-{attempt}.json"
        if turn_path.exists():
            saved = read_json(turn_path)
            saved["history_view"] = view
            turn = HarnessTurn(**saved)
        else:
            plain_instructions = ('Choose the next new candidates to evaluate. Return only a JSON object of the form '
                '{"candidates":[{"payload":{...},"rationale":"..."}]}, '
                f'with exactly {needed} candidates and no Markdown.')
            if self.task.config['kind'] == 'coloring':
                plain_instructions = ('Write each complete method into a directory and package its Python files as an uncompressed tar. '
                    'Return only {"candidates":[{"artifact_path":"candidates/0/methods.tar","rationale":"..."}]} '
                    f'with exactly {needed} candidates. Paths are relative to your workspace. No Markdown.')
            binding = read_json(client.config.artifact_root / "sessions" / instance_id / "session-binding.json")
            turn = HarnessTurn(profile_id=instance_id, delivery_id=f"round-{round_id}-attempt-{attempt}",
                turn_attempt_id=f"round-{round_id}-{instance_id}-attempt-{attempt}", round_index=len(history)-4,
                history_from_seq=instance_state["history_cursor"], history_to_seq=len(history),
                history_digest=digest(history), history_view=view,
                basis_continuation_sha256=digest(binding),
                message=canonical({"role": "research_agent", "instance": instance_id, "task": self.task.describe(),
                    "instructions": (plain_instructions if self.config.get("context_mode") == "plain" else
                        "Read task.json, task skills and measured history. Use the isolated tools if needed. Submit the exact count; rationales are hypotheses, not scores. End by calling submit_candidates."),
                    "count": needed, "already_proposed": [],
                    "history_summary": [r["summary"] for r in history_view["rows"]]}))
            if self.task.config['kind'] == 'coloring' and self.config.get('context_mode') == 'plain':
                measured = [o for o in history if o['status'] == 'ok']
                selected = measured[-2:]
                if measured:
                    selected.append(max(measured, key=lambda o:o['utility']))
                message = json.loads(turn.message)
                message['measured_methods'] = {o['candidate']['id']:o['candidate']['payload'] for o in selected}
                turn = replace(turn, message=canonical(message))
            if self.config.get('history_mode') == 'compact':
                turn = replace(turn, message=canonical(compact_message(json.loads(turn.message), self.state, context)))
            write_json(turn_path, asdict(turn))

        input_path = client.config.artifact_root/'sessions'/instance_id/'turns'/turn.turn_attempt_id/'input.json'
        if recover_only and not input_path.exists():
            return None

        def validate(request):
            try:
                rows = self._submission_rows(request.submission, request.artifacts, client)
                if len(rows) != needed:
                    raise ValueError(f"submit exactly {needed} candidates")
                candidates = [self.task.admit(r["payload"], r["rationale"]) for r in rows]
                ids = [c.id for c in candidates]
                with self.lock:
                    seen = excluded | (set() if independent else set().union(
                        *(ids for owner,ids in claims.items() if owner != instance)))
                    duplicate_indices = []
                    for i,candidate_id in enumerate(ids):
                        if candidate_id in seen:
                            duplicate_indices.append(i)
                        seen.add(candidate_id)
                    if duplicate_indices:
                        raise ValueError(f"replace candidates at zero-based indices {duplicate_indices}: duplicates or previously measured")
                    claims[instance] = set(ids)
                    return HarnessSubmissionValidation()
            except (KeyError, ValueError, TypeError) as exc:
                return HarnessSubmissionValidation("retry", (HarnessSubmissionError(
                    "/candidates", "invalid_candidate", str(exc), "Repair this batch and resubmit."),))

        started = time.monotonic()
        try:
            if recover_only or client.execution_state == "reconcile_only":
                result = self._recover(client, turn)
            else:
                result = client.run_turn(turn, submission_validator=validate)
        except HarnessError:
            input_path = client.config.artifact_root / "sessions" / instance_id / "turns" / turn.turn_attempt_id / "input.json"
            if not input_path.exists():
                raise
            result = self._recover(client, turn)
        finally:
            with self.lock:
                self.state['agent_usage']['seconds'] += time.monotonic()-started
        with self.lock:
            self.state['pi']['turns'].append(asdict(result))
            self.state['agent_usage']['requests'] += result.usage['providerCalls']
            instance_state['history_cursor'] = len(history)
            self._update_token_usage()
            if result.submission_status != 'accepted':
                instance_state['attempts'][round_id] = attempt+1
                self.save()
            else:
                rows = self._submission_rows(result.submission,result.submitted_artifacts,client)
                candidates = [self.task.admit(r['payload'],r['rationale']) for r in rows]
                claims[instance] = {c.id for c in candidates}
                instance_state['completed'][round_id] = rows
                self.save()
                return candidates
        if recover_only:
            return None
        if attempt < 2:
            return self._propose_instance(count,excluded,instance,claims,independent)
        raise HarnessError('Pi did not produce an accepted candidate batch')

    def _submission_rows(self, submission, artifacts, client):
        if self.task.config['kind'] == 'coloring':
            from .tasks.coloring import method_files
            if set(submission) != {'candidates'} or not isinstance(submission['candidates'],list) or len(submission['candidates']) > 128:
                raise ValueError('submit a candidates array of at most 128 method archives')
            rows = []
            root = client.config.artifact_root.resolve()
            for index, row in enumerate(submission['candidates']):
                if not isinstance(row,dict) or set(row) != {'artifact_path','rationale'} or not isinstance(row['rationale'],str) or len(row['rationale']) > 1000:
                    raise ValueError('each method needs artifact_path and a rationale of at most 1000 characters')
                matching = [a for a in artifacts if a.path_pointer == f'/candidates/{index}/artifact_path']
                if len(matching) != 1:
                    raise ValueError('method archive was not snapshotted')
                artifact = matching[0]
                path = (root/artifact.snapshot_path).resolve()
                if not path.is_relative_to(root) or path.stat().st_size != artifact.size_bytes or file_sha256(path) != artifact.sha256:
                    raise ValueError('method archive integrity mismatch')
                rows.append({'payload':{'files':method_files(path.read_bytes())},'rationale':row['rationale']})
            return rows
        if self.config.get('research_profile') != 'comprehensive':
            return list(submission['candidates'])
        matching = [a for a in artifacts if a.path_pointer == '/artifact_path']
        if len(matching) != 1 or set(submission) != {'artifact_path'}:
            raise ValueError('submit one snapshotted candidate panel')
        artifact = matching[0]
        root = client.config.artifact_root.resolve()
        path = (root / artifact.snapshot_path).resolve()
        if not path.is_relative_to(root) or path.stat().st_size != artifact.size_bytes or file_sha256(path) != artifact.sha256:
            raise ValueError('candidate panel integrity mismatch')
        def strict_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError('duplicate JSON field in panel')
                result[key] = value
            return result
        value = json.loads(path.read_text(), object_pairs_hook=strict_pairs)
        if not isinstance(value, dict) or set(value) != {'candidates'} or not isinstance(value['candidates'], list):
            raise ValueError('panel must contain a candidates array')
        normalized = []
        measured = {o['candidate']['id'] for o in self.state['observations']}
        for row in value['candidates']:
            if not isinstance(row,dict) or set(row)-{'mutations','change_summary','rationale','comparison_candidate_ids'} or not {'mutations','change_summary','rationale'} <= set(row):
                raise ValueError('comprehensive candidate needs mutations, change_summary and rationale')
            if any(not isinstance(row[k],str) or not row[k].strip() for k in ('change_summary','rationale')):
                raise ValueError('research notes must be nonempty strings')
            refs = row.get('comparison_candidate_ids',[])
            if not isinstance(refs,list) or any(not isinstance(key,str) or key not in measured for key in refs):
                raise ValueError('comparison IDs must be measured')
            notes = {k:v for k,v in row.items() if k != 'mutations'}
            normalized.append({'payload':{'mutations':row['mutations']},'rationale':canonical(notes)})
        return normalized


    def _recover(self, client, turn):
        instance_id = turn.profile_id
        command = client.command
        root = client.config.artifact_root
        client.close()  # Waits for process termination before touching bound state.
        self.clients.pop(instance_id, None)
        recovered = subprocess.run([command[0], str(self.root / "harnesses/pi/dist/recover-stopped.js"),
                                    str(root), instance_id, turn.turn_attempt_id], capture_output=True, text=True,
                                   timeout=30, check=True)
        prepared = recovered.stdout.strip()
        restarted = self._client(instance_id)
        _, payload_digest = restarted.prepare_turn_payload(turn)
        return restarted.reconcile_turn(turn, payload_digest=payload_digest, prepared_sha256=prepared)

    def _update_token_usage(self):
        inputs = outputs = 0
        for path in (self.output / "pi").glob("*/sessions/*/turns/*/provider_index.jsonl"):
            for line in path.read_bytes().splitlines(keepends=True):
                if not line.endswith(b'\n'):
                    continue
                row = json.loads(line)
                usage = row.get("settlement", {}).get("usage", {})
                inputs += int(usage.get("input_tokens", 0))
                outputs += int(usage.get("output_tokens", 0))
        self.state["agent_usage"].update(prompt_tokens=inputs, completion_tokens=outputs,
                                          total_tokens=inputs + outputs)

    def close(self):
        for client in self.clients.values():
            client.close()
        self.clients.clear()
