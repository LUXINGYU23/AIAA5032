# Engineering rules

This repository is the standalone AIAA5032 research-loop project. Preserve these boundaries:

- `runner.py` owns experiment state, evaluation budget and recovery. Task modules never call an LLM.
- `pi_agent.py` adapts persistent Pi workers. Do not replace Pi with a direct chat completion loop.
- `harnesses/pi` owns sessions, tools, provider transport, isolation, receipts and artifact integrity.
- `tasks/<kind>` owns immutable instructions, skills, tools, tests, workspace seeds and images.
- `research_loop/tasks` owns authoritative candidate admission, frozen features and actual evaluation.
- `surrogate.py` owns the GP and acquisition function. The GP is frozen throughout each proposal/evaluation batch. Fixed fitting is the default; explicit `grid_mll` configs may refit on measured history at batch boundaries using a preregistered length-scale grid and best/recent working set. Agents cannot change fitting rules or acquisition parameters.

There is exactly one role, `research_agent`; `agent.num_agents` controls isolated instances.
Do not add role-authoring, mutable instructions, arbitrary workspace injection or extra experiment services.
Use `Task` in `research_loop/tasks/base.py` for every task. All tasks use the same runner and Pi adapter.
`tool-budget.ts` and `network.ts` enforce execution limits; they do not implement research roles.

Keep public project names neutral. Preserve LICENSE and source commit provenance. Never copy credentials,
`.env`, model weights, datasets or run artifacts into source control. Never print credential values.
Use source-checkout editable installation; task packages and the Node sidecar are required runtime assets.

A change to a task contract must update its skill, validator, config and relevant tests together.
Evaluate only admitted candidates. Failed evaluations consume budget and never become numeric GP targets.
Keep holdout data and scores outside researcher history. Bind data and resource identities on resume.
Do not silently fall back from official oracles, Pi or Gondolin to synthetic scores or an unisolated shell.
Document platform and benchmark limitations in validation reports.

Run Python tests for orchestration/task changes; build and run Node tests for harness changes.
Tests must not call paid model APIs. Live model runs are explicit integration experiments with bounded configs.
`make test-integration` exercises the real Pi runtime, tools, isolation, evaluators and resume with a local
model fixture for every task and both one/three instances; it never contacts a paid provider.
