# Architecture

The CLI loads a config and local environment. `runner.py` owns experiment state, initialization,
proposal admission, budget reservations, sealed batch selection, evaluation and recovery. Every
task implements `Task` (`identity`, `describe`, `admit`, `initial`, `sample`, `evaluate`) and never
calls an LLM. `surrogate.py` owns GP mathematics and acquisition; only valid measured labels enter it.

`ResearchAgent` dispatches Pi proposals or the explicitly selected offline heuristic. BO uses
bounded sampling without Pi. `PiResearchAgent` allocates the requested count across
`agent.num_agents` persistent isolated instances of the single `research_agent` role. Instances
propose concurrently against the same frozen measured history. Drafts remain private; standard
admission atomically reserves candidate identities and asks a colliding worker to repair its panel.
The empirical-tilt method permits cross-instance repeats and preserves their frequencies.
Panels merge in instance order. Accepted panels survive another worker's failure; stopped turns
are reconciled before new concurrent work begins. No role-authoring or instruction mutation exists.

The Node sidecar owns the real Pi SDK, provider transport, sessions, tools, immutable resource
bindings, artifact snapshots, usage receipts and process cleanup. The strict Python/Node JSONL
contract covers initialization, turns, validation, inspection, reconciliation, cancellation and
close. It does not expose workspace data injection or cross-worker inspection. Candidate panels
are read from hash-verified snapshots rather than mutable researcher files.

## State and recovery

`state.json` stores config/data identity, source hashes, RNG state, initialization, observations,
indexed pending reservations, sealed rounds, GP state, Pi state and usage. Files use fsync + atomic rename;
an advisory lock excludes concurrent campaign writers. Source/config/data/resource drift rejects
resume. Accepted Pi batches and committed receipts survive controller restart.

A selected batch is sealed before evaluation. Each evaluation slot is durably reserved before
execution. Recovery adopts a committed observation, or charges an unknown in-flight outcome as
`interrupted`; it never silently repeats a possibly completed expensive evaluation. A sealed batch
continues with its remaining IDs without fresh proposals or within-batch feedback. Failed results
stay in history but never become numeric GP targets. Each worker persists its observation receipt
before reporting completion. The controller commits receipts in the sealed candidate order,
regardless of completion order, and updates the GP only after the entire batch commits. Recovery
also completes a missing batch posterior if the last receipt survived a controller crash.

`--evaluation-workers N` enables concurrent isolated coloring evaluations, bounded by batch size;
other tasks currently use one evaluation worker. The setting persists across resume and is recorded
in `execution_changes`. A slot is reserved only when dispatched, not for unlaunched selected methods.
Initial observations, pending reservations and future dispatches together cannot exceed the budget.
Per-graph CPU, memory, network and wall limits remain enforced separately for every candidate.

`state.json`, per-trial observations and `trajectory.csv` retain actual costs and best-so-far.
`summary.json` contains the final development result. `holdout.json` is an idempotent separate
readout and never enters researcher history. Native coloring instead uses all seven sealed
graphs as optimization feedback and has no independent holdout. Official optimizers have their own metered worker
inside the same evaluator image; native partial optimizer state cannot be safely resumed.

Per-turn model requests and tool counts are enforced before dispatch. Campaign request/token
thresholds stop between batches and may overshoot by one batch. Wall time is checked between
evaluations; tool, Pi and evaluator deadlines bound individual operations. These thresholds are
not exact billing or hard real-time guarantees.

## Isolation and resources

`tasks/<kind>` owns immutable AGENTS.md, skills, tools, tests, workspace seeds and image recipes.
The comprehensive DNA profile adds scientific skills and exact sequence/history/compiler tools.
Frozen posterior queries receive a digest-bound turn context with measured data only. Public
science tools allow bounded HTTPS requests to declared literature/motif services, never arbitrary URLs.

Linux uses Gondolin task images and private session overlays. Common researcher packages originate
in `tasks/common/Dockerfile`; `sync_task_images.py` materializes shared layers into digest-bound task
recipes. Evaluator images and read-only model/data mounts are separate from researcher VMs.

macOS explicitly uses Seatbelt: workspace path confinement, immutable task resources, stripped
shell environment, network denial and process-group timeouts. It is not VM-equivalent. Provider
transport runs on the trusted host; credentials never enter the guest or shell environment.

## Tests

`make test` checks orchestration, admission, budget/resume, GP numerics and the Node harness.
`make test-integration` runs actual Pi sessions against a local scripted model for all three tasks,
including one/three guided instances, Pure Harness, batch resume and comprehensive DNA panels.
No test contacts a paid model. DNA fixtures validate engineering behavior, not the official oracle.

## Native coloring methods

Coloring admits canonical maps of relative Python files from immutable archive snapshots.
The archive reader never extracts untrusted paths; syntax and frozen AST features are computed
without imports. Guided workspaces contain only task-owned public resources. Measured sources
are content-addressed references in turn-bound context, retrieved through a digest-verified
paged tool; history summaries do not duplicate large source trees. Pure Harness retains only
basic Pi tools and uses the same archive/validation/evaluation boundary.

The task-owned execution adapter launches one isolated process/container per graph and returns
only candidate decisions. The upstream scorer runs separately with the anchor tables. The common
runner still owns admission, selected batches, budget reservation, failures, GP updates and resume.
