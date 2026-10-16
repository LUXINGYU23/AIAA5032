# Validation records

## Completed native coloring comparison (2026-10-17, Asia/Shanghai)

Both campaigns finished with 320 valid method evaluations, 20 batches, zero failures and
2,240 recorded graph executions each. Research agents + BO reached **0.713840** at evaluation
190; Pure Harness reached **0.417019** at evaluation 181. All 20 GP prior/posterior histories
were checked against the exact valid measured prefixes. Numerical reconstruction of every
GP and all pool predictions matched the stored snapshots; predictions remained frozen
throughout each batch. Full's first 32 and Pure Harness's first 65 pre-parallel observations
were compared directly against the saved transition snapshots and remained identical.

The [published report](../reports/coloring/report.md) retains all 640 charged observations,
40 batch decisions, source/budget/execution amendments and token/request costs. No raw
transcripts, candidate archives, datasets or credentials are included. This one-seed result
uses the same sealed graphs for optimization and scoring, with different Pi/development
compute budgets. The runtime validation below establishes orchestration correctness;
it does not establish performance on unseen graphs or isolate BO's causal contribution.
The publication audit also checks every selected observation against the frozen batch
prediction. Release checks passed **69 Python unit tests**, with 17 opt-in Pi integration
scenarios skipped in this final documentation/report pass; their preceding full validation
is recorded below. Both PNG/PDF curves were rendered from the curated 640-row CSV and the
PNG layout was inspected. No paid model or evaluator calls were added during publication.

## Concurrent scheduling validation (2026-10-16)

The concurrent Pi adapter and coloring evaluator passed **85 Python tests on macOS**,
including all 17 real Pi runtime scenarios against a local model fixture. Three-instance
scenarios synchronize their first model calls with a barrier, so serial execution cannot
pass. Coloring batch scenarios use 16 evaluator workers and resume a partially committed
batch. Unit tests also cover overlapping evaluations, out-of-order completion, concurrent
proposal collisions, failure charging, adoption of durable receipts and reconstruction of
a missing batch posterior without repeating evaluator calls.

On H20/Linux, **67 unit tests passed, one platform-specific test skipped**, and all
**five actual Gondolin/Pi coloring scenarios passed**, including 16-worker Docker evaluation.
These engineering checks use local model responses and explicit fixture graphs; they do
not spend paid API calls or establish native coloring quality. The runtime source hash is
`c55e437a5490e17cdc0fe58aa8e295efa3e8865461b2cb122cc2ebbd60d080bf`.

The native comparison was switched at safe checkpoints retaining Full's first
32 observations and Pure Harness's first 65 observations byte-for-byte as records. Config,
initial candidates, RNG, campaign identity and previously sealed selections were preserved.
Only three host runtime files changed; task source features, scoring, data and per-graph
resource caps remained identical. The one-time source/execution amendments are retained in
the run ledger and must accompany the final report. Older scalar-pending snapshots require
an explicit audited operational conversion; the runtime does not silently migrate them.

The release-cleanup checks below describe the initial published revision. The subsequent
native coloring contract supersedes its simplified solver and historical graph curves; see
[the current graph migration validation](../reports/coloring/report.md).

# Release review and validation · 2026-10-16

The release retains three task adapters, one configurable research role and four method families:
agent + BO, BO, Pure Harness and official black-box optimizers. Experiment quality and software
correctness are assessed separately; cleanup does not change or rerun historical measurements.

## Complexity review

- Consolidated campaign launches onto the existing `research-loop run` CLI. Removed the chained
  comparison/improved/comprehensive launchers and analyzers, synthetic training preparation,
  server-specific configs, intermediate reports and historical narrative documents.
- Removed replaced pending-conditioned UCB and posterior-screened neighborhood tooling, its
  inline-panel compatibility branch and associated tests. Final comprehensive sequence compilation
  and optional frozen-posterior querying remain. The comprehensive profile alone now binds its tools,
  removing the redundant research_tools boolean. Removed unused frozen-GP/mean-only/random ablation
  modes; fixed GP, qNEI and marginal UCB remain necessary for the retained baselines/tasks.
- Removed the unused `workspaceData` injection contract through Python, TypeScript and both
  isolation backends. Unknown fields are rejected. Preserved task seed/test bindings, immutable
  resource hashes, receipts, strict JSON, failure accounting and recovery.
- Removed the obsolete reserved-token recovery branch and permissive pre-source-manifest resume
  path. Changed source-bound runs must use a new output directory, not a compatibility adapter.
- Reduced repeated candidate-ID set construction and repeated GP working-set membership work
  without changing sampling order or numerical decisions.
- Removed redundant profile-capacity tests covered by actual Pi integration, plus tests of deleted
  selectors. Retained core GP reconstruction, candidate admission, budget failures, resume,
  isolation, panel integrity, official black-box restrictions and one/three-instance tests.
- Fixed `data/` ignoring the tracked WikiText download lock under `configs/data/`. Added the missing
  pandas/Parquet preparation extra. Setup now builds the actual runtime without implicitly fetching
  datasets; preparation is an explicit documented step. CI's Pi job creates the `.venv` required by
  task posterior tooling instead of installing only into system Python.

Launch configs decreased from 40 to 20, scripts from 23 to 11. Public reports contain only the
retained DNA methods (including a disclosed stronger BO control) and the graph full/Pure Harness
comparison. Removed local material was saved outside the release under ignored `.cache` for
recovery; no server experiment, shared cache, model, credential or dataset was deleted.

## Completed checks

- **53 Python unit tests** passed on the final test set. They run without a built Node sidecar.
- **17 actual Pi integration scenarios** passed on macOS/Seatbelt: all three tasks, one/three guided
  instances, Pure Harness, scalar/batch feedback, comprehensive sequence panels, frozen posterior
  transport, max-reasoning wire settings and controller resume. The model is a local HTTP fixture;
  training performs real CPU optimization and checkpoint scoring, coloring runs the real solver,
  and DNA uses an explicitly synthetic engineering oracle. No paid API is used.
- **71 Node tests** passed, including protocol rejection of workspace data injection, private
  context, snapshots, provider limits, receipts, cancellation, isolation and recovery.
- Deterministic pre/post-cleanup comparison: four retained selection paths × 32 demo evaluations
  produced identical candidate IDs, scores, GP states, predictions and acquisition records.
- Every launch config passes validation. Task image recipes match the common layer generator.
- DNA publication data validates **3,520 actual historical scores**; graph publication data validates
  **48**. Renderer checks contiguous budgets, shared initialization, every best-so-far value and
  summary consistency. PNG/PDF figures use actual evaluations and were visually inspected.

A separate temporary source copy was created from Git-eligible files only, without `.env`, `.venv`,
`node_modules`, `.cache`, data or runs. Fresh `setup.sh` installed all extras and built the sidecar.
The final **70 Python tests (53 unit + 17 actual Pi scenarios)** and **71 Node tests** passed there.
The unit set also passed with the compiled sidecar temporarily absent. Both report families
regenerated, a 12-score synthetic smoke campaign completed, and the public graph downloader
verified the real graph data; its four initialization evaluations matched the published scores.
Real WikiText preparation downloaded and verified all three pinned Parquet files, extracted the
8 MiB training subset and distinct validation/holdout splits, and constructed the task identity.
Package-manager download caches were permitted; no
project environment, model, dataset or source cache was copied into the clean checkout.

Validated host package versions: Python 3.12.14, NumPy 2.5.4, pytest 9.1.1, PyTorch 2.14.1,
PyArrow 24.0.0, pandas 2.3.3, matplotlib 3.11.2; Node 24 and pnpm 11.25.0. The repository pins Node
packages and task image recipes; host Python requirements use compatible ranges, not a full
cross-platform dependency lock. Record the resolved environment alongside each new campaign.

## Limits

The cleaned release was validated on macOS; the full real Enformer/Gondolin campaigns were
previously completed on Linux/H20 at the source hashes recorded in the published data. Those
historical numerical audits do not constitute a fresh GPU run of this checkout. Rebuilding all
Linux VM/oracle images from an empty machine and rerunning the 320-score paid campaigns were not
performed during cleanup. The optional CUDA training benchmark was not rerun.

[DNA results](../reports/sequence/report.md) disclose the stronger BO, post-development baseline
selection, differing reasoning/agent budgets, native official feedback scheduling and the single
inspected start/seed. Reproduction means running the declared protocol with new bound resources;
stochastic API output, hardware and dependency differences can change exact scores.
