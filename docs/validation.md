# Validation and release scope

## Current cleanup review · 2026-10-17

The current release uses one research role, three task adapters, the common budgeted runner
and persistent isolated Pi workers. This review consolidated three identical file-hash
implementations into `contracts.file_digest`, removing the training/provenance dependency on
the DNA adapter. It removed unused client lifecycle wrappers, the redundant single-selection
state field and an unused gradient counter. Batch decisions use `selected_ids` throughout.

Pi recovery now checks whether a turn actually started before constructing its historical
context. Pure Harness coloring no longer writes unused task-source snapshots. The posterior
tool accepts the current digest-bound transport only and checks integrity once. The DNA
numerical audit uses the current indexed pending ledger. No role, scoring rule, candidate
domain, acquisition setting, isolation boundary or supported command was added or removed.

Verification and resolved versions are recorded in [release-validation.json](release-validation.json):

- 69 Python unit tests cover budget charging, admission, GP mathematics, concurrent dispatch,
  ordered receipts, recovery, immutable artifacts, source drift and publication audits.
- 17 real Pi integration scenarios use a local scripted model: all three tasks, one/three
  instances, Pure Harness, scalar/batch feedback, persistent workspaces, tools and resume.
- 72 Node tests cover the wire protocol, isolation, provider receipts, cancellation,
  reconciliation, task extensions and artifact integrity. The sidecar was rebuilt.
- Four deterministic selection paths, each with 32 demo evaluations, retained identical
  candidate IDs, utilities, GP snapshots, predictions and acquisition decisions before and
  after cleanup. The redundant single-selection field is omitted in the new state format.
- Every launch config validates. Both published report families regenerate from measured
  CSV/JSON only. PNG/PDF charts use real evaluation counts; PDF timestamps are omitted so
  regenerating unchanged plots does not produce date-only file changes.

No paid model API, official oracle or new quality experiment was run during this review.
The runtime source identity changed; source-bound historical runs require their frozen
checkout, while new experiments start in new output directories. Resume does not bypass
source/config/data/resource identity checks.

## Published measurements

The DNA release retains **3,520 actual Enformer scores** across ten main methods and one
supplementary BO control. Its final method reaches **9172.6738** energy; the stronger
supplementary grid-fit BO reaches **8978.7305** (lower is better). The main simpler BO was
chosen after development. Exact executed configs, source hashes, costs and limitations
remain in [the DNA report](../reports/sequence/report.md).

The native coloring comparison retains **640 valid method evaluations**, 320 per group,
20 batches and 2,240 graph executions per group, with no failed methods. Full reaches
**0.713840** at evaluation 190; Pure Harness reaches **0.417019** at evaluation 181.
All 20 GP priors/posteriors and pool predictions were numerically reconstructed at the
executed source revision, with valid-only history and frozen batch predictions. Full's
first 32 and Pure Harness's first 65 observations matched their saved pre-parallel snapshots.
[Results and costs](../reports/coloring/results.json) preserve source/budget/execution
amendments; [provenance](../reports/coloring/provenance.json) binds the source state files.

The [official RSI-Exam comparison](../README.md#rsi-exam-reference)
is a dated reference, not an official submission or ranking. Official entries use final
held-out scoring after visible-only development; our seven sealed graphs were used for
320 method evaluations across 20 batches. Different feedback access,
model/agent budgets and hardware prevent a direct generalization claim.

Neither cleanup nor chart regeneration changes published evaluations, costs or experiment
provenance. No raw model logs, workspaces, graph data, model weights, credentials or caches
are published. Source commit provenance and licenses remain in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and the source mapping manifests.

## Platform evidence and limits

Current integration checks run on macOS/Seatbelt, with real CPU training, native coloring
execution on fixture graphs and an explicitly synthetic DNA oracle. They establish the
engineering flow, not official biological performance or Linux VM parity.

The H20/Linux parallel runtime at source
`c55e437a5490e17cdc0fe58aa8e295efa3e8865461b2cb122cc2ebbd60d080bf` previously passed
67 unit tests (one platform-specific skip) and five real Gondolin/Pi coloring scenarios,
including 16 concurrent Docker evaluators and resume. The initial native migration's
Docker/scoring/image evidence is retained separately in
[coloring validation](../reports/coloring/validation.json). These are tests of the recorded
revisions, not fresh Linux/GPU validation of this cleanup.

No empty-cache Linux VM/oracle rebuild or optional CUDA training rerun was performed during
this review. Python dependencies use declared version ranges rather than a cross-platform
lock; Node packages and task image recipes are pinned. Fresh replication follows the
[documented protocol](tasks.md), but model responses, wall-time solver limits and hardware
can change scores. Both quality comparisons use one inspected start/seed without confidence
intervals. Coloring uses optimization feedback rather than an independent holdout; neither
comparison isolates the causal contribution of the harness or BO.
