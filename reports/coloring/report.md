# Native graph-coloring migration

The task now optimizes complete multi-file Python methods from the original runtime.
The former 24-evaluation fixed-solver parameter curves were removed from the current release:
they cannot measure the new program-search task. No new 320-evaluation paid-model comparison
has been run, and there is no claim of a quality improvement over any baseline.

The native protocol uses five public graphs for research and all seven sealed graphs for
iterative scoring. Sealed scores are optimization feedback, not independent holdout evidence.
Full and Pure Harness configs both budget 320 method evaluations in 20 batches; figures from
future runs must use actual charged evaluations on the horizontal axis.

See [reproduction](../../docs/tasks.md#graph-coloring) and
[source provenance](../../docs/coloring-migration-manifest.json).

## Completed engineering checks

- 55 Python unit tests and 17 actual Pi scenarios across all three tasks passed on macOS.
- 72 Node tests passed, including digest-bound source paging and isolation checks.
- Five coloring Pi scenarios passed on Linux/Gondolin: one/three guided instances,
  Pure Harness, scalar/batch selection and controller resume, using a local model fixture.
- Four coloring contract tests passed with real Docker execution on Linux, including
  malformed outputs, timeouts, filesystem/network isolation and separate fixture holdout.
- The pinned task guest image built and passed its workspace smoke check. A long-path
  Unix socket issue was fixed. The build reused official helper binaries from a local
  cache after the registry network request failed; it did not fall back to a host shell.
- The exact upstream reference method completed all seven real sealed graphs with valid
  colorings and the expected normalized score **0.0** (the floor anchor), in 164.65 seconds.
  A two-process method also returned valid outputs for all seven graphs. These two checks
  are interface/resource validation, not evidence that a research method improves quality.

[Machine-readable validation](validation.json) records the runtime source hash, native
input identities and evaluator image identity. No GPU or paid model API was used.

## Deliberate adaptations

The existing shared runner and single configurable research role remain. BO uses frozen
signed AST source features, not the original model-based multi-view representation. An
entirely failed method is charged but excluded from GP targets; individual failed graphs
retain the native zero contribution. Docker startup is inside the conservative 45-second
wall cap. The macOS evaluator disallows subprocess creation and cannot reproduce Linux
CPU/memory limits; benchmark reproduction uses Linux Docker and NumPy 2.2.5.
