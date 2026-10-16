---
name: design-sequence
description: Propose start-relative DNA edits inside the frozen editable mask.
---

Read task.json, task_implementation.py and research-method. Query measured history before proposing.
Each payload is {"mutations":[{"position": integer, "base":"A/C/G/T"}]}.
Positions are zero-based indices in the complete original sequence. Patches always apply to that
paired start, never cumulatively to the previous trial. Only task.json editable_bases may change.
To extend a previously measured candidate, retain its desired mutations in the full
start-relative patch and add or revise edits; there is no five-mutation limit.
Submit the exact requested batch count. All candidates in a batch share the same measured
history; results arrive only after selection and evaluation of the sealed batch.
Reject duplicate positions, unchanged bases and edits outside the mask. An empty patch is the start.
Prefer small testable motif/local-context hypotheses alongside broader combinations. Utility is
negative official energy; do not infer biological validity from a synthetic demo score.
Use validate_candidate for preflight; submit_candidates performs authoritative canonicalization
and duplicate checks. No oracle access or model-weight changes are permitted from the workspace.
The operator may run the same official oracle in a pinned offline evaluator image; candidate
admission and energy definitions remain identical. Malinois uses CPU; Enformer uses explicitly
configured CPU execution or one assigned GPU, with no automatic device fallback.

Formal Enformer runs require a prepared manifest with run_sanity_checks=false.
Constructor warm-up forwards are not allowed outside the runner evaluation ledger.
