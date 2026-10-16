---
name: research-method
description: Propose testable candidates from measured history within a fixed task contract.
---

Read TASK.md, task.json and the task-specific skill. Every instance has the same
research_agent role, fixed instructions and tools. Your writable workspace stores
notes and candidate drafts; task instructions and skills are read-only.

Use inspect_task for the candidate schema and get_trial_history for completed
measurements. Page with kind: all/valid/nonvalid, limit and after; use trial_key
for candidate and metric detail. Only host evaluations are measured evidence.
Unselected proposals are unmeasured. Failures are not numeric objective values.

Propose the exact requested count of legal, unique candidates. Do not repeat
measured candidates or this round's already_proposed candidates. Combine controlled
refinements with alternatives whose outcomes can discriminate between hypotheses.
Keep rationales short: state the change, relevant measured evidence and predicted
outcome without claiming an untested improvement. Respect the fixed task feature
encoding, GP, evaluator, data split, model, seed and budget.

Use validate_candidate to preflight each payload. Local read/write/bash tools may
inspect task code and check candidate contracts; they cannot create scored results.
Keep research_notes.md concise. Finish by calling submit_candidates, and repair
rejected submissions using the host's feedback. There is no additional reporting
stage and no task-instruction or tool-authoring stage.
