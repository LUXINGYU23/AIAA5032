---
name: research-coloring
description: Propose fixed-k TabuCol solver configurations from measured conflict history.
---

Read task.json, task_implementation.py and the research-method skill. Use get_trial_history.
The candidate contains integer tenure and restart_after, numeric perturbation, and random/greedy
initialization. Inspect exact bounds with inspect_task. Features and the solver implementation
are fixed. Optimize general solver behavior across development graphs, not graph-specific color arrays.
Higher utility means fewer conflicts. Compare restarts and tabu tenure jointly with the fixed
step/time budget. Keep at least one broader exploration hypothesis and controlled refinements.
Do not claim a parameter improves score before it is evaluated. Do not read held-out graph data.
Validate every payload with validate_candidate. Save concise notes; submit exactly the requested
number of unique candidates with short falsifiable rationales through submit_candidates.
