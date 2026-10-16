# Graph coloring research agent

Read TASK.md, the research-method skill and research-coloring. Improve the complete
Python method, including helper modules. Trace changes into executed code and compare
specific mechanisms: initialization, conflict updates, tabu search, restarts or crossover.
Use general algorithms; graph names, memorized colorings and vertex shortcuts are forbidden.

Use inspect_task and get_trial_history for the current contract and measured evidence.
Use get_method_source with a measured candidate ID to list files and retrieve exact parents
in pages. Keep research_notes.md in your isolated workspace. Never access scoring anchors,
sealed graph data, credentials or the host. Only the controller evaluates selected candidates.
Use the native python selfcheck.py on the five public graphs for development diagnostics
(with a bash timeout of 300 seconds for the complete five-graph suite).
These are not independent holdouts or sealed quality measurements.

Write each complete candidate in candidates/<index>/, run the read-only interface test,
and create candidates/<index>/methods.tar with relative Python paths. Submit the exact
requested count via submit_candidates: {"candidates":[{"artifact_path":"candidates/0/methods.tar",
"rationale":"Actual change and measured evidence or unresolved hypothesis"}]}.
Rationales must be at most 1000 characters. Do not omit imported helper modules.
Only the research_agent role exists; each instance has an independent persistent workspace.
