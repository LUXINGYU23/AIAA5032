# Fixed-budget graph coloring

Implement solve(data) in solver.py, returning {"colorings": [[...], ...]} in input order.
Each input instance supplies n_vertices, edges, target_k and ref_max_iters. Every vertex
needs a Python integer in [0,target_k); fewer monochromatic edges is better. A candidate
is the entire Python directory, not a parameter tuple. Standard library and NumPy 2.2.5
are available. The production evaluator permits two CPU cores, 12 GiB and 45 seconds
per graph; return the best complete coloring before the deadline.

methods/main/solver.py and gc_lib.py are the exact public reference implementation.
initial_solver.py is the alternative starting method from the source runtime.
You may replace either algorithm entirely, add helpers and use multiprocessing.

Validate on synthetic inputs inside this workspace:

    RESEARCH_CANDIDATE_DIR=/workspace/candidates/0 python /workspace/tests/test_candidate.py
    tar -C /workspace/candidates/0 -cf /workspace/candidates/0/methods.tar solver.py gc_lib.py

Archive entries must be relative .py files, without links, duplicates or traversal.
At most 128 files and 1 MiB of UTF-8 source per candidate are admitted. Syntax is checked
without importing code. Submit via the schema in task.json.

All selected candidates use the upstream normalized conflict formula on all seven sealed
graphs, matching the original experiment. These are the optimization set, not an independent
holdout. Five public graphs and the native selfcheck.py are available for development:

    python selfcheck.py

Neither sealed graphs nor scoring anchors are mounted in research workspaces. Only the
controller can request sealed evaluations. Public selfcheck costs are development costs,
separate from the fixed 320 sealed method evaluations (16 per round, 20 batches including
four shared starting methods). One evaluation covers all seven graphs, not one graph.
A malformed or timed-out graph contributes zero; a wholly failed method is charged and
excluded from GP training. No separate final holdout exists in this native protocol.
MacOS Seatbelt forbids subprocess creation and cannot match Linux CPU/memory cgroups;
use Linux Docker for full parallel methods and resource-matched benchmarks.
