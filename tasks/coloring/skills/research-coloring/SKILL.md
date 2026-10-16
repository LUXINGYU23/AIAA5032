---
name: research-coloring
description: Improve fixed-k graph coloring through executable contrasts, per-graph trajectories and fixed-budget comparisons.
---

# Research fixed-budget coloring

Use `research-method`, the exact solver and helpers, and the synthetic interface check. Minimize monochromatic edges at the supplied `target_k`. Final methods have two CPU cores, standard library and NumPy 2.2.5, with 45 seconds per graph including initialization and returning the best coloring.

## Establish what the solver actually does

Inspect initialization, conflicting-vertex selection, neighbor-color counters, tenure, aspiration, incumbent preservation and termination. Recount conflicts directly from edges when changing incremental updates; stale counters and a mutated best-coloring reference can imitate progress.

For seed experiments, follow `solve` into every search and worker to the RNG constructor and draws. Check which values survive input-derived overrides, copied configurations and process boundaries. An unused `SEEDS` list does not change a stream. A short fixed-work probe can compare initial states or move prefixes for two settings; unequal fixed-time scores alone cannot establish that the seed changed. Scheduling and iteration counts can differ under a wall-clock limit even with the same stream.

A greedy or DSATUR coloring uses some number of colors: that is an upper bound on the minimum required, not a proof that `target_k` is infeasible. Positive conflicts, an unsuccessful search and a plateau do not establish an unavoidable conflict floor. Claim such a bound only with appropriate evidence; the search need not prove feasibility before proceeding.

## Let trajectories determine the comparison

On representative visible graphs, retain conflicts, elapsed time and a few best-so-far checkpoints. Distinguish slow moves, quick convergence, expensive recovery and continuing improvement. Fixed-work comparisons isolate search behavior; native fixed-time tests establish whether it earns its cost. Inspect per-graph gains and regressions before their aggregate.

Keep raw conflicts beside each graph's native normalized contribution; pooling edge counts across different sizes can hide the actual objective. Pair stochastic comparisons across the same graphs and streams where possible. If one lucky run drives the apparent gain, use a bounded repeat that can resolve the choice before expanding a seed family. Record whether the improvement is earlier progress, a lower late plateau or greater variability.

Choose a comparison that resolves the diagnosis, for example:

- Better initialization versus simply reaching the same basin earlier, with identical downstream search and total time.
- Tenure or move-selection changes versus faster conflict updates, comparing both trajectories and useful work.
- Restart or perturbation versus uninterrupted search, charging recovery time and checking subsequent improvement.
- Partition crossover versus its working parents and local search, checking complementary basins and overhead. Color labels are arbitrary; renumbered copies of one partition are not population diversity.

These are competing hypotheses, not required families. Retain alternatives that solve different graphs or have a specific repair. Reuse exact engines when testing a component; a simultaneous rewrite obscures the comparison. After a plateau, explain what another parameter or seed batch could change in the research decision. Useful stochastic replication remains allowed, but a record draw alone does not show improved search dynamics.

## Transfer and package the result

Pair parent and challenger on the same visible graphs, seeds and resource limits. Short runs can screen ideas. Check promising structural changes through controller-selected evaluations; reuse previous evidence for unchanged code and investigate contradictions instead of repeating ceremony. Repeated public graphs and vertex relabelings are development diagnostics, not independent holdouts.

Use input structure rather than graph names or remembered certificates. Check transfer across available sizes and densities. Account for the two scoring cores instead of treating unconstrained development throughput as a native result. Preserve the best complete coloring and time to return it.

Follow TASK.md's interface check for every candidate directory and package every imported helper. Submission rationales should distinguish a tested mechanism, an unresolved native-quality prediction and a genuine stream replicate.

## Research references

- Moalic and Gondran, [HEAD](https://arxiv.org/abs/1401.2184): local search, a two-member evolutionary population and explicit diversity management. Test whether recombination escapes the observed plateau before expanding a population.
- Lu and Hao, [MACOL](https://leria-info.univ-angers.fr/~jinkao.hao/papers/EJOR09.pdf): adaptive crossover and replacement using quality and diversity. Compare components against their runtime cost rather than importing the full design by name.
