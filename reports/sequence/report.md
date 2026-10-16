# Muscle-not-liver: budgeted black-box comparison

Research agents + BO reaches **9172.6738** energy (lower is better), 13.49% below the fixed-GP BO baseline and 4.80% below Simulated Annealing, the best official black-box result in this comparison.

**Scope of that comparison:** the separately measured grid-fit BO reaches **8978.7305**, which is better than our method by 2.16% relative to its energy. It is retained below as a supplementary control. The main BO baseline was selected after development; these data do not establish superiority over BO in general.

Each method has exactly **320 actual Enformer evaluations**, including the same four initialization points. Our method, both BO variants and Pure Harness use 20 batches (4 + 12, then 19 × 16). Official methods retain native feedback scheduling; every internal score and duplicate sequence counts. All retained methods are black-box; no gradients or TISM are available.

| Method | Best energy ↓ | API requests | Total tokens | Minutes |
|---|---:|---:|---:|---:|
| Research agents + BO | 9172.6738 | 683 | 83,099,484 | 122.07 |
| Simulated Annealing | 9634.6816 | 0 | 0 | 1.54 |
| BO (fixed GP, qNEI) | 10603.5039 | 0 | 0 | 3.63 |
| Unordered Beam (random) | 10628.2422 | 0 | 0 | 1.70 |
| AdaBeam | 11123.4941 | 0 | 0 | 1.60 |
| AdaLead | 11519.5352 | 0 | 0 | 2.28 |
| Pure Harness | 11540.7070 | 146 | 15,436,545 | 18.44 |
| Random Perturbation | 11721.6797 | 0 | 0 | 1.60 |
| Directed Evolution (no TISM) | 11858.3672 | 0 | 0 | 1.53 |
| Ordered Beam (sequential) | 12093.9844 | 0 | 0 | 1.69 |

![Main comparison](comparison.png)

## Supplementary BO control

Grid-fit GP + marginal UCB: **8978.7305**, 320 evaluations, no model API calls, 2.77 minutes. It uses the same preregistered GP fitting rule as our final method.

![BO control](supplement.png)

## Configuration and interpretation

- **Research agents + BO:** 3 isolated persistent Pi instances, comprehensive skills/tools, DeepSeek Flash at `thinking=max`; 72 proposal occurrences, frequency-weighted pool cap 48, empirical acquisition tilt with alpha 2 and eta 0.25. Hamming GP refits at batch boundaries.
- **BO (fixed GP, qNEI):** no Pi; 48 incumbent-based cumulative mutation proposals, 75% local / 25% wider walks; fixed length scale 0.05, noise 0.001, 512 joint MC samples. This is the simpler baseline, not an ablation with the final selector held fixed.
- **Pure Harness:** 1 isolated Pi, `thinking=off`, task goal/schema and measured results, basic read/write/bash only; no task skills, project instructions, specialized tools or BO. The different agent count and reasoning budget prevent attributing gains solely to the harness.
- **Grid-fit BO control:** the same incumbent proposal generator, 48-point pool and grid-fit GP as the final method, selecting marginal UCB instead of empirical proposal tilting.
- This is one inspected start and seed used during development. There are no independent replicates or confidence intervals. Results are not a held-out confirmation or a general ranking.
- Oracle counts match; Pi/API/surrogate costs and feedback scheduling do not. Tokens include cached input and internal compaction requests; token totals are not currency costs.

## Reproduction and evidence

See [task setup](../../docs/tasks.md) and [protocol](../../docs/sequence-protocol.md). Portable launch configs live in `configs/sequence/`. [results.json](results.json) preserves exact recorded configs, source hashes, best candidates, costs and per-run audit summaries. [evaluations.csv](evaluations.csv) contains all 3,520 scores across the ten main methods and one supplementary BO control. [provenance.json](provenance.json) records the selection and source-table hashes.

Regenerate this report and both PNG/PDF figures with `make report`. The renderer verifies budgets, shared initialization, every best-so-far value and summary consistency. No paid reruns were performed during release cleanup. Historical source hashes identify the executed versions; the cleaned release uses new run directories and cannot resume those old runs.
