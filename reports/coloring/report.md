# Native graph-coloring comparison

Research agents + BO reaches **0.713840**, higher than Pure Harness at **0.417019**. The signed difference is **+0.296821** on the normalized 0–1 scale; higher is better.

Both groups consumed **320 charged sealed method evaluations**, including four fixed starting methods. Batch one contains 4 initialization evaluations + 12 selected methods; the following 19 batches each contain 16. Each method is evaluated against seven sealed graphs.

| Method | Best score ↑ | Best at evaluation | Valid / charged | API requests | Total tokens | Recorded hours |
|---|---:|---:|---:|---:|---:|---:|
| Research agents + BO (3 Pi) | 0.713840 | 190 | 320 / 320 | 766 | 72,091,156 | 9.49 |
| Pure Harness (1 Pi) | 0.417019 | 181 | 320 / 320 | 191 | 20,857,618 | 7.75 |

![Comparison by charged evaluations](comparison.png)

## Protocol and scope

- **Research agents + BO:** three persistent isolated Pi instances, task instructions, skills and tools; 48 admitted proposals per batch, selected by qNEI. Source features are frozen 256-dimensional signed AST hashes. The fixed RBF GP updates from valid completed measurements at batch boundaries; its hyperparameters do not change.
- **Pure Harness:** one persistent isolated Pi, task interface/objective and measured feedback, basic read/write/bash tools. No project skills, task tools or BO; all submitted candidates are evaluated.
- Both use DeepSeek Flash, thinking off, seed 7, the same four initial source candidates and the same frozen evaluator/data. Each graph has a 45-second wall cap including container startup, two CPU cores and 12 GiB. Runs execute concurrently on the shared H20 server; no GPU is used.
- The sealed seven graphs provide optimization feedback. They are **not an independent holdout**. This is one seed, without repeated trials or confidence intervals. Equal oracle budgets do not equalize model or development-compute budgets; three versus one Pi is part of the compared systems.
- Guided public-graph selfchecks are unmetered development diagnostics, outside the 320 sealed budget. API tokens include cached input; they are not monetary costs. Recorded graph receipts exclude wholly failed evaluations whose receipts were not retained by the runner. Recorded hours come from controller checkpoints and can exclude maintenance intervals; they are not a precise end-to-end timing comparison.

## Audit and reproduction

The [README comparison](../../README.md#rsi-exam-reference) places these optimization scores beside official final held-out scores, with a dated source and explicit protocol differences. It is not an official ranking.

The export verifies completion, all 320 ledger entries, shared source/data/initial candidates, all 20 batch decisions, and the exact valid-only GP training history before and after every batch. Failed evaluations remain on the horizontal axis and never enter the GP. [Batch audit](batches.csv), [all measurements](evaluations.csv), [configuration and costs](results.json), and [input hashes](provenance.json) are retained. Raw model transcripts, workspaces, graphs, credentials and caches are not published.

See [task setup](../../docs/tasks.md#graph-coloring). Run the two checked-in coloring configs in separate output directories on Linux. Export completed directories named `full` and `pure-harness` with:

```sh
.venv/bin/python scripts/report_coloring.py --runs runs/coloring --output reports/coloring
# Regenerate only figures/report from the curated published measurements:
.venv/bin/python scripts/report_coloring.py --output reports/coloring
```

The native task retains the upstream solver, helper library, research assets and scoring formula; [source provenance](../../docs/coloring-migration-manifest.json) and [engineering validation](validation.json) document that migration. The AST representation is an explicit adaptation, not the upstream model-based multi-view embedding.

The cumulative model-token threshold was disabled by user instruction during the campaigns. Token usage remains fully counted. `budget_changes` and `source_amendments` in results.json retain the operational changes; the 320-evaluation limit, candidates, selector and evaluator were preserved.

Evaluation concurrency was enabled during the campaigns. `execution_changes` records its exact evaluation boundary; previous scores were retained. Subsequent Pi instances propose concurrently and each selected batch runs up to the recorded number of independent evaluator workers. Per-graph resource caps and the batch-end GP update rule remain the same. Within each batch, the horizontal axis follows the preselected candidate order, not wall-clock completion order. Controller maintenance and source amendments are disclosed in results.json; this was one continued campaign per method, not a fresh parallel rerun.
