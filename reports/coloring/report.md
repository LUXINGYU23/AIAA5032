# Graph coloring comparison

Each method uses 4 shared initializations + 20 sequential evaluations (24 total), seed 7, DeepSeek Flash with reasoning off. This is separate from the batched DNA comparison.

| Method | Initial conflict fraction | Best conflict fraction ↓ | Local holdout ↓ | API requests |
|---|---:|---:|---:|---:|
| Research agents + BO (3 Pi) | 0.00532023 | 0.00477851 | 0.00057515 | 216 |
| Pure Harness (1 Pi) | 0.00532023 | 0.00520306 | 0.00060966 | 21 |

![Graph evaluation curves](comparison.png)

Three development and two holdout graphs are all public. The local holdout is not the official hidden benchmark and is not fed back into search. Both solutions retain nonzero conflicts. Agent count and API cost differ; this single seed does not isolate a causal effect of task guidance. No graph-only BO run was performed.

Launch templates: `configs/coloring/{full,pure-harness}.json`. [Recorded configs, costs and audits](results.json); [48 actual evaluations](evaluations.csv). Regenerate with `make report`. See [task setup](../../docs/tasks.md).
