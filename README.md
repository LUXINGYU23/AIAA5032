# Research Loop · AIAA5032

**Pi research agents → candidate admission → batch BO → real evaluation → measured feedback.**
One `research_agent` role, with `agent.num_agents` isolated persistent instances. DNA design,
graph coloring and training share the runner, Pi adapter, evaluation ledger and recovery path.

## Published results

### DNA design

The published DNA comparison retains our final method, fixed-GP BO, **Pure Harness**, and seven
official black-box methods. Our method reaches **9172.67** Enformer energy versus **10603.50**
for fixed-GP BO and **9634.68** for Simulated Annealing (lower is better). A stronger grid-fit BO
control reaches **8978.73** and remains in the supplement: this single development case does
not establish general superiority over BO. [Results, curves, costs and limitations](reports/sequence/report.md).

![DNA comparison by actual evaluations](reports/sequence/comparison.png)

The figure uses the fixed-GP BO baseline. The [supplementary grid-fit BO comparison](reports/sequence/supplement.png) includes the stronger measured BO result described above.

### Graph coloring

The native graph-coloring comparison is complete: **0.713840** for three Pi research agents + BO
versus **0.417019** for one Pi **Pure Harness** (higher is better), with **320 real evaluations
per group** and no failed evaluations. Both search complete multi-file Python methods. The seven
sealed graphs supply optimization feedback, rather than an independent holdout; this single-seed
comparison does not equalize model compute. [Results, costs, audit and reproduction](reports/coloring/report.md).

![Graph coloring by actual evaluations](reports/coloring/comparison.png)

#### RSI-Exam reference

For context, the [official RSI-Exam graph-coloring task page](https://rsi-exam.ai/tasks/johnson1991_leighton_graph_coloring.html)
reports the scores below (checked 2026-10-17). **These are different evaluation protocols:**
official entries are final held-out scores after visible-only development; our two scores
use 320 feedback evaluations on the sealed optimization set. They are not official submissions
and cannot be assigned an official rank. Model, agent, development and hardware budgets also differ.

| System | Normalized score ↑ | Evaluation protocol |
|---|---:|---|
| Research agents + BO, DeepSeek Flash (3 Pi) | **0.713840** | Our sealed-feedback optimization |
| Pure Harness, DeepSeek Flash (1 Pi) | 0.417019 | Our sealed-feedback optimization |
| Qwen3.8 Max-0902 | 0.7129 | Official final held-out |
| Opus 5 | 0.5786 | Official final held-out |
| GPT-5.6-sol | 0.5133 | Official final held-out |
| GPT-5.5 | 0.4704 | Official final held-out |
| GLM 5.3 | 0.4601 | Official final held-out |
| DeepSeek V4 Pro | 0.4444 | Official final held-out |
| Kimi K3 | 0.4205 | Official final held-out |
| Qwen3.8 Max | 0.4165 | Official final held-out |
| Grok 4.6 | 0.2968 | Official final held-out |
| Gemini 3.7 Flash | 0.1410 | Official final held-out |

The numerical difference from the highest displayed official score is **+0.000940**;
it is not evidence of a held-out improvement. [Dated source snapshot and harness settings](reports/coloring/official-leaderboard.json).

## Install from a source checkout

Use Python **3.12+**, Node.js **24+**, and **pnpm 11.25.0**. Run commands from the repository root.
This project requires an **editable installation**: task assets and the Node sidecar are runtime
resources, so a standalone Python wheel is insufficient. No previous project checkout or cache is required.

```sh
git clone https://github.com/LUXINGYU23/AIAA5032.git
cd AIAA5032
node --version
pnpm --version
PYTHON=python3.12 SETUP_EXTRAS=test,training,data,plots ./scripts/setup.sh
make test
make report
```

`setup.sh` installs Python dependencies and the locked Node dependencies, then builds the sidecar.
It does not download datasets or start an experiment. For core tests only, omit `SETUP_EXTRAS`
(default: `test`). `training`, `data` and `plots` install PyTorch, Parquet preparation dependencies
and matplotlib respectively. Reproduction uses pinned dataset/model checksums and the Node lock;
Python package ranges are declared in `pyproject.toml`; [validation](docs/validation.md) records
resolved versions, not a cross-platform lock.

For a no-API smoke run using an explicitly synthetic DNA oracle:

```sh
.venv/bin/python -m research_loop.cli run --config configs/sequence_demo.json --output runs/smoke
```

For the **actual Pi runtime** with local scripted model responses, real tools, isolation,
evaluators and resume, install the `training` extra and run:

```sh
make test-integration
```

On macOS this uses native Seatbelt. On Linux first build and smoke all three Gondolin task images
as described in [task setup](docs/tasks.md). Tests never call a paid provider. The synthetic DNA
oracle in these engineering tests does not validate biological performance.

## Run with real data and Pi

```sh
cp .env.example .env
# Fill DEEPSEEK_API_KEY locally. Never commit this file.
.venv/bin/python scripts/prepare_coloring.py
.venv/bin/python scripts/doctor.py --config configs/coloring_local.json
.venv/bin/python -m research_loop.cli run --config configs/coloring_local.json --output runs/coloring
```

The local graph config explicitly uses macOS isolation. Linux configs use Gondolin; neither
backend silently falls back to an unrestricted shell. `doctor` checks prerequisites without model
calls; image smoke tests check VM readiness. Real Pi commands contact the configured paid provider.

| Task | Configs / preparation |
|---|---|
| DNA, 320 actual evaluations | `configs/sequence/`: `full`, `bo`, `pure-harness`, seven `official-*`; supplementary `bo-grid` |
| Graph coloring | `configs/coloring_local.json`; Linux comparison in `configs/coloring/{full,pure-harness}.json` |
| Real WikiText training | `scripts/prepare_wikitext.py`, then `configs/training_wikitext_local.json` |
| CUDA training | `configs/training_reference.json`; separate tokenizer, data and evaluator-image preparation |

[Task setup](docs/tasks.md) includes exact model downloads, image builds, GPU configuration and commands.
[DNA protocol](docs/sequence-protocol.md) explains batch selection and baseline settings. Training
remains runnable but is not part of the published DNA result comparison.

## Budgets, agents and resume

`agent.num_agents` changes instance count without adding roles. Final DNA uses 3 Pi instances,
72 proposal occurrences, a pool capped at 48 and 16 actual evaluations per batch. The first four
initialization evaluations are included in the total 320. Full and Pure Harness use the same
host admission and evaluator; Pure Harness has one Pi, basic tools and measured history only.
Pi instances now propose concurrently from the same measured history. Linux coloring supports
`--evaluation-workers 16` for concurrent evaluations within each sealed batch; BO updates after
the entire batch finishes. These execution settings and any authorized changes are recorded.

```sh
.venv/bin/python -m research_loop.cli run --config configs/coloring_local.json --output runs/recovery --stop-after 5
.venv/bin/python -m research_loop.cli run --config configs/coloring_local.json --output runs/recovery --resume
```

Resume requires identical config, task data, resources and runtime source. Failed or unknown
in-flight evaluations consume budget and never become GP targets. Sealed batches resume without
new proposals. Official native optimizers can resume completed runs without calls; partial native
state cannot be replayed safely and is rejected. Holdout is a separate final readout and never
enters research history. DNA uses additional independent paired starts instead of a holdout command.

## Repository map

| Path | Responsibility |
|---|---|
| `research_loop/runner.py` | State, admission, budget, evaluation and recovery |
| `research_loop/pi_agent.py` | Persistent Pi instances and validated submissions |
| `harnesses/pi/` | Sessions, tools, isolation, transport, receipts and integrity |
| `research_loop/surrogate.py` | Fixed or preregistered grid-fit GP, batch acquisition |
| `research_loop/tasks/` | Authoritative task domains and real evaluators |
| `tasks/<kind>/` | Immutable instructions, skills, tools, tests, seeds and image recipes |
| `configs/` | Portable launch templates and tracked dataset lock |
| `reports/sequence/` | Curated measurements, exact recorded configs and reproducible figures |
| `reports/coloring/` | Completed native 320-evaluation comparison, costs, audit and figures |

[Architecture](docs/architecture.md) · [Validation and release review](docs/validation.md) ·
[Source provenance and licenses](THIRD_PARTY_NOTICES.md).
Raw runs, credentials, weights, datasets, environments and caches stay out of Git.
