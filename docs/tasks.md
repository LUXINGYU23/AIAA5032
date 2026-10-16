# Prepare and run tasks

Use the repository root and editable `.venv` installation described in the README. Data, weights,
credentials and generated runs are local inputs, not repository files. Install Python extras
`data`, `training` and `plots` for the corresponding commands.

## Isolation

macOS local configs use `agent.isolation: macos` and `/usr/bin/sandbox-exec`. Linux uses `gondolin`
and requires Docker, QEMU for the host architecture, cpio, lz4 and e2fsprogs. On Ubuntu, with Docker
already installed and usable by the current user:

```sh
sudo apt-get install qemu-system-x86 qemu-system-arm cpio lz4 e2fsprogs
.venv/bin/python scripts/sync_task_images.py --check
make images
for task in coloring sequence training; do
  node harnesses/pi/dist/smoke-task-guest.js --task "$task" --cache-dir .cache/harness
done
```

For only one task, build/smoke that task with `build-task-guest.js` / `smoke-task-guest.js`.
The builder downloads Gondolin kernel/helper assets, converts the pinned Docker rootfs, and
records a content identity. First builds require network and substantial disk space. Current
recipes use Aliyun mirrors for Debian/Alpine. If a mirror is inaccessible, change the recipe/builder
before building; that changes source/image identity and requires new runs. Missing VM dependencies
fail explicitly. Native macOS verification does not establish Linux VM readiness.

## DNA: muscle-not-liver

The official path requires Linux, an NVIDIA GPU with sufficient memory (tested on H20), Docker
with NVIDIA Container Toolkit, and the actual Enformer model. It does not require either original
project. CPU Malinois remains supported through `sequence_official.json` by preparing `malinois_k562`
and changing `prepared_dir`; its official oracle uses CPU. The published comparison uses Enformer.

Download the pinned public assets (approximately 1 GB of model weights):

```sh
mkdir -p data/sequence-assets
curl --fail --location --retry 3 \
  'https://zenodo.org/records/17079936/files/start_sequences_enformer.parquet?download=1' \
  --output data/sequence-assets/start_sequences_enformer.parquet
curl --fail --location --retry 3 \
  'https://huggingface.co/Genentech/enformer-model/resolve/eaadc28563b1532e3ac3e8fa52bad73f32dac2bf/human.ckpt' \
  --output data/sequence-assets/human.ckpt
.venv/bin/python -m research_loop.preparation.sequence \
  --case enformer_muscle_not_liver \
  --source-dir data/nucleobench \
  --output-dir data/sequence/enformer_muscle_not_liver \
  --starts-file data/sequence-assets/start_sequences_enformer.parquet \
  --model-artifact data/sequence-assets/human.ckpt
```

Preparation clones NucleoBench revision `a6d8b040a4fa80b18266ee5416c904d01f842428` and verifies
exact artifact bytes, 100 paired starts and editable masks against
`tasks/sequence/resources/upstream_contract.json`. It rejects nonempty output directories and
checksum mismatches. The generated manifest explicitly disables model-constructor sanity checks
so startup cannot consume unmetered oracle forwards. No synthetic fallback exists.

Build the evaluator from public source, without private caches or older-project images:

```sh
.venv/bin/python scripts/prepare_oracle_image_context.py --source data/nucleobench
PIP_INDEX_URL=https://pypi.org/simple docker build --build-arg PIP_INDEX_URL \
  -t research-sequence-evaluator:fresh .cache/sequence-evaluator-build
nvidia-smi --query-gpu=uuid,index,memory.used,utilization.gpu --format=csv
```

Choose an allocated GPU. In each `configs/sequence/*.json` you intend to run, replace
`task.gpu_device` with that GPU's UUID. The placeholder deliberately fails instead of choosing
someone else's GPU. Build/smoke the **sequence researcher VM** as above; it is separate from this
GPU evaluator image. The runner binds the evaluator's Docker content ID, upstream source and
model/data hashes before starting.

```sh
.venv/bin/python scripts/doctor.py --config configs/sequence/full.json
.venv/bin/python -m research_loop.cli run --config configs/sequence/full.json --output runs/sequence/full
.venv/bin/python -m research_loop.cli run --config configs/sequence/bo.json --output runs/sequence/bo
.venv/bin/python -m research_loop.cli run --config configs/sequence/pure-harness.json --output runs/sequence/pure-harness
for config in configs/sequence/official-*.json; do
  method=$(basename "$config" .json)
  .venv/bin/python -m research_loop.cli run --config "$config" --output "runs/sequence/$method" || break
done
# Supplementary stronger BO control:
.venv/bin/python -m research_loop.cli run --config configs/sequence/bo-grid.json --output runs/sequence/bo-grid
```

Each command has its own 320-evaluation budget; run methods serially on one assigned GPU. Full
and Pure Harness call the model API; BO and official methods do not. Add `--resume` only with
unchanged source/config/data. The common CLI is the only campaign launcher. Full/grid-fit runs
can additionally be reconstructed with `scripts/audit_comprehensive.py RUN --output AUDIT.json`
on their exact executed source. This audit does not apply to qNEI or native official methods.
Published measurements and embedded historical audits remain in `reports/sequence`.

To freeze source before a long run, `scripts/freeze_experiment.py DESTINATION` copies source and
links large local inputs. Run it with `PYTHONPATH=DESTINATION` from that destination because the
linked editable environment points at the original checkout. This is a same-machine experiment
snapshot, not a distributable installation. Do not edit a snapshot during its run.

## Graph coloring

The complete native method-directory task is migrated from the pinned source runtime,
including the upstream baseline/helpers, alternative starting solver, research skill,
synthetic interface test, public selfcheck and trusted conflict scorer. Algorithms may
change every Python source file; there is no fixed TabuCol parameter contract.

```sh
.venv/bin/python scripts/prepare_coloring.py
# Linux evaluator: separate from the Gondolin researcher image.
docker build -t research-coloring-evaluator:local tasks/coloring/resources/harness/image
.venv/bin/python scripts/doctor.py --config configs/coloring/full.json
.venv/bin/python -m research_loop.cli run --config configs/coloring/full.json --output runs/coloring/full --disable-token-limit --evaluation-workers 16
.venv/bin/python -m research_loop.cli run --config configs/coloring/pure-harness.json --output runs/coloring/pure-harness --disable-token-limit --evaluation-workers 16
```

Build the coloring Gondolin image using the common image instructions above before launching
Linux Pi. `configs/data/coloring.lock.json` pins the three required native data/anchor files at RSI-Exam
revision `66f54935eaa576e27dae446f74c2ce17875c14da`. Data stays under ignored `data/`.
Five public graphs enter guided workspaces with `selfcheck.py`; **all seven sealed graphs
are the iterative optimization set**, matching the requested original protocol. Their
aggregate scores are feedback. They are not an independent holdout; the `holdout` command
explicitly rejects this native protocol. Sealed graphs and anchor tables never enter Pi.

Each selected method runs in fresh per-graph containers with two cores, 12 GiB, no network,
read-only source/input, dropped capabilities and 45-second deadlines. Trusted host code
recounts conflicts and uses the exact upstream clipped floor/best-anchor formula, averaging
over all seven graphs and rounding the aggregate to six decimals. Invalid individual
outputs contribute zero; an entirely failed method or infrastructure failure consumes a
slot but cannot become a GP target. Containers are forcibly removed, including descendants.
The host never imports candidate code. Container startup is inside the conservative wall cap.

Both groups use DeepSeek Flash, thinking off, and seed 7. Equal sealed-evaluation budgets
do not equalize Pi/API or public-development compute. The campaigns may run concurrently
if the server has sufficient spare CPU and memory; GPUs are not used by this task.
The three Full Pi instances propose concurrently. `--evaluation-workers 16` evaluates up
to 16 selected methods concurrently inside a sealed batch; Pure Harness uses the same
evaluation concurrency. Each method still runs its seven graphs sequentially. Two groups
can therefore use up to 64 CPU cores and 384 GiB of combined evaluator memory limits.
Provide sufficient spare resources rather than changing each graph's resource cap. BO
receives the new observations only after the whole batch completes. Worker count persists
on resume; the same flag can explicitly change it while retaining the evaluation ledger.

After **both** campaigns complete, export only curated measurements and costs:

```sh
.venv/bin/python scripts/report_coloring.py --runs runs/coloring --output reports/coloring
# Render the checked-in measurements without datasets, containers or model calls:
.venv/bin/python scripts/report_coloring.py --output reports/coloring
```

The exporter rejects partial runs and verifies the 320-entry ledgers, shared starting
methods and resources, batch decisions, and valid-only GP training history before and
after every batch. It writes CSV tables, a report and PNG/PDF curves whose horizontal
axis counts charged sealed evaluations, including initialization and failures. Raw run
directories, model transcripts, candidate workspaces, data and credentials remain ignored.
To regenerate figures from an existing curated export, omit `--runs`.

The published run completed on 2026-10-17 (Asia/Shanghai): Full **0.713840**, Pure Harness
**0.417019**, each 320 valid evaluations and 20 batches. The [report](../reports/coloring/report.md)
retains costs and source amendments. The historical campaign started serially, disabled the
cumulative token threshold at Full 16 / Pure Harness 48 evaluations, and enabled parallel
scheduling at Full 32 / Pure Harness 65 evaluations. Those existing observations and sealed
decisions were retained. The commands above start fresh with the final concurrency settings;
they do not replay the historical maintenance transitions. Do not modify source or configs
while a run is active. Resume with the same command plus `--resume`, preserving its output
directory. A fresh replication follows the protocol but need not reproduce identical scores:
model responses, public selfchecks and solver progress under wall-time limits can vary.

The two run commands above execute sequentially. To run them simultaneously, use separate
terminals with the same checkout and the distinct output paths shown, after checking spare
CPU and memory. Keep `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and
`NUMEXPR_NUM_THREADS=1` in the host environment for the recorded GP execution setting.

`run --disable-token-limit` disables the cumulative model-token threshold and persists
that choice across resume, while retaining token accounting and all other limits.
The state and exported summary record the override. It does not change the per-response
output cap, evaluation budget or model-request/tool/time limits.

Full uses three persistent Pi instances; Pure Harness uses one, basic tools, and no project
instructions, skills, specialized tools or BO. It receives all score summaries plus exact
source for the measured best and two most recent successful methods; guided Pi can page
any measured method through its task tool. Both submit snapshotted `.tar` method archives
and use **320 sealed evaluations in 20 batches**: four initializations + twelve in batch one,
then nineteen batches of sixteen. The same four source methods initialize both runs. Public
selfchecks are development work, not sealed evaluator calls; their costs are in Pi traces.
One sealed evaluation covers seven graphs (up to 2,240 graph executions per campaign;
infrastructure failures can stop a charged evaluation before all seven execute).

BO selects from 48 admitted proposals using a frozen 256-dimensional signed AST source
representation and the shared fixed GP/qNEI selector. This source-only feature map is a documented course adaptation, not the original
runtime's model-based multi-view representation. No hidden labels, rationale text or runtime
outcomes enter features. Pure BO/offline sampling is explicitly a reference-engine seed
family; Pi can perform unrestricted source edits within the method contract.

`configs/coloring_local.json` uses macOS Seatbelt for an eight-evaluation development run.
Its evaluator forbids subprocess creation and cannot enforce Linux CPU/memory cgroups;
parallel candidate solvers require Linux Docker. The macOS Python/NumPy environment also
need not match the pinned evaluator image, so it is not the benchmark reproduction target.
`configs/coloring_offline.json` uses small synthetic graphs and no model calls, solely for
engineering smoke tests. New contract/source identities reject resume of old parameter runs.

See [source mapping](coloring-migration-manifest.json) and [completed comparison](../reports/coloring/report.md).

## Real WikiText training

```sh
.venv/bin/python scripts/prepare_wikitext.py
.venv/bin/python scripts/doctor.py --config configs/training_wikitext_local.json
.venv/bin/python -m research_loop.cli run --config configs/training_wikitext_local.json --output runs/training
.venv/bin/python -m research_loop.cli holdout --output runs/training
```

`configs/data/wikitext103.lock.json` pins the three real WikiText-103 Parquet files and their
SHA-256 checksums. Preparation extracts an 8 MiB training subset and keeps upstream validation/test
partitions distinct, with deduplication of long normalized paragraphs. It records selected rows,
byte offsets and hashes. No synthetic training corpus is used by this user-facing config.

The fixed CPU byte-GPT changes only learning rate, weight decay, warmup fraction and final LR ratio.
Each candidate trains, saves a checkpoint, then reloads a separate model for validation BPB.
The local config uses 3 Pi instances, 16 training evaluations, a 2-layer width-128 model, at most
1,000 steps / 30 seconds per training, and fixed 64 KiB evaluation prefixes. It is not the standard
full WikiText benchmark. Linux users must explicitly select Gondolin and build its training VM.

The optional CUDA backend preserves the fixed 8-layer trainer and independent scorer in
`tasks/training/reference`, selected by `configs/training_reference.json`. Prepare development
and holdout caches with `scripts/prepare_reference_wikitext.py --help`, then train its BPE tokenizer
using the preserved `tasks/training/reference/prepare.py`. Both caches must use identical tokenizer
bytes and distinct validation data under `data/shard_06542.parquet`.

```sh
docker build -f tasks/training/resources/evaluator/Dockerfile -t research-training-evaluator:0.1 .
python tasks/training/reference/prepare.py --help
```

Before offline CUDA evaluation, warm the image's `/opt/kernel-cache` with the trainer's pinned
flash-attention kernel (`e29f138fc363b396e5d2706c8a5f6fa7d36f41e0`) on a compatible GPU host.
Set an allocated GPU UUID and the prepared cache paths. Evaluation runs as the host UID/GID,
with networking disabled and writable JIT caches in `/tmp`. Missing kernel/cache inputs fail;
there is no CPU or synthetic fallback. This optional CUDA route is preserved but was not rerun
as part of the release cleanup. The short CPU path is exercised by the Pi integration tests.
