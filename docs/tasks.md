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

```sh
.venv/bin/python scripts/prepare_coloring.py
.venv/bin/python -m research_loop.cli run --config configs/coloring_local.json --output runs/coloring
.venv/bin/python -m research_loop.cli holdout --output runs/coloring
```

The downloader verifies public RSI-Exam revision `66f54935eaa576e27dae446f74c2ce17875c14da`.
Development uses pub0–pub2, local holdout pub3–pub4. All five are public; this is not the official
hidden benchmark. Candidates tune tenure, restart interval, perturbation and initialization of a
fixed TabuCol solver. Every coloring is independently checked for legal colors and edge conflicts.
Utility is negative mean conflict fraction under fixed time/step limits.

Linux comparison configs `configs/coloring/full.json` and `pure-harness.json` use 3 guided Pi versus
1 Pure Harness, with four initializations plus twenty sequential evaluations (24 total). They are
separate from the 320-score DNA protocol. `configs/coloring_offline.json` is a small generated-graph,
heuristic engineering smoke test only. Change `agent.num_agents` in a new config to vary instances.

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
