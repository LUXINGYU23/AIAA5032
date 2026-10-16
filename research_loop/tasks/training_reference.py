"""Original CUDA trainer and independent checkpoint scorer, in an evaluator container."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from ..contracts import digest
from .sequence import file_sha256
from .training import TrainingTask


def render_trainer(source, parameters):
    """Only replace four scalar assignments; never accept executable candidate code."""
    mapping = {"learning_rate": "MATRIX_LR", "weight_decay": "WEIGHT_DECAY",
               "warmup_fraction": "WARMUP_RATIO", "final_lr_ratio": "FINAL_LR_FRAC"}
    for key, name in mapping.items():
        source, count = re.subn(rf"^{name}\s*=\s*[^\n]+", f"{name} = {parameters[key]!r}",
                                source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"reference trainer must have exactly one {name} assignment")
    return source


class ReferenceTrainingTask(TrainingTask):
    bounds = {"learning_rate": (.005, .1), "weight_decay": (0., .3),
              "warmup_fraction": (0., .3), "final_lr_ratio": (0., 1.)}

    def __init__(self, config):
        self.config = dict(config)
        self.gpu_device = config.get("gpu_device", "")
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", self.gpu_device):
            raise ValueError("reference_cuda requires one explicit gpu_device UUID")
        self.reference = Path(__file__).resolve().parents[2] / "tasks/training/reference"
        self.cache = Path(config["cache_dir"]).resolve()
        self.holdout_cache = Path(config["holdout_cache_dir"]).resolve()
        self.hashes = {}
        for label, root in (("development", self.cache), ("holdout", self.holdout_cache)):
            files = sorted(p for p in root.rglob("*") if p.is_file())
            if not files or not (root / "data/shard_06542.parquet").is_file():
                raise ValueError(f"{label} cache needs prepared data/shard_06542.parquet and tokenizer")
            self.hashes[label] = {str(p.relative_to(root)): file_sha256(p) for p in files}
        if self.hashes["development"]["data/shard_06542.parquet"] in self.hashes["holdout"].values():
            raise ValueError("holdout validation shard must differ from every development shard")
        dev_shards = {v for k, v in self.hashes["development"].items() if k.startswith("data/")}
        if self.hashes["holdout"]["data/shard_06542.parquet"] in dev_shards:
            raise ValueError("holdout data leaks into training")
        for name, value in self.hashes["development"].items():
            if name.startswith("tokenizer/") and self.hashes["holdout"].get(name) != value:
                raise ValueError("holdout must use the same tokenizer")
        image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}",
                                         config["evaluator_image"]], text=True).strip()
        self.image_id = image

    def identity(self):
        return {"kind": "training", "backend": "reference_cuda", "config": self.config,
                "data_sha256": self.hashes, "image_id": self.image_id,
                "reference_sha256": {p.name: file_sha256(p) for p in self.reference.glob("*.py")},
                "architecture": "fixed_reference_gpt_depth8"}

    def describe(self):
        return {**super().describe(), "backend": "reference_cuda", "train_seconds": 300,
                "fixed_protocol": {"layers": 8, "width": 512, "heads": 4, "training_seed": 42,
                                   "block_size": 2048, "vocab_size": 8192, "device_batch_size": 128,
                                   "batch_tokens": 524288, "train_seconds": 300,
                                   "eval_tokens": 20971520, "device": "cuda"},
                "scoring": "reload checkpoint; score fixed validation token stream; holdout excluded from search",
                "learning_rate_definition": "Muon MATRIX_LR; other optimizer constants and architecture stay fixed"}

    def initial(self, rng):
        return [self.admit(dict(zip(self.bounds, values)), "Shared reference initialization")
                for values in [(.04, .2, 0., 0.), (.02, .2, .1, .1),
                               (.06, .1, .05, .2), (.01, .1, .2, .5)]]

    def evaluate(self, candidate, workdir, *, holdout=False):
        workdir = Path(workdir).resolve()
        source = workdir / "source"
        source.mkdir(parents=True, exist_ok=True)
        for name in ("prepare.py", "score.py"):
            shutil.copyfile(self.reference / name, source / name)
        (source / "real_train.py").write_text(render_trainer(
            (self.reference / "real_train.py").read_text(), candidate.payload))
        cache = self.holdout_cache if holdout else self.cache
        common = ["docker", "run", "--rm", "--gpus", f"device={self.gpu_device}", "--network", "none",
                  "--user", f"{os.getuid()}:{os.getgid()}",
                  "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
                  "--shm-size", "2g", "--tmpfs", "/tmp:rw,exec,size=8g",
                  "-e", "AUTORESEARCH_CACHE_DIR=/data", "-e", "HF_HUB_OFFLINE=1",
                  "-e", "HF_HOME=/opt/kernel-cache", "-e", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
                  "-e", "TRITON_CACHE_DIR=/tmp/triton", "-e", "HOME=/tmp",
                  "-e", "PYTHONDONTWRITEBYTECODE=1",
                  "-v", f"{source}:/work:ro", "-v", f"{workdir}:/result:rw",
                  "-v", f"{cache}:/data:ro", "-w", "/work", self.image_id]
        for stage in (["score"] if holdout else ["real_train", "score"]):
            name = "holdout-score" if holdout else stage
            # Named containers are removed on host timeout as well as successful exit.
            container = "research-eval-" + digest({"path": str(workdir), "stage": name})[:20]
            command = common[:2] + ["--name", container] + common[2:] + ["python", f"{stage}.py"]
            try:
                result = subprocess.run(command, capture_output=True, text=True,
                                        timeout=self.config.get("process_timeout", 1800))
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", container], capture_output=True)
                raise
            (workdir / f"{name}.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(f"reference {stage} failed; see {name}.log")
        rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"checkpointSha256"')]
        if len(rows) != 1:
            raise ValueError("independent scorer did not emit exactly one result")
        metrics = {**rows[0], "bpb": rows[0]["val_bpb"], "backend": "reference_cuda",
                   "split": "holdout" if holdout else "validation"}
        (workdir / ("holdout-metrics.json" if holdout else "metrics.json")).write_text(json.dumps(metrics, indent=2))
        return -float(metrics["bpb"]), metrics
