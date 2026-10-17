"""Fixed architecture byte-level GPT training with checkpoint-only readout."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..contracts import Candidate
from ..contracts import file_digest


class TrainingTask:
    kernel = "rbf"
    bounds = {"learning_rate": (1e-5, 1e-2), "weight_decay": (0., .3),
              "warmup_fraction": (0., .3), "final_lr_ratio": (.05, 1.)}

    def __init__(self, config):
        self.config = dict(config)
        self.paths = {split: Path(config[f"{split}_path"]).resolve() for split in ("train", "validation", "holdout")}
        self.hashes = {k: file_digest(v) for k, v in self.paths.items()}
        if len(set(self.hashes.values())) != 3:
            raise ValueError("training, validation and holdout data must be distinct")
        block = config.get("block_size", 32)
        if any(p.stat().st_size < block + 2 for p in self.paths.values()):
            raise ValueError("data split too short for context length")
        if config.get("train_seconds", 10) <= 0 or config.get("max_steps", 100) < 1:
            raise ValueError("training budgets must be positive")

    def identity(self):
        return {"kind": "training", "config": self.config, "data_sha256": self.hashes,
                "architecture": "fixed_byte_gpt_v1"}

    def describe(self):
        defaults = {"width": 64, "heads": 4, "layers": 2, "block_size": 32,
                    "batch_size": 8, "max_steps": 100, "train_seconds": 10,
                    "eval_bytes": 4096, "training_seed": 123, "device": "cpu"}
        return {"objective": "minimize validation bits per byte under a fixed training budget",
                "candidate": self.bounds, "fixed_architecture": True,
                "dataset": self.config.get("dataset_label", "configured fixed corpus"),
                "fixed_protocol": {k: self.config.get(k, v) for k, v in defaults.items()},
                "scoring": "reload checkpoint; score the fixed validation prefix; holdout is excluded from search",
                "rule": "only four optimizer and learning-rate schedule parameters may change"}

    def admit(self, payload, rationale=""):
        if not isinstance(payload, dict) or set(payload) != set(self.bounds):
            raise ValueError("training candidate fields differ from schema")
        p, features = {}, []
        for key, (lo, hi) in self.bounds.items():
            value = payload[key]
            if type(value) not in {float, int} or not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{key} outside [{lo}, {hi}]")
            p[key] = float(value)
            features.append(float((np.log(value) - np.log(lo)) / (np.log(hi) - np.log(lo)))
                            if key == "learning_rate" else (value - lo) / (hi - lo))
        return Candidate(p, features, rationale)

    def sample(self, rng, parent=None):
        p = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if k == "learning_rate"
             else float(rng.uniform(lo, hi)) for k, (lo, hi) in self.bounds.items()}
        if parent is not None:
            key = str(rng.choice(list(p)))
            p = {**parent, key: p[key]}
        return self.admit(p, "Controlled optimizer or schedule change")

    def initial(self, rng):
        return [self.admit({"learning_rate": lr, "weight_decay": wd,
                            "warmup_fraction": warm, "final_lr_ratio": final}, "Shared initialization")
                for lr, wd, warm, final in [(1e-3, .1, .1, .1), (3e-4, .1, .1, .1),
                                             (3e-3, .05, .05, .2), (1e-4, .2, .2, .5)]]

    def evaluate(self, candidate, workdir, *, holdout=False):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        spec = {"config": {**self.config, **{f"{k}_path": str(v) for k, v in self.paths.items()}},
                "parameters": candidate.payload, "holdout": holdout}
        request = workdir / ("holdout-request.json" if holdout else "request.json")
        request.write_text(json.dumps(spec))
        # The child performs actual training; timeouts and OOMs become failed trials.
        result = subprocess.run([sys.executable, "-m", "research_loop.training_worker", str(request)],
                                capture_output=True, text=True,
                                timeout=self.config.get("process_timeout", 120))
        (workdir / ("holdout-worker.log" if holdout else "worker.log")).write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"training worker failed (exit {result.returncode}); see worker.log")
        metrics = json.loads((workdir / ("holdout-metrics.json" if holdout else "metrics.json")).read_text())
        return -float(metrics["bpb"]), metrics
