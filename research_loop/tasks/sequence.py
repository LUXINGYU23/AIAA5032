"""Start-relative DNA patches, editable-mask features and official energy scoring."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..contracts import Candidate, digest

BENCHMARK_REVISION = "a6d8b040a4fa80b18266ee5416c904d01f842428"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class SequenceTask:
    kernel = "hamming"

    def __init__(self, config):
        self.config, self.model = config, None
        self.oracle = config.get("oracle", "official")
        if self.oracle == "demo":
            self.start = "ACGT" * 16
            self.positions = list(range(24, 40))
            self.case = "synthetic_sequence_demo"
            self.manifest = {}
        elif self.oracle == "official":
            root = Path(config["prepared_dir"]).resolve()
            m = json.loads((root / "prepared_manifest.json").read_text())
            self.manifest = m
            if m["benchmark_source"]["revision"] != BENCHMARK_REVISION:
                raise ValueError("unsupported benchmark revision")
            self.case = m["case_id"]
            if self.case.startswith("enformer") and m["model_init_args"].get("run_sanity_checks") is not False:
                raise ValueError("Enformer constructor sanity forwards must be disabled in the prepared manifest")
            if self.case not in {"enformer_muscle_not_liver", "malinois_k562"}:
                raise ValueError("only the two proposal cases are supported")

            def load(field):
                info = m[field]
                path = root / info["path"]
                if file_sha256(path) != info.get("file_sha256", info.get("sha256")):
                    raise ValueError(f"{field} artifact digest mismatch")
                return json.loads(path.read_text())

            index = config.get("start_index", 0)
            starts, positions = load("start_set"), load("editable_positions")
            if type(index) is not int or not 0 <= index < len(starts):
                raise ValueError("invalid paired start index")
            self.start = starts[index]
            self.positions = positions[index] if isinstance(positions[0], list) else positions
            info = m["model_artifact"]
            self.artifact = (root / info["path"]).resolve()
            if file_sha256(self.artifact) != info.get("file_sha256", info.get("sha256")):
                raise ValueError("model artifact digest mismatch")
            expected = (196608, 256) if self.case.startswith("enformer") else (200, 200)
            if (len(self.start), len(self.positions)) != expected:
                raise ValueError("sequence length or editable mask differs from official case")
        else:
            raise ValueError("oracle must be official or demo")
        self.image_id = None
        if config.get("evaluator_image"):
            if self.oracle != "official":
                raise ValueError("container evaluator requires the official oracle")
            if config.get("device", "cuda") not in {"cpu", "cuda"}:
                raise ValueError("official container device must be cpu or cuda")
            if self.case.startswith("enformer") and config.get("device", "cuda") == "cuda" and not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", config.get("gpu_device", "")):
                raise ValueError("Enformer container requires one gpu_device UUID")
            self.image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}",
                                                     config["evaluator_image"]], text=True).strip()
        if not set(self.start) <= set("ACGT") or not self.positions:
            raise ValueError("invalid DNA context")
        if any(type(i) is not int or not 0 <= i < len(self.start) for i in self.positions):
            raise ValueError("invalid editable position")
        if len(set(self.positions)) != len(self.positions):
            raise ValueError("duplicate editable positions")
        self.positions = sorted(self.positions)

    def identity(self):
        return {"kind": "sequence", "config": self.config, "case": self.case,
                "start_sha256": digest(self.start), "positions": self.positions,
                "manifest_sha256": digest(self.manifest), "evaluator_image_id": self.image_id}

    def describe(self):
        return {"objective": "maximize negative official energy", "case": self.case,
                "candidate": {"mutations": [{"position": "zero-based editable index", "base": "A/C/G/T"}]},
                "editable_bases": {str(i): self.start[i] for i in self.positions},
                "context": [{"position": i, "sequence": self.start[max(0, i-8):i+9]} for i in self.positions],
                "rule": "patches are relative to the paired start, not the previous candidate"}

    def admit(self, payload, rationale=""):
        if not isinstance(payload, dict) or set(payload) != {"mutations"} or not isinstance(payload["mutations"], list):
            raise ValueError("expected mutations array")
        changes = {}
        for m in payload["mutations"]:
            if not isinstance(m, dict) or set(m) != {"position", "base"}:
                raise ValueError("expected position and base")
            p, b = m["position"], m["base"]
            if type(p) is not int or p not in self.positions or p in changes:
                raise ValueError("noneditable or duplicate position")
            if b not in ("A", "C", "G", "T") or b == self.start[p]:
                raise ValueError("invalid or unchanged base")
            changes[p] = b
        normalized = {"mutations": [{"position": p, "base": b} for p, b in sorted(changes.items())]}
        features = [float("ACGT".index(changes.get(i, self.start[i]))) for i in self.positions]
        return Candidate(normalized, features, rationale)

    def sample(self, rng, parent=None):
        changes = {m["position"]: m["base"] for m in (parent or {"mutations": []})["mutations"]}
        for position in rng.choice(self.positions, size=int(rng.integers(1, min(5, len(self.positions)) + 1)), replace=False):
            p = int(position)
            base = str(rng.choice(list("ACGT")))
            if base == self.start[p]:
                changes.pop(p, None)
            else:
                changes[p] = base
        return self.admit({"mutations": [{"position": p, "base": b} for p, b in changes.items()]},
                          "Test a local sequence edit hypothesis")

    def initial(self, rng):
        rows = [self.admit({"mutations": []}, "Paired start")]
        while len(rows) < 4:
            candidate = self.sample(rng)
            if candidate.id not in {c.id for c in rows}:
                rows.append(candidate)
        return rows

    def _load_model(self):
        source = Path(self.config["source_dir"]).resolve()
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != BENCHMARK_REVISION:
            raise ValueError("official source revision mismatch")
        if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError("official source has tracked modifications")
        sys.path.insert(0, str(source))

        def module(name):
            mod = importlib.import_module(name)
            if not Path(mod.__file__).resolve().is_relative_to(source):
                raise ValueError("official module loaded outside pinned checkout")
            return mod

        import torch
        args = self.manifest["model_init_args"]
        if self.case == "malinois_k562":
            if torch.cuda.is_available():
                raise ValueError("Malinois requires CPU; set CUDA_VISIBLE_DEVICES empty")
            self.model = module("nucleobench.models.malinois.model_def").Malinois(
                model_artifact=str(self.artifact), **args)
        else:
            from grelu.lightning import LightningModel
            device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
            with torch.no_grad():
                checkpoint = LightningModel.load_from_checkpoint(str(self.artifact), map_location=device)
                self.model = module("nucleobench.models.grelu.enformer.model_def").Enformer(
                    override_model=checkpoint, **args)

    def evaluate(self, candidate, workdir, *, holdout=False):
        if holdout:
            raise ValueError("sequence generalization requires separate paired-start campaigns")
        if self.image_id:
            if self.config.get("persistent_evaluator"):
                from ..oracle_process import OracleProcess
                if not hasattr(self, "process"):
                    self.process = OracleProcess(self, Path(workdir).resolve().parents[1])
                return self.process.evaluate(candidate, workdir)
            return self._evaluate_container(candidate, workdir)
        sequence = list(self.start)
        for m in candidate.payload["mutations"]:
            sequence[m["position"]] = m["base"]
        sequence = "".join(sequence)
        if self.oracle == "demo":
            # Only for engineering tests; never presented as biological evidence.
            target = "TGCA" * 4
            energy = float(sum(sequence[p] != target[i] for i, p in enumerate(self.positions)))
        else:
            if self.model is None:
                self._load_model()
            import torch
            with torch.inference_mode():
                raw = np.asarray(self.model([sequence]), dtype=float)
            if raw.shape != (1,) or not np.isfinite(raw).all():
                raise ValueError("oracle must return one finite energy")
            energy = float(raw[0])
        return -energy, {"energy": energy, "oracle": self.oracle,
                         "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                         "mutations": len(candidate.payload["mutations"]),
                         "gc_fraction": (sequence.count("G") + sequence.count("C")) / len(sequence)}

    def candidate_from_sequence(self, sequence):
        if len(sequence) != len(self.start) or not set(sequence) <= set("ACGT"):
            raise ValueError("invalid full sequence")
        indices = np.flatnonzero(np.frombuffer(sequence.encode(), dtype='S1') != np.frombuffer(self.start.encode(), dtype='S1'))
        return self.admit({"mutations": [{"position": int(i), "base": sequence[i]} for i in indices]})

    def close(self):
        if hasattr(self, "process"):
            self.process.close()

    def _evaluate_container(self, candidate, workdir):
        """Run this same official adapter in the pinned dependency image, offline."""
        workdir = Path(workdir).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        config = {k: v for k, v in self.config.items() if k != "evaluator_image"}
        config.update({k: str(Path(config[k]).resolve()) for k in ("prepared_dir", "source_dir")})
        (workdir / "request.json").write_text(json.dumps({"config": config, "payload": candidate.payload}))
        project = Path(__file__).resolve().parents[2]
        name = "research-sequence-" + digest(str(workdir))[:20]
        command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--tmpfs", "/tmp:rw,exec,size=8g", "--entrypoint", "python",
                   "-e", "HOME=/tmp", "-e", "PYTHONPATH=/project", "-e", "PYTHONDONTWRITEBYTECODE=1",
                   "-e", "HF_HUB_OFFLINE=1", "-e", "OMP_NUM_THREADS=4", "-w", "/tmp",
                   "-v", f"{project / 'research_loop'}:/project/research_loop:ro",
                   "-v", f"{self.artifact}:{self.artifact}:ro",
                   "-v", f"{workdir}:/result:rw"]
        for key in ("prepared_dir", "source_dir"):
            command += ["-v", f"{config[key]}:{config[key]}:ro"]
        if self.case.startswith("enformer") and config.get("device", "cuda") == "cuda":
            command += ["--gpus", "device=" + config["gpu_device"], "-e", "CUDA_VISIBLE_DEVICES=0"]
        else:
            command += ["-e", "CUDA_VISIBLE_DEVICES="]
        command += [self.image_id, "-m", "research_loop.sequence_worker", "/result/request.json"]
        try:
            result = subprocess.run(command, text=True, capture_output=True,
                                    timeout=config.get("process_timeout", 600))
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            raise
        (workdir / "oracle.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError("official sequence oracle failed; see oracle.log")
        scored = json.loads((workdir / "metrics.json").read_text())
        if not np.isfinite(scored["utility"]) or scored["metrics"]["oracle"] != "official":
            raise ValueError("invalid official oracle result")
        return float(scored["utility"]), scored["metrics"]
