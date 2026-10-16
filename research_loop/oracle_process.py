"""Offline single-GPU oracle process; JSON transport never owns evaluation budget."""
import json
import os
from pathlib import Path
import select
import subprocess
import time

from .contracts import digest


class OracleProcess:
    def __init__(self, task, output, *, mode="serve", extra=None):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.name = "research-oracle-" + digest(str(self.output))[:20]
        config = {k: v for k, v in task.config.items() if k not in {"evaluator_image", "persistent_evaluator"}}
        for key in ("prepared_dir", "source_dir"):
            config[key] = str(Path(config[key]).resolve())
        (self.output / "oracle-boot.json").write_text(json.dumps({"config": config, **(extra or {})}))
        project = Path(__file__).resolve().parents[1]
        command = ["docker", "run", "--rm", "-i", "--name", self.name, "--network", "none", "--read-only",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--tmpfs", "/tmp:rw,exec,size=8g", "--entrypoint", "python", "-e", "HOME=/tmp",
                   "-e", "PYTHONPATH=/project", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HF_HUB_OFFLINE=1",
                   "-e", "OMP_NUM_THREADS=4", "-w", "/tmp",
                   "-v", f"{project / 'research_loop'}:/project/research_loop:ro",
                   "-v", f"{task.artifact}:{task.artifact}:ro", "-v", f"{self.output}:/result:rw"]
        for key in ("prepared_dir", "source_dir"):
            command += ["-v", f"{config[key]}:{config[key]}:ro"]
        if config.get("device") == "cuda":
            command += ["--gpus", "device=" + config["gpu_device"], "-e", "CUDA_VISIBLE_DEVICES=0"]
        else:
            command += ["-e", "CUDA_VISIBLE_DEVICES="]
        module = "research_loop.reference_worker" if mode == "reference" else "research_loop.sequence_worker"
        command += [task.image_id, "-u", "-m", module, "/result/oracle-boot.json"]
        if mode == "serve":
            command += ["--serve"]
        self.log = (self.output / "oracle-process.log").open("ab")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.buffer = b""
        self.timeout = config.get("process_timeout", 600)

    def send(self, message):
        self.process.stdin.write((json.dumps(message) + "\n").encode())
        self.process.stdin.flush()

    def receive(self):
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError("oracle response timeout; see oracle-process.log")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("oracle process exited; see oracle-process.log")
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def evaluate(self, candidate, workdir):
        trial = str(Path(workdir).resolve().relative_to(self.output))
        self.send({"payload": candidate.payload, "trial": trial})
        result = self.receive()
        if result.get("error"):
            raise RuntimeError(result["error"])
        if result.get("candidate_id") != candidate.id:
            raise ValueError("oracle result candidate identity mismatch")
        return float(result["utility"]), result["metrics"]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=20)
                self.process.wait(timeout=10)
        self.log.close()
