"""Pi proposals and explicit offline sampling; neither can call the evaluator."""
from __future__ import annotations

import os


class ProposalError(RuntimeError):
    pass


def load_env(path=".env"):
    from pathlib import Path
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class ResearchAgent:
    role = "research_agent"

    def __init__(self, config, task, state, save, output):
        self.config, self.task, self.state, self.save = config, task, state, save
        self.output = output

    def propose(self, count, rng, excluded):
        backend = self.config.get("backend", "heuristic")
        if backend == "heuristic":
            valid = [o for o in self.state["observations"] if o["status"] == "ok"]
            best = max(valid, key=lambda o: o["utility"])["candidate"]["payload"] if valid else None
            return self._sample(count, rng, excluded, best)
        if backend != "pi":
            raise ValueError("research agents must use backend=pi; heuristic is for offline tests")
        from .pi_agent import PiResearchAgent
        from .harness.client import HarnessError
        if not hasattr(self, "worker"):
            self.worker = PiResearchAgent(self.config, self.task, self.state, self.save, self.output)
        try:
            return self.worker.propose(count, excluded)
        except HarnessError as exc:
            raise ProposalError(str(exc)) from exc

    def close(self):
        if hasattr(self, "worker"):
            self.worker.close()

    def _sample(self, count, rng, excluded, best=None, *, incumbent_only=False, wide_probability=0.):
        accepted = []
        seen = set(excluded)
        for i in range(count * 100):
            candidate = self.task.sample(rng, best if best is not None and (incumbent_only or i % 2) else None)
            if best is not None and wide_probability and rng.random() < wide_probability:
                # A wider random walk on the same legal domain gives full support,
                # while every proposal still originates at the measured incumbent.
                for _ in range(int(rng.integers(1, max(2, len(candidate.features) + 1)))):
                    candidate = self.task.sample(rng, candidate.payload)
            if candidate.id not in seen:
                accepted.append(candidate)
                seen.add(candidate.id)
            if len(accepted) == count:
                return accepted
        raise ProposalError("candidate search space exhausted")
