"""Shared records: identities exclude explanations, never include predicted scores."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


@dataclass(frozen=True)
class Candidate:
    payload: dict
    features: list[float]
    rationale: str = ""

    @property
    def id(self) -> str:
        return digest(self.payload)

    def record(self) -> dict:
        return {"id": self.id, **asdict(self)}


@dataclass
class Observation:
    candidate: dict
    status: str
    utility: float | None
    metrics: dict = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None

    def record(self) -> dict:
        return asdict(self)
