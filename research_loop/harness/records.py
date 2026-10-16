"""Small, dependency-free references shared by runtime components."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArtifactRef:
    sha256: str
    format: str
    size_bytes: int
    uri: str

    def __post_init__(self) -> None:
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("artifact sha256 must be lowercase hexadecimal")
        if not self.format or self.size_bytes < 0 or not self.uri:
            raise ValueError("artifact reference is incomplete")
