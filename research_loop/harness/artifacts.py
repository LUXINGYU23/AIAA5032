"""Publish immutable bytes with an exclusive, content-addressed name."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from research_loop.harness.records import ArtifactRef


class ArtifactPersistenceError(OSError):
    """A content-addressed artifact could not be published."""


class ArtifactWriter:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    def write_bytes(self, data: bytes, *, format: str) -> ArtifactRef:
        if not format or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in format):
            raise ValueError("invalid artifact format")
        digest = hashlib.sha256(data).hexdigest()
        target = self.root / digest[:2] / f"{digest}.{format}"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".partial-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                self._verify_path(target, digest, len(data))
            self._sync_directory(target.parent)
            return ArtifactRef(digest, format, len(data), target.as_uri())
        except Exception as exc:
            raise ArtifactPersistenceError(f"could not publish artifact {digest}") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def write_json(self, value: Any) -> ArtifactRef:
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
        return self.write_bytes(data, format="json")

    @staticmethod
    def _verify_path(path: Path, digest: str, size: int) -> None:
        data = path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ArtifactPersistenceError("existing artifact path has different content")

    @staticmethod
    def _sync_directory(path: Path) -> None:
        if os.name == "nt":
            return
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
