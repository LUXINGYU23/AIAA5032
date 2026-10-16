"""Freeze the source checkout and task assets without hashing data, secrets or outputs."""
from pathlib import Path
from .contracts import digest
from .tasks.sequence import file_sha256


def source_identity():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for directory in ("research_loop", "harnesses/pi/src", "tasks"):
        paths.extend(p for p in (root / directory).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    paths.extend(root / p for p in ("harnesses/pi/package.json", "harnesses/pi/pnpm-lock.yaml", "pyproject.toml"))
    manifest = {str(p.relative_to(root)): file_sha256(p) for p in sorted(paths)}
    return {"sha256": digest(manifest), "files": manifest}
