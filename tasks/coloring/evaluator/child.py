"""Untrusted child. Only this process imports a submitted method."""
import importlib.util
import json
import sys
from pathlib import Path

def _colors_of(entry):
    return entry.get("colors") if isinstance(entry, dict) else entry

def run_one(submission_dir: str, one_json: str, out_json: str) -> int:
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    solver_path = Path(submission_dir) / "solver.py"
    if not solver_path.exists():
        print(f"missing solver.py under {submission_dir}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(submission_dir))
    spec = importlib.util.spec_from_file_location("submitted_solver", str(solver_path))
    if spec is None or spec.loader is None:
        print(f"cannot import {solver_path}", file=sys.stderr)
        return 2
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so a submission that uses multiprocessing can pickle its own
    # module-level worker functions (pickle re-imports them by module name). Without this,
    # any parallel solver dies with "Can't pickle ...: import of module 'submitted_solver'
    # failed" even though it runs fine under selfcheck (which imports it as `solver`).
    sys.modules["submitted_solver"] = mod
    spec.loader.exec_module(mod)  # top-level submission code runs HERE (untrusted)
    if not hasattr(mod, "solve"):
        print("solver.py must define solve(data)", file=sys.stderr)
        return 2

    data = json.loads(Path(one_json).read_text())
    decision = mod.solve(data)
    seq = decision.get("colorings") if isinstance(decision, dict) else None
    if seq is None and isinstance(decision, dict):
        seq = decision.get("assignments")
    colors = _colors_of(seq[0]) if isinstance(seq, list) and seq else []
    if not isinstance(colors, list):
        colors = []
    json.dumps(colors)  # must be JSON-serializable
    Path(out_json).write_text(json.dumps({"colors": colors}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_one(*sys.argv[1:]))
