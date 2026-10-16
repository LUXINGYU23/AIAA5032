"""Offline container entrypoint for the task-owned official sequence oracle."""
import json
import sys
from pathlib import Path
from .tasks.sequence import SequenceTask


def main():
    protocol = sys.stdout
    sys.stdout = sys.stderr
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text())
    task = SequenceTask(request["config"])
    if "--serve" in sys.argv:
        for line in sys.stdin:
            item = json.loads(line)
            try:
                candidate = task.admit(item["payload"])
                workdir = (request_path.parent / item["trial"]).resolve()
                if not workdir.is_relative_to(request_path.parent.resolve()):
                    raise ValueError("trial directory escaped output")
                utility, metrics = task.evaluate(candidate, workdir)
                result = {"candidate_id": candidate.id, "utility": utility, "metrics": metrics}
                (workdir / "metrics.json").write_text(json.dumps(result))
            except Exception as exc:
                result = {"error": f"{type(exc).__name__}: {exc}"}
            protocol.write(json.dumps(result) + "\n"); protocol.flush()
        return
    candidate = task.admit(request["payload"])
    utility, metrics = task.evaluate(candidate, request_path.parent)
    (request_path.parent / "metrics.json").write_text(json.dumps({"utility": utility, "metrics": metrics}))


if __name__ == "__main__":
    main()
