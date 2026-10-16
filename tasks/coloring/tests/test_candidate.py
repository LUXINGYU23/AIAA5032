"""Valid fixed-k coloring output; conflicts are allowed and are not scored here."""

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path


class CandidateInterfaceTest(unittest.TestCase):
    def test_synthetic_graph_batch(self):
        directory = Path(os.environ["RESEARCH_CANDIDATE_DIR"])
        sys.path.insert(0, str(directory))
        spec = importlib.util.spec_from_file_location("submitted_solver", directory / "solver.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        instances = []
        for n, k in ((6, 3), (12, 2)):
            edges = [(i, (i + 1) % n) for i in range(n)]
            instances.append({"name": f"synthetic-{n}", "n_vertices": n,
                              "n_edges": len(edges), "edges": edges, "target_k": k,
                              "ref_max_iters": 20})
        result = module.solve({"instances": instances})
        rows = result.get("colorings", result.get("assignments"))
        self.assertEqual(len(rows), len(instances))
        for row, instance in zip(rows, instances):
            colors = row["colors"] if isinstance(row, dict) else row
            self.assertEqual(len(colors), instance["n_vertices"])
            self.assertTrue(all(type(color) is int and 0 <= color < instance["target_k"]
                                for color in colors))
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
