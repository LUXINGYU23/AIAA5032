"""Fixed-k solver configuration search, with independently recounted conflicts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..contracts import Candidate, digest


def validate_graph(g):
    n, k = g["n_vertices"], g["target_k"]
    if type(n) is not int or type(k) is not int or n < 2 or not 2 <= k <= n:
        raise ValueError("invalid graph size or fixed color budget")
    edges = g["edges"]
    if any(len(e) != 2 or any(type(v) is not int or not 0 <= v < n for v in e)
           or e[0] == e[1] for e in edges):
        raise ValueError("invalid edge")
    normalized = sorted({tuple(sorted(e)) for e in edges})
    if len(normalized) != len(edges):
        raise ValueError("duplicate edges")
    return {"n_vertices": n, "target_k": k, "edges": [list(e) for e in normalized]}


def make_graph(seed, n=60, k=4, probability=0.32):
    rng = np.random.default_rng(seed)
    groups = np.arange(n) % k
    rng.shuffle(groups)
    edges = [[i, j] for i in range(n) for j in range(i + 1, n)
             if groups[i] != groups[j] and rng.random() < probability]
    # The planted coloring is never exposed to the solver or researcher.
    return {"n_vertices": n, "target_k": k, "edges": edges}


def solve_graph(graph, params, seed, max_steps, seconds):
    started = time.monotonic()
    n, k = graph["n_vertices"], graph["target_k"]
    adjacency = [[] for _ in range(n)]
    for u, v in graph["edges"]:
        adjacency[u].append(v)
        adjacency[v].append(u)
    rng = np.random.default_rng(seed)
    colors = rng.integers(k, size=n)
    if params["initialization"] == "greedy":
        assigned = np.zeros(n, dtype=bool)
        for v in sorted(range(n), key=lambda v: -len(adjacency[v])):
            counts = np.bincount([colors[u] for u in adjacency[v] if assigned[u]], minlength=k)
            colors[v] = rng.choice(np.flatnonzero(counts == counts.min()))
            assigned[v] = True
    counts = np.zeros((n, k), dtype=int)
    for v in range(n):
        counts[v] = np.bincount(colors[adjacency[v]], minlength=k)
    conflicts = int(sum(counts[v, colors[v]] for v in range(n)) // 2)
    best, best_count = colors.copy(), conflicts
    tabu = np.zeros((n, k), dtype=int)
    last_improved = 0
    steps = 0

    def move(v, color):
        nonlocal conflicts
        old = colors[v]
        conflicts += int(counts[v, color] - counts[v, old])
        for u in adjacency[v]:
            counts[u, old] -= 1
            counts[u, color] += 1
        colors[v] = color
        return old

    for step in range(max_steps):
        if best_count == 0 or time.monotonic() - started >= seconds:
            break
        steps = step + 1
        active = np.flatnonzero(counts[np.arange(n), colors] > 0)
        delta = counts[active] - counts[active, colors[active], None]
        allowed = (tabu[active] <= step) | (conflicts + delta < best_count)
        allowed[np.arange(len(active)), colors[active]] = False
        scores = np.where(allowed, delta, n + 1)
        if np.any(allowed):
            choices = np.argwhere(scores == scores.min())
            row, color = choices[int(rng.integers(len(choices)))]
            v = int(active[row])
        else:
            v = int(rng.choice(active))
            color = int(rng.choice([c for c in range(k) if c != colors[v]]))
        old = move(v, int(color))
        tabu[v, old] = step + params["tenure"] + int(rng.integers(1, 6))
        if conflicts < best_count:
            best, best_count, last_improved = colors.copy(), conflicts, step
        if step - last_improved >= params["restart_after"]:
            for v in rng.choice(n, size=max(1, round(n * params["perturbation"])), replace=False):
                move(int(v), int(rng.integers(k)))
            tabu.fill(0)
            last_improved = step
            if conflicts < best_count:
                best, best_count = colors.copy(), conflicts
    return best.tolist(), steps


class ColoringTask:
    kernel = "rbf"
    bounds = {"tenure": (1, 30), "restart_after": (10, 200), "perturbation": (0.02, 0.5)}

    def __init__(self, config):
        self.config = config
        self.max_steps = int(config.get("max_steps", 180))
        self.seconds = float(config.get("seconds_per_graph", 2.0))
        if self.max_steps < 1 or self.seconds <= 0:
            raise ValueError("solver budgets must be positive")
        if config.get("graphs_path"):
            payload = json.loads(Path(config["graphs_path"]).read_text())
            self.graphs = [validate_graph(g) for g in payload["development"]]
            self.holdout = [validate_graph(g) for g in payload["holdout"]]
            self.data_kind = "external_graphs"
        else:
            self.graphs = [make_graph(i) for i in (11, 29, 47)]
            self.holdout = [make_graph(i) for i in (101, 131, 151)]
            self.data_kind = "generated_development_graphs"
        if not self.graphs or not self.holdout:
            raise ValueError("development and holdout graph sets must be nonempty")
        if {digest(g) for g in self.graphs} & {digest(g) for g in self.holdout}:
            raise ValueError("development and holdout graphs overlap")

    def identity(self):
        return {"kind": "coloring", "data_kind": self.data_kind,
                "development_sha256": digest(self.graphs), "holdout_sha256": digest(self.holdout),
                "config": self.config, "solver_version": 1}

    def describe(self):
        return {"objective": "minimize fixed-k monochromatic edges on development graphs",
                "evaluation_budget": {"max_steps": self.max_steps, "seconds_per_graph": self.seconds},
                "development_graphs": [{"vertices": g["n_vertices"], "colors": g["target_k"],
                                        "edges": len(g["edges"])} for g in self.graphs],
                "candidate": {**self.bounds, "initialization": ["random", "greedy"]},
                "features": "fixed normalized solver parameters and initialization one-hot",
                "note": "propose general solver configurations, never vertex-specific answers"}

    def admit(self, payload, rationale=""):
        if not isinstance(payload, dict) or set(payload) != {*self.bounds, "initialization"}:
            raise ValueError("solver candidate fields differ from the task schema")
        p = dict(payload)
        for key, (lo, hi) in self.bounds.items():
            value = p[key]
            if type(value) not in {int, float} or not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{key} outside [{lo}, {hi}]")
            if key != "perturbation":
                if int(value) != value:
                    raise ValueError(f"{key} must be an integer")
                p[key] = int(value)
            else:
                p[key] = round(float(value), 5)
        if p["initialization"] not in {"random", "greedy"}:
            raise ValueError("invalid initialization")
        x = [(p[key] - lo) / (hi - lo) for key, (lo, hi) in self.bounds.items()]
        x.extend([float(p["initialization"] == v) for v in ("random", "greedy")])
        return Candidate(p, x, rationale)

    def sample(self, rng, parent=None):
        p = {"tenure": int(rng.integers(1, 31)), "restart_after": int(rng.integers(10, 201)),
             "perturbation": round(float(rng.uniform(0.02, 0.5)), 5),
             "initialization": str(rng.choice(["random", "greedy"]))}
        if parent is not None:
            key = str(rng.choice(list(p)))
            p = {**parent, key: p[key]}
        return self.admit(p, "Controlled solver parameter variation")

    def initial(self, rng):
        return [self.admit({"tenure": t, "restart_after": r, "perturbation": p,
                            "initialization": init}, "Shared initialization")
                for t, r, p, init in [(7, 80, .1, "random"), (12, 40, .2, "greedy"),
                                      (3, 120, .05, "random"), (20, 60, .3, "greedy")]]

    def evaluate(self, candidate, workdir, *, holdout=False):
        graphs = self.holdout if holdout else self.graphs
        rows = []
        for index, g in enumerate(graphs):
            started = time.monotonic()
            colors, steps = solve_graph(g, candidate.payload, 20240618 + index,
                                       self.max_steps, self.seconds)
            if len(colors) != g["n_vertices"] or any(type(c) is not int or not 0 <= c < g["target_k"] for c in colors):
                raise ValueError("solver returned an invalid coloring")
            conflicts = sum(colors[u] == colors[v] for u, v in g["edges"])
            rows.append({"graph": index, "conflicts": conflicts, "edges": len(g["edges"]),
                         "seconds": time.monotonic() - started, "steps": steps,
                         "colors": colors})
        raw = sum(r["conflicts"] for r in rows)
        # Development utility is explicitly NOT the official benchmark's sealed score.
        utility = -float(np.mean([r["conflicts"] / max(r["edges"], 1) for r in rows]))
        return utility, {"total_conflicts": raw, "zero_conflict_fraction": sum(r["conflicts"] == 0 for r in rows) / len(rows),
                         "graphs": rows, "split": "holdout" if holdout else "development"}
