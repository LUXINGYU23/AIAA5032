"""Exact GP with a frozen-per-round posterior and preregistered fitting rules.

Hamming covariance and Cholesky prediction are adapted from the sequence
posterior implementation credited in THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import numpy as np


class GaussianProcess:
    def __init__(self, kernel="rbf", length_scale=0.3, noise=0.01, beta=2.0, fit_mode="fixed",
                 length_scale_grid=(.02,.05,.1,.2,.4), max_observations=256, best_observations=64):
        if kernel not in {"rbf", "hamming"}:
            raise ValueError("kernel must be rbf or hamming")
        if not all(np.isfinite(v) and v > 0 for v in (length_scale, noise)):
            raise ValueError("length_scale and noise must be finite and positive")
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        self.kernel, self.length_scale, self.noise, self.beta = kernel, length_scale, noise, beta
        if fit_mode not in {'fixed', 'grid_mll'}:
            raise ValueError('unknown GP fitting mode')
        if not length_scale_grid or any(not np.isfinite(v) or v <= 0 for v in length_scale_grid):
            raise ValueError('length scale grid must be finite and positive')
        if type(max_observations) is not int or type(best_observations) is not int or not 0 <= best_observations < max_observations:
            raise ValueError('require 0 <= best_observations < max_observations')
        self.fit_mode, self.length_scale_grid = fit_mode, tuple(length_scale_grid)
        self.max_observations, self.best_observations = max_observations, best_observations
        self.fit_diagnostics = []
        self.center, self.scale = 0.0, 1.0
        self.x = None
        self.training_ids = []

    def covariance(self, a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
            raise ValueError("kernel expects two matrices of equal feature width")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("features must be finite")
        if self.kernel == "hamming":
            return np.exp(-np.mean(a[:, None] != b[None, :], axis=2) / self.length_scale)
        distance = np.sum((a[:, None] - b[None, :]) ** 2, axis=2)
        return np.exp(-0.5 * distance / self.length_scale ** 2)

    def freeze_scaling(self, initial):
        values = np.asarray([o["utility"] for o in initial if o["status"] == "ok"], float)
        if not len(values):
            raise ValueError("initialization has no valid observations")
        self.center = float(values.mean())
        self.scale = max(float(values.std()), 0.1)

    def fit(self, observations):
        valid = [o for o in observations if o["status"] == "ok"]
        if self.fit_mode == 'grid_mll':
            # Latest record per identity, then best + recent, in chronological order.
            latest = {o['candidate']['id']:i for i,o in enumerate(valid)}
            valid = [o for i,o in enumerate(valid) if latest[o['candidate']['id']] == i]
            if len(valid) > self.max_observations:
                best = sorted(range(len(valid)), key=lambda i:(-valid[i]['utility'],valid[i]['candidate']['id']))[:self.best_observations]
                best_indices = set(best)
                recent = [i for i in range(len(valid)) if i not in best_indices][-(self.max_observations-len(best)):]
                valid = [valid[i] for i in sorted(best+recent)]
            if valid:
                self.freeze_scaling(valid)
        self.training_ids = [o["candidate"]["id"] for o in valid]
        if not valid or (self.fit_mode == "grid_mll" and len(valid) < 4):
            self.fit_diagnostics = []
            self.x = None
            return
        self.x = np.asarray([o["candidate"]["features"] for o in valid], float)
        y = (np.asarray([o["utility"] for o in valid], float) - self.center) / self.scale
        if not np.isfinite(y).all():
            raise ValueError("nonfinite utility cannot enter GP")
        if self.fit_mode == 'grid_mll':
            self.fit_diagnostics = []
            for length in self.length_scale_grid:
                self.length_scale = length
                matrix = self.covariance(self.x, self.x) + (self.noise + 1e-8)*np.eye(len(y))
                chol = np.linalg.cholesky(matrix)
                alpha = np.linalg.solve(chol.T, np.linalg.solve(chol,y))
                likelihood = float(-.5*y@alpha-np.log(np.diag(chol)).sum()-.5*len(y)*np.log(2*np.pi))
                self.fit_diagnostics.append({'length_scale':length,'log_marginal_likelihood':likelihood})
            self.length_scale = max(self.fit_diagnostics,key=lambda r:(r['log_marginal_likelihood'],-r['length_scale']))['length_scale']
        k = self.covariance(self.x, self.x)
        self.cholesky = np.linalg.cholesky(k + (self.noise + (1e-8 if self.fit_mode == "grid_mll" else 1e-10)) * np.eye(len(y)))
        self.alpha = np.linalg.solve(self.cholesky.T, np.linalg.solve(self.cholesky, y))

    def predict(self, features):
        q = np.asarray(features, float)
        if self.x is None:
            return np.full(len(q), self.center), np.full(len(q), self.scale)
        cross = self.covariance(q, self.x)
        projected = np.linalg.solve(self.cholesky, cross.T)
        mean = self.center + self.scale * (cross @ self.alpha)
        std = self.scale * np.sqrt(np.maximum(1 - np.sum(projected ** 2, axis=0), 1e-12))
        return mean, std

    def rank(self, candidates):
        mu, sigma = self.predict([c.features for c in candidates])
        score = mu + self.beta * sigma
        rows = [{"id": c.id, "mean": float(m), "std": float(s), "ucb": float(u)}
                for c, m, s, u in zip(candidates, mu, sigma, score)]
        return sorted(rows, key=lambda r: (-r["ucb"], r["id"]))

    def state(self):
        return {"kernel": self.kernel, "length_scale": self.length_scale,
                "noise_variance": self.noise, "beta": self.beta,
                "center": self.center, "scale": self.scale,
                "training_ids": self.training_ids,
                "cholesky": None if self.x is None else self.cholesky.tolist(),
                "alpha": None if self.x is None else self.alpha.tolist(),
                **({'fit_mode':self.fit_mode, 'length_scale_grid':list(self.length_scale_grid),
                    'max_observations':self.max_observations, 'best_observations':self.best_observations,
                    'fit_diagnostics':self.fit_diagnostics, 'jitter':1e-8} if self.fit_mode != 'fixed' else {})}

    @classmethod
    def from_snapshot(cls, snapshot):
        """Restore a read-only proposal-time posterior; never refit or retune it."""
        state = snapshot['state']
        gp = cls(state['kernel'], state['length_scale'], state['noise_variance'], state['beta'])
        gp.center, gp.scale = state['center'], state['scale']
        gp.training_ids = list(state['training_ids'])
        if state['cholesky'] is None:
            if state['alpha'] is not None or len(snapshot['features']) != len(gp.training_ids):
                raise ValueError('inconsistent neutral posterior')
            gp.x = None
            return gp
        gp.x = np.asarray(snapshot['features'], dtype=float)
        gp.cholesky = np.asarray(state['cholesky'], dtype=float)
        gp.alpha = np.asarray(state['alpha'], dtype=float)
        if len(gp.x) != len(gp.training_ids) or gp.cholesky.shape != (len(gp.x), len(gp.x)) or gp.alpha.shape != (len(gp.x),):
            raise ValueError('inconsistent frozen posterior')
        return gp

    def select_batch(self, candidates, count, *, seed, mc_samples=512):
        """Greedy finite-pool qNEI with shared joint draws and pending selections.

        The posterior and its hyperparameters stay fixed for the entire batch.
        This follows pending-aware batch selection, not top-k marginal UCB.
        """
        if self.x is None or not 1 <= count <= len(candidates):
            raise ValueError("batch selection needs observations and a sufficient pool")
        ordered = sorted(candidates, key=lambda c: c.id)
        q = np.asarray([c.features for c in ordered], float)
        joint = np.concatenate([self.x, q])
        cross = self.covariance(joint, self.x)
        projected = np.linalg.solve(self.cholesky, cross.T)
        mean = self.center + self.scale * (cross @ self.alpha)
        covariance = self.scale ** 2 * (self.covariance(joint, joint) - projected.T @ projected)
        covariance = (covariance + covariance.T) / 2
        factor = np.linalg.cholesky(covariance + 1e-10 * self.scale ** 2 * np.eye(len(joint)))
        draws = mean[:, None] + factor @ np.random.default_rng(seed).standard_normal((len(joint), mc_samples))
        threshold = draws[:len(self.x)].max(axis=0)
        proposal_draws = draws[len(self.x):]
        remaining, selected, steps = list(range(len(ordered))), [], []
        for _ in range(count):
            scores = np.maximum(proposal_draws[remaining] - threshold, 0).mean(axis=1)
            best = int(np.argmax(scores))  # ordered IDs give a deterministic tie break.
            winner = remaining[best]
            steps.append({"pending_ids": list(selected),
                          "scores": [{"id": ordered[j].id, "qnei": float(s)} for j, s in zip(remaining, scores)],
                          "selected": ordered[winner].id})
            selected.append(ordered[winner].id)
            threshold = np.maximum(threshold, proposal_draws[winner])
            remaining.pop(best)
        return selected, {"kind": "greedy_mc_qnei", "seed": seed, "mc_samples": mc_samples,
                          "posterior_jitter": 1e-10 * self.scale ** 2, "steps": steps}



def empirical_tilt(gp, occurrences, count, *, pool_size, seed, history_size, alpha=2., eta=.25, z_clip=5.):
    """Frequency reservoir -> q0 pool -> acquisition tilt; no oracle access.

    Adapted from the credited reference selector's non-policy path. All input
    occurrences and both random seeds are logged for independent reconstruction.
    """
    from collections import Counter
    import hashlib
    from .contracts import canonical
    counts = Counter(c.id for c in occurrences)
    unique = {c.id:c for c in occurrences}
    ordered = [unique[key] for key in sorted(unique)]
    if not ordered or count < 1:
        raise ValueError('empty empirical proposal reservoir')
    def derived(candidates, phase):
        value = {'seed':seed,'history_size':history_size,'candidate_ids':[c.id for c in candidates],'phase':phase}
        return int.from_bytes(hashlib.sha256(canonical(value).encode()).digest()[:8], 'big')
    def sample(probabilities, size, rng_seed):
        scores = np.log(probabilities) + np.random.default_rng(rng_seed).gumbel(size=len(probabilities))
        return np.argsort(scores)[::-1][:size].tolist()
    reservoir = [{'id':c.id,'count':counts[c.id],'q0':counts[c.id]/len(occurrences)} for c in ordered]
    pool_seed = None
    if len(ordered) > pool_size:
        pool_seed = derived(ordered,'bo_pool_maintenance')
        indices = sample(np.array([counts[c.id] for c in ordered])/len(occurrences),pool_size,pool_seed)
        ordered = sorted((ordered[i] for i in indices),key=lambda c:c.id)
    predictions = {r['id']:r for r in gp.rank(ordered)}
    ucb = np.array([predictions[c.id]['ucb'] for c in ordered])
    median = np.median(ucb)
    scale = 1.4826*np.median(np.abs(ucb-median))
    if scale <= 1e-12: scale = np.std(ucb)
    z = np.zeros(len(ucb)) if scale <= 1e-12 else np.clip((ucb-median)/(scale+1e-12),-z_clip,z_clip)
    masses = np.array([counts[c.id] for c in ordered],float); masses /= masses.sum()
    logits = alpha*np.log(masses+1e-12)+eta*z
    probabilities = np.exp(logits-logits.max()); probabilities /= probabilities.sum()
    selection_seed = derived(ordered,'tilted_selection')
    selected = [ordered[i].id for i in sample(probabilities,min(count,len(ordered)),selection_seed)]
    return ordered, selected, {'kind':'empirical_acquisition_tilt','alpha':alpha,'eta':eta,'z_clip':z_clip,
        'pool_seed':pool_seed,'selection_seed':selection_seed,'valid_occurrences':len(occurrences),
        'reservoir':reservoir, 'probabilities':[{'id':c.id,'q0':float(q),'robust_z':float(v),'probability':float(p)}
            for c,q,v,p in zip(ordered,masses,z,probabilities)]}
