# DNA black-box protocol

The published case is NucleoBench `enformer_muscle_not_liver`, paired start 0, seed 7.
The pinned model, 100-start asset and editable masks are verified during preparation.
The objective is negative official energy; reports show energy, so **lower is better**.
Every candidate is a canonical complete start-relative mutation patch. Accumulated edits and
reversions are legal; untouched positions outside the official mask are immutable.

## Common evaluation budget

Every retained method receives **320 actual sequence scores**, including the identical four
initializations. Full, BO and Pure Harness use 20 feedback batches: 4 initialization + 12 selected
points, then 19 × 16. The GP and measured-history cut are frozen within each batch. Admission,
duplicate checks and GP predictions are not oracle calls. Failures consume a slot without a numeric
target. Native official optimizers count internal probes and duplicates, split batch forwards into
per-sequence reservations, and stop before score 321. Constructor sanity checks are disabled.
No weights, gradients, TISM or unmetered scoring tools are exposed to researchers or optimizers.

## Final method

`configs/sequence/full.json` configures 3 persistent Pi/Gondolin instances, the comprehensive
sequence instructions, four scientific skills, sequence/history/compiler tools, bounded public
literature/motif lookup, and optional frozen-posterior queries. Each Pi submits 24 distinct
candidates from the same measured cut. Unmeasured drafts stay private; cross-instance repeats
count as agreement. Task-owned resources are immutable throughout a campaign.

The selector counts all 72 admitted occurrences, maintains a frequency-weighted unique pool capped
at 48, and draws without replacement with probability proportional to
`q0^2 * exp(0.25 * robust_z(UCB))`. Robust z uses MAD × 1.4826, falls back to standard deviation,
and clips at ±5. Both Gumbel seeds and all probabilities are recorded. Only selected candidates
receive real evaluations.

Hamming GP fitting is preregistered: length scales `[0.02, 0.05, 0.1, 0.2, 0.4]`, noise variance
`0.0001`, beta `1`, jitter `1e-8`. At batch boundaries, choose maximum marginal likelihood on up to
256 successful unique measurements (best 64 plus most recent remaining points), with smaller length
scale breaking ties. Target scaling uses this working set, with standard deviation floor `0.1`.
Agents cannot alter the fitting or selection rules. DeepSeek Flash uses `thinking=max`; internal Pi
compaction requests use low reasoning and remain included in reported usage.

## Baselines

- **BO (fixed GP, qNEI)**: `bo.json`; a 48-point cumulative incumbent mutation pool, 75% local and
  25% wider walks; fixed length scale `0.05`, noise `0.001`, 512 joint Monte Carlo draws and greedy
  pending-aware qNEI. Target scaling stays fixed from initialization. This is the simpler baseline.
- **Pure Harness**: `pure-harness.json`; one persistent Pi, `thinking=off`, task goal and legal format,
  measured history and basic read/write/bash. No task AGENTS.md, skills, specialized tools or BO.
  Its proposed batch is evaluated directly. Internally the common runner calls this `agent_only`.
- **Supplementary BO**: `bo-grid.json`; the same cumulative incumbent pool, with the final method's
  grid-fit GP and top marginal UCB batch selection. Its better measured result remains disclosed.
- **Official black-box methods**: AdaBeam, AdaLead, Directed Evolution without TISM, sequential
  Ordered Beam, random Unordered Beam, Random Perturbation and Simulated Annealing. Parameters
  are explicit in `official-*.json`; the fixed upstream optimizer classes execute inside the oracle
  image through a score-only interface. Official sequential feedback is preserved.

All launch configs are editable templates before a run; replace only deployment fields such as
GPU UUID and paths for a protocol-matched rerun. Exact original configs and runtime source digests
are preserved in [results.json](../reports/sequence/results.json). A cleaned source checkout must
start a fresh run; it cannot resume source-bound historical experiments.

## Interpreting the results

The simpler BO was chosen for the main table after inspecting development results. The stronger
BO control remains in the supplement and in the main conclusion. The final method beats the
simpler BO and every official black-box method in this case, but does not beat grid-fit BO.
One inspected start/seed, differing agent counts/reasoning settings, and unequal API/computation
costs do not support a general or causal superiority claim. Independent paired-start replicates
would be a separate experiment. No new paid experiments were run during release cleanup.
