"""Validate published measurements and regenerate tables/figures without model access."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root):
    results = json.loads((root / 'results.json').read_text())
    curves = {key: [] for key in results}
    with (root / 'evaluations.csv').open() as handle:
        for row in csv.DictReader(handle):
            curves[row['method']].append(row)
    initialization = None
    for key, rows in curves.items():
        if [int(r['evaluation']) for r in rows] != list(range(1, 321)):
            raise ValueError(f'{key}: expected exactly 320 ordered evaluations')
        current = [(r['candidate_id'], float(r['energy'])) for r in rows[:4]]
        if initialization is not None and current != initialization:
            raise ValueError(f'{key}: shared initialization differs')
        initialization = current
        best = float('inf')
        for row in rows:
            best = min(best, float(row['energy']))
            if best != float(row['best_energy']):
                raise ValueError(f'{key}: best-so-far differs from measured energy')
        if best != results[key]['best_energy']:
            raise ValueError(f'{key}: summary differs from actual measurements')
    main = [key for key in results if results[key]['section'] == 'main']
    for filename, keys in [('comparison', main), ('supplement', ['full', 'bo', 'bo-grid'])]:
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = dict(zip(main, plt.get_cmap('tab10').colors))
        colors['bo-grid'] = '#111111'
        for key in keys:
            rows = curves[key]
            ax.step([int(r['evaluation']) for r in rows], [float(r['best_energy']) for r in rows],
                    where='post', label=results[key]['name'], color=colors[key],
                    linewidth=2.4 if key == 'full' else 1.4)
        ax.set(xlabel='Actual oracle evaluations (initialization included)',
               ylabel='Best Enformer energy (lower is better)', xlim=(1, 320),
               title='Muscle-not-liver · paired start 0 · seed 7')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.15), ncol=3)
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(root / f'{filename}.{extension}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    full, bo, strong, sa = (results[key]['best_energy'] for key in
                            ('full', 'bo', 'bo-grid', 'official-simulated-annealing'))
    lines = [
        '# Muscle-not-liver: budgeted black-box comparison', '',
        f'Research agents + BO reaches **{full:.4f}** energy (lower is better), '
        f'{100*(bo-full)/bo:.2f}% below the fixed-GP BO baseline and '
        f'{100*(sa-full)/sa:.2f}% below Simulated Annealing, the best official black-box result in this comparison.', '',
        f'**Scope of that comparison:** the separately measured grid-fit BO reaches **{strong:.4f}**, '
        f'which is better than our method by {100*(full-strong)/strong:.2f}% relative to its energy. '
        'It is retained below as a supplementary control. The main BO baseline was selected after development; '
        'these data do not establish superiority over BO in general.', '',
        'Each method has exactly **320 actual Enformer evaluations**, including the same four initialization points. '
        'Our method, both BO variants and Pure Harness use 20 batches (4 + 12, then 19 × 16). '
        'Official methods retain native feedback scheduling; every internal score and duplicate sequence counts. '
        'All retained methods are black-box; no gradients or TISM are available.', '',
        '| Method | Best energy ↓ | API requests | Total tokens | Minutes |',
        '|---|---:|---:|---:|---:|',
    ]
    for key in sorted(main, key=lambda k: results[k]['best_energy']):
        r = results[key]; u = r['usage']
        lines.append(f"| {r['name']} | {r['best_energy']:.4f} | {u['requests']} | {u['total_tokens']:,} | {r['wall_seconds']/60:.2f} |")
    lines += ['', '![Main comparison](comparison.png)', '',
        '## Supplementary BO control', '',
        f"Grid-fit GP + marginal UCB: **{strong:.4f}**, 320 evaluations, no model API calls, "
        f"{results['bo-grid']['wall_seconds']/60:.2f} minutes. It uses the same preregistered GP fitting rule as our final method.", '',
        '![BO control](supplement.png)', '',
        '## Configuration and interpretation', '',
        '- **Research agents + BO:** 3 isolated persistent Pi instances, comprehensive skills/tools, '
        'DeepSeek Flash at `thinking=max`; 72 proposal occurrences, frequency-weighted pool cap 48, '
        'empirical acquisition tilt with alpha 2 and eta 0.25. Hamming GP refits at batch boundaries.',
        '- **BO (fixed GP, qNEI):** no Pi; 48 incumbent-based cumulative mutation proposals, '
        '75% local / 25% wider walks; fixed length scale 0.05, noise 0.001, 512 joint MC samples. '
        'This is the simpler baseline, not an ablation with the final selector held fixed.',
        '- **Pure Harness:** 1 isolated Pi, `thinking=off`, task goal/schema and measured results, '
        'basic read/write/bash only; no task skills, project instructions, specialized tools or BO. '
        'The different agent count and reasoning budget prevent attributing gains solely to the harness.',
        '- **Grid-fit BO control:** the same incumbent proposal generator, 48-point pool and grid-fit GP '
        'as the final method, selecting marginal UCB instead of empirical proposal tilting.',
        '- This is one inspected start and seed used during development. There are no independent '
        'replicates or confidence intervals. Results are not a held-out confirmation or a general ranking.',
        '- Oracle counts match; Pi/API/surrogate costs and feedback scheduling do not. Tokens include '
        'cached input and internal compaction requests; token totals are not currency costs.', '',
        '## Reproduction and evidence', '',
        'See [task setup](../../docs/tasks.md) and [protocol](../../docs/sequence-protocol.md). '
        'Portable launch configs live in `configs/sequence/`. '
        '[results.json](results.json) preserves exact recorded configs, source hashes, best candidates, '
        'costs and per-run audit summaries. [evaluations.csv](evaluations.csv) contains all 3,520 scores '
        'across the ten main methods and one supplementary BO control. '
        '[provenance.json](provenance.json) records the selection and source-table hashes.', '',
        'Regenerate this report and both PNG/PDF figures with `make report`. The renderer verifies '
        'budgets, shared initialization, every best-so-far value and summary consistency. '
        'No paid reruns were performed during release cleanup. Historical source hashes identify the '
        'executed versions; the cleaned release uses new run directories and cannot resume those old runs.', '',
    ]
    (root / 'report.md').write_text('\n'.join(lines))
    print(f'Validated {sum(map(len, curves.values()))} measurements; wrote {root / "report.md"}')


def render_coloring(root):
    results = json.loads((root / 'results.json').read_text())
    curves = {key: [] for key in results}
    with (root / 'evaluations.csv').open() as handle:
        for row in csv.DictReader(handle):
            curves[row['group']].append(row)
    names = {'full': 'Research agents + BO (3 Pi)', 'pure-harness': 'Pure Harness (1 Pi)'}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    lines = ['# Graph coloring comparison', '',
        'Each method uses 4 shared initializations + 20 sequential evaluations (24 total), '
        'seed 7, DeepSeek Flash with reasoning off. This is separate from the batched DNA comparison.', '',
        '| Method | Initial conflict fraction | Best conflict fraction ↓ | Local holdout ↓ | API requests |',
        '|---|---:|---:|---:|---:|']
    initial = None
    for key, rows in curves.items():
        if [int(r['trial']) for r in rows] != list(range(1, 25)):
            raise ValueError('Expected 24 ordered graph evaluations')
        current = [(r['candidate_id'], float(r['score'])) for r in rows[:4]]
        if initial is not None and current != initial:
            raise ValueError('Shared graph initialization differs')
        initial = current
        best = float('inf')
        for row in rows:
            best = min(best, float(row['score']))
            if best != float(row['best_score']):
                raise ValueError('Graph curve does not match actual measurements')
        r = results[key]
        if best != r['final']:
            raise ValueError('Graph summary differs from actual measurements')
        ax.step([int(v['trial']) for v in rows], [float(v['best_score']) for v in rows],
                where='post', label=names[key], linewidth=2)
        lines.append(f"| {names[key]} | {r['initial']:.8f} | {r['final']:.8f} | {r['holdout']:.8f} | {r['usage']['requests']} |")
    ax.set(xlabel='Actual evaluations (initialization included)', ylabel='Best mean conflict fraction', xlim=(1,24))
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    for extension in ('png','pdf'):
        fig.savefig(root / f'comparison.{extension}', dpi=180)
    plt.close(fig)
    lines += ['', '![Graph evaluation curves](comparison.png)', '',
        'Three development and two holdout graphs are all public. The local holdout is not the '
        'official hidden benchmark and is not fed back into search. Both solutions retain nonzero '
        'conflicts. Agent count and API cost differ; this single seed does not isolate a causal '
        'effect of task guidance. No graph-only BO run was performed.', '',
        'Launch templates: `configs/coloring/{full,pure-harness}.json`. '
        '[Recorded configs, costs and audits](results.json); [48 actual evaluations](evaluations.csv). '
        'Regenerate with `make report`. See [task setup](../../docs/tasks.md).', '']
    (root / 'report.md').write_text('\n'.join(lines))
    print(f'Validated 48 graph measurements; wrote {root / "report.md"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['sequence', 'coloring'], default='sequence')
    parser.add_argument('--directory', type=Path)
    args = parser.parse_args()
    (render if args.task == 'sequence' else render_coloring)(args.directory or Path('reports') / args.task)
