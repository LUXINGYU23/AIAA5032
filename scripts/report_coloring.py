"""Audit two completed native campaigns and publish scores, costs and figures only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


NAMES = {'full': 'Research agents + BO (3 Pi)', 'pure-harness': 'Pure Harness (1 Pi)'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(state, group):
    config, observations = state['config'], state['observations']
    require(state['status'] == 'completed' and not state['pending'],
            f'{group}: campaign is not complete')
    require(config['budget'] == len(observations) == 320 and config['batch_size'] == 16,
            f'{group}: expected 320 charged evaluations in batches of 16')
    require(config['method'] == ('agent_bo' if group == 'full' else 'agent_only'),
            f'{group}: wrong selection method')
    require(config['agent']['num_agents'] == (3 if group == 'full' else 1),
            f'{group}: wrong Pi count')
    require(config['agent']['context_mode'] == ('task' if group == 'full' else 'plain'),
            f'{group}: wrong researcher context')
    require(config['agent']['backend'] == 'pi' and config['agent']['isolation'] == 'gondolin',
            f'{group}: expected isolated real Pi')
    require(config['task']['data_mode'] == 'native' and config['task']['execution'] == 'docker',
            f'{group}: expected native Docker evaluations')
    require(len({o['candidate']['id'] for o in observations}) == 320,
            f'{group}: repeated candidate identity')
    initial = [o['candidate']['id'] for o in observations[:4]]
    require(initial == [c['id'] for c in state['initial']], f'{group}: initialization changed')
    rounds = state['rounds']
    require([r['trial_index'] for r in rounds] == [4, *range(16, 320, 16)],
            f'{group}: unexpected batch boundaries')
    rows, batches, best, best_index = [], [], None, None
    for index, observation in enumerate(observations, 1):
        score = observation['utility']
        if observation['status'] == 'ok':
            require(isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1,
                    f'{group}: invalid score at evaluation {index}')
            require(len(observation['metrics']['execution']) == 7,
                    f'{group}: missing seven-graph execution receipts at evaluation {index}')
            if best is None or score > best:
                best, best_index = score, index
        else:
            require(score is None, f'{group}: failed evaluation has a numeric score')
        rows.append({'method': group, 'evaluation': index, 'status': observation['status'],
                     'candidate_id': observation['candidate']['id'], 'score': score,
                     'best_score': best, 'evaluation_seconds': observation['seconds']})
    require(best is not None, f'{group}: no valid measurement')
    for number, record in enumerate(rounds, 1):
        start, end = record['trial_index'], record['batch_end']
        require(record['history_size'] == start and end == number * 16,
                f'{group}: wrong feedback boundary in batch {number}')
        selected = [o['candidate']['id'] for o in observations[start:end]]
        require(record['selected_ids'] == selected, f'{group}: sealed decision changed in batch {number}')
        pool = [c['id'] for c in record['candidates']]
        require(len(pool) == (48 if group == 'full' else end-start) and len(set(pool)) == len(pool)
                and set(selected) <= set(pool), f'{group}: invalid proposal pool in batch {number}')
        changes = None
        if group == 'full':
            before, after = record['gp_before'], record['gp_after']
            for snapshot, cut in [(before, start), (after, end)]:
                valid_ids = [o['candidate']['id'] for o in observations[:cut] if o['status'] == 'ok']
                require(snapshot['training_ids'] == valid_ids,
                        f'{group}: GP includes future/failed targets or omits valid history in batch {number}')
                require(snapshot['length_scale'] == config['gp']['length_scale']
                        and snapshot['noise_variance'] == config['gp']['noise']
                        and snapshot['beta'] == config['gp']['beta'],
                        f'{group}: GP parameters changed in batch {number}')
            predictions = {p['id']: p for p in record['predictions']}
            require(set(predictions) == set(pool), f'{group}: missing proposal predictions')
            require({p['id'] for p in record['predictions_after']} == set(pool),
                    f'{group}: missing posterior predictions')
            for observation in observations[start:end]:
                frozen = predictions[observation['candidate']['id']]
                measured = observation['prediction_before_evaluation']
                require(all(measured[k] == frozen[k] for k in ('id', 'mean', 'std')),
                        f'{group}: prediction changed within batch {number}')
            changes = sum(abs(p['mean']-predictions[p['id']]['mean']) > 1e-12
                          for p in record['predictions_after'])
        else:
            require('gp_before' not in record and 'gp_after' not in record
                    and record['selection'] == 'agent' and not record['predictions'],
                    f'{group}: Pure Harness used a surrogate')
        batches.append({'method': group, 'batch': number, 'feedback_evaluations': start,
                        'evaluations_end': end, 'proposals': len(pool), 'selected': end-start,
                        'valid_selected': sum(o['status'] == 'ok' for o in observations[start:end]),
                        'updated_posterior_means': changes})
    valid = [o for o in observations if o['status'] == 'ok']
    summary = {'name': NAMES[group], 'config': config, 'source_sha256': state['source']['sha256'],
               'task_identity': state['task'], 'run_identity': state['identity'],
               'evaluations': 320, 'valid': len(valid), 'failed': 320-len(valid),
               'interrupted': sum(o['status'] == 'interrupted' for o in observations),
               'best_score': best, 'best_evaluation': best_index,
               'best_candidate_id': observations[best_index-1]['candidate']['id'],
               'wall_seconds': state['seconds'], 'gp_seconds': state['gp_seconds'],
               'evaluation_seconds': sum(o['seconds'] for o in observations),
               'usage': state['agent_usage'], 'initial_candidate_ids': initial,
               'token_limit_disabled': state.get('token_limit_disabled', False),
               'budget_changes': state.get('budget_changes', []),
               'source_amendments': state.get('source_amendments', []),
               'evaluation_workers': state.get('evaluation_workers', 1),
               'execution_changes': state.get('execution_changes', []),
               'batches_audited': len(batches),
               'recorded_graph_executions': sum(len(o['metrics']['execution']) for o in valid),
               'recorded_graph_timeouts': sum(r['timed_out'] for o in valid for r in o['metrics']['execution'])}
    return summary, rows, batches


def export(run_root, destination):
    results, evaluations, batches, inputs = {}, [], [], {}
    for group in NAMES:
        raw = (run_root/group/'state.json').read_bytes()
        inputs[group] = hashlib.sha256(raw).hexdigest()
        result, rows, rounds = audit(json.loads(raw), group)
        results[group] = result
        evaluations.extend(rows)
        batches.extend(rounds)
    full, pure = results.values()
    for field in ('source_sha256', 'task_identity', 'initial_candidate_ids'):
        require(full[field] == pure[field], f'groups differ in {field}')
    for field in ('seed', 'batch_size', 'budget', 'gp', 'wall_seconds'):
        require(full['config'][field] == pure['config'][field], f'groups differ in {field}')
    for field in ('model', 'base_url', 'thinking', 'max_output_tokens', 'turn_seconds',
                  'max_requests_per_turn', 'max_requests', 'max_total_tokens'):
        require(full['config']['agent'][field] == pure['config']['agent'][field],
                f'groups differ in model setting {field}')
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    (destination/'provenance.json').write_text(json.dumps({'state_sha256': inputs,
        'protocol': '320 charged method evaluations per group; 4 initial + 12, then 19 x 16; seven sealed optimization graphs'}, indent=2)+'\n')
    for name, rows in [('evaluations', evaluations), ('batches', batches)]:
        with (destination/f'{name}.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = json.loads((root/'results.json').read_text())
    with (root/'evaluations.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for group, color in zip(NAMES, ('#2166ac', '#d6604d')):
        curve = [r for r in rows if r['method'] == group]
        require([int(r['evaluation']) for r in curve] == list(range(1, 321)),
                f'{group}: figure requires all 320 charged evaluations')
        best = None
        for row in curve:
            if row['status'] == 'ok':
                score = float(row['score'])
                require(math.isfinite(score) and 0 <= score <= 1, 'invalid published score')
                best = score if best is None else max(best, score)
            else:
                require(row['score'] == '', 'failed evaluation has a published score')
            require((None if row['best_score'] == '' else float(row['best_score'])) == best,
                    'published best-so-far differs from measurements')
        require(best == results[group]['best_score'], 'summary differs from measurements')
        ax.step([int(r['evaluation']) for r in curve],
                [float(r['best_score']) if r['best_score'] else float('nan') for r in curve],
                where='post', label=NAMES[group], color=color, linewidth=2.2,
                linestyle='-' if group == 'full' else '--')
        ax.annotate(f'{best:.6f}', (320, best), xytext=(-8, 9),
                    textcoords='offset points', ha='right', color=color, fontsize=10)
    ax.set(xlabel='Charged sealed evaluations (initialization and failures included)',
           ylabel='Best normalized conflict improvement (higher is better)',
           xlim=(1, 320), ylim=(-.02, 1.02),
           title='Native graph coloring · seven optimization graphs · seed 7')
    ax.set_xticks([1, 64, 128, 192, 256, 320])
    ax.grid(alpha=.2)
    ax.legend(loc='best')
    fig.tight_layout()
    for extension in ('png', 'pdf'):
        fig.savefig(root/f'comparison.{extension}', dpi=180, bbox_inches='tight',
                        metadata={'CreationDate': None, 'ModDate': None} if extension == 'pdf' else None)
    plt.close(fig)
    full, pure = results['full'], results['pure-harness']
    difference = full['best_score']-pure['best_score']
    comparison = 'higher than' if difference > 0 else 'lower than' if difference < 0 else 'equal to'
    lines = ['# Native graph-coloring comparison', '',
        f"Research agents + BO reaches **{full['best_score']:.6f}**, {comparison} "
        f"Pure Harness at **{pure['best_score']:.6f}**. The signed difference is **{difference:+.6f}** "
        'on the normalized 0–1 scale; higher is better.', '',
        'Both groups consumed **320 charged sealed method evaluations**, including four fixed starting '
        'methods. Batch one contains 4 initialization evaluations + 12 selected methods; the following '
        '19 batches each contain 16. Each method is evaluated against seven sealed graphs.', '',
        '| Method | Best score ↑ | Best at evaluation | Valid / charged | API requests | Total tokens | Recorded hours |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group in NAMES:
        r = results[group]
        lines.append(f"| {r['name']} | {r['best_score']:.6f} | {r['best_evaluation']} | "
                     f"{r['valid']} / 320 | {r['usage']['requests']} | {r['usage']['total_tokens']:,} | {r['wall_seconds']/3600:.2f} |")
    lines += ['', '![Comparison by charged evaluations](comparison.png)', '',
        '## Protocol and scope', '',
        '- **Research agents + BO:** three persistent isolated Pi instances, task instructions, skills '
        'and tools; 48 admitted proposals per batch, selected by qNEI. Source features are frozen '
        '256-dimensional signed AST hashes. The fixed RBF GP updates from valid completed measurements '
        'at batch boundaries; its hyperparameters do not change.',
        '- **Pure Harness:** one persistent isolated Pi, task interface/objective and measured feedback, '
        'basic read/write/bash tools. No project skills, task tools or BO; all submitted candidates are evaluated.',
        '- Both use DeepSeek Flash, thinking off, seed 7, the same four initial source candidates and '
        'the same frozen evaluator/data. Each graph has a 45-second wall cap including container startup, '
        'two CPU cores and 12 GiB. Runs execute concurrently on the shared H20 server; no GPU is used.',
        '- The sealed seven graphs provide optimization feedback. They are **not an independent holdout**. '
        'This is one seed, without repeated trials or confidence intervals. Equal oracle budgets do not '
        'equalize model or development-compute budgets; three versus one Pi is part of the compared systems.',
        '- Guided public-graph selfchecks are unmetered development diagnostics, outside the 320 sealed '
        'budget. API tokens include cached input; they are not monetary costs. Recorded graph receipts '
        'exclude wholly failed evaluations whose receipts were not retained by the runner. Recorded hours '
        'come from controller checkpoints and can exclude maintenance intervals; they are not a precise '
        'end-to-end timing comparison.', '',
        '## Audit and reproduction', '',
        'The [README comparison](../../README.md#rsi-exam-reference) places these optimization scores '
        'beside official final held-out scores, with a dated source and explicit protocol differences. '
        'It is not an official ranking.', '',
        'The export verifies completion, all 320 ledger entries, shared source/data/initial candidates, '
        'all 20 batch decisions, and the exact valid-only GP training history before and after every '
        'batch. Failed evaluations remain on the horizontal axis and never enter the GP. '
        '[Batch audit](batches.csv), [all measurements](evaluations.csv), '
        '[configuration and costs](results.json), and [input hashes](provenance.json) are retained. '
        'Raw model transcripts, workspaces, graphs, credentials and caches are not published.', '',
        'See [task setup](../../docs/tasks.md#graph-coloring). Run the two checked-in coloring configs '
        'in separate output directories on Linux. Export completed directories named `full` and '
        '`pure-harness` with:', '', '```sh',
        '.venv/bin/python scripts/report_coloring.py --runs runs/coloring --output reports/coloring',
        '# Regenerate only figures/report from the curated published measurements:',
        '.venv/bin/python scripts/report_coloring.py --output reports/coloring', '```', '',
        'The native task retains the upstream solver, helper library, research assets and scoring '
        'formula; [source provenance](../../docs/coloring-migration-manifest.json) and '
        '[engineering validation](validation.json) document that migration. The AST representation '
        'is an explicit adaptation, not the upstream model-based multi-view embedding.', '']
    if any(r.get('token_limit_disabled') for r in results.values()):
        lines += ['The cumulative model-token threshold was disabled by user instruction during '
                  'the campaigns. Token usage remains fully counted. `budget_changes` and '
                  '`source_amendments` in results.json retain the operational changes; the '
                  '320-evaluation limit, candidates, selector and evaluator were preserved.', '']
    if any(r.get('evaluation_workers',1)>1 for r in results.values()):
        lines += ['Evaluation concurrency was enabled during the campaigns. `execution_changes` '
                  'records its exact evaluation boundary; previous scores were retained. Subsequent '
                  'Pi instances propose concurrently and each selected batch runs up to the recorded '
                  'number of independent evaluator workers. Per-graph resource caps and the '
                  'batch-end GP update rule remain the same. Within each batch, the horizontal '
                  'axis follows the preselected candidate order, not wall-clock completion order. '
                  'Controller maintenance and source amendments are disclosed in results.json; '
                  'this was one continued campaign per method, not a fresh parallel rerun.', '']
    (root/'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, help='Parent of completed full/ and pure-harness/ runs')
    parser.add_argument('--output', type=Path, default=Path('reports/coloring'))
    args = parser.parse_args()
    if args.runs:
        export(args.runs, args.output)
    render(args.output)
