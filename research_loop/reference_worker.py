"""Pinned upstream optimizers behind a host-authorized, per-sequence oracle gate.

No optimizer code or scores are substituted. Only score-based official algorithms
are admitted. All initialization and repeated forwards pass the same budget gate.
"""
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from .tasks.sequence import SequenceTask
from .reference_contract import ScoreOnlyOracle, validate_reference


class BudgetExhausted(Exception):
    pass


def main():
    protocol = sys.stdout
    sys.stdout = sys.stderr
    request = json.loads(Path(sys.argv[1]).read_text())
    validate_reference(request['reference'])

    def emit(row):
        protocol.write(json.dumps(row) + "\n"); protocol.flush()

    seed = request['seed']
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    task = SequenceTask(request['config'])
    if task.case.startswith('enformer') and task.manifest['model_init_args'].get('run_sanity_checks', True):
        raise ValueError('unmetered model-constructor sanity forwards must be disabled')
    task._load_model()
    model = task.model
    for parameter in model.model.parameters():
        parameter.requires_grad_(False)
    raw_forward = model.inference_on_tensor
    phase = 'initial'
    forward_index = 0

    def metered_forward(tensor):
        nonlocal forward_index
        if tensor.ndim != 3 or tensor.shape[1:] != (4, len(task.start)):
            raise ValueError('official optimizer produced an invalid tensor shape')
        if tensor.requires_grad and torch.is_grad_enabled():
            raise ValueError('gradient queries are forbidden in black-box experiments')
        outputs = []
        for sample in tensor.split(1):
            detached = sample.detach().cpu()
            indices = detached.argmax(dim=1)[0]
            hard = torch.nn.functional.one_hot(indices, 4).T.unsqueeze(0).to(detached.dtype)
            if not torch.allclose(detached, hard, atol=1e-6, rtol=0):
                raise ValueError('soft oracle inputs are outside the discrete DNA contract')
            sequence = ''.join(np.asarray(model.vocab)[indices.numpy()].tolist())
            candidate = task.candidate_from_sequence(sequence)
            emit({'event': 'evaluate', 'payload': candidate.payload, 'phase': phase,
                  'requires_grad': bool(sample.requires_grad and torch.is_grad_enabled())})
            line = sys.stdin.readline()
            if not line or json.loads(line).get('action') != 'evaluate':
                raise BudgetExhausted()
            index = forward_index; forward_index += 1
            started = time.monotonic()
            value = raw_forward(sample.to(model.device))
            energy = float(value.detach().cpu().item())
            if not np.isfinite(energy):
                raise ValueError('nonfinite official oracle score')
            emit({'event': 'result', 'evaluation_index': index, 'candidate_id': candidate.id, 'utility': -energy,
                  'seconds': time.monotonic()-started,
                  'metrics': {'energy': energy, 'oracle': 'official', 'mutations': len(candidate.payload['mutations']),
                              'sequence_sha256': hashlib.sha256(sequence.encode()).hexdigest()}})
            outputs.append(value)
        return torch.cat(outputs)

    model.inference_on_tensor = metered_forward
    try:
        initial = task.initial(np.random.default_rng(seed))
        initial_values = [task.evaluate(candidate, Path('/result'))[0] for candidate in initial]
        best = initial[int(np.argmax(initial_values))]
        sequence = list(task.start)
        for edit in best.payload['mutations']:
            sequence[edit['position']] = edit['base']
        phase = 'optimizer'
        from nucleobench import optimizations
        reference = request['reference']
        cls = optimizations.get_optimization(reference['name'])
        args = dict(reference['parameters'])
        for key in ('rng_seed', 'rnd_seed'):
            if key in inspect.signature(cls).parameters:
                args[key] = seed
        def score_only(sequences):
            with torch.inference_mode():
                return model(sequences)
        oracle = ScoreOnlyOracle(score_only, model.vocab)
        designer = cls(model_fn=oracle, start_sequence=''.join(sequence), positions_to_mutate=task.positions, **args)
        emit({'event': 'optimizer_initialized', 'parameters': args})
        # Preserve upstream state/schedulers and avoid repeated constructor/run overhead.
        if reference['name'] != 'dummy':
            designer.run(n_steps=request['budget'])
        else:
            for step in range(request['budget']):
                designer.run(n_steps=1)
                # Dummy/random optimizer has no internal scoring; score its proposal.
                with torch.inference_mode():
                    oracle(designer.get_samples(1))
                emit({'event': 'optimizer_step', 'step': step+1})
        emit({'event': 'finished', 'reason': 'optimizer_returned'})
    except BudgetExhausted:
        emit({'event': 'finished', 'reason': 'evaluation_budget'})


if __name__ == '__main__':
    main()
