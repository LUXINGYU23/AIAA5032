"""Score-only interface and allowlist for official black-box DNA baselines."""

BLACK_BOX_METHODS = frozenset({
    'adabeam', 'adalead', 'directed_evolution', 'simulated_annealing',
    'beam_search', 'beam_search_unordered', 'dummy',
})


def validate_reference(reference):
    if not isinstance(reference, dict) or set(reference) != {'name', 'parameters'}:
        raise ValueError('invalid official black-box optimizer configuration')
    name, parameters = reference['name'], reference['parameters']
    if name not in BLACK_BOX_METHODS or not isinstance(parameters, dict):
        raise ValueError('only official black-box optimizers are supported')
    if set(parameters) & {'model_fn', 'start_sequence', 'positions_to_mutate'}:
        raise ValueError('official task identity may not be overridden')
    if name == 'directed_evolution' and parameters.get('use_tism', False) is not False:
        raise ValueError('black-box directed evolution requires use_tism=false')
    if name == 'beam_search' and parameters.get('init_order_method') not in {'sequential', 'random'}:
        raise ValueError('black-box ordered beam requires sequential or random ordering')


class ScoreOnlyOracle:
    """Expose sequence scores and alphabet, with no model/gradient/tensor interface."""
    __slots__ = ('_score', 'vocab')

    def __init__(self, score, vocab):
        self._score = score
        self.vocab = list(vocab)

    def __call__(self, sequences):
        return self._score(sequences)
