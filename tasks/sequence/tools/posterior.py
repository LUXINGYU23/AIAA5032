"""Bounded fixed-posterior queries; no model/oracle imports."""
import json
import sys

from research_loop.contracts import Candidate, digest
from research_loop.surrogate import GaussianProcess


def admit(payload, bases):
    if not isinstance(payload, dict) or set(payload) != {'mutations'} or not isinstance(payload['mutations'], list):
        raise ValueError('expected a complete start-relative mutations array')
    changes = {}
    for edit in payload['mutations']:
        if not isinstance(edit, dict) or set(edit) != {'position','base'}:
            raise ValueError('each edit needs position and base')
        p, b = edit['position'], edit['base']
        if type(p) is not int or p not in bases or p in changes or b not in ('A','C','G','T') or b == bases[p]:
            raise ValueError('invalid, repeated, noneditable or unchanged edit')
        changes[p] = b
    return Candidate({'mutations':[{'position':p,'base':b} for p,b in sorted(changes.items())]},
                     [float('ACGT'.index(changes.get(p,b))) for p,b in sorted(bases.items())])


def execute(context, action, params):
    if 'payload_json' in context:
        snapshot_id = context['snapshot_id']
        decoded = json.loads(context['payload_json'])
        if digest(decoded) != snapshot_id or decoded['observed_cut'] != context['observed_cut']:
            raise ValueError('posterior snapshot integrity mismatch')
        context = {**decoded, 'snapshot_id':snapshot_id}
    if context['schema'] != 'research_loop.sequence-research.v1' or params['snapshot_id'] != context['snapshot_id']:
        raise ValueError('stale or invalid posterior snapshot')
    body = {k:v for k,v in context.items() if k != 'snapshot_id'}
    if digest(body) != context['snapshot_id']:
        raise ValueError('posterior snapshot integrity mismatch')
    bases = {int(p):b for p,b in context['task']['editable_bases'].items()}
    gp = GaussianProcess.from_snapshot(context['posterior'])
    excluded = set(context['excluded_ids'])
    if action == 'query':
        payloads = params['candidates']
        if not isinstance(payloads,list) or not 1 <= len(payloads) <= 64:
            raise ValueError('query expects 1 to 64 candidates')
        candidates = [admit(p,bases) for p in payloads]
        rankings = {r['id']:r for r in gp.rank(candidates)}
        return {'snapshot_id':context['snapshot_id'], 'predictions':[
            {**rankings[c.id], 'already_measured_or_proposed':c.id in excluded} for c in candidates],
                'note':'Fixed GP predictions only; no real evaluation.'}
    raise ValueError('unknown research action')


if __name__ == '__main__':
    request = json.load(sys.stdin)
    print(json.dumps(execute(request['context'],request['action'],request['params'])))
