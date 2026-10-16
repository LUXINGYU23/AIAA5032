"""Publish measured evidence and a frozen posterior, never holdout information."""
from .contracts import digest, canonical


def research_context(task, state, accepted, instance):
    history = state['observations']
    gp = state['gp']
    by_id = {o['candidate']['id']: o['candidate']['features'] for o in history if o['status'] == 'ok'}
    context = {'schema':'research_loop.sequence-research.v1', 'observed_cut':len(history),
               'task':task.describe(), 'history_digest':digest(history),
               'seed':state['config'].get('seed', 0) + 100 * len(history) + instance,
               'observations':[{'candidate':o['candidate'], 'utility':o['utility'], 'status':o['status'], 'research_annotations':o.get('research_annotations',[o['candidate']['rationale']])} for o in history],
               'excluded_ids':[o['candidate']['id'] for o in history] + [c.id for c in accepted],
               'posterior':{'state':gp, 'features':[by_id[key] for key in gp['training_ids']]}}
    if state['config'].get('agent',{}).get('research_profile') == 'comprehensive':
        context['paired_start'] = {'start_sequence':task.start,'editable_positions':task.positions}
    # Preserve exact Python numeric serialization across the Node transport.
    return {'observed_cut':len(history), 'seed':context['seed'],
            'snapshot_id':digest(context), 'payload_json':canonical(context)}


def compact_message(message, state, context=None):
    """Keep recent outcomes and leaders inline; complete evidence stays pageable."""
    history = state['observations']
    message = dict(message)
    message['task'] = {key:value for key,value in message['task'].items() if key in {'case','objective','rule'}}
    message['observed_cut'] = len(history)
    message['history_summary'] = [{key:value for key,value in row.items() if key != 'payload'}
                                  for row in message['history_summary'][-16:]]
    leaders = sorted((o for o in history if o['status']=='ok'), key=lambda o:(-o['utility'],o['candidate']['id']))[:4]
    message['leaders'] = [{'candidate_id':o['candidate']['id'], 'utility':o['utility']} for o in leaders]
    message['already_proposed'] = {'count':len(message['already_proposed']),
                                   'note':'The host and research tools exclude these drafts; unmeasured drafts are not evidence.'}
    message['history_access'] = 'get_trial_history retains all measured candidates at this observed_cut. Do not repeatedly read the full history.'
    if context is not None:
        message['surrogate_snapshot_id'] = context['snapshot_id']
        message['search_seed'] = context['seed']
    if state['config'].get('agent',{}).get('research_profile') == 'comprehensive':
        message['instructions'] = ('Act independently on measured evidence. Read the comprehensive task instructions and relevant skills. '
            'Use get_task_context and get_measured_history for exact data, compile_candidate_panel for your chosen designs. '
            'Submit exactly count distinct candidates via submit_candidates({"artifact_path":"candidates.json"}). '
            'Other researchers\' unmeasured proposals are private. Cross-session agreement is allowed; only measured candidates are excluded. '
            'query_surrogate gives optional frozen posterior predictions, never real scores. Preserve alternative hypotheses and concise persistent notes.')
        message['already_proposed'] = []
    return message
