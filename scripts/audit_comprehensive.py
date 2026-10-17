"""Independently reconstruct grid MLL, proposal frequency and both Gumbel draws."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse,unquote
import numpy as np
from research_loop.contracts import canonical,digest
from research_loop.provenance import source_identity
from research_loop.runner import run
from research_loop.storage import read_json
from research_loop.tasks import make_task


def audit(root):
    state=read_json(root/'state.json');cfg=state['config'];obs=state['observations'];task=make_task(cfg['task'])
    assert state['status']=='completed' and len(obs)==cfg['budget']==320
    assert state['source']['sha256']==source_identity()['sha256'] and state['task']==task.identity()
    assert task.manifest['model_init_args']['run_sanity_checks'] is False
    assert state['pending']=={} and len({o['candidate']['id'] for o in obs})==320
    assert [c.id for c in task.initial(np.random.default_rng(cfg['seed']))]==[o['candidate']['id'] for o in obs[:4]]
    for i,o in enumerate(obs):
        assert o['status']=='ok' and o['utility']==-o['metrics']['energy'] and o['metrics']['oracle']=='official'
        assert task.admit(o['candidate']['payload']).id==o['candidate']['id']
        assert o==read_json(root/'trials'/f'{i:04d}'/'observation.json')
    assert len(state['rounds'])==20 and [len(r['selected_ids']) for r in state['rounds']]==[12]+[16]*19
    numerical_checks=0;agreement=0
    for r in state['rounds']:
        start,end=r['trial_index'],r['batch_end'];pool=r['candidates'];ids={c['id'] for c in pool}
        assert len(pool)==len(ids)<=cfg['pool_size'] and not ids&{o['candidate']['id'] for o in obs[:start]}
        assert r['selected_ids']==[o['candidate']['id'] for o in obs[start:end]]
        for field,cut in [('gp_before',start),('gp_after',end)]:
            g=r[field];valid=obs[:cut]
            if len(valid)>256:
                best=sorted(valid,key=lambda o:(-o['utility'],o['candidate']['id']))[:64]
                recent=[o for o in valid if o not in best][-192:]
                valid=[o for o in valid if o in best+recent]
            assert [o['candidate']['id'] for o in valid]==g['training_ids']
            x=np.array([o['candidate']['features'] for o in valid]);values=np.array([o['utility'] for o in valid])
            assert g['center']==values.mean() and g['scale']==max(values.std(),.1)
            assert g['noise_variance']==cfg['gp']['noise'] and g['beta']==cfg['gp']['beta']
            y=(values-g['center'])/g['scale'];scores=[]
            distance=np.mean(x[:,None]!=x[None,:],axis=2)
            for length in cfg['gp']['length_scale_grid']:
                k=np.exp(-distance/length)+(g['noise_variance']+1e-8)*np.eye(len(x))
                likelihood=float(-.5*y@np.linalg.solve(k,y)-.5*np.linalg.slogdet(k)[1]-.5*len(x)*np.log(2*np.pi))
                scores.append((likelihood,-length))
                recorded=next(v for v in g['fit_diagnostics'] if v['length_scale']==length)
                assert np.isclose(recorded['log_marginal_likelihood'],likelihood,atol=1e-6)
                numerical_checks+=1
            assert g['length_scale']==-max(scores)[1]
            k=np.exp(-distance/g['length_scale'])+(g['noise_variance']+1e-8)*np.eye(len(x))
            assert np.allclose(np.array(g['cholesky'])@np.array(g['cholesky']).T,k,atol=1e-8)
            assert np.allclose(k@np.array(g['alpha']),y,atol=1e-5)
            q=np.array([c['features'] for c in pool]);cross=np.exp(-np.mean(q[:,None]!=x[None,:],axis=2)/g['length_scale'])
            mu=g['center']+g['scale']*cross@np.linalg.solve(k,y)
            sd=g['scale']*np.sqrt(np.maximum(1-(cross*np.linalg.solve(k,cross.T).T).sum(axis=1),1e-12))
            expected={c['id']:(m,s,m+g['beta']*s) for c,m,s in zip(pool,mu,sd)}
            for p in r['predictions' if field=='gp_before' else 'predictions_after']:
                assert np.allclose([p['mean'],p['std'],p['ucb']],expected[p['id']],rtol=1e-7,atol=1e-5)
                numerical_checks+=3
        if cfg['method']=='bo':
            assert r['selected_ids']==[p['id'] for p in sorted(r['predictions'],key=lambda p:(-p['ucb'],p['id']))[:len(r['selected_ids'])]]
            continue
        occurrences=r['proposal_occurrences'];counts=Counter(c['id'] for c in occurrences);a=r['acquisition']
        submitted=[task.admit(c['payload']).id for instance in state['pi']['instances'].values() for c in instance['completed'][str(start)]]
        assert submitted==[c['id'] for c in occurrences] and len(occurrences)==cfg['proposal_samples']
        assert a['valid_occurrences']==len(occurrences)
        assert a['reservoir']==[{'id':key,'count':counts[key],'q0':counts[key]/len(occurrences)} for key in sorted(counts)]
        agreement+=sum(n-1 for n in counts.values())
        for o in obs[start:end]:
            assert o['research_annotations']==[json.loads(c['rationale']) for c in occurrences if c['id']==o['candidate']['id']]
        def seed(keys,phase):
            value={'seed':cfg['seed'],'history_size':start,'candidate_ids':keys,'phase':phase}
            return int.from_bytes(hashlib.sha256(canonical(value).encode()).digest()[:8],'big')
        keys=sorted(counts)
        if len(keys)>cfg['pool_size']:
            pool_seed=seed(keys,'bo_pool_maintenance');assert pool_seed==a['pool_seed']
            logits=np.log([counts[key]/len(occurrences) for key in keys])+np.random.default_rng(pool_seed).gumbel(size=len(keys))
            keys=sorted(keys[i] for i in np.argsort(logits)[::-1][:cfg['pool_size']])
        assert keys==[c['id'] for c in pool]
        predictions={p['id']:p['ucb'] for p in r['predictions']};values=np.array([predictions[key] for key in keys])
        med=np.median(values);scale=1.4826*np.median(np.abs(values-med))
        if scale<=1e-12:scale=values.std()
        z=np.zeros(len(keys)) if scale<=1e-12 else np.clip((values-med)/(scale+1e-12),-cfg['tilt']['z_clip'],cfg['tilt']['z_clip'])
        masses=np.array([counts[key] for key in keys],float);masses/=masses.sum()
        logits=cfg['tilt']['alpha']*np.log(masses+1e-12)+cfg['tilt']['eta']*z
        p=np.exp(logits-logits.max());p/=p.sum()
        assert np.allclose(p,[v['probability'] for v in a['probabilities']],atol=1e-12)
        selection_seed=seed(keys,'tilted_selection');assert selection_seed==a['selection_seed']
        draws=np.log(p)+np.random.default_rng(selection_seed).gumbel(size=len(keys))
        assert r['selected_ids']==[keys[i] for i in np.argsort(draws)[::-1][:len(r['selected_ids'])]]
    contexts=panels=0
    for path in (root/'pi').glob('*/round-*-attempt-*.json'):
        turn=read_json(path);ref=turn['history_view'];raw=Path(unquote(urlparse(ref['uri']).path)).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==ref['sha256']
        bound=json.loads(raw)['research_context'];data=json.loads(bound['payload_json']);cut=turn['history_to_seq']
        assert digest(data)==bound['snapshot_id'] and data['history_digest']==digest(obs[:cut])
        assert data['excluded_ids']==[o['candidate']['id'] for o in obs[:cut]]
        expected=[{'candidate':o['candidate'],'utility':o['utility'],'status':o['status'],
                   'research_annotations':o.get('research_annotations',[o['candidate']['rationale']])} for o in obs[:cut]]
        assert data['observations']==expected
        by_id={o['candidate']['id']:o['candidate']['features'] for o in obs[:cut] if o['status']=='ok'}
        assert data['posterior']['features']==[by_id[key] for key in data['posterior']['state']['training_ids']]
        assert data['paired_start']=={'start_sequence':task.start,'editable_positions':task.positions}
        r=next(r for r in state['rounds'] if r['trial_index']==cut)
        assert data['posterior']['state']==r['gp_before'] and json.loads(turn['message'])['already_proposed']==[]
        contexts+=1
    for turn in state.get('pi',{}).get('turns',[]):
        if turn['submission_status']!='accepted':continue
        assert len(turn['submitted_artifacts'])==1
        a=turn['submitted_artifacts'][0];raw=(root/'pi'/turn['profile_id']/a['snapshot_path']).read_bytes()
        assert len(raw)==a['size_bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
        rows=json.loads(raw)['candidates'];saved=state['pi']['instances'][turn['profile_id']]['completed'][str(turn['history_to_seq'])]
        assert [task.admit({'mutations':c['mutations']}).id for c in rows]==[task.admit(c['payload']).id for c in saved]
        assert [canonical({k:v for k,v in row.items() if k!='mutations'}) for row in rows]==[row['rationale'] for row in saved]
        assert len({task.admit(c['payload']).id for c in saved})==len(saved)
        panels+=1
    before=state['agent_usage'];resumed=run(cfg,root,resume=True)
    assert resumed['observations']==obs and resumed['agent_usage']==before
    return {'status':'passed','evaluations':320,'batches':20,'numerical_checks':numerical_checks,'cross_session_agreement_occurrences':agreement,
            'contexts_checked':contexts,'panel_snapshots_checked':panels,'no_extra_calls_on_completed_resume':True,'source_sha256':state['source']['sha256']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.root),indent=2)+'\n');print(a.output)
