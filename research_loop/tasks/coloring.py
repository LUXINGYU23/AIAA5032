"""Complete Python graph-coloring methods, admitted before isolated native scoring."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import math
import re
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

from ..contracts import Candidate, digest
from .coloring_execution import execute_method, runtime_identity

PACKAGE = Path(__file__).resolve().parents[2] / 'tasks/coloring'
MAX_SOURCE_BYTES = 1024 * 1024
FEATURE_DIM = 256


def method_files(source: bytes) -> dict[str, str]:
    """Read without extraction; archive metadata is never candidate identity."""
    files, total = {}, 0
    try:
        with tarfile.open(fileobj=io.BytesIO(source), mode='r:') as archive:
            for member in archive:
                if member.isdir():
                    continue
                name = member.name
                if not member.isfile() or name in files or not safe_name(name):
                    raise ValueError('archive needs distinct relative Python files; links are forbidden')
                total += member.size
                if total > MAX_SOURCE_BYTES or len(files) >= 128:
                    raise ValueError('method exceeds 1 MiB or 128 files')
                files[name] = archive.extractfile(member).read().decode('utf-8')
    except (tarfile.TarError, UnicodeError) as exc:
        raise ValueError('method must be an uncompressed UTF-8 Python tar archive') from exc
    return files


def safe_name(name):
    return (isinstance(name, str) and len(name) <= 240 and '\\' not in name
            and not PurePosixPath(name).is_absolute()
            and all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', p) for p in name[:-3].split('/'))
            and name.endswith('.py'))


def source_features(files):
    """Frozen signed AST hashing: source only, no execution, outcomes or rationales."""
    values = np.zeros(FEATURE_DIM)
    for name, source in sorted(files.items()):
        tree = ast.parse(source, filename=name)
        for node in ast.walk(tree):
            token = type(node).__name__
            if isinstance(node, ast.Name):
                token += ':' + node.id
            elif isinstance(node, ast.Attribute):
                token += ':' + node.attr
            elif isinstance(node, ast.Constant):
                token += ':' + repr(node.value)
            hashed = hashlib.sha256(token.encode()).digest()
            values[int.from_bytes(hashed[:4], 'big') % FEATURE_DIM] += 1 if hashed[4] & 1 else -1
    values = np.sign(values) * np.log1p(np.abs(values))
    return (values / max(float(np.linalg.norm(values)), 1e-12)).tolist()


def validate_graph(graph):
    n, k = graph['n_vertices'], graph['target_k']
    if type(n) is not int or type(k) is not int or not 2 <= k <= n:
        raise ValueError('invalid graph dimensions')
    edges = []
    for edge in graph['edges']:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2 or any(type(v) is not int or not 0 <= v < n for v in edge) or edge[0] == edge[1]:
            raise ValueError('invalid graph edge')
        edges.append(tuple(sorted(edge)))
    if len(set(edges)) != len(edges) or graph.get('n_edges', len(edges)) != len(edges):
        raise ValueError('duplicate edges or n_edges mismatch')
    return {**graph, 'edges': [list(e) for e in edges], 'n_edges': len(edges)}


def fixture_data():
    """Small explicit fixture; never used when native files are requested."""
    batches = []
    for split, sizes in [('public', (7, 11)), ('hidden', (13, 17))]:
        graphs = [validate_graph({'name': f'{split}-{n}', 'n_vertices': n, 'target_k': 2,
                  'edges': [[i, (i+1) % n] for i in range(n)], 'ref_max_iters': 20}) for n in sizes]
        anchors = {'floor_anchor': {'per_instance': [{'name': g['name'], 'conflicts': g['n_edges']} for g in graphs]},
                   'sota_anchor': {'per_instance': [{'name': g['name'], 'conflicts': 0} for g in graphs]}}
        batches.append(({'split': split, 'instances': graphs}, anchors))
    return batches


class ColoringTask:
    kernel = 'rbf'

    def __init__(self, config):
        self.config = dict(config)
        if set(config) - {'kind','data_mode','prepared_dir','execution','seconds_per_graph','evaluator_image'}:
            raise ValueError('unsupported coloring contract field; fixed-solver parameters were removed')
        self.seconds = float(config.get('seconds_per_graph', 45))
        if not math.isfinite(self.seconds) or not 0 < self.seconds <= 45:
            raise ValueError('seconds_per_graph must be in (0,45]')
        self.mode = config.get('data_mode', 'native')
        if self.mode == 'fixture':
            self.development, self.holdout = fixture_data()
            self.public = self.development[0]
        elif self.mode == 'native':
            root = Path(config.get('prepared_dir', 'data/coloring/native'))
            lock = json.loads((PACKAGE.parents[1]/'configs/data/coloring.lock.json').read_text())
            loaded = {}
            for name, sha in lock['files'].items():
                data = (root/name).read_bytes()
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(f'coloring data digest mismatch: {name}')
                loaded[name] = json.loads(data)
            self.public = loaded['environment/data/visible.json']
            self.development = (loaded['tests/heldout/hidden_data.json'], loaded['tests/heldout/hidden_anchors.json'])
            self.holdout = None
        else:
            raise ValueError('data_mode must be native or fixture')
        for data, anchors in [self.development] + ([self.holdout] if self.holdout else []):
            data['instances'] = [validate_graph(g) for g in data['instances']]
            if not data['instances']:
                raise ValueError('empty coloring split')
            for key in ('floor_anchor','sota_anchor'):
                if {r['name'] for r in anchors[key]['per_instance']} != {g['name'] for g in data['instances']}:
                    raise ValueError('anchor/graph identity mismatch')
        if self.holdout and {g['name'] for g in self.development[0]['instances']} & {g['name'] for g in self.holdout[0]['instances']}:
            raise ValueError('overlapping development and holdout')
        self.runtime = runtime_identity(config)

    def identity(self):
        return {'kind': 'coloring', 'contract': 'method-directory-v1', 'config': self.config,
                'sealed_optimization': digest(self.development), 'public':digest(self.public), 'holdout': digest(self.holdout),
                'runtime': self.runtime, 'features': 'signed-ast-log1p-l2-sha256-256-v1'}

    def describe(self):
        return {'kind': 'coloring', 'objective': 'Maximize mean clipped normalized conflict improvement at fixed target_k.',
                'candidate': {'files': 'Relative .py paths to UTF-8 source; solver.py defines solve(data).'},
                'submission': {'candidates': [{'artifact_path': 'candidates/0/methods.tar', 'rationale': 'Implemented change and evidence'}]},
                'interface': 'solve({instances:[{name,n_vertices,n_edges,edges,target_k,ref_max_iters},...]}) -> {colorings:[[int,...],...]} (assignments and per-graph {colors: [...]} also accepted)',
                'limits': {'source_bytes': MAX_SOURCE_BYTES, 'files':128, 'seconds_per_graph':self.seconds,
                           'cpus':2, 'memory_gib':12, 'dependencies':['Python standard library','NumPy 2.2.5']},
                'evaluation': {'graphs_per_evaluation':len(self.development[0]['instances']), 'data_mode':self.mode, 'protocol':'Seven sealed optimization graphs; five public development graphs; no independent holdout' if self.mode == 'native' else 'synthetic fixture',
                    'score':'mean(clip((floor_conflicts-conflicts)/(floor_conflicts-best_conflicts),0,1))',
                    'invalid_graph':'zero contribution; infrastructure or whole-method failures are invalid GP observations'},
                'features':'Frozen 256-dimensional signed AST hashing, not an LLM embedding.',
                'research_rule':'General algorithms only. No graph-specific answers. Only selected methods receive sealed scoring; public selfchecks are development diagnostics, not sealed evaluations.'}

    def admit(self, payload, rationale=''):
        if not isinstance(payload, dict) or set(payload) != {'files'} or not isinstance(payload['files'], dict):
            raise ValueError('candidate must contain files mapping')
        files = payload['files']
        if not 1 <= len(files) <= 128 or 'solver.py' not in files:
            raise ValueError('method needs solver.py and at most 128 Python files')
        if any(not safe_name(k) or not isinstance(v,str) for k,v in files.items()):
            raise ValueError('method needs safe relative Python names and text sources')
        if sum(len(v.encode('utf-8')) for v in files.values()) > MAX_SOURCE_BYTES:
            raise ValueError('method exceeds 1 MiB')
        try:
            features = source_features(files)
            tree = ast.parse(files['solver.py'])
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ValueError('method source does not parse') from exc
        if not any(isinstance(n, ast.FunctionDef) and n.name == 'solve' for n in tree.body):
            raise ValueError('solver.py must define solve(data)')
        return Candidate({'files': dict(sorted(files.items()))}, features, rationale)

    def initial(self, rng):
        helper = (PACKAGE/'workspace/methods/main/gc_lib.py').read_text()
        source = (PACKAGE/'workspace/methods/main/solver.py').read_text()
        alternative = (PACKAGE/'workspace/initial_solver.py').read_text()
        return [self.admit({'files':{'solver.py':s, 'gc_lib.py':helper}}, 'Fixed upstream starting method')
                for s in (source, alternative, source.replace('SEED = 20240617','SEED = 20240619'), source.replace('SEED = 20240617','SEED = 20240620'))]

    def sample(self, rng, parent=None):
        # Offline/BO sampling is an explicit seed family; Pi may edit every source file.
        files = dict((parent or self.initial(rng)[0].payload)['files'])
        source = files['solver.py']
        seed = int(rng.integers(1, 2**31))
        if re.search(r'^SEED = \d+', source, re.M):
            source = re.sub(r'^SEED = \d+', f'SEED = {seed}', source, flags=re.M)
        else:
            source = (PACKAGE/'workspace/methods/main/solver.py').read_text().replace('SEED = 20240617',f'SEED = {seed}')
            files = {'gc_lib.py': (PACKAGE/'workspace/methods/main/gc_lib.py').read_text()}
        files['solver.py'] = source
        return self.admit({'files': files}, 'Reference-engine seed-family proposal')

    def evaluate(self, candidate, workdir, *, holdout=False):
        candidate = self.admit(candidate.payload, candidate.rationale)
        if holdout and self.holdout is None:
            raise ValueError('native coloring uses all seven sealed graphs for optimization; no independent holdout is configured')
        data, anchors = self.holdout if holdout else self.development
        colors, execution = execute_method(candidate.payload['files'], data, Path(workdir), self.runtime, self.seconds)
        spec = importlib.util.spec_from_file_location('coloring_scoring', PACKAGE/'evaluator/scoring.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.evaluate(data, {'colorings':colors}, anchors)
        if not result['feasible'] or result['details']['n_feasible_instances'] == 0:
            raise RuntimeError('coloring method produced no valid measurement: '+result['reason'])
        return round(result['score'], 6), {'oracle':'native-normalized-coloring', 'split':'holdout' if holdout else 'sealed_optimization',
            'data_mode':self.mode, **result['details'], 'execution':execution}
