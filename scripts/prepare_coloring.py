"""Fetch a revision- and digest-pinned PUBLIC graph set and create a fixed local split."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

URL = 'https://huggingface.co/datasets/RSI-Exam/RSI-Exam/resolve/66f54935eaa576e27dae446f74c2ce17875c14da/johnson1991_leighton_graph_coloring/environment/data/visible.json'
SHA256 = '588d3225cf3c92b22f44bcfa2a32dba35300cd3669335fff7ee3cecf02b147c8'

def main():
    root = Path('data/coloring')
    root.mkdir(parents=True, exist_ok=True)
    raw_path = root / 'visible.json'
    raw = raw_path.read_bytes() if raw_path.exists() else urlopen(URL, timeout=120).read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('public graph download digest mismatch')
    raw_path.write_bytes(raw)
    data = json.loads(raw)
    graphs = data['instances'] if isinstance(data, dict) else data
    if len(graphs) != 5:
        raise ValueError('expected five pinned public graphs')
    (root / 'public_split.json').write_text(json.dumps({'development': graphs[:3], 'holdout': graphs[3:]}))
    (root / 'provenance.json').write_text(json.dumps({'url': URL, 'sha256': SHA256,
        'development': [g['name'] for g in graphs[:3]], 'holdout': [g['name'] for g in graphs[3:]],
        'note': 'Local split of public data, not the official hidden benchmark'}, indent=2)+'\n')
    print('Prepared public development=3 / local holdout=2 graphs')

if __name__ == '__main__':
    main()
