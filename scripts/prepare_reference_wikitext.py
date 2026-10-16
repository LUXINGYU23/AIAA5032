"""Prepare pinned real Wikipedia Parquet for the fixed CUDA trainer.

Run tokenizer training separately using tasks/training/reference/prepare.py in
its pinned evaluator image, then copy tokenizer/ to the holdout cache.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from prepare_wikitext import download, normalized, sha, source_rows


def prepare(lock_path, cache, output):
    lock = json.loads(lock_path.read_text())
    if output.exists():
        raise ValueError('use a fresh output directory; never overwrite prepared data')
    cache = cache / lock['revision']
    cache.mkdir(parents=True, exist_ok=True)
    sources = {prefix: download(lock, next(x for x in lock['shards']
                if Path(x['path']).name.startswith(prefix)), cache)
               for prefix in ('train-', 'validation-', 'test-')}
    manifest = {'schema': 'research_loop.reference-wikitext.v1', 'source': lock,
        'synthetic': False, 'train_selection': 'all nonempty rows of first pinned training shard',
        'tokenizer': 'reference BPE 8192 fitted on development training data only',
        'evaluation': 'fixed 20971520-token stream; small validation/test splits cycle deterministically',
        'preparation_sha256': sha(Path(__file__)), 'splits': {}}
    seen = set()
    for split, prefix, dest in [('train', 'train-', 'development/data/shard_00000.parquet'),
            ('validation', 'validation-', 'development/data/shard_06542.parquet'),
            ('holdout', 'test-', 'holdout/data/shard_06542.parquet')]:
        target = output / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        texts, skipped = [], 0
        for _, text in source_rows(sources[prefix]):
            norm = normalized(text)
            if not norm:
                continue
            if len(norm) >= 200:
                import hashlib
                fingerprint = hashlib.sha256(norm.encode()).digest()
                if fingerprint in seen:
                    skipped += 1
                    continue
                seen.add(fingerprint)
            texts.append(text)
        pq.write_table(pa.table({'text': texts}), target, row_group_size=1024)
        manifest['splits'][split] = {'path': dest, 'sha256': sha(target), 'rows': len(texts),
                                    'bytes': sum(len(t.encode()) for t in texts), 'duplicates_removed': skipped}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest['splits'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock', type=Path, default=Path('configs/data/wikitext103.lock.json'))
    parser.add_argument('--cache', type=Path, default=Path('.cache/datasets/wikitext103'))
    parser.add_argument('--output', type=Path, default=Path('data/training-reference-wikitext'))
    args = parser.parse_args()
    prepare(args.lock, args.cache, args.output)
