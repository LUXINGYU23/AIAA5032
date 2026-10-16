"""Fetch digest-pinned native coloring inputs; keep all data outside source control."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    lock = json.loads(Path('configs/data/coloring.lock.json').read_text())
    root = Path('data/coloring/native')
    for name, expected in lock['files'].items():
        path = root/name
        raw = path.read_bytes() if path.exists() else urlopen(lock['base_url']+name, timeout=120).read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'coloring input digest mismatch: {name}')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(raw)
    print('Prepared pinned native inputs: 5 public development graphs and 7 sealed optimization graphs.')


if __name__ == '__main__':
    main()
