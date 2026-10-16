"""Materialize the common pinned image layers into digestable per-task recipes."""
import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
common = Path('tasks/common/Dockerfile').read_text()
for kind in ('coloring', 'sequence', 'training'):
    extra = ('RUN pip install --no-cache-dir --no-deps torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu \\\n'
             '    && pip install --no-cache-dir torch==2.6.0+cpu\n'
             if kind == 'training' else '')
    if kind == 'sequence':
        extra = ("RUN sed -i 's|http://deb.debian.org|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends "
                 'bedtools ca-certificates curl file git jq mafft poppler-utils ripgrep samtools seqkit '
                 '&& rm -rf /var/lib/apt/lists/*\n'
                 'COPY requirements.lock /tmp/sequence-requirements.lock\n'
                 'RUN pip install --no-cache-dir -r /tmp/sequence-requirements.lock\n')
    expected = (common.replace('numpy==2.2.6','numpy==2.2.5') if kind == 'coloring' else common) + extra + f'LABEL research.task="{kind}"\n'
    target = Path(f'tasks/{kind}/resources/harness/image/Dockerfile')
    if args.check:
        if target.read_text() != expected:
            raise SystemExit(f'{target} drifted from common image; run this script without --check')
    else:
        target.write_text(expected)
