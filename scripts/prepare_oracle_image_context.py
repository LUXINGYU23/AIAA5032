"""Create an explicit, credential-free Docker context from verified public source."""
import argparse
from pathlib import Path
import shutil
import subprocess
from research_loop.preparation.source import require_clean_revision
from research_loop.preparation.constants import UPSTREAM_COMMIT

parser=argparse.ArgumentParser()
parser.add_argument('--source',type=Path,default=Path('data/nucleobench'))
parser.add_argument('--output',type=Path,default=Path('.cache/sequence-evaluator-build'))
args=parser.parse_args()
require_clean_revision(args.source.resolve(),UPSTREAM_COMMIT)
if args.output.exists():
    raise SystemExit('Use a new output directory; existing build contexts are not overwritten')
args.output.mkdir(parents=True)
resources=Path('tasks/sequence/resources/evaluator')
shutil.copyfile(resources/'Dockerfile.fresh',args.output/'Dockerfile')
shutil.copyfile(resources/'requirements.oracle.txt',args.output/'requirements.oracle.txt')
# A clean checkout can still contain ignored datasets, caches or private files.
# Copy only the pinned checkout's tracked regular files into the image context.
tracked = subprocess.check_output(['git','-C',str(args.source),'ls-files','-z']).decode().split('\0')
for name in filter(None, tracked):
    source_file = args.source / name
    if source_file.is_symlink():
        raise ValueError(f'Unexpected symlink in official source: {name}')
    target = args.output / 'official-source' / name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source_file,target)
print(args.output.resolve())
