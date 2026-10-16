"""Create a source-only experiment snapshot; large local runtime inputs are linked."""
import argparse
import json
import shutil
from pathlib import Path
from research_loop.provenance import source_identity

parser=argparse.ArgumentParser();parser.add_argument('destination',type=Path)
args=parser.parse_args();root=Path(__file__).resolve().parents[1];destination=args.destination.resolve()
if destination.exists():raise SystemExit('snapshot destination already exists')
destination.mkdir(parents=True)
ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store')
for directory in ('research_loop','tasks','configs','scripts','tests','fixtures','docs'):
    shutil.copytree(root/directory,destination/directory,ignore=ignore)
for directory in ('src','dist'):
    shutil.copytree(root/'harnesses/pi'/directory,destination/'harnesses/pi'/directory,ignore=ignore)
for name in ('package.json','pnpm-lock.yaml','tsconfig.json'):
    shutil.copyfile(root/'harnesses/pi'/name,destination/'harnesses/pi'/name)
for name in ('pyproject.toml','AGENTS.md','LICENSE','THIRD_PARTY_NOTICES.md','README.md','Makefile'):
    shutil.copyfile(root/name,destination/name)
for name in ('.venv','.cache','data','harnesses/pi/node_modules'):
    (destination/name).symlink_to((root/name).resolve(),target_is_directory=True)
(destination/'source-manifest.json').write_text(json.dumps(source_identity(),indent=2)+'\n')
print(destination)
