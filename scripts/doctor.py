"""Inspect prerequisites without exposing credentials or contacting a model."""
import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from research_loop.agents import load_env
from research_loop.runner import validate_config
from research_loop.tasks import make_task

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=Path, default=Path('configs/coloring_local.json'))
args = parser.parse_args()
load_env(Path('.env'))
config = json.loads(args.config.read_text())
validate_config(config)
checks = {}
try:
    task = make_task(config['task'])
    checks['task_data'] = True
except Exception as exc:
    checks['task_data'] = str(exc)
agent = config.get('agent', {})
if agent.get('backend') == 'pi':
    node = agent.get('node') or os.environ.get('RESEARCH_NODE') or shutil.which('node')
    checks['node_24_plus'] = bool(node) and int(subprocess.check_output([node, '-p', 'process.versions.node.split(".")[0]'], text=True)) >= 24
    checks['built_worker'] = Path('harnesses/pi/dist/main.js').is_file()
    checks['api_key_present'] = bool(os.environ.get(agent.get('api_key_env', 'DEEPSEEK_API_KEY')))
    if agent.get('isolation') == 'macos':
        checks['macos_seatbelt'] = platform.system() == 'Darwin' and bool(shutil.which('sandbox-exec'))
    else:
        checks['docker'] = bool(shutil.which('docker'))
        checks['qemu'] = bool(shutil.which('qemu-system-aarch64') or shutil.which('qemu-system-x86_64'))
        checks['guest_image_note'] = 'Build and smoke the task image separately; tool presence does not establish image readiness.'
print(json.dumps(checks, indent=2))
raise SystemExit(0 if all(value is True for key, value in checks.items() if not key.endswith('_note')) else 1)
