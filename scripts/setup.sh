#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${PYTHON:=python3.12}"
: "${PNPM:=pnpm}"
: "${SETUP_EXTRAS:=test}"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 12), "Python 3.12+ is required"'
node -e 'if (Number(process.versions.node.split(".")[0]) < 24) throw Error("Node.js 24+ is required")'
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install -e ".[${SETUP_EXTRAS}]"
"$PNPM" --dir harnesses/pi install --frozen-lockfile
"$PNPM" --dir harnesses/pi run build
printf '%s\n' 'Installed. Run make test; see README.md for task data and isolation setup.'
