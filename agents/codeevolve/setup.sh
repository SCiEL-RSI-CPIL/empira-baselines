#!/usr/bin/env bash
# CodeEvolve (inter-co/science-codeevolve @ frameworks/codeevolve/src, commit c077959e) in its own
# Python 3.13 venv (pyproject: requires-python >= 3.13.5). The setuptools build writes build/ and
# src/codeevolve.egg-info into the source tree, so the pinned commit is exported (git archive) to a
# temporary directory and installed NON-editable from there; frameworks/codeevolve/src is never written.
# Only the core dependencies are installed (httpx, numpy, openai, psutil, PyYAML); the optional
# [benchmarks] extras serve the repo's own problem evaluators, which are not used (suite tasks are
# evaluated by .venv through harness.task). Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/frameworks/codeevolve/src"
VENV="$ROOT/frameworks/codeevolve/.venv"
PIN=c077959e1ab24b060aaa6d4c563bca2e9cbe8617
HEAD=$(git -C "$SRC" rev-parse HEAD)
[ "$HEAD" = "$PIN" ] || { echo "frameworks/codeevolve/src is at $HEAD, expected $PIN" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.13 "$VENV"
"$VENV/bin/python" - <<'PY'
import sys
assert sys.version_info >= (3, 13, 5), f"CodeEvolve needs Python >= 3.13.5, got {sys.version}"
PY
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git -C "$SRC" archive "$PIN" | tar -x -C "$TMP"
VIRTUAL_ENV="$VENV" uv pip install -q --reinstall-package codeevolve "$TMP"
"$VENV/bin/python" - <<'PY'
import sys, codeevolve, openai, numpy, psutil, yaml, httpx
from codeevolve.cli import main
from codeevolve.evolution import codeevolve_loop
print("codeevolve", codeevolve.__version__, "at", codeevolve.__file__)
print("python", sys.version.split()[0], "openai", openai.__version__, "numpy", numpy.__version__)
PY
