#!/usr/bin/env bash
# ShinkaEvolve (SakanaAI/ShinkaEvolve @ frameworks/shinka/src, pinned 9912af12): Python 3.12 venv
# (pyproject: requires-python >=3.10, classifiers up to 3.12) with a NON-editable install of the pinned
# commit. The setuptools build writes build/ and *.egg-info next to pyproject.toml, so the package is
# built from a `git archive` copy of HEAD in a temporary directory; frameworks/shinka/src is never written.
# Installs the [project.dependencies] of pyproject.toml (no extras; wandb is optional and unused). Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$ROOT/frameworks/shinka/.venv"
SRC="$ROOT/frameworks/shinka/src"
PIN=9912af12d423504b8d580f4179fd15f5f88b8c50
COMMIT=$(git -C "$SRC" rev-parse HEAD)
[ "$COMMIT" = "$PIN" ] || { echo "frameworks/shinka/src is at $COMMIT, expected $PIN" >&2; exit 1; }

[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
if ! "$VENV/bin/python" -c "import shinka, sys; sys.exit(0 if open('$VENV/.shinka_commit').read().strip() == '$PIN' else 1)" 2>/dev/null; then
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  git -C "$SRC" archive "$PIN" | tar -x -C "$TMP"
  VIRTUAL_ENV="$VENV" uv pip install -q "$TMP"
  echo "$PIN" > "$VENV/.shinka_commit"
fi
"$VENV/bin/python" - <<'PY'
import sys
import shinka
from shinka.core import ShinkaEvolveRunner, EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig
from shinka.llm.providers.model_resolver import resolve_model_backend
r = resolve_model_backend("local/anthropic/claude-haiku-5.5@http://127.0.0.1:8790/run/x/v1?api_key_env=OPENAI_API_KEY")
assert r.provider == "local_openai", r
print("shinka ok:", sys.version.split()[0], "shinka", shinka.__version__, shinka.__file__)
PY
