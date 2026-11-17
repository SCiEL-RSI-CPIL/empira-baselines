#!/usr/bin/env bash
# SkyDiscover (skydiscover-ai/skydiscover @ frameworks/adaevolve/src, pinned 0d932b69), the framework AdaEvolve ships in.
# One venv (frameworks/adaevolve/.venv, Python 3.12).
# * Dependencies: the repo's own lock (uv.lock, [project.dependencies], no dev/extras) exported with
#   `uv export --frozen` (read-only; nothing is built or written inside src/).
# * The pinned checkout is put on the venv's sys.path with a .pth file (no in-tree build, so
#   frameworks/adaevolve/src stays pristine; package data such as prompt templates is read in place).
# Candidate programs never run in this venv (they are evaluated by the suite interpreter via
# harness.task.RunEvaluator), so the optional `math` extra is not needed. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/frameworks/adaevolve/src"
VENV="$ROOT/frameworks/adaevolve/.venv"
EXPECTED=0d932b690670a7e544388ad362e9876c8bd256a0
HEAD=$(git -C "$SRC" rev-parse HEAD)
[ "$HEAD" = "$EXPECTED" ] || echo "WARNING: $SRC is at $HEAD, expected $EXPECTED" >&2
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
(cd "$SRC" && uv export --frozen --no-emit-project --no-hashes --no-dev --no-header -q) > "$VENV/requirements.lock.txt"
VIRTUAL_ENV="$VENV" uv pip install -q -r "$VENV/requirements.lock.txt"
SITE=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$SRC" > "$SITE/skydiscover_src.pth"
"$VENV/bin/python" - <<PY
import skydiscover, openai, yaml, numpy
from skydiscover.optimize.search.route import get_discovery_controller  # noqa: F401
from skydiscover.optimize.search.adaevolve.controller import AdaEvolveController  # noqa: F401
from skydiscover.optimize.search.evox.controller import CoEvolutionController  # noqa: F401
print("skydiscover ok:", skydiscover.__file__, "openai", openai.__version__)
PY
