#!/usr/bin/env bash
# LoongFlow (baidu-baige/LoongFlow @ frameworks/loongflow/src, pinned 945c78bc): Python 3.12 venv with the
# repo's locked dependencies (uv.lock exported read-only with `uv export --frozen`, no dev group; the
# lock's Tsinghua mirror index is not used, versions come from PyPI). The checkout's `src/` (package
# `loongflow`) and repo root (package `agents`, the math agent) are put on sys.path with a .pth file,
# i.e. the pinned checkout is used in place without an in-tree build. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/frameworks/loongflow/src"
VENV="$ROOT/frameworks/loongflow/.venv"
EXPECTED=945c78bc1554f8281aac40320b3599bd68d528d7
HEAD=$(git -C "$SRC" rev-parse HEAD)
[ "$HEAD" = "$EXPECTED" ] || echo "WARNING: $SRC is at $HEAD, expected $EXPECTED" >&2
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
(cd "$SRC" && uv export --frozen --no-emit-project --no-hashes --no-dev --no-header -q) > "$VENV/requirements.lock.txt"
VIRTUAL_ENV="$VENV" uv pip install -q --index-url https://pypi.org/simple -r "$VENV/requirements.lock.txt"
SITE=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
printf '%s\n%s\n' "$SRC/src" "$SRC" > "$SITE/loongflow_src.pth"
"$VENV/bin/python" - <<PY
import loongflow, litellm
from loongflow.framework.pes.base_runner import BasePESRunner  # noqa: F401
from agents.math_agent.math_evolve_agent import MathPESAgent  # noqa: F401
print("loongflow ok:", loongflow.__file__)
PY
