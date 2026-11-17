#!/usr/bin/env bash
# GEPA (gepa-ai/gepa @ arena pin, frameworks/gepa/src) in its own venv.
# Installs the pinned checkout (non-editable) plus the runtime pieces of its [full] extra that
# optimize_anything + the litellm reflection LM need (litellm pin range copied from pyproject;
# mlflow/wandb/datasets are optional trackers/loaders and are not needed here).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$ROOT/frameworks/gepa/.venv"
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
VIRTUAL_ENV="$VENV" uv pip install -q "$ROOT/frameworks/gepa/src" "litellm>=1.83.0,<1.92" "tqdm>=4.66.1" "cloudpickle>=3.0.0"
"$VENV/bin/python" -c "import gepa, gepa.optimize_anything as oa; print('gepa', gepa.__file__, oa.OptimizeAnythingConfig.__name__)"
