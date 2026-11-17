"""`./bench slurm <experiment> --budget N`: write a Slurm job that runs the experiment; submit it with --submit.

On clusters whose login nodes stop long processes, an experiment has to run inside a job. The job is one command,
`./bench run <experiment> --yes --budget N`: it starts the gateway, runs, exports the record and rebuilds the page.
It is resumable (finished runs are skipped), and `touch runs/<experiment>/_STOP` drains it. The resource lines come
from [slurm] in bench.toml.
"""
from __future__ import annotations

import shutil
import subprocess

from . import experiment as E
from . import paths as P
from . import ui

TEMPLATE = """#!/bin/bash
#SBATCH --job-name=bench-{name}
#SBATCH --partition={partition}
{qos}{gres}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output=runs/slurm_{name}_%j.out
# Written by `./bench slurm {name} --budget {budget}`. The job may spend up to ${budget} on the model, then stops
# starting runs. Nothing here uses a GPU: a gres line is present only where the account's QOS demands one.
set -u
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
./bench run {name} --yes --budget {budget} --parallel {parallel}
echo "bench run ended with status $? at $(date '+%F %T')"
"""


def write(name: str, budget: float, parallel: int | None, submit: bool) -> int:
    exp = E.load(name)
    s = P.settings().get("slurm", {})
    script = P.RUNS / f"{name}.sbatch"
    script.parent.mkdir(exist_ok=True)
    script.write_text(TEMPLATE.format(
        name=name, budget=f"{budget:g}", parallel=parallel or exp.parallel, partition=s.get("partition", "long"),
        qos=f"#SBATCH --qos={s['qos']}\n" if s.get("qos") else "", gres=f"#SBATCH --gres={s['gres']}\n" if s.get("gres") else "",
        cpus=s.get("cpus", 16), mem=s.get("mem", "32G"), time=s.get("time", "24:00:00")))
    rel = script.relative_to(P.ROOT)
    ui.ok(f"job script written: {rel}")
    if s.get("gres"):
        ui.warn(f"it reserves {s['gres']} for CPU work because the QOS '{s.get('qos')}' requires it: that is your allocation to spend")
    if not submit:
        ui.note(f"check it without starting anything:  sbatch --test-only {rel}")
        ui.note(f"submit it:                           sbatch {rel}     (or: ./bench slurm {name} --budget {budget:g} --submit)")
        return 0
    if not shutil.which("sbatch"):
        ui.fail("sbatch is not on this machine")
        return 1
    return subprocess.run(["sbatch", str(rel)], cwd=P.ROOT).returncode
