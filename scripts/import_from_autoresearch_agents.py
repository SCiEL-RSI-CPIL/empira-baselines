#!/usr/bin/env python3
"""One-off: seed results/main/ with the runs of these seven agents made in the autoresearch-agents campaign.

    python3 scripts/import_from_autoresearch_agents.py ../autoresearch-agents

That campaign ("main", October and November 2026) ran 99 workflows under the same harness and protocol; this
repository continues it for the five selected ones. What is taken over, with the standing it had there:

  final       runs made with the integration as it is in this repository (ShinkaEvolve's six)
  set aside   runs made before a fix to the integration or to the harness. They are history: shown on the page
              with the reason, not counted, and `./bench run main` runs their jobs again.

Runs on tasks that were dropped from the campaign are not taken over. The two controls are called
baseline_hillclimb and baseline_bestofn there, hillclimb and bestofn here; run ids are renamed accordingly.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import export as X  # noqa: E402
from pipeline import paths as P  # noqa: E402
from pipeline import tasks as T  # noqa: E402

RENAME = {"baseline_hillclimb": "hillclimb", "baseline_bestofn": "bestofn"}
AGENTS = {"shinka", "gepa", "codeevolve", "loongflow", "adaevolve", *RENAME}


def main(src: Path) -> None:
    wanted = set(T.task_set("main")) | set(T.task_set("language"))
    n = {"final": 0, "set_aside": 0}
    for index, raw, standing in ((src / "results/main/index.csv", src / "runs/main", "final"),
                                 (src / "results/main_superseded/index.csv", src / "runs/main_superseded", "set_aside")):
        for row in csv.DictReader(open(index)):
            if row["agent"] not in AGENTS or row["task"] not in wanted:
                continue
            if standing == "final" and row["analysis"] != "final":
                continue
            old = row["run_id"]
            agent = RENAME.get(row["agent"], row["agent"])
            rid = f"main.{agent}.{row['task']}.s{old.rsplit('.s', 1)[1]}"
            rec = index.parent / old
            result = json.loads((rec / "result.json").read_text())
            rows = P.read_jsonl(rec / "evals.jsonl")
            result["log_tail"] = (result.get("log_tail") or "").replace(str(src), ".")      # paths of the source checkout
            for r in rows:
                r["error"] = (r.get("error") or "").replace(str(src), ".")
            result.update({"run_id": rid, "agent": agent, "campaign": "main", "started": rows[0].get("t") if rows else None,
                           "imported_from": f"autoresearch-agents {index.parent.name}/{old}"})
            reason = "" if standing == "final" else row["analysis"].removeprefix("set aside: ").replace("eval/supersede.py", "the campaign's redo rules")
            dest = P.RESULTS / "main" / ("_set_aside" if standing == "set_aside" else "") / rid
            cand = raw / old / "candidates"
            X.write_record(dest, result, rows, cand if cand.is_dir() else None, standing, reason)
            n[standing] += 1
    seeds = json.loads((src / "eval/seed_scores.json").read_text())
    mine = P.read_json(P.RESULTS / "seed_scores.json", {}) or {}
    for t in sorted(wanted):
        if t in seeds and t not in mine:
            mine[t] = {k: seeds[t].get(k) for k in ("score", "combined_score", "valid", "direction", "eval_seconds")}
    (P.RESULTS / "seed_scores.json").write_text(json.dumps(dict(sorted(mine.items())), indent=1) + "\n")
    total = X.write_index("main")
    print(f"imported {n['final']} final and {n['set_aside']} set-aside runs; results/main/index.csv has {total} rows; "
          f"{len(mine)} starting-program scores in results/seed_scores.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent / "autoresearch-agents")
