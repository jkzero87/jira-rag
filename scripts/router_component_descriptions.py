#!/usr/bin/env python3
"""As-of component descriptions for the tie-break prompt.

For each SPARK component with an empty JIRA description in
data/spark_components.json, the 27B (thinking on, reasoning_effort
"medium", temperature 0, the "on" request of
scripts/router_tiebreak_pilot.py) writes a 1-2 sentence description from
the titles of up to 40 training issues carrying the component in their
as-of labels at CUTOFF and created before CUTOFF (most recent first;
router_novelty.train_pool of month 2023-01, the first validation month).
A component with no such issue gets "(no description)" without a model
call. Components with a JIRA description keep it unchanged.

Writes data/spark_components_asof_2023.json. Raw responses are cached in
scratch/tiebreak/descriptions/<name>.json and skipped when present.

Run:
    .venv/bin/python scripts/router_component_descriptions.py
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from router_novelty import load_data, train_pool  # noqa: E402
from router_tiebreak_pilot import COMPONENTS_PATH, OUT, llm_call  # noqa: E402

CUTOFF = "2023-01-01"
CUTOFF_YM = (2023, 1)
MAX_TITLES = 40
CACHE = OUT / "descriptions"
OUT_PATH = REPO / "data" / "spark_components_asof_2023.json"


def prompt_for(name, titles):
    lines = [f'Apache Spark JIRA component "{name}".',
             "Titles of recent issues filed under this component:"]
    lines += [f"- {t}" for t in titles]
    lines += ["",
              "Write a 1-2 sentence description of what this component covers,"
              " for someone routing new issues to components.",
              'Answer with only this JSON and nothing else: {"description": "<text>"}']
    return "\n".join(lines)


def parse(content):
    try:
        obj = json.loads(content.strip())
    except (json.JSONDecodeError, AttributeError):
        return None
    if isinstance(obj, dict) and list(obj) == ["description"] and isinstance(obj["description"], str) \
            and obj["description"].strip():
        return obj["description"].strip()
    return None


def cache_path(name):
    return CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".json")


def main():
    comps = json.loads(COMPONENTS_PATH.read_text(encoding="utf-8"))["components"]
    empty = [c["name"] for c in comps if not c["description"]]
    assert len(empty) == 21, len(empty)
    summary, _pk, changes, by_time, times, _months, _end = load_data()
    start, _m, tr_rows, tr_labels = train_pool(CUTOFF_YM, times, by_time, changes)
    assert start.strftime("%Y-%m-%d") == CUTOFF
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for c in comps:
        name = c["name"]
        if c["description"]:
            out.append({"name": name, "description": c["description"], "source": "jira",
                        "n_titles_used": 0, "cutoff": CUTOFF})
            continue
        idx = [i for i, la in enumerate(tr_labels) if name in la]
        idx = sorted(idx, key=lambda i: (tr_rows[i][1], tr_rows[i][0]), reverse=True)[:MAX_TITLES]
        titles = [summary[tr_rows[i][0]] for i in idx]
        if not titles:
            out.append({"name": name, "description": "(no description)", "source": "generated",
                        "n_titles_used": 0, "cutoff": CUTOFF})
            print(f"[desc] {name}: 0 issues before {CUTOFF}, no call", flush=True)
            continue
        path = cache_path(name)
        if path.exists():
            res = json.loads(path.read_text(encoding="utf-8"))
        else:
            res = llm_call(prompt_for(name, titles), "on")
            res["name"] = name
            res["n_titles"] = len(titles)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(path)
        desc = parse(res["content"])
        assert desc, f"{name}: invalid model output {res['content']!r} (delete {path} to retry)"
        out.append({"name": name, "description": desc, "source": "generated",
                    "n_titles_used": len(titles), "cutoff": CUTOFF})
        print(f"[desc] {name}: {len(titles)} titles, {res['wall_s']:.1f}s", flush=True)
    OUT_PATH.write_text(json.dumps({"cutoff": CUTOFF, "based_on": str(COMPONENTS_PATH.relative_to(REPO)),
                                    "components": out}, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
