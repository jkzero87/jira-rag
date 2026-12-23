"""Recompute the baseline retrieval numbers without G07.

G07 ("Were any ZooKeeper upgrades proposed but then rejected or postponed?")
was a few-shot example in the parser prompt (src/jira_rag/query_parse.py), so
its score was not valid: the question was in the prompt, not only in the data.
It has been replaced in the prompt. These numbers were measured with the old
prompt and have not been re-run with the new one.

Reads eval/results/2026-09-28_788dc8b_baseline.json and prints recall_at_5,
recall_at_10 and mrr without G07, overall and for type "filtered", for the
four strategies in the README table. Aggregation follows eval/run_eval.py:
the mean of the per-question metrics. Standard library only.

Run: .venv/bin/python eval/recall_without_g07.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results" / "2026-09-28_788dc8b_baseline.json"
DROP = "G07"
STRATEGIES = ["summary_only", "summary_desc", "summary_desc_filtered", "summary_desc_rerank"]
METRICS = ["recall_at_5", "recall_at_10", "mrr"]


def means(entries):
    n = len(entries)
    out = {"n": n}
    for m in METRICS:
        out[m] = sum(e[m] for e in entries) / n
    return out


def main():
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    questions = list(data["questions"].values())
    kept = [q for q in questions if q["id"] != DROP]
    dropped = [q for q in questions if q["id"] == DROP]
    assert len(kept) + len(dropped) == len(questions)
    assert len(dropped) == 1, f"expected exactly one {DROP}, got {len(dropped)}"

    overall = [q for q in kept]
    filtered = [q for q in kept if q["type"] == "filtered"]

    print(f"source: {RESULTS.relative_to(ROOT)}")
    print(f"without {DROP}: overall n={len(overall)}, type 'filtered' n={len(filtered)}")
    print()
    header = f"{'strategy':<26} {'scope':<10} {'n':>3} {'recall@5':>9} {'recall@10':>10} {'mrr':>8}"
    print(header)
    print("-" * len(header))
    for strategy in STRATEGIES:
        for scope, subset in (("overall", overall), ("filtered", filtered)):
            m = means([q["strategies"][strategy] for q in subset])
            print(f"{strategy:<26} {scope:<10} {m['n']:>3} "
                  f"{m['recall_at_5']:>9.4f} {m['recall_at_10']:>10.4f} {m['mrr']:>8.4f}")


if __name__ == "__main__":
    main()