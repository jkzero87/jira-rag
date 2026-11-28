#!/usr/bin/env python3
"""Offline analysis of the router tie-break pilot (27B vs router, 200 issues).

Reads only the cached responses in scratch/tiebreak/{off,on}/ plus
scratch/tiebreak/sample.json. The router top-5 and truth labels are reused
from scripts/router_tiebreak_pilot.py (load_router, get_sample) -- no model
server calls, no DB access.

Tables:
  1. PAIRED TEST -- McNemar (exact two-sided binomtest) of 27B (off / on)
     vs router on the 200 issues.
  2. CHANGE PATTERNS -- per mode, (router pick -> 27B pick) groups, top 15.
  3. AGREEMENT RULE -- 27B pick only when off and on agree and differ from
     the router; otherwise router pick. Top-1 and issues changed.
  4. EMPTY DESCRIPTIONS -- groups by empty router top-1 description and by
     all-true-component descriptions empty (data/spark_components.json).

Run:
    .venv/bin/python scripts/router_tiebreak_analysis.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from router_tiebreak_pilot import (  # noqa: E402
    COMPONENTS_PATH, N_SAMPLE, OUT, get_sample, load_router)


def load_results(sample):
    """Cached per-mode responses, keyed by issue key."""
    res = {}
    for mode in ("off", "on"):
        res[mode] = {}
        for r in sample:
            path = OUT / mode / f"{r['key']}.json"
            assert path.exists(), f"missing {path}; run mode {mode} first"
            res[mode][r["key"]] = json.loads(path.read_text(encoding="utf-8"))
    return res


def mcnemar(sample, pick):
    """Paired counts (both, model-only, router-only, both-wrong) and the
    exact two-sided McNemar p-value from binomtest on (b, b+c)."""
    both = only_m = only_r = both_w = 0
    for r in sample:
        m = pick(r) in r["final"]
        rt = r["top5"][0] in r["final"]
        if m and rt:
            both += 1
        elif m:
            only_m += 1
        elif rt:
            only_r += 1
        else:
            both_w += 1
    n = only_m + only_r
    p = stats.binomtest(only_m, n, 0.5).pvalue if n else None
    return both, only_m, only_r, both_w, p


def fmt_p(p):
    return "n/a (no discordant)" if p is None else f"{p:.4g}"


def change_rows(sample, mode, res):
    """(router pick -> 27B pick) groups, sorted by count desc, then names."""
    cnt = Counter()
    m_right = Counter()
    r_right = Counter()
    n_diff = 0
    for r in sample:
        p = res[mode][r["key"]]["parsed"]
        rt = r["top5"][0]
        if p is None or p == rt:
            continue
        n_diff += 1
        k = (rt, p)
        cnt[k] += 1
        if p in r["final"]:
            m_right[k] += 1
        if rt in r["final"]:
            r_right[k] += 1
    rows = [(rt, p, n, m_right[(rt, p)], r_right[(rt, p)])
            for (rt, p), n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    return rows[:15], n_diff


def empty_desc(comp_desc):
    return lambda name: not (comp_desc.get(name) or "").strip()


def main():
    _s, _c, _b, _t, val, _test, t90 = load_router()
    _pop, sample = get_sample(val, t90)
    assert len(sample) == N_SAMPLE
    res = load_results(sample)
    comp_desc = {c["name"]: c["description"] for c in
                 json.loads(COMPONENTS_PATH.read_text(encoding="utf-8"))["components"]}
    pick_off = lambda r: res["off"][r["key"]]["parsed"]  # noqa: E731
    pick_on = lambda r: res["on"][r["key"]]["parsed"]  # noqa: E731

    a = []
    ap = a.append
    ap("# Router tie-break pilot -- analysis (200 issues, cached responses)")
    ap("")
    ap(f"Router: combined 0.75 x LR + 0.25 x kNN(k=10), t90 = {t90:.2f}. "
       "Invalid 27B outputs count as wrong.")
    ap("")

    # 1) PAIRED TEST
    ap("## 1) Paired test: 27B vs router (exact two-sided McNemar)")
    ap("")
    ap("| comparison | both right | only 27B (b) | only router (c) | both wrong | b+c | McNemar p |")
    ap("|---|---|---|---|---|---|---|")
    for label, pick in (("27B OFF vs router", pick_off), ("27B ON vs router", pick_on)):
        both, b, c, bw, p = mcnemar(sample, pick)
        ap(f"| {label} | {both} | {b} | {c} | {bw} | {b + c} | {fmt_p(p)} |")
    ap("")

    # 2) CHANGE PATTERNS
    ap("## 2) Change patterns (27B pick != router pick), top 15 by n")
    ap("")
    for mode in ("off", "on"):
        rows, n_diff = change_rows(sample, mode, res)
        ap(f"### mode {mode} ({n_diff} issues changed)")
        ap("")
        ap("| router pick | 27B pick | n | 27B right | router right |")
        ap("|---|---|---|---|---|")
        for rt, p, n, mr, rr in rows:
            ap(f"| {rt} | {p} | {n} | {mr} | {rr} |")
        ap("")

    # 3) AGREEMENT RULE
    ap("## 3) Agreement rule")
    ap("")
    ap("final = 27B pick when OFF and ON agree and the pick differs from the router; otherwise router pick.")
    ap("")
    changed = 0
    right = 0
    for r in sample:
        po, pon = pick_off(r), pick_on(r)
        rt = r["top5"][0]
        if po is not None and po == pon and po != rt:
            final = po
            changed += 1
        else:
            final = rt
        if final in r["final"]:
            right += 1
    right_rt = sum(1 for r in sample if r["top5"][0] in r["final"])
    ap(f"- Router top-1: {right_rt}/{len(sample)} ({100 * right_rt / len(sample):.1f}%)")
    ap(f"- Agreement rule top-1: {right}/{len(sample)} ({100 * right / len(sample):.1f}%)")
    ap(f"- Issues where the rule changed the answer: {changed}/{len(sample)}")
    ap("")

    # 4) EMPTY DESCRIPTIONS
    ap("## 4) Empty descriptions (data/spark_components.json)")
    ap("")
    ed = empty_desc(comp_desc)

    def group_rows(rows, pred):
        out = []
        for yes in (True, False):
            grp = [r for r in rows if pred(r) == yes]
            if not grp:
                continue
            out.append((yes, len(grp),
                       sum(1 for r in grp if r["top5"][0] in r["final"]),
                       sum(1 for r in grp if pick_off(r) in r["final"]),
                       sum(1 for r in grp if pick_on(r) in r["final"])))
        return out

    ap("### router top-1 pick has an empty description")
    ap("")
    ap("| empty top-1 desc | n | router top-1 | 27B OFF top-1 | 27B ON top-1 |")
    ap("|---|---|---|---|---|")
    for yes, n, rt, off, on in group_rows(sample, lambda r: ed(r["top5"][0])):
        ap(f"| {'yes' if yes else 'no'} | {n} | {rt} | {off} | {on} |")
    ap("")
    ap("### all true components have empty descriptions")
    ap("")
    ap("| all truth empty | n | router top-1 | 27B OFF top-1 | 27B ON top-1 |")
    ap("|---|---|---|---|---|")
    for yes, n, rt, off, on in group_rows(sample, lambda r: all(ed(c) for c in r["final"])):
        ap(f"| {'yes' if yes else 'no'} | {n} | {rt} | {off} | {on} |")
    ap("")

    md = "\n".join(a)
    path = OUT / "analysis.md"
    path.write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
