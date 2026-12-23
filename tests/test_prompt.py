"""Assert-based test: no eval/gold.jsonl question may appear in the parser prompt.

A gold question used as a few-shot example in src/jira_rag/query_parse.py makes
that question's score invalid (it is in the prompt, not just in the data).
This test compares lower-case text with whitespace collapsed, so a question
wrapped across lines in the source still matches.

No framework: run with  .venv/bin/python tests/test_prompt.py
In CI: .venv/bin/python -m pytest -q -m "not local"
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "jira_rag" / "query_parse.py"
GOLD = ROOT / "eval" / "gold.jsonl"


def _normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def _gold_questions():
    questions = []
    with GOLD.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                questions.append((rec["id"], rec["question"]))
    return questions


def test_no_gold_question_in_query_parse_source():
    source = _normalize(SRC.read_text(encoding="utf-8"))
    leaks = [qid for qid, q in _gold_questions() if _normalize(q) in source]
    assert not leaks, f"gold questions appear in {SRC.name} source: {leaks}"


if __name__ == "__main__":
    failed = False
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok", name)
            except AssertionError as exc:
                failed = True
                print("FAIL", name, "-", exc)
    raise SystemExit(1 if failed else 0)