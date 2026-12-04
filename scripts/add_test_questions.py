#!/usr/bin/env python3
"""Merge the reviewed C38.1 questions into the test split and re-freeze (C38.1).

    python -m scripts.add_test_questions            # dry run: print the id map
    python -m scripts.add_test_questions --apply    # write questions.json

Zero API calls. Runs once. The 72 questions in
benchmark/c38/test_additions_draft.json were written from the frozen corpus,
reviewed, and never run. Each gets a final id continuing its tier's
numbering (A11..., D1-06...), split "test" and batch "C38.1". Calibration is
untouched, so the fitted scorer, B3's tau and AV's policy stay valid.

The split hash is recomputed and the previous freeze record is kept in
`split_frozen.history`. Re-freezing is allowed here only because no
configuration has run on the test split: the script refuses if any test
record exists, if any of the questions is already present, or if the draft
fails the benchmark validator.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "benchmark" / "questions.json"
DRAFT = ROOT / "benchmark" / "c38" / "test_additions_draft.json"
ID_MAP = ROOT / "benchmark" / "c38" / "id_map.json"
RESULTS = ROOT / "results" / "eval"
BATCH = "C38.1"


def next_ids(existing: list[str], prefix: str, n: int, width: int) -> list[str]:
    """Continue a tier's numbering: A01..A10 -> A11..; D1-01..05 -> D1-06.."""
    rx = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    top = max((int(m.group(1)) for i in existing if (m := rx.match(i))), default=0)
    return [f"{prefix}{k:0{width}d}" for k in range(top + 1, top + 1 + n)]


def prefix_of(q) -> str:
    return f"{q['subtype']}-" if q["tier"] == "D" else q["tier"]


def merge(data: dict, draft: list[dict]) -> tuple[dict, dict[str, str]]:
    existing = [q["id"] for q in data["questions"]]
    texts = {q["question"] for q in data["questions"]}
    dup = [d["tmp"] for d in draft if d["question"] in texts]
    if dup:
        raise SystemExit(f"already merged (same question text): {', '.join(dup)}")
    groups: dict[str, list[dict]] = {}
    for d in draft:
        groups.setdefault(prefix_of(d), []).append(d)
    id_map: dict[str, str] = {}
    for prefix, items in sorted(groups.items()):
        items.sort(key=lambda d: d["tmp"])
        for d, new_id in zip(items, next_ids(existing, prefix, len(items), 2)):
            id_map[d["tmp"]] = new_id
    out = json.loads(json.dumps(data))
    for d in draft:
        q = {"id": id_map[d["tmp"]], **{k: v for k, v in d.items() if k != "tmp"},
             "split": "test", "batch": BATCH, "draft_id": d["tmp"]}
        out["questions"].append(q)
    return out, id_map


def test_records() -> list[Path]:
    return sorted(p for p in RESULTS.glob("*/test/*.json") if p.name != "manifest.json") \
        if RESULTS.exists() else []


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    from scripts.check_questions import load, validate
    from scripts.make_split import split_hash

    ran = test_records()
    if ran:
        print(f"REFUSED: {len(ran)} test-split record(s) exist (e.g. {ran[0].relative_to(ROOT)}). "
              "The held-out set cannot grow after it has been run on.")
        return 1
    data = json.loads(QUESTIONS.read_text())
    draft = json.loads(DRAFT.read_text())
    merged, id_map = merge(data, draft)
    previous = dict(merged["split_frozen"])
    previous.pop("history", None)
    merged["split_frozen"] = {
        "date": date.today().isoformat(),
        "seed": previous["seed"],
        "method": previous["method"] + f"; {BATCH}: {len(draft)} reviewed questions added "
                  "to test (batch field), calibration unchanged",
        "hash": split_hash(merged["questions"]),
        "history": (data["split_frozen"].get("history") or []) + [previous],
    }
    merged.setdefault("review", {})[BATCH] = {
        "status": "reviewed", "date": date.today().isoformat(),
        "method": "drafted from the frozen corpus without running any configuration; "
                  "second-model pre-check (47 flags, 16 revisions); human sign-off",
    }
    _, corpus, rqs = load()
    errors, warnings = validate(merged, corpus, rqs)
    for e in errors:
        print(f"ERROR   {e}")
    for w in warnings:
        print(f"WARN    {w}")
    if errors:
        print("REFUSED: the merged benchmark does not validate.")
        return 1
    for tmp, new in sorted(id_map.items(), key=lambda kv: kv[1]):
        print(f"{new:<7} <- {tmp}")
    test = sum(q["split"] == "test" for q in merged["questions"])
    cal = sum(q["split"] == "calibration" for q in merged["questions"])
    print(f"\n{cal} calibration / {test} test; new hash {merged['split_frozen']['hash'][:12]}…")
    if "--apply" not in argv:
        print("dry run: nothing written (use --apply)")
        return 0
    QUESTIONS.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n")
    ID_MAP.write_text(json.dumps(dict(sorted(id_map.items(), key=lambda kv: kv[1])), indent=1) + "\n")
    print(f"written: {QUESTIONS.relative_to(ROOT)}, {ID_MAP.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
