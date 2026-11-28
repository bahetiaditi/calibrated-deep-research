#!/usr/bin/env python3
"""What did the critic's small re-asks actually return? (C37.4 diagnosis)

    python -m scripts.probe_critic_cache --since 2026-11-28
    python -m scripts.probe_critic_cache --since 2026-11-28 --show 3

Zero API calls. The 28 November runs logged "critic returned 0 of 5 verdicts"
and "0 of 1" for C37.4 re-asks. Two causes predict different evidence:

  renumbering   the response has verdicts, but numbered from 0 (as the
                prompt's output example shows) instead of the sentence
                numbers it was given, so every one was discarded
  truncation    the response has no verdicts and its completion tokens are
                at the output cap (reasoning spent the budget)

Cache entries store responses, not prompts, so critic responses are found by
shape: JSON with a "verdicts" list. Lists every one created on or after
--since, oldest first, with how many verdicts it holds, their indices, its
completion tokens and whether its text ends mid-JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.llm.structured import extract_json

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "eval" / "cache"


def parse(text: str) -> dict | None:
    try:
        out = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            out = extract_json(text)
        except Exception:  # noqa: BLE001 — anything unparseable is not ours
            return None
    return out if isinstance(out, dict) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="", help="ISO date; entries created on/after it")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--show", type=int, default=0, help="print the raw text of the N smallest")
    args = ap.parse_args(argv)
    rows = []
    for path in args.cache.glob("*/*.json"):
        try:
            entry = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (entry.get("created_at") or "") < args.since:
            continue
        text = entry.get("text") or ""
        if '"verdicts"' not in text:
            continue
        parsed = parse(text) or {}
        verdicts = [v for v in parsed.get("verdicts") or [] if isinstance(v, dict)]
        rows.append({
            "created": entry.get("created_at", ""),
            "n": len(verdicts),
            "indices": [v.get("index") for v in verdicts],
            "tokens": entry.get("completion_tokens"),
            "cut": not text.rstrip().endswith("}"),
            "text": text,
        })
    rows.sort(key=lambda r: r["created"])
    print(f"{'created':19}  {'n':>2}  {'tokens':>6}  {'cut':3}  indices")
    for r in rows:
        print(f"{r['created']:19}  {r['n']:>2}  {str(r['tokens']):>6}  "
              f"{'yes' if r['cut'] else '':3}  {r['indices']}")
    small = sorted(rows, key=lambda r: r["n"])[: args.show]
    for r in small:
        print(f"\n--- {r['created']} ({r['n']} verdicts, {r['tokens']} tokens)\n{r['text'][:1500]}")
    print(f"\n{len(rows)} critic responses. A small response whose indices start at 0 "
          f"is renumbering; an empty one at ~2048 tokens is truncation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
