#!/usr/bin/env python3
"""Does DeepInfra honour reasoning_effort, and how long does gpt-oss reason there?

    python -m scripts.probe_reasoning

C33.3 diagnosis. The first DeepInfra calibration run truncated the critic's
output about three times as often as Groq did, and two runs failed on empty
responses (reasoning spent the whole 2,048-token cap). Two causes predict
different numbers:

  effort ignored    completion tokens barely change between low, medium and
                    high — the parameter is not reaching the model
  more verbose      they change with effort, but DeepInfra at medium spends
                    far more than Groq at medium on the same prompt

One critic-shaped task (two real corpus passages, eight claims, JSON
verdicts), cap raised to 4,096 so the natural length shows. DeepInfra at
low / medium / high, twice each (the repeat also tests determinism at
temperature 0); Groq at medium once if its key and quota allow. Costs about
a cent.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean

from src.llm.provider import DeepInfraBackend, GroqBackend, ModelSpec

ROOT = Path(__file__).resolve().parents[1]
CORPUS = {p["id"]: p for p in json.loads(
    (ROOT / "benchmark" / "retrieval_corpus.json").read_text())["passages"]}
P1, P2 = CORPUS["Pb6eeca1bdcd7"], CORPUS["P25b038f40d30"]
CLAIMS = [
    "The Transformer uses eight parallel attention heads.",
    "Each head has a key dimension of 64.",
    "Multi-head attention costs about the same as single-head attention with full dimensionality.",
    "The model reached 28.4 BLEU on WMT 2014 English-to-German.",
    "The model trained for 12 days on the English-to-French task.",
    "The Transformer uses recurrence in its encoder.",
    "The English-to-French model reached 41.8 BLEU.",
    "The model was trained on sixteen GPUs.",
]
SYSTEM = ("You check claims against evidence. For each numbered claim, decide SUPPORTED, "
          "PARTIAL or UNSUPPORTED using only the passages, with a one-sentence reason. "
          'Answer in JSON: {"verdicts": [{"index": 0, "verdict": "...", "reasoning": "..."}]}')
USER = ("PASSAGES\n[P1] " + " ".join(P1["text"].split())[:900] + "\n[P2] "
        + " ".join(P2["text"].split())[:900] + "\n\nCLAIMS\n"
        + "\n".join(f"[{i}] {c}" for i, c in enumerate(CLAIMS)))
CAP = 4096


def run(backend, provider: str, effort: str) -> dict:
    spec = ModelSpec(provider=provider, model="openai/gpt-oss-120b", limits=None,
                     max_output_tokens=CAP, reasoning_effort=effort, supports_json_mode=True)
    text, _, completion = backend.complete(spec, SYSTEM, USER, 0.0, CAP, True)
    try:
        n = len(json.loads(text).get("verdicts") or [])
    except (json.JSONDecodeError, AttributeError):
        n = None
    return {"tokens": completion, "chars": len(text), "verdicts": n, "text": text}


def main() -> int:
    rows = []
    di = DeepInfraBackend()
    for effort in ("low", "medium", "high"):
        a, b = run(di, "deepinfra", effort), run(di, "deepinfra", effort)
        rows.append(("deepinfra", effort, a, b))
    if os.environ.get("GROQ_API_KEY"):
        try:
            g = run(GroqBackend(), "groq", "medium")
            rows.append(("groq", "medium", g, None))
        except Exception as exc:  # noqa: BLE001 — free-tier quota may be spent
            print(f"(groq skipped: {type(exc).__name__}: {str(exc)[:100]})")

    print(f"{'provider':10} {'effort':7} {'tokens':>14} {'verdicts':>9} {'same twice':>11}")
    for prov, effort, a, b in rows:
        toks = f"{a['tokens']}" + (f" / {b['tokens']}" if b else "")
        same = "" if b is None else ("yes" if a["text"] == b["text"] else "no")
        print(f"{prov:10} {effort:7} {toks:>14} {str(a['verdicts']):>9} {same:>11}")

    di_tok = {e: mean([a["tokens"], b["tokens"]]) for p, e, a, b in rows if p == "deepinfra"}
    spread = (max(di_tok.values()) - min(di_tok.values())) / max(1, mean(di_tok.values()))
    print(f"\nDeepInfra mean completion tokens: "
          + ", ".join(f"{e} {t:.0f}" for e, t in di_tok.items()))
    if spread < 0.25:
        print("→ low/medium/high are within 25 % of each other: reasoning_effort is probably "
              "NOT reaching the model.")
    else:
        print("→ effort changes the length: the parameter is honoured.")
    groq = [a["tokens"] for p, e, a, b in rows if p == "groq"]
    if groq:
        print(f"→ medium: DeepInfra {di_tok['medium']:.0f} vs Groq {groq[0]} tokens "
              f"(ratio {di_tok['medium'] / max(1, groq[0]):.1f}×)")
    print("\nPaste this whole output to Claude.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
