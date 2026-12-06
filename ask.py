#!/usr/bin/env python3
"""Ask the research agent one question.

    python ask.py "What changes does FlashAttention-2 make to FlashAttention?"
    python ask.py --json "Why did Chinchilla perform worse than Gopher?"

This runs the configuration that was evaluated on the held-out test split:
- the frozen 982-passage corpus;
- gpt-oss-120b and gpt-oss-20b on DeepInfra;
- the fitted decision rule.

It needs DEEPINFRA_API_KEY in .env, and the local index built once with
`python -m scripts.corpus_snapshot restore`. A question costs about 14 LLM
calls and takes about three minutes on a laptop.

Runs are written under data/asks/ (gitignored): the checkpoints, the LLM cache
and one JSONL trace per question. To see what a run did, step by step:
`python -m scripts.inspect_trace data/asks/traces/<trace>.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
ASK_DIR = ROOT / "data" / "asks"
FROZEN_COLLECTION = "retrieval_eval"
REQUIRED_KEYS = ("DEEPINFRA_API_KEY",)


class NotReady(RuntimeError):
    """Something has to be set up before the agent can run."""


def ask_config():
    """The evaluated configuration, writing to data/asks/ instead of results/."""
    from src.config import get_config
    from src.eval.runner import eval_config

    # "test" selects the fitted decision rule, as on the held-out run; nothing
    # here touches the benchmark questions or their records.
    return eval_config(get_config(), "agent", "test", ASK_DIR)


def preflight(cfg) -> None:
    """Fail with a fix, not a stack trace, when setup is missing."""
    from src.config import has_env   # loads .env first; os.environ alone would not

    missing = [k for k in REQUIRED_KEYS if not has_env(k)]
    if missing:
        raise NotReady(
            f"missing {', '.join(missing)}. Copy .env.example to .env and add "
            f"the key (DeepInfra is paid; a question costs well under a cent).")
    index = cfg.path("retrieval.store.path") / FROZEN_COLLECTION
    if not index.is_dir():
        raise NotReady(
            f"no local index at {index}. Build it once with: "
            f"python -m scripts.corpus_snapshot restore")


def summarise(result, seconds: float) -> dict[str, Any]:
    """The parts of a finished run that a caller needs."""
    state = result.state
    record = state.get("decision") or {}
    budget = result.budget.to_state() if result.budget is not None else {}
    return {
        "question": state.get("question"),
        "decision": state.get("terminal_decision"),
        "rule": record.get("rule"),
        "score": record.get("score"),
        "report": state.get("final_report") or "",
        "llm_calls": budget.get("llm_calls_used"),
        "seconds": round(seconds, 1),
        "trace": str(result.trace_path) if result.trace_path else None,
        "error": result.error,
        "degraded": len(result.degraded),
    }


def ask(question: str, *, run_fn: Callable[..., Any] | None = None,
        components_factory: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Run one question through the evaluated system and return its summary."""
    question = question.strip()
    if not question:
        raise ValueError("empty question")
    cfg = ask_config()
    if run_fn is None:
        preflight(cfg)
        from src.graph import run_research as run_fn
    if components_factory is None:
        from src.eval.components import frozen_components as components_factory

    started = time.time()
    result = run_fn(question, components=components_factory(cfg), config=cfg)
    return summarise(result, time.time() - started)


def footer(s: dict[str, Any]) -> str:
    calls = s["llm_calls"] if s["llm_calls"] is not None else "?"
    lines = [f"{s['decision']} (rule: {s['rule']})  ·  {calls} LLM calls  ·  {s['seconds']} s"]
    if s["degraded"]:
        lines.append(f"warning: {s['degraded']} LLM call chain(s) gave up during this "
                     f"run; the answer may be weaker than the system's normal output")
    if s["trace"]:
        lines.append(f"trace: {s['trace']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ask the research agent one question.")
    ap.add_argument("question", nargs="+", help="the question, quoted or not")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)
    os.chdir(ROOT)   # the retrieval index path is relative to the repository root

    try:
        s = ask(" ".join(args.question))
    except NotReady as exc:
        print(f"not ready: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(s, indent=2, ensure_ascii=False))
    else:
        print(s["report"])
        print("\n" + "-" * 72)
        print(footer(s))
    if s["error"]:
        print(f"run failed: {s['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
