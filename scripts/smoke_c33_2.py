#!/usr/bin/env python3
"""C33.2 live check: gpt-oss on DeepInfra behaves as the code expects.

    python -m scripts.smoke_c33_2

Four live calls through the eval's own provider configuration (pins, cache
off), costing well under a cent. Each check prints PASS or WARN; a WARN is a
finding to read before re-running calibration, not a crash.

  1  judgment (120b), JSON mode   parses; the content holds the answer only,
                                  not gpt-oss's reasoning
  2  mechanical (20b), plain      answers at all
  3  output cap counts reasoning  with a 64-token cap, completion tokens stop
                                  at the cap — as on Groq, where the same
                                  2,048 cap is what truncated the critic
                                  (C37.4); if DeepInfra did not count
                                  reasoning, truncation would behave
                                  differently from the calibrated system
  4  pins and budgets             the eval is pinned to DeepInfra, with the
                                  free-tier Groq prompt budgets
"""
from __future__ import annotations

import json
import sys

from src.config import get_config
from src.eval.configs import EVAL_PINS
from src.llm.provider import LLMProvider, Role

GREEN, YELLOW, BOLD, RESET = "\033[32m", "\033[33m", "\033[1m", "\033[0m"


def ok(cond: bool, label: str, detail: str = "") -> bool:
    tag = f"{GREEN}  PASS{RESET}" if cond else f"{YELLOW}  WARN{RESET}"
    print(f"{tag} {label}" + (f" — {detail}" if detail else ""))
    return cond


def main() -> int:
    cfg = get_config().with_overrides(dict(EVAL_PINS))
    p = LLMProvider(cfg)
    results = []

    print(f"{BOLD}4. pins and budgets{RESET}")
    j, m = p.chains[Role.JUDGMENT][0], p.chains[Role.MECHANICAL][0]
    results.append(ok(j.key == "deepinfra:openai/gpt-oss-120b", "judgment pinned", j.key))
    results.append(ok(m.key == "deepinfra:openai/gpt-oss-20b", "mechanical pinned", m.key))
    results.append(ok(p.prompt_token_budget(Role.JUDGMENT) == 5952
                      and p.prompt_token_budget(Role.MECHANICAL) == 6976,
                      "prompt budgets = Groq free tier",
                      f"{p.prompt_token_budget(Role.JUDGMENT)} / "
                      f"{p.prompt_token_budget(Role.MECHANICAL)}"))

    print(f"\n{BOLD}1. judgment, JSON mode{RESET}")
    r = p.complete("You answer in JSON only.",
                   'Return exactly this JSON object: {"ready": true, "n": 7}',
                   role=Role.JUDGMENT, json_mode=True, use_cache=False)
    print(f"     {r.provider} {r.model}  {r.prompt_tokens}+{r.completion_tokens} tokens  "
          f"{r.latency_s:.1f}s\n     content: {r.text[:200]!r}")
    try:
        parsed = json.loads(r.text)
    except json.JSONDecodeError:
        parsed = None
    results.append(ok(parsed == {"ready": True, "n": 7}, "JSON parses to the requested object"))
    results.append(ok(len(r.text) < 200, "content holds the answer only",
                      f"{len(r.text)} characters"))
    results.append(ok(r.provider == "deepinfra", "served by DeepInfra", r.provider))

    print(f"\n{BOLD}2. mechanical, plain{RESET}")
    r = p.complete("Reply with one word.", "Say: ready", role=Role.MECHANICAL, use_cache=False)
    print(f"     {r.model}  {r.prompt_tokens}+{r.completion_tokens} tokens  content: {r.text[:80]!r}")
    results.append(ok("ready" in r.text.lower(), "answers"))

    print(f"\n{BOLD}3. output cap counts reasoning{RESET}")
    try:
        r = p.complete("Think carefully, then answer.",
                       "List the first 30 prime numbers, explaining how you checked each.",
                       role=Role.JUDGMENT, max_output_tokens=64, use_cache=False)
        print(f"     completion tokens {r.completion_tokens} (cap 64); content length {len(r.text)}")
        results.append(ok(r.completion_tokens <= 70, "completion tokens stop at the cap",
                          "reasoning is counted, as on Groq" if r.completion_tokens <= 70
                          else "the cap does NOT include reasoning here — tell Claude before "
                               "calibrating"))
    except Exception as exc:  # noqa: BLE001
        # An empty answer is what a cap that counts reasoning produces: the
        # 64 tokens went to reasoning and nothing was left for the content.
        empty = "empty response" in str(exc)
        print(f"     {type(exc).__name__}: {str(exc)[:160]}")
        results.append(ok(empty, "completion tokens stop at the cap",
                          "reasoning used the whole cap (empty content) — counted, as on Groq"
                          if empty else "unexpected error — paste this to Claude"))

    passed = sum(results)
    print(f"\n{passed} of {len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
