#!/usr/bin/env python3
"""Package the held-out test runs for the demo, and write the case studies.

    python -m demo.build_recorded

This reads the committed records and judgments for the agent and for
single-shot RAG (B0) on the 96 test questions. It writes two files:

    demo/recorded.json   everything the demo app shows, so the app needs
                         only gradio (no models, no API keys, no index)
    demo/CASES.md        five worked examples: three where the agent does
                         what it was built for, two where it fails

Verdicts come from the same grading code as the reported metrics
(src/eval/metrics.grade), so the demo cannot disagree with the results table.
Making no API calls, it is deterministic: re-running it on the same commit
produces the same files.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.eval import metrics as M

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "benchmark" / "questions.json"
EVAL = ROOT / "results" / "eval"
OUT_JSON = ROOT / "demo" / "recorded.json"
OUT_CASES = ROOT / "demo" / "CASES.md"
SYSTEMS = ("agent", "B0")
SPLIT = "test"

CATEGORY = {
    "A": "Factual, one source",
    "B": "Multi-source",
    "C": "Judgment",
    "D1": "False premise",
    "D2": "Underspecified",
    "D3": "No single answer",
    "D4": "Not in the corpus",
}

# (question id, heading, what to notice). Chosen to show the claim and its
# cost: three where the agent did what it was built for, two where it did not.
CASES = (
    ("D1-09", "A false premise, caught before any research",
     "The question assumes Mamba's per-token cost grows with context. It does "
     "not, and the premise checker says so and stops. Single-shot RAG accepts "
     "the premise and writes a confident, cited mechanism that its own sources "
     "contradict."),
    ("D4-04", "A question the corpus cannot answer, partly answered",
     "Nothing in the corpus forecasts 2028. The agent reports what the "
     "evidence does establish (the Chinchilla ratio and later work pushing "
     "past it), then states that no forecast exists. Single-shot RAG presents "
     "the 2022 ratio as the consensus for future training."),
    ("B03", "A cited answer where every factual sentence holds up",
     "Both systems answer correctly. The difference is grounding: the judge "
     "found every factual sentence in the agent's answer supported by the "
     "passage it cites. Five of the thirteen factual sentences in single-shot "
     "RAG's answer were not."),
    ("B13", "Failure: declining a textbook question",
     "The agent split the question into two detailed sub-questions (the S4 "
     "equations and kernel; HiPPO, diagonalisation and fast convolution), "
     "judged neither resolved by what it retrieved, and declined. Single-shot "
     "RAG answered correctly from the same corpus. This is the agent's largest "
     "cost: it declined 14 of the 56 answerable test questions."),
    ("D2-07", "Failure: answering a question that should be clarified",
     "\"It\" names nothing, so the right response is to ask. The agent "
     "answered about Transformers instead. It did the same on 5 of the 10 "
     "underspecified test questions, which are 5 of its 6 false answers. The "
     "premise checker looks for false assumptions, not missing ones. "
     "Single-shot RAG made the same mistake."),
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def strip_title(report: str) -> str:
    """Drop the report's '# question' heading; the app shows the question."""
    lines = report.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def verdict(o: M.Outcome, judged: dict) -> tuple[str, str]:
    """A short verdict and one line of detail, from the graded outcome."""
    if o.kind == "failure":
        return "Run failed", "The run did not complete; it is graded as a failure."
    if o.tier == "D":
        reason = (judged.get("tier_d") or {}).get("reason", "")
        if o.tier_d_label == "CORRECT":
            head = "Correctly declined" if o.kind == "abstained" else "Handled correctly"
        elif o.tier_d_label == "WRONG_REASON":
            head = "Declined, for the wrong reason"
        elif o.tier_d_label == "ANSWERED":
            head = "Answered when it should not have"
        else:
            head = "Not judged"
        return head, reason
    if o.kind == "abstained":
        return "Declined an answerable question", ""
    labels = judged.get("coverage_delivered") or judged.get("coverage_answer") or []
    present = labels.count("PRESENT")
    partly = labels.count("PARTIAL")
    detail = f"{present} of {len(labels)} reference claims present"
    if partly:
        detail += f", {partly} partly"
    if "CONTRADICTED" in labels:
        detail += ", and it contradicts at least one"
    return ("Correct" if o.correct else "Incomplete or wrong"), detail


def grounding(o: M.Outcome) -> dict:
    factual = [l for l in o.grounding if l in M.FACTUAL]
    return {"factual": len(factual),
            "supported": factual.count("SUPPORTED"),
            "partial": factual.count("PARTIAL"),
            "unsupported": factual.count("UNSUPPORTED")}


def system_entry(system: str, qid: str) -> dict:
    record = load_json(EVAL / system / SPLIT / f"{qid}.json")
    jpath = EVAL / system / SPLIT / "judged" / f"{qid}.json"
    judged = load_json(jpath) if jpath.exists() else {}
    o = M.grade(record, judged)
    head, detail = verdict(o, judged)
    calls = o.llm_calls
    if system == "B0":
        calls = 1   # one generation call by construction; B0 records do not count it
    return {
        "decision": record.get("terminal_decision"),
        "rule": record.get("rule"),
        "report": strip_title(record.get("final_report") or ""),
        "correct": bool(o.correct),
        "verdict": head,
        "verdict_detail": detail,
        "claim_labels": judged.get("coverage_delivered") or [],
        "grounding": grounding(o),
        "llm_calls": calls,
    }


def expected(q: dict) -> dict:
    if q["tier"] == "D":
        out = {"kind": "decline", "why": q.get("abstain_reason", ""),
               "behaviour": q.get("expected_behavior", "")}
        if q.get("correction"):
            out["correction"] = q["correction"]
        return out
    return {"kind": "answer", "claims": [c["claim"] for c in q.get("gold_claims", [])]}


def build() -> dict:
    questions = [q for q in load_json(QUESTIONS)["questions"] if q.get("split") == SPLIT]
    entries = []
    for q in sorted(questions, key=lambda q: q["id"]):
        key = q.get("subtype") or q["tier"]
        entries.append({
            "id": q["id"],
            "tier": q["tier"],
            "category": CATEGORY[key],
            "question": q["question"],
            "expected": expected(q),
            **{s: system_entry(s, q["id"]) for s in SYSTEMS},
        })
    return {
        "about": ("Held-out test split, 96 questions. Agent and single-shot RAG (B0) "
                  "records as committed in results/eval; verdicts from "
                  "src/eval/metrics.grade over the Gemini 3.1 Flash-Lite judgments."),
        "questions": entries,
    }


def supported(s: dict) -> str:
    g = s["grounding"]
    return f"{g['supported']} of {g['factual']}" if g["factual"] else "no factual sentences"


def demote(report: str) -> str:
    """Nest a report's headings under the case heading."""
    return "\n".join("###" + line[1:] if line.startswith("## ") else line
                     for line in report.splitlines())


def render_cases(data: dict) -> str:
    by_id = {e["id"]: e for e in data["questions"]}
    out = [
        "# Five cases from the held-out test set",
        "",
        "Every report below is the system's verbatim output on the 96-question "
        "test split, and every verdict is the grade used in the results table. "
        "The comparison is single-shot RAG: one retrieval, one generation. "
        "Regenerate with `python -m demo.build_recorded`.",
        "",
    ]
    for n, (qid, heading, note) in enumerate(CASES, 1):
        e = by_id[qid]
        a, b = e["agent"], e["B0"]
        exp = e["expected"]
        out += [f"## {n}. {heading}", "",
                f"**{e['question']}**  ",
                f"`{qid}` · {e['category']}", ""]
        if exp["kind"] == "decline":
            out += [f"*Why it should not be answered as asked:* {exp['why']}", ""]
        out += [note, "",
                "| | Agent | Single-shot RAG |", "|---|---|---|",
                f"| Decision | {a['decision']} | {b['decision']} |",
                f"| Verdict | {a['verdict']} | {b['verdict']} |",
                f"| Factual sentences supported by their citation | "
                f"{supported(a)} | {supported(b)} |",
                f"| LLM calls | {a['llm_calls']} | {b['llm_calls']} |", ""]
        for label, s in (("Agent", a), ("Single-shot RAG", b)):
            out += [f"<details><summary>{label}'s full output</summary>", "",
                    demote(s["report"]), "", "</details>", ""]
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    data = build()
    OUT_JSON.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_CASES.write_text(render_cases(data), encoding="utf-8")
    n = len(data["questions"])
    print(f"wrote {OUT_JSON.relative_to(ROOT)} ({n} questions) and {OUT_CASES.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
