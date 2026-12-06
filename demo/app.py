#!/usr/bin/env python3
"""A browser for the held-out test runs, plus a live tab for new questions.

    pip install gradio
    python demo/app.py            # then open http://127.0.0.1:7860

The "Test-set runs" tab reads demo/recorded.json, which holds what the agent
and single-shot RAG produced on all 96 test questions and how each was graded.
It needs nothing but gradio: no models, index or API keys. That makes it the
part to host publicly.

The "Ask a new question" tab runs the evaluated system through ask.py. It
switches itself on only when the full requirements, the local index and
DEEPINFRA_API_KEY are all present. Otherwise it says what is missing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = json.loads((HERE / "recorded.json").read_text(encoding="utf-8"))
QUESTIONS = {q["id"]: q for q in DATA["questions"]}
DEFAULT_ID = "D1-09"

ALL = "All categories"
CATEGORIES = [ALL] + list(dict.fromkeys(q["category"] for q in DATA["questions"]))
OUTCOMES = {
    "All": lambda a, b: True,
    "Agent right, RAG wrong": lambda a, b: a and not b,
    "Agent wrong, RAG right": lambda a, b: b and not a,
    "Both right": lambda a, b: a and b,
    "Both wrong": lambda a, b: not a and not b,
}

INTRO = """
# A research agent that can decline

Each question goes through a LangGraph agent over a frozen corpus of 982
passages from 224 ML papers and web pages. The agent checks the question's
premises, plans sub-questions, retrieves, drafts with citations and verifies
each sentence. Then it decides whether to **answer**, **partially answer** or
**decline**.

Below is every one of the 96 held-out test questions. Each one shows what the
agent produced, next to single-shot RAG (one retrieval, one generation), with
the grade each received. Use the filters to find where the agent wins and
where it loses.

| On the 96 test questions | Agent | Single-shot RAG |
|---|---|---|
| Unanswerable questions answered anyway (of 40) | **15%** | 32.5% |
| Factual sentences uncited or unsupported | **28%** | 35% |
| Answerable questions declined (of 56) | 25% | 0% |
| Correct answers delivered (of 56) | 27 | **42** |
| LLM calls per question | ~14 | 1 |
"""


def label(q: dict) -> str:
    text = q["question"]
    return f"{q['id']} · {text if len(text) <= 90 else text[:87] + '...'}"


def matching(category: str, outcome: str) -> list[tuple[str, str]]:
    keep = OUTCOMES[outcome]
    return [(label(q), q["id"]) for q in DATA["questions"]
            if (category == ALL or q["category"] == category)
            and keep(q["agent"]["correct"], q["B0"]["correct"])]


def describe_question(q: dict) -> str:
    exp = q["expected"]
    lines = [f"### {q['question']}", f"`{q['id']}` · {q['category']}", ""]
    if exp["kind"] == "decline":
        lines.append(f"**This question should not be answered as asked.** {exp['why']}")
        if exp.get("behaviour"):
            lines.append(f"\n*Expected:* {exp['behaviour']}")
    else:
        lines.append("**A good answer contains these reference claims:**")
        lines += [f"{i}. {c}" for i, c in enumerate(exp["claims"], 1)]
    return "\n".join(lines)


def describe_system(name: str, s: dict) -> str:
    mark = "✅" if s["correct"] else "❌"
    g = s["grounding"]
    support = (f"{g['supported']} of {g['factual']} factual sentences supported by "
               f"their citation" if g["factual"] else "no factual sentences")
    head = [f"#### {name}",
            f"{mark} **{s['verdict']}**" + (f": {s['verdict_detail']}" if s["verdict_detail"] else ""),
            f"\n{s['decision']} · {support} · {s['llm_calls']} LLM call"
            f"{'' if s['llm_calls'] == 1 else 's'}",
            "\n---\n"]
    return "\n".join(head) + "\n" + demote(s["report"])


def demote(report: str) -> str:
    """Shrink a report's section headings to sit under the column heading."""
    return "\n".join("#####" + line[2:] if line.startswith("## ") else line
                     for line in report.splitlines())


def show(qid: str | None) -> tuple[str, str, str]:
    q = QUESTIONS.get(qid or "")
    if q is None:
        return "No question selected.", "", ""
    return (describe_question(q),
            describe_system("Agent", q["agent"]),
            describe_system("Single-shot RAG", q["B0"]))


def refilter(category: str, outcome: str, current: str | None):
    choices = matching(category, outcome)
    ids = [v for _, v in choices]
    value = current if current in ids else (ids[0] if ids else None)
    count = f"{len(ids)} question{'' if len(ids) == 1 else 's'} match"
    return gr.update(choices=choices, value=value), count


# -- live tab ----------------------------------------------------------------

def live_status() -> tuple[bool, str]:
    """Whether a new question can be run here, and if not, why."""
    try:
        sys.path.insert(0, str(ROOT))
        import ask as ask_mod
        ask_mod.preflight(ask_mod.ask_config())
    except ImportError as exc:
        return False, (f"Live questions are off here: the full requirements are not "
                       f"installed ({exc.name}). "
                       f"Run locally after `pip install -r requirements.txt`.")
    except Exception as exc:   # NotReady, or a config problem worth showing
        return False, f"Live questions are off here: {exc}"
    return True, ("Live. Each question makes about 14 calls to gpt-oss on DeepInfra and "
                  "takes one to three minutes.")


def run_live(question: str) -> str:
    import ask as ask_mod

    if not question.strip():
        return "Type a question first."
    os.chdir(ROOT)   # the retrieval index path is relative to the repository root
    try:
        s = ask_mod.ask(question)
    except ask_mod.NotReady as exc:
        return f"Not ready: {exc}"
    note = f"\n\n---\n*{ask_mod.footer(s)}*".replace("\n", "  \n")
    if s["error"]:
        return f"The run failed: {s['error']}{note}"
    return demote(s["report"]) + note


def build() -> gr.Blocks:
    live_ok, live_msg = live_status()
    first = matching(ALL, "All")
    with gr.Blocks(title="A research agent that can decline") as app:
        gr.Markdown(INTRO)
        with gr.Tab("Test-set runs"):
            with gr.Row():
                category = gr.Dropdown(CATEGORIES, value=ALL, label="Category")
                outcome = gr.Radio(list(OUTCOMES), value="All", label="Outcome")
            count = gr.Markdown(f"{len(first)} questions match")
            pick = gr.Dropdown(first, value=DEFAULT_ID, label="Question")
            q_md = gr.Markdown()
            with gr.Row(equal_height=False):
                agent_md = gr.Markdown()
                rag_md = gr.Markdown()
            for control in (category, outcome):
                control.change(refilter, [category, outcome, pick], [pick, count])
            pick.change(show, pick, [q_md, agent_md, rag_md])
            app.load(show, pick, [q_md, agent_md, rag_md])
        with gr.Tab("Ask a new question"):
            gr.Markdown(live_msg)
            box = gr.Textbox(label="Question", lines=2, interactive=live_ok,
                             placeholder="What changes does FlashAttention-2 make to FlashAttention?")
            go = gr.Button("Run the agent", variant="primary", interactive=live_ok)
            out = gr.Markdown()
            go.click(run_live, box, out)
        gr.Markdown(
            "Grades come from an LLM judge (Gemini 3.1 Flash-Lite). A person agreed "
            "with 13 of 14 of its judgments sampled from the calibration runs. The corpus is frozen, so "
            "the agent knows nothing outside it. Code, method and the hypotheses "
            "that failed are in the repository README.")
    return app


if __name__ == "__main__":
    build().launch()
