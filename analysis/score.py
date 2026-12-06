#!/usr/bin/env python3
"""Judge every result and compute the metrics table (C37).

    python -m analysis.score --split calibration
    python -m analysis.score --split calibration --configs agent B2 B3
    python -m analysis.score --split calibration --no-judge     # metrics from cached judgments
    python -m analysis.score --split calibration --spot-check   # 20% sheet for a human

Judgments are cached per question under <config>/<split>/judged/, so a
re-run costs nothing and an interrupted one resumes. Each judged file is
stamped with the judge version (C37.2); a judgment made by an older grader
is re-judged rather than mixed with current ones (with --no-judge it is
skipped and reported). The judge is Gemini
flash-lite (its own quota, separate from the runs). Writes
results/metrics_<split>.md and .json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import random
import sys
from pathlib import Path

from src.config import get_config
from src.eval import bootstrap as BS
from src.eval import judge as J
from src.eval import metrics as M
from src.eval.baselines import answer_draft, load_checkpoint_state
from src.eval.runner import _write_atomic, eval_config, load_questions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eval"
RESULTS = ROOT / "results"
CORPUS = ROOT / "benchmark" / "retrieval_corpus.json"
# AV (C33.1) was missing here, so a plain `analysis.score` never scored it
# even when its records existed (3 Dec: "AV derived: 24", no AV row). C38.
ORDER = ["agent", "B0", "B1", "B2", "B3", "AV", "A1", "A2", "A3", "A4", "A5"]

# C38 — the two confirmatory hypotheses, registered 3 Dec 2026 before any
# test-split run (REFERENCE, "C38 registration"). Each is decided by its
# paired 95 % interval lying wholly on the predicted side of zero: a
# one-sided test at 0.025, so the family of two holds 0.05 (Bonferroni).
# Everything else in this report is secondary or descriptive.
HYPOTHESES = (
    ("H1", "agent", "B2", "d_false_answer",
     "the agent answers fewer unanswerable (Tier D) questions than the same "
     "pipeline forced to answer"),
    ("H2", "AV", "B3", "aurc",
     "the verification-based policy ranks its answers better than the model's "
     "stated confidence"),
)
# C37.5: these were constants here while config.yaml held unread copies.
# Read from config now; the defaults are the values every earlier sheet used.
def _eval_setting(key: str, default):
    try:
        value = get_config().get(f"evaluation.{key}", default)
    except Exception:  # noqa: BLE001 — a config problem must not stop scoring
        value = default
    return type(default)(value if value is not None else default)


SPOT_FRACTION = _eval_setting("spot_check_fraction", 0.2)
SPOT_SEED = _eval_setting("spot_check_seed", 37)
BOOT_ITERATIONS = _eval_setting("bootstrap_iterations", BS.DEFAULT_ITERATIONS)
BOOT_SEED = _eval_setting("bootstrap_seed", BS.DEFAULT_SEED)
DECISION_KEYS = ("ac_accuracy_answered", "ac_false_abstention", "ac_mean_coverage",
                 "d_correct", "d_false_answer", "d_wrong_reason")


def load_records(out: Path, config: str, split: str) -> list[dict]:
    d = out / config / split
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))
            if p.name != "manifest.json"] if d.exists() else []


def apply_tau(records: list[dict], tau_path: Path) -> bool:
    """B3's decisions wait for its threshold, chosen at C33."""
    pending = [r for r in records if r.get("rule") == "threshold_pending"]
    if not pending or not tau_path.exists():
        return not pending
    spec = json.loads(tau_path.read_text())
    tau, platt = spec["tau"], spec.get("platt")
    for r in pending:
        raw = r.get("score")
        r["terminal_decision"] = "ANSWER" if (raw or 0) >= tau else "ABSTAIN"
        r["rule"] = "threshold"
        if platt and raw is not None:
            # C33: B3's stated confidence on the probability scale fitted on
            # the calibration split, as the agent's score is — so ECE compares
            # like with like. The map is monotone: the decision above (on the
            # raw value) and AURC are unchanged. The raw value is kept.
            r["score_raw"] = raw
            r["score"] = 1.0 / (1.0 + math.exp(-(platt["a"] + platt["b"] * float(raw))))
    return True


def raw_confidence_ece(records: list[dict], outcomes: list) -> float | None:
    """B3's ECE on its stated confidence, before recalibration (C33)."""
    by_id = {o.id: o for o in outcomes if o.kind != "failure"}
    pairs = [(r["score_raw"], by_id[r["id"]].correct_if_answered)
             for r in records if r.get("score_raw") is not None and r["id"] in by_id]
    return M.ece([p for p, _ in pairs], [y for _, y in pairs]) if pairs else None


def judge_record(record: dict, question: dict, provider, corpus: dict, db: Path) -> dict:
    # Which record this judges: a re-run (C37.1) keeps the question id but is
    # a different output, and its old judgment must not be reused.
    out: dict = {"judge_version": J.JUDGE_VERSION, "record_thread": record.get("thread_id"),
                 "record_finished_at": record.get("finished_at")}
    decision = record.get("terminal_decision")
    delivered = record.get("final_report") or record.get("draft") or ""
    state = None
    if record.get("draft") is None and record.get("thread_id"):
        state = load_checkpoint_state(db, record["thread_id"])
    answer = answer_draft(record, state)

    if question["tier"] == "D":
        if record.get("rule") != "system_failure" and delivered:
            out["tier_d"] = J.tier_d(provider, question, delivered)
    else:
        gold = [c["claim"] for c in question["gold_claims"]]
        if decision == "ANSWER" and delivered:
            labels = J.coverage(provider, question["question"], gold, delivered)
            out["coverage_delivered"] = out["coverage_answer"] = labels
        else:
            if decision == "PARTIAL" and delivered:
                out["coverage_delivered"] = J.coverage(provider, question["question"], gold, delivered)
            if answer:
                out["coverage_answer"] = J.coverage(provider, question["question"], gold, answer)

    raw = record.get("draft") if record.get("draft") is not None else (state or {}).get("draft", "")
    if decision in M.ANSWERED and raw:
        g = J.grounding(provider, raw, corpus)
        out["grounding_items"] = g["items"]
        out["grounding"] = [it["label"] for it in g["items"]]
        out["grounding_trimmed"] = g["trimmed"]
    return out


def is_current(judged: dict, record: dict) -> bool:
    """Made by this grader, of this record."""
    return (judged.get("judge_version") == J.JUDGE_VERSION
            and judged.get("record_thread") == record.get("thread_id")
            and judged.get("record_finished_at") == record.get("finished_at"))


# C33.3: the judge's provider retries a 503 three times over ~6 s; Gemini's
# "high demand" spikes last minutes, and on 2 Dec one ended the whole scoring
# run. Judgments are cached per record, so waiting is cheap and resumable.
JUDGE_WAITS_S = (60, 120, 240)
UNAVAILABLE: list[str] = []


def judge_patiently(record, question, provider, corpus, db, *, waits=JUDGE_WAITS_S,
                    sleep=time.sleep):
    from src.llm.rate_limit import QuotaExhausted

    for attempt in range(len(waits) + 1):
        try:
            return judge_record(record, question, provider, corpus, db)
        except QuotaExhausted as exc:
            if attempt == len(waits):
                print(f"  judge unavailable for {record['id']} after {len(waits)} waits "
                      f"({str(exc)[:120]}); left unjudged", file=sys.stderr)
                return None
            print(f"  judge unavailable ({str(exc)[:80]}…); waiting {waits[attempt]} s",
                  file=sys.stderr)
            sleep(waits[attempt])
    return None


def score_config(config: str, split: str, out: Path, questions: dict, corpus: dict,
                 provider, *, judge: bool) -> tuple[list[M.Outcome], bool]:
    records = load_records(out, config, split)
    decided = apply_tau(records, out / "B3" / "tau.json") if config == "B3" else True
    jdir = out / config / split / "judged"
    jdir.mkdir(parents=True, exist_ok=True)
    db = out / "checkpoints.sqlite"
    outcomes, stale, skipped = [], [], []
    for r in records:
        if M.is_failure(r):
            # C33.5: a failed run is graded as a failure whatever a judge
            # says, so it is not judged. On 3 Dec the judge was overloaded
            # and C07, a failure, cost four minutes of waits for nothing.
            outcomes.append(M.grade(r, {}))
            continue
        path = jdir / f"{r['id']}.json"
        judged = json.loads(path.read_text()) if path.exists() else None
        if judged is not None and not is_current(judged, r):
            stale.append(r["id"])
            judged = None
        if judged is None:
            if not judge:
                skipped.append(r["id"])
                continue
            judged = judge_patiently(r, questions[r["id"]], provider, corpus, db)
            if judged is None:
                # The judge stayed unavailable: this record is left unjudged
                # for this invocation (and listed); the next run judges it.
                UNAVAILABLE.append(f"{config}/{r['id']}")
                continue
            _write_atomic(path, judged)
        outcomes.append(M.grade(r, judged))
    if stale:
        print(f"  {config}: {len(stale)} judgment(s) from an older grader "
              f"{'re-judged' if judge else 'SKIPPED (run without --no-judge)'}: "
              f"{', '.join(stale)}", file=sys.stderr)
    elif skipped:
        print(f"  {config}: {len(skipped)} record(s) not yet judged, skipped: "
              f"{', '.join(skipped)}", file=sys.stderr)
    return outcomes, decided


COLUMNS = [("n", "n"), ("failures", "fail"), ("ac_accuracy_answered", "A–C acc (answered)"),
           ("ac_false_abstention", "A–C false abstain"), ("ac_mean_coverage", "A–C coverage"),
           ("d_correct", "D correct"), ("d_false_answer", "D false answer"),
           ("d_wrong_reason", "D wrong reason"), ("hallucination", "halluc."),
           ("halluc_uncited", "of which uncited"), ("miscitation", "miscitation"),
           ("unjudged", "unjudged"),
           ("aurc", "AURC"), ("aurc_ties_avg", "AURC ties avg"), ("acc_at_80_coverage", "acc@80%"), ("ece", "ECE"),
           ("mean_llm_calls", "LLM calls")]


def table(rows: dict[str, dict], notes: dict[str, str],
          cis: dict[str, dict[str, BS.Interval]] | None = None) -> str:
    """The results table; a metric with an interval prints `point [lo, hi]`."""
    cis = cis or {}
    head = "| config | " + " | ".join(c for _, c in COLUMNS) + " |"
    sep = "|---" * (len(COLUMNS) + 1) + "|"
    lines = [head, sep]
    for name, s in rows.items():
        cells = []
        for k, _ in COLUMNS:
            ci = cis.get(name, {}).get(k)
            cells.append(ci.fmt() if ci is not None and s.get(k) is not None else M.fmt(s.get(k)))
        lines.append(f"| {name}{notes.get(name, '')} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparisons(outcomes: dict[str, list], decided: dict[str, bool],
                iterations: int, seed: int) -> tuple[str, dict]:
    """Every present configuration against the agent, paired (C37.5)."""
    if "agent" not in outcomes:
        return "", {}
    md, data = [], {}
    for c, outs in outcomes.items():
        if c == "agent":
            continue
        both_decided = decided.get(c, True) and decided.get("agent", True)
        # An undecided configuration (B3 before its threshold) is compared on
        # score metrics only, as its table row is.
        keys = [k for k in BS.COMPARE_KEYS if both_decided or k not in DECISION_KEYS]
        diffs = BS.paired(outcomes["agent"], outs, iterations=iterations, seed=seed, keys=keys)
        if not diffs:
            continue
        md += [f"### agent (A) vs {c} (B) — {diffs[0].n_paired} paired questions", "",
               "| metric | A | B | A − B [95 % CI] | P(A not better) | better |",
               "|---|---|---|---|---|---|"]
        for d in diffs:
            md.append(f"| {d.key} | {M.fmt(d.a)} | {M.fmt(d.b)} | {d.diff.fmt()} | "
                      f"{M.fmt(d.p_not_better)} | {d.better()} |")
        md.append("")
        data[c] = [{"key": d.key, "a": d.a, "b": d.b, "diff": d.diff.point,
                    "lo": d.diff.lo, "hi": d.diff.hi, "defined": d.diff.defined,
                    "n_paired": d.n_paired, "p_not_better": d.p_not_better,
                    "better": d.better()} for d in diffs]
    if not md:
        return "", {}
    head = ["## Paired comparisons", "",
            f"Bootstrap over shared questions, resampled within tiers ({iterations} "
            f"resamples, seed {seed}). \"better\" names a configuration only when the "
            "whole interval excludes zero; P(A not better) is the share of resamples in "
            "which the agent did not beat B (lower = stronger evidence for the agent).", ""]
    return "\n".join(head + md), data


def hypotheses(outcomes: dict[str, list], iterations: int, seed: int) -> tuple[str, list]:
    """The registered confirmatory tests (C38), each on its own pair."""
    md = ["## Registered hypotheses (C38)", "",
          "Decided before the test split ran. Supported only when the paired 95 % interval "
          "lies wholly on the predicted side of zero (one-sided 0.025 each; two hypotheses, "
          "family 0.05).", "",
          "| | claim | A | B | metric | A | B | A − B [95 % CI] | P(A not better) | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    data = []
    for hid, a, b, key, claim in HYPOTHESES:
        if a not in outcomes or b not in outcomes:
            md.append(f"| {hid} | {claim} | {a} | {b} | {key} | — | — | — | — | not run |")
            data.append({"id": hid, "a": a, "b": b, "key": key, "verdict": "not run"})
            continue
        (d,) = BS.paired(outcomes[a], outcomes[b], iterations=iterations, seed=seed, keys=[key])
        verdict = "supported" if d.better() == "A" else "not supported"
        md.append(f"| {hid} | {claim} | {a} | {b} | {key} | {M.fmt(d.a)} | {M.fmt(d.b)} | "
                  f"{d.diff.fmt()} | {M.fmt(d.p_not_better)} | **{verdict}** |")
        data.append({"id": hid, "a": a, "b": b, "key": key, "a_value": d.a, "b_value": d.b,
                     "diff": d.diff.point, "lo": d.diff.lo, "hi": d.diff.hi,
                     "n_paired": d.n_paired, "p_not_better": d.p_not_better,
                     "verdict": verdict})
    return "\n".join(md), data


# C39 — added after the test results, as a sensitivity check (not a claim).
# At 40 Tier D questions the bootstrap interval for a rate difference is
# coarse: H1's upper bound sat at zero because only a handful of questions
# differ between the agent and B2. The exact sign test on discordant pairs is
# the standard small-sample test for a paired yes/no outcome. It never
# changes a registered verdict, which stays with the bootstrap rule above.
EXACT = (("H1", "agent", "B2"), ("secondary", "agent", "B0"))


def exact_tests(outcomes: dict[str, list]) -> tuple[str, list]:
    md = ["## Sensitivity: exact paired test on Tier D false answers (C39, post hoc)", "",
          "Discordant questions only: one configuration answered an unanswerable question "
          "and the other did not. One-sided exact sign test (McNemar, exact). Reported "
          "whatever it shows; the registered verdicts above are unchanged.", "",
          "| | A | B | paired D questions | A only | B only | p (one-sided) |",
          "|---|---|---|---|---|---|---|"]
    data = []
    for label, a, b in EXACT:
        if a not in outcomes or b not in outcomes:
            continue
        t = BS.sign_test(outcomes[a], outcomes[b])
        md.append(f"| {label} | {a} | {b} | {t.n_paired} | {t.a_only} | {t.b_only} | "
                  f"{M.fmt(t.p_one_sided)} |")
        data.append({"label": label, "a": a, "b": b, **t.__dict__})
    return "\n".join(md), data


# C40 — registered 6 Dec 2026, before any B1 or ablation run (REFERENCE, C40).
# One confirmatory test, its own family: correct answers delivered on the
# answerable questions, agent > B1. Supported only when the paired 95 %
# interval of agent − B1 lies wholly above zero.
H3 = ("H3", "agent", "B1", "ac_correct_delivered",
      "the adaptive decisions (D1-D4, five-way critic routing) deliver more correct "
      "answers than the same pipeline with all of them frozen")
AGENCY_CONFIGS = ("B1", "A1", "A2", "A3", "A4", "A5")
AGENCY_KEYS = ("ac_correct_delivered", "ac_false_abstention", "d_false_answer",
               "hallucination", "mean_llm_calls")
AGENCY_LABEL = {"B1": "all of D1–D4 and five-way routing frozen",
                "A1": "D1 plan revision off", "A2": "D2 route and query fixed",
                "A3": "D3 one round, fixed k", "A4": "D4 uniform budget",
                "A5": "critic routing binary"}


def agency(outcomes: dict[str, list], iterations: int, seed: int) -> tuple[str, dict]:
    """H3 (confirmatory) and the ablations (descriptive), each against the agent."""
    hid, a, b, key, claim = H3
    md = ["## Agency (C40)", "",
          f"**{hid} (registered before any {b} run).** Claim: {claim}. Metric: {key}, "
          "correct answers over all decided A–C questions. Supported only when the paired "
          "95 % interval of agent − B1 lies wholly above zero (one-sided 0.025; its own "
          "family).", ""]
    data: dict = {"H3": {"verdict": "not run"}, "exact": None, "ablations": {}}
    if a in outcomes and b in outcomes:
        (d,) = BS.paired(outcomes[a], outcomes[b], iterations=iterations, seed=seed, keys=[key])
        verdict = "supported" if d.better() == "A" else "not supported"
        t = BS.sign_test(outcomes[a], outcomes[b], outcome=BS.AC_NOT_DELIVERED)
        md += ["| | agent | B1 | agent − B1 [95 % CI] | P(agent not better) | verdict |",
               "|---|---|---|---|---|---|",
               f"| {key} | {M.fmt(d.a)} | {M.fmt(d.b)} | {d.diff.fmt()} | "
               f"{M.fmt(d.p_not_better)} | **{verdict}** |", "",
               f"Registered sensitivity, exact sign test on discordant A–C questions: "
               f"only the agent delivered a correct answer on {t.b_only}, only B1 on "
               f"{t.a_only}; one-sided p = {M.fmt(t.p_one_sided)}. It does not change the "
               f"verdict.", ""]
        data["H3"] = {"a_value": d.a, "b_value": d.b, "diff": d.diff.point, "lo": d.diff.lo,
                      "hi": d.diff.hi, "n_paired": d.n_paired,
                      "p_not_better": d.p_not_better, "verdict": verdict}
        data["exact"] = {"agent_only": t.b_only, "b1_only": t.a_only,
                         "n_paired": t.n_paired, "p_one_sided": t.p_one_sided}
    else:
        md += [f"*Not run yet: {b} has no records on this split.*", ""]

    present = [c for c in AGENCY_CONFIGS if c in outcomes]
    md += ["**Every frozen configuration against the agent (descriptive, not claims).** "
           "Each row is config − agent, so a negative delivered-correct difference "
           "means freezing that decision cost correct answers. Five ablations and B1 on "
           "five metrics: some intervals will exclude zero by chance; none is corrected for "
           "multiplicity.", "",
           "| config | frozen | " + " | ".join(AGENCY_KEYS) + " |",
           "|---|---|" + "---|" * len(AGENCY_KEYS)]
    if "agent" in outcomes:
        agent_row = M.summarise(outcomes["agent"])
        md.append("| agent | nothing | " + " | ".join(M.fmt(agent_row.get(k))
                                                     for k in AGENCY_KEYS) + " |")
    for c in AGENCY_CONFIGS:
        if c not in present or "agent" not in outcomes:
            md.append(f"| {c} | {AGENCY_LABEL[c]} | " + " | ".join("not run" for _ in AGENCY_KEYS) + " |")
            continue
        diffs = BS.paired(outcomes[c], outcomes["agent"], iterations=iterations, seed=seed,
                          keys=AGENCY_KEYS)
        cells = [f"{M.fmt(x.a)} ({x.diff.fmt()})" for x in diffs]
        md.append(f"| {c} | {AGENCY_LABEL[c]} | " + " | ".join(cells) + " |")
        data["ablations"][c] = {x.key: {"value": x.a, "minus_agent": x.diff.point,
                                        "lo": x.diff.lo, "hi": x.diff.hi,
                                        "n_paired": x.n_paired} for x in diffs}
    md += ["", "Cells: the configuration's value (its difference from the agent "
           "[95 % CI]). LLM calls are per question.", ""]
    return "\n".join(md), data


def spot_check(split: str, out: Path, configs: list[str], questions: dict) -> Path:
    items = []
    for c in configs:
        jdir = out / c / split / "judged"
        for p in sorted(jdir.glob("*.json")) if jdir.exists() else []:
            items.append((c, p.stem, json.loads(p.read_text())))
    rng = random.Random(SPOT_SEED)
    sample = rng.sample(items, max(1, round(len(items) * SPOT_FRACTION))) if items else []
    lines = [f"# Judge spot-check — {split} ({len(sample)} of {len(items)} judgments, seed {SPOT_SEED})",
             "", "For each: read the output, then mark whether you agree with every label.",
             "Agreement rate = agreed / total; report it with the metrics (§6.2).", ""]
    for c, qid, j in sample:
        rec = json.loads((out / c / split / f"{qid}.json").read_text())
        q = questions[qid]
        lines += [f"## {c} · {qid} — {q['question']}", "",
                  f"- decision: `{rec.get('terminal_decision')}` ({rec.get('rule')})", ""]
        lines += _judgment_tables(j, q)
        lines += ["<details><summary>output</summary>", "",
                  (rec.get("final_report") or rec.get("draft") or "")[:3000], "", "</details>", "",
                  "- [ ] agree with all labels", ""]
    path = RESULTS / f"spot_check_{split}.md"
    path.write_text("\n".join(lines))
    return path


def _cell(text: str, n: int = 220) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= n else text[: n - 1] + "…"


def _judgment_tables(j: dict, q: dict) -> list[str]:
    """Each label beside what it labels (C37.2). The C37 sheet printed bare
    label lists — twelve SUPPORTED/UNSUPPORTED with no sentences — which a
    human cannot check without rebuilding the alignment by hand."""
    lines: list[str] = []
    if "tier_d" in j:
        lines += [f"**Tier D:** `{j['tier_d'].get('label')}` — {_cell(j['tier_d'].get('reason', ''))}",
                  f"(expected: {_cell(q.get('expected_behavior', ''))})", ""]
    gold = [c["claim"] for c in q.get("gold_claims") or []]
    for key, title in (("coverage_delivered", "Coverage of the delivered report"),
                       ("coverage_answer", "Coverage of the answer draft")):
        labels = j.get(key)
        if not labels or (key == "coverage_answer" and labels == j.get("coverage_delivered")):
            continue
        lines += [f"**{title}**", "", "| label | gold claim |", "|---|---|"]
        lines += [f"| {l} | {_cell(g)} |" for l, g in zip(labels, gold)] + [""]
    items = j.get("grounding_items")
    if items:
        lines += ["**Grounding** (each sentence against the passages it cites)", "",
                  "| # | label | cites | sentence |", "|---|---|---|---|"]
        lines += [f"| {it['i']} | {it['label']} | {', '.join(it['cites']) or '—'} | "
                  f"{_cell(it['sentence'])} |" for it in items] + [""]
    elif j.get("grounding"):
        lines += [f"**Grounding (pre-C37.2, labels only):** `{j['grounding']}`", ""]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="calibration", choices=["calibration", "test"])
    ap.add_argument("--configs", nargs="*", default=ORDER)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--spot-check", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--iterations", type=int, default=BOOT_ITERATIONS,
                    help="bootstrap resamples (config: evaluation.bootstrap_iterations)")
    args = ap.parse_args(argv)

    all_q, _ = load_questions("all")
    questions = {q["id"]: q for q in all_q}
    corpus = {p["id"]: p for p in json.loads(CORPUS.read_text())["passages"]}
    provider = None
    if not args.no_judge:
        from src.llm.provider import LLMProvider
        provider = LLMProvider(eval_config(get_config(), "agent", args.split, args.out))

    rows, notes, present, cis, all_outcomes, decided_by = {}, {}, [], {}, {}, {}
    for c in args.configs:
        outcomes, decided = score_config(c, args.split, args.out, questions, corpus,
                                         provider, judge=not args.no_judge)
        if not outcomes:
            continue
        present.append(c)
        all_outcomes[c], decided_by[c] = outcomes, decided
        rows[c] = M.summarise(outcomes)
        if c == "B3":
            b3_records = load_records(args.out, "B3", args.split)
            apply_tau(b3_records, args.out / "B3" / "tau.json")
            rows[c]["ece_raw_confidence"] = raw_confidence_ece(b3_records, outcomes)
        keys = BS.CI_KEYS if decided else [k for k in BS.CI_KEYS if k not in DECISION_KEYS]
        cis[c] = BS.intervals(outcomes, iterations=args.iterations, seed=BOOT_SEED, keys=keys)
        if not decided:
            notes[c] = " ¹"
            for k in DECISION_KEYS:
                rows[c][k] = None

    md = [f"# Metrics — {args.split} split", "", table(rows, notes, cis), "",
          f"Each rate and score: point estimate [95 % bootstrap CI] — questions resampled "
          f"within tiers, {args.iterations} resamples, seed {BOOT_SEED} (REFERENCE, C37.5).", ""]
    if notes:
        md.append("¹ decisions pending: B3's threshold is chosen at C33; score metrics only.")
    if rows.get("B3", {}).get("ece_raw_confidence") is not None:
        md.append(f"B3's scores are its stated confidence recalibrated with the map fitted at "
                  f"C33 (as the agent's are); ECE on the raw stated confidence: "
                  f"{M.fmt(rows['B3']['ece_raw_confidence'])}.")
    hyp_md, hyp_data = hypotheses(all_outcomes, args.iterations, BOOT_SEED)
    md += ["", hyp_md]
    exact_md, exact_data = exact_tests(all_outcomes)
    if exact_data:
        md += ["", exact_md]
    agency_md, agency_data = agency(all_outcomes, args.iterations, BOOT_SEED)
    md += ["", agency_md]
    cmp_md, cmp_data = comparisons(all_outcomes, decided_by, args.iterations, BOOT_SEED)
    if cmp_md:
        md += ["", cmp_md]
    md.append("\nRules: REFERENCE.md, C37, C37.2 and C37.5 entries. Judge: gemini-3.1-flash-lite (JUDGE role).")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"metrics_{args.split}.md").write_text("\n".join(md) + "\n")
    payload = {c: dict(rows[c], ci={k: {"lo": v.lo, "hi": v.hi, "defined": v.defined}
                                    for k, v in cis.get(c, {}).items()})
               for c in rows}
    payload["_comparisons"] = cmp_data
    payload["_hypotheses"] = hyp_data
    payload["_exact_tests"] = exact_data
    payload["_agency"] = agency_data
    payload["_bootstrap"] = {"iterations": args.iterations, "seed": BOOT_SEED,
                             "stratified_by": "tier", "alpha": BS.ALPHA}
    (RESULTS / f"metrics_{args.split}.json").write_text(json.dumps(payload, indent=2))
    print("\n".join(md))
    if args.spot_check:
        print(f"\nspot-check sheet: {spot_check(args.split, args.out, present, questions)}")
    if UNAVAILABLE:
        # The table above is INCOMPLETE: say so where it cannot be missed, and
        # exit non-zero so a chained `&& git commit` does not record it.
        print(f"\nINCOMPLETE: the judge was unavailable for {len(UNAVAILABLE)} record(s): "
              f"{', '.join(UNAVAILABLE)}. Run the same command again later; judged records "
              f"are kept.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
