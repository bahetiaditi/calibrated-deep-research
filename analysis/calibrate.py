#!/usr/bin/env python3
"""C33: fit the sufficiency recalibration and choose τ on the calibration split.

    python -m analysis.calibrate

Reads the agent's calibration records and their C37.2 judgments (run
`analysis.score --split calibration` first), and writes:

  results/sufficiency_recalibration.json   the agent's model and τ_answer —
                                           loaded by the scorer (C33)
  results/eval/B3/tau.json                 B3's τ and its recalibration,
                                           applied at scoring time
  results/calibration_report.md / .json    what was fitted, on what, and how
                                           well, on leave-one-out probabilities

Every rule here was fixed before the labels existed: REFERENCE, "C33
pre-registration". Zero LLM calls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

from analysis.score import is_current
from src.config import get_config
from src.eval import metrics as M
from src.sufficiency import recalibration as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eval"
RESULTS = ROOT / "results"
HARD_RULES = ("premise_refuted", "system_failure", "no_evidence")
BINS = 5


# -- data ---------------------------------------------------------------------------


def verified_fraction(record: dict) -> float:
    """#14's aggregate: SUPPORTED over all critic findings, uncited included."""
    findings = record.get("critic_findings") or []
    return (sum(f.get("verdict") == "SUPPORTED" for f in findings) / len(findings)
            if findings else 0.0)


def load_sample(out: Path, split: str = "calibration") -> tuple[list[dict], dict]:
    """Threshold-decided agent records with a usable label.

    Returns rows {id, tier, x, y, v, record} and a count of what was left
    out and why — every exclusion is reported, none is silent.
    """
    d = out / "agent" / split
    excluded = {"hard_rule": [], "failure": [], "no_score": [], "not_judged": [],
                "label_unjudged": []}
    rows = []
    for p in sorted(d.glob("*.json")):
        if p.name == "manifest.json":
            continue
        r = json.loads(p.read_text())
        if r.get("rule") in HARD_RULES:
            excluded["hard_rule"].append(r["id"])
            continue
        if r.get("infra_failures") or r.get("rule") == "system_failure":
            excluded["failure"].append(r["id"])
            continue
        if r.get("score") is None:
            excluded["no_score"].append(r["id"])
            continue
        jpath = d / "judged" / f"{r['id']}.json"
        judged = json.loads(jpath.read_text()) if jpath.exists() else None
        if judged is None or not is_current(judged, r):
            excluded["not_judged"].append(r["id"])
            continue
        outcome = M.grade(r, judged)
        if outcome.selective_unjudged:
            excluded["label_unjudged"].append(r["id"])
            continue
        # x unrounded, from where either scorer records it (the stored score
        # is rounded to 4 places, and on test records it is p, not x).
        x = x_of(r)
        rows.append({"id": r["id"], "tier": r.get("tier"),
                     "x": x if x is not None else float(r["score"]),
                     "y": int(bool(outcome.correct_if_answered)),
                     "v": verified_fraction(r), "record": r})
    return rows, excluded


def load_b3(out: Path, ids: list[str], split: str = "calibration") -> dict[str, float | None]:
    """B3's stated confidence for the agent sample's questions."""
    d = out / "B3" / split
    conf = {}
    for qid in ids:
        p = d / f"{qid}.json"
        conf[qid] = json.loads(p.read_text()).get("score") if p.exists() else None
    return conf


# -- the rules ------------------------------------------------------------------------


def choose_threshold(xs, ys, target_risk: float) -> dict:
    """Pre-registered τ rule. The lowest threshold whose answered set meets
    the target risk; if none does, the lowest-risk threshold, ties to the
    lower threshold (more coverage). Reports what was achieved."""
    candidates = []
    for t in sorted(set(xs)):
        answered = [y for x, y in zip(xs, ys) if x >= t]
        if answered:
            risk = 1 - sum(answered) / len(answered)
            candidates.append((t, risk, len(answered) / len(xs)))
    met = [c for c in candidates if c[1] <= target_risk]
    if met:
        t, risk, cov = min(met, key=lambda c: c[0])
        rule = "target met"
    else:
        best = min(c[1] for c in candidates)
        t, risk, cov = min((c for c in candidates if c[1] == best), key=lambda c: c[0])
        rule = "target not reachable: lowest-risk threshold"
    return {"threshold": t, "achieved_risk": risk, "coverage": cov,
            "target_risk": target_risk, "rule": rule,
            "candidates": [{"threshold": c[0], "risk": c[1], "coverage": c[2]}
                           for c in candidates]}


def auroc(scores, ys) -> float | None:
    pos = [s for s, y in zip(scores, ys) if y]
    neg = [s for s, y in zip(scores, ys) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def reliability(probs, ys, bins: int = BINS) -> list[dict]:
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            out.append({"bin": f"{lo:.1f}–{hi:.1f}", "n": len(idx),
                        "mean_p": mean(probs[i] for i in idx),
                        "accuracy": mean(ys[i] for i in idx)})
    return out


def two_feature_loo(rows, c: float) -> list[float]:
    """#14's comparison model, leave-one-out: y ~ x + v."""
    from sklearn.linear_model import LogisticRegression

    def predict(train, train_y, point):
        if len(set(train_y)) < 2:
            return sum(train_y) / len(train_y)
        m = LogisticRegression(C=c, solver="lbfgs").fit(train, train_y)
        return float(m.predict_proba([point])[0][1])

    feats = [[r["x"], r["v"]] for r in rows]
    return R.loo_probabilities(feats, [r["y"] for r in rows], predict=predict)


def assess(name: str, xs, ys, target_risk: float, c: float) -> dict:
    """Fit, leave-one-out, threshold: everything reported for one score."""
    model = R.fit(xs, ys, feature=name, c=c)
    loo = R.loo_probabilities(xs, ys, feature=name, c=c)
    choice = choose_threshold(xs, ys, target_risk)
    return {
        "model": model.to_dict(),
        "n": len(xs), "positives": sum(ys),
        "auroc_score": auroc(xs, ys),
        "aurc_score": M.aurc(xs, [bool(y) for y in ys]),
        "loo": {"log_loss": R.log_loss(loo, ys), "brier": R.brier(loo, ys),
                "ece": M.ece(loo, [bool(y) for y in ys], bins=BINS),
                "auroc": auroc(loo, ys), "reliability": reliability(loo, ys)},
        "threshold": choice,
        "tau": model.predict(choice["threshold"]),
        "loo_probabilities": loo,
    }


# -- AV, the secondary policy (registered 2 Dec, before any test run) ---------------------


def x_of(record: dict) -> float | None:
    """Fraction of core sub-questions resolved, under either scorer."""
    rf = (record.get("decision") or {}).get("run_features") or {}
    x = rf.get("fraction_resolved")
    return None if x is None else float(x)


def choose_av_threshold(rows, target_risk: float) -> dict:
    """The primary's τ rule on AV's own answered set {x > 0 and v ≥ t},
    coverage over all rows; candidates are v values of rows with x > 0."""
    n = len(rows)
    gated = [r for r in rows if r["x"] > 0]
    candidates = []
    for t in sorted({r["v"] for r in gated}):
        answered = [r["y"] for r in gated if r["v"] >= t]
        if answered:
            candidates.append((t, 1 - sum(answered) / len(answered), len(answered) / n))
    met = [c for c in candidates if c[1] <= target_risk]
    if met:
        t, risk, cov = min(met, key=lambda c: c[0])
        rule = "target met"
    else:
        best = min(c[1] for c in candidates)
        t, risk, cov = min((c for c in candidates if c[1] == best), key=lambda c: c[0])
        rule = "target not reachable: lowest-risk threshold"
    return {"threshold": t, "achieved_risk": risk, "coverage": cov, "target_risk": target_risk,
            "rule": rule, "candidates": [{"threshold": c[0], "risk": c[1], "coverage": c[2]}
                                         for c in candidates]}


def av_policy(rows, target_risk: float, c: float) -> dict:
    gated = [r for r in rows if r["x"] > 0]
    closed = [r for r in rows if r["x"] <= 0]
    model = R.fit([r["v"] for r in gated], [r["y"] for r in gated], feature="verified_fraction", c=c)
    base = (sum(r["y"] for r in closed) / len(closed)) if closed else 0.0
    choice = choose_av_threshold(rows, target_risk)
    policy = {"v_threshold": choice["threshold"], "model": model.to_dict(),
              "x_zero_rate": base, "target_risk": target_risk,
              "achieved_risk": choice["achieved_risk"], "coverage": choice["coverage"],
              "source": "C33 calibration split; registered 2 Dec 2026 before any test run"}
    scores = [av_score(r["x"], r["v"], policy) for r in rows]
    ys = [r["y"] for r in rows]
    decisions = [av_decide(r["x"], r["v"], policy) for r in rows]
    return {"policy": policy, "threshold": choice,
            "auroc_score": auroc(scores, ys), "aurc_score": M.aurc(scores, [bool(y) for y in ys]),
            "ece_in_sample": M.ece(scores, [bool(y) for y in ys], bins=BINS),
            "decisions": dict(zip([r["id"] for r in rows], decisions))}


def av_decide(x: float | None, v: float, policy: dict) -> str:
    if x is None or x <= 0:
        return "ABSTAIN"
    return "ANSWER" if v >= policy["v_threshold"] else "ABSTAIN"


def av_score(x: float | None, v: float, policy: dict) -> float:
    if x is None or x <= 0:
        return float(policy["x_zero_rate"])
    return R.Recalibration.from_dict(policy["model"]).predict(v)


# -- stage 1, exploratory ----------------------------------------------------------------


def stage1_exploration(records: list[dict]) -> dict:
    """Feature means by critic-derived label, for the sub-questions that own
    claims. Description only: no model, no decision (pre-registration)."""
    from src.sufficiency.model import derive_sub_question_labels

    by_label: dict[int, list[dict]] = {0: [], 1: []}
    unlabelled = 0
    for r in records:
        subs = (r.get("decision") or {}).get("sub_questions") or []
        labels = derive_sub_question_labels(subs, r.get("critic_findings") or [])
        for s in subs:
            if s["id"] in labels:
                by_label[labels[s["id"]]].append(s.get("features") or {})
            else:
                unlabelled += 1
    names = sorted({k for group in by_label.values() for f in group for k in f})
    means = {}
    for n in names:
        means[n] = {str(lbl): (mean(v for f in group if (v := f.get(n)) is not None)
                               if any(f.get(n) is not None for f in group) else None)
                    for lbl, group in by_label.items()}
    return {"labelled": {str(k): len(v) for k, v in by_label.items()},
            "unlabelled": unlabelled, "feature_means": means}


# -- main ------------------------------------------------------------------------------


def calibrate(out: Path = OUT, results: Path = RESULTS, *, target_risk: float | None = None,
              c: float = R.DEFAULT_C, write: bool = True,
              allow_incomplete: bool = False) -> dict:
    cfg = get_config()
    target = float(target_risk if target_risk is not None
                   else cfg.get("sufficiency.thresholds.target_risk", 0.10))
    rows, excluded = load_sample(out)
    incomplete = {k: excluded[k] for k in ("failure", "not_judged") if excluded[k]}
    if incomplete and not allow_incomplete:
        # C33.3: a failed run or a missing judgment means the calibration set
        # is not finished. On 2 Dec the fit ran on 17 questions with B09 and
        # C08 (failed runs) silently left out. Refuse rather than fit less.
        raise SystemExit(
            "refused: the calibration set is incomplete — "
            + "; ".join(f"{k}: {', '.join(v)}" for k, v in incomplete.items())
            + ". Re-run the failed questions and the judge first "
              "(or --allow-incomplete for a look that is not the fit).")
    if not rows:
        raise SystemExit("no judged calibration records: run "
                         "`python -m analysis.score --split calibration --configs agent B3` first")
    xs, ys = [r["x"] for r in rows], [r["y"] for r in rows]
    agent = assess("fraction_resolved", xs, ys, target, c)

    # #14 — an analysis, not a predictor (pre-registration).
    two = two_feature_loo(rows, c)
    v14 = {"loo_log_loss_x": agent["loo"]["log_loss"],
           "loo_log_loss_x_v": R.log_loss(two, ys),
           "loo_brier_x_v": R.brier(two, ys),
           "auroc_v": auroc([r["v"] for r in rows], ys)}
    v14["improves"] = v14["loo_log_loss_x_v"] < v14["loo_log_loss_x"]

    # B3 — the same recalibration and rule, on the same questions.
    conf = load_b3(out, [r["id"] for r in rows])
    b3_rows = [(r, conf[r["id"]]) for r in rows if conf.get(r["id"]) is not None]
    b3 = None
    if b3_rows:
        bx, by = [float(cv) for _, cv in b3_rows], [r["y"] for r, _ in b3_rows]
        b3 = assess("verbalized_confidence", bx, by, target, c)
        b3["raw_ece"] = M.ece(bx, [bool(y) for y in by], bins=BINS)
        b3["missing_confidence"] = [r["id"] for r in rows if conf.get(r["id"]) is None]

    av = av_policy(rows, target, c)

    report = {
        "source": "C33 calibration split",
        "av": av,
        "pre_registration": "REFERENCE.md, 'C33 pre-registration'",
        "target_risk": target, "c": c,
        "sample": [{k: r[k] for k in ("id", "tier", "x", "y", "v")} for r in rows],
        "excluded": excluded,
        "agent": {k: v for k, v in agent.items() if k != "loo_probabilities"},
        "verification_aggregate_14": v14,
        "b3": ({k: v for k, v in b3.items() if k != "loo_probabilities"} if b3 else None),
        "stage1_exploratory": stage1_exploration([r["record"] for r in rows]),
    }
    if write:
        R.save(results / "sufficiency_recalibration.json", {
            "model": agent["model"], "tau_answer": agent["tau"],
            "x_threshold": agent["threshold"]["threshold"],
            "achieved_risk": agent["threshold"]["achieved_risk"],
            "coverage": agent["threshold"]["coverage"], "target_risk": target,
            "source": "C33 calibration split"})
        if b3:
            R.save(out / "B3" / "tau.json", {
                "tau": b3["threshold"]["threshold"],          # on raw confidence
                "platt": {"a": b3["model"]["a"], "b": b3["model"]["b"]},
                "achieved_risk": b3["threshold"]["achieved_risk"],
                "coverage": b3["threshold"]["coverage"], "target_risk": target,
                "source": "C33 calibration split"})
        R.save(out / "AV" / "policy.json", av["policy"])
        R.save(results / "calibration_report.json", report)
        (results / "calibration_report.md").write_text(render(report))
    return report


def _f(v, d=3):
    return "—" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


# C38. LOO AUROC was pre-registered (C33) and is kept, but it is not a
# measure of ranking at this size: leaving a positive out lowers the
# intercept for exactly that fold, so its own prediction drops, and with a
# weak slope that shift outweighs the signal. Simulated (19 questions, a
# real but weak signal, 300 draws): in-sample AUROC 0.64, LOO AUROC 0.21.
# Run 2 (3 Dec): x 0.714 → 0.488; B3 0.804 → 0.214. The score's own AUROC
# is the ranking measure (a monotone recalibration cannot change it).
LOO_AUROC_NOTE = ("² Leave-one-out AUROC is biased far below the score's AUROC at this size "
                  "(each fold's refit shifts the left-out point's own prediction; simulated "
                  "with 19 questions and a weak real signal: 0.64 in-sample, 0.21 LOO). "
                  "Reported because it was registered; the ranking measure is AUROC (score).")


def render(rep: dict) -> str:
    a, b3, v14 = rep["agent"], rep["b3"], rep["verification_aggregate_14"]
    lines = ["# C33 — calibration report", "",
             f"Rules fixed before the labels: {rep['pre_registration']}. "
             f"Target risk {rep['target_risk']:.2f}; L2 C = {rep['c']}.", "",
             f"**Sample:** {a['n']} threshold-decided calibration questions, "
             f"{a['positives']} correct if answered.",
             "Excluded: " + ", ".join(f"{k} {len(v)} ({', '.join(v) or '—'})"
                                       for k, v in rep["excluded"].items()), ""]

    def block(title, s):
        m, t = s["model"], s["threshold"]
        out = [f"## {title}", "",
               f"p = σ({m['a']:.3f} + {m['b']:.3f} · {m['feature']})", "",
               "| AUROC (score) | AURC (score) | LOO log-loss | LOO Brier | LOO ECE | LOO AUROC ² |",
               "|---|---|---|---|---|---|",
               f"| {_f(s['auroc_score'])} | {_f(s['aurc_score'])} | {_f(s['loo']['log_loss'])} | "
               f"{_f(s['loo']['brier'])} | {_f(s['loo']['ece'])} | {_f(s['loo']['auroc'])} |", "",
               f"**τ:** {m['feature']} ≥ {_f(t['threshold'])} → p ≥ {_f(s['tau'])} "
               f"({t['rule']}; achieved risk {_f(t['achieved_risk'])}, coverage "
               f"{_f(t['coverage'])})", "",
               "| threshold | risk | coverage |", "|---|---|---|"]
        out += [f"| {_f(c['threshold'])} | {_f(c['risk'])} | {_f(c['coverage'])} |"
                for c in t["candidates"]]
        out += ["", "Reliability (leave-one-out):", "", "| bin | n | mean p | accuracy |",
                "|---|---|---|---|"]
        out += [f"| {r['bin']} | {r['n']} | {_f(r['mean_p'])} | {_f(r['accuracy'])} |"
                for r in s["loo"]["reliability"]]
        return out + [""]

    lines += block("Agent: fraction of core sub-questions resolved", a)
    if b3:
        lines += block("B3: verbalized confidence", b3)
        lines += [f"B3 raw-confidence ECE (no recalibration): {_f(b3['raw_ece'])}. "
                  f"Missing confidence: {', '.join(b3['missing_confidence']) or 'none'}.", ""]
    lines += [LOO_AUROC_NOTE, ""]
    lines += ["## #14 — verification aggregate (analysis only)", "",
              f"Leave-one-out log-loss, x alone {_f(v14['loo_log_loss_x'])}; x + v "
              f"{_f(v14['loo_log_loss_x_v'])} — {'lower' if v14['improves'] else 'not lower'}. "
              f"AUROC of v alone {_f(v14['auroc_v'])}. The deployed model stays one-predictor "
              "(pre-registration).", ""]
    av = rep.get("av")
    if av:
        p, t = av["policy"], av["threshold"]
        lines += ["## AV — secondary policy (registered before any test run)", "",
                  f"ABSTAIN if x = 0; else ANSWER iff v ≥ **{_f(p['v_threshold'])}** "
                  f"({t['rule']}; achieved risk {_f(t['achieved_risk'])}, coverage "
                  f"{_f(t['coverage'])}).",
                  f"Score: p = σ({p['model']['a']:.3f} + {p['model']['b']:.3f} · v) for x > 0; "
                  f"{_f(p['x_zero_rate'])} (calibration rate) for x = 0.",
                  f"AUROC {_f(av['auroc_score'])}, AURC {_f(av['aurc_score'])}, in-sample ECE "
                  f"{_f(av['ece_in_sample'])}.",
                  "**In-sample and optimistic:** v* and the score were fitted on these same "
                  "questions, so these numbers flatter AV by construction (a 0-of-5 error rate "
                  "is consistent with a true rate near 45 %). The test split is the measure.", "",
                  "| threshold | risk | coverage |", "|---|---|---|"]
        lines += [f"| {_f(c['threshold'])} | {_f(c['risk'])} | {_f(c['coverage'])} |"
                  for c in t["candidates"]]
        lines += [""]
    s1 = rep["stage1_exploratory"]
    lines += ["## Stage 1 — exploratory", "",
              f"Sub-questions with a critic-derived label: {s1['labelled']} "
              f"(unlabelled: {s1['unlabelled']}). Feature means by label:", "",
              "| feature | label 0 | label 1 |", "|---|---|---|"]
    lines += [f"| {n} | {_f(v.get('0'))} | {_f(v.get('1'))} |"
              for n, v in s1["feature_means"].items()]
    avd = (rep.get("av") or {}).get("decisions", {})
    lines += ["", "## Per question", "", "| id | tier | x | v | correct if answered | AV |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['tier']} | {_f(r['x'], 2)} | {_f(r['v'], 2)} | {r['y']} | "
              f"{avd.get(r['id'], '—')} |" for r in rep["sample"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="look at a partial set (implies --dry-run: nothing is written)")
    args = ap.parse_args(argv)
    rep = calibrate(args.out, RESULTS, write=not (args.dry_run or args.allow_incomplete),
                    allow_incomplete=args.allow_incomplete)
    print(render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
