"""Critic — per-claim entailment judgment (C23).

This is the node the project's grounding metrics are computed from, so its
errors become the reported numbers. Three decisions follow from that.

**Three categories, not two.** A draft contains cited claims, uncited claims,
and sentences that assert nothing. The C18 run produced four uncited
sentences that were correct *summaries* of claims cited immediately above;
counting those as UNSUPPORTED would have put them in the hallucination rate
(§5.5) and made the metric measure the synthesizer's citation habits rather
than the system's grounding. `NOT_A_CLAIM` sentences are excluded from the
denominator entirely rather than scored.

The classification is deliberately biased: when the model is unsure, the
prompt tells it to call something a CLAIM. Judging a transition is harmless;
excusing a claim is not. The error that matters is the one that hides an
unsupported assertion.

**One call for the whole draft.** §7.1's arithmetic makes this a hard
requirement rather than an optimisation: per-claim calls would be 8-10 per
question against a budget of roughly 9, so the critic alone would exceed the
entire run. Batching also reduces variance — one judge seeing all claims
together applies a more consistent standard than ten independent calls.

**Every substantial sentence is classified, cited or not.** A cited sentence
needs two judgments — is it a claim, and does its citation support it. An
uncited one needs only the first: if it is a claim it is UNSUPPORTED by
definition. Skipping uncited sentences was cheaper and wrong, because it
conflated "no citation" with "not a claim", and no length heuristic
distinguishes "The second approach differs" from "FlashAttention-2 reaches
73% of peak". Both land in the hallucination rate if guessed wrong, in
opposite directions.

**A fourth category since C27.5: GAP_STATEMENT.** "The evidence does not
establish X" — the form the partial prompt requires for a gap — asserts
nothing about the world and cites nothing, so the three-category scheme
scored it as an uncited claim: UNSUPPORTED, in the hallucination rate. Pure
gap statements are now excluded from the claim denominator and kept, so
they can be audited. A mixed sentence is a CLAIM; a cited one is never a
gap statement.

Five-way routing on what to *do* about a verdict is C24. This node decides
only what is true.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.config import Config, get_config
from src.llm.provider import CHAIN_RECOVERED, LLMProvider, ProviderError, Role
from src.llm.rate_limit import QuotaExhausted
from src.prompts import render
from src.state import ClaimVerification, Passage, ResearchState, evidence_window, source_label

log = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[(P[0-9a-f]{12})\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'\[])")
# One or more citations at the very start of a fragment, which means the
# writer put them after the full stop of the previous sentence.
LEADING_CITATION = re.compile(r"^(?:\[P[0-9a-f]{12}\]\s*)+")

SUPPORTED = "SUPPORTED"
PARTIAL = "PARTIAL"
UNSUPPORTED = "UNSUPPORTED"
CONTRADICTED = "CONTRADICTED"
NOT_A_CLAIM = "NOT_A_CLAIM"
# C27.5. A sentence asserting only that the evidence does not establish
# something. The partial prompt (C18) REQUIRES this form for gaps; scoring it
# as an uncited claim put every honest gap statement into the hallucination
# rate — penalising exactly the behaviour the abstention layer exists to
# produce. Excluded from the claim denominator like NOT_A_CLAIM, but kept and
# counted separately, so it can be audited rather than merely excused.
GAP_STATEMENT = "GAP_STATEMENT"

# How many times a failed critique batch may be halved (C28.3): 2 levels =
# at most 4 calls for one review, spent only when a batch fails.
MAX_SPLIT_DEPTH = 2
NO_VERDICT = "no verdict returned"
VERDICTS = (SUPPORTED, PARTIAL, UNSUPPORTED, CONTRADICTED)

# Below this a sentence is almost certainly connective tissue. Used only to
# skip the model, never to assign a verdict — anything longer is classified
# by the model, which is what the three-category prompt is for.
MIN_SENTENCE_CHARS = 25

# C37.3: the critic's own 800-character cut is gone; it sees exactly the
# window the synthesizer wrote from (state.EVIDENCE_WINDOW_CHARS). A verifier
# that sees less than the writer rejects claims for text it was not shown.


@dataclass
class Sentence:
    index: int
    text: str
    citations: list[str] = field(default_factory=list)

    @property
    def is_cited(self) -> bool:
        return bool(self.citations)


@dataclass
class CriticReport:
    findings: list[ClaimVerification] = field(default_factory=list)
    discourse_sentences: int = 0
    gap_statements: list[str] = field(default_factory=list)
    error: str | None = None
    # C37.4: sentences still without a verdict after the re-ask. They stand as
    # UNSUPPORTED (no claim passes unverified) but are counted, so a record
    # can tell the critic's failure from the draft's.
    missing_verdicts: int = 0

    @property
    def claims(self) -> int:
        return len(self.findings)

    def count(self, verdict: str) -> int:
        return sum(1 for f in self.findings if f["verdict"] == verdict)

    @property
    def grounding_precision(self) -> float | None:
        """Fraction of claims whose citation actually supports them.

        None with no claims — a draft that asserts nothing has no grounding
        to measure, and reporting 0.0 or 1.0 would both be inventions.
        """
        if not self.findings:
            return None
        return self.count(SUPPORTED) / len(self.findings)

    @property
    def unsupported_rate(self) -> float | None:
        """§5.5's hallucination rate: claims with no support or bad support.

        The denominator is CLAIMS, never sentences. Counting discourse
        sentences would depress this uniformly across the agent and all four
        baselines — not changing which wins, but making the absolute numbers
        meaningless and incomparable to published figures.
        """
        if not self.findings:
            return None
        bad = self.count(UNSUPPORTED) + self.count(CONTRADICTED)
        return bad / len(self.findings)


class Critic:
    def __init__(
        self,
        config: Config | None = None,
        *,
        provider: LLMProvider | None = None,
        tracer: Any = None,
        budget: Any = None,
    ) -> None:
        self.cfg = config or get_config()
        self.provider = provider or LLMProvider(self.cfg, tracer=tracer)
        self.tracer = tracer
        self.budget = budget

    # -- main entry point ---------------------------------------------------

    def review(self, state: ResearchState) -> CriticReport:
        draft = (state.get("draft") or "").strip()
        if not draft:
            return CriticReport(error="no draft to review")

        sentences = segment(draft)
        evidence = {p["id"]: p for p in (state.get("evidence") or [])}
        owners = passage_owners(state)
        contradicted = contradicted_passages(state.get("contradictions") or [])

        # Every sentence long enough to assert something goes to the model,
        # cited or not — but for different reasons.
        #
        # A cited sentence needs two judgments: is it a claim, and does its
        # citation support it. An uncited one needs only the first: if it is
        # a claim it is UNSUPPORTED by definition, since there is nothing to
        # verify it against. Skipping uncited sentences entirely was cheaper
        # and wrong — it conflated "no citation" with "not a claim", and a
        # length heuristic cannot tell "The second approach differs" (28
        # characters, pure discourse) from "FlashAttention-2 reaches 73% of
        # peak" (also short, a claim). Both end up in the hallucination rate
        # if guessed wrong, in opposite directions.
        judged = [s for s in sentences if len(s.text) >= MIN_SENTENCE_CHARS]
        trivial = len(sentences) - len(judged)

        findings: list[ClaimVerification] = []
        discourse = trivial
        gap_statements: list[str] = []

        if judged:
            try:
                verdicts = self._judge_split(state, judged, evidence, contradicted)
            except Exception as exc:  # noqa: BLE001
                # A critic that crashes loses the whole verification pass.
                # Degrading to "unverified" keeps the run alive and is
                # visible in the findings rather than silently absent.
                log.warning("critic judgment failed: %s", exc)
                return CriticReport(
                    findings=[
                        self._finding(s, UNSUPPORTED,
                                      f"critic unavailable ({type(exc).__name__})",
                                      evidence, _owner(s, owners))
                        for s in judged
                    ],
                    discourse_sentences=discourse,
                    error=str(exc),
                )

            missing_verdicts = 0
            for sentence in judged:
                if sentence.index not in verdicts:
                    missing_verdicts += 1
                verdict, reasoning = verdicts.get(
                    sentence.index, (UNSUPPORTED, NO_VERDICT)
                )
                if verdict == NOT_A_CLAIM:
                    discourse += 1
                    continue
                if verdict == GAP_STATEMENT:
                    if not sentence.is_cited:
                        gap_statements.append(sentence.text)
                        continue
                    # A sentence citing a passage makes a checkable claim
                    # about that passage, so it cannot be a pure statement
                    # of absence. No support verdict was given for it, and
                    # every ambiguity resolves against the claim (C23).
                    verdict, reasoning = UNSUPPORTED, (
                        "classified as a gap statement but cites a passage; "
                        "a cited sentence is a checkable claim"
                    )
                if not sentence.is_cited:
                    # The model classified it as a claim; the absence of a
                    # citation decides the verdict, whatever the model said
                    # about support it could not have checked.
                    verdict = UNSUPPORTED
                    reasoning = (
                        "no citation — nothing to verify the claim against"
                        # C37.4: an unjudged uncited sentence might have been
                        # a gap statement or discourse; say it was unjudged.
                        + (f"; {NO_VERDICT}" if reasoning == NO_VERDICT else "")
                    )
                findings.append(
                    self._finding(sentence, verdict, reasoning, evidence,
                                  _owner(sentence, owners))
                )

        report = CriticReport(findings=findings, discourse_sentences=discourse,
                              gap_statements=gap_statements,
                              missing_verdicts=missing_verdicts if judged else 0)
        self._trace(report, len(sentences))
        return report

    # -- the single batched call --------------------------------------------

    def _judge_split(
        self,
        state: ResearchState,
        sentences: Sequence[Sentence],
        evidence: dict[str, Passage],
        contradicted: set[str],
        depth: int = 0,
    ) -> dict[int, tuple[str, str]]:
        """Judge in one call; if that fails, judge each half (C28.3).

        The critic judges every sentence in one batched call, so its output
        grows with the draft. gpt-oss spends reasoning tokens from the same
        2,048-token output cap, and on the C28.2 live run the batch ran out
        before any JSON was written: `json_validate_failed` with an EMPTY
        generation, on all three judgment models in turn. The whole
        verification pass was lost, and the run abstained on placeholders.
        Halving the batch halves both the prompt and the output it needs.
        Extra calls are spent only when a batch actually fails; at
        MAX_SPLIT_DEPTH (two levels, at most four calls) the failure stands.
        """
        try:
            verdicts = self._judge(state, sentences, evidence, contradicted)
        except Exception as exc:  # noqa: BLE001
            if depth >= MAX_SPLIT_DEPTH or len(sentences) < 2:
                raise
            half = len(sentences) // 2
            log.warning("critic batch of %d failed (%s); judging halves",
                        len(sentences), type(exc).__name__)
            if self.tracer is not None:
                self.tracer.note("critic_split", sentences=len(sentences),
                                 depth=depth + 1, error=str(exc)[:200])
            verdicts = self._judge_split(state, sentences[:half], evidence,
                                         contradicted, depth + 1)
            verdicts.update(self._judge_split(state, sentences[half:], evidence,
                                              contradicted, depth + 1))
            if self.tracer is not None and isinstance(exc, (QuotaExhausted, ProviderError)):
                # C33.5. Both halves came back, so the failed call's batch is
                # judged in full: the exhausted-chain note the provider left
                # for it no longer marks a degraded critique. Before this,
                # C37.4.1 failed the run anyway — C01, C07 and C08 in run 2
                # were recorded as failures with complete critiques. Only
                # errors that leave such a note are paired with one.
                self.tracer.note(CHAIN_RECOVERED, by="critic_split",
                                 sentences=len(sentences), depth=depth + 1)
            return verdicts

        # C37.4. A call that SUCCEEDS can still leave sentences unjudged. When
        # the output is cut at max_output_tokens, `extract_json` closes the
        # truncated array (C3's repair), so the call parses, no exception is
        # raised, split-on-failure never fires — and every sentence after
        # the cut defaulted to UNSUPPORTED "no verdict returned". Live, A09
        # (calibration, a1): four correctly cited claims, including the
        # 225 TFLOPs/s result, marked unverified in the user's report and
        # sent to the router as failures. Three individually correct rules
        # (repair truncation; resolve missing verdicts against the claim;
        # split only on exceptions) combining badly.
        #
        # The missing sentences are judged again, alone: a smaller batch
        # needs less output, and it is a different prompt, so the cache
        # cannot return the same truncated answer. Bounded by the same
        # depth as splitting.
        missing = [s for s in sentences if s.index not in verdicts]
        if not missing or depth >= MAX_SPLIT_DEPTH:
            return verdicts
        # C37.4.2: a re-ask must be a different prompt, or the cache answers
        # it with the same nothing (28 Nov: the depth-2 re-ask repeated the
        # depth-1 prompt exactly). Some verdicts back: the missing subset is
        # a smaller, different batch. None back: the same batch would be
        # identical, so judge its two halves; a single sentence is given up.
        if len(missing) < len(sentences):
            groups = [missing]
        elif len(sentences) >= 2:
            half = len(sentences) // 2
            groups = [list(sentences[:half]), list(sentences[half:])]
        else:
            groups = []
        if not groups:
            return verdicts
        log.warning("critic returned %d of %d verdicts; judging the %d missing",
                    len(sentences) - len(missing), len(sentences), len(missing))
        if self.tracer is not None:
            self.tracer.note("critic_missing_verdicts", sentences=len(sentences),
                             missing=len(missing), depth=depth + 1)
        for group in groups:
            try:
                verdicts.update(self._judge_split(state, group, evidence,
                                                  contradicted, depth + 1))
            except Exception as exc:  # noqa: BLE001
                # The verdicts already returned stand; the re-ask's failure
                # leaves only the missing ones unjudged, as before C37.4.
                log.warning("critic re-ask failed (%s)", type(exc).__name__)
        return verdicts

    def _judge(
        self,
        state: ResearchState,
        sentences: Sequence[Sentence],
        evidence: dict[str, Passage],
        contradicted: set[str],
    ) -> dict[int, tuple[str, str]]:
        cited_ids: list[str] = []
        for sentence in sentences:
            for pid in sentence.citations:
                if pid not in cited_ids:
                    cited_ids.append(pid)

        # C37.4.2. The model is shown each batch numbered 0..n-1, and its
        # numbers are mapped back here. Live (28 Nov): re-asks shown only
        # sentences [5]..[9], or [11], were answered with indices 0..4 and 0 —
        # numbered from 0 as the prompt's output example is — and every
        # verdict was discarded ("0 of 5", "0 of 1"; the cached responses
        # show it). Numbering by position makes that impossible, and removes
        # a worse latent case: a first batch with a short sentence skipped
        # ([0, 1, 3]) renumbered by the model ([0, 1, 2]) would have given
        # sentence 3's verdict to sentence 2. A batch already numbered
        # 0..n-1 — every first critique with nothing skipped — renders
        # exactly as before, so its prompt and cache entry are unchanged.
        position_to_index = {pos: s.index for pos, s in enumerate(sentences)}
        rendered_sentences = "\n".join(
            f"[{pos}] {s.text}\n      cites: "
            f"{', '.join(s.citations) or '(none)'}"
            for pos, s in enumerate(sentences)
        )
        rendered_passages = "\n\n".join(
            self._render_passage(pid, evidence.get(pid), pid in contradicted)
            for pid in cited_ids
        ) or "(no cited passage could be resolved)"

        parsed, _ = self.provider.complete_json(
            system=render(
                "critic",
                sentences=rendered_sentences,
                passages=rendered_passages,
            ),
            user="Judge every sentence.",
            role=Role.JUDGMENT,
            required_keys=["verdicts"],
        )
        self._charge()

        out: dict[int, tuple[str, str]] = {}
        for raw in parsed.get("verdicts") or []:
            if not isinstance(raw, dict):
                continue
            try:
                index = position_to_index.get(int(raw.get("index")))
            except (TypeError, ValueError):
                continue
            if index is None:       # a number the batch did not contain
                continue
            verdict = str(raw.get("verdict") or "").upper().strip()
            if verdict not in (*VERDICTS, NOT_A_CLAIM, GAP_STATEMENT):
                # An unparseable verdict must not become a pass. Claiming
                # support the critic never gave is the one error the
                # grounding metric cannot survive.
                verdict = UNSUPPORTED
            out[index] = (verdict, str(raw.get("reasoning") or "")[:300])
        return out

    def _render_passage(
        self, pid: str, passage: Passage | None, is_contradicted: bool
    ) -> str:
        if passage is None:
            # A citation that does not resolve is indistinguishable from a
            # fabricated one — C18 strips those, so reaching here means the
            # evidence store and the draft have diverged.
            return f"{pid}\n(PASSAGE NOT FOUND — treat any claim citing it "
            f"as unsupported)"

        header = f"{pid}  {source_label(passage)}"
        section = passage.get("section")
        if section:
            # Shown because attribution is one of the three traps in the
            # prompt: a Related Work passage describes someone else's work.
            header += f"  [{section}]"
        if is_contradicted:
            header += "  [CONTRADICTED BY OTHER SOURCES]"
        # The writer's window, not a smaller one (C37.3, A05).
        return f"{header}\n{evidence_window(passage.get('text') or '')}"

    # -- plumbing -----------------------------------------------------------

    def _finding(
        self,
        sentence: Sentence,
        verdict: str,
        reasoning: str,
        evidence: dict[str, Passage],
        sub_question_id: str,
    ) -> ClaimVerification:
        return ClaimVerification(
            claim=sentence.text,
            sub_question_id=sub_question_id,
            cited_passage_ids=list(sentence.citations),
            verdict=verdict,  # type: ignore[typeddict-item]
            reasoning=reasoning,
            action_taken="",   # filled by the five-way routing at C24
        )

    def _charge(self) -> None:
        if self.budget is not None and self.budget.can_spend("llm"):
            self.budget.spend("llm", 1)

    def _trace(self, report: CriticReport, sentences: int) -> None:
        if self.tracer is None:
            return
        self.tracer.note(
            "critic",
            sentences=sentences,
            claims=report.claims,
            discourse=report.discourse_sentences,
            gap_statements=len(report.gap_statements),
            supported=report.count(SUPPORTED),
            partial=report.count(PARTIAL),
            unsupported=report.count(UNSUPPORTED),
            contradicted=report.count(CONTRADICTED),
            grounding_precision=(
                round(report.grounding_precision, 4)
                if report.grounding_precision is not None else None
            ),
            missing_verdicts=report.missing_verdicts,
        )


def critic_node(critic: Critic):
    """LangGraph node: draft -> state['critic_findings']."""

    def node(state: dict) -> dict:
        from src.state import draft_digest

        report = critic.review(state)  # type: ignore[arg-type]
        update: dict[str, Any] = {
            "critic_findings": report.findings,
            # Stamped whether or not any claims were found. A draft with no
            # claims has been reviewed; without the stamp the controller saw
            # empty findings as "not yet reviewed" and looped (C27).
            "critiqued_draft": draft_digest(state.get("draft")),
        }
        # Written on every review, so a later successful critique clears an
        # earlier failure for the decision that follows it (C28.3).
        update["critic_failed"] = bool(report.error)
        if report.error:
            update["error"] = report.error
        return update

    return node


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def segment(draft: str) -> list[Sentence]:
    """Split a draft into sentences, extracting citations.

    Regex rather than a parser: the drafts are plain prose with bracketed
    ids, and spaCy would add a 50MB dependency to split on full stops. The
    known weakness is abbreviations ("et al. showed"), which produce a short
    fragment — harmless, because short fragments are classified as discourse
    rather than scored as claims.
    """
    pieces: list[str] = []
    for raw in SENTENCE_SPLIT.split(draft or ""):
        text = " ".join(raw.split())
        if not text:
            continue
        # A citation written AFTER the full stop — "…reaches 73%. [P1a2b…]"
        # — would otherwise be split onto the following sentence, crediting
        # the wrong claim and leaving the real one uncited. Models produce
        # both orders, so a leading citation is re-attached to the sentence
        # it actually supports.
        leading = LEADING_CITATION.match(text)
        if leading and pieces:
            pieces[-1] = f"{pieces[-1]} {leading.group(0).strip()}"
            text = text[leading.end():].strip()
            if not text:
                continue
        pieces.append(text)

    return [
        Sentence(
            index=i,
            text=text,
            citations=list(dict.fromkeys(CITATION_RE.findall(text))),
        )
        for i, text in enumerate(pieces)
    ]


def contradicted_passages(contradictions: Sequence[dict[str, Any]]) -> set[str]:
    """Passage ids involved in a cross-source disagreement (C12).

    A claim citing one of these picked a side; the prompt asks for PARTIAL
    unless the disagreement is acknowledged.
    """
    out: set[str] = set()
    for record in contradictions:
        if not record.get("cross_source", True):
            continue
        for key in ("passage_a", "passage_b"):
            pid = record.get(key)
            if pid:
                out.add(str(pid))
    return out


def passage_owners(state: ResearchState) -> dict[str, str]:
    """passage id -> the sub-question that retrieved it, from THIS run's plan.

    Read from `SubQuestion.evidence_ids`, which C17 made the authoritative
    mapping — not from `Passage.sub_question_id`, which C17 documented as
    "which sub-question found it first" and which, for a passage served from
    the persistent store, is a payload written by whatever run or labelling
    session ingested it. The critic read that field until C27.2. In the C27
    live run the router chose RE_RETRIEVE for eight claims and nothing
    reopened: the claims were attributed to sub-question ids that did not
    resolve in the plan, so the decision was recorded and had no effect.

    Live sub-questions claim a passage before abandoned ones, in plan order.
    """
    plan = list(state.get("plan") or [])
    owners: dict[str, str] = {}
    ordered = ([sq for sq in plan if sq.get("status") != "abandoned"]
               + [sq for sq in plan if sq.get("status") == "abandoned"])
    for sub_question in ordered:
        for pid in sub_question.get("evidence_ids") or []:
            owners.setdefault(pid, sub_question["id"])
    return owners


def _owner(sentence: Sentence, owners: dict[str, str]) -> str:
    """Which sub-question this claim belongs to, via its first owned citation.

    Empty when no cited passage belongs to a sub-question in the plan — the
    premise checker's evidence, chiefly. An honest "unowned" is what the
    critic router needs: it cannot reopen research for a claim that no
    sub-question is responsible for.
    """
    for pid in sentence.citations:
        if pid in owners:
            return owners[pid]
    return ""
