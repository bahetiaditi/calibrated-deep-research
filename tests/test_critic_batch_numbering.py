"""C37.4.2: the critic numbers each batch by position, and never re-asks
with an identical prompt.

Live (28 Nov, the cached responses): a re-ask shown sentences [5]..[9] was
answered with indices 0..4; one shown [11] with index 0 — the model numbers
from 0, as the prompt's output example does. Every verdict was discarded
("0 of 5", "0 of 1"), and the depth-2 re-ask, an identical prompt, was
answered from the cache with the same nothing.

The fake model here numbers by POSITION, ignoring the numbers shown — the
observed behaviour. Before C37.4.2 that loses re-asked verdicts, and can
give one sentence another's verdict when a short sentence was skipped.
"""
import re

from src.config import Config
from src.nodes.critic import MIN_SENTENCE_CHARS, NO_VERDICT, SUPPORTED, UNSUPPORTED, Critic
from tests.test_critic import PID, passage, state_with

LINE = re.compile(r"^\[(\d+)\] (.*)$", re.M)


class PositionalModel:
    """Numbers its verdicts 0..k-1 whatever it was shown. Judges a sentence
    UNSUPPORTED if it contains 'unbacked', else SUPPORTED. Answers at most
    `keep` sentences per call (None = all), as a truncated output does."""

    def __init__(self, keep=None):
        self.keep, self.systems = keep, []

    def complete_json(self, system, user, **kw):
        self.systems.append(system)
        shown = LINE.findall(system)
        if self.keep is not None:
            shown = shown[: self.keep]
        return {"verdicts": [
            {"index": pos, "verdict": UNSUPPORTED if "unbacked" in text else SUPPORTED,
             "reasoning": "r"} for pos, (_, text) in enumerate(shown)]}, None


def review(model, draft):
    return Critic(Config({}), provider=model).review(state_with(draft, [passage(PID[1])]))


def cited(text):
    return f"{text} [{PID[1]}]."


def test_a_re_ask_answered_from_zero_is_mapped_back():
    """A09's shape: 10 sentences, the first call answers 5, the re-ask of
    sentences 5..9 is answered as 0..4."""
    draft = " ".join(cited(f"Claim number {i} about kernel occupancy holds") for i in range(10))
    model = PositionalModel(keep=5)
    report = review(model, draft)
    assert [f["verdict"] for f in report.findings] == [SUPPORTED] * 10
    assert report.missing_verdicts == 0 and len(model.systems) == 2


def test_a_single_sentence_re_ask_is_mapped_back():
    """A10's shape: 12 sentences, 11 answered, the re-ask of [11] answered as [0]."""
    draft = " ".join(cited(f"Claim number {i} about paged attention holds") for i in range(12))
    report = review(PositionalModel(keep=11), draft)
    assert report.findings[11]["verdict"] == SUPPORTED
    assert NO_VERDICT not in report.findings[11]["reasoning"]


def test_a_skipped_short_sentence_cannot_shift_verdicts_onto_its_neighbour():
    """The latent case: sentence 1 is too short to judge, so the batch is
    [0, 2, 3]. A model numbering by position answers 0, 1, 2. Read as
    sentence numbers, 2 would give sentence 3's SUPPORTED to sentence 2."""
    short = "Yes, so."
    assert len(short) < MIN_SENTENCE_CHARS
    draft = " ".join([cited("The first claim about attention memory holds"), short,
                      cited("The second claim is unbacked by anything shown"),
                      cited("The third claim about attention memory holds")])
    model = PositionalModel()
    by_claim = {" ".join(f["claim"].split()[:3]): f["verdict"]
                for f in review(model, draft).findings}
    assert by_claim["The second claim"] == UNSUPPORTED
    assert by_claim["The third claim"] == SUPPORTED
    assert len(model.systems) == 1                  # nothing went missing


def test_a_batch_already_numbered_from_zero_renders_exactly_as_before():
    """Why completed runs need no re-run: every first critique with nothing
    skipped shows each sentence under its own index, as before C37.4.2."""
    draft = " ".join(cited(f"Claim number {i} about attention holds") for i in range(4))
    model = PositionalModel()
    report = review(model, draft)
    shown = [int(i) for i, _ in LINE.findall(model.systems[0])]
    assert shown == [0, 1, 2, 3]
    assert all(f"[{i}] Claim number {i}" in model.systems[0] for i in range(4))
    assert len(report.findings) == 4


def test_no_two_critic_calls_send_the_same_prompt():
    """A model that answers nothing: the batch is halved, never repeated —
    a repeated prompt is answered from the cache with the same nothing."""
    draft = " ".join(cited(f"Claim number {i} about attention holds") for i in range(4))
    model = PositionalModel(keep=0)
    report = review(model, draft)
    assert len(model.systems) == len(set(model.systems)) > 1
    assert report.missing_verdicts == 4
    assert all(f["verdict"] == UNSUPPORTED for f in report.findings)
