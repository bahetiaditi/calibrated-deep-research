"""C37.1.1: invisible characters inside citations.

Live (B09, calibration a0): the partial draft cited every sentence as
`[​P02]` — a zero-width space the reader never sees. All ten citations
stayed plain text, the critic saw seven uncited claims, every one came back
UNSUPPORTED, and the run ended PARTIAL with nothing verified.
"""
import pytest

from src.config import Config
from src.nodes.critic import segment
from src.nodes.synthesizer import Synthesizer, normalize_citations, strip_invisible, synthesizer_node
from tests.test_synthesizer import FakeProvider, state_with

ZW = "​"
# Two sentences of the B09 partial draft, verbatim (U+2011 hyphens included).
B09 = (f"Standard attention’s cost grows quadratically in sequence length, making it "
       f"the main bottleneck for long‑range Transformers [{ZW}P02][{ZW}P03]. "
       f"FlashAttention showed that tiling inputs from HBM to SRAM yields a 2–4× "
       f"wall‑clock speedup [{ZW}P09][{ZW}P14].")


def ids(n):
    return [f"Pa{i:02d}{'f' * 9}" for i in range(n)]


def test_the_b09_draft_reaches_the_critic_cited():
    """The effect: before C37.1.1 both sentences had no citation."""
    state = state_with(ids=ids(20))
    draft = Synthesizer(Config({}), provider=FakeProvider(B09)).synthesize(state)
    assert draft.unparsed_citations == 0 and draft.invisible_removed == 4
    assert [s.citations for s in segment(draft.text)] == [[ids(20)[1], ids(20)[2]],
                                                          [ids(20)[8], ids(20)[13]]]


@pytest.mark.parametrize("ch", ["​", "‌", "‍", "⁠", "﻿", "­"])
def test_every_format_character_is_removed_not_only_the_one_seen(ch):
    assert normalize_citations(f"A claim [{ch}P02{ch}].")[0] == "A claim [P02]."


def test_visible_unicode_is_kept():
    """Non-breaking hyphens, en dashes, curly quotes and × are prose, not
    format characters: the draft must read the same after normalisation."""
    text = "long‑range, 2–4×, “quoted”, café"
    assert strip_invisible(text) == text


def test_the_synthesis_log_records_the_removal():
    node = synthesizer_node(Synthesizer(Config({}), provider=FakeProvider(B09)))
    (entry,) = node(state_with(ids=ids(20)))["synthesis_log"]
    assert entry["invisible_removed"] == 4 and entry["unparsed_citations"] == 0
