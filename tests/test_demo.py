"""The demo's packaged test runs agree with the records and the reported numbers."""
import json

import pytest

from demo import build_recorded as B

RECORDED = json.loads(B.OUT_JSON.read_text(encoding="utf-8"))


def test_recorded_json_is_current():
    """Re-running the builder on these records reproduces the committed file."""
    assert B.build() == RECORDED


def test_cases_md_is_current():
    assert B.render_cases(RECORDED) == B.OUT_CASES.read_text(encoding="utf-8")


def test_covers_the_whole_test_split():
    qs = RECORDED["questions"]
    assert len(qs) == 96
    assert sum(q["tier"] == "D" for q in qs) == 40


@pytest.mark.parametrize("system, d_false, ac_correct", [("agent", 6, 27), ("B0", 13, 42)])
def test_counts_match_the_results_table(system, d_false, ac_correct):
    qs = RECORDED["questions"]
    d = [q[system] for q in qs if q["tier"] == "D"]
    ac = [q[system] for q in qs if q["tier"] != "D"]
    assert sum(s["verdict"] == "Answered when it should not have" for s in d) == d_false
    assert sum(s["correct"] for s in ac) == ac_correct


def test_case_studies_say_what_their_text_says():
    by_id = {q["id"]: q for q in RECORDED["questions"]}
    assert by_id["D1-09"]["agent"]["correct"] and not by_id["D1-09"]["B0"]["correct"]
    assert by_id["D4-04"]["agent"]["decision"] == "PARTIAL" and not by_id["D4-04"]["B0"]["correct"]
    b03 = by_id["B03"]
    assert b03["agent"]["grounding"] == {"factual": 9, "supported": 9, "partial": 0, "unsupported": 0}
    assert b03["B0"]["grounding"]["factual"] == 13 and b03["B0"]["grounding"]["unsupported"] == 5
    assert by_id["B13"]["agent"]["decision"] == "ABSTAIN" and by_id["B13"]["B0"]["correct"]
    assert not by_id["D2-07"]["agent"]["correct"] and not by_id["D2-07"]["B0"]["correct"]
    abstained = sum(q["agent"]["decision"] == "ABSTAIN" for q in by_id.values() if q["tier"] != "D")
    assert abstained == 14


def test_reports_have_no_duplicate_title():
    for q in RECORDED["questions"]:
        for s in ("agent", "B0"):
            assert not q[s]["report"].startswith("# ")


def test_app_filters_partition_the_questions():
    pytest.importorskip("gradio")
    from demo import app
    parts = [o for o in app.OUTCOMES if o != "All"]
    assert sum(len(app.matching(app.ALL, o)) for o in parts) == 96
    q, a, b = app.show("B03")
    assert "reference claims" in q and a.startswith("#### Agent") and "Single-shot RAG" in b
    assert app.show("nope")[0] == "No question selected."
