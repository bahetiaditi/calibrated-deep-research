"""C38.1: 72 reviewed questions join the test split; calibration does not move.

What must hold: new ids continue each tier's numbering; every added question
is in the test split and marked with its batch; the original 48 are split
exactly as the seeded draw split them; the previous freeze stays on record;
the merge refuses to run twice or after any test-split record exists; and
moving an added question into calibration is caught by the validator.
"""
import copy
import json

import pytest

from scripts import add_test_questions as add
from scripts.check_questions import load, validate
from scripts.make_split import assign

ORIGINAL_HASH = "708266628ff97636c41d50093666d898bf77076b5d4c0e8049fe825d7d707e21"


@pytest.fixture(scope="module")
def loaded():
    return load()


def test_ids_continue_each_tiers_numbering():
    assert add.next_ids(["A01", "A10", "B03"], "A", 2, 2) == ["A11", "A12"]
    assert add.next_ids(["D1-01", "D1-05", "D2-05"], "D1-", 2, 2) == ["D1-06", "D1-07"]
    assert add.next_ids([], "C", 1, 2) == ["C01"]


def test_the_merged_file_has_the_registered_shape(loaded):
    data, _, _ = loaded
    added = [q for q in data["questions"] if q.get("batch") == "C38.1"]
    assert len(added) == 72
    assert all(q["split"] == "test" and q.get("draft_id") for q in added)
    cal = [q for q in data["questions"] if q["split"] == "calibration"]
    assert len(cal) == 24 and not any(q.get("batch") for q in cal)


def test_the_original_split_is_unchanged_by_the_additions(loaded):
    data, _, _ = loaded
    original = [q for q in data["questions"] if not q.get("batch")]
    seeded = assign(original, seed=data["split_frozen"]["seed"])
    assert seeded == {q["id"]: q["split"] for q in original}
    # and the full draw, with the batch present, leaves them where they were
    full = assign(data["questions"], seed=data["split_frozen"]["seed"])
    assert all(full[q["id"]] == seeded[q["id"]] for q in original)


def test_the_previous_freeze_is_kept(loaded):
    data, _, _ = loaded
    history = data["split_frozen"]["history"]
    assert history[-1]["hash"] == ORIGINAL_HASH
    assert data["split_frozen"]["hash"] != ORIGINAL_HASH


def test_an_added_question_moved_to_calibration_is_caught(loaded):
    data, corpus, _ = loaded
    broken = copy.deepcopy(data)
    next(q for q in broken["questions"] if q.get("batch"))["split"] = "calibration"
    errors = validate(broken, corpus)[0]
    assert any("added in C38.1 for the test split" in e for e in errors)


def test_merging_twice_is_refused(loaded):
    data, _, _ = loaded
    draft = json.loads(add.DRAFT.read_text())
    with pytest.raises(SystemExit, match="already merged"):
        add.merge(data, draft)


def test_merge_assigns_test_and_leaves_existing_questions_alone(loaded):
    data, _, _ = loaded
    base = copy.deepcopy(data)
    base["questions"] = [q for q in base["questions"] if not q.get("batch")]
    draft = json.loads(add.DRAFT.read_text())
    merged, id_map = add.merge(base, draft)
    assert merged["questions"][:len(base["questions"])] == base["questions"]
    new = merged["questions"][len(base["questions"]):]
    assert {q["split"] for q in new} == {"test"} and len(set(id_map.values())) == 72
    assert all("tmp" not in q for q in new)


def test_the_merge_refuses_once_the_test_split_has_been_run(tmp_path, monkeypatch, capsys):
    record = tmp_path / "agent" / "test" / "A01.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    (tmp_path / "agent" / "test" / "manifest.json").write_text("{}")
    monkeypatch.setattr(add, "RESULTS", tmp_path)
    monkeypatch.setattr(add, "ROOT", tmp_path)
    assert add.main([]) == 1
    assert "REFUSED" in capsys.readouterr().out


def test_a_manifest_alone_does_not_count_as_a_run(tmp_path, monkeypatch):
    (tmp_path / "agent" / "test").mkdir(parents=True)
    (tmp_path / "agent" / "test" / "manifest.json").write_text("{}")
    monkeypatch.setattr(add, "RESULTS", tmp_path)
    assert add.test_records() == []
