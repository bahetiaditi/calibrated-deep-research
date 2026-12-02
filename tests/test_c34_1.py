"""C34.1: live B2 runs get their own directory.

Live (2 Dec): `derive_baselines --split calibration` derived B2 and B3,
then started the three live B2 runs (refuted-premise questions have no
agent draft) in results/eval/B2/calibration — whose manifest says "derived
from the agent" — and the runner refused. The live runs now go under
results/eval/_live/B2/<split>; finished records are copied in beside the
derived ones, marked live.
"""
import json
from types import SimpleNamespace

import pytest

from benchmark.derive_baselines import LIVE_ROOT, derive, import_live_b2, run_live_b2
from src.config import Config
from src.eval.runner import EvalRefused, EvalRunner
from tests.test_baselines import Confident, rec

BASE = Config({"llm": {"cache": {"dir": "data/cache/llm"}},
               "run": {"checkpoint_db": "data/checkpoints.sqlite", "trace_dir": "traces"}})


class FakeRun:
    """B2 run: always answers. `fail` ids end as system failures."""

    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def __call__(self, question, *, config, thread_id, trace_id, resume):
        self.calls.append(thread_id)
        qid = thread_id.split(":")[2]
        failed = qid in self.fail
        return SimpleNamespace(
            state={"terminal_decision": None if failed else "ANSWER", "final_report": "r",
                   "draft": "" if failed else "an answer",
                   "decision": {"rule": "system_failure" if failed else "always_answer",
                                "score": None, "calibrated": False}},
            budget=None, resumed="", node_visits=[], trace_path="", degraded=[],
            error="boom" if failed else None)


def runner_cls(run):
    return lambda config, split, out, held_out=False: EvalRunner(
        config, split, out, held_out=held_out, base_config=BASE, run_fn=run)


LIVE_ID = "D1-02"        # a real calibration question: the runner loads the split


def derived(tmp_path):
    d = tmp_path / "agent" / "calibration"
    d.mkdir(parents=True)
    for r in (rec("A03", "ANSWER", "threshold"),
              rec(LIVE_ID, "ABSTAIN", "premise_refuted", draft="", draft_mode="",
                  tier="D", subtype="D1")):
        (d / f"{r['id']}.json").write_text(json.dumps(r))
    return derive("calibration", tmp_path, provider=Confident(), base_config=Config({}))


def test_live_runs_do_not_touch_the_derived_directory_and_are_imported(tmp_path):
    s = derived(tmp_path)
    assert s["live_b2"] == [LIVE_ID]
    with pytest.raises(EvalRefused, match="different settings"):      # the 2 Dec failure
        EvalRunner("B2", "calibration", tmp_path, base_config=BASE, run_fn=FakeRun()).run(only=[LIVE_ID])
    run = FakeRun()
    _, imported = run_live_b2([LIVE_ID], "calibration", tmp_path, runner_cls=runner_cls(run))
    assert imported == [LIVE_ID]
    b2 = json.loads((tmp_path / "B2" / "calibration" / f"{LIVE_ID}.json").read_text())
    assert b2["live"] is True and b2["terminal_decision"] == "ANSWER"
    manifest = json.loads((tmp_path / "B2" / "calibration" / "manifest.json").read_text())
    assert "derived_from" in manifest                                # untouched
    assert (tmp_path / LIVE_ROOT / "B2" / "calibration" / "manifest.json").exists()


def test_a_second_derive_neither_reruns_nor_re_lists_a_finished_live_question(tmp_path):
    derived(tmp_path)
    run = FakeRun()
    run_live_b2([LIVE_ID], "calibration", tmp_path, runner_cls=runner_cls(run))
    s = derive("calibration", tmp_path, provider=Confident(), base_config=Config({}))
    assert s["live_b2"] == [] and len(run.calls) == 1


def test_a_failed_live_run_is_not_imported_and_is_listed_again(tmp_path):
    derived(tmp_path)
    run_live_b2([LIVE_ID], "calibration", tmp_path, runner_cls=runner_cls(FakeRun(fail={LIVE_ID})))
    assert not (tmp_path / "B2" / "calibration" / f"{LIVE_ID}.json").exists()
    s = derive("calibration", tmp_path, provider=Confident(), base_config=Config({}))
    assert s["live_b2"] == [LIVE_ID]


def test_import_creates_the_b2_directory_when_it_does_not_exist(tmp_path):
    live = tmp_path / LIVE_ROOT / "B2" / "test"
    live.mkdir(parents=True)
    (live / "D1-01.json").write_text(json.dumps({"id": "D1-01", "rule": "always_answer",
                                                 "terminal_decision": "ANSWER"}))
    assert import_live_b2("test", tmp_path) == ["D1-01"]
    assert (tmp_path / "B2" / "test" / "D1-01.json").exists()


def test_an_id_outside_the_split_is_refused_not_silently_skipped(tmp_path):
    derived(tmp_path)
    with pytest.raises(ValueError, match="not in the calibration split"):
        run_live_b2(["D101"], "calibration", tmp_path, runner_cls=runner_cls(FakeRun()))


def test_a_live_record_finished_but_never_copied_is_picked_up_by_the_next_derive(tmp_path):
    """An invocation stopped between the live run and its import (quota,
    Ctrl-C): the next derive must import, not run the question again."""
    derived(tmp_path)
    live = tmp_path / LIVE_ROOT / "B2" / "calibration"
    live.mkdir(parents=True, exist_ok=True)
    (live / f"{LIVE_ID}.json").write_text(json.dumps(
        {"id": LIVE_ID, "rule": "always_answer", "terminal_decision": "ANSWER"}))
    s = derive("calibration", tmp_path, provider=Confident(), base_config=Config({}))
    assert s["live_b2"] == []
    assert (tmp_path / "B2" / "calibration" / f"{LIVE_ID}.json").exists()
