"""Every failure mode, run with the scripted model: no network, no GPU, deterministic."""
import asyncio

import pytest

from pipeline.faults import Faults
from pipeline.llm import ScriptedLLM
from pipeline.run import run_pipeline

TASK = "Plan the rollout of a rate limiter for a public API."


def run(*faults, timeout=1.0, delay=0.05):
    return asyncio.run(run_pipeline(TASK, ScriptedLLM("primary", delay), ScriptedLLM("backup", delay),
                                    Faults.parse(list(faults)), timeout=timeout))


def row(result, sid=2):
    return next(r for r in result.rows() if r["id"] == sid)


def kinds(result, agent):
    return [e["kind"] for e in result.events if e["agent"] == agent]


def test_clean_run_accepts_everything():
    r = run()
    assert [x["outcome"] for x in r.rows()] == ["accepted"] * 3
    assert "Known gaps" not in r.state["final"]


def test_workers_run_in_parallel():
    r = run(delay=0.3)
    starts = [e["t"] for e in r.events if e["agent"].startswith("worker") and e["kind"] == "start"]
    assert len(starts) == 3 and max(starts) - min(starts) < 0.1
    worker_time = sum(x["seconds"] for x in r.rows())           # ~0.9s if run one after another
    first_ok = max(e["t"] for e in r.events if e["agent"].startswith("worker") and e["kind"] == "ok")
    assert first_ok - min(starts) < worker_time * 0.6


def test_flaky_worker_recovers_by_retry():
    r = run("2:flaky")
    assert row(r)["outcome"] == "recovered by retry"
    assert row(r)["attempts"] == 3 and row(r)["model"] == "primary"
    assert kinds(r, "worker#2").count("error") == 2


def test_crashing_worker_is_replaced_by_fallback_model():
    r = run("2:crash")
    assert row(r)["outcome"] == "recovered by fallback model"
    assert row(r)["model"] == "backup"
    assert row(r, 1)["outcome"] == row(r, 3)["outcome"] == "accepted"   # others unaffected


def test_hanging_worker_times_out_then_falls_back():
    r = run("2:hang", timeout=0.3)
    assert kinds(r, "worker#2").count("timeout") == 3
    assert row(r)["outcome"] == "recovered by fallback model"


def test_garbage_output_is_rejected_and_redone():
    r = run("2:garbage")
    assert "reject" in kinds(r, "judge") and "rework" in kinds(r, "judge")
    assert row(r)["outcome"] == "accepted after redo"
    assert r.state["results"][2]["round"] == 1


def test_dead_worker_is_reported_not_hidden():
    r = run("2:dead")
    assert row(r)["outcome"].startswith("FAILED")
    final = r.state["final"]
    assert "Known gaps" in final and "Design" in final
    assert row(r, 1)["outcome"] == "accepted"


def test_judge_failure_passes_answers_through_flagged():
    r = run("judge:crash")
    assert all(x["outcome"] == "passed through, not reviewed" for x in r.rows())
    assert "Included without review" in r.state["final"]


def test_planner_failure_falls_back_to_single_subtask():
    r = run("planner:crash")
    assert len(r.rows()) == 1 and r.state["final"]


def test_two_agents_failing_at_once():
    r = run("1:dead", "3:crash")
    assert row(r, 1)["outcome"].startswith("FAILED")
    assert row(r, 3)["outcome"] == "recovered by fallback model"
    assert row(r, 2)["outcome"] == "accepted"


def test_unknown_fault_mode_is_an_error():
    with pytest.raises(ValueError):
        Faults.parse(["2:explode"])
