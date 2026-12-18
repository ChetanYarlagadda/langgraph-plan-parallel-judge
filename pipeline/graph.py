"""The pipeline graph.

    planner ──Send──▶ worker (one per subtask, in parallel) ──▶ judge ──▶ synthesizer
                         ▲                                        │
                         └──────── rejected subtasks, with feedback

Failure handling, all with LangGraph's own node options:
  retry_policy   a worker attempt that raises or times out is run again (3 attempts)
  timeout        an attempt that hangs is cancelled
  error_handler  when the attempts are used up, a fallback model answers instead; if that
                 fails too the subtask is recorded as failed and the run continues
The judge then accepts or rejects each answer; rejected ones go back to a worker once.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

import httpx
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send

from . import prompts
from .faults import AgentCrash, Faults
from .llm import LLM
from .trace import Trace


# --- state -----------------------------------------------------------------------------
class Subtask(TypedDict):
    id: int
    title: str
    instruction: str


class Result(TypedDict):
    id: int
    round: int
    status: str         # ok | fallback | failed
    model: str
    output: str
    error: str
    attempts: int
    seconds: float


class Verdict(TypedDict):
    id: int
    passed: bool
    score: int          # 1-5, 0 when not judged
    feedback: str


def merge(old: dict, new: dict) -> dict:
    """Reducer for results/verdicts: parallel workers each write their own key."""
    return {**old, **new}


class State(TypedDict, total=False):
    task: str
    subtasks: list[Subtask]
    results: Annotated[dict[int, Result], merge]
    verdicts: Annotated[dict[int, Verdict], merge]
    round: int          # number of judge passes so far
    final: str


class WorkerInput(TypedDict):
    task: str
    subtask: Subtask
    round: int
    feedback: str
    previous: str


# --- dependencies ----------------------------------------------------------------------
@dataclass
class Deps:
    llm: LLM
    fallback: LLM
    trace: Trace
    faults: Faults = field(default_factory=Faults)
    timeout: float = 60.0       # seconds per worker attempt
    fallback_timeout: float = 120.0   # the fallback is a different model: it may need loading
    max_attempts: int = 3
    max_rework: int = 1         # how many times the judge may send work back
    max_subtasks: int = 4


def _retryable(exc: Exception) -> bool:
    return isinstance(exc, (AgentCrash, NodeTimeoutError, httpx.HTTPError, json.JSONDecodeError))


def build_graph(deps: Deps):
    trace, faults = deps.trace, deps.faults
    retry = RetryPolicy(max_attempts=deps.max_attempts, initial_interval=0.3,
                        backoff_factor=2.0, jitter=False, retry_on=_retryable)

    # --- planner -----------------------------------------------------------------------
    async def planner(state: State) -> dict:
        attempt = trace.next_attempt(("planner",))
        trace.log("planner", "start", f"attempt {attempt}")
        try:
            await faults.before_call("planner", attempt, 0)
            raw = await deps.llm.complete(
                "planner", prompts.PLAN.format(task=state["task"], n=deps.max_subtasks),
                prompts.PLAN_SCHEMA)
            items = json.loads(raw)["subtasks"][: deps.max_subtasks]
            if not items:
                raise AgentCrash("planner returned no subtasks")
        except Exception as exc:
            trace.log("planner", "error", f"{type(exc).__name__}: {exc}")
            raise
        subtasks = [Subtask(id=i, title=s["title"], instruction=s["instruction"])
                    for i, s in enumerate(items, start=1)]
        trace.log("planner", "ok", f"{len(subtasks)} subtasks: " + "; ".join(s["title"] for s in subtasks))
        return {"subtasks": subtasks, "round": 0}

    async def planner_failed(state: State, error: NodeError) -> Command:
        # An error handler runs as its own node with no outgoing edges, so each handler
        # says where the run goes next with Command(goto=...).
        trace.log("planner", "fallback", "no plan; running the whole task as one subtask")
        sub = Subtask(id=1, title="Whole task", instruction=state["task"])
        return Command(update={"subtasks": [sub], "round": 0},
                       goto=[Send("worker", WorkerInput(task=state["task"], subtask=sub, round=0,
                                                        feedback="", previous=""))])

    def fan_out(state: State) -> list[Send]:
        return [Send("worker", WorkerInput(task=state["task"], subtask=s, round=0,
                                           feedback="", previous=""))
                for s in state["subtasks"]]

    # --- worker ------------------------------------------------------------------------
    async def worker(inp: WorkerInput) -> dict:
        sub, rnd = inp["subtask"], inp["round"]
        name = f"worker#{sub['id']}"
        attempt = trace.next_attempt((sub["id"], rnd))
        trace.log(name, "start", f"attempt {attempt}" + (" (redo with judge feedback)" if rnd else "")
                  + f": {sub['title']}")
        t0 = time.perf_counter()
        try:
            output = await faults.before_call(sub["id"], attempt, rnd)
            if output is None:
                output = await deps.llm.complete("worker", prompts.worker_prompt(inp))
            if not output.strip():
                raise AgentCrash("empty output")
        except asyncio.CancelledError:              # the node timeout cancels the attempt
            trace.log(name, "timeout", f"no answer after {deps.timeout:g}s, attempt {attempt} cancelled")
            raise
        except Exception as exc:
            left = deps.max_attempts - attempt
            trace.log(name, "error", f"{type(exc).__name__}: {exc}"
                      + (f" -> retrying ({left} left)" if left > 0 and _retryable(exc) else ""))
            raise
        secs = round(time.perf_counter() - t0, 2)
        trace.log(name, "ok", f"{len(output)} chars in {secs}s")
        return {"results": {sub["id"]: Result(id=sub["id"], round=rnd, status="ok",
                                              model=deps.llm.name, output=output, error="",
                                              attempts=attempt, seconds=secs)}}

    async def worker_failed(inp: WorkerInput, error: NodeError) -> Command:
        """Runs once the worker's attempts are used up. Tries the fallback model; if that
        fails as well, records the subtask as failed so the rest of the run can finish."""
        sub, rnd = inp["subtask"], inp["round"]
        name = f"worker#{sub['id']}"
        attempts = trace.attempts((sub["id"], rnd))
        cause = f"{type(error.error).__name__}: {error.error}"
        trace.log(name, "fallback", f"{attempts} attempts failed; trying fallback model {deps.fallback.name}")
        t0 = time.perf_counter()
        try:
            if faults.fallback_fails(sub["id"]):
                raise AgentCrash("injected crash in the fallback model")
            output = await asyncio.wait_for(
                deps.fallback.complete("worker", prompts.worker_prompt(inp)), deps.fallback_timeout)
            if not output.strip():
                raise AgentCrash("empty output")
        except Exception as exc:
            trace.log(name, "failed", f"fallback failed too ({type(exc).__name__}: {exc}); "
                                      "continuing without this subtask")
            return Command(goto="judge", update={"results": {sub["id"]: Result(
                id=sub["id"], round=rnd, status="failed", model="", output="",
                error=f"{cause}; fallback: {type(exc).__name__}: {exc}",
                attempts=attempts, seconds=0.0)}})
        secs = round(time.perf_counter() - t0, 2)
        trace.log(name, "ok", f"fallback answered: {len(output)} chars in {secs}s")
        return Command(goto="judge", update={"results": {sub["id"]: Result(
            id=sub["id"], round=rnd, status="fallback", model=deps.fallback.name, output=output,
            error=cause, attempts=attempts, seconds=secs)}})

    # --- judge -------------------------------------------------------------------------
    async def judge(state: State) -> dict:
        rnd = state.get("round", 0)
        attempt = trace.next_attempt(("judge", rnd))
        todo = [r for r in state["results"].values() if r["round"] == rnd]
        trace.log("judge", "start", f"reviewing {len(todo)} answer(s)" + (f", attempt {attempt}" if attempt > 1 else ""))
        try:
            await faults.before_call("judge", attempt, rnd)
        except Exception as exc:
            trace.log("judge", "error", f"{type(exc).__name__}: {exc}")
            raise
        subs = {s["id"]: s for s in state["subtasks"]}

        async def review(res: Result) -> Verdict:
            if res["status"] == "failed":
                return Verdict(id=res["id"], passed=False, score=0, feedback="No answer was produced.")
            raw = await deps.llm.complete("judge", prompts.JUDGE.format(
                task=state["task"], title=subs[res["id"]]["title"],
                instruction=subs[res["id"]]["instruction"], answer=res["output"]),
                prompts.JUDGE_SCHEMA)
            v = json.loads(raw)
            score = int(v.get("score", 0))
            return Verdict(id=res["id"], passed=bool(v.get("passed")) and score >= 3,
                           score=score, feedback=str(v.get("feedback", "")))

        verdicts = await asyncio.gather(*(review(r) for r in todo))
        for v in verdicts:
            if state["results"][v["id"]]["status"] != "failed":
                trace.log("judge", "accept" if v["passed"] else "reject",
                          f"worker#{v['id']} score {v['score']}/5: {v['feedback'][:110]}")
        return {"verdicts": {v["id"]: v for v in verdicts}, "round": rnd + 1}

    async def judge_failed(state: State, error: NodeError) -> Command:
        rnd = state.get("round", 0)
        trace.log("judge", "fallback", "judge unavailable; answers pass through marked as not reviewed")
        return Command(goto="synthesizer", update={
            "verdicts": {r["id"]: Verdict(id=r["id"], passed=r["status"] != "failed", score=0,
                                          feedback="Not reviewed: the judge failed.")
                         for r in state["results"].values() if r["round"] == rnd},
            "round": rnd + 1})

    def after_judge(state: State) -> list[Send] | str:
        """Send rejected answers back to a worker with the judge's feedback, at most
        max_rework times. Subtasks that produced nothing are not sent back: they already
        used every retry and the fallback."""
        rnd = state["round"]
        redo = [v for v in state["verdicts"].values()
                if not v["passed"] and state["results"][v["id"]]["status"] != "failed"
                and state["results"][v["id"]]["round"] == rnd - 1]
        if not redo or rnd > deps.max_rework:
            return "synthesizer"
        subs = {s["id"]: s for s in state["subtasks"]}
        for v in redo:
            trace.log("judge", "rework", f"sending worker#{v['id']} back with feedback")
        return [Send("worker", WorkerInput(task=state["task"], subtask=subs[v["id"]], round=rnd,
                                           feedback=v["feedback"],
                                           previous=state["results"][v["id"]]["output"]))
                for v in redo]

    # --- synthesizer -------------------------------------------------------------------
    async def synthesizer(state: State) -> dict:
        subs = {s["id"]: s for s in state["subtasks"]}
        accepted, unverified, missing = [], [], []
        for sid, res in sorted(state["results"].items()):
            verdict = state["verdicts"].get(sid)
            if res["status"] == "failed":
                missing.append(sid)
            elif verdict and verdict["passed"]:
                accepted.append(sid)
            else:
                unverified.append(sid)
        trace.log("synthesizer", "start",
                  f"{len(accepted)} accepted, {len(unverified)} rejected, {len(missing)} missing")
        usable = accepted + unverified
        if not usable:
            trace.log("synthesizer", "failed", "no usable answers")
            return {"final": "The pipeline could not produce an answer: every subtask failed."}
        sections = "\n\n".join(f"## {subs[i]['title']}\n{state['results'][i]['output']}" for i in usable)
        try:
            body = await deps.llm.complete("synthesizer", prompts.SYNTHESIZE.format(
                task=state["task"], sections=sections,
                missing=", ".join(subs[i]["title"] for i in missing) or "none"))
        except Exception as exc:
            trace.log("synthesizer", "fallback", f"{type(exc).__name__}; returning the sections unmerged")
            body = sections
        notes = []
        if missing:
            notes.append("Not covered (the agent for it failed): "
                         + ", ".join(subs[i]["title"] for i in missing) + ".")
        if unverified:
            notes.append("Included but rejected by the judge: "
                         + ", ".join(subs[i]["title"] for i in unverified) + ".")
        unreviewed = [i for i in accepted if state["verdicts"][i]["feedback"].startswith("Not reviewed")]
        if unreviewed:
            notes.append("Included without review (the judge failed): "
                         + ", ".join(subs[i]["title"] for i in unreviewed) + ".")
        if notes:                       # written by code, so a gap is never silently dropped
            body += "\n\n---\nKnown gaps\n" + "\n".join(f"- {n}" for n in notes)
        trace.log("synthesizer", "ok", "final answer ready" + (" (with known gaps)" if notes else ""))
        return {"final": body}

    g = StateGraph(State)
    g.add_node("planner", planner, retry_policy=retry, error_handler=planner_failed)
    g.add_node("worker", worker, retry_policy=retry, timeout=deps.timeout, error_handler=worker_failed)
    g.add_node("judge", judge, retry_policy=retry, error_handler=judge_failed)
    g.add_node("synthesizer", synthesizer)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "judge")
    g.add_conditional_edges("judge", after_judge, ["worker", "synthesizer"])
    g.add_edge("synthesizer", END)
    return g.compile()
