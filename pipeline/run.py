"""Run the pipeline once and collect everything needed to report on it."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .faults import Faults
from .graph import Deps, build_graph
from .llm import LLM, OllamaLLM, ScriptedLLM
from .trace import Trace

RUNS = Path(__file__).resolve().parent.parent / "reports" / "runs"


@dataclass
class RunResult:
    task: str
    faults: dict
    state: dict
    events: list[dict]
    seconds: float

    def rows(self) -> list[dict]:
        """One row per subtask: what happened to it."""
        out = []
        for sub in self.state.get("subtasks", []):
            res = self.state["results"].get(sub["id"], {})
            ver = self.state["verdicts"].get(sub["id"], {})
            if res.get("status") == "failed":
                outcome = "FAILED: missing from answer"
            elif not ver.get("passed"):
                outcome = "rejected by judge"
            elif ver.get("feedback", "").startswith("Not reviewed"):
                outcome = "passed through, not reviewed"
            elif res.get("status") == "fallback":
                outcome = "recovered by fallback model"
            elif res.get("round", 0) > 0:
                outcome = "accepted after redo"
            elif res.get("attempts", 1) > 1:
                outcome = "recovered by retry"
            else:
                outcome = "accepted"
            out.append({"id": sub["id"], "subtask": sub["title"], "outcome": outcome,
                        "attempts": res.get("attempts", 0), "model": res.get("model", ""),
                        "judge": ver.get("score", 0), "seconds": res.get("seconds", 0.0)})
        return out

    def save(self, label: str = "") -> Path:
        RUNS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = RUNS / f"{stamp}{'-' + label if label else ''}.json"
        path.write_text(json.dumps({
            "task": self.task, "faults": self.faults, "seconds": self.seconds,
            "subtasks": self.rows(), "final": self.state.get("final", ""),
            "events": self.events, "state": self.state}, indent=1), encoding="utf-8")
        return path


def make_llms(kind: str, model: str, fallback_model: str) -> tuple[LLM, LLM]:
    if kind == "scripted":
        return ScriptedLLM("scripted"), ScriptedLLM("scripted-fallback")
    return OllamaLLM(model), OllamaLLM(fallback_model)


async def run_pipeline(task: str, llm: LLM, fallback: LLM, faults: Faults | None = None,
                       console=None, timeout: float = 60.0, max_rework: int = 1,
                       fallback_timeout: float = 120.0) -> RunResult:
    faults = faults or Faults()
    trace = Trace(console)
    graph = build_graph(Deps(llm=llm, fallback=fallback, trace=trace, faults=faults,
                             timeout=timeout, max_rework=max_rework,
                             fallback_timeout=fallback_timeout))
    t0 = time.perf_counter()
    state = await graph.ainvoke({"task": task, "results": {}, "verdicts": {}})
    return RunResult(task, faults.spec, state, trace.as_dicts(), round(time.perf_counter() - t0, 2))
