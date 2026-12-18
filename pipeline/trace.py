"""Run trace: every agent event with a timestamp, printed live and kept for the report.

Events are recorded here and not in graph state because a failed attempt never writes
state: LangGraph discards the update of an attempt that raised. The trace still sees it.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass

STYLE = {
    "start": "cyan", "ok": "green", "retry": "yellow", "error": "red", "timeout": "red",
    "fallback": "magenta", "failed": "bold red", "reject": "yellow", "accept": "green",
    "rework": "yellow", "info": "white",
}


@dataclass
class Event:
    t: float            # seconds since the run started
    agent: str          # planner, worker#2, judge, synthesizer
    kind: str
    detail: str


class Trace:
    def __init__(self, console=None) -> None:
        self.t0 = time.perf_counter()
        self.events: list[Event] = []
        self.console = console
        self._attempts: dict[tuple, int] = defaultdict(int)

    def log(self, agent: str, kind: str, detail: str = "") -> None:
        ev = Event(round(time.perf_counter() - self.t0, 2), agent, kind, detail)
        self.events.append(ev)
        if self.console:
            self.console.print(
                f"[dim]{ev.t:7.2f}s[/dim]  [bold]{agent:<12}[/bold] "
                f"[{STYLE.get(kind, 'white')}]{kind:<8}[/]  {detail}", highlight=False)

    def next_attempt(self, key: tuple) -> int:
        self._attempts[key] += 1
        return self._attempts[key]

    def attempts(self, key: tuple) -> int:
        return self._attempts[key]

    def as_dicts(self) -> list[dict]:
        return [asdict(e) for e in self.events]
