"""Fault injection: make a chosen agent fail in a chosen way, on purpose.

A fault is written `target:mode`, for example `2:crash` or `judge:crash`.
Targets: a worker's subtask number (1-based), `planner`, or `judge`.

Modes
  flaky    fails on the first two attempts, then works      -> retries recover it
  crash    raises on every attempt of the primary model     -> fallback model takes over
  hang     never returns                                    -> timeout, retries, fallback
  dead     crash, and the fallback model fails too          -> subtask is reported missing
  garbage  returns a confident off-topic answer             -> judge rejects, worker redoes it
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

MODES = ("flaky", "crash", "hang", "dead", "garbage")
GARBAGE = ("Bananas are botanically berries, while strawberries are not. "
           "The tallest mountain in the solar system is Olympus Mons.")


class AgentCrash(RuntimeError):
    """An injected (or real) agent failure."""


@dataclass
class Faults:
    spec: dict[str, str] = field(default_factory=dict)      # target -> mode

    @classmethod
    def parse(cls, items: list[str] | None) -> "Faults":
        spec: dict[str, str] = {}
        for item in items or []:
            target, _, mode = item.partition(":")
            if mode not in MODES:
                raise ValueError(f"unknown fault mode in '{item}'; use one of {', '.join(MODES)}")
            spec[target.strip()] = mode
        return cls(spec)

    def mode(self, target: str | int) -> str | None:
        return self.spec.get(str(target))

    async def before_call(self, target: str | int, attempt: int, rework_round: int) -> str | None:
        """Called by an agent before it calls its model. Raises, hangs, or returns a
        replacement output. Returns None when the agent should run normally.

        Faults apply to the first round only, so a redo requested by the judge runs clean.
        """
        mode = self.mode(target)
        if mode is None or rework_round > 0:
            return None
        if mode == "flaky" and attempt <= 2:
            raise AgentCrash(f"injected flaky failure (attempt {attempt})")
        if mode in ("crash", "dead"):
            raise AgentCrash(f"injected crash (attempt {attempt})")
        if mode == "hang":
            await asyncio.sleep(3600)
        if mode == "garbage":
            return GARBAGE
        return None

    def fallback_fails(self, target: str | int) -> bool:
        return self.mode(target) == "dead"
