"""Command line.

  python -m pipeline run "your task" [--fail 2:crash] [--llm ollama|scripted]
  python -m pipeline demo [--llm ollama|scripted]     run every failure scenario in turn
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .faults import MODES, Faults
from .run import RunResult, make_llms, run_pipeline

DEFAULT_TASK = ("Plan the rollout of a rate limiter for a public REST API that serves "
                "about 2,000 requests per second.")

SCENARIOS = [
    ("clean", [], "No faults. Baseline."),
    ("flaky", ["2:flaky"], "Worker 2 fails twice, then works. Retries should recover it."),
    ("crash", ["2:crash"], "Worker 2 always crashes. The fallback model should take over."),
    ("hang", ["2:hang"], "Worker 2 never returns. Timeout, retries, then the fallback model."),
    ("garbage", ["2:garbage"], "Worker 2 returns a confident off-topic answer. The judge should reject it and get it redone."),
    ("dead", ["2:dead"], "Worker 2 and its fallback both fail. The run should finish and say what is missing."),
    ("judge-down", ["judge:crash"], "The judge itself crashes. Answers should pass through marked as not reviewed."),
]

console = Console()


def show(result: RunResult, verbose: bool = True) -> None:
    table = Table(title=f"Subtasks ({result.seconds}s total)")
    for col in ("#", "subtask", "outcome", "attempts", "model", "judge", "seconds"):
        table.add_column(col)
    for r in result.rows():
        colour = "red" if "FAILED" in r["outcome"] or "rejected" in r["outcome"] else (
            "yellow" if "recovered" in r["outcome"] or "redo" in r["outcome"] else "green")
        table.add_row(str(r["id"]), r["subtask"], f"[{colour}]{r['outcome']}[/]", str(r["attempts"]),
                      r["model"], f"{r['judge']}/5" if r["judge"] else "-", f"{r['seconds']:.1f}")
    console.print(table)
    if verbose:
        console.print(Panel(result.state.get("final", ""), title="Final answer", border_style="dim"),
                      markup=False)


async def cmd_run(args) -> None:
    llm, fallback = make_llms(args.llm, args.model, args.fallback_model)
    faults = Faults.parse(args.fail)
    console.rule(f"task: {args.task[:80]}")
    result = await run_pipeline(args.task, llm, fallback, faults, console, args.timeout, args.max_rework,
                                args.fallback_timeout)
    show(result)
    console.print(f"[dim]trace saved to {result.save()}[/dim]")


async def cmd_demo(args) -> None:
    llm, fallback = make_llms(args.llm, args.model, args.fallback_model)
    summary = Table(title="Failure scenarios")
    for col in ("scenario", "fault", "worker 2 / judge outcome", "answer delivered", "seconds"):
        summary.add_column(col)
    for name, spec, blurb in SCENARIOS:
        if args.only and name not in args.only:
            continue
        console.rule(f"[bold]{name}[/bold]  {blurb}")
        result = await run_pipeline(args.task, llm, fallback, Faults.parse(spec), console,
                                    args.timeout, args.max_rework,
                                args.fallback_timeout)
        show(result, verbose=False)
        result.save(name)
        rows = result.rows()
        focus = rows[1]["outcome"] if len(rows) > 1 else rows[0]["outcome"]
        final = result.state.get("final", "")
        delivered = "yes, gaps listed" if "Known gaps" in final else ("yes" if final else "no")
        summary.add_row(name, ", ".join(spec) or "-", focus, delivered, str(result.seconds))
    console.print()
    console.print(summary)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, timeout: float) -> None:
        p.add_argument("--llm", choices=["ollama", "scripted"], default="ollama",
                       help="scripted needs no model and is deterministic")
        p.add_argument("--model", default="llama3.2:3b")
        p.add_argument("--fallback-model", default="qwen3:4b")
        p.add_argument("--timeout", type=float, default=timeout, help="seconds per worker attempt")
        p.add_argument("--max-rework", type=int, default=1)
        p.add_argument("--fallback-timeout", type=float, default=120,
                       help="seconds allowed for the fallback model, which may need loading")

    p = sub.add_parser("run", help="run one task")
    p.add_argument("task", nargs="?", default=DEFAULT_TASK)
    p.add_argument("--fail", action="append", metavar="TARGET:MODE",
                   help=f"inject a fault, e.g. 2:crash or judge:crash. Modes: {', '.join(MODES)}")
    common(p, 60)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("demo", help="run every failure scenario")
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--only", nargs="*", help="scenario names to run")
    common(p, 30)
    p.set_defaults(fn=cmd_demo)

    args = ap.parse_args()
    asyncio.run(args.fn(args))


if __name__ == "__main__":
    main()
