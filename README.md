# Plan, Work in Parallel, Judge: a LangGraph pipeline that survives agent failures

**What happens to a multi-agent pipeline when one agent crashes, hangs, or returns nonsense?** This project is a
LangGraph pipeline built to answer that. A planner splits a task into subtasks, workers do them in parallel, a judge
accepts or rejects each answer, and a synthesizer writes the result. Any agent can be made to fail on purpose from
the command line, and every recovery step is printed as it happens.

```
planner ──Send──▶ worker × N (parallel) ──▶ judge ──▶ synthesizer
                     ▲                        │
                     └── rejected answers, with the judge's feedback
```

It runs on a laptop with Ollama (`llama3.2:3b`, fallback `qwen3:4b`). A scripted model is included, so the tests and
the failure demo also run with no model at all.

## What each failure does

Seven scenarios, each run on the real local models. The fault is always injected into worker 2 (or the judge).

| Scenario | Injected fault | What the pipeline did | Final answer |
|---|---|---|---|
| `clean` | none | all answers accepted | complete, 37 s |
| `flaky` | worker fails twice, then works | retried, third attempt succeeded | complete, 33 s |
| `crash` | worker raises on every attempt | 3 attempts, then the fallback model answered | complete, 147 s |
| `hang` | worker never returns | 3 attempts cancelled at the 30 s timeout, then the fallback model answered | complete, 188 s |
| `garbage` | worker returns a confident off-topic answer | judge scored it 1/5 and sent it back; the redo was accepted | complete, 41 s |
| `dead` | worker and its fallback both fail | subtask recorded as failed; the other three finished | delivered, **gap listed**, 30 s |
| `judge-down` | the judge crashes | 3 attempts, then answers passed through | delivered, **marked not reviewed**, 34 s |

Full logs: [reports/demo_ollama.txt](reports/demo_ollama.txt) and
[reports/demo_ollama_crash_hang.txt](reports/demo_ollama_crash_hang.txt).

Three things the runs showed:

1. **A failed agent never takes the run down, and never disappears silently.** In `dead`, the final answer ends
   with a "Known gaps" section naming the missing subtask. That section is written by code, not by the model, so it
   cannot be forgotten.
2. **The fallback needs its own time budget.** In the first real run the fallback model also timed out: it is a
   different model that has to be loaded, and it queued behind the other workers. With the worker's 30 s limit it
   failed; with a separate 120 s limit it recovered both `crash` and `hang`. Recovery is slow (100 s in one run),
   which is the honest cost of a fallback that is a larger reasoning model.
3. **Retries cost little, timeouts cost a lot.** `flaky` finished as fast as `clean`. `hang` paid 3 × 30 s before the
   fallback even started.

## How the failure handling is built

Everything uses LangGraph's own node options (version 1.3):

| Mechanism | Where | What it does |
|---|---|---|
| `Send` | planner → workers, judge → workers | one worker per subtask, all in the same step |
| `retry_policy` | planner, worker, judge | 3 attempts with backoff when an attempt raises or times out |
| `timeout` | worker | cancels an attempt that hangs |
| `error_handler` | planner, worker, judge | runs when the attempts are used up; picks the degraded path |
| conditional edge | after the judge | sends rejected answers back once, with feedback |

What each handler does when its agent is out of attempts:

- **worker** → ask the fallback model. If that fails too, record the subtask as `failed` and continue.
- **planner** → run the whole task as a single subtask.
- **judge** → pass answers through, flagged "not reviewed".
- **synthesizer** → return the accepted sections unmerged.

One LangGraph detail worth knowing: an error handler runs as its own node with no outgoing edges, so each handler
returns `Command(goto=...)` to say where the run continues. Without it the run simply stops after the handler.

Attempts that fail leave no trace in graph state (their update is discarded), so events are recorded in a separate
trace object. That is what prints the live timeline.

## Run it

```powershell
uv venv; uv pip install -r requirements.txt
```

```powershell
.venv\Scripts\python -m pipeline demo --llm scripted --timeout 2
```

That runs all seven scenarios in under 30 seconds with no model. With Ollama running, drop both flags.

One task with a fault of your choice:

```powershell
.venv\Scripts\python -m pipeline run "Plan a zero-downtime Postgres major version upgrade" --fail 2:crash
```

Faults are `target:mode`. Targets: a worker number, `planner`, or `judge`. Modes: `flaky`, `crash`, `hang`, `dead`,
`garbage`. Several `--fail` flags can be combined. Each run saves its full trace to `reports/runs/`.

```powershell
.venv\Scripts\python -m pytest -q
```

11 tests, one per failure mode plus a check that workers really overlap in time. They use the scripted model and
need no network.

## Limits

- **Parallel in the graph, serial in the model.** The workers start together, but Ollama on this machine serves one
  request at a time, so model calls queue. Set `OLLAMA_NUM_PARALLEL` or use a hosted model to get real speed-up.
  The scripted model does show the overlap (three 0.4 s workers finish in 0.4 s).
- **The judge is a 3B model.** It caught the off-topic answer every time, but it is not a careful grader of
  borderline answers. Its score decides pass or fail at a fixed threshold (3 of 5).
- **Faults are injected, not observed in the wild.** They cover the common shapes (exception, hang, bad output). A
  worker that returns a plausible but wrong answer is only caught if the judge notices.
- A sync node cannot be cancelled by LangGraph's `timeout`, so every node here is async.
