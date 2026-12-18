<div align="center">

<img src="docs/banner.png" alt="Plan. Work in parallel. Judge. Survive failure. A multi-agent pipeline where any agent can be broken on purpose." width="100%">

<br><br>

[![CI](https://github.com/ChetanYarlagadda/langgraph-plan-parallel-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/ChetanYarlagadda/langgraph-plan-parallel-judge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-1b1b1f?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1b1b1f?style=flat-square)
![Ollama](https://img.shields.io/badge/LLM-Ollama%2C_local-1b1b1f?style=flat-square)
![No API keys](https://img.shields.io/badge/API_keys-none-1b1b1f?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-1b1b1f?style=flat-square)](LICENSE)

**[What each failure does](#what-each-failure-does)** · **[How it works](#how-it-works)** · **[Run it](#run-it)** · **[Limits](#limits)**

</div>

## What this is

Four AI agents work on one task. A **planner** splits it into subtasks, **workers** do the subtasks at the same
time, a **judge** accepts or rejects each answer, and a **synthesizer** writes the final result.

Most multi-agent demos only show the run where everything works. This one is built to answer the other question:
**what happens when an agent crashes, hangs, or returns nonsense?** Any agent can be broken on purpose from the
command line, and every recovery step is printed as it happens.

<div align="center">
<img src="docs/demo.gif" alt="Terminal replay: worker 2 crashes three times, the fallback model takes over, the judge accepts all four answers, and the final answer is delivered." width="92%">
<br>
<sub>Worker 2 is made to crash on every attempt. It is retried three times, then a second model takes over and the
run still delivers. Replayed from <a href="reports/demo_ollama_crash_hang.txt">a real run's log</a>, with the waits shortened.</sub>
</div>

## What each failure does

Seven scenarios, each run on real local models. The fault is injected into worker 2, or into the judge.

| Scenario | What breaks | What the pipeline did | Outcome |
|---|---|---|---|
| `clean` | nothing | all answers accepted | ✅ complete, 37 s |
| `flaky` | worker fails twice, then works | retried, third attempt succeeded | ✅ complete, 33 s |
| `crash` | worker raises on every attempt | 3 attempts, then the fallback model answered | ✅ complete, 147 s |
| `hang` | worker never returns | 3 attempts cancelled at the 30 s timeout, then the fallback model answered | ✅ complete, 188 s |
| `garbage` | worker returns a confident off-topic answer | judge scored it 1/5 and sent it back; the redo was accepted | ✅ complete, 41 s |
| `dead` | worker and its fallback both fail | subtask recorded as failed; the other three finished | ⚠️ delivered, **gap listed**, 30 s |
| `judge-down` | the judge crashes | 3 attempts, then answers passed through | ⚠️ delivered, **marked not reviewed**, 34 s |

Full logs: [reports/demo_ollama.txt](reports/demo_ollama.txt) and
[reports/demo_ollama_crash_hang.txt](reports/demo_ollama_crash_hang.txt).

**What the runs showed**

- **A failed agent never takes the run down, and never disappears silently.** When a subtask cannot be recovered,
  the final answer ends with a "Known gaps" section naming it. That section is written by code, not by the model,
  so it cannot be forgotten.
- **The fallback needs its own time budget.** In the first real run the fallback model also timed out: it is a
  different model that has to be loaded, and it queued behind the other workers. With the worker's 30 s limit it
  failed; with a separate 120 s limit it recovered both `crash` and `hang`.
- **Retries cost little, timeouts cost a lot.** `flaky` finished as fast as `clean`. `hang` paid 3 × 30 s before the
  fallback even started.

## How it works

```mermaid
flowchart LR
    T([Task]) --> P[Planner]
    P -- one Send per subtask --> W1[Worker 1]
    P --> W2[Worker 2]
    P --> W3[Worker 3]
    P --> W4[Worker 4]
    W1 --> J[Judge]
    W2 --> J
    W3 --> J
    W4 --> J
    J -- accepted --> S[Synthesizer]
    J -. rejected, with feedback .-> P2[redo once]
    P2 -.-> J
    S --> A([Final answer<br>+ known gaps])
```

Each agent has a planned way to fail. Everything uses LangGraph's own node options.

```mermaid
flowchart LR
    N[Agent attempt] -- raises or times out --> R{Attempts left?}
    R -- yes --> N
    R -- no --> H[Error handler]
    H -- worker --> F[Fallback model]
    F -- also fails --> G[Record as failed,<br>list in Known gaps]
    H -- planner --> O[Run the task<br>as one subtask]
    H -- judge --> U[Pass answers through,<br>marked not reviewed]
```

| LangGraph feature | Used for |
|---|---|
| `Send` | one worker per subtask, all in the same step |
| `retry_policy` | 3 attempts with backoff when an attempt raises or times out |
| `timeout` | cancelling a worker attempt that hangs |
| `error_handler` | choosing the degraded path once the attempts are used up |
| conditional edge | sending rejected answers back once, with the judge's feedback |

<details>
<summary><b>Two LangGraph details worth knowing</b></summary>

<br>

- **An error handler runs as its own node with no outgoing edges.** Each handler therefore returns
  `Command(goto=...)` to say where the run continues. Without it the run simply stops after the handler.
- **Failed attempts leave no trace in graph state** (their update is discarded), so events are recorded in a
  separate trace object. That is what prints the live timeline.

</details>

## Run it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/). Commands are for Windows PowerShell; on macOS or Linux use
`.venv/bin/python`.

```powershell
uv venv; uv pip install -r requirements.txt
```

**No model needed.** A scripted stand-in model is included, so all seven scenarios run in under 30 seconds:

```powershell
.venv\Scripts\python -m pipeline demo --llm scripted --timeout 2
```

**With real models.** Install [Ollama](https://ollama.com), pull `llama3.2:3b` and `qwen3:4b`, and drop both flags.
Or run one task with a fault of your choice:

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

## Project layout

```
pipeline/
  graph.py       the LangGraph graph: nodes, retries, timeouts, error handlers
  faults.py      fault injection (flaky, crash, hang, dead, garbage)
  llm.py         Ollama client and the scripted stand-in model
  prompts.py     planner, worker, judge and synthesizer prompts
  trace.py       live event timeline
  run.py         runs the graph and summarises outcomes
reports/         logs of the real-model demo runs
tests/           one test per failure mode
```

## Limits

- **Parallel in the graph, serial in the model.** The workers start together, but Ollama on this machine serves one
  request at a time, so model calls queue. Set `OLLAMA_NUM_PARALLEL` or use a hosted model to get real speed-up.
  The scripted model does show the overlap (three 0.4 s workers finish in 0.4 s).
- **Recovery by fallback is slow.** The fallback is a larger reasoning model that has to be loaded: 100 s in the
  run shown above.
- **The judge is a 3B model.** It caught the off-topic answer every time, but it is not a careful grader of
  borderline answers. Its score decides pass or fail at a fixed threshold (3 of 5).
- **Faults are injected, not observed in the wild.** They cover the common shapes (exception, hang, bad output). A
  worker that returns a plausible but wrong answer is only caught if the judge notices.
- A sync node cannot be cancelled by LangGraph's `timeout`, so every node here is async.

---

<div align="center">
<sub>Built by <a href="https://chetansaiyarlagadda.com">Chetan Sai Yarlagadda</a> · Part of a set of three:
<a href="https://github.com/ChetanYarlagadda/rag-rerank-evals">RAG with retrieval evals</a> ·
<a href="https://github.com/ChetanYarlagadda/langgraph-plan-parallel-judge">multi-agent pipeline</a> ·
<a href="https://github.com/ChetanYarlagadda/goal-browser-agent">browser agent</a></sub>
</div>
