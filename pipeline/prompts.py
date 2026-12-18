"""Prompts and JSON schemas. Field labels (Task:, Subtask:, Answer:) are stable on purpose:
the scripted test model reads them."""

PLAN = """You are the planner of a team of agents.
Task: {task}

Split the task into 2 to {n} subtasks that different agents can work on at the same time.
Each subtask must be independent of the others and must not repeat another one.
Give each a short title and a one or two sentence instruction."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"subtasks": {"type": "array", "items": {
        "type": "object",
        "properties": {"title": {"type": "string"}, "instruction": {"type": "string"}},
        "required": ["title", "instruction"]}}},
    "required": ["subtasks"],
}

WORKER = """You are one agent on a team. Do only your own subtask.
Task: {task}
Subtask: {title}
Instruction: {instruction}

Answer in under 200 words. Be specific; no preamble."""

REWORK = """

Your previous answer was rejected.
Previous answer: {previous}
Judge feedback: {feedback}
Write a corrected answer."""

JUDGE = """You are a strict reviewer. Decide whether the answer does what the subtask asks.
Task: {task}
Subtask: {title}
Instruction: {instruction}
Answer: {answer}

Score 1-5: 5 = fully answers the subtask, 3 = usable, 1 = off topic or wrong.
Set passed to true only if the answer is on topic and usable. Give one sentence of feedback
that tells the writer what to fix."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}, "passed": {"type": "boolean"},
                   "feedback": {"type": "string"}},
    "required": ["score", "passed", "feedback"],
}

SYNTHESIZE = """Combine the sections below into one answer to the task. Keep every concrete point,
remove repetition, and do not add facts that are not in the sections.
Task: {task}
Sections that could not be produced: {missing}

{sections}"""


def worker_prompt(inp: dict) -> str:
    sub = inp["subtask"]
    text = WORKER.format(task=inp["task"], title=sub["title"], instruction=sub["instruction"])
    if inp.get("feedback"):
        text += REWORK.format(previous=inp.get("previous", "")[:1500], feedback=inp["feedback"])
    return text
