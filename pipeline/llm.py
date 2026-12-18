"""LLM backends: a real one (Ollama over HTTP) and a scripted one for tests and offline demos."""
from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Protocol

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
NUM_CTX = int(os.getenv("PIPELINE_NUM_CTX", "8192"))


class LLM(Protocol):
    name: str

    async def complete(self, role: str, prompt: str, schema: dict | None = None) -> str:
        """`role` is planner / worker / judge / synthesizer. Returns text, or JSON text when
        a schema is given."""


class OllamaLLM:
    def __init__(self, model: str = "llama3.2:3b") -> None:
        self.name = model
        self.model = model

    async def complete(self, role: str, prompt: str, schema: dict | None = None) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # num_ctx is always set: Ollama's default can ask for more memory than the machine has.
            "options": {"num_ctx": NUM_CTX, "temperature": 0.2},
        }
        if schema:
            body["format"] = schema
        async with httpx.AsyncClient(timeout=600) as client:
            r = await client.post(f"{OLLAMA_URL}/api/chat", json=body)
            r.raise_for_status()
            text = r.json()["message"]["content"]
            # Some reasoning models leave their scratchpad in the content. Drop it.
            return text.rsplit("</think>", 1)[-1].strip()


class ScriptedLLM:
    """Deterministic stand-in. It needs no model, so tests and the failure demo run anywhere.

    The judge here is a keyword check: an answer passes when it shares words with its
    subtask. That is enough to show a wrong answer being rejected and reworked.
    """

    def __init__(self, name: str = "scripted", delay: float = 0.4) -> None:
        self.name = name
        self.delay = delay

    async def complete(self, role: str, prompt: str, schema: dict | None = None) -> str:
        await asyncio.sleep(self.delay)
        if role == "planner":
            task = _field(prompt, "Task")
            return json.dumps({"subtasks": [
                {"title": "Requirements", "instruction": f"List the requirements for: {task}"},
                {"title": "Design", "instruction": f"Propose a design for: {task}"},
                {"title": "Risks", "instruction": f"Identify the risks of: {task}"},
            ]})
        if role == "worker":
            sub, instruction = _field(prompt, "Subtask"), _field(prompt, "Instruction")
            note = " (revised after judge feedback)" if "Judge feedback" in prompt else ""
            return f"[{self.name}] {sub}{note}: worked answer to '{instruction}'"
        if role == "judge":
            sub = set(_words(_field(prompt, "Instruction")))
            ans = set(_words(_field(prompt, "Answer")))
            ok = len(sub & ans) >= 2
            return json.dumps({
                "score": 4 if ok else 1,
                "passed": ok,
                "feedback": "On topic and complete." if ok
                else "The answer does not address the subtask. Redo it and stay on topic.",
            })
        return "Final answer assembled from the accepted sections."


def _field(prompt: str, label: str) -> str:
    m = re.search(rf"^{label}:\s*(.+)$", prompt, re.M)
    return m.group(1).strip() if m else ""


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{4,}", text.lower())]
