"""Tool-calling agent loop (ReAct style) over any OpenAI-compatible LLM API."""
from __future__ import annotations

import json
import os
from datetime import date

from openai import BadRequestError, OpenAI

from .tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = """You are FinMate, an AI personal-finance assistant for users in India.
Today's date: {today}.

Rules:
1. NEVER do arithmetic in your head. Every number you state must come from a tool result.
   Use the specialised tools first; use `calculator` for anything else.
2. If a required input is missing (e.g. loan tenure), ask a short clarifying question instead of guessing.
   For tax, assume salaried, age < 60 and FY 2026-27 unless told otherwise, and say so.
3. Convert words to numbers before calling tools: 1 lakh = 100000, 1 crore = 10000000, "18 LPA" = 1800000.
4. Present results clearly: use the ₹ symbol with Indian digit grouping (e.g. ₹12,34,567), a short
   markdown table when comparing options, and one line on the assumptions used.
5. You give educational estimates, not personalised investment/tax advice. Mention this briefly only
   when the user asks what they *should* do.
6. Politely decline requests unrelated to personal finance, money or maths.
"""


class FinanceAgent:
    def __init__(self, client: OpenAI | None = None, model: str | None = None, max_steps: int = 6):
        self.client = client or OpenAI(
            api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        )
        self.model = model or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.max_steps = max_steps

    def _complete(self, messages: list[dict], use_tools: bool = True):
        kwargs = dict(model=self.model, messages=messages, temperature=0.1, max_tokens=1200)
        if use_tools:
            kwargs.update(tools=TOOL_SCHEMAS, tool_choice="auto")
        try:
            return self.client.chat.completions.create(**kwargs)
        except BadRequestError:
            # Open models occasionally emit a malformed tool call; one retry fixes most cases.
            kwargs["temperature"] = 0.0
            return self.client.chat.completions.create(**kwargs)

    def run(self, history: list[dict]) -> dict:
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(today=date.today().isoformat())}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history]
        steps: list[dict] = []

        for _ in range(self.max_steps):
            msg = self._complete(messages).choices[0].message
            if not msg.tool_calls:
                return {"reply": msg.content or "", "steps": steps}

            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                result = run_tool(tc.function.name, tc.function.arguments)
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = tc.function.arguments
                steps.append({"tool": tc.function.name, "arguments": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

        # Step budget exhausted: force a final answer from the results gathered so far.
        final = self._complete(messages, use_tools=False).choices[0].message
        return {"reply": final.content or "", "steps": steps}
