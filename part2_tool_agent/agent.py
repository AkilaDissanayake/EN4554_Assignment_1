"""Minimal agent loop: generate -> parse tool calls -> execute -> feed back -> repeat.

Qwen2.5 (and Qwen3) chat templates render tools in the system prompt and expect
calls as  <tool_call>{"name": ..., "arguments": {...}}</tool_call>.
"""
from __future__ import annotations

import json
import re

import torch

from tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided tools when a request needs live data "
    "(weather, store prices), unit conversion or exact arithmetic. If no tool is needed, "
    "answer directly without calling a tool. After receiving tool results, give a short final answer."
)

_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def parse_tool_calls(text: str):
    """Returns (calls, status).

    status: "none"    - no <tool_call> tag (plain-text answer)
            "valid"   - every tag holds JSON with a string "name" and dict "arguments"
            "invalid" - a tag is present but malformed
    """
    if "<tool_call>" not in text:
        return [], "none"
    calls = []
    for blob in _CALL_RE.findall(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            return calls, "invalid"
        args = obj.get("arguments", obj.get("parameters"))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return calls, "invalid"
        if not isinstance(obj.get("name"), str) or not isinstance(args, dict):
            return calls, "invalid"
        calls.append({"name": obj["name"], "arguments": args})
    return calls, ("valid" if calls else "invalid")


def assistant_tool_message(calls, content=""):
    return {"role": "assistant", "content": content, "tool_calls": [
        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]}


def tool_message(name, result):
    return {"role": "tool", "name": name, "content": json.dumps(result)}


def initial_messages(user_text: str):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]


class Agent:
    def __init__(self, model, tokenizer, max_steps: int = 4, max_new_tokens: int = 160):
        self.model, self.tok = model, tokenizer
        self.max_steps, self.max_new_tokens = max_steps, max_new_tokens

    @torch.no_grad()
    def generate(self, messages) -> str:
        prompt = self.tok.apply_chat_template(messages, tools=TOOL_SCHEMAS,
                                              add_generation_prompt=True, tokenize=False)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        dev = self.model.device
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def run(self, user_text: str) -> dict:
        """Run the loop and return a full trace for evaluation."""
        messages = initial_messages(user_text)
        steps = []
        final = None
        for _ in range(self.max_steps):
            text = self.generate(messages)
            calls, status = parse_tool_calls(text)
            step = {"raw": text, "status": status, "calls": calls, "results": []}
            steps.append(step)
            if status == "none":
                final = text
                break
            if status == "invalid":
                final = text            # malformed call ends the episode
                break
            messages.append(assistant_tool_message(calls))
            for c in calls:
                res = run_tool(c["name"], c["arguments"])
                step["results"].append(res)
                messages.append(tool_message(c["name"], res))
        return {"user": user_text, "steps": steps, "final": final,
                "hit_max_steps": final is None}
