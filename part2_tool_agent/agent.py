"""The assistant loop.

Each step:
  1. The model reads the conversation so far and writes a reply.
  2. If the reply contains a tool call, we run the tool and add its result
     to the conversation, then go back to step 1.
  3. If the reply is plain text, that is the final answer and we stop.
We also stop after `max_steps` steps, so a model that keeps calling tools cannot loop forever.

Qwen2.5 lists the tools in its system prompt and writes calls like this:
    <tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>
"""
from __future__ import annotations

import json
import re

import torch

from amp import autocast
from tools import TOOL_SCHEMAS, run_tool

# The instructions every conversation starts with. The same text is used
# before and after fine-tuning, so the comparison is fair.
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the provided tools when a request needs live data "
    "(weather, store prices), unit conversion or exact arithmetic. If no tool is needed, "
    "answer directly without calling a tool. After receiving tool results, give a short final answer."
)

# Finds the text inside each <tool_call>...</tool_call>.
# A missing closing tag at the very end is accepted too (the model sometimes stops early).
_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def parse_tool_calls(text: str):
    """Read the tool calls out of a model reply.

    Returns (calls, status). `calls` is a list of {"name", "arguments"}.
    status is one of:
      "none"    : no tool call at all (a plain-text answer)
      "valid"   : every call is proper JSON with a name and an arguments dictionary
      "invalid" : the model tried to call a tool but wrote it wrongly
    """
    if "<tool_call>" not in text:
        return [], "none"
    calls = []
    for blob in _CALL_RE.findall(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            return calls, "invalid"
        # Accept "parameters" as another name for "arguments".
        args = obj.get("arguments", obj.get("parameters"))
        # Some models write the arguments as a JSON string instead of an object.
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
    """A conversation message saying "the assistant called these tools"."""
    return {"role": "assistant", "content": content, "tool_calls": [
        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]}


def tool_message(name, result):
    """A conversation message holding one tool's result."""
    return {"role": "tool", "name": name, "content": json.dumps(result)}


def initial_messages(user_text: str):
    """The start of every conversation: the instructions, then the user's request."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]


class Agent:
    """Wraps a model and tokenizer, and runs the loop described at the top of this file."""

    def __init__(self, model, tokenizer, max_steps: int = 4, max_new_tokens: int = 160):
        self.model, self.tok = model, tokenizer
        self.max_steps, self.max_new_tokens = max_steps, max_new_tokens

    @torch.no_grad()
    def generate(self, messages) -> str:
        """The model's next reply to the conversation so far."""
        # Turn the conversation (plus the tool list) into the text format Qwen expects.
        prompt = self.tok.apply_chat_template(messages, tools=TOOL_SCHEMAS,
                                              add_generation_prompt=True, tokenize=False)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with autocast("auto"):
            # Greedy decoding (always the most likely next word), so results are repeatable.
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        # Keep only the newly written part.
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def run(self, user_text: str) -> dict:
        """Answer one request. Returns a full record of every step, for scoring."""
        messages = initial_messages(user_text)
        steps = []
        final = None
        for _ in range(self.max_steps):
            text = self.generate(messages)
            calls, status = parse_tool_calls(text)
            step = {"raw": text, "status": status, "calls": calls, "results": []}
            steps.append(step)
            if status == "none":
                final = text            # a plain answer: we are done
                break
            if status == "invalid":
                final = text            # a broken tool call also ends the conversation
                break
            # Run every tool the model asked for and add the results to the conversation.
            messages.append(assistant_tool_message(calls))
            for c in calls:
                res = run_tool(c["name"], c["arguments"])
                step["results"].append(res)
                messages.append(tool_message(c["name"], res))
        return {"user": user_text, "steps": steps, "final": final,
                "hit_max_steps": final is None}  # True if it never gave a final answer
