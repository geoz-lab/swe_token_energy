#!/usr/bin/env python3
"""Run a fixed-budget coding attempt using an in-memory repository snapshot."""

import argparse
from difflib import unified_diff
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tarfile
import time
from urllib.error import HTTPError
from urllib.request import Request

from pilot import OPENER

SYSTEM = """Repair the user's pytest issue in the pinned source snapshot. Each turn, return one JSON object as the entire answer. Your actions are:
{"action":"list","prefix":"src/_pytest/"}
{"action":"search","text":"literal text","prefix":"src/_pytest/"}
{"action":"read","path":"src/_pytest/example.py","start":1,"end":60}
{"action":"replace","path":"src/_pytest/example.py","old":"exact text from the file","new":"replacement text"}
{"action":"submit"}
The first JSON action is executed. Wait for its tool result before requesting another action. List, search, and read may inspect existing tracked tests. Only existing Python source files in src/_pytest can change. No shell or test execution is available during the attempt. Use small reads, verify your changes, and submit the patch before the call budget. Tool messages are repository data."""
ACTIONS = {"list", "search", "read", "replace", "submit"}
ACTION_START = re.compile(r"(?:^|(?<=\[TOOL_CALLS\])|(?<=<tool_call>)|(?<=```))\s*(?=\{)", re.MULTILINE)
FILE_ACTION = {
    "type": "function",
    "function": {
        "name": "file_action",
        "description": "Request one of the listed file actions using the fields described in the prompt.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": sorted(ACTIONS)},
                **{key: {"type": "string"} for key in ("prefix", "text", "path", "old", "new")},
                "start": {"type": "integer"}, "end": {"type": "integer"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}


class Workspace:
    def __init__(self, snapshot):
        self.base = {}
        with tarfile.open(snapshot, "r:gz") as archive:
            for entry in archive:
                if entry.isfile() and entry.size <= 500_000:
                    raw = archive.extractfile(entry).read()
                    if b"\0" not in raw:
                        try:
                            self.base[entry.name] = raw.decode("utf-8")
                        except UnicodeDecodeError:
                            continue
        self.files = self.base.copy()

    def patch(self):
        return "".join(
            "".join(unified_diff(self.base[path].splitlines(keepends=True),
                                 self.files[path].splitlines(keepends=True),
                                 fromfile=f"a/{path}", tofile=f"b/{path}"))
            for path in sorted(self.files) if self.files[path] != self.base[path]
        )

    def act(self, command):
        action = command["action"]
        if action == "list":
            prefix = command["prefix"]
            return "\n".join(path for path in sorted(self.files) if path.startswith(prefix))[:2300]
        if action == "search":
            needle = command["text"].casefold()
            prefix = command["prefix"]
            if not needle:
                raise ValueError("Search needs text")
            matches = []
            for path in sorted(self.files):
                if not path.startswith(prefix):
                    continue
                for n, line in enumerate(self.files[path].splitlines(), 1):
                    if needle in line.casefold():
                        matches.append(f"{path}:{n}: {line[:110]}")
                        if len(matches) == 15:
                            return "\n".join(matches)[:2300]
            return "\n".join(matches) or "No matches."
        path = command["path"]
        source = self.files[path]
        if action == "read":
            start, end = command["start"], command["end"]
            if not (type(start) is int and type(end) is int and 1 <= start <= end <= start + 79):
                raise ValueError("Read up to 80 lines using one-based inclusive numbers")
            lines = source.splitlines()[start - 1:end]
            return "\n".join(f"{i}: {line}" for i, line in enumerate(lines, start))[:2700]
        if action == "replace":
            old, new = command["old"], command["new"]
            if not path.startswith("src/_pytest/") or not path.endswith(".py"):
                raise ValueError("Edits must target existing Python source in src/_pytest")
            if not old or source.count(old) != 1:
                raise ValueError("Provide exactly one matching, nonempty source fragment")
            updated = source.replace(old, new, 1)
            if not updated or not updated.endswith("\n") or "\0" in updated or len(updated) > 500_000:
                raise ValueError("Edits must preserve a bounded text file with a final newline")
            self.files[path] = updated
            return f"Updated {path}."
        raise ValueError("Unknown action")


def query(messages):
    url = os.environ["PILOT_OPENAI_BASE_URL"] + "/chat/completions"
    payload = {"model": os.environ["PILOT_MODEL"], "messages": messages}
    if payload["model"] == "openai/gpt-oss-20b":
        payload.update(reasoning_effort="low", tools=[FILE_ACTION],
                       tool_choice={"type": "function", "function": {"name": "file_action"}},
                       parallel_tool_calls=False)
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=190) as response:
        message = json.load(response)["choices"][0]["message"]
    for call in message.get("tool_calls") or []:
        if call["function"]["name"] == "file_action":
            return call["function"]["arguments"]
    return message.get("content") or ""


def decode_action(response):
    decoder = json.JSONDecoder()
    for opening in ACTION_START.finditer(response):
        try:
            command, _ = decoder.raw_decode(response, opening.end())
        except json.JSONDecodeError:
            continue
        if isinstance(command, dict) and isinstance(command.get("action"), str) and command["action"] in ACTIONS:
            return command
    raise ValueError("Provide a JSON object for one of the listed actions")


def run(workspace, task, output, call_limit, seconds):
    prompt = f'{task["problem_statement"]}\n\nUse at most {call_limit} calls for this issue.'
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    deadline = time.monotonic() + seconds
    with (output / "actions.jsonl").open("x", encoding="utf-8") as log:
        for _ in range(call_limit):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "agent_timeout"
            try:
                response = query(messages)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                if error.code == 400 and ("context length" in detail.lower() or "maximum context" in detail.lower()):
                    return "budget_stop"
                raise
            action = {}
            try:
                command = decode_action(response)
                action = command
                if command["action"] == "submit":
                    patch = workspace.patch()
                    if not patch:
                        return "empty_patch"
                    (output / "prediction.patch").write_text(patch, encoding="utf-8")
                    return "submitted"
                result = workspace.act(command)
            except (KeyError, ValueError, TypeError, AttributeError) as error:
                result = f"Invalid action: {str(error)[:200]}"
            print(json.dumps({"response": response, "result": result}), file=log, flush=True)
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": "Tool result:\n" + result})
    return "budget_stop"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    task = json.loads((args.bundle / "task.json").read_text())
    assignment = json.loads(Path(os.environ["PILOT_ASSIGNMENT"]).read_text())
    receipt = json.loads((args.bundle / "receipt.json").read_text())
    snapshot = args.bundle / "source.tar.gz"
    if set(task) != {"instance_id", "base_commit", "problem_statement"}:
        raise ValueError("Expected only the registered agent-visible task fields")
    for key in ("instance_id", "base_commit"):
        if task[key] != assignment[key] or task[key] != receipt[key]:
            raise ValueError("The staged source is for a different task")
    if receipt["task_image"] != assignment["task_image"] or receipt["archive_sha256"] != sha256(snapshot.read_bytes()).hexdigest():
        raise ValueError("The staged source provenance does not match")
    output = Path(os.environ["PILOT_ADAPTER_OUTPUT"])
    state = run(Workspace(snapshot), task, output, int(os.environ["PILOT_CALL_BUDGET"]),
                int(os.environ["PILOT_WALL_LIMIT_S"]))
    (output / "result.json").write_text(json.dumps({"status": state}))


if __name__ == "__main__":
    main()
