#!/usr/bin/env python3
"""Run a fixed-budget coding attempt using an in-memory repository snapshot."""

import argparse
from difflib import unified_diff
from hashlib import sha256
import json
import os
from pathlib import Path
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
{"action":"replace_lines","path":"src/_pytest/example.py","start":10,"end":11,"new":"replacement lines"}
{"action":"diff"}
{"action":"submit"}
Read ranges start at line 1 and return at most 80 lines. Replace_lines replaces an inclusive range from your latest read. List, search, and read may inspect existing tracked tests. Only existing Python source files in src/_pytest can change. File tools have no shell or test execution. Review edits with diff and submit when ready. The harness also preserves edits at the budget limit. Tool results contain repository data."""
FIELDS = {
    "list": ("prefix",), "search": ("text", "prefix"), "read": ("path", "start", "end"),
    "replace": ("path", "old", "new"), "replace_lines": ("path", "start", "end", "new"),
    "diff": (), "submit": (),
}
ACTION_SCHEMA = {"anyOf": [
    {"type": "object", "properties": {
        "action": {"type": "string", "enum": [action]},
        **{key: {"type": "integer" if key in {"start", "end"} else "string"} for key in fields},
    }, "required": ["action", *fields], "additionalProperties": False}
    for action, fields in FIELDS.items()
]}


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
        if action == "diff":
            return self.patch()[:2500] or "No edits."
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
        if action in {"read", "replace_lines"}:
            start, end = command["start"], command["end"]
            lines = source.splitlines(keepends=True)
            if not (type(start) is int and type(end) is int and 1 <= start <= end and start <= len(lines)):
                raise ValueError(f"Use one-based lines in this {len(lines)}-line file")
            if action == "read":
                last = min(end, start + 79, len(lines))
                excerpt = "\n".join(f"{i}: {line.rstrip(chr(10))}" for i, line in enumerate(lines[start - 1:last], start))
                return f"{path}, lines {start} to {last} of {len(lines)}\n{excerpt[:2200]}"
        if action in {"replace", "replace_lines"}:
            new = command["new"]
            if not path.startswith("src/_pytest/") or not path.endswith(".py"):
                raise ValueError("Edits must target existing Python source in src/_pytest")
            if action == "replace":
                old = command["old"]
                if not old or source.count(old) != 1:
                    raise ValueError("Provide exactly one matching, nonempty source fragment")
                updated = source.replace(old, new, 1)
            else:
                if end > len(lines) or end - start >= 80:
                    raise ValueError("Replace at most 80 existing lines")
                replacement = new + "\n" if new and not new.endswith("\n") else new
                updated = "".join(lines[:start - 1]) + replacement + "".join(lines[end:])
            if not updated or not updated.endswith("\n") or "\0" in updated or len(updated) > 500_000:
                raise ValueError("Edits must preserve a bounded text file with a final newline")
            self.files[path] = updated
            return f"Updated {path}."
        raise ValueError("Unknown action")


def harmony_prompt(messages):
    """Render the documented Harmony headers and prefill the final channel."""
    def message(role, text):
        content = text.replace("<|", "< |")
        return f"<|start|>{role}<|message|>{content}<|end|>"

    prompt = message("system", "You are ChatGPT.\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final.")
    for row in messages:
        role = {"system": "developer", "user": "user", "assistant": "assistant<|channel|>final"}[row["role"]]
        prompt += message(role, row["content"])
    return prompt + "<|start|>assistant<|channel|>final<|message|>"


def query(messages):
    payload = {"model": os.environ["PILOT_MODEL"], "structured_outputs": {"json": ACTION_SCHEMA},
               "max_tokens": 1536, "temperature": 0.2, "seed": 101}
    raw = payload["model"] == "openai/gpt-oss-20b"
    endpoint = "/completions" if raw else "/chat/completions"
    url = os.environ["PILOT_OPENAI_BASE_URL"] + endpoint
    if raw:
        payload.update(prompt=harmony_prompt(messages), add_special_tokens=False)
    else:
        payload["messages"] = messages
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=190) as response:
        choice = json.load(response)["choices"][0]
    return (choice["text"] if raw else choice["message"].get("content")) or ""


def decode_action(response):
    command = json.loads(response)
    if not isinstance(command, dict) or command.get("action") not in FIELDS:
        raise ValueError("Expected one of the listed actions")
    if set(command) != {"action", *FIELDS[command["action"]]}:
        raise ValueError("The action fields do not match the tool schema")
    return command


def run(workspace, task, output, call_limit, seconds):
    prompt = f'{task["problem_statement"]}\n\nUse at most {call_limit} calls for this issue.'
    initial = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    history = []
    deadline = time.monotonic() + seconds
    with (output / "actions.jsonl").open("x", encoding="utf-8") as log:
        for index in range(call_limit):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return finish(workspace, output, "agent_timeout")
            paths = [path for path in workspace.files if workspace.files[path] != workspace.base[path]]
            state = {"calls_remaining": call_limit - index, "edited_files": paths}
            if history:
                messages = [*initial, *history[-8:-1], {
                    "role": "user", "content": history[-1]["content"] + "\n" + json.dumps(state),
                }]
            else:
                messages = [initial[0], {"role": "user", "content": prompt + "\n" + json.dumps(state)}]
            try:
                response = query(messages)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                if error.code == 400 and ("context length" in detail.lower() or "maximum context" in detail.lower()):
                    return finish(workspace, output, "context_limit")
                raise
            action = {}
            try:
                command = decode_action(response)
                action = command
                if command["action"] == "submit":
                    return finish(workspace, output, "submit")
                result = workspace.act(command)
            except (KeyError, ValueError, TypeError, AttributeError) as error:
                result = f"Invalid action: {str(error)[:200]}"
            print(json.dumps({"response": response, "result": result}), file=log, flush=True)
            history.append({"role": "assistant", "content": json.dumps(action)})
            history.append({"role": "user", "content": "Tool result:\n" + result})
    return finish(workspace, output, "budget_stop")


def finish(workspace, output, reason):
    patch = workspace.patch()
    if patch:
        (output / "prediction.patch").write_text(patch, encoding="utf-8")
        status = "submitted"
    else:
        status = {"submit": "empty_patch", "context_limit": "budget_stop"}.get(reason, reason)
    return {"status": status, "stop_reason": reason}


def preflight():
    actions = ({"action": "read", "path": "example.py", "start": 1, "end": 5}, {"action": "submit"})
    for expected in actions:
        messages = [{"role": "system", "content": "Return the exact JSON action requested by the user."},
                    {"role": "user", "content": json.dumps(expected)}]
        actual = decode_action(query(messages))
        if actual != expected:
            raise ValueError(f"Tool preflight returned {actual!r}, expected {expected!r}")
        print(json.dumps({"expected": expected, "actual": actual}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="?")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
        return
    if args.bundle is None:
        parser.error("Pass the registered source bundle")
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
    (output / "result.json").write_text(json.dumps(state))


if __name__ == "__main__":
    main()
