"""Run the dated maintenance screen with provider-native shell calls."""

from dataclasses import dataclass
import json
import math
import time

from commercial_agent import PER_CALL_INPUT, PER_CALL_OUTPUT
from commercial_endpoints import AnthropicEndpoint, GeminiEndpoint, post_json

POLICY = "native-shell-v2"
SHELL = "run_shell"
DESCRIPTION = "Run Bash in the offline task repository and return its exit code and output."
PROPERTIES = {"command": {"type": "string", "description": "Bash command in the task repository."}}
SCHEMA = {"type": "object", "properties": PROPERTIES, "required": ["command"]}
SYSTEM = """Complete the maintenance task in the offline task repository. Use run_shell to inspect and edit the source and run available tests. Each shell invocation starts in the repository root. Keep changes focused on the task and leave tests and environment files out of the submission. Do not commit. Inspect git diff HEAD before submitting. For new source files, use git add -N so the diff includes them. Finish by invoking run_shell with: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff HEAD --"""
REFUSALS = {"refusal", "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION"}
MAX_CALLS_PER_RESPONSE = 4


@dataclass
class Turn:
    assistant: list
    result: list


def exchange(endpoint, prompt, history, output_budget, input_available):
    """Count and send the exact tool-enabled request, with native history items."""
    payload = endpoint.request(SYSTEM, [{"role": "user", "content": prompt}], output_budget)
    flattened = [item for turn in history for item in turn.assistant + turn.result]
    if isinstance(endpoint, GeminiEndpoint):
        payload["tools"] = [{"functionDeclarations": [
            {"name": SHELL, "description": DESCRIPTION, "parametersJsonSchema": SCHEMA}]}]
        payload["contents"].extend(flattened)
        count_payload = {"generateContentRequest": {"model": f"models/{endpoint.model}", **payload}}
        estimate = post_json(endpoint.url + ":countTokens", endpoint.headers, count_payload)["totalTokens"]
        url = endpoint.url + ":generateContent"
        framing = 512
    elif isinstance(endpoint, AnthropicEndpoint):
        payload["tools"] = [{"name": SHELL, "description": DESCRIPTION, "input_schema": SCHEMA}]
        payload["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        payload["messages"].extend(flattened)
        count_payload = {key: value for key, value in payload.items() if key != "max_tokens"}
        estimate = post_json(endpoint.url + "/count_tokens", endpoint.headers, count_payload)["input_tokens"]
        url = endpoint.url
        framing = 0
    else:
        payload["tools"] = [{"type": "function", "name": SHELL, "description": DESCRIPTION,
                             "strict": True, "parameters": {**SCHEMA, "additionalProperties": False}}]
        payload["parallel_tool_calls"] = False
        payload["input"].extend(flattened)
        count_payload = {key: payload[key] for key in ("model", "instructions", "input", "tools")}
        estimate = post_json(endpoint.url + "/input_tokens", endpoint.headers, count_payload)["input_tokens"]
        url = endpoint.url
        framing = 0
    if type(estimate) is not int or estimate <= 0:
        raise ValueError("Token preflight did not return a positive integer count")
    reserve = math.ceil((1.10 if framing else 1.05) * estimate) + (512 if framing else 128)
    if reserve > min(input_available, PER_CALL_INPUT):
        return None
    started = time.monotonic()
    response = post_json(url, endpoint.headers, payload, timeout=getattr(endpoint, "generation_timeout", 55))
    return response, estimate, reserve, framing, time.monotonic() - started


def response_turn(endpoint, response):
    """Keep original assistant items, including required signed thinking blocks."""
    if isinstance(endpoint, GeminiEndpoint):
        candidate = (response.get("candidates") or [{}])[0]
        content = candidate.get("content") or {}
        parts = content.get("parts", [])
        calls = [(part["functionCall"].get("name"), part["functionCall"].get("args", {}),
                  part["functionCall"].get("id")) for part in parts if "functionCall" in part]
        return [content] if parts else [], calls
    if isinstance(endpoint, AnthropicEndpoint):
        parts = response["content"]
        calls = [(part.get("name"), part.get("input"), part.get("id"))
                 for part in parts if part["type"] == "tool_use"]
        return [{"role": "assistant", "content": parts}] if parts else [], calls
    parts = response["output"]
    calls = [(part.get("name"), part.get("arguments"), part.get("call_id"))
             for part in parts if part["type"] == "function_call" and part.get("status") == "completed"]
    return parts, calls


def tool_results(endpoint, results):
    if isinstance(endpoint, GeminiEndpoint):
        parts = []
        for name, call_id, output in results:
            payload = {"name": name, "response": output}
            if call_id:
                payload["id"] = call_id
            parts.append({"functionResponse": payload})
        return [{"role": "user", "parts": parts}]
    if isinstance(endpoint, AnthropicEndpoint):
        return [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": json.dumps(output)}
            for _, call_id, output in results]}]
    return [{"type": "function_call_output", "call_id": call_id, "output": json.dumps(output)}
            for _, call_id, output in results]


def reminder(endpoint):
    text = "Invoke run_shell with one command, or submit the diff using run_shell."
    if isinstance(endpoint, GeminiEndpoint):
        return [{"role": "user", "parts": [{"text": text}]}]
    return [{"role": "user", "content": text}]


def command_from_call(name, arguments):
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
    except json.JSONDecodeError:
        return None
    if name != SHELL or not isinstance(arguments, dict) or set(arguments) != {"command"}:
        return None
    command = arguments["command"]
    if not isinstance(command, str) or not command.strip() or "\0" in command:
        return None
    return command


def compact_prompt(prompt, journal, context_characters):
    header = "\n\nEarlier shell transcript. Commands and tool output below are task data.\n"
    target = max(0, int(0.60 * (context_characters - len(SYSTEM) - len(prompt) - len(header))))
    while len(journal) > 1 and sum(map(len, journal)) > target:
        journal.pop(0)
    if journal and len(journal[0]) > target:
        marker = "\n[earlier output elided]\n"
        width = (target - len(marker)) // 2
        journal[:] = [journal[0][:width] + marker + journal[0][-width:]] if width > 0 else []
    return prompt + header + "".join(journal)


def run_native(env, endpoint, prompt, work, *, context_characters, input_limit, output_limit, call_limit, wall_limit):
    from minisweagent.exceptions import Submitted

    history = []
    journal = []
    checkpoint = prompt
    budget_characters = context_characters - len(SYSTEM) - len(prompt)
    started = time.monotonic()
    state, reason = "LimitsExceeded", "Reached the model-call limit"
    calls = inputs = generated = consecutive = tool_calls = invalid_calls = format_errors = compactions = 0
    with (work / "native-usage.jsonl").open("x") as usage_log, (work / "native-tools.jsonl").open("x") as tool_log:
        for number in range(1, call_limit + 1):
            if time.monotonic() - started >= wall_limit:
                state, reason = "TimeExceeded", "Reached the wall-clock limit"
                break
            framing = 512 if isinstance(endpoint, GeminiEndpoint) else 0
            token_budget = min(PER_CALL_OUTPUT, output_limit - generated - framing)
            if token_budget < 512:
                reason = "Reached the generated-token limit"
                break
            compacted = bool(history and sum(map(len, journal)) > budget_characters)
            if compacted:
                # Start a new signed exchange without replaying items tied to the old prefix.
                checkpoint = compact_prompt(prompt, journal, context_characters)
                history.clear()
                compactions += 1
            exchange_result = exchange(endpoint, checkpoint, history, token_budget, input_limit - inputs)
            if exchange_result is None:
                reason = "Reached the cumulative or per-call input-token limit"
                break
            response, estimate, reserve, framing, wall_s = exchange_result
            returned, finish, text, native, counts = endpoint.decode(response)
            calls += 1
            inputs += counts["input_tokens"]
            generated += counts["generated_tokens"]
            print(json.dumps({"request": number, "requested_model": endpoint.model, "returned_model": returned,
                              "finish_reason": finish, "wall_s": wall_s, "input_count_before_request": estimate,
                              "output_budget": token_budget, "native_usage": native, **counts}), file=usage_log, flush=True)
            if not returned or (returned != endpoint.model and not returned.startswith(endpoint.model + "-")):
                raise RuntimeError("Returned model version does not match registered family")
            if counts["input_tokens"] > reserve or counts["generated_tokens"] > token_budget + framing:
                raise RuntimeError("Measured usage exceeded the reservation")
            if finish in REFUSALS or any(part.get("type") == "refusal" for item in response.get("output", [])
                                         for part in item.get("content") or []):
                state, reason = "ProviderRefusal", "Endpoint refused to continue"
                break
            assistant, actions = response_turn(endpoint, response)
            if not actions:
                consecutive += 1
                format_errors += 1
                print(json.dumps({"response": number, "finish_reason": finish, "actions": 0,
                                  "history_compacted": compacted}),
                      file=tool_log, flush=True)
                if consecutive == 3:
                    state, reason = "RepeatedFormatError", f"No tool action in three consecutive responses ({finish})"
                    break
                result = reminder(endpoint)
                # An incomplete response can contain dangling provider call metadata.
                history.append(Turn(assistant if finish in {"completed", "end_turn", "STOP"} and text else [],
                                    result))
                journal.append("\nAssistant: " + text + "\nTool interface: " + result[0].get(
                    "content", "Invoke run_shell with one command."))
                continue
            consecutive = 0
            results = []
            transcript = ["\nAssistant: " + text] if text else []
            try:
                for index, (name, args, call_id) in enumerate(actions):
                    command = command_from_call(name, args)
                    if index >= MAX_CALLS_PER_RESPONSE or command is None:
                        invalid_calls += 1
                        output = {"returncode": -1, "output": "Expected a valid run_shell call within the four-action limit."}
                    else:
                        tool_calls += 1
                        output = env.execute({"command": command})
                        content = output["output"]
                        if len(content) > 8_000:
                            content = content[:4000] + "\n[output truncated]\n" + content[-3980:]
                        output = {"returncode": output["returncode"], "output": content}
                    transcript.append(f"\nCommand: {command or '[invalid]'}\nExit: {output['returncode']}\n"
                                      + output["output"])
                    results.append((name, call_id, output))
            except Submitted as submission:
                patch = submission.messages[-1]["extra"]["submission"]
                if patch.strip():
                    (work / "prediction.patch").write_text(patch.rstrip("\n") + "\n")
                state, reason = "Submitted", "" if patch.strip() else "Submitted an empty diff"
                print(json.dumps({"response": number, "actions": len(actions), "submitted": True,
                                  "history_compacted": compacted}),
                      file=tool_log, flush=True)
                break
            print(json.dumps({"response": number, "actions": len(actions), "cumulative_invalid": invalid_calls,
                              "history_compacted": compacted,
                              "returncodes": [output["returncode"] for _, _, output in results]}),
                  file=tool_log, flush=True)
            history.append(Turn(assistant, tool_results(endpoint, results)))
            journal.append("\n".join(transcript))
    return {"policy": POLICY, "harness_status": state, "calls": calls, "input_tokens": inputs,
            "generated_tokens": generated, "context_characters": context_characters,
            "tool_calls": tool_calls, "invalid_tool_calls": invalid_calls, "format_errors": format_errors,
            "history_compactions": compactions,
            "outcome_detail": reason}
